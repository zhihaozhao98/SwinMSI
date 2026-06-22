# Bilinear / bicubic interpolation super-resolution baseline.
# --- repo-root path bootstrap (auto-added for the train/evaluation/preprocess layout) ---
import os as _os, sys as _sys
_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
# --- end bootstrap ---

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import argparse
import csv
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import gc
import sys
from tkinter import filedialog, Tk, messagebox, simpledialog
import matplotlib.pyplot as plt
import os.path

from pyimzml.ImzMLParser import ImzMLParser
from pyimzml.ImzMLWriter import ImzMLWriter

try:
    from data_utils.imzml_processing import load_imzml_to_cube
    from data_utils.dataset import load_r_processed_data
except ImportError:
    raise ImportError("data_utils.imzml_processing not found; use the same environment as the inference script.")

from config import (
    DOWNSAMPLE_FACTOR,
    INFERENCE_CHANNEL_BATCH_SIZE,
    EVAL_USE_TOP_K,
    EVAL_TOP_K_NUM,
    EVAL_SORT_METRIC,
    MZ_TOLERANCE,
    USE_R_PROCESSED_DATA,
    EVAL_PROTOCOL,
    EVAL_MOSR_HOTSPOT_PERCENTILE,
)

try:
    from scipy import ndimage
except Exception:
    ndimage = None

# ----- LPIPS lazy singleton -----
_lpips_model = None
_lpips_available = None
_lpips_error_message = ""
_niqe_error_message = ""
_METRIC_WARN_MAX = 5
_metric_warn_count = {"LPIPS": 0, "NIQE": 0}


def _warn_metric_runtime(metric_name, message):
    """Print a limited number of per-metric runtime warnings to avoid log spam."""
    current = _metric_warn_count.get(metric_name, 0)
    if current < _METRIC_WARN_MAX:
        print(f"[{metric_name}] {message}")
        if current == _METRIC_WARN_MAX - 1:
            print(f"[{metric_name}] further warnings of this kind will be suppressed")
    _metric_warn_count[metric_name] = current + 1


def _prepare_metric_tensor(img_01, min_size=32, to_minus_one_to_one=False):
    """Convert a 2D [0,1] image to (1,3,H,W), upsampling to min_size if needed."""
    arr = np.clip(np.asarray(img_01, dtype=np.float32), 0.0, 1.0)
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float()
    h, w = int(t.shape[-2]), int(t.shape[-1])
    if h < min_size or w < min_size:
        new_h = max(min_size, h)
        new_w = max(min_size, w)
        t = F.interpolate(t, size=(new_h, new_w), mode='bilinear', align_corners=False)
    t = t.expand(-1, 3, -1, -1)
    if to_minus_one_to_one:
        t = t * 2.0 - 1.0
    return t


def _get_lpips_model(device='cpu'):
    """Lazily load the LPIPS (VGG) model once."""
    global _lpips_model, _lpips_available, _lpips_error_message
    if _lpips_available is not None:
        return _lpips_model, _lpips_available
    try:
        import lpips
        _lpips_model = lpips.LPIPS(net='vgg', verbose=False)
        if isinstance(device, str):
            _lpips_model = _lpips_model.to(device)
        else:
            _lpips_model = _lpips_model.to(device)
        _lpips_model.eval()
        _lpips_available = True
        _lpips_error_message = ""
        print("LPIPS (VGG) model loaded")
    except Exception as e:
        _lpips_available = False
        _lpips_model = None
        _lpips_error_message = str(e)
        print(f"LPIPS unavailable (pip install lpips to enable): {e}")
    return _lpips_model, _lpips_available


# ----- NIQE lazy singleton -----
_niqe_model = None
_niqe_available = None


def _get_niqe_model(device='cpu'):
    """Lazily load the NIQE no-reference quality metric (pyiqa) once."""
    global _niqe_model, _niqe_available, _niqe_error_message
    if _niqe_available is not None:
        return _niqe_model, _niqe_available
    try:
        import pyiqa
        _niqe_model = pyiqa.create_metric('niqe', device=device)
        _niqe_available = True
        _niqe_error_message = ""
        print("NIQE (pyiqa) model loaded")
    except Exception as e:
        _niqe_available = False
        _niqe_model = None
        _niqe_error_message = str(e)
        print(f"NIQE unavailable (pip install pyiqa to enable): {e}")
    return _niqe_model, _niqe_available


def bin_mzs(mz_array, bin_width=0.01):
    return np.round(mz_array / bin_width) * bin_width


def save_evaluation_csv(channel_metrics, reference_mzs, output_path, suffix=None):
    """Save detailed per-channel metrics (with m/z) to a CSV file."""
    suffix_tag = f"_{suffix}" if suffix else ""
    csv_path = output_path.replace('.imzML', f'_evaluation_details{suffix_tag}.csv')
    print(f"saving detailed evaluation to CSV: {csv_path}")

    try:
        with open(csv_path, 'w', newline='') as csvfile:
            fieldnames = ['Channel Index', 'm/z', 'PSNR', 'SSIM', 'PCC', 'LPIPS', 'NIQE', 'MAE', 'MSE', 'Quality Score']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            writer.writeheader()
            for item in channel_metrics:
                idx = item.get('channel_idx')
                mz_val = reference_mzs[idx] if idx is not None and idx < len(reference_mzs) else 0.0
                lpips_val = item.get('lpips', -1.0)
                niqe_val = item.get('niqe', -1.0)

                writer.writerow({
                    'Channel Index': idx,
                    'm/z': f"{mz_val:.4f}",
                    'PSNR': f"{item['psnr']:.4f}",
                    'SSIM': f"{item['ssim']:.4f}",
                    'PCC': f"{item.get('pcc', 0):.4f}",
                    'LPIPS': f"{lpips_val:.4f}" if lpips_val >= 0 else 'N/A',
                    'NIQE': f"{niqe_val:.4f}" if niqe_val >= 0 else 'N/A',
                    'MAE': f"{item['mae']:.6f}",
                    'MSE': f"{item['mse']:.6f}",
                    'Quality Score': f"{item.get('quality_score', 0):.4f}"
                })
        print("CSV saved.")
    except Exception as e:
        print(f"failed to save CSV: {e}")


def _box_filter_numpy(img, k=11):
    """k x k mean filter with zero padding (scipy if available, else numpy)."""
    try:
        from scipy.signal import convolve2d
        kernel = np.ones((k, k), dtype=np.float64) / (k * k)
        return convolve2d(img, kernel, mode='same', boundary='fill', fillvalue=0)
    except Exception:
        try:
            from scipy.ndimage import uniform_filter
            return uniform_filter(img, size=k, mode='constant', cval=0.0)
        except Exception:
            pad = k // 2
            img_p = np.pad(img, pad, mode='constant', constant_values=0.0)
            S = img_p.cumsum(axis=0).cumsum(axis=1)
            H, W = img.shape
            i1 = np.arange(k - 1, k - 1 + H)[:, None]
            j1 = np.arange(k - 1, k - 1 + W)[None, :]
            i0 = i1 - k
            j0 = j1 - k
            A = S
            def S_get(ii, jj):
                mask = (ii >= 0) & (jj >= 0)
                out = np.zeros_like(ii, dtype=A.dtype)
                ii_pos = np.clip(ii, 0, A.shape[0] - 1)
                jj_pos = np.clip(jj, 0, A.shape[1] - 1)
                out[mask] = A[ii_pos[mask], jj_pos[mask]]
                return out
            sum_win = S_get(i1, j1) - S_get(i0, j1) - S_get(i1, j0) + S_get(i0, j0)
            return sum_win / (k * k)


def calculate_metrics(original, prediction, mask=None):
    """Compute image-quality metrics according to EVAL_PROTOCOL.

    - 'mosr': MOSR/BasicSR protocol (whole image + p-percentile hotspot normalization
      + PSNR/SSIM/MAE/MSE in the [0,255] domain).
    - otherwise (legacy_masked): raw-intensity domain with a foreground mask.
    This matches apply_superres_unet.calculate_metrics so the baseline and the SR
    models can be compared apples-to-apples.
    """
    global _lpips_error_message, _niqe_error_message
    original = np.asarray(original, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)

    if original.shape != prediction.shape:
        raise ValueError("original and prediction must have the same shape")

    protocol = str(EVAL_PROTOCOL).strip().lower()
    if protocol == 'mosr':
        import cv2

        pctl = float(EVAL_MOSR_HOTSPOT_PERCENTILE)
        pctl = max(0.0, min(100.0, pctl))
        p_high = float(np.percentile(original, pctl))

        if p_high <= 1e-12:
            img_orig_255 = np.zeros_like(original, dtype=np.float64)
            img_pred_255 = np.zeros_like(prediction, dtype=np.float64)
        else:
            img_orig_255 = np.clip(original / p_high * 255.0, 0.0, 255.0)
            img_pred_255 = np.clip(prediction / p_high * 255.0, 0.0, 255.0)

        mse = np.mean((img_orig_255 - img_pred_255) ** 2)
        mae = np.mean(np.abs(img_orig_255 - img_pred_255))
        psnr = float('inf') if mse == 0 else float(10.0 * np.log10(255.0 * 255.0 / mse))

        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2
        kernel = cv2.getGaussianKernel(11, 1.5)
        window = np.outer(kernel, kernel.transpose())
        mu1 = cv2.filter2D(img_orig_255, -1, window)[5:-5, 5:-5]
        mu2 = cv2.filter2D(img_pred_255, -1, window)[5:-5, 5:-5]
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = cv2.filter2D(img_orig_255 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
        sigma2_sq = cv2.filter2D(img_pred_255 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
        sigma12 = cv2.filter2D(img_orig_255 * img_pred_255, -1, window)[5:-5, 5:-5] - mu1_mu2
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
        ssim_value = float(ssim_map.mean())

        hr_flat = img_orig_255.reshape(-1)
        sr_flat = img_pred_255.reshape(-1)
        if np.std(hr_flat) > 1e-6 and np.std(sr_flat) > 1e-6:
            pcc_value = float(np.corrcoef(hr_flat, sr_flat)[0, 1])
        else:
            pcc_value = 0.0
        # shared [0,1] images for the LPIPS/NIQE branches below
        orig_norm_01 = img_orig_255 / 255.0
        pred_norm_01 = img_pred_255 / 255.0
    else:
        # legacy protocol (kept for compatibility)
        orig_max = float(np.max(original)) if np.max(original) > 0 else 1.0
        prediction_clipped = np.maximum(prediction, 0.0)

        if mask is None:
            threshold = orig_max * 0.001
            mask = original > threshold
        mask = np.asarray(mask, dtype=bool)

        if not np.any(mask):
            return {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': -1.0, 'niqe': -1.0}

        orig_valid = original[mask]
        pred_valid = prediction_clipped[mask]
        mse = float(np.mean((orig_valid - pred_valid) ** 2))
        mae = float(np.mean(np.abs(orig_valid - pred_valid)))
        psnr = (20 * np.log10(orig_max) - 10 * np.log10(mse)) if mse > 0 else 100.0

        orig_norm_01 = original / (orig_max + 1e-12)
        pred_norm_01 = prediction_clipped / (orig_max + 1e-12)
        a = torch.from_numpy(pred_norm_01).unsqueeze(0).unsqueeze(0).float()
        b = torch.from_numpy(orig_norm_01).unsqueeze(0).unsqueeze(0).float()
        c1 = (0.01 * 1) ** 2
        c2 = (0.03 * 1) ** 2
        a = F.pad(a, (5, 5, 5, 5), mode='reflect')
        b = F.pad(b, (5, 5, 5, 5), mode='reflect')
        mu_x = F.avg_pool2d(a, kernel_size=11, stride=1, padding=0)
        mu_y = F.avg_pool2d(b, kernel_size=11, stride=1, padding=0)
        mu_x_sq = mu_x * mu_x
        mu_y_sq = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x_sq = F.avg_pool2d(a * a, kernel_size=11, stride=1, padding=0) - mu_x_sq
        sigma_y_sq = F.avg_pool2d(b * b, kernel_size=11, stride=1, padding=0) - mu_y_sq
        sigma_xy = F.avg_pool2d(a * b, kernel_size=11, stride=1, padding=0) - mu_xy
        ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / ((mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2))
        ssim_map_np = ssim_map.squeeze().cpu().numpy()
        ssim_value = float(np.mean(ssim_map_np[mask]))

        pcc_value = 0.0
        try:
            if len(orig_valid) > 1:
                orig_mean = np.mean(orig_valid)
                pred_mean = np.mean(pred_valid)
                numerator = np.sum((orig_valid - orig_mean) * (pred_valid - pred_mean))
                denom = np.sqrt(np.sum((orig_valid - orig_mean) ** 2) * np.sum((pred_valid - pred_mean) ** 2))
                pcc_value = float(numerator / (denom + 1e-12))
        except Exception:
            pcc_value = 0.0

    # LPIPS (learned perceptual image patch similarity)
    lpips_value = -1.0  # -1 means not computed
    try:
        lpips_net, lpips_ok = _get_lpips_model('cpu')
        if lpips_ok and lpips_net is not None:
            # LPIPS expects [-1, 1]; tiny images break the deep downsampling
            a_lp = _prepare_metric_tensor(pred_norm_01, min_size=32, to_minus_one_to_one=True)
            b_lp = _prepare_metric_tensor(orig_norm_01, min_size=32, to_minus_one_to_one=True)
            with torch.no_grad():
                lpips_raw = float(lpips_net(a_lp, b_lp).item())
            if np.isfinite(lpips_raw) and lpips_raw >= 0:
                lpips_value = lpips_raw
            else:
                _warn_metric_runtime("LPIPS", f"invalid result: {lpips_raw}")
    except Exception as e:
        _lpips_error_message = f"runtime error: {e}"
        _warn_metric_runtime("LPIPS", _lpips_error_message)
        lpips_value = -1.0

    # NIQE (no-reference; lower is better)
    niqe_value = -1.0  # -1 means not computed
    try:
        niqe_net, niqe_ok = _get_niqe_model('cpu')
        if niqe_ok and niqe_net is not None:
            # NIQE is sensitive to small images; upsample to at least 96x96
            pred_t = _prepare_metric_tensor(pred_norm_01, min_size=96, to_minus_one_to_one=False)
            with torch.no_grad():
                niqe_raw = float(niqe_net(pred_t).item())
            if np.isfinite(niqe_raw):
                niqe_value = niqe_raw
            else:
                _warn_metric_runtime("NIQE", f"invalid result: {niqe_raw}")
    except Exception as e:
        _niqe_error_message = f"runtime error: {e}"
        _warn_metric_runtime("NIQE", _niqe_error_message)
        niqe_value = -1.0

    return {
        'psnr': float(psnr),
        'ssim': float(ssim_value),
        'mae': float(mae),
        'mse': float(mse),
        'pcc': float(pcc_value),
        'lpips': float(lpips_value),
        'niqe': float(niqe_value),
    }


def calculate_image_quality_score(image, method='intensity'):
    if image is None:
        return 0.0

    total_intensity = float(np.sum(image))
    if method == 'intensity':
        return total_intensity

    if method == 'structure':
        if ndimage is None:
            return total_intensity
        threshold = float(np.max(image)) * 0.01
        binary_mask = image > threshold
        pixel_count = int(np.sum(binary_mask))
        if pixel_count == 0:
            return 0.0

        labeled_mask, num_components = ndimage.label(binary_mask, structure=ndimage.generate_binary_structure(2, 1))
        if num_components == 0:
            return 0.0
        component_sizes = ndimage.sum(binary_mask, labeled_mask, range(1, num_components + 1))
        max_component_size = float(np.max(component_sizes)) if len(component_sizes) > 0 else 0.0
        connectivity_ratio = max_component_size / (pixel_count + 1e-8)
        return total_intensity * connectivity_ratio

    return total_intensity


def evaluate_hr_cube(hr_cube, original_hr_cube, use_top_k=None, top_k_num=None):
    h, w, c = hr_cube.shape
    oh, ow, oc = original_hr_cube.shape
    if (h, w, c) != (oh, ow, oc):
        print(f"warning: HR dims ({h}x{w}x{c}) differ from original HR dims ({oh}x{ow}x{oc}); cropping to align")
        min_h, min_w, min_c = min(h, oh), min(w, ow), min(c, oc)
        hr_cube = hr_cube[:min_h, :min_w, :min_c]
        original_hr_cube = original_hr_cube[:min_h, :min_w, :min_c]
        h, w, c = hr_cube.shape

    if use_top_k is None:
        use_top_k = bool(EVAL_USE_TOP_K)
    if top_k_num is None:
        top_k_num = int(EVAL_TOP_K_NUM)

    detailed_results = []
    print(f"evaluating {c} channels (selection: {EVAL_SORT_METRIC if use_top_k else 'ALL'})...")
    for i in tqdm(range(c), desc="evaluating channels"):
        pred = hr_cube[:, :, i]
        orig = original_hr_cube[:, :, i]
        ch_max = float(orig.max())
        q_score = calculate_image_quality_score(orig, method=EVAL_SORT_METRIC)

        if ch_max <= 1e-6:
            metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': -1.0, 'niqe': -1.0}
            detailed_results.append({'metrics': metrics, 'quality_score': 0.0, 'channel_idx': i})
            continue

        threshold = ch_max * 0.001
        mask = orig > threshold
        if mask.sum() < 5:
            metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': -1.0, 'niqe': -1.0}
        else:
            metrics = calculate_metrics(orig, pred, mask)

        detailed_results.append({'metrics': metrics, 'quality_score': q_score, 'channel_idx': i})

    detailed_results.sort(key=lambda x: x['quality_score'], reverse=True)
    total_valid = len([r for r in detailed_results if r['metrics']['psnr'] > 0])

    if use_top_k:
        top_k = min(int(top_k_num), total_valid)
        selected_results = detailed_results[:top_k]
        selection_tag = f"Top {top_k}"
    else:
        selected_results = [r for r in detailed_results if r['metrics']['psnr'] > 0]
        selection_tag = "All Valid"

    avg = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': 0.0, 'niqe': 0.0}
    lpips_count = 0  # valid LPIPS count (-1 means not computed, excluded from the mean)
    niqe_count = 0   # valid NIQE count
    valid = 0
    channel_metrics = []
    for item in selected_results:
        m = item['metrics']
        if m['psnr'] > 0:
            for k in ('psnr', 'ssim', 'mae', 'mse', 'pcc'):
                avg[k] += m.get(k, 0.0)
            if m.get('lpips', -1.0) >= 0:
                avg['lpips'] += m['lpips']
                lpips_count += 1
            if m.get('niqe', -1.0) >= 0:
                avg['niqe'] += m['niqe']
                niqe_count += 1
            m_out = m.copy()
            m_out['channel_idx'] = item['channel_idx']
            m_out['quality_score'] = item['quality_score']
            channel_metrics.append(m_out)
            valid += 1

    if valid > 0:
        for k in ('psnr', 'ssim', 'mae', 'mse', 'pcc'):
            avg[k] /= valid
        avg['lpips'] = avg['lpips'] / lpips_count if lpips_count > 0 else -1.0
        avg['niqe'] = avg['niqe'] / niqe_count if niqe_count > 0 else -1.0

    print(f"evaluation done. selection: {selection_tag}, channels computed: {valid}")
    return {
        'average_metrics': avg,
        'channel_metrics': channel_metrics,
        'valid_channels': valid,
        'total_channels': c,
        'selection_tag': selection_tag
    }


def plot_channel_metrics(channel_metrics, output_path, method='bilinear'):
    psnr_all = [m['psnr'] for m in channel_metrics if m['psnr'] > 0]
    ssim_all = [m['ssim'] for m in channel_metrics if m['ssim'] > 0]
    mae_all = [m['mae'] for m in channel_metrics if np.isfinite(m['mae'])]
    mse_all = [m['mse'] for m in channel_metrics if np.isfinite(m['mse'])]
    pcc_all = [m.get('pcc', 0) for m in channel_metrics if m.get('pcc', 0) != 0]
    lpips_all = [m.get('lpips', -1) for m in channel_metrics if m.get('lpips', -1) >= 0]
    niqe_all = [m.get('niqe', -1) for m in channel_metrics if m.get('niqe', -1) >= 0]

    n_plots = 5 + (1 if lpips_all else 0) + (1 if niqe_all else 0)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 6))
    if n_plots == 1: axes = [axes]  # keep axes iterable for a single plot
    fig.suptitle(f'{method.capitalize()} Baseline Channel Metrics', fontsize=16)
    def _v(ax, data, title, ylabel, fmt='.4f'):
        if not data:
            ax.set_title(title + ' (N/A)'); return
        v = ax.violinplot([data], showmeans=True, showmedians=True)
        ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xticks([1]); ax.set_xticklabels(['All'])
        ax.grid(alpha=0.3)
        ax.text(0.05, 0.95, f'Avg: {np.mean(data):{fmt}}', transform=ax.transAxes, va='top', fontsize=9)
    ax_idx = 0
    _v(axes[ax_idx], psnr_all, 'PSNR', 'PSNR(dB)', '.2f'); ax_idx += 1
    _v(axes[ax_idx], ssim_all, 'SSIM', 'SSIM'); ax_idx += 1
    _v(axes[ax_idx], pcc_all, 'PCC', 'PCC'); ax_idx += 1
    if lpips_all:
        _v(axes[ax_idx], lpips_all, 'LPIPS ↓', 'LPIPS', '.4f'); ax_idx += 1
    if niqe_all:
        _v(axes[ax_idx], niqe_all, 'NIQE ↓', 'NIQE', '.4f'); ax_idx += 1
    _v(axes[ax_idx], mae_all, 'MAE', 'MAE', '.6f'); ax_idx += 1
    _v(axes[ax_idx], mse_all, 'MSE', 'MSE', '.6f')
    plt.tight_layout()
    out = output_path.replace('.imzML', f'_{method}_metrics.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"metric distribution figure saved: {out}")


def save_imzml(hr_cube, reference_mzs, output_path, original_imzml_path, method='bilinear'):
    h, w, c = hr_cube.shape
    print(f"saving {method} SR result: {h}x{w}, channels={c}")

    min_x, min_y = 1, 1
    try:
        src = str(original_imzml_path) if original_imzml_path is not None else ""
        if src.lower().endswith('.imzml') and os.path.isfile(src):
            parser = ImzMLParser(src)
            coords = np.array(parser.coordinates)
            min_x = int(np.min(coords[:, 0]))
            min_y = int(np.min(coords[:, 1]))
            print(f"reusing original imzML coordinate origin: ({min_x}, {min_y})")
        else:
            print(f"coordinate reference is not a valid imzML, using default origin: ({min_x}, {min_y})")
    except Exception as e:
        print(f"failed to parse original imzML coordinates, using default origin: ({min_x}, {min_y})")
        print(f"   reason: {e}")

    with ImzMLWriter(output_path, mz_dtype=np.float64, intensity_dtype=np.float32, mode="processed") as writer:
        for y in tqdm(range(h), desc="writing rows"):
            for x in range(w):
                pixel = hr_cube[y, x, :]
                nz = np.where(pixel > 1e-4)[0]
                if len(nz) > 0:
                    mzs = reference_mzs[nz].astype(np.float64)
                    ints = pixel[nz].astype(np.float32)
                    writer.addSpectrum(mzs, ints, (min_x + x, min_y + y, 1))
                else:
                    writer.addSpectrum(
                        np.array([reference_mzs[0]], dtype=np.float64),
                        np.array([1e-6], dtype=np.float32),
                        (min_x + x, min_y + y, 1)
                    )
    print(f"coordinate mapping: (0,0)->({min_x},{min_y}) , ({w-1},{h-1})->({min_x+w-1},{min_y+h-1})")


def _resolve_r_export_anchor(eval_ref_path):
    p = os.path.abspath(eval_ref_path)
    lower = p.lower()

    if lower.endswith('_metadata.csv'):
        return p[:-len('_metadata.csv')] + '_matrix.npy'
    if lower.endswith('_mz.txt'):
        return p[:-len('_mz.txt')] + '_matrix.npy'
    if lower.endswith('.npy'):
        return p
    if lower.endswith('.rdata'):
        if lower.endswith('_cleaned_msi.rdata'):
            return p[:-len('_cleaned_msi.RData')] + '_matrix.npy'
        return os.path.splitext(p)[0] + '_matrix.npy'
    return p


def load_cube_from_source(source_path, reference_mzs, source_name="input"):
    if not source_path:
        return None, None

    src = os.path.abspath(source_path)
    ext = os.path.splitext(src)[1].lower()
    if ext == '.imzml':
        # PSF/R mode (matches apply_superres_unet.py): if USE_R_PROCESSED_DATA or the
        # filename contains "psf" (PSF-downsampled .imzML are often empty shells),
        # prefer the companion .npy (load_r_processed_data finds _matrix.npy), then
        # fall back to plain imzML loading.
        if USE_R_PROCESSED_DATA or ("psf" in src.lower()):
            print(f"[{source_name}] PSF/R mode detected, trying the companion .npy first...")
            cube, h, w = load_r_processed_data(src, target_mzs=reference_mzs, mz_tolerance=MZ_TOLERANCE)
            if cube is not None:
                return cube, src
            print(f"[{source_name}] companion .npy not found, falling back to plain imzML loading...")

        cube, h, w = load_imzml_to_cube(src, reference_mzs)
        if cube is not None:
            return cube, src
        return None, src

    anchor = _resolve_r_export_anchor(src)
    cube, h, w = load_r_processed_data(anchor, target_mzs=reference_mzs, mz_tolerance=MZ_TOLERANCE)
    if cube is not None:
        return cube, anchor

    print(f"{source_name} load failed: {src}")
    print("supported: .imzML, or R-exported .npy/.RData/_metadata.csv/_mz.txt entry")
    return None, src


def bilinear_upsample(lr_cube, scale_factor, device=None, channel_batch=8, method='bilinear'):
    # accept a str ('cpu'/'cuda') or a torch.device; normalize to torch.device
    if isinstance(device, str):
        device = torch.device(device if (device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    elif device is None:
        device = torch.device('cpu')

    H, W, C = lr_cube.shape
    outH, outW = H * scale_factor, W * scale_factor
    hr_cube = np.zeros((outH, outW, C), dtype=np.float32)
    desc = f"upsampling batches ({method})"
    for start in tqdm(range(0, C, channel_batch), desc=desc):
        end = min(start + channel_batch, C)
        batch = lr_cube[:, :, start:end]  # (H,W,B)
        t = torch.from_numpy(batch.transpose(2, 0, 1)).unsqueeze(1).to(device)  # (B,1,H,W)
        with torch.no_grad():
            if method == 'bicubic':
                up = F.interpolate(t, size=(outH, outW), mode='bicubic', align_corners=False)
            else:
                up = F.interpolate(t, size=(outH, outW), mode='bilinear', align_corners=False)
        up_np = up.squeeze(1).cpu().numpy().transpose(1, 2, 0)  # (outH,outW,B)
        hr_cube[:, :, start:end] = up_np
        del t, up, up_np
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return hr_cube


def parse_args():
    p = argparse.ArgumentParser(description="Bilinear/bicubic interpolation MSI super-resolution baseline")
    p.add_argument('--input', type=str, help='LR input path (.imzML/.npy/.RData/_metadata.csv/_mz.txt)')
    p.add_argument('--original_hr', type=str, help='original HR path (.imzML/.npy/.RData/_metadata.csv/_mz.txt)')
    p.add_argument('--ref_mz', type=str, help='reference m/z array .npy file (optional)')
    p.add_argument('--output', type=str, help='output SR imzML path')
    p.add_argument('--scale_factor', type=int, default=DOWNSAMPLE_FACTOR, help='upscale factor (integer)')
    p.add_argument('--bin_width', type=float, default=0.01, help='bin width for automatic m/z extraction')
    p.add_argument('--max_mzs', type=int, default=10000, help='maximum number of m/z channels')
    p.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='device')
    p.add_argument('--method', type=str, default='bilinear', choices=['bilinear', 'bicubic'], help='upsampling method (default: bilinear)')
    if len(sys.argv) > 1:
        args = p.parse_args()
        required = ['input', 'original_hr', 'output', 'ref_mz']
        miss = [r for r in required if getattr(args, r) is None]
        if miss:
            p.error("missing required arguments: " + ', '.join('--' + m for m in miss))
        return args
    # GUI mode
    print("GUI mode: select files step by step")
    args = p.parse_args([])
    root = Tk(); root.withdraw()
    support_types = [
        ("supported input files", "*.imzML *.npy *.RData *_metadata.csv *_mz.txt"),
        ("imzML files", "*.imzML"),
        ("NumPy matrix", "*.npy"),
        ("RData files", "*.RData"),
        ("CSV metadata", "*_metadata.csv"),
        ("m/z text", "*_mz.txt"),
        ("all files", "*.*")
    ]
    args.input = filedialog.askopenfilename(title="select the LR input file", filetypes=support_types)
    if not args.input: sys.exit(0)
    args.original_hr = filedialog.askopenfilename(title="select the original HR file (for evaluation)", filetypes=support_types)
    if not args.original_hr: sys.exit(0)
    args.ref_mz = filedialog.askopenfilename(title="select the reference m/z array (.npy)", filetypes=[("NumPy array", "*.npy")])
    if not args.ref_mz:
        print("no reference m/z array selected, exiting")
        sys.exit(0)
    args.output = filedialog.asksaveasfilename(title="save the SR imzML file", defaultextension=".imzML", filetypes=[("imzML files", "*.imzML")])
    if not args.output: sys.exit(0)
    sf = simpledialog.askinteger("upscale factor", "enter the upscale factor (integer, >=2)", initialvalue=4, minvalue=2, maxvalue=16)
    if sf: args.scale_factor = sf

    # GUI: choose the upsampling method (convenient when run directly from an IDE)
    method_choice = simpledialog.askstring("upsampling method", "choose the upsampling method (bilinear or bicubic)", initialvalue='bilinear')
    if method_choice is None:
        method_choice = 'bilinear'
    method_choice = method_choice.strip().lower()
    if method_choice not in ['bilinear', 'bicubic']:
        messagebox.showwarning("invalid choice", "invalid method, defaulting to bilinear")
        method_choice = 'bilinear'
    args.method = method_choice

    root.destroy()
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"selection done: LR={args.input}\nHR={args.original_hr}\nref_mz={args.ref_mz}\noutput={args.output}\nscale_factor={args.scale_factor}\ndevice={args.device}\nmethod={args.method}")
    return args


def extract_reference_mzs(input_path, bin_width, max_mzs):
    print("extracting reference m/z automatically ...")
    parser = ImzMLParser(input_path)
    coords = parser.coordinates
    total = len(coords)
    sample_n = min(total, 8000)
    indices = np.linspace(0, total - 1, sample_n, dtype=int)
    sample_set = set()
    for i in tqdm(indices, desc="sampling m/z"):
        mzs, _ = parser.getspectrum(i)
        binned = bin_mzs(mzs, bin_width)
        sample_set.update(binned)
    sample_arr = np.array(sorted(sample_set))
    est_total = len(sample_arr) * (total / sample_n)
    print(f"sampled unique m/z={len(sample_arr)}, estimated total unique~={int(est_total)}")
    # full pass
    all_mzs = set()
    for i in tqdm(range(total), desc="full m/z pass + binning"):
        mzs, _ = parser.getspectrum(i)
        binned = bin_mzs(mzs, bin_width)
        all_mzs.update(binned)
        if (i + 1) % 2500 == 0:
            gc.collect()
    all_arr = np.array(sorted(all_mzs))
    if len(all_arr) > max_mzs:
        idx = np.linspace(0, len(all_arr) - 1, max_mzs, dtype=int)
        all_arr = all_arr[idx]
        print(f"exceeded the maximum, downsampling to {len(all_arr)} channels")
    save_path = input_path.replace(".imzML", "_bilinear_extracted_mzs.npy")
    np.save(save_path, all_arr)
    print(f"reference m/z saved to: {save_path}")
    return all_arr


def main():
    args = parse_args()
    device = torch.device(args.device if (args.device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    print(f"using device: {device}")
    # always load the reference m/z from the provided .npy (no auto-extraction)
    reference_mzs = np.unique(np.load(args.ref_mz))
    print(f"loaded reference m/z count: {len(reference_mzs)}")

    # match the main inference script: in R/PSF mode skip DBSCAN so ref_mz stays identical
    if USE_R_PROCESSED_DATA:
        print(f"[R/PSF mode] skipping DBSCAN clustering to keep all {len(reference_mzs)} m/z")
    else:
        try:
            from sklearn.cluster import DBSCAN
            mz_tolerance = float(MZ_TOLERANCE)
            ref_mzs_sorted = np.sort(reference_mzs)
            clustering = DBSCAN(eps=mz_tolerance, min_samples=1).fit(ref_mzs_sorted.reshape(-1, 1))
            unique_labels = np.unique(clustering.labels_)
            clustered_ref_mzs = []
            for label in unique_labels:
                if label != -1:
                    cluster_points = ref_mzs_sorted[clustering.labels_ == label]
                    clustered_ref_mzs.append(np.mean(cluster_points))
            reference_mzs = np.array(clustered_ref_mzs)
            print(f"reference m/z after clustering: {len(reference_mzs)} (tolerance: {mz_tolerance})")
        except Exception as e:
            print(f"m/z clustering failed, skipping (does not affect the run): {e}")

    print("loading LR data cube...")
    lr_cube, lr_source = load_cube_from_source(args.input, reference_mzs, source_name="LR data")
    if lr_cube is None:
        print("LR data load failed"); return
    h, w, _ = lr_cube.shape
    print(f"LR size: {h}x{w} channels={lr_cube.shape[2]}, target upscale: x{args.scale_factor}")
    print(f"upsampling method: {args.method}")
    hr_cube = bilinear_upsample(
        lr_cube,
        args.scale_factor,
        device=device,
        channel_batch=INFERENCE_CHANNEL_BATCH_SIZE,
        method=args.method
    )
    print("loading the original HR data for evaluation...")
    orig_hr_cube, hr_source = load_cube_from_source(args.original_hr, reference_mzs, source_name="original HR")
    if orig_hr_cube is None:
        print("original HR load failed"); return
    print("computing metrics (All + Top-K)...")
    eval_all = evaluate_hr_cube(hr_cube, orig_hr_cube, use_top_k=False)
    eval_top = evaluate_hr_cube(hr_cube, orig_hr_cube, use_top_k=bool(EVAL_USE_TOP_K), top_k_num=int(EVAL_TOP_K_NUM))

    def _print_eval_block(tag, ev):
        m = ev['average_metrics']
        print(f"[{tag}]")
        print(f"mean PSNR: {m['psnr']:.2f} dB")
        print(f"mean SSIM: {m['ssim']:.4f}")
        print(f"mean PCC:  {m['pcc']:.4f}")
        lpips_v = m.get('lpips', -1.0)
        if lpips_v >= 0:
            print(f"mean LPIPS: {lpips_v:.4f}")
        else:
            print("mean LPIPS: N/A")
            if _lpips_error_message:
                print(f"  └─ LPIPS unavailable: {_lpips_error_message}")
        niqe_v = m.get('niqe', -1.0)
        if niqe_v >= 0:
            print(f"mean NIQE:  {niqe_v:.4f}")
        else:
            print("mean NIQE:  N/A")
            if _niqe_error_message:
                print(f"  └─ NIQE unavailable: {_niqe_error_message}")
        print(f"mean MAE: {m['mae']:.6f}")
        print(f"mean MSE: {m['mse']:.6f}")
        print(f"valid channels: {ev['valid_channels']}/{ev['total_channels']}")

    print(f"\n===== {args.method.capitalize()} interpolation evaluation =====")
    _print_eval_block("All Valid", eval_all)
    print()
    _print_eval_block(eval_top['selection_tag'], eval_top)

    save_evaluation_csv(eval_all['channel_metrics'], reference_mzs, args.output, suffix='all_valid')
    save_evaluation_csv(eval_top['channel_metrics'], reference_mzs, args.output, suffix='topk')

    # save results
    eval_path = args.output.replace('.imzML', f'_{args.method}_evaluation.txt')
    with open(eval_path, 'w') as f:
        f.write(f"{args.method.capitalize()} super-resolution baseline evaluation\n")
        f.write("============================\n")
        f.write(f"LR file: {args.input}\n")
        f.write(f"LR source: {lr_source}\n")
        f.write(f"original HR file: {args.original_hr}\n")
        f.write(f"original HR source: {hr_source}\n")
        f.write(f"output SR file: {args.output}\n")
        f.write(f"upscale factor: {args.scale_factor}\n\n")

        def _write_eval_block(fh, tag, ev):
            ma = ev['average_metrics']
            fh.write(f"[{tag}]\n")
            fh.write(f"mean PSNR: {ma['psnr']:.4f} dB\n")
            fh.write(f"mean SSIM: {ma['ssim']:.4f}\n")
            fh.write(f"mean PCC:  {ma['pcc']:.4f}\n")
            lpv = ma.get('lpips', -1.0)
            if lpv >= 0:
                fh.write(f"mean LPIPS: {lpv:.4f}\n")
            else:
                fh.write("mean LPIPS: N/A\n")
                if _lpips_error_message:
                    fh.write(f"LPIPS unavailable: {_lpips_error_message}\n")
            nqv = ma.get('niqe', -1.0)
            if nqv >= 0:
                fh.write(f"mean NIQE:  {nqv:.4f}\n")
            else:
                fh.write("mean NIQE:  N/A\n")
                if _niqe_error_message:
                    fh.write(f"NIQE unavailable: {_niqe_error_message}\n")
            fh.write(f"mean MAE: {ma['mae']:.6f}\n")
            fh.write(f"mean MSE: {ma['mse']:.6f}\n")
            fh.write(f"valid channels: {ev['valid_channels']}/{ev['total_channels']}\n\n")

        _write_eval_block(f, "All Valid", eval_all)
        _write_eval_block(f, eval_top['selection_tag'], eval_top)
    print(f"evaluation saved: {eval_path}")
    # optionally plot
    if len(sys.argv) == 1:
        root = Tk(); root.withdraw()
        plot_opt = messagebox.askyesno("plot metric distribution", "generate per-channel metric violin plots?")
        root.destroy()
    else:
        plot_opt = True
    if plot_opt:
        plot_channel_metrics(eval_all['channel_metrics'], args.output, f"{args.method}_all")
        plot_channel_metrics(eval_top['channel_metrics'], args.output, f"{args.method}_topk")
    # save the interpolated SR as imzML
    print(f"saving {args.method} SR result to imzML...")
    save_imzml(hr_cube, reference_mzs, args.output, args.input, method=args.method)
    print("done.")


if __name__ == "__main__":
    main()
