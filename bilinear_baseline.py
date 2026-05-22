# 双线性插值(Bilinear Interpolation)超分辨率基线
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

# 尝试加载与原脚本共享的加载函数
try:
    from data_utils.imzml_processing import load_imzml_to_cube
    from data_utils.dataset import load_r_processed_data
except ImportError:
    raise ImportError("缺少 data_utils.imzml_processing，请确保与原推理脚本相同的环境。")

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

# ================= LPIPS 懒加载单例 =================
_lpips_model = None
_lpips_available = None
_lpips_error_message = ""
_niqe_error_message = ""
_METRIC_WARN_MAX = 5
_metric_warn_count = {"LPIPS": 0, "NIQE": 0}


def _warn_metric_runtime(metric_name, message):
    """打印有限次数的指标运行时警告，避免日志刷屏。"""
    current = _metric_warn_count.get(metric_name, 0)
    if current < _METRIC_WARN_MAX:
        print(f"[{metric_name}] {message}")
        if current == _METRIC_WARN_MAX - 1:
            print(f"[{metric_name}] 后续同类警告将省略")
    _metric_warn_count[metric_name] = current + 1


def _prepare_metric_tensor(img_01, min_size=32, to_minus_one_to_one=False):
    """将 2D [0,1] 图像转为 (1,3,H,W)，必要时上采样到最小尺寸。"""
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
    """懒加载 LPIPS 模型（VGG），全局只加载一次。"""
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
        print("LPIPS (VGG) 模型加载成功")
    except Exception as e:
        _lpips_available = False
        _lpips_model = None
        _lpips_error_message = str(e)
        print(f"LPIPS 不可用 (pip install lpips 可启用): {e}")
    return _lpips_model, _lpips_available

# ================= NIQE 懒加载单例 =================
_niqe_model = None
_niqe_available = None

def _get_niqe_model(device='cpu'):
    """懒加载 NIQE 无参考图像质量评估器（pyiqa），全局只加载一次。"""
    global _niqe_model, _niqe_available, _niqe_error_message
    if _niqe_available is not None:
        return _niqe_model, _niqe_available
    try:
        import pyiqa
        _niqe_model = pyiqa.create_metric('niqe', device=device)
        _niqe_available = True
        _niqe_error_message = ""
        print("NIQE (pyiqa) 模型加载成功")
    except Exception as e:
        _niqe_available = False
        _niqe_model = None
        _niqe_error_message = str(e)
        print(f"NIQE 不可用 (pip install pyiqa 可启用): {e}")
    return _niqe_model, _niqe_available

# ================= 基础工具函数 =================
def bin_mzs(mz_array, bin_width=0.01):
    return np.round(mz_array / bin_width) * bin_width

def save_evaluation_csv(channel_metrics, reference_mzs, output_path, suffix=None):
    """
    保存详细的通道评估指标到CSV文件，包含m/z值。
    """
    suffix_tag = f"_{suffix}" if suffix else ""
    csv_path = output_path.replace('.imzML', f'_evaluation_details{suffix_tag}.csv')
    print(f"正在保存详细评估结果到 CSV: {csv_path}")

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
        print("CSV 保存成功。")
    except Exception as e:
        print(f"保存 CSV 失败: {e}")

# 新增：SSIM备用实现（与推理脚本一致）
def _box_filter_numpy(img, k=11):
    """用零填充做 k x k 的均值滤波。优先用 scipy，否则用 numpy 实现。"""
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

# 评价指标实现：与 apply_superres_unet.py 的 calculate_metrics 完全一致
# 支持 EVAL_PROTOCOL='mosr' 和 'legacy_masked' 两种口径，
# MOSR 协议在 [0,255] 域计算 PSNR/SSIM/MAE/MSE，是与 SR 推理公平对比的唯一途径。
def calculate_metrics(original, prediction, mask=None):
    """
    根据配置 EVAL_PROTOCOL 计算图像质量指标。
    - 'mosr': MOSR/BasicSR 口径（全图 + p分位热点归一化 + 255域PSNR/SSIM/MAE/MSE）
    - 其他(legacy_masked): 原强度域 + mask 过滤
    本函数与 apply_superres_unet.py::calculate_metrics 完全对齐，
    以保证 Baseline 和 SR 推理可以"苹果对苹果"对比。
    """
    global _lpips_error_message, _niqe_error_message
    original = np.asarray(original, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)

    if original.shape != prediction.shape:
        raise ValueError("original 和 prediction 的形状必须相同")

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
        # LPIPS/NIQE 用于后续分支共用 [0,1] 图像
        orig_norm_01 = img_orig_255 / 255.0
        pred_norm_01 = img_pred_255 / 255.0
    else:
        # ========== Legacy 口径（保留兼容）==========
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

    # === LPIPS (Learned Perceptual Image Patch Similarity) ===
    lpips_value = -1.0  # -1 表示未计算
    try:
        lpips_net, lpips_ok = _get_lpips_model('cpu')
        if lpips_ok and lpips_net is not None:
            # LPIPS 官方输入范围为 [-1, 1]，且小图会在深层下采样时报错。
            a_lp = _prepare_metric_tensor(pred_norm_01, min_size=32, to_minus_one_to_one=True)
            b_lp = _prepare_metric_tensor(orig_norm_01, min_size=32, to_minus_one_to_one=True)
            with torch.no_grad():
                lpips_raw = float(lpips_net(a_lp, b_lp).item())
            if np.isfinite(lpips_raw) and lpips_raw >= 0:
                lpips_value = lpips_raw
            else:
                _warn_metric_runtime("LPIPS", f"计算结果无效: {lpips_raw}")
    except Exception as e:
        _lpips_error_message = f"运行时错误: {e}"
        _warn_metric_runtime("LPIPS", _lpips_error_message)
        lpips_value = -1.0

    # === NIQE (Natural Image Quality Evaluator, 无参考指标，越低越好) ===
    niqe_value = -1.0  # -1 表示未计算
    try:
        niqe_net, niqe_ok = _get_niqe_model('cpu')
        if niqe_ok and niqe_net is not None:
            # NIQE 对小图敏感，统一上采样到至少 96x96 保证可计算性。
            pred_t = _prepare_metric_tensor(pred_norm_01, min_size=96, to_minus_one_to_one=False)
            with torch.no_grad():
                niqe_raw = float(niqe_net(pred_t).item())
            if np.isfinite(niqe_raw):
                niqe_value = niqe_raw
            else:
                _warn_metric_runtime("NIQE", f"计算结果无效: {niqe_raw}")
    except Exception as e:
        _niqe_error_message = f"运行时错误: {e}"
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
        print(f"警告：HR维度({h}x{w}x{c})与原始HR维度({oh}x{ow}x{oc})不匹配，已裁剪对齐")
        min_h, min_w, min_c = min(h, oh), min(w, ow), min(c, oc)
        hr_cube = hr_cube[:min_h, :min_w, :min_c]
        original_hr_cube = original_hr_cube[:min_h, :min_w, :min_c]
        h, w, c = hr_cube.shape

    if use_top_k is None:
        use_top_k = bool(EVAL_USE_TOP_K)
    if top_k_num is None:
        top_k_num = int(EVAL_TOP_K_NUM)

    detailed_results = []
    print(f"开始评估 {c} 个通道 (筛选模式: {EVAL_SORT_METRIC if use_top_k else 'ALL'})...")
    for i in tqdm(range(c), desc="评估通道"):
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
    lpips_count = 0  # LPIPS 有效计数（-1 表示未计算，不参与平均）
    niqe_count = 0   # NIQE 有效计数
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

    print(f"评估完成。筛选范围: {selection_tag}, 实际计算通道数: {valid}")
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
    if n_plots == 1: axes = [axes]  # 防止单图时 axes 不是列表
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
    print(f"指标分布图已保存: {out}")

def save_imzml(hr_cube, reference_mzs, output_path, original_imzml_path, method='bilinear'):
    h, w, c = hr_cube.shape
    print(f"保存{method} SR结果: {h}x{w}, 通道={c}")

    min_x, min_y = 1, 1
    try:
        src = str(original_imzml_path) if original_imzml_path is not None else ""
        if src.lower().endswith('.imzml') and os.path.isfile(src):
            parser = ImzMLParser(src)
            coords = np.array(parser.coordinates)
            min_x = int(np.min(coords[:, 0]))
            min_y = int(np.min(coords[:, 1]))
            print(f"✓ 成功沿用原始imzML坐标原点: ({min_x}, {min_y})")
        else:
            print(f"⚠️ 坐标参考文件不是有效imzML，使用默认坐标原点: ({min_x}, {min_y})")
    except Exception as e:
        print(f"⚠️ 解析原始imzML坐标失败，使用默认坐标原点: ({min_x}, {min_y})")
        print(f"   失败原因: {e}")

    with ImzMLWriter(output_path, mz_dtype=np.float64, intensity_dtype=np.float32, mode="processed") as writer:
        for y in tqdm(range(h), desc="写入行"):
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
    print(f"坐标映射: (0,0)->({min_x},{min_y}) , ({w-1},{h-1})->({min_x+w-1},{min_y+h-1})")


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


def load_cube_from_source(source_path, reference_mzs, source_name="输入"):
    if not source_path:
        return None, None

    src = os.path.abspath(source_path)
    ext = os.path.splitext(src)[1].lower()
    if ext == '.imzml':
        # === [修复] PSF/R 模式智能判断：与 apply_superres_unet.py 保持一致 ===
        # 若 USE_R_PROCESSED_DATA=True 或 文件名包含 "psf"（PSF 降采样的 .imzML 常为空壳），
        # 优先尝试加载配套的 .npy（load_r_processed_data 会自动寻找 _matrix.npy），
        # 失败后再回退到普通 imzML 加载。
        if USE_R_PROCESSED_DATA or ("psf" in src.lower()):
            print(f"🔵 [{source_name}] 检测到 PSF/R 模式，优先尝试加载配套 .npy 数据...")
            cube, h, w = load_r_processed_data(src, target_mzs=reference_mzs, mz_tolerance=MZ_TOLERANCE)
            if cube is not None:
                return cube, src
            print(f"⚠️ [{source_name}] 未找到配套 .npy，回退到普通 imzML 加载...")

        cube, h, w = load_imzml_to_cube(src, reference_mzs)
        if cube is not None:
            return cube, src
        return None, src

    anchor = _resolve_r_export_anchor(src)
    cube, h, w = load_r_processed_data(anchor, target_mzs=reference_mzs, mz_tolerance=MZ_TOLERANCE)
    if cube is not None:
        return cube, anchor

    print(f"{source_name}加载失败: {src}")
    print("支持 .imzML，或 R 导出后的 .npy/.RData/_metadata.csv/_mz.txt 入口")
    return None, src

# ================= 双线性插值核心 =================
def bilinear_upsample(lr_cube, scale_factor, device=None, channel_batch=8, method='bilinear'):
    # 允许传入 str ('cpu'/'cuda') 或 torch.device；统一为 torch.device 使用
    if isinstance(device, str):
        device = torch.device(device if (device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    elif device is None:
        device = torch.device('cpu')

    H, W, C = lr_cube.shape
    outH, outW = H * scale_factor, W * scale_factor
    hr_cube = np.zeros((outH, outW, C), dtype=np.float32)
    desc = f"上采样批次({method})"
    for start in tqdm(range(0, C, channel_batch), desc=desc):
        end = min(start + channel_batch, C)
        batch = lr_cube[:, :, start:end]  # (H,W,B)
        t = torch.from_numpy(batch.transpose(2,0,1)).unsqueeze(1).to(device)  # (B,1,H,W)
        with torch.no_grad():
            if method == 'bicubic':
                up = F.interpolate(t, size=(outH, outW), mode='bicubic', align_corners=False)
            else:
                up = F.interpolate(t, size=(outH, outW), mode='bilinear', align_corners=False)
        up_np = up.squeeze(1).cpu().numpy().transpose(1,2,0)  # (outH,outW,B)
        hr_cube[:, :, start:end] = up_np
        del t, up, up_np
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return hr_cube

# ================= 参数与流程 =================
def parse_args():
    p = argparse.ArgumentParser(description="双线性/Bicubic 插值 MSI 超分辨率基线评估")
    p.add_argument('--input', type=str, help='输入LR路径（支持 .imzML/.npy/.RData/_metadata.csv/_mz.txt）')
    p.add_argument('--original_hr', type=str, help='原始HR路径（支持 .imzML/.npy/.RData/_metadata.csv/_mz.txt）')
    p.add_argument('--ref_mz', type=str, help='参考m/z数组npy文件(可选)')
    p.add_argument('--output', type=str, help='输出双线性SR imzML路径')
    p.add_argument('--scale_factor', type=int, default=DOWNSAMPLE_FACTOR, help='放大倍数(整数)')
    p.add_argument('--bin_width', type=float, default=0.01, help='自动提取m/z时的bin宽度')
    p.add_argument('--max_mzs', type=int, default=10000, help='最大m/z通道数限制')
    p.add_argument('--device', type=str, default='cuda', choices=['cuda','cpu'], help='设备')
    p.add_argument('--method', type=str, default='bilinear', choices=['bilinear','bicubic'], help='上采样方法(默认: bilinear)')
    if len(sys.argv) > 1:
        args = p.parse_args()
        required = ['input','original_hr','output','ref_mz']  # 加入 ref_mz
        miss = [r for r in required if getattr(args, r) is None]
        if miss:
            p.error("缺少必要参数: " + ', '.join('--'+m for m in miss))
        return args
    # GUI 模式
    print("GUI模式: 逐步选择文件")
    args = p.parse_args([])
    root = Tk(); root.withdraw()
    support_types = [
        ("支持的输入文件", "*.imzML *.npy *.RData *_metadata.csv *_mz.txt"),
        ("imzML文件", "*.imzML"),
        ("NumPy矩阵", "*.npy"),
        ("RData文件", "*.RData"),
        ("CSV元数据", "*_metadata.csv"),
        ("MZ文本", "*_mz.txt"),
        ("所有文件", "*.*")
    ]
    args.input = filedialog.askopenfilename(title="选择LR输入文件", filetypes=support_types)
    if not args.input: sys.exit(0)
    args.original_hr = filedialog.askopenfilename(title="选择原始HR文件(用于评估)", filetypes=support_types)
    if not args.original_hr: sys.exit(0)
    args.ref_mz = filedialog.askopenfilename(title="选择参考m/z数组文件(.npy)", filetypes=[("NumPy数组","*.npy")])
    if not args.ref_mz:
        print("未选择参考m/z数组文件，程序退出")
        sys.exit(0)
    args.output = filedialog.asksaveasfilename(title="保存SR结果imzML文件", defaultextension=".imzML", filetypes=[("imzML文件","*.imzML")])
    if not args.output: sys.exit(0)
    sf = simpledialog.askinteger("放大倍数", "请输入放大倍数(整数, >=2)", initialvalue=4, minvalue=2, maxvalue=16)
    if sf: args.scale_factor = sf

    # 新增：GUI 交互选择上采样方法（为方便 VSCode 直接运行）
    method_choice = simpledialog.askstring("上采样方法", "请选择上采样方法 (输入 bilinear 或 bicubic)", initialvalue='bilinear')
    if method_choice is None:
        method_choice = 'bilinear'
    method_choice = method_choice.strip().lower()
    if method_choice not in ['bilinear', 'bicubic']:
        messagebox.showwarning("无效选择", "无效方法，已默认使用 bilinear")
        method_choice = 'bilinear'
    args.method = method_choice

    root.destroy()
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"选择完成: LR={args.input}\nHR={args.original_hr}\nref_mz={args.ref_mz}\n输出={args.output}\nscale_factor={args.scale_factor}\n设备={args.device}\nmethod={args.method}")
    return args

def extract_reference_mzs(input_path, bin_width, max_mzs):
    print("自动提取参考 m/z ...")
    parser = ImzMLParser(input_path)
    coords = parser.coordinates
    total = len(coords)
    sample_n = min(total, 8000)
    indices = np.linspace(0, total-1, sample_n, dtype=int)
    sample_set = set()
    for i in tqdm(indices, desc="采样m/z"):
        mzs,_ = parser.getspectrum(i)
        binned = bin_mzs(mzs, bin_width)
        sample_set.update(binned)
    sample_arr = np.array(sorted(sample_set))
    est_total = len(sample_arr) * (total / sample_n)
    print(f"采样唯一m/z={len(sample_arr)}, 估计总唯一≈{int(est_total)}")
    # 全量遍历
    all_mzs = set()
    for i in tqdm(range(total), desc="遍历全量m/z+binning"):
        mzs,_ = parser.getspectrum(i)
        binned = bin_mzs(mzs, bin_width)
        all_mzs.update(binned)
        if (i+1) % 2500 == 0:
            gc.collect()
    all_arr = np.array(sorted(all_mzs))
    if len(all_arr) > max_mzs:
        idx = np.linspace(0, len(all_arr)-1, max_mzs, dtype=int)
        all_arr = all_arr[idx]
        print(f"超过最大限制，降采样到 {len(all_arr)} 通道")
    save_path = input_path.replace(".imzML","_bilinear_extracted_mzs.npy")
    np.save(save_path, all_arr)
    print(f"参考m/z保存到: {save_path}")
    return all_arr

def main():
    args = parse_args()
    device = torch.device(args.device if (args.device=='cuda' and torch.cuda.is_available()) else 'cpu')
    print(f"使用设备: {device}")
    # 统一：必须从提供的 .npy 文件加载参考 m/z（不再自动提取）
    reference_mzs = np.unique(np.load(args.ref_mz))
    print(f"加载参考 m/z 数量: {len(reference_mzs)}")

    # 与主推理脚本保持一致：R/PSF 模式下跳过 DBSCAN，确保 ref_mz 完全同源。
    if USE_R_PROCESSED_DATA:
        print(f"🔵 [R/PSF模式] 跳过 DBSCAN 聚类以保留完整分辨率，保持 {len(reference_mzs)} 个 m/z")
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
            print(f"统一聚类后参考m/z数量: {len(reference_mzs)} (容差: {mz_tolerance})")
        except Exception as e:
            print(f"m/z聚类归一失败，跳过（不影响运行）: {e}")

    print("加载LR数据立方体...")
    lr_cube, lr_source = load_cube_from_source(args.input, reference_mzs, source_name="LR数据")
    if lr_cube is None:
        print("LR数据加载失败"); return
    h, w, _ = lr_cube.shape
    print(f"LR尺寸: {h}x{w} 通道={lr_cube.shape[2]}, 目标放大: x{args.scale_factor}")
    print(f"执行上采样方法: {args.method}")
    hr_cube = bilinear_upsample(
        lr_cube,
        args.scale_factor,
        device=device,
        channel_batch=INFERENCE_CHANNEL_BATCH_SIZE,
        method=args.method
    )
    print("加载原始HR数据用于评估...")
    orig_hr_cube, hr_source = load_cube_from_source(args.original_hr, reference_mzs, source_name="原始HR")
    if orig_hr_cube is None:
        print("原始HR加载失败"); return
    print("评估指标计算（All + Top-K）...")
    eval_all = evaluate_hr_cube(hr_cube, orig_hr_cube, use_top_k=False)
    eval_top = evaluate_hr_cube(hr_cube, orig_hr_cube, use_top_k=bool(EVAL_USE_TOP_K), top_k_num=int(EVAL_TOP_K_NUM))

    def _print_eval_block(tag, ev):
        m = ev['average_metrics']
        print(f"[{tag}]")
        print(f"平均PSNR: {m['psnr']:.2f} dB")
        print(f"平均SSIM: {m['ssim']:.4f}")
        print(f"平均PCC:  {m['pcc']:.4f}")
        lpips_v = m.get('lpips', -1.0)
        if lpips_v >= 0:
            print(f"平均LPIPS: {lpips_v:.4f}")
        else:
            print("平均LPIPS: N/A")
            if _lpips_error_message:
                print(f"  └─ LPIPS不可用原因: {_lpips_error_message}")
        niqe_v = m.get('niqe', -1.0)
        if niqe_v >= 0:
            print(f"平均NIQE:  {niqe_v:.4f}")
        else:
            print("平均NIQE:  N/A")
            if _niqe_error_message:
                print(f"  └─ NIQE不可用原因: {_niqe_error_message}")
        print(f"平均MAE: {m['mae']:.6f}")
        print(f"平均MSE: {m['mse']:.6f}")
        print(f"有效通道: {ev['valid_channels']}/{ev['total_channels']}")

    print(f"\n===== {args.method.capitalize()} 插值评估结果 =====")
    _print_eval_block("All Valid", eval_all)
    print()
    _print_eval_block(eval_top['selection_tag'], eval_top)

    save_evaluation_csv(eval_all['channel_metrics'], reference_mzs, args.output, suffix='all_valid')
    save_evaluation_csv(eval_top['channel_metrics'], reference_mzs, args.output, suffix='topk')

    # 保存结果
    eval_path = args.output.replace('.imzML', f'_{args.method}_evaluation.txt')
    with open(eval_path, 'w') as f:
        f.write(f"{args.method.capitalize()} 超分辨率基线评估结果\n")
        f.write("============================\n")
        f.write(f"LR文件: {args.input}\n")
        f.write(f"LR解析源: {lr_source}\n")
        f.write(f"原始HR文件: {args.original_hr}\n")
        f.write(f"原始HR解析源: {hr_source}\n")
        f.write(f"输出SR文件: {args.output}\n")
        f.write(f"放大倍数: {args.scale_factor}\n\n")

        def _write_eval_block(fh, tag, ev):
            ma = ev['average_metrics']
            fh.write(f"[{tag}]\n")
            fh.write(f"平均PSNR: {ma['psnr']:.4f} dB\n")
            fh.write(f"平均SSIM: {ma['ssim']:.4f}\n")
            fh.write(f"平均PCC:  {ma['pcc']:.4f}\n")
            lpv = ma.get('lpips', -1.0)
            if lpv >= 0:
                fh.write(f"平均LPIPS: {lpv:.4f}\n")
            else:
                fh.write("平均LPIPS: N/A\n")
                if _lpips_error_message:
                    fh.write(f"LPIPS不可用原因: {_lpips_error_message}\n")
            nqv = ma.get('niqe', -1.0)
            if nqv >= 0:
                fh.write(f"平均NIQE:  {nqv:.4f}\n")
            else:
                fh.write("平均NIQE:  N/A\n")
                if _niqe_error_message:
                    fh.write(f"NIQE不可用原因: {_niqe_error_message}\n")
            fh.write(f"平均MAE: {ma['mae']:.6f}\n")
            fh.write(f"平均MSE: {ma['mse']:.6f}\n")
            fh.write(f"有效通道: {ev['valid_channels']}/{ev['total_channels']}\n\n")

        _write_eval_block(f, "All Valid", eval_all)
        _write_eval_block(f, eval_top['selection_tag'], eval_top)
    print(f"评估结果已保存: {eval_path}")
    # 是否绘图
    if len(sys.argv) == 1:
        root = Tk(); root.withdraw()
        plot_opt = messagebox.askyesno("绘制指标分布", "是否生成各通道指标小提琴分布图？")
        root.destroy()
    else:
        plot_opt = True
    if plot_opt:
        plot_channel_metrics(eval_all['channel_metrics'], args.output, f"{args.method}_all")
        plot_channel_metrics(eval_top['channel_metrics'], args.output, f"{args.method}_topk")
    # 保存插值生成的SR为imzML
    print(f"保存{args.method} SR结果到imzML...")
    save_imzml(hr_cube, reference_mzs, args.output, args.input, method=args.method)
    print("完成。")

if __name__ == "__main__":
    main()