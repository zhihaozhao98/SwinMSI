# --- repo-root path bootstrap (auto-added for the train/evaluation/preprocess layout) ---
import os as _os, sys as _sys
_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
# --- end bootstrap ---

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
from pyimzml.ImzMLParser import ImzMLParser
from models.unet import DiffusionSuperResolution
from data_utils import load_imzml_to_cube
from data_utils.dataset import load_r_processed_data
import gc
import sys
import csv
import json
import scipy.ndimage as ndimage
from tkinter import filedialog, Tk, messagebox, simpledialog
from config import (
    EVAL_SORT_METRIC, EVAL_USE_TOP_K, EVAL_TOP_K_NUM,
    EVAL_PROTOCOL, EVAL_MOSR_HOTSPOT_PERCENTILE,
    DOWNSAMPLE_FACTOR, NORM_STRATEGY, GLOBAL_SCALE_FACTOR, PATCH_SIZE_LR,
    DIFFUSION_ETA, DIFFUSION_SAMPLING_STEPS, INFERENCE_CHANNEL_BATCH_SIZE,
    LOG_EXPAND_RATIO, MZ_TOLERANCE, MSI_ZERO_MASK_THRESHOLD, LOG_HIGH_CLIP,
    INFERENCE_EMPTY_CHANNEL_MIN_ACTIVE_RATIO, DESPIKE_MEDIAN_K,
    INFERENCE_LR_INTENSITY_GATE, INFERENCE_LR_GATE_POWER, SAVE_MIN_INTENSITY,
    SAVE_RELATIVE_MIN_INTENSITY_RATIO, SAVE_TOP_K_PER_PIXEL,
    ENABLE_INTENSITY_CALIBRATION, INTENSITY_CALIBRATION_MODE,
    ENABLE_AUTO_INTENSITY_ALIGNMENT,
    AUTO_INTENSITY_ALIGN_THRESHOLD,
    AUTO_INTENSITY_ALIGN_FACTOR,
    AUTO_INTENSITY_ALIGN_RESTORE_ON_SAVE,
    ENABLE_FILEWISE_GLOBAL_SCALE,
    FILEWISE_GLOBAL_SCALE_HIGH_CLIP,
    FILEWISE_GLOBAL_SCALE_MIN,
    DOWNSAMPLE_FACTOR,
    PATCH_SIZE_LR

)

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


# avoid the OpenMP duplicate-runtime error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# --- config ---
PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
OVERLAP_FACTOR = 0.25
STEP_LR = int(PATCH_SIZE_LR * (1 - OVERLAP_FACTOR))
STEP_HR = int(PATCH_SIZE_HR * (1 - OVERLAP_FACTOR))


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate super-resolution model performance')
    parser.add_argument('--lr', type=str, required=False, help='LR input path (.imzML/.npy/.RData/_metadata.csv/_mz.txt)')
    parser.add_argument('--hr', type=str, required=False, help='HR reference path (.imzML/.npy/.RData/_metadata.csv/_mz.txt)')
    parser.add_argument('--pred', type=str, required=False, help='prediction path to evaluate (.imzML/.npy/.RData/_metadata.csv/_mz.txt)')
    parser.add_argument('--ref_mz', type=str, required=False, help='reference m/z array path')
    parser.add_argument('--model', type=str, required=False, help='model checkpoint path')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='device')
    parser.add_argument('--output_dir', type=str, required=False, help='output directory')

    # with no arguments, fall back to GUI mode
    if len(sys.argv) == 1:
        print("starting GUI mode...")

        args = parser.parse_args([])
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

        root = Tk()
        root.withdraw()

        # choose the evaluation mode
        mode_options = [
            "1. directly compare two imzML files (reference GT vs prediction)",
            "2. generate the predicted HR from LR with a model and evaluate (needs LR, HR and the model)",
        ]

        mode = simpledialog.askinteger(
            "evaluation mode",
            "choose an evaluation mode:\n\n" + "\n".join(mode_options),
            minvalue=1, maxvalue=2
        )

        if mode is None:
            print("no evaluation mode selected, exiting")
            sys.exit(0)

        if mode == 1:
            print("direct comparison mode selected")
            support_types = [
                ("supported evaluation files", "*.imzML *.npy *.RData *_metadata.csv *_mz.txt"),
                ("imzML files", "*.imzML"),
                ("NumPy matrix", "*.npy"),
                ("RData files", "*.RData"),
                ("CSV metadata", "*_metadata.csv"),
                ("m/z text", "*_mz.txt"),
                ("all files", "*.*"),
            ]

            print("select the reference HR file (ground truth)...")
            args.hr = filedialog.askopenfilename(title="select the reference imzML (GT)",
                                              filetypes=support_types)
            if not args.hr:
                sys.exit(0)

            print("select the prediction file to evaluate...")
            args.pred = filedialog.askopenfilename(title="select the prediction imzML",
                                                filetypes=support_types)
            if not args.pred:
                sys.exit(0)

        elif mode == 2:
            print("generate-and-evaluate-from-LR mode selected")
            support_types = [
                ("supported evaluation files", "*.imzML *.npy *.RData *_metadata.csv *_mz.txt"),
                ("imzML files", "*.imzML"),
                ("NumPy matrix", "*.npy"),
                ("RData files", "*.RData"),
                ("CSV metadata", "*_metadata.csv"),
                ("m/z text", "*_mz.txt"),
                ("all files", "*.*"),
            ]

            print("select the LR input file...")
            args.lr = filedialog.askopenfilename(title="select the LR imzML",
                                              filetypes=support_types)
            if not args.lr:
                sys.exit(0)

            print("select the original HR reference file...")
            args.hr = filedialog.askopenfilename(title="select the original HR imzML",
                                              filetypes=support_types)
            if not args.hr:
                sys.exit(0)

            print("select the trained model file...")
            args.model = filedialog.askopenfilename(title="select the trained model file",
                                                 filetypes=[("PyTorch model", "*.pth")])
            if not args.model:
                sys.exit(0)

        # choose the reference m/z array
        print("select the reference m/z array file...")
        args.ref_mz = filedialog.askopenfilename(title="select the reference m/z array",
                                             filetypes=[("NumPy array", "*.npy")])
        if not args.ref_mz:
            sys.exit(0)

        # choose the output directory
        print("select the output directory...")
        args.output_dir = filedialog.askdirectory(title="select the output directory")
        if not args.output_dir:
            print("no output directory selected, using the current directory")
            args.output_dir = "."

        root.destroy()
        return args, mode
    else:
        args = parser.parse_args()
        # infer the evaluation mode from the provided arguments
        if args.hr and args.pred:
            return args, 1  # compare reference HR and prediction
        elif args.lr and args.hr and args.model:
            return args, 2  # generate the predicted HR from LR and evaluate
        else:
            parser.error("provide a valid argument combination: either --hr and --pred, or --lr, --hr and --model")


# --- helpers ported from apply_superres_unet.py ---

def _align_and_filter_state_dict(model, state_dict):
    """Robust model-weight loading helper."""
    model_state_dict = model.state_dict()
    filtered_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'): k = k[7:]
        if k in model_state_dict:
            if v.shape == model_state_dict[k].shape:
                filtered_state_dict[k] = v
    return filtered_state_dict


def load_model(model_path, device):
    """Load a model and read its training config (ported from apply_superres_unet.py)."""
    import warnings
    import inspect
    import models.unet as unet_mod

    def _patch_gaussian_diffusion_kwargs_compat():
        gd = getattr(unet_mod, "GaussianDiffusion", None)
        if gd is None or getattr(gd, "__name__", "") == "GaussianDiffusionCompat": return
        orig_gd = gd
        try:
            sig = inspect.signature(orig_gd.__init__)
            accepted = {k for k in sig.parameters.keys() if k != "self"}
        except Exception: accepted = None
        def GaussianDiffusionCompat(*args, **kwargs):
            if accepted is None: return orig_gd(*args, **kwargs)
            filtered = {k: v for k, v in kwargs.items() if k in accepted}
            return orig_gd(*args, **filtered)
        unet_mod.GaussianDiffusion = GaussianDiffusionCompat

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model_info = torch.load(model_path, map_location=device)
            if isinstance(model_info, dict) and 'state_dict' in model_info:
                state_dict = model_info['state_dict']
                config = dict(model_info.get('config', {}))
                global_norm_from_ckpt = model_info.get('global_norm', None)
                file_log_params = config.get('file_log_params', model_info.get('file_log_params', {}))
            else:
                state_dict = model_info if isinstance(model_info, dict) else model_info
                config = {}
                global_norm_from_ckpt = None
                file_log_params = {}

            norm_strategy = config.get('norm_strategy', NORM_STRATEGY)
            global_scale_factor = config.get('global_scale_factor', GLOBAL_SCALE_FACTOR)
            sr_factor = int(config.get('sr_factor', config.get('upscale_factor', DOWNSAMPLE_FACTOR)))
            downsample_method = config.get('downsample_method', 'skip')
            model_config = config.get('model_config', {})
            dropout_rate = model_config.get('dropout_rate', config.get('dropout_rate', 0.0))

            # BBDM config
            try: from config import USE_BBDM as USE_BBDM_CFG
            except Exception: USE_BBDM_CFG = False
            use_bbdm = bool(config.get('use_bbdm', USE_BBDM_CFG))
            bbdm_model_mean_type = config.get('bbdm_model_mean_type', 'epsilon')
            bbdm_model_var_type = config.get('bbdm_model_var_type', 'fixed_small')

            timesteps = config.get('diffusion_timesteps', config.get('timesteps', 1000))
            beta_schedule = config.get('beta_schedule', 'cosine')

            print(f"loaded model config: SR={sr_factor}x, norm={norm_strategy}, BBDM={use_bbdm}")

            _patch_gaussian_diffusion_kwargs_compat()
            model = DiffusionSuperResolution(
                n_channels_out=1,
                upscale_factor=sr_factor,
                dropout_rate=dropout_rate,
                timesteps=timesteps,
                beta_schedule=beta_schedule,
                use_bbdm=use_bbdm,
                model_mean_type=bbdm_model_mean_type,
                model_var_type=bbdm_model_var_type
            )
            model.to(device); model.eval()

            try:
                model.load_state_dict(state_dict, strict=True)
            except RuntimeError:
                filtered_sd = _align_and_filter_state_dict(model, state_dict)
                model.load_state_dict(filtered_sd, strict=False)
                print("loaded weights in compatibility mode")

            return model, norm_strategy, global_scale_factor, sr_factor, downsample_method, file_log_params, global_norm_from_ckpt

        except Exception as e:
            print(f"error loading model: {str(e)}")
            return None, NORM_STRATEGY, GLOBAL_SCALE_FACTOR, DOWNSAMPLE_FACTOR, 'skip', {}, None


def compute_global_minmax(lr_cube, mask_thr=1e-6, high_clip=99.5):
    vals = lr_cube[lr_cube > mask_thr]
    if vals.size == 0: return 0.0, 1.0
    vmin = float(vals.min())
    vmax = float(np.percentile(vals, high_clip))
    if vmax <= vmin: vmax = vmin + 1.0
    return vmin, vmax


def load_global_norm_json(path="global_norm_params.json"):
    if not os.path.isfile(path): return None
    try:
        with open(path, 'r') as f: d = json.load(f)
        return d
    except Exception: return None


def _resolve_r_export_anchor(source_path):
    """Normalize a .npy/.RData/_metadata.csv/_mz.txt entry to a readable anchor."""
    p = os.path.abspath(source_path)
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
    """Load an imzML file or an R-exported entry (.npy/.RData/_metadata.csv/_mz.txt)."""
    if not source_path:
        return None, 0, 0, None

    src = os.path.abspath(source_path)
    ext = os.path.splitext(src)[1].lower()

    if ext == '.imzml':
        cube, h, w = load_imzml_to_cube(src, reference_mzs)
        return cube, h, w, src

    anchor = _resolve_r_export_anchor(src)
    cube, h, w = load_r_processed_data(anchor, target_mzs=reference_mzs, mz_tolerance=MZ_TOLERANCE)
    if cube is None:
        print(f"{source_name} load failed: {src}")
        print("supported: .imzML, or R-exported .npy/.RData/_metadata.csv/_mz.txt entry.")
        return None, 0, 0, src

    return cube, h, w, anchor


def apply_model_to_image(model, lr_cube, patch_size, step, batch_size, device,
                         downsample_method='skip',
                         downsample_factor=None,
                         norm_strategy=None,
                         global_scale_factor=None,
                         global_max_log_override=None,
                         sampling_steps=None,
                         eta=None,
                         allow_norm_fallback=False,
                         global_norm=None):
    """Whole-image inference: per-channel normalization + batched reconstruction
    (ported from apply_superres_unet.py)."""
    if downsample_factor is None: downsample_factor = DOWNSAMPLE_FACTOR
    if norm_strategy is None: norm_strategy = NORM_STRATEGY
    if global_scale_factor is None: global_scale_factor = GLOBAL_SCALE_FACTOR

    if hasattr(model, "update_sr_factor"):
        current_factor = getattr(model, 'sr_factor', None)
        if current_factor != downsample_factor:
            model.update_sr_factor(downsample_factor)
            model.to(device).eval()

    is_diffusion_model = isinstance(model, DiffusionSuperResolution)
    sampling_steps_use = sampling_steps if sampling_steps is not None else DIFFUSION_SAMPLING_STEPS
    eta_use = eta if eta is not None else DIFFUSION_ETA
    if is_diffusion_model and hasattr(model.diffusion, 'sampling_steps'):
        model.diffusion.sampling_steps = sampling_steps_use

    h_orig, w_orig, c = lr_cube.shape
    pad_h = (16 - h_orig % 16) % 16
    pad_w = (16 - w_orig % 16) % 16
    padded_lr_cube = np.pad(lr_cube, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant', constant_values=0)
    h_padded, w_padded, _ = padded_lr_cube.shape
    hr_h_padded = h_padded * downsample_factor
    hr_w_padded = w_padded * downsample_factor
    hr_cube = np.zeros((hr_h_padded, hr_w_padded, c), dtype=np.float32)

    # precompute the normalization parameters
    norm_ctx = {'strategy': norm_strategy, 'eps': 1e-8}
    if norm_strategy == 'log_unified_diffusion_norm':
        file_max = float(np.percentile(lr_cube, LOG_HIGH_CLIP))
        train_log_max = 1.0
        if global_norm and 'log_unified' in global_norm:
            train_log_max = global_norm['log_unified']['global_log_max']
        else:
            train_log_max = np.log(file_max + 1.0 + 1e-8)

        current_file_max_log = np.log(file_max + 1.0 + 1e-8)
        final_max_log = max(train_log_max, current_file_max_log) * 1.05
        norm_ctx['log_max'] = final_max_log
    elif norm_strategy == 'global_scale':
        vals = lr_cube[lr_cube > MSI_ZERO_MASK_THRESHOLD]
        file_linear_p = float(np.percentile(vals, float(FILEWISE_GLOBAL_SCALE_HIGH_CLIP))) if vals.size > 0 else 1.0
        file_sqrt = float(max(FILEWISE_GLOBAL_SCALE_MIN, np.sqrt(max(file_linear_p, 0.0))))

        trained_sqrt = None
        if global_norm and 'sqrt_unified' in global_norm:
            trained_sqrt = global_norm['sqrt_unified'].get('global_sqrt_max')

        if ENABLE_FILEWISE_GLOBAL_SCALE:
            norm_ctx['sqrt_max'] = file_sqrt
        elif trained_sqrt is None:
            norm_ctx['sqrt_max'] = file_sqrt
        else:
            norm_ctx['sqrt_max'] = trained_sqrt

    CHANNEL_BATCH_SIZE = INFERENCE_CHANNEL_BATCH_SIZE
    for batch_start in tqdm(range(0, c, CHANNEL_BATCH_SIZE), desc=f"processing channel batches"):
        batch_end = min(batch_start + CHANNEL_BATCH_SIZE, c)
        batch_channels = range(batch_start, batch_end)
        batch_inputs, batch_denorm_params, batch_has_data = [], [], []
        batch_raw_sums = []

        for channel_idx in batch_channels:
            channel_image = padded_lr_cube[:, :, channel_idx]
            batch_raw_sums.append(float(channel_image.sum()))
            lr_mask = channel_image > MSI_ZERO_MASK_THRESHOLD
            active_ratio = float(lr_mask.mean())
            has_data = (float(channel_image.max()) > MSI_ZERO_MASK_THRESHOLD) and (active_ratio >= INFERENCE_EMPTY_CHANNEL_MIN_ACTIVE_RATIO)
            batch_has_data.append(has_data)

            if not has_data:
                batch_inputs.append(None); batch_denorm_params.append(None)
                continue

            input_tensor = torch.from_numpy(channel_image.astype(np.float32)).unsqueeze(0).unsqueeze(0)
            denorm_params = None

            if norm_strategy == 'global_scale':
                s_max = norm_ctx['sqrt_max']
                sqrts = torch.sqrt(input_tensor)
                v = sqrts / (s_max + 1e-8)
                input_tensor = torch.clamp(v * 2 - 1, -1, 1).float()
                denorm_params = ('global_scale', s_max)
            elif norm_strategy == 'log_unified_diffusion_norm':
                logs = torch.log(input_tensor + 1.0 + norm_ctx['eps'])
                logs = torch.clamp(logs, max=norm_ctx['log_max'])
                v = logs / (norm_ctx['log_max'] + 1e-8)
                input_tensor = torch.clamp(v * 2 - 1, -1, 1).float()
                denorm_params = ('log_unified', norm_ctx['log_max'], norm_ctx['eps'])
            else:
                # fallback min-max
                mn = float(input_tensor.min()); mx = float(input_tensor.max())
                v = (input_tensor - mn)/(mx - mn + 1e-8)
                input_tensor = torch.clamp(v*2 - 1, -1, 1).float()
                denorm_params = ('minmax', mn, mx)

            batch_inputs.append(input_tensor); batch_denorm_params.append(denorm_params)

        if any(inp is not None for inp in batch_inputs):
            with torch.no_grad():
                valid_inputs = [inp for inp in batch_inputs if inp is not None]
                lr_batch = torch.cat(valid_inputs, dim=0).to(device).float().contiguous()
                hr_norm = model.super_resolution(
                    lr_image=lr_batch,
                    sampler='ddim',
                    num_sampling_steps=sampling_steps_use if is_diffusion_model else None,
                    eta=eta_use if is_diffusion_model else None,
                    verbose=False,
                    target_hr_size=(hr_h_padded, hr_w_padded),
                ).float().cpu()

                bidx = 0
                for ci, has_data in enumerate(batch_has_data):
                    if not has_data: continue
                    denorm_params = batch_denorm_params[ci]
                    raw_out = hr_norm[bidx, 0]
                    out_norm = torch.clamp(raw_out, -1.0, 1.0)
                    tag = denorm_params[0] if denorm_params else None

                    if tag == 'global_scale':
                        _, s_max = denorm_params
                        out01 = (out_norm + 1.0) * 0.5
                        out_int = (out01 * s_max) ** 2
                    elif tag == 'log_unified':
                        _, log_max, eps = denorm_params
                        out01 = (out_norm + 1.0) * 0.5
                        out_int = torch.exp(out01 * log_max) - 1.0 - eps
                        out_int = torch.clamp(out_int, min=0.0)
                    else:
                        out_int = torch.clamp(out_norm, min=0.0)  # fallback

                    # intensity calibration
                    if ENABLE_INTENSITY_CALIBRATION and batch_inputs[ci] is not None:
                        try:
                            lr_sum = batch_raw_sums[ci]
                            expected_hr_sum = lr_sum * (downsample_factor ** 2)
                            current_hr_sum = out_int.sum().item() + 1e-8
                            ratio = current_hr_sum / expected_hr_sum
                            if 0.5 < ratio < 2.0: out_int = out_int / ratio
                            elif ratio <= 0.5: out_int = out_int * min(1.0 / (ratio + 1e-8), 5.0)
                            elif ratio >= 2.0: out_int = out_int / ratio
                        except Exception: pass

                    hr_cube[..., batch_start + ci] = out_int.numpy()
                    bidx += 1

        if (batch_start // CHANNEL_BATCH_SIZE) % 10 == 0:
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            gc.collect()

    return hr_cube[0:h_orig * downsample_factor, 0:w_orig * downsample_factor, :]


def calculate_image_quality_score(image, method='intensity'):
    """Quality score of a single ion image, used for ranking."""
    if image is None:
        return 0.0

    total_intensity = np.sum(image)

    if method == 'intensity':
        return total_intensity

    elif method == 'structure':
        threshold = np.max(image) * 0.01
        binary_mask = image > threshold
        pixel_count = np.sum(binary_mask)

        if pixel_count == 0:
            return 0.0

        labeled_mask, num_components = ndimage.label(binary_mask, structure=ndimage.generate_binary_structure(2, 1))

        if num_components == 0:
            return 0.0

        component_sizes = ndimage.sum(binary_mask, labeled_mask, range(1, num_components + 1))
        max_component_size = np.max(component_sizes) if len(component_sizes) > 0 else 0

        connectivity_ratio = max_component_size / (pixel_count + 1e-8)
        score = total_intensity * connectivity_ratio
        return score

    return 0.0


def calculate_metrics(original, prediction, mask=None):
    """Compute image-quality metrics according to EVAL_PROTOCOL.

    - legacy_masked: the original masked evaluation.
    - mosr: MOSR/BasicSR convention (whole image + p-percentile hotspot removal + [0,255] PSNR/SSIM).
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
        orig_norm_01 = img_orig_255 / 255.0
        pred_norm_01 = img_pred_255 / 255.0
    else:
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
        mse = np.mean((orig_valid - pred_valid) ** 2)
        mae = np.mean(np.abs(orig_valid - pred_valid))
        psnr = 20 * np.log10(orig_max) - 10 * np.log10(mse) if mse > 0 else 100.0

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
        'psnr': psnr,
        'ssim': ssim_value,
        'mae': mae,
        'mse': mse,
        'pcc': pcc_value,
        'lpips': lpips_value,
        'niqe': niqe_value
    }


def evaluate_hr_cube(hr_cube, original_hr_cube=None, use_top_k=None, top_k_num=None):
    """Evaluate an HR ion-image cube. hr_cube = prediction, original_hr_cube = ground truth."""
    if original_hr_cube is None:
        return {}

    h, w, c = hr_cube.shape
    orig_h, orig_w, orig_c = original_hr_cube.shape

    if h != orig_h or w != orig_w or c != orig_c:
        print(f"warning: cropping to align: ({h}x{w}x{c}) vs ({orig_h}x{orig_w}x{orig_c})")
        min_h, min_w, min_c = min(h, orig_h), min(w, orig_w), min(c, orig_c)
        hr_cube = hr_cube[:min_h, :min_w, :min_c]
        original_hr_cube = original_hr_cube[:min_h, :min_w, :min_c]

    h, w, c = hr_cube.shape
    detailed_results = []

    if use_top_k is None:
        use_top_k = bool(EVAL_USE_TOP_K)
    if top_k_num is None:
        top_k_num = int(EVAL_TOP_K_NUM)

    print(f"evaluating {c} channels (selection: {EVAL_SORT_METRIC if use_top_k else 'ALL'})...")
    print(f"protocol: {EVAL_PROTOCOL} (MOSR hotspot percentile={EVAL_MOSR_HOTSPOT_PERCENTILE})")

    for i in tqdm(range(c), desc="computing metrics"):
        hr_channel = hr_cube[:, :, i]
        orig_channel = original_hr_cube[:, :, i]

        ch_max = orig_channel.max()
        q_score = calculate_image_quality_score(orig_channel, method=EVAL_SORT_METRIC)

        if ch_max <= 1e-6:
            metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': -1.0, 'niqe': -1.0}
            detailed_results.append({'metrics': metrics, 'quality_score': 0.0, 'channel_idx': i})
            continue

        protocol = str(EVAL_PROTOCOL).strip().lower()
        if protocol == 'mosr':
            # MOSR convention: whole-image evaluation, no foreground mask
            metrics = calculate_metrics(orig_channel, hr_channel, mask=None)
        else:
            threshold = ch_max * 0.001
            mask = orig_channel > threshold

            if mask.sum() < 5:
                metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': -1.0, 'niqe': -1.0}
            else:
                metrics = calculate_metrics(orig_channel, hr_channel, mask)

        detailed_results.append({
            'metrics': metrics,
            'quality_score': q_score,
            'channel_idx': i
        })

    detailed_results.sort(key=lambda x: x['quality_score'], reverse=True)

    total_valid = len([r for r in detailed_results if r['metrics']['psnr'] > 0])

    if use_top_k:
        top_k = min(top_k_num, total_valid)
        print(f"selecting the Top {top_k} channels (total valid: {total_valid}) for averaging...")
        selected_results = detailed_results[:top_k]
        selection_tag = f"Top {top_k}"
    else:
        selected_results = [r for r in detailed_results if r['metrics']['psnr'] > 0]
        selection_tag = "All Valid"

    avg_metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': 0.0, 'niqe': 0.0}
    count = 0
    lpips_count = 0
    niqe_count = 0
    final_channel_metrics = []

    for item in selected_results:
        m = item['metrics']
        if m['psnr'] > 0:
            for k in avg_metrics:
                if k in ('lpips', 'niqe'):
                    continue
                avg_metrics[k] += m.get(k, 0.0)
            if m.get('lpips', -1.0) >= 0:
                avg_metrics['lpips'] += m['lpips']
                lpips_count += 1
            if m.get('niqe', -1.0) >= 0:
                avg_metrics['niqe'] += m['niqe']
                niqe_count += 1
            m_out = m.copy()
            m_out['channel_idx'] = item['channel_idx']
            m_out['quality_score'] = item['quality_score']
            final_channel_metrics.append(m_out)
            count += 1

    if count > 0:
        for k in avg_metrics:
            if k in ('lpips', 'niqe'):
                continue
            avg_metrics[k] /= count
        avg_metrics['lpips'] = avg_metrics['lpips'] / lpips_count if lpips_count > 0 else -1.0
        avg_metrics['niqe'] = avg_metrics['niqe'] / niqe_count if niqe_count > 0 else -1.0

    print(f"evaluation done. selection: {selection_tag}, channels computed: {count}")

    return {
        'type': 'full_comparison',
        'average_metrics': avg_metrics,
        'channel_metrics': final_channel_metrics,
        'valid_channels': count,
        'total_channels': c,
        'selection_tag': selection_tag
    }


def save_evaluation_csv(channel_metrics, reference_mzs, output_dir, suffix=None):
    """Save detailed per-channel evaluation results to CSV."""
    suffix_tag = f"_{suffix}" if suffix else ""
    csv_path = os.path.join(output_dir, f'evaluation_details{suffix_tag}.csv')
    print(f"saving detailed evaluation to CSV: {csv_path}")

    try:
        with open(csv_path, 'w', newline='') as csvfile:
            fieldnames = ['Channel Index', 'm/z', 'PSNR', 'SSIM', 'PCC', 'LPIPS', 'NIQE', 'MAE', 'MSE', 'Quality Score']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            writer.writeheader()
            for item in channel_metrics:
                idx = item.get('channel_idx')
                mz_val = reference_mzs[idx] if idx is not None and idx < len(reference_mzs) else 0.0

                writer.writerow({
                    'Channel Index': idx,
                    'm/z': f"{mz_val:.4f}",
                    'PSNR': f"{item['psnr']:.4f}",
                    'SSIM': f"{item['ssim']:.4f}",
                    'PCC': f"{item.get('pcc', 0):.4f}",
                    'LPIPS': f"{item.get('lpips', -1.0):.4f}" if item.get('lpips', -1.0) >= 0 else 'N/A',
                    'NIQE': f"{item.get('niqe', -1.0):.4f}" if item.get('niqe', -1.0) >= 0 else 'N/A',
                    'MAE': f"{item['mae']:.6f}",
                    'MSE': f"{item['mse']:.6f}",
                    'Quality Score': f"{item.get('quality_score', 0):.4f}"
                })
        print(f"CSV saved.")
    except Exception as e:
        print(f"failed to save CSV: {e}")


def plot_channel_metrics(channel_metrics, output_dir, suffix=None):
    """Draw the metric distribution figure."""
    psnr_all = [m['psnr'] for m in channel_metrics if m['psnr'] > 0]
    ssim_all = [m['ssim'] for m in channel_metrics if m['ssim'] is not None and m['ssim'] > 0]
    pcc_all = [m.get('pcc', 0) for m in channel_metrics if m['psnr'] > 0]
    lpips_all = [m.get('lpips', -1.0) for m in channel_metrics if m['psnr'] > 0 and m.get('lpips', -1.0) >= 0]
    niqe_all = [m.get('niqe', -1.0) for m in channel_metrics if m['psnr'] > 0 and m.get('niqe', -1.0) >= 0]
    mae_all = [m['mae'] for m in channel_metrics if m['mae'] < float('inf')]
    mse_all = [m['mse'] for m in channel_metrics if m['mse'] < float('inf')]

    has_lpips = len(lpips_all) > 0
    has_niqe = len(niqe_all) > 0
    ncols = 5 + (1 if has_lpips else 0) + (1 if has_niqe else 0)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 6))
    if ncols == 1:
        axes = [axes]
    fig.suptitle('Channel Metrics Distribution', fontsize=16)

    def _violin(ax, data, title, ylabel, fmt='.4f'):
        if not data:
            ax.set_title(f'{title} (N/A)')
            ax.set_xticks([1])
            ax.set_xticklabels(['All'])
            ax.grid(True, alpha=0.3)
            return
        ax.violinplot([data], showmeans=True, showmedians=True)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks([1])
        ax.set_xticklabels(['All'])
        ax.grid(True, alpha=0.3)
        ax.text(0.05, 0.95, f'Avg: {np.mean(data):{fmt}}', transform=ax.transAxes, fontsize=10, va='top')

    idx = 0
    _violin(axes[idx], psnr_all, 'PSNR (dB)', 'PSNR', '.2f'); idx += 1
    _violin(axes[idx], ssim_all, 'SSIM', 'SSIM', '.4f'); idx += 1
    _violin(axes[idx], pcc_all, 'PCC', 'PCC', '.4f'); idx += 1
    if has_lpips:
        _violin(axes[idx], lpips_all, 'LPIPS', 'LPIPS', '.4f'); idx += 1
    if has_niqe:
        _violin(axes[idx], niqe_all, 'NIQE', 'NIQE', '.4f'); idx += 1
    _violin(axes[idx], mae_all, 'MAE', 'MAE', '.6f'); idx += 1
    _violin(axes[idx], mse_all, 'MSE', 'MSE', '.6f')

    plt.tight_layout()
    suffix_tag = f"_{suffix}" if suffix else ""
    plot_path = os.path.join(output_dir, f'channel_metrics{suffix_tag}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"metric distribution figure saved to: {plot_path}")


def print_eval_summary(title, eval_results):
    m = eval_results['average_metrics']
    print(f"{title}:")
    print(f"  mean PSNR: {m['psnr']:.2f} dB")
    print(f"  mean SSIM: {m['ssim']:.4f}")
    print(f"  mean PCC:  {m.get('pcc', 0):.4f}")
    lpv = m.get('lpips', -1.0)
    if lpv >= 0:
        print(f"  mean LPIPS: {lpv:.4f}")
    else:
        print("  mean LPIPS: N/A")
        if _lpips_error_message:
            print(f"    └─ LPIPS unavailable: {_lpips_error_message}")
    nqv = m.get('niqe', -1.0)
    if nqv >= 0:
        print(f"  mean NIQE:  {nqv:.4f}")
    else:
        print("  mean NIQE:  N/A")
        if _niqe_error_message:
            print(f"    └─ NIQE unavailable: {_niqe_error_message}")
    print(f"  mean MAE: {m['mae']:.6f}")
    print(f"  mean MSE: {m['mse']:.6f}")
    print(f"  valid channels: {eval_results['valid_channels']}/{eval_results['total_channels']}")


def _write_eval_block_to_file(fh, tag, ev):
    ma = ev['average_metrics']
    fh.write(f"[{tag}]\n")
    fh.write(f"mean PSNR: {ma['psnr']:.4f} dB\n")
    fh.write(f"mean SSIM: {ma['ssim']:.4f}\n")
    fh.write(f"mean PCC:  {ma.get('pcc', 0):.4f}\n")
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


def write_dual_eval_report(report_path, source_info_lines, eval_all, eval_top):
    with open(report_path, 'w') as f:
        f.write("super-resolution / comparison evaluation\n")
        f.write("====================\n\n")
        for line in source_info_lines:
            f.write(f"{line}\n")
        f.write("\n")
        _write_eval_block_to_file(f, "All Valid", eval_all)
        _write_eval_block_to_file(f, f"Top-K: {eval_top['selection_tag']}", eval_top)


def main():
    try:
        args, mode = parse_args()

        device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
        print(f"using device: {device}")

        reference_mzs = np.load(args.ref_mz)
        print(f"loaded {len(reference_mzs)} reference m/z values")

        if mode == 1:  # compare two files
            print("mode 1: direct comparison (ground truth vs prediction)")

            print(f"loading the reference file (GT): {args.hr}")
            hr_cube, hr_h, hr_w, hr_src = load_cube_from_source(args.hr, reference_mzs, source_name="reference GT")
            if hr_cube is None:
                print("reference file load failed, cannot continue")
                return

            print(f"loading the prediction file: {args.pred}")
            pred_cube, pred_h, pred_w, pred_src = load_cube_from_source(args.pred, reference_mzs, source_name="prediction")
            if pred_cube is None:
                print("prediction file load failed, cannot continue")
                return

            # center crop to align
            h_target = min(hr_h, pred_h)
            w_target = min(hr_w, pred_w)

            if h_target != hr_h or w_target != hr_w:
                print(f"cropping reference: {hr_h}x{hr_w} -> {h_target}x{w_target}")
                h_start = (hr_h - h_target) // 2
                w_start = (hr_w - w_target) // 2
                hr_cube = hr_cube[h_start : h_start + h_target, w_start : w_start + w_target, :]

            if h_target != pred_h or w_target != pred_w:
                print(f"cropping prediction: {pred_h}x{pred_w} -> {h_target}x{w_target}")
                h_start = (pred_h - h_target) // 2
                w_start = (pred_w - w_target) // 2
                pred_cube = pred_cube[h_start : h_start + h_target, w_start : w_start + w_target, :]

            print("evaluating...")
            # note: evaluate_hr_cube(prediction, ground_truth)
            eval_all = evaluate_hr_cube(pred_cube, hr_cube, use_top_k=False)
            eval_top = evaluate_hr_cube(pred_cube, hr_cube, use_top_k=True, top_k_num=EVAL_TOP_K_NUM)

            os.makedirs(args.output_dir, exist_ok=True)

            print("\n===== evaluation results =====")
            print_eval_summary("All Valid", eval_all)
            print_eval_summary(eval_top.get('selection_tag', 'Top-K'), eval_top)

            save_evaluation_csv(eval_all['channel_metrics'], reference_mzs, args.output_dir, suffix='all_valid')
            save_evaluation_csv(eval_top['channel_metrics'], reference_mzs, args.output_dir, suffix='topk')

            write_dual_eval_report(
                os.path.join(args.output_dir, "evaluation_summary.txt"),
                [
                    f"reference file: {args.hr}",
                    f"reference source: {hr_src}",
                    f"prediction file: {args.pred}",
                    f"prediction source: {pred_src}",
                ],
                eval_all,
                eval_top,
            )

            plot_channel_metrics(eval_all['channel_metrics'], args.output_dir, suffix='all_valid')
            plot_channel_metrics(eval_top['channel_metrics'], args.output_dir, suffix='topk')

            print(f"evaluation done. results saved to: {args.output_dir}")

        elif mode == 2:  # generate the predicted HR from LR and evaluate
            print("mode 2: generate the predicted HR from LR and evaluate")

            model, norm_strategy, global_scale_factor, sr_factor, downsample_method, file_log_params_trained, global_norm_ckpt = load_model(args.model, device)
            if model is None:
                print("model load failed, cannot continue")
                return

            # load the global normalization parameters
            global_norm = global_norm_ckpt if global_norm_ckpt is not None else {}
            json_norm = None
            if args.model:
                json_path = os.path.join(os.path.dirname(args.model), "global_norm_params.json")
                json_norm = load_global_norm_json(json_path)
            if not json_norm: json_norm = load_global_norm_json("global_norm_params.json")
            if json_norm: global_norm.update(json_norm)

            print(f"loading LR data: {args.lr}")
            lr_cube, lr_h, lr_w, lr_src = load_cube_from_source(args.lr, reference_mzs, source_name="LR data")
            if lr_cube is None:
                print("LR data load failed, cannot continue")
                return

            print(f"loading the original HR data: {args.hr}")
            hr_cube, hr_h, hr_w, hr_src = load_cube_from_source(args.hr, reference_mzs, source_name="original HR")
            if hr_cube is None:
                print("original HR data load failed, cannot continue")
                return

            # check the expected downsample ratio
            if hr_h != lr_h * sr_factor or hr_w != lr_w * sr_factor:
                print(f"warning: HR size ({hr_h}x{hr_w}) is not {sr_factor}x LR size ({lr_h}x{lr_w})")

            print("generating the super-resolution prediction...")
            batch_size = 16
            pred_cube = apply_model_to_image(
                model, lr_cube, PATCH_SIZE_LR, STEP_LR, batch_size, device,
                downsample_factor=sr_factor,
                norm_strategy=norm_strategy,
                global_scale_factor=global_scale_factor,
                global_norm=global_norm
            )

            # center crop to align
            h_target = min(hr_h, pred_cube.shape[0])
            w_target = min(hr_w, pred_cube.shape[1])

            if h_target != hr_h or w_target != hr_w:
                h_start = (hr_h - h_target) // 2
                w_start = (hr_w - w_target) // 2
                hr_cube = hr_cube[h_start : h_start + h_target, w_start : w_start + w_target, :]

            if h_target != pred_cube.shape[0] or w_target != pred_cube.shape[1]:
                h_start = (pred_cube.shape[0] - h_target) // 2
                w_start = (pred_cube.shape[1] - w_target) // 2
                pred_cube = pred_cube[h_start : h_start + h_target, w_start : w_start + w_target, :]

            print("evaluating...")
            eval_all = evaluate_hr_cube(pred_cube, hr_cube, use_top_k=False)
            eval_top = evaluate_hr_cube(pred_cube, hr_cube, use_top_k=True, top_k_num=EVAL_TOP_K_NUM)

            os.makedirs(args.output_dir, exist_ok=True)
            save_evaluation_csv(eval_all['channel_metrics'], reference_mzs, args.output_dir, suffix='all_valid')
            save_evaluation_csv(eval_top['channel_metrics'], reference_mzs, args.output_dir, suffix='topk')
            plot_channel_metrics(eval_all['channel_metrics'], args.output_dir, suffix='all_valid')
            plot_channel_metrics(eval_top['channel_metrics'], args.output_dir, suffix='topk')

            print("\n===== evaluation results =====")
            print_eval_summary("All Valid", eval_all)
            print_eval_summary(eval_top.get('selection_tag', 'Top-K'), eval_top)

            write_dual_eval_report(
                os.path.join(args.output_dir, "evaluation_summary.txt"),
                [
                    f"LR file: {args.lr}",
                    f"LR source: {lr_src}",
                    f"original HR file: {args.hr}",
                    f"original HR source: {hr_src}",
                    f"model file: {args.model}",
                ],
                eval_all,
                eval_top,
            )

            print(f"evaluation done. All Valid mean PSNR: {eval_all['average_metrics']['psnr']:.2f} dB, SSIM: {eval_all['average_metrics']['ssim']:.4f}")

    except Exception as e:
        print(f"error during evaluation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    from datetime import datetime
    main()
