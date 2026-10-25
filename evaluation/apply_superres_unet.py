# set environment variables to avoid OpenMP errors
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
import math
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import gc
from pyimzml.ImzMLParser import ImzMLParser
from pyimzml.ImzMLWriter import ImzMLWriter
# import UNet and UNet_4x_Progressive
from models.unet import DiffusionSuperResolution, UNet, UNet_4x_Progressive
from data_utils.imzml_processing import load_imzml_to_cube
from data_utils.dataset import load_r_processed_data
import sys
from tkinter import filedialog, Tk, messagebox, simpledialog
from config import (
    DOWNSAMPLE_FACTOR, NORM_STRATEGY, GLOBAL_SCALE_FACTOR, PATCH_SIZE_LR,
    DIFFUSION_ETA, DIFFUSION_SAMPLING_STEPS, INFERENCE_CHANNEL_BATCH_SIZE, 
    LOG_EXPAND_RATIO, MZ_TOLERANCE, MSI_ZERO_MASK_THRESHOLD, LOG_HIGH_CLIP,
    INFERENCE_EMPTY_CHANNEL_MIN_ACTIVE_RATIO, DESPIKE_MEDIAN_K,
    INFERENCE_LR_INTENSITY_GATE, INFERENCE_LR_GATE_POWER, SAVE_MIN_INTENSITY,
    SAVE_RELATIVE_MIN_INTENSITY_RATIO, SAVE_TOP_K_PER_PIXEL,
    ENABLE_INTENSITY_CALIBRATION, INTENSITY_CALIBRATION_MODE,
    EVAL_SORT_METRIC, EVAL_USE_TOP_K, EVAL_TOP_K_NUM,
    EVAL_PROTOCOL, EVAL_MOSR_HOTSPOT_PERCENTILE,
    # dimension-alignment config
    ENABLE_AUTO_INTENSITY_ALIGNMENT,
    AUTO_INTENSITY_ALIGN_THRESHOLD,
    AUTO_INTENSITY_ALIGN_FACTOR,
    AUTO_INTENSITY_ALIGN_RESTORE_ON_SAVE,
    # file-level adaptive global_scale
    ENABLE_FILEWISE_GLOBAL_SCALE,
    FILEWISE_GLOBAL_SCALE_HIGH_CLIP,
    FILEWISE_GLOBAL_SCALE_MIN,
    # inference strictly locks the training normalization
    ALLOW_LOG_EXPAND,
    INFERENCE_MEMORY_CLEANUP_INTERVAL,
    NORM_HEADROOM_SCALE,
    DOWNSAMPLE_METHOD,
    CHANNEL_SQRT_HIGH_CLIP,
    # inference post-processing switches
    INFERENCE_USE_SOFT_MASK_IN_INTENSITY,
    INFERENCE_USE_HARD_MASK_IN_NORM,
    INFERENCE_HARD_MASK_THRESHOLD,
    INFERENCE_NOISE_NORM_THRESHOLD,
    # soft mask / clamp control
    INFERENCE_SOFT_MASK_POWER,
    INFERENCE_CHANNEL_SQRT_CLAMP_MULT,
    INFERENCE_CHANNEL_SQRT_CLAMP_ENABLE,
    INFERENCE_CHANNEL_SQRT_CLAMP_BASE_USE_RAW_MAX,
    # post-processing intensity correction
    ENABLE_POST_INTENSITY_RESCALE,
    POST_INTENSITY_RESCALE_ALPHA,
    APPLY_GLOBAL_MEAN_INTENSITY_RESCALE,
    DATASET_NOISE_FLOOR,
    # skip physical-consistency back-fill
    INFERENCE_ENABLE_SKIP_REINJECT,
    INFERENCE_SKIP_REINJECT_ALPHA,
    USE_R_PROCESSED_DATA
)
import matplotlib.pyplot as plt
import torch.nn as nn
import scipy.ndimage as ndimage
import csv

# ================= LPIPS lazy-loaded singleton =================
_lpips_model = None
_lpips_available = None
_lpips_error_message = ""
_niqe_error_message = ""
_METRIC_WARN_MAX = 5
_metric_warn_count = {"LPIPS": 0, "NIQE": 0}


def _warn_metric_runtime(metric_name, message):
    """Print a metric runtime warning a limited number of times to avoid log spam."""
    current = _metric_warn_count.get(metric_name, 0)
    if current < _METRIC_WARN_MAX:
        print(f"[{metric_name}] {message}")
        if current == _METRIC_WARN_MAX - 1:
            print(f"[{metric_name}] further warnings of this kind will be omitted")
    _metric_warn_count[metric_name] = current + 1


def _prepare_metric_tensor(img_01, min_size=32, to_minus_one_to_one=False):
    """Convert a 2D [0,1] image to (1,3,H,W), upsampling to a minimum size if needed."""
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
    """Lazily load the LPIPS model (VGG), only once globally."""
    global _lpips_model, _lpips_available, _lpips_error_message
    if _lpips_available is not None:
        return _lpips_model, _lpips_available
    try:
        import lpips
        _lpips_model = lpips.LPIPS(net='vgg', verbose=False)
        _lpips_model = _lpips_model.to(device)
        _lpips_model.eval()
        _lpips_available = True
        _lpips_error_message = ""
        print("LPIPS (VGG) model loaded successfully")
    except Exception as e:
        _lpips_available = False
        _lpips_model = None
        _lpips_error_message = str(e)
        print(f"LPIPS unavailable (pip install lpips to enable): {e}")
    return _lpips_model, _lpips_available

# ================= NIQE lazy-loaded singleton =================
_niqe_model = None
_niqe_available = None

def _get_niqe_model(device='cpu'):
    """Lazily load the NIQE no-reference image-quality assessor (pyiqa), only once globally."""
    global _niqe_model, _niqe_available, _niqe_error_message
    # NIQE is disabled: it is a no-reference metric designed for natural images, and on single-channel MSI data
    # it frequently triggers svd non-convergence (non-finite) errors and is meaningless for MSI. It is turned off;
    # other metrics like LPIPS are unaffected. To re-enable, delete the three lines below.
    _niqe_available = False
    _niqe_model = None
    _niqe_error_message = "NIQE disabled for MSI (not meaningful for single-channel data)"
    if _niqe_available is not None:
        return _niqe_model, _niqe_available
    try:
        import pyiqa
        _niqe_model = pyiqa.create_metric('niqe', device=device)
        _niqe_available = True
        _niqe_error_message = ""
        print("NIQE (pyiqa) model loaded successfully")
    except Exception as e:
        _niqe_available = False
        _niqe_model = None
        _niqe_error_message = str(e)
        print(f"NIQE unavailable (pip install pyiqa to enable): {e}")
    return _niqe_model, _niqe_available

# --- configuration parameters ---
OVERLAP_FACTOR = 0.75  # higher overlap gives better blending (0.5 or 0.75 recommended)
# use the switch from config instead of hardcoding it in the script
ENABLE_SKIP_REINJECT = bool(INFERENCE_ENABLE_SKIP_REINJECT)
SKIP_REINJECT_ALPHA = float(INFERENCE_SKIP_REINJECT_ALPHA)
USE_TILED_FUSION_FOR_SMALL_IMAGES = False

# enforce a lower bound so stitching stays smooth
if OVERLAP_FACTOR < 0.5:
	print(f"[Warning] OVERLAP_FACTOR={OVERLAP_FACTOR} is too small; clamped to 0.5 to keep Hann-weighted blending effective")
	OVERLAP_FACTOR = 0.5
STEP_LR = int(PATCH_SIZE_LR * (1 - OVERLAP_FACTOR))  # larger stride, faster inference

# m/z binning function
def bin_mzs(mz_array, bin_width=0.01):
    """
    Bin the m/z values to reduce the number of unique values.
    
    Args:
        mz_array: array of m/z values
        bin_width: bin width (Da), default 0.01 Da
        
    Returns:
        binned m/z value array
    """
    return np.round(mz_array / bin_width) * bin_width

# save detailed evaluation results to CSV
def save_evaluation_csv(channel_metrics, reference_mzs, output_path, suffix=None):
    """
    Save per-channel evaluation metrics (including m/z) to a CSV file.
    """
    suffix_tag = f"_{suffix}" if suffix else ""
    csv_path = output_path.replace('.imzML', f'_evaluation_details{suffix_tag}.csv')
    print(f"saving detailed evaluation results to CSV: {csv_path}")
    
    try:
        with open(csv_path, 'w', newline='') as csvfile:
            fieldnames = ['Channel Index', 'm/z', 'PSNR', 'SSIM', 'PCC', 'LPIPS', 'NIQE', 'MAE', 'MSE', 'Quality Score']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            writer.writeheader()
            for item in channel_metrics:
                idx = item.get('channel_idx')
                # ensure idx is valid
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
        print(f"CSV saved successfully.")
    except Exception as e:
        print(f"failed to save CSV: {e}")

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
            print(f"    └─ LPIPS unavailable reason: {_lpips_error_message}")
    nqv = m.get('niqe', -1.0)
    if nqv >= 0:
        print(f"  mean NIQE:  {nqv:.4f}")
    else:
        print("  mean NIQE:  N/A")
        if _niqe_error_message:
            print(f"    └─ NIQE unavailable reason: {_niqe_error_message}")
    print(f"  mean MAE: {m['mae']:.6f}")
    print(f"  mean MSE: {m['mse']:.6f}")
    print(f"  valid channels: {eval_results['valid_channels']}/{eval_results['total_channels']}")

def _write_eval_block_to_file(fh, tag, ev):
    """Write an evaluation-result block to a file handle."""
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
            fh.write(f"LPIPS unavailable reason: {_lpips_error_message}\n")
    nqv = ma.get('niqe', -1.0)
    if nqv >= 0:
        fh.write(f"mean NIQE:  {nqv:.4f}\n")
    else:
        fh.write("mean NIQE:  N/A\n")
        if _niqe_error_message:
            fh.write(f"NIQE unavailable reason: {_niqe_error_message}\n")
    fh.write(f"mean MAE: {ma['mae']:.6f}\n")
    fh.write(f"mean MSE: {ma['mse']:.6f}\n")
    fh.write(f"valid channels: {ev['valid_channels']}/{ev['total_channels']}\n\n")

def write_dual_eval_report(eval_output_path, source_path, output_path, eval_all, eval_top):
    with open(eval_output_path, 'w') as f:
        f.write("super-resolution reconstruction evaluation results\n")
        f.write("====================\n\n")
        f.write(f"original HR file: {source_path}\n")
        f.write(f"reconstructed HR file: {output_path}\n\n")

        _write_eval_block_to_file(f, "All Valid", eval_all)
        _write_eval_block_to_file(f, f"Top-K: {eval_top['selection_tag']}", eval_top)

# --- other functions and the main program ---
def parse_args():
    parser = argparse.ArgumentParser(description='apply a trained U-Net model for super-resolution')
    parser.add_argument('--input', type=str, required=False, help='input low-resolution imzML file path')
    parser.add_argument('--output', type=str, required=False, help='output high-resolution imzML file path')
    parser.add_argument('--model', type=str, required=False, help='trained model path')
    parser.add_argument('--ref_mz', type=str, required=False, help='reference m/z array file path')
    parser.add_argument('--batch_size', type=int, default=64, help='inference batch size')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='device to use')
    parser.add_argument('--bin_width', type=float, default=0.01, help='m/z binning width (Da)')
    parser.add_argument('--max_mzs', type=int, default=10000, help='maximum number of m/z values to process')
    parser.add_argument('--scale_factor', type=int, default=DOWNSAMPLE_FACTOR, 
                      help=f'upscale factor (default: {DOWNSAMPLE_FACTOR})')
    
    # manually specify the global_max_log parameter
    parser.add_argument('--global_max_log', type=float, default=None,
                      help='manually specify the training global_max_log (for log_unified_diffusion_norm)')
    # sampling and strict-normalization switches
    parser.add_argument('--sampling_steps', type=int, default=None,
                        help='override the diffusion sampling steps (defaults to DIFFUSION_SAMPLING_STEPS)')
    parser.add_argument('--eta', type=float, default=None,
                        help='override the DDIM eta (defaults to DIFFUSION_ETA)')
    parser.add_argument('--sampler', type=str, default='ddim', choices=['ddim', 'ddpm', 'direct'],
                        help='sampling mode: ddim (default), ddpm, direct (single-step direct prediction, for diagnostics)')
    parser.add_argument('--allow_norm_fallback', action='store_true',
                        help='when the model weights lack file_log_params, allow falling back to a log range estimated from the current LR data')
    parser.add_argument('--eval_ref', type=str, default=None,
                        help='optional: evaluation reference file path (.imzML/.npy/.RData/_metadata.csv/_mz.txt)')
    # =======================================
    
    # if no arguments are provided, enable VSCode run mode
    if len(sys.argv) == 1:
        print("starting VSCode run mode...")
        print("files will be chosen via file dialogs")
        
        # print the config
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
        STEP_HR = STEP_LR * DOWNSAMPLE_FACTOR
        print(f"config: PATCH_SIZE_LR={PATCH_SIZE_LR}, PATCH_SIZE_HR={PATCH_SIZE_HR}, STEP_LR={STEP_LR}, STEP_HR={STEP_HR}")
        
        # create a temporary args object
        args = parser.parse_args([])
        
        # set the default device and batch size
        args.device = device
        args.batch_size = 64
        # GUI defaults to strict: no fallback allowed
        args.allow_norm_fallback = False
        args.eval_ref = None
        
        # choose files via dialogs
        root = Tk()
        root.withdraw()  # hide the main window
        
        print("please choose the input low-resolution imzML file...")
        args.input = filedialog.askopenfilename(title="choose the input low-resolution imzML file", 
                                               filetypes=[("imzML files", "*.imzML")])
        if not args.input:
            print("no input file selected; exiting")
            sys.exit(0)
            
        print("please choose where to save the output high-resolution imzML file...")
        args.output = filedialog.asksaveasfilename(title="choose where to save the output high-resolution imzML file", 
                                                  filetypes=[("imzML files", "*.imzML")],
                                                  defaultextension=".imzML")
        if not args.output:
            print("no output file selected; exiting")
            sys.exit(0)
            
        print("please choose the trained model file...")
        args.model = filedialog.askopenfilename(title="choose the trained model file", 
                                               filetypes=[("PyTorch models", "*.pth")])
        if not args.model:
            print("no model file selected; exiting")
            sys.exit(0)
            
        print("please choose the reference m/z array file (.npy)...")
        args.ref_mz = filedialog.askopenfilename(
            title="choose the reference m/z array file",
            filetypes=[("NumPy arrays", "*.npy")]
        )
        if not args.ref_mz:
            print("no reference m/z array file selected; exiting")
            sys.exit(0)
            
        print(f"selected files: \ninput: {args.input} \noutput: {args.output} \nmodel: {args.model}")
        if args.ref_mz:
            print(f"reference m/z: {args.ref_mz}")
        else:
            print("all m/z values will be extracted from the input file automatically")
            
        root.destroy()
        return args
    else:
        # command-line mode
        args = parser.parse_args()
        # ref_mz is optional: if omitted, all m/z are auto-extracted from the input imzML (see below)
        required_args = ['input', 'output', 'model']
        missing = [arg for arg in required_args if not getattr(args, arg)]
        if missing:
            missing_str = ', '.join(f'--{arg}' for arg in missing)
            parser.error(f"the following arguments are required: {missing_str}")
        return args

def top_pixel_locations(hr_cube, N=50):
    # hr_cube: (H, W, C)
    pix_sums = hr_cube.sum(axis=2)   # total intensity per pixel
    flat_idx = np.argsort(pix_sums.ravel())[-N:]
    coords = [(int(i // hr_cube.shape[1]), int(i % hr_cube.shape[1])) for i in flat_idx]
    return coords

def _align_and_filter_state_dict(model, state_dict):
    """
    Robust model-weight loading that handles the module prefix and shape mismatches.
    """
    model_state_dict = model.state_dict()
    filtered_state_dict = {}
    
    # pre-remove known non-training statistic keys
    # these keys are in the weights file but not in the model structure, so they can be ignored
    ignore_keys = ["global_sqrt_max", "global_max_intensity"]
    # ==========================================

    for k, v in state_dict.items():
        # 1. remove the module. prefix that DDP may add
        if k.startswith('module.'):
            k = k[7:]
            
        # skip keys that are in the ignore list
        if k in ignore_keys:
            continue
        # ========================================

        # 2. load only when the key exists and the shape matches
        if k in model_state_dict:
            if v.shape == model_state_dict[k].shape:
                filtered_state_dict[k] = v
            else:
                pass
    
    return filtered_state_dict

def get_gaussian_kernel(kernel_size=5, sigma=1.0, channels=1):
    # kernel_size is suggested as int(4*sigma + 0.5) * 2 + 1; with sigma=1.0, 5 or 7 both work
    x_coord = torch.arange(kernel_size)
    x_grid = x_coord.repeat(kernel_size).view(kernel_size, kernel_size)
    y_grid = x_grid.t()
    xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()
    
    mean = (kernel_size - 1)/2.
    variance = sigma**2.
    
    gaussian_kernel = (1./(2.*math.pi*variance)) * \
                      torch.exp( -torch.sum((xy_grid - mean)**2., dim=-1) /(2*variance))
    gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)
    
    gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size)
    gaussian_kernel = gaussian_kernel.repeat(channels, 1, 1, 1)
    return gaussian_kernel

def load_model(model_path, device):
    """Load the U-Net model and automatically read the training config."""
    import warnings
    import torch.nn as nn
    import inspect
    import models.unet as unet_mod

    def _patch_gaussian_diffusion_kwargs_compat():
        """
        Compat: some environments/versions of GaussianDiffusion.__init__ do not accept model_mean_type/model_var_type, etc.
        Here we monkey-patch models.unet.GaussianDiffusion to silently drop unsupported kwargs.
        """
        gd = getattr(unet_mod, "GaussianDiffusion", None)
        if gd is None:
            return
        # avoid patching twice
        if getattr(gd, "__name__", "") == "GaussianDiffusionCompat":
            return

        orig_gd = gd
        try:
            sig = inspect.signature(orig_gd.__init__)
            accepted = {k for k in sig.parameters.keys() if k != "self"}
        except Exception:
            accepted = None

        def GaussianDiffusionCompat(*args, **kwargs):
            if accepted is None:
                return orig_gd(*args, **kwargs)
            filtered = {k: v for k, v in kwargs.items() if k in accepted}
            dropped = [k for k in kwargs.keys() if k not in accepted]
            if dropped:
                print(f"[Compat] GaussianDiffusion ignored unsupported args: {dropped}")
            return orig_gd(*args, **filtered)

        unet_mod.GaussianDiffusion = GaussianDiffusionCompat

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model_info = torch.load(model_path, map_location=device)
            if isinstance(model_info, dict) and 'state_dict' in model_info:
                state_dict = model_info['state_dict']
                config = dict(model_info.get('config', {}))
                global_norm_from_ckpt = model_info.get('global_norm', None)  # newly read
                
                # complete parameter-reading logic
                file_log_params = None
                
                # strategy 1: read file_log_params from config
                if 'file_log_params' in config and config['file_log_params']:
                    file_log_params = config['file_log_params']
                    print(f"read file_log_params from config ({len(file_log_params)} files)")
                
                # strategy 2: read from the top level of model_info
                elif 'file_log_params' in model_info and model_info['file_log_params']:
                    file_log_params = model_info['file_log_params']
                    config['file_log_params'] = file_log_params
                    print(f"read file_log_params from the model top level ({len(file_log_params)} files)")
                
                # strategy 3: check the legacy global_max_log (deprecated)
                elif 'global_max_log' in config or 'global_max_log' in model_info:
                    global_max = config.get('global_max_log', model_info.get('global_max_log'))
                    if global_max is not None:
                        print(f"detected a legacy model (single global_max_log={global_max:.3f})")
                        print("   this model lacks file-level norm params; inference may have intensity bias")
                    else:
                        print(f"detected a legacy model, global_max_log=None (uninitialized)")
                    print("   solutions:")
                    print("   1) retrain the model with the latest training code")
                    print("   2) specify manually: --global_max_log <value>")
                    print("   3) allow auto-estimation: --allow_norm_fallback")
                    file_log_params = {}
                
                else:
                    file_log_params = {}
                
                # sync the other BBDM params
                for key in ['use_bbdm', 'bbdm_model_mean_type', 'bbdm_model_var_type']:
                    if key not in config and key in model_info:
                        config[key] = model_info[key]
                # sync the pixel-residual switch (supports old ckpts storing it at the top level)
                if 'use_pixel_residual' not in config and 'use_pixel_residual' in model_info:
                    config['use_pixel_residual'] = model_info['use_pixel_residual']
                if 'unet_input_residual' not in config and 'unet_input_residual' in model_info:
                    config['unet_input_residual'] = model_info['unet_input_residual']
                # ===============================================
            else:
                state_dict = model_info if isinstance(model_info, dict) else model_info
                config = {}
                global_norm_from_ckpt = None
                file_log_params = {}

            # proactively clean known non-model keys from state_dict to avoid strict=True errors
            # these keys are training-time statistics with no matching variable in the UNet, which would break strict loading
            if isinstance(state_dict, dict):
                ignore_keys = ["global_sqrt_max", "global_max_intensity"]
                keys_to_remove = [k for k in state_dict.keys() if k in ignore_keys]
                for k in keys_to_remove:
                    state_dict.pop(k)  # remove from the dict so strict=True passes
            # =========================================================================

            # read the other config parameters
            norm_strategy = config.get('norm_strategy', NORM_STRATEGY)
            global_scale_factor = config.get('global_scale_factor', GLOBAL_SCALE_FACTOR)
            sr_factor = int(config.get('sr_factor', config.get('upscale_factor', DOWNSAMPLE_FACTOR)))
            
            # read the normalization parameters
            file_log_params = config.get('file_log_params', {})
            # print debug info
            if file_log_params:
                sample_keys = list(file_log_params.keys())[:3]
                print("  normalization param examples:")
                for key in sample_keys:
                    params = file_log_params[key]
                    if isinstance(params, tuple) and len(params) == 3:
                        min_log, max_log, eps = params
                        print(f"    • {os.path.basename(key)}: [{min_log:.3f}, {max_log:.3f}]")

            patch_size_lr = config.get('patch_size_lr', PATCH_SIZE_LR)
            patch_size_hr = config.get('patch_size_hr', PATCH_SIZE_LR * sr_factor)
            downsample_method = config.get('downsample_method', DOWNSAMPLE_METHOD)
            loss_type = config.get('loss_type', 'l1')
            model_config = config.get('model_config', {})
            uses_groupnorm = model_config.get('uses_groupnorm', True)
            stable_for_small_batch = model_config.get('stable_for_small_batch', True)
            use_pixel_residual = bool(config.get('use_pixel_residual', False))
            # U-Net: the residual is applied only for checkpoints that record unet_input_residual=True.
            # Older U-Net checkpoints carry use_pixel_residual=True but were trained without it.
            unet_input_residual = bool(config.get('unet_input_residual') or False)

            # read/infer dropout_rate and use it when building the model to avoid layer-index misalignment
            sd_keys = list(state_dict.keys()) if isinstance(state_dict, dict) else []
            dropout_rate = model_config.get('dropout_rate', config.get('dropout_rate', 0.0))
            
            # automatic architecture sniffing: detect Dropout-layer offsets
            # fixes: training used Dropout but config did not record it, causing layer-index misalignment at inference (Missing 2.weight, Unexpected 3.weight)
            # core logic: the position of Conv2 inside DoubleConv
            # Case A (Norm=False): NoDrop -> Conv2@2; Drop -> Conv2@3
            # Case B (Norm=True) : NoDrop -> Conv2@3; Drop -> Conv2@4
            
            # 1. sniff the DoubleConv offset
            has_w_1 = any('double_conv.1.weight' in k for k in sd_keys) # Index 1 is Norm weight
            has_w_2 = any('double_conv.2.weight' in k for k in sd_keys)
            has_w_3 = any('double_conv.3.weight' in k for k in sd_keys)
            has_w_4 = any('double_conv.4.weight' in k for k in sd_keys)
            
            dropout_detected_heuristic = False

            if not has_w_1: 
                # Norm=False (most likely new training)
                # Conv2 should be at 2 (NoDrop) or 3 (Drop)
                if has_w_3 and not has_w_2:
                    dropout_detected_heuristic = True
            else:
                # Norm=True (old training)
                # Conv2 should be at 3 (NoDrop) or 4 (Drop)
                if has_w_4 and not has_w_3:
                    dropout_detected_heuristic = True

            # 2. sniff the UNet_4x_Progressive upsample offset
            # NoDrop -> Conv@3; Drop -> Conv@4
            has_up_3 = any('upsample_block_2x_final.3.weight' in k for k in sd_keys)
            has_up_4 = any('upsample_block_2x_final.4.weight' in k for k in sd_keys)
            if has_up_4 and not has_up_3:
                dropout_detected_heuristic = True

            if dropout_detected_heuristic and dropout_rate == 0.0:
                # note: this detects that the weight-key layer indices look like a Dropout module was inserted, not that inference will randomly drop
                # Dropout is inactive under eval(); the risk is whether the built network has the same placeholder layers so the weight keys align strictly
                print("[structure hint] the weight layer indices show a shift consistent with a Dropout placeholder, but dropout_rate=0 was read.")
                print("    this does not mean inference drops features randomly (Dropout is inactive under eval()).")
                print("    meaning: a Dropout module may have been inserted during training (even p=0 shifts layer indices), changing the state_dict key indices.")
                print("    if strict=True loading fails:")
                print("      1) use weights of the same structure / re-export the ckpt; or")
                print("      2) ensure training saved dropout_rate to config['model_config']; or")
                print("      3) keep using this script's strict=False compatible loading (already implemented).")

            print(f"detected training config:")
            print(f"  - normalization strategy: {norm_strategy}")
            print(f"  - global scale factor: {global_scale_factor}")
            print(f"  - super-resolution factor: {sr_factor}")
            print(f"  - LR patch size: {patch_size_lr}")
            print(f"  - HR patch size: {patch_size_hr}")
            print(f"  - downsampling method: {downsample_method}")
            print(f"  - uses GroupNorm: {uses_groupnorm}")
            print(f"  - small-batch optimization: {stable_for_small_batch}")
            print(f"  - pixel residual connection (use_pixel_residual): {use_pixel_residual}")
            if 'epoch' in config: print(f"  - training epoch: {config['epoch']}")
            if 'val_loss' in config: print(f"  - validation loss: {config['val_loss']:.6f}")
            if 'loss_type' in config: print(f"  - loss type: {loss_type}")
            if 'batch_size' in config: print(f"  - training batch size: {config['batch_size']}")
            print(f"  - dropout rate: {dropout_rate}")

            # do not force-disable BBDM; follow the ckpt/config instead
            # prefer the checkpoint's config, else fall back to the global config.USE_BBDM
            try:
                from config import USE_BBDM as USE_BBDM_CFG
            except Exception:
                USE_BBDM_CFG = False

            use_bbdm = bool(config.get('use_bbdm', USE_BBDM_CFG))
            bbdm_model_mean_type = config.get('bbdm_model_mean_type', 'epsilon')
            bbdm_model_var_type = config.get('bbdm_model_var_type', 'fixed_small')
            # ===========================================================

            # define the architecture-probe variables early to avoid undefined references later
            count_progressive = sum(k.startswith('upsample_block_2x_final') for k in sd_keys)
            count_final_up = sum(k.startswith('final_upconv') for k in sd_keys)
            
            is_diffusion_model = any(
                k.startswith('diffusion.') or k.startswith('conditioned_unet.')
                for k in sd_keys
            )

            # SwinIR weight signature keys: layers.*.residual_group.blocks.*, conv_after_body
            is_swinir_model = any(
                k.startswith('conv_after_body') or 'residual_group.blocks' in k
                for k in sd_keys
            ) and any(k.startswith('conv_first') for k in sd_keys)
            if is_swinir_model:
                _embed_dim_w = state_dict.get('conv_first.weight', None)
                _is_classical = (_embed_dim_w is not None and _embed_dim_w.shape[0] >= 180)
                print(f"detected SwinIR weights (Classical={_is_classical})")

            # MOSR RRDBNet, wrapped for single-channel MSI (keys prefixed 'rrdb.')
            is_mosr_model = any(k.startswith('rrdb.') for k in sd_keys)
            if is_mosr_model:
                print("detected MOSR RRDBNet weights (single-channel wrapper)")

            # skip mode forces UNet (Input=1, Output=1)
            if downsample_method == 'skip':
                print("skip mode detected; using the new UNet (Input=1, Output=1)")
                prefer_progressive = False 
            else:
                # original logic (for average/psf and other modes)
                prefer_progressive = count_progressive > count_final_up

            # key: skip + non-diffusion is "interpolate to HR then inpaint", so the model should not x4-upsample again, or extra Upsample layers cause missing weights
            sr_factor_model = 1 if (downsample_method == 'skip' and (not is_diffusion_model)) else int(sr_factor)

            if is_diffusion_model and 'diffusion.betas' in state_dict:
                # infer the number of timesteps directly from the parameter shapes
                inferred_timesteps = state_dict['diffusion.betas'].shape[0]
                timesteps = inferred_timesteps
                print(f"  - timesteps inferred from the model weights: {timesteps}")
            else:
                # fall back to the config value or the default
                timesteps = config.get('diffusion_timesteps', config.get('timesteps', 1000))
            
            beta_schedule = config.get('beta_schedule', 'cosine')
            
            # only print diffusion params for diffusion models, to avoid confusion
            if is_diffusion_model:
                print(f"  - mode: {'BBDM' if use_bbdm else 'Conditional DDPM'}")
                print(f"  - diffusion timesteps: {timesteps}")
                print(f"  - beta schedule: {beta_schedule}")
            else:
                print(f"  - mode: Standard Regression (non-diffusion model)")

            def build_model(progressive: bool, is_diffusion: bool = False):
                m = None

                # consistent with training/data: skip no longer adds a mask input, so the condition channel is always 1
                cond_channels = 1

                if is_diffusion:
                    print("selected model: DiffusionSuperResolution")
                    _patch_gaussian_diffusion_kwargs_compat()
                    m = DiffusionSuperResolution(
                        n_channels_out=1,
                        upscale_factor=int(sr_factor),
                        dropout_rate=dropout_rate,
                        timesteps=timesteps,
                        beta_schedule=beta_schedule,
                        use_bbdm=use_bbdm,
                        model_mean_type=bbdm_model_mean_type,
                        model_var_type=bbdm_model_var_type,
                        cond_channels=cond_channels
                    )
                elif is_mosr_model:
                    # ============ MOSR RRDBNet inference path ============
                    from models.mosr_rrdb import MOSRSingleChannel
                    print("selected model: MOSR (single-channel RRDBNet, no pixel residual)")
                    m = MOSRSingleChannel()
                elif is_swinir_model:
                    # ============ SwinIR inference path ============
                    from models.swinir import swinir_lightweight_x4, swinir_classical_x4
                    _swin_img_size = int(config.get('patch_size_lr', 64))
                    if _is_classical:
                        print(f"selected model: SwinIR-Classical (in_ch={cond_channels}, img_size={_swin_img_size}, use_input_residual={use_pixel_residual})")
                        m = swinir_classical_x4(
                            in_chans=cond_channels,
                            img_size=_swin_img_size,
                            use_input_residual=use_pixel_residual,
                            drop_rate=float(dropout_rate),
                        )
                    else:
                        print(f"selected model: SwinIR-Lightweight (in_ch={cond_channels}, img_size={_swin_img_size}, use_input_residual={use_pixel_residual})")
                        m = swinir_lightweight_x4(
                            in_chans=cond_channels,
                            img_size=_swin_img_size,
                            use_input_residual=use_pixel_residual,
                            drop_rate=float(dropout_rate),
                        )
                elif progressive:
                    print(f"selected model: UNet_4x_Progressive (Input channels={cond_channels})")
                    m = UNet_4x_Progressive(
                        n_channels_in=cond_channels,
                        n_channels_out=1,
                        dropout_rate=dropout_rate
                    )
                else:
                    m = UNet(
                        n_channels_in=cond_channels,
                        n_channels_out=1,
                        upscale_factor=int(sr_factor_model),
                        dropout_rate=dropout_rate,
                        use_input_residual=unet_input_residual,
                    )

                if m is not None:
                    if not any(k.startswith('non_local.') for k in sd_keys) and hasattr(m, 'non_local'):
                        m.non_local = nn.Identity()
                    if not any(k.startswith('global_context.') for k in sd_keys) and hasattr(m, 'global_context'):
                        m.global_context = nn.Identity()
                return m

            # --- build the model ---
            model = build_model(prefer_progressive, is_diffusion_model)
            model.to(device)
            model.eval()

            # weight loading: diffusion models do not switch progressive/unet; only non-diffusion models try switching
            try:
                model.load_state_dict(state_dict, strict=True)
                print("model weights loaded successfully (strict=True)")
            except RuntimeError as e:
                print(f"strict loading failed: {e}")

                # skip mode does not switch architecture; load compatibly
                if downsample_method == 'skip':
                    filtered_sd = _align_and_filter_state_dict(model, state_dict)
                    inc = model.load_state_dict(filtered_sd, strict=False)
                    print("skip mode compatible loading succeeded (strict=False)")
                    print(f"  missing keys: {len(inc.missing_keys)}, unexpected keys: {len(inc.unexpected_keys)}")
                elif is_diffusion_model:
                    filtered_sd = _align_and_filter_state_dict(model, state_dict)
                    inc = model.load_state_dict(filtered_sd, strict=False)
                    print("compatible loading succeeded (strict=False)")
                    print(f"  missing keys: {len(inc.missing_keys)}, unexpected keys: {len(inc.unexpected_keys)}")
                else:
                    switched = False
                    if prefer_progressive and count_final_up > 0:
                        print("detected final_upconv weights; switching to UNet and retrying...")
                        model = build_model(False, False)
                        switched = True
                    elif (not prefer_progressive) and count_progressive > 0:
                        print("detected upsample_block_2x_final weights; switching to UNet_4x_Progressive and retrying...")
                        model = build_model(True, False)
                        switched = True

                    if switched:
                        model.to(device)
                        model.eval()
                        try:
                            model.load_state_dict(state_dict, strict=True)
                            print("weights loaded successfully after switching (strict=True)")
                        except RuntimeError as e2:
                            print(f"strict loading still failed after switching: {e2} -> using compatible loading")
                            filtered_sd = _align_and_filter_state_dict(model, state_dict)
                            inc = model.load_state_dict(filtered_sd, strict=False)
                            print("compatible loading succeeded (strict=False)")
                            print(f"  missing keys: {len(inc.missing_keys)}, unexpected keys: {len(inc.unexpected_keys)}")
                    else:
                        filtered_sd = _align_and_filter_state_dict(model, state_dict)
                        inc = model.load_state_dict(filtered_sd, strict=False)
                        print("compatible loading succeeded (strict=False)")
                        print(f"  missing keys: {len(inc.missing_keys)}, unexpected keys: {len(inc.unexpected_keys)}")

            # place on device + eval once
            def _finalize_and_report(model_obj, sd_loaded=False):
                model_obj.to(device)
                model_obj.eval()
                total_params = sum(p.numel() for p in model_obj.parameters())
                trainable_params = sum(p.numel() for p in model_obj.parameters() if p.requires_grad)
                print(f"model parameter stats: total {total_params:,}, trainable {trainable_params:,}")
                if isinstance(model, DiffusionSuperResolution):
                    print("note: the conditioned UNet keeps same-size prediction in the denoising path; the final HR size is set by target_hr_size passed to super_resolution.")
                return model_obj

            model = _finalize_and_report(model)

            return model, norm_strategy, global_scale_factor, sr_factor, downsample_method, file_log_params, global_norm_from_ckpt

        except Exception as e:
            print(f"error loading the model: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, NORM_STRATEGY, GLOBAL_SCALE_FACTOR, DOWNSAMPLE_FACTOR, DOWNSAMPLE_METHOD, {}, None
        
# check that Dropout is disabled at inference (should be disabled in eval mode)
def verify_dropout_status(model):

    total, active_train = 0, 0
    names_train = []
    for name, m in model.named_modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.AlphaDropout)):
            total += 1
            if m.training:
                active_train += 1
                names_train.append(name)
    print(f"Dropout module stats: {total} total; model mode: {'train' if model.training else 'eval'}; Dropouts in train mode: {active_train}")
    if active_train > 0:
        print(f"  example train-mode Dropout layers: {names_train[:5]}{' ...' if len(names_train) > 5 else ''}")

# test and save an LR vs HR comparison for a single m/z channel
def visualize_channel_comparison(lr_cube, hr_cube, original_hr=None, channel_idx=None, output_path=None):
    """
    Visualize a single channel's LR input, HR output, and original HR image (if provided).
    
    Args:
        lr_cube: low-resolution cube
        hr_cube: high-resolution cube
        original_hr: original high-resolution cube (optional)
        channel_idx: channel index to visualize (auto-selects the most intense channel if not provided)
        output_path: save path (optional)
    """
    # if no channel is specified, pick the one with the highest total intensity
    if channel_idx is None:
        # compute each channel's total intensity
        channel_sums = hr_cube.sum(axis=(0, 1))
        channel_idx = np.argmax(channel_sums)
        
    # extract the channel
    lr_channel = lr_cube[:, :, channel_idx]
    hr_channel = hr_cube[:, :, channel_idx]
    
    # normalize for visualization
    def norm_for_viz(img):
        min_val = np.min(img)
        max_val = np.max(img)
        if max_val > min_val:
            return (img - min_val) / (max_val - min_val)
        return img - min_val  # constant image
    
    lr_viz = norm_for_viz(lr_channel)
    hr_viz = norm_for_viz(hr_channel)
    
    # set up the figure
    if original_hr is not None:
        # if an original HR image is provided, make a 3-column comparison
        original_channel = original_hr[:, :, channel_idx]
        original_viz = norm_for_viz(original_channel)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        axes[0].imshow(lr_viz, cmap='hot')
        axes[0].set_title(f'LR input (m/z channel {channel_idx})')
        axes[0].axis('off')
        
        axes[1].imshow(hr_viz, cmap='hot')
        axes[1].set_title(f'HR output (reconstructed)')
        axes[1].axis('off')
        
        axes[2].imshow(original_viz, cmap='hot')
        axes[2].set_title(f'original HR')
        axes[2].axis('off')
        
        # add intensity info
        fig.suptitle(f"channel {channel_idx} comparison - LR range: [{lr_channel.min():.2f}, {lr_channel.max():.2f}], " + 
                     f"HR output: [{hr_channel.min():.2f}, {hr_channel.max():.2f}], " +
                     f"original HR: [{original_channel.min():.2f}, {original_channel.max():.2f}]", y=0.95)
    else:
        # if no original HR, make only an LR vs HR comparison
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(lr_viz, cmap='hot')
        axes[0].set_title(f'LR input (m/z channel {channel_idx})')
        axes[0].axis('off')
        
        axes[1].imshow(hr_viz, cmap='hot')
        axes[1].set_title(f'HR output (reconstructed)')
        axes[1].axis('off')
        
        # add intensity info
        fig.suptitle(f"channel {channel_idx} comparison - LR range: [{lr_channel.min():.2f}, {lr_channel.max():.2f}], " + 
                     f"HR output: [{hr_channel.min():.2f}, {hr_channel.max():.2f}]", y=0.95)
    
    plt.tight_layout()
    
    # save or show
    if output_path:
        # ensure the filename is valid
        channel_str = f"channel_{channel_idx}"
        viz_path = output_path.replace('.imzML', f'_{channel_str}_viz.png')
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"comparison visualization saved to: {viz_path}")
        return viz_path
    else:
        plt.show()
        return None

def compute_global_log_range(cube, mask_thr=None, high_clip=99.5, expand_ratio=0.03, eps=1e-8):
    """
    Precompute the global range (min_log, max_log) in log(1+x) space.

    Key constraints:
    - in log1p space, min_log should not be negative (otherwise train/infer clamp and denorm easily diverge)
    - max_log uses a percentile to prevent extreme outliers from blowing up the upper bound
    """
    try:
        if mask_thr is None:
            mask_thr = float(MSI_ZERO_MASK_THRESHOLD)

        # flatten and filter out the background
        vals = np.asarray(cube).ravel()
        if vals.size == 0:
            return 0.0, 1.0, float(eps)

        vals = vals[vals > float(mask_thr)]
        if vals.size == 0:
            return 0.0, 1.0, float(eps)

        # log(1+x+eps)
        logs = np.log(vals + 1.0 + float(eps))
        min_log = float(np.min(logs))
        max_log = float(np.percentile(logs, float(high_clip))) if logs.size >= 50 else float(np.max(logs))

        if max_log <= min_log:
            max_log = min_log + 1.0

        # expand the range (optional)
        if float(expand_ratio) > 0:
            log_range = max_log - min_log
            expansion = log_range * float(expand_ratio)
            min_log = min_log - expansion
            max_log = max_log + expansion

        # min_log should not be negative
        if min_log < 0.0:
            min_log = 0.0

        if max_log <= min_log:
            max_log = min_log + 1.0

        return float(min_log), float(max_log), float(eps)

    except Exception:
        return 0.0, 1.0, float(eps)

def compute_global_minmax(lr_cube, mask_thr=None, high_clip=99.5):
    if mask_thr is None:
        mask_thr = float(MSI_ZERO_MASK_THRESHOLD)
    vals = lr_cube[lr_cube > mask_thr]
    if vals.size == 0:
        return 0.0, 1.0
    vmin = float(vals.min())
    # use the given percentile to prevent extreme peaks from stretching (default 99.5%)
    # (Priority 2: Code ensures percentiles are used if configured)
    vmax = float(np.percentile(vals, high_clip))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax

# Hann-window-weighted patch inference
def tiled_inference_weighted(model, input_tensor, sr_factor, patch_size_lr, overlap_factor, device,
                             final_shape_hr=None, is_diffusion=False, sampling_kwargs=None):
    """
    Inference with overlapping tiles + Hann-window weighted blending.
    """
    B, C, H, W = input_tensor.shape
    patch_size_hr = patch_size_lr * sr_factor
    
    # compute the stride dynamically
    stride_lr = int(patch_size_lr * (1 - overlap_factor))
    stride_hr = int(patch_size_hr * (1 - overlap_factor))
    
    if final_shape_hr is None:
        H_hr, W_hr = H * sr_factor, W * sr_factor
    else:
        H_hr, W_hr = final_shape_hr

    # prepare the output buffer and the weight-accumulation buffer
    output_accum = torch.zeros((B, 1, H_hr + patch_size_hr, W_hr + patch_size_hr), device=device)
    weight_accum = torch.zeros((B, 1, H_hr + patch_size_hr, W_hr + patch_size_hr), device=device)
    
    # build the 2D Hann via outer product (unsqueeze multiply) to avoid torch.ger compatibility issues
    hann_1d = torch.hann_window(patch_size_hr, periodic=False, device=device)
    hann_2d = hann_1d.unsqueeze(1) * hann_1d.unsqueeze(0)
    hann_2d = hann_2d.view(1, 1, patch_size_hr, patch_size_hr)
    
    # simple reflection-pad the LR to handle borders
    pad_h = patch_size_lr
    pad_w = patch_size_lr
    
    # the pad is large enough (64), so reading from negative coordinates is safe
    if pad_h >= H or pad_w >= W:
        input_padded = F.pad(input_tensor, (pad_w, pad_w, pad_h, pad_h), mode='replicate')
    else:
        input_padded = F.pad(input_tensor, (pad_w, pad_w, pad_h, pad_h), mode='reflect')
    
    # start the loop at -stride so image edges are covered by patch centers (high weight) rather than patch edges (low weight)
    # this removes the dark border/artifacts around the edges and makes patch blending smoother
    start_offset_y = -stride_lr
    start_offset_x = -stride_lr
    
    for y in range(start_offset_y, H, stride_lr):
        for x in range(start_offset_x, W, stride_lr):
            # get the LR patch (from the padded array)
            y_start_lr = y
            x_start_lr = x
            
            # add the pad offset to the read position.
            # even if y is negative (e.g. -32), y + pad (64) = 32 is a valid positive index
            lr_patch = input_padded[:, :, 
                y_start_lr + pad_h : y_start_lr + pad_h + patch_size_lr, 
                x_start_lr + pad_w : x_start_lr + pad_w + patch_size_lr
            ]
            
            # inference
            if is_diffusion:
                # diffusion inference
                hr_patch = model.super_resolution(
                    lr_image=lr_patch,
                    target_hr_size=(patch_size_hr, patch_size_hr),
                    output_norm=False,  # stay in normalized space for blending
                    **sampling_kwargs
                )
            else:
                # UNet inference
                if hasattr(model, 'forward') and 'target_hr_size' in model.forward.__code__.co_varnames:
                    hr_patch = model(lr_patch, target_hr_size=(patch_size_hr, patch_size_hr))
                else:
                    hr_patch = model(lr_patch)

            # accumulate the result (HR space)
            # output position: y * sr_factor, x * sr_factor
            # note: since y can be negative, handle the buffer write coordinates
            y_start_hr = y * sr_factor
            x_start_hr = x * sr_factor
            
            # 1. define the patch's absolute ROI in HR space
            p_y_start = y_start_hr
            p_y_end = p_y_start + patch_size_hr
            p_x_start = x_start_hr
            p_x_end = p_x_start + patch_size_hr
            
            # 2. define the slice indices within the patch/buffer (initially the full patch)
            patch_slice_y_start = 0
            patch_slice_y_end = patch_size_hr
            patch_slice_x_start = 0
            patch_slice_x_end = patch_size_hr
            
            buf_slice_y_start = p_y_start
            buf_slice_y_end = p_y_end
            buf_slice_x_start = p_x_start
            buf_slice_x_end = p_x_end
            
            # handle left/top out-of-bounds (negative coordinates)
            if buf_slice_y_start < 0:
                patch_slice_y_start = -buf_slice_y_start
                buf_slice_y_start = 0
            if buf_slice_x_start < 0:
                patch_slice_x_start = -buf_slice_x_start
                buf_slice_x_start = 0
                
            # handle right/bottom out-of-bounds (beyond the buffer)
            if buf_slice_y_end > output_accum.shape[2]:
                diff = buf_slice_y_end - output_accum.shape[2]
                buf_slice_y_end = output_accum.shape[2]
                patch_slice_y_end -= diff
            if buf_slice_x_end > output_accum.shape[3]:
                diff = buf_slice_x_end - output_accum.shape[3]
                buf_slice_x_end = output_accum.shape[3]
                patch_slice_x_end -= diff

            # skip if the patch is fully invisible
            if (patch_slice_y_end <= patch_slice_y_start) or (patch_slice_x_end <= patch_slice_x_start):
                continue
            
            # crop the patch and the window
            valid_patch = hr_patch[:, :, patch_slice_y_start:patch_slice_y_end, patch_slice_x_start:patch_slice_x_end]
            valid_window = hann_2d[:, :, patch_slice_y_start:patch_slice_y_end, patch_slice_x_start:patch_slice_x_end]
            
            # accumulate (with weights)
            output_accum[:, :, buf_slice_y_start:buf_slice_y_end, buf_slice_x_start:buf_slice_x_end] += valid_patch * valid_window
            weight_accum[:, :, buf_slice_y_start:buf_slice_y_end, buf_slice_x_start:buf_slice_x_end] += valid_window

    # normalize
    # avoid amplification from dividing by tiny weights: use a safe denominator and zero out NaN/Inf
    weight_safe = weight_accum.clone()
    weight_safe[weight_safe < 1e-6] = 1.0
    output_hr = output_accum / weight_safe
    output_hr = torch.nan_to_num(output_hr, nan=0.0, posinf=0.0, neginf=0.0)
    
    # crop back to the valid region
    output_hr = output_hr[:, :, :H_hr, :W_hr]
    
    return output_hr

def apply_model_to_image(
    model, lr_cube, patch_size, step, batch_size, device,
    downsample_method=None,
    downsample_factor=None,
    norm_strategy=None,
    global_scale_factor=None,
    global_max_log_override=None,
    sampling_steps=None,
    eta=None,
    allow_norm_fallback=False,
    global_norm=None
):
    """
    Whole-image inference: normalize and reconstruct per channel in batches.
    (Priority 1: Modified to use Tiled Weighted Fusion)
    """
    # default parameters
    if downsample_factor is None: downsample_factor = DOWNSAMPLE_FACTOR
    if norm_strategy is None: norm_strategy = NORM_STRATEGY
    if global_scale_factor is None: global_scale_factor = GLOBAL_SCALE_FACTOR
    if downsample_method is None: downsample_method = DOWNSAMPLE_METHOD  # [fix] fall back to the config method

    # dynamically update the model's SR factor
    if hasattr(model, "update_sr_factor"):
        current_factor = getattr(model, 'sr_factor', None)
        if current_factor != downsample_factor:
            print(f"updating the inference model SR factor: {current_factor} -> {downsample_factor}")
            model.update_sr_factor(downsample_factor)
            model.to(device).eval()
    # detect whether it is a diffusion model
    is_diffusion_model = isinstance(model, DiffusionSuperResolution)
    
    # note: this function does whole-image inference (per channel); the patch_size and step arguments are unused.
    # regardless of patch_size, the full channel image is processed (after padding).
    
    if is_diffusion_model:
        sampling_steps_use = sampling_steps if sampling_steps is not None else DIFFUSION_SAMPLING_STEPS
        eta_use = eta if eta is not None else DIFFUSION_ETA
        print(f"diffusion model detected; using diffusion sampling for super-resolution")
        print(f"using {sampling_steps_use}-step diffusion sampling")
        if hasattr(model.diffusion, 'sampling_steps'):
            model.diffusion.sampling_steps = sampling_steps_use
    else:
        sampling_steps_use, eta_use = None, None
        print(f"standard regression model detected (UNet/SwinIR); using direct forward inference")
    
    # collect the sampling parameters
    # get the sampler type from config; supports 'direct' mode (single-step direct prediction, for diagnostics)
    _sampler_mode = getattr(apply_model_to_image, '_sampler_override', 'ddim')
    sampling_kwargs = {
        'sampler': _sampler_mode,
        'num_sampling_steps': sampling_steps_use,
        'eta': eta_use,
        'verbose': False
    }

    h_orig, w_orig, c = lr_cube.shape
    # (Removed heavy padding logic here, as tiling handles it internally/differently)
    # Just basic padding for safety if needed, but tiled_inference_weighted handles padding internally. 
    # Let's keep data as is, but calculate target size.
    hr_h = h_orig * downsample_factor
    hr_w = w_orig * downsample_factor
    
    hr_cube = np.zeros((hr_h, hr_w, c), dtype=np.float32)

    # === 1. pre-compute normalization params ===
    norm_ctx = {'strategy': norm_strategy, 'eps': 1e-8}
    
    if norm_strategy == 'channel_sqrt':
        # strictly follow training: use purely per-channel statistics
        # do not load any global/whole-file max, since channel_sqrt is defined per channel
        norm_ctx['sqrt_max'] = 1.0  # placeholder; actually computed inside the loop
        print(f"[inference norm] mode locked: channel_sqrt (per-channel independent normalization)")
        print(f"  └─ global statistics are ignored, strictly matching the training 'for c in channels' logic")
        print(f"  └─ noise floor: {DATASET_NOISE_FLOOR}")
        print(f"  └─ high percentile: p{float(CHANNEL_SQRT_HIGH_CLIP):.1f}")

    elif norm_strategy == 'image_shared_minmax':
        lr_min_file = float(lr_cube.min())
        lr_max_file = float(lr_cube.max())
        if lr_max_file <= lr_min_file:
            lr_max_file = lr_min_file + 1.0
        norm_ctx['min'] = lr_min_file
        norm_ctx['max'] = lr_max_file
        print(f"[inference norm] 'image_shared_minmax': min={lr_min_file:.2f}, max={lr_max_file:.2f}")

    elif norm_strategy == 'unified_diffusion_norm':
        g_min = 0.0
        g_max_train = None
        if global_norm and 'linear' in global_norm:
            g_min = global_norm['linear'].get('min', 0.0)
            g_max_train = global_norm['linear'].get('max')
        
        if g_max_train is None:
            print("warning: no global training max found; using the current file's 99.5 percentile as the baseline.")
            g_max_train = float(np.percentile(lr_cube[lr_cube > 0], 99.5)) if np.any(lr_cube > 0) else 1.0
        
        file_max = float(np.max(lr_cube)) if np.any(lr_cube > 0) else g_max_train
        
        if file_max > g_max_train:
            print(f"[norm adjust] file max {file_max:.1f} > training upper bound {g_max_train:.1f}. Temporarily widening the upper limit.")
            c_max_used = file_max
        else:
            print(f"[norm] file max {file_max:.1f} <= training upper bound {g_max_train:.1f}. Using the training upper bound.")
            c_max_used = g_max_train
            
        if c_max_used <= g_min: c_max_used = g_min + 1.0
        norm_ctx['min'] = g_min
        norm_ctx['max'] = c_max_used
        print(f"[final linear range] min={g_min:.2f} max={c_max_used:.2f}")

    # joint_scale no longer uses a global min/max
    elif norm_strategy == 'diffusion_norm':
        g_min, g_max = compute_global_minmax(lr_cube, mask_thr=MSI_ZERO_MASK_THRESHOLD, high_clip=99.5)
        norm_ctx['min'] = g_min
        norm_ctx['max'] = g_max
        print(f"[inference norm] file-level min/max: min={g_min:.2f}, max={g_max:.2f}")

    elif norm_strategy == 'log_unified_diffusion_norm':
        file_min_val = float(lr_cube.min())
        file_max_val = float(lr_cube.max())

        # training statistics (must come from the ckpt/json by default; otherwise fall back per allow_norm_fallback)
        train_min_log = 0.0
        train_log_max = None
        train_eps = 1e-8

        if global_max_log_override is not None:
            train_log_max = float(global_max_log_override)
            train_min_log = 0.0
            train_eps = 1e-8
            print(f"using the command-line override for global_max_log: {train_log_max:.3f}")

        elif global_norm and 'log' in global_norm:
            train_min_log = float(global_norm['log'].get('min_log', 0.0))
            train_log_max = float(global_norm['log']['max_log'])
            train_eps = float(global_norm['log'].get('eps', 1e-8))
            print(f"read params from global_norm['log']: min_log={train_min_log:.3f}, max_log={train_log_max:.3f}")

        elif global_norm and 'log_unified' in global_norm:
            # support old fields: when only max exists (no min), default min=0
            train_log_max = float(global_norm['log_unified']['global_log_max'])
            train_min_log = float(global_norm['log_unified'].get('min_log', 0.0))
            train_eps = float(global_norm['log_unified'].get('eps', 1e-8))
            print(f"read params from global_norm['log_unified']: min_log={train_min_log:.3f}, max_log={train_log_max:.3f}")

        else:
            if not allow_norm_fallback:
                raise RuntimeError(
                    "log_unified_diffusion_norm requires the training global_norm['log'] (min_log/max_log/eps); "
                    "not found and allow_norm_fallback=False."
                )
            # fallback (not recommended long-term): estimate from the current file
            vals = lr_cube[lr_cube > MSI_ZERO_MASK_THRESHOLD]
            if vals.size > 0:
                logs_np = np.log(vals + 1.0 + 1e-8)
                train_min_log = float(max(0.0, logs_np.min()))
                train_log_max = float(np.percentile(logs_np, LOG_HIGH_CLIP))
            else:
                train_min_log, train_log_max = 0.0, 1.0
            train_eps = 1e-8
            print(f"fallback: using a file-level log range (p{LOG_HIGH_CLIP}) min_log={train_min_log:.3f}, max_log={train_log_max:.3f}")

        # priority 1: strictly lock the training log_max by default (no expansion)
        if bool(ALLOW_LOG_EXPAND):
            current_file_max_log = float(np.log(file_max_val + 1.0 + train_eps))
            final_max_log = max(float(train_log_max), current_file_max_log) * 1.05
            print(f"[Log Norm] ALLOW_LOG_EXPAND=True: max_log {train_log_max:.3f} -> {final_max_log:.3f}")
        else:
            final_max_log = float(train_log_max)

        final_min_log = float(max(0.0, train_min_log))
        if final_max_log <= final_min_log:
            final_max_log = final_min_log + 1.0

        norm_ctx['log_min'] = final_min_log
        norm_ctx['log_max'] = final_max_log
        norm_ctx['eps'] = float(train_eps)
        print(f"[Log Norm] effective range: log_min={final_min_log:.3f}, log_max={final_max_log:.3f}, eps={train_eps:g}")

    elif norm_strategy == 'sqrt_unified_diffusion_norm':
        train_sqrt_max = 1.0
        if global_norm and 'sqrt_unified' in global_norm:
            train_sqrt_max = global_norm['sqrt_unified']['global_sqrt_max']
            print(f"[Sqrt Norm] loaded the global sqrt max from training stats: {train_sqrt_max:.4f}")
        else:
            print(f"warning: training stat sqrt_unified not found; falling back to a current-file estimate (not recommended long-term)")
            vals = lr_cube[lr_cube > 0]
            file_max = float(np.percentile(vals, 99.9)) if vals.size > 0 else 1.0
            train_sqrt_max = float(np.sqrt(max(file_max, 1.0)))
            print(f"[Sqrt Norm] fallback file_sqrt_max: {train_sqrt_max:.4f}")
        norm_ctx['sqrt_max'] = train_sqrt_max

    elif norm_strategy == 'sqrt_image_norm':
        # sqrt_image_norm is a "file-level" strategy: do not borrow sqrt_unified's global stats
        vals = lr_cube[lr_cube > 0]
        file_max = float(np.percentile(vals, 99.9)) if vals.size > 0 else 1.0
        file_max = max(file_max, 1.0)
        norm_ctx['sqrt_max'] = float(np.sqrt(file_max))
        print(f"[Sqrt Norm] sqrt_image_norm uses a file-level sqrt_max (p99.9): {norm_ctx['sqrt_max']:.4f}")

    elif norm_strategy == 'global_scale':
        # key inference-side fix:
        # 1) if a training-saved sqrt_unified.global_sqrt_max exists -> use it first (keeps train/infer consistent)
        # 2) only when the training stat is missing, allow file-wise as a fallback
        # --- safer global_scale selection (inference) ---
        trained_sqrt = None
        try:
            if global_norm and isinstance(global_norm, dict):
                su = global_norm.get('sqrt_unified', None)
                if isinstance(su, dict) and su.get('global_sqrt_max', None) is not None:
                    trained_sqrt = float(su['global_sqrt_max'])
        except Exception:
            trained_sqrt = None

        # compute per-file sqrt estimate (file_sqrt) robustly
        vals = lr_cube[lr_cube > MSI_ZERO_MASK_THRESHOLD]
        if vals.size > 0:
            file_linear_p = float(np.percentile(vals, float(FILEWISE_GLOBAL_SCALE_HIGH_CLIP)))
        else:
            file_linear_p = 1.0
        file_sqrt = float(max(FILEWISE_GLOBAL_SCALE_MIN, np.sqrt(max(file_linear_p, 0.0))))

        # decision rule
        # if file-level adaptation is enabled in config, force file_sqrt and ignore trained_sqrt
        if ENABLE_FILEWISE_GLOBAL_SCALE:
            norm_ctx['sqrt_max'] = file_sqrt
            print(f"[Global Scale] file-level adaptation enabled (ENABLE_FILEWISE_GLOBAL_SCALE=True); forcing file-wise sqrt={file_sqrt:.6f}")
        elif trained_sqrt is None or not np.isfinite(trained_sqrt) or trained_sqrt <= 0:
            norm_ctx['sqrt_max'] = file_sqrt
            print(f"[Global Scale] no training-saved sqrt; using file-wise sqrt={file_sqrt:.6f}")
        else:
            # if the training sqrt is much larger than the current file (dataset max >> file max), prefer file-wise
            if trained_sqrt > (file_sqrt * 3.0):
                norm_ctx['sqrt_max'] = file_sqrt
                print(f"[Global Scale] training sqrt ({trained_sqrt:.3f}) >> file sqrt ({file_sqrt:.3f}); using file-wise sqrt")
            else:
                norm_ctx['sqrt_max'] = trained_sqrt
                print(f"[Global Scale] using the training-saved sqrt_unified.global_sqrt_max: {trained_sqrt:.6f}")

    # joint_scale hint
    elif norm_strategy == 'joint_scale':
        print(f"[inference norm] joint_scale: per-channel MinMax normalization to [0, 1] (matches training)")

    CHANNEL_BATCH_SIZE = INFERENCE_CHANNEL_BATCH_SIZE
    _auto_psf_gate_env = str(os.environ.get('MSI_ENABLE_PSF_AUTO_GATE', '0')).strip().lower()
    auto_psf_gate_opt_in = _auto_psf_gate_env in ('1', 'true', 'yes', 'on')
    if str(downsample_method).strip().lower() == 'psf':
        print(f"[PSF Auto Gate] enabled={auto_psf_gate_opt_in} (set MSI_ENABLE_PSF_AUTO_GATE=1 to enable)")
    auto_psf_gate_debug_count = 0

    for batch_start in tqdm(range(0, c, INFERENCE_CHANNEL_BATCH_SIZE), desc=f"processing channel batches (weighted fusion)", position=0):
        batch_end = min(batch_start + INFERENCE_CHANNEL_BATCH_SIZE, c)
        batch_channels = range(batch_start, batch_end)
        batch_inputs, batch_denorm_params, batch_has_data = [], [], []
        batch_lr_masks = []
        batch_raw_sums = []
        batch_raw_maxs = []
        batch_robust_maxs = []  # robust upper bound consistent with normalization (for the safety clamp)
        for channel_idx in batch_channels:
            channel_image = lr_cube[:, :, channel_idx]
            batch_raw_sums.append(float(channel_image.sum()))
            batch_raw_maxs.append(float(channel_image.max()))
            lr_mask = channel_image > MSI_ZERO_MASK_THRESHOLD
            batch_lr_masks.append(torch.from_numpy(lr_mask).float())
            active_ratio = float(lr_mask.mean())
           
            # keep the original empty-channel filtering here, which is reasonable
            has_data = (float(channel_image.max()) > MSI_ZERO_MASK_THRESHOLD) and (
                active_ratio >= INFERENCE_EMPTY_CHANNEL_MIN_ACTIVE_RATIO
            )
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

            # joint_scale handling (per-channel, [0, 1])
            elif norm_strategy == 'joint_scale':
                # training normalizes to [0, 1] using min(lr, hr) and max(lr, hr)
                # at inference only LR is available, so approximate with LR's min/max
                c_min = float(input_tensor.min())
                c_max = float(input_tensor.max())
                if c_max > c_min:
                    # note: no *2-1 here; keep [0, 1]
                    input_tensor = (input_tensor - c_min) / (c_max - c_min + 1e-8)
                else:
                    input_tensor.zero_()
                input_tensor = input_tensor.float()
                denorm_params = ('joint_scale_01', c_min, c_max)

            elif norm_strategy == 'channel_sqrt':
                # compute the channel's robust max (consistent with training: percentile)
                vals = channel_image[channel_image > MSI_ZERO_MASK_THRESHOLD]
                if vals.size > 0:
                    clip_val = min(float(CHANNEL_SQRT_HIGH_CLIP), 99.99)
                    local_max = float(np.percentile(vals, clip_val))
                else:
                    local_max = 1.0

                # introduce DATASET_NOISE_FLOOR to exactly match the training dataset.py
                # training logic: max_val_lr = max(local_max, noise_floor)
                noise_floor = float(DATASET_NOISE_FLOOR) if DATASET_NOISE_FLOOR is not None else 100.0
                
                # near L1351, temporarily changed to:
                INFERENCE_NORM_K = 1.0   # sweep 1.0/1.3/1.6/2.0/2.5/3.0
                final_linear_max = max(local_max, noise_floor) * INFERENCE_NORM_K
                
                batch_robust_maxs.append(float(final_linear_max))

                sqrt_max = float(np.sqrt(final_linear_max))

                sqrts = torch.sqrt(input_tensor)
                v = (sqrts / (sqrt_max + 1e-8)) * NORM_HEADROOM_SCALE
                input_tensor = torch.clamp(v * 2 - 1, -1, 1).float()

                # denorm_params also carries back the "robust linear upper bound" for the safety clamp (consistent with normalization)
                denorm_params = ('channel_sqrt', sqrt_max / NORM_HEADROOM_SCALE, float(final_linear_max))

            elif norm_strategy == 'sqrt_unified_diffusion_norm':
                used_sqrt_max = norm_ctx['sqrt_max']
                sqrts = torch.sqrt(input_tensor)
                v = sqrts / (used_sqrt_max + 1e-8)
                input_tensor = torch.clamp(v * 2 - 1, -1, 1).float()
                denorm_params = ('sqrt_unified', used_sqrt_max)

            elif norm_strategy == 'sqrt_image_norm':
                sqrts = torch.sqrt(input_tensor)
                v = sqrts / (norm_ctx['sqrt_max'] + 1e-8)
                input_tensor = torch.clamp(v * 2 - 1, -1, 1).float()
                denorm_params = ('sqrt_image', norm_ctx['sqrt_max'])

            elif norm_strategy == 'log_image_norm':
                # compat: log_image_norm defaults to min=0
                log_min = float(norm_ctx.get('log_min', 0.0))
                log_max = float(norm_ctx['log_max'])
                logs = torch.log(input_tensor + 1.0 + norm_ctx['eps'])
                logs = torch.clamp(logs, min=log_min, max=log_max)
                v = (logs - log_min) / (log_max - log_min + 1e-8)
                input_tensor = torch.clamp(v * 2 - 1, -1, 1).float()
                denorm_params = ('log_image', log_min, log_max, norm_ctx['eps'])

            elif norm_strategy == 'log_unified_diffusion_norm':
                log_min = float(norm_ctx.get('log_min', 0.0))
                log_max = float(norm_ctx['log_max'])
                logs = torch.log(input_tensor + 1.0 + norm_ctx['eps'])
                logs = torch.clamp(logs, min=log_min, max=log_max)
                v = (logs - log_min) / (log_max - log_min + 1e-8)
                input_tensor = torch.clamp(v * 2 - 1, -1, 1).float()
                # denorm_params must carry log_min, otherwise denorm defaults to log_min=0 and biases intensity
                denorm_params = ('log_unified', log_min, log_max, norm_ctx['eps'])

            # joint_scale removed
            elif norm_strategy in ('image_shared_minmax', 'unified_diffusion_norm', 'diffusion_norm'):
                mn, mx = norm_ctx['min'], norm_ctx['max']
                if mx > mn:
                    v = (input_tensor - mn) / (mx - mn + 1e-8)
                    input_tensor = torch.clamp(v * 2 - 1, -1, 1).float()
                else:
                    input_tensor.fill_(-1.0)
                denorm_params = ('minmax', mn, mx)

            elif norm_strategy == 'absolute':
                if global_scale_factor is not None:
                    input_tensor = input_tensor * global_scale_factor
                input_tensor = input_tensor.float()
                denorm_params = ('absolute', global_scale_factor if global_scale_factor else 1.0)

            else:
                # Fallback
                mn = float(input_tensor.min()); mx = float(input_tensor.max())
                v = (input_tensor - mn)/(mx - mn + 1e-8)
                input_tensor = torch.clamp(v*2 - 1, -1, 1).float()
                denorm_params = ('minmax', mn, mx)
                 
            batch_inputs.append(input_tensor); batch_denorm_params.append(denorm_params)
        
        # batched inference
        if any(inp is not None for inp in batch_inputs):
            with torch.no_grad():
                valid_inputs = [inp for inp in batch_inputs if inp is not None]
                lr_batch = torch.cat(valid_inputs, dim=0).to(device).float().contiguous()

                # skip-mode inference input matches training: feed only 1-channel bicubic_up (no mask concat)
                if downsample_method == 'skip':
                    s = downsample_factor

                    # training: skip/inpainting = HR-size input (bicubic_up); the model itself no longer x4-upsamples
                    lr_batch_upsampled = F.interpolate(
                        lr_batch,
                        scale_factor=s,
                        mode='bicubic',
                        align_corners=False
                    )

                    input_to_infer = lr_batch_upsampled          # [B,1,H*s,W*s]
                    eff_sr_factor = 1                           # input is already HR-size
                    eff_patch_size = PATCH_SIZE_LR * s          # the tiling "input patch" should also be HR-size
                else:
                    # normal mode
                    input_to_infer = lr_batch
                    eff_sr_factor = downsample_factor
                    eff_patch_size = PATCH_SIZE_LR

                # === Priority 1: Use Tiled Weighted Fusion instead of direct whole-image inference ===
                if USE_TILED_FUSION_FOR_SMALL_IMAGES:
                    hr_norm = tiled_inference_weighted(
                        model,
                        input_to_infer,  # use the processed input
                        sr_factor=eff_sr_factor,  # 1 in skip mode, 4 in normal mode
                        patch_size_lr=eff_patch_size,  # HR patch size in skip mode
                        overlap_factor=OVERLAP_FACTOR,
                        device=device,
                        final_shape_hr=(hr_h, hr_w),
                        is_diffusion=is_diffusion_model,
                        sampling_kwargs=sampling_kwargs
                    ).float().cpu()
                else:
                    # for small images, run whole-image inference directly
                    if is_diffusion_model:
                        # whole-image inference directly, no overlap=0 Hann tiling (which introduces straight-line border artifacts)
                        hr_norm = model.super_resolution(
                            input_to_infer,
                            sampler=sampling_kwargs.get('sampler', 'ddim'),
                            num_sampling_steps=sampling_kwargs.get('num_sampling_steps', None),
                            eta=sampling_kwargs.get('eta', None),
                            verbose=bool(sampling_kwargs.get('verbose', False)),
                            target_hr_size=(hr_h, hr_w)
                        ).float().cpu()
                    else:
                        if hasattr(model, 'forward') and 'target_hr_size' in model.forward.__code__.co_varnames:
                            hr_norm = model(input_to_infer, target_hr_size=(hr_h, hr_w)).float().cpu()  # UNet processes the up-masked input
                        else:
                            hr_norm = model(input_to_infer).float().cpu()
                # ====================================================================================

                bidx = 0
                for ci, has_data in enumerate(batch_has_data):
                    if not has_data:
                        continue

                    denorm_params = batch_denorm_params[ci]
                    raw_out = hr_norm[bidx, 0]
                    
                    # for joint_scale, skip the hard [-1, 1] clamp and allow predictions above LR_max
                    # joint_scale normalizes to [0, 1] in training, but at inference LR_max may be below the true HR_max,
                    # so the model output may need to exceed 1.0 (i.e. exceed LR_max) to restore high-intensity signal.
                    # allow the output to exceed 1.0 under certain norm strategies (e.g. joint_scale and channel_sqrt)
                    if norm_strategy in ('joint_scale', 'channel_sqrt'):
                        out_norm = raw_out  # do not clamp the upper bound at inference, to stay consistent with training
                    else:
                        out_norm = torch.clamp(raw_out, -1.0, 1.0)

                    # -------------------------------------------------------------
                    # compute the background mask on the fly (fixes padding white blocks / background artifacts)
                    # important: use the normalized LR here, where the background is essentially -1 (true for channel_sqrt/global_scale/minmax)
                    # -------------------------------------------------------------
                    curr_lr_norm = lr_batch[bidx, 0].detach().cpu()  # [H,W] in [-1,1]
                    lr_is_bg = (curr_lr_norm <= -0.999).float()
                    hr_bg_mask = torch.nn.functional.interpolate(
                        lr_is_bg.unsqueeze(0).unsqueeze(0),
                        size=out_norm.shape[-2:],
                        mode='nearest'
                    ).squeeze().to(out_norm.device)

                    # provide hr_mask (foreground=1, background=0) for the INFERENCE_USE_HARD_MASK_IN_NORM branch
                    hr_mask = (1.0 - hr_bg_mask).clamp(0.0, 1.0)

                    # optional: enable the hard cut in norm space only when needed
                    if bool(INFERENCE_USE_HARD_MASK_IN_NORM):
                        thr = float(INFERENCE_HARD_MASK_THRESHOLD)
                        out_norm = torch.where(
                            hr_mask > thr,
                            out_norm,
                            torch.tensor(-1.0, device=out_norm.device)
                        )

                    # optional: enable the hard threshold that removes weak signal only when needed
                    if INFERENCE_NOISE_NORM_THRESHOLD is not None:
                        noise_threshold = float(INFERENCE_NOISE_NORM_THRESHOLD)
                        out_norm[out_norm < noise_threshold] = -1.0

                    # -------------------------------------------------------------
                    # PSF auto-fallback: when the user has not enabled any gating, do two things automatically:
                    # 1) background-bias correction (pull the background median back toward -1)
                    # 2) LR-guided soft gating (suppress broad noise-floor reddening)
                    # active only in PSF mode; does not affect training or other downsampling modes.
                    # -------------------------------------------------------------
                    auto_psf_gate_map = None
                    auto_psf_gate_enabled = (
                        auto_psf_gate_opt_in
                        and
                        str(downsample_method).strip().lower() == 'psf'
                        and (not bool(INFERENCE_LR_INTENSITY_GATE))
                        and (not bool(INFERENCE_USE_SOFT_MASK_IN_INTENSITY))
                        and (not bool(INFERENCE_USE_HARD_MASK_IN_NORM))
                    )

                    if auto_psf_gate_enabled:
                        try:
                            lr_01 = torch.clamp((curr_lr_norm + 1.0) * 0.5, 0.0, 1.0)
                            lr_flat = lr_01.reshape(-1)

                            if lr_flat.numel() >= 64:
                                q_bg = torch.quantile(lr_flat, 0.20)
                                q_fg = torch.quantile(lr_flat, 0.995)
                            else:
                                q_bg = torch.tensor(0.05, dtype=lr_01.dtype)
                                q_fg = torch.tensor(0.90, dtype=lr_01.dtype)

                            if float(q_fg) <= float(q_bg) + 1e-6:
                                q_fg = q_bg + 1e-3

                            bg_mask_lr = (lr_01 <= q_bg).float()
                            bg_mask_hr = torch.nn.functional.interpolate(
                                bg_mask_lr.unsqueeze(0).unsqueeze(0),
                                size=out_norm.shape[-2:],
                                mode='nearest'
                            ).squeeze().to(out_norm.device)

                            bg_vals = out_norm[bg_mask_hr > 0.5]
                            if bg_vals.numel() >= 64:
                                bg_median = torch.median(bg_vals)
                                shift = torch.clamp(bg_median + 1.0, min=0.0, max=1.0)
                                out_norm = out_norm - 0.85 * shift
                            else:
                                shift = torch.tensor(0.0, dtype=out_norm.dtype)

                            gate_lr = torch.clamp((lr_01 - q_bg) / (q_fg - q_bg + 1e-8), 0.0, 1.0)
                            auto_psf_gate_map = torch.nn.functional.interpolate(
                                gate_lr.unsqueeze(0).unsqueeze(0),
                                size=out_norm.shape[-2:],
                                mode='bilinear',
                                align_corners=False
                            ).squeeze().to(out_norm.device)
                            auto_psf_gate_map = torch.pow(torch.clamp(auto_psf_gate_map, 0.0, 1.0), 0.65)

                            if auto_psf_gate_debug_count < 3:
                                print(
                                    f"[PSF Auto Gate] q20={float(q_bg):.4f}, q99.5={float(q_fg):.4f}, "
                                    f"norm_bg_shift={float(shift):.4f}"
                                )
                                auto_psf_gate_debug_count += 1
                        except Exception as _auto_gate_err:
                            if auto_psf_gate_debug_count < 3:
                                print(f"[PSF Auto Gate] skipped due to: {_auto_gate_err}")
                                auto_psf_gate_debug_count += 1

                    # === denormalization ===
                    tag = denorm_params[0] if denorm_params else None
                    out_int = torch.zeros_like(out_norm)

                    # denormalization logic unchanged
                    if tag in ('sqrt_image', 'sqrt_unified'):
                        _, s_max = denorm_params
                        out01 = (out_norm + 1.0) * 0.5
                        out_sqrt = out01 * s_max
                        out_int = out_sqrt ** 2
                        
                    elif tag == 'global_scale':
                        _, s_max = denorm_params
                        out01 = (out_norm + 1.0) * 0.5
                        out_sqrt = out01 * s_max
                        out_int = out_sqrt ** 2

                    # joint_scale_01 denormalization
                    elif tag == 'joint_scale_01':
                        _, c_min, c_max = denorm_params
                        # the output should be within [0, 1], but allow exceeding 1.0 to support intensity amplification
                        # remove the upper clamp(..., 1.0); keep only the non-negativity constraint
                        out01 = torch.clamp(out_norm, min=0.0)
                        out_int = out01 * (c_max - c_min) + c_min
                        out_int = torch.clamp(out_int, min=0.0)

                    elif tag == 'channel_sqrt':
                        # support both new and old tuples:
                        # new: ('channel_sqrt', s_max, robust_linear_max)
                        # old: ('channel_sqrt', s_max)
                        if len(denorm_params) >= 3:
                            _, s_max, robust_linear_max = denorm_params[:3]
                        else:
                            _, s_max = denorm_params
                            robust_linear_max = batch_raw_maxs[ci]

                        out01 = (out_norm + 1.0) * 0.5
                        
                        # prevent background noise (negative values) from becoming bright spots after squaring
                        # the output may be < -1.0 (e.g. -1.2), making out01 < 0
                        # must clamp to 0 before the square denormalization
                        out01 = torch.clamp(out01, min=0.0)

                        out_sqrt = out01 * float(s_max)
                        out_int = out_sqrt ** 2

                        # keep only this clamp (controlled and tied to channel_sqrt semantics)
                        if bool(INFERENCE_CHANNEL_SQRT_CLAMP_ENABLE):
                            raw_max = float(batch_raw_maxs[ci])
                            base = float(robust_linear_max)
                            if bool(INFERENCE_CHANNEL_SQRT_CLAMP_BASE_USE_RAW_MAX):
                                base = max(base, raw_max)
                            limit_val = base * float(INFERENCE_CHANNEL_SQRT_CLAMP_MULT)
                            if limit_val > 0:
                                out_int = torch.clamp(out_int, max=limit_val)

                    elif tag == 'minmax':
                        _, c_min, c_max = denorm_params
                        out01 = (out_norm + 1.0) * 0.5
                        out_int = out01 * (c_max - c_min) + c_min
                        out_int = torch.clamp(out_int, min=0.0)
                    
                    elif tag == 'log_unified' or tag == 'log_image':
                        # denorm: out01 -> [log_min, log_max] -> exp -> -1
                        # support the old tuple structure: ('log_unified', log_max, eps)
                        if len(denorm_params) == 3:
                            _, log_max, eps = denorm_params
                            log_min = 0.0
                        else:
                            _, log_min, log_max, eps = denorm_params

                        out01 = (out_norm + 1.0) * 0.5
                        out_log = out01 * (float(log_max) - float(log_min)) + float(log_min)
                        out_int = torch.exp(out_log) - 1.0 - float(eps)
                        out_int = torch.clamp(out_int, min=0.0)

                    else:
                        out_int = torch.clamp(out_norm, min=0.0)

                    # -------------------------------------------------------------
                    # optional: LR-intensity soft gating to suppress background reddening
                    # - INFERENCE_LR_INTENSITY_GATE: continuous intensity gating
                    # - INFERENCE_USE_SOFT_MASK_IN_INTENSITY: foreground soft-mask gating
                    # both default off; when on they only affect inference post-processing, not training.
                    # -------------------------------------------------------------
                    if bool(INFERENCE_LR_INTENSITY_GATE):
                        if tag == 'joint_scale_01':
                            lr_gate_01 = torch.clamp(curr_lr_norm, 0.0, 1.0)
                        else:
                            lr_gate_01 = torch.clamp((curr_lr_norm + 1.0) * 0.5, 0.0, 1.0)
                        gate_map = torch.nn.functional.interpolate(
                            lr_gate_01.unsqueeze(0).unsqueeze(0),
                            size=out_int.shape[-2:],
                            mode='bilinear',
                            align_corners=False
                        ).squeeze().to(out_int.device)
                        gate_power = float(INFERENCE_LR_GATE_POWER) if INFERENCE_LR_GATE_POWER is not None else 1.0
                        gate_map = torch.pow(torch.clamp(gate_map, 0.0, 1.0), max(gate_power, 1e-6))
                        out_int = out_int * gate_map

                    if bool(INFERENCE_USE_SOFT_MASK_IN_INTENSITY):
                        soft_mask = torch.nn.functional.interpolate(
                            (1.0 - lr_is_bg).unsqueeze(0).unsqueeze(0),
                            size=out_int.shape[-2:],
                            mode='bilinear',
                            align_corners=False
                        ).squeeze().to(out_int.device)
                        soft_power = float(INFERENCE_SOFT_MASK_POWER) if INFERENCE_SOFT_MASK_POWER is not None else 1.0
                        soft_mask = torch.pow(torch.clamp(soft_mask, 0.0, 1.0), max(soft_power, 1e-6))
                        out_int = out_int * soft_mask

                    # PSF auto-fallback gating (triggers only when all manual gates are off)
                    if auto_psf_gate_map is not None:
                        out_int = out_int * auto_psf_gate_map

                    # force background to 0 only in hard-mask mode, to avoid removing weak signal and creating grids/breaks
                    # -------------------------------------------------------------
                    if bool(INFERENCE_USE_HARD_MASK_IN_NORM):
                        out_int = torch.where(hr_bg_mask.bool(), torch.zeros_like(out_int), out_int)

                    # write back into the cube
                    hr_cube[..., batch_start + ci] = out_int.cpu().numpy().astype(np.float32, copy=False)
                    bidx += 1

        # GC / VRAM cleanup: ensure it runs inside the batch loop
        if ((batch_start // CHANNEL_BATCH_SIZE) % int(INFERENCE_MEMORY_CLEANUP_INTERVAL)) == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            import gc
            gc.collect()

    # garbage collection
    if ((batch_start // CHANNEL_BATCH_SIZE) % int(INFERENCE_MEMORY_CLEANUP_INTERVAL)) == 0:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()
    # crop back to the original size
    hr_cube = hr_cube[0:h_orig * downsample_factor, 0:w_orig * downsample_factor, :]

    # =========================================================
    # intensity correction: masked mean (averaged only over signal regions)
    # avoids the background dominating and distorting the mean correction
    # =========================================================
    lr_mask = lr_cube > float(MSI_ZERO_MASK_THRESHOLD)
    hr_mask = hr_cube > float(MSI_ZERO_MASK_THRESHOLD)

    lr_vals = lr_cube[lr_mask]
    hr_vals = hr_cube[hr_mask]

    lr_mean = float(lr_vals.mean()) if lr_vals.size else 0.0
    hr_mean = float(hr_vals.mean()) if hr_vals.size else 0.0

    print(f"applying intensity correction (masked mean): LR mean={lr_mean:.4e}, HR mean={hr_mean:.4e}")

    if bool(APPLY_GLOBAL_MEAN_INTENSITY_RESCALE):
        if hr_mean > 1e-6 and lr_mean > 0:
            global_scale_ratio = lr_mean / hr_mean
            ratio_clamped = np.clip(global_scale_ratio, 0.5, 3.0)
            print(f"  └─ raw ratio: {global_scale_ratio:.4f}, applied scale: {ratio_clamped:.4f}")
            hr_cube = hr_cube * ratio_clamped
        else:
            print("  └─ masked mean invalid; skipping correction")
    else:
        print("  └─ global masked-mean scaling disabled (APPLY_GLOBAL_MEAN_INTENSITY_RESCALE=False)")

    # =========================================================
    # === [GAN fix / diagnostic] background hard mask ===
    # ---------------------------------------------------------
    # problem:
    #   after GAN training, G fills fake texture where LR=0 (~3e5 red backdrop),
    #   because training patches are almost all tissue, so D never saw "all-black is also real",
    #   so during whole-image inference G is reluctant to output 0.
    #
    # how the switch works (data consistency):
    #   where LR <= threshold (background), the corresponding sf×sf HR region is forced to 0.
    #   for the pure-regression model (E105) it barely matters (it is already near 0);
    #   for the GAN model (E120) it removes the background fill and notably improves PSNR/SSIM/LPIPS.
    #
    # enable (Windows PowerShell):  $env:MSI_ENABLE_BG_HARD_MASK = "1"
    # enable (Windows cmd):          set MSI_ENABLE_BG_HARD_MASK=1
    # default (unset):                 disabled, keeps the original behavior
    # =========================================================
    import os as _os_bgmask
    _enable_bg_hard_mask = _os_bgmask.environ.get('MSI_ENABLE_BG_HARD_MASK', '0') == '1'
    if _enable_bg_hard_mask:
        sf = int(downsample_factor) if downsample_factor is not None else int(DOWNSAMPLE_FACTOR)
        # 1. build the LR background mask (True = background, shape [lr_h, lr_w, c])
        lr_bg_mask = lr_cube <= float(MSI_ZERO_MASK_THRESHOLD)
        # 2. nearest-upsample to HR resolution (sf×sf block replication)
        hr_bg_mask_full = np.repeat(np.repeat(lr_bg_mask, sf, axis=0), sf, axis=1)
        # 3. align with the hr_cube shape (hr_cube was cropped to h_orig*sf, w_orig*sf)
        h_hr, w_hr = hr_cube.shape[0], hr_cube.shape[1]
        hr_bg_mask = hr_bg_mask_full[:h_hr, :w_hr, :]
        # 4. compute stats and apply
        n_bg_pixels = int(hr_bg_mask.sum())
        n_total_pixels = hr_bg_mask.size
        bg_ratio = 100.0 * n_bg_pixels / max(1, n_total_pixels)
        # mean SR intensity over background positions (diagnostic: shows whether G filled the background)
        sr_bg_vals = hr_cube[hr_bg_mask]
        sr_bg_mean = float(sr_bg_vals.mean()) if sr_bg_vals.size > 0 else 0.0
        sr_bg_max = float(sr_bg_vals.max()) if sr_bg_vals.size > 0 else 0.0
        print(f"[BG-Hard-Mask] enabled: LR<={MSI_ZERO_MASK_THRESHOLD} -> SR=0")
        print(f"  └─ zeroed pixels: {bg_ratio:.2f}% ({n_bg_pixels:,} / {n_total_pixels:,})")
        print(f"  └─ SR background mean before zeroing: {sr_bg_mean:.4e}, max: {sr_bg_max:.4e}")
        print(f"  └─ (if this mean is far above 0, G filled fake signal into the background -> GAN failure mode)")
        hr_cube = np.where(hr_bg_mask, hr_cube.dtype.type(0), hr_cube)
    else:
        print("[BG-Hard-Mask] disabled (enable in PowerShell: $env:MSI_ENABLE_BG_HARD_MASK=\"1\")")

    # === physical-consistency back-fill (data consistency for skip) ===
    # under skip degradation, LR observations sit at HR (y*s, x*s). Inject them to remove blur/bias at the grid points.
    # note: done after intensity correction so the final output is exactly consistent at the observed points.
    if (downsample_method == 'skip'):
        print(f"[Skip-Reinject] method=skip, enabled={ENABLE_SKIP_REINJECT}, alpha={SKIP_REINJECT_ALPHA}")

    if (downsample_method == 'skip') and ENABLE_SKIP_REINJECT:
        s = int(downsample_factor) if downsample_factor is not None else int(DOWNSAMPLE_FACTOR)
        if s > 0:
            limit_y = min(lr_cube.shape[0], hr_cube.shape[0] // s)
            limit_x = min(lr_cube.shape[1], hr_cube.shape[1] // s)

            if (limit_y > 0) and (limit_x > 0):
                print(f"[Data Consistency] reinjecting skip observation points into HR (alpha={SKIP_REINJECT_ALPHA}) ...")
                hr_y = slice(0, limit_y * s, s)
                hr_x = slice(0, limit_x * s, s)
                lr_y = slice(0, limit_y)
                lr_x = slice(0, limit_x)

                if float(SKIP_REINJECT_ALPHA) <= 0.0:
                    hr_cube[hr_y, hr_x, :] = lr_cube[lr_y, lr_x, :]
                else:
                    a = float(SKIP_REINJECT_ALPHA)
                    hr_cube[hr_y, hr_x, :] = (1.0 - a) * hr_cube[hr_y, hr_x, :] + a * lr_cube[lr_y, lr_x, :]

    return hr_cube

def save_imzml(hr_cube, reference_mzs, output_path, original_imzml_path, scale_factor=DOWNSAMPLE_FACTOR):
    h, w, c = hr_cube.shape
    print(f"saving the imzML file, image size: {h}x{w}, channels: {c}")
    
    # coordinate handling compatible with PSF/R dummy files
    # the previous error was because ImzMLParser was outside the try block
    min_x, min_y = 1, 1
    
    try:
        # 1. quickly check whether it is a dummy file to avoid parse errors
        is_dummy = False
        try:
            with open(original_imzml_path, 'r') as f:
                header = f.read(100)
                if "Placeholder" in header or len(header) < 10:
                    is_dummy = True
        except:
            pass
            
        if is_dummy:
            raise ValueError("Detected PSF Dummy file (Placeholder)")

        # 2. initialize the parser only once it is confirmed not a dummy file
        parser = ImzMLParser(original_imzml_path)
        all_coords = np.array(parser.coordinates)
        
        # compute the minimum coordinates
        min_x = int(np.min(all_coords[:, 0]))
        min_y = int(np.min(all_coords[:, 1]))
        print(f"reused the original coordinate origin: ({min_x}, {min_y})")

    except Exception as e:
        # catch all XML parse errors or dummy errors
        print(f"could not parse the original imzML coordinates (possibly PSF/R format); resetting the origin to ({min_x}, {min_y})")
        # keep the defaults min_x=1, min_y=1
        
    # =================================================

    with ImzMLWriter(output_path, mz_dtype=np.float64, intensity_dtype=np.float32, mode="processed") as writer:
        for y_idx in tqdm(range(h), desc="saving imzML (rows)"):
            for x_idx in range(w):
                # use integer coordinates directly, accounting for the scale factor
                imzml_x = min_x + x_idx
                imzml_y = min_y + y_idx
                
                pixel_data = hr_cube[y_idx, x_idx, :]

                # per-pixel spectrum sparsification: relative threshold + Top-K
                pix_max = float(pixel_data.max()) if pixel_data.size else 0.0
                rel_thr = (pix_max * SAVE_RELATIVE_MIN_INTENSITY_RATIO) if (SAVE_RELATIVE_MIN_INTENSITY_RATIO and pix_max > 0) else 0.0
                thr = max(float(SAVE_MIN_INTENSITY), float(rel_thr))
                non_zero_indices = np.where(pixel_data > thr)[0]

                if (SAVE_TOP_K_PER_PIXEL is not None) and (int(SAVE_TOP_K_PER_PIXEL) > 0) and (len(non_zero_indices) > int(SAVE_TOP_K_PER_PIXEL)):
                    k = int(SAVE_TOP_K_PER_PIXEL)
                    vals = pixel_data[non_zero_indices]
                    topk_local = np.argpartition(vals, -k)[-k:]
                    non_zero_indices = non_zero_indices[topk_local]
                    non_zero_indices.sort()

                if len(non_zero_indices) > 0:
                    mzs = reference_mzs[non_zero_indices].astype(np.float64)
                    ints = pixel_data[non_zero_indices].astype(np.float32)
                    writer.addSpectrum(mzs, ints, (imzml_x, imzml_y, 1))
                else:
                    writer.addSpectrum(
                        np.array([reference_mzs[0]], dtype=np.float64),
                        np.array([0.0], dtype=np.float32),
                        (imzml_x, imzml_y, 1)
                    )
    
    print(f"coordinate system mappings:")
    print(f"  HR pixel (0,0) -> coordinate ({min_x}, {min_y})")
    print(f"  HR pixel ({w-1},{h-1}) -> coordinate ({min_x + w-1}, {min_y + h-1})")

def calculate_image_quality_score(image, method='intensity'):
    """
    Compute a quality score for a single ion image, used for ranking.
    
    Args:
        image: 2D numpy array (HR ground truth)
        method: 'intensity' or 'structure'
    """
    if image is None: 
        return 0.0
    
    # base metric: total ion intensity
    # high-intensity ions usually have a better SNR
    total_intensity = np.sum(image)
    
    if method == 'intensity':
        return total_intensity
        
    elif method == 'structure':
        # advanced metric: intensity * spatial coverage (approximates structure)
        # simple threshold segmentation
        threshold = np.max(image) * 0.01
        binary_mask = image > threshold
        pixel_count = np.sum(binary_mask)
        
        # avoid all-black images
        if pixel_count == 0:
            return 0.0
            
        # connected-component analysis (penalizes images with only scattered noise)
        labeled_mask, num_components = ndimage.label(binary_mask, structure=ndimage.generate_binary_structure(2, 1))
        
        if num_components == 0:
            return 0.0
            
        # compute the size of the largest connected region
        component_sizes = ndimage.sum(binary_mask, labeled_mask, range(1, num_components + 1))
        max_component_size = np.max(component_sizes) if len(component_sizes) > 0 else 0
        
        # score = total intensity * (weight of the largest-region fraction)
        # meaning: reward high intensity and energy concentrated in a large tissue region, not scattered noise
        connectivity_ratio = max_component_size / (pixel_count + 1e-8)
        score = total_intensity * connectivity_ratio
        return score
    
    return 0.0

def calculate_metrics(original, prediction, mask=None):
    """
    Compute image-quality metrics according to the config.
    - legacy_masked: the original masked evaluation protocol
    - mosr: MOSR/BasicSR protocol (whole image + percentile hotspot removal + PSNR/SSIM in the 255 domain)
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

    # === LPIPS (Learned Perceptual Image Patch Similarity) ===
    lpips_value = -1.0  # -1 means not computed
    try:
        lpips_net, lpips_ok = _get_lpips_model('cpu')
        if lpips_ok and lpips_net is not None:
            # LPIPS expects inputs in [-1, 1], and small images error during deep downsampling.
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

    # === NIQE (Natural Image Quality Evaluator, no-reference, lower is better) ===
    niqe_value = -1.0  # -1 means not computed
    try:
        niqe_net, niqe_ok = _get_niqe_model('cpu')
        if niqe_ok and niqe_net is not None:
            # NIQE is sensitive to small images; upsample to at least 96x96 to keep it computable.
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

def evaluate_hr_cube(hr_cube, original_hr_cube=None, calc_high_quality=True, use_top_k=None, top_k_num=None):
    """
    Evaluate the quality of the HR image cube.
    Adds a Top-K selection mechanism that reports metrics only for high-quality channels.
    """
    # if no original HR is provided, return statistics only
    if original_hr_cube is None:
        non_zero = hr_cube[hr_cube > 0]
        stats = {
            'min': hr_cube.min(),
            'max': hr_cube.max(),
            'mean': hr_cube.mean(),
            'non_zero_mean': non_zero.mean() if len(non_zero) > 0 else 0
        }
        return {'type': 'stats_only', 'stats': stats}
    
    # ensure dimensions match
    h, w, c = hr_cube.shape
    orig_h, orig_w, orig_c = original_hr_cube.shape
    
    if h != orig_h or w != orig_w or c != orig_c:
        print(f"warning: cropping dimensions to match: ({h}x{w}x{c}) vs ({orig_h}x{orig_w}x{orig_c})")
        min_h, min_w, min_c = min(h, orig_h), min(w, orig_w), min(c, orig_c)
        hr_cube = hr_cube[:min_h, :min_w, :min_c]
        original_hr_cube = original_hr_cube[:min_h, :min_w, :min_c]
    
    h, w, c = hr_cube.shape
    
    # list to store detailed results
    # format: {'metrics': dict, 'quality_score': float, 'channel_idx': int}
    detailed_results = []

    if use_top_k is None:
        use_top_k = bool(EVAL_USE_TOP_K)
    if top_k_num is None:
        top_k_num = int(EVAL_TOP_K_NUM)

    print(f"evaluating {c} channels (selection mode: {EVAL_SORT_METRIC if use_top_k else 'ALL'})...")
    print(f"evaluation protocol: {EVAL_PROTOCOL} (MOSR hotspot percentile={EVAL_MOSR_HOTSPOT_PERCENTILE})")

    for i in tqdm(range(c), desc="computing metrics"):

        hr_channel = hr_cube[:, :, i]
        orig_channel = original_hr_cube[:, :, i]
        
        ch_max = orig_channel.max();
        
        # 1. compute this channel's quality score (based on the original GT image)
        # we want channels that are high quality in the ground truth, to see how well the model restores them
        q_score = calculate_image_quality_score(orig_channel, method=EVAL_SORT_METRIC)
        
        # if the channel is all zeros (no signal), skip it or give it a score of 0
        if ch_max <= 1e-6:
            metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse':  0.0, 'pcc': 0.0, 'lpips': -1.0, 'niqe': -1.0}
            detailed_results.append({'metrics': metrics, 'quality_score': 0.0, 'channel_idx': i})
            continue
            
        protocol = str(EVAL_PROTOCOL).strip().lower()
        if protocol == 'mosr':
            # MOSR protocol: whole-image evaluation, no foreground-mask pixel filtering.
            metrics = calculate_metrics(orig_channel, hr_channel, mask=None)
        else:
            threshold = ch_max * 0.001

            # legacy protocol: compute only on the foreground mask.
            mask = orig_channel > threshold

            # ensure the mask has at least a few pixels
            if mask.sum() < 5:
                metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': -1.0, 'niqe': -1.0}
            else:
                metrics = calculate_metrics(orig_channel, hr_channel, mask)
            
        detailed_results.append({
            'metrics': metrics, 
            'quality_score': q_score, 
            'channel_idx': i
        })

    # --- selection logic ---
    # 1. sort by quality score descending
    detailed_results.sort(key=lambda x: x['quality_score'], reverse=True)
    
    # 2. decide how many channels to keep
    total_valid = len([r for r in detailed_results if r['metrics']['psnr'] > 0])
    
    if use_top_k:
        # take the top K, but not more than the actual valid channels
        top_k = min(top_k_num, total_valid)
        print(f"selecting the Top {top_k} (Total Valid: {total_valid}) channels for averaging...")
        selected_results = detailed_results[:top_k]
        selection_tag = f"Top {top_k}"
    else:
        # use all valid channels
        selected_results = [r for r in detailed_results if r['metrics']['psnr'] > 0]
       
        selection_tag = "All Valid"

    # 3. compute the average metrics
    avg_metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': 0.0, 'niqe': 0.0}
    count = 0
    lpips_count = 0  # count of valid LPIPS values
    niqe_count = 0   # count of valid NIQE values
    
    # plain metric lists for plotting
    final_channel_metrics = []
    
    for item in selected_results:
        m = item['metrics']
        # again, only count the valid ones
        if m['psnr'] > 0:
            for k in ('psnr', 'ssim', 'mae', 'mse', 'pcc'):
                avg_metrics[k] += m.get(k, 0.0)
            if m.get('lpips', -1.0) >= 0:
                avg_metrics['lpips'] += m['lpips']
                lpips_count += 1
            if m.get('niqe', -1.0) >= 0:
                avg_metrics['niqe'] += m['niqe']
                niqe_count += 1
            
            # keep the channel index and quality score for CSV output
            m_out = m.copy()
            m_out['channel_idx'] = item['channel_idx']
            m_out['quality_score'] = item['quality_score']
            final_channel_metrics.append(m_out)
            
            count += 1
            
    if count > 0:
        for k in ('psnr', 'ssim', 'mae', 'mse', 'pcc'):
            avg_metrics[k] /= count
        avg_metrics['lpips'] = avg_metrics['lpips'] / lpips_count if lpips_count > 0 else -1.0
        avg_metrics['niqe'] = avg_metrics['niqe'] / niqe_count if niqe_count > 0 else -1.0

    print(f"evaluation done. Selection: {selection_tag}, channels actually computed: {count}")

    return {
        'type': 'full_comparison',
        'average_metrics': avg_metrics,
        'channel_metrics': final_channel_metrics,  # return only the selected ones for plotting
        'valid_channels': count,
        'total_channels': c,
        'selection_tag': selection_tag  # used later for printing or naming saved files
    }

def plot_channel_metrics(channel_metrics, output_path, label="All", tag=None):
    """
    Plot per-channel evaluation metrics as violin plots and save as a PNG.
    Includes: PSNR, SSIM, PCC, LPIPS (optional), MAE, MSE.
    """
    # supports a label (e.g. All Valid / Top 50)
    label = label or "All"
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
    if ncols == 1: axes = [axes]
    fig.suptitle(f'Channel Metrics Distribution ({label})', fontsize=16)

    def _violin(ax, data, title, ylabel, fmt='.2f'):
        if data:
            ax.violinplot([data], showmeans=True, showmedians=True)
            ax.text(0.05, 0.95, f'Avg: {np.mean(data):{fmt}}', transform=ax.transAxes, fontsize=10, va='top')
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks([1])
        ax.set_xticklabels([label])
        ax.grid(True, alpha=0.3)

    idx = 0
    _violin(axes[idx], psnr_all, 'PSNR (dB)', 'PSNR', '.2f'); idx += 1
    _violin(axes[idx], ssim_all, 'SSIM', 'SSIM', '.4f'); idx += 1
    _violin(axes[idx], pcc_all, 'PCC', 'PCC', '.4f'); idx += 1
    if has_lpips:
        _violin(axes[idx], lpips_all, 'LPIPS ↓', 'LPIPS', '.4f'); idx += 1
    if has_niqe:
        _violin(axes[idx], niqe_all, 'NIQE ↓', 'NIQE', '.4f'); idx += 1
    _violin(axes[idx], mae_all, 'MAE', 'MAE', '.6f'); idx += 1
    _violin(axes[idx], mse_all, 'MSE', 'MSE', '.6f')

    plt.tight_layout()
    tag_norm = None
    if tag:
        tag_norm = str(tag).strip().lower()
        for ch in [' ', '-', ':', '/', '\\', '|']:
            tag_norm = tag_norm.replace(ch, '_')
        while '__' in tag_norm:
            tag_norm = tag_norm.replace('__', '_')
        tag_norm = tag_norm.strip('_')
    suffix = f"_{tag_norm}" if tag_norm else ""
    plot_path = output_path.replace('.imzML', f'_channel_metrics{suffix}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"channel-metric analysis plot saved to: {plot_path}")
    print(f"  - channels: {len(psnr_all)}, mean PSNR: {np.mean(psnr_all) if psnr_all else 0:.2f}dB")
    print(f"  - mean SSIM: {np.mean(ssim_all) if ssim_all else 0:.4f}")
    print(f"  - mean PCC:  {np.mean(pcc_all) if pcc_all else 0:.4f}")
    if has_lpips:
        print(f"  - mean LPIPS: {np.mean(lpips_all):.4f}")
    if has_niqe:
        print(f"  - mean NIQE:  {np.mean(niqe_all):.4f}")


def _resolve_r_export_anchor(eval_ref_path):
    """
    Normalize the user-chosen evaluation reference path into an anchor path recognizable by the R-exported data.
    Supports .npy / _metadata.csv / _mz.txt / .RData as entry points.
    """
    p = os.path.abspath(eval_ref_path)
    lower = p.lower()

    if lower.endswith('_metadata.csv'):
        return p[:-len('_metadata.csv')] + '_matrix.npy'
    if lower.endswith('_mz.txt'):
        return p[:-len('_mz.txt')] + '_matrix.npy'
    if lower.endswith('.npy'):
        return p
    if lower.endswith('.rdata'):
        # cardinal_clean.R outputs *_cleaned_msi.RData by default
        if lower.endswith('_cleaned_msi.rdata'):
            return p[:-len('_cleaned_msi.RData')] + '_matrix.npy'
        return os.path.splitext(p)[0] + '_matrix.npy'

    return p


def load_reference_cube_for_evaluation(eval_ref_path, reference_mzs):
    """
    Unified loading of the evaluation reference ground truth:
    - .imzML: the original load_imzml_to_cube path
    - R-export entry (.npy/.RData/_metadata.csv/_mz.txt): load_r_processed_data
    Returns: (cube, display_source)
    """
    if not eval_ref_path:
        return None, None

    src = os.path.abspath(eval_ref_path)
    ext = os.path.splitext(src)[1].lower()

    base_name = os.path.basename(src).lower()
    if 'downsampled' in base_name:
        print("the evaluation reference filename contains 'downsampled', which is usually an LR file, not the HR ground truth.")
        print("   using it for PSNR/SSIM would distort the metrics; choose the reference file for the original HR.")

    if ext == '.imzml':
        cube, _, _ = load_imzml_to_cube(src, reference_mzs)
        return cube, src

    # non-imzML inputs go through the R-export loading path
    anchor = _resolve_r_export_anchor(src)
    cube, _, _ = load_r_processed_data(anchor, target_mzs=reference_mzs, mz_tolerance=MZ_TOLERANCE)
    if cube is not None:
        return cube, anchor

    print(f"could not load the ground truth from the evaluation reference: {src}")
    print("   supports .imzML, or R-exported .npy/.RData/_metadata.csv/_mz.txt entry points.")
    print("   if you choose .RData, first run export_to_py.R to generate matching *_matrix.npy and *_metadata.csv.")
    return None, src


def run_gui_evaluation(args, hr_cube, reference_mzs):
    """Extracted GUI evaluation flow; high-quality-channel handling has been removed."""
    root = Tk(); root.withdraw()
    evaluate_option = messagebox.askyesno(
        "evaluation options",
        "compute evaluation metrics such as PSNR?\n\n"
        "if yes, you can provide:\n"
        "1) the original high-resolution imzML\n"
        "2) an R-export entry (.npy / .RData / _metadata.csv / _mz.txt)"
    )
    if not evaluate_option:
        root.destroy()
        return
    print("please choose the original high-resolution file for comparison (imzML or R-export entry)...")
    original_hr_path = filedialog.askopenfilename(
        title="choose the evaluation reference file (imzML or R-export entry)",
        filetypes=[
            ("supported evaluation files", "*.imzML *.npy *.RData *_metadata.csv *_mz.txt"),
            ("imzML files", "*.imzML"),
            ("NumPy matrices", "*.npy"),
            ("RData files", "*.RData"),
            ("CSV metadata", "*_metadata.csv"),
            ("MZ text", "*_mz.txt"),
            ("all files", "*.*")
        ]
    )
    if not original_hr_path:
        root.destroy()
        return
    print(f"loading the evaluation reference file: {original_hr_path}")
    
    # add a memory check
    import psutil
    memory = psutil.virtual_memory()
    print(f"system memory: total {memory.total / (1024**3):.1f} GB, available {memory.available / (1024**3):.1f} GB")
    
    try:
        original_hr_cube, resolved_source = load_reference_cube_for_evaluation(original_hr_path, reference_mzs)
        if original_hr_cube is None:
            print("failed to load the evaluation reference file")
            root.destroy()
            return
        print(f"evaluation reference loaded successfully: {resolved_source}")
    except MemoryError:
        print("out of memory: cannot load the original high-resolution file")
        messagebox.showerror("memory error", "not enough system memory to load the original high-resolution file.\n\nsuggestions:\n1. close other programs\n2. add more system memory\n3. reduce the number of reference m/z")
        root.destroy()
        return
    except Exception as e:
        print(f"error loading the original HR file: {e}")
        messagebox.showerror("load error", f"failed to load the original HR file: {str(e)}")
        root.destroy()
        return
    
    root.destroy()
    print("computing evaluation metrics...")
    # center-crop the prediction and the true HR to a common region
    # ensure hr_cube is available (it may have been deleted on save failure / out of memory)
    if locals().get('hr_cube', None) is None:
        backup_path = args.output.replace('.imzML', '_backup.npy')
        if os.path.isfile(backup_path):
            try:
                hr_cube = np.load(backup_path)
                print(f"loaded hr_cube from backup: {backup_path}")
            except Exception as e:
                print(f"could not load hr_cube from backup: {e}")
                print("skipping evaluation.")
                return
        else:
            print("hr_cube unavailable; skipping evaluation.")
            return
    # compute evaluation metrics on the cropped data
    eval_all = evaluate_hr_cube(
        hr_cube,
        original_hr_cube,
        use_top_k=False
    )
    eval_top = evaluate_hr_cube(
        hr_cube,
        original_hr_cube,
        use_top_k=True,
        top_k_num=EVAL_TOP_K_NUM
    )
    # print the evaluation results
    print("\n===== evaluation results =====")
    print_eval_summary("All Valid", eval_all)
    print_eval_summary(f"Top-K ({eval_top['selection_tag']})", eval_top)
    
    # save the detailed CSV
    save_evaluation_csv(eval_all['channel_metrics'], reference_mzs, args.output, suffix='all_valid')
    save_evaluation_csv(eval_top['channel_metrics'], reference_mzs, args.output, suffix='topk')

    eval_output_path = args.output.replace('.imzML', '_evaluation.txt')
    write_dual_eval_report(eval_output_path, resolved_source, args.output, eval_all, eval_top)
    print(f"evaluation results saved to: {eval_output_path}")
    
    # add an option to plot charts
    plot_option = messagebox.askyesno("plot charts", 
                                    "plot per-channel evaluation metric violin plots?\n\nthis generates a PNG showing each channel's PSNR, SSIM, MAE and MSE distributions.")
    
    if plot_option:
        print("generating the channel-metric violin plots...")
        plot_channel_metrics(
            eval_all['channel_metrics'],
            args.output,
            label=eval_all['selection_tag'],
            tag=eval_all['selection_tag']
        )
        plot_channel_metrics(
            eval_top['channel_metrics'],
            args.output,
            label=eval_top['selection_tag'],
            tag=eval_top['selection_tag']
        )
        print("chart generation complete.")

def load_global_norm_json(path="global_norm_params.json"):
    """Read the global normalization JSON computed during training; return None if absent."""
    import json, os
    if not os.path.isfile(path):
        print(f"global normalization JSON not found: {path}; falling back to on-the-fly statistics from the input file")
        return None
    try:
        with open(path, 'r') as f:
            d = json.load(f)
        # fault-tolerant correction to ensure physical non-negativity
        fixed = False
        if 'linear' in d and isinstance(d['linear'], dict):
            if d['linear'].get('min', 0.0) < 0.0:
                d['linear']['min'] = 0.0
                fixed = True
        if 'log' in d and isinstance(d['log'], dict):
            if d['log'].get('min_log', 0.0) < 0.0:
                d['log']['min_log'] = 0.0
                fixed = True
        if fixed:
            print("the global normalization JSON contains a negative minimum; corrected to 0 at inference (consider regenerating this JSON)")
        print(f"[inference loaded global norm] linear=({d['linear']['min']:.3f},{d['linear']['max']:.3f}) "
              f"log=({d['log']['min_log']:.3f},{d['log']['max_log']:.3f})")
        # also print sqrt_unified if present
        if 'sqrt_unified' in d and isinstance(d['sqrt_unified'], dict):
            try:
                print(f"[inference loaded global norm] sqrt_unified.global_sqrt_max={d['sqrt_unified'].get('global_sqrt_max', None)}")
            except Exception:
                pass
        return d
    except Exception as e:
        print(f"failed to read the global normalization JSON: {e}")
        return None

def main():
    try:
        args = parse_args()
        hr_cube = None
        device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')

        print(f"using device: {device}")
        
        # check CUDA availability and device compatibility
        if args.device == 'cuda' and torch.cuda.is_available():
            print(f"CUDA device: {torch.cuda.get_device_name(device)}")
            print(f"CUDA memory: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.1f} GB")
        elif args.device == 'cuda' and not torch.cuda.is_available():
            print("warning: CUDA requested but unavailable; using CPU instead")
            device = torch.device('cpu')

        # load the model only once to avoid duplicate output
        print(f"\nloading the model: {args.model}")
        model, norm_strategy, global_scale_factor, sr_factor, downsample_method, file_log_params, global_norm_from_ckpt = load_model(args.model, device)
        if model is None:
            raise RuntimeError("model loading failed (model=None); check the errors above (usually version/signature incompatibility or a corrupted weights file)")

        # remove the forced BBDM enable (and avoid attribute errors when missing)
        if hasattr(model, 'diffusion'):
            print(f"BBDM flag: {getattr(model.diffusion, 'use_bbdm', False)}")
            
            # inject the loaded normalization strategy into the diffusion object
            # so the PCC logic in diffusion.py correctly detects whether it is the log domain
            model.diffusion.norm_strategy = norm_strategy
            print(f"synced the normalization strategy to the Diffusion module: {norm_strategy}")

        verify_dropout_status(model)

        # sync the log-domain flag at inference
        if hasattr(model, 'diffusion') and norm_strategy == 'log_unified_diffusion_norm':
            try:
                model.diffusion.use_log_domain = True
                print("inference: diffusion.use_log_domain = True")
            except Exception as e:
                print(f"failed to set use_log_domain: {e}")
        # override the command-line argument with the model-returned sr_factor
        downsample_factor = sr_factor

        # print the config once
        PATCH_SIZE_HR = PATCH_SIZE_LR * downsample_factor
        STEP_HR = STEP_LR * downsample_factor

        print(f"\n===== final config =====")
        print(f"  - device: {device}")
        print(f"  - model: GroupNorm + LeakyReLU/SiLU activations")
        print(f"  - LR patch size: {PATCH_SIZE_LR}")
        print(f"  - HR patch size: {PATCH_SIZE_HR}")
        print(f"  - LR stride: {STEP_LR}")
        print(f"  - HR stride: {STEP_HR}")
        print(f"  - upscale factor: {downsample_factor}")
        print(f"  - normalization strategy: {norm_strategy}")
        print(f"  - global scale factor: {global_scale_factor}")
        print(f"  - downsampling method: {downsample_method}")
        print(f"  - diffusion sampling steps: {args.sampling_steps if args.sampling_steps is not None else DIFFUSION_SAMPLING_STEPS}")
        print(f"  - diffusion eta: {args.eta if args.eta is not None else DIFFUSION_ETA}")
        print(f"=====================\n")

        # normalization-parameter loading (merge mode)
        # 1. start from the params in the model weights (if any)
        global_norm = global_norm_from_ckpt if global_norm_from_ckpt is not None else {}
        if global_norm_from_ckpt is not None:
            print("loaded base normalization params from the model weights")

        # 2. try to load an external JSON
        # prefer the model's directory, then the current working directory
        json_norm = None
        if args.model:
            model_dir = os.path.dirname(args.model)
            json_path_model = os.path.join(model_dir, "global_norm_params.json")
            json_norm = load_global_norm_json(json_path_model)
            if json_norm:
                print(f"loaded JSON from the model directory: {json_path_model}")

        if json_norm is None:
            # fall back to the current directory
            json_norm = load_global_norm_json("global_norm_params.json")
            if json_norm:
                print(f"loaded JSON from the current directory: global_norm_params.json")
        
        # 3. merge: the external JSON supplements/overrides the model weights
        #    key: if the JSON is old (only linear/log), it will not clear sqrt_unified in the model weights
        if json_norm:
            print("merged external JSON params")
            for k, v in json_norm.items():
                global_norm[k] = v
        
        # 4. final check
        if not global_norm:
            global_norm = None
            print("no global normalization params found (JSON missing and not saved in the model weights)")
        else:
            keys = list(global_norm.keys())
            print(f"final effective normalization param keys: {keys}")
            if 'sqrt_unified' in global_norm:
                print(f"  - Sqrt Max: {global_norm['sqrt_unified'].get('global_sqrt_max', None)}")

        # reference-m/z loading logic with better memory cleanup
        if not args.ref_mz:
            print("no ref_mz file provided; extracting all m/z from the input imzML")
            parserIMZ = ImzMLParser(args.input)
            
            # get the coordinates of all spectra
            coordinates = parserIMZ.coordinates
            total_spectra = len(coordinates)
            print(f"extracting m/z values from {total_spectra} spectra...")
            
            # first sample some spectra to estimate the number of m/z values
            max_spectra_to_sample = min(total_spectra, 10000)  # sample at most this many spectra
            sample_indices = np.linspace(0, total_spectra-1, max_spectra_to_sample, dtype=int)
            
            print(f"sampling {max_spectra_to_sample} spectra to estimate the number of m/z values...")
            sample_mzs = []
            for i in tqdm(sample_indices, desc="sampling m/z values"):
                mz_array, _ = parserIMZ.getspectrum(i)
                sample_mzs.extend(mz_array)
            
            # estimate the number of unique m/z values
            unique_sample_mzs = np.unique(sample_mzs)
            estimated_total_unique_mzs = len(unique_sample_mzs) * (total_spectra / max_spectra_to_sample)
            estimated_memory_gb = estimated_total_unique_mzs * 4 / (1024**3)  # estimated per-channel memory (GB)
            
                       
            print(f"estimated number of unique m/z values: {estimated_total_unique_mzs:.0f}")
            print(f"estimated memory to process all data: {estimated_memory_gb:.2f} GB")
            
            # determine the bin width
            bin_width = args.bin_width
            
            # in GUI mode, ask the user whether to adjust the binning width and max m/z count
            if len(sys.argv) == 1 and estimated_total_unique_mzs > 5000:
                root = Tk()
                root.withdraw()
                
                # show a warning and ask what to do
                msg = (f"detected about {estimated_total_unique_mzs:.0f} unique m/z values,\n"
                       f"processing all of them may require a lot of memory.\n\n"
                       f"choose how to handle the m/z values:")
                
                options = ["use the default binning (0.01 Da)", 
                          "custom binning width", 
                          "limit the maximum m/z count", 
                          "cancel"]
                
                choice = simpledialog.askinteger(
                    "m/z handling strategy",
                    msg + "\n\n" + "\n".join([f"{i+1}. {opt}" for i, opt in enumerate(options)]),
                    minvalue=1,
                    maxvalue=len(options),
                    initialvalue=1
                )
                
                if choice == 4 or choice is None:
                    print("the user cancelled")
                    root.destroy()
                    return
                
                if choice == 2:  # custom binning width
                   
                    custom_bin_width = simpledialog.askfloat(
                        "set the binning width",
                        "enter the m/z binning width (Da):",
                        minvalue=0.001,
                        maxvalue=1.0,
                        initialvalue=0.01
                    )
                   
                    if custom_bin_width:
                        bin_width = custom_bin_width
                


                
                if choice == 3:  # limit the maximum m/z count
                    max_mzs = simpledialog.askinteger(
                        "limit the m/z count",
                        "enter the maximum number of m/z values to process:",
                        minvalue=100,
                        maxvalue=100000,
                        initialvalue=args.max_mzs
                    )
                    if max_mzs:
                        args.max_mzs = max_mzs
                
                root.destroy()
            
            print(f"using binning width: {bin_width} Da")
            print(f"maximum m/z values to process: {args.max_mzs}")
            
            # clear the sampled data and extract the full m/z set
            del sample_mzs, unique_sample_mzs
            all_mzs = set()  # use a set to reduce memory usage
            
            # bin the m/z values across all spectra
            for i in tqdm(range(total_spectra), desc="extracting and binning m/z values"):
                mz_array, _ = parserIMZ.getspectrum(i)
                # apply binning
                binned_mzs = bin_mzs(mz_array, bin_width)
                all_mzs.update(binned_mzs)  # binned_mzs, not binnedzs
                
                # reduce memory-cleanup frequency from every 500 to every 2000
                if (i+1) % 2000 == 0:
                    gc.collect()
            
            # convert to an array and sort
            all_mzs_array = np.array(list(all_mzs))
            all_mzs_array.sort()
            
            # if the number of m/z values exceeds the limit, downsample
            if len(all_mzs_array) > args.max_mzs:
                print(f"m/z count ({len(all_mzs_array)}) exceeds the limit ({args.max_mzs}); downsampling...")
                indices = np.linspace(0, len(all_mzs_array)-1, args.max_mzs, dtype=int)
                reference_mzs = all_mzs_array[indices]
            else:
                reference_mzs = all_mzs_array
            
            del parserIMZ, all_mzs, all_mzs_array
            gc.collect()
            print(f"extracted {len(reference_mzs)} unique m/z values from the input file")
            
            # save the extracted m/z values for next time
            mz_save_path = args.input.replace(".imzML", "_extracted_mzs.npy")
            np.save(mz_save_path, reference_mzs)
            print(f"saved the extracted m/z values to: {mz_save_path}")
        else:
            reference_mzs = np.load(args.ref_mz)
            print(f"loaded {len(reference_mzs)} unique m/z values from the reference file")

        if USE_R_PROCESSED_DATA:
            print("[R/PSF mode] gridded data detected; skipping DBSCAN clustering to preserve full resolution.")
            # keep as is, no clustering
            pass
        else:
            # only cluster regular peak-picked data (non-PSF)
            from sklearn.cluster import DBSCAN
            mz_tolerance = MZ_TOLERANCE
            ref_mzs_sorted = np.sort(reference_mzs)
            
            print(f"running DBSCAN clustering (eps={mz_tolerance})...")
            clustering = DBSCAN(eps=mz_tolerance, min_samples=1).fit(ref_mzs_sorted.reshape(-1, 1))
            unique_labels = np.unique(clustering.labels_)
            clustered_ref_mzs = []
            for label in unique_labels:
                if label != -1:
                    cluster_points = ref_mzs_sorted[clustering.labels_ == label]
                    clustered_ref_mzs.append(np.mean(cluster_points))
            
            reference_mzs = np.array(clustered_ref_mzs)
            print(f"reference m/z count after unified clustering: {len(reference_mzs)} (tolerance: {mz_tolerance})")

        # load the input LR image
        print(f"\nloading the input file: {args.input}")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            # smartly decide the loading method
            lr_cube = None
            height, width = 0, 0
            
            # 1. if R/PSF mode is enabled or the filename looks like PSF data, try loading .npy first
            if USE_R_PROCESSED_DATA or "psf" in args.input.lower():
                print("PSF/R mode detected; trying to load .npy data...")
                # load_r_processed_data automatically finds the matching _matrix.npy
                lr_cube, height, width = load_r_processed_data(args.input, reference_mzs)
            
            # 2. if nothing loaded above (or the mode is off), fall back to regular imzML loading
            if lr_cube is None:
                if USE_R_PROCESSED_DATA:
                    print("matching .npy file not found; trying to load as a regular imzML...")
                lr_cube, height, width = load_imzml_to_cube(args.input, reference_mzs)

        if lr_cube is None:
            print("failed to load the input image!")
            return

        # when file-level adaptive global_scale is enabled, skip the "x1e6" dimension alignment
        inference_align_factor = 1.0
        if ENABLE_AUTO_INTENSITY_ALIGNMENT and (not ENABLE_FILEWISE_GLOBAL_SCALE):
            cube_max = float(np.max(lr_cube)) if lr_cube.size else 0.0
            if (cube_max > 0.0) and (cube_max < float(AUTO_INTENSITY_ALIGN_THRESHOLD)):
                inference_align_factor = float(AUTO_INTENSITY_ALIGN_FACTOR)
                print(f"[data alignment] low-intensity file detected (Max={cube_max:.6f}); scaling up by {inference_align_factor:g}x to fit global_scale")
                lr_cube = lr_cube * inference_align_factor
        # ==========================================

        print(f"input LR image size: {height}x{width}, expected output HR size: {height*downsample_factor}x{width*downsample_factor}")

        # show coordinate info for diagnostics
        if "psf" in args.input.lower():
             print(f"LR file coordinate info: [PSF mode] using an implicit grid ({height}x{width})")
        else:
            try:
                parser = ImzMLParser(args.input)
                coords = np.array(parser.coordinates)
                unique_x = np.unique(coords[:, 0])
                unique_y = np.unique(coords[:, 1])
                print(f"LR file coordinate info:")
                print(f"  - X coords: range={unique_x[0]}~{unique_x[-1]}, count={len(unique_x)}")
                print(f"  - Y coords: range={unique_y[0]}~{unique_y[-1]}, count={len(unique_y)}")
                if len(unique_x) > 1:
                    x_diffs = np.diff(np.sort(unique_x))
                    common_x_diff = np.bincount(x_diffs).argmax()
                    print(f"  - X spacing: most common={common_x_diff}")
                if len(unique_y) > 1:
                    y_diffs = np.diff(np.sort(unique_y))
                    common_y_diff = np.bincount(y_diffs).argmax()
                    print(f"  - Y spacing: most common={common_y_diff}")
            except Exception as e:
                # diagnostics only; do not print a scary traceback on error
                print(f"LR file coordinate info: could not parse (non-standard XML or a dummy file)")
            
        # add signal-intensity statistics for diagnostics
        non_zero_lr = lr_cube[lr_cube > 0]
        if len(non_zero_lr) > 0:
            print(f"LR data statistics:")
            print(f"  - min (non-zero): {np.min(non_zero_lr):.2f}")
            print(f"  - max: {np.max(lr_cube):.2f}")
            print(f"  - mean (non-zero): {np.mean(non_zero_lr):.2f}")
            print(f"  - 95th percentile: {np.percentile(non_zero_lr, 95):.2f}")
        
        # apply the model for super-resolution
        print("applying the model to generate the super-resolution image...")
        # pass the sampler mode to apply_model_to_image (via a function attribute, to avoid changing the signature)
        apply_model_to_image._sampler_override = getattr(args, 'sampler', 'ddim')
        print(f"  sampler mode: {apply_model_to_image._sampler_override}")
        hr_cube = apply_model_to_image(
            model, lr_cube, PATCH_SIZE_LR, STEP_LR, args.batch_size, device,
            downsample_method=downsample_method,  # [fix] pass the real method to avoid always taking the skip path
            downsample_factor=downsample_factor,
            norm_strategy=norm_strategy,
            global_scale_factor=global_scale_factor,
            global_max_log_override=args.global_max_log,
            sampling_steps=args.sampling_steps,
            eta=args.eta,
            allow_norm_fallback=args.allow_norm_fallback,
            global_norm=global_norm
        )

        # show intensity-rescale info for diagnostics
        if ENABLE_POST_INTENSITY_RESCALE:
            lr_gmax = float(lr_cube.max())
            hr_gmax = float(hr_cube.max())
            print(f"before intensity rescale - LR_max: {lr_gmax:.2f}, HR_max: {hr_gmax:.2f}")
        # ==========================================

        # HR data analysis
        non_zero_hr = hr_cube[hr_cube > 0]
        if len(non_zero_hr) > 0:
            print(f"\nHR data statistics:")
            print(f"  - min (non-zero): {np.min(non_zero_hr):.2f}")
            print(f"  - max: {np.max(hr_cube):.2f}")
            print(f"  - mean (non-zero): {np.mean(non_zero_hr):.2f}")
            print(f"  - 95th percentile: {np.percentile(non_zero_hr, 95):.2f}")
            
            # compute and show the intensity change ratio
            lr_max = np.max(lr_cube)
            hr_max = np.max(hr_cube)
            ratio = hr_max / lr_max if lr_max > 0 else 0

            print(f"LR->HR max intensity ratio: {ratio:.4f}x")

        # basic check to ensure the HR data is valid
        if hr_cube is None or hr_cube.size == 0:
            raise ValueError("the generated high-resolution data is invalid")
        
        if np.all(hr_cube == 0):
            print("warning: the generated high-resolution data is all zeros; there may be a problem")
            
        # check for NaN or infinite values
        if np.any(~np.isfinite(hr_cube)):
            print("warning: the generated high-resolution data contained NaN or infinite values; corrected")
            hr_cube = np.nan_to_num(hr_cube, nan=0.0, posinf=0.0, neginf=0.0)


        # free all unnecessary memory before saving
        del lr_cube  # the LR image is no longer needed
        gc.collect()
        
        # add a validation step before saving
        try:
            print("saving the result to an imzML file...")
            
            # free GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model.cpu()
            del model
            gc.collect()
            
            # check that the HR data has enough non-zero values
            non_zero_ratio = np.count_nonzero(hr_cube) / hr_cube.size
            print(f"non-zero ratio in the HR data: {non_zero_ratio:.6f}")
            
            # HR data statistics
            print(f"HR data stats: min={hr_cube.min()}, max={hr_cube.max()}, mean={hr_cube.mean()}")
            
            # save using the transposed data
            save_imzml(hr_cube, reference_mzs, args.output, args.input)
            print(f"super-resolution complete; result saved to {args.output}")
            
        except MemoryError as me:
            print(f"out of memory while saving: {str(me)}")
            print("trying a more memory-efficient save method...")
            
            # memory-efficient approach: save per-channel as npy files
            backup_path = args.output.replace('.imzML', '_backup.npy')
            np.save(backup_path, hr_cube)
            print(f"backed up the data to {backup_path}")
            
            # clean up memory
            del hr_cube
            gc.collect()

        # check whether PSNR evaluation is needed
        if len(sys.argv) != 1 and args.eval_ref:
            print(f"[CLI eval] loading the evaluation reference file: {args.eval_ref}")
            original_hr_cube, resolved_source = load_reference_cube_for_evaluation(args.eval_ref, reference_mzs)
            if original_hr_cube is not None:
                print(f"[CLI eval] evaluation reference loaded successfully: {resolved_source}")
                hr_cube_local = locals().get('hr_cube', None)
                if hr_cube_local is None:
                    backup_path = args.output.replace('.imzML', '_backup.npy')
                    if os.path.isfile(backup_path):
                        hr_cube_local = np.load(backup_path)
                        print(f"[CLI eval] loaded hr_cube from backup: {backup_path}")

                if hr_cube_local is not None:
                    h_pred, w_pred, _ = hr_cube_local.shape
                    h_true, w_true, _ = original_hr_cube.shape
                    h_target = min(h_pred, h_true)
                    w_target = min(w_pred, w_true)
                    h_start_pred = (h_pred - h_target) // 2
                    w_start_pred = (w_pred - w_target) // 2
                    hr_cube_cropped = hr_cube_local[h_start_pred: h_start_pred + h_target,
                                                    w_start_pred: w_start_pred + w_target, :]
                    h_start_true = (h_true - h_target) // 2
                    w_start_true = (w_true - w_target) // 2
                    original_hr_cropped = original_hr_cube[h_start_true: h_start_true + h_target,
                                                           w_start_true: w_start_true + w_target, :]

                    eval_all = evaluate_hr_cube(
                        hr_cube_cropped,
                        original_hr_cropped,
                        use_top_k=False
                    )
                    eval_top = evaluate_hr_cube(
                        hr_cube_cropped,
                        original_hr_cropped,
                        use_top_k=True,
                        top_k_num=EVAL_TOP_K_NUM
                    )
                    print("\n===== CLI evaluation results =====")
                    print_eval_summary("All Valid", eval_all)
                    print_eval_summary(f"Top-K ({eval_top['selection_tag']})", eval_top)

                    save_evaluation_csv(eval_all['channel_metrics'], reference_mzs, args.output, suffix='all_valid')
                    save_evaluation_csv(eval_top['channel_metrics'], reference_mzs, args.output, suffix='topk')

                    eval_output_path = args.output.replace('.imzML', '_evaluation.txt')
                    write_dual_eval_report(eval_output_path, resolved_source, args.output, eval_all, eval_top)
                    print(f"[CLI eval] results saved to: {eval_output_path}")
                else:
                    print("[CLI eval] hr_cube unavailable; skipping evaluation.")
            else:
                print("[CLI eval] failed to load the evaluation reference; skipping evaluation.")

        if len(sys.argv) == 1:  # GUI mode
            # add an evaluation-option dialog
            root = Tk()
            root.withdraw()
            evaluate_option = messagebox.askyesno("evaluation options", 
                                                "compute evaluation metrics such as PSNR?\n\n"
                                                "if yes, you can provide:\n"
                                                "1) the original high-resolution imzML\n"
                                                "2) an R-export entry (.npy / .RData / _metadata.csv / _mz.txt)")
            if evaluate_option:
                print("please choose the original high-resolution file for comparison (imzML or R-export entry)...")
                original_hr_path = filedialog.askopenfilename(
                    title="choose the evaluation reference file (imzML or R-export entry)", 
                    filetypes=[
                        ("supported evaluation files", "*.imzML *.npy *.RData *_metadata.csv *_mz.txt"),
                        ("imzML files", "*.imzML"),
                        ("NumPy matrices", "*.npy"),
                        ("RData files", "*.RData"),
                        ("CSV metadata", "*_metadata.csv"),
                        ("MZ text", "*_mz.txt"),
                        ("all files", "*.*")
                    ]
                )
                if original_hr_path:
                    print(f"loading the evaluation reference file: {original_hr_path}")
                    original_hr_cube, resolved_source = load_reference_cube_for_evaluation(
                        original_hr_path, reference_mzs
                    )
                    if original_hr_cube is None:
                        print("failed to load the evaluation reference file; skipping evaluation.")
                        return
                    print(f"evaluation reference loaded successfully: {resolved_source}")
                    print("computing evaluation metrics...")
                    # center-crop the prediction and the true HR to a common region
                    # ensure hr_cube is defined before accessing it; otherwise load from backup or skip evaluation
                    hr_cube_local = locals().get('hr_cube', None)
                    if hr_cube_local is None:
                        backup_path = args.output.replace('.imzML', '_backup.npy')
                        if os.path.isfile(backup_path):
                            try:
                                hr_cube_local = np.load(backup_path)
                                print(f"loaded hr_cube from backup: {backup_path}")
                            except Exception as e:
                                print(f"could not load hr_cube from backup: {e}")
                                print("skipping evaluation.")
                                return
                        else:
                            print("hr_cube unavailable; skipping evaluation.")
                            return
                    # ensure later code uses the bound hr_cube variable
                    hr_cube = hr_cube_local

                    h_pred, w_pred, _ = hr_cube.shape
                    h_true, w_true, _ = original_hr_cube.shape
                    h_target = min(h_pred, h_true)
                    w_target = min(w_pred, w_true)
                    h_start_pred = (h_pred - h_target) // 2
                    w_start_pred = (w_pred - w_target) // 2
                    hr_cube_cropped = hr_cube[h_start_pred : h_start_pred + h_target,
                                             w_start_pred : w_start_pred + w_target, :]
                    h_start_true = (h_true - h_target) // 2
                    w_start_true = (w_true - w_target) // 2
                    original_hr_cropped = original_hr_cube[h_start_true : h_start_true + h_target,
                                                           w_start_true : w_start_true + w_target, :]
                    # compute evaluation metrics on the cropped data
                    eval_all = evaluate_hr_cube(
                        hr_cube_cropped,
                        original_hr_cropped,
                        use_top_k=False
                    )
                    eval_top = evaluate_hr_cube(
                        hr_cube_cropped,
                        original_hr_cropped,
                        use_top_k=True,
                        top_k_num=EVAL_TOP_K_NUM
                    )
                    print("\n===== evaluation results =====")
                    print_eval_summary("All Valid", eval_all)
                    print_eval_summary(f"Top-K ({eval_top['selection_tag']})", eval_top)
                    
                    save_evaluation_csv(eval_all['channel_metrics'], reference_mzs, args.output, suffix='all_valid')
                    save_evaluation_csv(eval_top['channel_metrics'], reference_mzs, args.output, suffix='topk')

                    eval_output_path = args.output.replace('.imzML', '_evaluation.txt')
                    write_dual_eval_report(eval_output_path, resolved_source, args.output, eval_all, eval_top)
                    print(f"evaluation results saved to: {eval_output_path}")
                    
                    # add an option to plot charts
                    plot_option = messagebox.askyesno("plot charts", 
                                                    "plot per-channel evaluation metric violin plots?\n\nthis generates a PNG showing each channel's PSNR, SSIM, MAE and MSE distributions.")
                    
                    if plot_option:
                        print("generating the channel-metric violin plots...")
                        plot_channel_metrics(
                            eval_all['channel_metrics'],
                            args.output,
                            label=eval_all['selection_tag'],
                            tag=eval_all['selection_tag']
                        )
                        plot_channel_metrics(
                            eval_top['channel_metrics'],
                            args.output,
                            label=eval_top['selection_tag'],
                            tag=eval_top['selection_tag']
                        )
                        print("chart generation complete.")
    except SystemExit as e:
        # check whether the user exited intentionally (e.g. cancelled a file dialog)
        if e.code != 0:
            print("\nusage example:")
            print("python apply_superres_unet.py --input input.imzML --output output.imzML --model model.pth --ref_mz ref_mzs.npy --batch_size 32 --device cuda")
            print("\nargument descriptions:")
            print("  --input: input low-resolution imzML file path")
            print("  --output: output high-resolution imzML file path")
            print("  --model: trained model path")
            print("  --ref_mz: reference m/z array file path")
            print("  --batch_size: inference batch size (default: 32)")
            print("  --device: device to use, 'cuda' or 'cpu' (default: cuda)")

    except Exception as e:
        error_msg = f"an error occurred: {str(e)}"
        print(error_msg)
        import traceback

        # always write the full stack to disk so GUI mode does not swallow the error in a dialog
        crash_log_path = os.path.join(os.path.dirname(__file__), "apply_superres_unet_crash.log")
        tb_text = traceback.format_exc()
        try:
            with open(crash_log_path, 'w', encoding='utf-8') as fh:
                fh.write(error_msg + "\n\n")
                fh.write(tb_text)
            print(f"error stack saved to: {crash_log_path}")
        except Exception as log_err:
            print(f"failed to write the error log: {log_err}")
        
        # in GUI mode, show an error dialog
        if len(sys.argv) == 1:
            try:
                root = Tk()
                root.withdraw()
                messagebox.showerror("error", error_msg + f"\n\ndetailed stack at:\n{crash_log_path}")
                root.destroy()
            except:
                pass  # ignore if showing the error dialog itself fails

        traceback.print_exc()

if __name__ == "__main__":
    main()