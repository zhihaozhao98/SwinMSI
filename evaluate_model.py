import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
from pyimzml.ImzMLParser import ImzMLParser
# Change import to match models/unet.py
from models.unet import DiffusionSuperResolution
from data_utils import load_imzml_to_cube
import gc
import sys
import csv
import json
import scipy.ndimage as ndimage
from tkinter import filedialog, Tk, messagebox, simpledialog
from config import (
    EVAL_SORT_METRIC, EVAL_USE_TOP_K, EVAL_TOP_K_NUM,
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
)

# 添加环境变量设置，解决OpenMP错误
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# --- 配置参数 ---
DOWNSAMPLE_FACTOR = 2
PATCH_SIZE_LR = 32
PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
OVERLAP_FACTOR = 0.25
STEP_LR = int(PATCH_SIZE_LR * (1 - OVERLAP_FACTOR))
STEP_HR = int(PATCH_SIZE_HR * (1 - OVERLAP_FACTOR))

def parse_args():
    parser = argparse.ArgumentParser(description='评估超分辨率模型性能')
    parser.add_argument('--lr', type=str, required=False, help='低分辨率imzML文件路径')
    parser.add_argument('--hr', type=str, required=False, help='高分辨率原始imzML文件路径 (或基准文件)')
    parser.add_argument('--pred', type=str, required=False, help='模型预测的高分辨率imzML文件路径 (或待评估文件)')
    parser.add_argument('--ref_mz', type=str, required=False, help='参考m/z数组文件路径')
    parser.add_argument('--model', type=str, required=False, help='模型文件路径')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='使用设备')
    parser.add_argument('--output_dir', type=str, required=False, help='输出结果的目录')
    
    # 如果没有提供参数，则启用GUI模式
    if len(sys.argv) == 1:
        print("GUI模式启动...")
        
        # 创建临时参数对象
        args = parser.parse_args([])
        
        # 设置默认设备
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 通过文件对话框选择文件
        root = Tk()
        root.withdraw()
        
        # 选择评估模式
        mode_options = [
            "1. 直接比较两个imzML文件 (基准GT vs 待评估Pred)",
            "2. 使用模型从LR生成预测HR并评估 (需LR、原始HR和模型文件)",
        ]
        
        mode = simpledialog.askinteger(
            "评估模式",
            "请选择评估模式:\n\n" + "\n".join(mode_options),
            minvalue=1, maxvalue=2
        )
        
        if mode is None:
            print("未选择评估模式，程序退出")
            sys.exit(0)
        
        if mode == 1:
            print("您选择了直接比较模式")
            print("请选择【基准】高分辨率imzML文件 (Ground Truth)...")
            args.hr = filedialog.askopenfilename(title="选择基准imzML文件 (GT)", 
                                              filetypes=[("imzML文件", "*.imzML")])
            if not args.hr:
                sys.exit(0)
                
            print("请选择【待评估】imzML文件 (Prediction)...")
            args.pred = filedialog.askopenfilename(title="选择待评估imzML文件", 
                                                filetypes=[("imzML文件", "*.imzML")])
            if not args.pred:
                sys.exit(0)
                
        elif mode == 2:
            print("您选择了从LR生成预测HR并评估模式")
            print("请选择低分辨率imzML文件...")
            args.lr = filedialog.askopenfilename(title="选择低分辨率imzML文件", 
                                              filetypes=[("imzML文件", "*.imzML")])
            if not args.lr:
                sys.exit(0)
                
            print("请选择原始高分辨率imzML文件...")
            args.hr = filedialog.askopenfilename(title="选择原始高分辨率imzML文件", 
                                              filetypes=[("imzML文件", "*.imzML")])
            if not args.hr:
                sys.exit(0)
                
            print("请选择训练好的模型文件...")
            args.model = filedialog.askopenfilename(title="选择训练好的模型文件", 
                                                 filetypes=[("PyTorch模型", "*.pth")])
            if not args.model:
                sys.exit(0)
        
        # 选择参考m/z数组文件
        print("请选择参考m/z数组文件...")
        args.ref_mz = filedialog.askopenfilename(title="选择参考m/z数组文件", 
                                             filetypes=[("NumPy数组", "*.npy")])
        if not args.ref_mz:
            sys.exit(0)
            
        # 选择输出结果的目录
        print("请选择输出结果的目录...")
        args.output_dir = filedialog.askdirectory(title="选择输出结果的目录")
        if not args.output_dir:
            print("未选择输出目录，将使用当前目录")
            args.output_dir = "."
            
        root.destroy()
        return args, mode
    else:
        args = parser.parse_args()
        # 根据提供的参数判断评估模式
        if args.hr and args.pred:
            return args, 1  # 比较原始HR和预测HR
        elif args.lr and args.hr and args.model:
            return args, 2  # 从LR生成预测HR并评估
        else:
            parser.error("请提供正确的参数组合: 要么提供--hr和--pred，要么提供--lr、--hr和--model")

# --- 移植自 apply_superres_unet.py 的辅助函数 ---

def _align_and_filter_state_dict(model, state_dict):
    """辅助函数：健壮的模型权重加载"""
    model_state_dict = model.state_dict()
    filtered_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'): k = k[7:]
        if k in model_state_dict:
            if v.shape == model_state_dict[k].shape:
                filtered_state_dict[k] = v
    return filtered_state_dict

def load_model(model_path, device):
    """加载模型，并自动读取训练配置参数 (移植自 apply_superres_unet.py)"""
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
            
            # BBDM Config
            try: from config import USE_BBDM as USE_BBDM_CFG
            except Exception: USE_BBDM_CFG = False
            use_bbdm = bool(config.get('use_bbdm', USE_BBDM_CFG))
            bbdm_model_mean_type = config.get('bbdm_model_mean_type', 'epsilon')
            bbdm_model_var_type = config.get('bbdm_model_var_type', 'fixed_small')
            
            timesteps = config.get('diffusion_timesteps', config.get('timesteps', 1000))
            beta_schedule = config.get('beta_schedule', 'cosine')

            print(f"加载模型配置: SR={sr_factor}x, Norm={norm_strategy}, BBDM={use_bbdm}")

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
                print("使用兼容模式加载权重")

            return model, norm_strategy, global_scale_factor, sr_factor, downsample_method, file_log_params, global_norm_from_ckpt
            
        except Exception as e:
            print(f"加载模型时出错: {str(e)}")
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
    """整图推理：批量按通道归一化并重建 (移植自 apply_superres_unet.py)"""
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

    # 预计算归一化参数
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
    for batch_start in tqdm(range(0, c, CHANNEL_BATCH_SIZE), desc=f"处理通道批次"):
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
                # Fallback MinMax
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
                        out_int = torch.clamp(out_norm, min=0.0) # Fallback
                    
                    # 强度校准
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
    """
    计算单张离子图像的质量分数，用于排序。
    """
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
    """
    计算 Masked 图像质量评估指标: PSNR, SSIM, MAE, MSE
    """
    original = np.asarray(original, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    
    if original.shape != prediction.shape:
        raise ValueError("original 和 prediction 的形状必须相同")

    orig_max = float(np.max(original)) if np.max(original) > 0 else 1.0
    prediction_clipped = np.maximum(prediction, 0.0)

    if mask is None:
        threshold = orig_max * 0.001 
        mask = original > threshold
    
    mask = np.asarray(mask, dtype=bool)

    if not np.any(mask):
        return {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0}

    orig_valid = original[mask]
    pred_valid = prediction_clipped[mask]
    
    mse = np.mean((orig_valid - pred_valid) ** 2)
    mae = np.mean(np.abs(orig_valid - pred_valid))
    
    if mse > 0:
        psnr = 20 * np.log10(orig_max) - 10 * np.log10(mse)
    else:
        psnr = 100.0

    orig_norm = original / (orig_max + 1e-12)
    pred_norm = prediction_clipped / (orig_max + 1e-12)
    
    a = torch.from_numpy(pred_norm).unsqueeze(0).unsqueeze(0).float()
    b = torch.from_numpy(orig_norm).unsqueeze(0).unsqueeze(0).float()
    
    C1 = (0.01 * 1) ** 2
    C2 = (0.03 * 1) ** 2
    
    a = F.pad(a, (5,5,5,5), mode='reflect')
    b = F.pad(b, (5,5,5,5), mode='reflect')
    mu_x = F.avg_pool2d(a, kernel_size=11, stride=1, padding=0)
    mu_y = F.avg_pool2d(b, kernel_size=11, stride=1, padding=0)
    
    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y
    
    sigma_x_sq = F.avg_pool2d(a * a, kernel_size=11, stride=1, padding=0) - mu_x_sq
    sigma_y_sq = F.avg_pool2d(b * b, kernel_size=11, stride=1, padding=0) - mu_y_sq
    sigma_xy = F.avg_pool2d(a * b, kernel_size=11, stride=1, padding=0) - mu_xy
    
    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
            ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))
    
    ssim_map_np = ssim_map.squeeze().cpu().numpy()
    ssim_value = float(np.mean(ssim_map_np[mask]))

    return {
        'psnr': psnr,
        'ssim': ssim_value,
        'mae': mae,
        'mse': mse
    }

def evaluate_hr_cube(hr_cube, original_hr_cube=None):
    """
    评估HR图像立方体质量。
    hr_cube: 预测值
    original_hr_cube: 真值 (Ground Truth)
    """
    if original_hr_cube is None:
        return {}
    
    h, w, c = hr_cube.shape
    orig_h, orig_w, orig_c = original_hr_cube.shape
    
    if h != orig_h or w != orig_w or c != orig_c:
        print(f"警告：裁剪维度以匹配: ({h}x{w}x{c}) vs ({orig_h}x{orig_w}x{orig_c})")
        min_h, min_w, min_c = min(h, orig_h), min(w, orig_w), min(c, orig_c)
        hr_cube = hr_cube[:min_h, :min_w, :min_c]
        original_hr_cube = original_hr_cube[:min_h, :min_w, :min_c]
    
    h, w, c = hr_cube.shape
    detailed_results = []

    print(f"开始评估 {c} 个通道 (筛选模式: {EVAL_SORT_METRIC if EVAL_USE_TOP_K else 'ALL'})...")

    for i in tqdm(range(c), desc="计算指标"):
        hr_channel = hr_cube[:, :, i]
        orig_channel = original_hr_cube[:, :, i]
        
        ch_max = orig_channel.max()
        q_score = calculate_image_quality_score(orig_channel, method=EVAL_SORT_METRIC)
        
        if ch_max <= 1e-6:
            metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0}
            detailed_results.append({'metrics': metrics, 'quality_score': 0.0, 'channel_idx': i})
            continue
            
        threshold = ch_max * 0.001
        mask = orig_channel > threshold
        
        if mask.sum() < 5:
            metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0}
        else:
            metrics = calculate_metrics(orig_channel, hr_channel, mask)
            
        detailed_results.append({
            'metrics': metrics, 
            'quality_score': q_score, 
            'channel_idx': i
        })

    detailed_results.sort(key=lambda x: x['quality_score'], reverse=True)
    
    total_valid = len([r for r in detailed_results if r['metrics']['psnr'] > 0])
    
    if EVAL_USE_TOP_K:
        top_k = min(EVAL_TOP_K_NUM, total_valid)
        print(f"正在筛选 Top {top_k} (Total Valid: {total_valid}) 个最佳通道进行平均计算...")
        selected_results = detailed_results[:top_k]
        selection_tag = f"Top {top_k}"
    else:
        selected_results = [r for r in detailed_results if r['metrics']['psnr'] > 0]
        selection_tag = "All Valid"

    avg_metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0}
    count = 0
    final_channel_metrics = []
    
    for item in selected_results:
        m = item['metrics']
        if m['psnr'] > 0:
            for k in avg_metrics:
                avg_metrics[k] += m[k]
            m_out = m.copy()
            m_out['channel_idx'] = item['channel_idx']
            m_out['quality_score'] = item['quality_score']
            final_channel_metrics.append(m_out)
            count += 1
            
    if count > 0:
        for k in avg_metrics:
            avg_metrics[k] /= count

    print(f"评估完成。筛选范围: {selection_tag}, 实际计算通道数: {count}")

    return {
        'type': 'full_comparison',
        'average_metrics': avg_metrics,
        'channel_metrics': final_channel_metrics,
        'valid_channels': count,
        'total_channels': c,
        'selection_tag': selection_tag
    }

def save_evaluation_csv(channel_metrics, reference_mzs, output_dir):
    """保存详细评估结果到CSV"""
    csv_path = os.path.join(output_dir, 'evaluation_details.csv')
    print(f"正在保存详细评估结果到 CSV: {csv_path}")
    
    try:
        with open(csv_path, 'w', newline='') as csvfile:
            fieldnames = ['Channel Index', 'm/z', 'PSNR', 'SSIM', 'MAE', 'MSE', 'Quality Score']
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
                    'MAE': f"{item['mae']:.6f}",
                    'MSE': f"{item['mse']:.6f}",
                    'Quality Score': f"{item.get('quality_score', 0):.4f}"
                })
        print(f"CSV 保存成功。")
    except Exception as e:
        print(f"保存 CSV 失败: {e}")

def plot_channel_metrics(channel_metrics, output_dir):
    """绘制指标分布图"""
    psnr_all = [m['psnr'] for m in channel_metrics if m['psnr'] > 0]
    ssim_all = [m['ssim'] for m in channel_metrics if m['ssim'] is not None and m['ssim'] > 0]
    mae_all = [m['mae'] for m in channel_metrics if m['mae'] < float('inf')]
    mse_all = [m['mse'] for m in channel_metrics if m['mse'] < float('inf')]

    fig, axes = plt.subplots(1, 4, figsize=(20, 6))
    fig.suptitle('Channel Metrics Distribution', fontsize=16)

    # PSNR
    ax = axes[0]
    ax.violinplot([psnr_all], showmeans=True, showmedians=True)
    ax.set_title('PSNR (dB)')
    ax.set_ylabel('PSNR')
    ax.set_xticks([1])
    ax.set_xticklabels(['All'])
    ax.grid(True, alpha=0.3)
    if psnr_all:
        ax.text(0.05, 0.95, f'Avg: {np.mean(psnr_all):.2f}dB', transform=ax.transAxes, fontsize=10, va='top')

    # SSIM
    ax = axes[1]
    ax.violinplot([ssim_all], showmeans=True, showmedians=True)
    ax.set_title('SSIM')
    ax.set_ylabel('SSIM')
    ax.set_xticks([1])
    ax.set_xticklabels(['All'])
    ax.grid(True, alpha=0.3)
    if ssim_all:
        ax.text(0.05, 0.95, f'Avg: {np.mean(ssim_all):.4f}', transform=ax.transAxes, fontsize=10, va='top')

    # MAE
    ax = axes[2]
    ax.violinplot([mae_all], showmeans=True, showmedians=True)
    ax.set_title('MAE')
    ax.set_ylabel('MAE')
    ax.set_xticks([1])
    ax.set_xticklabels(['All'])
    ax.grid(True, alpha=0.3)
    if mae_all:
        ax.text(0.05, 0.95, f'Avg: {np.mean(mae_all):.6f}', transform=ax.transAxes, fontsize=10, va='top')

    # MSE
    ax = axes[3]
    ax.violinplot([mse_all], showmeans=True, showmedians=True)
    ax.set_title('MSE')
    ax.set_ylabel('MSE')
    ax.set_xticks([1])
    ax.set_xticklabels(['All'])
    ax.grid(True, alpha=0.3)
    if mse_all:
        ax.text(0.05, 0.95, f'Avg: {np.mean(mse_all):.6f}', transform=ax.transAxes, fontsize=10, va='top')

    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'channel_metrics.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"通道指标分析图已保存到: {plot_path}")

def main():
    try:
        # 解析参数并获取评估模式
        args, mode = parse_args()
        
        # 设置设备
        device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
        print(f"使用设备: {device}")
        
        # 加载参考m/z
        reference_mzs = np.load(args.ref_mz)
        print(f"加载了 {len(reference_mzs)} 个参考m/z值")
        
        if mode == 1:  # 比较两个imzML文件
            print("模式1: 比较两个imzML文件 (Ground Truth vs Prediction/Comparison)")
            
            # 加载原始HR数据 (作为基准)
            print(f"加载基准文件 (GT): {args.hr}")
            hr_cube, hr_h, hr_w = load_imzml_to_cube(args.hr, reference_mzs)
            
            # 加载预测HR数据 (作为待评估对象)
            print(f"加载待评估文件 (Pred): {args.pred}")
            pred_cube, pred_h, pred_w = load_imzml_to_cube(args.pred, reference_mzs)
            
            # === 中心裁剪对齐 (Center Crop) ===
            h_target = min(hr_h, pred_h)
            w_target = min(hr_w, pred_w)
            
            if h_target != hr_h or w_target != hr_w:
                print(f"裁剪基准文件: {hr_h}x{hr_w} -> {h_target}x{w_target}")
                h_start = (hr_h - h_target) // 2
                w_start = (hr_w - w_target) // 2
                hr_cube = hr_cube[h_start : h_start + h_target, w_start : w_start + w_target, :]
                
            if h_target != pred_h or w_target != pred_w:
                print(f"裁剪待评估文件: {pred_h}x{pred_w} -> {h_target}x{w_target}")
                h_start = (pred_h - h_target) // 2
                w_start = (pred_w - w_target) // 2
                pred_cube = pred_cube[h_start : h_start + h_target, w_start : w_start + w_target, :]
            
            # 评估结果
            print("开始评估...")
            # 注意：evaluate_hr_cube(prediction, ground_truth)
            # 这里 pred_cube 是待评估对象，hr_cube 是基准
            results = evaluate_hr_cube(pred_cube, hr_cube)
            
            # 生成报告
            os.makedirs(args.output_dir, exist_ok=True)
            
            print("\n===== 评估结果 =====")
            print(f"筛选策略: {results.get('selection_tag', 'Unknown')}")
            print(f"  平均PSNR: {results['average_metrics']['psnr']:.2f} dB")
            print(f"  平均SSIM: {results['average_metrics']['ssim']:.4f}")
            print(f"  平均MAE: {results['average_metrics']['mae']:.6f}")
            print(f"  平均MSE: {results['average_metrics']['mse']:.6f}")
            
            # 保存 CSV
            save_evaluation_csv(results['channel_metrics'], reference_mzs, args.output_dir)
            
            # 保存 Summary Text
            with open(os.path.join(args.output_dir, "evaluation_summary.txt"), "w") as f:
                f.write("超分辨率/对比评估结果\n")
                f.write("====================\n\n")
                f.write(f"基准文件: {args.hr}\n")
                f.write(f"待评文件: {args.pred}\n")
                f.write(f"筛选策略: {results.get('selection_tag', 'Unknown')}\n\n")
                f.write(f"平均PSNR: {results['average_metrics']['psnr']:.4f} dB\n")
                f.write(f"平均SSIM: {results['average_metrics']['ssim']:.4f}\n")
                f.write(f"平均MAE: {results['average_metrics']['mae']:.6f}\n")
                f.write(f"平均MSE: {results['average_metrics']['mse']:.6f}\n")
            
            # 绘图
            plot_channel_metrics(results['channel_metrics'], args.output_dir)
            
            print(f"评估完成。结果已保存到: {args.output_dir}")
            
        elif mode == 2:  # 从LR生成预测HR并评估
            print("模式2: 从LR生成预测HR并评估")
            
            # 加载模型 (Updated signature)
            model, norm_strategy, global_scale_factor, sr_factor, downsample_method, file_log_params_trained, global_norm_ckpt = load_model(args.model, device)
            if model is None:
                print("模型加载失败，无法继续评估")
                return
            
            # 加载全局归一化参数
            global_norm = global_norm_ckpt if global_norm_ckpt is not None else {}
            json_norm = None
            if args.model:
                json_path = os.path.join(os.path.dirname(args.model), "global_norm_params.json")
                json_norm = load_global_norm_json(json_path)
            if not json_norm: json_norm = load_global_norm_json("global_norm_params.json")
            if json_norm: global_norm.update(json_norm)
                
            # 加载LR数据
            print(f"加载LR数据: {args.lr}")
            lr_cube, lr_h, lr_w = load_imzml_to_cube(args.lr, reference_mzs)
            
            # 加载原始HR数据（作为评估基准）
            print(f"加载原始HR数据: {args.hr}")
            hr_cube, hr_h, hr_w = load_imzml_to_cube(args.hr, reference_mzs)
            
            # 检查尺寸是否匹配期望的下采样倍数
            if hr_h != lr_h * sr_factor or hr_w != lr_w * sr_factor:
                print(f"警告: HR尺寸({hr_h}x{hr_w})不是LR尺寸({lr_h}x{lr_w})的{sr_factor}倍")
            
            # 从LR生成预测HR
            print("使用模型生成超分辨率预测...")
            batch_size = 16  
            pred_cube = apply_model_to_image(
                model, lr_cube, PATCH_SIZE_LR, STEP_LR, batch_size, device,
                downsample_factor=sr_factor,
                norm_strategy=norm_strategy,
                global_scale_factor=global_scale_factor,
                global_norm=global_norm
            )
            
            # === 中心裁剪对齐 (Center Crop) ===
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
            
            # 评估结果
            print("开始评估...")
            results = evaluate_hr_cube(pred_cube, hr_cube)
            
            # 生成评估报告
            os.makedirs(args.output_dir, exist_ok=True)
            save_evaluation_csv(results['channel_metrics'], reference_mzs, args.output_dir)
            plot_channel_metrics(results['channel_metrics'], args.output_dir)
            
            print(f"评估完成。平均PSNR: {results['average_metrics']['psnr']:.2f} dB, SSIM: {results['average_metrics']['ssim']:.4f}")
            
    except Exception as e:
        print(f"评估过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # 导入仅在主函数中使用的模块
    from datetime import datetime
    main()