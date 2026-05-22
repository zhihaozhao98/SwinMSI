# 添加环境变量设置，解决OpenMP错误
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
# === 修改：导入 UNet 和 UNet_4x_Progressive ===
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
    # === 新增：量纲对齐配置 ===
    ENABLE_AUTO_INTENSITY_ALIGNMENT,
    AUTO_INTENSITY_ALIGN_THRESHOLD,
    AUTO_INTENSITY_ALIGN_FACTOR,
    AUTO_INTENSITY_ALIGN_RESTORE_ON_SAVE,
    # === 新增：文件级自适应 global_scale ===
    ENABLE_FILEWISE_GLOBAL_SCALE,
    FILEWISE_GLOBAL_SCALE_HIGH_CLIP,
    FILEWISE_GLOBAL_SCALE_MIN,
    # === 新增：推理严格锁定训练归一化 ===
    ALLOW_LOG_EXPAND,
    INFERENCE_MEMORY_CLEANUP_INTERVAL,
    NORM_HEADROOM_SCALE, # 新增导入
    DOWNSAMPLE_METHOD,  # 新增导入
    CHANNEL_SQRT_HIGH_CLIP,
    # === 新增：推理后处理开关 ===
    INFERENCE_USE_SOFT_MASK_IN_INTENSITY,
    INFERENCE_USE_HARD_MASK_IN_NORM,
    INFERENCE_HARD_MASK_THRESHOLD,
    INFERENCE_NOISE_NORM_THRESHOLD,
    # ✅ 新增：soft mask / clamp 控制
    INFERENCE_SOFT_MASK_POWER,
    INFERENCE_CHANNEL_SQRT_CLAMP_MULT,
    INFERENCE_CHANNEL_SQRT_CLAMP_ENABLE,
    INFERENCE_CHANNEL_SQRT_CLAMP_BASE_USE_RAW_MAX,
    # === 新增：后处理强度校正 ===
    ENABLE_POST_INTENSITY_RESCALE,
    POST_INTENSITY_RESCALE_ALPHA,
    APPLY_GLOBAL_MEAN_INTENSITY_RESCALE,
    DATASET_NOISE_FLOOR,
    # === [新增] Skip 物理一致性回填 ===
    INFERENCE_ENABLE_SKIP_REINJECT,
    INFERENCE_SKIP_REINJECT_ALPHA,
    USE_R_PROCESSED_DATA
)
import matplotlib.pyplot as plt
import torch.nn as nn
import scipy.ndimage as ndimage
import csv  # 新增 import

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

# --- 配置参数 ---
OVERLAP_FACTOR = 0.75  # 修改: 增加重叠率以获得更好的融合效果 (建议 0.5 或 0.75)
# === [修改] 使用 config 中的开关，而不是脚本内硬编码 ===
ENABLE_SKIP_REINJECT = bool(INFERENCE_ENABLE_SKIP_REINJECT)
SKIP_REINJECT_ALPHA = float(INFERENCE_SKIP_REINJECT_ALPHA)
USE_TILED_FUSION_FOR_SMALL_IMAGES = False

# 强制下限，避免过小造成拼接不平滑
if OVERLAP_FACTOR < 0.5:
	print(f"[Warning] OVERLAP_FACTOR={OVERLAP_FACTOR} 太小，自动限定为 0.5 以保证 Hann 加权融合效果")
	OVERLAP_FACTOR = 0.5
STEP_LR = int(PATCH_SIZE_LR * (1 - OVERLAP_FACTOR))  # 步长更大，推理时更快

# 添加m/z值binning函数
def bin_mzs(mz_array, bin_width=0.01):
    """
    对m/z值进行binning处理，减少唯一值数量
    
    Args:
        mz_array: m/z值数组
        bin_width: bin宽度(Da)，默认为0.01 Da
        
    Returns:
        binning后的m/z值数组
    """
    return np.round(mz_array / bin_width) * bin_width

# 新增函数：保存详细评估结果到CSV
def save_evaluation_csv(channel_metrics, reference_mzs, output_path, suffix=None):
    """
    保存详细的通道评估指标到CSV文件，包含m/z值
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
                # 确保 idx 有效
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
        print(f"CSV 保存成功。")
    except Exception as e:
        print(f"保存 CSV 失败: {e}")

def print_eval_summary(title, eval_results):
    m = eval_results['average_metrics']
    print(f"{title}:")
    print(f"  平均PSNR: {m['psnr']:.2f} dB")
    print(f"  平均SSIM: {m['ssim']:.4f}")
    print(f"  平均PCC:  {m.get('pcc', 0):.4f}")
    lpv = m.get('lpips', -1.0)
    if lpv >= 0:
        print(f"  平均LPIPS: {lpv:.4f}")
    else:
        print("  平均LPIPS: N/A")
        if _lpips_error_message:
            print(f"    └─ LPIPS不可用原因: {_lpips_error_message}")
    nqv = m.get('niqe', -1.0)
    if nqv >= 0:
        print(f"  平均NIQE:  {nqv:.4f}")
    else:
        print("  平均NIQE:  N/A")
        if _niqe_error_message:
            print(f"    └─ NIQE不可用原因: {_niqe_error_message}")
    print(f"  平均MAE: {m['mae']:.6f}")
    print(f"  平均MSE: {m['mse']:.6f}")
    print(f"  有效通道数: {eval_results['valid_channels']}/{eval_results['total_channels']}")

def _write_eval_block_to_file(fh, tag, ev):
    """将评估结果块写入文件句柄"""
    ma = ev['average_metrics']
    fh.write(f"[{tag}]\n")
    fh.write(f"平均PSNR: {ma['psnr']:.4f} dB\n")
    fh.write(f"平均SSIM: {ma['ssim']:.4f}\n")
    fh.write(f"平均PCC:  {ma.get('pcc', 0):.4f}\n")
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
    fh.write(f"有效通道数: {ev['valid_channels']}/{ev['total_channels']}\n\n")

def write_dual_eval_report(eval_output_path, source_path, output_path, eval_all, eval_top):
    with open(eval_output_path, 'w') as f:
        f.write("超分辨率重建评估结果\n")
        f.write("====================\n\n")
        f.write(f"原始HR文件: {source_path}\n")
        f.write(f"重建HR文件: {output_path}\n\n")

        _write_eval_block_to_file(f, "All Valid", eval_all)
        _write_eval_block_to_file(f, f"Top-K: {eval_top['selection_tag']}", eval_top)

# --- 其他函数和主程序 ---
def parse_args():
    parser = argparse.ArgumentParser(description='应用训练好的U-Net模型进行超分辨率处理')
    parser.add_argument('--input', type=str, required=False, help='输入低分辨率imzML文件路径')
    parser.add_argument('--output', type=str, required=False, help='输出高分辨率imzML文件路径')
    parser.add_argument('--model', type=str, required=False, help='训练好的模型路径')
    parser.add_argument('--ref_mz', type=str, required=False, help='参考m/z数组文件路径')
    parser.add_argument('--batch_size', type=int, default=64, help='推理批次大小')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='使用设备')
    parser.add_argument('--bin_width', type=float, default=0.01, help='m/z值binning宽度(Da)')
    parser.add_argument('--max_mzs', type=int, default=10000, help='最大处理的m/z值数量')
    parser.add_argument('--scale_factor', type=int, default=DOWNSAMPLE_FACTOR, 
                      help=f'放大倍数 (默认: {DOWNSAMPLE_FACTOR})')
    
    # 手动指定global_max_log参数
    parser.add_argument('--global_max_log', type=float, default=None,
                      help='手动指定训练时的global_max_log值（用于log_unified_diffusion_norm归一化）')
    # === 新增：采样与归一化严格模式开关 ===
    parser.add_argument('--sampling_steps', type=int, default=None,
                        help='覆盖扩散采样步数（默认使用配置 DIFFUSION_SAMPLING_STEPS）')
    parser.add_argument('--eta', type=float, default=None,
                        help='覆盖DDIM的eta（默认使用配置 DIFFUSION_ETA）')
    parser.add_argument('--sampler', type=str, default='ddim', choices=['ddim', 'ddpm', 'direct'],
                        help='采样模式：ddim(默认), ddpm, direct(单步直接预测,诊断用)')
    parser.add_argument('--allow_norm_fallback', action='store_true',
                        help='当模型权重缺少 file_log_params 时，允许回退使用当前LR数据估计的log范围')
    parser.add_argument('--eval_ref', type=str, default=None,
                        help='可选：评估参考文件路径（支持 .imzML/.npy/.RData/_metadata.csv/_mz.txt）')
    # =======================================
    
    # 如果没有提供参数，则启用VSCode运行模式
    if len(sys.argv) == 1:
        print("VSCode运行模式启动...")
        print("将通过文件选择对话框选择所需文件")
        
        # 打印配置信息
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
        STEP_HR = STEP_LR * DOWNSAMPLE_FACTOR
        print(f"配置: PATCH_SIZE_LR={PATCH_SIZE_LR}, PATCH_SIZE_HR={PATCH_SIZE_HR}, STEP_LR={STEP_LR}, STEP_HR={STEP_HR}")
        
        # 创建一个临时的参数对象
        args = parser.parse_args([])
        
        # 设置默认设备和批次大小
        args.device = device
        args.batch_size = 64
        # GUI 默认保持严格：不允许回退
        args.allow_norm_fallback = False
        args.eval_ref = None
        
        # 通过文件对话框选择文件
        root = Tk()
        root.withdraw()  # 隐藏主窗口
        
        print("请选择输入的低分辨率imzML文件...")
        args.input = filedialog.askopenfilename(title="选择输入的低分辨率imzML文件", 
                                               filetypes=[("imzML文件", "*.imzML")])
        if not args.input:
            print("未选择输入文件，程序退出")
            sys.exit(0)
            
        print("请选择输出的高分辨率imzML文件保存位置...")
        args.output = filedialog.asksaveasfilename(title="选择输出的高分辨率imzML文件保存位置", 
                                                  filetypes=[("imzML文件", "*.imzML")],
                                                  defaultextension=".imzML")
        if not args.output:
            print("未选择输出文件，程序退出")
            sys.exit(0)
            
        print("请选择训练好的模型文件...")
        args.model = filedialog.askopenfilename(title="选择训练好的模型文件", 
                                               filetypes=[("PyTorch模型", "*.pth")])
        if not args.model:
            print("未选择模型文件，程序退出")
            sys.exit(0)
            
        print("请选择参考m/z数组文件(.npy)...")
        args.ref_mz = filedialog.askopenfilename(
            title="选择参考m/z数组文件",
            filetypes=[("NumPy数组", "*.npy")]
        )
        if not args.ref_mz:
            print("未选择参考m/z数组文件，程序退出")
            sys.exit(0)
            
        print(f"已选择文件: \n输入: {args.input} \n输出: {args.output} \n模型: {args.model}")
        if args.ref_mz:
            print(f"参考m/z: {args.ref_mz}")
        else:
            print("将自动从输入文件提取所有m/z值")
            
        root.destroy()
        return args
    else:
        # 命令行模式
        args = parser.parse_args()
        required_args = ['input', 'output', 'model', 'ref_mz']
        missing = [arg for arg in required_args if not getattr(args, arg)]
        if missing:
            missing_str = ', '.join(f'--{arg}' for arg in missing)
            parser.error(f"以下参数是必需的: {missing_str}")
        return args

def top_pixel_locations(hr_cube, N=50):
    # hr_cube: (H, W, C)
    pix_sums = hr_cube.sum(axis=2)   # 按像素总强度
    flat_idx = np.argsort(pix_sums.ravel())[-N:]
    coords = [(int(i // hr_cube.shape[1]), int(i % hr_cube.shape[1])) for i in flat_idx]
    return coords

def _align_and_filter_state_dict(model, state_dict):
    """
    辅助函数：健壮的模型权重加载，处理 module 前缀和形状不匹配
    """
    model_state_dict = model.state_dict()
    filtered_state_dict = {}
    
    # === [新增] 预先剔除已知的非训练统计量键 ===
    # 这些键虽然在权重文件里，但不在模型结构中，可以直接忽略
    ignore_keys = ["global_sqrt_max", "global_max_intensity"]
    # ==========================================

    for k, v in state_dict.items():
        # 1. 移除 DDP 可能产生的 module. 前缀
        if k.startswith('module.'):
            k = k[7:]
            
        # === [新增] 遇到忽略列表中的键，直接跳过 ===
        if k in ignore_keys:
            continue
        # ========================================

        # 2. 只有当键存在且形状匹配时才加载
        if k in model_state_dict:
            if v.shape == model_state_dict[k].shape:
                filtered_state_dict[k] = v
            else:
                pass
    
    return filtered_state_dict

def get_gaussian_kernel(kernel_size=5, sigma=1.0, channels=1):
    # kernel_size 建议设为 int(4*sigma + 0.5) * 2 + 1，这里 sigma=1.0 用 5 或 7 都可以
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
    """加载U-Net模型，并自动读取训练配置参数"""
    import warnings
    import torch.nn as nn
    import inspect
    import models.unet as unet_mod

    def _patch_gaussian_diffusion_kwargs_compat():
        """
        兼容：某些环境/版本的 GaussianDiffusion.__init__ 不接受 model_mean_type/model_var_type 等参数。
        这里 monkey-patch models.unet.GaussianDiffusion，让其自动丢弃不支持的 kwargs。
        """
        gd = getattr(unet_mod, "GaussianDiffusion", None)
        if gd is None:
            return
        # 避免重复 patch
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
                print(f"[Compat] GaussianDiffusion 忽略不支持参数: {dropped}")
            return orig_gd(*args, **filtered)

        unet_mod.GaussianDiffusion = GaussianDiffusionCompat

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model_info = torch.load(model_path, map_location=device)
            if isinstance(model_info, dict) and 'state_dict' in model_info:
                state_dict = model_info['state_dict']
                config = dict(model_info.get('config', {}))
                global_norm_from_ckpt = model_info.get('global_norm', None)  # 新增读取
                
                # === 关键修复: 完整的参数读取逻辑 ===
                file_log_params = None
                
                # 策略1: 从config中读取file_log_params
                if 'file_log_params' in config and config['file_log_params']:
                    file_log_params = config['file_log_params']
                    print(f"✓ 从 config 中读取到 file_log_params ({len(file_log_params)} 个文件)")
                
                # 策略2: 从model_info顶层读取
                elif 'file_log_params' in model_info and model_info['file_log_params']:
                    file_log_params = model_info['file_log_params']
                    config['file_log_params'] = file_log_params
                    print(f"✓ 从模型顶层读取到 file_log_params ({len(file_log_params)} 个文件)")
                
                # 策略3: 检查旧版本的global_max_log(已废弃)
                elif 'global_max_log' in config or 'global_max_log' in model_info:
                    global_max = config.get('global_max_log', model_info.get('global_max_log'))
                    if global_max is not None:
                        print(f"⚠️  检测到旧版本模型(单一global_max_log={global_max:.3f})")
                        print("   此模型缺少文件级归一化参数,推理可能出现强度偏差")
                    else:
                        print(f"⚠️  检测到旧版本模型,global_max_log=None(未初始化)")
                    print("   解决方案:")
                    print("   1) 使用最新训练代码重新训练模型")
                    print("   2) 手动指定: --global_max_log <值>")
                    print("   3) 允许自动估计: --allow_norm_fallback")
                    file_log_params = {}
                
                else:
                    file_log_params = {}
                
                # 同步其他BBDM参数
                for key in ['use_bbdm', 'bbdm_model_mean_type', 'bbdm_model_var_type']:
                    if key not in config and key in model_info:
                        config[key] = model_info[key]
                # 同步像素残差开关（兼容旧ckpt把该键存到顶层）
                if 'use_pixel_residual' not in config and 'use_pixel_residual' in model_info:
                    config['use_pixel_residual'] = model_info['use_pixel_residual']
                # ===============================================
            else:
                state_dict = model_info if isinstance(model_info, dict) else model_info
                config = {}
                global_norm_from_ckpt = None
                file_log_params = {}

            # === [新增] 主动清洗 state_dict 中的已知非模型键，避免 strict=True 报错 ===
            # 这些键是训练时保存的统计量，UNet模型结构中并没有对应变量，因此会导致严格加载报错
            if isinstance(state_dict, dict):
                ignore_keys = ["global_sqrt_max", "global_max_intensity"]
                keys_to_remove = [k for k in state_dict.keys() if k in ignore_keys]
                for k in keys_to_remove:
                    state_dict.pop(k) # 直接从字典中移除，这样 strict=True 就能顺利通过了
            # =========================================================================

            # 读取其他配置参数
            norm_strategy = config.get('norm_strategy', NORM_STRATEGY)
            global_scale_factor = config.get('global_scale_factor', GLOBAL_SCALE_FACTOR)
            sr_factor = int(config.get('sr_factor', config.get('upscale_factor', DOWNSAMPLE_FACTOR)))
            
            # === 新增：读取归一化参数 ===
            file_log_params = config.get('file_log_params', {})
            # === 打印调试信息 ===
            if file_log_params:
                sample_keys = list(file_log_params.keys())[:3]
                print("  归一化参数示例:")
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

            # 新增：读取/推断 dropout_rate，并用于构建模型，避免层索引错位
            sd_keys = list(state_dict.keys()) if isinstance(state_dict, dict) else []
            dropout_rate = model_config.get('dropout_rate', config.get('dropout_rate', 0.0))
            
            # === 自动架构嗅探：检测 Dropout 层偏移 ===
            # 解决: 训练用了 Dropout 但 config 没记下来，导致推理时层索引错位 (Missing 2.weight, Unexpected 3.weight)
            # 核心逻辑：DoubleConv 内部 Conv2 的位置
            # Case A (Norm=False): NoDrop -> Conv2@2; Drop -> Conv2@3
            # Case B (Norm=True) : NoDrop -> Conv2@3; Drop -> Conv2@4
            
            # 1. 嗅探 DoubleConv 偏移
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

            # 2. 嗅探 UNet_4x_Progressive upsample 偏移
            # NoDrop -> Conv@3; Drop -> Conv@4
            has_up_3 = any('upsample_block_2x_final.3.weight' in k for k in sd_keys)
            has_up_4 = any('upsample_block_2x_final.4.weight' in k for k in sd_keys)
            if has_up_4 and not has_up_3:
                dropout_detected_heuristic = True

            if dropout_detected_heuristic and dropout_rate == 0.0:
                # 说明：这里检测到的是“权重key的层序号像是插入过Dropout模块”，不等同于推理会随机drop
                # eval() 下 Dropout 本来就不生效；风险在于“构建的网络是否包含同样的占位层”从而能否严格对齐权重key
                print("⚠️  [结构提示] 检测到权重的层索引包含 Dropout 占位导致的后移痕迹，但读取到 dropout_rate=0。")
                print("    这不表示推理会随机丢特征（eval() 下 Dropout 不生效）。")
                print("    含义：训练时可能插入过 Dropout 模块（即使 p=0 也会改变层序号），导致 state_dict key 索引不同。")
                print("    若 strict=True 加载失败：")
                print("      1) 使用同结构的权重/重新导出ckpt；或")
                print("      2) 确保训练保存了 dropout_rate 到 config['model_config']；或")
                print("      3) 继续使用当前脚本的 strict=False 兼容加载（已实现）。")

            print(f"检测到训练配置:")
            print(f"  - 归一化策略: {norm_strategy}")
            print(f"  - 全局缩放因子: {global_scale_factor}")
            print(f"  - 超分辨率因子: {sr_factor}")
            print(f"  - LR Patch大小: {patch_size_lr}")
            print(f"  - HR Patch大小: {patch_size_hr}")
            print(f"  - 下采样方法: {downsample_method}")
            print(f"  - 使用GroupNorm: {uses_groupnorm}")
            print(f"  - 小batch优化: {stable_for_small_batch}")
            print(f"  - 像素残差连接(use_pixel_residual): {use_pixel_residual}")
            if 'epoch' in config: print(f"  - 训练轮次: {config['epoch']}")
            if 'val_loss' in config: print(f"  - 验证损失: {config['val_loss']:.6f}")
            if 'loss_type' in config: print(f"  - 损失类型: {loss_type}")
            if 'batch_size' in config: print(f"  - 训练batch size: {config['batch_size']}")
            print(f"  - Dropout率: {dropout_rate}")

            # === 【修改】不要强制禁用 BBDM；改为跟随 ckpt/config ===
            # 优先使用 checkpoint 的 config，其次回退全局 config.USE_BBDM
            try:
                from config import USE_BBDM as USE_BBDM_CFG
            except Exception:
                USE_BBDM_CFG = False

            use_bbdm = bool(config.get('use_bbdm', USE_BBDM_CFG))
            bbdm_model_mean_type = config.get('bbdm_model_mean_type', 'epsilon')
            bbdm_model_var_type = config.get('bbdm_model_var_type', 'fixed_small')
            # ===========================================================

            # ✅ [修复] 提前定义架构探测变量，防止后续引用未定义
            count_progressive = sum(k.startswith('upsample_block_2x_final') for k in sd_keys)
            count_final_up = sum(k.startswith('final_upconv') for k in sd_keys)
            
            is_diffusion_model = any(
                k.startswith('diffusion.') or k.startswith('conditioned_unet.')
                for k in sd_keys
            )

            # ✅ SwinIR 权重特征键检测：layers.*.residual_group.blocks.*、conv_after_body
            is_swinir_model = any(
                k.startswith('conv_after_body') or 'residual_group.blocks' in k
                for k in sd_keys
            ) and any(k.startswith('conv_first') for k in sd_keys)
            if is_swinir_model:
                _embed_dim_w = state_dict.get('conv_first.weight', None)
                _is_classical = (_embed_dim_w is not None and _embed_dim_w.shape[0] >= 180)
                print(f"ℹ️  检测到 SwinIR 权重 (Classical={_is_classical})")

            # ✅ 临时修复：Skip 模式强制使用 UNet (Input=1, Output=1)
            if downsample_method == 'skip':
                print("ℹ️  Skip 模式检测到，使用新版 UNet (Input=1, Output=1)")
                prefer_progressive = False 
            else:
                # 原逻辑 (对于 average/psf 等其他模式)
                prefer_progressive = count_progressive > count_final_up

            # ✅ 关键：skip + 非扩散是“先插值到HR再修复(inpainting)”，模型不应再 x4 上采样，否则多余的 Upsample 层会导致权重缺失
            sr_factor_model = 1 if (downsample_method == 'skip' and (not is_diffusion_model)) else int(sr_factor)

            if is_diffusion_model and 'diffusion.betas' in state_dict:
                # 直接从参数维度推断时间步数
                inferred_timesteps = state_dict['diffusion.betas'].shape[0]
                timesteps = inferred_timesteps
                print(f"  - 从模型权重推断的时间步数: {timesteps}")
            else:
                # 回退到配置中的值或默认值
                timesteps = config.get('diffusion_timesteps', config.get('timesteps', 1000))
            
            beta_schedule = config.get('beta_schedule', 'cosine')
            
            # [修改] 仅在是扩散模型时打印扩散相关参数，避免误导
            if is_diffusion_model:
                print(f"  - 模式: {'BBDM' if use_bbdm else 'Conditional DDPM'}")
                print(f"  - 扩散时间步数: {timesteps}")
                print(f"  - Beta调度: {beta_schedule}")
            else:
                print(f"  - 模式: Standard Regression (非扩散模型)")

            def build_model(progressive: bool, is_diffusion: bool = False):
                m = None

                # [修改] 与训练/数据一致：skip 不再额外输入 mask，因此条件通道恒为 1
                cond_channels = 1

                if is_diffusion:
                    print("选择模型: DiffusionSuperResolution")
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
                elif is_swinir_model:
                    # ============ SwinIR 推理路径 ============
                    from models.swinir import swinir_lightweight_x4, swinir_classical_x4
                    _swin_img_size = int(config.get('patch_size_lr', 64))
                    if _is_classical:
                        print(f"选择模型: SwinIR-Classical (in_ch={cond_channels}, img_size={_swin_img_size}, use_input_residual={use_pixel_residual})")
                        m = swinir_classical_x4(
                            in_chans=cond_channels,
                            img_size=_swin_img_size,
                            use_input_residual=use_pixel_residual,
                            drop_rate=float(dropout_rate),
                        )
                    else:
                        print(f"选择模型: SwinIR-Lightweight (in_ch={cond_channels}, img_size={_swin_img_size}, use_input_residual={use_pixel_residual})")
                        m = swinir_lightweight_x4(
                            in_chans=cond_channels,
                            img_size=_swin_img_size,
                            use_input_residual=use_pixel_residual,
                            drop_rate=float(dropout_rate),
                        )
                elif progressive:
                    print(f"选择模型: UNet_4x_Progressive (Input channels={cond_channels})")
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
                        dropout_rate=dropout_rate
                    )

                if m is not None:
                    if not any(k.startswith('non_local.') for k in sd_keys) and hasattr(m, 'non_local'):
                        m.non_local = nn.Identity()
                    if not any(k.startswith('global_context.') for k in sd_keys) and hasattr(m, 'global_context'):
                        m.global_context = nn.Identity()
                return m

            # --- 构建模型 ---
            model = build_model(prefer_progressive, is_diffusion_model)
            model.to(device)
            model.eval()

            # --- [修复] 权重加载：扩散模型不做 progressive/unet 切换；非扩散模型才尝试切换 ---
            try:
                model.load_state_dict(state_dict, strict=True)
                print("✓ 模型权重加载成功 (strict=True)")
            except RuntimeError as e:
                print(f"严格加载失败: {e}")

                # ✅ Skip 模式不做架构切换，直接兼容加载
                if downsample_method == 'skip':
                    filtered_sd = _align_and_filter_state_dict(model, state_dict)
                    inc = model.load_state_dict(filtered_sd, strict=False)
                    print("✓ Skip 模式兼容加载成功 (strict=False)")
                    print(f"  缺失键: {len(inc.missing_keys)}, 意外键: {len(inc.unexpected_keys)}")
                elif is_diffusion_model:
                    filtered_sd = _align_and_filter_state_dict(model, state_dict)
                    inc = model.load_state_dict(filtered_sd, strict=False)
                    print("✓ 兼容加载成功 (strict=False)")
                    print(f"  缺失键: {len(inc.missing_keys)}, 意外键: {len(inc.unexpected_keys)}")
                else:
                    switched = False
                    if prefer_progressive and count_final_up > 0:
                        print("检测到final_upconv权重，切换为UNet重试...")
                        model = build_model(False, False)
                        switched = True
                    elif (not prefer_progressive) and count_progressive > 0:
                        print("检测到upsample_block_2x_final权重，切换为UNet_4x_Progressive重试...")
                        model = build_model(True, False)
                        switched = True

                    if switched:
                        model.to(device)
                        model.eval()
                        try:
                            model.load_state_dict(state_dict, strict=True)
                            print("✓ 切换后权重加载成功 (strict=True)")
                        except RuntimeError as e2:
                            print(f"切换后严格加载仍失败: {e2} -> 进行兼容模式加载")
                            filtered_sd = _align_and_filter_state_dict(model, state_dict)
                            inc = model.load_state_dict(filtered_sd, strict=False)
                            print("✓ 兼容加载成功 (strict=False)")
                            print(f"  缺失键: {len(inc.missing_keys)}, 意外键: {len(inc.unexpected_keys)}")
                    else:
                        filtered_sd = _align_and_filter_state_dict(model, state_dict)
                        inc = model.load_state_dict(filtered_sd, strict=False)
                        print("✓ 兼容加载成功 (strict=False)")
                        print(f"  缺失键: {len(inc.missing_keys)}, 意外键: {len(inc.unexpected_keys)}")

            # 仅一次放置设备+eval
            def _finalize_and_report(model_obj, sd_loaded=False):
                model_obj.to(device)
                model_obj.eval()
                total_params = sum(p.numel() for p in model_obj.parameters())
                trainable_params = sum(p.numel() for p in model_obj.parameters() if p.requires_grad)
                print(f"模型参数统计: 总计 {total_params:,}, 可训练 {trainable_params:,}")
                if isinstance(model, DiffusionSuperResolution):
                    print("说明: 条件UNet在扩散去噪路径中保持等尺预测；最终HR尺寸由调用 super_resolution 时传入的 target_hr_size 决定。")                
                return model_obj

            model = _finalize_and_report(model)

            return model, norm_strategy, global_scale_factor, sr_factor, downsample_method, file_log_params, global_norm_from_ckpt

        except Exception as e:
            print(f"加载模型时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, NORM_STRATEGY, GLOBAL_SCALE_FACTOR, DOWNSAMPLE_FACTOR, DOWNSAMPLE_METHOD, {}, None
        
# 新增：验证Dropout在推理阶段是否被禁用（eval模式下应禁用）
def verify_dropout_status(model):

    total, active_train = 0, 0
    names_train = []
    for name, m in model.named_modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.AlphaDropout)):
            total += 1
            if m.training:
                active_train += 1
                names_train.append(name)
    print(f"Dropout模块统计: 共 {total} 个；模型模式: {'train' if model.training else 'eval'}；处于训练态的Dropout: {active_train}")
    if active_train > 0:
        print(f"  训练态Dropout层示例: {names_train[:5]}{' ...' if len(names_train) > 5 else ''}")

# 新增：测试和保存单个m/z通道的LR和HR对比图
def visualize_channel_comparison(lr_cube, hr_cube, original_hr=None, channel_idx=None, output_path=None):
    """
    可视化对比单个通道的LR输入、HR输出和原始HR图像（如果提供）
    
    Args:
        lr_cube: 低分辨率立方体
        hr_cube: 高分辨率立方体
        original_hr: 原始高分辨率立方体（可选）
        channel_idx: 要可视化的通道索引（如未提供，自动选择强度最高的通道）
        output_path: 保存路径（可选）
    """
    # 如果未指定通道，选择总强度最高的通道
    if channel_idx is None:
        # 计算每个通道的总强度
        channel_sums = hr_cube.sum(axis=(0, 1))
        channel_idx = np.argmax(channel_sums)
        
    # 提取对应通道
    lr_channel = lr_cube[:, :, channel_idx]
    hr_channel = hr_cube[:, :, channel_idx]
    
    # 归一化以便可视化
    def norm_for_viz(img):
        min_val = np.min(img)
        max_val = np.max(img)
        if max_val > min_val:
            return (img - min_val) / (max_val - min_val)
        return img - min_val  # 如果是常数图像
    
    lr_viz = norm_for_viz(lr_channel)
    hr_viz = norm_for_viz(hr_channel)
    
    # 设置图形
    if original_hr is not None:
        # 如果有原始HR图像，创建3列比较图
        original_channel = original_hr[:, :, channel_idx]
        original_viz = norm_for_viz(original_channel)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        axes[0].imshow(lr_viz, cmap='hot')
        axes[0].set_title(f'LR输入 (m/z通道 {channel_idx})')
        axes[0].axis('off')
        
        axes[1].imshow(hr_viz, cmap='hot')
        axes[1].set_title(f'HR输出 (重建)')
        axes[1].axis('off')
        
        axes[2].imshow(original_viz, cmap='hot')
        axes[2].set_title(f'原始HR')
        axes[2].axis('off')
        
        # 添加强度信息
        fig.suptitle(f"通道 {channel_idx} 比较 - LR范围: [{lr_channel.min():.2f}, {lr_channel.max():.2f}], " + 
                     f"HR输出: [{hr_channel.min():.2f}, {hr_channel.max():.2f}], " +
                     f"原始HR: [{original_channel.min():.2f}, {original_channel.max():.2f}]", y=0.95)
    else:
        # 如果没有原始HR，只创建LR和HR的比较图
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(lr_viz, cmap='hot')
        axes[0].set_title(f'LR输入 (m/z通道 {channel_idx})')
        axes[0].axis('off')
        
        axes[1].imshow(hr_viz, cmap='hot')
        axes[1].set_title(f'HR输出 (重建)')
        axes[1].axis('off')
        
        # 添加强度信息
        fig.suptitle(f"通道 {channel_idx} 比较 - LR范围: [{lr_channel.min():.2f}, {lr_channel.max():.2f}], " + 
                     f"HR输出: [{hr_channel.min():.2f}, {hr_channel.max():.2f}]", y=0.95)
    
    plt.tight_layout()
    
    # 保存或显示
    if output_path:
        # 确保文件名合法
        channel_str = f"channel_{channel_idx}"
        viz_path = output_path.replace('.imzML', f'_{channel_str}_viz.png')
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"可视化比较图已保存到: {viz_path}")
        return viz_path
    else:
        plt.show()
        return None

def compute_global_log_range(cube, mask_thr=None, high_clip=99.5, expand_ratio=0.03, eps=1e-8):
    """
    预计算 log(1+x) 空间的全局范围 (min_log, max_log)。

    关键约束：
    - log1p 空间下，min_log 不应为负（否则 train/infer clamp 与反归一化容易不一致）
    - max_log 使用 percentile 防止极端 outlier 拉爆上界
    """
    try:
        if mask_thr is None:
            mask_thr = float(MSI_ZERO_MASK_THRESHOLD)

        # 展平并过滤背景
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

        # 扩展范围（可选）
        if float(expand_ratio) > 0:
            log_range = max_log - min_log
            expansion = log_range * float(expand_ratio)
            min_log = min_log - expansion
            max_log = max_log + expansion

        # 关键修复：min_log 不应为负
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
    # 使用指定的分位数防止极端峰拉伸（默认 99.5%） 
    # (Priority 2: Code ensures percentiles are used if configured)
    vmax = float(np.percentile(vals, high_clip))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax

# 新增：基于 Hann Window 的加权 Patch 推理 (Priority 1)
def tiled_inference_weighted(model, input_tensor, sr_factor, patch_size_lr, overlap_factor, device,
                             final_shape_hr=None, is_diffusion=False, sampling_kwargs=None):
    """
    使用重叠分块 + Hann Window 加权融合进行推理
    """
    B, C, H, W = input_tensor.shape
    patch_size_hr = patch_size_lr * sr_factor
    
    # 动态计算步长
    stride_lr = int(patch_size_lr * (1 - overlap_factor))
    stride_hr = int(patch_size_hr * (1 - overlap_factor))
    
    if final_shape_hr is None:
        H_hr, W_hr = H * sr_factor, W * sr_factor
    else:
        H_hr, W_hr = final_shape_hr

    # 准备输出缓冲区和权重累积缓冲区
    output_accum = torch.zeros((B, 1, H_hr + patch_size_hr, W_hr + patch_size_hr), device=device)
    weight_accum = torch.zeros((B, 1, H_hr + patch_size_hr, W_hr + patch_size_hr), device=device)
    
    # [修改] 使用 outer（unsqueeze 相乘）生成 2D Hann，避免 torch.ger 兼容性问题
    hann_1d = torch.hann_window(patch_size_hr, periodic=False, device=device)
    hann_2d = hann_1d.unsqueeze(1) * hann_1d.unsqueeze(0)
    hann_2d = hann_2d.view(1, 1, patch_size_hr, patch_size_hr)
    
    # 简单的反射填充 LR 以处理边界
    pad_h = patch_size_lr
    pad_w = patch_size_lr
    
    # [注意] 这里 pad 足够大 (64)，所以我们即使从负坐标开始读也是安全的
    if pad_h >= H or pad_w >= W:
        input_padded = F.pad(input_tensor, (pad_w, pad_w, pad_h, pad_h), mode='replicate')
    else:
        input_padded = F.pad(input_tensor, (pad_w, pad_w, pad_h, pad_h), mode='reflect')
    
    # [关键修改] 从 -stride 开始循环，确保图像边缘被 Patch 的中心（高权重区）覆盖，而不是被边缘（低权重区）覆盖
    # 这能消除四周一圈的黑边/伪影，并让 Patch 融合更平滑
    start_offset_y = -stride_lr
    start_offset_x = -stride_lr
    
    for y in range(start_offset_y, H, stride_lr):
        for x in range(start_offset_x, W, stride_lr):
            # 获取 LR patch (从 padded 取)
            y_start_lr = y
            x_start_lr = x
            
            # 读取位置加上 pad 偏移。
            # 即使 y 是负数 (例如 -32)，y + pad (64) = 32，也是有效的 positive index
            lr_patch = input_padded[:, :, 
                y_start_lr + pad_h : y_start_lr + pad_h + patch_size_lr, 
                x_start_lr + pad_w : x_start_lr + pad_w + patch_size_lr
            ]
            
            # 推理
            if is_diffusion:
                # 扩散模型推理
                hr_patch = model.super_resolution(
                    lr_image=lr_patch,
                    target_hr_size=(patch_size_hr, patch_size_hr),
                    output_norm=False, # 保持在 normalized 空间融合
                    **sampling_kwargs
                )
            else:
                # UNet 推理
                if hasattr(model, 'forward') and 'target_hr_size' in model.forward.__code__.co_varnames:
                    hr_patch = model(lr_patch, target_hr_size=(patch_size_hr, patch_size_hr))
                else:
                    hr_patch = model(lr_patch)

            # 累积结果 (HR 空间)
            # 输出位置对应: y * sr_factor, x * sr_factor
            # 注意：因为 y 可以是负数，我们需要处理写入 buffer 的坐标
            y_start_hr = y * sr_factor
            x_start_hr = x * sr_factor
            
            # 1. 定义 Patch 在 HR 空间的绝对 ROI
            p_y_start = y_start_hr
            p_y_end = p_y_start + patch_size_hr
            p_x_start = x_start_hr
            p_x_end = p_x_start + patch_size_hr
            
            # 2. 定义 patch 内/buffer 内的切片索引（初始为全 patch）
            patch_slice_y_start = 0
            patch_slice_y_end = patch_size_hr
            patch_slice_x_start = 0
            patch_slice_x_end = patch_size_hr
            
            buf_slice_y_start = p_y_start
            buf_slice_y_end = p_y_end
            buf_slice_x_start = p_x_start
            buf_slice_x_end = p_x_end
            
            # 处理左/上边界越界 (负坐标)
            if buf_slice_y_start < 0:
                patch_slice_y_start = -buf_slice_y_start
                buf_slice_y_start = 0
            if buf_slice_x_start < 0:
                patch_slice_x_start = -buf_slice_x_start
                buf_slice_x_start = 0
                
            # 处理右/下边界越界 (超出 buffer)
            if buf_slice_y_end > output_accum.shape[2]:
                diff = buf_slice_y_end - output_accum.shape[2]
                buf_slice_y_end = output_accum.shape[2]
                patch_slice_y_end -= diff
            if buf_slice_x_end > output_accum.shape[3]:
                diff = buf_slice_x_end - output_accum.shape[3]
                buf_slice_x_end = output_accum.shape[3]
                patch_slice_x_end -= diff

            # 如果 patch 完全不可见，跳过
            if (patch_slice_y_end <= patch_slice_y_start) or (patch_slice_x_end <= patch_slice_x_start):
                continue
            
            # 裁剪 patch 和 window
            valid_patch = hr_patch[:, :, patch_slice_y_start:patch_slice_y_end, patch_slice_x_start:patch_slice_x_end]
            valid_window = hann_2d[:, :, patch_slice_y_start:patch_slice_y_end, patch_slice_x_start:patch_slice_x_end]
            
            # 累积（包含权重）
            output_accum[:, :, buf_slice_y_start:buf_slice_y_end, buf_slice_x_start:buf_slice_x_end] += valid_patch * valid_window
            weight_accum[:, :, buf_slice_y_start:buf_slice_y_end, buf_slice_x_start:buf_slice_x_end] += valid_window

    # 归一化
    # 避免除以非常小的权重导致数值放大：使用安全分母并把 NaN/Inf 清为0
    weight_safe = weight_accum.clone()
    weight_safe[weight_safe < 1e-6] = 1.0
    output_hr = output_accum / weight_safe
    output_hr = torch.nan_to_num(output_hr, nan=0.0, posinf=0.0, neginf=0.0)
    
    # 裁剪回有效区域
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
    整图推理：批量按通道归一化并重建。
    (Priority 1: Modified to use Tiled Weighted Fusion)
    """
    # 缺省参数
    if downsample_factor is None: downsample_factor = DOWNSAMPLE_FACTOR
    if norm_strategy is None: norm_strategy = NORM_STRATEGY
    if global_scale_factor is None: global_scale_factor = GLOBAL_SCALE_FACTOR
    if downsample_method is None: downsample_method = DOWNSAMPLE_METHOD  # [fix] 回退到 config 中的方法

    # 动态更新模型的 SR 因子
    if hasattr(model, "update_sr_factor"):
        current_factor = getattr(model, 'sr_factor', None)
        if current_factor != downsample_factor:
            print(f"更新推理模型SR因子: {current_factor} -> {downsample_factor}")
            model.update_sr_factor(downsample_factor)
            model.to(device).eval()
    # 检测是否为扩散模型
    is_diffusion_model = isinstance(model, DiffusionSuperResolution)
    
    # 注意：此函数实现的是整图推理模式（按通道处理），传入的 patch_size 和 step 参数实际上未被使用。
    # 无论 patch_size 设置为多少，都会处理完整的通道图像（经过 padding）。
    
    if is_diffusion_model:
        sampling_steps_use = sampling_steps if sampling_steps is not None else DIFFUSION_SAMPLING_STEPS
        eta_use = eta if eta is not None else DIFFUSION_ETA
        print(f"检测到扩散模型，将使用扩散采样进行超分辨率重建")
        print(f"使用 {sampling_steps_use} 步扩散采样")
        if hasattr(model.diffusion, 'sampling_steps'):
            model.diffusion.sampling_steps = sampling_steps_use
    else:
        sampling_steps_use, eta_use = None, None
        print(f"检测到标准回归模型(UNet/SwinIR)，使用直接前向推理") 
    
    # 收集采样参数
    # 从 config 中获取 sampler 类型，支持 'direct' 模式（单步直接预测，诊断用）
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

    # === 1. 预计算归一化参数 (Pre-compute Normalization Params) ===
    norm_ctx = {'strategy': norm_strategy, 'eps': 1e-8}
    
    if norm_strategy == 'channel_sqrt':
        # 【修正】严格遵循训练逻辑：完全使用逐通道（Per-Channel）统计量
        # 不加载任何全局/全文件的 max，因为 channel_sqrt 的定义就是独立的
        norm_ctx['sqrt_max'] = 1.0 # 占位符，实际在循环内部动态计算
        print(f"[推理归一化] 模式锁死: channel_sqrt (逐通道独立归一化)")
        print(f"  └─ 将忽略全局统计量，严格匹配训练时的 for c in channels 逻辑")
        print(f"  └─ 使用底噪门限 (Noise Floor): {DATASET_NOISE_FLOOR}")
        print(f"  └─ 使用高位分位数: p{float(CHANNEL_SQRT_HIGH_CLIP):.1f}")

    elif norm_strategy == 'image_shared_minmax':
        lr_min_file = float(lr_cube.min())
        lr_max_file = float(lr_cube.max())
        if lr_max_file <= lr_min_file:
            lr_max_file = lr_min_file + 1.0
        norm_ctx['min'] = lr_min_file
        norm_ctx['max'] = lr_max_file
        print(f"[推理归一化] 'image_shared_minmax': min={lr_min_file:.2f}, max={lr_max_file:.2f}")

    elif norm_strategy == 'unified_diffusion_norm':
        g_min = 0.0
        g_max_train = None
        if global_norm and 'linear' in global_norm:
            g_min = global_norm['linear'].get('min', 0.0)
            g_max_train = global_norm['linear'].get('max')
        
        if g_max_train is None:
            print("警告: 未找到全局训练最大值，使用当前文件 99.5% 分位数作为基准。")
            g_max_train = float(np.percentile(lr_cube[lr_cube > 0], 99.5)) if np.any(lr_cube > 0) else 1.0
        
        file_max = float(np.max(lr_cube)) if np.any(lr_cube > 0) else g_max_train
        
        if file_max > g_max_train:
            print(f"[归一化调整] 文件最大值 {file_max:.1f} > 训练上界 {g_max_train:.1f}。临时扩大归一化上限。")
            c_max_used = file_max
        else:
            print(f"[归一化] 文件最大值 {file_max:.1f} <= 训练上界 {g_max_train:.1f}。使用训练上界。")
            c_max_used = g_max_train
            
        if c_max_used <= g_min: c_max_used = g_min + 1.0
        norm_ctx['min'] = g_min
        norm_ctx['max'] = c_max_used
        print(f"[最终线性范围] min={g_min:.2f} max={c_max_used:.2f}")

    # === 修改：移除 joint_scale，它不再使用全局 min/max ===
    elif norm_strategy == 'diffusion_norm':
        g_min, g_max = compute_global_minmax(lr_cube, mask_thr=MSI_ZERO_MASK_THRESHOLD, high_clip=99.5)
        norm_ctx['min'] = g_min
        norm_ctx['max'] = g_max
        print(f"[推理归一化] 文件级 min/max: min={g_min:.2f}, max={g_max:.2f}")

    elif norm_strategy == 'log_unified_diffusion_norm':
        file_min_val = float(lr_cube.min())
        file_max_val = float(lr_cube.max())

        # 训练统计（默认必须来自 ckpt/json；否则按 allow_norm_fallback 决定是否回退）
        train_min_log = 0.0
        train_log_max = None
        train_eps = 1e-8

        if global_max_log_override is not None:
            train_log_max = float(global_max_log_override)
            train_min_log = 0.0
            train_eps = 1e-8
            print(f"✓ 使用命令行覆盖 global_max_log: {train_log_max:.3f}")

        elif global_norm and 'log' in global_norm:
            train_min_log = float(global_norm['log'].get('min_log', 0.0))
            train_log_max = float(global_norm['log']['max_log'])
            train_eps = float(global_norm['log'].get('eps', 1e-8))
            print(f"✓ 成功从 global_norm['log'] 读取参数: min_log={train_min_log:.3f}, max_log={train_log_max:.3f}")

        elif global_norm and 'log_unified' in global_norm:
            # 兼容旧字段：只有 max，没有 min 时默认 min=0
            train_log_max = float(global_norm['log_unified']['global_log_max'])
            train_min_log = float(global_norm['log_unified'].get('min_log', 0.0))
            train_eps = float(global_norm['log_unified'].get('eps', 1e-8))
            print(f"✓ 成功从 global_norm['log_unified'] 读取参数: min_log={train_min_log:.3f}, max_log={train_log_max:.3f}")

        else:
            if not allow_norm_fallback:
                raise RuntimeError(
                    "log_unified_diffusion_norm 需要训练阶段 global_norm['log'](min_log/max_log/eps)；"
                    "当前未找到且 allow_norm_fallback=False。"
                )
            # fallback（不建议长期用）：用当前文件估计
            vals = lr_cube[lr_cube > MSI_ZERO_MASK_THRESHOLD]
            if vals.size > 0:
                logs_np = np.log(vals + 1.0 + 1e-8)
                train_min_log = float(max(0.0, logs_np.min()))
                train_log_max = float(np.percentile(logs_np, LOG_HIGH_CLIP))
            else:
                train_min_log, train_log_max = 0.0, 1.0
            train_eps = 1e-8
            print(f"⚠️ 回退: 使用文件级 Log 范围 (p{LOG_HIGH_CLIP}) min_log={train_min_log:.3f}, max_log={train_log_max:.3f}")

        # 优先级1：默认严格锁定训练 log_max（不扩展）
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
        print(f"[Log Norm] 生效范围: log_min={final_min_log:.3f}, log_max={final_max_log:.3f}, eps={train_eps:g}")

    elif norm_strategy == 'sqrt_unified_diffusion_norm':
        train_sqrt_max = 1.0
        if global_norm and 'sqrt_unified' in global_norm:
            train_sqrt_max = global_norm['sqrt_unified']['global_sqrt_max']
            print(f"[Sqrt Norm] 从训练统计加载 Global Sqrt Max: {train_sqrt_max:.4f}")
        else:
            print(f"⚠️ 警告: 未找到训练统计 sqrt_unified，回退使用当前文件估计（不建议长期使用）")
            vals = lr_cube[lr_cube > 0]
            file_max = float(np.percentile(vals, 99.9)) if vals.size > 0 else 1.0
            train_sqrt_max = float(np.sqrt(max(file_max, 1.0)))
            print(f"[Sqrt Norm] 回退 file_sqrt_max: {train_sqrt_max:.4f}")
        norm_ctx['sqrt_max'] = train_sqrt_max

    elif norm_strategy == 'sqrt_image_norm':
        # 【修正】sqrt_image_norm 是“文件级”策略：不要偷用 sqrt_unified 的全局统计
        vals = lr_cube[lr_cube > 0]
        file_max = float(np.percentile(vals, 99.9)) if vals.size > 0 else 1.0
        file_max = max(file_max, 1.0)
        norm_ctx['sqrt_max'] = float(np.sqrt(file_max))
        print(f"[Sqrt Norm] sqrt_image_norm 使用文件级 sqrt_max(p99.9): {norm_ctx['sqrt_max']:.4f}")

    elif norm_strategy == 'global_scale':
        # 推理侧关键修复：
        # 1) 若存在训练保存的 sqrt_unified.global_sqrt_max -> 必须优先使用（保证 train/infer 一致）
        # 2) 仅当训练统计缺失时，才允许 file-wise 作为 fallback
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
        # 【修复】如果配置启用了文件级自适应，强制使用 file_sqrt，忽略 trained_sqrt
        if ENABLE_FILEWISE_GLOBAL_SCALE:
            norm_ctx['sqrt_max'] = file_sqrt
            print(f"[Global Scale] 启用文件级自适应 (ENABLE_FILEWISE_GLOBAL_SCALE=True)，强制使用 file-wise sqrt={file_sqrt:.6f}")
        elif trained_sqrt is None or not np.isfinite(trained_sqrt) or trained_sqrt <= 0:
            norm_ctx['sqrt_max'] = file_sqrt
            print(f"[Global Scale] 无训练保存 sqrt，使用 file-wise sqrt={file_sqrt:.6f}")
        else:
            # 如果训练保存的 sqrt 明显大于当前文件（表示 dataset max >> file max），优先用 file-wise
            if trained_sqrt > (file_sqrt * 3.0):
                norm_ctx['sqrt_max'] = file_sqrt
                print(f"[Global Scale] 训练 sqrt ({trained_sqrt:.3f}) >> file sqrt ({file_sqrt:.3f})，使用 file-wise sqrt")
            else:
                norm_ctx['sqrt_max'] = trained_sqrt
                print(f"[Global Scale] 使用训练保存的 sqrt_unified.global_sqrt_max: {trained_sqrt:.6f}")

    # === 新增：joint_scale 提示 ===
    elif norm_strategy == 'joint_scale':
        print(f"[推理归一化] joint_scale: 将使用逐通道 MinMax 归一化到 [0, 1] (匹配训练逻辑)")

    CHANNEL_BATCH_SIZE = INFERENCE_CHANNEL_BATCH_SIZE
    _auto_psf_gate_env = str(os.environ.get('MSI_ENABLE_PSF_AUTO_GATE', '0')).strip().lower()
    auto_psf_gate_opt_in = _auto_psf_gate_env in ('1', 'true', 'yes', 'on')
    if str(downsample_method).strip().lower() == 'psf':
        print(f"[PSF Auto Gate] enabled={auto_psf_gate_opt_in} (set MSI_ENABLE_PSF_AUTO_GATE=1 to enable)")
    auto_psf_gate_debug_count = 0

    for batch_start in tqdm(range(0, c, INFERENCE_CHANNEL_BATCH_SIZE), desc=f"处理通道批次(Weighted Fusion)", position=0):
        batch_end = min(batch_start + INFERENCE_CHANNEL_BATCH_SIZE, c)
        batch_channels = range(batch_start, batch_end)
        batch_inputs, batch_denorm_params, batch_has_data = [], [], []
        batch_lr_masks = []
        batch_raw_sums = []
        batch_raw_maxs = []
        batch_robust_maxs = []  # 新增：与归一化一致的鲁棒上界（用于 safety clamp）
        for channel_idx in batch_channels:
            channel_image = lr_cube[:, :, channel_idx]
            batch_raw_sums.append(float(channel_image.sum()))
            batch_raw_maxs.append(float(channel_image.max()))
            lr_mask = channel_image > MSI_ZERO_MASK_THRESHOLD
            batch_lr_masks.append(torch.from_numpy(lr_mask).float())
            active_ratio = float(lr_mask.mean())
           
            # 这里保持原有的空通道过滤，这是合理的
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

            # === 新增：joint_scale 专用处理 (Per-Channel, [0, 1]) ===
            elif norm_strategy == 'joint_scale':
                # 训练时使用 min(lr, hr) 和 max(lr, hr) 归一化到 [0, 1]
                # 推理时只有 LR，使用 LR 的 min/max 近似
                c_min = float(input_tensor.min())
                c_max = float(input_tensor.max())
                if c_max > c_min:
                    # 注意：这里不乘2减1，保持 [0, 1]
                    input_tensor = (input_tensor - c_min) / (c_max - c_min + 1e-8)
                else:
                    input_tensor.zero_()
                input_tensor = input_tensor.float()
                denorm_params = ('joint_scale_01', c_min, c_max)

            elif norm_strategy == 'channel_sqrt':
                # 计算当前通道的鲁棒最大值（与训练口径统一：pctl）
                vals = channel_image[channel_image > MSI_ZERO_MASK_THRESHOLD]
                if vals.size > 0:
                    clip_val = min(float(CHANNEL_SQRT_HIGH_CLIP), 99.99)
                    local_max = float(np.percentile(vals, clip_val))
                else:
                    local_max = 1.0

                # 【关键修正】引入 DATASET_NOISE_FLOOR，与训练 dataset.py 保持完全一致
                # 训练逻辑: max_val_lr = max(local_max, noise_floor)
                noise_floor = float(DATASET_NOISE_FLOOR) if DATASET_NOISE_FLOOR is not None else 100.0
                
                # L1351 附近，临时改为：
                INFERENCE_NORM_K = 1.0   # 扫描 1.0/1.3/1.6/2.0/2.5/3.0
                final_linear_max = max(local_max, noise_floor) * INFERENCE_NORM_K
                
                batch_robust_maxs.append(float(final_linear_max))

                sqrt_max = float(np.sqrt(final_linear_max))

                sqrts = torch.sqrt(input_tensor)
                v = (sqrts / (sqrt_max + 1e-8)) * NORM_HEADROOM_SCALE
                input_tensor = torch.clamp(v * 2 - 1, -1, 1).float()

                # [修改] denorm_params 里同时带回“鲁棒线性上界”，供 safety clamp 使用（与归一化一致）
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
                # 兼容：log_image_norm 默认 min=0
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
                # 修复：denorm_params 必须带 log_min，否则反归一化会默认 log_min=0 造成强度偏差
                denorm_params = ('log_unified', log_min, log_max, norm_ctx['eps'])

            # === 修改：移除 joint_scale ===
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
        
        # 批量推理
        if any(inp is not None for inp in batch_inputs):
            with torch.no_grad():
                valid_inputs = [inp for inp in batch_inputs if inp is not None]
                lr_batch = torch.cat(valid_inputs, dim=0).to(device).float().contiguous()

                # === [修复] Skip 模式推理输入对齐训练：只喂 1 通道 bicubic_up（不再拼 mask） ===
                if downsample_method == 'skip':
                    s = downsample_factor

                    # 训练端：skip/inpainting = HR 尺寸输入（bicubic_up），模型本身不再做 x4 上采样
                    lr_batch_upsampled = F.interpolate(
                        lr_batch,
                        scale_factor=s,
                        mode='bicubic',
                        align_corners=False
                    )

                    input_to_infer = lr_batch_upsampled          # [B,1,H*s,W*s]
                    eff_sr_factor = 1                           # 输入已是 HR 尺寸
                    eff_patch_size = PATCH_SIZE_LR * s          # tiling 的“输入 patch”也应是 HR 尺寸
                else:
                    # 普通模式
                    input_to_infer = lr_batch
                    eff_sr_factor = downsample_factor
                    eff_patch_size = PATCH_SIZE_LR

                # === Priority 1: Use Tiled Weighted Fusion instead of direct whole-image inference ===
                if USE_TILED_FUSION_FOR_SMALL_IMAGES:
                    hr_norm = tiled_inference_weighted(
                        model,
                        input_to_infer, # 使用处理后的输入
                        sr_factor=eff_sr_factor, # Skip模式下为1，普通模式下为4
                        patch_size_lr=eff_patch_size, # Skip模式下为HR Patch Size
                        overlap_factor=OVERLAP_FACTOR,
                        device=device,
                        final_shape_hr=(hr_h, hr_w),
                        is_diffusion=is_diffusion_model,
                        sampling_kwargs=sampling_kwargs
                    ).float().cpu()
                else:
                    # 小图直接整图推理
                    if is_diffusion_model:
                        # ✅ 修复：直接整图推理，不再走 overlap=0 的 Hann 分块（会引入直线边界伪影）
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
                            hr_norm = model(input_to_infer, target_hr_size=(hr_h, hr_w)).float().cpu() # UNet 处理 Up-Masked 输入
                        else:
                            hr_norm = model(input_to_infer).float().cpu()
                # ====================================================================================

                bidx = 0
                for ci, has_data in enumerate(batch_has_data):
                    if not has_data:
                        continue

                    denorm_params = batch_denorm_params[ci]
                    raw_out = hr_norm[bidx, 0]
                    
                    # === 修改：针对 joint_scale 策略，跳过 [-1, 1] 的硬截断，允许预测值超过 LR_max ===
                    # joint_scale 训练时归一化到 [0, 1]，但推理时 LR_max 可能小于真实的 HR_max，
                    # 因此模型输出可能需要超过 1.0 (即超过 LR_max) 才能还原高强度信号。
                    # 允许模型在某些归一化策略下输出超过 1.0（例如 joint_scale 与 channel_sqrt）
                    if norm_strategy in ('joint_scale', 'channel_sqrt'):
                        out_norm = raw_out  # 不在推理端截断上界，保持与训练一致
                    else:
                        out_norm = torch.clamp(raw_out, -1.0, 1.0)

                    # -------------------------------------------------------------
                    # ✅ 现场计算背景 mask（解决 padding 白块/背景伪影）
                    # 重要：这里用“归一化后的 LR”，背景基本就是 -1（对 channel_sqrt/global_scale/minmax 都成立）
                    # -------------------------------------------------------------
                    curr_lr_norm = lr_batch[bidx, 0].detach().cpu()  # [H,W] in [-1,1]
                    lr_is_bg = (curr_lr_norm <= -0.999).float()
                    hr_bg_mask = torch.nn.functional.interpolate(
                        lr_is_bg.unsqueeze(0).unsqueeze(0),
                        size=out_norm.shape[-2:],
                        mode='nearest'
                    ).squeeze().to(out_norm.device)

                    # ✅ 修复：提供 hr_mask（前景=1，背景=0），供 INFERENCE_USE_HARD_MASK_IN_NORM 分支使用
                    hr_mask = (1.0 - hr_bg_mask).clamp(0.0, 1.0)

                    # ✅ 可选：仅在需要时启用“norm 域硬切”
                    if bool(INFERENCE_USE_HARD_MASK_IN_NORM):
                        thr = float(INFERENCE_HARD_MASK_THRESHOLD)
                        out_norm = torch.where(
                            hr_mask > thr,
                            out_norm,
                            torch.tensor(-1.0, device=out_norm.device)
                        )

                    # ✅ 可选：仅在需要时启用“硬门限删弱信号”
                    if INFERENCE_NOISE_NORM_THRESHOLD is not None:
                        noise_threshold = float(INFERENCE_NOISE_NORM_THRESHOLD)
                        out_norm[out_norm < noise_threshold] = -1.0

                    # -------------------------------------------------------------
                    # PSF 自动兜底：当用户未显式开启任何门控时，自动做两件事：
                    # 1) 背景偏置校正（把背景中位数往 -1 拉回）
                    # 2) LR 引导的软门控（抑制整片底噪泛红）
                    # 仅在 PSF 模式生效，不影响训练和其他下采样模式。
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

                    # === 反归一化 ===
                    tag = denorm_params[0] if denorm_params else None
                    out_int = torch.zeros_like(out_norm)

                    # 反归一化逻辑保持不变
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

                    # === 新增：joint_scale_01 反归一化 ===
                    elif tag == 'joint_scale_01':
                        _, c_min, c_max = denorm_params
                        # 模型输出应在 [0, 1] 范围内，但允许超过 1.0 以支持强度放大
                        # 移除上界 clamp(..., 1.0)，仅保留非负约束
                        out01 = torch.clamp(out_norm, min=0.0)
                        out_int = out01 * (c_max - c_min) + c_min
                        out_int = torch.clamp(out_int, min=0.0)

                    elif tag == 'channel_sqrt':
                        # [修改] 兼容新旧 tuple：
                        # 新：('channel_sqrt', s_max, robust_linear_max)
                        # 旧：('channel_sqrt', s_max)
                        if len(denorm_params) >= 3:
                            _, s_max, robust_linear_max = denorm_params[:3]
                        else:
                            _, s_max = denorm_params
                            robust_linear_max = batch_raw_maxs[ci]

                        out01 = (out_norm + 1.0) * 0.5
                        
                        # === 【🔥 核心修复 🔥】 防止背景噪声(负值)平方后变亮斑 ===
                        # 模型输出可能 < -1.0 (例如 -1.2)，导致 out01 < 0
                        # 必须 clamp 到 0 才能进行平方反归一化
                        out01 = torch.clamp(out01, min=0.0)

                        out_sqrt = out01 * float(s_max)
                        out_int = out_sqrt ** 2

                        # ✅ 只保留这一处 clamp（可控且与 channel_sqrt 语义绑定）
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
                        # 反归一化：out01 -> [log_min, log_max] -> exp -> -1
                        # 兼容旧 tuple 结构：('log_unified', log_max, eps)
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
                    # 可选：按 LR 强度进行软门控，抑制背景泛红
                    # - INFERENCE_LR_INTENSITY_GATE: 使用连续强度门控
                    # - INFERENCE_USE_SOFT_MASK_IN_INTENSITY: 使用前景软掩码门控
                    # 两者默认关闭；开启后只影响推理后处理，不改训练。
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

                    # PSF 自动兜底门控（仅在 manual gate 全关闭时触发）
                    if auto_psf_gate_map is not None:
                        out_int = out_int * auto_psf_gate_map

                    # ✅ 仅在启用硬掩码模式时才强制背景为 0，避免误删弱信号造成网格/断裂
                    # -------------------------------------------------------------
                    if bool(INFERENCE_USE_HARD_MASK_IN_NORM):
                        out_int = torch.where(hr_bg_mask.bool(), torch.zeros_like(out_int), out_int)

                    # 赋值回立方体
                    hr_cube[..., batch_start + ci] = out_int.cpu().numpy().astype(np.float32, copy=False)
                    bidx += 1

        # ✅ 垃圾回收/显存清理：确保在 batch 循环内执行
        if ((batch_start // CHANNEL_BATCH_SIZE) % int(INFERENCE_MEMORY_CLEANUP_INTERVAL)) == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            import gc
            gc.collect()

    # 垃圾回收
    if ((batch_start // CHANNEL_BATCH_SIZE) % int(INFERENCE_MEMORY_CLEANUP_INTERVAL)) == 0:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()
    # 裁剪回原尺寸
    hr_cube = hr_cube[0:h_orig * downsample_factor, 0:w_orig * downsample_factor, :]

    # =========================================================
    # [建议] 强度校正：Masked Mean（只在有信号区域算均值）
    # 避免背景占比过大导致 mean 校正失真
    # =========================================================
    lr_mask = lr_cube > float(MSI_ZERO_MASK_THRESHOLD)
    hr_mask = hr_cube > float(MSI_ZERO_MASK_THRESHOLD)

    lr_vals = lr_cube[lr_mask]
    hr_vals = hr_cube[hr_mask]

    lr_mean = float(lr_vals.mean()) if lr_vals.size else 0.0
    hr_mean = float(hr_vals.mean()) if hr_vals.size else 0.0

    print(f"执行强度校正 (Masked Mean): LR均值={lr_mean:.4e}, HR均值={hr_mean:.4e}")

    if bool(APPLY_GLOBAL_MEAN_INTENSITY_RESCALE):
        if hr_mean > 1e-6 and lr_mean > 0:
            global_scale_ratio = lr_mean / hr_mean
            ratio_clamped = np.clip(global_scale_ratio, 0.5, 3.0)
            print(f"  └─ 原始比例: {global_scale_ratio:.4f}, 执行缩放: {ratio_clamped:.4f}")
            hr_cube = hr_cube * ratio_clamped
        else:
            print("  └─ Masked Mean无效，跳过校正")
    else:
        print("  └─ 已关闭全局Masked Mean缩放(APPLY_GLOBAL_MEAN_INTENSITY_RESCALE=False)")

    # =========================================================
    # === [GAN 救火 / 诊断实验] 背景硬掩码 (Background Hard Mask) ===
    # ---------------------------------------------------------
    # 问题背景:
    #   GAN 训练后 G 在 LR=0 的位置填上伪纹理 (~3e5 红色背板),
    #   原因: 训练 patch 几乎全是组织区, D 没见过"全黑也是真实",
    #   推理全图时 G 不敢输出 0。
    #
    # 该开关原理 (Data Consistency):
    #   LR 在某像素 ≤ 阈值 (即背景) → HR 对应的 sf×sf 区域强制设为 0。
    #   纯回归模型 (E105) 启用与否影响极小 (因为它本来就接近 0);
    #   GAN 模型 (E120) 启用后能消除背景填充, 显著改善 PSNR/SSIM/LPIPS。
    #
    # 启用方式 (Windows PowerShell):  $env:MSI_ENABLE_BG_HARD_MASK = "1"
    # 启用方式 (Windows cmd):          set MSI_ENABLE_BG_HARD_MASK=1
    # 默认 (未设置):                   不启用, 保持原有行为
    # =========================================================
    import os as _os_bgmask
    _enable_bg_hard_mask = _os_bgmask.environ.get('MSI_ENABLE_BG_HARD_MASK', '0') == '1'
    if _enable_bg_hard_mask:
        sf = int(downsample_factor) if downsample_factor is not None else int(DOWNSAMPLE_FACTOR)
        # 1. 构造 LR 背景掩码 (True = 背景, 形状 [lr_h, lr_w, c])
        lr_bg_mask = lr_cube <= float(MSI_ZERO_MASK_THRESHOLD)
        # 2. nearest 上采样到 HR 分辨率 (sf×sf 块复制)
        hr_bg_mask_full = np.repeat(np.repeat(lr_bg_mask, sf, axis=0), sf, axis=1)
        # 3. 与 hr_cube 形状对齐 (hr_cube 已被裁剪到 h_orig*sf, w_orig*sf)
        h_hr, w_hr = hr_cube.shape[0], hr_cube.shape[1]
        hr_bg_mask = hr_bg_mask_full[:h_hr, :w_hr, :]
        # 4. 统计并应用
        n_bg_pixels = int(hr_bg_mask.sum())
        n_total_pixels = hr_bg_mask.size
        bg_ratio = 100.0 * n_bg_pixels / max(1, n_total_pixels)
        # SR 输出在背景位置上的平均强度 (诊断用, 反映 G 是否填充了背景)
        sr_bg_vals = hr_cube[hr_bg_mask]
        sr_bg_mean = float(sr_bg_vals.mean()) if sr_bg_vals.size > 0 else 0.0
        sr_bg_max = float(sr_bg_vals.max()) if sr_bg_vals.size > 0 else 0.0
        print(f"[BG-Hard-Mask] ✓ 启用: LR≤{MSI_ZERO_MASK_THRESHOLD} → SR=0")
        print(f"  └─ 被置零像素: {bg_ratio:.2f}% ({n_bg_pixels:,} / {n_total_pixels:,})")
        print(f"  └─ 置零前 SR 在背景区均值: {sr_bg_mean:.4e}, 最大: {sr_bg_max:.4e}")
        print(f"  └─ (若该均值远大于 0, 说明 G 在背景区填充了伪信号 → GAN 失败模式)")
        hr_cube = np.where(hr_bg_mask, hr_cube.dtype.type(0), hr_cube)
    else:
        print("[BG-Hard-Mask] 未启用 (PowerShell 启用: $env:MSI_ENABLE_BG_HARD_MASK=\"1\")")

    # === [新增] 物理一致性回填 (Data Consistency for Skip) ===
    # Skip 退化下，LR 的观测点位于 HR 的 (y*s, x*s)。这里强制注入，消除规则格点的“模糊/偏差”。
    # 注意：放在强度校正之后，确保最终输出在观测点上严格一致。
    if (downsample_method == 'skip'):
        print(f"[Skip-Reinject] method=skip, enabled={ENABLE_SKIP_REINJECT}, alpha={SKIP_REINJECT_ALPHA}")

    if (downsample_method == 'skip') and ENABLE_SKIP_REINJECT:
        s = int(downsample_factor) if downsample_factor is not None else int(DOWNSAMPLE_FACTOR)
        if s > 0:
            limit_y = min(lr_cube.shape[0], hr_cube.shape[0] // s)
            limit_x = min(lr_cube.shape[1], hr_cube.shape[1] // s)

            if (limit_y > 0) and (limit_x > 0):
                print(f"[Data Consistency] Skip 回填观测点到 HR (alpha={SKIP_REINJECT_ALPHA}) ...")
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
    print(f"保存imzML文件，图像大小: {h}x{w}，通道数: {c}")
    
    # === [关键修复] 兼容 PSF/R Dummy 文件的坐标处理 ===
    # 之前报错是因为 ImzMLParser 被放在了 try 块外面
    min_x, min_y = 1, 1
    
    try:
        # 1. 先快速检查是否为 Dummy 文件，避免解析报错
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

        # 2. 只有确定不是 Dummy 文件，才初始化 Parser
        parser = ImzMLParser(original_imzml_path)
        all_coords = np.array(parser.coordinates)
        
        # 计算最小坐标
        min_x = int(np.min(all_coords[:, 0]))
        min_y = int(np.min(all_coords[:, 1]))
        print(f"✓ 成功沿用原始坐标原点: ({min_x}, {min_y})")

    except Exception as e:
        # 捕获所有 XML 解析错误或 Dummy 错误
        print(f"⚠️ 无法解析原始imzML坐标 (可能是PSF/R格式)，将重置坐标原点为 ({min_x}, {min_y})")
        # 保持默认 min_x=1, min_y=1
        
    # =================================================

    with ImzMLWriter(output_path, mz_dtype=np.float64, intensity_dtype=np.float32, mode="processed") as writer:
        for y_idx in tqdm(range(h), desc="保存imzML (行)"):
            for x_idx in range(w):
                # 直接使用整数坐标，考虑缩放因子
                imzml_x = min_x + x_idx
                imzml_y = min_y + y_idx
                
                pixel_data = hr_cube[y_idx, x_idx, :]

                # === 按像素谱稀疏化：相对阈值 + Top-K ===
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
    
    print(f"坐标系统映 mappings:")
    print(f"  HR像素(0,0) -> 坐标({min_x}, {min_y})")
    print(f"  HR像素({w-1},{h-1}) -> 坐标({min_x + w-1}, {min_y + h-1})")

def calculate_image_quality_score(image, method='intensity'):
    """
    计算单张离子图像的质量分数，用于排序。
    
    Args:
        image: 2D numpy array (HR ground truth)
        method: 'intensity' 或 'structure'
    """
    if image is None: 
        return 0.0
    
    # 基础指标：总强度 (Total Ion Intensity)
    # 高强度的离子通常信噪比更好
    total_intensity = np.sum(image)
    
    if method == 'intensity':
        return total_intensity
        
    elif method == 'structure':
        # 进阶指标：强度 * 空间覆盖率 (模拟结构性)
        # 简单的阈值分割
        threshold = np.max(image) * 0.01
        binary_mask = image > threshold
        pixel_count = np.sum(binary_mask)
        
        # 避免全黑图像
        if pixel_count == 0:
            return 0.0
            
        # 连通组件分析 (惩罚只有散点噪声的图)
        labeled_mask, num_components = ndimage.label(binary_mask, structure=ndimage.generate_binary_structure(2, 1))
        
        if num_components == 0:
            return 0.0
            
        # 计算最大连通域的大小
        component_sizes = ndimage.sum(binary_mask, labeled_mask, range(1, num_components + 1))
        max_component_size = np.max(component_sizes) if len(component_sizes) > 0 else 0
        
        # 分数 = 总强度 * (最大连通域占比权重)
        # 含义：既要强度高，又要主要能量集中在大的组织区域，而不是散落的噪点
        connectivity_ratio = max_component_size / (pixel_count + 1e-8)
        score = total_intensity * connectivity_ratio
        return score
    
    return 0.0

def calculate_metrics(original, prediction, mask=None):
    """
    根据配置计算图像质量指标。
    - legacy_masked: 原有 masked 评估口径
    - mosr: MOSR/BasicSR 口径（全图 + p分位热点移除 + 255域PSNR/SSIM）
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
    评估HR图像立方体质量。
    【修改点】加入 Top-K 筛选机制，只报告高质量通道的指标。
    """
    # 如果未提供原始HR，仅返回统计
    if original_hr_cube is None:
        non_zero = hr_cube[hr_cube > 0]
        stats = {
            'min': hr_cube.min(),
            'max': hr_cube.max(),
            'mean': hr_cube.mean(),
            'non_zero_mean': non_zero.mean() if len(non_zero) > 0 else 0
        }
        return {'type': 'stats_only', 'stats': stats}
    
    # 确保维度匹配
    h, w, c = hr_cube.shape
    orig_h, orig_w, orig_c = original_hr_cube.shape
    
    if h != orig_h or w != orig_w or c != orig_c:
        print(f"警告：裁剪维度以匹配: ({h}x{w}x{c}) vs ({orig_h}x{orig_w}x{orig_c})")
        min_h, min_w, min_c = min(h, orig_h), min(w, orig_w), min(c, orig_c)
        hr_cube = hr_cube[:min_h, :min_w, :min_c]
        original_hr_cube = original_hr_cube[:min_h, :min_w, :min_c]
    
    h, w, c = hr_cube.shape
    
    # 存储详细结果的列表
    # 格式: {'metrics': dict, 'quality_score': float, 'channel_idx': int}
    detailed_results = []

    if use_top_k is None:
        use_top_k = bool(EVAL_USE_TOP_K)
    if top_k_num is None:
        top_k_num = int(EVAL_TOP_K_NUM)

    print(f"开始评估 {c} 个通道 (筛选模式: {EVAL_SORT_METRIC if use_top_k else 'ALL'})...")
    print(f"评估协议: {EVAL_PROTOCOL} (MOSR热点分位={EVAL_MOSR_HOTSPOT_PERCENTILE})")

    for i in tqdm(range(c), desc="计算指标"):

        hr_channel = hr_cube[:, :, i]
        orig_channel = original_hr_cube[:, :, i]
        
        ch_max = orig_channel.max();
        
        # 1. 计算该通道的质量分数 (基于原始 GT 图像)
        # 我们希望找到在 Ground Truth 中本身就是高质量的图，看模型恢复得怎么样
        q_score = calculate_image_quality_score(orig_channel, method=EVAL_SORT_METRIC)
        
        # 如果通道本身全是 0 (无信号通道)，直接跳过或给0分
        if ch_max <= 1e-6:
            metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse':  0.0, 'pcc': 0.0, 'lpips': -1.0, 'niqe': -1.0}
            detailed_results.append({'metrics': metrics, 'quality_score': 0.0, 'channel_idx': i})
            continue
            
        protocol = str(EVAL_PROTOCOL).strip().lower()
        if protocol == 'mosr':
            # MOSR 口径：全图评估，不用前景 mask 过滤像素。
            metrics = calculate_metrics(orig_channel, hr_channel, mask=None)
        else:
            threshold = ch_max * 0.001

            # legacy 口径：仅在前景 mask 上计算。
            mask = orig_channel > threshold

            # 确保 Mask 至少有几个像素
            if mask.sum() < 5:
                metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': -1.0, 'niqe': -1.0}
            else:
                metrics = calculate_metrics(orig_channel, hr_channel, mask)
            
        detailed_results.append({
            'metrics': metrics, 
            'quality_score': q_score, 
            'channel_idx': i
        })

    # --- 筛选逻辑 ---    
    # 1. 按质量分数降序排序
    detailed_results.sort(key=lambda x: x['quality_score'], reverse=True)
    
    # 2. 决定取多少个通道
    total_valid = len([r for r in detailed_results if r['metrics']['psnr'] > 0])
    
    if use_top_k:
        # 取前 K 个，但不能超过实际有效通道数
        top_k = min(top_k_num, total_valid)
        print(f"正在筛选 Top {top_k} (Total Valid: {total_valid}) 个最佳通道进行平均计算...")
        selected_results = detailed_results[:top_k]
        selection_tag = f"Top {top_k}"
    else:
        # 使用所有有效通道
        selected_results = [r for r in detailed_results if r['metrics']['psnr'] > 0]
       
        selection_tag = "All Valid"

    # 3. 计算平均指标
    avg_metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': 0.0, 'niqe': 0.0}
    count = 0
    lpips_count = 0  # LPIPS 有效计数
    niqe_count = 0   # NIQE 有效计数
    
    # 用于绘图的纯指标列表
    final_channel_metrics = []
    
    for item in selected_results:
        m = item['metrics']
        # 再次确保只统计有效的
        if m['psnr'] > 0:
            for k in ('psnr', 'ssim', 'mae', 'mse', 'pcc'):
                avg_metrics[k] += m.get(k, 0.0)
            if m.get('lpips', -1.0) >= 0:
                avg_metrics['lpips'] += m['lpips']
                lpips_count += 1
            if m.get('niqe', -1.0) >= 0:
                avg_metrics['niqe'] += m['niqe']
                niqe_count += 1
            
            # === 修改：保留通道索引和质量分数以便输出 CSV ===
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

    print(f"评估完成。筛选范围: {selection_tag}, 实际计算通道数: {count}")

    return {
        'type': 'full_comparison',
        'average_metrics': avg_metrics,
        'channel_metrics': final_channel_metrics, # 只返回筛选后的用于绘图
        'valid_channels': count,
        'total_channels': c,
        'selection_tag': selection_tag # 用于后续打印或保存文件名
    }

def plot_channel_metrics(channel_metrics, output_path, label="All", tag=None):
    """
    绘制每个通道的评估指标小提琴图，并保存为PNG文件。
    包含: PSNR, SSIM, PCC, LPIPS(可选), MAE, MSE
    """
    # 支持传入标签（如 All Valid / Top 50）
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
    print(f"通道指标分析图已保存到: {plot_path}")
    print(f"  - 通道数: {len(psnr_all)}, 平均PSNR: {np.mean(psnr_all) if psnr_all else 0:.2f}dB")
    print(f"  - 平均SSIM: {np.mean(ssim_all) if ssim_all else 0:.4f}")
    print(f"  - 平均PCC:  {np.mean(pcc_all) if pcc_all else 0:.4f}")
    if has_lpips:
        print(f"  - 平均LPIPS: {np.mean(lpips_all):.4f}")
    if has_niqe:
        print(f"  - 平均NIQE:  {np.mean(niqe_all):.4f}")


def _resolve_r_export_anchor(eval_ref_path):
    """
    将用户选择的评估参考路径归一化为 R 导出数据可识别的 anchor 路径。
    支持: .npy / _metadata.csv / _mz.txt / .RData 作为入口。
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
        # cardinal_clean.R 默认输出: *_cleaned_msi.RData
        if lower.endswith('_cleaned_msi.rdata'):
            return p[:-len('_cleaned_msi.RData')] + '_matrix.npy'
        return os.path.splitext(p)[0] + '_matrix.npy'

    return p


def load_reference_cube_for_evaluation(eval_ref_path, reference_mzs):
    """
    统一加载评估参考真值：
    - .imzML: 原逻辑 load_imzml_to_cube
    - R 导出入口（.npy/.RData/_metadata.csv/_mz.txt）: load_r_processed_data
    返回: (cube, display_source)
    """
    if not eval_ref_path:
        return None, None

    src = os.path.abspath(eval_ref_path)
    ext = os.path.splitext(src)[1].lower()

    base_name = os.path.basename(src).lower()
    if 'downsampled' in base_name:
        print("⚠️ 检测到评估参考文件名包含 'downsampled'，这通常是 LR 文件而非 HR 真值。")
        print("   若用于 PSNR/SSIM 对比，指标会失真；建议选择原始 HR 对应的参考文件。")

    if ext == '.imzml':
        cube, _, _ = load_imzml_to_cube(src, reference_mzs)
        return cube, src

    # 非 imzML 统一走 R 导出加载路径
    anchor = _resolve_r_export_anchor(src)
    cube, _, _ = load_r_processed_data(anchor, target_mzs=reference_mzs, mz_tolerance=MZ_TOLERANCE)
    if cube is not None:
        return cube, anchor

    print(f"⚠️ 无法从评估参考加载真值: {src}")
    print("   支持 .imzML，或 R 导出后的 .npy/.RData/_metadata.csv/_mz.txt 入口。")
    print("   若选择 .RData，请先运行 export_to_py.R 生成同名 *_matrix.npy 与 *_metadata.csv。")
    return None, src


def run_gui_evaluation(args, hr_cube, reference_mzs):
    """抽取 GUI 评估流程，已移除高质量通道相关内容"""
    root = Tk(); root.withdraw()
    evaluate_option = messagebox.askyesno(
        "评估选项",
        "是否要计算PSNR等评估指标？\n\n"
        "如果选择是，您可以提供：\n"
        "1) 原始高分辨率 imzML\n"
        "2) R 导出结果入口（.npy / .RData / _metadata.csv / _mz.txt）"
    )
    if not evaluate_option:
        root.destroy()
        return
    print("请选择用于比较的原始高分辨率文件（imzML 或 R 导出入口）...")
    original_hr_path = filedialog.askopenfilename(
        title="选择评估参考文件（imzML 或 R 导出入口）",
        filetypes=[
            ("支持的评估文件", "*.imzML *.npy *.RData *_metadata.csv *_mz.txt"),
            ("imzML文件", "*.imzML"),
            ("NumPy矩阵", "*.npy"),
            ("RData文件", "*.RData"),
            ("CSV元数据", "*_metadata.csv"),
            ("MZ文本", "*_mz.txt"),
            ("所有文件", "*.*")
        ]
    )
    if not original_hr_path:
        root.destroy()
        return
    print(f"加载评估参考文件: {original_hr_path}")
    
    # 添加内存检查
    import psutil
    memory = psutil.virtual_memory()
    print(f"系统内存状态: 总共 {memory.total / (1024**3):.1f} GB, 可用 {memory.available / (1024**3):.1f} GB")
    
    try:
        original_hr_cube, resolved_source = load_reference_cube_for_evaluation(original_hr_path, reference_mzs)
        if original_hr_cube is None:
            print("加载评估参考文件失败")
            root.destroy()
            return
        print(f"✓ 评估参考加载成功: {resolved_source}")
    except MemoryError:
        print("内存不足: 无法加载原始高分辨率文件")
        messagebox.showerror("内存错误", "系统内存不足，无法加载原始高分辨率文件。\n\n建议:\n1. 关闭其他程序\n2. 增加系统内存\n3. 减少参考m/z数量")
        root.destroy()
        return
    except Exception as e:
        print(f"加载原始HR文件时出错: {e}")
        messagebox.showerror("加载错误", f"加载原始HR文件失败: {str(e)}")
        root.destroy()
        return
    
    root.destroy()
    print("计算评估指标...")
    # === 新增：中心裁剪预测和真实HR到共同区域 ===
    # 确保 hr_cube 可用（可能在保存失败/内存不足时被删除）
    if locals().get('hr_cube', None) is None:
        backup_path = args.output.replace('.imzML', '_backup.npy')
        if os.path.isfile(backup_path):
            try:
                hr_cube = np.load(backup_path)
                print(f"已从备份加载 hr_cube: {backup_path}")
            except Exception as e:
                print(f"无法从备份加载 hr_cube: {e}")
                print("跳过评估。")
                return
        else:
            print("hr_cube 不可用，跳过评估。")
            return
    # 用裁剪后的数据计算评估指标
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
    # 输出评估结果
    print("\n===== 评估结果 =====")
    print_eval_summary("All Valid", eval_all)
    print_eval_summary(f"Top-K ({eval_top['selection_tag']})", eval_top)
    
    # === 新增：保存详细 CSV ===
    save_evaluation_csv(eval_all['channel_metrics'], reference_mzs, args.output, suffix='all_valid')
    save_evaluation_csv(eval_top['channel_metrics'], reference_mzs, args.output, suffix='topk')

    eval_output_path = args.output.replace('.imzML', '_evaluation.txt')
    write_dual_eval_report(eval_output_path, resolved_source, args.output, eval_all, eval_top)
    print(f"评估结果已保存到: {eval_output_path}")
    
    # 添加绘制图表的选项
    plot_option = messagebox.askyesno("绘制图表", 
                                    "是否要绘制各通道的评估指标小提琴图？\n\n这将生成一个PNG文件，显示每个通道的PSNR、SSIM、MAE和MSE分布。")
    
    if plot_option:
        print("正在生成通道指标小提琴图...")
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
        print("图表生成完成。")

def load_global_norm_json(path="global_norm_params.json"):
    """读取训练阶段计算的全局归一化参数JSON；不存在则返回None"""
    import json, os
    if not os.path.isfile(path):
        print(f"未找到全局归一化JSON: {path}，回退到输入文件即时统计")
        return None
    try:
        with open(path, 'r') as f:
            d = json.load(f)
        # 新增：容错校正，保证物理非负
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
            print("⚠ 检测到全局归一化JSON包含负的最小值，已在推理时校正为0（建议重新生成该JSON）")
        print(f"[推理加载全局归一化] linear=({d['linear']['min']:.3f},{d['linear']['max']:.3f}) "
              f"log=({d['log']['min_log']:.3f},{d['log']['max_log']:.3f})")
        # 额外打印 sqrt_unified（若存在）
        if 'sqrt_unified' in d and isinstance(d['sqrt_unified'], dict):
            try:
                print(f"[推理加载全局归一化] sqrt_unified.global_sqrt_max={d['sqrt_unified'].get('global_sqrt_max', None)}")
            except Exception:
                pass
        return d
    except Exception as e:
        print(f"读取全局归一化JSON失败: {e}")
        return None

def main():
    try:
        args = parse_args()
        hr_cube = None
        device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')

        print(f"使用设备: {device}")
        
        # 检查CUDA可用性和设备兼容性
        if args.device == 'cuda' and torch.cuda.is_available():
            print(f"CUDA设备信息: {torch.cuda.get_device_name(device)}")
            print(f"CUDA内存: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.1f} GB")
        elif args.device == 'cuda' and not torch.cuda.is_available():
            print("警告: 请求使用CUDA但CUDA不可用，改用CPU")
            device = torch.device('cpu')

        # 只加载模型一次，避免重复输出
        print(f"\n正在加载模型: {args.model}")
        model, norm_strategy, global_scale_factor, sr_factor, downsample_method, file_log_params, global_norm_from_ckpt = load_model(args.model, device)
        if model is None:
            raise RuntimeError("模型加载失败(model=None)，请检查上方报错信息（通常是版本/签名不兼容或权重文件损坏）")

        # 移除强制启用 BBDM（并避免属性缺失时报错）
        if hasattr(model, 'diffusion'):
            print(f"BBDM 标志: {getattr(model.diffusion, 'use_bbdm', False)}")
            
            # === 新增：将加载的归一化策略注入到 diffusion 对象 ===
            # 这确保了 diffusion.py 中的 PCC 逻辑能正确识别是否为 Log 域
            model.diffusion.norm_strategy = norm_strategy
            print(f"✓ 已同步归一化策略到 Diffusion 模块: {norm_strategy}")

        verify_dropout_status(model)

        # 新增：推理阶段同步 log 域标记
        if hasattr(model, 'diffusion') and norm_strategy == 'log_unified_diffusion_norm':
            try:
                model.diffusion.use_log_domain = True
                print("✓ 推理阶段: diffusion.use_log_domain = True")
            except Exception as e:
                print(f"设置 use_log_domain 失败: {e}")
        # 使用模型返回的sr_factor覆盖命令行参数
        downsample_factor = sr_factor

        # 打印配置信息，确保只输出一次
        PATCH_SIZE_HR = PATCH_SIZE_LR * downsample_factor
        STEP_HR = STEP_LR * downsample_factor

        print(f"\n===== 最终配置 =====")
        print(f"  - 设备: {device}")
        print(f"  - 模型结构: 使用GroupNorm + LeakyReLU/SiLU激活函数")
        print(f"  - LR Patch大小: {PATCH_SIZE_LR}")
        print(f"  - HR Patch大小: {PATCH_SIZE_HR}")
        print(f"  - LR步长: {STEP_LR}")
        print(f"  - HR步长: {STEP_HR}")
        print(f"  - 放大倍数: {downsample_factor}")
        print(f"  - 归一化策略: {norm_strategy}")
        print(f"  - 全局缩放因子: {global_scale_factor}")
        print(f"  - 下采样方法: {downsample_method}")
        print(f"  - 扩散采样步数: {args.sampling_steps if args.sampling_steps is not None else DIFFUSION_SAMPLING_STEPS}")
        print(f"  - 扩散随机因子eta: {args.eta if args.eta is not None else DIFFUSION_ETA}")
        print(f"=====================\n")

        # === 逻辑优化：归一化参数加载 (合并模式) ===
        # 1. 以模型权重中的参数为基础 (如果存在)
        global_norm = global_norm_from_ckpt if global_norm_from_ckpt is not None else {}
        if global_norm_from_ckpt is not None:
            print("✓ 已从模型权重加载基础归一化参数")

        # 2. 尝试加载外部 JSON
        # 策略优化：优先查找模型所在目录，其次查找当前工作目录
        json_norm = None
        if args.model:
            model_dir = os.path.dirname(args.model)
            json_path_model = os.path.join(model_dir, "global_norm_params.json")
            json_norm = load_global_norm_json(json_path_model)
            if json_norm:
                print(f"✓ 从模型目录加载 JSON: {json_path_model}")

        if json_norm is None:
            # 回退查找当前目录
            json_norm = load_global_norm_json("global_norm_params.json")
            if json_norm:
                print(f"✓ 从当前目录加载 JSON: global_norm_params.json")
        
        # 3. 合并逻辑：外部 JSON 补充/覆盖模型权重
        #    关键点：如果 JSON 是旧的（只有 linear/log），它不会清除模型权重里的 sqrt_unified
        if json_norm:
            print("✓ 合并外部 JSON 参数")
            for k, v in json_norm.items():
                global_norm[k] = v
        
        # 4. 最终检查
        if not global_norm:
            global_norm = None
            print("⚠️ 未找到任何全局归一化参数 (JSON缺失且模型权重中未保存)")
        else:
            keys = list(global_norm.keys())
            print(f"✓ 最终生效的归一化参数键: {keys}")
            if 'sqrt_unified' in global_norm:
                print(f"  - Sqrt Max: {global_norm['sqrt_unified'].get('global_sqrt_max', None)}")

        # 修改加载参考m/z的逻辑，优化内存清理
        if not args.ref_mz:
            print("未提供 ref_mz 文件，将从输入 imzML 中提取所有 m/z")
            parserIMZ = ImzMLParser(args.input)
            
            # 获取所有光谱的坐标
            coordinates = parserIMZ.coordinates
            total_spectra = len(coordinates)
            print(f"正在从 {total_spectra} 个光谱中提取m/z值...")
            
            # 首先采样部分光谱以估计m/z值数量
            max_spectra_to_sample = min(total_spectra, 10000)  # 最多采样1000个光谱
            sample_indices = np.linspace(0, total_spectra-1, max_spectra_to_sample, dtype=int)
            
            print(f"采样 {max_spectra_to_sample} 个光谱以估计m/z值数量...")
            sample_mzs = []
            for i in tqdm(sample_indices, desc="采样m/z值"):
                mz_array, _ = parserIMZ.getspectrum(i)
                sample_mzs.extend(mz_array)
            
            # 估计唯一m/z值的数量
            unique_sample_mzs = np.unique(sample_mzs)
            estimated_total_unique_mzs = len(unique_sample_mzs) * (total_spectra / max_spectra_to_sample)
            estimated_memory_gb = estimated_total_unique_mzs * 4 / (1024**3) # 估计单个通道内存需求(GB)
            
                       
            print(f"估计唯一m/z值数量: {estimated_total_unique_mzs:.0f}")
            print(f"处理全部数据估计需要内存: {estimated_memory_gb:.2f} GB")
            
            # 确定bin宽度
            bin_width = args.bin_width
            
            # 在GUI模式下，询问用户是否调整binning宽度和最大m/z数量
            if len(sys.argv) == 1 and estimated_total_unique_mzs > 5000:
                root = Tk()
                root.withdraw()
                
                # 显示警告，询问操作
                msg = (f"检测到约 {estimated_total_unique_mzs:.0f} 个唯一m/z值，\n"
                       f"处理全部数据可能需要大量内存。\n\n"
                       f"请选择如何处理m/z值:")
                
                options = ["使用默认binning (0.01 Da)", 
                          "自定义binning宽度", 
                          "限制最大m/z数量", 
                          "取消处理"]
                
                choice = simpledialog.askinteger(
                    "m/z值处理策略",
                    msg + "\n\n" + "\n".join([f"{i+1}. {opt}" for i, opt in enumerate(options)]),
                    minvalue=1,
                    maxvalue=len(options),
                    initialvalue=1
                )
                
                if choice == 4 or choice is None:
                    print("用户取消了处理")
                    root.destroy()
                    return
                
                if choice == 2:  # 自定义binning宽度
                   
                    custom_bin_width = simpledialog.askfloat(
                        "设置binning宽度",
                        "请输入m/z binning宽度 (Da):",
                        minvalue=0.001,
                        maxvalue=1.0,
                        initialvalue=0.01
                    )
                   
                    if custom_bin_width:
                        bin_width = custom_bin_width
                


                
                if choice == 3:  # 限制最大m/z数量
                    max_mzs = simpledialog.askinteger(
                        "限制m/z数量",
                        "请输入最大处理的m/z值数量:",
                        minvalue=100,
                        maxvalue=100000,
                        initialvalue=args.max_mzs
                    )
                    if max_mzs:
                        args.max_mzs = max_mzs
                
                root.destroy()
            
            print(f"使用binning宽度: {bin_width} Da")
            print(f"最大处理的m/z值数量: {args.max_mzs}")
            
            # 清除采样数据并开始提取完整的m/z集合
            del sample_mzs, unique_sample_mzs
            all_mzs = set()  # 使用集合减少内存使用
            
            # 对所有光谱的m/z进行binning处理
            for i in tqdm(range(total_spectra), desc="提取并binning m/z值"):
                mz_array, _ = parserIMZ.getspectrum(i)
                # 应用binning
                binned_mzs = bin_mzs(mz_array, bin_width)
                all_mzs.update(binned_mzs)  # 修复：binned_mzs 而不是 binnedzs
                
                # 优化：减少内存清理频率，从500改为2000
                if (i+1) % 2000 == 0:
                    gc.collect()
            
            # 转换为数组并排序
            all_mzs_array = np.array(list(all_mzs))
            all_mzs_array.sort()
            
            # 如果m/z值数量超过限制，进行降采样
            if len(all_mzs_array) > args.max_mzs:
                print(f"m/z值数量 ({len(all_mzs_array)}) 超过限制 ({args.max_mzs})，进行降采样...")
                indices = np.linspace(0, len(all_mzs_array)-1, args.max_mzs, dtype=int)
                reference_mzs = all_mzs_array[indices]
            else:
                reference_mzs = all_mzs_array
            
            del parserIMZ, all_mzs, all_mzs_array
            gc.collect()
            print(f"从输入文件提取了 {len(reference_mzs)} 个唯一 m/z 值")
            
            # 保存提取的m/z值，方便下次使用
            mz_save_path = args.input.replace(".imzML", "_extracted_mzs.npy")
            np.save(mz_save_path, reference_mzs)
            print(f"已将提取的m/z值保存到: {mz_save_path}")
        else:
            reference_mzs = np.load(args.ref_mz)
            # reference_mzs = np.unique(reference_mzs)
            print(f"从参考文件中加载了 {len(reference_mzs)} 个唯一 m/z 值")

        if USE_R_PROCESSED_DATA:
            print("🔵 [R/PSF模式] 检测到网格化数据，跳过 DBSCAN 聚类以保留完整分辨率。")
            # 保持原样，不进行聚类
            pass
        else:
            # 仅对非 PSF 的常规 Peak Picking 数据进行聚类
            from sklearn.cluster import DBSCAN
            mz_tolerance = MZ_TOLERANCE
            ref_mzs_sorted = np.sort(reference_mzs)
            
            print(f"执行 DBSCAN 聚类 (eps={mz_tolerance})...")
            clustering = DBSCAN(eps=mz_tolerance, min_samples=1).fit(ref_mzs_sorted.reshape(-1, 1))
            unique_labels = np.unique(clustering.labels_)
            clustered_ref_mzs = []
            for label in unique_labels:
                if label != -1:
                    cluster_points = ref_mzs_sorted[clustering.labels_ == label]
                    clustered_ref_mzs.append(np.mean(cluster_points))
            
            reference_mzs = np.array(clustered_ref_mzs)
            print(f"统一聚类后参考m/z数量: {len(reference_mzs)} (容差: {mz_tolerance})")

        # 加载输入LR图像
        print(f"\n正在加载输入文件: {args.input}")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            # === [修复开始] 智能判断加载方式 ===
            lr_cube = None
            height, width = 0, 0
            
            # 1. 如果启用了 R/PSF 数据模式，或者文件名看起来像 PSF 数据，优先尝试加载 .npy
            if USE_R_PROCESSED_DATA or "psf" in args.input.lower():
                print("🔵 检测到 PSF/R 模式，尝试加载 .npy 数据...")
                # load_r_processed_data 会自动寻找同名的 _matrix.npy
                lr_cube, height, width = load_r_processed_data(args.input, reference_mzs)
            
            # 2. 如果上面没加载到 (或者没开启该模式)，回退到普通 imzML 加载
            if lr_cube is None:
                if USE_R_PROCESSED_DATA:
                    print("⚠️ 未找到配套的 .npy 文件，尝试作为普通 imzML 加载...")
                lr_cube, height, width = load_imzml_to_cube(args.input, reference_mzs)

        if lr_cube is None:
            print("加载输入图像失败!")
            return

        # === 修改：启用文件级自适应 global_scale 时，跳过“乘 1e6”量纲对齐 ===
        inference_align_factor = 1.0
        if ENABLE_AUTO_INTENSITY_ALIGNMENT and (not ENABLE_FILEWISE_GLOBAL_SCALE):
            cube_max = float(np.max(lr_cube)) if lr_cube.size else 0.0
            if (cube_max > 0.0) and (cube_max < float(AUTO_INTENSITY_ALIGN_THRESHOLD)):
                inference_align_factor = float(AUTO_INTENSITY_ALIGN_FACTOR)
                print(f"[数据对齐] 检测到低强度文件 (Max={cube_max:.6f})，放大 {inference_align_factor:g} 倍以适配 global_scale")
                lr_cube = lr_cube * inference_align_factor
        # ==========================================

        print(f"输入LR图像大小: {height}x{width}, 预计输出HR图像大小: {height*downsample_factor}x{width*downsample_factor}")

        # === 新增：显示坐标信息用于诊断 ===
        if "psf" in args.input.lower():
             print(f"LR文件坐标系统信息: [PSF模式] 使用隐式网格 ({height}x{width})")
        else:
            try:
                parser = ImzMLParser(args.input)
                coords = np.array(parser.coordinates)
                unique_x = np.unique(coords[:, 0])
                unique_y = np.unique(coords[:, 1])
                print(f"LR文件坐标系统信息:")
                print(f"  - X坐标: 范围={unique_x[0]}~{unique_x[-1]}, 数量={len(unique_x)}")
                print(f"  - Y坐标: 范围={unique_y[0]}~{unique_y[-1]}, 数量={len(unique_y)}")
                if len(unique_x) > 1:
                    x_diffs = np.diff(np.sort(unique_x))
                    common_x_diff = np.bincount(x_diffs).argmax()
                    print(f"  - X间距: 最常见={common_x_diff}")
                if len(unique_y) > 1:
                    y_diffs = np.diff(np.sort(unique_y))
                    common_y_diff = np.bincount(y_diffs).argmax()
                    print(f"  - Y间距: 最常见={common_y_diff}")
            except Exception as e:
                # 只是诊断信息，出错了也不要打印 traceback 吓人
                print(f"LR文件坐标系统信息: 无法解析 (非标准XML或Dummy文件)")
            
        # === 新增：添加信号强度统计信息用于诊断 ===
        non_zero_lr = lr_cube[lr_cube > 0]
        if len(non_zero_lr) > 0:
            print(f"LR数据统计信息:")
            print(f"  - 最小值(非零): {np.min(non_zero_lr):.2f}")
            print(f"  - 最大值: {np.max(lr_cube):.2f}")
            print(f"  - 平均值(非零): {np.mean(non_zero_lr):.2f}")
            print(f"  - 95%分位点: {np.percentile(non_zero_lr, 95):.2f}")
        
        # 应用模型进行超分辨率处理
        print("应用模型生成超分辨率图像中...")
        # 传递 sampler 模式到 apply_model_to_image（通过函数属性传递，避免改签名）
        apply_model_to_image._sampler_override = getattr(args, 'sampler', 'ddim')
        print(f"  采样器模式: {apply_model_to_image._sampler_override}")
        hr_cube = apply_model_to_image(
            model, lr_cube, PATCH_SIZE_LR, STEP_LR, args.batch_size, device,
            downsample_method=downsample_method,  # [fix] 关键：传入真实方法，避免永远走 skip
            downsample_factor=downsample_factor,
            norm_strategy=norm_strategy,
            global_scale_factor=global_scale_factor,
            global_max_log_override=args.global_max_log,
            sampling_steps=args.sampling_steps,
            eta=args.eta,
            allow_norm_fallback=args.allow_norm_fallback,
            global_norm=global_norm
        )

        # === 新增：显示强度回拉信息用于诊断 ===
        if ENABLE_POST_INTENSITY_RESCALE:
            lr_gmax = float(lr_cube.max())
            hr_gmax = float(hr_cube.max())
            print(f"强度回拉前 - LR_max: {lr_gmax:.2f}, HR_max: {hr_gmax:.2f}")
        # ==========================================

        # === 新增：HR数据分析 ===
        non_zero_hr = hr_cube[hr_cube > 0]
        if len(non_zero_hr) > 0:
            print(f"\nHR数据统计信息:")
            print(f"  - 最小值(非零): {np.min(non_zero_hr):.2f}")
            print(f"  - 最大值: {np.max(hr_cube):.2f}")
            print(f"  - 平均值(非零): {np.mean(non_zero_hr):.2f}")
            print(f"  - 95%分位点: {np.percentile(non_zero_hr, 95):.2f}")
            
            # 计算和显示强度变化比例
            lr_max = np.max(lr_cube)
            hr_max = np.max(hr_cube)
            ratio = hr_max / lr_max if lr_max > 0 else 0

            print(f"LR->HR最大强度比例: {ratio:.4f}×")

        # 添加基本检查，确保HR数据有效
        if hr_cube is None or hr_cube.size == 0:
            raise ValueError("生成的高分辨率数据无效")
        
        if np.all(hr_cube == 0):
            print("警告: 生成的高分辨率数据全为零，可能存在问题")
            
        # 检查是否有NaN或无限值
        if np.any(~np.isfinite(hr_cube)):
            print("警告: 生成的高分辨率数据包含NaN或无限值，已修正")
            hr_cube = np.nan_to_num(hr_cube, nan=0.0, posinf=0.0, neginf=0.0)

        # === 物理一致性回填（仅对 skip 下采样生效） ===
        # 建议保留此处逻辑。如果模型预测略有偏差，这可以强制让原始观测点的数据绝对准确。
        # if downsample_method == 'skip' and ENABLE_SKIP_REINJECT:
        #     try:
        #         skip = int(downsample_factor)
        #         # 计算切片范围
        #         limit_y = min(lr_cube.shape[0], hr_cube.shape[0] // skip)
        #         limit_x = min(lr_cube.shape[1], hr_cube.shape[1] // skip)
                
        #         if limit_y > 0 and limit_x > 0:
        #             print(f"[Skip Reinject] 正在执行物理一致性回填 (Alpha={SKIP_REINJECT_ALPHA})...")
                    
        #             # 构造切片 (NumPy 切片效率极高)
        #             # HR 采样点: 每隔 skip 取一个点
        #             hr_slice_y = slice(0, limit_y * skip, skip)
        #             hr_slice_x = slice(0, limit_x * skip, skip)
                    
        #             # LR 对应点: 直接取对应区域
        #             lr_limit_slice_y = slice(0, limit_y)
        #             lr_limit_slice_x = slice(0, limit_x)

        #             # 执行融合
        #             # Alpha=0: 完全覆盖（强制一致性）
        #             # Alpha>0: 软融合（平滑过渡）
        #             if SKIP_REINJECT_ALPHA <= 0.0:
        #                 hr_cube[hr_slice_y, hr_slice_x, :] = lr_cube[lr_limit_slice_y, lr_limit_slice_x, :]
        #             else:
        #                 hr_orig = hr_cube[hr_slice_y, hr_slice_x, :]
        #                 lr_orig = lr_cube[lr_limit_slice_y, lr_limit_slice_x, :]
        #                 hr_cube[hr_slice_y, hr_slice_x, :] = (1.0 - SKIP_REINJECT_ALPHA) * hr_orig + SKIP_REINJECT_ALPHA * lr_orig
                        
        #             print(f"  └─ 已修正 {limit_y*limit_x} 个原始观测点的值")
        #     except Exception as e:
        #         print(f"回填真实观测值失败: {e}")
        # =======================================================

        # 保存结果之前释放所有不必要的内存
        del lr_cube  # 不再需要LR图像
        gc.collect()
        
        # 在保存之前添加验证步骤
        try:
            print("开始保存结果到imzML文件...")
            
            # 释放GPU内存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model.cpu()
            del model
            gc.collect()
            
            # 检查HR数据中是否有足够的非零值
            non_zero_ratio = np.count_nonzero(hr_cube) / hr_cube.size
            print(f"HR数据中非零值比例: {non_zero_ratio:.6f}")
            
            # HR数据统计信息
            print(f"HR数据统计: 最小值={hr_cube.min()}, 最大值={hr_cube.max()}, 平均值={hr_cube.mean()}")
            
            # 使用转置后的数据保存
            save_imzml(hr_cube, reference_mzs, args.output, args.input)
            print(f"超分辨率处理完成，结果已保存到 {args.output}")
            
        except MemoryError as me:
            print(f"保存时内存不足: {str(me)}")
            print("尝试使用更节省内存的方法保存...")
            
            # 内存优化方案：逐通道保存为npy文件
            backup_path = args.output.replace('.imzML', '_backup.npy')
            np.save(backup_path, hr_cube)
            print(f"已将数据备份到 {backup_path}")
            
            # 清理内存
            del hr_cube
            gc.collect()

        # 检测是否需要进行PSNR评估
        if len(sys.argv) != 1 and args.eval_ref:
            print(f"[CLI评估] 加载评估参考文件: {args.eval_ref}")
            original_hr_cube, resolved_source = load_reference_cube_for_evaluation(args.eval_ref, reference_mzs)
            if original_hr_cube is not None:
                print(f"[CLI评估] 评估参考加载成功: {resolved_source}")
                hr_cube_local = locals().get('hr_cube', None)
                if hr_cube_local is None:
                    backup_path = args.output.replace('.imzML', '_backup.npy')
                    if os.path.isfile(backup_path):
                        hr_cube_local = np.load(backup_path)
                        print(f"[CLI评估] 已从备份加载 hr_cube: {backup_path}")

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
                    print("\n===== CLI评估结果 =====")
                    print_eval_summary("All Valid", eval_all)
                    print_eval_summary(f"Top-K ({eval_top['selection_tag']})", eval_top)

                    save_evaluation_csv(eval_all['channel_metrics'], reference_mzs, args.output, suffix='all_valid')
                    save_evaluation_csv(eval_top['channel_metrics'], reference_mzs, args.output, suffix='topk')

                    eval_output_path = args.output.replace('.imzML', '_evaluation.txt')
                    write_dual_eval_report(eval_output_path, resolved_source, args.output, eval_all, eval_top)
                    print(f"[CLI评估] 结果已保存到: {eval_output_path}")
                else:
                    print("[CLI评估] hr_cube 不可用，跳过评估。")
            else:
                print("[CLI评估] 评估参考加载失败，跳过评估。")

        if len(sys.argv) == 1:  # GUI模式
            # 添加评估选项对话框
            root = Tk()
            root.withdraw()
            evaluate_option = messagebox.askyesno("评估选项", 
                                                "是否要计算PSNR等评估指标？\n\n"
                                                "如果选择是，您可以提供：\n"
                                                "1) 原始高分辨率 imzML\n"
                                                "2) R 导出结果入口（.npy / .RData / _metadata.csv / _mz.txt）")
            if evaluate_option:
                print("请选择用于比较的原始高分辨率文件（imzML 或 R 导出入口）...")
                original_hr_path = filedialog.askopenfilename(
                    title="选择评估参考文件（imzML 或 R 导出入口）", 
                    filetypes=[
                        ("支持的评估文件", "*.imzML *.npy *.RData *_metadata.csv *_mz.txt"),
                        ("imzML文件", "*.imzML"),
                        ("NumPy矩阵", "*.npy"),
                        ("RData文件", "*.RData"),
                        ("CSV元数据", "*_metadata.csv"),
                        ("MZ文本", "*_mz.txt"),
                        ("所有文件", "*.*")
                    ]
                )
                if original_hr_path:
                    print(f"加载评估参考文件: {original_hr_path}")
                    original_hr_cube, resolved_source = load_reference_cube_for_evaluation(
                        original_hr_path, reference_mzs
                    )
                    if original_hr_cube is None:
                        print("加载评估参考文件失败，跳过评估。")
                        return
                    print(f"✓ 评估参考加载成功: {resolved_source}")
                    print("计算评估指标...")
                    # === 新增：中心裁剪预测和真实HR到共同区域 ===
                    # 在访问 hr_cube 之前确保其已定义；否则尝试从备份加载或跳过评估
                    hr_cube_local = locals().get('hr_cube', None)
                    if hr_cube_local is None:
                        backup_path = args.output.replace('.imzML', '_backup.npy')
                        if os.path.isfile(backup_path):
                            try:
                                hr_cube_local = np.load(backup_path)
                                print(f"已从备份加载 hr_cube: {backup_path}")
                            except Exception as e:
                                print(f"无法从备份加载 hr_cube: {e}")
                                print("跳过评估。")
                                return
                        else:
                            print("hr_cube 不可用，跳过评估。")
                            return
                    # 确保后续代码使用已绑定的 hr_cube 变量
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
                    # 用裁剪后的数据计算评估指标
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
                    print("\n===== 评估结果 =====")
                    print_eval_summary("All Valid", eval_all)
                    print_eval_summary(f"Top-K ({eval_top['selection_tag']})", eval_top)
                    
                    save_evaluation_csv(eval_all['channel_metrics'], reference_mzs, args.output, suffix='all_valid')
                    save_evaluation_csv(eval_top['channel_metrics'], reference_mzs, args.output, suffix='topk')

                    eval_output_path = args.output.replace('.imzML', '_evaluation.txt')
                    write_dual_eval_report(eval_output_path, resolved_source, args.output, eval_all, eval_top)
                    print(f"评估结果已保存到: {eval_output_path}")
                    
                    # 添加绘制图表的选项
                    plot_option = messagebox.askyesno("绘制图表", 
                                                    "是否要绘制各通道的评估指标小提琴图？\n\n这将生成一个PNG文件，显示每个通道的PSNR、SSIM、MAE和MSE分布。")
                    
                    if plot_option:
                        print("正在生成通道指标小提琴图...")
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
                        print("图表生成完成。")
    except SystemExit as e:
        # 检查是否是用户主动退出（如在文件选择中取消）
        if e.code != 0:
            print("\n使用示例:")
            print("python apply_superres_unet.py --input input.imzML --output output.imzML --model model.pth --ref_mz ref_mzs.npy --batch_size 32 --device cuda")
            print("\n参数说明:")
            print("  --input: 输入低分辨率imzML文件路径")
            print("  --output: 输出高分辨率imzML文件路径")
            print("  --model: 训练好的模型路径")
            print("  --ref_mz: 参考m/z数组文件路径")
            print("  --batch_size: 推理批次大小 (默认: 32)")
            print("  --device: 使用设备，可选 'cuda' 或 'cpu' (默认: cuda)")

    except Exception as e:
        error_msg = f"发生错误: {str(e)}"
        print(error_msg)
        import traceback

        # 始终落盘完整堆栈，避免 GUI 模式下错误信息被弹窗吞掉
        crash_log_path = os.path.join(os.path.dirname(__file__), "apply_superres_unet_crash.log")
        tb_text = traceback.format_exc()
        try:
            with open(crash_log_path, 'w', encoding='utf-8') as fh:
                fh.write(error_msg + "\n\n")
                fh.write(tb_text)
            print(f"错误堆栈已保存到: {crash_log_path}")
        except Exception as log_err:
            print(f"写入错误日志失败: {log_err}")
        
        # 如果在GUI模式下，显示错误对话框
        if len(sys.argv) == 1:
            try:
                root = Tk()
                root.withdraw()
                messagebox.showerror("错误", error_msg + f"\n\n详细堆栈见:\n{crash_log_path}")
                root.destroy()
            except:
                pass  # 如果显示错误对话框时也出错，就忽略

        traceback.print_exc()

if __name__ == "__main__":
    main()