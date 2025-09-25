# 添加环境变量设置，解决OpenMP错误
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
# 额外设置以确保兼容性
os.environ['OMP_NUM_THREADS'] = '1'  # 限制OpenMP线程数
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'  # 使用顺序线程层

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from skimage.util import view_as_windows
import gc
from pyimzml.ImzMLParser import ImzMLParser
from pyimzml.ImzMLWriter import ImzMLWriter
from models.unet import UNet, UNet_4x_Progressive
from data_utils.imzml_processing import load_imzml_to_cube
import sys
from tkinter import filedialog, Tk, messagebox, simpledialog
import importlib
from config import DOWNSAMPLE_FACTOR, NORM_STRATEGY, GLOBAL_SCALE_FACTOR, PATCH_SIZE_LR
import scipy.ndimage as ndi
from skimage.exposure import match_histograms
from skimage.filters import unsharp_mask  # 添加正确的unsharp_mask导入
from skimage.restoration import denoise_nl_means, estimate_sigma
import matplotlib.pyplot as plt  # 新增导入，用于绘制小提琴图

# --- 配置参数 ---
# DOWNSAMPLE_FACTOR = 2
# PATCH_SIZE_LR = 32
OVERLAP_FACTOR = 0.75  
STEP_LR = int(PATCH_SIZE_LR * (1 - OVERLAP_FACTOR))  # 步长更大，推理时更快

# 轻量计算期望patch数量（防后续潜在调用）
def calculate_expected_patches(h, w, patch_size, step, with_padding=False):
    if with_padding:
        rows = int(np.ceil(max(1, h) / max(1, step)))
        cols = int(np.ceil(max(1, w) / max(1, step)))
    else:
        rows = 0 if h < patch_size else (h - patch_size) // max(1, step) + 1
        cols = 0 if w < patch_size else (w - patch_size) // max(1, step) + 1
    total = max(0, rows * cols)
    return total, rows, cols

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
            
        print("请选择参考m/z数组文件(可选)...")
        args.ref_mz = filedialog.askopenfilename(title="选择参考m/z数组文件(可选，不选将自动从输入文件提取所有m/z)", 
                                               filetypes=[("NumPy数组", "*.npy")])
        if not args.ref_mz:
            print("未选择参考m/z数组文件，将从输入文件中提取所有m/z值")
            args.ref_mz = None  # 明确设置为None，后续代码将处理这种情况
            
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
        # 检查必要参数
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

def create_edge_weight_mask(sz):
    """创建 2D 边缘权重（hann 窗外积），用于平滑拼接边缘，返回 (sz, sz)"""
    if sz <= 1:
        return np.ones((sz, sz), dtype=np.float32)
    w1d = np.hanning(sz).astype(np.float32)
    mask = np.outer(w1d, w1d)
    # 保证中间最大为1
    if mask.max() > 0:
        mask = mask / mask.max()
    return mask

def reconstruct_from_patches(patches, original_shape, patch_size, step, mode='uniform'):
    """从patches重建完整图像，修复坐标偏移问题"""
    h, w = original_shape[:2]
    
    # 创建输出图像和权重图
    output = np.zeros((h, w), dtype=np.float32)
    weights = np.zeros((h, w), dtype=np.float32)
    
    # 根据所选模式创建权重掩码
    if mode == 'uniform':
        edge_weights = np.ones((patch_size, patch_size), dtype=np.float32)
    elif mode == 'gaussian':
        # 高斯权重窗口
        y, x = np.mgrid[0:patch_size, 0:patch_size]
        center = patch_size / 2
        sigma = patch_size / 4  # 增大sigma使高斯更平缓
        dist_x = ((x - center) ** 2) / (2 * sigma ** 2)
        dist_y = ((y - center) ** 2) / (2 * sigma ** 2)
        edge_weights = np.exp(-(dist_x + dist_y))
    else:  # 'advanced'模式（默认）
        # 使用改进的权重掩码
        edge_weights = create_edge_weight_mask(patch_size)
    
    # 计算期望的patches数量
    expected_patches, patch_rows, patch_cols = calculate_expected_patches(
        h, w, patch_size, step, with_padding=False
    )
    
    # 使用所有可用patches
    patch_idx = 0
    for i in range(patch_rows):
        for j in range(patch_cols):
            if patch_idx >= len(patches):
                break
                
            # 计算当前patch在输出图像上的位置
            y_start = i * step
            y_end = min(y_start + patch_size, h)
            x_start = j * step
            x_end = min(x_start + patch_size, w)
            
            # 跳过完全超出边界的patch
            if y_start >= h or x_start >= w:
                patch_idx += 1
                continue
                
            # 确定有效区域大小
            patch_y_range = y_end - y_start
            patch_x_range = x_end - x_start
            
            # 获取当前patch和相应的权重掩码
            current_patch = patches[patch_idx][:patch_y_range, :patch_x_range]
            current_weights = edge_weights[:patch_y_range, :patch_x_range]
            
            # 加权添加
            output[y_start:y_end, x_start:x_end] += current_patch * current_weights
            weights[y_start:y_end, x_start:x_end] += current_weights
            
            patch_idx += 1
        
        if patch_idx >= len(patches):
            break
    
    # 处理加权区域
    mask = weights > 1e-6
    if np.any(mask):  # 确保有有效的掩码点
        output[mask] /= weights[mask]
    
    # 进行额外的全局强度一致性检查
    # 这有助于减少可能的强度不连续性
    if mode == 'advanced':
        # 计算全局统计信息
        valid_mask = output > 0
        if np.any(valid_mask):
            mean_intensity = np.mean(output[valid_mask])
            std_intensity = np.std(output[valid_mask])
            
            # 检测并修正异常区域
            # 对于偏离均值太多的区域进行轻微调整
            high_outliers = (output > (mean_intensity + 2*std_intensity)) & valid_mask
            low_outliers = (output < (mean_intensity - 2*std_intensity)) & valid_mask
            
            if np.any(high_outliers):
                # 轻微降低异常高值
                adjustment = (output[high_outliers] - (mean_intensity + 2*std_intensity)) * 0.5
                output[high_outliers] -= adjustment
            
            if np.any(low_outliers):
                # 轻微提高异常低值
                adjustment = ((mean_intensity - 2*std_intensity) - output[low_outliers]) * 0.5
                output[low_outliers] += adjustment
    
    return output

def load_model(model_path, device):
    """加载U-Net模型，并自动读取训练配置参数（自适配UNet/UNet_4x_Progressive，带回退）。"""
    import warnings
    import torch.nn as nn

    # 新增：对齐与过滤权重键，解决历史检查点层索引不一致与形状不匹配问题
    def _align_and_filter_state_dict(model, sd):
        """
        返回与当前模型兼容的 state_dict:
          - 跳过 BN 统计（running_*、num_batches_tracked）
          - 修正 DoubleConv 第二组层的索引错位(.5 -> .4；.4.weight -> .3.weight)
          - 修正 upsample_block_2x_final 的部分层索引(4->3, 7->6)
          - 仅保留与当前模型形状一致的键
        """
        msd = model.state_dict()
        new_sd = {}
        moved = []
        dropped = []

        for k, v in sd.items():
            # 跳过 BN 统计
            if any(s in k for s in ('running_mean', 'running_var', 'num_batches_tracked')):
                dropped.append(k)
                continue

            # 1) 形状直接匹配则保留
            if k in msd and msd[k].shape == v.shape:
                new_sd[k] = v
                continue

            # 2) DoubleConv 兼容：.double_conv.5.* -> .double_conv.4.*
            k2 = None
            if '.double_conv.5.' in k:
                k2 = k.replace('.double_conv.5.', '.double_conv.4.')
                if k2 in msd and msd[k2].shape == v.shape:
                    new_sd[k2] = v
                    moved.append((k, k2))
                    continue
                else:
                    k2 = None  # 回退继续尝试其他规则

            # 3) DoubleConv 兼容：将旧检查点把第二个Conv权重放在 .4.weight 的情况映射到 .3.weight
            if k.endswith('.double_conv.4.weight'):
                k2 = k.replace('.double_conv.4.weight', '.double_conv.3.weight')
                if k2 in msd and msd[k2].shape == v.shape:
                    new_sd[k2] = v
                    moved.append((k, k2))
                    continue
                else:
                    k2 = None

            # 4) upsample_block_2x_final 索引回退（4->3, 7->6）
            if 'upsample_block_2x_final.' in k:
                parts = k.split('.')
                if len(parts) > 2 and parts[2].isdigit():
                    idx = int(parts[2])
                    if idx in (4, 7):
                        parts[2] = str(idx - 1)
                        k2 = '.'.join(parts)
                        if k2 in msd and msd[k2].shape == v.shape:
                            new_sd[k2] = v
                            moved.append((k, k2))
                            continue
                        else:
                            k2 = None

            # 5) 其他不匹配键丢弃
            dropped.append(k)

        print(f"权重对齐: 保留 {len(new_sd)}/{len(sd)} 个键，重映射 {len(moved)}，丢弃 {len(dropped)}（含不匹配与BN统计）")
        if moved:
            print("  映射示例（最多10条）:")
            for a, b in moved[:10]:
                print(f"    {a} -> {b}")
        return new_sd

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model_info = torch.load(model_path, map_location=device)
            if isinstance(model_info, dict) and 'state_dict' in model_info:
                state_dict = model_info['state_dict']
                config = model_info.get('config', {k: v for k, v in model_info.items() if k != 'state_dict'})
            else:
                state_dict = model_info if isinstance(model_info, dict) else model_info
                config = {}

            norm_strategy = config.get('norm_strategy', NORM_STRATEGY)
            global_scale_factor = config.get('global_scale_factor', GLOBAL_SCALE_FACTOR)
            sr_factor = int(config.get('sr_factor', DOWNSAMPLE_FACTOR))
            patch_size_lr = config.get('patch_size_lr', PATCH_SIZE_LR)
            patch_size_hr = config.get('patch_size_hr', PATCH_SIZE_LR * sr_factor)
            downsample_method = config.get('downsample_method', 'skip')
            loss_type = config.get('loss_type', 'l1')
            model_config = config.get('model_config', {})
            uses_groupnorm = model_config.get('uses_groupnorm', True)
            stable_for_small_batch = model_config.get('stable_for_small_batch', True)

            # 新增：读取/推断 dropout_rate，并用于构建模型，避免层索引错位
            sd_keys = list(state_dict.keys()) if isinstance(state_dict, dict) else []
            dropout_rate = model_config.get('dropout_rate', config.get('dropout_rate', 0.0))
            if ('dropout_rate' not in model_config) and ('dropout_rate' not in config):
                # 简单启发式：出现 .double_conv.5. 往往意味着训练时启用了dropout（层索引被后移）
                if any('.double_conv.5.' in k for k in sd_keys):
                    dropout_rate = 0.1  # 合理缺省

            print(f"检测到训练配置:")
            print(f"  - 归一化策略: {norm_strategy}")
            print(f"  - 全局缩放因子: {global_scale_factor}")
            print(f"  - 超分辨率因子: {sr_factor}")
            print(f"  - LR Patch大小: {patch_size_lr}")
            print(f"  - HR Patch大小: {patch_size_hr}")
            print(f"  - 下采样方法: {downsample_method}")
            print(f"  - 使用GroupNorm: {uses_groupnorm}")
            print(f"  - 小batch优化: {stable_for_small_batch}")
            if 'epoch' in config: print(f"  - 训练轮次: {config['epoch']}")
            if 'val_loss' in config: print(f"  - 验证损失: {config['val_loss']:.6f}")
            if 'loss_type' in config: print(f"  - 损失类型: {loss_type}")
            if 'batch_size' in config: print(f"  - 训练batch size: {config['batch_size']}")
            print(f"  - Dropout率: {dropout_rate}")

            count_progressive = sum(k.startswith('upsample_block_2x_final') for k in sd_keys)
            count_final_up = sum(k.startswith('final_upconv') for k in sd_keys)
            prefer_progressive = count_progressive > count_final_up

            def build_model(progressive: bool):
                if progressive:
                    print("选择模型: UNet_4x_Progressive")
                    m = UNet_4x_Progressive(n_channels_in=1, n_channels_out=1, dropout_rate=dropout_rate)
                else:
                    print("选择模型: UNet")
                    m = UNet(n_channels_in=1, n_channels_out=1, upscale_factor=sr_factor, dropout_rate=dropout_rate)
                # 如权重中无注意力相关键，则禁用对应模块，避免缺失键
                if not any(k.startswith('non_local.') for k in sd_keys) and hasattr(m, 'non_local'):
                    m.non_local = nn.Identity()
                if not any(k.startswith('global_context.') for k in sd_keys) and hasattr(m, 'global_context'):
                    m.global_context = nn.Identity()
                return m

            model = build_model(prefer_progressive)
            model.to(device); model.eval()

            # 先尝试严格加载（若dropout匹配，通常可直接成功）
            try:
                model.load_state_dict(state_dict, strict=True)
                print("✓ 模型权重加载成功 (strict=True)")
            except RuntimeError as e:
                print(f"严格加载失败: {e}")
                # 如果架构不匹配，尝试切换一次
                switched = False
                if prefer_progressive and count_final_up > 0:
                    print("检测到final_upconv权重，切换为UNet重试...")
                    model = build_model(False); model.to(device); model.eval()
                    switched = True
                elif (not prefer_progressive) and count_progressive > 0:
                    print("检测到upsample_block_2x_final权重，切换为UNet_4x_Progressive重试...")
                    model = build_model(True); model.to(device); model.eval()
                    switched = True
                if switched:
                    try:
                        model.load_state_dict(state_dict, strict=True)
                        print("✓ 切换后权重加载成功 (strict=True)")
                    except RuntimeError as e2:
                        print(f"切换后严格加载仍失败: {e2}，尝试执行兼容性对齐并以 strict=False 加载")
                        # 关键修复：对齐并过滤权重键，避免 strict=False 下尺寸不匹配报错
                        filtered_sd = _align_and_filter_state_dict(model, state_dict)
                        inc = model.load_state_dict(filtered_sd, strict=False)
                        print(f"✓ 模型权重兼容性加载成功 (strict=False)")
                        print(f"  - 缺失权重键: {len(inc.missing_keys)}")
                        print(f"  - 意外权重键: {len(inc.unexpected_keys)}")
                else:
                    print("尝试执行兼容性对齐并以 strict=False 加载...")
                    filtered_sd = _align_and_filter_state_dict(model, state_dict)
                    inc = model.load_state_dict(filtered_sd, strict=False)
                    print(f"✓ 模型权重兼容性加载成功 (strict=False)")
                    print(f"  - 缺失权重键: {len(inc.missing_keys)}")
                    print(f"  - 意外权重键: {len(inc.unexpected_keys)}")

            model.to(device); model.eval()

            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"模型参数统计: 总计 {total_params:,}, 可训练 {trainable_params:,}")

            return model, norm_strategy, global_scale_factor, (4 if isinstance(model, UNet_4x_Progressive) else sr_factor), downsample_method
        except Exception as e:
            print(f"加载模型时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, NORM_STRATEGY, GLOBAL_SCALE_FACTOR, DOWNSAMPLE_FACTOR, 'skip'

# 新增：验证Dropout在推理阶段是否被禁用（eval模式下应禁用）
def verify_dropout_status(model):
    import torch.nn as nn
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

def apply_model_to_image(model, lr_cube, patch_size, step, batch_size, device,
                         downsample_method='skip',
                         downsample_factor=None,
                         norm_strategy=None,
                         global_scale_factor=None):
    """应用模型到整个LR图像，支持不同的下采样方法 (修正版)
    
    参数:
      - model: 训练好的超分辨率模型
      - lr_cube: 低分辨率数据立方体 (height, width, channels)
      - patch_size: 处理的patch大小 (未使用，但保留兼容)
      - step: 滑动窗口步长 (未使用，但保留兼容)
      - batch_size: 批量处理大小 (未使用，但保留兼容)
      - device: 计算设备
      - downsample_method: 下采样方法
      - downsample_factor: 超分辨率因子
      - norm_strategy: 归一化策略
      - global_scale_factor: 全局缩放因子
    
    返回:
      - hr_cube: 高分辨率数据立方体
    """
    # 设置默认值
    if downsample_factor is None:
        downsample_factor = DOWNSAMPLE_FACTOR
    if norm_strategy is None:
        norm_strategy = NORM_STRATEGY
    if global_scale_factor is None:
        global_scale_factor = GLOBAL_SCALE_FACTOR
        
    # 更新模型的超分辨率因子（如果支持动态更新）
    if hasattr(model, "update_sr_factor"):
        current_factor = getattr(model, 'sr_factor', None)
        if current_factor != downsample_factor:
            print(f"更新推理模型SR因子: {current_factor} -> {downsample_factor}")
            model.update_sr_factor(downsample_factor)
            # 确保模型在正确设备上
            model.to(device)
            model.eval()  # 确保推理模式

    h_orig, w_orig, c = lr_cube.shape
    
    pad_h = (downsample_factor - (h_orig % downsample_factor)) % downsample_factor
    pad_w = (downsample_factor - (w_orig % downsample_factor)) % downsample_factor

    padded_lr_cube = np.pad(lr_cube, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant', constant_values=0)
    
    h_padded, w_padded, _ = padded_lr_cube.shape
    hr_h_padded, hr_w_padded = h_padded * downsample_factor, w_padded * downsample_factor
    hr_cube = np.zeros((hr_h_padded, hr_w_padded, c), dtype=np.float32)
    
    # 添加内存监控
    if torch.cuda.is_available():
        print(f"GPU内存使用: {torch.cuda.memory_allocated(device) / 1024**3:.2f} GB")

    # 首次扫描计算全局信号统计
    print("首次扫描计算信号统计...")
    global_lr_max = np.max(lr_cube)
    expected_hr_max = global_lr_max * 1.5
    print(f"全局LR统计: 最大值 = {global_lr_max:.2f}")
    print(f"预期HR最大值范围: {expected_hr_max:.2f}")

    for channel_idx in tqdm(range(c), desc="处理m/z通道"):
        channel_image = padded_lr_cube[:, :, channel_idx]
        
        # 只处理含有数据的通道
        if np.max(channel_image) > 1e-6:
            h_img, w_img = channel_image.shape
            
            # 转为张量 (1,1,H,W)
            input_tensor = torch.from_numpy(channel_image.astype(np.float32)).unsqueeze(0).unsqueeze(0)
            
            min_val, max_val = torch.min(input_tensor), torch.max(input_tensor)
            mean_val = torch.mean(input_tensor)
            std_val = torch.std(input_tensor).clamp_min(1e-8)

            # 根据不同的归一化策略进行处理
            if norm_strategy == 'standardize':
                # 标准化归一化
                input_tensor = (input_tensor - mean_val) / std_val
            elif norm_strategy == 'patch':
                # 基于patch的归一化
                if max_val > min_val:
                    input_tensor = (input_tensor - min_val) / (max_val - min_val + 1e-8)
                else:
                    input_tensor = torch.zeros_like(input_tensor)
            elif norm_strategy == 'patch_zscore':
                # 基于patch的Z-score归一化
                input_tensor = (input_tensor - mean_val) / std_val
            elif norm_strategy == 'patch_minmax':
                # 基于patch的min-max归一化
                if max_val > min_val:
                    input_tensor = (input_tensor - min_val) / (max_val - min_val + 1e-8)
                else:
                    input_tensor = torch.zeros_like(input_tensor)
            elif norm_strategy == 'absolute':
                # 绝对强度模式
                if torch.isnan(input_tensor).any() or torch.isinf(input_tensor).any():
                    input_tensor = torch.nan_to_num(input_tensor, nan=0.0, posinf=input_tensor.max(), neginf=0.0)
                if global_scale_factor is not None:
                    input_tensor = input_tensor * global_scale_factor
            elif norm_strategy == 'joint_scale':
                # 联合缩放
                if max_val > min_val:
                    input_tensor = (input_tensor - min_val) / (max_val - min_val + 1e-8)
                else:
                    input_tensor = torch.zeros_like(input_tensor)
            elif norm_strategy == 'log+absolute':
                # 对数+绝对强度
                input_tensor = torch.log1p(input_tensor + 1e-8)
                if torch.isnan(input_tensor).any() or torch.isinf(input_tensor).any():
                    input_tensor = torch.nan_to_num(input_tensor, nan=0.0, posinf=input_tensor.max(), neginf=0.0)
                if global_scale_factor is not None:
                    input_tensor = input_tensor * global_scale_factor
            elif norm_strategy == 'log+batch':
                # 对数+批次归一化
                input_tensor = torch.log1p(input_tensor + 1e-8)
                log_min_val, log_max_val = torch.min(input_tensor), torch.max(input_tensor)
                if log_max_val > log_min_val:
                    input_tensor = (input_tensor - log_min_val) / (log_max_val - log_min_val + 1e-8)
                else:
                    input_tensor = torch.zeros_like(input_tensor)
            
            # 推理：直接输入整张 pad 后的图像
            with torch.no_grad():
                input_tensor = input_tensor.to(device)
                output = model(input_tensor)
                sr_image = output.cpu().numpy().squeeze()
            
            # --- 反归一化 --- (集中所有策略的反归一化逻辑)
            if norm_strategy == 'standardize':
                sr_image = sr_image * std_val.item() + mean_val.item()
            elif norm_strategy in ['patch', 'patch_zscore', 'patch_minmax', 'joint_scale']:
                if max_val > min_val:
                    sr_image = sr_image * (max_val.item() - min_val.item()) + min_val.item()
            elif norm_strategy == 'absolute':
                if global_scale_factor is not None and global_scale_factor != 1.0:
                    sr_image = sr_image / global_scale_factor
            elif norm_strategy == 'log+absolute':
                if global_scale_factor is not None and global_scale_factor != 1.0:
                    sr_image = sr_image / global_scale_factor
                sr_image = np.expm1(sr_image)
                sr_image = np.clip(sr_image, 0, 1e8)
                sr_image = np.nan_to_num(sr_image, nan=0.0, posinf=1e8, neginf=0.0)
            elif norm_strategy == 'log+batch':
                if log_max_val > log_min_val:
                    sr_image = sr_image * (log_max_val.item() - log_min_val.item()) + log_min_val.item()
                sr_image = np.expm1(sr_image)
                sr_image = np.clip(sr_image, 0, 1e8)
                sr_image = np.nan_to_num(sr_image, nan=0.0, posinf=1e8, neginf=0.0)
            
            sr_image = np.maximum(sr_image, 0)
            
            # =================================================================
            # ========== 最终优化步骤：后处理智能去噪 ==========
            # =================================================================
            # 仅在图像包含有效信号时应用去噪
            if np.any(sr_image):
                # 1. 自动估计图像中的噪声标准差
                sigma_est = np.mean(estimate_sigma(sr_image, channel_axis=None))
                
                # 2. 应用非局部均值去噪
                # h 参数控制去噪强度，与噪声水平相关
                sr_image = denoise_nl_means(
                    sr_image.astype(np.float32), 
                    h=1.0 * sigma_est,  # h=1.0*sigma_est 是一个很好的起点
                    fast_mode=True,
                    patch_size=5,       # 搜索窗口大小
                    patch_distance=6    # 搜索区域
                )
            
            # 直接赋值到 hr_cube
            hr_cube[:, :, channel_idx] = sr_image
            
            # 清理内存
            del input_tensor, output, sr_image
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
    
    hr_cube = hr_cube[0:h_orig * downsample_factor, 0:w_orig * downsample_factor, :]
    
    try:
        coords = top_pixel_locations(hr_cube, N=50)
        print("\n诊断: top-50 明亮像素 (hr) 与对应 lr 简要对比：")
        for (r, c) in coords:
            lr_r = r // downsample_factor
            lr_c = c // downsample_factor
            # 边界检查
            lr_r = min(lr_r, lr_cube.shape[0]-1)
            lr_c = min(lr_c, lr_cube.shape[1]-1)
            hr_val = hr_cube[r, c, :].max()
            lr_val = lr_cube[lr_r, lr_c, :].max()
            ratio = hr_val / (lr_val + 1e-12)
            if ratio > 1.5:   # 若 HR 明显放大
                flag = "↑放大"
            else:
                flag = ""
            print(f" HR({r},{c}) max={hr_val:.2f}  <-- LR({lr_r},{lr_c}) max={lr_val:.2f}  ratio={ratio:.2f} {flag}")
    except Exception as e:
        print("诊断 top_pixel 失败：", e)
                
    print(f"HR数据全局最大强度: {np.max(hr_cube):.2f}")
    return hr_cube

def save_imzml(hr_cube, reference_mzs, output_path, original_imzml_path, scale_factor=DOWNSAMPLE_FACTOR):
    h, w, c = hr_cube.shape
    print(f"保存imzML文件，图像大小: {h}x{w}，通道数: {c}")
    
    # 从原始文件中获取坐标系统信息
    parser = ImzMLParser(original_imzml_path)
    all_coords = np.array(parser.coordinates)
    
    # 计算最小坐标（假设步长为1）
    min_x = int(np.min(all_coords[:, 0]))
    min_y = int(np.min(all_coords[:, 1]))

    with ImzMLWriter(output_path, mz_dtype=np.float64, intensity_dtype=np.float32, mode="processed") as writer:
        for y_idx in tqdm(range(h), desc="保存imzML (行)"):
            for x_idx in range(w):
                # 直接使用整数坐标，考虑缩放因子
                imzml_x = min_x + x_idx
                imzml_y = min_y + y_idx
                
                pixel_data = hr_cube[y_idx, x_idx, :]
                non_zero_indices = np.where(pixel_data > 1e-4)[0]
                
                if len(non_zero_indices) > 0:
                    mzs = reference_mzs[non_zero_indices].astype(np.float64)
                    ints = pixel_data[non_zero_indices].astype(np.float32)
                    writer.addSpectrum(mzs, ints, (imzml_x, imzml_y, 1))
                else:
                    writer.addSpectrum(
                        np.array([reference_mzs[0]], dtype=np.float64),
                        np.array([1e-6], dtype=np.float32),
                        (imzml_x, imzml_y, 1)
                    )
    
    print(f"坐标系统映射:")
    print(f"  HR像素(0,0) -> 坐标({min_x}, {min_y})")
    print(f"  HR像素({w-1},{h-1}) -> 坐标({min_x + w-1}, {min_y + h-1})")

def _box_filter_numpy(img, k=11):
    """用零填充做 k x k 的均值滤波。优先用 scipy，否则用 numpy 实现。"""
    try:
        from scipy.signal import convolve2d
        kernel = np.ones((k, k), dtype=np.float64) / (k * k)
        # mode='same' + boundary='fill', fillvalue=0 对应 zero padding
        return convolve2d(img, kernel, mode='same', boundary='fill', fillvalue=0)
    except Exception:
        try:
            from scipy.ndimage import uniform_filter
            # uniform_filter 的 mode='constant', cval=0 类似 zero padding
            return uniform_filter(img, size=k, mode='constant', cval=0.0)
        except Exception:
            # 最后退回到一个直接（较慢）但可靠的 numpy 实现（零填充 + 累积和加速）
            pad = k // 2
            img_p = np.pad(img, pad, mode='constant', constant_values=0.0)
            # integral image
            S = img_p.cumsum(axis=0).cumsum(axis=1)
            H, W = img.shape
            # bottom-right corners
            br = S[k - 1: k - 1 + H, k - 1: k - 1 + W]
            # top-right
            tr = np.zeros_like(br)
            if pad - 1 >= 0:
                tr = S[0: H, k - 1: k - 1 + W]
            # bottom-left
            bl = np.zeros_like(br)
            if pad - 1 >= 0:
                bl = S[k - 1: k - 1 + H, 0: W]
            # top-left
            tl = np.zeros_like(br)
            # compute using safe indexing:
            # sum = br - top - left + topleft, but easier compute directly using indices:
            # We'll compute via loop-safe vectorized slices:
            A = S
            # indices for fast computation:
            i1 = np.arange(k - 1, k - 1 + H)[:, None]
            j1 = np.arange(k - 1, k - 1 + W)[None, :]
            i0 = i1 - k
            j0 = j1 - k
            # clamp indices (if <0 treat as 0)
            i0_cl = np.clip(i0, -1, A.shape[0] - 1)
            j0_cl = np.clip(j0, -1, A.shape[1] - 1)
            # helper to read S with -1 => 0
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
    """
    计算图像质量评估指标: PSNR, SSIM, MAE, MSE
    修改：
      - PSNR/MSE/MAE 基于原始强度（clip prediction 后），反映绝对误差
      - SSIM 基于归一化，专注结构
      - 爆炸阈值调整到 1.5x orig_max
      - 添加爆炸点比例日志
    """
    original = np.asarray(original, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if original.shape != prediction.shape:
        raise ValueError("original 和 prediction 的形状必须相同")

    orig_max = float(np.max(original)) if np.max(original) > 0 else 1.0
    pred_max = float(np.max(prediction)) if np.max(prediction) > 0 else 1.0

    # Clip prediction 到合理范围（避免爆炸影响绝对指标）
    prediction_clipped = np.clip(prediction, 0, orig_max * 1.5)

    # 归一化用于 SSIM
    orig_norm = original / (orig_max + 1e-12)
    pred_norm = prediction_clipped / (orig_max + 1e-12)  # 用 orig_max 统一归一化，避免 scale 差异

    if mask is None:
        mask = (original > 0) | (prediction > 0)
    mask = np.asarray(mask, dtype=bool)

    # 爆炸 mask（> orig_max * 1.5）
    explosion_mask = prediction > (orig_max * 1.5)
    explosion_ratio = np.sum(explosion_mask) / np.sum(mask) if np.sum(mask) > 0 else 0.0
    # print(f"通道爆炸点比例: {explosion_ratio:.4f}")
    mask = mask & (~explosion_mask)

    if not np.any(mask):
        return {'psnr': 0.0, 'ssim': 0.0, 'mae': float('inf'), 'mse': float('inf')}

    # MSE/MAE/PSNR 用 clipped 原始值
    orig_valid = original[mask]
    pred_valid = prediction_clipped[mask]
    mse = np.mean((orig_valid - pred_valid) ** 2)
    mae = np.mean(np.abs(orig_valid - pred_valid))
    max_val = orig_max  # 用 orig_max 统一
    psnr = 20 * np.log10(max_val) - 10 * np.log10(mse) if mse > 0 else float('inf')

    # SSIM 用 norm 值
    ssim_value = None
    try:
        import torch
        import torch.nn.functional as F
        a = torch.from_numpy(pred_norm).unsqueeze(0).unsqueeze(0).float()
        b = torch.from_numpy(orig_norm).unsqueeze(0).unsqueeze(0).float()
        C1 = (0.01 * 1) ** 2
        C2 = (0.03 * 1) ** 2

        mu_x = F.avg_pool2d(a, kernel_size=11, stride=1, padding=5)
        mu_y = F.avg_pool2d(b, kernel_size=11, stride=1, padding=5)

        mu_x_sq = mu_x * mu_x
        mu_y_sq = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x_sq = F.avg_pool2d(a * a, kernel_size=11, stride=1, padding=5) - mu_x_sq
        sigma_y_sq = F.avg_pool2d(b * b, kernel_size=11, stride=1, padding=5) - mu_y_sq
        sigma_xy = F.avg_pool2d(a * b, kernel_size=11, stride=1, padding=5) - mu_xy

        ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))
        ssim_map_np = ssim_map.squeeze().cpu().numpy()
        ssim_value = float(np.mean(ssim_map_np[mask]))
    except Exception:
        try:
            # numpy/scipy 路径，使用已归纳的 pred_norm / orig_norm
            mu_x = _box_filter_numpy(pred_norm, k=11)
            mu_y = _box_filter_numpy(orig_norm, k=11)

            mu_x_sq = mu_x * mu_x
            mu_y_sq = mu_y * mu_y
            mu_xy = mu_x * mu_y

            sigma_x_sq = _box_filter_numpy(pred_norm * pred_norm, k=11) - mu_x_sq
            sigma_y_sq = _box_filter_numpy(orig_norm * orig_norm, k=11) - mu_y_sq
            sigma_xy = _box_filter_numpy(pred_norm * orig_norm, k=11) - mu_xy

            C1 = (0.01 * 1) ** 2
            C2 = (0.03 * 1) ** 2

            numerator = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
            denominator = (mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2)
            with np.errstate(divide='ignore', invalid='ignore'):
                ssim_map = np.where(denominator == 0, 0.0, numerator / denominator)

            ssim_value = float(np.mean(ssim_map[mask]))
        except Exception:
            try:
                from skimage.metrics import structural_similarity as ssim_func
                ssim_value = float(ssim_func(orig_norm, pred_norm, data_range=1.0, channel_axis=None))
            except Exception:
                ssim_value = 0.0

    return {
        'psnr': psnr,
        'ssim': ssim_value,
        'mae': mae,
        'mse': mse
    }

def calculate_image_entropy(image, bins=256):
    """
    计算图像的熵值，作为结构复杂性的度量
    
    Args:
        image: 2D图像数组
        bins: 直方图的箱数
        
    Returns:
        熵值 (标量)
    """
    # 将图像归一化到[0,1]区间
    image = np.asarray(image)
    if np.max(image) - np.min(image) > 0:
        norm_image = (image - np.min(image)) / (np.max(image) - np.min(image))
    else:
        return 0.0  # 无变化的图像熵为0
    
    # 计算图像直方图
    hist, _ = np.histogram(norm_image, bins=bins, range=(0, 1), density=True)
    
    # 计算熵
    hist = hist[hist > 0]  # 只考虑非零概率
    entropy = -np.sum(hist * np.log2(hist))
    
    return entropy

def evaluate_hr_cube(hr_cube, original_hr_cube=None, calc_high_quality=True):
    """
    评估HR图像立方体质量，如果提供了原始HR，则与之比较。
    calc_high_quality: 是否计算高质量通道相关内容
    """
    # 如果未提供原始HR进行比较，仅返回基本统计信息
    if original_hr_cube is None:
        # 计算基本统计量
        non_zero = hr_cube[hr_cube > 0]
        stats = {
            'min': hr_cube.min(),
            'max': hr_cube.max(),
            'mean': hr_cube.mean(),
            'median': np.median(hr_cube),
            'non_zero_mean': non_zero.mean() if len(non_zero) > 0 else 0,
            'non_zero_count': len(non_zero),
            'total_elements': hr_cube.size,
            'non_zero_ratio': len(non_zero) / hr_cube.size
        }
        return {'type': 'stats_only', 'stats': stats}
    
    # 确保维度匹配
    h, w, c = hr_cube.shape
    orig_h, orig_w, orig_c = original_hr_cube.shape
    
    if h != orig_h or w != orig_w or c != orig_c:
        print(f"警告：HR维度({h}x{w}x{c})与原始HR维度({orig_h}x{orig_w}x{orig_c})不匹配")
        # 裁剪到较小的尺寸
        min_h = min(h, orig_h)
        min_w = min(w, orig_w)
        min_c = min(c, orig_c)
        hr_cube = hr_cube[:min_h, :min_w, :min_c]
        original_hr_cube = original_hr_cube[:min_h, :min_w, :min_c]
    
    h, w, c = hr_cube.shape  # 更新尺寸（可能已裁剪）
    
    channel_metrics = []
    high_quality_metrics = []
    hr_entropies = []
    hr_entropy_threshold = None
    high_quality_hr_indices = set()
    high_quality_valid = 0
    high_quality_avg = {'psnr': 0, 'ssim': 0, 'mae': 0, 'mse': 0}

    if calc_high_quality:
        print("计算通道熵值以筛选高质量通道...")
        for i in tqdm(range(c), desc="计算通道熵"):
            entropy = calculate_image_entropy(original_hr_cube[:, :, i])
            hr_entropies.append(entropy)
        hr_entropy_threshold = np.percentile(hr_entropies, 50)
        high_quality_hr_indices = {i for i, e in enumerate(hr_entropies) if e > hr_entropy_threshold}
        print(f"熵阈值: {hr_entropy_threshold:.4f}, 高质量通道数: {len(high_quality_hr_indices)}/{c}")

    for i in tqdm(range(c), desc="评估通道"):
        hr_channel = hr_cube[:, :, i]
        orig_channel = original_hr_cube[:, :, i]
        mask = (hr_channel > 0) | (orig_channel > 0)
        if np.any(mask):
            metrics = calculate_metrics(orig_channel, hr_channel, mask)
            if calc_high_quality:
                is_high_quality = i in high_quality_hr_indices
                metrics['is_high_quality'] = is_high_quality
                metrics['entropy'] = hr_entropies[i]
                if is_high_quality:
                    high_quality_metrics.append(metrics)
            channel_metrics.append(metrics)
        else:
            metrics = {'psnr': 0, 'ssim': 0, 'mae': 0, 'mse': 0}
            if calc_high_quality:
                metrics['is_high_quality'] = False
                metrics['entropy'] = 0
            channel_metrics.append(metrics)

    # 计算所有通道的平均指标
    valid_channels = 0
    avg_metrics = {'psnr': 0, 'ssim': 0, 'mae': 0, 'mse': 0}
    for metrics in channel_metrics:
        if metrics['psnr'] > 0:
            for key in avg_metrics:
                avg_metrics[key] += metrics[key]
            valid_channels += 1
    if valid_channels > 0:
        for key in avg_metrics:
            avg_metrics[key] /= valid_channels

    if calc_high_quality:
        for metrics in high_quality_metrics:
            if metrics['psnr'] > 0:
                for key in high_quality_avg:
                    high_quality_avg[key] += metrics[key]
                high_quality_valid += 1
        if high_quality_valid > 0:
            for key in high_quality_avg:
                high_quality_avg[key] /= high_quality_valid

        return {
            'type': 'full_comparison',
            'average_metrics': avg_metrics,
            'high_quality_metrics': high_quality_avg,
            'channel_metrics': channel_metrics,
            'valid_channels': valid_channels,
            'total_channels': c,
            'high_quality_channels': high_quality_valid,
            'entropy_threshold': hr_entropy_threshold,
            'hr_entropies': hr_entropies
        }
    else:
        return {
            'type': 'full_comparison',
            'average_metrics': avg_metrics,
            'channel_metrics': channel_metrics,
            'valid_channels': valid_channels,
            'total_channels': c
        }

def plot_channel_metrics(channel_metrics, output_path, show_high_quality=True):
    """
    绘制每个通道的评估指标小提琴图，并保存为PNG文件。
    show_high_quality: 是否区分高质量通道和普通通道
    """
    import numpy as np
    import matplotlib.pyplot as plt

    if show_high_quality:
        # 区分高质量通道和普通通道
        psnr_high = [m['psnr'] for m in channel_metrics if m.get('is_high_quality', False) and m['psnr'] > 0]
        psnr_normal = [m['psnr'] for m in channel_metrics if not m.get('is_high_quality', False) and m['psnr'] > 0]
        
        ssim_high = [m['ssim'] for m in channel_metrics if m.get('is_high_quality', False) and m['ssim'] is not None and m['ssim'] > 0]
        ssim_normal = [m['ssim'] for m in channel_metrics if not m.get('is_high_quality', False) and m['ssim'] is not None and m['ssim'] > 0]
        
        mae_high = [m['mae'] for m in channel_metrics if m.get('is_high_quality', False) and m['mae'] < float('inf')]
        mae_normal = [m['mae'] for m in channel_metrics if not m.get('is_high_quality', False) and m['mae'] < float('inf')]
        
        mse_high = [m['mse'] for m in channel_metrics if m.get('is_high_quality', False) and m['mse'] < float('inf')]
        mse_normal = [m['mse'] for m in channel_metrics if not m.get('is_high_quality', False) and m['mse'] < float('inf')]
        
        # 提取熵值（如果存在）
        entropies = [m.get('entropy', 0) for m in channel_metrics]
        
        # 创建子图 (2x3)，添加熵分布图
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Channel Metrics Distribution', fontsize=16)
        
        # PSNR小提琴图
        ax = axes[0, 0]
        vplt = ax.violinplot([psnr_high, psnr_normal], showmeans=True, showmedians=True)
        # 设置高质量通道小提琴图为蓝色，普通通道为灰色
        if len(vplt['bodies']) >= 2:
            vplt['bodies'][0].set_facecolor('royalblue')
            vplt['bodies'][1].set_facecolor('lightgray')
        ax.set_title('PSNR (dB)')
        ax.set_ylabel('PSNR')
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['High Quality', 'Normal'])
        ax.grid(True, alpha=0.3)
        if psnr_high:
            ax.text(0.05, 0.95, f'Avg: {np.mean(psnr_high):.2f}dB', 
                    transform=ax.transAxes, fontsize=10, va='top')
        
        # SSIM小提琴图
        ax = axes[0, 1]
        vplt = ax.violinplot([ssim_high, ssim_normal], showmeans=True, showmedians=True)
        # 设置高质量通道小提琴图为蓝色，普通通道为灰色
        if len(vplt['bodies']) >= 2:
            vplt['bodies'][0].set_facecolor('royalblue')
            vplt['bodies'][1].set_facecolor('lightgray')
        ax.set_title('SSIM')
        ax.set_ylabel('SSIM')
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['High Quality', 'Normal'])
        ax.grid(True, alpha=0.3)
        if ssim_high:
            ax.text(0.05, 0.95, f'Avg: {np.mean(ssim_high):.4f}', 
                    transform=ax.transAxes, fontsize=10, va='top')
        
        # MAE小提琴图
        ax = axes[1, 0]
        vplt = ax.violinplot([mae_high, mae_normal], showmeans=True, showmedians=True)
        # 设置高质量通道小提琴图为蓝色，普通通道为灰色
        if len(vplt['bodies']) >= 2:
            vplt['bodies'][0].set_facecolor('royalblue')
            vplt['bodies'][1].set_facecolor('lightgray')
        ax.set_title('MAE')
        ax.set_ylabel('MAE')
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['High Quality', 'Normal'])
        ax.grid(True, alpha=0.3)
        if mae_high:
            ax.text(0.05, 0.95, f'Avg: {np.mean(mae_high):.6f}', 
                    transform=ax.transAxes, fontsize=10, va='top')
        
        # MSE小提琴图
        ax = axes[1, 1]
        vplt = ax.violinplot([mse_high, mse_normal], showmeans=True, showmedians=True)
        # 设置高质量通道小提琴图为蓝色，普通通道为灰色
        if len(vplt['bodies']) >= 2:
            vplt['bodies'][0].set_facecolor('royalblue')
            vplt['bodies'][1].set_facecolor('lightgray')
        ax.set_title('MSE')
        ax.set_ylabel('MSE')
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['High Quality', 'Normal'])
        ax.grid(True, alpha=0.3)
        if mse_high:
            ax.text(0.05, 0.95, f'Avg: {np.mean(mse_high):.6f}', 
                    transform=ax.transAxes, fontsize=10, va='top')
        
        # 熵分布直方图
        ax = axes[1, 2]
        if entropies and any(entropies):
            ax.hist(entropies, bins=30, color='green', alpha=0.7)
            ax.axvline(x=np.median(entropies), color='red', linestyle='--', label='Threshold (Median)')
            ax.set_title('Channel Entropy')
            ax.set_xlabel('Entropy')
            ax.set_ylabel('Count')
            ax.legend()
            ax.grid(True, alpha=0.3)
        else:
            ax.axis('off')
            ax.set_title('')

        # 熵与PSNR散点图
        ax = axes[0, 2]
        if entropy_valid and psnr_valid and len(entropy_valid) == len(psnr_valid) and any(entropy_valid):
            ax.scatter(entropy_valid, psnr_valid, color='blue', alpha=0.6, label='All')
            ax.set_title('Entropy vs PSNR')
            ax.set_xlabel('Entropy')
            ax.set_ylabel('PSNR (dB)')
            ax.grid(True, alpha=0.3)
            ax.legend()
        else:
            ax.axis('off')
            ax.set_title('')

        plt.tight_layout()
        
        # 保存图表
        plot_path = output_path.replace('.imzML', '_channel_metrics.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"通道指标分析图已保存到: {plot_path}")
        print(f"  - 高质量PSNR通道数: {len(psnr_high)}, 平均PSNR: {np.mean(psnr_high) if psnr_high else 0:.2f}dB")
        print(f"  - 普通PSNR通道数: {len(psnr_normal)}")
        print(f"  - 高质量SSIM通道数: {len(ssim_high)}, 平均SSIM: {np.mean(ssim_high) if ssim_high else 0:.4f}")
        print(f"  - 普通SSIM通道数: {len(ssim_normal)}")
    else:
        # 只绘制全部通道，不区分高质量
        psnr_all = [m['psnr'] for m in channel_metrics if m['psnr'] > 0]
        ssim_all = [m['ssim'] for m in channel_metrics if m['ssim'] is not None and m['ssim'] > 0]
        mae_all = [m['mae'] for m in channel_metrics if m['mae'] < float('inf')]
        mse_all = [m['mse'] for m in channel_metrics if m['mse'] < float('inf')]
        entropies = [m.get('entropy', 0) for m in channel_metrics if 'entropy' in m]
        valid_indices = [i for i, m in enumerate(channel_metrics) if m['psnr'] > 0]
        entropy_valid = [entropies[i] for i in range(len(valid_indices))] if entropies and len(entropies) >= len(valid_indices) else []
        psnr_valid = [psnr_all[i] for i in range(len(valid_indices))] if psnr_all and len(psnr_all) >= len(valid_indices) else []

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Channel Metrics Distribution', fontsize=16)

        # PSNR
        ax = axes[0, 0]
        vplt = ax.violinplot([psnr_all], showmeans=True, showmedians=True)
        ax.set_title('PSNR (dB)')
        ax.set_ylabel('PSNR')
        ax.set_xticks([1])
        ax.set_xticklabels(['All'])
        ax.grid(True, alpha=0.3)
        if psnr_all:
            ax.text(0.05, 0.95, f'Avg: {np.mean(psnr_all):.2f}dB', transform=ax.transAxes, fontsize=10, va='top')

        # SSIM
        ax = axes[0, 1]
        vplt = ax.violinplot([ssim_all], showmeans=True, showmedians=True)
        ax.set_title('SSIM')
        ax.set_ylabel('SSIM')
        ax.set_xticks([1])
        ax.set_xticklabels(['All'])
        ax.grid(True, alpha=0.3)
        if ssim_all:
            ax.text(0.05, 0.95, f'Avg: {np.mean(ssim_all):.4f}', transform=ax.transAxes, fontsize=10, va='top')

        # MAE
        ax = axes[1, 0]
        vplt = ax.violinplot([mae_all], showmeans=True, showmedians=True)
        ax.set_title('MAE')
        ax.set_ylabel('MAE')
        ax.set_xticks([1])
        ax.set_xticklabels(['All'])
        ax.grid(True, alpha=0.3)
        if mae_all:
            ax.text(0.05, 0.95, f'Avg: {np.mean(mae_all):.6f}', transform=ax.transAxes, fontsize=10, va='top')

        # MSE
        ax = axes[1, 1]
        vplt = ax.violinplot([mse_all], showmeans=True, showmedians=True)
        ax.set_title('MSE')
        ax.set_ylabel('MSE')
        ax.set_xticks([1])
        ax.set_xticklabels(['All'])
        ax.grid(True, alpha=0.3)
        if mse_all:
            ax.text(0.05, 0.95, f'Avg: {np.mean(mse_all):.6f}', transform=ax.transAxes, fontsize=10, va='top')

        # 熵分布直方图
        ax = axes[1, 2]
        if entropies and any(entropies):
            ax.hist(entropies, bins=30, color='green', alpha=0.7)
            ax.axvline(x=np.median(entropies), color='red', linestyle='--', label='Threshold (Median)')
            ax.set_title('Channel Entropy')
            ax.set_xlabel('Entropy')
            ax.set_ylabel('Count')
            ax.legend()
            ax.grid(True, alpha=0.3)
        else:
            ax.axis('off')
            ax.set_title('')

        # 熵与PSNR散点图
        ax = axes[0, 2]
        if entropy_valid and psnr_valid and len(entropy_valid) == len(psnr_valid) and any(entropy_valid):
            ax.scatter(entropy_valid, psnr_valid, color='blue', alpha=0.6, label='All')
            ax.set_title('Entropy vs PSNR')
            ax.set_xlabel('Entropy')
            ax.set_ylabel('PSNR (dB)')
            ax.grid(True, alpha=0.3)
            ax.legend()
        else:
            ax.axis('off')
            ax.set_title('')

        plt.tight_layout()
        plot_path = output_path.replace('.imzML', '_channel_metrics.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"通道指标分析图已保存到: {plot_path}")
        print(f"  - 通道数: {len(psnr_all)}, 平均PSNR: {np.mean(psnr_all) if psnr_all else 0:.2f}dB")
        print(f"  - 平均SSIM: {np.mean(ssim_all) if ssim_all else 0:.4f}")

def main():
    try:
        args = parse_args()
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
        model, norm_strategy, global_scale_factor, sr_factor, downsample_method = load_model(args.model, device)
        if model is None:
            error_msg = ("U-Net模型加载失败。\n\n"
                         "可能的原因:\n"
                         "1. 模型文件与UNet架构不兼容\n"
                         "2. 模型是使用不同版本的PyTorch保存的\n"
                         "3. 模型文件可能已损坏\n"
                         "4. 模型使用了不同的激活函数或normalization\n\n"
                         "请确保选择使用最新train_superres_unet.py训练的UNet模型文件。")
            print(error_msg)
            
            # 如果在GUI模式下，显示错误对话框
            if len(sys.argv) == 1:
                root = Tk()
                root.withdraw()
                messagebox.showerror("模型加载错误", error_msg)
                root.destroy()
            
            return
        
        # 新增：核验Dropout在推理前是否处于禁用状态（eval模式）
        verify_dropout_status(model)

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
        print(f"=====================\n")

        # 修改加载参考m/z的逻辑，统一聚类方式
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
            print(f"处理全部m/z值估计需要内存: {estimated_memory_gb:.2f} GB")
            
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
                all_mzs.update(binned_mzs)
                
                # 每处理500个光谱清理一次内存
                if (i+1) % 500 == 0:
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
            print(f"从输入文件中提取了 {len(reference_mzs)} 个唯一 m/z 值")
            
            # 保存提取的m/z值，方便下次使用
            mz_save_path = args.input.replace(".imzML", "_extracted_mzs.npy")
            np.save(mz_save_path, reference_mzs)
            print(f"已将提取的m/z值保存到: {mz_save_path}")
        else:
            reference_mzs = np.load(args.ref_mz)
            reference_mzs = np.unique(reference_mzs)
            print(f"从参考文件中加载了 {len(reference_mzs)} 个唯一 m/z 值")

        # ====== 统一m/z通道聚类处理 ======
        from sklearn.cluster import DBSCAN
        mz_tolerance = 0.05  # 可根据实际情况调整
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

        # 加载输入LR图像
        print(f"\n正在加载输入文件: {args.input}")
        # 抑制pyimzml的警告输出
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr_cube, height, width = load_imzml_to_cube(args.input, reference_mzs)
        
        if lr_cube is None:
            print("加载输入图像失败!")
            return
        
        print(f"输入LR图像大小: {height}x{width}, 预计输出HR图像大小: {height*downsample_factor}x{width*downsample_factor}")
        
        # === 新增：显示坐标信息用于诊断 ===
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
            print(f"无法分析LR文件坐标系统: {e}")
            
        # === 新增：添加信号强度统计信息用于诊断 ===
        non_zero_lr = lr_cube[lr_cube > 0]
        if len(non_zero_lr) > 0:
            print(f"LR数据统计信息:")
            print(f"  - 最小值(非零): {np.min(non_zero_lr):.2f}")
            print(f"  - 最大值: {np.max(lr_cube):.2f}")
            print(f"  - 平均值(非零): {np.mean(non_zero_lr):.2f}")
            print(f"  - 95%分位点: {np.percentile(non_zero_lr, 95):.2f}")
        
        # 应用模型进行超分辨率处理，确保归一化参数与训练一致
        print("应用模型生成超分辨率图像中...")
        hr_cube = apply_model_to_image(
            model, lr_cube, PATCH_SIZE_LR, STEP_LR, args.batch_size, device,
            downsample_factor=downsample_factor,
            norm_strategy=norm_strategy,
            global_scale_factor=global_scale_factor
        )
        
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
        if len(sys.argv) == 1:  # GUI模式
            # 添加评估选项对话框
            root = Tk()
            root.withdraw()
            
            # 如果启用评估，用户可以选择原始HR进行比较
            evaluate_option = messagebox.askyesno("评估选项", 
                                                "是否要计算PSNR等评估指标？\n\n如果选择是，您将需要提供原始高分辨率imzML文件进行比较。")
            
            if evaluate_option:
                print("请选择用于比较的原始高分辨率imzML文件...")
                original_hr_path = filedialog.askopenfilename(
                    title="选择原始高分辨率imzML文件", 
                    filetypes=[("imzML文件", "*.imzML")]
                )
                
                if original_hr_path:
                    print(f"加载原始HR文件进行比较: {original_hr_path}")
                    # 加载原始HR数据
                    original_hr_cube, orig_hr_height, orig_hr_width = load_imzml_to_cube(
                        original_hr_path, reference_mzs
                    )
                    
                    # 新增：询问是否输出高质量通道评估
                    use_high_quality = messagebox.askyesno(
                        "高质量通道评估选项",
                        "是否需要输出高质量通道评估结果？\n\n选择“是”将输出高结构性通道的评估结果，选择“否”只输出全部通道平均评估。"
                    )
                    
                    # 只有在这里才计算高质量通道
                    print("计算评估指标...")
                    eval_results = evaluate_hr_cube(hr_cube, original_hr_cube, calc_high_quality=use_high_quality)
                    
                    # 输出评估结果
                    print("\n===== 评估结果 =====")
                    print(f"所有有效通道:")
                    print(f"  平均PSNR: {eval_results['average_metrics']['psnr']:.2f} dB")
                    print(f"  平均SSIM: {eval_results['average_metrics']['ssim']:.4f}")
                    print(f"  平均MAE: {eval_results['average_metrics']['mae']:.6f}")
                    print(f"  平均MSE: {eval_results['average_metrics']['mse']:.6f}")
                    print(f"  有效通道数: {eval_results['valid_channels']}/{eval_results['total_channels']}")
                    
                    # 只在用户选择“是”时输出高质量通道评估
                    if use_high_quality:
                        print(f"\n高结构性通道 (熵 > {eval_results['entropy_threshold']:.4f}):")
                        print(f"  平均PSNR: {eval_results['high_quality_metrics']['psnr']:.2f} dB")
                        print(f"  平均SSIM: {eval_results['high_quality_metrics']['ssim']:.4f}")
                        print(f"  平均MAE: {eval_results['high_quality_metrics']['mae']:.6f}")
                        print(f"  平均MSE: {eval_results['high_quality_metrics']['mse']:.6f}")
                        print(f"  高质量通道数: {eval_results['high_quality_channels']}/{eval_results['total_channels']}")
                    
                    # 保存评估结果
                    eval_output_path = args.output.replace('.imzML', '_evaluation.txt')
                    with open(eval_output_path, 'w') as f:
                        f.write("超分辨率重建评估结果\n")
                        f.write("====================\n\n")
                        f.write(f"原始HR文件: {original_hr_path}\n")
                        f.write(f"重建HR文件: {args.output}\n\n")
                        f.write(f"[所有有效通道]\n")
                        f.write(f"平均PSNR: {eval_results['average_metrics']['psnr']:.4f} dB\n")
                        f.write(f"平均SSIM: {eval_results['average_metrics']['ssim']:.4f}\n")
                        f.write(f"平均MAE: {eval_results['average_metrics']['mae']:.6f}\n")
                        f.write(f"平均MSE: {eval_results['average_metrics']['mse']:.6f}\n")
                        f.write(f"有效通道数: {eval_results['valid_channels']}/{eval_results['total_channels']}\n\n")
                        # 只在用户选择“是”时写入高质量通道评估
                        if use_high_quality:
                            f.write(f"[高结构性通道 (熵 > {eval_results['entropy_threshold']:.4f})]\n")
                            f.write(f"平均PSNR: {eval_results['high_quality_metrics']['psnr']:.4f} dB\n")
                            f.write(f"平均SSIM: {eval_results['high_quality_metrics']['ssim']:.4f}\n")
                            f.write(f"平均MAE: {eval_results['high_quality_metrics']['mae']:.6f}\n")
                            f.write(f"平均MSE: {eval_results['high_quality_metrics']['mse']:.6f}\n")
                            f.write(f"高质量通道数: {eval_results['high_quality_channels']}/{eval_results['total_channels']}\n")
                    
                    print(f"评估结果已保存到: {eval_output_path}")
                    
                    # 添加绘制图表的选项
                    plot_option = messagebox.askyesno("绘制图表", 
                                                    "是否要绘制各通道的评估指标小提琴图？\n\n这将生成一个PNG文件，显示每个通道的PSNR、SSIM、MAE和MSE分布。")
                    
                    if plot_option:
                        print("正在生成通道指标小提琴图...")
                        plot_channel_metrics(eval_results['channel_metrics'], args.output, show_high_quality=use_high_quality)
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
        
        # 如果在GUI模式下，显示错误对话框
        if len(sys.argv) == 1:
            try:
                root = Tk()
                root.withdraw()
                messagebox.showerror("错误", error_msg)
                root.destroy()
            except:
                pass  # 如果显示错误对话框时也出错，就忽略
                
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()