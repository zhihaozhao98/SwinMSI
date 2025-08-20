# 修改导入语句，从第10行左右开始
import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from skimage.util import view_as_windows
import gc
from pyimzml.ImzMLParser import ImzMLParser
from pyimzml.ImzMLWriter import ImzMLWriter
from models.unet import UNet  
from data_utils import load_imzml_to_cube, extract_patches_overlapping, calculate_expected_patches
import sys
from tkinter import filedialog, Tk, messagebox, simpledialog
import importlib
from config import DOWNSAMPLE_FACTOR, NORM_STRATEGY, GLOBAL_SCALE_FACTOR, PATCH_SIZE_LR

# 添加环境变量设置，解决OpenMP错误
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# --- 配置参数 ---
# DOWNSAMPLE_FACTOR = 2
# PATCH_SIZE_LR = 32
OVERLAP_FACTOR = 0.75  
STEP_LR = int(PATCH_SIZE_LR * (1 - OVERLAP_FACTOR))  # 步长更大，推理时更快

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
    """加载U-Net模型，并自动读取训练配置参数"""
    # 抑制PyTorch的FutureWarning
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model_info = torch.load(model_path, map_location=device)
            # 检查是否包含配置信息
            if isinstance(model_info, dict):
                if 'state_dict' in model_info:
                    state_dict = model_info['state_dict']
                    # 首先尝试从 'config' 字段获取配置
                    if 'config' in model_info:
                        config = model_info['config']
                    else:
                        # 尝试从模型信息的根级别获取配置
                        config = {k: v for k, v in model_info.items() if k != 'state_dict'}
                else:
                    # 假设是旧格式，直接是状态字典
                    state_dict = model_info
                    config = {}
            else:
                state_dict = model_info
                config = {}

            # 从配置中获取参数，如果不存在则使用默认值
            norm_strategy = config.get('norm_strategy', NORM_STRATEGY)
            global_scale_factor = config.get('global_scale_factor', GLOBAL_SCALE_FACTOR)
            sr_factor = config.get('sr_factor', DOWNSAMPLE_FACTOR)
            patch_size_lr = config.get('patch_size_lr', PATCH_SIZE_LR)
            patch_size_hr = config.get('patch_size_hr', PATCH_SIZE_LR * sr_factor)
            downsample_method = config.get('downsample_method', 'skip')
            loss_type = config.get('loss_type', 'l1')
            
            # 检查模型配置信息
            model_config = config.get('model_config', {})
            uses_groupnorm = model_config.get('uses_groupnorm', True)  # 默认使用GroupNorm
            stable_for_small_batch = model_config.get('stable_for_small_batch', True)
            
            # 打印更详细的配置信息
            print(f"检测到训练配置:")
            print(f"  - 归一化策略: {norm_strategy}")
            print(f"  - 全局缩放因子: {global_scale_factor}")
            print(f"  - 超分辨率因子: {sr_factor}")
            print(f"  - LR Patch大小: {patch_size_lr}")
            print(f"  - HR Patch大小: {patch_size_hr}")
            print(f"  - 下采样方法: {downsample_method}")
            print(f"  - 使用GroupNorm: {uses_groupnorm}")
            print(f"  - 小batch优化: {stable_for_small_batch}")
            if 'epoch' in config:
                print(f"  - 训练轮次: {config['epoch']}")
            if 'val_loss' in config:
                print(f"  - 验证损失: {config['val_loss']:.6f}")
            if 'loss_type' in config:
                print(f"  - 损失类型: {loss_type}")
            if 'batch_size' in config:
                print(f"  - 训练batch size: {config['batch_size']}")

            # 创建U-Net模型 - 确保与训练时完全一致
            from models.unet import UNet
            model = UNet(
                n_channels_in=1,
                n_channels_out=1,
                bilinear=True,
                dropout_p=0.3,  # 推理时也保持相同的dropout_p设置
                norm_strategy=norm_strategy,
                upscale_factor=sr_factor
            )

            # 在推理模式下关闭dropout
            model.eval()
            
            # 加载状态字典并处理可能的尺寸不匹配
            try:
                model.load_state_dict(state_dict, strict=True)
                print("✓ 模型权重加载成功 (strict=True)")
            except RuntimeError as e:
                print(f"严格加载失败: {e}")
                print("尝试宽松加载...")
                missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
                if missing_keys:
                    print(f"缺失的权重键: {missing_keys}")
                if unexpected_keys:
                    print(f"意外的权重键: {unexpected_keys}")
                print("✓ 模型权重加载成功 (strict=False)")
            
            model.to(device)
            model.eval()

            # 验证模型结构
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"模型参数统计: 总计 {total_params:,}, 可训练 {trainable_params:,}")

            # 返回模型和配置
            return model, norm_strategy, global_scale_factor, sr_factor, downsample_method

        except Exception as e:
            print(f"加载模型时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, NORM_STRATEGY, GLOBAL_SCALE_FACTOR, DOWNSAMPLE_FACTOR, 'skip'

def apply_model_to_image(model, lr_cube, patch_size, step, batch_size, device,
                         downsample_method='skip',
                         downsample_factor=None,
                         norm_strategy=None,
                         global_scale_factor=None):
    """应用模型到整个LR图像，支持不同的下采样方法
    
    参数:
      - model: 训练好的超分辨率模型
      - lr_cube: 低分辨率数据立方体 (height, width, channels)
      - patch_size: 处理的patch大小
      - step: 滑动窗口步长
      - batch_size: 批量处理大小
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

    h, w, c = lr_cube.shape
    hr_h, hr_w = h * downsample_factor, w * downsample_factor
    hr_cube = np.zeros((hr_h, hr_w, c), dtype=np.float32)
    
    # 添加内存监控
    if torch.cuda.is_available():
        print(f"GPU内存使用: {torch.cuda.memory_allocated(device) / 1024**3:.2f} GB")

    # 计算整个图像的全局归一化参数
    lr_min_global = np.min(lr_cube)
    lr_max_global = np.max(lr_cube)
    
    # 计算各通道的归一化参数
    channel_mins = np.zeros(c, dtype=np.float32)
    channel_maxs = np.zeros(c, dtype=np.float32)
    for i in range(c):
        channel = lr_cube[:, :, i]
        if np.any(channel > 0):
            channel_mins[i] = np.min(channel[channel > 0])
            channel_maxs[i] = np.max(channel)
        else:
            channel_mins[i], channel_maxs[i] = 0, 1
    
    # 首次扫描计算全局信号统计
    print("首次扫描计算信号统计...")
    global_lr_max = 0
    global_lr_mean = 0
    global_lr_std = 0
    valid_channels = 0
    
    for channel_idx in range(c):
        lr_img = lr_cube[:, :, channel_idx]
        if not np.all(lr_img == 0):
            global_lr_max = max(global_lr_max, np.max(lr_img))
            global_lr_mean += np.mean(lr_img[lr_img > 0])
            global_lr_std += np.std(lr_img[lr_img > 0])
            valid_channels += 1
    
    if valid_channels > 0:
        global_lr_mean /= valid_channels
        global_lr_std /= valid_channels
        
    print(f"全局LR统计: 最大值 = {global_lr_max:.2f}, 平均值 = {global_lr_mean:.2f}, 标准差 = {global_lr_std:.2f}")
    # 估计HR中预期的信号强度范围
    expected_hr_max = global_lr_max * 1.5  # 假设HR可能有1.5倍的信号强度
    print(f"预期HR最大值范围: {expected_hr_max:.2f}")

    # 不使用额外填充，避免位置偏移
    padding = 0
    
    for channel_idx in tqdm(range(c), desc="处理m/z通道"):
        channel_image = lr_cube[:, :, channel_idx]
        
        # 只处理含有数据的通道
        if np.max(channel_image) > 1e-6:
            padded_image = channel_image
            h_img, w_img = padded_image.shape
            patches = []
            patch_positions = []  # 记录每个patch对应的位置
            
            # 使用ceil函数确保覆盖整个图像
            i_steps = int(np.ceil((h_img - patch_size + step) / step))
            j_steps = int(np.ceil((w_img - patch_size + step) / step))
            
            for i_step in range(i_steps):
                for j_step in range(j_steps):
                    i = min(i_step * step, h_img - patch_size)
                    j = min(j_step * step, w_img - patch_size)
                    
                    # 确保不超出图像边界
                    if i < 0 or j < 0 or i + patch_size > h_img or j + patch_size > w_img:
                        continue
                    
                    # 提取标准patch
                    patch = padded_image[i:i+patch_size, j:j+patch_size]
                    patches.append(patch)
                    patch_positions.append((i, j))  # 记录patch的起始位置
            
            if not patches:
                continue
                
            # 将patches转为张量
            patches_tensor = torch.stack([torch.from_numpy(p.astype(np.float32)).unsqueeze(0) for p in patches])
            
            # --- 修复：提前定义通道与全局归一化相关变量，避免后续分支引用未初始化的局部变量 ---
            channel_min = channel_mins[channel_idx]
            channel_max = channel_maxs[channel_idx]
            valid_channel_range = (channel_max > channel_min + 1e-6)
            valid_global_range = (lr_max_global > lr_min_global + 1e-6)
            # -------------------------------------------------------------------------

            # 根据不同的归一化策略进行处理
            if norm_strategy == 'standardize':
                # 标准化归一化
                mean = patches_tensor.mean()
                std = patches_tensor.std().clamp_min(1e-8)
                patches_tensor = (patches_tensor - mean) / std
            elif norm_strategy == 'patch':
                # 基于patch的归一化
                min_val, max_val = patches_tensor.min(), patches_tensor.max()
                if max_val > min_val:
                    patches_tensor = (patches_tensor - min_val) / (max_val - min_val + 1e-8)
                else:
                    patches_tensor = torch.zeros_like(patches_tensor)
            elif norm_strategy == 'patch_zscore':
                # 基于patch的Z-score归一化
                mean = patches_tensor.mean()
                std = patches_tensor.std().clamp_min(1e-8)
                patches_tensor = (patches_tensor - mean) / std
            elif norm_strategy == 'patch_minmax':
                # 基于patch的min-max归一化
                min_val, max_val = patches_tensor.min(), patches_tensor.max()
                if max_val > min_val:
                    patches_tensor = (patches_tensor - min_val) / (max_val - min_val + 1e-8)
                else:
                    patches_tensor = torch.zeros_like(patches_tensor)
            elif norm_strategy == 'absolute':
                # 绝对强度模式
                if torch.isnan(patches_tensor).any() or torch.isinf(patches_tensor).any():
                    patches_tensor = torch.nan_to_num(patches_tensor, nan=0.0, posinf=patches_tensor.max(), neginf=0.0)
                if global_scale_factor is not None:
                    patches_tensor = patches_tensor * global_scale_factor
            elif norm_strategy == 'joint_scale':
                # 联合缩放
                min_val, max_val = patches_tensor.min(), patches_tensor.max()
                if max_val > min_val:
                    patches_tensor = (patches_tensor - min_val) / (max_val - min_val + 1e-8)
                else:
                    patches_tensor = torch.zeros_like(patches_tensor)
            elif norm_strategy == 'log+absolute':
                # 对数+绝对强度
                patches_tensor = torch.log1p(patches_tensor + 1e-8)
                if torch.isnan(patches_tensor).any() or torch.isinf(patches_tensor).any():
                    patches_tensor = torch.nan_to_num(patches_tensor, nan=0.0, posinf=patches_tensor.max(), neginf=0.0)
                if global_scale_factor is not None:
                    patches_tensor = patches_tensor * global_scale_factor
            elif norm_strategy == 'log+batch':
                # 对数+批次归一化
                patches_tensor = torch.log1p(patches_tensor + 1e-8)
                min_val, max_val = patches_tensor.min(), patches_tensor.max()
                if max_val > min_val:
                    patches_tensor = (patches_tensor - min_val) / (max_val - min_val + 1e-8)
                else:
                    patches_tensor = torch.zeros_like(patches_tensor)
            else:
                # 默认使用混合归一化 (结合通道级和图像级归一化的优点)
                channel_min = channel_mins[channel_idx]
                channel_max = channel_maxs[channel_idx]
                
                # 确保有效的归一化范围
                valid_channel_range = (channel_max > channel_min + 1e-6)
                valid_global_range = (lr_max_global > lr_min_global + 1e-6)
                
                if valid_channel_range and valid_global_range:
                    # 应用通道级和图像级归一化，然后混合结果
                    # alpha=0.7 偏向通道级归一化以保持清晰度，但仍包含足够的图像级归一化避免伪影
                    alpha = 0.7  # 混合因子: 1.0=纯通道级，0.0=纯图像级
                    
                    # 通道级归一化
                    normalized_channel = (patches_tensor - channel_min) / (channel_max - channel_min + 1e-8)
                    
                    # 图像级归一化
                    normalized_global = (patches_tensor - lr_min_global) / (lr_max_global - lr_min_global + 1e-8)
                    
                    # 混合归一化
                    patches_tensor = alpha * normalized_channel + (1 - alpha) * normalized_global
                elif valid_channel_range:
                    # 仅使用通道级归一化
                    patches_tensor = (patches_tensor - channel_min) / (channel_max - channel_min + 1e-8)
                elif valid_global_range:
                    # 仅使用图像级归一化
                    patches_tensor = (patches_tensor - lr_min_global) / (lr_max_global - lr_min_global + 1e-8)
            
            # 批量推理
            sr_patches = []
            with torch.no_grad():
                for i in range(0, len(patches_tensor), batch_size):
                    batch = patches_tensor[i:i+batch_size].to(device)
                    outputs = model(batch)
                    sr_patches.extend(outputs.cpu().numpy().squeeze(1))
            
            # 反归一化 - 根据不同的归一化策略进行处理
            if norm_strategy == 'standardize':
                # 标准化反归一化
                sr_patches = [p * std.item() + mean.item() for p in sr_patches]
            elif norm_strategy in ['patch', 'patch_zscore', 'patch_minmax', 'joint_scale', 'log+batch']:
                # 基于min-max的反归一化
                if valid_channel_range:
                    sr_patches = [p * (channel_max - channel_min) + channel_min for p in sr_patches]
                else:
                    sr_patches = [p * (lr_max_global - lr_min_global) + lr_min_global for p in sr_patches]
            elif norm_strategy == 'absolute':
                if global_scale_factor is not None and global_scale_factor != 1.0:
                    sr_patches = [p / global_scale_factor for p in sr_patches]
            elif norm_strategy == 'log+absolute':
                if global_scale_factor is not None and global_scale_factor != 1.0:
                    sr_patches = [p / global_scale_factor for p in sr_patches]
                sr_patches = [np.expm1(p) for p in sr_patches]
                sr_patches = [np.clip(p, 0, 1e8) for p in sr_patches]
                sr_patches = [np.nan_to_num(p, nan=0.0, posinf=1e8, neginf=0.0) for p in sr_patches]
            
            # 确保非负值
            sr_patches = [np.maximum(p, 0) for p in sr_patches]
            
            # 处理超过原始范围的值，允许更高强度
            if norm_strategy in ['patch', 'patch_zscore', 'patch_minmax', 'joint_scale', 'log+batch']:
                if valid_channel_range and channel_max > channel_min:
                    for i, p in enumerate(sr_patches):
                        p_normalized = (p - channel_min) / (channel_max - channel_min + 1e-8)
                        exceed_mask = p_normalized > 1.0
                        if np.any(exceed_mask) and expected_hr_max > channel_max:
                            exceed_ratio = p_normalized[exceed_mask] - 1.0
                            expansion_range = expected_hr_max - channel_max
                            p[exceed_mask] = channel_max + exceed_ratio * expansion_range
            
            # 关键修改: 根据下采样方法调整重建策略
            hr_result = np.zeros((hr_h, hr_w))
            hr_weights = np.zeros((hr_h, hr_w))
            
            for idx, (sr_patch, (i, j)) in enumerate(zip(sr_patches, patch_positions)):
                # 计算在HR图像中的位置（使用传入的 downsample_factor）
                hr_i = i * downsample_factor
                hr_j = j * downsample_factor
                hr_patch_size = int(patch_size * downsample_factor)
                
                # 创建权重掩码
                weight_mask = create_edge_weight_mask(hr_patch_size)
                
                # 确保不会越界
                if hr_i + hr_patch_size > hr_h or hr_j + hr_patch_size > hr_w:
                    # 计算有效部分大小
                    valid_h = min(hr_patch_size, hr_h - hr_i)
                    valid_w = min(hr_patch_size, hr_w - hr_j)
                    
                    # 只使用有效部分
                    hr_result[hr_i:hr_i+valid_h, hr_j:hr_j+valid_w] += sr_patch[:valid_h, :valid_w] * weight_mask[:valid_h, :valid_w]
                    hr_weights[hr_i:hr_i+valid_h, hr_j:hr_j+valid_w] += weight_mask[:valid_h, :valid_w]
                else:
                    # 完整patch
                    hr_result[hr_i:hr_i+hr_patch_size, hr_j:hr_j+hr_patch_size] += sr_patch * weight_mask
                    hr_weights[hr_i:hr_i+hr_patch_size, hr_j:hr_j+hr_patch_size] += weight_mask
            
            # 应用权重归一化
            mask = hr_weights > 0
            hr_result[mask] /= hr_weights[mask]
            
            hr_cube[:, :, channel_idx] = hr_result
            
            # 对比度增强（增强图像细节而不会引入伪影）
            if np.any(hr_result > 0):
                # 计算非零像素的分位数，用于确定合理的对比度拉伸范围
                non_zero = hr_result[hr_result > 0]
                p_low = np.percentile(non_zero, 5) if len(non_zero) > 0 else 0
                p_high = np.percentile(non_zero, 95) if len(non_zero) > 0 else 1
                
                # 只拉伸有效范围内的值，避免扩大噪声
                if p_high > p_low:
                    # 对比度拉伸
                    mask = (hr_result > p_low) & (hr_result < p_high)
                    if np.any(mask):
                        hr_result[mask] = (hr_result[mask] - p_low) / (p_high - p_low) * (p_high - p_low) + p_low
                        
                    # 对于强信号区域应用额外的局部增强
                    strong_signal = hr_result > np.mean(non_zero)
                    if np.sum(strong_signal) > 100:  # 确保有足够的强信号像素
                        try:
                            from scipy import ndimage
                            edges = ndimage.sobel(hr_result)
                            # 仅在强信号区域增强边缘
                            hr_result = hr_result + 0.1 * edges * strong_signal
                            # 确保值在有效范围内
                            hr_result = np.clip(hr_result, 0, None)
                        except ImportError:
                            pass  # 如果没有scipy，跳过边缘增强
                
                hr_cube[:, :, channel_idx] = hr_result
            
            # 清理内存
            del patches, patches_tensor, sr_patches, hr_result, hr_weights
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        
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
    SSIM 的计算尽量与训练端的 PyTorch 实现一致（11x11 均值滤波，stride=1, padding=5）。
    """
    # ensure numpy arrays (float64 for numeric stability)
    original = np.asarray(original, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if original.shape != prediction.shape:
        raise ValueError("original 和 prediction 的形状必须相同")

    # 创建掩码 (如果未提供)
    if mask is None:
        mask = (original > 0) | (prediction > 0)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != original.shape:
        raise ValueError("mask 形状必须与图像相同")

    # 如果没有有效像素，返回默认值
    if not np.any(mask):
        return {'psnr': 0.0, 'ssim': 0.0, 'mae': float('inf'), 'mse': float('inf')}

    # 提取有效区域用于 MSE/MAE/PSNR 的计算
    orig_valid = original[mask]
    pred_valid = prediction[mask]

    # 计算MSE / MAE
    mse = np.mean((orig_valid - pred_valid) ** 2)
    mae = np.mean(np.abs(orig_valid - pred_valid))

    # PSNR 使用有效区域的 max 进行归一化（保持你原始的做法）
    max_val = max(np.max(orig_valid), np.max(pred_valid), 1e-12)
    if mse == 0:
        psnr = float('inf')
    else:
        psnr = 20 * np.log10(max_val) - 10 * np.log10(mse)

    # 下面计算 SSIM，目标是匹配训练端 PyTorch 的实现
    # 我们先把整张图按 max_val 归一化到 [0,1]（训练端的 C1,C2 假设 L=1）
    orig_norm = original / (max_val + 1e-12)
    pred_norm = prediction / (max_val + 1e-12)

    ssim_value = None

    # 优先：如果环境有 torch，则用完全相同的 PyTorch 操作（最精确）
    try:
        import torch
        import torch.nn.functional as F
        a = torch.from_numpy(pred_norm).unsqueeze(0).unsqueeze(0).float()  # (1,1,H,W)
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
        # 将 ssim_map 转回 numpy 并只在 mask 区域平均
        ssim_map_np = ssim_map.squeeze().cpu().numpy()
        # 只在 mask 区域计算平均
        # 注意：mask 与滤波产生的边界位置一一对应（shape 相同），故直接使用
        ssim_value = float(np.mean(ssim_map_np[mask]))
    except Exception:
        # 若无 torch，则用 numpy/scipy 实现 11x11 均值滤波 (zero padding)
        try:
            # 计算均值与方差项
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
            # 防止除 0
            with np.errstate(divide='ignore', invalid='ignore'):
                ssim_map = np.where(denominator == 0, 0.0, numerator / denominator)

            ssim_value = float(np.mean(ssim_map[mask]))
        except Exception:
            # 兜底：若上面所有办法都失败，回落到 skimage（但可能与训练的不完全一致）
            try:
                from skimage.metrics import structural_similarity as ssim_func
                # skimage 要求输入形状一致，data_range=1.0 (因为我们已经归一化)
                ssim_value = float(ssim_func(orig_norm, pred_norm, data_range=1.0, channel_axis=None))
            except Exception:
                # 最后保守返回 0
                ssim_value = 0.0

    return {
        'psnr': psnr,
        'ssim': ssim_value,
        'mae': mae,
        'mse': mse
    }

def evaluate_hr_cube(hr_cube, original_hr_cube=None):
    """
    评估HR图像立方体质量，如果提供了原始HR，则与之比较。
    
    Args:
        hr_cube: 生成的高分辨率图像立方
        original_hr_cube: 可选的原始高分辨率图像立方体(真值)
        
    Returns:
        包含评估结果的字典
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
    
    # 计算每个通道的评估指标
    channel_metrics = []
    for i in tqdm(range(c), desc="评估通道"):
        hr_channel = hr_cube[:, :, i]
        orig_channel = original_hr_cube[:, :, i]
        
        # 创建掩码 (非零像素)
        mask = (hr_channel > 0) | (orig_channel > 0)
        
        if np.any(mask):
            metrics = calculate_metrics(orig_channel, hr_channel, mask)
            channel_metrics.append(metrics)
        else:
            # 跳过空通道
            channel_metrics.append({
                'psnr': 0, 'ssim': 0, 'mae': 0, 'mse': 0
            })
    
    # 计算平均指标（仅考虑有效通道）
    valid_channels = 0
    avg_metrics = {'psnr': 0, 'ssim': 0, 'mae': 0, 'mse': 0}
    
    for metrics in channel_metrics:
        if metrics['psnr'] > 0:  # 有效通道
            for key in avg_metrics:
                avg_metrics[key] += metrics[key]
            valid_channels += 1
    
    if valid_channels > 0:
        for key in avg_metrics:
            avg_metrics[key] /= valid_channels
    
    return {
        'type': 'full_comparison',
        'average_metrics': avg_metrics,
        'channel_metrics': channel_metrics,
        'valid_channels': valid_channels,
        'total_channels': c
    }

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
            
            # 确定binning宽度
            bin_width = args.bin_width
            
            # 在GUI模式下，询问用户是否要调整binning宽度和最大m/z数量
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
        # 使用与 data_utils\imzml_processing.py 相同的 DBSCAN 聚类方法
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
        
        # 确保尺寸符合要求 (可以被DOWNSAMPLE_FACTOR整除)
        if height % DOWNSAMPLE_FACTOR != 0 or width % DOWNSAMPLE_FACTOR != 0:
            print(f"警告: 输入图像尺寸 ({height}x{width}) 不能被下采样因子 {DOWNSAMPLE_FACTOR} 整除。")
            print("这可能导致超分辨率重建结果不理想。尝试调整输入图像...")
            
            # 计算最接近的可整除尺寸
            new_height = (height // DOWNSAMPLE_FACTOR) * DOWNSAMPLE_FACTOR
            new_width = (width // DOWNSAMPLE_FACTOR) * DOWNSAMPLE_FACTOR
            
            if new_height < height or new_width < width:
                print(f"调整方案1: 裁剪至 {new_height}x{new_width}")
                lr_cube = lr_cube[:new_height, :new_width, :]
                height, width = new_height, new_width
            else:
                # 需要填充
                print(f"调整方案2: 填充至 {new_height}x{new_width}")
                temp_cube = np.zeros((new_height, new_width, lr_cube.shape[2]), dtype=np.float32)
                temp_cube[:height, :width, :] = lr_cube
                lr_cube = temp_cube
                height, width = new_height, new_width
            
            print(f"调整后的LR图像大小: {height}x{width}, 输出HR图像大小: {height*DOWNSAMPLE_FACTOR}x{width*DOWNSAMPLE_FACTOR}")
        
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
                    
                    # 评估生成的HR数据
                    print("计算评估指标...")
                    eval_results = evaluate_hr_cube(hr_cube, original_hr_cube)
                    
                    # 输出评估结果
                    print("\n===== 评估结果 =====")
                    print(f"平均PSNR: {eval_results['average_metrics']['psnr']:.2f} dB")
                    print(f"平均SSIM: {eval_results['average_metrics']['ssim']:.4f}")
                    print(f"平均MAE: {eval_results['average_metrics']['mae']:.6f}")
                    print(f"平均MSE: {eval_results['average_metrics']['mse']:.6f}")
                    print(f"有效通道数: {eval_results['valid_channels']}/{eval_results['total_channels']}")
                    
                    # 保存评估结果
                    eval_output_path = args.output.replace('.imzML', '_evaluation.txt')
                    with open(eval_output_path, 'w') as f:
                        f.write("超分辨率重建评估结果\n")
                        f.write("====================\n\n")
                        f.write(f"原始HR文件: {original_hr_path}\n")
                        f.write(f"重建HR文件: {args.output}\n\n")
                        f.write(f"平均PSNR: {eval_results['average_metrics']['psnr']:.4f} dB\n")
                        f.write(f"平均SSIM: {eval_results['average_metrics']['ssim']:.4f}\n")
                        f.write(f"平均MAE: {eval_results['average_metrics']['mae']:.6f}\n")
                        f.write(f"平均MSE: {eval_results['average_metrics']['mse']:.6f}\n\n")
                        f.write(f"有效通道数: {eval_results['valid_channels']}/{eval_results['total_channels']}\n")
                    
                    print(f"评估结果已保存到: {eval_output_path}")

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