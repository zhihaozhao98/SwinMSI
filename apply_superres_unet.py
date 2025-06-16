# 修改导入语句，从第10行左右开始
import os
import argparse
import numpy as np
import torch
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

# 添加环境变量设置，解决OpenMP错误
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# --- 配置参数 ---
DOWNSAMPLE_FACTOR = 2
PATCH_SIZE_LR = 32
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
    parser.add_argument('--max_mzs', type=int, default=1000, help='最大处理的m/z值数量')
    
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
        args.batch_size = 32
        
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

def create_edge_weight_mask(patch_size):
    """创建更高质量的平滑过渡权重掩码"""
    # 创建二维坐标网格
    y, x = np.mgrid[0:patch_size, 0:patch_size]
    
    # 计算到中心的距离（归一化）
    center = patch_size / 2
    dist_x = np.abs(x - center) / center
    dist_y = np.abs(y - center) / center
    
    # 使用二维Hann窗函数（余弦平方）创建平滑的权重掩码
    # 这种窗口在整个patch区域都有良好的过渡特性，不仅限于边缘
    x_window = np.cos(dist_x * np.pi/2) ** 2
    y_window = np.cos(dist_y * np.pi/2) ** 2
    
    # 组合为2D权重掩码
    weight_mask = x_window * y_window
    
    return weight_mask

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

def apply_model_to_image(model, lr_cube, patch_size, step, batch_size, device):
    """应用模型到整个LR图像，修复内容偏移和右下角缺失问题"""
    h, w, c = lr_cube.shape
    hr_h, hr_w = h*DOWNSAMPLE_FACTOR, w*DOWNSAMPLE_FACTOR
    hr_cube = np.zeros((hr_h, hr_w, c), dtype=np.float32)
    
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
            
            # 修改: 使用ceil函数确保覆盖整个图像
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
            
            # 混合归一化 (结合通道级和图像级归一化的优点)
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
            
            # 反归一化 - 使用通道级参数以保持较高对比度
            if valid_channel_range:
                sr_patches = [p * (channel_max - channel_min) + channel_min for p in sr_patches]
            else:
                sr_patches = [p * (lr_max_global - lr_min_global) + lr_min_global for p in sr_patches]
            
            sr_patches = [np.maximum(p, 0) for p in sr_patches]
            
            # 关键修改: 位置感知的patch重建
            hr_result = np.zeros((hr_h, hr_w))
            hr_weights = np.zeros((hr_h, hr_w))
            
            for idx, (sr_patch, (i, j)) in enumerate(zip(sr_patches, patch_positions)):
                # 计算在HR图像中的位置
                hr_i = i * DOWNSAMPLE_FACTOR
                hr_j = j * DOWNSAMPLE_FACTOR
                hr_patch_size = patch_size * DOWNSAMPLE_FACTOR
                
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
            gc.collect()
        
    return hr_cube

def save_imzml(hr_cube, reference_mzs, output_path, original_imzml_path=None):
    """将超分辨率结果保存为imzML文件，修复坐标轴映射问题"""
    h, w, c = hr_cube.shape
    
    print(f"保存imzML文件，图像大小: {h}x{w}，通道数: {c}")
    
    # 确保参考m/z列表为numpy数组
    reference_mzs_array = np.array(reference_mzs, dtype=np.float64)
    
    # 获取原始坐标系信息
    x_offset = 0
    y_offset = 0
    if original_imzml_path:
        try:
            parser = ImzMLParser(original_imzml_path)
            all_coords = np.array(parser.coordinates)
            x_min = np.min(all_coords[:, 0])
            y_min = np.min(all_coords[:, 1])
            x_offset = x_min - 1
            y_offset = y_min - 1
            print(f"原始文件坐标偏移: x_offset={x_offset}, y_offset={y_offset}")
        except Exception as e:
            print(f"读取原始坐标系信息失败: {e}")
    
    with ImzMLWriter(output_path, mz_dtype=np.float64, intensity_dtype=np.float32, mode="processed") as writer:
        for y in tqdm(range(h), desc="保存imzML (行)"):
            for x in range(w):
                pixel_data = hr_cube[y, x, :]
                non_zero_indices = np.where(pixel_data > 1e-4)[0]
                
                if len(non_zero_indices) > 0:
                    mzs_array = reference_mzs_array[non_zero_indices].astype(np.float64)
                    ints_array = pixel_data[non_zero_indices].astype(np.float32)
                    
                    # 关键修复: 确保坐标系统正确映射 - 数组[y,x]对应imzML(x,y)
                    # x对应数组的列(width)，y对应数组的行(height)
                    imzml_x = x + 1 + x_offset  # 数组列索引→imzML的x坐标
                    imzml_y = y + 1 + y_offset  # 数组行索引→imzML的y坐标
                    
                    writer.addSpectrum(mzs_array, ints_array, (imzml_x, imzml_y, 1))
                else:
                    # 空谱，添加一个极小值避免错误
                    writer.addSpectrum(
                        np.array([reference_mzs_array[0]], dtype=np.float64),
                        np.array([0.0001], dtype=np.float32),
                        (x + 1 + x_offset, y + 1 + y_offset, 1)
                    )

# 添加一个新的自定义模型类，用于尝试加载不同结构的模型
class GenericModel(torch.nn.Module):
    def __init__(self, n_channels_in=1, n_channels_out=1):
        super(GenericModel, self).__init__()
        self.model_type = "generic"
        self.n_channels_in = n_channels_in
        self.n_channels_out = n_channels_out
        # 这是一个简单的占位符，实际上会从预训练模型中加载
        self.layers = torch.nn.Sequential()
        
    def forward(self, x):
        return self.layers(x)

def load_model(model_path, device):
    """尝试加载不同架构的模型"""
    print(f"尝试加载模型: {model_path}")
    
    # 首先尝试加载模型结构
    try:
        raw_state_dict = torch.load(model_path, map_location=device)
        
        # 检查模型格式
        if isinstance(raw_state_dict, dict):
            # 是否为state_dict格式
            if all(isinstance(k, str) for k in raw_state_dict.keys()):
                # 检查键的前缀，尝试判断模型类型
                keys = list(raw_state_dict.keys())
                
                if any(k.startswith('inc.') or k.startswith('down') or k.startswith('up') for k in keys):
                    print("检测到UNet模型结构")
                    model = UNet(n_channels_in=1, n_channels_out=1, bilinear=True)
                    model.load_state_dict(raw_state_dict)
                elif any(k.startswith('layers.') for k in keys):
                    print("检测到非UNet模型结构，将尝试加载为通用模型")
                    model = GenericModel(n_channels_in=1, n_channels_out=1)
                    # 为避免结构不匹配，我们不尝试加载，而是提供提示
                    raise ValueError("模型结构不兼容: 您选择的模型似乎不是UNet结构，而是其他类型的网络架构。\n"
                                    "请选择使用train_superres_unet.py训练的UNet模型文件。")
                else:
                    raise ValueError("无法识别的模型结构")
                
                # 将模型移到指定设备
                model.to(device)
                model.eval()
                return model
            else:
                raise ValueError("模型文件不是有效的state_dict格式")
        else:
            raise ValueError("模型文件格式不支持")
            
    except Exception as e:
        print(f"加载模型时出错: {str(e)}")
        return None

def train_new_model():
    """
    通过GUI启动UNet模型训练过程
    """
    root = Tk()
    root.withdraw()
    
    # 询问必要的训练参数
    train_params = {}
    
    # 选择imzML文件夹
    train_params['imzml_folder'] = filedialog.askdirectory(title="选择包含训练imzML文件的文件夹")
    if not train_params['imzml_folder']:
        messagebox.showinfo("训练取消", "未选择文件夹，训练已取消")
        root.destroy()
        return None
    
    # 选择参考m/z文件
    train_params['ref_mz_file'] = filedialog.askopenfilename(title="选择参考m/z数组文件", 
                                                           filetypes=[("NumPy数组", "*.npy")])
    if not train_params['ref_mz_file']:
        messagebox.showinfo("训练取消", "未选择参考m/z文件，训练已取消")
        root.destroy()
        return None
    
    # 输入必要的参数
    train_params['lr_suffix'] = simpledialog.askstring("输入参数", "输入低分辨率文件后缀:", 
                                                     initialvalue="_downsampled_2.imzML")
    if train_params['lr_suffix'] is None:
        messagebox.showinfo("训练取消", "未提供低分辨率文件后缀，训练已取消")
        root.destroy()
        return None
    
    train_params['epochs'] = simpledialog.askinteger("输入参数", "输入训练轮数:", 
                                                   initialvalue=20, minvalue=1, maxvalue=100)
    if train_params['epochs'] is None:
        messagebox.showinfo("训练取消", "未提供训练轮数，训练已取消")
        root.destroy()
        return None
    
    train_params['batch_size'] = simpledialog.askinteger("输入参数", "输入批次大小:", 
                                                       initialvalue=16, minvalue=1, maxvalue=64)
    if train_params['batch_size'] is None:
        messagebox.showinfo("训练取消", "未提供批次大小，训练已取消")
        root.destroy()
        return None
    
    # 询问保存模型的位置
    train_params['model_save_path'] = filedialog.asksaveasfilename(title="选择模型保存位置", 
                                                                 filetypes=[("PyTorch模型", "*.pth")],
                                                                 defaultextension=".pth")
    if not train_params['model_save_path']:
        messagebox.showinfo("训练取消", "未选择模型保存位置，训练已取消")
        root.destroy()
        return None
    
    # 关闭对话框
    root.destroy()
    
    # 确认训练参数
    message = f"即将开始训练模型，参数如下:\n\n" \
              f"训练数据文件夹: {train_params['imzml_folder']}\n" \
              f"参考m/z文件: {train_params['ref_mz_file']}\n" \
              f"低分辨率文件后缀: {train_params['lr_suffix']}\n" \
              f"训练轮数: {train_params['epochs']}\n" \
              f"批次大小: {train_params['batch_size']}\n" \
              f"模型保存位置: {train_params['model_save_path']}\n\n" \
              f"是否继续?"
    
    if not messagebox.askyesno("确认训练参数", message):
        return None
    
    # 启动训练过程
    print("开始训练模型...")
    
    try:
        # 导入训练模块
        train_module = importlib.import_module("train_superres_unet")
        
        # 修改模块中的全局变量
        train_module.IMZML_FOLDER = train_params['imzml_folder']
        train_module.REF_MZ_FILE = train_params['ref_mz_file']
        train_module.LR_SUFFIX = train_params['lr_suffix']
        train_module.NUM_EPOCHS = train_params['epochs']
        train_module.BATCH_SIZE = train_params['batch_size']
        
        # 获取训练所需的组件
        print("加载训练数据...")
        reference_mzs = np.load(train_params['ref_mz_file'])
        reference_mzs = np.unique(reference_mzs)
        file_pairs = train_module.pair_files(train_params['imzml_folder'], train_params['lr_suffix'])
        
        if not file_pairs:
            raise ValueError("没有找到匹配的文件对。请检查文件夹和后缀设置。")
        
        print(f"找到 {len(file_pairs)} 对匹配文件")
        
        # 创建数据集和数据加载器
        dataset = train_module.MSIPatchDatasetOverlapping(
            file_pairs, reference_mzs,
            train_module.PATCH_SIZE_LR, train_module.PATCH_SIZE_HR,
            train_module.STEP_LR, train_module.STEP_HR,
            train_module.DOWNSAMPLE_FACTOR
        )
        
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=train_params['batch_size'], 
            shuffle=True, num_workers=0
        )
        
        # 创建模型和优化器
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = train_module.UNet(n_channels_in=1, n_channels_out=1).to(device)
        criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=train_module.LEARNING_RATE)
        
        # 训练模型
        print(f"开始训练模型，共 {train_params['epochs']} 轮...")
        train_module.train_model(model, dataloader, criterion, optimizer, train_params['epochs'], device)
        
        # 保存模型
        torch.save(model.state_dict(), train_params['model_save_path'])
        print(f"模型训练完成并保存到: {train_params['model_save_path']}")
        
        return train_params['model_save_path']
    
    except Exception as e:
        print(f"训练过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def main():
    try:
        args = parse_args()
        
        # 打印设备和配置信息
        device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
        print(f"Using device: {device}")
        PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
        STEP_HR = STEP_LR * DOWNSAMPLE_FACTOR
        print(f"配置: PATCH_SIZE_LR={PATCH_SIZE_LR}, PATCH_SIZE_HR={PATCH_SIZE_HR}, STEP_LR={STEP_LR}, STEP_HR={STEP_HR}")
        
        # 修改加载参考m/z的逻辑：
        if not args.ref_mz:
            print("未提供 ref_mz 文件，将从输入 imzML 中提取所有 m/z")
            parserIMZ = ImzMLParser(args.input)
            
            # 获取所有光谱的坐标
            coordinates = parserIMZ.coordinates
            total_spectra = len(coordinates)
            print(f"正在从 {total_spectra} 个光谱中提取m/z值...")
            
            # 首先采样部分光谱以估计m/z值数量
            max_spectra_to_sample = min(total_spectra, 1000)  # 最多采样1000个光谱
            sample_indices = np.linspace(0, total_spectra-1, max_spectra_to_sample, dtype=int)
            
            print(f"采样 {max_spectra_to_sample} 个光谱以估计m/z值数量...")
            sample_mzs = []
            for i in tqdm(sample_indices, desc="采样m/z值"):
                mz_array, _ = parserIMZ.getspectrum(i)
                sample_mzs.extend(mz_array)
            
            # 估计唯一m/z值的数量
            unique_sample_mzs = np.unique(sample_mzs)
            estimated_total_unique_mzs = len(unique_sample_mzs) * (total_spectra / max_spectra_to_sample)
            estimated_memory_gb = estimated_total_unique_mzs * 4 / (1024**3)  # 估计单个通道内存需求(GB)
            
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
        
        # 使用新的加载模型函数
        model = load_model(args.model, device)
        if model is None:
            error_msg = ("模型加载失败。\n\n"
                         "可能的原因:\n"
                         "1. 选择的模型与UNet架构不兼容\n"
                         "2. 模型是使用不同版本的PyTorch保存的\n"
                         "3. 模型文件可能已损坏\n\n"
                         "请确保选择使用train_superres_unet.py训练的UNet模型文件。")
            print(error_msg)
            
            # 如果在GUI模式下，显示错误对话框并询问是否要训练新模型
            if len(sys.argv) == 1:
                root = Tk()
                root.withdraw()
                
                if messagebox.askyesno("模型加载错误", error_msg + "\n\n是否要现在训练一个新的UNet模型?"):
                    root.destroy()
                    # 启动训练过程
                    new_model_path = train_new_model()
                    
                    # 如果成功训练了新模型，尝试重新加载
                    if new_model_path:
                        print(f"尝试加载新训练的模型: {new_model_path}")
                        args.model = new_model_path
                        model = load_model(new_model_path, device)
                        
                        if model is None:
                            messagebox.showerror("错误", "无法加载新训练的模型，程序将退出。")
                            return
                        
                        print("成功加载新训练的模型，继续执行...")
                    else:
                        messagebox.showinfo("信息", "未能成功训练新模型，程序将退出。")
                        return
                else:
                    root.destroy()
                    return
            else:
                return
        
        print(f"模型加载完成，使用设备: {device}")

        # 加载输入LR图像
        lr_cube, height, width = load_imzml_to_cube(args.input, reference_mzs)
        if lr_cube is None:
            print("加载输入图像失败!")
            return
        
        print(f"输入LR图像大小: {height}x{width}, 预计输出HR图像大小: {height*DOWNSAMPLE_FACTOR}x{width*DOWNSAMPLE_FACTOR}")
        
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
        
        # 应用模型进行超分辨率处理
        print("应用模型生成超分辨率图像中...")
        hr_cube = apply_model_to_image(model, lr_cube, PATCH_SIZE_LR, STEP_LR, args.batch_size, device)
        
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