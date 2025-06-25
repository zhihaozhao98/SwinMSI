import os
import numpy as np
import torch
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
from pyimzml.ImzMLParser import ImzMLParser
from models.unet import UNet
from data_utils import load_imzml_to_cube, extract_patches_overlapping
from losses import calculate_psnr, calculate_ssim
import gc
import sys
from tkinter import filedialog, Tk, messagebox, simpledialog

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
    parser.add_argument('--hr', type=str, required=False, help='高分辨率原始imzML文件路径')
    parser.add_argument('--pred', type=str, required=False, help='模型预测的高分辨率imzML文件路径')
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
            "1. 比较原始HR和预测HR (需原始HR和预测HR文件)",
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
            print("您选择了比较原始HR和预测HR模式")
            print("请选择原始高分辨率imzML文件...")
            args.hr = filedialog.askopenfilename(title="选择原始高分辨率imzML文件", 
                                              filetypes=[("imzML文件", "*.imzML")])
            if not args.hr:
                print("未选择原始HR文件，程序退出")
                sys.exit(0)
                
            print("请选择模型预测的高分辨率imzML文件...")
            args.pred = filedialog.askopenfilename(title="选择模型预测的高分辨率imzML文件", 
                                                filetypes=[("imzML文件", "*.imzML")])
            if not args.pred:
                print("未选择预测HR文件，程序退出")
                sys.exit(0)
                
        elif mode == 2:
            print("您选择了从LR生成预测HR并评估模式")
            print("请选择低分辨率imzML文件...")
            args.lr = filedialog.askopenfilename(title="选择低分辨率imzML文件", 
                                              filetypes=[("imzML文件", "*.imzML")])
            if not args.lr:
                print("未选择LR文件，程序退出")
                sys.exit(0)
                
            print("请选择原始高分辨率imzML文件...")
            args.hr = filedialog.askopenfilename(title="选择原始高分辨率imzML文件", 
                                              filetypes=[("imzML文件", "*.imzML")])
            if not args.hr:
                print("未选择原始HR文件，程序退出")
                sys.exit(0)
                
            print("请选择训练好的模型文件...")
            args.model = filedialog.askopenfilename(title="选择训练好的模型文件", 
                                                 filetypes=[("PyTorch模型", "*.pth")])
            if not args.model:
                print("未选择模型文件，程序退出")
                sys.exit(0)
                
        print("请选择参考m/z数组文件...")
        args.ref_mz = filedialog.askopenfilename(title="选择参考m/z数组文件", 
                                             filetypes=[("NumPy数组", "*.npy")])
        if not args.ref_mz:
            print("未选择参考m/z数组文件，程序退出")
            sys.exit(0)
            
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

def load_model(model_path, device):
    """加载U-Net模型"""
    print(f"加载模型: {model_path}")
    try:
        state_dict = torch.load(model_path, map_location=device)
        model = UNet(n_channels_in=1, n_channels_out=1, bilinear=True)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model
    except Exception as e:
        print(f"加载模型时出错: {str(e)}")
        return None

def apply_model_to_patch(model, lr_patch, device):
    """应用模型到单个patch"""
    with torch.no_grad():
        # 归一化
        min_val = lr_patch.min()
        max_val = lr_patch.max()
        
        if max_val > min_val:
            normalized_patch = (lr_patch - min_val) / (max_val - min_val)
        else:
            normalized_patch = lr_patch
            
        # 转换为tensor并应用模型
        lr_tensor = torch.from_numpy(normalized_patch).float().unsqueeze(0).unsqueeze(0).to(device)
        sr_tensor = model(lr_tensor)
        
        # 转回numpy并反归一化
        sr_patch = sr_tensor.cpu().squeeze().numpy()
        if max_val > min_val:
            sr_patch = sr_patch * (max_val - min_val) + min_val
            
        return sr_patch

def evaluate_images(hr_image, pred_image, mask=None):
    """计算两个图像之间的评估指标"""
    # 创建有效区域掩码（非零像素）
    if mask is None:
        mask = (hr_image > 0) | (pred_image > 0)
        
    # 如果没有有效像素，返回默认值
    if not np.any(mask):
        return {'psnr': 0, 'ssim': 0, 'mae': float('inf'), 'mse': float('inf')}
    
    # 提取有效区域
    hr_valid = hr_image[mask]
    pred_valid = pred_image[mask]
    
    # 计算MSE
    mse = np.mean((hr_valid - pred_valid) ** 2)
    
    # 计算MAE
    mae = np.mean(np.abs(hr_valid - pred_valid))
    
    # 计算PSNR
    max_val = max(np.max(hr_valid), np.max(pred_valid))
    psnr = 20 * np.log10(max_val) - 10 * np.log10(mse) if mse > 0 else float('inf')
    
    # 对于SSIM，需要整个图像，转换为PyTorch tensor计算
    hr_tensor = torch.from_numpy(hr_image).float().unsqueeze(0).unsqueeze(0)
    pred_tensor = torch.from_numpy(pred_image).float().unsqueeze(0).unsqueeze(0)
    ssim = calculate_ssim(pred_tensor, hr_tensor)
    
    return {
        'psnr': psnr,
        'ssim': ssim,
        'mae': mae,
        'mse': mse
    }

def evaluate_msi_cube(hr_cube, pred_cube):
    """评估MSI数据立方体的重建质量"""
    h, w, c = hr_cube.shape
    
    # 初始化结果存储
    results = {
        'channel_metrics': [],
        'average_metrics': {
            'psnr': 0,
            'ssim': 0,
            'mae': 0,
            'mse': 0
        }
    }
    
    # 逐通道评估
    for i in tqdm(range(c), desc="评估m/z通道"):
        hr_channel = hr_cube[:, :, i]
        pred_channel = pred_cube[:, :, i]
        
        # 创建有效区域掩码 (非零像素)
        mask = (hr_channel > 0) | (pred_channel > 0)
        
        if np.any(mask):
            # 计算此通道的评估指标
            metrics = evaluate_images(hr_channel, pred_channel, mask)
            results['channel_metrics'].append(metrics)
        else:
            # 跳过无数据的通道
            results['channel_metrics'].append({
                'psnr': 0, 'ssim': 0, 'mae': 0, 'mse': 0
            })
    
    # 计算平均指标（只考虑有效通道）
    valid_channels = 0
    for metrics in results['channel_metrics']:
        if metrics['psnr'] > 0:  # 有效通道
            for key in results['average_metrics']:
                results['average_metrics'][key] += metrics[key]
            valid_channels += 1
            
    if valid_channels > 0:
        for key in results['average_metrics']:
            results['average_metrics'][key] /= valid_channels
    
    return results

def generate_evaluation_report(results, output_dir, channel_mzs=None):
    """生成评估报告并保存到指定目录"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 保存总体指标结果
    with open(os.path.join(output_dir, "evaluation_summary.txt"), "w") as f:
        f.write("超分辨率重建评估结果\n")
        f.write("====================\n\n")
        f.write(f"评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("总体平均指标:\n")
        f.write(f"PSNR: {results['average_metrics']['psnr']:.4f} dB\n")
        f.write(f"SSIM: {results['average_metrics']['ssim']:.4f}\n")
        f.write(f"MAE: {results['average_metrics']['mae']:.6f}\n")
        f.write(f"MSE: {results['average_metrics']['mse']:.6f}\n")
    
    # 2. 保存详细的通道指标结果
    channel_data = []
    for i, metrics in enumerate(results['channel_metrics']):
        if channel_mzs is not None:
            mz_value = channel_mzs[i] if i < len(channel_mzs) else f"Channel {i}"
        else:
            mz_value = f"Channel {i}"
            
        channel_data.append({
            'mz_value': mz_value,
            'psnr': metrics['psnr'],
            'ssim': metrics['ssim'],
            'mae': metrics['mae'],
            'mse': metrics['mse']
        })
    
    # 保存CSV格式
    with open(os.path.join(output_dir, "channel_metrics.csv"), "w") as f:
        f.write("mz_value,psnr,ssim,mae,mse\n")
        for data in channel_data:
            f.write(f"{data['mz_value']},{data['psnr']:.4f},{data['ssim']:.4f},{data['mae']:.6f},{data['mse']:.6f}\n")
    
    # 3. 生成可视化图表
    try:
        psnr_values = [d['psnr'] for d in results['channel_metrics'] if d['psnr'] > 0]
        ssim_values = [d['ssim'] for d in results['channel_metrics'] if d['ssim'] > 0]
        
        if psnr_values and ssim_values:
            plt.figure(figsize=(12, 6))
            
            plt.subplot(1, 2, 1)
            plt.hist(psnr_values, bins=20, color='blue', alpha=0.7)
            plt.axvline(results['average_metrics']['psnr'], color='red', linestyle='dashed', linewidth=2)
            plt.title(f"PSNR Distribution (Mean: {results['average_metrics']['psnr']:.2f} dB)")
            plt.xlabel("PSNR (dB)")
            plt.ylabel("Number of Channels")
            
            plt.subplot(1, 2, 2)
            plt.hist(ssim_values, bins=20, color='green', alpha=0.7)
            plt.axvline(results['average_metrics']['ssim'], color='red', linestyle='dashed', linewidth=2)
            plt.title(f"SSIM Distribution (Mean: {results['average_metrics']['ssim']:.4f})")
            plt.xlabel("SSIM")
            plt.ylabel("Number of Channels")
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "metrics_distribution.png"), dpi=300)
            plt.close()
    except Exception as e:
        print(f"生成图表时出错: {e}")
    
    print(f"评估报告已保存到目录: {output_dir}")
    return os.path.join(output_dir, "evaluation_summary.txt")

def apply_model_to_image(model, lr_cube, patch_size, step, batch_size, device):
    """应用模型到整个LR图像，与apply_superres_unet.py保持一致"""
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
    
    # 不使用额外填充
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
            
            # 关键修改: 根据下采样方法调整重建策略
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
            
            # 清理内存
            del patches, patches_tensor, sr_patches, hr_result, hr_weights
            gc.collect()
        
    return hr_cube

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
        
        # 根据不同模式执行评估
        if mode == 1:  # 比较原始HR和预测HR
            print("模式1: 比较原始HR和预测HR")
            
            # 加载原始HR数据
            print(f"加载原始HR数据: {args.hr}")
            hr_cube, hr_h, hr_w = load_imzml_to_cube(args.hr, reference_mzs)
            
            # 加载预测HR数据
            print(f"加载预测HR数据: {args.pred}")
            pred_cube, pred_h, pred_w = load_imzml_to_cube(args.pred, reference_mzs)
            
            # 确保两个数据维度一致
            if hr_h != pred_h or hr_w != pred_w:
                print(f"警告: HR维度({hr_h}x{hr_w})与预测HR维度({pred_h}x{pred_w})不匹配")
                
                # 裁剪到较小的尺寸
                min_h = min(hr_h, pred_h)
                min_w = min(hr_w, pred_w)
                hr_cube = hr_cube[:min_h, :min_w, :]
                pred_cube = pred_cube[:min_h, :min_w, :]
                
                print(f"将两者裁剪至相同维度: {min_h}x{min_w}")
            
            # 评估结果
            print("开始评估...")
            results = evaluate_msi_cube(hr_cube, pred_cube)
            
            # 生成评估报告
            report_path = generate_evaluation_report(results, args.output_dir, reference_mzs)
            
            print(f"评估完成。平均PSNR: {results['average_metrics']['psnr']:.2f} dB, SSIM: {results['average_metrics']['ssim']:.4f}")
            print(f"详细报告: {report_path}")
            
        elif mode == 2:  # 从LR生成预测HR并评估
            print("模式2: 从LR生成预测HR并评估")
            
            # 加载模型
            model = load_model(args.model, device)
            if model is None:
                print("模型加载失败，无法继续评估")
                return
                
            # 加载LR数据
            print(f"加载LR数据: {args.lr}")
            lr_cube, lr_h, lr_w = load_imzml_to_cube(args.lr, reference_mzs)
            
            # 加载原始HR数据（作为评估基准）
            print(f"加载原始HR数据: {args.hr}")
            hr_cube, hr_h, hr_w = load_imzml_to_cube(args.hr, reference_mzs)
            
            # 检查尺寸是否匹配期望的下采样倍数
            if hr_h != lr_h * DOWNSAMPLE_FACTOR or hr_w != lr_w * DOWNSAMPLE_FACTOR:
                print(f"警告: HR尺寸({hr_h}x{hr_w})不是LR尺寸({lr_h}x{lr_w})的{DOWNSAMPLE_FACTOR}倍")
                print("继续处理，但可能会影响评估结果准确性")
            
            # 从LR生成预测HR
            print("使用模型生成超分辨率预测...")
            # 注意：批处理大小设置为16，可根据GPU内存调整
            batch_size = 16  
            pred_cube = apply_model_to_image(model, lr_cube, PATCH_SIZE_LR, STEP_LR, batch_size, device)
            
            # 确保预测HR和原始HR尺寸一致
            if pred_cube.shape != hr_cube.shape:
                print(f"警告: 预测HR维度{pred_cube.shape}与原始HR维度{hr_cube.shape}不匹配")
                # 裁剪到较小的尺寸
                min_h = min(pred_cube.shape[0], hr_cube.shape[0])
                min_w = min(pred_cube.shape[1], hr_cube.shape[1])
                min_c = min(pred_cube.shape[2], hr_cube.shape[2])
                
                pred_cube = pred_cube[:min_h, :min_w, :min_c]
                hr_cube = hr_cube[:min_h, :min_w, :min_c]
                print(f"将两者裁剪至相同维度: {min_h}x{min_w}x{min_c}")
            
            # 评估结果
            print("开始评估...")
            results = evaluate_msi_cube(hr_cube, pred_cube)
            
            # 生成评估报告
            report_path = generate_evaluation_report(results, args.output_dir, reference_mzs)
            
            print(f"评估完成。平均PSNR: {results['average_metrics']['psnr']:.2f} dB, SSIM: {results['average_metrics']['ssim']:.4f}")
            print(f"详细报告: {report_path}")
            
    except Exception as e:
        print(f"评估过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # 导入仅在主函数中使用的模块
    from datetime import datetime
    main()