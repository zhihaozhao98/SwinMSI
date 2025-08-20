import numpy as np
import gc
from skimage.util import view_as_windows
from config import (
    MZ_CHANNEL_BATCH_SIZE,
    PATCH_HR_MIN_NONZERO_RATIO, PATCH_HR_MIN_INTENSITY_THRESHOLD, PATCH_HR_MAX_INTENSITY_THRESHOLD,
    PATCH_LR_MIN_NONZERO_RATIO, PATCH_LR_MIN_INTENSITY_THRESHOLD, PATCH_LR_MAX_INTENSITY_THRESHOLD
)
import math
from tqdm import tqdm

def calculate_expected_patches(image_height, image_width, patch_size, step, with_padding=True):
    """
    计算给定参数下期望的patches数量，确保提取和重建使用一致的计算方法

    参数:
    - image_height: 图像高度
    - image_width: 图像宽度
    - patch_size: patch的大小
    - step: 步长
    - with_padding: 是否考虑填充 (默认为True，与extract_patches_overlapping一致)

    返回:
    - 期望的patches数量 (int)
    - 计算的patches行数 (int)
    - 计算的patches列数 (int)
    """
    # 如果考虑填充 (提取时使用了填充)
    if with_padding:
        # 计算填充量
        pad_h = patch_size // 2
        pad_w = patch_size // 2

        # 计算填充后的尺寸
        padded_h = image_height + 2 * pad_h
        padded_w = image_width + 2 * pad_w

        # 在填充图像上计算patches数量
        patches_h = (padded_h - patch_size) // step + 1
        patches_w = (padded_w - patch_size) // step + 1
    else:
        # 不考虑填充，直接在原始图像上计算
        patches_h = max(0, (image_height - patch_size) // step + 1)
        patches_w = max(0, (image_width - patch_size) // step + 1)

    total_patches = patches_h * patches_w
    return total_patches, patches_h, patches_w

def extract_paired_patches(hr_cube, lr_cube, hr_patch_size, lr_patch_size, 
                           hr_step, lr_step, downsample_factor, batch_size=10, debug=False):
    """
    同时从HR和LR数据立方体提取对应的patch对，确保空间位置一一对应
    改进版：使用实际计算的HR/LR比例而非固定下采样因子
    
    参数:
    - hr_cube: 高分辨率数据立方体 (height, width, channels)
    - lr_cube: 低分辨率数据立方体 (height, width, channels)
    - hr_patch_size: HR patch的大小
    - lr_patch_size: LR patch的大小
    - hr_step: HR步长
    - lr_step: LR步长
    - downsample_factor: 下采样因子（参考值）
    - batch_size: 批处理大小
    - debug: 是否开启调试信息
    
    返回:
    - hr_patches: HR patches列表
    - lr_patches: LR patches列表
    - positions: 位置信息列表 [(hr_y, hr_x, channel_idx, lr_y, lr_x), ...]
    """
    if hr_cube is None or lr_cube is None or len(hr_cube.shape) < 3 or len(lr_cube.shape) < 3:
        raise ValueError("Invalid input data cube")
    
    hr_h, hr_w, c = hr_cube.shape
    lr_h, lr_w, _ = lr_cube.shape
    
    # 计算实际的HR和LR尺寸比例，而非使用理论下采样因子
    hr_lr_h_ratio = hr_h / lr_h
    hr_lr_w_ratio = hr_w / lr_w
    
    # 验证HR和LR尺寸关系
    if debug:
        print(f"HR尺寸: {hr_h}x{hr_w}, LR尺寸: {lr_h}x{lr_w}")
        print(f"实际比例 - 行: {hr_lr_h_ratio:.2f}, 列: {hr_lr_w_ratio:.2f}")
        print(f"参考下采样因子: {downsample_factor}")
        
        # 检查数据基本特性
        hr_nonzero = np.count_nonzero(hr_cube > 1e-7)
        lr_nonzero = np.count_nonzero(lr_cube > 1e-7)
        print(f"HR非零元素: {hr_nonzero}/{hr_cube.size} ({hr_nonzero/hr_cube.size:.6f})")
        print(f"LR非零元素: {lr_nonzero}/{lr_cube.size} ({lr_nonzero/lr_cube.size:.6f})")
    
    if abs(hr_lr_h_ratio - downsample_factor) > 0.5 or abs(hr_lr_w_ratio - downsample_factor) > 0.5:
        print(f"警告: HR和LR尺寸关系与下采样因子 {downsample_factor} 相差较大")
        print(f"实际比例 - 行: {hr_lr_h_ratio:.2f}, 列: {hr_lr_w_ratio:.2f}")
        print(f"将使用实际比例而非理论下采样因子")
    
    # 初始化列表
    hr_patches = []
    lr_patches = []
    positions = []
    
    # 计算总批次数
    total_batches = math.ceil(c / batch_size)
    
    # 计算HR可以提取的patch数
    hr_rows = max(0, (hr_h - hr_patch_size) // hr_step + 1)
    hr_cols = max(0, (hr_w - hr_patch_size) // hr_step + 1)
    
    if debug:
        print(f"计算得到的HR grid: {hr_rows}x{hr_cols} = {hr_rows*hr_cols} patches")
    
    # 创建HR patch位置网格
    hr_positions = []
    for i in range(hr_rows):
        y = min(i * hr_step, hr_h - hr_patch_size)
        for j in range(hr_cols):
            x = min(j * hr_step, hr_w - hr_patch_size)
            hr_positions.append((y, x))
    
    # 跟踪统计信息
    valid_channels = 0
    skipped_channels = 0
    valid_patches = 0
    failed_hr_checks = 0
    failed_lr_checks = 0
    boundary_issues = 0
    
    # 新增：用于随机打印patch统计的索引
    import random
    print_indices = set(random.sample(range(hr_rows * hr_cols), min(5, hr_rows * hr_cols))) if hr_rows * hr_cols > 0 else set()
    print_count = 0

    # 对每个通道批次提取patch对
    for batch_idx in tqdm(range(total_batches), desc=f"提取HR-LR patch对", leave=False):
        # 计算当前批次的通道范围
        start_ch = batch_idx * batch_size
        end_ch = min((batch_idx + 1) * batch_size, c)
        
        # 提取当前批次的通道
        hr_batch = hr_cube[:, :, start_ch:end_ch]
        lr_batch = lr_cube[:, :, start_ch:end_ch]
        
        # 对于每个通道提取patch对
        for ch_idx in range(end_ch - start_ch):
            hr_data = hr_batch[:, :, ch_idx]
            lr_data = lr_batch[:, :, ch_idx]
            
            # 跳过全为0或接近为0的通道
            hr_max = np.max(hr_data)
            lr_max = np.max(lr_data)
            if hr_max <= 1e-7 or lr_max <= 1e-7:
                skipped_channels += 1
                continue
                
            valid_channels += 1
            
            # 对于每个HR位置，提取对应的HR和LR patch
            for idx_hr_pos, (hr_y, hr_x) in enumerate(hr_positions):
                # 提取HR patch
                hr_patch = hr_data[hr_y:hr_y+hr_patch_size, hr_x:hr_x+hr_patch_size].copy()
                
                # 使用实际比例计算对应的LR位置
                lr_y = int(hr_y / hr_lr_h_ratio)
                lr_x = int(hr_x / hr_lr_w_ratio)
                
                # 确保LR patch不会超出边界
                if lr_y + lr_patch_size <= lr_h and lr_x + lr_patch_size <= lr_w:
                    # 提取LR patch
                    lr_patch = lr_data[lr_y:lr_y+lr_patch_size, lr_x:lr_x+lr_patch_size].copy()
                    
                    # 使用阈值检查patch有效性
                    hr_valid = patch_has_sufficient_data(
                        hr_patch,
                        PATCH_HR_MIN_NONZERO_RATIO,
                        PATCH_HR_MIN_INTENSITY_THRESHOLD,
                        PATCH_HR_MAX_INTENSITY_THRESHOLD
                    )
                    lr_valid = patch_has_sufficient_data(
                        lr_patch,
                        PATCH_LR_MIN_NONZERO_RATIO,
                        PATCH_LR_MIN_INTENSITY_THRESHOLD,
                        PATCH_LR_MAX_INTENSITY_THRESHOLD
                    )
                    
                    # 仅添加两者都含有有效数据的patch对
                    if hr_valid and lr_valid:
                        # 只对前5个随机patch对打印信息
                        if print_count < 5 and idx_hr_pos in print_indices:
                            print(f"HR patch max: {hr_patch.max():.4g}, min: {hr_patch.min():.4g}")
                            print(f"LR patch max: {lr_patch.max():.4g}, min: {lr_patch.min():.4g}")
                            print_count += 1
                        hr_patches.append(hr_patch)
                        lr_patches.append(lr_patch)
                        positions.append((hr_y, hr_x, start_ch + ch_idx, lr_y, lr_x))
                        valid_patches += 1
                    else:
                        if not hr_valid:
                            failed_hr_checks += 1
                        if not lr_valid:
                            failed_lr_checks += 1
                else:
                    boundary_issues += 1
        
        # 清理当前批次的内存
        del hr_batch, lr_batch
        gc.collect()
    
    if debug or len(hr_patches) == 0:
        print(f"\n处理统计:")
        print(f"  有效通道数: {valid_channels}/{c} (跳过: {skipped_channels})")
        print(f"  边界问题数: {boundary_issues}")
        print(f"  HR patch验证未通过: {failed_hr_checks}")
        print(f"  LR patch验证未通过: {failed_lr_checks}")
        print(f"  提取有效patch对数: {valid_patches}")
    
    if len(hr_patches) == 0:
        print(f"警告: 未提取到任何有效的patch对，检查输入数据。")
        
        # 提供诊断信息
        if debug:
            # 尝试采样数据查看分布
            sample_channels = min(3, c)
            for ch in range(sample_channels):
                hr_slice = hr_cube[:, :, ch]
                lr_slice = lr_cube[:, :, ch]
                print(f"通道 {ch} 样本:")
                print(f"  HR: 最大值={np.max(hr_slice):.8f}, 非零占比={np.count_nonzero(hr_slice > 1e-7)/hr_slice.size:.6f}")
                print(f"  LR: 最大值={np.max(lr_slice):.8f}, 非零占比={np.count_nonzero(lr_slice > 1e-7)/lr_slice.size:.6f}")
        
        return [], [], []
    
    print(f"成功提取了 {len(hr_patches)} 对HR-LR patches")
    return np.array(hr_patches) if hr_patches else [], np.array(lr_patches) if lr_patches else [], positions

def extract_patches_overlapping(cube, patch_size, step, batch_size=10, is_hr=True):
    """
    从数据立方体提取重叠的patch，使用内存优化的批处理方法
    """
    if cube is None or len(cube.shape) < 3:
        raise ValueError("Invalid input data cube")
        
    h, w, c = cube.shape
    patches = []
    positions = []
    
    # 计算总批次数
    total_batches = math.ceil(c / batch_size)
    
    # 对每个通道批次提取patch
    for batch_idx in tqdm(range(total_batches), desc=f"提取patches (size={patch_size}, step={step})", leave=False):
        # 计算当前批次的通道范围
        start_ch = batch_idx * batch_size
        end_ch = min((batch_idx + 1) * batch_size, c)
        
        # 仅提取当前批次的通道
        batch_cube = cube[:, :, start_ch:end_ch]
        
        # 对于每个通道提取patch
        for channel_idx in range(end_ch - start_ch):
            channel_data = batch_cube[:, :, channel_idx]
            
            # 跳过全为0的通道
            if np.max(channel_data) <= 1e-7:
                continue
                
            # 计算可以提取的patch数
            rows = (h - patch_size) // step + 1 + ((h - patch_size) % step > 0)
            cols = (w - patch_size) // step + 1 + ((w - patch_size) % step > 0)
            
            # 提取当前通道的所有patch
            for i in range(rows):
                y = min(i * step, h - patch_size)
                for j in range(cols):
                    x = min(j * step, w - patch_size)
                    patch = channel_data[y:y+patch_size, x:x+patch_size].copy()
                    
                    # 仅添加含有有效数据的patch
                    # 使用统一的patch筛选函数
                    if is_hr:
                        valid = patch_has_sufficient_data(
                            patch,
                            PATCH_HR_MIN_NONZERO_RATIO,
                            PATCH_HR_MIN_INTENSITY_THRESHOLD,
                            PATCH_HR_MAX_INTENSITY_THRESHOLD
                        )
                    else:
                        valid = patch_has_sufficient_data(
                            patch,
                            PATCH_LR_MIN_NONZERO_RATIO,
                            PATCH_LR_MIN_INTENSITY_THRESHOLD,
                            PATCH_LR_MAX_INTENSITY_THRESHOLD
                        )
                    if valid:
                        patches.append(patch)
                        positions.append((y, x, start_ch + channel_idx))
        
        # 清理当前批次的内存
        del batch_cube
        gc.collect()
    
    if len(patches) == 0:
        print(f"警告: 未提取到任何有效的patches，检查输入数据立方体 (形状={cube.shape})，patch_size={patch_size}, step={step}")
        return [], []
        
    return np.array(patches), positions

def reconstruct_from_patches_avg(patches, original_shape, patch_size, step):
    """
    从重叠的patches重建完整图像，在重叠区域使用平均值

    参数:
    - patches: patch列表，每个patch是一个2D numpy数组
    - original_shape: 原始图像的形状 (height, width) 或 (height, width, channels)
    - patch_size: patch的大小
    - step: 提取patches时使用的步长

    返回:
    - 重建后的图像
    """
    # 确定原始图像维度
    if len(original_shape) == 3:
        h, w, _ = original_shape  # 如果包含通道维度
    else:
        h, w = original_shape  # 如果只有空间维度

    # 计算填充量 (与提取时保持一致)
    pad_h = patch_size // 2
    pad_w = patch_size // 2

    # 创建填充后的输出图像和计数矩阵
    padded_h = h + 2 * pad_h
    padded_w = w + 2 * pad_w
    padded_output = np.zeros((padded_h, padded_w), dtype=np.float32)
    weights = np.zeros((padded_h, padded_w), dtype=np.float32)

    # 计算期望的patches数量和网格尺寸
    expected_patches, patch_rows, patch_cols = calculate_expected_patches(
        h, w, patch_size, step, with_padding=True
    )

    if expected_patches != len(patches):
        print(f"警告: patches数量不匹配! 计算期望 {expected_patches}, 实际 {len(patches)}")
        # Attempt to reshape based on actual number of patches if possible
        if patch_rows * patch_cols < len(patches):
            # This case is problematic, might need to skip or error
             print(f"错误：实际patches数量 ({len(patches)}) 大于期望值 ({expected_patches})，无法可靠重建。")
             return None # Or raise an error
        elif patch_rows*patch_cols > len(patches) :
            print("警告：实际 patches 数量小于期望值，可能导致重建图像不完整。尝试继续。")
            # Heuristic: Try to figure out the number of columns based on rows
            if patch_rows > 0:
                patch_cols = len(patches) // patch_rows
                if len(patches) % patch_rows != 0:
                    patch_cols += 1 # Account for potentially incomplete last row
                print(f"调整后尝试使用 {patch_rows} 行, {patch_cols} 列。")
            else:
                print("错误：无法确定patch网格尺寸。")
                return None


    # 遍历所有patches，放置到正确位置并累积权重
    patch_idx = 0
    for i in range(patch_rows):
        for j in range(patch_cols):
            if patch_idx >= len(patches):
                break

            # 计算当前patch在填充画布上的位置
            y_start = i * step
            x_start = j * step

            # 添加patch数据和权重
            padded_output[y_start:y_start+patch_size, x_start:x_start+patch_size] += patches[patch_idx]
            weights[y_start:y_start+patch_size, x_start:x_start+patch_size] += 1

            patch_idx += 1

        if patch_idx >= len(patches):
            break

    # 对重叠区域求平均
    mask = weights > 0
    padded_output[mask] /= weights[mask]

    # 提取原始图像区域
    output = padded_output[pad_h:pad_h+h, pad_w:pad_w+w]

    return output

def patch_has_sufficient_data(patch, min_nonzero_ratio, min_intensity_threshold, max_intensity_threshold):
    """
    判断一个patch是否包含足够的有效数据（参数由调用方指定）
    只要有min_nonzero_ratio比例的像素大于min_intensity_threshold即可
    """
    if patch is None or patch.size == 0:
        return False
    if np.isnan(patch).any() or np.isinf(patch).any():
        return False
    nonzero_ratio = np.sum(patch > min_intensity_threshold) / patch.size
    return nonzero_ratio >= min_nonzero_ratio

def calculate_expected_patches(h, w, patch_size, step, with_padding=False):
    """
    计算给定维度和参数下期望的patch数量
    """
    if with_padding:
        # 如果使用填充，则可能会在边缘额外提取patch
        rows = math.ceil((h - patch_size) / step) + 1
        cols = math.ceil((w - patch_size) / step) + 1
    else:
        # 不使用填充，确保patch完全在图像内
        rows = (h - patch_size) // step + 1 + ((h - patch_size) % step > 0)
        cols = (w - patch_size) // step + 1 + ((w - patch_size) % step > 0)
        
        # 确保不会超出图像边界
        rows = min(rows, (h - patch_size) // step + 1)
        cols = min(cols, (w - patch_size) // step + 1)
    
    return rows * cols, rows, cols

def generate_skip_downsampled_data(hr_cube, factor=2):
    """
    通过跳采样（skip sampling）生成低分辨率数据
    
    参数:
        hr_cube: 高分辨率数据立方体 (height, width, channels)
        factor: 下采样因子，默认为2（每隔一个像素取一个值）
        
    返回:
        lr_cube: 低分辨率数据立方体
    """
    h, w, c = hr_cube.shape
    lr_h, lr_w = h // factor, w // factor
    lr_cube = np.zeros((lr_h, lr_w, c), dtype=hr_cube.dtype)
    
    # 使用跳采样 - 每隔factor个像素取一个值
    for i in range(lr_h):
        for j in range(lr_w):
            lr_cube[i, j, :] = hr_cube[i * factor, j * factor, :]
    
    return lr_cube

def generate_average_downsampled_data(hr_cube, factor=2):
    """
    通过区域平均（average pooling）生成低分辨率数据
    
    参数:
        hr_cube: 高分辨率数据立方体 (height, width, channels)
        factor: 下采样因子，默认为2（2x2区域取平均）
        
    返回:
        lr_cube: 低分辨率数据立方体
    """
    h, w, c = hr_cube.shape
    lr_h, lr_w = h // factor, w // factor
    lr_cube = np.zeros((lr_h, lr_w, c), dtype=hr_cube.dtype)
    
    # 使用区域平均
    for i in range(lr_h):
        for j in range(lr_w):
            area = hr_cube[i*factor:(i+1)*factor, j*factor:(j+1)*factor, :]
            lr_cube[i, j, :] = np.mean(area, axis=(0, 1))
    
    return lr_cube