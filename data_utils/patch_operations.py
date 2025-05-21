import numpy as np
import gc
from skimage.util import view_as_windows
from config import MZ_CHANNEL_BATCH_SIZE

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

def extract_patches_overlapping(data_cube, patch_size, step, batch_size=None):
    """
    从数据立方体中提取指定大小的重叠patches (m/z通道优先)，使用0填充处理边缘。
    增加批处理支持，减少内存消耗。

    参数:
    - data_cube: 输入数据立方体 (height, width, channels)
    - patch_size: patch的大小 (正方形)
    - step: 在提取相邻patch时的步长
    - batch_size: 每次处理的通道数量，默认None表示一次处理所有通道
    """
    if data_cube is None:
        return [], (0, 0, 0)  # Return empty list and original shape

    h, w, c = data_cube.shape
    original_shape = (h, w, c)  # Store original shape before padding

    # --- 计算填充量 ---
    pad_h = patch_size // 2
    pad_w = patch_size // 2

    expected_patches, _, _ = calculate_expected_patches(h, w, patch_size, step)

    # 单个通道提取的patch数量
    patches_per_channel = ((h + 2*pad_h - patch_size) // step + 1) * ((w + 2*pad_w - patch_size) // step + 1)
    approx_memory_per_channel_mb = (patches_per_channel * patch_size * patch_size * 4) / (1024 * 1024)

    # 如果未指定batch_size，则估算一个合适的值
    if batch_size is None:
        # 假设我们最多使用1GB内存
        max_memory_mb = 1000
        batch_size = max(1, int(max_memory_mb / approx_memory_per_channel_mb))
        batch_size = min(batch_size, c)  # 不超过总通道数
        # 使用硬编码值控制batch_size上限
        batch_size = min(batch_size, MZ_CHANNEL_BATCH_SIZE)
        # print(f"自动设置batch_size={batch_size}") # Can be verbose

    patches_list = []

    # 批处理通道
    for batch_start in range(0, c, batch_size):
        batch_end = min(batch_start + batch_size, c)
        batch_patches = []

        # 处理当前批次的通道
        for i in range(batch_start, batch_end):
            channel_image = data_cube[:, :, i]

            # --- 应用反射填充 ---
            padded_channel_image = np.pad(channel_image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)

            # --- 使用 view_as_windows 提取重叠 patches ---
            try:
                patches_ch = view_as_windows(padded_channel_image, (patch_size, patch_size), step=step)

                # 调整形状为 (num_patches, patch_h, patch_w)
                num_patches_h, num_patches_w, _, _ = patches_ch.shape
                patches_ch_flat = patches_ch.reshape(num_patches_h * num_patches_w, patch_size, patch_size)

                # 将patches添加到当前批次列表
                batch_patches.extend(list(patches_ch_flat))

                # 清理中间变量
                del patches_ch, patches_ch_flat

            except MemoryError:
                print(f"警告: 处理通道 {i} 时内存不足，尝试减小batch_size或增加step")
                if len(batch_patches) > 0:
                    print(f"保存当前已提取的 {len(batch_patches)} 个patches")
                    patches_list.extend(batch_patches)
                    batch_patches = []
                continue

        # 将当前批次的patches添加到总列表
        patches_list.extend(batch_patches)
        del batch_patches
        gc.collect()

    return patches_list, original_shape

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

def patch_has_sufficient_data(patch, min_nonzero_ratio=0.0001, min_intensity_threshold=1e-7):
    """
    检查patch是否包含足够的有效数据

    参数:
    - patch: 输入patch (2D numpy数组)
    - min_nonzero_ratio: 最小非零像素比例 (默认5%)
    - min_intensity_threshold: 最小强度阈值，低于此值被视为零 (默认1e-6)

    返回:
    - bool: 如果patch包含足够的有效数据则返回True，否则返回False
    """
    if patch is None or patch.size == 0:
        return False

    # 计算非零像素比例
    nonzero_pixels = np.sum(patch > min_intensity_threshold)
    nonzero_ratio = nonzero_pixels / patch.size

    is_valid = nonzero_ratio >= min_nonzero_ratio

    return is_valid