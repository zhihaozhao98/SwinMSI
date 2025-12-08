import numpy as np
from scipy import ndimage
from config import (PATCH_LR_MIN_NONZERO_RATIO, PATCH_LR_MIN_INTENSITY_THRESHOLD,
                    PATCH_LR_MAX_INTENSITY_THRESHOLD, PATCH_MIN_CONNECTED_COMPONENT_SIZE, PATCH_MIN_MAX_COMPONENT_RATIO)

def patch_has_sufficient_data(patch, min_nonzero_ratio, min_intensity_threshold, max_intensity_threshold, 
                              min_connected_component_size=50, connectivity=1, min_max_component_ratio=0.1):
    """
    判断patch是否有效：基于非零比例、强度和连通性。
    
    参数:
        patch: numpy array
        min_nonzero_ratio: 非零像素最小比例
        min_intensity_threshold: 最小强度阈值
        max_intensity_threshold: 最大强度阈值
        min_connected_component_size: 最小连通组件大小（像素数）
        connectivity: 连通性（1=4连通，2=8连通）
        min_max_component_ratio: 最大连通组件占总信号像素的最小比例（默认0.1，即10%）
    
    返回: bool
    """
    if patch is None or patch.size == 0:
        return False
    if np.isnan(patch).any() or np.isinf(patch).any():
        return False
    
    # 强度筛选: 支持最大阈值(如果为0或None则视为无上界)
    if max_intensity_threshold is not None and max_intensity_threshold > 0:
        # 只计算处于 (min_intensity_threshold, max_intensity_threshold] 的像素
        mask = (patch > min_intensity_threshold) & (patch <= max_intensity_threshold)
    else:
        # 只计算大于 min_intensity_threshold 的像素
        mask = (patch > min_intensity_threshold)
    nonzero_ratio = np.sum(mask) / patch.size
    if nonzero_ratio < min_nonzero_ratio:
        return False
    
    # 连通性筛选：检查是否有足够大的连通组件
    binary_mask = mask.astype(int)
    labeled_mask, num_components = ndimage.label(binary_mask, structure=ndimage.generate_binary_structure(2, connectivity))
    component_sizes = ndimage.sum(binary_mask, labeled_mask, range(1, num_components + 1))
    
    # 检查是否有至少一个连通组件大于最小大小
    if len(component_sizes) == 0 or np.max(component_sizes) < min_connected_component_size:
        return False
    
    # 检查最大连通组件占信号比例
    total_signal_pixels = np.sum(binary_mask)
    if total_signal_pixels == 0:
        return False
    max_component_ratio = np.max(component_sizes) / total_signal_pixels
    if max_component_ratio < min_max_component_ratio:
        return False
    
    return True