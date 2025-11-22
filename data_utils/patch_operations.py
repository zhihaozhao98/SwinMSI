import numpy as np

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