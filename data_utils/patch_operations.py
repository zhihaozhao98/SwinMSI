import numpy as np
from scipy import ndimage
from config import (PATCH_LR_MIN_NONZERO_RATIO, PATCH_LR_MIN_INTENSITY_THRESHOLD,
                    PATCH_LR_MAX_INTENSITY_THRESHOLD, PATCH_MIN_CONNECTED_COMPONENT_SIZE, PATCH_MIN_MAX_COMPONENT_RATIO)


def patch_has_sufficient_data(patch, min_nonzero_ratio, min_intensity_threshold, max_intensity_threshold,
                              min_connected_component_size=50, connectivity=1, min_max_component_ratio=0.3):
    """Decide whether a patch is valid based on non-zero ratio, intensity and connectivity.

    min_max_component_ratio is the minimum fraction of signal pixels that the largest
    connected component must cover. Returns bool.
    """
    if patch is None or patch.size == 0:
        return False
    if np.isnan(patch).any() or np.isinf(patch).any():
        return False

    # intensity gating (an upper threshold of 0/None means no upper bound)
    if max_intensity_threshold is not None and max_intensity_threshold > 0:
        mask = (patch > min_intensity_threshold) & (patch <= max_intensity_threshold)
    else:
        mask = (patch > min_intensity_threshold)
    nonzero_ratio = np.sum(mask) / patch.size
    if nonzero_ratio < min_nonzero_ratio:
        return False

    # connectivity gating: require a large enough connected component
    binary_mask = mask.astype(int)
    labeled_mask, num_components = ndimage.label(binary_mask, structure=ndimage.generate_binary_structure(2, connectivity))
    component_sizes = ndimage.sum(binary_mask, labeled_mask, range(1, num_components + 1))
    if len(component_sizes) == 0 or np.max(component_sizes) < min_connected_component_size:
        return False

    # the largest component must cover a minimum fraction of all signal pixels
    total_signal_pixels = np.sum(binary_mask)
    if total_signal_pixels == 0:
        return False
    max_component_ratio = np.max(component_sizes) / total_signal_pixels
    if max_component_ratio < min_max_component_ratio:
        return False

    return True
