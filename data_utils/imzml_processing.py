import os
import glob
import numpy as np
from pyimzml.ImzMLParser import ImzMLParser
from tqdm import tqdm
import pandas as pd


def pair_files(lr_folder, hr_folder, lr_suffix):
    """Pair every LR file in lr_folder with its corresponding HR file in hr_folder.

    Returns a list of (hr_path, lr_path) tuples.
    """
    if "_{method}" in lr_suffix:
        print("suffix carries a method tag; trying the adjusted filename")
        simple_suffix = lr_suffix.replace("_{method}", "")
        lr_files = glob.glob(os.path.join(lr_folder, f"*{simple_suffix}"))
        if not lr_files:
            print("simplified suffix not found, trying the original suffix")
            lr_files = glob.glob(os.path.join(lr_folder, f"*{lr_suffix}"))
    else:
        lr_files = glob.glob(os.path.join(lr_folder, f"*{lr_suffix}"))

    print(f"found {len(lr_files)} LR files in {lr_folder}")

    file_pairs = []
    skipped_files = 0
    for lr_path in lr_files:
        lr_basename = os.path.basename(lr_path)
        # infer the HR filename from the LR filename
        if "_downsampled_" in lr_basename:
            base_name = lr_basename.split("_downsampled_")[0] + ".imzML"
        else:
            base_name = lr_basename.replace(lr_suffix, ".imzML")

        hr_path = os.path.join(hr_folder, base_name)
        if os.path.exists(hr_path):
            file_pairs.append((hr_path, lr_path))
            print(f"matched: {os.path.basename(hr_path)} <-> {os.path.basename(lr_path)}")
        else:
            print(f"warning: no HR file in {hr_folder} matching {lr_basename}")
            skipped_files += 1

    print(f"paired {len(file_pairs)} HR/LR file(s); skipped {skipped_files} unmatched LR file(s)")
    return file_pairs


def prepare_reference_mzs(reference_mzs, mz_tolerance=0.05):
    """Deduplicate / cluster the reference m/z once so the whole pipeline (HR/LR/all
    files) shares a single channel definition. Returns a sorted float32 array."""
    ref = np.asarray(reference_mzs, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    if ref.size == 0:
        return np.array([], dtype=np.float32)

    ref = np.sort(ref)
    # merge points within mz_tolerance into a single channel
    from sklearn.cluster import DBSCAN
    clustering = DBSCAN(eps=float(mz_tolerance), min_samples=1).fit(ref.reshape(-1, 1))

    out = []
    for label in np.unique(clustering.labels_):
        pts = ref[clustering.labels_ == label]
        out.append(float(np.mean(pts)))
    out = np.array(out, dtype=np.float32)
    out.sort()
    return out


def load_imzml_to_cube(imzml_path, reference_mzs, mz_tolerance=0.05):
    """Load an imzML file into a 3D (H, W, C) ion-image cube on a fixed channel set."""
    try:
        parser = ImzMLParser(imzml_path)
        coordinates = parser.coordinates

        print(f"\n=== loading file: {os.path.basename(imzml_path)} ===")

        max_x = max(coord[0] for coord in coordinates)
        min_x = min(coord[0] for coord in coordinates)
        max_y = max(coord[1] for coord in coordinates)
        min_y = min(coord[1] for coord in coordinates)
        width = max_x - min_x + 1
        height = max_y - min_y + 1

        reference_mzs = np.asarray(reference_mzs, dtype=np.float32)
        num_channels = int(reference_mzs.size)
        cube = np.zeros((height, width, num_channels), dtype=np.float32)
        sample_intensities = []

        for idx, coord in enumerate(tqdm(coordinates, desc=f"Loading {os.path.basename(imzml_path)}")):
            # accept (x, y) or (x, y, z)
            if len(coord) == 2:
                x, y = coord
            else:
                x, y, _z = coord

            mzs, intensities = parser.getspectrum(idx)
            if idx < 100 and len(intensities) > 0:
                sample_intensities.extend(intensities[intensities > 0][:100])

            # match each reference m/z within tolerance (take the max)
            for ref_idx, ref_mz in enumerate(reference_mzs):
                mask = np.abs(mzs - ref_mz) <= mz_tolerance
                if np.any(mask):
                    cube[y - min_y, x - min_x, ref_idx] = np.max(intensities[mask])

        if sample_intensities:
            sample_array = np.array(sample_intensities)
            print("  sampled spectra (first 100):")
            print(f"    - min:    {sample_array.min():.2e}")
            print(f"    - max:    {sample_array.max():.2e}")
            print(f"    - mean:   {sample_array.mean():.2e}")
            print(f"    - median: {np.median(sample_array):.2e}")
            print(f"    - p99:    {np.percentile(sample_array, 99):.2e}")

        cube_non_zero = cube[cube > 0]
        if cube_non_zero.size > 0:
            print("  cube stats:")
            print(f"    - nonzero: {cube_non_zero.size:,}")
            print(f"    - min:     {cube_non_zero.min():.2e}")
            print(f"    - max:     {cube_non_zero.max():.2e}")
            print(f"    - mean:    {cube_non_zero.mean():.2e}")
            print(f"    - median:  {np.median(cube_non_zero):.2e}")

        return cube, height, width

    except Exception as e:
        print(f"error loading imzML file: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None


def load_csv_to_cube(folder_path, mz_list):
    """Load one CSV per m/z channel ("{mz}.csv", a 2D intensity matrix) and stack
    them into a cube (H, W, C). Returns cube, H, W."""
    print(f"loading cube from CSV folder: {folder_path}")
    cube_list = []
    for mz in mz_list:
        csv_path = os.path.join(folder_path, f"{mz}.csv")
        if not os.path.exists(csv_path):
            print(f"warning: {csv_path} not found, filling with zeros")
            data = np.zeros_like(cube_list[0]) if cube_list else None
        else:
            data = pd.read_csv(csv_path, header=None).values
            print(f"read {csv_path}, shape={data.shape}")
        cube_list.append(data)
    shapes = [arr.shape for arr in cube_list if arr is not None]
    if len(set(shapes)) > 1:
        raise ValueError(f"inconsistent CSV channel shapes: {shapes}")
    cube = np.stack(cube_list, axis=-1)
    h, w = cube.shape[:2]
    print(f"assembled cube, shape={cube.shape}")
    return cube, h, w


def adjust_dimensions_for_superres(lr_cube, hr_cube=None, downsample_factor=2, mode='both'):
    """Resize/crop/pad LR and/or HR cubes so HR is an exact integer multiple of LR.

    mode: 'crop' / 'resize' / 'pad' / 'both' (auto-select). Returns
    (adjusted_lr_cube, adjusted_hr_cube, adjustment_info).
    """
    if lr_cube is None:
        return None, None, {"success": False, "message": "LR cube is None"}

    lr_h, lr_w, lr_c = lr_cube.shape
    hr_h, hr_w, hr_c = (0, 0, 0) if hr_cube is None else hr_cube.shape

    ideal_hr_h = lr_h * downsample_factor
    ideal_hr_w = lr_w * downsample_factor

    # align HR to an exact multiple of the downsample factor
    if hr_cube is not None:
        aligned_hr_h = (hr_h // downsample_factor) * downsample_factor
        aligned_hr_w = (hr_w // downsample_factor) * downsample_factor
        if aligned_hr_h != hr_h or aligned_hr_w != hr_w:
            print(f"aligning HR size: from ({hr_h}, {hr_w}) to ({aligned_hr_h}, {aligned_hr_w})")
            hr_cube = hr_cube[:aligned_hr_h, :aligned_hr_w, :]
            hr_h, hr_w = aligned_hr_h, aligned_hr_w

    ideal_lr_h = hr_h // downsample_factor if hr_cube is not None else lr_h
    ideal_lr_w = hr_w // downsample_factor if hr_cube is not None else lr_w

    adjustment_info = {
        "success": True,
        "original_lr_shape": (lr_h, lr_w),
        "original_hr_shape": (hr_h, hr_w) if hr_cube is not None else None,
        "method_used": "none"
    }

    needs_adjustment = False
    if hr_cube is not None:
        if hr_h != ideal_hr_h or hr_w != ideal_hr_w:
            needs_adjustment = True
            print(f"size mismatch: HR({hr_h},{hr_w}), LR({lr_h},{lr_w}), expected HR({ideal_hr_h},{ideal_hr_w})")
        if lr_h != ideal_lr_h or lr_w != ideal_lr_w:
            print(f"size mismatch: LR({lr_h},{lr_w}), HR({hr_h},{hr_w}), expected LR({ideal_lr_h},{ideal_lr_w}) based on HR")

    if not needs_adjustment:
        adjusted_lr_cube = lr_cube
        adjusted_hr_cube = hr_cube
    else:
        hr_lr_ratio_h = hr_h / lr_h if lr_h > 0 else 0
        hr_lr_ratio_w = hr_w / lr_w if lr_w > 0 else 0
        adjustment_info["ratios"] = {
            "height_ratio": hr_lr_ratio_h,
            "width_ratio": hr_lr_ratio_w,
            "expected_ratio": downsample_factor
        }

        chosen_mode = mode
        if mode == 'both':
            # prefer cropping HR, then cropping LR, then resize, then pad
            can_crop_hr = (hr_h >= ideal_hr_h and hr_w >= ideal_hr_w)
            can_crop_lr = (lr_h >= ideal_lr_h and lr_w >= ideal_lr_w)
            if can_crop_hr:
                chosen_mode = 'crop_hr'
            elif can_crop_lr:
                chosen_mode = 'crop_lr'
            else:
                try:
                    from skimage.transform import resize
                    chosen_mode = 'resize_hr'
                except ImportError:
                    if hr_h < ideal_hr_h or hr_w < ideal_hr_w:
                        chosen_mode = 'pad_hr'
                    else:
                        chosen_mode = 'fail'
            adjustment_info["auto_chosen_mode"] = chosen_mode
            print(f"auto-selected adjustment mode: {chosen_mode}")

        elif mode == 'pad':
            chosen_mode = 'pad_hr'
            print(f"mapping 'pad' mode to '{chosen_mode}'")
            if hr_cube is not None:
                pad_h_after = ideal_hr_h - hr_h
                pad_w_after = ideal_hr_w - hr_w
                if pad_h_after < 0 or pad_w_after < 0:
                    print(f"warning: HR({hr_h},{hr_w}) is already larger than ideal({ideal_hr_h},{ideal_hr_w}); no padding needed")
                    print("falling back to auto mode...")
                    mode = 'both'
                    return adjust_dimensions_for_superres(lr_cube, hr_cube, downsample_factor, mode='both')
                print(f"will pad HR: from ({hr_h},{hr_w}) to ({ideal_hr_h},{ideal_hr_w})")

        if chosen_mode == 'crop_hr':
            print(f"cropping HR: from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)}")
            adjusted_hr_cube = hr_cube[:ideal_hr_h, :ideal_hr_w, :]
            adjusted_lr_cube = lr_cube
            adjustment_info["method_used"] = "crop_hr"
            adjustment_info["crop_details"] = f"HR cropped from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)}"

        elif chosen_mode == 'crop_lr':
            print(f"cropping LR: from {(lr_h, lr_w)} to {(ideal_lr_h, ideal_lr_w)}")
            adjusted_lr_cube = lr_cube[:ideal_lr_h, :ideal_lr_w, :]
            adjusted_hr_cube = hr_cube
            adjustment_info["method_used"] = "crop_lr"
            adjustment_info["crop_details"] = f"LR cropped from {(lr_h, lr_w)} to {(ideal_lr_h, ideal_lr_w)}"

        elif chosen_mode == 'resize_hr':
            try:
                from skimage.transform import resize
                print(f"resizing HR: from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)} (bilinear)")
                adjusted_hr_cube = np.zeros((ideal_hr_h, ideal_hr_w, hr_c), dtype=hr_cube.dtype)
                for i in tqdm(range(hr_c), desc="resizing HR channels", leave=False):
                    adjusted_hr_cube[:, :, i] = resize(
                        hr_cube[:, :, i],
                        (ideal_hr_h, ideal_hr_w),
                        order=1,  # bilinear
                        anti_aliasing=True,
                        preserve_range=True
                    )
                adjusted_lr_cube = lr_cube
                adjustment_info["method_used"] = "resize_hr"
                adjustment_info["resize_details"] = f"HR resized from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)}"
            except ImportError:
                print("error: scikit-image is required for resizing")
                return lr_cube, hr_cube, {**adjustment_info, "success": False, "message": "resize failed (missing skimage)"}
            except Exception as e:
                print(f"error resizing HR: {e}")
                return lr_cube, hr_cube, {**adjustment_info, "success": False, "message": f"resize failed: {e}"}

        elif chosen_mode == 'pad_hr':
            pad_h_after = ideal_hr_h - hr_h
            pad_w_after = ideal_hr_w - hr_w
            if pad_h_after < 0 or pad_w_after < 0:
                print(f"error: bad padding amounts ({pad_h_after}, {pad_w_after})")
                return lr_cube, hr_cube, {**adjustment_info, "success": False, "message": "bad padding amounts"}

            print(f"padding HR: from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)} (zeros)")
            padding = ((0, pad_h_after), (0, pad_w_after), (0, 0))
            try:
                adjusted_hr_cube = np.pad(hr_cube, padding, mode='constant', constant_values=0)
                adjusted_lr_cube = lr_cube
                adjustment_info["method_used"] = "pad_hr"
                adjustment_info["pad_details"] = f"HR padded from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)}"
            except Exception as e:
                print(f"error padding HR: {e}")
                print("falling back to auto mode...")
                return adjust_dimensions_for_superres(lr_cube, hr_cube, downsample_factor, mode='both')
        else:  # 'fail' or any unhandled mode
            print(f"cannot handle size mismatch or unsupported mode: {chosen_mode}")
            return lr_cube, hr_cube, {
                **adjustment_info,
                "success": False,
                "message": f"size adjustment failed, mode: {chosen_mode}",
            }

    final_lr_shape = adjusted_lr_cube.shape[:2] if adjusted_lr_cube is not None else None
    final_hr_shape = adjusted_hr_cube.shape[:2] if adjusted_hr_cube is not None else None
    adjustment_info["final_lr_shape"] = final_lr_shape
    adjustment_info["final_hr_shape"] = final_hr_shape

    if final_lr_shape and final_hr_shape:
        expected_hr_h = final_lr_shape[0] * downsample_factor
        expected_hr_w = final_lr_shape[1] * downsample_factor
        if final_hr_shape[0] != expected_hr_h or final_hr_shape[1] != expected_hr_w:
            print(f"warning: adjusted sizes do not match the expected ratio! "
                  f"final HR: {final_hr_shape}, final LR: {final_lr_shape}, "
                  f"factor: {downsample_factor}, expected HR: ({expected_hr_h}, {expected_hr_w})")
            adjustment_info["warning"] = "final size does not match expected ratio"
        else:
            print(f"size check OK: HR {final_hr_shape} is {downsample_factor}x LR {final_lr_shape}")

    return adjusted_lr_cube, adjusted_hr_cube, adjustment_info


def stat_mz_deviation_with_reference(imzml_path, reference_mzs, mz_tolerance=0.05, sample_pixels=100):
    """For each reference m/z within the file's m/z range, report the minimum distance
    to an actual pixel m/z (matching the cube-filling tolerance). Returns the array of
    minimum distances (within range only)."""
    from pyimzml.ImzMLParser import ImzMLParser
    import numpy as np
    import os

    p = ImzMLParser(imzml_path)
    coords = p.coordinates
    if not coords:
        print(f"Warning: No coordinates found in {imzml_path}.")
        return None

    sample_n = min(sample_pixels, len(coords))
    all_mzs = []
    for idx in range(sample_n):
        mzs, _ = p.getspectrum(idx)
        all_mzs.extend(mzs)
    all_mzs = np.array(all_mzs)
    if len(all_mzs) == 0:
        print("No m/z found in sampled pixels.")
        return None

    file_mz_min = np.min(all_mzs)
    file_mz_max = np.max(all_mzs)
    # only reference m/z within the file's m/z range (plus tolerance)
    ref_mzs_in_range = reference_mzs[
        (reference_mzs >= file_mz_min - mz_tolerance) &
        (reference_mzs <= file_mz_max + mz_tolerance)
    ]

    min_dists = []
    for ref_mz in ref_mzs_in_range:
        abs_dists = np.abs(all_mzs - ref_mz)
        min_dist = abs_dists.min()
        if min_dist <= mz_tolerance:
            min_dists.append(min_dist)

    min_dists = np.array(min_dists) if min_dists else np.array([])

    print(f"imzML {os.path.basename(imzml_path)} sampled m/z range: [{file_mz_min:.4f}, {file_mz_max:.4f}]")
    print(f"reference m/z range (full): [{np.min(reference_mzs):.4f}, {np.max(reference_mzs):.4f}]")
    print(f"reference m/z within file range: {len(ref_mzs_in_range)}")
    if len(min_dists) > 0:
        print(f"min distance (in range, within tolerance): "
              f"min={np.min(min_dists):.4g}, max={np.max(min_dists):.4g}, mean={np.mean(min_dists):.4g}")
    else:
        print("no reference m/z within file range and tolerance.")
    return min_dists


def bin_mzs(mz_array, bin_width=0.01):
    """Bin m/z values to reduce the number of unique values."""
    return np.round(mz_array / bin_width) * bin_width


def calculate_expected_patches(h, w, patch_size, step, with_padding=False):
    """Compute the expected number of patches for an image of size (h, w)."""
    if with_padding:
        patch_rows = (h + step - 1) // step
        patch_cols = (w + step - 1) // step
    else:
        patch_rows = max(0, (h - patch_size) // step + 1)
        patch_cols = max(0, (w - patch_size) // step + 1)
    expected_patches = patch_rows * patch_cols
    return expected_patches, patch_rows, patch_cols
