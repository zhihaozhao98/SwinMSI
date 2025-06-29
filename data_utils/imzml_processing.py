import os
import glob
import numpy as np
from pyimzml.ImzMLParser import ImzMLParser
from tqdm import tqdm

def pair_files(lr_folder, hr_folder, lr_suffix):
    """
    查找LR文件夹中所有LR文件并在HR文件夹中配对相应的HR文件
    
    参数:
    - lr_folder: 低分辨率文件所在文件夹
    - hr_folder: 高分辨率文件所在文件夹
    - lr_suffix: LR文件的后缀，用于识别LR文件并推断对应的HR文件名
    
    返回:
    - file_pairs: 配对的(hr_path, lr_path)元组列表
    """
    # 检查是否包含方法名的后缀格式
    if "_{method}" in lr_suffix:
        print(f"检测到后缀包含方法标识，正在尝试匹配调整后的文件名")
        # 如果包含方法标识，则尝试简化后缀
        simple_suffix = lr_suffix.replace("_{method}", "")
        lr_files = glob.glob(os.path.join(lr_folder, f"*{simple_suffix}"))
        if not lr_files:
            # 如果找不到简化后缀的文件，回退到原始后缀
            print(f"未找到简化后缀的文件，尝试原始后缀")
            lr_files = glob.glob(os.path.join(lr_folder, f"*{lr_suffix}"))
    else:
        lr_files = glob.glob(os.path.join(lr_folder, f"*{lr_suffix}"))
    
    print(f"在 {lr_folder} 中找到 {len(lr_files)} 个LR文件")
    
    file_pairs = []
    skipped_files = 0
    
    for lr_path in lr_files:
        # 从LR文件名推断HR文件名 - 需要处理多种可能的命名模式
        lr_basename = os.path.basename(lr_path)
        
        # 如果文件名包含下采样标识，则移除它
        if "_downsampled_" in lr_basename:
            # 提取基本文件名，处理不同可能的后缀格式
            base_name = lr_basename.split("_downsampled_")[0] + ".imzML"
        else:
            # 回退方案：尝试直接替换后缀
            base_name = lr_basename.replace(lr_suffix, ".imzML")
        
        # 在HR文件夹中查找对应的HR文件
        hr_path = os.path.join(hr_folder, base_name)
        
        if os.path.exists(hr_path):
            file_pairs.append((hr_path, lr_path))
            print(f"匹配成功: {os.path.basename(hr_path)} <-> {os.path.basename(lr_path)}")
        else:
            print(f"警告: 在 {hr_folder} 中未找到与 {lr_basename} 对应的HR文件")
            skipped_files += 1
    
    print(f"找到 {len(file_pairs)} 对HR/LR文件对，跳过了 {skipped_files} 个找不到匹配的LR文件。")
    return file_pairs

def load_imzml_to_cube(imzml_path, reference_mzs):
    """将imzML文件加载为 (height, width, num_mzs) 的 NumPy 数组"""
    print(f"Loading {os.path.basename(imzml_path)}...")
    try:
        p = ImzMLParser(imzml_path)
    except Exception as e:
        print(f"Error parsing imzml_path: {e}")
        return None, None, None

    if not p.coordinates:
        print(f"Warning: No coordinates found in {imzml_path}. Skipping.")
        return None, None, None

    # 获取图像尺寸 - 找出坐标的最小值和最大值
    x_coords = [coord[0] for coord in p.coordinates]
    y_coords = [coord[1] for coord in p.coordinates]
    
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)
    
    # 计算实际尺寸（包括边界点）
    width = max_x - min_x + 1
    height = max_y - min_y + 1
    
    print(f"图像坐标范围: X[{min_x}-{max_x}], Y[{min_y}-{max_y}], 尺寸: {height}x{width}")
    
    num_mzs = len(reference_mzs)

    # 创建数据立方体，初始化为0
    data_cube = np.zeros((height, width, num_mzs), dtype=np.float32)
    # 创建一个字典，用于快速查找 reference_mzs 的索引
    # Use tolerance for mz matching
    mz_tolerance = 0.01 # Example tolerance, adjust as needed
    mz_map = {}
    sorted_ref_mzs = sorted(reference_mzs)
    for i, ref_mz in enumerate(sorted_ref_mzs):
         mz_map[i] = ref_mz # Store original ref mz

    # Create mz_to_index mapping based on the *original* reference_mzs order
    mz_to_index = {mz: i for i, mz in enumerate(reference_mzs)}
    # We still need sorted list for efficient lookup
    sorted_ref_mzs = sorted(reference_mzs)

    # 填充数据立方体
    for idx, (x, y, z) in enumerate(tqdm(p.coordinates, desc=f"Processing {os.path.basename(imzml_path)}", leave=False)):
        try:
            mzs, intensities = p.getspectrum(idx)
            # Optimize intensity assignment: create a temporary sparse structure or dict
            pixel_intensities = {} # mz_index: intensity
            for mz, intensity in zip(mzs, intensities):
                # Find closest reference mz within tolerance
                # Use bisect_left for potentially faster search on sorted mzs
                import bisect
                pos = bisect.bisect_left(sorted_ref_mzs, mz - mz_tolerance)
                found_match = False
                while pos < len(sorted_ref_mzs) and sorted_ref_mzs[pos] <= mz + mz_tolerance:
                     ref_mz_match = sorted_ref_mzs[pos]
                     if ref_mz_match in mz_to_index: # Check if this mz exists in the original index map
                         mz_idx = mz_to_index[ref_mz_match]
                         # Assign intensity (handle potential multiple matches to the same ref mz if needed)
                         if mz_idx not in pixel_intensities:
                              pixel_intensities[mz_idx] = intensity
                         else:
                              # Strategy for multiple matches (e.g., sum, max, average)
                              pixel_intensities[mz_idx] += intensity # Example: Sum intensities
                         found_match = True
                         # Decide if you want the first match or best match within tolerance
                         break # Take the first match for simplicity
                     pos += 1

            # 将原始坐标减去最小值来获取偏移量
            cube_y = y - min_y
            cube_x = x - min_x
            
            # 确保坐标在有效范围内
            if 0 <= cube_y < height and 0 <= cube_x < width:
                for mz_idx, intensity in pixel_intensities.items():
                    data_cube[cube_y, cube_x, mz_idx] = intensity
            else:
                print(f"警告: 坐标 ({x},{y}) 超出计算范围 ([0-{width-1}],[0-{height-1}])")

        except Exception as e:
            print(f"Error processing pixel {idx} (coord: {x},{y},{z}) in {os.path.basename(imzml_path)}: {e}")
            continue

    return data_cube, height, width

def adjust_dimensions_for_superres(lr_cube, hr_cube=None, downsample_factor=2, mode='both'):
    """
    调整LR和/或HR数据立方体的尺寸，确保符合超分辨率重建的要求

    参数:
    - lr_cube: 低分辨率数据立方体 (height, width, channels)
    - hr_cube: 高分辨率数据立方体 (height, width, channels)，可以为None
    - downsample_factor: 下采样因子，默认为2
    - mode: 调整模式，可选'crop'(裁剪)、'resize'(插值)、'pad'(填充)、'both'(智能选择)

    返回:
    - adjusted_lr_cube: 调整后的LR数据立方体
    - adjusted_hr_cube: 调整后的HR数据立方体，如果输入为None则返回None
    - adjustment_info: 包含调整信息的字典
    """
    if lr_cube is None:
        return None, None, {"success": False, "message": "LR cube is None"}

    lr_h, lr_w, lr_c = lr_cube.shape
    hr_h, hr_w, hr_c = (0, 0, 0) if hr_cube is None else hr_cube.shape

    # 计算理想尺寸
    ideal_hr_h = lr_h * downsample_factor
    ideal_hr_w = lr_w * downsample_factor
    ideal_lr_h = hr_h // downsample_factor if hr_cube is not None else lr_h
    ideal_lr_w = hr_w // downsample_factor if hr_cube is not None else lr_w

    adjustment_info = {
        "success": True,
        "original_lr_shape": (lr_h, lr_w),
        "original_hr_shape": (hr_h, hr_w) if hr_cube is not None else None,
        "method_used": "none"
    }

    # 检查是否需要调整
    needs_adjustment = False
    if hr_cube is not None:
        if hr_h != ideal_hr_h or hr_w != ideal_hr_w:
            needs_adjustment = True
            print(f"尺寸不匹配: HR({hr_h},{hr_w}), LR({lr_h},{lr_w}), 期望HR({ideal_hr_h},{ideal_hr_w})")
        if lr_h != ideal_lr_h or lr_w != ideal_lr_w:
             # This implies the LR cube doesn't match the downscaled HR. Less common if LR is generated from HR.
             # We prioritize making HR match LR * factor.
             print(f"尺寸不匹配: LR({lr_h},{lr_w}), HR({hr_h},{hr_w}), 期望LR({ideal_lr_h},{ideal_lr_w}) based on HR")

    if not needs_adjustment:
        # 只有LR或者HR已经是理想尺寸
        adjusted_lr_cube = lr_cube
        adjusted_hr_cube = hr_cube
    else:
        # 需要调整 - 首先检查尺寸关系
        hr_lr_ratio_h = hr_h / lr_h if lr_h > 0 else 0
        hr_lr_ratio_w = hr_w / lr_w if lr_w > 0 else 0

        # 添加详细的比例信息到调整信息中
        adjustment_info["ratios"] = {
            "height_ratio": hr_lr_ratio_h,
            "width_ratio": hr_lr_ratio_w,
            "expected_ratio": downsample_factor
        }

        chosen_mode = mode
        # 智能选择最佳调整策略
        if mode == 'both':
            # 如果比例接近但不完全等于目标比例，自动选择策略
            ratios_close = (abs(hr_lr_ratio_h - downsample_factor) < 0.1 * downsample_factor and # Relative tolerance
                            abs(hr_lr_ratio_w - downsample_factor) < 0.1 * downsample_factor)

            can_crop_hr = (hr_h >= ideal_hr_h and hr_w >= ideal_hr_w)
            # Can we crop LR instead? Less desirable usually.
            # can_crop_lr = (lr_h >= ideal_lr_h and lr_w >= ideal_lr_w)

            if can_crop_hr:
                chosen_mode = 'crop_hr'  # 如果可以裁剪HR来匹配，优先选择
            # elif can_crop_lr: # Avoid cropping LR if possible
            #     chosen_mode = 'crop_lr'
            elif ratios_close and (hr_h > 0 and hr_w > 0): # Check hr dims > 0 before resize
                 # Prefer resizing HR if dimensions are close but not exact crop targets
                 # Check if resize is feasible (needs skimage)
                 try:
                      from skimage.transform import resize
                      chosen_mode = 'resize_hr'
                 except ImportError:
                      print("Scikit-image not found, cannot use resize. Falling back...")
                      # Fallback: Try padding if necessary, otherwise fail
                      if hr_h < ideal_hr_h or hr_w < ideal_hr_w:
                           chosen_mode = 'pad_hr' # Need a general pad strategy
                      else:
                           # Should have been covered by crop_hr, but as fallback
                           chosen_mode = 'fail'

            elif hr_h < ideal_hr_h or hr_w < ideal_hr_w:
                 chosen_mode = 'pad_hr' # Need padding
            else:
                 # Ratios not close, cannot crop perfectly, cannot resize (or not chosen), cannot pad
                 chosen_mode = 'fail' # Or a more specific crop like crop_hr_height/width if only one dim is off

            adjustment_info["auto_chosen_mode"] = chosen_mode
            print(f"自动选择调整模式: {chosen_mode}")


        # 执行选定的调整策略
        if chosen_mode == 'crop_hr':
            print(f"Cropping HR from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)}")
            adjusted_hr_cube = hr_cube[:ideal_hr_h, :ideal_hr_w, :]
            adjusted_lr_cube = lr_cube
            adjustment_info["method_used"] = "crop_hr"
            adjustment_info["crop_details"] = f"HR cropped from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)}"

        elif chosen_mode == 'resize_hr':
            try:
                from skimage.transform import resize
                print(f"Resizing HR from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)} using bilinear interpolation")
                adjusted_hr_cube = np.zeros((ideal_hr_h, ideal_hr_w, hr_c), dtype=hr_cube.dtype)
                for i in tqdm(range(hr_c), desc="Resizing HR channels", leave=False):
                    adjusted_hr_cube[:, :, i] = resize(
                        hr_cube[:, :, i],
                        (ideal_hr_h, ideal_hr_w),
                        order=1,  # Bilinear
                        anti_aliasing=True,
                        preserve_range=True # Important for intensity data
                    )
                adjusted_lr_cube = lr_cube
                adjustment_info["method_used"] = "resize_hr"
                adjustment_info["resize_details"] = f"HR resized from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)}"
            except ImportError:
                 print("Error: Scikit-image needed for resize_hr mode.")
                 return lr_cube, hr_cube, {**adjustment_info, "success": False, "message": "Resize failed (skimage missing)"}
            except Exception as e:
                 print(f"Error during HR resize: {e}")
                 return lr_cube, hr_cube, {**adjustment_info, "success": False, "message": f"Resize failed: {e}"}


        elif chosen_mode == 'pad_hr':
             # Pad HR to match ideal dimensions
             pad_h_after = ideal_hr_h - hr_h
             pad_w_after = ideal_hr_w - hr_w
             if pad_h_after < 0 or pad_w_after < 0:
                  print(f"Error: Padding calculated incorrectly ({pad_h_after}, {pad_w_after}). Should be non-negative.")
                  return lr_cube, hr_cube, {**adjustment_info, "success": False, "message": "Padding calculation error"}

             print(f"Padding HR from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)} with zeros")
             # Using (before, after) padding format for each axis (height, width, channel)
             padding = ((0, pad_h_after), (0, pad_w_after), (0, 0))
             adjusted_hr_cube = np.pad(hr_cube, padding, mode='constant', constant_values=0)
             adjusted_lr_cube = lr_cube
             adjustment_info["method_used"] = "pad_hr"
             adjustment_info["pad_details"] = f"HR padded from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)}"

        # Specific dimension crop/pad could be added here if needed as fallbacks

        else: # Includes 'fail' or unhandled modes
            print(f"无法处理的尺寸不匹配情况或不支持的模式: {chosen_mode}")
            return lr_cube, hr_cube, {
                **adjustment_info,
                "success": False,
                "message": f"尺寸调整失败，模式: {chosen_mode}",
            }

    # Final check of dimensions
    final_lr_shape = adjusted_lr_cube.shape[:2] if adjusted_lr_cube is not None else None
    final_hr_shape = adjusted_hr_cube.shape[:2] if adjusted_hr_cube is not None else None
    adjustment_info["final_lr_shape"] = final_lr_shape
    adjustment_info["final_hr_shape"] = final_hr_shape

    # Verify final HR/LR relationship
    if final_lr_shape and final_hr_shape:
         if final_hr_shape[0] != final_lr_shape[0] * downsample_factor or \
            final_hr_shape[1] != final_lr_shape[1] * downsample_factor:
              print(f"警告: 调整后尺寸仍然不完全匹配期望比例! Final HR: {final_hr_shape}, Final LR: {final_lr_shape}, Factor: {downsample_factor}")
              adjustment_info["warning"] = "Final dimensions mismatch expected ratio"

    return adjusted_lr_cube, adjusted_hr_cube, adjustment_info