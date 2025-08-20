import os
import glob
import numpy as np
from pyimzml.ImzMLParser import ImzMLParser
from tqdm import tqdm
import pandas as pd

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

def load_imzml_to_cube(imzml_path, reference_mzs, mz_tolerance=0.05):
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

    # ====== 使用与统计阶段相同的聚类方法 ======
    from sklearn.cluster import DBSCAN

    ref_mzs_sorted = np.sort(reference_mzs)
    clustering = DBSCAN(eps=mz_tolerance, min_samples=1).fit(ref_mzs_sorted.reshape(-1, 1))
    unique_labels = np.unique(clustering.labels_)
    clustered_ref_mzs = []
    for label in unique_labels:
        if label != -1:  # 忽略噪声点
            cluster_points = ref_mzs_sorted[clustering.labels_ == label]
            clustered_ref_mzs.append(np.mean(cluster_points))
    reference_mzs = np.array(clustered_ref_mzs)
    print(f"聚类后参考m/z数量: {len(reference_mzs)} (容差: {mz_tolerance})")

    # 获取图像尺寸 - 找出坐标的最小值和最大值
    x_coords = [coord[0] for coord in p.coordinates]
    y_coords = [coord[1] for coord in p.coordinates]
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)
    width = max_x - min_x + 1
    height = max_y - min_y + 1
    print(f"图像坐标范围: X[{min_x}-{max_x}], Y[{min_y}-{max_y}], 尺寸: {height}x{width}")
    num_mzs = len(reference_mzs)

    # 创建数据立方体，初始化为0
    data_cube = np.zeros((height, width, num_mzs), dtype=np.float32)

    # 更新映射关系
    mz_to_index = {mz: i for i, mz in enumerate(reference_mzs)}
    sorted_ref_mzs = sorted(reference_mzs)

    # 填充数据立方体
    for idx, (x, y, z) in enumerate(tqdm(p.coordinates, desc=f"Processing {os.path.basename(imzml_path)}", leave=False)):
        try:
            mzs, intensities = p.getspectrum(idx)
            pixel_intensities = {}
            import bisect
            for mz_val, intensity_val in zip(mzs, intensities):
                idx_left = bisect.bisect_left(sorted_ref_mzs, mz_val - mz_tolerance)
                idx_right = bisect.bisect_right(sorted_ref_mzs, mz_val + mz_tolerance)
                if idx_left < idx_right:
                    candidates = sorted_ref_mzs[idx_left:idx_right]
                    closest_idx = np.argmin(np.abs(candidates - mz_val))
                    ref_mz_match = candidates[closest_idx]
                    # 获取在参考m/z列表中的原始索引
                    ref_idx = np.where(reference_mzs == ref_mz_match)[0][0]
                    # 累加强度（或使用最大强度）
                    if ref_idx not in pixel_intensities:
                        pixel_intensities[ref_idx] = intensity_val
                    else:
                        pixel_intensities[ref_idx] = max(pixel_intensities[ref_idx], intensity_val)
            cube_y = y - min_y
            cube_x = x - min_x
            if 0 <= cube_y < height and 0 <= cube_x < width:
                for mz_idx, intensity in pixel_intensities.items():
                    data_cube[cube_y, cube_x, mz_idx] = intensity
            else:
                print(f"警告: 坐标 ({x},{y}) 超出计算范围 ([0-{width-1}],[0-{height-1}])")
        except Exception as e:
            print(f"Error processing pixel {idx} (coord: {x},{y},{z}) in {os.path.basename(imzml_path)}: {e}")
            continue

    # 检查imzML实际m/z分布
    all_mzs = []
    for idx in range(min(10, len(p.coordinates))):  # 只采样前10个像素
        mzs, _ = p.getspectrum(idx)
        all_mzs.extend(mzs)
    all_mzs = np.array(all_mzs)
    if len(all_mzs) > 0:
        print(f"imzML文件 {os.path.basename(imzml_path)} 采样像素的m/z范围: [{all_mzs.min():.4f}, {all_mzs.max():.4f}]")
        print(f"参考m/z范围: [{np.min(reference_mzs):.4f}, {np.max(reference_mzs):.4f}]")
        
        # 确定文件m/z范围
        file_mz_min = np.min(all_mzs)
        file_mz_max = np.max(all_mzs)
        # 只考虑文件m/z范围加容差内的参考m/z
        ref_mzs_in_range = reference_mzs[
            (reference_mzs >= file_mz_min - mz_tolerance) & 
            (reference_mzs <= file_mz_max + mz_tolerance)
        ]
        # 计算最小距离，仅限范围内的参考m/z
        min_dists = []
        for ref_mz in ref_mzs_in_range:
            abs_dists = np.abs(all_mzs - ref_mz)
            min_dist = abs_dists.min()
            if min_dist <= mz_tolerance:
                min_dists.append(min_dist)
        min_dists = np.array(min_dists) if min_dists else np.array([])
        # 输出统计信息
        print(f"参考m/z在文件m/z范围内的数量: {len(ref_mzs_in_range)}")
        if len(min_dists) > 0:
            print(f"参考m/z与imzML实际m/z的最小距离统计 (在范围内且小于容差): "
                  f"min={np.min(min_dists):.4g}, max={np.max(min_dists):.4g}, mean={np.mean(min_dists):.4g}")
        else:
            print("没有参考m/z在文件m/z范围内且匹配容差。")
    # 打印cube的强度范围
    print(f"cube强度范围: min={data_cube.min():.4g}, max={data_cube.max():.4g}")

    return data_cube, height, width

def load_csv_to_cube(folder_path, mz_list):
    """
    从指定文件夹加载所有m/z通道的csv文件，拼接为cube
    每个csv文件名为"{mz}.csv"，内容为二维强度矩阵
    返回: cube (H, W, C), H, W
    """
    print(f"从CSV文件夹加载cube: {folder_path}")
    cube_list = []
    for mz in mz_list:
        csv_path = os.path.join(folder_path, f"{mz}.csv")
        if not os.path.exists(csv_path):
            print(f"警告: 未找到 {csv_path}，用全零填充")
            data = np.zeros_like(cube_list[0]) if cube_list else None
        else:
            data = pd.read_csv(csv_path, header=None).values
            print(f"读取 {csv_path}，shape={data.shape}")
        cube_list.append(data)
    # 检查所有通道shape一致
    shapes = [arr.shape for arr in cube_list if arr is not None]
    if len(set(shapes)) > 1:
        raise ValueError(f"CSV通道shape不一致: {shapes}")
    cube = np.stack(cube_list, axis=-1)
    h, w = cube.shape[:2]
    print(f"拼接完成cube, shape={cube.shape}")
    return cube, h, w

def adjust_dimensions_for_superres(lr_cube, hr_cube=None, downsample_factor=2, mode='both'):
    """
    调整LR和/或HR数据立方体的尺寸，确保符合超分辨率重建的要求
    强制确保HR尺寸是LR尺寸的精确整数倍
    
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

    # 计算理想尺寸 - 确保是整数倍关系
    ideal_hr_h = lr_h * downsample_factor
    ideal_hr_w = lr_w * downsample_factor
    
    # 如果提供HR，确保其尺寸是下采样因子的整数倍
    if hr_cube is not None:
        # 对齐HR尺寸到最接近的整数倍
        aligned_hr_h = (hr_h // downsample_factor) * downsample_factor
        aligned_hr_w = (hr_w // downsample_factor) * downsample_factor
        
        # 如果需要对HR进行尺寸调整
        if aligned_hr_h != hr_h or aligned_hr_w != hr_w:
            print(f"对齐HR尺寸: 从 ({hr_h}, {hr_w}) 到 ({aligned_hr_h}, {aligned_hr_w})")
            hr_cube = hr_cube[:aligned_hr_h, :aligned_hr_w, :]
            hr_h, hr_w = aligned_hr_h, aligned_hr_w

    # 计算理想的LR尺寸（基于调整后的HR）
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
            # 优先选择裁剪HR
            can_crop_hr = (hr_h >= ideal_hr_h and hr_w >= ideal_hr_w)
            can_crop_lr = (lr_h >= ideal_lr_h and lr_w >= ideal_lr_w)
            
            # 优先裁剪HR，其次裁剪LR
            if can_crop_hr:
                chosen_mode = 'crop_hr'
            elif can_crop_lr:
                chosen_mode = 'crop_lr'
            else:
                # 如果无法裁剪，尝试调整大小
                try:
                    from skimage.transform import resize
                    chosen_mode = 'resize_hr'
                except ImportError:
                    # 回退到填充
                    if hr_h < ideal_hr_h or hr_w < ideal_hr_w:
                        chosen_mode = 'pad_hr'
                    else:
                        chosen_mode = 'fail'

            adjustment_info["auto_chosen_mode"] = chosen_mode
            print(f"自动选择调整模式: {chosen_mode}")

        # 执行选定的调整策略
        if chosen_mode == 'crop_hr':
            print(f"裁剪HR: 从 {(hr_h, hr_w)} 到 {(ideal_hr_h, ideal_hr_w)}")
            adjusted_hr_cube = hr_cube[:ideal_hr_h, :ideal_hr_w, :]
            adjusted_lr_cube = lr_cube
            adjustment_info["method_used"] = "crop_hr"
            adjustment_info["crop_details"] = f"HR cropped from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)}"

        elif chosen_mode == 'crop_lr':
            print(f"裁剪LR: 从 {(lr_h, lr_w)} 到 {(ideal_lr_h, ideal_lr_w)}")
            adjusted_lr_cube = lr_cube[:ideal_lr_h, :ideal_lr_w, :]
            adjusted_hr_cube = hr_cube
            adjustment_info["method_used"] = "crop_lr"
            adjustment_info["crop_details"] = f"LR cropped from {(lr_h, lr_w)} to {(ideal_lr_h, ideal_lr_w)}"
            
        elif chosen_mode == 'resize_hr':
            try:
                from skimage.transform import resize
                print(f"调整HR大小: 从 {(hr_h, hr_w)} 到 {(ideal_hr_h, ideal_hr_w)} (双线性插值)")
                adjusted_hr_cube = np.zeros((ideal_hr_h, ideal_hr_w, hr_c), dtype=hr_cube.dtype)
                for i in tqdm(range(hr_c), desc="调整HR通道大小", leave=False):
                    adjusted_hr_cube[:, :, i] = resize(
                        hr_cube[:, :, i],
                        (ideal_hr_h, ideal_hr_w),
                        order=1,  # 双线性
                        anti_aliasing=True,
                        preserve_range=True
                    )
                adjusted_lr_cube = lr_cube
                adjustment_info["method_used"] = "resize_hr"
                adjustment_info["resize_details"] = f"HR resized from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)}"
            except ImportError:
                 print("错误: 需要Scikit-image库来调整大小")
                 return lr_cube, hr_cube, {**adjustment_info, "success": False, "message": "调整大小失败 (缺少skimage)"}
            except Exception as e:
                 print(f"调整HR大小时出错: {e}")
                 return lr_cube, hr_cube, {**adjustment_info, "success": False, "message": f"调整大小失败: {e}"}

        elif chosen_mode == 'pad_hr':
             # 填充HR以匹配理想尺寸
             pad_h_after = ideal_hr_h - hr_h
             pad_w_after = ideal_hr_w - hr_w
             if pad_h_after < 0 or pad_w_after < 0:
                  print(f"错误: 填充计算错误 ({pad_h_after}, {pad_w_after})")
                  return lr_cube, hr_cube, {**adjustment_info, "success": False, "message": "填充计算错误"}

             print(f"填充HR: 从 {(hr_h, hr_w)} 到 {(ideal_hr_h, ideal_hr_w)} (用零填充)")
             padding = ((0, pad_h_after), (0, pad_w_after), (0, 0))
             adjusted_hr_cube = np.pad(hr_cube, padding, mode='constant', constant_values=0)
             adjusted_lr_cube = lr_cube
             adjustment_info["method_used"] = "pad_hr"
             adjustment_info["pad_details"] = f"HR padded from {(hr_h, hr_w)} to {(ideal_hr_h, ideal_hr_w)}"

        else: # 包括'fail'或其他未处理模式
            print(f"无法处理尺寸不匹配或不支持的模式: {chosen_mode}")
            return lr_cube, hr_cube, {
                **adjustment_info,
                "success": False,
                "message": f"尺寸调整失败，模式: {chosen_mode}",
            }

    # 最终尺寸检查
    final_lr_shape = adjusted_lr_cube.shape[:2] if adjusted_lr_cube is not None else None
    final_hr_shape = adjusted_hr_cube.shape[:2] if adjusted_hr_cube is not None else None
    adjustment_info["final_lr_shape"] = final_lr_shape
    adjustment_info["final_hr_shape"] = final_hr_shape

    # 验证最终的HR/LR关系
    if final_lr_shape and final_hr_shape:
        expected_hr_h = final_lr_shape[0] * downsample_factor
        expected_hr_w = final_lr_shape[1] * downsample_factor
        
        if final_hr_shape[0] != expected_hr_h or final_hr_shape[1] != expected_hr_w:
            print(f"警告: 调整后尺寸不完全匹配期望比例! "
                  f"最终 HR: {final_hr_shape}, 最终 LR: {final_lr_shape}, "
                  f"因子: {downsample_factor}, 期望 HR: ({expected_hr_h}, {expected_hr_w})")
            adjustment_info["warning"] = "最终尺寸不匹配期望比例"
        else:
            print(f"尺寸验证成功: HR {final_hr_shape} 是 LR {final_lr_shape} 的 {downsample_factor} 倍")

    return adjusted_lr_cube, adjusted_hr_cube, adjustment_info

def stat_mz_deviation_with_reference(imzml_path, reference_mzs, mz_tolerance=0.05, sample_pixels=100):
    """
    统计imzML文件中每个参考m/z与实际像素m/z的最小距离，仅考虑文件m/z范围内的参考m/z，
    并与cube填充时的容差匹配方式一致。
    
    参数:
    - imzml_path: imzML 文件路径
    - reference_mzs: 参考m/z数组
    - mz_tolerance: m/z容差，默认为0.05
    - sample_pixels: 采样像素数，默认为100
    
    返回:
    - min_dists: 每个参考m/z的最小距离数组（仅限范围内）
    """
    from pyimzml.ImzMLParser import ImzMLParser
    import numpy as np
    import os

    # 解析imzML文件
    p = ImzMLParser(imzml_path)
    coords = p.coordinates
    if not coords:
        print(f"Warning: No coordinates found in {imzml_path}.")
        return None

    # 采样像素
    sample_n = min(sample_pixels, len(coords))
    all_mzs = []
    for idx in range(sample_n):
        mzs, _ = p.getspectrum(idx)
        all_mzs.extend(mzs)
    all_mzs = np.array(all_mzs)
    if len(all_mzs) == 0:
        print("No m/z found in sampled pixels.")
        return None

    # 确定文件m/z范围并过滤参考m/z
    file_mz_min = np.min(all_mzs)
    file_mz_max = np.max(all_mzs)
    # 只考虑文件m/z范围加容差内的参考m/z
    ref_mzs_in_range = reference_mzs[
        (reference_mzs >= file_mz_min - mz_tolerance) & 
        (reference_mzs <= file_mz_max + mz_tolerance)
    ]

    # 计算最小距离，仅限范围内的参考m/z
    min_dists = []
    for ref_mz in ref_mzs_in_range:
        abs_dists = np.abs(all_mzs - ref_mz)
        min_dist = abs_dists.min()
        # 只记录容差内的距离（模拟加载逻辑）
        if min_dist <= mz_tolerance:
            min_dists.append(min_dist)
        # 如果超出容差，不记录（或记录为容差上限，视需求而定）

    min_dists = np.array(min_dists) if min_dists else np.array([])

    # 输出统计信息
    print(f"imzML文件 {os.path.basename(imzml_path)} 采样像素的m/z范围: [{file_mz_min:.4f}, {file_mz_max:.4f}]")
    print(f"参考m/z范围（完整）: [{np.min(reference_mzs):.4f}, {np.max(reference_mzs):.4f}]")
    print(f"参考m/z在文件m/z范围内的数量: {len(ref_mzs_in_range)}")
    if len(min_dists) > 0:
        print(f"参考m/z与imzML实际m/z的最小距离统计 (在范围内且小于容差): "
              f"min={np.min(min_dists):.4g}, max={np.max(min_dists):.4g}, mean={np.mean(min_dists):.4g}")
    else:
        print("没有参考m/z在文件m/z范围内且匹配容差。")
    return min_dists

def bin_mzs(mz_array, bin_width=0.01):
    """对m/z值进行binning处理，减少唯一值数量"""
    return np.round(mz_array / bin_width) * bin_width

def calculate_expected_patches(h, w, patch_size, step, with_padding=False):
    """计算期望的patch数量"""
    if with_padding:
        patch_rows = (h + step - 1) // step
        patch_cols = (w + step - 1) // step
    else:
        patch_rows = max(0, (h - patch_size) // step + 1)
        patch_cols = max(0, (w - patch_size) // step + 1)
    expected_patches = patch_rows * patch_cols
    return expected_patches, patch_rows, patch_cols