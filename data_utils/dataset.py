import torch
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader
import os
import pickle
from tqdm import tqdm
import gc
from .imzml_processing import load_imzml_to_cube, adjust_dimensions_for_superres
# 导入配置变量
from config import MZ_CHANNEL_BATCH_SIZE, MAX_PATCHES_PER_FILE

# 导入patch操作函数
from .patch_operations import extract_patches_overlapping, patch_has_sufficient_data, calculate_expected_patches

class MSIPatchDatasetOverlapping(Dataset):
    def __init__(self, file_pairs, reference_mzs,
                 patch_size_lr, patch_size_hr, step_lr, step_hr,
                 downsample_factor,
                 train_ratio=0.7, val_ratio=0.2, random_seed=42,
                 norm_strategy='absolute',
                 global_scale_factor=None,  # 新增：全局缩放因子
                 load_path=None, save_path=None):  
        
        self.global_scale_factor = global_scale_factor  # 新增：存储全局缩放因子        
        self.file_pairs = file_pairs
        self.reference_mzs = reference_mzs
        self.patch_size_lr = patch_size_lr
        self.patch_size_hr = patch_size_hr
        self.step_lr = step_lr
        self.step_hr = step_hr
        self.downsample_factor = downsample_factor
        
        # 新增：归一化策略
        self.norm_strategy = norm_strategy
        print(f"使用归一化策略: {norm_strategy}")
        if norm_strategy == 'absolute':
            print(f"将保留绝对强度信息" + 
                  (f", 全局缩放因子: {global_scale_factor}" if global_scale_factor else ""))
        
        # Store ratios
        if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and (train_ratio + val_ratio) < 1):
             raise ValueError("train_ratio and val_ratio must be between 0 and 1, and their sum must be less than 1.")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = 1.0 - train_ratio - val_ratio # Calculate test ratio
        self.random_seed = random_seed
        self.lr_patches = []
        self.hr_patches = []
        self.original_shapes_hr = {} # key: hr_path, value: shape
        self.original_shapes_lr = {} # key: lr_path, value: shape
    
        # 新增：存储不同级别的归一化参数
        self.image_norm_params = {}  # 图像级归一化参数 {file_path: (min, max)}
        self.channel_norm_params = {}  # 通道级归一化参数 {file_path: {channel_idx: (min, max)}}
        self.patch_source_info = []  # 存储每个patch对应的源文件和m/z通道信息 [(hr_path, lr_path, channel_idx)]
        self.batch_norm_enabled = (norm_strategy == 'batch')  # 是否启用批次级归一化
    
        # MODIFIED: Indices for train, validation, and test sets
        self.train_indices = []
        self.val_indices = []
        self.test_indices = []
    
        # 尝试加载预处理数据，如果失败则重新处理
        if load_path and os.path.exists(load_path):
            load_success = self.load_processed_data(load_path)
            if not load_success:
                print("加载预处理数据失败，将重新处理数据...")
                self._load_and_patch_data()
                self._split_data()
                
                # 如果指定了保存路径，则保存处理好的数据
                if save_path:
                    self.save_processed_data(save_path)
        else:
            # 加载数据并划分训练/验证/测试集
            self._load_and_patch_data()
            self._split_data()
            
            # 如果指定了保存路径，则保存处理好的数据
            if save_path:
                self.save_processed_data(save_path)

    def save_processed_data(self, save_path):
        """保存处理好的数据到磁盘"""
        import pickle
        
        # 创建要保存的数据字典
        data_to_save = {
            'lr_patches': self.lr_patches,
            'hr_patches': self.hr_patches,
            'train_indices': self.train_indices,
            'val_indices': self.val_indices,
            'test_indices': self.test_indices,
            'image_norm_params': self.image_norm_params,
            'channel_norm_params': self.channel_norm_params,
            'patch_source_info': self.patch_source_info,
            'original_shapes_hr': self.original_shapes_hr,
            'original_shapes_lr': self.original_shapes_lr,
            # 保存配置和元数据，用于后续验证
            'config': {
                'norm_strategy': self.norm_strategy,
                'patch_size_lr': self.patch_size_lr,
                'patch_size_hr': self.patch_size_hr,
                'step_lr': self.step_lr,
                'step_hr': self.step_hr,
                'downsample_factor': self.downsample_factor,
                'train_ratio': self.train_ratio,
                'val_ratio': self.val_ratio,
                'random_seed': self.random_seed,
                'reference_mzs_hash': hash(tuple(sorted(self.reference_mzs))),
                'ref_mz_count': len(self.reference_mzs),
                'file_pairs_count': len(self.file_pairs)
            }
        }
        
        print(f"正在保存预处理数据到: {save_path}")
        with open(save_path, 'wb') as f:
            pickle.dump(data_to_save, f, protocol=4)  # 使用protocol 4支持大文件
        
        print(f"数据保存成功! 文件大小: {os.path.getsize(save_path) / (1024*1024):.2f} MB")
    
    def load_processed_data(self, load_path, validate_config=True):
        """加载预处理好的数据"""
        import pickle
        
        print(f"正在加载预处理数据: {load_path}")
        try:
            with open(load_path, 'rb') as f:
                loaded_data = pickle.load(f)
            
            # 验证配置匹配
            if validate_config:
                current_config = {
                    'norm_strategy': self.norm_strategy,
                    'patch_size_lr': self.patch_size_lr,
                    'patch_size_hr': self.patch_size_hr,
                    'step_lr': self.step_lr,
                    'step_hr': self.step_hr,
                    'downsample_factor': self.downsample_factor,
                    'train_ratio': self.train_ratio,
                    'val_ratio': self.val_ratio,
                    'random_seed': self.random_seed,
                    'reference_mzs_hash': hash(tuple(sorted(self.reference_mzs))),
                    'ref_mz_count': len(self.reference_mzs),
                    'file_pairs_count': len(self.file_pairs)
                }
                
                loaded_config = loaded_data['config']
                
                # 检查关键配置是否匹配
                mismatch = []
                for key in ['patch_size_lr', 'patch_size_hr', 'downsample_factor', 'reference_mzs_hash']:
                    if key in loaded_config and loaded_config[key] != current_config[key]:
                        mismatch.append(f"{key}: 已加载值={loaded_config[key]}, 当前值={current_config[key]}")
                
                if mismatch:
                    print("警告: 加载的数据与当前配置不匹配:")
                    for msg in mismatch:
                        print(f"  - {msg}")
                    user_input = input("是否继续使用加载的数据？[y/N]: ")
                    if user_input.lower() != 'y':
                        return False
            
            # 加载数据
            self.lr_patches = loaded_data['lr_patches']
            self.hr_patches = loaded_data['hr_patches']
            self.train_indices = loaded_data['train_indices']
            self.val_indices = loaded_data['val_indices']
            self.test_indices = loaded_data['test_indices']
            self.image_norm_params = loaded_data['image_norm_params']
            self.channel_norm_params = loaded_data['channel_norm_params']
            self.patch_source_info = loaded_data['patch_source_info']
            
            # 可选加载
            if 'original_shapes_hr' in loaded_data:
                self.original_shapes_hr = loaded_data['original_shapes_hr']
            if 'original_shapes_lr' in loaded_data:
                self.original_shapes_lr = loaded_data['original_shapes_lr']
            
            patch_count = len(self.lr_patches)
            print(f"成功加载数据! 总共 {patch_count} 对patches")
            print(f"训练集: {len(self.train_indices)} 样本, 验证集: {len(self.val_indices)} 样本, 测试集: {len(self.test_indices)} 样本")
            
            return True
        
        except Exception as e:
            print(f"加载数据时出错: {e}")
            import traceback
            traceback.print_exc()
            return False    

    # MODIFIED: Splits into train, validation, and test
    def _split_data(self):
        """根据指定的分割比例随机划分训练集、验证集和测试集"""
        if not self.lr_patches:
            print("Warning: No patches loaded, cannot split data.")
            return

        np.random.seed(self.random_seed)  # Ensure reproducible splits

        # 获取所有数据的索引并打乱
        num_patches = len(self.lr_patches)
        indices = np.arange(num_patches)
        np.random.shuffle(indices)

        # 计算分割点
        train_end_idx = int(num_patches * self.train_ratio)
        val_end_idx = train_end_idx + int(num_patches * self.val_ratio)
        # Test indices are the rest

        # 划分索引
        self.train_indices = indices[:train_end_idx]
        self.val_indices = indices[train_end_idx:val_end_idx]
        self.test_indices = indices[val_end_idx:]

        print(f"数据集已划分: "
              f"训练集 {len(self.train_indices)} 个样本 ({self.train_ratio*100:.1f}%), "
              f"验证集 {len(self.val_indices)} 个样本 ({self.val_ratio*100:.1f}%), "
              f"测试集 {len(self.test_indices)} 个样本 ({self.test_ratio*100:.1f}%)")

    def get_train_dataset(self):
        """返回一个只包含训练数据的Dataset视图"""
        return MSIPatchSubset(self, self.train_indices)

    # NEW: Getter for validation dataset
    def get_val_dataset(self):
        """返回一个只包含验证数据的Dataset视图"""
        return MSIPatchSubset(self, self.val_indices)

    def get_test_dataset(self):
        """返回一个只包含测试数据的Dataset视图"""
        return MSIPatchSubset(self, self.test_indices)

    # MODIFIED: Adjusted print statements, added patch filtering logic
    def _load_and_patch_data(self):
        print("Loading data and extracting overlapping patches...")
        total_patches_processed = 0
        total_patches_added = 0
        skipped_files = 0
        patch_index = 0

        for hr_path, lr_path in tqdm(self.file_pairs, desc="Loading Files"):
            hr_cube, lr_cube = None, None # Initialize
            hr_patches_file, lr_patches_file = [], [] # Initialize patch lists for this file pair
            valid_hr_patches, valid_lr_patches = [], [] # Initialize lists for valid patches

            try:
                print(f"\nProcessing pair: {os.path.basename(hr_path)} / {os.path.basename(lr_path)}")
                hr_cube, hr_h, hr_w = load_imzml_to_cube(hr_path, self.reference_mzs)
                if hr_cube is None:
                    print(f"Skipping pair due to error loading HR: {os.path.basename(hr_path)}")
                    skipped_files += 1
                    continue
                self.original_shapes_hr[hr_path] = (hr_h, hr_w, len(self.reference_mzs))

                lr_cube, lr_h, lr_w = load_imzml_to_cube(lr_path, self.reference_mzs)
                if lr_cube is None:
                    print(f"Skipping pair due to error loading LR: {os.path.basename(lr_path)}")
                    skipped_files += 1
                    continue
                self.original_shapes_lr[lr_path] = (lr_h, lr_w, len(self.reference_mzs))

                # Check and adjust dimensions
                if hr_h // self.downsample_factor != lr_h or hr_w // self.downsample_factor != lr_w:
                     print(f"检测到尺寸不匹配: HR={hr_h}x{hr_w}, LR={lr_h}x{lr_w}, 期望比例={self.downsample_factor}")
                     lr_cube_adj, hr_cube_adj, adjust_info = adjust_dimensions_for_superres(
                         lr_cube, hr_cube, self.downsample_factor, 'both' # Use intelligent adjustment
                     )
                     if not adjust_info["success"]:
                         print(f"尺寸调整失败: {adjust_info['message']}. 跳过此文件对。")
                         skipped_files += 1
                         continue
                     print(f"已调整尺寸。方法: {adjust_info.get('method_used', 'N/A')} {adjust_info.get('auto_chosen_mode', '')}")
                     print(f"调整后: HR={adjust_info['final_hr_shape']}, LR={adjust_info['final_lr_shape']}")
                     hr_cube = hr_cube_adj # Use adjusted cubes
                     lr_cube = lr_cube_adj
                     # Update dimensions if needed, though original_shapes stores pre-adjustment
                     hr_h, hr_w = adjust_info['final_hr_shape']
                     lr_h, lr_w = adjust_info['final_lr_shape']
                     # Verify again after adjustment
                     if hr_h // self.downsample_factor != lr_h or hr_w // self.downsample_factor != lr_w:
                           print(f"*** 警告: 调整后尺寸仍然不匹配! HR={hr_h}x{hr_w}, LR={lr_h}x{lr_w}. 可能导致patch数量不一致。")

                # === 新增：计算并存储各种归一化参数 ===
                if self.norm_strategy in ['image', 'channel']:
                    # 1. 图像级归一化参数
                    hr_min = np.min(hr_cube)
                    hr_max = np.max(hr_cube)
                    if hr_max <= hr_min:
                        hr_min, hr_max = 0, 1  # 避免除零错误
                    
                    lr_min = np.min(lr_cube)
                    lr_max = np.max(lr_cube)
                    if lr_max <= lr_min:
                        lr_min, lr_max = 0, 1  # 避免除零错误
                    
                    self.image_norm_params[hr_path] = (hr_min, hr_max)
                    self.image_norm_params[lr_path] = (lr_min, lr_max)
                    print(f"图像级归一化参数 - HR: [{hr_min:.6f}, {hr_max:.6f}], LR: [{lr_min:.6f}, {lr_max:.6f}]")
                    
                    # 2. 通道级归一化参数
                    if self.norm_strategy == 'channel':
                        hr_channel_params = {}
                        lr_channel_params = {}
                        
                        # 计算每个通道的归一化参数
                        for channel_idx in range(hr_cube.shape[2]):
                            hr_channel = hr_cube[:, :, channel_idx]
                            ch_min = np.min(hr_channel)
                            ch_max = np.max(hr_channel)
                            if ch_max <= ch_min:
                                ch_min, ch_max = 0, 1  # 避免除零错误
                            hr_channel_params[channel_idx] = (ch_min, ch_max)
                            
                        for channel_idx in range(lr_cube.shape[2]):
                            lr_channel = lr_cube[:, :, channel_idx]
                            ch_min = np.min(lr_channel)
                            ch_max = np.max(lr_channel)
                            if ch_max <= ch_min:
                                ch_min, ch_max = 0, 1  # 避免除零错误
                            lr_channel_params[channel_idx] = (ch_min, ch_max)
                            
                        self.channel_norm_params[hr_path] = hr_channel_params
                        self.channel_norm_params[lr_path] = lr_channel_params
                        print(f"已计算 {hr_cube.shape[2]} 个通道的归一化参数")

                hr_size_mb = (hr_cube.nbytes) / (1024 * 1024)
                lr_size_mb = (lr_cube.nbytes) / (1024 * 1024)
                print(f"HR数据大小: {hr_size_mb:.2f} MB, LR数据大小: {lr_size_mb:.2f} MB")

                # Extract patches (使用记忆优化的函数)
                max_batch_size = MZ_CHANNEL_BATCH_SIZE  # 使用配置的批处理大小
                print(f"提取HR patches (size={self.patch_size_hr}, step={self.step_hr})...")
                hr_patches_file, _ = extract_patches_overlapping(hr_cube, self.patch_size_hr, self.step_hr, batch_size=max_batch_size)
                gc.collect()  # 清理HR patch提取后的内存

                print(f"提取LR patches (size={self.patch_size_lr}, step={self.step_lr})...")
                lr_patches_file, _ = extract_patches_overlapping(lr_cube, self.patch_size_lr, self.step_lr, batch_size=max_batch_size)
                gc.collect()  # 清理LR patch提取后的内存

                print(f"原始提取 patches: HR={len(hr_patches_file)}, LR={len(lr_patches_file)}")
                total_patches_processed += len(hr_patches_file)  # 过滤前计数

                # --- Patch 过滤与配对 ---
                if len(hr_patches_file) == len(lr_patches_file) and len(hr_patches_file) > 0:
                    valid_indices = []
                    # 基于内容过滤
                    for i in range(len(hr_patches_file)):
                        # 检查HR和LR patches是否有效
                        if patch_has_sufficient_data(hr_patches_file[i]) and patch_has_sufficient_data(lr_patches_file[i]):
                            valid_indices.append(i)

                    filtered_count = len(hr_patches_file) - len(valid_indices)
                    if filtered_count > 0:
                        print(f"内容过滤: 从 {len(hr_patches_file)} 对中移除 {filtered_count} 个无效/低信息量 patches ({filtered_count/len(hr_patches_file)*100:.1f}%)")

                    # 选择有效patches
                    valid_hr_patches = [hr_patches_file[i] for i in valid_indices]
                    valid_lr_patches = [lr_patches_file[i] for i in valid_indices]

                    # 如有必要限制每个文件的patches数量
                    if len(valid_hr_patches) > MAX_PATCHES_PER_FILE:
                        print(f"限制数量: 从 {len(valid_hr_patches)} 个有效 patches 中随机采样 {MAX_PATCHES_PER_FILE} 个")
                        indices = np.random.choice(len(valid_hr_patches), MAX_PATCHES_PER_FILE, replace=False)
                        valid_hr_patches = [valid_hr_patches[i] for i in indices]
                        valid_lr_patches = [valid_lr_patches[i] for i in indices]

                    # 将选定的patches添加到主列表
                    self.hr_patches.extend(valid_hr_patches)
                    self.lr_patches.extend(valid_lr_patches)
                    
                    # 新增：记录每个patch的源文件信息
                    for _ in range(len(valid_hr_patches)):
                        # 将文件路径和m/z通道索引(如果需要)存储在元组中
                        self.patch_source_info.append((hr_path, lr_path))
                        patch_index += 1
                        
                    added_this_file = len(valid_hr_patches)
                    total_patches_added += added_this_file
                    print(f"成功添加 {added_this_file} 对有效 patches，来自 {os.path.basename(hr_path)}")

                elif len(hr_patches_file) == 0 and len(lr_patches_file) == 0:
                    print(f"Warning: No patches extracted for pair {os.path.basename(hr_path)} / {os.path.basename(lr_path)}. Skipping.")
                else:
                    # This case indicates a potential issue in patch extraction or dimension mismatch calculation
                    print(f"*** 严重警告: Patch 数量不匹配! ***")
                    print(f"文件对: {os.path.basename(hr_path)} / {os.path.basename(lr_path)}")
                    print(f"HR patches: {len(hr_patches_file)}, LR patches: {len(lr_patches_file)}")
                    print(f"HR 尺寸: {hr_h}x{hr_w}, LR 尺寸: {lr_h}x{lr_w}")
                    print(f"HR patch 设置: size={self.patch_size_hr}, step={self.step_hr}")
                    print(f"LR patch 设置: size={self.patch_size_lr}, step={self.step_lr}")
                    # Calculate expected patches again for debugging
                    exp_hr, _, _ = calculate_expected_patches(hr_h, hr_w, self.patch_size_hr, self.step_hr)
                    exp_lr, _, _ = calculate_expected_patches(lr_h, lr_w, self.patch_size_lr, self.step_lr)
                    print(f"期望 patches (基于当前尺寸): HR={exp_hr}, LR={exp_lr}")
                    print("跳过此文件对，请检查imzML文件或调整逻辑。")
                    skipped_files += 1

            except MemoryError:
                 print(f"\n *** 内存错误 *** 在处理文件对: {os.path.basename(hr_path)} / {os.path.basename(lr_path)}")
                 print("尝试清理内存并跳过此文件对。考虑减小 PATCH_SIZE_LR 或 MZ_CHANNEL_BATCH_SIZE。")
                 skipped_files += 1
                 # Ensure partial data is cleaned up
                 del valid_hr_patches, valid_lr_patches, hr_patches_file, lr_patches_file
                 if 'hr_cube' in locals() and hr_cube is not None: del hr_cube
                 if 'lr_cube' in locals() and lr_cube is not None: del lr_cube
                 gc.collect()
                 continue # Skip to the next file pair
            except Exception as e:
                print(f"\n处理文件对 {os.path.basename(hr_path)} 时发生意外错误: {e}")
                import traceback
                traceback.print_exc()
                skipped_files += 1
                # Clean up memory
                del valid_hr_patches, valid_lr_patches, hr_patches_file, lr_patches_file
                if 'hr_cube' in locals() and hr_cube is not None: del hr_cube
                if 'lr_cube' in locals() and lr_cube is not None: del lr_cube
                gc.collect()
                continue # Skip to the next file pair
            finally:
                # 明确删除大型对象并在处理每个文件对后收集垃圾
                # 使用安全的变量删除方式
                local_vars = locals()
                if 'valid_hr_patches' in local_vars: del valid_hr_patches
                if 'valid_lr_patches' in local_vars: del valid_lr_patches
                if 'hr_patches_file' in local_vars: del hr_patches_file
                if 'lr_patches_file' in local_vars: del lr_patches_file
                if 'hr_cube' in local_vars and hr_cube is not None: del hr_cube
                if 'lr_cube' in local_vars and lr_cube is not None: del lr_cube
                gc.collect()


        print("-" * 30)
        print(f"数据加载完成。")
        print(f"处理文件对: {len(self.file_pairs)}")
        print(f"跳过文件对: {skipped_files}")
        print(f"原始提取 patches 总数 (近似): {total_patches_processed}")
        print(f"最终有效 patches 总数: {total_patches_added}")
        print(f"总共加载了 {len(self.lr_patches)} 对 LR/HR patches 用于训练/验证/测试。")
        print("-" * 30)

        if len(self.lr_patches) == 0:
            raise ValueError("未能提取任何有效的 patches。请检查文件路径、格式、尺寸和过滤条件。")

    def __len__(self):
        # The total length is the number of all loaded patches before splitting
        return len(self.lr_patches)

    def __getitem__(self, idx):
        """获取数据集中的一项，并应用数据增强
        参数:
            idx: 数据索引
        返回:
            lr_tensor, hr_tensor: 低分辨率和高分辨率图像对
        """
        # 确保索引有效
        if idx >= len(self.lr_patches):
            raise IndexError(f"Index {idx} out of bounds for dataset with length {len(self.lr_patches)}")
        
        # 获取原始patch
        lr_patch = self.lr_patches[idx]
        hr_patch = self.hr_patches[idx]
        
        # 转换为tensor并添加通道维度 (C, H, W)
        lr_tensor = torch.from_numpy(lr_patch.astype(np.float32)).unsqueeze(0)
        hr_tensor = torch.from_numpy(hr_patch.astype(np.float32)).unsqueeze(0)
        
        # 判断是否为训练样本：如果idx在训练索引列表中，则为训练样本
        is_train = idx in self.train_indices
        
        # 应用数据增强（仅对训练样本）
        if is_train and random.random() > 0.5:  # 50%概率应用几何变换增强
            # 1. 随机旋转90°的倍数
            k = random.randint(0, 3)  # 0,1,2,3表示旋转0°,90°,180°,270°
            if k > 0:  # 只有当k>0时才需要旋转
                lr_tensor = torch.rot90(lr_tensor, k, dims=[1, 2])
                hr_tensor = torch.rot90(hr_tensor, k, dims=[1, 2])
            
            # 2. 随机水平翻转
            if random.random() > 0.5:
                lr_tensor = torch.flip(lr_tensor, dims=[2])
                hr_tensor = torch.flip(hr_tensor, dims=[2])
            
            # 3. 随机垂直翻转
            if random.random() > 0.5:
                lr_tensor = torch.flip(lr_tensor, dims=[1])
                hr_tensor = torch.flip(hr_tensor, dims=[1])
        
        if is_train:
            # 4. 随机对比度调整
            if random.random() > 0.7:  # 30%概率
                contrast_factor = random.uniform(0.85, 1.15)
                lr_tensor = lr_tensor * contrast_factor
                lr_tensor = torch.clamp(lr_tensor, 0, lr_tensor.max())
            
            # 5. 添加高斯噪声
            if random.random() > 0.7:  # 30%概率
                noise_level = random.uniform(0.0005, 0.005)  # 较小的噪声水平
                noise = torch.randn_like(lr_tensor) * noise_level
                lr_tensor = lr_tensor + noise
        
        # === 根据不同的归一化策略应用归一化 ===
        if self.norm_strategy == 'patch':
            # 独立patch归一化（当前方法）
            min_val_lr, max_val_lr = lr_tensor.min(), lr_tensor.max()
            if max_val_lr > min_val_lr:
                lr_tensor = (lr_tensor - min_val_lr) / (max_val_lr - min_val_lr + 1e-8)
            else:
                lr_tensor = torch.zeros_like(lr_tensor)  # 处理常量patch
            
            min_val_hr, max_val_hr = hr_tensor.min(), hr_tensor.max()
            if max_val_hr > min_val_hr:
                hr_tensor = (hr_tensor - min_val_hr) / (max_val_hr - min_val_hr + 1e-8)
            else:
                hr_tensor = torch.zeros_like(hr_tensor)  # 处理常量patch
        
        elif self.norm_strategy == 'image':
            # 图像级归一化（每个imzML文件）
            if idx < len(self.patch_source_info):
                hr_path, lr_path = self.patch_source_info[idx]
                
                # 应用HR图像归一化
                if hr_path in self.image_norm_params:
                    hr_min, hr_max = self.image_norm_params[hr_path]
                    if hr_max > hr_min:
                        hr_tensor = (hr_tensor - hr_min) / (hr_max - hr_min + 1e-8)
                    else:
                        hr_tensor = torch.zeros_like(hr_tensor)
                        
                # 应用LR图像归一化
                if lr_path in self.image_norm_params:
                    lr_min, lr_max = self.image_norm_params[lr_path]
                    if lr_max > lr_min:
                        lr_tensor = (lr_tensor - lr_min) / (lr_max - lr_min + 1e-8)
                    else:
                        lr_tensor = torch.zeros_like(lr_tensor)
            else:
                # 回退到独立patch归一化
                print(f"警告: 索引 {idx} 没有对应的源文件信息，回退到patch归一化。")
                min_val_lr, max_val_lr = lr_tensor.min(), lr_tensor.max()
                lr_tensor = (lr_tensor - min_val_lr) / (max_val_lr - min_val_lr + 1e-8) if max_val_lr > min_val_lr else torch.zeros_like(lr_tensor)
                
                min_val_hr, max_val_hr = hr_tensor.min(), hr_tensor.max()
                hr_tensor = (hr_tensor - min_val_hr) / (max_val_hr - min_val_hr + 1e-8) if max_val_hr > min_val_hr else torch.zeros_like(hr_tensor)
        
        elif self.norm_strategy == 'absolute':
            # 绝对强度保留模式
            if idx < len(self.patch_source_info):
                hr_path, lr_path = self.patch_source_info[idx]
                
                # 仅处理异常值，保留绝对强度
                if torch.isnan(lr_tensor).any() or torch.isinf(lr_tensor).any():
                    lr_tensor = torch.nan_to_num(lr_tensor, nan=0.0, 
                                                posinf=torch.max(lr_tensor[~torch.isinf(lr_tensor)]), 
                                                neginf=0.0)
                    
                if torch.isnan(hr_tensor).any() or torch.isinf(hr_tensor).any():
                    hr_tensor = torch.nan_to_num(hr_tensor, nan=0.0, 
                                                posinf=torch.max(hr_tensor[~torch.isinf(hr_tensor)]), 
                                                neginf=0.0)
                
                # 可选：应用轻微的全局缩放以避免数值过大
                # 但保持HR和LR之间的强度比例关系
                if self.global_scale_factor is not None:
                    lr_tensor = lr_tensor * self.global_scale_factor
                    hr_tensor = hr_tensor * self.global_scale_factor

        elif self.norm_strategy == 'joint_scale':
            # 对HR和LR使用相同的归一化参数，保留它们之间的相对比例
            if idx < len(self.patch_source_info):
                hr_path, lr_path = self.patch_source_info[idx]
                
                # 计算联合的最大最小值
                joint_min = min(torch.min(lr_tensor).item(), torch.min(hr_tensor).item())
                joint_max = max(torch.max(lr_tensor).item(), torch.max(hr_tensor).item())
                
                # 应用相同的归一化参数
                if joint_max > joint_min:
                    lr_tensor = (lr_tensor - joint_min) / (joint_max - joint_min + 1e-8)
                    hr_tensor = (hr_tensor - joint_min) / (joint_max - joint_min + 1e-8)
                else:
                    lr_tensor = torch.zeros_like(lr_tensor)
                    hr_tensor = torch.zeros_like(hr_tensor)

        elif self.norm_strategy == 'channel':
            # m/z通道级归一化不是很适用，因为我们已经是单通道patch
            # 这里我们仍然使用图像级归一化，但实际应用中需要根据具体情况调整
            if idx < len(self.patch_source_info):
                hr_path, lr_path = self.patch_source_info[idx]
                
                if hr_path in self.image_norm_params:
                    hr_min, hr_max = self.image_norm_params[hr_path]
                    if hr_max > hr_min:
                        hr_tensor = (hr_tensor - hr_min) / (hr_max - hr_min + 1e-8)
                    else:
                        hr_tensor = torch.zeros_like(hr_tensor)
                        
                if lr_path in self.image_norm_params:
                    lr_min, lr_max = self.image_norm_params[lr_path]
                    if lr_max > lr_min:
                        lr_tensor = (lr_tensor - lr_min) / (lr_max - lr_min + 1e-8)
                    else:
                        lr_tensor = torch.zeros_like(lr_tensor)
            
            else:
                # 回退到独立patch归一化
                min_val_lr, max_val_lr = lr_tensor.min(), lr_tensor.max()
                lr_tensor = (lr_tensor - min_val_lr) / (max_val_lr - min_val_lr + 1e-8) if max_val_lr > min_val_lr else torch.zeros_like(lr_tensor)
                
                min_val_hr, max_val_hr = hr_tensor.min(), hr_tensor.max()
                hr_tensor = (hr_tensor - min_val_hr) / (max_val_hr - min_val_hr + 1e-8) if max_val_hr > min_val_hr else torch.zeros_like(hr_tensor)
        
        elif self.norm_strategy == 'mixed':
            # 混合归一化 (结合通道级和图像级归一化)
            if idx < len(self.patch_source_info):
                hr_path, lr_path = self.patch_source_info[idx]
                
                if hr_path in self.image_norm_params and hr_path in self.channel_norm_params:
                    # HR图像混合归一化
                    hr_img_min, hr_img_max = self.image_norm_params[hr_path]
                    
                    # 获取通道级归一化参数
                    # 由于patch是单通道的，我们使用通道0的参数
                    # 或者从patch_source_info中获取对应的通道索引(如果存储了)
                    channel_idx = 0  # 默认使用通道0
                    if len(self.patch_source_info[idx]) > 2:
                        # 如果patch_source_info中存储了通道索引，则使用它
                        channel_idx = self.patch_source_info[idx][2]
                        
                    # 从通道级参数字典中获取min和max
                    hr_channel_params = self.channel_norm_params[hr_path]
                    hr_min, hr_max = hr_channel_params[channel_idx]
                    
                    # 通道级归一化
                    hr_normalized_channel = (hr_tensor - hr_min) / (hr_max - hr_min + 1e-8)
                    
                    # 图像级归一化
                    hr_normalized_global = (hr_tensor - hr_img_min) / (hr_img_max - hr_img_min + 1e-8)
                    
                    # 混合α=0.85 (更偏向通道级)
                    alpha = 0.85
                    hr_tensor = alpha * hr_normalized_channel + (1 - alpha) * hr_normalized_global

            # 添加LR图像混合归一化
            if lr_path in self.image_norm_params and lr_path in self.channel_norm_params:
                # LR图像混合归一化
                lr_img_min, lr_img_max = self.image_norm_params[lr_path]
                
                # 获取LR通道级归一化参数
                lr_channel_params = self.channel_norm_params[lr_path]
                lr_min, lr_max = lr_channel_params[channel_idx]
                
                # 通道级归一化
                lr_normalized_channel = (lr_tensor - lr_min) / (lr_max - lr_min + 1e-8)
                
                # 图像级归一化
                lr_normalized_global = (lr_tensor - lr_img_min) / (lr_img_max - lr_img_min + 1e-8)
                
                # 混合归一化，使用相同的alpha值保持一致性
                lr_tensor = alpha * lr_normalized_channel + (1 - alpha) * lr_normalized_global     

        elif self.norm_strategy == 'batch':
            # 批次级归一化将在DataLoader的collate_fn中应用
            # 这里我们只返回未归一化的数据
            # 注意：我们仍需检查tensor是否包含有效数据，避免NaN
            if torch.isnan(lr_tensor).any() or torch.isinf(lr_tensor).any():
                print(f"警告: 检测到LR tensor中有NaN或Inf值，进行替换")
                lr_tensor = torch.nan_to_num(lr_tensor, nan=0.0, posinf=1.0, neginf=0.0)
                
            if torch.isnan(hr_tensor).any() or torch.isinf(hr_tensor).any():
                print(f"警告: 检测到HR tensor中有NaN或Inf值，进行替换")
                hr_tensor = torch.nan_to_num(hr_tensor, nan=0.0, posinf=1.0, neginf=0.0)
        
        else:
            # 未知归一化策略，回退到独立patch归一化
            print(f"警告: 未知的归一化策略 '{self.norm_strategy}'，回退到patch归一化")
            min_val_lr, max_val_lr = lr_tensor.min(), lr_tensor.max()
            lr_tensor = (lr_tensor - min_val_lr) / (max_val_lr - min_val_lr + 1e-8) if max_val_lr > min_val_lr else torch.zeros_like(lr_tensor)
            
            min_val_hr, max_val_hr = hr_tensor.min(), hr_tensor.max()
            hr_tensor = (hr_tensor - min_val_hr) / (max_val_hr - min_val_hr + 1e-8) if max_val_hr > min_val_hr else torch.zeros_like(hr_tensor)
        
        return lr_tensor, hr_tensor

class MSIPatchSubset(Dataset):
    """
    A subset of a Dataset at specified indices.

    Args:
        dataset (Dataset): The whole Dataset
        indices (sequence): Indices in the whole set selected for subset
    """
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __getitem__(self, idx):
        if not isinstance(idx, int):
             # Handle slicing or list indexing if necessary, but DataLoader usually gives int
             raise TypeError("Index must be an integer")
        return self.dataset[self.indices[idx]] # Map subset index to original dataset index

    def __len__(self):
        return len(self.indices)

def batch_norm_collate(batch):
    """
    将一批样本收集并应用批次级归一化
    
    参数:
        batch: [(lr_tensor, hr_tensor), ...] 样本列表
        
    返回:
        归一化后的批次数据 (lr_batch, hr_batch)
    """
    # 分离LR和HR tensors
    lr_tensors, hr_tensors = zip(*batch)
    
    # 将列表转换为批次tensor
    lr_batch = torch.stack(lr_tensors)
    hr_batch = torch.stack(hr_tensors)
    
    # 应用批次级归一化
    lr_min = lr_batch.min()
    lr_max = lr_batch.max()
    if lr_max > lr_min:
        lr_batch = (lr_batch - lr_min) / (lr_max - lr_min + 1e-8)
    
    hr_min = hr_batch.min()
    hr_max = hr_batch.max()
    if hr_max > hr_min:
        hr_batch = (hr_batch - hr_min) / (hr_max - hr_min + 1e-8)
    
    return lr_batch, hr_batch