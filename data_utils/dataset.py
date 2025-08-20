import torch
import torch.nn.functional as F
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader
import os
import pickle
from tqdm import tqdm
import gc
from .imzml_processing import load_imzml_to_cube, adjust_dimensions_for_superres
# 新增导入
from .imzml_processing import load_csv_to_cube
# 导入配置变量
from config import (
    MZ_CHANNEL_BATCH_SIZE, MAX_PATCHES_PER_FILE,
    PATCH_HR_MIN_NONZERO_RATIO, PATCH_HR_MIN_INTENSITY_THRESHOLD, PATCH_HR_MAX_INTENSITY_THRESHOLD,
    PATCH_LR_MIN_NONZERO_RATIO, PATCH_LR_MIN_INTENSITY_THRESHOLD, PATCH_LR_MAX_INTENSITY_THRESHOLD
)

# 只导入 patch_has_sufficient_data
from .patch_operations import patch_has_sufficient_data

# 只展示修改的__init__方法

class MSIPatchDatasetOverlapping(Dataset):
    def __init__(self, file_pairs, reference_mzs,
                 patch_size_lr, patch_size_hr, step_lr, step_hr,
                 downsample_factor,
                 train_ratio=0.7, val_ratio=0.2, random_seed=42,
                 norm_strategy='absolute',
                 global_scale_factor=None,
                 downsample_method='skip',
                 load_path=None, save_path=None,
                 data_format='imzml',  # 新增参数
                 lr_pad_multiple=64, hr_pad_multiple=128,
                 manual_filter=False):  # 新增参数
        
        self.global_scale_factor = global_scale_factor        
        self.file_pairs = file_pairs
        self.global_reference_mzs = reference_mzs  # 改为全局参考m/z
        self.patch_size_lr = patch_size_lr
        self.patch_size_hr = patch_size_hr
        self.step_lr = step_lr
        self.step_hr = step_hr
        self.downsample_factor = downsample_factor
        self.downsample_method = downsample_method  # 存储下采样方法
        self.data_format = data_format
        print(f"数据格式: {data_format}")

        self.manual_filter = manual_filter
        
        # 打印下采样方法信息
        print(f"使用下采样方法: {downsample_method}")
        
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
        
        # === 新增：存储按文件过滤的参考m/z ===
        self.per_file_filtered_mzs = {}
        self.lr_pad_multiple = lr_pad_multiple
        self.hr_pad_multiple = hr_pad_multiple        
    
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
            'global_scale_factor': self.global_scale_factor,
            'norm_strategy': self.norm_strategy,
            'patch_source_info': self.patch_source_info,
            'original_shapes_hr': self.original_shapes_hr,
            'original_shapes_lr': self.original_shapes_lr,
            # === 新增：保存按文件过滤的参考m/z ===
            'per_file_filtered_mzs': self.per_file_filtered_mzs,
            # 保存配置和元数据，用于后续验证
            'config': {
                'norm_strategy': self.norm_strategy,
                'patch_size_lr': self.patch_size_lr,
                'patch_size_hr': self.patch_size_hr,
                'step_lr': self.step_lr,
                'step_hr': self.step_hr,
                'downsample_factor': self.downsample_factor,
                'downsample_method': self.downsample_method,  # 添加下采样方法
                'train_ratio': self.train_ratio,
                'val_ratio': self.val_ratio,
                'random_seed': self.random_seed,
                'reference_mzs_hash': hash(tuple(sorted(self.global_reference_mzs))),  # 改为全局参考m/z
                'ref_mz_count': len(self.global_reference_mzs),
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
                    'reference_mzs_hash': hash(tuple(sorted(self.global_reference_mzs))),  # 改为全局参考m/z
                    'ref_mz_count': len(self.global_reference_mzs),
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
            
            # === 新增：加载按文件过滤的参考m/z ===
            if 'per_file_filtered_mzs' in loaded_data:
                self.per_file_filtered_mzs = loaded_data['per_file_filtered_mzs']
            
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
        print("Loading data and extracting patches (one patch per image per m/z)...")
        total_patches_added = 0
        skipped_hr = 0
        skipped_lr = 0

        # 改进：返回padding后的数组和padding大小
        def pad_to_64(arr):
            h, w = arr.shape
            pad_h = (-h) % 64
            pad_w = (-w) % 64
            return np.pad(arr, ((0, pad_h), (0, pad_w)), mode='constant'), (pad_h, pad_w)

        def pad_to_128(arr):
            h, w = arr.shape
            pad_h = (-h) % 128
            pad_w = (-w) % 128
            return np.pad(arr, ((0, pad_h), (0, pad_w)), mode='constant'), (pad_h, pad_w)

        for hr_path, lr_path in tqdm(self.file_pairs, desc="Loading Files"):
            # 加载HR和LR cube
            hr_cube, hr_h, hr_w = load_imzml_to_cube(hr_path, self.global_reference_mzs)
            lr_cube, lr_h, lr_w = load_imzml_to_cube(lr_path, self.global_reference_mzs)
            if hr_cube is None or lr_cube is None:
                continue

            # === 集成尺寸调整 ===
            adjusted_lr_cube, adjusted_hr_cube, adjustment_info = adjust_dimensions_for_superres(
                lr_cube, hr_cube, downsample_factor=self.downsample_factor, mode='both'
            )
            if not adjustment_info.get("success", True):
                print(f"尺寸调整失败: {adjustment_info.get('message', '')}，跳过该文件对")
                continue
            lr_cube = adjusted_lr_cube
            hr_cube = adjusted_hr_cube
            # ===================

            # === 新增：统计每个文件对的有效patch数 ===
            valid_patch_count = 0
            file_skipped_hr = 0
            file_skipped_lr = 0
            # ===================

            # 对每个m/z通道，直接取整张图像作为patch
            for channel_idx in range(hr_cube.shape[2]):
                hr_patch, hr_pad = pad_to_128(hr_cube[:, :, channel_idx])
                lr_patch, lr_pad = pad_to_64(lr_cube[:, :, channel_idx])
                # === 新增：patch有效性筛选 ===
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
                if not hr_valid:
                    skipped_hr += 1
                    file_skipped_hr += 1
                    continue
                if not lr_valid:
                    skipped_lr += 1
                    file_skipped_lr += 1
                    continue
                self.hr_patches.append(hr_patch)
                self.lr_patches.append(lr_patch)
                # 增强元数据，添加padding信息
                self.patch_source_info.append((hr_path, lr_path, channel_idx, hr_pad, lr_pad))
                total_patches_added += 1
                valid_patch_count += 1
            # === 新增：每个文件对的patch统计输出 ===
            print(f"文件: {os.path.basename(hr_path)} / {os.path.basename(lr_path)} 提取有效patch数: {valid_patch_count} (跳过HR: {file_skipped_hr}, 跳过LR: {file_skipped_lr})")
            # =============================

        print(f"总共加载了 {total_patches_added} 对 LR/HR patches 用于训练/验证/测试。")
        print(f"跳过无效HR patch数: {skipped_hr}，跳过无效LR patch数: {skipped_lr}")

        if len(self.lr_patches) == 0:
            raise ValueError("未能提取任何有效的 patches。请检查文件路径、格式、尺寸和过滤条件。")

        # === 新增：人工筛选 ===
        if self.manual_filter:
            print("\n=== 开始人工筛选patch对 ===")
            print(f"总共提取了 {len(self.lr_patches)} 对 LR/HR patches")
            print("现在将逐对显示patch，请决定是否保留")
            filtered_lr_patches = []
            filtered_hr_patches = []
            filtered_patch_source_info = []
            for idx in range(len(self.lr_patches)):
                if self._show_and_confirm_patch(idx):
                    filtered_lr_patches.append(self.lr_patches[idx])
                    filtered_hr_patches.append(self.hr_patches[idx])
                    filtered_patch_source_info.append(self.patch_source_info[idx])
            print(f"人工筛选完成，保留 {len(filtered_lr_patches)} 对patch (舍弃 {len(self.lr_patches) - len(filtered_lr_patches)} 对)")
            self.lr_patches = filtered_lr_patches
            self.hr_patches = filtered_hr_patches
            self.patch_source_info = filtered_patch_source_info
            print(f"人工筛选后最终可用patch数: {len(self.lr_patches)}")

    def _show_and_confirm_patch(self, idx):
        """显示单个patch对并让用户决定是否保留"""
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
        fig.suptitle(f"Patch Pair {idx+1}/{len(self.lr_patches)}")

        # 获取patch元数据
        # 兼容patch_source_info为4元组或5元组
        meta = self.patch_source_info[idx]
        hr_path = meta[0]
        lr_path = meta[1]
        channel_idx = meta[2]
        hr_file = os.path.basename(hr_path)
        lr_file = os.path.basename(lr_path)

        # 获取patch数据
        lr_patch = self.lr_patches[idx]
        hr_patch = self.hr_patches[idx]

        # 计算强度范围（取HR和LR的全局最小最大值，保证色标一致）
        min_intensity = min(np.min(lr_patch), np.min(hr_patch))
        max_intensity = max(np.max(lr_patch), np.max(hr_patch))

        # 计算强度信息
        lr_mean, lr_std = np.mean(lr_patch), np.std(lr_patch)
        hr_mean, hr_std = np.mean(hr_patch), np.std(hr_patch)

        # 显示LR patch
        im1 = ax1.imshow(lr_patch, cmap='viridis', vmin=min_intensity, vmax=max_intensity)
        ax1.set_title(f"LR Patch\n{lr_file}\nmean={lr_mean:.2f}, std={lr_std:.2f}")
        ax1.set_xlabel(f"Channel: {channel_idx}")

        # 显示HR patch
        im2 = ax2.imshow(hr_patch, cmap='viridis', vmin=min_intensity, vmax=max_intensity)
        ax2.set_title(f"HR Patch\n{hr_file}\nmean={hr_mean:.2f}, std={hr_std:.2f}")

        # 添加色条（共享色标）
        fig.colorbar(im1, ax=[ax1, ax2], orientation='vertical', fraction=0.025, pad=0.04)

        # 添加按钮
        ax_accept = plt.axes([0.3, 0.05, 0.15, 0.075])
        ax_reject = plt.axes([0.55, 0.05, 0.15, 0.075])
        btn_accept = Button(ax_accept, 'Keep')
        btn_reject = Button(ax_reject, 'Discard')

        # 按钮回调函数
        result = [None]
        def accept(event):
            result[0] = True
            plt.close()
        def reject(event):
            result[0] = False
            plt.close()
        btn_accept.on_clicked(accept)
        btn_reject.on_clicked(reject)
        plt.show()
        return result[0] if result[0] is not None else False

    def __len__(self):
        # The total length is the number of all loaded patches before splitting
        return len(self.lr_patches)

    def _pad_patch(self, patch, pad_multiple):
        # 新增：将patch padding到pad_multiple的整数倍
        import torch
        import numpy as np
        h, w = patch.shape[-2:]
        pad_h = (pad_multiple - h % pad_multiple) % pad_multiple
        pad_w = (pad_multiple - w % pad_multiple) % pad_multiple
        if pad_h == 0 and pad_w == 0:
            return patch
        pad = (0, pad_w, 0, pad_h)  # (left, right, top, bottom)
        # === 修正：确保输入为Tensor ===
        if isinstance(patch, np.ndarray):
            patch = torch.from_numpy(patch)
        return torch.nn.functional.pad(patch, pad)

    def __getitem__(self, idx):
        """获取数据集中的一项，并应用数据增强
        参数:
            idx: 数据索引
        返回:
            lr_tensor, hr_tensor, meta: 低分辨率和高分辨率图像对及meta信息
        """
        # 确保索引有效
        if idx >= len(self.lr_patches):
            raise IndexError(f"Index {idx} out of bounds for dataset with length {len(self.lr_patches)}")
        
        # 获取原始patch
        lr_patch = self.lr_patches[idx]
        hr_patch = self.hr_patches[idx]
        # 新增：padding
        lr_patch = self._pad_patch(lr_patch, self.lr_pad_multiple)
        hr_patch = self._pad_patch(hr_patch, self.hr_pad_multiple)
        # === 修复：兼容 numpy 和 tensor ===
        import numpy as np
        import torch
        if isinstance(lr_patch, np.ndarray):
            lr_tensor = torch.from_numpy(lr_patch.astype(np.float32)).unsqueeze(0)
        elif isinstance(lr_patch, torch.Tensor):
            if lr_patch.ndim == 2:
                lr_tensor = lr_patch.unsqueeze(0).to(torch.float32)
            else:
                lr_tensor = lr_patch.to(torch.float32)
        else:
            raise TypeError(f"lr_patch type not supported: {type(lr_patch)}")
        if isinstance(hr_patch, np.ndarray):
            hr_tensor = torch.from_numpy(hr_patch.astype(np.float32)).unsqueeze(0)
        elif isinstance(hr_patch, torch.Tensor):
            if hr_patch.ndim == 2:
                hr_tensor = hr_patch.unsqueeze(0).to(torch.float32)
            else:
                hr_tensor = hr_patch.to(torch.float32)
        else:
            raise TypeError(f"hr_patch type not supported: {type(hr_patch)}")
        # 数据增强
        is_train = idx in self.train_indices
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
        # 标准化归一化
        if self.norm_strategy == 'standardize':
            mean = lr_tensor.mean()
            std = lr_tensor.std().clamp_min(1e-8)
            lr_tensor = (lr_tensor - mean) / std
            hr_tensor = (hr_tensor - mean) / std
            meta = {'mean': mean.item(), 'std': std.item()}
        else:
            # === 根据不同的归一化策略应用归一化 ===
            if self.norm_strategy == 'patch':
                # 使用 LR 的 min/max 统一缩放 LR 与 HR，保证训练标签与输入尺度一致
                min_val_lr, max_val_lr = lr_tensor.min(), lr_tensor.max()
                if max_val_lr > min_val_lr:
                    lr_tensor = (lr_tensor - min_val_lr) / (max_val_lr - min_val_lr + 1e-8)
                    # 对 HR 使用相同的 min/max（而不是 HR 自己的）
                    hr_tensor = (hr_tensor - min_val_lr) / (max_val_lr - min_val_lr + 1e-8)
                else:
                    lr_tensor = torch.zeros_like(lr_tensor)
                    hr_tensor = torch.zeros_like(hr_tensor)

            elif self.norm_strategy == 'patch_zscore':
                # lr_tensor/hr_tensor 都是 (C, h, w)
                # 先 pad 到 16 的倍数（可选，看你是否需要跟 computeRDPPs 一致）
                padded = F.pad(lr_tensor, (
                    0, (-(-lr_tensor.shape[-1]//16)*16) - lr_tensor.shape[-1],
                    0, (-(-lr_tensor.shape[-2]//16)*16) - lr_tensor.shape[-2]
                ), mode='constant')
                mean = padded.mean(dim=(-1, -2), keepdim=True)
                std  = padded.std(dim=(-1, -2), correction=0, keepdim=True).clamp_min(1e-8)
                lr_tensor = (lr_tensor - mean) / std
                hr_tensor = (hr_tensor - mean) / std

            elif self.norm_strategy == 'patch_minmax':
                # 同样 pad（可选），然后：
                padded = F.pad(lr_tensor, (
                    0, (-(-lr_tensor.shape[-1]//16)*16) - lr_tensor.shape[-1],
                    0, (-(-lr_tensor.shape[-2]//16)*16) - lr_tensor.shape[-2]
                ), mode='constant')
                mn = padded.amin(dim=(-1, -2), keepdim=True)
                mx = padded.amax(dim=(-1, -2), keepdim=True)
                diff = (mx - mn).clamp_min(1e-8)
                lr_tensor = (lr_tensor - mn) / diff
                hr_tensor = (hr_tensor - mn) / diff

            elif self.norm_strategy == 'image':
                # 图像级归一化（每个imzML文件）
                if idx < len(self.patch_source_info):
                    # 修正这里的解包方式，兼容2元组和5元组
                    hr_path = self.patch_source_info[idx][0]
                    lr_path = self.patch_source_info[idx][1]
                    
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
                    src_meta = self.patch_source_info[idx]
                    hr_path = src_meta[0]
                    lr_path = src_meta[1]
                    
                    # 仅处理异常值，保留绝对强度
                    if torch.isnan(lr_tensor).any() or torch.isinf(lr_tensor).any():
                        lr_tensor = torch.nan_to_num(lr_tensor, nan=0.0, 
                                                    posinf=torch.max(lr_tensor[~torch.isinf(lr_tensor)]), 
                                                    neginf=0.0)
                    if torch.isnan(hr_tensor).any() or torch.isinf(hr_tensor).any():
                        hr_tensor = torch.nan_to_num(hr_tensor, nan=0.0, 
                                                    posinf=torch.max(hr_tensor[~torch.isinf(hr_tensor)]), 
                                                    neginf=0.0)
                    
                    # 对LR和HR都乘全局缩放因子，确保数值范围一致
                    if self.global_scale_factor is not None:
                        lr_tensor = lr_tensor * self.global_scale_factor
                        hr_tensor = hr_tensor * self.global_scale_factor

            elif self.norm_strategy == 'joint_scale':
                # 对HR和LR使用相同的归一化参数，保留它们之间的相对比例
                if idx < len(self.patch_source_info):
                    # 只取元组前两个元素，避免 unpack 错误
                    src_meta = self.patch_source_info[idx]
                    hr_path = src_meta[0]
                    lr_path = src_meta[1]
                    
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
                    src_meta = self.patch_source_info[idx]
                    hr_path = src_meta[0]
                    lr_path = src_meta[1]
                    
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
            
            elif self.norm_strategy == 'mixed':
                # 混合归一化 (结合通道级和图像级归一化)
                if idx < len(self.patch_source_info):
                    hr_path = self.patch_source_info[idx][0]
                    lr_path = self.patch_source_info[idx][1]
                    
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
            
            elif self.norm_strategy == 'log+absolute':
                # === log+absolute 归一化 ===
                # 1. 对所有值做 log(1 + x) 压缩动态范围
                epsilon = 1e-8
                lr_tensor = torch.log1p(lr_tensor + epsilon)
                hr_tensor = torch.log1p(hr_tensor + epsilon)

                # 2. absolute：只处理 NaN/Inf，不做 min-max 缩放
                if torch.isnan(lr_tensor).any() or torch.isinf(lr_tensor).any():
                    lr_tensor = torch.nan_to_num(
                        lr_tensor,
                        nan=0.0,
                        posinf=torch.max(lr_tensor[~torch.isinf(lr_tensor)]),
                        neginf=0.0
                    )
                if torch.isnan(hr_tensor).any() or torch.isinf(hr_tensor).any():
                    hr_tensor = torch.nan_to_num(
                        hr_tensor,
                        nan=0.0,
                        posinf=torch.max(hr_tensor[~torch.isinf(hr_tensor)]),
                        neginf=0.0
                    )

                # 3. optional: 全局缩放因子（如果定义为 1.0 可略）
                if self.global_scale_factor is not None:
                    lr_tensor = lr_tensor * self.global_scale_factor
                    hr_tensor = hr_tensor * self.global_scale_factor
            
            elif self.norm_strategy == 'log+batch':
                # 仅应用对数变换，批次级归一化将在DataLoader的collate_fn中进行
                epsilon = 1e-8  # 防止取对数时出现问题
                lr_tensor = torch.log1p(lr_tensor + epsilon)  # log(1+x)
                hr_tensor = torch.log1p(hr_tensor + epsilon)  # log(1+x)
                
                # 检查和处理无效值
                if torch.isnan(lr_tensor).any() or torch.isinf(lr_tensor).any():
                    lr_tensor = torch.nan_to_num(lr_tensor, nan=0.0, posinf=lr_tensor.max(), neginf=0.0)
                    
                if torch.isnan(hr_tensor).any() or torch.isinf(hr_tensor).any():
                    hr_tensor = torch.nan_to_num(hr_tensor, nan=0.0, posinf=hr_tensor.max(), neginf=0.0)
            
            else:
                # 未知归一化策略，回退到独立patch归一化
                print(f"警告: 未知的归一化策略 '{self.norm_strategy}'，回退到patch归一化")
                min_val_lr, max_val_lr = lr_tensor.min(), lr_tensor.max()
                lr_tensor = (lr_tensor - min_val_lr) / (max_val_lr - min_val_lr + 1e-8) if max_val_lr > min_val_lr else torch.zeros_like(lr_tensor)
                
                min_val_hr, max_val_hr = hr_tensor.min(), hr_tensor.max()
                hr_tensor = (hr_tensor - min_val_hr) / (max_val_hr - min_val_hr + 1e-8) if max_val_hr > min_val_hr else torch.zeros_like(hr_tensor)
        
        # 返回时附带meta信息，兼容老用法
        meta = None
        if idx < len(self.patch_source_info):
            meta = self.patch_source_info[idx]
        
        return {
            'lr': lr_tensor,
            'hr': hr_tensor,
            'meta': meta
        }

    def get_patch_with_meta(self, idx):
        """
        返回 (lr_patch, hr_patch, meta_info) 方便调试和可视化
        meta_info: dict, 包含文件名、m/z索引、坐标等
        """
        # 假设self.patches存储了patch及其元信息
        lr_patch, hr_patch = self[idx][:2]
        meta = {}
        if hasattr(self, 'patch_meta') and self.patch_meta is not None:
            meta = self.patch_meta[idx]
        else:
            # 尝试从self保存的其它信息推断
            meta = {}
        return lr_patch, hr_patch, meta

    def manual_patch_filter(self, save_selected_idx_path=None, max_per_file=None):
        """
        人工筛选patch对。弹窗显示每对patch，按'y'保留，'n'舍弃，'q'提前退出。
        参数:
            save_selected_idx_path: 保存保留patch索引的路径（可选）
            max_per_file: 每个文件最多筛选多少patch（可选）
        返回:
            selected_indices: 保留的patch索引列表
        """
        import matplotlib.pyplot as plt

        selected_indices = []
        total = len(self.lr_patches)
        print(f"开始人工筛选patch对，总数: {total}")
        last_file = None
        count_per_file = 0

        for idx in range(total):
            meta = self.patch_source_info[idx] if idx < len(self.patch_source_info) else None
            hr_patch = self.hr_patches[idx]
            lr_patch = self.lr_patches[idx]
            # 显示patch对
            plt.figure(figsize=(8,4))
            plt.subplot(1,2,1)
            plt.imshow(lr_patch, cmap='gray')
            plt.title("LR Patch")
            plt.subplot(1,2,2)
            plt.imshow(hr_patch, cmap='gray')
            plt.title("HR Patch")
            plt.suptitle(f"idx={idx}\nmeta={meta}")
            plt.tight_layout()
            plt.show(block=False)
            print(f"\nidx={idx} meta={meta}")
            print("按 y 保留, n 舍弃, q 退出, s 跳过本文件剩余patch")
            key = input("选择: ").strip().lower()
            plt.close()
            # 文件切换计数
            file_id = meta[0] if meta and len(meta) > 0 else None
            if file_id != last_file:
                count_per_file = 0
                last_file = file_id
            count_per_file += 1
            if key == 'y':
                selected_indices.append(idx)
            elif key == 'q':
                print("提前退出筛选。")
                break
            elif key == 's':
                # 跳过本文件剩余patch
                print("跳过本文件剩余patch。")
                # 跳到下一个文件
                while idx+1 < total:
                    next_meta = self.patch_source_info[idx+1]
                    if next_meta[0] != file_id:
                        break
                    idx += 1
                continue
            # 限制每文件筛选数量
            if max_per_file and count_per_file >= max_per_file:
                print(f"已达本文件最大筛选数 {max_per_file}，自动跳到下一个文件。")
                while idx+1 < total:
                    next_meta = self.patch_source_info[idx+1]
                    if next_meta[0] != file_id:
                        break
                    idx += 1
                continue

        print(f"人工筛选完成，保留patch数: {len(selected_indices)}")
        if save_selected_idx_path:
            import pickle
            with open(save_selected_idx_path, 'wb') as f:
                pickle.dump(selected_indices, f)
            print(f"已保存保留patch索引到: {save_selected_idx_path}")
        return selected_indices

    def filter_by_selected_indices(self, selected_indices):
        """
        根据人工筛选结果，仅保留指定索引的patch
        """
        self.lr_patches = [self.lr_patches[i] for i in selected_indices]
        self.hr_patches = [self.hr_patches[i] for i in selected_indices]
        self.patch_source_info = [self.patch_source_info[i] for i in selected_indices]
        # 重新划分数据集
        self._split_data()
        print(f"根据人工筛选结果，数据集已缩减为 {len(self.lr_patches)} 对patch。")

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
            raise TypeError("Index must be an integer")
        # 兼容主数据集返回三元组
        return self.dataset[self.indices[idx]]
    def __len__(self):
        return len(self.indices)

def batch_norm_collate(batch):
    """
    将一批样本收集并应用批次级归一化

    参数:
        batch: [(lr_tensor, hr_tensor, meta), ...] 样本列表

    返回:
        归一化后的批次数据 (lr_batch, hr_batch, meta_batch)
    """
    # 支持 batch 为 (lr, hr, meta) 或 (lr, hr)
    lr_tensors, hr_tensors, meta_list = [], [], []
    for b in batch:
        lr_tensors.append(b[0])
        hr_tensors.append(b[1])
        if len(b) > 2:
            meta_list.append(b[2])
        else:
            meta_list.append(None)

    lr_batch = torch.stack(lr_tensors)
    hr_batch = torch.stack(hr_tensors)

    lr_min = lr_batch.min()
    lr_max = lr_batch.max()
    if lr_max > lr_min:
        lr_batch = (lr_batch - lr_min) / (lr_max - lr_min + 1e-8)

    hr_min = hr_batch.min()
    hr_max = hr_batch.max()
    if hr_max > hr_min:
        hr_batch = (hr_batch - hr_min) / (hr_max - hr_min + 1e-8)

    return lr_batch, hr_batch, meta_list  # 始终返回三元组

def log_batch_norm_collate(batch):
    """
    将一批样本收集并应用log+batch归一化策略
    - 假设输入的tensor已经过对数变换
    - 在批次级别应用min-max归一化

    参数:
        batch: [(lr_tensor, hr_tensor, meta), ...] 样本列表

    返回:
        归一化后的批次数据 (lr_batch, hr_batch, meta_batch)
    """
    lr_tensors, hr_tensors, meta_list = [], [], []
    for b in batch:
        lr_tensors.append(b[0])
        hr_tensors.append(b[1])
        if len(b) > 2:
            meta_list.append(b[2])
        else:
            meta_list.append(None)

    lr_batch = torch.stack(lr_tensors)
    hr_batch = torch.stack(hr_tensors)

    lr_min = lr_batch.min()
    lr_max = lr_batch.max()
    if lr_max > lr_min:
        lr_batch = (lr_batch - lr_min) / (lr_max - lr_min + 1e-8)

    hr_min = hr_batch.min()
    hr_max = hr_batch.max()
    if hr_max > hr_min:
        hr_batch = (hr_batch - hr_min) / (hr_max - hr_min + 1e-8)

    return lr_batch, hr_batch, meta_list  # 始终返回三元组