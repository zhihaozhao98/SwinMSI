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
from config import (
    PATCH_HR_MIN_NONZERO_RATIO, PATCH_HR_MIN_INTENSITY_THRESHOLD, PATCH_HR_MAX_INTENSITY_THRESHOLD,
    PATCH_LR_MIN_NONZERO_RATIO, PATCH_LR_MIN_INTENSITY_THRESHOLD, PATCH_LR_MAX_INTENSITY_THRESHOLD,
    PATCH_FILTER_MODE,      # 新增导入
    LOG_HIGH_CLIP,          # 新增
    LOG_EXPAND_RATIO,       # 新增
    MSI_ZERO_MASK_THRESHOLD, # 新增
    ENABLE_AUGMENTATION,    # 新增
    AUGMENTATION_PROB,      # 新增
    AUGMENTATION_ROTATION,  # 新增
    AUGMENTATION_FLIP,      # 新增
    AUGMENTATION_INTENSITY,
    PATCH_MIN_CONNECTED_COMPONENT_SIZE,
    PATCH_MIN_MAX_COMPONENT_RATIO
)
from .patch_operations import patch_has_sufficient_data
import json

def compute_global_log_range(cube, mask_thr=1e-6, high_clip=99.5, expand_ratio=0.03, eps=1e-8):
    """
    备选的 compute_global_log_range 实现（用于预计算 log 范围）。
    参数:
        cube: numpy array，形状 (H, W, C) 或 (H, W) 或 (H, W, channels)
        mask_thr: 将低于该阈值视为背景/掩码
        high_clip: 计算上界时使用的百分位数（例如 99.5）
        expand_ratio: 扩展范围的比例（例如 0.03 表示扩展3%）
        eps: 对数稳定项
    返回:
        (min_log, max_log, eps) 三元组，均为 float
    行为:
        - 提取所有大于 mask_thr 的像素，做 log(1 + x + eps)，计算 min 和 high_clip 百分位作为范围。
        - 应用 expand_ratio 扩展范围以避免边界裁剪。
        - 如果没有有效像素，返回 (0.0, 1.0, eps) 的安全默认值。
    """
    try:
        vals = cube.flatten() if cube is not None else np.array([])
        if vals.size == 0:
            return 0.0, 1.0, eps
        
        # 只保留大于阈值的值
        vals = vals[vals > mask_thr]
        if vals.size == 0:
            return 0.0, 1.0, eps
        
        # 计算对数值
        logs = np.log(vals + 1.0 + eps)
        min_log = float(np.min(logs))
        max_log = float(np.percentile(logs, high_clip))
        
        # === 新增：应用扩展比例 ===
        if expand_ratio > 0:
            log_range = max_log - min_log
            expansion = log_range * expand_ratio
            min_log = min_log - expansion
            max_log = max_log + expansion
        # ===========================
        
        if max_log <= min_log:
            max_log = min_log + 1.0
        
        return min_log, max_log, float(eps)
    except Exception:
        return 0.0, 1.0, float(eps)

class MSIPatchDatasetOverlapping(Dataset):
    def __init__(self, file_pairs, reference_mzs,
                 patch_size_lr, patch_size_hr, step_lr, step_hr,
                 downsample_factor,
                 train_ratio=0.7, val_ratio=0.2, random_seed=42,
                 norm_strategy='absolute',
                 global_scale_factor=None,
                 downsample_method='skip',
                 load_path=None, save_path=None,
                 data_format='imzml',
                 lr_pad_multiple=16, hr_pad_multiple=None,
                 manual_filter=False,
                 use_whole_image=True,
                 auto_split=True,
                 enable_augmentation=ENABLE_AUGMENTATION): # 新增参数
        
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
        self.use_whole_image = use_whole_image  # 确保属性与参数一致
        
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
        # 兼容性字段：在 __init__ 中预先声明 patch_meta 以避免静态分析/访问时报错
        self.patch_meta = None
        self.batch_norm_enabled = (norm_strategy == 'batch')  # 是否启用批次级归一化
    
        # MODIFIED: Indices for train, validation, and test sets
        self.train_indices = []
        self.val_indices = []
        self.test_indices = []
        self.train_indices_set = set() # 新增：用于快速查找训练样本
        self.enable_augmentation = enable_augmentation # 新增
        self.file_log_params = {}  # 存储每个文件的归一化参数 {file_path: (min, max)}
        
        # === 新增：存储按文件过滤的参考m/z ===
        self.per_file_filtered_mzs = {}
        # LR padding到16的倍数
        self.lr_pad_multiple = lr_pad_multiple
        # HR padding到16*超分倍数的倍数
        if hr_pad_multiple is None:
            from config import CURRENT_STAGE
            self.hr_pad_multiple = lr_pad_multiple * CURRENT_STAGE  # 根据超分倍数自动计算
        else:
            self.hr_pad_multiple = hr_pad_multiple
    
        # 尝试加载预处理数据，如果失败则重新处理
        if load_path and os.path.exists(load_path):
            load_success = self.load_processed_data(load_path)
            if not load_success:
                print("加载预处理数据失败，将重新处理数据...")
                self._load_and_patch_data()
                if auto_split:
                    self._split_data()
                
                if save_path:
                    self.save_processed_data(save_path)
        else:
            # 加载数据并划分训练/验证/测试集
            self._load_and_patch_data()
            if auto_split:
                self._split_data()
            
            if save_path:
                self.save_processed_data(save_path)
    

    def save_processed_data(self, save_path):
        """保存处理好的数据到磁盘"""
        import pickle
        
        # === 新增：保存前验证参数 ===
        print("\n=== 保存预处理数据 ===")
        file_params = getattr(self, 'file_log_params', {})
        print(f"file_log_params 数量: {len(file_params)}")
        if file_params:
            sample_keys = list(file_params.keys())[:3]
            print("示例键:")
            for key in sample_keys:
                val = file_params[key]
                print(f"  • {os.path.basename(key)}: {val}")
        # ===============================
        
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
            'per_file_filtered_mzs': self.per_file_filtered_mzs,
            'file_log_params': file_params,  # 使用验证后的参数
            'config': {
                'enable_augmentation': self.enable_augmentation, # 保存增强配置
                'norm_strategy': self.norm_strategy,
                'patch_size_lr': self.patch_size_lr,
                'patch_size_hr': self.patch_size_hr,
                'step_lr': self.step_lr,
                'step_hr': self.step_hr,
                'downsample_factor': self.downsample_factor,
                'downsample_method': self.downsample_method,
                'train_ratio': self.train_ratio,
                'val_ratio': self.val_ratio,
                'random_seed': self.random_seed,
                'reference_mzs_hash': hash(tuple(sorted(self.global_reference_mzs))),
                'ref_mz_count': len(self.global_reference_mzs),
                'file_pairs_count': len(self.file_pairs),
                'file_log_params': file_params  # config 中也保存
            }
        }
        # 新增：同时保存数据集级全局归一化参数，避免下次加载重复计算
        if hasattr(self, 'global_min'):
            data_to_save['global_min'] = self.global_min
        if hasattr(self, 'global_max'):
            data_to_save['global_max'] = self.global_max
        if hasattr(self, 'global_log_params'):
            data_to_save['global_log_params'] = self.global_log_params
        
        print(f"正在保存预处理数据到: {save_path}")
        with open(save_path, 'wb') as f:
            pickle.dump(data_to_save, f, protocol=4)
        
        print(f"✓ 数据保存成功! 文件大小: {os.path.getsize(save_path) / (1024*1024):.2f} MB")
        
        # === 新增：保存后立即验证 ===
        print("\n=== 验证保存结果 ===")
        with open(save_path, 'rb') as f:
            verify_data = pickle.load(f)
        
        saved_params = verify_data.get('file_log_params', {})
        config_params = verify_data.get('config', {}).get('file_log_params', {})
        
        if saved_params:
            sample_key = list(saved_params.keys())[0]
            print(f"示例: {os.path.basename(sample_key)} -> {saved_params[sample_key]}")
        print("=" * 50 + "\n")
        # ===============================

    def load_processed_data(self, load_path, validate_config=True):
        """加载预处理好的数据"""
        import pickle

        print(f"正在加载预处理数据: {load_path}")
        print("提示: 加载的是未归一化的原始patch数据")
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
            
            # 新增：重建训练集索引集合，用于增强判断
            self.train_indices_set = set(self.train_indices)

            self.image_norm_params = loaded_data['image_norm_params']
            self.channel_norm_params = loaded_data['channel_norm_params']
            self.patch_source_info = loaded_data['patch_source_info']

            # === 新增：在加载后裁剪HR patches到下采样因子的倍数 ===
            print("\n检查并裁剪HR patches到下采样因子的倍数...")
            cropped_count = 0
            for i in tqdm(range(len(self.hr_patches)), desc="裁剪HR patches"):
                hr_patch = self.hr_patches[i]
                lr_patch = self.lr_patches[i]
                
                # 获取HR尺寸
                hr_h, hr_w = hr_patch.shape if isinstance(hr_patch, np.ndarray) else hr_patch.shape[-2:]
                
                # 计算裁剪后的尺寸（向下取整到下采样因子的倍数）
                cropped_h = (hr_h // self.downsample_factor) * self.downsample_factor
                cropped_w = (hr_w // self.downsample_factor) * self.downsample_factor
                
                # 如果需要裁剪
                if cropped_h != hr_h or cropped_w != hr_w:
                    # 裁剪HR patch（从中心裁剪）
                    if isinstance(hr_patch, np.ndarray):
                        self.hr_patches[i] = hr_patch[:cropped_h, :cropped_w]
                    else:
                        self.hr_patches[i] = hr_patch[:cropped_h, :cropped_w]
                    
                    cropped_count += 1
                
                # 同时检查LR是否需要调整
                lr_h, lr_w = lr_patch.shape if isinstance(lr_patch, np.ndarray) else lr_patch.shape[-2:]
                expected_lr_h = cropped_h // self.downsample_factor
                expected_lr_w = cropped_w // self.downsample_factor
                
                # 如果LR尺寸不匹配，也进行裁剪
                if lr_h != expected_lr_h or lr_w != expected_lr_w:
                    if isinstance(lr_patch, np.ndarray):
                        self.lr_patches[i] = lr_patch[:expected_lr_h, :expected_lr_w]
                    else:
                        self.lr_patches[i] = lr_patch[:expected_lr_h, :expected_lr_w]
            
            print(f"✓ 裁剪完成: {cropped_count}/{len(self.hr_patches)} 个patches被裁剪")
            
            # 验证裁剪结果
            if cropped_count > 0:
                sample_idx = 0
                hr_h, hr_w = self.hr_patches[sample_idx].shape if isinstance(self.hr_patches[sample_idx], np.ndarray) else self.hr_patches[sample_idx].shape[-2:]
                lr_h, lr_w = self.lr_patches[sample_idx].shape if isinstance(self.lr_patches[sample_idx], np.ndarray) else self.lr_patches[sample_idx].shape[-2:]
                print(f"验证裁剪结果（sample 0）:")
                print(f"  HR尺寸: {hr_h}x{hr_w} (是{self.downsample_factor}的倍数: {hr_h % self.downsample_factor == 0 and hr_w % self.downsample_factor == 0})")
                print(f"  LR尺寸: {lr_h}x{lr_w}")
                print(f"  比例关系: HR={hr_h}x{hr_w}, LR×{self.downsample_factor}={lr_h*self.downsample_factor}x{lr_w*self.downsample_factor}")
            # ================================================
            
            # 新增：加载全局最小值和最大值
            if 'global_min' in loaded_data:
                self.global_min = loaded_data['global_min']
                # 新增映射
                self.global_min_intensity = self.global_min
            if 'global_max' in loaded_data:
                self.global_max = loaded_data['global_max']
                # 新增映射
                self.global_max_intensity = self.global_max
            if 'global_log_params' in loaded_data:
                self.global_log_params = loaded_data['global_log_params']
                try:
                    print(f"已加载数据集级log范围: "
                          f"[{self.global_log_params['min_log']:.3f}, {self.global_log_params['max_log']:.3f}]")
                except Exception:
                    pass
            # 若关键属性缺失则重算
            if not hasattr(self, 'global_max_intensity') or not hasattr(self, 'global_log_params'):
                print("已加载数据缺少统一归一化关键参数，重新计算全局范围...")
                self._compute_dataset_global_ranges()
            
            patch_count = len(self.lr_patches)
            print(f"成功加载数据! 总共 {patch_count} 对patches（原始未归一化数据）")
            print(f"当前归一化策略: {self.norm_strategy}")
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

        # 新增：创建集合用于快速查找
        self.train_indices_set = set(self.train_indices)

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
        """加载数据并提取patches（增加数据检查）"""
        print("Loading data and extracting patches...")
        total_patches_added = 0
        skipped_hr = 0
        skipped_lr = 0

        # 使用类实例变量
        LR_PAD_MULTIPLE = self.lr_pad_multiple

        # === 修改：调用新的辅助函数来做预计算（如果需要） ===
        if self.norm_strategy == 'log_unified_diffusion_norm':
            self._precompute_log_params()
        # ==================================

        if self.use_whole_image:
            print(f"整图模式: LR padding到{LR_PAD_MULTIPLE}的倍数，HR自动调整为LR的{self.downsample_factor}倍")
        else:
            print(f"滑动窗口模式: LR大小={self.patch_size_lr}, 步长={self.step_lr}, HR大小={self.patch_size_hr}, 步长={self.step_hr}")
            print(f"Padding策略: LR padding到{LR_PAD_MULTIPLE}的倍数")

        for hr_path, lr_path in tqdm(self.file_pairs, desc="Loading Files"):
            hr_cube, hr_h, hr_w = load_imzml_to_cube(hr_path, self.global_reference_mzs)
            lr_cube, lr_h, lr_w = load_imzml_to_cube(lr_path, self.global_reference_mzs)
            
            if hr_cube is None or lr_cube is None:
                continue
            
            # === 新增：数据清洗 ===
            # 检测并裁剪异常值
            hr_non_zero = hr_cube[hr_cube > 0]
            if len(hr_non_zero) > 0:
                hr_99p = np.percentile(hr_non_zero, 99.9)
                if hr_99p > 1e6:  # 如果99.9%分位点超过100万
                    print(f"⚠️  检测到HR异常值，进行裁剪: 99.9%分位={hr_99p:.2e}")
                    hr_cube = np.clip(hr_cube, 0, hr_99p)
            
            lr_non_zero = lr_cube[lr_cube > 0]
            if len(lr_non_zero) > 0:
                lr_99p = np.percentile(lr_non_zero, 99.9)
                if lr_99p > 1e6:
                    print(f"⚠️  检测到LR异常值，进行裁剪: 99.9%分位={lr_99p:.2e}")
                    lr_cube = np.clip(lr_cube, 0, lr_99p)
            # =======================

            # 计算图像级归一化参数（使用鲁棒百分位）
            if hr_path not in self.image_norm_params:
                hr_flat = hr_cube[hr_cube > 0] if np.any(hr_cube > 0) else hr_cube.flatten()
                if hr_flat.size > 50:
                    hmin, hmax = (np.percentile(hr_flat, 1), np.percentile(hr_flat, 99))
                else:
                    hmin, hmax = float(np.min(hr_flat)), float(np.max(hr_flat))
                if hmax <= hmin:
                    hmax = hmin + 1.0
                self.image_norm_params[hr_path] = (float(hmin), float(hmax))

            # === 新增：为 LR 也写入文件级 min/max，供 unified_diffusion_norm 使用 ===
            if lr_path not in self.image_norm_params:
                lr_nonzero = lr_cube[lr_cube > 0]
                if lr_nonzero.size > 50:
                    lmin, lmax = (np.percentile(lr_nonzero, 1), np.percentile(lr_nonzero, 99.5))
                else:
                    lmin, lmax = float(lr_cube.min()), float(lr_cube.max())
                if lmax <= lmin:
                    lmax = lmin + 1.0
                self.image_norm_params[lr_path] = (float(lmin), float(lmax))

                if lr_path not in self.file_log_params:
                    epsilon = 1e-8
                    lr_vals = lr_cube[lr_cube > MSI_ZERO_MASK_THRESHOLD]
                    if lr_vals.size > 0:
                        logs = np.log(lr_vals + 1.0 + epsilon)
                        min_log = float(logs.min())
                        
                        # === 修复：使用配置变量而非硬编码 ===
                        max_log = float(np.percentile(logs, LOG_HIGH_CLIP))
                        # ===================================
                        
                        if max_log <= min_log:
                            max_log = min_log + 1.0
                    else:
                        min_log, max_log = 0.0, 1.0
                    self.file_log_params[lr_path] = (min_log, max_log, epsilon)

            # 集成尺寸调整
            adjusted_lr_cube, adjusted_hr_cube, adjustment_info = adjust_dimensions_for_superres(
                lr_cube, hr_cube, downsample_factor=self.downsample_factor, mode='pad'
            )
            if not adjustment_info.get("success", True):
                print(f"尺寸调整失败: {adjustment_info.get('message', '')}，跳过该文件对")
                continue
            lr_cube = adjusted_lr_cube
            hr_cube = adjusted_hr_cube

            # === 新增：根据筛选模式计算当前文件的阈值 ===
            if PATCH_FILTER_MODE == 'relative_image':
                # 计算当前图像的全局最大值
                hr_max = np.max(hr_cube) if hr_cube.size > 0 else 1.0
                lr_max = np.max(lr_cube) if lr_cube.size > 0 else 1.0
                
                # 计算相对阈值 (例如 0.01 * Max)
                curr_hr_min_thr = hr_max * PATCH_HR_MIN_INTENSITY_THRESHOLD
                curr_lr_min_thr = lr_max * PATCH_LR_MIN_INTENSITY_THRESHOLD
                
                # 处理最大阈值 (通常为0表示不限制)
                curr_hr_max_thr = hr_max * PATCH_HR_MAX_INTENSITY_THRESHOLD if PATCH_HR_MAX_INTENSITY_THRESHOLD > 0 else 0
                curr_lr_max_thr = lr_max * PATCH_LR_MAX_INTENSITY_THRESHOLD if PATCH_LR_MAX_INTENSITY_THRESHOLD > 0 else 0
                
                print(f"  [筛选阈值] 模式: relative_image")
                print(f"    HR Max: {hr_max:.2e} -> Min Thr: {curr_hr_min_thr:.2e}")
                print(f"    LR Max: {lr_max:.2e} -> Min Thr: {curr_lr_min_thr:.2e}")
            else:
                # 绝对模式，直接使用配置值
                curr_hr_min_thr = PATCH_HR_MIN_INTENSITY_THRESHOLD
                curr_lr_min_thr = PATCH_LR_MIN_INTENSITY_THRESHOLD
                curr_hr_max_thr = PATCH_HR_MAX_INTENSITY_THRESHOLD
                curr_lr_max_thr = PATCH_LR_MAX_INTENSITY_THRESHOLD
            # ==========================================

            # 统计信息
            file_valid_patches = 0
            file_skipped_hr = 0
            file_skipped_lr = 0

            if self.use_whole_image:
                # ========== 整图模式 ==========
                # 对每个m/z通道，将整个通道图像作为一个"patch"
                for channel_idx in range(hr_cube.shape[2]):
                    lr_channel = lr_cube[:, :, channel_idx]
                    hr_channel = hr_cube[:, :, channel_idx]
                    
                    # 筛选有效的通道（整个通道）
                    hr_valid = patch_has_sufficient_data(
                        hr_channel,
                        PATCH_HR_MIN_NONZERO_RATIO,
                        curr_hr_min_thr,
                        curr_hr_max_thr,
                        min_connected_component_size=PATCH_MIN_CONNECTED_COMPONENT_SIZE,
                        min_max_component_ratio=PATCH_MIN_MAX_COMPONENT_RATIO
                    )
                    lr_valid = patch_has_sufficient_data(
                        lr_channel,
                        PATCH_LR_MIN_NONZERO_RATIO,
                        curr_lr_min_thr,
                        curr_lr_max_thr,
                        min_connected_component_size=PATCH_MIN_CONNECTED_COMPONENT_SIZE,
                        min_max_component_ratio=PATCH_MIN_MAX_COMPONENT_RATIO
                    )
                    
                    if not hr_valid:
                        skipped_hr += 1
                        file_skipped_hr += 1
                        continue
                    if not lr_valid:
                        skipped_lr += 1
                        file_skipped_lr += 1
                        continue
                    
                    # 将整个通道作为一个样本添加到数据集
                    self.hr_patches.append(hr_channel)
                    self.lr_patches.append(lr_channel)
                    # 记录源信息（整图模式下坐标为(0,0)）
                    self.patch_source_info.append((hr_path, lr_path, channel_idx, (0, 0), (0, 0)))
                    
                    total_patches_added += 1
                    file_valid_patches += 1
                
                print(f"文件: {os.path.basename(hr_path)} / {os.path.basename(lr_path)} 提取有效通道数（整图模式）: {file_valid_patches} (跳过HR: {file_skipped_hr}, 跳过LR: {file_skipped_lr})")
            else:
                # ========== 滑动窗口模式 ==========
                # 对每个m/z通道，使用滑动窗口提取patch
                for channel_idx in range(hr_cube.shape[2]):
                    lr_channel = lr_cube[:, :, channel_idx]
                    hr_channel = hr_cube[:, :, channel_idx]
                    
                    lr_h, lr_w = lr_channel.shape
                    hr_h, hr_w = hr_channel.shape
                    
                    # 使用滑动窗口提取小patch
                    for y in range(0, lr_h - self.patch_size_lr + 1, self.step_lr):
                        for x in range(0, lr_w - self.patch_size_lr + 1, self.step_lr):
                            # 提取LR patch
                            lr_patch = lr_channel[y:y + self.patch_size_lr, x:x + self.patch_size_lr]
                            
                            # 计算HR patch的对应位置
                            hr_y = y * self.downsample_factor
                            hr_x = x * self.downsample_factor
                            hr_patch_size = self.patch_size_lr * self.downsample_factor
                            
                            # 确保不超出HR图像边界
                            if hr_y + hr_patch_size > hr_h or hr_x + hr_patch_size > hr_w:
                                continue
                            
                            # 提取HR patch
                            hr_patch = hr_channel[hr_y:hr_y + hr_patch_size, hr_x:hr_x + hr_patch_size]
                            
                            # 筛选有效的patch对
                            hr_valid = patch_has_sufficient_data(
                                hr_patch,
                                PATCH_HR_MIN_NONZERO_RATIO,
                                curr_hr_min_thr,
                                curr_hr_max_thr,
                                min_connected_component_size=PATCH_MIN_CONNECTED_COMPONENT_SIZE,
                                min_max_component_ratio=PATCH_MIN_MAX_COMPONENT_RATIO
                            )
                            lr_valid = patch_has_sufficient_data(
                                lr_patch,
                                PATCH_LR_MIN_NONZERO_RATIO,
                                curr_lr_min_thr,
                                curr_lr_max_thr,
                                min_connected_component_size=PATCH_MIN_CONNECTED_COMPONENT_SIZE,
                                min_max_component_ratio=PATCH_MIN_MAX_COMPONENT_RATIO
                            )
                            
                            if not hr_valid:
                                skipped_hr += 1
                                file_skipped_hr += 1
                                continue
                            if not lr_valid:
                                skipped_lr += 1
                                file_skipped_lr += 1
                                continue
                            
                            # 添加有效patch对到数据集
                            self.hr_patches.append(hr_patch)
                            self.lr_patches.append(lr_patch)
                            # 记录patch源信息（包含坐标信息）
                            self.patch_source_info.append((hr_path, lr_path, channel_idx, (hr_y, hr_x), (y, x)))
                            
                            total_patches_added += 1
                            file_valid_patches += 1
                
                print(f"文件: {os.path.basename(hr_path)} / {os.path.basename(lr_path)} 提取有效patch数（滑动窗口）: {file_valid_patches} (跳过HR: {file_skipped_hr}, 跳过LR: {file_skipped_lr})")

        mode_str = "通道图像" if self.use_whole_image else "patches"
        print(f"总共加载了 {total_patches_added} 对 LR/HR {mode_str} 用于训练/验证/测试。")
        print(f"跳过无效HR {mode_str}数: {skipped_hr}，跳过无效LR {mode_str}数: {skipped_lr}")

        if len(self.lr_patches) == 0:
            raise ValueError(f"未能提取任何有效的 {mode_str}。请检查文件路径、格式、尺寸和过滤条件。")
        # 在生成全部 patches 后统一计算全局范围（仅原始强度）
        self._compute_dataset_global_ranges()

        # 人工筛选逻辑保持不变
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
        print(f"{'人工筛选后' if self.manual_filter else ''}最终可用{mode_str}数: {len(self.lr_patches)}")

    def _show_and_confirm_patch(self, idx):
        """显示单个patch对并让用户决定是否保留"""
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        # 1. 创建一个更合理尺寸的图形窗口
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        fig.suptitle(f"Patch Pair {idx+1}/{len(self.lr_patches)}", fontsize=16)

        # 获取patch元数据
        meta = self.patch_source_info[idx]
        hr_path = meta[0]
        lr_path = meta[1]
        channel_idx = meta[2]
        hr_file = os.path.basename(hr_path)
        lr_file = os.path.basename(lr_path)

        # 获取patch数据
        lr_patch = self.lr_patches[idx]
        hr_patch = self.hr_patches[idx]

        # 计算强度范围（统一使用相同的颜色范围）
        min_intensity = min(np.min(lr_patch), np.min(hr_patch))
        max_intensity = max(np.max(lr_patch), np.max(hr_patch))

        # 计算统计信息
        lr_mean, lr_std = np.mean(lr_patch), np.std(lr_patch)
        hr_mean, hr_std = np.mean(hr_patch), np.std(hr_patch)

        # 显示LR和HR patch
        im1 = ax1.imshow(lr_patch, cmap='viridis', vmin=min_intensity, vmax=max_intensity, aspect='auto')
        ax1.set_title(f"LR Patch\n{lr_file}\nmean={lr_mean:.2f}, std={hr_mean:.2f}")
        ax1.set_xlabel(f"Channel: {channel_idx}")

        im2 = ax2.imshow(hr_patch, cmap='viridis', vmin=min_intensity, vmax=max_intensity, aspect='auto')
        ax2.set_title(f"HR Patch\n{hr_file}\nmean={hr_mean:.2f}, std={hr_std:.2f}")
        ax2.set_xlabel(f"Channel: {channel_idx}")

        # 2. 手动调整布局，为标题和按钮留出空间
        # 参数：left, bottom, right, top, wspace, hspace
        fig.subplots_adjust(left=0.05, right=0.9, bottom=0.2, top=0.85, wspace=0.3)

        # 添加共享的颜色条到图的右侧
        cax = fig.add_axes((0.92, 0.2, 0.02, 0.65)) # [left, bottom, width, height]
        fig.colorbar(im1, cax=cax)

        # 3. 将按钮放置在图像下方的预留空间
        ax_keep = fig.add_axes((0.3, 0.05, 0.15, 0.075))
        ax_discard = fig.add_axes((0.55, 0.05, 0.15, 0.075))
        
        btn_keep = Button(ax_keep, 'Keep')
        btn_discard = Button(ax_discard, 'Discard')

        # 按钮回调函数
        # 使用布尔默认值 False 作为可变容器的初始值，避免类型检查器把列表元素限定为 None
        result = [False]
        def keep(event):
            result[0] = True
            plt.close()
            
        def discard(event):
            result[0] = False
            plt.close()
    
        btn_keep.on_clicked(keep)
        btn_discard.on_clicked(discard)
        
        plt.show()
        
        return result[0]

    def __len__(self):
        # The total length is the number of all loaded patches before splitting
        return len(self.lr_patches)

    def _pad_patch(self, patch, pad_multiple):
        """将patch padding到pad_multiple的整数倍"""
        import torch
        import numpy as np
        h, w = patch.shape[-2:]
        pad_h = (pad_multiple - h % pad_multiple) % pad_multiple
        pad_w = (pad_multiple - w % pad_multiple) % pad_multiple
        if pad_h == 0 and pad_w == 0:
            return patch
        pad = (0, pad_w, 0, pad_h)  # (left, right, top, bottom)
        if isinstance(patch, np.ndarray):
            patch = torch.from_numpy(patch.astype(np.float32))  # 明确指定数据类型为float32
        return torch.nn.functional.pad(patch, pad)

    def _compute_dataset_global_ranges(self):
        """从已加载的原始未归一化 patches 计算数据集级线性与 log 范围，并写入 JSON"""
        # 修改早退条件：仅当已经有 global_max_intensity 和 global_log_params 时跳过
        if hasattr(self, 'global_max_intensity') and hasattr(self, 'global_log_params'):
            return
        eps = 1e-8
        thr = MSI_ZERO_MASK_THRESHOLD
        lr_vals = []
        hr_vals = []
        for a in self.lr_patches:
            v = a[a > thr]
            if v.size:
                lr_vals.append(v.astype(np.float32))
        for a in self.hr_patches:
            v = a[a > thr]
            if v.size:
                hr_vals.append(v.astype(np.float32))
        if not lr_vals and not hr_vals:
            print("全局范围回退: 无有效像素")
            self.global_min = 0.0
            self.global_max = 1.0
            self.global_log_params = dict(min_log=0.0, max_log=1.0, eps=eps)
            return
        all_lin = np.concatenate(lr_vals + hr_vals) if hr_vals else np.concatenate(lr_vals)
        if all_lin.size < 50:
            gmin = float(all_lin.min()); gmax = float(all_lin.max())
        else:
            gmin = float(np.percentile(all_lin, 1))
            gmax = float(np.percentile(all_lin, LOG_HIGH_CLIP))
        if gmax <= gmin:
            gmax = gmin + 1.0
        span = gmax - gmin
        gmin -= span * LOG_EXPAND_RATIO
        gmax += span * LOG_EXPAND_RATIO
        # === 新增：线性强度安全下限（物理非负） ===
        if gmin < 0.0:
            gmin = 0.0
            if gmax <= gmin:
                gmax = gmin + 1.0
        # =======================================
        self.global_min_intensity = gmin
        self.global_max_intensity = gmax
        # 保留旧字段兼容（新增）
        self.global_min = gmin
        self.global_max = gmax

        all_log = np.log(all_lin + 1.0 + eps)
        min_log = float(np.min(all_log))
        max_log = float(np.percentile(all_log, LOG_HIGH_CLIP))
        if max_log <= min_log:
            max_log = min_log + 1.0
        span_log = max_log - min_log
        min_log -= span_log * LOG_EXPAND_RATIO
        max_log += span_log * LOG_EXPAND_RATIO
        # === 新增：log(1+x+eps) 安全下限（理论非负） ===
        if min_log < 0.0:
            min_log = 0.0
            if max_log <= min_log:
                max_log = min_log + 1.0
        # =======================================
        self.global_log_params = dict(min_log=min_log, max_log=max_log, eps=eps)

        print(f"[数据集全局线性范围] min={gmin:.3f} max={gmax:.3f}")
        print(f"[数据集全局log范围] min_log={min_log:.3f} max_log={max_log:.3f}")
        out_json = os.path.join(os.getcwd(), "global_norm_params.json")
        try:
            with open(out_json, 'w') as f:
                json.dump({
                    'linear': {
                        'min': self.global_min_intensity,
                        'max': self.global_max_intensity
                    },
                    'log': self.global_log_params
                }, f, indent=2)
            print(f"✓ 全局归一化参数已写入 {out_json}")
        except Exception as e:
            print(f"写入全局归一化 JSON 失败: {e}")

    def _augment_pair(self, lr, hr):
        """对LR和HR patch对进行同步数据增强"""
        # 确保是numpy数组
        if not isinstance(lr, np.ndarray): lr = np.array(lr)
        if not isinstance(hr, np.ndarray): hr = np.array(hr)
        
        # 1. 几何变换 (Flip & Rotate)
        if AUGMENTATION_FLIP:
            # 水平翻转 (50%概率)
            if random.random() < 0.5:
                lr = np.flip(lr, axis=1)
                hr = np.flip(hr, axis=1)
            # 垂直翻转 (50%概率)
            if random.random() < 0.5:
                lr = np.flip(lr, axis=0)
                hr = np.flip(hr, axis=0)
        
        if AUGMENTATION_ROTATION:
            # 随机旋转 0, 90, 180, 270 度
            k = random.randint(0, 3)
            if k > 0:
                lr = np.rot90(lr, k)
                hr = np.rot90(hr, k)
        
        # 2. 强度变换 (Intensity) - 仅在启用时应用
        if AUGMENTATION_INTENSITY and random.random() < AUGMENTATION_PROB:
            # 随机对比度/缩放 (0.9 ~ 1.1)
            alpha = random.uniform(0.9, 1.1)
            lr = lr * alpha
            hr = hr * alpha # 保持LR/HR比例一致
        
        # 确保内存连续，避免torch转换报错
        return np.ascontiguousarray(lr), np.ascontiguousarray(hr)

    def __getitem__(self, idx):
        """获取数据集中的一项，并应用数据增强"""
        # 确保索引有效
        if idx >= len(self.lr_patches):
            raise IndexError(f"Index {idx} out of bounds for dataset with length {len(self.lr_patches)}")
        
        # 获取原始patch
        lr_patch = self.lr_patches[idx]
        hr_patch = self.hr_patches[idx]

        # === 新增：数据增强 ===
        # 仅对训练集数据应用增强，且根据配置决定
        if self.enable_augmentation and (idx in self.train_indices_set):
            lr_patch, hr_patch = self._augment_pair(lr_patch, hr_patch)
        # ====================

        # === 统一构造为 [C,H,W] 的张量 ===
        if isinstance(lr_patch, np.ndarray):
            lr_tensor = torch.from_numpy(lr_patch.astype(np.float32))
        else:
            lr_tensor = lr_patch.to(torch.float32)
        if isinstance(hr_patch, np.ndarray):
            hr_tensor = torch.from_numpy(hr_patch.astype(np.float32))
        else:
            hr_tensor = hr_patch.to(torch.float32)
        if lr_tensor.ndim == 2:
            lr_tensor = lr_tensor.unsqueeze(0)
        if hr_tensor.ndim == 2:
            hr_tensor = hr_tensor.unsqueeze(0)

        # 背景掩码（仅用于把背景映射到 -1，不影响通道数）
        lr_mask = (lr_tensor > MSI_ZERO_MASK_THRESHOLD)
        hr_mask = (hr_tensor > MSI_ZERO_MASK_THRESHOLD)

        # padding 后计算目标 HR 尺寸
        lr_tensor = self._pad_patch(lr_tensor, self.lr_pad_multiple)
        lr_h, lr_w = lr_tensor.shape[-2:]
        target_hr_h = lr_h * self.downsample_factor
        target_hr_w = lr_w * self.downsample_factor

        # 对 HR 进行 pad 或中心裁剪保证与目标对应
        h_hr, w_hr = hr_tensor.shape[-2:]
        # 先裁剪过大的，再pad不足的
        if h_hr > target_hr_h or w_hr > target_hr_w:
            crop_top = max(0, (h_hr - target_hr_h) // 2)
            crop_left = max(0, (w_hr - target_hr_w) // 2)
            hr_tensor = hr_tensor[..., crop_top:crop_top + target_hr_h, crop_left:crop_left + target_hr_w]
            h_hr, w_hr = hr_tensor.shape[-2:]
        pad_h_hr = target_hr_h - h_hr
        pad_w_hr = target_hr_w - w_hr
        if pad_h_hr > 0 or pad_w_hr > 0:
            hr_tensor = F.pad(hr_tensor, (0, pad_w_hr, 0, pad_h_hr))
        # === 修复：padding / 裁剪后重新计算掩码，避免尺寸不匹配 ===
        lr_mask = (lr_tensor > MSI_ZERO_MASK_THRESHOLD)
        hr_mask = (hr_tensor > MSI_ZERO_MASK_THRESHOLD)
        # ==============================================
        meta = {}
        # === 修改：log_unified_diffusion_norm 分支 ===
        if self.norm_strategy == 'log_unified_diffusion_norm':
            # 1. 获取全局参数
            # 我们需要 log(global_max + 1) 作为归一化的分母
            g_max = self.global_max_intensity if hasattr(self, 'global_max_intensity') else 1.0

            # 计算 Log 域的最大值 (Global Log Max)
            eps = 1e-8
            global_log_max = float(np.log(g_max + 1.0 + eps))
            global_log_min = 0.0 # 假设最小是0

            def norm_log_with_mask(tensor_in, mask_in):
                out = torch.ones_like(tensor_in) * (-1.0) # 背景 -1
                m = mask_in.bool()
                if m.any():
                    valid = tensor_in[m]
                    # Log 变换
                    logs = torch.log(valid + 1.0 + eps)
                    # 归一化到 [0, 1] (使用全局 Log Max)
                    norm01 = logs / (global_log_max + 1e-8)
                    norm01 = torch.clamp(norm01, 0.0, 1.0)
                    # 映射到 [-1, 1]
                    out[m] = norm01 * 2.0 - 1.0
                return out

            lr_tensor = norm_log_with_mask(lr_tensor, lr_mask)
            hr_tensor = norm_log_with_mask(hr_tensor, hr_mask)

            meta = {
                'norm_type': 'log_unified_diffusion_norm',
                'global_log_max': global_log_max,
                'eps': eps
            }
        
        # 背景掩码（仅用于把背景映射到 -1，不影响通道数）
        lr_mask = (lr_tensor > MSI_ZERO_MASK_THRESHOLD)
        hr_mask = (hr_tensor > MSI_ZERO_MASK_THRESHOLD)

        # padding 后计算目标 HR 尺寸
        lr_tensor = self._pad_patch(lr_tensor, self.lr_pad_multiple)
        lr_h, lr_w = lr_tensor.shape[-2:]
        target_hr_h = lr_h * self.downsample_factor
        target_hr_w = lr_w * self.downsample_factor

        # 对 HR 进行 pad 或中心裁剪保证与目标对应
        h_hr, w_hr = hr_tensor.shape[-2:]
        # 先裁剪过大的，再pad不足的
        if h_hr > target_hr_h or w_hr > target_hr_w:
            crop_top = max(0, (h_hr - target_hr_h) // 2)
            crop_left = max(0, (w_hr - target_hr_w) // 2)
            hr_tensor = hr_tensor[..., crop_top:crop_top + target_hr_h, crop_left:crop_left + target_hr_w]
            h_hr, w_hr = hr_tensor.shape[-2:]
        pad_h_hr = target_hr_h - h_hr
        pad_w_hr = target_hr_w - w_hr
        if pad_h_hr > 0 or pad_w_hr > 0:
            hr_tensor = F.pad(hr_tensor, (0, pad_w_hr, 0, pad_h_hr))
        # === 修复：padding / 裁剪后重新计算掩码，避免尺寸不匹配 ===
        lr_mask = (lr_tensor > MSI_ZERO_MASK_THRESHOLD)
        hr_mask = (hr_tensor > MSI_ZERO_MASK_THRESHOLD)
        # ==============================================
        meta = {}
        # === 修改/新增：sqrt_unified_diffusion_norm 分支 ===
        if self.norm_strategy == 'sqrt_unified_diffusion_norm':
            # 1. 获取全局最大值
            g_max = self.global_max_intensity if hasattr(self, 'global_max_intensity') else 1.0

            # 计算平方根域的最大值
            global_sqrt_max = float(np.sqrt(g_max))

            def norm_sqrt_with_mask(tensor_in, mask_in):
                out = torch.ones_like(tensor_in) * (-1.0) # 背景 -1
                m = mask_in.bool()
                if m.any():
                    valid = tensor_in[m]
                    # Sqrt 变换
                    sqrts = torch.sqrt(valid)
                    # 归一化到 [0, 1]
                    norm01 = sqrts / (global_sqrt_max + 1e-8)
                    norm01 = torch.clamp(norm01, 0.0, 1.0)
                    # 映射到 [-1, 1]
                    out[m] = norm01 * 2.0 - 1.0
                return out

            lr_tensor = norm_sqrt_with_mask(lr_tensor, lr_mask)
            hr_tensor = norm_sqrt_with_mask(hr_tensor, hr_mask)
            meta = {
                'norm_type': 'sqrt_unified_diffusion_norm',
                'global_sqrt_max': global_sqrt_max
            }
        # ===== 归一化分支（精简后版本）=====
        # 增加对数域归一化（训练时若使用 log_l1 或 log 相关损失必须启用）
        if self.norm_strategy == 'log_unified_diffusion_norm':
            # 获取该patch对应的LR文件路径（优先从 patch_source_info 获取）
            lr_path = None
            if idx < len(self.patch_source_info):
                lr_path = self.patch_source_info[idx][1]

            # 优先使用 file_log_params（若已由 _precompute_log_params 生成）
            if lr_path and hasattr(self, 'file_log_params') and lr_path in self.file_log_params:
                min_log, max_log, eps = self.file_log_params[lr_path]
                min_log, max_log, eps = float(min_log), float(max_log), float(eps)
            elif hasattr(self, 'global_log_params') and self.global_log_params:
                min_log = float(self.global_log_params.get('min_log', 0.0))
                max_log = float(self.global_log_params.get('max_log', 1.0))
                eps = float(self.global_log_params.get('eps', 1e-8))
            else:
                # 最后回退：基于当前LR计算一个合理的log范围（小规模数据集时会触发）
                try:
                    arr = lr_tensor.cpu().numpy()
                    from .dataset import compute_global_log_range as _compute_log  # 本模块顶部已定义
                    min_log, max_log, eps = _compute_log(arr, mask_thr=MSI_ZERO_MASK_THRESHOLD, high_clip=LOG_HIGH_CLIP, expand_ratio=LOG_EXPAND_RATIO)
                except Exception:
                    min_log, max_log, eps = 0.0, 1.0, 1e-8

            # 对数归一化并保持掩码在 -1（背景）上
            def _norm_log_with_mask(tensor_in, mask_in):
                out = torch.ones_like(tensor_in) * (-1.0)
                m = mask_in.bool()
                # 对掩码内的有效值做 log(1+x+eps) -> 归一化 -> 映射到 [-1,1]
                if m.any():
                    valid = torch.clamp(tensor_in[m], min=0.0)
                    logs = torch.log(valid + 1.0 + eps)
                    den = (max_log - min_log + 1e-12)
                    norm01 = (logs - min_log) / den
                    norm01 = torch.clamp(norm01, 0.0, 1.0)
                    norm11 = norm01 * 2.0 - 1.0
                    out[m] = norm11
                return out

            lr_tensor = _norm_log_with_mask(lr_tensor, lr_mask)
            hr_tensor = _norm_log_with_mask(hr_tensor, hr_mask)
            meta = {
                'norm_type': 'log_unified_diffusion_norm',
                'log_params': (min_log, max_log, eps),
                'used_mask': True
            }
            
        elif self.norm_strategy == 'unified_diffusion_norm':
            # === 这是我们修改后的“全局线性归一化” ===
            
            # 1. 确保在 dataset 初始化时传入了全局最大值
            if not hasattr(self, 'global_max_intensity') or self.global_max_intensity is None:
                raise ValueError("unified_diffusion_norm 需要在 dataset 上设置 'global_max_intensity'")
                
            gmin = 0.0  # 假设最小强度总是 0
            gmax = self.global_max_intensity

            # 2. 定义一个辅助函数，它能正确处理掩码
            def norm_linear_with_mask(tensor_in, mask_in):
                # a. 初始化背景为 -1.0
                tensor_out = torch.ones_like(tensor_in) * (-1.0)
                
                # b. 获取掩码内的有效值
                m = mask_in.bool()
                if m.any():
                    valid_pixels = tensor_in[m]
                    
                    # c. 线性缩放到 [0, 1] (使用全局 GMAX)
                    #    (我们裁剪任何超过全局最大值的数据)
                    norm_01 = torch.clamp(valid_pixels / (gmax + 1e-8), 0.0, 1.0)
                    
                    # d. 映射到 [-1, 1]
                    norm_11 = norm_01 * 2.0 - 1.0
                    
                    # e. 写回
                    tensor_out[m] = norm_11
                return tensor_out

            # 3. 对 LR 和 HR 应用相同的归一化
            lr_tensor = norm_linear_with_mask(lr_tensor, lr_mask)
            hr_tensor = norm_linear_with_mask(hr_tensor, hr_mask)
            
            # 4. 记录meta信息（用于反归一化）
            meta = {
                'min_val': gmin, 
                'max_val': gmax, 
                'unified_norm': True,
                'dataset_level': True # 标记这是数据集级
            }
        
        elif self.norm_strategy == 'patch_zscore':
            # lr_tensor/hr_tensor 都是 (C, h, w)
            # 先 pad 到 16 的倍数（可选，看你是否需要跟 computeRDPPs 一致）
            padded = F.pad(lr_tensor, (
                0, (-(-lr_tensor.shape[-1]//16)*16) - lr_tensor.shape[-1],
                0, (-(-lr_tensor.shape[-2]//16)*16) - lr_tensor.shape[-2]
            ), mode='reflect')
            mean = padded.mean(dim=(-1, -2), keepdim=True)
            std  = padded.std(dim=(-1, -2), correction=0, keepdim=True).clamp_min(1e-8)
            lr_tensor = (lr_tensor - mean) / std
            hr_tensor = (hr_tensor - mean) / std
        
        elif self.norm_strategy == 'patch_minmax':
            # 同样 pad（可选），然后：
            padded = F.pad(lr_tensor, (
                0, (-(-lr_tensor.shape[-1]//16)*16) - lr_tensor.shape[-1],
                0, (-(-lr_tensor.shape[-2]//16)*16) - lr_tensor.shape[-2]
            ), mode='reflect')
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
                    # 计算一个标量用于 posinf（避免传入 Tensor）
                    finite_mask = ~torch.isinf(lr_tensor)
                    if finite_mask.any():
                        posinf_val = float(lr_tensor[finite_mask].max())
                    else:
                        posinf_val = 0.0
                    lr_tensor = torch.nan_to_num(lr_tensor, nan=0.0, posinf=posinf_val, neginf=0.0)
                if torch.isnan(hr_tensor).any() or torch.isinf(hr_tensor).any():
                    finite_mask_h = ~torch.isinf(hr_tensor)
                    if finite_mask_h.any():
                        posinf_val_h = float(hr_tensor[finite_mask_h].max())
                    else:
                        posinf_val_h = 0.0
                    hr_tensor = torch.nan_to_num(hr_tensor, nan=0.0, posinf=posinf_val_h, neginf=0.0)
                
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
        
        elif self.norm_strategy == 'batch':
            # 批次级归一化将在DataLoader的collate_fn中应用
            # 这里我们只返回未归一化的数据
            # 注意：我们仍需检查tensor是否包含有效数据，避免NaN/Inf导致训练崩溃
            if torch.isnan(lr_tensor).any() or torch.isinf(lr_tensor).any():
                finite_mask = torch.isfinite(lr_tensor)
                if finite_mask.any():
                    posinf_val = float(lr_tensor[finite_mask].max())
                else:
                    posinf_val = 0.0
                lr_tensor = torch.nan_to_num(lr_tensor, nan=0.0, posinf=posinf_val, neginf=0.0)
            if torch.isnan(hr_tensor).any() or torch.isinf(hr_tensor).any():
                finite_mask_h = torch.isfinite(hr_tensor)
                if finite_mask_h.any():
                    posinf_val_h = float(hr_tensor[finite_mask_h].max())
                else:
                    posinf_val_h = 0.0
                hr_tensor = torch.nan_to_num(hr_tensor, nan=0.0, posinf=posinf_val_h, neginf=0.0)

        elif self.norm_strategy == 'log+absolute':
            # === log+absolute 归一化 ===
            # 1. 对所有值做 log(1 + x) 压缩动态范围
            epsilon = 1e-8
            lr_tensor = torch.log1p(lr_tensor + epsilon)
            hr_tensor = torch.log1p(hr_tensor + epsilon)

            # 2. absolute：只处理 NaN/Inf，不做 min-max 缩放
            if torch.isnan(lr_tensor).any() or torch.isinf(lr_tensor).any():
                finite_mask = torch.isfinite(lr_tensor)
                if finite_mask.any():
                    posinf_val = float(lr_tensor[finite_mask].max())
                else:
                    posinf_val = 0.0
                lr_tensor = torch.nan_to_num(lr_tensor, nan=0.0, posinf=posinf_val, neginf=0.0)
            if torch.isnan(hr_tensor).any() or torch.isinf(hr_tensor).any():
                finite_mask_h = torch.isfinite(hr_tensor)
                if finite_mask_h.any():
                    posinf_val_h = float(hr_tensor[finite_mask_h].max())
                else:
                    posinf_val_h = 0.0
                hr_tensor = torch.nan_to_num(hr_tensor, nan=0.0, posinf=posinf_val_h, neginf=0.0)

            # 3. optional: 全局缩放因子（如果定义了则应用）
            if self.global_scale_factor is not None:
                lr_tensor = lr_tensor * self.global_scale_factor
                hr_tensor = hr_tensor * self.global_scale_factor
        
        elif self.norm_strategy == 'log+batch':
            # 仅应用对数变换，批次级归一化将在DataLoader的collate_fn中进行
            epsilon = 1e-8  # 防止取对数时出现问题
            lr_tensor = torch.log1p(lr_tensor + epsilon)  # log(1+x)
            hr_tensor = torch.log1p(hr_tensor + epsilon)  # log(1+x)
            
            # 检查和处理无效值：确保传入 nan_to_num 的 posinf/neginf 为 Python float（而非 Tensor）
            if torch.isnan(lr_tensor).any() or torch.isinf(lr_tensor).any():
                finite_mask = torch.isfinite(lr_tensor)
                if finite_mask.any():
                    posinf_val = float(lr_tensor[finite_mask].max().item())
                else:
                    posinf_val = 0.0
                lr_tensor = torch.nan_to_num(lr_tensor, nan=0.0, posinf=posinf_val, neginf=0.0)
                
            if torch.isnan(hr_tensor).any() or torch.isinf(hr_tensor).any():
                finite_mask_h = torch.isfinite(hr_tensor)
                if finite_mask_h.any():
                    posinf_val_h = float(hr_tensor[finite_mask_h].max().item())
                else:
                    posinf_val_h = 0.0
                hr_tensor = torch.nan_to_num(hr_tensor, nan=0.0, posinf=posinf_val_h, neginf=0.0)
        
        # 返回时附带meta信息，兼容老用法
        if meta is None:
            meta = {}
        if idx < len(self.patch_source_info):
            meta['source_info'] = self.patch_source_info[idx]
        return {'lr': lr_tensor,'hr': hr_tensor,'meta': meta}

    def get_patch_with_meta(self, idx):
        """
        返回 (lr_patch, hr_patch, meta_info) 方便调试和可视化
        meta_info: dict, 包含文件名、m/z索引、坐标等
        """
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
        人工筛选patch对。弹窗显示每对patch，通过图形界面按钮选择保留或舍弃。
        参数:
            save_selected_idx_path: 保存保留patch索引的路径（可选）
            max_per_file: 每个文件最多筛选多少patch（可选，默认不限制）
        返回:
            selected_indices: 保留的patch索引列表
        """
        selected_indices = []
        total = len(self.lr_patches)
        print(f"开始人工筛选patch对，总数: {total}")
        print("将逐对显示patch，请通过弹窗中的按钮决定是否保留。")

        for idx in range(total):
            # 调用新的、基于GUI的筛选函数
            if self._show_and_confirm_patch(idx):
                selected_indices.append(idx)
                print(f"Patch {idx+1}/{total}: 已保留")
            else:
                print(f"Patch {idx+1}/{total}: 已舍弃")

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

    # === 新增：预计算文件级 log 参数的辅助方法 ===
    def _precompute_log_params(self):
        """
        辅助函数：遍历 self.file_pairs，为 'log_unified_diffusion_norm' 策略
        预先计算并填充 self.file_log_params 字典。
        """
        if not hasattr(self, 'file_pairs') or not self.file_pairs:
            print("警告: 无法预计算log参数，'self.file_pairs' 为空。")
            return

        print("正在预计算 'log_unified_diffusion_norm' 的文件级参数...")
        if not hasattr(self, 'file_log_params'):
            self.file_log_params = {}

        for hr_path, lr_path in tqdm(self.file_pairs, desc="预计算Log范围"):
            if not self.file_log_params:
                print(f"\n=== 键格式示例 ===")
                print(f"完整路径: {lr_path}")
                print(f"文件名: {os.path.basename(lr_path)}")
                print(f"将使用完整路径作为键\n")
            
            if lr_path in self.file_log_params:
                continue
            try:
                lr_cube, _, _ = load_imzml_to_cube(lr_path, self.global_reference_mzs)
                if lr_cube is None:
                    raise RuntimeError("加载返回 None")

                # === 修复：使用导入的配置变量 ===
                g_min_log, g_max_log, g_eps = compute_global_log_range(
                    lr_cube,
                    mask_thr=MSI_ZERO_MASK_THRESHOLD,  # 使用导入的变量
                    high_clip=LOG_HIGH_CLIP,            # 使用导入的变量
                    expand_ratio=LOG_EXPAND_RATIO,      # 使用导入的变量
                    eps=1e-8
                )
                # ===================================
                
                self.file_log_params[lr_path] = (float(g_min_log), float(g_max_log), float(g_eps))
            except Exception as e:
                print(f"\n警告: 在预计算 {os.path.basename(lr_path)} 的 log 参数时失败: {e}")

        print(f"✓ log 参数预计算完成，已处理 {len(self.file_log_params)} 个文件。")
        print("\n保存的键列表:")
        for key in list(self.file_log_params.keys())[:3]:
            print(f"  - {key}")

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
    if isinstance(batch[0], dict):
        lrs = [b['lr'] for b in batch]; hrs = [b['hr'] for b in batch]; metas = [b.get('meta') for b in batch]
    else:
        lrs = [b[0] for b in batch]; hrs = [b[1] for b in batch]; metas = [b[2] if len(b) > 2 else None for b in batch]
    lr_batch = torch.stack(lrs, 0); hr_batch = torch.stack(hrs, 0)
    lr_min, lr_max = lr_batch.min(), lr_batch.max()
    if lr_max > lr_min: lr_batch = (lr_batch - lr_min) / (lr_max - lr_min + 1e-8)
    hr_min, hr_max = hr_batch.min(), hr_batch.max()
    if hr_max > hr_min: hr_batch = (hr_batch - hr_min) / (hr_max - hr_min + 1e-8)
    return {'lr': lr_batch, 'hr': hr_batch, 'meta': metas}
def log_batch_norm_collate(batch):
    if isinstance(batch[0], dict):
        lrs = [b['lr'] for b in batch]; hrs = [b['hr'] for b in batch]; metas = [b.get('meta') for b in batch]
    else:
        lrs = [b[0] for b in batch]; hrs = [b[1] for b in batch]; metas = [b[2] if len(b) > 2 else None for b in batch]
    lr_batch = torch.stack(lrs, 0); hr_batch = torch.stack(hrs, 0)
    lr_min, lr_max = lr_batch.min(), lr_batch.max()
    if lr_max > lr_min: lr_batch = (lr_batch - lr_min) / (lr_max - lr_min + 1e-8)
    hr_min, hr_max = hr_batch.min(), hr_batch.max()
    if hr_max > hr_min: hr_batch = (hr_batch - hr_min) / (hr_max - hr_min + 1e-8)
    return {'lr': lr_batch, 'hr': hr_batch, 'meta': metas}