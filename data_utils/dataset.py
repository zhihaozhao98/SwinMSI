import torch
import torch.nn.functional as F
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader
import os
import pickle
from tqdm import tqdm
import gc
import difflib
# 新增 pandas 用于读取 CSV 坐标
import pandas as pd
from .imzml_processing import load_imzml_to_cube, adjust_dimensions_for_superres, prepare_reference_mzs
from config import (
    PATCH_HR_MIN_NONZERO_RATIO, PATCH_HR_MIN_INTENSITY_THRESHOLD, PATCH_HR_MAX_INTENSITY_THRESHOLD,
    PATCH_LR_MIN_NONZERO_RATIO, PATCH_LR_MIN_INTENSITY_THRESHOLD, PATCH_LR_MAX_INTENSITY_THRESHOLD,
    PATCH_FILTER_MODE,
    PATCH_MAX_MEAN_DIFF_RATIO,
    LOG_HIGH_CLIP,
    LOG_EXPAND_RATIO,
    MSI_ZERO_MASK_THRESHOLD,
    ENABLE_AUGMENTATION,
    AUGMENTATION_PROB,
    AUGMENTATION_ROTATION,
    AUGMENTATION_FLIP,
    AUGMENTATION_INTENSITY,
    PATCH_MIN_CONNECTED_COMPONENT_SIZE,
    PATCH_MIN_MAX_COMPONENT_RATIO,
    GLOBAL_LINEAR_HIGH_CLIP,
    GLOBAL_SCALE_FACTOR,
    # === 新增：文件级自适应 global_scale ===
    ENABLE_FILEWISE_GLOBAL_SCALE,
    FILEWISE_GLOBAL_SCALE_HIGH_CLIP,
    FILEWISE_GLOBAL_SCALE_MIN,
    FILEWISE_GLOBAL_SCALE_USE_SHARED_LR_HR,
    NORM_HEADROOM_SCALE, # 新增导入
    CHANNEL_SQRT_HIGH_CLIP,  # 新增：统一 channel_sqrt 的分位数口径
    DATASET_NOISE_FLOOR,
    SANITIZE_NONFINITE_IN_DATASET,
    USE_R_PROCESSED_DATA, # 新增导入
    RESULTS_FOLDER,  # ✅ 新增: 用于 cleanup_memmap 安全判断
)
from .patch_operations import patch_has_sufficient_data
import json
import shutil
import tempfile
import atexit

# === 对齐参数（可调）===
ALIGN_MZ_TOLERANCE = 0.1
_ALIGN_LOGGED = False

class LazyMemmapArray:
    """
    一个 Windows 多进程安全的 np.memmap 包装器。
    它只存储路径和元数据，不持有打开的文件句柄，因此可以安全地 Pickle 传给子进程。
    只有在访问数据 (__getitem__) 时，才会打开文件。
    """
    def __init__(self, filename, dtype, shape, mode='r'):
        self.filename = filename
        self.dtype = dtype
        self.shape = shape
        self.mode = mode
        self.memmap_obj = None # 初始为空，甚至不打开

    def _load(self):
        # 如果尚未加载，则加载
        if self.memmap_obj is None:
            try:
                self.memmap_obj = np.memmap(
                    self.filename, 
                    dtype=self.dtype, 
                    mode=self.mode, 
                    shape=self.shape
                )
            except Exception as e:
                # 容错：如果读取失败，尝试重新打开
                print(f"LazyMemmap reload error: {e}, retrying...")
                self.memmap_obj = np.memmap(
                    self.filename, 
                    dtype=self.dtype, 
                    mode='r', # 强制只读重试
                    shape=self.shape
                )
        return self.memmap_obj

    def __getitem__(self, idx):
        data = self._load()
        return data[idx]

    def __len__(self):
        return self.shape[0]
        
    # [关键] 告诉 pickle 只需要序列化路径和形状，不要序列化 memmap_obj (句柄)
    def __getstate__(self):
        return {
            'filename': self.filename,
            'dtype': self.dtype,
            'shape': self.shape,
            'mode': self.mode,
            'memmap_obj': None # 传输时丢弃句柄
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.memmap_obj = None # 接收后重置为未加载

# === 新增函数：加载R导出数据 ===
def _pick_best_sidecar_file(base_dir, npy_path, candidates, preferred_suffix):
    """
    在同目录候选 sidecar 文件中，按“与 npy 名称相似度”选择最优文件。
    """
    if not candidates:
        return None

    npy_name = os.path.basename(npy_path)
    npy_stem = os.path.splitext(npy_name)[0].lower()

    # 去掉常见后缀，提升匹配稳定性
    stem_core = npy_stem
    for tail in ["_matrix", "-matrix", ".matrix"]:
        if stem_core.endswith(tail):
            stem_core = stem_core[:-len(tail)]
            break

    ranked = []
    for cand in candidates:
        cand_name = os.path.basename(cand)
        cand_lower = cand_name.lower()
        score = difflib.SequenceMatcher(None, stem_core, cand_lower).ratio()
        # 如果包含核心名，给小幅加权
        if stem_core and stem_core in cand_lower:
            score += 0.15
        # 优先匹配规范后缀
        if cand_lower.endswith(preferred_suffix.lower()):
            score += 0.05
        ranked.append((score, cand))

    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked[0][1]


def _resolve_sidecar_files(npy_path):
    """
    为给定 npy 解析配套 sidecar：metadata csv 与 mz txt。
    优先精确同名，失败时在同目录按相似名自动搜索。
    """
    base_dir = os.path.dirname(npy_path)

    # 1) 优先精确同名规则
    if npy_path.endswith("_matrix.npy"):
        csv_path = npy_path.replace("_matrix.npy", "_metadata.csv")
        mz_txt_path = npy_path.replace("_matrix.npy", "_mz.txt")
    else:
        csv_path = npy_path.replace(".npy", "_metadata.csv")
        mz_txt_path = npy_path.replace(".npy", "_mz.txt")

    # 2) metadata 回退：同目录相似名检索
    if not os.path.exists(csv_path):
        csv_candidates = [
            os.path.join(base_dir, f)
            for f in os.listdir(base_dir)
            if f.lower().endswith("_metadata.csv")
        ] if os.path.isdir(base_dir) else []
        best_csv = _pick_best_sidecar_file(
            base_dir=base_dir,
            npy_path=npy_path,
            candidates=csv_candidates,
            preferred_suffix="_metadata.csv"
        )
        if best_csv is not None:
            print(f"ℹ️ metadata 自动匹配: {os.path.basename(best_csv)}")
            csv_path = best_csv

    # 3) mz 回退：同目录相似名检索（可选）
    if not os.path.exists(mz_txt_path):
        txt_candidates = [
            os.path.join(base_dir, f)
            for f in os.listdir(base_dir)
            if f.lower().endswith("_mz.txt")
        ] if os.path.isdir(base_dir) else []
        best_txt = _pick_best_sidecar_file(
            base_dir=base_dir,
            npy_path=npy_path,
            candidates=txt_candidates,
            preferred_suffix="_mz.txt"
        )
        if best_txt is not None:
            print(f"ℹ️ mz 自动匹配: {os.path.basename(best_txt)}")
            mz_txt_path = best_txt

    return csv_path, mz_txt_path


def load_r_processed_data(original_path, target_mzs=None, mz_tolerance=None):
    """
    加载由 export_to_py.R 导出的 .npy 和 .csv 数据。
    逻辑：根据原始 imzML 路径，推导 processed_results/data 下的对应文件。
    如果提供了 target_mzs，则执行特征对齐。
    """
    npy_path = None
    csv_path = None

    # 1. 路径解析逻辑
    # 情况A: 直接传入了 .npy 文件
    if original_path.endswith('.npy') and os.path.exists(original_path):
        npy_path = original_path
        csv_path, mz_txt_path = _resolve_sidecar_files(npy_path)
    
    # 情况B: 传入的是 .imzML 或其他，需要推导
    else:
        try:
            dir_name = os.path.dirname(original_path)
            base_name = os.path.basename(original_path)
            if base_name.lower().endswith('.imzml'):
                name_no_ext = base_name[:-6]
            else:
                name_no_ext = os.path.splitext(base_name)[0]
            
            # 搜索可能的路径
            candidates = [
                # 兼容 downsampling 脚本的输出目录结构
                os.path.join(dir_name, "processed_results", "data", f"{name_no_ext}_matrix.npy"),
                os.path.join(dir_name, f"{name_no_ext}_matrix.npy")
            ]
            
            for p in candidates:
                if os.path.exists(p):
                    npy_path = p
                    break
            
            if npy_path:
                csv_path, mz_txt_path = _resolve_sidecar_files(npy_path)
            else:
                return None, 0, 0
        except Exception:
            return None, 0, 0

    # 2. 检查文件存在性
    if not npy_path or not os.path.exists(npy_path):
        return None, 0, 0
    if not os.path.exists(csv_path):
        print(f"⚠️  未找到配套元数据 csv: {csv_path}")
        return None, 0, 0

    # 3. 加载与对齐逻辑
    try:
        spectra = np.load(npy_path)
        meta = pd.read_csv(csv_path)
        
        if len(meta) != spectra.shape[0]:
            print(f"❌ 数据行数不匹配: .npy({spectra.shape[0]}) vs .csv({len(meta)})")
            return None, 0, 0
            
        xs = meta['x'].values
        ys = meta['y'].values
        min_x, min_y = np.min(xs), np.min(ys)
        pixel_x = (xs - min_x).astype(int)
        pixel_y = (ys - min_y).astype(int)
        h = np.max(pixel_y) + 1
        w = np.max(pixel_x) + 1
        c = spectra.shape[1]
        
        # 重建原始 3D Cube (H, W, C)
        # 注意：这里可能会占用较大内存，如果 C=35442
        cube = np.zeros((h, w, c), dtype=np.float32)
        cube[pixel_y, pixel_x, :] = spectra.astype(np.float32)

        # 释放原始spectra内存
        del spectra, meta, xs, ys
        # gc.collect() # 频繁GC影响性能，交给系统

        # === 关键新增：如果提供了全局参考Target，则进行对齐 ===
        if target_mzs is not None:
            # [新增] 打印一次对齐方法与参数
            global _ALIGN_LOGGED
            if not _ALIGN_LOGGED:
                tol = ALIGN_MZ_TOLERANCE if mz_tolerance is None else float(mz_tolerance)
                print(f"[MZ Align] 方法: searchsorted最近邻, tolerance={tol}")
                _ALIGN_LOGGED = True
            # 寻找该文件对应的 mz 列表
            if 'mz_txt_path' not in locals() or mz_txt_path is None:
                _, mz_txt_path = _resolve_sidecar_files(npy_path)
            
            if os.path.exists(mz_txt_path):
                try:
                    local_mzs = np.loadtxt(mz_txt_path)
                    # 确保是数组
                    local_mzs = np.atleast_1d(local_mzs)
                    
                    if local_mzs.size != c:
                        print(f"⚠️  {os.path.basename(npy_path)}: MZ列表数({local_mzs.size})!=数据列数({c})，跳过对齐")
                        # [关键] 如果维度对不上，不要返回错误维度的cube，直接失败
                        return None, 0, 0
                    else:
                        # --- 执行对齐 ---
                        new_c = len(target_mzs)
                        new_cube = np.zeros((h, w, new_c), dtype=np.float32)
                        
                        # 查找最近邻
                        idxs = np.searchsorted(target_mzs, local_mzs)
                        idxs = np.clip(idxs, 0, new_c - 1)
                        
                        # 计算误差
                        matched_targets = target_mzs[idxs]
                        diff = np.abs(matched_targets - local_mzs)
                        valid_mask = diff <= (ALIGN_MZ_TOLERANCE if mz_tolerance is None else mz_tolerance)
                        
                        # 填充
                        for i in range(len(local_mzs)):
                            if valid_mask[i]:
                                target_idx = idxs[i]
                                # Copy data
                                new_cube[:, :, target_idx] = cube[:, :, i]
                        
                        # [关键] 显式释放大cube内存，因为new_cube是深拷贝
                        # 如果不做这一步，内存可能会瞬间翻倍导致崩溃
                        del cube 
                        
                        return new_cube, h, w
                except Exception as e:
                    print(f"⚠️  对齐计算出错: {e}")
                    return None, 0, 0
            else:
                # [关键修复] 如果missing mz list，必须返回None，否则返回huge cube导致OOM
                print(f"⚠️  缺失MZ列表文件，无法对齐: {os.path.basename(mz_txt_path)}")
                return None, 0, 0
        
        return cube, h, w

    except Exception as e:
        print(f"❌ 加载R数据失败 {npy_path}: {e}")
        return None, 0, 0

def compute_global_log_range(cube, mask_thr=None, high_clip=99.5, expand_ratio=0.03, eps=1e-8):
    """
    备选的 compute_global_log_range 实现（用于预计算 log 范围）。
    参数:
        cube: numpy array，形状 (H, W, C) 或 (H, W) 或 (H, W, channels)
        mask_thr: 将低于该阈值视为背景/措码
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
        if mask_thr is None:
            mask_thr = float(MSI_ZERO_MASK_THRESHOLD)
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

def _norm_path_key(p: str) -> str:
    """把路径规范化为稳定 key，避免相对/绝对/分隔符差异导致 dict miss"""
    try:
        return os.path.normcase(os.path.abspath(os.path.normpath(p)))
    except Exception:
        return str(p)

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
                 enable_augmentation=ENABLE_AUGMENTATION):
        
        self.global_scale_factor = global_scale_factor

        # ✅ 先保存方法名，再决定 reference 的预处理方式
        self.downsample_method = downsample_method  # 存储下采样方法
        print(f"使用下采样方法: {downsample_method}")

        ref = np.asarray(reference_mzs, dtype=np.float32)
        ref = ref[np.isfinite(ref)]
        ref.sort()

        # ✅ PSF/规则网格：不要 DBSCAN 合并（避免链式合并导致通道语义崩坏）
        if str(self.downsample_method).lower() == 'psf':
            self.global_reference_mzs = np.unique(ref)
        else:
            self.global_reference_mzs = prepare_reference_mzs(ref, mz_tolerance=0.05)

        self.file_pairs = file_pairs
        # self.global_reference_mzs = reference_mzs  # 改为全局参考m/z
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
        self.lr_memmap_meta = None
        self.hr_memmap_meta = None
        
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

        # ✅ 新增：让 channel_sqrt 的 sat_mean 低频打印真的能工作
        self._debug_sat_counter = 0
        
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
        
        # === 核心修复：持久化 Memmap 文件 ===
        # 检查是否使用了 LazyMemmapArray (即 data stored in temp folder)
        # 如果是，必须将它们移动到与 save_path 同级的持久化目录中
        # 这样 pickle 指向的文件才不会在进程结束后被删除
        import shutil
        
        # 基于 save_path 创建一个专属的数据文件夹
        # 例如: preprocessed.pkl -> preprocessed_data_bins/
        base_dir = os.path.dirname(save_path)
        base_name = os.path.splitext(os.path.basename(save_path))[0]
        persistent_dir = os.path.join(base_dir, f"{base_name}_bins")
        
        def persist_memmap(data_obj, name):
            if isinstance(data_obj, LazyMemmapArray):
                # 原始临时文件路径
                src_path = data_obj.filename
                
                # 确保持久化目录存在
                if not os.path.exists(persistent_dir):
                    os.makedirs(persistent_dir, exist_ok=True)
                
                # 新的目标路径
                dst_filename = f"{name}.dat"
                dst_path = os.path.join(persistent_dir, dst_filename)

                # 如果已经在持久化目录中，跳过
                if os.path.abspath(src_path) == os.path.abspath(dst_path):
                     return data_obj
                
                print(f"[Persist] 将临时 Memmap {name} 移动到持久化目录: {dst_path}")
                
                # 复制文件
                if os.path.exists(src_path):
                    shutil.copy2(src_path, dst_path)
                    print(f"✓ 复制完成: {src_path} -> {dst_path}")
                else:
                    # 如果源文件不存在，检查目标文件是否已经存在 (可能是重入)
                    if os.path.exists(dst_path):
                        print(f"⚠️ [Persist] 源文件丢失但目标文件存在，直接使用目标文件: {dst_path}")
                    else:
                        print(f"⚠️ [Persist] 源文件丢失且无法恢复: {src_path}")
                        # 这种情况下无法挽救，只能让它崩或者是返回原对象听天由命
                        return data_obj

                # 更新对象的 filename 指向新路径
                # 我们创建一个新的 LazyMemmapArray 对象以避免修改原始对象导致副作用
                new_obj = LazyMemmapArray(dst_path, data_obj.dtype, data_obj.shape, data_obj.mode)
                return new_obj
            return data_obj

        # 持久化 LR 和 HR
        # 注意：这里我们更新 self 属性，以便后续流程（如果有）也使用持久化文件
        self.lr_patches = persist_memmap(self.lr_patches, "lr_patches")
        self.hr_patches = persist_memmap(self.hr_patches, "hr_patches")
        # =================================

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
                'use_whole_image': self.use_whole_image, # 新增：保存整图模式状态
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

        print(f"正在加载预处理数据: {load_path}")
        print("提示: 加载的是未归一化的原始patch数据")
        try:
            with open(load_path, 'rb') as f:
                loaded_data = pickle.load(f)
            
            # 验证配置匹配
            if validate_config:
                current_config = {
                    'norm_strategy': self.norm_strategy,
                    'use_whole_image': self.use_whole_image, # 新增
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
                # 定义需要检查的键
                keys_to_check = ['downsample_factor', 'reference_mzs_hash']
                
                # 仅在非整图模式下检查 patch_size
                # 如果当前是整图模式，patch_size 参数仅作为占位符，不影响数据结构，因此忽略差异
                if not self.use_whole_image:
                    keys_to_check.extend(['patch_size_lr', 'patch_size_hr'])
                else:
                    # 如果是整图模式，检查加载的数据是否也是整图模式生成的
                    # 注意：旧版数据可能没有 use_whole_image 键，默认为 False (或者根据 patch 数量/形状推断，这里简单处理)
                    loaded_use_whole = loaded_config.get('use_whole_image', False)
                    if not loaded_use_whole:
                         # 如果当前是整图模式，但加载的数据不是，这确实是个问题
                         mismatch.append(f"模式不匹配: 当前=整图模式, 加载数据=Patch模式")

                for key in keys_to_check:
                    if key in loaded_config and loaded_config[key] != current_config[key]:
                        mismatch.append(f"{key}: 当前={current_config[key]}, 文件中={loaded_config[key]}")
                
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
            
            # === 修复：LazyMemmapArray 路径迁移鲁棒性 ===
            # 如果加载的是 LazyMemmapArray，检查其路径是否存在
            # 如果不存在，尝试在 pickle 文件同级目录下的 _bins 文件夹中查找
            def fix_memmap_path(obj, pkl_path):
                if isinstance(obj, LazyMemmapArray):
                    if not os.path.exists(obj.filename):
                        # 尝试构建相对路径: pkl_dir/pkl_name_bins/filename_basename
                        pkl_dir = os.path.dirname(pkl_path)
                        pkl_name = os.path.splitext(os.path.basename(pkl_path))[0]
                        candidate_dir = os.path.join(pkl_dir, f"{pkl_name}_bins")
                        candidate_path = os.path.join(candidate_dir, os.path.basename(obj.filename))
                        
                        if os.path.exists(candidate_path):
                            print(f"⚠️ [PathFix] 原始路径丢失 ({obj.filename})，已修正为: {candidate_path}")
                            obj.filename = candidate_path
                        else:
                            print(f"❌ [PathFix] 无法定位 Memmap 文件: {candidate_path} (原始: {obj.filename})")
                return obj

            self.lr_patches = fix_memmap_path(self.lr_patches, load_path)
            self.hr_patches = fix_memmap_path(self.hr_patches, load_path)
            # ==========================================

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
            try:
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
                        # [Fix] LazyMemmapArray 不支持原地修改
                        if not isinstance(self.hr_patches, list) and not isinstance(self.hr_patches, np.ndarray):
                            print("警告: 预加载数据为 LazyMemmapArray 且尺寸需调整(未对齐)，不支持原地修改。放弃加载，重新生成。")
                            return False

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

            except (FileNotFoundError, OSError) as e:
                print(f"\n[!] 预加载数据引用的临时文件已丢失: {e}")
                print("    这通常是因为之前的运行使用了临时存储，但文件已被系统清理。")
                print("    正在切换为重新生成数据集...")
                return False
            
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
            
            # [修改] 强制重新计算全局范围，确保代码中的统计逻辑变更（如 np.max）能立即生效
            # 即使加载了旧的 pkl 文件，也会使用新的逻辑重新统计，保证日志准确
            print("正在刷新数据集全局统计信息 (确保使用真实最大值)...")
            # 清除旧属性以防万一，触发 _compute_dataset_global_ranges 的重算逻辑
            if hasattr(self, 'global_max_intensity'): del self.global_max_intensity
            if hasattr(self, 'global_log_params'): del self.global_log_params
            
            self._compute_dataset_global_ranges()
            
            patch_count = len(self.lr_patches)
            print(f"成功加载数据! 总共 {patch_count} 对patches（原始未归一化数据）")
            print(f"当前归一化策略: {self.norm_strategy}")
            
            # === [核心优化] 转换格式以加速多进程加载 ===
            self._convert_to_numpy_if_possible()
            # ========================================

            # [新增] 打印运行时 Patch 切分信息，回答用户疑虑
            if self.use_whole_image:
                print(f"⚠️  整图训练模式: 硬盘数据为整张/大块图像 (例如 58x46)")
                print(f"    运行时切片 (Runtime Cropping): Enabled")
                print(f"    LR Patch: {self.patch_size_lr}x{self.patch_size_lr} | HR Patch: {self.patch_size_hr}x{self.patch_size_hr}")
            else:
                print(f"    Patch 模式: 数据已预先切分为小块")

            print(f"训练集: {len(self.train_indices)} 样本, 验证集: {len(self.val_indices)} 样本, 测试集: {len(self.test_indices)} 样本")
            
            return True
        
        except Exception as e:
            print(f"加载数据时出错: {e}")
            import traceback
            traceback.print_exc()
            return False    

    # MODIFIED: Splits into train, validation, and test based on PATCHES (Random Shuffle) to ensure consistent distribution
    def _split_data(self):
        """
        【修改】放弃按文件划分，改为全局 Patch 随机打散划分。
        原因：解决 Train/Val/Test Loss 分布不一致问题，确保验证集能代表训练难度。
        """
        # 注意：如果已经转换为 numpy array，len() 依然有效
        if len(self.lr_patches) == 0:
            print("Warning: No patches loaded, cannot split data.")
            return

        num_patches = len(self.lr_patches)
        print(f"\n=== 数据集划分 (全局 Patch 随机打散) ===")
        print(f"总 Patch 数: {num_patches}")
        print("注意：已禁用文件级互斥划分，以解决 Loss 分布不一致问题。")

        # 生成所有索引并打乱
        indices = np.arange(num_patches)
        np.random.seed(self.random_seed)
        np.random.shuffle(indices)

        # 计算划分点
        train_end = int(num_patches * self.train_ratio)
        val_end = train_end + int(num_patches * self.val_ratio)

        self.train_indices = indices[:train_end].tolist()
        self.val_indices = indices[train_end:val_end].tolist()
        self.test_indices = indices[val_end:].tolist()

        # 创建集合用于快速查找
        self.train_indices_set = set(self.train_indices)

        print(f"Patch 分配 -> 训练: {len(self.train_indices)}, 验证: {len(self.val_indices)}, 测试: {len(self.test_indices)}")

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
        """加载数据并提取patches（增加内存优化：流式写入）"""
        # [Fix] 强制重置
        self.lr_patches = []
        self.hr_patches = []
        self.patch_source_info = []

        print("Loading data and extracting patches...")
        total_patches_added = 0
        skipped_hr = 0
        skipped_lr = 0
        
        # [新增] 记录第一个加载文件的通道数，用于强制一致性
        self._expected_channels = None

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

        if USE_R_PROCESSED_DATA:
            print("🔵 模式启用: 使用 R/Cardinal 预处理的 .npy 数据代替原始 imzML 读取")

        # === [内存优化] 准备流式写入 ===
        # 仅在非整图模式下启用（因为整图模式数据量相对可控，且shape不规则难以统一Memmap）
        streaming_mode = not self.use_whole_image
        f_hr_bin = None
        f_lr_bin = None
        temp_dir = None
        
        if streaming_mode:
            self._memmap_creator_pid = os.getpid()
            temp_dir = os.path.join(tempfile.gettempdir(), f"msi_memmap_stream_{self.random_seed}_{self._memmap_creator_pid}")
            os.makedirs(temp_dir, exist_ok=True)
            hr_bin_path = os.path.join(temp_dir, "hr_patches.dat")
            lr_bin_path = os.path.join(temp_dir, "lr_patches.dat")
            
            # 使用 'ab' 模式追加，但在循环开始前我们先清空（或者确保是新目录）
            # 由于 temp_dir 带 pid 和 random_seed，基本是唯一的
            f_hr_bin = open(hr_bin_path, 'wb')
            f_lr_bin = open(lr_bin_path, 'wb')
            print(f"🔥 [性能优化] 启用流式写入模式，Patches 将直接写入临时磁盘: {temp_dir}")
            print("   这可能需要几分钟，但能彻底避免内存溢出。请耐心等待...")

            # === 注册清理 ===
            def cleanup_stream_dir(dir_path):
                if os.path.exists(dir_path):
                    try:
                        import time
                        time.sleep(0.5) 
                        shutil.rmtree(dir_path)
                    except Exception: pass
            atexit.register(cleanup_stream_dir, temp_dir)
        # ================================

        # [Fix] Loop restored to 8-space indentation
        for hr_path, lr_path in tqdm(self.file_pairs, desc="Loading Files"):
            # === 修改：支持 R 数据加载 并传入全局参考M/Z ===
            if USE_R_PROCESSED_DATA:
                # 传入 self.global_reference_mzs 以启用自动对齐
                hr_cube, hr_h, hr_w = load_r_processed_data(hr_path, target_mzs=self.global_reference_mzs, mz_tolerance=ALIGN_MZ_TOLERANCE)
                lr_cube, lr_h, lr_w = load_r_processed_data(lr_path, target_mzs=self.global_reference_mzs, mz_tolerance=ALIGN_MZ_TOLERANCE)
            else:
                hr_cube, hr_h, hr_w = load_imzml_to_cube(hr_path, self.global_reference_mzs)
                lr_cube, lr_h, lr_w = load_imzml_to_cube(lr_path, self.global_reference_mzs)
            
            # (Checks below at 12-space indentation will now be correctly inside this loop)

            
            if hr_cube is None or lr_cube is None:
                continue
            
            # === [重要修复] R 数据特征对齐检查 ===
            # 现在经过 load_r_processed_data 的对齐，所有 Cube 的通道数应该都等于 len(global_reference_mzs)
            # 这里的检查变成了一个双重确认
            current_c = hr_cube.shape[2]
            if self._expected_channels is None:
                self._expected_channels = current_c
                print(f"🔒 锁定全数据集特征通道数: {self._expected_channels}")
            elif current_c != self._expected_channels:
                print(f"⚠️  通道数仍然不匹配! {os.path.basename(hr_path)}")
                print(f"    预期: {self._expected_channels}, 实际: {current_c}")
                print(f"    这通常意味着该文件的 _mz.txt 缺失或无法读取，导致无法对齐到全局参考。跳过。")
                continue
            # =============================================
            
            # === 新增：数据清洗 ===
            # 检测并裁剪异常值
            # [Fix] 优化: 避免对巨大数组做全量 boolean mask 导致 OOM (Unable to allocate Memory)
            # 原代码: hr_non_zero = hr_cube[hr_cube > 0] -> 产生数亿元素的 True/False 数组
            try:
                # 阈值调低，更早触发采样保护
                if hr_cube.size > 2e7: 
                    # 采样 20w 个点来估算分位数
                    sample_size = 200000
                    
                    # 使用 ravel() 获取视图而不是 flatten() 获取副本，节省内存
                    hr_view = hr_cube.ravel()
                    
                    if hr_view.size > sample_size:
                        # [Fix] Windows下默认int为int32，当size > 21亿时会报错，必须强制指定 int64
                        indices = np.random.randint(0, hr_view.size, sample_size, dtype=np.int64)
                        sampled = hr_view[indices]
                    else:
                        sampled = hr_view
                    
                    valid_sampled = sampled[sampled > 0]
                    if valid_sampled.size > 0:
                         hr_99p = np.percentile(valid_sampled, 99.9)
                         # 仅当检测到极端异常值(>1e6)时才执行修正
                         if hr_99p > 1e6:
                             # 原地修改，避免复制
                             np.clip(hr_cube, 0, hr_99p, out=hr_cube)
                else:
                    # 原始逻辑，适用于小数据
                    hr_non_zero = hr_cube[hr_cube > 0]
                    if len(hr_non_zero) > 0:
                        hr_99p = np.percentile(hr_non_zero, 99.9)
                        if hr_99p > 1e6:
                            np.clip(hr_cube, 0, hr_99p, out=hr_cube)
                
                # LR 同理
                if lr_cube.size > 2e7:
                    sample_size = 200000
                    lr_view = lr_cube.ravel()
                    if lr_view.size > sample_size:
                        # [Fix] Windows下默认int为int32，当size > 21亿时会报错，必须强制指定 int64
                        idx = np.random.randint(0, lr_view.size, sample_size, dtype=np.int64)
                        sam = lr_view[idx]
                    else:
                        sam = lr_view
                    val_sam = sam[sam > 0]
                    if val_sam.size > 0:
                        lr_99p = np.percentile(val_sam, 99.9)
                        if lr_99p > 1e6:
                            np.clip(lr_cube, 0, lr_99p, out=lr_cube)
                else:
                    lr_non_zero = lr_cube[lr_cube > 0]
                    if len(lr_non_zero) > 0:
                        lr_99p = np.percentile(lr_non_zero, 99.9)
                        if lr_99p > 1e6:
                            np.clip(lr_cube, 0, lr_99p, out=lr_cube)

            except MemoryError:
                print(f"⚠️  内存不足，跳过文件 {os.path.basename(hr_path)} 的异常值检测")
                gc.collect()
            except Exception as e:
                print(f"⚠️  异常值检测出错: {e}")
            # =======================

            # 计算图像级归一化参数（使用鲁棒百分位）
            # 【修改】当 norm_strategy=global_scale 且启用 file-wise 时，用 FILEWISE_GLOBAL_SCALE_HIGH_CLIP 做文件max
            clip_for_file_max = GLOBAL_LINEAR_HIGH_CLIP
            if self.norm_strategy == 'global_scale' and ENABLE_FILEWISE_GLOBAL_SCALE:
                clip_for_file_max = float(FILEWISE_GLOBAL_SCALE_HIGH_CLIP)

            if hr_path not in self.image_norm_params:
                valid_hr = hr_cube[hr_cube > MSI_ZERO_MASK_THRESHOLD]
                if valid_hr.size > 0:
                    hr_min = float(valid_hr.min())
                    hr_max = float(np.percentile(valid_hr, clip_for_file_max)) if valid_hr.size >= 50 else float(valid_hr.max())
                    if hr_max <= hr_min: hr_max = hr_min + 1.0
                    self.image_norm_params[hr_path] = (hr_min, hr_max)
                    # 同时保存规范化 key，避免后续 __getitem__ 查不到
                    self.image_norm_params[_norm_path_key(hr_path)] = (hr_min, hr_max)
                else:
                    self.image_norm_params[hr_path] = (0.0, 1.0)
                    self.image_norm_params[_norm_path_key(hr_path)] = (0.0, 1.0)

            if lr_path not in self.image_norm_params:
                valid_lr = lr_cube[lr_cube > MSI_ZERO_MASK_THRESHOLD]
                if valid_lr.size > 0:
                    lr_min = float(valid_lr.min())
                    lr_max = float(np.percentile(valid_lr, clip_for_file_max)) if valid_lr.size >= 50 else float(valid_lr.max())
                    if lr_max <= lr_min: lr_max = lr_min + 1.0
                    self.image_norm_params[lr_path] = (lr_min, lr_max)
                    self.image_norm_params[_norm_path_key(lr_path)] = (lr_min, lr_max)
                else:
                    self.image_norm_params[lr_path] = (0.0, 1.0)
                    self.image_norm_params[_norm_path_key(lr_path)] = (0.0, 1.0)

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
                    
                    # === [新增] HR-LR 均值一致性检查 ===
                    if PATCH_MAX_MEAN_DIFF_RATIO is not None and PATCH_MAX_MEAN_DIFF_RATIO < 10.0:
                        mean_lr = float(np.mean(lr_channel)) # 滑动窗口循环中是 lr_patch
                        mean_hr = float(np.mean(hr_channel)) # 滑动窗口循环中是 hr_patch
                        
                        # 避免分母为0
                        eps = 1e-9
                        
                        # 核心修改：使用 max(mean_lr, mean_hr) 作为分母
                        # 这样无论 HR 大 还是 LR 大，判定标准都是基于最强的那个信号，更公平
                        denom = max(mean_lr, mean_hr) + eps
                        
                        diff_ratio = abs(mean_hr - mean_lr) / denom
                        
                        if diff_ratio > PATCH_MAX_MEAN_DIFF_RATIO:
                            # 视作被过滤掉
                            skipped_lr += 1
                            file_skipped_lr += 1
                            continue
                    # =================================

                    # 将整个通道作为一个样本添加到数据集
                    self.hr_patches.append(hr_channel)
                    self.lr_patches.append(lr_channel)
                    # 记录源信息（整图模式下坐标为(0,0)）
                    self.patch_source_info.append((hr_path, lr_path, channel_idx, (0, 0), (0, 0)))
                    
                    total_patches_added += 1
                    file_valid_patches += 1
                
                # print(f"文件: {os.path.basename(hr_path)} / {os.path.basename(lr_path)} 提取有效通道数（整图模式）: {file_valid_patches} (跳过HR: {file_skipped_hr}, 跳过LR: {file_skipped_lr})")
            else:
                # ========== 滑动窗口模式 ==========
                
                # [新增] 自动Padding策略：解决小图小于PatchSize无法训练的问题
                pad_h_needed = max(0, self.patch_size_lr - lr_cube.shape[0])
                pad_w_needed = max(0, self.patch_size_lr - lr_cube.shape[1])
                
                # [修改] 优化内存：不再对整个大 Cube (3D) 进行 Padding，改在循环内对单通道 (2D) 进行
                needs_padding = (pad_h_needed > 0 or pad_w_needed > 0)
                lr_pad_width = ((0, pad_h_needed), (0, pad_w_needed))
                
                if needs_padding:
                    # mode='reflect' -> mode='constant', constant_values=0
                    pad_mode = 'constant'
                    
                    # 仅计算参数，不立即执行大内存操作
                    hr_pad_h = pad_h_needed * self.downsample_factor
                    hr_pad_w = pad_w_needed * self.downsample_factor
                    hr_pad_width = ((0, hr_pad_h), (0, hr_pad_w))

                # 对每个m/z通道，使用滑动窗口提取patch
                for channel_idx in range(hr_cube.shape[2]):
                    lr_channel = lr_cube[:, :, channel_idx]
                    hr_channel = hr_cube[:, :, channel_idx]
                    
                    # [新增] 在这里逐通道 Padding，内存占用极低
                    if needs_padding:
                        lr_channel = np.pad(lr_channel, lr_pad_width, mode=pad_mode, constant_values=0)
                        hr_channel = np.pad(hr_channel, hr_pad_width, mode=pad_mode, constant_values=0)
                    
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
                            
                            # === [新增] HR-LR 均值一致性检查 ===
                            if PATCH_MAX_MEAN_DIFF_RATIO is not None and PATCH_MAX_MEAN_DIFF_RATIO < 10.0:
                                mean_lr = float(np.mean(lr_channel)) 
                                mean_hr = float(np.mean(hr_channel))
                                eps = 1e-9
                                denom = max(mean_lr, mean_hr) + eps
                                diff_ratio = abs(mean_hr - mean_lr) / denom
                                if diff_ratio > PATCH_MAX_MEAN_DIFF_RATIO:
                                    skipped_lr += 1; file_skipped_lr += 1
                                    continue
                            # =================================
                            
                            # 添加有效patch对到数据集
                            if streaming_mode and f_hr_bin and f_lr_bin:
                                # [流式写入]
                                f_hr_bin.write(hr_patch.astype(np.float32).tobytes())
                                f_lr_bin.write(lr_patch.astype(np.float32).tobytes())
                            else:
                                # [普通模式] - 整图
                                self.hr_patches.append(hr_patch)
                                self.lr_patches.append(lr_patch)

                            # 记录patch源信息（包含坐标信息）
                            self.patch_source_info.append((hr_path, lr_path, channel_idx, (hr_y, hr_x), (y, x)))
                            
                            total_patches_added += 1
                            file_valid_patches += 1
                
                        # print(f"文件... (跳过HR: {file_skipped_hr}, 跳过LR: {file_skipped_lr})")

        # === 循环结束后的处理 ===
        if streaming_mode and f_hr_bin and f_lr_bin:
            f_hr_bin.close()
            f_lr_bin.close()
            
            if total_patches_added > 0:
                print(f"✅ [流式写入完成] 将二进制文件包装为 LazyMemmapArray (总数: {total_patches_added})")
                
                hr_shape = (total_patches_added, self.patch_size_hr, self.patch_size_hr)
                lr_shape = (total_patches_added, self.patch_size_lr, self.patch_size_lr)
                
                # 包装
                self.hr_patches = LazyMemmapArray(hr_bin_path, np.float32, hr_shape)
                self.lr_patches = LazyMemmapArray(lr_bin_path, np.float32, lr_shape)
                
                # [Fix] 禁用原本的 _convert_to_numpy_if_possible，因为已经处理完了
                self.use_whole_image = True # 欺骗该函数直接返回 (HACK)
            else:
                self.hr_patches = []
                self.lr_patches = []
        
        # 恢复 use_whole_image 状态 (如果需要)
        
        if streaming_mode and total_patches_added > 0:
             # Hack: 防止 _convert_to_numpy_if_possible 再次执行
             # 我们通过一个 flag 来控制
             self._skip_convert = True
        else:
             self._skip_convert = False

        # (Except block removed)

        mode_str = "通道图像" if self.use_whole_image else "patches"
        print(f"总共加载了 {total_patches_added} 对 LR/HR {mode_str} 用于训练/验证/测试。")
        
        # === [核心优化] 转换格式以加速多进程加载 ===
        if not getattr(self, '_skip_convert', False):
             self._convert_to_numpy_if_possible()
        # ========================================

        # === 新增：详细解释样本数与Patch Size的关系，消除疑惑 ===
        if self.use_whole_image:
            print("-" * 60)
            print(f"【解释】当前处于 '整图+随机切片' 模式 (USE_WHOLE_IMAGE_MODE=True)：")
            print(f"  1. 数据集大小 ({total_patches_added}) = 有效的 m/z 通道图像总数。")
            print(f"  2. Patch切分 ({self.patch_size_lr}x{self.patch_size_lr}) 发生在 训练运行时(Runtime) 的每一步。")
            print(f"  3. 因此，改变 Patch Size 不会改变数据集显示的样本总数，但会改变每次喂给模型的视野大小。")
            print(f"  4. 每一轮(Epoch)训练时，模型都会从这 {total_patches_added} 张图中随机切不同的位置，实现全图覆盖。")
            print("-" * 60)
        else:
            print(f"【解释】当前处于 '滑动窗口' 模式：数据集已预先切分为固定小块。")
        # ========================================================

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

        mz_val = None
        try:
            if channel_idx < len(self.global_reference_mzs):
                mz_val = float(self.global_reference_mzs[channel_idx])
        except Exception:
            mz_val = None

        im1 = ax1.imshow(lr_patch, cmap='viridis', vmin=min_intensity, vmax=max_intensity, aspect='auto')
        ax1.set_title(f"LR Patch\n{lr_file}\nmz={mz_val if mz_val is not None else 'NA'}\nmean={lr_mean:.2f}, std={lr_std:.2f}")
        ax1.set_xlabel(f"Channel: {channel_idx}")

        im2 = ax2.imshow(hr_patch, cmap='viridis', vmin=min_intensity, vmax=max_intensity, aspect='auto')
        ax2.set_title(f"HR Patch\n{hr_file}\nmz={mz_val if mz_val is not None else 'NA'}\nmean={hr_mean:.2f}, std={hr_std:.2f}")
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

    def _convert_to_numpy_if_possible(self):
        """
        性能优化：将 list/ndarray 转换为 LazyMemmapArray。
        完全解决 Windows 下 num_workers > 0 导致的 Pickle/OOM 问题。
        """
        if self.use_whole_image:
            return 
        
        # 记录 PID
        self._memmap_creator_pid = os.getpid()
        self.memmap_dir = os.path.join(tempfile.gettempdir(), f"msi_memmap_{self.random_seed}_{self._memmap_creator_pid}")
        os.makedirs(self.memmap_dir, exist_ok=True)

        # === 新增：注册程序退出时的自动清理函数 ===
        def cleanup_memmap_dir(dir_path):
            # 添加保护逻辑：如果文件已经被持久化保存，则不应该被强制清理（甚至这个目录可能已经被持久化逻辑清空了）
            # 我们通过检查 RESULTS_FOLDER 来做双重保险，但最核心的是，
            # 一旦 dataset 被 save_processed_data 持久化，我们就应该解除这个清理钩子。
            # 但 atexit 很难解除。
            # 这里的策略是：只有当这些文件还在 temp 目录时才清理。
            # 如果它们被 save_processed_data 移动走了，dir_path 可能已经空了或不存在了，shutil.rmtree 会处理。
            
            # 【核心修改】只清理依然在 Temp 路径下的文件
            # 这样避免误删（虽然 save_processed_data 是 copy 不是 move，所以源文件被删也没事）
            if os.path.exists(dir_path):
                try:
                    # 稍微等待一下确保句柄释放
                    import time
                    time.sleep(0.5) 
                    # 再次确认这是临时目录，防止误删用户数据
                    if tempfile.gettempdir() in os.path.abspath(dir_path):
                        shutil.rmtree(dir_path, ignore_errors=True)
                        print(f"✓ [Cleanup] 已清理临时 Memmap 目录: {dir_path}")
                except Exception as e:
                    print(f"⚠️ [Cleanup] 清理临时目录失败 (可能文件仍被占用): {e}")

        # 注册清理函数，确保脚本结束(无论正常还是报错)都执行
        atexit.register(cleanup_memmap_dir, self.memmap_dir)
        # ========================================

        def create_lazy_memmap(data_obj, name):
            # 处理空数据
            if hasattr(data_obj, '__len__') and len(data_obj) == 0:
                return data_obj, None

            # 情况1：已经是目标对象 (LazyMemmapArray)，直接提取元数据返回
            if isinstance(data_obj, LazyMemmapArray):
                 meta = (data_obj.filename, data_obj.dtype, data_obj.shape)
                 return data_obj, meta

            # 情况2：已经是 np.memmap (打开的文件句柄)，包装为 Lazy 对象以便 Pickle
            if isinstance(data_obj, np.memmap):
                if data_obj.mode == 'w+': data_obj.flush()
                filename = data_obj.filename
                dtype = data_obj.dtype
                shape = data_obj.shape
                # 包装
                lazy_obj = LazyMemmapArray(filename, dtype, shape, mode='r')
                meta = (filename, dtype, shape)
                return lazy_obj, meta

            # 情况3：需要转换的普通数据 (List 或 普通 ndarray)
            # 核心修复：增加对 np.ndarray 的支持
            is_valid_type = isinstance(data_obj, list) or (isinstance(data_obj, np.ndarray) and not isinstance(data_obj, np.memmap))
            
            if not is_valid_type:
                # 其他乱七八糟的类型，不做处理
                return data_obj, None

            # 开始转换
            try:
                # 获取属性
                if isinstance(data_obj, list):
                    first_elem = data_obj[0]
                    total_len = len(data_obj)
                else: 
                    # ndarray
                    first_elem = data_obj[0]
                    total_len = data_obj.shape[0]

                if isinstance(first_elem, torch.Tensor):
                    first_elem = first_elem.numpy()
                elif not isinstance(first_elem, np.ndarray):
                    first_elem = np.array(first_elem)
                
                target_dtype = np.float32 
                target_shape = (total_len,) + first_elem.shape
                filename = os.path.join(self.memmap_dir, f"{name}.dat")
                
                print(f"[Memmap] 正在将 {name} ({total_len} 样本) 写入临时文件: {filename} ...")

                # 创建 memmap
                mm_write = np.memmap(filename, dtype=target_dtype, mode='w+', shape=target_shape)
                
                # 写入数据
                if isinstance(data_obj, np.ndarray):
                    # 如果已经是 ndarray，直接赋值最快
                    mm_write[:] = data_obj.astype(target_dtype)
                else:
                    # 如果是 List，分批写入以省内存
                    batch_size = 10000 
                    for i in range(0, total_len, batch_size):
                        end = min(i + batch_size, total_len)
                        batch = data_obj[i:end]
                        if isinstance(batch[0], torch.Tensor):
                            batch = [b.numpy() for b in batch]
                        mm_write[i:end] = np.array(batch, dtype=target_dtype)
                
                mm_write.flush()
                # 显式删除引用以关闭文件句柄，避免 [Errno 22]
                del mm_write
                
                print(f"[Memmap] {name} 写入完成。")
                lazy = LazyMemmapArray(filename, target_dtype, target_shape, mode='r')
                meta = (filename, target_dtype, target_shape)
                return lazy, meta
                
            except Exception as e:
                print(f"⚠️ 无法创建内存映射 {name}: {e}。回退到原始数据。")
                import traceback
                traceback.print_exc()
                return data_obj, None

        try:
            # 转换 LR
            self.lr_patches, self.lr_memmap_meta = create_lazy_memmap(self.lr_patches, "lr_patches")
            
            # 转换 HR
            self.hr_patches, self.hr_memmap_meta = create_lazy_memmap(self.hr_patches, "hr_patches")
                
            print(f"✓ 已启用 Lazy Memmap 模式，数据已就绪。")
            if self.lr_memmap_meta:
                print(f"  LR memmap 路径: {self.lr_memmap_meta[0]}")

        except Exception as e:
            msg = str(e)
            print(f"⚠️ [性能优化] 转换失败: {msg}")

    # 新增析构函数以清理临时文件 (可选，但在 Jupyter 或长时间运行中很有用)
    def __del__(self):
        pass

    def _compute_dataset_global_ranges(self):
        """从已加载的原始未归一化 patches 计算数据集级线性与 log 范围，并写入 JSON"""
        # 修改早退条件：仅当已经有 global_max_intensity 和 global_log_params 时跳过
        if hasattr(self, 'global_max_intensity') and hasattr(self, 'global_log_params'):
            return
            
        print("正在计算数据集全局统计信息...")
        
        eps = 1e-8
        thr = MSI_ZERO_MASK_THRESHOLD
        
        # === [核心优化] 采样统计，避免 OOM ===
        # 没有必要用 60万个 patch (30GB+) 来算 percentile，采样 2万个足以拟合分布
        total_patches = len(self.lr_patches)
        SAMPLE_MAX = 20000 
        
        if total_patches > SAMPLE_MAX:
            print(f"  [Stats] 数据集过大 ({total_patches})，随机采样 {SAMPLE_MAX} 个样本用于快速统计...")
            rng = np.random.RandomState(self.random_seed)
            indices = rng.choice(total_patches, SAMPLE_MAX, replace=False)
            
            # 辅助函数：支持 list 或 numpy 的索引
            def get_subset(data, idxs):
                if isinstance(data, np.ndarray):
                    return data[idxs]
                else:
                    return [data[i] for i in idxs]
                    
            sample_lr = get_subset(self.lr_patches, indices)
            sample_hr = get_subset(self.hr_patches, indices)
        else:
            sample_lr = self.lr_patches
            sample_hr = self.hr_patches
            
        lr_vals = []
        hr_vals = []
        
        # 收集像素 (进一步优化：如果 Patch 很大，内部也做降采样)
        for a in sample_lr:
            # 展平
            v = a.ravel() if isinstance(a, np.ndarray) else np.array(a).ravel()
            # 如果像素过多，进一步稀疏采样 (每隔3个取1个)
            if v.size > 2000: v = v[::3]
            
            v = v[v > thr]
            if v.size:
                lr_vals.append(v.astype(np.float32))
                
        for a in sample_hr:
            v = a.ravel() if isinstance(a, np.ndarray) else np.array(a).ravel()
            if v.size > 2000: v = v[::3]
            
            v = v[v > thr]
            if v.size:
                hr_vals.append(v.astype(np.float32))
                
        if not lr_vals and not hr_vals:
            print("全局范围回退: 无有效像素")
            self.global_min = 0.0
            self.global_max = 1.0
            self.global_log_params = dict(min_log=0.0, max_log=1.0, eps=eps)
            return

        # Concatenate 此时处理的数据量大大减小，不会爆内存
        all_lin = np.concatenate(lr_vals + hr_vals) if hr_vals else np.concatenate(lr_vals)

        # === 【修改】全局线性范围：用鲁棒 percentile 取上界，避免 outlier 污染 ===
        if all_lin.size < 50:
            gmin = float(all_lin.min())
            gmax = float(all_lin.max())
        else:
            gmin = float(np.percentile(all_lin, 1))
            gmax = float(np.percentile(all_lin, GLOBAL_LINEAR_HIGH_CLIP))
        # ===============================================================

        if gmax <= gmin:
            gmax = gmin + 1.0

        span = gmax - gmin
        gmin -= span * LOG_EXPAND_RATIO
        gmax += span * LOG_EXPAND_RATIO

        if gmin < 0.0:
            gmin = 0.0
            if gmax <= gmin:
                gmax = gmin + 1.0

        self.global_min_intensity = gmin
        self.global_max_intensity = gmax
        self.global_min = gmin
        self.global_max = gmax

        # === 【修改】log 范围也用 percentile，而不是 np.max（避免 log 上界爆炸） ===
        all_log = np.log(all_lin + 1.0 + eps)
        min_log = float(np.min(all_log))
        max_log = float(np.percentile(all_log, LOG_HIGH_CLIP)) if all_log.size >= 50 else float(np.max(all_log))
        # ===============================================================

        if max_log <= min_log:
            max_log = min_log + 1.0

        span_log = max_log - min_log
        min_log -= span_log * LOG_EXPAND_RATIO
        max_log += span_log * LOG_EXPAND_RATIO

        if min_log < 0.0:
            min_log = 0.0
            if max_log <= min_log:
                max_log = min_log + 1.0

        self.global_log_params = dict(min_log=min_log, max_log=max_log, eps=eps)

        # === 新增：sqrt_unified 参数（推理端需要可复现） ===
        global_sqrt_max = float(np.sqrt(self.global_max_intensity))
        # ==============================================

        print(f"[数据集全局线性范围] min={gmin:.3f} max={gmax:.3f}")
        print(f"[数据集全局log范围] min_log={min_log:.3f} max_log={max_log:.3f}")
        out_json = os.path.join(os.getcwd(), "global_norm_params.json")
        try:
            with open(out_json, 'w') as f:
                json.dump({
                    'linear': {
                        'min': self.global_min_intensity,
                        'max': self.global_max_intensity,
                        'high_clip': GLOBAL_LINEAR_HIGH_CLIP
                    },
                    'log': self.global_log_params,
                    'sqrt_unified': {
                        'global_sqrt_max': global_sqrt_max
                    }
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
            # [修改] 扩大随机对比度/缩放范围 (0.5 ~ 1.5)
            alpha = random.uniform(0.5, 1.5)
            lr = lr * alpha
            hr = hr * alpha # 保持LR/HR比例一致

            # [新增] 高斯噪声注入 (仅LR，模拟仪器噪声，增强抗过拟合能力)
            # 仅对非零像素添加噪声，保持稀疏性结构
            if lr.max() > 0:
                noise_level = 0.04 * lr.max() # [修改] 2% -> 4% 增强噪声
                mask = lr > 0
                noise = np.random.normal(0, noise_level, lr.shape)
                lr[mask] = lr[mask] + noise[mask]
                lr[mask] = np.clip(lr[mask], 0, None) # 保持非负
        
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

        # === 1. 数据增强 ===
        # 仅对训练集数据应用增强，且根据配置决定
        if self.enable_augmentation and (idx in self.train_indices_set):
            lr_patch, hr_patch = self._augment_pair(lr_patch, hr_patch)

        # === 2. 统一构造为 [C,H,W] 的张量 ===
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
            
        # === [修改] 随机 Patch 切片逻辑 (用于 Whole Image 模式下的训练) ===
        # 根据专家建议：无论原图大小，都随机切取固定大小 (如32x32) 的 Patch 进行训练
        if self.use_whole_image:
            # [修改] 使用新的 32 Patch Size
            patch_size_lr = self.patch_size_lr # config设置为32
            
            h, w = lr_tensor.shape[-2], lr_tensor.shape[-1]

            # 此时大多数图 (58x46) 都比 Patch (32) 大，不需要大量 Padding
            # 只做必要的安全 Padding
            pad_h_need = max(0, patch_size_lr - h)
            pad_w_need = max(0, patch_size_lr - w)
            
            # 训练集轻微扰动
            extra_pad = 4 if (idx in self.train_indices_set) else 0
            pad_h = pad_h_need + extra_pad
            pad_w = pad_w_need + extra_pad

            # Padding 逻辑
            if pad_h > 0 or pad_w > 0:
                if h > pad_h and w > pad_w:
                    pad_mode = 'reflect'
                else:
                    pad_mode = 'replicate'
                
                lr_tensor = F.pad(lr_tensor.unsqueeze(0), (0, pad_w, 0, pad_h), mode=pad_mode).squeeze(0)
                
                hr_pad_w = pad_w * self.downsample_factor
                hr_pad_h = pad_h * self.downsample_factor
                
                # HR 对应 padding 模式检查
                hr_h, hr_w = hr_tensor.shape[-2:]
                hr_pad_mode = 'reflect' if (hr_h > hr_pad_h and hr_w > hr_pad_w) else 'replicate'

                hr_tensor = F.pad(hr_tensor.unsqueeze(0), (0, hr_pad_w, 0, hr_pad_h), mode=hr_pad_mode).squeeze(0)

            # 更新 Padding 后的宽高
            h_new, w_new = lr_tensor.shape[-2], lr_tensor.shape[-1]
            
            # 随机切片坐标
            # 确保有空间可切
            if h_new >= patch_size_lr and w_new >= patch_size_lr:
                # 训练集随机，验证测试集优先中心但兼容随机(简化逻辑)
                if idx in self.train_indices_set:
                    y = random.randint(0, h_new - patch_size_lr)
                    x = random.randint(0, w_new - patch_size_lr)
                else:
                    # 验证集取中间 (相对稳定)
                    y = (h_new - patch_size_lr) // 2
                    x = (w_new - patch_size_lr) // 2
                
                lr_tensor = lr_tensor[..., y:y+patch_size_lr, x:x+patch_size_lr]
                
                # HR 坐标对应
                y_hr = y * self.downsample_factor
                x_hr = x * self.downsample_factor
                patch_size_hr = patch_size_lr * self.downsample_factor
                hr_tensor = hr_tensor[..., y_hr:y_hr+patch_size_hr, x_hr:x_hr+patch_size_hr]

        # === 3. 几何处理 (Padding & Cropping) - 旧逻辑仅作防御 ===
        # padding 后计算目标 HR 尺寸
        lr_tensor = self._pad_patch(lr_tensor, self.lr_pad_multiple)
        lr_h, lr_w = lr_tensor.shape[-2:]
        target_hr_h = lr_h * self.downsample_factor
        target_hr_w = lr_w * self.downsample_factor

        # 对 HR 进行 pad 或中心裁剪保证与目标对应
        h_hr, w_hr = hr_tensor.shape[-2:]
        # 先裁剪过大的
        if h_hr > target_hr_h or w_hr > target_hr_w:
            crop_top = max(0, (h_hr - target_hr_h) // 2)
            crop_left = max(0, (w_hr - target_hr_w) // 2)
            hr_tensor = hr_tensor[..., crop_top:crop_top + target_hr_h, crop_left:crop_left + target_hr_w]
            h_hr, w_hr = hr_tensor.shape[-2:]
        # 再pad不足的
        pad_h_hr = target_hr_h - h_hr
        pad_w_hr = target_hr_w - w_hr
        if pad_h_hr > 0 or pad_w_hr > 0:
            hr_tensor = F.pad(hr_tensor, (0, pad_w_hr, 0, pad_h_hr))

        # === 4. 掩码生成 (基于几何处理后的张量) ===
        # 背景掩码（仅用于把背景映射到 -1，不影响通道数）
        lr_mask = (lr_tensor > MSI_ZERO_MASK_THRESHOLD)
        hr_mask = (hr_tensor > MSI_ZERO_MASK_THRESHOLD)

        # === 5. 归一化策略 (统一分支) ===
        meta = {}

        # 策略 A: Log Unified Diffusion Norm (数据集级/文件级 Log)
        if self.norm_strategy == 'log_unified_diffusion_norm':
            # 获取该patch对应的LR文件路径
            lr_path = None
            if idx < len(self.patch_source_info):
                lr_path = self.patch_source_info[idx][1]

            # 优先使用 file_log_params
            if lr_path and hasattr(self, 'file_log_params') and lr_path in self.file_log_params:
                min_log, max_log, eps = self.file_log_params[lr_path]
                min_log, max_log, eps = float(min_log), float(max_log), float(eps)
            elif hasattr(self, 'global_log_params') and self.global_log_params:
                min_log = float(self.global_log_params.get('min_log', 0.0))
                max_log = float(self.global_log_params.get('max_log', 1.0))
                eps = float(self.global_log_params.get('eps', 1e-8))

                # === 【关键新增】log 上限安全截断，防止异常值污染 ===
                if LOG_HIGH_CLIP is not None and LOG_HIGH_CLIP > 0:
                    # 用当前 patch 的 LR + HR 做一个轻量 percentile 估计（兜底）
                    with torch.no_grad():
                        # 仅使用有效像素
                        lr_valid = lr_tensor[lr_mask]
                        hr_valid = hr_tensor[hr_mask]
                        
                        if lr_valid.numel() > 0 or hr_valid.numel() > 0:
                            both = torch.cat([lr_valid.flatten(), hr_valid.flatten()], dim=0)
                            if both.numel() > 0:
                                # 限制采样量，避免过慢
                                if both.numel() > 200_000:
                                    idxs = torch.randperm(both.numel())[:200_000]
                                    both = both[idxs]
                                
                                safe_max = torch.quantile(both, LOG_HIGH_CLIP / 100.0).item()
                                safe_log_max = float(np.log(safe_max + 1.0 + eps))

                                if safe_log_max < max_log:
                                    max_log = safe_log_max
            else:
                # 回退：基于当前LR计算
                try:
                    arr = lr_tensor.cpu().numpy()
                    from .dataset import compute_global_log_range as _compute_log
                    min_log, max_log, eps = _compute_log(arr, mask_thr=MSI_ZERO_MASK_THRESHOLD, high_clip=LOG_HIGH_CLIP, expand_ratio=LOG_EXPAND_RATIO)
                except Exception:
                    min_log, max_log, eps = 0.0, 1.0, 1e-8

            def _norm_log_with_mask(tensor_in, mask_in):
                out = torch.ones_like(tensor_in) * (-1.0)
                m = mask_in.bool()
                if m.any():
                    valid = torch.clamp(tensor_in[m], min=0.0)
                    logs = torch.log(valid + 1.0 + eps)
                    # === 新增：绝对保险丝 ===
                    logs = torch.clamp(logs, min=min_log, max=max_log)
                    # ======================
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

        # 策略 B: Sqrt Unified Diffusion Norm (数据集级 Sqrt)
        elif self.norm_strategy == 'sqrt_unified_diffusion_norm':
            g_max = self.global_max_intensity if hasattr(self, 'global_max_intensity') else 1.0
            global_sqrt_max = float(np.sqrt(g_max))

            def norm_sqrt_with_mask(tensor_in, mask_in):
                out = torch.ones_like(tensor_in) * (-1.0)
                m = mask_in.bool()
                if m.any():
                    valid = tensor_in[m]
                    sqrts = torch.sqrt(valid)
                    norm01 = sqrts / (global_sqrt_max + 1e-8)
                    norm01 = torch.clamp(norm01, 0.0, 1.0)
                    out[m] = norm01 * 2.0 - 1.0
                return out

            lr_tensor = norm_sqrt_with_mask(lr_tensor, lr_mask)
            hr_tensor = norm_sqrt_with_mask(hr_tensor, hr_mask)
            meta = {
                'norm_type': 'sqrt_unified_diffusion_norm',
                'global_sqrt_max': global_sqrt_max
            }

        # 策略 C: Log Image Norm (文件级 Log)
        elif self.norm_strategy == 'log_image_norm':
            lr_max = 1.0; hr_max = 1.0
            if idx < len(self.patch_source_info):
                src_meta = self.patch_source_info[idx]
                if src_meta[1] in self.image_norm_params: _, lr_max = self.image_norm_params[src_meta[1]]
                if src_meta[0] in self.image_norm_params: _, hr_max = self.image_norm_params[src_meta[0]]
            
            def norm_log_file(tensor_in, mask_in, max_val):
                out = torch.ones_like(tensor_in) * (-1.0)
                m = mask_in.bool()
                if m.any():
                    valid = tensor_in[m]
                    eps = 1e-8
                    logs = torch.log(valid + 1.0 + eps)
                    local_log_max = np.log(max_val + 1.0 + eps)
                    norm01 = logs / (local_log_max + 1e-8)
                    norm01 = torch.clamp(norm01, 0.0, 1.0)
                    out[m] = norm01 * 2.0 - 1.0
                return out

            lr_tensor = norm_log_file(lr_tensor, lr_mask, lr_max)
            hr_tensor = norm_log_file(hr_tensor, hr_mask, hr_max)
            meta = {'norm_type': 'log_image_norm', 'lr_max': lr_max, 'hr_max': hr_max}

        # 策略 D: Sqrt Image Norm (文件级 Sqrt)
        elif self.norm_strategy == 'sqrt_image_norm':
            lr_max = 1.0; hr_max = 1.0
            if idx < len(self.patch_source_info):
                src_meta = self.patch_source_info[idx]
                if src_meta[1] in self.image_norm_params: _, lr_max = self.image_norm_params[src_meta[1]]
                if src_meta[0] in self.image_norm_params: _, hr_max = self.image_norm_params[src_meta[0]]

            # 【修改】使用共享最大值 (Shared Max)
            # 这样 LR 和 HR 使用相同的分母进行归一化，保留了它们之间的相对强度比例
            # 模型将学习到 LR_norm < HR_norm，从而学会放大强度
            shared_max = max(lr_max, hr_max)

            def norm_sqrt_file(tensor_in, mask_in, max_val):
                out = torch.ones_like(tensor_in) * (-1.0)
                m = mask_in.bool()
                if m.any():
                    valid = tensor_in[m]
                    sqrts = torch.sqrt(valid)
                    local_sqrt_max = np.sqrt(max_val)
                    norm01 = sqrts / (local_sqrt_max + 1e-8)
                    norm01 = torch.clamp(norm01, 0.0, 1.0)
                    out[m] = norm01 * 2.0 - 1.0
                return out

            # 使用 shared_max 对两者进行归一化
            lr_tensor = norm_sqrt_file(lr_tensor, lr_mask, shared_max)
            hr_tensor = norm_sqrt_file(hr_tensor, hr_mask, shared_max)
            meta = {'norm_type': 'sqrt_image_norm', 'lr_max': shared_max, 'hr_max': shared_max}

        # 策略 E: Unified Diffusion Norm (数据集级线性)
        elif self.norm_strategy == 'unified_diffusion_norm':
            if not hasattr(self, 'global_max_intensity') or self.global_max_intensity is None:
                raise ValueError("unified_diffusion_norm 需要在 dataset 上设置 'global_max_intensity'")
            gmax = self.global_max_intensity

            def norm_linear_with_mask(tensor_in, mask_in):
                out = torch.ones_like(tensor_in) * (-1.0)
                m = mask_in.bool()
                if m.any():
                    valid = tensor_in[m]
                    norm01 = torch.clamp(valid / (gmax + 1e-8), 0.0, 1.0)
                    out[m] = norm01 * 2.0 - 1.0
                return out

            lr_tensor = norm_linear_with_mask(lr_tensor, lr_mask)
            hr_tensor = norm_linear_with_mask(hr_tensor, hr_mask)
            meta = {'min_val': 0.0, 'max_val': gmax, 'unified_norm': True}

        # 策略 F: Patch Z-Score
        elif self.norm_strategy == 'patch_zscore':
            padded = F.pad(lr_tensor, (0, (-(-lr_tensor.shape[-1]//16)*16) - lr_tensor.shape[-1], 0, (-(-lr_tensor.shape[-2]//16)*16) - lr_tensor.shape[-2]), mode='reflect')
            mean = padded.mean(dim=(-1, -2), keepdim=True)
            std  = padded.std(dim=(-1, -2), correction=0, keepdim=True).clamp_min(1e-8)
            lr_tensor = (lr_tensor - mean) / std
            hr_tensor = (hr_tensor - mean) / std

        # 策略 G: Patch MinMax
        elif self.norm_strategy == 'patch_minmax':
            padded = F.pad(lr_tensor, (0, (-(-lr_tensor.shape[-1]//16)*16) - lr_tensor.shape[-1], 0, (-(-lr_tensor.shape[-2]//16)*16) - lr_tensor.shape[-2]), mode='reflect')
            mn = padded.amin(dim=(-1, -2), keepdim=True)
            mx = padded.amax(dim=(-1, -2), keepdim=True)
            diff = (mx - mn).clamp_min(1e-8)
            lr_tensor = (lr_tensor - mn) / diff
            hr_tensor = (hr_tensor - mn) / diff

        # 策略 H: Image Level Norm (线性)
        elif self.norm_strategy == 'image':
            if idx < len(self.patch_source_info):
                src_meta = self.patch_source_info[idx]
                if src_meta[0] in self.image_norm_params:
                    hr_min, hr_max = self.image_norm_params[src_meta[0]]
                    hr_tensor = (hr_tensor - hr_min) / (hr_max - hr_min + 1e-8) if hr_max > hr_min else torch.zeros_like(hr_tensor)
                if src_meta[1] in self.image_norm_params:
                    lr_min, lr_max = self.image_norm_params[src_meta[1]]
                    lr_tensor = (lr_tensor - lr_min) / (lr_max - lr_min + 1e-8) if lr_max > lr_min else torch.zeros_like(lr_tensor)
            else:
                # Fallback
                mn_l, mx_l = lr_tensor.min(), lr_tensor.max()
                lr_tensor = (lr_tensor - mn_l) / (mx_l - mn_l + 1e-8) if mx_l > mn_l else torch.zeros_like(lr_tensor)
                mn_h, mx_h = hr_tensor.min(), hr_tensor.max()
                hr_tensor = (hr_tensor - mn_h) / (mx_h - mn_h + 1e-8) if mx_h > mn_h else torch.zeros_like(hr_tensor)

        # 策略 I: Absolute (保留绝对强度)
        elif self.norm_strategy == 'absolute':
            # 处理 NaN/Inf
            for t in [lr_tensor, hr_tensor]:
                if torch.isnan(t).any() or torch.isinf(t).any():
                    finite_mask = ~torch.isinf(t)
                    posinf_val = float(t[finite_mask].max()) if finite_mask.any() else 0.0
                    t.copy_(torch.nan_to_num(t, nan=0.0, posinf=posinf_val, neginf=0.0))
            
            if self.global_scale_factor is not None:
                lr_tensor = lr_tensor * self.global_scale_factor
                hr_tensor = hr_tensor * self.global_scale_factor

        # 策略 I2: Global Scale (文件级自适应 - 全局sqrt映射但分母由文件决定)
        elif self.norm_strategy == 'global_scale':
            eps = 1e-8
            scale = None

            if ENABLE_FILEWISE_GLOBAL_SCALE and (idx < len(self.patch_source_info)):
                hr_path, lr_path = self.patch_source_info[idx][0], self.patch_source_info[idx][1]
                hr_key = _norm_path_key(hr_path)
                lr_key = _norm_path_key(lr_path)

                lr_max = None
                hr_max = None
                if isinstance(self.image_norm_params, dict):
                    # 先试原始 key，再试规范化 key
                    if lr_path in self.image_norm_params:
                        _, lr_max = self.image_norm_params[lr_path]
                    elif lr_key in self.image_norm_params:
                        _, lr_max = self.image_norm_params[lr_key]

                    if hr_path in self.image_norm_params:
                        _, hr_max = self.image_norm_params[hr_path]
                    elif hr_key in self.image_norm_params:
                        _, hr_max = self.image_norm_params[hr_key]

                    try: lr_max = float(lr_max) if lr_max is not None else None
                    except Exception: lr_max = None
                    try: hr_max = float(hr_max) if hr_max is not None else None
                    except Exception: hr_max = None

                if FILEWISE_GLOBAL_SCALE_USE_SHARED_LR_HR:
                    candidates = [v for v in (lr_max, hr_max) if v is not None and np.isfinite(v) and v > 0]
                    file_max = max(candidates) if candidates else None
                else:
                    file_max = lr_max if (lr_max is not None and np.isfinite(lr_max) and lr_max > 0) else None

                # fallback：只有在“真的查不到文件级max”时才用 patch quantile
                if file_max is None:
                    if not getattr(self, '_filewise_scale_fallback_warned', False):
                        print("[Warn][global_scale][filewise] 未命中 image_norm_params 的文件级max，已回退到 patch quantile。"
                              " 请检查是否存在路径不一致(相对/绝对/盘符/分隔符)导致 key miss。")
                        self._filewise_scale_fallback_warned = True
                    with torch.no_grad():
                        lr_valid = lr_tensor[lr_mask]
                        if lr_valid.numel() > 0:
                            q = float(FILEWISE_GLOBAL_SCALE_HIGH_CLIP) / 100.0
                            q = min(0.999, max(0.5, q))
                            file_max = float(torch.quantile(lr_valid.flatten(), q).item())
                        else:
                            file_max = 1.0

                scale = float(np.sqrt(max(file_max, 0.0)))

            if (scale is None) or (not np.isfinite(scale)) or (scale <= 0):
                # 优先使用配置的全局因子，如果为None则回退到当前Patch的动态最大值
                fallback = self.global_scale_factor if self.global_scale_factor is not None else GLOBAL_SCALE_FACTOR
                if fallback is not None:
                    scale = float(fallback)
                else:
                    # 最后的兜底：使用当前Patch对的最大值（避免Crash，同时保证输入在合理范围）
                    # 这符合 "Pair-wise" 的动态归一化思想，确保数据被撑开
                    current_max = max(float(lr_tensor.max()), float(hr_tensor.max()))
                    scale = float(np.sqrt(current_max)) if current_max > 0 else 1.0

            scale = max(float(FILEWISE_GLOBAL_SCALE_MIN), float(scale))

            def _norm_global_sqrt(tensor_in, mask_in):
                out = torch.ones_like(tensor_in) * (-1.0)
                m = mask_in.bool()
                if m.any():
                    valid = torch.sqrt(torch.clamp(tensor_in[m], min=0.0))
                    v01 = torch.clamp(valid / (scale + eps), 0.0, 1.0)
                    out[m] = v01 * 2.0 - 1.0
                return out

            lr_tensor = _norm_global_sqrt(lr_tensor, lr_mask)
            hr_tensor = _norm_global_sqrt(hr_tensor, hr_mask)
            meta = {'norm_type': 'global_scale', 'global_scale_factor': scale, 'filewise': bool(ENABLE_FILEWISE_GLOBAL_SCALE)}

        # 策略 J: Joint Scale (联合缩放)
        elif self.norm_strategy == 'joint_scale':
            joint_min = min(torch.min(lr_tensor).item(), torch.min(hr_tensor).item())
            joint_max = max(torch.max(lr_tensor).item(), torch.max(hr_tensor).item())
            if joint_max > joint_min:
                lr_tensor = (lr_tensor - joint_min) / (joint_max - joint_min + 1e-8)
                hr_tensor = (hr_tensor - joint_min) / (joint_max - joint_min + 1e-8)
            else:
                lr_tensor.zero_(); hr_tensor.zero_()

        # 策略 K: Channel (通道级 - 实际回退到图像级)
        elif self.norm_strategy == 'channel':
            # 逻辑同 'image'
            if idx < len(self.patch_source_info):
                src_meta = self.patch_source_info[idx]
                if src_meta[0] in self.image_norm_params:
                    hr_min, hr_max = self.image_norm_params[src_meta[0]]
                    hr_tensor = (hr_tensor - hr_min) / (hr_max - hr_min + 1e-8) if hr_max > hr_min else torch.zeros_like(hr_tensor)
                if src_meta[1] in self.image_norm_params:
                    lr_min, lr_max = self.image_norm_params[src_meta[1]]
                    lr_tensor = (lr_tensor - lr_min) / (lr_max - lr_min + 1e-8) if lr_max > lr_min else torch.zeros_like(lr_tensor)

        # 策略 L: Batch (仅处理异常值，归一化在 collate_fn)
        elif self.norm_strategy == 'batch':
            for t in [lr_tensor, hr_tensor]:
                if torch.isnan(t).any() or torch.isinf(t).any():
                    finite_mask = torch.isfinite(t)
                    posinf_val = float(t[finite_mask].max()) if finite_mask.any() else 0.0
                    t.copy_(torch.nan_to_num(t, nan=0.0, posinf=posinf_val, neginf=0.0))

        # 策略 M: Log + Absolute
        elif self.norm_strategy == 'log+absolute':
            epsilon = 1e-8
            lr_tensor = torch.log1p(lr_tensor + epsilon)
            hr_tensor = torch.log1p(hr_tensor + epsilon)
            # 处理 NaN/Inf
            for t in [lr_tensor, hr_tensor]:
                if torch.isnan(t).any() or torch.isinf(t).any():
                    finite_mask = torch.isfinite(t)
                    posinf_val = float(t[finite_mask].max()) if finite_mask.any() else 0.0
                    t.copy_(torch.nan_to_num(t, nan=0.0, posinf=posinf_val, neginf=0.0))
            if self.global_scale_factor is not None:
                lr_tensor *= self.global_scale_factor
                hr_tensor *= self.global_scale_factor

        # 策略 N: Log + Batch
        elif self.norm_strategy == 'log+batch':
            epsilon = 1e-8
            lr_tensor = torch.log1p(lr_tensor + epsilon)
            hr_tensor = torch.log1p(hr_tensor + epsilon)
            for t in [lr_tensor, hr_tensor]:
                if torch.isnan(t).any() or torch.isinf(t).any():
                    finite_mask = torch.isfinite(t)
                    posinf_val = float(t[finite_mask].max()) if finite_mask.any() else 0.0
                    t.copy_(torch.nan_to_num(t, nan=0.0, posinf=posinf_val, neginf=0.0))

        # 策略 O: Channel Sqrt (新增 - 推荐)
        elif self.norm_strategy == 'channel_sqrt':
            eps = 1e-8
            C = lr_tensor.shape[0]
            lr_out = torch.full_like(lr_tensor, -1.0)
            hr_out = torch.full_like(hr_tensor, -1.0)

            # ✅ 修复：不要从空 meta 取，直接使用配置
            clip_pct = float(CHANNEL_SQRT_HIGH_CLIP)
            noise_floor = float(DATASET_NOISE_FLOOR)

            channel_params = []
            
            for c in range(C):
                lr_c = lr_tensor[c]
                hr_c = hr_tensor[c]
                mask_lr = (lr_c > MSI_ZERO_MASK_THRESHOLD)
                
                # === LR 处理 ===
                if not mask_lr.any():
                    max_val_lr = 1.0
                else:
                    vals = lr_c[mask_lr]
                    # [关键] 使用 98.0 分位数
                    q = min(clip_pct, 99.99) / 100.0
                    local_max = float(torch.quantile(vals.flatten(), q).item()) if vals.numel() > 10 else float(vals.max().item())
                    # [关键] 引入底噪限制：max_val 至少是 100
                    max_val_lr = max(local_max, noise_floor)
                sqrt_max_shared = np.sqrt(max_val_lr)

                # === HR 使用与 LR 完全一致的分母（Run16稳态：训练/推理口径一致） ===
                mask_hr = (hr_c > MSI_ZERO_MASK_THRESHOLD)

                # 归一化计算
                lr_norm = (torch.sqrt(torch.clamp(lr_c, min=0)) / (sqrt_max_shared + eps)) * NORM_HEADROOM_SCALE
                hr_norm = (torch.sqrt(torch.clamp(hr_c, min=0)) / (sqrt_max_shared + eps)) * NORM_HEADROOM_SCALE

                lr_out[c][mask_lr] = torch.clamp(lr_norm[mask_lr] * 2.0 - 1.0, -1.0, 1.0)
                hr_out[c] = torch.clamp(hr_norm * 2.0 - 1.0, -1.0, 1.0) 

                channel_params.append(sqrt_max_shared / NORM_HEADROOM_SCALE)

            lr_tensor = lr_out
            hr_tensor = hr_out
            meta['norm_type'] = 'channel_sqrt'
            meta['channel_sqrt_max'] = channel_params
            meta['channel_sqrt_high_clip'] = float(CHANNEL_SQRT_HIGH_CLIP)

        # 补充元数据
        if idx < len(self.patch_source_info):
            meta['source_info'] = self.patch_source_info[idx]

        # --- [新增] 数据侧非有限值消毒（防止脏数据触发 NaN loss）---
        if SANITIZE_NONFINITE_IN_DATASET:
            lr_tensor = torch.nan_to_num(lr_tensor, nan=0.0, posinf=0.0, neginf=0.0)
            hr_tensor = torch.nan_to_num(hr_tensor, nan=0.0, posinf=0.0, neginf=0.0)
        # -----------------------------------------------------------

        # === Skip 模式专用：构造 Inpainting 输入 (Sparse LR + Mask) ===
        if self.downsample_method == 'skip':
            s = self.downsample_factor

            # 1. 确保 HR 和 LR 尺寸严格对齐 (同前)
            expected_hr_h = lr_tensor.shape[-2] * s
            expected_hr_w = lr_tensor.shape[-1] * s
            
            if hr_tensor.shape[-2] != expected_hr_h or hr_tensor.shape[-1] != expected_hr_w:
                hr_tensor = hr_tensor[..., :expected_hr_h, :expected_hr_w]
            
            # 2. 【核心修改】上采样 LR -> 改用 bicubic
            # 原来是 mode='nearest'，这会导致方块效应。
            # 改为 'bicubic' 会得到一张模糊但平滑的图，没有网格，非常适合 ResNet 学习复原。
            lr_upsampled = F.interpolate(
                lr_tensor.unsqueeze(0),
                size=(expected_hr_h, expected_hr_w),
                mode='bilinear',
                align_corners=False
            ).squeeze(0)

            # [新增] 插值可能产生轻微过冲；并且做非有限值消毒
            lr_upsampled = torch.nan_to_num(lr_upsampled, nan=-1.0, posinf=1.0, neginf=-1.0).clamp(-1.5, 1.5)

            # 3. 生成 Mask
            mask = torch.zeros_like(hr_tensor)
            mask[..., ::s, ::s] = 1.0

            # [修改] 移除 Mask 输入通道：只返回 1 通道 bicubic 图
            # model_input = torch.cat([lr_upsampled.to(torch.float32), mask.to(torch.float32)], dim=0)  # 旧: [2,H,W]
            model_input = lr_upsampled.to(torch.float32)  # 新: [1,H,W]

            meta = meta if isinstance(meta, dict) else {}
            meta['mask'] = mask

            return {
                'lr': model_input,        # [1, H, W]
                'hr': hr_tensor,          # [1, H, W]
                'lr_original': lr_tensor, # [1, h, w]
                'meta': meta
            }

        # ---------------------------------------------------------------------
        # 非 Skip 模式 (如 PSF)，保持原有返回逻辑
        # ---------------------------------------------------------------------
        
        # 补充元数据
        if idx < len(self.patch_source_info):
            meta['source_info'] = self.patch_source_info[idx]
            
        return {'lr': lr_tensor, 'hr': hr_tensor, 'meta': meta}

    def get_patch_with_meta(self, idx):
        item = self[idx]
        if isinstance(item, dict):
            return item.get('lr'), item.get('hr'), item.get('meta', {})
        # 兼容旧返回(tuple/list)
        lr_patch = item[0]
        hr_patch = item[1]
        meta = item[2] if len(item) > 2 else {}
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
        # ✅ 若已经是 np.ndarray，保持 ndarray（避免退回 list，减少碎片/更利于后续 DataLoader）
        if isinstance(self.lr_patches, np.ndarray):
            self.lr_patches = self.lr_patches[selected_indices]
        else:
            self.lr_patches = [self.lr_patches[i] for i in selected_indices]

        if isinstance(self.hr_patches, np.ndarray):
            self.hr_patches = self.hr_patches[selected_indices]
        else:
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