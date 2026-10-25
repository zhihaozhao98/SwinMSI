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
# pandas for reading CSV coordinates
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
    # file-level adaptive global_scale
    ENABLE_FILEWISE_GLOBAL_SCALE,
    FILEWISE_GLOBAL_SCALE_HIGH_CLIP,
    FILEWISE_GLOBAL_SCALE_MIN,
    FILEWISE_GLOBAL_SCALE_USE_SHARED_LR_HR,
    NORM_HEADROOM_SCALE,
    CHANNEL_SQRT_HIGH_CLIP,  # unified percentile for channel_sqrt
    DATASET_NOISE_FLOOR,
    SANITIZE_NONFINITE_IN_DATASET,
    USE_R_PROCESSED_DATA,
    RESULTS_FOLDER,  # used by the cleanup_memmap safety check
    SPLIT_LEVEL,
    HELD_OUT_TEST_FILES,
    EXCLUDE_TRAIN_KEYWORDS,
    NONINTERACTIVE_MODE,
)
from .patch_operations import patch_has_sufficient_data
import json
import shutil
import tempfile
import atexit

# alignment parameters (tunable)
ALIGN_MZ_TOLERANCE = 0.1
_ALIGN_LOGGED = False

class LazyMemmapArray:
    """
    A Windows multiprocessing-safe np.memmap wrapper.
    It stores only the path and metadata, holding no open file handle, so it can be safely pickled to child processes.
    The file is opened only when the data is accessed (__getitem__).
    """
    def __init__(self, filename, dtype, shape, mode='r'):
        self.filename = filename
        self.dtype = dtype
        self.shape = shape
        self.mode = mode
        self.memmap_obj = None  # start empty, do not even open

    def _load(self):
        # load if not loaded yet
        if self.memmap_obj is None:
            try:
                self.memmap_obj = np.memmap(
                    self.filename, 
                    dtype=self.dtype, 
                    mode=self.mode, 
                    shape=self.shape
                )
            except Exception as e:
                # fault tolerance: retry opening on read failure
                print(f"LazyMemmap reload error: {e}, retrying...")
                self.memmap_obj = np.memmap(
                    self.filename, 
                    dtype=self.dtype, 
                    mode='r',  # force read-only retry
                    shape=self.shape
                )
        return self.memmap_obj

    def __getitem__(self, idx):
        data = self._load()
        return data[idx]

    def __len__(self):
        return self.shape[0]
        
    # tell pickle to serialize only the path and shape, not memmap_obj (the handle)
    def __getstate__(self):
        return {
            'filename': self.filename,
            'dtype': self.dtype,
            'shape': self.shape,
            'mode': self.mode,
            'memmap_obj': None  # drop the handle during transfer
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.memmap_obj = None  # reset to unloaded after receiving

# load R-exported data
def _pick_best_sidecar_file(base_dir, npy_path, candidates, preferred_suffix):
    """
    Pick the best sidecar file in the same directory by name similarity to the npy.
    """
    if not candidates:
        return None

    npy_name = os.path.basename(npy_path)
    npy_stem = os.path.splitext(npy_name)[0].lower()

    # strip common suffixes to make matching more stable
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
        # small weight if it contains the core name
        if stem_core and stem_core in cand_lower:
            score += 0.15
        # prefer the canonical suffix
        if cand_lower.endswith(preferred_suffix.lower()):
            score += 0.05
        ranked.append((score, cand))

    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked[0][1]


def _resolve_sidecar_files(npy_path):
    """
    Resolve the sidecar files (metadata csv and mz txt) for a given npy.
    Prefer an exact name match, else auto-search the same directory by similar name.
    """
    base_dir = os.path.dirname(npy_path)

    # 1) prefer the exact-name rule
    if npy_path.endswith("_matrix.npy"):
        csv_path = npy_path.replace("_matrix.npy", "_metadata.csv")
        mz_txt_path = npy_path.replace("_matrix.npy", "_mz.txt")
    else:
        csv_path = npy_path.replace(".npy", "_metadata.csv")
        mz_txt_path = npy_path.replace(".npy", "_mz.txt")

    # 2) metadata fallback: similar-name search in the same directory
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
            print(f"metadata auto-matched: {os.path.basename(best_csv)}")
            csv_path = best_csv

    # 3) mz fallback: similar-name search in the same directory (optional)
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
            print(f"mz auto-matched: {os.path.basename(best_txt)}")
            mz_txt_path = best_txt

    return csv_path, mz_txt_path


def load_r_processed_data(original_path, target_mzs=None, mz_tolerance=None):
    """
    Load the .npy and .csv data exported by export_to_py.R.
    Logic: derive the corresponding files under processed_results/data from the original imzML path.
    If target_mzs is provided, perform feature alignment.
    """
    npy_path = None
    csv_path = None

    # 1. path resolution
    # case A: a .npy file was passed directly
    if original_path.endswith('.npy') and os.path.exists(original_path):
        npy_path = original_path
        csv_path, mz_txt_path = _resolve_sidecar_files(npy_path)
    
    # case B: an .imzML or other path was passed; derive it
    else:
        try:
            dir_name = os.path.dirname(original_path)
            base_name = os.path.basename(original_path)
            if base_name.lower().endswith('.imzml'):
                name_no_ext = base_name[:-6]
            else:
                name_no_ext = os.path.splitext(base_name)[0]
            
            # search candidate paths
            candidates = [
                # support the downsampling script's output directory layout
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

    # 2. check that the files exist
    if not npy_path or not os.path.exists(npy_path):
        return None, 0, 0
    if not os.path.exists(csv_path):
        print(f"metadata csv not found: {csv_path}")
        return None, 0, 0

    # 3. load and align
    try:
        spectra = np.load(npy_path)
        meta = pd.read_csv(csv_path)
        
        if len(meta) != spectra.shape[0]:
            print(f"row count mismatch: .npy({spectra.shape[0]}) vs .csv({len(meta)})")
            return None, 0, 0
            
        xs = meta['x'].values
        ys = meta['y'].values
        min_x, min_y = np.min(xs), np.min(ys)
        pixel_x = (xs - min_x).astype(int)
        pixel_y = (ys - min_y).astype(int)
        h = np.max(pixel_y) + 1
        w = np.max(pixel_x) + 1
        c = spectra.shape[1]
        
        # rebuild the original 3D cube (H, W, C)
        # note: this can use a lot of memory if C=35442
        cube = np.zeros((h, w, c), dtype=np.float32)
        cube[pixel_y, pixel_x, :] = spectra.astype(np.float32)

        # free the original spectra memory
        del spectra, meta, xs, ys
        # gc.collect()  # frequent GC hurts performance; leave it to the system

        # if a global reference target is provided, align to it
        if target_mzs is not None:
            # print the alignment method and parameters once
            global _ALIGN_LOGGED
            if not _ALIGN_LOGGED:
                tol = ALIGN_MZ_TOLERANCE if mz_tolerance is None else float(mz_tolerance)
                print(f"[MZ Align] method: nearest reference m/z (closest peak kept), tolerance={tol}")
                _ALIGN_LOGGED = True
            # find the mz list for this file
            if 'mz_txt_path' not in locals() or mz_txt_path is None:
                _, mz_txt_path = _resolve_sidecar_files(npy_path)
            
            if os.path.exists(mz_txt_path):
                try:
                    local_mzs = np.loadtxt(mz_txt_path)
                    # ensure it is an array
                    local_mzs = np.atleast_1d(local_mzs)
                    
                    if local_mzs.size != c:
                        print(f"{os.path.basename(npy_path)}: mz count ({local_mzs.size}) != data columns ({c}), skipping alignment")
                        # if dimensions mismatch, fail instead of returning a wrongly-shaped cube
                        return None, 0, 0
                    else:
                        # --- perform alignment ---
                        new_c = len(target_mzs)
                        new_cube = np.zeros((h, w, new_c), dtype=np.float32)
                        
                        # Nearest reference m/z for every local peak. searchsorted alone returns the
                        # insertion index, i.e. the first reference >= the peak; a peak that sits a
                        # rounding error above its own reference (e.g. a float32 copy of the same
                        # value) was then assigned to the next reference and dropped as out of
                        # tolerance, leaving the correct channel empty. Compare both neighbours.
                        tol = ALIGN_MZ_TOLERANCE if mz_tolerance is None else float(mz_tolerance)
                        ref = np.asarray(target_mzs, dtype=np.float64).ravel()
                        loc = np.asarray(local_mzs, dtype=np.float64).ravel()
                        order = np.argsort(ref, kind='stable')
                        ref_sorted = ref[order]
                        if ref_sorted.size == 1:
                            pos = np.zeros(loc.size, dtype=np.int64)
                        else:
                            j = np.clip(np.searchsorted(ref_sorted, loc), 1, ref_sorted.size - 1)
                            left, right = ref_sorted[j - 1], ref_sorted[j]
                            pos = np.where(np.abs(loc - left) <= np.abs(right - loc), j - 1, j)
                        diff = np.abs(ref_sorted[pos] - loc)
                        idxs = order[pos]                       # back to the caller's reference order

                        # several local peaks can fall on one reference; keep the closest one
                        best = {}
                        for i in np.nonzero(diff <= tol)[0]:
                            t = int(idxs[i])
                            if t not in best or diff[i] < diff[best[t]]:
                                best[t] = int(i)
                        for target_idx, i in best.items():
                            new_cube[:, :, target_idx] = cube[:, :, i]
                        
                        # explicitly free the large cube (new_cube is a deep copy)
                        # without this, memory could double instantly and crash
                        del cube 
                        
                        return new_cube, h, w
                except Exception as e:
                    print(f"alignment error: {e}")
                    return None, 0, 0
            else:
                # if the mz list is missing, return None, otherwise a huge cube causes OOM
                print(f"missing mz list file, cannot align: {os.path.basename(mz_txt_path)}")
                return None, 0, 0
        
        return cube, h, w

    except Exception as e:
        print(f"failed to load R data {npy_path}: {e}")
        return None, 0, 0

def compute_global_log_range(cube, mask_thr=None, high_clip=99.5, expand_ratio=0.03, eps=1e-8):
    """
    Alternative compute_global_log_range implementation (precomputes the log range).
    Args:
        cube: numpy array of shape (H, W, C) or (H, W) or (H, W, channels)
        mask_thr: values below this threshold are treated as background
        high_clip: percentile used for the upper bound (e.g. 99.5)
        expand_ratio: range expansion ratio (e.g. 0.03 expands by 3%)
        eps: log stabilization term
    Returns:
        (min_log, max_log, eps) tuple, all floats
    Behavior:
        - take all pixels above mask_thr, apply log(1 + x + eps), use min and the high_clip percentile as the range.
        - apply expand_ratio to widen the range and avoid boundary clipping.
        - if there are no valid pixels, return the safe default (0.0, 1.0, eps).
    """
    try:
        if mask_thr is None:
            mask_thr = float(MSI_ZERO_MASK_THRESHOLD)
        vals = cube.flatten() if cube is not None else np.array([])
        if vals.size == 0:
            return 0.0, 1.0, eps
        
        # keep only values above the threshold
        vals = vals[vals > mask_thr]
        if vals.size == 0:
            return 0.0, 1.0, eps
        
        # compute the log values
        logs = np.log(vals + 1.0 + eps)
        min_log = float(np.min(logs))
        max_log = float(np.percentile(logs, high_clip))
        
        # apply the expansion ratio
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
    """Normalize a path to a stable key, avoiding dict misses from relative/absolute/separator differences."""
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

        # save the method name first, then decide how to preprocess the reference
        self.downsample_method = downsample_method  # store the downsampling method
        print(f"using downsampling method: {downsample_method}")

        ref = np.asarray(reference_mzs, dtype=np.float32)
        ref = ref[np.isfinite(ref)]
        ref.sort()

        # PSF/regular grid: do not DBSCAN-merge (chain merging breaks channel semantics)
        if str(self.downsample_method).lower() == 'psf':
            self.global_reference_mzs = np.unique(ref)
        else:
            self.global_reference_mzs = prepare_reference_mzs(ref, mz_tolerance=0.05)

        self.file_pairs = file_pairs
        self.patch_size_lr = patch_size_lr
        self.patch_size_hr = patch_size_hr
        self.step_lr = step_lr
        self.step_hr = step_hr
        self.downsample_factor = downsample_factor
        self.downsample_method = downsample_method  # store the downsampling method
        self.data_format = data_format
        print(f"data format: {data_format}")

        self.manual_filter = manual_filter
        self.use_whole_image = use_whole_image  # keep the attribute consistent with the argument
        self.lr_memmap_meta = None
        self.hr_memmap_meta = None
        
        # normalization strategy
        self.norm_strategy = norm_strategy
        print(f"normalization strategy: {norm_strategy}")
        if norm_strategy == 'absolute':
            print(f"absolute intensity will be preserved" + 
                  (f", global scale factor: {global_scale_factor}" if global_scale_factor else ""))
        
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
    
        # store normalization params at different levels
        self.image_norm_params = {}  # image-level norm params {file_path: (min, max)}
        self.channel_norm_params = {}  # channel-level norm params {file_path: {channel_idx: (min, max)}}
        self.patch_source_info = []  # source file and m/z channel per patch [(hr_path, lr_path, channel_idx)]
        # compatibility: declare patch_meta in __init__ to avoid static-analysis/access errors
        self.patch_meta = None
        self.batch_norm_enabled = (norm_strategy == 'batch')  # whether batch-level normalization is enabled
    
        # MODIFIED: Indices for train, validation, and test sets
        self.train_indices = []
        self.val_indices = []
        self.test_indices = []
        self.train_indices_set = set()  # for fast lookup of training samples
        self.enable_augmentation = enable_augmentation
        self.file_log_params = {}  # per-file norm params {file_path: (min, max)}

        # make the low-frequency sat_mean print for channel_sqrt actually work
        self._debug_sat_counter = 0
        
        # store per-file filtered reference m/z
        self.per_file_filtered_mzs = {}
        # pad LR to a multiple of 16
        self.lr_pad_multiple = lr_pad_multiple
        # pad HR to a multiple of 16 * the SR factor
        if hr_pad_multiple is None:
            from config import CURRENT_STAGE
            self.hr_pad_multiple = lr_pad_multiple * CURRENT_STAGE  # computed from the SR factor
        else:
            self.hr_pad_multiple = hr_pad_multiple
    
        # try to load preprocessed data, reprocess on failure
        if load_path and os.path.exists(load_path):
            load_success = self.load_processed_data(load_path)
            if not load_success:
                print("failed to load preprocessed data; reprocessing...")
                self._load_and_patch_data()
                if auto_split:
                    self._split_data()
                
                if save_path:
                    self.save_processed_data(save_path)
        else:
            # load the data and split into train/val/test
            self._load_and_patch_data()
            if auto_split:
                self._split_data()
            
            if save_path:
                self.save_processed_data(save_path)
    

    def save_processed_data(self, save_path):
        """Save the processed data to disk."""
        
        # persist the memmap files
        # check whether LazyMemmapArray is used (data stored in a temp folder)
        # if so, move them to a persistent directory next to save_path
        # so the files pickle points to are not deleted when the process ends
        import shutil
        
        # create a dedicated data folder based on save_path
        # e.g. preprocessed.pkl -> preprocessed_data_bins/
        base_dir = os.path.dirname(save_path)
        base_name = os.path.splitext(os.path.basename(save_path))[0]
        persistent_dir = os.path.join(base_dir, f"{base_name}_bins")
        
        def persist_memmap(data_obj, name):
            if isinstance(data_obj, LazyMemmapArray):
                # original temp file path
                src_path = data_obj.filename
                
                # ensure the persistent directory exists
                if not os.path.exists(persistent_dir):
                    os.makedirs(persistent_dir, exist_ok=True)
                
                # new destination path
                dst_filename = f"{name}.dat"
                dst_path = os.path.join(persistent_dir, dst_filename)

                # skip if already in the persistent directory
                if os.path.abspath(src_path) == os.path.abspath(dst_path):
                     return data_obj
                
                print(f"[Persist] moving temp memmap {name} to the persistent directory: {dst_path}")
                
                # copy the file
                if os.path.exists(src_path):
                    shutil.copy2(src_path, dst_path)
                    print(f"copy done: {src_path} -> {dst_path}")
                else:
                    # if the source is missing, check whether the destination already exists (possible re-entry)
                    if os.path.exists(dst_path):
                        print(f"[Persist] source missing but destination exists, using the destination: {dst_path}")
                    else:
                        print(f"[Persist] source missing and unrecoverable: {src_path}")
                        # nothing can be done here; let it fail or return the original object
                        return data_obj

                # update the object's filename to the new path
                # create a new LazyMemmapArray to avoid side effects from mutating the original
                new_obj = LazyMemmapArray(dst_path, data_obj.dtype, data_obj.shape, data_obj.mode)
                return new_obj
            return data_obj

        # persist LR and HR
        # note: update the self attributes so later steps also use the persisted files
        self.lr_patches = persist_memmap(self.lr_patches, "lr_patches")
        self.hr_patches = persist_memmap(self.hr_patches, "hr_patches")
        # =================================

        # validate the params before saving
        print("\n=== saving preprocessed data ===")
        file_params = getattr(self, 'file_log_params', {})
        print(f"file_log_params count: {len(file_params)}")
        if file_params:
            sample_keys = list(file_params.keys())[:3]
            print("example keys:")
            for key in sample_keys:
                val = file_params[key]
                print(f"  • {os.path.basename(key)}: {val}")
        # ===============================
        
        # build the dict to save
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
            'file_log_params': file_params,  # use the validated params
            'config': {
                'enable_augmentation': self.enable_augmentation,  # save the augmentation config
                'use_whole_image': self.use_whole_image,  # save the whole-image mode state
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
                'file_log_params': file_params  # also saved in config
            }
        }
        # also save dataset-level global norm params to avoid recomputing on next load
        if hasattr(self, 'global_min'):
            data_to_save['global_min'] = self.global_min
        if hasattr(self, 'global_max'):
            data_to_save['global_max'] = self.global_max
        if hasattr(self, 'global_log_params'):
            data_to_save['global_log_params'] = self.global_log_params
        
        print(f"saving preprocessed data to: {save_path}")
        with open(save_path, 'wb') as f:
            pickle.dump(data_to_save, f, protocol=4)
        
        print(f"data saved successfully! file size: {os.path.getsize(save_path) / (1024*1024):.2f} MB")
        
        # verify immediately after saving
        print("\n=== verifying the saved result ===")
        with open(save_path, 'rb') as f:
            verify_data = pickle.load(f)
        
        saved_params = verify_data.get('file_log_params', {})
        config_params = verify_data.get('config', {}).get('file_log_params', {})
        
        if saved_params:
            sample_key = list(saved_params.keys())[0]
            print(f"example: {os.path.basename(sample_key)} -> {saved_params[sample_key]}")
        print("=" * 50 + "\n")
        # ===============================

    def load_processed_data(self, load_path, validate_config=True):
        """Load the preprocessed data."""

        print(f"loading preprocessed data: {load_path}")
        print("note: loading raw, un-normalized patch data")
        try:
            with open(load_path, 'rb') as f:
                loaded_data = pickle.load(f)
            
            # verify the config matches
            if validate_config:
                current_config = {
                    'norm_strategy': self.norm_strategy,
                    'use_whole_image': self.use_whole_image,
                    'patch_size_lr': self.patch_size_lr,
                    'patch_size_hr': self.patch_size_hr,
                    'step_lr': self.step_lr,
                    'step_hr': self.step_hr,
                    'downsample_factor': self.downsample_factor,
                    'train_ratio': self.train_ratio,
                    'val_ratio': self.val_ratio,
                    'random_seed': self.random_seed,
                    'reference_mzs_hash': hash(tuple(sorted(self.global_reference_mzs))),  # uses the global reference m/z
                    'ref_mz_count': len(self.global_reference_mzs),
                    'file_pairs_count': len(self.file_pairs)
                }
                
                loaded_config = loaded_data['config']
                
                # check whether the key config matches
                mismatch = []
                # keys to check
                keys_to_check = ['downsample_factor', 'reference_mzs_hash']
                
                # only check patch_size when not in whole-image mode
                # in whole-image mode patch_size is just a placeholder and does not affect the data structure, so ignore the difference
                if not self.use_whole_image:
                    keys_to_check.extend(['patch_size_lr', 'patch_size_hr'])
                else:
                    # in whole-image mode, check the loaded data was also generated in whole-image mode
                    # note: old data may lack the use_whole_image key, defaulting to False
                    loaded_use_whole = loaded_config.get('use_whole_image', False)
                    if not loaded_use_whole:
                         # current is whole-image but loaded data is not: a real problem
                         mismatch.append(f"mode mismatch: current=whole-image, loaded=patch")

                for key in keys_to_check:
                    if key in loaded_config and loaded_config[key] != current_config[key]:
                        mismatch.append(f"{key}: current={current_config[key]}, in file={loaded_config[key]}")
                
                if mismatch:
                    print("warning: the loaded data does not match the current config:")
                    for msg in mismatch:
                        print(f"  - {msg}")
                    if NONINTERACTIVE_MODE:
                        print("non-interactive mode: refusing a cache that does not match the current config")
                        return False
                    user_input = input("continue using the loaded data? [y/N]: ")
                    if user_input.lower() != 'y':
                        return False
            
            # load the data
            self.lr_patches = loaded_data['lr_patches']
            self.hr_patches = loaded_data['hr_patches']
            
            # robust LazyMemmapArray path migration
            # if a LazyMemmapArray is loaded, check whether its path exists
            # if not, look in the _bins folder next to the pickle file
            def fix_memmap_path(obj, pkl_path):
                if isinstance(obj, LazyMemmapArray):
                    if not os.path.exists(obj.filename):
                        # build the relative path: pkl_dir/pkl_name_bins/filename_basename
                        pkl_dir = os.path.dirname(pkl_path)
                        pkl_name = os.path.splitext(os.path.basename(pkl_path))[0]
                        candidate_dir = os.path.join(pkl_dir, f"{pkl_name}_bins")
                        candidate_path = os.path.join(candidate_dir, os.path.basename(obj.filename))
                        
                        if os.path.exists(candidate_path):
                            print(f"[PathFix] original path lost ({obj.filename}), fixed to: {candidate_path}")
                            obj.filename = candidate_path
                        else:
                            print(f"[PathFix] cannot locate the memmap file: {candidate_path} (original: {obj.filename})")
                return obj

            self.lr_patches = fix_memmap_path(self.lr_patches, load_path)
            self.hr_patches = fix_memmap_path(self.hr_patches, load_path)
            # ==========================================

            self.train_indices = loaded_data['train_indices']
            self.val_indices = loaded_data['val_indices']
            self.test_indices = loaded_data['test_indices']

            # rebuild the training index set for augmentation checks
            self.train_indices_set = set(self.train_indices)

            self.image_norm_params = loaded_data['image_norm_params']
            self.channel_norm_params = loaded_data['channel_norm_params']
            self.patch_source_info = loaded_data['patch_source_info']

            # Re-derive the train/val/test split from the CURRENT config (SPLIT_LEVEL /
            # HELD_OUT_TEST_FILES) rather than trusting the split saved in the cache. This makes
            # a change of split policy (e.g., holding out a benchmark dataset) take effect on the
            # cached patches WITHOUT re-patching the whole dataset. Patches are reused as-is;
            # only the split assignment is recomputed.
            if len(self.patch_source_info) == len(self.lr_patches):
                self._split_data()
            else:
                print("warning: patch_source_info length != patches; keeping the cached split "
                      "(set NONINTERACTIVE_DATA_STRATEGY='reprocess' to rebuild with the new split).")

            # after loading, crop HR patches to a multiple of the downsampling factor
            print("\nchecking and cropping HR patches to a multiple of the downsampling factor...")
            cropped_count = 0
            try:
                for i in tqdm(range(len(self.hr_patches)), desc="cropping HR patches"):
                    hr_patch = self.hr_patches[i]
                    lr_patch = self.lr_patches[i]
                    
                    # get the HR size
                    hr_h, hr_w = hr_patch.shape if isinstance(hr_patch, np.ndarray) else hr_patch.shape[-2:]
                    
                    # compute the cropped size (floor to a multiple of the downsampling factor)
                    cropped_h = (hr_h // self.downsample_factor) * self.downsample_factor
                    cropped_w = (hr_w // self.downsample_factor) * self.downsample_factor
                    
                    # if cropping is needed
                    if cropped_h != hr_h or cropped_w != hr_w:
                        # [Fix] LazyMemmapArray does not support in-place modification
                        if not isinstance(self.hr_patches, list) and not isinstance(self.hr_patches, np.ndarray):
                            print("warning: preloaded data is a LazyMemmapArray needing resize (unaligned); in-place modification unsupported. Discarding and regenerating.")
                            return False

                        if isinstance(hr_patch, np.ndarray):
                            self.hr_patches[i] = hr_patch[:cropped_h, :cropped_w]
                        else:
                            self.hr_patches[i] = hr_patch[:cropped_h, :cropped_w]
                    
                        cropped_count += 1
                
                    # also check whether LR needs adjusting
                    lr_h, lr_w = lr_patch.shape if isinstance(lr_patch, np.ndarray) else lr_patch.shape[-2:]
                    expected_lr_h = cropped_h // self.downsample_factor
                    expected_lr_w = cropped_w // self.downsample_factor
                    
                    # if the LR size mismatches, crop it too
                    if lr_h != expected_lr_h or lr_w != expected_lr_w:
                        if isinstance(lr_patch, np.ndarray):
                            self.lr_patches[i] = lr_patch[:expected_lr_h, :expected_lr_w]
                        else:
                            self.lr_patches[i] = lr_patch[:expected_lr_h, :expected_lr_w]

            except (FileNotFoundError, OSError) as e:
                print(f"\n[!] temp file referenced by the preloaded data is missing: {e}")
                print("    this usually means a previous run used temp storage that the system has since cleaned up.")
                print("    switching to regenerating the dataset...")
                return False
            
            print(f"cropping done: {cropped_count}/{len(self.hr_patches)} patches cropped")
            
            # verify the cropping result
            if cropped_count > 0:
                sample_idx = 0
                hr_h, hr_w = self.hr_patches[sample_idx].shape if isinstance(self.hr_patches[sample_idx], np.ndarray) else self.hr_patches[sample_idx].shape[-2:]
                lr_h, lr_w = self.lr_patches[sample_idx].shape if isinstance(self.lr_patches[sample_idx], np.ndarray) else self.lr_patches[sample_idx].shape[-2:]
                print(f"verifying the cropping result (sample 0):")
                print(f"  HR size: {hr_h}x{hr_w} (multiple of {self.downsample_factor}: {hr_h % self.downsample_factor == 0 and hr_w % self.downsample_factor == 0})")
                print(f"  LR size: {lr_h}x{lr_w}")
                print(f"  ratio: HR={hr_h}x{hr_w}, LR×{self.downsample_factor}={lr_h*self.downsample_factor}x{lr_w*self.downsample_factor}")
            # ================================================
            
            # load the global min and max
            if 'global_min' in loaded_data:
                self.global_min = loaded_data['global_min']
                # add the mapping
                self.global_min_intensity = self.global_min
            if 'global_max' in loaded_data:
                self.global_max = loaded_data['global_max']
                # add the mapping
                self.global_max_intensity = self.global_max
            if 'global_log_params' in loaded_data:
                self.global_log_params = loaded_data['global_log_params']
                try:
                    print(f"loaded dataset-level log range: "
                          f"[{self.global_log_params['min_log']:.3f}, {self.global_log_params['max_log']:.3f}]")
                except Exception:
                    pass
            
            # force recomputation of the global range so code changes (e.g. np.max) take effect immediately
            # even when loading an old pkl, recompute with the new logic for accurate logs
            print("refreshing the dataset global statistics (ensuring the true maximum)...")
            # clear the old attributes to trigger recomputation in _compute_dataset_global_ranges
            if hasattr(self, 'global_max_intensity'): del self.global_max_intensity
            if hasattr(self, 'global_log_params'): del self.global_log_params
            
            self._compute_dataset_global_ranges()
            
            patch_count = len(self.lr_patches)
            print(f"data loaded successfully! {patch_count} patch pairs total (raw, un-normalized)")
            print(f"current normalization strategy: {self.norm_strategy}")
            
            # convert the format to speed up multiprocess loading
            self._convert_to_numpy_if_possible()
            # ========================================

            # print runtime patch-cropping info
            if self.use_whole_image:
                print(f"whole-image training mode: on-disk data is whole/large images (e.g. 58x46)")
                print(f"    runtime cropping: enabled")
                print(f"    LR Patch: {self.patch_size_lr}x{self.patch_size_lr} | HR Patch: {self.patch_size_hr}x{self.patch_size_hr}")
            else:
                print(f"    patch mode: data is pre-cropped into small patches")

            print(f"train: {len(self.train_indices)} samples, val: {len(self.val_indices)} samples, test: {len(self.test_indices)} samples")
            
            return True
        
        except Exception as e:
            print(f"error loading the data: {e}")
            import traceback
            traceback.print_exc()
            return False    

    # MODIFIED: Splits into train, validation, and test based on PATCHES (Random Shuffle) to ensure consistent distribution
    def _split_data(self):
        """
        Split patches into train/val/test.

        SPLIT_LEVEL='dataset' (default, recommended): assign WHOLE datasets to each split so
        no dataset contributes patches to more than one split (no train/test leakage; this is
        the "dataset-level" split described in the manuscript). Any dataset whose basename
        matches an entry in HELD_OUT_TEST_FILES is forced into the test split and is never
        used for training/validation.

        SPLIT_LEVEL='patch' (legacy): pool all patches and shuffle globally. Fast, but patches
        from the same image can appear in both train and test.

        SPLIT_LEVEL='patch_heldout': the held-out test datasets (HELD_OUT_TEST_FILES) and the
        excluded datasets (EXCLUDE_TRAIN_KEYWORDS) are removed first, exactly as in the
        dataset-level split; the patches of all remaining datasets are then shuffled into
        train/val. The test data never reach training, while every non-test dataset contributes
        to training. Validation patches overlap spatially with training patches, so the
        validation score is optimistic and should be used for monitoring, not for picking an
        early checkpoint.
        """
        if len(self.lr_patches) == 0:
            print("Warning: No patches loaded, cannot split data.")
            return

        num_patches = len(self.lr_patches)

        # ---- legacy global patch shuffle ----
        if str(SPLIT_LEVEL).lower() == 'patch':
            print(f"\n=== dataset split (global random patch shuffle) ===")
            print(f"total patches: {num_patches}")
            indices = np.arange(num_patches)
            np.random.seed(self.random_seed)
            np.random.shuffle(indices)
            train_end = int(num_patches * self.train_ratio)
            val_end = train_end + int(num_patches * self.val_ratio)
            self.train_indices = indices[:train_end].tolist()
            self.val_indices = indices[train_end:val_end].tolist()
            self.test_indices = indices[val_end:].tolist()
            self.train_indices_set = set(self.train_indices)
            print(f"patch allocation -> train: {len(self.train_indices)}, val: {len(self.val_indices)}, test: {len(self.test_indices)}")
            return

        # ---- dataset-level split (no leakage); 'patch_heldout' shares the exclusion steps ----
        print(f"\n=== dataset split ({'patch-level, test datasets held out' if str(SPLIT_LEVEL).lower() == 'patch_heldout' else 'dataset-level, no leakage'}) ===")
        print(f"total patches: {num_patches}")

        # group patch indices by their source dataset (hr_path)
        groups = {}
        for idx in range(num_patches):
            src = self.patch_source_info[idx][0]  # hr_path
            groups.setdefault(src, []).append(idx)
        files = sorted(groups.keys())

        def _base(f):
            return os.path.splitext(os.path.basename(str(f)))[0]

        # datasets excluded from the whole pipeline (config.EXCLUDE_TRAIN_KEYWORDS). Applied here as
        # well, so that the exclusion also holds when patches come from a cache built before it.
        excl = [str(k).lower() for k in (EXCLUDE_TRAIN_KEYWORDS or []) if k]
        if excl:
            dropped = [f for f in files if any(k in _base(f).lower() for k in excl)]
            files = [f for f in files if f not in dropped]
            n_drop = sum(len(groups[f]) for f in dropped)
            print(f"[EXCLUDE] dropped {len(dropped)} dataset(s) ({n_drop} patches) matching {EXCLUDE_TRAIN_KEYWORDS}: "
                  + ", ".join(_base(f) for f in dropped))

        held = [h for h in (HELD_OUT_TEST_FILES or []) if h]
        test_files = [f for f in files if any(h in _base(f) for h in held)]
        remaining = [f for f in files if f not in test_files]

        rng = np.random.RandomState(self.random_seed)
        remaining = list(remaining)
        rng.shuffle(remaining)

        if str(SPLIT_LEVEL).lower() == 'patch_heldout':
            pool = np.array([i for f in remaining for i in groups[f]], dtype=np.int64)
            rng.shuffle(pool)
            denom = self.train_ratio + self.val_ratio
            n_train = int(round(len(pool) * (self.train_ratio / denom))) if denom > 0 else len(pool)
            self.train_indices = pool[:n_train].tolist()
            self.val_indices = pool[n_train:].tolist()
            self.test_indices = [i for f in test_files for i in groups[f]]
            self.train_indices_set = set(self.train_indices)
            print(f"[patch_heldout] test datasets held out: {len(test_files)} "
                  + ("(" + ", ".join(_base(f) for f in test_files) + ")" if test_files else ""))
            print(f"[patch_heldout] patches of the remaining {len(remaining)} datasets shuffled into train/val")
            print(f"patch allocation -> train: {len(self.train_indices)}, val: {len(self.val_indices)}, test: {len(self.test_indices)}")
            return

        if test_files:
            # explicit held-out test set; split the rest into train/val only
            denom = self.train_ratio + self.val_ratio
            n_train = int(round(len(remaining) * (self.train_ratio / denom))) if denom > 0 else len(remaining)
            train_files = remaining[:n_train]
            val_files = remaining[n_train:]
        else:
            # random dataset-level split by ratio
            n = len(remaining)
            n_train = int(n * self.train_ratio)
            n_val = int(n * self.val_ratio)
            train_files = remaining[:n_train]
            val_files = remaining[n_train:n_train + n_val]
            test_files = remaining[n_train + n_val:]

        self.train_indices = [i for f in train_files for i in groups[f]]
        self.val_indices = [i for f in val_files for i in groups[f]]
        self.test_indices = [i for f in test_files for i in groups[f]]
        self.train_indices_set = set(self.train_indices)

        print(f"datasets -> train: {len(train_files)}, val: {len(val_files)}, test: {len(test_files)}")
        if held:
            print(f"held-out test datasets ({len(test_files)}): " + ", ".join(_base(f) for f in test_files))
        print(f"patch allocation -> train: {len(self.train_indices)}, val: {len(self.val_indices)}, test: {len(self.test_indices)}")

    def get_train_dataset(self):
        """Return a dataset view containing only the training data."""
        return MSIPatchSubset(self, self.train_indices)

    # NEW: Getter for validation dataset
    def get_val_dataset(self):
        """Return a dataset view containing only the validation data."""
        return MSIPatchSubset(self, self.val_indices)

    def get_test_dataset(self):
        """Return a dataset view containing only the test data."""
        return MSIPatchSubset(self, self.test_indices)

    # MODIFIED: Adjusted print statements, added patch filtering logic
    def _load_and_patch_data(self):
        """Load data and extract patches (memory-optimized streaming write)."""
        # [Fix] force reset
        self.lr_patches = []
        self.hr_patches = []
        self.patch_source_info = []

        print("Loading data and extracting patches...")
        total_patches_added = 0
        skipped_hr = 0
        skipped_lr = 0
        
        # record the channel count of the first loaded file to enforce consistency
        self._expected_channels = None

        # use the instance variable
        LR_PAD_MULTIPLE = self.lr_pad_multiple

        # call the helper to precompute (if needed)
        if self.norm_strategy == 'log_unified_diffusion_norm':
            self._precompute_log_params()
        # ==================================
        
        if self.use_whole_image:
            print(f"whole-image mode: pad LR to a multiple of {LR_PAD_MULTIPLE}, HR auto-set to {self.downsample_factor}x LR")
        else:
            print(f"sliding-window mode: LR size={self.patch_size_lr}, stride={self.step_lr}, HR size={self.patch_size_hr}, stride={self.step_hr}")
            print(f"padding: pad LR to a multiple of {LR_PAD_MULTIPLE}")

        if USE_R_PROCESSED_DATA:
            print("mode enabled: use R/Cardinal-preprocessed .npy data instead of reading raw imzML")

        # prepare streaming write (memory optimization)
        # enabled only outside whole-image mode (whole-image data is manageable and irregular in shape)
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
            
            # append with 'ab', but clear first before the loop (or ensure a fresh directory)
            # temp_dir includes pid and random_seed, so it is essentially unique
            f_hr_bin = open(hr_bin_path, 'wb')
            f_lr_bin = open(lr_bin_path, 'wb')
            print(f"[performance] streaming write enabled; patches go straight to temp disk: {temp_dir}")
            print("   this may take a few minutes but avoids OOM entirely. Please wait...")

            # register cleanup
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
            # support R-data loading and pass the global reference m/z
            if USE_R_PROCESSED_DATA:
                # pass self.global_reference_mzs to enable auto-alignment
                hr_cube, hr_h, hr_w = load_r_processed_data(hr_path, target_mzs=self.global_reference_mzs, mz_tolerance=ALIGN_MZ_TOLERANCE)
                lr_cube, lr_h, lr_w = load_r_processed_data(lr_path, target_mzs=self.global_reference_mzs, mz_tolerance=ALIGN_MZ_TOLERANCE)
            else:
                hr_cube, hr_h, hr_w = load_imzml_to_cube(hr_path, self.global_reference_mzs)
                lr_cube, lr_h, lr_w = load_imzml_to_cube(lr_path, self.global_reference_mzs)
            
            # (Checks below at 12-space indentation will now be correctly inside this loop)

            
            if hr_cube is None or lr_cube is None:
                continue
            
            # R-data feature alignment check
            # after load_r_processed_data alignment, every cube's channel count should equal len(global_reference_mzs)
            # this check is a double-confirmation
            current_c = hr_cube.shape[2]
            if self._expected_channels is None:
                self._expected_channels = current_c
                print(f"locked the dataset feature channel count: {self._expected_channels}")
            elif current_c != self._expected_channels:
                print(f"channel count still mismatched! {os.path.basename(hr_path)}")
                print(f"    expected: {self._expected_channels}, actual: {current_c}")
                print(f"    this usually means the file's _mz.txt is missing or unreadable, so it cannot align to the global reference. Skipping.")
                continue
            # =============================================
            
            # data cleaning
            # detect and clip outliers
            # [Fix] avoid a full boolean mask on a huge array (causes OOM)
            # old code: hr_non_zero = hr_cube[hr_cube > 0] -> a boolean array of hundreds of millions of elements
            try:
                # lower the threshold to trigger the sampling guard earlier
                if hr_cube.size > 2e7: 
                    # sample 200k points to estimate the percentile
                    sample_size = 200000
                    
                    # use ravel() (a view) instead of flatten() (a copy) to save memory
                    hr_view = hr_cube.ravel()
                    
                    if hr_view.size > sample_size:
                        # [Fix] default int is int32 on Windows; force int64 when size > 2.1B
                        indices = np.random.randint(0, hr_view.size, sample_size, dtype=np.int64)
                        sampled = hr_view[indices]
                    else:
                        sampled = hr_view
                    
                    valid_sampled = sampled[sampled > 0]
                    if valid_sampled.size > 0:
                         hr_99p = np.percentile(valid_sampled, 99.9)
                         # only correct when an extreme outlier (>1e6) is detected
                         if hr_99p > 1e6:
                             # in-place modification to avoid a copy
                             np.clip(hr_cube, 0, hr_99p, out=hr_cube)
                else:
                    # original logic, for small data
                    hr_non_zero = hr_cube[hr_cube > 0]
                    if len(hr_non_zero) > 0:
                        hr_99p = np.percentile(hr_non_zero, 99.9)
                        if hr_99p > 1e6:
                            np.clip(hr_cube, 0, hr_99p, out=hr_cube)
                
                # same for LR
                if lr_cube.size > 2e7:
                    sample_size = 200000
                    lr_view = lr_cube.ravel()
                    if lr_view.size > sample_size:
                        # [Fix] default int is int32 on Windows; force int64 when size > 2.1B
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
                print(f"out of memory; skipping outlier detection for {os.path.basename(hr_path)}")
                gc.collect()
            except Exception as e:
                print(f"outlier detection error: {e}")
            # =======================

            # compute image-level norm params (robust percentile)
            # when norm_strategy=global_scale with file-wise enabled, use FILEWISE_GLOBAL_SCALE_HIGH_CLIP for the per-file max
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
                    # also store the normalized key so later __getitem__ can find it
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

            # integrated size adjustment
            adjusted_lr_cube, adjusted_hr_cube, adjustment_info = adjust_dimensions_for_superres(
                lr_cube, hr_cube, downsample_factor=self.downsample_factor, mode='pad'
            )
            if not adjustment_info.get("success", True):
                print(f"size adjustment failed: {adjustment_info.get('message', '')}; skipping this file pair")
                continue
            lr_cube = adjusted_lr_cube
            hr_cube = adjusted_hr_cube

            # compute this file's threshold based on the filtering mode
            if PATCH_FILTER_MODE == 'relative_image':
                # compute the global max of the current image
                hr_max = np.max(hr_cube) if hr_cube.size > 0 else 1.0
                lr_max = np.max(lr_cube) if lr_cube.size > 0 else 1.0
                
                # compute the relative threshold (e.g. 0.01 * max)
                curr_hr_min_thr = hr_max * PATCH_HR_MIN_INTENSITY_THRESHOLD
                curr_lr_min_thr = lr_max * PATCH_LR_MIN_INTENSITY_THRESHOLD
                
                # handle the upper threshold (0 usually means no limit)
                curr_hr_max_thr = hr_max * PATCH_HR_MAX_INTENSITY_THRESHOLD if PATCH_HR_MAX_INTENSITY_THRESHOLD > 0 else 0
                curr_lr_max_thr = lr_max * PATCH_LR_MAX_INTENSITY_THRESHOLD if PATCH_LR_MAX_INTENSITY_THRESHOLD > 0 else 0
                
                print(f"  [filter threshold] mode: relative_image")
                print(f"    HR Max: {hr_max:.2e} -> Min Thr: {curr_hr_min_thr:.2e}")
                print(f"    LR Max: {lr_max:.2e} -> Min Thr: {curr_lr_min_thr:.2e}")
            else:
                # absolute mode: use the configured value directly
                curr_hr_min_thr = PATCH_HR_MIN_INTENSITY_THRESHOLD
                curr_lr_min_thr = PATCH_LR_MIN_INTENSITY_THRESHOLD
                curr_hr_max_thr = PATCH_HR_MAX_INTENSITY_THRESHOLD
                curr_lr_max_thr = PATCH_LR_MAX_INTENSITY_THRESHOLD
            # ==========================================

            # statistics
            file_valid_patches = 0
            file_skipped_hr = 0
            file_skipped_lr = 0

            if self.use_whole_image:
                # ========== whole-image mode ==========
                # for each m/z channel, treat the whole channel image as one "patch"
                for channel_idx in range(hr_cube.shape[2]):
                    lr_channel = lr_cube[:, :, channel_idx]
                    hr_channel = hr_cube[:, :, channel_idx]
                    
                    # filter valid channels (the whole channel)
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
                    
                    # HR-LR mean consistency check
                    if PATCH_MAX_MEAN_DIFF_RATIO is not None and PATCH_MAX_MEAN_DIFF_RATIO < 10.0:
                        mean_lr = float(np.mean(lr_channel))  # lr_patch in the sliding-window loop
                        mean_hr = float(np.mean(hr_channel))  # hr_patch in the sliding-window loop
                        
                        # avoid a zero denominator
                        eps = 1e-9
                        
                        # use max(mean_lr, mean_hr) as the denominator
                        # so the criterion is based on the stronger signal regardless of which is larger, which is fairer
                        denom = max(mean_lr, mean_hr) + eps
                        
                        diff_ratio = abs(mean_hr - mean_lr) / denom
                        
                        if diff_ratio > PATCH_MAX_MEAN_DIFF_RATIO:
                            # treat as filtered out
                            skipped_lr += 1
                            file_skipped_lr += 1
                            continue
                    # =================================

                    # add the whole channel as one sample to the dataset
                    self.hr_patches.append(hr_channel)
                    self.lr_patches.append(lr_channel)
                    # record source info (coordinates are (0,0) in whole-image mode)
                    self.patch_source_info.append((hr_path, lr_path, channel_idx, (0, 0), (0, 0)))
                    
                    total_patches_added += 1
                    file_valid_patches += 1
                
            else:
                # ========== sliding-window mode ==========
                
                # auto-padding: handles images smaller than the patch size
                pad_h_needed = max(0, self.patch_size_lr - lr_cube.shape[0])
                pad_w_needed = max(0, self.patch_size_lr - lr_cube.shape[1])
                
                # memory optimization: pad per single channel (2D) inside the loop instead of the whole 3D cube
                needs_padding = (pad_h_needed > 0 or pad_w_needed > 0)
                lr_pad_width = ((0, pad_h_needed), (0, pad_w_needed))
                
                if needs_padding:
                    # mode='reflect' -> mode='constant', constant_values=0
                    pad_mode = 'constant'
                    
                    # only compute parameters, defer the large-memory operation
                    hr_pad_h = pad_h_needed * self.downsample_factor
                    hr_pad_w = pad_w_needed * self.downsample_factor
                    hr_pad_width = ((0, hr_pad_h), (0, hr_pad_w))

                # for each m/z channel, extract patches with a sliding window
                for channel_idx in range(hr_cube.shape[2]):
                    lr_channel = lr_cube[:, :, channel_idx]
                    hr_channel = hr_cube[:, :, channel_idx]
                    
                    # pad per channel here, using very little memory
                    if needs_padding:
                        lr_channel = np.pad(lr_channel, lr_pad_width, mode=pad_mode, constant_values=0)
                        hr_channel = np.pad(hr_channel, hr_pad_width, mode=pad_mode, constant_values=0)
                    
                    lr_h, lr_w = lr_channel.shape
                    hr_h, hr_w = hr_channel.shape
                    
                    # extract small patches with a sliding window
                    for y in range(0, lr_h - self.patch_size_lr + 1, self.step_lr):
                        for x in range(0, lr_w - self.patch_size_lr + 1, self.step_lr):
                            # extract the LR patch
                            lr_patch = lr_channel[y:y + self.patch_size_lr, x:x + self.patch_size_lr]
                            
                            # compute the corresponding HR patch position
                            hr_y = y * self.downsample_factor
                            hr_x = x * self.downsample_factor
                            hr_patch_size = self.patch_size_lr * self.downsample_factor
                            
                            # ensure it stays within the HR image bounds
                            if hr_y + hr_patch_size > hr_h or hr_x + hr_patch_size > hr_w:
                                continue
                            
                            # extract the HR patch
                            hr_patch = hr_channel[hr_y:hr_y + hr_patch_size, hr_x:hr_x + hr_patch_size]
                            
                            # filter valid patch pairs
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
                            
                            # HR-LR mean consistency check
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
                            
                            # add the valid patch pair to the dataset
                            if streaming_mode and f_hr_bin and f_lr_bin:
                                # [streaming write]
                                f_hr_bin.write(hr_patch.astype(np.float32).tobytes())
                                f_lr_bin.write(lr_patch.astype(np.float32).tobytes())
                            else:
                                # [normal mode] - whole image
                                self.hr_patches.append(hr_patch)
                                self.lr_patches.append(lr_patch)

                            # record patch source info (including coordinates)
                            self.patch_source_info.append((hr_path, lr_path, channel_idx, (hr_y, hr_x), (y, x)))
                            
                            total_patches_added += 1
                            file_valid_patches += 1
                

        # post-loop processing
        if streaming_mode and f_hr_bin and f_lr_bin:
            f_hr_bin.close()
            f_lr_bin.close()
            
            if total_patches_added > 0:
                print(f"[streaming write done] wrapping the binary files as LazyMemmapArray (total: {total_patches_added})")
                
                hr_shape = (total_patches_added, self.patch_size_hr, self.patch_size_hr)
                lr_shape = (total_patches_added, self.patch_size_lr, self.patch_size_lr)
                
                # wrap
                self.hr_patches = LazyMemmapArray(hr_bin_path, np.float32, hr_shape)
                self.lr_patches = LazyMemmapArray(lr_bin_path, np.float32, lr_shape)
                
                # [Fix] disable _convert_to_numpy_if_possible since processing is already done
                self.use_whole_image = True  # trick that function into returning early (HACK)
            else:
                self.hr_patches = []
                self.lr_patches = []
        
        # restore the use_whole_image state (if needed)
        
        if streaming_mode and total_patches_added > 0:
             # Hack: prevent _convert_to_numpy_if_possible from running again
             # controlled via a flag
             self._skip_convert = True
        else:
             self._skip_convert = False

        # (Except block removed)

        mode_str = "channel images" if self.use_whole_image else "patches"
        print(f"loaded {total_patches_added} LR/HR {mode_str} pairs for train/val/test.")
        
        # convert the format to speed up multiprocess loading
        if not getattr(self, '_skip_convert', False):
             self._convert_to_numpy_if_possible()
        # ========================================

        # explain the relationship between sample count and patch size
        if self.use_whole_image:
            print("-" * 60)
            print(f"[note] in 'whole-image + random crop' mode (USE_WHOLE_IMAGE_MODE=True):")
            print(f"  1. dataset size ({total_patches_added}) = total number of valid m/z channel images.")
            print(f"  2. patch cropping ({self.patch_size_lr}x{self.patch_size_lr}) happens at each training step (runtime).")
            print(f"  3. so changing the patch size does not change the reported sample count, only the field of view fed to the model.")
            print(f"  4. each epoch, the model crops different positions from these {total_patches_added} images, covering the whole image over time.")
            print("-" * 60)
        else:
            print(f"[note] in 'sliding-window' mode: the dataset is pre-cropped into fixed small patches.")
        # ========================================================

        if len(self.lr_patches) == 0:
            raise ValueError(f"no valid {mode_str} extracted. Check the file paths, format, sizes and filter conditions.")
        # compute the global range after all patches are generated (raw intensity only)
        self._compute_dataset_global_ranges()

        # manual filtering logic unchanged
        if self.manual_filter:
            print("\n=== starting manual patch-pair filtering ===")
            print(f"extracted {len(self.lr_patches)} LR/HR patch pairs in total")
            print("showing patch pairs one by one; decide whether to keep each")
            filtered_lr_patches = []
            filtered_hr_patches = []
            filtered_patch_source_info = []
            for idx in range(len(self.lr_patches)):
                if self._show_and_confirm_patch(idx):
                    filtered_lr_patches.append(self.lr_patches[idx])
                    filtered_hr_patches.append(self.hr_patches[idx])
                    filtered_patch_source_info.append(self.patch_source_info[idx])
            print(f"manual filtering done: kept {len(filtered_lr_patches)} patch pairs (discarded {len(self.lr_patches) - len(filtered_lr_patches)})")
            self.lr_patches = filtered_lr_patches
            self.hr_patches = filtered_hr_patches
            self.patch_source_info = filtered_patch_source_info
        print(f"{'after manual filtering ' if self.manual_filter else ''}final usable {mode_str}: {len(self.lr_patches)}")

    def _show_and_confirm_patch(self, idx):
        """Show a single patch pair and let the user decide whether to keep it."""
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        # 1. create a reasonably sized figure window
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        fig.suptitle(f"Patch Pair {idx+1}/{len(self.lr_patches)}", fontsize=16)

        # get the patch metadata
        meta = self.patch_source_info[idx]
        hr_path = meta[0]
        lr_path = meta[1]
        channel_idx = meta[2]
        hr_file = os.path.basename(hr_path)
        lr_file = os.path.basename(lr_path)

        # get the patch data
        lr_patch = self.lr_patches[idx]
        hr_patch = self.hr_patches[idx]

        # compute the intensity range (use the same color range for both)
        min_intensity = min(np.min(lr_patch), np.min(hr_patch))
        max_intensity = max(np.max(lr_patch), np.max(hr_patch))

        # compute statistics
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

        # 2. manually adjust the layout to leave room for the title and buttons
        # params: left, bottom, right, top, wspace, hspace
        fig.subplots_adjust(left=0.05, right=0.9, bottom=0.2, top=0.85, wspace=0.3)

        # add a shared colorbar on the right
        cax = fig.add_axes((0.92, 0.2, 0.02, 0.65)) # [left, bottom, width, height]
        fig.colorbar(im1, cax=cax)

        # 3. place the buttons in the reserved space below the image
        ax_keep = fig.add_axes((0.3, 0.05, 0.15, 0.075))
        ax_discard = fig.add_axes((0.55, 0.05, 0.15, 0.075))
        
        btn_keep = Button(ax_keep, 'Keep')
        btn_discard = Button(ax_discard, 'Discard')

        # button callbacks
        # use False as the initial value of the mutable container to avoid the type checker narrowing list elements to None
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
        """Pad a patch to an integer multiple of pad_multiple."""
        import torch
        import numpy as np
        h, w = patch.shape[-2:]
        pad_h = (pad_multiple - h % pad_multiple) % pad_multiple
        pad_w = (pad_multiple - w % pad_multiple) % pad_multiple
        if pad_h == 0 and pad_w == 0:
            return patch
        pad = (0, pad_w, 0, pad_h)  # (left, right, top, bottom)
        if isinstance(patch, np.ndarray):
            patch = torch.from_numpy(patch.astype(np.float32))  # explicitly cast to float32
        return torch.nn.functional.pad(patch, pad)

    def _convert_to_numpy_if_possible(self):
        """
        Performance optimization: convert list/ndarray to LazyMemmapArray.
        Fully resolves the Pickle/OOM issue with num_workers > 0 on Windows.
        """
        if self.use_whole_image:
            return 
        
        # record the PID
        self._memmap_creator_pid = os.getpid()
        self.memmap_dir = os.path.join(tempfile.gettempdir(), f"msi_memmap_{self.random_seed}_{self._memmap_creator_pid}")
        os.makedirs(self.memmap_dir, exist_ok=True)

        # register an automatic cleanup function at program exit
        def cleanup_memmap_dir(dir_path):
            # guard: do not force-clean files that have been persisted (the directory may already be emptied by the persist logic)
            # we double-check via RESULTS_FOLDER, but most importantly,
            # once the dataset is persisted by save_processed_data, this cleanup hook should be removed.
            # but atexit hooks are hard to unregister.
            # the strategy: only clean files that are still in the temp directory.
            # if save_processed_data moved them away, dir_path may be empty or gone, and shutil.rmtree handles that.
            
            # only clean files still under the temp path
            # avoids accidental deletion (save_processed_data copies, not moves, so deleting the source is fine)
            if os.path.exists(dir_path):
                try:
                    # wait briefly to ensure handles are released
                    import time
                    time.sleep(0.5) 
                    # re-confirm this is a temp directory to avoid deleting user data
                    if tempfile.gettempdir() in os.path.abspath(dir_path):
                        shutil.rmtree(dir_path, ignore_errors=True)
                        print(f"[Cleanup] cleaned the temp memmap directory: {dir_path}")
                except Exception as e:
                    print(f"[Cleanup] failed to clean the temp directory (files may still be in use): {e}")

        # register the cleanup function so it runs when the script ends (normally or on error)
        atexit.register(cleanup_memmap_dir, self.memmap_dir)
        # ========================================

        def create_lazy_memmap(data_obj, name):
            # handle empty data
            if hasattr(data_obj, '__len__') and len(data_obj) == 0:
                return data_obj, None

            # case 1: already the target object (LazyMemmapArray); extract metadata and return
            if isinstance(data_obj, LazyMemmapArray):
                 meta = (data_obj.filename, data_obj.dtype, data_obj.shape)
                 return data_obj, meta

            # case 2: already an np.memmap (open handle); wrap as a Lazy object for pickling
            if isinstance(data_obj, np.memmap):
                if data_obj.mode == 'w+': data_obj.flush()
                filename = data_obj.filename
                dtype = data_obj.dtype
                shape = data_obj.shape
                # wrap
                lazy_obj = LazyMemmapArray(filename, dtype, shape, mode='r')
                meta = (filename, dtype, shape)
                return lazy_obj, meta

            # case 3: plain data needing conversion (list or regular ndarray)
            # add support for np.ndarray
            is_valid_type = isinstance(data_obj, list) or (isinstance(data_obj, np.ndarray) and not isinstance(data_obj, np.memmap))
            
            if not is_valid_type:
                # leave other miscellaneous types untouched
                return data_obj, None

            # start converting
            try:
                # get attributes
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
                
                print(f"[Memmap] writing {name} ({total_len} samples) to a temp file: {filename} ...")

                # create the memmap
                mm_write = np.memmap(filename, dtype=target_dtype, mode='w+', shape=target_shape)
                
                # write the data
                if isinstance(data_obj, np.ndarray):
                    # if already an ndarray, direct assignment is fastest
                    mm_write[:] = data_obj.astype(target_dtype)
                else:
                    # if it is a list, write in batches to save memory
                    batch_size = 10000 
                    for i in range(0, total_len, batch_size):
                        end = min(i + batch_size, total_len)
                        batch = data_obj[i:end]
                        if isinstance(batch[0], torch.Tensor):
                            batch = [b.numpy() for b in batch]
                        mm_write[i:end] = np.array(batch, dtype=target_dtype)
                
                mm_write.flush()
                # explicitly drop references to close handles and avoid [Errno 22]
                del mm_write
                
                print(f"[Memmap] {name} write complete.")
                lazy = LazyMemmapArray(filename, target_dtype, target_shape, mode='r')
                meta = (filename, target_dtype, target_shape)
                return lazy, meta
                
            except Exception as e:
                print(f"could not create the memmap {name}: {e}. Falling back to raw data.")
                import traceback
                traceback.print_exc()
                return data_obj, None

        try:
            # convert LR
            self.lr_patches, self.lr_memmap_meta = create_lazy_memmap(self.lr_patches, "lr_patches")
            
            # convert HR
            self.hr_patches, self.hr_memmap_meta = create_lazy_memmap(self.hr_patches, "hr_patches")
                
            print(f"Lazy Memmap mode enabled; data is ready.")
            if self.lr_memmap_meta:
                print(f"  LR memmap path: {self.lr_memmap_meta[0]}")

        except Exception as e:
            msg = str(e)
            print(f"[performance] conversion failed: {msg}")

    # destructor to clean temp files (optional, useful in Jupyter or long runs)
    def __del__(self):
        pass

    def _compute_dataset_global_ranges(self):
        """Compute dataset-level linear and log ranges from the loaded raw patches and write a JSON."""
        # early-exit only when both global_max_intensity and global_log_params already exist
        if hasattr(self, 'global_max_intensity') and hasattr(self, 'global_log_params'):
            return
            
        print("computing dataset global statistics...")
        
        eps = 1e-8
        thr = MSI_ZERO_MASK_THRESHOLD
        
        # sampled statistics to avoid OOM
        # no need to use 600k patches (30GB+) for the percentile; 20k samples fit the distribution well
        total_patches = len(self.lr_patches)
        SAMPLE_MAX = 20000 
        
        if total_patches > SAMPLE_MAX:
            print(f"  [Stats] dataset too large ({total_patches}); randomly sampling {SAMPLE_MAX} for quick statistics...")
            rng = np.random.RandomState(self.random_seed)
            indices = rng.choice(total_patches, SAMPLE_MAX, replace=False)
            
            # helper: index either a list or a numpy array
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
        
        # collect pixels (further optimization: subsample within large patches)
        for a in sample_lr:
            # flatten
            v = a.ravel() if isinstance(a, np.ndarray) else np.array(a).ravel()
            # if too many pixels, subsample further (take 1 of every 3)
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
            print("global range fallback: no valid pixels")
            self.global_min = 0.0
            self.global_max = 1.0
            self.global_log_params = dict(min_log=0.0, max_log=1.0, eps=eps)
            return

        # the data to concatenate is now much smaller and will not blow up memory
        all_lin = np.concatenate(lr_vals + hr_vals) if hr_vals else np.concatenate(lr_vals)

        # global linear range: use a robust percentile for the upper bound to avoid outlier contamination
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

        # log range also uses a percentile instead of np.max (avoids an exploding log upper bound)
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

        # sqrt_unified params (must be reproducible at inference)
        global_sqrt_max = float(np.sqrt(self.global_max_intensity))
        # ==============================================

        print(f"[dataset global linear range] min={gmin:.3f} max={gmax:.3f}")
        print(f"[dataset global log range] min_log={min_log:.3f} max_log={max_log:.3f}")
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
            print(f"global normalization params written to {out_json}")
        except Exception as e:
            print(f"failed to write the global normalization JSON: {e}")

    def _augment_pair(self, lr, hr):
        """Apply synchronized data augmentation to the LR/HR patch pair."""
        # ensure numpy arrays
        if not isinstance(lr, np.ndarray): lr = np.array(lr)
        if not isinstance(hr, np.ndarray): hr = np.array(hr)
        
        # 1. geometric transforms (flip & rotate)
        if AUGMENTATION_FLIP:
            # horizontal flip (50% probability)
            if random.random() < 0.5:
                lr = np.flip(lr, axis=1)
                hr = np.flip(hr, axis=1)
            # vertical flip (50% probability)
            if random.random() < 0.5:
                lr = np.flip(lr, axis=0)
                hr = np.flip(hr, axis=0)
        
        if AUGMENTATION_ROTATION:
            # random rotation of 0, 90, 180, 270 degrees
            k = random.randint(0, 3)
            if k > 0:
                lr = np.rot90(lr, k)
                hr = np.rot90(hr, k)
        
        # 2. intensity transform - applied only when enabled
        if AUGMENTATION_INTENSITY and random.random() < AUGMENTATION_PROB:
            # widen the random contrast/scale range (0.5 ~ 1.5)
            alpha = random.uniform(0.5, 1.5)
            lr = lr * alpha
            hr = hr * alpha  # keep the LR/HR ratio consistent

            # Gaussian noise injection (LR only, simulates instrument noise, reduces overfitting)
            # add noise to non-zero pixels only, preserving the sparse structure
            if lr.max() > 0:
                noise_level = 0.04 * lr.max()  # 2% -> 4% stronger noise
                mask = lr > 0
                noise = np.random.normal(0, noise_level, lr.shape)
                lr[mask] = lr[mask] + noise[mask]
                lr[mask] = np.clip(lr[mask], 0, None)  # keep non-negative
        
        # ensure contiguous memory to avoid torch conversion errors
        return np.ascontiguousarray(lr), np.ascontiguousarray(hr)

    def __getitem__(self, idx):
        """Get one dataset item and apply data augmentation."""
        # ensure the index is valid
        if idx >= len(self.lr_patches):
            raise IndexError(f"Index {idx} out of bounds for dataset with length {len(self.lr_patches)}")

        lr_patch = self.lr_patches[idx]
        hr_patch = self.hr_patches[idx]

        # === 1. data augmentation ===
        # augment only training data, gated by the config
        if self.enable_augmentation and (idx in self.train_indices_set):
            lr_patch, hr_patch = self._augment_pair(lr_patch, hr_patch)

        # === 2. build a [C,H,W] tensor ===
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
            
        # random patch-crop logic (for training in whole-image mode)
        # always crop a fixed-size patch (e.g. 32x32) for training regardless of image size
        if self.use_whole_image:
            # use the new 32 patch size
            patch_size_lr = self.patch_size_lr  # set to 32 in config
            
            h, w = lr_tensor.shape[-2], lr_tensor.shape[-1]

            # most images (58x46) are larger than the patch (32), so little padding is needed
            # only do the necessary safety padding
            pad_h_need = max(0, patch_size_lr - h)
            pad_w_need = max(0, patch_size_lr - w)
            
            # slight perturbation for the training set
            extra_pad = 4 if (idx in self.train_indices_set) else 0
            pad_h = pad_h_need + extra_pad
            pad_w = pad_w_need + extra_pad

            # padding logic
            if pad_h > 0 or pad_w > 0:
                if h > pad_h and w > pad_w:
                    pad_mode = 'reflect'
                else:
                    pad_mode = 'replicate'
                
                lr_tensor = F.pad(lr_tensor.unsqueeze(0), (0, pad_w, 0, pad_h), mode=pad_mode).squeeze(0)
                
                hr_pad_w = pad_w * self.downsample_factor
                hr_pad_h = pad_h * self.downsample_factor
                
                # check the corresponding HR padding mode
                hr_h, hr_w = hr_tensor.shape[-2:]
                hr_pad_mode = 'reflect' if (hr_h > hr_pad_h and hr_w > hr_pad_w) else 'replicate'

                hr_tensor = F.pad(hr_tensor.unsqueeze(0), (0, hr_pad_w, 0, hr_pad_h), mode=hr_pad_mode).squeeze(0)

            # update width/height after padding
            h_new, w_new = lr_tensor.shape[-2], lr_tensor.shape[-1]
            
            # random crop coordinates
            # ensure there is room to crop
            if h_new >= patch_size_lr and w_new >= patch_size_lr:
                # random for training; val/test prefer center but allow random (simplified)
                if idx in self.train_indices_set:
                    y = random.randint(0, h_new - patch_size_lr)
                    x = random.randint(0, w_new - patch_size_lr)
                else:
                    # val set takes the center (more stable)
                    y = (h_new - patch_size_lr) // 2
                    x = (w_new - patch_size_lr) // 2
                
                lr_tensor = lr_tensor[..., y:y+patch_size_lr, x:x+patch_size_lr]
                
                # corresponding HR coordinates
                y_hr = y * self.downsample_factor
                x_hr = x * self.downsample_factor
                patch_size_hr = patch_size_lr * self.downsample_factor
                hr_tensor = hr_tensor[..., y_hr:y_hr+patch_size_hr, x_hr:x_hr+patch_size_hr]

        # === 3. geometric handling (padding & cropping) - legacy defensive logic ===
        # compute the target HR size after padding
        lr_tensor = self._pad_patch(lr_tensor, self.lr_pad_multiple)
        lr_h, lr_w = lr_tensor.shape[-2:]
        target_hr_h = lr_h * self.downsample_factor
        target_hr_w = lr_w * self.downsample_factor

        # pad or center-crop HR to match the target
        h_hr, w_hr = hr_tensor.shape[-2:]
        # crop if too large first
        if h_hr > target_hr_h or w_hr > target_hr_w:
            crop_top = max(0, (h_hr - target_hr_h) // 2)
            crop_left = max(0, (w_hr - target_hr_w) // 2)
            hr_tensor = hr_tensor[..., crop_top:crop_top + target_hr_h, crop_left:crop_left + target_hr_w]
            h_hr, w_hr = hr_tensor.shape[-2:]
        # then pad if too small
        pad_h_hr = target_hr_h - h_hr
        pad_w_hr = target_hr_w - w_hr
        if pad_h_hr > 0 or pad_w_hr > 0:
            hr_tensor = F.pad(hr_tensor, (0, pad_w_hr, 0, pad_h_hr))

        # === 4. mask generation (on the geometrically processed tensor) ===
        # background mask (only maps background to -1, does not change channel count)
        lr_mask = (lr_tensor > MSI_ZERO_MASK_THRESHOLD)
        hr_mask = (hr_tensor > MSI_ZERO_MASK_THRESHOLD)

        # === 5. normalization strategy (unified branch) ===
        meta = {}

        # strategy A: Log Unified Diffusion Norm (dataset-level / file-level log)
        if self.norm_strategy == 'log_unified_diffusion_norm':
            # get the LR file path for this patch
            lr_path = None
            if idx < len(self.patch_source_info):
                lr_path = self.patch_source_info[idx][1]

            # prefer file_log_params
            if lr_path and hasattr(self, 'file_log_params') and lr_path in self.file_log_params:
                min_log, max_log, eps = self.file_log_params[lr_path]
                min_log, max_log, eps = float(min_log), float(max_log), float(eps)
            elif hasattr(self, 'global_log_params') and self.global_log_params:
                min_log = float(self.global_log_params.get('min_log', 0.0))
                max_log = float(self.global_log_params.get('max_log', 1.0))
                eps = float(self.global_log_params.get('eps', 1e-8))

                # safe upper clamp on log to prevent outlier contamination
                if LOG_HIGH_CLIP is not None and LOG_HIGH_CLIP > 0:
                    # use the current patch's LR + HR for a lightweight percentile estimate (fallback)
                    with torch.no_grad():
                        # use valid pixels only
                        lr_valid = lr_tensor[lr_mask]
                        hr_valid = hr_tensor[hr_mask]
                        
                        if lr_valid.numel() > 0 or hr_valid.numel() > 0:
                            both = torch.cat([lr_valid.flatten(), hr_valid.flatten()], dim=0)
                            if both.numel() > 0:
                                # limit the sample size to avoid slowness
                                if both.numel() > 200_000:
                                    idxs = torch.randperm(both.numel())[:200_000]
                                    both = both[idxs]
                                
                                safe_max = torch.quantile(both, LOG_HIGH_CLIP / 100.0).item()
                                safe_log_max = float(np.log(safe_max + 1.0 + eps))

                                if safe_log_max < max_log:
                                    max_log = safe_log_max
            else:
                # fallback: compute from the current LR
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
                    # absolute fuse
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

        # strategy B: Sqrt Unified Diffusion Norm (dataset-level sqrt)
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

        # strategy C: Log Image Norm (file-level log)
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

        # strategy D: Sqrt Image Norm (file-level sqrt)
        elif self.norm_strategy == 'sqrt_image_norm':
            lr_max = 1.0; hr_max = 1.0
            if idx < len(self.patch_source_info):
                src_meta = self.patch_source_info[idx]
                if src_meta[1] in self.image_norm_params: _, lr_max = self.image_norm_params[src_meta[1]]
                if src_meta[0] in self.image_norm_params: _, hr_max = self.image_norm_params[src_meta[0]]

            # use a shared max
            # so LR and HR use the same denominator, preserving their relative intensity ratio
            # the model learns LR_norm < HR_norm and thus learns to amplify intensity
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

            # normalize both with shared_max
            lr_tensor = norm_sqrt_file(lr_tensor, lr_mask, shared_max)
            hr_tensor = norm_sqrt_file(hr_tensor, hr_mask, shared_max)
            meta = {'norm_type': 'sqrt_image_norm', 'lr_max': shared_max, 'hr_max': shared_max}

        # strategy E: Unified Diffusion Norm (dataset-level linear)
        elif self.norm_strategy == 'unified_diffusion_norm':
            if not hasattr(self, 'global_max_intensity') or self.global_max_intensity is None:
                raise ValueError("unified_diffusion_norm requires 'global_max_intensity' to be set on the dataset")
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

        # strategy F: Patch Z-Score
        elif self.norm_strategy == 'patch_zscore':
            padded = F.pad(lr_tensor, (0, (-(-lr_tensor.shape[-1]//16)*16) - lr_tensor.shape[-1], 0, (-(-lr_tensor.shape[-2]//16)*16) - lr_tensor.shape[-2]), mode='reflect')
            mean = padded.mean(dim=(-1, -2), keepdim=True)
            std  = padded.std(dim=(-1, -2), correction=0, keepdim=True).clamp_min(1e-8)
            lr_tensor = (lr_tensor - mean) / std
            hr_tensor = (hr_tensor - mean) / std

        # strategy G: Patch MinMax
        elif self.norm_strategy == 'patch_minmax':
            padded = F.pad(lr_tensor, (0, (-(-lr_tensor.shape[-1]//16)*16) - lr_tensor.shape[-1], 0, (-(-lr_tensor.shape[-2]//16)*16) - lr_tensor.shape[-2]), mode='reflect')
            mn = padded.amin(dim=(-1, -2), keepdim=True)
            mx = padded.amax(dim=(-1, -2), keepdim=True)
            diff = (mx - mn).clamp_min(1e-8)
            lr_tensor = (lr_tensor - mn) / diff
            hr_tensor = (hr_tensor - mn) / diff

        # strategy H: Image Level Norm (linear)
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

        # strategy I: Absolute (preserve absolute intensity)
        elif self.norm_strategy == 'absolute':
            # handle NaN/Inf
            for t in [lr_tensor, hr_tensor]:
                if torch.isnan(t).any() or torch.isinf(t).any():
                    finite_mask = ~torch.isinf(t)
                    posinf_val = float(t[finite_mask].max()) if finite_mask.any() else 0.0
                    t.copy_(torch.nan_to_num(t, nan=0.0, posinf=posinf_val, neginf=0.0))
            
            if self.global_scale_factor is not None:
                lr_tensor = lr_tensor * self.global_scale_factor
                hr_tensor = hr_tensor * self.global_scale_factor

        # strategy I2: Global Scale (file-adaptive - global sqrt mapping but the denominator is per-file)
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
                    # try the raw key first, then the normalized key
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

                # fallback: use the patch quantile only when the file-level max really cannot be found
                if file_max is None:
                    if not getattr(self, '_filewise_scale_fallback_warned', False):
                        print("[Warn][global_scale][filewise] file-level max not found in image_norm_params; fell back to patch quantile."
                              " Check for path inconsistencies (relative/absolute/drive/separator) causing a key miss.")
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
                # prefer the configured global factor; if None, fall back to the current patch's dynamic max
                fallback = self.global_scale_factor if self.global_scale_factor is not None else GLOBAL_SCALE_FACTOR
                if fallback is not None:
                    scale = float(fallback)
                else:
                    # last resort: use the current patch pair's max (avoids a crash and keeps the input in a reasonable range)
                    # this follows the pair-wise dynamic normalization idea, ensuring the data is stretched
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

        # strategy J: Joint Scale
        elif self.norm_strategy == 'joint_scale':
            joint_min = min(torch.min(lr_tensor).item(), torch.min(hr_tensor).item())
            joint_max = max(torch.max(lr_tensor).item(), torch.max(hr_tensor).item())
            if joint_max > joint_min:
                lr_tensor = (lr_tensor - joint_min) / (joint_max - joint_min + 1e-8)
                hr_tensor = (hr_tensor - joint_min) / (joint_max - joint_min + 1e-8)
            else:
                lr_tensor.zero_(); hr_tensor.zero_()

        # strategy K: Channel (channel-level - actually falls back to image-level)
        elif self.norm_strategy == 'channel':
            # same logic as 'image'
            if idx < len(self.patch_source_info):
                src_meta = self.patch_source_info[idx]
                if src_meta[0] in self.image_norm_params:
                    hr_min, hr_max = self.image_norm_params[src_meta[0]]
                    hr_tensor = (hr_tensor - hr_min) / (hr_max - hr_min + 1e-8) if hr_max > hr_min else torch.zeros_like(hr_tensor)
                if src_meta[1] in self.image_norm_params:
                    lr_min, lr_max = self.image_norm_params[src_meta[1]]
                    lr_tensor = (lr_tensor - lr_min) / (lr_max - lr_min + 1e-8) if lr_max > lr_min else torch.zeros_like(lr_tensor)

        # strategy L: Batch (only handles outliers; normalization happens in collate_fn)
        elif self.norm_strategy == 'batch':
            for t in [lr_tensor, hr_tensor]:
                if torch.isnan(t).any() or torch.isinf(t).any():
                    finite_mask = torch.isfinite(t)
                    posinf_val = float(t[finite_mask].max()) if finite_mask.any() else 0.0
                    t.copy_(torch.nan_to_num(t, nan=0.0, posinf=posinf_val, neginf=0.0))

        # strategy M: Log + Absolute
        elif self.norm_strategy == 'log+absolute':
            epsilon = 1e-8
            lr_tensor = torch.log1p(lr_tensor + epsilon)
            hr_tensor = torch.log1p(hr_tensor + epsilon)
            # handle NaN/Inf
            for t in [lr_tensor, hr_tensor]:
                if torch.isnan(t).any() or torch.isinf(t).any():
                    finite_mask = torch.isfinite(t)
                    posinf_val = float(t[finite_mask].max()) if finite_mask.any() else 0.0
                    t.copy_(torch.nan_to_num(t, nan=0.0, posinf=posinf_val, neginf=0.0))
            if self.global_scale_factor is not None:
                lr_tensor *= self.global_scale_factor
                hr_tensor *= self.global_scale_factor

        # strategy N: Log + Batch
        elif self.norm_strategy == 'log+batch':
            epsilon = 1e-8
            lr_tensor = torch.log1p(lr_tensor + epsilon)
            hr_tensor = torch.log1p(hr_tensor + epsilon)
            for t in [lr_tensor, hr_tensor]:
                if torch.isnan(t).any() or torch.isinf(t).any():
                    finite_mask = torch.isfinite(t)
                    posinf_val = float(t[finite_mask].max()) if finite_mask.any() else 0.0
                    t.copy_(torch.nan_to_num(t, nan=0.0, posinf=posinf_val, neginf=0.0))

        # strategy O: Channel Sqrt (recommended)
        elif self.norm_strategy == 'channel_sqrt':
            eps = 1e-8
            C = lr_tensor.shape[0]
            lr_out = torch.full_like(lr_tensor, -1.0)
            hr_out = torch.full_like(hr_tensor, -1.0)

            # do not read from empty meta; use the config directly
            clip_pct = float(CHANNEL_SQRT_HIGH_CLIP)
            noise_floor = float(DATASET_NOISE_FLOOR)

            channel_params = []
            
            for c in range(C):
                lr_c = lr_tensor[c]
                hr_c = hr_tensor[c]
                mask_lr = (lr_c > MSI_ZERO_MASK_THRESHOLD)
                
                # === LR processing ===
                if not mask_lr.any():
                    max_val_lr = 1.0
                else:
                    vals = lr_c[mask_lr]
                    # use the 98.0 percentile
                    q = min(clip_pct, 99.99) / 100.0
                    local_max = float(torch.quantile(vals.flatten(), q).item()) if vals.numel() > 10 else float(vals.max().item())
                    # floor the noise: max_val is at least 100
                    max_val_lr = max(local_max, noise_floor)
                sqrt_max_shared = np.sqrt(max_val_lr)

                # === HR uses exactly the same denominator as LR (consistent train/inference) ===
                mask_hr = (hr_c > MSI_ZERO_MASK_THRESHOLD)

                # normalization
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

        # add metadata
        if idx < len(self.patch_source_info):
            meta['source_info'] = self.patch_source_info[idx]

        # --- sanitize non-finite values (prevents dirty data from causing NaN loss) ---
        if SANITIZE_NONFINITE_IN_DATASET:
            lr_tensor = torch.nan_to_num(lr_tensor, nan=0.0, posinf=0.0, neginf=0.0)
            hr_tensor = torch.nan_to_num(hr_tensor, nan=0.0, posinf=0.0, neginf=0.0)
        # -----------------------------------------------------------

        # === skip mode only: build the inpainting input (sparse LR + mask) ===
        if self.downsample_method == 'skip':
            s = self.downsample_factor

            # 1. ensure HR and LR sizes match exactly (as before)
            expected_hr_h = lr_tensor.shape[-2] * s
            expected_hr_w = lr_tensor.shape[-1] * s
            
            if hr_tensor.shape[-2] != expected_hr_h or hr_tensor.shape[-1] != expected_hr_w:
                hr_tensor = hr_tensor[..., :expected_hr_h, :expected_hr_w]
            
            # 2. upsample LR -> use bicubic
            # was mode='nearest', which caused blocky artifacts.
            # 'bicubic' gives a blurry but smooth image without a grid, ideal for ResNet to restore.
            lr_upsampled = F.interpolate(
                lr_tensor.unsqueeze(0),
                size=(expected_hr_h, expected_hr_w),
                mode='bilinear',
                align_corners=False
            ).squeeze(0)

            # interpolation may slightly overshoot; also sanitize non-finite values
            lr_upsampled = torch.nan_to_num(lr_upsampled, nan=-1.0, posinf=1.0, neginf=-1.0).clamp(-1.5, 1.5)

            # 3. generate the mask
            mask = torch.zeros_like(hr_tensor)
            mask[..., ::s, ::s] = 1.0

            # remove the mask input channel: return only the 1-channel bicubic image
            model_input = lr_upsampled.to(torch.float32)  # new: [1,H,W]

            meta = meta if isinstance(meta, dict) else {}
            meta['mask'] = mask

            return {
                'lr': model_input,        # [1, H, W]
                'hr': hr_tensor,          # [1, H, W]
                'lr_original': lr_tensor, # [1, h, w]
                'meta': meta
            }

        # ---------------------------------------------------------------------
        # non-skip mode (e.g. PSF): keep the original return logic
        # ---------------------------------------------------------------------
        
        # add metadata
        if idx < len(self.patch_source_info):
            meta['source_info'] = self.patch_source_info[idx]
            
        return {'lr': lr_tensor, 'hr': hr_tensor, 'meta': meta}

    def get_patch_with_meta(self, idx):
        item = self[idx]
        if isinstance(item, dict):
            return item.get('lr'), item.get('hr'), item.get('meta', {})
        # support the old tuple/list return
        lr_patch = item[0]
        hr_patch = item[1]
        meta = item[2] if len(item) > 2 else {}
        return lr_patch, hr_patch, meta

    def manual_patch_filter(self, save_selected_idx_path=None, max_per_file=None):
        """
        Manually filter patch pairs. A dialog shows each pair; GUI buttons choose keep or discard.
        Args:
            save_selected_idx_path: path to save the kept patch indices (optional)
            max_per_file: max patches to keep per file (optional, no limit by default)
        Returns:
            selected_indices: list of kept patch indices
        """
        selected_indices = []
        total = len(self.lr_patches)
        print(f"starting manual patch-pair filtering, total: {total}")
        print("showing patch pairs one by one; use the dialog buttons to keep or discard.")

        for idx in range(total):
            # call the new GUI-based filtering function
            if self._show_and_confirm_patch(idx):
                selected_indices.append(idx)
                print(f"Patch {idx+1}/{total}: kept")
            else:
                print(f"Patch {idx+1}/{total}: discarded")

        print(f"manual filtering done; kept patches: {len(selected_indices)}")
        if save_selected_idx_path:
            import pickle
            with open(save_selected_idx_path, 'wb') as f:
                pickle.dump(selected_indices, f)
            print(f"saved the kept patch indices to: {save_selected_idx_path}")
        return selected_indices

    def filter_by_selected_indices(self, selected_indices):
        """
        Keep only the patches at the given indices (from manual filtering).
        """
        # if already an np.ndarray, keep it as ndarray (avoids fragmentation and helps the DataLoader)
        if isinstance(self.lr_patches, np.ndarray):
            self.lr_patches = self.lr_patches[selected_indices]
        else:
            self.lr_patches = [self.lr_patches[i] for i in selected_indices]

        if isinstance(self.hr_patches, np.ndarray):
            self.hr_patches = self.hr_patches[selected_indices]
        else:
            self.hr_patches = [self.hr_patches[i] for i in selected_indices]

        self.patch_source_info = [self.patch_source_info[i] for i in selected_indices]
        # re-split the dataset
        self._split_data()
        print(f"after manual filtering, the dataset is reduced to {len(self.lr_patches)} patch pairs.")

    # helper to precompute file-level log params
    def _precompute_log_params(self):
        """
        Helper: iterate self.file_pairs and precompute self.file_log_params
        for the 'log_unified_diffusion_norm' strategy.
        """
        if not hasattr(self, 'file_pairs') or not self.file_pairs:
            print("warning: cannot precompute log params; 'self.file_pairs' is empty.")
            return

        print("precomputing file-level params for 'log_unified_diffusion_norm'...")
        if not hasattr(self, 'file_log_params'):
            self.file_log_params = {}

        for hr_path, lr_path in tqdm(self.file_pairs, desc="precomputing log ranges"):
            if not self.file_log_params:
                print(f"\n=== key format example ===")
                print(f"full path: {lr_path}")
                print(f"filename: {os.path.basename(lr_path)}")
                print(f"using the full path as the key\n")
            
            if lr_path in self.file_log_params:
                continue
            try:
                lr_cube, _, _ = load_imzml_to_cube(lr_path, self.global_reference_mzs)
                if lr_cube is None:
                    raise RuntimeError("load returned None")

                # use the imported config variables
                g_min_log, g_max_log, g_eps = compute_global_log_range(
                    lr_cube,
                    mask_thr=MSI_ZERO_MASK_THRESHOLD,  # imported variable
                    high_clip=LOG_HIGH_CLIP,            # imported variable
                    expand_ratio=LOG_EXPAND_RATIO,      # imported variable
                    eps=1e-8
                )
                # ===================================
                
                self.file_log_params[lr_path] = (float(g_min_log), float(g_max_log), float(g_eps))
            except Exception as e:
                print(f"\nwarning: failed to precompute log params for {os.path.basename(lr_path)}: {e}")

        print(f"log param precomputation done; processed {len(self.file_log_params)} files.")
        print("\nsaved key list:")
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
        # support the main dataset returning a triple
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