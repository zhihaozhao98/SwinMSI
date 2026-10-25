# --- repo-root path bootstrap (auto-added for the train/evaluation/preprocess layout) ---
import os as _os, sys as _sys
_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
# --- end bootstrap ---

import torch
import time
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
from tqdm import tqdm
import os
import json
from losses import compute_loss, GANLoss, compute_generator_loss
# import the missing config variables
from config import (
    RESULTS_FOLDER,
    LOSS_TYPE,
    PATIENCE,
    NORM_STRATEGY,
    CURRENT_STAGE,
    PATCH_SIZE_LR,  # used by _get_sr_factor_from_model to compute patch_size_hr
    DIFFUSION_BETA_SCHEDULE,
    CHECKPOINT_INTERVAL,
    # --- diffusion loss evaluation alignment params ---
    DIFFUSION_LOSS_EVAL_DETERMINISTIC,
    DIFFUSION_LOSS_EVAL_NOISE_SEED,
    DIFFUSION_LOSS_EVAL_FIXED_T,
    USE_BBDM,
    USE_PIXEL_RESIDUAL,
    GRADIENT_ACCUMULATION_STEPS,
    DROPOUT_RATE,
    MAX_CONSECUTIVE_NAN_BATCHES,
    USE_LIGHTWEIGHT_PERCEPTUAL,
    DISABLE_PERCEPTUAL_LOSS,
    USE_AUTO_MIXED_PRECISION,
    # ===== learning-rate scheduler params =====
    SCHEDULER_PATIENCE,
    SCHEDULER_FACTOR,
    SCHEDULER_MIN_LR,
    # ===== GAN training params =====
    GAN_MODE,
    GAN_DISCRIMINATOR_BASE_CHANNELS,
    G_LEARNING_RATE,
    D_LEARNING_RATE,
    LAMBDA_L1_GAN,
    LAMBDA_VGG_GAN,
    LAMBDA_ADV,
    LAMBDA_SSIM_GAN,
    LAMBDA_DS_GAN,
    GAN_ADAM_BETA1,
    GAN_ADAM_BETA2,
    GAN_D_UPDATE_EVERY,
    GAN_WARMUP_EPOCHS,
    GAN_USE_EMA,
    GAN_EMA_DECAY,
    GAN_EMA_UPDATE_EVERY,
    EVAL_USE_TOP_K,
    EVAL_TOP_K_NUM,
    EVAL_SORT_METRIC,
    EVAL_PROTOCOL,
    REAL_VAL_ENABLE,
    REAL_VAL_SPLIT,
    REAL_VAL_EVERY,
    REAL_VAL_MAX_CHANNELS,
    REAL_VAL_MONITOR_METRIC,
    REAL_VAL_MONITOR_USE_TOP_K,
    REAL_VAL_PER_DATASET_CHANNELS,
    REAL_VAL_MONITOR_SCOPE,
    REAL_VAL_PROTOCOL,
)
# compatibility import: do not error when an old config lacks MAX_BATCHES_PER_EPOCH
try:
    from config import MAX_BATCHES_PER_EPOCH
except ImportError:
    MAX_BATCHES_PER_EPOCH = None
try:
    from config import MAX_VAL_BATCHES_PER_EPOCH
except ImportError:
    MAX_VAL_BATCHES_PER_EPOCH = None
try:
    from config import MAX_TEST_BATCHES_PER_EPOCH
except ImportError:
    MAX_TEST_BATCHES_PER_EPOCH = None
import copy  # for EMA deepcopy
# ====================================
import torch.nn.functional as F


def _unet_residual_flag(model):
    """For checkpoints: True/False for the U-Net pixel-residual switch, None for other backbones."""
    m = getattr(model, "module", model)
    if type(m).__name__ != "UNet":
        return None
    return bool(getattr(m, "use_input_residual", False))


def _get_sr_factor_from_model(model, fallback=None):
    """Read the SR factor dynamically from the model object, avoiding the CURRENT_STAGE snapshot bug.

    The top-level `from config import CURRENT_STAGE` in training.py binds a snapshot at import time.
    After main.py changes the config module globals via update_stage_config(stage, ...),
    the local CURRENT_STAGE in training.py is not updated, so previously every value saved to
    ckpt['config']['sr_factor'] was the import-time stage (usually 4),
    which mismatched the actual x2 stage and was wrongly parsed as x4 at inference.

    Now we read the real sr_factor / upscale_factor / upscale from the model object.
    """
    sf = (getattr(model, 'sr_factor', None)
          or getattr(model, 'upscale_factor', None)
          or getattr(model, 'upscale', None))
    if sf is not None:
        try:
            return int(sf)
        except Exception:
            pass
    return int(fallback) if fallback is not None else int(CURRENT_STAGE)
import torch.optim as optim
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader  # fallback to a single-process DataLoader when iteration fails

# missing helper functions
def _is_cuda_device(device) -> bool:
    return (isinstance(device, torch.device) and device.type == 'cuda') or (isinstance(device, str) and 'cuda' in device)

def _get_amp_dtype():
    """Return the AMP dtype. Prefer BF16 (Ampere+), else fall back to FP16.
    BF16 has the same dynamic range as FP32 and does not overflow in forward/backward, eliminating NaN/Inf warnings.
    """
    try:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:
        pass
    return torch.float16

_AMP_DTYPE = _get_amp_dtype()
_AMP_USE_BF16 = (_AMP_DTYPE == torch.bfloat16)

def _fallback_single_worker_loader(dl: DataLoader, shuffle: bool):
    """Fallback when Windows spawn/pickle fails: keep iterating with num_workers=0 (trades speed for stability)."""
    return DataLoader(
        dl.dataset,
        batch_size=dl.batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        collate_fn=dl.collate_fn,
        drop_last=dl.drop_last,
        timeout=0,
    )


def _format_loss_metrics_line(metrics: dict, zero_cutoff: float = 5e-7) -> str:
    """Show only meaningful loss terms: hide near-zero terms that would print as 0.000000."""
    if not metrics:
        return ""

    preferred_order = [
        'loss', 'loss_pixel', 'loss_ae', 'loss_fg', 'loss_bg',
        'loss_ssim', 'loss_ds', 'loss_grad', 'loss_fft', 'loss_tv'
    ]
    keys = [k for k in preferred_order if k in metrics] + [k for k in metrics.keys() if k not in preferred_order]

    parts = []
    for k in keys:
        try:
            v = float(metrics[k])
        except Exception:
            continue
        if (k != 'loss') and (abs(v) < float(zero_cutoff)):
            continue
        parts.append(f"{k}={v:.6f}")
    return " ".join(parts)


def _compute_loss_fp32(outputs, targets, *, loss_type, no_perceptual, light_perceptual, **kwargs):
    """Compute the loss in FP32 outside autocast to reduce overflow/underflow risk under AMP."""
    loss_val, loss_dict = compute_loss(
        outputs.float(),
        targets.float(),
        loss_type=loss_type,
        no_perceptual=no_perceptual,
        light_perceptual=light_perceptual,
        **kwargs,
    )

    if not torch.is_tensor(loss_val):
        loss_val = torch.tensor(float(loss_val), device=outputs.device, dtype=torch.float32)
    else:
        loss_val = loss_val.to(device=outputs.device, dtype=torch.float32)
    return loss_val, loss_dict


def _find_nonfinite_loss_items(loss_dict):
    """Extract non-finite entries from loss_dict to locate which term blew up first."""
    bad = {}
    if not isinstance(loss_dict, dict):
        return bad

    for k, v in loss_dict.items():
        try:
            if torch.is_tensor(v):
                val = float(v.detach().mean().item())
            else:
                val = float(v)
        except Exception:
            continue
        if not np.isfinite(val):
            bad[str(k)] = val
    return bad

# visualization function
def save_debug_snapshot(model, val_loader, epoch, save_dir, device, norm_strategy='channel_sqrt'):
    """
    Save a comparison visualization (LR vs SR vs HR) during training.
    """
    if not os.path.exists(save_dir): return
    
    was_training = model.training
    model.eval()
    try:
        # take one batch
        try:
            batch = next(iter(val_loader))
        except Exception:
            # Fallback for some dataloaders
            batch = next(iter(DataLoader(val_loader.dataset, batch_size=1, shuffle=False)))

        if isinstance(batch, dict):
            lr = batch['lr'].to(device)
            hr = batch['hr'].to(device)
            lr_raw = batch['lr_original'].to(device) if 'lr_original' in batch else None
        else:
            lr, hr = batch[0].to(device), batch[1].to(device)
            lr_raw = None
        
        # take only the first image
        lr_vis = lr[0:1]
        hr_vis = hr[0:1]
        lr_raw_vis = lr_raw[0:1] if lr_raw is not None else None

        # inference
        with torch.no_grad():
            if hasattr(model, 'diffusion'):
                # diffusion inference is more involved; for simplicity do one step or skip, or use diffusion_sample (too slow).
                # for speed, only visualize the UNet direct pass (if any) or skip
                return 
            else:
                sr_vis = model(lr_vis)

        # helper conversion function
        def to_img(t):
            img = t[0, 0].cpu().float().numpy()
            if norm_strategy == 'channel_sqrt':
                # simple denormalization for display: (x+1)/2 -> [0,1] -> ^2
                # note: the real normalization may be more complex; this is an approximation
                img = np.clip(img, -1, 1)
                img = ((img + 1) / 2) ** 2
            elif norm_strategy == 'minmax':
                 img = np.clip(img, 0, 1)
            return img

        img_lr = to_img(lr_raw_vis if lr_raw_vis is not None else lr_vis)
        img_sr = to_img(sr_vis)
        img_hr = to_img(hr_vis)

        # plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img_lr, cmap='magma'); axes[0].set_title('LR Input')
        axes[1].imshow(img_sr, cmap='magma'); axes[1].set_title(f'SR Epoch {epoch}')
        axes[2].imshow(img_hr, cmap='magma'); axes[2].set_title('HR Ground Truth')
        
        for ax in axes: ax.axis('off')
        
        debug_path = os.path.join(save_dir, 'debug_visuals')
        os.makedirs(debug_path, exist_ok=True)
        plt.savefig(os.path.join(debug_path, f'epoch_{epoch:03d}.png'))
        plt.close()
        
    except Exception as e:
        print(f"[Visual Debug] Failed: {e}")
    finally:
        if was_training:
            model.train()


_REAL_VAL_APPLY_MODULE = None
_REAL_VAL_IMPORT_ERROR = None


def _get_real_val_apply_module():
    global _REAL_VAL_APPLY_MODULE, _REAL_VAL_IMPORT_ERROR

    if _REAL_VAL_APPLY_MODULE is not None:
        return _REAL_VAL_APPLY_MODULE
    if _REAL_VAL_IMPORT_ERROR is not None:
        return None

    try:
        from evaluation import apply_superres_unet as apply_superres_eval
        _REAL_VAL_APPLY_MODULE = apply_superres_eval
        return _REAL_VAL_APPLY_MODULE
    except Exception as e:
        _REAL_VAL_IMPORT_ERROR = str(e)
        print(f"[RealVal] cannot import apply_superres_unet.py; in-training real evaluation is disabled: {_REAL_VAL_IMPORT_ERROR}")
        return None


def _unwrap_base_dataset(dataset):
    base = dataset
    while hasattr(base, 'dataset'):
        base = base.dataset
    return base


def _build_global_norm_data(dataset_obj):
    g_max = float(getattr(dataset_obj, 'global_max_intensity', 1.0))
    g_min = float(getattr(dataset_obj, 'global_min_intensity', 0.0))
    log_params = getattr(dataset_obj, 'global_log_params', {'min_log': 0.0, 'max_log': 1.0, 'eps': 1e-8})
    global_sqrt_max = float(np.sqrt(g_max))
    return {
        'linear': {
            'min': float(g_min),
            'max': float(g_max),
        },
        'log': {
            'min_log': float(log_params.get('min_log', 0.0)),
            'max_log': float(log_params.get('max_log', 1.0)),
            'eps': float(log_params.get('eps', 1e-8)),
        },
        'sqrt_unified': {
            'global_max_intensity': float(g_max),
            'global_sqrt_max': float(global_sqrt_max),
        }
    }


def _zero_eval_metrics():
    return {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': -1.0, 'niqe': -1.0}


def _summarize_eval_records(records, selection_tag):
    avg = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0, 'pcc': 0.0, 'lpips': 0.0, 'niqe': 0.0}
    lpips_count = 0
    niqe_count = 0
    valid = 0
    channel_metrics = []

    for item in records:
        m = item['metrics']
        if m.get('psnr', 0.0) > 0:
            for k in ('psnr', 'ssim', 'mae', 'mse', 'pcc'):
                avg[k] += float(m.get(k, 0.0))
            if m.get('lpips', -1.0) >= 0:
                avg['lpips'] += float(m['lpips'])
                lpips_count += 1
            if m.get('niqe', -1.0) >= 0:
                avg['niqe'] += float(m['niqe'])
                niqe_count += 1
            channel_metrics.append(item)
            valid += 1

    if valid > 0:
        for k in ('psnr', 'ssim', 'mae', 'mse', 'pcc'):
            avg[k] /= valid
        avg['lpips'] = avg['lpips'] / lpips_count if lpips_count > 0 else -1.0
        avg['niqe'] = avg['niqe'] / niqe_count if niqe_count > 0 else -1.0
    else:
        avg['lpips'] = -1.0
        avg['niqe'] = -1.0

    return {
        'average_metrics': avg,
        'channel_metrics': channel_metrics,
        'valid_channels': valid,
        'total_channels': len(records),
        'selection_tag': selection_tag,
    }


def _prepare_real_validation_cache(eval_dataset, max_channels):
    apply_eval = _get_real_val_apply_module()
    if apply_eval is None:
        return []

    subset = eval_dataset
    base_dataset = getattr(subset, 'dataset', subset)
    subset_indices = list(getattr(subset, 'indices', range(len(subset))))
    patch_source_info = getattr(base_dataset, 'patch_source_info', None)
    reference_mzs = getattr(base_dataset, 'global_reference_mzs', None)

    # diagnostics: report which field is missing/empty to find the root cause
    missing_fields = []
    if patch_source_info is None:
        missing_fields.append("patch_source_info=None (attribute missing)")
    elif len(patch_source_info) == 0:
        missing_fields.append("patch_source_info=[] (empty list; pkl not saved or dataset rebuild failed)")
    if reference_mzs is None:
        missing_fields.append("global_reference_mzs=None")
    elif len(reference_mzs) == 0:
        missing_fields.append("global_reference_mzs=[] (empty)")

    if missing_fields:
        print(f"[RealVal] skipping real-eval cache build. Missing fields: {'; '.join(missing_fields)}")
        print(f"[RealVal]   └─ base_dataset type: {type(base_dataset).__name__}")
        print(f"[RealVal]   └─ subset.indices count: {len(subset_indices)}")
        print(f"[RealVal]   └─ fix: ensure 'patch_source_info' in the pkl is non-empty, "
              f"or clear the pkl so the dataset re-cuts patches from imzML (which refills patch_source_info).")
        return []

    channel_counter = Counter()
    for dataset_idx in subset_indices:
        if 0 <= int(dataset_idx) < len(patch_source_info):
            hr_path, lr_path, channel_idx, *_ = patch_source_info[int(dataset_idx)]
            channel_counter[(hr_path, lr_path, int(channel_idx))] += 1

    if not channel_counter:
        print("[RealVal] no usable source-channel info in the val/test subset; skipping real-eval cache build.")
        return []

    ranked = sorted(
        channel_counter.items(),
        key=lambda kv: (-kv[1], kv[0][0], kv[0][1], kv[0][2])
    )
    per_dataset = int(REAL_VAL_PER_DATASET_CHANNELS or 0)
    if per_dataset > 0:
        # up to N channels from every validation dataset, so no single large image dominates
        taken = Counter()
        balanced = []
        for key, count in ranked:
            if taken[(key[0], key[1])] < per_dataset:
                balanced.append((key, count))
                taken[(key[0], key[1])] += 1
        ranked = balanced
    elif max_channels is not None and int(max_channels) > 0:
        ranked = ranked[:int(max_channels)]

    grouped_channels = defaultdict(list)
    for (hr_path, lr_path, channel_idx), _count in ranked:
        grouped_channels[(hr_path, lr_path)].append(int(channel_idx))

    cache = []
    total_cached_channels = 0
    for (hr_path, lr_path), channel_indices in grouped_channels.items():
        hr_cube, _ = apply_eval.load_reference_cube_for_evaluation(hr_path, reference_mzs)
        lr_cube, _ = apply_eval.load_reference_cube_for_evaluation(lr_path, reference_mzs)

        if hr_cube is None or lr_cube is None:
            print(f"[RealVal] skipping a file pair that failed to load: HR={hr_path}, LR={lr_path}")
            continue

        valid_channels = [
            ch for ch in sorted(set(channel_indices))
            if ch < hr_cube.shape[2] and ch < lr_cube.shape[2]
        ]
        if not valid_channels:
            continue

        cache.append({
            'hr_path': hr_path,
            'lr_path': lr_path,
            'downsample_method': getattr(base_dataset, 'downsample_method', 'psf'),
            'channel_indices': valid_channels,
            'lr_cube': np.ascontiguousarray(lr_cube[:, :, valid_channels], dtype=np.float32),
            'hr_cube': np.ascontiguousarray(hr_cube[:, :, valid_channels], dtype=np.float32),
        })
        total_cached_channels += len(valid_channels)

    if cache:
        print(f"[RealVal] cached {total_cached_channels} validation channels from {len(cache)} LR/HR file pairs.")
    else:
        print("[RealVal] could not build any real-eval cache; this run will keep selecting models by patch metrics.")

    return cache


def _run_real_validation(model, device, real_val_cache, global_norm_data, *, norm_strategy, global_scale_factor, downsample_factor):
    apply_eval = _get_real_val_apply_module()
    if apply_eval is None or not real_val_cache:
        return None

    was_training = model.training
    model.eval()
    records = []

    # checkpoint selection scores the tissue region by default; calculate_metrics reads the
    # protocol from its own module, so it is switched here and restored afterwards
    eval_protocol = str(REAL_VAL_PROTOCOL or 'inherit').strip().lower()
    if eval_protocol == 'inherit':
        eval_protocol = str(EVAL_PROTOCOL).strip().lower()
    previous_protocol = getattr(apply_eval, 'EVAL_PROTOCOL', None)
    apply_eval.EVAL_PROTOCOL = eval_protocol

    try:
        for item in real_val_cache:
            lr_cube = item['lr_cube']
            hr_cube = item['hr_cube']
            channel_indices = item['channel_indices']

            sr_cube = apply_eval.apply_model_to_image(
                model,
                lr_cube,
                patch_size=getattr(apply_eval, 'PATCH_SIZE_LR', 64),
                step=getattr(apply_eval, 'STEP_LR', 16),
                batch_size=getattr(apply_eval, 'INFERENCE_CHANNEL_BATCH_SIZE', 8),
                device=device,
                downsample_method=item.get('downsample_method', 'psf'),
                downsample_factor=downsample_factor,
                norm_strategy=norm_strategy,
                global_scale_factor=global_scale_factor,
                global_norm=global_norm_data,
            )

            # The full HR image is not always an exact 4x of the LR (e.g. 230x182 vs 4x57=228,
            # 4x45=180), so SR (= 4x LR) and HR can differ by 1-2 px. Crop both to the common
            # spatial size so the per-channel metric does not raise a shape mismatch.
            _ch = min(hr_cube.shape[0], sr_cube.shape[0])
            _cw = min(hr_cube.shape[1], sr_cube.shape[1])
            hr_cube = hr_cube[:_ch, :_cw, :]
            sr_cube = sr_cube[:_ch, :_cw, :]

            for local_idx, channel_idx in enumerate(channel_indices):
                orig_channel = hr_cube[:, :, local_idx]
                pred_channel = sr_cube[:, :, local_idx]
                q_score = apply_eval.calculate_image_quality_score(orig_channel, method=EVAL_SORT_METRIC)
                ch_max = float(orig_channel.max())

                if ch_max <= 1e-6:
                    metrics = _zero_eval_metrics()
                else:
                    protocol = eval_protocol
                    if protocol == 'mosr':
                        metrics = apply_eval.calculate_metrics(orig_channel, pred_channel, mask=None)
                    else:
                        threshold = ch_max * 0.001
                        mask = orig_channel > threshold
                        metrics = apply_eval.calculate_metrics(orig_channel, pred_channel, mask) if mask.sum() >= 5 else _zero_eval_metrics()

                metric_record = dict(metrics)
                metric_record['channel_idx'] = int(channel_idx)
                metric_record['quality_score'] = float(q_score)
                metric_record['hr_path'] = item['hr_path']
                metric_record['lr_path'] = item['lr_path']
                records.append({
                    'metrics': metric_record,
                    'quality_score': float(q_score),
                    'channel_idx': int(channel_idx),
                })
    finally:
        if previous_protocol is not None:
            apply_eval.EVAL_PROTOCOL = previous_protocol
        if was_training:
            model.train()

    if not records:
        return None

    records.sort(key=lambda x: x['quality_score'], reverse=True)
    total_valid = len([r for r in records if r['metrics']['psnr'] > 0])
    top_k = min(int(EVAL_TOP_K_NUM), total_valid)

    # per-dataset means, then their mean: every validation dataset gets the same weight
    by_dataset = defaultdict(list)
    for r in records:
        if r['metrics']['psnr'] > 0:
            by_dataset[r['metrics']['hr_path']].append(r)
    per_dataset = {path: _summarize_eval_records(rs, selection_tag='dataset')['average_metrics']
                   for path, rs in by_dataset.items()}
    dataset_mean = {k: float(np.mean([m[k] for m in per_dataset.values()])) if per_dataset else 0.0
                    for k in ('psnr', 'ssim', 'mae', 'mse', 'pcc')}

    return {
        'all_valid': _summarize_eval_records(
            [r for r in records if r['metrics']['psnr'] > 0],
            selection_tag='All Valid'
        ),
        'top_k': _summarize_eval_records(
            records[:top_k],
            selection_tag=f"Top {top_k}"
        ),
        'dataset_mean': {'average_metrics': dataset_mean, 'n_datasets': len(per_dataset), 'per_dataset': per_dataset},
        'records': records,
        'top_k_size': top_k,
        'total_valid': total_valid,
    }


def _extract_real_val_monitor(real_val_results):
    if not real_val_results:
        return None, None, None

    metric_key = str(REAL_VAL_MONITOR_METRIC).strip().lower()
    if str(REAL_VAL_MONITOR_SCOPE).strip().lower() == 'dataset_mean' and real_val_results.get('dataset_mean', {}).get('n_datasets'):
        scope_key = 'dataset_mean'
        scope_label = f"DatasetMean({real_val_results['dataset_mean']['n_datasets']})"
    else:
        scope_key = 'top_k' if bool(REAL_VAL_MONITOR_USE_TOP_K) else 'all_valid'
        scope_label = 'Top-K' if bool(REAL_VAL_MONITOR_USE_TOP_K) else 'All'
    metrics = real_val_results[scope_key]['average_metrics']
    monitor_value = float(metrics.get(metric_key, float('nan')))
    monitor_mode = 'max' if metric_key in ('psnr', 'ssim', 'pcc') else 'min'
    monitor_msg = f"RealVal {scope_label} {metric_key.upper()}"
    return monitor_value, monitor_mode, monitor_msg


def _is_monitor_better(current_value, best_value, mode):
    if current_value is None or not np.isfinite(current_value):
        return False
    if best_value is None or not np.isfinite(best_value):
        return True
    if str(mode).strip().lower() == 'max':
        return current_value > best_value
    return current_value < best_value

def train_model(
    model, train_dataloader, val_dataloader, optimizer, num_epochs, device, test_dataloader=None,
    loss_type=None, norm_strategy=None, global_scale_factor=None, use_mask=False,
    mask_threshold=0.01, no_perceptual=None, light_perceptual=None, use_amp=False, scaler=None, debug=False,
    global_max_log=None, start_epoch=1, resume_scheduler_state=None, resume_amp_scaler_state=None,
    resume_train_losses=None, resume_val_losses=None, resume_test_losses=None, resume_lr_history=None,
    resume_train_metrics_history=None, resume_val_metrics_history=None
):
    # if not passed explicitly, read the default from config
    if no_perceptual is None:
        no_perceptual = DISABLE_PERCEPTUAL_LOSS
    if light_perceptual is None:
        light_perceptual = USE_LIGHTWEIGHT_PERCEPTUAL
    if loss_type is None:
        loss_type = LOSS_TYPE
    if use_amp is None:
        use_amp = USE_AUTO_MIXED_PRECISION
    if norm_strategy is None:
        norm_strategy = NORM_STRATEGY
    if global_scale_factor is None:
        global_scale_factor = 1.0
        
    model.to(device)
    if hasattr(model, 'diffusion'):
        raise RuntimeError("diffusion model detected; use train_diffusion_model instead of train_model")
    
    # check the batch size and give optimization advice
    try:
        sample_batch = next(iter(train_dataloader))
        if isinstance(sample_batch, dict):
            batch_size = sample_batch['lr'].shape[0]
        else:
            batch_size = sample_batch[0].shape[0]
    except Exception as e:
        print(f"warning: cannot read a sample_batch from train_dataloader for the check (batch_size will fall back): {e}")
        batch_size = int(getattr(train_dataloader, 'batch_size', 1) or 1)
        sample_batch = None

    print(f"detected batch size: {batch_size}")
    uses_groupnorm = any(isinstance(m, torch.nn.GroupNorm) for m in model.modules())
    
    # print gradient-accumulation info
    print(f"gradient accumulation enabled: {GRADIENT_ACCUMULATION_STEPS} steps")
    print(f"effective batch size: {batch_size * GRADIENT_ACCUMULATION_STEPS}")

    if batch_size == 1 and uses_groupnorm:
        print("batch_size=1; the model uses GroupNorm for training stability")
        print("GroupNorm is more stable than BatchNorm for small batches")
    elif batch_size < 4 and uses_groupnorm:
        print(f"small batch size ({batch_size}); the GroupNorm config suits this case")
    
    is_cuda = _is_cuda_device(device)

    # if AMP is on but no scaler was provided and the device is CUDA, create one
    if use_amp and scaler is None and is_cuda:
        scaler = GradScaler(enabled=(not _AMP_USE_BF16))
        if _AMP_USE_BF16:
            print("created GradScaler (disabled; BF16 needs no scaling)")
        else:
            print("created GradScaler for mixed-precision training (FP16)")
    
    # print the acceleration settings
    if use_amp:
        amp_name = "BF16" if _AMP_USE_BF16 else "FP16"
        print(f"using automatic mixed precision (AMP, dtype={amp_name}); expected to speed up training")
    if no_perceptual:
        print("perceptual loss disabled; expected to greatly speed up training")
    elif light_perceptual:
        print("using a lightweight perceptual loss; expected to speed up training")
    
    # validate the model output size
    print("validating the model output size...")
    # initialize variables to prevent UnboundLocalError
    lr_sample = None
    output_sample = None
    
    if sample_batch is not None:
        if isinstance(sample_batch, dict):
            lr_sample = sample_batch['lr'][:1].to(device)
            hr_sample = sample_batch['hr'][:1].to(device)
        else:
            lr_sample, hr_sample = sample_batch[0][:1].to(device), sample_batch[1][:1].to(device)
        model.eval()
        with torch.no_grad():
            output_sample = model(lr_sample)
        # verify the output size
        if hasattr(model, 'diffusion'):
            hr_sample = hr_sample.to(device)
            noise = torch.randn_like(hr_sample)
            t = torch.tensor([500], dtype=torch.long, device=device)
            upscaled_lr_sample = F.interpolate(lr_sample, size=hr_sample.shape[2:], mode='bilinear', align_corners=False)
            # align the q_sample argument names with diffusion.py
            noisy_hr_sample = model.diffusion.q_sample(
                x_start=hr_sample, y=upscaled_lr_sample, t=t, noise=noise
            )
            model_input = torch.cat([noisy_hr_sample, upscaled_lr_sample], dim=1)
            output_sample = model.conditioned_unet(model_input, t, target_hr_size=hr_sample.shape[-2:])
        else:
            output_sample = model(lr_sample)
    
        # move the prints inside the if block to ensure the variables exist
        print(f"input size: {lr_sample.shape}")
        print(f"output size: {output_sample.shape}")
        
        if hasattr(model, 'diffusion'):
            print(f"target size: {hr_sample.shape}")
            print("diffusion noise-prediction output size is correct")
        else:
            # adapt for FlatResNet / inpainting
            # the training loop has not started, so epoch does not exist; just run the logic
            
            # 1. compare input/output sizes to detect inpainting (FlatResNet) vs SR (upsampling)
            if lr_sample.shape[2:] == output_sample.shape[2:]:
                # input and output same size (inpainting / FlatResNet)
                expected_h, expected_w = lr_sample.shape[2], lr_sample.shape[3]
                print(f"[structure check] inpainting mode (FlatResNet): input/output sizes match ({expected_h}x{expected_w})")
            else:
                # traditional SR (upsampling)
                # safely get upscale_factor, defaulting to 4 (or your configured factor)
                safe_factor = getattr(model, 'upscale_factor', 4) 
                expected_h = lr_sample.shape[2] * safe_factor
                expected_w = lr_sample.shape[3] * safe_factor
                print(f"[structure check] upsampling mode (SR): expected factor x{safe_factor}")
            
            # 2. perform the size check
            if output_sample.shape[2] != expected_h or output_sample.shape[3] != expected_w:
                print(f"warning: model output size ({output_sample.shape[2]}x{output_sample.shape[3]}) does not match the expected ({expected_h}x{expected_w})")
                print("   this may cause cropping during loss computation. Check the padding strategy.")
            else:
                print("model output size check passed")
    else:
        print("warning: cannot get a sample batch; skipping the model-size check (the DataLoader may have an issue)")
    
    # initialize history: used to stitch the full curve when resuming
    train_losses = list(resume_train_losses) if resume_train_losses else []
    val_losses = list(resume_val_losses) if resume_val_losses else []
    test_epoch_losses = list(resume_test_losses) if resume_test_losses else []
    lr_history = list(resume_lr_history) if resume_lr_history else []

    # per-term loss history (dict[str, list[float]])
    train_metrics_history = dict(resume_train_metrics_history) if isinstance(resume_train_metrics_history, dict) else {}
    val_metrics_history = dict(resume_val_metrics_history) if isinstance(resume_val_metrics_history, dict) else {}

    best_monitor_value = None
    
    # early-stopping variables

    patience_counter = 0
    best_epoch = 0
    patience = PATIENCE

    real_val_cache = []
    real_val_enabled = bool(REAL_VAL_ENABLE)
    real_val_source_dataset = val_dataloader.dataset
    if str(REAL_VAL_SPLIT).strip().lower() == 'test':
        if test_dataloader is not None:
            real_val_source_dataset = test_dataloader.dataset
            print("[RealVal] using a fixed test subset for real-eval monitoring. Note: this risks test-set leakage.")
        else:
            print("[RealVal] REAL_VAL_SPLIT='test' but no test_dataloader provided; falling back to the val set.")
            real_val_source_dataset = val_dataloader.dataset

    if real_val_enabled:
        try:
            real_val_cache = _prepare_real_validation_cache(real_val_source_dataset, REAL_VAL_MAX_CHANNELS)
            real_val_enabled = len(real_val_cache) > 0
        except Exception as e:
            real_val_enabled = False
            print(f"[RealVal] failed to build the fixed real-eval cache; falling back to patch-metric model selection: {e}")
    # learning-rate scheduler params (read from config for flexibility)
    scheduler_args = dict(mode='min', patience=int(SCHEDULER_PATIENCE), factor=float(SCHEDULER_FACTOR), min_lr=float(SCHEDULER_MIN_LR))

    # initial scheduler (uses the provided optimizer)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min',
        patience=int(scheduler_args['patience']),
        factor=float(scheduler_args['factor']),
        min_lr=float(scheduler_args['min_lr'])
    )
    # if a scheduler state dict was passed, restore it (e.g. on resume)
    if resume_scheduler_state is not None:
        try:
            scheduler.load_state_dict(resume_scheduler_state)
            print("restored scheduler state (from checkpoint)")
        except Exception as e:
            print(f"could not restore scheduler state: {e}")
    
    # if an AMP scaler state dict was passed, restore it (takes priority over the external scaler)
    if resume_amp_scaler_state is not None:
        try:
            if scaler is None:
                scaler = GradScaler(enabled=use_amp)
            scaler.load_state_dict(resume_amp_scaler_state)
            print("restored AMP GradScaler state (from checkpoint)")
        except Exception as e:
            print(f"could not restore AMP scaler state: {e}")

    # when resuming mid-way, adjust num_epochs logic or the loop range
    # we keep num_epochs as the total and start the loop from start_epoch
    if start_epoch > num_epochs:
        print(f"warning: start epoch ({start_epoch}) exceeds the total ({num_epochs}). Training 10 extra epochs.")
        num_epochs = start_epoch + 10

    # safely get the dataset length (some custom DataLoaders do not support len())
    try:
        total_train_steps = len(train_dataloader)
    except Exception:
        total_train_steps = None
    try:
        total_val_steps = len(val_dataloader)
    except Exception:
        total_val_steps = None

    print(f"\n--- Starting Training with loss type: {loss_type}, mask: {use_mask} ---")
    if start_epoch > 1:
        print(f"Resuming from epoch {start_epoch}")

    if use_mask:
        print(f"Using masked loss with threshold: {mask_threshold}")
    training_start_time = time.time()

    # the currently recorded sr_factor (to detect changes)
    current_sr_factor = getattr(model, 'sr_factor', None)
    print(f"initial model SR factor: {current_sr_factor}")

    # add gradient clipping and NaN detection
    # use a more robust clipping threshold (matching the recommended example)
    max_grad_norm = 5.0
    
    # align with train_model: consecutive-NaN tolerance counter (otherwise a NaN causes NameError)
    nan_count = 0
    max_nan_tolerance = int(MAX_CONSECUTIVE_NAN_BATCHES)
    
    # initialize a batch variable to avoid it being undefined in some branches
    init_batch = None
    # try to get a sample from the training loader for visualization
    try:
        # get the first batch for visualization (if any)
        if len(train_dataloader) > 0:
            for init_batch in train_dataloader:
                break
    except Exception as e:
        print(f"error getting the initialization batch: {e}")
    
    # training loop
    for epoch in range(start_epoch, num_epochs + 1):
        epoch_start_time = time.time()

        # =================== Train ===================
        model.train()
        running_train_loss = 0.0
        valid_batches = 0  # reset at the start of each epoch
        
        # accumulate per-term loss within the epoch
        epoch_metrics = {}

        # zero the gradients before the loop
        optimizer.zero_grad(set_to_none=True)

        # training loop
        # ====================================================================
        # per-epoch batch cap (MAX_BATCHES_PER_EPOCH): limits how many batches per epoch,
        # avoids overly long epochs on large datasets. A different random batch order each epoch
        # still covers all data over time.
        # ====================================================================
        max_batches = MAX_BATCHES_PER_EPOCH if MAX_BATCHES_PER_EPOCH else None
        if max_batches is not None and max_batches > 0:
            effective_total = min(max_batches, len(train_dataloader))
            print(f"  └─ [Epoch {epoch}] MAX_BATCHES_PER_EPOCH={max_batches}, "
                  f"running {effective_total}/{len(train_dataloader)} batches")
        else:
            effective_total = len(train_dataloader)

        progress_bar_train = tqdm(train_dataloader, desc=f"Epoch {epoch}/{num_epochs} [Train]",
                                  leave=False, total=effective_total)
        for batch_idx, batch in enumerate(progress_bar_train):
            # early exit: beyond MAX_BATCHES_PER_EPOCH, go straight to validation
            if max_batches is not None and batch_idx >= max_batches:
                progress_bar_train.close()
                break

            # precompute whether this is the last batch of the iteration (for accumulation boundaries)
            is_last_batch = (effective_total is not None and (batch_idx + 1 == effective_total))
            # data loading and preprocessing
            if isinstance(batch, dict):
                lr_patches = batch.get('lr'); hr_patches = batch.get('hr')
            else:
                lr_patches, hr_patches = batch[:2]
            # safety check: prevent .to() failing when lr_patches or hr_patches is None
            if lr_patches is None or hr_patches is None:
                print(f"warning: batch {batch_idx} has None lr/hr; skipping it")
                continue
            lr_patches = lr_patches.to(device, non_blocking=True)
            hr_patches = hr_patches.to(device, non_blocking=True)

            # if the input is non-finite, skip and zero the gradients (avoid polluting accumulation)
            if (not torch.isfinite(lr_patches).all()) or (not torch.isfinite(hr_patches).all()):
                print(f"[Warn] input has NaN/Inf; trying to auto-fix batch {batch_idx}")
                # try to fix: replace NaN/Inf and lightly clamp (consistent with the dataset layer)
                lr_patches = torch.nan_to_num(lr_patches, nan=-1.0, posinf=1.0, neginf=-1.0).clamp(-1.5, 1.5)
                hr_patches = torch.nan_to_num(hr_patches, nan=-1.0, posinf=1.0, neginf=-1.0).clamp(-1.5, 1.5)
                if (not torch.isfinite(lr_patches).all()) or (not torch.isfinite(hr_patches).all()):
                    print(f"[Warn] auto-fix failed; skipping batch {batch_idx}")
                    optimizer.zero_grad(set_to_none=True)
                    if use_amp and is_cuda and scaler is not None:
                        try: scaler.update()
                        except Exception: pass
                    continue

            try:
                # === AMP forward + loss ===
                if use_amp and is_cuda:
                    with autocast(device_type=("cuda" if is_cuda else "cpu"), dtype=_AMP_DTYPE, enabled=use_amp):
                        outputs = model(lr_patches)
                        # output non-finite: zero the gradients and skip
                        if not torch.isfinite(outputs).all():
                            print(f"[Warn] model output has NaN/Inf; skipping batch {batch_idx} (and zeroing gradients)")
                            optimizer.zero_grad(set_to_none=True)
                            if scaler is not None:
                                try: scaler.update()
                                except Exception: pass
                            continue

                        # align spatial sizes
                        if outputs.shape[2:] != hr_patches.shape[2:]:
                            min_h = min(outputs.shape[2], hr_patches.shape[2])
                            min_w = min(outputs.shape[3], hr_patches.shape[3])
                            outputs = outputs[..., :min_h, :min_w]
                            hr_patches = hr_patches[..., :min_h, :min_w]

                    # compute the composite loss in FP32 outside autocast to avoid unstable half-precision backprop
                    with autocast(device_type=("cuda" if is_cuda else "cpu"), enabled=False):
                        loss_val, loss_dict = _compute_loss_fp32(
                            outputs,
                            hr_patches,
                            loss_type=loss_type,
                            no_perceptual=no_perceptual,
                            light_perceptual=light_perceptual,
                            current_epoch=epoch,
                            total_epochs=num_epochs,
                        )
                    loss = loss_val / GRADIENT_ACCUMULATION_STEPS

                else:
                    outputs = model(lr_patches)

                    if not torch.isfinite(outputs).all():
                        print(f"[Warn] model output has NaN/Inf; skipping batch {batch_idx} (and zeroing gradients)")
                        optimizer.zero_grad(set_to_none=True)
                        continue

                    # align spatial sizes
                    if outputs.shape[2:] != hr_patches.shape[2:]:
                        min_h = min(outputs.shape[2], hr_patches.shape[2])
                        min_w = min(outputs.shape[3], hr_patches.shape[3])
                        outputs = outputs[..., :min_h, :min_w]
                        hr_patches = hr_patches[..., :min_h, :min_w]
                    
                    # divide the loss by the accumulation steps
                    loss_val, loss_dict = _compute_loss_fp32(
                        outputs,
                        hr_patches,
                        loss_type=loss_type,
                        no_perceptual=no_perceptual,
                        light_perceptual=light_perceptual,
                        current_epoch=epoch,
                        total_epochs=num_epochs,
                    )
                    loss = loss_val / GRADIENT_ACCUMULATION_STEPS

                bad_loss_items = _find_nonfinite_loss_items(loss_dict)
                if bad_loss_items:
                    print(f"[Warn] a loss term is NaN/Inf; skipping batch {batch_idx}: {bad_loss_items}")
                    nan_count += 1
                    optimizer.zero_grad(set_to_none=True)
                    if use_amp and is_cuda and scaler is not None:
                        try:
                            scaler.update()
                        except Exception:
                            pass
                    if nan_count > max_nan_tolerance:
                        print(f"{nan_count} consecutive NaN batches; stopping training")
                        raise ValueError("training unstable: consecutive NaN losses")
                    continue
                
                # accumulate per-term metrics
                for k, v in loss_dict.items():
                    epoch_metrics[k] = epoch_metrics.get(k, 0.0) + v

                # === loss validity check ===
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"warning: loss is NaN or Inf; skipping batch {batch_idx} (zeroing gradients / backing off the scaler)")
                    nan_count += 1
                    optimizer.zero_grad(set_to_none=True)
                    if use_amp and is_cuda and scaler is not None:
                        try: scaler.update()
                        except Exception: pass

                    if nan_count > max_nan_tolerance:
                        print(f"{nan_count} consecutive NaN batches; stopping training")
                        raise ValueError("training unstable: consecutive NaN losses")
                    continue
                else:
                    nan_count = 0

                # === backward (no immediate update) ===
                if use_amp and is_cuda:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                # gradient accumulation: update every N steps or at epoch end
                is_last_batch = (total_train_steps is not None and (batch_idx + 1 == total_train_steps))
                if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0 or is_last_batch:
                    
                    if use_amp and is_cuda:
                        # AMP mode: unscale -> clip -> check grad -> step+update or skip
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                        grad_is_valid = True
                        for param in model.parameters():
                            if param.grad is not None:
                                # use .all().item() to get a scalar bool
                                if not torch.isfinite(param.grad).all().item():
                                    grad_is_valid = False
                                    break
                        if grad_is_valid:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            # print a little diagnostics to see whether updates are always skipped
                            try:
                                max_abs = 0.0; mean_abs = 0.0; cnt = 0; nonfinite_params = 0
                                for p in model.parameters():
                                    if p.grad is not None:
                                        g = p.grad.detach()
                                        cnt += 1
                                        if not torch.isfinite(g).all().item():
                                            nonfinite_params += 1
                                        max_abs = max(max_abs, float(g.abs().max().item()))
                                        mean_abs += float(g.abs().mean().item())
                                mean_abs = mean_abs / cnt if cnt > 0 else 0.0
                            except Exception:
                                max_abs = mean_abs = nonfinite_params = None
                            print(f"[Warning] gradient has NaN/Inf; skipping the optimizer step (Train Batch {batch_idx}). max_abs={max_abs}, mean_abs={mean_abs}, nonfinite_params={nonfinite_params}")
                            # even when skipping step, call update() to reset the unscale state and adjust the scale factor
                            scaler.update()
                            
                        optimizer.zero_grad(set_to_none=True)
                    else:
                        # FP32 mode: clip -> check grad -> step or skip (relaxed clipping)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                        grad_is_valid = True
                        for param in model.parameters():
                            if param.grad is not None:
                                if not torch.isfinite(param.grad).all().item():
                                    grad_is_valid = False
                                    break
                        try:
                            if grad_is_valid:
                                optimizer.step()
                            else:
                                try:
                                    max_abs = 0.0; mean_abs = 0.0; cnt = 0; nonfinite_params = 0
                                    for p in model.parameters():
                                        if p.grad is not None:
                                            g = p.grad.detach()
                                            cnt += 1
                                            if not torch.isfinite(g).all().item():
                                                nonfinite_params += 1
                                            max_abs = max(max_abs, float(g.abs().max().item()))
                                            mean_abs += float(g.abs().mean().item())
                                    mean_abs = mean_abs / cnt if cnt > 0 else 0.0
                                except Exception:
                                    max_abs = mean_abs = nonfinite_params = None
                                print(f"[Warning] gradient has NaN/Inf; skipping the optimizer step (Train Batch {batch_idx}). max_abs={max_abs}, mean_abs={mean_abs}, nonfinite_params={nonfinite_params}")
                        except Exception as e:
                            print(f"[FP32] Optimizer.step failed: {e}")
                        finally:
                            optimizer.zero_grad(set_to_none=True)

                running_train_loss += loss.item()
                valid_batches += 1
                progress_bar_train.set_postfix({'Loss': f"{loss.item() * GRADIENT_ACCUMULATION_STEPS:.6f}"})

            except RuntimeError as e:
                print(f"training step error (RuntimeError): {e}")
                # under AMP, if the scaler state is interrupted, try to restore a continuable state
                try:
                    if use_amp and is_cuda and scaler is not None:
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                except Exception:
                    pass
                continue

        # compute the average training loss (back to the original scale)
        if valid_batches > 0:
            avg_train_loss = (running_train_loss * GRADIENT_ACCUMULATION_STEPS) / valid_batches
        else:
            print(f"warning: epoch {epoch} had no valid training batch")
            # use a large but finite loss instead of inf
            avg_train_loss = 1e6
        
        train_losses.append(avg_train_loss)

        # write epoch-level per-term train means to history (for plotting)
        if valid_batches > 0 and epoch_metrics:
            avg_train_metrics = {k: (v / valid_batches) for k, v in epoch_metrics.items()}
            for k, v in avg_train_metrics.items():
                train_metrics_history.setdefault(k, []).append(float(v))
        else:
            # keep lengths aligned: if no valid batch this epoch, pad terms with NaN
            for k in list(train_metrics_history.keys()):
                train_metrics_history[k].append(float("nan"))

        # =================== Val ===================
        model.eval()
        running_val_loss = 0.0
        valid_val_batches = 0
        
        # initialize the per-term loss accumulators
        val_metric_accum = {}

        # safe length for the validation phase
        try:
            val_iter = iter(val_dataloader)
            progress_bar_val = tqdm(val_iter, desc=f"Epoch {epoch}/{num_epochs} [Val]", leave=False, disable=True)
            val_fallback = False
        except OSError as e:
            print(f"[warning] val DataLoader multiprocessing failed to start: {e}; falling back to num_workers=0 for validation.")
            progress_bar_val = tqdm(iter(_fallback_single_worker_loader(val_dataloader, shuffle=False)),
                                    desc=f"Epoch {epoch}/{num_epochs} [Val][fallback nw=0]", leave=False, disable=True)
            val_fallback = True

        # === val batch cap: no need to run all 122k samples per epoch; 1500 is enough ===
        _max_val_batches = MAX_VAL_BATCHES_PER_EPOCH if MAX_VAL_BATCHES_PER_EPOCH else None

        with torch.no_grad():
            for batch_idx, batch in enumerate(progress_bar_val):
                # === early exit ===
                if _max_val_batches is not None and batch_idx >= _max_val_batches:
                    break
                try:
                    if isinstance(batch, dict):
                        lr_patches = batch['lr'].to(device)
                        hr_patches = batch['hr'].to(device)
                    else:
                        lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)

                    if use_amp and is_cuda:
                        with autocast(device_type=("cuda" if is_cuda else "cpu"), dtype=_AMP_DTYPE, enabled=use_amp):
                            outputs = model(lr_patches)
                            # align spatial sizes
                            if outputs.shape[2:] != hr_patches.shape[2:]:
                                min_h = min(outputs.shape[2], hr_patches.shape[2])
                                min_w = min(outputs.shape[3], hr_patches.shape[3])
                                outputs = outputs[..., :min_h, :min_w]
                                hr_patches = hr_patches[..., :min_h, :min_w]
                        with autocast(device_type=("cuda" if is_cuda else "cpu"), enabled=False):
                            loss, loss_dict = _compute_loss_fp32(
                                outputs,
                                hr_patches,
                                loss_type=loss_type,
                                no_perceptual=no_perceptual,
                                light_perceptual=light_perceptual,
                            )
                    else:
                        outputs = model(lr_patches)
                        # align spatial sizes
                        if outputs.shape[2:] != hr_patches.shape[2:]:
                            min_h = min(outputs.shape[2], hr_patches.shape[2])
                            min_w = min(outputs.shape[3], hr_patches.shape[3])
                            outputs = outputs[..., :min_h, :min_w]
                            hr_patches = hr_patches[..., :min_h, :min_w]
                        loss, loss_dict = _compute_loss_fp32(
                            outputs,
                            hr_patches,
                            loss_type=loss_type,
                            no_perceptual=no_perceptual,
                            light_perceptual=light_perceptual,
                        )

                    if not (torch.isnan(loss) or torch.isinf(loss)):
                        running_val_loss += loss.item()
                        valid_val_batches += 1

                        # loss_dict now holds this batch's validation terms
                        for k, v in loss_dict.items():
                            val_metric_accum[k] = val_metric_accum.get(k, 0.0) + float(v)

                        progress_bar_val.set_postfix({'Loss': f"{loss.item():.6f}"})
                except RuntimeError as e:
                    print(f"validation error: {e}")
                    continue

        # compute the average validation loss
        if valid_val_batches > 0:
            avg_val_loss = running_val_loss / valid_val_batches
            
            # compute per-term averages
            avg_metrics = {k: v / valid_val_batches for k, v in val_metric_accum.items()}
            # print validation details
            details_line = _format_loss_metrics_line(avg_metrics)
            if details_line:
                print(f"Epoch {epoch} Val Details: {details_line}")
            else:
                print(f"Epoch {epoch} Val Details: loss={avg_val_loss:.6f}")
        else:
            print(f"warning: epoch {epoch} had no valid validation batch")
            avg_val_loss = float('inf')
            avg_metrics = {}
        
        val_losses.append(avg_val_loss)

        # =====================================================
        # register the normalization params into the model state_dict
        # =====================================================
        train_dataset_obj = train_dataloader.dataset
        while hasattr(train_dataset_obj, 'dataset'):
            train_dataset_obj = train_dataset_obj.dataset
        
        g_max = getattr(train_dataset_obj, 'global_max_intensity', 1.0)
        global_sqrt_max = float(np.sqrt(g_max))
        global_norm_data = _build_global_norm_data(train_dataset_obj)

        try:
            # use register_buffer so they count as part of the model
            # plain UNet has no diffusion attribute; register directly on the model
            if not hasattr(model, 'global_sqrt_max'):
                model.register_buffer('global_sqrt_max', torch.tensor(global_sqrt_max))
            else:
                model.global_sqrt_max.fill_(global_sqrt_max)
            
            if not hasattr(model, 'global_max_intensity'):
                model.register_buffer('global_max_intensity', torch.tensor(g_max))
            else:
                model.global_max_intensity.fill_(g_max)
        except Exception as e:
            print(f"failed to inject normalization params: {e}")
        # =====================================================

        # the scheduler still works on patch val loss/MAE; real PSNR/SSIM monitoring is done separately below.
        monitor_candidates = ['loss', 'loss_pixel', 'loss_ae', 'mae', 'MAE']
        target_metric_name = next((k for k in monitor_candidates if k in avg_metrics), None)

        if target_metric_name is not None:
            scheduler_monitor_value = avg_metrics[target_metric_name]
            scheduler_monitor_msg = f"{target_metric_name}"
        else:
            scheduler_monitor_value = avg_val_loss
            scheduler_monitor_msg = "Validation Total Loss"

        # apply the LR scheduler (always uses patch-level val metrics so it can update every epoch)
        if scheduler is not None and not (torch.isnan(torch.tensor(scheduler_monitor_value)) or torch.isinf(torch.tensor(scheduler_monitor_value))):
            try:
                scheduler.step(scheduler_monitor_value)
            except Exception as e:
                print(f"[warning] scheduler.step failed: {e}")

        # =================== optional test (one average per epoch) ===================
        avg_test_loss = None
        if test_dataloader is not None:
            test_loss_total = 0.0
            valid_test_batches = 0
            model.eval()
            with torch.no_grad():
                try:
                    test_iter = iter(test_dataloader)
                    progress_bar_test = tqdm(test_iter, desc=f"Epoch {epoch}/{num_epochs} [Test]", leave=False, disable=True)
                except OSError as e:
                    print(f"[warning] test DataLoader multiprocessing failed to start: {e}; falling back to num_workers=0 for testing.")
                    progress_bar_test = tqdm(iter(_fallback_single_worker_loader(test_dataloader, shuffle=False)),
                                             desc=f"Epoch {epoch}/{num_epochs} [Test][fallback nw=0]", leave=False, disable=True)

                # === test batch cap (paired with MAX_VAL_BATCHES_PER_EPOCH) ===
                _max_test_batches = MAX_TEST_BATCHES_PER_EPOCH if MAX_TEST_BATCHES_PER_EPOCH else None

                for _test_batch_idx, batch in enumerate(progress_bar_test):
                    # === early exit ===
                    if _max_test_batches is not None and _test_batch_idx >= _max_test_batches:
                        break
                    try:
                        if isinstance(batch, dict):
                            lr_patches = batch['lr'].to(device)
                            hr_patches = batch['hr'].to(device)
                        else:
                            lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)

                        # plain UNet test logic (removed the diffusion.p_losses call)
                        if use_amp and is_cuda:
                            with autocast(device_type=("cuda" if is_cuda else "cpu"), dtype=_AMP_DTYPE, enabled=use_amp):
                                outputs = model(lr_patches)
                                # align spatial sizes
                                if outputs.shape[2:] != hr_patches.shape[2:]:
                                    min_h = min(outputs.shape[2], hr_patches.shape[2])
                                    min_w = min(outputs.shape[3], hr_patches.shape[3])
                                    outputs = outputs[..., :min_h, :min_w]
                                    hr_patches = hr_patches[..., :min_h, :min_w]
                            with autocast(device_type=("cuda" if is_cuda else "cpu"), enabled=False):
                                loss, _ = _compute_loss_fp32(
                                    outputs,
                                    hr_patches,
                                    loss_type=loss_type,
                                    no_perceptual=no_perceptual,
                                    light_perceptual=light_perceptual,
                                )
                        else:
                            outputs = model(lr_patches)
                            # align spatial sizes
                            if outputs.shape[2:] != hr_patches.shape[2:]:
                                min_h = min(outputs.shape[2], hr_patches.shape[2])
                                min_w = min(outputs.shape[3], hr_patches.shape[3])
                                outputs = outputs[..., :min_h, :min_w]
                                hr_patches = hr_patches[..., :min_h, :min_w]
                            loss, loss_dict = _compute_loss_fp32(
                                outputs,
                                hr_patches,
                                loss_type=loss_type,
                                no_perceptual=no_perceptual,
                                light_perceptual=light_perceptual,
                            )
                        
                        if not (torch.isnan(loss) or torch.isinf(loss)):
                            test_loss_total += loss.item()
                            valid_test_batches += 1
                            progress_bar_test.set_postfix({'Loss': f"{loss.item():.6f}"})
                    except RuntimeError as e:
                        print(f"test error: {e}")
                        continue
            if valid_test_batches > 0:
                avg_test_loss = test_loss_total / valid_test_batches
                test_epoch_losses.append(avg_test_loss)
            else:
                test_epoch_losses.append(float('nan'))
                print("warning: no valid test batch this epoch")

        # print this epoch's summary (including test loss)
        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        
        # get the current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        lr_history.append(float(current_lr))

        if avg_test_loss is not None:
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Test Loss: {avg_test_loss:.6f}, LR: {current_lr:.2e}, Time: {epoch_duration:.2f}s")
        else:
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, LR: {current_lr:.2e}, Time: {epoch_duration:.2f}s")

        current_monitor_value = scheduler_monitor_value
        monitor_msg = scheduler_monitor_msg
        monitor_mode = 'min'
        should_update_best_this_epoch = True

        run_real_val_this_epoch = (
            real_val_enabled and (
                epoch == start_epoch or
                epoch == num_epochs or
                (int(REAL_VAL_EVERY) > 0 and (epoch % int(REAL_VAL_EVERY) == 0))
            )
        )

        if run_real_val_this_epoch:
            print(f"[RealVal] Epoch {epoch}: evaluating the fixed {str(REAL_VAL_SPLIT).upper()} subset with the inference protocol...")
            try:
                real_val_results = _run_real_validation(
                    model,
                    device,
                    real_val_cache,
                    global_norm_data,
                    norm_strategy=norm_strategy,
                    global_scale_factor=global_scale_factor,
                    downsample_factor=CURRENT_STAGE,
                )
            except Exception as e:
                real_val_results = None
                print(f"[RealVal] failed; falling back to patch-metric monitoring this epoch: {e}")

            if real_val_results is not None:
                apply_eval = _get_real_val_apply_module()
                if apply_eval is not None:
                    apply_eval.print_eval_summary("RealVal All Valid", real_val_results['all_valid'])
                    if bool(EVAL_USE_TOP_K):
                        apply_eval.print_eval_summary("RealVal Top-K", real_val_results['top_k'])
                dm = real_val_results.get('dataset_mean', {})
                if dm.get('n_datasets'):
                    print(f"[RealVal] mean over {dm['n_datasets']} validation datasets: "
                          f"PSNR {dm['average_metrics']['psnr']:.4f}, SSIM {dm['average_metrics']['ssim']:.4f}")

                real_monitor_value, real_monitor_mode, real_monitor_msg = _extract_real_val_monitor(real_val_results)
                if real_monitor_value is not None and np.isfinite(real_monitor_value):
                    current_monitor_value = real_monitor_value
                    monitor_mode = real_monitor_mode
                    monitor_msg = real_monitor_msg
                    print(f"[RealVal] best-checkpoint monitoring switched to {monitor_msg} = {current_monitor_value:.6f}")
                else:
                    print("[RealVal] no valid real monitoring metric; keeping patch-metric monitoring this epoch.")
            else:
                print("[RealVal] real evaluation failed this epoch; keeping patch-metric monitoring.")
        elif real_val_enabled:
            should_update_best_this_epoch = False
            print(f"[RealVal] real evaluation not triggered this epoch (every {REAL_VAL_EVERY} epochs); best/early-stop monitoring unchanged.")

        # === periodic checkpoint saving (UNet / non-diffusion path) ===
        try:
            if CHECKPOINT_INTERVAL and (epoch % CHECKPOINT_INTERVAL == 0 or epoch == num_epochs):
                ckpt_path = os.path.join(RESULTS_FOLDER, f"unet_superres_ckpt_epoch_{epoch}.pth")
                torch.save({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'resume_next_epoch': epoch + 1,
                    'checkpoint_kind': 'checkpoint',
                    'latent_training_phase': getattr(model, 'latent_training_phase', None),
                    'val_loss': avg_val_loss, # Keep standard loss here for reference
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict() if scheduler is not None else None,
                    'amp_scaler': scaler.state_dict() if scaler is not None else None,

                    # save history so resuming can plot the full curve
                    'train_losses': train_losses,
                    'val_losses': val_losses,
                    'test_losses': test_epoch_losses,
                    'lr_history': lr_history,

                    # save the per-term curves
                    'train_metrics_history': train_metrics_history,
                    'val_metrics_history': val_metrics_history,

                    'config': {
                        'use_bbdm': USE_BBDM,
                        'bbdm_model_mean_type': 'epsilon',
                        'bbdm_model_var_type': 'fixed_small',
                        'norm_strategy': NORM_STRATEGY,
                        'sr_factor': _get_sr_factor_from_model(model),
                    'upscale_factor': _get_sr_factor_from_model(model),
                    'patch_size_hr': int(PATCH_SIZE_LR * _get_sr_factor_from_model(model)),
                        'timesteps': None,
                        'beta_schedule': DIFFUSION_BETA_SCHEDULE,
                        'loss_type': loss_type if loss_type is not None else LOSS_TYPE,
                        'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                        'use_pixel_residual': bool(USE_PIXEL_RESIDUAL),
                        'unet_input_residual': _unet_residual_flag(model),
                        'latent_training_phase': getattr(model, 'latent_training_phase', None),
                        # inference prefers model_config.dropout_rate
                        'model_config': {
                            'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                        },
                    }
                }, ckpt_path)
                print(f"saved checkpoint: {ckpt_path}")
        except Exception as e:
            print(f"failed to save checkpoint: {e}")

        # save the model checkpoint (best on the monitored metric)
        if should_update_best_this_epoch and _is_monitor_better(current_monitor_value, best_monitor_value, monitor_mode):
            best_monitor_value = current_monitor_value
            best_epoch = epoch
            patience_counter = 0
            best_model_path = os.path.join(RESULTS_FOLDER, "unet_best_model.pth")
            
            # plain UNet has no diffusion attribute; set the related params to empty
            use_bbdm_flag = False
            mean_t = None
            var_t  = None
            # ==============================
            
            # === get the dataset ...
            train_dataset_obj = train_dataloader.dataset
            while hasattr(train_dataset_obj, 'dataset'):
                train_dataset_obj = train_dataset_obj.dataset

            # === get the sqrt params ===
            g_max = getattr(train_dataset_obj, 'global_max_intensity', 1.0)
            g_min = getattr(train_dataset_obj, 'global_min_intensity', 0.0)
            log_params = getattr(train_dataset_obj, 'global_log_params', {'min_log':0.0,'max_log':1.0,'eps':1e-8})
            global_sqrt_max = float(np.sqrt(g_max))
            global_norm_data = {
                'linear': {
                    'min': float(g_min),
                    'max': float(g_max)
                },
                'log': {
                    'min_log': float(log_params.get('min_log', 0.0)),
                    'max_log': float(log_params.get('max_log', 1.0)),
                    'eps': float(log_params.get('eps', 1e-8))
                },
                'sqrt_unified': {
                    'global_max_intensity': float(g_max),
                    'global_sqrt_max': float(global_sqrt_max)
                }
            }

            model_info = {
                'state_dict': model.state_dict(),
                'epoch': epoch,
                'resume_next_epoch': epoch + 1,
                'checkpoint_kind': 'best',
                'latent_training_phase': getattr(model, 'latent_training_phase', None),
                'val_loss': best_monitor_value, # Note: this is now the monitored metric value
                'monitor_name': monitor_msg,
                'monitor_mode': monitor_mode,
                'batch_size': batch_size,
                'timesteps': None,
                'upscale_factor': getattr(model, 'upscale_factor', CURRENT_STAGE),  # safely get upscale_factor

                # best also carries the history
                'train_losses': train_losses,
                'val_losses': val_losses,
                'test_losses': test_epoch_losses,
                'lr_history': lr_history,

                # best also carries training state for true resume
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict() if scheduler is not None else None,
                'amp_scaler': scaler.state_dict() if scaler is not None else None,

                'use_bbdm': use_bbdm_flag,
                'bbdm_model_mean_type': mean_t,
                'bbdm_model_var_type': var_t,
                'global_norm': global_norm_data,
                'file_log_params': getattr(train_dataset_obj, 'file_log_params', {}),
                'config': {
                    'use_bbdm': use_bbdm_flag,
                    'bbdm_model_mean_type': mean_t,
                    'bbdm_model_var_type': var_t,
                    'norm_strategy': NORM_STRATEGY,
                    'sr_factor': _get_sr_factor_from_model(model),
                    'upscale_factor': _get_sr_factor_from_model(model),
                    'patch_size_hr': int(PATCH_SIZE_LR * _get_sr_factor_from_model(model)),
                    'use_pixel_residual': bool(USE_PIXEL_RESIDUAL),
                    'unet_input_residual': _unet_residual_flag(model),
                    # GaussianDiffusion has no num_timesteps
                    'timesteps': None,
                    'beta_schedule': DIFFUSION_BETA_SCHEDULE,
                    'loss_type': loss_type if loss_type is not None else LOSS_TYPE,
                    'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                    # inference/loading prefers config['model_config']['dropout_rate']
                    'model_config': {
                        'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                    },
                }
            }
            
            torch.save(model_info, best_model_path)
            print(f"best model updated ({monitor_msg}: {best_monitor_value:.6f}) => saved to {best_model_path}")
            # also save a JSON file for easy reading at inference
            try:
                json_path = os.path.join(RESULTS_FOLDER, "global_norm_params.json")
                with open(json_path, 'w') as f:
                    json.dump(global_norm_data, f, indent=4)
            except Exception as e:
                print(f"failed to save JSON: {e}")
        elif not should_update_best_this_epoch:
            # Non-monitoring epoch (RealVal enabled but not evaluated this epoch): the monitored
            # metric (RealVal PSNR) was NOT re-measured, so the early-stopping counter must stay
            # put. Counting patience every epoch while only measuring every REAL_VAL_EVERY epochs
            # would stop training ~REAL_VAL_EVERY times too soon (badly under-trained).
            pass
        else:
            patience_counter += 1
            best_value_for_log = float('inf') if best_monitor_value is None else float(best_monitor_value)
            print(f"val {monitor_msg} did not improve ({current_monitor_value:.6f} >= {best_value_for_log:.6f}). Patience: {patience_counter}/{patience}")

            # early stopping (patience is now counted in monitoring checks, not raw epochs)
            if patience_counter >= patience:
                print(f"\nearly stopping triggered! {monitor_msg} did not improve over {patience} consecutive checks.")
                print(f"best model from epoch {best_epoch}, value: {best_value_for_log:.6f}")
                break

    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    print(f"--- Training Finished ---")
    print(f"Total Training Time: {total_training_time:.2f}s")

    # return the per-term curves (main.py uses them for plotting)
    return train_losses, val_losses, test_epoch_losses, train_metrics_history, val_metrics_history


# ==============================================================================
# EMA helper class (used by train_gan)
# ------------------------------------------------------------------------------
# maintains an exponential moving average of the generator weights, used for validation/saving.
# Real-ESRGAN / BSRGAN / HAT and other GAN-SR SOTA models all use this trick.
# typical effect: PSNR +0.1-0.3 dB, LPIPS -0.005~0.01, more stable convergence.
# ==============================================================================
class _ModelEMA:
    """EMA of model parameters. Tracks only FP32 float params + buffers."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        # deep-copy the model to CPU then back (avoids shared storage), keep eval mode
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        """Pull the latest weights from the training model and do an EMA update."""
        d = self.decay
        msd_src = model.state_dict()
        msd_dst = self.module.state_dict()
        for k, v_dst in msd_dst.items():
            v_src = msd_src.get(k, None)
            if v_src is None:
                continue
            if v_dst.dtype.is_floating_point:
                # EMA: v_dst = d * v_dst + (1 - d) * v_src
                v_dst.mul_(d).add_(v_src.detach(), alpha=1.0 - d)
            else:
                # non-float buffers (e.g. int64 step counter) are copied directly
                v_dst.copy_(v_src)

    def state_dict(self):
        return self.module.state_dict()

    def load_state_dict(self, sd):
        self.module.load_state_dict(sd, strict=False)

    def to(self, device):
        self.module.to(device)
        return self


# ==============================================================================
# train_gan -- GAN adversarial training main loop
# ------------------------------------------------------------------------------
# purpose: use a U-Net PatchGAN discriminator + hinge adversarial loss to break the v4 pure-regression
#       regression-to-the-mean blur trap, so the generator dares to predict high-contrast texture.
#
# usage: main.py --gan (automatically replaces train_model)
# strongly recommended: warm-start from a v4 pure-regression checkpoint (--resume path/to/v4_best.pth).
#
# G / D alternating updates (1:1 by default):
#   1. D step: compute D loss from the current G's detached output + HR, backward+step.
#   2. G step: compute the composite G loss from the G output + D(G output) (L1+VGG+adv+SSIM+DS).
#
# returns a 5-tuple compatible with train_model, so main.py can plug into plot_loss_curves.
# ==============================================================================
def train_gan(
    model, discriminator, train_dataloader, val_dataloader, optimizer_G, optimizer_D,
    num_epochs, device, test_dataloader=None,
    no_perceptual=None, light_perceptual=None, use_amp=False,
    scaler_G=None, scaler_D=None, debug=False,
    start_epoch=1,
    resume_scheduler_state_G=None, resume_scheduler_state_D=None,
    resume_amp_scaler_state_G=None, resume_amp_scaler_state_D=None,
    resume_train_losses=None, resume_val_losses=None, resume_test_losses=None,
    resume_lr_history=None,
    resume_train_metrics_history=None, resume_val_metrics_history=None,
):
    """
    GAN-mode training main loop. Same interface as train_model, returns the same 5-tuple.

    Discriminator state (D optimizer/scheduler/scaler/best_D) is saved in a separate file under
    RESULTS_FOLDER to avoid breaking the backward compatibility of unet_best_model.pth.
    """
    # ===== defaults / flags =====
    if no_perceptual is None:
        no_perceptual = DISABLE_PERCEPTUAL_LOSS
    if light_perceptual is None:
        light_perceptual = USE_LIGHTWEIGHT_PERCEPTUAL
    if use_amp is None:
        use_amp = USE_AUTO_MIXED_PRECISION

    model.to(device)
    discriminator.to(device)
    if hasattr(model, 'diffusion'):
        raise RuntimeError("GAN mode does not support diffusion models; use train_diffusion_model or drop --gan.")

    is_cuda = _is_cuda_device(device)

    # ===== print parameter counts and config =====
    n_G = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_D = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
    print(f"\n===== GAN training config =====")
    print(f"generator (G) parameters: {n_G:,}")
    print(f"discriminator (D) parameters: {n_D:,}")
    print(f"GAN mode: {GAN_MODE}")
    print(f"weights: L1={LAMBDA_L1_GAN}, VGG={LAMBDA_VGG_GAN}, ADV={LAMBDA_ADV}, "
          f"SSIM={LAMBDA_SSIM_GAN}, DS={LAMBDA_DS_GAN}")
    print(f"LR: G={G_LEARNING_RATE}, D={D_LEARNING_RATE}")
    print(f"D update cadence: update G every {GAN_D_UPDATE_EVERY} steps")
    print(f"warmup: no adversarial for the first {GAN_WARMUP_EPOCHS} epochs (pure L1+VGG+SSIM+DS)")
    print("========================\n")

    # ===== capacity hint =====
    # of the three hard requirements (PSNR/SSIM/LPIPS/NIQE all beating bicubic), the hardest is
    # PSNR/SSIM -- these "distortion" metrics scale directly with the model's regression capacity.
    # v4's SwinIR_Lightweight has only ~911K params, leaving a -2.81 dB Top50 PSNR gap vs bicubic;
    # GAN alone improves perceptual loss but cannot fill this capacity gap -- GAN usually
    # lowers PSNR further.
    #
    # so: if Top50 PSNR has not moved toward 25.49 after 20 epochs of GAN warm-start,
    # consider upgrading to a higher-capacity backbone:
    #   - SwinIR_Classical: 11.9M params, the official paper baseline, +2~4 dB PSNR
    #   - HAT_Light: ~20M params, 2023 SOTA, much lower LPIPS
    # this GAN flow still works after switching backbones (just change MODEL_TYPE in config.py + warm-start again).
    if n_G < 2_000_000:
        print(f"generator capacity is small ({n_G/1e6:.2f}M params < 2.0M)")
        print(f"  if Top50 PSNR is still < bicubic (25.49 dB) after 20 GAN epochs,")
        print(f"  strongly consider switching to a SwinIR_Classical (11.9M) or HAT_Light (20M) backbone.")
        print(f"  how: change MODEL_TYPE in config.py, then re-run --gan --resume.\n")

    # ===== AMP scalers =====
    if use_amp and is_cuda:
        if scaler_G is None:
            scaler_G = GradScaler(enabled=(not _AMP_USE_BF16))
        if scaler_D is None:
            scaler_D = GradScaler(enabled=(not _AMP_USE_BF16))
        amp_name = "BF16" if _AMP_USE_BF16 else "FP16"
        print(f"GAN AMP enabled (dtype={amp_name})")

    if resume_amp_scaler_state_G is not None and scaler_G is not None:
        try: scaler_G.load_state_dict(resume_amp_scaler_state_G)
        except Exception as e: print(f"could not restore the G scaler: {e}")
    if resume_amp_scaler_state_D is not None and scaler_D is not None:
        try: scaler_D.load_state_dict(resume_amp_scaler_state_D)
        except Exception as e: print(f"could not restore the D scaler: {e}")

    # ===== EMA generator (recommended, for validation/inference) =====
    ema_G = None
    if GAN_USE_EMA:
        print(f"EMA generator enabled (decay={GAN_EMA_DECAY}, update_every={GAN_EMA_UPDATE_EVERY})")
        print(f"  └─ validation and best-saving use the EMA copy, typically PSNR +0.1~0.3 dB")
        ema_G = _ModelEMA(model, decay=GAN_EMA_DECAY).to(device)

    # ===== GANLoss / schedulers =====
    gan_loss_fn = GANLoss(gan_mode=GAN_MODE).to(device)

    scheduler_G = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_G, 'min',
        patience=int(SCHEDULER_PATIENCE),
        factor=float(SCHEDULER_FACTOR),
        min_lr=float(SCHEDULER_MIN_LR),
    )
    scheduler_D = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_D, 'min',
        patience=int(SCHEDULER_PATIENCE),
        factor=float(SCHEDULER_FACTOR),
        min_lr=float(SCHEDULER_MIN_LR),
    )
    if resume_scheduler_state_G is not None:
        try: scheduler_G.load_state_dict(resume_scheduler_state_G)
        except Exception as e: print(f"could not restore scheduler_G: {e}")
    if resume_scheduler_state_D is not None:
        try: scheduler_D.load_state_dict(resume_scheduler_state_D)
        except Exception as e: print(f"could not restore scheduler_D: {e}")

    # ===== history =====
    train_losses = list(resume_train_losses) if resume_train_losses else []
    val_losses = list(resume_val_losses) if resume_val_losses else []
    test_epoch_losses = list(resume_test_losses) if resume_test_losses else []
    lr_history = list(resume_lr_history) if resume_lr_history else []
    train_metrics_history = dict(resume_train_metrics_history) if isinstance(resume_train_metrics_history, dict) else {}
    val_metrics_history   = dict(resume_val_metrics_history)   if isinstance(resume_val_metrics_history, dict)   else {}

    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    patience = PATIENCE
    max_grad_norm = 5.0
    nan_count = 0
    max_nan_tolerance = int(MAX_CONSECUTIVE_NAN_BATCHES)

    if start_epoch > num_epochs:
        print(f"warning: start_epoch ({start_epoch}) > num_epochs ({num_epochs}); training 10 extra epochs")
        num_epochs = start_epoch + 10

    try:
        total_train_steps = len(train_dataloader)
    except Exception:
        total_train_steps = None

    training_start_time = time.time()
    print(f"--- Starting GAN Training (from epoch {start_epoch} to {num_epochs}) ---")

    for epoch in range(start_epoch, num_epochs + 1):
        epoch_start_time = time.time()
        model.train()
        discriminator.train()

        # warmup: no adversarial for the first N epochs, only L1+VGG+SSIM+DS
        # count relative to start_epoch, otherwise on resume
        # (start_epoch >> GAN_WARMUP_EPOCHS) the warmup would be skipped entirely
        _epochs_since_gan_start = epoch - start_epoch  # 0 means the first GAN epoch
        use_adversarial = (_epochs_since_gan_start >= GAN_WARMUP_EPOCHS)
        effective_lambda_adv = LAMBDA_ADV if use_adversarial else 0.0

        running_g_loss = 0.0
        running_d_loss = 0.0
        valid_batches = 0
        epoch_metrics = {}

        optimizer_G.zero_grad(set_to_none=True)
        optimizer_D.zero_grad(set_to_none=True)

        progress_bar_train = tqdm(train_dataloader,
                                  desc=f"Epoch {epoch}/{num_epochs} [GAN-Train]",
                                  leave=False)
        for batch_idx, batch in enumerate(progress_bar_train):
            # --- get the batch ---
            if isinstance(batch, dict):
                lr_patches = batch.get('lr'); hr_patches = batch.get('hr')
            else:
                lr_patches, hr_patches = batch[:2]
            if lr_patches is None or hr_patches is None:
                continue
            lr_patches = lr_patches.to(device, non_blocking=True)
            hr_patches = hr_patches.to(device, non_blocking=True)

            if (not torch.isfinite(lr_patches).all()) or (not torch.isfinite(hr_patches).all()):
                lr_patches = torch.nan_to_num(lr_patches, nan=-1.0, posinf=1.0, neginf=-1.0).clamp(-1.5, 1.5)
                hr_patches = torch.nan_to_num(hr_patches, nan=-1.0, posinf=1.0, neginf=-1.0).clamp(-1.5, 1.5)
                if (not torch.isfinite(lr_patches).all()) or (not torch.isfinite(hr_patches).all()):
                    continue

            try:
                # ==========================================================
                # (A) update discriminator D -- only after warmup, on the D_UPDATE_EVERY cadence
                # ==========================================================
                d_loss_value = 0.0
                # cadence: GAN_D_UPDATE_EVERY=1 (default) updates D every batch (1:1).
                # if set to 2, D updates every other batch -> intentionally weakens D (for when D is too strong).
                do_d_step = ((batch_idx + 1) % max(1, GAN_D_UPDATE_EVERY) == 0)
                if use_adversarial and do_d_step:
                    with torch.no_grad():
                        # G's output needs no gradient for the D backward
                        if use_amp and is_cuda:
                            with autocast(device_type="cuda", dtype=_AMP_DTYPE, enabled=use_amp):
                                sr_fake_det = model(lr_patches)
                        else:
                            sr_fake_det = model(lr_patches)

                        if sr_fake_det.shape[2:] != hr_patches.shape[2:]:
                            min_h = min(sr_fake_det.shape[2], hr_patches.shape[2])
                            min_w = min(sr_fake_det.shape[3], hr_patches.shape[3])
                            sr_fake_det = sr_fake_det[..., :min_h, :min_w]
                            hr_patches_d = hr_patches[..., :min_h, :min_w]
                        else:
                            hr_patches_d = hr_patches
                        sr_fake_det = sr_fake_det.detach()

                    if use_amp and is_cuda:
                        with autocast(device_type="cuda", dtype=_AMP_DTYPE, enabled=use_amp):
                            d_real = discriminator(hr_patches_d)
                            d_fake = discriminator(sr_fake_det)
                        with autocast(device_type="cuda", enabled=False):
                            d_loss = gan_loss_fn.d_loss(d_real.float(), d_fake.float())
                    else:
                        d_real = discriminator(hr_patches_d)
                        d_fake = discriminator(sr_fake_det)
                        d_loss = gan_loss_fn.d_loss(d_real, d_fake)

                    if not torch.isfinite(d_loss):
                        # D loss exploded; skip this step
                        pass
                    else:
                        optimizer_D.zero_grad(set_to_none=True)
                        if use_amp and is_cuda and scaler_D is not None:
                            scaler_D.scale(d_loss).backward()
                            scaler_D.unscale_(optimizer_D)
                            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=max_grad_norm)
                            # check gradient validity
                            d_grad_ok = all(
                                (p.grad is None) or torch.isfinite(p.grad).all().item()
                                for p in discriminator.parameters()
                            )
                            if d_grad_ok:
                                scaler_D.step(optimizer_D)
                            scaler_D.update()
                        else:
                            d_loss.backward()
                            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=max_grad_norm)
                            optimizer_D.step()
                        d_loss_value = float(d_loss.detach().item())

                # ==========================================================
                # (B) update generator G -- every batch
                # ==========================================================
                if use_amp and is_cuda:
                    with autocast(device_type="cuda", dtype=_AMP_DTYPE, enabled=use_amp):
                        sr_fake = model(lr_patches)
                else:
                    sr_fake = model(lr_patches)

                if not torch.isfinite(sr_fake).all():
                    optimizer_G.zero_grad(set_to_none=True)
                    nan_count += 1
                    if nan_count > max_nan_tolerance:
                        raise ValueError("consecutive NaN: generator output unstable, stopping training")
                    continue

                if sr_fake.shape[2:] != hr_patches.shape[2:]:
                    min_h = min(sr_fake.shape[2], hr_patches.shape[2])
                    min_w = min(sr_fake.shape[3], hr_patches.shape[3])
                    sr_fake = sr_fake[..., :min_h, :min_w]
                    hr_patches_g = hr_patches[..., :min_h, :min_w]
                else:
                    hr_patches_g = hr_patches

                # D(G(x)) -- no adversarial during warmup, pass 0 logits as a placeholder
                if use_adversarial:
                    if use_amp and is_cuda:
                        with autocast(device_type="cuda", dtype=_AMP_DTYPE, enabled=use_amp):
                            fake_logits_for_G = discriminator(sr_fake)
                    else:
                        fake_logits_for_G = discriminator(sr_fake)
                else:
                    fake_logits_for_G = torch.zeros(
                        (sr_fake.size(0), 1, 1, 1), device=device, dtype=sr_fake.dtype
                    )

                # always compute the composite G loss in FP32 to avoid instability
                with autocast(device_type=("cuda" if is_cuda else "cpu"), enabled=False):
                    g_loss, loss_dict = compute_generator_loss(
                        sr_fake.float(), hr_patches_g.float(),
                        fake_logits_for_G.float(),
                        lambda_l1=LAMBDA_L1_GAN,
                        lambda_vgg=LAMBDA_VGG_GAN,
                        lambda_adv=effective_lambda_adv,
                        lambda_ssim=LAMBDA_SSIM_GAN,
                        lambda_ds=LAMBDA_DS_GAN,
                        no_perceptual=no_perceptual,
                        gan_loss_fn=gan_loss_fn,
                    )

                if _find_nonfinite_loss_items(loss_dict):
                    nan_count += 1
                    optimizer_G.zero_grad(set_to_none=True)
                    if nan_count > max_nan_tolerance:
                        raise ValueError("consecutive NaN: G loss unstable, stopping training")
                    continue

                if torch.isnan(g_loss) or torch.isinf(g_loss):
                    nan_count += 1
                    optimizer_G.zero_grad(set_to_none=True)
                    if nan_count > max_nan_tolerance:
                        raise ValueError("consecutive NaN: total G loss, stopping training")
                    continue

                nan_count = 0

                optimizer_G.zero_grad(set_to_none=True)
                if use_amp and is_cuda and scaler_G is not None:
                    scaler_G.scale(g_loss).backward()
                    scaler_G.unscale_(optimizer_G)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                    g_grad_ok = all(
                        (p.grad is None) or torch.isfinite(p.grad).all().item()
                        for p in model.parameters()
                    )
                    if g_grad_ok:
                        scaler_G.step(optimizer_G)
                    scaler_G.update()
                else:
                    g_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                    optimizer_G.step()

                # === EMA update (after the G step) ===
                if ema_G is not None and ((batch_idx + 1) % max(1, GAN_EMA_UPDATE_EVERY) == 0):
                    ema_G.update(model)

                # record
                g_loss_v = float(g_loss.detach().item())
                running_g_loss += g_loss_v
                running_d_loss += d_loss_value
                valid_batches += 1

                # accumulate per-term values
                for k, v in loss_dict.items():
                    epoch_metrics[k] = epoch_metrics.get(k, 0.0) + float(v)
                epoch_metrics['D_loss'] = epoch_metrics.get('D_loss', 0.0) + d_loss_value

                progress_bar_train.set_postfix({
                    'G': f"{g_loss_v:.4f}",
                    'D': f"{d_loss_value:.4f}",
                    'adv': 'on' if use_adversarial else 'off',
                })

            except RuntimeError as e:
                print(f"GAN train step error: {e}")
                try:
                    optimizer_G.zero_grad(set_to_none=True)
                    optimizer_D.zero_grad(set_to_none=True)
                    if scaler_G is not None: scaler_G.update()
                    if scaler_D is not None: scaler_D.update()
                except Exception:
                    pass
                continue

        # ===== epoch summary =====
        if valid_batches > 0:
            avg_g_loss = running_g_loss / valid_batches
            avg_d_loss = running_d_loss / valid_batches
            train_losses.append(avg_g_loss)
            avg_train_metrics = {k: (v / valid_batches) for k, v in epoch_metrics.items()}
            for k, v in avg_train_metrics.items():
                train_metrics_history.setdefault(k, []).append(float(v))
        else:
            avg_g_loss = 1e6
            avg_d_loss = 1e6
            train_losses.append(avg_g_loss)
            for k in list(train_metrics_history.keys()):
                train_metrics_history[k].append(float("nan"))

        # ===== validation: reuse the v4 loss (no adversarial, keeps monitoring stable) =====
        # if EMA is on, validate with the EMA copy (more stable than raw G, PSNR +0.1~0.3 dB)
        eval_model = ema_G.module if ema_G is not None else model
        eval_model.eval()
        model.eval()
        running_val_loss = 0.0
        valid_val_batches = 0
        val_metric_accum = {}
        with torch.no_grad():
            try:
                val_iter = iter(val_dataloader)
            except OSError as e:
                print(f"[warning] val DataLoader failed to start; falling back to nw=0: {e}")
                val_iter = iter(_fallback_single_worker_loader(val_dataloader, shuffle=False))

            for batch in val_iter:
                try:
                    if isinstance(batch, dict):
                        lr_v = batch['lr'].to(device); hr_v = batch['hr'].to(device)
                    else:
                        lr_v, hr_v = batch[0].to(device), batch[1].to(device)

                    if use_amp and is_cuda:
                        with autocast(device_type="cuda", dtype=_AMP_DTYPE, enabled=use_amp):
                            out = eval_model(lr_v)
                            if out.shape[2:] != hr_v.shape[2:]:
                                mh = min(out.shape[2], hr_v.shape[2])
                                mw = min(out.shape[3], hr_v.shape[3])
                                out = out[..., :mh, :mw]; hr_v = hr_v[..., :mh, :mw]
                        with autocast(device_type="cuda", enabled=False):
                            vloss, vdict = _compute_loss_fp32(
                                out, hr_v, loss_type=LOSS_TYPE,
                                no_perceptual=no_perceptual,
                                light_perceptual=light_perceptual,
                            )
                    else:
                        out = eval_model(lr_v)
                        if out.shape[2:] != hr_v.shape[2:]:
                            mh = min(out.shape[2], hr_v.shape[2])
                            mw = min(out.shape[3], hr_v.shape[3])
                            out = out[..., :mh, :mw]; hr_v = hr_v[..., :mh, :mw]
                        vloss, vdict = _compute_loss_fp32(
                            out, hr_v, loss_type=LOSS_TYPE,
                            no_perceptual=no_perceptual,
                            light_perceptual=light_perceptual,
                        )
                    if not (torch.isnan(vloss) or torch.isinf(vloss)):
                        running_val_loss += float(vloss.item())
                        valid_val_batches += 1
                        for k, v in vdict.items():
                            val_metric_accum[k] = val_metric_accum.get(k, 0.0) + float(v)
                except RuntimeError:
                    continue

        if valid_val_batches > 0:
            avg_val_loss = running_val_loss / valid_val_batches
            avg_val_metrics = {k: v / valid_val_batches for k, v in val_metric_accum.items()}
            for k, v in avg_val_metrics.items():
                val_metrics_history.setdefault(k, []).append(float(v))
        else:
            avg_val_loss = float('inf')
            avg_val_metrics = {}

        val_losses.append(avg_val_loss)

        # GAN-specific monitor: L1 + 0.5*VGG composite metric
        # monitor='MAE' would keep best stuck at warmup epoch 1 in the GAN case
        # (GAN deliberately trades a slight MAE rise for perceptual gains, per the Blau-Michaeli theorem).
        # the composite penalizes large MAE regressions and rewards VGG gains, better matching real GAN quality.
        # the 0.5 * VGG weight is empirical (VGG is ~25% smaller than MAE, so the coefficient balances them).
        _mae_val = avg_val_metrics.get('MAE', avg_val_metrics.get('mae',
                   avg_val_metrics.get('Char', avg_val_metrics.get('L1', None))))
        _vgg_val = avg_val_metrics.get('Per', avg_val_metrics.get('perceptual',
                   avg_val_metrics.get('VGG', None)))
        if _mae_val is not None and _vgg_val is not None:
            current_monitor_value = float(_mae_val) + 0.5 * float(_vgg_val)
            monitor_msg = "MAE+0.5*VGG"
        elif _mae_val is not None:
            current_monitor_value = float(_mae_val)
            monitor_msg = "MAE"
        else:
            current_monitor_value = avg_val_loss
            monitor_msg = "Val Total Loss"

        # schedulers (G uses the val monitor; D uses train D_loss, not val)
        if not (torch.isnan(torch.tensor(current_monitor_value)) or torch.isinf(torch.tensor(current_monitor_value))):
            try: scheduler_G.step(current_monitor_value)
            except Exception as e: print(f"[warning] scheduler_G.step failed: {e}")
        if not (torch.isnan(torch.tensor(avg_d_loss)) or torch.isinf(torch.tensor(avg_d_loss))):
            try: scheduler_D.step(avg_d_loss)
            except Exception as e: print(f"[warning] scheduler_D.step failed: {e}")

        current_lr_G = optimizer_G.param_groups[0]['lr']
        current_lr_D = optimizer_D.param_groups[0]['lr']
        lr_history.append(float(current_lr_G))

        epoch_duration = time.time() - epoch_start_time
        print(f"[GAN] Epoch [{epoch}/{num_epochs}] G={avg_g_loss:.4f} D={avg_d_loss:.4f} "
              f"Val({monitor_msg})={current_monitor_value:.4f} "
              f"LR_G={current_lr_G:.2e} LR_D={current_lr_D:.2e} T={epoch_duration:.1f}s "
              f"adv={'on' if use_adversarial else 'OFF'}")
        details = _format_loss_metrics_line(avg_val_metrics)
        if details:
            print(f"       Val Details: {details}")

        # ===== checkpoint (periodic) =====
        try:
            if CHECKPOINT_INTERVAL and (epoch % CHECKPOINT_INTERVAL == 0 or epoch == num_epochs):
                ckpt_path_G = os.path.join(RESULTS_FOLDER, f"gan_generator_ckpt_epoch_{epoch}.pth")
                ckpt_path_D = os.path.join(RESULTS_FOLDER, f"gan_discriminator_ckpt_epoch_{epoch}.pth")
                torch.save({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'resume_next_epoch': epoch + 1,
                    'checkpoint_kind': 'gan_generator',
                    'val_loss': avg_val_loss,
                    'optimizer': optimizer_G.state_dict(),
                    'scheduler': scheduler_G.state_dict(),
                    'amp_scaler': scaler_G.state_dict() if scaler_G is not None else None,
                    'train_losses': train_losses,
                    'val_losses': val_losses,
                    'test_losses': test_epoch_losses,
                    'lr_history': lr_history,
                    'train_metrics_history': train_metrics_history,
                    'val_metrics_history': val_metrics_history,
                    'config': {
                        'gan_mode': GAN_MODE,
                        'lambda_l1': LAMBDA_L1_GAN, 'lambda_vgg': LAMBDA_VGG_GAN,
                        'lambda_adv': LAMBDA_ADV, 'lambda_ssim': LAMBDA_SSIM_GAN,
                        'lambda_ds': LAMBDA_DS_GAN,
                        'sr_factor': _get_sr_factor_from_model(model),
                    'upscale_factor': _get_sr_factor_from_model(model),
                    'patch_size_hr': int(PATCH_SIZE_LR * _get_sr_factor_from_model(model)),
                        'norm_strategy': NORM_STRATEGY,
                    },
                }, ckpt_path_G)
                torch.save({
                    'state_dict': discriminator.state_dict(),
                    'epoch': epoch,
                    'optimizer': optimizer_D.state_dict(),
                    'scheduler': scheduler_D.state_dict(),
                    'amp_scaler': scaler_D.state_dict() if scaler_D is not None else None,
                    'checkpoint_kind': 'gan_discriminator',
                }, ckpt_path_D)
                print(f"GAN checkpoint saved: {ckpt_path_G}")
        except Exception as e:
            print(f"failed to save the GAN checkpoint: {e}")

        # ===== save latest every epoch =====
        # why needed: with MAE as monitor, MAE rises almost monotonically during GAN training,
        # so best stays at epoch 1. Weights from E2 onward live only in GPU memory,
        # lost on Ctrl+C, leaving only the warmup-stage initial model for inference.
        # fix: overwrite gan_generator_latest.pth every epoch so Ctrl+C is always safe.
        try:
            _latest_state = ema_G.state_dict() if ema_G is not None else model.state_dict()
            latest_payload = {
                'state_dict': _latest_state,
                'raw_state_dict': model.state_dict() if ema_G is not None else None,
                'ema_used': ema_G is not None,
                'ema_decay': GAN_EMA_DECAY if ema_G is not None else None,
                'epoch': epoch,
                'resume_next_epoch': epoch + 1,
                'checkpoint_kind': 'gan_generator_latest',
                'val_loss': current_monitor_value,
                'upscale_factor': getattr(model, 'upscale_factor', CURRENT_STAGE),
                'optimizer': optimizer_G.state_dict(),
                'scheduler': scheduler_G.state_dict(),
                'amp_scaler': scaler_G.state_dict() if scaler_G is not None else None,
                'config': {
                    'gan_mode': GAN_MODE,
                    'lambda_l1': LAMBDA_L1_GAN, 'lambda_vgg': LAMBDA_VGG_GAN,
                    'lambda_adv': LAMBDA_ADV, 'lambda_ssim': LAMBDA_SSIM_GAN,
                    'lambda_ds': LAMBDA_DS_GAN,
                    'sr_factor': _get_sr_factor_from_model(model),
                    'upscale_factor': _get_sr_factor_from_model(model),
                    'patch_size_hr': int(PATCH_SIZE_LR * _get_sr_factor_from_model(model)),
                    'norm_strategy': NORM_STRATEGY,
                    'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                    'model_config': {
                        'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                    },
                },
            }
            latest_path = os.path.join(RESULTS_FOLDER, "gan_generator_latest.pth")
            torch.save(latest_payload, latest_path)
            # no longer overwrite the unet_best_model.pth alias -- keep "best" meaning truly best.
            # to evaluate the latest epoch, use gan_generator_latest.pth;
            # to evaluate the best monitor, use unet_best_model.pth (written only by the best branch).
            print(f"  ↳ latest saved (epoch {epoch}) => {latest_path}")
        except Exception as e:
            print(f"  failed to save latest: {e}")

        # ===== Best on monitor =====
        if current_monitor_value < best_val_loss:
            best_val_loss = current_monitor_value
            best_epoch = epoch
            patience_counter = 0

            # inject the normalization buffer (aligned with train_model, inference-compatible)
            # also inject into the EMA copy so the saved EMA state_dict carries these buffers
            train_dataset_obj = train_dataloader.dataset
            while hasattr(train_dataset_obj, 'dataset'):
                train_dataset_obj = train_dataset_obj.dataset
            g_max = getattr(train_dataset_obj, 'global_max_intensity', 1.0)
            g_min = getattr(train_dataset_obj, 'global_min_intensity', 0.0)
            log_params = getattr(train_dataset_obj, 'global_log_params',
                                 {'min_log': 0.0, 'max_log': 1.0, 'eps': 1e-8})
            global_sqrt_max = float(np.sqrt(g_max))
            try:
                if not hasattr(model, 'global_sqrt_max'):
                    model.register_buffer('global_sqrt_max', torch.tensor(global_sqrt_max))
                else:
                    model.global_sqrt_max.fill_(global_sqrt_max)
                if not hasattr(model, 'global_max_intensity'):
                    model.register_buffer('global_max_intensity', torch.tensor(g_max))
                else:
                    model.global_max_intensity.fill_(g_max)
                if ema_G is not None:
                    if not hasattr(ema_G.module, 'global_sqrt_max'):
                        ema_G.module.register_buffer('global_sqrt_max',
                                                     torch.tensor(global_sqrt_max).to(device))
                    else:
                        ema_G.module.global_sqrt_max.fill_(global_sqrt_max)
                    if not hasattr(ema_G.module, 'global_max_intensity'):
                        ema_G.module.register_buffer('global_max_intensity',
                                                     torch.tensor(g_max).to(device))
                    else:
                        ema_G.module.global_max_intensity.fill_(g_max)
            except Exception as e:
                print(f"failed to inject normalization params: {e}")

            global_norm_data = {
                'linear': {'min': float(g_min), 'max': float(g_max)},
                'log': {
                    'min_log': float(log_params.get('min_log', 0.0)),
                    'max_log': float(log_params.get('max_log', 1.0)),
                    'eps': float(log_params.get('eps', 1e-8)),
                },
                'sqrt_unified': {
                    'global_max_intensity': float(g_max),
                    'global_sqrt_max': float(global_sqrt_max),
                },
            }

            # === prefer EMA weights ===
            # following the standard Real-ESRGAN / BSRGAN / HAT practice:
            # the saved "best" checkpoint should be the EMA-averaged weights, not raw G's instantaneous weights.
            # reason: EMA weights consistently give lower LPIPS + higher PSNR (~+0.1-0.3 dB) in validation,
            # directly serving the three hard requirements (PSNR/SSIM/LPIPS all beating bicubic).
            # the inference script (apply_superres_unet.py) just auto-detects and reads the state_dict,
            # without needing to know the weights came from EMA.
            if ema_G is not None:
                _save_state_dict = ema_G.state_dict()
                _ema_flag = True
            else:
                _save_state_dict = model.state_dict()
                _ema_flag = False

            best_g_payload = {
                'state_dict': _save_state_dict,
                'raw_state_dict': model.state_dict() if ema_G is not None else None,  # backup of raw G
                'ema_used': _ema_flag,
                'ema_decay': GAN_EMA_DECAY if _ema_flag else None,
                'epoch': epoch,
                'resume_next_epoch': epoch + 1,
                'checkpoint_kind': 'gan_generator_best',
                'val_loss': best_val_loss,
                'upscale_factor': getattr(model, 'upscale_factor', CURRENT_STAGE),
                'train_losses': train_losses,
                'val_losses': val_losses,
                'test_losses': test_epoch_losses,
                'lr_history': lr_history,
                'optimizer': optimizer_G.state_dict(),
                'scheduler': scheduler_G.state_dict(),
                'amp_scaler': scaler_G.state_dict() if scaler_G is not None else None,
                'global_norm': global_norm_data,
                'config': {
                    'gan_mode': GAN_MODE,
                    'lambda_l1': LAMBDA_L1_GAN, 'lambda_vgg': LAMBDA_VGG_GAN,
                    'lambda_adv': LAMBDA_ADV, 'lambda_ssim': LAMBDA_SSIM_GAN,
                    'lambda_ds': LAMBDA_DS_GAN,
                    'sr_factor': _get_sr_factor_from_model(model),
                    'upscale_factor': _get_sr_factor_from_model(model),
                    'patch_size_hr': int(PATCH_SIZE_LR * _get_sr_factor_from_model(model)),
                    'norm_strategy': NORM_STRATEGY,
                    'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                    'model_config': {
                        'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                    },
                },
            }

            best_g_path = os.path.join(RESULTS_FOLDER, "gan_generator_best.pth")
            torch.save(best_g_payload, best_g_path)
            _ema_tag = "[EMA]" if _ema_flag else "[raw G]"
            print(f"best G saved {_ema_tag} ({monitor_msg}={best_val_loss:.6f}) => {best_g_path}")

            # === compatibility alias: also write to the unet_best_model.pth path ===
            # reason: evaluate_model.py / apply_superres_unet.py / save_and_suggest_next_stage
            # all hardcode reading "unet_best_model.pth". The GAN generator has the same inference interface as SwinIR/UNet
            # (LR 1 channel in, SR 1 channel out), so overwriting this file lets downstream reuse it seamlessly,
            # without changing any inference script.
            alias_path = os.path.join(RESULTS_FOLDER, "unet_best_model.pth")
            try:
                torch.save(best_g_payload, alias_path)
                print(f"  └─ compatibility alias written: {alias_path} (for evaluate_model.py and other downstream scripts)")
            except Exception as e:
                print(f"  └─ failed to write the compatibility alias: {e}")

            try:
                json_path = os.path.join(RESULTS_FOLDER, "global_norm_params.json")
                with open(json_path, 'w') as f:
                    json.dump(global_norm_data, f, indent=4)
            except Exception as e:
                print(f"failed to save JSON: {e}")
        else:
            patience_counter += 1
            print(f"val {monitor_msg} did not improve ({current_monitor_value:.6f} >= {best_val_loss:.6f}), "
                  f"patience: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print(f"\nearly stopping triggered! best epoch={best_epoch}, value={best_val_loss:.6f}")
                break

    total_training_time = time.time() - training_start_time
    print(f"--- GAN Training Finished ---")
    print(f"Total Time: {total_training_time:.2f}s")
    return train_losses, val_losses, test_epoch_losses, train_metrics_history, val_metrics_history


# --- loss-curve plotting function ---
def plot_loss_curves(train_losses, val_losses, test_losses, save_path=None,
                     train_metrics_history=None, val_metrics_history=None):
    """Plots the training, validation, and optionally test loss curves.
       If metrics histories are provided, also plot each component curve."""
    print("plotting the loss curve...")
    try:
        plt.figure(figsize=(10, 6))
        # use an independent epoch x-axis for each curve
        if train_losses is not None and len(train_losses) > 0:
            epochs_train = list(range(1, len(train_losses) + 1))
            plt.plot(epochs_train, train_losses, label='Train', marker='o', markersize=2)
        if val_losses is not None and len(val_losses) > 0:
            epochs_val = list(range(1, len(val_losses) + 1))
            plt.plot(epochs_val, val_losses, label='Val', marker='o', markersize=2)
        if test_losses is not None and len(test_losses) > 0:
            epochs_test = list(range(1, len(test_losses) + 1))
            plt.plot(epochs_test, test_losses, label='Test', marker='o', markersize=2)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training/Validation/Test Loss Curves')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.4)
        
        if save_path:
            save_dir = os.path.dirname(save_path)
            if save_dir and not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)
                print(f"created directory: {save_dir}")
            try:
                plt.savefig(save_path, dpi=200, bbox_inches='tight')
                print(f"loss curve saved to: {save_path}")
            except Exception as e:
                print(f"error saving the loss-curve image: {e}")
                alt_path = os.path.join(os.path.expanduser("~"), "loss_curve.png")
                try:
                    plt.savefig(alt_path, dpi=200, bbox_inches='tight')
                    print(f"loss curve saved to the fallback path: {alt_path}")
                except Exception as e2:
                    print(f"fallback path save also failed: {e2}")
            # save CSV: write row by row up to the max length
            try:
                csv_path = save_path.replace('.png', '.csv')
                max_len = max(len(train_losses or []), len(val_losses or []), len(test_losses or []))
                with open(csv_path, 'w') as f:
                    has_test = test_losses is not None and len(test_losses) > 0
                    header = "epoch,train_loss,val_loss" + (",test_loss" if has_test else "")
                    f.write(header + "\n")
                    for i in range(max_len):
                        tr = f"{train_losses[i]:.6f}" if i < len(train_losses or []) else ""
                        va = f"{val_losses[i]:.6f}" if i < len(val_losses or []) else ""
                        if has_test:
                            te = (f",{test_losses[i]:.6f}" if i < len(test_losses or []) else ",")
                        else:
                            te = ""
                        f.write(f"{i+1},{tr},{va}{te}\n")
                print(f"loss data saved to: {csv_path}")
            except Exception as e:
                print(f"error saving CSV data: {e}")
                alt_csv_path = os.path.join(os.path.expanduser("~"), "loss_data.csv")
                try:
                    max_len = max(len(train_losses or []), len(val_losses or []), len(test_losses or []))
                    with open(alt_csv_path, 'w') as f:
                        has_test = test_losses is not None and len(test_losses) > 0
                        header = "epoch,train_loss,val_loss" + (",test_loss" if has_test else "")
                        f.write(header + "\n")
                        for i in range(max_len):
                            tr = f"{train_losses[i]:.6f}" if i < len(train_losses or []) else ""
                            va = f"{val_losses[i]:.6f}" if i < len(val_losses or []) else ""
                            if has_test:
                                te = (f",{test_losses[i]:.6f}" if i < len(test_losses or []) else ",")
                            else:
                                te = ""
                            f.write(f"{i+1},{tr},{va}{te}\n")
                    print(f"loss data saved to the fallback path: {alt_csv_path}")
                except Exception as e2:
                    print(f"fallback path CSV save also failed: {e2}")
    except Exception as e:
        print(f"error plotting the loss curve: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            plt.close()
        except:
            pass

def train_diffusion_model(
    model, train_dataloader, val_dataloader, optimizer, num_epochs, device, test_dataloader=None,
    loss_type=None, use_mask=False, mask_threshold=0.01, no_perceptual=True, light_perceptual=False,
    use_amp=False, scaler=None, debug=False,
    gradient_accumulation_steps=None,
    monitor_data_stats=True,
    monitor_interval=100,
    global_max_log=None,
    start_epoch=1, resume_scheduler_state=None, resume_amp_scaler_state=None,
    # restore curve/LR history from the checkpoint
    resume_train_losses=None, resume_val_losses=None, resume_test_losses=None, resume_lr_history=None,
    resume_train_metrics_history=None, resume_val_metrics_history=None
):
    """Train the BBDM diffusion model for image super-resolution."""

    if hasattr(model, 'diffusion'):
        model.diffusion.use_bbdm = bool(USE_BBDM)
        print(f"[runtime] model.diffusion.use_bbdm = {model.diffusion.use_bbdm} (from config.USE_BBDM)")

    # use the global config if no loss type is specified
    if loss_type is None:
        loss_type = LOSS_TYPE
    
    model.to(device)

    # --- unify the diffusion-step name (GaussianDiffusion: timesteps; some old code: num_timesteps) ---
    _T = getattr(model.diffusion, 'timesteps', None)
    if _T is None:
        _T = getattr(model.diffusion, 'num_timesteps', None)
    if _T is None:
        raise AttributeError("model.diffusion lacks timesteps/num_timesteps; cannot sample or save timestep info")
    _T = int(_T)

    # === helper: unified loss entry point (supports latent mode) ===
    # latent mode must AE-encode first then feed diffusion, so it must use model.training_losses().
    # pixel mode keeps the original direct model.diffusion.p_losses() path (all kwargs preserved).
    _use_latent = bool(getattr(model, 'latent_enable', False))
    def _calc_loss(lr_, hr_, t_, **extra_kwargs):
        if _use_latent:
            return model.training_losses({'lr': lr_, 'hr': hr_}, t=t_)
        return model.diffusion.p_losses(x_start=hr_, t=t_, lr_cond=lr_, **extra_kwargs)

    # unify gradient-accumulation steps: prefer the function argument, else config
    if gradient_accumulation_steps is None:
        gradient_accumulation_steps = int(GRADIENT_ACCUMULATION_STEPS)
    else:
        gradient_accumulation_steps = int(gradient_accumulation_steps)
    if gradient_accumulation_steps < 1:
        gradient_accumulation_steps = 1

    # check the batch size and give optimization advice
    sample_batch = next(iter(train_dataloader))
    if isinstance(sample_batch, dict):
        batch_size = sample_batch['lr'].shape[0]
    else:
        batch_size = sample_batch[0].shape[0]
    
    print(f"detected batch size: {batch_size}")
    print(f"gradient accumulation enabled, steps: {gradient_accumulation_steps}")
    print(f"effective batch size: {batch_size * gradient_accumulation_steps}")
    
    is_cuda = _is_cuda_device(device)

    if use_amp and scaler is None and is_cuda:
        # BF16 needs no GradScaler (same dynamic range as FP32, no overflow)
        # FP16 still needs GradScaler to prevent underflow
        scaler = GradScaler(enabled=(not _AMP_USE_BF16))
        if _AMP_USE_BF16:
            print("created GradScaler (disabled; BF16 needs no scaling)")
        else:
            print("created GradScaler for mixed-precision training (FP16)")

    # print the acceleration settings
    if use_amp:
        _dtype_name = "BF16" if _AMP_USE_BF16 else "FP16"
        print(f"using automatic mixed precision (AMP, dtype={_dtype_name}); expected to speed up training")
        if _AMP_USE_BF16:
            print("  └─ BF16 dynamic range = FP32; no overflow in forward/backward; no NaN/Inf warnings expected")

    # validate the model output
    runtime_use_bbdm = bool(getattr(getattr(model, 'diffusion', None), 'use_bbdm', False))
    print(f"validating the diffusion model output size... (use_bbdm={runtime_use_bbdm})")
    if isinstance(sample_batch, dict):
        lr_sample = sample_batch['lr'][:1].to(device)
        hr_sample = sample_batch['hr'][:1].to(device)
    else:
        lr_sample, hr_sample = sample_batch[0][:1].to(device), sample_batch[1][:1].to(device)

    model.eval()
    with torch.no_grad():
        t = torch.tensor([500], dtype=torch.long, device=device)
        # latent mode: encode to latent space before validating to avoid channel mismatch
        if _use_latent and hasattr(model, 'latent_autoencoder') and model.latent_autoencoder is not None:
            z_lr_val = model.latent_autoencoder.encode(lr_sample)
            z_hr_val = model.latent_autoencoder.encode(hr_sample)
            val_cond = z_lr_val
            val_start = z_hr_val

            # latent-scale diagnostics: scale std to about 1.0
            z_lr_std = float(z_lr_val.std(unbiased=False).item())
            z_hr_std = float(z_hr_val.std(unbiased=False).item())
            rec_scale = 1.0 / max(z_hr_std, 1e-8)
            print(f"[LatentStats] z_lr std={z_lr_std:.6f}, z_hr std={z_hr_std:.6f}, recommended LATENT_SCALE_FACTOR≈{rec_scale:.4f}")
        else:
            val_cond = lr_sample
            val_start = hr_sample
        noise = torch.randn_like(val_start)
        cond_upscaled = F.interpolate(val_cond, size=val_start.shape[2:], mode='bilinear', align_corners=False)
        x_t = model.diffusion.q_sample(
            x_start=val_start, y=cond_upscaled, t=t, noise=noise
        )
        noise_pred = model.conditioned_unet(x_t, t, lr_cond=val_cond, target_hr_size=val_start.shape[-2:])
    print(f"LR input size: {lr_sample.shape}")
    print(f"HR target size: {hr_sample.shape}")
    if _use_latent:
        print(f"[latent mode] after encoding z_lr: {val_cond.shape}, z_hr: {val_start.shape}")
    print(f"diffusion intermediate state x_t: {x_t.shape}")
    print(f"noise-prediction output: {noise_pred.shape}")
    print("diffusion model output size is correct")

    print("\n=== checking whether the LR condition takes effect ===")
    with torch.no_grad():
        lr_zero_val = torch.zeros_like(val_cond)
        lr_zero_upscaled = F.interpolate(lr_zero_val, size=val_start.shape[2:], mode='bilinear', align_corners=False)
        x_t_zero = model.diffusion.q_sample(
            x_start=val_start, y=lr_zero_upscaled, t=t, noise=noise
        )
        pred_zero = model.conditioned_unet(x_t_zero, t, lr_cond=lr_zero_val, target_hr_size=val_start.shape[-2:])

        pred_real = noise_pred
        l1_diff = F.l1_loss(pred_zero, pred_real).item()
        mse_diff = F.mse_loss(pred_zero, pred_real).item()
        print(f"all-zero LR prediction - mean: {pred_zero.mean().item():.6f}, std: {pred_zero.std().item():.6f}")
        print(f"real LR prediction - mean: {pred_real.mean().item():.6f}, std: {pred_real.std().item():.6f}")
        print(f"difference - L1: {l1_diff:.6f}, MSE: {mse_diff:.6f}")
    print("=" * 50 + "\n")
    # =============================================
    
    # inherit the history curves when resuming, to avoid odd/short curves after a mid-way resume
    train_losses = list(resume_train_losses) if resume_train_losses else []
    val_losses = list(resume_val_losses) if resume_val_losses else []
    test_epoch_losses = list(resume_test_losses) if resume_test_losses else []
    lr_history = list(resume_lr_history) if resume_lr_history else []
    best_val_loss = float('inf')
    
    # early-stopping variables
    patience_counter = 0
    best_epoch = 0
    patience = PATIENCE
    # learning-rate scheduler params (read from config for flexibility)
    scheduler_args = dict(mode='min', patience=int(SCHEDULER_PATIENCE), factor=float(SCHEDULER_FACTOR), min_lr=float(SCHEDULER_MIN_LR))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min',
        patience=int(scheduler_args['patience']),
        factor=float(scheduler_args['factor']),
        min_lr=float(scheduler_args['min_lr'])
    )
    if resume_scheduler_state is not None:
        try:
            scheduler.load_state_dict(resume_scheduler_state)
            print("restored scheduler state (from checkpoint)")
        except Exception as e:
            print(f"could not restore scheduler state: {e}")
    if resume_amp_scaler_state is not None:
        try:
            if scaler is None:
                scaler = GradScaler(enabled=use_amp)
            scaler.load_state_dict(resume_amp_scaler_state)
            print("restored AMP GradScaler state (from checkpoint)")
        except Exception as e:
            print(f"could not restore AMP scaler state: {e}")

    # when resuming mid-way, adjust num_epochs logic or the loop range
    if start_epoch > num_epochs:
        print(f"warning: start epoch ({start_epoch}) exceeds the total ({num_epochs}). Training 10 extra epochs.")
        num_epochs = start_epoch + 10

    # safely get the dataset length (some custom DataLoaders do not support len())
    try:
        total_train_batches = len(train_dataloader)
    except Exception:
        total_train_batches = None

    print(f"\n--- Starting Diffusion Model Training ---")
    if start_epoch > 1:
        print(f"Resuming from epoch {start_epoch}")
        
    training_start_time = time.time()

    # add gradient clipping and NaN detection
    # use a more robust clipping threshold (matching the recommended example)
    max_grad_norm = 1.0
    nan_count = 0
    max_nan_tolerance = int(MAX_CONSECUTIVE_NAN_BATCHES)
    
    # global monitoring counter
    global_step = 0
    
    # training loop
    for epoch in range(start_epoch, num_epochs + 1):
        epoch_start_time = time.time()

        # =================== Train ===================
        model.train()
        running_train_loss = 0.0
        valid_batches = 0
        epoch_metrics = {}
        skipped_optimizer_steps = 0

        # disable the tqdm progress bar entirely; print one short log line every N batches
        # avoids tqdm's \r refresh slowly accumulating memory in VSCode xterm.js
        try:
            from config import TQDM_DISABLE_TRAIN_BAR, TQDM_HEARTBEAT_EVERY_N
        except ImportError:
            TQDM_DISABLE_TRAIN_BAR = True
            TQDM_HEARTBEAT_EVERY_N = 200

        progress_bar_train = tqdm(
            train_dataloader,
            desc=f"Epoch {epoch}/{num_epochs} [Diffusion Train]",
            leave=False,
            mininterval=10.0,
            maxinterval=60.0,
            disable=bool(TQDM_DISABLE_TRAIN_BAR),
        )
        _hb_n = max(1, int(TQDM_HEARTBEAT_EVERY_N))
        _epoch_total_batches = total_train_batches if total_train_batches is not None else None

        # zero the gradients before the loop
        optimizer.zero_grad(set_to_none=True)
        
        for batch_idx, batch in enumerate(progress_bar_train):
            # precompute whether this is the last batch of the iteration (for accumulation boundaries)
            is_last_batch = (total_train_batches is not None and (batch_idx + 1 == total_train_batches))
            try:
                # extract the mask from the batch
                if isinstance(batch, dict):
                    lr_patches = batch['lr'].to(device)
                    hr_patches = batch['hr'].to(device)
                else:
                    lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)
                # =========================================
                
                # 1. forward pass to compute the loss
                if use_amp and is_cuda:
                    with autocast(device_type=("cuda" if is_cuda else "cpu"), dtype=_AMP_DTYPE, enabled=use_amp):
                        b = hr_patches.shape[0]
                        t = torch.randint(0, _T, (b,), device=device).long()
                        loss_dict = _calc_loss(
                            lr_patches, hr_patches, t,
                            loss_type_override=loss_type,
                            current_epoch=epoch, total_epochs=num_epochs,
                            deterministic_eval=False,
                        )
                        # divide the loss by the accumulation steps
                        loss = loss_dict['loss'] / gradient_accumulation_steps
                else:
                    b = hr_patches.shape[0]
                    t = torch.randint(0, _T, (b,), device=device).long()
                    loss_dict = _calc_loss(
                        lr_patches, hr_patches, t,
                        loss_type_override=loss_type,
                        current_epoch=epoch, total_epochs=num_epochs,
                        deterministic_eval=False,
                    )
                    # divide the loss by the accumulation steps
                    loss = loss_dict['loss'] / gradient_accumulation_steps
                
                # accumulate per-term metrics
                for k, v in loss_dict.items():
                    epoch_metrics[k] = epoch_metrics.get(k, 0.0) + v

                # === loss validity check ===
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"warning: loss is NaN or Inf; skipping batch {batch_idx} (zeroing gradients / backing off the scaler)")
                    nan_count += 1
                    optimizer.zero_grad(set_to_none=True)
                    if use_amp and is_cuda and scaler is not None:
                        try: scaler.update()
                        except Exception: pass

                    if nan_count > max_nan_tolerance:
                        print(f"{nan_count} consecutive NaN batches; stopping training")
                        raise ValueError("training unstable: consecutive NaN losses")
                    continue
                else:
                    nan_count = 0

                # 2. backward - gradients accumulate in .grad
                if use_amp and is_cuda:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                # 3. gradient accumulation: update only after N steps or at epoch end
                is_last_batch = (total_train_batches is not None and (batch_idx + 1 == total_train_batches))
                if (batch_idx + 1) % gradient_accumulation_steps == 0 or is_last_batch:
                    
                    if use_amp and is_cuda:
                        # AMP mode: unscale -> clip -> check grad -> step+update or skip
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                        grad_is_valid = True
                        for param in model.parameters():
                            if param.grad is not None:
                                # use .all().item() to get a scalar bool
                                if not torch.isfinite(param.grad).all().item():
                                    grad_is_valid = False
                                    break
                        if grad_is_valid:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            skipped_optimizer_steps += 1
                            # print a little diagnostics to see whether updates are always skipped
                            try:
                                max_abs = 0.0; mean_abs = 0.0; cnt = 0; nonfinite_params = 0
                                for p in model.parameters():
                                    if p.grad is not None:
                                        g = p.grad.detach()
                                        cnt += 1
                                        if not torch.isfinite(g).all().item():
                                            nonfinite_params += 1
                                        max_abs = max(max_abs, float(g.abs().max().item()))
                                        mean_abs += float(g.abs().mean().item())
                                mean_abs = mean_abs / cnt if cnt > 0 else 0.0
                            except Exception:
                                max_abs = mean_abs = nonfinite_params = None
                            print(f"[Warning] gradient has NaN/Inf; skipping the optimizer step (Train Batch {batch_idx}). max_abs={max_abs}, mean_abs={mean_abs}, nonfinite_params={nonfinite_params}")
                            # even when skipping step, call update() to reset the unscale state and adjust the scale factor
                            scaler.update()
                            
                        optimizer.zero_grad(set_to_none=True)
                    else:
                        # FP32 mode: clip -> check grad -> step or skip (relaxed clipping)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                        grad_is_valid = True
                        for param in model.parameters():
                            if param.grad is not None:
                                if not torch.isfinite(param.grad).all().item():
                                    grad_is_valid = False
                                    break
                        try:
                            if grad_is_valid:
                                optimizer.step()
                            else:
                                skipped_optimizer_steps += 1
                                try:
                                    max_abs = 0.0; mean_abs = 0.0; cnt = 0; nonfinite_params = 0
                                    for p in model.parameters():
                                        if p.grad is not None:
                                            g = p.grad.detach()
                                            cnt += 1
                                            if not torch.isfinite(g).all().item():
                                                nonfinite_params += 1
                                            max_abs = max(max_abs, float(g.abs().max().item()))
                                            mean_abs += float(g.abs().mean().item())
                                    mean_abs = mean_abs / cnt if cnt > 0 else 0.0
                                except Exception:
                                    max_abs = mean_abs = nonfinite_params = None
                                print(f"[Warning] gradient has NaN/Inf; skipping the optimizer step (Train Batch {batch_idx}). max_abs={max_abs}, mean_abs={mean_abs}, nonfinite_params={nonfinite_params}")
                        except Exception as e:
                            print(f"[FP32] Optimizer.step failed: {e}")
                        finally:
                            optimizer.zero_grad(set_to_none=True)

                running_train_loss += loss.item()
                valid_batches += 1
                if not bool(TQDM_DISABLE_TRAIN_BAR):
                    progress_bar_train.set_postfix({'Loss': f"{loss.item() * gradient_accumulation_steps:.6f}"})
                else:
                    # tqdm disabled: print a one-line heartbeat every N batches (one new line, no scrollback)
                    if (batch_idx + 1) % _hb_n == 0 or (batch_idx + 1) == _epoch_total_batches:
                        _pct = (batch_idx + 1) / max(1, _epoch_total_batches or 1) * 100.0 if _epoch_total_batches else 0.0
                        _avg_loss = (running_train_loss * gradient_accumulation_steps) / max(1, valid_batches)
                        print(f"  [E{epoch} Train] batch {batch_idx+1}/{_epoch_total_batches or '?'} ({_pct:5.1f}%)  avg_loss={_avg_loss:.6f}", flush=True)

            except RuntimeError as e:
                print(f"training error (RuntimeError): {e}")
                try:
                    if use_amp and is_cuda and scaler is not None:
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                except Exception:
                    pass
                continue

        # compute the average training loss (back to the original scale)
        if valid_batches > 0:
            avg_train_loss = (running_train_loss * gradient_accumulation_steps) / valid_batches
        else:
            print(f"warning: epoch {epoch} had no valid training batch")
            # use a large but finite loss instead of inf
            avg_train_loss = 1e6
        
        train_losses.append(avg_train_loss)

        # periodically save a visualization
        if (epoch % 5 == 0 or epoch == 1) and not hasattr(model, 'diffusion'):
            save_debug_snapshot(model, val_dataloader, epoch, RESULTS_FOLDER, device, NORM_STRATEGY)

        # =================== Validation ===================
        model.eval()
        running_val_loss = 0.0
        valid_val_batches = 0
        
        # initialize the per-term loss accumulators
        val_metric_accum = {}

        # safe length for the validation phase
        try:
            val_iter = iter(val_dataloader)
            progress_bar_val = tqdm(val_iter, desc=f"Epoch {epoch}/{num_epochs} [Val]", leave=False, disable=True)
            val_fallback = False
        except OSError as e:
            print(f"[warning] val DataLoader multiprocessing failed to start: {e}; falling back to num_workers=0 for validation.")
            progress_bar_val = tqdm(iter(_fallback_single_worker_loader(val_dataloader, shuffle=False)),
                                    desc=f"Epoch {epoch}/{num_epochs} [Val][fallback nw=0]", leave=False, disable=True)
            val_fallback = True

        with torch.no_grad():
            for batch_idx, batch in enumerate(progress_bar_val):
                try:
                    if isinstance(batch, dict):
                        lr_patches = batch['lr'].to(device)
                        hr_patches = batch['hr'].to(device)
                    else:
                        lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)

                    b = hr_patches.shape[0]
                    if DIFFUSION_LOSS_EVAL_FIXED_T is None:
                        t_eval = torch.randint(0, _T, (b,), device=device).long()
                    else:
                        fixed_t = int(max(0, min(_T - 1, int(DIFFUSION_LOSS_EVAL_FIXED_T))))
                        t_eval = torch.full((b,), fixed_t, device=device, dtype=torch.long)

                    if use_amp and is_cuda:
                        with autocast(device_type=("cuda" if is_cuda else "cpu"), dtype=_AMP_DTYPE, enabled=use_amp):
                            loss_dict = _calc_loss(
                                lr_patches, hr_patches, t_eval,
                                loss_type_override=loss_type,
                                deterministic_eval=DIFFUSION_LOSS_EVAL_DETERMINISTIC,
                                noise_seed=DIFFUSION_LOSS_EVAL_NOISE_SEED,
                            )
                            loss = loss_dict['loss']
                    else:
                        loss_dict = _calc_loss(
                            lr_patches, hr_patches, t_eval,
                            loss_type_override=loss_type,
                            deterministic_eval=DIFFUSION_LOSS_EVAL_DETERMINISTIC,
                            noise_seed=DIFFUSION_LOSS_EVAL_NOISE_SEED,
                        )
                        loss = loss_dict['loss']

                    if not (torch.isnan(loss) or torch.isinf(loss)):
                        running_val_loss += loss.item()
                        valid_val_batches += 1
                        
                        # accumulate per-term loss
                        for k, v in loss_dict.items():
                            if torch.is_tensor(v):
                                val_metric_accum[k] = val_metric_accum.get(k, 0.0) + float(v.detach().item())
                            else:
                                val_metric_accum[k] = val_metric_accum.get(k, 0.0) + float(v)
                            
                        progress_bar_val.set_postfix({'Loss': f"{loss.item():.6f}"})
                except RuntimeError as e:
                    print(f"validation error: {e}")
                    continue

        # compute the average validation loss
        if valid_val_batches > 0:
            avg_val_loss = running_val_loss / valid_val_batches
            
            # compute per-term averages
            avg_metrics = {k: v / valid_val_batches for k, v in val_metric_accum.items()}
            # print validation details
            details_line = _format_loss_metrics_line(avg_metrics)
            if details_line:
                print(f"Epoch {epoch} Val Details: {details_line}")
            else:
                print(f"Epoch {epoch} Val Details: loss={avg_val_loss:.6f}")
        else:
            print(f"warning: epoch {epoch} had no valid validation batch")
            avg_val_loss = float('inf')
            avg_metrics = {}
        
        val_losses.append(avg_val_loss)

        # =====================================================
        # register the normalization params into the model state_dict
        # =====================================================
        train_dataset_obj = train_dataloader.dataset
        while hasattr(train_dataset_obj, 'dataset'):
            train_dataset_obj = train_dataset_obj.dataset
        
        g_max = getattr(train_dataset_obj, 'global_max_intensity', 1.0)
        g_min = getattr(train_dataset_obj, 'global_min_intensity', 0.0)
        log_params = getattr(train_dataset_obj, 'global_log_params', {'min_log':0.0,'max_log':1.0,'eps':1e-8})
        global_sqrt_max = float(np.sqrt(g_max))

        try:
            # use register_buffer so they count as part of the model
            # plain UNet has no diffusion attribute; register directly on the model
            if not hasattr(model, 'global_sqrt_max'):
                model.register_buffer('global_sqrt_max', torch.tensor(global_sqrt_max))
            else:
                model.global_sqrt_max.fill_(global_sqrt_max)
            
            if not hasattr(model, 'global_max_intensity'):
                model.register_buffer('global_max_intensity', torch.tensor(g_max))
            else:
                model.global_max_intensity.fill_(g_max)
        except Exception as e:
            print(f"failed to inject normalization params: {e}")
        # =====================================================

        # early-stop/scheduler prefer the term closest to reconstruction quality; fall back to total loss if absent.
        monitor_candidates = ['loss', 'loss_pixel', 'loss_ae', 'mae', 'MAE']
        target_metric_name = next((k for k in monitor_candidates if k in avg_metrics), None)

        if target_metric_name is not None:
            current_monitor_value = avg_metrics[target_metric_name]
            monitor_msg = f"{target_metric_name}"
        else:
            current_monitor_value = avg_val_loss
            monitor_msg = "Validation Total Loss"

        # apply the LR scheduler (uses current_monitor_value)
        if scheduler is not None and not (torch.isnan(torch.tensor(current_monitor_value)) or torch.isinf(torch.tensor(current_monitor_value))):
            try:
                scheduler.step(current_monitor_value)
            except Exception as e:
                print(f"[warning] scheduler.step failed: {e}")

        # =================== optional test (one average per epoch) ===================
        avg_test_loss = None
        if test_dataloader is not None:
            test_loss_total = 0.0
            valid_test_batches = 0
            model.eval()
            with torch.no_grad():
                try:
                    test_iter = iter(test_dataloader)
                    progress_bar_test = tqdm(test_iter, desc=f"Epoch {epoch}/{num_epochs} [Test]", leave=False, disable=True)
                except OSError as e:
                    print(f"[warning] test DataLoader multiprocessing failed to start: {e}; falling back to num_workers=0 for testing.")
                    progress_bar_test = tqdm(iter(_fallback_single_worker_loader(test_dataloader, shuffle=False)),
                                             desc=f"Epoch {epoch}/{num_epochs} [Test][fallback nw=0]", leave=False, disable=True)

                for batch in progress_bar_test:
                    try:
                        if isinstance(batch, dict):
                            lr_patches = batch['lr'].to(device)
                            hr_patches = batch['hr'].to(device)
                        else:
                            lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)
                        
                        b = hr_patches.shape[0]
                        if DIFFUSION_LOSS_EVAL_FIXED_T is None:
                            t_eval = torch.randint(0, _T, (b,), device=device).long()
                        else:
                            fixed_t = int(max(0, min(_T - 1, int(DIFFUSION_LOSS_EVAL_FIXED_T))))
                            t_eval = torch.full((b,), fixed_t, device=device, dtype=torch.long)

                        if use_amp and is_cuda:
                            with autocast(device_type=("cuda" if is_cuda else "cpu"), dtype=_AMP_DTYPE, enabled=use_amp):
                                loss_dict = _calc_loss(
                                    lr_patches, hr_patches, t_eval,
                                    loss_type_override=loss_type,
                                    deterministic_eval=DIFFUSION_LOSS_EVAL_DETERMINISTIC,
                                    noise_seed=DIFFUSION_LOSS_EVAL_NOISE_SEED,
                                )
                                loss = loss_dict['loss']
                        else:
                            loss_dict = _calc_loss(
                                lr_patches, hr_patches, t_eval,
                                loss_type_override=loss_type,
                                deterministic_eval=DIFFUSION_LOSS_EVAL_DETERMINISTIC,
                                noise_seed=DIFFUSION_LOSS_EVAL_NOISE_SEED,
                            )
                            loss = loss_dict['loss']
                        
                        if not (torch.isnan(loss) or torch.isinf(loss)):
                            test_loss_total += loss.item()
                            valid_test_batches += 1
                            progress_bar_test.set_postfix({'Loss': f"{loss.item():.6f}"})
                    except RuntimeError as e:
                        print(f"test error: {e}")
                        continue
            if valid_test_batches > 0:
                avg_test_loss = test_loss_total / valid_test_batches
                test_epoch_losses.append(avg_test_loss)
            else:
                test_epoch_losses.append(float('nan'))
                print("warning: no valid test batch this epoch")

        # print this epoch's summary (including test loss)
        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        
        # get the current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        lr_history.append(float(current_lr))

        if avg_test_loss is not None:
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Test Loss: {avg_test_loss:.6f}, LR: {current_lr:.2e}, Time: {epoch_duration:.2f}s")
        else:
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, LR: {current_lr:.2e}, Time: {epoch_duration:.2f}s")
        if skipped_optimizer_steps > 0:
            print(f"[Diag] Epoch {epoch}: skipped the optimizer step {skipped_optimizer_steps} times due to gradient NaN/Inf")

        # === periodic checkpoint saving (Diffusion/BBDM path) ===
        try:
            if CHECKPOINT_INTERVAL and (epoch % CHECKPOINT_INTERVAL == 0 or epoch == num_epochs):
                ckpt_path = os.path.join(RESULTS_FOLDER, f"diffusion_superres_ckpt_epoch_{epoch}.pth")
                runtime_use_bbdm = bool(getattr(getattr(model, 'diffusion', None), 'use_bbdm', False))
                runtime_mean_t = getattr(getattr(model, 'diffusion', None), 'model_mean_type', None)
                runtime_var_t = getattr(getattr(model, 'diffusion', None), 'model_var_type', None)
                torch.save({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'resume_next_epoch': epoch + 1,
                    'checkpoint_kind': 'checkpoint',
                    'latent_training_phase': getattr(model, 'latent_training_phase', None),
                    'val_loss': avg_val_loss, # Keep standard loss here for reference
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict() if scheduler is not None else None,
                    'amp_scaler': scaler.state_dict() if scaler is not None else None,

                    # save history so resuming can plot the full curve
                    'train_losses': train_losses,
                    'val_losses': val_losses,
                    'test_losses': test_epoch_losses,
                    'lr_history': lr_history,

                    'config': {
                        'use_bbdm': runtime_use_bbdm,
                        'bbdm_model_mean_type': runtime_mean_t,
                        'bbdm_model_var_type': runtime_var_t,
                        'norm_strategy': NORM_STRATEGY,
                        'sr_factor': _get_sr_factor_from_model(model),
                    'upscale_factor': _get_sr_factor_from_model(model),
                    'patch_size_hr': int(PATCH_SIZE_LR * _get_sr_factor_from_model(model)),
                        'timesteps': None,
                        'beta_schedule': DIFFUSION_BETA_SCHEDULE,
                        'loss_type': loss_type if loss_type is not None else LOSS_TYPE,
                        'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                        'latent_training_phase': getattr(model, 'latent_training_phase', None),
                        # inference prefers model_config.dropout_rate
                        'model_config': {
                            'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                        },
                    }
                }, ckpt_path)
                print(f"saved checkpoint: {ckpt_path}")
        except Exception as e:
            print(f"failed to save checkpoint: {e}")

        # save the model checkpoint (best on the monitored metric)
        if current_monitor_value < best_val_loss:
            best_val_loss = current_monitor_value  # update to the best value of the monitored metric
            best_epoch = epoch
            patience_counter = 0
            best_model_path = os.path.join(RESULTS_FOLDER, "diffusion_superres_best_model.pth") 
            
            # save the real diffusion config so inference does not misclassify it as non-BBDM
            if hasattr(model, 'diffusion') and model.diffusion is not None:
                use_bbdm_flag = bool(getattr(model.diffusion, 'use_bbdm', False))
                mean_t = getattr(model.diffusion, 'model_mean_type', None)
                var_t  = getattr(model.diffusion, 'model_var_type', None)
            else:
                use_bbdm_flag = False
                mean_t = None
                var_t  = None
            # ==============================
            
            train_dataset_obj = train_dataloader.dataset
            while hasattr(train_dataset_obj, 'dataset'):
                train_dataset_obj = train_dataset_obj.dataset

            # === get the sqrt params ===
            g_max = getattr(train_dataset_obj, 'global_max_intensity', 1.0)
            g_min = getattr(train_dataset_obj, 'global_min_intensity', 0.0)
            log_params = getattr(train_dataset_obj, 'global_log_params', {'min_log':0.0,'max_log':1.0,'eps':1e-8})
            global_sqrt_max = float(np.sqrt(g_max))
            global_norm_data = {
                'linear': {
                    'min': float(g_min),
                    'max': float(g_max)
                },
                'log': {
                    'min_log': float(log_params.get('min_log', 0.0)),
                    'max_log': float(log_params.get('max_log', 1.0)),
                    'eps': float(log_params.get('eps', 1e-8))
                },
                'sqrt_unified': {
                    'global_max_intensity': float(g_max),
                    'global_sqrt_max': float(global_sqrt_max)
                }
            }

            model_info = {
                'state_dict': model.state_dict(),
                'epoch': epoch,
                'resume_next_epoch': epoch + 1,
                'checkpoint_kind': 'best',
                'latent_training_phase': getattr(model, 'latent_training_phase', None),
                'val_loss': best_val_loss, # Note: this is now the monitored metric value
                'batch_size': batch_size,
                'timesteps': _T,
                'upscale_factor': getattr(model, 'upscale_factor', CURRENT_STAGE),  # safely get upscale_factor

                # best also carries the history
                'train_losses': train_losses,
                'val_losses': val_losses,
                'test_losses': test_epoch_losses,
                'lr_history': lr_history,

                # best also carries training state for true resume
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict() if scheduler is not None else None,
                'amp_scaler': scaler.state_dict() if scaler is not None else None,

                'use_bbdm': use_bbdm_flag,
                'bbdm_model_mean_type': mean_t,
                'bbdm_model_var_type': var_t,
                'global_norm': global_norm_data,
                'file_log_params': getattr(train_dataset_obj, 'file_log_params', {}),
                'config': {
                    'use_bbdm': use_bbdm_flag,
                    'bbdm_model_mean_type': mean_t,
                    'bbdm_model_var_type': var_t,
                    'norm_strategy': NORM_STRATEGY,
                    'sr_factor': _get_sr_factor_from_model(model),
                    'upscale_factor': _get_sr_factor_from_model(model),
                    'patch_size_hr': int(PATCH_SIZE_LR * _get_sr_factor_from_model(model)),
                    # GaussianDiffusion has no num_timesteps
                    'timesteps': _T,
                    'beta_schedule': DIFFUSION_BETA_SCHEDULE,
                    'loss_type': loss_type,
                    'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                    # inference/loading prefers config['model_config']['dropout_rate']
                    'model_config': {
                        'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                    },
                }
            }
            
            torch.save(model_info, best_model_path)
            print(f"best model updated ({monitor_msg}: {best_val_loss:.6f}) => saved to {best_model_path}")
            # also save a JSON file for easy reading at inference
            try:
                json_path = os.path.join(RESULTS_FOLDER, "global_norm_params.json")
                with open(json_path, 'w') as f:
                    json.dump(global_norm_data, f, indent=4)
            except Exception as e:
                print(f"failed to save JSON: {e}")
        else:
            patience_counter += 1
            print(f"val {monitor_msg} did not improve ({current_monitor_value:.6f} >= {best_val_loss:.6f}). Patience: {patience_counter}/{patience}")

            # early stopping
            if patience_counter >= patience:
                print(f"\nearly stopping triggered! {monitor_msg} did not improve over {patience} consecutive epochs.")
                print(f"best model from epoch {best_epoch}, value: {best_val_loss:.6f}")
                break

    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    print(f"--- Training Finished ---")
    print(f"Total Training Time: {total_training_time:.2f}s")

    # match main.py: return 5 items (the last two are per-term history, empty dicts as placeholders)
    return train_losses, val_losses, test_epoch_losses, {}, {}
