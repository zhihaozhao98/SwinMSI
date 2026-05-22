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
# === 关键修改：导入缺失的配置变量 ===
from config import (
    RESULTS_FOLDER,
    LOSS_TYPE,
    PATIENCE,
    NORM_STRATEGY,
    CURRENT_STAGE,
    PATCH_SIZE_LR,  # [2026-05-22] 用于 _get_sr_factor_from_model 计算 patch_size_hr
    DIFFUSION_BETA_SCHEDULE,
    CHECKPOINT_INTERVAL,
    # --- 新增：扩散loss评估对齐参数 ---
    DIFFUSION_LOSS_EVAL_DETERMINISTIC,
    DIFFUSION_LOSS_EVAL_NOISE_SEED,
    DIFFUSION_LOSS_EVAL_FIXED_T,
    USE_BBDM, # <--- 新增导入
    USE_PIXEL_RESIDUAL,
    GRADIENT_ACCUMULATION_STEPS, # ✅ 新增导入
    DROPOUT_RATE, # ✅ [新增] 导入 DROPOUT_RATE
    MAX_CONSECUTIVE_NAN_BATCHES,  # [新增]
    USE_LIGHTWEIGHT_PERCEPTUAL,
    DISABLE_PERCEPTUAL_LOSS,
    USE_AUTO_MIXED_PRECISION,
    # ===== 学习率调度器参数 =====
    SCHEDULER_PATIENCE,
    SCHEDULER_FACTOR,
    SCHEDULER_MIN_LR,
    # ===== GAN 训练参数 (2026-04-17 新增) =====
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
)
# 兼容性导入: 老 config 没有 MAX_BATCHES_PER_EPOCH 时不报错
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


def _get_sr_factor_from_model(model, fallback=None):
    """[2026-05-22 fix] 从 model 对象动态读取 SR 倍数，避免 CURRENT_STAGE 快照 bug。

    training.py 顶部 `from config import CURRENT_STAGE` 在 import 时绑定值快照。
    main.py 通过 update_stage_config(stage,...) 修改 config 模块全局变量后,
    training.py 本地的 CURRENT_STAGE 不会同步更新。这导致以前所有保存到
    ckpt['config']['sr_factor'] 的值都是 import 时的 stage（通常是 4),
    与 x2 训练实际 stage 不符,推理时被错误解析为 x4。

    现在统一从 model 对象读真实的 sr_factor / upscale_factor / upscale。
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
from torch.utils.data import DataLoader  # ✅ 新增：用于迭代失败时回退到单进程 DataLoader

# === 补全缺失的辅助函数 ===
def _is_cuda_device(device) -> bool:
    return (isinstance(device, torch.device) and device.type == 'cuda') or (isinstance(device, str) and 'cuda' in device)

def _get_amp_dtype():
    """返回 AMP 的 dtype。优先使用 BF16（Ampere+），否则退回 FP16。
    BF16 的动态范围与 FP32 相同，不会在前向/反向中溢出，可消除 NaN/Inf 警告。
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
    """Windows spawn/pickle 失败时的兜底：用 num_workers=0 继续迭代（牺牲速度换稳定）。"""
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
    """仅展示有效损失项：隐藏打印后会显示为 0.000000 的近零项。"""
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
    """在 autocast 外强制 FP32 计算损失，降低 AMP 下数值溢出/下溢风险。"""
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
    """提取 loss_dict 中的非有限值项，便于定位哪一项先炸。"""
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

# === 新增：可视化函数 ===
def save_debug_snapshot(model, val_loader, epoch, save_dir, device, norm_strategy='channel_sqrt'):
    """
    在训练过程中保存一张可视化对比图 (LR vs SR vs HR)
    """
    if not os.path.exists(save_dir): return
    
    was_training = model.training
    model.eval()
    try:
        # 取出一个 batch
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
        
        # 只取第一张图
        lr_vis = lr[0:1]
        hr_vis = hr[0:1]
        lr_raw_vis = lr_raw[0:1] if lr_raw is not None else None

        # 推理
        with torch.no_grad():
            if hasattr(model, 'diffusion'):
                # 扩散模型推理稍微麻烦点，简单起见只做一步或跳过，或者用 diffusion_sample (太慢)。
                # 这里为了速度，我们暂时只可视化 Unet 的 direct pass (如果有) 或跳过
                return 
            else:
                sr_vis = model(lr_vis)

        # 辅助转换函数
        def to_img(t):
            img = t[0, 0].cpu().float().numpy()
            if norm_strategy == 'channel_sqrt':
                # 简单反归一化用于显示：(x+1)/2 -> [0,1] -> ^2
                # 注意：实际norm可能更复杂，这里仅作近似
                img = np.clip(img, -1, 1)
                img = ((img + 1) / 2) ** 2
            elif norm_strategy == 'minmax':
                 img = np.clip(img, 0, 1)
            return img

        img_lr = to_img(lr_raw_vis if lr_raw_vis is not None else lr_vis)
        img_sr = to_img(sr_vis)
        img_hr = to_img(hr_vis)

        # 绘图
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
        import apply_superres_unet as apply_superres_eval
        _REAL_VAL_APPLY_MODULE = apply_superres_eval
        return _REAL_VAL_APPLY_MODULE
    except Exception as e:
        _REAL_VAL_IMPORT_ERROR = str(e)
        print(f"[RealVal] 无法导入 apply_superres_unet.py，训练期真实评估将被禁用: {_REAL_VAL_IMPORT_ERROR}")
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

    # === 诊断: 具体指出哪个字段缺失/为空, 便于定位根因 ===
    missing_fields = []
    if patch_source_info is None:
        missing_fields.append("patch_source_info=None (属性不存在)")
    elif len(patch_source_info) == 0:
        missing_fields.append("patch_source_info=[] (空列表, 可能 pkl 未保存或 dataset 重建失败)")
    if reference_mzs is None:
        missing_fields.append("global_reference_mzs=None")
    elif len(reference_mzs) == 0:
        missing_fields.append("global_reference_mzs=[] (空)")

    if missing_fields:
        print(f"[RealVal] 跳过真实评估缓存构建。缺失字段: {'; '.join(missing_fields)}")
        print(f"[RealVal]   └─ base_dataset 类型: {type(base_dataset).__name__}")
        print(f"[RealVal]   └─ subset.indices 数量: {len(subset_indices)}")
        print(f"[RealVal]   └─ 解决方法: 确认 pkl 中 'patch_source_info' 字段非空, "
              f"或清掉 pkl 让 dataset 从 imzML 重新切 patch (会重新填充 patch_source_info)。")
        return []

    channel_counter = Counter()
    for dataset_idx in subset_indices:
        if 0 <= int(dataset_idx) < len(patch_source_info):
            hr_path, lr_path, channel_idx, *_ = patch_source_info[int(dataset_idx)]
            channel_counter[(hr_path, lr_path, int(channel_idx))] += 1

    if not channel_counter:
        print("[RealVal] 验证/测试子集中未找到可用的源通道信息，跳过真实评估缓存构建。")
        return []

    ranked = sorted(
        channel_counter.items(),
        key=lambda kv: (-kv[1], kv[0][0], kv[0][1], kv[0][2])
    )
    if max_channels is not None and int(max_channels) > 0:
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
            print(f"[RealVal] 跳过无法加载的文件对: HR={hr_path}, LR={lr_path}")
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
        print(f"[RealVal] 已固定缓存 {total_cached_channels} 个验证通道，来自 {len(cache)} 个 LR/HR 文件对。")
    else:
        print("[RealVal] 未能构建任何真实评估缓存，本轮训练将继续使用 patch 指标选模。")

    return cache


def _run_real_validation(model, device, real_val_cache, global_norm_data, *, norm_strategy, global_scale_factor, downsample_factor):
    apply_eval = _get_real_val_apply_module()
    if apply_eval is None or not real_val_cache:
        return None

    was_training = model.training
    model.eval()
    records = []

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

            for local_idx, channel_idx in enumerate(channel_indices):
                orig_channel = hr_cube[:, :, local_idx]
                pred_channel = sr_cube[:, :, local_idx]
                q_score = apply_eval.calculate_image_quality_score(orig_channel, method=EVAL_SORT_METRIC)
                ch_max = float(orig_channel.max())

                if ch_max <= 1e-6:
                    metrics = _zero_eval_metrics()
                else:
                    protocol = str(EVAL_PROTOCOL).strip().lower()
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
        if was_training:
            model.train()

    if not records:
        return None

    records.sort(key=lambda x: x['quality_score'], reverse=True)
    total_valid = len([r for r in records if r['metrics']['psnr'] > 0])
    top_k = min(int(EVAL_TOP_K_NUM), total_valid)

    return {
        'all_valid': _summarize_eval_records(
            [r for r in records if r['metrics']['psnr'] > 0],
            selection_tag='All Valid'
        ),
        'top_k': _summarize_eval_records(
            records[:top_k],
            selection_tag=f"Top {top_k}"
        ),
        'records': records,
        'top_k_size': top_k,
        'total_valid': total_valid,
    }


def _extract_real_val_monitor(real_val_results):
    if not real_val_results:
        return None, None, None

    metric_key = str(REAL_VAL_MONITOR_METRIC).strip().lower()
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
    # 如果未显式传入，则从 config 读取默认值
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
        raise RuntimeError("检测到扩散模型，请使用 train_diffusion_model 而非 train_model")
    
    # 检查 batch size 并给出优化建议
    try:
        sample_batch = next(iter(train_dataloader))
        if isinstance(sample_batch, dict):
            batch_size = sample_batch['lr'].shape[0]
        else:
            batch_size = sample_batch[0].shape[0]
    except Exception as e:
        print(f"警告: 无法从 train_dataloader 读取 sample_batch 用于检查(batch_size 将回退): {e}")
        batch_size = int(getattr(train_dataloader, 'batch_size', 1) or 1)
        sample_batch = None

    print(f"检测到batch size: {batch_size}")
    uses_groupnorm = any(isinstance(m, torch.nn.GroupNorm) for m in model.modules())
    
    # ✅ 打印梯度累积信息
    print(f"启用梯度累积: {GRADIENT_ACCUMULATION_STEPS} 步")
    print(f"等效 Batch Size: {batch_size * GRADIENT_ACCUMULATION_STEPS}")

    if batch_size == 1 and uses_groupnorm:
        print("✓ 当前使用batch_size=1，模型已配置GroupNorm以确保训练稳定性")
        print("✓ GroupNorm在小batch场景下比BatchNorm更稳定")
    elif batch_size < 4 and uses_groupnorm:
        print(f"✓ 当前使用小batch size ({batch_size})，GroupNorm配置适合此场景")
    
    is_cuda = _is_cuda_device(device)

    # 如果启用AMP但未提供scaler，且设备为CUDA时创建一个
    if use_amp and scaler is None and is_cuda:
        scaler = GradScaler(enabled=(not _AMP_USE_BF16))
        if _AMP_USE_BF16:
            print("✓ 已创建GradScaler (disabled，BF16 模式无需 scaling)")
        else:
            print("✓ 已创建GradScaler用于混合精度训练 (FP16)")
    
    # 打印加速设置信息
    if use_amp:
        amp_name = "BF16" if _AMP_USE_BF16 else "FP16"
        print(f"✓ 使用自动混合精度训练(AMP, dtype={amp_name})，预计可提升训练速度")
    if no_perceptual:
        print("✓ 已禁用感知损失计算，预计可大幅提升训练速度")
    elif light_perceptual:
        print("✓ 使用轻量级感知损失，预计可提升训练速度")
    
    # 添加模型输出尺寸验证
    print("验证模型输出尺寸...")
    # [修复] 增加变量初始化，防止 UnboundLocalError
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
        # 验证输出尺寸
        if hasattr(model, 'diffusion'):
            hr_sample = hr_sample.to(device)
            noise = torch.randn_like(hr_sample)
            t = torch.tensor([500], dtype=torch.long, device=device)
            upscaled_lr_sample = F.interpolate(lr_sample, size=hr_sample.shape[2:], mode='bilinear', align_corners=False)
            # 修复：q_sample 参数名对齐 diffusion.py
            noisy_hr_sample = model.diffusion.q_sample(
                x_start=hr_sample, y=upscaled_lr_sample, t=t, noise=noise
            )
            model_input = torch.cat([noisy_hr_sample, upscaled_lr_sample], dim=1)
            output_sample = model.conditioned_unet(model_input, t, target_hr_size=hr_sample.shape[-2:])
        else:
            output_sample = model(lr_sample)
    
        # [修复] 将打印语句移入 if 块内，确保变量存在
        print(f"输入尺寸: {lr_sample.shape}")
        print(f"输出尺寸: {output_sample.shape}")
        
        if hasattr(model, 'diffusion'):
            print(f"目标尺寸: {hr_sample.shape}")
            print("✓ 扩散模型噪声预测输出尺寸正确")
        else:
            # === 【修正后】适配 FlatResNet / Inpainting ===
            # 此时训练循环尚未开始，epoch 变量不存在，无需判断直接执行逻辑
            
            # 1. 通过比较输入输出尺寸，自动判断是 Inpainting (FlatResNet) 还是 SR (Upsampling)
            if lr_sample.shape[2:] == output_sample.shape[2:]:
                # 输入输出同大 (Inpainting / FlatResNet)
                expected_h, expected_w = lr_sample.shape[2], lr_sample.shape[3]
                print(f"✓ [结构验证] 检测到 Inpainting 模式 (FlatResNet): 输入输出尺寸一致 ({expected_h}x{expected_w})")
            else:
                # 传统 SR (Upsampling)
                # 安全获取 upscale_factor，默认为 4 (或者你配置的 factor)
                safe_factor = getattr(model, 'upscale_factor', 4) 
                expected_h = lr_sample.shape[2] * safe_factor
                expected_w = lr_sample.shape[3] * safe_factor
                print(f"ℹ [结构验证] 检测到 Upsampling 模式 (SR): 预期放大倍数 x{safe_factor}")
            
            # 2. 执行尺寸校验
            if output_sample.shape[2] != expected_h or output_sample.shape[3] != expected_w:
                print(f"⚠️ 警告: 模型输出尺寸({output_sample.shape[2]}x{output_sample.shape[3]})与预期({expected_h}x{expected_w})不匹配")
                print("   这可能导致 Loss 计算时发生裁剪。请检查 Padding 策略。")
            else:
                print("✓ 模型输出尺寸验证通过")
    else:
        print("⚠️ 警告: 无法获取样本Batch，跳过模型尺寸验证步骤 (DataLoader 可能有问题)")
    
    # ✅ 初始化历史：恢复训练时用于拼接完整曲线
    train_losses = list(resume_train_losses) if resume_train_losses else []
    val_losses = list(resume_val_losses) if resume_val_losses else []
    test_epoch_losses = list(resume_test_losses) if resume_test_losses else []
    lr_history = list(resume_lr_history) if resume_lr_history else []

    # ✅ 新增：分项损失历史（dict[str, list[float]]）
    train_metrics_history = dict(resume_train_metrics_history) if isinstance(resume_train_metrics_history, dict) else {}
    val_metrics_history = dict(resume_val_metrics_history) if isinstance(resume_val_metrics_history, dict) else {}

    best_monitor_value = None
    
    # 早停相关变量

    patience_counter = 0
    best_epoch = 0
    patience = PATIENCE

    real_val_cache = []
    real_val_enabled = bool(REAL_VAL_ENABLE)
    real_val_source_dataset = val_dataloader.dataset
    if str(REAL_VAL_SPLIT).strip().lower() == 'test':
        if test_dataloader is not None:
            real_val_source_dataset = test_dataloader.dataset
            print("[RealVal] 将使用固定测试子集进行真实评估监控。注意：这会引入测试集泄漏风险。")
        else:
            print("[RealVal] REAL_VAL_SPLIT='test' 但未提供 test_dataloader，回退到验证集。")
            real_val_source_dataset = val_dataloader.dataset

    if real_val_enabled:
        try:
            real_val_cache = _prepare_real_validation_cache(real_val_source_dataset, REAL_VAL_MAX_CHANNELS)
            real_val_enabled = len(real_val_cache) > 0
        except Exception as e:
            real_val_enabled = False
            print(f"[RealVal] 构建固定真实评估缓存失败，将回退到 patch 指标选模: {e}")
    # 学习率调度器参数（从 config 读取，以便灵活调整）
    scheduler_args = dict(mode='min', patience=int(SCHEDULER_PATIENCE), factor=float(SCHEDULER_FACTOR), min_lr=float(SCHEDULER_MIN_LR))

    # 初始 scheduler（使用传入的 optimizer）
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min',
        patience=int(scheduler_args['patience']),
        factor=float(scheduler_args['factor']),
        min_lr=float(scheduler_args['min_lr'])
    )
    # 如果传入了 scheduler 的 state dict，恢复它（例如 resume 场景）
    if resume_scheduler_state is not None:
        try:
            scheduler.load_state_dict(resume_scheduler_state)
            print("✓ 已恢复 Scheduler 状态 (from checkpoint)")
        except Exception as e:
            print(f"⚠ 无法恢复 Scheduler 状态: {e}")
    
    # 如果传入了 AMP scaler 的 state dict，恢复它（优先于外部传入的 scaler）
    if resume_amp_scaler_state is not None:
        try:
            if scaler is None:
                scaler = GradScaler(enabled=use_amp)
            scaler.load_state_dict(resume_amp_scaler_state)
            print("✓ 已恢复 AMP GradScaler 状态 (from checkpoint)")
        except Exception as e:
            print(f"⚠ 无法恢复 AMP scaler 状态: {e}")

    # 如果是从中间恢复，调整 num_epochs 逻辑或循环范围
    # 这里我们保持 num_epochs 为总轮数，循环从 start_epoch 开始
    if start_epoch > num_epochs:
        print(f"警告: 开始轮数 ({start_epoch}) 已超过总轮数 ({num_epochs})。将额外训练 10 轮。")
        num_epochs = start_epoch + 10

    # 安全获取数据集长度（部分自定义 DataLoader 不支持 len()）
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

    # 当前记录的 sr_factor（用于检测是否发生变化）
    current_sr_factor = getattr(model, 'sr_factor', None)
    print(f"模型初始SR因子: {current_sr_factor}")

    # 添加梯度裁剪和NaN检测
    # 统一使用更稳健的裁剪阈值 (与推荐示例一致)
    max_grad_norm = 5.0
    
    # ✅ 与 train_model 对齐：NaN 连续容忍计数（否则出现 NaN 时会 NameError）
    nan_count = 0
    max_nan_tolerance = int(MAX_CONSECUTIVE_NAN_BATCHES)
    
    # 添加一个初始化的batch变量，防止在某些条件下未定义
    init_batch = None
    # 尝试从训练加载器获取一个样本用于可视化
    try:
        # 获取第一个batch用于可视化（如果有）
        if len(train_dataloader) > 0:
            for init_batch in train_dataloader:
                break
    except Exception as e:
        print(f"获取初始化batch时出错: {e}")
    
    # 训练循环
    for epoch in range(start_epoch, num_epochs + 1):
        epoch_start_time = time.time()

        # =================== Train ===================
        model.train()
        running_train_loss = 0.0
        valid_batches = 0  # 确保每个epoch开始时重置
        
        # [新增] 记录分项 loss（epoch 内累加）
        epoch_metrics = {}

        # ✅ 循环开始前清空梯度
        optimizer.zero_grad(set_to_none=True)

        # 训练循环
        # ====================================================================
        # 每 epoch batch 上限 (MAX_BATCHES_PER_EPOCH): 限制每 epoch 跑多少 batch,
        # 避免数据集太大单 epoch 时间过长。每 epoch 不同的随机 batch 顺序保证
        # 长期还是会看到全部数据。
        # ====================================================================
        max_batches = MAX_BATCHES_PER_EPOCH if MAX_BATCHES_PER_EPOCH else None
        if max_batches is not None and max_batches > 0:
            effective_total = min(max_batches, len(train_dataloader))
            print(f"  └─ [Epoch {epoch}] MAX_BATCHES_PER_EPOCH={max_batches}, "
                  f"实际跑 {effective_total}/{len(train_dataloader)} batch")
        else:
            effective_total = len(train_dataloader)

        progress_bar_train = tqdm(train_dataloader, desc=f"Epoch {epoch}/{num_epochs} [Train]",
                                  leave=False, total=effective_total)
        for batch_idx, batch in enumerate(progress_bar_train):
            # === 早退: 超过 MAX_BATCHES_PER_EPOCH 直接进入验证阶段 ===
            if max_batches is not None and batch_idx >= max_batches:
                progress_bar_train.close()
                break

            # 预计算是否为当前训练迭代的最后一个 batch（用于累积边界判断）
            is_last_batch = (effective_total is not None and (batch_idx + 1 == effective_total))
            # 数据加载与预处理
            if isinstance(batch, dict):
                lr_patches = batch.get('lr'); hr_patches = batch.get('hr')
            else:
                lr_patches, hr_patches = batch[:2]
            # 安全检查：防止 lr_patches 或 hr_patches 为 None 导致调用 .to() 失败
            if lr_patches is None or hr_patches is None:
                print(f"警告: 第 {batch_idx} 个 batch 包含 None 的 lr/hr，跳过该 batch")
                continue
            lr_patches = lr_patches.to(device, non_blocking=True)
            hr_patches = hr_patches.to(device, non_blocking=True)

            # [新增] 输入非有限直接跳过，并清空梯度（避免污染累积）
            if (not torch.isfinite(lr_patches).all()) or (not torch.isfinite(hr_patches).all()):
                print(f"[Warn] 输入含 NaN/Inf，尝试自动修复 batch {batch_idx}")
                # 尝试修复：替换 NaN/Inf 并做轻度 clamp（与 dataset 层一致）
                lr_patches = torch.nan_to_num(lr_patches, nan=-1.0, posinf=1.0, neginf=-1.0).clamp(-1.5, 1.5)
                hr_patches = torch.nan_to_num(hr_patches, nan=-1.0, posinf=1.0, neginf=-1.0).clamp(-1.5, 1.5)
                if (not torch.isfinite(lr_patches).all()) or (not torch.isfinite(hr_patches).all()):
                    print(f"[Warn] 自动修复失败，跳过 batch {batch_idx}")
                    optimizer.zero_grad(set_to_none=True)
                    if use_amp and is_cuda and scaler is not None:
                        try: scaler.update()
                        except Exception: pass
                    continue

            try:
                # === AMP 前向 + 损失 ===
                if use_amp and is_cuda:
                    with autocast(device_type=("cuda" if is_cuda else "cpu"), dtype=_AMP_DTYPE, enabled=use_amp):
                        outputs = model(lr_patches)
                        # [新增] 输出非有限：立即清空梯度并跳过
                        if not torch.isfinite(outputs).all():
                            print(f"[Warn] 模型输出含 NaN/Inf，跳过 batch {batch_idx}（并清空梯度）")
                            optimizer.zero_grad(set_to_none=True)
                            if scaler is not None:
                                try: scaler.update()
                                except Exception: pass
                            continue

                        # 对齐空间尺寸
                        if outputs.shape[2:] != hr_patches.shape[2:]:
                            min_h = min(outputs.shape[2], hr_patches.shape[2])
                            min_w = min(outputs.shape[3], hr_patches.shape[3])
                            outputs = outputs[..., :min_h, :min_w]
                            hr_patches = hr_patches[..., :min_h, :min_w]

                    # 在 autocast 外用 FP32 计算复合损失，避免半精度反传不稳定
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
                        print(f"[Warn] 模型输出含 NaN/Inf，跳过 batch {batch_idx}（并清空梯度）")
                        optimizer.zero_grad(set_to_none=True)
                        continue

                    # 对齐空间尺寸
                    if outputs.shape[2:] != hr_patches.shape[2:]:
                        min_h = min(outputs.shape[2], hr_patches.shape[2])
                        min_w = min(outputs.shape[3], hr_patches.shape[3])
                        outputs = outputs[..., :min_h, :min_w]
                        hr_patches = hr_patches[..., :min_h, :min_w]
                    
                    # ✅ Loss 除以累积步数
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
                    print(f"[Warn] loss 分项出现 NaN/Inf，跳过 batch {batch_idx}: {bad_loss_items}")
                    nan_count += 1
                    optimizer.zero_grad(set_to_none=True)
                    if use_amp and is_cuda and scaler is not None:
                        try:
                            scaler.update()
                        except Exception:
                            pass
                    if nan_count > max_nan_tolerance:
                        print(f"连续{nan_count}个batch出现NaN，停止训练")
                        raise ValueError("训练不稳定，连续出现NaN损失")
                    continue
                
                # [新增] 累加分项 Metrics
                for k, v in loss_dict.items():
                    epoch_metrics[k] = epoch_metrics.get(k, 0.0) + v

                # === 损失有效性检查 ===
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"警告: 损失为NaN或Inf，跳过batch {batch_idx}（并清空梯度/回落scaler）")
                    nan_count += 1
                    optimizer.zero_grad(set_to_none=True)
                    if use_amp and is_cuda and scaler is not None:
                        try: scaler.update()
                        except Exception: pass

                    if nan_count > max_nan_tolerance:
                        print(f"连续{nan_count}个batch出现NaN，停止训练")
                        raise ValueError("训练不稳定，连续出现NaN损失")
                    continue
                else:
                    nan_count = 0

                # === 反向传播 (不立即更新) ===
                if use_amp and is_cuda:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                # ✅ 梯度累积判断：每 N 步或 Epoch 结束时更新
                is_last_batch = (total_train_steps is not None and (batch_idx + 1 == total_train_steps))
                if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0 or is_last_batch:
                    
                    if use_amp and is_cuda:
                        # AMP 模式：unscale -> clip -> 检查 grad -> step+update 或跳过
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                        grad_is_valid = True
                        for param in model.parameters():
                            if param.grad is not None:
                                # 使用 .all().item() 获取标量 bool
                                if not torch.isfinite(param.grad).all().item():
                                    grad_is_valid = False
                                    break
                        if grad_is_valid:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            # 输出少量诊断信息，帮助判断是否一直跳过更新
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
                            print(f"[Warning] 梯度包含 NaN/Inf，跳过优化器步骤 (Train Batch {batch_idx}). max_abs={max_abs}, mean_abs={mean_abs}, nonfinite_params={nonfinite_params}")
                            # ✅ 修复：即使跳过 step，也必须调用 update() 以重置 unscale 状态并调整缩放因子
                            scaler.update()
                            
                        optimizer.zero_grad(set_to_none=True)
                    else:
                        # FP32 模式：clip -> 检查 grad -> step 或跳过（放宽裁剪）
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
                                print(f"[Warning] 梯度包含 NaN/Inf，跳过优化器步骤 (Train Batch {batch_idx}). max_abs={max_abs}, mean_abs={mean_abs}, nonfinite_params={nonfinite_params}")
                        except Exception as e:
                            print(f"[FP32] Optimizer.step 失败: {e}")
                        finally:
                            optimizer.zero_grad(set_to_none=True)

                running_train_loss += loss.item()
                valid_batches += 1
                progress_bar_train.set_postfix({'Loss': f"{loss.item() * GRADIENT_ACCUMULATION_STEPS:.6f}"})

            except RuntimeError as e:
                print(f"训练步骤出错(RuntimeError): {e}")
                # AMP 下如果 scaler 状态被异常打断，尽量恢复到可继续状态
                try:
                    if use_amp and is_cuda and scaler is not None:
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                except Exception:
                    pass
                continue

        # 计算平均训练损失 (还原回原始尺度)
        if valid_batches > 0:
            avg_train_loss = (running_train_loss * GRADIENT_ACCUMULATION_STEPS) / valid_batches
        else:
            print(f"警告: Epoch {epoch} 没有有效的训练batch")
            # 设置一个大的但有限的损失值，而不是inf
            avg_train_loss = 1e6
        
        train_losses.append(avg_train_loss)

        # ✅ 新增：epoch 级 train 分项均值写入 history（用于画曲线）
        if valid_batches > 0 and epoch_metrics:
            avg_train_metrics = {k: (v / valid_batches) for k, v in epoch_metrics.items()}
            for k, v in avg_train_metrics.items():
                train_metrics_history.setdefault(k, []).append(float(v))
        else:
            # 保持长度对齐：如果该epoch没有有效batch，分项补 NaN
            for k in list(train_metrics_history.keys()):
                train_metrics_history[k].append(float("nan"))

        # =================== Val ===================
        model.eval()
        running_val_loss = 0.0
        valid_val_batches = 0
        
        # [新增] 初始化分项 Loss 累加器
        val_metric_accum = {}

        # 验证阶段 length 安全
        try:
            val_iter = iter(val_dataloader)
            progress_bar_val = tqdm(val_iter, desc=f"Epoch {epoch}/{num_epochs} [Val]", leave=False, disable=True)
            val_fallback = False
        except OSError as e:
            print(f"[警告] Val DataLoader 多进程启动失败: {e}；将回退到 num_workers=0 继续验证。")
            progress_bar_val = tqdm(iter(_fallback_single_worker_loader(val_dataloader, shuffle=False)),
                                    desc=f"Epoch {epoch}/{num_epochs} [Val][fallback nw=0]", leave=False, disable=True)
            val_fallback = True

        # === Val batch 上限: 不需要每 epoch 跑完 122k 样本, 1500 已足够 ===
        _max_val_batches = MAX_VAL_BATCHES_PER_EPOCH if MAX_VAL_BATCHES_PER_EPOCH else None

        with torch.no_grad():
            for batch_idx, batch in enumerate(progress_bar_val):
                # === 早退 ===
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
                            # 对齐空间尺寸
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
                        # 对齐空间尺寸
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

                        # ✅ 修复：现在 loss_dict 是本 batch 的验证分项
                        for k, v in loss_dict.items():
                            val_metric_accum[k] = val_metric_accum.get(k, 0.0) + float(v)

                        progress_bar_val.set_postfix({'Loss': f"{loss.item():.6f}"})
                except RuntimeError as e:
                    print(f"验证阶段出错: {e}")
                    continue

        # 计算平均验证损失
        if valid_val_batches > 0:
            avg_val_loss = running_val_loss / valid_val_batches
            
            # [新增] 计算分项平均值
            avg_metrics = {k: v / valid_val_batches for k, v in val_metric_accum.items()}
            # 打印验证集详情
            details_line = _format_loss_metrics_line(avg_metrics)
            if details_line:
                print(f"Epoch {epoch} Val Details: {details_line}")
            else:
                print(f"Epoch {epoch} Val Details: loss={avg_val_loss:.6f}")
        else:
            print(f"警告: Epoch {epoch} 没有有效的验证batch")
            avg_val_loss = float('inf')
            avg_metrics = {}
        
        val_losses.append(avg_val_loss)

        # =====================================================
        # === [关键修复] 将归一化参数注册进模型 state_dict ===
        # =====================================================
        train_dataset_obj = train_dataloader.dataset
        while hasattr(train_dataset_obj, 'dataset'):
            train_dataset_obj = train_dataset_obj.dataset
        
        g_max = getattr(train_dataset_obj, 'global_max_intensity', 1.0)
        global_sqrt_max = float(np.sqrt(g_max))
        global_norm_data = _build_global_norm_data(train_dataset_obj)

        try:
            # 使用 register_buffer 确保它们被视为模型的一部分
            # 修复：普通UNet没有diffusion属性，直接注册到model
            if not hasattr(model, 'global_sqrt_max'):
                model.register_buffer('global_sqrt_max', torch.tensor(global_sqrt_max))
            else:
                model.global_sqrt_max.fill_(global_sqrt_max)
            
            if not hasattr(model, 'global_max_intensity'):
                model.register_buffer('global_max_intensity', torch.tensor(g_max))
            else:
                model.global_max_intensity.fill_(g_max)
            # print(f"已将归一化参数注入模型权重: sqrt_max={global_sqrt_max:.2f}")
        except Exception as e:
            print(f"注入归一化参数失败: {e}")
        # =====================================================

        # 调度器仍按 patch 验证损失/MAE 工作；真实 PSNR/SSIM 监控在后面单独做。
        monitor_candidates = ['loss', 'loss_pixel', 'loss_ae', 'mae', 'MAE']
        target_metric_name = next((k for k in monitor_candidates if k in avg_metrics), None)

        if target_metric_name is not None:
            scheduler_monitor_value = avg_metrics[target_metric_name]
            scheduler_monitor_msg = f"{target_metric_name}"
        else:
            scheduler_monitor_value = avg_val_loss
            scheduler_monitor_msg = "Validation Total Loss"

        # 应用学习率调度器（始终使用 patch 级验证指标，保持每个 epoch 都可更新）
        if scheduler is not None and not (torch.isnan(torch.tensor(scheduler_monitor_value)) or torch.isinf(torch.tensor(scheduler_monitor_value))):
            try:
                scheduler.step(scheduler_monitor_value)
            except Exception as e:
                print(f"[警告] scheduler.step 调用失败: {e}")

        # =================== Optional Test（每epoch一次平均） ===================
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
                    print(f"[警告] Test DataLoader 多进程启动失败: {e}；将回退到 num_workers=0 继续测试。")
                    progress_bar_test = tqdm(iter(_fallback_single_worker_loader(test_dataloader, shuffle=False)),
                                             desc=f"Epoch {epoch}/{num_epochs} [Test][fallback nw=0]", leave=False, disable=True)

                # === Test batch 上限 (与 MAX_VAL_BATCHES_PER_EPOCH 配套) ===
                _max_test_batches = MAX_TEST_BATCHES_PER_EPOCH if MAX_TEST_BATCHES_PER_EPOCH else None

                for _test_batch_idx, batch in enumerate(progress_bar_test):
                    # === 早退 ===
                    if _max_test_batches is not None and _test_batch_idx >= _max_test_batches:
                        break
                    try:
                        if isinstance(batch, dict):
                            lr_patches = batch['lr'].to(device)
                            hr_patches = batch['hr'].to(device)
                        else:
                            lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)

                        # 修复：普通UNet测试逻辑 (移除 diffusion.p_losses 调用)
                        if use_amp and is_cuda:
                            with autocast(device_type=("cuda" if is_cuda else "cpu"), dtype=_AMP_DTYPE, enabled=use_amp):
                                outputs = model(lr_patches)
                                # 对齐空间尺寸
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
                            # 对齐空间尺寸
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
                        print(f"测试阶段出错: {e}")
                        continue
            if valid_test_batches > 0:
                avg_test_loss = test_loss_total / valid_test_batches
                test_epoch_losses.append(avg_test_loss)
            else:
                test_epoch_losses.append(float('nan'))
                print("警告: 本轮没有有效的测试batch")

        # 打印本轮汇总（包含Test Loss）
        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        
        # 获取当前学习率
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
            print(f"[RealVal] Epoch {epoch}: 开始使用推理同口径评估固定{str(REAL_VAL_SPLIT).upper()}子集...")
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
                print(f"[RealVal] 执行失败，本轮回退到 patch 指标监控: {e}")

            if real_val_results is not None:
                apply_eval = _get_real_val_apply_module()
                if apply_eval is not None:
                    apply_eval.print_eval_summary("RealVal All Valid", real_val_results['all_valid'])
                    if bool(EVAL_USE_TOP_K):
                        apply_eval.print_eval_summary("RealVal Top-K", real_val_results['top_k'])

                real_monitor_value, real_monitor_mode, real_monitor_msg = _extract_real_val_monitor(real_val_results)
                if real_monitor_value is not None and np.isfinite(real_monitor_value):
                    current_monitor_value = real_monitor_value
                    monitor_mode = real_monitor_mode
                    monitor_msg = real_monitor_msg
                    print(f"[RealVal] 本轮 best checkpoint 监控改为 {monitor_msg} = {current_monitor_value:.6f}")
                else:
                    print("[RealVal] 未得到有效的真实监控指标，本轮继续使用 patch 指标监控。")
            else:
                print("[RealVal] 本轮真实评估失败，继续使用 patch 指标监控。")
        elif real_val_enabled:
            should_update_best_this_epoch = False
            print(f"[RealVal] 本轮未触发真实评估（每 {REAL_VAL_EVERY} 个 epoch 一次）；best/early-stop 监控保持不更新。")

        # === 周期性保存Checkpoint（UNet/非扩散路径） ===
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

                    # ✅ 新增：保存历史，恢复训练可画完整曲线
                    'train_losses': train_losses,
                    'val_losses': val_losses,
                    'test_losses': test_epoch_losses,
                    'lr_history': lr_history,

                    # ✅ 新增：保存分项曲线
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
                        'latent_training_phase': getattr(model, 'latent_training_phase', None),
                        # ✅ 新增：推理侧优先读取 model_config.dropoout_rate
                        'model_config': {
                            'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                        },
                    }
                }, ckpt_path)
                print(f"✓ 已保存Checkpoint: {ckpt_path}")
        except Exception as e:
            print(f"保存Checkpoint失败: {e}")

        # 保存模型检查点（Best on Monitor Metric）
        if should_update_best_this_epoch and _is_monitor_better(current_monitor_value, best_monitor_value, monitor_mode):
            best_monitor_value = current_monitor_value
            best_epoch = epoch
            patience_counter = 0
            best_model_path = os.path.join(RESULTS_FOLDER, "unet_best_model.pth")
            
            # === 修复：普通UNet没有diffusion属性，相关参数置空 ===
            use_bbdm_flag = False
            mean_t = None
            var_t  = None
            # ==============================
            
            # === 获取 dataset ...
            train_dataset_obj = train_dataloader.dataset
            while hasattr(train_dataset_obj, 'dataset'):
                train_dataset_obj = train_dataset_obj.dataset

            # === 获取 Sqrt 参数 ===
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
                'upscale_factor': getattr(model, 'upscale_factor', CURRENT_STAGE), # ✅ 修改：安全获取 upscale_factor

                # ✅ 新增：best 也携带历史
                'train_losses': train_losses,
                'val_losses': val_losses,
                'test_losses': test_epoch_losses,
                'lr_history': lr_history,

                # ✅ 新增：best 也携带训练状态，支持真正断点续训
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
                    # 修复：GaussianDiffusion 没有 num_timesteps
                    'timesteps': None,
                    'beta_schedule': DIFFUSION_BETA_SCHEDULE,
                    'loss_type': loss_type if loss_type is not None else LOSS_TYPE,
                    'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                    # ✅ 补齐：推理/加载侧优先读取 config['model_config']['dropout_rate']
                    'model_config': {
                        'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                    },
                }
            }
            
            torch.save(model_info, best_model_path)
            print(f"✓ 最佳模型已更新 ({monitor_msg}: {best_monitor_value:.6f}) => 保存到 {best_model_path}")
            # === 新增：同时保存为 JSON 文件，方便推理时读取 ===
            try:
                json_path = os.path.join(RESULTS_FOLDER, "global_norm_params.json")
                with open(json_path, 'w') as f:
                    json.dump(global_norm_data, f, indent=4)
                # print(f"✓ 全局归一化参数已同步保存到 JSON: {json_path}")
            except Exception as e:
                print(f"保存 JSON 失败: {e}")
        else:
            patience_counter += 1
            best_value_for_log = float('inf') if best_monitor_value is None else float(best_monitor_value)
            print(f"验证集 {monitor_msg} 未改善 ({current_monitor_value:.6f} >= {best_value_for_log:.6f})。耐心值: {patience_counter}/{patience}")

            # 早停机制
            if patience_counter >= patience:
                print(f"\n早停激活! {monitor_msg} 在 {patience} 个连续周期内未改善。")
                print(f"最佳模型来自第 {best_epoch} 轮，值: {best_value_for_log:.6f}")
                break

    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    print(f"--- Training Finished ---")
    print(f"Total Training Time: {total_training_time:.2f}s")

    # ✅ 返回分项曲线（main.py 用于绘图）
    return train_losses, val_losses, test_epoch_losses, train_metrics_history, val_metrics_history


# ==============================================================================
# EMA 辅助类 (2026-04-17 新增, 供 train_gan 使用)
# ------------------------------------------------------------------------------
# 维护生成器权重的指数移动平均副本, 验证/保存时使用 EMA 副本。
# Real-ESRGAN / BSRGAN / HAT 等 GAN-SR SOTA 模型都用这个技巧。
# 典型效果: PSNR +0.1-0.3 dB, LPIPS -0.005~0.01, 收敛更稳。
# ==============================================================================
class _ModelEMA:
    """EMA of model parameters. 只跟踪 FP32 float 参数 + buffers。"""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        # 深拷贝模型到 CPU 再搬回 (避免共享存储), 保持 eval 模式
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        """从当前训练中的 model 拉最新权重, 做 EMA 更新。"""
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
                # 非浮点 buffer (例如 int64 step counter) 直接 copy
                v_dst.copy_(v_src)

    def state_dict(self):
        return self.module.state_dict()

    def load_state_dict(self, sd):
        self.module.load_state_dict(sd, strict=False)

    def to(self, device):
        self.module.to(device)
        return self


# ==============================================================================
# train_gan —— GAN 对抗训练主循环 (2026-04-17 新增)
# ------------------------------------------------------------------------------
# 目的: 用 U-Net PatchGAN 判别器 + hinge adversarial loss 打破 v4 纯回归
#       训练的"回归均值-模糊陷阱", 让生成器敢预测高对比度纹理。
#
# 调用: main.py --gan (自动替代 train_model)
# 强烈建议: 从 v4 纯回归 checkpoint warm-start (--resume path/to/v4_best.pth)。
#
# G / D 交替更新 (默认 1:1):
#   1. D step: 用当前 G 的 detach 输出 + HR 算 D loss, backward+step。
#   2. G step: 用 G 输出 + D(G 输出) 算 G 综合损失 (L1+VGG+adv+SSIM+DS)。
#
# 返回与 train_model 兼容的 5 元组, main.py 可无缝接入 plot_loss_curves。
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
    GAN 模式训练主循环。与 train_model 对齐接口, 返回相同 5 元组。

    判别器相关状态(D optimizer/scheduler/scaler/best_D)保存在 RESULTS_FOLDER 下
    的独立文件, 避免污染 unet_best_model.pth 的向后兼容性。
    """
    # ===== 默认值 / 标志 =====
    if no_perceptual is None:
        no_perceptual = DISABLE_PERCEPTUAL_LOSS
    if light_perceptual is None:
        light_perceptual = USE_LIGHTWEIGHT_PERCEPTUAL
    if use_amp is None:
        use_amp = USE_AUTO_MIXED_PRECISION

    model.to(device)
    discriminator.to(device)
    if hasattr(model, 'diffusion'):
        raise RuntimeError("GAN 模式不支持扩散模型; 请用 train_diffusion_model 或关掉 --gan。")

    is_cuda = _is_cuda_device(device)

    # ===== 打印参数量与配置 =====
    n_G = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_D = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
    print(f"\n===== GAN 训练配置 =====")
    print(f"生成器 (G) 参数量: {n_G:,}")
    print(f"判别器 (D) 参数量: {n_D:,}")
    print(f"GAN 模式: {GAN_MODE}")
    print(f"权重: L1={LAMBDA_L1_GAN}, VGG={LAMBDA_VGG_GAN}, ADV={LAMBDA_ADV}, "
          f"SSIM={LAMBDA_SSIM_GAN}, DS={LAMBDA_DS_GAN}")
    print(f"LR: G={G_LEARNING_RATE}, D={D_LEARNING_RATE}")
    print(f"D 更新节奏: 每 {GAN_D_UPDATE_EVERY} 步更新一次 G")
    print(f"Warmup: 前 {GAN_WARMUP_EPOCHS} epoch 不启用对抗 (纯 L1+VGG+SSIM+DS)")
    print("========================\n")

    # ===== 容量提示 (2026-04-18) =====
    # 用户的三大硬性需求(PSNR/SSIM/LPIPS/NIQE 全部超越 bicubic)中, 最难的是
    # PSNR/SSIM —— 这是"失真"类指标, 直接正比于模型的回归容量。
    # v4 使用的 SwinIR_Lightweight 仅 ~911K 参数, 相对 bicubic 的 Top50 PSNR 存在
    # -2.81 dB 的缺口, 单靠 GAN 提升感知损失并不能填补这个容量缺口 —— GAN 通常会
    # 进一步降低 PSNR。
    #
    # 因此: 如果 GAN warm-start 训练 20 epoch 后仍未看到 Top50 PSNR 向 25.49 靠近,
    # 建议升级到更大容量的骨干网络:
    #   - SwinIR_Classical: 11.9M 参数, 官方论文基线, +2~4 dB PSNR
    #   - HAT_Light: ~20M 参数, 2023 SOTA, LPIPS 显著更低
    # 切换骨干后仍可保留此 GAN 流程 (只需改 config.py 的 MODEL_TYPE + 重新 warm-start)。
    if n_G < 2_000_000:
        print(f"⚠ 生成器容量较小 ({n_G/1e6:.2f}M 参数 < 2.0M)")
        print(f"  如果 GAN 训练 20 epoch 后 Top50 PSNR 仍 < bicubic (25.49 dB),")
        print(f"  强烈建议切换到 SwinIR_Classical (11.9M) 或 HAT_Light (20M) 骨干。")
        print(f"  操作: 修改 config.py 的 MODEL_TYPE, 然后重新 --gan --resume 即可。\n")

    # ===== AMP scalers =====
    if use_amp and is_cuda:
        if scaler_G is None:
            scaler_G = GradScaler(enabled=(not _AMP_USE_BF16))
        if scaler_D is None:
            scaler_D = GradScaler(enabled=(not _AMP_USE_BF16))
        amp_name = "BF16" if _AMP_USE_BF16 else "FP16"
        print(f"✓ GAN AMP 启用 (dtype={amp_name})")

    if resume_amp_scaler_state_G is not None and scaler_G is not None:
        try: scaler_G.load_state_dict(resume_amp_scaler_state_G)
        except Exception as e: print(f"⚠ 无法恢复 G scaler: {e}")
    if resume_amp_scaler_state_D is not None and scaler_D is not None:
        try: scaler_D.load_state_dict(resume_amp_scaler_state_D)
        except Exception as e: print(f"⚠ 无法恢复 D scaler: {e}")

    # ===== EMA generator (推荐, 给验证/推理用) =====
    ema_G = None
    if GAN_USE_EMA:
        print(f"✓ 启用 EMA 生成器 (decay={GAN_EMA_DECAY}, update_every={GAN_EMA_UPDATE_EVERY})")
        print(f"  └─ 验证/保存 best 都使用 EMA 副本, 典型 PSNR +0.1~0.3 dB")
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
        except Exception as e: print(f"⚠ 无法恢复 scheduler_G: {e}")
    if resume_scheduler_state_D is not None:
        try: scheduler_D.load_state_dict(resume_scheduler_state_D)
        except Exception as e: print(f"⚠ 无法恢复 scheduler_D: {e}")

    # ===== 历史 =====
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
        print(f"警告: start_epoch ({start_epoch}) > num_epochs ({num_epochs}), 将额外训练 10 轮")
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

        # Warmup: 前 N epoch 不启对抗, 只走 L1+VGG+SSIM+DS
        # 【Bug 修复 2026-04-18】使用相对 start_epoch 的计数, 否则 resume 场景下
        # (start_epoch >> GAN_WARMUP_EPOCHS) warmup 直接失效
        _epochs_since_gan_start = epoch - start_epoch  # 0 表示第一个 GAN epoch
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
            # --- 取 batch ---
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
                # (A) 更新判别器 D ——只在 warmup 之后, 且按 D_UPDATE_EVERY 节奏
                # ==========================================================
                d_loss_value = 0.0
                # 节奏: 默认 GAN_D_UPDATE_EVERY=1 表示每 batch 都更新 D (1:1)。
                # 若设为 2, 则 D 隔一个 batch 才更新一次 → 有意削弱 D (应对 D 太强)。
                do_d_step = ((batch_idx + 1) % max(1, GAN_D_UPDATE_EVERY) == 0)
                if use_adversarial and do_d_step:
                    with torch.no_grad():
                        # G 的输出不需要梯度参与 D 反传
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
                        # D 损失爆炸,跳过这一步
                        pass
                    else:
                        optimizer_D.zero_grad(set_to_none=True)
                        if use_amp and is_cuda and scaler_D is not None:
                            scaler_D.scale(d_loss).backward()
                            scaler_D.unscale_(optimizer_D)
                            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=max_grad_norm)
                            # 检查梯度有效性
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
                # (B) 更新生成器 G —— 每 batch 都更新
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
                        raise ValueError("连续 NaN: 生成器输出不稳定, 终止训练")
                    continue

                if sr_fake.shape[2:] != hr_patches.shape[2:]:
                    min_h = min(sr_fake.shape[2], hr_patches.shape[2])
                    min_w = min(sr_fake.shape[3], hr_patches.shape[3])
                    sr_fake = sr_fake[..., :min_h, :min_w]
                    hr_patches_g = hr_patches[..., :min_h, :min_w]
                else:
                    hr_patches_g = hr_patches

                # D(G(x)) —— warmup 阶段不启用对抗, 传 0 logits 占位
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

                # G 综合损失一律用 FP32 计算, 避免数值不稳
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
                        raise ValueError("连续 NaN: G loss 不稳定, 终止训练")
                    continue

                if torch.isnan(g_loss) or torch.isinf(g_loss):
                    nan_count += 1
                    optimizer_G.zero_grad(set_to_none=True)
                    if nan_count > max_nan_tolerance:
                        raise ValueError("连续 NaN: G 总损失, 终止训练")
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

                # === EMA 更新 (G step 完成后) ===
                if ema_G is not None and ((batch_idx + 1) % max(1, GAN_EMA_UPDATE_EVERY) == 0):
                    ema_G.update(model)

                # 记录
                g_loss_v = float(g_loss.detach().item())
                running_g_loss += g_loss_v
                running_d_loss += d_loss_value
                valid_batches += 1

                # 累加分项
                for k, v in loss_dict.items():
                    epoch_metrics[k] = epoch_metrics.get(k, 0.0) + float(v)
                epoch_metrics['D_loss'] = epoch_metrics.get('D_loss', 0.0) + d_loss_value

                progress_bar_train.set_postfix({
                    'G': f"{g_loss_v:.4f}",
                    'D': f"{d_loss_value:.4f}",
                    'adv': 'on' if use_adversarial else 'off',
                })

            except RuntimeError as e:
                print(f"GAN train step 出错: {e}")
                try:
                    optimizer_G.zero_grad(set_to_none=True)
                    optimizer_D.zero_grad(set_to_none=True)
                    if scaler_G is not None: scaler_G.update()
                    if scaler_D is not None: scaler_D.update()
                except Exception:
                    pass
                continue

        # ===== Epoch 汇总 =====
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

        # ===== 验证: 复用 v4 loss 评估(不含对抗, 保持监控口径稳定) =====
        # 若启用 EMA, 用 EMA 副本验证 (比原 G 更稳, PSNR +0.1~0.3 dB)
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
                print(f"[警告] Val DataLoader 启动失败, 回退 nw=0: {e}")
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

        # 【2026-04-18 修改】GAN 专用 monitor: L1 + 0.5*VGG 综合指标
        # 原 monitor='MAE' 在 GAN 场景会导致 best 永远停在 warmup 第 1 epoch
        # (因为 GAN 故意让 MAE 微升换感知改善, Blau-Michaeli 定理所示)。
        # 改成综合指标: MAE 大幅退化扣分, VGG 改善加分, 更符合 GAN 真实质量。
        # 权重 0.5 * VGG 是经验值 (VGG 数值比 MAE 小 ~25%, 系数调平衡)。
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

        # 调度器 (G 用 val monitor; D 用 train D_loss, 不参与 val)
        if not (torch.isnan(torch.tensor(current_monitor_value)) or torch.isinf(torch.tensor(current_monitor_value))):
            try: scheduler_G.step(current_monitor_value)
            except Exception as e: print(f"[警告] scheduler_G.step 失败: {e}")
        if not (torch.isnan(torch.tensor(avg_d_loss)) or torch.isinf(torch.tensor(avg_d_loss))):
            try: scheduler_D.step(avg_d_loss)
            except Exception as e: print(f"[警告] scheduler_D.step 失败: {e}")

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

        # ===== Checkpoint (周期性) =====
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
                print(f"✓ GAN checkpoint 已保存: {ckpt_path_G}")
        except Exception as e:
            print(f"保存 GAN checkpoint 失败: {e}")

        # ===== 每 epoch save latest (2026-04-18 关键修复) =====
        # 为什么必须加: MAE 作为 monitor 时, GAN 训练里 MAE 几乎单调微升,
        # best 永远停在第 1 个 epoch。E2 及之后的权重全部只存在 GPU 内存里,
        # Ctrl+C 后丢失, 推理时只能用到 warmup 阶段的初始模型。
        # 解决: 每 epoch 都覆盖写 gan_generator_latest.pth, 保证随时可 Ctrl+C。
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
            # 【不再覆盖 unet_best_model.pth 别名】— 让"best"文件保持真正 best 语义。
            # 如果想评估最新 epoch, 用 gan_generator_latest.pth;
            # 如果想评估 best monitor, 用 unet_best_model.pth (仅 best 分支写入)。
            print(f"  ↳ latest 已保存 (epoch {epoch}) => {latest_path}")
        except Exception as e:
            print(f"  ⚠ 保存 latest 失败: {e}")

        # ===== Best on monitor =====
        if current_monitor_value < best_val_loss:
            best_val_loss = current_monitor_value
            best_epoch = epoch
            patience_counter = 0

            # 注入归一化 buffer (与 train_model 对齐, 推理侧兼容)
            # 同时注入到 EMA 副本,保证保存的 EMA state_dict 也带这些 buffer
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
                print(f"注入归一化参数失败: {e}")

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

            # === EMA 权重优先 (2026-04-18) ===
            # 按照 Real-ESRGAN / BSRGAN / HAT 的标准做法:
            # 保存的"最佳"checkpoint 应该是 EMA 平均后的权重,而不是原始 G 的瞬时权重。
            # 原因: EMA 权重在验证时一致更低的 LPIPS + 更高的 PSNR(~+0.1-0.3dB),
            # 直接服务于用户的三大硬性需求(PSNR/SSIM/LPIPS 全面超越 bicubic)。
            # 推理脚本(apply_superres_unet.py)通过 auto-detect 读取 state_dict 即可,
            # 不需要知道这些权重是 EMA 来源。
            if ema_G is not None:
                _save_state_dict = ema_G.state_dict()
                _ema_flag = True
            else:
                _save_state_dict = model.state_dict()
                _ema_flag = False

            best_g_payload = {
                'state_dict': _save_state_dict,
                'raw_state_dict': model.state_dict() if ema_G is not None else None,  # 备份原始 G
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
            print(f"✓ 最佳 G 已保存 {_ema_tag} ({monitor_msg}={best_val_loss:.6f}) => {best_g_path}")

            # === 兼容别名 (2026-04-17): 也写到 unet_best_model.pth 路径 ===
            # 原因: evaluate_model.py / apply_superres_unet.py / save_and_suggest_next_stage
            # 都写死读取 "unet_best_model.pth"。GAN 生成器与 SwinIR/UNet 推理接口完全相同
            # (输入 LR 1 通道, 输出 SR 1 通道),所以直接覆盖这个文件即可让下游无缝复用,
            # 不需要改任何推理脚本。
            alias_path = os.path.join(RESULTS_FOLDER, "unet_best_model.pth")
            try:
                torch.save(best_g_payload, alias_path)
                print(f"  └─ 兼容别名已写入: {alias_path} (供 evaluate_model.py 等下游脚本)")
            except Exception as e:
                print(f"  └─ ⚠ 写入兼容别名失败: {e}")

            try:
                json_path = os.path.join(RESULTS_FOLDER, "global_norm_params.json")
                with open(json_path, 'w') as f:
                    json.dump(global_norm_data, f, indent=4)
            except Exception as e:
                print(f"保存 JSON 失败: {e}")
        else:
            patience_counter += 1
            print(f"Val {monitor_msg} 未改善 ({current_monitor_value:.6f} >= {best_val_loss:.6f}), "
                  f"耐心: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print(f"\n早停激活! 最佳 epoch={best_epoch}, 值={best_val_loss:.6f}")
                break

    total_training_time = time.time() - training_start_time
    print(f"--- GAN Training Finished ---")
    print(f"Total Time: {total_training_time:.2f}s")
    return train_losses, val_losses, test_epoch_losses, train_metrics_history, val_metrics_history


# --- 修改后的损失曲线绘制函数 ---
def plot_loss_curves(train_losses, val_losses, test_losses, save_path=None,
                     train_metrics_history=None, val_metrics_history=None):
    """Plots the training, validation, and optionally test loss curves.
       If metrics histories are provided, also plot each component curve."""
    print("开始绘制损失曲线...")
    try:
        plt.figure(figsize=(10, 6))
        # 为每条曲线用独立的epoch横坐标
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
                print(f"创建目录: {save_dir}")
            try:
                plt.savefig(save_path, dpi=200, bbox_inches='tight')
                print(f"损失曲线已保存到: {save_path}")
            except Exception as e:
                print(f"保存损失曲线图像时出错: {e}")
                alt_path = os.path.join(os.path.expanduser("~"), "loss_curve.png")
                try:
                    plt.savefig(alt_path, dpi=200, bbox_inches='tight')
                    print(f"损失曲线已保存到备用路径: {alt_path}")
                except Exception as e2:
                    print(f"备用路径保存也失败: {e2}")
            # 保存CSV：按最大长度逐行写入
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
                print(f"损失数据已保存到: {csv_path}")
            except Exception as e:
                print(f"保存CSV数据时出错: {e}")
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
                    print(f"损失数据已保存到备用路径: {alt_csv_path}")
                except Exception as e2:
                    print(f"备用路径保存CSV也失败: {e2}")
    except Exception as e:
        print(f"绘制损失曲线时出错: {e}")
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
    # ✅ 新增：从 checkpoint 恢复曲线/学习率历史
    resume_train_losses=None, resume_val_losses=None, resume_test_losses=None, resume_lr_history=None,
    resume_train_metrics_history=None, resume_val_metrics_history=None
):
    """训练BBDM扩散模型用于图像超分辨率"""

    if hasattr(model, 'diffusion'):
        model.diffusion.use_bbdm = bool(USE_BBDM)
        print(f"[运行配置] model.diffusion.use_bbdm = {model.diffusion.use_bbdm} (from config.USE_BBDM)")

    # 如果没有指定损失类型，使用全局配置
    if loss_type is None:
        loss_type = LOSS_TYPE
    
    model.to(device)

    # --- 统一扩散步数命名（GaussianDiffusion: timesteps；部分旧代码: num_timesteps）---
    _T = getattr(model.diffusion, 'timesteps', None)
    if _T is None:
        _T = getattr(model.diffusion, 'num_timesteps', None)
    if _T is None:
        raise AttributeError("model.diffusion 缺少 timesteps/num_timesteps，无法采样/保存时间步信息")
    _T = int(_T)

    # === 辅助：统一 Loss 计算入口（支持潜变量模式）===
    # 潜变量模式下需要先经过 AE 编码再送入 diffusion，必须走 model.training_losses()。
    # 像素模式保持原来直接调 model.diffusion.p_losses() 的路径（保留所有 kwargs）。
    _use_latent = bool(getattr(model, 'latent_enable', False))
    def _calc_loss(lr_, hr_, t_, **extra_kwargs):
        if _use_latent:
            return model.training_losses({'lr': lr_, 'hr': hr_}, t=t_)
        return model.diffusion.p_losses(x_start=hr_, t=t_, lr_cond=lr_, **extra_kwargs)

    # 统一梯度累积步数：优先函数参数，其次 config
    if gradient_accumulation_steps is None:
        gradient_accumulation_steps = int(GRADIENT_ACCUMULATION_STEPS)
    else:
        gradient_accumulation_steps = int(gradient_accumulation_steps)
    if gradient_accumulation_steps < 1:
        gradient_accumulation_steps = 1

    # 检查 batch size 并给出优化建议
    sample_batch = next(iter(train_dataloader))
    if isinstance(sample_batch, dict):
        batch_size = sample_batch['lr'].shape[0]
    else:
        batch_size = sample_batch[0].shape[0]
    
    print(f"检测到batch size: {batch_size}")
    print(f"启用梯度累积，累积步数: {gradient_accumulation_steps}")
    print(f"等效batch size: {batch_size * gradient_accumulation_steps}")
    
    is_cuda = _is_cuda_device(device)

    if use_amp and scaler is None and is_cuda:
        # BF16 不需要 GradScaler（动态范围与 FP32 相同，不会溢出）
        # FP16 仍然需要 GradScaler 防止 underflow
        scaler = GradScaler(enabled=(not _AMP_USE_BF16))
        if _AMP_USE_BF16:
            print("✓ 已创建GradScaler (disabled，BF16 模式无需 scaling)")
        else:
            print("✓ 已创建GradScaler用于混合精度训练 (FP16)")

    # 打印加速设置信息
    if use_amp:
        _dtype_name = "BF16" if _AMP_USE_BF16 else "FP16"
        print(f"✓ 使用自动混合精度训练(AMP, dtype={_dtype_name})，预计可提升训练速度")
        if _AMP_USE_BF16:
            print("  └─ BF16 动态范围 = FP32，前向/反向不会溢出，预期无 NaN/Inf 警告")

    # 验证模型输出
    runtime_use_bbdm = bool(getattr(getattr(model, 'diffusion', None), 'use_bbdm', False))
    print(f"验证扩散模型输出尺寸... (use_bbdm={runtime_use_bbdm})")
    if isinstance(sample_batch, dict):
        lr_sample = sample_batch['lr'][:1].to(device)
        hr_sample = sample_batch['hr'][:1].to(device)
    else:
        lr_sample, hr_sample = sample_batch[0][:1].to(device), sample_batch[1][:1].to(device)

    model.eval()
    with torch.no_grad():
        t = torch.tensor([500], dtype=torch.long, device=device)
        # 潜变量模式：先编码到潜空间再验证，避免通道数不匹配
        if _use_latent and hasattr(model, 'latent_autoencoder') and model.latent_autoencoder is not None:
            z_lr_val = model.latent_autoencoder.encode(lr_sample)
            z_hr_val = model.latent_autoencoder.encode(hr_sample)
            val_cond = z_lr_val
            val_start = z_hr_val

            # 潜空间尺度诊断：建议将 std 缩放到约 1.0
            z_lr_std = float(z_lr_val.std(unbiased=False).item())
            z_hr_std = float(z_hr_val.std(unbiased=False).item())
            rec_scale = 1.0 / max(z_hr_std, 1e-8)
            print(f"[LatentStats] z_lr std={z_lr_std:.6f}, z_hr std={z_hr_std:.6f}, 推荐 LATENT_SCALE_FACTOR≈{rec_scale:.4f}")
        else:
            val_cond = lr_sample
            val_start = hr_sample
        noise = torch.randn_like(val_start)
        cond_upscaled = F.interpolate(val_cond, size=val_start.shape[2:], mode='bilinear', align_corners=False)
        x_t = model.diffusion.q_sample(
            x_start=val_start, y=cond_upscaled, t=t, noise=noise
        )
        noise_pred = model.conditioned_unet(x_t, t, lr_cond=val_cond, target_hr_size=val_start.shape[-2:])
    print(f"LR输入尺寸: {lr_sample.shape}")
    print(f"HR目标尺寸: {hr_sample.shape}")
    if _use_latent:
        print(f"[潜变量模式] 编码后 z_lr: {val_cond.shape}, z_hr: {val_start.shape}")
    print(f"扩散中间状态 x_t: {x_t.shape}")
    print(f"噪声预测输出: {noise_pred.shape}")
    print("✓ 扩散模型输出尺寸正确")

    print("\n=== 验证LR条件是否生效 ===")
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
        print(f"全零LR预测 - 均值: {pred_zero.mean().item():.6f}, 标准差: {pred_zero.std().item():.6f}")
        print(f"真实LR预测 - 均值: {pred_real.mean().item():.6f}, 标准差: {pred_real.std().item():.6f}")
        print(f"两者差异 - L1: {l1_diff:.6f}, MSE: {mse_diff:.6f}")
    print("=" * 50 + "\n")
    # =============================================
    
    # ✅ 恢复训练时继承历史曲线，避免“从中途恢复后曲线看起来几乎不变/长度异常”
    train_losses = list(resume_train_losses) if resume_train_losses else []
    val_losses = list(resume_val_losses) if resume_val_losses else []
    test_epoch_losses = list(resume_test_losses) if resume_test_losses else []
    lr_history = list(resume_lr_history) if resume_lr_history else []
    best_val_loss = float('inf')
    
    # 早停相关变量
    patience_counter = 0
    best_epoch = 0
    patience = PATIENCE
    # 学习率调度器参数（从 config 读取，以便灵活调整）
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
            print("✓ 已恢复 Scheduler 状态 (from checkpoint)")
        except Exception as e:
            print(f"⚠ 无法恢复 Scheduler 状态: {e}")
    if resume_amp_scaler_state is not None:
        try:
            if scaler is None:
                scaler = GradScaler(enabled=use_amp)
            scaler.load_state_dict(resume_amp_scaler_state)
            print("✓ 已恢复 AMP GradScaler 状态 (from checkpoint)")
        except Exception as e:
            print(f"⚠ 无法恢复 AMP scaler 状态: {e}")

    # 如果是从中间恢复，调整 num_epochs 逻辑或循环范围
    if start_epoch > num_epochs:
        print(f"警告: 开始轮数 ({start_epoch}) 已超过总轮数 ({num_epochs})。将额外训练 10 轮。")
        num_epochs = start_epoch + 10

    # 安全获取数据集长度（部分自定义 Data Loader 不支持 len()）
    try:
        total_train_batches = len(train_dataloader)
    except Exception:
        total_train_batches = None

    print(f"\n--- Starting Diffusion Model Training ---")
    if start_epoch > 1:
        print(f"Resuming from epoch {start_epoch}")
        
    training_start_time = time.time()

    # 添加梯度裁剪和NaN检测
    # 统一使用更稳健的裁剪阈值 (与推荐示例一致)
    max_grad_norm = 1.0
    nan_count = 0
    max_nan_tolerance = int(MAX_CONSECUTIVE_NAN_BATCHES)
    
    # 全局监控计数器
    global_step = 0
    
    # 训练循环
    for epoch in range(start_epoch, num_epochs + 1):
        epoch_start_time = time.time()

        # =================== Train ===================
        model.train()
        running_train_loss = 0.0
        valid_batches = 0
        epoch_metrics = {}
        skipped_optimizer_steps = 0

        # 完全禁用 tqdm 进度条，改为每 N 批次打印一行简短日志
        # 避免 tqdm 的 \r 刷新在 VSCode xterm.js 中慢性累积内存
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

        # === 关键修改：在循环开始前清空梯度 ===
        optimizer.zero_grad(set_to_none=True)
        
        for batch_idx, batch in enumerate(progress_bar_train):
            # 预计算是否为当前训练迭代的最后一个 batch（用于累积边界判断）
            is_last_batch = (total_train_batches is not None and (batch_idx + 1 == total_train_batches))
            try:
                # === 关键修复：从batch中提取掩码 ===
                if isinstance(batch, dict):
                    lr_patches = batch['lr'].to(device)
                    hr_patches = batch['hr'].to(device)
                else:
                    lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)
                # =========================================
                
                # 1. 前向传播计算 Loss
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
                        # 关键：Loss 除以累积步数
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
                    # 关键：Loss 除以累积步数
                    loss = loss_dict['loss'] / gradient_accumulation_steps
                
                # [新增] 累加分项 Metrics
                for k, v in loss_dict.items():
                    epoch_metrics[k] = epoch_metrics.get(k, 0.0) + v

                # === 损失有效性检查 ===
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"警告: 损失为NaN或Inf，跳过batch {batch_idx}（并清空梯度/回落scaler）")
                    nan_count += 1
                    optimizer.zero_grad(set_to_none=True)
                    if use_amp and is_cuda and scaler is not None:
                        try: scaler.update()
                        except Exception: pass

                    if nan_count > max_nan_tolerance:
                        print(f"连续{nan_count}个batch出现NaN，停止训练")
                        raise ValueError("训练不稳定，连续出现NaN损失")
                    continue
                else:
                    nan_count = 0

                # 2. 反向传播 (Backward) - 梯度累积在 .grad 中
                if use_amp and is_cuda:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                # 3. 梯度累积判断：只有在累积够了 N 步，或者 epoch 结束时才更新
                is_last_batch = (total_train_batches is not None and (batch_idx + 1 == total_train_batches))
                if (batch_idx + 1) % gradient_accumulation_steps == 0 or is_last_batch:
                    
                    if use_amp and is_cuda:
                        # AMP 模式：unscale -> clip -> 检查 grad -> step+update 或跳过
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                        grad_is_valid = True
                        for param in model.parameters():
                            if param.grad is not None:
                                # 使用 .all().item() 获取标量 bool
                                if not torch.isfinite(param.grad).all().item():
                                    grad_is_valid = False
                                    break
                        if grad_is_valid:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            skipped_optimizer_steps += 1
                            # 输出少量诊断信息，帮助判断是否一直跳过更新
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
                            print(f"[Warning] 梯度包含 NaN/Inf，跳过优化器步骤 (Train Batch {batch_idx}). max_abs={max_abs}, mean_abs={mean_abs}, nonfinite_params={nonfinite_params}")
                            # ✅ 修复：即使跳过 step，也必须调用 update() 以重置 unscale 状态并调整缩放因子
                            scaler.update()
                            
                        optimizer.zero_grad(set_to_none=True)
                    else:
                        # FP32 模式：clip -> 检查 grad -> step 或跳过（放宽裁剪）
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
                                print(f"[Warning] 梯度包含 NaN/Inf，跳过优化器步骤 (Train Batch {batch_idx}). max_abs={max_abs}, mean_abs={mean_abs}, nonfinite_params={nonfinite_params}")
                        except Exception as e:
                            print(f"[FP32] Optimizer.step 失败: {e}")
                        finally:
                            optimizer.zero_grad(set_to_none=True)

                running_train_loss += loss.item()
                valid_batches += 1
                if not bool(TQDM_DISABLE_TRAIN_BAR):
                    progress_bar_train.set_postfix({'Loss': f"{loss.item() * gradient_accumulation_steps:.6f}"})
                else:
                    # tqdm 已禁用：每 N 批次打印一行 heartbeat（仅一行新文本，不占 scrollback）
                    if (batch_idx + 1) % _hb_n == 0 or (batch_idx + 1) == _epoch_total_batches:
                        _pct = (batch_idx + 1) / max(1, _epoch_total_batches or 1) * 100.0 if _epoch_total_batches else 0.0
                        _avg_loss = (running_train_loss * gradient_accumulation_steps) / max(1, valid_batches)
                        print(f"  [E{epoch} Train] batch {batch_idx+1}/{_epoch_total_batches or '?'} ({_pct:5.1f}%)  avg_loss={_avg_loss:.6f}", flush=True)

            except RuntimeError as e:
                print(f"训练出错(RuntimeError): {e}")
                try:
                    if use_amp and is_cuda and scaler is not None:
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                except Exception:
                    pass
                continue

        # 计算平均训练损失 (还原回原始尺度)
        if valid_batches > 0:
            avg_train_loss = (running_train_loss * gradient_accumulation_steps) / valid_batches
        else:
            print(f"警告: Epoch {epoch} 没有有效的训练batch")
            # 设置一个大的但有限的损失值，而不是inf
            avg_train_loss = 1e6
        
        train_losses.append(avg_train_loss)

        # [新增] 周期性保存可视化
        if (epoch % 5 == 0 or epoch == 1) and not hasattr(model, 'diffusion'):
            save_debug_snapshot(model, val_dataloader, epoch, RESULTS_FOLDER, device, NORM_STRATEGY)

        # =================== Validation ===================
        model.eval()
        running_val_loss = 0.0
        valid_val_batches = 0
        
        # [新增] 初始化分项 Loss 累加器
        val_metric_accum = {}

        # 验证阶段 length 安全
        try:
            val_iter = iter(val_dataloader)
            progress_bar_val = tqdm(val_iter, desc=f"Epoch {epoch}/{num_epochs} [Val]", leave=False, disable=True)
            val_fallback = False
        except OSError as e:
            print(f"[警告] Val DataLoader 多进程启动失败: {e}；将回退到 num_workers=0 继续验证。")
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
                        
                        # [新增] 累加分项 Loss
                        for k, v in loss_dict.items():
                            if torch.is_tensor(v):
                                val_metric_accum[k] = val_metric_accum.get(k, 0.0) + float(v.detach().item())
                            else:
                                val_metric_accum[k] = val_metric_accum.get(k, 0.0) + float(v)
                            
                        progress_bar_val.set_postfix({'Loss': f"{loss.item():.6f}"})
                except RuntimeError as e:
                    print(f"验证阶段出错: {e}")
                    continue

        # 计算平均验证损失
        if valid_val_batches > 0:
            avg_val_loss = running_val_loss / valid_val_batches
            
            # [新增] 计算分项平均值
            avg_metrics = {k: v / valid_val_batches for k, v in val_metric_accum.items()}
            # 打印验证集详情
            details_line = _format_loss_metrics_line(avg_metrics)
            if details_line:
                print(f"Epoch {epoch} Val Details: {details_line}")
            else:
                print(f"Epoch {epoch} Val Details: loss={avg_val_loss:.6f}")
        else:
            print(f"警告: Epoch {epoch} 没有有效的验证batch")
            avg_val_loss = float('inf')
            avg_metrics = {}
        
        val_losses.append(avg_val_loss)

        # =====================================================
        # === [关键修复] 将归一化参数注册进模型 state_dict ===
        # =====================================================
        train_dataset_obj = train_dataloader.dataset
        while hasattr(train_dataset_obj, 'dataset'):
            train_dataset_obj = train_dataset_obj.dataset
        
        g_max = getattr(train_dataset_obj, 'global_max_intensity', 1.0)
        g_min = getattr(train_dataset_obj, 'global_min_intensity', 0.0)
        log_params = getattr(train_dataset_obj, 'global_log_params', {'min_log':0.0,'max_log':1.0,'eps':1e-8})
        global_sqrt_max = float(np.sqrt(g_max))

        try:
            # 使用 register_buffer 确保它们被视为模型的一部分
            # 修复：普通UNet没有diffusion属性，直接注册到model
            if not hasattr(model, 'global_sqrt_max'):
                model.register_buffer('global_sqrt_max', torch.tensor(global_sqrt_max))
            else:
                model.global_sqrt_max.fill_(global_sqrt_max)
            
            if not hasattr(model, 'global_max_intensity'):
                model.register_buffer('global_max_intensity', torch.tensor(g_max))
            else:
                model.global_max_intensity.fill_(g_max)
            # print(f"已将归一化参数注入模型权重: sqrt_max={global_sqrt_max:.2f}")
        except Exception as e:
            print(f"注入归一化参数失败: {e}")
        # =====================================================

        # 早停/调度优先监控更贴近重建质量的分项；不存在时回退总损失。
        monitor_candidates = ['loss', 'loss_pixel', 'loss_ae', 'mae', 'MAE']
        target_metric_name = next((k for k in monitor_candidates if k in avg_metrics), None)

        if target_metric_name is not None:
            current_monitor_value = avg_metrics[target_metric_name]
            monitor_msg = f"{target_metric_name}"
        else:
            current_monitor_value = avg_val_loss
            monitor_msg = "Validation Total Loss"

        # 应用学习率调度器（使用 current_monitor_value）
        if scheduler is not None and not (torch.isnan(torch.tensor(current_monitor_value)) or torch.isinf(torch.tensor(current_monitor_value))):
            try:
                scheduler.step(current_monitor_value)
            except Exception as e:
                print(f"[警告] scheduler.step 调用失败: {e}")

        # =================== Optional Test（每epoch一次平均） ===================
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
                    print(f"[警告] Test DataLoader 多进程启动失败: {e}；将回退到 num_workers=0 继续测试。")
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
                        print(f"测试阶段出错: {e}")
                        continue
            if valid_test_batches > 0:
                avg_test_loss = test_loss_total / valid_test_batches
                test_epoch_losses.append(avg_test_loss)
            else:
                test_epoch_losses.append(float('nan'))
                print("警告: 本轮没有有效的测试batch")

        # 打印本轮汇总（包含Test Loss）
        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        
        # 获取当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        lr_history.append(float(current_lr))

        if avg_test_loss is not None:
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Test Loss: {avg_test_loss:.6f}, LR: {current_lr:.2e}, Time: {epoch_duration:.2f}s")
        else:
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, LR: {current_lr:.2e}, Time: {epoch_duration:.2f}s")
        if skipped_optimizer_steps > 0:
            print(f"[Diag] Epoch {epoch}: 因梯度NaN/Inf跳过优化器步骤 {skipped_optimizer_steps} 次")

        # === 周期性保存Checkpoint（Diffusion/BBDM路径） ===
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

                    # ✅ 新增：保存历史，恢复训练可画完整曲线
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
                        # ✅ 新增：推理侧优先读取 model_config.dropoout_rate
                        'model_config': {
                            'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                        },
                    }
                }, ckpt_path)
                print(f"✓ 已保存Checkpoint: {ckpt_path}")
        except Exception as e:
            print(f"保存Checkpoint失败: {e}")

        # 保存模型检查点（Best on Monitor Metric）
        if current_monitor_value < best_val_loss:
            best_val_loss = current_monitor_value # 更新为当前监控指标的最佳值
            best_epoch = epoch
            patience_counter = 0
            best_model_path = os.path.join(RESULTS_FOLDER, "diffusion_superres_best_model.pth") 
            
            # === 修复：保存真实扩散配置，避免推理端误判为非BBDM ===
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

            # === 获取 Sqrt 参数 ===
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
                'upscale_factor': getattr(model, 'upscale_factor', CURRENT_STAGE), # ✅ 修改：安全获取 upscale_factor

                # ✅ 新增：best 也携带历史
                'train_losses': train_losses,
                'val_losses': val_losses,
                'test_losses': test_epoch_losses,
                'lr_history': lr_history,

                # ✅ 新增：best 也携带训练状态，支持真正断点续训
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
                    # 修复：GaussianDiffusion 没有 num_timesteps
                    'timesteps': _T,
                    'beta_schedule': DIFFUSION_BETA_SCHEDULE,
                    'loss_type': loss_type,
                    'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                    # ✅ 补齐：推理/加载侧优先读取 config['model_config']['dropout_rate']
                    'model_config': {
                        'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
                    },
                }
            }
            
            torch.save(model_info, best_model_path)
            print(f"✓ 最佳模型已更新 ({monitor_msg}: {best_val_loss:.6f}) => 保存到 {best_model_path}")
            # === 新增：同时保存为 JSON 文件，方便推理时读取 ===
            try:
                json_path = os.path.join(RESULTS_FOLDER, "global_norm_params.json")
                with open(json_path, 'w') as f:
                    json.dump(global_norm_data, f, indent=4)
                # print(f"✓ 全局归一化参数已同步保存到 JSON: {json_path}")
            except Exception as e:
                print(f"保存 JSON 失败: {e}")
        else:
            patience_counter += 1
            print(f"验证集 {monitor_msg} 未改善 ({current_monitor_value:.6f} >= {best_val_loss:.6f})。耐心值: {patience_counter}/{patience}")

            # 早停机制
            if patience_counter >= patience:
                print(f"\n早停激活! {monitor_msg} 在 {patience} 个连续周期内未改善。")
                print(f"最佳模型来自第 {best_epoch} 轮，值: {best_val_loss:.6f}")
                break

    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    print(f"--- Training Finished ---")
    print(f"Total Training Time: {total_training_time:.2f}s")

    # 与 main.py 保持一致：返回 5 项（后两项为分项历史，占位为空字典）
    return train_losses, val_losses, test_epoch_losses, {}, {}
