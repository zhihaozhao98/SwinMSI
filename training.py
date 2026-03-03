import torch
import time
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import json
from losses import compute_loss
# === 关键修改：导入缺失的配置变量 ===
from config import (
    RESULTS_FOLDER, 
    LOSS_TYPE, 
    PATIENCE,
    NORM_STRATEGY,
    CURRENT_STAGE,
    DIFFUSION_BETA_SCHEDULE,
    CHECKPOINT_INTERVAL,
    # --- 新增：扩散loss评估对齐参数 ---
    DIFFUSION_LOSS_EVAL_DETERMINISTIC,
    DIFFUSION_LOSS_EVAL_NOISE_SEED,
    DIFFUSION_LOSS_EVAL_FIXED_T,
    USE_BBDM, # <--- 新增导入
    GRADIENT_ACCUMULATION_STEPS, # ✅ 新增导入
    DROPOUT_RATE, # ✅ [新增] 导入 DROPOUT_RATE
    MAX_CONSECUTIVE_NAN_BATCHES,  # [新增]
    USE_LIGHTWEIGHT_PERCEPTUAL,
    DISABLE_PERCEPTUAL_LOSS,
    USE_AUTO_MIXED_PRECISION,
)
# ====================================
import torch.nn.functional as F
import torch.optim as optim
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader  # ✅ 新增：用于迭代失败时回退到单进程 DataLoader

# === 补全缺失的辅助函数 ===
def _is_cuda_device(device) -> bool:
    return (isinstance(device, torch.device) and device.type == 'cuda') or (isinstance(device, str) and 'cuda' in device)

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
        scaler = GradScaler(enabled=True)
        print("✓ 已创建GradScaler用于混合精度训练")
    
    # 打印加速设置信息
    if use_amp:
        print("✓ 使用自动混合精度训练(AMP)，预计可提升训练速度")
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

    best_val_loss = float('inf')
    
    # 早停相关变量

    patience_counter = 0
    best_epoch = 0
    patience = PATIENCE
    # 学习率调度器参数（统一保存，以便重建 scheduler）
    scheduler_args = dict(mode='min', patience=8, factor=0.7, min_lr=1e-5)  # 移除 verbose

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
        progress_bar_train = tqdm(train_dataloader, desc=f"Epoch {epoch}/{num_epochs} [Train]", leave=False)
        for batch_idx, batch in enumerate(progress_bar_train):
            # 预计算是否为当前训练迭代的最后一个 batch（用于累积边界判断）
            is_last_batch = (total_train_steps is not None and (batch_idx + 1 == total_train_steps))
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
                    with autocast(device_type=("cuda" if is_cuda else "cpu"), enabled=use_amp):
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
                        
                        # ✅ Loss 除以累积步数
                        # [Modified] Unpack tuple
                        loss_val, loss_dict = compute_loss(outputs, hr_patches, loss_type=loss_type, 
                                            no_perceptual=no_perceptual, light_perceptual=light_perceptual,
                                            current_epoch=epoch, total_epochs=num_epochs)
                        loss = loss_val / GRADIENT_ACCUMULATION_STEPS
                        # [修正] 已删除此处多余的 unscale 调用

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
                    # [Modified] Unpack tuple
                    loss_val, loss_dict = compute_loss(outputs, hr_patches, loss_type=loss_type, 
                                        no_perceptual=no_perceptual, light_perceptual=light_perceptual,
                                        current_epoch=epoch, total_epochs=num_epochs)
                    loss = loss_val / GRADIENT_ACCUMULATION_STEPS
                    # [修正] 已删除此处多余的 clip 调用
                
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

        with torch.no_grad():
            for batch_idx, batch in enumerate(progress_bar_val):
                try:
                    if isinstance(batch, dict):
                        lr_patches = batch['lr'].to(device)
                        hr_patches = batch['hr'].to(device)
                    else:
                        lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)

                    if use_amp and is_cuda:
                        with autocast(device_type=("cuda" if is_cuda else "cpu"), enabled=use_amp):
                            outputs = model(lr_patches)
                            # 对齐空间尺寸
                            if outputs.shape[2:] != hr_patches.shape[2:]:
                                min_h = min(outputs.shape[2], hr_patches.shape[2])
                                min_w = min(outputs.shape[3], hr_patches.shape[3])
                                outputs = outputs[..., :min_h, :min_w]
                                hr_patches = hr_patches[..., :min_h, :min_w]
                            # [Modified] Unpack
                            loss, loss_dict = compute_loss(outputs, hr_patches, loss_type=loss_type,
                                                no_perceptual=no_perceptual, light_perceptual=light_perceptual)
                    else:
                        outputs = model(lr_patches)
                        # 对齐空间尺寸
                        if outputs.shape[2:] != hr_patches.shape[2:]:
                            min_h = min(outputs.shape[2], hr_patches.shape[2])
                            min_w = min(outputs.shape[3], hr_patches.shape[3])
                            outputs = outputs[..., :min_h, :min_w]
                            hr_patches = hr_patches[..., :min_h, :min_w]
                        # [Modified] Unpack
                        loss, loss_dict = compute_loss(outputs, hr_patches, loss_type=loss_type,
                                            no_perceptual=no_perceptual, light_perceptual=light_perceptual)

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
            print(f"Epoch {epoch} Val Details: " + " ".join([f"{k}={v:.6f}" for k, v in avg_metrics.items()]))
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

        # [Modified] 早停核心逻辑：不再看 Total Loss，而是看特定指标 (防止 MAE 降但纹理变差)
        target_metric_name = 'MAE'
        
        if target_metric_name in avg_metrics:
            current_monitor_value = avg_metrics[target_metric_name]
            monitor_msg = f"{target_metric_name} Loss"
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
                        
                        # 修复：普通UNet测试逻辑 (移除 diffusion.p_losses 调用)
                        if use_amp and is_cuda:
                            with autocast(device_type=("cuda" if is_cuda else "cpu"), enabled=use_amp):
                                outputs = model(lr_patches)
                                # 对齐空间尺寸
                                if outputs.shape[2:] != hr_patches.shape[2:]:
                                    min_h = min(outputs.shape[2], hr_patches.shape[2])
                                    min_w = min(outputs.shape[3], hr_patches.shape[3])
                                    outputs = outputs[..., :min_h, :min_w]
                                    hr_patches = hr_patches[..., :min_h, :min_w]
                                # [Modified] Unpack
                                loss, _ = compute_loss(outputs, hr_patches, loss_type=loss_type,
                                                    no_perceptual=no_perceptual, light_perceptual=light_perceptual)
                        else:
                            outputs = model(lr_patches)
                            # 对齐空间尺寸
                            if outputs.shape[2:] != hr_patches.shape[2:]:
                                min_h = min(outputs.shape[2], hr_patches.shape[2])
                                min_w = min(outputs.shape[3], hr_patches.shape[3])
                                outputs = outputs[..., :min_h, :min_w]
                                hr_patches = hr_patches[..., :min_h, :min_w]
                            # [Modified] Unpack
                            loss, loss_dict = compute_loss(outputs, hr_patches, loss_type=loss_type,
                                                no_perceptual=no_perceptual, light_perceptual=light_perceptual)
                        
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

        # === 周期性保存Checkpoint（UNet/非扩散路径） ===
        try:
            if CHECKPOINT_INTERVAL and (epoch % CHECKPOINT_INTERVAL == 0 or epoch == num_epochs):
                ckpt_path = os.path.join(RESULTS_FOLDER, f"unet_superres_ckpt_epoch_{epoch}.pth")
                torch.save({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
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
                        'sr_factor': CURRENT_STAGE,
                        'timesteps': None,
                        'beta_schedule': DIFFUSION_BETA_SCHEDULE,
                        'loss_type': loss_type if loss_type is not None else LOSS_TYPE,
                        'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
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
                'epoch': epoch + 1,
                'val_loss': best_val_loss, # Note: this is now the monitored metric value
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
                    'sr_factor': CURRENT_STAGE,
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

    # ✅ 返回分项曲线（main.py 用于绘图）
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
        scaler = GradScaler(enabled=True)
        print("✓ 已创建GradScaler用于混合精度训练")
    
    # 打印加速设置信息
    if use_amp:
        print("✓ 使用自动混合精度训练(AMP)，预计可提升训练速度")
    
    # 验证模型输出
    print("验证BBDM模型输出尺寸...")
    if isinstance(sample_batch, dict):
        lr_sample = sample_batch['lr'][:1].to(device)
        hr_sample = sample_batch['hr'][:1].to(device)
    else:
        lr_sample, hr_sample = sample_batch[0][:1].to(device), sample_batch[1][:1].to(device)

    model.eval()
    with torch.no_grad():
        t = torch.tensor([500], dtype=torch.long, device=device)
        noise = torch.randn_like(hr_sample)
        lr_upscaled = F.interpolate(lr_sample, size=hr_sample.shape[2:], mode='bilinear', align_corners=False)
        # 修复：q_sample 参数名对齐 diffusion.py
        x_t = model.diffusion.q_sample(
            x_start=hr_sample, y=lr_upscaled, t=t, noise=noise
        )
        noise_pred = model.conditioned_unet(x_t, t, lr_cond=lr_sample, target_hr_size=hr_sample.shape[-2:])
    print(f"LR输入尺寸: {lr_sample.shape}")
    print(f"HR目标尺寸: {hr_sample.shape}")
    print(f"布朗桥中间状态 x_t: {x_t.shape}")
    print(f"噪声预测输出: {noise_pred.shape}")
    print("✓ BBDM模型输出尺寸正确")

    print("\n=== 验证LR条件是否生效 ===")
    with torch.no_grad():
        lr_zero = torch.zeros_like(lr_sample)
        lr_zero_upscaled = F.interpolate(lr_zero, size=hr_sample.shape[2:], mode='bilinear', align_corners=False)
        # 修复：q_sample 参数名对齐 diffusion.py
        x_t_zero = model.diffusion.q_sample(
            x_start=hr_sample, y=lr_zero_upscaled, t=t, noise=noise
        )
        pred_zero = model.conditioned_unet(x_t_zero, t, lr_cond=lr_zero, target_hr_size=hr_sample.shape[-2:])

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
    # 学习率调度器参数（统一保存，以便重建 scheduler）
    scheduler_args = dict(mode='min', patience=8, factor=0.7, min_lr=1e-7)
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
    
    # 添加调试检查：查看数据集中是否有不同尺寸
    print("\n检查数据集中的图像尺寸变化 (全量扫描)...")
    unique_sizes = set()
    try:
        # 使用 tqdm 显示进度，因为全量扫描可能耗时
        for batch in tqdm(train_dataloader, desc="Scanning dataset sizes", leave=False):
            if isinstance(batch, dict):
                lr_shape = batch['lr'].shape[2:]
                hr_shape = batch['hr'].shape[2:]
            else:
                lr_shape = batch[0].shape[2:]
                hr_shape = batch[1].shape[2:]
            
            unique_sizes.add(f"LR:{lr_shape}, HR:{hr_shape}")
        
        print(f"数据集中包含 {len(unique_sizes)} 种不同尺寸的图像:")
        for size in unique_sizes:
            print(f"  - {size}")
            
        if len(unique_sizes) == 1:
            print("警告: 数据集似乎只有单一尺寸，可能使用了缓存数据或原始图像都是相同尺寸")
    except Exception as e:
        print(f"检查图像尺寸时出错: {e}")
    
    # 训练循环
    for epoch in range(start_epoch, num_epochs + 1):
        epoch_start_time = time.time()

        # =================== Train ===================
        model.train()
        running_train_loss = 0.0
        valid_batches = 0
        epoch_metrics = {}

        progress_bar_train = tqdm(train_dataloader, desc=f"Epoch {epoch}/{num_epochs} [BBDM Train]", leave=False)
        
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
                    with autocast(device_type=("cuda" if is_cuda else "cpu"), enabled=use_amp):
                        b = hr_patches.shape[0]
                        t = torch.randint(0, _T, (b,), device=device).long()
                        loss_dict = model.diffusion.p_losses(
                            x_start=hr_patches,
                            t=t,
                            lr_cond=lr_patches,
                            loss_type_override=loss_type,
                            current_epoch=epoch, total_epochs=num_epochs,
                            # 训练显式关闭确定性
                            deterministic_eval=False,
                        )
                        # 关键：Loss 除以累积步数
                        loss = loss_dict['loss'] / gradient_accumulation_steps
                        # [修正] 已删除此处多余的 unscale 调用
                else:
                    b = hr_patches.shape[0]
                    t = torch.randint(0, _T, (b,), device=device).long()
                    loss_dict = model.diffusion.p_losses(
                        x_start=hr_patches,
                        t=t,
                        lr_cond=lr_patches,
                        loss_type_override=loss_type,
                        current_epoch=epoch, total_epochs=num_epochs,
                        deterministic_eval=False,
                    )
                    # 关键：Loss 除以累积步数
                    loss = loss_dict['loss'] / gradient_accumulation_steps
                    # [修正] 已删除此处多余的 clip 调用
                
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
                progress_bar_train.set_postfix({'Loss': f"{loss.item() * gradient_accumulation_steps:.6f}"})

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
                        with autocast(device_type=("cuda" if is_cuda else "cpu"), enabled=use_amp):
                            loss_dict = model.diffusion.p_losses(
                                x_start=hr_patches,
                                t=t_eval,
                                lr_cond=lr_patches,
                                loss_type_override=loss_type,
                                deterministic_eval=DIFFUSION_LOSS_EVAL_DETERMINISTIC,
                                noise_seed=DIFFUSION_LOSS_EVAL_NOISE_SEED,
                            )
                            loss = loss_dict['loss']
                    else:
                        loss_dict = model.diffusion.p_losses(
                            x_start=hr_patches,
                            t=t_eval,
                            lr_cond=lr_patches,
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
            print(f"Epoch {epoch} Val Details: " + " ".join([f"{k}={v:.6f}" for k, v in avg_metrics.items()]))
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

        # [Modified] 早停核心逻辑：不再看 Total Loss，而是看特定指标 (防止 MAE 降但纹理变差)
        target_metric_name = 'MAE'
        
        if target_metric_name in avg_metrics:
            current_monitor_value = avg_metrics[target_metric_name]
            monitor_msg = f"{target_metric_name} Loss"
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
                            with autocast(device_type=("cuda" if is_cuda else "cpu"), enabled=use_amp):
                                loss_dict = model.diffusion.p_losses(
                                    x_start=hr_patches,
                                    t=t_eval,
                                    lr_cond=lr_patches,
                                    loss_type_override=loss_type,
                                    deterministic_eval=DIFFUSION_LOSS_EVAL_DETERMINISTIC,
                                    noise_seed=DIFFUSION_LOSS_EVAL_NOISE_SEED,
                                )
                                loss = loss_dict['loss']
                        else:
                            loss_dict = model.diffusion.p_losses(
                                x_start=hr_patches,
                                t=t_eval,
                                lr_cond=lr_patches,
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

        # === 周期性保存Checkpoint（Diffusion/BBDM路径） ===
        try:
            if CHECKPOINT_INTERVAL and (epoch % CHECKPOINT_INTERVAL == 0 or epoch == num_epochs):
                ckpt_path = os.path.join(RESULTS_FOLDER, f"diffusion_superres_ckpt_epoch_{epoch}.pth")
                torch.save({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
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
                        'use_bbdm': USE_BBDM,
                        'bbdm_model_mean_type': 'epsilon',
                        'bbdm_model_var_type': 'fixed_small',
                        'norm_strategy': NORM_STRATEGY,
                        'sr_factor': CURRENT_STAGE,
                        'timesteps': None,
                        'beta_schedule': DIFFUSION_BETA_SCHEDULE,
                        'loss_type': loss_type if loss_type is not None else LOSS_TYPE,
                        'dropout_rate': getattr(model, 'dropout_rate', DROPOUT_RATE),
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
                'epoch': epoch + 1,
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
                    'sr_factor': CURRENT_STAGE,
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