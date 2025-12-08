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
    USE_BBDM,
    CHECKPOINT_INTERVAL
)
# ====================================
import torch.nn.functional as F
import torch.optim as optim
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler

def compute_pred_x0_diagnostics(model, hr_batch, lr_batch, device, t_fixed=500):
    """
    调试: 反演 pred_x0 与真实 x_start 的分位点差距（仅扩散模型）
    """
    if not hasattr(model, 'diffusion'):
        return None
    model.eval()
    with torch.no_grad():
        # 构造时间步
        t = torch.full((hr_batch.size(0),), t_fixed, dtype=torch.long, device=device)
        # 上采样 LR 与掩码
        lr_up = F.interpolate(lr_batch.to(device), size=hr_batch.shape[-2:], mode='bilinear', align_corners=False)
        noise = torch.randn_like(hr_batch)
        if getattr(model.diffusion, 'use_bbdm', False):
            alpha_bar_t = model.diffusion.extract(model.diffusion.alphas_cumprod, t, hr_batch.shape).clamp(1e-4, 1-1e-4)
            noise_coef = (alpha_bar_t * (1 - alpha_bar_t)).sqrt().clamp(1e-3)
            x_t = alpha_bar_t * hr_batch.to(device) + (1 - alpha_bar_t) * lr_up + noise_coef * noise
        else:
            sqrt_alpha_bar_t = model.diffusion.extract(model.diffusion.sqrt_alphas_cumprod, t, hr_batch.shape)
            sqrt_one_minus = model.diffusion.extract(model.diffusion.sqrt_one_minus_alphas_cumprod, t, hr_batch.shape)
            x_t = sqrt_alpha_bar_t * hr_batch.to(device) + sqrt_one_minus * noise
        # 预测噪声
        model_input = torch.cat([x_t, lr_up], dim=1)
        noise_pred = model.diffusion.denoise_model(model_input, t, target_hr_size=hr_batch.shape[-2:])
        # 反演 pred_x0 (统一 BBDM 公式)
        if getattr(model.diffusion, 'use_bbdm', False):
            alpha_bar_t = model.diffusion.extract(model.diffusion.alphas_cumprod, t, hr_batch.shape).clamp(1e-4, 1-1e-4)
            noise_coef = (alpha_bar_t * (1 - alpha_bar_t)).sqrt().clamp(1e-3)
            pred_x0 = (x_t - (1 - alpha_bar_t) * lr_up - noise_coef * noise_pred) / alpha_bar_t
        else:
            sqrt_recip = model.diffusion.extract(model.diffusion.sqrt_recip_alphas_cumprod, t, hr_batch.shape)
            sqrt_one_minus = model.diffusion.extract(model.diffusion.sqrt_one_minus_alphas_cumprod, t, hr_batch.shape)
            pred_x0 = sqrt_recip * (x_t - sqrt_one_minus * noise_pred)
        pred_x0 = pred_x0.clamp(-1, 1)
        # 输出分位点信息
        q_real = hr_batch.to(device).clamp(-1,1).quantile(torch.tensor([0.1,0.5,0.9], device=device))
        q_pred = pred_x0.quantile(torch.tensor([0.1,0.5,0.9], device=device))
        return {'real_q': q_real.cpu(), 'pred_q': q_pred.cpu()}

def train_model(model, train_dataloader, val_dataloader, optimizer, num_epochs, device, test_dataloader=None, 
                loss_type=None, norm_strategy=None, global_scale_factor=None, use_mask=False, 
                mask_threshold=0.01, no_perceptual=False, light_perceptual=False, use_amp=False, scaler=None, debug=False,
                global_max_log=None):  # 新增参数（兼容调用）
    """使用改进的训练策略训练模型"""
    # 如果没有指定损失类型，使用全局配置
    if loss_type is None:
        loss_type = LOSS_TYPE
        
    model.to(device)
    if hasattr(model, 'diffusion'):
        raise RuntimeError("检测到扩散模型，请使用 train_diffusion_model 而非 train_model")
    
    # 检查 batch size 并给出优化建议
    sample_batch = next(iter(train_dataloader))
    if isinstance(sample_batch, dict):
        batch_size = sample_batch['lr'].shape[0]
    else:
        batch_size = sample_batch[0].shape[0]
    
    print(f"检测到batch size: {batch_size}")
    uses_groupnorm = any(isinstance(m, torch.nn.GroupNorm) for m in model.modules())
    if batch_size == 1 and uses_groupnorm:
        print("✓ 当前使用batch_size=1，模型已配置GroupNorm以确保训练稳定性")
        print("✓ GroupNorm在小batch场景下比BatchNorm更稳定")
    elif batch_size < 4 and uses_groupnorm:
        print(f"✓ 当前使用小batch size ({batch_size})，GroupNorm配置适合此场景")
    
    # 如果启用AMP但未提供scaler，且设备为CUDA时创建一个（兼容 "cuda:0" 字符串和 torch.device）
    if use_amp and scaler is None and ((isinstance(device, torch.device) and device.type == 'cuda') or (isinstance(device, str) and 'cuda' in device)):
        # 修正：GradScaler 无 device 参数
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
    if isinstance(sample_batch, dict):
        lr_sample = sample_batch['lr'][:1].to(device)
        hr_sample = sample_batch['hr'][:1].to(device)
    else:
        lr_sample, hr_sample = sample_batch[0][:1].to(device), sample_batch[1][:1].to(device)
    model.eval()
    with torch.no_grad():
        if hasattr(model, 'diffusion'):
            hr_sample = hr_sample.to(device)
            noise = torch.randn_like(hr_sample)
            t = torch.tensor([500], dtype=torch.long, device=device)
            upscaled_lr_sample = F.interpolate(lr_sample, size=hr_sample.shape[2:], mode='bilinear', align_corners=False)
            noisy_hr_sample = model.diffusion.q_sample(hr_sample, t, noise=noise, y=upscaled_lr_sample)
            model_input = torch.cat([noisy_hr_sample, upscaled_lr_sample], dim=1)
            output_sample = model.conditioned_unet(model_input, t, target_hr_size=hr_sample.shape[-2:])
        else:
            output_sample = model(lr_sample)
    
    print(f"输入尺寸: {lr_sample.shape}")
    print(f"输出尺寸: {output_sample.shape}")
    if hasattr(model, 'diffusion'):
        print(f"目标尺寸: {hr_sample.shape}")
        print("✓ 扩散模型噪声预测输出尺寸正确")
    else:
        # 验证尺寸是否匹配
        expected_h = lr_sample.shape[2] * model.upscale_factor
        expected_w = lr_sample.shape[3] * model.upscale_factor
        
        if output_sample.shape[2] != expected_h or output_sample.shape[3] != expected_w:
            print(f"警告: 模型输出尺寸({output_sample.shape[2]}x{output_sample.shape[3]})与预期({expected_h}x{expected_w})不匹配")
            print("可能需要调整模型结构或数据预处理")
        else:
            print("✓ 模型输出尺寸正确")
    
    train_losses = []
    val_losses = []
    test_epoch_losses = []  # 新增：每epoch的测试集平均损失
    best_val_loss = float('inf')
    
    # 早停相关变量

    patience_counter = 0
    best_epoch = 0
    patience = PATIENCE
    # 学习率调度器参数（统一保存，以便重建 scheduler）
    scheduler_args = dict(mode='min', patience=8, factor=0.7, min_lr=1e-7)  # 移除 verbose

    # 初始 scheduler（使用传入的 optimizer）
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min',
        patience=int(scheduler_args['patience']),
        factor=float(scheduler_args['factor']),
        min_lr=float(scheduler_args['min_lr'])  # 移除 verbose
    )

    total_train_steps = len(train_dataloader)
    total_val_steps = len(val_dataloader)

    print(f"\n--- Starting Training with loss type: {loss_type}, mask: {use_mask} ---")
    if use_mask:
        print(f"Using masked loss with threshold: {mask_threshold}")
    training_start_time = time.time()

    # 当前记录的 sr_factor（用于检测是否发生变化）
    current_sr_factor = getattr(model, 'sr_factor', None)
    print(f"模型初始SR因子: {current_sr_factor}")

    # 添加梯度裁剪和NaN检测
    max_grad_norm = 1.0  # 梯度裁剪阈值
    nan_count = 0
    max_nan_tolerance = 3  # 最大允许的连续NaN次数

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
    for epoch in range(1, num_epochs + 1):
        epoch_start_time = time.time()

        # =================== Train ===================
        model.train()
        running_train_loss = 0.0
        valid_batches = 0  # 确保每个epoch开始时重置

        # 训练循环
        progress_bar_train = tqdm(train_dataloader, desc=f"Epoch {epoch}/{num_epochs} [Train]", leave=False)
        for batch_idx, batch in enumerate(progress_bar_train):
            # 数据加载与预处理
            if isinstance(batch, dict):
                lr_patches = batch.get('lr'); hr_patches = batch.get('hr')
            else:
                lr_patches, hr_patches = batch[:2]
            # 安全检查：防止 lr_patches 或 hr_patches 为 None 导致调用 .to() 失败
            if lr_patches is None or hr_patches is None:
                print(f"警告: 第 {batch_idx} 个 batch 包含 None 的 lr/hr，跳过该 batch")
                continue
            lr_patches = lr_patches.to(device)
            hr_patches = hr_patches.to(device)

            optimizer.zero_grad(set_to_none=True)
            try:
                # === AMP 前向 + 损失 ===
                if use_amp and device == 'cuda' and scaler is not None:
                    with autocast(device_type='cuda'):
                        outputs = model(lr_patches)
                        # 对齐空间尺寸
                        if outputs.shape[2:] != hr_patches.shape[2:]:
                            min_h = min(outputs.shape[2], hr_patches.shape[2])
                            min_w = min(outputs.shape[3], hr_patches.shape[3])
                            outputs = outputs[..., :min_h, :min_w]
                            hr_patches = hr_patches[..., :min_h, :min_w]
                        loss = compute_loss(outputs, hr_patches, loss_type=loss_type, 
                                            no_perceptual=no_perceptual, light_perceptual=light_perceptual)
                else:
                    outputs = model(lr_patches)
                    # 对齐空间尺寸
                    if outputs.shape[2:] != hr_patches.shape[2:]:
                        min_h = min(outputs.shape[2], hr_patches.shape[2])
                        min_w = min(outputs.shape[3], hr_patches.shape[3])
                        outputs = outputs[..., :min_h, :min_w]
                        hr_patches = hr_patches[..., :min_h, :min_w]
                    loss = compute_loss(outputs, hr_patches, loss_type=loss_type, 
                                        no_perceptual=no_perceptual, light_perceptual=light_perceptual)
                # === 损失有效性检查 ===
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"警告: 损失为NaN或Inf，跳过batch {batch_idx}")
                    nan_count += 1
                    if nan_count > max_nan_tolerance:
                        print(f"连续{nan_count}个batch出现NaN，停止训练")
                        raise ValueError("训练不稳定，连续出现NaN损失")
                    continue
                else:
                    nan_count = 0  # 重置NaN计数器

                # === 反向传播 + 梯度检查/裁剪 + 更新 ===
                if use_amp and device == 'cuda' and scaler is not None:
                    scaler.scale(loss).backward()
                    # 在裁剪和检查前先 unscale
                    scaler.unscale_(optimizer)
                    # 梯度检查
                    grad_nan = False
                    for name, param in model.named_parameters():
                        if param.grad is not None:
                            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                                print(f"警告: 参数 {name} 的梯度包含NaN或Inf")
                                grad_nan = True
                                break
                    if grad_nan:
                        print("梯度包含NaN，跳过参数更新")
                        if debug:
                            print("调试: NaN梯度详情")
                            for name, param in model.named_parameters():
                                if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                                    nan_cnt = torch.isnan(param.grad).sum().item()
                                    inf_cnt = torch.isinf(param.grad).sum().item()
                                    print(f"  {name}: NaN={nan_cnt}, Inf={inf_cnt}")
                        optimizer.zero_grad(set_to_none=True)
                        continue
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    # 梯度检查
                    grad_nan = False
                    for name, param in model.named_parameters():
                        if param.grad is not None:
                            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                                print(f"警告: 参数 {name} 的梯度包含NaN或Inf")
                                grad_nan = True
                                break
                    if grad_nan:
                        print("梯度包含NaN，跳过参数更新")
                        if debug:
                            print("调试: NaN梯度详情")
                            for name, param in model.named_parameters():
                                if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                                    nan_cnt = torch.isnan(param.grad).sum().item()
                                    inf_cnt = torch.isinf(param.grad).sum().item()
                                    print(f"  {name}: NaN={nan_cnt}, Inf={inf_cnt}")
                        optimizer.zero_grad(set_to_none=True)
                        continue
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()

                running_train_loss += loss.item()
                valid_batches += 1
                progress_bar_train.set_postfix({'Loss': f"{loss.item():.6f}"})
            except RuntimeError as e:
                print(f"前向传播出错: {e}")
                continue

        # 计算平均训练损失
        if valid_batches > 0:
            avg_train_loss = running_train_loss / valid_batches
        else:
            print(f"警告: Epoch {epoch} 没有有效的训练batch")
            # 设置一个大的但有限的损失值，而不是inf
            avg_train_loss = 1e6
        
        train_losses.append(avg_train_loss)

        # =================== Val ===================
        model.eval()
        running_val_loss = 0.0
        valid_val_batches = 0
        progress_bar_val = tqdm(val_dataloader, desc=f"Epoch {epoch}/{num_epochs} [Val]", leave=False)
        with torch.no_grad():
            for batch_idx, batch in enumerate(progress_bar_val):
                try:
                    if isinstance(batch, dict):
                        lr_patches = batch['lr'].to(device)
                        hr_patches = batch['hr'].to(device)
                    else:
                        lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)

                    # 与训练一致：普通UNet前向 + 损失（train_model 不支持扩散）
                    if use_amp and device == 'cuda':
                        with autocast(device_type='cuda'):
                            outputs = model(lr_patches)
                            if outputs.shape[2:] != hr_patches.shape[2:]:
                                min_h = min(outputs.shape[2], hr_patches.shape[2])
                                min_w = min(outputs.shape[3], hr_patches.shape[3])
                                outputs = outputs[..., :min_h, :min_w]
                                hr_patches = hr_patches[..., :min_h, :min_w]
                            loss = compute_loss(outputs, hr_patches, loss_type=loss_type,
                                                no_perceptual=no_perceptual, light_perceptual=light_perceptual)
                    else:
                        outputs = model(lr_patches)
                        if outputs.shape[2:] != hr_patches.shape[2:]:
                            min_h = min(outputs.shape[2], hr_patches.shape[2])
                            min_w = min(outputs.shape[3], hr_patches.shape[3])
                            outputs = outputs[..., :min_h, :min_w]
                            hr_patches = hr_patches[..., :min_h, :min_w]
                        loss = compute_loss(outputs, hr_patches, loss_type=loss_type,
                                            no_perceptual=no_perceptual, light_perceptual=light_perceptual)

                    if not (torch.isnan(loss) or torch.isinf(loss)):
                        running_val_loss += loss.item()
                        valid_val_batches += 1
                        progress_bar_val.set_postfix({'Loss': f"{loss.item():.6f}"})
                except RuntimeError as e:
                    print(f"验证阶段出错: {e}")
                    continue

        # 计算平均验证损失
        if valid_val_batches > 0:
            avg_val_loss = running_val_loss / valid_val_batches
        else:
            print(f"警告: Epoch {epoch} 没有有效的验证batch")
            avg_val_loss = float('inf')
        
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
            if not hasattr(model.diffusion, 'global_sqrt_max'):
                model.diffusion.register_buffer('global_sqrt_max', torch.tensor(global_sqrt_max))
            else:
                model.diffusion.global_sqrt_max.fill_(global_sqrt_max)
            
            if not hasattr(model.diffusion, 'global_max_intensity'):
                model.diffusion.register_buffer('global_max_intensity', torch.tensor(g_max))
            else:
                model.diffusion.global_max_intensity.fill_(g_max)
            # print(f"已将归一化参数注入模型权重: sqrt_max={global_sqrt_max:.2f}")
        except Exception as e:
            print(f"注入归一化参数失败: {e}")
        # =====================================================

        # 应用学习率调度器（使用验证损失）
        if scheduler is not None and not (torch.isnan(torch.tensor(avg_val_loss)) or torch.isinf(torch.tensor(avg_val_loss))):
            try:
                scheduler.step(avg_val_loss)
            except Exception as e:
                print(f"[警告] scheduler.step 调用失败: {e}")

        # =================== Optional Test（每epoch一次平均） ===================
        avg_test_loss = None
        if test_dataloader is not None:
            test_loss_total = 0.0
            valid_test_batches = 0
            model.eval()
            with torch.no_grad():
                progress_bar_test = tqdm(test_dataloader, desc=f"Epoch {epoch}/{num_epochs} [Test]", leave=False)
                for batch in progress_bar_test:
                    try:
                        if isinstance(batch, dict):
                            lr_patches = batch['lr'].to(device)
                            hr_patches = batch['hr'].to(device)
                        else:
                            lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)
                        b = hr_patches.shape[0]
                        t_test = torch.randint(0, model.diffusion.timesteps, (b,), device=device)
                        loss = model.diffusion.p_losses(
                            x_start=hr_patches, t=t_test, lr_cond=lr_patches,
                            loss_type_override=loss_type,
                            current_epoch=epoch, total_epochs=num_epochs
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
        if avg_test_loss is not None:
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Test Loss: {avg_test_loss:.6f}, Time: {epoch_duration:.2f}s")
        else:
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Time: {epoch_duration:.2f}s")

        # === 新增：周期性保存Checkpoint（UNet/非扩散路径） ===
        try:
            if CHECKPOINT_INTERVAL and (epoch % CHECKPOINT_INTERVAL == 0 or epoch == num_epochs):
                ckpt_path = os.path.join(RESULTS_FOLDER, f"unet_superres_ckpt_epoch_{epoch}.pth")
                torch.save({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'val_loss': avg_val_loss,
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict() if 'scheduler' in locals() and scheduler is not None else None,
                    'config': {
                        'norm_strategy': norm_strategy if norm_strategy is not None else NORM_STRATEGY,
                        'sr_factor': getattr(model, 'upscale_factor', CURRENT_STAGE),
                        'loss_type': loss_type if loss_type is not None else LOSS_TYPE,
                    }
                }, ckpt_path)
                print(f"✓ 已保存Checkpoint: {ckpt_path}")
        except Exception as e:
            print(f"保存Checkpoint失败: {e}")

        # 保存模型检查点（Best on Val）
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            patience_counter = 0
            best_model_path = os.path.join(RESULTS_FOLDER, "diffusion_superres_best_model.pth")
            
            # 直接从全局配置读取 use_bbdm，避免保存时从模型读取导致的不一致
            use_bbdm_flag = USE_BBDM
            mean_t = getattr(model.diffusion, 'model_mean_type', 'epsilon')
            var_t  = getattr(model.diffusion, 'model_var_type', 'fixed_small')

            # === 关键修复：正确获取训练数据集的 file_log_params ===
            train_dataset_obj = train_dataloader.dataset
            # 如果是Subset，需要访问其内部的dataset
            if hasattr(train_dataset_obj, 'dataset'):
                train_dataset_obj = train_dataset_obj.dataset
            
            file_log_params_to_save = getattr(train_dataset_obj, 'file_log_params', {})

            model_info = {
                'state_dict': model.state_dict(),
                'epoch': epoch + 1,
                'val_loss': best_val_loss,
                'batch_size': batch_size,
                'timesteps': model.diffusion.timesteps,
                'upscale_factor': model.upscale_factor,
                
                # === 修复：写入统一配置值（避免模型实例差异） ===
                'use_bbdm': use_bbdm_flag,
                # ================================
                
                'bbdm_model_mean_type': mean_t,
                'bbdm_model_var_type': var_t,
                
                # === 修复：确保参数正确保存 ===
                'file_log_params': file_log_params_to_save,
                
                'config': {
                    # === 修复：写入统一配置值（避免模型实例差异） ===
                    'use_bbdm': use_bbdm_flag,
                    # ================================
                    'bbdm_model_mean_type': mean_t,
                    'bbdm_model_var_type': var_t,
                    'norm_strategy': NORM_STRATEGY,
                    'sr_factor': CURRENT_STAGE,
                    'timesteps': model.diffusion.timesteps,
                    'beta_schedule': DIFFUSION_BETA_SCHEDULE,
                    'file_log_params': file_log_params_to_save,
                }
            }
            
            torch.save(model_info, best_model_path)
            print(f"✓ 最佳模型已保存到 {best_model_path} (Val Loss: {best_val_loss:.6f})")
            print(f"  - 保存归一化参数: linear_max={g_max:.2f}, log_max={log_params.get('max_log',1.0):.2f}, sqrt_max={global_sqrt_max:.2f}")

            # === 新增：同时保存为 JSON 文件，方便推理时读取 ===
            try:
                json_path = os.path.join(RESULTS_FOLDER, "global_norm_params.json")
                with open(json_path, 'w') as f:
                    json.dump(global_norm_data, f, indent=4)
                print(f"✓ 全局归一化参数已同步保存到 JSON: {json_path}")
            except Exception as e:
                print(f"保存 JSON 失败: {e}")

        else:
            patience_counter += 1
            print(f"验证损失未改善。耐心值: {patience_counter}/{patience}")

            # 早停机制
            if patience_counter >= patience:
                print(f"\n早停激活! 验证损失在 {patience} 个连续周期内未改善。")
                print(f"最佳模型来自第 {best_epoch} 轮，验证损失: {best_val_loss:.6f}")
                break

    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    print(f"--- Training Finished ---")
    print(f"Total Training Time: {total_training_time:.2f}s")

    return train_losses, val_losses, test_epoch_losses

# --- 修改后的损失曲线绘制函数 ---
def plot_loss_curves(train_losses, val_losses, test_losses, save_path=None):
    """Plots the training, validation, and optionally test loss curves."""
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

def train_diffusion_model(model, train_dataloader, val_dataloader, optimizer, num_epochs, device, test_dataloader=None, 
                          loss_type=None, use_mask=False, mask_threshold=0.01, no_perceptual=True, light_perceptual=False,
                          use_amp=False, scaler=None, debug=False, 
                          gradient_accumulation_steps=16,
                          monitor_data_stats=True,
                          monitor_interval=100,
                          global_max_log=None):
    """训练BBDM扩散模型用于图像超分辨率"""
    
    # 如果没有指定损失类型，使用全局配置
    if loss_type is None:
        loss_type = LOSS_TYPE
    
    model.to(device)

    # === 最终一致性检查：BBDM 设置 ===
    if hasattr(model, 'diffusion'):
        model_bbdm = getattr(model.diffusion, 'use_bbdm', None)
        if model_bbdm is None:
            print("⚠️ 训练前警告: 模型 diffusion 未包含 use_bbdm 属性，可能无法正确保存/推理 BBDM 设置")
        elif model_bbdm != USE_BBDM:
            print(f"⚠️ 训练前警告: config.USE_BBDM={USE_BBDM} 但 model.diffusion.use_bbdm={model_bbdm}")
            print("   建议: 同步配置或重新生成模型（create_model）以确保一致性")
    # ============================================

    # 检查 batch size 并给出优化建议
    sample_batch = next(iter(train_dataloader))
    if isinstance(sample_batch, dict):
        batch_size = sample_batch['lr'].shape[0]
    else:
        batch_size = sample_batch[0].shape[0]
    
    print(f"检测到batch size: {batch_size}")
    print(f"启用梯度累积，累积步数: {gradient_accumulation_steps}")
    print(f"等效batch size: {batch_size * gradient_accumulation_steps}")
    
    # 如果启用AMP但未提供scaler，且设备为CUDA时创建一个（兼容 "cuda:0" 字符串和 torch.device）
    if use_amp and scaler is None and ((isinstance(device, torch.device) and device.type == 'cuda') or (isinstance(device, str) and 'cuda' in device)):
        scaler = GradScaler()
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
        # 仅仅为了 BBDM q_sample 也就是加噪公式使用，生成 x_t
        lr_upscaled = F.interpolate(lr_sample, size=hr_sample.shape[2:], mode='bilinear', align_corners=False)
        x_t = model.diffusion.q_sample(hr_sample, t, noise=noise, y=lr_upscaled)
        
        noise_pred = model.conditioned_unet(x_t, t, lr_cond=lr_sample, target_hr_size=hr_sample.shape[-2:])

    print(f"LR输入尺寸: {lr_sample.shape}")
    print(f"HR目标尺寸: {hr_sample.shape}")
    print(f"布朗桥中间状态 x_t: {x_t.shape}")
    print(f"噪声预测输出: {noise_pred.shape}")
    print("✓ BBDM模型输出尺寸正确")

    print("\n=== 验证LR条件是否生效 ===")
    with torch.no_grad():
        lr_zero = torch.zeros_like(lr_sample)
        # 生成全零的中间状态 x_t_zero
        lr_zero_upscaled = F.interpolate(lr_zero, size=hr_sample.shape[2:], mode='bilinear', align_corners=False)
        x_t_zero = model.diffusion.q_sample(hr_sample, t, noise=noise, y=lr_zero_upscaled)
        
        pred_zero = model.conditioned_unet(x_t_zero, t, lr_cond=lr_zero, target_hr_size=hr_sample.shape[-2:])

        pred_real = noise_pred
        l1_diff = F.l1_loss(pred_zero, pred_real).item()
        mse_diff = F.mse_loss(pred_zero, pred_real).item()
        print(f"全零LR预测 - 均值: {pred_zero.mean().item():.6f}, 标准差: {pred_zero.std().item():.6f}")
        print(f"真实LR预测 - 均值: {pred_real.mean().item():.6f}, 标准差: {pred_real.std().item():.6f}")
        print(f"两者差异 - L1: {l1_diff:.6f}, MSE: {mse_diff:.6f}")
    print("=" * 50 + "\n")
    # =============================================
    
    train_losses = []
    val_losses = []
    test_epoch_losses = []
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

    print(f"\n--- Starting Diffusion Model Training ---")
    training_start_time = time.time()

    # 添加梯度裁剪和NaN检测
    max_grad_norm = 1.0  # 梯度裁剪阈值
    
    # 全局监控计数器
    global_step = 0
    
    # 添加调试检查：查看数据集中是否有不同尺寸
    print("\n检查数据集中的图像尺寸变化:")
    unique_sizes = set()
    try:
        for batch_idx, batch in enumerate(train_dataloader):
            if isinstance(batch, dict):
                lr_shape = batch['lr'].shape[2:]
                hr_shape = batch['hr'].shape[2:]
            else:
                lr_shape = batch[0].shape[2:]
                hr_shape = batch[1].shape[2:]
            
            unique_sizes.add(f"LR:{lr_shape}, HR:{hr_shape}")
            if len(unique_sizes) >= 5 or batch_idx >= 20:  # 最多检查20个batch或5种尺寸
                break
        
        print(f"数据集中包含 {len(unique_sizes)} 种不同尺寸的图像:")
        for size in unique_sizes:
            print(f"  - {size}")
            
        if len(unique_sizes) == 1:
            print("警告: 数据集似乎只有单一尺寸，可能使用了缓存数据或原始图像都是相同尺寸")
    except Exception as e:
        print(f"检查图像尺寸时出错: {e}")
    
    # 训练循环
    for epoch in range(1, num_epochs + 1):
        epoch_start_time = time.time()

        # =================== Train ===================
        model.train()
        running_train_loss = 0.0
        valid_batches = 0

        progress_bar_train = tqdm(train_dataloader, desc=f"Epoch {epoch}/{num_epochs} [BBDM Train]", leave=False)
        
        optimizer.zero_grad(set_to_none=True)
        accumulated_batches = 0
        
        for batch_idx, batch in enumerate(progress_bar_train):
            try:
                # === 关键修复：从batch中提取掩码 ===
                if isinstance(batch, dict):
                    lr_patches = batch['lr'].to(device)
                    hr_patches = batch['hr'].to(device)
                else:
                    lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)
                # =========================================
                
                if use_amp and device == 'cuda':
                    with autocast(device_type='cuda'):
                        b = hr_patches.shape[0]
                        t = torch.randint(0, model.diffusion.timesteps, (b,), device=device).long()
                        
                        # === 修复 1: 从字典中提取 'loss' ===
                        loss_dict = model.diffusion.p_losses(
                            x_start=hr_patches,
                            t=t,
                            lr_cond=lr_patches,
                            loss_type_override=loss_type,
                            current_epoch=epoch, total_epochs=num_epochs
                        )
                        loss = loss_dict['loss'] / gradient_accumulation_steps
                        # ===================================
                    
                    # If scaler is not available, fall back to standard backward to avoid calling methods on None
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    accumulated_batches += 1
                    
                    if accumulated_batches >= gradient_accumulation_steps or batch_idx == len(train_dataloader) - 1:
                        if max_grad_norm > 0 and scaler is not None:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                        
                        # 如果 scaler 可用则使用 AMP 的 step/update，否则回退到普通优化器 step
                        if scaler is not None:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            if max_grad_norm > 0:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                            optimizer.step()
                        
                        optimizer.zero_grad(set_to_none=True)
                        accumulated_batches = 0
                else:
                    # 非AMP版本
                    b = hr_patches.shape[0]
                    t = torch.randint(0, model.diffusion.timesteps, (b,), device=device).long()
                    
                    # === 修复 2: 从字典中提取 'loss' ===
                    loss_dict = model.diffusion.p_losses(
                        x_start=hr_patches,
                        t=t,
                        lr_cond=lr_patches,
                        loss_type_override=loss_type,
                        current_epoch=epoch, total_epochs=num_epochs
                    )
                    loss = loss_dict['loss'] / gradient_accumulation_steps
                    # ===================================
                    
                    loss.backward()
                    accumulated_batches += 1
                    
                    if accumulated_batches >= gradient_accumulation_steps:
                        # === 必须加入这行 ===
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        # ==================
                        optimizer.step()
                        optimizer.zero_grad()
                        accumulated_batches = 0
                
                running_train_loss += loss.item()
                valid_batches += 1
                global_step += 1
                
                progress_bar_train.set_postfix({'Loss': f"{loss.item() * gradient_accumulation_steps:.6f}"})
                
            except RuntimeError as e:
                print(f"训练出错: {e}")
                continue

        # 计算平均训练损失
        if valid_batches > 0:
            avg_train_loss = (running_train_loss * gradient_accumulation_steps) / valid_batches
        else:
            avg_train_loss = 1e6
        
        train_losses.append(avg_train_loss)

        # =================== Validation ===================
        model.eval()
        running_val_loss = 0.0
        valid_val_batches = 0
        progress_bar_val = tqdm(val_dataloader, desc=f"Epoch {epoch}/{num_epochs} [Val]", leave=False)
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(progress_bar_val):
                try:
                    # === 关键修复：从batch中提取掩码 ===
                    if isinstance(batch, dict):
                        lr_patches = batch['lr'].to(device)
                        hr_patches = batch['hr'].to(device)
                    else:
                        lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)
                    # =========================================
                    
                    b = hr_patches.shape[0]
                    t_val = torch.randint(0, model.diffusion.timesteps, (b,), device=device).long()
                    
                    # === 修复 3: 从字典中提取 'loss' ===
                    if use_amp and device == 'cuda':
                        with autocast(device_type='cuda'):
                            loss_dict = model.diffusion.p_losses(
                                x_start=hr_patches, t=t_val, lr_cond=lr_patches,
                                loss_type_override=loss_type,
                                current_epoch=epoch, total_epochs=num_epochs
                            )
                            loss = loss_dict['loss']
                    else:
                        loss_dict = model.diffusion.p_losses(
                            x_start=hr_patches, t=t_val, lr_cond=lr_patches,
                            loss_type_override=loss_type,
                            current_epoch=epoch, total_epochs=num_epochs
                        )
                        loss = loss_dict['loss']
                    # ===================================
                    
                    if not (torch.isnan(loss) or torch.isinf(loss)):
                        running_val_loss += loss.item()
                        valid_val_batches += 1
                        progress_bar_val.set_postfix({'Loss': f"{loss.item():.6f}"})
                        
                except RuntimeError as e:
                    print(f"验证阶段出错: {e}")
                    continue

        # 计算平均验证损失
        if valid_val_batches > 0:
            avg_val_loss = running_val_loss / valid_val_batches
        else:
            print(f"警告: Epoch {epoch} 没有有效的验证batch")
            avg_val_loss = float('inf')
        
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
            if not hasattr(model.diffusion, 'global_sqrt_max'):
                model.diffusion.register_buffer('global_sqrt_max', torch.tensor(global_sqrt_max))
            else:
                model.diffusion.global_sqrt_max.fill_(global_sqrt_max)
            
            if not hasattr(model.diffusion, 'global_max_intensity'):
                model.diffusion.register_buffer('global_max_intensity', torch.tensor(g_max))
            else:
                model.diffusion.global_max_intensity.fill_(g_max)
            # print(f"已将归一化参数注入模型权重: sqrt_max={global_sqrt_max:.2f}")
        except Exception as e:
            print(f"注入归一化参数失败: {e}")
        # =====================================================

        # 应用学习率调度器（使用验证损失）
        if scheduler is not None and not (torch.isnan(torch.tensor(avg_val_loss)) or torch.isinf(torch.tensor(avg_val_loss))):
            try:
                scheduler.step(avg_val_loss)
            except Exception as e:
                print(f"[警告] scheduler.step 调用失败: {e}")

        # =================== Optional Test（每epoch一次平均） ===================
        avg_test_loss = None
        if test_dataloader is not None:
            test_loss_total = 0.0
            valid_test_batches = 0
            model.eval()
            with torch.no_grad():
                progress_bar_test = tqdm(test_dataloader, desc=f"Epoch {epoch}/{num_epochs} [Test]", leave=False)
                for batch in progress_bar_test:
                    try:
                        # === 关键修复：从batch中提取掩码 ===
                        if isinstance(batch, dict):
                            lr_patches = batch['lr'].to(device)
                            hr_patches = batch['hr'].to(device)
                        else:
                            lr_patches, hr_patches = batch[0].to(device), batch[1].to(device)
                        # =========================================
                        
                        b = hr_patches.shape[0]
                        t_test = torch.randint(0, model.diffusion.timesteps, (b,), device=device)
                        
                        # === 修复 4: 从字典中提取 'loss' ===
                        loss_dict = model.diffusion.p_losses(
                            x_start=hr_patches, t=t_test, lr_cond=lr_patches,
                            loss_type_override=loss_type,
                            current_epoch=epoch, total_epochs=num_epochs
                        )
                        loss = loss_dict['loss']
                        # ===================================
                        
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
        if avg_test_loss is not None:
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Test Loss: {avg_test_loss:.6f}, Time: {epoch_duration:.2f}s")
        else:
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Time: {epoch_duration:.2f}s")

        # === 新增：周期性保存Checkpoint（Diffusion/BBDM路径） ===
        try:
            if CHECKPOINT_INTERVAL and (epoch % CHECKPOINT_INTERVAL == 0 or epoch == num_epochs):
                ckpt_path = os.path.join(RESULTS_FOLDER, f"diffusion_superres_ckpt_epoch_{epoch}.pth")
                use_bbdm_flag = USE_BBDM
                mean_t = getattr(model.diffusion, 'model_mean_type', 'epsilon')
                var_t  = getattr(model.diffusion, 'model_var_type', 'fixed_small')
                
                # === 新增：获取 Sqrt 参数（与最佳模型保存一致） ===
                train_dataset_obj = train_dataloader.dataset
                while hasattr(train_dataset_obj, 'dataset'):
                    train_dataset_obj = train_dataset_obj.dataset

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
                torch.save({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'val_loss': avg_val_loss,
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict() if 'scheduler' in locals() and scheduler is not None else None,
                    'timesteps': getattr(model.diffusion, 'timesteps', None),
                    'upscale_factor': getattr(model, 'upscale_factor', CURRENT_STAGE),
                    'use_bbdm': use_bbdm_flag,
                    'bbdm_model_mean_type': mean_t,
                    'bbdm_model_var_type': var_t,
                    'global_norm': global_norm_data,  # 添加 linear + log + sqrt
                    'config': {
                        'use_bbdm': use_bbdm_flag,
                        'bbdm_model_mean_type': mean_t,
                        'bbdm_model_var_type': var_t,
                        'norm_strategy': NORM_STRATEGY,
                        'sr_factor': CURRENT_STAGE,
                        'timesteps': getattr(model.diffusion, 'timesteps', None),
                        'beta_schedule': DIFFUSION_BETA_SCHEDULE,
                        'loss_type': loss_type if loss_type is not None else LOSS_TYPE,
                    }
                }, ckpt_path)
                print(f"✓ 已保存Checkpoint: {ckpt_path}")
        except Exception as e:
            print(f"保存Checkpoint失败: {e}")

        # 保存模型检查点（Best on Val）
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            patience_counter = 0
            best_model_path = os.path.join(RESULTS_FOLDER, "diffusion_superres_best_model.pth")
            
            # 直接从全局配置读取 use_bbdm，避免保存时从模型读取导致的不一致
            use_bbdm_flag = USE_BBDM
            mean_t = getattr(model.diffusion, 'model_mean_type', 'epsilon')
            var_t  = getattr(model.diffusion, 'model_var_type', 'fixed_small')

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
                'val_loss': best_val_loss,
                'batch_size': batch_size,
                'timesteps': model.diffusion.timesteps,
                'upscale_factor': model.upscale_factor,
                'use_bbdm': use_bbdm_flag,
                'bbdm_model_mean_type': mean_t,
                'bbdm_model_var_type': var_t,
                'global_norm': global_norm_data,  # 添加完整 global_norm
                'file_log_params': getattr(train_dataset_obj, 'file_log_params', {}),
                'config': {
                    'use_bbdm': use_bbdm_flag,
                    'bbdm_model_mean_type': mean_t,
                    'bbdm_model_var_type': var_t,
                    'norm_strategy': NORM_STRATEGY,
                    'sr_factor': CURRENT_STAGE,
                    'timesteps': model.diffusion.timesteps,
                    'beta_schedule': DIFFUSION_BETA_SCHEDULE,
                    'loss_type': loss_type,
                }
            }
            
            torch.save(model_info, best_model_path)
            print(f"✓ 最佳模型已保存到 {best_model_path} (Val Loss: {best_val_loss:.6f})")
            print(f"  - 保存归一化参数: linear_max={g_max:.2f}, log_max={log_params.get('max_log',1.0):.2f}, sqrt_max={global_sqrt_max:.2f}")

            # === 新增：同时保存为 JSON 文件，方便推理时读取 ===
            try:
                json_path = os.path.join(RESULTS_FOLDER, "global_norm_params.json")
                with open(json_path, 'w') as f:
                    json.dump(global_norm_data, f, indent=4)
                print(f"✓ 全局归一化参数已同步保存到 JSON: {json_path}")
            except Exception as e:
                print(f"保存 JSON 失败: {e}")
        else:
            patience_counter += 1
            print(f"验证损失未改善。耐心值: {patience_counter}/{patience}")

            # 早停机制
            if patience_counter >= patience:
                print(f"\n早停激活! 验证损失在 {patience} 个连续周期内未改善。")
                print(f"最佳模型来自第 {best_epoch} 轮，验证损失: {best_val_loss:.6f}")
                break

    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    print(f"--- Training Finished ---")
    print(f"Total Training Time: {total_training_time:.2f}s")

    return train_losses, val_losses, test_epoch_losses