import torch
import time
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from losses import compute_loss, edge_aware_loss
from config import RESULTS_FOLDER, LOSS_TYPE, PATIENCE
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast, GradScaler

import inspect

def _rebuild_optimizer_and_scheduler(old_optimizer, model, scheduler_args):
    """
    更稳健地重建 optimizer（包含 model.parameters()）与 ReduceLROnPlateau scheduler。
    会按优化器 __init__ 的签名过滤 defaults/param_group 里的无关键，避免未知参数报错。
    返回: new_optimizer, new_scheduler
    """
    opt_cls = old_optimizer.__class__

    # 收集候选超参数：优先 defaults，缺失再从第一个 param_group 补齐
    defaults = dict(getattr(old_optimizer, 'defaults', {}) or {})
    pg0 = old_optimizer.param_groups[0] if old_optimizer.param_groups else {}
    for k in ('lr', 'betas', 'eps', 'weight_decay', 'amsgrad'):
        if k not in defaults and k in pg0:
            defaults[k] = pg0[k]

    # 过滤：只保留优化器 __init__ 接受的参数（去掉 self/params）
    try:
        sig = inspect.signature(opt_cls.__init__)
        valid_keys = {p.name for p in sig.parameters.values()
                      if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
        valid_keys.discard('self'); valid_keys.discard('params')
        filtered = {k: v for k, v in defaults.items() if k in valid_keys}
    except Exception as e:
        print(f"[警告] 解析优化器签名失败（{opt_cls.__name__}）：{e}，退回原 defaults。")
        filtered = defaults

    # 尝试用过滤后的 kwargs 重建
    try:
        new_optimizer = opt_cls(model.parameters(), **filtered)
    except Exception as e:
        # 兜底仅用 lr
        print(f"[警告] 用过滤后的参数重建 {opt_cls.__name__} 失败: {e}。退回仅使用 lr。")
        lr = filtered.get('lr', defaults.get('lr', 1e-4))
        new_optimizer = opt_cls(model.parameters(), lr=lr)

    # 重建 scheduler
    try:
        new_scheduler = optim.lr_scheduler.ReduceLROnPlateau(new_optimizer, **scheduler_args)
    except Exception as e:
        print(f"[警告] 重建 ReduceLROnPlateau 失败: {e}。scheduler=None。")
        new_scheduler = None

    return new_optimizer, new_scheduler

def train_model(model, train_dataloader, val_dataloader, optimizer, num_epochs, device, test_dataloader=None, 
                loss_type='L1', norm_strategy=None, global_scale_factor=None, use_mask=False, 
                mask_threshold=0.01, no_perceptual=False, light_perceptual=False, use_amp=False, scaler=None, debug=False):
    """使用改进的训练策略训练模型"""
    # 如果没有指定损失类型，使用全局配置
    if loss_type is None:
        loss_type = LOSS_TYPE
        
    model.to(device)
    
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
    
    # 如果启用AMP但未提供scaler，创建一个
    if use_amp and scaler is None and device == 'cuda':
        scaler = GradScaler(device='cuda')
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
        lr_sample = sample_batch['lr'][:1]  # 取一个样本
        hr_sample = sample_batch['hr'][:1]
    else:
        lr_sample, hr_sample = sample_batch[0][:1], sample_batch[1][:1]
    
    lr_sample = lr_sample.to(device)
    model.eval()
    with torch.no_grad():
        output_sample = model(lr_sample)
    
    print(f"输入尺寸: {lr_sample.shape}")
    print(f"输出尺寸: {output_sample.shape}")
    print(f"目标尺寸: {hr_sample.shape}")
    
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
        optimizer, 'min', patience=scheduler_args['patience'], factor=scheduler_args['factor'],
        min_lr=scheduler_args['min_lr']  # 移除 verbose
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
            lr_patches = lr_patches.to(device); hr_patches = hr_patches.to(device)

            optimizer.zero_grad(set_to_none=True)
            try:
                outputs = model(lr_patches)
                
                # 关键修复：对齐空间尺寸（裁剪到最小尺寸）
                if outputs.shape[2:] != hr_patches.shape[2:]:
                    min_h = min(outputs.shape[2], hr_patches.shape[2])
                    min_w = min(outputs.shape[3], hr_patches.shape[3])
                    outputs = outputs[..., :min_h, :min_w]
                    hr_patches = hr_patches[..., :min_h, :min_w]
                
                # 计算损失
                loss = compute_loss(outputs, hr_patches, loss_type=loss_type, 
                                  use_mask=use_mask, mask_threshold=mask_threshold,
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
                
                # 反向传播
                loss.backward()
                
                # === 梯度检查和裁剪 ===
                # 检查梯度是否包含NaN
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
                                nan_count = torch.isnan(param.grad).sum().item()
                                inf_count = torch.isinf(param.grad).sum().item()
                                print(f"  {name}: NaN={nan_count}, Inf={inf_count}")
                    continue
                
                # 梯度裁剪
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
                if isinstance(batch, dict):
                    lr_patches = batch['lr']
                    hr_patches = batch['hr']
                    meta = batch.get('meta', None)
                else:
                    lr_patches, hr_patches = batch[:2]
                    meta = None
                
                if norm_strategy == 'standardize' and meta is not None:
                    if isinstance(meta, list):
                        lr_list, hr_list = [], []
                        batch_len = len(meta)
                        n = min(batch_len, lr_patches.shape[0])
                        for i in range(n):
                            m = meta[i]
                            if isinstance(m, dict) and 'mean' in m and 'std' in m:
                                mean = m['mean']
                                std = m['std']
                                lr_list.append((lr_patches[i] - mean) / (std + 1e-8))
                                hr_list.append((hr_patches[i] - mean) / (std + 1e-8))
                            else:
                                lr_list.append(lr_patches[i])
                                hr_list.append(hr_patches[i])
                        lr_patches = torch.stack(lr_list)
                        hr_patches = torch.stack(hr_list)
                    elif isinstance(meta, dict) and 'mean' in meta and 'std' in meta:
                        mean = meta['mean']
                        std = meta['std']
                        lr_patches = (lr_patches - mean) / (std + 1e-8)
                        hr_patches = (hr_patches - mean) / (std + 1e-8)
                
                lr_patches = lr_patches.to(device)
                hr_patches = hr_patches.to(device)

                # 验证阶段的数据检查
                if torch.isnan(lr_patches).any() or torch.isnan(hr_patches).any():
                    continue

                if torch.isinf(lr_patches).any() or torch.isinf(hr_patches).any():
                    continue

                try:
                    # 验证时也可以使用混合精度，但不需要梯度
                    if use_amp and device == 'cuda':
                        with autocast(device_type='cuda'):
                            outputs = model(lr_patches)
                            if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                                continue
                            loss = compute_loss(outputs, hr_patches, loss_type=loss_type,
                                               use_mask=use_mask, mask_threshold=mask_threshold,
                                               no_perceptual=no_perceptual, light_perceptual=light_perceptual)
                    else:
                        outputs = model(lr_patches)
                        
                        if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                            continue
                        
                        # === 不再需要手动调整尺寸 ===
                        loss = compute_loss(outputs, hr_patches, loss_type=loss_type,
                                          use_mask=use_mask, mask_threshold=mask_threshold,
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
                for batch in test_dataloader:
                    try:
                        if isinstance(batch, dict):
                            lr_patches = batch.get('lr'); hr_patches = batch.get('hr')
                        else:
                            lr_patches, hr_patches = batch[:2]
                        lr_patches = lr_patches.to(device); hr_patches = hr_patches.to(device)
                        outputs = model(lr_patches)
                        # 尺寸对齐（保险起见）
                        if outputs.shape[2:] != hr_patches.shape[2:]:
                            min_h = min(outputs.shape[2], hr_patches.shape[2])
                            min_w = min(outputs.shape[3], hr_patches.shape[3])
                            outputs = outputs[..., :min_h, :min_w]
                            hr_patches = hr_patches[..., :min_h, :min_w]
                        loss = compute_loss(outputs, hr_patches, loss_type=loss_type)
                        if not (torch.isnan(loss) or torch.isinf(loss)):
                            test_loss_total += loss.item()
                            valid_test_batches += 1
                    except RuntimeError as e:
                        print(f"测试阶段出错: {e}")
                        continue
            if valid_test_batches > 0:
                avg_test_loss = test_loss_total / valid_test_batches
                test_epoch_losses.append(avg_test_loss)
            else:
                test_epoch_losses.append(float('nan'))

        # 打印本轮汇总（包含Test Loss）
        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        if avg_test_loss is not None:
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Test Loss: {avg_test_loss:.6f}, Time: {epoch_duration:.2f}s")
        else:
            print(f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Time: {epoch_duration:.2f}s")

        # 保存模型检查点
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            patience_counter = 0
            best_model_path = os.path.join(RESULTS_FOLDER, "unet_superres_best_model.pth")
            
            model_info = {
                'state_dict': model.state_dict(),
                'norm_strategy': norm_strategy,
                'global_scale_factor': global_scale_factor,
                'epoch': epoch + 1,
                'val_loss': best_val_loss,
                'batch_size': batch_size,
                'model_config': {
                    'uses_groupnorm': True,
                    'stable_for_small_batch': True
                }
            }
            torch.save(model_info, best_model_path)
            print(f"验证损失改善。已将最佳模型(归一化策略:{norm_strategy}, batch_size:{batch_size})保存到 {best_model_path}")
        else:
            patience_counter += 1
            print(f"验证损失未改善。耐心值: {patience_counter}/{patience}")

            # 早停机制
            if patience_counter >= patience:
                print(f"\n早停激活! 验证损失在 {patience} 个连续周期内未改善。")
                print(f"最佳模型来自第 {best_epoch+1} 轮，验证损失: {best_val_loss:.6f}")
                break

        if len(val_losses) > 0:
            val_epoch_loss = sum(val_losses) / len(val_losses)
            try:
                best_val = best_val_loss  # 若变量存在则打印
            except NameError:
                best_val = None
            msg = f"本轮验证损失: {val_epoch_loss:.6f}"
            if isinstance(best_val, (int, float)):
                msg += f" | 当前最佳: {best_val:.6f}"
            print(msg)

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