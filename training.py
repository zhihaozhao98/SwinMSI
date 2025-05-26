import torch
import time
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from losses import compute_loss, edge_aware_loss
from config import IMZML_FOLDER, LOSS_TYPE
import torch.nn.functional as F
import torch.optim as optim

# --- 多尺度监督训练 ---
def multi_scale_training(model, lr_patches, hr_patches, loss_type, device):
    """
    在多个尺度上训练模型，增强模型泛化能力和全局一致性
    """
    # 原始尺度的损失
    lr_patches = lr_patches.to(device)
    hr_patches = hr_patches.to(device)
    
    outputs = model(lr_patches)
    loss_original = compute_loss(outputs, hr_patches, loss_type=loss_type)
    
    # 缩小尺度的损失（关注全局特征）
    scale_factor = 0.5
    lr_small = F.interpolate(lr_patches, scale_factor=scale_factor, mode='bilinear')
    hr_small = F.interpolate(hr_patches, scale_factor=scale_factor, mode='bilinear')
    
    outputs_small = model(lr_small)
    loss_small = compute_loss(outputs_small, hr_small, loss_type=loss_type)
    
    # 边缘强调损失
    loss_edge = edge_aware_loss(outputs, hr_patches)
    
    # 总损失
    total_loss = loss_original + 0.5 * loss_small + 0.3 * loss_edge
    
    return total_loss, outputs

# --- 修改train_model函数，使用改进的训练策略 ---
def train_model(model, train_dataloader, val_dataloader, optimizer, num_epochs, device, test_dataloader=None, loss_type=None):
    """使用改进的训练策略训练模型"""
    # 如果没有指定损失类型，使用全局配置
    if loss_type is None:
        loss_type = LOSS_TYPE
        
    model.to(device)
    train_losses = []
    val_losses = []
    test_losses = []
    best_val_loss = float('inf')
    
    # 早停相关变量
    patience = 15
    patience_counter = 0
    best_epoch = 0
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', patience=5, factor=0.5, verbose=True
    )

    total_train_steps = len(train_dataloader)
    total_val_steps = len(val_dataloader)

    print(f"\n--- Starting Training with loss type: {loss_type} ---")
    training_start_time = time.time()

    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        model.train()
        running_train_loss = 0.0

        # 训练循环
        progress_bar_train = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", leave=False)
        for i, (lr_patches, hr_patches) in enumerate(progress_bar_train):
            lr_patches = lr_patches.to(device)
            hr_patches = hr_patches.to(device)

            optimizer.zero_grad()
            
            # 前向传播和损失计算
            if random.random() < 0.3:  # 30%的概率使用多尺度训练
                loss, outputs = multi_scale_training(model, lr_patches, hr_patches, loss_type, device)
            else:
                outputs = model(lr_patches)
                loss = compute_loss(outputs, hr_patches, loss_type=loss_type)
            
            # 反向传播
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item()
            progress_bar_train.set_postfix({'Loss': f"{loss.item():.6f}"})

        avg_train_loss = running_train_loss / total_train_steps
        train_losses.append(avg_train_loss)

        # 验证循环
        model.eval()  # Set model to evaluation mode
        running_val_loss = 0.0
        progress_bar_val = tqdm(val_dataloader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]", leave=False)
        with torch.no_grad():  # Disable gradient calculations for validation
            for lr_patches, hr_patches in progress_bar_val:
                lr_patches = lr_patches.to(device)
                hr_patches = hr_patches.to(device)

                outputs = model(lr_patches)
                # 确保验证时使用与训练相同的损失类型
                loss = compute_loss(outputs, hr_patches, loss_type=loss_type)
                running_val_loss += loss.item()
                progress_bar_val.set_postfix({'Loss': f"{loss.item():.6f}"})

        avg_val_loss = running_val_loss / total_val_steps
        val_losses.append(avg_val_loss)

        # 应用学习率调度器
        scheduler.step(avg_val_loss)

        # 测试集评估
        if test_dataloader is not None:
            test_loss_total = 0.0
            model.eval()
            with torch.no_grad():
                for lr_patches, hr_patches in test_dataloader:
                    lr_patches = lr_patches.to(device)
                    hr_patches = hr_patches.to(device)
                    outputs = model(lr_patches)
                    # 确保测试时使用与训练相同的损失类型
                    loss = compute_loss(outputs, hr_patches, loss_type=loss_type)
                    test_loss_total += loss.item()
            avg_test_loss = test_loss_total / len(test_dataloader)
            test_losses.append(avg_test_loss)

        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time

        print(f"Epoch [{epoch+1}/{num_epochs}] - "
              f"Train Loss: {avg_train_loss:.6f}, "
              f"Val Loss: {avg_val_loss:.6f}, "
              f"Time: {epoch_duration:.2f}s")

        # 保存模型检查点
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            patience_counter = 0
            best_model_path = os.path.join(IMZML_FOLDER, "unet_superres_best_model.pth")
            torch.save(model.state_dict(), best_model_path)
            print(f"Validation loss improved. Saved best model to {best_model_path}")
        else:
            patience_counter += 1
            print(f"Validation loss did not improve. Patience: {patience_counter}/{patience}")

            # 早停机制
            if patience_counter >= patience:
                print(f"\n早停激活! 验证损失在 {patience} 个连续周期内未改善。")
                print(f"最佳模型来自第 {best_epoch+1} 轮，验证损失: {best_val_loss:.6f}")
                break

    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    print(f"--- Training Finished ---")
    print(f"Total Training Time: {total_training_time:.2f}s")

    return train_losses, val_losses, test_losses

# --- 修改后的损失曲线绘制函数 ---
def plot_loss_curves(train_losses, val_losses, test_losses=None, save_path=None):
    """Plots the training, validation, and optionally test loss curves."""
    print("开始绘制损失曲线...")
    try:
        epochs = range(1, len(train_losses) + 1)
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, train_losses, 'bo-', label='Training Loss')
        plt.plot(epochs, val_losses, 'ro-', label='Validation Loss')
        if test_losses:
            plt.plot(epochs, test_losses, 'go-', label='Test Loss')
        plt.title('Training, Validation and Test Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        if save_path:
            # 首先确保目录存在
            save_dir = os.path.dirname(save_path)
            if save_dir and not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)
                print(f"创建目录: {save_dir}")
                
            # 保存图像
            try:
                plt.savefig(save_path, dpi=300)
                print(f"损失曲线已保存到: {save_path}")
            except Exception as e:
                print(f"保存损失曲线图像时出错: {e}")
                print(f"尝试使用不同路径...")
                alt_path = os.path.join(os.path.expanduser("~"), "loss_curve.png")
                try:
                    plt.savefig(alt_path, dpi=300)
                    print(f"损失曲线已保存到备用路径: {alt_path}")
                except Exception as e2:
                    print(f"备用路径保存也失败: {e2}")
            
            # 保存CSV数据
            try:
                csv_path = save_path.replace('.png', '.csv')
                with open(csv_path, 'w') as f:
                    f.write("epoch,train_loss,val_loss" + (",test_loss" if test_losses else "") + "\n")
                    for i, (train_loss, val_loss) in enumerate(zip(train_losses, val_losses)):
                        line = f"{i+1},{train_loss},{val_loss}"
                        if test_losses and i < len(test_losses):
                            line += f",{test_losses[i]}"
                        f.write(line + "\n")
                print(f"损失数据已保存到: {csv_path}")
            except Exception as e:
                print(f"保存CSV数据时出错: {e}")
                print(f"尝试使用不同路径...")
                alt_csv_path = os.path.join(os.path.expanduser("~"), "loss_data.csv")
                try:
                    with open(alt_csv_path, 'w') as f:
                        f.write("epoch,train_loss,val_loss" + (",test_loss" if test_losses else "") + "\n")
                        for i, (train_loss, val_loss) in enumerate(zip(train_losses, val_losses)):
                            line = f"{i+1},{train_loss},{val_loss}"
                            if test_losses and i < len(test_losses):
                                line += f",{test_losses[i]}"
                            f.write(line + "\n")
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