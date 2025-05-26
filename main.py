import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import os
import sys
import torch
import numpy as np
import gc
import time
import csv
from datetime import datetime

# 导入自定义模块
from config import *
from data_utils.imzml_processing import pair_files
from data_utils.dataset import MSIPatchDatasetOverlapping, batch_norm_collate
from models.unet import UNet
from losses import compute_loss
from training import train_model, plot_loss_curves
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torch import nn, optim

# 以下只列出需要修改的函数部分

def save_training_parameters(save_path=None):
    """收集并保存所有训练相关的超参数到CSV文件"""
    if save_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(IMZML_FOLDER, f"training_parameters_{timestamp}.csv")
    
    # 收集所有可配置参数
    parameters = {
        # 基础路径配置
        "IMZML_FOLDER": IMZML_FOLDER,
        "REF_MZ_FILE": REF_MZ_FILE,
        "LR_SUFFIX": LR_SUFFIX,
        
        # 数据处理配置
        "DOWNSAMPLE_FACTOR": DOWNSAMPLE_FACTOR,
        "PATCH_SIZE_LR": PATCH_SIZE_LR,
        "PATCH_SIZE_HR": PATCH_SIZE_HR,
        "STEP_FACTOR": STEP_FACTOR,
        "STEP_LR": STEP_LR,
        "STEP_HR": STEP_HR,
        "MAX_PATCHES_PER_FILE": MAX_PATCHES_PER_FILE,
        "MZ_CHANNEL_BATCH_SIZE": MZ_CHANNEL_BATCH_SIZE,
        
        # 数据集划分配置
        "TRAIN_RATIO": TRAIN_RATIO,
        "VAL_RATIO": VAL_RATIO,
        "RANDOM_SEED": RANDOM_SEED,
        
        # 训练配置
        "BATCH_SIZE": BATCH_SIZE,
        "LEARNING_RATE": LEARNING_RATE,
        "NUM_EPOCHS": NUM_EPOCHS,
        "DEVICE": str(DEVICE),
        "LOSS_TYPE": LOSS_TYPE,
        
        # 归一化配置
        "NORM_STRATEGY": NORM_STRATEGY,
        "GLOBAL_SCALE_FACTOR": GLOBAL_SCALE_FACTOR,
        
        # 数据处理参数
        "NORMALIZATION_STRATEGY": full_dataset.norm_strategy if hasattr(full_dataset, 'norm_strategy') else "unknown",
        "GLOBAL_SCALE_FACTOR": full_dataset.global_scale_factor if hasattr(full_dataset, 'global_scale_factor') else None,
        
        # patch_has_sufficient_data 参数 (从patch_operations.py中提取)
        "PATCH_MIN_NONZERO_RATIO": 0.0001,  # 默认值，如果修改过请更新
        "PATCH_MIN_INTENSITY_THRESHOLD": 1e-7,  # 默认值，如果修改过请更新
        
        # 模型结构信息
        "MODEL_TYPE": "UNet",
        "MODEL_BILINEAR": True,
        "MODEL_DROPOUT": 0.3,
        "MODEL_PARAMS_COUNT": sum(p.numel() for p in model.parameters() if p.requires_grad),
        
        # 训练结果
        "TRAINED_EPOCHS": len(train_losses),
        "BEST_VAL_LOSS": min(val_losses) if val_losses else float('nan'),
        "FINAL_TEST_LOSS": test_losses[-1] if test_losses else float('nan'),
        
        # 时间戳
        "RUN_TIMESTAMP": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # 写入CSV文件
    try:
        with open(save_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value"])
            for key, value in parameters.items():
                writer.writerow([key, value])
        print(f"训练参数已保存到: {save_path}")
    except Exception as e:
        print(f"保存训练参数时出错: {e}")
        # 尝试备用路径
        backup_path = os.path.join(os.path.expanduser("~"), "training_params.csv")
        try:
            with open(backup_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Parameter", "Value"])
                for key, value in parameters.items():
                    writer.writerow([key, value])
            print(f"训练参数已保存到备用路径: {backup_path}")
        except Exception as e2:
            print(f"备用路径保存也失败: {e2}")

if __name__ == '__main__':
    try:
        reference_mzs = np.load(REF_MZ_FILE)
        print(f"Loaded reference m/z list with {len(reference_mzs)} peaks from {REF_MZ_FILE}")
        # Ensure m/z values are unique if needed
        unique_ref_mzs = np.unique(reference_mzs)
        if len(unique_ref_mzs) < len(reference_mzs):
            print(f"Warning: Found {len(reference_mzs) - len(unique_ref_mzs)} duplicate m/z values in the reference list.")
        reference_mzs = unique_ref_mzs # Use unique values
        print(f"Using {len(reference_mzs)} unique reference m/z peaks.")
        if len(reference_mzs) == 0:
            raise ValueError("Reference m/z list is empty after loading/uniquifying.")

    except FileNotFoundError:
        print(f"Error: Reference m/z file not found at {REF_MZ_FILE}")
        exit(1)
    except Exception as e:
        print(f"Error loading or processing reference m/z file: {e}")
        exit(1)

    file_pairs = pair_files(IMZML_FOLDER, LR_SUFFIX)
    if not file_pairs:
        print("No HR/LR file pairs found. Exiting.")
        exit(1)

    # === 新增：用户交互式选择数据加载方式 ===
    print("\n=== 数据加载选项 ===")
    print("1. 从之前保存的预处理数据加载")
    print("2. 重新处理数据")
    
    while True:
        choice = input("请选择数据加载方式 [1/2]: ").strip()
        if choice in ['1', '2']:
            break
        print("无效的选择，请输入1或2")
    
    data_load_path = None
    data_save_path = None
    
    if choice == '1':
        # 用户选择加载已处理的数据
        print("\n您选择了从预处理数据加载。")
        default_path = os.path.join(IMZML_FOLDER, f"preprocessed_data_df{DOWNSAMPLE_FACTOR}.pkl")
        
        if os.path.exists(default_path):
            use_default = input(f"检测到默认路径的数据文件：{default_path}\n是否使用此文件? [Y/n]: ").strip().lower()
            if use_default == '' or use_default == 'y':
                data_load_path = default_path
                print(f"将使用默认路径: {data_load_path}")
            else:
                data_load_path = input("请输入预处理数据文件的路径: ").strip()
                if not os.path.exists(data_load_path):
                    print(f"警告: 指定的文件 {data_load_path} 不存在！")
                    retry = input("是否重新输入路径? [Y/n]: ").strip().lower()
                    if retry == '' or retry == 'y':
                        data_load_path = input("请输入预处理数据文件的路径: ").strip()
                    else:
                        print("将重新处理数据。")
                        choice = '2'  # 重置为重新处理数据的选项
        else:
            print(f"未找到默认路径下的数据文件: {default_path}")
            data_load_path = input("请输入预处理数据文件的路径: ").strip()
            if not os.path.exists(data_load_path):
                print(f"警告: 指定的文件 {data_load_path} 不存在！")
                retry = input("是否重新输入路径? [Y/n]: ").strip().lower()
                if retry == '' or retry == 'y':
                    data_load_path = input("请输入预处理数据文件的路径: ").strip()
                else:
                    print("将重新处理数据。")
                    choice = '2'  # 重置为重新处理数据的选项
    
    if choice == '2':
        # 用户选择重新处理数据
        print("\n您选择了重新处理数据。")
        save_choice = input("处理完成后是否保存预处理数据以便将来使用? [Y/n]: ").strip().lower()
        if save_choice == '' or save_choice == 'y':
            default_save_path = os.path.join(IMZML_FOLDER, f"preprocessed_data_df{DOWNSAMPLE_FACTOR}.pkl")
            print(f"默认保存路径: {default_save_path}")
            use_default_save = input("是否使用此默认路径? [Y/n]: ").strip().lower()
            if use_default_save == '' or use_default_save == 'y':
                data_save_path = default_save_path
            else:
                data_save_path = input("请输入保存路径: ").strip()
                # 确保目录存在
                save_dir = os.path.dirname(data_save_path)
                if save_dir and not os.path.exists(save_dir):
                    create_dir = input(f"目录 {save_dir} 不存在，是否创建? [Y/n]: ").strip().lower()
                    if create_dir == '' or create_dir == 'y':
                        os.makedirs(save_dir, exist_ok=True)
                        print(f"已创建目录: {save_dir}")
            
            # 添加保存警告提示
            if data_save_path:
                print("\n⚠️ 警告: 数据保存可能需要较长时间")
                print(f"  • 有大量样本(可能超过80万个)需要保存")
                print(f"  • 根据您的系统性能，这可能需要几分钟到几十分钟不等")
                print(f"  • 保存过程中请勿关闭程序")
                print(f"  • 保存路径: {data_save_path}\n")
    
    # --- 创建数据集和数据加载器 ---
    try:
        # 实例化主数据集，包括归一化策略和加载/保存路径
        # norm_strategy = 'absolute'
        # print(f"使用归一化策略: {norm_strategy}")
        
        # 记录开始时间
        start_time = time.time()
        
        print("开始处理数据集，这可能需要一些时间...")
        
        full_dataset = MSIPatchDatasetOverlapping(
            file_pairs, reference_mzs,
            PATCH_SIZE_LR, PATCH_SIZE_HR,
            STEP_LR, STEP_HR, DOWNSAMPLE_FACTOR,
            train_ratio=TRAIN_RATIO,
            val_ratio=VAL_RATIO,
            random_seed=RANDOM_SEED,
            norm_strategy=NORM_STRATEGY,  # 使用config中定义的归一化策略
            global_scale_factor=GLOBAL_SCALE_FACTOR,  # 使用config中定义的全局缩放因子
            load_path=data_load_path,
            save_path=data_save_path
        )
        
        # 计算加载/处理时间
        processing_time = time.time() - start_time
        print(f"数据处理完成，耗时: {processing_time:.2f}秒 ({processing_time/60:.2f}分钟)")
        
        # 如果保存操作正在进行或完成，提供反馈
        if data_save_path:
            print(f"如果数据保存看起来卡住了，请耐心等待。大量数据保存可能需要几分钟到几十分钟。")
            print(f"保存文件到: {data_save_path}")
    
        # 获取训练、验证和测试子集
        train_dataset = full_dataset.get_train_dataset()
        val_dataset = full_dataset.get_val_dataset()
        test_dataset = full_dataset.get_test_dataset()
        norm_strategy = full_dataset.norm_strategy
        # 创建DataLoader
        num_workers = 0
        # 根据归一化策略决定是否使用自定义的collate_fn
        collate_fn = batch_norm_collate if norm_strategy == 'batch' else None
        
        train_dataloader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
            num_workers=num_workers, pin_memory=True if DEVICE=='cuda' else False,
            collate_fn=collate_fn
        )
        
        val_dataloader = DataLoader(
            val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
            num_workers=num_workers, pin_memory=True if DEVICE=='cuda' else False,
            collate_fn=collate_fn
        )
        
        test_dataloader = DataLoader(
            test_dataset, batch_size=BATCH_SIZE, shuffle=False, 
            num_workers=num_workers, pin_memory=True if DEVICE=='cuda' else False,
            collate_fn=collate_fn
        )
    
        print(f"创建了数据加载器:")
        print(f" - 训练集: {len(train_dataset)} 样本, {len(train_dataloader)} 批次")
        print(f" - 验证集: {len(val_dataset)} 样本, {len(val_dataloader)} 批次")
        print(f" - 测试集: {len(test_dataset)} 样本, {len(test_dataloader)} 批次")
    
    except ValueError as e:
        print(f"创建数据集或DataLoader时出错: {e}")
        exit(1)
    except Exception as e:
        print(f"数据集/DataLoader创建过程中发生意外错误: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

    # --- Initialize Model, Criterion, Optimizer ---
    model = UNet(n_channels_in=1, n_channels_out=1, bilinear=True, dropout_p=0.3).to(DEVICE)
    # Check model parameter count
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {num_params:,}")

    # 移除这里的 criterion 定义
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # --- Train the Model ---
    try:
        train_losses, val_losses, test_losses = train_model(
            model,
            train_dataloader,
            val_dataloader,
            optimizer,
            NUM_EPOCHS,
            DEVICE,
            test_dataloader
        )
    except Exception as e:
        print(f"\n训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        error_model_save_path = os.path.join(IMZML_FOLDER, "unet_superres_model_ERROR.pth")
        torch.save(model.state_dict(), error_model_save_path)
        print(f"因错误中断训练，当前模型状态已保存到 {error_model_save_path}")
        exit(1)

    # --- Save the Final Model ---
    # Note: The best model based on validation loss was already saved during training
    final_model_save_path = os.path.join(IMZML_FOLDER, "unet_superres_model_final.pth")
    torch.save(model.state_dict(), final_model_save_path)
    print(f"最终模型已保存到 {final_model_save_path}")
    print(f"最佳验证模型保存在 unet_superres_best_model.pth (验证损失: {min(val_losses):.6f})")

    # --- Plot Loss Curves ---
    loss_plot_path = os.path.join(IMZML_FOLDER, "training_validation_loss_curves.png")
    # 使用已定义的plot_loss_curves函数代替重复代码
    plot_loss_curves(train_losses, val_losses, test_losses, loss_plot_path)

    # --- Final Evaluation on Test Set ---
    print("\n--- 开始在测试集上评估最终模型 ---")
    # Load the best model for final evaluation
    best_model_path = os.path.join(IMZML_FOLDER, "unet_superres_best_model.pth")
    if os.path.exists(best_model_path):
         print(f"加载最佳验证模型: {best_model_path}")
         model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    else:
         print("警告: 未找到最佳验证模型文件，将使用训练结束时的最终模型进行评估。")
         # model already contains the final state

    model.eval() # Set model to evaluation mode
    test_loss = 0.0
    with torch.no_grad():
        progress_bar_test = tqdm(test_dataloader, desc="评估测试集", leave=False)
        for lr_patches, hr_patches in progress_bar_test:
            lr_patches = lr_patches.to(DEVICE)
            hr_patches = hr_patches.to(DEVICE)

            outputs = model(lr_patches)
            # 使用全局损失类型
            loss = compute_loss(outputs, hr_patches, loss_type=LOSS_TYPE)
            test_loss += loss.item()
            progress_bar_test.set_postfix({'Loss': f"{loss.item():.6f}"})

    if len(test_dataloader) > 0:
         avg_test_loss = test_loss / len(test_dataloader)
         print(f"\n测试集上的最终平均损失 (MSE): {avg_test_loss:.6f}")
    else:
         print("测试集为空，无法计算测试损失。")

    save_training_parameters()
    print("--- 脚本执行完毕 ---")