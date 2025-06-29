import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import os
import sys
import torch
import numpy as np
import gc
import time
import csv
import argparse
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

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="渐进式超分辨率重建训练")
    parser.add_argument('--stage', type=int, choices=[2, 4, 8], default=2,
                        help='训练阶段 (2倍, 4倍 或 8倍)')
    parser.add_argument('--method', type=str, choices=['average', 'skip'], default='skip',
                        help='下采样方法 (average 或 skip)')
    parser.add_argument('--progressive', action='store_true', 
                        help='启用渐进式训练 (加载上一阶段模型)')
    parser.add_argument('--model_path', type=str, default=None,
                        help='预训练模型路径 (如果不指定但启用渐进式训练，将自动查找)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='训练轮数 (如不指定则使用配置文件中的默认值)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='批次大小 (如不指定则使用配置文件中的默认值)')
    parser.add_argument('--lr', type=float, default=None,
                        help='学习率 (如不指定则使用配置文件中的默认值)')
    return parser.parse_args()

def save_training_parameters(save_path=None):
    """收集并保存所有训练相关的超参数到CSV文件"""
    if save_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(RESULTS_FOLDER, f"training_parameters_{timestamp}.csv")
    
    # 收集所有可配置参数
    parameters = {
        # 基础路径配置
        "IMZML_FOLDER": get_current_data_folder(),
        "REF_MZ_FILE": REF_MZ_FILE,
        "LR_SUFFIX": LR_SUFFIX,
        
        # 渐进式训练配置
        "PROGRESSIVE_TRAINING": PROGRESSIVE_TRAINING,
        "CURRENT_STAGE": CURRENT_STAGE,
        "PRETRAINED_MODEL_PATH": PRETRAINED_MODEL_PATH,
        
        # 数据处理配置
        "DOWNSAMPLE_FACTOR": DOWNSAMPLE_FACTOR,
        "DOWNSAMPLE_METHOD": DOWNSAMPLE_METHOD,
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
        
        # patch_has_sufficient_data 参数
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

def find_pretrained_model(stage):
    """根据当前阶段自动寻找上一阶段的模型文件"""
    if stage == 2:
        return None  # 2倍阶段没有前置模型
    
    prev_stage = stage // 2  # 获取上一个阶段 (4->2, 8->4)
    prev_folder = os.path.join(BASE_FOLDER, f"results_x{prev_stage}_{DOWNSAMPLE_METHOD}")
    
    # 寻找最佳模型
    best_model_path = os.path.join(prev_folder, "unet_superres_best_model.pth")
    if os.path.exists(best_model_path):
        return best_model_path
    
    # 寻找最终模型
    final_model_path = os.path.join(prev_folder, "unet_superres_model_final.pth")
    if os.path.exists(final_model_path):
        return final_model_path
    
    return None

def load_model_with_mismatch_handler(model, pretrained_path, device):
    """
    加载预训练模型，处理最后一层参数可能不匹配的问题
    """
    # 加载预训练权重
    pretrained_weights = torch.load(pretrained_path, map_location=device)
    
    # 获取模型当前状态字典
    model_state_dict = model.state_dict()
    
    # 筛选可用的权重（忽略尺寸不匹配的层）
    filtered_weights = {}
    mismatched_layers = []
    
    for name, param in pretrained_weights.items():
        if name in model_state_dict:
            if param.size() == model_state_dict[name].size():
                filtered_weights[name] = param
            else:
                mismatched_layers.append(f"{name}: 预训练尺寸 {param.size()} vs 当前尺寸 {model_state_dict[name].size()}")
                if "final_upsample" not in name:  # 如果不是最终上采样层，记录警告
                    print(f"警告: 非上采样层参数不匹配: {name}")
        else:
            print(f"警告: 预训练模型中的层 '{name}' 在当前模型中不存在")
    
    # 报告加载情况
    if mismatched_layers:
        print(f"\n检测到 {len(mismatched_layers)} 个不匹配的层:")
        for layer in mismatched_layers:
            print(f"  - {layer}")
        print(f"这些层将使用随机初始化权重。这在渐进式训练中是正常的，因为上采样层会随着阶段变化。\n")
    
    # 加载匹配的权重
    model.load_state_dict(filtered_weights, strict=False)
    
    return model, len(filtered_weights), len(mismatched_layers)

if __name__ == '__main__':
    # 解析命令行参数
    args = parse_args()
    
    # 更新全局配置
    update_stage_config(args.stage, args.method)
    
    # 设置渐进式训练标志
    PROGRESSIVE_TRAINING = args.progressive
    
    # 更新其他可选参数
    if args.epochs is not None:
        NUM_EPOCHS = args.epochs
        print(f"使用命令行指定的训练轮数: {NUM_EPOCHS}")
    
    if args.batch_size is not None:
        BATCH_SIZE = args.batch_size
        print(f"使用命令行指定的批次大小: {BATCH_SIZE}")
    
    if args.lr is not None:
        LEARNING_RATE = args.lr
        print(f"使用命令行指定的学习率: {LEARNING_RATE}")
    
    # 如果启用渐进式训练，确定预训练模型路径
    if PROGRESSIVE_TRAINING:
        if args.model_path:
            PRETRAINED_MODEL_PATH = args.model_path
        else:
            PRETRAINED_MODEL_PATH = find_pretrained_model(CURRENT_STAGE)
            
        if not PRETRAINED_MODEL_PATH or not os.path.exists(PRETRAINED_MODEL_PATH):
            print(f"警告: 未找到预训练模型。将从头开始训练 {CURRENT_STAGE}倍 模型。")
            PROGRESSIVE_TRAINING = False
        else:
            print(f"找到预训练模型: {PRETRAINED_MODEL_PATH}")
    
    # 打印当前配置
    print_config()
    
    try:
        # 加载参考m/z值
        reference_mzs = np.load(REF_MZ_FILE)
        print(f"从 {REF_MZ_FILE} 加载了 {len(reference_mzs)} 个参考m/z峰值")
        # 确保m/z值唯一
        unique_ref_mzs = np.unique(reference_mzs)
        if len(unique_ref_mzs) < len(reference_mzs):
            print(f"警告: 参考列表中发现 {len(reference_mzs) - len(unique_ref_mzs)} 个重复的m/z值。")
        reference_mzs = unique_ref_mzs  # 使用唯一值
        print(f"使用 {len(reference_mzs)} 个唯一参考m/z峰值。")
        if len(reference_mzs) == 0:
            raise ValueError("加载/去重后参考m/z列表为空。")

    except FileNotFoundError:
        print(f"错误: 在 {REF_MZ_FILE} 未找到参考m/z文件")
        exit(1)
    except Exception as e:
        print(f"加载或处理参考m/z文件时出错: {e}")
        exit(1)

    # 获取当前训练阶段的数据文件夹
    current_data_folder = get_current_data_folder()
    print(f"当前数据文件夹: {current_data_folder}")
    print(f"HR文件夹: {IMZML_FOLDER}")
    print(f"LR文件后缀: {LR_SUFFIX}")
    
    # 修改为从不同文件夹查找HR和LR文件对
    file_pairs = pair_files(current_data_folder, IMZML_FOLDER, LR_SUFFIX)
    if not file_pairs:
        print(f"在文件夹 {current_data_folder} 中未找到与 {IMZML_FOLDER} 中对应的HR/LR文件对。退出。")
        exit(1)
    
    # === 用户交互式选择数据加载方式 ===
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
        default_path = os.path.join(RESULTS_FOLDER, f"preprocessed_data_df{DOWNSAMPLE_FACTOR}.pkl")
        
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
            default_save_path = os.path.join(RESULTS_FOLDER, f"preprocessed_data_df{DOWNSAMPLE_FACTOR}.pkl")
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
                print(f"  • 有大量样本可能需要保存")
                print(f"  • 根据您的系统性能，这可能需要几分钟到几十分钟不等")
                print(f"  • 保存过程中请勿关闭程序")
                print(f"  • 保存路径: {data_save_path}\n")
    
    # --- 创建数据集和数据加载器 ---
    try:        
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
            norm_strategy=NORM_STRATEGY,
            global_scale_factor=GLOBAL_SCALE_FACTOR,
            downsample_method=DOWNSAMPLE_METHOD,
            load_path=data_load_path,
            save_path=data_save_path
        )
        
        # 计算加载/处理时间
        processing_time = time.time() - start_time
        print(f"数据处理完成，耗时: {processing_time:.2f}秒 ({processing_time/60:.2f}分钟)")
        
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

    # --- 初始化模型 ---
    model = UNet(n_channels_in=1, n_channels_out=1, bilinear=True, dropout_p=0.3).to(DEVICE)
    
    # 检查模型参数量
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {num_params:,}")

    # --- 如果是渐进式训练，加载预训练模型 ---
    if PROGRESSIVE_TRAINING and PRETRAINED_MODEL_PATH:
        print(f"加载预训练模型: {PRETRAINED_MODEL_PATH}")
        try:
            model, num_matched, num_mismatched = load_model_with_mismatch_handler(
                model, PRETRAINED_MODEL_PATH, DEVICE
            )
            print(f"成功加载预训练模型: {num_matched} 个匹配层, {num_mismatched} 个不匹配层")
        except Exception as e:
            print(f"加载预训练模型时出错: {e}")
            print("将从头开始训练模型。")
            # 继续执行，但不使用预训练模型
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # --- 训练模型 ---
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
        error_model_save_path = os.path.join(RESULTS_FOLDER, "unet_superres_model_ERROR.pth")
        torch.save(model.state_dict(), error_model_save_path)
        print(f"因错误中断训练，当前模型状态已保存到 {error_model_save_path}")
        exit(1)

    # --- 保存最终模型 ---
    # 注意: 基于验证损失的最佳模型已在训练过程中保存
    final_model_save_path = os.path.join(RESULTS_FOLDER, f"unet_superres_x{CURRENT_STAGE}_final.pth")
    torch.save(model.state_dict(), final_model_save_path)
    print(f"最终模型已保存到 {final_model_save_path}")
    
    best_model_path = os.path.join(RESULTS_FOLDER, "unet_superres_best_model.pth")
    if os.path.exists(best_model_path):
        # 同时复制一个带倍率标记的最佳模型
        best_model_with_stage_path = os.path.join(RESULTS_FOLDER, f"unet_superres_x{CURRENT_STAGE}_best.pth")
        try:
            import shutil
            shutil.copy2(best_model_path, best_model_with_stage_path)
            print(f"最佳验证模型已复制到 {best_model_with_stage_path} (验证损失: {min(val_losses):.6f})")
        except Exception as e:
            print(f"复制最佳模型时出错: {e}")
    else:
        print("警告: 未找到最佳验证模型文件")

    # --- 绘制损失曲线 ---
    loss_plot_path = os.path.join(RESULTS_FOLDER, f"training_loss_curves_x{CURRENT_STAGE}.png")
    plot_loss_curves(train_losses, val_losses, test_losses, loss_plot_path)

    # --- 在测试集上评估最终模型 ---
    print("\n--- 开始在测试集上评估最终模型 ---")
    # 加载最佳模型进行最终评估
    best_model_path = os.path.join(RESULTS_FOLDER, "unet_superres_best_model.pth")
    if os.path.exists(best_model_path):
        print(f"加载最佳验证模型: {best_model_path}")
        model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    else:
        print("警告: 未找到最佳验证模型文件，将使用训练结束时的最终模型进行评估。")
    
    model.eval()  # 设置模型为评估模式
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
        print(f"\n测试集上的最终平均损失: {avg_test_loss:.6f}")
    else:
        print("测试集为空，无法计算测试损失。")

    save_training_parameters()
    
    # 添加下一阶段的训练建议
    if CURRENT_STAGE < 8:
        next_stage = CURRENT_STAGE * 2
        print(f"\n--- 渐进式训练下一步 ---")
        print(f"当前完成了 {CURRENT_STAGE}倍 超分辨率模型训练")
        print(f"要训练 {next_stage}倍 模型，请使用以下命令:")
        print(f"python main.py --stage {next_stage} --method {DOWNSAMPLE_METHOD} --progressive --model_path \"{final_model_save_path}\"")
        print("或使用最佳验证模型:")
        print(f"python main.py --stage {next_stage} --method {DOWNSAMPLE_METHOD} --progressive --model_path \"{best_model_with_stage_path}\"")
        
    print("--- 脚本执行完毕 ---")