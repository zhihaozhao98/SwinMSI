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
from data_utils.dataset import MSIPatchDatasetOverlapping, batch_norm_collate, log_batch_norm_collate
from models.unet import UNet, UNet_4x_Progressive
from losses import compute_loss
from training import train_model, plot_loss_curves
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torch import nn, optim

# 添加混合精度训练支持，更新导入路径
from torch.amp import autocast, GradScaler

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="渐进式超分辨率重建训练")
    parser.add_argument('--stage', type=int, choices=[2, 4, 8], default=CURRENT_STAGE,
                        help='训练阶段 (2倍, 4倍 或 8倍)')
    parser.add_argument('--method', type=str, choices=['average', 'skip'], default=DOWNSAMPLE_METHOD,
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
    parser.add_argument('--norm_strategy', type=str, default=None,
                        choices=['absolute', 'patch', 'image', 'channel', 'joint_scale', 'batch', 'mixed', 'log+batch', 'log+absolute', 'patch_zsc'
                        'ore', 'patch_minmax', 'standardize'],
                        help='归一化策略')
    # 新增掩码相关参数
    parser.add_argument('--use_mask', type=bool, default=False,
                        help='是否使用掩码只计算有信号区域的损失')
    parser.add_argument('--mask_threshold', type=float, default=0.01,
                        help='判定为有信号的阈值')
    
    # 新增加速训练相关参数
    parser.add_argument('--loss_type', type=str, default=None, 
                        choices=['mse', 'mae', 'comprehensive', 'light_comprehensive', 'ssim', 'edge', 'frequency'],
                        help='损失函数类型 (light_comprehensive为不包含感知损失的轻量版)')
    parser.add_argument('--no_perceptual', action='store_true',
                        help='禁用感知损失以加速训练')
    parser.add_argument('--light_perceptual', action='store_true',
                        help='使用轻量级感知损失 (仅使用VGG浅层特征)')
    parser.add_argument('--amp', action='store_true',
                        help='使用自动混合精度(AMP)训练以提升速度')
    
    # 新增调试模式参数
    parser.add_argument('--debug', action='store_true',
                        help='启用调试模式，输出更多训练信息')
    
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
        
        # 掩码配置
        "USE_MASK": USE_MASK,
        "MASK_THRESHOLD": MASK_THRESHOLD,
        
        # 归一化配置
        "NORM_STRATEGY": NORM_STRATEGY,
        "GLOBAL_SCALE_FACTOR": GLOBAL_SCALE_FACTOR,
        
        # 数据处理参数
        "NORMALIZATION_STRATEGY": full_dataset.norm_strategy if hasattr(full_dataset, 'norm_strategy') else "unknown",
        "GLOBAL_SCALE_FACTOR": full_dataset.global_scale_factor if hasattr(full_dataset, 'global_scale_factor') else None,
        
        # patch_has_sufficient_data 参数（新增HR/LR两套参数）
        "PATCH_HR_MIN_NONZERO_RATIO": PATCH_HR_MIN_NONZERO_RATIO,
        "PATCH_HR_MIN_INTENSITY_THRESHOLD": PATCH_HR_MIN_INTENSITY_THRESHOLD,
        "PATCH_HR_MAX_INTENSITY_THRESHOLD": PATCH_HR_MAX_INTENSITY_THRESHOLD,
        "PATCH_LR_MIN_NONZERO_RATIO": PATCH_LR_MIN_NONZERO_RATIO,
        "PATCH_LR_MIN_INTENSITY_THRESHOLD": PATCH_LR_MIN_INTENSITY_THRESHOLD,
        "PATCH_LR_MAX_INTENSITY_THRESHOLD": PATCH_LR_MAX_INTENSITY_THRESHOLD,
        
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
    pretrained_weights = torch.load(pretrained_path, map_location=device, weights_only=False)
    # === 新增：兼容包含 'state_dict' 的模型文件 ===
    model_config = {}
    if isinstance(pretrained_weights, dict):
        if 'state_dict' in pretrained_weights:
            model_config = pretrained_weights.get('config', {})
            pretrained_weights = pretrained_weights['state_dict']
    
    # 获取模型当前状态字典
    model_state_dict = model.state_dict()
    
    # 筛选可用的权重（忽略尺寸不匹配的层）
    filtered_weights = {}
    mismatched_layers = []
    expected_mismatches = []  # 预期的不匹配层
    unexpected_mismatches = []  # 意外的不匹配层
    
    for name, param in pretrained_weights.items():
        if name in model_state_dict:
            if param.size() == model_state_dict[name].size():
                filtered_weights[name] = param
            else:
                mismatched_layers.append(f"{name}: 预训练尺寸 {param.size()} vs 当前尺寸 {model_state_dict[name].size()}")
                
                # 判断是否为预期的不匹配（final_upconv相关层）
                if ("final_upconv" in name and 
                    (name.endswith(".weight") or name.endswith(".bias")) and
                    ("PixelShuffle" in str(type(model)) or "9" in name or "10" in name)):
                    expected_mismatches.append(name)
                else:
                    unexpected_mismatches.append(name)
        else:
            print(f"警告: 预训练模型中的层 '{name}' 在当前模型中不存在")
    
    # 报告加载情况
    if expected_mismatches:
        print(f"\n✓ 检测到 {len(expected_mismatches)} 个预期的不匹配层（PixelShuffle相关）:")
        for layer_name in expected_mismatches:
            print(f"  - {layer_name}: 因超分辨率倍率改变而重新初始化")
        print("这是渐进式训练的正常现象。")
    
    if unexpected_mismatches:
        print(f"\n⚠️  检测到 {len(unexpected_mismatches)} 个意外的不匹配层:")
        for layer_name in unexpected_mismatches:
            matching_info = next((info for info in mismatched_layers if info.startswith(layer_name)), layer_name)
            print(f"  - {matching_info}")
        print("这些层可能需要检查模型结构是否一致。")
    
    if not expected_mismatches and not unexpected_mismatches:
        print("✓ 所有层都完美匹配！")
    
    # 加载匹配的权重
    model.load_state_dict(filtered_weights, strict=False)
    
    # 打印模型配置信息
    if model_config:
        print("\n预训练模型配置信息:")
        for key, value in model_config.items():
            print(f"  - {key}: {value}")
        
        # 如果模型中有upscale_factor属性且加载的配置中有sr_factor，则更新
        if hasattr(model, 'upscale_factor') and 'sr_factor' in model_config:
            print(f"预训练模型SR因子: {model_config['sr_factor']}，当前设置SR因子: {model.upscale_factor}")
    
    return model, len(filtered_weights), len(mismatched_layers)

def create_model():
    """根据配置创建合适的模型"""
    if USE_PROGRESSIVE_MODEL and MODEL_TYPE == 'UNet_4x_Progressive':
        print("创建UNet_4x_Progressive模型用于4x超分辨率")
        model = UNet_4x_Progressive(n_channels_in=1, n_channels_out=1, dropout_rate=DROPOUT_RATE, use_norm=False)
    else:
        print("创建标准UNet模型")
        model = UNet(n_channels_in=1, n_channels_out=1, upscale_factor=4, dropout_rate=DROPOUT_RATE, use_norm=False)
    
    return model

if __name__ == '__main__':
    # 解析命令行参数
    args = parse_args()
    
    # 更新全局配置 - 只有当命令行参数不是默认值时才更新
    if args.stage != CURRENT_STAGE or args.method != DOWNSAMPLE_METHOD:
        update_stage_config(args.stage, args.method)
    else:
        # 确保使用config.py中的设置
        print(f"使用配置文件中的设置: {CURRENT_STAGE}倍, {DOWNSAMPLE_METHOD}")
    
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
    
    if args.norm_strategy is not None:
        NORM_STRATEGY = args.norm_strategy
        print(f"使用命令行指定的归一化策略: {NORM_STRATEGY}")
    
    # 添加掩码参数处理
    USE_MASK = args.use_mask
    MASK_THRESHOLD = args.mask_threshold
    print(f"掩码设置 - 使用掩码: {USE_MASK}, 阈值: {MASK_THRESHOLD}")
    
    # 新增损失函数配置处理
    if args.loss_type is not None:
        LOSS_TYPE = args.loss_type
        print(f"使用命令行指定的损失函数: {LOSS_TYPE}")
    
    # 感知损失配置
    NO_PERCEPTUAL = args.no_perceptual
    LIGHT_PERCEPTUAL = args.light_perceptual
    if NO_PERCEPTUAL:
        print("已禁用感知损失，训练速度将提升")
    if LIGHT_PERCEPTUAL and not NO_PERCEPTUAL:
        print("使用轻量级感知损失，减少计算量")
    
    # 是否使用混合精度训练
    USE_AMP = args.amp
    if USE_AMP:
        print("启用自动混合精度训练(AMP)，可提高训练速度")
        if torch.cuda.is_available():
            # 更新GradScaler创建方式
            scaler = GradScaler(device='cuda')
        else:
            print("警告: CUDA不可用，无法使用AMP，已自动禁用")
            USE_AMP = False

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
            print(f"✓ 找到预训练模型: {PRETRAINED_MODEL_PATH}")
            # 显示渐进式训练信息
            prev_stage = CURRENT_STAGE // 2
            print(f"📈 渐进式训练: {prev_stage}倍 → {CURRENT_STAGE}倍")
            print(f"预期最终上采样层将重新初始化（因输出通道数变化: {prev_stage**2} → {CURRENT_STAGE**2}）")
    
    # 打印当前配置
    print_config()
    
    # 获取当前训练阶段的数据文件夹
    current_data_folder = get_current_data_folder()
    print(f"当前数据文件夹: {current_data_folder}")
    print(f"HR文件夹: {IMZML_FOLDER}")
    print(f"LR文件后缀: {LR_SUFFIX}")
    
    # 修改为从不同文件夹查找HR和LR文件对
    file_pairs = pair_files(current_data_folder, IMZML_FOLDER, LR_SUFFIX)
    if not file_pairs or not all(isinstance(pair, (tuple, list)) and len(pair) == 2 for pair in file_pairs):
        print(f"错误: file_pairs 为空或格式不正确。请检查数据文件夹和LR_SUFFIX设置。")
        print(f"file_pairs内容: {file_pairs}")
        exit(1)
    
    # 从file_pairs中提取HR文件路径
    hr_files = [hr_path for hr_path, _ in file_pairs]

    # 加载参考m/z值
    try:
        reference_mzs = np.load(REF_MZ_FILE)
        print(f"从 {REF_MZ_FILE} 加载了 {len(reference_mzs)} 个参考m/z峰值")
        unique_ref_mzs = np.unique(reference_mzs)
        if len(unique_ref_mzs) < len(reference_mzs):
            print(f"警告: 参考列表中发现 {len(reference_mzs) - len(unique_ref_mzs)} 个重复的m/z值。")
        reference_mzs = unique_ref_mzs
        print(f"使用 {len(reference_mzs)} 个唯一参考m/z峰值。")
        if len(reference_mzs) == 0:
            raise ValueError("加载/去重后参考m/z列表为空。")
    except FileNotFoundError:
        print(f"错误: 在 {REF_MZ_FILE} 未找到参考m/z文件")
        exit(1)
    except Exception as e:
        print(f"加载或处理参考m/z文件时出错: {e}")
        exit(1)

    # === 用户交互式选择数据加载方式（提前） ===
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
                        choice = '2'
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
                    choice = '2'
    if choice == '2':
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
                save_dir = os.path.dirname(data_save_path)
                if save_dir and not os.path.exists(save_dir):
                    create_dir = input(f"目录 {save_dir} 不存在，是否创建? [Y/n]: ").strip().lower()
                    if create_dir == '' or create_dir == 'y':
                        os.makedirs(save_dir, exist_ok=True)
                        print(f"已创建目录: {save_dir}")
            if data_save_path:
                print("\n⚠️ 警告: 数据保存可能需要较长时间")
                print(f"  • 有大量样本可能需要保存")
                print(f"  • 根据您的系统性能，这可能需要几分钟到几十分钟不等")
                print(f"  • 保存过程中请勿关闭程序")
                print(f"  • 保存路径: {data_save_path}\n")

    # === 新增：询问是否启用人工筛选 ===
    print("\n=== Patch 筛选选项 ===")
    print("1. 仅使用阈值筛选 (自动)")
    print("2. 使用人工筛选 (手动选择保留的patch)")
    while True:
        filter_choice = input("请选择筛选方式 [1/2]: ").strip()
        if filter_choice in ['1', '2']:
            break
        print("无效的选择，请输入1或2")
    manual_filter = (filter_choice == '2')

    # --- 创建数据集和数据加载器 ---
    try:        
        # 记录开始时间
        start_time = time.time()
        
        print("开始处理数据集，这可能需要一些时间...")
        
        # === 2. 传递 padding multiple 到数据集 ===
        lr_pad_multiple = 64
        hr_pad_multiple = 64 * CURRENT_STAGE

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
            save_path=data_save_path,
            lr_pad_multiple=lr_pad_multiple,
            hr_pad_multiple=hr_pad_multiple,
            manual_filter=manual_filter  # 传递人工筛选选项
        )
        
        # 计算加载/处理时间
        processing_time = time.time() - start_time
        print(f"数据处理完成，耗时: {processing_time:.2f}秒 ({processing_time/60:.2f}分钟)")
        
        # 获取训练、验证和测试子集
        train_dataset = full_dataset.get_train_dataset()
        val_dataset = full_dataset.get_val_dataset()
        test_dataset = full_dataset.get_test_dataset()
        norm_strategy = full_dataset.norm_strategy

        # ========== 随机保存部分HR-LR patch对到csv，便于人工检查 ==========
        import random
        import pandas as pd

        def save_random_patch_pairs(dataset, reference_mzs, patch_source_info, num_pairs=5, save_dir=None):
            if save_dir is None:
                save_dir = os.path.join(RESULTS_FOLDER, "patch_pair_samples")
            os.makedirs(save_dir, exist_ok=True)
            total = len(dataset)
            if total == 0:
                print("数据集为空，无法保存patch对样本。")
                return
            indices = random.sample(range(total), min(num_pairs, total))
            info_rows = []
            for idx in indices:
                sample = dataset[idx]
                lr_patch = sample['lr']
                hr_patch = sample['hr']
                
                # 保存patch到csv
                lr_csv = os.path.join(save_dir, f"pair_{idx}_LR.csv")
                hr_csv = os.path.join(save_dir, f"pair_{idx}_HR.csv")
                
                # === 新增：保存csv时在第一行写入m/z值 ===
                def save_patch_with_mz(csv_path, patch, mz):
                    import pandas as pd
                    patch_arr = patch.squeeze().cpu().numpy()
                    df = pd.DataFrame(patch_arr)
                    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
                        f.write(f"# mz={mz}\n")
                        df.to_csv(f, header=False, index=False)
                # ================================

                meta = {}
                if hasattr(dataset.dataset, "patch_source_info") and idx < len(dataset.dataset.patch_source_info):
                    src = dataset.dataset.patch_source_info[dataset.indices[idx]]
                    if isinstance(src, (tuple, list)):
                        meta['hr_file'] = os.path.basename(src[0])
                        meta['lr_file'] = os.path.basename(src[1])
                        meta['mz_idx'] = src[2] if len(src) > 2 else "unknown"
                        meta['mz'] = reference_mzs[meta['mz_idx']] if isinstance(meta['mz_idx'], int) and meta['mz_idx'] < len(reference_mzs) else "unknown"
                        meta['coord'] = src[3] if len(src) > 3 else "unknown"
                    else:
                        meta = dict.fromkeys(['hr_file', 'lr_file', 'mz_idx', 'mz', 'coord'], "unknown")
                else:
                    meta = dict.fromkeys(['hr_file', 'lr_file', 'mz_idx', 'mz', 'coord'], "unknown")

                lr_csv = os.path.join(save_dir, f"pair_{idx}_LR.csv")
                hr_csv = os.path.join(save_dir, f"pair_{idx}_HR.csv")
                save_patch_with_mz(lr_csv, lr_patch, meta['mz'])
                save_patch_with_mz(hr_csv, hr_patch, meta['mz'])
                
                # 提取meta信息
                meta = {}
                if hasattr(dataset.dataset, "patch_source_info") and idx < len(dataset.dataset.patch_source_info):
                    src = dataset.dataset.patch_source_info[dataset.indices[idx]]
                    if isinstance(src, (tuple, list)):
                        meta['hr_file'] = os.path.basename(src[0])
                        meta['lr_file'] = os.path.basename(src[1])
                        meta['mz_idx'] = src[2] if len(src) > 2 else "unknown"
                        meta['mz'] = reference_mzs[meta['mz_idx']] if isinstance(meta['mz_idx'], int) and meta['mz_idx'] < len(reference_mzs) else "unknown"
                        meta['coord'] = src[3] if len(src) > 3 else "unknown"
                    else:
                        meta = dict.fromkeys(['hr_file', 'lr_file', 'mz_idx', 'mz', 'coord'], "unknown")
                else:
                    meta = dict.fromkeys(['hr_file', 'lr_file', 'mz_idx', 'mz', 'coord'], "unknown")
                
                info_rows.append({
                    'pair_idx': idx,
                    'lr_csv': lr_csv,
                    'hr_csv': hr_csv,
                    'hr_file': meta['hr_file'],
                    'lr_file': meta['lr_file'],
                    'mz_idx': meta['mz_idx'],
                    'mz': meta['mz'],
                    'coord': meta['coord']
                })
            
            info_csv = os.path.join(save_dir, "patch_pair_info.csv")
            pd.DataFrame(info_rows).to_csv(info_csv, index=False, encoding='utf-8-sig')
            print(f"已随机保存{len(indices)}对HR-LR patch到{save_dir}，详情见patch_pair_info.csv")
        # ========== end patch pair save ==========

        # ========== 针对每个HR-LR文件对，强制保存5对patch到csv，便于人工检查 ==========
        def save_patch_pairs_per_file(full_dataset, reference_mzs, num_pairs=5, save_dir=None):
            if save_dir is None:
                save_dir = os.path.join(RESULTS_FOLDER, "patch_pair_samples_per_file")
            os.makedirs(save_dir, exist_ok=True)
            from collections import defaultdict
            import re
            filepair_to_indices = defaultdict(list)
            for idx, meta in enumerate(full_dataset.patch_source_info):
                key = (os.path.basename(meta[0]), os.path.basename(meta[1]))
                filepair_to_indices[key].append((idx, meta))
            
            info_rows = []
            for (hr_file, lr_file), idx_meta_list in filepair_to_indices.items():
                if len(idx_meta_list) >= num_pairs:
                    sampled = random.sample(idx_meta_list, num_pairs)
                else:
                    sampled = random.choices(idx_meta_list, k=num_pairs) if idx_meta_list else []
                
                for i, (idx, meta) in enumerate(sampled if sampled else range(num_pairs)):
                    if sampled and sampled[0]:
                        sample = full_dataset[idx]
                        lr_patch = sample['lr']
                        hr_patch = sample['hr']
                        mz_idx = meta[2] if len(meta) > 2 else "unknown"
                        mz_val = reference_mzs[mz_idx] if isinstance(mz_idx, int) and mz_idx < len(reference_mzs) else "unknown"
                        hr_coord = meta[3] if len(meta) > 3 else "unknown"
                        lr_coord = meta[4] if len(meta) > 4 else "unknown"
                    else:
                        lr_patch = torch.zeros((1, full_dataset.patch_size_lr, full_dataset.patch_size_lr))
                        hr_patch = torch.zeros((1, full_dataset.patch_size_hr, full_dataset.patch_size_hr))
                        mz_idx = "none"
                        mz_val = "none"
                        hr_coord = "none"
                        lr_coord = "none"

                    # --- 强化文件名安全处理 ---
                    def safe_filename(s, maxlen=60):
                        # 替换所有非字母数字为下划线，并截断
                        s = re.sub(r'[^A-Za-z0-9]+', '_', s)
                        return s[:maxlen]
                    hr_file_safe = safe_filename(hr_file)
                    lr_file_safe = safe_filename(lr_file)
                    # --------------------------------

                    lr_csv = os.path.join(save_dir, f"{hr_file_safe}__{lr_file_safe}__{i}_LR.csv")
                    hr_csv = os.path.join(save_dir, f"{hr_file_safe}__{lr_file_safe}__{i}_HR.csv")

                    os.makedirs(os.path.dirname(lr_csv), exist_ok=True)
                    os.makedirs(os.path.dirname(hr_csv), exist_ok=True)

                    # === 新增：保存csv时在第一行写入m/z值 ===
                    def save_patch_with_mz(csv_path, patch, mz):
                        import pandas as pd
                        patch_arr = patch.squeeze().cpu().numpy()
                        df = pd.DataFrame(patch_arr)
                        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
                            f.write(f"# mz={mz}\n")
                            df.to_csv(f, header=False, index=False)
                    save_patch_with_mz(lr_csv, lr_patch, mz_val)
                    save_patch_with_mz(hr_csv, hr_patch, mz_val)
                    # ================================

                    # 坐标范围信息
                    def coord_range(coord, patch_size):
                        if isinstance(coord, tuple) and len(coord) == 2:
                            y0, x0 = coord
                            y1 = y0 + patch_size - 1
                            x1 = x0 + patch_size - 1
                            return f"{y0}:{y1},{x0}:{x1}"
                        else:
                            return str(coord)
                    hr_coord_str = coord_range(hr_coord, full_dataset.patch_size_hr)
                    lr_coord_str = coord_range(lr_coord, full_dataset.patch_size_lr)

                    info_rows.append({
                        'hr_file': hr_file,
                        'lr_file': lr_file,
                        'pair_idx': i,
                        'lr_csv': lr_csv,
                        'hr_csv': hr_csv,
                        'mz_idx': mz_idx,
                        'mz': mz_val,
                        'hr_coord': hr_coord_str,
                        'lr_coord': lr_coord_str
                    })
            
            info_csv = os.path.join(save_dir, "patch_pair_info_per_file.csv")
            pd.DataFrame(info_rows).to_csv(info_csv, index=False, encoding='utf-8-sig')
            print(f"每个HR-LR文件对已强制保存{num_pairs}对patch到{save_dir}，详情见patch_pair_info_per_file.csv")

        # 只要full_dataset有patch_source_info就执行
        if hasattr(full_dataset, 'patch_source_info'):
            save_patch_pairs_per_file(full_dataset, reference_mzs, num_pairs=5)
        else:
            print("当前数据集不支持提取patch元信息，跳过每文件对patch保存。")
        # ========== end patch pair save per file ==========

        # 创建DataLoader
        num_workers = 4
        # 根据归一化策略决定是否使用自定义的collate_fn
        if norm_strategy == 'batch':
            collate_fn = batch_norm_collate
        elif norm_strategy == 'log+batch':
            collate_fn = log_batch_norm_collate
        else:
            collate_fn = None  # 使用默认的collate_fn
        
        train_dataloader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True,
            num_workers=num_workers, pin_memory=True if DEVICE == 'cuda' else False,
            collate_fn=collate_fn,
            prefetch_factor=2  # 限制每个 worker 预取数据量，默认 2
        )
        val_dataloader = DataLoader(
            val_dataset, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=num_workers, pin_memory=True if DEVICE == 'cuda' else False,
            collate_fn=collate_fn,
            prefetch_factor=2
        )
        test_dataloader = DataLoader(
            test_dataset, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=num_workers, pin_memory=True if DEVICE == 'cuda' else False,
            collate_fn=collate_fn,
            prefetch_factor=2
        )
    
        print(f"创建了数据加载器:")
        print(f" - 训练集: {len(train_dataset)} 样本, {len(train_dataloader)} 批次")
        print(f" - 验证集: {len(val_dataset)} 样本, {len(val_dataloader)} 批次")
        print(f" - 测试集: {len(test_dataset)} 样本, {len(test_dataloader)} 批次")
    
    except ValueError as e:
        print(f"创建数据集或DataLoader时出错: {e}")
        print(f"file_pairs长度: {len(file_pairs)}，内容: {file_pairs}")
        import pandas as pd
        from collections import defaultdict

        # 由于full_dataset未定义，需提前定义为None
        full_dataset = None
        try:
            class Dummy:
                pass
            full_dataset = Dummy()
            full_dataset.file_pairs = file_pairs
            full_dataset.reference_mzs = reference_mzs
            # 这里尝试获取shape信息
            from data_utils.imzml_processing import load_imzml_to_cube
            full_dataset.original_shapes_hr = {}
            full_dataset.original_shapes_lr = {}
            for hr_path, lr_path in file_pairs:
                hr_cube, hr_h, hr_w = load_imzml_to_cube(hr_path, reference_mzs)
                lr_cube, lr_h, lr_w = load_imzml_to_cube(lr_path, reference_mzs)
                full_dataset.original_shapes_hr[hr_path] = (hr_h, hr_w, len(reference_mzs))
                full_dataset.original_shapes_lr[lr_path] = (lr_h, lr_w, len(reference_mzs))
        except Exception as _:
            pass

        if full_dataset and hasattr(full_dataset, 'file_pairs') and hasattr(full_dataset, 'reference_mzs'):
            info_rows = []
            # 这里补充理论patch坐标范围
            for hr_path, lr_path in full_dataset.file_pairs:
                hr_file = os.path.basename(hr_path)
                lr_file = os.path.basename(lr_path)
                hr_shape = full_dataset.original_shapes_hr.get(hr_path, None)
                lr_shape = full_dataset.original_shapes_lr.get(lr_path, None)
                if hr_shape and lr_shape:
                    hr_h, hr_w, _ = hr_shape
                    lr_h, lr_w, _ = lr_shape
                    # 计算理论patch位置
                    hr_rows = max(0, (hr_h - PATCH_SIZE_HR) // STEP_HR + 1)
                    hr_cols = max(0, (hr_w - PATCH_SIZE_HR) // STEP_HR + 1)
                    lr_rows = max(0, (lr_h - PATCH_SIZE_LR) // STEP_LR + 1)
                    lr_cols = max(0, (lr_w - PATCH_SIZE_LR) // STEP_LR + 1)
                    for mz_idx, mz in enumerate(full_dataset.reference_mzs):
                        # 只输出前几个理论patch坐标（如前5个），避免csv过大
                        for i in range(min(5, hr_rows)):
                            for j in range(min(5, hr_cols)):
                                hr_y0 = i * STEP_HR
                                hr_x0 = j * STEP_HR
                                hr_y1 = hr_y0 + PATCH_SIZE_HR - 1
                                hr_x1 = hr_x0 + PATCH_SIZE_HR - 1
                                # 理论对应LR patch位置
                                lr_y0 = i * STEP_LR if i < lr_rows else None
                                lr_x0 = j * STEP_LR if j < lr_cols else None
                                lr_y1 = lr_y0 + PATCH_SIZE_LR - 1 if lr_y0 is not None else None
                                lr_x1 = lr_x0 + PATCH_SIZE_LR - 1 if lr_x0 is not None else None
                                info_rows.append({
                                    'hr_file': hr_file,
                                    'lr_file': lr_file,
                                    'mz_idx': mz_idx,
                                    'mz': mz,
                                    'hr_shape': hr_shape,
                                    'lr_shape': lr_shape,
                                    'hr_patch_range': f"{hr_y0}:{hr_y1},{hr_x0}:{hr_x1}",
                                    'lr_patch_range': f"{lr_y0}:{lr_y1},{lr_x0}:{lr_x1}"
                                })
                else:
                    for mz_idx, mz in enumerate(full_dataset.reference_mzs):
                        info_rows.append({
                            'hr_file': hr_file,
                            'lr_file': lr_file,
                            'mz_idx': mz_idx,
                            'mz': mz,
                            'hr_shape': hr_shape,
                            'lr_shape': lr_shape,
                            'hr_patch_range': "",
                            'lr_patch_range': ""
                        })
            info_csv = os.path.join(RESULTS_FOLDER, "patch_theoretical_info_with_coords.csv")
            pd.DataFrame(info_rows).to_csv(info_csv, index=False, encoding='utf-8-sig')
            print(f"已保存所有文件对的m/z和理论patch坐标信息到: {info_csv}")
        exit(1)
    except Exception as e:
        print(f"数据集/DataLoader创建过程中发生意外错误: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

    # --- 初始化模型 ---
    model = create_model()
    model.to(DEVICE)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    # --- 如果是渐进式训练，加载预训练模型 ---
    if PROGRESSIVE_TRAINING and PRETRAINED_MODEL_PATH:
        print(f"加载预训练模型: {PRETRAINED_MODEL_PATH}")
        try:
            model, num_matched, num_mismatched = load_model_with_mismatch_handler(
                model, PRETRAINED_MODEL_PATH, DEVICE
            )
            print(f"成功加载预训练模型: {num_matched} 个匹配层, {num_mismatched} 个不匹配层")
            print(f"加载后模型SR因子: {model.upscale_factor}")  # 新增：打印加载后的SR因子
        except Exception as e:
            print(f"加载预训练模型时出错: {e}")
            print("将从头开始训练模型。")
            # 继续执行，但不使用预训练模型
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # --- 训练模型 ---
    try:
        # 将混合精度训练参数传递给train_model
        train_losses, val_losses, test_losses = train_model(
            model,
            train_dataloader,
            val_dataloader,
            optimizer,
            NUM_EPOCHS,
            DEVICE,
            test_dataloader,
            loss_type=LOSS_TYPE,
            norm_strategy=norm_strategy,  # 这里确保传递归一化策略
            global_scale_factor=full_dataset.global_scale_factor,  # 这里确保传递全局缩放因子
            use_mask=USE_MASK,  # 添加掩码参数
            mask_threshold=MASK_THRESHOLD,  # 添加掩码阈值参数
            no_perceptual=NO_PERCEPTUAL,  # 是否禁用感知损失
            light_perceptual=LIGHT_PERCEPTUAL,  # 是否使用轻量级感知损失
            use_amp=USE_AMP,  # 是否使用混合精度训练
            scaler=scaler if USE_AMP else None,  # 梯度缩放器
            debug=args.debug  # 添加调试模式参数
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
    # 保存包含元数据的模型
    torch.save({
        'state_dict': model.state_dict(),
        'config': {
            'norm_strategy': NORM_STRATEGY,
            'global_scale_factor': GLOBAL_SCALE_FACTOR,
            'sr_factor': CURRENT_STAGE,  # 超分辨率因子
            'patch_size_lr': PATCH_SIZE_LR,
            'patch_size_hr': PATCH_SIZE_HR,
            'downsample_method': DOWNSAMPLE_METHOD,
            'loss_type': LOSS_TYPE,
        }
    }, final_model_save_path)
    print(f"最终模型已保存到 {final_model_save_path}")
    
    best_model_path = os.path.join(RESULTS_FOLDER, "unet_superres_best_model.pth")
    # 保存包含元数据的最佳模型
    torch.save({
        'state_dict': model.state_dict(),
        'config': {
            'norm_strategy': NORM_STRATEGY,
            'global_scale_factor': GLOBAL_SCALE_FACTOR,
            'sr_factor': CURRENT_STAGE,
            'patch_size_lr': PATCH_SIZE_LR,
            'patch_size_hr': PATCH_SIZE_HR,
            'downsample_method': DOWNSAMPLE_METHOD,
            'loss_type': LOSS_TYPE,
        }
    }, best_model_path)
    # 同时复制一个带倍率标记的最佳模型
    best_model_with_stage_path = os.path.join(RESULTS_FOLDER, f"unet_superres_x{CURRENT_STAGE}_best.pth")
    try:
        import shutil
        shutil.copy2(best_model_path, best_model_with_stage_path)
        print(f"最佳验证模型已复制到 {best_model_with_stage_path} (验证损失: {min(val_losses):.6f})")
    except Exception as e:
        print(f"复制最佳模型时出错: {e}")

    # --- 绘制损失曲线 ---
    loss_plot_path = os.path.join(RESULTS_FOLDER, f"training_loss_curves_x{CURRENT_STAGE}.png")
    plot_loss_curves(train_losses, val_losses, test_losses, loss_plot_path)

    # --- 在测试集上评估最终模型 ---
    print("\n--- 开始在测试集上评估最终模型 ---")
    # 加载最佳模型进行最终评估
    best_model_path = os.path.join(RESULTS_FOLDER, "unet_superres_best_model.pth")
    if os.path.exists(best_model_path):
        print(f"加载最佳验证模型: {best_model_path}")
        model_info = torch.load(best_model_path, map_location=DEVICE)
        if isinstance(model_info, dict) and 'state_dict' in model_info:
            model.load_state_dict(model_info['state_dict'])
        else:
            model.load_state_dict(model_info)
    else:
        print("警告: 未找到最佳验证模型文件，将使用训练结束时的最终模型进行评估。")
    
    model.eval()  # 设置模型为评估模式
    test_loss = 0.0
    with torch.no_grad():
        progress_bar_test = tqdm(test_dataloader, desc="评估测试集", leave=False)
        for batch in progress_bar_test:
            if isinstance(batch, dict):
                lr_patches = batch['lr']
                hr_patches = batch['hr']
                meta = batch.get('meta', None)
            else:
                lr_patches, hr_patches = batch[:2]
                meta = None
            # 推理时标准化
            if NORM_STRATEGY == 'standardize' and meta is not None:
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
            lr_patches = lr_patches.to(DEVICE)
            hr_patches = hr_patches.to(DEVICE)
            outputs = model(lr_patches)
            # === 修复：自动裁剪或填充 outputs 和 hr_patches 到相同空间尺寸 ===
            out_shape = outputs.shape
            tgt_shape = hr_patches.shape
            if out_shape[2:] != tgt_shape[2:]:
                min_h = min(out_shape[2], tgt_shape[2])
                min_w = min(out_shape[3], tgt_shape[3])
                outputs_for_loss = outputs[..., :min_h, :min_w]
                hr_for_loss = hr_patches[..., :min_h, :min_w]
            else:
                outputs_for_loss = outputs
                hr_for_loss = hr_patches
            loss = compute_loss(outputs_for_loss, hr_for_loss, loss_type=LOSS_TYPE)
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
        
        # 确保最佳模型路径正确
        original_best_model_path = os.path.join(RESULTS_FOLDER, "unet_superres_best_model.pth")
        all_folder_best_model_path = os.path.join("D:\\metaspace data\\all", "unet_superres_best_model.pth")
        
        # 先检查RESULTS_FOLDER中是否有最佳模型
        best_model_with_stage_path = os.path.join(RESULTS_FOLDER, f"unet_superres_x{CURRENT_STAGE}_best.pth")
        
        # 如果RESULTS_FOLDER中没有，则检查all文件夹
        if not os.path.exists(original_best_model_path) and os.path.exists(all_folder_best_model_path):
            print(f"在默认位置未找到最佳模型，但在D:\\metaspace data\\all找到。正在复制...")
            try:
                import shutil
                shutil.copy2(all_folder_best_model_path, best_model_with_stage_path)
                print(f"已从替代位置复制最佳模型到: {best_model_with_stage_path}")
            except Exception as e:
                print(f"复制最佳模型时出错: {e}")
                best_model_with_stage_path = None
        
        if os.path.exists(best_model_with_stage_path):
            print("或使用最佳验证模型:")
            print(f"python main.py --stage {next_stage} --method {DOWNSAMPLE_METHOD} --progressive --model_path \"{best_model_with_stage_path}\"")
        
    print("--- 脚本执行完毕 ---")

    # 创建DataLoader后，插入如下代码块进行可视化检查
    import matplotlib.pyplot as plt
    # === 新增：设置matplotlib字体为中文（如SimHei），避免中文乱码 ===
    import matplotlib
    try:
        matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        matplotlib.rcParams['axes.unicode_minus'] = False
    except Exception as e:
        print(f"设置matplotlib中文字体失败: {e}")

    # 如果启用调试模式，降低学习率以提高稳定性
    if args.debug:
        LEARNING_RATE = min(LEARNING_RATE, 1e-5)  # 调试模式下使用更低的学习率
        print(f"调试模式: 调整学习率为 {LEARNING_RATE}")