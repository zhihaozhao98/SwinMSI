# 添加环境变量设置，解决OpenMP和多进程相关错误
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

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
from config import (
    CURRENT_STAGE,
    DOWNSAMPLE_METHOD,
    DOWNSAMPLE_FACTOR,  # 新增
    PROGRESSIVE_TRAINING,
    PRETRAINED_MODEL_PATH,
    REF_MZ_FILE,
    IMZML_FOLDER,
    BASE_FOLDER,  # 新增
    LR_SUFFIX,
    PATCH_SIZE_LR,
    PATCH_SIZE_HR,
    STEP_FACTOR,
    STEP_LR,
    STEP_HR,
    MAX_PATCHES_PER_FILE,
    MZ_CHANNEL_BATCH_SIZE,
    TRAIN_RATIO,
    VAL_RATIO,
    RANDOM_SEED,
    DEVICE,
    DROPOUT_RATE,
    USE_DIFFUSION,
    DIFFUSION_TIMESTEPS,
    DIFFUSION_BETA_SCHEDULE,
    NORM_STRATEGY,
    GLOBAL_SCALE_FACTOR,
    LOSS_TYPE,
    USE_WHOLE_IMAGE_MODE,
    USE_PROGRESSIVE_MODEL,  # 新增
    MODEL_TYPE,  # 新增
    RESULTS_FOLDER,  # 新增
    NUM_EPOCHS,  # 新增
    BATCH_SIZE,  # 新增
    LEARNING_RATE,  # 新增
    PATIENCE,  # 新增
    get_current_data_folder,  # 新增
    update_stage_config,  # 新增
    print_config,  # 新增
    # 新增Patch筛选参数
    PATCH_HR_MIN_NONZERO_RATIO,
    PATCH_HR_MIN_INTENSITY_THRESHOLD,
    PATCH_HR_MAX_INTENSITY_THRESHOLD,
    PATCH_LR_MIN_NONZERO_RATIO,
    PATCH_LR_MIN_INTENSITY_THRESHOLD,
    PATCH_LR_MAX_INTENSITY_THRESHOLD,
    DISABLE_PERCEPTUAL_LOSS,
    USE_LIGHTWEIGHT_PERCEPTUAL,
    USE_AUTO_MIXED_PRECISION,
    # BBDM 相关配置
    USE_BBDM,
    BBDM_MODEL_MEAN_TYPE,
    BBDM_MODEL_VAR_TYPE,
)

from data_utils.imzml_processing import pair_files
from data_utils.dataset import MSIPatchDatasetOverlapping, batch_norm_collate, log_batch_norm_collate
from training import train_model, train_diffusion_model, plot_loss_curves
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torch import nn, optim

# 添加混合精度训练支持，更新导入路径
from torch.amp.grad_scaler import GradScaler

# 新增
import platform
import multiprocessing as mp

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
    # 修复：USE_MASK和MASK_THRESHOLD不在config.py中，设置默认值
    parser.add_argument('--use_mask', action='store_true', default=False,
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
    
    # 新增强制重新处理数据的参数
    parser.add_argument('--force_reprocess', action='store_true',
                        help='强制重新处理数据，不使用缓存')
    # 新增 DataLoader 稳定性相关参数
    parser.add_argument('--workers', type=int, default=None,
                        help='DataLoader workers 数量(默认: Windows=0, 其他平台=min(4, cpu//2))')
    parser.add_argument('--timeout', type=int, default=300,
                        help='DataLoader 超时(秒)，防止卡住时无限等待')
    parser.add_argument('--no_pin_memory', action='store_true',
                        help='禁用 pin_memory')
    parser.add_argument('--persistent_workers', action='store_true',
                        help='开启持久 workers(仅当 workers>0 时生效)')
    return parser.parse_args()

def save_training_parameters(save_path=None, full_dataset=None, model=None, 
                            train_losses=None, val_losses=None, test_losses=None,
                            loss_type=None, use_mask=None, mask_threshold=None,
                            no_perceptual=None, light_perceptual=None, use_amp=None,
                            lambda_grad=None, lambda_fft=None, lambda_tv=None):
    """收集并保存所有训练相关的超参数到CSV文件，包括损失函数相关参数"""
    if save_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(RESULTS_FOLDER, f"training_parameters_{timestamp}.csv")
    
    # === 导入 config 里的损失参数 ===
    from config import (
        LOSS_TYPE, LAMBDA_GRAD, LAMBDA_FFT, LAMBDA_TV,
        DISABLE_PERCEPTUAL_LOSS, USE_LIGHTWEIGHT_PERCEPTUAL, USE_AUTO_MIXED_PRECISION
    )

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
        "LR_PAD_MULTIPLE": 16,
        "HR_PAD_MULTIPLE": 16 * CURRENT_STAGE,
        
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
        
        # patch筛选参数
        "PATCH_HR_MIN_NONZERO_RATIO": PATCH_HR_MIN_NONZERO_RATIO,
        "PATCH_HR_MIN_INTENSITY_THRESHOLD": PATCH_HR_MIN_INTENSITY_THRESHOLD,
        "PATCH_HR_MAX_INTENSITY_THRESHOLD": PATCH_HR_MAX_INTENSITY_THRESHOLD,
        "PATCH_LR_MIN_NONZERO_RATIO": PATCH_LR_MIN_NONZERO_RATIO,
        "PATCH_LR_MIN_INTENSITY_THRESHOLD": PATCH_LR_MIN_INTENSITY_THRESHOLD,
        "PATCH_LR_MAX_INTENSITY_THRESHOLD": PATCH_LR_MAX_INTENSITY_THRESHOLD,
        
        # ===== 损失函数相关参数 =====
        "LAMBDA_GRAD": LAMBDA_GRAD,
        "LAMBDA_FFT": LAMBDA_FFT,
        "LAMBDA_TV": LAMBDA_TV,
        "DISABLE_PERCEPTUAL_LOSS": DISABLE_PERCEPTUAL_LOSS,
        "USE_LIGHTWEIGHT_PERCEPTUAL": USE_LIGHTWEIGHT_PERCEPTUAL,
        "USE_AUTO_MIXED_PRECISION": USE_AUTO_MIXED_PRECISION,
        # 训练时传入的损失相关参数（优先覆盖）
        "TRAIN_LOSS_TYPE": loss_type if loss_type is not None else LOSS_TYPE,
        "TRAIN_USE_MASK": use_mask,
        "TRAIN_MASK_THRESHOLD": mask_threshold,
        "TRAIN_NO_PERCEPTUAL": no_perceptual,
        "TRAIN_LIGHT_PERCEPTUAL": light_perceptual,
        "TRAIN_USE_AMP": use_amp,
        "TRAIN_LAMBDA_GRAD": lambda_grad if lambda_grad is not None else LAMBDA_GRAD,
        "TRAIN_LAMBDA_FFT": lambda_fft if lambda_fft is not None else LAMBDA_FFT,
        "TRAIN_LAMBDA_TV": lambda_tv if lambda_tv is not None else LAMBDA_TV,
        # 时间戳
        "RUN_TIMESTAMP": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # 添加可选参数（如果提供）
    if full_dataset is not None:
        parameters["NORMALIZATION_STRATEGY"] = full_dataset.norm_strategy if hasattr(full_dataset, 'norm_strategy') else "unknown"
        parameters["GLOBAL_SCALE_FACTOR_DATASET"] = full_dataset.global_scale_factor if hasattr(full_dataset, 'global_scale_factor') else None
    
    if model is not None:
        parameters["MODEL_TYPE"] = type(model).__name__
        parameters["MODEL_PARAMS_COUNT"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    if train_losses is not None:
        parameters["TRAINED_EPOCHS"] = len(train_losses)
    if val_losses is not None and val_losses:
        parameters["BEST_VAL_LOSS"] = min(val_losses)
    if test_losses is not None and test_losses:
        parameters["FINAL_TEST_LOSS"] = test_losses[-1]
    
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
    model = None  # 先初始化，保证在任何分支都有定义
    if USE_DIFFUSION:
        print("创建扩散超分辨率模型(2通道输入)")
        from models.unet import DiffusionSuperResolution
        
        model = DiffusionSuperResolution(
            n_channels_out=1,
            upscale_factor=DOWNSAMPLE_FACTOR,
            dropout_rate=DROPOUT_RATE,
            timesteps=DIFFUSION_TIMESTEPS,
            beta_schedule=DIFFUSION_BETA_SCHEDULE,
            use_bbdm=USE_BBDM,
            model_mean_type=BBDM_MODEL_MEAN_TYPE,
            model_var_type=BBDM_MODEL_VAR_TYPE
        )
    return model

def setup_user_interactions():
    """处理所有用户交互选项"""
    # === 数据加载选项 ===
    print("\n=== 数据加载选项 ===")
    print("1. 从之前保存的预处理数据加载")
    print("2. 重新处理数据")
    while True:
        choice = input("请选择数据加载方式 [1/2]: ").strip()
        if choice in ['1', '2']:
            break
        print("无效的选择，请输入1或2")
    
    data_load_path, data_save_path = None, None
    manual_filter = False
    
    if choice == '1':
        data_load_path = get_data_load_path()
        if not data_load_path:
            choice = '2'
    
    if choice == '2':
        data_save_path = get_data_save_path()
        
        # 只有选择重新处理数据时才询问是否进行人工筛选
        print("\n=== Patch 筛选选项 ===")
        print("1. 仅使用阈值筛选 (自动)")
        print("2. 使用人工筛选 (手动选择保留的patch)")
        while True:
            filter_choice = input("请选择筛选方式 [1/2]: ").strip()
            if filter_choice in ['1', '2']:
                break
            print("无效的选择，请输入1或2")
        
        manual_filter = (filter_choice == '2')
    
    return data_load_path, data_save_path, manual_filter

def get_data_load_path():
    """获取数据加载路径"""
    print("\n您选择了从预处理数据加载。")
    default_path = os.path.join(RESULTS_FOLDER, f"preprocessed_data_df{DOWNSAMPLE_FACTOR}.pkl")
    
    if os.path.exists(default_path):
        use_default = input(f"检测到默认路径的数据文件：{default_path}\n是否使用此文件? [Y/n]: ").strip().lower()
        if use_default == '' or use_default == 'y':
            print(f"将使用默认路径: {default_path}")
            return default_path
    
    # 手动输入路径
    data_load_path = input("请输入预处理数据文件的路径: ").strip()
    if not os.path.exists(data_load_path):
        print(f"警告: 指定的文件 {data_load_path} 不存在！")
        retry = input("是否重新输入路径? [Y/n]: ").strip().lower()
        if retry == '' or retry == 'y':
            return input("请输入预处理数据文件的路径: ").strip()
        else:
            print("将重新处理数据。")
            return None
    return data_load_path

def get_data_save_path():
    """获取数据保存路径"""
    print("\n您选择了重新处理数据。")
    save_choice = input("处理完成后是否保存预处理数据以便将来使用? [Y/n]: ").strip().lower()
    if save_choice not in ['', 'y']:
        return None
    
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
        print("  • 根据您的系统性能，这可能需要几分钟到几十分钟不等")
        print(f"  • 保存路径: {data_save_path}\n")
    
    return data_save_path

def save_sample_patches(full_dataset, reference_mzs):
    """保存样本patch对用于检查"""
    if not hasattr(full_dataset, 'patch_source_info'):
        print("当前数据集不支持提取patch元信息，跳过patch保存。")
        return
    
    import random
    import pandas as pd
    from collections import defaultdict
    import re
    
    save_dir = os.path.join(RESULTS_FOLDER, "patch_pair_samples_per_file")
    os.makedirs(save_dir, exist_ok=True)
    
    # 按文件对分组
    filepair_to_indices = defaultdict(list)
    for idx, meta in enumerate(full_dataset.patch_source_info):
        key = (os.path.basename(meta[0]), os.path.basename(meta[1]))
        filepair_to_indices[key].append((idx, meta))
    
    info_rows = []
    def _align_hr_to_lr_factor(lr_patch_t, hr_patch_t, factor):
        """统一HR尺寸到 LR*factor，支持裁剪、插值、轻微pad。"""
        import torch
        import torch.nn.functional as F
        lr_h, lr_w = lr_patch_t.shape[-2:]
        target_h = lr_h * factor
        target_w = lr_w * factor
        hr_h, hr_w = hr_patch_t.shape[-2:]
        # 已匹配
        if hr_h == target_h and hr_w == target_w:
            return hr_patch_t
        # HR 大于目标 → 居中裁剪
        if hr_h >= target_h and hr_w >= target_w:
            top = max(0, (hr_h - target_h)//2)
            left = max(0, (hr_w - target_w)//2)
            return hr_patch_t[..., top:top+target_h, left:left+target_w]
        # HR 小于目标 → 双线性插值放大
        if hr_h < target_h or hr_w < target_w:
            return F.interpolate(hr_patch_t.unsqueeze(0), size=(target_h, target_w),
                                 mode='bilinear', align_corners=False).squeeze(0)
        # 轻微尺寸差异（±1~2像素）→ pad / 再裁剪
        pad_h = max(0, target_h - hr_h)
        pad_w = max(0, target_w - hr_w)
        if pad_h or pad_w:
            hr_patch_t = F.pad(hr_patch_t, (0, pad_w, 0, pad_h))
        hr_patch_t = hr_patch_t[..., :target_h, :target_w]
        return hr_patch_t

    for (hr_file, lr_file), idx_meta_list in filepair_to_indices.items():
        sampled = random.sample(idx_meta_list, min(5, len(idx_meta_list))) if idx_meta_list else []
        for i, (idx, source_meta) in enumerate(sampled):
            try:
                sample = full_dataset[idx]
                lr_patch, hr_patch = sample['lr'], sample['hr']
                # === 新增：统一HR尺寸到 LR*factor，彻底消除保存阶段尺寸错误 ===
                factor = getattr(full_dataset, 'downsample_factor', 1)
                hr_patch = _align_hr_to_lr_factor(lr_patch, hr_patch, factor)
                # ===============================================
                mz_idx = source_meta[2] if len(source_meta) > 2 else "unknown"
                mz_val = reference_mzs[mz_idx] if isinstance(mz_idx, int) and mz_idx < len(reference_mzs) else "unknown"
                
                # 安全文件名
                hr_file_safe = re.sub(r'[^A-Za-z0-9]+', '_', hr_file)[:60]
                lr_file_safe = re.sub(r'[^A-Za-z0-9]+', '_', lr_file)[:60]
                
                # 保存patch
                lr_csv = os.path.join(save_dir, f"{hr_file_safe}__{lr_file_safe}__{i}_LR.csv")
                hr_csv = os.path.join(save_dir, f"{hr_file_safe}__{lr_file_safe}__{i}_HR.csv")
                
                for csv_path, patch in [(lr_csv, lr_patch), (hr_csv, hr_patch)]:
                    patch_arr = patch.squeeze().cpu().numpy()
                    df = pd.DataFrame(patch_arr)
                    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
                        f.write(f"# mz={mz_val}\n")
                        df.to_csv(f, header=False, index=False)
                
                info_rows.append({
                    'hr_file': hr_file, 'lr_file': lr_file, 'pair_idx': i,
                    'lr_csv': lr_csv, 'hr_csv': hr_csv, 'mz_idx': mz_idx, 'mz': mz_val
                })
            except Exception as e:
                print(f"保存patch {idx} 时出错(尺寸/写入阶段): {e}")
    
    # 保存信息文件
    info_csv = os.path.join(save_dir, "patch_pair_info_per_file.csv")
    pd.DataFrame(info_rows).to_csv(info_csv, index=False, encoding='utf-8-sig')
    print(f"每个HR-LR文件对已保存样本patch到{save_dir}，详情见patch_pair_info_per_file.csv")

def setup_model_and_training():
    """设置模型和训练参数"""
    try:
        model = create_model()
        if model is None:
            raise RuntimeError("create_model() 返回 None，检查配置（例如 USE_DIFFUSION / MODEL_TYPE 等）是否正确")
        model.to(DEVICE)
        
        if USE_DIFFUSION:
            print("\n=== 扩散模型结构检查 ===")
            print(f"• 模型类型: {type(model).__name__}")
            # 仅在属性存在且不为 None 时访问，避免属性错误
            if hasattr(model, 'conditioned_unet') and getattr(model, 'conditioned_unet') is not None:
                try:
                    print(f"• 条件UNet类型: {type(model.conditioned_unet).__name__}")
                except Exception:
                    print("• 条件UNet类型: 无法获取类型信息")
                # base_unet 可能不存在或为 None
                base_unet = getattr(model.conditioned_unet, 'base_unet', None)
                if base_unet is not None:
                    try:
                        print(f"• 基础UNet类型: {type(base_unet).__name__}")
                    except Exception:
                        print("• 基础UNet类型: 无法获取类型信息")
                else:
                    print("• 基础UNet类型: 未检测到 base_unet（属性缺失或为 None）")
            else:
                print("• 条件UNet类型: 未检测到 conditioned_unet（属性缺失或为 None）")
            
            diffusion_attr = getattr(model, 'diffusion', None)
            if diffusion_attr is not None and hasattr(diffusion_attr, 'timesteps'):
                print(f"• 时间步数: {diffusion_attr.timesteps}")
            else:
                print("• 时间步数: 未检测到 model.diffusion 或其 timesteps 属性")
            
            if hasattr(model, 'upscale_factor'):
                print(f"• 上采样因子: {model.upscale_factor}")
            else:
                print("• 上采样因子: 未检测到属性 upscale_factor")
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"模型总参数量: {total_params:,}")
        print(f"可训练参数量: {trainable_params:,}")
        
        return model
    except Exception as e:
        print(f"创建模型时发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def save_and_suggest_next_stage(model, train_losses, val_losses, test_losses, full_dataset=None):
    """保存模型并建议下一阶段训练"""
    model_prefix = "diffusion_superres" if USE_DIFFUSION else "unet_superres"
    
    # 收集需要持久化的标记
    use_bbdm_flag = getattr(getattr(model, 'diffusion', None), 'use_bbdm', False) if USE_DIFFUSION else False
    mean_t = getattr(getattr(model, 'diffusion', None), 'model_mean_type', 'epsilon') if USE_DIFFUSION else None
    var_t  = getattr(getattr(model, 'diffusion', None), 'model_var_type', 'fixed_small') if USE_DIFFUSION else None
    
    # === 新增：提取数据集级 global_log_params 供记录 ===
    dataset_global_log = None
    if full_dataset is not None and hasattr(full_dataset, 'global_log_params'):
        dataset_global_log = full_dataset.global_log_params
        print(f"记录数据集级 log 范围: [{dataset_global_log['min_log']:.3f}, {dataset_global_log['max_log']:.3f}]")
    
    # 收集归一化参数（仅用于训练记录和调试，推理时不使用）
    file_log_params = None
    
    if full_dataset is not None:
        # 策略1: 直接从数据集对象读取
        file_log_params = getattr(full_dataset, 'file_log_params', None)
        
        # 策略2: 如果数据集是 Subset，尝试从原始数据集读取
        if file_log_params is None and hasattr(full_dataset, 'dataset'):
            file_log_params = getattr(full_dataset.dataset, 'file_log_params', None)
            if file_log_params:
                print("✓ 从 Subset.dataset 中提取到 file_log_params")
        
        # 策略3: 如果还是没有，尝试从 patches 元数据中重建
        if file_log_params is None and hasattr(full_dataset, 'patches'):
            print("⚠️  数据集对象缺少 file_log_params 属性")
            print("   尝试从 patches 元数据中重建...")
            
            # 这里需要根据您的 dataset.py 实现来重建
            # 示例逻辑（需要根据实际代码调整）:
            try:
                from collections import defaultdict
                file_params_dict = {}
                
                # 假设 patches 是一个列表，每个元素包含文件路径信息
                for patch_info in getattr(full_dataset, 'patches', []):
                    # 根据实际的数据结构提取文件路径
                    # 这里需要您根据 dataset.py 中的实际结构修改
                    if hasattr(patch_info, 'hr_file'):
                        hr_file = patch_info.hr_file
                        # 如果已经有预计算的参数，直接使用
                        if hasattr(patch_info, 'log_params'):
                            file_params_dict[hr_file] = patch_info.log_params
                
                if file_params_dict:
                    file_log_params = file_params_dict
                    print(f"✓ 从 patches 元数据重建了 {len(file_log_params)} 个文件的参数")
            except Exception as e:
                print(f"⚠️  重建参数失败: {e}")
        
        # 最终验证
        if file_log_params:
            print(f"✓ 成功获取 {len(file_log_params)} 个文件的归一化参数")
            print("  说明: 这些参数保存用于训练记录，推理时将基于输入文件实时计算")
            sample_keys = list(file_log_params.keys())[:3]
            print("  示例文件参数:")
            for key in sample_keys:
                try:
                    min_log, max_log, eps = file_log_params[key]
                    print(f"    • {os.path.basename(key)}: [{min_log:.3f}, {max_log:.3f}]")
                except Exception as e:
                    print(f"    • {os.path.basename(key)}: 格式错误 - {e}")
        else:
            print("⚠️  无法获取 file_log_params")
            print("   提示: 推理时将自动基于输入文件计算归一化参数，无需担心")
    # =============================================

    # 保存最终模型
    final_model_save_path = os.path.join(RESULTS_FOLDER, f"{model_prefix}_x{CURRENT_STAGE}_final.pth")
    model_config = {
        'norm_strategy': NORM_STRATEGY,
        'global_scale_factor': GLOBAL_SCALE_FACTOR,
        'sr_factor': CURRENT_STAGE,
        'patch_size_lr': PATCH_SIZE_LR,
        'patch_size_hr': PATCH_SIZE_HR,
        'downsample_method': DOWNSAMPLE_METHOD,
        'loss_type': LOSS_TYPE,
        'use_diffusion': USE_DIFFUSION,
        'diffusion_timesteps': DIFFUSION_TIMESTEPS if USE_DIFFUSION else None,
        'use_bbdm': use_bbdm_flag,
        'bbdm_model_mean_type': mean_t,
        'bbdm_model_var_type': var_t,
        'file_log_params': file_log_params,
        'file_log_params_usage': 'training_record_only',
        'dataset_global_log_params': dataset_global_log,  # 新增
        # ================
    }
    torch.save({'state_dict': model.state_dict(), 'config': model_config}, final_model_save_path)
    print(f"最终模型已保存到 {final_model_save_path}")
    
    # 同步生成norm JSON(供推理读取fallback)
    norm_params_path = None
    if file_log_params is not None:
        try:
            import json
            norm_params_path = final_model_save_path.replace('.pth', '_norm_params.json')
            # 将 NumPy 类型转换为 Python 原生类型以支持 JSON 序列化
            serializable_params = {}
            for key, (min_log, max_log, eps) in file_log_params.items():
                serializable_params[key] = {
                    'min_log': float(min_log),
                    'max_log': float(max_log),
                    'epsilon': float(eps)
                }
            
            with open(norm_params_path, 'w') as f:
                json.dump(serializable_params, f, indent=2)
            print(f"✓ 归一化参数已保存到: {norm_params_path}")
        except Exception as e:
            print(f"写入归一化JSON失败: {e}")
            # 写入失败时确保变量保持可检测状态
            norm_params_path = None
    
    # 复制最佳模型(同样包含config)
    best_model_path = os.path.join(RESULTS_FOLDER, f"{model_prefix}_best_model.pth")
    torch.save({'state_dict': model.state_dict(), 'config': model_config}, best_model_path)
    
    best_model_with_stage_path = os.path.join(RESULTS_FOLDER, f"{model_prefix}_x{CURRENT_STAGE}_best.pth")
    try:
        import shutil, json
        shutil.copy2(best_model_path, best_model_with_stage_path)
        # 同步复制JSON（仅在确实存在已写入的JSON文件时执行）
        if file_log_params is not None and norm_params_path is not None and os.path.exists(norm_params_path):
            shutil.copy2(norm_params_path, best_model_with_stage_path.replace('.pth', '_norm_params.json'))
        print(f"最佳验证模型已复制到 {best_model_with_stage_path} (验证损失: {min(val_losses):.6f})")
    except Exception as e:
        print(f"复制最佳模型或写入归一化JSON时出错: {e}")

    # 建议下一阶段训练(保持原有逻辑)
    if CURRENT_STAGE < 8:
        next_stage = CURRENT_STAGE * 2
        print(f"\n--- 渐进式训练下一步 ---")
        print(f"当前完成了 {CURRENT_STAGE}倍 超分辨率模型训练")
        print(f"要训练 {next_stage}倍 模型，请使用以下命令:")
        print(f"python main.py --stage {next_stage} --method {DOWNSAMPLE_METHOD} --progressive --model_path \"{final_model_save_path}\"")
        
        if os.path.exists(best_model_with_stage_path):
            print("或使用最佳验证模型:")
            print(f"python main.py --stage {next_stage} --method {DOWNSAMPLE_METHOD} --progressive --model_path \"{best_model_with_stage_path}\"")

def main():
    # 显式设置 start method（避免潜在多进程不一致）
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # 解析命令行参数
    args = parse_args()
    
    # 定义全局变量（在函数内部使用前声明）
    global PROGRESSIVE_TRAINING, NUM_EPOCHS, BATCH_SIZE, LEARNING_RATE, NORM_STRATEGY, LOSS_TYPE
    
    # 更新全局配置
    if args.stage != CURRENT_STAGE or args.method != DOWNSAMPLE_METHOD:
        update_stage_config(args.stage, args.method)
    
    # 设置训练参数
    PROGRESSIVE_TRAINING = args.progressive
    if args.epochs is not None: 
        NUM_EPOCHS = args.epochs
    else:
        NUM_EPOCHS = NUM_EPOCHS  # 使用config中的默认值
        
    if args.batch_size is not None: 
        BATCH_SIZE = args.batch_size
    else:
        BATCH_SIZE = BATCH_SIZE  # 使用config中的默认值
        
    if args.lr is not None: 
        LEARNING_RATE = args.lr
    else:
        LEARNING_RATE = LEARNING_RATE  # 使用config中的默认值
        
    if args.norm_strategy is not None: 
        NORM_STRATEGY = args.norm_strategy
    else:
        NORM_STRATEGY = NORM_STRATEGY  # 使用config中的默认值
        
    if args.loss_type is not None: 
        LOSS_TYPE = args.loss_type
    else:
        LOSS_TYPE = LOSS_TYPE  # 使用config中的默认值
    
    # 从args获取掩码参数，命令行参数优先，其次使用配置文件默认值
    USE_MASK = args.use_mask
    MASK_THRESHOLD = args.mask_threshold
    # 优先使用命令行参数，如未指定则使用配置文件中的默认值
    NO_PERCEPTUAL = args.no_perceptual if args.no_perceptual else DISABLE_PERCEPTUAL_LOSS
    LIGHT_PERCEPTUAL = args.light_perceptual if args.light_perceptual else USE_LIGHTWEIGHT_PERCEPTUAL
    USE_AMP = args.amp if args.amp else USE_AUTO_MIXED_PRECISION
    
    NUM_WORKERS = 4
    PIN_MEMORY = (not args.no_pin_memory) and (str(DEVICE) == 'cuda')
    TIMEOUT = max(0, int(args.timeout or 0)) if NUM_WORKERS > 0 else 0
    PERSISTENT = bool(args.persistent_workers and NUM_WORKERS > 0)
    PREFETCH = 2 if NUM_WORKERS > 0 else None

    if USE_AMP and torch.cuda.is_available():
        scaler = GradScaler(device='cuda')
    else:
        USE_AMP = False
        scaler = None
    
    # 处理渐进式训练
    PRETRAINED_MODEL_PATH_LOCAL = None
    if PROGRESSIVE_TRAINING:
        PRETRAINED_MODEL_PATH_LOCAL = args.model_path or find_pretrained_model(CURRENT_STAGE)
        if not PRETRAINED_MODEL_PATH_LOCAL or not os.path.exists(PRETRAINED_MODEL_PATH_LOCAL):
            print(f"警告: 未找到预训练模型。将从头开始训练 {CURRENT_STAGE}倍 模型。")
            PROGRESSIVE_TRAINING = False
        else:
            # === 新增：检测模型通道数不匹配，跳过加载 ===
            print(f"⚠️  检测到模型架构已变更（2通道→3通道），忽略旧的预训练模型")
            print(f"将从头开始训练新的3通道掩码模型")
            PROGRESSIVE_TRAINING = False
            PRETRAINED_MODEL_PATH_LOCAL = None
            # ============================================
    
    print_config()
    
    # 获取数据文件
    current_data_folder = get_current_data_folder()
    file_pairs = pair_files(current_data_folder, IMZML_FOLDER, LR_SUFFIX)
    if not file_pairs:
        print("错误: 未找到有效的文件对")
        exit(1)
    
    # 加载参考m/z值
    try:
        reference_mzs = np.load(REF_MZ_FILE)
        reference_mzs = np.unique(reference_mzs)
        print(f"使用 {len(reference_mzs)} 个唯一参考m/z峰值")
    except Exception as e:
        print(f"加载参考m/z文件时出错: {e}")
        exit(1)
    
    # 用户交互设置
    data_load_path, data_save_path, manual_filter = setup_user_interactions()
    
    # 强制重新处理数据的选项
    if args.force_reprocess:
        print("已启用强制重新处理数据，忽略缓存")
        data_load_path = None

    # === 关键修复：加载旧数据时可选覆盖保存升级 ===
    if data_load_path and not data_save_path:
        print(f"\n[!] 您已加载文件: {data_load_path}")
        overwrite_choice = input("    是否用 '即时计算' 后的新数据 (包含min/max) 覆盖此文件? [Y/n]: ").strip().lower()
        if overwrite_choice == '' or overwrite_choice == 'y':
            data_save_path = data_load_path
            print(f"✓ OK. 训练完成后将覆盖 (升级) : {data_save_path}")
        else:
            print("✓ OK. 本次运行将不会保存更新后的数据。")
            # 新增：允许用户输入另存为新文件的路径
            save_new = input("是否要另存为一个新的pkl文件？[y/N]: ").strip().lower()
            if save_new == 'y':
                new_path = input("请输入新的保存路径: ").strip()
                if new_path:
                    data_save_path = new_path
                    print(f"✓ 训练完成后将保存到新的文件: {data_save_path}")
    # =======================================================

    # 创建数据集 - 修改初始化参数
    print("\n正在创建数据集...")
    # 创建时不保存预处理数据，先不划分数据集
    full_dataset = MSIPatchDatasetOverlapping(
        file_pairs=file_pairs,
        reference_mzs=reference_mzs,
        patch_size_lr=PATCH_SIZE_LR,
        patch_size_hr=PATCH_SIZE_HR,
        step_lr=STEP_LR,
        step_hr=STEP_HR,
        downsample_factor=DOWNSAMPLE_FACTOR,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        random_seed=RANDOM_SEED,
        norm_strategy=NORM_STRATEGY,
        global_scale_factor=GLOBAL_SCALE_FACTOR,
        downsample_method=DOWNSAMPLE_METHOD,
        load_path=data_load_path,
        save_path=None,  # 先不保存
        data_format='imzml',
        lr_pad_multiple=16,
        use_whole_image=USE_WHOLE_IMAGE_MODE,
        manual_filter=False,  # 创建时不进行人工筛选
        auto_split=False  # 不自动划分数据集
    )
    
    # 如果需要人工筛选，在数据加载后执行
    # 关键逻辑：仅当用户选择"重新处理数据"时（即 data_load_path 为 None），才会执行人工筛选
    if manual_filter and not data_load_path:
        print("\n开始人工筛选patches...")
        # 保存筛选结果的路径
        selection_path = os.path.join(RESULTS_FOLDER, f"manual_selected_indices_df{DOWNSAMPLE_FACTOR}.pkl")
        # 执行人工筛选，并保存选中的索引，以便调试或复用
        selected_indices = full_dataset.manual_patch_filter(save_selected_idx_path=selection_path)
        # 使用筛选结果更新数据集
        if selected_indices:
            full_dataset.filter_by_selected_indices(selected_indices)
        else:
            print("警告：未选择任何patch，将继续使用所有patch")
    
    # 在人工筛选后再划分数据集
    full_dataset._split_data()
    
    # 在人工筛选和数据划分后保存预处理数据
    if data_save_path:
        print(f"保存处理后的数据集到 {data_save_path}")
        full_dataset.save_processed_data(data_save_path)
    
    # 获取数据集分割
    train_dataset = full_dataset.get_train_dataset()
    val_dataset = full_dataset.get_val_dataset()
    test_dataset = full_dataset.get_test_dataset()
    
    print(f"数据集划分: 训练{len(train_dataset)}, 验证{len(val_dataset)}, 测试{len(test_dataset)}")
    
    # 保存样本patches
    save_sample_patches(full_dataset, reference_mzs)
    
    # 创建DataLoader
    collate_fn = batch_norm_collate if full_dataset.norm_strategy == 'batch' else (
        log_batch_norm_collate if full_dataset.norm_strategy == 'log+batch' else None)

    # 新增：统一 kwargs，避免在 workers=0 时传 prefetch_factor 导致报错/卡住
    base_kwargs = dict(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=collate_fn,
        timeout=TIMEOUT
    )
    if NUM_WORKERS > 0:
        base_kwargs['prefetch_factor'] = PREFETCH
        base_kwargs['persistent_workers'] = PERSISTENT

    # 便于确认实际生效配置
    print(f"DataLoader 设置: workers={NUM_WORKERS}, pin_memory={PIN_MEMORY}, "
          f"timeout={TIMEOUT}, persistent_workers={PERSISTENT}, "
          f"prefetch_factor={(PREFETCH if PREFETCH is not None else 'N/A')}")

    train_kwargs = dict(**base_kwargs, shuffle=True)
    val_kwargs = dict(**base_kwargs, shuffle=False)
    test_kwargs = dict(**base_kwargs, shuffle=False)

    # Use explicit keyword arguments to satisfy static type checkers
    if NUM_WORKERS > 0:
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            collate_fn=collate_fn,
            timeout=TIMEOUT,
            persistent_workers=PERSISTENT,
            prefetch_factor=PREFETCH
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            collate_fn=collate_fn,
            timeout=TIMEOUT,
            persistent_workers=PERSISTENT,
            prefetch_factor=PREFETCH
        )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            collate_fn=collate_fn,
            timeout=TIMEOUT,
            persistent_workers=PERSISTENT,
            prefetch_factor=PREFETCH
        )
    else:
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            collate_fn=collate_fn,
            timeout=TIMEOUT
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            collate_fn=collate_fn,
            timeout=TIMEOUT
        )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            collate_fn=collate_fn,
            timeout=TIMEOUT
        )

    # 设置模型
    model = setup_model_and_training()
    
    # 加载预训练模型
    if PROGRESSIVE_TRAINING and PRETRAINED_MODEL_PATH_LOCAL:
        # 这段代码现在不会执行，因为上面已经设置 PROGRESSIVE_TRAINING = False
        try:
            model, num_matched, num_mismatched = load_model_with_mismatch_handler(
                model, PRETRAINED_MODEL_PATH_LOCAL, DEVICE)
            print(f"成功加载预训练模型: {num_matched} 个匹配层, {num_mismatched} 个不匹配层")
        except Exception as e:
            print(f"加载预训练模型时出错: {e}")
    
    # 训练模型
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    try:
        if USE_DIFFUSION:
            train_losses, val_losses, test_losses = train_diffusion_model(
                model, train_dataloader, val_dataloader, optimizer, NUM_EPOCHS, DEVICE, test_dataloader,
                loss_type=LOSS_TYPE, use_mask=USE_MASK, mask_threshold=MASK_THRESHOLD,
                no_perceptual=NO_PERCEPTUAL, light_perceptual=LIGHT_PERCEPTUAL,
                use_amp=USE_AMP, scaler=scaler, debug=args.debug,
                global_max_log=getattr(full_dataset, 'global_max_log', None))
        else:
            train_losses, val_losses, test_losses = train_model(
                model, train_dataloader, val_dataloader, optimizer, NUM_EPOCHS, DEVICE, test_dataloader,
                loss_type=LOSS_TYPE, norm_strategy=full_dataset.norm_strategy,
                global_scale_factor=full_dataset.global_scale_factor, use_mask=USE_MASK, 
                mask_threshold=MASK_THRESHOLD, no_perceptual=NO_PERCEPTUAL, 
                light_perceptual=LIGHT_PERCEPTUAL, use_amp=USE_AMP, scaler=scaler, debug=args.debug)
    except Exception as e:
        print(f"训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    
    # 保存模型和结果
    save_and_suggest_next_stage(model, train_losses, val_losses, test_losses, full_dataset=full_dataset)
    
    # 绘制损失曲线
    loss_plot_path = os.path.join(RESULTS_FOLDER, f"training_loss_curves_x{CURRENT_STAGE}.png")
    plot_loss_curves(train_losses, val_losses, test_losses, loss_plot_path)
    
    # 保存训练参数（传入损失相关参数）
    save_training_parameters(
        full_dataset=full_dataset, model=model,
        train_losses=train_losses, val_losses=val_losses,
        test_losses=test_losses,
        loss_type=LOSS_TYPE, use_mask=USE_MASK, mask_threshold=MASK_THRESHOLD,
        no_perceptual=NO_PERCEPTUAL, light_perceptual=LIGHT_PERCEPTUAL, use_amp=USE_AMP,
        lambda_grad=None, lambda_fft=None, lambda_tv=None
    )
    print("--- 脚本执行完毕 ---")

if __name__ == '__main__':
    main()