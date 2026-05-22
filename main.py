# 添加环境变量设置，解决OpenMP和多进程相关错误
# 注：dataset.py 的 channel_sqrt 分支已修复三元表达式语法错误，避免 import 阶段 SyntaxError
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
import config as cfg_module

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
    PATCH_MAX_MEAN_DIFF_RATIO,
    DISABLE_PERCEPTUAL_LOSS,
    USE_LIGHTWEIGHT_PERCEPTUAL,
    USE_AUTO_MIXED_PRECISION,
    USE_BBDM,  # <-- 新增：让训练端与 config 对齐
    USE_R_PROCESSED_DATA, # 新增
    LATENT_TRAINING_PHASE,
)

from data_utils.imzml_processing import pair_files
from data_utils.dataset import MSIPatchDatasetOverlapping, batch_norm_collate, log_batch_norm_collate
from training import train_model, train_diffusion_model, plot_loss_curves, train_gan
from models.discriminator import build_discriminator
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torch import nn, optim

# 添加混合精度训练支持，更新导入路径
from torch.amp.grad_scaler import GradScaler

# 新增
import platform
import multiprocessing as mp

# === 新增：本地定义的健壮配对函数，处理 R 数据文件的后缀不匹配问题 ===
def pair_files_robust(lr_folder, hr_folder, lr_suffix, use_r_data=False):
    """
    搜索 LR 文件并尝试匹配 HR 文件。
    如果 use_r_data=True，额外检查 _matrix.npy 后缀的 HR 文件。
    """
    pairs = []
    
    if not os.path.exists(lr_folder):
        print(f"LR 文件夹不存在: {lr_folder}")
        return []
    
    # 过滤文件
    lr_files = sorted([f for f in os.listdir(lr_folder) if f.endswith(lr_suffix)])
    print(f"在 {lr_folder} 中找到 {len(lr_files)} 个LR文件 (后缀: {lr_suffix})")
    
    for lr_file in lr_files:
        # 提取基础名称
        # 必须能够处理 _matrix.npy 这种长后缀
        if lr_file.endswith(lr_suffix):
            base_name = lr_file[:-len(lr_suffix)]
        else:
            continue
            
        lr_path = os.path.join(lr_folder, lr_file)
        hr_path = None
        
        # 1. 尝试标准的 .imzML 匹配
        cand_imzml = os.path.join(hr_folder, f"{base_name}.imzML")
        if os.path.exists(cand_imzml):
            hr_path = cand_imzml
        
        # 2. 如果没找到且启用了 R 数据模式，尝试找 .npy
        if hr_path is None and use_r_data:
            # HR 文件通常是 "..._matrix.npy"
            cand_npy = os.path.join(hr_folder, f"{base_name}_matrix.npy")
            if os.path.exists(cand_npy):
                hr_path = cand_npy
            else:
                # 尝试不带 _matrix 的情况
                cand_npy_simple = os.path.join(hr_folder, f"{base_name}.npy")
                if os.path.exists(cand_npy_simple):
                    hr_path = cand_npy_simple

        if hr_path:
            pairs.append((hr_path, lr_path))
        else:
            print(f"警告: 在 {hr_folder} 中未找到与 {lr_file} 对应的HR文件 (尝试了 .imzML 和 _matrix.npy)")
            
    return pairs

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="渐进式超分辨率重建训练")
    parser.add_argument('--stage', type=int, choices=[2, 4, 8], default=CURRENT_STAGE,
                        help='训练阶段 (2倍, 4倍 或 8倍)')
    parser.add_argument('--method', type=str, choices=['average', 'skip', 'psf'], default=DOWNSAMPLE_METHOD,
                        help='下采样方法 (average / skip / psf)')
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
                        choices=[
                            'absolute', 'patch', 'image', 'channel', 'joint_scale',
                            'batch', 'mixed', 'log+batch', 'log+absolute',
                            'patch_zscore', 'patch_minmax', 'standardize'
                        ],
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
                        help='DataLoader workers 数量(默认: Windows=0, 其他平台=min(4, cpu//2) 或取 config.DATALOADER_NUM_WORKERS)')
    parser.add_argument('--timeout', type=int, default=300,
                        help='DataLoader 超时(秒)，防止卡住时无限等待')
    parser.add_argument('--no_pin_memory', action='store_true',
                        help='禁用 pin_memory')
    # 维持原参数：不传则使用 config 默认（而不是强制 False）
    parser.add_argument('--persistent_workers', action='store_true',
                        help='开启持久 workers(仅当 workers>0 时生效；不传则使用 config.DATALOADER_PERSISTENT_WORKERS)')
    # 新增：恢复训练参数
    parser.add_argument('--resume', type=str, default=None,
                        help='从指定检查点恢复训练 (例如: results/diffusion_superres_best_model.pth)')
    parser.add_argument('--load_ae_only', action='store_true',
                        help='仅加载 latent_autoencoder.* 权重（用于 diffusion_only 第二步）')
    parser.add_argument('--keep_memmap', action='store_true',
                        help='训练完成后保留 memmap 临时文件（默认会自动删除）')
    # === GAN 训练 (2026-04-17 新增) ===
    parser.add_argument('--gan', action='store_true',
                        help='启用 GAN 对抗训练 (U-Net PatchGAN + hinge), 替代标准 train_model。'
                             '强烈建议配合 --resume <v4_best_model.pth> 做 warm-start。')
    parser.add_argument('--gan_resume_d', type=str, default=None,
                        help='恢复判别器权重的 checkpoint 路径 (可选). 仅当 --gan 时生效。'
                             '不指定则 D 从随机初始化开始。')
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
    
    # === 导入 config 模块以获取所有参数 ===
    import config as cfg_module

    # 收集所有可配置参数
    parameters = {
        # 基础路径配置
        "IMZML_FOLDER": get_current_data_folder(),
        "REF_MZ_FILE": REF_MZ_FILE,
        "LR_SUFFIX": LR_SUFFIX,
        "USE_R_PROCESSED_DATA": USE_R_PROCESSED_DATA, # 记录到CSV
        
        # 渐进式训练配置
        "PROGRESSIVE_TRAINING": PROGRESSIVE_TRAINING,
        "CURRENT_STAGE": CURRENT_STAGE,
        "PRETRAINED_MODEL_PATH": PRETRAINED_MODEL_PATH,
        "USE_PROGRESSIVE_MODEL": getattr(cfg_module, 'USE_PROGRESSIVE_MODEL', None),
        "MODEL_TYPE_CONFIG": getattr(cfg_module, 'MODEL_TYPE', None),
        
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
        "USE_WHOLE_IMAGE_MODE": getattr(cfg_module, 'USE_WHOLE_IMAGE_MODE', None),
        "LR_PAD_MULTIPLE": getattr(cfg_module, 'LR_PAD_MULTIPLE', 16),
        "HR_PAD_MULTIPLE": getattr(cfg_module, 'HR_PAD_MULTIPLE', 16 * CURRENT_STAGE),
        "MZ_TOLERANCE": getattr(cfg_module, 'MZ_TOLERANCE', None),
        
        # 数据集划分配置
        "TRAIN_RATIO": TRAIN_RATIO,
        "VAL_RATIO": VAL_RATIO,
        "RANDOM_SEED": RANDOM_SEED,
        
        # 训练配置
        "BATCH_SIZE": BATCH_SIZE,
        "LEARNING_RATE": LEARNING_RATE,
        "NUM_EPOCHS": NUM_EPOCHS,
        "PATIENCE": getattr(cfg_module, 'PATIENCE', None),
        "DEVICE": str(DEVICE),
        "LOSS_TYPE": LOSS_TYPE,
        "LOSS_DEBUG_INTERVAL": getattr(cfg_module, 'LOSS_DEBUG_INTERVAL', None),
        "DROPOUT_RATE": getattr(cfg_module, 'DROPOUT_RATE', None),
        "CHECKPOINT_INTERVAL": getattr(cfg_module, 'CHECKPOINT_INTERVAL', None),
        "GRADIENT_ACCUMULATION_STEPS": getattr(cfg_module, 'GRADIENT_ACCUMULATION_STEPS', None),
        
        # 归一化与掩码配置
        "NORM_STRATEGY": NORM_STRATEGY,
        "GLOBAL_SCALE_FACTOR": GLOBAL_SCALE_FACTOR,
        "MSI_ZERO_MASK_THRESHOLD": getattr(cfg_module, 'MSI_ZERO_MASK_THRESHOLD', None),
        "USE_DYNAMIC_MASK": getattr(cfg_module, 'USE_DYNAMIC_MASK', None),
        "DYNAMIC_MASK_PERCENTILE": getattr(cfg_module, 'DYNAMIC_MASK_PERCENTILE', None),
        "LOG_EXPAND_RATIO": getattr(cfg_module, 'LOG_EXPAND_RATIO', None),
        "LOG_HIGH_CLIP": getattr(cfg_module, 'LOG_HIGH_CLIP', None),
        "DESPIKE_MEDIAN_K": getattr(cfg_module, 'DESPIKE_MEDIAN_K', None),
        
        # 数据增强
        "ENABLE_AUGMENTATION": getattr(cfg_module, 'ENABLE_AUGMENTATION', None),
        "AUGMENTATION_PROB": getattr(cfg_module, 'AUGMENTATION_PROB', None),
        "AUGMENTATION_ROTATION": getattr(cfg_module, 'AUGMENTATION_ROTATION', None),
        "AUGMENTATION_FLIP": getattr(cfg_module, 'AUGMENTATION_FLIP', None),
        "AUGMENTATION_INTENSITY": getattr(cfg_module, 'AUGMENTATION_INTENSITY', None),

        # patch筛选参数
        "PATCH_FILTER_MODE": getattr(cfg_module, 'PATCH_FILTER_MODE', None),
        "PATCH_HR_MIN_NONZERO_RATIO": PATCH_HR_MIN_NONZERO_RATIO,
        "PATCH_HR_MIN_INTENSITY_THRESHOLD": PATCH_HR_MIN_INTENSITY_THRESHOLD,
        "PATCH_HR_MAX_INTENSITY_THRESHOLD": PATCH_HR_MAX_INTENSITY_THRESHOLD,
        "PATCH_LR_MIN_NONZERO_RATIO": PATCH_LR_MIN_NONZERO_RATIO,
        "PATCH_LR_MIN_INTENSITY_THRESHOLD": PATCH_LR_MIN_INTENSITY_THRESHOLD,
        "PATCH_LR_MAX_INTENSITY_THRESHOLD": PATCH_LR_MAX_INTENSITY_THRESHOLD,
        "PATCH_MIN_CONNECTED_COMPONENT_SIZE": getattr(cfg_module, 'PATCH_MIN_CONNECTED_COMPONENT_SIZE', None),
        "PATCH_MIN_MAX_COMPONENT_RATIO": getattr(cfg_module, 'PATCH_MIN_MAX_COMPONENT_RATIO', None),
        "PATCH_MAX_MEAN_DIFF_RATIO": getattr(cfg_module, 'PATCH_MAX_MEAN_DIFF_RATIO', None),
        
        # 扩散模型配置
        "USE_DIFFUSION": getattr(cfg_module, 'USE_DIFFUSION', None),
        "DIFFUSION_TIMESTEPS": getattr(cfg_module, 'DIFFUSION_TIMESTEPS', None),
        "DIFFUSION_BETA_SCHEDULE": getattr(cfg_module, 'DIFFUSION_BETA_SCHEDULE', None),
        "DIFFUSION_SAMPLING_STEPS": getattr(cfg_module, 'DIFFUSION_SAMPLING_STEPS', None),
        "DIFFUSION_ETA": getattr(cfg_module, 'DIFFUSION_ETA', None),
        "DIFFUSION_CLIP_EACH_STEP": getattr(cfg_module, 'DIFFUSION_CLIP_EACH_STEP', None),
        "DIFFUSION_FINAL_CLIP_RANGE": getattr(cfg_module, 'DIFFUSION_FINAL_CLIP_RANGE', None),
        "USE_BBDM": getattr(cfg_module, 'USE_BBDM', None),
        "BBDM_MODEL_MEAN_TYPE": getattr(cfg_module, 'BBDM_MODEL_MEAN_TYPE', None),
        "BBDM_MODEL_VAR_TYPE": getattr(cfg_module, 'BBDM_MODEL_VAR_TYPE', None),

        # 模型结构细节
        "CONV_BIAS_WITH_NORM": getattr(cfg_module, 'CONV_BIAS_WITH_NORM', None),
        "CONV_BIAS_NO_NORM": getattr(cfg_module, 'CONV_BIAS_NO_NORM', None),

        # 聚类方法
        "MZ_CLUSTERING_METHOD": getattr(cfg_module, 'MZ_CLUSTERING_METHOD', None),
        
        # ===== 损失函数相关参数 =====
        "LAMBDA_GRAD": getattr(cfg_module, 'LAMBDA_GRAD', None),
        "LAMBDA_FFT": getattr(cfg_module, 'LAMBDA_FFT', None),
        "LAMBDA_TV": getattr(cfg_module, 'LAMBDA_TV', None),
        "DISABLE_PERCEPTUAL_LOSS": getattr(cfg_module, 'DISABLE_PERCEPTUAL_LOSS', None),
        "USE_LIGHTWEIGHT_PERCEPTUAL": getattr(cfg_module, 'USE_LIGHTWEIGHT_PERCEPTUAL', None),
        "USE_AUTO_MIXED_PRECISION": getattr(cfg_module, 'USE_AUTO_MIXED_PRECISION', None),
        # 训练时传入的损失相关参数（优先覆盖）
        "TRAIN_LOSS_TYPE": loss_type if loss_type is not None else LOSS_TYPE,
        "TRAIN_USE_MASK": use_mask,
        "TRAIN_MASK_THRESHOLD": mask_threshold,
        "TRAIN_NO_PERCEPTUAL": no_perceptual,
        "TRAIN_LIGHT_PERCEPTUAL": light_perceptual,
        "TRAIN_USE_AMP": use_amp,
        "TRAIN_LAMBDA_GRAD": lambda_grad if lambda_grad is not None else getattr(cfg_module, 'LAMBDA_GRAD', None),
        "TRAIN_LAMBDA_FFT": lambda_fft if lambda_fft is not None else getattr(cfg_module, 'LAMBDA_FFT', None),
        "TRAIN_LAMBDA_TV": lambda_tv if lambda_tv is not None else getattr(cfg_module, 'LAMBDA_TV', None),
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

def _infer_checkpoint_kind_from_path(checkpoint_path):
    checkpoint_name = os.path.basename(str(checkpoint_path or "")).lower()
    if "_ckpt_epoch_" in checkpoint_name:
        return "checkpoint"
    if "_best_model" in checkpoint_name or checkpoint_name.endswith("_best.pth"):
        return "best"
    if "_final" in checkpoint_name:
        return "final"
    return None

def _extract_resume_metadata(checkpoint, checkpoint_path=None):
    metadata = {
        'checkpoint_kind': _infer_checkpoint_kind_from_path(checkpoint_path),
        'saved_epoch': None,
        'resume_next_epoch': None,
        'latent_training_phase': None,
    }
    if not isinstance(checkpoint, dict):
        return metadata

    if checkpoint.get('checkpoint_kind'):
        metadata['checkpoint_kind'] = checkpoint.get('checkpoint_kind')

    saved_epoch = checkpoint.get('epoch')
    if saved_epoch is not None:
        try:
            metadata['saved_epoch'] = int(saved_epoch)
        except Exception:
            metadata['saved_epoch'] = None

    resume_next_epoch = checkpoint.get('resume_next_epoch')
    if resume_next_epoch is not None:
        try:
            metadata['resume_next_epoch'] = int(resume_next_epoch)
        except Exception:
            metadata['resume_next_epoch'] = None
    elif metadata['saved_epoch'] is not None:
        metadata['resume_next_epoch'] = metadata['saved_epoch'] + 1

    checkpoint_config = checkpoint.get('config') or {}
    checkpoint_phase = checkpoint.get('latent_training_phase')
    if checkpoint_phase is None and isinstance(checkpoint_config, dict):
        checkpoint_phase = checkpoint_config.get('latent_training_phase')
    if checkpoint_phase is not None:
        metadata['latent_training_phase'] = str(checkpoint_phase).strip().lower()

    return metadata

def _should_restore_training_state(resume_metadata, current_phase=None):
    current_phase = str(current_phase).strip().lower() if current_phase is not None else None
    checkpoint_phase = resume_metadata.get('latent_training_phase')
    if not current_phase or not checkpoint_phase:
        return True, checkpoint_phase
    if checkpoint_phase == current_phase:
        return True, checkpoint_phase
    return False, checkpoint_phase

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

def load_model_with_mismatch_handler(model, pretrained_path, device, allowed_prefixes=None):
    """
    加载预训练模型，处理最后一层参数可能不匹配的问题
    """
    print(f"正在加载模型权重: {pretrained_path}")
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

    # 可选：仅加载指定前缀（如 latent_autoencoder.）
    if allowed_prefixes:
        allowed_prefixes = tuple(str(p) for p in allowed_prefixes)
        pretrained_weights = {
            k: v for k, v in pretrained_weights.items()
            if str(k).startswith(allowed_prefixes)
        }
        print(f"仅加载指定前缀权重: {allowed_prefixes}，筛后层数={len(pretrained_weights)}")
    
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
    
    return model, len(filtered_weights), len(mismatched_layers), model_config # 返回 model_config

def create_model():
    """根据配置创建合适的模型"""
    model = None
    if USE_DIFFUSION:
        # 这里的“2通道”指扩散内部条件拼接(x_t + lr_up)，与 dataset skip 的 mask 无关
        print("创建扩散超分辨率模型(条件拼接: x_t + lr_up)")
        from models.unet import DiffusionSuperResolution

        model = DiffusionSuperResolution(
            n_channels_out=1,
            upscale_factor=DOWNSAMPLE_FACTOR,
            dropout_rate=DROPOUT_RATE,
            timesteps=DIFFUSION_TIMESTEPS,
            beta_schedule=DIFFUSION_BETA_SCHEDULE,
            use_bbdm=bool(USE_BBDM),
            model_mean_type='pred_x0',
            model_var_type='fixed_small'
        )
    else:
        print(f"创建标准超分辨率模型: {MODEL_TYPE}")

        # ============ SwinIR backbone (推荐，为 SR 任务设计) ============
        if MODEL_TYPE in ('SwinIR', 'SwinIR_Lightweight', 'SwinIR_Classical'):
            from models.swinir import swinir_lightweight_x4, swinir_classical_x4

            in_ch = 1
            sf = DOWNSAMPLE_FACTOR if DOWNSAMPLE_METHOD != 'skip' else 1
            try:
                from config import USE_PIXEL_RESIDUAL as _USE_PIXEL_RESIDUAL
            except Exception:
                _USE_PIXEL_RESIDUAL = False
            try:
                from config import PATCH_SIZE_LR as _PATCH_LR
                img_size = _PATCH_LR
            except Exception:
                img_size = 64

            if sf == 1:
                raise ValueError(
                    "SwinIR 当前仅支持 upsample (sf>1) 模式。"
                    "skip/inpainting 请继续使用 UNet 或重构 SwinIR 的 upsampler 分支。"
                )

            print(f"[ModelConfig] SwinIR use_input_residual={bool(_USE_PIXEL_RESIDUAL)}")
            swin_drop_rate = float(DROPOUT_RATE)
            print(f"[ModelConfig] SwinIR drop_rate={swin_drop_rate:.4f}")

            if MODEL_TYPE == 'SwinIR_Classical':
                print(f"[ModelConfig] SwinIR-Classical in_ch={in_ch}, upscale_factor={sf}, img_size={img_size}")
                model = swinir_classical_x4(
                    in_chans=in_ch,
                    img_size=img_size,
                    upscale=int(sf),  # ← 传入实际 SR 倍数 (修复 sf 之前只打印不传的 bug)
                    use_input_residual=bool(_USE_PIXEL_RESIDUAL),
                    drop_rate=swin_drop_rate,
                )
            else:
                print(f"[ModelConfig] SwinIR-Lightweight in_ch={in_ch}, upscale_factor={sf}, img_size={img_size}")
                model = swinir_lightweight_x4(
                    in_chans=in_ch,
                    img_size=img_size,
                    upscale=int(sf),  # ← 传入实际 SR 倍数 (修复 sf 之前只打印不传的 bug)
                    use_input_residual=bool(_USE_PIXEL_RESIDUAL),
                    drop_rate=swin_drop_rate,
                )

        # ============ UNet backbone (legacy) ============
        else:
            from models.unet import UNet, UNet_4x_Progressive
            if MODEL_TYPE == 'UNet_4x_Progressive':
                model = UNet_4x_Progressive(
                    n_channels_in=1,
                    n_channels_out=1,
                    dropout_rate=DROPOUT_RATE
                )
            else:
                # ✅ 关键修复：skip 模式下 dataset 已改为只喂 1 通道 bicubic_up（mask 不再作为输入通道）
                if DOWNSAMPLE_METHOD == 'skip':
                    in_ch = 1   # <-- 原来是 2（bicubic + mask）
                    sf = 1      # skip/inpainting：不做上采样头
                else:
                    in_ch = 1
                    sf = DOWNSAMPLE_FACTOR

                print(f"[ModelConfig] UNet in_ch={in_ch}, upscale_factor={sf}, method={DOWNSAMPLE_METHOD}")

                model = UNet(
                    n_channels_in=in_ch,
                    n_channels_out=1,
                    upscale_factor=sf,
                    dropout_rate=DROPOUT_RATE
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
    unfiltered_save_path = None  # ✅ 新增：保存人工筛选前的 pkl
    
    if choice == '1':
        data_load_path = get_data_load_path()

        # ✅ 新增：允许“加载预处理数据后”也进行人工筛选（不重读imzML）
        print("\n=== Patch 筛选选项(基于已加载的pkl) ===")
        use_manual = input("是否在加载后执行人工筛选？[y/N]: ").strip().lower()
        manual_filter = (use_manual == 'y')

        if manual_filter:
            # 允许将筛选后的结果另存/覆盖
            data_save_path = get_data_save_path(default_name_suffix=f"df{DOWNSAMPLE_FACTOR}_filtered")
    
    if choice == '2':
        # 重新处理：最终（筛选后/或自动筛选后）是否保存
        data_save_path = get_data_save_path(default_name_suffix=f"df{DOWNSAMPLE_FACTOR}_filtered_or_auto")
        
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

        # ✅ 新增：若选择人工筛选，则保存“人工筛选前”的 pkl，便于下次直接加载再筛选
        if manual_filter:
            default_unfiltered = os.path.join(RESULTS_FOLDER, f"preprocessed_data_df{DOWNSAMPLE_FACTOR}_unfiltered.pkl")
            save_unfiltered = input(f"\n是否保存人工筛选前的缓存pkl？\n默认路径:\n  {default_unfiltered}\n[Y/n]: ").strip().lower()
            if save_unfiltered in ['', 'y']:
                unfiltered_save_path = default_unfiltered
            else:
                unfiltered_save_path = None
    
    return data_load_path, data_save_path, manual_filter, unfiltered_save_path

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

def get_data_save_path(default_name_suffix=None):
    """获取数据保存路径"""
    print("\n您选择了保存预处理数据（可选）。")
    save_choice = input("处理完成后是否保存预处理数据以便将来使用? [Y/n]: ").strip().lower()
    if save_choice not in ['', 'y']:
        return None
    
    suffix = default_name_suffix or f"df{DOWNSAMPLE_FACTOR}"
    default_save_path = os.path.join(RESULTS_FOLDER, f"preprocessed_data_{suffix}.pkl")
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
            # 仅在属性存在且不为 None时访问，避免属性错误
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
        'use_pixel_residual': bool(getattr(cfg_module, 'USE_PIXEL_RESIDUAL', False)),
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
    
    # === 复制最佳模型到带阶段后缀的文件（不再覆盖训练中保存的 best！） ===
    best_model_path = os.path.join(RESULTS_FOLDER, f"{model_prefix}_best_model.pth")
    best_model_with_stage_path = os.path.join(RESULTS_FOLDER, f"{model_prefix}_x{CURRENT_STAGE}_best.pth")
    
    if os.path.exists(best_model_path):
        # 训练中已保存了真正的 best 权重，只需复制 + 补充 config 信息
        print(f"✓ 检测到训练中保存的最佳模型: {best_model_path}")
        try:
            import json
            # 读取训练中保存的 best，补充 model_config 后仅写入 stage 后缀副本
            best_data = torch.load(best_model_path, map_location='cpu', weights_only=False)
            best_data_for_stage = best_data
            if isinstance(best_data_for_stage, dict) and 'config' not in best_data_for_stage:
                best_data_for_stage['config'] = model_config
                print(f"  已为 stage-best 副本补充 config 元信息（不改写原始 best）")
            elif isinstance(best_data_for_stage, dict):
                # 合并 model_config 到已有 config（不覆盖训练中保存的关键字段）
                existing_cfg = best_data_for_stage.get('config', {})
                for k, v in model_config.items():
                    if k not in existing_cfg:
                        existing_cfg[k] = v
                best_data_for_stage['config'] = existing_cfg
            # 写入带阶段后缀的版本，避免重写原始 best 导致时间戳被刷新
            torch.save(best_data_for_stage, best_model_with_stage_path)
            # 同步复制JSON（仅在确实存在已写入的JSON文件时执行）
            if file_log_params is not None and norm_params_path is not None and os.path.exists(norm_params_path):
                import shutil
                shutil.copy2(norm_params_path, best_model_with_stage_path.replace('.pth', '_norm_params.json'))
            best_epoch_info = best_data.get('epoch', '?')
            best_val_info = best_data.get('val_loss', min(val_losses) if val_losses else float('inf'))
            print(f"最佳验证模型已复制到 {best_model_with_stage_path} (来自第 {best_epoch_info} 轮, 验证损失: {best_val_info:.6f})")
        except Exception as e:
            print(f"复制最佳模型或写入归一化JSON时出错: {e}")
    else:
        # 没有找到训练中保存的 best（不应该发生），用当前模型兜底
        print(f"⚠️ 未找到训练中保存的最佳模型，使用最终模型权重作为 best（可能不是最优）")
        torch.save({'state_dict': model.state_dict(), 'config': model_config}, best_model_path)
        try:
            import shutil
            shutil.copy2(best_model_path, best_model_with_stage_path)
        except Exception as e:
            print(f"复制兜底 best 模型失败: {e}")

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

_USE_GAN_RUNTIME = False  # 由 main() 在解析 args.gan 后设置,供 print_config 读取


def print_config():
    print(f"\n===== 训练配置 =====")
    print(f"训练阶段: {CURRENT_STAGE}倍超分辨率")
    if USE_WHOLE_IMAGE_MODE:
        print(f"输入模式: 整图输入（每个m/z通道作为一个样本）")
        print(f"  └─ 注意: PATCH_SIZE_LR ({PATCH_SIZE_LR}) 在此模式下被忽略，仅用于元数据记录")

    else:
        print(f"输入模式: 滑动窗口patch")
        print(f"  └─ PATCH_SIZE_LR={PATCH_SIZE_LR}, PATCH_SIZE_HR={PATCH_SIZE_HR}")
    if USE_DIFFUSION:
        diffusion_label = "BBDM" if USE_BBDM else "DDIM"
        print(f"模型类型: {diffusion_label}扩散模型 (Conditional)")
        print(f"扩散损失模式: {getattr(cfg_module, 'DIFFUSION_LOSS_MODE', 'hybrid')}")
        print(f"扩散步数: {DIFFUSION_TIMESTEPS}, 采样步数: {getattr(cfg_module, 'DIFFUSION_SAMPLING_STEPS', 'N/A')}, eta: {getattr(cfg_module, 'DIFFUSION_ETA', 'N/A')}")
        print(f"采样器: {diffusion_label}")
    elif _USE_GAN_RUNTIME:
        print(f"模型类型: {MODEL_TYPE}  [+ U-Net PatchGAN 判别器]")
        print(f"训练模式: GAN 对抗训练 (hinge loss)")
        gan_mode = getattr(cfg_module, 'GAN_MODE', 'hinge')
        print(f"  └─ GAN 模式: {gan_mode}")
        print(f"  └─ 权重: L1={cfg_module.LAMBDA_L1_GAN}, VGG={cfg_module.LAMBDA_VGG_GAN}, "
              f"ADV={cfg_module.LAMBDA_ADV}, SSIM={cfg_module.LAMBDA_SSIM_GAN}, "
              f"DS={cfg_module.LAMBDA_DS_GAN}")
        print(f"  └─ LR: G={cfg_module.G_LEARNING_RATE}, D={cfg_module.D_LEARNING_RATE}")
        print(f"  └─ Warmup: 前 {cfg_module.GAN_WARMUP_EPOCHS} epoch 不启用对抗")
        print(f"  └─ D 更新节奏: 每 {cfg_module.GAN_D_UPDATE_EVERY} 步更新一次")
        _ema_on = bool(getattr(cfg_module, 'GAN_USE_EMA', True))
        _ema_decay = getattr(cfg_module, 'GAN_EMA_DECAY', 0.999)
        print(f"  └─ EMA: {'启用' if _ema_on else '关闭'}"
              + (f" (decay={_ema_decay}, 保存 best 使用 EMA 权重)" if _ema_on else ""))
        print(f"损失函数: gen={LOSS_TYPE} (val 监控仍用 v4 简化配方)")
    else:
        print(f"模型类型: {MODEL_TYPE}")
        print(f"损失函数: {LOSS_TYPE}")
    print(f"学习率: {LEARNING_RATE}")
    print(f"训练轮数: {NUM_EPOCHS}")
    print(f"批次大小: {BATCH_SIZE}")
    print(f"归一化策略: {NORM_STRATEGY}")
    print(f"全局缩放因子: {GLOBAL_SCALE_FACTOR}")
    print(f"随机种子: {RANDOM_SEED}")
    print(f"设备: {DEVICE}")
    print(f"丢弃率: {DROPOUT_RATE}")
    print(f"使用自动混合精度: {'是' if USE_AUTO_MIXED_PRECISION else '否'}")
    print(f"使用渐进式训练: {'是' if PROGRESSIVE_TRAINING else '否'}")
    print(f"预训练模型路径: {PRETRAINED_MODEL_PATH if PRETRAINED_MODEL_PATH else '无'}")
    print(f"结果保存路径: {RESULTS_FOLDER}")
    print("=====================")

def main():
    global PROGRESSIVE_TRAINING, NUM_EPOCHS, BATCH_SIZE, LEARNING_RATE, NORM_STRATEGY, LOSS_TYPE
    global CURRENT_STAGE, DOWNSAMPLE_METHOD, DOWNSAMPLE_FACTOR, RESULTS_FOLDER
    global PATCH_SIZE_HR, STEP_HR, LR_SUFFIX

    # 显式设置 start method（避免潜在多进程不一致）··
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # 解析命令行参数
    args = parse_args()
    load_ae_only = bool(getattr(args, 'load_ae_only', False))

    # 向 print_config 暴露 GAN 开关 (用于打印 GAN 专用参数段)
    global _USE_GAN_RUNTIME
    _USE_GAN_RUNTIME = bool(getattr(args, 'gan', False))

    # 更新全局配置
    if args.stage != CURRENT_STAGE or args.method != DOWNSAMPLE_METHOD:
        update_stage_config(args.stage, args.method)
        import config as cfg_module  # 修复: cfg_module 未定义, --stage 切换阶段时触发 UnboundLocalError

        # [新增] 同步更新本地变量，确保文件名和路径使用的是新阶段的配置
        CURRENT_STAGE = cfg_module.CURRENT_STAGE
        DOWNSAMPLE_FACTOR = cfg_module.DOWNSAMPLE_FACTOR
        DOWNSAMPLE_METHOD = cfg_module.DOWNSAMPLE_METHOD
        RESULTS_FOLDER = cfg_module.RESULTS_FOLDER
        PATCH_SIZE_HR = cfg_module.PATCH_SIZE_HR
        STEP_HR = cfg_module.STEP_HR
        LR_SUFFIX = cfg_module.LR_SUFFIX
        # 修复: training 模块 import 时已固定旧 stage 的 RESULTS_FOLDER,
        # 不同步会导致 x2 训练把模型存进 x4 文件夹 (覆盖 x4 结果)
        import training as _training_mod
        _training_mod.RESULTS_FOLDER = cfg_module.RESULTS_FOLDER
        print(f"[Main] 配置已同步: Stage={CURRENT_STAGE}, Folder={RESULTS_FOLDER}")
        print(f"[Main] training.RESULTS_FOLDER 已同步 => {_training_mod.RESULTS_FOLDER}")

    # 设置训练参数
    PROGRESSIVE_TRAINING = args.progressive

    if args.epochs is not None:
        NUM_EPOCHS = args.epochs
    # else: 保持 config.py 导入的默认 NUM_EPOCHS

    if args.batch_size is not None:
        BATCH_SIZE = args.batch_size
    # else: 保持默认 BATCH_SIZE

    if args.lr is not None:
        LEARNING_RATE = args.lr
    # else: 保持默认 LEARNING_RATE

    if args.norm_strategy is not None:
        NORM_STRATEGY = args.norm_strategy
    # else: 保持默认 NORM_STRATEGY

    if args.loss_type is not None:
        LOSS_TYPE = args.loss_type
    # else: 保持默认 LOSS_TYPE
    
    # 从args获取掩码参数，命令行参数优先，其次使用配置文件默认值
    USE_MASK = args.use_mask
    MASK_THRESHOLD = args.mask_threshold
    NO_PERCEPTUAL = args.no_perceptual if args.no_perceptual else DISABLE_PERCEPTUAL_LOSS
    LIGHT_PERCEPTUAL = args.light_perceptual if args.light_perceptual else USE_LIGHTWEIGHT_PERCEPTUAL
    USE_AMP = args.amp if args.amp else USE_AUTO_MIXED_PRECISION

    # ✅ 修复：确保 scaler 一定被定义（仅 CUDA+AMP 时启用）
    if USE_AMP and torch.cuda.is_available():
        scaler = GradScaler(enabled=True)
    else:
        USE_AMP = False
        scaler = None

    # ===== DataLoader 参数：修复“写死 workers=4 且默认不持久化”的问题 =====
    import config as cfg_module

    if args.workers is not None:
        NUM_WORKERS = int(args.workers)
    else:
        # 优先读取 config 中的配置
        config_workers = int(getattr(cfg_module, 'DATALOADER_NUM_WORKERS', 0))
        
        if platform.system().lower().startswith('win'):
            # [修改] Windows下也尊重config配置，不再强制为0
            # 注意: Windows上多进程DataLoader需要在这个 if __name__ == '__main__': 保护下运行
            NUM_WORKERS = config_workers
        else:
            # Linux等环境加个上限保护，防止挤占CPU导致死锁
            default_workers = config_workers
            NUM_WORKERS = min(default_workers, max(0, (os.cpu_count() or 4) // 2))

    # pin_memory：仅 CUDA 才有意义
    PIN_MEMORY = bool(getattr(cfg_module, 'DATALOADER_PIN_MEMORY', True)) and (not args.no_pin_memory) and (str(DEVICE).startswith('cuda'))

    TIMEOUT = max(0, int(args.timeout or 0)) if NUM_WORKERS > 0 else 0
    PREFETCH = int(getattr(cfg_module, 'DATALOADER_PREFETCH_FACTOR', 2)) if NUM_WORKERS > 0 else None

    # 不传 --persistent_workers 时，使用 config 默认（避免你现在每个 epoch 都重启 workers）
    cfg_persistent_default = bool(getattr(cfg_module, 'DATALOADER_PERSISTENT_WORKERS', True))
    PERSISTENT = bool((args.persistent_workers or cfg_persistent_default) and NUM_WORKERS > 0)

    # 处理渐进式训练
    PRETRAINED_MODEL_PATH_LOCAL = None
    START_EPOCH = 1 # 默认从第1轮开始
    SCHEDULER_STATE = None  # 新增：保存恢复用的 scheduler state dict
    SCALER_STATE = None     # 新增：保存 AMP scaler state dict

    # ✅ 新增：恢复曲线/学习率历史（用于最终画完整曲线）
    RESUME_TRAIN_LOSSES = None
    RESUME_VAL_LOSSES = None
    RESUME_TEST_LOSSES = None
    RESUME_LR_HISTORY = None

    RESUME_CHECKPOINT = None
    RESUME_METADATA = {}
    RESTORE_TRAINING_STATE = True

    if args.resume:
        if os.path.exists(args.resume):
            print(f"\n=== 恢复训练模式 ===")
            print(f"将加载检查点: {args.resume}")
            PRETRAINED_MODEL_PATH_LOCAL = args.resume
            PROGRESSIVE_TRAINING = False # 恢复训练不是渐进式训练
            # 尝试读取检查点头部信息（epoch, optimizer, scheduler, amp_scaler）
            try:
                checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
                RESUME_CHECKPOINT = checkpoint
                RESUME_METADATA = _extract_resume_metadata(checkpoint, args.resume)
                if RESUME_METADATA.get('resume_next_epoch') is not None:
                    START_EPOCH = RESUME_METADATA['resume_next_epoch']
                    print(
                        f"[Resume] Next epoch: {START_EPOCH} "
                        f"(saved epoch: {RESUME_METADATA.get('saved_epoch')})"
                    )

                RESTORE_TRAINING_STATE, checkpoint_phase = _should_restore_training_state(
                    RESUME_METADATA,
                    LATENT_TRAINING_PHASE if USE_DIFFUSION else None
                )
                if not RESTORE_TRAINING_STATE:
                    print(
                        f"[Resume] Phase transition detected: checkpoint phase={checkpoint_phase}, "
                        f"current phase={LATENT_TRAINING_PHASE}"
                    )
                    print(
                        "[Resume] Only model weights and epoch will be restored. "
                        "Optimizer, scheduler, AMP scaler, and histories will be reset."
                    )
                    # 跨阶段恢复（如 ae_only -> diffusion_only）不应沿用旧 epoch。
                    # 否则可能从很大的起始 epoch 开始，导致实际训练轮数不足。
                    START_EPOCH = 1
                    SCHEDULER_STATE = None
                    SCALER_STATE = None
                    RESUME_TRAIN_LOSSES = None
                    RESUME_VAL_LOSSES = None
                    RESUME_TEST_LOSSES = None
                    RESUME_LR_HISTORY = None
                    print("[Resume] Cross-phase run will start from epoch 1")
                elif isinstance(checkpoint, dict):
                    if 'scheduler' in checkpoint:
                        SCHEDULER_STATE = checkpoint['scheduler']
                        print("[Resume] Scheduler state loaded from checkpoint")
                    if 'amp_scaler' in checkpoint:
                        SCALER_STATE = checkpoint['amp_scaler']
                        print("[Resume] AMP scaler state loaded from checkpoint")

                    RESUME_TRAIN_LOSSES = checkpoint.get('train_losses')
                    RESUME_VAL_LOSSES = checkpoint.get('val_losses')
                    RESUME_TEST_LOSSES = checkpoint.get('test_losses')
                    RESUME_LR_HISTORY = checkpoint.get('lr_history')
                else:
                    print("[Resume] Warning: unsupported checkpoint format")
            except Exception as e:
                print(f"[Resume] Warning: failed to read checkpoint metadata: {e}")
        else:
            print(f"错误: 指定的恢复路径 {args.resume} 不存在")
            exit(1)
    elif PROGRESSIVE_TRAINING:
        PRETRAINED_MODEL_PATH_LOCAL = args.model_path or find_pretrained_model(CURRENT_STAGE)
        if not PRETRAINED_MODEL_PATH_LOCAL or not os.path.exists(PRETRAINED_MODEL_PATH_LOCAL):
            print(f"警告: 未找到预训练模型。将从头开始训练 {CURRENT_STAGE}倍 模型。")
            PROGRESSIVE_TRAINING = False
        else:
            if USE_DIFFUSION:
                if load_ae_only:
                    print("[Pretrain] 扩散模式：将仅加载 AE 权重 (latent_autoencoder.*)")
                else:
                    print("[Pretrain] 扩散模式：将加载预训练权重（若层匹配）")
            else:
                # ----------------------------------------------------------------------
                # 2026-04-28 修复: 这段防御代码原本是为 UNet skip-mode (2 通道 bicubic+mask
                # → 1 通道 bicubic) 的历史迁移做保护, 但它无脑对所有非扩散模型生效, 导致
                # SwinIR / 渐进训练 (x2 → x4 warm-start) 永远被强制走"从头训练"路径,
                # x2 训出来的 ckpt 完全用不上。
                #
                # 真正需要这道保护的场景: DOWNSAMPLE_METHOD='skip' 的旧 UNet 2 通道 ckpt。
                # 现在 SwinIR + psf 模式不存在通道数迁移问题, 应放行让加载逻辑自己处理
                # shape mismatch (后面 load_state_dict(strict=False) 会跳过不匹配层)。
                # ----------------------------------------------------------------------
                _is_legacy_skip_unet = (
                    DOWNSAMPLE_METHOD == 'skip'
                    and MODEL_TYPE in ('UNet', 'UNet_4x_Progressive')
                )
                if _is_legacy_skip_unet:
                    print(f"⚠️  [Legacy UNet skip-mode 兼容] 检测到旧 2 通道 (bicubic+mask) → 1 通道迁移, 跳过预训练加载")
                    PROGRESSIVE_TRAINING = False
                    PRETRAINED_MODEL_PATH_LOCAL = None
                else:
                    print(f"[Pretrain] 渐进式训练: 将从 {PRETRAINED_MODEL_PATH_LOCAL}")
                    print(f"           加载 x{CURRENT_STAGE//2 if CURRENT_STAGE >= 2 else 1} 模型权重作为 x{CURRENT_STAGE} warm-start")
                    print(f"           (encoder/RSTB 层会复用, 上采样头 shape mismatch 时自动重新初始化)")
    
    print_config()
    if USE_DIFFUSION:
        if PRETRAINED_MODEL_PATH_LOCAL:
            if load_ae_only:
                print(f"[运行时配置] 预训练权重来源: {PRETRAINED_MODEL_PATH_LOCAL} (仅加载 latent_autoencoder.*)")
            else:
                print(f"[运行时配置] 预训练权重来源: {PRETRAINED_MODEL_PATH_LOCAL}")
        else:
            print("[运行时配置] 预训练权重来源: 无")
    
    # 获取数据文件
    current_data_folder = get_current_data_folder()
    
    # === 修改：使用健壮的配对逻辑 ===
    print(f"正在匹配文件对...\n  LR目录: {current_data_folder}\n  HR目录: {IMZML_FOLDER}\n  后缀: {LR_SUFFIX}")
    if USE_R_PROCESSED_DATA:
        file_pairs = pair_files_robust(current_data_folder, IMZML_FOLDER, LR_SUFFIX, use_r_data=True)
    else:
        file_pairs = pair_files(current_data_folder, IMZML_FOLDER, LR_SUFFIX)
    # ===============================
    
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
    data_load_path, data_save_path, manual_filter, unfiltered_save_path = setup_user_interactions()
    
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
        save_path=None,
        data_format='imzml',
        lr_pad_multiple=16,
        use_whole_image=USE_WHOLE_IMAGE_MODE,
        manual_filter=False,
        auto_split=False
    )
    
    # 如果需要人工筛选，在数据加载后执行
    # 关键逻辑：仅当用户选择"重新处理数据"时（即 data_load_path 为 None），才会执行人工筛选
    if manual_filter and (data_load_path is None) and unfiltered_save_path:
        print(f"\n[Cache] 保存人工筛选前的未筛选数据到: {unfiltered_save_path}")
        try:
            full_dataset.save_processed_data(unfiltered_save_path)
            print("[Cache] ✓ 未筛选缓存保存完成。下次可选择“从预处理数据加载”并指向该文件以重新人工筛选。")
        except Exception as e:
            print(f"[Cache] ⚠️ 保存未筛选缓存失败: {e}")

    # 如果需要人工筛选：无论是“重处理后”还是“从pkl加载后”，都允许执行
    if manual_filter:
        print("\n开始人工筛选patches...")
        selection_path = os.path.join(RESULTS_FOLDER, f"manual_selected_indices_df{DOWNSAMPLE_FACTOR}.pkl")
        selected_indices = full_dataset.manual_patch_filter(save_selected_idx_path=selection_path)
        if selected_indices:
            full_dataset.filter_by_selected_indices(selected_indices)
        else:
            print("警告：未选择任何patch，将继续使用所有patch")

    # 划分数据集（若没有索引）
    if not full_dataset.train_indices:
        full_dataset._split_data()
    else:
        print("使用已存在的划分索引 (来自加载的数据或筛选过程)")

    # 保存筛选后/最终的数据集
    if data_save_path:
        print(f"保存处理后的数据集到 {data_save_path}")
        full_dataset.save_processed_data(data_save_path)
    
    # 获取数据集分割
    train_dataset = full_dataset.get_train_dataset()
    val_dataset = full_dataset.get_val_dataset()
    test_dataset = full_dataset.get_test_dataset()
    
    print(f"数据集划分: 训练{len(train_dataset)}, 验证{len(val_dataset)}, 测试{len(test_dataset)}")
    
    # 保存样本patches
    # save_sample_patches(full_dataset, reference_mzs)
    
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

    if NUM_WORKERS > 0:
        from data_utils.memmap_pairs_dataset import MemmapPairsDataset

        def _memmap_meta(store, name: str):
            # ✅ 优先使用 dataset 保存的 meta
            if hasattr(full_dataset, f"{name}_memmap_meta"):
                meta = getattr(full_dataset, f"{name}_memmap_meta", None)
                if meta:
                    return meta

            if not (hasattr(store, 'filename') and hasattr(store, 'dtype') and hasattr(store, 'shape')):
                try:
                    full_dataset._convert_to_numpy_if_possible()
                except Exception:
                    pass
            if not (hasattr(store, 'filename') and hasattr(store, 'dtype') and hasattr(store, 'shape')):
                print(f"⚠️ {name} 不是 memmap 包装对象，已自动回退到 num_workers=0")
                return None
            return (store.filename, store.dtype, store.shape)

        lr_meta = _memmap_meta(full_dataset.lr_patches, "lr_patches")
        hr_meta = _memmap_meta(full_dataset.hr_patches, "hr_patches")

        if lr_meta is None or hr_meta is None:
            # ✅ 回退到单进程 + 原始 Subset 数据集
            NUM_WORKERS = 0
            base_kwargs['num_workers'] = 0
            base_kwargs['timeout'] = 0  # 关键修复
            base_kwargs.pop('prefetch_factor', None)
            base_kwargs.pop('persistent_workers', None)
            train_dataset = full_dataset.get_train_dataset()
            val_dataset = full_dataset.get_val_dataset()
            test_dataset = full_dataset.get_test_dataset()
        else:
            train_dataset = MemmapPairsDataset(
                lr_meta=lr_meta,
                hr_meta=hr_meta,
                indices=full_dataset.train_indices,
                downsample_factor=DOWNSAMPLE_FACTOR,
                lr_pad_multiple=16,
                enable_augmentation=True,
                norm_strategy=NORM_STRATEGY,
            )
            val_dataset = MemmapPairsDataset(
                lr_meta=lr_meta,
                hr_meta=hr_meta,
                indices=full_dataset.val_indices,
                downsample_factor=DOWNSAMPLE_FACTOR,
                lr_pad_multiple=16,
                enable_augmentation=False,
                norm_strategy=NORM_STRATEGY,
            )
            test_dataset = MemmapPairsDataset(
                lr_meta=lr_meta,
                hr_meta=hr_meta,
                indices=full_dataset.test_indices,
                downsample_factor=DOWNSAMPLE_FACTOR,
                lr_pad_multiple=16,
                enable_augmentation=False,
                norm_strategy=NORM_STRATEGY,
            )

    # ✅【关键修复】在这里真正创建 DataLoader（否则 train_dataloader 未定义）
    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=True,
        **base_kwargs
    )
    val_dataloader = DataLoader(
        val_dataset,
        shuffle=False,
        drop_last=False,
        **base_kwargs
    )
    test_dataloader = DataLoader(
        test_dataset,
        shuffle=False,
        drop_last=False,
        **base_kwargs
    )

    # 设置模型
    model = setup_model_and_training()
    
    # 加载预训练模型
    if PRETRAINED_MODEL_PATH_LOCAL:
        try:
            # 修改接收返回值，获取 config
            model, num_matched, num_mismatched, loaded_config = load_model_with_mismatch_handler(
                model,
                PRETRAINED_MODEL_PATH_LOCAL,
                DEVICE,
                allowed_prefixes=(['latent_autoencoder.'] if (USE_DIFFUSION and load_ae_only) else None)
            )
            print(f"成功加载模型权重: {num_matched} 个匹配层, {num_mismatched} 个不匹配层")

            # 像素残差连接切换：如果旧模型没用残差但新配置开启了，重置 final_head 为近零值
            # 避免 lr_up + old_full_HR_output ≈ 2×HR 的灾难性初始预测
            from config import USE_PIXEL_RESIDUAL
            if bool(USE_PIXEL_RESIDUAL):
                _was_residual = loaded_config.get('use_pixel_residual', False)
                if not _was_residual:
                    _reset_done = False
                    # 旧模型不用残差 → 新模型开启残差 → 必须重初始化 final_head
                    _cond_unet = None
                    if hasattr(model, 'diffusion') and hasattr(model.diffusion, 'denoise_model'):
                        _cond_unet = model.diffusion.denoise_model
                    elif hasattr(model, 'denoise_model'):
                        _cond_unet = model.denoise_model
                    if _cond_unet is not None and hasattr(_cond_unet, 'base_unet') and hasattr(_cond_unet.base_unet, 'final_head'):
                        fh = _cond_unet.base_unet.final_head
                        for p in fh.parameters():
                            nn.init.zeros_(p)
                        _reset_done = True
                        print("✓ [残差切换] 已将 final_head 权重重置为零（旧模型→残差模型过渡）")
                        print("  └─ 初始输出 = lr_up + 0 = bicubic，fine-tune 将逐步学习高频残差")

                    # 非扩散路径（如 SwinIR）：将重建头置零，避免切换后出现基线叠加偏移。
                    if (not _reset_done) and hasattr(model, 'zero_init_reconstruction_head'):
                        model.zero_init_reconstruction_head()
                        _reset_done = True
                        print("✓ [残差切换] 已将 SwinIR 重建头权重重置为零（旧模型→残差模型过渡）")
                        print("  └─ 初始输出 = bilinear(LR) + 0，fine-tune 将逐步学习高频残差")

            # 如果是恢复训练，尝试读取 epoch
            if args.resume and RESUME_METADATA.get('saved_epoch') is not None:
                print(
                    f"[Resume] Loaded checkpoint metadata from epoch {RESUME_METADATA['saved_epoch']} "
                    f"-> next epoch {START_EPOCH}"
                )

        except Exception as e:
            print(f"加载模型时出错: {e}")
            if args.resume:
                print("恢复训练失败，程序退出")
                exit(1)
    else:
        # 从头训练 + USE_PIXEL_RESIDUAL=True：零初始化 final_head
        # 理由：初始 out_res=0 → 初始输出 = lr_up + 0 = bicubic
        # 这样初始 SSIM ≈ 0.85（而非随机初始化的 ~0.5），收敛显著加快
        # 同 ControlNet / ADM / SD 的 zero_module 惯例
        from config import USE_PIXEL_RESIDUAL
        if bool(USE_PIXEL_RESIDUAL) and USE_DIFFUSION:
            _cond_unet = None
            if hasattr(model, 'diffusion') and hasattr(model.diffusion, 'denoise_model'):
                _cond_unet = model.diffusion.denoise_model
            elif hasattr(model, 'denoise_model'):
                _cond_unet = model.denoise_model
            if _cond_unet is not None and hasattr(_cond_unet, 'base_unet') and hasattr(_cond_unet.base_unet, 'final_head'):
                fh = _cond_unet.base_unet.final_head
                for p in fh.parameters():
                    nn.init.zeros_(p)
                print("✓ [从头训练] 已将 final_head 权重零初始化")
                print("  └─ 初始输出 = lr_up + 0 = bicubic，模型只学习高频残差")
                print("  └─ 预期初始 SSIM ≈ 0.85（而非随机初始化的 ~0.5）")
        elif bool(USE_PIXEL_RESIDUAL) and (not USE_DIFFUSION) and hasattr(model, 'zero_init_reconstruction_head'):
            model.zero_init_reconstruction_head()
            print("✓ [从头训练] 已将 SwinIR 重建头权重零初始化")
            print("  └─ 初始输出 = bilinear(LR) + 0，模型只学习高频残差")

    # 训练模型
    # [修改] weight_decay=1e-2：较强正则；是否使用 Dropout 由 config.DROPOUT_RATE 决定（推理时 eval() 会自动禁用 Dropout）
    if USE_DIFFUSION and hasattr(model, 'configure_latent_training_phase'):
        try:
            model.configure_latent_training_phase(LATENT_TRAINING_PHASE)
            print(f"潜变量训练阶段: {LATENT_TRAINING_PHASE}")
        except Exception as e:
            print(f"设置潜变量训练阶段失败，将回退为 joint: {e}")
            model.configure_latent_training_phase('joint')

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=1e-2)
    
    # 如果是恢复训练且checkpoint中有optimizer状态，可以在这里加载 (可选)
    if args.resume and PRETRAINED_MODEL_PATH_LOCAL:
        if not RESTORE_TRAINING_STATE:
            print("[Resume] Cross-phase resume: optimizer, scheduler, AMP scaler, and histories are reset")
        else:
            try:
                checkpoint = RESUME_CHECKPOINT if isinstance(RESUME_CHECKPOINT, dict) else torch.load(
                    PRETRAINED_MODEL_PATH_LOCAL, map_location=DEVICE, weights_only=False
                )
                if isinstance(checkpoint, dict):
                    if 'optimizer' in checkpoint and checkpoint['optimizer'] is not None:
                        try:
                            optimizer.load_state_dict(checkpoint['optimizer'])
                            print("[Resume] Optimizer state restored from checkpoint")
                            # ============================================================
                            # 2026-04-20 修复: load_state_dict 会把 checkpoint 里的旧 LR
                            # 覆盖 config.LEARNING_RATE 的新值。这里强制同步到 config 当前值,
                            # 使得改完 config 里的 LR 后 --resume 能立即生效。
                            # 保留其他 optimizer 状态(momentum / exp_avg / exp_avg_sq)。
                            # ============================================================
                            try:
                                _ckpt_lr_list = [pg.get('lr', None) for pg in optimizer.param_groups]
                                for _pg in optimizer.param_groups:
                                    _pg['lr'] = float(LEARNING_RATE)
                                    # initial_lr 用于某些 scheduler (如 CosineAnnealingLR)
                                    if 'initial_lr' in _pg:
                                        _pg['initial_lr'] = float(LEARNING_RATE)
                                print(f"[Resume] LR override: checkpoint {_ckpt_lr_list} -> config {LEARNING_RATE}")
                            except Exception as _e_lr:
                                print(f"[Resume] LR override failed (non-fatal): {_e_lr}")
                        except Exception as e:
                            print(f"[Resume] Failed to restore optimizer state: {e}")
                    else:
                        print("[Resume] Checkpoint has no optimizer state; using the current optimizer init")
                        print("[Resume] For exact same-phase restarts, prefer *_ckpt_epoch_*.pth files")

                    if 'scheduler' in checkpoint and checkpoint['scheduler'] is not None:
                        SCHEDULER_STATE = checkpoint['scheduler']
                        print("[Resume] Scheduler state ready to restore")
                    if 'amp_scaler' in checkpoint and checkpoint['amp_scaler'] is not None:
                        SCALER_STATE = checkpoint['amp_scaler']
                        print("[Resume] AMP scaler state ready to restore")
            except Exception as e:
                print(f"[Resume] Failed to restore optimizer or scheduler state: {e}")

    # ============================================================
    # 【GAN 模式】构造判别器 + D 优化器 (仅当 --gan)
    # ============================================================
    discriminator = None
    optimizer_D = None
    if args.gan:
        from config import (
            GAN_DISCRIMINATOR_BASE_CHANNELS,
            G_LEARNING_RATE, D_LEARNING_RATE,
            GAN_ADAM_BETA1, GAN_ADAM_BETA2,
        )
        print("\n===== 启用 GAN 对抗训练模式 =====")
        if USE_DIFFUSION:
            raise RuntimeError("GAN 模式与扩散模型不兼容, 请关掉 USE_DIFFUSION 或不要传 --gan")

        # 1. 构造判别器 (输入通道与 HR 一致: MSI 都是 1 通道)
        discriminator = build_discriminator(
            in_channels=1,
            base_channels=GAN_DISCRIMINATOR_BASE_CHANNELS,
            use_log1p_norm=True,
        ).to(DEVICE)
        n_D = sum(p.numel() for p in discriminator.parameters())
        print(f"判别器构建完成: {n_D:,} 参数")

        # 2. 可选: 恢复 D 权重
        if args.gan_resume_d is not None and os.path.exists(args.gan_resume_d):
            try:
                d_ckpt = torch.load(args.gan_resume_d, map_location=DEVICE, weights_only=False)
                if isinstance(d_ckpt, dict) and 'state_dict' in d_ckpt:
                    discriminator.load_state_dict(d_ckpt['state_dict'], strict=False)
                else:
                    discriminator.load_state_dict(d_ckpt, strict=False)
                print(f"✓ D 权重已从 {args.gan_resume_d} 恢复")
            except Exception as e:
                print(f"⚠ D 权重恢复失败: {e}")

        # 3. 覆盖 G 优化器 LR (使用 GAN 专用 LR + Adam β(0.5, 0.999))
        #    注: 如果 --resume 已恢复 optimizer state, 下面会重建 G 优化器并清除状态
        trainable_G = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.Adam(
            trainable_G, lr=G_LEARNING_RATE,
            betas=(GAN_ADAM_BETA1, GAN_ADAM_BETA2),
        )
        print(f"G 优化器重建 (Adam, lr={G_LEARNING_RATE}, "
              f"betas=({GAN_ADAM_BETA1}, {GAN_ADAM_BETA2}))")
        print("  └─ 注意: 如果你用了 --resume, G 的 optimizer 状态已被 GAN 模式重置。")
        print("  └─ 只有模型权重从 v4 checkpoint warm-start。")

        # 4. D 优化器
        optimizer_D = optim.Adam(
            [p for p in discriminator.parameters() if p.requires_grad],
            lr=D_LEARNING_RATE,
            betas=(GAN_ADAM_BETA1, GAN_ADAM_BETA2),
        )
        print(f"D 优化器创建 (Adam, lr={D_LEARNING_RATE})")
        print("===============================\n")

    # ============================================================
    # 【关键修复】训练开始前重定向 stdout/stderr 到日志文件
    # 原因：VSCode Electron renderer 进程有 ~2-4 GB V8 堆限制，
    #       即使减少终端输出，长时间运行后 xterm.js/extension host 仍会触顶 OOM。
    # 方案：让 Python 完全不再向终端写入，所有输出进入日志文件。
    #       你用 VSCode 的「文件」标签打开日志文件，即可实时查看进度。
    # ============================================================
    try:
        from config import REDIRECT_STDOUT_TO_FILE
    except ImportError:
        REDIRECT_STDOUT_TO_FILE = True

    _training_log_path = None
    if REDIRECT_STDOUT_TO_FILE:
        _training_log_path = os.path.join(
            RESULTS_FOLDER,
            f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        try:
            _training_log_file = open(_training_log_path, 'w', buffering=1, encoding='utf-8')
            # 最后一次在终端告知日志位置
            print(f"\n[重定向] 训练输出将全部写入日志文件：\n  {_training_log_path}")
            print("  └─ 在 VSCode 里打开该文件即可实时查看（文件修改后会自动刷新）")
            print("  └─ 训练进行中终端不再有任何输出（避免 VSCode OOM）\n")
            sys.stdout.flush()
            # 保存原始 stdout/stderr 以便训练结束后恢复
            _orig_stdout = sys.stdout
            _orig_stderr = sys.stderr
            sys.stdout = _training_log_file
            sys.stderr = _training_log_file
        except Exception as _e:
            print(f"[警告] 无法创建日志文件 {_training_log_path}: {_e}")
            print("  └─ 将继续使用终端输出（存在 VSCode OOM 风险）")
            _training_log_path = None

    try:
        if USE_DIFFUSION:
            train_losses, val_losses, test_losses, train_metrics_hist, val_metrics_hist = train_diffusion_model(
                model, train_dataloader, val_dataloader, optimizer, NUM_EPOCHS, DEVICE, test_dataloader,
                loss_type=LOSS_TYPE, use_mask=USE_MASK, mask_threshold=MASK_THRESHOLD,
                no_perceptual=NO_PERCEPTUAL, light_perceptual=LIGHT_PERCEPTUAL,
                use_amp=USE_AMP, scaler=scaler, debug=args.debug,
                global_max_log=getattr(full_dataset, 'global_max_log', None),
                start_epoch=START_EPOCH,
                resume_scheduler_state=SCHEDULER_STATE,
                resume_amp_scaler_state=SCALER_STATE,
                resume_train_losses=RESUME_TRAIN_LOSSES,
                resume_val_losses=RESUME_VAL_LOSSES,
                resume_test_losses=RESUME_TEST_LOSSES,
                resume_lr_history=RESUME_LR_HISTORY,
                # 旧 checkpoint 没有就传 None
                resume_train_metrics_history=None,
                resume_val_metrics_history=None
            )
        elif args.gan:
            # ============================================================
            # GAN 对抗训练 (U-Net PatchGAN + hinge loss, 2026-04-17)
            # 目标: 打破 v4 回归均值-模糊陷阱, 恢复高频纹理
            # 强烈建议配合 --resume <v4_best.pth> 做 warm-start
            # ============================================================
            train_losses, val_losses, test_losses, train_metrics_hist, val_metrics_hist = train_gan(
                model, discriminator,
                train_dataloader, val_dataloader,
                optimizer_G=optimizer, optimizer_D=optimizer_D,
                num_epochs=NUM_EPOCHS, device=DEVICE, test_dataloader=test_dataloader,
                no_perceptual=NO_PERCEPTUAL, light_perceptual=LIGHT_PERCEPTUAL,
                use_amp=USE_AMP,
                scaler_G=scaler, scaler_D=None,       # D 内部会自动创建 scaler
                debug=args.debug,
                start_epoch=START_EPOCH,
                # 注: GAN 模式重建优化器, 不复用旧 scheduler/scaler state
                resume_scheduler_state_G=None, resume_scheduler_state_D=None,
                resume_amp_scaler_state_G=None, resume_amp_scaler_state_D=None,
                resume_train_losses=RESUME_TRAIN_LOSSES,
                resume_val_losses=RESUME_VAL_LOSSES,
                resume_test_losses=RESUME_TEST_LOSSES,
                resume_lr_history=RESUME_LR_HISTORY,
                resume_train_metrics_history=None,
                resume_val_metrics_history=None,
            )
        else:
            train_losses, val_losses, test_losses, train_metrics_hist, val_metrics_hist = train_model(
                model, train_dataloader, val_dataloader, optimizer, NUM_EPOCHS, DEVICE, test_dataloader,
                loss_type=LOSS_TYPE, norm_strategy=full_dataset.norm_strategy,
                global_scale_factor=full_dataset.global_scale_factor, use_mask=USE_MASK,
                mask_threshold=MASK_THRESHOLD, no_perceptual=NO_PERCEPTUAL,
                light_perceptual=LIGHT_PERCEPTUAL, use_amp=USE_AMP, scaler=scaler, debug=args.debug,
                start_epoch=START_EPOCH,
                resume_scheduler_state=SCHEDULER_STATE,
                resume_amp_scaler_state=SCALER_STATE,
                resume_train_losses=RESUME_TRAIN_LOSSES,
                resume_val_losses=RESUME_VAL_LOSSES,
                resume_test_losses=RESUME_TEST_LOSSES,
                resume_lr_history=RESUME_LR_HISTORY,
                resume_train_metrics_history=None,
                resume_val_metrics_history=None
            )
    except Exception as e:
        print(f"训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        # 在异常情况下也希望做清理（除非用户指定保留）
        if not args.keep_memmap:
            try:
                # 显式删除引用以释放文件句柄
                if 'train_dataloader' in locals(): del train_dataloader
                if 'val_dataloader' in locals(): del val_dataloader
                if 'full_dataset' in locals(): del full_dataset
                gc.collect() # 强制垃圾回收

                # 这里的逻辑保持不变，因为对象已经删除了，现在尝试删文件更有可能成功
                import tempfile, glob, shutil
                tmp = tempfile.gettempdir()
                for p in glob.glob(os.path.join(tmp, 'msi_memmap_*')):
                    try:
                        shutil.rmtree(p)
                        print(f"[fallback cleanup] 已删除 {p}")
                    except Exception as e2:
                        print(f"[fallback cleanup] 删除失败 {p}: {e2}")
            except Exception as ee:
                print(f"[cleanup] 失败: {ee}")
        raise
    else:
        pass
    finally:
        # 恢复 stdout/stderr（如果之前做了重定向）
        if _training_log_path is not None:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
                sys.stdout = _orig_stdout
                sys.stderr = _orig_stderr
                try:
                    _training_log_file.close()
                except Exception:
                    pass
                print(f"\n[重定向] 训练输出已保存至：{_training_log_path}")
            except Exception:
                pass
    
    # 保存模型和结果
    save_and_suggest_next_stage(model, train_losses, val_losses, test_losses, full_dataset=full_dataset)
    
    # 绘制损失曲线
    loss_plot_path = os.path.join(RESULTS_FOLDER, f"training_loss_curves_x{CURRENT_STAGE}.png")
    plot_loss_curves(
        train_losses, val_losses, test_losses, loss_plot_path,
        train_metrics_history=train_metrics_hist,
        val_metrics_history=val_metrics_hist
    )
    
    # 保存训练参数（传入损失相关参数）
    save_training_parameters(
        full_dataset=full_dataset, model=model,
        train_losses=train_losses, val_losses=val_losses,
        test_losses=test_losses,
        loss_type=LOSS_TYPE, use_mask=USE_MASK, mask_threshold=MASK_THRESHOLD,
        no_perceptual=NO_PERCEPTUAL, light_perceptual=LIGHT_PERCEPTUAL, use_amp=USE_AMP,
        lambda_grad=None, lambda_fft=None, lambda_tv=None
    )

    # === [新增] 将正常流程的 Cleanup 移动到最后，并强制释放内存句柄 ===
    if not args.keep_memmap:
        print("正在执行最终清理...")
        try:
            # 1. 尝试调用数据集自带的清理方法（如果尚未销毁）
            if 'full_dataset' in locals() and hasattr(full_dataset, 'cleanup_memmap'):
                full_dataset.cleanup_memmap()
            
            # 2. 强制销毁对象释放 Windows 文件锁
            if 'train_dataloader' in locals(): del train_dataloader
            if 'val_dataloader' in locals(): del val_dataloader
            if 'full_dataset' in locals(): del full_dataset
            
            # 3. 强制运行垃圾回收，确保 __del__ 被调用，句柄被关闭
            gc.collect() 
            
            # 4. 再次检查并清理残留文件夹（防止 __del__ 没删干净）
            import tempfile, glob, shutil
            tmp = tempfile.gettempdir()
            # 稍微等待一下 OS 释放锁
            time.sleep(0.5) 
            for p in glob.glob(os.path.join(tmp, 'msi_memmap_*')):
                try:
                    shutil.rmtree(p)
                    print(f"[final cleanup] 已移除残留目录: {p}")
                except OSError:
                    # 如果仍然被锁或者是别的进程的，就忽略
                    pass
        except Exception as e:
            print(f"[final cleanup] 清理步骤出现非关键错误: {e}")

    print("--- 脚本执行完毕 ---")

if __name__ == '__main__':
    main()