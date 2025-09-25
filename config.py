import os
import torch

# 路径配置
IMZML_FOLDER = r"D:\metaspace data\test\4倍skip\1-peak picking"  # 原始数据文件夹
BASE_FOLDER = r"D:\metaspace data\test\4倍skip\1-peak picking"  # 基础文件夹

# 下采样数据文件夹 - 使用字典便于程序动态选择
DOWNSAMPLED_FOLDERS = {
    2: {
        'average': os.path.join(BASE_FOLDER, "downsampled-2-average"),
        'skip': os.path.join(BASE_FOLDER, "downsampled-2-skip")
    },
    4: {
        'average': os.path.join(BASE_FOLDER, "downsampled-4-average"),
        'skip': os.path.join(BASE_FOLDER, "downsampled-4-skip")
    },
    8: {
        'average': os.path.join(BASE_FOLDER, "downsampled-8-average"),
        'skip': os.path.join(BASE_FOLDER, "downsampled-8-skip")
    }
}

# 渐进式训练配置
PROGRESSIVE_TRAINING = True  # 是否启用渐进式训练
CURRENT_STAGE = 4  # 当前训练阶段: 2倍/4倍/8倍
PRETRAINED_MODEL_PATH = None  # 预训练模型路径，将在main.py中动态设置

# 数据处理配置
DOWNSAMPLE_FACTOR = CURRENT_STAGE  # 自动根据训练阶段设置
DOWNSAMPLE_METHOD = 'skip'  # 可选 'average' 或 'skip'
PATCH_SIZE_LR = 64
PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
STEP_FACTOR = 0.75  # 步长因子，决定每个patch的重叠程度
STEP_LR = int(PATCH_SIZE_LR * STEP_FACTOR)
STEP_HR = int(PATCH_SIZE_HR * STEP_FACTOR)
MAX_PATCHES_PER_FILE = 500000
MZ_CHANNEL_BATCH_SIZE = 10
LR_SUFFIX_TEMPLATE = "_downsampled_{factor}_{method}.imzML"

# 自动根据当前阶段生成LR后缀
# LR_SUFFIX = LR_SUFFIX_TEMPLATE.format(factor=DOWNSAMPLE_FACTOR)
LR_SUFFIX = LR_SUFFIX_TEMPLATE.format(factor=DOWNSAMPLE_FACTOR, method=DOWNSAMPLE_METHOD)

# 引用文件路径
REF_MZ_FILE = r"D:/metaspace data/test/4倍skip/1-peak picking/4.1-get_reference_spectrum/cmz.npy"

# 数据集划分配置
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
RANDOM_SEED = 42
MZ_TOLERANCE = 0.05  # 全局容差值

# 数据归一化配置
NORM_STRATEGY = 'patch'
GLOBAL_SCALE_FACTOR = 1

# 卷积bias配置：有归一化层时一般关，无归一化层时一般开
CONV_BIAS_WITH_NORM = False   # 如 Conv -> GroupNorm/GN/BN -> ...
CONV_BIAS_NO_NORM   = False    # 如 最后输出头、无归一化的小卷积等

# 训练配置
BATCH_SIZE = 1
LEARNING_RATE = 1e-4 
NUM_EPOCHS = 300
PATIENCE = 30
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOSS_TYPE = 'light_comprehensive'  # 可选值: 'mse', 'ssim', 'edge', 'frequency', 'comprehensive', 'mae', 'light_comprehensive'

# Dropout配置
DROPOUT_RATE = 0.0  # 模型dropout率，0.0表示无dropout

# 4x超分专用配置
USE_PROGRESSIVE_MODEL = True  # 是否使用专为4x设计的渐进式UNet
MODEL_TYPE = 'UNet_4x_Progressive'  # 模型类型

# 结果保存路径 - 根据当前阶段自动生成
RESULTS_FOLDER = os.path.join(BASE_FOLDER, f"results_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}")
os.makedirs(RESULTS_FOLDER, exist_ok=True)  # 确保结果文件夹存在

# Patch筛选相关阈值（HR和LR分别设置）
PATCH_HR_MIN_NONZERO_RATIO = 0.1         # HR patch内有信号点比例阈值
PATCH_HR_MIN_INTENSITY_THRESHOLD = 0.0    # HR patch内信号最小值阈值
PATCH_HR_MAX_INTENSITY_THRESHOLD = 0    # HR patch内信号最大值阈值

PATCH_LR_MIN_NONZERO_RATIO = 0.1         # LR patch内有信号点比例阈值
PATCH_LR_MIN_INTENSITY_THRESHOLD = 0.0    # LR patch内信号最小值阈值
PATCH_LR_MAX_INTENSITY_THRESHOLD = 0    # LR patch内信号最大值阈值（举例，实际可自行设定）

# 添加聚类方法配置
MZ_CLUSTERING_METHOD = 'dbscan'  # 可选 'simple' 或 'dbscan'

def get_current_data_folder():
    """
    根据当前训练阶段和下采样方法获取LR数据文件夹
    """
    lr_factor = CURRENT_STAGE
    if lr_factor not in DOWNSAMPLED_FOLDERS:
        raise ValueError(f"未找到下采样倍数为{lr_factor}的数据文件夹，请检查DOWNSAMPLED_FOLDERS配置。")
    return DOWNSAMPLED_FOLDERS[lr_factor][DOWNSAMPLE_METHOD]

def get_current_lr_suffix():
    """
    获取当前阶段对应的LR文件后缀
    """
    lr_factor = CURRENT_STAGE
    return LR_SUFFIX_TEMPLATE.format(factor=lr_factor, method=DOWNSAMPLE_METHOD)

def get_current_stage_suffix():
    """
    获取当前训练阶段的后缀，格式为_x{倍数}_{下采样方法}
    """
    return f"_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}"

# 显示配置信息的函数
def print_config():
    print(f"\n===== 训练配置 =====")
    print(f"训练阶段: {CURRENT_STAGE}倍超分辨率")
    print(f"模型类型: {MODEL_TYPE if USE_PROGRESSIVE_MODEL else 'UNet'}")
    print(f"下采样方法: {DOWNSAMPLE_METHOD}")
    print(f"数据文件夹: {get_current_data_folder()}")
    print(f"LR文件后缀: {LR_SUFFIX}")
    print(f"使用设备: {DEVICE}")
    print(f"配置: PATCH_SIZE_LR={PATCH_SIZE_LR}, PATCH_SIZE_HR={PATCH_SIZE_HR}")
    print(f"步长: STEP_LR={STEP_LR}, STEP_HR={STEP_HR}")
    print(f"数据集划分: 训练集={TRAIN_RATIO*100:.0f}%, 验证集={VAL_RATIO*100:.0f}%, 测试集={(1-TRAIN_RATIO-VAL_RATIO)*100:.0f}%")
    print(f"归一化策略: {NORM_STRATEGY}" + (f", 全局缩放因子: {GLOBAL_SCALE_FACTOR}" if GLOBAL_SCALE_FACTOR is not None else ""))
    print(f"批次大小: {BATCH_SIZE}, 学习率: {LEARNING_RATE}")
    
    if USE_PROGRESSIVE_MODEL:
        print(f"使用渐进式4x模型: 是")
        print(f"  └─ 模型架构: UNet主体(1x→2x) + 渐进式上采样(2x→4x)")
        print(f"  └─ 特殊优化: 无Dropout, PixelShuffle, 残差融合")
    elif PROGRESSIVE_TRAINING and PRETRAINED_MODEL_PATH:
        prev_stage = CURRENT_STAGE // 2
        print(f"渐进式训练: 是")
        print(f"  └─ 预训练模型: {PRETRAINED_MODEL_PATH}")
        print(f"  └─ 训练路径: {prev_stage}倍 → {CURRENT_STAGE}倍")
    else:
        print(f"渐进式训练: 否 (从头开始训练)")
    
    print(f"损失函数: {LOSS_TYPE}")
    print(f"结果保存文件夹: {RESULTS_FOLDER}")
    print("=====================\n")

def update_stage_config(stage, downsample_method=None):
    """
    更新当前训练阶段的配置
    
    参数:
        stage: 训练阶段 (2, 4, 或 8)
        downsample_method: 下采样方法 ('average' 或 'skip')
    """
    global CURRENT_STAGE, DOWNSAMPLE_FACTOR, PATCH_SIZE_HR, STEP_HR, LR_SUFFIX, RESULTS_FOLDER
    
    # 验证阶段有效性
    if stage not in [2, 4, 8]:
        raise ValueError("训练阶段必须是 2, 4 或 8")
    
    # 更新下采样方法（如果提供）
    global DOWNSAMPLE_METHOD
    if downsample_method is not None:
        if downsample_method not in ['average', 'skip']:
            raise ValueError("下采样方法必须是 'average' 或 'skip'")
        DOWNSAMPLE_METHOD = downsample_method
    
    # 更新相关配置
    CURRENT_STAGE = stage
    DOWNSAMPLE_FACTOR = stage
    PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
    STEP_HR = int(PATCH_SIZE_HR * STEP_FACTOR)
    
    # 修改LR后缀生成方式，使用 get_current_lr_suffix
    LR_SUFFIX = get_current_lr_suffix()
    
    RESULTS_FOLDER = os.path.join(BASE_FOLDER, f"results_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}")
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    
    print(f"配置已更新到 {CURRENT_STAGE}倍训练阶段，下采样方法: {DOWNSAMPLE_METHOD}")
    print(f"LR文件后缀设置为: {LR_SUFFIX}")

def update_patch_filter_config(
    hr_min_nonzero_ratio=None, hr_min_intensity_threshold=None, hr_max_intensity_threshold=None,
    lr_min_nonzero_ratio=None, lr_min_intensity_threshold=None, lr_max_intensity_threshold=None
):
    """动态更新HR和LR patch筛选相关阈值"""
    global PATCH_HR_MIN_NONZERO_RATIO, PATCH_HR_MIN_INTENSITY_THRESHOLD, PATCH_HR_MAX_INTENSITY_THRESHOLD
    global PATCH_LR_MIN_NONZERO_RATIO, PATCH_LR_MIN_INTENSITY_THRESHOLD, PATCH_LR_MAX_INTENSITY_THRESHOLD
    if hr_min_nonzero_ratio is not None:
        PATCH_HR_MIN_NONZERO_RATIO = hr_min_nonzero_ratio
    if hr_min_intensity_threshold is not None:
        PATCH_HR_MIN_INTENSITY_THRESHOLD = hr_min_intensity_threshold
    if hr_max_intensity_threshold is not None:
        PATCH_HR_MAX_INTENSITY_THRESHOLD = hr_max_intensity_threshold
    if lr_min_nonzero_ratio is not None:
        PATCH_LR_MIN_NONZERO_RATIO = lr_min_nonzero_ratio
    if lr_min_intensity_threshold is not None:
        PATCH_LR_MIN_INTENSITY_THRESHOLD = lr_min_intensity_threshold
    if lr_max_intensity_threshold is not None:
        PATCH_LR_MAX_INTENSITY_THRESHOLD = lr_max_intensity_threshold
    print(f"已更新HR patch筛选阈值: min_nonzero_ratio={PATCH_HR_MIN_NONZERO_RATIO}, min_intensity_threshold={PATCH_HR_MIN_INTENSITY_THRESHOLD}, max_intensity_threshold={PATCH_HR_MAX_INTENSITY_THRESHOLD}")
    print(f"已更新LR patch筛选阈值: min_nonzero_ratio={PATCH_LR_MIN_NONZERO_RATIO}, min_intensity_threshold={PATCH_LR_MIN_INTENSITY_THRESHOLD}, max_intensity_threshold={PATCH_LR_MAX_INTENSITY_THRESHOLD}")