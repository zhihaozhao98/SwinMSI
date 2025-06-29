import os
import torch

# 路径配置
IMZML_FOLDER = r"D:\metaspace data\all"  # 原始数据文件夹
BASE_FOLDER = r"D:\metaspace data"  # 基础文件夹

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

# LR文件后缀模板，将根据选择的下采样因子和方法动态生成
LR_SUFFIX_TEMPLATE = "_downsampled_{factor}.imzML"  

# 渐进式训练配置
PROGRESSIVE_TRAINING = True  # 是否启用渐进式训练
CURRENT_STAGE = 4  # 当前训练阶段: 2倍/4倍/8倍
PRETRAINED_MODEL_PATH = None  # 预训练模型路径，将在main.py中动态设置

# 数据处理配置
DOWNSAMPLE_FACTOR = CURRENT_STAGE  # 自动根据训练阶段设置
DOWNSAMPLE_METHOD = 'average'  # 可选 'average' 或 'skip'
PATCH_SIZE_LR = 32
PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
STEP_FACTOR = 0.75  # 步长因子，决定每个patch的重叠程度
STEP_LR = int(PATCH_SIZE_LR * STEP_FACTOR)
STEP_HR = int(PATCH_SIZE_HR * STEP_FACTOR)
MAX_PATCHES_PER_FILE = 500000
MZ_CHANNEL_BATCH_SIZE = 10

# 自动根据当前阶段生成LR后缀
LR_SUFFIX = LR_SUFFIX_TEMPLATE.format(factor=DOWNSAMPLE_FACTOR, method=DOWNSAMPLE_METHOD)

# 引用文件路径
REF_MZ_FILE = r"D:\metaspace data\downsampled-4-average\6-filter_spatial_coherence\6.2-filtered_mzs\peaks_above_10_sc.npy"

# 数据集划分配置
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
RANDOM_SEED = 42

# 数据归一化配置
NORM_STRATEGY = 'absolute'  # 可选: 'absolute', 'patch', 'image', 'channel', 'joint_scale', 'batch', 'mixed', 'log'
GLOBAL_SCALE_FACTOR = 0.01  # 全局缩放因子，仅在某些归一化策略下使用

# 训练配置
BATCH_SIZE = 32
LEARNING_RATE = 1e-5
NUM_EPOCHS = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOSS_TYPE = 'mse'  # 可选值: 'mse', 'ssim', 'edge', 'frequency', 'comprehensive', 'mae'

# 结果保存路径 - 根据当前阶段自动生成
RESULTS_FOLDER = os.path.join(BASE_FOLDER, f"results_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}")
os.makedirs(RESULTS_FOLDER, exist_ok=True)  # 确保结果文件夹存在

def get_current_data_folder():
    """根据当前训练阶段和下采样方法获取数据文件夹"""
    return DOWNSAMPLED_FOLDERS[CURRENT_STAGE][DOWNSAMPLE_METHOD]

# 显示配置信息的函数
def print_config():
    print(f"\n===== 训练配置 =====")
    print(f"训练阶段: {CURRENT_STAGE}倍超分辨率")
    print(f"下采样方法: {DOWNSAMPLE_METHOD}")
    print(f"数据文件夹: {get_current_data_folder()}")
    print(f"LR文件后缀: {LR_SUFFIX}")
    print(f"使用设备: {DEVICE}")
    print(f"配置: PATCH_SIZE_LR={PATCH_SIZE_LR}, PATCH_SIZE_HR={PATCH_SIZE_HR}")
    print(f"步长: STEP_LR={STEP_LR}, STEP_HR={STEP_HR}")
    print(f"数据集划分: 训练集={TRAIN_RATIO*100:.0f}%, 验证集={VAL_RATIO*100:.0f}%, 测试集={(1-TRAIN_RATIO-VAL_RATIO)*100:.0f}%")
    print(f"归一化策略: {NORM_STRATEGY}" + (f", 全局缩放因子: {GLOBAL_SCALE_FACTOR}" if GLOBAL_SCALE_FACTOR is not None else ""))
    print(f"批次大小: {BATCH_SIZE}, 学习率: {LEARNING_RATE}")
    if PROGRESSIVE_TRAINING and PRETRAINED_MODEL_PATH:
        print(f"渐进式训练: 是, 加载预训练模型: {PRETRAINED_MODEL_PATH}")
    else:
        print(f"渐进式训练: {'是' if PROGRESSIVE_TRAINING else '否'}")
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
    
    # 修改LR后缀生成方式，只使用因子不包含方法名
    LR_SUFFIX = LR_SUFFIX_TEMPLATE.format(factor=DOWNSAMPLE_FACTOR)
    
    RESULTS_FOLDER = os.path.join(BASE_FOLDER, f"results_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}")
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    
    print(f"配置已更新到 {CURRENT_STAGE}倍训练阶段，下采样方法: {DOWNSAMPLE_METHOD}")
    print(f"LR文件后缀设置为: {LR_SUFFIX}")