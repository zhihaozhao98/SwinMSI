import os
import torch

# 路径配置
IMZML_FOLDER = r"D:\metaspace data\downsampled-2-skip\6-filter_spatial_coherence\6.3-filtered\sc_filtered_100_thr"
REF_MZ_FILE = r"D:\metaspace data\downsampled-2-skip\6-filter_spatial_coherence\6.2-filtered_mzs\peaks_above_10_sc.npy"
LR_SUFFIX = "_downsampled_2_skip.imzML"  # 修改后缀以反映跳采样方式

# 数据处理配置
DOWNSAMPLE_FACTOR = 2
DOWNSAMPLE_METHOD = 'skip'  # 新增，可选 'average' 或 'skip'
PATCH_SIZE_LR = 32
PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
STEP_FACTOR = 0.75 # 步长因子，决定每个patch的重叠程度
STEP_LR = int(PATCH_SIZE_LR * STEP_FACTOR)
STEP_HR = int(PATCH_SIZE_HR * STEP_FACTOR)
MAX_PATCHES_PER_FILE = 500000
MZ_CHANNEL_BATCH_SIZE = 10

# 数据集划分配置
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
RANDOM_SEED = 42

# 新增：数据归一化配置
NORM_STRATEGY = 'batch'  # 可选: 'absolute', 'patch', 'image', 'channel', 'joint_scale', 'batch', 'mixed', 'log'
# 归一化策略说明:
# - 'absolute': 使用绝对值归一化，保留绝对强度，可配合全局缩放因子使用
# - 'patch': 每个patch独立归一化
# - 'image': 整个图像归一化
# - 'channel': 每个m/z通道独立归一化
# - 'joint_scale': 结合全局和局部信息进行归一化，保持HR和LR之间相对比例的联合缩放
# - 'batch': 在批处理维度上归一化，批次级归一化（需要特殊的collate函数）
# - 'mixed': 混合多种归一化策略，混合归一化（默认通道级和图像级的结合）

GLOBAL_SCALE_FACTOR = 0.01  # 全局缩放因子，仅在某些归一化策略下使用

# 训练配置
BATCH_SIZE = 32
LEARNING_RATE = 1e-5
NUM_EPOCHS = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOSS_TYPE = 'mse'  # 可选值: 'mse', 'ssim', 'edge', 'frequency', 'comprehensive', 'mae'

# 显示配置信息的函数
def print_config():
    print(f"使用设备: {DEVICE}")
    print(f"配置: PATCH_SIZE_LR={PATCH_SIZE_LR}, PATCH_SIZE_HR={PATCH_SIZE_HR}, STEP_LR={STEP_LR}, STEP_HR={STEP_HR}")
    print(f"数据集划分: 训练集={TRAIN_RATIO*100:.0f}%, 验证集={VAL_RATIO*100:.0f}%, 测试集={(1-TRAIN_RATIO-VAL_RATIO)*100:.0f}%")
    print(f"DOWNSAMPLE_FACTOR={DOWNSAMPLE_FACTOR}, DOWNSAMPLE_METHOD='{DOWNSAMPLE_METHOD}'")  # 新增显示下采样方法
    print(f"归一化策略: {NORM_STRATEGY}" + (f", 全局缩放因子: {GLOBAL_SCALE_FACTOR}" if GLOBAL_SCALE_FACTOR is not None else ""))