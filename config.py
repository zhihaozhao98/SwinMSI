import os
import torch

# ===== 路径相关 =====
IMZML_FOLDER = r"D:\metaspace data\test\4倍skip\1-peak picking"
BASE_FOLDER = r"D:\metaspace data\test\4倍skip\1-peak picking"
REF_MZ_FILE = r"D:/metaspace data/test/4倍skip/1-peak picking/4.1-get_reference_spectrum/cmz.npy"

# IMZML_FOLDER = r"D:\metaspace data\all\1-peak picking"
# BASE_FOLDER = r"D:\metaspace data\all\1-peak picking"
# REF_MZ_FILE = r"D:\metaspace data\all\1-peak picking\4.1-get_reference_spectrum\cmz.npy"

DOWNSAMPLED_FOLDERS = {
    2: {'average': os.path.join(BASE_FOLDER, "downsampled-2-average"), 'skip': os.path.join(BASE_FOLDER, "downsampled-2-skip")},
    4: {'average': os.path.join(BASE_FOLDER, "downsampled-4-average"), 'skip': os.path.join(BASE_FOLDER, "downsampled-4-skip")},
    8: {'average': os.path.join(BASE_FOLDER, "downsampled-8-average"), 'skip': os.path.join(BASE_FOLDER, "downsampled-8-skip")}
}
LR_SUFFIX_TEMPLATE = "_downsampled_{factor}_{method}.imzML"

# ===== 训练阶段与模型配置 =====
PROGRESSIVE_TRAINING = True
CURRENT_STAGE = 4
PRETRAINED_MODEL_PATH = None
DOWNSAMPLE_FACTOR = CURRENT_STAGE
DOWNSAMPLE_METHOD = 'skip'
USE_PROGRESSIVE_MODEL = True
MODEL_TYPE = 'UNet_4x_Progressive'

# ===== Patch与数据处理相关 =====
PATCH_SIZE_LR = 512
PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
STEP_FACTOR = 0.75
STEP_LR = int(PATCH_SIZE_LR * STEP_FACTOR)
STEP_HR = int(PATCH_SIZE_HR * STEP_FACTOR)
MAX_PATCHES_PER_FILE = 500000
MZ_CHANNEL_BATCH_SIZE = 10
LR_SUFFIX = LR_SUFFIX_TEMPLATE.format(factor=DOWNSAMPLE_FACTOR, method=DOWNSAMPLE_METHOD)
USE_WHOLE_IMAGE_MODE = True
LR_PAD_MULTIPLE = 16
HR_PAD_MULTIPLE = LR_PAD_MULTIPLE * CURRENT_STAGE

# ===== 数据集划分 =====
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
RANDOM_SEED = 42
MZ_TOLERANCE = 0.05

# ===== Patch筛选相关阈值 =====
# 新增：筛选模式
# 'absolute': 绝对强度阈值 (例如 100, 适用于已知底噪的情况)
# 'relative_image': 相对强度阈值 (相对于当前整张图像最大值的比例, 例如 0.01 表示 1%)
PATCH_FILTER_MODE = 'absolute'

PATCH_HR_MIN_NONZERO_RATIO = 0.01       # Patch中至少有 1% 的像素需要超过强度阈值
PATCH_HR_MIN_INTENSITY_THRESHOLD = 0 # 强度阈值 (若模式为 relative_image，则指 1% Max)
PATCH_HR_MAX_INTENSITY_THRESHOLD = 0    # 0 表示无上限
PATCH_LR_MIN_NONZERO_RATIO = 0.01
PATCH_LR_MIN_INTENSITY_THRESHOLD = 0
PATCH_LR_MAX_INTENSITY_THRESHOLD = 0
PATCH_MIN_CONNECTED_COMPONENT_SIZE = 50
PATCH_MIN_MAX_COMPONENT_RATIO = 0.1

# ===== 归一化与掩码相关 =====
NORM_STRATEGY = 'sqrt_unified_diffusion_norm'
GLOBAL_SCALE_FACTOR = 1
MSI_ZERO_MASK_THRESHOLD = 1
USE_DYNAMIC_MASK = False
DYNAMIC_MASK_PERCENTILE = 5
LOG_EXPAND_RATIO = 0.0
LOG_HIGH_CLIP = 99.5
DESPIKE_MEDIAN_K = 3

# ===== 数据增强 =====
ENABLE_AUGMENTATION = False      # 总开关
AUGMENTATION_PROB = 0.5         # 强度增强概率(如果开启)
AUGMENTATION_ROTATION = True    # 启用随机旋转
AUGMENTATION_FLIP = True        # 启用随机翻转
AUGMENTATION_INTENSITY = True  # 启用强度抖动(默认关闭，以免影响定量准确性)

# ===== 推理相关 =====
INFERENCE_EMPTY_CHANNEL_MIN_ACTIVE_RATIO = 0.0
INFERENCE_LR_INTENSITY_GATE = False
INFERENCE_LR_GATE_POWER = 0.6
SAVE_MIN_INTENSITY = 0
INFERENCE_CHANNEL_BATCH_SIZE = 8
INFERENCE_MEMORY_CLEANUP_INTERVAL = 10
AUTO_CROP_TO_REF = True

# ===== 模型结构与训练参数 =====
CONV_BIAS_WITH_NORM = False
CONV_BIAS_NO_NORM = False
BATCH_SIZE = 1
LEARNING_RATE = 5e-5
NUM_EPOCHS = 300
PATIENCE = 30
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOSS_TYPE = 'l1'
LOSS_DEBUG_INTERVAL = 0
DROPOUT_RATE = 0.25
# === 新增：Checkpoint 间隔（单位：epoch） ===
CHECKPOINT_INTERVAL = 0

# ===== 扩散模型相关 =====
USE_DIFFUSION = True
DIFFUSION_TIMESTEPS = 1000
DIFFUSION_BETA_SCHEDULE = "cosine"
DIFFUSION_SAMPLING_STEPS = 250
DIFFUSION_ETA = 0.0
DIFFUSION_CLIP_EACH_STEP = False
DIFFUSION_FINAL_CLIP_RANGE = (-1.0, 1.0)
USE_BBDM = True
BBDM_MODEL_MEAN_TYPE = 'epsilon'
BBDM_MODEL_VAR_TYPE = 'fixed_small'

# ===== 损失函数相关 =====
LAMBDA_GRAD = 0.5
LAMBDA_FFT = 0.5
LAMBDA_TV = 0.0

# ===== 梯度累积与训练优化 =====
GRADIENT_ACCUMULATION_STEPS = 16
USE_LIGHTWEIGHT_PERCEPTUAL = True
DISABLE_PERCEPTUAL_LOSS = False
USE_AUTO_MIXED_PRECISION = False

# --- 评估筛选配置 ---
EVAL_USE_TOP_K = True          # 是否启用 Top-K 筛选
EVAL_TOP_K_NUM = 100           # 只取质量最好的前 100 个通道计算平均指标
EVAL_SORT_METRIC = 'intensity' # 排序标准: 'intensity' (总强度), 'structure' (连通性+强度)

# ===== 结果保存路径 =====
RESULTS_FOLDER = os.path.join(BASE_FOLDER, f"results_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}")
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# ===== 聚类方法配置 =====
MZ_CLUSTERING_METHOD = 'dbscan'

# ===== 工具函数 =====
def get_current_data_folder():
    lr_factor = CURRENT_STAGE
    if lr_factor not in DOWNSAMPLED_FOLDERS:
        raise ValueError(f"未找到下采样倍数为{lr_factor}的数据文件夹，请检查DOWNSAMPLED_FOLDERS配置。")
    return DOWNSAMPLED_FOLDERS[lr_factor][DOWNSAMPLE_METHOD]

def get_current_lr_suffix():
    lr_factor = CURRENT_STAGE
    return LR_SUFFIX_TEMPLATE.format(factor=lr_factor, method=DOWNSAMPLE_METHOD)

def get_current_stage_suffix():
    return f"_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}"

def print_config():
    print(f"\n===== 训练配置 =====")
    print(f"训练阶段: {CURRENT_STAGE}倍超分辨率")
    if USE_WHOLE_IMAGE_MODE:
        print(f"输入模式: 整图输入（每个m/z通道作为一个样本）")
        print(f"  └─ LR padding到{LR_PAD_MULTIPLE}的倍数，HR自动调整")
    else:
        print(f"输入模式: 滑动窗口patch")
        print(f"  └─ PATCH_SIZE_LR={PATCH_SIZE_LR}, PATCH_SIZE_HR={PATCH_SIZE_HR}")
    if USE_DIFFUSION:
        print(f"模型类型: {'BBDM布朗桥扩散模型' if USE_BBDM else 'DDPM扩散模型'}")
        print(f"  └─ 扩散步数: {DIFFUSION_TIMESTEPS}")
        print(f"  └─ Beta调度: {DIFFUSION_BETA_SCHEDULE}")
        print(f"  └─ 采样步数: {DIFFUSION_SAMPLING_STEPS}")
        print(f"  └─ 采样eta: {DIFFUSION_ETA}")
        if USE_BBDM:
            print(f"  └─ BBDM模式: 从LR精炼到HR")
            print(f"  └─ 预测目标: {BBDM_MODEL_MEAN_TYPE}")
            print(f"  └─ 梯度累积: {GRADIENT_ACCUMULATION_STEPS}步")
    else:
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
    # === 新增：输出Checkpoint间隔 ===
    print(f"Checkpoint间隔: 每 {CHECKPOINT_INTERVAL} 个epoch保存一次")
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
    if LOSS_TYPE in ('diffusion_perceptual_plus', 'diffusion_msi_recon_plus'):
        if DISABLE_PERCEPTUAL_LOSS:
            print(f"  └─ 已禁用感知损失 (速度优化)")
        elif USE_LIGHTWEIGHT_PERCEPTUAL:
            print(f"  └─ 使用轻量级感知损失 (速度优化)")
    if USE_AUTO_MIXED_PRECISION:
        print(f"已启用自动混合精度训练 (速度优化)")
    print(f"结果保存文件夹: {RESULTS_FOLDER}")
    print("=====================\n")

def update_stage_config(stage, downsample_method=None):
    global CURRENT_STAGE, DOWNSAMPLE_FACTOR, PATCH_SIZE_HR, STEP_HR, LR_SUFFIX, RESULTS_FOLDER
    global PATCH_SIZE_LR, STEP_LR
    if stage not in [2, 4, 8]:
        raise ValueError("训练阶段必须是 2, 4 或 8")
    global DOWNSAMPLE_METHOD
    if downsample_method is not None:
        if downsample_method not in ['average', 'skip']:
            raise ValueError("下采样方法必须是 'average' 或 'skip'")
        DOWNSAMPLE_METHOD = downsample_method
    CURRENT_STAGE = stage
    DOWNSAMPLE_FACTOR = stage
    PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
    STEP_LR = int(PATCH_SIZE_LR * STEP_FACTOR)
    STEP_HR = int(PATCH_SIZE_HR * STEP_FACTOR)
    LR_SUFFIX = get_current_lr_suffix()
    RESULTS_FOLDER = os.path.join(BASE_FOLDER, f"results_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}")
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    print(f"配置已更新到 {CURRENT_STAGE}倍训练阶段，下采样方法: {DOWNSAMPLE_METHOD}")
    print(f"Patch尺寸: LR={PATCH_SIZE_LR}, HR={PATCH_SIZE_HR}，步长: LR={STEP_LR}, HR={STEP_HR}")
    print(f"LR文件后缀设置为: {LR_SUFFIX}")

def update_patch_filter_config(
    hr_min_nonzero_ratio=None, hr_min_intensity_threshold=None, hr_max_intensity_threshold=None,
    lr_min_nonzero_ratio=None, lr_min_intensity_threshold=None, lr_max_intensity_threshold=None,
    min_connected_component_size=None, min_max_component_ratio=None
):
    global PATCH_HR_MIN_NONZERO_RATIO, PATCH_HR_MIN_INTENSITY_THRESHOLD, PATCH_HR_MAX_INTENSITY_THRESHOLD
    global PATCH_LR_MIN_NONZERO_RATIO, PATCH_LR_MIN_INTENSITY_THRESHOLD, PATCH_LR_MAX_INTENSITY_THRESHOLD
    global PATCH_MIN_CONNECTED_COMPONENT_SIZE, PATCH_MIN_MAX_COMPONENT_RATIO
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
    if min_connected_component_size is not None:
        PATCH_MIN_CONNECTED_COMPONENT_SIZE = min_connected_component_size
    if min_max_component_ratio is not None:
        PATCH_MIN_MAX_COMPONENT_RATIO = min_max_component_ratio
    
    print(f"当前筛选模式: {PATCH_FILTER_MODE}")
    print(f"已更新HR patch筛选阈值: min_nonzero_ratio={PATCH_HR_MIN_NONZERO_RATIO}, min_intensity_threshold={PATCH_HR_MIN_INTENSITY_THRESHOLD}, max_intensity_threshold={PATCH_HR_MAX_INTENSITY_THRESHOLD}")
    print(f"已更新LR patch筛选阈值: min_nonzero_ratio={PATCH_LR_MIN_NONZERO_RATIO}, min_intensity_threshold={PATCH_LR_MIN_INTENSITY_THRESHOLD}, max_intensity_threshold={PATCH_LR_MAX_INTENSITY_THRESHOLD}")
    print(f"连通性阈值: min_connected_component_size={PATCH_MIN_CONNECTED_COMPONENT_SIZE}, min_max_component_ratio={PATCH_MIN_MAX_COMPONENT_RATIO}")