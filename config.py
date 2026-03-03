import os
import torch

# ===== 路径相关 (已修正为 mouse_data) =====
# 必须与 read_imzml_and_downsampling-PSF.py 中的 OUTPUT_DIR 对应
# 注意：下采样脚本将结果存在了 .../processed_results/data/downsampled-4-psf
# 而 config 需要指向包含这些数据的文件夹
IMZML_FOLDER = r"D:\metaspace data\mouse_data\processed_results\data" 
BASE_FOLDER = r"D:\metaspace data\mouse_data"

# 使用下采样脚本自动生成的统一参考M/Z文件
REF_MZ_FILE = r"D:\metaspace data\mouse_data\processed_results\data\downsampled-4-psf\cmz.npy"

# 映射字典需要更新以匹配下采样脚本的输出结构
# 脚本输出在: OUTPUT_DIR (downsampled-4-psf)
# 【修改】根据您的反馈，R模式下的下采样脚本多生成了一层 /processed_results/data
# 因此这里直接指向最终存放 .npy 的目录
DOWNSAMPLED_FOLDERS = {
    2: {'psf': os.path.join(IMZML_FOLDER, "downsampled-2-psf", "processed_results", "data")},
    4: {'psf': os.path.join(IMZML_FOLDER, "downsampled-4-psf", "processed_results", "data")}, # 关键路径
    8: {'psf': os.path.join(IMZML_FOLDER, "downsampled-8-psf", "processed_results", "data")}
}
# LR_SUFFIX_TEMPLATE = "_downsampled_{factor}_{method}.imzML" # dataset.py 依赖此后缀寻找配对

# ===== 数据加载高级配置 =====
USE_R_PROCESSED_DATA = True 

# 【新增】根据模式动态调整后缀模板
if USE_R_PROCESSED_DATA:
    # R模式下，文件名例如: 2018_.._downsampled_4_psf_matrix.npy
    LR_SUFFIX_TEMPLATE = "_downsampled_{factor}_{method}_matrix.npy"
else:
    # 原始模式
    LR_SUFFIX_TEMPLATE = "_downsampled_{factor}_{method}.imzML"

# ===== 训练阶段与模型配置 =====
PROGRESSIVE_TRAINING = True
CURRENT_STAGE = 4
PRETRAINED_MODEL_PATH = None
DOWNSAMPLE_FACTOR = CURRENT_STAGE
DOWNSAMPLE_METHOD = 'psf' 
USE_PROGRESSIVE_MODEL = False  
MODEL_TYPE = 'UNet'           

# ===== Patch与数据处理相关 =====
PATCH_SIZE_LR = 64
PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
STEP_FACTOR = 0.25
STEP_LR = int(PATCH_SIZE_LR * STEP_FACTOR)
STEP_HR = int(PATCH_SIZE_HR * STEP_FACTOR)
MAX_PATCHES_PER_FILE = 500000
MZ_CHANNEL_BATCH_SIZE = 10
# 这里的 LR_SUFFIX 会被 dataset.py 里的 R 数据加载逻辑覆盖，但仍需保持格式正确
LR_SUFFIX = LR_SUFFIX_TEMPLATE.format(factor=DOWNSAMPLE_FACTOR, method=DOWNSAMPLE_METHOD)

USE_WHOLE_IMAGE_MODE = False
LR_PAD_MULTIPLE = 16
HR_PAD_MULTIPLE = LR_PAD_MULTIPLE * CURRENT_STAGE
USE_BBDM = True

# ===== 数据集划分 =====
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
RANDOM_SEED = 42

# 【修改】增大容差以减少特征数 (0.05 -> 0.1)
MZ_TOLERANCE = 0.1

# ===== Patch筛选相关阈值 =====
PATCH_FILTER_MODE = 'relative_image'
PATCH_HR_MIN_NONZERO_RATIO = 0.001
PATCH_HR_MIN_INTENSITY_THRESHOLD = 0.0
PATCH_HR_MAX_INTENSITY_THRESHOLD = 0
PATCH_LR_MIN_NONZERO_RATIO = 0.001
PATCH_LR_MIN_INTENSITY_THRESHOLD = 0
PATCH_LR_MAX_INTENSITY_THRESHOLD = 0
PATCH_MIN_CONNECTED_COMPONENT_SIZE = 50
PATCH_MIN_MAX_COMPONENT_RATIO = 0.2
PATCH_MAX_MEAN_DIFF_RATIO = 0.1

# ===== 归一化与掩码相关 =====
MSI_ZERO_MASK_THRESHOLD = 1e-6
NORM_STRATEGY = 'channel_sqrt'
GLOBAL_SCALE_FACTOR = 1
NORM_HEADROOM_SCALE = 0.9
CHANNEL_SQRT_HIGH_CLIP = 100
ALLOW_LOG_EXPAND = False
ENABLE_FILEWISE_GLOBAL_SCALE = True 
FILEWISE_GLOBAL_SCALE_HIGH_CLIP = 99.9
FILEWISE_GLOBAL_SCALE_MIN = 1.0  
FILEWISE_GLOBAL_SCALE_USE_SHARED_LR_HR = True
ENABLE_AUTO_INTENSITY_ALIGNMENT = False
AUTO_INTENSITY_ALIGN_THRESHOLD = 100.0
AUTO_INTENSITY_ALIGN_FACTOR = 1000000.0
AUTO_INTENSITY_ALIGN_RESTORE_ON_SAVE = True
DATASET_NOISE_FLOOR = 1e-6
USE_DYNAMIC_MASK = False
DYNAMIC_MASK_PERCENTILE = 5
LOG_EXPAND_RATIO = 0.0
LOG_HIGH_CLIP = 99.9
DESPIKE_MEDIAN_K = 3
GLOBAL_LINEAR_HIGH_CLIP = 100.0

# ===== 数据增强 =====
ENABLE_AUGMENTATION = True
AUGMENTATION_PROB = 0.5
AUGMENTATION_ROTATION = True
AUGMENTATION_FLIP = True
AUGMENTATION_INTENSITY = False

# ===== 推理相关 =====
INFERENCE_EMPTY_CHANNEL_MIN_ACTIVE_RATIO = 0.0
INFERENCE_LR_INTENSITY_GATE = False
INFERENCE_LR_GATE_POWER = 0.6
SAVE_MIN_INTENSITY = 0
INFERENCE_CHANNEL_BATCH_SIZE = 8
INFERENCE_MEMORY_CLEANUP_INTERVAL = 10
AUTO_CROP_TO_REF = True
INFERENCE_ENABLE_SKIP_REINJECT = False
INFERENCE_SKIP_REINJECT_ALPHA = 0.0

# ===== 模型结构与训练参数 =====
CONV_BIAS_WITH_NORM = False
CONV_BIAS_NO_NORM = False
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 300
PATIENCE = 30
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOSS_TYPE = 'comprehensive'
LOSS_DEBUG_INTERVAL = 0
DROPOUT_RATE = 0.1
CHECKPOINT_INTERVAL = 50
ASSERT_LINEAR_OUTPUT_HEAD = True
SR_HEAD_POST_SHUFFLE_ACTIVATION = False

# ===== 扩散模型相关 =====
USE_DIFFUSION = True
DIFFUSION_TIMESTEPS = 1000
DIFFUSION_BETA_SCHEDULE = "cosine"
DIFFUSION_SAMPLING_STEPS = 250
DIFFUSION_ETA = 0.5
DIFFUSION_LOSS_MODE = 'hybrid'  # 'hybrid' | 'pure_mse'（Run16稳态默认）
DIFFUSION_CLIP_EACH_STEP = False
DIFFUSION_FINAL_CLIP_RANGE = (-1.2, 1.2)
DIFFUSION_PCC_WEIGHT = 0.0
DIFFUSION_LOSS_EVAL_DETERMINISTIC = True
DIFFUSION_LOSS_EVAL_NOISE_SEED = 1234
DIFFUSION_LOSS_EVAL_FIXED_T = None

# ===== 损失函数相关 =====
LOSS_MASK_LR01_THRESHOLD = 1e-4   # Run 24 设为 0 导致噪声级像素进入前景mask，损失震荡；恢复到与原硬编码等效的值
LOSS_MASK_BLUR_KERNEL_SIZE = 9
LOSS_MASK_BLUR_SIGMA = 2.0     # 从 1.0 增大到 2.0，加宽 mask 过渡带，减弱边缘"线框"伪影
LAMBDA_GRAD   = 0.3       # Run 21 的 0.2 太弱 (细节不足)，Run 22 的 0.5 偏高
LAMBDA_FFT    = 0.5       # Run 21 的 0.8 导致裂纹，Run 22 的 0.1 太弱，折中
LAMBDA_TV     = 0.0       # TV loss 本质是平滑正则化，是模糊的直接来源；去掉以优先恢复细纹
LAMBDA_X0     = 1.0       # 不动
LAMBDA_DS     = 0.0       # 暂不动；下一步可尝试 0.01~0.02
LAMBDA_BG     = 0.02      # Run 23硬编码0.01→线框；Run 26用0.05→888亮线；折中0.02
LAMBDA_NOISE = 0
INFERENCE_CHANNEL_SQRT_CLAMP_MULT = 2.0
INFERENCE_CHANNEL_SQRT_CLAMP_ENABLE = True
INFERENCE_CHANNEL_SQRT_CLAMP_BASE_USE_RAW_MAX = True
INFERENCE_LR_INTENSITY_GATE = True
INFERENCE_LR_GATE_POWER = 1.0
GRADIENT_ACCUMULATION_STEPS = 1
USE_LIGHTWEIGHT_PERCEPTUAL = False
DISABLE_PERCEPTUAL_LOSS = False
USE_AUTO_MIXED_PRECISION = False

# ===== DataLoader 性能优化 =====
DATALOADER_NUM_WORKERS = 4
DATALOADER_PERSISTENT_WORKERS = True
DATALOADER_PREFETCH_FACTOR = 2
DATALOADER_PIN_MEMORY = True

# ===== 推理/保存 =====
SAVE_RELATIVE_MIN_INTENSITY_RATIO = 0
SAVE_TOP_K_PER_PIXEL = 0
ENABLE_INTENSITY_CALIBRATION = False
INTENSITY_CALIBRATION_MODE = "legacy_factor2"
DS_PSF_KERNEL_SIZE = 9
DS_PSF_SIGMA = 1.0
DS_DOWNSAMPLE_MODE = "bicubic"
DS_DOWNSAMPLE_ALIGN_CORNERS = False
INFERENCE_USE_SOFT_MASK_IN_INTENSITY = False
INFERENCE_SOFT_MASK_POWER = 0.5
INFERENCE_USE_HARD_MASK_IN_NORM = False
INFERENCE_HARD_MASK_THRESHOLD = 0.5
INFERENCE_NOISE_NORM_THRESHOLD = None
ENABLE_POST_INTENSITY_RESCALE = False
POST_INTENSITY_RESCALE_ALPHA = 1.3
APPLY_GLOBAL_MEAN_INTENSITY_RESCALE = False
SANITIZE_NONFINITE_IN_DATASET = True
MAX_CONSECUTIVE_NAN_BATCHES = 10
FORCE_FLOAT32_IN_LIGHT_COMPREHENSIVE = True
EVAL_USE_TOP_K = True
EVAL_TOP_K_NUM = 50
EVAL_SORT_METRIC = 'structure'
RESULTS_FOLDER = os.path.join(BASE_FOLDER, f"results_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}")
os.makedirs(RESULTS_FOLDER, exist_ok=True)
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
        print(f"  └─ 扩散步数: {DIFFUSION_TIMESTEPS}")
        print(f"  └─ Beta调度: {DIFFUSION_BETA_SCHEDULE}")
        print(f"  └─ 采样步数: {DIFFUSION_SAMPLING_STEPS}")
        print(f"  └─ 采样eta: {DIFFUSION_ETA}")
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
            print(f"  └─ 已禁用感知损失")
        elif USE_LIGHTWEIGHT_PERCEPTUAL:
            print(f"  └─ 使用轻量级感知损失")

    if USE_AUTO_MIXED_PRECISION:
        print(f"已启用自动混合精度训练 (AMP)")

    print(f"结果保存文件夹: {RESULTS_FOLDER}")
    print("=====================\n")

def update_stage_config(stage, downsample_method=None):
    global CURRENT_STAGE, DOWNSAMPLE_FACTOR, PATCH_SIZE_HR, STEP_HR, LR_SUFFIX, RESULTS_FOLDER
    global PATCH_SIZE_LR, STEP_LR, DOWNSAMPLE_METHOD

    if stage not in [2, 4, 8]:
        raise ValueError("训练阶段必须是 2, 4 或 8")

    if downsample_method is not None:
        if downsample_method not in ['average', 'skip', 'psf']:
            raise ValueError("下采样方法必须是 'average'、'skip' 或 'psf'")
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
    min_connected_component_size=None, min_max_component_ratio=None,
    # [新增]
    max_mean_diff_ratio=None 
):
    global PATCH_HR_MIN_NONZERO_RATIO, PATCH_HR_MIN_INTENSITY_THRESHOLD, PATCH_HR_MAX_INTENSITY_THRESHOLD
    global PATCH_LR_MIN_NONZERO_RATIO, PATCH_LR_MIN_INTENSITY_THRESHOLD, PATCH_LR_MAX_INTENSITY_THRESHOLD
    global PATCH_MIN_CONNECTED_COMPONENT_SIZE, PATCH_MIN_MAX_COMPONENT_RATIO
    global PATCH_MAX_MEAN_DIFF_RATIO # [新增]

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

    if max_mean_diff_ratio is not None: # [新增]
        PATCH_MAX_MEAN_DIFF_RATIO = max_mean_diff_ratio

    print(f"当前筛选模式: {PATCH_FILTER_MODE}")
    print(f"已更新HR patch筛选阈值: min_nonzero_ratio={PATCH_HR_MIN_NONZERO_RATIO}, "
          f"min_intensity_threshold={PATCH_HR_MIN_INTENSITY_THRESHOLD}, max_intensity_threshold={PATCH_HR_MAX_INTENSITY_THRESHOLD}")
    print(f"已更新LR patch筛选阈值: min_nonzero_ratio={PATCH_LR_MIN_NONZERO_RATIO}, "
          f"min_intensity_threshold={PATCH_LR_MIN_INTENSITY_THRESHOLD}, max_intensity_threshold={PATCH_LR_MAX_INTENSITY_THRESHOLD}")
    print(f"连通性阈值: min_connected_component_size={PATCH_MIN_CONNECTED_COMPONENT_SIZE}, "
          f"min_max_component_ratio={PATCH_MIN_MAX_COMPONENT_RATIO}")
    print(f"一致性阈值: PATCH_MAX_MEAN_DIFF_RATIO={PATCH_MAX_MEAN_DIFF_RATIO}")