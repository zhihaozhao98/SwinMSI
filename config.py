import os
import torch

# ===== 路径相关 (已修正为 mouse_data) =====
# 必须与 read_imzml_and_downsampling-PSF.py 中的 OUTPUT_DIR 对应
# 注意：下采样脚本将结果存在了 .../processed_results/data/downsampled-4-psf
# 而 config 需要指向包含这些数据的文件夹
IMZML_FOLDER = r"D:\metaspace data\mouse_data\processed_results\data" 
BASE_FOLDER = r"D:\metaspace data\mouse_data"

# 使用下采样脚本自动生成的统一参考M/Z文件
REF_MZ_FILE = r"D:\metaspace data\mouse_data\processed_results\data\downsampled-4-psf-bicubic\cmz.npy"

# 映射字典需要更新以匹配下采样脚本的输出结构
# 脚本输出在: OUTPUT_DIR (downsampled-4-psf)
# 【修改】根据您的反馈，R模式下的下采样脚本多生成了一层 /processed_results/data
# 因此这里直接指向最终存放 .npy 的目录
DOWNSAMPLED_FOLDERS = {
    2: {'psf': os.path.join(IMZML_FOLDER, "downsampled-2-psf-bicubic", "processed_results", "data")},
    4: {'psf': os.path.join(IMZML_FOLDER, "downsampled-4-psf-bicubic", "processed_results", "data")},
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
# 【回归模式】2026-04 切换：BBDM/扩散路线确认走不通 (Top50 PSNR 17-22 < bicubic 25.49)
# 架构回归到纯监督式 UNet (base_bilinear + learned_residual)，从头训练
PROGRESSIVE_TRAINING = False
CURRENT_STAGE = 4
# 【关键】扩散 checkpoint 与 UNet 结构不兼容，从头训练
# PRETRAINED_MODEL_PATH = r"D:/metaspace data/all/1-peak picking/SwinIR-Lightweight/psf+64LRpatch+1.0char+0.3ssim+0.1grad+0.05down+channel_sqrt+Classical+残差/2倍/unet_best_model-44.pth"
PRETRAINED_MODEL_PATH = None
DOWNSAMPLE_FACTOR = CURRENT_STAGE
DOWNSAMPLE_METHOD = 'psf'
USE_PROGRESSIVE_MODEL = False
# ===== Backbone 选择 =====
# 'SwinIR' / 'SwinIR_Lightweight' (~12M params, 推荐起点, 为 SR 任务设计)
# 'SwinIR_Classical' (~28M params, 更强但训练更慢, 需要更多数据)
# 'UNet' (legacy, 已证明在 MSI SR 上收敛到 bicubic 以下, 不推荐)
# 'UNet_4x_Progressive' (legacy 渐进训练)
MODEL_TYPE = 'SwinIR_Classical'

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

# ===== 数据集划分 =====
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
RANDOM_SEED = 42

# 【修改】增大容差以减少特征数 (0.05 -> 0.1)
MZ_TOLERANCE = 0.1

# ===== Patch筛选相关阈值 =====
PATCH_FILTER_MODE = 'relative_image'
PATCH_HR_MIN_NONZERO_RATIO = 0.01
PATCH_HR_MIN_INTENSITY_THRESHOLD = 0.01
PATCH_HR_MAX_INTENSITY_THRESHOLD = 0
PATCH_LR_MIN_NONZERO_RATIO = 0.01
PATCH_LR_MIN_INTENSITY_THRESHOLD = 0.01
PATCH_LR_MAX_INTENSITY_THRESHOLD = 0
PATCH_MIN_CONNECTED_COMPONENT_SIZE = 50
PATCH_MIN_MAX_COMPONENT_RATIO = 0.2
PATCH_MAX_MEAN_DIFF_RATIO = 0.1

# ===== 归一化与掩码相关 =====
MSI_ZERO_MASK_THRESHOLD = 1e-6
NORM_STRATEGY = 'channel_sqrt'
GLOBAL_SCALE_FACTOR = 1
NORM_HEADROOM_SCALE = 0.9
CHANNEL_SQRT_HIGH_CLIP = 99.9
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
BATCH_SIZE = 16        # SwinIR_Classical x2 在 4090 24GB 上, batch=32 OOM, 16 才稳
LEARNING_RATE = 1e-4   # [路线 B 2026-04-19] E1-E20 发现 5e-5 对新 2 项损失(Char+0.3·SSIM)过低,Char 下降速率从 E5 后断崖 → 回升至 1e-4 匹配 SwinIR 原版配方 + 补偿梯度总量下降。
NUM_EPOCHS = 300       # [Ablation 2026-05-15] USE_PIXEL_RESIDUAL=False 消融实验 Phase1: 300ep@1e-4, 后续 Phase2: 100ep@1e-5 fine-tune
PATIENCE = 30

# ===== 每 epoch batch 数上限 (限制 epoch 长度) =====
# 2026-04-26: x2 数据集 612k 样本, SwinIR_Classical 单 epoch 跑全部需要 2.7h, 不可承受。
# 设上限后每 epoch 只随机跑 N batch, 然后做验证 + checkpoint, 然后下一轮再随机抽。
# 同样的总训练量, 但 best_model 更新更频繁 + 验证更密集 + 早停更快触发。
# 建议值 (基于 batch=16, 每 batch ~350ms):
#   None  : 跑完整数据集 (默认, 26784 batch × 350ms = 2.7 h/epoch)
#   5000  : 5000 batch × 16 = 80k  样本/epoch (~30 min/epoch on 4090) 推荐
#   3000  : 3000 batch × 16 = 48k  样本/epoch (~18 min/epoch, 更激进)
MAX_BATCHES_PER_EPOCH = 5000

# ===== 验证/测试 batch 数上限 (与训练 limit 配套, 不限制就跑完整 122k+61k 浪费时间) =====
# 1500 batch × 16 = 24k 样本足够给出稳定的验证指标 (epoch-to-epoch 噪声 < 0.001)
# 设 None 跑完整 val/test
MAX_VAL_BATCHES_PER_EPOCH = 1500    # ~6 min/epoch
MAX_TEST_BATCHES_PER_EPOCH = 800     # ~3 min/epoch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOSS_TYPE = 'comprehensive'
LOSS_DEBUG_INTERVAL = 0
# Warm-start ablation: deterministic regression path without dropout.
DROPOUT_RATE = 0.0
CHECKPOINT_INTERVAL = 50
ASSERT_LINEAR_OUTPUT_HEAD = True
SR_HEAD_POST_SHUFFLE_ACTIVATION = False

# ===== 扩散模型相关（已废弃，保留以保持 import 向后兼容）=====
# 诊断结论：BBDM 回退到纯 L1 也只能达到 PSNR 22.07 < bicubic 25.49
# 根本原因：像素空间残差结构 + 扩散采样噪声 不适合 PSNR-dominant MSI 数据
# 因此切换到纯回归 UNet (见 models/unet.py:UNet 类，L707-794)
USE_DIFFUSION = False
USE_BBDM = False
# ===== 潜变量扩散配置（默认关闭，保持与现有像素空间流程兼容） =====
LATENT_ENABLE = False             # 第一次跑：开启潜变量模式
LATENT_CHANNELS = 4             # 潜空间通道数（8→16 更丰富的表征）
LATENT_DOWNSAMPLE_FACTOR = 2     # AE空间压缩倍率
LATENT_BASE_CHANNELS = 64        # AE编码器基础宽度（32→64，AE参数~10.5M，总参数~30.4M）
LATENT_NUM_RES_BLOCKS = 4        # AE残差块深度（2→4）
LATENT_RECON_LOSS_WEIGHT = 0.0  # AE像素重建辅助损失权重（0.1→0.05 避免抢主损失）
LATENT_USE_PURE_MSE = True       # ✅ 修复：扩散模型在潜空间仅计算MSE，避·免FFT/SSIM/Mask等像素约束
# 潜变量训练阶段：'joint' | 'ae_only' | 'diffusion_only'
LATENT_TRAINING_PHASE = 'diffusion_only'
# diffusion_only 阶段是否冻结 AE（推荐 True）
LATENT_FREEZE_AE_IN_DIFFUSION = True
# LR 条件对齐策略：先在像素空间上采样到 HR，再编码到潜空间
LATENT_LR_ALIGN_MODE = 'pixel_upsample_then_encode'
# VAE 开关：启用后 AE 编码器输出 (mu, logvar)，训练时使用重参数采样
LATENT_VAE_ENABLE = True
# AE-only 阶段损失权重：L = l1*w1 + fft*w2 + lpips*w3 + kl*w4LATENT_FREEZE_AE_IN_DIFFUSION
LATENT_AE_L1_WEIGHT = 1.0
LATENT_AE_FFT_WEIGHT = 0.5
LATENT_AE_LPIPS_WEIGHT = 0.0
LATENT_KL_WEIGHT = 1e-4
# 是否在 AE-only 阶段计算 LPIPS（需安装 lpips）
LATENT_AE_USE_LPIPS = False
LATENT_AE_LPIPS_NET = 'vgg'  # 'alex' 更轻量，'vgg' 更重
# 潜变量扩散输出是否采用残差基线：z_pred = z_lr + residual
LATENT_OUTPUT_RESIDUAL = False
# 像素空间全局残差连接：output = bicubic(LR) + UNet(x_t, t, lr_cond)
# 开启后模型只需学习 HR - bicubic(LR) 的高频残差，保底 = bicubic 质量
USE_PIXEL_RESIDUAL = True
# 潜空间尺度校准（建议在重训 diffusion_only 前启用；旧模型推理建议保持 1.0）
# 最近短跑日志: z_hr std≈1.461123，对应推荐值约 0.6844
LATENT_SCALE_FACTOR = 0.62

DIFFUSION_TIMESTEPS = 1000
DIFFUSION_BETA_SCHEDULE = "cosine"
DIFFUSION_SAMPLING_STEPS = 250   # 1000→250：第一次跑加速推理，质量损失有限
DIFFUSION_ETA = 0.0              # 0.8→0.3：潜空间采样噪声更小，结果更稳定
# BBDM 采样：最后 t<=exit_point 步启用 mean sampling（不再注入后验噪声）
MEAN_SAMPLING_EXIT_POINT = 10
# BBDM 桥过程方差缩放，论文公式对应 delta_t = 2*lambda*(1-lambda)
BBDM_BRIDGE_VARIANCE_SCALE = 1.0
DIFFUSION_LOSS_MODE = 'paper_l2'  # 'paper_l2' | 'pure_mse' | 'hybrid'  ← hybrid: L1+SSIM+GRAD 抗模糊
DIFFUSION_CLIP_EACH_STEP = False
DIFFUSION_FINAL_CLIP_RANGE = (-1.0, 1.0)
DIFFUSION_PCC_WEIGHT = 0.0
DIFFUSION_LOSS_EVAL_DETERMINISTIC = True
DIFFUSION_LOSS_EVAL_NOISE_SEED = 1234
DIFFUSION_LOSS_EVAL_FIXED_T = None

# ===== 损失函数相关 =====
LOSS_MASK_LR01_THRESHOLD = 1e-4   # Run 24 设为 0 导致噪声级像素进入前景mask，损失震荡；恢复到与原硬编码等效的值
LOSS_MASK_BLUR_KERNEL_SIZE = 9
LOSS_MASK_BLUR_SIGMA = 2.0     # 从 1.0 增大到 2.0，加宽 mask 过渡带，减弱边缘"线框"伪影

# === 4 项损失 (论文可直接引用) ===
# L = L1_masked + λ_ssim·(1-SSIM)_gated + λ_fft·L_FFT + λ_ds·L_DS
# 设计原则：
#   L1      — 像素级强度保真基线
#   SSIM    — 局部(11×11)结构/纹理恢复 (补充 L1 无法捕捉的对比度与结构)
#   FFT     — 全局频率一致性：(1)保留 SSIM 窗口尺度以下的丝状细结构 (2)抑制采样噪声
#   DS      — 退化物理一致性 SR↓≈LR
# SSIM 与 FFT 互补：SSIM 是局部度量，FFT 是全局度量，缺一不可。
LAMBDA_X0   = 1.0    # [PSNR优先] 像素 L1 主导(~40%)，确保 PSNR ≥ bicubic
LAMBDA_SSIM = 0.3    # [PSNR优先] SSIM 次主导(~20%)，直接优化 SSIM 指标
SSIM_TIME_GATE = 0.5
LAMBDA_FFT  = 0.003  # 频域损失（FFT 量级~13，0.003 对应约 5% 贡献）
LAMBDA_GRAD = 0.2
LAMBDA_DS   = 0.0
LAMBDA_TV   = 0.0
LAMBDA_BG   = 0.0
LAMBDA_NOISE = 0

# === VGG 感知损失（Perceptual Loss）===
LAMBDA_PERCEPTUAL = 0.15 # [PSNR优先] 大幅降权(0.8→0.15)。辅助角色(~10%)，仅提供高频纹理指引，
                         # 不能主导损失,否则 PSNR 必输 bicubic。VGG 梯度修复仍生效。
PERCEPTUAL_TIME_GATE = 0.5
INFERENCE_CHANNEL_SQRT_CLAMP_MULT = 1.0
INFERENCE_CHANNEL_SQRT_CLAMP_ENABLE = False
INFERENCE_CHANNEL_SQRT_CLAMP_BASE_USE_RAW_MAX = False
INFERENCE_LR_INTENSITY_GATE = False
INFERENCE_LR_GATE_POWER = 1.0
GRADIENT_ACCUMULATION_STEPS = 1  # 1→4：等效batch=32，补偿缩小的batch size
USE_LIGHTWEIGHT_PERCEPTUAL = False
DISABLE_PERCEPTUAL_LOSS = False
USE_AUTO_MIXED_PRECISION = True

# ==============================================================================
# ===== GAN 训练配置 (2026-04-17 新增) =====
# ------------------------------------------------------------------------------
# 设计目标: 用对抗损失打破"回归均值-模糊陷阱", 让生成器敢预测高对比度纹理。
# 触发方式: main.py --gan (传入 --gan 标志后自动走 train_gan 路径)
# 强烈建议先用 v4 纯回归 checkpoint (E50+) 做 warm-start, 不要从随机权重起步
#   → 配合 --resume path/to/v4_best.pth
#
# 权重设计(保守版, 2026-04-17):
#   LAMBDA_L1_GAN=3.0 + LAMBDA_VGG_GAN=1.0 + LAMBDA_ADV=0.05
#   相当于 ESRGAN 配方的 3x L1 版, 尽量保 PSNR。
#   如果 10 epoch 后 PSNR 明显跌 (< v4 基线 -1 dB), 把 LAMBDA_ADV 降到 0.02;
#   如果纹理仍不明显, LAMBDA_ADV 升到 0.1 (激进)。
# ==============================================================================
USE_GAN = True                # 默认关闭。main.py --gan 会覆盖为 True
GAN_MODE = 'hinge'             # 'hinge' | 'lsgan' | 'vanilla' (推荐 hinge)
# ================================================================
# 2026-04-18 REV: 针对 0.91M 小 G 的救火配置
# E110-E116 诊断: D(7.47M) 比 G(0.91M) 大 8 倍, 导致 G 在 7 epoch
#   内 MAE 从 0.1183 单调升到 0.1221 (+3.2%), VGG 完全不动 (-0.3%)。
# 对策: 削弱 D、延长 warmup、降 adv 权重、降 G LR。
# ================================================================
# 2026-04-26 REV3: 切到 SwinIR_Classical (11.9M) 后, 原配置 D=1.87M 反过来太弱
# (D/G=0.16:1), D 会瞬间饱和成 0, adv 梯度消失 → 退化成纯回归。
# 重新平衡: D base=48 → D≈4.2M, D/G≈0.35:1。
# 配合 D_UPDATE_EVERY 加快 + LR 拉回, 让 D 真正能监督 G。
GAN_DISCRIMINATOR_BASE_CHANNELS = 48  # ← 32→48, D 参数 1.87M→4.2M, 适配 11.9M G

# --- G/D 学习率 ---
# REV3: D_LR 拉回正常 GAN 取值 (G 的 2 倍), 让 D 能跟上 11.9M G 的容量
G_LEARNING_RATE = 2e-5         # G 冷启保守, 防 warm-start 后回归方向被 GAN 推飞
D_LEARNING_RATE = 1e-4         # ← 2e-5→1e-4, 让 D 真正能学

# --- 对抗配方权重 ---
# REV3: 上次 LAMBDA_ADV=0.01 + 弱 D 导致 adv 信号几乎为 0,
# 退化成 L1+VGG 训练, 等于换皮回归 → 模糊问题没解决。
# 现在 D 加强了, ADV 也回到 0.05 的标准 ESRGAN 量级, 才能真正打破回归均值陷阱。
LAMBDA_L1_GAN   = 5.0          # 保 PSNR 主力
LAMBDA_VGG_GAN  = 2.0          # 感知监督
LAMBDA_ADV      = 0.05         # ← 0.01→0.05, 标准 ESRGAN 量级, 真正生效
LAMBDA_SSIM_GAN = 0.1          # 结构锚定
LAMBDA_DS_GAN   = 0.1          # 物理一致性 (SR↓ == LR)

# --- Adam β (GAN 标配 0.5/0.999) ---
GAN_ADAM_BETA1 = 0.5
GAN_ADAM_BETA2 = 0.999

# --- G/D 更新节奏 ---
# 默认 1: D 每 batch 都更新, 与 G 同步 (1:1 alternating, 最常见)。
# 若设为 N>1: D 每 N 个 batch 才更新一次 → 故意削弱 D(应对 D loss 过快收敛到 0
# 的"判别器过强"情况),G 每 batch 都更新不变。
GAN_D_UPDATE_EVERY = 2    # ← REV3: 5→2, 11.9M G 容量大需要 D 跟上学习

# --- Warmup: 前 N epoch 只用 L1+VGG 训 G, 不启动对抗 ---
# 让 G 先稳定, 避免冷启对抗时生成乱码梯度把 D 教坏。
# warm-start from v4 checkpoint 的情况下可设为 0 或 1。
GAN_WARMUP_EPOCHS = 3     # ← 1→3, 给冷 Adam 和重置的 G optimizer 充分恢复时间

# --- GradScaler 策略 ---
# GAN 在 FP16 下 adversarial loss 偶有梯度溢出, BF16 更稳。
# USE_AUTO_MIXED_PRECISION 统一控制, 这里只额外暴露一个"D 是否也走 AMP"的开关
GAN_USE_AMP_FOR_D = True

# --- EMA (Exponential Moving Average) of Generator ---
# 开启后维护 G 权重的 EMA 副本, 并用 EMA 副本做验证/保存最佳。
# Real-ESRGAN / BSRGAN / HAT 等 2022+ SOTA GAN SR 都用 EMA, 典型收益:
#   PSNR +0.1~0.3 dB, LPIPS -0.005~0.01, 收敛曲线明显更稳。
# 成本: G 权重在 GPU 里多一份副本(≈ 4 MB for SwinIR-Lightweight, 48 MB for SwinIR-Classical)。
# 强烈建议开启。
GAN_USE_EMA = True
GAN_EMA_DECAY = 0.999          # 衰减系数, 0.999 对应 ~1000 步平均 (常用)
GAN_EMA_UPDATE_EVERY = 1       # 每几步更新一次 EMA (默认每步), 训练慢可设 2-4 减开销

# ===== 终端输出 / VSCode 友好设置 =====
# 禁用训练进度条，改用周期性 heartbeat 打印，避免 VSCode 终端 scrollback 慢性累积导致 OOM
TQDM_DISABLE_TRAIN_BAR = False   # 命令行运行时恢复 tqdm 进度条
TQDM_HEARTBEAT_EVERY_N = 500

# 将训练阶段 stdout/stderr 重定向到日志文件
# 仅在 VSCode 内运行时需要开启（VSCode Electron V8 堆限制 ~2-4GB）
# 命令行运行无此问题，设为 False 以直接看到输出
REDIRECT_STDOUT_TO_FILE = False

# ===== 非交互模式（VSCode "Run Python File" 一键训练）=====
# 开启后 main.py 会跳过所有 input() 提示，使用 NONINTERACTIVE_* 下的默认值
# 适合在 VSCode 里直接右键 Run，无需命令行
NONINTERACTIVE_MODE = True
# 数据源策略：'auto' = 若存在默认 pkl 则加载，否则重新处理
#            'load'  = 强制从 NONINTERACTIVE_DATA_LOAD_PATH 加载
#            'reprocess' = 强制重新处理 imzML
NONINTERACTIVE_DATA_STRATEGY = 'auto'
NONINTERACTIVE_DATA_LOAD_PATH = None      # None = 使用 RESULTS_FOLDER 下默认路径
NONINTERACTIVE_DATA_SAVE_PATH = None      # None = 不保存；否则指定绝对路径
NONINTERACTIVE_MANUAL_FILTER = False      # 非交互模式下不做人工筛选
NONINTERACTIVE_OVERWRITE_LOADED_PKL = False  # 加载的 pkl 训练后是否回写

# ===== 学习率调度器 =====
SCHEDULER_PATIENCE = 15         # 每 15 轮不改善才衰减 LR（原 8 太激进，配合 PATIENCE=50）
SCHEDULER_FACTOR = 0.7          # 每次衰减倍率
SCHEDULER_MIN_LR = 1e-5         # LR 下限（原 1e-7 太小，衰减到后期等于白训）

# ===== DataLoader 性能优化 =====
# 2026-04-26 REV: 整图随机切片模式 (whole-image) 数据量 612k 时 num_workers=2 严重瓶颈
# (实测 2.68 it/s, GPU 利用率 < 50%)。RTX 4090 + 充足 RAM 下提到 6 可显著提速。
# 风险: 每个 worker ≈ 400-500 MB RAM, 6 个 ≈ 3 GB; 关掉 VSCode 内置终端避免 OOM。
DATALOADER_NUM_WORKERS = 6           # 2→6, 数据加载并行度提升 3 倍
DATALOADER_PERSISTENT_WORKERS = True
DATALOADER_PREFETCH_FACTOR = 4       # 2→4, 缓冲队列加深, 减少 GPU 等待
DATALOADER_PIN_MEMORY = True

# ===== 推理/保存 =====
SAVE_RELATIVE_MIN_INTENSITY_RATIO = 0
SAVE_TOP_K_PER_PIXEL = 0
ENABLE_INTENSITY_CALIBRATION = False
INTENSITY_CALIBRATION_MODE = "legacy_factor2"
DS_PSF_KERNEL_SIZE = 9
DS_PSF_SIGMA = 1.0
# 与 read_imzml_and_downsampling-PSF.py 对齐：reflect Gaussian + block_reduce(mean)
DS_DOWNSAMPLE_MODE = "block_mean"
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
# 评估协议: 'legacy_masked' (原有方式) 或 'mosr' (MOSR/BasicSR 口径)
EVAL_PROTOCOL = 'mosr'
# 当 EVAL_PROTOCOL='mosr' 时，使用 GT 的该百分位进行热点移除并映射到 [0,255]
EVAL_MOSR_HOTSPOT_PERCENTILE = 99.0

# ===== 训练期真实评估监控 =====
# 使用与 apply_superres_unet.py 同口径的推理 + MOSR 评估，在固定验证子集上周期性计算。
# 目的：best checkpoint 不再只按 patch loss/MAE 选，而是按更接近最终论文表格的真实指标选。
REAL_VAL_ENABLE = True
REAL_VAL_SPLIT = 'val'              # 'val' | 'test'，建议始终使用 'val'
REAL_VAL_EVERY = 10                 # 每多少个 epoch 跑一次真实评估；start_epoch 和最后一轮也会执行
REAL_VAL_MAX_CHANNELS = 64          # 固定抽取的验证通道数，越大越稳，越小越快
REAL_VAL_MONITOR_METRIC = 'psnr'    # 'psnr' | 'ssim' | 'pcc' | 'mae' | 'mse' | 'lpips' | 'niqe'
REAL_VAL_MONITOR_USE_TOP_K = True   # True=按 Top-K 指标选 best；False=按 All Valid 指标选 best
RESULTS_FOLDER = os.path.join(BASE_FOLDER, f"results_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}_progressive")  # [2026-05-22] x2→x4 渐进训练消融，避免覆盖直接训练的 best_model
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
        diffusion_label = "BBDM" if USE_BBDM else "DDIM"
        print(f"模型类型: {diffusion_label}扩散模型 (Conditional)")
        print(f"  └─ 扩散步数: {DIFFUSION_TIMESTEPS}")
        print(f"  └─ Beta调度: {DIFFUSION_BETA_SCHEDULE}")
        print(f"  └─ 采样步数: {DIFFUSION_SAMPLING_STEPS}")
        print(f"  └─ 采样eta: {DIFFUSION_ETA}")
        print(f"  └─ 采样器: {diffusion_label}")
    else:
        print(f"模型类型: {MODEL_TYPE}")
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

    if USE_DIFFUSION:
        print(f"扩散损失模式: {DIFFUSION_LOSS_MODE}")
    else:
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
