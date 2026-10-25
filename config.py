import os
import torch

# Machine-specific settings (local data paths, the experiment to run) can be kept in an
# untracked config_local.py next to this file: any name defined there overrides the default
# below. See config_local.example.py. config_local.py is listed in .gitignore.
try:
    import config_local as _local_cfg
except ImportError:
    _local_cfg = None


def _local(name, default):
    return getattr(_local_cfg, name, default)


# ===== Paths — EDIT THESE (or set them in config_local.py) to point to your local data =====
# Each path can also be overridden without editing this file by setting the
# corresponding environment variable (MSI_IMZML_FOLDER / MSI_BASE_FOLDER / MSI_REF_MZ_FILE).
# Must match OUTPUT_DIR in the downsampling script. The R/PSF downsampling pipeline
# stores results under .../processed_results/data/downsampled-4-psf, so point this
# at the folder that actually contains those .npy files.
IMZML_FOLDER = os.environ.get("MSI_IMZML_FOLDER", _local("IMZML_FOLDER", "path/to/metaspace_data/processed_results/data"))
BASE_FOLDER = os.environ.get("MSI_BASE_FOLDER", _local("BASE_FOLDER", "path/to/metaspace_data"))

# unified reference m/z file produced by the downsampling script
REF_MZ_FILE = os.environ.get("MSI_REF_MZ_FILE", _local("REF_MZ_FILE", "path/to/metaspace_data/processed_results/data/downsampled-4-psf-bicubic/cmz.npy"))

# folders of the downsampled data, keyed by factor and method
DOWNSAMPLED_FOLDERS = {
    2: {'psf': os.path.join(IMZML_FOLDER, "downsampled-2-psf-bicubic", "processed_results", "data")},
    4: {'psf': os.path.join(IMZML_FOLDER, "downsampled-4-psf-bicubic", "processed_results", "data"),
        # coarse-raster operators of preprocess/make_lr_pairs.py (R2.3 / R3.3): keep every 4th pixel
        # (same spray spot, larger step) or average each 4x4 block (spray spot as large as the coarse pixel)
        'decimate': os.path.join(IMZML_FOLDER, "downsampled-4-decimate", "processed_results", "data"),
        'area': os.path.join(IMZML_FOLDER, "downsampled-4-area", "processed_results", "data")},
    8: {'psf': os.path.join(IMZML_FOLDER, "downsampled-8-psf", "processed_results", "data")}
}

# ===== Data-loading mode =====
USE_R_PROCESSED_DATA = True

# pick the LR suffix template depending on the mode (dataset.py uses it to find pairs)
if USE_R_PROCESSED_DATA:
    # R mode filenames look like: 2018_.._downsampled_4_psf_matrix.npy
    LR_SUFFIX_TEMPLATE = "_downsampled_{factor}_{method}_matrix.npy"
else:
    LR_SUFFIX_TEMPLATE = "_downsampled_{factor}_{method}.imzML"

# ===== Training stage and model =====
PROGRESSIVE_TRAINING = False
CURRENT_STAGE = _local("CURRENT_STAGE", 4)
PRETRAINED_MODEL_PATH = None
DOWNSAMPLE_FACTOR = CURRENT_STAGE
DOWNSAMPLE_METHOD = _local("DOWNSAMPLE_METHOD", 'psf')   # 'psf' = manuscript pairs; 'decimate' / 'area' = coarse-raster operators
USE_PROGRESSIVE_MODEL = False
# ===== Backbone =====
# 'SwinIR_Classical'   (11.9 M params: embed dim 180, six RSTB x six Swin layers) = SwinMSI in the paper
# 'SwinIR_Lightweight' (0.9 M params: embed dim 60, four RSTB) smaller variant, not used in the paper
#                      ('SwinIR' is an alias of the lightweight variant)
# 'UNet'               convolutional U-Net baseline; UNET_INPUT_RESIDUAL adds the pixel residual
# 'UNet_4x_Progressive' (legacy progressive training)
# 'MOSR'               RRDBNet backbone of MOSR (fairness fine-tuning run)
MODEL_TYPE = _local("MODEL_TYPE", 'SwinIR_Classical')
# U-Net only: add the same pixel-space residual as SwinMSI (output = bicubic(LR) + network output).
# The U-Net baseline of the original submission was trained WITHOUT it (the flag did not exist then).
UNET_INPUT_RESIDUAL = _local("UNET_INPUT_RESIDUAL", False)
# Warm-start path for MODEL_TYPE = 'MOSR' (the released ESRGAN/RRDBNet checkpoint).
# Only used when MODEL_TYPE == 'MOSR'; also set USE_PIXEL_RESIDUAL = False for it.
MOSR_PRETRAINED = os.environ.get("MOSR_PRETRAINED", "path/to/MOSR/pretrained_models/MOSR.2.0.pth")  # the released ESRGAN/RRDBNet MOSR checkpoint

# ===== Patches and data processing =====
PATCH_SIZE_LR = _local("PATCH_SIZE_LR", 64)
PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
STEP_FACTOR = _local("STEP_FACTOR", 0.25)
STEP_LR = int(PATCH_SIZE_LR * STEP_FACTOR)
STEP_HR = int(PATCH_SIZE_HR * STEP_FACTOR)
MAX_PATCHES_PER_FILE = 500000
MZ_CHANNEL_BATCH_SIZE = 10
# dataset.py's R-mode loader overrides LR_SUFFIX, but it must still be well-formed here
LR_SUFFIX = LR_SUFFIX_TEMPLATE.format(factor=DOWNSAMPLE_FACTOR, method=DOWNSAMPLE_METHOD)

USE_WHOLE_IMAGE_MODE = False
LR_PAD_MULTIPLE = 16
HR_PAD_MULTIPLE = LR_PAD_MULTIPLE * CURRENT_STAGE

# ===== Dataset split =====
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
RANDOM_SEED = 42
# Split granularity:
#   'dataset' = whole datasets are assigned to train/val/test (no patch from one dataset
#               ever appears in two splits). This matches the manuscript's "dataset-level"
#               split and prevents train/test leakage. RECOMMENDED.
#   'patch'   = legacy behavior: pool all patches and shuffle globally (fast, but patches
#               from the same image can land in both train and test -> leakage).
#   'patch_heldout' = HELD_OUT_TEST_FILES and EXCLUDE_TRAIN_KEYWORDS are removed first, then
#               the patches of all remaining datasets are shuffled into train/val. The test
#               data never reach training; validation overlaps training spatially, so use it
#               for monitoring and train for the fixed schedule.
SPLIT_LEVEL = _local("SPLIT_LEVEL", 'dataset')
# Dataset basenames (substring match, no extension) that must be held out as the TEST set
# and are NEVER used for training/validation. Put the reported benchmark image(s) here so
# the evaluation is on genuinely unseen data. Leave empty [] for a random dataset-level split.
HELD_OUT_TEST_FILES = ['2018_01_22_DESIMousebrain_coronal']

# Datasets whose filename contains ANY of these keywords are EXCLUDED from the whole
# pipeline (train/val/test). Used to hold an entire organ out so it stays a genuine,
# unseen cross-organ generalization test.
#   []                      = use every dataset      -> full-dataset MAIN-BENCHMARK model
#   ['kidney', 'kidnezz']   = hold kidney out (60/70) -> BRAIN-ONLY cross-organ model
# NOTE: set this back to [] before training/committing the main-benchmark model.
EXCLUDE_TRAIN_KEYWORDS = _local("EXCLUDE_TRAIN_KEYWORDS", [])

MZ_TOLERANCE = 0.1

# ===== Patch filtering thresholds =====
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

# ===== Normalization and masking =====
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

# ===== Data augmentation =====
ENABLE_AUGMENTATION = True
AUGMENTATION_PROB = 0.5
AUGMENTATION_ROTATION = True
AUGMENTATION_FLIP = True
AUGMENTATION_INTENSITY = False

# ===== Inference =====
INFERENCE_EMPTY_CHANNEL_MIN_ACTIVE_RATIO = 0.0
INFERENCE_LR_INTENSITY_GATE = False
INFERENCE_LR_GATE_POWER = 0.6
SAVE_MIN_INTENSITY = 0
INFERENCE_CHANNEL_BATCH_SIZE = 8
INFERENCE_MEMORY_CLEANUP_INTERVAL = 10
AUTO_CROP_TO_REF = True
INFERENCE_ENABLE_SKIP_REINJECT = False
INFERENCE_SKIP_REINJECT_ALPHA = 0.0

# ===== Model structure and training params =====
CONV_BIAS_WITH_NORM = False
CONV_BIAS_NO_NORM = False
BATCH_SIZE = 16        # SwinIR_Classical x2 OOMs at batch=32 on a 24GB 4090; 16 is stable
LEARNING_RATE = _local("LEARNING_RATE", 1e-4)   # matches the original SwinIR recipe; 5e-5 was too low for the Char+0.3*SSIM loss
NUM_EPOCHS = _local("NUM_EPOCHS", 300)          # phase 1: 300ep@1e-4, then phase 2: 100ep@1e-5 fine-tune
PATIENCE = 30

# ===== Per-epoch batch cap (bounds epoch length) =====
# With a cap, each epoch runs only N random batches, then validates + checkpoints.
# Same total training volume, but best_model updates and validation happen more often.
#   None  : full dataset (default; 26784 batches x 350ms = 2.7 h/epoch)
#   5000  : 5000 batches x 16 = 80k samples/epoch (~30 min/epoch on a 4090) recommended
#   3000  : 3000 batches x 16 = 48k samples/epoch (~18 min/epoch, more aggressive)
MAX_BATCHES_PER_EPOCH = 5000

# ===== Validation/test batch caps (avoid running the full 122k+61k every epoch) =====
# 1500 batches x 16 = 24k samples gives a stable validation metric (epoch-to-epoch noise < 0.001)
MAX_VAL_BATCHES_PER_EPOCH = 1500    # ~6 min/epoch
MAX_TEST_BATCHES_PER_EPOCH = 800     # ~3 min/epoch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOSS_TYPE = 'comprehensive'
LOSS_DEBUG_INTERVAL = 0
# deterministic regression path without dropout
DROPOUT_RATE = 0.0
CHECKPOINT_INTERVAL = _local("CHECKPOINT_INTERVAL", 50)
ASSERT_LINEAR_OUTPUT_HEAD = True
SR_HEAD_POST_SHUFFLE_ACTIVATION = False

# ===== Diffusion (deprecated; kept for import backward compatibility) =====
# Diagnosis: even BBDM reduced to pure L1 only reached PSNR 22.07 < bicubic 25.49.
# Root cause: pixel-space residual + diffusion sampling noise is unsuitable for the
# PSNR-dominant MSI setting, so we switched to a pure regression model.
USE_DIFFUSION = False
USE_BBDM = False
# ===== Latent-diffusion config (off by default; kept compatible with the pixel-space flow) =====
LATENT_ENABLE = False
LATENT_CHANNELS = 4              # latent channels
LATENT_DOWNSAMPLE_FACTOR = 2     # AE spatial compression factor
LATENT_BASE_CHANNELS = 64        # AE encoder base width
LATENT_NUM_RES_BLOCKS = 4        # AE residual-block depth
LATENT_RECON_LOSS_WEIGHT = 0.0   # AE pixel reconstruction auxiliary-loss weight
LATENT_USE_PURE_MSE = True       # diffusion in latent space uses MSE only (no FFT/SSIM/mask)
# latent training phase: 'joint' | 'ae_only' | 'diffusion_only'
LATENT_TRAINING_PHASE = 'diffusion_only'
# freeze the AE during the diffusion_only phase (recommended True)
LATENT_FREEZE_AE_IN_DIFFUSION = True
# LR conditioning: upsample in pixel space to HR, then encode to latent space
LATENT_LR_ALIGN_MODE = 'pixel_upsample_then_encode'
# VAE: when enabled the AE encoder outputs (mu, logvar) and training uses reparameterization
LATENT_VAE_ENABLE = True
# AE-only loss weights: L = l1*w1 + fft*w2 + lpips*w3 + kl*w4
LATENT_AE_L1_WEIGHT = 1.0
LATENT_AE_FFT_WEIGHT = 0.5
LATENT_AE_LPIPS_WEIGHT = 0.0
LATENT_KL_WEIGHT = 1e-4
# whether to compute LPIPS during the AE-only phase (needs lpips)
LATENT_AE_USE_LPIPS = False
LATENT_AE_LPIPS_NET = 'vgg'  # 'alex' is lighter, 'vgg' is heavier
# whether the latent-diffusion output uses a residual baseline: z_pred = z_lr + residual
LATENT_OUTPUT_RESIDUAL = False
# pixel-space global residual: output = bicubic(LR) + UNet(x_t, t, lr_cond); the model
# then only needs to learn the high-frequency residual, with bicubic as a lower bound
USE_PIXEL_RESIDUAL = _local("USE_PIXEL_RESIDUAL", True)
# latent scale calibration (enable before retraining diffusion_only; keep 1.0 for old models)
LATENT_SCALE_FACTOR = 0.62

DIFFUSION_TIMESTEPS = 1000
DIFFUSION_BETA_SCHEDULE = "cosine"
DIFFUSION_SAMPLING_STEPS = 250   # 1000->250 to speed up inference with limited quality loss
DIFFUSION_ETA = 0.0              # smaller latent-space sampling noise -> more stable
# BBDM sampling: enable mean sampling for the last t<=exit_point steps (no posterior noise)
MEAN_SAMPLING_EXIT_POINT = 10
# BBDM bridge variance scaling: delta_t = 2*lambda*(1-lambda)
BBDM_BRIDGE_VARIANCE_SCALE = 1.0
DIFFUSION_LOSS_MODE = 'paper_l2'  # 'paper_l2' | 'pure_mse' | 'hybrid' (hybrid: L1+SSIM+GRAD anti-blur)
DIFFUSION_CLIP_EACH_STEP = False
DIFFUSION_FINAL_CLIP_RANGE = (-1.0, 1.0)
DIFFUSION_PCC_WEIGHT = 0.0
DIFFUSION_LOSS_EVAL_DETERMINISTIC = True
DIFFUSION_LOSS_EVAL_NOISE_SEED = 1234
DIFFUSION_LOSS_EVAL_FIXED_T = None

# ===== Loss-function params =====
LOSS_MASK_LR01_THRESHOLD = 1e-4   # 0 lets noise-level pixels enter the foreground mask; this matches the old hard-coded value
LOSS_MASK_BLUR_KERNEL_SIZE = 9
LOSS_MASK_BLUR_SIGMA = 2.0     # 1.0 -> 2.0 widens the mask transition, reducing edge "wireframe" artifacts

# 4-term composite loss: L = L1_masked + lambda_ssim*(1-SSIM)_gated + lambda_fft*L_FFT + lambda_ds*L_DS
#   L1   - pixel-level intensity fidelity baseline
#   SSIM - local (11x11) structure/texture (captures contrast/structure that L1 misses)
#   FFT  - global frequency consistency (preserves fine filaments below the SSIM window, suppresses sampling noise)
#   DS   - degradation consistency SR-down approx LR
LAMBDA_X0   = 1.0    # pixel L1 dominant (~40%), keeps PSNR >= bicubic
LAMBDA_SSIM = 0.3    # SSIM secondary (~20%)
SSIM_TIME_GATE = 0.5
LAMBDA_FFT  = 0.003  # frequency loss (FFT magnitude ~13, so 0.003 ~ 5% contribution)
LAMBDA_GRAD = 0.2
LAMBDA_DS   = 0.0
LAMBDA_TV   = 0.0
LAMBDA_BG   = 0.0
LAMBDA_NOISE = 0

# VGG perceptual loss
LAMBDA_PERCEPTUAL = 0.15  # auxiliary (~10%): high-frequency texture guidance only; must not dominate or PSNR loses to bicubic
PERCEPTUAL_TIME_GATE = 0.5
INFERENCE_CHANNEL_SQRT_CLAMP_MULT = 1.0
INFERENCE_CHANNEL_SQRT_CLAMP_ENABLE = False
INFERENCE_CHANNEL_SQRT_CLAMP_BASE_USE_RAW_MAX = False
INFERENCE_LR_INTENSITY_GATE = False
INFERENCE_LR_GATE_POWER = 1.0
GRADIENT_ACCUMULATION_STEPS = 1
USE_LIGHTWEIGHT_PERCEPTUAL = False
DISABLE_PERCEPTUAL_LOSS = False
USE_AUTO_MIXED_PRECISION = True

# ===== GAN training (optional --gan mode) =====
# Adversarial loss to break the regression-to-the-mean blur trap and let the generator
# predict high-contrast texture. Triggered by main.py --gan (train_gan path). Strongly
# recommended to warm-start from a regression checkpoint via --resume.
USE_GAN = True                 # default off; main.py --gan overrides to True
GAN_MODE = 'hinge'             # 'hinge' | 'lsgan' | 'vanilla' (hinge recommended)
GAN_DISCRIMINATOR_BASE_CHANNELS = 48  # D ~ 4.2M params, balanced against the ~11.9M generator

# --- G/D learning rates ---
G_LEARNING_RATE = 2e-5         # conservative G start to avoid GAN pushing the warm-started regression off
D_LEARNING_RATE = 1e-4         # D needs to keep up with the larger generator

# --- adversarial recipe weights ---
LAMBDA_L1_GAN   = 5.0          # PSNR anchor
LAMBDA_VGG_GAN  = 2.0          # perceptual guidance
LAMBDA_ADV      = 0.05         # standard ESRGAN scale, breaks the regression-mean trap
LAMBDA_SSIM_GAN = 0.1          # structure anchor
LAMBDA_DS_GAN   = 0.1          # degradation consistency (SR-down == LR)

# --- Adam betas (standard GAN 0.5/0.999) ---
GAN_ADAM_BETA1 = 0.5
GAN_ADAM_BETA2 = 0.999

# --- G/D update cadence ---
# 1: update D every batch (1:1 alternating). N>1 deliberately weakens D (updates it every
# N batches) when D collapses to 0 too quickly; G updates every batch regardless.
GAN_D_UPDATE_EVERY = 2

# --- warmup: train G with L1+VGG only for the first N epochs (no adversarial) ---
# lets G stabilize first; set to 0 or 1 when warm-starting from a checkpoint.
GAN_WARMUP_EPOCHS = 3

# --- GradScaler ---
# adversarial loss occasionally overflows in FP16; BF16 is more stable. AMP is controlled
# globally by USE_AUTO_MIXED_PRECISION; this only toggles AMP for D.
GAN_USE_AMP_FOR_D = True

# --- EMA (exponential moving average) of the generator ---
# Maintain an EMA copy of G and use it for validation/best-model saving. Common in
# Real-ESRGAN/BSRGAN/HAT; typically +0.1~0.3 dB PSNR and steadier convergence.
GAN_USE_EMA = True
GAN_EMA_DECAY = 0.999          # ~1000-step average
GAN_EMA_UPDATE_EVERY = 1       # update EMA every N steps (raise to 2-4 to reduce overhead)

# ===== Terminal output / IDE-friendly settings =====
TQDM_DISABLE_TRAIN_BAR = False   # keep the tqdm progress bar when run from the command line
TQDM_HEARTBEAT_EVERY_N = 500

# redirect training stdout/stderr to a log file (only needed inside VSCode, which has a
# ~2-4GB Electron heap limit); set False on the command line to see output directly
REDIRECT_STDOUT_TO_FILE = False

# ===== Non-interactive mode (one-click "Run Python File") =====
# when on, main.py skips all input() prompts and uses the NONINTERACTIVE_* defaults
NONINTERACTIVE_MODE = _local("NONINTERACTIVE_MODE", True)
# data-source strategy: 'auto' = load the default pkl if present, else reprocess
#            'load'  = force load from NONINTERACTIVE_DATA_LOAD_PATH
#            'reprocess' = force reprocessing of the imzML
NONINTERACTIVE_DATA_STRATEGY = _local("NONINTERACTIVE_DATA_STRATEGY", 'auto')
NONINTERACTIVE_DATA_LOAD_PATH = _local("NONINTERACTIVE_DATA_LOAD_PATH", None)  # None = default path under RESULTS_FOLDER
NONINTERACTIVE_DATA_SAVE_PATH = _local("NONINTERACTIVE_DATA_SAVE_PATH", None)  # None = do not save; otherwise an absolute path
NONINTERACTIVE_MANUAL_FILTER = False      # no manual filtering in non-interactive mode
NONINTERACTIVE_OVERWRITE_LOADED_PKL = False  # whether to write back the loaded pkl after training

# ===== Learning-rate scheduler =====
SCHEDULER_PATIENCE = 100        # hold LR ~1e-4 for the high-LR phase (match paper's 300@1e-4); was 15 (decayed too fast on unrepresentative val loss)
SCHEDULER_FACTOR = 0.7          # decay multiplier
SCHEDULER_MIN_LR = 1e-5         # LR floor

# ===== DataLoader performance =====
# whole-image mode with 612k samples bottlenecks at num_workers=2; 6 is much faster on a
# 4090 with enough RAM. Each worker ~400-500 MB; close the IDE terminal to avoid OOM.
DATALOADER_NUM_WORKERS = 6
DATALOADER_PERSISTENT_WORKERS = True
DATALOADER_PREFETCH_FACTOR = 4
DATALOADER_PIN_MEMORY = True

# ===== Inference / saving =====
SAVE_RELATIVE_MIN_INTENSITY_RATIO = 0
SAVE_TOP_K_PER_PIXEL = 0
ENABLE_INTENSITY_CALIBRATION = False
INTENSITY_CALIBRATION_MODE = "legacy_factor2"
DS_PSF_KERNEL_SIZE = 9
DS_PSF_SIGMA = 1.0
# matches the downsampling script: reflect Gaussian + block_reduce(mean)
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
# evaluation protocol: 'legacy_masked' or 'mosr' (MOSR/BasicSR convention)
EVAL_PROTOCOL = 'mosr'
# when EVAL_PROTOCOL='mosr', remove hotspots at this GT percentile and map to [0,255]
EVAL_MOSR_HOTSPOT_PERCENTILE = 99.0

# ===== Real-evaluation monitoring during training =====
# Periodically run the same inference + MOSR evaluation as apply_superres_unet.py on a
# fixed validation subset, so the best checkpoint is chosen by a metric close to the
# final paper table rather than by patch loss/MAE.
REAL_VAL_ENABLE = True
REAL_VAL_SPLIT = 'val'              # 'val' | 'test' (use 'val')
REAL_VAL_EVERY = 10                 # run real evaluation every N epochs (also at start and end)
REAL_VAL_MAX_CHANNELS = 64          # number of validation channels sampled (legacy mode only)
# >0: take up to this many channels from EVERY validation dataset (those covered by the most
# patches), so checkpoint selection weights all validation datasets equally. 0 = legacy: the
# REAL_VAL_MAX_CHANNELS channels with the most patches overall, which with a dataset-level split
# can all come from one or two large validation images.
REAL_VAL_PER_DATASET_CHANNELS = _local("REAL_VAL_PER_DATASET_CHANNELS", 8)
REAL_VAL_MONITOR_METRIC = 'psnr'    # 'psnr' | 'ssim' | 'pcc' | 'mae' | 'mse' | 'lpips' | 'niqe'
REAL_VAL_MONITOR_USE_TOP_K = True   # True = pick best by Top-K metric; False = by All Valid
# 'dataset_mean' = mean over validation datasets of each dataset's mean metric (needs
# REAL_VAL_PER_DATASET_CHANNELS > 0); 'pooled' = the legacy Top-K / All Valid pooled over channels
REAL_VAL_MONITOR_SCOPE = _local("REAL_VAL_MONITOR_SCOPE", 'dataset_mean')
# Metric protocol used for checkpoint selection only (the reported metrics still follow
# EVAL_PROTOCOL). 'legacy_masked' scores the tissue region (HR > 0.1% of the channel maximum);
# 'mosr' scores the whole image, which in sparse MSI is dominated by empty background and therefore
# favours leaving the bicubic input untouched. 'inherit' = use EVAL_PROTOCOL.
REAL_VAL_PROTOCOL = _local("REAL_VAL_PROTOCOL", 'legacy_masked')
if any('kidn' in str(k).lower() for k in EXCLUDE_TRAIN_KEYWORDS):
    _EXCL_TAG = "_brainonly"
elif EXCLUDE_TRAIN_KEYWORDS:
    _EXCL_TAG = "_excl"
else:
    _EXCL_TAG = ""
# keep non-SwinIR backbones (the MOSR fairness run, the U-Net baselines) in their own folders
# so they never overwrite the main SwinMSI checkpoints
if MODEL_TYPE == 'MOSR':
    _MODEL_TAG = "_mosr_ft"
elif MODEL_TYPE in ('UNet', 'UNet_4x_Progressive'):
    _MODEL_TAG = "_unet_res" if UNET_INPUT_RESIDUAL else "_unet"
else:
    _MODEL_TAG = ""
# optional extra suffix for the results folder (e.g. "_split_dataset"), set in config_local.py
RUN_TAG = os.environ.get("MSI_RUN_TAG", _local("RUN_TAG", ""))
RESULTS_FOLDER = os.path.join(BASE_FOLDER, f"results_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}_progressive{_EXCL_TAG}{_MODEL_TAG}{RUN_TAG}")  # _brainonly keeps the kidney-held-out run separate from the full-70 model
# Only create the results folder once a real data location is configured, so that
# `import config` stays side-effect-free when BASE_FOLDER is still the placeholder path
# (e.g. a reviewer running examples/smoke_test.py before pointing at any data).
if os.path.isdir(BASE_FOLDER):
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
MZ_CLUSTERING_METHOD = 'dbscan'


# ===== Helper functions =====
def get_current_data_folder():
    lr_factor = CURRENT_STAGE
    if lr_factor not in DOWNSAMPLED_FOLDERS:
        raise ValueError(f"no data folder for downsample factor {lr_factor}; check DOWNSAMPLED_FOLDERS.")
    return DOWNSAMPLED_FOLDERS[lr_factor][DOWNSAMPLE_METHOD]


def get_current_lr_suffix():
    lr_factor = CURRENT_STAGE
    return LR_SUFFIX_TEMPLATE.format(factor=lr_factor, method=DOWNSAMPLE_METHOD)


def get_current_stage_suffix():
    return f"_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}"


def print_config():
    print(f"\n===== training config =====")
    print(f"stage: x{CURRENT_STAGE} super-resolution")
    if USE_WHOLE_IMAGE_MODE:
        print(f"input mode: whole image (each m/z channel is one sample)")
        print(f"  └─ LR padded to a multiple of {LR_PAD_MULTIPLE}, HR adjusted automatically")
    else:
        print(f"input mode: sliding-window patches")
        print(f"  └─ PATCH_SIZE_LR={PATCH_SIZE_LR}, PATCH_SIZE_HR={PATCH_SIZE_HR}")
    if USE_DIFFUSION:
        diffusion_label = "BBDM" if USE_BBDM else "DDIM"
        print(f"model: {diffusion_label} diffusion (conditional)")
        print(f"  └─ timesteps: {DIFFUSION_TIMESTEPS}")
        print(f"  └─ beta schedule: {DIFFUSION_BETA_SCHEDULE}")
        print(f"  └─ sampling steps: {DIFFUSION_SAMPLING_STEPS}")
        print(f"  └─ sampling eta: {DIFFUSION_ETA}")
        print(f"  └─ sampler: {diffusion_label}")
    else:
        print(f"model: {MODEL_TYPE}")
    print(f"downsample method: {DOWNSAMPLE_METHOD}")
    print(f"data folder: {get_current_data_folder()}")
    print(f"LR suffix: {LR_SUFFIX}")
    print(f"device: {DEVICE}")
    print(f"config: PATCH_SIZE_LR={PATCH_SIZE_LR}, PATCH_SIZE_HR={PATCH_SIZE_HR}")
    print(f"step: STEP_LR={STEP_LR}, STEP_HR={STEP_HR}")
    print(f"split: train={TRAIN_RATIO*100:.0f}%, val={VAL_RATIO*100:.0f}%, test={(1-TRAIN_RATIO-VAL_RATIO)*100:.0f}%")
    print(f"normalization: {NORM_STRATEGY}" + (f", global scale: {GLOBAL_SCALE_FACTOR}" if GLOBAL_SCALE_FACTOR is not None else ""))
    print(f"batch size: {BATCH_SIZE}, learning rate: {LEARNING_RATE}")
    print(f"checkpoint interval: every {CHECKPOINT_INTERVAL} epochs")
    if USE_PROGRESSIVE_MODEL:
        print(f"progressive 4x model: yes")
        print(f"  └─ architecture: UNet body (1x->2x) + progressive upsampling (2x->4x)")
    elif PROGRESSIVE_TRAINING and PRETRAINED_MODEL_PATH:
        prev_stage = CURRENT_STAGE // 2
        print(f"progressive training: yes")
        print(f"  └─ pretrained model: {PRETRAINED_MODEL_PATH}")
        print(f"  └─ path: x{prev_stage} -> x{CURRENT_STAGE}")
    else:
        print(f"progressive training: no (train from scratch)")

    if USE_DIFFUSION:
        print(f"diffusion loss mode: {DIFFUSION_LOSS_MODE}")
    else:
        print(f"loss: {LOSS_TYPE}")
        if LOSS_TYPE in ('diffusion_perceptual_plus', 'diffusion_msi_recon_plus'):
            if DISABLE_PERCEPTUAL_LOSS:
                print(f"  └─ perceptual loss disabled")
            elif USE_LIGHTWEIGHT_PERCEPTUAL:
                print(f"  └─ using lightweight perceptual loss")

    if USE_AUTO_MIXED_PRECISION:
        print(f"automatic mixed precision (AMP) enabled")

    print(f"results folder: {RESULTS_FOLDER}")
    print("=====================\n")


def update_stage_config(stage, downsample_method=None):
    global CURRENT_STAGE, DOWNSAMPLE_FACTOR, PATCH_SIZE_HR, STEP_HR, LR_SUFFIX, RESULTS_FOLDER
    global PATCH_SIZE_LR, STEP_LR, DOWNSAMPLE_METHOD

    if stage not in [2, 4, 8]:
        raise ValueError("training stage must be 2, 4 or 8")

    if downsample_method is not None:
        if downsample_method not in ['average', 'skip', 'psf', 'decimate', 'area']:
            raise ValueError("downsample method must be 'average', 'skip', 'psf', 'decimate' or 'area'")
        DOWNSAMPLE_METHOD = downsample_method

    CURRENT_STAGE = stage
    DOWNSAMPLE_FACTOR = stage
    PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
    STEP_LR = int(PATCH_SIZE_LR * STEP_FACTOR)
    STEP_HR = int(PATCH_SIZE_HR * STEP_FACTOR)
    LR_SUFFIX = get_current_lr_suffix()
    RESULTS_FOLDER = os.path.join(BASE_FOLDER, f"results_x{CURRENT_STAGE}_{DOWNSAMPLE_METHOD}")
    if os.path.isdir(BASE_FOLDER):
        os.makedirs(RESULTS_FOLDER, exist_ok=True)

    print(f"config updated to x{CURRENT_STAGE} stage, downsample method: {DOWNSAMPLE_METHOD}")
    print(f"patch size: LR={PATCH_SIZE_LR}, HR={PATCH_SIZE_HR}, step: LR={STEP_LR}, HR={STEP_HR}")
    print(f"LR suffix set to: {LR_SUFFIX}")


def update_patch_filter_config(
    hr_min_nonzero_ratio=None, hr_min_intensity_threshold=None, hr_max_intensity_threshold=None,
    lr_min_nonzero_ratio=None, lr_min_intensity_threshold=None, lr_max_intensity_threshold=None,
    min_connected_component_size=None, min_max_component_ratio=None,
    max_mean_diff_ratio=None
):
    global PATCH_HR_MIN_NONZERO_RATIO, PATCH_HR_MIN_INTENSITY_THRESHOLD, PATCH_HR_MAX_INTENSITY_THRESHOLD
    global PATCH_LR_MIN_NONZERO_RATIO, PATCH_LR_MIN_INTENSITY_THRESHOLD, PATCH_LR_MAX_INTENSITY_THRESHOLD
    global PATCH_MIN_CONNECTED_COMPONENT_SIZE, PATCH_MIN_MAX_COMPONENT_RATIO
    global PATCH_MAX_MEAN_DIFF_RATIO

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

    if max_mean_diff_ratio is not None:
        PATCH_MAX_MEAN_DIFF_RATIO = max_mean_diff_ratio

    print(f"filter mode: {PATCH_FILTER_MODE}")
    print(f"updated HR patch thresholds: min_nonzero_ratio={PATCH_HR_MIN_NONZERO_RATIO}, "
          f"min_intensity_threshold={PATCH_HR_MIN_INTENSITY_THRESHOLD}, max_intensity_threshold={PATCH_HR_MAX_INTENSITY_THRESHOLD}")
    print(f"updated LR patch thresholds: min_nonzero_ratio={PATCH_LR_MIN_NONZERO_RATIO}, "
          f"min_intensity_threshold={PATCH_LR_MIN_INTENSITY_THRESHOLD}, max_intensity_threshold={PATCH_LR_MAX_INTENSITY_THRESHOLD}")
    print(f"connectivity thresholds: min_connected_component_size={PATCH_MIN_CONNECTED_COMPONENT_SIZE}, "
          f"min_max_component_ratio={PATCH_MIN_MAX_COMPONENT_RATIO}")
    print(f"consistency threshold: PATCH_MAX_MEAN_DIFF_RATIO={PATCH_MAX_MEAN_DIFF_RATIO}")
