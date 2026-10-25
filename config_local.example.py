# Template for config_local.py (machine-specific settings, not tracked by git).
# Copy this file to config_local.py, edit it, then run train/main.py. Any name defined in
# config_local.py overrides the default of the same name in config.py.

# ---- local data paths ----
IMZML_FOLDER = r"path/to/metaspace_data/processed_results/data"
BASE_FOLDER = r"path/to/metaspace_data"
REF_MZ_FILE = r"path/to/metaspace_data/processed_results/data/downsampled-4-psf-bicubic/cmz.npy"

# ---- experiment ----
MODEL_TYPE = 'SwinIR_Classical'      # SwinMSI; or 'UNet'
UNET_INPUT_RESIDUAL = False          # U-Net only: pixel-space residual (bicubic(LR) + network output)
USE_PIXEL_RESIDUAL = True            # SwinMSI pixel-space residual
LEARNING_RATE = 1e-4                 # phase 1: 300 epochs at 1e-4; phase 2 (fine-tune): 100 epochs at 1e-5
NUM_EPOCHS = 300
EXCLUDE_TRAIN_KEYWORDS = []          # datasets removed from train/val/test (substring of the file name)
RUN_TAG = ""                         # extra suffix for the results folder

# ---- data source without prompts ----
NONINTERACTIVE_MODE = True
NONINTERACTIVE_DATA_STRATEGY = 'auto'   # 'auto' | 'load' | 'reprocess'
NONINTERACTIVE_DATA_LOAD_PATH = None    # a preprocessed .pkl to load when strategy = 'load'
