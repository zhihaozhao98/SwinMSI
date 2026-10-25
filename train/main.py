# set environment variables to avoid OpenMP / multiprocessing errors

# --- repo-root path bootstrap (auto-added for the train/evaluation/preprocess layout) ---
import os as _os, sys as _sys
_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
# --- end bootstrap ---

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

# project modules
from config import (
    CURRENT_STAGE,
    DOWNSAMPLE_METHOD,
    DOWNSAMPLE_FACTOR,
    PROGRESSIVE_TRAINING,
    PRETRAINED_MODEL_PATH,
    REF_MZ_FILE,
    IMZML_FOLDER,
    BASE_FOLDER,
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
    USE_PROGRESSIVE_MODEL,
    MODEL_TYPE,
    RESULTS_FOLDER,
    NUM_EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    PATIENCE,
    get_current_data_folder,
    update_stage_config,
    print_config,
    # patch-filter parameters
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
    USE_BBDM,
    USE_R_PROCESSED_DATA,
    LATENT_TRAINING_PHASE,
)

from data_utils.imzml_processing import pair_files
from data_utils.dataset import MSIPatchDatasetOverlapping, batch_norm_collate, log_batch_norm_collate
from training import train_model, train_diffusion_model, plot_loss_curves, train_gan
from models.discriminator import build_discriminator
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torch import nn, optim

# mixed-precision training support
from torch.amp.grad_scaler import GradScaler


import platform
import multiprocessing as mp

# robust local pairing that handles the R-data suffix mismatch
def pair_files_robust(lr_folder, hr_folder, lr_suffix, use_r_data=False):
    """
    Search for LR files and try to match HR files.
    If use_r_data=True, also check HR files with the _matrix.npy suffix.
    """
    pairs = []
    
    if not os.path.exists(lr_folder):
        print(f"LR folder does not exist: {lr_folder}")
        return []
    
    # filter files
    lr_files = sorted([f for f in os.listdir(lr_folder) if f.endswith(lr_suffix)])
    print(f"found {len(lr_files)} LR files in {lr_folder} (suffix: {lr_suffix})")
    
    for lr_file in lr_files:
        # extract the base name
        # must handle the long _matrix.npy suffix
        if lr_file.endswith(lr_suffix):
            base_name = lr_file[:-len(lr_suffix)]
        else:
            continue
            
        lr_path = os.path.join(lr_folder, lr_file)
        hr_path = None
        
        # 1. try the standard .imzML match
        cand_imzml = os.path.join(hr_folder, f"{base_name}.imzML")
        if os.path.exists(cand_imzml):
            hr_path = cand_imzml
        
        # 2. if not found and R-data mode is on, try .npy
        if hr_path is None and use_r_data:
            # HR files are usually "..._matrix.npy"
            cand_npy = os.path.join(hr_folder, f"{base_name}_matrix.npy")
            if os.path.exists(cand_npy):
                hr_path = cand_npy
            else:
                # try the variant without _matrix
                cand_npy_simple = os.path.join(hr_folder, f"{base_name}.npy")
                if os.path.exists(cand_npy_simple):
                    hr_path = cand_npy_simple

        if hr_path:
            pairs.append((hr_path, lr_path))
        else:
            print(f"warning: no HR file in {hr_folder} matching {lr_file} (tried .imzML and _matrix.npy)")
            
    return pairs

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Progressive super-resolution training")
    parser.add_argument('--stage', type=int, choices=[2, 4, 8], default=CURRENT_STAGE,
                        help='training stage (2, 4 or 8)')
    parser.add_argument('--method', type=str, choices=['average', 'skip', 'psf', 'decimate', 'area'],
                        default=DOWNSAMPLE_METHOD,
                        help='downsampling method (average / skip / psf / decimate / area)')
    parser.add_argument('--progressive', action='store_true', 
                        help='enable progressive training (load the previous-stage model)')
    parser.add_argument('--model_path', type=str, default=None,
                        help='pretrained model path (auto-detected if omitted but progressive training is on)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='number of epochs (defaults to the config value if omitted)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='batch size (defaults to the config value if omitted)')
    parser.add_argument('--lr', type=float, default=None,
                        help='learning rate (defaults to the config value if omitted)')
    parser.add_argument('--norm_strategy', type=str, default=None,
                        choices=[
                            'absolute', 'patch', 'image', 'channel', 'joint_scale',
                            'batch', 'mixed', 'log+batch', 'log+absolute',
                            'patch_zscore', 'patch_minmax', 'standardize'
                        ],
                        help='normalization strategy')
    # USE_MASK and MASK_THRESHOLD are not in config.py; set defaults here
    parser.add_argument('--use_mask', action='store_true', default=False,
                        help='whether to mask the loss to signal regions only')
    parser.add_argument('--mask_threshold', type=float, default=0.01,
                        help='intensity threshold for a pixel to count as signal')
    
    # training-speed parameters
    parser.add_argument('--loss_type', type=str, default=None, 
                        choices=['mse', 'mae', 'comprehensive', 'light_comprehensive', 'ssim', 'edge', 'frequency'],
                        help='loss type (light_comprehensive is a lightweight version without the perceptual loss)')
    parser.add_argument('--no_perceptual', action='store_true',
                        help='disable the perceptual loss to speed up training')
    parser.add_argument('--light_perceptual', action='store_true',
                        help='use a lightweight perceptual loss (shallow VGG features only)')
    parser.add_argument('--amp', action='store_true',
                        help='use automatic mixed precision (AMP) for speed')
    
    # debug-mode parameter
    parser.add_argument('--debug', action='store_true',
                        help='enable debug mode (more training output)')
    
    # force data reprocessing
    parser.add_argument('--force_reprocess', action='store_true',
                        help='force data reprocessing, ignore the cache')
    # DataLoader stability parameters
    parser.add_argument('--workers', type=int, default=None,
                        help='number of DataLoader workers (default: Windows=0, else min(4, cpu//2) or config.DATALOADER_NUM_WORKERS)')
    parser.add_argument('--timeout', type=int, default=300,
                        help='DataLoader timeout (seconds) to avoid hanging forever')
    parser.add_argument('--no_pin_memory', action='store_true',
                        help='disable pin_memory')
    parser.add_argument('--memmap_dataset', action='store_true',
                        help='keep the memory-mapped dataset when using workers=0')
    # if not passed, use the config default (not a forced False)
    parser.add_argument('--persistent_workers', action='store_true',
                        help='enable persistent workers (only when workers>0; defaults to config.DATALOADER_PERSISTENT_WORKERS)')
    # resume-training parameters
    parser.add_argument('--resume', type=str, default=None,
                        help='resume training from a checkpoint (e.g. results/diffusion_superres_best_model.pth)')
    parser.add_argument('--load_ae_only', action='store_true',
                        help='load only latent_autoencoder.* weights (for diffusion_only step 2)')
    parser.add_argument('--keep_memmap', action='store_true',
                        help='keep the memmap temp files after training (deleted automatically by default)')
    # GAN training
    parser.add_argument('--gan', action='store_true',
                        help='enable GAN adversarial training (U-Net PatchGAN + hinge), replacing standard train_model. '
                             'strongly recommended together with --resume <v4_best_model.pth> for warm-start.')
    parser.add_argument('--gan_resume_d', type=str, default=None,
                        help='checkpoint path to resume the discriminator (optional, only with --gan). '
                             'if omitted, D starts from random init.')
    return parser.parse_args()

def save_training_parameters(save_path=None, full_dataset=None, model=None, 
                            train_losses=None, val_losses=None, test_losses=None,
                            loss_type=None, use_mask=None, mask_threshold=None,
                            no_perceptual=None, light_perceptual=None, use_amp=None,
                            lambda_grad=None, lambda_fft=None, lambda_tv=None):
    """Collect and save all training hyperparameters (including loss params) to a CSV file."""
    if save_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(RESULTS_FOLDER, f"training_parameters_{timestamp}.csv")
    
    # import the config module to read all parameters
    import config as cfg_module

    # collect all configurable parameters
    parameters = {
        # base paths
        "IMZML_FOLDER": get_current_data_folder(),
        "REF_MZ_FILE": REF_MZ_FILE,
        "LR_SUFFIX": LR_SUFFIX,
        "USE_R_PROCESSED_DATA": USE_R_PROCESSED_DATA,
        
        # progressive-training config
        "PROGRESSIVE_TRAINING": PROGRESSIVE_TRAINING,
        "CURRENT_STAGE": CURRENT_STAGE,
        "PRETRAINED_MODEL_PATH": PRETRAINED_MODEL_PATH,
        "USE_PROGRESSIVE_MODEL": getattr(cfg_module, 'USE_PROGRESSIVE_MODEL', None),
        "MODEL_TYPE_CONFIG": getattr(cfg_module, 'MODEL_TYPE', None),
        
        # data-processing config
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
        
        # dataset-split config
        "TRAIN_RATIO": TRAIN_RATIO,
        "VAL_RATIO": VAL_RATIO,
        "RANDOM_SEED": RANDOM_SEED,
        
        # training config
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
        
        # normalization and masking config
        "NORM_STRATEGY": NORM_STRATEGY,
        "GLOBAL_SCALE_FACTOR": GLOBAL_SCALE_FACTOR,
        "MSI_ZERO_MASK_THRESHOLD": getattr(cfg_module, 'MSI_ZERO_MASK_THRESHOLD', None),
        "USE_DYNAMIC_MASK": getattr(cfg_module, 'USE_DYNAMIC_MASK', None),
        "DYNAMIC_MASK_PERCENTILE": getattr(cfg_module, 'DYNAMIC_MASK_PERCENTILE', None),
        "LOG_EXPAND_RATIO": getattr(cfg_module, 'LOG_EXPAND_RATIO', None),
        "LOG_HIGH_CLIP": getattr(cfg_module, 'LOG_HIGH_CLIP', None),
        "DESPIKE_MEDIAN_K": getattr(cfg_module, 'DESPIKE_MEDIAN_K', None),
        
        # data augmentation
        "ENABLE_AUGMENTATION": getattr(cfg_module, 'ENABLE_AUGMENTATION', None),
        "AUGMENTATION_PROB": getattr(cfg_module, 'AUGMENTATION_PROB', None),
        "AUGMENTATION_ROTATION": getattr(cfg_module, 'AUGMENTATION_ROTATION', None),
        "AUGMENTATION_FLIP": getattr(cfg_module, 'AUGMENTATION_FLIP', None),
        "AUGMENTATION_INTENSITY": getattr(cfg_module, 'AUGMENTATION_INTENSITY', None),

        # patch-filter parameters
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
        
        # diffusion config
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

        # model structure details
        "CONV_BIAS_WITH_NORM": getattr(cfg_module, 'CONV_BIAS_WITH_NORM', None),
        "CONV_BIAS_NO_NORM": getattr(cfg_module, 'CONV_BIAS_NO_NORM', None),

        # clustering method
        "MZ_CLUSTERING_METHOD": getattr(cfg_module, 'MZ_CLUSTERING_METHOD', None),
        
        # ===== loss-function parameters =====
        "LAMBDA_GRAD": getattr(cfg_module, 'LAMBDA_GRAD', None),
        "LAMBDA_FFT": getattr(cfg_module, 'LAMBDA_FFT', None),
        "LAMBDA_TV": getattr(cfg_module, 'LAMBDA_TV', None),
        "DISABLE_PERCEPTUAL_LOSS": getattr(cfg_module, 'DISABLE_PERCEPTUAL_LOSS', None),
        "USE_LIGHTWEIGHT_PERCEPTUAL": getattr(cfg_module, 'USE_LIGHTWEIGHT_PERCEPTUAL', None),
        "USE_AUTO_MIXED_PRECISION": getattr(cfg_module, 'USE_AUTO_MIXED_PRECISION', None),
        # loss params passed in at training time (override)
        "TRAIN_LOSS_TYPE": loss_type if loss_type is not None else LOSS_TYPE,
        "TRAIN_USE_MASK": use_mask,
        "TRAIN_MASK_THRESHOLD": mask_threshold,
        "TRAIN_NO_PERCEPTUAL": no_perceptual,
        "TRAIN_LIGHT_PERCEPTUAL": light_perceptual,
        "TRAIN_USE_AMP": use_amp,
        "TRAIN_LAMBDA_GRAD": lambda_grad if lambda_grad is not None else getattr(cfg_module, 'LAMBDA_GRAD', None),
        "TRAIN_LAMBDA_FFT": lambda_fft if lambda_fft is not None else getattr(cfg_module, 'LAMBDA_FFT', None),
        "TRAIN_LAMBDA_TV": lambda_tv if lambda_tv is not None else getattr(cfg_module, 'LAMBDA_TV', None),
        # timestamp
        "RUN_TIMESTAMP": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # add optional parameters if provided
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
    
    # write the CSV file
    try:
        with open(save_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value"])
            for key, value in parameters.items():
                writer.writerow([key, value])
        print(f"training parameters saved to: {save_path}")
    except Exception as e:
        print(f"error saving training parameters: {e}")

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
    """Find the previous-stage model file for the current stage."""
    if stage == 2:
        return None  # the x2 stage has no previous model
    
    prev_stage = stage // 2  # previous stage (4->2, 8->4)
    prev_folder = os.path.join(BASE_FOLDER, f"results_x{prev_stage}_{DOWNSAMPLE_METHOD}")
    
    # find the best model
    best_model_path = os.path.join(prev_folder, "unet_superres_best_model.pth")
    if os.path.exists(best_model_path):
        return best_model_path
    
    # find the final model
    final_model_path = os.path.join(prev_folder, "unet_superres_model_final.pth")
    if os.path.exists(final_model_path):
        return final_model_path
    
    return None

def load_model_with_mismatch_handler(model, pretrained_path, device, allowed_prefixes=None):
    """
    Load a pretrained model, handling possible shape mismatches in the last layer.
    """
    print(f"loading model weights: {pretrained_path}")
    # load the pretrained weights
    pretrained_weights = torch.load(pretrained_path, map_location=device, weights_only=False)
    # support model files that contain 'state_dict'
    model_config = {}
    if isinstance(pretrained_weights, dict):
        if 'state_dict' in pretrained_weights:
            model_config = pretrained_weights.get('config', {})
            pretrained_weights = pretrained_weights['state_dict']
    
    # current model state dict
    model_state_dict = model.state_dict()

    # optional: load only the given prefixes (e.g. latent_autoencoder.)
    if allowed_prefixes:
        allowed_prefixes = tuple(str(p) for p in allowed_prefixes)
        pretrained_weights = {
            k: v for k, v in pretrained_weights.items()
            if str(k).startswith(allowed_prefixes)
        }
        print(f"loading only prefixed weights: {allowed_prefixes}, kept layers={len(pretrained_weights)}")
    
    # keep usable weights (ignore shape-mismatched layers)
    filtered_weights = {}
    mismatched_layers = []
    expected_mismatches = []  # expected mismatched layers
    unexpected_mismatches = []  # unexpected mismatched layers
    
    for name, param in pretrained_weights.items():
        if name in model_state_dict:
            if param.size() == model_state_dict[name].size():
                filtered_weights[name] = param
            else:
                mismatched_layers.append(f"{name}: pretrained {param.size()} vs current {model_state_dict[name].size()}")
                
                # whether this is an expected mismatch (final_upconv-related layers)
                if ("final_upconv" in name and 
                    (name.endswith(".weight") or name.endswith(".bias")) and
                    ("PixelShuffle" in str(type(model)) or "9" in name or "10" in name)):
                    expected_mismatches.append(name)
                else:
                    unexpected_mismatches.append(name)
        else:
            print(f"warning: layer '{name}' from the pretrained model is missing in the current model")
    
    # report the loading result
    if expected_mismatches:
        print(f"\n{len(expected_mismatches)} expected mismatched layers (PixelShuffle-related):")
        for layer_name in expected_mismatches:
            print(f"  - {layer_name}: reinitialized due to the changed SR factor")
        print("this is normal for progressive training.")
    
    if unexpected_mismatches:
        print(f"\n{len(unexpected_mismatches)} unexpected mismatched layers:")
        for layer_name in unexpected_mismatches:
            matching_info = next((info for info in mismatched_layers if info.startswith(layer_name)), layer_name)
            print(f"  - {matching_info}")
        print("these layers may need a model-structure consistency check.")
    
    if not expected_mismatches and not unexpected_mismatches:
        print("all layers matched perfectly.")
    
    # load the matched weights
    model.load_state_dict(filtered_weights, strict=False)
    
    # print the model config
    if model_config:
        print("\npretrained model config:")
        for key, value in model_config.items():
            print(f"  - {key}: {value}")
        
        # if the model has upscale_factor and the loaded config has sr_factor, update it
        if hasattr(model, 'upscale_factor') and 'sr_factor' in model_config:
            print(f"pretrained SR factor: {model_config['sr_factor']}, current SR factor: {model.upscale_factor}")
    
    return model, len(filtered_weights), len(mismatched_layers), model_config

def create_model():
    """Create the model according to the config."""
    model = None
    if USE_DIFFUSION:
        # the "2 channels" here are the diffusion internal condition concat (x_t + lr_up), unrelated to the dataset skip mask
        print("creating the diffusion super-resolution model (condition concat: x_t + lr_up)")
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
        print(f"creating the standard super-resolution model: {MODEL_TYPE}")

        # ============ SwinIR backbone (recommended, designed for SR) ============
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
                    "SwinIR currently supports upsample (sf>1) mode only. "
                    "for skip/inpainting use UNet or refactor the SwinIR upsampler branch."
                )

            print(f"[ModelConfig] SwinIR use_input_residual={bool(_USE_PIXEL_RESIDUAL)}")
            swin_drop_rate = float(DROPOUT_RATE)
            print(f"[ModelConfig] SwinIR drop_rate={swin_drop_rate:.4f}")

            if MODEL_TYPE == 'SwinIR_Classical':
                print(f"[ModelConfig] SwinIR-Classical in_ch={in_ch}, upscale_factor={sf}, img_size={img_size}")
                model = swinir_classical_x4(
                    in_chans=in_ch,
                    img_size=img_size,
                    upscale=int(sf),  # pass the actual SR factor
                    use_input_residual=bool(_USE_PIXEL_RESIDUAL),
                    drop_rate=swin_drop_rate,
                )
            else:
                print(f"[ModelConfig] SwinIR-Lightweight in_ch={in_ch}, upscale_factor={sf}, img_size={img_size}")
                model = swinir_lightweight_x4(
                    in_chans=in_ch,
                    img_size=img_size,
                    upscale=int(sf),  # pass the actual SR factor
                    use_input_residual=bool(_USE_PIXEL_RESIDUAL),
                    drop_rate=swin_drop_rate,
                )

        # ============ MOSR RRDBNet backbone (for the fairness comparison) ============
        elif MODEL_TYPE == 'MOSR':
            from models.mosr_rrdb import build_mosr
            _mosr_pre = getattr(cfg_module, 'MOSR_PRETRAINED', None)
            print(f"[ModelConfig] MOSR RRDBNet backbone, warm-start={_mosr_pre}")
            model = build_mosr(pretrained_path=_mosr_pre)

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
                # skip mode: the dataset now feeds 1 channel bicubic_up only (mask is no longer an input channel)
                if DOWNSAMPLE_METHOD == 'skip':
                    in_ch = 1   # was 2 (bicubic + mask)
                    sf = 1      # skip/inpainting: no upsampling head
                else:
                    in_ch = 1
                    sf = DOWNSAMPLE_FACTOR

                unet_residual = bool(getattr(cfg_module, 'UNET_INPUT_RESIDUAL', False))
                print(f"[ModelConfig] UNet in_ch={in_ch}, upscale_factor={sf}, method={DOWNSAMPLE_METHOD}, "
                      f"pixel residual={unet_residual}")

                model = UNet(
                    n_channels_in=in_ch,
                    n_channels_out=1,
                    upscale_factor=sf,
                    dropout_rate=DROPOUT_RATE,
                    use_input_residual=unet_residual,
                )

    return model

def _noninteractive_data_setup():
    """Data-source choice without input() prompts, driven by the NONINTERACTIVE_* settings in config."""
    strategy = str(getattr(cfg_module, 'NONINTERACTIVE_DATA_STRATEGY', 'auto')).lower()
    load_path = getattr(cfg_module, 'NONINTERACTIVE_DATA_LOAD_PATH', None) or \
        os.path.join(RESULTS_FOLDER, f"preprocessed_data_df{DOWNSAMPLE_FACTOR}.pkl")
    save_path = getattr(cfg_module, 'NONINTERACTIVE_DATA_SAVE_PATH', None)
    manual_filter = bool(getattr(cfg_module, 'NONINTERACTIVE_MANUAL_FILTER', False))

    if strategy == 'reprocess':
        data_load_path = None
    elif strategy == 'load':
        if not os.path.exists(load_path):
            print(f"error: NONINTERACTIVE_DATA_LOAD_PATH does not exist: {load_path}")
            exit(1)
        data_load_path = load_path
    else:  # 'auto'
        data_load_path = load_path if os.path.exists(load_path) else None

    print("\n=== data source (non-interactive) ===")
    print(f"strategy: {strategy}")
    print(f"load: {data_load_path if data_load_path else 'reprocess from the imzML/npy data'}")
    print(f"save: {save_path if save_path else 'not saved'}")
    return data_load_path, save_path, manual_filter, None


def setup_user_interactions():
    """Handle all interactive user options."""
    if getattr(cfg_module, 'NONINTERACTIVE_MODE', False):
        return _noninteractive_data_setup()

    # === data-loading options ===
    print("\n=== data-loading options ===")
    print("1. load previously saved preprocessed data")
    print("2. reprocess the data")
    while True:
        choice = input("choose a data-loading method [1/2]: ").strip()
        if choice in ['1', '2']:
            break
        print("invalid choice, enter 1 or 2")

    data_load_path, data_save_path = None, None
    manual_filter = False
    unfiltered_save_path = None  # path to save the pkl before manual filtering
    
    if choice == '1':
        data_load_path = get_data_load_path()

        # allow manual filtering after loading preprocessed data (no imzML re-read)
        print("\n=== patch-filter options (on the loaded pkl) ===")
        use_manual = input("run manual filtering after loading? [y/N]: ").strip().lower()
        manual_filter = (use_manual == 'y')

        if manual_filter:
            # allow saving/overwriting the filtered result
            data_save_path = get_data_save_path(default_name_suffix=f"df{DOWNSAMPLE_FACTOR}_filtered")
    
    if choice == '2':
        # reprocess: whether to save the final (filtered / auto-filtered) result
        data_save_path = get_data_save_path(default_name_suffix=f"df{DOWNSAMPLE_FACTOR}_filtered_or_auto")
        
        # only ask about manual filtering when reprocessing
        print("\n=== patch-filter options ===")
        print("1. threshold filtering only (automatic)")
        print("2. manual filtering (manually choose which patches to keep)")
        while True:
            filter_choice = input("choose a filtering method [1/2]: ").strip()
            if filter_choice in ['1', '2']:
                break
            print("invalid choice, enter 1 or 2")
        
        manual_filter = (filter_choice == '2')

        # if manual filtering is chosen, save the pre-filter pkl for quick reload + refilter next time
        if manual_filter:
            default_unfiltered = os.path.join(RESULTS_FOLDER, f"preprocessed_data_df{DOWNSAMPLE_FACTOR}_unfiltered.pkl")
            save_unfiltered = input(f"\nsave the pre-filter cache pkl?\ndefault path:\n  {default_unfiltered}\n[Y/n]: ").strip().lower()
            if save_unfiltered in ['', 'y']:
                unfiltered_save_path = default_unfiltered
            else:
                unfiltered_save_path = None
    
    return data_load_path, data_save_path, manual_filter, unfiltered_save_path

def get_data_load_path():
    """Get the data-loading path."""
    print("\nyou chose to load from preprocessed data.")
    default_path = os.path.join(RESULTS_FOLDER, f"preprocessed_data_df{DOWNSAMPLE_FACTOR}.pkl")
    
    if os.path.exists(default_path):
        use_default = input(f"found a data file at the default path: {default_path}\nuse this file? [Y/n]: ").strip().lower()
        if use_default == '' or use_default == 'y':
            print(f"using the default path: {default_path}")
            return default_path
    
    # manual path entry
    data_load_path = input("enter the preprocessed data file path: ").strip()
    if not os.path.exists(data_load_path):
        print(f"warning: the file {data_load_path} does not exist!")
        retry = input("re-enter the path? [Y/n]: ").strip().lower()
        if retry == '' or retry == 'y':
            return input("enter the preprocessed data file path: ").strip()
        else:
            print("reprocessing the data.")
            return None
    return data_load_path

def get_data_save_path(default_name_suffix=None):
    """Get the data-saving path."""
    print("\nyou chose to save the preprocessed data (optional).")
    save_choice = input("save the preprocessed data for future use? [Y/n]: ").strip().lower()
    if save_choice not in ['', 'y']:
        return None
    
    suffix = default_name_suffix or f"df{DOWNSAMPLE_FACTOR}"
    default_save_path = os.path.join(RESULTS_FOLDER, f"preprocessed_data_{suffix}.pkl")
    print(f"default save path: {default_save_path}")
    use_default_save = input("use this default path? [Y/n]: ").strip().lower()
    
    if use_default_save == '' or use_default_save == 'y':
        data_save_path = default_save_path
    else:
        data_save_path = input("enter the save path: ").strip()
        save_dir = os.path.dirname(data_save_path)
        if save_dir and not os.path.exists(save_dir):
            create_dir = input(f"directory {save_dir} does not exist, create it? [Y/n]: ").strip().lower()
            if create_dir == '' or create_dir == 'y':
                os.makedirs(save_dir, exist_ok=True)
                print(f"created directory: {save_dir}")
    
    if data_save_path:
        print("\nwarning: saving the data may take a while")
        print("  - depending on your system, this can take a few to several tens of minutes")
        print(f"  - save path: {data_save_path}\n")
    
    return data_save_path

def save_sample_patches(full_dataset, reference_mzs):
    """Save sample patch pairs for inspection."""
    if not hasattr(full_dataset, 'patch_source_info'):
        print("the current dataset does not expose patch metadata; skipping patch saving.")
        return
    
    import random
    import pandas as pd
    from collections import defaultdict
    import re
    
    save_dir = os.path.join(RESULTS_FOLDER, "patch_pair_samples_per_file")
    os.makedirs(save_dir, exist_ok=True)
    
    # group by file pair
    filepair_to_indices = defaultdict(list)
    for idx, meta in enumerate(full_dataset.patch_source_info):
        key = (os.path.basename(meta[0]), os.path.basename(meta[1]))
        filepair_to_indices[key].append((idx, meta))
    
    info_rows = []
    def _align_hr_to_lr_factor(lr_patch_t, hr_patch_t, factor):
        """Align HR size to LR*factor via crop, interpolation, or slight pad."""
        import torch
        import torch.nn.functional as F
        lr_h, lr_w = lr_patch_t.shape[-2:]
        target_h = lr_h * factor
        target_w = lr_w * factor
        hr_h, hr_w = hr_patch_t.shape[-2:]
        # already matched
        if hr_h == target_h and hr_w == target_w:
            return hr_patch_t
        # HR larger than target -> center crop
        if hr_h >= target_h and hr_w >= target_w:
            top = max(0, (hr_h - target_h)//2)
            left = max(0, (hr_w - target_w)//2)
            return hr_patch_t[..., top:top+target_h, left:left+target_w]
        # HR smaller than target -> bilinear upsample
        if hr_h < target_h or hr_w < target_w:
            return F.interpolate(hr_patch_t.unsqueeze(0), size=(target_h, target_w),
                                 mode='bilinear', align_corners=False).squeeze(0)
        # slight size diff (+/-1~2 px) -> pad / re-crop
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
                # align HR size to LR*factor to avoid size errors at save time
                factor = getattr(full_dataset, 'downsample_factor', 1)
                hr_patch = _align_hr_to_lr_factor(lr_patch, hr_patch, factor)
                # ===============================================
                mz_idx = source_meta[2] if len(source_meta) > 2 else "unknown"
                mz_val = reference_mzs[mz_idx] if isinstance(mz_idx, int) and mz_idx < len(reference_mzs) else "unknown"
                
                # safe filename
                hr_file_safe = re.sub(r'[^A-Za-z0-9]+', '_', hr_file)[:60]
                lr_file_safe = re.sub(r'[^A-Za-z0-9]+', '_', lr_file)[:60]
                
                # save the patch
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
                print(f"error saving patch {idx} (resize/write stage): {e}")
    
    # save the info file
    info_csv = os.path.join(save_dir, "patch_pair_info_per_file.csv")
    pd.DataFrame(info_rows).to_csv(info_csv, index=False, encoding='utf-8-sig')
    print(f"saved sample patches per HR-LR file pair to {save_dir}; see patch_pair_info_per_file.csv")

def setup_model_and_training():
    """Set up the model and training parameters."""
    try:
        model = create_model()
        if model is None:
            raise RuntimeError("create_model() returned None; check the config (e.g. USE_DIFFUSION / MODEL_TYPE)")
        model.to(DEVICE)
        
        if USE_DIFFUSION:
            print("\n=== diffusion model structure check ===")
            print(f"- model type: {type(model).__name__}")
            # only access attributes that exist and are not None
            if hasattr(model, 'conditioned_unet') and getattr(model, 'conditioned_unet') is not None:
                try:
                    print(f"- conditioned UNet type: {type(model.conditioned_unet).__name__}")
                except Exception:
                    print("- conditioned UNet type: unavailable")
                # base_unet may be missing or None
                base_unet = getattr(model.conditioned_unet, 'base_unet', None)
                if base_unet is not None:
                    try:
                        print(f"- base UNet type: {type(base_unet).__name__}")
                    except Exception:
                        print("- base UNet type: unavailable")
                else:
                    print("- base UNet type: base_unet not found (missing or None)")
            else:
                print("- conditioned UNet type: conditioned_unet not found (missing or None)")
            
            diffusion_attr = getattr(model, 'diffusion', None)
            if diffusion_attr is not None and hasattr(diffusion_attr, 'timesteps'):
                print(f"- timesteps: {diffusion_attr.timesteps}")
            else:
                print("- timesteps: model.diffusion or its timesteps attribute not found")
            
            if hasattr(model, 'upscale_factor'):
                print(f"- upscale factor: {model.upscale_factor}")
            else:
                print("- upscale factor: attribute upscale_factor not found")
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"total parameters: {total_params:,}")
        print(f"trainable parameters: {trainable_params:,}")
        
        return model
    except Exception as e:
        print(f"error creating the model: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def save_and_suggest_next_stage(model, train_losses, val_losses, test_losses, full_dataset=None):
    """Save the model and suggest the next training stage."""
    model_prefix = "diffusion_superres" if USE_DIFFUSION else "unet_superres"
    
    # collect the flags to persist
    use_bbdm_flag = getattr(getattr(model, 'diffusion', None), 'use_bbdm', False) if USE_DIFFUSION else False
    mean_t = getattr(getattr(model, 'diffusion', None), 'model_mean_type', 'epsilon') if USE_DIFFUSION else None
    var_t  = getattr(getattr(model, 'diffusion', None), 'model_var_type', 'fixed_small') if USE_DIFFUSION else None
    
    # extract dataset-level global_log_params for the record
    dataset_global_log = None
    if full_dataset is not None and hasattr(full_dataset, 'global_log_params'):
        dataset_global_log = full_dataset.global_log_params
        print(f"dataset-level log range: [{dataset_global_log['min_log']:.3f}, {dataset_global_log['max_log']:.3f}]")
    
    # collect normalization params (for training record/debug only; not used at inference)
    file_log_params = None
    
    if full_dataset is not None:
        # strategy 1: read directly from the dataset object
        file_log_params = getattr(full_dataset, 'file_log_params', None)
        
        # strategy 2: if the dataset is a Subset, read from the underlying dataset
        if file_log_params is None and hasattr(full_dataset, 'dataset'):
            file_log_params = getattr(full_dataset.dataset, 'file_log_params', None)
            if file_log_params:
                print("extracted file_log_params from Subset.dataset")
        
        # strategy 3: otherwise rebuild from the patch metadata
        if file_log_params is None and hasattr(full_dataset, 'patches'):
            print("the dataset object lacks the file_log_params attribute")
            print("   trying to rebuild from patch metadata...")
            
            # rebuild according to your dataset.py implementation
            # example logic (adjust to the actual code):
            try:
                from collections import defaultdict
                file_params_dict = {}
                
                # assume patches is a list whose elements carry file-path info
                for patch_info in getattr(full_dataset, 'patches', []):
                    # extract the file path from the actual data structure
                    # adjust to the actual structure in dataset.py
                    if hasattr(patch_info, 'hr_file'):
                        hr_file = patch_info.hr_file
                        # use the precomputed params if present
                        if hasattr(patch_info, 'log_params'):
                            file_params_dict[hr_file] = patch_info.log_params
                
                if file_params_dict:
                    file_log_params = file_params_dict
                    print(f"rebuilt params for {len(file_log_params)} files from patch metadata")
            except Exception as e:
                print(f"failed to rebuild params: {e}")
        
        # final check
        if file_log_params:
            print(f"got normalization params for {len(file_log_params)} files")
            print("  note: saved for the training record; inference computes them from the input file")
            sample_keys = list(file_log_params.keys())[:3]
            print("  example file params:")
            for key in sample_keys:
                try:
                    min_log, max_log, eps = file_log_params[key]
                    print(f"    • {os.path.basename(key)}: [{min_log:.3f}, {max_log:.3f}]")
                except Exception as e:
                    print(f"    - {os.path.basename(key)}: bad format - {e}")
        else:
            print("could not get file_log_params")
            print("   note: inference computes normalization params from the input file automatically")
    # =============================================

    # save the final model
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
        # the U-Net applies the pixel residual only when this is True (see models/unet.py)
        'unet_input_residual': bool(getattr(model, 'use_input_residual', False)) if type(model).__name__ == 'UNet' else None,
        'file_log_params': file_log_params,
        'file_log_params_usage': 'training_record_only',
        'dataset_global_log_params': dataset_global_log,
        # ================
    }
    torch.save({'state_dict': model.state_dict(), 'config': model_config}, final_model_save_path)
    print(f"final model saved to {final_model_save_path}")
    
    # also write a norm JSON (inference fallback)
    norm_params_path = None
    if file_log_params is not None:
        try:
            import json
            norm_params_path = final_model_save_path.replace('.pth', '_norm_params.json')
            # convert NumPy types to native Python types for JSON serialization
            serializable_params = {}
            for key, (min_log, max_log, eps) in file_log_params.items():
                serializable_params[key] = {
                    'min_log': float(min_log),
                    'max_log': float(max_log),
                    'epsilon': float(eps)
                }
            
            with open(norm_params_path, 'w') as f:
                json.dump(serializable_params, f, indent=2)
            print(f"normalization params saved to: {norm_params_path}")
        except Exception as e:
            print(f"failed to write the normalization JSON: {e}")
            # keep the variable detectable on write failure
            norm_params_path = None
    
    # copy the best model to a stage-suffixed file (no longer overwrites the training best)
    best_model_path = os.path.join(RESULTS_FOLDER, f"{model_prefix}_best_model.pth")
    best_model_with_stage_path = os.path.join(RESULTS_FOLDER, f"{model_prefix}_x{CURRENT_STAGE}_best.pth")
    
    if os.path.exists(best_model_path):
        # training already saved the true best weights; just copy + add config info
        print(f"found the best model saved during training: {best_model_path}")
        try:
            import json
            # read the training best, add model_config, and write only the stage-suffixed copy
            best_data = torch.load(best_model_path, map_location='cpu', weights_only=False)
            best_data_for_stage = best_data
            if isinstance(best_data_for_stage, dict) and 'config' not in best_data_for_stage:
                best_data_for_stage['config'] = model_config
                print(f"  added config metadata to the stage-best copy (original best unchanged)")
            elif isinstance(best_data_for_stage, dict):
                # merge model_config into the existing config (do not overwrite key training-saved fields)
                existing_cfg = best_data_for_stage.get('config', {})
                for k, v in model_config.items():
                    if k not in existing_cfg:
                        existing_cfg[k] = v
                best_data_for_stage['config'] = existing_cfg
            # write the stage-suffixed version, avoid rewriting the original best (timestamp)
            torch.save(best_data_for_stage, best_model_with_stage_path)
            # also copy the JSON (only if a JSON file was actually written)
            if file_log_params is not None and norm_params_path is not None and os.path.exists(norm_params_path):
                import shutil
                shutil.copy2(norm_params_path, best_model_with_stage_path.replace('.pth', '_norm_params.json'))
            best_epoch_info = best_data.get('epoch', '?')
            best_val_info = best_data.get('val_loss', min(val_losses) if val_losses else float('inf'))
            print(f"best validation model copied to {best_model_with_stage_path} (from epoch {best_epoch_info}, val loss: {best_val_info:.6f})")
        except Exception as e:
            print(f"error copying the best model or writing the normalization JSON: {e}")
    else:
        # no training-saved best found (should not happen); fall back to the current model
        print(f"no training-saved best found; using the final model weights as best (may not be optimal)")
        torch.save({'state_dict': model.state_dict(), 'config': model_config}, best_model_path)
        try:
            import shutil
            shutil.copy2(best_model_path, best_model_with_stage_path)
        except Exception as e:
            print(f"failed to copy the fallback best model: {e}")

    # suggest the next training stage
    if CURRENT_STAGE < 8:
        next_stage = CURRENT_STAGE * 2
        print(f"\n--- next progressive-training step ---")
        print(f"finished training the x{CURRENT_STAGE} super-resolution model")
        print(f"to train the x{next_stage} model, use:")
        print(f"python main.py --stage {next_stage} --method {DOWNSAMPLE_METHOD} --progressive --model_path \"{final_model_save_path}\"")
        
        if os.path.exists(best_model_with_stage_path):
            print("or use the best validation model:")
            print(f"python main.py --stage {next_stage} --method {DOWNSAMPLE_METHOD} --progressive --model_path \"{best_model_with_stage_path}\"")

_USE_GAN_RUNTIME = False  # set by main() after parsing args.gan; read by print_config


def print_config():
    print(f"\n===== training config =====")
    print(f"stage: x{CURRENT_STAGE} super-resolution")
    if USE_WHOLE_IMAGE_MODE:
        print(f"input mode: whole image (each m/z channel is one sample)")
        print(f"  └─ note: PATCH_SIZE_LR ({PATCH_SIZE_LR}) is ignored in this mode (metadata only)")

    else:
        print(f"input mode: sliding-window patches")
        print(f"  └─ PATCH_SIZE_LR={PATCH_SIZE_LR}, PATCH_SIZE_HR={PATCH_SIZE_HR}")
    if USE_DIFFUSION:
        diffusion_label = "BBDM" if USE_BBDM else "DDIM"
        print(f"model: {diffusion_label} diffusion (conditional)")
        print(f"diffusion loss mode: {getattr(cfg_module, 'DIFFUSION_LOSS_MODE', 'hybrid')}")
        print(f"diffusion steps: {DIFFUSION_TIMESTEPS}, sampling steps: {getattr(cfg_module, 'DIFFUSION_SAMPLING_STEPS', 'N/A')}, eta: {getattr(cfg_module, 'DIFFUSION_ETA', 'N/A')}")
        print(f"sampler: {diffusion_label}")
    elif _USE_GAN_RUNTIME:
        print(f"model: {MODEL_TYPE}  [+ U-Net PatchGAN discriminator]")
        print(f"training mode: GAN adversarial (hinge loss)")
        gan_mode = getattr(cfg_module, 'GAN_MODE', 'hinge')
        print(f"  └─ GAN mode: {gan_mode}")
        print(f"  └─ weights: L1={cfg_module.LAMBDA_L1_GAN}, VGG={cfg_module.LAMBDA_VGG_GAN}, "
              f"ADV={cfg_module.LAMBDA_ADV}, SSIM={cfg_module.LAMBDA_SSIM_GAN}, "
              f"DS={cfg_module.LAMBDA_DS_GAN}")
        print(f"  └─ LR: G={cfg_module.G_LEARNING_RATE}, D={cfg_module.D_LEARNING_RATE}")
        print(f"  └─ warmup: no adversarial for the first {cfg_module.GAN_WARMUP_EPOCHS} epochs")
        print(f"  └─ D update cadence: every {cfg_module.GAN_D_UPDATE_EVERY} steps")
        _ema_on = bool(getattr(cfg_module, 'GAN_USE_EMA', True))
        _ema_decay = getattr(cfg_module, 'GAN_EMA_DECAY', 0.999)
        print(f"  └─ EMA: {'on' if _ema_on else 'off'}"
              + (f" (decay={_ema_decay}, best saved with EMA weights)" if _ema_on else ""))
        print(f"loss: gen={LOSS_TYPE} (val monitoring uses the simplified recipe)")
    else:
        print(f"model: {MODEL_TYPE}")
        print(f"loss: {LOSS_TYPE}")
    print(f"learning rate: {LEARNING_RATE}")
    print(f"epochs: {NUM_EPOCHS}")
    print(f"batch size: {BATCH_SIZE}")
    print(f"normalization: {NORM_STRATEGY}")
    print(f"global scale factor: {GLOBAL_SCALE_FACTOR}")
    print(f"random seed: {RANDOM_SEED}")
    print(f"device: {DEVICE}")
    print(f"dropout rate: {DROPOUT_RATE}")
    print(f"automatic mixed precision: {'yes' if USE_AUTO_MIXED_PRECISION else 'no'}")
    print(f"progressive training: {'yes' if PROGRESSIVE_TRAINING else 'no'}")
    print(f"pretrained model path: {PRETRAINED_MODEL_PATH if PRETRAINED_MODEL_PATH else 'none'}")
    print(f"results folder: {RESULTS_FOLDER}")
    print("=====================")

def main():
    global PROGRESSIVE_TRAINING, NUM_EPOCHS, BATCH_SIZE, LEARNING_RATE, NORM_STRATEGY, LOSS_TYPE
    global CURRENT_STAGE, DOWNSAMPLE_METHOD, DOWNSAMPLE_FACTOR, RESULTS_FOLDER
    global PATCH_SIZE_HR, STEP_HR, LR_SUFFIX

    # explicitly set the start method (avoid multiprocessing inconsistency)
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # parse command-line arguments
    args = parse_args()
    load_ae_only = bool(getattr(args, 'load_ae_only', False))

    # expose the GAN flag to print_config (to print the GAN-specific section)
    global _USE_GAN_RUNTIME
    _USE_GAN_RUNTIME = bool(getattr(args, 'gan', False))

    # update the global config
    if args.stage != CURRENT_STAGE or args.method != DOWNSAMPLE_METHOD:
        update_stage_config(args.stage, args.method)
        import config as cfg_module  # avoids UnboundLocalError when --stage switches stages

        # sync local variables so filenames/paths use the new stage's config
        CURRENT_STAGE = cfg_module.CURRENT_STAGE
        DOWNSAMPLE_FACTOR = cfg_module.DOWNSAMPLE_FACTOR
        DOWNSAMPLE_METHOD = cfg_module.DOWNSAMPLE_METHOD
        RESULTS_FOLDER = cfg_module.RESULTS_FOLDER
        PATCH_SIZE_HR = cfg_module.PATCH_SIZE_HR
        STEP_HR = cfg_module.STEP_HR
        LR_SUFFIX = cfg_module.LR_SUFFIX
        # the training module froze the old stage's RESULTS_FOLDER at import time;
        # without syncing, x2 training would save into the x4 folder (overwriting x4)
        import training as _training_mod
        _training_mod.RESULTS_FOLDER = cfg_module.RESULTS_FOLDER
        print(f"[Main] config synced: Stage={CURRENT_STAGE}, Folder={RESULTS_FOLDER}")
        print(f"[Main] training.RESULTS_FOLDER synced => {_training_mod.RESULTS_FOLDER}")

    # set training parameters
    PROGRESSIVE_TRAINING = args.progressive

    if args.epochs is not None:
        NUM_EPOCHS = args.epochs
    # else: keep the default NUM_EPOCHS from config.py

    if args.batch_size is not None:
        BATCH_SIZE = args.batch_size
    # else: keep the default BATCH_SIZE

    if args.lr is not None:
        LEARNING_RATE = args.lr
    # else: keep the default LEARNING_RATE

    if args.norm_strategy is not None:
        NORM_STRATEGY = args.norm_strategy
    # else: keep the default NORM_STRATEGY

    if args.loss_type is not None:
        LOSS_TYPE = args.loss_type
    # else: keep the default LOSS_TYPE
    
    # mask params from args (command line takes priority, else the config defaults)
    USE_MASK = args.use_mask
    MASK_THRESHOLD = args.mask_threshold
    NO_PERCEPTUAL = args.no_perceptual if args.no_perceptual else DISABLE_PERCEPTUAL_LOSS
    LIGHT_PERCEPTUAL = args.light_perceptual if args.light_perceptual else USE_LIGHTWEIGHT_PERCEPTUAL
    USE_AMP = args.amp if args.amp else USE_AUTO_MIXED_PRECISION

    # ensure scaler is always defined (enabled only with CUDA+AMP)
    if USE_AMP and torch.cuda.is_available():
        scaler = GradScaler(enabled=True)
    else:
        USE_AMP = False
        scaler = None

    # ===== DataLoader parameters =====
    import config as cfg_module

    if args.workers is not None:
        NUM_WORKERS = int(args.workers)
    else:
        # prefer the config setting
        config_workers = int(getattr(cfg_module, 'DATALOADER_NUM_WORKERS', 0))
        
        if platform.system().lower().startswith('win'):
            # on Windows, respect the config setting too (no longer forced to 0)
            # note: multiprocess DataLoader on Windows must run under if __name__ == '__main__'
            NUM_WORKERS = config_workers
        else:
            # cap workers on Linux etc. to avoid CPU contention / deadlock
            default_workers = config_workers
            NUM_WORKERS = min(default_workers, max(0, (os.cpu_count() or 4) // 2))

    # pin_memory only matters on CUDA
    PIN_MEMORY = bool(getattr(cfg_module, 'DATALOADER_PIN_MEMORY', True)) and (not args.no_pin_memory) and (str(DEVICE).startswith('cuda'))

    TIMEOUT = max(0, int(args.timeout or 0)) if NUM_WORKERS > 0 else 0
    PREFETCH = int(getattr(cfg_module, 'DATALOADER_PREFETCH_FACTOR', 2)) if NUM_WORKERS > 0 else None

    # without --persistent_workers, use the config default (avoid restarting workers each epoch)
    cfg_persistent_default = bool(getattr(cfg_module, 'DATALOADER_PERSISTENT_WORKERS', True))
    PERSISTENT = bool((args.persistent_workers or cfg_persistent_default) and NUM_WORKERS > 0)

    # handle progressive training
    PRETRAINED_MODEL_PATH_LOCAL = None
    START_EPOCH = 1  # start from epoch 1 by default
    SCHEDULER_STATE = None  # scheduler state dict for resuming
    SCALER_STATE = None     # AMP scaler state dict for resuming

    # restore the loss/LR history (for the final full curve)
    RESUME_TRAIN_LOSSES = None
    RESUME_VAL_LOSSES = None
    RESUME_TEST_LOSSES = None
    RESUME_LR_HISTORY = None

    RESUME_CHECKPOINT = None
    RESUME_METADATA = {}
    RESTORE_TRAINING_STATE = True

    if args.resume:
        if os.path.exists(args.resume):
            print(f"\n=== resume-training mode ===")
            print(f"loading checkpoint: {args.resume}")
            PRETRAINED_MODEL_PATH_LOCAL = args.resume
            PROGRESSIVE_TRAINING = False  # resuming is not progressive training
            # read the checkpoint header (epoch, optimizer, scheduler, amp_scaler)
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
                    # cross-stage resume (e.g. ae_only -> diffusion_only) should not reuse the old epoch.
                    # otherwise it may start from a large epoch and under-train.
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
            print(f"error: the resume path {args.resume} does not exist")
            exit(1)
    elif PROGRESSIVE_TRAINING:
        PRETRAINED_MODEL_PATH_LOCAL = args.model_path or find_pretrained_model(CURRENT_STAGE)
        if not PRETRAINED_MODEL_PATH_LOCAL or not os.path.exists(PRETRAINED_MODEL_PATH_LOCAL):
            print(f"warning: no pretrained model found; training the x{CURRENT_STAGE} model from scratch.")
            PROGRESSIVE_TRAINING = False
        else:
            if USE_DIFFUSION:
                if load_ae_only:
                    print("[Pretrain] diffusion mode: loading AE weights only (latent_autoencoder.*)")
                else:
                    print("[Pretrain] diffusion mode: loading pretrained weights (where layers match)")
            else:
                # ----------------------------------------------------------------------
                # this guard was for the UNet skip-mode (2-channel bicubic+mask ->
                # 1-channel bicubic) migration, but it applied to all non-diffusion models,
                # forcing SwinIR / progressive (x2 -> x4 warm-start) to always train from scratch,
                # so the x2 checkpoint could never be used.
                #
                # the case that actually needs this guard: old UNet 2-channel ckpt with DOWNSAMPLE_METHOD='skip'.
                # SwinIR + psf has no channel migration, so let the loader handle the
                # shape mismatch (load_state_dict(strict=False) skips mismatched layers).
                # ----------------------------------------------------------------------
                _is_legacy_skip_unet = (
                    DOWNSAMPLE_METHOD == 'skip'
                    and MODEL_TYPE in ('UNet', 'UNet_4x_Progressive')
                )
                if _is_legacy_skip_unet:
                    print(f"[Legacy UNet skip-mode] detected old 2-channel (bicubic+mask) -> 1-channel migration, skipping pretrained load")
                    PROGRESSIVE_TRAINING = False
                    PRETRAINED_MODEL_PATH_LOCAL = None
                else:
                    print(f"[Pretrain] progressive training: from {PRETRAINED_MODEL_PATH_LOCAL}")
                    print(f"           load the x{CURRENT_STAGE//2 if CURRENT_STAGE >= 2 else 1} weights as the x{CURRENT_STAGE} warm-start")
                    print(f"           (encoder/RSTB layers reused; the upsampling head is reinitialized on shape mismatch)")
    
    print_config()
    if USE_DIFFUSION:
        if PRETRAINED_MODEL_PATH_LOCAL:
            if load_ae_only:
                print(f"[runtime] pretrained weights source: {PRETRAINED_MODEL_PATH_LOCAL} (latent_autoencoder.* only)")
            else:
                print(f"[runtime] pretrained weights source: {PRETRAINED_MODEL_PATH_LOCAL}")
        else:
            print("[runtime] pretrained weights source: none")
    
    # get the data files
    current_data_folder = get_current_data_folder()
    
    # use the robust pairing logic
    print(f"matching file pairs...\n  LR dir: {current_data_folder}\n  HR dir: {IMZML_FOLDER}\n  suffix: {LR_SUFFIX}")
    if USE_R_PROCESSED_DATA:
        file_pairs = pair_files_robust(current_data_folder, IMZML_FOLDER, LR_SUFFIX, use_r_data=True)
    else:
        file_pairs = pair_files(current_data_folder, IMZML_FOLDER, LR_SUFFIX)
    # ===============================

    # --- organ hold-out: drop pairs whose LR filename matches any excluded keyword
    #     (config.EXCLUDE_TRAIN_KEYWORDS) so a held-out organ stays a genuine unseen test
    _excl = getattr(cfg_module, 'EXCLUDE_TRAIN_KEYWORDS', []) or []
    if _excl:
        _before = len(file_pairs)
        file_pairs = [(_hr, _lr) for (_hr, _lr) in file_pairs
                      if not any(str(_k).lower() in os.path.basename(_lr).lower() for _k in _excl)]
        print(f"[EXCLUDE] dropped {_before - len(file_pairs)} pair(s) matching {_excl}; {len(file_pairs)} dataset(s) remain")

    if not file_pairs:
        print("error: no valid file pairs found")
        exit(1)
    
    # load the reference m/z values
    try:
        reference_mzs = np.load(REF_MZ_FILE)
        reference_mzs = np.unique(reference_mzs)
        print(f"using {len(reference_mzs)} unique reference m/z peaks")
    except Exception as e:
        print(f"error loading the reference m/z file: {e}")
        exit(1)
    
    # interactive setup
    data_load_path, data_save_path, manual_filter, unfiltered_save_path = setup_user_interactions()
    
    # force-reprocess option
    if args.force_reprocess:
        print("force-reprocess enabled, ignoring the cache")
        data_load_path = None

    # when loading old data, optionally overwrite-save an upgraded version
    if data_load_path and not data_save_path and getattr(cfg_module, 'NONINTERACTIVE_MODE', False):
        if getattr(cfg_module, 'NONINTERACTIVE_OVERWRITE_LOADED_PKL', False):
            data_save_path = data_load_path
            print(f"\n[!] non-interactive: will overwrite the loaded cache after training: {data_save_path}")
        else:
            print(f"\n[!] non-interactive: the loaded cache is used read-only and will not be overwritten: {data_load_path}")
    elif data_load_path and not data_save_path:
        print(f"\n[!] loaded file: {data_load_path}")
        overwrite_choice = input("    overwrite this file with the recomputed data (incl. min/max)? [Y/n]: ").strip().lower()
        if overwrite_choice == '' or overwrite_choice == 'y':
            data_save_path = data_load_path
            print(f"OK. will overwrite (upgrade) after training: {data_save_path}")
        else:
            print("OK. this run will not save the updated data.")
            # allow saving as a new file
            save_new = input("save as a new pkl file? [y/N]: ").strip().lower()
            if save_new == 'y':
                new_path = input("enter the new save path: ").strip()
                if new_path:
                    data_save_path = new_path
                    print(f"will save to the new file after training: {data_save_path}")
    # =======================================================

    # create the dataset
    print("\ncreating the dataset...")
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
    
    # run manual filtering after the data is loaded, if needed
    # only filter manually when reprocessing (i.e. data_load_path is None)
    if manual_filter and (data_load_path is None) and unfiltered_save_path:
        print(f"\n[Cache] saving the unfiltered data (pre-manual-filter) to: {unfiltered_save_path}")
        try:
            full_dataset.save_processed_data(unfiltered_save_path)
            print("[Cache] unfiltered cache saved. Next time choose 'load from preprocessed data' and point to this file to refilter.")
        except Exception as e:
            print(f"[Cache] failed to save the unfiltered cache: {e}")

    # manual filtering is allowed both after reprocessing and after loading from pkl
    if manual_filter:
        print("\nstarting manual patch filtering...")
        selection_path = os.path.join(RESULTS_FOLDER, f"manual_selected_indices_df{DOWNSAMPLE_FACTOR}.pkl")
        selected_indices = full_dataset.manual_patch_filter(save_selected_idx_path=selection_path)
        if selected_indices:
            full_dataset.filter_by_selected_indices(selected_indices)
        else:
            print("warning: no patch selected; keeping all patches")

    # split the dataset (if no indices yet)
    if not full_dataset.train_indices:
        full_dataset._split_data()
    else:
        print("using existing split indices (from the loaded data or the filtering step)")

    # save the filtered / final dataset
    if data_save_path:
        print(f"saving the processed dataset to {data_save_path}")
        full_dataset.save_processed_data(data_save_path)
    
    # get the dataset splits
    train_dataset = full_dataset.get_train_dataset()
    val_dataset = full_dataset.get_val_dataset()
    test_dataset = full_dataset.get_test_dataset()
    
    print(f"dataset split: train {len(train_dataset)}, val {len(val_dataset)}, test {len(test_dataset)}")
    
    # save sample patches
    
    # create the DataLoader
    collate_fn = batch_norm_collate if full_dataset.norm_strategy == 'batch' else (
        log_batch_norm_collate if full_dataset.norm_strategy == 'log+batch' else None)

    # unify kwargs to avoid passing prefetch_factor when workers=0 (which errors/hangs)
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

    # print the effective config
    print(f"DataLoader settings: workers={NUM_WORKERS}, pin_memory={PIN_MEMORY}, "
          f"timeout={TIMEOUT}, persistent_workers={PERSISTENT}, "
          f"prefetch_factor={(PREFETCH if PREFETCH is not None else 'N/A')}")

    if NUM_WORKERS > 0 or args.memmap_dataset:
        from data_utils.memmap_pairs_dataset import MemmapPairsDataset

        def _memmap_meta(store, name: str):
            # prefer the meta saved by the dataset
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
                print(f"{name} is not a memmap-wrapped object; falling back to num_workers=0")
                return None
            return (store.filename, store.dtype, store.shape)

        lr_meta = _memmap_meta(full_dataset.lr_patches, "lr_patches")
        hr_meta = _memmap_meta(full_dataset.hr_patches, "hr_patches")

        if lr_meta is None or hr_meta is None:
            # fall back to single-process + the original Subset dataset
            NUM_WORKERS = 0
            base_kwargs['num_workers'] = 0
            base_kwargs['timeout'] = 0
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

            # RealVal (in-training PSNR-based model selection, the paper's protocol) needs the
            # FULL patch_source_info and the global reference m/z on the eval dataset. The memory-
            # mapped MemmapPairsDataset does not carry them, so attach them from the full dataset.
            # Without this, RealVal is skipped and best-model/early-stop fall back to patch-space
            # MAE, which plateaus almost immediately (the bicubic-residual dominates it) and stops
            # training ~26x too early (badly under-trained, e.g. SSIM collapses).
            _psi = getattr(full_dataset, 'patch_source_info', None)
            _ref = getattr(full_dataset, 'global_reference_mzs', None)
            for _ds in (train_dataset, val_dataset, test_dataset):
                _ds.patch_source_info = _psi
                _ds.global_reference_mzs = _ref
            print(f"[RealVal-fix] attached patch_source_info (n={0 if _psi is None else len(_psi)}) "
                  f"and global_reference_mzs (n={0 if _ref is None else len(_ref)}) to the memmap datasets")
            if NUM_WORKERS == 0:
                print("[DataLoader] original memmap dataset retained with single-process loading")

    # actually create the DataLoader here (otherwise train_dataloader is undefined)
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

    # set up the model
    model = setup_model_and_training()
    
    # load the pretrained model
    if PRETRAINED_MODEL_PATH_LOCAL:
        try:
            # capture the return value to get the config
            model, num_matched, num_mismatched, loaded_config = load_model_with_mismatch_handler(
                model,
                PRETRAINED_MODEL_PATH_LOCAL,
                DEVICE,
                allowed_prefixes=(['latent_autoencoder.'] if (USE_DIFFUSION and load_ae_only) else None)
            )
            print(f"loaded model weights: {num_matched} matched layers, {num_mismatched} mismatched layers")

            # pixel residual switch: if the old model had no residual but the new config enables it, reset final_head to near-zero
            # avoids the catastrophic initial prediction lr_up + old_full_HR_output ~ 2xHR
            from config import USE_PIXEL_RESIDUAL
            if bool(USE_PIXEL_RESIDUAL):
                _was_residual = loaded_config.get('use_pixel_residual', False)
                if not _was_residual:
                    _reset_done = False
                    # old model no residual -> new model residual on -> must reinit final_head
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
                        print("[residual switch] reset final_head weights to zero (old model -> residual model)")
                        print("  └─ initial output = lr_up + 0 = bicubic; fine-tuning gradually learns the high-frequency residual")

                    # non-diffusion path (e.g. SwinIR): zero the reconstruction head to avoid a baseline offset after switching
                    if (not _reset_done) and hasattr(model, 'zero_init_reconstruction_head'):
                        model.zero_init_reconstruction_head()
                        _reset_done = True
                        print("[residual switch] reset the SwinIR reconstruction head to zero (old model -> residual model)")
                        print("  └─ initial output = bilinear(LR) + 0; fine-tuning gradually learns the high-frequency residual")

            # if resuming, try to read the epoch
            if args.resume and RESUME_METADATA.get('saved_epoch') is not None:
                print(
                    f"[Resume] Loaded checkpoint metadata from epoch {RESUME_METADATA['saved_epoch']} "
                    f"-> next epoch {START_EPOCH}"
                )

        except Exception as e:
            print(f"error loading the model: {e}")
            if args.resume:
                print("resume failed; exiting")
                exit(1)
    else:
        # from scratch + USE_PIXEL_RESIDUAL=True: zero-init final_head
        # rationale: initial out_res=0 -> initial output = lr_up + 0 = bicubic
        # so initial SSIM ~ 0.85 (vs ~0.5 from random init), much faster convergence
        # same zero_module convention as ControlNet / ADM / SD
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
                print("[from scratch] zero-initialized final_head weights")
                print("  └─ initial output = lr_up + 0 = bicubic; the model only learns the high-frequency residual")
                print("  └─ expected initial SSIM ~ 0.85 (vs ~0.5 from random init)")
        elif bool(USE_PIXEL_RESIDUAL) and (not USE_DIFFUSION) and hasattr(model, 'zero_init_reconstruction_head'):
            model.zero_init_reconstruction_head()
            print("[from scratch] reconstruction-head init done (see the model message above)")

    # train the model
    # weight_decay=1e-2: strong regularization; Dropout is controlled by config.DROPOUT_RATE (eval() disables it at inference)
    if USE_DIFFUSION and hasattr(model, 'configure_latent_training_phase'):
        try:
            model.configure_latent_training_phase(LATENT_TRAINING_PHASE)
            print(f"latent training phase: {LATENT_TRAINING_PHASE}")
        except Exception as e:
            print(f"failed to set the latent training phase; falling back to joint: {e}")
            model.configure_latent_training_phase('joint')

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=1e-2)
    
    # if resuming and the checkpoint has optimizer state, load it here (optional)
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
                            # load_state_dict would overwrite config.LEARNING_RATE with the old LR
                            # from the checkpoint; force-sync to the current config value here,
                            # so editing the LR in config takes effect immediately on --resume.
                            # keep the other optimizer state (momentum / exp_avg / exp_avg_sq).
                            # ============================================================
                            try:
                                _ckpt_lr_list = [pg.get('lr', None) for pg in optimizer.param_groups]
                                for _pg in optimizer.param_groups:
                                    _pg['lr'] = float(LEARNING_RATE)
                                    # initial_lr is used by some schedulers (e.g. CosineAnnealingLR)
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
    # [GAN mode] build the discriminator + D optimizer (only with --gan)
    # ============================================================
    discriminator = None
    optimizer_D = None
    if args.gan:
        from config import (
            GAN_DISCRIMINATOR_BASE_CHANNELS,
            G_LEARNING_RATE, D_LEARNING_RATE,
            GAN_ADAM_BETA1, GAN_ADAM_BETA2,
        )
        print("\n===== GAN adversarial training enabled =====")
        if USE_DIFFUSION:
            raise RuntimeError("GAN mode is incompatible with the diffusion model; disable USE_DIFFUSION or drop --gan")

        # 1. build the discriminator (input channels match HR: MSI is 1 channel)
        discriminator = build_discriminator(
            in_channels=1,
            base_channels=GAN_DISCRIMINATOR_BASE_CHANNELS,
            use_log1p_norm=True,
        ).to(DEVICE)
        n_D = sum(p.numel() for p in discriminator.parameters())
        print(f"discriminator built: {n_D:,} parameters")

        # 2. optional: restore D weights
        if args.gan_resume_d is not None and os.path.exists(args.gan_resume_d):
            try:
                d_ckpt = torch.load(args.gan_resume_d, map_location=DEVICE, weights_only=False)
                if isinstance(d_ckpt, dict) and 'state_dict' in d_ckpt:
                    discriminator.load_state_dict(d_ckpt['state_dict'], strict=False)
                else:
                    discriminator.load_state_dict(d_ckpt, strict=False)
                print(f"D weights restored from {args.gan_resume_d}")
            except Exception as e:
                print(f"failed to restore D weights: {e}")

        # 3. override the G optimizer LR (GAN-specific LR + Adam beta(0.5, 0.999))
        #    note: if --resume restored optimizer state, the G optimizer is rebuilt and the state cleared below
        trainable_G = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.Adam(
            trainable_G, lr=G_LEARNING_RATE,
            betas=(GAN_ADAM_BETA1, GAN_ADAM_BETA2),
        )
        print(f"G optimizer rebuilt (Adam, lr={G_LEARNING_RATE}, "
              f"betas=({GAN_ADAM_BETA1}, {GAN_ADAM_BETA2}))")
        print("  └─ note: if you used --resume, the G optimizer state was reset by GAN mode.")
        print("  └─ only the model weights are warm-started from the v4 checkpoint.")

        # 4. D optimizer
        optimizer_D = optim.Adam(
            [p for p in discriminator.parameters() if p.requires_grad],
            lr=D_LEARNING_RATE,
            betas=(GAN_ADAM_BETA1, GAN_ADAM_BETA2),
        )
        print(f"D optimizer created (Adam, lr={D_LEARNING_RATE})")
        print("===============================\n")

    # ============================================================
    # redirect stdout/stderr to a log file before training starts
    # reason: the VSCode Electron renderer has a ~2-4 GB V8 heap limit,
    #       and long runs still hit OOM in xterm.js / the extension host.
    # approach: stop writing to the terminal entirely; send all output to a log file.
    #       open the log file in a VSCode editor tab to watch progress live.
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
            # last terminal message: where the log is
            print(f"\n[redirect] all training output goes to the log file:\n  {_training_log_path}")
            print("  └─ open it in VSCode to watch live (it auto-refreshes on change)")
            print("  └─ no terminal output during training (to avoid VSCode OOM)\n")
            sys.stdout.flush()
            # save the original stdout/stderr to restore after training
            _orig_stdout = sys.stdout
            _orig_stderr = sys.stderr
            sys.stdout = _training_log_file
            sys.stderr = _training_log_file
        except Exception as _e:
            print(f"[warning] could not create the log file {_training_log_path}: {_e}")
            print("  └─ continuing with terminal output (risk of VSCode OOM)")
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
                # pass None if the old checkpoint doesn't have it
                resume_train_metrics_history=None,
                resume_val_metrics_history=None
            )
        elif args.gan:
            # ============================================================
            # GAN adversarial training (U-Net PatchGAN + hinge loss)
            # goal: break the regression-to-the-mean blur and recover high-frequency texture
            # strongly recommended with --resume <v4_best.pth> for warm-start
            # ============================================================
            train_losses, val_losses, test_losses, train_metrics_hist, val_metrics_hist = train_gan(
                model, discriminator,
                train_dataloader, val_dataloader,
                optimizer_G=optimizer, optimizer_D=optimizer_D,
                num_epochs=NUM_EPOCHS, device=DEVICE, test_dataloader=test_dataloader,
                no_perceptual=NO_PERCEPTUAL, light_perceptual=LIGHT_PERCEPTUAL,
                use_amp=USE_AMP,
                scaler_G=scaler, scaler_D=None,       # D creates its own scaler internally
                debug=args.debug,
                start_epoch=START_EPOCH,
                # note: GAN mode rebuilds the optimizer and does not reuse the old scheduler/scaler state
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
        print(f"error during training: {e}")
        import traceback
        traceback.print_exc()
        # clean up on error too (unless the user asked to keep files)
        if not args.keep_memmap:
            try:
                # explicitly drop references to free file handles
                if 'train_dataloader' in locals(): del train_dataloader
                if 'val_dataloader' in locals(): del val_dataloader
                if 'full_dataset' in locals(): del full_dataset
                gc.collect()  # force garbage collection

                # the objects are already deleted, so deleting the files is more likely to succeed now
                import tempfile, glob, shutil
                tmp = tempfile.gettempdir()
                for p in glob.glob(os.path.join(tmp, 'msi_memmap_*')):
                    try:
                        shutil.rmtree(p)
                        print(f"[fallback cleanup] deleted {p}")
                    except Exception as e2:
                        print(f"[fallback cleanup] failed to delete {p}: {e2}")
            except Exception as ee:
                print(f"[cleanup] failed: {ee}")
        raise
    else:
        pass
    finally:
        # restore stdout/stderr (if it was redirected)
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
                print(f"\n[redirect] training output saved to: {_training_log_path}")
            except Exception:
                pass
    
    # save the model and results
    save_and_suggest_next_stage(model, train_losses, val_losses, test_losses, full_dataset=full_dataset)
    
    # plot the loss curve
    loss_plot_path = os.path.join(RESULTS_FOLDER, f"training_loss_curves_x{CURRENT_STAGE}.png")
    plot_loss_curves(
        train_losses, val_losses, test_losses, loss_plot_path,
        train_metrics_history=train_metrics_hist,
        val_metrics_history=val_metrics_hist
    )
    
    # save training parameters (including loss params)
    save_training_parameters(
        full_dataset=full_dataset, model=model,
        train_losses=train_losses, val_losses=val_losses,
        test_losses=test_losses,
        loss_type=LOSS_TYPE, use_mask=USE_MASK, mask_threshold=MASK_THRESHOLD,
        no_perceptual=NO_PERCEPTUAL, light_perceptual=LIGHT_PERCEPTUAL, use_amp=USE_AMP,
        lambda_grad=None, lambda_fft=None, lambda_tv=None
    )

    # move the normal-path cleanup to the very end and force-release memory handles
    if not args.keep_memmap:
        print("running final cleanup...")
        try:
            # 1. try the dataset's own cleanup method (if not yet destroyed)
            if 'full_dataset' in locals() and hasattr(full_dataset, 'cleanup_memmap'):
                full_dataset.cleanup_memmap()
            
            # 2. force-destroy objects to release Windows file locks
            if 'train_dataloader' in locals(): del train_dataloader
            if 'val_dataloader' in locals(): del val_dataloader
            if 'full_dataset' in locals(): del full_dataset
            
            # 3. force GC so __del__ runs and handles are closed
            gc.collect() 
            
            # 4. re-check and clean leftover folders (in case __del__ missed some)
            import tempfile, glob, shutil
            tmp = tempfile.gettempdir()
            # wait a moment for the OS to release locks
            time.sleep(0.5) 
            for p in glob.glob(os.path.join(tmp, 'msi_memmap_*')):
                try:
                    shutil.rmtree(p)
                    print(f"[final cleanup] removed leftover directory: {p}")
                except OSError:
                    # ignore if still locked or owned by another process
                    pass
        except Exception as e:
                    print(f"[final cleanup] non-critical error during cleanup: {e}")

    print("--- script finished ---")

if __name__ == '__main__':
    main()
