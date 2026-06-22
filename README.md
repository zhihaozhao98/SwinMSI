# Deep Super-Resolution for Mass Spectrometry Imaging

A systematic benchmark of deep super-resolution (SR) methods for **single-modality**
mass spectrometry imaging (MSI), and the code for the paper
_"Super-Resolution for Accelerating Single-Modality Mass Spectrometry Imaging."_

The benchmark trains and evaluates seven representative SR approaches for 4× MSI
reconstruction under one identical pipeline. A simple regression model —
**SwinIR with a plain Charbonnier loss and a parameter-free pixel-space residual
connection** — gives the highest quantitative fidelity, outperforming convolutional,
diffusion-based (BBDM, LDM), and transfer-learning (MOSR) baselines.

## Methods benchmarked

| Family            | Methods                                                |
| ----------------- | ------------------------------------------------------ |
| Interpolation     | bilinear, bicubic                                      |
| Convolutional     | U-Net                                                  |
| Transformer       | **SwinIR (ours)**                                      |
| Diffusion         | BBDM, LDM                                              |
| Transfer learning | MOSR (ESRGAN/RRDBNet backbone, applied single-modally) |

## Installation

```bash
# Python 3.10+; install the CUDA build of torch matching your GPU (see pytorch.org)
pip install -r requirements.txt
```

Tested with Python 3.10 and PyTorch (CUDA 12.8) on a single NVIDIA RTX 4090 (BF16).
`lpips` / `pyiqa` are optional (imported only when the LPIPS metric is computed).

## Repository structure

```
.
├── config.py                   # All configuration (paths, model, training)
├── requirements.txt            # Python dependencies
├── global_norm_params.json     # Saved global normalization parameters
├── train/
│   ├── main.py                 # Training entry point
│   ├── training.py             # Training / fine-tuning loop
│   ├── losses.py               # Charbonnier and auxiliary losses
│   └── progressive_train.py    # Progressive 2x->4x warm-start experiment
├── evaluation/
│   ├── apply_superres_unet.py  # Apply a trained model + Top-50 evaluation pipeline
│   ├── apply_with_real_lrhr.py # Real adjacent-section / self-downsample evaluation
│   ├── evaluate_model.py       # Model evaluation utilities
│   ├── bilinear_baseline.py    # Interpolation baselines (bilinear / bicubic)
│   ├── ae_only_recon_check.py  # Autoencoder reconstruction check (for LDM)
│   └── draw_channel_metrics_from_csv.py
├── preprocess/
│   ├── register_msi.py         # Shared affine registration for real adjacent sections
│   ├── _diag_imzml.py          # imzML diagnostics
│   └── download_metaspace.ipynb # Download public MSI datasets from METASPACE
├── models/
│   ├── swinir.py               # SwinIR backbone (final model)
│   ├── unet.py                 # U-Net baseline
│   ├── diffusion.py            # BBDM / LDM diffusion models
│   ├── attention.py            # Attention modules
│   └── discriminator.py        # GAN discriminator
└── data_utils/
    ├── dataset.py              # Dataset / patch pipeline
    ├── imzml_processing.py     # imzML loading and ion-image reconstruction
    ├── memmap_pairs_dataset.py # Memory-mapped LR/HR pair dataset
    └── patch_operations.py     # Patch extraction utilities
```

Scripts in `train/`, `evaluation/`, and `preprocess/` add the repository root to
`sys.path` automatically, so they can be run directly (e.g. `python train/main.py`)
from anywhere in the project.

## Data and model weights

Public training data are 70 high-resolution MSI datasets in imzML format from
[METASPACE](https://metaspace2020.eu) (see `preprocess/download_metaspace.ipynb`).
Low-resolution inputs are synthesized retrospectively by Gaussian point-spread-function
blur followed by 4× bicubic downsampling.

Large binaries — data files (`*.imzML`, `*.npy`, …) and trained model weights
(`*.pth`) — are **not** tracked in git. Configure the data locations in `config.py`
(or via the `MSI_IMZML_FOLDER` / `MSI_BASE_FOLDER` / `MSI_REF_MZ_FILE` environment
variables). Trained model weights are available from the corresponding author upon reasonable request.

## Usage

### 1. Configure

Edit the paths at the top of `config.py` (or set the `MSI_*` environment variables):

```python
IMZML_FOLDER      = "path/to/imzML/folder"
DOWNSAMPLE_FACTOR = 4          # super-resolution factor
DOWNSAMPLE_METHOD = "psf"      # PSF + bicubic degradation
PATCH_SIZE_LR     = 64         # HR patch = 4 x 64 = 256
```

### 2. Train

```bash
python train/main.py
```

SwinIR is trained for 300 epochs at learning rate 1e-4, then fine-tuned for 100 epochs
at 1e-5, with a single Charbonnier loss and the parameter-free pixel-space residual
connection.

### 3. Evaluate / apply

```bash
# Apply a trained model to an image and compute Top-50 metrics (PSNR / SSIM / PCC / LPIPS)
python evaluation/apply_superres_unet.py --help

# Real-data evaluation (controlled self-downsampling or adjacent-section comparison)
python evaluation/apply_with_real_lrhr.py --model swinir --self_downsample ...
```

## Evaluation protocol

Because an MSI dataset contains thousands of m/z channels of widely varying quality,
all methods are compared under a **Top-50 protocol**: channels are ranked by
`total intensity × largest-connected-component fraction`, and the 50 highest-scoring
(strong, spatially coherent) channels are evaluated with per-image 99th-percentile
normalization. Reported metrics are PSNR, SSIM, Pearson correlation (PCC), and LPIPS.

## Citation

If you use this code, please cite our paper (full citation to be added upon publication).

## License

MIT License — see [LICENSE](LICENSE).
