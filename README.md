# Deep Super-Resolution for Mass Spectrometry Imaging

A systematic benchmark of deep super-resolution (SR) methods for **single-modality**
mass spectrometry imaging (MSI), and the code for the paper
*"Simple Regression Outperforms Generative Diffusion: A Systematic Benchmark of Deep
Super-Resolution for Mass Spectrometry Imaging."*

The benchmark trains and evaluates seven representative SR approaches for 4× MSI
reconstruction under one identical pipeline. A simple regression model —
**SwinIR with a plain Charbonnier loss and a parameter-free pixel-space residual
connection** — gives the highest quantitative fidelity, outperforming convolutional,
diffusion-based (BBDM, LDM), and multimodal (MOSR) baselines.

## Methods benchmarked

| Family | Methods |
|---|---|
| Interpolation | bilinear, bicubic |
| Convolutional | U-Net |
| Transformer | **SwinIR (ours)** |
| Diffusion | BBDM, LDM |
| GAN backbone | MOSR (RRDBNet, applied single-modally) |

(ResShift is additionally provided as an optional baseline.)

## Installation

```bash
pip install torch numpy scipy scikit-image matplotlib tqdm pyimzml opencv-python lpips
```

Tested with Python 3.10+ and PyTorch on a single NVIDIA RTX 4090 (BF16).

## Project structure

```
.
├── main.py                     # Training entry point
├── config.py                   # All configuration (paths, model, training)
├── training.py                 # Training / fine-tuning loop
├── losses.py                   # Charbonnier and auxiliary losses
├── evaluate_model.py           # Model evaluation utilities
├── apply_superres_unet.py      # Apply a trained model + Top-50 evaluation pipeline
├── bilinear_baseline.py        # Interpolation baselines (bilinear / bicubic)
├── progressive_train.py        # Progressive 2x->4x warm-start experiment
├── ae_only_recon_check.py      # Autoencoder reconstruction check (for LDM)
├── apply_resshift_msi.py       # ResShift baseline wrapper (optional)
├── apply_with_real_lrhr.py     # Real adjacent-section / self-downsample evaluation
├── register_msi.py             # Shared affine registration for real adjacent sections
├── draw_channel_metrics_from_csv.py
├── download_metaspace.ipynb    # Download public MSI datasets from METASPACE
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

## Data

Public training data are 70 high-resolution MSI datasets in imzML format from
[METASPACE](https://metaspace2020.eu) (see `download_metaspace.ipynb`). Low-resolution
inputs are synthesized retrospectively by Gaussian-PSF blur followed by 4× bicubic
downsampling. Data files (`*.imzML`, `*.npy`, …) and model weights (`*.pth`) are **not**
tracked in git; configure their locations in `config.py`.

## Usage

### 1. Configure

Edit `config.py` to set your data paths and the run configuration:

```python
IMZML_FOLDER      = "path/to/imzML/folder"
DOWNSAMPLE_FACTOR = 4          # super-resolution factor
DOWNSAMPLE_METHOD = "psf"      # PSF + bicubic degradation
PATCH_SIZE_LR     = 64         # HR patch = 4 x 64 = 256
```

### 2. Train

```bash
python main.py
```

SwinIR is trained for 300 epochs at learning rate 1e-4, then fine-tuned for 100 epochs
at 1e-5, with a single Charbonnier loss and the parameter-free pixel-space residual
connection.

### 3. Evaluate / apply

```bash
# Apply a trained model to an image and compute Top-50 metrics (PSNR / SSIM / PCC / LPIPS)
python apply_superres_unet.py --help

# Real-data evaluation (controlled self-downsampling or adjacent-section comparison)
python apply_with_real_lrhr.py --model swinir --self_downsample ...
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
