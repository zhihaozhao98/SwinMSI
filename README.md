# SwinMSI: Single-Modality Super-Resolution for Accelerating Mass Spectrometry Imaging

**SwinMSI** reconstructs a full high-resolution MSI dataset (all m/z channels) from a
single fast, low-resolution acquisition — using only the MSI data itself, with **no
auxiliary optical modality or external pretraining corpus** — so that high spatial
resolution can be traded for far shorter acquisition time.

This repository is the code for the paper
_"SwinMSI: Single-Modality Super-Resolution for Accelerating Mass Spectrometry Imaging,"_
a systematic benchmark of deep super-resolution (SR) methods for single-modality MSI.
It trains and evaluates seven representative SR approaches for 4× reconstruction under
one identical pipeline. A simple regression model — **SwinMSI (a SwinIR backbone) with a
plain Charbonnier loss and a parameter-free pixel-space residual connection** — gives the
highest quantitative fidelity, outperforming convolutional (U-Net), diffusion-based
(BBDM, LDM), and transfer-learning (MOSR) baselines.

> **Quickstart:** run ×4 super-resolution in your browser with the
> [Colab notebook](https://colab.research.google.com/github/ZZh-CSU/MSI-Super-Resolution-Reconstruction/blob/main/examples/quickstart_colab.ipynb)
> (`examples/quickstart_colab.ipynb`) — it downloads a sample DESI imzML and a trained
> checkpoint and reconstructs one acquisition.

## Methods benchmarked

| Family            | Methods                                                |
| ----------------- | ------------------------------------------------------ |
| Interpolation     | bilinear, bicubic                                      |
| Convolutional     | U-Net                                                  |
| Transformer       | **SwinMSI (ours)** — SwinIR backbone                    |
| Diffusion         | BBDM, LDM                                              |
| Transfer learning | MOSR (ESRGAN/RRDBNet backbone, applied single-modally) |

## Installation

The environment is managed with [**uv**](https://docs.astral.sh/uv/). `pyproject.toml`
declares the dependencies and `uv.lock` pins the exact resolved versions, so the
environment is fully reproducible.

**1. Install uv** (once, any shell):

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows PowerShell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
# or, in any Python:  pip install uv
```

**2. Create the environment and install the packages** (from the repository root):

```bash
git clone https://github.com/ZZh-CSU/MSI-Super-Resolution-Reconstruction.git
cd MSI-Super-Resolution-Reconstruction
uv sync                    # creates .venv and installs the locked dependencies
uv sync --extra metrics    # optional: also install lpips / pyiqa for the LPIPS metric
```

`uv sync` reads `uv.lock` and reproduces the exact environment (no manual `pip install`
needed). `pyproject.toml` pulls the CUDA 12.1 build of torch/torchvision from the official
PyTorch index; for a different CUDA version (or CPU-only) edit the index URL under
`[[tool.uv.index]]` and re-run `uv sync`.

**3. Verify the environment runs — one pass, no data or weights required:**

```bash
uv run python examples/smoke_test.py
```

Expected output (device/version vary):

```text
device            : cuda
torch             : 2.5.1+cu121
SwinMSI parameters: 11.9 M
input  (LR) shape : (1, 1, 64, 64)
output (SR) shape : (1, 1, 256, 256)
OK: environment and model run correctly (4x super-resolution).
```

Run any other command inside the environment by prefixing it with `uv run`, e.g.
`uv run python train/main.py`.

<details>
<summary>Alternative: install with pip</summary>

```bash
# Python 3.10+; install the CUDA build of torch matching your GPU (see pytorch.org)
pip install -r requirements.txt
```

</details>

Tested with Python 3.12 and PyTorch 2.5.1 (CUDA 12.1) on a single NVIDIA RTX 4090 (BF16).
`lpips` / `pyiqa` are optional (imported only when the LPIPS metric is computed).

## Repository structure

```
.
├── config.py                   # All configuration (paths, model, training)
├── pyproject.toml              # uv / PEP 621 project + dependencies
├── requirements.txt            # Python dependencies (pip)
├── global_norm_params.json     # Saved global normalization parameters
├── examples/
│   ├── smoke_test.py           # Environment check: build model + 4× forward pass
│   └── quickstart_colab.ipynb  # One-click ×4 SR demo (auto-downloads data + weights)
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
│   ├── cardinal_to_python_peakpick.py # Pure-Python peak picking (R/Cardinal-free)
│   ├── register_ecc.py         # Shared-affine ECC registration for real adjacent sections (Method S1; used for the results)
│   ├── register_msi.py         # Alternative MI affine + optional B-spline (exploratory; NOT used for the reported results)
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

The self-acquired DESI-MSI datasets (rat brain, kidney, and testis; 200 µm and 50 µm
imzML) are released on Hugging Face:
[huggingface.co/datasets/Jack4688/MSI-SuperRes-DESI](https://huggingface.co/datasets/Jack4688/MSI-SuperRes-DESI)
(CC-BY-4.0). The trained model weights (SwinMSI, U-Net, BBDM, and LDM) are available on
Hugging Face:
[huggingface.co/Jack4688/SwinMSI-weights](https://huggingface.co/Jack4688/SwinMSI-weights)
(CC-BY-4.0).

Large binaries — data files (`*.imzML`, `*.npy`, …) and trained model weights
(`*.pth`) — are **not** tracked in git. Configure the data locations in `config.py`
(or via the `MSI_IMZML_FOLDER` / `MSI_BASE_FOLDER` / `MSI_REF_MZ_FILE` environment
variables).

## Usage

### 0. Peak-pick imzML without R (optional)

The MSI matrices were peak-picked with the R package Cardinal, but the identical pipeline
(MAD peak picking at SNR = 3, 0.1-Da alignment, ≥ 0.3 % occurrence filtering, and TIC
normalization) is reproduced in pure Python — **no R installation required**:

```bash
python preprocess/cardinal_to_python_peakpick.py INPUT.imzML --outdir OUT
```

This writes `<name>_matrix.npy`, `<name>_mz.txt`, and `<name>_metadata.csv` in the exact
format the training/evaluation code expects (`USE_R_PROCESSED_DATA = True` in `config.py`).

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

SwinMSI is trained for 300 epochs at learning rate 1e-4, then fine-tuned for 100 epochs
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
