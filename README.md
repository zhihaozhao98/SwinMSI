# SwinMSI: A Hierarchical Transformer Trained from Scratch for Rapid and High-Fidelity Super-Resolution of Mass Spectrometry Imaging without External Priors

**SwinMSI** reconstructs a full high-resolution MSI dataset (all m/z channels) from a
single fast, low-resolution acquisition, so that high spatial resolution can be traded
for far shorter acquisition time. It uses a Swin-Transformer (window-attention) backbone
whose shifted-window self-attention exploits the **long-range self-similarity** of MSI ion
images — the recurrent anatomical structures (cortical layers, cerebellar folia,
white-matter tracts) — to recover fine detail that convolutional networks miss. The model
operates on the MSI data alone, so no co-registered optical modality is required.

<p align="center">
  <img src="docs/figure1_architecture.png" alt="SwinMSI architecture" width="100%">
</p>

<p align="center"><em>SwinMSI ×4 super-resolution: shallow feature extraction, deep feature
extraction by six stacked residual Swin Transformer blocks (RSTB), and a pixel-shuffle
reconstruction head, with a parameter-free pixel-space residual connection to the
bicubic-upsampled input.</em></p>

This repository is the code for the paper
_"SwinMSI: A Hierarchical Transformer Trained from Scratch for Rapid and High-Fidelity
Super-Resolution of Mass Spectrometry Imaging without External Priors,"_ a systematic
benchmark of deep super-resolution (SR) methods for single-modality MSI.
It trains and evaluates SwinMSI against six representative SR baselines for 4× reconstruction
under one identical pipeline. A simple regression model — **SwinMSI (a SwinIR backbone) with a
plain Charbonnier loss and a parameter-free pixel-space residual connection** — gives the
highest quantitative fidelity, outperforming convolutional (U-Net), diffusion-based
(BBDM, LDM), and transfer-learning (MOSR) baselines.

## Use SwinMSI on your own data

No programming is needed. The **[user guide](docs/USER_GUIDE.md)** explains every step for MSI
researchers, including how to prepare the data, how to test SwinMSI on your type of tissue, and
what to do if something goes wrong.

- **In the web browser (nothing to install):** open the Colab notebook
  **[SwinMSI on your own data](https://colab.research.google.com/github/zhihaozhao98/SwinMSI/blob/main/examples/SwinMSI_on_your_own_data.ipynb)**
  and click through its four steps.
- **On Windows:** [download](https://github.com/zhihaozhao98/SwinMSI/archive/refs/heads/main.zip) and
  extract SwinMSI, then drag your `.imzML` file onto **`SwinMSI.bat`**.
- **On any system, with one command** (after installing [uv](https://docs.astral.sh/uv/)):

  ```bash
  uv run swinmsi_sr.py mydata.imzML
  ```

SwinMSI finds the main ions in the file, reconstructs their images on a 4× finer grid, and saves
them as pictures and as a new imzML dataset. It runs with or without a graphics card. A small
example dataset is in `examples/demo`.

The notebook [`examples/quickstart_colab.ipynb`](https://colab.research.google.com/github/zhihaozhao98/SwinMSI/blob/main/examples/quickstart_colab.ipynb)
reproduces the demonstration of the paper: it downloads a real 50 µm DESI acquisition, simulates
the low-resolution input, and shows the input, the SwinMSI result, and the measurement side by side.

The rest of this page describes how to reproduce the benchmark and train the models.

## Methods benchmarked

| Family            | Methods                                                |
| ----------------- | ------------------------------------------------------ |
| Interpolation     | bilinear, bicubic                                      |
| Convolutional     | U-Net                                                  |
| Transformer       | **SwinMSI (ours)** — SwinIR backbone                    |
| Diffusion         | BBDM, LDM                                              |
| Transfer learning | MOSR (ESRGAN/RRDBNet backbone, applied single-modally) |

## Installation

This installs the full environment of the paper, for training and evaluation. (To apply SwinMSI to
your own data, see [above](#use-swinmsi-on-your-own-data) instead.)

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
git clone https://github.com/zhihaozhao98/SwinMSI.git
cd SwinMSI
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

The environment uses Python 3.11 or 3.12 and PyTorch 2.5.1 (CUDA 12.1); the paper's results were
obtained on a single NVIDIA RTX 4090 (BF16). uv downloads a suitable Python if none is installed.
`lpips` / `pyiqa` are optional (imported only when the LPIPS metric is computed).

## Repository structure

```
.
├── swinmsi_sr.py               # Apply SwinMSI to your own imzML data (one command)
├── SwinMSI.bat                 # The same for Windows, by drag and drop
├── docs/USER_GUIDE.md          # Step-by-step guide for MSI researchers
├── config.py                   # All configuration (paths, model, training)
├── pyproject.toml              # uv / PEP 621 project + dependencies
├── global_norm_params.json     # Saved global normalization parameters
├── examples/
│   ├── smoke_test.py           # Environment check: build model + 4× forward pass
│   ├── SwinMSI_on_your_own_data.ipynb  # Colab notebook for your own data
│   ├── quickstart_colab.ipynb  # Demonstration of the paper (auto-downloads data + weights)
│   └── demo/                   # Small example dataset (rat brain, DESI, 200 µm)
├── train/
│   ├── main.py                 # Training entry point
│   ├── training.py             # Training / fine-tuning loop
│   ├── losses.py               # Charbonnier and auxiliary losses
│   └── progressive_train.py    # Progressive 2x->4x warm-start experiment
├── evaluation/
│   ├── apply_superres_unet.py  # Apply a trained model + Top-50 evaluation pipeline
│   ├── apply_with_real_lrhr.py # Real adjacent-section / self-downsample evaluation
│   ├── feature_agreement.py    # Feature-by-feature agreement with the HR image (Table 3)
│   ├── evaluate_model.py       # Model evaluation utilities
│   ├── bilinear_baseline.py    # Interpolation baselines (bilinear / bicubic)
│   ├── ae_only_recon_check.py  # Autoencoder reconstruction check (for LDM)
│   └── draw_channel_metrics_from_csv.py
├── preprocess/
│   ├── download_metaspace.ipynb # Download the public corpus and build the training pairs
│   ├── cardinal_to_python_peakpick.py # Pure-Python peak picking (Cardinal-equivalent)
│   ├── make_lr_pairs.py        # Synthesize the LR training pairs (PSF sigma=1 + bicubic /4)
│   ├── register_ecc.py         # Shared-affine ECC registration for real adjacent sections (Method S1; used for the results)
│   ├── register_msi.py         # Alternative MI affine + optional B-spline (exploratory; NOT used for the reported results)
│   └── _diag_imzml.py          # imzML diagnostics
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
[METASPACE](https://metaspace2020.eu) (58 rodent-brain and 12 kidney sections). They
can be browsed and downloaded from the METASPACE website, or queried programmatically with
the [`metaspace2020`](https://pypi.org/project/metaspace2020/) Python client. Low-resolution
inputs are synthesized retrospectively by Gaussian point-spread-function blur followed by
4× bicubic downsampling.

The self-acquired DESI-MSI datasets (rat brain, kidney, and testis, 200 µm and 50 µm
imzML; and the rats after middle cerebral artery occlusion with their controls as HDI peak
lists) are released on Hugging Face:
[huggingface.co/datasets/ZhihaoZhao/MSI-SuperRes-DESI](https://huggingface.co/datasets/ZhihaoZhao/MSI-SuperRes-DESI)
(CC-BY-4.0). The trained model weights (SwinMSI, U-Net, BBDM, LDM, and the brain-only
SwinMSI and U-Net models used for the kidney test) are available on Hugging Face:
[huggingface.co/ZhihaoZhao/SwinMSI-weights](https://huggingface.co/ZhihaoZhao/SwinMSI-weights)
(CC-BY-4.0).

Large binaries — data files (`*.imzML`, `*.npy`, …) and trained model weights
(`*.pth`) — are **not** tracked in git. Configure the data locations in `config.py`
(or via the `MSI_IMZML_FOLDER` / `MSI_BASE_FOLDER` / `MSI_REF_MZ_FILE` environment
variables).

## Usage

### 0. Peak-pick imzML without R (optional)

The MSI matrices published with this work were peak-picked with the R package Cardinal.
The same pipeline (per-spectrum MAD peak picking at SNR = 3, alignment onto a common m/z
axis, and occurrence filtering at 30 %) is also provided as a pure-Python equivalent —
**no R installation required**. Like the matrices used in the paper, its output is not
intensity-normalized by default; pass `--tic` to divide every pixel by its total ion current:

```bash
python preprocess/cardinal_to_python_peakpick.py INPUT.imzML --outdir OUT
```

This writes `<name>_matrix.npy`, `<name>_mz.txt`, and `<name>_metadata.csv` in the exact
format the training/evaluation code expects (`USE_R_PROCESSED_DATA = True` in `config.py`).

> **Equivalent, not identical.** This is an independent reimplementation. Cardinal matches
> each spectrum's peaks onto a reference axis with a 0.5-Da tolerance, whereas this script
> greedily bins the mean-spectrum peaks; a 0.1-Da bin reproduces the Cardinal feature count
> most closely (1,802 vs 1,902 on the benchmark image, 85 % of the Cardinal peaks matched;
> a 0.5-Da bin over-merges to 1,091). Use it to
> process **new** imzML data in a pure-Python workflow; to reproduce the published
> results exactly, use the deposited processed matrices instead.

### 0b. Build the low-resolution training pairs

`preprocess/download_metaspace.ipynb` documents the whole corpus-construction chain
(METASPACE query and download, peak picking, LR synthesis, and the dataset-level split).
The degradation step itself is a standalone script that reproduces the published LR
matrices bit for bit:

```bash
python preprocess/make_lr_pairs.py     --hr-dir  ./processed_results/data     --out-dir ./processed_results/data/downsampled-4-psf-bicubic/processed_results/data     --factor 4 --sigma 1.0
```

Each ion image is blurred with a Gaussian point-spread function (sigma = 1.0 HR pixel)
and resampled bicubically to a quarter of its linear size, which stands in for probe
broadening during fast continuous scanning. `--method mean` selects the alternative
4x4 block-average decimation instead, so the two degradations can be compared.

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

# Feature-by-feature agreement with the measured HR image (Table 3 and Method S13):
# boundaries, fine structures, FRC, segmentation (ARI), ion intensities, uncertainty
python evaluation/feature_agreement.py --hr HR.npy --weights unet_best_model-399.pth --tta
```

## Evaluation protocol

Because an MSI dataset contains thousands of m/z channels of widely varying quality,
all methods are compared under a **Top-50 protocol**: channels are ranked by
`total intensity × largest-connected-component fraction`, and the 50 highest-scoring
(strong, spatially coherent) channels are evaluated with per-image 99th-percentile
normalization. Reported metrics are PSNR, SSIM, Pearson correlation (PCC), and LPIPS.

To show which measurements benefit from super-resolution, `evaluation/feature_agreement.py`
compares the LR image, bicubic interpolation, and the reconstruction with the HR image
feature by feature: the location of fine-scale boundaries and fine structures (F1 score),
detail above the LR sampling limit (Fourier ring correlation), the agreement of a k-means
segmentation (adjusted Rand index), the intensity and contrast of fine structures, and the
share of the error found by the test-time-augmentation uncertainty map. The definitions are
given at the top of the script.

## Citation

If you use this code, please cite our paper (full citation to be added upon publication).

## License

MIT License — see [LICENSE](LICENSE).
