# --- repo-root path bootstrap (auto-added for the train/evaluation/preprocess layout) ---
import os as _os, sys as _sys
_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
# --- end bootstrap ---

import argparse
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from tkinter import filedialog, Tk

from config import (
    BASE_FOLDER,
    RESULTS_FOLDER,
    REF_MZ_FILE,
    NORM_STRATEGY,
    MSI_ZERO_MASK_THRESHOLD,
    CHANNEL_SQRT_HIGH_CLIP,
    DATASET_NOISE_FLOOR,
    NORM_HEADROOM_SCALE,
)

from apply_superres_unet import (
    load_model,
    load_reference_cube_for_evaluation,
    calculate_metrics,
)


def _normalize_channel_channel_sqrt(channel_image: np.ndarray):
    vals = channel_image[channel_image > float(MSI_ZERO_MASK_THRESHOLD)]
    if vals.size > 0:
        local_max = float(np.percentile(vals, float(CHANNEL_SQRT_HIGH_CLIP)))
    else:
        local_max = 1.0

    noise_floor = float(DATASET_NOISE_FLOOR) if DATASET_NOISE_FLOOR is not None else 1e-6
    final_linear_max = max(local_max, noise_floor)
    sqrt_max = float(np.sqrt(final_linear_max))

    x = torch.from_numpy(channel_image.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    sqrts = torch.sqrt(torch.clamp(x, min=0.0))
    v = (sqrts / (sqrt_max + 1e-8)) * float(NORM_HEADROOM_SCALE)
    x_norm = torch.clamp(v * 2.0 - 1.0, -1.0, 1.0).float()

    denorm_s_max = sqrt_max / float(NORM_HEADROOM_SCALE)
    return x_norm, denorm_s_max


def _denorm_channel_channel_sqrt(x_norm: torch.Tensor, denorm_s_max: float) -> np.ndarray:
    out01 = torch.clamp((x_norm + 1.0) * 0.5, min=0.0)
    out_sqrt = out01 * float(denorm_s_max)
    out = out_sqrt ** 2
    return out.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)


def _normalize_channel_minmax(channel_image: np.ndarray):
    x = torch.from_numpy(channel_image.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    cmin = float(x.min())
    cmax = float(x.max())
    if cmax > cmin:
        x_norm = (x - cmin) / (cmax - cmin + 1e-8)
        x_norm = torch.clamp(x_norm * 2.0 - 1.0, -1.0, 1.0)
    else:
        x_norm = torch.full_like(x, -1.0)
    return x_norm.float(), (cmin, cmax)


def _denorm_channel_minmax(x_norm: torch.Tensor, params):
    cmin, cmax = params
    out01 = (x_norm + 1.0) * 0.5
    out = out01 * (cmax - cmin) + cmin
    out = torch.clamp(out, min=0.0)
    return out.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)


def _pick_channels(hr_cube: np.ndarray, max_channels: int):
    valid = np.where(np.max(hr_cube, axis=(0, 1)) > float(MSI_ZERO_MASK_THRESHOLD))[0]
    if len(valid) == 0:
        return np.array([], dtype=np.int64)
    sums = hr_cube[:, :, valid].sum(axis=(0, 1))
    order = np.argsort(-sums)
    chosen = valid[order[: min(max_channels, len(valid))]]
    return chosen


def _save_preview(out_dir, hr_cube, rec_cube, channel_indices, n=3):
    os.makedirs(out_dir, exist_ok=True)
    n = min(n, len(channel_indices))
    for i in range(n):
        ch = int(channel_indices[i])
        gt = hr_cube[:, :, ch]
        pr = rec_cube[:, :, i]
        err = np.abs(pr - gt)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(gt, cmap="hot")
        axes[0].set_title(f"GT ch={ch}")
        axes[1].imshow(pr, cmap="hot")
        axes[1].set_title(f"AE rec ch={ch}")
        axes[2].imshow(err, cmap="magma")
        axes[2].set_title("Abs Error")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"ae_only_preview_ch_{ch}.png"), dpi=200)
        plt.close(fig)


def _first_existing(paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


def _defaults_from_project():
    default_model = _first_existing([
        os.path.join(RESULTS_FOLDER, "diffusion_superres_best_model.pth"),
        os.path.join(RESULTS_FOLDER, "diffusion_superres_ckpt_epoch_300.pth"),
    ])

    default_hr = _first_existing([
        os.path.join(BASE_FOLDER, "processed_results", "data", "2018_01_22_DESIMousebrain_coronal_matrix.npy"),
        os.path.join(BASE_FOLDER, "processed_results", "data", "2018_01_22_DESIMousebrain_coronal.imzML"),
    ])

    default_out_dir = os.path.join(RESULTS_FOLDER, "ae_only_check_best")
    return default_model, REF_MZ_FILE, default_hr, default_out_dir


def _pick_files_gui(args):
    root = Tk()
    root.withdraw()

    if not args.model:
        print("select the model checkpoint (.pth)...")
        args.model = filedialog.askopenfilename(
            title="select model checkpoint",
            filetypes=[("PyTorch model", "*.pth"), ("all files", "*.*")],
        )

    if not args.ref_mz:
        print("select the reference m/z (.npy)...")
        args.ref_mz = filedialog.askopenfilename(
            title="select reference m/z",
            filetypes=[("NumPy array", "*.npy"), ("all files", "*.*")],
        )

    if not args.hr_ref:
        print("select the HR reference file (imzML/npy/RData)...")
        args.hr_ref = filedialog.askopenfilename(
            title="select HR reference file",
            filetypes=[
                ("supported files", "*.imzML *.npy *.RData *_metadata.csv *_mz.txt"),
                ("all files", "*.*"),
            ],
        )

    if not args.out_dir:
        print("select the output directory...")
        args.out_dir = filedialog.askdirectory(title="select output directory")

    root.destroy()
    return args


def main():
    default_model, default_ref_mz, default_hr_ref, default_out_dir = _defaults_from_project()

    parser = argparse.ArgumentParser(description="AE-only reconstruction check (HR->AE->HR)")
    parser.add_argument("--model", default=default_model, help="Path to checkpoint .pth")
    parser.add_argument("--ref_mz", default=default_ref_mz, help="Path to cmz.npy")
    parser.add_argument("--hr_ref", default=default_hr_ref, help="Path to HR reference (imzML/.npy/.RData/_metadata.csv/_mz.txt)")
    parser.add_argument("--lr_ref", default=None, help="Optional LR file path (for record only, AE-only check does not use LR)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--max_channels", type=int, default=50, help="Number of channels to evaluate")
    parser.add_argument("--out_dir", default=default_out_dir, help="Output directory")
    parser.add_argument("--gui", action="store_true", help="Use file dialogs to choose inputs")
    args = parser.parse_args()

    # with no arguments, fall back to GUI file selection (like the apply script)
    if len(sys.argv) == 1 or bool(args.gui):
        args = _pick_files_gui(args)

    missing = []
    if not args.model or not os.path.exists(args.model):
        missing.append("--model")
    if not args.ref_mz or not os.path.exists(args.ref_mz):
        missing.append("--ref_mz")
    if not args.hr_ref or not os.path.exists(args.hr_ref):
        missing.append("--hr_ref")
    if not args.out_dir:
        missing.append("--out_dir")
    if missing:
        raise FileNotFoundError(
            "the following paths are missing or invalid: " + ", ".join(missing) + "\n"
            "pass them on the command line, or run with --gui / no arguments to select files."
        )

    if args.lr_ref:
        print(f"Note: --lr_ref={args.lr_ref}")
        print("Note: the AE-only check uses HR->AE->HR only and does not use the LR file.")

    print(f"Resolved --model: {args.model}")
    print(f"Resolved --ref_mz: {args.ref_mz}")
    print(f"Resolved --hr_ref: {args.hr_ref}")
    print(f"Resolved --out_dir: {args.out_dir}")

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, norm_strategy, _, _, _, _, _ = load_model(args.model, device)
    if model is None:
        raise RuntimeError("Failed to load model")
    if not hasattr(model, "latent_autoencoder") or model.latent_autoencoder is None:
        raise RuntimeError("This checkpoint is not latent-enabled; no latent_autoencoder found")

    reference_mzs = np.load(args.ref_mz)
    hr_cube, resolved_source = load_reference_cube_for_evaluation(args.hr_ref, reference_mzs)
    if hr_cube is None:
        raise RuntimeError("Failed to load HR reference cube")

    print(f"Loaded HR reference: {resolved_source}")
    print(f"HR cube shape: {hr_cube.shape}, norm strategy(from ckpt): {norm_strategy}")

    if str(norm_strategy).strip().lower() == "channel_sqrt":
        normalize = _normalize_channel_channel_sqrt
        denormalize = _denorm_channel_channel_sqrt
    else:
        print(f"Warning: norm strategy '{norm_strategy}' not explicitly implemented for AE-check, fallback to minmax")
        normalize = _normalize_channel_minmax
        denormalize = _denorm_channel_minmax

    chosen_channels = _pick_channels(hr_cube, args.max_channels)
    if len(chosen_channels) == 0:
        raise RuntimeError("No valid channels found in HR cube")
    print(f"Selected channels: {len(chosen_channels)}")

    h, w, _ = hr_cube.shape
    rec_cube = np.zeros((h, w, len(chosen_channels)), dtype=np.float32)

    metrics = []
    model.eval()
    with torch.no_grad():
        for i, ch in enumerate(chosen_channels):
            ch = int(ch)
            hr_ch = hr_cube[:, :, ch]
            x_norm, denorm_params = normalize(hr_ch)
            x_norm = x_norm.to(device)

            mu, logvar = model.latent_autoencoder.encode_stats(x_norm)
            z = model.latent_autoencoder.reparameterize(mu, logvar, sample=False)
            rec_norm = model.latent_autoencoder.decode(z, output_size=(h, w))

            rec_ch = denormalize(rec_norm.cpu(), denorm_params)
            rec_cube[:, :, i] = rec_ch

            m = calculate_metrics(hr_ch, rec_ch, mask=None)
            metrics.append((ch, m["psnr"], m["ssim"], m["mae"], m["mse"]))

            if (i + 1) % 32 == 0 or (i + 1) == len(chosen_channels):
                print(f"Processed {i + 1}/{len(chosen_channels)} channels")

    psnr = [x[1] for x in metrics]
    ssim = [x[2] for x in metrics]
    mae = [x[3] for x in metrics]
    mse = [x[4] for x in metrics]

    os.makedirs(args.out_dir, exist_ok=True)
    report_path = os.path.join(args.out_dir, "ae_only_check_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("AE-only reconstruction check\n")
        f.write("===========================\n")
        f.write(f"model: {args.model}\n")
        f.write(f"hr_ref: {resolved_source}\n")
        f.write(f"channels_evaluated: {len(chosen_channels)}\n")
        f.write(f"mean_psnr: {float(np.mean(psnr)):.4f}\n")
        f.write(f"mean_ssim: {float(np.mean(ssim)):.4f}\n")
        f.write(f"mean_mae: {float(np.mean(mae)):.6f}\n")
        f.write(f"mean_mse: {float(np.mean(mse)):.6f}\n")
        f.write("\nPer-channel (ch, psnr, ssim, mae, mse):\n")
        for row in metrics:
            f.write(f"{row[0]}, {row[1]:.4f}, {row[2]:.6f}, {row[3]:.6f}, {row[4]:.6f}\n")

    _save_preview(args.out_dir, hr_cube, rec_cube, chosen_channels, n=3)

    print("\n===== AE-only Check Summary =====")
    print(f"Mean PSNR: {float(np.mean(psnr)):.4f} dB")
    print(f"Mean SSIM: {float(np.mean(ssim)):.4f}")
    print(f"Mean MAE:  {float(np.mean(mae)):.6f}")
    print(f"Mean MSE:  {float(np.mean(mse)):.6f}")
    print(f"Report saved: {report_path}")
    print(f"Preview images saved in: {args.out_dir}")


if __name__ == "__main__":
    main()
