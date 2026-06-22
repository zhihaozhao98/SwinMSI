# --- repo-root path bootstrap (auto-added for the train/evaluation/preprocess layout) ---
import os as _os, sys as _sys
_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
# --- end bootstrap ---

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import glob


def plot_channel_metrics_from_data(channel_metrics, output_path, label="All"):
    """Draw per-channel metric violin plots, matching the format used in apply_superres_unet.py."""
    label = label or "All"
    psnr_all = [m['psnr'] for m in channel_metrics if m['psnr'] > 0]
    ssim_all = [m['ssim'] for m in channel_metrics if m['ssim'] is not None and m['ssim'] > 0]
    pcc_all = [m.get('pcc', 0) for m in channel_metrics if m['psnr'] > 0]

    # LPIPS / NIQE only if present and >= 0
    lpips_all = [m.get('lpips', -1.0) for m in channel_metrics if m['psnr'] > 0 and m.get('lpips', -1.0) >= 0]
    niqe_all = [m.get('niqe', -1.0) for m in channel_metrics if m['psnr'] > 0 and m.get('niqe', -1.0) >= 0]

    mae_all = [m['mae'] for m in channel_metrics if m['mae'] < float('inf')]
    mse_all = [m['mse'] for m in channel_metrics if m['mse'] < float('inf')]

    has_lpips = len(lpips_all) > 0
    has_niqe = len(niqe_all) > 0
    ncols = 5 + (1 if has_lpips else 0) + (1 if has_niqe else 0)

    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 6))
    if ncols == 1: axes = [axes]
    fig.suptitle(f'Channel Metrics Distribution ({label})', fontsize=16)

    def _violin(ax, data, title, ylabel, fmt='.2f'):
        if data:
            ax.violinplot([data], showmeans=True, showmedians=True)
            ax.text(0.05, 0.95, f'Avg: {np.mean(data):{fmt}}', transform=ax.transAxes, fontsize=10, va='top')
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks([1])
        ax.set_xticklabels([label])
        ax.grid(True, alpha=0.3)

    idx = 0
    _violin(axes[idx], psnr_all, 'PSNR (dB)', 'PSNR', '.2f'); idx += 1
    _violin(axes[idx], ssim_all, 'SSIM', 'SSIM', '.4f'); idx += 1
    _violin(axes[idx], pcc_all, 'PCC', 'PCC', '.4f'); idx += 1
    if has_lpips:
        _violin(axes[idx], lpips_all, 'LPIPS ↓', 'LPIPS', '.4f'); idx += 1
    if has_niqe:
        _violin(axes[idx], niqe_all, 'NIQE ↓', 'NIQE', '.4f'); idx += 1
    _violin(axes[idx], mae_all, 'MAE', 'MAE', '.6f'); idx += 1
    _violin(axes[idx], mse_all, 'MSE', 'MSE', '.6f')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"channel-metrics figure saved to: {output_path}")


def process_csv(csv_path):
    print(f"reading CSV: {csv_path}")
    df = pd.read_csv(csv_path)

    channel_metrics = []
    for _, row in df.iterrows():
        m = {
            'psnr': float(row.get('PSNR', 0)),
            'ssim': float(row.get('SSIM', 0)),
            'pcc': float(row.get('PCC', 0)),
            'mae': float(row.get('MAE', 0)),
            'mse': float(row.get('MSE', 0))
        }
        if 'LPIPS' in df.columns and pd.notna(row['LPIPS']):
            m['lpips'] = float(row['LPIPS'])
        if 'NIQE' in df.columns and pd.notna(row['NIQE']):
            m['niqe'] = float(row['NIQE'])
        channel_metrics.append(m)

    base_name = os.path.basename(csv_path)
    dir_name = os.path.dirname(csv_path)

    # Top-K files contain "top" in the name; otherwise treat as "All Valid"
    if "topk" in base_name.lower() or "top" in base_name.lower():
        k = len(df)
        label = f"Top {k}"
        tag_norm = f"top_{k}"
        prefix = base_name.split('_evaluation_details')[0]
        return_png = os.path.join(dir_name, f"{prefix}_channel_metrics_{tag_norm}.png")
    else:
        prefix = base_name.split('_evaluation_details')[0]
        label = "All Valid"
        return_png = os.path.join(dir_name, f"{prefix}_channel_metrics_all_valid.png")

    plot_channel_metrics_from_data(channel_metrics, return_png, label=label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate channel-metric violin plots from an evaluation-details CSV')
    parser.add_argument('path', type=str, nargs='?', help='input CSV file, or a folder containing such CSVs')
    args = parser.parse_args()

    if not args.path:
        path = input("enter a CSV file or a folder containing CSVs: ").strip('\'"')
    else:
        path = args.path

    if os.path.isdir(path):
        csvs = glob.glob(os.path.join(path, "*_evaluation_details*.csv"))
        if not csvs:
            print(f"no '*_evaluation_details*.csv' files found in {path}")
        for c in csvs:
            process_csv(c)
    elif os.path.isfile(path):
        process_csv(path)
    else:
        print(f"invalid path: {path}")
