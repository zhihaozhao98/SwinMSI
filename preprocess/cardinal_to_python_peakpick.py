# -*- coding: utf-8 -*-
"""
Pure-Python replacement for the R/Cardinal preprocessing pipeline
(cardinal_clean.R + export_to_py.R). No R installation is required.

It reproduces, step for step, the Cardinal workflow used to build the
training/evaluation matrices:

    Cardinal (R)                         ->  this script (Python)
    ----------------------------------       -------------------------------------
    readImzML                             ->  pyimzml.ImzMLParser
    peakPick(method="mad", SNR=3)         ->  MAD noise on the mean spectrum,
                                              find_peaks with height >= SNR * MAD
    peakAlign(tolerance=0.1, units="mz")  ->  greedy 0.1-Da binning of the peak list
    peakFilter(freq.min=0.3)              ->  keep peaks present in >= 0.3% of spectra
    normalize(method="tic")               ->  per-pixel total-ion-current normalization
    export_to_py.R (RData -> .npy/.csv)   ->  np.save of the (n_pixels, n_features) matrix

Outputs (identical names/format to export_to_py.R, so load_r_processed_data() and the
rest of the codebase read them unchanged — set USE_R_PROCESSED_DATA=True and point the
data folder at these files):
    <name>_matrix.npy     float32 spectra matrix, shape (n_pixels, n_features)
    <name>_metadata.csv   pixel_index, x, y   (pixel coordinates, one row per pixel)
    <name>_mz.txt         the aligned reference m/z axis (one value per line)

Usage:
    python preprocess/cardinal_to_python_peakpick.py INPUT.imzML [--outdir DIR]
    python preprocess/cardinal_to_python_peakpick.py FOLDER_WITH_IMZML     [--outdir DIR]

Dependencies: numpy, scipy, pandas, pyimzml  (all already required by this repo).
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from pyimzml.ImzMLParser import ImzMLParser

# --- parameters matching the Cardinal pipeline used to preprocess the MSI data ---
SNR = 3.0            # peakPick SNR
ALIGN_TOL_DA = 0.1   # peakAlign tolerance (Da) — matches the manuscript (0.1 Da)
FREQ_MIN_FRAC = 0.003  # peakFilter freq.min = 0.3%
COMMON_BIN_DA = 0.01   # fine grid used to accumulate the mean spectrum
MZ_LO, MZ_HI = None, None  # optional m/z crop (None = full range)


def mad(x):
    """Median absolute deviation, scaled to approximate the standard deviation."""
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med)) + 1e-12


def build_mean_spectrum(parser, sample_max=4000):
    """Accumulate a mean spectrum on a fine common grid (peakPick works on it)."""
    n = len(parser.coordinates)
    # infer global m/z span from a few spectra
    lo, hi = np.inf, -np.inf
    for i in range(0, n, max(1, n // 50)):
        mzs, _ = parser.getspectrum(i)
        if len(mzs):
            lo = min(lo, float(mzs[0])); hi = max(hi, float(mzs[-1]))
    if MZ_LO is not None: lo = max(lo, MZ_LO)
    if MZ_HI is not None: hi = min(hi, MZ_HI)
    grid = np.arange(lo, hi, COMMON_BIN_DA)
    acc = np.zeros(len(grid), np.float64)
    step = max(1, n // sample_max)
    used = 0
    for i in range(0, n, step):
        mzs, ints = parser.getspectrum(i)
        mzs = np.asarray(mzs, float); ints = np.asarray(ints, float)
        m = (mzs >= lo) & (mzs < hi)
        if m.any():
            idx = ((mzs[m] - lo) / COMMON_BIN_DA).astype(int)
            np.add.at(acc, idx, ints[m]); used += 1
    if used: acc /= used
    return grid, acc


def pick_peaks(grid, mean_spec):
    """peakPick(method='mad', SNR=3): peaks above SNR * MAD noise floor."""
    noise = mad(mean_spec[mean_spec > 0]) if np.any(mean_spec > 0) else mad(mean_spec)
    min_dist = int(round(0.05 / COMMON_BIN_DA))  # >= ~0.05 Da apart, as in Cardinal defaults
    idx, _ = find_peaks(mean_spec, height=SNR * noise, distance=max(1, min_dist))
    return grid[idx]


def align_peaks(peak_mzs, tol=ALIGN_TOL_DA):
    """peakAlign(tolerance=0.1): greedily merge peaks within `tol` Da into one bin."""
    peak_mzs = np.sort(np.asarray(peak_mzs, float))
    if peak_mzs.size == 0:
        return peak_mzs
    centers = [peak_mzs[0]]
    for mz in peak_mzs[1:]:
        if mz - centers[-1] > tol:
            centers.append(mz)
        else:
            centers[-1] = 0.5 * (centers[-1] + mz)  # running center
    return np.array(centers)


def build_matrix(parser, ref_mzs, tol=ALIGN_TOL_DA):
    """Extract intensities at the reference m/z (sum within +/- tol/2) and TIC-normalize,
    returning a (n_pixels, n_features) matrix in coordinate order (exactly like export_to_py.R),
    the (x, y) coordinates, and the per-peak occurrence count."""
    C = len(ref_mzs)
    n = len(parser.coordinates)
    mat = np.zeros((n, C), np.float32)
    occ = np.zeros(C, np.int64)
    coords = []
    half = tol / 2.0
    lo = ref_mzs - half; hi = ref_mzs + half
    for i, (x, y, _) in enumerate(parser.coordinates):
        mzs, ints = parser.getspectrum(i)
        mzs = np.asarray(mzs, float); ints = np.asarray(ints, float)
        li = np.searchsorted(mzs, lo); ri = np.searchsorted(mzs, hi)
        row = np.array([ints[a:b].sum() if b > a else 0.0 for a, b in zip(li, ri)], np.float64)
        tic = row.sum()
        if tic > 0:
            row = row / tic  # normalize(method='tic')
        occ += (row > 0)
        mat[i, :] = row.astype(np.float32)
        coords.append((x, y))
    return mat, coords, occ


def process_one(imzml_path, outdir):
    name = os.path.splitext(os.path.basename(imzml_path))[0]
    print(f"\n=== {name} ===")
    p = ImzMLParser(imzml_path)
    n = len(p.coordinates)
    print(f"  pixels: {n}")

    grid, mean_spec = build_mean_spectrum(p)
    raw_peaks = pick_peaks(grid, mean_spec)
    print(f"  peakPick (MAD, SNR={SNR:g}): {len(raw_peaks)} peaks")

    ref = align_peaks(raw_peaks)
    print(f"  peakAlign (tol={ALIGN_TOL_DA} Da): {len(ref)} aligned peaks")

    mat, coords, occ = build_matrix(p, ref)
    keep = occ >= max(1, int(FREQ_MIN_FRAC * n))  # peakFilter(freq.min=0.3%)
    ref = ref[keep]; mat = mat[:, keep]
    print(f"  peakFilter (freq.min={FREQ_MIN_FRAC*100:g}%): {int(keep.sum())} peaks kept")
    print(f"  matrix (pixels x features): {mat.shape}")

    # save in the exact format load_r_processed_data() expects (drop-in for export_to_py.R)
    os.makedirs(outdir, exist_ok=True)
    np.save(os.path.join(outdir, f"{name}_matrix.npy"), mat)  # (n_pixels, n_features)
    np.savetxt(os.path.join(outdir, f"{name}_mz.txt"), ref)
    xs = [c[0] for c in coords]; ys = [c[1] for c in coords]
    pd.DataFrame({"pixel_index": np.arange(len(coords)), "x": xs, "y": ys}).to_csv(
        os.path.join(outdir, f"{name}_metadata.csv"), index=False)
    print(f"  saved matrix/mz/metadata -> {outdir}")


def main():
    ap = argparse.ArgumentParser(description="Pure-Python Cardinal-equivalent MSI peak picking.")
    ap.add_argument("input", help="an .imzML file or a folder of .imzML files")
    ap.add_argument("--outdir", default=None, help="output folder (default: alongside the input)")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        files = [os.path.join(args.input, f) for f in os.listdir(args.input)
                 if f.lower().endswith(".imzml")]
        if not files:
            sys.exit(f"no .imzML files found in {args.input}")
    else:
        files = [args.input]

    for f in files:
        outdir = args.outdir or os.path.join(os.path.dirname(os.path.abspath(f)), "python_processed")
        try:
            process_one(f, outdir)
        except Exception as e:
            print(f"  !! failed on {f}: {e}")


if __name__ == "__main__":
    main()
