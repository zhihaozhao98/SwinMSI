# -*- coding: utf-8 -*-
"""
Pure-Python equivalent of the R/Cardinal preprocessing pipeline
(cardinal_clean.R + export_to_py.R). No R installation is required.

It follows the same four steps as the Cardinal workflow used to build the
training/evaluation matrices:

    Cardinal (R)                         ->  this script (Python)
    ----------------------------------       -------------------------------------
    readImzML                             ->  pyimzml.ImzMLParser
    peakPick(method="mad", SNR=3)         ->  per-spectrum MAD noise floor,
                                              find_peaks with height >= SNR * MAD
    peakAlign(tolerance=0.5, units="mz")  ->  reference axis = peaks of the mean spectrum,
                                              greedily binned (see ALIGN_TOL_DA below)
    peakFilter(freq.min=0.3)              ->  keep bins in which a peak was DETECTED in
                                              >= 30% of the spectra (Cardinal reads
                                              freq.min as a FRACTION, so 0.3 means 30%)
    normalize(method="tic")               ->  optional (--tic), OFF by default; see below
    export_to_py.R (RData -> .npy/.csv)   ->  np.save of the (n_pixels, n_features) matrix

NOTE ON NORMALIZATION. cardinal_clean.R queues normalize(method="tic"), but Cardinal applies
queued steps only when process() is called, and the matrices used in the paper were exported
without it: they are NOT TIC-normalized (raw peak intensities). This script therefore does not
normalize by default, so that its output matches those matrices; pass --tic to divide every
pixel by its total ion current.

NOTE ON EQUIVALENCE. This is an independent reimplementation, not a bit-for-bit port of
Cardinal: low-level peak-detection details differ, so the feature set it returns is
similar to, but not identical with, the Cardinal output used in the paper. The processed
matrices used for the published results are deposited alongside the data, so the paper
can be reproduced exactly without either R or this script; use this script to process
new imzML data in a pure-Python workflow.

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
# Binning width of the reference axis. NOTE: this is NOT the same knob as Cardinal's
# peakAlign(tolerance=0.5): Cardinal matches each spectrum's peaks to a reference axis,
# whereas this script greedily bins the mean-spectrum peaks. 0.1 was chosen empirically
# because it reproduces the Cardinal feature count most closely (1,802 vs 1,902 on the
# benchmark image; 0.5 over-merges to 1,091).
ALIGN_TOL_DA = 0.1
FREQ_MIN_FRAC = 0.3  # peakFilter freq.min: a FRACTION of spectra (Cardinal's convention),
                     # i.e. keep peaks detected in >= 30% of the spectra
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
    """peakPick(method='mad', SNR=3) on a mean spectrum (kept for reference/debugging;
    the pipeline uses the per-spectrum version below, as Cardinal does)."""
    noise = mad(mean_spec[mean_spec > 0]) if np.any(mean_spec > 0) else mad(mean_spec)
    min_dist = int(round(0.05 / COMMON_BIN_DA))  # >= ~0.05 Da apart, as in Cardinal defaults
    idx, _ = find_peaks(mean_spec, height=SNR * noise, distance=max(1, min_dist))
    return grid[idx]


def pick_peaks_per_spectrum(parser, snr=SNR):
    """peakPick(method='mad', SNR) applied to EVERY spectrum, as Cardinal does.

    Returns a list of per-pixel detected-peak m/z arrays. Detecting per pixel (rather
    than on a mean spectrum) is what makes peakFilter's occurrence count meaningful:
    a peak is 'present' in a pixel only if it was actually detected there.
    """
    n = len(parser.coordinates)
    per_pixel = []
    for i in range(n):
        mzs, ints = parser.getspectrum(i)
        mzs = np.asarray(mzs, float); ints = np.asarray(ints, float)
        if ints.size == 0:
            per_pixel.append(np.empty(0, np.float32)); continue
        nz = ints[ints > 0]
        noise = mad(nz) if nz.size else mad(ints)
        idx, _ = find_peaks(ints, height=snr * noise)
        per_pixel.append(mzs[idx].astype(np.float32))
    return per_pixel


def occurrence_counts(per_pixel, centers, tol=ALIGN_TOL_DA):
    """peakFilter: in how many spectra was a peak detected within tol/2 of each center."""
    counts = np.zeros(len(centers), np.int64)
    if len(centers) == 0:
        return counts
    half = tol / 2.0
    for pk in per_pixel:
        if pk.size == 0:
            continue
        j = np.searchsorted(centers, pk)
        j = np.clip(j, 1, len(centers) - 1)
        left, right = centers[j - 1], centers[j]
        idx = np.where((pk - left) <= (right - pk), j - 1, j)
        idx = np.clip(idx, 0, len(centers) - 1)
        ok = np.abs(pk - centers[idx]) <= half
        if ok.any():
            counts[np.unique(idx[ok])] += 1
    return counts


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


def build_matrix(parser, ref_mzs, tol=ALIGN_TOL_DA, tic_normalize=False):
    """Extract intensities at the reference m/z (sum within +/- tol/2), optionally TIC-normalize,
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
        if tic_normalize:
            tic = row.sum()
            if tic > 0:
                row = row / tic  # normalize(method='tic')
        occ += (row > 0)
        mat[i, :] = row.astype(np.float32)
        coords.append((x, y))
    return mat, coords, occ


def process_one(imzml_path, outdir, snr=SNR, freq_min=FREQ_MIN_FRAC, report_only=False, align_tol=ALIGN_TOL_DA,
                tic_normalize=False):
    name = os.path.splitext(os.path.basename(imzml_path))[0]
    print(f"\n=== {name} ===")
    p = ImzMLParser(imzml_path)
    n = len(p.coordinates)
    print(f"  pixels: {n}")

    # peakAlign in Cardinal matches each spectrum's peaks to a common reference axis; we
    # derive that axis from the mean spectrum (sparse and well separated), then use the
    # per-spectrum detections only to score how often each reference peak is really seen.
    grid, mean_spec = build_mean_spectrum(p)
    ref = align_peaks(pick_peaks(grid, mean_spec), tol=align_tol)
    print(f"  peakPick + peakAlign (tol={align_tol} Da): {len(ref)} reference peaks")

    per_pixel = pick_peaks_per_spectrum(p, snr=snr)
    print(f"  peakPick (per spectrum, MAD, SNR={snr:g}): "
          f"{np.mean([q.size for q in per_pixel]):.0f} detections per spectrum")

    counts = occurrence_counts(per_pixel, ref, tol=align_tol)
    if report_only:                      # calibration aid: peaks kept vs freq.min
        print("  peakFilter sweep (freq.min -> peaks kept):")
        for f in (0.001, 0.003, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            print(f"    {f:<6} ({f*100:>5.1f}% of spectra): {int((counts >= max(1, round(f*n))).sum()):>5}")
        return

    keep = counts >= max(1, int(round(freq_min * n)))    # peakFilter(freq.min)
    ref = ref[keep]
    print(f"  peakFilter (freq.min={freq_min*100:g}%): {int(keep.sum())} peaks kept")

    mat, coords, _ = build_matrix(p, ref, tic_normalize=tic_normalize)
    print(f"  matrix (pixels x features): {mat.shape}, TIC normalization: {'on' if tic_normalize else 'off'}")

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
    ap.add_argument("--align-tol", type=float, default=ALIGN_TOL_DA, dest="align_tol",
                    help=f"peakAlign tolerance in Da (default {ALIGN_TOL_DA})")
    ap.add_argument("--snr", type=float, default=SNR, help=f"peakPick SNR (default {SNR:g})")
    ap.add_argument("--freq-min", type=float, default=FREQ_MIN_FRAC, dest="freq_min",
                    help=f"peakFilter freq.min as a FRACTION of spectra (default {FREQ_MIN_FRAC})")
    ap.add_argument("--report-only", action="store_true", dest="report_only",
                    help="print how many peaks survive each freq.min and exit (no files written)")
    ap.add_argument("--tic", action="store_true",
                    help="divide every pixel by its total ion current (off by default; the paper's matrices "
                         "are not normalized)")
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
            process_one(f, outdir, snr=args.snr, freq_min=args.freq_min,
                        report_only=args.report_only, align_tol=args.align_tol, tic_normalize=args.tic)
        except Exception as e:
            print(f"  !! failed on {f}: {e}")


if __name__ == "__main__":
    main()
