# -*- coding: utf-8 -*-
"""Diagnostic: TIC image + specific m/z image + stats, to find why an ion
image looks inverted vs HDI."""
# --- repo-root path bootstrap (auto-added for the train/evaluation/preprocess layout) ---
import os as _os, sys as _sys
_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
# --- end bootstrap ---

import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pyimzml.ImzMLParser import ImzMLParser


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--imzml', required=True)
    ap.add_argument('--mz', type=float, default=760.5836)
    ap.add_argument('--tol', type=float, default=0.05)
    args = ap.parse_args()

    p = ImzMLParser(args.imzml)
    xs = np.array([c[0] for c in p.coordinates])
    ys = np.array([c[1] for c in p.coordinates])
    coords_xy = [(int(c[0]), int(c[1])) for c in p.coordinates]
    W = int(xs.max()); H = int(ys.max())
    print(f'pixels={len(p.coordinates)}  X:{xs.min()}..{xs.max()}  Y:{ys.min()}..{ys.max()}  grid={W}x{H}')

    tic = np.zeros((H, W), dtype=np.float64)
    ion = np.zeros((H, W), dtype=np.float64)
    npts = np.zeros((H, W), dtype=np.int64)

    lo, hi = args.mz - args.tol, args.mz + args.tol
    for i, (x, y) in enumerate(coords_xy):
        mzs, ints = p.getspectrum(i)
        mzs = np.asarray(mzs); ints = np.asarray(ints)
        tic[y - 1, x - 1] = float(ints.sum())
        npts[y - 1, x - 1] = ints.size
        m = (mzs >= lo) & (mzs <= hi)
        if np.any(m):
            ion[y - 1, x - 1] = float(ints[m].max())

    print(f'\nspectrum length: min={npts.min()} max={npts.max()} mean={npts.mean():.1f}  '
          f'(profile if >1000, centroid if small)')
    print(f'TIC: min={tic.min():.0f} max={tic.max():.0f} mean={tic.mean():.0f}')
    print(f'm/z {args.mz}: max={ion.max():.0f}  nonzero pixels={np.count_nonzero(ion)}')

    # where is the brightest tissue (by TIC)?
    iy, ix = np.unravel_index(np.argmax(tic), tic.shape)
    print(f'brightest TIC pixel at (x={ix+1}, y={iy+1})')

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for a, im, ttl in zip(
            ax, [tic, ion, npts.astype(float)],
            [f'TIC (sum all m/z)', f'm/z {args.mz}', 'spectrum length / pixel']):
        v = im[im > 0]
        vmax = np.percentile(v, 99) if v.size else 1.0
        h = a.imshow(im, cmap='hot', vmax=vmax, origin='upper', aspect='auto')
        a.set_title(ttl); plt.colorbar(h, ax=a)
        a.set_xlabel('X'); a.set_ylabel('Y')
    out = args.imzml.replace('.imzML', '_DIAG.png')
    plt.tight_layout(); plt.savefig(out, dpi=120)
    print(f'\nsaved -> {out}')


if __name__ == '__main__':
    main()
