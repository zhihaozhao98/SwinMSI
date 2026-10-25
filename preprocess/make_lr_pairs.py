"""Build the synthetic low-resolution training pairs used for the public benchmark.

Each peak-picked high-resolution dataset (``<name>_matrix.npy`` + ``<name>_metadata.csv``
+ ``<name>_mz.txt``, as written by the Cardinal export) is degraded channel by channel
with a Gaussian point-spread function and then resampled by bicubic interpolation, which
is the ``psf`` degradation referred to throughout the manuscript. The PSF stands in for
the broadening of the desorption/ionization probe during fast continuous scanning, so the
synthetic pairs resemble a genuine fast acquisition more closely than plain pixel binning.

``--method bicubic`` (the default) is the protocol used throughout the manuscript and
follows the MOSR convention; ``--method mean`` gives the alternative 4x4 block-average
decimation that the manuscript refers to as simple pixel averaging, so the two can be
compared directly.

Two further operators model a real coarse DESI acquisition without an extra PSF (the
high-resolution image already carries the probe footprint, so by default no blur is
added for them):

* ``--method decimate``: keep every f-th pixel in both directions. This is a coarse
  raster run with an unchanged spray spot, where only the step size grows.
* ``--method area``: average each f x f block. This is a coarse raster run whose spray
  spot is enlarged to cover the whole coarse pixel, so every ion in it is collected.

Both work on the image cropped to a multiple of the factor, so the low-resolution grid
is (H // f, W // f) like the bicubic one and low-resolution pixel (i, j) corresponds
exactly to high-resolution block [f*i : f*i+f, f*j : f*j+f].

The output keeps the same three-file layout as the input, with ``_downsampled_<f>_psf``
appended to the stem (``_downsampled_<f>_decimate`` / ``_downsampled_<f>_area`` for the
two operators above, so their files can never be mistaken for the manuscript pairs), and
can be consumed directly by ``config.DOWNSAMPLED_FOLDERS``.

Example
-------
python preprocess/make_lr_pairs.py \
    --hr-dir  "D:/metaspace data/mouse_data/processed_results/data" \
    --out-dir "D:/metaspace data/mouse_data/processed_results/data/downsampled-4-psf-bicubic/processed_results/data" \
    --factor 4 --sigma 1.0
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from skimage.measure import block_reduce
from skimage.transform import resize as sk_resize


def matrix_to_cube(matrix, meta):
    """(n_pixels, n_channels) + x/y metadata -> (H, W, n_channels) dense cube."""
    px = (meta["x"].to_numpy() - meta["x"].min()).astype(int)
    py = (meta["y"].to_numpy() - meta["y"].min()).astype(int)
    cube = np.zeros((py.max() + 1, px.max() + 1, matrix.shape[1]), dtype=np.float32)
    cube[py, px, :] = matrix
    return cube


def degrade(cube, factor, sigma, method="bicubic"):
    """Gaussian PSF blur followed by decimation, one m/z channel at a time.

    With ``method='bicubic'`` the whole image is resampled to (H // factor, W // factor);
    it is deliberately not cropped to a multiple of the factor first. Bicubic
    interpolation has negative side lobes, so the result is clipped at zero to keep
    intensities physical. With ``method='mean'`` the image is edge-padded up to a
    multiple of the factor and block-averaged instead, giving (ceil(H / factor),
    ceil(W / factor)).
    """
    h, w, c = cube.shape
    if method in ("decimate", "area"):
        # crop to a multiple of the factor; the kept pixel is the one nearest the block
        # centre (offset (f-1)//2, i.e. half a high-resolution pixel before the centre for even f)
        h2, w2 = max(1, h // factor), max(1, w // factor)
        off = (factor - 1) // 2
        out = np.zeros((h2, w2, c), dtype=np.float32)
        for k in range(c):
            img = cube[:, :, k]
            if sigma > 0:
                img = gaussian_filter(img, sigma=sigma, mode="reflect")
            img = img[:h2 * factor, :w2 * factor]
            if method == "decimate":
                out[:, :, k] = img[off::factor, off::factor][:h2, :w2]
            else:
                out[:, :, k] = img.reshape(h2, factor, w2, factor).mean(axis=(1, 3))
        return out
    if method == "mean":
        pad = ((0, (factor - h % factor) % factor), (0, (factor - w % factor) % factor))
        out = None
        for k in range(c):
            blur = gaussian_filter(cube[:, :, k], sigma=sigma, mode="reflect")
            small = block_reduce(np.pad(blur, pad, mode="edge"), (factor, factor), np.mean)
            if out is None:
                out = np.zeros(small.shape + (c,), dtype=np.float32)
            out[:, :, k] = np.clip(small, 0, None)
        return out

    h2, w2 = max(1, h // factor), max(1, w // factor)
    out = np.zeros((h2, w2, c), dtype=np.float32)
    for k in range(c):
        blur = gaussian_filter(cube[:, :, k], sigma=sigma, mode="reflect")
        out[:, :, k] = np.clip(
            sk_resize(blur, (h2, w2), order=3, mode="reflect",
                      anti_aliasing=False, preserve_range=True), 0, None)
    return out


def cube_to_matrix(cube):
    """(H, W, C) -> (H*W, C) matrix plus the matching 1-indexed x/y metadata."""
    h, w, c = cube.shape
    yy, xx = np.meshgrid(np.arange(1, h + 1), np.arange(1, w + 1), indexing="ij")
    meta = pd.DataFrame({"pixel_index": np.arange(h * w), "x": xx.ravel(), "y": yy.ravel()})
    return cube.reshape(h * w, c), meta


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hr-dir", required=True, help="folder holding <name>_matrix.npy")
    ap.add_argument("--out-dir", required=True, help="folder to write the LR triplets into")
    ap.add_argument("--factor", type=int, default=4, help="integer downsampling factor")
    ap.add_argument("--sigma", type=float, default=None,
                    help="Gaussian PSF width in HR pixels (default: 1.0 for bicubic/mean, 0 for decimate/area)")
    ap.add_argument("--method", choices=("bicubic", "mean", "decimate", "area"), default="bicubic",
                    help="decimation after the PSF blur (default: bicubic, as in the manuscript)")
    ap.add_argument("--overwrite", action="store_true", help="rebuild pairs that already exist")
    a = ap.parse_args()
    if a.sigma is None:
        a.sigma = 0.0 if a.method in ("decimate", "area") else 1.0
    tag_method = a.method if a.method in ("decimate", "area") else "psf"

    os.makedirs(a.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.hr_dir, "*_matrix.npy")))
    print(f"{len(files)} high-resolution datasets found in {a.hr_dir}")

    for i, hr_path in enumerate(files, 1):
        stem = os.path.basename(hr_path)[: -len("_matrix.npy")]
        tag = f"{stem}_downsampled_{a.factor}_{tag_method}"
        out_matrix = os.path.join(a.out_dir, tag + "_matrix.npy")
        if os.path.exists(out_matrix) and not a.overwrite:
            print(f"[{i}/{len(files)}] {stem}: already present, skipped")
            continue

        meta = pd.read_csv(os.path.join(a.hr_dir, stem + "_metadata.csv"))
        cube = matrix_to_cube(np.load(hr_path), meta)
        lr_matrix, lr_meta = cube_to_matrix(degrade(cube, a.factor, a.sigma, a.method))

        np.save(out_matrix, lr_matrix)
        lr_meta.to_csv(os.path.join(a.out_dir, tag + "_metadata.csv"), index=False)
        mz_src = os.path.join(a.hr_dir, stem + "_mz.txt")
        if os.path.exists(mz_src):                        # the m/z axis is unchanged
            with open(mz_src) as fh:
                mz = fh.read()
            with open(os.path.join(a.out_dir, tag + "_mz.txt"), "w") as fh:
                fh.write(mz)
        print(f"[{i}/{len(files)}] {stem}: {cube.shape[:2]} -> {lr_matrix.shape[0]} px, "
              f"{lr_matrix.shape[1]} channels")


if __name__ == "__main__":
    main()
