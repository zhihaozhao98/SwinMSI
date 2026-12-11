# -*- coding: utf-8 -*-
"""Feature-by-feature agreement of a super-resolved MSI dataset with the measured HR image.

This is the evaluation behind Table 3 and Table S21 of the paper (Method S13 of the
Supporting Information). The low-resolution (LR) image, bicubic interpolation of it and
a reconstruction are compared with the measured high-resolution (HR) image, one ion
image (m/z channel) at a time and, except for the FRC, only inside the tissue.

Spatial features
  boundary_f1      F1 score of fine-scale boundaries: the 10% of tissue pixels with the
                   largest intensity gradient (Gaussian derivative, sigma = 1 HR pixel);
                   a boundary pixel counts as found within 1 pixel.
  fine_f1          F1 score of fine structures: the 5% of tissue pixels with the largest
                   white top-hat (7 x 7 pixels, after Gaussian smoothing with sigma = 0.7
                   pixels; components of at least 10 pixels), matched within 1.5 pixels.
  frc              Fourier ring correlation with the HR image, computed on the whole image
                   (mean-subtracted and multiplied by a Hann window) and averaged over
                   0.5/factor < f <= 0.40 cycles per HR pixel, i.e. above the sampling
                   limit of the LR image (0.125 for x4).
  ari              adjusted Rand index of a k-means segmentation of all evaluated channels
                   (scaled to the 99th percentile, square root, 10 principal components,
                   k = 8): the pixels of every image are assigned to the cluster centres of
                   the HR image (ari) or every image is clustered on its own
                   (ari_independent).
Ion intensities
  intensity_error  absolute difference between the mean intensity on the fine structures of
                   the HR image and that of HR, relative to HR.
  contrast         mean intensity on these structures divided by that of a ring 3-4 pixels
                   around them, minus one, as a fraction of the same quantity for HR
                   (channels with an HR contrast of 2% or less are skipped).
  pcc              Pearson correlation coefficient over all tissue pixels.
  abundance_ratio  mean intensity over the tissue divided by that of HR.
Uncertainty (--tta)
  error_share_top10  share of the squared error of the reconstruction within the 10% of
                     positions (blocks of factor x factor HR pixels) with the highest
                     test-time-augmentation uncertainty, i.e. the standard deviation over
                     the reconstructions of the eight flipped and rotated LR images.
                     Positions chosen at random give 0.10.

Inputs are .npy image cubes of shape (height, width, channels) on a common m/z axis.
The HR image is cropped to a multiple of the scale factor.

  # controlled protocol: LR simulated from HR, reconstruction computed with SwinMSI
  python evaluation/feature_agreement.py --hr HR.npy --weights unet_best_model-399.pth --tta

  # any reconstruction (e.g. another model) of a given LR image, all channels
  python evaluation/feature_agreement.py --hr HR.npy --lr LR.npy --sr SR.npy --top 0

Without --lr, the LR image is simulated from the HR image with the training operator
(Gaussian PSF, sigma = 1 HR pixel, then bicubic downsampling), so that every LR pixel is
aligned with its reference, as in the controlled protocol of the paper. Without --sr, the
reconstruction is computed from the LR image with the SwinMSI weights given by --weights
(https://huggingface.co/ZhihaoZhao/SwinMSI-weights). By default the 50 channels with the
highest structure score of the HR image are evaluated (the Top-50 protocol of the paper).

Outputs: <out>_perchannel.csv (one row per channel and method), <out>_summary.csv (means
over the channels) and a printed summary. The k-means defaults reproduce the paper:
10 restarts for the clustering of Table 3 and 5 for the independent-clustering check.
"""
import os
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / 'evaluation', ROOT / 'train', ROOT / 'preprocess'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import white_tophat, skeletonize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

METHODS = ('LR', 'Bicubic')
COLUMNS = [('boundary_f1', 'Boundaries, F1', 1), ('fine_f1', 'Fine structures, F1', 1), ('frc', 'FRC', 1),
           ('ari', 'ARI', 1), ('ari_independent', 'ARI, independent', 1), ('intensity_error', 'Intensity error (%)', 100),
           ('contrast', 'Contrast (% of HR)', 100), ('pcc', 'PCC', 1), ('abundance_ratio', 'Abundance ratio', 1),
           ('error_share_top10', 'Error in top-10% uncertainty', 1)]


# ---------------------------------------------------------------- channel selection
def structure_score(img):
    """Top-50 score of the paper: total intensity x fraction of the signal in the largest
    connected region (same as calculate_image_quality_score(..., 'structure') in
    evaluation/apply_superres_unet.py)."""
    total = float(np.sum(img))
    m = img > np.max(img) * 0.01
    n_px = int(m.sum())
    if n_px == 0:
        return 0.0
    lab, n = ndi.label(m, structure=ndi.generate_binary_structure(2, 1))
    if n == 0:
        return 0.0
    largest = np.max(ndi.sum(m, lab, range(1, n + 1)))
    return total * largest / (n_px + 1e-8)


def tissue_of(hr):
    """Tissue mask from the HR channels (each scaled to its 99th percentile)."""
    s = sum(hr[:, :, k] / max(float(np.percentile(hr[:, :, k], 99)), 1e-9) for k in range(hr.shape[2]))
    return ndi.binary_erosion(ndi.binary_fill_holes(ndi.binary_opening(s > 0.1 * np.percentile(s[s > 0], 99), iterations=1)), iterations=2)


# ---------------------------------------------------------------- LR image and baselines
def simulate_lr(hr, factor):
    from make_lr_pairs import degrade  # preprocess/make_lr_pairs.py: the training operator
    return degrade(hr, factor, 1.0, 'bicubic').astype(np.float32)


def bicubic(lr, factor):
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(lr.transpose(2, 0, 1)))[None].float()
    return np.clip(F.interpolate(t, scale_factor=factor, mode='bicubic', align_corners=False)[0].numpy().transpose(1, 2, 0), 0, None)


class SwinMSI:
    def __init__(self, weights, factor):
        import torch
        from evaluation import apply_superres_unet as A
        self.A, self.factor = A, factor
        self.dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.model = A.load_model(weights, self.dev)[0].eval()

    def __call__(self, lr, shape):
        sr = self.A.apply_model_to_image(model=self.model, lr_cube=np.ascontiguousarray(lr), patch_size=64, step=16,
                                         batch_size=4, device=self.dev, downsample_method='psf',
                                         downsample_factor=self.factor, norm_strategy='channel_sqrt')
        return np.clip(sr[:shape[0], :shape[1]], 0, None).astype(np.float32)

    def tta_std(self, lr):
        """Standard deviation over the reconstructions of the eight dihedral orientations."""
        st = []
        for r in range(4):
            for flip in (0, 1):
                x = np.rot90(lr, r, (0, 1))
                x = x[:, ::-1] if flip else x
                y = self(x, (x.shape[0] * self.factor, x.shape[1] * self.factor))
                y = y[:, ::-1] if flip else y
                st.append(np.rot90(y, -r, (0, 1)))
        return np.stack(st).std(0)


# ---------------------------------------------------------------- spatial features
def edges(img, tis):
    g = ndi.gaussian_gradient_magnitude(img.astype(float), 1.0)
    return (g >= np.quantile(g[tis], 0.9)) & tis


def f1(a, b, tol):
    if not a.any() or not b.any():
        return 0.
    da, db = ndi.distance_transform_edt(~a), ndi.distance_transform_edt(~b)
    r, p = (db[a] <= tol).mean(), (da[b] <= tol).mean()
    return 2 * r * p / max(r + p, 1e-9)


def fine_structures(img, tis):
    g = ndi.gaussian_filter(img.astype(float), 0.7)
    t = white_tophat(g, np.ones((7, 7)))
    t[~tis] = 0
    m = (t >= np.quantile(t[tis], 0.95)) & (t > 0) & tis
    lab, n = ndi.label(m, np.ones((3, 3)))
    if n:
        m = np.isin(lab, 1 + np.where(ndi.sum(m, lab, range(1, n + 1)) >= 10)[0])
    return m


def fine_f1(ref, m):
    """Recall on the centreline of the HR structures, precision on the tested structures."""
    if not ref.any() or not m.any():
        return 0.
    dr, dm = ndi.distance_transform_edt(~ref), ndi.distance_transform_edt(~m)
    sk = skeletonize(ref)
    r, p = (dm[sk] <= 1.5).mean(), (dr[m] <= 1.5).mean()
    return 2 * r * p / max(r + p, 1e-9)


def frc(a, b, lo=0.125, hi=0.40, width=0.025):
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A, B = np.fft.fft2((a - a.mean()) * w), np.fft.fft2((b - b.mean()) * w)
    fr = np.hypot(np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None])
    vals = []
    for f0 in np.arange(lo, hi, width):
        k = (fr > f0) & (fr <= f0 + width)
        vals.append((A[k] * B[k].conj()).sum().real / np.sqrt((abs(A[k]) ** 2).sum() * (abs(B[k]) ** 2).sum()))
    return float(np.mean(vals))


def segmentation(hr, images, tis, k, n_init, n_init_independent):
    p99 = np.maximum(np.percentile(hr[tis], 99, axis=0), 1e-9)
    prep = lambda c, s: np.sqrt(np.clip(c[tis] / s, 0, 1))
    pca = PCA(10, random_state=0).fit(prep(hr, p99))
    ph = pca.transform(prep(hr, p99))
    km = KMeans(k, n_init=n_init, random_state=0).fit(ph)
    km_ind = KMeans(k, n_init=n_init_independent, random_state=0).fit(ph)
    out = {}
    for name, c in images.items():
        own = PCA(10, random_state=0).fit_transform(prep(c, np.maximum(np.percentile(c[tis], 99, axis=0), 1e-9)))
        out[name] = dict(ari=adjusted_rand_score(km.labels_, km.predict(pca.transform(prep(c, p99)))),
                         ari_independent=adjusted_rand_score(km_ind.labels_, KMeans(k, n_init=n_init_independent, random_state=0).fit_predict(own)))
    return out


# ---------------------------------------------------------------- per-channel evaluation
def channel_rows(h, images, tis, ch, frc_lo):
    h = h.astype(float)
    eh, th = edges(h, tis), fine_structures(h, tis)
    ring = ndi.binary_dilation(th, iterations=4) & ~ndi.binary_dilation(th, iterations=2) & tis
    rows = []
    for name, cube in images.items():
        s = cube[:, :, ch].astype(float)
        r = dict(channel=ch, method=name, boundary_f1=f1(eh, edges(s, tis), 1.0),
                 fine_f1=fine_f1(th, fine_structures(s, tis)) if th.sum() >= 30 else np.nan,
                 frc=frc(h, s, lo=frc_lo), pcc=np.corrcoef(h[tis], s[tis])[0, 1],
                 abundance_ratio=s[tis].mean() / max(h[tis].mean(), 1e-12))
        if th.sum() >= 30 and ring.sum() >= 30:
            ch_hr = h[th].mean() / max(h[ring].mean(), 1e-9)
            ch_s = s[th].mean() / max(s[ring].mean(), 1e-9)
            r['intensity_error'] = abs(s[th].mean() - h[th].mean()) / h[th].mean()
            r['contrast'] = (ch_s - 1) / (ch_hr - 1) if ch_hr > 1.02 else np.nan
        rows.append(r)
    return rows


def error_share(sr, hr, u, tis, factor, top=0.10):
    H, W = hr.shape[0] // factor, hr.shape[1] // factor
    bl = lambda a: a[:H * factor, :W * factor].reshape(H, factor, W, factor).mean((1, 3))
    T = bl(tis.astype(float)) > 0.5
    shares = []
    for k in range(hr.shape[2]):
        e = bl((sr[:, :, k].astype(float) - hr[:, :, k]) ** 2)[T]
        v = bl(u[:, :, k])[T]
        cs = np.cumsum(e[np.argsort(-v)]) / e.sum()
        shares.append(cs[int(top * len(v))])
    return float(np.mean(shares))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--hr', required=True, help='HR image cube .npy (height, width, channels)')
    ap.add_argument('--lr', help='LR image cube .npy; simulated from --hr if omitted')
    ap.add_argument('--sr', help='reconstruction on the HR grid .npy; computed with --weights if omitted')
    ap.add_argument('--weights', help='SwinMSI checkpoint (.pth)')
    ap.add_argument('--label', default=None, help='name of the reconstruction in the output (default SwinMSI or SR)')
    ap.add_argument('--tissue', help='boolean tissue mask .npy (height, width); derived from --hr if omitted')
    ap.add_argument('--top', type=int, default=50, help='number of channels to evaluate by structure score (0 = all)')
    ap.add_argument('--factor', type=int, default=4, help='scale factor (default 4)')
    ap.add_argument('--k', type=int, default=8, help='number of k-means clusters (default 8)')
    ap.add_argument('--n_init', type=int, default=10, help='k-means restarts, assignment to the HR clusters (default 10)')
    ap.add_argument('--n_init_independent', type=int, default=5, help='k-means restarts, independent clustering (default 5)')
    ap.add_argument('--tta', action='store_true', help='also compute the uncertainty share (needs --weights)')
    ap.add_argument('--out', default='feature_agreement', help='output prefix (default feature_agreement)')
    a = ap.parse_args()
    if a.sr is None and a.weights is None:
        ap.error('give --sr or --weights')
    if a.tta and a.weights is None:
        ap.error('--tta needs --weights')
    f = a.factor

    hr = np.load(a.hr).astype(np.float32)
    hr = hr[:hr.shape[0] // f * f, :hr.shape[1] // f * f]
    if a.top > 0 and a.top < hr.shape[2]:
        idx = np.sort(np.argsort([-structure_score(hr[:, :, k]) for k in range(hr.shape[2])])[:a.top])
    else:
        idx = np.arange(hr.shape[2])
    hr = hr[:, :, idx]
    lr = (np.load(a.lr).astype(np.float32)[:, :, idx] if a.lr else simulate_lr(hr, f))[:hr.shape[0] // f, :hr.shape[1] // f]
    if lr.shape[:2] != (hr.shape[0] // f, hr.shape[1] // f):
        sys.exit(f'LR shape {lr.shape[:2]} does not match HR shape {hr.shape[:2]} / {f}')
    tis = np.load(a.tissue).astype(bool)[:hr.shape[0], :hr.shape[1]] if a.tissue else tissue_of(hr)
    model = SwinMSI(a.weights, f) if a.weights else None
    label = a.label or ('SR' if a.sr else 'SwinMSI')
    sr = np.load(a.sr).astype(np.float32)[:hr.shape[0], :hr.shape[1]][:, :, idx] if a.sr else model(lr, hr.shape)
    images = {'LR': np.repeat(np.repeat(lr, f, 0), f, 1), 'Bicubic': bicubic(lr, f)[:hr.shape[0], :hr.shape[1]], label: sr}
    print(f'HR {hr.shape[0]} x {hr.shape[1]}, {len(idx)} channels, {int(tis.sum())} tissue pixels')

    rows = []
    for k in range(hr.shape[2]):
        for r in channel_rows(hr[:, :, k], images, tis, k, 0.5 / f):
            r['input_channel'] = int(idx[k])
            rows.append(r)
    D = pd.DataFrame(rows)
    seg = segmentation(hr, images, tis, a.k, a.n_init, a.n_init_independent)
    S = D.groupby('method', sort=False).mean(numeric_only=True).drop(columns=['channel', 'input_channel'])
    for name, v in seg.items():
        for key, val in v.items():
            S.loc[name, key] = val
    if a.tta:
        S.loc[label, 'error_share_top10'] = error_share(sr, hr, model.tta_std(lr), tis, f)
    D.to_csv(f'{a.out}_perchannel.csv', index=False)
    S.to_csv(f'{a.out}_summary.csv')

    print(f"\n{'':32s}" + ''.join(f'{m:>10s}' for m in S.index))
    for key, title, scale in COLUMNS:
        if key in S.columns and S[key].notna().any():
            print(f'{title:32s}' + ''.join(f'{v * scale:10.3f}' if pd.notna(v) else f'{"-":>10s}' for v in S[key]))
    print(f'\nwritten: {a.out}_perchannel.csv, {a.out}_summary.csv')


if __name__ == '__main__':
    main()
