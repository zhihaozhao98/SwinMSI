# -*- coding: utf-8 -*-
"""
Single shared-affine ECC registration for the real adjacent-section evaluation.

This is the registration procedure described in Method S1 of the paper and used
for Figure 5c,d, Figure S3, and Table S6 (the real 200 um vs adjacent-section
50 um comparison).

The 200 um SR reconstruction (moving) and the 50 um HR image of the ADJACENT
section (fixed) come from two physically distinct tissue sections, so they cannot
be matched pixel-for-pixel. We therefore correct only the GLOBAL rigid/affine
misalignment introduced when the two sections are placed on the slide:

  * a SINGLE 2x3 affine transform W = [A | t] (6 DOF: translation, rotation,
    isotropic scale, shear) is estimated ONCE on the total-ion-current (TIC)
    image by maximizing the Enhanced Correlation Coefficient
    (OpenCV findTransformECC), then applied identically to every m/z channel of
    that method (so no channel is aligned to its own noise);
  * NO deformable / B-spline warp is used. A deformable warp would bend the SR
    image to agree with the HR pixel-for-pixel and thereby fabricate molecular
    distributions that are not present in the data. (preprocess/register_msi.py
    is a SEPARATE, exploratory Mattes-MI affine + optional B-spline utility that
    was NOT used for the reported results.)
  * the estimated transform is accepted only if it stays geometrically
    non-degenerate (|det A| ~ 1), preserves the tissue-outline Dice overlap, and
    increases the section-pair TIC correlation; otherwise a resize-only
    (identity) alignment is reported.

Typical use:
    info = register_shared_affine(hr_tic, sr_tic, out_hw=hr_tic.shape)
    for ch in sr_channels:                      # same W for every m/z channel
        ch_aligned = apply_affine(ch, info['warp'], hr_tic.shape)

Dependencies: numpy, opencv-python (matplotlib only for the optional QC figure).
"""
import os
import sys

# --- repo-root path bootstrap (consistent with the train/evaluation/preprocess layout) ---
_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)
# --- end bootstrap ---

import numpy as np
import cv2


def norm01(img):
    """Normalize to [0, 1] by the 99th percentile of the positive pixels."""
    v = img[img > 0]
    p = np.percentile(v, 99) if v.size else 1.0
    return np.clip(img / max(p, 1e-8), 0, 1).astype(np.float32)


def estimate_affine_ecc(hr_tic, sr_tic, motion='affine', iters=5000, eps=1e-7):
    """ECC registration: 2x3 warp aligning sr_tic (input) onto hr_tic (template).

    motion='affine'    -> 6 DOF (translation, rotation, scale, shear)
    motion='euclidean' -> rigid (translation + rotation only, det == 1)
    Returns (warp_matrix 2x3, correlation coefficient cc).
    """
    mode = cv2.MOTION_EUCLIDEAN if motion == 'euclidean' else cv2.MOTION_AFFINE
    tmpl = norm01(hr_tic)
    inp = norm01(sr_tic)
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, iters, eps)
    try:
        cc, warp = cv2.findTransformECC(tmpl, inp, warp, mode, crit, None, 5)
    except cv2.error as ex:
        print(f'  [reg] ECC failed ({ex}); falling back to identity')
        cc = float('nan')
    return warp, cc


def tissue_dice(a, b, frac=0.10):
    """Dice overlap of the tissue silhouettes (threshold at frac * p99 of each
    image). Outline-based, so it stays valid on low-texture / homogeneous organs
    where the intensity correlation R is uninformative."""
    def mask(img):
        v = img[img > 0]
        thr = frac * (np.percentile(v, 99) if v.size else 1.0)
        return img > thr
    ma, mb = mask(a), mask(b)
    inter = np.logical_and(ma, mb).sum()
    s = ma.sum() + mb.sum()
    return float(2.0 * inter / s) if s > 0 else 0.0


def apply_affine(img, warp, shape_hw, interp=cv2.INTER_LINEAR):
    """Apply the 2x3 warp to `img` by inverse mapping onto an H x W grid.

    interp:
        cv2.INTER_LINEAR  (default) reproduces the reported adjacent-section
                          metrics (Table S6);
        cv2.INTER_NEAREST keeps the ion-image pixels crisp for display and avoids
                          a second bilinear smoothing, as described for the
                          channel images in Method S1 / Figure S3.
    """
    H, W = shape_hw
    return cv2.warpAffine(img.astype(np.float32), warp, (W, H),
                          flags=interp + cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)


def register_shared_affine(hr_tic, sr_tic, motion='affine', out_hw=None,
                           det_range=(0.6, 1.6), dice_tol=0.02, r_margin=0.01):
    """End-to-end Method S1 registration on a TIC image pair.

    Estimates one shared affine W (sr_tic -> hr_tic) by ECC, then ACCEPTS it only
    if all three guards pass, otherwise falls back to identity (resize-only):
        (a) |det A| in det_range        -- geometrically non-degenerate
        (b) tissue-outline Dice not reduced by more than dice_tol
        (c) TIC correlation R increased by more than r_margin

    Returns a dict with the (possibly identity) warp, the accept flag, and the
    before/after R and Dice. Apply info['warp'] to every m/z channel with
    apply_affine(channel, info['warp'], out_hw).
    """
    H, W = out_hw if out_hw is not None else hr_tic.shape
    warp, cc = estimate_affine_ecc(hr_tic, sr_tic, motion=motion)

    def pcc(a, b):
        a = norm01(a).ravel()
        b = norm01(b).ravel()
        return float(np.corrcoef(a, b)[0, 1])

    r_before = pcc(hr_tic, sr_tic)
    sr_try = apply_affine(sr_tic, warp, (H, W))
    r_try = pcc(hr_tic, sr_try)
    dice_before = tissue_dice(hr_tic, sr_tic)
    dice_try = tissue_dice(hr_tic, sr_try)

    det = float(np.linalg.det(warp[:, :2]))
    det_ok = det_range[0] < det < det_range[1]
    dice_ok = dice_try >= dice_before - dice_tol
    r_ok = r_try > r_before + r_margin
    accept = bool(np.isfinite(cc) and det_ok and dice_ok and r_ok)

    if not accept:
        warp = np.eye(2, 3, dtype=np.float32)   # identity -> resize-only

    reason = '' if accept else (
        ('det ' if not det_ok else '')
        + ('dice ' if not dice_ok else '')
        + ('R ' if not r_ok else '') + 'fail')
    print(f'  shared {motion} ECC  cc={cc:.4f}  det={det:.3f}  '
          f'-> {"ACCEPTED" if accept else "REJECTED (resize-only)  [" + reason + "]"}')
    print(f'  TIC R    before={r_before:.4f}  after={(r_try if accept else r_before):.4f}')
    print(f'  TIC Dice before={dice_before:.4f}  after={(dice_try if accept else dice_before):.4f}')

    return {
        'warp': warp,
        'accepted': accept,
        'cc': cc,
        'det': det,
        'r_before': r_before,
        'r_after': r_try if accept else r_before,
        'dice_before': dice_before,
        'dice_after': dice_try if accept else dice_before,
        'reason': reason,
    }


def save_registration_viz(out_dir, tag, hr_tic, sr_before, sr_after,
                          r_before, r_after, roi=None):
    """QC figure (Figure S3): before/after registration -- a two-colour overlay
    (green = HR, magenta = SR; aligned tissue -> gray), an HR/SR checkerboard,
    and the SR TIC image, each annotated with the HR-SR correlation R."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    os.makedirs(out_dir, exist_ok=True)
    Hn = norm01(hr_tic); Bn = norm01(sr_before); An = norm01(sr_after)

    def overlay(hr, sr):  # green = HR (fixed), magenta = SR (moving); aligned -> gray
        return np.clip(np.dstack([sr, hr, sr]), 0, 1)

    def checker(hr, sr, tile=16):
        yy, xx = np.indices(hr.shape)
        par = ((xx // tile) + (yy // tile)) % 2
        return np.where(par == 0, hr, sr)

    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    rows = [('BEFORE', Bn, r_before), ('AFTER affine', An, r_after)]
    for ri, (lab, S, r) in enumerate(rows):
        ax[ri, 0].imshow(overlay(Hn, S), origin='lower', aspect='equal')
        ax[ri, 0].set_title(f'{lab}: overlay  (green=HR, magenta=SR)\n'
                            f'R(HR,SR)={r:.3f}', fontsize=12)
        ax[ri, 1].imshow(checker(Hn, S), cmap='hot', origin='lower',
                         aspect='equal', vmax=1.0)
        ax[ri, 1].set_title(f'{lab}: checkerboard HR/SR', fontsize=12)
        ax[ri, 2].imshow(S, cmap='hot', origin='lower', aspect='equal', vmax=1.0)
        ax[ri, 2].set_title(f'{lab}: SR TIC', fontsize=12)
        for a in ax[ri]:
            a.axis('off')
            if roi is not None:
                x0, x1, y0, y1 = roi
                a.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                            fill=False, edgecolor='cyan', lw=1.4, ls='--'))
    fig.suptitle(f'{tag}: shared affine registration (TIC), R {r_before:.3f}'
                 f' -> {r_after:.3f}', fontsize=14)
    fig.tight_layout()
    out = os.path.join(out_dir, f'{tag}_registration_before_after.png')
    fig.savefig(out, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'  saved registration viz -> {out}')
