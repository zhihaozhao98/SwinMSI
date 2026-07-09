# -*- coding: utf-8 -*-
"""
End-to-end inference + adjacent-slice registration + MOSR Top-50 evaluation
for *real* LR/HR measurement pairs (not synthesized via PSF+bicubic).

Use case: DESI 200 um (LR) and DESI 50 um (HR) measured on two adjacent
tissue sections (10 um thick each, < 50 um apart). The two cubes share the
same m/z reference list but are NOT pixel-aligned, so we cannot directly
compute PSNR -- we must first geometrically register the model's SR output
to the HR ground-truth cube.

Pipeline:
    LR cube (200 um real measurement)
        -- model (SwinIR / ResShift / bicubic) -->
    SR cube (50 um scale, in LR's geometric frame)
        -- SimpleITK affine + B-spline registration via anchor lipid m/z -->
    SR_aligned cube (geometrically aligned to HR)
        -- apply_superres_unet.evaluate_hr_cube(SR_aligned, HR, top_k=50) -->
    PSNR / SSIM / PCC / LPIPS  (IDENTICAL protocol to paper Table 1)

Following MEISTER (Xie et al., Nat. Methods 2024) for the affine + B-spline
two-step registration. Following MOSR / RSR-MSI for the honest caveat that
PSNR absolute values on adjacent-slice data are intrinsically lower
(typically 12-18 dB vs. 25 dB for in-slice downsampling) due to biological
variability between sections -- but relative model rankings remain valid.

Created 2026-05-23.
"""
# --- repo-root path bootstrap (auto-added for the train/evaluation/preprocess layout) ---
import os as _os, sys as _sys
_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
# --- end bootstrap ---

import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

# ----------------------------------------------------------------------------
# Project paths
# IMPORTANT: only the MSI project dir goes on sys.path here. The ResShift dir
# also contains a top-level `models` package that would shadow this project's
# `models` and break `apply_superres_unet`'s imports. ResShift's path is added
# lazily inside load_resshift() (and only when --model resshift is used).
# ----------------------------------------------------------------------------
RESSHIFT_DIR = os.environ.get('RESSHIFT_DIR', '')  # optional ResShift baseline: set this env var to use --model resshift
MSI_DIR      = os.path.dirname(os.path.abspath(__file__))
if MSI_DIR not in sys.path:
    sys.path.insert(0, MSI_DIR)

# Borrow IO / evaluation / save / plot from apply_superres_unet
import apply_superres_unet as A   # noqa: E402
from preprocess.register_msi import register_cubes, apply_transform_to_cube  # noqa: E402


# ============================================================================
# Default anchor m/z (DESI on rodent brain & kidney)
# These lipids are stable + show strong anatomical contrast.
# ============================================================================
DEFAULT_ANCHORS = {
    'brain':  [760.5851, 888.6221],   # PC 34:1, Sulfatide ST 24:1
    'kidney': [786.6007, 524.3717],   # PC 36:2, lyso-PC 18:0
}


# ============================================================================
# Model loaders (SwinIR / ResShift / bicubic)
# ============================================================================
def load_swinir(ckpt_path, device):
    """Reuse apply's load_model for SwinIR/UNet (it figures out arch from ckpt)."""
    model, *_ = A.load_model(ckpt_path, device)
    return model


def load_resshift(ckpt_path, cfg_path, sf, device):
    """Build the ResShift wrapper that mimics a SwinIR forward interface,
    so it plugs into apply_model_to_image with no further changes.
    Identical to apply_resshift_msi.ResShiftWrapper.
    """
    # Add ResShift to path lazily (kept off sys.path at import time so it does
    # not shadow this project's `models` package).
    if RESSHIFT_DIR not in sys.path:
        sys.path.insert(0, RESSHIFT_DIR)
    # Clear any cached MSI 'models' module so ResShift can import its own
    for k in list(sys.modules.keys()):
        if k == 'models' or k.startswith('models.'):
            del sys.modules[k]
    from utils import util_common, util_net   # ResShift utils

    class ResShiftWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            cfg = OmegaConf.load(cfg_path)
            self.base_diffusion = util_common.instantiate_from_config(cfg.diffusion)
            self.unet = util_common.instantiate_from_config(cfg.model).to(device).eval()
            state = torch.load(ckpt_path, map_location=device, weights_only=False)
            if isinstance(state, dict) and 'state_dict' in state:
                state = state['state_dict']
            util_net.reload_model(self.unet, state)
            for p in self.unet.parameters():
                p.requires_grad = False
            self.sf = int(sf)
            self.sr_factor = self.sf
            self.upscale_factor = self.sf

        def update_sr_factor(self, factor):
            pass

        @torch.no_grad()
        def forward(self, x):
            H_lr, W_lr = x.shape[-2:]
            H_hr, W_hr = H_lr * self.sf, W_lr * self.sf
            lq = F.interpolate(x, size=(H_hr, W_hr),
                               mode='bicubic', align_corners=False
                               ).clamp_(-1.0, 1.0)
            PAD = 64
            ph = (PAD - H_hr % PAD) % PAD
            pw = (PAD - W_hr % PAD) % PAD
            if ph or pw:
                lqp = F.pad(lq, (0, pw, 0, ph), mode='reflect')
            else:
                lqp = lq
            sr = self.base_diffusion.p_sample_loop(
                y=lqp, model=self.unet, first_stage_model=None,
                noise=None, noise_repeat=False, clip_denoised=True,
                denoised_fn=None, model_kwargs={'lq': lqp}, progress=False,
            ).clamp_(-1.0, 1.0)
            return sr[..., :H_hr, :W_hr]

    return ResShiftWrapper().to(device).eval()


class BicubicBaseline(nn.Module):
    """Plain bicubic upsampling; useful as the no-deep-learning baseline."""
    def __init__(self, sf=4):
        super().__init__()
        self.sf = int(sf)
        self.sr_factor = self.sf
        self.upscale_factor = self.sf

    def update_sr_factor(self, factor):
        pass

    @torch.no_grad()
    def forward(self, x):
        H, W = x.shape[-2:]
        return F.interpolate(x, size=(H * self.sf, W * self.sf),
                             mode='bicubic', align_corners=False
                             ).clamp_(-1.0, 1.0)


# ============================================================================
# Main
# ============================================================================
def parse_args():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Real-LR/real-HR adjacent-slice MSI SR evaluation.')

    # --- data ---
    ap.add_argument('--lr_npy',   default=None,
                    help='LR _matrix.npy (200 um real measurement); not needed '
                         'with --self_downsample')
    ap.add_argument('--lr_imzml', required=True,
                    help='LR .imzML (used as save_imzml coord template)')
    ap.add_argument('--hr_npy',   required=True,
                    help='HR _matrix.npy (50 um adjacent-slice real measurement)')
    ap.add_argument('--cmz',      required=True,
                    help='Reference m/z npy (cmz.npy)')

    # --- model ---
    ap.add_argument('--model',
                    choices=['swinir', 'unet', 'bbdm', 'ddpm', 'resshift', 'bicubic'],
                    required=True,
                    help='swinir/unet/bbdm/ddpm all load via load_model '
                         '(auto-detect arch); resshift/bicubic special-cased')
    ap.add_argument('--ckpt', default=None,
                    help='Model ckpt (required for swinir / resshift)')
    ap.add_argument('--resshift_cfg', default=None,
                    help='ResShift training yaml (resshift only)')

    # --- registration ---
    ap.add_argument('--organ', choices=['brain', 'kidney', 'custom'],
                    default='brain',
                    help='Auto-selects anchor m/z; "custom" requires --anchor_mzs')
    ap.add_argument('--anchor_mzs', type=str, default=None,
                    help='Override anchor m/z list, comma-separated '
                         '(e.g. "760.5851,888.6221")')
    ap.add_argument('--use_bspline', action='store_true',
                    help='Opt in to B-spline (local elastic) refinement on top of '
                         'the affine. Default OFF: the reported real-data results '
                         'use affine only, with NO deformable warp (Method S1; see '
                         'preprocess/register_ecc.py). B-spline is exploratory only.')
    ap.add_argument('--bspline_grid', type=int, default=8,
                    help='B-spline NxN control grid resolution')
    ap.add_argument('--anchor_tol', type=float, default=0.15,
                    help='anchor m/z matching tolerance (Da); 0.15 covers the '
                         'Waters lock-mass calibration offset (~0.06-0.13 Da)')
    ap.add_argument('--reg_mode', choices=['none', 'tic', 'mz'], default='tic',
                    help='none = resize only (no geometric reg, SpiDe-Sr/MOSR '
                         'style); tic = TIC-driven (default); mz = anchor m/z')
    ap.add_argument('--reg_only', action='store_true',
                    help='stop after registration + QC image (skip the slow '
                         'evaluation); use for fast registration tuning')
    ap.add_argument('--fast_eval', action='store_true',
                    help='skip the slow LPIPS/NIQE metrics; report only '
                         'PSNR/SSIM/PCC/MAE/MSE (much faster, good for '
                         'relative model comparison)')
    ap.add_argument('--self_downsample', action='store_true',
                    help='FAIR real-tissue test: ignore --lr_npy and instead '
                         'build LR by PSF+bicubic downsampling the real HR '
                         '(same slice -> perfect alignment, no registration). '
                         'Tests model generalization to real DESI tissue.')

    # --- inference ---
    ap.add_argument('--sf', type=int, default=4)
    ap.add_argument('--batch_size', type=int, default=4)

    # --- output ---
    ap.add_argument('--out_dir', required=True,
                    help='Output directory; SR.imzML / CSVs / plots go here')
    ap.add_argument('--verbose_reg', action='store_true',
                    help='Print per-iteration registration log')

    return ap.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out_dir, exist_ok=True)

    if args.self_downsample:
        # LR is synthesized from HR -> same grid -> no registration needed.
        args.reg_mode = 'none'
        print('[self_downsample] reg_mode forced to "none" (perfect alignment).')
    elif args.lr_npy is None:
        raise ValueError('--lr_npy is required unless --self_downsample is set')

    # ------------------------------------------------------------------
    # Anchor m/z resolution
    # ------------------------------------------------------------------
    if args.anchor_mzs:
        anchors = [float(x) for x in args.anchor_mzs.split(',')]
    else:
        if args.organ == 'custom':
            raise ValueError('--anchor_mzs required when --organ=custom')
        anchors = DEFAULT_ANCHORS[args.organ]
    print('=' * 70)
    print(f'[init] organ={args.organ}  anchor m/z = {anchors}')
    print(f'[init] model={args.model}  sf={args.sf}  device={device}')
    print('=' * 70)

    # ------------------------------------------------------------------
    # Build the model
    # ------------------------------------------------------------------
    print(f'\n[1/7] loading model ({args.model})...')
    if args.model in ('swinir', 'unet', 'bbdm', 'ddpm'):
        # All of these load via apply_superres_unet.load_model, which auto-
        # detects the architecture (SwinIR / U-Net regression, or BBDM /
        # conditional-DDPM DiffusionSuperResolution) from the ckpt config.
        # apply_model_to_image then auto-selects regression vs diffusion sampling.
        if not args.ckpt:
            raise ValueError(f'--ckpt required for {args.model}')
        model = load_swinir(args.ckpt, device)
    elif args.model == 'resshift':
        if not args.ckpt or not args.resshift_cfg:
            raise ValueError('--ckpt and --resshift_cfg required for resshift')
        model = load_resshift(args.ckpt, args.resshift_cfg, args.sf, device)
    else:  # bicubic
        model = BicubicBaseline(sf=args.sf).to(device).eval()
    print(f'  model loaded.')

    # ------------------------------------------------------------------
    # Load LR and HR cubes (both m/z-aligned to cmz reference)
    # ------------------------------------------------------------------
    # cmz can be a .npy array or an R-exported _mz.txt (one m/z per line).
    if args.cmz.lower().endswith('.txt'):
        reference_mzs = np.loadtxt(args.cmz).astype(np.float64).ravel()
    else:
        reference_mzs = np.load(args.cmz)
    reference_mzs = np.sort(np.unique(reference_mzs))
    print(f'  cmz: {reference_mzs.shape[0]} reference m/z from {args.cmz}')
    print(f'\n[3/7] loading HR cube (with m/z alignment to cmz)...')
    hr_cube, hr_src = A.load_reference_cube_for_evaluation(
        args.hr_npy, reference_mzs)
    if hr_cube is None:
        raise RuntimeError(f'failed to load HR from {args.hr_npy}')
    print(f'  HR cube: {hr_cube.shape}  ({hr_src})')

    if args.self_downsample:
        # FAIR real-tissue test: build LR by PSF+bicubic downsampling the REAL
        # HR itself (same slice -> perfect alignment, no registration needed).
        # Isolates "does the model work on real DESI tissue" from the
        # adjacent-slice misalignment + degradation-gap confounds.
        from scipy.ndimage import gaussian_filter
        from skimage.transform import resize as sk_resize
        print(f'\n[2/7] --self_downsample: building LR from HR via '
              f'PSF(sigma=1)+bicubic /{args.sf} (perfect-alignment test)...')
        H, W, C = hr_cube.shape
        h2, w2 = H // args.sf, W // args.sf
        # crop HR so it is an exact multiple of sf (keeps SR<->HR grids aligned)
        hr_cube = hr_cube[:h2 * args.sf, :w2 * args.sf, :]
        lr_cube = np.zeros((h2, w2, C), dtype=np.float32)
        for c in range(C):
            blur = gaussian_filter(hr_cube[:, :, c].astype(np.float32),
                                   sigma=1.0, mode='reflect')
            lr_cube[:, :, c] = sk_resize(
                blur, (h2, w2), order=3, mode='reflect',
                anti_aliasing=False, preserve_range=True).astype(np.float32)
        lr_src = '(synthetic PSF+bicubic from real HR)'
        print(f'  LR cube (synthetic): {lr_cube.shape}   HR (cropped): {hr_cube.shape}')
    else:
        print(f'\n[2/7] loading LR cube (with m/z alignment to cmz)...')
        lr_cube, lr_src, _ = A.load_r_processed_data(
            args.lr_npy, target_mzs=reference_mzs, mz_tolerance=0.1)
        if lr_cube is None:
            raise RuntimeError(f'failed to load LR from {args.lr_npy}')
        print(f'  LR cube: {lr_cube.shape}  ({lr_src})')

    # ------------------------------------------------------------------
    # Inference: LR -> SR (in HR-resolution but in LR's geometric frame)
    # ------------------------------------------------------------------
    print(f'\n[4/7] running SR inference '
          f'(channel_sqrt norm + tiled forward, model={args.model})...')
    sr_cube = A.apply_model_to_image(
        model=model, lr_cube=lr_cube,
        patch_size=64, step=16, batch_size=args.batch_size,
        device=device, downsample_method='psf',
        downsample_factor=args.sf, norm_strategy='channel_sqrt',
    )
    print(f'  SR cube: {sr_cube.shape}')

    # Save the un-registered SR for archival
    sr_unaligned_path = os.path.join(args.out_dir, 'SR_unaligned.imzML')
    print(f'\n  saving un-registered SR -> {sr_unaligned_path}')
    A.save_imzml(sr_cube, reference_mzs, sr_unaligned_path,
                 args.lr_imzml, scale_factor=args.sf)

    # ------------------------------------------------------------------
    # Registration: SR -> HR (adjacent-slice geometric alignment)
    # ------------------------------------------------------------------
    if args.reg_mode == 'none':
        # No geometric registration: just resize SR to HR dims (SpiDe-Sr / MOSR
        # style). No distortion, but relies on the two slices being grossly
        # similar in framing.
        print(f'\n[5/7] reg_mode=none -> resizing SR ({sr_cube.shape[:2]}) '
              f'to HR dims ({hr_cube.shape[:2]}), no geometric alignment...')
        import torch.nn.functional as _F
        t = torch.from_numpy(sr_cube.transpose(2, 0, 1)).unsqueeze(0).float()
        t = _F.interpolate(t, size=hr_cube.shape[:2], mode='bilinear',
                           align_corners=False)
        sr_aligned = t.squeeze(0).numpy().transpose(1, 2, 0).astype(np.float32)
        fixed_anchor = hr_cube.astype(np.float32).sum(2)
        moving_anchor = sr_cube.astype(np.float32).sum(2)
        print(f'  SR_aligned: {sr_aligned.shape}')
    else:
        print(f'\n[5/7] registering SR to HR  '
              f'(mode={args.reg_mode}, '
              f'affine{"+B-spline" if args.use_bspline else " only (no B-spline, default)"})...')
        transform, reg_log, (fixed_anchor, moving_anchor) = register_cubes(
            moving_cube=sr_cube, fixed_cube=hr_cube,
            anchor_mzs=anchors, reference_mzs=reference_mzs,
            use_bspline=args.use_bspline,
            bspline_grid=args.bspline_grid,
            anchor_tol=args.anchor_tol,
            mode=args.reg_mode,
            verbose=args.verbose_reg,
        )
        print(f'  registration log: target={reg_log["anchor_mzs_used"]}  '
              f'bspline={reg_log["use_bspline"]}')

        print(f'\n  applying transform to all {sr_cube.shape[2]} m/z channels...')
        sr_aligned = apply_transform_to_cube(
            sr_cube, transform, hr_cube.shape, verbose=args.verbose_reg)
        print(f'  SR_aligned: {sr_aligned.shape}')

    # --- registration QC image: HR / SR-before / SR-after, side by side ---
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        sr_tic_after = sr_aligned.astype(np.float32).sum(axis=2)
        def _n(a):
            v = a[a > 0]
            vmax = np.percentile(v, 99) if v.size else 1.0
            return np.clip(a / max(vmax, 1e-8), 0, 1)
        fig, ax = plt.subplots(1, 3, figsize=(18, 5))
        ax[0].imshow(_n(fixed_anchor), cmap='hot'); ax[0].set_title('HR target (fixed)')
        ax[1].imshow(_n(moving_anchor), cmap='hot'); ax[1].set_title('SR before registration')
        ax[2].imshow(_n(sr_tic_after), cmap='hot'); ax[2].set_title('SR after registration (-> HR grid)')
        for a in ax: a.axis('off')
        qc = os.path.join(args.out_dir, 'registration_QC.png')
        fig.tight_layout(); fig.savefig(qc, dpi=120); plt.close(fig)
        print(f'  registration QC image -> {qc}')
    except Exception as e:
        print(f'  (QC image skipped: {e})')

    if args.reg_only:
        print('\n[reg_only] stopping after registration + QC image '
              '(evaluation skipped). Inspect registration_QC.png.')
        return

    sr_aligned_path = os.path.join(args.out_dir, 'SR_aligned.imzML')
    print(f'\n  saving aligned SR -> {sr_aligned_path}')
    A.save_imzml(sr_aligned, reference_mzs, sr_aligned_path,
                 args.lr_imzml, scale_factor=args.sf)

    # ------------------------------------------------------------------
    # Evaluation -- IDENTICAL protocol to paper Table 1
    # ------------------------------------------------------------------
    hq = not args.fast_eval   # fast_eval skips the slow LPIPS/NIQE metrics
    print(f'\n[6/7] evaluating (Top-50 protocol; '
          f'{"PSNR/SSIM/PCC only (fast)" if args.fast_eval else "full incl. LPIPS/NIQE"})...')
    print('  -- All Valid channels --')
    eval_all = A.evaluate_hr_cube(sr_aligned, hr_cube,
                                  calc_high_quality=hq, use_top_k=False)
    print('  -- Top 50 (structure-scored) channels --')
    eval_top = A.evaluate_hr_cube(sr_aligned, hr_cube,
                                  calc_high_quality=hq,
                                  use_top_k=True, top_k_num=50)

    A.print_eval_summary('All Valid', eval_all)
    A.print_eval_summary(
        f"Top-K ({eval_top.get('selection_tag', 'Top 50')})", eval_top)

    # ------------------------------------------------------------------
    # Persist all outputs
    # ------------------------------------------------------------------
    print(f'\n[7/7] writing outputs into {args.out_dir} ...')
    A.save_evaluation_csv(eval_all['channel_metrics'], reference_mzs,
                          sr_aligned_path, suffix='all_valid')
    A.save_evaluation_csv(eval_top['channel_metrics'], reference_mzs,
                          sr_aligned_path, suffix='topk')
    A.write_dual_eval_report(
        sr_aligned_path.replace('.imzML', '_evaluation.txt'),
        args.lr_imzml, sr_aligned_path, eval_all, eval_top)
    A.plot_channel_metrics(eval_all['channel_metrics'],
                           sr_aligned_path, label='All', tag='all_valid')
    A.plot_channel_metrics(eval_top['channel_metrics'],
                           sr_aligned_path, label='Top 50', tag='top_50')

    print('\n' + '=' * 70)
    print('DONE.')
    print(f'  SR_unaligned.imzML / SR_aligned.imzML in: {args.out_dir}')
    print(f'  SR_aligned_evaluation.txt + CSVs + violin plots also written.')
    print('=' * 70)
    print('\nNOTE for paper writing: PSNR/SSIM absolute values on adjacent-')
    print('slice data are intrinsically lower than in-slice downsampling')
    print('(typically PSNR 12-18 dB vs 25 dB). This is the inherent biological')
    print('variability between consecutive sections, not model failure -- see')
    print('MOSR (Liao et al., NMI 2023, Fig. 5) and RSR-MSI (Anal Chem 2025)')
    print('for prior precedent. Report relative model rankings + line-plot')
    print('intensity profiles to complement absolute metrics.')


if __name__ == '__main__':
    main()
