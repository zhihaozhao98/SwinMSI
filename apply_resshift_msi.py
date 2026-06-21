# -*- coding: utf-8 -*-
"""
ResShift inference + MOSR Top-50 evaluation for MSI data.

Wraps the trained ResShift residual-shifting diffusion model into a `nn.Module`
that looks exactly like the SwinIR/UNet regression models expected by
`apply_superres_unet.apply_model_to_image`, so the entire per-channel
normalization / tiled-inference / un-normalization / Top-50 evaluation /
CSV / violin-plot pipeline of the MSI project is reused verbatim.

Result: ResShift gets a row in the paper's Table 1 evaluated under the
exact same protocol as SwinIR / U-Net / BBDM / LDM / MOSR.

Run:
    python apply_resshift_msi.py \
        --lr_npy   <name>_downsampled_4_psf_matrix.npy \
        --lr_meta  <name>_downsampled_4_psf_metadata.csv \
        --lr_imzml <name>_downsampled_4_psf.imzML \
        --cmz      cmz.npy \
        --hr_npy   <name>_matrix.npy \
        --ckpt     path/to/resshift_ema_model.pth \
        --cfg      path/to/msi_resshift_x4.yaml \
        --out      resshift_results/SR.imzML
"""
import os
# Windows: avoid the libiomp5md.dll conflict between PyTorch and matplotlib/PIL.
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

# ----------------------------------------------------------------------------
# Make both projects importable.
# ----------------------------------------------------------------------------
MSI_DIR      = os.path.dirname(os.path.abspath(__file__))
if MSI_DIR not in sys.path:
    sys.path.insert(0, MSI_DIR)

# The MSI project's `apply_superres_unet.py`.
import apply_superres_unet as A  # noqa: E402

# Unload the MSI 'models' module so that ResShift can load its own 'models' package.
import sys
for k in list(sys.modules.keys()):
    if k == 'models' or k.startswith('models.'):
        del sys.modules[k]

RESSHIFT_DIR = r'G:\python\ResShift-journal'
if RESSHIFT_DIR not in sys.path:
    sys.path.insert(0, RESSHIFT_DIR)

# ResShift utilities (factory + state-dict loader)
from utils import util_common, util_net  # noqa: E402


# ============================================================================
# 1. ResShift wrapper that mimics the SwinIR/UNet model interface
# ============================================================================
class ResShiftWrapper(nn.Module):
    """Drop-in replacement that hides ResShift's 15-step sampling behind a
    plain `forward(lr)` call. `apply_model_to_image` only ever calls
    `model(lr_patch)`, so this is all the wrapping that is needed.

    Input  `x`:  [B, 1, H_lr, W_lr] tensor in channel_sqrt-normalized [-1, 1]
    Output `sr`: [B, 1, H_lr*sf, W_lr*sf] tensor in the same [-1, 1] space
    """
    def __init__(self, ckpt_path, cfg_path, sf=4, device='cuda:0'):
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
        # apply_model_to_image / tiled_inference_weighted read these
        self.sr_factor = self.sf
        self.upscale_factor = self.sf
        self._device = device
        print(f'[ResShiftWrapper] loaded: '
              f'{sum(p.numel() for p in self.unet.parameters())/1e6:.2f} M params, '
              f'sf={self.sf}, steps={cfg.diffusion.params.steps}')

    def update_sr_factor(self, factor):
        # Required by apply_model_to_image (L1139). ResShift's sf is baked into
        # the trained model + noise schedule, so we cannot truly retarget it
        # at inference time; just warn if a different factor is requested.
        factor = int(factor)
        if factor != self.sf:
            print(f'[ResShiftWrapper] WARN: requested sf={factor} but model '
                  f'was trained at sf={self.sf}; keeping sf={self.sf}.')
        self.sr_factor = self.sf
        self.upscale_factor = self.sf

    @torch.no_grad()
    def forward(self, x):
        # Match ResShift's training-time input convention: lq is bicubic-
        # upsampled to HR resolution before being fed to the diffusion process.
        H_lr, W_lr = x.shape[-2:]
        H_hr, W_hr = H_lr * self.sf, W_lr * self.sf
        lq = F.interpolate(x, size=(H_hr, W_hr),
                           mode='bicubic', align_corners=False).clamp_(-1.0, 1.0)

        # ResShift's UNetModelSwin uses Swin attention at every stage with 3
        # downsamples (channel_mult length 4) and window_size=8, so the input
        # MUST be a multiple of 8 * 2**3 = 64 in both H and W; otherwise
        # window_partition fails at the deepest stage (e.g. 60x48 -> 60/8=7.5).
        PAD_MULT = 64
        pad_h = (PAD_MULT - H_hr % PAD_MULT) % PAD_MULT
        pad_w = (PAD_MULT - W_hr % PAD_MULT) % PAD_MULT
        if pad_h or pad_w:
            lq_p = F.pad(lq, (0, pad_w, 0, pad_h), mode='reflect')
        else:
            lq_p = lq

        sr = self.base_diffusion.p_sample_loop(
            y=lq_p, model=self.unet, first_stage_model=None,
            noise=None, noise_repeat=False, clip_denoised=True,
            denoised_fn=None, model_kwargs={'lq': lq_p}, progress=False,
        ).clamp_(-1.0, 1.0)

        # Crop padding away.
        return sr[..., :H_hr, :W_hr]


# ============================================================================
# 2. R-mode LR cube loader (matrix.npy + metadata.csv -> [H, W, C])
# ============================================================================
def load_r_mode_cube(matrix_npy_path, metadata_csv_path):
    """Reconstruct an [H, W, C] ion-image cube from the R-export pair
    (`_matrix.npy` + `_metadata.csv`).
    """
    matrix = np.load(matrix_npy_path)      # [n_pixels, n_mz]
    meta = pd.read_csv(metadata_csv_path)
    if 'x' not in meta.columns or 'y' not in meta.columns:
        raise KeyError(f'metadata csv must contain x/y columns; got {list(meta.columns)}')
    xs = meta['x'].values.astype(np.int64)
    ys = meta['y'].values.astype(np.int64)
    if matrix.shape[0] != len(meta):
        raise ValueError(f'matrix rows ({matrix.shape[0]}) != metadata rows ({len(meta)})')

    x0, y0 = xs.min(), ys.min()
    H = int(ys.max() - y0 + 1)
    W = int(xs.max() - x0 + 1)
    C = int(matrix.shape[1])
    cube = np.zeros((H, W, C), dtype=np.float32)
    cube[ys - y0, xs - x0, :] = matrix.astype(np.float32, copy=False)
    return cube


# ============================================================================
# 3. Main
# ============================================================================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lr_npy',   required=True, help='LR _matrix.npy (R export)')
    ap.add_argument('--lr_meta',  required=True, help='LR _metadata.csv (R export)')
    ap.add_argument('--lr_imzml', required=True, help='LR .imzML (used as save_imzml coord template)')
    ap.add_argument('--cmz',      required=True, help='Reference m/z npy (cmz.npy)')
    ap.add_argument('--hr_npy',   required=True, help='HR reference _matrix.npy for evaluation')
    ap.add_argument('--ckpt',     required=True, help='ResShift EMA checkpoint (.pth)')
    ap.add_argument('--cfg',      required=True, help='ResShift training yaml')
    ap.add_argument('--out',      required=True, help='Output SR .imzML path')
    ap.add_argument('--sf',       type=int, default=4, help='Super-resolution factor (default 4)')
    ap.add_argument('--batch_size', type=int, default=4,
                    help='Channel batch size for tiled inference (lower if OOM)')
    return ap.parse_args()


def main():
    args = parse_args()
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    # ------------------------------------------------------------------
    # Build the ResShift wrapper
    # ------------------------------------------------------------------
    print('[1/6] building ResShift wrapper...')
    model = ResShiftWrapper(args.ckpt, args.cfg, sf=args.sf, device=device).to(device).eval()

    # ------------------------------------------------------------------
    # Load LR cube + reference m/z list
    # ------------------------------------------------------------------
    print('[2/6] loading LR cube (with m/z alignment to cmz reference)...')
    reference_mzs = np.load(args.cmz)
    # Use the MSI project's R-mode loader so that the LR cube is aligned to the
    # full cmz reference (8187 channels), exactly like the SwinIR pipeline does.
    # This guarantees SR cube and HR reference cube share the same channel axis,
    # which is required by `evaluate_hr_cube` for per-channel metric computation.
    try:
        lr_cube, lr_src, _ = A.load_r_processed_data(
            args.lr_npy, target_mzs=reference_mzs, mz_tolerance=0.1)
        if lr_cube is None:
            raise RuntimeError('load_r_processed_data returned None')
        print(f'  LR cube (mz-aligned): {lr_cube.shape}  from {lr_src}')
    except Exception as e:
        print(f'  load_r_processed_data failed ({e}); falling back to local reader')
        print(f'  WARNING: fallback path has no m/z alignment -> evaluation will fail')
        lr_cube = load_r_mode_cube(args.lr_npy, args.lr_meta)
        print(f'  LR cube (fallback, NOT aligned): {lr_cube.shape}')
    print(f'  LR intensity: min={lr_cube.min():.3f} max={lr_cube.max():.3f} '
          f'mean(nonzero)={lr_cube[lr_cube > 0].mean():.3f}')

    # ------------------------------------------------------------------
    # Run inference via the MSI project's pipeline
    # apply_model_to_image internally:
    #   - per-channel channel_sqrt normalization (matches training)
    #   - tiled 64x64 LR patch inference (calls model.forward)
    #   - per-channel un-normalization back to original intensity scale
    # ------------------------------------------------------------------
    print('[3/6] running per-channel ResShift inference '
          '(channel_sqrt norm + 64x64 tiled forward)...')
    hr_cube = A.apply_model_to_image(
        model=model,
        lr_cube=lr_cube,
        patch_size=64,
        step=16,
        batch_size=args.batch_size,
        device=device,
        downsample_method='psf',
        downsample_factor=args.sf,
        norm_strategy='channel_sqrt',
    )
    print(f'  SR cube: {hr_cube.shape}, '
          f'min={hr_cube.min():.3f} max={hr_cube.max():.3f}')

    # ------------------------------------------------------------------
    # Write SR.imzML using the original LR imzML as coordinate template
    # ------------------------------------------------------------------
    print(f'[4/6] saving SR.imzML -> {args.out}')
    A.save_imzml(hr_cube, reference_mzs, args.out, args.lr_imzml,
                 scale_factor=args.sf)

    # ------------------------------------------------------------------
    # Load HR reference cube and run the dual evaluation
    # (All Valid + Top-50 under the MOSR protocol)
    # ------------------------------------------------------------------
    print('[5/6] loading HR reference for evaluation...')
    hr_ref, hr_ref_src = A.load_reference_cube_for_evaluation(args.hr_npy, reference_mzs)
    if hr_ref is None:
        raise RuntimeError(f'Failed to load HR reference from {args.hr_npy}')
    print(f'  HR reference cube: {hr_ref.shape}  (loaded from {hr_ref_src})')

    print('[6/6] evaluating (this can take a few minutes)...')
    print('  -- All Valid channels --')
    eval_all = A.evaluate_hr_cube(hr_cube, hr_ref,
                                  calc_high_quality=True,
                                  use_top_k=False)
    print('  -- Top 50 (structure-scored) channels --')
    eval_top = A.evaluate_hr_cube(hr_cube, hr_ref,
                                  calc_high_quality=True,
                                  use_top_k=True,
                                  top_k_num=50)

    # ------------------------------------------------------------------
    # Report / persist
    # ------------------------------------------------------------------
    A.print_eval_summary('All Valid', eval_all)
    A.print_eval_summary(f"Top-K ({eval_top.get('selection_tag', 'Top 50')})", eval_top)

    A.save_evaluation_csv(eval_all['channel_metrics'], reference_mzs,
                          args.out, suffix='all_valid')
    A.save_evaluation_csv(eval_top['channel_metrics'], reference_mzs,
                          args.out, suffix='topk')

    eval_txt = args.out.replace('.imzML', '_evaluation.txt')
    A.write_dual_eval_report(eval_txt, args.lr_imzml, args.out, eval_all, eval_top)

    A.plot_channel_metrics(eval_all['channel_metrics'],
                           args.out, label='All', tag='all_valid')
    A.plot_channel_metrics(eval_top['channel_metrics'],
                           args.out, label='Top 50', tag='top_50')

    print('=' * 60)
    print('DONE. Files written next to', args.out)
    print('  SR cube .imzML')
    print('  SR_evaluation.txt          (PSNR/SSIM/PCC/LPIPS for All Valid + Top-50)')
    print('  SR_evaluation_details_*.csv')
    print('  SR_channel_metrics_*.png   (violin plots)')


if __name__ == '__main__':
    main()
