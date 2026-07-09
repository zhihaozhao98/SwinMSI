# -*- coding: utf-8 -*-
"""
SimpleITK-based registration utility for MSI cubes (real adjacent-slice setting).

    NOTE -- EXPLORATORY / ALTERNATIVE UTILITY, NOT THE REPORTED METHOD.
    The paper's reported real-data results (Method S1; Figure 5c,d, Figure S3,
    Table S6) use a SINGLE global-affine ECC registration with NO deformable
    warp -- see preprocess/register_ecc.py. Method S1 deliberately avoids any
    deformable (B-spline) warp, which would locally bend the SR image to match
    the HR and fabricate molecular distributions not present in the data. The
    Mattes-MI affine + optional B-spline procedure below is provided only as an
    exploratory alternative; the B-spline (local elastic) refinement was NOT
    used for the reported results (evaluation runs with affine only / B-spline
    disabled).

Used to align a `moving_cube` (e.g. the SR output of a model in HR-scale frame)
to a `fixed_cube` (e.g. the ground-truth HR cube measured on an adjacent tissue
section) using 1-N anchor m/z channels with strong anatomical contrast.

Two-step strategy (following Xie et al., Nat. Methods 2024 = MEISTER):
    Step 1.  Affine                (global: translation + rotation + scale + shear)
    Step 2.  B-spline (optional)   (local elastic refinement, NxN control grid)

Similarity metric: Mattes mutual information, robust to intensity-scale
differences across channels and acquisitions.

Created 2026-05-23 for DESI 200um vs 50um adjacent-slice evaluation.
"""
# --- repo-root path bootstrap (auto-added for the train/evaluation/preprocess layout) ---
import os as _os, sys as _sys
_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
# --- end bootstrap ---

import numpy as np
import SimpleITK as sitk


# ============================================================================
# Helpers
# ============================================================================
def _cube_channel_to_sitk(arr2d):
    """Convert a (H, W) numpy array to a SimpleITK image with unit spacing."""
    arr = np.ascontiguousarray(arr2d.astype(np.float32))
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((1.0, 1.0))
    img.SetOrigin((0.0, 0.0))
    return img


def _find_mz_indices(target_mzs, reference_mzs, tol=0.05):
    """Find indices in `reference_mzs` whose m/z value is closest to each target."""
    ref = np.asarray(reference_mzs, dtype=np.float64)
    indices, used_mzs = [], []
    for mz in target_mzs:
        diff = np.abs(ref - float(mz))
        i = int(np.argmin(diff))
        if diff[i] <= tol:
            indices.append(i)
            used_mzs.append(float(ref[i]))
        else:
            print(f'  [register] WARN: m/z {mz:.4f} not found within +/- {tol} Da '
                  f'of any reference (closest={ref[i]:.4f}, diff={diff[i]:.4f}); skipped')
    return indices, used_mzs


def _robust_norm01(img2d):
    """Robust min-max to [0,1] using 1st/99th percentile."""
    img2d = img2d.astype(np.float32)
    lo, hi = float(np.percentile(img2d, 1.0)), float(np.percentile(img2d, 99.0))
    if hi > lo:
        return np.clip((img2d - lo) / (hi - lo), 0.0, 1.0)
    return np.zeros_like(img2d)


def _make_anchor_image(cube, channel_indices):
    """Combine anchor channels into one normalized 2D contrast image."""
    if not channel_indices:
        raise ValueError('No valid anchor m/z to build an anchor image.')
    out = np.zeros(cube.shape[:2], dtype=np.float32)
    for ci in channel_indices:
        out += _robust_norm01(cube[:, :, ci])
    return out / max(1, len(channel_indices))


def _make_tic_image(cube):
    """Total-ion-current composite image (sum over all m/z), robustly
    normalized. Far cleaner and more complete than any single lipid channel,
    so it gives more reliable mutual-information registration."""
    tic = cube.astype(np.float32).sum(axis=2)
    return _robust_norm01(tic)


# ============================================================================
# Registration steps
# ============================================================================
def _run_affine(fixed_img, moving_img, verbose=False):
    """2D affine registration via Mattes MI + RegularStepGradientDescent.
    Multi-resolution (4-2-1) for robustness.
    """
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.20, sitk.sitkWallClock)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4, numberOfIterations=300,
        gradientMagnitudeTolerance=1e-8)
    R.SetOptimizerScalesFromPhysicalShift()
    init = sitk.CenteredTransformInitializer(
        fixed_img, moving_img, sitk.AffineTransform(2),
        sitk.CenteredTransformInitializerFilter.GEOMETRY)
    R.SetInitialTransform(init, inPlace=False)
    R.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
    R.SetSmoothingSigmasPerLevel(smoothingSigmas=[2.0, 1.0, 0.0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    if verbose:
        R.AddCommand(sitk.sitkIterationEvent, lambda: print(
            f'    [affine] iter={R.GetOptimizerIteration():3d}  '
            f'metric={R.GetMetricValue():.6f}'))
    final_tx = R.Execute(fixed_img, moving_img)
    if verbose:
        print(f'  [register] affine done. metric={R.GetMetricValue():.6f}  '
              f'stop="{R.GetOptimizerStopConditionDescription()}"')
    return final_tx


def _run_bspline(fixed_img, moving_img, initial_transform, grid_size=8, verbose=False):
    """B-spline non-rigid registration on top of an affine initialization."""
    bspline = sitk.BSplineTransformInitializer(
        fixed_img, [grid_size, grid_size])

    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.20, sitk.sitkWallClock)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsLBFGSB(
        gradientConvergenceTolerance=1e-5, numberOfIterations=100,
        maximumNumberOfCorrections=5, maximumNumberOfFunctionEvaluations=1000,
        costFunctionConvergenceFactor=1e7)
    R.SetMovingInitialTransform(initial_transform)
    R.SetInitialTransform(bspline, inPlace=True)
    if verbose:
        R.AddCommand(sitk.sitkIterationEvent, lambda: print(
            f'    [bspline] iter={R.GetOptimizerIteration():3d}  '
            f'metric={R.GetMetricValue():.6f}'))
    final_bspline = R.Execute(fixed_img, moving_img)
    if verbose:
        print(f'  [register] B-spline done. metric={R.GetMetricValue():.6f}  '
              f'stop="{R.GetOptimizerStopConditionDescription()}"')

    composite = sitk.CompositeTransform([initial_transform, final_bspline])
    return composite


# ============================================================================
# Public API
# ============================================================================
def register_cubes(moving_cube, fixed_cube, anchor_mzs, reference_mzs,
                   use_bspline=True, bspline_grid=8, anchor_tol=0.05,
                   mode='tic', verbose=False):
    """Align `moving_cube` onto `fixed_cube`.

    Args:
        moving_cube:    ndarray [H_m, W_m, C] -- cube to be aligned (e.g. SR)
        fixed_cube:     ndarray [H_f, W_f, C] -- target cube (e.g. HR ground truth)
        anchor_mzs:     list[float] of m/z values (only used when mode='mz')
        reference_mzs:  ndarray [C] giving the m/z value of every channel
        use_bspline:    bool -- also run B-spline refinement after affine
        bspline_grid:   int  -- NxN B-spline control grid resolution
        anchor_tol:     float (Da) -- m/z matching tolerance
        mode:           'tic' (default; sum of all channels -- most robust) or
                        'mz' (use specific anchor m/z channels)
        verbose:        bool -- print per-iteration progress

    Returns:
        (sitk_transform, log_dict, (fixed_anchor2d, moving_anchor2d))
    """
    if moving_cube.shape[2] != fixed_cube.shape[2]:
        raise ValueError(
            f'channel mismatch: moving={moving_cube.shape[2]}, '
            f'fixed={fixed_cube.shape[2]}')
    if moving_cube.shape[2] != len(reference_mzs):
        raise ValueError(
            f'reference_mzs length ({len(reference_mzs)}) != channel count '
            f'({moving_cube.shape[2]})')

    if mode == 'tic':
        moving_anchor = _make_tic_image(moving_cube)
        fixed_anchor = _make_tic_image(fixed_cube)
        used_mzs, anchor_idx = ['TIC (all channels)'], None
        if verbose:
            print('  [register] registration target: TIC (sum of all channels)')
    else:
        anchor_idx, used_mzs = _find_mz_indices(anchor_mzs, reference_mzs,
                                                tol=anchor_tol)
        if not anchor_idx:
            raise ValueError(f'no usable anchor m/z among {anchor_mzs}')
        if verbose:
            print(f'  [register] anchor m/z used: {used_mzs}  '
                  f'(indices {anchor_idx})')
        moving_anchor = _make_anchor_image(moving_cube, anchor_idx)
        fixed_anchor = _make_anchor_image(fixed_cube, anchor_idx)

    if verbose:
        print(f'  [register] fixed anchor shape:  {fixed_anchor.shape}')
        print(f'  [register] moving anchor shape: {moving_anchor.shape}')

    fixed_img = _cube_channel_to_sitk(fixed_anchor)
    moving_img = _cube_channel_to_sitk(moving_anchor)

    if verbose:
        print('  [register] STEP 1: affine')
    affine_tx = _run_affine(fixed_img, moving_img, verbose=verbose)

    if use_bspline:
        if verbose:
            print(f'  [register] STEP 2: B-spline ({bspline_grid}x{bspline_grid} grid)')
        final_tx = _run_bspline(fixed_img, moving_img, affine_tx,
                                grid_size=bspline_grid, verbose=verbose)
    else:
        final_tx = affine_tx

    return final_tx, {
        'mode':            mode,
        'anchor_indices':  anchor_idx,
        'anchor_mzs_used': used_mzs,
        'use_bspline':     bool(use_bspline),
        'bspline_grid':    int(bspline_grid) if use_bspline else None,
    }, (fixed_anchor, moving_anchor)


def apply_transform_to_cube(moving_cube, transform, fixed_shape, verbose=False):
    """Resample every channel of `moving_cube` onto the grid of `fixed_shape`
    using the provided SimpleITK transform.

    Args:
        moving_cube:  ndarray [H_m, W_m, C]
        transform:    SimpleITK transform from `register_cubes`
        fixed_shape:  tuple (H_f, W_f, ...) -- output grid
        verbose:      bool

    Returns:
        ndarray [H_f, W_f, C] (float32)
    """
    H_f, W_f = int(fixed_shape[0]), int(fixed_shape[1])
    C = int(moving_cube.shape[2])
    out = np.zeros((H_f, W_f, C), dtype=np.float32)

    ref_img = _cube_channel_to_sitk(np.zeros((H_f, W_f), dtype=np.float32))
    log_step = max(1, C // 20)

    for c in range(C):
        mov = _cube_channel_to_sitk(moving_cube[:, :, c])
        res = sitk.Resample(mov, ref_img, transform,
                            sitk.sitkLinear, 0.0, mov.GetPixelID())
        out[:, :, c] = sitk.GetArrayFromImage(res)
        if verbose and (c + 1) % log_step == 0:
            print(f'    [resample] {c+1}/{C} channels')

    return out
