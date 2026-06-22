# --- repo-root path bootstrap (auto-added for the train/evaluation/preprocess layout) ---
import os as _os, sys as _sys
_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
# --- end bootstrap ---

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import math


class VGGPerceptualLoss(nn.Module):
    """VGG19 perceptual loss, computed in the same per-image p99-normalized [0,1]
    space used by the MOSR evaluation protocol (so it tracks the LPIPS metric)."""

    def __init__(self):
        super().__init__()
        try:
            vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.DEFAULT).features
        except Exception:
            vgg = torchvision.models.vgg19(pretrained=True).features

        self.blocks = nn.Sequential(*list(vgg.children())[:35]).eval()
        for p in self.blocks.parameters():
            p.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y):
        # expand single channel to three
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
            y = y.repeat(1, 3, 1, 1)

        x = x.clamp(min=0.0)
        y = y.clamp(min=0.0)

        # MOSR protocol: per-sample normalize by the target's p99 to [0, 1]
        B = y.shape[0]
        y_flat = y.reshape(B, -1)
        p_high = torch.quantile(y_flat.float(), 0.99, dim=1, keepdim=True)  # [B, 1]
        p_high = p_high.view(B, 1, 1, 1).clamp(min=1e-12).to(y.dtype)

        x_norm = (x / p_high).clamp(0.0, 1.0)
        y_norm = (y / p_high).clamp(0.0, 1.0)

        # ImageNet standardization
        x_vgg = (x_norm - self.mean) / self.std
        y_vgg = (y_norm - self.mean) / self.std

        loss = F.mse_loss(self.blocks(x_vgg), self.blocks(y_vgg))
        return loss


class TVLoss(nn.Module):
    """Total-variation loss (kept available; use a small weight to avoid extra blur)."""

    def __init__(self, weight=1.0):
        super(TVLoss, self).__init__()
        self.weight = weight

    def forward(self, x):
        batch_size = x.size(0)
        h_x = x.size(2)
        w_x = x.size(3)
        count_h = self._tensor_size(x[:, :, 1:, :])
        count_w = self._tensor_size(x[:, :, :, 1:])
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x - 1, :]), 2).sum()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x - 1]), 2).sum()
        return self.weight * 2 * (h_tv / count_h + w_tv / count_w) / batch_size

    def _tensor_size(self, t):
        return t.size(1) * t.size(2) * t.size(3)


def fft_loss(pred, target):
    """L1 difference of the magnitude spectra (frequency-domain consistency)."""
    pred = pred.float()
    target = target.float()
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
        target = target.unsqueeze(1)
    return F.l1_loss(
        torch.abs(torch.fft.rfft2(pred, norm='ortho')),
        torch.abs(torch.fft.rfft2(target, norm='ortho'))
    )


def _gaussian_window(window_size: int, sigma: float, device, dtype):
    coords = torch.arange(window_size, dtype=dtype, device=device) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g.unsqueeze(1) @ g.unsqueeze(0)  # [W, W]
    return window_2d.unsqueeze(0).unsqueeze(0)   # [1, 1, W, W]


_ssim_window_cache = {}


def ssim_map(pred, target, window_size=11, sigma=1.5, data_range=1.0):
    """SSIM map [B,1,H,W], values in [-1, 1]. Inputs should share a similar scale."""
    assert pred.shape == target.shape, f"ssim shape mismatch: {pred.shape} vs {target.shape}"
    device = pred.device
    dtype = pred.dtype
    C = pred.shape[1]

    key = (window_size, sigma, device, dtype, C)
    if key not in _ssim_window_cache:
        w = _gaussian_window(window_size, sigma, device, dtype)
        w = w.repeat(C, 1, 1, 1)  # depthwise
        _ssim_window_cache[key] = w
    window = _ssim_window_cache[key]

    pad = window_size // 2
    mu1 = F.conv2d(pred, window, padding=pad, groups=C)
    mu2 = F.conv2d(target, window, padding=pad, groups=C)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(pred * pred, window, padding=pad, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=C) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=pad, groups=C) - mu1_mu2

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    ssim_n = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    ssim_d = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    sm = ssim_n / (ssim_d + 1e-12)
    sm = torch.nan_to_num(sm, nan=0.0, posinf=1.0, neginf=-1.0)
    return sm.clamp(-1.0, 1.0)


def ssim_loss(pred, target, mask=None, window_size=11, sigma=1.5):
    """1 - SSIM, computed in a log1p-compressed space (MSI intensities have a huge
    dynamic range that would otherwise let peaks dominate SSIM)."""
    p = torch.log1p(pred.clamp(min=0.0)) / 15.0
    t = torch.log1p(target.clamp(min=0.0)) / 15.0
    sm = ssim_map(p, t, window_size=window_size, sigma=sigma, data_range=1.0)
    if mask is not None:
        sm = sm * mask
        out = 1.0 - sm.sum() / (mask.sum() + 1e-8)
    else:
        out = 1.0 - sm.mean()
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


_sobel_kernel_cache = {}


def _sobel_kernels(device, dtype):
    key = (device, dtype)
    if key in _sobel_kernel_cache:
        return _sobel_kernel_cache[key]
    kx = torch.tensor([[-1., 0., 1.],
                       [-2., 0., 2.],
                       [-1., 0., 1.]], device=device, dtype=dtype).view(1, 1, 3, 3)
    ky = torch.tensor([[-1., -2., -1.],
                       [ 0.,  0.,  0.],
                       [ 1.,  2.,  1.]], device=device, dtype=dtype).view(1, 1, 3, 3)
    _sobel_kernel_cache[key] = (kx, ky)
    return kx, ky


def sobel_gradient(x):
    """Return (gx, gy), same shape as x."""
    kx, ky = _sobel_kernels(x.device, x.dtype)
    C = x.shape[1]
    if C > 1:
        kx = kx.repeat(C, 1, 1, 1)
        ky = ky.repeat(C, 1, 1, 1)
    gx = F.conv2d(x, kx, padding=1, groups=C)
    gy = F.conv2d(x, ky, padding=1, groups=C)
    return gx, gy


def gradient_loss(pred, target, mask=None):
    """L1 difference of Sobel gradients (penalizes blurry predictions), in log1p space."""
    p = torch.log1p(pred.clamp(min=0.0))
    t = torch.log1p(target.clamp(min=0.0))
    gx_p, gy_p = sobel_gradient(p)
    gx_t, gy_t = sobel_gradient(t)
    diff = torch.abs(gx_p - gx_t) + torch.abs(gy_p - gy_t)
    if mask is not None:
        out = (diff * mask).sum() / (mask.sum() + 1e-8)
    else:
        out = diff.mean()
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def charbonnier_loss(pred, target, mask=None, eps=1e-3):
    """Charbonnier loss sqrt((pred-target)^2 + eps^2): a smooth L1 variant widely used in SR."""
    diff = pred - target
    loss = torch.sqrt(diff * diff + eps * eps)
    if mask is not None:
        return (loss * mask).sum() / (mask.sum() + 1e-8)
    return loss.mean()


def _gaussian_blur_3x3(x):
    """3x3 Gaussian smoothing (anti-aliasing before downsampling)."""
    C = x.shape[1]
    k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]], device=x.device, dtype=x.dtype) / 16.0
    k = k.view(1, 1, 3, 3).repeat(C, 1, 1, 1)
    return F.conv2d(x, k, padding=1, groups=C)


def laplacian_pyramid_loss(pred, target, mask=None, num_levels=4):
    """Multi-scale L1 (LapSRN-style); higher scales get larger weights to force the
    model to learn high-frequency detail."""
    p = torch.log1p(pred.clamp(min=0.0))
    t = torch.log1p(target.clamp(min=0.0))
    m = mask

    losses = []
    weights = [1.0, 0.5, 0.25, 0.125][:num_levels]
    for i, w in enumerate(weights):
        diff = torch.abs(p - t)
        if m is not None:
            losses.append(w * ((diff * m).sum() / (m.sum() + 1e-8)))
        else:
            losses.append(w * diff.mean())

        if i < num_levels - 1:
            # anti-alias then stride-2 downsample
            p = _gaussian_blur_3x3(p)
            t = _gaussian_blur_3x3(t)
            p = F.avg_pool2d(p, kernel_size=2, stride=2)
            t = F.avg_pool2d(t, kernel_size=2, stride=2)
            if m is not None:
                m = F.avg_pool2d(m, kernel_size=2, stride=2)
                m = (m > 0.5).float()

    total = torch.stack(losses).sum() / sum(weights)
    return total


def fft_amp_loss(pred, target, mask=None):
    """L1 on the magnitude spectrum in log1p space (directly exposes blur as lost
    high-frequency power)."""
    p = torch.log1p(pred.clamp(min=0.0))
    t = torch.log1p(target.clamp(min=0.0))
    if mask is not None:
        p = p * mask
        t = t * mask
    P = torch.abs(torch.fft.rfft2(p, norm='ortho'))
    T = torch.abs(torch.fft.rfft2(t, norm='ortho'))
    return F.l1_loss(P, T)


# MOSR-aligned losses: computed in the per-sample p99-normalized [0,1] space so the
# training gradient points directly at the evaluation metrics.
def _mosr_normalize(pred, target, p=0.99, eps=1e-12):
    """Normalize like evaluate_model.calculate_metrics (mosr branch): per-sample,
    by the target's p-quantile, to [0, 1]. Returns (pred_01, target_01)."""
    B = target.shape[0]
    t_flat = target.reshape(B, -1).float()
    t_flat = t_flat.clamp(min=0.0)
    p_high = torch.quantile(t_flat, p, dim=1, keepdim=True)  # [B, 1]
    p_high = p_high.view(B, *([1] * (target.dim() - 1))).clamp(min=eps).to(target.dtype)
    pred_01 = (pred.clamp(min=0.0) / p_high).clamp(0.0, 1.0)
    target_01 = (target.clamp(min=0.0) / p_high).clamp(0.0, 1.0)
    return pred_01, target_01


def charbonnier_loss_mosr(pred, target, mask=None, eps=1e-3):
    """Charbonnier in MOSR [0,1] space (matches the evaluation MAE/MSE/PSNR scale)."""
    p01, t01 = _mosr_normalize(pred, target)
    diff = p01 - t01
    loss = torch.sqrt(diff * diff + eps * eps)
    if mask is not None:
        return (loss * mask).sum() / (mask.sum() + 1e-8)
    return loss.mean()


def ssim_loss_mosr(pred, target, mask=None, window_size=11, sigma=1.5):
    """SSIM loss in MOSR [0,1] space (matches the evaluation SSIM)."""
    p01, t01 = _mosr_normalize(pred, target)
    sm = ssim_map(p01, t01, window_size=window_size, sigma=sigma, data_range=1.0)
    if mask is not None:
        sm = sm * mask
        out = 1.0 - sm.sum() / (mask.sum() + 1e-8)
    else:
        out = 1.0 - sm.mean()
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def gradient_loss_mosr(pred, target, mask=None):
    """Sobel gradient L1 in MOSR [0,1] space."""
    p01, t01 = _mosr_normalize(pred, target)
    gx_p, gy_p = sobel_gradient(p01)
    gx_t, gy_t = sobel_gradient(t01)
    diff = torch.abs(gx_p - gx_t) + torch.abs(gy_p - gy_t)
    if mask is not None:
        out = (diff * mask).sum() / (mask.sum() + 1e-8)
    else:
        out = diff.mean()
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# lazily-loaded singletons
_vgg_instance = None
_tv_instance = None


def compute_loss(pred, target, mask=None, loss_type='comprehensive', **kwargs):
    """Final-model regression loss. By default (fast_path) only Charbonnier, SSIM,
    gradient and downsampling-consistency are computed; the heavier VGG / Laplacian /
    FFT / MaxErr / MOSR terms are skipped (their weights are 0). The returned total
    is a single Charbonnier term; loss_dict reports every component for logging."""
    global _vgg_instance, _tv_instance

    no_perceptual = bool(kwargs.get('no_perceptual', False))
    # fast_path skips the zero-weight heavy terms (~60% faster); set False to monitor MOSR terms
    fast_path = bool(kwargs.get('fast_path', True))
    device = pred.device

    pred = torch.nan_to_num(pred, nan=0.0, posinf=1e4, neginf=-1e4)
    target = torch.nan_to_num(target, nan=0.0, posinf=1e4, neginf=-1e4)

    need_vgg = (not fast_path) and (not no_perceptual)
    if need_vgg:
        if _vgg_instance is None:
            _vgg_instance = VGGPerceptualLoss().to(device).eval()
        elif next(_vgg_instance.parameters()).device != device:
            _vgg_instance = _vgg_instance.to(device)

    if _tv_instance is None:
        _tv_instance = TVLoss().to(device)

    if mask is None:
        if target.dim() == 4 and target.size(1) > 1:
            mask = (torch.mean(target, dim=1, keepdim=True) > -0.9).float()
        else:
            mask = (target > -0.9).float()

    loss_dict = {}
    valid_pixels = mask.sum()
    pred_masked = pred * mask
    target_masked = target * mask

    # 1. Charbonnier: pixel fidelity
    char_l = charbonnier_loss(pred, target, mask=mask)
    loss_dict['Char'] = char_l.item()
    # keep the MAE key (downstream early-stopping reads it); it now stores Charbonnier
    loss_dict['MAE'] = char_l.item()

    # 2. SSIM
    ssim_l = ssim_loss(pred_masked, target_masked, mask=mask)
    loss_dict['SSIM'] = ssim_l.item()

    # 3. gradient (anti-blur)
    grad_l = gradient_loss(pred_masked, target_masked, mask=mask)
    loss_dict['Grad'] = grad_l.item()

    # heavy terms: skipped under fast_path (their weights are 0)
    if fast_path:
        zero_t = torch.zeros((), device=device, dtype=pred.dtype)
        lap_l = zero_t
        fft_l = zero_t
        vgg_l = zero_t
        max_loss = zero_t
        loss_dict['LapLoss'] = 0.0
        loss_dict['FFT'] = 0.0
        loss_dict['Per'] = 0.0
        loss_dict['MaxErr'] = 0.0
    else:
        # 4. Laplacian pyramid
        lap_l = laplacian_pyramid_loss(pred_masked, target_masked, mask=mask, num_levels=4)
        loss_dict['LapLoss'] = lap_l.item()

        # 5. FFT magnitude
        fft_l = fft_amp_loss(pred_masked, target_masked, mask=mask)
        loss_dict['FFT'] = fft_l.item()

        # 6. VGG perceptual
        if no_perceptual:
            vgg_l = torch.zeros((), device=device, dtype=pred.dtype)
        else:
            vgg_l = _vgg_instance(pred_masked, target_masked)
        loss_dict['Per'] = vgg_l.item()

        # 7. max-error
        if pred.numel() > 0:
            pred_max = pred_masked.amax(dim=(2, 3))
            target_max = target_masked.amax(dim=(2, 3))
            max_loss = F.l1_loss(pred_max, target_max)
        else:
            max_loss = torch.tensor(0.0, device=pred.device)
        loss_dict['MaxErr'] = max_loss.item()

    # 8. downsampling consistency
    pred_down = F.avg_pool2d(pred_masked, kernel_size=4, stride=4)
    target_down = F.avg_pool2d(target_masked, kernel_size=4, stride=4)
    down_loss = F.l1_loss(pred_down, target_down)
    loss_dict['DownCons'] = down_loss.item()

    # deprecated, kept to avoid downstream KeyError
    loss_dict['TV'] = 0.0
    loss_dict['CELoss'] = 0.0

    # MOSR-aligned terms (monitoring only, not added to total); skipped under fast_path
    if fast_path:
        loss_dict['CharMOSR'] = 0.0
        loss_dict['SSIMMOSR'] = 0.0
        loss_dict['GradMOSR'] = 0.0
    else:
        char_mosr = charbonnier_loss_mosr(pred, target, mask=mask)
        ssim_mosr = ssim_loss_mosr(pred_masked, target_masked, mask=mask)
        grad_mosr = gradient_loss_mosr(pred_masked, target_masked, mask=mask)
        loss_dict['CharMOSR'] = char_mosr.item()
        loss_dict['SSIMMOSR'] = ssim_mosr.item()
        loss_dict['GradMOSR'] = grad_mosr.item()

    # final model uses a single Charbonnier term
    total = (1.00 * char_l)
    total = torch.nan_to_num(total, nan=0.0, posinf=1e4, neginf=-1e4)

    return total, loss_dict


class GANLoss(nn.Module):
    """Adversarial loss container for the optional --gan mode. Supports
    'hinge' | 'lsgan' | 'vanilla'."""

    def __init__(self, gan_mode: str = 'hinge'):
        super().__init__()
        self.gan_mode = gan_mode.lower()
        if self.gan_mode not in ('hinge', 'lsgan', 'vanilla'):
            raise ValueError(f"unknown gan_mode: {gan_mode}")
        if self.gan_mode == 'vanilla':
            self.bce = nn.BCEWithLogitsLoss()

    def d_loss(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        """Discriminator loss: push D(real) high and D(fake) low. fake_logits should
        come from the detached generator output."""
        if self.gan_mode == 'hinge':
            loss_real = F.relu(1.0 - real_logits).mean()
            loss_fake = F.relu(1.0 + fake_logits).mean()
            return 0.5 * (loss_real + loss_fake)

        elif self.gan_mode == 'lsgan':
            loss_real = F.mse_loss(real_logits, torch.ones_like(real_logits))
            loss_fake = F.mse_loss(fake_logits, torch.zeros_like(fake_logits))
            return 0.5 * (loss_real + loss_fake)

        else:  # vanilla
            loss_real = self.bce(real_logits, torch.ones_like(real_logits))
            loss_fake = self.bce(fake_logits, torch.zeros_like(fake_logits))
            return 0.5 * (loss_real + loss_fake)

    def g_loss(self, fake_logits: torch.Tensor) -> torch.Tensor:
        """Generator adversarial loss: push D(fake) high. Gradients flow back to G."""
        if self.gan_mode == 'hinge':
            return -fake_logits.mean()

        elif self.gan_mode == 'lsgan':
            return F.mse_loss(fake_logits, torch.ones_like(fake_logits))

        else:  # vanilla
            return self.bce(fake_logits, torch.ones_like(fake_logits))


def compute_generator_loss(pred, target, fake_logits, mask=None,
                           lambda_l1: float = 3.0,
                           lambda_vgg: float = 1.0,
                           lambda_adv: float = 0.05,
                           lambda_ssim: float = 0.1,
                           lambda_ds: float = 0.1,
                           no_perceptual: bool = False,
                           gan_loss_fn: 'GANLoss | None' = None):
    """Generator total loss for --gan mode: L1(Charbonnier) + VGG + adversarial +
    SSIM + downsampling-consistency. Returns (total, loss_dict)."""
    global _vgg_instance
    device = pred.device

    pred = torch.nan_to_num(pred, nan=0.0, posinf=1e4, neginf=-1e4)
    target = torch.nan_to_num(target, nan=0.0, posinf=1e4, neginf=-1e4)

    if mask is None:
        if target.dim() == 4 and target.size(1) > 1:
            mask = (torch.mean(target, dim=1, keepdim=True) > -0.9).float()
        else:
            mask = (target > -0.9).float()

    pred_masked = pred * mask
    target_masked = target * mask

    loss_dict = {}

    # 1. L1 (Charbonnier)
    l1_l = charbonnier_loss(pred, target, mask=mask)
    loss_dict['L1'] = l1_l.item()

    # 2. VGG perceptual
    if no_perceptual:
        vgg_l = torch.zeros((), device=device, dtype=pred.dtype)
    else:
        if _vgg_instance is None:
            _vgg_instance = VGGPerceptualLoss().to(device).eval()
        elif next(_vgg_instance.parameters()).device != device:
            _vgg_instance = _vgg_instance.to(device)
        vgg_l = _vgg_instance(pred_masked, target_masked)
    loss_dict['VGG'] = float(vgg_l.item()) if isinstance(vgg_l, torch.Tensor) else 0.0

    # 3. adversarial (hinge g_loss)
    if gan_loss_fn is None:
        gan_loss_fn = GANLoss(gan_mode='hinge')
    adv_l = gan_loss_fn.g_loss(fake_logits)
    loss_dict['Adv_G'] = adv_l.item()

    # 4. SSIM anchor
    ssim_l = ssim_loss(pred_masked, target_masked, mask=mask)
    loss_dict['SSIM'] = ssim_l.item()

    # 5. downsampling consistency
    pred_down = F.avg_pool2d(pred_masked, kernel_size=4, stride=4)
    target_down = F.avg_pool2d(target_masked, kernel_size=4, stride=4)
    ds_l = F.l1_loss(pred_down, target_down)
    loss_dict['DownCons'] = ds_l.item()

    total = (lambda_l1 * l1_l
             + lambda_vgg * vgg_l
             + lambda_adv * adv_l
             + lambda_ssim * ssim_l
             + lambda_ds * ds_l)
    total = torch.nan_to_num(total, nan=0.0, posinf=1e4, neginf=-1e4)

    # legacy aliases
    loss_dict['Char'] = loss_dict['L1']
    loss_dict['MAE'] = loss_dict['L1']
    loss_dict['Per'] = loss_dict['VGG']
    loss_dict['TV'] = 0.0
    loss_dict['CELoss'] = 0.0

    return total, loss_dict
