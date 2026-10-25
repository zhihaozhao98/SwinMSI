import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import numpy as np
import warnings

try:
    from config import (
        LATENT_ENABLE,
        LATENT_CHANNELS,
        LATENT_DOWNSAMPLE_FACTOR,
        LATENT_BASE_CHANNELS,
        LATENT_NUM_RES_BLOCKS,
        LATENT_RECON_LOSS_WEIGHT,
        LATENT_USE_PURE_MSE,
        LATENT_TRAINING_PHASE,
        LATENT_FREEZE_AE_IN_DIFFUSION,
        LATENT_LR_ALIGN_MODE,
        LATENT_VAE_ENABLE,
        LATENT_AE_L1_WEIGHT,
        LATENT_AE_FFT_WEIGHT,
        LATENT_AE_LPIPS_WEIGHT,
        LATENT_KL_WEIGHT,
        LATENT_AE_USE_LPIPS,
        LATENT_AE_LPIPS_NET,
        LATENT_SCALE_FACTOR,
    )
except Exception:
    LATENT_ENABLE = False
    LATENT_CHANNELS = 8
    LATENT_DOWNSAMPLE_FACTOR = 4
    LATENT_BASE_CHANNELS = 32
    LATENT_NUM_RES_BLOCKS = 2
    LATENT_RECON_LOSS_WEIGHT = 0.1
    LATENT_USE_PURE_MSE = True
    LATENT_TRAINING_PHASE = 'joint'
    LATENT_FREEZE_AE_IN_DIFFUSION = True
    LATENT_LR_ALIGN_MODE = 'pixel_upsample_then_encode'
    LATENT_VAE_ENABLE = True
    LATENT_AE_L1_WEIGHT = 1.0
    LATENT_AE_FFT_WEIGHT = 0.05
    LATENT_AE_LPIPS_WEIGHT = 0.1
    LATENT_KL_WEIGHT = 1e-4
    LATENT_AE_USE_LPIPS = True
    LATENT_AE_LPIPS_NET = 'alex'
    LATENT_SCALE_FACTOR = 1.0

_LPIPS_MODEL = None
_LPIPS_AVAILABLE = None


def _get_lpips_model(device='cpu', net='alex'):
    global _LPIPS_MODEL, _LPIPS_AVAILABLE
    if _LPIPS_AVAILABLE is not None:
        return _LPIPS_MODEL, _LPIPS_AVAILABLE
    try:
        import lpips
        _LPIPS_MODEL = lpips.LPIPS(net=str(net), verbose=False).to(device)
        _LPIPS_MODEL.eval()
        _LPIPS_AVAILABLE = True
    except Exception as e:
        _LPIPS_MODEL = None
        _LPIPS_AVAILABLE = False
        warnings.warn(f"LPIPS unavailable; the AE-only LPIPS loss will be skipped: {e}")
    return _LPIPS_MODEL, _LPIPS_AVAILABLE


# core dependencies
try:
    from .diffusion import GaussianDiffusion, ConditionedUNet
except ImportError:
    try:
        from diffusion import GaussianDiffusion, ConditionedUNet
    except ImportError:
        pass

try:
    from .attention import SpatialTransformer
except ImportError:
    try:
        from attention import SpatialTransformer
    except ImportError:
        pass


# ----- basic helpers -----
def get_group_num(channels, num_groups=32):
    if channels <= 16: return 1
    if channels % num_groups == 0: return num_groups
    return 8  # fallback


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    def forward(self, x): return self.conv(x)


# ----- standard components (used by PureUNet / diffusion; kept for compatibility) -----

class StdResBlock(nn.Module):
    """Standard GroupNorm + SiLU + Dropout + Conv residual block."""
    def __init__(self, in_channels, out_channels, dropout_rate=0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.in_layers = nn.Sequential(
            nn.GroupNorm(num_groups=get_group_num(in_channels), num_channels=in_channels, eps=1e-6, affine=True),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
        )

        self.out_layers = nn.Sequential(
            nn.GroupNorm(num_groups=get_group_num(out_channels), num_channels=out_channels, eps=1e-6, affine=True),
            nn.SiLU(),
            nn.Dropout(p=dropout_rate),
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
        )

        self.skip_connection = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        h = self.in_layers(x)
        h = self.out_layers(h)
        return self.skip_connection(x) + h


class DownBlock(nn.Module):
    """Standard down block (paired with StdResBlock)."""
    def __init__(self, in_channels, out_channels, dropout_rate=0.0):
        super().__init__()
        self.op = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1)
        self.resblock = StdResBlock(in_channels, out_channels, dropout_rate)

    def forward(self, x):
        x = self.op(x)
        return self.resblock(x)


class UpBlock(nn.Module):
    """Standard up block."""
    def __init__(self, dec_ch, skip_ch, out_ch, dropout_rate=0.0, use_norm=False):
        super().__init__()
        # keep bilinear here for backward compatibility with the diffusion model
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(dec_ch, dec_ch // 2, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.conv = StdResBlock(dec_ch // 2 + skip_ch, out_ch, dropout_rate)

    def forward(self, x1, x2, target_size=None):
        x1 = self.up(x1)
        if target_size is not None:
            x1 = F.interpolate(x1, size=target_size, mode='bilinear', align_corners=False)
            x2 = F.interpolate(x2, size=target_size, mode='bilinear', align_corners=False)
        else:
            diffY = x2.size()[2] - x1.size()[2]; diffX = x2.size()[3] - x1.size()[3]
            if diffX != 0 or diffY != 0:
                x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=8, head_dim=-1):
        super().__init__()
        if head_dim == -1: head_dim = channels // num_heads
        if head_dim == 0: head_dim = 1
        self.transformer = SpatialTransformer(in_channels=channels, n_heads=num_heads, d_head=head_dim, depth=1, dropout=0.1)

    def forward(self, x, context=None):
        return self.transformer(x, context)


class PureUNet(nn.Module):
    """Backbone for the diffusion model (kept on StdResBlock to preserve pretrained weights)."""
    def __init__(self, n_channels_in=2, n_channels_out=1, dropout_rate=0.0,
                 model_channels=32, channel_mult=(1, 2, 4, 4)):
        super(PureUNet, self).__init__()
        ch = model_channels
        mults = channel_mult

        self.inc = StdResBlock(n_channels_in, ch, dropout_rate)
        self.down1 = DownBlock(ch, ch * mults[1], dropout_rate)
        self.down2 = DownBlock(ch * mults[1], ch * mults[2], dropout_rate)
        self.attn2 = AttentionBlock(ch * mults[2])
        self.down3 = DownBlock(ch * mults[2], ch * mults[3], dropout_rate)
        self.attn3 = AttentionBlock(ch * mults[3])
        bottleneck_ch = ch * mults[3] * 2
        self.down4 = DownBlock(ch * mults[3], bottleneck_ch, dropout_rate)
        self.attn4 = AttentionBlock(bottleneck_ch)
        self.bottleneck_dropout = nn.Dropout(dropout_rate)

        self.up1 = UpBlock(bottleneck_ch, ch * mults[3], ch * mults[3], dropout_rate)
        self.up_attn1 = AttentionBlock(ch * mults[3])
        self.up2 = UpBlock(ch * mults[3], ch * mults[2], ch * mults[2], dropout_rate)
        self.up_attn2 = AttentionBlock(ch * mults[2])
        self.up3 = UpBlock(ch * mults[2], ch * mults[1], ch * mults[1], dropout_rate)
        self.up_attn3 = AttentionBlock(ch * mults[1])
        self.up4 = UpBlock(ch * mults[1], ch, ch, dropout_rate)
        self.up_attn4 = AttentionBlock(ch)

        self.final_head = OutConv(ch, n_channels_out)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2); x3 = self.attn2(x3)
        x4 = self.down3(x3); x4 = self.attn3(x4)
        x5 = self.down4(x4); x5 = self.attn4(x5); x5 = self.bottleneck_dropout(x5)

        x = self.up1(x5, x4); x = self.up_attn1(x)
        x = self.up2(x, x3); x = self.up_attn2(x)
        x = self.up3(x, x2); x = self.up_attn3(x)
        x = self.up4(x, x1); x = self.up_attn4(x)
        return self.final_head(x)


class _LatentResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=get_group_num(channels), num_channels=channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=get_group_num(channels), num_channels=channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.net(x))


class LatentAutoencoder(nn.Module):
    """Lightweight latent autoencoder: maps pixel images to a latent space and back."""
    def __init__(self, in_channels=1, latent_channels=8, base_channels=32, downsample_factor=4, num_res_blocks=2, variational=True):
        super().__init__()
        self.variational = bool(variational)
        if downsample_factor not in (1, 2, 4, 8):
            raise ValueError(f"LATENT_DOWNSAMPLE_FACTOR only supports 1/2/4/8, got {downsample_factor}")

        n_down = int(np.log2(downsample_factor)) if downsample_factor > 1 else 0
        enc = [
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.SiLU(inplace=True),
        ]
        ch = base_channels
        for _ in range(n_down):
            enc.extend([
                nn.Conv2d(ch, ch * 2, 4, stride=2, padding=1),
                nn.GroupNorm(num_groups=get_group_num(ch * 2), num_channels=ch * 2),
                nn.SiLU(inplace=True),
            ])
            ch *= 2
        for _ in range(int(num_res_blocks)):
            enc.append(_LatentResBlock(ch))
        self.encoder_backbone = nn.Sequential(*enc)
        self.to_mu = nn.Conv2d(ch, latent_channels, 1)
        self.to_logvar = nn.Conv2d(ch, latent_channels, 1)

        dec = [
            nn.Conv2d(latent_channels, ch, 3, padding=1),
            nn.SiLU(inplace=True),
        ]
        for _ in range(int(num_res_blocks)):
            dec.append(_LatentResBlock(ch))
        for _ in range(n_down):
            dec.extend([
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(ch, ch // 2, 3, padding=1),
                nn.GroupNorm(num_groups=get_group_num(ch // 2), num_channels=ch // 2),
                nn.SiLU(inplace=True),
            ])
            ch //= 2
        dec.append(nn.Conv2d(ch, in_channels, 3, padding=1))
        self.decoder = nn.Sequential(*dec)

    def encode_stats(self, x):
        h = self.encoder_backbone(x)
        mu = self.to_mu(h)
        if self.variational:
            logvar = self.to_logvar(h)
        else:
            logvar = torch.zeros_like(mu)
        return mu, logvar

    def reparameterize(self, mu, logvar, sample=True):
        if (not self.variational) or (not sample):
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, x, sample=None):
        if sample is None:
            sample = bool(self.training and self.variational)
        mu, logvar = self.encode_stats(x)
        return self.reparameterize(mu, logvar, sample=bool(sample))

    def decode(self, z, output_size=None):
        x = self.decoder(z)
        if output_size is not None and x.shape[-2:] != output_size:
            x = F.interpolate(x, size=output_size, mode='bilinear', align_corners=False)
        return x

    def forward(self, x):
        mu, logvar = self.encode_stats(x)
        z = self.reparameterize(mu, logvar, sample=bool(self.training and self.variational))
        rec = self.decode(z, output_size=x.shape[-2:])
        return z, rec, mu, logvar


class DiffusionSuperResolution(nn.Module):
    def __init__(self, n_channels_out=1, upscale_factor=4, dropout_rate=0.0,
                 timesteps=1000, beta_schedule='cosine',
                 use_bbdm=False, model_mean_type='pred_x0', model_var_type='fixed_small',
                 cond_channels=1):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.dropout_rate = dropout_rate
        self.latent_enable = bool(LATENT_ENABLE)
        self.latent_recon_loss_weight = float(LATENT_RECON_LOSS_WEIGHT)
        self.latent_training_phase = str(LATENT_TRAINING_PHASE).strip().lower()
        self.latent_freeze_ae_in_diffusion = bool(LATENT_FREEZE_AE_IN_DIFFUSION)
        self.latent_lr_align_mode = str(LATENT_LR_ALIGN_MODE).strip().lower()
        self.latent_vae_enable = bool(LATENT_VAE_ENABLE)
        self.latent_ae_l1_weight = float(LATENT_AE_L1_WEIGHT)
        self.latent_ae_fft_weight = float(LATENT_AE_FFT_WEIGHT)
        self.latent_ae_lpips_weight = float(LATENT_AE_LPIPS_WEIGHT)
        self.latent_kl_weight = float(LATENT_KL_WEIGHT)
        self.latent_ae_use_lpips = bool(LATENT_AE_USE_LPIPS)
        self.latent_ae_lpips_net = str(LATENT_AE_LPIPS_NET)
        self.latent_scale_factor = float(LATENT_SCALE_FACTOR)

        if self.latent_enable:
            self.latent_autoencoder = LatentAutoencoder(
                in_channels=n_channels_out,
                latent_channels=int(LATENT_CHANNELS),
                base_channels=int(LATENT_BASE_CHANNELS),
                downsample_factor=int(LATENT_DOWNSAMPLE_FACTOR),
                num_res_blocks=int(LATENT_NUM_RES_BLOCKS),
                variational=self.latent_vae_enable,
            )
            denoise_channels = int(LATENT_CHANNELS)
            cond_channels = int(LATENT_CHANNELS)
        else:
            self.latent_autoencoder = None
            denoise_channels = n_channels_out

        unet_in_channels = denoise_channels + cond_channels

        base_unet = PureUNet(
            n_channels_in=unet_in_channels,
            n_channels_out=denoise_channels,
            dropout_rate=dropout_rate,
            model_channels=64,
            channel_mult=(1, 2, 4, 8)   # (1,2,4,4)->(1,2,4,8): widen deep stages to relieve the bottleneck
        )
        print(f"initializing diffusion model (expanded), dropout: {dropout_rate}, UNet in-channels: {unet_in_channels}")
        self.conditioned_unet = ConditionedUNet(
            base_unet,
            upscale_factor=1,
            x_channels=denoise_channels,
            cond_channels=cond_channels,
        )
        self.diffusion = GaussianDiffusion(
            self.conditioned_unet, timesteps=timesteps, beta_schedule=beta_schedule,
            use_bbdm=use_bbdm, model_mean_type=model_mean_type, model_var_type=model_var_type,
            use_latent=self.latent_enable, latent_use_pure_mse=bool(LATENT_USE_PURE_MSE)
        )

        if self.latent_enable:
            self.configure_latent_training_phase(self.latent_training_phase)

    def configure_latent_training_phase(self, phase: str):
        phase = str(phase).strip().lower()
        if phase not in ('joint', 'ae_only', 'diffusion_only'):
            raise ValueError(f"unsupported LATENT_TRAINING_PHASE: {phase}")
        self.latent_training_phase = phase

        if not (self.latent_enable and self.latent_autoencoder is not None):
            return

        # default joint: both the AE and the diffusion model are trainable
        for p in self.latent_autoencoder.parameters():
            p.requires_grad = True
        for p in self.conditioned_unet.parameters():
            p.requires_grad = True

        if phase == 'ae_only':
            for p in self.conditioned_unet.parameters():
                p.requires_grad = False
        elif phase == 'diffusion_only' and self.latent_freeze_ae_in_diffusion:
            for p in self.latent_autoencoder.parameters():
                p.requires_grad = False

    def forward(self, lr_image, **kwargs):
        kwargs.setdefault('verbose', False)
        return self.super_resolution(lr_image, **kwargs)

    def super_resolution(self, lr_image, **kwargs):
        if not (self.latent_enable and self.latent_autoencoder is not None):
            return self.diffusion.super_resolution(lr_image, **kwargs)

        target_hr_size = kwargs.get('target_hr_size', None)
        output_norm = bool(kwargs.get('output_norm', False))
        hr_ref_size = kwargs.get('hr_ref_size', None)

        # derive the latent target size (prefer an explicit target_hr_size)
        if target_hr_size is None:
            target_hr_h = lr_image.shape[-2] * int(self.upscale_factor)
            target_hr_w = lr_image.shape[-1] * int(self.upscale_factor)
        else:
            target_hr_h, target_hr_w = int(target_hr_size[0]), int(target_hr_size[1])

        # align LR to HR size in pixel space before encoding (avoid large upsampling in latent space)
        if self.latent_lr_align_mode == 'pixel_upsample_then_encode':
            # bicubic to match training exactly
            lr_aligned = F.interpolate(lr_image, size=(target_hr_h, target_hr_w), mode='bicubic', align_corners=False)
            z_lr = self.latent_autoencoder.encode(lr_aligned, sample=False)
        else:
            z_lr = self.latent_autoencoder.encode(lr_image, sample=False)

        if self.latent_scale_factor != 1.0:
            z_lr = z_lr * self.latent_scale_factor

        latent_scale = int(LATENT_DOWNSAMPLE_FACTOR)
        z_target_h = max(1, int(np.ceil(target_hr_h / float(latent_scale))))
        z_target_w = max(1, int(np.ceil(target_hr_w / float(latent_scale))))

        # run diffusion SR in latent space
        z_hr = self.diffusion.super_resolution(
            z_lr,
            target_hr_size=(z_target_h, z_target_w),
            sampler=kwargs.get('sampler', 'ddim'),
            num_sampling_steps=kwargs.get('num_sampling_steps', None),
            eta=kwargs.get('eta', None),
            verbose=kwargs.get('verbose', True),
            output_norm=False,
            hr_ref_size=None,
        )

        if self.latent_scale_factor != 1.0:
            z_hr = z_hr / self.latent_scale_factor

        # decode back to pixel space
        hr_image = self.latent_autoencoder.decode(z_hr, output_size=(target_hr_h, target_hr_w))

        # keep compatible with the original flow: optional center crop and normalization
        if hr_ref_size is not None:
            th, tw = int(hr_ref_size[0]), int(hr_ref_size[1])
            h, w = hr_image.shape[-2:]
            if th <= h and tw <= w and (th != h or tw != w):
                top = (h - th) // 2
                left = (w - tw) // 2
                hr_image = hr_image[..., top:top + th, left:left + tw]

        if output_norm:
            hr_image = (hr_image - hr_image.min()) / (hr_image.max() - hr_image.min() + 1e-8)

        return hr_image

    def training_losses(self, batch, t=None):
        if isinstance(batch, dict): lr, hr = batch['lr'], batch['hr']
        else: lr, hr = batch[0], batch[1]
        if self.latent_enable and self.latent_autoencoder is not None:
            if self.latent_training_phase == 'ae_only':
                mu, logvar = self.latent_autoencoder.encode_stats(hr)
                z = self.latent_autoencoder.reparameterize(mu, logvar, sample=True)
                hr_rec = self.latent_autoencoder.decode(z, output_size=hr.shape[-2:])

                l1_loss = F.l1_loss(hr_rec, hr)

                rec01 = torch.clamp((hr_rec + 1.0) * 0.5, 0.0, 1.0)
                hr01 = torch.clamp((hr + 1.0) * 0.5, 0.0, 1.0)
                fft_loss = F.l1_loss(torch.abs(torch.fft.fftn(rec01, dim=(-2, -1))),
                                     torch.abs(torch.fft.fftn(hr01, dim=(-2, -1))))

                if self.latent_ae_use_lpips and self.latent_ae_lpips_weight > 0:
                    lpips_model, lpips_ok = _get_lpips_model(device=hr.device, net=self.latent_ae_lpips_net)
                    if lpips_ok and lpips_model is not None:
                        rec_lp = (rec01 * 2.0 - 1.0).expand(-1, 3, -1, -1)
                        hr_lp = (hr01 * 2.0 - 1.0).expand(-1, 3, -1, -1)
                        with torch.no_grad() if not any(p.requires_grad for p in lpips_model.parameters()) else torch.enable_grad():
                            lpips_loss = lpips_model(rec_lp, hr_lp).mean()
                    else:
                        lpips_loss = torch.zeros((), device=hr.device, dtype=hr.dtype)
                else:
                    lpips_loss = torch.zeros((), device=hr.device, dtype=hr.dtype)

                kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
                kl_loss = kl.mean()

                ae_loss = (
                    self.latent_ae_l1_weight * l1_loss
                    + self.latent_ae_fft_weight * fft_loss
                    + self.latent_ae_lpips_weight * lpips_loss
                    + self.latent_kl_weight * kl_loss
                )
                return {
                    'loss': ae_loss,
                    'loss_ae': float(ae_loss.detach().item()),
                    'loss_pixel': 0.0,
                    'loss_l1': float(l1_loss.detach().item()),
                    'loss_fft': float(fft_loss.detach().item()),
                    'loss_lpips': float(lpips_loss.detach().item()) if torch.is_tensor(lpips_loss) else 0.0,
                    'loss_kl': float(kl_loss.detach().item()),
                }

            # diffusion_only + frozen AE: encode under no_grad to detach the AE backward graph
            ae_encode_no_grad = (self.latent_training_phase == 'diffusion_only' and self.latent_freeze_ae_in_diffusion)
            if ae_encode_no_grad:
                with torch.no_grad():
                    z_hr = self.latent_autoencoder.encode(hr, sample=False)
                    if self.latent_lr_align_mode == 'pixel_upsample_then_encode':
                        lr_aligned = F.interpolate(lr, size=hr.shape[-2:], mode='bicubic', align_corners=False)
                        z_lr = self.latent_autoencoder.encode(lr_aligned, sample=False)
                    else:
                        z_lr = self.latent_autoencoder.encode(lr, sample=False)
            else:
                z_hr = self.latent_autoencoder.encode(hr)
                if self.latent_lr_align_mode == 'pixel_upsample_then_encode':
                    lr_aligned = F.interpolate(lr, size=hr.shape[-2:], mode='bicubic', align_corners=False)
                    z_lr = self.latent_autoencoder.encode(lr_aligned)
                else:
                    z_lr = self.latent_autoencoder.encode(lr)

            if self.latent_scale_factor != 1.0:
                z_hr = z_hr * self.latent_scale_factor
                z_lr = z_lr * self.latent_scale_factor

            if t is None:
                t = torch.randint(0, self.diffusion.timesteps, (z_hr.shape[0],), device=z_hr.device).long()

            # fix the same noise so the diffusion loss and the recon auxiliary loss share one forward sample
            noise = torch.randn_like(z_hr)
            losses = self.diffusion.p_losses(x_start=z_hr, t=t, lr_cond=z_lr, noise=noise)

            if self.latent_recon_loss_weight > 0:
                if z_lr.shape[-2:] == z_hr.shape[-2:]:
                    lr_upscaled = z_lr
                else:
                    lr_upscaled = F.interpolate(z_lr, size=z_hr.shape[2:], mode='bicubic', align_corners=False)
                z_noisy = self.diffusion.q_sample(z_hr, t=t, noise=noise, y=lr_upscaled)
                z_pred = self.diffusion.denoise_model(
                    z_noisy,
                    t,
                    lr_cond=z_lr,
                    target_hr_size=z_hr.shape[-2:],
                )
                if self.latent_scale_factor != 1.0:
                    z_pred_decode = z_pred / self.latent_scale_factor
                else:
                    z_pred_decode = z_pred
                hr_pred = self.latent_autoencoder.decode(z_pred_decode, output_size=hr.shape[-2:])
                ae_loss = F.l1_loss(hr_pred, hr)
                losses['loss'] = losses['loss'] + self.latent_recon_loss_weight * ae_loss
                losses['loss_ae'] = float(ae_loss.detach().item())
            return losses

        if t is None:
            t = torch.randint(0, self.diffusion.timesteps, (hr.shape[0],), device=hr.device).long()
        return self.diffusion.p_losses(x_start=hr, t=t, lr_cond=lr)

    def update_sr_factor(self, new_factor): self.upscale_factor = int(new_factor); return self


# ----- NAFNet-style components for the regression UNet (smooth, de-gridding, strong residual) -----

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SCA(nn.Module):
    """Simplified channel attention."""
    def __init__(self, channel):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(channel, channel, 1, padding=0, bias=True)
    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y)
        return x * torch.sigmoid(y)


class NAFBlock(nn.Module):
    def __init__(self, c, dropout_rate=0.0):
        super().__init__()
        self.c = c
        self.norm1 = nn.LayerNorm(c)
        self.conv1 = nn.Conv2d(c, c, 1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.sg_conv = nn.Conv2d(c, c * 2, 1)
        self.sg = SimpleGate()
        self.conv3 = nn.Conv2d(c, c, 1)
        self.norm2 = nn.LayerNorm(c)
        self.conv4 = nn.Conv2d(c, c * 2, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.sca = SCA(c)
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, x):
        identity = x
        x = x.permute(0, 2, 3, 1)
        x = self.norm1(x)
        x = x.permute(0, 3, 1, 2)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg_conv(x)
        x = self.sg(x)
        x = self.conv3(x)
        x = self.sca(x)
        x = self.dropout(x)
        y = identity + x * self.beta

        identity = y
        x = y.permute(0, 2, 3, 1)
        x = self.norm2(x)
        x = x.permute(0, 3, 1, 2)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout(x)
        return identity + x * self.gamma


class ResBlock(NAFBlock):
    """Interface-adapting wrapper around NAFBlock."""
    def __init__(self, in_channels, out_channels, dropout_rate=0.0):
        super().__init__(out_channels, dropout_rate)
        self.adapter = nn.Sequential(
             nn.Conv2d(in_channels, out_channels, 1),
             nn.SiLU()
        ) if in_channels != out_channels else nn.Identity()
    def forward(self, x):
        x = self.adapter(x)
        return super().forward(x)


class DoubleConv(nn.Module):
    """Smooth double-conv block used in the decoder (GroupNorm + SiLU)."""
    def __init__(self, in_channels, out_channels, mid_channels=None, dropout_rate=0.0, use_norm=False):
        super().__init__()
        if not mid_channels: mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=get_group_num(mid_channels), num_channels=mid_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=get_group_num(out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate)
        )
    def forward(self, x): return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_rate=0.0, use_norm=False):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            # stride-2 conv downsampling to keep more information than max-pool
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1),
            ResBlock(in_channels, out_channels, dropout_rate)
        )
    def forward(self, x): return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, dec_ch, skip_ch, out_ch, dropout_rate=0.0, use_norm=False):
        super().__init__()
        self.hidden_ch = dec_ch // 2

        # bilinear upsample: smooth and avoids visible fish-scale artifacts
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        self.up_conv = nn.Conv2d(dec_ch, self.hidden_ch, kernel_size=3, padding=1, bias=False)

        self.act = nn.SiLU(inplace=True)
        self.conv = DoubleConv(self.hidden_ch + skip_ch, out_ch, dropout_rate=dropout_rate, use_norm=use_norm)

    def forward(self, x1, x2, target_size=None):
        x1 = self.upsample(x1)
        x1 = self.up_conv(x1)
        x1 = self.act(x1)

        if target_size is not None:
            if x1.size()[-2:] != target_size:
                x1 = F.interpolate(x1, size=target_size, mode='bilinear', align_corners=False)
            if x2.size()[-2:] != target_size:
                x2 = F.interpolate(x2, size=target_size, mode='bilinear', align_corners=False)
        else:
            diffY = x2.size()[2] - x1.size()[2]
            diffX = x2.size()[3] - x1.size()[3]
            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


# ICNR initialization (Aitken et al. 2017, "Checkerboard artifact free sub-pixel conv").
# The r^2 PixelShuffle output channels start with identical weights, so the initial
# PixelShuffle equals a nearest-neighbour upsample (no checkerboard at init).
def icnr_init(tensor, upscale_factor=2, initializer=None):
    """tensor: [out_ch * r^2, in_ch, k, k], the conv weight before PixelShuffle."""
    if initializer is None:
        def initializer(t):
            return init.kaiming_normal_(t, mode='fan_out', nonlinearity='relu')
    r = upscale_factor
    out_ch_full = tensor.shape[0]
    assert out_ch_full % (r * r) == 0, \
        f"ICNR: out_ch {out_ch_full} must be divisible by r^2 = {r*r}"
    # initialize [out_ch, in_ch, k, k] then repeat each out_ch r^2 times
    sub_shape = [out_ch_full // (r * r)] + list(tensor.shape[1:])
    sub_kernel = torch.zeros(sub_shape)
    initializer(sub_kernel)
    sub_kernel = sub_kernel.repeat_interleave(r * r, dim=0)
    tensor.data.copy_(sub_kernel)


# Anti-checkerboard PixelShuffle up block (2x per block):
# buffer_conv -> pre_ps_conv (ICNR) -> PixelShuffle(2x) -> refine_conv.
class PixelShuffleUpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        r = 2
        self.buffer_conv = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1)
        self.pre_ps_conv = nn.Conv2d(in_ch, out_ch * r * r, kernel_size=3, padding=1)
        self.ps = nn.PixelShuffle(r)
        self.refine_conv = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.act = nn.SiLU(inplace=True)
        self._upscale_factor = r  # used by the external ICNR re-init

    def forward(self, x):
        x = self.act(self.buffer_conv(x))
        x = self.pre_ps_conv(x)
        x = self.ps(x)
        x = self.act(self.refine_conv(x))
        return x


class UNet(nn.Module):
    def __init__(self, n_channels_in=1, n_channels_out=1, bilinear=True, upscale_factor=1, dropout_rate=0.0, use_norm=True,
                 use_input_residual=False, **kwargs):
        super(UNet, self).__init__()
        self.n_channels_in = n_channels_in
        self.n_channels_out = n_channels_out
        self.dropout_rate = dropout_rate
        self.upscale_factor = upscale_factor
        # Pixel-space global residual: output = bicubic(LR) + network output, the same formulation
        # SwinMSI uses. Off by default so that checkpoints trained without it load unchanged
        # (the U-Net baseline in the original submission predicted the HR image directly).
        self.use_input_residual = bool(use_input_residual)

        base = 64
        print(f"initializing UNet (base={base}, mode=PixelShuffle(ICNR), pixel residual={self.use_input_residual})")

        self.inc = DoubleConv(n_channels_in, base, dropout_rate=dropout_rate, use_norm=use_norm)
        self.down1 = Down(base, base*2, dropout_rate=dropout_rate, use_norm=use_norm)
        self.down2 = Down(base*2, base*4, dropout_rate=dropout_rate, use_norm=use_norm)
        self.down3 = Down(base*4, base*8, dropout_rate=dropout_rate, use_norm=use_norm)
        self.down4 = Down(base*8, base*16, dropout_rate=dropout_rate, use_norm=use_norm)

        self.bottleneck_dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

        self.up1 = Up(base*16, base*8, base*8, dropout_rate=dropout_rate, use_norm=use_norm)
        self.up2 = Up(base*8, base*4, base*4, dropout_rate=dropout_rate, use_norm=use_norm)
        self.up3 = Up(base*4, base*2, base*2, dropout_rate=dropout_rate, use_norm=use_norm)
        self.up4 = Up(base*2, base, base, dropout_rate=dropout_rate, use_norm=use_norm)

        # final upscale: PixelShuffle + ICNR, splitting 4x into 2x + 2x to suppress checkerboard
        self.final_upscale = None
        if upscale_factor > 1:
            layers = []
            current_scale = 1
            while current_scale < upscale_factor:
                layers.append(PixelShuffleUpBlock(base, base))
                current_scale *= 2
            self.final_upscale = nn.Sequential(*layers)
            print(f"  └─ final upscale: {len([m for m in self.final_upscale if isinstance(m, PixelShuffleUpBlock)])} x PixelShuffleUpBlock (ICNR)")

        self.outc = nn.Conv2d(base, n_channels_out, kernel_size=1)
        self._initialize_weights()

    def _initialize_weights(self):
        # step 1: standard Kaiming init for all conv / norm layers
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)

        # step 2: re-apply ICNR to the pre-PixelShuffle convs (otherwise init shows checkerboard)
        n_icnr = 0
        for m in self.modules():
            if isinstance(m, PixelShuffleUpBlock):
                icnr_init(m.pre_ps_conv.weight, upscale_factor=m._upscale_factor)
                if m.pre_ps_conv.bias is not None:
                    init.constant_(m.pre_ps_conv.bias, 0)
                n_icnr += 1
        if n_icnr > 0:
            print(f"  └─ ICNR init applied to {n_icnr} PixelShuffleUpBlock(s) (no checkerboard at init)")

    def forward(self, x, target_hr_size=None):
        # all interpolation uses bicubic (a sharper baseline than bilinear)
        if self.n_channels_in > self.n_channels_out:
            base = x[:, 0:1, :, :]
        else:
            base = x

        # bicubic base (anti-blur lower bound)
        if target_hr_size is not None and base.shape[-2:] != target_hr_size:
            base = F.interpolate(base, size=target_hr_size, mode='bicubic', align_corners=False)

        # network forward
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x5 = self.bottleneck_dropout(x5)

        out = self.up1(x5, x4)
        out = self.up2(out, x3)
        out = self.up3(out, x2)
        out = self.up4(out, x1)

        if self.final_upscale is not None:
            out = self.final_upscale(out)

        logits = self.outc(out)

        # logits size guard (usually a no-op when PixelShuffle already hit the target)
        if target_hr_size is not None and logits.shape[-2:] != target_hr_size:
            logits = F.interpolate(logits, size=target_hr_size, mode='bicubic', align_corners=False)

        # align the bicubic base to the output size (guard, rarely triggered)
        if base.shape[-2:] != logits.shape[-2:]:
            base = F.interpolate(base, size=logits.shape[-2:], mode='bicubic', align_corners=False)

        if self.use_input_residual:
            return base + logits
        return logits

    def zero_init_reconstruction_head(self):
        """With the pixel residual on, zero the 1x1 output conv so training starts from
        output = bicubic(LR), the same zero-init convention used for SwinMSI. Without the
        residual this is a no-op, keeping the default initialization of the original baseline."""
        if not self.use_input_residual:
            print("[UNet] pixel residual off: output head keeps its default initialization")
            return
        nn.init.zeros_(self.outc.weight)
        if self.outc.bias is not None:
            nn.init.zeros_(self.outc.bias)
        print("[UNet] zero-initialized the output head (initial output = bicubic(LR))")


class DilatedResidualBlock(nn.Module):
    def __init__(self, channels, dilation=1, dropout_rate=0.0):
        super().__init__()
        padding = int(dilation)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=padding, dilation=dilation, bias=True)
        self.act1 = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=padding, dilation=dilation, bias=True)
        self.act2 = nn.LeakyReLU(0.2, inplace=True)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.act1(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.act2(out)
        return residual + out


class UNet_4x_Progressive(nn.Module):
    """A flat dilated ResNet (the class name is kept for compatibility with main.py).

    No pooling (full resolution throughout), dilated convs for a large receptive field,
    and global residual learning.
    """
    def __init__(self, n_channels_in=1, n_channels_out=1, dropout_rate=0.0, **kwargs):
        super(UNet_4x_Progressive, self).__init__()
        self.upscale_factor = 1  # flat network, no upscaling

        n_feats = 64        # internal feature channels
        n_resblocks = 16    # network depth (number of residual blocks)

        print(f"initializing Flat Dilated ResNet (de-gridding mode)")

        # head: map input to feature space
        self.head = nn.Conv2d(n_channels_in, n_feats, kernel_size=3, padding=1, bias=True)

        # body: periodic dilation rates to cover different scales
        blocks = []
        dilations = [1, 2, 4, 8]
        for i in range(n_resblocks):
            current_dilation = dilations[i % len(dilations)]
            blocks.append(DilatedResidualBlock(n_feats, dilation=current_dilation, dropout_rate=dropout_rate))

        self.body = nn.Sequential(*blocks)

        # smoothing block: two d=1 convs to mix features and remove checkerboard
        self.smooth = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # tail: map features back to image space (1 channel)
        self.tail = nn.Conv2d(n_feats, n_channels_out, kernel_size=3, padding=1, bias=True)

        # normalization stats (kept to avoid load errors)
        self.register_buffer("global_sqrt_max", torch.tensor(0.0))
        self.register_buffer("global_max_intensity", torch.tensor(0.0))
        self.register_buffer("res_gamma", torch.tensor(1.0))  # residual-weight parameter

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x, target_hr_size=None):
        # base image
        base = x[:, 0:1, :, :]

        # network body
        out = self.head(x)
        out = self.body(out)
        out = self.smooth(out)
        out = self.tail(out)

        # global residual with a 0.1 scale (allows residual > 1.0, avoids init NaNs)
        final_output = base + out * 0.1

        # at inference, clamp to [-1, 1]; during training let the loss constrain it
        if not self.training:
            final_output = torch.clamp(final_output, -1.0, 1.0)

        if target_hr_size is not None:
            if final_output.shape[-2:] != target_hr_size:
                final_output = final_output[..., :target_hr_size[0], :target_hr_size[1]]

        return final_output

    def update_sr_factor(self, factor):
        pass
