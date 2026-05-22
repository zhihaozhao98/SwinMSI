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
        warnings.warn(f"LPIPS 不可用，将在 AE-only 阶段跳过 LPIPS 损失: {e}")
    return _LPIPS_MODEL, _LPIPS_AVAILABLE

# 核心依赖项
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

# ==============================================================================
#  基础辅助函数
# ==============================================================================
def get_group_num(channels, num_groups=32):
    if channels <= 16: return 1
    if channels % num_groups == 0: return num_groups
    return 8 # Fallback

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    def forward(self, x): return self.conv(x)

# ==============================================================================
#  Old / Standard Component (供 PureUNet / Diffusion 使用，保持兼容性)
# ==============================================================================

class StdResBlock(nn.Module):
    """标准的 GroupNorm + SiLU + Drop + Conv 结构"""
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
    """标准的 DownBlock (配合 StdResBlock)"""
    def __init__(self, in_channels, out_channels, dropout_rate=0.0):
        super().__init__()
        self.op = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1)
        self.resblock = StdResBlock(in_channels, out_channels, dropout_rate)
    
    def forward(self, x):
        x = self.op(x)
        return self.resblock(x)

class UpBlock(nn.Module):
    """标准的 UpBlock"""
    def __init__(self, dec_ch, skip_ch, out_ch, dropout_rate=0.0, use_norm=False):
        super().__init__()
        # 兼容旧逻辑，防止扩散模型报错，这里保留 Bilinear
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(dec_ch, dec_ch // 2, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True)
        )
        # 注意：这里并没有 DoubleConv 定义在上面，为了兼容性，我们在 PureUNet 里不深究 DoubleConv
        # 因为 PureUNet 主要靠 DownBlock/UpBlock 构建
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
    """
    扩散模型专用的骨干网络 (保持原样使用 StdResBlock，避免破坏预训练权重结构)
    """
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
    """轻量级潜变量自编码器：用于将像素图映射到潜空间并重建。"""
    def __init__(self, in_channels=1, latent_channels=8, base_channels=32, downsample_factor=4, num_res_blocks=2, variational=True):
        super().__init__()
        self.variational = bool(variational)
        if downsample_factor not in (1, 2, 4, 8):
            raise ValueError(f"LATENT_DOWNSAMPLE_FACTOR 仅支持 1/2/4/8，当前为 {downsample_factor}")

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
            channel_mult=(1, 2, 4, 8)   # (1,2,4,4)→(1,2,4,8)：down3 128→256, bottleneck 256→512，解决深层信息瓶颈
        )
        print(f"初始化扩散模型 (Expanded版), dropout率: {dropout_rate}, Unet输入通道: {unet_in_channels}")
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
            raise ValueError(f"不支持的 LATENT_TRAINING_PHASE: {phase}")
        self.latent_training_phase = phase

        if not (self.latent_enable and self.latent_autoencoder is not None):
            return

        # 默认 joint: AE 与 diffusion 都可训练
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

        # 2) 推导潜空间目标尺寸（优先使用显式 target_hr_size）
        if target_hr_size is None:
            target_hr_h = lr_image.shape[-2] * int(self.upscale_factor)
            target_hr_w = lr_image.shape[-1] * int(self.upscale_factor)
        else:
            target_hr_h, target_hr_w = int(target_hr_size[0]), int(target_hr_size[1])

        # 1) 像素域 LR 对齐到 HR 尺寸后再编码到潜空间，避免直接在潜空间做大倍率插值
        if self.latent_lr_align_mode == 'pixel_upsample_then_encode':
            # 🌟修改：将 bilinear 改为 bicubic，与训练时保持严格一致
            lr_aligned = F.interpolate(lr_image, size=(target_hr_h, target_hr_w), mode='bicubic', align_corners=False)
            z_lr = self.latent_autoencoder.encode(lr_aligned, sample=False)
        else:
            z_lr = self.latent_autoencoder.encode(lr_image, sample=False)

        if self.latent_scale_factor != 1.0:
            z_lr = z_lr * self.latent_scale_factor

        latent_scale = int(LATENT_DOWNSAMPLE_FACTOR)
        z_target_h = max(1, int(np.ceil(target_hr_h / float(latent_scale))))
        z_target_w = max(1, int(np.ceil(target_hr_w / float(latent_scale))))

        # 3) 在潜空间执行扩散 SR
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

        # 4) 解码回像素空间
        hr_image = self.latent_autoencoder.decode(z_hr, output_size=(target_hr_h, target_hr_w))

        # 5) 与原流程保持兼容：可选中心裁剪、可选归一化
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

            # diffusion_only + 冻结AE：编码阶段显式 no_grad，彻底剥离 AE 反向图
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

            # 固定同一噪声，保证扩散主损失与预测重建辅助损失使用一致的前向样本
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

# ==============================================================================
#  J-Net / NAFNet 核心组件 (用于新的 UNet)
#  目标：平滑、去网格、强残差学习
# ==============================================================================

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class SCA(nn.Module):
    """Simplified Channel Attention"""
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
    """wrapper 适配接口"""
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
    """
    Decoder 部分使用的平滑卷积块
    使用 GroupNorm + SiLU 保证平滑
    """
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
            # 改用 Stride=2 的卷积来下采样，保留更多信息
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1),
            ResBlock(in_channels, out_channels, dropout_rate)
        )
    def forward(self, x): return self.maxpool_conv(x)

class Up(nn.Module):
    def __init__(self, dec_ch, skip_ch, out_ch, dropout_rate=0.0, use_norm=False):
        super().__init__()
        self.hidden_ch = dec_ch // 2

        # === 回归 Bilinear ===
        # 配合 CELoss，Bilinear 不会产生明显的鱼鳞纹，且能提供自然的平滑度
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
        self.up_conv = nn.Conv2d(dec_ch, self.hidden_ch, kernel_size=3, padding=1, bias=False)
        
        self.act = nn.SiLU(inplace=True) 
        self.conv = DoubleConv(self.hidden_ch + skip_ch, out_ch, dropout_rate=dropout_rate, use_norm=use_norm)

    def forward(self, x1, x2, target_size=None):
        x1 = self.upsample(x1)
        x1 = self.up_conv(x1)
        x1 = self.act(x1)
        
        if target_size is not None:
             # 统一使用 bilinear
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

# ==============================================================================
# ICNR 初始化 (Aitken et al. 2017, "Checkerboard artifact free sub-pixel conv")
# ------------------------------------------------------------------------------
# PixelShuffle 的 r² 个输出通道初始权重完全相同 → 初始 PixelShuffle ≡ NN upsample
# 训练开始时无格点；之后即使学到高频，也不会从随机初始化阶段继承系统性周期偏置
# ==============================================================================
def icnr_init(tensor, upscale_factor=2, initializer=None):
    """
    tensor: shape [out_ch * r², in_ch, k, k] —— PixelShuffle 前卷积的 weight
    """
    if initializer is None:
        def initializer(t):
            return init.kaiming_normal_(t, mode='fan_out', nonlinearity='relu')
    r = upscale_factor
    out_ch_full = tensor.shape[0]
    assert out_ch_full % (r * r) == 0, \
        f"ICNR: out_ch {out_ch_full} must be divisible by r² = {r*r}"
    # 先初始化 [out_ch, in_ch, k, k]
    sub_shape = [out_ch_full // (r * r)] + list(tensor.shape[1:])
    sub_kernel = torch.zeros(sub_shape)
    initializer(sub_kernel)
    # 然后每个 out_ch 复制 r² 次 → r² 个通道共享同一核
    sub_kernel = sub_kernel.repeat_interleave(r * r, dim=0)
    tensor.data.copy_(sub_kernel)


# ==============================================================================
# 抗格点 PixelShuffle 上采块 (每块放大 2×)
# ------------------------------------------------------------------------------
# 结构 = buffer_conv → pre_ps_conv(ICNR) → PixelShuffle(2×) → refine_conv
# 设计要点：
#   1. 前后双层 3×3 Conv 缓冲，消化残余周期偏置
#   2. ICNR 初始化 pre_ps_conv，开局等效 NN 上采（无格点）
#   3. 4× 拆成 2×+2× 两级，格点概率指数级下降 (Aitken 论文实验证实)
# ==============================================================================
class PixelShuffleUpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        r = 2
        self.buffer_conv = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1)
        self.pre_ps_conv = nn.Conv2d(in_ch, out_ch * r * r, kernel_size=3, padding=1)
        self.ps = nn.PixelShuffle(r)
        self.refine_conv = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.act = nn.SiLU(inplace=True)
        self._upscale_factor = r  # 供外部 ICNR 重初始化用

    def forward(self, x):
        x = self.act(self.buffer_conv(x))
        x = self.pre_ps_conv(x)
        x = self.ps(x)
        x = self.act(self.refine_conv(x))
        return x


class UNet(nn.Module):
    def __init__(self, n_channels_in=1, n_channels_out=1, bilinear=True, upscale_factor=1, dropout_rate=0.0, use_norm=True, **kwargs):
        super(UNet, self).__init__()
        self.n_channels_in = n_channels_in
        self.n_channels_out = n_channels_out
        self.dropout_rate = dropout_rate
        self.upscale_factor = upscale_factor

        base = 64
        print(f"初始化 UNet (Base={base}, Mode=PixelShuffle(ICNR), NAFBlock)")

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

        # === Final Upscale: 双重卷积 + PixelShuffle + ICNR (抗模糊 + 抗格点) ===
        # 4× 拆成 2× + 2× 两级,格点风险指数级下降
        self.final_upscale = None
        if upscale_factor > 1:
            layers = []
            current_scale = 1
            while current_scale < upscale_factor:
                layers.append(PixelShuffleUpBlock(base, base))
                current_scale *= 2
            self.final_upscale = nn.Sequential(*layers)
            print(f"  └─ Final Upscale: {len([m for m in self.final_upscale if isinstance(m, PixelShuffleUpBlock)])} × PixelShuffleUpBlock (ICNR)")

        self.outc = nn.Conv2d(base, n_channels_out, kernel_size=1)
        self._initialize_weights()

    def _initialize_weights(self):
        # 第 1 步：标准 Kaiming 初始化所有 Conv / Norm
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)

        # 第 2 步【关键】：Kaiming 之后，对 PixelShuffle 前的卷积重新做 ICNR
        # 否则随机初始化会让开局就有格点
        n_icnr = 0
        for m in self.modules():
            if isinstance(m, PixelShuffleUpBlock):
                icnr_init(m.pre_ps_conv.weight, upscale_factor=m._upscale_factor)
                if m.pre_ps_conv.bias is not None:
                    init.constant_(m.pre_ps_conv.bias, 0)
                n_icnr += 1
        if n_icnr > 0:
            print(f"  └─ ICNR 初始化已应用于 {n_icnr} 个 PixelShuffleUpBlock（初始无格点）")

    def forward(self, x, target_hr_size=None):
        # 【2026-04 抗模糊升级】所有插值从 bilinear → bicubic
        # 原因: bilinear 本身是模糊源,即使 PixelShuffle 支路学得好也被 base 拖平
        # bicubic 相比 bilinear 天然保留 0.3-0.5 dB 更多高频,作为更锐利的保底基线
        if self.n_channels_in > self.n_channels_out:
            base = x[:, 0:1, :, :]
        else:
            base = x

        # === Base 基底: bicubic(抗模糊保底) ===
        if target_hr_size is not None and base.shape[-2:] != target_hr_size:
            base = F.interpolate(base, size=target_hr_size, mode='bicubic', align_corners=False)

        # 2. 网络前向传播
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

        # Logits 尺寸兜底(PixelShuffle 已到目标尺寸时此分支通常不触发)
        if target_hr_size is not None and logits.shape[-2:] != target_hr_size:
            logits = F.interpolate(logits, size=target_hr_size, mode='bicubic', align_corners=False)

        # 3. 对齐并相加(兜底,几乎不触发)
        if base.shape[-2:] != logits.shape[-2:]:
            base = F.interpolate(base, size=logits.shape[-2:], mode='bicubic', align_corners=False)

        return logits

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
    """
    【注意】类名保持为 UNet_4x_Progressive 是为了兼容你的 main.py 调用，
    但实质上这已经是一个 Flat Dilated ResNet (扁平空洞残差网络)。
    
    架构特点：
    1. 无下采样 (No Pooling)，全程保持高分辨率。
    2. 使用空洞卷积 (Dilated Conv) 扩大感受野，捕捉稀疏点之间的联系。
    3. 全局残差学习 (Global Residual Learning)。
    """
    def __init__(self, n_channels_in=1, n_channels_out=1, dropout_rate=0.0, **kwargs):
        super(UNet_4x_Progressive, self).__init__()
        self.upscale_factor = 1 # ✅ 新增：默认设置为 1 (因为是扁平网络)
        
        # 内部特征通道数 (可以根据显存大小调整，64是标准)
        n_feats = 64
        # 网络的深度 (残差块数量)
        n_resblocks = 16 
        
        print(f"初始化 Flat Dilated ResNet 模型 (去网格模式)")

        # === 1. 头部 (Head) ===
        # 将输入映射到特征空间
        self.head = nn.Conv2d(n_channels_in, n_feats, kernel_size=3, padding=1, bias=True)

        # === 2. 身体 (Body) - 混合空洞率 ===
        # 使用不同的空洞率序列来覆盖不同的尺度
        # 例如: 1, 2, 4, 8, 4, 2, 1... 循环
        blocks = []
        dilations = [1, 2, 4, 8] # 周期性空洞率
        for i in range(n_resblocks):
            current_dilation = dilations[i % len(dilations)]
            blocks.append(DilatedResidualBlock(n_feats, dilation=current_dilation, dropout_rate=dropout_rate))
        
        self.body = nn.Sequential(*blocks)

        # === 【新增】平滑层 (Smoothing Block) ===
        # 连续两个 d=1 的普通卷积，用于混合特征，消除棋盘格
        self.smooth = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # === 3. 尾部 (Tail) ===
        # 将特征映射回圖像空間 (1通道)
        self.tail = nn.Conv2d(n_feats, n_channels_out, kernel_size=3, padding=1, bias=True)

        # 归一化统计量 (保留以防加载报错)
        self.register_buffer("global_sqrt_max", torch.tensor(0.0))
        self.register_buffer("global_max_intensity", torch.tensor(0.0))
        self.register_buffer("res_gamma", torch.tensor(1.0)) # 用于控制残差权重的参数

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # 使用 Kaiming 初始化，更有利于深层网络收敛
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x, target_hr_size=None):
        # 1. 提取基础图像 (Base)
        base = x[:, 0:1, :, :] 

        # 2. 网络主体前向传播
        out = self.head(x)
        out = self.body(out)
        
        # === 应用平滑层 ===
        out = self.smooth(out)
        
        out = self.tail(out) 

        # === 【最终修正版】 ===
        # 1. 去掉 tanh：允许残差超过 1.0，解决"不够亮"的问题
        # 2. 加上 0.1 缩放：防止初始化时波动太大导致 NaN (必加！)
        final_output = base + out * 0.1 
        
        # 3. 修改：移除训练时的硬截断，防止梯度死区
        # 训练时允许轻微超出 [-1, 1]，让 Loss 函数去约束它，而不是强行切断梯度
        if not self.training:
             final_output = torch.clamp(final_output, -1.0, 1.0)
        
        # 裁剪逻辑
        if target_hr_size is not None:
             if final_output.shape[-2:] != target_hr_size:
                final_output = final_output[..., :target_hr_size[0], :target_hr_size[1]]

        return final_output

    def update_sr_factor(self, factor):
        pass