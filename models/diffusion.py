import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import math

# 从 config 导入配置，保持灵活性
from config import (
    DIFFUSION_CLIP_EACH_STEP,
    DIFFUSION_FINAL_CLIP_RANGE,
    AUTO_CROP_TO_REF,
    LAMBDA_GRAD, 
    LAMBDA_FFT, 
    LAMBDA_TV, 
    LAMBDA_DS,
    LAMBDA_X0,
    LAMBDA_NOISE,
    DIFFUSION_ETA, 
    DIFFUSION_SAMPLING_STEPS,
    MEAN_SAMPLING_EXIT_POINT,
    BBDM_BRIDGE_VARIANCE_SCALE,
    USE_BBDM,
    NORM_STRATEGY,
    # [新增] DS loss 退化一致性参数
    DS_PSF_KERNEL_SIZE,
    DS_PSF_SIGMA,
    DS_DOWNSAMPLE_MODE,
    DS_DOWNSAMPLE_ALIGN_CORNERS,
    # [新增] loss mask 配置
    LOSS_MASK_LR01_THRESHOLD,
    LOSS_MASK_BLUR_KERNEL_SIZE,
    LOSS_MASK_BLUR_SIGMA,
    LAMBDA_BG,
    LAMBDA_SSIM,
    SSIM_TIME_GATE,
    DIFFUSION_LOSS_EVAL_NOISE_SEED,
    DIFFUSION_LOSS_MODE,
    LATENT_ENABLE,
    LATENT_USE_PURE_MSE,
    LATENT_OUTPUT_RESIDUAL,
    USE_PIXEL_RESIDUAL,
    LAMBDA_PERCEPTUAL,
    PERCEPTUAL_TIME_GATE,
)


class _VGGFeatureExtractor(nn.Module):
    """
    轻量 VGG19 特征提取器，用于扩散训练的感知损失。
    提取 conv1_2, conv2_2, conv3_4 三层特征（浅到中层），
    聚焦纹理/边缘/局部结构，适合超分辨率任务。
    参考: ESRGAN / Real-ESRGAN 的标准做法。
    """
    _LAYER_INDICES = [3, 8, 17]  # conv1_2, conv2_2, conv3_4

    def __init__(self):
        super().__init__()
        try:
            import torchvision
            try:
                vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.DEFAULT).features
            except Exception:
                vgg = torchvision.models.vgg19(pretrained=True).features
        except ImportError:
            raise ImportError("需要 torchvision 来使用 VGG 感知损失: pip install torchvision")

        layers = list(vgg.children())
        self.slices = nn.ModuleList()
        prev = 0
        for idx in self._LAYER_INDICES:
            self.slices.append(nn.Sequential(*layers[prev:idx + 1]))
            prev = idx + 1

        for p in self.parameters():
            p.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        """输入 x: [B, 1, H, W] 范围 [0, 1]，输出多层特征列表"""
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        feats = []
        h = x
        for s in self.slices:
            h = s(h)
            feats.append(h)
        return feats


def _get_group_num(channels: int, num_groups: int = 32) -> int:
    if channels % num_groups == 0:
        return num_groups
    for g in (16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1

def _infer_dropout_p(module: nn.Module) -> float:
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            return float(m.p)
    return 0.0

class _IncResBlock(nn.Module):
    """
    避免 circular import：在 diffusion.py 内提供一个“ResBlock 等价入口块”
    让 base_unet.inc 能从 65ch 开始吃条件特征。
    """
    def __init__(self, in_channels: int, out_channels: int, dropout_p: float = 0.0):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)

        self.in_layers = nn.Sequential(
            nn.GroupNorm(num_groups=_get_group_num(self.in_channels), num_channels=self.in_channels, eps=1e-6, affine=True),
            nn.SiLU(),
            nn.Conv2d(self.in_channels, self.out_channels, 3, padding=1),
        )
        self.out_layers = nn.Sequential(
            nn.GroupNorm(num_groups=_get_group_num(self.out_channels), num_channels=self.out_channels, eps=1e-6, affine=True),
            nn.SiLU(),
            nn.Dropout(p=float(dropout_p)),
            nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1),
        )
        self.skip = nn.Conv2d(self.in_channels, self.out_channels, 1) if self.in_channels != self.out_channels else nn.Identity()

    def forward(self, x):
        h = self.in_layers(x)
        h = self.out_layers(h)
        return self.skip(x) + h

class GaussianDiffusion(nn.Module):
    """
    基于DDPM (Denoising Diffusion Probabilistic Models)的条件扩散模型
    用于超分辨率重建任务
    """
    def __init__(
        self,
        denoise_model,
        *,
        timesteps=1000,
        beta_schedule="linear",
        beta_start=1e-4,
        beta_end=2e-2,
        # === 新增BBDM参数 ===
        use_bbdm=False,
        model_mean_type='pred_x0',
        model_var_type='fixed_small',
        use_latent=False,
        latent_use_pure_mse=True,
        # ===================
    ):
        super().__init__()
        self.denoise_model = denoise_model  # UNet作为去噪模型
        self.timesteps = timesteps
        self.eta = DIFFUSION_ETA  # 默认用 config 里的 eta
        self.sampling_steps = DIFFUSION_SAMPLING_STEPS  # 采样步数直接用 config

        # === 存储BBDM配置 ===
        self.use_bbdm = use_bbdm
        self.model_mean_type = model_mean_type
        self.model_var_type = model_var_type
        self.use_latent = bool(use_latent)
        self.latent_use_pure_mse = bool(latent_use_pure_mse)
        # ===================
        self.use_log_domain = False

        # 设置噪声调度
        if beta_schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, timesteps)
        elif beta_schedule == "cosine":
            s = 0.008
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps)
            alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.clip(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"未知的beta调度: {beta_schedule}")
        
        self.register_buffer('betas', betas)
        
        # 计算扩散过程中的alpha参数
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # 存储预计算值以加速训练和采样
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        
        # 计算扩散过程中的系数
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas', torch.sqrt(1.0 / alphas))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod))

        # 计算后验方差
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer('posterior_log_variance', torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2', (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))
        if self.use_bbdm:
            self.model_mean_type = 'pred_x0'
            self.objective = 'pred_x0'

        # === 新增：初始化归一化 Buffer (即使不训练，也先占位) ===
        self.register_buffer('global_sqrt_max', torch.tensor(1.0))
        self.register_buffer('global_max_intensity', torch.tensor(1.0))

        # === VGG 感知损失特征提取器（懒初始化，仅在 LAMBDA_PERCEPTUAL > 0 时创建）===
        # 使用 dict 容器存储 VGG，避免 nn.Module.__setattr__ 自动将其注册为子模块
        # 这样 VGG 权重不会进入 state_dict，保存的 checkpoint 不会污染推理加载
        # （VGG 是 frozen 的 ImageNet 预训练权重，训练过程中不更新，无需保存）
        self._vgg_container = {}

    def _get_vgg_features(self):
        """懒加载 VGG 特征提取器，避免推理时浪费显存。VGG 不会进入 state_dict。"""
        if LAMBDA_PERCEPTUAL <= 0:
            return None
        if 'vgg' not in self._vgg_container:
            self._vgg_container['vgg'] = _VGGFeatureExtractor().to(self.device).eval()
            print(f"✓ VGG 感知损失特征提取器已加载 (layers: conv1_2, conv2_2, conv3_4)")
        return self._vgg_container['vgg']

    @property
    def device(self):
        return next(self.denoise_model.parameters()).device

    def _lambda_t(self, t):
        T = self.timesteps
        # 使用余弦调度或线性调度，这里为了配合你现有的逻辑，使用反转的线性调度
        # 当 t=0, result -> 1.0 (HR)
        # 当 t=T, result -> 0.0 (LR)
        return 1.0 - (t.float() / T)

    def _latent_safe_clamp(self, pred_x0, lr_ref=None):
        """
        潜空间稳态截断：
        1) 以条件分支 lr_ref 的动态范围为中心，避免 out-of-manifold 解码伪影
        2) 保留兜底绝对边界，防止数值爆炸
        """
        if lr_ref is None:
            return pred_x0.clamp(-12.0, 12.0)

        lr_min = lr_ref.amin(dim=(1, 2, 3), keepdim=True)
        lr_max = lr_ref.amax(dim=(1, 2, 3), keepdim=True)
        span = (lr_max - lr_min).clamp(min=1e-6)
        margin = torch.clamp(span * 0.75, min=2.0, max=10.0)

        safe_min = torch.clamp(lr_min - margin, min=-20.0, max=20.0)
        safe_max = torch.clamp(lr_max + margin, min=-20.0, max=20.0)
        safe_max = torch.maximum(safe_max, safe_min + 1e-6)

        return torch.max(torch.min(pred_x0, safe_max), safe_min)

    def q_sample(self, x_start, t, noise=None, y=None):
        """
        标准 Brownian Bridge: x_t = (1-λ_t) y + λ_t x0 + σ_t ε
        论文口径: δ_t = 2 * s * λ_t * (1-λ_t)
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        if self.use_bbdm and y is not None:
            lam = self._lambda_t(t).view(-1, 1, 1, 1)
            sigma = torch.sqrt((2.0 * float(BBDM_BRIDGE_VARIANCE_SCALE) * lam * (1 - lam)).clamp(min=0.0))
            return (1 - lam) * y + lam * x_start + sigma * noise
        else:
            # 回退标准 DDPM (保持原始逻辑)
            alpha_bar_t = self.extract(self.alphas_cumprod, t, x_start.shape)
            return alpha_bar_t.sqrt() * x_start + (1 - alpha_bar_t).sqrt() * noise

    def get_gradient(self, img):
        """计算图像梯度"""
        h_grad = torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:])
        v_grad = torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :])
        return h_grad, v_grad

    def _gaussian_blur2d_constant(self, x, kernel_size: int, sigma: float):
        """
        Constant(0) padding 的 Gaussian blur，更贴近 scipy.ndimage.gaussian_filter(mode='constant').
        x: [B,C,H,W]
        """
        return self._gaussian_blur2d(x, kernel_size=kernel_size, sigma=sigma, pad_mode="constant", pad_value=0.0)

    def _gaussian_blur2d(self, x, kernel_size: int, sigma: float, pad_mode: str = "constant", pad_value: float = 0.0):
        """
        可选 padding 的 Gaussian blur。
        - pad_mode='constant' 时等价于常量填充；
        - pad_mode='reflect' 更贴近 PSF 合成脚本中的 gaussian_filter(..., mode='reflect')。
        """
        k = int(kernel_size)
        if k <= 1:
            return x
        if (k % 2) == 0:
            k = k + 1
        s = float(sigma)
        if s <= 0:
            return x

        # 1D kernel
        half = k // 2
        t = torch.arange(-half, half + 1, device=x.device, dtype=x.dtype)
        g = torch.exp(-0.5 * (t / s) ** 2)
        g = g / (g.sum() + 1e-12)

        # separable: horiz then vert
        B, C, H, W = x.shape
        pad = (half, half, half, half)
        pad_mode_eff = str(pad_mode).lower()
        if pad_mode_eff not in ("constant", "reflect", "replicate"):
            pad_mode_eff = "constant"

        # 小图在 reflect 模式可能因 pad>=size 触发错误，自动回退 replicate。
        if pad_mode_eff == "reflect" and (H <= half or W <= half):
            pad_mode_eff = "replicate"

        if pad_mode_eff == "constant":
            x_pad = F.pad(x, pad, mode="constant", value=float(pad_value))
        else:
            x_pad = F.pad(x, pad, mode=pad_mode_eff)

        g_h = g.view(1, 1, 1, k).repeat(C, 1, 1, 1)
        g_v = g.view(1, 1, k, 1).repeat(C, 1, 1, 1)

        y = F.conv2d(x_pad, g_h, bias=None, stride=1, padding=0, groups=C)
        y = F.conv2d(y, g_v, bias=None, stride=1, padding=0, groups=C)
        return y

    def _block_reduce_mean_edge_pad(self, x, target_hw):
        """
        近似对齐 read_imzml_and_downsampling-PSF.py 的 block_reduce(mean)：
        1) 先用 edge(=replicate) 补齐到块大小的整数倍；
        2) 再做 avg_pool2d 逐块求均值。
        """
        out_h, out_w = int(target_hw[0]), int(target_hw[1])
        _, _, h, w = x.shape

        if out_h <= 0 or out_w <= 0:
            return F.interpolate(x, size=(max(out_h, 1), max(out_w, 1)), mode='area')

        # 用几何比例估计块大小（通常为 4x）。
        k_h = max(1, int(round(h / float(out_h))))
        k_w = max(1, int(round(w / float(out_w))))

        pad_h = (k_h - (h % k_h)) % k_h
        pad_w = (k_w - (w % k_w)) % k_w

        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')

        y = F.avg_pool2d(x, kernel_size=(k_h, k_w), stride=(k_h, k_w))

        # 维度兜底：如果块估计造成尺寸偏差，统一拉回目标大小。
        if y.shape[-2:] != (out_h, out_w):
            y = F.interpolate(y, size=(out_h, out_w), mode='area')
        return y

    def p_losses(self, x_start, t, lr_cond, noise=None, loss_type_override=None, **kwargs):
        """
        训练损失函数 - 增强版 (解决模糊问题)
        """
        deterministic_eval = bool(kwargs.get('deterministic_eval', False))
        noise_seed = int(kwargs.get('noise_seed', DIFFUSION_LOSS_EVAL_NOISE_SEED))

        if noise is None:
            if deterministic_eval:
                generator = torch.Generator(device=x_start.device)
                generator.manual_seed(noise_seed)
                noise = torch.randn(
                    x_start.shape,
                    generator=generator,
                    device=x_start.device,
                    dtype=x_start.dtype,
                )
            else:
                noise = torch.randn_like(x_start)

        # BBDM 条件 y：仅在尺寸不一致时插值，避免对已对齐潜变量做二次平滑
        if lr_cond.shape[-2:] == x_start.shape[-2:]:
            lr_upscaled = lr_cond
        else:
            lr_upscaled = F.interpolate(lr_cond, size=x_start.shape[2:], mode='bicubic', align_corners=False)

        x_noisy = self.q_sample(x_start, t, noise=noise, y=lr_upscaled)
        model_output = self.denoise_model(x_noisy, t, lr_cond=lr_cond, target_hr_size=x_start.shape[-2:])

        target = x_start

        # 潜变量扩散模式：默认仅使用 x0-MSE，避免把像素域的 mask/SSIM/FFT 直接套在潜空间上。
        if bool(self.use_latent) and bool(self.latent_use_pure_mse):
            loss_latent_mse = F.mse_loss(model_output, target)
            return {
                'loss': loss_latent_mse,
                'loss_pixel': float(loss_latent_mse.detach().item()),
                'loss_mse': float(loss_latent_mse.detach().item()),
                'loss_fg': 0.0,
                'loss_bg': 0.0,
                'loss_tv': 0.0,
                'loss_ds': 0.0
            }

        # 论文风格基线：BBDM 单一噪声 L2（不叠加其他辅助损失）
        if str(DIFFUSION_LOSS_MODE).lower() == 'paper_l2' and bool(self.use_bbdm):
            lam = self._lambda_t(t).view(-1, 1, 1, 1)
            sigma = torch.sqrt((2.0 * float(BBDM_BRIDGE_VARIANCE_SCALE) * lam * (1 - lam)).clamp(min=0.0))

            # 论文等价残差形式（更稳定）：
            # x_t - x0 = (1-λ)(y-x0) + σϵ
            # 令网络输出 x0_hat，则预测残差为 x_t - x0_hat
            a_t = (1.0 - lam)
            pred_bridge = x_noisy - model_output
            target_bridge = a_t * (lr_upscaled - target) + sigma * noise
            loss_noise = F.mse_loss(pred_bridge, target_bridge)
            return {
                'loss': loss_noise,
                'loss_noise': float(loss_noise.detach().item()),
                'loss_fg': 0.0,
                'loss_bg': 0.0,
                'loss_grad': 0.0,
                'loss_fft': 0.0,
                'loss_tv': 0.0,
                'loss_ds': 0.0,
            }

        # === Run16 稳态分支：纯 MSE（保留其余路径以便回退对比） ===
        if str(DIFFUSION_LOSS_MODE).lower() == 'pure_mse':
            pred = torch.clamp(model_output, DIFFUSION_FINAL_CLIP_RANGE[0], DIFFUSION_FINAL_CLIP_RANGE[1])
            loss_mse = F.mse_loss(pred, target)
            return {
                'loss': loss_mse,
                'loss_pixel': float(loss_mse.detach().item()),
                'loss_fg': 0.0,
                'loss_bg': 0.0,
                'loss_grad': 0.0,
                'loss_fft': 0.0,
                'loss_tv': 0.0,
                'loss_ds': 0.0
            }

        # 统一映射到 [0,1]
        pred01 = torch.clamp((model_output + 1.0) * 0.5, 0.0, 1.0)
        tgt01  = torch.clamp((target + 1.0) * 0.5, 0.0, 1.0)
        lr01   = torch.clamp((lr_cond + 1.0) * 0.5, 0.0, 1.0)

        threshold = float(LOSS_MASK_LR01_THRESHOLD) 
        
        # 1. 找出 LR 中的前景
        lr_mask_base = (lr01 > threshold).float()
        lr_mask_up = F.interpolate(lr_mask_base, size=pred01.shape[-2:], mode='nearest')
        
        # 2. 找出 HR (Target) 中的前景
        hr_mask_base = (tgt01 > threshold).float()
        
        # 3. 取并集！(只要 LR 放大后有信号，或者真实 HR 有信号，都算前景)
        combined_mask = torch.max(lr_mask_up, hr_mask_base)
        
        # 4. 软化边缘 (保留你的 Gaussian Blur 逻辑，这很好)
        hr_mask = self._gaussian_blur2d_constant(
            combined_mask,
            kernel_size=int(LOSS_MASK_BLUR_KERNEL_SIZE),
            sigma=float(LOSS_MASK_BLUR_SIGMA)
        ).clamp(0.0, 1.0)

        def masked_l1(a, b, m, eps=1e-8):
            return (torch.abs(a - b) * m).sum() / (m.sum() + eps)

        # ✅ 像素损失：前景为主 + 背景弱约束
        loss_fg = masked_l1(model_output, target, hr_mask)
        bg_mask = (1.0 - hr_mask)
        loss_bg = masked_l1(model_output, target, bg_mask)

        # 背景权重从 config 读取（原硬编码 0.01 导致边缘线框伪影）
        loss_pixel = loss_fg + (LAMBDA_BG * loss_bg)

        # 2) DS 计算：仅当权重 > 0 时计算，节省显存与算力
        if LAMBDA_DS > 0:
            ds_mode = str(DS_DOWNSAMPLE_MODE).lower()
            if ds_mode in ("block_mean", "block_reduce", "psf_block_mean"):
                # 与 PSF 合成流程对齐：reflect 高斯模糊 + block mean 下采样。
                sr_blurred = self._gaussian_blur2d(
                    pred01,
                    kernel_size=int(DS_PSF_KERNEL_SIZE),
                    sigma=float(DS_PSF_SIGMA),
                    pad_mode="reflect",
                )
                sr_downsampled01 = self._block_reduce_mean_edge_pad(sr_blurred, target_hw=lr01.shape[-2:])
            else:
                # 兼容旧路径（interpolate 模式）
                sr_blurred = self._gaussian_blur2d_constant(
                    pred01,
                    kernel_size=int(DS_PSF_KERNEL_SIZE),
                    sigma=float(DS_PSF_SIGMA)
                )
                sr_downsampled01 = F.interpolate(
                    sr_blurred,
                    size=lr01.shape[-2:],
                    mode=str(DS_DOWNSAMPLE_MODE),
                    align_corners=bool(DS_DOWNSAMPLE_ALIGN_CORNERS) if str(DS_DOWNSAMPLE_MODE) in ("bilinear", "bicubic", "trilinear") else None
                )
            loss_ds = masked_l1(sr_downsampled01, lr01, lr_mask_base)
        else:
            loss_ds = torch.zeros((), device=target.device, dtype=target.dtype)

        # 3) Grad：仅当权重 > 0 时计算
        if LAMBDA_GRAD > 0:
            def gradient(img01):
                h = torch.abs(img01[:, :, :, :-1] - img01[:, :, :, 1:])
                v = torch.abs(img01[:, :, :-1, :] - img01[:, :, 1:, :])
                return h, v

            pred_h, pred_v = gradient(pred01)
            true_h, true_v = gradient(tgt01)
            mask_h = hr_mask[:, :, :, :-1] * hr_mask[:, :, :, 1:]
            mask_v = hr_mask[:, :, :-1, :] * hr_mask[:, :, 1:, :]
            loss_grad = masked_l1(pred_h, true_h, mask_h) + masked_l1(pred_v, true_v, mask_v)
        else:
            loss_grad = torch.zeros((), device=target.device, dtype=target.dtype)

        # 4) FFT：仅当权重 > 0 时计算
        if LAMBDA_FFT > 0:
            fft_pred = torch.fft.fftn(pred01 * hr_mask, dim=(-2, -1))
            fft_tgt  = torch.fft.fftn(tgt01  * hr_mask, dim=(-2, -1))
            loss_fft = F.l1_loss(torch.abs(fft_pred), torch.abs(fft_tgt))
        else:
            loss_fft = torch.zeros((), device=target.device, dtype=target.dtype)

        # 5) SSIM Loss：局部窗口度量 + 时间门控（仅低噪声样本参与）
        if LAMBDA_SSIM > 0:
            def _ssim_loss_masked(pred, target, mask, window_size=11, eps=1e-6):
                """计算前景区域的 1-SSIM loss"""
                C1 = 0.01 ** 2
                C2 = 0.03 ** 2
                pad = window_size // 2
                
                # 用 mask 加权的输入
                p = pred * mask
                t_m = target * mask
                
                # 均值 (用 avg_pool 近似局部窗口)
                mu_p = F.avg_pool2d(p, window_size, stride=1, padding=pad)
                mu_t = F.avg_pool2d(t_m, window_size, stride=1, padding=pad)
                mu_m = F.avg_pool2d(mask, window_size, stride=1, padding=pad).clamp(min=eps)
                
                # 校正为 masked 均值
                mu_p = mu_p / mu_m
                mu_t = mu_t / mu_m
                
                # 方差和协方差
                sigma_p2 = F.avg_pool2d(p * p, window_size, stride=1, padding=pad) / mu_m - mu_p ** 2
                sigma_t2 = F.avg_pool2d(t_m * t_m, window_size, stride=1, padding=pad) / mu_m - mu_t ** 2
                sigma_pt = F.avg_pool2d(p * t_m, window_size, stride=1, padding=pad) / mu_m - mu_p * mu_t
                
                sigma_p2 = sigma_p2.clamp(min=0)
                sigma_t2 = sigma_t2.clamp(min=0)
                
                # SSIM 公式
                numerator = (2 * mu_p * mu_t + C1) * (2 * sigma_pt + C2)
                denominator = (mu_p ** 2 + mu_t ** 2 + C1) * (sigma_p2 + sigma_t2 + C2)
                ssim_map = numerator / (denominator + eps)
                
                # 仅在前景区域取平均
                mask_pool = F.avg_pool2d(mask, window_size, stride=1, padding=pad)
                fg_weight = (mask_pool > 0.1).float()
                if fg_weight.sum() < 1:
                    return torch.tensor(0.0, device=pred.device)
                return 1.0 - (ssim_map * fg_weight).sum() / (fg_weight.sum() + eps)
            
            # === 时间门控：仅 t < T * SSIM_TIME_GATE 的样本参与 SSIM 计算 ===
            # 高噪声 (大 t) 样本的 pred_x0 结构模糊，SSIM 梯度方向随机，反而干扰优化
            ssim_t_threshold = int(self.timesteps * SSIM_TIME_GATE)
            low_t_mask = (t < ssim_t_threshold)  # [B] boolean
            
            if low_t_mask.sum() > 0:
                loss_ssim = _ssim_loss_masked(
                    pred01[low_t_mask], tgt01[low_t_mask], hr_mask[low_t_mask]
                )
            else:
                # 极罕见：batch 内所有样本都是高噪声步（概率 ≈ 0.5^32）
                loss_ssim = torch.tensor(0.0, device=pred01.device)
        else:
            loss_ssim = torch.tensor(0.0, device=model_output.device)

        # TV：仅当权重 > 0 时计算，避免 LAMBDA_TV=0 时白白浪费 GPU 算力
        if LAMBDA_TV > 0:
            def compute_tv_loss_masked(img, mask, eps=1e-8):
                mask_h = mask[:, :, :-1, :] * mask[:, :, 1:, :]
                mask_v = mask[:, :, :, :-1] * mask[:, :, :, 1:]
                h_var = (torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]) * mask_h).sum() / (mask_h.sum() + eps)
                w_var = (torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]) * mask_v).sum() / (mask_v.sum() + eps)
                return h_var + w_var
            loss_tv = compute_tv_loss_masked(model_output, hr_mask)
        else:
            loss_tv = torch.tensor(0.0, device=model_output.device)

        # 6) VGG 感知损失：多层特征对齐，迫使模型产生锐利的高频细节
        # 与 SSIM 相同的时间门控——高噪声 pred_x0 的 VGG 特征无意义
        if LAMBDA_PERCEPTUAL > 0:
            vgg = self._get_vgg_features()
            if vgg is not None:
                perc_t_threshold = int(self.timesteps * PERCEPTUAL_TIME_GATE)
                perc_t_mask = (t < perc_t_threshold)

                if perc_t_mask.sum() > 0:
                    # 保持梯度链完整：pred → VGG features → loss → 回传至 UNet
                    pred_for_vgg = pred01[perc_t_mask]
                    tgt_for_vgg = tgt01[perc_t_mask]

                    # 使用 float32 计算 VGG（保证数值稳定）
                    # target 不需要梯度，用 no_grad 节省显存
                    with torch.amp.autocast('cuda', enabled=False):
                        pred_feats = vgg(pred_for_vgg.float())
                        with torch.no_grad():
                            tgt_feats = vgg(tgt_for_vgg.float())

                    loss_perceptual = torch.tensor(0.0, device=target.device)
                    for pf, tf in zip(pred_feats, tgt_feats):
                        loss_perceptual = loss_perceptual + F.l1_loss(pf, tf)
                    loss_perceptual = loss_perceptual / len(pred_feats)
                else:
                    loss_perceptual = torch.tensor(0.0, device=target.device)
            else:
                loss_perceptual = torch.tensor(0.0, device=target.device)
        else:
            loss_perceptual = torch.tensor(0.0, device=target.device)

        # === 总损失 ===
        # L = λ_x0·L1 + λ_ssim·SSIM + λ_grad·Grad + λ_perceptual·VGG
        total_loss = LAMBDA_X0 * loss_pixel

        if LAMBDA_SSIM > 0:
            total_loss = total_loss + (LAMBDA_SSIM * loss_ssim)
        if LAMBDA_DS > 0:
            total_loss = total_loss + (LAMBDA_DS * loss_ds)
        if LAMBDA_GRAD > 0:
            total_loss = total_loss + (LAMBDA_GRAD * loss_grad)
        if LAMBDA_FFT > 0:
            total_loss = total_loss + (LAMBDA_FFT * loss_fft)
        if LAMBDA_TV > 0:
            total_loss = total_loss + (LAMBDA_TV * loss_tv)
        if LAMBDA_PERCEPTUAL > 0:
            total_loss = total_loss + (LAMBDA_PERCEPTUAL * loss_perceptual)

        # 只返回实际启用的损失项
        result = {
            'loss': total_loss,
            'loss_pixel': loss_pixel.item(),
            'loss_fg': loss_fg.item(),
            'loss_bg': loss_bg.item(),
        }
        if LAMBDA_SSIM > 0:
            result['loss_ssim'] = loss_ssim.item()
        if LAMBDA_DS > 0:
            result['loss_ds'] = loss_ds.item()
        if LAMBDA_GRAD > 0:
            result['loss_grad'] = loss_grad.item()
        if LAMBDA_FFT > 0:
            result['loss_fft'] = loss_fft.item()
        if LAMBDA_TV > 0:
            result['loss_tv'] = loss_tv.item()
        if LAMBDA_PERCEPTUAL > 0:
            result['loss_perceptual'] = loss_perceptual.item()
        return result

    def extract(self, a, t, x_shape):
        """提取系数并reshape为 [B, 1, 1, 1] 以便广播"""
        batch_size = t.shape[0]
        t = t.to(a.device)
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    @torch.no_grad()
    def p_sample(self, x, t, t_index, lr_cond, target_hr_size=None):
        """
        DDPM采样 (标准反向过程)
        """
        clip_min, clip_max = DIFFUSION_FINAL_CLIP_RANGE[0], DIFFUSION_FINAL_CLIP_RANGE[1]

        # 1. 准备 BBDM 所需的 y（尺寸已一致时避免重复插值）
        if lr_cond.shape[-2:] == x.shape[-2:]:
            lr_upscaled = lr_cond
        else:
            lr_upscaled = F.interpolate(lr_cond, size=x.shape[2:], mode='bicubic', align_corners=False)
        
        # 2. 由于训练目标是 pred_x0，这里直接把模型输出视为 x0 预测
        pred_x0 = self.denoise_model(x, t, lr_cond=lr_cond, target_hr_size=target_hr_size)

        # 3. 截断数值防止溢出
        if getattr(self, 'use_latent', False):
            pred_x0 = self._latent_safe_clamp(pred_x0, lr_ref=lr_upscaled)
        else:
            pred_x0 = torch.clamp(pred_x0, clip_min, clip_max)
        
        # 4. 计算后验均值
        model_mean = (
            self.extract(self.posterior_mean_coef1, t, x.shape) * pred_x0 +
            self.extract(self.posterior_mean_coef2, t, x.shape) * x
        )
        
        # 5. 加入随机项 (Langevin 动力学)
        if t_index > 0:
            var_t = self.extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            x_prev = model_mean + torch.sqrt(var_t) * noise
        else:
            x_prev = model_mean
        if DIFFUSION_CLIP_EACH_STEP:
            x_prev = torch.clamp(x_prev, clip_min, clip_max)
        return x_prev

    @torch.no_grad()
    def p_sample_ddim(self, x, t, t_prev, lr_cond, eta=None, target_hr_size=None, use_mean_sampling=False):
        """
        DDIM/BBDM 采样步 (预测 x0 模式)
        """
        if eta is None: eta = self.eta

        if lr_cond.shape[-2:] == x.shape[-2:]:
            lr_up = lr_cond
        else:
            lr_up = F.interpolate(lr_cond, size=x.shape[2:], mode='bicubic', align_corners=False)

        # 1. 模型直接输出预测的 x0
        pred_x0 = self.denoise_model(x, t, lr_cond=lr_cond, target_hr_size=target_hr_size)

        # 稳态截断：潜空间使用 3-sigma，像素空间使用配置范围
        if getattr(self, 'use_latent', False):
            pred_x0 = self._latent_safe_clamp(pred_x0, lr_ref=lr_up)
        else:
            pred_x0 = pred_x0.clamp(DIFFUSION_FINAL_CLIP_RANGE[0], DIFFUSION_FINAL_CLIP_RANGE[1])

        if getattr(self, 'use_bbdm', False):
            lam_prev = self._lambda_t(t_prev).view(-1, 1, 1, 1)
            x_prev = (1 - lam_prev) * lr_up + lam_prev * pred_x0
            if eta > 0 and (not bool(use_mean_sampling)):
                sigma_prev = torch.sqrt((2.0 * float(BBDM_BRIDGE_VARIANCE_SCALE) * lam_prev * (1 - lam_prev)).clamp(min=0.0)) * eta
                noise = torch.randn_like(x)
                x_prev = x_prev + sigma_prev * noise
        else:
            alpha = self.extract(self.alphas_cumprod, t, x.shape)
            alpha_prev = self.extract(self.alphas_cumprod, t_prev, x.shape)

            denom = (1. - alpha).sqrt().clamp(min=1e-8)
            pred_noise = (x - alpha.sqrt() * pred_x0) / denom

            sigma = eta * ((1 - alpha_prev) / (1 - alpha) * (1 - alpha / alpha_prev)).sqrt()
            dir_coeff = (1. - alpha_prev - sigma ** 2).clamp(min=0.0).sqrt()
            dir_xt = dir_coeff * pred_noise

            random_noise = torch.randn_like(x) if eta > 0 else 0.0
            x_prev = alpha_prev.sqrt() * pred_x0 + dir_xt + sigma * random_noise

        if DIFFUSION_CLIP_EACH_STEP:
            if getattr(self, 'use_latent', False):
                x_prev = self._latent_safe_clamp(x_prev, lr_ref=lr_up)
            else:
                x_prev = torch.clamp(x_prev, DIFFUSION_FINAL_CLIP_RANGE[0], DIFFUSION_FINAL_CLIP_RANGE[1])

        return x_prev

    def get_sampling_timesteps(self, num_steps, device):
        """生成采样时间步"""
        if num_steps > self.timesteps:
            raise ValueError(f"采样步数 {num_steps} 不能大于训练步数 {self.timesteps}")
        
        # 线性间隔
        steps = torch.linspace(self.timesteps - 1, 0, steps=num_steps + 1, device=device).long()
        return steps

    @torch.no_grad()
    def p_sample_loop(self, shape, lr_cond, verbose=True, target_hr_size=None):
        """DDPM采样循环"""
        b = shape[0]; device = self.device
        img = torch.randn(shape, device=device)
        for i in tqdm(reversed(range(0, self.timesteps)), desc='DDPM Sampling', disable=not verbose):
            t = torch.full((b,), i, device=device, dtype=torch.long)
            img = self.p_sample(img, t, i, lr_cond, target_hr_size=target_hr_size)
        return img

    @torch.no_grad()
    def p_sample_loop_ddim(self, shape, lr_cond, num_steps, eta=None, verbose=True,
                           target_hr_size=None, start_image=None):
        if eta is None: eta = self.eta
        b = shape[0]; device = self.device

        if getattr(self, 'use_bbdm', False):
            if lr_cond.shape[-2:] == shape[2:]:
                y = lr_cond
            else:
                y = F.interpolate(lr_cond, size=shape[2:], mode='bicubic', align_corners=False)
            img = start_image.clone() if start_image is not None else y.clone()
            pbar_desc = 'BBDM Sampling'
        else:
            # 非BBDM的DDIM必须从标准高斯噪声起步
            img = torch.randn(shape, device=device)
            pbar_desc = 'DDIM Sampling'

        times = self.get_sampling_timesteps(num_steps, device)
        for i in tqdm(range(num_steps), desc=pbar_desc, disable=not verbose):
            t = int(times[i]); t_prev = int(times[i+1])
            t_tensor = torch.full((b,), t, device=device, dtype=torch.long)
            t_prev_tensor = torch.full((b,), t_prev, device=device, dtype=torch.long)
            use_mean = bool(getattr(self, 'use_bbdm', False)) and (int(MEAN_SAMPLING_EXIT_POINT) >= 0) and (t <= int(MEAN_SAMPLING_EXIT_POINT))
            img = self.p_sample_ddim(
                img,
                t_tensor,
                t_prev_tensor,
                lr_cond,
                eta=eta,
                target_hr_size=target_hr_size,
                use_mean_sampling=use_mean,
            )
        return img

    @torch.no_grad()
    def super_resolution(self, lr_image, sampler='ddim', num_sampling_steps=None,
                         eta=None, verbose=True, output_norm=False, target_hr_size=None, hr_ref_size=None):
        """
        从LR图像生成对应的HR图像
        支持 sampler='direct' 模式：跳过扩散采样链，让 UNet 直接做单步预测（诊断用）
        """
        # 输入验证
        if lr_image.dim() != 4:
            raise ValueError(f"输入图像应该是4D张量 [B,C,H,W], 但是得到 {lr_image.dim()}D")
        if sampler not in ['ddim', 'ddpm', 'direct']:
            raise ValueError(f"不支持的采样器: {sampler}")
        if eta is None:
            eta = self.eta
        if num_sampling_steps is None:
            num_sampling_steps = self.sampling_steps
        if num_sampling_steps > self.timesteps:
            raise ValueError(f"采样步数 {num_sampling_steps} 不能大于训练步数 {self.timesteps}")
        self.eval(); self.denoise_model.eval()

        batch_size, channels, _, _ = lr_image.shape
        if target_hr_size is None:
            hr_height = lr_image.shape[2] * self.denoise_model.upscale_factor
            hr_width  = lr_image.shape[3] * self.denoise_model.upscale_factor
            target_hr_size = (hr_height, hr_width)

        lr_norm = lr_image

        hr_shape = (batch_size, channels, target_hr_size[0], target_hr_size[1])

        # ====== 单步直接预测模式（诊断用）======
        # 跳过整个扩散采样链，直接用 bicubic 上采样的 LR 作为 x_t，t=T-1 做单步预测。
        # 关键：必须用 t=T-1（≈999），因为在 BBDM 中：
        #   t=0  → λ=1 → 模型期望输入≈HR（恒等映射）
        #   t=T  → λ=0 → 模型期望输入≈LR_up（真正的SR任务）
        # 用途：验证模型的单步SR能力是否超过 bicubic，排除采样链误差累积的影响。
        if sampler == 'direct':
            if verbose:
                print(f"[SamplingPath] mode=DIRECT (单步预测, t={self.timesteps-1}, 无扩散采样链)")
            lr_up = F.interpolate(lr_norm, size=target_hr_size, mode='bicubic', align_corners=False)
            # t=T-1：告诉模型"你看到的是接近 LR_up 的输入，请预测 HR"
            t_high = torch.full((batch_size,), self.timesteps - 1, device=self.device, dtype=torch.long)
            pred_x0 = self.denoise_model(lr_up, t_high, lr_cond=lr_norm, target_hr_size=target_hr_size)
            hr_norm = pred_x0.clamp(DIFFUSION_FINAL_CLIP_RANGE[0], DIFFUSION_FINAL_CLIP_RANGE[1])
        elif verbose:
            mode_name = 'BBDM' if getattr(self, 'use_bbdm', False) else 'DDPM'
            print(f"[SamplingPath] mode={mode_name}, sampler={sampler}, steps={num_sampling_steps}, eta={eta}")

        if sampler != 'direct':
            if getattr(self, 'use_bbdm', False):
                if sampler == 'ddpm':
                    print("BBDM不支持ddpm，切换到ddim")
                hr_norm = self.p_sample_loop_ddim(
                    hr_shape, lr_norm, num_sampling_steps, eta=eta,
                    verbose=verbose, target_hr_size=target_hr_size, start_image=None
                )
            else:
                if sampler == 'ddpm':
                    hr_norm = self.p_sample_loop(hr_shape, lr_norm, verbose=verbose,
                                                 target_hr_size=target_hr_size)
                else:
                    hr_norm = self.p_sample_loop_ddim(
                        hr_shape, lr_norm, num_sampling_steps, eta=eta,
                        verbose=verbose, target_hr_size=target_hr_size, start_image=None
                )

        hr_image = hr_norm
        if hr_ref_size and AUTO_CROP_TO_REF:
            th, tw = hr_ref_size; h, w = hr_image.shape[-2:]
            if th <= h and tw <= w and (th != h or tw != w):
                top = (h - th)//2; left = (w - tw)//2
                hr_image = hr_image[..., top:top+th, left:left+tw]
        if output_norm:
            hr_image = (hr_image - hr_image.min()) / (hr_image.max() - hr_image.min() + 1e-8)
        return hr_image

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class ConditionedUNet(nn.Module):
    def __init__(self, base_unet, time_embedding_dim=256, upscale_factor=4, x_channels=1, cond_channels=1):
        super().__init__()
        self.base_unet = base_unet
        self.upscale_factor = 1  # UNet 主体等尺输出（HR resolution）
        self.cond_feature_channels = 128

        # ============================================================
        # 【重大修改】LR 编码器：Resize + Conv，输出 128 通道，减少条件分支信息瓶颈
        # ============================================================
        self.lr_encoder = nn.Sequential(
            nn.Conv2d(int(cond_channels), self.cond_feature_channels, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(self.cond_feature_channels, self.cond_feature_channels, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(self.cond_feature_channels, self.cond_feature_channels, 3, 1, 1),
        )

        # ===== 核心修复：替换 base_unet.inc，使其直接接收 65ch（不再 adapter 压缩）=====
        old_inc = getattr(self.base_unet, "inc", None)
        old_in = int(getattr(old_inc, "in_channels", 2)) if old_inc is not None else 2
        old_out = int(getattr(old_inc, "out_channels", 32)) if old_inc is not None else 32
        drop_p = _infer_dropout_p(old_inc) if old_inc is not None else 0.0

        inc_in = int(x_channels) + int(self.cond_feature_channels)
        self.base_unet.inc = _IncResBlock(in_channels=inc_in, out_channels=old_out, dropout_p=drop_p)
        print(f"[ConditionedUNet] BaseUNet入口层改造: {old_in}ch -> {inc_in}ch (out={old_out}, dropout={drop_p})；已移除 input_adapter 瓶颈")
        # =====================================================================

        # 时间嵌入 MLP（保持）
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_embedding_dim),
            nn.Linear(time_embedding_dim, time_embedding_dim),
            nn.GELU(),
            nn.Linear(time_embedding_dim, time_embedding_dim)
        )
        
        # 动态获取各层通道数，适配不同宽度的 UNet (如 32 vs 64 起始通道)
        c_inc = self._get_out_channels(self.base_unet.inc)
        c_down1 = self._get_out_channels(base_unet.down1)
        c_down2 = self._get_out_channels(base_unet.down2)
        c_down3 = self._get_out_channels(base_unet.down3)
        c_down4 = self._get_out_channels(base_unet.down4)
        c_up1 = self._get_out_channels(base_unet.up1)
        c_up2 = self._get_out_channels(base_unet.up2)
        c_up3 = self._get_out_channels(base_unet.up3)
        c_up4 = self._get_out_channels(base_unet.up4)

        self.time_projections = nn.ModuleDict({
            'down1': nn.Linear(time_embedding_dim, c_inc),
            'down2': nn.Linear(time_embedding_dim, c_down1),
            'down3': nn.Linear(time_embedding_dim, c_down2),
            'down4': nn.Linear(time_embedding_dim, c_down3),
            'bottleneck': nn.Linear(time_embedding_dim, c_down4),
            'up1': nn.Linear(time_embedding_dim, c_up1),
            'up2': nn.Linear(time_embedding_dim, c_up2),
            'up3': nn.Linear(time_embedding_dim, c_up3),
            'up4': nn.Linear(time_embedding_dim, c_up4)
        })

        # 潜变量路径可选残差基线：out = lr_up + out_res
        self.latent_output_residual = bool(LATENT_OUTPUT_RESIDUAL)
        
        self.sr_head = nn.Identity()

    def _get_out_channels(self, module):
        """辅助函数：动态获取模块的输出通道数"""
        # 遍历寻找最后一个 Conv2d
        for m in reversed(list(module.modules())):
            if isinstance(m, nn.Conv2d):
                return m.out_channels
        # 如果没有 Conv2d，尝试寻找 Linear
        for m in reversed(list(module.modules())):
            if isinstance(m, nn.Linear):
                return m.out_features
        # 默认回退
        raise ValueError(f"无法自动确定模块 {type(module).__name__} 的输出通道数，请检查模型结构")

    def forward(self, x, t, lr_cond, target_hr_size=None):
        # 1) Resize: LR -> HR (使用 bicubic 与 BBDM 的 y 路径保持一致)
        lr_up = F.interpolate(lr_cond, size=x.shape[-2:], mode='bicubic', align_corners=False)

        # 2) LR特征: cond_ch -> 128ch
        lr_feature = self.lr_encoder(lr_up)

        # 3) 直接拼接成 65ch（不再 input_adapter）
        model_input = torch.cat([x, lr_feature], dim=1)

        # 4) 时间嵌入 + UNet（base_unet.inc 已经能吃 65ch）
        t_emb = self.time_mlp(t)

        x1 = self.base_unet.inc(model_input)
        x1 = x1 + self.time_projections['down1'](t_emb)[:, :, None, None]

        x2 = self.base_unet.down1(x1)
        x2 = x2 + self.time_projections['down2'](t_emb)[:, :, None, None]

        x3 = self.base_unet.down2(x2)
        x3 = x3 + self.time_projections['down3'](t_emb)[:, :, None, None]

        x4 = self.base_unet.down3(x3)
        x4 = x4 + self.time_projections['down4'](t_emb)[:, :, None, None]

        x5 = self.base_unet.down4(x4)
        x5 = x5 + self.time_projections['bottleneck'](t_emb)[:, :, None, None]
        x5 = self.base_unet.bottleneck_dropout(x5)

        x = self.base_unet.up1(x5, x4)
        x = x + self.time_projections['up1'](t_emb)[:, :, None, None]

        x = self.base_unet.up2(x, x3)   
        x = x + self.time_projections['up2'](t_emb)[:, :, None, None]

        x = self.base_unet.up3(x, x2)
        x = x + self.time_projections['up3'](t_emb)[:, :, None, None]

        x = self.base_unet.up4(x, x1)
        x = x + self.time_projections['up4'](t_emb)[:, :, None, None]

        # 6) 输出
        out_res = self.base_unet.final_head(self.sr_head(x))

        # 像素空间全局残差连接：output = bicubic(LR) + UNet_residual
        # 模型只需学习 HR - bicubic(LR) 的高频残差
        # 保底质量 = bicubic（即使模型输出全零也不会比 bicubic 差）
        if bool(USE_PIXEL_RESIDUAL):
            out = lr_up + out_res
        else:
            out = out_res

        if target_hr_size is not None and out.shape[-2:] != target_hr_size:
            out = F.interpolate(out, size=target_hr_size, mode='bicubic', align_corners=False)
        return out