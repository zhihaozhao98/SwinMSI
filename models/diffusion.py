import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import math
# 新增导入
from config import (
    DIFFUSION_CLIP_EACH_STEP,
    DIFFUSION_FINAL_CLIP_RANGE,
    AUTO_CROP_TO_REF,
    LAMBDA_GRAD, LAMBDA_FFT, LAMBDA_TV,
    DIFFUSION_ETA, DIFFUSION_SAMPLING_STEPS,
)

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
        model_mean_type='epsilon',
        model_var_type='fixed_small'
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

    @property
    def device(self):
        return next(self.denoise_model.parameters()).device

    def _lambda_t(self, t):
        T = self.timesteps
        # 使用余弦调度或线性调度，这里为了配合你现有的逻辑，使用反转的线性调度
        # 当 t=0, result -> 1.0 (HR)
        # 当 t=T, result -> 0.0 (LR)
        return 1.0 - (t.float() / T)

    def q_sample(self, x_start, t, noise=None, y=None):
        """
        标准 Brownian Bridge: x_t = (1-λ_t) y + λ_t x0 + σ_t ε
        σ_t^2 = λ_t (1-λ_t)
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        if self.use_bbdm and y is not None:
            lam = self._lambda_t(t).view(-1, 1, 1, 1)
            sigma = torch.sqrt(lam * (1 - lam))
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

    def p_losses(self, x_start, t, lr_cond, noise=None, loss_type_override=None, **kwargs):
        """
        训练损失函数 - 增强版 (解决模糊问题)
        """
        if noise is None:
            noise = torch.randn_like(x_start)
            
        # 1. 生成 LR 上采样作为条件 y (BBDM 终点)
        lr_upscaled = F.interpolate(lr_cond, size=x_start.shape[2:], mode='bilinear', align_corners=False)
        
        # 2. 加噪得到 x_t (BBDM 混合状态)
        x_noisy = self.q_sample(x_start, t, noise=noise, y=lr_upscaled)
        
        # 3. 模型预测 (预测 x0)
        model_output = self.denoise_model(x_noisy, t, lr_cond=lr_cond, target_hr_size=x_start.shape[-2:])
        
        # 4. 基础像素损失
        target = x_start
        loss_pixel = F.l1_loss(model_output, target)
        
        # ============================================================
        # === 新增：抗模糊损失项 (Anti-Blur Losses) ===
        # ============================================================
        
        # A. 梯度损失 (Gradient Loss) - 强迫边缘锐利
        # 计算 x (水平) 和 y (垂直) 方向的梯度
        def gradient(img):
            h_grad = torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:])
            v_grad = torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :])
            return h_grad, v_grad
            
        pred_h, pred_v = gradient(model_output)
        true_h, true_v = gradient(target)
        loss_grad = F.l1_loss(pred_h, true_h) + F.l1_loss(pred_v, true_v)
        
        def compute_tv_loss(img):
            """
            简易版 TV Loss，稳定且有效
            """
            h_variation = torch.mean(torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]))
            w_variation = torch.mean(torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]))
            return h_variation + w_variation

        # B. TV Loss (新增：平滑去网格)
        loss_tv = compute_tv_loss(model_output) # 调用上面定义的新函数

        # C. 频域损失 (FFT Loss) - 强迫恢复高频纹理
        # 将图像转到频域，比较频谱的差异
        fft_pred = torch.fft.fftn(model_output, dim=(-2, -1))
        fft_target = torch.fft.fftn(target, dim=(-2, -1))
        
        # 比较实部和虚部 (L1)
        loss_fft = F.l1_loss(torch.real(fft_pred), torch.real(fft_target)) + \
                   F.l1_loss(torch.imag(fft_pred), torch.imag(fft_target))

        # C. FFT Loss：轻权重恢复高频，不主导外观
        # loss_fft = torch.tensor(0.0, device=self.device)
        # if LAMBDA_FFT > 0:
        #     fft_pred = torch.fft.fftn(model_output, dim=(-2, -1))
        #     fft_target = torch.fft.fftn(target, dim=(-2, -1))
        #     # 仅约束幅度，减少相位带来的不稳定
        #     loss_fft = F.l1_loss(torch.abs(fft_pred), torch.abs(fft_target))

        # === 组合 Loss ===
        # 现在的策略：主要是 L1 保证准确，微弱的 Grad 保证轮廓，TV 保证平滑
        total_loss = loss_pixel + \
                     (LAMBDA_GRAD * loss_grad) + \
                     (LAMBDA_FFT * loss_fft) + \
                     (LAMBDA_TV * loss_tv)
        
        return {
            'loss': total_loss, 
            'loss_pixel': loss_pixel.item(),
            'loss_grad': loss_grad.item(),
            'loss_fft': loss_fft.item(),
            'loss_tv': loss_tv.item()
        }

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
        # 1. 准备 BBDM 所需的 y (虽然标准 DDPM 公式不用，但为了兼容性保留或用于后续扩展)
        lr_upscaled = F.interpolate(lr_cond, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        # 2. 预测噪声 (✅ 关键修改: 传入 lr_cond 用于 PixelShuffle)
        noise_pred = self.denoise_model(x, t, lr_cond=lr_cond, target_hr_size=target_hr_size)
        
        # 3. 提取系数
        sqrt_one_minus = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_cum = self.extract(self.sqrt_recip_alphas_cumprod, t, x.shape)
        
        # 4. 反推 x0 (这里目前是标准 DDPM 逻辑)
        pred_x0 = sqrt_recip_cum * (x - sqrt_one_minus * noise_pred)
        # === 🚩【恢复 Clamp】===
        pred_x0 = torch.clamp(pred_x0, DIFFUSION_FINAL_CLIP_RANGE[0], DIFFUSION_FINAL_CLIP_RANGE[1])
        
        # 5. 计算后验均值
        model_mean = (
            self.extract(self.posterior_mean_coef1, t, x.shape) * pred_x0 +
            self.extract(self.posterior_mean_coef2, t, x.shape) * x
        )
        
        # 6. 加入随机项 (Langevin 动力学)
        if t_index > 0:
            var_t = self.extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            x_prev = model_mean + torch.sqrt(var_t) * noise
        else:
            x_prev = model_mean
        if DIFFUSION_CLIP_EACH_STEP:
            x_prev = torch.clamp(x_prev, DIFFUSION_FINAL_CLIP_RANGE[0], DIFFUSION_FINAL_CLIP_RANGE[1])
        return x_prev

    @torch.no_grad()
    def p_sample_ddim(self, x, t, t_prev, lr_cond, eta=None, target_hr_size=None):
        """
        DDIM/BBDM 采样步 (预测 x0 模式)
        """
        if eta is None: eta = self.eta
        
        lr_up = F.interpolate(lr_cond, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        # 1. 模型直接输出预测的 x0
        pred_x0 = self.denoise_model(x, t, lr_cond=lr_cond, target_hr_size=target_hr_size)
        
        # 2. 截断数值防止溢出
        pred_x0 = pred_x0.clamp(DIFFUSION_FINAL_CLIP_RANGE[0], DIFFUSION_FINAL_CLIP_RANGE[1])

        if self.use_bbdm:
            # 计算参数
            lam_t = self._lambda_t(t).view(-1, 1, 1, 1)
            lam_prev = self._lambda_t(t_prev).view(-1, 1, 1, 1)
            
            # BBDM 反向推导 x_{t-1}
            # 公式: x_{t-1} = (1 - λ_{prev})y + λ_{prev}x0 + σ_{prev} * noise
            # 这里的 x0 使用 pred_x0 替代
            
            # 确定性部分 (Mean)
            x_prev = (1 - lam_prev) * lr_up + lam_prev * pred_x0
            
            # 随机部分 (仅当 eta > 0)
            if eta > 0:
                sigma_prev = torch.sqrt(lam_prev * (1 - lam_prev)) * eta
                noise = torch.randn_like(x)
                x_prev = x_prev + sigma_prev * noise
            if DIFFUSION_CLIP_EACH_STEP:
                x_prev = torch.clamp(x_prev, DIFFUSION_FINAL_CLIP_RANGE[0], DIFFUSION_FINAL_CLIP_RANGE[1])
            return x_prev
        else:
            # Fallback DDIM logic for standard diffusion (simplified)
            alpha = self.extract(self.alphas_cumprod, t, x.shape)
            alpha_prev = self.extract(self.alphas_cumprod, t_prev, x.shape)
            sigma = eta * ((1 - alpha_prev) / (1 - alpha) * (1 - alpha / alpha_prev)).sqrt()
            
            # Reconstruct noise from x and pred_x0 to keep standard formulas working if needed
            # But usually we construct next step directly
            dir_xt = (1. - alpha_prev - sigma**2).sqrt() * torch.randn_like(x) # Simplified
            x_prev = alpha_prev.sqrt() * pred_x0 + dir_xt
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

        if self.use_bbdm:
            # 此时 t=T, lambda=0. x_T = y.
            y = F.interpolate(lr_cond, size=shape[2:], mode='bilinear', align_corners=False)
            
            # 起始点直接就是 y (LR图像)
            # 不需要加随机噪声，或者加极小一点点作为扰动
            img = y.clone() 
        else:
            img = torch.randn(shape, device=device)

        times = self.get_sampling_timesteps(num_steps, device)
        for i in tqdm(range(num_steps), desc='DDIM Sampling', disable=not verbose):
            t = int(times[i]); t_prev = int(times[i+1])
            t_tensor = torch.full((b,), t, device=device, dtype=torch.long)
            t_prev_tensor = torch.full((b,), t_prev, device=device, dtype=torch.long)
            img = self.p_sample_ddim(img, t_tensor, t_prev_tensor, lr_cond, eta=eta, target_hr_size=target_hr_size)
        return img

    @torch.no_grad()
    def super_resolution(self, lr_image, sampler='ddim', num_sampling_steps=None,
                         eta=None, verbose=True, output_norm=False, target_hr_size=None, hr_ref_size=None):
        """
        从LR图像生成对应的HR图像
        """
        # 输入验证
        if lr_image.dim() != 4:
            raise ValueError(f"输入图像应该是4D张量 [B,C,H,W], 但是得到 {lr_image.dim()}D")
        if sampler not in ['ddim', 'ddpm']:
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
        if getattr(self, 'use_bbdm', False):
            if sampler == 'ddpm':
                print("BBDM不支持ddpm，切换到ddim")
                sampler = 'ddim'
            start_image = F.interpolate(lr_norm, size=target_hr_size, mode='bilinear', align_corners=False)
            hr_norm = self.p_sample_loop_ddim(
                hr_shape, lr_norm, num_sampling_steps, eta=eta,
                verbose=verbose, target_hr_size=target_hr_size, start_image=start_image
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
    def __init__(self, base_unet, time_embedding_dim=256, upscale_factor=4): 
        # 注意：这里的 upscale_factor 专门用于 lr_encoder
        super().__init__()
        self.base_unet = base_unet
        
        # 1. 构建 LR 编码器 (使用传入的 4倍)
        self.lr_encoder = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), 
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64 * (upscale_factor ** 2), 3, 1, 1),
            nn.PixelShuffle(upscale_factor), 
            nn.Conv2d(64, 1, 3, 1, 1)
        )

        self.upscale_factor = 1 
        print(f"[ConditionedUNet] LR编码器放大倍数: {upscale_factor}x (PixelShuffle), SR输出头放大倍数: 1x (Identity)")

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_embedding_dim),
            nn.Linear(time_embedding_dim, time_embedding_dim),
            nn.GELU(),
            nn.Linear(time_embedding_dim, time_embedding_dim)
        )
        self.time_projections = nn.ModuleDict({
            'down1': nn.Linear(time_embedding_dim, 64), 'down2': nn.Linear(time_embedding_dim, 128),
            'down3': nn.Linear(time_embedding_dim, 256), 'down4': nn.Linear(time_embedding_dim, 512),
            'bottleneck': nn.Linear(time_embedding_dim, 1024), 'up1': nn.Linear(time_embedding_dim, 512),
            'up2': nn.Linear(time_embedding_dim, 256), 'up3': nn.Linear(time_embedding_dim, 128),
            'up4': nn.Linear(time_embedding_dim, 64)
        })
        self.sr_head = self._build_sr_head()

    def _build_sr_head(self):
        if self.upscale_factor == 1:
            return nn.Identity()
        layers = []
        factor = int(self.upscale_factor)
        in_ch = 64
        while factor > 1:
            layers += [
                nn.Conv2d(in_ch, 4 * in_ch, kernel_size=3, padding=1, bias=True),
                nn.PixelShuffle(2),
                nn.SiLU(inplace=True),
            ]
            factor //= 2
        return nn.Sequential(*layers)

    def forward(self, x, t, lr_cond, target_hr_size=None):
        lr_feature = self.lr_encoder(lr_cond)
        t_emb = self.time_mlp(t)
        if lr_feature.shape[-2:] != x.shape[-2:]:
             lr_feature = F.interpolate(lr_feature, size=x.shape[-2:], mode='bilinear')

        # 2. 拼接条件
        model_input = torch.cat([x, lr_feature], dim=1)
        # U-Net 编码器
        x1 = self.base_unet.inc(model_input); x1 = x1 + self.time_projections['down1'](t_emb)[:, :, None, None]
        x2 = self.base_unet.down1(x1);  x2 = x2 + self.time_projections['down2'](t_emb)[:, :, None, None]
        x3 = self.base_unet.down2(x2);  x3 = x3 + self.time_projections['down3'](t_emb)[:, :, None, None]
        x4 = self.base_unet.down3(x3);  x4 = x4 + self.time_projections['down4'](t_emb)[:, :, None, None]
        x5 = self.base_unet.down4(x4);  x5 = x5 + self.time_projections['bottleneck'](t_emb)[:, :, None, None]
        x5 = self.base_unet.bottleneck_dropout(x5)

        # U-Net 解码器
        x = self.base_unet.up1(x5, x4)
        x = x + self.time_projections['up1'](t_emb)[:, :, None, None]
        x = self.base_unet.up2(x, x3)
        x = x + self.time_projections['up2'](t_emb)[:, :, None, None]
        x = self.base_unet.up3(x, x2)
        x = x + self.time_projections['up3'](t_emb)[:, :, None, None]
        x = self.base_unet.up4(x, x1)
        x = x + self.time_projections['up4'](t_emb)[:, :, None, None]
        
        # 输出层
        x = self.sr_head(x)
        out = self.base_unet.final_head(x)
        
        # 尺寸对齐
        if target_hr_size is not None and out.shape[-2:] != target_hr_size:
            out = F.interpolate(out, size=target_hr_size, mode='bilinear', align_corners=False)
            
        return out

    def update_sr_factor(self, new_factor):
        """
        更新超分辨率因子并重建上采样头
        """
        new_factor = int(new_factor)
        if new_factor != self.upscale_factor:
            self.upscale_factor = new_factor
            self.sr_head = self._build_sr_head()
        return self