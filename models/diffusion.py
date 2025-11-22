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
    LAMBDA_X0, LAMBDA_BG, LAMBDA_TV,
    LAMBDA_NOISE,
    DIFFUSION_ETA, DIFFUSION_SAMPLING_STEPS,
    LOSS_TYPE  # 新增导入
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

    @property
    def device(self):
        return next(self.denoise_model.parameters()).device

    def q_sample(self, x_start, t, noise=None, y=None):
        """
        稳健的 BBDM 前向加噪 (Unified Formula)
        """
        if noise is None:
            noise = torch.randn_like(x_start)
            
        # 提取系数
        alpha_bar_t = self.extract(self.alphas_cumprod, t, x_start.shape)
        sqrt_alpha_bar = alpha_bar_t.sqrt()
        one_minus_sqrt_alpha = 1.0 - sqrt_alpha_bar
        sqrt_one_minus_alpha = (1.0 - alpha_bar_t).sqrt()
        
        if self.use_bbdm and y is not None:
            # BBDM 修正公式: 在 x0 和 y 之间插值 + 噪声
            # t=0 -> x0; t=T -> y (假设 alpha_bar_T ≈ 0)
            # 这种写法比之前的 m_t 更数值稳定
            return sqrt_alpha_bar * x_start + one_minus_sqrt_alpha * y + sqrt_one_minus_alpha * noise
        else:
            # 标准 DDPM
            return sqrt_alpha_bar * x_start + sqrt_one_minus_alpha * noise

    def get_gradient(self, img):
        """计算图像梯度"""
        h_grad = torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:])
        v_grad = torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :])
        return h_grad, v_grad

    def p_losses(self, x_start, t, lr_cond, noise=None, 
                 loss_type_override=None, current_epoch=None, total_epochs=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        # 1. 准备条件
        lr_upscaled = F.interpolate(lr_cond, size=x_start.shape[2:], mode='bilinear', align_corners=False)

        # 2. 加噪 (使用上面修正后的 q_sample)
        x_noisy = self.q_sample(x_start, t, noise=noise, y=lr_upscaled if self.use_bbdm else None)
        
        # 3. 预测
        noise_pred = self.denoise_model(x_noisy, t, lr_cond=lr_cond, target_hr_size=x_start.shape[-2:])

        # 4. 计算 Loss
        # A. 噪声预测损失 (主任务，保证扩散过程稳定)
        # 使用 MSE，比 L1 收敛更快且不容易震荡
        loss_noise = F.mse_loss(noise_pred, noise)
        
        # B. 强度加权重建损失 (辅助任务，解决峰丢失)
        # 反推 x0
        alpha_bar_t = self.extract(self.alphas_cumprod, t, x_start.shape).clamp(min=1e-5)
        sqrt_alpha_bar = alpha_bar_t.sqrt()
        one_minus_sqrt_alpha = 1.0 - sqrt_alpha_bar
        sqrt_one_minus_alpha = (1.0 - alpha_bar_t).sqrt()
        
        if self.use_bbdm:
            # 严格对应 q_sample 的反解
            pred_x0 = (x_noisy - one_minus_sqrt_alpha * lr_upscaled - sqrt_one_minus_alpha * noise_pred) / sqrt_alpha_bar
        else:
            pred_x0 = (x_noisy - sqrt_one_minus_alpha * noise_pred) / sqrt_alpha_bar
            
        # 软截断：保留梯度，但限制范围
        pred_x0_loss = pred_x0.clamp(-1.1, 1.1)
        
        # === 温和的强度加权 (Soft Intensity Weighting) ===
        # 归一化强度 [0, 1]
        norm_int = (x_start + 1.0) * 0.5
        
        # 权重公式: 1 + 4 * intensity
        # 结果: 背景权重=1, 最强峰权重=5
        # 这比之前的 Top-K (20倍) 温和得多，安全！
        pixel_weight = 1.0 + 4.0 * norm_int
        
        # 密度归一化：防止全背景图片的 Loss 被稀释
        # 只在信号区域计算加权 L1
        diff = torch.abs(pred_x0_loss - x_start)
        weighted_diff = diff * pixel_weight
        
        loss_recon = torch.mean(weighted_diff)

        # 5. 组合 Loss
        # 噪声损失为主(1.0)，重建损失为辅(0.2)
        # 这样既保证了去噪能力，又给强峰提供了足够的梯度指引
        loss = 1.0 * loss_noise + 0.2 * loss_recon
        
        return loss

    def extract(self, a, t, x_shape):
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
        pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)
        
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
            
        return x_prev

    @torch.no_grad()
    def p_sample_ddim(self, x, t, t_prev, lr_cond, eta=None, target_hr_size=None):
        """
        DDIM 采样 (推理专用)
        """
        if eta is None: eta = self.eta
        
        lr_upscaled = F.interpolate(lr_cond, size=x.shape[2:], mode='bilinear', align_corners=False)
        noise_pred = self.denoise_model(x, t, lr_cond=lr_cond, target_hr_size=target_hr_size)

        # 提取参数
        alpha_t = self.extract(self.alphas_cumprod, t, x.shape)
        alpha_prev = self.extract(self.alphas_cumprod, t_prev, x.shape)
        
        sqrt_alpha_t = alpha_t.sqrt()
        sqrt_alpha_prev = alpha_prev.sqrt()
        
        # 对应 q_sample 中的系数
        coef_y_t = 1.0 - sqrt_alpha_t
        coef_y_prev = 1.0 - sqrt_alpha_prev
        
        sigma_noise_t = (1.0 - alpha_t).sqrt()
        
        # 1. 反推 x0 (严格匹配 p_losses)
        if self.use_bbdm:
            pred_x0 = (x - coef_y_t * lr_upscaled - sigma_noise_t * noise_pred) / sqrt_alpha_t
        else:
            pred_x0 = (x - sigma_noise_t * noise_pred) / sqrt_alpha_t
            
        # 推理时稍微宽松一点截断，防止伪影
        pred_x0 = pred_x0.clamp(-1.5, 1.5)

        # 2. 计算 x_{t-1} (DDIM 更新步)
        # 这里使用 DDIM 的标准推导，加入 BBDM 的 y 偏移
        
        # 指向方向
        sigma_ddim = eta * ((1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev)).sqrt()
        
        # 确定性部分
        # 标准 DDIM: x_prev = sqrt(a_prev)*x0 + sqrt(1-a_prev-sigma^2)*eps + sigma*noise
        # BBDM 修正: 均值部分需要偏移
        
        dir_xt = (1.0 - alpha_prev - sigma_ddim**2).sqrt() * noise_pred
        
        if self.use_bbdm:
            # BBDM 重建公式: 混合 x0 和 y
            x_prev = sqrt_alpha_prev * pred_x0 + coef_y_prev * lr_upscaled + dir_xt
        else:
            x_prev = sqrt_alpha_prev * pred_x0 + dir_xt
            
        # 加上随机噪声
        if eta > 0:
            noise = torch.randn_like(x)
            x_prev = x_prev + sigma_ddim * noise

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
        """DDIM采样循环"""
        if eta is None: eta = self.eta
        b = shape[0]; device = self.device
        
        # === 关键修改开始 ===
        if getattr(self, 'use_bbdm', False) and start_image is not None:
            # 1. 先插值得到 y (Condition)
            y = F.interpolate(start_image.to(device), size=shape[2:], mode='bilinear', align_corners=False)
            
            # 2. 【核心修复】为初始状态注入噪声，使其匹配训练时的 q_sample(t=T)
            # 在 t=T 时，q_sample = (1-m_T)*y + noise_coef*noise
            # 对于 standard schedule, m_T ≈ 0, noise_coef ≈ 1
            # 所以初始状态应该是 y + noise
            noise = torch.randn_like(y)
            
            # 为了数学严谨性，我们计算一下 t=timesteps-1 时的系数 (虽然通常接近1)
            t_max = torch.full((b,), self.timesteps - 1, device=device, dtype=torch.long)
            noise_coef = self.extract(self.sqrt_one_minus_alphas_cumprod, t_max, shape)
            m_t = self.extract(self.sqrt_alphas_cumprod, t_max, shape)
            
            # 构造与训练一致的 x_T
            img = m_t * y + (1 - m_t) * y + noise_coef * noise
            # 简化后其实就是 y + noise (因为m_t很小)，但这样写最严谨
            
        else:
            img = torch.randn(shape, device=device)
        # === 关键修改结束 ===

        times = self.get_sampling_timesteps(num_steps, device)
        for i in tqdm(range(num_steps), desc='DDIM Sampling', disable=not verbose):
            # convert 0-dim tensors to Python ints for torch.full's fill_value
            t = int(times[i].item()); t_prev = int(times[i+1].item())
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
            # 这里的 upscale_factor 必须是 4
            nn.Conv2d(64, 64 * (upscale_factor ** 2), 3, 1, 1),
            nn.PixelShuffle(upscale_factor), 
            nn.Conv2d(64, 1, 3, 1, 1) 
        )

        # 2. 强制禁用 sr_head (输出层不进行放大，因为是 Diffusion)
        # 我们手动把类的属性设为 1，这样 _build_sr_head 就会返回 Identity
        self.upscale_factor = 1 
        print(f"[ConditionedUNet] LR编码器放大倍数: {upscale_factor}x (PixelShuffle), SR输出头放大倍数: 1x (Identity)")

        # 时间嵌入和投影部分保持不变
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