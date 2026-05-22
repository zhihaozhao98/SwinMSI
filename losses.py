import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import math

# ==============================================================================
# 1. VGG Perceptual Loss
# ==============================================================================
class VGGPerceptualLoss(nn.Module):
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
        # ----------------------------------------------------------------------
        # 2026-04-18 修订 (方案 C): 将 VGG 训练空间与 LPIPS 评估空间 (MOSR) 完全对齐
        # ----------------------------------------------------------------------
        # 原逻辑问题:
        #   训练空间 = log1p(x)/15,  评估空间 (evaluate_model.py L611-623) = clip(x/p99*255, 0, 255)/255
        #   两个空间不一致 → VGG 损失下降但 LPIPS 不同步改善 (E114 实测: VGG-11% 但 Top50 LPIPS 反升)
        # 修正思路:
        #   与 MOSR 协议逐样本独立, 使用 target 的 99% 分位点归一化到 [0, 1],
        #   完全复现 LPIPS 所见的输入分布, 让 VGG 特征监督直接作用在评估空间。
        # ----------------------------------------------------------------------

        # 1. 扩展单通道到三通道
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
            y = y.repeat(1, 3, 1, 1)

        # 2. 安全清洗 (强度非负)
        x = x.clamp(min=0.0)
        y = y.clamp(min=0.0)

        # 3. MOSR 协议: 逐样本用 target 的 p99 归一化到 [0, 1]
        #    与 evaluate_model.py L611-623 的 `img_orig_255 = clip(original / p_high * 255, 0, 255)` 对齐
        B = y.shape[0]
        y_flat = y.reshape(B, -1)
        # torch.quantile 对极大张量可能 OOM / 精度不足, 使用 float 计算
        p_high = torch.quantile(y_flat.float(), 0.99, dim=1, keepdim=True)  # [B, 1]
        p_high = p_high.view(B, 1, 1, 1).clamp(min=1e-12).to(y.dtype)

        # 4. 归一化到 [0, 1] (对应 MOSR 的 img_255 / 255)
        x_norm = (x / p_high).clamp(0.0, 1.0)
        y_norm = (y / p_high).clamp(0.0, 1.0)

        # 5. VGG 标准化 (ImageNet mean/std)
        x_vgg = (x_norm - self.mean) / self.std
        y_vgg = (y_norm - self.mean) / self.std

        # 6. 特征差异
        loss = F.mse_loss(self.blocks(x_vgg), self.blocks(y_vgg))
        return loss

# ==============================================================================
# 2. TV Loss (保留，但权重必须大幅降低 — 否则会加重模糊)
# ==============================================================================
class TVLoss(nn.Module):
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

# ==============================================================================
# 3. FFT Loss (频域一致性)
# ==============================================================================
def fft_loss(pred, target):
    pred = pred.float()
    target = target.float()
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
        target = target.unsqueeze(1)
    return F.l1_loss(
        torch.abs(torch.fft.rfft2(pred, norm='ortho')),
        torch.abs(torch.fft.rfft2(target, norm='ortho'))
    )

# ==============================================================================
# 4. SSIM Loss (单尺度，11×11 高斯窗) —— 直接优化 SSIM 指标
# ==============================================================================
def _gaussian_window(window_size: int, sigma: float, device, dtype):
    coords = torch.arange(window_size, dtype=dtype, device=device) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g.unsqueeze(1) @ g.unsqueeze(0)  # [W, W]
    return window_2d.unsqueeze(0).unsqueeze(0)   # [1, 1, W, W]

_ssim_window_cache = {}

def ssim_map(pred, target, window_size=11, sigma=1.5, data_range=1.0):
    """
    返回 SSIM map（形状 [B,1,H,W]），值域 [-1, 1]，典型 [0, 1]。
    两张输入应在类似量纲下（例如都已归一化到 [0,1]）。
    """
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
    """
    1 - SSIM。SSIM 在近似 [0,1] 量纲下计算。对 MSI 强度先做 log1p+normalize。
    """
    # log1p 域稳定 SSIM（MSI 强度动态范围过大会让 SSIM 被峰值主导）
    p = torch.log1p(pred.clamp(min=0.0)) / 15.0
    t = torch.log1p(target.clamp(min=0.0)) / 15.0
    sm = ssim_map(p, t, window_size=window_size, sigma=sigma, data_range=1.0)
    if mask is not None:
        sm = sm * mask
        out = 1.0 - sm.sum() / (mask.sum() + 1e-8)
    else:
        out = 1.0 - sm.mean()
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

# ==============================================================================
# 5. Gradient Loss (Sobel) —— 抗模糊核心武器
# ==============================================================================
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
    """返回 (gx, gy)，与 x 同形状。"""
    kx, ky = _sobel_kernels(x.device, x.dtype)
    C = x.shape[1]
    if C > 1:
        kx = kx.repeat(C, 1, 1, 1)
        ky = ky.repeat(C, 1, 1, 1)
    gx = F.conv2d(x, kx, padding=1, groups=C)
    gy = F.conv2d(x, ky, padding=1, groups=C)
    return gx, gy

def gradient_loss(pred, target, mask=None):
    """
    Sobel 梯度 L1 差异。直接惩罚"模糊的预测"（模糊图梯度小，差异就大）。
    """
    # log1p 域计算，防止被 MSI 极端峰值主导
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

# ==============================================================================
# 6a. Charbonnier Loss —— SR 领域 L1 的标配升级
# ------------------------------------------------------------------------------
# Charbonnier(x) = sqrt(x² + ε²)
#   - 值域行为类似 L1(不平滑异常值) + L2(小误差处可导)
#   - MSI 这种稀疏高动态数据上，PSNR 通常比纯 L1 高 0.2-0.5 dB
#   - EDSR/LapSRN/Real-ESRGAN 均用它
# ==============================================================================
def charbonnier_loss(pred, target, mask=None, eps=1e-3):
    diff = pred - target
    loss = torch.sqrt(diff * diff + eps * eps)
    if mask is not None:
        return (loss * mask).sum() / (mask.sum() + 1e-8)
    return loss.mean()

# ==============================================================================
# 6b. Laplacian Pyramid Loss —— 多尺度抗模糊(LapSRN 2017)
# ------------------------------------------------------------------------------
# 在 4 个尺度(原图 + 3 级下采)上分别计算 L1 差异
# 思想：模糊图在低尺度 L1 可以很低，但高尺度 L1 必定失真(因为高频丢了)
# 强制所有尺度都对齐 → 模型必须学出高频
# ==============================================================================
def _gaussian_blur_3x3(x):
    """简单 3x3 高斯平滑(下采样前抗混叠)"""
    C = x.shape[1]
    k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]], device=x.device, dtype=x.dtype) / 16.0
    k = k.view(1, 1, 3, 3).repeat(C, 1, 1, 1)
    return F.conv2d(x, k, padding=1, groups=C)

def laplacian_pyramid_loss(pred, target, mask=None, num_levels=4):
    """
    返回四个尺度 L1 加权和(尺度越高权重越大，强制学高频)
    """
    p = torch.log1p(pred.clamp(min=0.0))
    t = torch.log1p(target.clamp(min=0.0))
    m = mask

    losses = []
    # 权重：原图最大(高频最重要) → 低频逐级减小
    weights = [1.0, 0.5, 0.25, 0.125][:num_levels]
    for i, w in enumerate(weights):
        diff = torch.abs(p - t)
        if m is not None:
            losses.append(w * ((diff * m).sum() / (m.sum() + 1e-8)))
        else:
            losses.append(w * diff.mean())

        if i < num_levels - 1:
            # 下采前抗混叠 + stride-2 下采
            p = _gaussian_blur_3x3(p)
            t = _gaussian_blur_3x3(t)
            p = F.avg_pool2d(p, kernel_size=2, stride=2)
            t = F.avg_pool2d(t, kernel_size=2, stride=2)
            if m is not None:
                m = F.avg_pool2d(m, kernel_size=2, stride=2)
                m = (m > 0.5).float()

    total = torch.stack(losses).sum() / sum(weights)
    return total

# ==============================================================================
# 6c. FFT 频域 L1 Loss —— 频谱直接监督(抗模糊硬武器)
# ------------------------------------------------------------------------------
# 模糊图 = 低通滤波 = 高频功率丢失 → FFT 振幅差直接放大暴露模糊问题
# 在幅度谱上算 L1,不关心相位(因为相位 L1 没物理意义)
# ==============================================================================
def fft_amp_loss(pred, target, mask=None):
    p = torch.log1p(pred.clamp(min=0.0))
    t = torch.log1p(target.clamp(min=0.0))
    if mask is not None:
        p = p * mask
        t = t * mask
    P = torch.abs(torch.fft.rfft2(p, norm='ortho'))
    T = torch.abs(torch.fft.rfft2(t, norm='ortho'))
    return F.l1_loss(P, T)

# ==============================================================================
# 6d. MOSR-aligned Losses (2026-04-24) —— 训练/评估空间对齐
# ------------------------------------------------------------------------------
# 诊断结论 (SwinIR_Classical x4 PSF E1-E63):
#   - 之前所有 loss 在 log1p-masked-patch 空间算
#   - 评估在 p99-255 full-image 空间算 (MOSR 协议, evaluate_model.py L198-245)
#   - 两个空间指标完全不同步: Char ↓ 9% 但 Top-50 PSNR 还输 bilinear
#
# MOSR-aligned 配方:
#   1. 按 target 的 p99 归一化到 [0, 1] (与 VGGPerceptualLoss L47-56 逻辑一致)
#   2. 在该空间里算 Charbonnier / SSIM / Grad → 直接优化评估指标
# ==============================================================================
def _mosr_normalize(pred, target, p=0.99, eps=1e-12):
    """
    与 evaluate_model.py::calculate_metrics (mosr 分支) 的归一化完全对齐。
    返回 (pred_01, target_01) 均 ∈ [0, 1]，每 sample 独立用 target 的 p 分位点作为 ref。
    """
    B = target.shape[0]
    t_flat = target.reshape(B, -1).float()
    # 安全 clamp：所有强度非负
    t_flat = t_flat.clamp(min=0.0)
    p_high = torch.quantile(t_flat, p, dim=1, keepdim=True)  # [B, 1]
    # 防止全零 patch 除零
    p_high = p_high.view(B, *([1] * (target.dim() - 1))).clamp(min=eps).to(target.dtype)
    pred_01 = (pred.clamp(min=0.0) / p_high).clamp(0.0, 1.0)
    target_01 = (target.clamp(min=0.0) / p_high).clamp(0.0, 1.0)
    return pred_01, target_01

def charbonnier_loss_mosr(pred, target, mask=None, eps=1e-3):
    """MOSR-space Charbonnier。直接对应评估侧 MAE/MSE/PSNR 口径。"""
    p01, t01 = _mosr_normalize(pred, target)
    diff = p01 - t01
    loss = torch.sqrt(diff * diff + eps * eps)
    if mask is not None:
        return (loss * mask).sum() / (mask.sum() + 1e-8)
    return loss.mean()

def ssim_loss_mosr(pred, target, mask=None, window_size=11, sigma=1.5):
    """MOSR-space SSIM loss。与评估侧 [0,1] 空间 11×11 高斯 SSIM 一致。"""
    p01, t01 = _mosr_normalize(pred, target)
    sm = ssim_map(p01, t01, window_size=window_size, sigma=sigma, data_range=1.0)
    if mask is not None:
        sm = sm * mask
        out = 1.0 - sm.sum() / (mask.sum() + 1e-8)
    else:
        out = 1.0 - sm.mean()
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

def gradient_loss_mosr(pred, target, mask=None):
    """MOSR-space Sobel 梯度 L1。[0,1] 空间里直接对齐高频边缘。"""
    p01, t01 = _mosr_normalize(pred, target)
    gx_p, gy_p = sobel_gradient(p01)
    gx_t, gy_t = sobel_gradient(t01)
    diff = torch.abs(gx_p - gx_t) + torch.abs(gy_p - gy_t)
    if mask is not None:
        out = (diff * mask).sum() / (mask.sum() + 1e-8)
    else:
        out = diff.mean()
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

# ==============================================================================
# 7. 全局单例变量（延迟加载）
# ==============================================================================
_vgg_instance = None
_tv_instance = None

# ==============================================================================
# 8. 核心计算函数 —— 回归 UNet 抗模糊配方 v3 (2026-04-17)
# ------------------------------------------------------------------------------
# v2 失败诊断（E7 Grad=0.3445,几乎不动）：
#   - L1(MAE) 权重 1.0 主导优化方向,"预测平滑"是最容易降 L1 的路径
#   - Grad 权重 0.6 贡献虽然绝对值大,但反向梯度被 L1 的平滑偏好抵消
#   - UNet 残差基线(base=bilinear)本身就模糊,PixelShuffle 被"锁死"在 NN 附近
#
# v3 对策（四管齐下）：
#   1. L1 → Charbonnier(SR 领域标配,PSNR +0.2~0.5 dB)
#   2. 引入 Laplacian Pyramid(4 尺度 L1,低尺度权重小,高尺度权重大)
#   3. 引入 FFT 幅度 L1(频域直接监督,暴露模糊)
#   4. Grad 权重 0.6→0.8,Char 权重 1.0→0.5(让锐利方向拿到 ≥50% 总梯度)
#
# 预期 E5 时:
#   - Grad loss < 0.30(v2 同期 0.345)
#   - SSIM_loss < 0.040
#   - PSNR 在 E30 左右能到 23+(v2 只到 21.8)
# ==============================================================================
def compute_loss(pred, target, mask=None, loss_type='comprehensive', **kwargs):
    global _vgg_instance, _tv_instance

    no_perceptual = bool(kwargs.get('no_perceptual', False))
    # ----------------------------------------------------------------------
    # 路线 D fast path (2026-04-26): 仅当走路线 D 配方 (Char+SSIM+Grad+DownCons),
    # VGG/Lap/FFT/MaxErr/MOSR 计算开销巨大却权重=0, 全跳过节省 ~60% 训练时间。
    # 默认 True; 需要 MOSR 监控时设为 False。
    # ----------------------------------------------------------------------
    fast_path = bool(kwargs.get('fast_path', True))
    device = pred.device

    pred = torch.nan_to_num(pred, nan=0.0, posinf=1e4, neginf=-1e4)
    target = torch.nan_to_num(target, nan=0.0, posinf=1e4, neginf=-1e4)

    # VGG 仅在非 fast_path 且非 no_perceptual 时才需要
    need_vgg = (not fast_path) and (not no_perceptual)
    if need_vgg:
        if _vgg_instance is None:
            _vgg_instance = VGGPerceptualLoss().to(device).eval()
        elif next(_vgg_instance.parameters()).device != device:
            _vgg_instance = _vgg_instance.to(device)

    if _tv_instance is None:
        _tv_instance = TVLoss().to(device)

    # === Mask ===
    if mask is None:
        if target.dim() == 4 and target.size(1) > 1:
            mask = (torch.mean(target, dim=1, keepdim=True) > -0.9).float()
        else:
            mask = (target > -0.9).float()

    loss_dict = {}
    valid_pixels = mask.sum()
    pred_masked = pred * mask
    target_masked = target * mask

    # 1. Charbonnier (替代 L1): PSNR 基础保真 + 异常值鲁棒
    char_l = charbonnier_loss(pred, target, mask=mask)
    loss_dict['Char'] = char_l.item()
    # 兼容字段: 仍然保留 MAE 键以免下游 early-stopping 逻辑 KeyError
    # 现在 MAE 实际记录的是 Charbonnier 值(数量级相同,可直接比较收敛)
    loss_dict['MAE'] = char_l.item()

    # 2. SSIM Loss: 直接优化 SSIM 指标
    ssim_l = ssim_loss(pred_masked, target_masked, mask=mask)
    loss_dict['SSIM'] = ssim_l.item()

    # 3. Gradient Loss: Sobel 梯度对齐(抗模糊核心之一)
    grad_l = gradient_loss(pred_masked, target_masked, mask=mask)
    loss_dict['Grad'] = grad_l.item()

    # ===== 重型损失: 在 fast_path 下全部跳过 (路线 D 这些权重都=0) =====
    if fast_path:
        # 路线 D 不需要这些, 避免每 batch 浪费 ~150ms (VGG 占大头)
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
        # 完整模式: 全部计算 (用于路线 C / GAN warm-up / 调试监控)
        # 4. Laplacian Pyramid Loss
        lap_l = laplacian_pyramid_loss(pred_masked, target_masked, mask=mask, num_levels=4)
        loss_dict['LapLoss'] = lap_l.item()

        # 5. FFT 幅度损失
        fft_l = fft_amp_loss(pred_masked, target_masked, mask=mask)
        loss_dict['FFT'] = fft_l.item()

        # 6. VGG Perceptual
        if no_perceptual:
            vgg_l = torch.zeros((), device=device, dtype=pred.dtype)
        else:
            vgg_l = _vgg_instance(pred_masked, target_masked)
        loss_dict['Per'] = vgg_l.item()

        # 7. MaxErr
        if pred.numel() > 0:
            pred_max = pred_masked.amax(dim=(2, 3))
            target_max = target_masked.amax(dim=(2, 3))
            max_loss = F.l1_loss(pred_max, target_max)
        else:
            max_loss = torch.tensor(0.0, device=pred.device)
        loss_dict['MaxErr'] = max_loss.item()

    # 8. DownCons: 物理降采样一致性
    pred_down = F.avg_pool2d(pred_masked, kernel_size=4, stride=4)
    target_down = F.avg_pool2d(target_masked, kernel_size=4, stride=4)
    down_loss = F.l1_loss(pred_down, target_down)
    loss_dict['DownCons'] = down_loss.item()

    # TV 已弃用但保留字段防下游 KeyError
    loss_dict['TV'] = 0.0
    loss_dict['CELoss'] = 0.0

    # ========================================================================
    # === 路线 C: MOSR-aligned (2026-04-24) - 训练/评估同空间 ===
    # ------------------------------------------------------------------------
    # 诊断依据 (SwinIR_Classical x4 PSF E1-E63 实测):
    #   - 路线 B (Char=1.0 + SSIM=0.3, log1p-masked 空间): Top-50 PSNR 22.21 dB,
    #     SSIM 0.6816, 还输 bilinear/bicubic。根因: 训练 loss 在 log1p-patch 空间,
    #     评估在 p99-[0,1]-fullimage 空间, 两空间梯度方向不一致。
    #   - 评估 mosr 协议: 每通道 p99 归一到 [0,1] 算 PSNR/SSIM/LPIPS。
    #     (见 evaluate_model.py L198-245, apply_superres_unet.py 同款)
    #
    # 路线 C 对策:
    #   所有保真/结构/高频项都在 MOSR-归一后的 [0, 1] 空间里算, 让训练梯度
    #   直接指向评估指标所关心的方向。附带保留一个小权重的 raw-space Char
    #   做兜底, 防止偶尔 p99≈0 的全黑 patch 失去监督。
    #
    # 配方 (总计 6 项, 权重约束 sum ≈ 1.5):
    #   1.00 * char_mosr  : 主保真, 直接优化 PSNR (MOSR-[0,1])
    #   0.30 * ssim_mosr  : 结构对齐, 直接优化 SSIM (MOSR-[0,1])
    #   0.10 * grad_mosr  : 边缘锐度, 抗回归均值模糊 (MOSR-[0,1])
    #   0.05 * down_cons  : 物理一致性 SR↓≈LR (raw-space)
    #   0.05 * char_raw   : raw-space 兜底, 防 p99=0 的极端 patch
    #   0.00 * 其它       : VGG/Lap/FFT/MaxErr 全关 (避免多目标打架)
    #
    # 预期 (从头 40 epoch 或用 E62 warm-start 继续 30 epoch):
    #   - Top-50 PSNR: 22.21 → 25.5+ (超过 bilinear/bicubic)
    #   - Top-50 SSIM: 0.68  → 0.73+
    #   - 视觉: 梯度项会把回归均值模糊推开, 细节锐度明显改善
    # ========================================================================
    # ========================================================================
    # 路线 D (2026-04-25): 回归 E62 基础 + 温和高频加成
    # ------------------------------------------------------------------------
    # 路线 C-rev (E1-E51) 失败实测:
    #   Top-50 PSNR 22.66 (≈), SSIM 0.4755 (-30%), LPIPS 0.3677 (反升 0.09)
    #   视觉: 噪点更多, 仍无高频细节
    #
    # 三个根因 (按贡献从大到小):
    #   1) per-patch p99 在 64x64 patch 上方差极大, 训练分布与"逐整图 p99"
    #      评估分布严重错位 → SSIM 暴跌
    #   2) raw-space char_l 权重 1.0 → 0.03, 绝对像素监督几乎丢失
    #      → 模型只学相对形状, 反归一化后绝对尺度漂移
    #   3) VGG (ImageNet 自然图像先验) 在 MSI 上推出"伪自然纹理噪点",
    #      LPIPS 自身基于 VGG → 噪点反过来推高 LPIPS
    #
    # 路线 D 对策 (回到 E62 已验证可行的 raw-space 配方, 加最小高频):
    #   1.00 * Char (raw)          : 保 PSNR (E62 主力, 已验证)
    #   0.30 * SSIM (log1p)        : 保 SSIM (E62 主力, 已验证)
    #   0.10 * Grad (raw)          : 抗回归均值模糊 (温和锐化, 新增)
    #   0.05 * DownCons (raw)      : 物理一致性 SR↓≈LR
    #   0.00 * 其它                : VGG / Lap / FFT / MaxErr / *MOSR 全关
    #                                (VGG/MOSR 系列仍计算, 仅监控用)
    #
    # 预期 (E62 warm-start, 续训 30~40 epoch):
    #   - PSNR/SSIM ≥ E62 (22.21 / 0.68), 不退步
    #   - 视觉比 E62 略锐 (Grad 项贡献), LPIPS 维持 0.28 量级
    #   - 要进一步追 MOSR 的 LPIPS=0.23, 必须改用 GAN 模式 (compute_generator_loss)
    # ========================================================================
    # 监控用 (不进 total): 路线 C 的 MOSR-aligned 损失。
    # 注: MOSR 用 torch.quantile, 每 batch 开销 ~10-30ms。fast_path 下跳过。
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

    # total = (1.00 * char_l +       # raw-space 主保真 (E62 已验证)
    #          0.30 * ssim_l +       # log1p-space 结构 (E62 已验证)
    #          0.10 * grad_l +       # raw-space 边缘锐度 (温和高频加成)
    #          0.05 * down_loss)     # 物理降采样一致性

    total = (1.00 * char_l)

    total = torch.nan_to_num(total, nan=0.0, posinf=1e4, neginf=-1e4)

    return total, loss_dict


# ==============================================================================
# 9. GAN Loss (Hinge / LSGAN / Vanilla) —— 2026-04-17 新增, 用于 --gan 训练模式
# ------------------------------------------------------------------------------
# 设计动机:
#   - 用户核心诉求: 在 Top50 协议下 PSNR ≥ bicubic(25.49) 且恢复高频纹理。
#   - 纯回归损失 (v4 L1+SSIM+VGG+DS) 由于回归到均值陷阱,天然产生模糊预测;
#     在 Blau-Michaeli perception-distortion tradeoff 下, PSNR 高 必然模糊。
#   - GAN 判别器把"锐利 HR 应有的 patch 分布"的先验注入损失, 破掉回归均值
#     陷阱, 让模型敢于预测高对比度纹理。
#   - 但对抗项权重必须保守 (0.05~0.1), 否则 PSNR 会崩(ESRGAN 在自然图像上
#     约掉 1-2 dB, 在稀疏 MSI 上可能更狠)。
#
# Hinge 损失 (Miyato SN-GAN 2018) 是 2023+ 最常用选择:
#   D 最大化:  E[min(0, -1 + D(real))] + E[min(0, -1 - D(fake))]
#   G 最小化:  -E[D(fake)]
# 比 Vanilla BCE 更稳定, 梯度不易饱和, 配合 Spectral Norm 判别器几乎不崩。
# ==============================================================================
class GANLoss(nn.Module):
    """
    生成器/判别器对抗损失容器。支持 hinge / lsgan / vanilla 三种 GAN 风格。

    Args:
        gan_mode: 'hinge' | 'lsgan' | 'vanilla'
    """

    def __init__(self, gan_mode: str = 'hinge'):
        super().__init__()
        self.gan_mode = gan_mode.lower()
        if self.gan_mode not in ('hinge', 'lsgan', 'vanilla'):
            raise ValueError(f"未知 gan_mode: {gan_mode}")
        # vanilla 使用 BCEWithLogits (内部做 sigmoid, 数值稳定)
        if self.gan_mode == 'vanilla':
            self.bce = nn.BCEWithLogitsLoss()

    def d_loss(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        """
        判别器损失: 让 D(real) 高, D(fake) 低。
        fake_logits 应来自 generator.detach() 的输出,不回传 G。
        """
        if self.gan_mode == 'hinge':
            # E[ReLU(1 - D(real))] + E[ReLU(1 + D(fake))]
            loss_real = F.relu(1.0 - real_logits).mean()
            loss_fake = F.relu(1.0 + fake_logits).mean()
            return 0.5 * (loss_real + loss_fake)

        elif self.gan_mode == 'lsgan':
            # (D(real) - 1)^2 + (D(fake) - 0)^2, LSGAN (Mao 2017)
            loss_real = F.mse_loss(real_logits, torch.ones_like(real_logits))
            loss_fake = F.mse_loss(fake_logits, torch.zeros_like(fake_logits))
            return 0.5 * (loss_real + loss_fake)

        else:  # vanilla
            loss_real = self.bce(real_logits, torch.ones_like(real_logits))
            loss_fake = self.bce(fake_logits, torch.zeros_like(fake_logits))
            return 0.5 * (loss_real + loss_fake)

    def g_loss(self, fake_logits: torch.Tensor) -> torch.Tensor:
        """
        生成器对抗损失: 让 D(fake) 高 (想欺骗 D)。
        fake_logits 来自 generator 输出(不 detach),梯度回传 G。
        """
        if self.gan_mode == 'hinge':
            # -E[D(fake)] (Miyato SN-GAN hinge 变体)
            return -fake_logits.mean()

        elif self.gan_mode == 'lsgan':
            # (D(fake) - 1)^2
            return F.mse_loss(fake_logits, torch.ones_like(fake_logits))

        else:  # vanilla
            return self.bce(fake_logits, torch.ones_like(fake_logits))


# ==============================================================================
# 10. compute_generator_loss —— GAN 模式下的 G 侧综合损失
# ------------------------------------------------------------------------------
# 组合: lambda_l1·L1 + lambda_vgg·VGG + lambda_adv·L_adv (hinge)
#
# 保守权重(2026-04-17):
#   lambda_l1  = 3.0   — 保 PSNR 的主力(3x 于常见 ESRGAN 1.0,因为 MSI 需要 PSNR)
#   lambda_vgg = 1.0   — 感知引导(与 ESRGAN 一致)
#   lambda_adv = 0.05  — 纹理先验(比 ESRGAN 0.1 更保守,避免 PSNR 崩盘)
#
# 附加: 轻量 SSIM (0.1) + DownCons (0.1),同 v4 简化配方,防止失真过大。
# ==============================================================================
def compute_generator_loss(pred, target, fake_logits, mask=None,
                           lambda_l1: float = 3.0,
                           lambda_vgg: float = 1.0,
                           lambda_adv: float = 0.05,
                           lambda_ssim: float = 0.1,
                           lambda_ds: float = 0.1,
                           no_perceptual: bool = False,
                           gan_loss_fn: 'GANLoss | None' = None):
    """
    GAN 模式生成器总损失 = L1 + VGG + adv + SSIM + DownCons。

    Args:
        pred:         生成器输出 SR [B, C, H, W]
        target:       HR ground truth [B, C, H, W]
        fake_logits:  D(pred) 的 per-pixel logits [B, 1, H, W]
        mask:         前景 mask,None 则自动从 target 生成
        lambda_*:     各项权重
        no_perceptual: 是否禁用 VGG (debug 用)
        gan_loss_fn:  GANLoss 实例(hinge 模式)。None 时就地创建 hinge。

    Returns:
        total:     标量 FP32 tensor,用于 .backward()
        loss_dict: 分项字典(float),用于日志
    """
    global _vgg_instance
    device = pred.device

    pred = torch.nan_to_num(pred, nan=0.0, posinf=1e4, neginf=-1e4)
    target = torch.nan_to_num(target, nan=0.0, posinf=1e4, neginf=-1e4)

    # Mask
    if mask is None:
        if target.dim() == 4 and target.size(1) > 1:
            mask = (torch.mean(target, dim=1, keepdim=True) > -0.9).float()
        else:
            mask = (target > -0.9).float()

    pred_masked = pred * mask
    target_masked = target * mask

    loss_dict = {}

    # 1. L1 (Charbonnier) —— PSNR 主力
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

    # 3. Adversarial (hinge g_loss)
    if gan_loss_fn is None:
        gan_loss_fn = GANLoss(gan_mode='hinge')
    adv_l = gan_loss_fn.g_loss(fake_logits)
    loss_dict['Adv_G'] = adv_l.item()

    # 4. SSIM 轻量锚定
    ssim_l = ssim_loss(pred_masked, target_masked, mask=mask)
    loss_dict['SSIM'] = ssim_l.item()

    # 5. DownCons 物理一致性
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

    # 兼容旧字段
    loss_dict['Char'] = loss_dict['L1']
    loss_dict['MAE'] = loss_dict['L1']
    loss_dict['Per'] = loss_dict['VGG']
    loss_dict['TV'] = 0.0
    loss_dict['CELoss'] = 0.0

    return total, loss_dict
