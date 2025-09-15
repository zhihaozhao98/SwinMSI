import torch
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights

# --- 添加MAE损失函数 ---
def mae_loss(pred, target):
    """
    计算平均绝对误差(MAE)损失
    
    Args:
        pred: 预测值张量
        target: 目标值张量
    
    Returns:
        MAE损失值
    """
    return torch.mean(torch.abs(pred - target))

# --- 改进边界感知损失函数 ---
def edge_aware_loss(pred, target, edge_weight=10.0):
    """
    边界感知损失函数，对图像边缘区域施加更高的权重
    """
    # 计算梯度图
    def _compute_gradient(img):
        # 使用Sobel算子计算x和y方向的梯度
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                             dtype=torch.float32, device=img.device).reshape(1, 1, 3, 3).repeat(1, 1, 1, 1)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                             dtype=torch.float32, device=img.device).reshape(1, 1, 3, 3).repeat(1, 1, 1, 1)
        
        grad_x = F.conv2d(img, sobel_x, padding=1)
        grad_y = F.conv2d(img, sobel_y, padding=1)
        
        return torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
    
    # 计算目标图像的梯度图
    target_grad = _compute_gradient(target)
    
    # 创建权重图，边缘部分权重更高
    weight_map = 1.0 + edge_weight * target_grad
    
    # 计算加权MSE损失
    pixel_loss = F.mse_loss(pred, target, reduction='none')
    weighted_loss = pixel_loss * weight_map
    
    return weighted_loss.mean()

# --- 频域一致性损失函数 ---
def frequency_loss(pred, target):
    """
    通过傅里叶变换计算频域上的一致性损失
    """
    # 将张量转换为复数格式
    pred_fft = torch.fft.rfft2(pred)
    target_fft = torch.fft.rfft2(target)
    
    # 计算频谱幅度
    pred_magnitude = torch.abs(pred_fft) + 1e-8
    target_magnitude = torch.abs(target_fft) + 1e-8
    
    # 计算相位
    pred_phase = torch.angle(pred_fft)
    target_phase = torch.angle(target_fft)
    
    # 频谱幅度损失
    magnitude_loss = F.mse_loss(torch.log(pred_magnitude), torch.log(target_magnitude))
    
    # 相位损失
    phase_loss = 1.0 - torch.cos(pred_phase - target_phase).mean()
    
    return magnitude_loss + 0.5 * phase_loss

def pytorch_ssim_loss(pred, target):
    """可微分的SSIM损失函数实现"""
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    # 使用高斯滤波代替平均池化可获得更准确的SSIM
    kernel_size = 11
    sigma = 1.5
    
    # 计算均值
    mu_x = F.avg_pool2d(pred, kernel_size=kernel_size, stride=1, padding=kernel_size//2)
    mu_y = F.avg_pool2d(target, kernel_size=kernel_size, stride=1, padding=kernel_size//2)
    
    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y
    
    # 计算方差和协方差
    sigma_x_sq = F.avg_pool2d(pred * pred, kernel_size=kernel_size, stride=1, padding=kernel_size//2) - mu_x_sq
    sigma_y_sq = F.avg_pool2d(target * target, kernel_size=kernel_size, stride=1, padding=kernel_size//2) - mu_y_sq
    sigma_xy = F.avg_pool2d(pred * target, kernel_size=kernel_size, stride=1, padding=kernel_size//2) - mu_xy
    
    # SSIM公式
    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))
    
    # 返回1-SSIM值作为损失（因为SSIM值越大越好）
    return 1 - ssim_map.mean()

def pytorch_psnr_loss(pred, target, epsilon=1e-8):
    """可微分的PSNR损失函数实现"""
    # 计算MSE (均方误差)
    mse = torch.mean((pred - target) ** 2, dim=[1, 2, 3])
    
    # 计算PSNR (峰值信噪比)
    # PSNR = 20 * log10(MAX_I) - 10 * log10(MSE)
    # 假设图像范围在[0,1]之间，所以MAX_I=1
    psnr = 20 * torch.log10(torch.tensor(1.0).to(pred.device)) - 10 * torch.log10(mse + epsilon)
    
    # 取平均值，转为负值（因为PSNR越大越好）
    return -torch.mean(psnr)

# 计算PSNR评估指标（非损失函数）
def calculate_psnr(pred, target, max_val=1.0):
    """
    计算峰值信噪比(PSNR)作为评估指标
    
    Args:
        pred: 预测图像张量
        target: 目标图像张量
        max_val: 图像可能的最大像素值(默认为1.0，假设图像已归一化)
        
    Returns:
        PSNR值，越高表示质量越好
    """
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')  # MSE为0表示完全相同
    psnr = 20 * torch.log10(torch.tensor(max_val)) - 10 * torch.log10(mse)
    return psnr.item()

# 计算SSIM评估指标（非损失函数）
def calculate_ssim(pred, target):
    """
    计算结构相似性指数(SSIM)作为评估指标
    
    Returns:
        SSIM值，范围[0,1]，越高表示质量越好
    """
    C1 = (0.01 * 1) ** 2
    C2 = (0.03 * 1) ** 2
    
    mu_x = F.avg_pool2d(pred, kernel_size=11, stride=1, padding=5)
    mu_y = F.avg_pool2d(target, kernel_size=11, stride=1, padding=5)
    
    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y
    
    sigma_x_sq = F.avg_pool2d(pred * pred, kernel_size=11, stride=1, padding=5) - mu_x_sq
    sigma_y_sq = F.avg_pool2d(target * target, kernel_size=11, stride=1, padding=5) - mu_y_sq
    sigma_xy = F.avg_pool2d(pred * target, kernel_size=11, stride=1, padding=5) - mu_xy
    
    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))
    return ssim_map.mean().item()

# --- 添加基于掩码的损失函数 ---
def masked_loss(pred, target, loss_type='mse', threshold=0.01):
    """
    只对有信号(大于阈值)的区域计算损失
    
    Args:
        pred: 预测值张量
        target: 目标值张量
        loss_type: 损失类型 ('mse', 'mae', 等)
        threshold: 判定为有信号的阈值
        
    Returns:
        仅在有信号区域计算的损失值
    """
    # 创建掩码，标记有信号的区域（目标值大于阈值）
    mask = (target > threshold).float()
    
    # 如果掩码中没有有效像素，返回零损失
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device)
    
    # 根据损失类型选择不同的计算方式
    if loss_type == 'mse':
        # 逐元素MSE损失
        pixel_loss = F.mse_loss(pred, target, reduction='none')
        # 应用掩码并求平均
        return (pixel_loss * mask).sum() / (mask.sum() + 1e-8)
        
    elif loss_type == 'mae':
        # 逐元素MAE损失
        pixel_loss = torch.abs(pred - target)
        # 应用掩码并求平均
        return (pixel_loss * mask).sum() / (mask.sum() + 1e-8)
    
    elif loss_type == 'ssim':
        return pytorch_ssim_loss(pred * mask, target * mask)
    
    else:
        # 默认为MSE
        pixel_loss = F.mse_loss(pred, target, reduction='none')
        return (pixel_loss * mask).sum() / (mask.sum() + 1e-8)

def perceptual_loss(pred, target, light_mode=False):
    """
    计算感知损失（基于VGG19特征），支持单通道输入
    
    Args:
        pred: 预测值张量
        target: 目标值张量
        light_mode: 是否使用轻量版感知损失(仅使用前几层)
    """
    # 复制单通道到3通道，适配VGG19
    if pred.size(1) == 1:
        pred = pred.repeat(1, 3, 1, 1)
        target = target.repeat(1, 3, 1, 1)
    
    # 使用内存缓存避免每次重新加载VGG
    if not hasattr(perceptual_loss, 'vgg_cache'):
        # 使用新的 weights 参数初始化VGG19
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        # 如果使用轻量版本，只保留前9层
        if light_mode:
            vgg = vgg[:10]  # 只保留到第9层(索引为3和8的关键层保留)
        perceptual_loss.vgg_cache = vgg.eval().to(pred.device)
    
    vgg = perceptual_loss.vgg_cache
    
    # 轻量模式和完整模式使用不同的层
    layers = {'3': 0.3, '8': 0.7} if not light_mode else {'3': 1.0}
    
    loss = 0.0
    x_pred = pred
    x_target = target
    
    for name, module in vgg.named_children():
        x_pred = module(x_pred)
        x_target = module(x_target)
        if name in layers:
            loss += layers[name] * F.mse_loss(x_pred, x_target)
            # 如果轻量模式且已经处理完第3层，可以提前结束
            if light_mode and name == '3':
                break
                
    return loss

def total_variation_loss(img):
    """TV loss 鼓励锐利边缘"""
    h_tv = torch.mean(torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]))
    w_tv = torch.mean(torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]))
    return h_tv + w_tv

def histogram_loss(pred, target, bins=256):
    """直方图损失，确保强度分布匹配"""
    pred_hist = torch.histc(pred, bins=bins, min=0, max=target.max())
    target_hist = torch.histc(target, bins=bins, min=0, max=target.max())
    pred_hist = pred_hist / (pred_hist.sum() + 1e-8)
    target_hist = target_hist / (target_hist.sum() + 1e-8)
    return F.mse_loss(pred_hist, target_hist)

def total_variation_loss(img, weight=1.0):
    """Computes the Total Variation Loss."""
    tv_h = torch.pow(img[:, :, 1:, :] - img[:, :, :-1, :], 2).sum()
    tv_w = torch.pow(img[:, :, :, 1:] - img[:, :, :, :-1], 2).sum()
    return weight * (tv_h + tv_w)

def compute_loss(pred, target, loss_type='mse', use_mask=False, mask_threshold=0.01, no_perceptual=False, light_perceptual=False):
    """
    综合损失函数，支持仅对有信号区域计算损失
    
    Args:
        pred: 预测值张量
        target: 目标值张量
        loss_type: 损失类型
        use_mask: 是否使用掩码仅计算有信号区域
        mask_threshold: 掩码阈值
        no_perceptual: 是否禁用感知损失
        light_perceptual: 是否使用轻量版感知损失
    """
    # 如果启用掩码，使用masked_loss函数
    if use_mask:
        return masked_loss(pred, target, loss_type, mask_threshold)
    
    # 否则使用现有逻辑
    if loss_type == 'mse':
        return F.mse_loss(pred, target)
        
    elif loss_type == 'mae':
        return mae_loss(pred, target)
    
    elif loss_type == 'ssim':
        return pytorch_ssim_loss(pred, target)
    
    elif loss_type == 'edge':
        return edge_aware_loss(pred, target)
    
    elif loss_type == 'frequency':
        return frequency_loss(pred, target)
    
    # 添加更轻量级的综合损失
    elif loss_type == 'light_comprehensive':
        
        mae = mae_loss(pred, target)
        mse_loss = F.mse_loss(pred, target)
        ssim_loss = pytorch_ssim_loss(pred, target)
        edge_loss = edge_aware_loss(pred, target, edge_weight=5.0)
        freq_loss = frequency_loss(pred, target)
        tv_loss = total_variation_loss(pred)
        
        # 组合损失
        loss = 0.4 * mae + 0.2 * mse_loss + 0.3 * ssim_loss + 0.05 * edge_loss + 0.05 * freq_loss + 1e-5 * tv_loss
        
        return loss
        
    elif loss_type == 'comprehensive':
        # 添加数值稳定性处理
        pred_safe = torch.clamp(pred, min=0.0, max=1e6)
        target_safe = torch.clamp(target, min=0.0, max=1e6)
        
        # 计算各损失组件
        mae = mae_loss(pred_safe, target_safe)
        mse_loss = F.mse_loss(pred_safe, target_safe)
        ssim_loss = pytorch_ssim_loss(pred_safe, target_safe)
        edge_loss = edge_aware_loss(pred_safe, target_safe, edge_weight=5.0)
        freq_loss = frequency_loss(pred_safe, target_safe)
        
        epsilon = 1e-8
        log_mae = torch.mean(torch.abs(
            torch.log1p(pred_safe + epsilon) - torch.log1p(target_safe + epsilon)
        ))
        
        # 配置损失权重
        perceptual_weight = 0.1
        
        # 基础损失组合
        loss = 0.3 * mae + 0.2 * mse_loss + 0.35 * ssim_loss + 0.03 * edge_loss + 0.02 * freq_loss + 0.05 * log_mae
        
        # 按需添加感知损失
        if not no_perceptual:
            loss += perceptual_weight * perceptual_loss(pred_safe, target_safe, light_mode=light_perceptual)
        
        # 添加损失值检查
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"检测到NaN/Inf - mae:{mae.item():.4f}, mse:{mse_loss.item():.4f}, "
                  f"ssim:{ssim_loss.item():.4f}, edge:{edge_loss.item():.4f}, "
                  f"freq:{freq_loss.item():.4f}, log_mae:{log_mae.item():.4f}")
            # 回退到安全损失
            loss = mae_loss(pred_safe, target_safe)
        
        return loss

    else:
        # 默认为MSE
        return F.mse_loss(pred, target)