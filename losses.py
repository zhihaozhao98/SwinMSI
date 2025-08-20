import torch
import torch.nn.functional as F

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

# --- 扩展计算损失函数 ---
def compute_loss(pred, target, loss_type='mse'):
    """
    综合损失函数，平衡局部细节和全局一致性
    
    loss_type选项:
    - 'mse': 传统MSE损失
    - 'mae': 平均绝对误差损失
    - 'ssim': 结构相似性损失
    - 'edge': 边界感知损失
    - 'frequency': 频域损失
    - 'comprehensive': 综合多种损失
    """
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
    
    elif loss_type == 'comprehensive':
        # 综合多种损失函数
        mae = mae_loss(pred, target)
        mse_loss = F.mse_loss(pred, target)
        ssim_loss = pytorch_ssim_loss(pred, target)
        edge_loss = edge_aware_loss(pred, target, edge_weight=5.0)
        freq_loss = frequency_loss(pred, target)
        
        # 平衡各种损失的权重
        return 0.5 * mae + 0 * mse_loss + 0.5 * ssim_loss + 0.0 * edge_loss + 0.0 * freq_loss

    else:
        # 默认为MSE
        return F.mse_loss(pred, target)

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
        # SSIM损失较复杂，这里简化处理
        # 提取有信号区域进行计算
        return pytorch_ssim_loss(pred * mask, target * mask)
    
    else:
        # 默认为MSE
        pixel_loss = F.mse_loss(pred, target, reduction='none')
        return (pixel_loss * mask).sum() / (mask.sum() + 1e-8)

# 修改compute_loss函数以支持掩码机制
def compute_loss(pred, target, loss_type='mse', use_mask=False, mask_threshold=0.01):
    """
    综合损失函数，支持仅对有信号区域计算损失
    
    Args:
        pred: 预测值张量
        target: 目标值张量
        loss_type: 损失类型
        use_mask: 是否使用掩码仅计算有信号区域
        mask_threshold: 掩码阈值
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
    
    elif loss_type == 'comprehensive':
        # 综合多种损失函数
        mae = mae_loss(pred, target)
        mse_loss = F.mse_loss(pred, target)
        ssim_loss = pytorch_ssim_loss(pred, target)
        edge_loss = edge_aware_loss(pred, target, edge_weight=5.0)
        freq_loss = frequency_loss(pred, target)
        
        # 平衡各种损失的权重
        return 0.5 * mae + 0 * mse_loss + 0.5 * ssim_loss + 0.0 * edge_loss + 0.0 * freq_loss

    else:
        # 默认为MSE
        return F.mse_loss(pred, target)