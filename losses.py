import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import lpips  # 新增导入

# class VGGLoss(nn.Module):
#     """VGG感知损失"""
#     def __init__(self, conv_index='54',  use_lightweight=False):
#         super(VGGLoss, self).__init__()
#         # 更新API使用方式，消除警告
#         try:
#             if hasattr(models.VGG19_Weights, 'IMAGENET1K_V1'):
#                 weights = models.VGG19_Weights.IMAGENET1K_V1
#             else:
#                 weights = models.VGG19_Weights.DEFAULT
#             vgg_features = models.vgg19(weights=weights).features
#         except Exception as e:
#             # 回退到旧API
#             print(f"使用新VGG API失败: {e}，回退到旧API")
#             vgg_features = models.vgg19(pretrained=True).features
        
#         modules = [m for m in vgg_features]
        
#         # 轻量级模式只使用浅层特征
#         if use_lightweight and conv_index == '54':
#             # 使用更浅层的特征 - 大约减少75%计算量
#             print("使用轻量级VGG感知损失 (浅层特征)")
#             self.vgg = nn.Sequential(*modules[:8])  # 使用conv2_2
#         elif conv_index == '22':
#             self.vgg = nn.Sequential(*modules[:8])
#         elif conv_index == '54':
#             self.vgg = nn.Sequential(*modules[:35])
        
#         self.vgg.eval()
#         # 不修改VGG参数，但保持梯度流
#         for param in self.vgg.parameters():
#             param.requires_grad = False
        
#         # 添加缓存属性
#         self.device_moved = False
            
#     def forward(self, sr, hr):
#         # 确保输入需要梯度
#         if not sr.requires_grad:
#             sr.requires_grad_()
        
#         # 适应单通道图像
#         if sr.size(1) == 1:
#             sr = sr.repeat(1, 3, 1, 1)
#             hr = hr.repeat(1, 3, 1, 1)
            
#         # 确保在计算设备上 (只移动一次)
#         device = sr.device
#         if not self.device_moved:
#             self.vgg = self.vgg.to(device)
#             self.device_moved = True
            
#         # 使用 with torch.enable_grad() 确保梯度流
#         with torch.enable_grad():
#             sr_vgg = self.vgg(sr)
#             hr_vgg = self.vgg(hr.detach())  # 目标不需要梯度
            
#             return F.l1_loss(sr_vgg, hr_vgg)

class EdgeLoss(nn.Module):
    """
    计算图像梯度的L1损失 (边缘损失)
    使用Sobel算子提取边缘特征
    """
    def __init__(self, k_size=3):
        super(EdgeLoss, self).__init__()
        self.k_size = k_size
        
        # Sobel算子
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        
        # 创建卷积层 (假设输入是单通道)
        self.conv_x = nn.Conv2d(1, 1, kernel_size=k_size, stride=1, padding=k_size // 2, bias=False)
        self.conv_x.weight.data.copy_(sobel_x.view(1, 1, k_size, k_size))
        
        self.conv_y = nn.Conv2d(1, 1, kernel_size=k_size, stride=1, padding=k_size // 2, bias=False)
        self.conv_y.weight.data.copy_(sobel_y.view(1, 1, k_size, k_size))
        
        # 冻结权重
        for param in self.parameters():
            param.requires_grad = False
            
    def to(self, *args, **kwargs):
        """确保卷积核和模块在同一设备上"""
        self = super().to(*args, **kwargs)
        self.conv_x = self.conv_x.to(*args, **kwargs)
        self.conv_y = self.conv_y.to(*args, **kwargs)
        return self

    def forward(self, pred, target):
        """
        计算边缘损失
        Args:
            pred: 预测图像
            target: 目标图像
        Returns:
            边缘梯度的L1损失
        """
        # 如果是多通道, 转为灰度图 (平均)
        if pred.size(1) > 1:
            pred = torch.mean(pred, dim=1, keepdim=True)
            target = torch.mean(target, dim=1, keepdim=True)

        # 计算梯度
        pred_grad_x = self.conv_x(pred)
        pred_grad_y = self.conv_y(pred)
        target_grad_x = self.conv_x(target)
        target_grad_y = self.conv_y(target)
        
        # 计算梯度幅值
        pred_grad_mag = torch.sqrt(pred_grad_x**2 + pred_grad_y**2 + 1e-8)
        target_grad_mag = torch.sqrt(target_grad_x**2 + target_grad_y**2 + 1e-8)
        
        # 返回 L1 损失
        return F.l1_loss(pred_grad_mag, target_grad_mag)

# 全局 LPIPS 模型实例（延迟初始化）
_lpips_loss_fn = None

def get_lpips_loss_fn(device):
    """
    获取全局 LPIPS 损失函数实例（单例模式）
    """
    global _lpips_loss_fn
    if _lpips_loss_fn is None:
        print("初始化 LPIPS 损失函数 (alex 网络, spatial=True)...")
        # === 关键修改：添加 spatial=True 以返回空间特征图 ===
        _lpips_loss_fn = lpips.LPIPS(net='alex', spatial=True).to(device)
        # =========================================================
        _lpips_loss_fn.eval()  # 保持评估模式
        # 冻结参数
        for param in _lpips_loss_fn.parameters():
            param.requires_grad = False
    else:
        # 确保在正确的设备上
        if next(_lpips_loss_fn.parameters()).device != device:
            _lpips_loss_fn = _lpips_loss_fn.to(device)
    return _lpips_loss_fn

# 全局 Edge Loss 实例（延迟初始化）
_edge_loss_fn = None

# 全局计数器，替代在函数对象上设置属性（避免类型检查/赋值问题）
_compute_loss_call_count = 0

def get_edge_loss_fn(device):
    """
    获取全局 EdgeLoss 实例（单例模式）
    """
    global _edge_loss_fn
    if _edge_loss_fn is None:
        print("初始化 EdgeLoss 损失函数...")
        _edge_loss_fn = EdgeLoss().to(device)
        _edge_loss_fn.eval()
    else:
        if next(_edge_loss_fn.parameters()).device != device:
            _edge_loss_fn = _edge_loss_fn.to(device)
    return _edge_loss_fn

def compute_loss(pred, target, loss_type='l1', pred_x0=None, x_start=None, lr_image=None, debug=False, 
                 no_perceptual=False, light_perceptual=False):
    """
    计算各种损失函数
    Args:
        pred: 预测值
        target: 目标值
        loss_type: 损失类型
        pred_x0: 预测的无噪声图像 (扩散模型)
        x_start: 原始图像 (扩散模型)
        lr_image: 低分辨率图像 (用于重建损失)
        debug: 是否打印调试信息
        no_perceptual: 是否禁用感知损失 (加速训练)
        light_perceptual: 是否使用轻量级感知损失 (加速训练)
    """
    if loss_type == 'l1' or loss_type == 'mae':
        return F.l1_loss(pred, target)
    
    elif loss_type == 'l2' or loss_type == 'mse':
        return F.mse_loss(pred, target)
    
    elif loss_type == 'log_l1':
        if pred_x0 is None or x_start is None:
            raise ValueError("log_l1 损失需要提供 pred_x0 和 x_start")

        # pred_x0 和 x_start 都在 [-1, 1] 区间
        # 1. 将它们安全地映射到 [0, 1] 区间，这可以代表原始强度的比例
        pred_01 = (pred_x0 + 1.0) / 2.0
        target_01 = (x_start + 1.0) / 2.0
        
        # 2. 计算 log(x+1)，即 log1p。这可以平衡高低强度区域的误差
        log_pred = torch.log1p(pred_01)
        log_target = torch.log1p(target_01)
        
        # 3. 在对数空间计算 L1 损失
        return F.l1_loss(log_pred, log_target)

    elif loss_type == 'light_comprehensive':
        # 0.5 * MAE + 0.5 * SSIM
        mae = F.l1_loss(pred, target)
        
        # 计算SSIM损失
        C1 = (0.01 * 2) ** 2
        C2 = (0.03 * 2) ** 2
        
        mu1 = F.avg_pool2d(pred, kernel_size=11, stride=1, padding=5)
        mu2 = F.avg_pool2d(target, kernel_size=11, stride=1, padding=5)
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.avg_pool2d(pred ** 2, kernel_size=11, stride=1, padding=5) - mu1_sq
        sigma2_sq = F.avg_pool2d(target ** 2, kernel_size=11, stride=1, padding=5) - mu2_sq
        sigma12 = F.avg_pool2d(pred * target, kernel_size=11, stride=1, padding=5) - mu1_mu2
        
        ssim_num = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        ssim_den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        ssim = ssim_num / (ssim_den + 1e-8)  # 添加小值避免除零
        
        ssim_loss = 1 - ssim.mean()
        
        # 综合损失
        return 0.5 * mae + 0.5 * ssim_loss
    
    elif loss_type == 'diffusion_l1_perceptual':
        if pred_x0 is None or x_start is None:
            raise ValueError("pred_x0 和 x_start 必须提供")
        device = pred.device
        # 直接计算
        recon_loss_hr = F.l1_loss(pred_x0, x_start)
        # LPIPS
        perceptual_loss = torch.tensor(0.0, device=device)
        if not no_perceptual:
            try:
                lpips_fn = get_lpips_loss_fn(device)
                pred_x0_rgb = pred_x0.repeat(1,3,1,1) if pred_x0.size(1)==1 else pred_x0
                x_start_rgb = x_start.repeat(1,3,1,1) if x_start.size(1)==1 else x_start
                perceptual_loss = lpips_fn(pred_x0_rgb, x_start_rgb).mean()
            except Exception:
                perceptual_loss = torch.tensor(0.0, device=device)
        noise_loss = F.l1_loss(pred, target)
        edge_loss = torch.tensor(0.0, device=device)
        try:
            edge_loss_fn = get_edge_loss_fn(device)
            edge_loss = edge_loss_fn(pred_x0, x_start)
        except Exception:
            edge_loss = torch.tensor(0.0, device=device)
        try:
            import config as _cfg
            l1_weight = getattr(_cfg, 'L1_WEIGHT', 0.0)
            lpips_weight = getattr(_cfg, 'LPIPS_WEIGHT', 0.1)
            noise_weight = getattr(_cfg, 'NOISE_WEIGHT', 1.0)
            edge_weight = getattr(_cfg, 'EDGE_WEIGHT', 1.0)
        except Exception:
            l1_weight, lpips_weight, noise_weight, edge_weight = 0.0, 0.1, 1.0, 1.0
        combined_loss = (l1_weight*recon_loss_hr +
                         lpips_weight*perceptual_loss +
                         noise_weight*noise_loss +
                         edge_weight*edge_loss)
        return combined_loss
    
    elif loss_type == 'diffusion_msi_recon_plus':
        if pred_x0 is None or x_start is None:  # pred_x0 和 x_start 都是 [-1, 1]
            raise ValueError("pred_x0 和 x_start 必须提供")
        
        device = pred.device
        
        # 1) 标准扩散噪声预测损失 (保持不变)
        noise_loss = F.l1_loss(pred, target)
        
        # 2) MSI一致性重建损失 (LR 空间)
        try:
            from config import CURRENT_STAGE, DOWNSAMPLE_METHOD
            downsample_factor = CURRENT_STAGE
            
            # pred_x0 和 x_start 都是 [-1, 1]
            if DOWNSAMPLE_METHOD == 'skip':
                downsampled_pred_x0 = pred_x0[..., ::downsample_factor, ::downsample_factor]
                downsampled_x_start = x_start[..., ::downsample_factor, ::downsample_factor]
            else:
                downsampled_pred_x0 = F.avg_pool2d(pred_x0, kernel_size=downsample_factor, stride=downsample_factor)
                downsampled_x_start = F.avg_pool2d(x_start, kernel_size=downsample_factor, stride=downsample_factor)
        
            # 比较两个 [-1, 1] 张量
            recon_loss_lr = F.l1_loss(downsampled_pred_x0, downsampled_x_start)
            
        except Exception as e:
            if debug: print(f"[DEBUG] LR 重建损失计算失败: {e}")
            recon_loss_lr = torch.tensor(0.0, device=device)
        
        # === 关键：重新引入 HR 重建损失 ===
        # 3) HR 空间 L1 损失 (解决模糊问题)
        try:
            # 比较两个 [-1, 1] 张量：pred_x0 vs x_start
            recon_loss_hr = F.l1_loss(pred_x0, x_start)
        except Exception as e:
            if debug: print(f"[DEBUG] HR 重建损失计算失败: {e}")
            recon_loss_hr = torch.tensor(0.0, device=device)
        noise_weight = 0.6      # 噪声预测 (基础)
        recon_lr_weight = 0.1   # LR一致性 (防幻觉)
        recon_hr_weight = 0.3   # HR细节 (防模糊) - 增加权重！
        
        combined_loss = (noise_weight * noise_loss +
                         recon_lr_weight * recon_loss_lr +
                         recon_hr_weight * recon_loss_hr)

        # 安全获取 LOSS_DEBUG_INTERVAL 配置
        try:
            import config as _cfg
            LOSS_DEBUG_INTERVAL = getattr(_cfg, 'LOSS_DEBUG_INTERVAL', 0)
        except Exception:
            LOSS_DEBUG_INTERVAL = 0

        # 使用模块级计数器，避免为 FunctionType 对象动态添加属性
        global _compute_loss_call_count
        _compute_loss_call_count += 1
        if debug and LOSS_DEBUG_INTERVAL > 0 and _compute_loss_call_count % LOSS_DEBUG_INTERVAL == 0:
            print(f"Diffusion MSI Loss - 噪声: {noise_loss.item():.4f}, "
                  f"LR一致性: {recon_loss_lr.item():.4f}, "
                  f"HR一致性: {recon_loss_hr.item():.4f}, "
                  f"总计: {combined_loss.item():.4f}")
        return combined_loss
    else:
        raise ValueError(f"不支持的损失类型: {loss_type}")