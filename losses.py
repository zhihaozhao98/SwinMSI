import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# ==============================================================================
# 1. VGG Perceptual Loss (修复版)
# ==============================================================================
class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.DEFAULT).features
        except:
            vgg = torchvision.models.vgg19(pretrained=True).features
            
        self.blocks = nn.Sequential(*list(vgg.children())[:35]).eval()
        for p in self.blocks.parameters(): p.requires_grad = False
        
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y):
        # 1. 扩展单通道到三通道
        if x.shape[1] == 1: 
            x = x.repeat(1, 3, 1, 1)
            y = y.repeat(1, 3, 1, 1)
            
        # 2. 【关键修复】Log 变换前的安全清洗！
        # 强行将数值截断到 0 以上，防止 log1p 接收负数导致 NaN
        # 物理上质谱强度不可能为负，模型的负输出是噪声，应被过滤
        x = x.clamp(min=0.0) 
        y = y.clamp(min=0.0)
        
        # 3. Log 变换：压缩动态范围
        # log1p(x) = log(x + 1)
        x_log = torch.log1p(x)
        y_log = torch.log1p(y)
        
        # 4. 归一化到 [0, 1] 范围 (近似)
        scale_factor = 15.0 
        x_norm = x_log / scale_factor
        y_norm = y_log / scale_factor
        
        # 5. VGG 标准化
        x_vgg = (x_norm - self.mean) / self.std
        y_vgg = (y_norm - self.mean) / self.std
        
        # 6. 计算特征差异
        loss = F.mse_loss(self.blocks(x_vgg), self.blocks(y_vgg))
        return loss

# ==============================================================================
# 2. TV Loss (保持不变)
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
# 3. 辅助函数 (FFT)
# ==============================================================================
def fft_loss(pred, target):
    pred = pred.float(); target = target.float()
    if pred.dim() == 3: pred = pred.unsqueeze(1); target = target.unsqueeze(1)
    return F.l1_loss(torch.abs(torch.fft.rfft2(pred, norm='ortho')), 
                     torch.abs(torch.fft.rfft2(target, norm='ortho')))

# ==============================================================================
# 4. 全局单例变量 (延迟加载)
# ==============================================================================
_vgg_instance = None
_tv_instance = None

# ==============================================================================
# 5. 核心计算函数 (Run 14: Texture Recipe)
# ==============================================================================
def compute_loss(pred, target, mask=None, loss_type='comprehensive', **kwargs):
    # === 延迟初始化并确保设备一致 ===
    global _vgg_instance, _tv_instance
    
    device = pred.device
    
    if _vgg_instance is None:
        _vgg_instance = VGGPerceptualLoss().to(device).eval()
    elif next(_vgg_instance.parameters()).device != device:
        _vgg_instance = _vgg_instance.to(device)
        
    if _tv_instance is None:
        _tv_instance = TVLoss().to(device)

    # === Mask ===
    if mask is None:
        if target.dim() == 4 and target.size(1) > 1: mask = (torch.mean(target, dim=1, keepdim=True) > -0.9).float()
        else: mask = (target > -0.9).float()
    
    loss_dict = {}
    valid_pixels = mask.sum()
    pred_masked = pred * mask
    target_masked = target * mask

    # 1. MAE (L1): 基础保真 [权重 1.0]
    abs_diff = torch.abs(pred - target)
    mae = (abs_diff * mask).sum() / (valid_pixels + 1e-8)
    loss_dict['MAE'] = mae.item()

    # 2. VGG Perceptual: 纹理生成 [权重 0.2]
    # 【注意】这里传入未 Mask 的原图，因为 VGG 需要上下文信息
    # 或者传入 Masked 也可以，但最好确保非负
    vgg_loss = _vgg_instance(pred_masked, target_masked)
    loss_dict['Per'] = vgg_loss.item()

    # 3. TV Loss: 压制伪影 [权重 0.1]
    tv_loss = _tv_instance(pred_masked)
    loss_dict['TV'] = tv_loss.item()

    # 4. MaxErr: 强度锚定 [权重 0.1]
    if pred.numel() > 0:
        pred_max = pred_masked.amax(dim=(2,3))
        target_max = target_masked.amax(dim=(2,3))
        max_loss = F.l1_loss(pred_max, target_max) 
    else:
        max_loss = torch.tensor(0.0, device=pred.device)
    loss_dict['MaxErr'] = max_loss.item()
    
    # 5. DownCons: 物理底线 [权重 0.5]
    pred_down = F.avg_pool2d(pred_masked, kernel_size=4, stride=4)
    target_down = F.avg_pool2d(target_masked, kernel_size=4, stride=4)
    down_loss = F.l1_loss(pred_down, target_down)
    loss_dict['DownCons'] = down_loss.item()

    # 清空旧 Loss
    loss_dict['Char'] = 0.0
    loss_dict['LapLoss'] = 0.0 
    loss_dict['CELoss'] = 0.0
    loss_dict['Grad'] = 0.0
    loss_dict['SSIM'] = 0.0
    loss_dict['FFT'] = 0.0 

    # === 配方 ===
    total = (1.0 * mae + 
             0.2 * vgg_loss + 
             0.1 * tv_loss + 
             0.1 * max_loss +
             0.5 * down_loss)
             
    return total, loss_dict