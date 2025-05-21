import torch
import torch.nn as nn

# --- 添加非局部注意力模块 ---
class NonLocalBlock(nn.Module):
    def __init__(self, in_channels):
        super(NonLocalBlock, self).__init__()
        self.in_channels = in_channels
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))  # 可学习的缩放参数，初始化为0
        
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x):
        batch_size, C, height, width = x.size()
        
        # 生成查询矩阵
        query = self.query_conv(x).view(batch_size, -1, height * width).permute(0, 2, 1)
        
        # 生成键矩阵
        key = self.key_conv(x).view(batch_size, -1, height * width)
        
        # 计算注意力图
        energy = torch.bmm(query, key)  # batch矩阵乘法
        attention = self.softmax(energy)
        
        # 生成值矩阵
        value = self.value_conv(x).view(batch_size, -1, height * width)
        
        # 应用注意力
        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(batch_size, C, height, width)
        
        # 残差连接
        out = self.gamma * out + x
        
        return out

# --- 添加全局上下文感知模块 ---
class GlobalContextModule(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(GlobalContextModule, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.global_avg_pool(x).view(b, c)  # 全局特征
        y = self.fc(y).view(b, c, 1, 1)  # 通道注意力权重
        
        # 应用注意力
        return x * y.expand_as(x)