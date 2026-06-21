"""
SwinIR: Image Restoration Using Swin Transformer
Adapted for single-channel MSI (Mass Spectrometry Imaging) 4x Super-Resolution.

Based on:
    Liang et al., "SwinIR: Image Restoration Using Swin Transformer" (ICCVW 2021)
    Official impl: https://github.com/JingyunLiang/SwinIR

Why SwinIR over UNet for MSI SR:
    - UNet's repeated down/up sampling destroys high-frequency info (L1 trap fixed-point)
    - SwinIR keeps full resolution throughout the feature extraction stage
    - Shifted window self-attention captures long-range texture correlations
    - Proven +2~4 dB PSNR gain over UNet on standard SR benchmarks (Set5/14/B100/U100/M109)

Adaptations for MSI:
    - in_chans=1 (single m/z channel, not RGB)
    - img_range=1.0 (inputs already normalized by channel_sqrt, no mean shift)
    - target_hr_size signature matches existing UNet for pipeline compatibility
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint


# ---------------------------------------------------------------------------
# Utility: MLP used inside each Swin Transformer block
# ---------------------------------------------------------------------------
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# ---------------------------------------------------------------------------
# Window partition / reverse — slice feature map into non-overlapping windows
# ---------------------------------------------------------------------------
def window_partition(x, window_size):
    """
    x: (B, H, W, C)
    returns: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    windows: (num_windows*B, window_size, window_size, C)
    returns: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# ---------------------------------------------------------------------------
# Window-based multi-head self attention with relative position bias
# ---------------------------------------------------------------------------
class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (Wh, Ww)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )

        # Get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(window_size[0])
        coords_w = torch.arange(window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# ---------------------------------------------------------------------------
# Single Swin Transformer block (W-MSA or SW-MSA + MLP + residuals)
# ---------------------------------------------------------------------------
class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4.0, qkv_bias=True, drop=0.0, attn_drop=0.0,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in [0, window_size)"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=(self.window_size, self.window_size),
            num_heads=num_heads, qkv_bias=qkv_bias,
            attn_drop=attn_drop, proj_drop=drop
        )

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            attn_mask = self.calculate_mask(self.input_resolution)
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def calculate_mask(self, x_size):
        H, W = x_size
        img_mask = torch.zeros((1, H, W, 1))
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    def forward(self, x, x_size):
        H, W = x_size
        B, L, C = x.shape

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # Cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # Partition windows
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # W-MSA / SW-MSA
        if self.input_resolution == x_size:
            attn_windows = self.attn(x_windows, mask=self.attn_mask)
        else:
            # Support variable input sizes: recompute mask on the fly
            attn_windows = self.attn(x_windows, mask=self.calculate_mask(x_size).to(x.device))

        # Merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# BasicLayer: stack of Swin Transformer blocks (alternating W-MSA / SW-MSA)
# ---------------------------------------------------------------------------
class BasicLayer(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4.0, qkv_bias=True, drop=0.0, attn_drop=0.0,
                 norm_layer=nn.LayerNorm, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim, input_resolution=input_resolution, num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop, attn_drop=attn_drop, norm_layer=norm_layer
            ) for i in range(depth)
        ])

    def forward(self, x, x_size):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, x_size)
            else:
                x = blk(x, x_size)
        return x


# ---------------------------------------------------------------------------
# RSTB: Residual Swin Transformer Block (BasicLayer + conv + residual)
# ---------------------------------------------------------------------------
class RSTB(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4.0, qkv_bias=True, drop=0.0, attn_drop=0.0,
                 norm_layer=nn.LayerNorm, use_checkpoint=False, resi_connection='1conv'):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution

        self.residual_group = BasicLayer(
            dim=dim, input_resolution=input_resolution, depth=depth,
            num_heads=num_heads, window_size=window_size, mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias, drop=drop, attn_drop=attn_drop,
            norm_layer=norm_layer, use_checkpoint=use_checkpoint
        )

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # Deeper residual conv for larger models
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1)
            )

    def forward(self, x, x_size):
        # x: (B, H*W, C)
        res = self.residual_group(x, x_size)  # (B, H*W, C)
        # Reshape to 2D for conv
        B, L, C = res.shape
        H, W = x_size
        res = res.transpose(1, 2).view(B, C, H, W)
        res = self.conv(res)
        # Back to sequence
        res = res.flatten(2).transpose(1, 2)
        return res + x


# ---------------------------------------------------------------------------
# PatchEmbed / PatchUnEmbed — convert feature map between 2D and sequence form
# ---------------------------------------------------------------------------
class PatchEmbed(nn.Module):
    def __init__(self, img_size=64, patch_size=1, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        self.img_size = (img_size, img_size) if isinstance(img_size, int) else img_size
        self.patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        # x: (B, C, H, W) -> (B, H*W, C)
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    def __init__(self, img_size=64, patch_size=1, in_chans=3, embed_dim=96):
        super().__init__()
        self.img_size = (img_size, img_size) if isinstance(img_size, int) else img_size
        self.patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        B, HW, C = x.shape
        x = x.transpose(1, 2).view(B, self.embed_dim, x_size[0], x_size[1])
        return x


# ---------------------------------------------------------------------------
# Upsampler modules
# ---------------------------------------------------------------------------
class UpsampleOneStep(nn.Sequential):
    """
    Lightweight single-step upsampler: Conv -> PixelShuffle.
    Used by SwinIR-light.
    """
    def __init__(self, scale, num_feat, num_out_ch):
        m = [nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1),
             nn.PixelShuffle(scale)]
        super().__init__(*m)


class Upsample(nn.Sequential):
    """
    Two-step pixel-shuffle upsampler for classical SwinIR.
    """
    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale == 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. Only 2^n and 3 are supported.')
        super().__init__(*m)


# ---------------------------------------------------------------------------
# Main SwinIR model
# ---------------------------------------------------------------------------
class SwinIR(nn.Module):
    """
    SwinIR for single-channel MSI super-resolution.

    Args:
        img_size (int): Training patch size (LR). Default: 64.
        patch_size (int): Patch size for embedding (keep 1 for SR). Default: 1.
        in_chans (int): Input channels. For MSI: 1.
        embed_dim (int): Feature channel width. Lightweight: 60, Classical: 180.
        depths (tuple): Number of Swin blocks in each RSTB. Lightweight: (6,6,6,6).
        num_heads (tuple): Attention heads per stage.
        window_size (int): Self-attention window size (must divide img_size).
        mlp_ratio (float): MLP hidden ratio. Lightweight: 2.0, Classical: 4.0.
        upscale (int): SR factor.
        img_range (float): Input value range. Use 1.0 for MSI (already normalized).
        upsampler (str): 'pixelshuffle' | 'pixelshuffledirect' | ''.
        resi_connection (str): '1conv' | '3conv'.
        use_input_residual (bool): If True, output = bicubic(LR) + network prediction.
    """
    def __init__(self,
                 img_size=64,
                 patch_size=1,
                 in_chans=1,
                 embed_dim=60,
                 depths=(6, 6, 6, 6),
                 num_heads=(6, 6, 6, 6),
                 window_size=8,
                 mlp_ratio=2.0,
                 qkv_bias=True,
                 drop_rate=0.0,
                 attn_drop_rate=0.0,
                 norm_layer=nn.LayerNorm,
                 ape=False,
                 patch_norm=True,
                 use_checkpoint=False,
                 upscale=4,
                 img_range=1.0,
                 upsampler='pixelshuffledirect',
                 resi_connection='1conv',
                 use_input_residual=False,
                 **kwargs):
        super().__init__()
        num_out_ch = in_chans
        num_feat = 64  # only used by 'pixelshuffle' upsampler
        self.img_range = img_range
        # MSI is single-channel and already normalized, no mean subtraction.
        # Register as buffer so it follows model.to(device).
        self.register_buffer("mean", torch.zeros(1, 1, 1, 1))

        self.upscale = upscale
        # Aliases for compatibility with UNet-based training pipeline
        self.upscale_factor = upscale
        self.sr_factor = upscale
        self.upsampler = upsampler
        self.window_size = window_size
        self.use_input_residual = bool(use_input_residual)

        # ============ 1. Shallow feature extraction ============
        self.conv_first = nn.Conv2d(in_chans, embed_dim, 3, 1, 1)

        # ============ 2. Deep feature extraction (RSTB stack) ============
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio

        # Split feature map into non-overlapping patches (patch_size=1 for SR)
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size,
            in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None
        )
        num_patches = (img_size // patch_size) ** 2
        patches_resolution = [img_size // patch_size, img_size // patch_size]
        self.patches_resolution = patches_resolution

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size,
            in_chans=embed_dim, embed_dim=embed_dim
        )

        # Absolute position embedding (usually disabled for SR)
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            nn.init.trunc_normal_(self.absolute_pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Build RSTB blocks
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = RSTB(
                dim=embed_dim,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate,
                norm_layer=norm_layer,
                use_checkpoint=use_checkpoint,
                resi_connection=resi_connection
            )
            self.layers.append(layer)
        self.norm = norm_layer(self.num_features)

        # Bridge between deep feature extraction and reconstruction
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1)
            )

        # ============ 3. High quality image reconstruction ============
        if self.upsampler == 'pixelshuffle':
            # For classical (heavier) SR
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
                nn.LeakyReLU(inplace=True)
            )
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':
            # Lightweight SR: direct to output channels
            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch)
        else:
            # Feature-only mode (not used for SR)
            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def check_image_size(self, x):
        """Pad input so that H, W are multiples of window_size."""
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)
        for layer in self.layers:
            x = layer(x, x_size)
        x = self.norm(x)
        x = self.patch_unembed(x, x_size)
        return x

    def forward(self, x, target_hr_size=None):
        """
        Args:
            x: (B, 1, H, W) LR input, already normalized.
            target_hr_size: optional (H_hr, W_hr) for size matching.
        Returns:
            (B, 1, H*upscale, W*upscale) SR prediction.
        """
        x_input = x
        H, W = x.shape[2], x.shape[3]
        # Buffer moves with model.to(device); just ensure dtype match for AMP.
        mean = self.mean.to(dtype=x.dtype)
        x = (x - mean) * self.img_range

        # Pad to multiples of window_size (SwinIR requirement)
        x = self.check_image_size(x)

        # ---- Shallow feature ----
        x_shallow = self.conv_first(x)

        # ---- Deep feature with global residual ----
        x_deep = self.conv_after_body(self.forward_features(x_shallow)) + x_shallow

        # ---- Reconstruct ----
        if self.upsampler == 'pixelshuffle':
            x_out = self.conv_before_upsample(x_deep)
            x_out = self.conv_last(self.upsample(x_out))
        elif self.upsampler == 'pixelshuffledirect':
            x_out = self.upsample(x_deep)
        else:
            x_out = self.conv_last(x_deep)

        x_out = x_out / self.img_range + mean

        # Crop back to exact SR size (remove padding artifacts)
        x_out = x_out[:, :, :H * self.upscale, :W * self.upscale]

        # Optional size enforcement for pipeline compatibility
        if target_hr_size is not None and x_out.shape[-2:] != target_hr_size:
            x_out = F.interpolate(x_out, size=target_hr_size, mode='bicubic', align_corners=False)

        if self.use_input_residual:
            # Learn only the residual on top of a deterministic bicubic upsample baseline.
            base = F.interpolate(x_input, size=x_out.shape[-2:], mode='bicubic', align_corners=False)
            x_out = x_out + base

        return x_out

    def zero_init_reconstruction_head(self):
        """Zero reconstruction convs so residual mode starts from the bicubic baseline."""
        conv_layers = []
        if self.upsampler == 'pixelshuffle':
            conv_layers.append(getattr(self, 'conv_last', None))
        elif self.upsampler == 'pixelshuffledirect':
            upsample_module = getattr(self, 'upsample', None)
            if upsample_module is not None:
                for layer in upsample_module.modules():
                    if isinstance(layer, nn.Conv2d):
                        conv_layers.append(layer)
        else:
            conv_layers.append(getattr(self, 'conv_last', None))

        for layer in conv_layers:
            if layer is None:
                continue
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def update_sr_factor(self, factor):
        """Compatibility stub for training pipeline."""
        pass


# ---------------------------------------------------------------------------
# Factory helpers for common configs
# ---------------------------------------------------------------------------
def swinir_lightweight_x4(in_chans=1, img_size=64, upscale=4, **kwargs):
    """SwinIR-Lightweight (~12M params). Recommended starting point for MSI.
    The _x4 name is kept for backward compatibility; the actual factor is `upscale`
    (e.g. pass 2 for the x2 stage of progressive training)."""
    return SwinIR(
        img_size=img_size,
        patch_size=1,
        in_chans=in_chans,
        embed_dim=60,
        depths=(6, 6, 6, 6),
        num_heads=(6, 6, 6, 6),
        window_size=8,
        mlp_ratio=2.0,
        upscale=int(upscale),     # controlled by the argument, not hard-coded to 4
        img_range=1.0,
        upsampler='pixelshuffledirect',
        resi_connection='1conv',
        **kwargs
    )


def swinir_classical_x4(in_chans=1, img_size=64, upscale=4, **kwargs):
    """SwinIR-Classical (~28M params). Stronger but needs more data / time.
    The _x4 name is kept for backward compatibility; the actual factor is `upscale`
    (e.g. pass 2 for the x2 stage of progressive training)."""
    return SwinIR(
        img_size=img_size,
        patch_size=1,
        in_chans=in_chans,
        embed_dim=180,
        depths=(6, 6, 6, 6, 6, 6),
        num_heads=(6, 6, 6, 6, 6, 6),
        window_size=8,
        mlp_ratio=2.0,
        upscale=int(upscale),     # controlled by the argument, not hard-coded to 4
        img_range=1.0,
        upsampler='pixelshuffle',
        resi_connection='1conv',
        **kwargs
    )


if __name__ == "__main__":
    # Quick sanity check: can we do a forward pass?
    model = swinir_lightweight_x4(in_chans=1, img_size=64)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SwinIR-Lightweight x4 params: {n_params:,}")

    dummy_lr = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        dummy_sr = model(dummy_lr)
    print(f"Input:  {dummy_lr.shape}")
    print(f"Output: {dummy_sr.shape}")
    assert dummy_sr.shape == (2, 1, 256, 256), "Shape mismatch!"
    print("✓ SwinIR forward pass OK")
