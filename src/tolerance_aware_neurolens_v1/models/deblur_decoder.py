from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class _ChannelAttention(nn.Module):
    """通道注意力模块。

    去模糊任务里，不同通道往往对应不同尺度、不同频带的纹理响应。
    因此这里用轻量级通道注意力，对“当前最值得放大/抑制的特征通道”做自适应重标定。
    """

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden_channels = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        attention = self.mlp(self.pool(features))
        return features * attention


class _SpatialAttention(nn.Module):
    """空间注意力模块。

    模糊通常在图像空间中表现为局部边缘和纹理能量的扩散。
    因此这里额外引入空间注意力，用于强调真正需要恢复的局部区域。
    """

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        mean_map = features.mean(dim=1, keepdim=True)
        max_map = features.amax(dim=1, keepdim=True)
        attention = self.projection(torch.cat([mean_map, max_map], dim=1))
        return features * attention


class _LatentModulation(nn.Module):
    """把镜头状态潜变量映射成逐块调制参数。"""

    def __init__(self, latent_dim: int, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.projection = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, channels * 3),
        )
        # 这里采用“近恒等初始化”：
        # - gamma 初始接近 1
        # - beta 初始接近 0
        # - gate 初始较小
        # 这样能避免去模糊分支在训练初期就产生过大的残差震荡。
        nn.init.zeros_(self.projection[1].weight)
        nn.init.zeros_(self.projection[1].bias)
        with torch.no_grad():
            self.projection[1].bias[2 * channels :] = -6.0

    def forward(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        modulation = self.projection(latent)
        gamma, beta, gate = torch.chunk(modulation, chunks=3, dim=1)
        gamma = 1.0 + 0.20 * torch.tanh(gamma).view(latent.shape[0], self.channels, 1, 1)
        beta = 0.20 * torch.tanh(beta).view(latent.shape[0], self.channels, 1, 1)
        gate = 0.20 * torch.sigmoid(gate).view(latent.shape[0], self.channels, 1, 1)
        return gamma, beta, gate


class _ResidualAttentionBlock(nn.Module):
    """带条件调制、残差连接和注意力的基本恢复块。"""

    def __init__(self, channels: int, latent_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=1, num_channels=channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=1, num_channels=channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.channel_attention = _ChannelAttention(channels=channels)
        self.spatial_attention = _SpatialAttention()
        self.modulation = _LatentModulation(latent_dim=latent_dim, channels=channels)
        nn.init.zeros_(self.conv1.bias)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, features: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        gamma, beta, gate = self.modulation(latent)
        residual = self.norm1(features)
        residual = gamma * residual + beta
        residual = F.gelu(self.conv1(residual))
        residual = self.norm2(residual)
        residual = gamma * residual + beta
        residual = self.conv2(F.gelu(residual))
        residual = self.channel_attention(residual)
        residual = self.spatial_attention(residual)
        # 这里仍保留残差式更新，但相比旧版本：
        # 1. 残差分支更深；
        # 2. 带有条件调制；
        # 3. 同时结合通道注意力与空间注意力。
        return features + gate * residual


class _MultiScalePerceptualLoss(nn.Module):
    """不依赖外部预训练权重的多尺度感知损失。

    考虑到当前工程环境不保证一定存在可直接下载的 VGG 权重，
    这里采用“多尺度亮度 + Sobel 梯度 + Laplacian 高频”组合，
    作为一个可运行、可复现的轻量级感知损失近似。
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "rgb_to_luma",
            torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "sobel_x",
            torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], dtype=torch.float32).view(1, 1, 3, 3),
        )
        self.register_buffer(
            "sobel_y",
            torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], dtype=torch.float32).view(1, 1, 3, 3),
        )
        self.register_buffer(
            "laplacian",
            torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32).view(1, 1, 3, 3),
        )

    def _luma(self, image: torch.Tensor) -> torch.Tensor:
        return (image * self.rgb_to_luma.to(device=image.device, dtype=image.dtype)).sum(dim=1, keepdim=True)

    def _feature_stack(self, image: torch.Tensor) -> torch.Tensor:
        luma = self._luma(image)
        sobel_x = F.conv2d(luma, self.sobel_x.to(device=image.device, dtype=image.dtype), padding=1)
        sobel_y = F.conv2d(luma, self.sobel_y.to(device=image.device, dtype=image.dtype), padding=1)
        laplacian = F.conv2d(luma, self.laplacian.to(device=image.device, dtype=image.dtype), padding=1)
        gradient_magnitude = torch.sqrt(sobel_x * sobel_x + sobel_y * sobel_y + 1e-6)
        return torch.cat([luma, gradient_magnitude, laplacian], dim=1)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total_loss = prediction.new_tensor(0.0)
        level_weight = 1.0
        current_prediction = prediction
        current_target = target
        # 多尺度的物理含义是：
        # - 高分辨率层负责细节纹理与边缘恢复；
        # - 低分辨率层负责低频结构和较大范围的模糊展宽。
        for _ in range(3):
            total_loss = total_loss + level_weight * F.l1_loss(
                self._feature_stack(current_prediction),
                self._feature_stack(current_target),
            )
            if min(current_prediction.shape[-2:]) <= 16:
                break
            current_prediction = F.avg_pool2d(current_prediction, kernel_size=2, stride=2)
            current_target = F.avg_pool2d(current_target, kernel_size=2, stride=2)
            level_weight *= 0.5
        return total_loss


class DecoderDeblur(nn.Module):
    """用于恢复畸变模糊图的多尺度条件去模糊解码器。"""

    def __init__(
        self,
        latent_dim: int = 32,
        base_channels: int = 16,
        stage_blocks: int = 2,
        bottleneck_blocks: int = 3,
        refinement_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.base_channels = base_channels
        self.stem = nn.Conv2d(3, base_channels, kernel_size=3, padding=1)

        # 这些 block 数量现在改为可配置，是为了在 1024 级别训练时，
        # 可以通过“减少模型堆叠层数”的方式降低显存占用，而不降低输入分辨率。
        self.encoder_stage1 = nn.ModuleList(
            [_ResidualAttentionBlock(channels=base_channels, latent_dim=latent_dim) for _ in range(stage_blocks)]
        )
        self.downsample1 = nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1)

        self.encoder_stage2 = nn.ModuleList(
            [_ResidualAttentionBlock(channels=base_channels * 2, latent_dim=latent_dim) for _ in range(stage_blocks)]
        )
        self.downsample2 = nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1)

        self.bottleneck = nn.ModuleList(
            [
                _ResidualAttentionBlock(channels=base_channels * 4, latent_dim=latent_dim)
                for _ in range(bottleneck_blocks)
            ]
        )

        self.upsample2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=3, padding=1),
        )
        self.fuse2 = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=1)
        self.decoder_stage2 = nn.ModuleList(
            [_ResidualAttentionBlock(channels=base_channels * 2, latent_dim=latent_dim) for _ in range(stage_blocks)]
        )

        self.upsample1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1),
        )
        self.fuse1 = nn.Conv2d(base_channels * 2, base_channels, kernel_size=1)
        self.decoder_stage1 = nn.ModuleList(
            [_ResidualAttentionBlock(channels=base_channels, latent_dim=latent_dim) for _ in range(stage_blocks)]
        )

        self.refinement = nn.ModuleList(
            [_ResidualAttentionBlock(channels=base_channels, latent_dim=latent_dim) for _ in range(refinement_blocks)]
        )
        self.head = nn.Conv2d(base_channels, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.stem.bias)
        nn.init.zeros_(self.downsample1.bias)
        nn.init.zeros_(self.downsample2.bias)
        nn.init.zeros_(self.upsample2[1].bias)
        nn.init.zeros_(self.upsample1[1].bias)
        nn.init.zeros_(self.fuse2.bias)
        nn.init.zeros_(self.fuse1.bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.perceptual_loss = _MultiScalePerceptualLoss()

    def _run_stage(self, blocks: nn.ModuleList, features: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        for block in blocks:
            features = block(features, latent)
        return features

    def forward(self, blurred_image: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """根据状态潜变量对去模糊特征进行通道调制。"""

        # 当前实现的设计重点是：
        # 1. 多尺度编码-解码，显式引入更大的有效感受野；
        # 2. 每一级都保留条件残差块，保证镜头状态信息能贯穿整个恢复过程；
        # 3. 通道注意力 + 空间注意力共同强调“需要恢复的模糊区域”；
        # 4. 最终仍保持“预测残差 + 输入直连”的物理友好形式。
        stage1 = self._run_stage(self.encoder_stage1, self.stem(blurred_image), latent)
        stage2 = self._run_stage(self.encoder_stage2, self.downsample1(stage1), latent)
        bottleneck = self._run_stage(self.bottleneck, self.downsample2(stage2), latent)

        up2 = self.upsample2(bottleneck)
        up2 = self.fuse2(torch.cat([up2, stage2], dim=1))
        up2 = self._run_stage(self.decoder_stage2, up2, latent)

        up1 = self.upsample1(up2)
        up1 = self.fuse1(torch.cat([up1, stage1], dim=1))
        up1 = self._run_stage(self.decoder_stage1, up1, latent)

        refined = self._run_stage(self.refinement, up1, latent)
        # 最终仍采用“输入 + 残差”的恢复形式，但残差上限不再像旧版那样过度受限；
        # 这样既保留稳定性，又允许网络对真实模糊做更有力度的校正。
        residual = 0.20 * torch.tanh(self.head(refined))
        return (blurred_image + residual).clamp(0.0, 1.0)
