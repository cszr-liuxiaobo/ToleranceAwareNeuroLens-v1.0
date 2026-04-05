from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from tolerance_aware_neurolens_v1.common.grid import make_normalized_grid
from tolerance_aware_neurolens_v1.models.film import FiLMParameters


class _LipBoundedPosEnc(nn.Module):
    """参考 neuroLens 中的有界位置编码，提升坐标场对高阶畸变的表达能力。"""

    def __init__(self, input_dim: int, n_freq: int = 5, include_input: bool = True) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.n_freq = n_freq
        self.include_input = include_input
        self.output_dim = 2 * input_dim * n_freq + (input_dim if include_input else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对二维坐标构造 Lipschitz 有界的频率基。

        这里采用和 neuroLens 相近的做法：
        1. 用多频率正弦/余弦增强局部与全局几何表达；
        2. 再用频率因子归一化，避免高频分量把残差网络推离可逆稳定区。
        """

        original_dim = x.dim()
        if original_dim == 2:
            x = x.unsqueeze(0)
        batch_size, num_points, _ = x.shape
        frequencies = (2 ** torch.arange(self.n_freq, device=x.device, dtype=x.dtype)) * math.pi
        frequencies = frequencies.view(1, 1, 1, -1)
        sinusoid = torch.sin(x.unsqueeze(-1) * frequencies)
        cosinusoid = torch.cos(x.unsqueeze(-1) * frequencies)
        encoded = torch.cat([sinusoid, cosinusoid], dim=-1).reshape(batch_size, num_points, -1)
        frequency_norm = torch.cat([frequencies, frequencies], dim=-1)
        frequency_norm = frequency_norm.expand(batch_size, num_points, self.input_dim, -1).reshape(
            batch_size, num_points, -1
        )
        encoded = encoded / frequency_norm / math.sqrt(self.n_freq * 2)
        if self.include_input:
            encoded = torch.cat([encoded, x / math.sqrt(2.0)], dim=-1)
        if original_dim == 2:
            encoded = encoded.squeeze(0)
        return encoded


class _ConditionedInvertibleResidualBlock(nn.Module):
    """带有 FiLM 调制的单个可逆残差块。

    该设计直接借鉴 neuroLens 中 `InvertibleResBlockLinear` 的思想：
    - 主映射写成 $y = x + g(x)$
    - 逆过程通过固定点迭代近似求解
    - 线性层使用 spectral norm，降低 Lipschitz 常数
    """

    def __init__(
        self,
        point_dim: int,
        hidden_dim: int,
        n_internal_layers: int = 3,
        pos_enc_freq: int = 5,
    ) -> None:
        super().__init__()
        self.point_dim = point_dim
        self.hidden_dim = hidden_dim
        self.position_encoder = _LipBoundedPosEnc(point_dim, n_freq=pos_enc_freq, include_input=True)
        self.input_projection = nn.utils.spectral_norm(nn.Linear(self.position_encoder.output_dim, hidden_dim))
        self.hidden_layers = nn.ModuleList(
            [nn.utils.spectral_norm(nn.Linear(hidden_dim, hidden_dim)) for _ in range(n_internal_layers)]
        )
        # 输出层不使用 spectral norm。
        # 原因是这里需要零初始化来构造“初始近恒等映射”，
        # 而 spectral norm 作用在全零权重上会导致奇异值归一化数值不稳定。
        self.output_projection = nn.Linear(hidden_dim, point_dim)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        points: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        gate: torch.Tensor,
        global_context: torch.Tensor,
    ) -> torch.Tensor:
        """执行单块前向残差映射。"""

        return points + self.forward_residual(points, gamma, beta, gate, global_context)

    def forward_residual(
        self,
        points: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        gate: torch.Tensor,
        global_context: torch.Tensor,
    ) -> torch.Tensor:
        """计算 $g(x)$，其中条件信息通过逐层 FiLM 注入。"""

        encoded = self.position_encoder(points)
        hidden = self.input_projection(encoded)
        condition_bias = global_context.unsqueeze(0)
        hidden = F.gelu(gamma.unsqueeze(0) * hidden + beta.unsqueeze(0) + condition_bias)
        for layer in self.hidden_layers:
            hidden = layer(hidden)
            hidden = F.gelu(gamma.unsqueeze(0) * hidden + beta.unsqueeze(0) + condition_bias)
        residual = self.output_projection(hidden)
        # gate 的物理意义是“允许当前残差块注入的最大非线性强度”，
        # 通过 tanh 与小 gate 联合限幅，保证固定点逆迭代更稳定。
        return gate.view(1, 1) * torch.tanh(residual)

    def invert(
        self,
        points: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        gate: torch.Tensor,
        global_context: torch.Tensor,
        inverse_steps: int,
    ) -> torch.Tensor:
        """利用固定点迭代求解单个残差块的逆映射。"""

        estimate = points
        for _ in range(inverse_steps):
            estimate = points - self.forward_residual(
                estimate,
                gamma=gamma,
                beta=beta,
                gate=gate,
                global_context=global_context,
            )
        return estimate


class ConditionalIResNet(nn.Module):
    """用于坐标场建模的条件可逆残差网络。

    当前实现融合两条思路：
    1. 借鉴 neuroLens 中 iResNet / InvertibleResBlockLinear 的可逆残差构造；
    2. 结合本工程的 FiLMConditionGenerator，在每个残差块内做逐层条件调制。
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        inverse_steps: int = 5,
        num_blocks: int = 4,
        chunk_size: int = 16384,
        n_internal_layers: int = 3,
        pos_enc_freq: int = 5,
    ) -> None:
        super().__init__()
        self.inverse_steps = inverse_steps
        self.num_blocks = num_blocks
        self.chunk_size = chunk_size
        self.blocks = nn.ModuleList(
            [
                _ConditionedInvertibleResidualBlock(
                    point_dim=2,
                    hidden_dim=hidden_dim,
                    n_internal_layers=n_internal_layers,
                    pos_enc_freq=pos_enc_freq,
                )
                for _ in range(num_blocks)
            ]
        )

    def _apply_blocks(
        self,
        points: torch.Tensor,
        film: FiLMParameters,
        batch_index: int,
        reverse: bool,
    ) -> torch.Tensor:
        """按块执行正向或逆向映射，并在大分辨率下采用分块点集计算。"""

        output_points = points
        block_indices = range(self.num_blocks - 1, -1, -1) if reverse else range(self.num_blocks)
        gamma = film.gamma[batch_index]
        beta = film.beta[batch_index]
        gate = film.gate[batch_index]
        global_context = film.global_context[batch_index]
        for block_index in block_indices:
            processed_chunks: list[torch.Tensor] = []
            for start in range(0, output_points.shape[0], self.chunk_size):
                stop = min(start + self.chunk_size, output_points.shape[0])
                point_chunk = output_points[start:stop]
                if reverse:
                    processed_chunk = self.blocks[block_index].invert(
                        point_chunk,
                        gamma=gamma[block_index],
                        beta=beta[block_index],
                        gate=gate[block_index],
                        global_context=global_context,
                        inverse_steps=self.inverse_steps,
                    )
                else:
                    processed_chunk = self.blocks[block_index](
                        point_chunk,
                        gamma=gamma[block_index],
                        beta=beta[block_index],
                        gate=gate[block_index],
                        global_context=global_context,
                    )
                processed_chunks.append(processed_chunk)
            output_points = torch.cat(processed_chunks, dim=0)
        return output_points

    def forward_grid(self, ideal_grid: torch.Tensor, film: FiLMParameters) -> torch.Tensor:
        """生成正向畸变坐标场。"""

        batch_size, height, width, _ = ideal_grid.shape
        output = torch.empty_like(ideal_grid)
        flattened = ideal_grid.reshape(batch_size, height * width, 2)
        for batch_index in range(batch_size):
            output[batch_index] = self._apply_blocks(
                flattened[batch_index],
                film=film,
                batch_index=batch_index,
                reverse=False,
            ).view(height, width, 2)
        return output.clamp(-1.2, 1.2)

    def inverse_grid(self, distorted_grid: torch.Tensor, film: FiLMParameters) -> torch.Tensor:
        """用固定点迭代近似恢复逆坐标场。"""

        batch_size, height, width, _ = distorted_grid.shape
        output = torch.empty_like(distorted_grid)
        flattened = distorted_grid.reshape(batch_size, height * width, 2)
        for batch_index in range(batch_size):
            output[batch_index] = self._apply_blocks(
                flattened[batch_index],
                film=film,
                batch_index=batch_index,
                reverse=True,
            ).view(height, width, 2)
        return output.clamp(-1.2, 1.2)

    def identity_grid(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """按当前张量设备生成理想网格。"""

        return make_normalized_grid(batch_size=batch_size, height=height, width=width, device=device)
