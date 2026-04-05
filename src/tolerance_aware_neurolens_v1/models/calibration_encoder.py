from __future__ import annotations

import torch
from torch import nn


class CalibrationStateEncoder(nn.Module):
    """把标定向量编码为连续潜变量。"""

    def __init__(self, calib_dim: int = 9, latent_dim: int = 32, hidden_dim: int = 64) -> None:
        super().__init__()
        # 标定向量的前四维通常是 fx, fy, cx, cy，数值量级在 10^3；
        # 后五维 Brown 畸变参数通常是 10^-1 到 10^0。
        # 如果直接把原始量送进 MLP，会导致前四维在数值上完全主导网络，
        # 进而把 latent 放大到数百量级，最终把下游 Decoder 条件分支推入饱和区。
        self.register_buffer(
            "calib_scale",
            torch.tensor([2048.0, 2048.0, 2048.0, 2048.0, 0.25, 0.25, 0.01, 0.01, 0.25], dtype=torch.float32),
        )
        self.net = nn.Sequential(
            nn.Linear(calib_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def _normalize_calibration_vector(self, calib_vector: torch.Tensor) -> torch.Tensor:
        """对不同量纲的标定参数做显式归一化。

        物理上，这一步相当于把“像素尺度内参”和“无量纲畸变系数”
        拉回到相近的数值区间，避免编码器把“焦距数值大”误当成“更重要的物理量”。
        """

        scale = self.calib_scale.to(device=calib_vector.device, dtype=calib_vector.dtype)
        normalized = calib_vector / scale
        # 再用 tanh 做一次软限幅，抑制异常标定值或训练早期的数值爆炸。
        return torch.tanh(normalized)

    def forward(self, calib_vector: torch.Tensor) -> torch.Tensor:
        """执行 $\phi_{\text{calib}} \mapsto c_t$ 的最小编码流程。"""

        normalized = self._normalize_calibration_vector(calib_vector)
        return self.net(normalized)
