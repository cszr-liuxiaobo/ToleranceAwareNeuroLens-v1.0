from __future__ import annotations

import torch
import torch.nn.functional as F


def make_normalized_grid(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """生成供 `grid_sample` 使用的归一化理想坐标网格。"""

    xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([grid_x, grid_y], dim=-1)
    return grid.unsqueeze(0).repeat(batch_size, 1, 1, 1)


def warp_image(image: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """根据畸变坐标场对图像执行重采样。"""

    return F.grid_sample(
        image,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
