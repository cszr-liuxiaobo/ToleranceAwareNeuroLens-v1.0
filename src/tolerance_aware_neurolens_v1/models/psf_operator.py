from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class PSFOutputs:
    """PSF 支路的输出结果。"""

    blurred_image: torch.Tensor
    kernel: torch.Tensor


class PSFBlurOperator(nn.Module):
    """极简 PSF 模糊算子。"""

    def __init__(self, kernel_size: int = 9, base_sigma: float = 1.2) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.base_sigma = base_sigma

    def _gaussian_kernel(self, sigma: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """根据状态相关的 sigma 构造二维高斯核。"""

        radius = self.kernel_size // 2
        coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        sigma = sigma.clamp(min=0.3).view(-1, 1, 1)
        kernel = torch.exp(-(xx * xx + yy * yy).unsqueeze(0) / (2.0 * sigma * sigma))
        kernel = kernel / kernel.sum(dim=(-1, -2), keepdim=True)
        return kernel

    def forward(
        self,
        image: torch.Tensor,
        psf_kernel: torch.Tensor | None = None,
        calib_vector: torch.Tensor | None = None,
    ) -> PSFOutputs:
        """根据标定状态生成一个最小可运行的空间不变模糊近似。
        这里V2版建议是通过光线追踪实现PSF获取，目前可以采用简单的高斯模糊-空间不变模糊近似。
        PSF模糊建立和标定状态之间的关系确实是很有必要的。
        """

        if psf_kernel is None:
            if calib_vector is None:
                sigma = torch.full(
                    (image.shape[0],),
                    fill_value=self.base_sigma,
                    device=image.device,
                    dtype=image.dtype,
                )
            else:
                sigma = self.base_sigma + 2.0 * calib_vector[:, 4].abs()
            kernel = self._gaussian_kernel(sigma=sigma, device=image.device, dtype=image.dtype)
        else:
            kernel = psf_kernel.to(device=image.device, dtype=image.dtype)
        batch_size, channels, _, _ = image.shape
        pad = self.kernel_size // 2
        blurred_batches = []
        for batch_index in range(batch_size):
            kernel_per_batch = kernel[batch_index].view(1, 1, self.kernel_size, self.kernel_size)
            kernel_per_batch = kernel_per_batch.repeat(channels, 1, 1, 1)
            blurred = F.conv2d(
                image[batch_index : batch_index + 1],
                kernel_per_batch,
                padding=pad,
                groups=channels,
            )
            blurred_batches.append(blurred)
        return PSFOutputs(blurred_image=torch.cat(blurred_batches, dim=0), kernel=kernel)
