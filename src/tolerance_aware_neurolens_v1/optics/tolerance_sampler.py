from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ToleranceDelta:
    """后续随机公差模块的统一输出格式。"""

    decenter: float = 0.0
    tilt: float = 0.0
    thickness: float = 0.0
    curvature: float = 0.0


class ToleranceSampler:
    """V1 中仅保留接口，不实际采样随机公差。"""

    def sample(self) -> ToleranceDelta:
        """返回全零公差扰动，表达 V1 固定光学参数的设计决策。"""

        return ToleranceDelta()
