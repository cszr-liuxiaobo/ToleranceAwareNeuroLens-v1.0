from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tolerance_aware_neurolens_v1 import ExperimentConfig, ToleranceAwareNeuroLensV1


def main() -> None:
    """运行一个最小可验证的 V1 框架前向示例。"""

    config = ExperimentConfig()
    model = ToleranceAwareNeuroLensV1(config)
    sharp = torch.rand(
        1,
        3,
        config.optics.sensor_height,
        config.optics.sensor_width,
    )
    outputs = model(sharp)
    print("=== ToleranceAwareNeuroLens-v1.0 Demo ===")
    print(f"calib_vector shape: {tuple(outputs.calib_vector.shape)}")
    print(f"target_distorted_grid shape: {tuple(outputs.target_distorted_grid.shape)}")
    print(f"predicted_distorted_grid shape: {tuple(outputs.predicted_distorted_grid.shape)}")
    print(f"blurred_image shape: {tuple(outputs.blurred_image.shape)}")
    print(f"restored_image shape: {tuple(outputs.restored_image.shape)}")
    print(f"ray tracer backend: {outputs.metadata.get('backend')}")


if __name__ == "__main__":
    main()
