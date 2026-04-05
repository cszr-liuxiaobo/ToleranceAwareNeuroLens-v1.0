from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class OpticsConfig:
    """光学前向模块所需的最小配置。"""

    lens_file: str | None = "v:/PythonProject/ComputingImaging/DeepLens/datasets/lenses/camera/ef35mm_f2.0.json"
    sensor_width: int = 2048
    sensor_height: int = 2048
    sensor_pixel_size_um: float = 15.0
    focal_length_px: float = 1650.0
    sensor_diagonal_mm: float = 43.2
    sensor_plane_z_mm: float = 85.23
    max_paraxial_image_height_mm: float = 21.6
    distortion_scale: float = 0.08
    psf_sigma: float = 1.2
    psf_kernel_size: int = 9

    def __post_init__(self) -> None:
        """优先根据镜头设计文件补全传感器焦平面与尺寸信息。"""

        if self.lens_file is None:
            return
        lens_path = Path(self.lens_file)
        if not lens_path.exists() or lens_path.suffix.lower() != ".json":
            return
        try:
            with lens_path.open("r", encoding="utf-8") as file:
                lens_data = json.load(file)
        except Exception:
            return

        d_sensor = float(lens_data.get("d_sensor", self.sensor_plane_z_mm))
        foclen = float(lens_data.get("foclen", 35.0))
        r_sensor = float(lens_data.get("r_sensor", self.max_paraxial_image_height_mm))
        sensor_size = lens_data.get("sensor_size", None)

        if sensor_size is not None and len(sensor_size) == 2:
            sensor_width_mm = float(sensor_size[0])
            sensor_height_mm = float(sensor_size[1])
            diagonal_mm = math.sqrt(sensor_width_mm * sensor_width_mm + sensor_height_mm * sensor_height_mm)
        else:
            diagonal_mm = 2.0 * r_sensor
            sensor_width_mm = diagonal_mm / math.sqrt(2.0)
            sensor_height_mm = diagonal_mm / math.sqrt(2.0)

        self.sensor_plane_z_mm = d_sensor
        self.max_paraxial_image_height_mm = r_sensor
        self.sensor_diagonal_mm = diagonal_mm
        self.sensor_pixel_size_um = diagonal_mm * 1000.0 / math.sqrt(self.sensor_width * self.sensor_width + self.sensor_height * self.sensor_height)
        self.focal_length_px = foclen / (self.sensor_pixel_size_um * 1e-3)


@dataclass
class ModelConfig:
    """网络模块的最小配置。"""

    calib_dim: int = 9
    latent_dim: int = 32
    hidden_dim: int = 64
    decoder_channels: int = 16
    inverse_steps: int = 5
    distortion_num_blocks: int = 4
    distortion_internal_layers: int = 3
    distortion_chunk_size: int = 16384
    decoder_stage_blocks: int = 2
    decoder_bottleneck_blocks: int = 3
    decoder_refinement_blocks: int = 2


@dataclass
class CalibrationConfig:
    """传统相机标定模块的最小配置。"""

    checkerboard_path: str = "v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/resource/checkerboard_9x6.png"
    cols: int = 9
    rows: int = 6
    square_size_mm: float = 70.0
    num_views: int = 6
    board_distance_mm: float = 1000.0
    use_corner_detection: bool = False


@dataclass
class ExperimentConfig:
    """V1 框架统一配置入口。"""

    optics: OpticsConfig = field(default_factory=OpticsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)

    def to_dict(self) -> dict:
        """把 dataclass 配置转为普通字典，便于脚本打印与记录。"""

        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "ExperimentConfig":
        """从普通字典恢复 ExperimentConfig。"""

        optics = OpticsConfig(**payload.get("optics", {}))
        model = ModelConfig(**payload.get("model", {}))
        calibration = CalibrationConfig(**payload.get("calibration", {}))
        return cls(optics=optics, model=model, calibration=calibration)
