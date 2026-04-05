from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from tolerance_aware_neurolens_v1.configs import CalibrationConfig
from tolerance_aware_neurolens_v1.optics.standalone_ray_tracer import CheckerboardPose, StandaloneRayTracer


@dataclass
class CalibrationResult:
    """传统相机标定结果。"""

    calib_vector: torch.Tensor
    rms_error: float
    num_views: int
    metadata: dict


class CheckerboardCalibrator:
    """利用渲染棋盘格观测执行传统相机标定。"""

    def __init__(self, config: CalibrationConfig, ray_tracer: StandaloneRayTracer) -> None:
        self.config = config
        self.ray_tracer = ray_tracer

    def _object_points(self) -> np.ndarray:
        """生成棋盘格内角点的世界坐标。"""

        object_points = np.zeros((self.config.rows * self.config.cols, 3), dtype=np.float32)
        grid_x, grid_y = np.meshgrid(np.arange(self.config.cols), np.arange(self.config.rows), indexing="xy")
        object_points[:, 0] = grid_x.reshape(-1) * self.config.square_size_mm
        object_points[:, 1] = grid_y.reshape(-1) * self.config.square_size_mm
        return object_points

    def _default_poses(self) -> list[CheckerboardPose]:
        """生成一组默认棋盘格位姿。"""

        return self.ray_tracer.build_default_checkerboard_poses(
            num_views=self.config.num_views,
            board_distance_mm=self.config.board_distance_mm,
        )

    def _collect_image_points(self, use_corner_detection: bool) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
        """收集相机标定所需的多视图角点观测。"""

        object_points = []
        image_points = []
        render_records = []
        base_object_points = self._object_points()
        for pose in self._default_poses():
            render = self.ray_tracer.render_checkerboard(
                board_image_path=self.config.checkerboard_path,
                pose=pose,
                cols=self.config.cols,
                rows=self.config.rows,
                square_size_mm=self.config.square_size_mm,
            )
            corners_px = render.corners_px
            used_detection = False
            if use_corner_detection:
                gray = (
                    render.image.squeeze(0)
                    .detach()
                    .cpu()
                    .permute(1, 2, 0)
                    .numpy()
                )
                gray = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
                gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
                found, detected = cv2.findChessboardCornersSB(gray, (self.config.cols, self.config.rows))
                if found:
                    corners_px = detected.reshape(-1, 2).astype(np.float32)
                    used_detection = True
            object_points.append(base_object_points.copy())
            image_points.append(corners_px.astype(np.float32))
            render_records.append({"pose": pose, "used_detection": used_detection})
        return object_points, image_points, {"render_records": render_records}

    def calibrate(self, use_corner_detection: bool | None = None) -> CalibrationResult:
        """执行传统 Brown 相机标定。"""

        use_corner_detection = self.config.use_corner_detection if use_corner_detection is None else use_corner_detection
        object_points, image_points, metadata = self._collect_image_points(use_corner_detection=use_corner_detection)
        rms_error, intrinsic, distortion, _, _ = cv2.calibrateCamera(
            object_points,
            image_points,
            (self.ray_tracer.optics_config.sensor_width, self.ray_tracer.optics_config.sensor_height),
            None,
            None,
        )
        distortion = distortion.reshape(-1)
        k1 = float(distortion[0]) if distortion.size > 0 else 0.0
        k2 = float(distortion[1]) if distortion.size > 1 else 0.0
        p1 = float(distortion[2]) if distortion.size > 2 else 0.0
        p2 = float(distortion[3]) if distortion.size > 3 else 0.0
        k3 = float(distortion[4]) if distortion.size > 4 else 0.0
        calib_vector = torch.tensor(
            [
                float(intrinsic[0, 0]),
                float(intrinsic[1, 1]),
                float(intrinsic[0, 2]),
                float(intrinsic[1, 2]),
                k1,
                k2,
                p1,
                p2,
                k3,
            ],
            dtype=torch.float32,
        )
        metadata.update({"intrinsic": intrinsic.tolist(), "distortion": distortion.tolist()})
        return CalibrationResult(
            calib_vector=calib_vector,
            rms_error=float(rms_error),
            num_views=len(object_points),
            metadata=metadata,
        )
