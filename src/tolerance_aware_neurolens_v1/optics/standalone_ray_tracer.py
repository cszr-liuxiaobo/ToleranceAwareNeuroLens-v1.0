from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from tolerance_aware_neurolens_v1.common.grid import make_normalized_grid, warp_image
from tolerance_aware_neurolens_v1.configs import OpticsConfig
from tolerance_aware_neurolens_v1.optics.tolerance_sampler import ToleranceDelta


@dataclass
class RayTraceResult:
    """独立光线追迹模块的输出。"""

    ideal_grid: torch.Tensor
    distorted_grid: torch.Tensor
    metadata: dict[str, Any]


class _DeepLensAdapter:
    """记录 DeepLens 适配信息，同时避免在 V1 中直接触发重依赖导入。"""

    def __init__(self) -> None:
        deeplens_root = Path("v:/PythonProject/ComputingImaging/DeepLens")
        self.backend_name = "deeplens_stub" if deeplens_root.exists() else "analytic_fallback"
        self.is_available = deeplens_root.exists()
        self.deeplens_root = str(deeplens_root) if deeplens_root.exists() else None

    def probe_lens(self, lens_file: str | None) -> dict[str, Any]:
        """只做路径级探测，不在 V1 中直接实例化 DeepLens 对象。"""

        info = {"backend": self.backend_name, "lens_loaded": False}
        if self.deeplens_root is not None:
            info["deeplens_root"] = self.deeplens_root
        if lens_file is None:
            return info
        lens_path = Path(lens_file)
        if not lens_path.exists():
            return info
        info["lens_loaded"] = True
        info["lens_file"] = str(lens_path)
        return info


@dataclass
class CheckerboardPose:
    """棋盘格平面在虚拟世界坐标系中的位姿。"""

    rotation_deg_xyz: tuple[float, float, float]
    translation_mm_xyz: tuple[float, float, float]


@dataclass
class CheckerboardRender:
    """棋盘格渲染结果。"""

    image: torch.Tensor
    corners_px: np.ndarray
    outer_polygon_px: np.ndarray
    pose: CheckerboardPose
    metadata: dict[str, Any]


@dataclass
class GridTraceSamples:
    """均匀网格追迹结果。"""

    ideal_points: torch.Tensor
    distorted_points: torch.Tensor
    metadata: dict[str, Any]


@dataclass
class PSFTraceResult:
    """PSF 追迹结果。"""

    sample_points: torch.Tensor
    kernels: torch.Tensor
    metadata: dict[str, Any]


class StandaloneRayTracer:
    """V1 独立光线追迹模块。

    当前实现优先保持接口稳定：
    1. 先记录 `DeepLens` 目录是否存在；
    2. V1 不直接实例化重型光学对象，避免环境依赖导致框架无法运行；
    3. 当前提供“渲染、PSF、网格追迹”三类接口，便于后续整体替换为更强追迹器。
    """

    def __init__(self, optics_config: OpticsConfig) -> None:
        self.optics_config = optics_config
        self.adapter = _DeepLensAdapter()

    def _build_distortion_parameters(self, tolerance_delta: ToleranceDelta | None = None) -> dict[str, float]:
        """构造当前光学状态下的 Brown 畸变参数。

        这里返回的是“渲染真值参数”，仅服务于仿真追迹与标定数据生成；
        真正供网络使用的标定向量应由后续传统相机标定过程恢复，而不是直接从这里取值。
        """

        tolerance_delta = tolerance_delta or ToleranceDelta()
        base_strength = float(self.optics_config.distortion_scale)
        strength = base_strength + 0.05 * abs(tolerance_delta.curvature)
        return {
            "fx": float(self.optics_config.focal_length_px * (1.0 + 0.10 * strength)),
            "fy": float(self.optics_config.focal_length_px * (1.0 + 0.08 * strength)),
            "cx": float(self.optics_config.sensor_width / 2.0 + 2.0 * tolerance_delta.decenter),
            "cy": float(self.optics_config.sensor_height / 2.0 + 2.0 * tolerance_delta.tilt),
            "k1": float(-0.18 * strength),
            "k2": float(0.06 * strength),
            "p1": float(0.01 * strength + 0.01 * tolerance_delta.decenter),
            "p2": float(-0.01 * strength + 0.01 * tolerance_delta.tilt),
            "k3": float(-0.02 * strength),
            "distortion_scale": float(strength),
        }

    def _apply_brown_distortion(
        self,
        points_xy: torch.Tensor,
        distortion_parameters: dict[str, float],
    ) -> torch.Tensor:
        """对归一化坐标应用 Brown 畸变模型。"""

        x = points_xy[..., 0]
        y = points_xy[..., 1]
        r2 = x * x + y * y
        k1 = distortion_parameters["k1"]
        k2 = distortion_parameters["k2"]
        p1 = distortion_parameters["p1"]
        p2 = distortion_parameters["p2"]
        k3 = distortion_parameters["k3"]
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        distorted_x = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        distorted_y = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        return torch.stack([distorted_x, distorted_y], dim=-1)

    def _invert_brown_distortion(
        self,
        distorted_points_xy: torch.Tensor,
        distortion_parameters: dict[str, float],
        num_iterations: int = 8,
    ) -> torch.Tensor:
        """用固定点迭代近似求解 Brown 畸变的逆映射。"""

        estimate = distorted_points_xy.clone()
        for _ in range(num_iterations):
            forward_projection = self._apply_brown_distortion(estimate, distortion_parameters)
            estimate = estimate + (distorted_points_xy - forward_projection)
        return estimate

    def trace_grid(
        self,
        batch_size: int,
        height: int | None = None,
        width: int | None = None,
        tolerance_delta: ToleranceDelta | None = None,
        device: torch.device | None = None,
    ) -> RayTraceResult:
        """对理想像面网格执行几何追迹，得到畸变坐标场。"""

        height = height or self.optics_config.sensor_height
        width = width or self.optics_config.sensor_width
        ideal_grid = make_normalized_grid(
            batch_size=batch_size,
            height=height,
            width=width,
            device=device,
        )
        distortion_parameters = self._build_distortion_parameters(tolerance_delta=tolerance_delta)
        distorted_grid = self._apply_brown_distortion(ideal_grid, distortion_parameters).clamp(-1.2, 1.2)
        metadata = self.adapter.probe_lens(self.optics_config.lens_file)
        metadata.update(
            {
                "sensor_height": height,
                "sensor_width": width,
                "sensor_diagonal_mm": self.optics_config.sensor_diagonal_mm,
                "sensor_plane_z_mm": self.optics_config.sensor_plane_z_mm,
                "max_paraxial_image_height_mm": self.optics_config.max_paraxial_image_height_mm,
                "distortion_parameters": distortion_parameters,
            }
        )
        return RayTraceResult(ideal_grid=ideal_grid, distorted_grid=distorted_grid, metadata=metadata)

    def trace(self, batch_size: int, tolerance_delta: ToleranceDelta | None = None, device: torch.device | None = None) -> RayTraceResult:
        """兼容旧接口，默认追迹整个传感器平面的理想网格。"""

        return self.trace_grid(
            batch_size=batch_size,
            height=self.optics_config.sensor_height,
            width=self.optics_config.sensor_width,
            tolerance_delta=tolerance_delta,
            device=device,
        )

    def trace_uniform_grid(
        self,
        grid_rows: int,
        grid_cols: int,
        tolerance_delta: ToleranceDelta | None = None,
        device: torch.device | None = None,
    ) -> GridTraceSamples:
        """对均匀采样的网格点执行几何追迹。"""

        xs = torch.linspace(-0.95, 0.95, grid_cols, device=device)
        ys = torch.linspace(-0.95, 0.95, grid_rows, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        ideal_points = torch.stack([grid_x, grid_y], dim=-1).view(-1, 2)
        distortion_parameters = self._build_distortion_parameters(tolerance_delta=tolerance_delta)
        distorted_points = self._apply_brown_distortion(ideal_points, distortion_parameters)
        return GridTraceSamples(
            ideal_points=ideal_points,
            distorted_points=distorted_points,
            metadata={"distortion_parameters": distortion_parameters, "grid_rows": grid_rows, "grid_cols": grid_cols},
        )

    def _gaussian_kernel_from_sigma(
        self,
        sigma: torch.Tensor,
        kernel_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """根据 sigma 生成二维高斯核，用于近似点扩散函数。"""

        radius = kernel_size // 2
        coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        sigma = sigma.view(-1, 1, 1).clamp(min=0.3)
        kernel = torch.exp(-(xx * xx + yy * yy).unsqueeze(0) / (2.0 * sigma * sigma))
        return kernel / kernel.sum(dim=(-1, -2), keepdim=True)

    def trace_psf(
        self,
        sensor_points: torch.Tensor,
        kernel_size: int | None = None,
        tolerance_delta: ToleranceDelta | None = None,
        device: torch.device | None = None,
    ) -> PSFTraceResult:
        """对给定视场点估计其在成像面上的点扩散函数。"""

        if sensor_points.dim() == 1:
            sensor_points = sensor_points.unsqueeze(0)
        sensor_points = sensor_points.to(device=device, dtype=torch.float32)
        distortion_parameters = self._build_distortion_parameters(tolerance_delta=tolerance_delta)
        radius = torch.sqrt((sensor_points * sensor_points).sum(dim=-1))
        sigma = self.optics_config.psf_sigma * (1.0 + 1.5 * radius * radius + abs(distortion_parameters["k1"]))
        kernels = self._gaussian_kernel_from_sigma(
            sigma=sigma,
            kernel_size=kernel_size or self.optics_config.psf_kernel_size,
            device=sensor_points.device,
            dtype=sensor_points.dtype,
        )
        metadata = self.adapter.probe_lens(self.optics_config.lens_file)
        metadata.update({"distortion_parameters": distortion_parameters, "kernel_size": kernel_size or self.optics_config.psf_kernel_size})
        return PSFTraceResult(sample_points=sensor_points, kernels=kernels, metadata=metadata)

    def trace_sensor_plane_psf_grid(
        self,
        grid_rows: int,
        grid_cols: int,
        kernel_size: int | None = None,
        tolerance_delta: ToleranceDelta | None = None,
        device: torch.device | None = None,
    ) -> PSFTraceResult:
        """在传感器成像范围内均匀采样点，并对每个点估计 PSF。"""

        grid_samples = self.trace_uniform_grid(
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            tolerance_delta=tolerance_delta,
            device=device,
        )
        psf_trace = self.trace_psf(
            sensor_points=grid_samples.ideal_points,
            kernel_size=kernel_size,
            tolerance_delta=tolerance_delta,
            device=device,
        )
        psf_trace.metadata.update(grid_samples.metadata)
        return psf_trace

    def _rotation_matrix_from_euler(self, rotation_deg_xyz: tuple[float, float, float]) -> np.ndarray:
        """把欧拉角旋转写成右手系旋转矩阵。"""

        rx, ry, rz = np.deg2rad(rotation_deg_xyz)
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)
        rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
        rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        return rot_z @ rot_y @ rot_x

    def _project_world_points(
        self,
        world_points_mm: np.ndarray,
        pose: CheckerboardPose,
        distortion_parameters: dict[str, float],
        apply_distortion: bool = True,
    ) -> np.ndarray:
        """把世界坐标系中的平面点投影到传感器像素平面。"""

        rotation = self._rotation_matrix_from_euler(pose.rotation_deg_xyz)
        translation = np.asarray(pose.translation_mm_xyz, dtype=np.float32).reshape(1, 3)
        camera_points = world_points_mm @ rotation.T + translation
        x = camera_points[:, 0] / camera_points[:, 2]
        y = camera_points[:, 1] / camera_points[:, 2]
        normalized = np.stack([x, y], axis=-1).astype(np.float32)
        if apply_distortion:
            normalized_tensor = torch.from_numpy(normalized).float()
            projected = self._apply_brown_distortion(normalized_tensor, distortion_parameters).cpu().numpy()
        else:
            projected = normalized
        pixels_x = distortion_parameters["fx"] * projected[:, 0] + distortion_parameters["cx"]
        pixels_y = distortion_parameters["fy"] * projected[:, 1] + distortion_parameters["cy"]
        return np.stack([pixels_x, pixels_y], axis=-1).astype(np.float32)

    def _load_board_image(self, board_image_path: str | Path) -> np.ndarray:
        """读取棋盘格图像，并统一为 RGB 数组。"""

        image = Image.open(board_image_path).convert("RGB")
        return np.asarray(image)

    def _detect_board_source_corners(self, board_image: np.ndarray, cols: int, rows: int) -> np.ndarray:
        """在源棋盘格图像上检测内角点，保证渲染纹理与角点真值一致。"""

        gray = cv2.cvtColor(board_image, cv2.COLOR_RGB2GRAY)
        flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        found, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
        if not found or corners is None:
            raise RuntimeError("无法在源棋盘格图像上检测到角点，无法建立准确的渲染-真值对应关系。")
        return corners.reshape(-1, 2).astype(np.float32)

    def _distort_pixel_points(
        self,
        undistorted_pixels: np.ndarray,
        distortion_parameters: dict[str, float],
    ) -> np.ndarray:
        """把未畸变的像素坐标映射到带畸变的像素坐标。"""

        normalized_x = (undistorted_pixels[:, 0] - distortion_parameters["cx"]) / distortion_parameters["fx"]
        normalized_y = (undistorted_pixels[:, 1] - distortion_parameters["cy"]) / distortion_parameters["fy"]
        normalized = torch.from_numpy(np.stack([normalized_x, normalized_y], axis=-1).astype(np.float32))
        distorted = self._apply_brown_distortion(normalized, distortion_parameters).cpu().numpy()
        pixels_x = distortion_parameters["fx"] * distorted[:, 0] + distortion_parameters["cx"]
        pixels_y = distortion_parameters["fy"] * distorted[:, 1] + distortion_parameters["cy"]
        return np.stack([pixels_x, pixels_y], axis=-1).astype(np.float32)

    def render_checkerboard(
        self,
        board_image_path: str | Path,
        pose: CheckerboardPose,
        cols: int,
        rows: int,
        square_size_mm: float,
        tolerance_delta: ToleranceDelta | None = None,
        device: torch.device | None = None,
    ) -> CheckerboardRender:
        """在虚拟世界坐标系下渲染棋盘格平面。"""

        board_image = self._load_board_image(board_image_path)
        board_height_px, board_width_px = board_image.shape[:2]
        board_width_mm = float((cols + 1) * square_size_mm)
        board_height_mm = float((rows + 1) * square_size_mm)
        half_width_mm = board_width_mm / 2.0
        half_height_mm = board_height_mm / 2.0
        distortion_parameters = self._build_distortion_parameters(tolerance_delta=tolerance_delta)

        board_corners_world = np.array(
            [
                [-half_width_mm, -half_height_mm, 0.0],
                [half_width_mm, -half_height_mm, 0.0],
                [half_width_mm, half_height_mm, 0.0],
                [-half_width_mm, half_height_mm, 0.0],
            ],
            dtype=np.float32,
        )
        source_corners_px = np.array(
            [[0.0, 0.0], [board_width_px - 1.0, 0.0], [board_width_px - 1.0, board_height_px - 1.0], [0.0, board_height_px - 1.0]],
            dtype=np.float32,
        )
        corners_world = []
        start_x_mm = -half_width_mm + square_size_mm
        start_y_mm = -half_height_mm + square_size_mm
        for row_index in range(rows):
            for col_index in range(cols):
                corners_world.append(
                    [
                        start_x_mm + col_index * square_size_mm,
                        start_y_mm + row_index * square_size_mm,
                        0.0,
                    ]
                )
        undistorted_corners_px = self._project_world_points(
            np.asarray(corners_world, dtype=np.float32),
            pose,
            distortion_parameters,
            apply_distortion=False,
        )
        source_inner_corners_px = self._detect_board_source_corners(board_image, cols=cols, rows=rows)
        homography, _ = cv2.findHomography(source_inner_corners_px, undistorted_corners_px, method=0)
        if homography is None:
            raise RuntimeError("无法根据源棋盘格角点与目标角点估计单应矩阵。")

        canvas = np.full(
            (self.optics_config.sensor_height, self.optics_config.sensor_width, 3),
            255,
            dtype=np.uint8,
        )
        undistorted = cv2.warpPerspective(
            board_image,
            homography,
            (self.optics_config.sensor_width, self.optics_config.sensor_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        canvas = np.minimum(canvas, undistorted)
        canvas_tensor = torch.from_numpy(canvas).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        output_grid = make_normalized_grid(
            batch_size=1,
            height=self.optics_config.sensor_height,
            width=self.optics_config.sensor_width,
            device=canvas_tensor.device,
        )
        inverse_distortion_grid = self._invert_brown_distortion(output_grid, distortion_parameters).clamp(-1.2, 1.2)
        rendered = warp_image(canvas_tensor, inverse_distortion_grid)

        undistorted_outer_polygon_px = cv2.perspectiveTransform(source_corners_px.reshape(1, -1, 2), homography).reshape(-1, 2)
        outer_polygon_px = self._distort_pixel_points(undistorted_outer_polygon_px, distortion_parameters)
        corners_px = self._distort_pixel_points(undistorted_corners_px, distortion_parameters)
        metadata = self.adapter.probe_lens(self.optics_config.lens_file)
        metadata.update(
            {
                "distortion_parameters": distortion_parameters,
                "sensor_diagonal_mm": self.optics_config.sensor_diagonal_mm,
                "sensor_plane_z_mm": self.optics_config.sensor_plane_z_mm,
                "max_paraxial_image_height_mm": self.optics_config.max_paraxial_image_height_mm,
                "board_size_mm": [board_width_mm, board_height_mm],
                "pose": {
                    "rotation_deg_xyz": list(pose.rotation_deg_xyz),
                    "translation_mm_xyz": list(pose.translation_mm_xyz),
                },
            }
        )
        return CheckerboardRender(
            image=rendered,
            corners_px=corners_px,
            outer_polygon_px=outer_polygon_px,
            pose=pose,
            metadata=metadata,
        )

    def build_default_checkerboard_poses(self, num_views: int, board_distance_mm: float) -> list[CheckerboardPose]:
        """构造一组可用于标定的默认多视角棋盘格位姿。"""

        poses = []
        for view_index in range(num_views):
            shift_x = ((view_index % 3) - 1) * 30.0
            shift_y = ((view_index // 3) - 0.5) * 24.0
            rot_x = -6.0 + 3.0 * (view_index % 3)
            rot_y = -5.0 + 2.5 * ((view_index + 1) % 4)
            rot_z = -3.0 + 1.5 * view_index
            poses.append(
                CheckerboardPose(
                    rotation_deg_xyz=(rot_x, rot_y, rot_z),
                    translation_mm_xyz=(shift_x, shift_y, board_distance_mm + 20.0 * view_index),
                )
            )
        return poses
