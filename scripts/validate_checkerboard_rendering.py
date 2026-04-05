from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tolerance_aware_neurolens_v1 import CheckerboardPose, ExperimentConfig, StandaloneRayTracer


def _tensor_to_uint8_rgb(image_tensor) -> np.ndarray:
    """把张量格式图像转换为便于保存的 RGB 数组。"""

    image = image_tensor.squeeze(0).detach().cpu().permute(1, 2, 0).numpy()
    image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return image


def _detect_corners(render_rgb: np.ndarray, cols: int, rows: int) -> tuple[bool, np.ndarray | None]:
    """使用 OpenCV 进行棋盘格角点检测。"""

    gray = cv2.cvtColor(render_rgb, cv2.COLOR_RGB2GRAY)
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
    if not found or corners is None:
        return False, None
    return True, corners.reshape(-1, 2).astype(np.float32)


def _draw_overlay(
    render_rgb: np.ndarray,
    polygon_px: np.ndarray,
    ground_truth_corners_px: np.ndarray,
    detected_corners_px: np.ndarray | None,
) -> np.ndarray:
    """在渲染图上叠加棋盘格边界、真值角点和检测角点。"""

    overlay = render_rgb.copy()
    polygon_int = np.round(polygon_px).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(overlay, [polygon_int], isClosed=True, color=(255, 0, 0), thickness=2)
    for corner in np.round(ground_truth_corners_px).astype(np.int32):
        cv2.circle(overlay, tuple(corner.tolist()), 3, (0, 255, 0), thickness=1)
    if detected_corners_px is not None:
        for corner in np.round(detected_corners_px).astype(np.int32):
            cv2.circle(overlay, tuple(corner.tolist()), 2, (255, 255, 0), thickness=-1)
    return overlay


def _build_target_centers(sensor_width: int, sensor_height: int) -> list[tuple[str, tuple[float, float]]]:
    """构造覆盖中心、角落、边缘以及中间区域的目标成像位置。"""

    targets_ratio = [
        ("左上角", (0.28, 0.28)),
        ("上边缘偏左", (0.40, 0.26)),
        ("上边缘中心", (0.50, 0.26)),
        ("上边缘偏右", (0.60, 0.26)),
        ("右上角", (0.72, 0.28)),
        ("左边缘偏上", (0.26, 0.40)),
        ("中心偏左上", (0.40, 0.40)),
        ("中心上方", (0.50, 0.40)),
        ("中心偏右上", (0.60, 0.40)),
        ("右边缘偏上", (0.74, 0.40)),
        ("左边缘中心", (0.26, 0.50)),
        ("中心偏左", (0.40, 0.50)),
        ("图像中心", (0.50, 0.50)),
        ("中心偏右", (0.60, 0.50)),
        ("右边缘中心", (0.74, 0.50)),
        ("左边缘偏下", (0.26, 0.60)),
        ("中心偏左下", (0.40, 0.60)),
        ("中心下方", (0.50, 0.60)),
        ("中心偏右下", (0.60, 0.60)),
        ("右边缘偏下", (0.74, 0.60)),
        ("左下角", (0.28, 0.72)),
        ("下边缘偏左", (0.40, 0.74)),
        ("下边缘中心", (0.50, 0.74)),
        ("下边缘偏右", (0.60, 0.74)),
        ("右下角", (0.72, 0.72)),
    ]
    return [(name, (x_ratio * sensor_width, y_ratio * sensor_height)) for name, (x_ratio, y_ratio) in targets_ratio]


def _build_sampling_designs(sensor_width: int, sensor_height: int) -> list[dict[str, Any]]:
    """按位置、距离、倾斜三个维度构造分层抽样设计。"""

    def sample(
        name: str,
        position_category: str,
        center_ratio: tuple[float, float],
        distance_category: str,
        distance_mm: float,
        tilt_category: str,
        rotation_deg_xyz: tuple[float, float, float],
    ) -> dict[str, Any]:
        return {
            "名称": name,
            "位置类别": position_category,
            "目标中心比例": [center_ratio[0], center_ratio[1]],
            "目标中心_px": [center_ratio[0] * sensor_width, center_ratio[1] * sensor_height],
            "距离类别": distance_category,
            "距离_mm": distance_mm,
            "倾斜类别": tilt_category,
            "旋转角_度_xyz": [rotation_deg_xyz[0], rotation_deg_xyz[1], rotation_deg_xyz[2]],
        }

    return [
        sample("图像中心-近距-强俯仰", "图像中心", (0.50, 0.50), "近距", 1120.0, "强俯仰", (30.0, 0.0, 8.0)),
        sample("上边缘-中距-强俯仰", "上边缘", (0.50, 0.28), "中距", 1260.0, "强俯仰", (-28.0, 0.0, -10.0)),
        sample("下边缘-中距-强俯仰", "下边缘", (0.50, 0.72), "中距", 1260.0, "强俯仰", (28.0, 0.0, 10.0)),
        sample("左边缘-中距-强侧倾", "左边缘", (0.28, 0.50), "中距", 1260.0, "强侧倾", (0.0, 28.0, 8.0)),
        sample("右边缘-中距-强侧倾", "右边缘", (0.72, 0.50), "中距", 1260.0, "强侧倾", (0.0, -28.0, -8.0)),
        sample("左上角-远距-混合倾斜", "左上角", (0.34, 0.34), "远距", 1420.0, "混合倾斜", (24.0, 18.0, -12.0)),
        sample("右上角-远距-混合倾斜", "右上角", (0.66, 0.34), "远距", 1420.0, "混合倾斜", (24.0, -18.0, 12.0)),
        sample("左下角-远距-混合倾斜", "左下角", (0.34, 0.66), "远距", 1420.0, "混合倾斜", (-24.0, 18.0, 12.0)),
        sample("右下角-远距-混合倾斜", "右下角", (0.66, 0.66), "远距", 1420.0, "混合倾斜", (-24.0, -18.0, -12.0)),
        sample("中心偏左上-近距-混合倾斜", "中心偏左上", (0.40, 0.38), "近距", 1180.0, "混合倾斜", (18.0, 24.0, -6.0)),
        sample("中心偏右上-近距-混合倾斜", "中心偏右上", (0.60, 0.38), "近距", 1180.0, "混合倾斜", (18.0, -24.0, 6.0)),
        sample("中心偏左下-近距-混合倾斜", "中心偏左下", (0.40, 0.62), "近距", 1180.0, "混合倾斜", (-18.0, 24.0, 6.0)),
        sample("中心偏右下-近距-混合倾斜", "中心偏右下", (0.60, 0.62), "近距", 1180.0, "混合倾斜", (-18.0, -24.0, -6.0)),
        sample("左上过渡区-中距-强混合倾斜", "左上过渡区", (0.32, 0.26), "中距", 1300.0, "强混合倾斜", (32.0, 12.0, -8.0)),
        sample("右上过渡区-中距-强混合倾斜", "右上过渡区", (0.68, 0.26), "中距", 1300.0, "强混合倾斜", (32.0, -12.0, 8.0)),
        sample("左下过渡区-中距-强混合倾斜", "左下过渡区", (0.32, 0.74), "中距", 1300.0, "强混合倾斜", (-32.0, 12.0, 8.0)),
        sample("右下过渡区-中距-强混合倾斜", "右下过渡区", (0.68, 0.74), "中距", 1300.0, "强混合倾斜", (-32.0, -12.0, -8.0)),
        sample("左上边缘游走-远距-强侧倾", "左上边缘", (0.26, 0.36), "远距", 1400.0, "强侧倾", (15.0, 30.0, 10.0)),
        sample("右上边缘游走-远距-强侧倾", "右上边缘", (0.74, 0.36), "远距", 1400.0, "强侧倾", (15.0, -30.0, -10.0)),
        sample("左下边缘游走-远距-强侧倾", "左下边缘", (0.26, 0.64), "远距", 1400.0, "强侧倾", (-15.0, 30.0, -10.0)),
        sample("右下边缘游走-远距-强侧倾", "右下边缘", (0.74, 0.64), "远距", 1400.0, "强侧倾", (-15.0, -30.0, 10.0)),
        sample("图像中心-远距-混合倾斜", "图像中心", (0.50, 0.50), "远距", 1450.0, "混合倾斜", (20.0, -20.0, 14.0)),
    ]


def _build_pose_for_target(
    ray_tracer: StandaloneRayTracer,
    target_center_px: tuple[float, float],
    rotation_deg_xyz: tuple[float, float, float],
    board_distance_mm: float,
) -> CheckerboardPose:
    """根据目标成像中心位置构造棋盘格位姿。"""

    distortion_parameters = ray_tracer._build_distortion_parameters()
    target_u, target_v = target_center_px
    tx = (target_u - distortion_parameters["cx"]) * board_distance_mm / distortion_parameters["fx"]
    ty = (target_v - distortion_parameters["cy"]) * board_distance_mm / distortion_parameters["fy"]
    pose = CheckerboardPose(
        rotation_deg_xyz=rotation_deg_xyz,
        translation_mm_xyz=(float(tx), float(ty), float(board_distance_mm)),
    )
    for _ in range(2):
        projected_center = ray_tracer._project_world_points(
            world_points_mm=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            pose=pose,
            distortion_parameters=distortion_parameters,
        )[0]
        tx += (target_u - projected_center[0]) * board_distance_mm / distortion_parameters["fx"]
        ty += (target_v - projected_center[1]) * board_distance_mm / distortion_parameters["fy"]
        pose = CheckerboardPose(
            rotation_deg_xyz=rotation_deg_xyz,
            translation_mm_xyz=(float(tx), float(ty), float(board_distance_mm)),
        )
    return pose


def _corner_alignment_error(
    ground_truth_corners_px: np.ndarray,
    detected_corners_px: np.ndarray | None,
    cols: int,
    rows: int,
) -> tuple[float | None, float | None]:
    """计算检测角点与真值角点的匹配误差。"""

    if detected_corners_px is None:
        return None, None
    gt_grid = ground_truth_corners_px.reshape(rows, cols, 2)
    candidate_orders = [
        gt_grid,
        gt_grid[:, ::-1, :],
        gt_grid[::-1, :, :],
        gt_grid[::-1, ::-1, :],
    ]
    candidate_errors = []
    for candidate in candidate_orders:
        candidate_flat = candidate.reshape(-1, 2)
        candidate_errors.append(np.linalg.norm(detected_corners_px - candidate_flat, axis=1))
    detection_error = min(candidate_errors, key=lambda item: float(np.mean(item)))
    return float(np.mean(detection_error)), float(np.max(detection_error))


def _render_is_acceptable(
    polygon_px: np.ndarray,
    ground_truth_corners_px: np.ndarray,
    detected_corners_px: np.ndarray | None,
    cols: int,
    rows: int,
    sensor_width: int,
    sensor_height: int,
) -> tuple[bool, dict[str, float | bool | None]]:
    """判断单个候选姿态是否满足无遮挡、尺寸和角点检测要求。"""

    margin_px = 4.0
    width_ratio = (float(np.max(polygon_px[:, 0])) - float(np.min(polygon_px[:, 0]))) / float(sensor_width)
    height_ratio = (float(np.max(polygon_px[:, 1])) - float(np.min(polygon_px[:, 1]))) / float(sensor_height)
    corners_inside = bool(
        np.all(ground_truth_corners_px[:, 0] >= margin_px)
        and np.all(ground_truth_corners_px[:, 0] <= sensor_width - 1.0 - margin_px)
        and np.all(ground_truth_corners_px[:, 1] >= margin_px)
        and np.all(ground_truth_corners_px[:, 1] <= sensor_height - 1.0 - margin_px)
    )
    polygon_inside = bool(
        np.all(polygon_px[:, 0] >= margin_px)
        and np.all(polygon_px[:, 0] <= sensor_width - 1.0 - margin_px)
        and np.all(polygon_px[:, 1] >= margin_px)
        and np.all(polygon_px[:, 1] <= sensor_height - 1.0 - margin_px)
    )
    detection_mean_error, detection_max_error = _corner_alignment_error(
        ground_truth_corners_px=ground_truth_corners_px,
        detected_corners_px=detected_corners_px,
        cols=cols,
        rows=rows,
    )
    detection_ok = bool(
        detected_corners_px is not None
        and detection_mean_error is not None
        and detection_max_error is not None
        and detection_mean_error <= 8.0
        and detection_max_error <= 20.0
    )
    is_valid = bool(
        corners_inside
        and polygon_inside
        and width_ratio >= 1.0 / 3.0
        and height_ratio >= 1.0 / 3.0
        and detection_ok
    )
    return is_valid, {
        "corners_inside": corners_inside,
        "polygon_inside": polygon_inside,
        "width_ratio": width_ratio,
        "height_ratio": height_ratio,
        "detection_mean_error": detection_mean_error,
        "detection_max_error": detection_max_error,
    }


def _select_feasible_render(
    ray_tracer: StandaloneRayTracer,
    config: ExperimentConfig,
    design: dict[str, Any],
) -> dict[str, Any]:
    """围绕设计目标搜索一个满足完整成像约束的实际姿态。"""

    image_center = np.array([config.optics.sensor_width / 2.0, config.optics.sensor_height / 2.0], dtype=np.float32)
    target_center = np.asarray(design["目标中心_px"], dtype=np.float32)
    base_rotation = np.asarray(design["旋转角_度_xyz"], dtype=np.float32)
    best_candidate: dict[str, Any] | None = None
    best_score = float("inf")
    for center_pull in [1.0, 0.96, 0.92, 0.88, 0.84]:
        adjusted_center = image_center + center_pull * (target_center - image_center)
        for distance_scale in [1.0, 1.06, 1.12, 0.96]:
            distance_mm = float(design["距离_mm"]) * distance_scale
            for tilt_scale in [1.0, 0.92, 0.84]:
                rotation_deg_xyz = tuple((base_rotation * tilt_scale).tolist())
                pose = _build_pose_for_target(
                    ray_tracer=ray_tracer,
                    target_center_px=(float(adjusted_center[0]), float(adjusted_center[1])),
                    rotation_deg_xyz=rotation_deg_xyz,
                    board_distance_mm=distance_mm,
                )
                render = ray_tracer.render_checkerboard(
                    board_image_path=config.calibration.checkerboard_path,
                    pose=pose,
                    cols=config.calibration.cols,
                    rows=config.calibration.rows,
                    square_size_mm=config.calibration.square_size_mm,
                )
                render_rgb = _tensor_to_uint8_rgb(render.image)
                found, detected_corners_px = _detect_corners(render_rgb, config.calibration.cols, config.calibration.rows)
                is_valid, metrics = _render_is_acceptable(
                    polygon_px=render.outer_polygon_px,
                    ground_truth_corners_px=render.corners_px,
                    detected_corners_px=detected_corners_px,
                    cols=config.calibration.cols,
                    rows=config.calibration.rows,
                    sensor_width=config.optics.sensor_width,
                    sensor_height=config.optics.sensor_height,
                )
                score = (
                    2000.0 * max(0.0, 1.0 / 3.0 - float(metrics["width_ratio"]))
                    + 2000.0 * max(0.0, 1.0 / 3.0 - float(metrics["height_ratio"]))
                    + (0.0 if bool(metrics["corners_inside"]) else 500.0)
                    + (0.0 if bool(metrics["polygon_inside"]) else 500.0)
                    + (0.0 if found else 500.0)
                    + float(metrics["detection_mean_error"] or 100.0)
                )
                candidate = {
                    "pose": pose,
                    "render": render,
                    "render_rgb": render_rgb,
                    "detected_corners_px": detected_corners_px,
                    "design": design,
                    "actual_target_center_px": [float(adjusted_center[0]), float(adjusted_center[1])],
                    "actual_distance_mm": distance_mm,
                    "actual_rotation_deg_xyz": [float(value) for value in rotation_deg_xyz],
                    "search_center_pull": float(center_pull),
                    "search_distance_scale": float(distance_scale),
                    "search_tilt_scale": float(tilt_scale),
                    "metrics": metrics,
                }
                if is_valid:
                    return candidate
                if score < best_score:
                    best_score = score
                    best_candidate = candidate
    if best_candidate is None:
        raise RuntimeError(f"无法为设计样本 {design['名称']} 找到可用姿态。")
    raise RuntimeError(
        f"设计样本 {design['名称']} 未能满足完整成像约束；最佳候选的宽高占比为 "
        f"{best_candidate['metrics']['width_ratio']:.3f}/{best_candidate['metrics']['height_ratio']:.3f}。"
    )


def _build_view_summary(
    output_dir: Path,
    view_index: int,
    target_name: str,
    render_rgb: np.ndarray,
    overlay_rgb: np.ndarray,
    polygon_px: np.ndarray,
    ground_truth_corners_px: np.ndarray,
    detected_corners_px: np.ndarray | None,
    pose,
    cols: int,
    rows: int,
    sensor_width: int,
    sensor_height: int,
) -> dict:
    """生成单视图渲染的统计说明。"""

    render_path = output_dir / f"view_{view_index:02d}.png"
    overlay_path = output_dir / f"view_{view_index:02d}_overlay.png"
    Image.fromarray(render_rgb).save(render_path)
    Image.fromarray(overlay_rgb).save(overlay_path)

    bbox_x_min = float(np.min(polygon_px[:, 0]))
    bbox_x_max = float(np.max(polygon_px[:, 0]))
    bbox_y_min = float(np.min(polygon_px[:, 1]))
    bbox_y_max = float(np.max(polygon_px[:, 1]))
    bbox_width = max(0.0, bbox_x_max - bbox_x_min)
    bbox_height = max(0.0, bbox_y_max - bbox_y_min)
    width_ratio = bbox_width / float(sensor_width)
    height_ratio = bbox_height / float(sensor_height)
    area_ratio = float(cv2.contourArea(polygon_px.astype(np.float32))) / float(sensor_width * sensor_height)
    all_gt_inside = bool(
        np.all(ground_truth_corners_px[:, 0] >= 0.0)
        and np.all(ground_truth_corners_px[:, 0] <= sensor_width - 1.0)
        and np.all(ground_truth_corners_px[:, 1] >= 0.0)
        and np.all(ground_truth_corners_px[:, 1] <= sensor_height - 1.0)
    )
    detection_found = detected_corners_px is not None
    if detection_found:
        detection_mean_error, detection_max_error = _corner_alignment_error(
            ground_truth_corners_px=ground_truth_corners_px,
            detected_corners_px=detected_corners_px,
            cols=cols,
            rows=rows,
        )
    else:
        detection_mean_error = None
        detection_max_error = None

    return {
        "视图编号": view_index,
        "目标分布区域": target_name,
        "渲染图像": str(render_path),
        "叠加检查图像": str(overlay_path),
        "姿态参数": {
            "旋转角_度_xyz": list(pose.rotation_deg_xyz),
            "平移_mm_xyz": list(pose.translation_mm_xyz),
        },
        "成像范围统计": {
            "外接框宽度占传感器宽度比例": width_ratio,
            "外接框高度占传感器高度比例": height_ratio,
            "多边形面积占传感器面积比例": area_ratio,
            "是否满足宽高均大于三分之一": bool(width_ratio >= 1.0 / 3.0 and height_ratio >= 1.0 / 3.0),
        },
        "角点检测结果": {
            "是否成功检测": detection_found,
            "真值角点是否全部在成像范围内": all_gt_inside,
            "检测角点数量": 0 if detected_corners_px is None else int(detected_corners_px.shape[0]),
            "检测平均误差_px": detection_mean_error,
            "检测最大误差_px": detection_max_error,
        },
        "备注": "叠加图中蓝色多边形为棋盘格外边界，绿色空心点为真值角点，黄色实心点为OpenCV检测角点。",
    }


def main() -> None:
    """执行多视图棋盘格渲染验证，并把结果写入 result 目录。"""

    config = ExperimentConfig()
    config.optics.lens_file = "v:/PythonProject/ComputingImaging/DeepLens/datasets/lenses/camera/ef35mm_f2.0.json"
    config.calibration.square_size_mm = 60.0
    config.calibration.board_distance_mm = 1200.0
    sampling_designs = _build_sampling_designs(config.optics.sensor_width, config.optics.sensor_height)
    config.calibration.num_views = len(sampling_designs)

    result_dir = ROOT / "result"
    image_dir = result_dir / "image"
    image_dir.mkdir(parents=True, exist_ok=True)

    ray_tracer = StandaloneRayTracer(config.optics)
    view_summaries = []
    for view_index, design in enumerate(sampling_designs, start=1):
        candidate = _select_feasible_render(ray_tracer=ray_tracer, config=config, design=design)
        render = candidate["render"]
        render_rgb = candidate["render_rgb"]
        detected_corners_px = candidate["detected_corners_px"]
        found = detected_corners_px is not None
        overlay_rgb = _draw_overlay(render_rgb, render.outer_polygon_px, render.corners_px, detected_corners_px)
        view_summary = _build_view_summary(
            output_dir=image_dir,
            view_index=view_index,
            target_name=design["位置类别"],
            render_rgb=render_rgb,
            overlay_rgb=overlay_rgb,
            polygon_px=render.outer_polygon_px,
            ground_truth_corners_px=render.corners_px,
            detected_corners_px=detected_corners_px,
            pose=render.pose,
            cols=config.calibration.cols,
            rows=config.calibration.rows,
            sensor_width=config.optics.sensor_width,
            sensor_height=config.optics.sensor_height,
        )
        view_summary["设计名称"] = design["名称"]
        view_summary["设计分类"] = {
            "位置类别": design["位置类别"],
            "距离类别": design["距离类别"],
            "倾斜类别": design["倾斜类别"],
        }
        view_summary["设计目标中心_px"] = [float(value) for value in design["目标中心_px"]]
        view_summary["实际目标中心_px"] = candidate["actual_target_center_px"]
        view_summary["设计距离_mm"] = float(design["距离_mm"])
        view_summary["实际距离_mm"] = float(candidate["actual_distance_mm"])
        view_summary["设计旋转角_度_xyz"] = [float(value) for value in design["旋转角_度_xyz"]]
        view_summary["实际旋转角_度_xyz"] = candidate["actual_rotation_deg_xyz"]
        view_summary["搜索缩放参数"] = {
            "目标中心回拉系数": candidate["search_center_pull"],
            "距离缩放系数": candidate["search_distance_scale"],
            "倾斜缩放系数": candidate["search_tilt_scale"],
        }
        view_summary["检测方法"] = "cv2.findChessboardCornersSB"
        view_summary["检测是否成功"] = found
        view_summary["后端信息"] = render.metadata.get("backend")
        view_summary["镜头文件"] = render.metadata.get("lens_file", config.optics.lens_file)
        view_summaries.append(view_summary)

    passed_views = sum(1 for item in view_summaries if item["成像范围统计"]["是否满足宽高均大于三分之一"])
    detected_views = sum(1 for item in view_summaries if item["角点检测结果"]["是否成功检测"])
    validation_payload = {
        "任务名称": "棋盘格多视图渲染完整性验证",
        "任务目标": "验证 StandaloneRayTracer 是否能基于 ef35 镜头配置，按照位置、距离、倾斜三类分层抽样策略生成覆盖中心、角落和边缘区域的多角度棋盘格渲染结果，并保证棋盘格完整位于传感器范围内。",
        "标定板摆放设计": {
            "核心原则": [
                "姿态多样性优先：摒弃单一正面对拍，必须同时覆盖俯仰、侧倾和混合倾斜。",
                "视场覆盖率优先：标定板要在中心、四角、上下左右边缘以及过渡区域游走。",
                "尺度多样性优先：同时采集近距、中距、远距样本，形成尺度约束。",
                "物理完整性优先：所有视图都要求棋盘格完整落在图像边界内，禁止截断角点。",
            ],
            "位置抽样类别": [
                "图像中心",
                "四角区域",
                "上下左右边缘",
                "中心附近过渡区",
                "角落与边缘之间的游走区",
            ],
            "距离抽样类别": {
                "近距": "约 1120–1180 mm，用于获得更大的成像尺度和高角点密度。",
                "中距": "约 1260–1300 mm，用于平衡完整成像与透视形变。",
                "远距": "约 1400–1450 mm，用于提供更稳定的全局尺度约束。",
            },
            "倾斜抽样类别": {
                "强俯仰": "主要沿 x 轴倾斜，角度约 28°–32°。",
                "强侧倾": "主要沿 y 轴倾斜，角度约 28°–30°。",
                "混合倾斜": "同时包含俯仰和侧倾，主倾角约 18°–24°。",
                "强混合倾斜": "同时包含较大俯仰和中等侧倾，主倾角约 32°。",
            },
            "抽样策略": "先按设计表给出目标中心、目标距离和目标倾斜，再通过轻度回拉目标位置、缩放距离和缩放倾斜角的搜索过程，筛选出既满足覆盖要求又保证棋盘格完整不出界的最终姿态。",
            "设计视图数": len(sampling_designs),
        },
        "镜头设定": {
            "镜头文件": config.optics.lens_file,
            "备注": "第一版验证仅使用镜头设计文件，尚未接入更复杂的真实传感器模型。",
        },
        "传感器设定": {
            "分辨率_px": [config.optics.sensor_width, config.optics.sensor_height],
            "像素尺寸_um": config.optics.sensor_pixel_size_um,
            "等效焦距_px": config.optics.focal_length_px,
            "传感器斜对角线_mm": config.optics.sensor_diagonal_mm,
            "最大近轴像高_mm": config.optics.max_paraxial_image_height_mm,
            "传感器焦平面位置_mm": config.optics.sensor_plane_z_mm,
            "备注": "当前把传感器放在镜头焦平面附近，斜对角线与最大近轴像高对应的像面范围保持一致；同时仍未接入独立传感器 ISP 模型。",
        },
        "场景设定": {
            "世界坐标系说明": "棋盘格平面放置在世界坐标系 z=0 平面，通过位姿参数映射到相机坐标系后投影到传感器平面。",
            "光照设定": "当前采用理想均匀照明，不模拟阴影、自遮挡与多次反弹。",
            "工作空间说明": "渲染目标是平面棋盘格，因此仅考虑单次几何投影与畸变映射。",
        },
        "棋盘格设定": {
            "图像文件": config.calibration.checkerboard_path,
            "内角点_cols": config.calibration.cols,
            "内角点_rows": config.calibration.rows,
            "单格尺寸_mm": config.calibration.square_size_mm,
            "棋盘格总宽度_mm": (config.calibration.cols + 1) * config.calibration.square_size_mm,
            "棋盘格总高度_mm": (config.calibration.rows + 1) * config.calibration.square_size_mm,
            "相机到棋盘格初始距离_mm": config.calibration.board_distance_mm,
            "备注": "为了同时覆盖中心、角落和边缘区域，并保证角点检测稳定，这里采用 60 mm 单格尺寸和约 1200 mm 的工作距离，使棋盘格在像面上既大于三分之一，又尽量完整落在传感器范围内。",
        },
        "完整性检查": {
            "渲染视图数量": len(view_summaries),
            "满足宽高均大于三分之一的视图数量": passed_views,
            "角点检测成功视图数量": detected_views,
            "是否全部通过": bool(passed_views == len(view_summaries) and detected_views == len(view_summaries)),
            "角点检测是否全部通过": bool(detected_views == len(view_summaries)),
            "是否全部完整落在传感器范围内": bool(
                all(item["角点检测结果"]["真值角点是否全部在成像范围内"] for item in view_summaries)
                and all(
                    item["成像范围统计"]["外接框宽度占传感器宽度比例"] > 0.0
                    and item["成像范围统计"]["外接框高度占传感器高度比例"] > 0.0
                    for item in view_summaries
                )
            ),
            "备注": "完整性判断既要求棋盘格尺寸足够大，也要求角点检测成功、姿态多样且完整落在图像边界之内。",
        },
        "目标分布策略": [design["名称"] for design in sampling_designs],
        "视图结果": view_summaries,
    }

    summary_path = result_dir / "checkerboard_render_validation.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(validation_payload, file, ensure_ascii=False, indent=2)

    print("=== 棋盘格渲染验证完成 ===")
    print(f"渲染结果目录: {image_dir}")
    print(f"说明 JSON: {summary_path}")
    print(f"满足三分之一尺寸要求的视图数: {passed_views}/{len(view_summaries)}")
    print(f"角点检测成功视图数: {detected_views}/{len(view_summaries)}")


if __name__ == "__main__":
    main()
