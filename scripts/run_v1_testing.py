from __future__ import annotations

import argparse
import cv2
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
# 这里关闭 dynamo，避免当前环境下加载模型时触发额外编译链问题。
os.environ.setdefault("TORCH_DISABLE_DYNAMO", "1")
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
# 将本地源码加入搜索路径，保证脚本可以直接导入工程模块。
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tolerance_aware_neurolens_v1 import ExperimentConfig, ToleranceAwareNeuroLensV1
from tolerance_aware_neurolens_v1.common.grid import warp_image


@dataclass
class TestingScriptConfig:
    """测试脚本运行参数。"""

    input_dir: str = "v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/resource/DistortionBlur_test"
    output_dir: str = "v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/testing"
    validation_json: str = "v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/checkerboard_render_validation.json"
    calibration_image_dir: str = "v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/image"
    checkpoint: str | None = None
    batch_size: int = 1
    num_workers: int = 0
    device: str = "auto"


class DistortionBlurDataset(Dataset):
    """加载测试集中的畸变模糊图像。"""

    def __init__(self, input_dir: str | Path) -> None:
        self.input_dir = Path(input_dir)
        self.image_paths = sorted(self.input_dir.glob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(f"测试集目录中没有 PNG 图像：{self.input_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            # 测试集已经是 1024×1024 的畸变模糊 RGB 图像，因此这里不再做裁剪或缩放。
            rgb_image = image.convert("RGB")
            image_array = np.asarray(rgb_image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        return {
            "image": image_tensor,
            "name": image_path.stem.replace("_blurred", ""),
            "path": str(image_path),
        }


def _collate_batch(batch: list[dict[str, torch.Tensor | str]]) -> dict[str, torch.Tensor | list[str]]:
    """把测试样本整理成批次。"""

    images = torch.stack([item["image"] for item in batch], dim=0)
    names = [str(item["name"]) for item in batch]
    paths = [str(item["path"]) for item in batch]
    return {"image": images, "name": names, "path": paths}


def _resolve_device(device_name: str) -> torch.device:
    """解析测试设备。"""

    if device_name != "auto":
        return torch.device(device_name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _find_default_checkpoint() -> str:
    """自动选择最新的 `model_final.pt` 作为默认测试权重。"""

    checkpoint_paths = sorted(
        (ROOT / "result" / "training_runs").glob("**/checkpoints/model_final.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not checkpoint_paths:
        raise FileNotFoundError("未找到可用的 model_final.pt，请先完成训练。")
    return str(checkpoint_paths[0])


def _load_checkpoint(checkpoint_path: str | Path, device: torch.device) -> dict:
    """加载测试所需的模型权重与上下文信息。"""

    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"未找到模型权重：{checkpoint_file}")
    return torch.load(checkpoint_file, map_location=device)


def _load_compatible_model_state(model: torch.nn.Module, checkpoint_state_dict: dict[str, torch.Tensor]) -> dict[str, object]:
    """仅加载与当前模型结构兼容的权重，跳过形状不一致的参数。"""

    model_state_dict = model.state_dict()
    compatible_state_dict: dict[str, torch.Tensor] = {}
    skipped_incompatible: list[dict[str, object]] = []
    unexpected_keys: list[str] = []
    for key, value in checkpoint_state_dict.items():
        if key not in model_state_dict:
            unexpected_keys.append(key)
            continue
        if tuple(model_state_dict[key].shape) != tuple(value.shape):
            skipped_incompatible.append(
                {
                    "key": key,
                    "checkpoint_shape": list(value.shape),
                    "model_shape": list(model_state_dict[key].shape),
                }
            )
            continue
        compatible_state_dict[key] = value
    load_result = model.load_state_dict(compatible_state_dict, strict=False)
    return {
        "missing_keys": list(load_result.missing_keys),
        "unexpected_keys": list(load_result.unexpected_keys) + unexpected_keys,
        "skipped_incompatible": skipped_incompatible,
    }


def _make_output_directories(output_dir: str | Path) -> dict[str, Path]:
    """构建测试输出目录。

    为了便于核对输入、去模糊结果、去畸变结果和几何场，
    这里按固定编号前缀创建结果目录。
    """

    root_dir = Path(output_dir)
    directories = {
        "root": root_dir,
        "inputs": root_dir / "result_000_input_blurred",
        "deblurred": root_dir / "result_001_deblurred_images",
        "restored": root_dir / "result_002_restored_images",
        "geometry": root_dir / "result_003_geometry",
        "metadata": root_dir / "result_004_metadata",
    }
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    return directories


def _save_tensor_image(image_tensor: torch.Tensor, output_path: Path) -> None:
    """把张量保存为 PNG 图像。"""

    image = image_tensor.detach().cpu().clamp(0.0, 1.0)
    image = image.permute(1, 2, 0).numpy()
    image_uint8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(image_uint8).save(output_path)


def _recompute_calibration_from_saved_checkerboards(
    validation_json: str | Path,
    calibration_image_dir: str | Path,
) -> tuple[torch.Tensor, dict]:
    """从保存好的标定板图像重新执行传统相机标定。

    这里显式不用 checkpoint 中缓存的 calibration_vector。
    这样做的原因是：
    1. 真实部署时，测试阶段面对的是新的实拍标定板数据；
    2. 当前虽然暂时用仿真标定板代替，但工程接口必须保持“重新标定 -> 重新得到状态编码输入”的语义；
    3. 这样训练与测试在方法学上才能真正一致。
    """

    validation_path = Path(validation_json)
    calibration_dir = Path(calibration_image_dir)
    if not validation_path.exists():
        raise FileNotFoundError(f"未找到标定说明 JSON：{validation_path}")
    if not calibration_dir.exists():
        raise FileNotFoundError(f"未找到标定图像目录：{calibration_dir}")
    validation_payload = json.loads(validation_path.read_text(encoding="utf-8"))
    checkerboard_config = validation_payload["棋盘格设定"]
    cols = int(checkerboard_config["内角点_cols"])
    rows = int(checkerboard_config["内角点_rows"])
    square_size_mm = float(checkerboard_config["单格尺寸_mm"])

    object_template = np.zeros((rows * cols, 3), dtype=np.float32)
    grid_x, grid_y = np.meshgrid(np.arange(cols), np.arange(rows), indexing="xy")
    object_template[:, 0] = grid_x.reshape(-1) * square_size_mm
    object_template[:, 1] = grid_y.reshape(-1) * square_size_mm

    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    used_images: list[str] = []
    image_size: tuple[int, int] | None = None
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY

    for record in validation_payload["视图结果"]:
        recorded_image_path = Path(record["渲染图像"])
        candidate_path = calibration_dir / recorded_image_path.name
        image_path = candidate_path if candidate_path.exists() else recorded_image_path
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            continue
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
        if not found or corners is None:
            continue
        object_points.append(object_template.copy())
        image_points.append(corners.reshape(-1, 2).astype(np.float32))
        used_images.append(str(image_path))
        image_size = (gray.shape[1], gray.shape[0])

    if image_size is None or len(image_points) < 3:
        raise RuntimeError("测试阶段重新标定失败：有效棋盘格视图数量不足。")

    rms_error, intrinsic, distortion, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )
    distortion = distortion.reshape(-1)
    calib_vector = torch.tensor(
        [
            float(intrinsic[0, 0]),
            float(intrinsic[1, 1]),
            float(intrinsic[0, 2]),
            float(intrinsic[1, 2]),
            float(distortion[0]) if distortion.size > 0 else 0.0,
            float(distortion[1]) if distortion.size > 1 else 0.0,
            float(distortion[2]) if distortion.size > 2 else 0.0,
            float(distortion[3]) if distortion.size > 3 else 0.0,
            float(distortion[4]) if distortion.size > 4 else 0.0,
        ],
        dtype=torch.float32,
    )
    metadata = {
        "rms_error": float(rms_error),
        "num_views": len(image_points),
        "intrinsic": intrinsic.tolist(),
        "distortion": distortion.tolist(),
        "image_size": list(image_size),
        "used_images": used_images,
        "rvecs": [rvec.reshape(-1).tolist() for rvec in rvecs],
        "tvecs": [tvec.reshape(-1).tolist() for tvec in tvecs],
        "validation_json": str(validation_path),
        "calibration_image_dir": str(calibration_dir),
    }
    return calib_vector, metadata


def _build_inverse_grid(
    model: ToleranceAwareNeuroLensV1,
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """根据重新标定得到的标定向量构造去畸变所需的逆坐标场。"""

    calib_vector, calibration_metadata = model._estimate_calibration_vector(device=device)
    calib_batch = calib_vector.repeat(batch_size, 1)
    latent = model.state_encoder(calib_batch)
    film = model.film_generator(latent)
    ideal_grid = model.distortion_mapper.identity_grid(
        batch_size=batch_size,
        height=height,
        width=width,
        device=device,
    )
    predicted_distorted_grid = model.distortion_mapper.forward_grid(ideal_grid, film)
    inverse_grid = model.distortion_mapper.inverse_grid(predicted_distorted_grid, film)
    return latent, predicted_distorted_grid, inverse_grid, calibration_metadata


def _run_inference(
    model: ToleranceAwareNeuroLensV1,
    loader: DataLoader,
    device: torch.device,
    directories: dict[str, Path],
) -> dict:
    """对测试集执行去模糊与去畸变推理，并保存必要结果。"""

    model.eval()
    summary_records: list[dict[str, object]] = []
    geometry_saved = False
    calibration_metadata_for_summary: dict | None = None
    with torch.no_grad():
        for batch in loader:
            blurred_input = batch["image"].to(device=device, dtype=torch.float32)
            names = batch["name"]
            paths = batch["path"]
            batch_size, _, height, width = blurred_input.shape
            latent, predicted_distorted_grid, inverse_grid, calibration_metadata = _build_inverse_grid(
                model=model,
                batch_size=batch_size,
                height=height,
                width=width,
                device=device,
            )
            # 测试集中输入已经是“畸变 + 模糊”图像，因此这里只执行：
            # blurred -> DecoderDeblur -> inverse_grid 去畸变
            deblurred = model.decoder(blurred_input, latent)
            restored = warp_image(deblurred, inverse_grid)
            if calibration_metadata_for_summary is None:
                calibration_metadata_for_summary = calibration_metadata
            if not geometry_saved:
                torch.save(predicted_distorted_grid[0].cpu(), directories["geometry"] / "predicted_distorted_grid.pt")
                torch.save(inverse_grid[0].cpu(), directories["geometry"] / "inverse_grid.pt")
                geometry_saved = True
            for index, name in enumerate(names):
                _save_tensor_image(blurred_input[index], directories["inputs"] / f"{name}_input_blurred.png")
                _save_tensor_image(deblurred[index], directories["deblurred"] / f"{name}_deblurred.png")
                _save_tensor_image(restored[index], directories["restored"] / f"{name}_restored.png")
                summary_records.append(
                    {
                        "name": name,
                        "input_path": paths[index],
                        "input_mean_rgb": [float(value) for value in blurred_input[index].mean(dim=(1, 2)).tolist()],
                        "deblurred_mean_rgb": [float(value) for value in deblurred[index].mean(dim=(1, 2)).tolist()],
                        "restored_mean_rgb": [float(value) for value in restored[index].mean(dim=(1, 2)).tolist()],
                    }
                )
    return {
        "records": summary_records,
        "calibration_metadata": calibration_metadata_for_summary or {},
    }


def _save_testing_summary(
    directories: dict[str, Path],
    script_config: TestingScriptConfig,
    checkpoint_path: str,
    inference_summary: dict,
) -> Path:
    """保存测试摘要与元数据。"""

    summary_payload = {
        "script_config": {
            "input_dir": script_config.input_dir,
            "output_dir": script_config.output_dir,
            "validation_json": script_config.validation_json,
            "calibration_image_dir": script_config.calibration_image_dir,
            "checkpoint": checkpoint_path,
            "batch_size": script_config.batch_size,
            "num_workers": script_config.num_workers,
            "device": script_config.device,
        },
        "output_directories": {
            "result_000_input_blurred": str(directories["inputs"]),
            "result_001_deblurred_images": str(directories["deblurred"]),
            "result_002_restored_images": str(directories["restored"]),
            "result_003_geometry": str(directories["geometry"]),
            "result_004_metadata": str(directories["metadata"]),
        },
        "calibration_metadata": inference_summary["calibration_metadata"],
        "image_records": inference_summary["records"],
    }
    summary_path = directories["metadata"] / "testing_summary.json"
    summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


def build_argument_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""

    parser = argparse.ArgumentParser(description="对畸变模糊测试集执行去模糊与去畸变推理。")
    parser.add_argument("--input-dir", default=TestingScriptConfig.input_dir)
    parser.add_argument("--output-dir", default=TestingScriptConfig.output_dir)
    parser.add_argument("--validation-json", default=TestingScriptConfig.validation_json)
    parser.add_argument("--calibration-image-dir", default=TestingScriptConfig.calibration_image_dir)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--batch-size", type=int, default=TestingScriptConfig.batch_size)
    parser.add_argument("--num-workers", type=int, default=TestingScriptConfig.num_workers)
    parser.add_argument("--device", default=TestingScriptConfig.device)
    return parser


def main() -> None:
    """测试脚本主入口。

    完整流程如下：
    1. 读取测试集中的畸变模糊图像；
    2. 加载训练好的 checkpoint；
    3. 用保存好的标定板图像重新执行传统相机标定；
    4. 用重新标定得到的标定向量重建 latent、FiLM 和 inverse_grid；
    5. 用 DecoderDeblur 对输入图像执行去模糊；
    6. 用 inverse_grid 对去模糊结果执行去畸变；
    7. 将输入、去模糊结果、去畸变结果和几何数据保存到 `result/testing`。
    """

    args = build_argument_parser().parse_args()
    script_config = TestingScriptConfig(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        validation_json=args.validation_json,
        calibration_image_dir=args.calibration_image_dir,
        checkpoint=args.checkpoint,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
    )
    device = _resolve_device(script_config.device)
    checkpoint_path = script_config.checkpoint or _find_default_checkpoint()
    checkpoint = _load_checkpoint(checkpoint_path, device=device)
    experiment_config = (
        ExperimentConfig.from_dict(checkpoint["experiment_config"])
        if "experiment_config" in checkpoint
        else ExperimentConfig()
    )
    model = ToleranceAwareNeuroLensV1(experiment_config).to(device)
    # 使用兼容加载是为了在模型结构升级后，仍可从旧 checkpoint 中继承形状一致的参数。
    _load_compatible_model_state(model, checkpoint["model_state_dict"])
    recalibrated_vector, recalibrated_metadata = _recompute_calibration_from_saved_checkerboards(
        validation_json=script_config.validation_json,
        calibration_image_dir=script_config.calibration_image_dir,
    )
    model._cached_calib_vector = recalibrated_vector.unsqueeze(0).to(device)
    model._cached_calibration_metadata = recalibrated_metadata
    dataset = DistortionBlurDataset(script_config.input_dir)
    loader = DataLoader(
        dataset,
        batch_size=script_config.batch_size,
        shuffle=False,
        num_workers=script_config.num_workers,
        collate_fn=_collate_batch,
    )
    directories = _make_output_directories(script_config.output_dir)
    inference_summary = _run_inference(
        model=model,
        loader=loader,
        device=device,
        directories=directories,
    )
    summary_path = _save_testing_summary(
        directories=directories,
        script_config=script_config,
        checkpoint_path=checkpoint_path,
        inference_summary=inference_summary,
    )
    print("=== ToleranceAwareNeuroLens-v1.0 Testing Completed ===")
    print(f"device: {device}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"validation_json: {script_config.validation_json}")
    print(f"calibration_image_dir: {script_config.calibration_image_dir}")
    print(f"test images: {len(dataset)}")
    print(f"result_000_input_blurred: {directories['inputs']}")
    print(f"result_001_deblurred_images: {directories['deblurred']}")
    print(f"result_002_restored_images: {directories['restored']}")
    print(f"testing summary: {summary_path}")


if __name__ == "__main__":
    main()
