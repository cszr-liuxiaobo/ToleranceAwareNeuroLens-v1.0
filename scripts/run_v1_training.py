from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
# 这里显式关闭 torch dynamo，避免当前环境下优化器初始化触发额外编译链导致导入循环问题。
os.environ.setdefault("TORCH_DISABLE_DYNAMO", "1")
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
# 将工程源码目录加入 Python 搜索路径，保证脚本可以直接导入本地模块。
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tolerance_aware_neurolens_v1 import ExperimentConfig, ToleranceAwareNeuroLensV1
from tolerance_aware_neurolens_v1.common.grid import warp_image


@dataclass
class TrainingScriptConfig:
    """训练脚本的运行参数。

    这里把“数据位置、训练轮数、输出目录、设备选择”等运行时变量集中在一起，
    便于后续命令行覆盖，也便于将完整实验设置写入 summary 文件实现可复现性。
    """

    scene_dir: str = "v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/resource/SceneImages"
    validation_json: str = "v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/checkerboard_render_validation.json"
    output_root: str = "v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/training_runs"
    image_size: int = 256
    batch_size: int = 2
    max_images: int | None = None
    epochs_distortion: int = 2
    epochs_deblur: int = 2
    epochs_joint: int = 3
    learning_rate: float = 1e-3
    hidden_dim: int = 64
    decoder_channels: int = 16
    inverse_steps: int = 5
    distortion_num_blocks: int = 4
    distortion_internal_layers: int = 3
    distortion_chunk_size: int = 16384
    decoder_stage_blocks: int = 2
    decoder_bottleneck_blocks: int = 3
    decoder_refinement_blocks: int = 2
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    snapshot_interval: int = 10
    resume_checkpoint: str | None = None


class SceneImageDataset(Dataset):
    """加载高清 RGB 场景图像并预处理为训练张量。"""

    def __init__(self, scene_dir: str | Path, image_size: int, max_images: int | None = None) -> None:
        # 训练图像统一从用户提供的高清 RGB 场景目录读取。
        self.scene_dir = Path(scene_dir)
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
        self.image_paths = sorted(
            [path for path in self.scene_dir.iterdir() if path.is_file() and path.suffix.lower() in extensions]
        )
        if max_images is not None:
            self.image_paths = self.image_paths[:max_images]
        self.image_size = image_size
        if not self.image_paths:
            raise FileNotFoundError(f"场景图像目录为空：{self.scene_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            rgb_image = image.convert("RGB")
            # 统一转换为 RGB，避免源数据因通道模式不同影响训练稳定性。
            tensor = self._preprocess(rgb_image)
        return {
            "image": tensor,
            "name": image_path.stem,
            "path": str(image_path),
        }

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        # 这里先做中心裁剪再缩放，目的有两点：
        # 1. 保持输入宽高一致，便于批处理；
        # 2. 尽可能保留场景主体，同时减少长宽比变化导致的几何拉伸。
        width, height = image.size
        crop_size = min(width, height)
        left = int(round((width - crop_size) / 2.0))
        top = int(round((height - crop_size) / 2.0))
        cropped = image.crop((left, top, left + crop_size, top + crop_size))
        resized = cropped.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1)


def _collate_batch(batch: list[dict[str, torch.Tensor | str]]) -> dict[str, torch.Tensor | list[str]]:
    """把样本列表整理成一个批次。

    除了图像张量外，还保留文件名和原始路径，便于后续把中间结果按原图名称输出。
    """

    images = torch.stack([item["image"] for item in batch], dim=0)
    names = [str(item["name"]) for item in batch]
    paths = [str(item["path"]) for item in batch]
    return {"image": images, "name": names, "path": paths}


def _set_seed(seed: int) -> None:
    """固定随机种子，减少不同运行之间的波动。"""

    torch.manual_seed(seed)
    np.random.seed(seed)


def _resolve_device(device_name: str) -> torch.device:
    """解析训练设备。

    若用户未显式指定，则优先使用 CUDA；否则回退到 CPU。
    """

    if device_name != "auto":
        return torch.device(device_name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _read_validation_payload(validation_json: str | Path) -> dict:
    """读取棋盘格渲染与标定验证结果。

    该 JSON 文件是当前工程里“标定数据集已经生成”的直接证据，
    后续传统相机标定会基于其中记录的 render 图像重新提取角点。
    """

    validation_path = Path(validation_json)
    if not validation_path.exists():
        raise FileNotFoundError(f"未找到标定验证说明文件：{validation_path}")
    return json.loads(validation_path.read_text(encoding="utf-8"))


def _collect_calibration_from_rendered_dataset(
    validation_payload: dict,
    cols: int,
    rows: int,
    square_size_mm: float,
) -> tuple[torch.Tensor, dict]:
    """从已生成的棋盘格渲染数据中恢复传统标定向量。

    物理含义上，这一步对应：
    已完成标定板拍摄/渲染 -> 角点检测 -> Zhang/Brown 标定
    最终输出 9 维标定向量 [fx, fy, cx, cy, k1, k2, p1, p2, k3]，
    并作为公差状态编码器的输入代理。
    """

    # object_template 是棋盘格内角点在世界坐标系中的理想平面坐标。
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
        image_path = Path(record["渲染图像"])
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            continue
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        # 这里使用 SB 版本角点检测器，是为了在存在透视变化和轻微畸变时保持更强鲁棒性。
        found, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
        if not found or corners is None:
            continue
        image_points.append(corners.reshape(-1, 2).astype(np.float32))
        object_points.append(object_template.copy())
        used_images.append(str(image_path))
        image_size = (gray.shape[1], gray.shape[0])
    if image_size is None or len(image_points) < 3:
        raise RuntimeError("用于传统标定的有效棋盘格视图数量不足。")
    # calibrateCamera 会同时估计内参、Brown 畸变参数以及每一张图的外参。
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
        # RMS 重投影误差反映“模型解释观测角点”的整体精度。
        "rms_error": float(rms_error),
        "num_views": len(image_points),
        "intrinsic": intrinsic.tolist(),
        "distortion": distortion.tolist(),
        "image_size": list(image_size),
        "used_images": used_images,
        "rvecs": [rvec.reshape(-1).tolist() for rvec in rvecs],
        "tvecs": [tvec.reshape(-1).tolist() for tvec in tvecs],
    }
    return calib_vector, metadata


def _make_session_directories(output_root: str | Path) -> dict[str, Path]:
    """为一次训练会话建立独立输出目录。

    这样做的好处是每次实验的 checkpoint、中间图像、summary 都互不覆盖，
    非常适合后续做不同参数版本的对照。
    """

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_root = Path(output_root) / f"training_session_{timestamp}"
    directories = {
        "session_root": session_root,
        "checkpoints": session_root / "checkpoints",
        "cropped_inputs": session_root / "result_000_cropped_inputs",
        "distorted_images": session_root / "result_001_distorted_images",
        "blurred_images": session_root / "result_002_blurred_images",
        "deblurred_images": session_root / "result_003_deblurred_images",
        "restored_images": session_root / "result_004_restored_images",
        "snapshots": session_root / "snapshots",
        "logs": session_root / "logs",
    }
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    return directories


def _save_tensor_image(image_tensor: torch.Tensor, output_path: Path) -> None:
    """把网络输出张量保存为可直接查看的 PNG 图像。"""

    image = image_tensor.detach().cpu().clamp(0.0, 1.0)
    image = image.permute(1, 2, 0).numpy()
    image_uint8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(image_uint8).save(output_path)


def _load_resume_checkpoint(checkpoint_path: str | Path, device: torch.device) -> dict:
    """加载断点续训权重与附属元数据。

    这里既恢复模型参数，也读取上一次训练保存的 script_config、experiment_config、
    calibration_vector 等上下文信息，用于把“继续训练”这件事做完整。
    """

    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"未找到断点续训权重文件：{checkpoint_file}")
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


@dataclass
class _AdamWLikeState:
    """轻量级 AdamW 状态。

    当前环境里直接初始化 `torch.optim.AdamW` 会触发额外的 dynamo / onnx 导入链，
    导致优化器无法启动。因此这里手工实现一个最小可用的 AdamW 版本，
    既保留 AdamW 的优化特性，又避免环境依赖问题。
    """

    parameters: list[torch.nn.Parameter]
    learning_rate: float
    beta1: float = 0.9
    beta2: float = 0.99
    eps: float = 1e-8
    weight_decay: float = 1e-4
    step_index: int = 0
    first_moment: dict[int, torch.Tensor] | None = None
    second_moment: dict[int, torch.Tensor] | None = None

    def __post_init__(self) -> None:
        self.first_moment = {}
        self.second_moment = {}


def _build_optimizer(parameters: list[torch.nn.Parameter], learning_rate: float) -> _AdamWLikeState:
    trainable_parameters = [parameter for parameter in parameters if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("当前训练阶段没有可优化参数。")
    return _AdamWLikeState(parameters=trainable_parameters, learning_rate=learning_rate)


def _set_optimizer_learning_rate(optimizer: _AdamWLikeState, learning_rate: float) -> None:
    optimizer.learning_rate = learning_rate


def _optimizer_zero_grad(optimizer: _AdamWLikeState) -> None:
    for parameter in optimizer.parameters:
        if parameter.grad is not None:
            parameter.grad.zero_()


def _optimizer_step(optimizer: _AdamWLikeState) -> None:
    optimizer.step_index += 1
    beta1 = optimizer.beta1
    beta2 = optimizer.beta2
    with torch.no_grad():
        for parameter in optimizer.parameters:
            if parameter.grad is None:
                continue
            gradient = parameter.grad
            parameter_id = id(parameter)
            if parameter_id not in optimizer.first_moment:
                optimizer.first_moment[parameter_id] = torch.zeros_like(parameter)
                optimizer.second_moment[parameter_id] = torch.zeros_like(parameter)
            first_moment = optimizer.first_moment[parameter_id]
            second_moment = optimizer.second_moment[parameter_id]
            first_moment.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
            second_moment.mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)
            bias_correction1 = 1.0 - beta1**optimizer.step_index
            bias_correction2 = 1.0 - beta2**optimizer.step_index
            corrected_first = first_moment / bias_correction1
            corrected_second = second_moment / bias_correction2
            if optimizer.weight_decay > 0.0:
                parameter.mul_(1.0 - optimizer.learning_rate * optimizer.weight_decay)
            parameter.addcdiv_(
                corrected_first,
                corrected_second.sqrt().add_(optimizer.eps),
                value=-optimizer.learning_rate,
            )


def _cosine_learning_rate(
    base_learning_rate: float,
    epoch_index: int,
    total_epochs: int,
    min_ratio: float = 0.1,
) -> float:
    """返回一个无依赖的余弦退火学习率。"""

    if total_epochs <= 1:
        return base_learning_rate
    progress = epoch_index / (total_epochs - 1)
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return float(base_learning_rate * (min_ratio + (1.0 - min_ratio) * cosine))


def _mean_metric(batch_metrics: list[dict[str, float]], metric_name: str) -> float:
    """计算一个 epoch 内指定损失项的平均值。"""

    values = [item[metric_name] for item in batch_metrics if metric_name in item]
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _write_epoch_log(log_path: Path, epoch_record: dict[str, float | int | str]) -> None:
    """将每一轮训练摘要以 JSONL 形式追加写入日志文件。"""

    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(epoch_record, ensure_ascii=False) + "\n")


def _save_epoch_snapshot(
    model: ToleranceAwareNeuroLensV1,
    loader: DataLoader,
    device: torch.device,
    directories: dict[str, Path],
    global_epoch: int,
) -> dict[str, str]:
    """在指定轮次保存中间结果与阶段性 checkpoint。

    用户要求每 10 轮和最后一轮保留中间结果，因此这里会在 snapshots 目录下
    为当前轮次创建一个独立子目录，同时输出裁剪训练图、畸变图像、畸变模糊图像、
    DecoderDeblur 输出图像、inverse_grid 去畸变恢复图像与模型权重。
    """

    snapshot_root = directories["snapshots"] / f"epoch_{global_epoch:04d}"
    cropped_dir = snapshot_root / "result_000_cropped_inputs"
    distorted_dir = snapshot_root / "result_001_distorted_images"
    blurred_dir = snapshot_root / "result_002_blurred_images"
    deblurred_dir = snapshot_root / "result_003_deblurred_images"
    restored_dir = snapshot_root / "result_004_restored_images"
    cropped_dir.mkdir(parents=True, exist_ok=True)
    distorted_dir.mkdir(parents=True, exist_ok=True)
    blurred_dir.mkdir(parents=True, exist_ok=True)
    deblurred_dir.mkdir(parents=True, exist_ok=True)
    restored_dir.mkdir(parents=True, exist_ok=True)
    _save_inference_outputs(
        model=model,
        loader=loader,
        device=device,
        cropped_dir=cropped_dir,
        distorted_dir=distorted_dir,
        blurred_dir=blurred_dir,
        deblurred_dir=deblurred_dir,
        restored_dir=restored_dir,
    )
    checkpoint_path = directories["checkpoints"] / f"model_epoch_{global_epoch:04d}.pt"
    torch.save({"model_state_dict": model.state_dict(), "global_epoch": global_epoch}, checkpoint_path)
    return {
        "snapshot_root": str(snapshot_root),
        "cropped_dir": str(cropped_dir),
        "distorted_dir": str(distorted_dir),
        "blurred_dir": str(blurred_dir),
        "deblurred_dir": str(deblurred_dir),
        "restored_dir": str(restored_dir),
        "checkpoint": str(checkpoint_path),
    }


def _distortion_stage_loss(
    model: ToleranceAwareNeuroLensV1,
    sharp_batch: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """阶段 A：先训练畸变支路。

    这里的目标是让 ConditionalIResNet 学会：
    ideal_grid -> predicted_distorted_grid
    并同时保证用该网格作用于场景图像后，得到的畸变图像接近物理前端生成的真值畸变图像。
    """

    batch_size, _, height, width = sharp_batch.shape
    tolerance_delta = model.tolerance_sampler.sample()
    raytrace = model.ray_tracer.trace_grid(
        batch_size=batch_size,
        height=height,
        width=width,
        tolerance_delta=tolerance_delta,
        device=sharp_batch.device,
    )
    calib_vector, _ = model._estimate_calibration_vector(device=sharp_batch.device)
    calib_batch = calib_vector.repeat(batch_size, 1)
    latent = model.state_encoder(calib_batch)
    film = model.film_generator(latent)
    ideal_grid = model.distortion_mapper.identity_grid(
        batch_size=batch_size,
        height=height,
        width=width,
        device=sharp_batch.device,
    )
    predicted_grid = model.distortion_mapper.forward_grid(ideal_grid, film)
    # target_distorted 来自物理前端 ray tracer 的目标坐标场；
    # predicted_distorted 来自网络学习到的条件畸变场。
    target_distorted = warp_image(sharp_batch, raytrace.distorted_grid)
    predicted_distorted = warp_image(sharp_batch, predicted_grid)
    # 1024×1024 训练时，若在全分辨率上保留 inverse_grid 的完整反向图，
    # 显存会在固定点逆迭代中急剧膨胀。这里改为：
    # 1. 先对子像素网格和图像做步长抽样，相当于“数据分割式”的低分辨率逆一致性监督；
    # 2. 再在 no_grad 中计算逆网格，把 inverse_loss 保留为轻量辅助项。
    inverse_stride = max(1, max(height, width) // 256)
    sampled_predicted_grid = predicted_grid[:, ::inverse_stride, ::inverse_stride, :]
    sampled_predicted_distorted = predicted_distorted[:, :, ::inverse_stride, ::inverse_stride]
    sampled_sharp = sharp_batch[:, :, ::inverse_stride, ::inverse_stride]
    with torch.no_grad():
        inverse_grid = model.distortion_mapper.inverse_grid(sampled_predicted_grid, film)
    restored = warp_image(sampled_predicted_distorted, inverse_grid)
    grid_loss = F.l1_loss(predicted_grid, raytrace.distorted_grid)
    distortion_loss = F.l1_loss(predicted_distorted, target_distorted)
    inverse_loss = F.l1_loss(restored, sampled_sharp)
    total_loss = grid_loss + distortion_loss + 0.5 * inverse_loss
    metrics = {
        "total_loss": float(total_loss.item()),
        "grid_loss": float(grid_loss.item()),
        "distortion_loss": float(distortion_loss.item()),
        "inverse_loss": float(inverse_loss.item()),
    }
    return total_loss, metrics


def _deblur_stage_loss(
    model: ToleranceAwareNeuroLensV1,
    sharp_batch: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """阶段 B：训练去模糊支路。

    在这个阶段里，我们使用物理前端生成的畸变图和 PSF 模糊图，
    仅让 DecoderDeblur 学会 blurred_distorted -> distorted 的恢复映射。
    """

    batch_size, _, height, width = sharp_batch.shape
    with torch.no_grad():
        tolerance_delta = model.tolerance_sampler.sample()
        raytrace = model.ray_tracer.trace_grid(
            batch_size=batch_size,
            height=height,
            width=width,
            tolerance_delta=tolerance_delta,
            device=sharp_batch.device,
        )
        calib_vector, _ = model._estimate_calibration_vector(device=sharp_batch.device)
        calib_batch = calib_vector.repeat(batch_size, 1)
        latent = model.state_encoder(calib_batch)
        target_distorted = warp_image(sharp_batch, raytrace.distorted_grid)
        # 这里的 PSF 仍是简化的空间不变核近似，但接口上保持与后续真实 PSF 光追一致。
        psf_trace = model.ray_tracer.trace_sensor_plane_psf_grid(
            grid_rows=1,
            grid_cols=batch_size,
            kernel_size=model.config.optics.psf_kernel_size,
            tolerance_delta=tolerance_delta,
            device=sharp_batch.device,
        )
        blurred = model.psf_operator(target_distorted, psf_kernel=psf_trace.kernels).blurred_image
    deblurred = model.decoder(blurred, latent)
    # 新版去模糊训练不再只依赖逐像素 L1。
    # 这里额外加入多尺度感知损失，目的有三点：
    # 1. 约束边缘和高频纹理，而不只是平均亮度误差；
    # 2. 让网络在强模糊下更关注结构恢复；
    # 3. 降低“输出只是输入的轻微增强版”这种弱恢复解。
    deblur_l1_loss = F.l1_loss(deblurred, target_distorted)
    deblur_perceptual_loss = model.decoder.perceptual_loss(deblurred, target_distorted)
    # 零输入正则项用于抑制恢复支路的偏置泄漏。
    # 物理上，如果入射图像没有能量，则恢复网络也不应凭空“生长”出结构。
    zero_blurred = torch.zeros_like(blurred)
    zero_deblurred = model.decoder(zero_blurred, latent)
    zero_response_loss = zero_deblurred.abs().mean()
    deblur_loss = deblur_l1_loss + 0.20 * deblur_perceptual_loss + 0.05 * zero_response_loss
    metrics = {
        "total_loss": float(deblur_loss.item()),
        "deblur_loss": float(deblur_l1_loss.item()),
        "deblur_perceptual_loss": float(deblur_perceptual_loss.item()),
        "zero_response_loss": float(zero_response_loss.item()),
    }
    return deblur_loss, metrics


def _joint_stage_loss(
    model: ToleranceAwareNeuroLensV1,
    sharp_batch: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
    """阶段 C：执行联合训练。

    联合阶段把编码器、FiLM、ConditionalIResNet 和 Decoder 串成一条完整链路，
    对“坐标场、畸变图、去模糊图、最终恢复图”同时约束。
    """

    outputs = model(sharp_batch)
    target_distorted = warp_image(sharp_batch, outputs.target_distorted_grid)
    grid_loss = F.l1_loss(outputs.predicted_distorted_grid, outputs.target_distorted_grid)
    distorted_loss = F.l1_loss(outputs.distorted_image, target_distorted)
    deblur_loss = F.l1_loss(outputs.deblurred_distorted_image, target_distorted)
    deblur_perceptual_loss = model.decoder.perceptual_loss(outputs.deblurred_distorted_image, target_distorted)
    restore_loss = F.l1_loss(outputs.restored_image, sharp_batch)
    restore_perceptual_loss = model.decoder.perceptual_loss(outputs.restored_image, sharp_batch)
    zero_sharp = torch.zeros_like(sharp_batch)
    zero_outputs = model(zero_sharp)
    zero_response_loss = (
        zero_outputs.deblurred_distorted_image.abs().mean()
        + zero_outputs.restored_image.abs().mean()
    )
    total_loss = (
        grid_loss
        + distorted_loss
        + deblur_loss
        + 0.20 * deblur_perceptual_loss
        + restore_loss
        + 0.10 * restore_perceptual_loss
        + 0.05 * zero_response_loss
    )
    metrics = {
        "total_loss": float(total_loss.item()),
        "grid_loss": float(grid_loss.item()),
        "distorted_loss": float(distorted_loss.item()),
        "deblur_loss": float(deblur_loss.item()),
        "deblur_perceptual_loss": float(deblur_perceptual_loss.item()),
        "restore_loss": float(restore_loss.item()),
        "restore_perceptual_loss": float(restore_perceptual_loss.item()),
        "zero_response_loss": float(zero_response_loss.item()),
    }
    tensors = {
        "target_distorted": target_distorted.detach(),
        "predicted_distorted": outputs.distorted_image.detach(),
        "blurred": outputs.blurred_image.detach(),
        "restored": outputs.restored_image.detach(),
    }
    return total_loss, metrics, tensors


def _run_phase(
    phase_name: str,
    model: ToleranceAwareNeuroLensV1,
    loader: DataLoader,
    parameters: list[torch.nn.Parameter],
    learning_rate: float,
    epochs: int,
    device: torch.device,
    epoch_offset: int,
    total_epochs: int,
    snapshot_interval: int,
    log_path: Path,
    directories: dict[str, Path],
    inference_loader: DataLoader,
) -> list[dict[str, float | int | str]]:
    """运行单个训练阶段，并记录每个 batch 的损失历史。"""

    history: list[dict[str, float | int | str]] = []
    if epochs <= 0:
        return history
    optimizer = _build_optimizer(parameters=parameters, learning_rate=learning_rate)
    for epoch_index in range(epochs):
        current_learning_rate = _cosine_learning_rate(
            base_learning_rate=learning_rate,
            epoch_index=epoch_index,
            total_epochs=epochs,
            min_ratio=0.1,
        )
        _set_optimizer_learning_rate(optimizer, current_learning_rate)
        batch_metrics: list[dict[str, float]] = []
        model.train()
        for batch_index, batch in enumerate(loader, start=1):
            sharp = batch["image"].to(device=device, dtype=torch.float32)
            # 这里显式使用 float32，是为了保证图像张量和网络参数的数值类型一致。
            _optimizer_zero_grad(optimizer)
            if phase_name == "distortion":
                loss, metrics = _distortion_stage_loss(model=model, sharp_batch=sharp)
            elif phase_name == "deblur":
                loss, metrics = _deblur_stage_loss(model=model, sharp_batch=sharp)
            else:
                loss, metrics, _ = _joint_stage_loss(model=model, sharp_batch=sharp)
            loss.backward()
            # 梯度裁剪用于限制多模块联合训练时的瞬时大梯度，减小平台区前的震荡。
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0).item())
            _optimizer_step(optimizer)
            batch_metrics.append({**metrics, "gradient_norm": gradient_norm})
            history.append(
                {
                    "phase": phase_name,
                    "epoch": epoch_index + 1,
                    "batch": batch_index,
                    "learning_rate": float(optimizer.learning_rate),
                    "gradient_norm": gradient_norm,
                    **metrics,
                }
            )
        global_epoch = epoch_offset + epoch_index + 1
        epoch_record: dict[str, float | int | str] = {
            "phase": phase_name,
            "phase_epoch": epoch_index + 1,
            "global_epoch": global_epoch,
            "total_epochs": total_epochs,
            "num_batches": len(batch_metrics),
        }
        metric_names = sorted({key for item in batch_metrics for key in item.keys()})
        for metric_name in metric_names:
            epoch_record[f"avg_{metric_name}"] = _mean_metric(batch_metrics, metric_name)
        epoch_record["learning_rate"] = float(optimizer.learning_rate)
        epoch_record["avg_gradient_norm"] = _mean_metric(batch_metrics, "gradient_norm")
        should_save_snapshot = bool(global_epoch % snapshot_interval == 0 or global_epoch == total_epochs)
        if should_save_snapshot:
            snapshot_info = _save_epoch_snapshot(
                model=model,
                loader=inference_loader,
                device=device,
                directories=directories,
                global_epoch=global_epoch,
            )
            epoch_record["snapshot_root"] = snapshot_info["snapshot_root"]
            epoch_record["snapshot_checkpoint"] = snapshot_info["checkpoint"]
        _write_epoch_log(log_path=log_path, epoch_record=epoch_record)
        print(
            f"[{phase_name}] global_epoch {global_epoch}/{total_epochs} "
            f"avg_total_loss={epoch_record.get('avg_total_loss', 0.0):.6f}"
        )
    return history


def _save_inference_outputs(
    model: ToleranceAwareNeuroLensV1,
    loader: DataLoader,
    device: torch.device,
    cropped_dir: Path,
    distorted_dir: Path,
    blurred_dir: Path,
    deblurred_dir: Path,
    restored_dir: Path,
) -> None:
    """把训练后模型对场景图像生成的中间结果落盘。

    用户目前要求保留五类关键结果：
    1. 裁剪并缩放后真正进入训练的数据
    2. ConditionalIResNet 产生的畸变图像
    3. PSF 模糊后的畸变模糊图像
    4. DecoderDeblur 去模糊后的图像
    5. inverse_grid 去畸变恢复后的图像
    """

    model.eval()
    with torch.no_grad():
        for batch in loader:
            sharp = batch["image"].to(device=device, dtype=torch.float32)
            names = batch["name"]
            outputs = model(sharp)
            for index, name in enumerate(names):
                _save_tensor_image(sharp[index], cropped_dir / f"{name}_cropped.png")
                _save_tensor_image(outputs.distorted_image[index], distorted_dir / f"{name}_distorted.png")
                _save_tensor_image(outputs.blurred_image[index], blurred_dir / f"{name}_blurred.png")
                _save_tensor_image(outputs.deblurred_distorted_image[index], deblurred_dir / f"{name}_deblurred.png")
                _save_tensor_image(outputs.restored_image[index], restored_dir / f"{name}_restored.png")


def _save_training_artifacts(
    model: ToleranceAwareNeuroLensV1,
    directories: dict[str, Path],
    script_config: TrainingScriptConfig,
    experiment_config: ExperimentConfig,
    calibration_vector: torch.Tensor,
    calibration_metadata: dict,
    validation_payload: dict,
    training_history: list[dict[str, float | int | str]],
    epoch_log_path: Path,
    resume_metadata: dict | None,
) -> None:
    """保存模型权重、训练摘要和实验上下文信息。"""

    checkpoint_path = directories["checkpoints"] / "model_final.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "experiment_config": experiment_config.to_dict(),
            "script_config": asdict(script_config),
            "calibration_vector": calibration_vector.tolist(),
            "calibration_metadata": calibration_metadata,
        },
        checkpoint_path,
    )
    summary_path = directories["session_root"] / "training_summary.json"
    summary_payload = {
        "script_config": asdict(script_config),
        "experiment_config": experiment_config.to_dict(),
        "calibration_vector": calibration_vector.tolist(),
        "calibration_metadata": calibration_metadata,
        "validation_summary_digest": {
            "任务名称": validation_payload.get("任务名称"),
            "完整性检查": validation_payload.get("完整性检查"),
            "标定板摆放设计": validation_payload.get("标定板摆放设计"),
        },
        "training_history": training_history,
        "epoch_log_path": str(epoch_log_path),
        "resume_metadata": resume_metadata,
        "artifacts": {
            "checkpoint": str(checkpoint_path),
            "cropped_inputs_dir": str(directories["cropped_inputs"]),
            "distorted_images_dir": str(directories["distorted_images"]),
            "blurred_images_dir": str(directories["blurred_images"]),
            "deblurred_images_dir": str(directories["deblurred_images"]),
            "restored_images_dir": str(directories["restored_images"]),
            "snapshots_dir": str(directories["snapshots"]),
        },
    }
    summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_argument_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""

    parser = argparse.ArgumentParser(description="运行 ToleranceAwareNeuroLens-v1.0 的完整训练脚本。")
    parser.add_argument("--scene-dir", default=TrainingScriptConfig.scene_dir)
    parser.add_argument("--validation-json", default=TrainingScriptConfig.validation_json)
    parser.add_argument("--output-root", default=TrainingScriptConfig.output_root)
    parser.add_argument("--image-size", type=int, default=TrainingScriptConfig.image_size)
    parser.add_argument("--batch-size", type=int, default=TrainingScriptConfig.batch_size)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--epochs-distortion", type=int, default=TrainingScriptConfig.epochs_distortion)
    parser.add_argument("--epochs-deblur", type=int, default=TrainingScriptConfig.epochs_deblur)
    parser.add_argument("--epochs-joint", type=int, default=TrainingScriptConfig.epochs_joint)
    parser.add_argument("--learning-rate", type=float, default=TrainingScriptConfig.learning_rate)
    parser.add_argument("--hidden-dim", type=int, default=TrainingScriptConfig.hidden_dim)
    parser.add_argument("--decoder-channels", type=int, default=TrainingScriptConfig.decoder_channels)
    parser.add_argument("--inverse-steps", type=int, default=TrainingScriptConfig.inverse_steps)
    parser.add_argument("--distortion-num-blocks", type=int, default=TrainingScriptConfig.distortion_num_blocks)
    parser.add_argument(
        "--distortion-internal-layers",
        type=int,
        default=TrainingScriptConfig.distortion_internal_layers,
    )
    parser.add_argument("--distortion-chunk-size", type=int, default=TrainingScriptConfig.distortion_chunk_size)
    parser.add_argument("--decoder-stage-blocks", type=int, default=TrainingScriptConfig.decoder_stage_blocks)
    parser.add_argument(
        "--decoder-bottleneck-blocks",
        type=int,
        default=TrainingScriptConfig.decoder_bottleneck_blocks,
    )
    parser.add_argument(
        "--decoder-refinement-blocks",
        type=int,
        default=TrainingScriptConfig.decoder_refinement_blocks,
    )
    parser.add_argument("--num-workers", type=int, default=TrainingScriptConfig.num_workers)
    parser.add_argument("--seed", type=int, default=TrainingScriptConfig.seed)
    parser.add_argument("--device", default=TrainingScriptConfig.device)
    parser.add_argument("--snapshot-interval", type=int, default=TrainingScriptConfig.snapshot_interval)
    parser.add_argument("--resume-checkpoint", default=TrainingScriptConfig.resume_checkpoint)
    return parser


def main() -> None:
    """训练脚本主入口。

    完整流程如下：
    1. 读取用户给定的场景图像目录与棋盘格验证 JSON；
    2. 基于已生成的标定板素材重新执行传统相机标定，得到 calib_vector；
    3. 用 calib_vector 驱动公差状态编码器与 FiLM 条件生成；
    4. 分阶段训练畸变支路、去模糊支路和联合主链路；
    5. 输出训练后的中间图像、模型权重和训练摘要。
    """

    args = build_argument_parser().parse_args()
    script_config = TrainingScriptConfig(
        scene_dir=args.scene_dir,
        validation_json=args.validation_json,
        output_root=args.output_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        max_images=args.max_images,
        epochs_distortion=args.epochs_distortion,
        epochs_deblur=args.epochs_deblur,
        epochs_joint=args.epochs_joint,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
        decoder_channels=args.decoder_channels,
        inverse_steps=args.inverse_steps,
        distortion_num_blocks=args.distortion_num_blocks,
        distortion_internal_layers=args.distortion_internal_layers,
        distortion_chunk_size=args.distortion_chunk_size,
        decoder_stage_blocks=args.decoder_stage_blocks,
        decoder_bottleneck_blocks=args.decoder_bottleneck_blocks,
        decoder_refinement_blocks=args.decoder_refinement_blocks,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        snapshot_interval=args.snapshot_interval,
        resume_checkpoint=args.resume_checkpoint,
    )
    _set_seed(script_config.seed)
    device = _resolve_device(script_config.device)
    # validation_payload 中不仅包含棋盘格统计，还包含实际视图路径；
    # 因此它既是实验记录，也是重新做传统标定的数据索引。
    validation_payload = _read_validation_payload(script_config.validation_json)
    experiment_config = ExperimentConfig()
    experiment_config.calibration.use_corner_detection = True
    experiment_config.calibration.cols = int(validation_payload["棋盘格设定"]["内角点_cols"])
    experiment_config.calibration.rows = int(validation_payload["棋盘格设定"]["内角点_rows"])
    experiment_config.calibration.square_size_mm = float(validation_payload["棋盘格设定"]["单格尺寸_mm"])
    experiment_config.model.hidden_dim = script_config.hidden_dim
    experiment_config.model.decoder_channels = script_config.decoder_channels
    experiment_config.model.inverse_steps = script_config.inverse_steps
    experiment_config.model.distortion_num_blocks = script_config.distortion_num_blocks
    experiment_config.model.distortion_internal_layers = script_config.distortion_internal_layers
    experiment_config.model.distortion_chunk_size = script_config.distortion_chunk_size
    experiment_config.model.decoder_stage_blocks = script_config.decoder_stage_blocks
    experiment_config.model.decoder_bottleneck_blocks = script_config.decoder_bottleneck_blocks
    experiment_config.model.decoder_refinement_blocks = script_config.decoder_refinement_blocks
    resume_state: dict | None = None
    resume_metadata: dict | None = None
    if script_config.resume_checkpoint is not None:
        # 若用户指定了断点权重，则优先加载其中保存的标定向量与训练上下文，
        # 保证“继续训练”延续的是同一套参数状态，而不是重新随机起点。
        resume_state = _load_resume_checkpoint(script_config.resume_checkpoint, device=device)
        calibration_vector = torch.tensor(resume_state["calibration_vector"], dtype=torch.float32)
        calibration_metadata = dict(resume_state.get("calibration_metadata", {}))
    else:
        calibration_vector, calibration_metadata = _collect_calibration_from_rendered_dataset(
            validation_payload=validation_payload,
            cols=experiment_config.calibration.cols,
            rows=experiment_config.calibration.rows,
            square_size_mm=experiment_config.calibration.square_size_mm,
        )
    # 场景数据用于后续“畸变 -> 模糊 -> 去模糊 -> 去畸变”链路训练。
    dataset = SceneImageDataset(
        scene_dir=script_config.scene_dir,
        image_size=script_config.image_size,
        max_images=script_config.max_images,
    )
    loader = DataLoader(
        dataset,
        batch_size=script_config.batch_size,
        shuffle=True,
        num_workers=script_config.num_workers,
        collate_fn=_collate_batch,
    )
    inference_loader = DataLoader(
        dataset,
        batch_size=script_config.batch_size,
        shuffle=False,
        num_workers=script_config.num_workers,
        collate_fn=_collate_batch,
    )
    model = ToleranceAwareNeuroLensV1(experiment_config).to(device)
    if resume_state is not None:
        # 这里采用非严格加载，是为了兼容“新增缓冲区/新增稳定化参数”这类
        # 不改变主体权重形状、但会影响新版本前向逻辑的情况。
        # 当前最典型的例子是 CalibrationStateEncoder 新增了 calib_scale buffer。
        load_report = _load_compatible_model_state(model, resume_state["model_state_dict"])
        previous_script_config = dict(resume_state.get("script_config", {}))
        previous_total_epochs = int(
            previous_script_config.get("epochs_distortion", 0)
            + previous_script_config.get("epochs_deblur", 0)
            + previous_script_config.get("epochs_joint", 0)
        )
        resume_metadata = {
            "resume_checkpoint": str(script_config.resume_checkpoint),
            "previous_total_epochs": previous_total_epochs,
            "previous_script_config": previous_script_config,
            "missing_keys": load_report["missing_keys"],
            "unexpected_keys": load_report["unexpected_keys"],
            "skipped_incompatible": load_report["skipped_incompatible"],
        }
    else:
        previous_total_epochs = 0
    # 这里把传统相机标定恢复出的向量直接注入模型缓存，
    # 使后续 forward 过程不需要每个 batch 都重复做一次标定。
    model._cached_calib_vector = calibration_vector.unsqueeze(0)
    model._cached_calibration_metadata = calibration_metadata
    directories = _make_session_directories(script_config.output_root)
    # 按训练阶段拆分参数组，体现“先畸变、再去模糊、最后联合”的训练思想。
    distortion_parameters = list(model.state_encoder.parameters()) + list(model.film_generator.parameters()) + list(model.distortion_mapper.parameters())
    deblur_parameters = list(model.decoder.parameters())
    joint_parameters = [
        *model.state_encoder.parameters(),
        *model.film_generator.parameters(),
        *model.distortion_mapper.parameters(),
        *model.decoder.parameters(),
    ]
    total_epochs = (
        previous_total_epochs
        +
        script_config.epochs_distortion
        + script_config.epochs_deblur
        + script_config.epochs_joint
    )
    epoch_log_path = directories["logs"] / "epoch_log.jsonl"
    training_history: list[dict[str, float | int | str]] = []
    training_history.extend(
        _run_phase(
            phase_name="distortion",
            model=model,
            loader=loader,
            parameters=distortion_parameters,
            learning_rate=script_config.learning_rate,
            epochs=script_config.epochs_distortion,
            device=device,
            epoch_offset=previous_total_epochs,
            total_epochs=total_epochs,
            snapshot_interval=script_config.snapshot_interval,
            log_path=epoch_log_path,
            directories=directories,
            inference_loader=inference_loader,
        )
    )
    training_history.extend(
        _run_phase(
            phase_name="deblur",
            model=model,
            loader=loader,
            parameters=deblur_parameters,
            learning_rate=script_config.learning_rate,
            epochs=script_config.epochs_deblur,
            device=device,
            epoch_offset=previous_total_epochs + script_config.epochs_distortion,
            total_epochs=total_epochs,
            snapshot_interval=script_config.snapshot_interval,
            log_path=epoch_log_path,
            directories=directories,
            inference_loader=inference_loader,
        )
    )
    training_history.extend(
        _run_phase(
            phase_name="joint",
            model=model,
            loader=loader,
            parameters=joint_parameters,
            learning_rate=script_config.learning_rate,
            epochs=script_config.epochs_joint,
            device=device,
            epoch_offset=previous_total_epochs + script_config.epochs_distortion + script_config.epochs_deblur,
            total_epochs=total_epochs,
            snapshot_interval=script_config.snapshot_interval,
            log_path=epoch_log_path,
            directories=directories,
            inference_loader=inference_loader,
        )
    )
    # 训练结束后，用整个数据集做一次推理，把用户要求的中间图像全部导出。
    _save_inference_outputs(
        model=model,
        loader=inference_loader,
        device=device,
        cropped_dir=directories["cropped_inputs"],
        distorted_dir=directories["distorted_images"],
        blurred_dir=directories["blurred_images"],
        deblurred_dir=directories["deblurred_images"],
        restored_dir=directories["restored_images"],
    )
    _save_training_artifacts(
        model=model,
        directories=directories,
        script_config=script_config,
        experiment_config=experiment_config,
        calibration_vector=calibration_vector,
        calibration_metadata=calibration_metadata,
        validation_payload=validation_payload,
        training_history=training_history,
        epoch_log_path=epoch_log_path,
        resume_metadata=resume_metadata,
    )
    # 终端输出保留最关键的实验摘要，便于快速确认训练是否完成。
    print("=== ToleranceAwareNeuroLens-v1.0 Training Completed ===")
    print(f"device: {device}")
    print(f"scene images: {len(dataset)}")
    print(f"calibration views used: {calibration_metadata['num_views']}")
    print(f"cropped inputs: {directories['cropped_inputs']}")
    print(f"distorted outputs: {directories['distorted_images']}")
    print(f"blurred outputs: {directories['blurred_images']}")
    print(f"deblurred outputs: {directories['deblurred_images']}")
    print(f"restored outputs: {directories['restored_images']}")
    print(f"training summary: {directories['session_root'] / 'training_summary.json'}")


if __name__ == "__main__":
    main()
