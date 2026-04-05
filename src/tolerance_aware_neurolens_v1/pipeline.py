from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from tolerance_aware_neurolens_v1.calibration.camera_calibrator import CheckerboardCalibrator
from tolerance_aware_neurolens_v1.common.grid import warp_image
from tolerance_aware_neurolens_v1.configs import ExperimentConfig
from tolerance_aware_neurolens_v1.models.calibration_encoder import CalibrationStateEncoder
from tolerance_aware_neurolens_v1.models.conditional_iresnet import ConditionalIResNet
from tolerance_aware_neurolens_v1.models.deblur_decoder import DecoderDeblur
from tolerance_aware_neurolens_v1.models.film import FiLMConditionGenerator
from tolerance_aware_neurolens_v1.models.psf_operator import PSFBlurOperator
from tolerance_aware_neurolens_v1.optics.standalone_ray_tracer import StandaloneRayTracer
from tolerance_aware_neurolens_v1.optics.tolerance_sampler import ToleranceSampler


@dataclass
class PipelineOutputs:
    """V1 主链路的统一输出结构。"""

    calib_vector: torch.Tensor
    latent: torch.Tensor
    target_distorted_grid: torch.Tensor
    predicted_distorted_grid: torch.Tensor
    distorted_image: torch.Tensor
    blurred_image: torch.Tensor
    deblurred_distorted_image: torch.Tensor
    restored_image: torch.Tensor
    inverse_grid: torch.Tensor
    psf_kernel: torch.Tensor
    metadata: dict


class ToleranceAwareNeuroLensV1(nn.Module):
    """按照方案说明搭建的第一版模块化主框架。"""

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        self.config = config
        self.tolerance_sampler = ToleranceSampler()
        self.ray_tracer = StandaloneRayTracer(config.optics)
        self.calibrator = CheckerboardCalibrator(config.calibration, self.ray_tracer)
        self.state_encoder = CalibrationStateEncoder(
            calib_dim=config.model.calib_dim,
            latent_dim=config.model.latent_dim,
            hidden_dim=config.model.hidden_dim,
        )
        self.distortion_mapper = ConditionalIResNet(
            hidden_dim=config.model.hidden_dim,
            inverse_steps=config.model.inverse_steps,
            num_blocks=config.model.distortion_num_blocks,
            chunk_size=config.model.distortion_chunk_size,
            n_internal_layers=config.model.distortion_internal_layers,
        )
        self.film_generator = FiLMConditionGenerator(
            latent_dim=config.model.latent_dim,
            hidden_dim=config.model.hidden_dim,
            num_blocks=self.distortion_mapper.num_blocks,
        )
        self.psf_operator = PSFBlurOperator(
            kernel_size=config.optics.psf_kernel_size,
            base_sigma=config.optics.psf_sigma,
        )  # 这里的PSF kernel怎么来的？
        self.decoder = DecoderDeblur(
            latent_dim=config.model.latent_dim,
            base_channels=config.model.decoder_channels,
            stage_blocks=config.model.decoder_stage_blocks,
            bottleneck_blocks=config.model.decoder_bottleneck_blocks,
            refinement_blocks=config.model.decoder_refinement_blocks,
        )
        self._cached_calib_vector: torch.Tensor | None = None
        self._cached_calibration_metadata: dict | None = None

    def _estimate_calibration_vector(self, device: torch.device) -> tuple[torch.Tensor, dict]:
        """通过传统相机标定过程恢复标定参数向量。"""

        if self._cached_calib_vector is None:
            calibration_result = self.calibrator.calibrate()
            self._cached_calib_vector = calibration_result.calib_vector.unsqueeze(0)
            self._cached_calibration_metadata = {
                "rms_error": calibration_result.rms_error,
                "num_views": calibration_result.num_views,
                "metadata": calibration_result.metadata,
            }
        calib_vector = self._cached_calib_vector.to(device=device)
        metadata = dict(self._cached_calibration_metadata or {})
        return calib_vector, metadata

    def forward(self, sharp_image: torch.Tensor) -> PipelineOutputs:
        """执行“先畸变、再模糊、先去模糊、再去畸变”的 V1 主链路。"""

        batch_size, _, height, width = sharp_image.shape
        tolerance_delta = self.tolerance_sampler.sample()
        raytrace = self.ray_tracer.trace_grid(
            batch_size=batch_size,
            height=height,
            width=width,
            tolerance_delta=tolerance_delta,
            device=sharp_image.device,
        )
        single_calib_vector, calibration_metadata = self._estimate_calibration_vector(device=sharp_image.device)
        calib_vector = single_calib_vector.repeat(batch_size, 1)
        latent = self.state_encoder(calib_vector)
        film = self.film_generator(latent)
        ideal_grid = self.distortion_mapper.identity_grid(
            batch_size=batch_size,
            height=height,
            width=width,
            device=sharp_image.device,
        )
        predicted_distorted_grid = self.distortion_mapper.forward_grid(ideal_grid, film)
        distorted_image = warp_image(sharp_image, predicted_distorted_grid)
        psf_trace = self.ray_tracer.trace_sensor_plane_psf_grid(
            grid_rows=1,
            grid_cols=batch_size,
            kernel_size=self.config.optics.psf_kernel_size,
            tolerance_delta=tolerance_delta,
            device=sharp_image.device,
        )
        psf_outputs = self.psf_operator(distorted_image, psf_kernel=psf_trace.kernels)  # 这里是对畸变图像进行加模糊操作,目前只是采用简单的高斯模糊-空间不变模糊近似
        deblurred_distorted_image = self.decoder(psf_outputs.blurred_image, latent)  # 这里是去模糊操作
        # 1024 级别大分辨率训练时，inverse_grid 的固定点逆迭代若完整保留反向图，
        # 会显著放大显存占用。当前 V1 中几何支路已经有独立的 grid/distortion 监督，
        # 因此这里把逆网格构造放到 no_grad 中，主要让 restore_loss 继续监督解码器，
        # 同时避免逆过程把训练显存推爆。
        with torch.no_grad():
            inverse_grid = self.distortion_mapper.inverse_grid(predicted_distorted_grid, film)  # 这里就是iresnet的逆向映射
        restored_image = warp_image(deblurred_distorted_image, inverse_grid)  # 这里是去畸变操作
        metadata = dict(raytrace.metadata)
        metadata["calibration"] = calibration_metadata
        metadata["psf"] = psf_trace.metadata
        return PipelineOutputs(
            calib_vector=calib_vector,
            latent=latent,
            target_distorted_grid=raytrace.distorted_grid,
            predicted_distorted_grid=predicted_distorted_grid,
            distorted_image=distorted_image,
            blurred_image=psf_outputs.blurred_image,
            deblurred_distorted_image=deblurred_distorted_image,
            restored_image=restored_image,
            inverse_grid=inverse_grid,
            psf_kernel=psf_outputs.kernel,
            metadata=metadata,
        )
