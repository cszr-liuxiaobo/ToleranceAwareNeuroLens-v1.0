from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tolerance_aware_neurolens_v1 import CheckerboardCalibrator, ExperimentConfig, StandaloneRayTracer, ToleranceAwareNeuroLensV1
from tolerance_aware_neurolens_v1.optics.tolerance_sampler import ToleranceSampler


class V1FrameworkTestCase(unittest.TestCase):
    def _small_experiment_config(self) -> ExperimentConfig:
        config = ExperimentConfig()
        config.optics.sensor_height = 64
        config.optics.sensor_width = 64
        return config

    def test_tolerance_sampler_returns_zero_delta(self) -> None:
        """V1 明确固定光学参数，因此公差接口应返回零扰动。"""

        delta = ToleranceSampler().sample()
        self.assertEqual(delta.decenter, 0.0)
        self.assertEqual(delta.tilt, 0.0)
        self.assertEqual(delta.thickness, 0.0)
        self.assertEqual(delta.curvature, 0.0)

    def test_pipeline_forward_preserves_core_shapes(self) -> None:
        """检查主链路的关键张量尺寸是否与设计一致。"""

        config = self._small_experiment_config()
        model = ToleranceAwareNeuroLensV1(config)
        sharp = torch.rand(2, 3, config.optics.sensor_height, config.optics.sensor_width)
        outputs = model(sharp)
        self.assertEqual(tuple(outputs.calib_vector.shape), (2, config.model.calib_dim))
        self.assertEqual(
            tuple(outputs.target_distorted_grid.shape),
            (2, config.optics.sensor_height, config.optics.sensor_width, 2),
        )
        self.assertEqual(tuple(outputs.blurred_image.shape), tuple(sharp.shape))
        self.assertEqual(tuple(outputs.restored_image.shape), tuple(sharp.shape))
        self.assertIn("backend", outputs.metadata)
        self.assertIn("calibration", outputs.metadata)
        self.assertEqual(tuple(outputs.psf_kernel.shape[-2:]), (config.optics.psf_kernel_size, config.optics.psf_kernel_size))

    def test_inverse_grid_has_valid_numeric_range(self) -> None:
        """逆坐标场应保持在 `grid_sample` 可接受的数值范围附近。"""

        config = self._small_experiment_config()
        model = ToleranceAwareNeuroLensV1(config)
        sharp = torch.rand(1, 3, config.optics.sensor_height, config.optics.sensor_width)
        outputs = model(sharp)
        self.assertLessEqual(float(outputs.inverse_grid.abs().max().item()), 1.2)

    def test_distortion_mapper_uses_layerwise_film_parameters(self) -> None:
        """畸变场模块应接受逐层 FiLM 参数，并输出合法残差场。"""

        config = self._small_experiment_config()
        model = ToleranceAwareNeuroLensV1(config)
        latent = torch.randn(1, config.model.latent_dim)
        film = model.film_generator(latent)
        self.assertEqual(tuple(film.gamma.shape), (1, model.distortion_mapper.num_blocks, config.model.hidden_dim))
        self.assertEqual(tuple(film.beta.shape), (1, model.distortion_mapper.num_blocks, config.model.hidden_dim))
        grid = model.distortion_mapper.identity_grid(batch_size=1, height=16, width=16)
        predicted = model.distortion_mapper.forward_grid(grid, film)
        self.assertEqual(tuple(predicted.shape), (1, 16, 16, 2))
        recovered = model.distortion_mapper.inverse_grid(predicted, film)
        self.assertLess(float((recovered - grid).abs().max().item()), 1e-2)

    def test_deblur_decoder_outputs_finite_image_and_perceptual_loss(self) -> None:
        """新版去模糊支路应输出合法图像，并能计算有限的感知损失。"""

        config = self._small_experiment_config()
        model = ToleranceAwareNeuroLensV1(config)
        blurred = torch.rand(1, 3, 64, 64)
        target = torch.rand(1, 3, 64, 64)
        latent = torch.rand(1, config.model.latent_dim)
        restored = model.decoder(blurred, latent)
        perceptual = model.decoder.perceptual_loss(restored, target)
        self.assertEqual(tuple(restored.shape), (1, 3, 64, 64))
        self.assertTrue(torch.isfinite(restored).all().item())
        self.assertTrue(torch.isfinite(perceptual).item())
        self.assertGreaterEqual(float(restored.min().item()), 0.0)
        self.assertLessEqual(float(restored.max().item()), 1.0)

    def test_pipeline_zero_input_keeps_zero_response(self) -> None:
        """零输入时，主恢复链不应凭空生成明显非零输出。"""

        config = self._small_experiment_config()
        model = ToleranceAwareNeuroLensV1(config)
        zero = torch.zeros(1, 3, 64, 64)
        outputs = model(zero)
        self.assertLessEqual(float(outputs.distorted_image.abs().max().item()), 1e-6)
        self.assertLessEqual(float(outputs.blurred_image.abs().max().item()), 1e-6)
        self.assertLessEqual(float(outputs.deblurred_distorted_image.abs().max().item()), 1e-6)
        self.assertLessEqual(float(outputs.restored_image.abs().max().item()), 1e-6)

    def test_standalone_ray_tracer_renders_checkerboard_and_psf(self) -> None:
        """独立渲染器应能给出棋盘格图像、角点和 PSF 采样结果。"""

        config = ExperimentConfig()
        ray_tracer = StandaloneRayTracer(config.optics)
        pose = ray_tracer.build_default_checkerboard_poses(
            num_views=1,
            board_distance_mm=config.calibration.board_distance_mm,
        )[0]
        render = ray_tracer.render_checkerboard(
            board_image_path=config.calibration.checkerboard_path,
            pose=pose,
            cols=config.calibration.cols,
            rows=config.calibration.rows,
            square_size_mm=config.calibration.square_size_mm,
        )
        self.assertEqual(tuple(render.image.shape), (1, 3, config.optics.sensor_height, config.optics.sensor_width))
        self.assertEqual(render.corners_px.shape[0], config.calibration.cols * config.calibration.rows)
        psf_trace = ray_tracer.trace_sensor_plane_psf_grid(grid_rows=2, grid_cols=3)
        self.assertEqual(tuple(psf_trace.kernels.shape), (6, config.optics.psf_kernel_size, config.optics.psf_kernel_size))

    def test_checkerboard_calibrator_outputs_nine_parameters(self) -> None:
        """传统标定模块应输出标准 9 维标定向量。"""

        config = ExperimentConfig()
        ray_tracer = StandaloneRayTracer(config.optics)
        calibrator = CheckerboardCalibrator(config.calibration, ray_tracer)
        result = calibrator.calibrate(use_corner_detection=False)
        self.assertEqual(tuple(result.calib_vector.shape), (9,))
        self.assertGreater(result.num_views, 0)


if __name__ == "__main__":
    unittest.main()
