# ToleranceAwareNeuroLens-v1.0 零信任审查报告

## 1. 审查目标

本报告针对当前工程中“图像去模糊 + 去畸变链路基本失效”的问题进行零信任复核，重点回答两个问题：

1. 失效是否来自某个单独 bug，还是来自系统性设计缺陷。
2. 哪个环节最先出现异常，并最终导致训练与测试都无法形成有效恢复能力。

---

## 2. 审查范围

本次审查覆盖以下核心文件：

- [pipeline.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/pipeline.py)
- [run_v1_training.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_training.py)
- [run_v1_testing.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_testing.py)
- [conditional_iresnet.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/models/conditional_iresnet.py)
- [deblur_decoder.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/models/deblur_decoder.py)
- [calibration_encoder.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/models/calibration_encoder.py)
- [psf_operator.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/models/psf_operator.py)
- [tolerance_sampler.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/optics/tolerance_sampler.py)

同时检查以下数据目录：

- [SceneImages](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/resource/SceneImages)
- [DistortionBlur_test](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/resource/DistortionBlur_test)
- [training_session_20260404_133858](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/training_runs/training_session_20260404_133858)
- [training_session_20260404_143405](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/training_runs/training_session_20260404_143405)

---

## 3. 关键证据

### 3.1 当前采用的是“清晰图像 + 在线合成退化”的监督方式

- [run_v1_training.py:L55-L93](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_training.py#L55-L93) 的 `SceneImageDataset` 只加载单张清晰 RGB 图像，这一点本身并不是错误，因为当前训练定义就是从清晰场景图出发，经裁剪后作为前向退化与恢复监督的共同参考。
- 训练时的“畸变图 / 畸变模糊图 / 去模糊监督图 / 最终恢复监督图”确实是脚本内部在线合成得到的；这属于合成 paired supervision，而不是外部实拍 paired 数据。
- 测试阶段的畸变模糊输入可来自 [DistortionBlur](file:///V:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/resource/Testdataset/DistortionBlur)，其参考清晰图像可对照 [SceneImages](file:///V:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/resource/Testdataset/SceneImages)。

**修正后的结论：**
当前问题不在于“训练集必须外部显式成对存盘”或“只加载清晰图像就是错误”，而在于工程尚未把“在线合成退化参数、合成后的 paired 对应关系、训练集与测试集的一致性约束”做成可审计、可回放、可量化验证的闭环。

### 3.2 V1 中条件向量为常量，属于固定镜头处方设定

- [pipeline.py:L94-L97](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/pipeline.py#L94-L97) 中，`single_calib_vector` 被直接 `repeat(batch_size, 1)`。
- [tolerance_sampler.py:L16-L22](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/optics/tolerance_sampler.py#L16-L22) 中，`ToleranceSampler.sample()` 永远返回全零公差扰动。

这意味着：

- 同一轮训练中所有图像使用同一个标定向量；
- 所有 batch 使用同一个固定的公差状态；
- FiLM 条件基本不随输入图像变化。

**修正后的结论：**
在当前 V1 “只考虑原始无公差镜头处方”的前提下，条件向量近似常量本身不是逻辑错误。此时系统目标本来就可以退化为“学习一个特定于镜头处方的固定恢复映射”。真正的问题在于：既然条件分支没有提供额外样本信息，那么恢复能力就几乎完全取决于固定恢复器本身的前向退化真实性、网络表达能力以及训练/测试分布一致性。

### 3.3 原始 FiLM / ConditionalIResNet 实现存在显著表达瓶颈

- 原始实现中，FiLM 条件只以全局均值形式进入坐标场网络，条件信息利用率很低。
- 原始坐标场网络本质上只是一个极小的逐点 MLP，难以充分表达镜头畸变中的径向项、切向项以及高阶空间变化。

这意味着：

- 原本高维条件信息被严重压缩；
- 网络几乎无法表达复杂的空间变化畸变；
- 所有图像共享一套非常低自由度的坐标场调制方式。

**实测证据：**

- 目标畸变场偏移量约为：
  - 均值 `0.00476`
  - 最大值 `0.02720`
- 训练后预测畸变场偏移量约为：
  - 均值 `0.00232`
  - 最大值 `0.00706`

说明网络学到的畸变场幅度明显偏小，处于“弱畸变、近恒等”的状态。

**本轮已实施修复：**

- [film.py:L19-L80](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/models/film.py#L19-L80) 已升级为“共享主干 + 多头输出”的 FiLM 生成器。新的实现不再只生成一组弱条件，而是按残差块输出 `gamma / beta / gate / global_context`：
  - `gamma` 采用 $1 + \Delta\gamma$ 的恒等保持形式输出；
  - `beta` 用于逐层平移调制；
  - `gate` 用于控制每个可逆残差块允许注入的最大残差能量；
  - `global_context` 作为样本级全局几何偏置，补充镜头处方的整体状态信息。
- 新版 FiLM 生成器在初始化上显式约束为“近恒等调制”：
  - `gamma_head`、`beta_head` 零初始化；
  - `gate_head.bias = -6.0`，使训练初期门控极小；
  - `context_head` 零初始化；
  这样做的目的，是避免条件分支在训练初期把可逆残差映射直接推离稳定工作区。
- [conditional_iresnet.py:L13-L253](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/models/conditional_iresnet.py#L13-L253) 已按 `neuroLens` 中 iResNet / `InvertibleResBlockLinear` 的思路重构为真正的条件可逆残差网络：
  - 新增 `_LipBoundedPosEnc`，对二维坐标施加 Lipschitz 有界的多频率位置编码；
  - 新增 `_ConditionedInvertibleResidualBlock`，采用 $y = x + g(x)$ 的残差式可逆构造；
  - 输入层与隐藏层采用 `spectral_norm`，借此约束 Lipschitz 常数；
  - 逆过程不再是原先的“共享小 MLP 近似逆”，而是对每个残差块显式执行固定点逆迭代；
  - 正向与逆向都采用分块点集计算，以降低 1024 及更高分辨率网格下的内存峰值。
- 当前这一版的实现重点，不再是“用极小网络拟合一个弱坐标残差”，而是：
  - 用有界位置编码提升高阶几何表达；
  - 用多块可逆残差结构维持正逆映射的一致性；
  - 用逐块 FiLM 条件调制把镜头处方信息真正注入每一级几何变换。
- 同时已补充配套验证：
  - 单元测试已加入 `forward_grid` / `inverse_grid` 一致性检查；
  - 编译检查与前向烟雾测试已通过；
  - 因结构升级，训练/测试脚本已支持“仅加载形状兼容参数”的 checkpoint 兼容加载方式。
- 该问题的“代码层修复”已经完成，但旧训练权重仍对应旧结构，因此恢复性能是否真正提升，仍需基于新结构重新训练后，再结合 PSNR / SSIM / LPIPS、畸变场误差和中间结果可视化做量化验证。

### 3.4 原始去模糊支路容量不足，但当前代码已完成第一轮结构升级

- 原始 `DecoderDeblur` 的判断仍然成立：它最初只是一个浅层两卷积残差修补器，条件注入能力弱、有效感受野小、几乎不具备处理强模糊和复杂模糊的能力。
- 但当前代码已经不再是原始版本。[deblur_decoder.py:L8-L264](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/models/deblur_decoder.py#L8-L264) 已完成第一轮工程级重构：
  - 从单尺度浅层网络升级为编码器-瓶颈-解码器三段式多尺度结构；
  - 在高分辨率、中分辨率和瓶颈层都引入了多个 `_ResidualAttentionBlock`；
  - 条件分支不再只是单层偏置，而是通过 `_LatentModulation` 逐块输出 `gamma / beta / gate`；
  - 同时加入 `_ChannelAttention` 与 `_SpatialAttention`，增强对模糊边缘与纹理区域的自适应恢复能力；
  - 最终仍保持 `blurred_image + residual` 的物理友好形式，但残差分支的深度、条件表达和恢复力度都已显著增强。
- 训练侧也已同步更新。[run_v1_training.py:L433-L480](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_training.py#L433-L480) 与 [run_v1_training.py:L483-L522](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_training.py#L483-L522) 中，去模糊阶段和联合阶段都已不再只依赖逐像素 L1，而是额外引入多尺度感知损失：
  - `deblur_l1_loss + 0.20 * deblur_perceptual_loss`
  - `restore_l1_loss + 0.10 * restore_perceptual_loss`
- 这里的感知损失并非依赖外部预训练 VGG，而是采用可复现的 `_MultiScalePerceptualLoss`，用多尺度亮度、Sobel 梯度和 Laplacian 高频联合约束去模糊结果的结构质量。

**修正后的结论：**

- “去模糊支路性能不足”这一问题在原始实现中确实成立；
- 但从当前代码状态看，这一问题已经完成第一轮结构层和损失层修复；
- 现在剩余的不再是“结构明显过弱”，而是需要通过重新训练来验证：
  - 新版多尺度注意力去模糊器是否真正提升了恢复能力；
  - 感知损失是否显著改善边缘、纹理和高频结构；
  - 在真实测试图上是否仍然存在“输出只是轻微增强版输入”的问题。

### 3.5 PSF 建模与真实模糊严重不匹配

- [psf_operator.py:L18-L74](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/models/psf_operator.py#L18-L74) 使用的是极简二维高斯核卷积。
- 该实现是：
  - 空间不变
  - 各向同性
  - 单核卷积
- 但真实光学系统的 PSF 往往具有：
  - 空间变化
  - 场点相关
  - 非对称结构
  - 像差耦合

**结论：**
训练阶段使用的模糊退化模型与测试阶段真实模糊图像分布之间存在明显模型失配。

### 3.6 测试阶段沿用与训练阶段一致的标定条件链

- [run_v1_testing.py:L168-L257](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_testing.py#L168-L257) 现已新增 `_recompute_calibration_from_saved_checkerboards(...)`，测试阶段会显式基于保存好的标定板数据重新执行角点检测与 `cv2.calibrateCamera(...)`。
- [run_v1_testing.py:L260-L281](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_testing.py#L260-L281) 中的 `_build_inverse_grid` 依然不是从测试输入图像内容本身反推畸变，而是调用 `_estimate_calibration_vector()` 取出当前模型缓存的标定向量，再经 `state_encoder -> FiLM -> ConditionalIResNet` 生成 `latent` 与 `inverse_grid`。
- 但当前缓存中的标定向量，已经不再来自 checkpoint 复用，而是来自测试入口重新执行的传统相机标定流程，见 [run_v1_testing.py:L412-L423](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_testing.py#L412-L423)。
- 这使得测试阶段在方法学上与训练阶段保持一致：训练和测试都基于同一套标定板数据与同一条标定链路。用户指定的标定依据为：
  - [checkerboard_render_validation.json](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/checkerboard_render_validation.json)
  - [image](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/image)

这意味着：

- 测试阶段并不是“错误地绕过标定条件链”，而是显式重新执行了与训练阶段一致的标定状态恢复流程；
- 在 V1 固定镜头处方设定下，所有测试图共享同一套 `latent` 与 `inverse_grid` 本身是允许的；
- 当前更值得警惕的问题不在于“为什么没有重新标定”，而在于“这套由标定板恢复的固定镜头状态，是否足以支撑对真实测试退化的有效恢复”。

**修正后的结论：**
原先把这一环节表述为“固定模板去模糊 + 固定模板去畸变”过于武断。根据当前代码实现，更准确的说法应当是：**测试阶段已经显式重新执行了与训练阶段一致的标定驱动条件链，这在 V1 固定镜头处方设定下是合理的；当前仍待验证的是，这一重新标定得到的固定镜头状态与测试退化分布之间是否足够匹配。**

### 3.7 原始零输入测试未通过，但当前代码已完成零响应修复

原始审查时，对零输入张量执行前向，得到结果：

- `distorted_image` 最大值：`0.0`
- `blurred_image` 最大值：`0.0`
- `deblurred_distorted_image` 最大值：`0.00495`
- `restored_image` 最大值：`0.00495`

这说明当时恢复支路仍带有偏置泄漏路径。

**本轮已实施修复：**

- [deblur_decoder.py:L54-L103](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/models/deblur_decoder.py#L54-L103) 中，条件调制模块 `_LatentModulation` 已把 `gate` 的初始偏置压到极小值，避免去模糊残差块在零输入时注入无物理依据的响应。
- [deblur_decoder.py:L106-L229](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/src/tolerance_aware_neurolens_v1/models/deblur_decoder.py#L106-L229) 中，关键卷积层 bias 已统一做零初始化，减少偏置泄漏来源。
- [run_v1_training.py:L515-L595](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_training.py#L515-L595) 中，去模糊阶段与联合阶段已加入 `zero_response_loss`，把“零输入应输出零响应”纳入显式训练约束。
- [test_v1_framework.py:L92-L103](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/tests/test_v1_framework.py#L92-L103) 已新增零输入单元测试。

**修复后验证结果：**

- `zero_distorted_max = 0.0`
- `zero_blurred_max = 0.0`
- `zero_deblurred_max = 0.0`
- `zero_restored_max = 0.0`

**修正后的结论：**
“零输入泄漏”在原始实现中确实存在，但当前代码已完成结构层与训练约束层修复；就现有烟雾测试和单元测试结果看，零响应问题已经解决。

### 3.8 原始训练日志显示损失长期平台化，当前已完成优化链修复

- [epoch_log.jsonl](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/training_runs/training_session_20260404_133858/logs/epoch_log.jsonl) 中：
  - 第 201 轮 `avg_total_loss ≈ 0.964363`
  - 第 202 轮 `avg_total_loss ≈ 0.965173`
  - 第 203 轮 `avg_total_loss ≈ 0.962797`
  - 第 204 轮 `avg_total_loss ≈ 0.963227`
  - 第 205 轮 `avg_total_loss ≈ 0.963161`

同时：

- `avg_deblur_loss ≈ 0.465`
- `avg_restore_loss ≈ 0.465`

说明原始训练流程几乎没有实质下降。

**本轮已实施修复：**

- [run_v1_training.py:L298-L377](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_training.py#L298-L377) 已把原先“手写极简 SGD”替换为无外部依赖的 AdamW-like 优化器实现，保留一阶/二阶矩估计与权重衰减能力，同时规避当前环境下 `torch.optim.AdamW` 的导入循环问题。
- [run_v1_training.py:L623-L689](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_training.py#L623-L689) 已加入：
  - 余弦退火学习率；
  - 梯度裁剪；
  - `learning_rate` 与 `gradient_norm` 日志记录；
  - 去模糊与联合阶段的零响应约束。
- 对新版优化链做 5 步去模糊烟雾优化验证，损失序列为：
  - `0.311342`
  - `0.310975`
  - `0.310594`
  - `0.310247`
  - `0.310092`
- 对应 `loss_drop ≈ 0.00125`，说明在当前代码状态下，优化过程已不再是“完全卡死不动”的平台化状态。

**修正后的结论：**
“损失长期平台化”在原始训练实现中确实成立，但当前代码已经完成第一轮优化链修复。是否能在完整训练中显著改善最终恢复效果，仍需基于新结构、新损失和新优化器重新训练后做全量量化验证。

---

## 4. 根本原因列表

按“最先出问题的环节”排序，根本原因如下。

### 根因 1：在线合成监督链路缺少可审计闭环

这是最早发生的异常，也是后续所有问题的源头。

- 训练集以清晰图像为监督基准，这一设定本身可以成立；
- 模糊/畸变标签由工程内部在线合成，这一设定本身也可以成立；
- 但当前没有把每张样本对应的退化参数、PSF、畸变场、恢复监督关系显式落盘并审计；
- 也没有建立训练合成分布与测试数据分布之间的一致性核查机制。

结果是：

- 一旦合成模型与真实测试分布不一致，训练目标就不再可信；
- 即使训练逻辑名义上存在 paired supervision，也无法证明“当前监督对”和“测试恢复目标”处于同一物理分布。

### 根因 2：V1 条件分支在固定处方设定下没有形成有效信息增益

- 标定向量对所有样本固定；
- 公差扰动始终为零；
- FiLM 条件被压缩成两个均值标量；
- 在 V1 固定镜头处方设定下，这会使条件分支退化为近似常量分支。

结果是：

- 这并不自动构成错误，因为固定镜头处方下本就允许学习镜头特定的恢复映射；
- 但它意味着系统成败不再依赖条件建模，而几乎完全压到“固定恢复器是否足够强、退化模型是否足够真、训练/测试是否同分布”这三个问题上。

### 根因 3：退化模型过度简化，训练分布与测试分布严重失配

- 训练中的 PSF 只是极简高斯核；
- 测试图像是外部提供的真实或更复杂的模糊畸变图；
- 工程中没有验证两者退化参数是否一致。

结果是：

- DecoderDeblur 学到的是“去一个极简高斯模糊”的能力；
- 而不是“去测试集真实模糊”的能力。

### 根因 4：原始网络容量和结构不足以完成目标任务

- ConditionalIResNet 过于极简；
- DecoderDeblur 过于浅层；
- 条件注入方式几乎没有空间建模能力；
- 去模糊只允许微小残差修正。

结果是：

- 即使训练稳定，也只能得到轻微变化的输出；
- 不可能完成明显的去模糊和去畸变恢复。

### 根因 5：训练与推理缺少强制性的量化闭环

当前工程缺少：

- PSNR / SSIM / LPIPS 自动统计
- 输入 / 输出 / 标签三联图自动导出
- 训练中间结果定量告警
- 损失逐项一致性断言

结果是：

- 模型实际上已经失效，但训练流程仍可“正常结束”；
- 直到人工查看图像，才发现恢复功能几乎不存在。

---

## 5. 最终结论

当前工程“完全无法有效去模糊、去畸变”的**根本原因不是某一个单点 bug**，而是以下四类问题叠加：

1. **在线合成监督链路没有工程化闭环**
2. **V1 条件分支在固定处方设定下没有形成有效信息增益**
3. **退化仿真模型与测试数据严重失配**
4. **网络结构与损失设计不足以支撑任务目标**

其中，**最先出现异常的环节是监督闭环的审计机制缺失**：  
工程虽然采用了“清晰图像 → 在线合成退化 → 恢复监督”的训练思路，但没有真正建立“受控退化输入 ↔ 退化参数记录 ↔ 配对监督验证 ↔ 测试分布核查”的完整工程闭环，后续的去模糊和去畸变支路因此建立在一个不可充分验证的监督体系之上。

---

## 6. 本轮修复进展

本轮已经完成以下工程级修复：

1. 已重构 FiLM 生成器，使其输出逐块调制参数而非单层低容量仿射参数
2. 已重构 ConditionalIResNet，使其具备更强的坐标基表达能力与逐层条件调制能力
3. 已加入分块前向机制，降低高分辨率网格推理时的内存压力
4. 已补充兼容 checkpoint 加载逻辑，允许在结构升级后安全跳过形状不匹配的旧参数
5. 已重新运行单元测试、编译检查与前向烟雾测试，当前代码可运行

当前仍未完成的是：

1. 基于新结构重新完整训练
2. 在训练集、测试集上重新导出恢复结果
3. 重新计算 PSNR / SSIM / LPIPS 与畸变场误差
4. 判断新结构是否真正消除了“弱畸变、弱恢复”的失效现象

因此，关于“网络结构容量不足”这一根因，目前状态应更新为：**代码结构已完成第一轮修复，效果层验证仍待重训闭环确认。**

---

## 7. 后续建议

建议下一阶段按以下顺序重构：

1. 先建立严格成对数据集与 train/val/test 审计器
2. 显式保存每张图对应的退化参数、PSF、畸变场和标签
3. 引入真正的量化指标：PSNR / SSIM / LPIPS
4. 把 DecoderDeblur 升级为具有多尺度结构的去模糊网络
5. 基于新版逐层 FiLM 条件坐标场网络重新训练，并量化验证其是否真正提升畸变恢复能力
6. 在测试阶段加入权重校验、输入-标签对齐验证和可视化审查
