# ToleranceAwareNeuroLens-v1.0 脚本操作手册

## 1. 文档用途

本文档用于说明以下四个脚本的使用方法、输入输出关系、推荐运行命令以及命令行参数含义：

- `v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\scripts\run_v1_demo.py`
- `v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\scripts\run_v1_training.py`
- `v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\scripts\validate_checkerboard_rendering.py`
- `v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\scripts\run_v1_testing.py`

这三个脚本分别承担：

- `run_v1_demo.py`：最小可运行前向验证
- `run_v1_training.py`：完整训练流程入口
- `validate_checkerboard_rendering.py`：棋盘格渲染与标定素材完整性验证
- `run_v1_testing.py`：测试集去模糊与去畸变推理入口

---

## 2. 运行前准备

### 2.1 工作目录

建议先进入工程根目录：

```bash
cd /d v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0
```

如果直接在 Trae/IDE 内运行，也建议确保当前工作目录是：

```text
v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0
```

### 2.2 关键数据位置

#### 场景图像

训练所用高清 RGB 场景图像目录：

```text
v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\resource\SceneImages
```

#### 标定板渲染与验证结果

传统相机标定所依赖的棋盘格渲染结果目录：

```text
v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result
```

其中最关键的文件是：

```text
v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\checkerboard_render_validation.json
```

该文件记录了：

- 棋盘格设计参数
- 标定板位置、距离、倾斜的抽样设计
- 每张渲染图的路径
- 角点检测结果
- 完整性检查结果

### 2.3 推荐先后顺序

建议按下面顺序操作：

1. 先运行 `validate_checkerboard_rendering.py`
2. 确认 `result/image` 与 `checkerboard_render_validation.json` 正常生成
3. 再运行 `run_v1_demo.py` 检查主链路前向是否可用
4. 最后运行 `run_v1_training.py` 做完整训练
5. 训练完成后运行 `run_v1_testing.py` 处理测试集畸变模糊图像

---

## 3. `run_v1_demo.py` 操作说明

对应文件：

- [run_v1_demo.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_demo.py)

### 3.1 脚本作用

这个脚本用于执行一次**最小前向验证**。  
它不会训练模型，而是直接：

1. 构建 `ExperimentConfig`
2. 实例化 `ToleranceAwareNeuroLensV1`
3. 随机生成一张输入图像张量
4. 跑通主链路前向
5. 在终端打印关键输出张量尺寸

它的核心用途是检查：

- 主框架能否顺利实例化
- 标定模块、畸变模块、PSF 模块、去模糊模块是否能被完整串联
- 输出张量尺寸是否符合设计预期

### 3.2 运行命令

```bash
python scripts/run_v1_demo.py
```

### 3.3 命令行参数

这个脚本**没有命令行参数**。

也就是说，它的输入完全由脚本内部默认配置决定：

- 使用 `ExperimentConfig()` 默认配置
- 使用默认镜头文件
- 使用默认传感器配置
- 使用随机生成的输入图像

### 3.4 预期输出

运行后终端会打印类似信息：

```text
=== ToleranceAwareNeuroLens-v1.0 Demo ===
calib_vector shape: ...
target_distorted_grid shape: ...
predicted_distorted_grid shape: ...
blurred_image shape: ...
restored_image shape: ...
ray tracer backend: ...
```

这些输出的意义如下：

- `calib_vector shape`：传统标定恢复的 9 维标定向量批尺寸
- `target_distorted_grid shape`：光学前端生成的目标畸变坐标场尺寸
- `predicted_distorted_grid shape`：ConditionalIResNet 预测的畸变坐标场尺寸
- `blurred_image shape`：PSF 模糊后的图像尺寸
- `restored_image shape`：最终恢复图像尺寸
- `ray tracer backend`：当前光学前端后端标识

### 3.5 适用场景

建议在以下情况下优先运行这个脚本：

- 刚拉起工程，想检查依赖是否正常
- 修改了 `pipeline.py` 后，想先做一次轻量级冒烟测试
- 修改了模型模块，但还不想进入完整训练

---

## 4. `validate_checkerboard_rendering.py` 操作说明

对应文件：

- [validate_checkerboard_rendering.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/validate_checkerboard_rendering.py)

### 4.1 脚本作用

该脚本用于验证**棋盘格标定板渲染是否可以作为传统相机标定素材**。  
它做的事情不是训练，而是建立高质量标定数据集。

主要流程包括：

1. 加载默认实验配置
2. 设置镜头、棋盘格尺寸和工作距离
3. 按“位置、距离、倾斜”三类策略构建标定板摆放设计
4. 搜索满足完整成像约束的实际姿态
5. 渲染棋盘格图像
6. 进行角点检测
7. 生成 overlay 检查图
8. 输出 JSON 统计说明

### 4.2 运行命令

```bash
python scripts/validate_checkerboard_rendering.py
```

### 4.3 命令行参数

这个脚本**没有命令行参数**。

脚本内部写死了当前版本的关键设置，包括：

- 镜头文件
- 棋盘格单格尺寸
- 初始工作距离
- 标定板分层抽样设计

这些默认设置位于：

- [validate_checkerboard_rendering.py:L404-L412](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/validate_checkerboard_rendering.py#L404-L412)

### 4.4 当前内部默认配置

当前脚本默认使用：

- 镜头文件：`ef35mm_f2.0.json`
- 棋盘格单格尺寸：`60.0 mm`
- 初始参考距离：`1200.0 mm`
- 位置、距离、倾斜三类分层抽样设计：22 组

关键位置可见：

- [validate_checkerboard_rendering.py:L91-L137](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/validate_checkerboard_rendering.py#L91-L137)
- [validate_checkerboard_rendering.py:L467-L543](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/validate_checkerboard_rendering.py#L467-L543)

### 4.5 输出内容

运行后会生成两类结果。

#### 1）渲染图像与 overlay 图

输出目录：

```text
v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\image
```

其中包括：

- `view_XX.png`：渲染后的棋盘格图像
- `view_XX_overlay.png`：叠加角点标记和外边界后的检查图像

#### 2）验证说明 JSON

输出文件：

```text
v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\checkerboard_render_validation.json
```

该文件记录：

- 标定板摆放设计
- 镜头设定
- 传感器设定
- 场景设定
- 棋盘格设定
- 每张图的姿态参数
- 角点检测误差
- 完整性检查结果

### 4.6 如何判断运行成功

终端中会打印类似：

```text
=== 棋盘格渲染验证完成 ===
渲染结果目录: ...
说明 JSON: ...
满足三分之一尺寸要求的视图数: 22/22
角点检测成功视图数: 22/22
```

建议重点检查：

- `角点检测成功视图数` 是否等于总视图数
- `checkerboard_render_validation.json` 中 `是否全部完整落在传感器范围内` 是否为 `true`
- overlay 图中真值角点与检测角点是否对齐

### 4.7 适用场景

建议在以下情况运行：

- 修改了光学前端渲染逻辑
- 修改了棋盘格尺寸或工作距离
- 修改了传感器参数
- 准备重新生成标定素材数据

---

## 5. `run_v1_training.py` 操作说明

对应文件：

- [run_v1_training.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_training.py)

### 5.1 脚本作用

这个脚本是当前工程的**完整训练入口**。  
它会将以下流程真正串联起来：

1. 读取场景图像
2. 读取棋盘格验证 JSON
3. 基于渲染好的标定板图像重新执行传统相机标定
4. 得到 9 维标定向量
5. 用标定向量驱动公差状态编码器
6. 生成 FiLM 条件参数 $(\gamma,\beta)$
7. 训练 ConditionalIResNet 学习畸变坐标场
8. 对场景图像生成畸变图像
9. 再经 PSF 模糊生成畸变模糊图像
10. 训练 DecoderDeblur 恢复畸变清晰图
11. 再通过 inverse grid 做去畸变恢复
12. 输出训练结果与中间图像

### 5.2 训练阶段

当前脚本按三阶段训练：

#### 阶段 A：畸变支路训练

目标：

- 让 `predicted_distorted_grid` 接近 `target_distorted_grid`
- 让网络产生的畸变图接近物理前端生成的目标畸变图
- 同时约束逆映射恢复质量

#### 阶段 B：去模糊支路训练

目标：

- 让 `DecoderDeblur` 从畸变模糊图恢复到畸变清晰图

#### 阶段 C：联合训练

目标：

- 联训编码器、FiLM、ConditionalIResNet 和 Decoder
- 同时优化：
  - 坐标场误差
  - 畸变图误差
  - 去模糊误差
  - 最终恢复误差

### 5.3 基本运行命令

#### 1）按默认参数运行

```bash
python scripts/run_v1_training.py
```

#### 2）轻量烟雾测试

```bash
python scripts/run_v1_training.py --image-size 96 --batch-size 1 --max-images 2 --epochs-distortion 1 --epochs-deblur 1 --epochs-joint 1 --snapshot-interval 1 --num-workers 0
```

#### 3）只跑推理输出，不做训练

```bash
python scripts/run_v1_training.py --image-size 96 --batch-size 1 --max-images 1 --epochs-distortion 0 --epochs-deblur 0 --epochs-joint 0 --num-workers 0
```

#### 4）基于已有 `model_final.pt` 做断点续训

```bash
python scripts/run_v1_training.py --device cuda --image-size 1024 --batch-size 3 --epochs-distortion 0 --epochs-deblur 0 --epochs-joint 5 --learning-rate 5e-4 --num-workers 4 --snapshot-interval 10 --resume-checkpoint "v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\training_runs\training_session_20260404_011005\checkpoints\model_final.pt"
```

### 5.4 命令行参数详解

脚本参数由 [run_v1_training.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_training.py) 中的命令行解析器定义。

下面逐项解释。

#### `--scene-dir`

作用：

- 指定训练所使用的高清 RGB 场景图像目录

默认值：

```text
v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/resource/SceneImages
```

示例：

```bash
python scripts/run_v1_training.py --scene-dir "V:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/resource/SceneImages"
```

#### `--validation-json`

作用：

- 指定棋盘格渲染验证说明文件
- 脚本会从这个 JSON 中读取棋盘格图像路径，并重新执行传统相机标定

默认值：

```text
v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/checkerboard_render_validation.json
```

示例：

```bash
python scripts/run_v1_training.py --validation-json "V:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/checkerboard_render_validation.json"
```

#### `--output-root`

作用：

- 指定训练结果总输出目录
- 每次运行会在该目录下自动建立新的 `training_session_时间戳` 子目录

默认值：

```text
v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/training_runs
```

示例：

```bash
python scripts/run_v1_training.py --output-root "V:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/training_runs"
```

#### `--image-size`

作用：

- 指定训练时输入图像的缩放尺寸
- 场景图像会先中心裁剪，再缩放为 `image_size x image_size`

默认值：

```text
256
```

影响：

- 值越大，保留细节越多，但显存/显卡压力越大
- 值越小，训练更快，更适合冒烟测试

示例：

```bash
python scripts/run_v1_training.py --image-size 256
```

#### `--batch-size`

作用：

- 指定每个 batch 的图像数量

默认值：

```text
2
```

建议：

- 显存充足可以增大
- 仅做测试时建议用 `1`

示例：

```bash
python scripts/run_v1_training.py --batch-size 1
```

#### `--max-images`

作用：

- 限制最多使用多少张场景图像
- 常用于快速调试或烟雾测试

默认值：

```text
None
```

即默认使用目录中的全部图像。

示例：

```bash
python scripts/run_v1_training.py --max-images 4
```

#### `--epochs-distortion`

作用：

- 指定阶段 A（畸变支路训练）的 epoch 数

默认值：

```text
2
```

示例：

```bash
python scripts/run_v1_training.py --epochs-distortion 5
```

#### `--epochs-deblur`

作用：

- 指定阶段 B（去模糊支路训练）的 epoch 数

默认值：

```text
2
```

示例：

```bash
python scripts/run_v1_training.py --epochs-deblur 5
```

#### `--epochs-joint`

作用：

- 指定阶段 C（联合训练）的 epoch 数

默认值：

```text
3
```

示例：

```bash
python scripts/run_v1_training.py --epochs-joint 10
```

#### `--learning-rate`

作用：

- 指定参数更新步长

默认值：

```text
0.001
```

说明：

- 当前脚本内部采用手写的极简 SGD 更新，因此这个值直接控制每次更新幅度

示例：

```bash
python scripts/run_v1_training.py --learning-rate 0.0005
```

#### `--num-workers`

作用：

- 指定 `DataLoader` 的并行加载线程数

默认值：

```text
0
```

说明：

- Windows 环境下为了减少多进程加载带来的复杂性，默认取 0

示例：

```bash
python scripts/run_v1_training.py --num-workers 0
```

#### `--seed`

作用：

- 指定随机种子

默认值：

```text
42
```

用途：

- 便于减少不同运行之间的波动，提高实验复现性

示例：

```bash
python scripts/run_v1_training.py --seed 123
```

#### `--device`

作用：

- 指定训练设备

默认值：

```text
auto
```

可选理解：

- `auto`：自动优先选 CUDA，否则回退 CPU
- `cpu`：强制使用 CPU
- `cuda`：强制使用 CUDA

示例：

```bash
python scripts/run_v1_training.py --device cpu
```

#### `--snapshot-interval`

作用：

- 指定每隔多少个全局 epoch 保存一次中间结果快照
- 同时最后一轮也会强制保存一次

默认值：

```text
10
```

保存内容包括：

- `result_000_cropped_inputs`
- `result_001_distorted_images`
- `result_002_blurred_images`
- `result_003_deblurred_images`
- `result_004_restored_images`
- 对应轮次的 checkpoint

示例：

```bash
python scripts/run_v1_training.py --snapshot-interval 10
```

#### `--resume-checkpoint`

作用：

- 从已有的 `model_final.pt` 或阶段性 checkpoint 恢复模型参数
- 适用于继续训练或仅重新导出中间结果

默认值：

```text
None
```

说明：

- 若提供该参数，脚本会优先使用 checkpoint 中保存的模型参数、标定向量和训练上下文
- 这通常用于：
  - 继续训练若干轮
  - 修复代码后重新导出 `result_003_deblurred_images`、`result_004_restored_images`
  - 只做推理而不继续训练

示例：

```bash
python scripts/run_v1_training.py --epochs-distortion 0 --epochs-deblur 0 --epochs-joint 5 --resume-checkpoint "v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\training_runs\training_session_20260404_011005\checkpoints\model_final.pt"
```

### 5.5 输出内容

每次运行后，会在 `output-root` 下生成一个带时间戳的训练会话目录，例如：

```text
v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\training_runs\training_session_20260404_003644
```

其中包含以下内容。

#### `result_000_cropped_inputs`

作用：

- 保存中心裁剪并缩放后真正进入训练的数据

这对于核对训练输入、定位数据预处理问题非常重要。

#### `result_001_distorted_images`

作用：

- 保存训练后由 ConditionalIResNet 作用于场景图像得到的畸变图像

这是你要求输出的第一组中间结果。

#### `result_002_blurred_images`

作用：

- 保存畸变图像再经过 PSF 模糊退化后得到的畸变模糊图像

这是你要求输出的第二组中间结果。

#### `result_003_deblurred_images`

作用：

- 保存 `DecoderDeblur` 对畸变模糊图的恢复结果

该目录可直接用于检查去模糊分支是否发生颜色塌缩、过平滑或伪影问题。

#### `result_004_restored_images`

作用：

- 保存 `inverse_grid` 去畸变之后的最终恢复图像

这是整个“去模糊 + 去畸变”链路的最终输出。

#### `snapshots`

作用：

- 保存每 `snapshot_interval` 轮和最后一轮的阶段快照

每个快照目录下包含：

- `result_000_cropped_inputs`
- `result_001_distorted_images`
- `result_002_blurred_images`
- `result_003_deblurred_images`
- `result_004_restored_images`
- 对应轮次的 checkpoint

#### `logs/epoch_log.jsonl`

作用：

- 按**每一轮**追加记录训练日志

记录内容包括：

- 当前阶段
- 阶段内 epoch
- 全局 epoch
- 各项损失的 epoch 平均值
- 若该轮触发快照，则记录快照路径和 checkpoint 路径

#### `checkpoints/model_final.pt`

作用：

- 保存训练后的模型参数和实验上下文

#### `training_summary.json`

作用：

- 保存脚本参数
- 保存实验配置
- 保存标定向量
- 保存标定元数据
- 保存训练损失历史
- 保存输出文件位置
- 保存续训信息 `resume_metadata`

### 5.6 如何判断运行成功

终端会打印类似：

```text
=== ToleranceAwareNeuroLens-v1.0 Training Completed ===
device: ...
scene images: ...
calibration views used: ...
cropped inputs: ...
distorted outputs: ...
blurred outputs: ...
deblurred outputs: ...
restored outputs: ...
training summary: ...
```

建议重点检查：

- `calibration views used` 是否大于等于 3
- `result_000_cropped_inputs` 是否已生成图像
- `result_001_distorted_images` 是否已生成图像
- `result_002_blurred_images` 是否已生成图像
- `result_003_deblurred_images` 是否已生成图像
- `result_004_restored_images` 是否已生成图像
- `logs/epoch_log.jsonl` 是否存在并持续记录
- `training_summary.json` 是否存在并可打开

---

## 6. `run_v1_testing.py` 操作说明

对应文件：

- [run_v1_testing.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_testing.py)

### 6.1 脚本作用

这个脚本用于对测试集中的**畸变模糊图像**执行两步推理：

1. 使用训练好的 `DecoderDeblur` 做去模糊
2. 使用 `inverse_grid` 做去畸变恢复

也就是说，这个脚本面向的是：

- 输入：已经带有畸变和模糊的测试图像
- 输出：去模糊结果、去畸变结果，以及必要的几何和元数据

### 6.2 测试集位置

默认测试集目录是：

```text
v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\resource\DistortionBlur_test
```

当前测试集中的图像尺寸为：

- `1024 x 1024`

并且文件名形如：

- `00007_00003_blurred.png`

### 6.3 基本运行命令

#### 1）按默认配置测试

```bash
python scripts/run_v1_testing.py
```

#### 2）显式指定设备

```bash
python scripts/run_v1_testing.py --device cuda --batch-size 1 --num-workers 0
```

#### 3）显式指定测试权重

```bash
python scripts/run_v1_testing.py --checkpoint "v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\training_runs\training_session_20260404_143405\checkpoints\model_final.pt"
```

#### 4）显式指定输入与输出目录

```bash
python scripts/run_v1_testing.py --input-dir "v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\resource\DistortionBlur_test" --output-dir "v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\testing"
```

### 6.4 命令行参数详解

#### `--input-dir`

作用：

- 指定测试集图像目录

默认值：

```text
v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/resource/DistortionBlur_test
```

说明：

- 目录内应为已经生成好的畸变模糊 RGB 图像
- 当前脚本默认读取其中的 `*.png`

示例：

```bash
python scripts/run_v1_testing.py --input-dir "v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\resource\DistortionBlur_test"
```

#### `--output-dir`

作用：

- 指定测试结果输出目录

默认值：

```text
v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/testing
```

示例：

```bash
python scripts/run_v1_testing.py --output-dir "v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\testing"
```

#### `--checkpoint`

作用：

- 指定测试时加载的模型权重文件

默认值：

```text
None
```

说明：

- 如果不提供，脚本会自动在 `result/training_runs` 下搜索最新的 `model_final.pt`
- 如果希望固定某个训练版本进行测试，建议显式指定该参数

示例：

```bash
python scripts/run_v1_testing.py --checkpoint "v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\training_runs\training_session_20260404_143405\checkpoints\model_final.pt"
```

#### `--batch-size`

作用：

- 指定测试推理时每个 batch 的图像数量

默认值：

```text
1
```

说明：

- 当前测试集图像是 `1024 x 1024`
- 如果显存充足，可以适当提高；若只追求稳妥，建议保持 `1`

示例：

```bash
python scripts/run_v1_testing.py --batch-size 1
```

#### `--num-workers`

作用：

- 指定 `DataLoader` 的并行加载线程数

默认值：

```text
0
```

说明：

- Windows 环境下默认保守设置为 `0`

示例：

```bash
python scripts/run_v1_testing.py --num-workers 0
```

#### `--device`

作用：

- 指定测试推理设备

默认值：

```text
auto
```

可选理解：

- `auto`：自动优先选 CUDA，否则回退 CPU
- `cpu`：强制使用 CPU
- `cuda`：强制使用 CUDA

示例：

```bash
python scripts/run_v1_testing.py --device cuda
```

### 6.5 输出内容

测试结果默认保存在：

```text
v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\testing
```

其中包括以下目录。

#### `result_000_input_blurred`

作用：

- 保存测试时实际读取的输入畸变模糊图像副本

#### `result_001_deblurred_images`

作用：

- 保存 `DecoderDeblur` 去模糊后的结果

#### `result_002_restored_images`

作用：

- 保存经过 `inverse_grid` 去畸变后的最终恢复图像

#### `result_003_geometry`

作用：

- 保存当前测试所用的几何场数据

当前包括：

- `predicted_distorted_grid.pt`
- `inverse_grid.pt`

#### `result_004_metadata`

作用：

- 保存测试摘要和元数据

当前包括：

- `testing_summary.json`

### 6.6 如何判断运行成功

终端会打印类似：

```text
=== ToleranceAwareNeuroLens-v1.0 Testing Completed ===
device: ...
checkpoint: ...
test images: ...
result_000_input_blurred: ...
result_001_deblurred_images: ...
result_002_restored_images: ...
testing summary: ...
```

建议重点检查：

- `result_001_deblurred_images` 是否已生成所有测试图像
- `result_002_restored_images` 是否已生成所有测试图像
- `result_003_geometry` 中是否生成 `predicted_distorted_grid.pt` 与 `inverse_grid.pt`
- `result_004_metadata/testing_summary.json` 是否存在并可读取

### 6.7 适用场景

建议在以下情况下运行：

- 完成模型训练后，想对测试集做统一推理
- 修复了 `DecoderDeblur` 或 `inverse_grid` 相关逻辑后，想重新导出测试结果
- 想对不同 checkpoint 的测试结果做横向比较

---

## 7. 推荐操作流程

下面给出一个推荐的完整操作顺序。

### 步骤 1：生成并验证标定板渲染结果

```bash
python scripts/validate_checkerboard_rendering.py
```

### 步骤 2：检查主链路最小前向

```bash
python scripts/run_v1_demo.py
```

### 步骤 3：执行轻量训练烟雾测试

```bash
python scripts/run_v1_training.py --image-size 96 --batch-size 1 --max-images 2 --epochs-distortion 1 --epochs-deblur 1 --epochs-joint 1 --snapshot-interval 1 --num-workers 0
```

### 步骤 4：执行完整训练

```bash
python scripts/run_v1_training.py --image-size 256 --batch-size 2 --epochs-distortion 2 --epochs-deblur 2 --epochs-joint 3 --snapshot-interval 10
```
### 步骤 5：执行“满负荷但可控”训练
```bash
python scripts/run_v1_training.py --device cuda --image-size 1024 --batch-size 1 --epochs-distortion 50 --epochs-deblur 50 --epochs-joint 100 --learning-rate 5e-4 --num-workers 4 --snapshot-interval 10

完整命令：
python -u scripts/run_v1_training.py --device cuda --image-size 1024 --batch-size 2 --epochs-distortion 50 --epochs-deblur 50 --epochs-joint 100 --learning-rate 5e-4 --num-workers 0 --snapshot-interval 10 --hidden-dim 48 --decoder-channels 12 --inverse-steps 3 --distortion-num-blocks 2 --distortion-internal-layers 2 --distortion-chunk-size 8192 --decoder-stage-blocks 1 --decoder-bottleneck-blocks 2 --decoder-refinement-blocks 1
```
### 步骤 6：挂载已有权重继续训练 5 轮
```bash
python scripts/run_v1_training.py --device cuda --image-size 1024 --batch-size 3 --epochs-distortion 0 --epochs-deblur 0 --epochs-joint 5 --learning-rate 5e-4 --num-workers 4 --snapshot-interval 10 --resume-checkpoint "v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\training_runs\training_session_20260404_011005\checkpoints\model_final.pt"
```
### 步骤 7：基于已有权重只做推理导出
```bash
python scripts/run_v1_training.py --device cpu --image-size 1024 --batch-size 1 --max-images 1 --epochs-distortion 0 --epochs-deblur 0 --epochs-joint 0 --num-workers 0 --resume-checkpoint "v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\training_runs\training_session_20260404_133858\checkpoints\model_final.pt"
```
### 步骤 8：对测试集执行去模糊与去畸变
```bash
python scripts/run_v1_testing.py --device cuda --checkpoint "v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\training_runs\training_session_20260404_143405\checkpoints\model_final.pt"
```
---

## 8. 常见问题

### 8.4 `run_v1_testing.py` 默认会加载哪个权重？

如果不显式提供 `--checkpoint`，脚本会在：

```text
v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\training_runs
```

下自动搜索**最新修改时间**的 `model_final.pt` 作为默认测试权重。

为了保证实验可追溯，建议在正式测试时始终显式指定：

```bash
python scripts/run_v1_testing.py --checkpoint "v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens-v1.0\result\training_runs\training_session_20260404_143405\checkpoints\model_final.pt"
```

### 8.5 `run_v1_testing.py` 会保存哪些“必要结果”？

除去模糊图像和去畸变图像外，脚本还会额外保存：

- 输入畸变模糊图像副本
- `predicted_distorted_grid.pt`
- `inverse_grid.pt`
- `testing_summary.json`

这些文件用于后续：

- 复核输入输出是否一一对应
- 检查去畸变几何场是否合理
- 记录当前测试所使用的 checkpoint、设备和图像统计量

### 7.1 为什么训练脚本要重新做一次相机标定？

因为当前工程设计是：

- 畸变状态不能直接从光学前端“裸输出”给编码器
- 而应通过传统相机标定恢复成可观测标定向量

所以训练脚本会从已渲染好的棋盘格图像中重新提取角点，并调用 `cv2.calibrateCamera` 恢复标定向量。

### 7.2 为什么 `run_v1_training.py` 能在 `epochs=0` 时运行？

这是为了方便做：

- 数据通路检查
- 标定流程检查
- 中间结果输出检查

即使不训练，也能验证：

- 标定是否成功
- 前向推理是否可运行
- 输出目录是否正确生成

### 7.3 为什么 `validate_checkerboard_rendering.py` 没有命令行参数？

因为当前版本更强调“固定可复现的标定板设计方案”。  
因此位置、距离、倾斜的抽样规则被直接写在脚本内部，以保证生成的标定素材具有稳定一致性。

后续如果需要，我可以再帮你把这个脚本也扩展成支持命令行参数的版本。

---

## 9. 相关文件定位

### 脚本文件

- [run_v1_demo.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_demo.py)
- [run_v1_training.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_training.py)
- [validate_checkerboard_rendering.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/validate_checkerboard_rendering.py)
- [run_v1_testing.py](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/scripts/run_v1_testing.py)

### 关键输出目录

- [result](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result)
- [image](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/image)
- [checkerboard_render_validation.json](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/checkerboard_render_validation.json)
- [training_runs](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/training_runs)
- [testing](file:///v:/PythonProject/ComputingImaging/ToleranceAwareNeuroLens-v1.0/result/testing)
