# ToleranceAwareNeuroLens-v1.0 方案说明

## 1. 文档目的

本文档给出 `ToleranceAwareNeuroLens-v1.0` 的第一版可行方案，用于把“镜头公差导致的几何畸变”和“相机标定得到的可观测畸变状态”统一到一个可训练框架中，并进一步与 PSF 模糊建模、去模糊恢复、去畸变恢复结合起来，形成完整的容差感知图像恢复闭环。

该版本强调：

- 优先使用**相机标定结果**作为公差状态编码器的输入
- 通过 **FiLM 条件调制**控制 i-ResNet 的几何畸变映射
- 严格遵循前向退化顺序：
  - **先畸变**
  - **再 PSF 模糊**
  - **再去模糊**
  - **最后去畸变**
- 保持工程第一版“结构清晰、容易实现、可逐步升级”

---

## 2. 核心思想

本版本不直接让网络去学习“公差参数本体”，而是先通过相机标定把公差导致的几何变化投影到“可观测标定空间”，再由编码器学习这些标定量在公差变化下的连续结构。

但需要特别说明的是：

- 从完整理论框架看，驱动几何变化的上游变量可以记为真实公差状态
- 从第一版工程实现看，暂时**不引入随机公差扰动**
- 因此 V1 中先固定采用一组镜头光学参数 $\theta_{\text{optics}}$
- 后续版本再在该接口前加入随机公差采样器，把固定镜头扩展为“标称镜头 + 随机公差扰动”

因此，系统的关键假设是：

- 公差改变镜头结构
- 镜头结构改变成像几何
- 成像几何可通过相机标定参数被观测
- 标定参数在公差变化下形成连续流形
- 该连续流形可以被编码成潜变量 $c_t$
- $c_t$ 再通过 FiLM 生成条件参数 $(\gamma,\beta)$ 去调制 i-ResNet

可以把整个因果链写成：

$$
\theta_{\text{optics}} \rightarrow \phi_{\text{calib}} \rightarrow c_t \rightarrow (\gamma,\beta)
$$

其中：

- $\theta_{\text{optics}}$：V1 中固定使用的一组镜头光学参数
- $\phi_{\text{calib}}$：相机标定得到的可观测几何参数
- $c_t$：公差状态编码器输出的连续潜变量
- $(\gamma,\beta)$：FiLM 条件调制参数

如果写成后续可扩展版本，则上游关系可以进一步写成：

$$
\theta_{\text{optics}} + \Delta\theta_{\text{tol}} \rightarrow \phi_{\text{calib}} \rightarrow c_t \rightarrow (\gamma,\beta)
$$

其中 $\Delta\theta_{\text{tol}}$ 由后续版本的随机公差采样器产生；但在 V1 中默认：

$$
\Delta\theta_{\text{tol}} = 0
$$

这里最关键的思想是：

- 对去畸变任务而言，网络不需要先恢复“每片镜片偏了多少、厚了多少”
- 网络真正需要的是“当前镜头的几何畸变状态”
- 相机标定提供的正是这种几何状态的低维可观测代理

---

## 3. 系统总体结构

整个系统分为五个主模块：

1. 标定驱动的公差状态编码器
2. FiLM 条件生成器
3. 条件 i-ResNet 几何畸变映射器
4. PSF 模糊退化支路
5. Decoder-Deblur + i-ResNet 逆过程恢复支路

同时在工程接口层，第一版额外预留一个**未启用模块**：

- ToleranceSampler 接口

其作用不是在 V1 中真正参与训练，而是为后续版本保留“随机公差扰动 $\Delta\theta_{\text{tol}}$”的接入位置。

除了上述五个学习主模块外，当前 V1 工程实现还显式拆出了两个前端物理/标定模块：

1. StandaloneRayTracer
2. CheckerboardCalibrator

它们的职责分别是：

- `StandaloneRayTracer`：负责虚拟世界坐标系、棋盘格平面渲染、均匀网格追迹、传感器平面点采样和 PSF 估计
- `CheckerboardCalibrator`：负责根据多视图棋盘格渲染结果执行传统相机标定，恢复 $\phi_{\text{calib}}$

因此，当前 V1 的完整工程链路更准确地写成：

$$
\theta_{\text{optics}}
\rightarrow
\text{StandaloneRayTracer}
\rightarrow
\left\{
\text{checkerboard renders},\ G_{\text{dist}},\ \text{PSF}
\right\}
\rightarrow
\text{CheckerboardCalibrator}
\rightarrow
\phi_{\text{calib}}
\rightarrow
c_t
\rightarrow
(\gamma,\beta)
$$

其前向链路如下：

$$
\phi_{\text{calib}} \rightarrow c_t \rightarrow (\gamma,\beta)
$$

$$
G_{\text{dist}} = f_{\text{i-ResNet}}(G_{\text{ideal}};\gamma,\beta)
$$

$$
I_{\text{dist}} = \mathcal{W}(I_{\text{sharp}}, G_{\text{dist}})
$$

$$
I_{\text{blur-dist}} = \mathcal{P}_{c_t}(I_{\text{dist}})
$$

$$
\hat I_{\text{dist}} = D_{\text{deblur}}(I_{\text{blur-dist}})
$$

$$
\hat I_{\text{sharp}} = f_{\text{i-ResNet}}^{-1}(\hat I_{\text{dist}};\gamma,\beta)
$$

其中：

- $G_{\text{ideal}}$：理想坐标网格
- $G_{\text{dist}}$：畸变坐标网格
- $\mathcal{W}$：基于网格的图像 warp
- $\mathcal{P}_{c_t}$：状态相关的 PSF 模糊算子
- $D_{\text{deblur}}$：去模糊解码器

---

## 4. 各模块详细说明

### 4.1 公差状态编码器

#### 输入

第一版推荐直接使用相机标定结果作为输入向量：

$$
\phi_{\text{calib}} =
[f_x, f_y, c_x, c_y, k_1, k_2, p_1, p_2, k_3]
$$

可选增强项还包括：

- 重投影误差均值与方差
- 局部视场中的残差畸变统计
- 标定板多个姿态下的局部畸变偏差

当前 V1 的工程实现中，$\phi_{\text{calib}}$ 不是由 `StandaloneRayTracer` 直接输出，而是采用如下流程得到：

1. `StandaloneRayTracer.render_checkerboard(...)` 渲染多视图棋盘格
2. `CheckerboardCalibrator` 调用传统相机标定过程恢复内参和 Brown 畸变参数
3. 再把

$$
[f_x, f_y, c_x, c_y, k_1, k_2, p_1, p_2, k_3]
$$

送入编码器

这一步很重要，因为它保证了训练时使用的状态表征与真实拍摄实验中的可观测量一致。

#### 输出

编码器输出潜变量：

$$
c_t \in \mathbb{R}^{d}
$$

推荐第一版取：

- $d=32$ 或 $d=64$

#### 作用

它学习的是：

$$
\phi_{\text{calib}} \mapsto c_t
$$

不是：

$$
\theta_{\text{tol}} \mapsto c_t
$$

因此它编码的是“标定可观测几何状态”，而不是完整真实公差向量。

---

### 4.2 FiLM 条件生成器

由 $c_t$ 生成条件调制参数：

$$
(\gamma,\beta,g,h) = g_{\text{FiLM}}(c_t)
$$

其中：

- $\gamma$：逐层缩放
- $\beta$：逐层平移
- $g$：逐残差块门控强度
- $h$：样本级全局上下文向量

更新后的 V1 实现不再只输出一组全局 $\gamma,\beta$，而是为每个可逆残差块分别生成一组调制参数。  
若第 $l$ 个残差块的隐藏特征为 $z_l$，则其条件调制写成：

$$
\text{FiLM}_l(z_l) = \gamma_l(c_t)\odot z_l + \beta_l(c_t) + h(c_t)
$$

并通过一个小门控量控制残差注入强度：

$$
y_l = x_l + g_l(c_t)\cdot r_l(x_l; \gamma_l,\beta_l,h)
$$

这样设计的原因是：

1. 单一全局条件只适合极弱调制，不足以驱动多层几何映射器
2. 逐块条件参数更接近现代 FiLM 在深层网络中的使用方式
3. 用 $1 + \Delta\gamma$、小幅 $\beta$ 与小门控 $g_l$ 起步，可以让初始网络保持近恒等映射，从而降低可逆网络训练不稳定的风险

当前工程中的实现细节是：

- `FiLMConditionGenerator` 先用共享 MLP 主干提取高维条件语义
- 再分头输出每个残差块的 `gamma / beta / gate`
- 同时输出一个 `global_context`
- `gate` 在初始化时被压到接近零，确保网络初始近似恒等

---

### 4.3 条件 i-ResNet 几何畸变映射器

#### 输入

- 理想坐标网格 $G_{\text{ideal}}$
- 条件参数 $(\gamma,\beta,g,h)$

#### 输出

- 畸变坐标场 $G_{\text{dist}}$

#### 作用

它负责学习：

$$
G_{\text{dist}} = f_{\text{i-ResNet}}(G_{\text{ideal}};\gamma,\beta,g,h)
$$

也就是从“理想几何坐标”到“公差条件下真实畸变坐标”的映射。

这一步统一包含：

- 径向畸变
- 切向畸变
- 主点偏移
- 局部非线性坐标扭曲

在当前工程实现中，新的条件 i-ResNet 参考了 `neuroLens` 中逆残差网络的核心思想，但做了两点适配：

1. **可逆残差主结构沿用**  
   每个块都写成：

   $$
   y = x + r(x)
   $$

   并通过固定点迭代近似逆过程：

   $$
   x^{(k+1)} = y - r\left(x^{(k)}\right)
   $$

2. **把无条件残差块升级为条件残差块**  
   `neuroLens` 中的无条件 `InvertibleResBlockLinear` 主要解决二维射线坐标变换；  
   当前工程则在每个块内部加入 FiLM 调制，使其能够表达“由标定状态驱动的镜头几何映射”。

此外，当前实现还显式加入了有界位置编码，以增强对高阶畸变的表达能力。若二维坐标为 $(x,y)$，则送入残差块前先构造：

$$
\psi(x,y)=
\left[
\sin(2^k\pi x),\cos(2^k\pi x),\sin(2^k\pi y),\cos(2^k\pi y)
\right]_{k=0}^{K-1}
$$

并与原始坐标拼接后送入可逆残差块。  
这样做的物理动机是：镜头畸变虽然发生在二维坐标域，但其空间结构并不总是能被低阶多项式充分描述；引入受控频率基后，更容易表达场边高阶扭曲。

因此，当前条件 i-ResNet 的单块映射更准确地写成：

$$
y_l = x_l + g_l(c_t)\cdot \tanh\!\Big(W_l^{\text{out}}\,
\phi_l\big(\psi(x_l);\gamma_l,\beta_l,h\big)\Big)
$$

其中 $W_l^{\text{out}}$ 采用近零初始化，$g_l$ 为小门控量。  
这种设计兼顾了三点：

- 表达力：通过位置编码和多层谱归一化线性层增强高阶几何建模能力
- 稳定性：通过近零初始化与小门控维持初始近恒等
- 可逆性：通过残差形式与固定点迭代保留逆映射结构

在当前工程实现中，$G_{\text{dist}}$ 的真值来源与网络预测来源是分离的：

- 真值 $G_{\text{dist}}$：由 `StandaloneRayTracer.trace_grid(...)` 生成
- 预测 $\hat G_{\text{dist}}$：由条件 i-ResNet 生成

这样可以明确区分“物理前向监督”和“网络学习映射”，避免把标定结果和光学真值混在同一模块中。

由于 i-ResNet 可逆，因此它还能提供：

$$
G_{\text{ideal}} = f_{\text{i-ResNet}}^{-1}(G_{\text{dist}};\gamma,\beta,g,h)
$$

这就为最终去畸变恢复提供了天然结构支持。

---

### 4.4 PSF 模糊退化支路

该支路负责对“已经发生几何畸变的图像”施加模糊退化。

因此正确前向顺序为：

$$
I_{\text{sharp}} \rightarrow I_{\text{dist}} \rightarrow I_{\text{blur-dist}}
$$

而不是先模糊再畸变。

#### 原因

- 几何畸变先改变像素空间位置关系
- PSF 是在畸变后像面位置上发生的局部扩散
- 若顺序颠倒，会把模糊核施加在错误坐标系中

#### 第一版实现建议

第一版可以先采用：

- 局部空间变 PSF
- 或按视场分块的局部核

输入：

- 畸变图像 $I_{\text{dist}}$
- 当前状态对应的 PSF 参数或 PSF 核集合

输出：

- 畸变模糊图 $I_{\text{blur-dist}}$

当前 V1 的实际工程实现采用了“**光线追迹接口 + 轻量 PSF 近似**”的折中方案：

1. `StandaloneRayTracer.trace_psf(...)` 与 `trace_sensor_plane_psf_grid(...)` 负责提供不同视场位置的 PSF 采样接口
2. pipeline 当前从 `StandaloneRayTracer` 获取 PSF kernel
3. `PSFBlurOperator` 使用这些 kernel 对畸变图执行卷积退化

需要说明的是，当前 V1 中的 PSF 仍是为了保证框架可运行而采用的简化近似，还不是完整波动光学级别的真实 PSF 解算；但接口边界已经按后续升级方向搭建完成。

---

### 4.5 Decoder-Deblur

该模块负责从畸变模糊图中先恢复“仍然带畸变但已去模糊”的图像：

$$
\hat I_{\text{dist}} = D_{\text{deblur}}(I_{\text{blur-dist}})
$$

它的监督不是最终清晰无畸变图，而是：

$$
I_{\text{dist}}
$$

也就是“仅有几何畸变、没有 PSF 模糊”的图像。

这样做的好处是：

- 明确把“去模糊”和“去畸变”解耦
- 减少网络在单一步骤中同时学习两类退化逆过程的难度

---

### 4.6 i-ResNet 逆过程去畸变

在 Decoder-Deblur 输出 $\hat I_{\text{dist}}$ 后，再利用同一个条件状态 $(\gamma,\beta)$ 执行逆过程：

$$
\hat I_{\text{sharp}} = f_{\text{i-ResNet}}^{-1}(\hat I_{\text{dist}};\gamma,\beta)
$$

目标是恢复：

$$
I_{\text{sharp}}
$$

这使得整个恢复流程严格分为：

1. 去模糊
2. 去畸变

这比直接用单网络端到端恢复更容易保持物理解释性。

---

## 5. 第一版训练数据设计

建议每个训练样本组织成如下结构：

$$
\big(I_{\text{sharp}}, I_{\text{dist}}, I_{\text{blur-dist}}, \phi_{\text{calib}}, \text{PSF}, G_{\text{dist}}\big)
$$

其中：

- $I_{\text{sharp}}$：清晰无畸变图
- $I_{\text{dist}}$：经过 i-ResNet 几何映射后的畸变图
- $I_{\text{blur-dist}}$：畸变图再经过 PSF 退化后的图
- $\phi_{\text{calib}}$：相机标定参数向量
- $\text{PSF}$：当前公差条件下的 PSF 表征
- $G_{\text{dist}}$：畸变坐标场监督

### 5.1 畸变坐标场 $G_{\text{dist}}$ 如何获得

第一版若希望训练稳定、物理含义明确，最推荐采用“**仿真真值场 + 标定参数条件输入**”的方式构造 $G_{\text{dist}}$。

#### 当前版本固定决策

为避免后续工程实现分叉，`ToleranceAwareNeuroLens-v1.0` 第一版在工程落地时固定采用：

- **方案一：光学前向模型直接生成真值坐标场**

并明确约定：

- V1 不对 $\theta_{\text{optics}}$ 做随机公差扰动，当前默认使用固定镜头参数
- $G_{\text{dist}}$ 由独立的**光线追迹模块**生成
- 几何坐标场生成模块与后续的条件 i-ResNet 训练模块解耦
- 第一版光线追迹模块暂时采用 `v:\PythonProject\ComputingImaging\DeepLens` 中较简单、可快速验证的光学前向实现
- 待第一版验证成功后，再将该独立模块替换为更强的光线追迹方案，而不改动下游数据接口
- 为后续版本预留 `ToleranceSampler` 接口，但 V1 中该接口只保留占位，不实际采样随机公差

此外，当前代码实现还明确加入了：

- `render_checkerboard(...)`：渲染棋盘格平面，用于传统相机标定
- `trace_uniform_grid(...)`：对均匀采样网格执行几何追迹
- `trace_psf(...)`：对指定视场点估计成像面 PSF
- `trace_sensor_plane_psf_grid(...)`：在传感器平面上均匀采样点并批量估计 PSF

其中后续 `ToleranceSampler` 的接口语义可参考 `v:\PythonProject\ComputingImaging\ToleranceAwareNeuroLens_guidance\ToleranceAwareNeuroLens_V1.0.0_工程文档.md` 中的 `6.2 ToleranceSampler` 设计，即后续可输出：

- decenter
- tilt
- thickness
- curvature

因此，第一版推荐把几何真值场数据链写成：

$$
\theta_{\text{optics}} \rightarrow \text{Standalone Ray Tracer} \rightarrow G_{\text{dist}}
$$

其中 `Standalone Ray Tracer` 在当前阶段的实现来源约定为：

- `DeepLens` 的简化光学前向/光线追迹方案

下游训练侧只消费输出结果：

- $G_{\text{dist}}$
- 对应的 $\phi_{\text{calib}}$
- 后续可选的 spot / PSF 统计量

更细化地说，当前 V1 工程中的物理前端输出已经拆成三类：

1. **标定用观测**
   - 多视图棋盘格渲染结果
   - 对应内角点投影
2. **几何监督**
   - 稠密畸变坐标场 $G_{\text{dist}}$
   - 均匀网格采样点及其追迹结果
3. **模糊监督**
   - 传感器平面点采样对应的 PSF kernel

后续若升级到带随机公差版本，则推荐在该独立模块前增加：

- $$ToleranceSampler(\theta_{\text{optics}}) -> \Delta\theta_{\text{tol}}$$

并使完整链路变为：

$$
\theta_{\text{optics}} + \Delta\theta_{\text{tol}} \rightarrow \text{Standalone Ray Tracer} \rightarrow G_{\text{dist}}
$$

但在当前 V1 中，这一步保持关闭。

推荐优先级如下：

1. **最佳方案：由光学前向模型直接生成真值坐标场**
2. **可行方案：由标定板观测点插值/拟合生成稠密坐标场**
3. **最弱方案：只由 Brown 参数解析式近似生成坐标场**

#### 方案一：光学前向模型直接生成

若你已经具备：

- 公差注入后的镜头模型
- 光线追迹或等价成像仿真器

那么最好的做法是直接在理想像面网格 $G_{\text{ideal}}$ 上逐点建立对应关系：

$$
G_{\text{dist}}(u,v) = \Pi_{\text{tol}}(u,v)
$$

其中 $\Pi_{\text{tol}}$ 表示当前公差状态下从理想像面坐标到真实畸变像面坐标的前向映射。

它的优点是：

- 监督最直接
- 能自然包含主点漂移、切向畸变、局部非线性扭曲
- 不受 Brown 低阶模型表达能力限制

这也是训练条件 i-ResNet 最理想的监督来源。

对当前已经落地的 V1 代码而言，方案一已经被细化为四个可独立调用的方法族：

1. `render_checkerboard(...)`
2. `trace_grid(...)`
3. `trace_uniform_grid(...)`
4. `trace_psf(...)` / `trace_sensor_plane_psf_grid(...)`

也就是说，当前 `StandaloneRayTracer` 不再被视作“直接提供标定参数的模块”，而是被视作：

- 一个极简的几何渲染引擎
- 一个统一输出标定观测、几何监督和 PSF 监督的物理前端

#### 方案二：由标定板观测点恢复稠密坐标场

若当前没有逐像素光学真值场，但能获得多姿态标定板数据，则可以先得到稀疏对应：

$$
\{(x_i^{\text{ideal}}, y_i^{\text{ideal}}) \leftrightarrow (x_i^{\text{dist}}, y_i^{\text{dist}})\}_{i=1}^{N}
$$

再用下列方式恢复稠密场：

- thin-plate spline
- B-spline
- 分块多项式
- 基于三角剖分的局部插值

于是可得到近似稠密映射：

$$
G_{\text{dist}} = \mathcal{I}\big(\{(x_i^{\text{ideal}}, y_i^{\text{ideal}}),(x_i^{\text{dist}}, y_i^{\text{dist}})\}\big)
$$

这种方案更贴近真实实验，但它的误差上限受角点密度、角点检测精度和插值模型影响。

#### 方案三：由标定参数解析生成

若第一版先追求可运行，也可以用相机标定参数中的 Brown 模型与主点参数，直接把理想归一化坐标映射到畸变坐标：

$$
(x,y) \rightarrow (x_d, y_d)
$$

再将其写回像素网格，构造 $G_{\text{dist}}$。

这种方式工程上最简单，但要注意：

- 它本质上把 $G_{\text{dist}}$ 限制在标定模型可表达的畸变族内
- 对高阶局部非线性误差、真实装调误差、场边复杂扭曲的表达较弱

因此，若你的最终目标是“让 i-ResNet 学到超越 Brown 的几何映射”，就不应长期只用这种方式。

#### 第一版建议

对当前 `ToleranceAwareNeuroLens-v1.0`，我建议采用分层策略：

- 若是**纯仿真数据集**：固定用光学前向模型直接导出 $G_{\text{dist}}$
- 若是**真实标定数据集**：先由角点对应恢复稠密场，再作为监督
- 若是**工程启动阶段**：可以先用 Brown 解析场启动训练，但后续最好切换到更真实的稠密场监督

对当前第一版的实际执行口径，再补充两条明确约束：

- 当前工程实现时，不再采用方案二或方案三作为主方案
- 光线追迹模块必须保持独立封装，便于后续从 `DeepLens` 简化方案升级到更强版本


---

## 6. 推荐训练策略

### 阶段 A：先训几何畸变支路

目标：

- 学会从 $\phi_{\text{calib}}$ 编码状态
- 学会从条件状态生成 $G_{\text{dist}}$

监督：

- 第一阶段可优先只用坐标场监督
- 稳定后再加入轻量畸变图监督与可逆一致性监督

#### 阶段 A 是否可以只做坐标场监督

可以，而且**非常适合作为第一版几何支路预训练策略**。

更具体地说，阶段 A 可以拆成两个子阶段：

1. **A1：纯坐标场监督预训练**
2. **A2：加入 warp 一致性与逆映射一致性微调**

在 A1 中，直接训练：

$$
\phi_{\text{calib}} \rightarrow c_t \rightarrow (\gamma,\beta) \rightarrow \hat G_{\text{dist}}
$$

并最小化：

$$
\mathcal{L}_{\text{grid}} = \|\hat G_{\text{dist}} - G_{\text{dist}}\|_1
$$

如果 $G_{\text{dist}}$ 的真值质量足够高，那么训练好的 i-ResNet 确实可以直接作为几何 warp 模块，用于对场景图像实现畸变：

$$
I_{\text{dist}} = \mathcal{W}(I_{\text{sharp}}, \hat G_{\text{dist}})
$$

这在工程上完全成立，因为图像畸变本质上就是“坐标映射 + 采样”。

但要注意，**只做坐标场监督虽然可行，却不一定是最稳妥的最终方案**，原因有三点：

- 坐标场误差在视觉上并不均匀，小的边缘偏差可能造成明显拉伸伪影
- 仅约束前向网格，未必自动保证逆映射数值稳定
- 若网格定义、归一化方式、采样约定不一致，训练出的场虽然数值接近，warp 后图像仍可能有偏差

因此更推荐的实践是：

- **先**用纯坐标场监督把几何映射学稳
- **再**加入畸变图一致性监督，校正采样坐标系与图像域误差
- **最后**加入可逆一致性约束，保证去畸变逆过程更稳定

### 阶段 B：再训去模糊支路

目标：

- 从 $I_{\text{blur-dist}}$ 恢复 $I_{\text{dist}}$

监督：

$$
\hat I_{\text{dist}} \leftrightarrow I_{\text{dist}}
$$

### 阶段 C：联合微调

全链路训练：

$$
I_{\text{sharp}} \rightarrow I_{\text{dist}} \rightarrow I_{\text{blur-dist}} \rightarrow \hat I_{\text{dist}} \rightarrow \hat I_{\text{sharp}}
$$

优势：

- 训练稳定
- 结构清晰
- 更容易分析每个模块是否有效

---

## 7. 损失函数设计

### 7.1 畸变坐标场损失

$$
\mathcal{L}_{\text{grid}} = \|\hat G_{\text{dist}} - G_{\text{dist}}\|_1
$$

### 7.2 畸变图监督损失

$$
\mathcal{L}_{\text{dist}} = \|\hat I_{\text{dist}}^{\text{warp}} - I_{\text{dist}}\|_1
$$

### 7.3 去模糊损失

$$
\mathcal{L}_{\text{deblur}} = \|D_{\text{deblur}}(I_{\text{blur-dist}}) - I_{\text{dist}}\|_1
$$

### 7.4 最终恢复损失

$$
\mathcal{L}_{\text{rec}} = \|\hat I_{\text{sharp}} - I_{\text{sharp}}\|_1
$$

### 7.5 可逆一致性损失

$$
\mathcal{L}_{\text{inv}} = \|f^{-1}(f(x)) - x\|_1
$$

### 7.6 总损失

$$
\mathcal{L} = \lambda_1 \mathcal{L}_{\text{grid}} + \lambda_2 \mathcal{L}_{\text{dist}} + \lambda_3 \mathcal{L}_{\text{deblur}} + \lambda_4 \mathcal{L}_{\text{rec}} + \lambda_5 \mathcal{L}_{\text{inv}}
$$

---

## 8. 为什么这个方案可行

### 8.1 部署逻辑合理

现实系统中，你更容易获得：

- 标定结果

而不是：

- 完整真实公差参数

因此以标定参数为编码器输入更符合实际部署路径。

### 8.2 几何与模糊解耦

- i-ResNet 专注几何映射
- PSF 支路专注模糊退化
- Decoder-Deblur 专注模糊逆过程

### 8.3 可逆结构天然支持去畸变

i-ResNet 的正向与逆向结构天然对应：

- 正向畸变
- 逆向去畸变

### 8.4 保留公差连续性

编码器学习的是标定域中的连续状态变化，因此可对不同公差状态实现连续条件调制。

---

## 9. 第一版边界

该方案适合作为第一版，但仍应清楚其边界：

- 编码器学习到的是“畸变等价状态”，不一定是完整真实公差本体
- 不同公差组合可能在标定域上近似重合，因此存在不可辨识问题
- PSF 支路和几何支路目前仍是模块化耦合，不是完全统一的物理求解器
- 若后续要提高物理一致性，应继续加入：
  - 更真实的公差注入
  - 更严格的空间变 PSF
  - 标定域与物理公差域的联合对齐

---

## 10. 第一版最终落地形式

### 输入

- 场景清晰图
- 由 `StandaloneRayTracer` 渲染的棋盘格多视图观测
- 由 `CheckerboardCalibrator` 恢复的标定参数向量 $\phi_{\text{calib}}$
- 由 `StandaloneRayTracer` 提供的 PSF 参数或 PSF 核

### 前向退化

- $$StandaloneRayTracer(\theta_{\text{optics}}) -> \{checkerboard,\ G_{\text{dist}},\ PSF\}$$
- $$CheckerboardCalibrator(checkerboard) -> \phi_{\text{calib}}$$
- $$CalibrationEncoder(\phi_{\text{calib}}) -> c_t$$
- $$FiLM(c_t) -> (\gamma,\beta)$$
- $$i\text{-}ResNet(grid; \gamma,\beta) -> distorted_{\text{grid}}$$
- $$warp(I_{\text{sharp}}, distorted_{\text{grid}}) -> I_{\text{dist}}$$
- $$PSF(I_{\text{dist}}) -> I_{\text{blur-dist}}$$  

### 反向恢复

- $$DecoderDeblur(I_{\text{blur-dist}}) -> I_{\text{dist}}$$
- $$i\text{-}ResNet^{-1}(I_{\text{dist}}; \gamma,\beta) -> I_{\text{sharp}}$$

### 监督

- $$I_{\text{dist}}$$
- $$G_{\text{dist}}$$
- $$I_{\text{sharp}}$$

---

## 11. 实现流程图

```mermaid
flowchart TD
    A[固定镜头参数 θ_optics] --> B[StandaloneRayTracer]
    B --> C[棋盘格多视图渲染]
    B --> D[畸变坐标场真值 G_dist]
    B --> E[PSF 采样结果]

    C --> F[CheckerboardCalibrator]
    F --> G[相机标定参数 φ_calib<br/>fx fy cx cy k1 k2 p1 p2 k3]
    G --> H[CalibrationEncoder]
    H --> I[公差状态潜变量 c_t]
    I --> J[FiLM 条件生成器]
    J --> K[条件参数 γ β]

    L[理想坐标网格 G_ideal] --> M[条件 i-ResNet 正向映射]
    K --> M
    M --> N[预测畸变坐标网格 G_hat_dist]
    N --> O[Warp]
    P[清晰场景图 I_sharp] --> O
    O --> Q[畸变图 I_dist]
    Q --> R[PSFBlurOperator]
    E --> R
    R --> S[畸变模糊图 I_blur-dist]

    S --> T[Decoder-Deblur]
    T --> U[恢复畸变图 I_hat_dist]
    U --> V[条件 i-ResNet 逆映射]
    K --> V
    V --> W[恢复清晰图 I_hat_sharp]

    D -.坐标场监督.-> N
    Q -.畸变图监督.-> U
    W -.最终恢复监督.-> X[监督 I_sharp]
```

该流程图对应当前 V1 工程实现顺序：

- 先由 `StandaloneRayTracer` 生成棋盘格渲染、坐标场真值与 PSF 采样
- 再由 `CheckerboardCalibrator` 从棋盘格观测中恢复相机标定参数
- 再用相机标定参数编码当前镜头的可观测几何状态
- 再用 FiLM 生成条件参数调制 i-ResNet
- i-ResNet 正向生成预测畸变网格并完成图像几何畸变
- 在畸变图上施加由物理前端提供的状态相关 PSF 模糊
- 先由 Decoder-Deblur 去模糊
- 再利用 i-ResNet 逆映射完成去畸变恢复

---

## 12. 一句话总结

第一版最朴实、最可行的实现方案，就是把**相机标定结果**作为公差状态编码器输入，把其编码后的连续状态通过 **FiLM** 调制 **i-ResNet** 完成畸变映射/逆映射，再与 **PSF 模糊支路** 和 **Decoder-Deblur** 串联，形成一个严格遵循“**先畸变、再模糊、先去模糊、再去畸变**”顺序的完整恢复闭环。
