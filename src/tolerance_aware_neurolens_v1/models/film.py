from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class FiLMParameters:
    """FiLM 条件参数。"""

    gamma: torch.Tensor
    beta: torch.Tensor
    gate: torch.Tensor
    global_context: torch.Tensor


class FiLMConditionGenerator(nn.Module):
    """由潜变量生成 FiLM 条件调制参数。"""

    def __init__(self, latent_dim: int = 32, hidden_dim: int = 64, num_blocks: int = 4) -> None:
        super().__init__()
        # hidden_dim 对应 ConditionalIResNet 每个残差块的隐藏通道数；
        # num_blocks 对应需要被逐层调制的可逆残差块数量。
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        trunk_dim = max(latent_dim, hidden_dim) * 2
        # 这里采用“共享干路 + 多头输出”的设计：
        # 先把标定潜变量映射到一个更高维、语义更丰富的共享隐空间，
        # 再从这个共享隐空间分别预测每个残差块所需的 gamma / beta / gate / global_context。
        # 这样做比单层线性头更接近现代 FiLM 生成器的实现习惯，也更利于多层条件控制。
        self.trunk = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, trunk_dim),
            nn.GELU(),
            nn.Linear(trunk_dim, trunk_dim),
            nn.GELU(),
        )
        self.gamma_head = nn.Linear(trunk_dim, num_blocks * hidden_dim)
        self.beta_head = nn.Linear(trunk_dim, num_blocks * hidden_dim)
        self.gate_head = nn.Linear(trunk_dim, num_blocks)
        self.context_head = nn.Linear(trunk_dim, hidden_dim)
        # 为了让初始网络尽量接近“恒等映射 + 微小条件扰动”，
        # gamma 和 beta 头统一做零初始化：
        # - gamma 初始输出 1
        # - beta 初始输出 0
        # 这样可显著降低训练早期对可逆结构稳定性的破坏。
        nn.init.zeros_(self.gamma_head.weight)
        nn.init.zeros_(self.gamma_head.bias)
        nn.init.zeros_(self.beta_head.weight)
        nn.init.zeros_(self.beta_head.bias)
        # gate 控制每个残差块注入的强度。
        # 这里把 bias 初始化为负值，让 gate 初始非常小，
        # 等价于先从“近恒等可逆映射”起步，再逐渐学习非线性畸变。
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -6.0)
        # global_context 是一个与样本相关、但在空间上共享的全局上下文向量。
        # 这里也做零初始化，避免一开始就对畸变场主干引入大幅偏置。
        nn.init.zeros_(self.context_head.weight)
        nn.init.zeros_(self.context_head.bias)

    def forward(self, latent: torch.Tensor) -> FiLMParameters:
        """输出数值稳定的 $\gamma$ 与 $\beta$。"""

        hidden = self.trunk(latent)
        # gamma 采用 1 + delta 的形式输出，
        # 对应 FiLM 文献中常见的 identity-preserving modulation 思路。
        gamma = 1.0 + 0.25 * torch.tanh(self.gamma_head(hidden)).view(
            latent.shape[0], self.num_blocks, self.hidden_dim
        )
        beta = 0.25 * torch.tanh(self.beta_head(hidden)).view(
            latent.shape[0], self.num_blocks, self.hidden_dim
        )
        # gate 被限制在较小范围内，物理意义上相当于控制“当前块最多允许注入多少残差能量”。
        gate = 0.25 * torch.sigmoid(self.gate_head(hidden)).view(latent.shape[0], self.num_blocks, 1)
        # global_context 为所有空间点共享，但对不同样本不同；
        # 它用于表达“整支镜头处方的全局几何状态偏置”。
        global_context = 0.25 * torch.tanh(self.context_head(hidden))
        return FiLMParameters(gamma=gamma, beta=beta, gate=gate, global_context=global_context)
