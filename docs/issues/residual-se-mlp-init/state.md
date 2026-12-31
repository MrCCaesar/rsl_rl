# 当前状态

2026-12-31，[修订版 3](requirements.md)，基于 rsl_rl/dev 3f01a12 的独立工作树，分支 `codex/simplify-residual-se-mlp-init`。代码与测试提交为 `c648a24`。

已完成方案 C 和[修订版 2](requirements.md)的相关验证。ResidualSEMLP 直接组装等变层，沿用原有正交初始化、偏置清零和权重归一化。半矩阵、Triton、CUDA Graph 与前向实现保持不变。相同种子下的初值和后续随机序列可能与旧版不同。

[实验 E5–E7](experiments.md)记录了回归测试、普通网络对照、同权重前向和梯度、旧检查点与优化器恢复、续训和导出。全量 pytest 335 项通过，单卡环境跳过 1 项多 GPU NCCL 测试。pre-commit 全量检查及 git diff --check 通过。

[提交前复核](experiments.md)已完成。交付目标为 rsl_rl/dev，采用快进合并。按修订版 3 推送后直接核对 origin 的 dev 提交，仅在一致后清理本次工作树和本地功能分支。无其他待实施项。
