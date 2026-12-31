# 对称等变 MLP 实现对比与简化建议

2026-12-31 · 方案 A（重构前的调研快照，修订版 3 实施结果见[当前状态](state.md)） · [已确认范围](requirements.md) · [数值与回归记录](experiments.md)

## 结论

**保留 SELinear 的半矩阵共享。优先把残差网络专用的 Triton 算子与普通 MLP 分开，再考虑收拢输出偏置和尺度初始化逻辑。** 标准 SEMLP 的组网已经很短。替换成完整权重加训练时投影，主要会把维护工作转到训练器和优化器，还会改变检查点与更新规则。

| 观察点 | rsl_rl/dev | XMimic | MimicDuo |
|---|---|---|---|
| 对称性在哪里生效 | 仿射层只存独立权重，展开就满足约束 | 完整权重，初始化与梯度投影，部分更新再投影 | 完整主权重、扁平投影、计算时打包奇偶块 |
| 隐藏布局 | 相邻通道交换 | 前后半区交换 | 前后半区交换，快速路径转奇偶基 |
| 非线性 | 普通路径在相邻布局执行，残差快速路径恢复左右通道做 BN 与 ReLU | 在纯置换布局用普通激活 | 融合内核恢复左右通道做归一化与 SiLU |
| 主要维护负担 | 展开规则、分布初始化、残差快速路径与普通路径一致性 | 参数树、镜像表及所有更新入口同步 | 参数顺序、打包、内核、手写反向及优化器同步 |
| 适合借鉴 | 保留与训练器解耦的约束 | 将输入、隐藏、输出的镜像规则串起来，沿用现有 MirrorSpec | 分开描述参数约束与计算方式，借鉴稠密参考对照测试 |

三者在相同镜像表示下可以表达同一类等变仿射映射。整套网络的激活、归一化和训练更新不同，不能据此互换检查点或推断训练结果相同。

## rsl_rl 的复杂度来自哪里

基线为 [rsl_rl/dev，50aac4f](https://github.com/MrCCaesar/rsl_rl/tree/50aac4f516e36bd268a0497d18f0453030503fe2)。下表按 [se_mlp.py](https://github.com/MrCCaesar/rsl_rl/blob/50aac4f516e36bd268a0497d18f0453030503fe2/rsl_rl/modules/se_mlp.py) 的物理行号划分，包含注释和空行，便于定位。

| 行号 | 行数 | 职责 | 与普通 SEMLP 的关系 |
|---|---:|---|---|
| 1–28 | 28 | 文件头、依赖、可选 Triton 导入 | 部分为残差实现服务 |
| 29–97 | 69 | 代表坐标、SELinear、展开与导出 | 核心共享层，GRU 和残差网络也用 |
| 98–141 | 44 | SEMLP 组网、输出层查找及推理 | 普通网络本身 |
| 142–223 | 82 | SEBatchNorm1d 与 SERMSNorm | 残差网络使用 |
| 224–374 | 151 | 两个 Triton 内核及三个自定义反向算子 | 残差快速路径使用 |
| 375–510 | 136 | ResidualSEMLP、执行选择、权重归一化和导出 | FlashSAC 残差变体 |

后面三段合计 **369/510 行，约 72%**。另有 [se_execution.py](../../../rsl_rl/modules/se_execution.py) 负责多类模型的 CUDA 图、缓存刷新和回退。将普通网络与残差变体混在一起阅读，会高估基本等变层所需的逻辑。对比 [普通 MLP](../../../rsl_rl/modules/mlp.py#L17-L84)，两者都是线性层配激活、支持输出重排。强行共用构造器还需要额外传递每层的镜像表示。

### 三种线性层用一套规则

[MirrorSpec](../../../rsl_rl/modules/mirror.py#L15-L74) 校验两次镜像恢复原值，隐藏层用相邻配对。下图用左右分组方便阅读，实际存储按相邻次序交错。

| 层 | 保存的独立权重 | 展开规则 |
|---|---|---|
| 输入 → 配对隐藏 | 每对输出的一行 $U$ | 两行分别是 $U$ 和 $UR$ |
| 配对隐藏 → 配对隐藏 | 一行中的左右两组系数 $A,B$ | 生成伴随行 $B,A$ |
| 配对隐藏 → 动作或价值 | 每对输入的一列 $V$，转置存储 | 两列分别是 $V$ 和 $SV$ |

[SELinear](https://github.com/MrCCaesar/rsl_rl/blob/50aac4f516e36bd268a0497d18f0453030503fe2/rsl_rl/modules/se_mlp.py#L29-L95) 优先按输出配对，只有输出不符合相邻配对时才按输入配对并转置。偏置要单独处理。例如镜像将 $(a,b,c,d)$ 映成 $(-b,-a,-c,d)$ 时，合法偏置只能是 $(u,-u,0,v)$。直接复制一半偏置会弄错负号，并给第三维引入不合法的常数。当前实现用代表索引、零填充和符号处理这些情况。

普通 SEMLP 至少要求一个隐藏层，宽度为正偶数，宽度设为 −1 时先取原始输入维数。SELinear 要求至少一侧是相邻配对。因此完整矩阵投影的适用范围更广，但本次没有扩展到任意两端表示的需求。

### 已有的奇偶分块与 MimicDuo 有何关系

[ResidualSEMLP](https://github.com/MrCCaesar/rsl_rl/blob/50aac4f516e36bd268a0497d18f0453030503fe2/rsl_rl/modules/se_mlp.py#L444-L465) 已经在残差块里采用同一数学分解。对左右输入 $l,r$，本地计算 $s=l+r,d=l-r$，权重使用 $(A+B)/2,(A-B)/2$。相加、相减便恢复 $Al+Br,Bl+Ar$。MimicDuo 采用正交换基，把缩放分配在变换两侧。差别在通道排列、缩放位置、归一化和激活。两者都没有让非奇函数直接作用在奇分量上。

[执行选择](https://github.com/MrCCaesar/rsl_rl/blob/50aac4f516e36bd268a0497d18f0453030503fe2/rsl_rl/modules/se_mlp.py#L412-L429) 和 [CUDA 图管理](../../../rsl_rl/modules/se_execution.py#L246-L298) 还覆盖形状、数据类型、自动混合精度和外层捕获。普通 SEMLP 会使用共享的图机制，其线性层仍按展开后的稠密权重执行。删除残差专用逻辑会改变已有执行路径，本次没有依据断言性能影响。

### Go2 参考配置与实测边界

只读参考 [r3la/swap 的任务布局](https://github.com/MrCCaesar/r3la/blob/d80cee42f9fa3439488545bf7d503f3a96ff01a0/src/r3la/tasks/velocity/config/Unitree/agents/swap_layout.py#L127-L162) 和 [策略配置](https://github.com/MrCCaesar/r3la/blob/d80cee42f9fa3439488545bf7d503f3a96ff01a0/src/r3la/tasks/velocity/config/Unitree/agents/rsl_rl_ppo_cfg.py#L48-L64)。两个网络均使用 128、128 两个隐藏层和 ELU。Actor 输入为 210 维历史、3 维指令及 128 维隐状态，输出 12 个动作均值。Critic 输入为 273 维特权观测及 128 维隐状态，输出一个不变量。

按该布局直接构造本地 SEMLP，Actor 有 **30,918** 个可训练标量，完整矩阵含偏置为 **61,836** 个。Critic 对应为 **34,049** 和 **68,097**，标量价值偏置不成对。完整矩阵投影会引入冗余存储，不能据此推断峰值显存或运行时间。CPU 双精度镜像最大绝对误差分别为 $3.89\times10^{-16}$ 和 $2.08\times10^{-16}$。重新投影已有展开权重后，前向、输入梯度和原始共享参数梯度均与原路径一致。详见 [E2](experiments.md)。

**版本限制**。参考配置指定 SWAPPPO 和 SymmetricGaussianDistribution。此版 rsl_rl 里没有这两个名称的实现，[模型构造](../../../rsl_rl/models/se_model.py#L73-L152) 要求 equivariance_cfg，使用 SEGaussianDistribution 等分布。这里验证了从布局提取的镜像和本地网络，未验证整个 SWAP 训练链路。

## 论文要求和数学边界

[SWAP III-B，式 (3)–(8)](https://arxiv.org/pdf/2606.19928v1#page=3) 定义了编码器、递推状态、先验、后验和解码器的镜像关系，隐状态按相邻通道成对交换。[III-C，式 (14)–(17)](https://arxiv.org/html/2606.19928v1#S3.SSC) 要求策略均值等变、价值不变。论文没有规定唯一的逐层参数化。下列等式由这些约束推导。

用列向量统一记号，令输入和输出的镜像分别为带符号置换 $R,S$，满足 $R^2=S^2=I$。仿射层 $f(x)=Wx+b$ 满足 $f(Rx)=Sf(x)$ 当且仅当 $WR=SW$、$b=Sb$。因此任意原始参数 $U,c$ 都能通过投影得到等变层

$$W=(U+SUR)/2,\qquad b=(c+Sc)/2.$$

它覆盖所有满足条件的层，因为已满足约束的参数投影后不变。若将隐藏通道按左右两半排列，镜像只交换两半，隐藏到隐藏的解恰好是 $W=\left[\begin{smallmatrix}A&B\\B&A\end{smallmatrix}\right]$，$b=[d;d]$。相邻配对与前后半区配对只差固定重排，跨模块连接时必须同步重排。以下结论仅针对相同的输入、输出表示和隐藏宽度。

- 若首层输出为配对通道，上半取 $U$，下半由 $UR$ 生成。若末层输入为配对通道，左半取 $V$，右半由 $SV$ 生成，偏置仍要满足 $Sb=b$。价值头取 $S=I$。无隐藏层时不可假定两端有成对通道。
- 配对通道上的逐元素激活与交换可交换。改成奇偶基后，奇分量会变号，直接对它用 SiLU 或 ELU 一般会破坏等变性。高斯分布的均值按带符号的动作置换变换，对角标准差按去掉符号的置换变换。
- 相同函数族不代表训练轨迹相同。以两处同号共享为例，直接共享一个参数时梯度是 $g_1+g_2$，对完整矩阵的梯度投影后每个位置的梯度是 $(g_1+g_2)/2$。初始化、动量、权重衰减、梯度裁剪和恢复训练都需要单独考虑。

## XMimic

核对 [nico-bohlinger/xmimic，63858b8](https://github.com/nico-bohlinger/xmimic/tree/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb)。配置类中的开关初值为 0，[四个训练预设](https://github.com/nico-bohlinger/xmimic/blob/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb/train.py#L89-L196) 都打开了策略、世界模型与价值网络的对称开关。

1. [sym.py 的布局与投影](https://github.com/nico-bohlinger/xmimic/blob/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb/xmimic/sym.py#L122-L220) 按机器人和任务构造置换、符号，按层串联输入、半区交换和输出映射。权重按 JAX 的输入维在前存储，投影时两轴同时置换并乘符号。偏置和归一化参数另行处理。统计量合并原样本与镜像的一、二阶矩。
2. [初始化](https://github.com/nico-bohlinger/xmimic/blob/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb/xmimic/algorithm.py#L415-L432) 将完整参数映到约束空间，权重和偏置用 $1/\sqrt{2}$ 乘配对和，梯度投影用 $1/2$。[快速训练路径](https://github.com/nico-bohlinger/xmimic/blob/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb/xmimic/fast.py#L1230-L1271) 在优化步骤前投影梯度，部分配置在更新后再投影参数。
3. 这种设计让普通网络前向保持简洁。维护成本集中在参数树、镜像表、统计量和每条训练更新路径。单独抽走前向网络后，后续任意优化器更新没有自动的对称保证。

## MimicDuo

核对 [mimicduo/MimicDuo，4b9a4d3](https://github.com/mimicduo/MimicDuo/tree/4b9a4d3037a5d15e62775588ccb8d087ede9d8fe)。这里有两件可分开的事。

1. **约束参数**。[sym.py](https://github.com/mimicduo/MimicDuo/blob/4b9a4d3037a5d15e62775588ccb8d087ede9d8fe/mimicduo/nn/sym.py#L203-L338) 为扁平参数建立配对索引和符号表，用 Triton 就地投影。[Actor 规格](https://github.com/mimicduo/MimicDuo/blob/4b9a4d3037a5d15e62775588ccb8d087ede9d8fe/mimicduo/nn/sym.py#L400-L474) 区分均值、标准差和不变的价值 logits。[初始化](https://github.com/mimicduo/MimicDuo/blob/4b9a4d3037a5d15e62775588ccb8d087ede9d8fe/mimicduo/nn/fast_nets.py#L717-L735) 和 [优化器 step](https://github.com/mimicduo/MimicDuo/blob/4b9a4d3037a5d15e62775588ccb8d087ede9d8fe/mimicduo/nn/fast_kernels.py#L2483-L2502) 分别处理完整权重和梯度。规格顺序需要匹配打平顺序。
2. **计算等变层**。[训练入口](https://github.com/mimicduo/MimicDuo/blob/4b9a4d3037a5d15e62775588ccb8d087ede9d8fe/mimicduo/train/runner.py#L541-L609) 为 Actor 和价值网络都启用对称矩阵乘，价值网络配置为无动作输入。对成对隐藏层，将左右通道变换为和差除以 $\sqrt{2}$，权重就变成 [两个独立块 $A+B,A-B$](https://github.com/mimicduo/MimicDuo/blob/4b9a4d3037a5d15e62775588ccb8d087ede9d8fe/mimicduo/nn/sym_fast_ops.py#L178-L199)。[融合内核](https://github.com/mimicduo/MimicDuo/blob/4b9a4d3037a5d15e62775588ccb8d087ede9d8fe/mimicduo/nn/sym_fast_ops.py#L411-L440) 恢复左右通道执行归一化与 SiLU，再转回奇偶基。[不变价值头](https://github.com/mimicduo/MimicDuo/blob/4b9a4d3037a5d15e62775588ccb8d087ede9d8fe/mimicduo/nn/fast_nets.py#L1896-L1908) 只需偶分量。
3. 数学上可用同一组等变权重解释这两条路径。工程上还要维护权重打包、手写反向、归一化、目标网络和设备内核。[上游测试](https://github.com/mimicduo/MimicDuo/blob/4b9a4d3037a5d15e62775588ccb8d087ede9d8fe/tests/test_sym_fast_ops.py#L738) 提供了对照用例，本次未运行。

## 简化方案与取舍

### 建议先做的两处改动

1. **隔离残差专用算子。** 将 se_mlp.py 第 224–374 行的两个内核及三个自定义反向算子集中到一个私有模块，例如 `_se_pair_ops.py`。保持 SELinear、SEMLP、SEBatchNorm1d、SERMSNorm、ResidualSEMLP 的定义路径和公开导入不变。只把可选 Triton 依赖和这组算子一起移动，归一化类型仅用于注解时避免运行时反向导入。CPU 无 Triton 时仍能导入和回退。这一步移开约 151 行专用实现，不减少项目总逻辑。
2. **让共享层解释自己的参数布局。** [SESquashedGaussianDistribution.init_mlp_weights](https://github.com/MrCCaesar/rsl_rl/blob/50aac4f516e36bd268a0497d18f0453030503fe2/rsl_rl/modules/se_distribution.py#L60-L71) 当前根据 layer.transpose 决定清零行还是列，还重算均值头的自由偏置个数。[残差权重归一化](https://github.com/MrCCaesar/rsl_rl/blob/50aac4f516e36bd268a0497d18f0453030503fe2/rsl_rl/modules/se_mlp.py#L490-L501) 也直接判断转置方向。建议将对应切片和行范数处理收回 SELinear，分布只决定尺度头范围和初始值，残差网络只决定何时归一化。保持独立参数顺序，不增加一套模型基类。若只希望最小改动，可先只收回尺度头初始化。尺度头边界必须与镜像配对对齐，带负号的固定点不占自由偏置位置。

还有一处局部可读性改进可独立考虑。对输出已经相邻配对的情况，偏置总是成对复制，当前构造器仍建立通用偏置索引。可将通用偏置索引限制在非配对输出，并把无偏置、成对偏置和带符号偏置三种情况写清楚。保留现有非持久缓冲区的设备、类型及复制语义，若条件分支反而增多就保留原写法。不建议为统一写法而把快速的成对翻转全部换成通用索引。

### 为什么不直接套用另外两种方案

| 候选 | 能简化什么 | 代价与结论 |
|---|---|---|
| 完整 nn.Linear 加每次前向投影 | 仿射层可统一用一条公式 | 产生冗余参数，改变优化器状态、初始化和检查点。可用作测试参考 |
| XMimic 式初始化与梯度投影 | 普通前向最直观 | 需要统一 PPO、SAC、独立优化器与恢复训练入口，还需处理非对称更新。与当前模块单独使用的约定冲突 |
| 全面改用 MimicDuo 式分块 | 线性计算可在两个小矩阵上进行 | 本地残差路径已有类似分解。迁到普通网络还要处理 ELU、输入输出布局和导出，增加维护面 |
| 仅保留普通 PyTorch 路径 | 可以删除较多专用逻辑 | 直接放弃现有快速路径及缓存行为，超出保持现有功能的目标 |

### 兼容性与后续验证建议

| 边界 | 需要保留的行为 |
|---|---|
| [模型入口](../../../rsl_rl/models/se_model.py#L95-L152) | 隐藏宽度、−1 解析、多维输出、output_layer、向量拼接次序不变。V 和分类 logits 不变，Q 在观测与动作同时镜像时不变 |
| [策略分布](https://github.com/MrCCaesar/rsl_rl/blob/50aac4f516e36bd268a0497d18f0453030503fe2/rsl_rl/modules/se_distribution.py#L19-L71) | 高斯均值带符号，尺度去符号。保留动作上下界、初始尺度、变号固定点，以及使用镜像噪声时的样本和 log_prob 关系 |
| [归一化](../../../rsl_rl/modules/normalization.py#L90-L102) | 合并真实与镜像样本矩，保留样本计数、BatchNorm 运行统计和 RMSNorm 成对缩放。仅共享线性层不足以保证整个模型等变 |
| [CNN](../../../rsl_rl/modules/se_cnn.py#L91-L123) | 卷积独立展开。展平后的镜像可能包含水平位置翻转，必须继续消费 output_spec。不能把所有输入强制解释为相邻对 |
| [GRU](../../../rsl_rl/modules/se_gru.py#L21-L67) | 输入和递归投影都直接复用 SELinear.expanded()。保留三组门顺序、偏置、非零隐状态镜像关系和标准 GRU 导出 |
| [推理与导出](../../../rsl_rl/models/se_model.py#L154-L173) | 保留 materialize、JIT 和 ONNX 包装器。检查旧 state_dict 的键、形状、参数顺序和优化器恢复。CUDA 重放继续按参数版本刷新权重，不能把临时展开权重写入检查点 |

若后续获准修改，建议先用相同旧检查点对照前向、输入和各独立参数梯度、单步更新与导出，再运行[现有回归用例](experiments.md)。本轮 31 项通过是原始基线结果。未实现上述建议，也未验证改动后的兼容性或性能。
