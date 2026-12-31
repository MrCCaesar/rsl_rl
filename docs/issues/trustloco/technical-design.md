# TrustLoco 在 rsl_rl 6.1 的算法设计

2026-12-31 · 修订 2 评审稿 · [需求修订 1](requirements.md) · [基线接口核对](experiments.md) · [r3la 整体方案](../../../../r3la/docs/issues/trustloco/technical-design.md)

**复用 OnPolicyRunner 和 PPO 的采样、GAE、裁剪更新。** 新建 TrustLocoPPO 子类和专用 actor。把学生视觉时序训练与 PPO 的随机小批分开。训练早期学生虽然不控制机器人，仍然要在每个环境积累 GRU 状态和蒸馏样本。部署时只运行学生、共享动作头和已标定的 VTE。

本稿固定 [论文第 3 节](https://arxiv.org/pdf/2612.23745#page=3)、[上游 4577e8b](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/trustloco/config.py) 和本地 main `ed23648`。下文区分原版事实和拟议迁移方案，仅完成历史和注意力的独立 CPU 验证，未运行策略训练。

## 1. 网络和数据约定

N 为环境数，控制步 t 每 20 ms 一次，视觉时刻 j 每 100 ms 一次。输入键由 [环境方案](../../../../r3la/docs/issues/trustloco/technical-design.md) 定义。设 $o_t$ 为 57 维本体，$h_t$ 为最近十帧，$s_t$ 为 176 维扫描，$u_t$ 为 41 维环境参数，$v_t$ 为已缩放的真实线速度。主实验按上游代码取当前帧之前的十帧作为 $h_t$。下表以输入到输出顺序列维度，隐藏层默认 ELU。

| 子网 | 结构 | 输出和用途 |
|---|---|---|
| Scan | 176 → 128 → 64 → 32，末端 tanh | $z^T$，10 Hz 教师地形表示 |
| Priv | 41 → 64 → 20，末端 ELU | $b^T$，50 Hz 上下文 |
| Hist | 每帧 57 → 30。沿时间做 Conv1d，30→20 核 4 步长 2，20→10 核 2 步长 1，展平 30 → 20 | $b^S$，50 Hz 本体历史表示 |
| Estimator | 57 → 128 → 64 → 3 | $\hat v$，两种角色均用估计速度 |
| TCF | 已掩码深度、25 位可信标志和末 5 帧本体，详见第 2 节 | $z^S$，10 Hz 学生地形表示 |
| 共享 actor | [本体 57，地形 32，估计速度 3，上下文 20] → 512 → 256 → 128 → 16 | 对角高斯均值，每轴可学习标准差初始 1，回放取均值 |
| critic | [本体 57，扫描 176，真速度 3，环境 41，历史 570] → 512 → 256 → 128 → 1 | $V_\phi$，与 actor 无共享参数 |

核对 [ActorCritic](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/modules/actor_critic.py#L38-L220)、[估计网络](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/modules/estimator.py) 和 [Go2W PPO 配置](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/legged_gym/envs/go2w/go2w_config.py#L407-L522)。保留输入尺度，禁用额外观测归一化。角色选择为离散选择，不混合潜变量。

### 1.1 从一个本体观测组取出三个时间窗

[上游环境](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/legged_gym/envs/go2w/go2w.py#L980-L1022) 在追加本帧前输出历史。[配置](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/legged_gym/envs/go2w/go2w_config.py#L14-L30) 未启用独立 privileged_obs，[runner](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/runners/on_policy_runner.py#L242-L253) 使用原始完整观测。为了让 [critic 首层](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/modules/actor_critic.py#L263-L274) 与此一致，r3la 仅输出一个按时间展平的本体键 `policy`，Go2-W 主配置为 [N,627]。下面的拆分在训练器内完成。

```python
frames = obs["policy"].reshape(-1, 11, 57)
current = frames[:, -1]           # [N, 57], t
history = frames[:, :-1]          # [N, 10, 57], t-10 ... t-1
tcf_history = history[:, -5:]     # [N, 5, 57], t-5 ... t-1
```

上例只展示 Go2-W 数值，训练器从配置和形状校验每帧宽度与历史长度。不要直接取 `frames[:, -5:]`，否则 TCF 会错误地包含当前帧。actor 的本体和估计器使用 current。critic 按 `current, scan, velocity, priv, history.flatten(1)` 拼接，得到 57+176+3+41+570=847。首帧采用 Isaac Lab 原生回填，区别于上游刚重置后的零历史。

[论文式 3](https://arxiv.org/pdf/2612.23745#page=3) 同时列出当前本体与历史，且论文历史含当前帧，没有规定 critic 维数。可选的去重对照只输出 10 帧，当前帧仍取最后一帧，Hist 用完整 10 帧，TCF 用其中末 5 帧。critic 按 `policy, scan, velocity, priv` 拼出 570+176+3+41=790。此时若再次拼当前帧就会重复。两种首层形状与时间语义不同，不能直接互载 critic 权重。

### 1.2 速度估计与指令的区别

论文式 2 没有单列速度估计器。此处依照 [上游替换逻辑](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L851-L859) 和 [单独监督](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L1487-L1495) 扩展。指令给出期望前进速度，估计器预测机体坐标系下实际的前、侧、竖直三轴线速度。例如前进指令为 1 m/s，轮子打滑使实际前向速度只有 0.3 m/s，监督目标的第一维就是 0.6。

从当前 57 维本体得到 `v_hat`，真值标签为 `velocity = 2 × base_lin_vel_b`。PPO 动作头（无论教师或学生角色）取已分离的预测值，critic 和速度 MSE 取同一时刻的真值，禁止在原始观测中原地替换。估计器只受速度监督更新。部署保留该网络，送给 actor 前沿用训练尺度，只有报告 m/s 误差时除以 2。

$$
(z_t,b_t)=
\begin{cases}
(z^T_j,b^T_t), & \ell_t=T,\\
(z^S_j,b^S_t), & \ell_t=S,
\end{cases}
\qquad a_t\sim\pi_\theta(\cdot\mid o_t,z_t,\hat v_t,b_t).
$$

## 2. TCF 与训练掩码

依据 [编码器](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/modules/depth_backbone.py#L164-L305)、[循环融合](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/modules/depth_backbone.py#L534-L740) 及 [实际构造参数](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/runners/on_policy_runner.py#L79-L117)。

1. 帧 $d$ 形状 [N,55,85]。以行优先分 5×5 个 11×17 区域，$m_p=1$ 表示可信。把拒绝区像素先填为 −1，避免卷积把被拒内容传到相邻位置。每个视觉 token 由两层保持分辨率的卷积（1→4，核 5 和 4→8，核 3）、区域平均、线性投影，加可学习二值可信嵌入和归一化中心坐标投影得到，即 $V\in\mathbb R^{25\times8}$。
2. Hist 窗口的末五帧展平 285 → 32 → 64，恢复为 $P\in\mathbb R^{8\times8}$。查询由本体 token 均值、全局可用位 $1-f$ 和 25 个可信位拼成，34 → 32 → 8。$f$ 为整帧拒绝标志，训练全遮挡时置真。局部检测恰好拒绝全部块时，记录局部与全局原因，注意力仍屏蔽所有视觉键。
3. 令 $X=[V;P]$，$q=f_q([\bar P,1-f,m])$。4 头单查询注意力，每头 2 维。PyTorch 的 key_padding_mask 中 True 代表忽略，故传 `[~m, False×8]`。输出 8 → 32，送入单层 GRU，隐藏维 128，再投影到 32 并取 tanh。

**为什么四头各两维。** 25 和 8 分别是视觉块和本体 token 数量，两组 token 的特征宽度同为 8。单查询来自运动和可信状态，负责从 33 个候选中取信息。源码选 4 头，故每头投影宽度是 8/4=2。每个头都使用完整输入经自己的线性投影形成二维 Q、K、V。Q 与 K 的两个分量分别相乘再求和，V 的两个分量则按同一组权重分别求加权和，不预设某个分量代表速度、距离或某类障碍。

| 每个批次的张量 | 形状 | 用途 |
|---|---|---|
| 查询、候选 | [N,1,8]、[N,33,8] | 1 个查询对所有视觉和本体 token |
| 分头后的 Q、K 和 V | [N,4,1,2]、[N,4,33,2]、[N,4,33,2] | 每头分别计算 33 个相似度 |
| 权重 | [N,4,1,33] | 每头对有效键归一化。上游返回可视化权重时默认对头取平均 |
| 各头加权值 → 合并 | [N,4,1,2] → [N,1,8] | 合并、输出投影，再经 8→32 送入 GRU |

对每个头 $i$，令 $M$ 在可信视觉键和所有本体键处为 0，其他位置为 $-\infty$。计算 $w_i=\mathrm{softmax}(Q_i K_i^\top/\sqrt{2}+M)$，再求 $w_i V_i$。输入像素掩码阻断坏像素经卷积传到邻块，键掩码使无效位置权重为零。可信位还影响查询和视觉嵌入。若只有 10 个视觉块可信，每头可分配权重的键有 18 个。全拒时仍有 8 个本体键。

$$
c_j=W_c\,\mathrm{MHA}(q,X,X;\,[m,\mathbf 1_8]),\qquad
g_j=\mathrm{GRU}(c_j,(1-r_j)g_{j-1}),\qquad z^S_j=\tanh(W_z g_j+b_z).
$$

$r_j$ 是上一视觉帧之后、当前帧之前任一控制步已结束的逐环境布尔量。新帧前清零对应隐藏状态。全遮挡时仍有 8 个本体键，当前图像不再影响输出。此前视觉可能保留在 GRU 中，因此检验全遮挡不变性要固定初始隐藏状态。非视觉步不推进 GRU。

### 两条独立的课程

| 以完成的 PPO 更新数 k 为准 | 使用学生输入生成动作的环境比例 | 训练视觉 |
|---|---|---|
| 0 ≤ k < 3000 | 0，所有环境算学生但由教师执行 | 全可见 |
| 3000 ≤ k < 5000 | $(k-3000)/2000$ | 全可见 |
| 5000 ≤ k < 7000 | 1，冻结 Scan，保留教师监督 | 全可见 |
| k ≥ 7000 | 1 | 启用按环境固定分组的掩码课程 |

**比例的分母是并行环境数。** 例如 k=4000、N=4096，前 2048 个环境将学生表示送入共享动作头，其余 2048 个送入教师表示。每个环境都得到完整的 16 维动作，算法不会平均两组动作或拆分关节。蒸馏覆盖全部 4096 个环境，包括 k=0 时完全由教师驱动的轨迹。因而日志应分别报告学生控制环境比例与学生训练覆盖率。

[SC-TS 选择](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L303-L331) 在深度覆盖全部环境时选前 `round(N × 比例)` 行作为学生。训练前按地形分层分配环境，记录各角色实际地形分布。`teacher_env_ratio=0` 表示没有单独教师池，不表示首轮就用学生动作。第 5000 轮后不更新 Scan，Priv 无教师动作梯度，仍提供上下文目标。

[掩码分组](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/utils/depth_mask_curriculum.py#L156-L258) 只分配一次，约 25% 常清、25% 全遮挡、50% 局部。每 3 s 仿真时间为局部组按 [计数规则](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/utils/depth_patch_utils.py#L115-L156) 均匀抽 2–15 个不重复位置遮挡。最后把 gap 行强制全清，故实际全遮挡比例可能低于 25%。记录分组和覆盖后的比例。此例外只作用于训练，评测 GD 必须连 gap 一起全遮挡。AE 始终接收掩码前数据。退化测试图案不参与策略训练。

## 3. 损失、梯度和更新时机

### 3.1 PPO 主目标

沿用 [本地 PPO](../../../rsl_rl/algorithms/ppo.py#L161-L329)。令 $D_t$ 为结束，$U_t$ 为截断且非失败，$R_t$ 为价值目标，$V_t$ 为采样期价值。截断使用当前价值补偿，与 [上游实现](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L1203-L1242) 一致。禁止把自动重置后的首帧当作上回合的下一状态。

$$
\delta_t=r_t+\gamma U_t V_t+\gamma(1-D_t)V_{t+1}-V_t,\quad
A_t=\delta_t+\gamma\lambda(1-D_t)A_{t+1},\quad R_t=A_t+V_t.
$$

用整轮标准化优势 $\hat A$ 和采样动作的对数概率比 $\rho=\exp(\log\pi_\theta-\log\pi_{\rm old})$。令 $V_c=V_t+\mathrm{clip}(V_\phi-V_t,-\epsilon,\epsilon)$。

$$
L_\pi=-\mathbb E\min(\rho\hat A,\mathrm{clip}(\rho,1-\epsilon,1+\epsilon)\hat A),\quad
L_V=\mathbb E\max((V_\phi-R)^2,(V_c-R)^2),\quad
L_{\rm PPO}=L_\pi+L_V-0.01\mathbb E H(\pi_\theta).
$$

取 $\gamma=0.99,\lambda=0.95,\epsilon=0.2$。每轮 24 步、5 个 epoch、每个 epoch 4 个小批，Adam 初始学习率 2e−4，目标 KL 0.01，自适应学习率，梯度范数上限 1。首版单设备、FP32、无 RND 或对称增强，避免打乱视觉配对。原版主参数一起裁剪，本地 PPO 分别裁剪 actor、critic，保留本地语义并报告两者范数。

### 3.2 蒸馏与监督

按论文式 8，$\operatorname{sg}$ 表示目标不参与反向传播。两项分别在控制步和视觉帧上求平均，向量内部使用平方和，各自权重 1。速度和图像按元素取均方误差。

$$
L_{\rm distill}=\mathbb E_j\|z^S_j-\operatorname{sg}(z^T_j)\|_2^2+
\mathbb E_t\|b^S_t-\operatorname{sg}(b^T_t)\|_2^2,\quad
L_v=\mathrm{MSE}(\hat v,v),\quad L_{\rm AE}=\mathrm{MSE}(A(d),d).
$$

| 目标 | 唯一更新对象 | 梯度边界和建议步频 |
|---|---|---|
| $L_\pi$ 与熵 | 共享动作头、分布、被选中的教师编码器 | 仅教师新帧重算 Scan 且 k<5000。保持步、学生地形、估计速度和学生上下文均分离。Priv 仅教师行重算 |
| $L_V$ | critic | 与策略共用主 Adam，特权真值只服务价值与辅助监督 |
| $L_v$ | Estimator | 独立 Adam 1e−4，每轮 5×4 小批，估计值不向 PPO 传递梯度 |
| 上下文项 | Hist | 独立 Adam 2e−4，全部环境 5×4 小批，用本轮 PPO 后的 Priv 作为固定目标 |
| 地形项 | TCF，包括 GRU | 独立 Adam 1e−3，全部环境的完整视觉窗口，2 个 epoch，沿环境轴分 16 批。对齐同帧扫描，主更新后重算固定目标 |
| $L_{\rm AE}$ | AE | 独立 Adam 1e−4，每张新帧批一次更新。按最多 512 环境分块，损失乘块大小占比后累积，所有块完成再 step |

所有优化器参数集合互斥，逐项清梯度、反向、裁剪和更新。AE 与 TCF 不共享卷积权重。策略和辅助损失不得用一个未隔离的大计算图一次反传。调用采样时处于 [inference_mode](../../../rsl_rl/runners/on_policy_runner.py#L87-L124)，跨步数据写入在推理模式外创建的普通预分配缓冲区，或在模式外 clone 后再进入梯度计算。仅 detach 推理张量不足以保证可用于反传。

### 3.3 论文与代码的对照口径

| 差异 | 主实验的选择 | 对照和影响 |
|---|---|---|
| [历史损失](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L1582-L1599) 取样本 L2 再平均，[视觉损失](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L986-L1028) 取元素 MSE | 论文式 8 的两项平方 L2 | 对照采用源码两种归约。32 维平方和为元素 MSE 的 32 倍，历史项还会改变梯度随误差的尺度 |
| [原版 priv_reg](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L1531-L1548) 在 inference_mode 下计算 | 只记录距离，不引入反向正则 | 原版把无梯度项加入标量，不应误加对 Priv 的蒸馏梯度 |
| [速度估计](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L1476-L1495) 在 PPO 小批内重算并独立更新 | 采样期缓存速度和学生上下文，完成 PPO 后做监督 | 保证重算时学生条件固定。与上游后续小批所见速度可能不同，复核时比较同一输入的概率比与 KL |
| [原版 AE](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L743-L784) 在采样中更新 | 延后至 update，仍按新帧顺序逐帧更新 | AE 不参与训练掩码决策，避免在本地推理模式反传。保留逐帧更新次数 |
| 本体历史、地形标志、全局拒绝滤波 | 主实验按源码取过去 10 帧，使用管理器首帧回填。两标志恒零，阈值即时拒绝 | 分别测试论文含当前帧的 10 帧窗口、上游起始填充、仿真地形标志和指数滤波。训练输入变化需重训，滤波可用同一模型复评 |

以上是可审查的实现差异。按单变量分别对照，保存实际配置与指标，不能把源码对照和论文口径混在同一结果行。

## 4. 让 PPO 回放与视觉时序各自对齐

### 4.1 数据结构

[现有存储](../../../rsl_rl/storage/rollout_storage.py#L141-L209) 根据初始 TensorDict 的全部键分配每控制步空间。若直接传环境字典会把整轮图像分配到 PPO，还缺少采样角色。建议覆盖 `construct_algorithm`，先创建训练用字典样本（仅设置键、形状和类型，不推进状态），再委托 [PPO 工厂](../../../rsl_rl/algorithms/ppo.py#L448-L485) 构造 `RolloutStorage("rl")`、模型和算法。`algorithm.class_name` 使用 `rsl_rl.algorithms.trustloco_ppo:TrustLocoPPO`，actor 同样用完整模块路径。无需修改默认工厂或公共 runner。

| 存储 | 写入时机与字段 | 生命周期 |
|---|---|---|
| 标准 PPO 观测 | [24,N,*]。主实验存拆分后的 current、history（展平）、scan、velocity、priv，不重复存原始 policy，加 `role_s:bool[1]`、`frame_new:bool[1]`、`z_used:32`、`b_student:20`、`v_hat:3` | 全部键共享同一小批索引。动作、旧 log π、分布参数、价值、优势和回报沿用原字段 |
| 视觉序列 | 每个新帧存 [N,55,85] 的原图、[N,25] 的可见位、全局拒绝、Hist 窗口的末 5 帧本体、当帧扫描、累计 reset、帧序号 | 按时间追加，按环境切批。保留不足 8 帧的尾段跨轮使用，预留最多 7+5 帧容量，AE 另记已消费位置 |
| 在线状态 | 每环境 GRU [1,N,128]、教师与学生各 [N,32] 的保持值、待重置位、固定掩码组与下一重采样时刻 | 不随 PPO 清空，结束行单独清零。角色变化不清学生记忆 |

`TrustLocoActor` 继承 MLPModel，覆盖 `_get_latent_dim` 使其返回 112，配置动作头与 GaussianDistribution，再通过 `get_latent` 按第 1 节组装输入。教师行根据 priv 重算上下文，仅在教师新帧用当前 Scan 覆盖缓存，其余使用 `z_used`。用可微索引写回保留梯度。学生行读取缓存的 `b_student`。actor 注册 Scan、Priv、动作头、分布，辅助子网由算法单独持有，避免进入 PPO 默认优化器。critic 用标准 MLPModel，主实验 obs_groups 显式列出 `current, scan, velocity, priv, history`。`construct_algorithm`、`act` 和 `compute_returns` 共用一个无状态的本体切片函数，最后一步只构造 critic 所需输入，不得再次推进 GRU、掩码或写入视觉序列。`process_env_step` 的步后观测不覆盖步前快照。可选 790 维对照在 PPO 内保存 570 维 policy 而不重复存 current，actor 在需要时取末帧。

### 4.2 一轮执行顺序

```text
开始第 k 轮，确定角色与冻结状态
  重复 24 次
    act(obs_t)
      从唯一的 policy 时序组拆出当前帧、Hist 窗口和 TCF 窗口
      新视觉帧才更新训练掩码、全环境 TCF 和教师扫描缓存，写入视觉序列
      计算全环境 Hist 和 Estimator，形成独立的步前训练快照
      super().act(snapshot) 保存动作、旧概率、分布和当前价值
    env.step(action) 返回下一观测、奖励、done、extras
    process_env_step(...)
      调用基类登记本步并处理超时
      累计 done，清除结束行两类保持值和 GRU
  super().compute_returns(按同一规则拆出的末步 critic 输入)
  update()
    保留本轮监督所需的观测视图，调用 super().update() 执行 PPO
    用当前轮样本监督 Estimator 和 Hist，按新帧先后训练 AE
    用所有完整的 8 帧窗口训练 TCF，只移除已消费窗口
    更新计数器，返回 loss_dict 和 stats_dict
```

- `PPO.act` 到 `process_env_step` 之间只保留观测引用。打包时复制可能被环境原地写入的字段。新帧条件来自环境时钟，禁止用轮内步数取模。教师保持帧使用采样值，不能从当前扫描重建旧帧。k 跨阈值时按原角色回放旧样本，切换只影响新采样。
- [基类 clear](../../../rsl_rl/storage/rollout_storage.py#L205-L209) 只重置写指针，故可在 update 前保留已填满的视图并在下一次采样前消费。辅助监督可独立打乱控制步的完整配对，不能用 PPO 批次重构图像时间顺序。若将来 clear 改为擦除内容，测试须发现视图失效。
- 24 步通常只产生 4 或 5 张新帧。以初始 t=0 有帧为例，首轮取 0、5、10、15、20，次轮取 25、30、35、40、45。第二轮训练 0–35 的 8 帧，40 和 45 留给后续，AE 仅更新新增 5 帧。若一回合在 t=21 之后结束，t=25 前清零该行，其他行保持连续。
- [原版 TBPTT](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L929-L1030) 按可用完整窗口的前缀训练。每 epoch、每环境小批起始隐藏状态置零，连续窗口间传递分离的末状态，窗口内按 reset 切断旧回合。每段反传后截断，累计到本批末再裁剪和 step。在线 GRU 与重放隐藏态分开管理。批首零状态与在线连续状态可能不同，单独观测首帧误差。
- 日志区分“本轮没有完整窗口”和“损失为零”。保留四项辅助损失、Scan 新帧有梯度的样本比例、各模块梯度范数、角色占比、各地形有效可见率、保持帧数、重置次数和未消费帧数。

## 5. VTE 标定与推理

### 5.1 训练 AE 和建立 Patch Memory Bank

[AE 结构](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/modules/depth_autoencoder.py) 为单通道输入，卷积 1→32 核 5、32→64 核 3，各接 ELU 和 2 倍最大池化。展平后压到 32 维，再还原特征图并经两次转置卷积和双线性插值返回 55×85。只用重建 MSE 训练，梯度图误差用于判别。TCF 的 8 维 token、AE 的 32 维瓶颈、记忆库的 64 维特征不可混用。

1. 按环境方案的 4 类地形 × 10 档难度 × 建库和校准两份，共 80 份独立采集样本检查种子互斥、回合数、帧数和检查点摘要。冻结 AE，在最后一层卷积块输出做 3×3 平均池化（步长 1，填充 1），自适应平均到 5×5，按位置展平并对通道做 L2 归一化，得到 [N,25,64]。见 [特征提取](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/trustloco/vte.py#L22-L43)。
2. [建库算法](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/trustloco/calibration.py#L22-L39) 从 16000×25 个向量中全局均匀抽 50000 个候选，以固定种子 0 的 64→32 随机投影做最远点遍历，选 5000 个。保留原始 64 维向量和原始索引模 25 的位置标签。检查每个位置非空。5000 是总容量。
3. 对独立的 4000 帧校准集按位置查精确欧氏最近邻。每个位置取距离分布的 99.5% 分位乘 1.05。保存 AE 权重、候选索引、位置、25 个阈值、两项全局阈值、种子和来源摘要。不同检查点、不同预处理、缺位置或无效阈值应拒绝加载。

$$
\delta_p(d)=\min_{v\in B_p}\|F_p(d)-v\|_2,\qquad
\tau_p=1.05\,Q_{0.995}(\delta_p(d_{\rm cal})),\qquad
m_p=\mathbf 1[\delta_p\le\tau_p]\,(1-f).
$$

### 5.2 全局门控

记 $e=A(d)-d$。计算 $E_0=\operatorname{mean}(e^2)$，$E_1=(\operatorname{mean}((\Delta_x e)^2)+\operatorname{mean}((\Delta_y e)^2))/2$，差分取相邻像素。用真实完全遮挡帧分别求两个误差均值作为阈值。主实验中任一严格超限即令 $f=1$。非有限输入先拦截，整帧置拒绝并填安全值，禁止 NaN 传播。

[源码门控](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/trustloco/vte.py#L86-L142) 对通过两项检测的指示量 $a_j$ 做 $p_j=0.87p_{j-1}+0.13a_j$，初始 1，$p_j\le0.5$ 判整帧拒绝，非有限误差立即拒绝。自初始状态起连续 5 帧失败后 $0.87^5<0.5$，第 4 帧仍未越界。局部拒绝仍逐帧生效。回合结束按行重置 $p$。记录全局判定和最终掩码两个量，以区分局部全部拒绝和整帧拒绝。

## 6. 生命周期和文件范围

| 拟新增文件 | 责任 |
|---|---|
| `rsl_rl/algorithms/trustloco_ppo.py` | 工厂、角色与掩码调度、步前打包、辅助更新、状态保存恢复 |
| `rsl_rl/models/trustloco.py` | 专用 actor、历史与速度网络、仅学生推理组合 |
| `rsl_rl/modules/trust_fusion.py` | 像素掩码、视觉和本体 token、查询、MHA、GRU 单步与序列路径 |
| `rsl_rl/modules/visual_trust.py` | AE、特征库构建、阈值标定、VTE 推理与校验 |
| `rsl_rl/storage/depth_sequence.py` | 有序帧、跨轮尾段、重置位和分段读取 |
| `tests/algorithms/test_trustloco_ppo.py`、`tests/modules/test_trust_fusion.py`、`tests/modules/test_visual_trust.py` | 分别覆盖更新及恢复、时序掩码、标定与拒绝 |

保留默认 PPO、RolloutStorage 和 OnPolicyRunner。配置通过完整类路径解析，先不扩展通用 API。若未来使用多卡，独立网络还需显式广播和梯度归约，当前设计不宣称已覆盖。

- **恢复训练。** 扩展 train_mode、eval_mode、save、load 和 get_default_load_cfg。保留基类模型及主优化器，再保存四个辅助网络和优化器、调度计数、冻结状态、分组和随机数状态。runner 的 iter 是已完成轮号，下一轮 k=iter+1。随检查点保存输入时间窗及首帧填充约定。需额外核实 Manager 环境的课程状态保存接口，若没有 checkpoint/restore，需在任务侧补齐地形等级和列号的保存恢复，不能仅凭 runner 权重声称课程已恢复。若仿真不能精确恢复，恢复时开启新回合，清空所有在线状态与残余视觉帧，记录丢弃数，不能把旧尾帧拼入新轨迹。仅在完整恢复仿真和时钟时才恢复未消费窗口及其 AE 游标。
- **部署。** 覆盖 get_policy，组合仅含 Estimator、Hist、TCF、共享动作头的确定性学生，附带独立 VTE 包。调用端按新帧执行 VTE，传入唯一的本体时序组 policy、原始归一化深度、可信位、全局拒绝、帧标志和显式状态。学生内部复用训练时的本体切片和掩码填充。返回 16 维均值及新隐藏态、保持值。reset(dones) 同步清理 VTE 和学生状态。干净采集显式全信任，不依赖尚未建立的库。常规推理缺标定包应明确报错。
- **导出。** 默认 MLP 导出绕过自定义特征路径。用专用封装导出只含学生的张量计算图，VTE 检索与阈值包独立交付。JIT/ONNX 如未支持，显式拒绝不完整导出。部署测试直接移除 scan、priv、velocity、terrain_id 和 critic，检查推理仍能执行。

## 7. 验证方法与失败判据

以下是后续建议测试，尚未运行。先用小张量固定初值，再在 r3la 的真实步进中复查。

| 检查 | 预期证据 |
|---|---|
| 本体与价值输入 | 用环境号、时间戳和项号标记每帧。核验 11×57 中末帧只出现一次，Hist 和 TCF 截止 t−1，critic 847 维。对照 10×57 含本帧且 critic 790 维。检查末步估值不改变在线状态。速度真值变化不改变 actor 输出（固定其余输入） |
| 接口和调度 | N=4 时 k=2999、3000、4000、5000 的学生行数应为 0、0、2、4。第 5000 轮冻结 Scan，第 6999/7000 轮跨掩码边界。resume 后判定一致 |
| PPO 概率重放 | 更新前固定同一批原动作，打乱顺序再复算，概率比接近 1。全教师、混合、全学生与无新帧均测试。保存旧动作应为环境裁剪前值 |
| 梯度路径 | 逐个损失单独 backward，非退化输入验证目标子网有有限非零梯度，禁止路径为零或 None。检查冻结后权重不变、参数 ID 不重复。用小规模双精度中心差分验证连续部分，避开裁剪和硬阈值拐点 |
| 序列 | 首轮 5 帧无 TBPTT 更新，次轮后剩 2 帧，AE 共消费 10 帧。跨控制步异步结束、一窗内多次结束与批首重置分别测试。对相同初态比较单步和展开序列，扰动重置前输入不改变重置后结果 |
| 视觉退化 | 改动被拒区像素，固定历史与初态，输出不变。全拒时视觉注意力为零、本体注意力总和为 1，无 NaN。验证 gap 训练例外不会覆盖 GD |
| 标定 | 构造异位置近邻陷阱、空位置、重复种子、阈值相等、任一全局超限、连续 4/5 帧与按行复位。检查点摘要错误时加载失败 |
| 集成 | 固定确定性轨迹比较训练学生、独立回放和部署输出。移除特权输入仍可运行。验证超时有补偿、跌倒无补偿，并回归已有 PPO、存储和 runner 测试 |

记录控制步吞吐、采样与更新耗时、峰值显存和分模块梯度。对 [上游 update](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L1442-L1449) 一次物化所有小批的做法，迁移时直接使用本地迭代器。重点监控序列尾段、AE 重建与最近邻临时张量的峰值。上述均属设计预估，不含优化收益声明。
