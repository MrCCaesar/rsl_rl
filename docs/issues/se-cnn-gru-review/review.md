# CNN 与 GRU 对称等变实现审查

2026-12-31 · rsl_rl/dev `426bba3` · [范围](requirements.md) · [实验](experiments.md) · [审查取舍](decisions.md)

**优先消除 SEGRUModel 临时普通 GRU，再收敛 CNN 的镜像计算。** 只有前者像旧 ResidualSEMLP 一样完全丢弃一套有参数的网络。CNN 取普通卷积的偶数行作为共享权重，直接改为半通道初始化会改变这些值。两者均未发现类似旧残差网络的冗余正交分解。

本文为修订版 1 的历史分析，代码行号指向审查时的提交。修订版 2 的实施结果见[当前状态](state.md)。

## Standards

依据 [AGENTS](../../../AGENTS.md)、[CONTRIBUTING](../../../CONTRIBUTING.md) 及仓库配置，未见明确的非工具类硬性违规。下面 5 项为可维护性判断，排名仅表示本次简化的建议顺序。

| 项目 | 类型 | 推荐处理 | 复杂度、收益与风险 |
|---|---|---|---|
| 1. GRU 先建后换及归一化替换 | 构造 | 优先处理 GRU，归一化暂留 | 中等。删除整套无效普通核心，需确定随机序列要求 |
| 2. CNN 镜像规则 | 实现逻辑 | 明确首层与后层语义，合并后层翻转 | 低。局部等价有证据，不能推断训练加速 |
| 3. GRU 两个调用点 | 实现逻辑 | 共用最终算子调用，保留状态和缓存策略 | 低。减少参数漂移，收益有限，须保留两种训练标志 |
| 4. CNN 全通道构造与二次遍历 | 构造 | 单独评估半通道构造，优先保留普通 CNN 的组网循环 | 中等。去除无用采样与复制，影响普通层构造边界与随机流 |
| 5. 通用执行层识别 GRU | 结构 | 目前保留专用分支 | 单一特例改为多态未必更简单，错误分派风险较高 |

### 1. 直接构造最终 GRU 核心

[模型包装](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/models/rnn_model.py#L61-L75) 创建 [RNN](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/rnn.py#L28-L33)，其中 `rnn_cls(...)` 已初始化普通 nn.GRU。[SE 适配层](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/models/se_model.py#L149-L152) 随后执行 `self.rnn.rnn = SEGRU(...)`。单独实例化 [SEGRU](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_gru.py#L21-L32) 并无此问题。E2 的双层例中先建的 2880 个参数元素全部被丢弃，最终核心只注册 1440 个。此处是构造工作量，最终模型参数量不会继续下降。

推荐让现有 RNN 状态容器在创建时就接收选定的核心。可沿 RNNModel 到 RNN 增加一个内部可选核心构造入口，SE 路径基于已有向量镜像、隐藏宽度及层数就地创建 SEGRU，普通路径沿用 GRU/LSTM 选择。仅传递构造所需信息，不在模块上持久保存工厂。维持先建 MLP 头再建循环核心的时机，不复制 [rollout、带掩码批更新、reset、detach](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/rnn.py#L35-L84)。拒绝直接把外层 self.rnn 换成 SEGRU，这会丢失上述语义并改变路径。

[MLPModel](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/models/mlp_model.py#L60-L66) 与 [SE 适配层](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/models/se_model.py#L149-L150) 在开启向量观测归一化时也有先建后换。普通归一化只分配统计缓冲区，不做权重采样。为此给所有模型增加额外接口的收益较小。保留 [SE 的镜像矩合并](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/normalization.py#L90-L102)，它与 CNN 内部禁止使用普通 BatchNorm2d 或 LayerNorm 是两件事。

### 2. CNN 首层只翻宽度，后续层同时交换输入对

[当前实现](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_cnn.py#L39-L45) 借 `self.check_width is None` 判断输入是否成对，宽度校验和通道语义耦合。建议让原始图像输入与成对特征的区别在分支中直接可读，避免维护两套能互相矛盾的标志。不能用输入通道奇偶性推断层级，双通道原图也只翻空间。

后续层把输入通道拆为 [输入对数, 2] 后，等价反射表达式为 `w.unflatten(1, (-1, 2)).flip((2, -1)).flatten(1, 2)`。保持输出行交错堆叠和偏置重复。E3 对照覆盖 24 组输出及权重梯度。无需引入通用置换矩阵或为卷积增加 SELinear 式的索引缓存。

[输出镜像](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_cnn.py#L118-L122) 可以把展平与非展平分支写成互斥，省去先构造 paired 再覆盖的步骤。仅当每通道只剩单个空间元素时，展平后的镜像才可直接退化为相邻配对。普通空间输出仍要交换通道对、翻水平位置且保持高度次序。独立 SECNN 可不展平，接入 [CNNModel](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/models/cnn_model.py#L78-L82) 时须展平。

### 3. 保留门控数学，仅收敛调用

[SEGRU](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_gru.py#L29-L56) 已复用 SELinear，`hidden.repeat(3)` 覆盖重置门、更新门、候选状态。第一层输入可带符号，隐藏状态和高层输入为相邻配对，不倒转时间。三门合并为一次原生 GRU 调用。保留两组偏置，候选门的递归偏置受重置门作用，不能与输入偏置直接相加。

[普通执行](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_gru.py#L50-L56) 和 [CUDA 无梯度推理](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_gru.py#L69-L98) 两处 `torch._VF.gru` 仅权重来源、初态处理及训练标志需要分别管理。可用小型私有函数接收已展开权重、已确定的 h 及显式 training，统一连续化和算子参数。保留前者 self.training、后者 False，避免每次推理都分配零状态。若为了统一而引入更多模式开关，保留两处调用更合适。

**不要把两个 ModuleList 改成逐层交错注册。** 检查点和优化器看到的顺序是先全部 `rnn.rnn.inputs.*`，再全部 `rnn.rnn.recurrent.*`。算子和 [标准 GRU 物化](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_gru.py#L34-L67) 每层则要求输入权重、递归权重、输入偏置、递归偏置。只比较参数数量或键集合会遗漏优化器位置错配。

### 4. CNN 构造的三种选择

[普通 CNN](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/cnn.py#L58-L126) 负责逐层配置、padding、池化、输出尺寸和模块编号。[SECNN](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_cnn.py#L91-L122) 在其后遍历并替换卷积，用 [偶数行副本](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_cnn.py#L30-L39) 形成独立参数。E2 中普通卷积合计 492 个参数元素，最终 246 个。镜像网格检查额外要求滑窗左右对齐，普通输出尺寸向下取整不能替代它。

| 路径 | 做法 | 取舍 |
|---|---|---|
| 保守 | 保留普通卷积后取偶数行，只做第 2 项 | 保留现有随机调用，维护成本最低 |
| 折中 | 复用普通 CNN 的逐层构建，在创建处立刻转换当前完整卷积 | 易保留原采样顺序，但仍要初始化全部行并复制，接口成本未必值得 |
| 直接构造 | 共用原建层循环，仅把卷积创建点交给私有构建方法。SE 分支用半输出通道的 Conv2d 初始化并直接注册其 weight、bias | 保留原 fan-in 初始化规则，消除整宽采样和切片复制。后续层仍以完整逻辑通道数为输入。需允许初值变化，单独验证 |

不建议复制完整 CNN 构造器，也不要把半宽 Conv2d 注册为新的子模块。否则会改变 `cnns.<图像键>.<序号>.weight` 等路径，还会使 [SequentialExecution 的直接参数收集](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_execution.py#L287-L298) 漏掉嵌套参数。直接构造时可先保留现有网格检查遍历，除非能在同一个尺寸计算点同时验证卷积和池化，否则不必强求单次遍历。

### 5. 保留不同执行机制

[公共分派](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_execution.py#L246-L284) 用 `hasattr(self, "_gru_inference")` 识别 GRU。只有一个例外，暂不增加通用后端框架。若以后出现第二种特殊执行路径，可考虑只抽出末端分派并保留上游保护。

- CNN 使用 [channels_last 展开权重](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_cnn.py#L124-L136) 和固定形状推理图。GRU 无梯度推理使用按 CUDA 流、参数版本和地址失效的 cuDNN 打包缓存，零初态按批大小复用。两者的训练路径可用 [前后向图](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/modules/se_execution.py#L187-L216)，不能将 GRU 双输出直接塞入单输出推理图。
- 两个核心均没有直接使用 ResidualSEMLP 的 Triton 成对算子。将卷积改为自定义内核、拆出手写门控或重做缓存属于独立性能项目。当前无性能目标，不推荐据此改动，也没有耗时或峰值显存收益结论。

## Spec

依据[配置指南](../../../docs/guide/configuration.rst#L1123-L1205)及 [ADR](../../adr/0001-mirror-equivariant-policies.md)，支持范围内未发现已证实的镜像约束错误或范围扩张。以下 2 项分别涉及可观察行为和验证覆盖。

1. **新建编码器也提示共享。** [配置示例](../../../docs/guide/configuration.rst#L1153-L1160) 只传 cnn_cfg。[SE 适配层](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/models/se_model.py#L42-L61) 实际按其建层，再[传给父类](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/models/se_model.py#L97-L101)。[父类](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/models/cnn_model.py#L59-L62) 只看 cnns 是否为空就打印正在共享并忽略配置。E2 已复现，参数正确。可在[实际共享处](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/algorithms/ppo.py#L397-L401) 提示，或将父类信息改成仅说明收到预建编码器。不能因此删除共享对象身份、图像组及镜像类型校验。
2. **实际 ONNX 连续状态缺少持久回归。** [部署约定](../../../docs/guide/configuration.rst#L1168-L1174) 要求 TorchScript 内部状态和 reset、ONNX 显式 h_in/h_out。[当前 GRU 测试](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/tests/models/test_rnn_model.py#L298-L317) 调用 ONNX 包装器，[PPO 测试](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/tests/algorithms/test_ppo.py#L607-L614) 核对脚本化输出和错误宽度。E4 额外实际导出并重载两种模型，两步均通过。未来若改动导出或初始化，宜在现有测试文件中保留小型真实产物对照。

**执行边界。** E5 的 cuDNN eval 反向限制也出现在物化标准 GRU 中。推理、训练和 eval 开梯度要分别验证。现有 [物化导出](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/models/se_model.py#L154-L165) 会临时构造标准层并复制权重，这是部署转换。不能把它当作训练构造时的浪费直接删除。

## 实施选择与验收建议

- **若要跨版本同种子复现**，先做第 2、3 项和共享提示修正，保留两处原始采样。若允许初值变化，优先做第 1 项，独立评估第 4 项的直接构造。删除普通 GRU 采样会改变后来的 SEGRU 及后续模型，CNN 改采样还可能改变同一模型之后建立的 MLP 头。实施前单独确认此取舍。
- **兼容性**。保持同一镜像配置、模块编号、参数名称、形状、顺序及共享对象身份。用旧 dev 的 PPO CNN、PPO GRU 和 SAC CNN 检查点严格加载，核对参数与优化器槽位，固定输入和后续随机状态续训一步。相同权重、设备、精度和确定性路径下优先逐元素比较输出、输入梯度、全部参数梯度以及 GRU 初态梯度。区分镜像变换的浮点误差和同路径改动造成的偏差。
- **专项目标**。CNN 覆盖奇偶输入通道、非平凡空间输出、各 padding、步长、膨胀、局部和全局池化、错位网格和错误宽度。GRU 覆盖单层和多层、零及非零初态、掩码批训练、局部 reset 与 detach、输出和末状态共同求导。确认普通 CNN、GRU 和 LSTM 不变。
- **执行和部署**。验证训练图反向、无梯度权重更新、切换批大小及流、外层捕获与回退，复跑 E1 和 E4。性能改造另行约定指标和阈值，之后才做同条件耗时、峰值显存及梯度对照。

**结论**　Standards 有 5 项判断性建议，首要是完全丢弃的普通 GRU。Spec 有 2 项发现，优先补齐真实 ONNX 状态回归。当前仅完成审查。
