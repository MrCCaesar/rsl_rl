# 仓库历史附录 · rsl_rl

本页收录合并前其他工作的原始确认、进度和核验结论，仅供追溯。各节的修订号和授权均局限于当时的工作。TrustLoco 的范围见[统一需求](requirements.md)，进度见[当前状态](state.md)。

CUDA 缓存分析使用 `dev` 的 `7729fec`。源码和前序分析均链接至该提交，避免与当前分支混淆。

## CUDA 缓存字段分析

### CUDA 缓存字段分析 需求

**CUDA 缓存字段声明的归属**

修订版 1 · 2026-12-31

#### 用户确认

「接下来分析一下之前暂时保留的方案A2，看看是否有必要将缓存字段声明下沉到各个子类，进一步消除公共CUDA执行层对GRU的依赖，先给出方案，暂时不改代码。」

「确认以上需求和验收标准，先分析一下各个方案，看看是否有必要实施A2，暂时不改代码。」

#### 范围

基于已完成的 A1，分析 rsl_rl/dev 中 _CACHE_KEYS 的职责、各模型的缓存字段、字段声明与生命周期管理的耦合、__getstate__()、_clear_cache()、_apply() 及外部 CUDA Graph 捕获清理机制，评估对代码复杂度、扩展性和维护成本的影响。

- A1 保持当前统一缓存字段声明。
- A2 将缓存字段声明下沉到各个子类。
- A3 公共缓存字段由基类声明，子类增量扩展。
- A4 统一缓存字段命名，由各模型管理具体缓存内容。

#### 验收标准

1. 对比各方案的代码复杂度、职责划分、维护成本及潜在性能影响。
2. 保留现有 CUDA Graph、cuDNN 和 Triton 执行机制。
3. 保持缓存创建、失效、释放、复制及序列化行为一致。
4. 分析对前向、梯度、检查点和优化器兼容性的影响。
5. 明确判断是否值得实施 A2，给出推荐方案及后续验证方法。

仅进行分析，暂不修改实现代码和测试，暂不创建功能分支及工作树，不提交、不推送，暂不设性能提升指标。

#### 变更历史

- 2026-12-31，用户确认上述分析范围、约束和验收标准，建立修订版 1。

### CUDA 缓存字段分析 状态

**当前状态**

2026-12-31 · [修订版 1](#cuda-缓存字段分析-需求) · rsl_rl/dev `7729fec`

本轮分析完成。[方案对比](#cuda-缓存字段分析-分析)覆盖缓存职责、清理时机、执行与兼容性风险和后续验证方法。[建议](#cuda-缓存字段分析-决策)保留 A1。如需隔离后端私有名称，优先 A3。仅在清单必须精确排除未使用的父类字段时考虑 A2。

[基线验证](#cuda-缓存字段分析-实验)中 17 项现有测试和 12 组缓存检查通过，另核对了清理后反向与两种外层捕获。五份记录的适用 pre-commit 检查及本地链接检查通过。仅新增本目录的分析记录，未改实现和测试，未创建分支或工作树，未提交或推送。

无未解决的分析阻塞。候选方案尚未实施，未对其进行数值、优化器续训或性能验证。当前无需变更，若后续决定实施，先确认具体方案和验收范围。

### CUDA 缓存字段分析 分析

**是否需要把 CUDA 缓存字段下沉到子类**

2026-12-31 · rsl_rl/dev `7729fec` · [需求](#cuda-缓存字段分析-需求) · [实测](#cuda-缓存字段分析-实验) · [决策记录](#cuda-缓存字段分析-决策)

**建议保留 A1，暂不实施 A2。** 现有公共层只保留一个 GRU 特有字段名。A2 可以消除这个名称依赖，但会让子类重复声明由父类创建的训练缓存。若以后明确要求公共代码不出现任何后端私有缓存名，优先采用 A3。如果还要求各类只清理自己实际可能创建的属性，再选 A2。

#### 依赖在哪里

[公共层](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/modules/se_execution.py#L22)把三个实例属性列为临时缓存。普通 CUDA 前向直接按梯度开关[取用图执行器](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/modules/se_execution.py#L275-L281)，不会遍历清单。[SEGRU](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/modules/se_gru.py#L50-L55)自行负责执行选择，公共层没有导入 SEGRU，也不解释打包权重的内容。

| 模型 | 带梯度，train | 关闭梯度，train 或 eval |
|---|---|---|
| SEMLP、SECNN、ResidualSEMLP | `_training_cache` | `_inference_cache` |
| SEGRU | `_training_cache` | `_dense` |

上表限于满足快速路径条件的调用。SEGRU 在 eval 且开启梯度时走普通前向。四类模型共用的[图执行器](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/modules/se_execution.py#L179-L216) 在前三次预热时就存在，第 4 次同键调用才创建图。形状、梯度需求、参数地址、流、模式和重放状态参与匹配，推理权重按参数版本刷新。[GRU 推理](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/modules/se_gru.py#L78-L107)首次就缓存权重，按流、参数版本和地址决定更新，在可用时做 cuDNN 打包。省略初态时可复用零张量，批大小变化只需替换零张量。训练和推理缓存能同时存在。

字段清单只有三处直接读取点，三处必须一致。

| 读取点 | 职责 | 漏掉字段的后果 |
|---|---|---|
| [`__getstate__`](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/modules/se_execution.py#L222-L227) | 排除缓存和外部接管标记 | 整模块复制或序列化可能携带派生张量或图句柄，影响[训练图内部复制](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/modules/se_execution.py#L86)和[残差网络导出](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/modules/se_mlp.py#L364-L367) |
| [_clear_cache](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/modules/se_execution.py#L229-L235) | 移除实例引用，供设备或精度转换及[编译前清理](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/utils/utils.py#L334-L339)复用 | 旧缓存可能跨设备、精度或编译边界存留 |
| [_execute](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/modules/se_execution.py#L246-L260) | 作用域内发现任一缓存时，登记退出清理回调 | GRU 仅推理时若漏掉 `_dense`，不会登记回调。混合使用时训练缓存会触发登记，但清理仍会漏掉推理权重 |

[外层作用域](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/utils/utils.py#L365-L398)既用于预热，也用于实际捕获。无作用域的原生捕获可能要等下一次普通 CUDA 调用才清理。`_external_capture` 表示外层已接管执行，复制时排除，清缓存时保留。不能把它合入清单。删除实例属性只解除模型的引用，[未完成反向的输出](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/modules/se_execution.py#L109-L152)仍可持有训练图。详见实测 E3、E4。

#### 四种方案

| 方案 | 声明方式 | 维护收益 | 代价与选择条件 |
|---|---|---|---|
| **A1 统一清单** | 沿用模块常量，三类名称均登记 | 零改动，清理规则集中，已有测试覆盖 | 新增特有字段需改公共文件。若其他模型用同名属性存放持久数据，可能被误删或漏存。目前没有发现这样的用法 |
| **A2 精确覆写** | 按[上次定义](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/docs/issues/se-cuda-dispatch/analysis.md)，基类列训练和推理图，GRU 覆写为训练图和打包权重 | 四类模型各自只处理两个相关字段，隔离同名属性 | GRU 依赖父类的训练字段名，未来父类新增公共缓存须同步检查覆写。三个使用默认实现的模型无需重复声明 |
| **A3 增量扩展** | 基类列训练和推理图，GRU 在类定义时追加 `_dense` | 公共层不含后端名称，GRU 自动继承后续公共字段 | GRU 清理时仍会检查不存在的 `_inference_cache`，该名称仍须保留给基类。适合出现更多私有字段时使用 |
| **A4 统一命名** | 将 GRU 的 `_dense` 改名为 `_inference_cache` | 只保留两个公共名字 | 同一属性在默认路径是带 call 方法的执行器，在 GRU 中是三元组。误用父类推理路径会发生类型冲突，还要修改依赖旧名的[测试](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/tests/models/test_rnn_model.py#L353-L374)。不建议 |

A2 与 A3 都只需在公共类和 GRU 中声明不可变类元组，三处读取点统一使用当前实例解析到的类声明。无需给每个实例分配容器、动态拼接元组或新增清理方法。A3 的关键是由父类声明自己创建的资源，子类只补充自己新增的资源。A2 则适用于需要排除部分父类字段的情况。

#### 行为与验证边界

- **执行和性能。** A2、A3 均可保持 CUDA Graph 捕获与重放、cuDNN 打包、[Triton 路径](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/modules/se_mlp.py#L278-L354)及所有回退条件原样。清单多一个名称不会创建相应缓存。少检查一个名称只影响部分 Python 生命周期操作，外层登记还会短路。没有证据表明可提升训练吞吐或降低峰值显存。
- **数值与兼容性。** 声明调整本身不触及计算、半矩阵共享、参数注册或排序。按 [PPO](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/algorithms/ppo.py#L331-L358) 和 [SAC](https://github.com/MrCCaesar/rsl_rl/blob/7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2/rsl_rl/algorithms/sac.py#L347-L392) 的保存方式，模型与优化器 state_dict 预计无需迁移。完整对象复制和序列化另受 `__getstate__` 影响。以上为设计推断，候选实现尚未验证。
- **后续若实施。** 在同一环境、同一权重、输入与上游梯度下对照 A1，逐项检查四类模型的前向、输入和参数梯度，以及 GRU 末状态和初态梯度。验证无缓存、仅预热、单类缓存和两类共存，重点复测 GRU 推理独占及混合状态下的外层捕获、复制、迁移、编译、待反传输出。用旧检查点严格加载并恢复优化器，对照下一次更新。沿用[现有用例](#cuda-缓存字段分析-实验)，只针对未覆盖的行为补最少回归测试。

### CUDA 缓存字段分析 决策

**方案取舍**

2026-12-31 · [修订版 1](#cuda-缓存字段分析-需求) · [分析](#cuda-缓存字段分析-分析) · [基线](#cuda-缓存字段分析-实验)

建议保留 A1。本次只给出建议，未授权实施。三个字段由同一套清理逻辑消费，公共层仅登记一个特有名称。现有 12 组检查没有发现漏清理或字段冲突。A2 需要让 GRU 同步维护父类训练图的字段名，尚无对应的实际收益。

若要求公共层完全移除 `_dense` 字面量，优先 A3，让 GRU 在父类清单上追加一个名称。若还要求每个模型的清单严格等于它会创建的字段，或父类名称发生实际冲突，再考虑 A2。A4 会使同一属性承载不同读取接口，暂不建议。

保持 `_external_capture` 独立。E4 证实真实捕获后清除内部缓存与解除外部接管的行为不同。

### CUDA 缓存字段分析 实验

**A1 缓存行为实测**

2026-12-31 · rsl_rl/dev `7729fec6796fd9dc63b72fe96e8e7c5d9033fbe2` · [分析](#cuda-缓存字段分析-分析)

NVIDIA RTX A5000，PyTorch 2.11.0+cu130，cuDNN 91900。使用现有虚拟环境和本地源码，关闭 Python 字节码写入，OMP_NUM_THREADS=1。E2–E4 使用内存内模型、CUDA FP32 和种子 23，未替换方法、修改类声明或保存模型。只验证当前 A1，未实现 A2–A4，未测耗时或峰值显存。

#### E1 现有回归测试

在仓库根目录用 zsh 执行以下命令。

```sh
python -m pytest -q -p no:cacheprovider --disable-warnings -rs tests/models/test_{mlp,cnn,rnn}_model.py -k 'se_cuda or se_external_capture or se_compile or residual_se or se_gru'
```

17 项通过，65 项未选，20 条警告。覆盖范围以筛选条件为限。

#### E2 缓存字段、复制与迁移

每组重新创建 train 模式模型。各模型分别执行仅开梯度 4 次、仅 no_grad 4 次、先开梯度 4 次再 no_grad 4 次。检查实例新增字段，确认图路径在第 4 次已有图。GRU 的 no_grad 路径使用打包权重。

| 模型及配置 | 输入形状 | 仅开梯度 | 仅 no_grad | 交替后 |
|---|---|---|---|---|
| SEMLP，隐藏层 8 | (8, 4) | `_training_cache` | `_inference_cache` | 两者 |
| ResidualSEMLP，宽 8，1 块 | (8, 4) | `_training_cache` | `_inference_cache` | 两者 |
| SECNN，2 到 4 通道，核与步长均为 2 | (3, 2, 8, 8) | `_training_cache` | `_inference_cache` | 两者 |
| SEGRU，隐藏层 8，2 层，无显式初态 | (4, 3, 4) | `_training_cache` | `_dense` | 两者 |

12 组均通过。每组都确认以下行为。

- 新建模型无三项缓存，预热前后 state_dict 键和 named_parameters 名称顺序保持相同。未比较会随训练更新的统计量，也未做优化器续训实验。
- `__getstate__`、deepcopy 和本地对象的 pickle 内存往返均不携带缓存，原件仍有缓存。
- 在 no_grad 下进入 capture_scope 并前向，作用域内旧字段仍在，退出时全部清除。此处没有真正捕获，未设置外部捕获标志。
- 再次普通 no_grad 前向可创建缓存，调用 double 后缓存清空。

#### E3 清理时有尚未反传的输出

使用 E2 的两层 GRU，输入形状 (4, 3, 4)，显式初态 (2, 3, 8)，两者都需要梯度。第 4 次前向后保存训练图弱引用，立即调用 `_clear_cache()`。实例字段已清除，训练图仍存活。损失为序列输出平方均值加末状态之和。对输入、初态和 8 个参数求梯度，与相同权重的 `_eager` 比较，两项输出和 10 项梯度各自的最大绝对差均为 0。删除两个重放输出并回收后，图弱引用失效。

这只验证该样例中的引用生命周期与数值，未测量分配器的显存回收。

#### E4 外层捕获的两种清理时机

两层 GRU 使用 eval、no_grad 和 (4, 3, 4) 输入。两种情形均在实际捕获前通过普通调用创建 `_dense`，重放后用 torch.testing.assert_close 默认容差对比普通前向的序列与末状态。

| 外层调用 | 实际捕获结束后 | 下一次普通 CUDA 前向后 |
|---|---|---|
| CudaGraphCallable，预热 1 次，预热后重新建立缓存 | 已清理 `_dense` | 仍无缓存 |
| 原生 torch.cuda.graph，侧流预热，无 capture_scope | 仍有 `_dense` | 已清理 |

两种路径都通过。真实捕获后 `_external_capture` 为真，显式清缓存后仍为真。序列化状态和深拷贝均排除此标记和缓存，副本可独立重建 `_dense`。

GRU 探针中 PyTorch 提示部分 RNN 调用的权重未在连续存储中。此为现有实现的观测，无法据此推断字段声明位置对性能的影响。
