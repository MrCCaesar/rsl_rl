# 如何消除公共 CUDA 执行层对 GRU 的识别

2026-12-31 · rsl_rl/dev `eee244a` · [需求](requirements.md) · [实测基线](experiments.md) · [取舍](decisions.md)

**推荐方案 A。保留公共入口的所有保护条件，只将最后的执行选择提取为一个可覆写的私有方法。** 默认实现继续管理已有的图执行器。SEGRU 覆写这个方法，选择打包推理、普通前向或复用父类训练图。无需改写 GRU 算子、卷积或残差网络。

本文保留修订版 1 的分析，源码引用对应旧版。修订版 2 的实施与验证见[当前状态](state.md)。

## 1. 哪些条件决定实际执行路径

[公共入口](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_execution.py#L246-L284)的最后一个局部变量 training 来自 torch.is_grad_enabled()，与模块属性 self.training 是独立的两个开关。建议在方法边界使用 grad_enabled 命名。下表假设已通过公共保护，且满足对应缓存的其他前提。

| 梯度开关 | 模块模式 | SEGRU | SEMLP、SECNN、ResidualSEMLP |
|---|---|---|---|
| 关闭 | train 或 eval | 从第一次开始走现有 cuDNN 权重缓存，算子传 training=False | 推理图路径 |
| 开启 | train | 公共训练图路径，返回序列及末状态 | 训练图路径 |
| 开启 | eval | 普通前向，不进入内部图或打包推理 | 仍按带梯度的图路径处理 |

[实验 E2](experiments.md)覆盖四类模型的 16 种组合。训练图和普通推理图对同键前三次预热，第四次才捕获。GRU 的打包推理没有这三次预热。GRU 在 eval 中开梯度的回退只保持原有行为，不能保证 cuDNN 在该模式下支持反传。

## 2. 候选方案

| 方案 | 修改方式 | 复杂度及维护 | 潜在执行影响和风险 |
|---|---|---|---|
| **A 单一方法覆写** | 公共保护结束后调用 _execute_cuda，GRU 覆写，训练交回父类 | 低。两份实现文件，决策集中，公共层不再检查模型身份 | 增加一次普通 Python 方法边界，移除 hasattr 探测。算子、捕获和缓存命中策略可保持原样。推荐 |
| B 单独覆写推理 | 公共层拆分有梯度图调用与无梯度推理，GRU 覆写推理，eval 开梯度的例外放到 GRU.forward 的 fallback | 中低。推理语义清晰，但 GRU 的两条规则分散在入口和末端 | fallback 也作用于外层捕获。当前 GRU 的 _capture_forward 默认等同普通前向，未来若改变该实现需再次核对。次选 |
| C 声明能力标记 | 类属性声明是否使用推理图、是否允许 eval 带梯度图，公共层解释标记和调用通用接口 | 中。可消除 GRU 方法名，但引入多组标志组合，当前只有一个例外 | 多条件分支仍在公共层，容易把 train 关梯度与 eval 开梯度混淆。暂不建议 |
| D 组合执行策略 | 用独立的图执行器和打包执行器管理执行选择与缓存 | 高。需要明确实例所有权、清理、复制、设备迁移与序列化 | 若直接沿用图执行器的匹配计数和形状键，GRU 将增加预热或不必要的重新打包。当前不值得 |
| E 让 GRU 覆写整个 _execute 或在 forward 提前返回 | 在进入公共保护前处理无梯度和 eval | 表面改动小，但需要重复维护全部保护 | 容易绕过外层捕获、编译、AMP、分布式及清理逻辑。排除 |

仅把 _gru_inference 改成通用名称、再用 hasattr 识别它，仍需公共层决定特殊路径。直接复用 [_Inference](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_execution.py#L155-L176) 也不可取。它假定一个可 clone 的输出张量和固定图形状，GRU 返回两个张量，现有无梯度路径还允许切换时间长度而保留权重。

## 3. 推荐方案 A 的最小边界

| 位置 | 建议变化 |
|---|---|
| [se_execution.py 246–272](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_execution.py#L246-L272) | 原样保留公共设备、编译、外层捕获、清理和回退逻辑。所有候选快速路径只能在保护结束后进入。 |
| [se_execution.py 273–284](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_execution.py#L273-L284) | 移除 hasattr 及其内部判断。入口将现有 args 元组与读取一次的 grad_enabled 交给 _execute_cuda。默认方法沿用原来的缓存选择、惰性创建和 state.call，无需在默认路径重新拆包再组装输入。 |
| [se_gru.py 42–58](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_gru.py#L42-L58) | forward 的输入校验、可选 h 传参以及 _eager 不动。在 SEGRU 新增同签名覆写。先判断关梯度，调用现有 _gru_inference；否则若处于 eval 则 _eager；其余调用父类 _execute_cuda。必须调父类末端方法，不能重新进入 _execute。 |
| [se_gru.py 71–100](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_gru.py#L71-L100) | 保留打包、失效、零初态和实际算子代码。_gru_inference 仅由 SEGRU 自己引用。 |
| [se_execution.py 69–152](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_execution.py#L69-L152) 及 [179–216](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_execution.py#L179-L216) | 不改训练图、反向重放、执行键、预热及刷新策略。其他模型不需要覆写新方法。 |

### 缓存字段的两种处理

- **A1 最小改动，推荐先采用。** 保留 [_CACHE_KEYS](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_execution.py#L22) 中的 _dense。它是通用清理列表中的一个属性名。公共层没有读取它的内容、判断模型类型或决定 GRU 行为。保留它可以使 [_clear_cache、__getstate__、_apply](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_execution.py#L222-L235) 和捕获回调完全不动。代价是公共层仍列出一个目前仅 GRU 使用的私有缓存名。
- **A2 进一步隔离缓存名称。** 若希望公共文件连 _dense 也不出现，可将缓存键元组下沉为类属性，默认列训练图和推理图，SEGRU 声明训练图和 _dense。序列化排除、清理和外层捕获登记三处统一读取当前类的声明。无需更换现有缓存值类型，代价是多一个类级约定。此项可独立评估。
- 不建议在本次顺手让 _inference_cache 既表示 _Execution 又表示 GRU 打包元组。两者生命周期相近，但读取接口不同。也不能仅删除 _dense 的清理登记，否则仅预热过推理的 GRU 将漏掉外层捕获清理回调。

## 4. 不应改变的行为

1. **入口优先级。** CPU 与编译直接交给普通前向。外层捕获和作用域检查先于一般回退。作用域先登记清理，真正捕获才设置 _external_capture。标记为真后，后续普通 CUDA 调用清缓存并走普通前向。只有预热时没有永久标记。保留 [capture_scope](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/utils/utils.py#L366-L398) 和 [compile_model](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/utils/utils.py#L311-L339) 的清理机制。
2. **通用回退。** 保留 fallback、自动混合精度、设备与类型、分布式、追踪、异常检测、函数变换和子模块钩子等检查。[_Execution.call](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_execution.py#L187-L206) 内还有参数钩子、推理参数和无任何可求导对象的保护。GRU 打包路径对推理参数有独立回退。不要把某一条路径内部的条件无差别上移到所有模型。
3. **缓存键不同。** GRU 推理以当前流、各参数版本和数据地址作为键。更新后重建，后端允许时做 cuDNN flatten。省略 h 才按需分配零初态，批大小改变仅更换零初态。训练图的参数地址和 requires_grad 进入键，普通权重原位更新不应强制重新捕获。公共推理图采用版本刷新固定存储，不应把这三套规则合并。
4. **既有模型与检查点。** 保留 [ResidualSEMLP 的独立 fallback](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_mlp.py#L278-L291)、[Triton 捕获与统计状态](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_mlp.py#L296-L354)、[SequentialExecution 参数枚举](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_execution.py#L287-L298) 及 GRU 的 [标准层导出](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/rsl_rl/modules/se_gru.py#L60-L69)。A1 不改变参数、缓冲区、模块层次、初始值或优化器参数顺序，预计不需要迁移。候选实现尚未运行，兼容性仍须实测。

## 5. 后续验证建议

- **分派测试优先。** 在 [test_rnn_model.py](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/tests/models/test_rnn_model.py#L353-L373) 核对四种模式与缓存类型，检测只走普通前向也能通过的假阳性。特别覆盖 train 关梯度立即复用打包权重、eval 开梯度不创建新图。切换模式时还要确认旧缓存不被误清空。与 E2 四类模型的首次、前三次、第 4 次和第 5 次行为逐一比较。
- **梯度与数值。** 加载同一旧权重，固定硬件、输入和精度，比较序列、末状态以及输入、显式初态、所有参数的梯度。覆盖两层、无初态、非零初态、多次前向后反向，并与同路径旧版零容差对照。保留 [MLP 和残差回归](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/tests/models/test_mlp_model.py#L351-L446) 与 [CNN 回归](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/tests/models/test_cnn_model.py#L333-L349)。
- **缓存与外层。** 补查仅推理缓存和训练、推理缓存共存两种情况。覆盖切流、参数版本与地址变化、批大小和时间长度变化、显式 h、深拷贝、设备与精度迁移、外层预热及捕获、原生捕获有无作用域、compile_model 清理、AMP 等回退。检查训练与推理输出存储不被后续调用覆盖。
- **兼容性。** 使用旧版 PPO GRU 检查点做 strict 加载、优化器恢复与固定种子续训，复核其余模型的参数键和训练路径、TorchScript reset、ONNX 显式状态。运行仓库全量测试与 pre-commit。若以后需要性能结论，再单独约定指标与阈值。
