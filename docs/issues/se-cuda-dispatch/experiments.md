# 当前实现的验证证据

2026-12-31，rsl_rl/dev `eee244a0d15b9e647130aa065ff9fb251c2b7b73`，PyTorch 2.11.0+cu130，cuDNN 版本返回值 91900，单卡 NVIDIA RTX A5000，OMP_NUM_THREADS=1。使用仓库当前实现，关闭 Python 字节码及 pytest 缓存。以下结果均为**旧实现基线**，未修改执行逻辑或测试文件，未编写或运行候选重构。

## E1 · 现有测试

在仓库根目录执行 `python -m pytest -q -p no:cacheprovider --disable-warnings -rs tests/models/test_{mlp,cnn,rnn}_model.py -k 'se_cuda or se_external_capture or se_compile or residual_se or se_gru'`，16 项通过，65 项未选，19 条警告。

[GRU 现有验证](https://github.com/MrCCaesar/rsl_rl/blob/eee244a0d15b9e647130aa065ff9fb251c2b7b73/tests/models/test_rnn_model.py#L353-L373)检查参数更新后无梯度推理和两个输出的联合反向。仅数值对照无法区分执行路径是否退回普通前向，因此增加以下进程内观察。

## E2 · 16 种执行组合

随机种子 23。每组使用全新 FP32 CUDA 模块，输入设置 requires_grad=True，固定参数、流、输入形状和模块模式，连续调用五次。逐次观察当前缓存及 graph 类型。SEGRU 为 2 层、隐藏宽度 8，输入 [4,3,4]，省略初态。SEMLP 为 4→8→4，SECNN 为两输入通道、四输出通道、核及步长 2，输入 [3,2,8,8]。ResidualSEMLP 为 4→8→4，1 个块。向量输入 [8,4]，镜像为相邻配对。

| 模型 | train 开梯度 | train 关梯度 | eval 开梯度 | eval 关梯度 |
|---|---|---|---|---|
| SEGRU | 第 4 次训练图 | 第 1 次打包 | 5 次均无内建缓存 | 第 1 次打包 |
| SEMLP | 第 4 次训练图 | 第 4 次推理图 | 第 4 次训练图 | 第 4 次推理图 |
| SECNN | 第 4 次训练图 | 第 4 次推理图 | 第 4 次训练图 | 第 4 次推理图 |
| ResidualSEMLP | 第 4 次训练图 | 第 4 次推理图 | 第 4 次训练图 | 第 4 次推理图 |

图路径前 3 次计数为 1、2、3，第 4、5 次观察到 _Training 或 _Inference。SEGRU 两个无梯度组的 8 个权重及偏置张量共享一块底层存储。SEGRU 的 eval 开梯度只检查分派与前向，不能据此断言 cuDNN 支持 eval 反向，见[既有实验 E5](../se-cnn-gru-review/experiments.md)。

## E3 · 缓存、梯度及外部捕获

同一硬件、种子和双层 GRU，增加形状 [2,3,8] 的非零初始状态。均为进程内临时对象。

- 连续五次带梯度前向，对序列输出平方均值与末状态求和之和反传，输入、初态及全部参数梯度相对 _eager 的最大绝对差为 0。
- 首次无梯度调用传入 h，未分配零状态。随后省略 h 才创建零状态。时间长度 4→2 保留零状态，批大小 3→2 仅更新零状态而复用打包权重。显式传 h 时不覆盖已有零状态。
- 在 no_grad 下将首个参数原位加 0.05，重建权重，传显式 h 时零状态恢复为空，输出与普通前向相符。同步切换到另一 CUDA 流后也重建权重。参数地址是静态核对的缓存键组成部分，本次未单独替换参数对象。
- 同一模型可同时拥有训练图和推理权重。state_dict 的键不变，深拷贝不带缓存，转 double 清空缓存。重新转 FP32 并预热后调用 compile_model(..., "default") 确认缓存清空，未进行编译后性能评估。
- CudaGraphCallable 预热 1 次后内部缓存清空，尚未标记外部捕获。实际捕获后标记保持为真。更换输入后重放，序列和末状态都通过 torch.testing.assert_close 默认容差。再普通调用，仍无内部缓存。AMP 和在 inference_mode 中创建参数的模型均未新建内部缓存。
- 当前普通路径有 cuDNN 权重非连续的既有警告。未评估耗时、显存、分布式、多卡或所有 PyTorch 版本。

## E4 · 2026-12-31 · 重构对照设计

基线 eee244a。使用 E1 环境，临时进程文件保存在本机 `/tmp/se-dispatch.4lpg376Z`，不纳入仓库。工作树通过 PYTHONPATH 优先加载，每组独立设种。

- mode.py 在 E2 的 16 种组合之外，为双层 GRU 增加非连续显式初态的四种组合，共 20 组。模型在 CPU 初始化并转至 CUDA，种子 23，记录随机算子及每次采样后的 RNG 状态、初值、参数顺序。种子 47 生成输入，记录连续五次前向、逐次缓存类型或预热计数及最终 CPU 和 GPU 随机状态。开启 cuDNN deterministic，关闭 TF32，CUBLAS_WORKSPACE_CONFIG=:4096:8。
- 对可反向的 8 组，将第 5 次输出与一次新输入的输出共同求导，GRU 同时使用序列和末状态，对照输入、显式初态和所有参数的梯度。eval 且开梯度的 GRU 只核对前向和分派，见 E2。无梯度的 10 组增加参数更新后的推理。GRU 另核实 8 个打包张量共享同一底层存储。
- compare.py 在 CPU 以仓库 DummyEnv 生成 PPO 的 SE MLP、双层 CNN、双层 GRU 及 SAC 的 SE MLP、双层 CNN、残差 MLP 共 6 组检查点。种子 23 训练一轮并核实优化器状态非空。种子 41 重建并保存初始状态与 RNG，strict=True 加载旧检查点，种子 47 计算输出和梯度，种子 61 续训一轮，保存完整算法状态。

## E5 · 2026-12-31 · 执行路径、数值与兼容性

- 先在尚未改动的实现上运行新增和增强的两项 GRU 回归，均通过。实施后复跑 E1 专项命令，17 通过、65 未选、20 条警告。
- 首次运行对照脚本时，torch.testing.assert_close 对字符串算子名抛出 TypeError，尚未进入数值对照。只修改临时脚本的比较函数，改为递归核对类型、名称、字典顺序与序列长度，所有张量仍为 rtol=atol=0。复用原始基线数据。
- E4 的 20 组均通过。随机算子顺序、逐次采样后状态、初始化权重、最终 CPU 和 CUDA 随机状态、五次输出、执行路径、权重更新后的推理输出及模型状态一致。8 组可反向配置的输入及参数梯度均一致，显式 GRU 初态梯度一致。序列与末状态共同参与反向。GRU eval 开梯度时仍为普通前向，不额外尝试 cuDNN 不支持的 eval 反向。
- 6 组 CPU 算法初始化和随机状态、严格加载结果、参数顺序、输入与参数梯度、优化器状态与一轮续训结果均为零容差一致。
- 补测双层 CNN、双层 GRU 的实际 TorchScript 与 ONNX 导出，重载后进行两步推理，ONNX checker 和 ReferenceEvaluator 检查通过，GRU 脚本化 reset 后首步一致。与原生推理相比，动作与隐状态最大绝对误差分别为 5.96e-8、8.94e-8，均在 rtol=atol=1e-5 内。此为跨运行时对照，区别于新旧版本零容差对照。仍有 PyTorch 导出 _flat_weights 赋值警告。

## E6 · 2026-12-31 · 生命周期与回退复核

复跑 E3，双输出反向对普通前向的最大绝对梯度差为 0，批大小和时间长度切换、零初态及显式 h、版本与流变化、缓存共存、复制与精度转换、compile_model 清理、CudaGraphCallable 预热与实际捕获、AMP 及推理参数回退均通过。

额外以版本相同但地址不同的参数替换首个输入权重，打包缓存重建。原生 CUDA Graph 在 capture_scope 中退出时释放已有权重缓存，无作用域时在下一次普通 CUDA 调用释放，两种情况下重放输出均与普通前向相符。给直接子模块添加前向钩子时未创建内部缓存，移除后恢复打包路径。未进行性能评测。

## E7 · 2026-12-31 · 仓库检查与复核

在工作树运行 `python -m pytest -q -p no:cacheprovider --disable-warnings -rs`，339 通过、1 跳过、105 条警告。跳过项为[双卡 NCCL 用例](../../../tests/algorithms/test_distributed.py#L421)。随后 `pre-commit run --all-files` 和 `git diff --check` 通过。

复查实现和[回归测试](../../../tests/models/test_rnn_model.py#L353-L398)，公共文件中已无 GRU 特定名称和 hasattr 探测。差异限两个模块、一个测试文件及本目录工作记录。

## E8 · 2026-12-31 · 修订版 3 提交前复核

主工作区干净，本地 dev、功能分支基线及直接查询的远程 refs/heads/dev 均为 `eee244a0d15b9e647130aa065ff9fb251c2b7b73`。复查两个模块和一个回归测试文件，按 E7 命令重跑全量测试，339 项通过、1 项双卡 NCCL 测试跳过、105 条警告。全量 pre-commit 和暂存差异检查通过。实现与测试已单独提交为 `3916f4503f927e9dc97dfcd370d4fae156816973`。
