# 审查证据

2026-12-31，rsl_rl/dev `426bba3e1aebaa7bbdf8319287ce6d168714a96b`，PyTorch 2.11.0+cu130，NVIDIA RTX A5000，OMP_NUM_THREADS=1。使用本工作区代码，关闭 Python 字节码和 pytest 缓存。未更改源文件或测试。除 E1 的仓库测试外均为临时进程中的观察或张量表达式对照。没有评估耗时、显存或训练收益。

## E1 · 当前测试基线

运行 `python -m pytest -q -p no:cacheprovider --disable-warnings -rs tests/models/test_cnn_model.py tests/models/test_rnn_model.py 'tests/algorithms/test_ppo.py::test_se_ppo_training[cnn]' 'tests/algorithms/test_ppo.py::test_se_ppo_training[rnn]' tests/algorithms/test_sac.py::test_se_sac_training`。47 项通过，47 条警告，无跳过。包含普通模型及参数化 SAC 用例，不能把 47 项均视为 SE 专项用例。

重点覆盖 [CNN 网格及 CUDA 更新](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/tests/models/test_cnn_model.py#L286-L318)、[GRU 非零状态、导出包装与 CUDA 反向](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/tests/models/test_rnn_model.py#L298-L354)、[PPO 训练后策略分布与价值](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/tests/algorithms/test_ppo.py#L563-L614)、[SAC 动作与 Q 值](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/tests/algorithms/test_sac.py#L491-L541)。

## E2 · 模块注册及参数来源

CPU，种子 23，通过 PyTorch 模块注册钩子记录类型、路径、参数个数和对象是否仍属于最终模型，钩子不替换模块。输入向量宽度 8，动作宽度 4，均为相邻配对，头部隐藏宽度 8，启用向量归一化。

- 双层 GRU，隐藏宽度 16。RNN.rnn 先注册 2880 个参数元素的普通 GRU，后注册 1440 个参数元素的 SEGRU，普通核心不在最终模型中。最终先注册 mlp，再注册 rnn.rnn.inputs 的第 0、1 层，再注册 rnn.rnn.recurrent 的第 0、1 层，每层先权重再偏置。展开后按层依次为 (48,8)、(48,16)、(48,)、(48,) 及 (48,16)、(48,16)、(48,)、(48,)。
- 图像 (3,16,16)，卷积输出通道 [4,8]、卷积核 [4,3]、步长 2。普通卷积依次为 196、296 个参数元素，最终共享层为 98、148 个。两层权重、偏置均与原层 [::2] 逐元素相等。只传 cnn_cfg 时也输出了共享编码器且忽略配置的提示。
- 两种模型都先注册 EmpiricalNormalization，再用 SEEmpiricalNormalization 替换。前者只有统计缓冲区，没有可学习参数。此观察仅适用于开启归一化且含向量输入的情形。

## E3 · CNN 两次翻转的局部等价性

后续卷积权重维度按 (独立输出通道, 输入通道, 核高, 核宽)。对比现有 `w.flip(-1).unflatten(1, (-1, 2)).flip(2).flatten(1, 2)` 与 `w.unflatten(1, (-1, 2)).flip((2, -1)).flatten(1, 2)`。对两式使用同一随机上游导数，分别计算对 w 的梯度。CPU 和 CUDA，FP32 和 FP64，连续与 channels_last，两两组合，形状 (2,2,1,1)、(4,4,3,3)、(8,6,4,4)。24/24 组输出及权重梯度均通过 torch.equal。仅验证后续层反射分支，未改网络、未验证候选整网、未测性能。

## E4 · 实际部署产物

以 [DummyEnv](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/tests/runners/test_on_policy_runner.py#L29-L58) 和 PPO 配置构建双层 SECNNModel 与双层 SEGRUModel。种子 23，CPU FP32，向量归一化开启，动作带符号，图像 (1,16,16)，CNN 结构同 E2，GRU 隐藏宽度 16。使用 [runner](https://github.com/MrCCaesar/rsl_rl/blob/426bba3e1aebaa7bbdf8319287ce6d168714a96b/rsl_rl/runners/on_policy_runner.py#L166-L201) 导出到临时目录，重新加载 TorchScript，ONNX 1.23.2 经 checker 和 ReferenceEvaluator 执行。两步连续输入，容差 rtol=atol=1e-5。

| 对照原模型 | TorchScript 动作最大绝对误差 | ONNX 动作最大绝对误差 | ONNX 隐状态最大绝对误差 |
|---|---:|---:|---:|
| CNN | 2.98e-8 | 5.96e-8 | 无 |
| GRU | 5.96e-8 | 5.96e-8 | 5.96e-8 |

GRU 第一步从零开始，第二步将第一个 h_out 传回 h_in，形状 [2,1,16]。TorchScript reset 后首步一致。CNN 的 ONNX 图像输入固定为 [1,1,16,16]，不能据此声称动态宽度检查也导出。GRU 导出时出现 PyTorch 对 _flat_weights 赋值的警告，以上数值检查通过。测试使用未训练模型，未覆盖所有部署运行时。

## E5 · GRU 模式边界

双层、隐藏宽度 16，输入 [5,3,8]、状态 [2,3,16]。在 CPU 和 CUDA 上使用 no_grad，分别传入空状态或随机非零状态，SEGRU 与同权重物化 GRU 的输出和末状态最大绝对误差均为 0。

CUDA 上对输出和末状态共同求和并反传，训练模式下 SEGRU 和物化 nn.GRU 的输入、初始状态及全部参数梯度均有限。两者在 eval 且开梯度时都报 `cudnn RNN backward can only be called in training mode`。CPU 上 SEGRU 的 eval 反向成功。CUDA 普通展开路径出现权重不连续的 cuDNN 提示。以上为当前环境的模式限制，不能归因于镜像共享，不能据此推断缓存性能。

## E6 · 2026-12-31 · 实施基线

代码基线 426bba3，环境同 E1。临时对照脚本及张量保存在本机 `/tmp/se-cnn-gru.0Vu0fNFD`，不随工作树交付。比较时使用工作树代码和同一硬件，固定输入和上游梯度，载入旧权重，不要求新初始化与旧初值一致。

- check.py 分别在 CPU、RTX A5000 上采用 FP32、FP64，关闭 TF32，设置 cuDNN deterministic。每种组合覆盖 CNN 的五种 padding、局部加全局平均池化、步长加全局最大池化的非展平配置，以及 GRU 单层和双层各含省略初态及显式非零非连续初态。共 44 组。记录模型、注册顺序、训练输出、GRU 末状态、输入和参数梯度、显式初态梯度、无梯度推理及更新权重后的结果。CUDA FP32 额外确认捕获训练图、CNN 推理图或 GRU 打包缓存。普通 CNN、GRU、LSTM、MLP、ResidualMLP 在 CPU 两种精度另有 10 组，包含同种子初值和 RNG 终态。
- compare.py 使用仓库 DummyEnv 生成 PPO 的 SE MLP、双层 CNN、双层 GRU 及 SAC 的 SE MLP、双层 CNN、残差 MLP 共六组检查点。种子 23 训练一轮，核实优化器状态非空。种子 41 重建，严格加载，再用种子 47 计算策略和价值模型输出与梯度，种子 61 续训一轮，记录完整算法状态。
- 新增 test_se_gru_construction 和 test_se_cnn_encoders 在旧实现按预期失败，分别捕获普通 GRU.reset_parameters 和新建 CNN 的错误共享提示。

## E7 · 2026-12-31 · 第一阶段

- 初次 CUDA 对照在 reflect 填充的输入梯度发现 5.96e-8 的差异。以完全未修改的主工作区 dev 对原基线自比，reflect 和 replicate 也存在波动。两次对照的其他路径未见差异。全局启用确定性算法时，旧版的 adaptive_max_pool2d_backward_cuda 报未实现确定性算法。
- 调整验证进程，在 E6 设置上使用 CUBLAS_WORKSPACE_CONFIG=:4096:8，仅对 reflect 和 replicate 两组启用 torch.use_deterministic_algorithms(True)。在同一 GPU 重建旧版数据后先重复旧版自对照，再运行第一阶段代码。两轮对照均通过，44 组 SE 和 10 组普通模型输出、输入与全部参数梯度及适用的初始隐藏状态梯度均为零容差一致，包含权重更新后的推理。第一阶段的 SE CNN 另检查初始值及 RNG 终态一致。未更改库的确定性配置。
- E6 六组检查点严格加载、参数顺序、模型输出及梯度、恢复的优化器及一轮续训状态均零容差一致。E4 实际导出和两步推理及 reset 复跑通过，最大绝对误差 5.96e-8。E1 命令包含两项新增回归共 49 项通过，pre-commit run --all-files 通过。

## E8 · 2026-12-31 · 第二阶段

- 新增 [test_se_cnn_initializes_only_shared_weights](../../../tests/models/test_cnn_model.py#L302-L314)，在第一阶段的实现上观察到 (4,3,4,4)、(8,4,3,3) 的完整权重。第二阶段只初始化 (2,3,4,4)、(4,4,3,3)，两个张量均为最终注册的参数。首层仍保留输入宽度检查。
- 按 E7 的相同设置与旧版直接对照，44 组 SE 和 10 组普通模型均通过零容差检查。原有六组算法检查点加载、优化器状态与续训通过。额外在 dev 生成启用 share_cnn_encoders 的 PPO CNN 旧检查点，在功能工作树完成同样验证，确认 actor 与 critic 引用同一编码器，构造一个 runner 仅输出一次共享提示。
- 复跑 E4，双层 CNN 及双层 GRU 真实 TorchScript 与 ONNX 两步验证通过，动作最大绝对误差 5.96e-8，GRU 隐状态最大绝对误差 8.94e-8，TorchScript reset 一致。当前环境仍有旧版的 cuDNN 权重不连续及 GRU ONNX 导出时 _flat_weights 警告，未影响上述结果。

## E9 · 2026-12-31 · 最终检查

复查差异发现新增 GRU 测试插入位置导致原导出测试的 no_grad 装饰器错位。恢复原测试模式后重新执行 `python -m pytest -q -p no:cacheprovider --disable-warnings -rs`，338 通过、1 跳过、104 条警告。跳过项为 [NCCL 多卡测试](../../../tests/algorithms/test_distributed.py#L421)，需要至少两张 GPU。随后 `pre-commit run --all-files` 和 `git diff --check` 通过。未测量性能，无耗时或显存提升结论。

## E10 · 2026-12-31 · 修订版 3 提交前复核

主工作区干净，本地 dev、功能分支基线及直接查询的远程 refs/heads/dev 均为 `426bba3e1aebaa7bbdf8319287ce6d168714a96b`。复查 8 个实现文件和 2 个测试文件的差异，按 E9 命令复跑全量测试，338 项通过、1 项双卡 NCCL 测试跳过、104 条警告。全量 pre-commit 和暂存差异检查通过。实现与测试已单独提交为 `f1229dcd48a352c14d28489f4b2ec05a6f5a53a7`。
