# 研究与验证记录

## E1 · 2026-12-31 · 基线和公开资料

- 本地 Git 和 GitHub 分支列表确认 r3la 没有 dev。SSH 查询远端失败，改用 GitHub 连接器的分支 API 验证。经用户确认修订为 rsl_rl/dev。两仓库本地引用与 GitHub 相符，详见[报告](comparison.md)。
- GitHub 代码搜索未返回 MimicDuo 的等变实现。直接查询公开目录遇到 HTTP 403，改用 GitHub 连接器的通用读取接口，核对固定提交的目录、模型、训练入口和优化步骤。外部项目未运行，论文与源码链接见报告。

## E2 · 2026-12-31 · 等变仿射映射与投影

rsl_rl 50aac4f，PyTorch 2.11.0+cu130，CPU，FP64，单线程，种子 23。只读提取 r3la d80cee4 的 swap_layout.py，调用 make_swap_layout(obs=None, env=None) 读取镜像矩阵，逐行还原置换和符号并核对原矩阵。未创建仿真环境。手工拼接 128 维相邻配对隐状态，两个 128 维 ELU 隐藏层，随机正态输入 17 条。只验证现有 SEMLP，不包含分布、训练器和世界模型。

将各层已展开的 W、b 再施加报告中的投影，使用同一输入及随机上游梯度，对比原网络与重新投影网络。误差是最大绝对值，梯度针对输入和所有**原始共享参数**。此项验证投影不改变已有映射，无法证明两种独立参数化的优化器更新相同。

| 网络 | 共享参数数 | 完整权重及偏置数 | 前向差 | 镜像误差 | 梯度差 |
|---|---:|---:|---:|---:|---:|
| Actor 341 → 128 → 128 → 12 | 30,918 | 61,836 | 0 | 3.89e−16 | 0 |
| Critic 401 → 128 → 128 → 1 | 34,049 | 68,097 | 0 | 2.08e−16 | 0 |

反向构造验证另取随机完整权重及偏置，先做数学投影，再提取代表行或代表列和自由偏置写入内存中的 SELinear，展开后逐元素完全一致。四例为带符号 4 → 配对 8、配对 8 → 配对 6、配对 6 → 带符号 4、配对 6 → 不变 1。带符号例用置换 [1,0,2,3]、符号 [−1,−1,−1,+1]，覆盖变号固定点。未写入模型文件。

## E3 · 2026-12-31 · 现有回归测试

在新工作树使用相邻 r3la/.venv 的 Python 执行下列命令，CPU 轮额外设定 CUDA_VISIBLE_DEVICES 为空。CPU 轮通过 20 项，跳过 11 项 CUDA 测试，未选中 147 项。沙箱内 NVIDIA 驱动不可见，沙箱外确认设备为 RTX A5000。

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider tests/models/test_mlp_model.py tests/models/test_cnn_model.py tests/models/test_rnn_model.py tests/modules/test_distribution.py tests/modules/test_normalization.py tests/algorithms/test_ppo.py tests/algorithms/test_sac.py -k 'test_se_ or test_mirror_history or test_residual_se_' --disable-warnings -rs
```

GPU 可见环境下同一组测试通过 **31 项**，未选中 147 项，31 条警告，无失败或跳过。覆盖已有的 MLP、CNN、GRU、分布、归一化、PPO、SAC 及 CUDA 回放相关用例。未运行全量 pytest、外部仓库测试、实际机器人仿真或性能对比。

## E4 · 2026-12-31 · 修订版 3 的重构前基线

使用独立工作树原始提交 50aac4f，PyTorch 2.11.0+cu130，单线程，测试辅助程序及临时检查点在 /tmp/se-compat.GfZYJTYf/，不放入仓库。

- compare.py base 调用仓库 DummyEnv 与 PPO、SAC 测试配置。CPU FP32，种子 23。PPO 测试 MLP、CNN、GRU，SAC 测试 MLP、CNN、残差 MLP。每组训练一轮后保存算法检查点，逐一确认优化器状态非空。用种子 41 重建对象，strict=True 加载并比较完整保存状态。记录 Actor 分布参数、V 或 Q 输出、随机上游梯度下的输入和全部模型参数梯度、参数名顺序。用种子 61 继续训练一轮，记录完整算法状态。
- cuda_check.py base 在 RTX A5000 上运行两个残差块，FP32，种子 23，输入 [3,7,4]，宽度 16，训练预热四次。确认训练和推理 CUDA 图均已建立，保存输入、权重、前向、平方均值损失梯度、推理输出和运行统计。
- 这两个基线程序均已通过。检查点来自重构前代码，未使用私人训练数据。它们验证本次重构前后的兼容性，不代表所有更早的历史版本。

## E5 · 2026-12-31 · 修订版 3 对照与回归

- 以 E4 相同环境运行 compare.py verify。首次比较工具将字符串名称传给 torch.testing.assert_close，触发 TypeError。改用列表相等判断名称和顺序，张量仍使用 atol=rtol=0，未重建旧基线。六组 strict=True 加载全部通过。模型参数、输入梯度、参数梯度、分布参数、V 或 Q 输出、继续训练一轮后的模型及优化器状态均与旧基线零容差一致。
- cuda_check.py verify 在同一 RTX A5000 上加载旧权重与输入，训练和推理输出、梯度及运行统计均通过零容差比对。另在导入时模拟无 Triton，CPU 残差网络成功执行前向和反向。核对迁出的两个内核与三个反向算子，除归一化类型注解外，计算主体与 50aac4f 相同。
- export.py 逐组载入旧检查点并实际导出、加载 TorchScript 和 ONNX。用相同一条随机输入比较确定性动作，GRU 从零状态开始。TorchScript 最大绝对差 5.96e−8。ONNX checker 通过，ONNX ReferenceEvaluator 最大绝对差 1.20e−7 以内，两者均在 atol=rtol=1e−5 内。PyTorch 提示 GRU 导出时分配了扁平权重属性，所测输出仍一致。
- 单 GPU 执行 python -m pytest -q -p no:cacheprovider --disable-warnings -rs，332 通过，1 跳过，103 条警告。跳过项 tests/algorithms/test_distributed.py:421 需要 NCCL 和至少两张 GPU。新增回归覆盖负号固定点与成对动作混合时，初始化尺度不改变均值。
- 非仓库固定版本的 Ruff 0.17.1 提示 test_distribution.py 原有第 126、244 行浮点比较，未调整无关断言。拆分时产生的导入与空行问题已修复，仓库检查使用配置指定的 Ruff 0.14.0。
- git diff --check 与 pre-commit run --all-files 通过。另用 pre-commit run --files 覆盖新算子文件和问题目录内的文档，所有适用检查通过。检查工作树仅有本次代码、测试和记录，无暂存变更。

## E6 · 2026-12-31 · 复审兼容性及进一步简化空间

本轮仅复审，未修改仓库代码。使用 50aac4f 和工作树源码分别加载到临时模块，每种布局单独编译，以免 TorchScript 编译缓存影响结果。

- CPU 直接执行 torch.jit.script(SELinear(...))。配对 4 → 配对 6、带符号 3 → 配对 4、配对 4 → 带符号 3、配对 4 → 不变 1，另测配对 4 → 配对 6 和配对 4 → 带符号 3 两个无偏置版本。带符号 3 使用 [1,0,2] 和 [−1,−1,−1]。原版 6/6 通过，当前 4/6 通过。前两例的成对输出不创建 bias_indices，脚本编译仍访问该属性。在临时源码副本将 transpose 声明为 TorchScript 常量后，6/6 编译成功，且与各自普通前向结果零容差一致。未写回修复。E5 的整模导出先物化为普通层，结果仍成立。
- 对无偏置 SELinear(配对 6 → 配对 4) 调用 init_scale_head(2, 0.5)，抛 TypeError 前部分权重已清零。常规 SAC 输出层有偏置，未发现这一路径受影响。
- 对残差网络默认两个块、隐藏宽度 16、输入和输出均为配对 4 的构造过程统计 orthogonal_ 调用，12 次中只有 6 次的参数最终保留。原有父类先构建并初始化普通层，子类随即替换。省去这一步会影响初始化随机数序列，尚未变更。
- 在 RTX A5000、FP32、种子 23 下，用随机正态输入、权重、上游梯度对比 _PairProduct.apply(x,w) 和 torch.bmm(w,x)，x 为 [2,n,h] 转置后得到的 [2,h,n]，w 为 [2,k,h]。依次取 (n,h,k) 为 (21,8,32)、(21,32,8)、(256,128,512)、(256,512,128)、(4096,128,512)、(4096,512,128)。前两组零差异，六组前向、输入梯度和权重梯度的最大绝对差分别为 9.16e−5 以内、0、7.33e−4 以内。在测试进程中临时替换后 5 项 residual_se 用例通过。单凭这些小规模回归不足以证明逐元素一致，建议保留原计算。不涉及性能测量。

## E7 · 2026-12-31 · 第二轮基线及失败复现

本轮修改前将相关模块、E4 同版的检查程序、六组新 CPU 检查点、CUDA 训练与推理基线单独保存至 /tmp/se-review.5jTFe61D/。硬件、输入、精度、随机种子和运行步骤同 E4，未覆盖原 50aac4f 检查点。两套基线程序均通过。

在现有 tests/models/test_mlp_model.py 添加两个回归用例，先以本轮修改前代码执行 pytest -k test_se_linear_。两项均失败。test_se_linear_script 编译非配对输入、配对输出且有偏置的层时访问了不存在的 bias_indices。test_se_linear_scale_head_requires_bias 在没有偏置的层上得到 TypeError，未能在写入权重前拒绝调用。

## E8 · 2026-12-31 · 第二轮验证

- 修复后，两个新增回归测试及镜像、尺度初始化相关测试共 5 项全部通过。/tmp/se-review.5jTFe61D/layers.py 使用 CPU 和种子 23。E6 的六种布局全部可以直接脚本化、保存、再加载，与普通前向的输出、输入和参数梯度均零容差一致。对两种存储方向的无偏置层调用尺度初始化，均在任何写入前抛出 ValueError，权重逐元素不变。
- 穷举 1 至 4 维所有 104 种合法带符号镜像。每种分别测试输入层、输出层、拼接均值与尺度的输出层，严格复用本轮简化前的状态。312 组 FP64 前向、输入及参数梯度全部通过 atol=rtol=0 比较。配对判断、去符号及自由参数索引也与旧规则一致。
- 在原始提交 E4 与本轮改前 E7 的两套检查点上分别运行 compare.py verify 和 cuda_check.py verify。每套均有 6 组 CPU 算法检查点，严格加载、前向、输入与参数梯度、继续训练一轮后的模型及优化器状态全部零容差一致。两套 RTX A5000 残差训练和推理图的输出、梯度及运行统计也全部零容差一致。
- 用本轮改前的 6 组检查点重复 E5 导出测试。TorchScript 最大绝对误差 5.96e−8，ONNX 参考执行最大绝对误差 1.20e−7 以内，均通过。GRU 导出仍有扁平权重属性警告。
- 执行 python -m pytest -q -p no:cacheprovider --disable-warnings -rs，334 项通过、1 项跳过、104 条警告。跳过项 tests/algorithms/test_distributed.py:421 要求 NCCL 及至少两张 GPU。对照本轮改前源码确认 _se_pair_ops.py、se_execution.py 和 se_mlp.py 中自 SEMLP 起的所有类均未改变。
- git diff --check、pre-commit run --all-files 以及对未跟踪算子与文档的 pre-commit run --files 均通过。

## E9 · 2026-12-31 · 提交前复核

- 独立工作树基线与 GitHub 的 dev 均为 50aac4f。SSH 连接被关闭，通过同一 origin 仓库的 HTTPS 地址及 GitHub 分支接口核对远端。
- 单张 RTX A5000 上重新运行全量 pytest，334 项通过、1 项跳过、104 条警告。唯一跳过的 NCCL 用例要求至少两张 GPU。
- 将本次实现和回归测试的 7 个文件列入暂存区后，执行 git diff --cached --check 和 pre-commit run --all-files，所有适用检查通过。代码与测试提交为 2255db1。
