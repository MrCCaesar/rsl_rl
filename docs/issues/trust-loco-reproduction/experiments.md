# TrustLoco 实验记录

## E01 · 2026-12-31 · 本地 PPO 扩展边界

**范围与方法**　在 `codex/trustloco` 工作树以 `git rev-parse HEAD main` 核实两者均为 `ed2364882dca70728ac678d431f50b57460b2569`。按构造、采样、更新、恢复和导出顺序静态核对源码。下列行号均对应此提交。未运行训练、梯度检查或性能测量。各节的建议均待实施阶段验证。

### 构造与模型

- [OnPolicyRunner 27–53](../../../rsl_rl/runners/on_policy_runner.py#L27-L53) 读取初始观测，按 `algorithm.class_name` 解析类并调用 `construct_algorithm(obs, env, cfg, device)`。[类解析 99–189](../../../rsl_rl/utils/utils.py#L99-L189) 接受 `module.path:ClassName`，可直接引用新模块。短名称依赖包导出。
- [PPO 工厂 448–485](../../../rsl_rl/algorithms/ppo.py#L448-L485) 分别构造动作维度的 actor、单输出 critic 和标准 RL 存储，再实例化配置指定的算法并调用 `compile`。[观测解析 233–276](../../../rsl_rl/utils/utils.py#L233-L276) 校验已配置的组，为缺失的默认集合尝试同名组和 `policy`。建议显式列出策略输入、特权输入及顺序。若改变 critic 输出维度或存储类型，应在专项工厂中明确构造。
- [MLPModel 60–126](../../../rsl_rl/models/mlp_model.py#L60-L126) 先拼接和归一化，再将张量交给可配置网络。[维度检查 187–201](../../../rsl_rl/models/mlp_model.py#L187-L201) 只接受形如 `[N,D]` 的组。按时间分帧的历史可在环境侧展平，在网络侧按约定恢复。若需独立处理多个组，需保留组边界。
- [MLPModel 104–116、140–168](../../../rsl_rl/models/mlp_model.py#L104-L168) 仅在随机前向时刷新分布。标准[高斯分布 184–239](../../../rsl_rl/modules/distribution.py#L184-L239) 用 `Normal.sample()` 采样，按动作维度求和计算对数概率、熵及 KL。更新时应在其他可能改写分布的前向之前取出本批统计量。

### 采样与时间对齐

记每轮步数为 T，环境数为 N，动作维度为 A。

1. [Runner 85–128](../../../rsl_rl/runners/on_policy_runner.py#L85-L128) 将采样、环境步进、步后处理和回报计算放在 `torch.inference_mode()` 内，随后执行 `update()`，最后调用迭代回调。其设备搬运覆盖观测、奖励、完成标记，额外字段由消费方处理。参与求导的模型分支应在更新时重算。回调无法向已完成的反向传播追加损失。
2. [VecEnv 44–104](../../../rsl_rl/env/vec_env.py#L44-L104) 规定动作 `[N,A]`、奖励和完成标记 `[N]`，且上一步观测及内部张量须保持稳定。[PPO 130–172](../../../rsl_rl/algorithms/ppo.py#L130-L172) 将动作、价值、旧对数概率和分布参数分离，保留步前观测引用，直到步后才写入存储。环境原地滚动历史缓冲区可能污染旧观测，应通过快照或独立缓冲区验证时序。
3. [PPO 161–199](../../../rsl_rl/algorithms/ppo.py#L161-L199) 对超时样本将 `γ V(s_t)` 加到奖励，再用 `1 − done_t` 截断时序差分和 GAE 递推。基线未读取 `final_obs`。若新增目标依赖真实后继状态，需约定使用重置前快照或明确屏蔽无效样本，避免将新回合首帧配给上一回合末帧。
4. [RolloutStorage 141–209](../../../rsl_rl/storage/rollout_storage.py#L141-L209) 按初始观测全部键及类型分配 `[T,N,…]`，动作形状为 `[T,N,A]`，奖励、价值、回报、优势和旧对数概率均为 `[T,N,1]`。清空仅重置写指针。新增观测键每轮常驻字节数可按 T × N × 单环境元素数 × 元素字节数估算，另计批次复制和模型激活。
5. [前馈批生成器 224–259](../../../rsl_rl/storage/rollout_storage.py#L224-L259) 展平前两维，所有字段共用一份随机排列，跨 epoch 复用，整数边界覆盖余数。批中无后继观测、完成标记或原索引。当前帧标签可随观测组直接对齐。步后标签若单独存储，须共用相同采样索引，不能用打乱后的相邻样本推断时序。[循环批生成器 261–331](../../../rsl_rl/storage/rollout_storage.py#L261-L331) 对观测按轨迹补齐，动作和回报按环境切片，需用掩码恢复对应关系。

### 更新与恢复

- [PPO 211–309](../../../rsl_rl/algorithms/ppo.py#L211-L309) 在小批量更新时重算旧动作在当前策略下的对数概率，计算裁剪代理损失、价值损失和负熵。自适应 KL 控制会覆盖主优化器所有参数组的学习率。需要独立学习率的分支应明确调度范围。
- [PPO 97–112](../../../rsl_rl/algorithms/ppo.py#L97-L112) 合并并去重 actor 与 critic 参数，固定创建 `RolloutStorage.Transition`。[反向传播 311–329](../../../rsl_rl/algorithms/ppo.py#L311-L329) 在梯度归约后分别裁剪 actor 和 critic，再执行主优化器步进。若两者共享参数，应检查重复裁剪及不同损失的梯度归属。采用独立转移类型时需同步替换算法侧容器。
- [PPO 342–381](../../../rsl_rl/algorithms/ppo.py#L342-L381) 在全部更新完成后用整轮观测更新归一化器，清空存储并返回损失和统计字典。[EmpiricalNormalization 28–78](../../../rsl_rl/modules/normalization.py#L28-L78) 注册均值、方差、标准差及计数缓冲区，在训练模式下更新，支持跨进程汇总。
- [PPO 383–446](../../../rsl_rl/algorithms/ppo.py#L383-L446) 管理模型模式、未编译模型权重、主优化器及可选 RND 状态。[广播与归约 487–506](../../../rsl_rl/algorithms/ppo.py#L487-L506) 显式枚举模块，[分桶归约 401–447](../../../rsl_rl/utils/utils.py#L401-L447) 跳过缺失梯度。独立模块、优化器和训练计数器需显式纳入生命周期。多卡时应验证各进程有效梯度列表一致，特别是某张卡全部样本被屏蔽的情况。
- [Runner 85–86](../../../rsl_rl/runners/on_policy_runner.py#L85-L86) 从已保存迭代的下一轮继续。[保存与加载 161–186](../../../rsl_rl/runners/on_policy_runner.py#L161-L186) 在算法字典上补充 `iter` 和 `infos`，按算法加载返回值决定是否恢复轮次。基线未自动保存仿真状态和采样随机数状态，恢复权重不能保证逐步重现相同轨迹。
- [推理与导出 188–227](../../../rsl_rl/runners/on_policy_runner.py#L188-L227) 依赖算法的 `get_policy()`。[默认 MLP 导出 271–330](../../../rsl_rl/models/mlp_model.py#L271-L330) 仅复制归一化器、MLP 和确定性输出转换。仅在 `get_latent` 或算法层实现的处理会被跳过，需核对部署输入与训练时的确定性动作。

### 后续验证入口

源码已有 [GAE、超时与归一化测试](../../../tests/algorithms/test_ppo.py#L139-L352)、[裁剪、学习率及共享参数测试](../../../tests/algorithms/test_ppo.py#L441-L579)、[余数批次与轨迹对齐测试](../../../tests/storage/test_rollout_storage.py#L371-L485) 和 [恢复与推理测试](../../../tests/runners/test_on_policy_runner.py#L195-L331)。后续可用带环境编号、回合编号和时间戳的合成样本验证跨重置边界的对齐，逐项关闭损失检查梯度归属，再比较保存前后和导出后的确定性动作。以上均为待执行项。

## E02 · 2026-12-31 · 技术方案核对

对照 [上游 PPO 与蒸馏](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L1422-L1599)、[有序视觉训练](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L929-L1030) 和 [论文式 8](https://arxiv.org/pdf/2612.23745#page=4)。确认历史 L2 和视觉元素均方与论文两项平方 L2 不同。上游估计器在 PPO 小批更新，AE 在采样时更新。迁移提议和影响见[方案](technical-design.md)。

在临时本地 Git 副本保持 HEAD 不变，加入五份文档后执行 `git diff --cached --check`、`pre-commit run --files docs/issues/trust-loco-reproduction/*.md` 和 `pre-commit run --all-files`，均通过。无本次文档的同基线全仓检查也通过。[文档日志](/tmp/trustloco-verify-UxCByR/rsl_rl-docs.log) 和 [全仓日志](/tmp/trustloco-verify-UxCByR/rsl_rl.log) 为临时本机证据。未运行训练或性能实验。

## E03 · 2026-12-31 · 观测、估计器与注意力

- 对照 [Go2-W 观测](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/legged_gym/envs/go2w/go2w.py#L958-L1022)、[runner](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/runners/on_policy_runner.py#L63-L69) 与 [critic 构造](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/modules/actor_critic.py#L263-L274)，上游 847 维由当前加旧历史构成。上一稿使用含当前帧的 10 帧历史并再次拼接当前帧，时间语义有误。CPU 切片记录见 [r3la E04](../../../../r3la/docs/issues/trust-loco-reproduction/experiments.md)。[估计值替换](https://github.com/ShengqianChen/TrustLoco/blob/4577e8b0b90489a41b6d6d53b88e67a1334ce349/rsl_rl/algorithms/parkour_cts.py#L851-L859) 仅作用于动作输入的副本。
- 用本机 PyTorch 2.11.0、CPU、seed 0、MultiheadAttention(8, 4, batch_first=True)，输入三个随机单查询和 33 个键值，三行分别屏蔽 0、7、25 个视觉键。逐头权重 [3,4,1,33]，输出 [3,1,8]。拒绝位置权重均为 0，逐头权重和接近 1。全遮挡行四个头的视觉权重总和均为 0，本体权重总和均在 1 的 2e−7 范围内。把被拒键值改为 1000，输出保持一致。该检查只覆盖注意力算子，不代表已验证卷积、GRU、训练梯度或整套策略。
## E04 · 2026-12-31 · 修订 2 文档检查

按 E02 同一隔离方式执行。差异空白检查、文档专检和 `pre-commit run --all-files` 均通过。见临时 [本机文档日志](/tmp/trustloco-verify-XFVLtA/rsl_rl-docs.log) 与 [全仓日志](/tmp/trustloco-verify-XFVLtA/rsl_rl.log)。

## E05 · 2026-12-31 · 算法与检查点

测试使用相邻 r3la 的 Python 3.12 环境，CPU，OMP 和 MKL 各 2 线程。以 `CUDA_VISIBLE_DEVICES=""` 运行 `python -m pytest -q tests`，全套 305 通过、8 跳过、74 个警告。覆盖 11 帧窗口、847 维 critic、重排概率、隔离梯度、双精度方向差分、独立优化器、重置、遮挡、超时补偿、局部位置和全局判别。见 [/tmp/tl-rsl-all.log](/tmp/tl-rsl-all.log)。VTE 使用小型合成库，尚无正式标定包。

首轮集成训练完成但恢复失败。局部掩码在推理模式内重新绑定为推理张量，恢复时无法原地写入。改为写入预分配缓存后同一进程重载通过，学生独立输出 4×16 且全部有限。另启新进程从 model_3.pt 恢复，按轮号 4–7 连续训练并生成 model_7.pt。见 [失败记录](/tmp/tl-rl-inference.log)、[修复后记录](/tmp/tl-rl.log) 和 [续训记录](/tmp/tl-run-pvRhFp/resume.log)。

## E06 · 2026-12-31 · 跨仓短调度

r3la 真实 OVPhysX CPU，四类地形，4 环境、每轮 24 步、seed 0。学生开始、全学生、遮挡分别设为 0、2、3。保留完整模型宽度和 5×4 PPO 更新。主运行每轮 AE 消费 5 帧，完整八帧序列数 0、1、0、1，余量 5、2、7、4。回调测得每秒环境步约 160、127、152、132，含启动或记录开销，不作优化比较。另用 MLP 消融独立跑 4 轮。见 [主模型日志](/tmp/tl-run-pvRhFp/train/updates.jsonl)、[消融日志](/tmp/tl-run-pvRhFp/mlp/updates.jsonl)。全仓钩子在隔离副本运行，未影响工作树。

## E07 · 2026-12-31 · 显式 55 维输入的可行性

- 使用当前 `5fd0a59` 的 TrustLocoPPO 工厂，r3la 虚拟环境，CPU FP32，seed 0，OMP 和 MKL 各 2 线程。仅在内存传入 `frame_width=55`，4 行递增编号的 605 维输入，4 种地形，新帧，k=4000。actor、critic 隐层均为 512/256/128。分别构造 TCF、MLP 两种模型。
- 两种模型均通过张量断言。critic 逐列等于当前 55、扫描 176、实际速度 3、特权 41、前十帧 550 的拼接。视觉序列本体等于 `policy[:, 275:550]`。actor 输入为 [4,110]，critic 为 [4,825]，训练采样与独立学生均得到有限的 [4,16] 动作。
- 保存的窗口元数据为 `(11,55,"oldest_first","repeat_first")`，将内存副本的宽度改为 57，两种模型均拒绝加载。只测试了窗口元数据校验。未运行旧权重迁移、反向传播、真实环境步进或新规格训练。

## E08 · 2026-12-31 · 修订 3 算法回归与联调

- 本机 Python 3.12，CPU，OMP 与 MKL 各 2 线程，隐藏 CUDA 后执行全套 pytest，[305 项通过、8 项跳过](/tmp/trustloco-v3-sfmoKt/s3-rl.log)。检查 11×55、actor 110、critic 825、TCF 275、旧宽度及窗口拒载、动作概率重放、监督梯度、末步估值、辅助优化器和续训状态。
- 用 r3la 的四环境 OVPhysX 短课程，seed 0，每轮 24 步，切换点 0/2/3。[CPU TCF](/tmp/trustloco-v3-sfmoKt/train/updates.jsonl)、[CPU MLP](/tmp/trustloco-v3-sfmoKt/mlp/updates.jsonl)、[A5000 TCF](/tmp/trustloco-v3-sfmoKt/cuda/updates.jsonl) 各 4 轮。学生比例依次为 0、0.5、1、1，完整视觉窗口数为 0、1、0、1，沟壑始终全可见。保存的窗口为 `(11,55,"oldest_first","repeat_first")`。[CPU 续训](/tmp/trustloco-v3-sfmoKt/resume/updates.jsonl) 从 model_3.pt 接续 4–7 轮。独立学生采集、全遮挡和 4096 环境试验见 [r3la E09–E10](../../../../r3la/docs/issues/trust-loco-reproduction/experiments.md)。尚未完成正式策略训练。

## E09 · 2026-12-31 · Newton MJWarp 接口验证

同级工作树的 [r3la E11–E14](../../../../r3la/docs/issues/trust-loco-reproduction/experiments.md) 记录完整设置与限制。保留本仓 PPO 和 55×11、825 维输入，临时调整 r3la 仿真配置。首次全图试验因临时目录同名包影响 MLPModel 查找而失败，修正临时导入路径后，[10×40 Heightfield](/tmp/trust-r4-MuclSG/hf4096b.log) 和 [10×10 Mesh](/tmp/trust-r4-MuclSG/mesh10.log) 分别完成 4096 环境、每轮 24 步、正式调度两轮，损失有限。未验证完整调度、收敛、硬限速或跨后端轨迹一致性。

## E10 · 2026-12-31 · 地形接入检查

[r3la E15–E17](../../../../r3la/docs/issues/trust-loco-reproduction/experiments.md) 验证原生四类、同轮廓直道以及局部粗糙带，各完成 4096 环境、每轮 24 步的两轮 PPO，损失有限。上述训练只覆盖早期，未比较 TCF、AE、VTE 的误判率和通过率。

## E11 · 2026-12-31 · 全图三档网格与视觉输入

[r3la E18–E21](../../../../r3la/docs/issues/trust-loco-reproduction/experiments.md) 及[截图总览](../../../../r3la/docs/issues/trust-loco-reproduction/evidence/resolution/overview.jpg) 对比 0.075、0.10、0.15 m。三档均完成 10×40 地图、4096 环境、24 步两轮 PPO，损失有限。相对 r3la 当前网格，960 帧平均绝对深度差分别为 6.31、8.15、11.35 mm。该比较固定现有纵向轮廓，未检验官方窄通道、特征分布或信任阈值。未变更算法接口及默认配置。

## E12 · 2026-12-31 · Newton 全图与 PPO 分段计时

[r3la E22–E23](../../../../r3la/docs/issues/trust-loco-reproduction/experiments.md) 和[本机分段日志](/tmp/trust-impl-sZKzzn/full.log) 记录硬件、窗口和采样限制。10×40、4096 环境、每轮 24 步。2 轮常规加 5 轮计时，损失均有限，critic 输入 825 维。计时 5 轮平均采样 3.298 s、学习 2.022 s。三轮有完整 8 帧时序窗口，两轮没有。视觉自编码器与融合蒸馏合计约占学习阶段 80%。标准 PPO 主更新平均 295 ms。未改变算法、损失或梯度计算。
[本仓测试](/tmp/trust-impl-sZKzzn/rltest.log) 312 项通过、1 项跳过。双后端全图、续训、采集和评估结果见 [r3la E24](../../../../r3la/docs/issues/trust-loco-reproduction/experiments.md)。

## E13 · 2026-12-31 · 主目录切换与短训练

在 `/home/sevnce-mr/r3la` 执行以下命令。日志中的模块路径均来自两个主目录，提交分别为 r3la `5bac584` 和 rsl_rl `7aad4cc`，唯一 rsl_rl 提供包为 `rsl-rl-lib` 6.1.0。

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -u scripts/trustloco/train.py /tmp/trust-handoff-AOQc3u/smoke --device cuda:0 --smoke
```

Newton MJWarp 在 RTX A5000 上完成 4 环境 × 24 步 × 4 轮，退出码 0。逐行读取 `updates.jsonl`，第 0 至 3 轮的全部 26 个损失值均有限，生成 `model_3.pt`。该测试只验证短调度和本地导入。重跑时需更换输出目录。临时日志在 `/tmp/trust-handoff-AOQc3u/smoke.log`，不随仓库分发。

切换后，原先未跟踪的三个议题目录中文件的 SHA-256 均一致，本地远程跟踪引用未变。rsl_rl 的 dev 分支忽略 `graphify-out/`，切换后两处已有输出目录显示为未跟踪，均保留在原处。

在临时副本复核本次改动，两仓专项检查和 rsl_rl 的 `pre-commit run --all-files` 通过。r3la 全仓的 Ruff 检查、Ruff 格式化、YAML、文件结尾及拼写仍失败，与上次全仓检查日志按行排序后比较一致。检查工具的自动修改仅留在临时副本。日志位于 `/tmp/trust-handoff-AOQc3u/{r3la,rsl_rl}-all.log`。

## E14 · 2026-12-31 · r3la 地形和可视化接入

参见 [r3la E26–E27](../../../../r3la/docs/issues/trust-loco-reproduction/experiments.md)。11 组地图的顶点、面、原点和课程元数据共 88 份数组全部匹配。使用本地 rsl_rl 6.1.0，开启 Viser 和默认无可视化的四轮短训练均产生检查点，损失有限。回放加载短训检查点并输出楼梯超时记录。未修改算法实现或重新开展论文规模评测。

默认 4096 环境和每轮 24 步，开启 Viser 后完成两轮 PPO，13 个损失值均有限，生成 `model_1.pt`。两轮属于启动验证。

## E15 · 2026-12-31 · 原生入口和续训协议

详见 [r3la E28](../../../../r3la/docs/issues/trust-loco-reproduction/experiments.md)。原生 CLI 选择 TrustLocoPPO，短调度从 0–3 续到 4–5，策略优化器步数从 80 增至 120，保存状态 completed=6。修订 13 的检查点配合关闭优化器恢复选项从第 4 轮继续，追加两轮时步数为 40。MLP 消融、原生视频及 OVPhysX 均跑通。rsl_rl 的 TrustLocoPPO、TrustFusion 和 VisualTrust 共 13 项测试通过。未修改 rsl_rl 业务代码。

默认课程的 4096 环境、24 步、两轮验证完成，13 项损失有限。保存的迭代为 1，已完成轮数为 2，课程仍为 3000/5000/7000。见 [r3la E29](../../../../r3la/docs/issues/trust-loco-reproduction/experiments.md)。

## Go2W 训练性能

两仓的[性能专项记录](../../../../r3la/docs/issues/trust-loco-reproduction/experiments.md#go2w-训练性能)集中在 r3la。N1 已终止，正式训练流程未接入。

## 文档归并核验

2026-12-31 · 对照两仓合并前的文件快照，核对 13 个目录的 41 份 Markdown 正文、修订历史和 8 个附件。两仓统一需求相同。性能专项沿用原编号并加章节前缀。相对链接按两个仓库同级检出核验，CUDA 分析引用按本地 dev 提交 `7729fec` 核对。历史实验的 `/tmp` 链接仅指向原主机上的临时材料。

两仓在隔离副本中以原 HEAD 为基准，使用同一份工作区源码分别检查归并前后的文档。文档专项及差异检查通过。全量 `pre-commit run --all-files` 中 rsl_rl 通过，r3la 仍有 Ruff 检查、Ruff 格式、YAML、文件结尾、拼写五类既有失败，未应用自动修改。原始检查日志保存在本机 `/tmp/merge-trust-docs.T7RCavYO/` 下各仓库的 `baseline-full.log` 与 `final-full.log`。
