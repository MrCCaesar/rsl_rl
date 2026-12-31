# 当前状态

2026-12-31 · [需求修订 12](requirements.md) 与[方案修订 5](technical-design.md)。默认 Newton MJWarp，保留 OVPhysX，本次仅本地提交，不推送。

- 已实现 0.075 m 粗糙面、独立立面、横向通道、单网格、MDP 延迟导出及环境引用。保留 DelayedPD、55×11 和 825 维 critic，算法不变。
- 双后端小场景通过。Newton 10×40 地图、4096 环境完成两轮常规训练和五轮计时，损失有限。详见 [E12](experiments.md)。只做 Profiling 与可行性分析。
- OVPhysX 全图两轮、Newton 短调度与续训、单层深度采集完成。短调度楼梯回放 2 次均超时。r3la 测试 23 项通过，rsl_rl 312 项通过、1 项跳过。详见 [r3la E24](../../../../r3la/docs/issues/trustloco/experiments.md)。
- 两仓专项检查和 rsl_rl 全仓检查通过。r3la 全仓尚有任务外的 Ruff、YAML、文件结尾及拼写问题，未将隔离副本的自动修改带入工作树。议题保持开放，下一步需单独处理存量检查问题。尚未开展长期训练、全量标定、论文规模对照或实机验证。
- 已分别本地提交 r3la `5bac584` 和 rsl_rl `7aad4cc`。两个主目录均已切到 `codex/trustloco`，未推送，原有议题文件校验一致。主目录虚拟环境已指向本地源码，四轮 GPU 短训练完成，全部损失有限，详见 [E13](experiments.md)。已复核两仓检查，r3la 上述存量问题未变。
