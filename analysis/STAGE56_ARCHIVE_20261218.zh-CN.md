# Stage55 基线存档

2026-12-18，启动新方法前冻结目录清单并独立复制项目内 8,703 个普通文件，约 34 GiB。原目录保留。对照原件逐文件验证 SHA-256，全部通过。校验清单的 SHA-256 为 `f0bd2c102326f60cf5e2f31ec9e03eaf2daffb0c4d2ed0ceb9b926bdcdd0f39e`。本地存档和源目录在同一文件系统，不能防范整盘损坏。项目外的基座权重及原始语料仍引用原始路径。

- [公开版本](https://github.com/liuuu579-cmd/NeuroBypass/commit/b083da46f5f0bf1bc9fad594df7d636efca6f186)
- [完整横评](STAGE55_PAPER_RESULTS_20261218.zh-CN.md)
- OPT-13B 使用 Stage19 的 K20 八组合库和 Stage50 三小路由器，分歧回退至组合 1。
- Llama 2 13B 使用 Stage54 独立搜索得到的八组合库与三小路由器，分歧回退至组合 3。
- 两款模型均按 800 篇训练文档的平均 KL 确定默认组合。回退版本始终需要记录此规则。

在本地存档的 snapshot 目录运行 `sha256sum --strict -c ../SHA256SUMS --quiet` 即可复核。更换实验版本时，直接引用对应目录的已保存检查点，无需覆盖新旧实验。输入、逐条得分、检查点和本地校验清单不随公开源代码上传。
