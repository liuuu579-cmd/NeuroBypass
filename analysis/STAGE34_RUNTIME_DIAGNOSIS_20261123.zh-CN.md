# Stage34：Stage33 路由与执行开销诊断

日期：2026-11-23。只读分析 Stage33 已冻结策略的计时字段，不读取正确率值来选择新策略；本诊断没有运行 GPU，也没有改变任何原文件。

## 结论

当前神经路由器实际平均耗时约 **1.45 ms/题**，而它在 K12、K16 参考点选择的路径，即便按对应物理静态模型的速度执行，估计也只分别节省 **0.446、0.876 ms/题**。因此降低路由开销有必要，但旧策略本身的可实现速度收益很小；需要同时改善“哪些题能够多剪”的选择。

下面使用 rank0、同一 GPU、768 题、3 次重复。每个动态请求匹配同一题、同一重复、同一被选 K 的物理静态请求。时间单位为 ms/题。

| 已冻结策略 | 路由耗时均值 | 路由耗时中位数 | 对应路径的潜在节省 | 执行阶段相对物理静态的额外耗时 |
|---|---:|---:|---:|---:|
| prompt_s579，参考 K12 | 1.456 | 1.404 | 0.446 | 0.272 |
| prompt_s579，参考 K16 | 1.444 | 1.390 | 0.876 | 0.466 |
| length_only，参考 K12 | 0.108 | 0.098 | 0.766 | 0.386 |
| input-independent mixture，参考 K12 | 0.048 | 0.041 | 2.880 | 0.570 |
| input-independent mixture，参考 K16 | 0.047 | 0.040 | 6.265 | 0.599 |
| input-independent mixture，仅 K24 | 0.042 | 0.038 | 0.000 | 0.763 |

“潜在节省”是固定路由决策在已有物理静态计时下的反事实估计，并非实际测得的新方法结果；不能据此宣称加速。执行阶段残差也包含不同策略运行时的时钟变化和测量噪声，不能全部归因为 Python。

K12 动态的 768 题中仅 23 题选 K16，其余仍为 K12；对应路径的潜在节省总计约 0.342 s，仅为原 99.0 s 的 0.35%。K16 动态的潜在节省总计约 0.673 s，为原 85.5 s 的 0.79%。即使完全消除路由和动态执行开销，旧决策也不支持大幅提速的判断。

## 源码中可以改进的环节

1. `route5_accuracy_runtime_v3.single_trial` 将输入创建、完整提示词 embedding、神经编码器、设备到 CPU 的结果拷贝、策略选择合计为 `route_seconds`。现有日志无法单独给出 embedding 或 Transformer 的耗时；不能把 1.45 ms 全称为编码器计算时间。
2. `prompt_embeddings` 在单题无 padding 的推理中仍执行 GPU 布尔验证和 mask 构造。Python 条件判断 GPU 标量会同步。`AccuracyRouter.encode` 又验证 valid 并判断 `valid.all()`。
3. `predict_probabilities` 即使仅有一条输入，也经过排序、分批、重新分配 `[1,T,5120]` 缓冲区和复制 embedding，再通过 `.cpu().numpy()` 同步结果。正式训练可以保留通用接口；单题部署可以新增独立直接前向接口。
4. `FixedRouteSession.forward` 在每次 prefill 和 continuation 前后，对所有跳过层替换并恢复 `forward`，仍让 decoder 循环经过 40 层，并检查全部层的 cache 长度。每道选择题通常有多个选项，重复执行这组 Python 工作。输入无关 mixture 仍有约 0.57–0.76 ms 残差，说明只优化神经路由不够。
5. `Runtime.activate(..., physical=True)` 会调用参数驻留管理，不适合直接用于每题的低延迟 resident 实验。若所有权重已驻留 GPU，应单独实现只更换层引用、不迁移参数的路径。

## 建议下一轮的可执行实验

### A. 先降低路由成本，仍读取全文

- 新增 full-prompt pooled embedding 路由器：完整 embedding 的均值池化，必要时另加少量长度或池化统计，再接 ridge/小 MLP。它只减少路由器容量，不截断提示词。
- 用原 train 数据拟合，calibration 数据选超参数与时延/准确率工作点。所有策略冻结后再看留出集。
- 新增直接单题推理接口，避免 `pack_embeddings`、排序、重复分配和 GPU padding 检查；CPU 上验证非空输入与长度即可。索引返回到 CPU 的同步仍应计入真实用时。
- 独立测完整 `ids -> embedding -> pooling -> logits -> route index`，不能只测已经提取好特征后的线性层。目标先设为低于 0.3 ms/题，再由实测决定是否达成。

### B. resident 模型仅切换层引用

- 模型加载后保留原始 40 层引用，预构建每个静态组合的 `ModuleList` 视图；这些视图共享原参数，不拷贝权重。
- 每题选好 route 后，在整个题目（所有选项）范围内将 `decoder.layers` 指向相应视图；把保留层的 `self_attn.layer_idx` 映射到连续 cache 索引，并更新 `config.num_hidden_layers`。每个选项创建新 cache，题内不换 route。
- 用 `try/finally` 恢复原 `ModuleList`、layer_idx、config。明确该共享模型只能串行切换；禁止另一线程或尚未结束的 cache 会话同时使用。
- 将真实原始层号组合绑定到新 session 的 cache provenance。仅使用 `FixedRouteSession(model, [])` 的空 skip 元组不足以表达不同 compact 组合的身份，不能允许旧 cache 跨组合复用。
- 不在切换中调用 `.to()`、`empty_cache()`、`gc.collect()` 或 residency activation。全部 40 层仍在 GPU，因此这个优化针对延迟，不能声称降低模型权重显存。
- 验证同题所有组合与原 bypass 的 FP16 score、argmax、生成 token digest、KV 字节与长度一致；确认异常后层引用、原始索引和参数设备/dtype 恢复。再单独记录真实切换耗时。

### C. 公平计时

先用 train/calibration 小样本确定工程实现正确，固定路由决策做 2×2 比较：原编码器/轻量路由器 × 原 bypass/层引用视图。路由器改变时要区分实际新决策和回放旧决策两个用途。正式报告仍必须有同 GPU、同题顺序、相同缓存规则的物理静态基线。

主指标是完整数据集墙钟时间；只在辅助分解测量中插入额外同步和 CUDA event，以免诊断本身扭曲主指标。单独报告输入及 embedding、路由、切换、模型评分、总用时。先测 96–128 题、至少 5 次交错重复并预热；通过后运行冻结留出测试。当前结论仍仅适用于选择题 likelihood 评分，不代表自由生成吞吐量。

## 可复现证据

- 新诊断程序：`tools/diagnose_route5_runtime_cost_v1.py`。
- 输入：`runs/stage33_route5_accuracy_20261116_03_runtime_main/private_trials_000.jsonl`。
- 新产物：`runs/stage34_runtime_diagnosis_20261123_01/timing_decomposition_rank0.json`，包含输入和程序 SHA256、16 个策略的 timing-only 汇总。
- 执行：`taskset -c 0-2 .../traindata/bin/python -B tools/diagnose_route5_runtime_cost_v1.py --trials runs/stage33_route5_accuracy_20261116_03_runtime_main/private_trials_000.jsonl --output runs/stage34_runtime_diagnosis_20261123_01/timing_decomposition_rank0.json`；线程环境均为 1，未使用 GPU。
