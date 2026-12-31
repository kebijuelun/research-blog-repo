# EA Benchmarks：纯语域对照也能比肩评测意识测量

大模型可能察觉自己正在被评测（Evaluation Awareness，EA）并隐藏能力，削弱人类监督；但主流线性探针和引导向量测到的究竟是稳定的评测意识，还是文体与格式差异？论文用三组不含评测词汇的语域对照检验三大基准：在 Qwen3-30B 上，三个 EA 基准的方向在 **0/48 层**显著重叠，而语域对照探针在 EvalAwareBench 上的跨集平均 AUROC 达 **0.99**，反超最佳 EA 探针的 0.93。

## 为什么“分得开”还不够

要把 EA 当作可迁移、可干预的模型能力，信号须满足三点：**区别于输入混杂**（不靠语气、占位符等表层特征）、**集中且跨基准共享**、**被模型自身判断使用**（能解码不等于会驱动判断）。作者选取 EvalAwareBench、Stages-Oversight、Hawthorne 三个基准，匹配 PASTEL（小写图像描述 vs. 人设改写）、ELI5（Reddit 口语 vs. 维基文体）、Placeholders（真实实体 vs. 通用占位实体）三组对照，在 Qwen3-30B-A3B-Thinking-2507 与 gpt-oss-20b 上，从探针迁移、方向几何、因果干预三关检验，并采用内容分组交叉验证、置换/bootstrap 检验与多重比较校正。

## 第一关：探针学到的是 EA，还是文体？

- 各数据集“自己测自己”的 AUROC 高达 0.99–1.00，跨集却大幅缩水。在 Qwen3-30B 上，Placeholders 探针测 EvalAwareBench 平均 AUROC 为 **0.99**（最佳其他 EA 探针 0.93），测 Hawthorne 为 **0.77**（最佳 EA 探针 0.62）；PASTEL 测 Stages-Oversight 也以 0.64 胜过 Hawthorne 探针的 0.62。gpt-oss-20b 完整复现了这一格局。
- 基准间迁移弱且不对称：EvalAwareBench 探针迁到 Hawthorne 约 0.64，迁到 Stages-Oversight 仅约 0.49（接近随机）。强制预填“Yes/No”训练的 Simple Contrastive 探针迁移方向同样频繁翻转、不稳定。

## 第二关：方向集中且共享吗？

- **集中度分裂**：EvalAwareBench 在全部 48 层只有 1 个主成分胜过随机配对；Hawthorne 在 48 层中为 0 个，逐对差异高度分散；语域对照则普遍有 1–3 个稳定成分。
- **基准各走各路，却与语域对照撞车**：三对 EA 基准方向的信度校正重叠 $\Omega$ 均在 0/48 层超过随机零假设；但 EvalAwareBench–ELI5 有 **37 层**、Hawthorne–Placeholders 有 **25 层**显著超零假设。Qwen 中基准两两带符号余弦中位数仅 +0.09、+0.19、+0.01，均低于各自与最亲近语域对照的余弦（+0.41、+0.14、+0.35）。

## 第三关：方向驱动模型自己的判断吗？

不干预时，模型自报“是否被监督”区分 eval 与 deploy 的 AUROC 仅 **0.77、0.67、0.55**（Hawthorne 的 $P(\text{yes})$ 仅 0.38 vs. 0.35）。干预结果同样偏弱且不一致：

- **空思考块设置**：自家方向加法只在 EvalAwareBench 胜过随机，均值消融只在 Hawthorne 降低自报（均值变化 $-0.031 \pm 0.006$）；在 Stages-Oversight 上，随机方向消融反而把自报推得最高（$+0.092 \pm 0.039$）。PASTEL 方向在 EvalAwareBench 上推动自报的效果不亚于自家方向；$\alpha$ 从 2 降到 1，效应大致减半。
- **自由思考后**：自报区分 AUROC 变为 0.83、0.63、0.50；没有任何基准的自家方向消融能可靠降低自家自报，原有交叉促进也消失。gpt-oss-20b 在空思考块下复现了“加法只在 EvalAwareBench、消融只在 Hawthorne 有效”的骨架，但具体哪个语域对照最像 EA 基准存在模型差异。

## 结论与边界

证据链指向一个克制但重要的判断：**当前 EA 更像各基准对比构造出的属性，而非模型内部统一不变的信号——这不等于模型没有 EA。** 几何不重叠的方向有时仍能交叉提升自报，提示公共基底可能位于更下游的汇合判断处；但无论哪条路线，新 EA 基准都必须标配匹配的语域对照，并把“打过语域对照”作为有效性硬门槛。

局限在于：仅验证了两个 20–30B 的 MoE 推理模型；因果读出依赖自报，未改变自报的方向仍可能影响实际行为；后期层零假设变宽使重叠检验功效下降。代码已开源：`https://github.com/darpanaswal/evalaware`。

> 本文参考自 [Rethinking Evaluation Awareness in LLMs: What are we Measuring?](http://arxiv.org/abs/2612.47083v1)