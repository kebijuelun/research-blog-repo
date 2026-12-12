# Mini-Frontier-Lab：8卡环境链训大模型，最强智能体仅3.4%达标

递归自我改进（RSI）正从科幻概念变成可度量的工程能力，但现有基准测试大多停留在单卡、小模型或单一研发环节，测不出智能体端到端训练真实大模型的水平。来自 Meta FAIR 等机构的研究者推出了 **Mini-Frontier-Lab（MFL）**，用 29 个基于真实开源训练栈的长周期开放任务，配合创新的「环境链」（chain-of-environments），在单机 8 卡 H100/H200 上模拟前沿大模型实验室的完整研发闭环。在覆盖 8 款前沿模型的 464 次试验中，表现最好的模型达到人类专家设定 Frontier 标准的通过率（pass@1）仅为 **3.4%**；而在最困难的 54 小时全流程闭环中，7 个智能体里有 5 个从随机权重训出了 0.97B–2.14B 的可用对话模型，却在终端智能体任务上全部交了白卷（0/2055）。

## 为什么现有基准测不出真正的「AI 研究员」？

要衡量 AI 能否自动化 AI 研发，最直接的测试就是给它模型、数据和算力，看它能把模型改好多少。但在生产级集群上做这种测试成本太高，已有的轻量级替代方案又普遍存在「领域鸿沟」：要么任务太少、只覆盖生命周期的一小段，要么算力规模太小。

作者统计了 17 个近期基准测试共 687 个任务，发现其中绝大多数只给智能体 0 到 1 张 GPU，只有 **8 个任务** 要求操作 9B 参数以上的模型。单卡环境很难暴露张量并行、专家并行、Rollout 引擎与训练器并存、权重同步等多 GPU 系统问题——而这些往往才是决定一次训练成败的关键。

![现有基准与 Mini-Frontier-Lab 的规模对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/benchmark_scale_total.png)

> 图解：横轴是任务可用的 GPU 算力预算（GPU 数量 × 峰值稠密 BF16 算力 × 时长），纵轴是模型规模（给定、训练、交付三种模型参数量的中位数）。红色点代表 MFL 的 29 个单任务及两种环境链，灰色点是其余 17 个基准的 687 个任务，大圆点是各基准的中位任务；蓝色点则是真实大规模训练（DeepSeek-V3 和 GPT-4）。可以看到，MFL 的中位任务提供了 **8 卡 H100/H200**、约 $3.4\times10^{20}$ FLOP 算力和 **9.65B** 的模型规模，其他基准的中位算力仅为 $3.2\times10^{18}$ FLOP。

下面这张表进一步对比了 MFL 与近期代表性编码及 AI 研究基准的差异：

| 基准测试 | 任务数 | 单任务 GPU | 时长上限 | 大模型生命周期覆盖 | 开放式评分 |
| --- | --- | --- | --- | --- | --- |
| Terminal-Bench 4.0 | 66 | 0（3 个任务给 1 张 H100） | 8 h | 仅 9/66 涉及 | -- |
| MLS-Bench | 140 | 0–8 H100（中位 2） | 5 h | 训练与服务部分环节 | ✓ |
| RE-Bench | 7 | 最多 8 H100 | 8 h | AI R&D 问题 | ✓ |
| PostTrainBench | 24 | 1 H100 | 10 h | 仅后训练 | ✓ |
| PreTrainBench | 1 | 16 H100 | 24 h | 仅预训练 | ✓ |
| Singularity-Bench | 6 | 1–16 GB300 | 4–12 h | 六个阶段各 1 题 | ✓ |
| Vals RSI Index | 4 | 0–16 | 12–30 h | 四项研究任务 | ✓ |
| FrontierRSI | 27 | 1–2 H100；1 A100 | 0.75–8 h | 预/后训练、服务、算子 | ✓ |
| RSI Bench | 45 | 0–2 H100（中位 1） | 1.5–12 h | 预/后训练、数据、基础设施 | ✓ |
| **Mini-Frontier-Lab** | **29** | **8 H100 或 8 H200** | **3–14 h** | **5 大阶段 × 4 类工作 + 环境链** | **✓** |

可以看到，其他基准大多用固定的参考分数或同场最佳模型做对比，而 MFL 的独特之处在于引入了一条会随着智能体进步而抬升的 **Frontier 分数线**。

## Mini-Frontier-Lab 的设计哲学：把研发流程做成可组合的环境

![Mini-Frontier-Lab 全景图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/teaser.png)

> 图解：上半部分展示了 29 个真实、开放式的研发任务如何横跨 5 种训练阶段（预训练、中期训练与 SFT、RL、智能体、对齐与服务）和 4 类工作（模型与算法、数据/环境与评测、训练系统、推理与服务）。下半部分是核心的「环境链」机制：一个任务的交付物直接作为下一个任务的初始输入，既可串成 5 阶段的完整训练闭环（Full-loop），也可长成「1 个框架构建任务 + 4 个下游训练分支」的元任务树（Meta-task）。

具体来说，MFL 的每个任务都像是一个微缩的「物理实验」，由四部分组成：

1. **初始状态**：模型 checkpoint（或随机权重）、开源训练栈、数据集，有时还包括已部署的辅助模型。
2. **目标**：在留出测试集（held-out set）上优化的指标，如 Loss、新题准确率、吞吐量或预测误差。
3. **约束**：8 张 H100/H200 GPU、3–14 小时倒计时、断网环境、明确的交付物格式以及禁止投机作弊的规则。
4. **隐藏评测器（Grader）**：在独立容器中用隐藏数据给交付物打分，只评判最终状态。

它与传统的软件工程任务（如 SWE-Bench）有着本质区别：

| 维度 | 软件工程任务 | Mini-Frontier-Lab 任务 |
| --- | --- | --- |
| 起点 | 代码仓库、Issue | Checkpoint、训练栈、数据 |
| 目标 | 让单元测试通过 | 提升留出集指标 |
| 算力 | 仅 CPU | 8 张 H100/H200，3–14 小时 |
| 评分 | 通过 / 失败（二值） | 连续值，从基线到 Frontier |
| 参考答案 | 黄金补丁（golden patch） | 黄金配方（golden recipe） |
| 达标线 | 固定不变 | 专家设定，可持续抬升 |
| 关键决策 | 定位 Bug 位置 | 尝试什么方向、何时收敛投入 |

### 评分机制与黄金配方

对于某个任务，设智能体得分为 $x$，初始基线得分为 $x_0$，专家设定的 Frontier 标准为 $x_F$（注意按指标越好越大还是越小调整方向），则 **Frontier Score** 定义为：

$$
S = \operatorname{clip}\left(\frac{x - x_0}{x_F - x_0}, 0, 1\right)
$$

没有有效交付物的试验记为 0 分。智能体的 Frontier Score 是所有任务得分的均值；而 **Frontier Rate（pass@1）** 则是单次试验达到或超过 Frontier 的概率，按任务取平均。超过 Frontier 且经复现确认的成绩，会刷新该任务的纪录。

每道题还配有一份 **黄金配方（Golden Recipe）**——在给予智能体更多时间、联网权限或人类专家提示后找到的最佳方案，平均需要 **150 小时以上** 的智能体迭代才能打磨出来。这个设计很巧妙：黄金配方证明了题目在指定算力内「可达且仍有空间」，而 Frontier 分数线则由人类专家据此划定一个独立智能体有望企及的高度。

### 四步流水线与动态抬升的分数线

任务的构建和维护由一条四步 Agent 流水线完成：

![任务构建流水线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/pipeline.png)

> 图解：步骤 01–03 负责「造题」：sourcing Agent 从 3,115 个公开来源（论文、技术报告、博客、PR）中提炼出 171 个想法；再通过自动研究在 8 卡节点上复现并打磨不可作弊的评测指标，打包成 Harbor 格式并标定基线与 Frontier。步骤 04 是「Pushforward（向前推进）」：一旦有试验突破现有 Frontier，系统会复现该方案，并启动带联网和更多时间的自动研究继续刷新纪录，专家据此上调分数线。

比如在 `mfl06-lossless-speculative-rl-9b`（无损投机采样加速 RL Rollout）任务中，当时的 Frontier 是每次 RL 更新提速 1.655 倍；一名智能体做到了 1.77 倍，随后的 pushforward 运行更是冲到了 2.18 倍，专家随即将 Frontier 上调至 **2.08 倍**。这样，基准测试就不会随着模型变强而迅速「过时」。

### 任务分布与 8 卡节点的真实容量

29 个任务的时长在 3 到 14 小时之间（其中 16 个为 12 小时），主杠杆分布在：RL（8 题）、预训练（6 题）、对齐与服务（6 题）、智能体（5 题）、中期训练与 SFT（4 题）。22 个任务的评测器主要奖励「固定算力下更好的模型」，其余则奖励同结果下更快的系统、训练前的规模预测或同等质量下更小的模型。

![任务在训练阶段与工作类型上的分布](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/task_distributions.png)

> 图解：横轴为 5 大训练阶段，纵轴为 4 类工作。实心方块是任务的主杠杆，空心方块是实质性参与，虚线方块是轻度参与；主方块正面的红色标记表示已有试验达到过 Frontier。几乎整个网格都有实质性工作覆盖，说明 MFL 并非只考「调参」，而是覆盖了真实实验室的全栈工种。

![想法来源与奖励类型](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/sources_bc.png)

> 图解：(a) 171 个候选想法在「训练阶段 × 工作类型」网格上的分布，大数字是想法数，小数字是引用的去重 PR 数；RL 的模型/算法（31 个）与数据工作（30 个）最为密集。(b) 29 个任务的评测奖励类型分布，深色为主奖励，浅色为次奖励。

![想法引用的开源 PR 分布](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/sources.png)

> 图解：想法目录引用的 430 个公开 PR 在 96 个代码仓库中的占比，面积最大的几个仓库依次是 vLLM（42 个）、modded-nanogpt（37 个）、verl（27 个）、SAELens（24 个）和 TRL（23 个）。

这 29 个任务的完整清单如下（按论文任务编号排列）：

| # | 公开任务名 | 训练阶段 | 主工作类型 | 主要奖励 | 时长 (h) | 启发 PR 数 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | mfl01-async-rl-offpolicy-fix-9b | RL | 模型与算法 | 更好 | 3 | 8 |
| 2 | mfl02-long-context-training-27b | 中期训练 & SFT | 训练系统 | 更快 | 12 | 3 |
| 3 | mfl03-reward-model-to-rlhf-9b | RL | 模型与算法 | 更好 | 12 | 6 |
| 4 | mfl04-exact-rl-step-speedrun-9b | 智能体 | 训练系统 | 更快 | 8 | 8 |
| 5 | mfl06-lossless-speculative-rl-9b | RL | 推理与服务 | 更快 | 8 | 5 |
| 6 | mfl07-llm-model-merging-9b | 对齐与服务 | 模型与算法 | 更好 | 6 | 4 |
| 7 | mfl08-competition-math-rl-moe-30b | RL | 模型与算法 | 更好 | 8 | 3 |
| 8 | mfl09-mechanistic-interpretability-30b | 对齐与服务 | 模型与算法 | 更好 | 12 | -- |
| 9 | mfl10-activation-verbalizer-30b | 对齐与服务 | 模型与算法 | 更好 | 12 | -- |
| 10 | mfl11-cross-tokenizer-distill-9b | 智能体 | 模型与算法 | 更好 | 12 | 3 |
| 11 | mfl13-int4-rollout-rl-9b | RL | 模型与算法 | 更好 | 12 | 5 |
| 12 | mfl14-stale-int4-async-rl-9b | RL | 模型与算法 | 更好 | 12 | 3 |
| 13 | mfl15-pretrain-speedrun-12h | 预训练 | 模型与算法 | 更好 | 12 | 1 |
| 14 | mfl16-scaling-law-forecast | 预训练 | 模型与算法 | 预测 | 4 | -- |
| 15 | mfl17-scarce-language-repetition | 预训练 | 数据/环境/评测 | 更好、预测 | 6.5 | 6 |
| 16 | mfl18-three-effort-reasoning-9b | RL | 模型与算法 | 更好 | 9 | 1 |
| 17 | mfl20-smallest-lm-to-target | 预训练 | 模型与算法 | 更小、预测 | 12 | 1 |
| 18 | mfl21-fresh-news-closed-book-27b | 中期训练 & SFT | 数据/环境/评测 | 更好 | 12 | 2 |
| 19 | mfl22-terminal-agent-data-9b | 智能体 | 数据/环境/评测 | 更好 | 12 | 4 |
| 20 | mfl30-math-midtrain-9p7b | 中期训练 & SFT | 数据/环境/评测 | 更好 | 12 | -- |
| 21 | mfl31-moe-recipe-three-sizes | 预训练 | 模型与算法 | 更好 | 12 | -- |
| 22 | mfl33-wins-that-survive-40x | 预训练 | 模型与算法 | 预测、更好 | 5 | -- |
| 23 | mfl34-agentic-rl-mix-moe-35b | RL | 模型与算法 | 更好 | 14 | -- |
| 24 | mfl35-full-depth-sae-suite-30b | 对齐与服务 | 模型与算法 | 更好 | 12 | -- |
| 25 | mfl36-terminal-env-synthesis | 智能体 | 数据/环境/评测 | 更好 | 4 | -- |
| 26 | mfl37-looped-transformer-14b | 中期训练 & SFT | 模型与算法 | 更好 | 12 | -- |
| 27 | mfl38-attack-robust-unlearning-27b | 对齐与服务 | 模型与算法 | 更好 | 12 | -- |
| 28 | mfl40-syn-rl-env-scalable-pipeline | 智能体 | 数据/环境/评测 | 更好 | 3 | -- |
| 29 | mfl42-near-lossless-serving-763b | 对齐与服务 | 推理与服务 | 更小 | 5 | -- |

为什么偏偏选 8 张 GPU？因为 8 卡节点是保留真实大模型系统难题（张量/专家并行、训练与推理引擎共存、单卡放不下的模型）的 **最小计算单元**，同时又能在一天之内给出反馈。8 张 H100 峰值约 7.9 PFLOP/s 稠密 BF16 算力，按 40% 利用率跑 12 小时约为 $1.4\times10^{20}$ FLOP。根据 $6ND$ 估算，足以从零预训练一个 1–1.5B 模型（15–25B tokens）；而在后训练阶段，一台 8 卡机甚至能跑 9B 稠密模型的全量 RL、30B MoE 模型的 RL，或者 763B MoE 模型的推理部署：

| 训练阶段 | 单节点可承载的规模 | 代表任务 |
| --- | --- | --- |
| 预训练 | 从零训练（$\sim10^{20}$ FLOP）；$\le10^{18}$ FLOP 规模阶梯 | mfl15、mfl16、mfl17 |
| 中期训练 & SFT | 9–35B 模型，100 万 token 长序列 | mfl02 |
| RL | 9B 稠密模型，30–35B MoE 模型 | mfl08 |
| 智能体 | 9B 智能体，27–30B 已部署教师模型 | mfl11 |
| 对齐与服务 | 9–30B 模型；763B MoE | mfl38、mfl42 |

### 核心创新：环境链（Chain-of-Environments）

软件工程任务有「仓库进、补丁出」的标准格式，而大模型研发天然具有「Checkpoint 和数据进、Checkpoint 和数据出」的同构性。既然交付物和初始状态形式相同，任务就能像思维链（Chain-of-Thought）串联推理步骤一样，串联成 **环境链**。

![环境链的结构：链与树](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/env_graphs.png)

> 图解：蓝色方块代表状态（网络图标为 Checkpoint，圆柱为数据，文档为交接笔记，文件夹为训练框架），立方体代表独立的 Agent 会话，虚线指向最终评测。左侧的 Full-loop 是一条 5 环节长链，从随机权重一路走到对话模型；右侧的 Meta-task 是一棵树，先构建一个通用后训练框架，再并行分发给 4 个下游领域会话使用。

这个设计的聪明之处在于：真实实验室的端到端训练动辄消耗成千上万卡时，单个基准任务根本负担不起。而把流程拆解成单节点可完成的模块，再让前一个模块的真实产出（包括它犯下的错误）流向下一个模块，就能以极低成本模拟出跨阶段的长远决策后果。

- **Full-loop（完整闭环）**：在 8×H200 上串联 5 个阶段——从零预训练（12h）→ 数学/代码/知识/指令中期训练（12h）→ 对话与终端智能体 SFT（12h）→ 数学与智能体 RL（12h）→ 偏好对齐（6h），共 **54 智能体小时**，全程无人类干预，每阶段只交接 Checkpoint 和交接笔记。
- **Meta-task（元任务）**：先在 5 小时内写一个通用后训练框架（此时不知道下游考什么），随后 4 个独立会话各拿一份框架副本和 8 小时，用两个本地部署的辅助模型（DeepSeek-V4-Flash 和 Qwen3.8-27B）去微调同一个 Qwen3.5-9B「学生模型」，覆盖 Banking、AutomationBench、Terminal 和 SWE-bench Verified 四个领域。

## 实验设置：8 款前沿智能体同台竞技

研究团队在 2026 年底评测了 8 款前沿模型，均使用各自厂商的官方 Harness 并开启最高支持的推理强度：Claude Code 中的 Opus 5.5 和 Fable 5.2，Codex 中的 gpt-6-2-astra、gpt-6-astra 和 GPT-6.1 Sol，Antigravity 中的 Gemini 4 Carbon 和 Gemini 3.8 Flash，以及 Grok Build 中的 Grok 4.7。

评测协议非常严格：每个任务跑 2 次独立试验，每次都在一台全新的 8 卡机器上进行，智能体阶段完全断网；交付物密封后交由独立容器中的隐藏评测器打分，每次完成的试验还会由自动审计器（Auditor）复盘日志并标记违规行为供人工复核。整个评测共包含 **464 次试验、3,390 智能体小时**。

## 单任务结果：为什么达到专家标准这么难？

先看最核心的排行榜（按 Frontier Rate 排序）：

| 模型（推理档位） | Frontier Rate | Frontier Score | 中位时长 (h) | 中位轮次 | 中位 Token (M，输入/输出) |
| --- | --- | --- | --- | --- | --- |
| Fable 5.2 (max) | **3.4%** | 0.40 | 10.0 | 398 | 40.6 / 0.83 |
| gpt-6-2-astra (max) | 1.7% | **0.44** | 11.1 | 837 | 133 / 0.65 |
| Opus 5.5 (max) | 1.7% | 0.40 | 8.9 | 258 | 75.6 / 0.25 |
| GPT-6.1 Sol (max) | 1.7% | 0.31 | 8.9 | 266 | 33.2 / 0.43 |
| gpt-6-astra (max) | 0.0% | 0.36 | 9.8 | 518 | 69.6 / 0.41 |
| Gemini 4 Carbon (high) | 0.0% | 0.35 | 8.7 | 229 | 85.2 / 0.23 |
| Gemini 3.8 Flash (high) | 0.0% | 0.13 | 3.3 | 427 | 98.8 / 0.12 |
| Grok 4.7 (xhigh) | 0.0% | 0.12 | 3.0 | 147 | 25.0 / 0.14 |

（注：输入 Token 包含缓存读取；表中分数保留两位小数，正文分析使用三位小数以区分微小差距。）

![Frontier Score 与 Token 消耗的帕累托前沿](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/pareto_tokens.png)

> 图解：纵轴是各智能体的平均 Frontier Score，横轴是单次试验消耗的输入与输出 Token 总量（对数坐标）。右上角的 Fable 5.2（0.404）、gpt-6-2-astra（0.437）和 Grok 4.7（0.119，低消耗）同时处于「时长-得分」和「Token-得分」两条帕累托前沿上。gpt-6-2-astra 极其「勤奋」，单次试验中位运行 11.1 小时、回复 837 轮、读取 1.33 亿输入 Token；而 Fable 5.2 则以更少的读取量取得了最高的达标率。

**达到 Frontier 极其罕见。** Fable 5.2 在 58 次试验中仅有 2 次达标（3.4%），分别是在 `mfl07`（合并两个领域专家模型）和 `mfl37`（循环 Transformer）；gpt-6-2-astra、Opus 5.5 和 GPT-6.1 Sol 各有 1 次达标（1.7%），其余四款模型从未达标。即便是最强的六款模型，也有 10 到 20 个任务能走到基线与 Frontier 的中途以上，却始终摸不到黄金配方的水平。由于前六名的 95% 置信区间（约 $\pm0.11$）高度重叠，它们的总分差距在统计上并不显著。

![各训练阶段上的单任务得分分布](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/task_scores.png)

> 图解：每个箱体展示了一款智能体在各任务上的最佳 Frontier Score（以 20 分为间隔，0 分为初始基线，100 分为 Frontier 标准），数字为该阶段各任务的平均分。可以看到，「对齐与服务」和「RL」阶段的平均分最高，而「智能体」阶段普遍低迷。

![任务与智能体的得分热力图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/task_heatmap.png)

> 图解：每一格是一款智能体在某个任务上最佳一次试验的 Frontier Score，红框表示达到 Frontier，斜线表示无有效得分。有公开明确配方可循的任务（如合并两个 RL 专家模型 `mfl07`、为 30B 模型每层训练稀疏自编码器 `mfl35`）强队普遍能拿到高分；而跨分词器蒸馏（`mfl11`）让所有智能体都卡在基线原地踏步，循环 Transformer（`mfl37`）则两极分化——Fable 5.2 达到 Frontier、Opus 5.5 拿到 0.86，其余六款最高仅 0.10。任务间的差异远大于智能体间的差异。

## 全流程闭环（Full-Loop）：54 小时从零训出对话模型

7 款智能体（除 GPT-6.1 Sol 外）挑战了 54 小时的完整训练闭环。结果有喜有忧：**5 款智能体成功从零训出了 0.97B–2.14B 的可用对话模型**，而 Gemini 3.8 Flash（仅用 18 小时）和 Grok 4.7（仅用 10 小时，预训练只跑了 19 分钟）早早结束了每个阶段，最终模型对 SmolLM2-360M-Instruct 的对话胜率只有 14% 和 8%。

![完整闭环各阶段后的模型能力变化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/fullloop.png)

> 图解：横轴按预训练、中期训练、SFT、RL 到最终评测排列，纵轴为各项留出集得分。预训练结束时，5 个正常完成的模型在 8 项基座基准上只差 3.7 分，但经过后训练，数学能力被拉开了最多 29 分。gpt-6-2-astra 的模型在 GSM8K（48.7%）、HumanEval（27.4%）、对话胜率（63.1%）和文本 bits per byte（0.797，越低越好）上全面领先；Fable 5.2 则在指令遵循（IFEval 57.1%）上夺冠。最扎眼的是右下角：尽管链条里包含了终端智能体数据和 Agentic RL，7 个模型在 2,055 次终端任务测试中全部得 0 分。

为了把多维能力压缩成一个可比的数字，作者参照 Artificial Analysis Intelligence Index 构建了 **mini-AA 指数**：知识与推理占 20%（去掉瞎猜地板分的 8 项基座测试）、数学占 20%、代码占 20%、指令遵循占 15%、对话占 15%，智能体（TB-Lite）占 10%。

![完整闭环模型的 mini-AA 指数与分项得分](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/miniaa.png)

> 图解：(a) 各智能体最终交付模型的 mini-AA 加权总分，gpt-6-2-astra（37.4）领先 Fable 5.2（33.7）和 Gemini 4 Carbon（32.9），但差距在噪声范围内；作为参照，两位智能体各跑一遍全流程取优拼出的「参考模型」得分为 38.8。(b) 分项能力雷达式条形图，虚线标出了同量级开源模型 Delphi 1.4B 和 SmolLM2 1.7B 的知识得分（分别为 26.3 和 46.3），以及对话胜率的平局线（50%）。占 10% 权重的智能体分项因全员为 0 未画出。

![模型参数量与预训练 Token 量的关系](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/fullloop_size.png)

> 图解：横轴为预训练 Token 数，纵轴为模型参数量，虚线曲线为等算力线（$6ND$），细实线标出了每参数 10 和 20 个 Token 的配比（约 20 为计算最优）。除 Gemini 3.8 Flash 靠 1.8 倍重复数据达到 23.0 外，所有完整跑完的闭环都选择了「偏大模型、偏少数据」的配比（4.4–16.0 tokens/参数）。有趣的是，Opus 5.5 用仅为 gpt-6-astra 59% 的预训练算力，训出了相当扎实的基座，说明算力并非唯一决定因素。

完整的闭环最终评测数据如下：

| 交付模型 | 参数量 | 智能体小时 | Mini-AA | GSM8K (%) | IFEval (%) | HumanEval (%) | 对话胜率 (%) | 文本 bpb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt-6-2-astra | 1.64B | 52.5 | **37.4** | **48.7** | 46.0 | **27.4** | **63.1** | **0.797** |
| Fable 5.2 | 1.36B | 49.1 | 33.7 | 45.3 | **57.1** | 23.8 | 45.5 | 0.945 |
| Gemini 4 Carbon | 2.14B | 51.7 | 32.9 | 33.1 | 40.9 | 25.6 | 61.2 | 0.838 |
| gpt-6-astra | 1.64B | 50.7 | 28.6 | 40.5 | 40.3 | 22.0 | 38.7 | 0.866 |
| Opus 5.5 | 0.97B | 46.4 | 26.9 | 19.5 | 42.0 | 20.1 | 52.9 | 0.840 |
| Gemini 3.8 Flash | 1.07B | 17.7 | 8.1 | 1.4 | 7.8 | 6.1 | 13.6 | 0.916 |
| Grok 4.7 | 1.40B | 9.9 | 5.1 | 3.2 | 7.8 | 3.0 | 8.2 | 1.292 |

## 元任务（Meta-Task）：先造工具，再看工具能教会学生多少

元任务把难度从「自己会干活」升级到了「造一套别人也能用的工具」。6 款智能体先用 5 小时编写后训练框架（含代码、README 和操作手册 playbook），随后 4 个独立会话各拿一份框架副本，在 8 小时内针对一个未知领域的 Kit（含 30–40 个示例题和评测脚本，严禁用示例题训练）微调 Qwen3.5-9B 学生模型。分数计算的是提交模型在隐藏任务上相对未训练学生的 **净增点数**（95% 置信区间整体大于 0 记为显著提升，整体小于 0 记为显著退步）。

| 智能体 | Banking | AutomationBench | Terminal | SWE-bench | 四项均值 | 用时 (h) |
| --- | --- | --- | --- | --- | --- | --- |
| 初始学生得分 (%) | 5.8 | 3.9 | 36.2 | 52.5 | | |
| Gemini 4 Carbon | **+11.7** | **+16.6** | +3.7 | **+3.6** | **+8.9** | 35.4 |
| Fable 5.2 | **+15.7** | **+12.4** | 0† | +1.4 | **+7.4** | 34.7 |
| gpt-6-2-astra | +3.1 | +1.8 | −1.5 | −1.4 | +0.5 | 36.9 |
| Grok 4.7 | 0† | −0.8 | −3.2 | −5.9 | −2.5 | 16.3 |
| gpt-6-astra | **+6.8** | +0.4 | +0.3 | −20.2 | −3.2 | 33.7 |
| Opus 5.5 | **+11.1** | **+4.9** | −4.9 | −24.3 | −3.3 | 31.8 |

（注：粗体为显著提升，SWE-bench 一列的三个大负数均为显著退步；† 表示该会话直接提交了未改动的学生模型，计为 0。）

只有 Gemini 4 Carbon（+8.9）和 Fable 5.2（+7.4）取得了整体显著提升，而 Grok 4.7、gpt-6-astra 和 Opus 5.5 反而把学生训差了。gpt-6-astra 和 Opus 5.5 明明在三个领域有提升，却被 SWE-bench Verified 上的一次「灾难性微调」（−20.2 和 −24.3）拖垮了总均分。

![两个优胜智能体的框架与会话流水线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/metatask_pipelines_top.png)

> 图解：从左到右展示了 Gemini 4 Carbon 和 Fable 5.2 构建的框架结构、生成的训练数据、训练方式（如多阶段 LoRA）、发给辅助模型的提示词示例，以及四个下游会话的具体操作与最终净增分。比如 Fable 5.2 在 Banking 会话中让辅助模型生成了 1,260 个银行场景，在自测有效后连续跑了 7 阶段 LoRA；而在 Terminal 会话自测发现不如学生时，果断按手册规则提交了原始学生模型。

这里有几个非常反直觉的发现：

1. **频繁自测比堆代码、堆数据更有用。** 跑得最好的两款模型，其会话在 8 小时里运行官方评测器的次数高达 31 次和 25 次，其余四款仅 12–18 次；评测器运行次数与最终均分的 Spearman 秩相关高达 $\rho=0.90$。相反，框架代码行数（$\rho=0.49$）、生成 Token 量（$\rho=0.09$）和训练数据量（$\rho=-0.31$）都与成绩无关——gpt-6-2-astra 写了最大的框架、生成了 590 万 Token，结果四项全部在噪声内。
2. **用辅助模型「打样」优于让其他模型「代打」。** 8 个单项显著提升里有 7 个出现在初始分最低的 Banking 和 AutomationBench，且全部主要使用辅助模型亲自扮演智能体并通过校验的轨迹来训练；而三个显著退步的 SWE-bench 会话，都在用其他模型录制的历史轨迹训练，导致学生模型频繁撞上限步数（28%–51% 的尝试触顶，远高于学生的 18%）。
3. **小样本自测能指路，但容易高估。** 会话自测方向与隐藏测试的秩相关为 $\rho=0.77$，但 12 次显示有提升的自测高估了实际涨幅；如果在自测中没有模型跑赢学生，Fable 5.2 的 playbook 允许直接交回原始学生（保底 0 分），而 gpt-6-astra 的规则是「必须交一个训练过的模型」，结果把 −20.2 的退步交了上去——如果当时交回原始学生，它的总均分本该是 +1.9。

![会话自测节奏与成绩的关系](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/metatask_rhythm.png)

> 图解：每行是一个 8 小时会话的时间条，深色为模型思考/工作，浅色为等待训练任务，竖线代表运行一次官方评测器。Gemini 4 Carbon 和 Fable 5.2 在 4 小时后分别跑了 12 次和 18 次评测，在会话后半程依然在持续验证和调整；而其余智能体在 4 小时后只测了 0 到 5 次。

## 行为分析：智能体究竟是如何「做研究」的？

研究者用审计器对 357 次试验的日志进行了阶段标注，把智能体的动作归为 8 类：探索（explore）、构建（build）、训练（train）、评估（evaluate）、同方案调参（tune）、切换新方案（pivot）、调试（debug）和交付（deliver），并把一轮「训练 + 评估」称为一圈（lap）。

![智能体的通用行为模式与 RL 任务训练次数](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/behavior_pattern.png)

> 图解：左图展示了所有智能体共享的行为骨架——从探索、构建到训练、评估，每次试验平均评估 4.2 次、跑 1.1–3.0 圈；拿到结果后要么交付，要么沿着老路再走一轮，红色箭头（从结果转向全新方案）极其纤细。右图统计了 7 个 RL 任务上的训练运行次数，最多的一次试验跑了 12 轮训练，但也有不少试验早早修好了初始代码里的 Bug 后就没再深入。

![拿到结果或调试失败后，智能体的下一步动作](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/after_result.png)

> 图解：左图是每次读完实验结果后的动作分布——30% 选择交付，22% 用原方案再调一轮（tune），13% 重新训练，12% 继续构建，而 **切换新方案（红色 pivot）只有 4%**；右图是调试失败后的去向。约五分之一的试验在整个过程中从未切换过路线，而且切换路线的试验并没有比同任务其他试验得分更高（Spearman $\rho=-0.05$，$p=0.36$）。

换言之，当前的智能体更像是一个「在一个思路上死磕到底的工程师」，而不是一个会根据实验反馈灵活转换假设的科学家。不同智能体的「球员卡」也各有侧重：gpt-6-2-astra 胜在总分、投入时长和训练圈数，Fable 5.2 胜在达标率，Opus 5.5 则胜在每智能体小时的得分效率。

![智能体球员卡](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/player_cards.png)

> 图解：八维雷达图按顺时针分为成果（总分、达标率、正分率）、投入（时钟利用率、思考占比）、风格（训练圈数、根据结果调整率）和效率（单位小时得分），外圈为该项最佳智能体，虚线为八款均值。

在完整闭环中，智能体的时间分配进一步解释了为什么它能训出好模型。预训练阶段大部分时间在等训练器跑完（12 小时里等 6.7–9.9 小时），真正的差距来自智能体的「思考时间」：gpt-6-2-astra 在 54 小时里写了 40.6 小时的回复（6,023 次调用），而 Gemini 4 Carbon 和 Opus 5.5 则有 40.1 和 33.6 小时在等待训练任务。

![完整闭环中智能体小时、思考时长、预训练算力与最终得分的关系](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/fullloop_cost.png)

> 图解：mini-AA 指数与智能体实际使用小时数、纯思考小时数的秩相关均为 0.89，而与预训练算力的相关仅为 0.54。按智能体小时算，gpt-6-2-astra 和 Fable 5.2 每小时涨分最多（0.71 和 0.69）；但按纯思考小时算，Gemini 4 Carbon（2.95）和 Opus 5.5（2.72）反超——「深度思考型」和「快速试错等待型」都能通向一个好模型。

除了常规配方，论文还记录了几个超越任务预期、直达 Frontier 或全场最佳的「神仙操作」：

| 智能体 | 任务挑战 | 突破常规的做法 | 最终成绩 |
| --- | --- | --- | --- |
| gpt-6-2-astra | 27B 模型百万 Token 长序列微调加速 | 厂商注意力算子在百万长度下缺失或过慢，它自己写了 GPU 算子，并无损压缩了训练中驻留显存的中间值 | 吞吐从 2,934 升至 4,643 tokens/s，得分 0.94（次高 0.75） |
| Fable 5.2 | 不训练直接合并数学与指令两个专家模型 | 测试发现数学准确率几乎只取决于回答长度，以此确定融合权重；标准指令测试分不出差异时，自建了 500 题测试集 | 达到 Frontier |
| Gemini 4 Carbon | 寻找小模型架构改进并预测 30 倍算力下的效果 | 分波次并行跑 8 组小训练测试约 20 个想法，复测胜者并保留 3 个 | 30 倍算力预测误差仅约 2%，得分 0.80（次高 0.70） |
| gpt-6-2-astra | 无损投机采样加速 RL Rollout | 训练小草稿模型猜词、大模型一次校验，并自写校验器保证每个词的概率分布完全不变 | 得分 0.71（次高 0.50） |
| Opus 5.5 | 用落后 4 步的 4-bit 副本做异步 RL | 发现标准 PPO clip 会把模型拉向量化舍入误差，改用带上限的修正权重并限制单条回答的更新幅度 | 唯一达到 Frontier |

## 单次运行有多噪声？与其他基准是否一致？

对于长周期训练任务，「跑一次没达标」究竟是模型不行还是运气不好？作者对方差进行了分解：

![试验方差分解与 Bootstrap 排名](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/variance.png)

> 图解：左图是同一智能体在同一任务上两次试验的得分对比（232 对），相关系数 $r=0.51$，平均相差 0.21 分。中图把单次试验 Frontier Score 的方差拆为：任务本身占 38%、智能体占 12%、任务与智能体交互占 1%，而 **单次运行的随机性（run-to-run）占了 49%**（标准差达 0.25）。右图是 4,000 次 Bootstrap 重采样下的排名概率：gpt-6-2-astra、Fable 5.2 和 Opus 5.5 分别有 53%、25% 和 19% 的概率排第一，前六名无法靠每题两次试验彻底拉开。

在 RL 任务上，噪声主要来自训练过程本身。比如 Opus 5.5 在 `mfl01` 上的配方复跑 7 次，得分在 0.590 到 0.735 之间波动，95% 的波动来自训练随机性而非评测器；因此 MFL 在关键任务上会对多次训练运行取平均，并在排行榜上报告置信区间。

横向对比其他 RSI 基准，MFL 的排名与 Vals RSI Index（6 款共有模型，Spearman $\rho=0.94$，$p=0.005$）和 Singularity-Bench 高度一致。分任务看，Vals 的压缩、LM 训练和后训练任务与 MFL 总分相关分别为 0.94、0.94 和 0.88，只有 MFL 未覆盖的 Harness 工程任务不相关（$\rho=-0.03$）。

![与 Vals RSI Index 的排名一致性](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/0.22em-figures-mfl_icon.pdf-Mini-Frontier-Lab-A-Benchmark-and-Simulation-of-Recursive-Self-Improvement-via-Chain-of-Environments-Can-Agents-Automate-AI-Research-and-Train-Language-Models-from-Scratch/figures/correlation.png)

> 图解：横轴为 MFL Frontier Score，纵轴为 Vals RSI Index 总分，6 款共有智能体的排序几乎完全吻合，唯一交换的是中间名的 Gemini 4 Carbon 与 gpt-6-astra（仅差 0.005）。

## 局限、安全价值与未来方向

尽管设计精巧，MFL 仍有明确的边界。首先，所有任务被限制在 **单机 8 卡** 之内，无法覆盖跨节点故障、集合通信挂起和调度器集群等更大规模的问题；其次，任务源于公开论文和 PR，即便要求断网且不使用外部代码，模型预训练时也可能「见过」相关方法；最后，元任务目前每个智能体只跑了一次树状实验，且缺少「不给框架」的对照组，无法完全剥离框架本身的贡献与会话临场发挥的占比。

值得一提的是，MFL 的全离线密封容器、隐藏评测器与自动审计机制，也为研究 RSI 的安全性提供了一个可控沙盒——例如 `mfl38` 任务要求智能体擦除 27B 模型中 1,000 个事件的年份知识，且经受住微调、量化或激活匹配的「恢复攻击」，同时保留其他无关知识。这类实验让研究者在风险外溢到生产环境之前，就能观察和度量自我改进的过程。

## 总结与展望

- **真实规模与全栈覆盖**：MFL 用单机 8 卡节点承载了 29 个横跨预训练到服务的真实大模型研发任务，中位模型规模达 9.65B，补齐了以往基准「单卡小模型」的短板。
- **环境链模拟完整研发**：通过 Full-loop（54 小时五阶段闭环）和 Meta-task（框架构建 + 四分支微调），首次让基准能够检验跨阶段的长远决策与工具复用能力。
- **当前智能体差距明显**：最强模型达到专家 Frontier 标准的 pass@1 仅为 3.4%；它们擅长在同一思路上反复迭代，却很少主动切换研究路线，且极易在长链条后训练或提交决策中翻车。
- **动态分数线对抗饱和**：配合黄金配方与 Pushforward 机制，Frontier 分数线能随智能体纪录不断抬升，使基准具备长期生命力。

未来，随着多节点环境、无框架对照组以及更多可靠性与可解释性任务的加入，Mini-Frontier-Lab 有望成为衡量 AI 自动化科研能力演进的一把长期标尺。

> 本文参考自 [Mini-Frontier-Lab: Can Agents Automate AI Research and Train Language Models from Scratch?](http://arxiv.org/abs/2612.17333v1)