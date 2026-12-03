# Freehand：只给 shell、记忆与仪表盘，11 项设置反超官方框架

当 Codex、Claude Code 这些"官方亲儿子"框架还背着几千词的提示词和二十多个内置工具时，一篇来自 Microsoft Research、西安交大、浙大和复旦的新工作提出了一个反直觉的主张：**主流 Agent 框架为模型预先做的每一个决定，对前沿模型来说都是负债**。他们的做法是把这一切删掉——只给模型一个 shell、一份可编辑的记忆和一个成本仪表盘，其余决策全部交还给模型。这个名叫 Freehand 的极简框架，在 5 个领域、3 个前沿模型家族共 11 个设置上**全部**击败各家第一方框架，平均高出 5.1 分、成本降低 49%，而且还是最快的那个。

## 背景：框架越堆越厚，决策越替越多

先搞清楚什么是 harness（Agent 框架）。一个 LLM Agent 本质上是"模型 + 框架"的组合：框架负责拼装上下文、调用模型、执行动作、回传观察结果。在这个循环周围，主流框架已经长得非常臃肿。

作者审计了 8 个广泛使用的框架（Codex、Gemini CLI、Claude Code、DeepSeek Harness、OpenCode、Pi、GitHub Copilot CLI、Aider），发现它们在三条轴线上替模型做了大量预设决策：

- **A1 行为指导**：提示词里写死工作流。比如 Gemini CLI 约 3900 词的提示词规定了"研究 → 策略 → 执行"生命周期；Codex 约 3300 词的提示词规定了优先用 `rg` 搜索、并行批量读取等规则；Claude Code 要求在编辑前必须先读文件，还会在执行中反复注入 `<system-reminder>` 提醒。
- **A2 专用工具接口**：不用通用 shell，而是把读文件、打补丁、搜索、抓网页都包装成几十个内置工具。Codex 暴露了 23 个可调用入口，静态前缀高达约 1.51 万 token；DeepSeek Harness 甚至内置 34 个工具。
- **A3 阈值式上下文管理**：对话历史只增不减，等上下文用到某个固定阈值（比如窗口的 90%）就自动压缩总结——至于何时压缩、压缩什么，模型说了不算。

这些预设不是错误。它们凝结了对"还做不到长程规划、造不出自己的工具、管不好上下文"的旧模型的经验，对弱模型确实是助力。作者给出一个关键的不等式视角：**只要预设拦下的错误多于它挡掉的正确调整，预设就是赚的**。但模型越来越会用任务过程中产生的证据（报错信息、测试结果、对运行时间的估计）之后，天平就翻转了——同样的工作流、工具集、压缩规则，开始覆盖掉模型的更好决策，还每一步都在收取 token 和轮次的开销。

论文里有个很形象的例子：一个固定 30 秒的命令超时，能在 Agent 卡在交互式提示符时救它一命，但在一个长优化任务上，它会把模型本打算跑几分钟的计算强行掐断。一次 Terminal-Bench 4 的运行中，这个超时让一次等待变成了 334 次轮询调用，成本超过"让模型自己设超时"的 10 倍。**预算没变，变的是"这条命令该跑多久"由谁决定**。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/The-Bitter-Lesson-Comes-to-Agent-Harnesses/figures/fig1_teaser.png)

> 图解：五个基准上的平均得分与单任务成本（对数坐标）。所有基线都落在以 Freehand 为角点的阴影区域内（更贵且更低分），Freehand 在全部 11 个设置中同时取得最高分与最低成本。

## 核心假设：拐杖如何变成笼子

论文把这个观察上升为一个假设：

> 对前沿模型而言，框架预先固化的决策——怎么对待任务、怎么行动、记什么——代价大于收益；把这些决策交还给模型，能同时提升性能并降低成本。

为什么恰好是这三个决策？因为 Agent 循环的每一轮都要回答三个问题：下一步做什么（策略）、怎么作用于环境、等多久（执行）、把哪些证据带进下一轮（记忆）。主流框架把这三个问题全部提前回答了，而 Freehand 要做的就是把它们还回去。

这里有一个很微妙的区分，也是全文的设计哲学：**归还决策权不等于删掉预设**。如果模型只拿到一个 shell，却仍然被固定超时、只增不减的历史、看不见自己花了多少钱的"黑盒"束缚，那它依然无法决定该等多久、该忘掉什么、这一步进展值不值得。把决策交还给模型，前提是**连杠杆一起交还**。

## Freehand 的设计：一行话讲完

Freehand 的全部设计可以浓缩成一句话：**给模型一个 shell、它自己的记忆、一个仪表盘——其余一切由模型决定**。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/The-Bitter-Lesson-Comes-to-Agent-Harnesses/figures/fig2_method.png)

> 图解：主流框架与 Freehand 的架构对比。主流框架用行为规则、运行时提醒、预设工具套件和阈值自动压缩把模型层层包裹；Freehand 只暴露一段约 200 词的运行时描述、单一的 `bash` 接口和运行时上下文自管理能力。

三个组件各自对应一条轴线的归还：

**一个 shell，时间由模型掌控（A2）**。不做工具词汇表的封装，模型拿到的只是一个图灵完备的执行原语——`bash(command, timeout_s?)`。模型可以用它早已熟练的语言自己写脚本、调用系统工具和软件库，自己设定每条命令的超时：长计算就等它跑完，而不是反复轮询。

**记忆即文件（A3）**。对话历史以 `transcript.json` 的形式存在于环境里，采用服务商原生消息格式，模型可以像操作普通文件一样剪枝陈旧日志、压缩已完成的子任务、把结果 checkpoint 到磁盘。因为格式是原生的，模型甚至可以用 base64 把截图编码后插入自己的上下文里"看一眼"，看完再删掉——**不需要任何视觉工具就获得了视觉能力**。

**仪表盘代替规则（A1/A3）**。每轮结束后，框架追加一行状态：轮次、当前上下文大小、累计 token 与成本、已用时间。它告诉模型"你现在在哪"，但绝不说"你该怎么做"。提示词本身只有约 200 词，只描述运行时怎么工作，不规定任何工作流，也不注入任何运行时提醒。

这个设计的聪明之处在于：**一个通用机制替代了一串专用机制**——文件工具、图片查看器、压缩器、记忆接口、GUI 工具包全部不需要了，同一个框架不加任何领域特定工具就能跑终端、科学计算、知识工作、GUI 和工作流五类任务。

## 实验：11 个设置全面获胜

### 实验设置

作者在 5 个跨领域基准、3 个前沿模型家族上评测（均为 `high` 推理档位）：Terminal-Bench 4（63 个系统/安全任务）、Terminal-Bench Science（70 个科学计算任务）、Agents' Last Exam（ALE，105 个研究/工程任务）、OSWorld 2.1（108 个 Ubuntu GUI 任务）、AutomationBench（600 个企业工作流任务）。模型为 GPT-6-astra、Claude Opus 5.5，外加 Gemini 4 Carbon 跑 Terminal-Bench 4，共 11 个模型-基准设置。每个设置都与各家第一方框架（Codex / Claude Code / Gemini CLI）以及 OpenCode、Pi、DeepSeek Harness 对比，所有框架锁死版本、跑在相同容器和官方验证器里。

### 主结果

| Benchmark | Model | Harness | Score (%) ↑ | Cost ($) ↓ | Time (min) ↓ |
|---|---|---|---|---|---|
| Terminal-Bench 4 | GPT-6-astra | Codex | 54.6 | 5.88 | 19.0 |
| | | Pi | 51.1 | 3.89 | 19.6 |
| | | DeepSeek Harness | 51.1 | 16.24 | 33.2 |
| | | **Freehand** | **57.1** | **3.12** | **18.7** |
| | Claude Opus 5.5 | Claude Code | 54.9 | 4.91 | 43.6 |
| | | Pi | 57.1 | 5.23 | 47.4 |
| | | DeepSeek Harness | 57.5 | 4.10 | **35.3** |
| | | **Freehand** | **61.9** | **3.38** | 39.3 |
| | Gemini 4 Carbon | Gemini CLI | 49.5 | 13.72 | 108.1 |
| | | **Freehand** | **57.1** | **8.76** | **107.9** |
| TB-Science | GPT-6-astra | Codex | 58.1 | 12.99 | **35.3** |
| | | Pi | 62.9 | 8.96 | 47.4 |
| | | DeepSeek Harness | 52.9 | 56.56 | 68.2 |
| | | **Freehand** | **63.8** | **7.71** | 58.9 |
| | Claude Opus 5.5 | Claude Code | 54.3 | 12.86 | 132.9 |
| | | DeepSeek Harness | 49.5 | 12.23 | **110.3** |
| | | **Freehand** | **55.2** | **8.16** | 129.7 |
| Agents' Last Exam | GPT-6-astra | Codex | 63.6 | 4.45 | **13.4** |
| | | Pi | 66.5 | 2.62 | 14.8 |
| | | **Freehand** | **67.5** | **1.92** | 14.3 |
| | Claude Opus 5.5 | Claude Code | 62.2 | 2.29 | 31.2 |
| | | **Freehand** | **66.5** | **1.16** | **25.6** |
| OSWorld 2.1 | GPT-6-astra | Codex | 68.3 | 14.94 | 23.2 |
| | | Pi | 72.0 | 8.17 | 20.1 |
| | | **Freehand** | **76.2** | **3.96** | **12.0** |
| | Claude Opus 5.5 | Claude Code | 74.9 | 7.49 | 28.2 |
| | | DeepSeek Harness | 77.8 | 7.52 | 26.0 |
| | | **Freehand** | **80.1** | **2.09** | **15.5** |
| AutomationBench | GPT-6-astra | Codex | 44.8 | 0.89 | 2.2 |
| | | Pi | 47.8 | 0.59 | **2.0** |
| | | **Freehand** | **49.5** | **0.56** | **2.0** |
| | Claude Opus 5.5 | Claude Code | 47.9 | 0.27 | 1.0 |
| | | Pi | 53.3 | 0.20 | **0.9** |
| | | **Freehand** | **54.4** | **0.19** | **0.9** |

（各设置下 OpenCode 等完整数字见原文 Table 2；上表保留各设置最强基线与 Freehand 的对比。）

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/The-Bitter-Lesson-Comes-to-Agent-Harnesses/figures/fig_means.png)

> 图解：十个 GPT-6-astra 与 Claude Opus 5.5 设置上的平均分、单任务成本与归一化净运行时间。Freehand 得分 63.2%（第一方框架 58.4%），单任务成本 \$3.23（第一方 \$6.70），平均运行 31.7 分钟，三个维度同时领先。

几个值得单独拎出来的数字：

- 相对第一方框架，Freehand 平均高出**+5.1 分**（最高 OSWorld 2.1 Astra +7.9 分），平均单任务成本**降低 49%**（\$3.73 vs. \$7.34），降幅区间 30%–74%。
- 在 GUI 任务 OSWorld 2.1 上，Freehand **不带任何 GUI 工具**，只用 bash 就击败了两家配备官方 GUI MCP 工具栈的对手：Astra 上 76.2%（\$3.96、12.0 分钟）vs. Codex 68.3%（\$14.94、23.2 分钟），成本约是第一方的四分之一。
- 即使在同机、同 API、同时间窗口的受控 5 路锁步复跑中（不做任何事后校准），其余每个框架也都比 Freehand 慢 17%–62%。
- 任务级配对置换检验与双层聚类 bootstrap 确认，所有聚合上的分数与成本优势均在 $p < 0.001$ 水平显著。

## 消融：钱和分分别从哪里省出来

解决了"是否有效"之后，下一个问题是"为什么有效"。作者在 ALE 和 Terminal-Bench 4 上（GPT-6-astra），在 Freehand 同一个循环内部做受控消融，排除了运行器差异的干扰。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/The-Bitter-Lesson-Comes-to-Agent-Harnesses/figures/fig2_ablation.png)

> 图解：受控因子消融。（a）ALE 与（b）Terminal-Bench 4 上，移除上下文自管理只抬高成本而分数不变；恢复 Codex 的提示词与专用工具则分数下降且成本暴涨。

- **去掉上下文自管理**（改用 90% 阈值自动压缩）：ALE 上分数统计不变（67.7% vs. 67.5%），成本却升高 19%；TB4 上同样分数不变、成本升高 7%。说明长程任务上自管理主要是**省钱**的。
- **换回 Codex 的提示词 + 工具**（保留 Freehand 循环与上下文自管理）：ALE 分数掉 3.8 分、成本 +68%；TB4 分数掉 2.5 分、成本 +53%。**规定式提示词和专用工具是分数损失与成本膨胀的首要来源**。
- **mini-swe-agent**（同样只给 bash，但写死六步 SWE 检查清单和 30 秒超时）：落后 Freehand 3.5 分、成本高 35%、跨轮波动接近两倍。这直接证明：**收益不来自"简单"，而来自"把控制权交出去"**。

成本端的具体账目也很有意思：去掉几十个工具和 MCP schema 后，每轮携带的静态前缀从约 5.2K–15.1K token 降到约 0.35K（减 93%–98%）；更重要的是累计输入 token 在 11 个设置上下降 44%–91%——比如 OSWorld 2.1 Astra 从 12.66M 降到 1.11M。任务驱动的推进方式让模型不再为"满足外部流程"浪费轮次。

### 拐杖变笼子：随模型规模反转

论文的核心预测是：同一套预设的净效应会随模型变强而从正转负。作者在 Terminal-Bench 4 上直接验证——

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/The-Bitter-Lesson-Comes-to-Agent-Harnesses/figures/fig_scale.png)

> 图解：Terminal-Bench 4 上的"拐杖变笼子"。左侧三个较低档模型（GPT-6 Sol、Claude Sonnet 5.5、DeepSeek V4.1 Flash）上，各自的第一方框架领先 Freehand 5.1–6.7 分；右侧三个前沿模型上顺序完全反转，Freehand 领先 2.5–7.6 分。

最能说明问题的是 DeepSeek Harness：同一个 `0.2.2rc2` 版本，在 DeepSeek V4.1 Flash 上帮忙 +5.1 分，换到 GPT-6-astra 和 Claude Opus 5.5 上反而落后 6.0 分和 4.4 分——**反转反映的是模型能力，而不是框架实现的好坏**。作者还用差分中的差分（DiD）交互检验正式确认了这种反转：Claude 家族（Sonnet 5.5 → Opus 5.5）净反转 +13.7 分（$p < 0.001$），两家族合并净反转 +11.0 分（$p < 0.001$）。

## 行为层面：模型拿回决策后做了什么

请求级日志揭示了三个行为转变，解释了"为什么分更高、钱更少"同时成立：

1. **任务定制的程序化执行**。在 ALE（Astra）上，Freehand 85.1% 的调用是执行多阶段流水线或自写 Python 脚本，Codex 只有 51.5%。
2. **轮询与提醒循环消失**。Codex 在 ALE 上平均每任务发起 11.6 次 `write_stdin` PTY 轮询，Freehand 是**0**；Claude Code 每个任务注入 38–199 条运行时提醒，在命令数相当时轮次几乎翻倍。
3. **随任务长度自适应的记忆整理**。上下文编辑比例从 AutomationBench 的 0.2%（短任务，模型 99.8% 的任务完全不动历史，零管理开销）平滑上升到 TB-Science 的 58.6%–64.3%；在 GUI 任务 OSWorld 2.1 上达到 77.8%–91.7%——模型还通过往 `transcript.json` 里插入和修剪截图来"看"屏幕。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/The-Bitter-Lesson-Comes-to-Agent-Harnesses/figures/fig4_dynamics.png)

> 图解：（a）Freehand 任务中调用 `transcript.json` 编辑的比例随任务时长单调上升，无需任何"何时剪枝"的提示词规则；（b）TB-Science 同一任务上的逐轮上下文轨迹：Codex 单调爬升到 241.6K token，Freehand 在子任务边界做六次"锯齿形"重置，峰值仅 48.7K。

最后一个例子很能说明问题：在 `microarch-modeling` 任务上，GPT-6-astra 把臃肿的模拟器输出修剪掉、把代理模型进度 checkpoint 到磁盘，峰值上下文压低 5 倍，104 轮跑完花 \$8.60；Codex 不加压缩地爬到 241.6K，114 轮花 \$25.13——**成本相差 66%**。

## 案例研究：三种预设各自怎么坑模型

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/The-Bitter-Lesson-Comes-to-Agent-Harnesses/figures/fig5_cases.png)

> 图解：三类预设瓶颈的轨迹案例。（a、b）专用工具：Codex 每个动作、每次截屏都要单独一次工具调用，Freehand 把它们批进模型自写的脚本并顺手清掉旧截图；OpenCode 的 `read` 工具把整份 PDF 塞进上下文后每次调用都要重复付费，Freehand 直接 grep 转换后的文本。（c）固定限制：硬编码 30 秒超时迫使 mini-swe-agent 轮询 334 步，Freehand 自己设超时。（d）重提示词：仅换入 Codex 的提示词就在良性任务上触发错误拒答。

- **专用工具把模型锚定在受限的动作与观察空间里**。OSWorld 2.1 上，20 多个桌面工具把 Codex 拖进几百轮"截屏-点击"循环（任务 029：202 轮、\$19.53、得分 0.00）；Freehand 只靠 bash 写脚本配合裁剪后的视觉检查，25 轮、\$2.00 拿到 0.96。另一个极端案例：OpenCode 的 `read` 工具把一份 78 页财报整个读进上下文，后续几十次调用都在为这份 token 负载反复付费（44 次调用、9.09M 输入 token、\$13.09）；Freehand 用 `pdftotext` 批量转文本再 `grep` 目标片段，27 次调用、1.16M token、\$2.66 拿到同等分数。
- **归还控制权，而不只是"做得简单"**。mini-swe-agent 的 30 秒超时打断了 60%（38/63）的 TB4 任务；在 `ctr-optimization` 上，Freehand 单次调用最长等 24 分钟、42 次调用 \$2.28 完成，mini-swe-agent 轮询 334 次、403 次调用 \$70.77 才完成——5 轮平均 \$45.99 vs. \$3.92，**12 倍成本差距**。
- **重提示词诱导错误拒答与过度依赖用户**。良性结构生物学任务 `zdock` 上，Codex 3 轮全部在第 1 轮拒答（0 分），Freehand 3 轮全过；单变量消融证实原因——保持 Freehand 接口不变、只换入 Codex 的系统提示词，10/10 次运行全部在第 1 轮拒答。类似地，论文链接返回 HTTP 403 时，Codex 3/3 次停下来向用户要 PDF，Freehand 自主转向 SEC 文件和 Kenneth French 数据库重建全部五因子序列（3/3 通过，均分 0.96）。

## 与相关工作的关系

这条"给模型更多外部控制"的路线一直是主流：SWE-agent 的专用 Agent-计算机接口、OpenHands 的多工具平台、Meta-Harness/AHE 的自动框架演化等，审计也显示生产级编程 Agent 的隐藏指令栈在版本迭代中不断膨胀。也有工作认为强外部控制在长程任务上不可替代、框架选择甚至能反转模型排名。

本文的贡献恰恰在于挑战这个结论：那些"外部控制必不可少"的发现，其评测对象多是弱模型——在弱模型上，预设确实还是拐杖。而对前沿推理模型，把策略、执行、记忆三层决策同时交还，性能不降反升。与"在现有框架间做选型"或"自动化演化更重的框架"不同，Freehand 主张的是范式层面的转向：**框架设计应从"补偿模型的缺陷"转向"释放模型原生的能动性"**。

## 总结与展望

- **核心论点**：框架的每个预设都是"在模型见到任务之前替它做的决定"；对弱模型是拐杖，对前沿模型是笼子——这正是 Bitter Lesson 在 Agent 框架上的重演。
- **Freehand 一句话设计**：给模型一个 shell（自设超时的 `bash`）、它自己的记忆（可编辑的原生格式 `transcript.json`）、一个仪表盘（每轮一行成本/上下文反馈），其余全交给模型。
- **结果**：5 领域 × 3 前沿模型家族共 11 个设置全部击败第一方框架，平均 +5.1 分、成本 -49%、速度最快（受控复跑中其余框架慢 17%–62%），且统计上高度显著。
- **机制**：消融证明分数收益主要来自移除规定式工作流与工具（静态前缀从 ~15.1K 降到 ~0.35K token，累计输入降 44%–91%），成本进一步收益来自长程任务上的上下文自管理；弱模型上顺序完全反转，确认"拐杖变笼子"。
- **边界**：模型越强收益越大，但"多强的模型才需要多轻的框架"这条交叉曲线尚未刻画。

展望上，作者指出几个方向：绘制模型规模、推理预算、任务时长与预设收益之间的交叉点；用 shell + 可编辑记忆 + 仪表盘直接做后训练可能进一步放大收益；同一原则可推广到多智能体分工与显式预算分配；而由于 Freehand 把边界交给环境而非提示词规则，它与操作系统级沙箱和权限系统天然互补，是通往"既能干又安全"的 Agent 的一条有前景的路径。

> 本文参考自 [Freehand: The Bitter Lesson Comes to Agent Harnesses](http://arxiv.org/abs/2612.02442v1)