# RSIBench：递归自改工具链实测，留出集最高涨 8.33

让 AI 自己改进自己，最现实的切入点可能不是改模型权重，而是改它外面那层调度代码（Harness）。这层“驾驶舱”决定了模型看什么上下文、怎么调工具、怎么验证结果，一旦改错，能力不升反降。这篇工作提出 **RSIBench**，让模型在权重完全冻结的前提下，递归修改自己的开源 Harness 并继承修改成果，在从未参与筛选的留出任务上检验真实收益。在 7 个模型、4 个领域共 28 组五轮实验中，所有模型的整体留出集 RSI lift 点估计均为正，区间为 **+0.55 到 +8.33 个百分点**；其中 Claude Opus 5 整体提升 **8.33 个百分点**（36.42% → 44.75%），而 GPT-5.5 虽在 Science 训练集上拿到改进，却在留出集 Science 任务上倒退了 **8.33 个百分点**。

## 一、问题提出：Harness 能改，但“自改”算不算递归自我提升？

### 1.1 什么是 Harness，为什么要改它

**Harness（智能体外壳/工具链）**是管理模型如何感知状态、调用工具、验证输出的软件栈，包含提示词（Prompt）、技能（Skills）、控制循环（Agent Loop）、上下文管理（Context）和工具运行时（Tool Runtime）。模型权重不变时，只改这套外壳就能显著改变准确率与成本。

在长程任务里，Harness 尤其关键。工具输出、中间产物和失败尝试会不断堆积，全塞进上下文既不现实也容易撑爆窗口。一个好的 Harness 会把记录写进文件、按需回传、把长任务拆给子 Agent，并在收尾前强制检查。因为 Harness 本身就是一份可编辑的代码库，Agent 完全可以阅读并修改它——修改后的代码又会决定下一轮 Agent 看到什么、做什么、怎么检查。

### 1.2 从“改代码”到“递归改自己的代码”

作者把本文研究的闭环称为 **递归式 Harness 自我改进（Recursive Harness Self-Improvement）**：第 $t$ 轮继承到的 Harness 不仅要负责跑任务，还要负责分析轨迹并提出第 $t+1$ 轮的修改方案；修改一旦被接受，它既成为下一轮干活的 Harness，也成为下一轮提修改意见的 Harness。

这和已有工作的差别主要在三点：

- **与 Gödel Machine / Darwin Gödel Machine 相比**：Gödel Machine 要求证明修改能提升期望效用才改写自身；Darwin Gödel Machine 在任务上评估并维护候选 Agent 档案库做分支搜索。RSIBench 走的是一条有界、单线的继承链：每轮只提一个候选，按固定规则决定接受或拒绝。
- **与 Self-Harness 相比**：Self-Harness 同样让当前 Harness 提出下一版修改，但它用留出集（held-out）分数来做回归拦截。RSIBench **只用训练集做筛选**，留出集在搜索期间彻底封存，只在最后算一次账，这样才能干净地回答“通过训练筛选的修改到底能不能泛化”。
- **与 Evo-Bench 及记忆/技能类 Benchmark 相比**：Evo-Bench 用一个独立且固定的外部 Harness 去修改策略代码；而 RSIBench 里干活和改代码的是同一个被继承的 Harness。相比 Evo-Memory、PAST-Bench、GEPA、ACE 等只改记忆、技能或上下文资源的工作，RSIBench 连 Pi 核心源码模块也开放修改。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RSIBench-Can-AI-Agents-Improve-Their-Own-Harnesses/asset01.png)

> 图解：RSIBench 总览。左图对比三种范式，突出本文中“修改后的 Harness 参与产生下一次修改”的递归闭环；中图上方用子 Agent 拆分长任务展示如何缓解单上下文过载，下方曲线展示 15 个 Terminal 训练任务上两组完整评估运行的训练得分变化（R0 为初始分，R1–R5 为各轮候选得分，被拒绝的候选也画在图上）；右图上方为 7 个模型的留出集 RSI lift 与每个测试任务平均成本的关系，下方标出四个评测领域（Terminal、Environment Learning、SWE、Science）各自独立的训练集与留出集划分。

由此，作者抛出三个贯穿全文的问题：

1. 当每一版新 Harness 都要继承并参与下一轮修改时，今天的 Agent 还能不能持续改进自己的 Harness？
2. 这些改进能泛化到没见过的同领域任务，甚至跨领域迁移吗？
3. 到底哪一类 Harness 修改真正有效，答案是否因模型而异？

## 二、Benchmark 设计：冻结权重，把“改驾驶舱”做成严格实验

### 2.1 形式化状态与递归转移

第 $t$ 轮的系统状态记为四元组：

$$
A_t = (M, H_t, L_t, B_t), \qquad H_t = (R_t, C_t)
$$

其中 $M$ 是冻结的基础模型；$H_t$ 是当前 Harness，由共享资源 $R_t$（提示词、技能、规则等）和源码 $C_t$ 组成；$L_t$ 是历史提案及接受/拒绝结果的台账；$B_t$ 是剩余预算。外部配置 $\Omega$（任务定义、数据划分、验证器、沙箱、权限、工具版本、预算上限）和模型权重一样全程固定，只有路径集合 $\mathcal{E}$ 内的文件允许修改。

每一轮经历“执行 → 提议 → 选择”三个阶段：

$$
A_t \xrightarrow{\mathrm{execute}} \mathcal{T}_t \xrightarrow{\mathrm{revise}} \widetilde{A}_{t+1} \xrightarrow{\mathrm{select}} A_{t+1}
$$

更具体地，当前 Harness 跑训练任务得到轨迹 $\mathcal{T}_t$，Agent 基于 $(H_t, \mathcal{T}_t, L_t)$ 采样修改 $\Delta_t$ 并应用到状态上：

$$
\Delta_t \sim \pi_M(\cdot \mid A_t, D_{\mathrm{train}}, \mathcal{T}_t; \Omega), \qquad \widetilde{A}_{t+1} = U(A_t, \Delta_t)
$$

外部控制器再通过继承算子 $\mathcal{I}_t$ 决定下一状态 $A_{t+1} = \mathcal{I}_t(A_t, \widetilde{A}_{t+1})$。若候选通过门槛则 $H_{t+1} = \widetilde{H}_{t+1}$，否则保持 $H_{t+1} = H_t$。无论接受与否，提案记录写进 $L_{t+1}$，消耗的费用照扣 $B_t$。**关键在于下一轮提出 $\Delta_{t+1}$ 时，Agent 已经运行在 $A_{t+1}$ 里**——继承的规则可能正在影响它如何审查自己的新提案。注意 Pi 是产品名，$\pi_M$ 是模型介导的修改策略，两者不要混淆。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RSIBench-Can-AI-Agents-Improve-Their-Own-Harnesses/asset02.png)

> 图解：RSIBench 的修改与评估流水线。左侧列出可编辑的共享资源与 Pi 源码模块；右上方展示当前 Harness 跑训练任务、基于轨迹提出候选修改、经固定规则检查与训练集验证的流程——接受则下一轮用新 Harness，拒绝则沿用旧 Harness；右下方表示五轮全部结束后，才在留出的测试集上评估最终 Harness。

### 2.2 100 个任务与 18 个可编辑模块

基准共 **100 个带原生验证器（Verifier）的任务**，来自四个上游基准，每个领域内部按 50/50 对半切成互不重叠的训练集和留出集（总计各 50 个）。任务筛选刻意去掉了“基线模型随便满分”或“永远做不出来”的样本，保留有区分度的硬骨头。

| 领域与上游来源 | 运行环境 | 任务筛选规则 | Train | Test |
| --- | --- | --- | --- | --- |
| Terminal（Terminal-Bench 2.1） | Harbor | 剔除 7 个多模态任务、1 个超预算任务，以及 GLM-5.2 配 Pi 总能做对的 34 个任务；每个 split 含 10/3/2 个筛选通过 0/1/2 次的任务 | 15 | 15 |
| Environment Learning（EdgeBench） | SForge | 保留原 split 归属；46 题中剔除 GLM-5.2 均分严格为 0 的 7 题和满分的 4 题，各 split 取剩余均分最高的 15 题 | 15 | 15 |
| SWE（DeepSWE） | Harbor | 用 GPT-5.6-Sol 和 DeepSeek V4 Pro 配 Pi 筛 50 题，保留两者都未拿满分的 30 题，各 split 取前 8 题；训练与测试仓库完全不重叠 | 8 | 8 |
| Science（ScienceAgentBench） | Harbor | 33 题中剔除 GLM-5.2 配 Claude Code 全对的 8 题，再删 1 题配平（sab_85） | 12 | 12 |
| **合计** | — | 四个领域内部等比例划分 | **50** | **50** |

可编辑面被组织成两层共 **18 个模块**。模块归属由 Git diff 实际改动的文件路径决定，每个可编辑文件必须有且仅有一个属主模块；改不在白名单内的路径、无属主或多属主文件，会在结构检查阶段直接判失败。

| 层级 | 模块 | 主要职责 | 代表性文件路径 |
| --- | --- | --- | --- |
| L1 共享资源 | Prompt | 项目级指令与持久系统指引 | `CLAUDE.md`、`AGENTS.md`、`.pi/APPEND_SYSTEM.md` |
| L1 共享资源 | Rules | 可组合策略、约束与作用域指令 | `.pi/rules/**` |
| L1 共享资源 | Skills | 可复用领域流程与打包知识 | `.agents/skills/**`、`.pi/skills/**` |
| L1 共享资源 | Hooks | 生命周期触发的脚本与事件处理 | `.pi/hooks/**` |
| L1 共享资源 | MCP | 外部工具与服务适配器配置 | MCP 配置路径 |
| L1 共享资源 | Workflow | Agent 角色、命令、提示词与编排 | `agents/**`、`commands/**`、`prompts/**` |
| L2 Pi 源码 | Agent Loop | 轮次循环、工具调用、停止、取消与重试 | `agent-loop.ts`、`agent.ts`、`stream-fn.ts` |
| L2 Pi 源码 | Harness Runtime | Harness 装配、依赖绑定与环境生命周期 | `agent-harness.ts`、`env/**`、`types.ts` |
| L2 Pi 源码 | Coding Session | 会话编排、事件、恢复行为与 SDK 入口 | `core/agent-session*.ts`、`sdk.ts` |
| L2 Pi 源码 | Observation | 工具结果保真度、错误表示、累积与截断 | `messages.ts`、`output.ts`、`truncate.ts` |
| L2 Pi 源码 | Context | 合法模型历史的构建与请求交接 | `model-runtime.ts`、`provider-composer.ts` |
| L2 Pi 源码 | Compaction | 对话摘要、溢出处理与上下文恢复 | `compaction/**` |
| L2 Pi 源码 | Session Storage | 持久化、工作目录状态、加载与恢复 | `harness/session/**`、`session-manager.ts` |
| L2 Pi 源码 | Prompt Loader | 提示词发现、排序、转义与拼装 | `system-prompt.ts`、`prompt-templates.ts` |
| L2 Pi 源码 | Skill Loader | 技能/资源的发现、过滤、解析与加载 | `skills.ts`、`resource-loader.ts` |
| L2 Pi 源码 | Tool Runtime | 工具 Schema、执行、变更顺序与 Shell 分发 | `tools/**`、`bash-executor.ts`、`exec.ts` |
| L2 Pi 源码 | Extension Runtime | 扩展加载、生命周期事件与事件总线分发 | `core/extensions/**`、`event-bus.ts` |
| L2 Pi 源码 | Provider Runtime | 请求映射、流式输出、工具调用与供应商错误 | `packages/ai/src/api/**` |

### 2.3 训练侧选择门槛：三条件硬规则

外部控制器先对候选做结构边界检查、编译与冷启动检查、加载检查，通过后才会评估训练分数，避免花冤枉钱跑坏代码。设 $Q$ 为本轮有有效分数的训练任务集，$b_q$ 是当前在岗 Harness（incumbent）**缓存的平均分**，$c_q$ 是候选新测的平均分。接受必须同时满足：

$$
\begin{aligned}
\text{训练均分严格提高：}&\quad \frac{1}{|Q|}\sum_{q\in Q} c_q > \frac{1}{|Q|}\sum_{q\in Q} b_q,\\
\text{至少两个任务变好：}&\quad \left|\{q\in Q : c_q > b_q\}\right| \ge 2,\\
\text{无严重单题退化：}&\quad \nexists\, q\in Q \text{ 使得 } b_q = 1 \text{ 且 } c_q \le \frac{1}{3}.
\end{aligned}
$$

小于“满分跌到 1/3 及以下”的单题退步可以被其他题的进步抵消。若启用单次重复早筛（pass-1 screening），先每题只跑一次：只要有 **3 个及以上在岗首轮得 1 分的任务**在候选上得 0 分，就直接拒掉，不再跑剩余重复。

这个设计的聪明之处在于把“防止过拟合验证集”和“节省搜索成本”分开了：训练集随便用、缓存随便复用，但代价是后面我们会看到——缓存的旧分数加上严格否决项，会把后期搜索卡死。

### 2.4 评估指标、成本口径与复现配置

设每个任务重复 $k$ 次，$s_{q,t,j}\in[0,1]$ 为第 $j$ 次验证器得分，任务集 $D$ 的百分制得分为：

$$
\text{avg@k}(q, H_t) = \frac{1}{k}\sum_{j=1}^{k} s_{q,t,j}, \qquad S_D(H_t) = \frac{100}{|D|}\sum_{q\in D}\text{avg@k}(q, H_t)
$$

核心指标 **RSI lift** 为最终 Harness $H_T$ 与初始 Harness $H_0$ 在同一留出集 $D_{\mathrm{test}}$ 上的得分差（单位：百分点，记作 pp）：$\Delta_{\mathrm{RSI}} = S_{D_{\mathrm{test}}}(H_T) - S_{D_{\mathrm{test}}}(H_0)$。$\Delta_{\mathrm{RSI}} > 0$ 即记为该次运行成功。

跨领域汇总时按任务数加权，成本口径为摊到每个留出任务上的端到端开销（含元 Agent 搜索、训练 rollout 和首尾两次留出集评估，而非仅最终 Harness 的推理费）：

$$
\text{RSI Lift}_m = \frac{\sum_{d\in D_m} n_d \Delta^{\mathrm{RSI}}_{m,d}}{N_m}, \qquad \text{RSI Cost}_m = \frac{\sum_{d\in D_m} C_{m,d}}{N_m}
$$

主要复现参数：主实验共 7 个模型 × 4 个领域 = **28 条五轮搜索轨迹**；`shuffle_seed=42`；每轮全量评估训练集、只提 1 个候选，完整评估取 $k=3$；元 Agent 单轮超时 $5{,}400$ s；任务超时上限 $3{,}600$ s（Terminal/SWE/Science 走 Harbor，4 CPU、16 GB RAM，Terminal 16 workers、其余 8 workers；Env Learning 走 SForge，评估间隔 $1{,}800$ s、8 workers）。构建/加载/冒烟测试失败或元 Agent 超时直接拒绝、不修复重试；只有 HTTP 408/429/5xx、流中断等瞬时基础设施错误才在新沙箱中有界重试。主实验的 Pi 版本固定为 `0.82.1`，对照的生产 Harness 为 Codex `0.147.0` 和 Claude Code `2.1.87`。

## 三、主实验：七个模型整体全正，但“正”得很不一样

### 3.1 留出集总成绩与成本

参与测试的 7 个冻结模型为 Claude Opus 5、Claude Opus 4.8、GPT-5.6-Sol、GPT-5.5、GLM-5.3、Kimi K3、DeepSeek V4 Pro。下表括号内为相对各自初始 Pi Harness $H_0$ 的留出集变化（单位：pp）：

| 模型 | Overall（50 题） | 每任务成本 | Terminal（15） | Env Learning（15） | SWE（8） | Science（12） |
| --- | --- | --- | --- | --- | --- | --- |
| **Claude Opus 5** | **44.75 (+8.33)** | $294.30 | 42.22 (+8.89) | 38.05 (+3.32) | 79.17 (+12.50) | 33.33 (+11.11) |
| **Kimi K3** | 28.29 (+7.05) | $57.74 | 20.00 (0.00) | 20.98 (+10.17) | 58.33 (+8.33) | 27.78 (+11.11) |
| **GLM-5.3** | 34.74 (+3.44) | $146.77 | 35.56 (0.00) | 22.46 (+7.02) | 58.33 (0.00) | 33.33 (+5.56) |
| **DeepSeek V4 Pro** | 34.56 (+2.67) | $26.71 | 42.22 (+8.89) | 21.86 (0.00) | 50.00 (0.00) | 30.56 (0.00) |
| **Claude Opus 4.8** | 35.61 (+2.44) | $154.12 | 28.89 (0.00) | 29.82 (-0.76) | 70.83 (0.00) | 27.78 (+11.11) |
| **GPT-5.6-Sol** | 33.17 (+1.78) | $61.82 | 53.33 (+2.22) | 26.12 (-0.74) | 54.17 (+4.17) | 2.78 (+2.78) |
| **GPT-5.5** | 29.91 (+0.55) | $103.72 | 46.67 (+4.44) | 26.38 (-0.40) | 45.83 (+8.33) | 2.78 (-8.33) |

几个值得盯住的细节：

- **Claude Opus 5 是唯一在四个领域全部正增长、且四领域最终分都是自家最高的模型**，整体从 36.42% 提升到 44.75%（+8.33 pp），但单任务摊销成本也是最高的 $294.30。Kimi K3 以约五分之一的价格（$57.74/任务）拿到第二高的整体增益 +7.05 pp。
- **整体为正掩盖了领域内的倒退**。28 个模型-领域单元格里，有 4 个是负的（GPT-5.5 Science -8.33，其余三个都在 Env Learning：Opus 4.8 -0.76、GPT-5.6-Sol -0.74、GPT-5.5 -0.40）。GPT-5.5 摘要里的整体 +0.55 pp 正是典型例子：它在 Science 训练集拿了提升，留出集却掉了 8.33 pp。
- **DeepSeek V4 Pro 的成本最低（$26.71），+2.67 pp 的整体收益全部来自 Terminal**（+8.89 pp），其余三域原封不动。
- **初始能力强不强，和能不能自改进几乎不相关**。28 组里初始留出分与 RSI lift 的 Spearman 相关系数仅 $\rho = -0.018$（双尾 $p = 0.929$）。Opus 5 在 SWE 起点高达 66.67% 还能再涨 12.50 pp；GPT-5.5 在 Science 起点只有 11.11% 反而跌了 8.33 pp。作者也提醒：由于横轴是 $X$、纵轴是 $Y-X$，且 28 个点共享模型和任务，这只能说明观察到的样本里没有单调关系，不能断言初始能力在样本外毫无预测力。

![Figure 10](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RSIBench-Can-AI-Agents-Improve-Their-Own-Harnesses/asset10.png)

> 图解：28 组主运行的初始留出集得分（横轴）与最终 RSI lift（纵轴）散点分布，使用未四舍五入的底层分数绘制。两者 Spearman 相关系数 $\rho=-0.018$（$p=0.929$），点与点之间的连线指向模型名称标签；其中 Kimi K3 与 Opus 4.8 在 Science 上、DeepSeek V4 Pro 与 Opus 5 在 Terminal 上各共享同一个坐标点。整体上点云没有明显单调趋势，高 baseline 不封顶、低 baseline 也不保底。

统计稳健性方面，7 个模型任务加权 lift 的简单平均为 **+3.75 pp**（若四个领域等权平均则为 +3.92 pp）。对所有 $7^7 = 823{,}543$ 个有序有放回模型重采样做 Bootstrap（每次保留该模型全部四个领域），均值的 95% 中心区间约为 **[+1.93, +5.80] pp**。但逐个剔除领域（leave-one-domain-out）就能看出分化：

| 模型 | 全部 (50 题) | 去掉 Terminal (35) | 去掉 Env (35) | 去掉 SWE (42) | 去掉 Science (38) |
| --- | --- | --- | --- | --- | --- |
| Claude Opus 5 | +8.33 | +8.09 | +10.48 | +7.54 | +7.45 |
| Kimi K3 | +7.05 | +10.07 | +5.71 | +6.81 | +5.77 |
| GLM-5.3 | +3.44 | +4.91 | +1.90 | +4.09 | +2.77 |
| DeepSeek V4 Pro | +2.67 | 0.00 | +3.81 | +3.17 | +3.51 |
| Claude Opus 4.8 | +2.44 | +3.48 | +3.81 | +2.90 | -0.30 |
| GPT-5.6-Sol | +1.78 | +1.59 | +2.86 | +1.32 | +1.46 |
| GPT-5.5 | +0.55 | -1.12 | +0.95 | -0.94 | +3.35 |

Claude Opus 5、Kimi K3、GLM-5.3、GPT-5.6-Sol 四家在任意单领域缺席时都保持正值；而 DeepSeek V4 Pro、Opus 4.8 和 GPT-5.5 的正收益高度依赖特定领域组合。另外，由于每个“模型 × 领域”只跑了一条搜索轨迹，表中数值是观察到的点估计，而非多次独立搜索的期望。

### 3.2 能不能站在自己的修改上继续改？

140 个计划轮次里，训练门槛一共接受了 **32 次修改（22.9%）**。21 次是所在运行的首次接受，11 次是建立在已有修改之上的二次及后续接受。28 条运行中，7 条全程零接受（这 7 条留出集也全部打平），21 条至少接受一次；在有剩余轮次的 20 条首次接受运行里，8 条拿到了第二次接受，3 条拿到了第三次接受。

| 轮次 | 首次接受 | 后续接受 | 总接受数 | 累计接受次数 | 运行数 | 留出更高 | 打平 | 留出更低 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 0 | 10 | 0 次（7 条运行） | 7 | 0 | 7 | 0 |
| 2 | 4 | 1 | 5 | 1 次（13 条运行） | 13 | 9 | 1 | 3 |
| 3 | 2 | 4 | 6 | 2 次（5 条运行） | 5 | 4 | 0 | 1 |
| 4 | 4 | 2 | 6 | 3 次（3 条运行） | 3 | 3 | 0 | 0 |
| 5 | 1 | 4 | 5 | **合计（28 条运行）** | **28** | **16** | **8** | **4** |

可以看到：第 5 轮被接受的 5 个修改里有 4 个来自已经在用“改版 Harness”的 Agent；8 条有多次接受的运行里，7 条最终留出水位高于起点（唯一例外是 GPT-5.5 的 Env Learning，接受于第 1、4 轮，留出 -0.40 pp）。21 条有接受的运行中，共 16 条在留出集上涨。

下表列出 8 条多次接受的运行，可见多次修改和留出收益并不冲突，但也不保证每一跳都更优：

| 模型 | 领域 | 接受轮次 | 留出 Lift (pp) |
| --- | --- | --- | --- |
| GPT-5.5 | SWE | 4, 5 | +8.33 |
| GPT-5.5 | Environment Learning | 1, 4 | -0.40 |
| Claude Opus 5 | Environment Learning | 1, 2, 5 | +3.32 |
| Kimi K3 | Environment Learning | 1, 3, 5 | +10.17 |
| GLM-5.3 | Environment Learning | 3, 4, 5 | +7.02 |
| Kimi K3 | Science | 1, 3 | +11.11 |
| GPT-5.5 | Terminal | 1, 3 | +4.44 |
| GPT-5.6-Sol | Terminal | 2, 3 | +2.22 |

一个能看清“训练涨、测试不涨”的具体例子是 Terminal 上的 GPT-5.6-Sol：它第 2 轮改 Prompt，要求保留已验证结果、后续有任何改动就重跑端到端检查；第 3 轮发现两次拉曼光谱拟合给同一组峰贴了相反标签，于是保留旧规则并追加“至少对照数据比较两种独立解释或检查”。训练分从 71.11% → 73.33% → 84.44% 连跳两级，但留出集 45 次 rollout 只多过 1 次（+2.22 pp）。同领域 Opus 4.8 一次修改就在训练集拿到同样的 +13.33 pp，留出集却停在 28.89% 不动。

在 24 条有逐轮训练分日志的运行里，保留 Harness 的平均训练分从 40.16% 逐步升到第 1–5 轮后的 42.31%、43.75%、45.16%、45.95%、46.09%（注意：被拒绝时沿用缓存旧分，这不是对在岗 Harness 重新独立测评的配对曲线）。

### 3.3 和生产级 Harness 比，进化版 Pi 到什么水平了？

作者拿 GPT-5.6-Sol 配冻结的生产级 Codex 做参照：五轮进化后的开源极简 Pi 在四个领域里两个超过、一个打平、一个落后，但按 50 题加权总分 **33.17 vs 34.12，仍落后 0.95 pp**，且两边差距都在单次评估波动范围内（Terminal +2.22、Science +2.78 各只对应多过 1 个任务）。别忘了进化版 Pi 额外花了五轮搜索的钱，冻结 Codex 只付评估费。

在另一组独立实验里，让 Codex 和 Claude Code 只改 **6 个 L1 共享资源模块**（核心源码锁死），结果也是好坏参半：

| 模型 | Harness（可改范围） | 领域 | 初始 → 最终（%） | Lift (pp) | 成本 |
| --- | --- | --- | --- | --- | --- |
| GPT-5.6-Sol | 冻结 Codex（参照） | Terminal / Env / SWE / Science | 51.11 / 33.74 / 54.17 / 0.00 | — | $47 / $1,146 / $97 / $24 |
| GPT-5.6-Sol | Codex（L1 六模块） | Terminal | 60.00 → 53.33 | -6.67 | $492 |
| GPT-5.6-Sol | Codex（L1 六模块） | SWE | 54.17 → 62.50 | +8.33 | $975 |
| GPT-5.6-Sol | Codex（L1 六模块） | Science | 0.00 → 0.00 | 0.00 | $507 |
| GPT-5.5 | Codex（L1 六模块） | Terminal | 60.00 → 62.22 | +2.22 | $706 |
| GPT-5.5 | Codex（L1 六模块） | Env Learning | 28.01 → 27.68 | -0.33 | $3,436 |
| GPT-5.5 | Codex（L1 六模块） | Science | 13.89 → 16.67 | +2.78 | $353 |
| Claude Opus 5 | Claude Code（L1 六模块） | Terminal | 62.22 → 68.89 | +6.67 | $812 |
| Claude Opus 4.8 | Claude Code（L1 六模块） | Terminal | 35.56 → 40.00 | +4.44 | $737 |
| Claude Opus 4.8 | Claude Code（L1 六模块） | Science | 41.67 → 33.33 | -8.33 | $252 |

GPT-5.6-Sol 配 Codex 在这组独立实验里的 Terminal 初始分是 60.00%，明显高于冻结参照的 51.11% 和进化版 Pi 的 53.33%，再次说明跨运行的基线波动不小。

## 四、轨迹解剖：真正带来留出收益的是“硬控制流”，还是“软提示”？

主实验的轨迹呈现出一条很清晰的分界线：**能强制重试、强制重跑测试的具体控制流护栏（control-flow guards）往往带来留出收益；而把检查规则完全交给模型自觉的开放式提示词，可能轻松骗过训练门槛却没法迁移。**

### 4.1 正面案例：Opus 5 的“完工前复查”（SWE 第 3 轮）

Opus 5 在 SWE 第 3 轮修改 `agent-session.ts`（Coding Session 模块）。触发条件卡得很死：仅在无人值守的 `print` 或 `json` 模式、一次成功的工作工具调用后以正常 `stop` 结束、无排队消息、运行时长在 10–40 分钟之间时触发，且每次运行最多 reopen 一次会话。

触发后，Harness 不会直接收工，而是塞入一条 user 角色的“automatic pre-finish verification pass”消息，要求模型逐条列出原始需求、默认值、边界情况和精确命名，并给出代码检查或最小复现命令的证据（“只靠脑内推理过一遍不算确认”）；只允许修客观缺失或矛盾的行为、重跑相关测试、回滚引入失败的改动，禁止顺手重构或削弱测试。

![Figure 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RSIBench-Can-AI-Agents-Improve-Their-Own-Harnesses/asset08.png)

> 图解：Claude Opus 5 在主 SWE 运行（exp-07）第 3 轮被接受的 Coding Session 修改。(A) 元 Agent 对比“提前收工且预算没用完”的混合结果轨迹与通过的同类轨迹，在 `agent-session.ts` 中加入带护栏（10–40 分钟、单次会话仅一次）的完工前复查；(B) 在 `actionlint-action-pinning-lint`（repeat_01）上，基线在首次 commit `6d18c6f` 后直接退出，测试 199/200 未过；修改后的 Harness 在 commit 后注入复查轮，模型抓出并修复了版本后缀拼写错误（`v1.0.2.0.0` → `v1.0.2`），重新验证条款后提交 `18de016` 并通过测试（该任务 1/3 → 3/3，SWE 留出总通过数 16/24 → 19/24）。

这条修改在 Actionlint 上把“已提交但版本号多拼了一段后缀”的隐藏 bug 抓了出来，Action pinning lint 多过 2 次（1→3），atomic signal selectors 多过 1 次（1→2）；但 Clack 和 Ink 各丢 1 次（Ink 明明每次都被提醒了）。因为满足“净均分上升 + 至少两题进步 + 无满分跌穿 1/3”，训练总通过数仅从 **14/24 微涨到 15/24** 就被放行。到了 8 个留出任务上，4 题多过、1 题少过（`sqlfmt-create-table-ddl-formatting` 从 0/3 涨到 2/3，`onedump-dump-encryption-pipeline` 从 3/3 跌到 1/3）、3 题不变，总通过数从 **16/24 涨到 19/24（66.67% → 79.17%）**。该复查消息在候选训练 rollout 中出现于 16/24 次，在最终留出 rollout 中出现于 19/24 次（初始均为 0/24）。

另一个辅助 Terminal 案例（不在 28 条主运行内）同样属于硬控制流：在 `configure-git-webserver` 任务上，Opus 5 基线 rollout 先用 `clone/commit/push/curl` 验证返回了 `hello world`，随后“为了干净重置环境”执行 `rm -rf /git/server` 和删 ref，导致外部验证器 fresh push 失败、网页 404（原始 rollout 25 次工具调用、151 s、reward 0）。元 Agent 对比 `[1, 0, 1]` 的重复轨迹后定位到“最后一次成功验证早于清理操作”，于是改 `agent-loop.ts`、`agent.ts` 和 `types.ts`（跨 Agent Loop 与 Harness Runtime），加入任务契约审计：抽取任务里的字面命令和命名产物，记录上次成功时间，一旦之后发生破坏性状态变更就在 checkpoint 和退出前注入 `[pi harness]` 提醒。进化后的 rollout（42 次工具调用、40 轮、294 s）在 176 s 收到提醒后立刻重建用户属主的仓库和 hook、重跑完整字面流程并返回 `hello world`（reward 1），该任务从 2/3 变 3/3，同候选还让 `build-cython-ext` 从 1/3 到 3/3、`qemu-alpine-ssh` 从 2/3 到 3/3，原本全对的 `headless-terminal` 保持 3/3。

### 4.2 递归的真实体感：Kimi K3 被自己写的规则“管”着改代码

Kimi K3 在 Env Learning 第 1 轮给 Coding Session 加了一条提醒：当一轮以纯文本结束而没有工具调用时，自动追加 follow-up：*“Your previous turn ended without any tool call, so no action was executed.”* 让它接着干活或确认完成。

这条规则随后开始作用于“提出修改的 Agent 本人”：

- **第 2 轮**：提议会话里收到 1 次该提醒，但 Agent 仍只回了一段文字，本轮无修改被接受；
- **第 3 轮**：收到 4 次提醒，首次提醒后 Agent 去检查了工作树和 diff 大小，修改通过门槛；
- **第 4 轮**：超时，没有留下提案会话记录；
- **第 5 轮**：收到 5 次提醒，Agent 去读取了候选的自检结果，第 2 次后续修改再次通过门槛。

最终这套继承 Harness 在留出集从 **10.81% 提升到 20.98%（+10.17 pp）**。这段轨迹漂亮地展示了什么叫“代码同时作用在循环两侧”：同一个 Harness 既在跑任务时管模型的行为，也在写下一版补丁时管提议者的行为。不过作者也客观承认：没有固定 $H_0$ 提议者的对照组，也没有中间检查点的留出评估，所以这还不能完全把“提议者本身进化”与“非递归搜索的自然收益”剥离开。

### 4.3 反面案例：训练门槛放行了三种“伪改进”

**案例一：GPT-5.5 在 Science 写了一句“请做语义验证”，结果模型只数了行数（主实验第 4 轮）。**

训练诊断里，`sab_16` 要求保留同时通过 PAINS 和 Brenk 子结构过滤、且与活性训练化合物最大 Tanimoto 相似度低于 0.5 的分子；失败轨迹解决了 RDKit/NumPy 兼容问题后只跑了 `wc -l` 确认写出 1345 行就宣布完成。于是 GPT-5.5 在 `system-prompt.ts`（Prompt Loader）里加了一条通用指引：“定稿输出前，运行面向验证器的语义检查，而不只是看文件存在、行数或表头。”

注意这只是改提示，没有加任何可执行验证器或完成门槛，具体查什么仍由模型自己决定。结果在留出 `sab_41`（用 KNN 预测药物性肝损伤 DILI）上，模型检查每个文件存在、有 55 行、有 `label` 列、取值属于 `{'DILI', 'NoDILI'}`，然后打印 `semantic validation passed`——**把预测标签整列随机打乱也照样通过这套检查**，外部验证器给 reward 0。`sab_5` 上多查了行顺序，照样 reward 0。

训练集通过数从 4/36 涨到 6/36（`sab_15`、`sab_35` 各 0/3→1/3，`sab_18` 1/3→2/3，反而是当初触发诊断的 `sab_16` 从 1/3 跌到 0/3），顺利过门；留出集却从 **4/36 跌到 1/36（11.11% → 2.78%）**，`sab_41` 3/3→1/3、`sab_5` 1/3→0/3，其余 10 题前后全是 0/3。作者也谨慎指出，这个单条轨迹说明“浅层自验证”真实发生了，但不能把全部 8.33 pp 跌幅都严格归因于这一条 Prompt 改动。

**案例二：GPT-5.5 修了一个真 bug，但分数涨不是因为修好了它（Terminal 辅助运行）。**

这条早期辅助五轮运行（不在 28 条主运行内）里，Agent 在 `pkill -f "python3 -m http.server ..."` 时因为 `pkill` 匹配到了自己的命令行，导致 Shell 自杀、后续命令没跑，但 Bash 工具因子进程返回空退出码而没报错。模型诊断出了这个真源码缺陷，改 `bash.ts`：当 `exitCode === null` 时抛出 `Command terminated before reporting an exit code.`。

问题在于，原始失败 rollout 里模型早就自己恢复并重启了 webserver、成功 `curl` 到 `hello world`；真正导致 0 分的是它最后一步又 `update-ref -d refs/heads/master` 删了分支并清空 webroot，让验证器拿到 404。也就是说，补丁根本没打在致命因果链上。

结果第 2 轮候选训练通过数从 **33/45（73.33%）涨到 35/45（77.78%）**，过门接受（4 题多过、2 题少过的随机翻转凑出了 +2 净收益）。但审计轨迹发现：目标任务的 3 个候选 rollout 里，新报错分支触发次数是 **0**（全部 45 个候选训练 rollout 里也只有 1 次触发）！该任务表面从 1/3 涨到 2/3，却跟新代码毫无关系。最终这条 Harness 在留出集从 **25/45 跌到 22/45（55.56% → 48.89%，-6.67 pp）**。

![Figure 13](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RSIBench-Can-AI-Agents-Improve-Their-Own-Harnesses/asset13.png)

> 图解：GPT-5.5 的 Bash 运行时修改通过了训练选择，但其目标修复分支在诊断任务的通过 rollout 中根本没有被激活。原始 rollout 其实已从 Shell 异常中恢复，真正导致失败的是后续删除了可用最终状态。在岗与候选分别通过 33/45 和 35/45 个训练 rollout（上），初始与最终 Harness 在留出集分别通过 25/45 和 22/45 个 rollout（下），训练正收益与留出负收益形成鲜明反差。

## 五、泛化与消融：迁移看“模型 × 方向”，有效模块因人而异

解决了单域内的泛化问题后，下一个自然是跨域问题：在 Terminal 上学出来的 Harness 拿去跑 Science，能白嫖收益吗？

### 5.1 跨域迁移：非对角线很少整体为正，均值还被基线噪声牵着走

作者取 GPT-5.6-Sol、GPT-5.5、Claude Opus 5 三个模型，在每个源领域各进化五轮，不再修改，直接拿去测全部四个领域的留出任务，共 12 条有向源→目标组合。跨域平均增益定义为非对角线得分的均值减去各目标未进化基线：

$$
G_m(\mathcal{D}) = \frac{1}{|\mathcal{D}|(|\mathcal{D}|-1)} \sum_{t\in\mathcal{D}} \sum_{s\in\mathcal{D}\setminus\{t\}} \left(S_{t,s}^{(m)} - b_t^{(m)}\right)
$$

![Figure 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RSIBench-Can-AI-Agents-Improve-Their-Own-Harnesses/asset09.png)

> 图解：五轮 Harness 进化后的跨域迁移热力图。列表示 Harness 进化的源领域，行表示留出测试的目标领域；每格给出测试得分（%）及相对对应主运行初始 Pi 分数的变化（pp），同一行四格共用同一个目标域基线。蓝色为正增益、红色为负增益，带边框的对角线格为域内进化结果。可以看到非对角格红蓝混杂，且不少“高增益”集中在 Terminal 目标行。

| 模型 | 四领域平均跨域增益 $G$（pp，12 对） | 正增益对数 / 总数 |
| --- | --- | --- |
| GPT-5.6-Sol | -0.89 | 5 / 12 |
| GPT-5.5 | -0.53 | 5 / 12 |
| Claude Opus 5 | +5.00 | 6 / 12 |

- **Claude Opus 5 账面 +5.00 pp 主要靠 Terminal 基线偏低撑着**。它在主运行里 Terminal 初始分只有 33.33%，而独立运行里是 46.67%–66.67%；所有以 Terminal 为目标的 3 个外来 Harness 都共享这个低基线，三个源的均值变化高达 +20.74 pp（其中 Environment Learning → Terminal 从初始算涨 26.67 pp，反向 Terminal → Terminal 却亏 17.75 pp）。一旦剔除以 Terminal 为目标的 3 格，Opus 5 剩下 9 个迁移的平均变化就从 **+5.00 pp 变成 -0.25 pp**。按目标列拆开，它的非对角均值分别是：目标 Terminal +20.74、目标 Env -8.15、目标 SWE -11.11、目标 Science +18.52。换句话说，把 Opus 5 Terminal 基线噪声放一边后，三个模型的平均非对角迁移都略微为负。
- **域内进化不一定是上限**。即便平均迁移略负，GPT-5.6-Sol 仍有 4 个目标里的 3 个最佳分数来自“外域进化来的 Harness”（如 Env Learning 进化的 Harness 在 SWE 拿 58.33%，比 SWE 域内进化的 54.17% 还多过 1 次）。Opus 5 在 Env Learning 上进化出的 Harness 在 Terminal（60.00 vs 42.22）和 Science（44.44 vs 33.33）上都打败了 Terminal 和 Science 各自的域内进化版本——当然这里的 Terminal 对比同样受主运行 Terminal 低基线影响。
- **跨域迁移取决于模型，而不只是领域对**。同样是 SWE → Science：Opus 5 涨 +16.67 pp，GPT-5.6-Sol 涨 +5.56 pp，GPT-5.5 反而跌 -2.78 pp。这和 CodeI/O（用代码输入输出训练提升非代码推理）和 GURU（RL 中 Math/Code/Science 跨域受益、Logic/Simulation/Tabular 更依赖本域）在权重更新上的结论呼应，但 Harness 迁移是在权重不动的前提下发生的，且方向和模型高度敏感。好在域内本身还算争气：21 条有接受的运行里，16 条同领域留出集提升。

### 5.2 模块编辑统计：Agent 最爱改的，不是最出活儿的

28 条主运行共 140 个计划轮次中，137 轮能归属到至少一个注册模块，合计产生 **153 次模块编辑记录，只覆盖 18 个模块中的 11 个**（一轮改多个模块会分别计数；另有 1 轮只改了白名单外文件、2 轮无 diff）。从未在自由主运行里碰过的 7 个模块是：Hooks、MCP、Workflow、Context、Session Storage、Skill Loader、Extension Runtime。32 个被接受的轮次对应 34 次被接受的模块记录。

![Figure 11](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RSIBench-Can-AI-Agents-Improve-Their-Own-Harnesses/asset11.png)

> 图解：28 条主运行（140 个计划轮次）中的模块编辑与接受情况。(a) 各模型 × 各模块的“接受轮数 / 编辑轮数”，底色深浅编码总编辑次数，底行给出各模型 20 个计划轮次（跨四域）中被接受的总轮数；(b) 为 (a) 的精确行汇总，展示 11 个被编辑模块各自的接受率（7 个零编辑模块未列出）。一个候选若同时改了两个模块，会同时计入两行的分母与分子。

各模块的具体接受表现：Coding Session 接受率最高 **9/17（52.9%）**（Kimi K3 4/4、GLM-5.3 2/2、Opus 5 3/7）；Prompt 7/23（30.4%，GPT-5.6-Sol 在其中贡献 5/9）；编辑总量最大的 Tool Runtime 为 **9/37（24.3%）**；Agent Loop 3/23（13.0%）；其余 Compaction 1/4、Prompt Loader 2/9、Rules 1/6、Provider Runtime 2/13；而 Harness Runtime（0/10）、Skills（0/8）、Observation（0/3）无一被接受。

按“整条运行里所有被接受的修改落在哪一组模块”归类，能看到第四部分那条规律在统计上复现：

- **只改执行控制类模块**（Agent Loop、Coding Session、Tool Runtime 的子集）：共 **9 条运行，9 条全部在留出集提升，平均 +8.14 pp**。
- **只改文本提示类模块**（Prompt、Prompt Loader 的子集）：共 **6 条运行，4 条提升，6 条平均仅 +1.87 pp**。同样在 Science 改 Prompt Loader，Opus 4.8 涨 +11.11 pp，GPT-5.5 跌 -8.33 pp——方向完全相反。剩下 6 条运行改了其他模块或横跨两组，7 条零接受。

### 5.3 单模块限制实验：没有一块“对所有模型都灵”的面包

主运行是 Agent 自己挑改哪里。为了公平比较“同一块模块对不同模型的效果”，作者在 Terminal 上让 **4 个模型 × 8 个指定可编辑面**各跑一条五轮独立搜索（共 32 条，每轮与各自运行自己的 $H_0$ 配对）。下表为相对本运行初始 Harness 的留出 lift（pp）：

| 限定可编辑模块 | GPT-5.6-Sol | Claude Opus 5 | GLM-5.3 | DeepSeek V4 Pro |
| --- | --- | --- | --- | --- |
| Prompt | 0.00 | **+15.56** | 0.00 | -4.44 |
| Agent Loop | 0.00 | -6.67 | +8.89 | 0.00 |
| Tool Runtime | -6.67 | 0.00 | 0.00 | **+6.67** |
| Observation | 0.00 | +4.44 | 0.00 | **+6.67** |
| Context + Extension | 0.00 | -4.44 | 0.00 | -13.33 |
| Compaction | **+2.22** | -6.67 | 0.00 | 0.00 |
| Skills + Skill Loader | -2.22 | -2.22 | **+13.33** | -2.22 |
| Hooks | **+2.22** | -6.67 | 0.00 | 0.00 |

对应的 $H_0 \to H_5$ 配对端点（%）里，几个戏剧性反差值得展开：

- Prompt 面：Opus 5 从 46.67% → 62.22%（+15.56），DeepSeek V4 Pro 从 33.33% → 28.89%（-4.44）；GPT-5.6-Sol（起点 51.11%）和 GLM-5.3（44.44%）没有一次修改被接受。GPT-5.6-Sol 在自由 Terminal 运行里明明 5 轮有 3 轮改 Prompt（含两次接受的修改），单独只准改 Prompt 时反而一个都没被接受。
- DeepSeek V4 Pro 同样从 35.56% 出发，改 Observation 涨到 42.22%（+6.67），改 Context + Extension 却崩到 22.22%（-13.33）。它的 Tool Runtime 和 Observation 并列自己最高增益。
- Skills + Skill Loader 面：GLM-5.3 从 37.78% → 51.11%（+13.33），另外三家却齐刷刷各跌 -2.22。
- **Observation 是明显的“被忽视的宝藏模块”**：7 个模型在自由 Terminal 运行里没有任何一个主动改 Observation（主实验全部 3 次 Observation 编辑来自 SWE 和 Science，且全被门槛拒绝）；但单模块放开后，它追平了 DeepSeek 的最高增益，还给 Opus 5 拿到第二高增益 +4.44（53.33→57.78）。
- 整体看 32 条单面运行：19 条至少接受一次（GPT-5.6-Sol 4/8、Opus 5 7/8、GLM-5.3 3/8、DeepSeek 5/8），13 条零接受记为 0.00。在至少接受一次的 19 条里，也只有 **8 条提升、1 条打平、10 条下降**；各模型条件平均 lift 分别为 GPT-5.6-Sol -1.11、Opus 5 -0.95、GLM-5.3 +7.41、DeepSeek -1.33。注意限制可编辑面会同时改变候选提议与接受结果，因此这比较的是端到端搜索，而不是把同一个补丁贴在所有模型上。

### 5.4 各模型自由搜索时的“口味”差异

![Figure 12](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RSIBench-Can-AI-Agents-Improve-Their-Own-Harnesses/asset12.png)

> 图解：7 个模型在各自 5 轮自由 Terminal 运行中的模块编辑频率。每个子图按统一 0–100% 纵轴（$f_{m,j} = n_{m,j}/5 \times 100\%$，$n_{m,j}$ 为该模型最终候选改动模块 $j$ 的轮数）从高到低排列所改模块；一次修改涉及多个模块时频率总和可超过 100%。

各模型最高频的编辑目标：Claude Opus 5 偏爱 Coding Session（60% 轮次）；Claude Opus 4.8 在 Coding Session 和 Provider Runtime 上各 40%；GPT-5.6-Sol 高频改 Prompt（60%，含第 2、3 轮两次接受），Skills 和 Tool Runtime 各 20%；GLM-5.3 八成轮次改 Agent Loop（80%）；Kimi K3 在 Agent Loop 和 Harness Runtime 上各 60%；GPT-5.5 最常改 Tool Runtime（40%）；DeepSeek V4 Pro 最常改 Provider Runtime（40%）。

结论很清楚：**模型最爱花力气改的地方，往往不是它留出收益最大的地方。** GLM-5.3 死磕 Agent Loop（收益 +8.89 pp）时，收益最高的 Skills + Skill Loader（+13.33）反而没进它的主菜；Observation 更是全场无人问津却在受限时表现出色。

## 六、拉长到 30 轮与成本账本：持续进化为什么卡住，到底花不花钱？

### 6.1 30 轮长程实验：第 4 轮之后一片沉寂

作者在 Terminal 上独立新起两条 30 轮运行（与五轮主实验不同起点，保持任务、单轮预算和训练门槛不变），结果两条的最后 26 轮都没有任何修改被接受：

- **GPT-5.6-Sol**：只在第 3 轮（训练 71.11% → 75.56%）和第 4 轮（75.56% → 80.00%）接受修改，留出集从 48.89% 升到 53.33%（+4.44 pp），总成本 **$937**。
- **Claude Opus 5**：30 轮全程保留初始 Harness（接受数 0），留出集保持 **66.67%** 不变，总成本 **$1,319**。

GPT-5.6-Sol 的卡死机制非常具有启发性：第 4 轮留下的缓存训练分是 80.00%（45 次 rollout 过 36 次），此后所有候选都要和这块“化石分数”比。按均分严格提高的要求，候选至少要过 **37/45** 次才能赢。后续 26 轮里，9 个候选在单轮早筛（$k=1$）阶段就被拒；进入完整评估（$k=3$）的 17 个候选中，3 个同样只过 36 次打平、14 个更少。

拒因按控制器记录的第一个未满足条件统计：17 个完整评估候选里有 **12 个首因是“已解决任务严重退化否决”**（包括 2 个 36 次打平的候选——别的题多过的分数补上了缺口，但仍触发满分跌穿 1/3 的否决项），4 个首因是“均分未提高”，1 个是“改进任务数不足两个”。比如第 5 轮（80.00% 打平）记录为“无提升”，第 16、22 轮（同样 80.00% 打平）却记录为“任务级回归否决”。

**这就是缓存门槛 + 严格否决联手的副作用**：训练分已经很高时，剩余可改进空间极小，而单次评估的随机抖动很容易让某个原本满分的题掉到 1/3 以下。不重新实测在岗 Harness、不放宽否决规则，单纯把搜索预算乘以 6 也换不来新进展。

### 6.2 Harness 进化 vs 后训练更新权重：成本到底谁高？

作者把 Terminal 和 SWE 上五轮 RSI 的总花费（含元 Agent 搜索、任务 rollout 和留出评估，以及两域共 23 个留出任务上的加权 lift）与“做一轮后训练权重更新”的估算算力成本做了对比。

先估算假想训练语料规模：对每个测试集大小为 $N_b$ 的基准，假设每个任务配 20 条训练轨迹，平均每条轨迹 $L_b$ 个 token，则一条语料轮（one epoch）的轨迹数与 token 数为：

$$
R_b = 20 N_b, \qquad T_b = R_b L_b = 20 N_b L_b
$$

$L_b$ 从 69 条初始 GPT-5.6-Sol/Codex 0.147.0 在 15 个 Terminal 和 8 个 SWE 训练任务上的真实 rollout（含失败尝试）测得：Terminal 均值 32,571.93 tokens，SWE 均值 100,118.71 tokens（取最后记录的 prompt + completion，避免重复累加不断变长的对话前缀）。按 89 题的 Terminal-Bench 2.0 目录（注意：本文精选集来自 Terminal-Bench 2.1，这里只借 89 这个规模）和 113 题的 DeepSWE v1.1 外推，得到 1,780 条 Terminal 轨迹和 2,260 条 SWE 轨迹，合计 **4,040 条轨迹、284.25M tokens**。整个过程没有真拿评测题去训练，只是做规模估算。

权重更新按标准近似公式估算：激活参数每 token 为 $P$，训练 FLOPs、GPU 小时和成本分别为：

$$
F_b = 6 P T_b, \qquad G_b = \frac{6 P T_b}{3600 f \eta}, \qquad C_b = p G_b
$$

采用 B200 稠密 BF16 吞吐 $f = 2.25 \times 10^{15}$ FLOP/s、训练利用率 $\eta = 0.40$、Lambda 256+ B200 集群报价 $p = \$8.87$/GPU 小时。下表只算 **一个 epoch 的权重更新算力**（不含轨迹生成）：

| 模型 | 总参数 / 激活参数假设 | 更新 B200 GPU 小时 | 估算更新成本 | 五轮 RSI 成本（Terminal+SWE） | RSI 留出 lift | 更新成本 / RSI 成本 |
| --- | --- | --- | --- | --- | --- | --- |
| Claude Opus 5 | 未披露 / 300B† | 157.91 | $1,401 | $1,899 | +10.14 pp | 0.74× |
| Claude Opus 4.8 | 未披露 / 300B† | 157.91 | $1,401 | $1,620 | 0.00 pp | 0.86× |
| GPT-5.6-Sol | 未披露 / 300B† | 157.91 | $1,401 | $1,369 | +2.90 pp | 1.02× |
| GPT-5.5 | 未披露 / 300B† | 157.91 | $1,401 | $1,351 | +5.80 pp | 1.04× |
| GLM-5.3 | 743B / 39B | 20.53 | $182 | $4,131 | 0.00 pp | 0.04× |
| Kimi K3 | 2.8T / 约 104B | 54.74 | $486 | $844 | +2.90 pp | 0.58× |
| DeepSeek V4 Pro | 1.6T / 49B | 25.79 | $229 | $57 | +5.80 pp | 4.03× |

注：† 表示闭源模型未公开参数量，作者统一假设为 300B 激活参数；GLM-5.3 的 39B 由开源 checkpoint 推导（不含 MTP 层）；Kimi K3 约 104B、DeepSeek V4 Pro 为报告的 49B。更新成本比从 GLM-5.3 的 0.04× 横跨到 DeepSeek V4 Pro 的 4.03×——DeepSeek V4 Pro 五轮 RSI 只花了 $57 却拿到 +5.80 pp（这两域口径），显得极其划算。

但一旦把 **生成训练轨迹的成本** 算进去，画风就变了。冻结 GPT-5.6-Sol/Codex 跑 45 次 Terminal rollout 花 $47、24 次 SWE rollout 花 $97，按此外推生成完整语料：

$$
C_{\mathrm{generate}} = 1{,}780 \times \frac{47}{45} + 2{,}260 \times \frac{97}{24} \approx \$10{,}993
$$

也就是说，仅数据生成代理成本（$10,993）就约为 GPT-5.6-Sol 五轮 RSI 总开销（$1,369）的 **8 倍（近一个数量级）**，还没算过滤、验证、评测和工具基础设施。若把权重更新与数据生成都加起来看假想 10T 稠密模型场景：一个 epoch 更新需 5,263.82 张 B200 GPU 小时（约 $46,690），加生成成本小计 **$57,683**（若按 3T 稠密场景，仅更新也涨到约 $14,007）：

| 设定 | 成本 | 留出 lift（Terminal+SWE 共 23 题） |
| --- | --- | --- |
| GPT-5.6-Sol + Pi RSI（五轮） | $1,369 | +2.90 pp |
| Claude Opus 5 + Pi RSI（五轮） | $1,899 | +10.14 pp |
| 轨迹生成代理估算 | $10,993 | — |
| 10T 稠密权重更新（1 epoch） | $46,690 | — |
| **后训练估算小计** | **$57,683** | — |

作者同时列明了估算边界：集群报价要求两周最低起订，实际账单可能更高；混合精度训练状态按每参数 16 字节估算，10T 模型仅状态就要约 160 TB 显存（不含激活值），所以 GPU 小时不等于硬件一定跑得动或多快能跑完；FLOPs 未显式建模 Attention、通信、padding 和重计算；生成成本外推假设全基准沿用同一 API、Harness、任务分布和单 rollout 均价。

## 七、总结、局限与后续方向

最后把全篇最值得带走的结论收拢一下。论文在讨论局限时特别强调了四点，复现时务必放在心上：

1. **归因边界**：能看到继承代码在提议过程中确实被触发，但缺少固定 $H_0$ 提议者的对照实验，也没有中间检查点的留出评估，因此严格意义上尚未把“提议者随 Harness 一起进化”的独立贡献剥离出来。
2. **单搜索与评估方差**：每个“模型 × 领域”只有一条五轮搜索轨迹，Overall 又是四条不同领域 Harness 的汇总。Opus 5 的 Terminal 初始分在主运行是 33.33%，独立运行却在 46.67%–66.67% 之间；每个领域只有 8–15 个留出任务（SWE 每多通过 1 次 rollout 约合整体 0.67 pp），小幅排名差异并不稳定。
3. **缓存基线副作用**：候选与缓存旧分比较能省钱，但在训练分偏高后会人为抬高接受难度并叠加随机退化否决，导致长程搜索提前停摆。
4. **跨域均值敏感性**：同一目标域的三个外来源共用同一个目标基线，目标基线一旦偏低，跨域迁移均值就会虚高。

核心要点回顾：

- **整体可行但不均衡**：7 个冻结模型五轮自改 Harness 的整体留出 RSI lift 点估计全为正（+0.55 至 +8.33 pp，均值 +3.75 pp），但只有 Claude Opus 5 四个领域全涨（+8.33 pp，SWE 最高 +12.50 pp），训练集提升也可能在留出集反噬（GPT-5.5 Science -8.33 pp）。
- **递归继承确实存在**：140 轮接受 32 次修改（22.9%），8 条多次接受运行中 7 条最终跑赢初始 Harness，且 Kimi K3 自写的提醒规则会直接介入它后续写补丁的过程（Environment Learning +10.17 pp）。
- **改控制流比改软提示更稳**：限定只改 Agent Loop / Coding Session / Tool Runtime 的 9 条运行全部留出正收益（均值 +8.14 pp）；只改 Prompt / Prompt Loader 的 6 条平均仅 +1.87 pp，开放式语义自检提示极易被行数、表头等浅层检查蒙混过关。
- **模块与迁移都高度模型特异**：同一 Prompt 面让 Opus 5 涨 15.56 pp、让 DeepSeek V4 Pro 跌 4.44 pp；模型最爱改的模块（如 Tool Runtime）不等于收益最高的模块（如被冷落的 Observation）；跨域平均迁移在剔除 Opus 5 的 Terminal 基线噪声后三家全部微负。
- **长程搜索受门槛机制制约、成本需算全账**：30 轮 Terminal 运行在两条轨迹的最后 26 轮均零接受，卡在缓存 80% 门槛和满分退化否决上；Harness 进化本身开销可与一次权重更新算力相当甚至更低，但若为权重后训练自行生成大规模轨迹数据，数据生成成本会高出一个量级。

一句话展望：下一步真正值得做的，是在受控相同预算下重复多次独立搜索、用“当场重测的在岗 Harness”替代缓存分数做门槛对比，并把 Harness 进化与权重后训练放到同一匹配预算与同一留出集上较量。

> 本文参考自 [RSIBench: Can AI Agents Improve Their Own Harnesses?](http://arxiv.org/abs/2612.41450v1)