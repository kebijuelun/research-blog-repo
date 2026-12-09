# BAIR：NeurIPS 2026 论文里的 Agent 评测热潮

![封面图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/BAIR-at-NeurIPS-2026/images/cover.jpg)

NeurIPS 2026 将于 12 月 6 日至 12 日在澳大利亚悉尼举行，亚特兰大（12 月 9–13 日）和巴黎（12 月 9–13 日）设有卫星会场。UC Berkeley 的 BAIR 实验室这次交出了一份不小的成绩单：224 篇论文被收录，其中主会 168 篇、Evaluations & Datasets 轨道 51 篇、Position Paper 轨道 5 篇；口头报告 5 篇、Spotlight 12 篇。另外，Nika Haghtalab 出任本届程序主席，Yi Ma 讲一场关于深度表征学习的 Tutorial，Dawn Song 和 Michael I. Jordan 各自组织了一个 Workshop。

把这份 224 篇的清单按主题摊开看，比数字本身更有信息量：它几乎是一幅当前 AI 研究热点从理论到落地的切片。下面按几条线索梳理，方便对号入座。

## Agent 的“考场”和“护栏”都在大量建设

这份名单里最显眼的一条主线，是围绕 LLM Agent 的评测与安全。Dawn Song 参与署名的论文就有十余篇，且大多是评测基准：SudoBench 考察 Agent 的上下文授权能力，ExploitGym 测试 AI Agent 能否把安全漏洞转化为真实攻击，FraudBench 从法律角度评估 AI 欺骗行为，BioSafetyBench 针对生物安全，WiREBench 评估 Agent 逆向工程黑盒应用的能力，MLS-Bench（入选 Spotlight 与 Oral）系统评估 AI 系统在“构建更好 AI”上的表现，Agents' Last Exam 则是一份有数百位作者参与的超大规模考试式基准。

与“考场”配套的是“护栏”。Jacob Steinhardt 组的 Norm Enforcement for AI Agents（Spotlight）研究如何在多智能体系统中稳健地塑造行为；Position Paper 中一篇《A Safe LLM and a Safe Harness Do Not Make a Safe Agent》提出了一个值得记住的判断：模型安全加上工具封装安全，并不等于 Agent 整体安全。此外还有对 Agent 被投毒的定量结论——Spotlight 论文《Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples》指出，投毒攻击所需的样本数接近常数，不随模型规模线性增长，这对防御方的预算规划不是好消息。

另一条值得注意的分支是“监控与问责”。Cassidy Laidlaw 等测度了 LLM 分布外对齐失败的监控器表现，Micah Carroll 提出用 Prompt Optimization 让 reward hacking 变得可解释，Jiantao Jiao、Michael Jordan 等合作的《Towards Anytime-Valid Statistical Watermarking》则在推进统计上 anytime-valid 的水印方法。

## Evaluations & Datasets 轨道成了第二主战场

51 篇 Evaluations & Datasets 论文是一个值得单独说的信号。这届 NeurIPS 显然把“评测与数据集”当作一等公民，而 BAIR 的投稿覆盖了出人意料的领域：从急诊室临床推理（ER-Reason）、投资银行业务流（BankerToolBench）、美国地方法规语料（LOCUS），到凝聚态光谱数据分析（CME–SpectrumBench）、成熟 mRNA 性质预测（mRNABench）、无字幕视频的数据集 LAION-BVD（1300 万小时）。

这个轨道里还有一类“评测评测本身”的元研究，最能体现方法论自觉：Jennifer Mickel 等参与的 EVALUATION CARDS（Spotlight）为 AI 评测报告提供可解释的呈现层；Shayne Longpre 等的《The AI Observatory》试图建立对真实世界 AI 使用情况的公共测量；David Bamman 组的论文则评测多模态模型对好莱坞电影叙事理解的能力——评测的边界正在从静态问答推向长时程、强语境的任务。

## 推理模型与 RL：从后训练到理论解释

围绕推理大模型的研究集中在 Sydney 与 Atlanta 的多个 poster 时段。方法上有 Aayush Karan 等的《Finetuning with Sampling》（主张 SFT 应当泛化而非遗忘）、Haoyu Hu 等的 DUET（优化可验证奖励 RL 的 token 预算分配）、以及 SPECS（通过投机草稿和动态切换加速 test-time scaling）。解释与理论侧，Sixing Chen 等从推理轨迹中抽取搜索树，发现模型的规划是短视的；Jiawei Li 等为一类“反刍-估计辩论”（Prover-Estimator Debate）给出了避免混淆性的协议，并在另一篇 Position Paper 式论文中给出了 AI Debate 的实例最优协议。

RL 与 Agent 的结合也出现了几条实用路径：Minseo Kim 等的 EfficientRollout 用自投机解码加速 RL rollout 的系统开销；NitroBox 为大规模 RL 训练提供快速沙箱；GenEnv 让 LLM Agent 与环境模拟器按难度对齐地共同进化；FrontierSmith（Spotlight）则大规模合成开放式编程题，为 RLVR 供给训练信号。

## 理论、生成模型与具身智能

理论传统在这份名单里依然稳固。Michael I. Jordan 的署名横跨 MDP 最优策略存在性、迭代 RLHF 的对齐崩塌解释、神经网络流形加权等方向；Berkeley 统计与 CS 组合的成果还包括重尾均值估计的相变、谱优化器在联想记忆中的容量标度、以及 Oral 论文《The Power of a Random Sample in Online Algorithms》。Yi Ma 的 Tutorial《Principles of Deep Representation Learning via Low-Dimensional Models》则把低维模型这一主线带上了主会讲台。

生成模型一侧，Joseph Gonzalez、Ion Stoica 等参与的 M²RNN（用矩阵值状态的可扩展非线性 RNN）、Tri Dao 合作成果，以及 Angjoo Kanazawa 组的 Oral 论文 Surflo（带全局状态的一致 3D 表面流模型）都出现在 Oral/Spotlight 名单中。具身与世界模型方面，Koushil Sreenath 参与的 ODEWorld 用物理时间流做连续预测架构，Serena Wang 等关注机器人学习中的对抗分布对齐，Sergey Levine 组贡献了扩散引导作为可控策略改进算子、以及视频生成中潜运动先验（LaMo）等工作。

## 怎么看这份名单

如果只挑一条建议给读者：关注 Agent 的人应优先看 BAIR 在评测与安全上的集群产出——SudoBench、ExploitGym、Norm Enforcement、投毒定量结论这四篇，基本覆盖了“能力评估—攻击面—行为约束—威胁量化”的完整链条；关心评测方法论的读者，EVALUATION CARDS 和 The AI Observatory 提供了“怎么报告、怎么测量真实使用”的两块拼图。

需要说明这份名单的局限：原文注明收录标准是至少一位作者隶属 UC Berkeley，共 224 篇，作者信息来自 2026 年 12 月 2 日抓取的官方程序数据，24 条作者记录未填所属机构，因此可能略有遗漏；口头报告场次与海报位置以开会当日官方程序为准。此外，Spotlight 与 Oral 的遴选反映的是程序委员会的偏好，不等于这些方向已被独立验证有效——尤其对多篇 Position Paper 的主张，应将其视为待讨论的观点而非结论。

> 本文参考自 [BAIR at NeurIPS 2026](https://bair.berkeley.edu/blog/2026/12/04/bair-at-neurips-2026/)