# BAIR：NeurIPS 2026 论文里的 Agent 评测热潮

NeurIPS 2026 将于 12 月 6 日至 12 日在悉尼举行，亚特兰大、巴黎设卫星会场。UC Berkeley 的 BAIR 实验室共有 224 篇论文被收录：主会 168 篇、Evaluations & Datasets 轨道 51 篇、Position Paper 5 篇，另有口头报告 5 篇、Spotlight 12 篇；Nika Haghtalab 出任程序主席，Yi Ma 将做深度表征学习 Tutorial，Dawn Song 与 Michael I. Jordan 各自组织 Workshop。

这份清单按主题摊开，比数字本身更能反映当前 AI 研究热点的分布。

## Agent 的“考场”与“护栏”

最显眼的主线是围绕 LLM Agent 的评测与安全。Dawn Song 参与署名的十余篇多为基准：SudoBench 考上下文授权，ExploitGym 测 Agent 能否把漏洞转为真实攻击，FraudBench 从法律角度评 AI 欺骗，BioSafetyBench 针对生物安全，MLS-Bench（Spotlight 兼 Oral）评估 AI 系统“构建更好 AI”的能力，Agents' Last Exam 是有数百作者参与的超大考试式基准。配套的“护栏”侧，Jacob Steinhardt 组的 Norm Enforcement（Spotlight）研究多智能体行为约束；一篇 Position Paper 提出“安全的模型加安全的工具封装不等于安全的 Agent”。Spotlight 论文《Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples》给出对防御方不利的定量结论：投毒所需样本数接近常数，不随模型规模增长。

## 评测与数据集成了第二主战场

51 篇 Evaluations & Datasets 论文值得单独一看：从急诊室临床推理（ER-Reason）、投资银行业务流（BankerToolBench），到凝聚态光谱分析（CME–SpectrumBench）和无字幕视频数据集 LAION-BVD（1300 万小时）。还有一类“评测评测本身”的元研究：Jennifer Mickel 等参与的 EVALUATION CARDS（Spotlight）为评测报告提供可解释呈现，Shayne Longpre 等的 The AI Observatory 试图公共测量真实世界 AI 使用情况。

## 推理模型、RL 与理论

推理模型方向，DUET 优化可验证奖励 RL 的 token 预算分配，SPECS 用投机草稿加速 test-time scaling；Sixing Chen 等从推理轨迹抽取搜索树，发现模型的规划是短视的。RL 与 Agent 结合出现实用路径：EfficientRollout 用自投机解码加速 rollout，NitroBox 提供大规模 RL 快速沙箱，FrontierSmith（Spotlight）大规模合成开放式编程题。理论侧，Michael I. Jordan 的署名横跨 MDP 最优策略存在性、迭代 RLHF 对齐崩塌解释等；Oral 论文 Surflo 提出带全局状态的一致 3D 表面流模型，具身方向上 Sergey Levine 组贡献了扩散引导策略改进算子与视频生成潜运动先验（LaMo）。

## 怎么读这份名单

关注 Agent 的读者可优先看 SudoBench、ExploitGym、Norm Enforcement 与投毒定量结论四篇，基本覆盖“能力评估—攻击面—行为约束—威胁量化”的链条；关心评测方法论的，EVALUATION CARDS 与 The AI Observatory 是两块拼图。原文同时说明了局限：收录标准为至少一位作者隶属 UC Berkeley，作者信息取自 2026 年 12 月 2 日的官方程序数据，24 条记录未填机构，可能有遗漏；Spotlight 与 Oral 的遴选反映程序委员会偏好，不代表方向已被独立验证，Position Paper 的主张更应视为待讨论的观点。

> 本文参考自 [BAIR at NeurIPS 2026](https://bair.berkeley.edu/blog/2026/12/04/bair-at-neurips-2026/)