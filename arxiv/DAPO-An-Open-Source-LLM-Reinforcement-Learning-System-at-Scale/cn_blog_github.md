# DAPO：拆解四个训练细节，把 GRPO 从 30 分刷到 AIME 50 分

这篇工作要解决一个很实际的问题：OpenAI o1、DeepSeek-R1 证明了大规模强化学习（RL）是激发模型长推理能力的关键，但它们的核心训练配方始终是"黑盒"，社区复现出来的效果普遍差一大截。DAPO（字节 Seed 与清华 AIR 联合团队）的思路是：不猜谜，直接把一整套工业级的大规模 RL 系统——算法、训练代码、数据集——全部开源。结果相当硬：在 Qwen2.5-32B 基座上，朴素 GRPO 只能拿 AIME 2024 的 30 分，而 DAPO 拿到 **50 分**，用 **50% 的训练步数**就超过了 DeepSeek-R1-Zero-Qwen-32B 的 47 分。下面我们就来看看，这四个关键技巧分别治好了训练过程中的什么病。

## 背景：为什么你复现不出 R1 的 RL 效果

Test-time scaling（测试时扩展）让模型通过更长的思维链（Chain-of-Thought, CoT）在 AIME、Codeforces 这类竞赛任务上大幅进化。驱动这一切的核心技术是 RL，但工业界头部推理模型的训练细节都不公开。

作者团队一开始用朴素的 GRPO 在 Qwen2.5-32B 上训练，AIME 只有 30 分，而 DeepSeek 的同基座实验是 47 分。仔细排查后，他们发现朴素基线存在**熵坍缩（entropy collapse）、奖励噪声、训练不稳定**等一系列问题——社区里大量复现工作也遇到了同样的坑，说明 R1 论文里确实省略了不少关键训练细节。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/score.png)

> 图解：DAPO 在 Qwen2.5-32B 基座上的 AIME 2024 得分曲线，横轴是梯度更新步数。可以看到得分从接近 0 一路爬升到 50 分，并且只花了 DeepSeek-R1-Zero-Qwen-32B 一半的训练步数就超过了它的最终成绩（47 分）。

## 预备知识：从 PPO 到 GRPO

在讲 DAPO 之前，先快速过一遍它的起点。

**PPO（Proximal Policy Optimization）**通过截断重要性采样比率，把每次策略更新限制在旧策略附近的"信任域"内，从而稳定训练：

$$
\mathcal{J}_{\text{PPO}}(\theta) = \mathbb{E}\left[ \min\left( r_t(\theta)\hat{A}_t,\ \text{clip}\left( r_t(\theta), 1-\varepsilon, 1+\varepsilon \right)\hat{A}_t \right) \right]
$$

**GRPO（Group Relative Policy Optimization）**更进一步，直接砍掉价值函数（value function）：对同一个问题采样一组 $G$ 个回答，用组内奖励的均值和标准差来归一化，得到每个回答的优势（advantage）：

$$
\hat{A}_{i,t} = \frac{R_i - \text{mean}(\{R_i\}_{i=1}^G)}{\text{std}(\{R_i\}_{i=1}^G)}
$$

GRPO 相比 PPO 省掉了训练一个 value model 的成本，天然适合答案可验证的数学任务。DAPO 就是以 GRPO 为基线，在此基础上做四个关键改造。

另外有两个前置决策值得一提：

- **去掉 KL 惩罚项**。KL 项原本是为了防止模型偏离初始模型太远，这在 RLHF 对齐场景是合理的；但训练长推理模型时，输出分布本来就要大幅偏离 base model，KL 约束反而拖后腿。
- **用规则奖励代替奖励模型**。直接用"最终答案对不对"作为奖励（对 +1，错 -1），既避免了 reward hacking，又足够简单可靠。

## DAPO 算法总览

DAPO 的全称是 **D**ecoupled **C**lip and **D**ynamic s**A**mpling **P**olicy **O**ptimization。它对每个问题 $q$ 采样一组输出 $\{o_i\}_{i=1}^G$，通过如下目标优化策略：

$$
\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}_{(q,a)\sim \mathcal{D}, \{o_i\}\sim \pi_{\theta_{\text{old}}}}\left[ \frac{1}{\sum_{i=1}^{G}|o_i|}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|} \min\left( r_{i,t}(\theta)\hat{A}_{i,t},\ \text{clip}\left( r_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}} \right)\hat{A}_{i,t} \right) \right]
$$

$$
\text{s.t.}\quad 0 < \Big|\{o_i \mid \texttt{is\_equivalent}(a, o_i)\}\Big| < G
$$

其中 $r_{i,t}(\theta)$ 是新旧策略的概率比率。细心的读者可能已经发现了两处"不对劲"：截断上下限被拆成了 $\varepsilon_{\text{low}}$ 和 $\varepsilon_{\text{high}}$ 两个值，约束条件也要求每组里必须有对有错。这正是后面两个技巧的体现。下面逐个拆解这四个技巧。

### 技巧一：Clip-Higher——给探索留出上升通道

用朴素 PPO/GRPO 训练时，作者观察到**熵坍缩**现象：随着训练进行，策略的熵迅速下降，同一组采样出来的回答几乎一模一样。这意味着探索能力枯竭、策略过早确定化，训练根本 scale 不起来。

病根在哪？在 PPO-Clip 的**上截断**。当 $\varepsilon = 0.2$ 且优势为正时，一个概率 0.9 的"利用型" token 理论上可以把概率推到 1.08（实际就是 0.999 附近），而一个概率只有 0.01 的"探索型" token，最多只能推到 0.012——低概率 token 的上升通道被卡死了。

实验数据也支持这个直觉：被上截断的 token，其平均概率普遍低于 0.2，说明上截断恰恰压制了那些本应该被鼓励的探索 token。

**Clip-Higher** 的做法很直接：把截断范围解耦为 $\varepsilon_{\text{low}}$ 和 $\varepsilon_{\text{high}}$，提高 $\varepsilon_{\text{high}}$ 给低概率 token 更多上涨空间，同时保持 $\varepsilon_{\text{low}}$ 不变——因为调低下限会把 token 概率压到 0，导致采样空间坍缩。

![Figure 2a](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/3.1.3.png) ![Figure 2b](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/3.2.1.png)

> 图解：左图是训练中被上截断 token 的平均概率，数值很低（普遍小于 0.2），印证"上截断主要压制低概率探索 token"的判断；右图是训练过程中"一组采样全对"（accuracy = 1）的 prompt 比例，它随训练不断升高——这正是下一个技巧要解决的问题：这些 prompt 的梯度为零，纯粹浪费算力。

![Figure 3a](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/3.1.2.png) ![Figure 3b](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/3.1.1.png)

> 图解：应用 Clip-Higher 前后在 AIME 测试集上的准确率（左）与模型生成概率的熵（右）。提高 $\varepsilon_{\text{high}}$ 后，策略熵明显抬升，样本多样性增强，准确率也随之改善。这个设计的聪明之处在于：它没有引入任何新机制，只是把 PPO 里一个"上下对称"的默认设定拆开，对准了长推理 RL 场景的真实痛点。

### 技巧二：Dynamic Sampling——把零梯度的样本踢出 batch

GRPO 有一个隐蔽的效率问题：**梯度消失**。如果一个 prompt 采样的所有回答全对（或全错），组内奖励全部相同，归一化之后优势全为零——这个 prompt 对梯度没有任何贡献。

更麻烦的是，随着训练进行，"全对"的 prompt 越来越多（见上面右图），每个 batch 里真正有效的 prompt 越来越少，梯度方差变大、信号变弱，样本效率持续恶化。

**Dynamic Sampling** 的做法是：**过采样 + 过滤**。先多采一些 prompt，把 accuracy 等于 0 或 1 的整组样本直接丢掉，直到 batch 被"有对有错"的样本填满。采样成本是动态的，但作者指出这并不显著拖慢训练——因为在同步生成且未做流水线的系统里，生成时间本来就由长尾样本主导；而且实验显示收敛速度反而更快。

### 技巧三：Token-Level Policy Gradient Loss——让长回答不再"人微言轻"

原始 GRPO 在**样本级**计算损失：先在每个样本内部对 token 取平均，再跨样本平均。这样每个样本权重相同，看起来公平，但在长 CoT 场景下有两个副作用：

- 高质量的长回答里，每个 token 对总损失的贡献被摊薄，模型学不到其中的推理模式；
- 过长的回答往往伴随乱码、复读等低质模式，样本级损失无法有效惩罚这些模式，导致熵和回答长度不健康地膨胀。

![Figure 4a](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/3.3.1.png) ![Figure 4b](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/3.3.2.png)

> 图解：Token-level loss 对模型生成概率熵（左）和平均回答长度（右）的影响。改用 token 级损失后，长度增长明显更健康，熵的增长也得到抑制。

**Token-level Policy Gradient Loss** 把归一化从"每样本平均"改成"全 batch 总 token 数归一"：

$$
\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_{i=1}^{G}|o_i|}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|} \min\left( r_{i,t}(\theta)\hat{A}_{i,t},\ \text{clip}\left( r_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}} \right)\hat{A}_{i,t} \right) \right]
$$

这样一来，长序列对梯度的贡献和其 token 数成正比；同时从单个 token 的视角看，某种生成模式如果拉高了奖励，无论它出现在长回答还是短回答里，都会被同等地强化或抑制。值得注意的是，这个技巧在 AIME 上的直接涨分不多，但它显著提升了训练稳定性——属于"看不见但很重要"的工程型改进。

### 技巧四：Overlong Reward Shaping——别让"超时"成为噪声

RL 训练通常会给生成设一个最大长度，超长的样本会被截断。默认做法是给截断样本一个惩罚性奖励，但作者发现这引入了大量**奖励噪声**：一段本来推理得不错的过程，仅仅因为太长就被扣分，这会干扰模型对自己推理质量的判断。

作者分两步解决这个问题：

**第一步：Overlong Filtering（超长过滤）**。直接把被截断样本的损失 mask 掉，不让它们参与训练。实验表明这显著稳定了训练并提升了性能。

![Figure 5a](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/3.4.1.png) ![Figure 5b](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/3.4.2.png)

> 图解：应用 Overlong Reward Shaping 前后，模型在 AIME 上的准确率（左）与生成概率熵（右）的对比。可以看到过滤截断样本后训练更稳定、性能更高。

**第二步：Soft Overlong Punishment（软惩罚）**。光过滤有个副作用——模型对超长样本完全没有感知，到训练后期超长回答会越积越多。软惩罚设了一个惩罚区间：在区间起点之前不罚，进入区间后随长度线性加罚，超过最大长度才罚满 -1：

$$
R_{\text{length}}(y) =
\begin{cases}
0, & |y| \le L_{\max} - L_{\text{cache}} \\
\dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\
-1, & L_{\max} < |y|
\end{cases}
$$

这个惩罚叠加在原有的规则奖励上，温和地引导模型避开过度冗长的回答，而不是粗暴地一刀切。

### 数据集：DAPO-Math-17K

算法之外，数据也得配套。网页和竞赛题库里的数学答案格式五花八门（表达式、公式、数值），规则解析很容易出错。受 AIME 启发，团队把答案统一改造成**整数**：比如原题答案是 $\frac{a+\sqrt{b}}{c}$，就让 LLM 改写题目，让答案变成 $a+b+c$。

改写过程本身用 LLM 完成，并设计了四步思维框架（提取答案格式、重写题目、求解验证、给出整数答案）加 few-shot 示例来抑制幻觉。最终得到 **DAPO-Math-17K**：17K 个 prompt，每个都配一个整数答案，规则判定既准确又难以被 hack。

## 实验：每一步改造都在涨分

训练基于 **verl** 框架，基线算法是朴素 GRPO。关键超参数：AdamW 优化器、恒定学习率 $1\times10^{-6}$、每步 rollout batch 512 个 prompt × 每组采样 16 个回答、Clip-Higher 取 $\varepsilon_{\text{low}}=0.2$、$\varepsilon_{\text{high}}=0.28$，期望最大长度 16384 token + 4096 token 软惩罚区间（硬上限 20480 token）。AIME 评测重复 32 次取平均（avg@32），采样温度 1.0、topp 0.7。

核心结果是渐进式的——每加一个技巧涨几分，从 30 分一路加到 50 分：

| 模型 / 配置 | AIME24 (avg@32) |
| --- | --- |
| DeepSeek-R1-Zero-Qwen-32B | 47 |
| Naive GRPO | 30 |
| + Overlong Filtering | 36 |
| + Clip-Higher | 38 |
| + Soft Overlong Punishment | 41 |
| + Token-level Loss | 42 |
| + Dynamic Sampling（**DAPO**） | **50** |

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/4.1.1.png)

> 图解：应用 Dynamic Sampling 前后的训练曲线对比。虽然过滤机制采样量增加了，但由于剔除了零梯度样本、减少了所需训练步数，模型的收敛时间反而更短——效率没有受损，反而受益。

### 训练动力学：四个必须盯死的监控指标

作者反复强调一个观点：大规模 RL 本质上是复杂的系统工程，任何子系统的微小改动都可能被迭代过程放大，产生意料之外的后果。所以他们强烈建议持续监控四个关键指标：

![Figure 7a](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/length.png) ![Figure 7b](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/reward.png)

![Figure 7c](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/entropy.png) ![Figure 7d](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DAPO-An-Open-Source-LLM-Reinforcement-Learning-System-at-Scale/figures/prob.png)

> 图解：DAPO 训练过程中的四项监控曲线——平均回答长度、奖励得分、生成熵、平均生成概率。长度扩张给模型更大的探索空间，但也会停滞甚至回落；奖励通常稳定上升，但训练集奖励和验证集准确率往往相关性不大（提示过拟合）；熵需要维持在合理区间，过低丧失探索、过高出现乱码复读；Clip-Higher 之后，保持熵缓慢上行、概率缓慢下行是有利于性能的状态。

- **回答长度**：与训练稳定性和性能强相关，通常会配合验证集准确率一起判断实验是否在恶化。
- **奖励曲线**：一般稳定上升，说明奖励信号可靠时模型能稳健拟合训练分布；但训练集最终奖励和验证集准确率相关性很小，存在过拟合。
- **生成熵**：太低说明分布过锐、探索枯竭；太高常伴随乱码和复读，要保持在一个健康区间。
- **生成概率**：与熵互为镜像，作者的经验是熵缓慢上行、概率缓慢下行的状态最有利于性能提升。

### Case Study：反思行为是"长"出来的

训练过程中还观察到一个有趣现象：模型不仅会强化已有的有效推理模式，还会逐渐**涌现出训练初期完全不存在的推理模式**。

一个典型例子是"反思与回溯"：训练早期的模型几乎不会检查自己的推理步骤，而随着 RL 推进，模型会在解题中途停下来——"等等，我们从另一个角度重新想一下这个二面角"——然后推翻重来。这意味着 RL 通过显式的奖励激励，让模型自己探索出了监督学习很难教出来的元认知行为，也为理解推理能力的涌现机制提供了新的研究线索。

## 总结与展望

- **痛点真实**：朴素 GRPO 在 32B 基座上只有 AIME 30 分，熵坍缩、零梯度样本、token 加权失衡、奖励噪声四个问题互相纠缠。
- **方案轻量**：DAPO 的四个技巧——Clip-Higher、Dynamic Sampling、Token-Level Loss、Overlong Reward Shaping——都不引入新架构，全部是对训练目标的精准"微手术"，且能叠加生效，逐级涨分。
- **结果硬核**：Qwen2.5-32B 上 AIME 2024 拿 50 分，用 50% 的训练步数超过 DeepSeek-R1-Zero-Qwen-32B 的 47 分。
- **完全开源**：算法、基于 verl 的训练代码、DAPO-Math-17K 数据集全部开放，这是它比论文本身更有价值的部分。
- **方法论启示**：大规模 RL 是系统工程，熵、长度、奖励、概率这四条曲线是排障的第一抓手。

展望来看，DAPO 给出的配方主要在数学任务上验证，向代码、Agent 等更多可验证任务迁移是一个自然的方向；同时"反思行为如何在 RL 中涌现"这一观察，也打开了理解推理能力习得机制的大门。

> 本文参考自 [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)