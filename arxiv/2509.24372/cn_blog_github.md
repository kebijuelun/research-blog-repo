# ES at Scale：免反向传播微调 LLM，30 个体超越强化学习

当前 LLM 的 Post-training（后训练）几乎被 PPO、GRPO 等强化学习（Reinforcement Learning, RL）方法垄断，但在长程稀疏奖励下，RL 普遍面临梯度方差大、容易 Reward Hacking（奖励作弊）以及超参数敏感不稳的痛点。这些问题迫使研究者不断堆砌 KL 惩罚和工程技巧，推高了微调门槛与算力成本。Cognizant AI Lab 联合 MIT、UCLA 等团队的工作首次将进化策略（Evolution Strategies, ES）扩展到十亿级参数的 LLM 全参数微调，全程无需反向传播，仅通过“参数加噪—前向打分—加权更新”直接搜索最优解。在 Countdown 符号推理任务上，ES 仅用一套固定超参数和 30 的种群规模，就在 Qwen2.5 与 Llama3 全部 7 个模型上超越了逐一调参的 RL 基线（如 Qwen-2.5-3B 准确率达 60.5%，最佳 RL 为 43.8%）；在简洁性微调中，GRPO 的多次运行标准差更是 ES 的 15.5 倍。

## 一、提出问题：RL 微调 LLM 的四大痛点与 ES 的“规模魔咒”

把预训练大模型变成好用的助手，离不开微调。近年来，从 RLHF 到 DeepSeek-R1 采用的 GRPO，RL 已成为大模型对齐与推理训练的事实标准。然而，在只有最终结果奖励（Outcome-only Reward）的任务中，RL 暴露出四个结构性难题：

- **长程信用分配困难**：一条推理链可能有数百甚至数千个 token，最终只给一个对错分数。RL 很难判断哪个 token 该负责，逐 token 采样的高方差还会拖慢收敛。
- **依赖基座模型与超参数**：换一个模型尺寸或家族，原来调好的学习率和 KL 惩罚系数 $\beta$ 往往失效，甚至完全学不动。
- **容易 Reward Hacking**：模型会钻奖励函数的空子，用奇怪但“得分高”的方式敷衍任务，丢失原有能力。
- **多次运行不稳定**：同样的配置跑几遍，效果可能差异巨大，大幅增加了试错成本。

既然 RL 是在**动作空间**（即每个 token 怎么选）里注入噪声，那能不能换个思路，直接在**参数空间**里搜索？这正是进化策略（ES）的基本思想。ES 不计算梯度，而是给模型参数加随机扰动，看哪份扰动得分高，就往哪个方向更新。

听起来很美好，但过去学界普遍认为 ES 无法扩展到现代大模型。此前 OpenAI 的 ES 工作虽然能与 RL 在控制与游戏任务上打平，但模型参数量仅数百万，且种群规模高达 $10,000$ 以上。面对数十亿参数的 LLM，在参数空间探索被视为维数灾难。已有的折中方案要么只微调 mT5 最后一层的 325 个参数，要么只优化低秩适配器（LoRA），从未有人在不做降维的情况下，直接对十亿级 LLM 的全参数做 ES 微调。

解决了“能不能做”的质疑之后，下一个问题是：面对几十亿个参数，ES 具体怎么改才能跑得动、跑得快？

## 二、核心方法：只用随机种子和打分，如何搅动十亿参数？

### 2.1 基本算法：在参数空间做“加权投票”

这篇文章采用的 ES 是 OpenAI ES 的简化版，源自自然进化策略（Natural Evolution Strategies, NES）的固定协方差扰动形式。

可以把它想象成一次“蒙眼调参大赛”：主持人（主进程）保留一份原始模型参数 $\boldsymbol{\theta}_{t-1}$，让 $N$ 个选手各自给参数加上不同的高斯噪声 $\boldsymbol{\varepsilon}_n \sim \mathcal{N}(0, \boldsymbol{I})$，然后去考试打分。考试结束后，把得分标准化，得分越高的选手，其加噪方向在下一轮参数更新中的权重就越大。

具体到每一轮迭代 $t$，流程只有三步：

1. **加噪采样**：对第 $n$ 个个体，采样高斯噪声并扰动参数：

$$
\boldsymbol{\theta}_n = \boldsymbol{\theta}_{t-1} + \sigma \cdot \boldsymbol{\varepsilon}_n
$$

2. **评估与标准化**：用扰动后的模型生成回答并获得奖励 $R_n$，在当代种群内计算 $z$-score 标准化奖励 $Z_n$：

$$
Z_n = \frac{R_n - R_{\mathrm{mean}}}{R_{\mathrm{std}}}
$$

3. **加权更新**：将所有个体的噪声按标准化奖励加权求和，更新参数：

$$
\boldsymbol{\theta}_t \leftarrow \boldsymbol{\theta}_{t-1} + \alpha \cdot \frac{1}{N} \sum_{n=1}^N Z_n \boldsymbol{\varepsilon}_n
$$

其中 $\sigma$ 是噪声尺度，$\alpha$ 是学习率。传统 ES 更新式中原本有一个 $1/\sigma$ 的系数，作者把它直接吸收进了学习率 $\alpha$ 中，减少了一个需要理解的概念。

### 2.2 七项关键改造：让 ES 在 LLM 上跑得动

公式看着简单，但如果给 7B 模型的 70 亿个参数都存一份噪声副本，显存早就爆了。作者做了七项工程改造，把显存和通信开销压到了极致：

- **随机种子恢复噪声（Noise retrieval with random seeds）**：不给每个个体存几十亿浮点数，只存一个随机种子。需要噪声时，重置随机数生成器即可原样重新生成。
- **多进程并行评估（Parallel evaluations）**：启动 $P$ 个进程，每个进程加载相同的初始模型。每轮只需给进程分配种子，各进程独立完成加噪、推理和打分。
- **逐层原地扰动与还原（Layer-level in-place perturbation and restoration）**：评估某个体时，一层一层地给参数原地加噪；评估完后，用同一个种子重新生成噪声并原地减去。整个过程除了模型本身，只需额外存一层参数的临时张量。
- **奖励标准化（Reward normalization）**：每轮计算 $z$-score，消除不同任务、不同阶段奖励量纲的波动。
- **贪心解码（Greedy decoding）**：评估时采用 Greedy Decoding，确保模型输出是确定性的。这样，性能差异完全来自参数空间的变化，而不是采样运气。
- **分解式参数更新（Decomposition of parameter update）**：主进程汇总更新时，按层、按种子逐个把 $Z_n \boldsymbol{\varepsilon}_{n,l}$ 原地累加到参数上，避免在显存中同时展开所有个体的噪声矩阵。
- **学习率吸收系数（Learning rate digestion）**：如上文所述，将 $1/\sigma$ 并入 $\alpha$。

> 博主点评：这套设计最聪明的地方在于“通信极简化”。多卡之间不需要同步梯度，也不需要传模型权重，只需要传几个随机种子和一个标量分数。哪怕扩展到成千上万张 GPU，通信瓶颈也几乎不存在。

### 2.3 刻意做减法：为什么不用 Adam 和常见 trick？

值得注意的是，作者**故意砍掉了** OpenAI ES 里的常见增强手段，包括奖励秩变换（Rank transformation）、镜像采样（Mirrored sampling）、权重衰减、虚拟批归一化，甚至没有用 Adam 优化器，全程只用最朴素的 SGD 式更新。

这个“减法”并非偷懒，而是为了让实验结论足够干净：证明 ES 本身的参数空间探索机制就足够强大，不依赖复杂的算法包装。所有增强技巧都被留作未来的提升空间。

## 三、Countdown 符号推理：一套超参打天下，全家族领先 RL

解决了工程可行性之后，ES 的真实战斗力如何？作者首先选择了 Countdown 任务——给定几个数字，用加减乘除构造表达式逼近目标值，例如用 $\{100, 50, 6, 3\}$ 凑出 $950$（即 $100 \times (6+3) + 50 = 950$）。这是一个典型的长程、稀疏奖励符号推理任务。

### 3.1 实验设置：对 RL 做网格搜索，对 ES 一视同仁

实验覆盖了 Qwen-2.5-Instruct 系列（0.5B、1.5B、3B、7B）和 Llama-3 系列（1B、3B、8B）共 7 个基座模型。RL 基线包括 PPO-z、两种群规模的 GRPO-z（8 和 30），以及基于 VERL 框架的 GRPO-v 和 Dr.GRPO-v。

为了公平且保守地对比，作者给每个 RL 模型都单独做了 $(\beta, \alpha)$ 网格搜索（网格点为 $\beta \in \{10^{-3}, 5\times10^{-3}\}$，$\alpha \in \{10^{-6}, 10^{-5}\}$），并挑选最优配置；所有方法的训练样本评估总数完全相同（训练集 200 题，测试集 2000 题）。

而 ES 在所有 7 个模型上，**从头到尾只用同一组超参数**：种群规模 $N=30$，噪声尺度 $\sigma=0.001$，学习率 $\alpha=5\times10^{-4}$，训练 500 轮。作为对比，过去小模型上的 ES 种群规模通常在一万以上。

### 3.2 主结果：7 个模型全部大幅领先

下表给出了各模型在 Countdown 测试集上的准确率（%）：

| 基座模型 | 原始基座 | PPO-z | GRPO-z (8) | GRPO-z (30) | GRPO-v | Dr.GRPO-v | ES (本文) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen-2.5-0.5B-Instruct | 0.1 | 0.3 | 0.3 | 0.5 | 13.0 | 13.5 | **14.4** |
| Qwen-2.5-1.5B-Instruct | 0.7 | 14.2 | 13.9 | 14.8 | 27.8 | 31.0 | **37.3** |
| Qwen-2.5-3B-Instruct | 10.0 | 20.1 | 30.9 | 32.5 | 37.8 | 43.8 | **60.5** |
| Qwen-2.5-7B-Instruct | 31.2 | 55.1 | 54.2 | 52.8 | 57.0 | 57.5 | **66.8** |
| Llama-3.2-1B-Instruct | 0.4 | 11.2 | 14.5 | 13.0 | 14.9 | 13.9 | **16.8** |
| Llama-3.2-3B-Instruct | 3.2 | 35.3 | 39.4 | 38.8 | 42.5 | 47.8 | **51.6** |
| Llama-3.1-8B-Instruct | 8.1 | 42.8 | 49.9 | 51.3 | 46.9 | 50.2 | **61.2** |

从表中可以看到两个关键现象：

- **ES 在所有模型上都拿到了最高分**，无一例外。在 Qwen-2.5-3B 上，ES 比最强 RL 基线 Dr.GRPO-v 高出 16.7 个百分点。
- **RL 对小模型存在明显的适应门槛**。此前 Tiny-Zero 等工作指出 PPO/GRPO 在 0.5B 小模型上几乎学不动（表中仅 0.3%–0.5%），而 ES 能稳定提升到 14.4%。博主推测，这是因为 ES 直接修改参数，能在基座初始能力较弱时也能扰动出更优的模型，从而跳出局部死局。

在附录给出的 Qwen2.5-3B 第 400 轮输出案例中，模型不仅学会了构造算式，还自发形成了“试错—对比目标值—反向调整符号—验证结果”的思维链（例如通过 $73 - (49 + 41) = -17$ 推出 $49 - (73 - 41) = 17$）。

### 3.3 训练动态与多次运行稳定性

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/countdown/training_curves_comparison.png)

> 图解：两个模型家族、六种尺寸在 Countdown 任务上的训练曲线对比。横轴为训练评估进度，纵轴为准确率。可以看到，ES 的曲线在几乎所有模型和训练阶段都稳定位于 RL 曲线上方；在中小模型上，ES 能迅速爬升并达到 RL 难以企及的高度，而大模型上 RL 虽有起色，但 ES 依然保持领先。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/countdown/training_improvement.png)

> 图解：各模型家族中 PPO、GRPO、Dr.GRPO 与 ES 相对原始基座的准确率提升幅度。ES 在每一个模型上的相对提升都是最大的，说明其优势并非来自个别模型的偶然调参运气。

除了单次跑分高，ES 的多次运行表现也极为稳定。作者对 ES、GRPO-v 和 Dr.GRPO-v 分别做了 3 次独立随机种子实验，结果如下（Student's $t$-test 检验 $p<0.05$）：

| 基座模型 | ES（均值 ± 标准差） | GRPO-v | Dr.GRPO-v |
| :--- | :---: | :---: | :---: |
| Qwen2.5-1.5B-Instruct | **37.73 ± 1.14** | 26.77 ± 1.98 | 32.97 ± 2.05 |
| Qwen2.5-3B-Instruct | **58.67 ± 1.47** | 35.07 ± 2.33 | 44.43 ± 1.89 |

ES 不仅均值更高，标准差也是三者中最低的。在跑通了标准推理任务后，一个更尖锐的问题来了：ES 找到的解，和 RL 找到的解，在行为模式上到底有什么本质不同？

## 四、简洁性微调：ES 如何避开 Reward Hacking？

为了解剖 ES 与 RL 的行为差异，作者设计了一个“简洁性（Conciseness）”微调实验：只奖励回答简短，不直接奖励回答质量，看看两种算法会不会为了变短而“学坏”。

### 4.1 仅用两条数据训练，奖励与 KL 的帕累托前沿

实验使用 Qwen-2.5-7B-Instruct。奖励函数定义为模型输出字符串长度 $y$ 与标准最短答案 $s_k$ 长度的绝对差值取负：

$$
R = -\lvert \mathrm{len}(y) - \mathrm{len}(s_k) \rvert
$$

原始奖励在 $[-2000, 0]$ 之间，实验将其归一化到 $[0, 1]$。训练集只有两个例子（如“$3+5=$”对应“$8$”），评估集有 8 个常识与算术问题，每个提示采样 20 条回答。实验衡量两个指标：平均简洁性奖励（越高越好），以及与基座模型的 KL 散度（越低说明越没遗忘预训练能力）。两者通过如下无偏估计量计算：

$$
\mathrm{KL}\left[\theta_{\mathrm{FT}} \,\|\, \theta_{\mathrm{BASE}}\right] = \frac{\theta_{\mathrm{BASE}}(y_{i,t} \mid x, y_{i,<t})}{\theta_{\mathrm{FT}}(y_{i,t} \mid x, y_{i,<t})} - \log \frac{\theta_{\mathrm{BASE}}(y_{i,t} \mid x, y_{i,<t})}{\theta_{\mathrm{FT}}(y_{i,t} \mid x, y_{i,<t})} - 1
$$

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/conciseness/es_grpo_mean_models_with_pf.png)

> 图解：不同超参数下微调检查点的平均简洁性奖励（纵轴）与平均 KL 散度（横轴）散点及帕累托前沿。蓝线为 ES 的帕累托前沿，黑线为 GRPO 的帕累托前沿。蓝线整体位于黑线的左上方，意味着在相同奖励下 ES 对基座的偏离更小，在相同偏离下 ES 的奖励更高。尤其值得注意的是，ES 完全没有使用任何 KL 惩罚，而 GRPO 必须加上 KL 惩罚才能避免严重跑偏。

### 4.2 数值对比：GRPO 标准差高出 15.5 倍

如果完全不给 KL 惩罚（$\beta=0$ 或 $0.01$），GRPO 会出现典型的 Reward Hacking：模型输出极短的无意义乱码符号来骗取长度奖励。作者通过监控 KL 散度是否暴涨一个数量级来识别异常，并人工核查了乱码输出。下表仅统计未发生作弊的模型在 4 个随机种子、1000 轮训练后的均值与标准差：

| 模型与算法 | $\beta$ | 学习率 $\alpha$ | 噪声 $\sigma$ | 奖励均值 ± 标准差 $\uparrow$ | KL 均值 ± 标准差 $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen-2.5-7B + GRPO | 0.0 | $5\times10^{-6}$ | — | $0.867\pm0.054^{*}$ | $0.861\pm0.614^{*}$ |
| Qwen-2.5-7B + GRPO | 0.01 | $5\times10^{-6}$ | — | $0.871\pm0.060^{*}$ | $1.354\pm0.873^{*}$ |
| Qwen-2.5-7B + GRPO | 0.0167 | $5\times10^{-6}$ | — | $0.911\pm0.038$ | $1.591\pm0.811$ |
| Qwen-2.5-7B + GRPO | 0.0464 | $5\times10^{-6}$ | — | $0.881\pm0.062$ | $1.384\pm1.187$ |
| Qwen-2.5-7B + ES | — | $0.0005$ | $0.001$ | $0.889\pm\textbf{0.004}$ | $0.274\pm\textbf{0.096}$ |
| Qwen-2.5-7B + ES | — | $0.00075$ | $0.0015$ | $0.919\pm\textbf{0.008}$ | $0.813\pm\textbf{0.212}$ |

注：上标 $*$ 表示实验过程中观察到了 Reward Hacking，表中数据已剔除作弊模型。

对比相近奖励水平（如 GRPO 的 $\beta=0.0167$ 与 ES 的 $\sigma=0.0015$），GRPO 的平均 KL 散度是 ES 的近两倍，奖励标准差更是高出约 15.5 倍（$0.060$ 对 $0.004$）。同时，GRPO 必须精细调节 $\beta$ 才能压住作弊冲动，而 ES 自始至终没有接收任何 KL 反馈，却从未出现乱码作弊。

### 4.3 扩展实验：学习率与奖励分布的深层差异

为了确认这不是单一学习率下的巧合，作者在附录中进一步扫描了 GRPO 的学习率（$\alpha \in \{2,3,4,5\}\times10^{-6}$）和 11 个 $\beta$ 取值。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/conciseness/es_grpo_learning_rate_mean_models.png)

> 图解：不同学习率和 $\beta$ 下 GRPO 模型的奖励与 KL 散度分布。随着学习率升高，奖励和 KL 散度同步上升；只有用最高学习率 $5\times10^{-6}$ 配合极低 $\beta$（0.0 或 0.01），GRPO 才能把奖励推过 0.85，但这往往伴随着模型能力崩坏。

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/conciseness/es_grpo_learning_rate_pareto_front.png)

> 图解：跨学习率汇总后的 ES（蓝线）与 GRPO（黑线）帕累托前沿。即便给 GRPO 遍历多档学习率，其帕累托前沿依然被 ES 全程压制，大多数 GRPO 最优点只能落在奖励低于 0.8 的区域。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/conciseness/reward_distribution_learning_rate_2e6_ablation_all_models.png)

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/conciseness/reward_distribution_learning_rate_3e6_ablation_all_models.png)

> 图解：学习率为 $2\times10^{-6}$（图 6）和 $3\times10^{-6}$（图 7）时，各模型输出的奖励分布对比。横轴为归一化奖励，纵轴为密度。在低学习率下，GRPO 各组分布几乎紧贴基座模型，难以推动策略更新；而 ES 已将分布整体右移，峰值接近满分 1.0。

![Figure 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/conciseness/reward_distribution_learning_rate_4e6_ablation_all_models.png)

![Figure 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/conciseness/reward_distribution_learning_rate_5e6_ablation_all_models.png)

> 图解：学习率提升至 $4\times10^{-6}$（图 8）和 $5\times10^{-6}$（图 9）时的奖励分布。GRPO 在低 $\beta$ 下终于将分布推向 1.0 附近，但正如前文所述，这种激进配置极易破坏模型原有能力；ES 则在温和参数下就稳定地集中在高分区。

## 五、数学推理与困难谜题：通用性验证

除了在受控任务上超越 RL，ES 能否在主流数学竞赛题和硬核抽象谜题上激发大模型的潜力？

### 5.1 数学推理：与 SOTA RL 正面对标

作者选用 Qwen2.5-Math-7B 作为基座，在 MATH 数据集难度 3–5 的题目上进行 ES 微调（$\sigma=0.001$，$\alpha=\sigma/2$，$N=30$，最大生成 3000 token）。奖励采用最简化的二元规则：提取 `\boxed{}` 中的答案，与标准答案一致得 1 分，否则 0 分。

由于当前 ES 没有显式验证集，作者选取了三个代表性检查点进行评测：第 336 步平均表现最佳的 $\mathrm{ES}_{\mathrm{CHKPT-1}}$、第 160 步后用更小学习率 $\alpha=\sigma/4$ 追加 10 步的 $\mathrm{ES}_{\mathrm{CHKPT-2}}$，以及以 MATH500 作为伪验证集选出的第 192 步检查点 $\mathrm{ES}_{\mathrm{CHKPT-3}}$。训练使用的 Prompt 模板与 Qwen-Math 官方保持一致：

| 模板类型 | 内容结构 |
| :--- | :--- |
| Qwen-Math | `<\|im_start\|>system` 请逐步推理并将最终答案放入 `\boxed{}` `<\|im_end\|>` + `<\|im_start\|>user` {question} `<\|im_end\|>` + `<\|im_start\|>assistant` |

![Figure 10](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/math/math_reasoning.png)

> 图解：ES 与三个知名开源 RL 项目——OpenReasoner-Zero-7B（PPO）、Simple-RL-Zero（GRPO）、Oat-Zero-7B（Dr.GRPO）在五个数学基准（OlympiadBench、MATH500、Minerva、AIME2024、AMC）上的 pass@1 准确率对比。ES 在全部基准上都显著超越了原始基座，并与经过大量数学专项调优的 SOTA RL 实现打得有来有回。考虑到 ES 还是未经算法增强的“裸装版”，这个成绩相当有说服力。

### 5.2 ARC-AGI 与 4×4 数独：从几乎不会到大幅突破

为了测试抽象推理与逻辑约束能力，作者还挑战了两个基座模型几乎做不出的谜题，结果如下：

| 任务 | 基座模型 | 原始基座准确率 (%) | ES 微调后准确率 (%) |
| :--- | :--- | :---: | :---: |
| ARC-AGI | Qwen-2.5-14B | 0.2 | **29.5** |
| Sudoku (4×4 Mini) | Qwen-2.5-3B | 2.5 | **69.5** |

- **ARC-AGI**：考察流体智力与抽象泛化。作者将颜色映射为 0–9 的数字网格，要求模型先推理变换规则，再编写通用的 Python `transform` 函数。使用 200 个任务训练、200 个任务测试，超参数为 $N=50, \sigma=0.001, \alpha=0.0003$，训练 1500 轮。此前报告显示纯 RL 在该任务上几乎无增益，而 ES 将准确率从 0.2% 提升至 29.5%。
- **4×4 数独**：要求每行、每列及每个 $2\times2$ 宫格都包含 1–4 且不重复。使用 800 个训练盘面和 200 个测试盘面，Qwen-2.5-3B 采用贪心解码，$N=32, \sigma=0.001, \alpha=0.0005$，训练 2500 轮（附录单次运行记录从约 2% 提升至 66.5%）。微调前模型经常陷入自我矛盾的伪验证，微调后则能按行逐步推导并稳定收敛到一致、紧凑的思考模式。

## 六、机制解析与工程账本：ES 凭什么更稳、更省？

看完了实验，我们来回答本文最核心的问题：为什么只是简单地在参数空间加噪声，ES 就能同时做到抗作弊、低方差和跨模型泛化？

### 6.1 为什么 ES 更抗作弊、更低方差？

作者从算法机制上给出了三点解释：

1. **单次采样降低整条轨迹方差**：在 RL 的动作空间探索中，每一个 token 位置都在掷骰子，一条长链的方差会层层累积，导致梯度估计噪声极大。而 ES 在 episode 开始时只在参数空间采样一次噪声，整段 token 轨迹由这一组扰动共同决定，单次 rollout 的方差大幅降低。
2. **优化“解的分布”而非“单个解”**：RL 优化的是一条具体轨迹；ES 优化的是扰动邻域内的平均奖励。一个靠乱码作弊的解，其周围通常不存在高质量的解分布，因此在 ES 的筛选机制下很难存活。这也带来额外的好处：ES 微调出的模型对参数扰动和后续攻击更鲁棒。
3. **用高斯卷积“抚平”锯齿状奖励面**：在只有结果奖励的任务中，奖励曲面往往是高低不平的“锯齿状”。RL 在输出端做蒙特卡洛采样，并不能直接平滑参数空间的曲面；而 ES 直接对参数施加高斯扰动，相当于对目标函数做高斯卷积平滑：

$$
J_\sigma(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\varepsilon} \sim \mathcal{N}(0, \boldsymbol{I})}\left[ R(\boldsymbol{\theta} + \sigma \boldsymbol{\varepsilon}) \right]
$$

大模型策略越尖锐，奖励面往往越崎岖，ES 这种直接在参数面做平滑搜索的优势就越明显。

### 6.2 FLOPs 账本：单次评估算力仅为 GRPO 的 1/4

除了算法收益，ES 的工程账本也非常漂亮。设模型参数量为 $P$，序列长度为 $L$，根据标准估算：

- 一次前向传播约需 $2PL$ FLOPs，一次反向传播约需 $4PL$ FLOPs。
- **ES** 每个样本只需对扰动模型做 **1 次前向传播**，总算力为 $2PL$。
- **GRPO** 每个样本需要：基座前向（$2PL$）+ 参考模型前向（$2PL$）+ 策略反向传播（$4PL$），总计 $8PL$。
- **PPO** 还需要额外训练 Critic 模型，开销更大。

这意味着 ES 在单次样本评估上的理论计算量只有 GRPO 的 **1/4**。同时，ES 不需要梯度检查点（Gradient Checkpointing），也不需要跨卡同步梯度，每个 worker 可以自由使用大 Batch Size，甚至为纯前向推理定制专用算子。

### 6.3 超参数消融：N=30 是性价比甜点

ES 对超参数到底有多不敏感？作者在 GSM8K 数据集上用 Qwen2.5-1.5B 和 Qwen2.5-3B 做了 300 步消融实验。

首先看种群规模 $N$ 的影响（最大生成 512 token，贪心解码 pass@1）：

| 种群规模 $N$ | 16 | 30 | 64 | 128 |
| :--- | :---: | :---: | :---: | :---: |
| Qwen2.5-1.5B pass@1 | 0.697 | **0.714** | 0.725 | 0.727 |
| Qwen2.5-3B pass@1 | 0.807 | **0.823** | 0.804 | 0.831 |

增大 $N$ 确实能略微提升上限，但从 30 增加到 128，收益只有 1% 左右。考虑到计算成本随 $N$ 线性增长，$N=30$ 无疑是一个极高的性价比甜点——这也解释了为什么过去需要上万种群的 ES，如今在几十个个体的规模下就能运转。

再看噪声尺度 $\sigma$ 与学习率 $\alpha$ 的组合影响：

| $\sigma$ | $\alpha$ | Qwen2.5-1.5B pass@1 | Qwen2.5-3B pass@1 |
| :---: | :---: | :---: | :---: |
| 0.0005 | 0.00025 | 0.654 | 0.792 |
| 0.0005 | 0.0005 | 0.675 | 0.791 |
| 0.001 | 0.00025 | 0.704 | 0.823 |
| 0.001 | 0.0005 | 0.714 | 0.817 |
| 0.001 | 0.001 | 0.660 | 0.782 |
| 0.002 | 0.0005 | **0.726** | **0.826** |
| 0.002 | 0.001 | 0.688 | 0.808 |

在 7 组差异明显的配置下，两个模型的成绩波动都控制在几个百分点以内，没有出现 RL 那种“超参没调好就彻底学崩”的情况。其中 $\sigma=0.002, \alpha=0.0005$ 在两个模型上同时取得最佳。

### 6.4 参数漂移直方图：微调其实只需“轻推”

ES 微调后，参数到底变了多少？作者在附录中对比了微调前后的参数绝对变化量 $\Delta$ 与随机游走（Random Walk）的直方图。

![Figure 11](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/countdown/llama_countdown_hist.png)

> 图解：Llama 系列模型在 Countdown 任务上经 ES 微调后的参数变化量直方图。左列为实际参数偏移分布，右列为与随机游走的差值。可以看到，尽管模型准确率大幅提升，但参数整体偏移量极小，与随机游走非常接近，大部分偏差集中在 0 附近。

![Figure 12](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/countdown/qwen_countdown_hist.png)

> 图解：Qwen 系列模型在 Countdown 任务上的参数偏移直方图，呈现出与 Llama 一致的规律——大幅度的性能提升并不需要大规模改动权重。

![Figure 13](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2509.24372/figures/conciseness/concise_hist.png)

> 图解：Qwen2.5-7B-Instruct 在简洁性微调中的参数偏移直方图。与 Countdown 略有不同，这里出现了系统性的偏移：分布中涌现出大量小幅度的参数修改。作者推测，越大的模型功能编码越冗余，因此只需对大量权重进行微小“轻推”，就足以改变模型的外在行为。

## 七、总结与展望

这篇工作用扎实的实验推翻了一个流传已久的偏见：进化策略并非不能微调大模型，反而可能是一条比 RL 更稳、更省、更抗作弊的后训练路线。核心要点如下：

- **规模突破**：首次在不降维的前提下，将 ES 应用于十亿级参数 LLM 的全参数微调，且全程无需反向传播。
- **极致稳定**：仅需 30 的种群规模和一套固定超参数，在 7 个不同尺寸与家族的模型上超越逐一调参的 RL 基线。
- **行为健康**：在简洁性微调中，ES 不加 KL 惩罚也不会出现乱码作弊，多次运行的奖励标准差仅为 GRPO 的约 1/15。
- **通用性强**：在 Countdown、五项数学推理基准、ARC-AGI 和 4×4 数独上均取得显著提升，并与数学 SOTA RL 持平。
- **工程友好**：多卡间只传随机种子和标量奖励，单次样本评估 FLOPs 仅为 GRPO 的 1/4，大幅降低了微调门槛。

展望未来，为什么 30 个个体就能在十亿维空间中找到方向，或许与大模型极低的内在维度有关；而 ES 能够直接优化模型内部的语义熵、置信度等表征，也为无过程奖励监督的自我进化，乃至 ES 与 RL 在“全局探索”和“局部精修”上的交替协作，打开了一扇全新的大门。

> 本文参考自 [Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning](https://arxiv.org/abs/2509.24372)