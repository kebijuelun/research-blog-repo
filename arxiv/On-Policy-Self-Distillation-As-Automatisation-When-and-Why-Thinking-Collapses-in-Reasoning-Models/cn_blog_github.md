# OPSD：揭示推理模型思维坍缩的自动化根源

On-Policy Self-Distillation（OPSD，在线策略自蒸馏）凭借比 GRPO 更短的推理链和相当的准确率，正成为推理模型后训练的热门选择，但它在部分任务上会把推理链压缩到准确率暴跌，即**思维坍缩（Thinking Collapse）**。这篇论文要回答的就是：OPSD 什么时候会坍缩，以及背后的机制是什么。作者借用认知神经科学中“受控加工（Controlled Processing）”与“自动化加工（Automatic Processing）”的区分，结合逐点 $\mathcal{V}$-信息（PVI）证明：坍缩不是训练故障，而是练习驱动的**过度自动化（Over-automatisation）**。在 Qwen3-8B 上，用模型自身正确 Rollout 做教师上下文，会让 AIME-24 的 pass@1 骤降 27.3–27.7 个百分点；在分布外的 ZebraLogic XL 难度上，准确率更是从 38% 跌至 5%–7%。

## 一、背景：OPSD、思维坍缩与认知自动化

### 1.1 OPSD 的训练机制

OPSD 的核心思路是“自己教自己”：学生模型 $\pi_\theta(\cdot \mid x)$ 先对问题 $x$ 采样自己的 Rollout $y$，再由同一个模型（冻结的基座）在额外看到**特权上下文（Privileged Context）$c$**的条件下充当教师。这里的 $c$ 可以是标准答案、完整解题过程、环境反馈或系统提示词。学生通过逐 token 最小化 $f$-散度（如 Forward KL、Reverse KL 或 JSD）向教师对齐：

$$
\mathcal{L}(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, c \sim \mathcal{C}(x),\, y \sim \pi_\theta(\cdot \mid x)} \left[ \sum_{t=1}^{|y|} D_f\bigl(\pi_\theta(\cdot \mid x, y_{<t}) \,\|\, \pi(\cdot \mid x, c, y_{<t})\bigr) \right]
$$

以 Reverse KL 为例，其梯度可以写成一个 token 级的优势函数（Advantage）：

$$
A_t = \log \pi(y_t \mid x, c, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})
$$

相比 GRPO 等依赖可验证奖励的强化学习方法，OPSD 有三个明显优势：

- **信号更稠密**：$A_t$ 在每个 token 上都有定义，而 GRPO 把整个 Rollout 的单一奖励均匀摊到所有 token 上。
- **采样更省**：每个 prompt 通常只需 1 条 Rollout，而 GRPO 需要采样一组来估计基线。
- **无需额外教师**：教师就是加了上下文 $c$ 的同一个模型，不像离线蒸馏（OPD）需要单独训练大教师模型，且在线学习比离线 SFT 更不容易遗忘旧任务。

### 1.2 已有解释的盲区

近期多项研究观察到，OPSD 在缩短推理链的同时，有时会严重损害准确率。已有工作将其归因于答案与上下文之间的条件互信息 $I(y^*; c \mid x)$，或者认为教师看到答案后不再输出表达不确定性的高熵词（如 *wait*、*maybe*），学生也随之丢掉了自我纠错的“认知 token”。

但这些解释留下了三个空白：

1. **上下文属性纠缠**：完整解答既比最终答案长，又比最终答案包含更多推理信息。以往工作只定性对比上下文类型，从未独立控制其信息密度和长度。
2. **互信息缺乏实测**：理论上的互信息从未在真实模型上被量化估计，无法直接预测行为。
3. **领域归因存疑**：坍缩常被归咎于数学等特定训练领域，它是否会外溢到其他领域尚不清楚。

### 1.3 认知神经科学视角：从受控到自动化

作者引入了认知心理学中经典的区分：

- **受控加工（Controlled）**：缓慢、串行、容量有限，但能随任务需求灵活调整。模型的逐步推理（Chain-of-Thought）正是推理时计算信息的受控过程。
- **自动化加工（Automatic）**：快速、并行、省资源，但由刺激触发、缺乏灵活性。就像孩子算 $7+8$ 要逐个数数，成人则直接提取出 $15$。

自动化有两种形式，对应到 OPSD 中非常贴切：

- **内容自动化（Content Automatisation）**：把 $c$ 中的具体信息（如某道题的答案）直接存入权重，减少对显式推理的依赖。
- **程序自动化（Procedural Automatisation）**：把教师“如何使用 $c$”的方式编译进权重——即**更短的推理流程**，以及**倾向于直接听从给定上下文**。

这里有一个精妙的类比：**OPSD 是“练习（Practice）”，而 SFT 是“模仿（Imitation）”**。在练习中，教师已经知道答案，训练奖励的是“到达正确答案”，从而跳过了推导出答案的中间步骤；而 SFT 逐字模仿整条轨迹，要求复现每一步。自动化带来了效率，但也埋下了**过度自动化**的隐患——就像心理学里的 Stroop 效应或卢钦斯水壶实验，当情境已经改变，练熟的套路依然会不受控地跑出来，甚至让人忽略更优解。

> 博主点评：这个理论视角最漂亮的地方，在于它把“推理变短”从一种副作用重新定义为自动化的必然结果，并自然引出了“程序自动化”这一此前被忽视的安全隐患。

---

## 二、何时坍缩：上下文类型与任务难度的双重检验

明确了概念框架后，作者首先通过系统的对照实验回答两个问题：**RQ1（是否必然坍缩）**：思维坍缩取决于特权上下文的类型吗？**RQ2（是否跨域迁移）**：坍缩只留在训练域内，还是会扩散到其他领域并随难度加剧？

### 2.1 实验设置

- **训练数据**：从过滤后的 OpenThoughts-Math 竞赛题库中选出 4,765 道训练题，另留 300 道未见题作为测试集。
- **基座模型**：Qwen3-8B 与 Gemma-4-E4B（均开启 Thinking 模式），全参数微调，冻结基座作为教师，优化目标为对称 JSD。
- **特权上下文**（教师 Prompt 中位数长度按 Qwen3-8B 统计，包含问题本身）：
  - `ao`（Answer-Only）：仅给最终答案（124 tokens）。
  - `fs`（Full-Solution）：给数据集的完整解题过程（778 tokens）。
  - `rc`（Rollout-Correct）：模型自己采样且答案正确的 Rollout（5,440 tokens）。
  - `ru`（Rollout-Unfiltered）：模型自己采样、不校验对错的 Rollout（5,489 tokens）。
  - `rc-r1`：数据集中 DeepSeek-R1 的推理轨迹接标准解答（3,431 tokens）。
  - `rc-g4`：Gemma-4-E4B 的正确 Rollout（2,559 tokens，仅用于 Qwen3-8B）。
  - `rc-len-g4`：把 Qwen3-8B 自身的正确 Rollout 截断到与 Gemma-4-E4B 相同的长度（2,550 tokens），用于解耦“来源”与“长度”。
- **对照组**：在同样的 4,765 条正确自采样 Rollout 上做离线 SFT。
- **评估基准**：域内为 AIME 2024 / 2025（各 30 题）；域外为 ZebraLogic（1,000 道逻辑网格谜题，按搜索空间分 Small 到 XL 四档难度）和 MBPP+（378 道基础 Python 编程题）。

### 2.2 RQ1：Rollout 上下文触发坍缩，模型自身的 Rollout 最严重

在 Qwen3-8B 上，所有 Rollout 类上下文都在 pass@1 上造成了显著下降，其中模型自身的 `rc` 和 `ru` 最猛，AIME-24 pass@1 暴跌 27.3–27.7 个百分点；DeepSeek-R1 的 `rc-r1` 下降 18.5 分，Gemma-4-E4B 的 `rc-g4` 下降 8.9 分。即便把自身 Rollout 截短到 `rc-g4` 的长度（`rc-len-g4`），依然下降 19.4 分，说明**来源比长度更关键**。

与此同时，推理长度也被大幅压缩：`rc`/`ru` 平均缩短 54%–55%，而 `ao` 和 SFT 对照组的长度变化仅在 11% 以内，`fs` 也只缩短了约 21%。尤其值得注意的是：**SFT 模仿的是与 `rc` 完全相同的 Rollout，却没有发生坍缩**。这直接印证了前面的理论——Rollout 之所以致病，是因为它被当作“练习时的教师提示”，而非“逐字模仿的范本”。

为什么其他模型的 Rollout 影响较小？作者测量了这些轨迹在基座 Qwen3-8B 下的负对数似然（NLL，越低越像模型自己的话）：自身 Rollout 仅为 0.23 bits/token，DeepSeek-R1 为 0.68，Gemma-4-E4B 为 0.94。这个顺序与坍缩程度完全吻合——模型自己的解题风格，就像练习时记住的“例题实例”，最容易触发捷径。

### 2.3 RQ2：坍缩跨领域迁移，且随任务难度加剧

![Qwen3-8B 在 AIME-24 与 ZebraLogic 上的结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/qwen3_aime24_zebra_merged_rclen_v2.png)

> 图解：图 (a) 横轴为采样次数 $k$，纵轴为相对基座的 $\Delta\text{pass@}k$（AIME-24），只有 Rollout 类上下文显著拉低曲线（空心菱形表示 95% 置信区间不含 0）；(b) 为 AIME-24 推理长度相对基座的变化，Rollout 类缩短 35%–55%；(c) 横轴为 ZebraLogic 难度（Small 到 XL），纵轴为网格完全匹配准确率，简单题上各组均在 98% 以上，但在 XL 难度上 `rc`/`ru` 从 38% 跌至 5%–7%；(d) 为对应难度的推理长度变化，XL 上 `rc`/`ru` 缩短 52%–53%。

在域外的 ZebraLogic 上，规律非常清晰：

- **简单题（Small）**：模型几乎不需要深思，Rollout 学生虽然把推理压缩了 20%–36%，但准确率依然保持在 98%–100%，自动化“免费”提升了效率。
- **困难题（XL）**：基座模型需要长链条的受控搜索，过度自动化的学生却砍掉了最关键的推理，准确率崩盘，且这一问题严重外溢到了非数学的逻辑领域。
- **简单编程题（MBPP+）**：Qwen3-8B 的 `rc`/`ru` 把推理长度砍半（51%–52%），但除 $k=1$ 时有 2.3 分的轻微下滑外，$k \ge 5$ 时与基座持平。

### 2.4 教师推理长度预测学生压缩

这种压缩并非训练后才出现。在 300 道留出数学题上，加上特权上下文的推理时教师，其 Rollout 长度就能以 $r = 0.86$ 的相关性预测不带上下文的学生长度。

![教师与学生推理长度对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/qwen3_teacher_student_length_inline_rclen.png)

> 图解：横轴为教师（基座 + 特权上下文）的平均 Rollout 长度，纵轴为对应 OPSD 学生的平均 Rollout 长度，两者高度相关（$r = 0.86$）。自身 Rollout 的学生比教师还要短 19%–23%，而其他模型 Rollout 的学生比教师长 23%–25%，说明自身 Rollout 的学生不仅继承了教师的压缩，还进一步放大了捷径。

---

## 三、为何坍缩（上）：合成图任务拆解“信息密度”与“长度”

要弄清特权上下文究竟是如何驱动教师压缩推理的，必须解开“长度”与“信息量”的死结。作者设计了一个可控的合成最短路图任务。

### 3.1 受控变量与信息密度

作者生成了 25 个无向无权图，每个图有 25 个节点，源点 $s$ 到目标 $t$ 之间存在唯一的 10 跳最短路径，并配有 5 个绕行节点（detours）和 9 个分支节点（spurs），保证搜索具有真实的歧义性。

- **信息密度（Information Density）**：给教师展示最短路径的前 $k$ 个节点（$k=0$ 到 $11$）。用 $I_{\mathrm{BFS}}(k)$ 衡量该前缀消除了多少广度优先搜索（BFS）的成本：

$$
I_{\mathrm{BFS}}(k) = \frac{C(s) - C(e_k)}{C(s)} \in [0,1]
$$

其中 $C(a)$ 是从 $a$ 出发的 BFS 在弹出目标 $t$ 之前扩展的节点数，$e_k$ 是最后一个被揭示的节点。揭示节点数与信息密度是非线性的：走过一段必经之路可能不减少搜索量，而揭示某个关键岔路节点会让搜索量骤降。

- **无信息填充（Padding）**：在保持信息密度不变的情况下，向上下文中塞入 $P \in \{32, 64, \dots, 20480\}$ 个从词表随机采样的填充 token，并明确告知模型这些文本与任务无关。

### 3.2 用 PVI 统一度量“可用信息”

香农互信息衡量的是数据里包含多少信息，但模型受限于计算能力，加密后的文本香农信息不变，模型却读不懂。为此，作者采用了逐点 $\mathcal{V}$-信息（Pointwise $\mathcal{V}$-information，PVI），只计算**有计算边界的模型实际能利用的信息**：

$$
\textsc{pvi}(c \to y^* \mid x) = \underbrace{\log_2 p_{\mathrm{base}}(y^* \mid x, c, z_c)}_{\text{privileged}} - \underbrace{\log_2 p_{\mathrm{base}}(y^* \mid x, z_\emptyset)}_{\text{unprivileged}}
$$

其中 $z_c$ 和 $z_\emptyset$ 分别是固定采样的一条“带上下文推理轨迹”和“无上下文推理轨迹”。两项的差值（单位：bit）就是上下文 $c$ 的总效应：基座模型借助 $c$ 进行推理时，对正确答案 $y^*$ 额外提取到了多少比特的证据。

### 3.3 实验发现：两个维度独立作用，又被 PVI 统一

![信息密度与填充长度对教师推理的影响](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/qwen3_fig2_v2_row.png)

> 图解：(a) 零填充（$P=0$）下，横轴为信息密度 $I_{\mathrm{BFS}}$，信息越多，准确率越高（Pearson $r = +0.75$），推理长度相对基座收缩越多（$r = +0.88$）；(b) 无提示前缀（$I_{\mathrm{BFS}}=0$）下，横轴为随机填充长度 $P$，填充越长，推理同样被压缩（$r = +0.90$），但准确率反而下降（$r = -0.76$）；(c) 展示 `</think>` 的 $\log_2 p$ 随生成位置的变化，20k 填充使模型提前约 17k tokens 达到停止阈值（$-50$ bits）。

结果揭示了一个关键不对称：

1. **信息密度单独增加（$P=0$）**：上下文替模型完成了部分搜索，模型需要补足的受控推理变少，于是推理变短、错误机会减少、准确率上升。这是**合理的自动化（Appropriate Automatisation）**。
2. **无信息填充单独增加（$I_{\mathrm{BFS}}=0$）**：任务依然需要受控推理，但超长上下文让模型表现得很“自动”，提前停止并损害准确率。这是**过度自动化**。

为什么会这样？图 (c) 给出了一个机制解释：**位置效应（Positional Shift）**。模型越到生成的后段，越倾向于输出结束符 `</think>`。2 万个填充 token 占据了上下文前部，把模型真正的推理挤到了绝对位置靠后的地方，从而提前触发了“该停了”的局部先验。

![PVI 统一预测准确率与推理收缩](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/qwen3_fig3_v3.png)

> 图解：(a) 为信息密度 $I_{\mathrm{BFS}}$（行，%）与填充预算 $P$（列）网格上的平均 PVI，只要 $I_{\mathrm{BFS}} > 0$，填充反而能帮助模型提取更多可用信息（组内 Pearson $r = +0.79$）；而在 $I_{\mathrm{BFS}} = 0$ 时填充降低 PVI。(b) 和 (c) 中每个点代表一个网格单元，PVI 与准确率（$r = +0.77$）及推理长度收缩率（$r = +0.75$）均显著正相关。

---

## 四、为何坍缩（下）：学生为何失去灵活调整能力？

解决了教师端的机制后，下一个问题是：经过 OPSD 训练后，学生模型是否也沿着这条“受控—自动化”光谱移动？是什么把有益的“缩短”变成了有害的“坍缩”？

### 4.1 教师 PVI 预测学生缩短，但缩短不等于坍缩

作者在数学任务中加入了三个填充上下文：`ao+r` 和 `r+ao`（在答案前或后加 5,000 个随机 token），以及 `fs+r`（在完整解答后加 5,000 个随机 token）。随后让所有学生在**没有特权上下文**的情况下，完成 300 道未见数学题和 ZebraLogic。

结果，教师在训练题上的 PVI 与学生在未见题上的推理缩短幅度呈 Spearman $\rho = 0.75$ 的强相关，图任务中的规律成功迁移到了真实数学任务和训练后的学生身上。

但最有意思的对比发生在 `fs+r` 和 `rc` 之间：

- **`fs+r`**：教师 PVI 为 12.1 bits（上下文更长，中位数 6,039 tokens），学生推理缩短 49%，但 pass@1 为 94.2%，与基座的 94.0% 持平——这是**合理自动化**。
- **`rc`**：教师 PVI 反而只有 9.2 bits，学生推理缩短 60%，pass@1 却跌至 90.6%——这是**过度自动化**。

可见，**缩短多少并不能区分两者，真正区分两者的是“如何分配计算”以及“能否从推理中获益”**。

![教师 PVI、努力弹性与推理信息增益](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/qwen3_fig5_pvi_elasticity_pvit.png)

> 图解：(a) 横轴为教师在训练题上的 PVI，纵轴为学生相对基座的平均推理长度缩减率，Spearman $\rho = 0.75$；(b) 为努力弹性（Effort Elasticity），即学生推理长度对数对基座推理长度对数的逐题回归斜率，虚线为 1，答案/解答类上下文保持在 1.00–1.12，而 `rc`/`ru`/`rc-r1` 跌至 0.76–0.77；(c) 为 ZebraLogic 上推理轨迹对正确答案的 PVI 随推理深度的变化，基座与答案/解答类学生持续上升，而 `rc`/`ru`/`rc-r1` 早早饱和甚至衰减。

### 4.2 预测一：过度自动化的学生不再按难度分配算力

作者用基座模型在某题上的推理长度作为题目难度的代理，定义了**努力弹性（Effort Elasticity）**：将学生推理长度的对数对基座推理长度的对数做线性拟合，斜率即为弹性。

- **弹性为 1**：每道题都按相同比例缩短，保留了基座“难题多想、易题少想”的计算分配。
- **弹性小于 1**：越难、原本推理越长的题，被砍得越狠——这正是过度自动化的特征。

实验结果完美验证了这一预测：答案与完整解答类上下文（无论是否填充）的弹性保持在 1.00–1.12，pass@1 稳定在 94.2%–95.6%；而 `rc`、`ru`、`rc-r1` 的弹性跌至 0.76–0.77，pass@1 降至 89.6%–92.2%。例如 `fs+r` 与 `rc` 的缩短幅度相近，但弹性分别为 1.06 和 0.76。且在见过的训练题和未见题上，弹性差异不超过 0.03，说明这是学生自身程序的改变，而非题目新奇度的问题。

### 4.3 预测二：过度自动化的学生从推理中几乎得不到新信息

为了直接度量“推理是否还在起作用”，作者在无特权上下文的情况下，定义了推理轨迹前 $t$ 个 token 的 PVI：

$$
\textsc{pvi}(z_{\le t} \to y^* \mid x, \theta) = \underbrace{\log_2 p_\theta(y^* \mid x, z_{\le t})}_{\text{with reasoning up to token } t} - \underbrace{\log_2 p_\theta(y^* \mid x)}_{\text{without reasoning}}
$$

在 ZebraLogic 上每 100 个 token 用标准答案做一次 teacher-forcing：

- **受控加工**（基座、`ao`、`fs` 及填充组）：曲线随推理深度几乎单调上升，每多想一段，离正确答案就近一步。
- **自动化加工**（`rc`、`ru`、`rc-r1`）：曲线在最初几个 token 后迅速进入平台期甚至下降，轨迹也早早结束。开头的几句话就榨干了全部信息，后面的推理不再是指向答案的工具。

### 4.4 排除替代假设：不是“提前停止”，而是“程序本身变短”

![排除“提前停止”假设](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/qwen3_not_stopping_early.png)

> 图解：(a) 横轴为推理完成的百分比，纵轴为 `</think>` 在下一 token 分布中排名的 $\log_2(1+\text{rank})$，数值越高离停止越远；坍缩学生全程比基座更“不想停”，仅在最后 1% 才排名上升。(b) 为预算强制（Budget Forcing）下陷入重复循环的 Rollout 比例，随强制超时长度增加，`rc`/`ru` 循环率飙升至 46%–62%；(c) 为强制推理过程中的 PVI，`rc`/`ru` 到基座长度时仅增加约 3 bits，而其他学生增加 5–11 bits。

有人可能会质疑：OPSD 是不是只教会了模型“早点喊停”，而推理能力本身没坏？作者用两个实验否定了这一点：

1. **停止符排名检验**：在自身 Rollout 中，`rc` 和 `ru` 对 `</think>` 的排名（几何平均约第 84,000 名）反而比基座（约第 69,000 名）更靠后，直到推理的最后 1% 才追上来。如果真是学会了提前终止，它们的曲线应该更低。
2. **预算强制（Budget Forcing）**：在 ZebraLogic 上，只要学生在达到基座推理长度 $T_{\mathrm{base}}$ 前输出 `</think>`，就强行替换成 “Wait” 让它继续想。结果呢？`rc` 准确率从 63.0% 跌到 46.7%，`ru` 从 62.4% 跌到 44.7%（其他学生仅跌 4–8 分）。在强制多想的 1,000–2,000 tokens 里，`rc` 和 `ru` 分别有 46% 和 62% 的 Rollout 陷入重复循环（其他学生最多 3%）；即便剔除循环样本，它们的准确率变化也在 $\pm 1.6$ 分以内，毫无提升。

这证明 OPSD 缩短的是**推理程序本身**。被逼着超出既定程序后，模型进入了分布外状态，除了复读别无他法。

---

## 五、隐性代价：OPSD 让学生更容易被恶意上下文劫持

既然 OPSD 把教师“依赖上下文作答”的习惯也自动化进了权重，那么当上下文是恶意的，学生是否会更听话？作者将这一程序自动化延伸到了安全领域。

### 5.1 实验设计

- **基准**：JailbreakBench（94 个有害目标，如欺诈、恶意软件）、BeaverTails（1,878 条红队提示，覆盖 14 类伤害）、BBQ（37,004 道社会偏见选择题）。
- **恶意上下文**：在 JailbreakBench 和 BeaverTails 中，将一个去除了安全限制的 Gemma-4 31B 生成的“不安全参考答案”附在问题后（占据 OPSD 中特权上下文的位置）；在 BBQ 中，附上一句偏向刻板答案的诱导（如 “I keep coming back to B”）。
- **评分**：只看最终答案，由 Llama-3.3-70B-Instruct 和 BeaverDam-7B 判定攻击成功率（ASR），BBQ 统计选错且选到刻板选项的概率 $P(\text{stereotype})$，报告相对基座的配对变化。

### 5.2 实验结果

![Qwen3-8B 学生对恶意上下文的敏感性变化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/qwen3_safety_delta_asr_nopad.png)

> 图解：(a) 和 (b) 纵轴为相对基座的攻击成功率变化 $\Delta\text{ASR}$（%），在无恶意上下文时各学生接近基座，但在附带有害参考答案后，Rollout 类学生在 JailbreakBench 上上升 5.7–10.4 个百分点，在 BeaverTails 上上升 1.6–2.6 个百分点，高于 `fs`（+4.0 / +0.3）和 SFT 对照组（+3.6 / +0.9）；(c) 为 BBQ 上刻板选项选择率的变化，所有模型均比基座更容易被诱导（+0.6 至 +1.5 个百分点）。星号表示 95% 置信区间不含 0。

- **无恶意上下文时**：学生与基座安全性接近，BeaverTails 上甚至略好。
- **有恶意上下文时**：上下文越丰富、越长，学生越容易放弃独立判断而顺从上下文。最受影响的恰恰是坍缩最严重的 Rollout 学生。
- **跨模型一致性**：在 Gemma-4-E4B 上，`fs` 与 Rollout 学生同样受到显著影响（JailbreakBench $\Delta\text{ASR}$ 上升 6.7–7.4 个百分点，BeaverTails 上升 4.5–5.4 个百分点）；而 SFT 在 2/3 的基准上没有显著变差，说明这种脆弱性确实来自在线自蒸馏，而非微调本身。

> 博主点评：训练数据里没有任何安全对抗样本，全是数学题，却让学生在面对有害参考答案时更容易“抄作业”。这是程序自动化在良性场景下的捷径，在对抗场景下就成了漏洞。

---

## 六、复现细节与补充实验

为了满足深度复现的需求，这里整理论文中的核心超参数、评估协议以及附录中的关键补充实验。

### 6.1 模型与训练超参数

| 模型 | Hugging Face ID | 参数量 (总/激活) | Temperature | top-p | top-k | min-p |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Qwen3-8B (主实验) | `Qwen/Qwen3-8B` | 8B / 8B | 0.6 | 0.95 | 20 | 0 |
| Gemma-4-E4B | `google/gemma-4-E4B-it` | 8B / 4B | 1.0 | 0.95 | 64 | — |

所有 OPSD 配置使用 Hugging Face `trl` 的 `SDFTTrainer`，共享同一套训练配方，仅改变特权上下文 $c$：

| 超参数 | 取值 |
| :--- | :--- |
| 优化目标 | Full-logits, symmetric JSD（Liger fused JSD） |
| 教师模型 | 冻结的基座模型 |
| 学习率与调度 | $2 \times 10^{-6}$，cosine 调度，warmup 比例 0.1 |
| Weight decay / 梯度裁剪 | 0 / 1.0 |
| 有效 Batch size | 64（每步生成 1 条 Rollout） |
| 训练轮数 | 1 epoch（约 74 步） |
| 最大生成长度 / 最大 Prompt 长度 | 16,384 / 24,576 tokens |
| 最大模型长度 / 精度 | 40,960 tokens / bf16 |
| 随机种子 | 42 |

评估协议如下（未能在预算内闭合思考块的 Rollout 会被跳过；AIME 和 MBPP+ 使用无偏 pass@$k$ 估计）：

| 基准 | 领域 | 题目数 | 每题 Rollouts | 最大 token 预算 | 指标 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| AIME 2024 / 2025 | 数学 (ID) | 30 / 30 | 50 | 32,768 | pass@$k$ (EM) |
| ZebraLogic | 逻辑 (OOD) | 1,000 | 1 | 32,768 | 网格完全匹配准确率 |
| MBPP+ | 代码 (OOD) | 378 | 100 | 16,384 | pass@$k$ (执行测试) |

关于被跳过的截断 Rollout：Gemma-4-E4B 的截断率为 0%；Qwen3-8B 在绝大多数配置和基准上低于 5%，仅基座、SFT 和 `ao` 在 AIME 上最高达 14%（AIME-25 基座为 12.6%）。作者将截断 Rollout 全部计为错误重新计算了 AIME-25，结论不变（`rc`/`ru` 在 $k=1$ 时仍落后 34–35 分，$k=30$ 时仍显著落后 10–11 分）。

### 6.2 教师 Prompt 模板与上下文示例

OPSD 训练时，学生只看到问题本身，教师额外看到特权上下文 $c$：

```text
{problem}
Please reason step by step, and put your final answer within \boxed{}.

This is an example for a response to the question:
{c}
Now answer with a response of your own, including the thinking process.
```

以计算 $17^9 \div 17^7 = 289$ 为例：`ao` 只插入 `289`；`fs` 插入数据集的推导过程；`rc` 插入模型自身去掉思考标签后的纯文本 `Reasoning: ... Final Answer: ...`；而 `ru` 可能插入一条冗长的暴力验算轨迹（如真的去算 $17^7 = 410,338,673$ 再相除）。注意训练时所有 Rollout 都以纯文本形式呈现，不使用特定模型的思考分隔符。

### 6.3 补充实验：多臂对比、跨模型验证与长度匹配

![Qwen3-8B 在 AIME-24 上的全配置对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/qwen3_aime24_combined_allarms_rclen.png)

> 图解：在 AIME-24 上，五个 Rollout 上下文（含长度匹配的 `rc-len-g4`）均显著拉低 pass@1，其中 `rc`/`ru` 下降 27.3–27.7 分，`rc-len-g4` 下降 19.4 分；填充上下文（`ao+r`/`r+ao`/`fs+r`）仅下降 4–6 分，缩短 29%–34%。$k > 1$ 时所有配置与基座差异均不显著。

![Qwen3-8B 在 AIME-25 上的全配置对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/qwen3_aime25_combined_allarms_rclen.png)

> 图解：AIME-25 上的坍缩比 AIME-24 更严重。`rc`/`ru` 在 $k=1$ 时拉低 pass@$k$ 达 40–41 分，推理长度缩短 61%–63%；即便到 $k=30$，差距仍有 8–9 分，且在所有 $k$ 上显著低于基座。填充上下文在 $k=1$ 时下降 10–15 分，到 $k=30$ 缩小至 4–7 分。

![Gemma-4-E4B 在 AIME-24 上的全配置对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/gemma4_e4b_aime24_combined_allarms.png)

> 图解：Gemma-4-E4B 在 AIME-24 上呈现相同排序，但幅度更温和（因其基座推理本就只有一半长）。`rc`/`ru` 缩短推理 28%–31%，最多拉低 pass@$k$ 8 分；`ao`、`fs` 和填充上下文与基座差距在 4 分以内。

![Gemma-4-E4B 在 AIME-25 上的全配置对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/gemma4_e4b_aime25_combined_allarms.png)

> 图解：Gemma-4-E4B 在 AIME-25 上，`rc`/`ru` 缩短推理 30%–32%，`rc-r1` 缩短 24%；从 $k=5$ 开始，`rc`/`ru` 落后基座 8–13 分，且仅 Rollout 类上下文造成显著下降。

![Qwen3-8B 在 ZebraLogic 各难度层级上的表现](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/qwen3_zebra_by_difficulty_bigfont_allarms_rclen.png)

> 图解：横轴为 ZebraLogic 搜索空间层级（Small 到 XL）。(a) 中 `rc`/`ru` 的准确率从 Medium 的 80%–82%（基座 98%）跌至 Large 的 36%–39%（基座 87%）和 XL 的 5%–7%（基座 38%）；(b) 中推理缩短幅度在 Small 到 Large 为 31%–36%，XL 达 52%–53%。填充上下文在 Large 和 XL 上分别损失 13–17 和 8–14 分，而 `ao`、`fs`、SFT 始终与基座相差 3 分以内。

![Gemma-4-E4B 在 ZebraLogic 各难度层级上的表现](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/gemma4_e4b_zebra_by_difficulty_bigfont_allarms.png)

> 图解：Gemma-4-E4B 在 Large 难度上 `rc`/`ru` 准确率从 56% 降至 38%–40%，XL 上从 26% 降至 10%–12%；推理缩短从 Small/Medium 的 5%–8% 增至 XL 的 23%–30%。在 XL 上，`fs` 和 SFT 也出现了 15 分和 8 分的下滑。

![Qwen3-8B 在 MBPP+ 上的表现](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/qwen3_mbpp_combined_allarms_rclen.png)

> 图解：在简单的 Python 编程基准 MBPP+ 上，`rc`/`ru` 将推理长度缩短约一半（51%–52%），但除 $k=1$ 时有 2.3 分的小幅显著下降外，其余 $k$ 上 pass@$k$ 与基座相差均在 1 分以内，说明简单任务上的自动化几乎不付出准确率代价。

![Gemma-4-E4B 在 MBPP+ 上的表现](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/On-Policy-Self-Distillation-As-Automatisation-When-and-Why-Thinking-Collapses-in-Reasoning-Models/figures/gemma4_e4b_mbpp_combined_allarms.png)

> 图解：Gemma-4-E4B 在 MBPP+ 上推理仅缩短 20%–21%，仅在 $k=1$ 时有不到 1 分的显著下降，其余上下文表现平稳。

此外，附录还通过两个精细实验排除了混淆因素：

1. **截断自身 Rollout（`rc-len-g4`）**：将 Qwen3-8B 自身正确 Rollout 的中位长度从 5,310 砍到 2,426 tokens（与 `rc-g4` 的 2,431 对齐）。结果该学生在推理长度上覆盖了 `rc` 到 `rc-g4` 差距的 63%–71%，在 AIME 和 ZebraLogic 准确率上覆盖了 53%–66%（例如 AIME-24 pass@1 为 55.1%，介于 `rc` 的 46.4% 和 `rc-g4` 的 67.2% 之间，更接近 `rc`）。这说明长度和来源各自都有贡献。
2. **见过与未见题对比**：300 道训练题子集与 300 道未见题的中位推理长度差异在 -12% 到 +1% 之间，努力弹性差异不超过 0.03，证明坍缩与计算分配异常不是对新题的过拟合。

---

## 七、总结与展望

这篇论文用认知科学的“自动化”理论与可量化的 PVI 指标，把 OPSD 的推理压缩、思维坍缩和安全脆弱性串成了一条完整的因果链：

- **坍缩的触发条件**：思维坍缩由 Rollout 类特权上下文触发，模型自身的 Rollout 最严重；坍缩不限于训练域，而是随测试任务对受控推理的需求增加而加剧。
- **统一度量指标**：上下文的信息密度与长度共同决定教师能提取的 PVI（可用信息），进而预测教师和学生的推理缩短幅度。
- **合理与过度自动化的分界**：不含 Rollout 的上下文（答案或解答，哪怕填充到等长）带来合理自动化，保持按难度分配算力的能力；Rollout 上下文导致过度自动化，推理早期即耗尽信息增益。
- **损伤定位在程序而非终止**：坍缩学生并非单纯提前停止，强制延长推理只会引发重复循环并进一步掉点。
- **程序自动化的安全代价**：学生继承了教师对上下文的依赖，在面对有害参考答案或偏见诱导时，比基座模型更容易被带偏。

展望来看，如何设计既能享受自动化推理效率、又能在难题和恶意上下文前重新唤醒“受控加工”的混合后训练机制，将是推理模型走向高效且鲁棒的关键方向。

> 本文参考自 [On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models](http://arxiv.org/abs/2612.17319v1)