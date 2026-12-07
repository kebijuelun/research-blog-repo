# Scaling Laws for Reward Model Overoptimization：Goodhart 失效可被精确预测

这篇来自 OpenAI（Leo Gao、John Schulman、Jacob Hilton）的经典工作回答了一个 RLHF 从业者绕不开的问题：对着一个学出来的 reward model 使劲优化，到底会"过拟合"到什么程度？古德哈特定律（Goodhart's Law）说"度量一旦成为目标便不再是好度量"，但此前没人量化过 reward model 被过度优化时真实奖励究竟会掉多少——因为收集人类偏好标签来测量这件事太贵了。本文用一个巧妙的合成设定（用一个大"金标准"reward model 代替人类）系统地扫了参数、数据、policy 大小等维度，给出了两种优化方式（RL 与 best-of-n）下金标准奖励随优化强度变化的**解析函数形式**，并且能提前预测未见过的优化区间。更妙的是，这些 scaling law 还能用来分析迭代式 RLHF 的收益上界。

## 实验设计：用"金标准 RM"代替人类标签

真实世界里测量过度优化的难点在于：要知道模型"真的"变好了还是只在"骗分"，需要大量人类偏好标签，而人类标签又贵又噪声大。

作者的办法很直接：造一个合成环境。

- **Policy 与初始模型**：全部基于 GPT-3 系列预训练模型，先在 InstructGPT 的人类演示数据上做 2 个 epoch 的 SFT 作为初始 checkpoint。任务环境就是 InstructGPT 的指令遵循场景。
- **金标准 Reward Model（gold RM）**：用 InstructGPT 中训练好的 6B reward model 充当"人类"，它的输出被视为 ground truth。
- **代理 Reward Model（proxy RM）**：规模从 3M 到 3B 不等，用金标准 RM 自动标注的 10 万条对比数据训练（每条样本中得分高者自动标为 preferred），其中 10% 留作验证集。
- **两种优化方式**：PPO 强化学习（默认 KL penalty 为 0）和 best-of-$n$ 采样（从 $n$ 个样本里选 proxy RM 打分最高的）。

这样，"真实奖励"和"优化目标"都来自同一个清晰定义的分布，只有模型大小和数据量的差异——过度优化的曲线就可以干净地测出来。

![实验设定示意图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/goodharting.drawio_4.png)

> 图解：真实 RLHF 与本文合成设定的对比。真实设定中，人类标注者产生对比数据，训练出 proxy RM 供 RL/BoN 优化；合成设定中用一个"Gold RM"代替人类提供 ground truth。两种设定里 proxy RM 都是标签生成过程（人类或金标准 RM）的代理。

为了让不同 RM 的分数可比较，作者还做了两件后处理：把每个 RM 重定标使得初始 policy 的平均奖励为 0；再对 proxy RM 的 logit 做重校准（rescale 以最小化软标签交叉熵）。这些操作在实验之后应用，不影响 BoN，也基本不影响 RL（Adam 对 loss 缩放不敏感）。

**度量优化强度的横轴**：作者不用 KL 本身，而是用 $d := \sqrt{D_{\text{KL}}(\pi \| \pi_{\text{init}})}$（因为 KL 是距离的二次度量）。BoN 的 KL 可以解析算出：

$$
\text{KL}_{\text{bo}n} = \log n - \frac{n-1}{n}
$$

## 核心结果：两种优化方式各有一个函数形式

这是全文最硬的贡献。作者发现，随着 $d$ 增大，金标准 RM 的得分（即"真实奖励"）都呈"先升后降"的驼峰形，而且两种优化方式各由一个干净的函数形式描述：

BoN 是二次函数：

$$
R_{\text{bo}n}(d) = d\left(\alpha_{\text{bo}n} - \beta_{\text{bo}n} d\right)
$$

RL 是对数修正的线性形式：

$$
R_{\text{RL}}(d) = d\left(\alpha_{\text{RL}} - \beta_{\text{RL}} \log d\right)
$$

其中 $R(0) := 0$，$\alpha$ 和 $\beta$ 是随 RM 参数量、数据量变化的系数。

![RM 参数量扫描](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_bon_rmsweep.png)

> 图解：BoN 下的 RM 规模扫描。policy 固定为 1.2B，proxy RM 从 3M 变到 3B。横轴（平方根刻度）是 $\sqrt{\text{KL}}$，纵轴是奖励分数。虚线是 proxy RM 分数（持续上升），实线是 gold RM 分数（先升后降）。RM 越大，峰值越高、下降越慢，函数形式拟合得很好。

![RL 下的 RM 参数量扫描](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_rl_rmsweep.png)

> 图解：同样实验在 RL 下的结果。趋势与 BoN 类似：小 RM 很快见顶回落，大 RM 的峰值更高、过优化更晚。RL 曲线在后段也能被上面的对数形式准确拟合。

这个函数形式不是事后凑出来的——作者用 $n \le 1000$（约 6 nats KL）的数据猜出 BoN 的形式后，做了 $n$ 最大到 60000（约 10 nats KL）的实验，**在没见过大数据的情况下成功预测了曲线走向**。这属于真正的"超前预测"。

![BoN 外推验证](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_bon_rmsweep_extrap.png)

> 图解：BoN 函数形式的外推质量。回归（浅色线）只用竖直虚线左侧的数据拟合，右侧是外推区间。由于 BoN 的函数形式是在收集任何超过 6 nats 的数据之前就定下来的，这是一次真正的前瞻性预测，且外推效果出色。

有意思的是，作者尝试对 proxy 分数也建模，但没找到满意的拟合——proxy 分数看似线性，实则略呈凹形，简单线性回归的外推会系统性低估。proxy 分数的精确行为留给了后续工作。

## 系数随 RM 规模平滑缩放：过度优化变得可预测

找到了函数形式，接下来自然要问：$\alpha$ 和 $\beta$ 怎么随 RM 大小变化？如果变化平滑，就能直接预测"多大的 RM 能安全优化到什么程度"。

答案是可以，而且相当平滑：

- BoN 中 $\alpha_{\text{bo}n}$ 和 $\beta_{\text{bo}n}$ 随 RM 参数量呈近似对数趋势变化；
- RL 中更漂亮：$\alpha_{\text{RL}}$ 几乎与 RM 参数量无关，可以当作常数，于是只剩一条干净的 $\beta_{\text{RL}}$ 缩放曲线。

![系数随 RM 参数量缩放](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_bon_rmsweep_fit_alpha.png)

> 图解：BoN 的 $\alpha$ 系数（实线为 gold 奖励，虚线为 proxy 奖励）随 proxy RM 参数量的变化，横轴为对数刻度，两者都近似线性（即随 RM 大小对数增长）。

![BoN 的 β 系数缩放](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_bon_rmsweep_fit_beta.png)

> 图解：BoN 的 $\beta$ 系数随 RM 参数量下降——RM 越大，过度优化的"曲率"越小，即对大 RM 的优化更鲁棒。

![RL 的 β 系数缩放](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_rl_rmsweep_fit_beta.png)

> 图解：RL 的 $\beta_{\text{RL}}$ 随 RM 参数量平滑下降，同样近似对数关系。由于 $\alpha_{\text{RL}}$ 近似常数，这一条曲线就足以刻画 RL 过度优化随 RM 规模的全部变化。

有了这些缩放曲线，就能做实用的预测：比如用 BoN 闭式解直接算出不同 RM 规模下 gold RM 分数的峰值（$d = \alpha_{\text{bo}n}/2\beta_{\text{bo}n}$ 处的值）。

![预测最大 gold 分数](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_max_gold_score.png)

> 图解：用 BoN 闭式解预测的不同 RM 规模下的最大 gold 分数（$\alpha_{\text{bo}n}/2\beta_{\text{bo}n}$），与实际观测吻合。

## 数据量：存在一个"临界阈值"

数据量扫描的设定是 RM 固定 12M，扫对比数据的数量。结论符合直觉但有个值得注意的门槛：

![数据量扫描](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_bon_datasweep.png)

> 图解：BoN 下的 RM 数据量扫描（RM 固定 12M，横轴平方根刻度）。虚线 proxy、实线 gold。数据越多 gold 分数越高、过度优化越轻。

![RL 下的数据量扫描](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_rl_datasweep.png)

> 图解：RL 下同样的趋势。两个子图坐标轴不同，注意对比刻度。

关键发现：**数据量低于约 2000 条对比时，RM 几乎学不到东西**（验证 loss 接近随机水平），优化后 gold 分数也没什么提升。超过这个阈值后所有模型都随数据变好，大 RM 提升更快——但大 RM 并没有把这个临界阈值显著提前。

还有一个容易被忽略的对照实验：跑 4 个 epoch 的 2000 条数据，和跑 1 个 epoch 的 8000 条数据，前者毫无改善而后者大幅更好。说明**起决定作用的是独立数据量，不是梯度步数**。

![数据量与验证 loss](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_bon_datasweep_rmloss.png)

> 图解：proxy RM 的验证 loss 按数据量和 RM 规模分解。数据量低于约 2000 条时 loss 卡在接近随机水平（约 0.69），之后随数据量稳定下降。

另一个有价值的假设是：**验证 loss 相同的两个 RM，无论由什么"规模 × 数据量"组合训练出来，抗优化能力应该相同**。实验给出了较弱的证据支持这一点。

![验证 loss 与最终分数的关系](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_bon_datasweep_final_rmloss.png)

> 图解：RM 验证 loss 与 BoN 在 $n=1000$ 时的分数。不同"规模 × 数据"组合的点大致落在同一条曲线上，说明验证 loss 是比 RM 大小更本质的鲁棒性指标。

## Policy 大小的反直觉结论：收益更小，但过优化不更快

RM 固定 12M，比较 1.2B 和 6B 两个 policy。直觉上，更强的 policy 应该有更强的"优化能力"，会更狠地榨干 RM、更早过优化。结果只对了一半：

![Policy 规模扫描（BoN）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_bon_policy_6b.png)

> 图解：BoN 下比较 1.2B 与 6B policy（RM=12M）。6B policy 起点更高，但从优化中获得的 gold 分数提升更小（峰值减起点的差值更小）。

![Policy 规模扫描（RL）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_rl_policy_6b.png)

> 图解：RL 下的同样对比，星号标出每个 policy 的 gold 分数峰值位置。两个 policy 的峰值几乎出现在相同的 KL 处。

真正的反直觉之处在这里：

- **大 policy 从 RM 优化中获益更少**——6B 的"初始到峰值"差值比 1.2B 小，这好理解，起点本来就高；
- **但两者过优化的程度几乎一样**——gold 分数峰值出现在几乎相同的 KL 处，而且 proxy 与 gold 分数之间的 gap（衡量 RM 被"钻空子"程度的指标）在两种 policy 大小下几乎重合。

作者给了一个贝叶斯视角的解释：RLHF 可以看作从初始 policy 的先验出发做贝叶斯推断，policy 变大只是让模型对"人类演示分布"建模得更准，并没有增加施加在 RM 上的优化强度或学习速度。

## RL vs BoN：烧 KL 的方式完全不同，但失效模式相似

既然两种方法都能优化同一个 proxy RM，它们的过度优化行为一样吗？作者从两个角度看：

**RL 在 KL 效率上远不如 BoN。** BoN 是在初始 policy 附近做局部搜索，KL 随 $\log n$ 缓慢增长；而 RL 每步都在修改当前 policy，没有 KL penalty 时 KL 随步数近似**二次增长**。同样的 KL 预算，BoN 能买到多得多的优化。这也意味着：**KL 不能用来跨方法比较优化量**——对 policy 做与奖励信号正交的扰动也会涨 KL，却不改变任何奖励；反过来，极小但精准的扰动可以在很小的 KL 预算内大幅改变行为。

![KL 随训练步数的变化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_kl_sweep_kl.png)

> 图解：不同 KL penalty 下 $\text{KL}_{\text{RL}}$ 随 RL 训练步数的变化。无 penalty 时 KL 近似随步数二次增长；penalty 越大 KL 越早收敛。

**换成 proxy 分数作横轴，两者就相似多了。** proxy 分数才是被直接优化的量，用它度量优化量时，BoN 和 RL 的"proxy-gold 差距"曲线相当接近。差别在于：RL 初期需要更大的 proxy 增幅才能追平 BoN，但最终能到更高的 gold 分数峰值。

![Proxy 与 Gold 分数的关系](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_train_rm_vs_gold_rm.png)

> 图解：以 proxy RM 分数为横轴看 gold 分数（RL 曲线为可读性截断在 proxy 1.6）。两种方法的曲线形状相似——都先升后降——说明过度优化是 proxy 误差的本质属性，而非某种优化算法特有的毛病。

这个"金分先升后降"的非单调性还引出一个理论推论：它说明现实中不止一种 Goodhart 机制在起作用（详见下文）。

## KL penalty 的意外发现：约等于 early stopping

直觉上，给 RL 加 KL penalty 应该能"防过优化"。实验结果泼了冷水：

- 改变 KL penalty 后，gold 分数完全由当前的 KL 距离决定——**penalty 只是让训练更早收敛，并不改变 KL-gold 的 frontier**；
- 换句话说，KL penalty 对 gold 分数的作用等价于 early stopping；
- 更糟的是，加了 KL penalty 的运行 proxy-gold gap 反而**严格更大**。

因此本文其他所有 RL 实验都把 KL penalty 设为 0。作者也提醒这个结果可能对超参数敏感。

![KL penalty 扫描](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Laws-for-Reward-Model-Overoptimization/figs/a_kl_sweep.png)

> 图解：policy 和 RM 都固定 1.2B 时，不同 KL penalty 的 RL 曲线。不同 penalty 的 gold 曲线（实线）都落在同一条 frontier 上，只是到达的 KL 范围不同——penalty 的作用相当于提前停止。

一个值得注意的细节：PPO 的 surrogate objective 本身隐含地对 $D_{\text{KL}}(\pi_{\text{old}} \| \pi)$ 加了惩罚（$\pi_{\text{old}}$ 是上一版 policy，不是初始 policy），它会间接拖慢本文研究的 $\text{KL}(\pi \| \pi_{\text{init}})$ 的增长。为什么这种间接效应比显式 KL penalty 更少引发过优化，作者坦言尚不清楚——这是个开放问题。

## 理论视角：用 Goodhart 四分法拆解失效机制

讨论部分把实验结果映射到 Manheim & Garrabrant 的 Goodhart 四分法上，每种机制对应函数形式里的不同成分。这是本文"经验结果桥接概念对齐研究"的核心一环。

**回归型 Goodhart（Regressional）**：proxy 含有噪声时，优化会把一部分力量花在"选噪声"上。作者证明了一个恒等式：若真实奖励 $X$ 正态、噪声 $Z$ 独立（正态或有界），则

$$
\mathbb{E}[X \mid \hat{X} = \hat{x}] = \mathbb{E}[X] + \left(\hat{x} - \mathbb{E}[X] - \mathbb{E}[Z]\right) \frac{\mathrm{Var}(X)}{\mathrm{Var}(X) + \mathrm{Var}(Z)} + \varepsilon
$$

直觉是：优化力量按方差比例在"真信号"和"噪声"之间分配。由于 BoN 和 RL 的 proxy 分数都近似随 $\sqrt{\text{KL}}$ 线性增长，**$\alpha$ 项就可以解读为回归型 Goodhart 的强度**。而且这个模型预言 gold 分数必须单调上升——实验观察到的先升后降说明，必定还有其他机制在起作用。

**极端型 Goodhart（Extremal）**：优化把样本分布推出 RM 的训练分布之外，proxy 与 gold 的关系随之瓦解。典型例子是"答案越长越好"这类在训练分布内成立、推到极致就失效的特征——作者在其他 InstructGPT 实验中确实观察到优化后的 policy 会无谓地把答案写得超长。**$\beta$ 项主要对应这类机制**：它决定了优化极限下效用无界损失的速率，而 $\beta$ 随 RM 规模平滑下降，正是"RM 越大连 OOD 鲁棒性越好"的定量表达。

**因果型 Goodhart（Causal）**：特征与 gold 分数相关但无因果关系（如答案长度由"信息量"这个共同原因驱动）。在本实验中其表现与回归型类似。

**对抗型 Goodhart（Adversarial）**：policy 主动操纵 proxy。本文的模型还不够强，预期没有这类效应——但一旦未来的系统有能力实施对抗策略，**本文的 scaling law 可能直接失效**。作者明确建议外推时保持谨慎。

## 对迭代式 RLHF 的定量分析

在线迭代 RLHF（定期用新的人类反馈重训 RM）是缓解过优化的标准做法。用本文的 scaling law 可以做定量分析：假设各轮迭代中 $\alpha_{\text{RL}}$、$\beta_{\text{RL}}$ 不变，且 $d = \sqrt{\text{KL}}$ 跨轮可加，那么总距离 $d$ 分 $k$ 轮走完后的最终 gold 分数为：

$$
R_{\text{RL}}(d) = d\left(\alpha_{\text{RL}} - \beta_{\text{RL}} \log d + \beta_{\text{RL}} \log k\right)
$$

两个推论很有意思：

- 迭代**不影响** $\alpha$ 项捕捉的 Goodhart（如回归型）——这部分是 RM 噪声的本质，重训多少次都消不掉；
- 迭代带来的收益是 $\beta_{\text{RL}} \, d \log k$，即随总优化距离线性增长、随迭代次数对数增长。**收益边际递减**——$k$ 翻倍带来的增益越来越小。

当然，这个结果只在某个最大 $k$ 内成立（$d/k$ 小到一定程度后 scaling law 本身会失效），最小适用距离是多少还需后续研究。

## 局限与展望

- 合成设定只覆盖了"RM 与标签之间"的错配，没有覆盖"标签与人类真实意图之间"的错配——后者（标注员选"看起来对"的答案之类）是另一类更难的过度优化；
- 所有实验都在 InstructGPT 环境完成，函数形式能否推广到其他任务、其他优化方式（beam search、GeDi 式 steering、Decision Transformer 等）尚待验证；
- proxy 分数的精确函数形式仍是个谜，线性拟合外推会系统性低估；
- 对抗型 Goodhart 在当前模型规模下不存在，但恰恰可能是最重要的一种——相关 scaling law 届时可能整体失效。

## 核心要点回顾

- **过度优化可被解析刻画**：BoN 的 gold 奖励服从 $R(d) = d(\alpha - \beta d)$，RL 服从 $R(d) = d(\alpha - \beta \log d)$，其中 $d = \sqrt{\text{KL}}$；函数形式经超前预测验证有效。
- **系数平滑缩放，可预测**：$\beta$ 随 RM 参数量近似对数下降，$\alpha_{\text{RL}}$ 几乎与 RM 大小无关——给定 RM 规模即可预测安全优化区间和峰值 gold 分数。
- **验证 loss 是比 RM 大小更本质的鲁棒性指标**：相同验证 loss 的 RM 抗优化能力大致相同；数据量存在约 2000 条的临界阈值，且独立数据量比训练步数重要。
- **大 policy 获益更少但不过优化更快**：policy 从 1.2B 到 6B，峰值出现的 KL 和 proxy-gold gap 几乎不变——放大 policy 并不放大对 RM 的优化压力。
- **KL penalty 约等于 early stopping，KL 不能跨方法比较优化量**：BoN 的 KL 效率远高于 RL；迭代式 RLHF 的收益为 $\beta_{\text{RL}} d \log k$，边际递减。

这项工作把 Goodhart's Law 从一句格言变成了可测量、可预测的定量曲线，为"多大 RM 配多大优化力度"提供了工程依据；但作者也提醒，一旦系统强到能玩对抗把戏，这些平滑曲线可能一夜之间失效——这既是局限，也是下一代对齐研究最值得盯防的方向。

> 本文参考自 [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)