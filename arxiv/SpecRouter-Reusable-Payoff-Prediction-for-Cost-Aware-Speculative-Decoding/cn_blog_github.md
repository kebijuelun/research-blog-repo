# SpecRouter：预测草稿收益并按成本路由投机解码

投机解码（Speculative Decoding）可以用来源各异的草稿器——上下文拷贝、n-gram 查表、小型草稿模型、EAGLE-3 这类学习式树草稿器——但**哪个草稿器最快，既取决于正在生成的文本，也取决于执行它的硬件和 batch size**。SpecRouter（来自 Georgia Tech、Microsoft 与 UC Irvine）把这两个因素解耦：一个仅 0.58M 参数的预测器读取目标模型的 hidden state，估计每个草稿器能提交多少 token；一个独立校准的成本模型给出每个草稿器在当前硬件上的运行代价；路由器只让「每提交一个 token 代价最低」的那个草稿器上场。在 Llama-3.1-8B 和 Qwen3-8B 上，平均加速比分别达到 **2.75× 和 2.95×**，比最强固定草稿器 EAGLE-3 的加速比高出 30% 和 27%，甚至超过「事后诸葛亮」按 workload 挑出来的最优固定策略。

## 背景：为什么「选哪个草稿器」是个问题

投机解码的核心是「草稿便宜地提，验证一次过」：草稿器提出若干 token，目标模型一次前向验证，接受其中与目标分布一致的最长前缀。问题在于，不同草稿器利用的是完全不同的文本规律：

- **拷贝类**（n-gram、SAM 风格的 suffix copy）：在文档编辑、代码补全这类「文本会重复」的场景里能一口气提交很长的片段，但一旦进入新内容就几乎颗粒无收；
- **学习类**（Draft LM、EAGLE-3）：面对新文本也能提出像样的草稿，但每一次提案都要付出前向计算成本，而且在长上下文上会出现性能退化。

论文的实测轨迹显示，最快动作不仅随 workload 变化，**在同一次生成过程中也会变化**。更麻烦的是，成本本身也在变：batch size 变大后，验证一棵草稿树的代价不再近似免费。

现有的选择方案大致两类：一是 SuffixDecoding、HVD 这类**阈值混合**，在拷贝和一个神经草稿器之间用固定阈值二选一；二是 BanditSpec、HedgeSpec 这类**在线选择**，在推理过程中边服务边学习选谁。SpecRouter 问了一个不同的问题：**能否只从目标模型的 hidden state 出发，一次性预测所有动作的收益，然后在任何部署环境里单独给它们定价？**

## 核心思路：把「收益」和「成本」拆开

SpecRouter 的形式化很干净。设动作 $a$ 在某前缀下的收益 $L_a$ 为验证后会提交的 token 数（target-only 解码恒为 1），成本 $C_a$ 为提出草稿、验证、维护状态所需的时间，局部目标就是**每提交一个 token 的成本**：

$$
q_a(s)=\frac{C_a(s)}{L_a(x_{1:n})}
$$

这个视角的直觉是：一段被接受的草稿只有相对于「提出并验证它花了多少时间」才有价值，所以一段短的拷贝续写完全可能打败一段更长的神经草稿。

### 关键观察：收益标签可以精确地离线计算

通常一个动作只有真正跑过才知道提交了多少 token，未选中动作的收益是观测不到的。但贪心验证（greedy verification）消除了这个障碍：

> **命题 1（精确离线标签）**：若验证规则是「接受与目标贪心续写一致的前缀」，且每个动作的提案是已提交前缀的确定性函数，那么无论路由策略选谁，生成的输出都相同，且在任一前缀处，每个动作的收益完全由目标输出和动作自身决定。

这意味着：**训练数据无需任何探索**。对每个训练请求做一次贪心生成，在其每个前缀上离线评估所有动作，就能得到完整的收益向量 $\mathbf L(x_{1:n})$，包括那些行为策略几乎不会选的动作。

实际部署中模型往往要采样而非贪心。命题 2 把结论推广到了 speculative sampling：若根 token 从目标分布采样、提案确定，则每个路由策略的输出都服从目标分布，且动作 $a$ 的期望收益有闭式解：

$$
\mathbb E\bigl[L_a\mid x_{1:n},r\bigr]
=1+\sum_{k=1}^{K}\prod_{i=1}^{k}p_T\bigl(d_i\mid x_{1:n},r,d_{<i}\bigr)
$$

一次 teacher-forced 的目标前向就能得到标签，论文的 Monte Carlo 验证与闭式解误差在 0.9% 以内。也就是说，**一次贪心（或一次采样）标注就服务所有部署场景**。

## 方法：一个预测器 + 一个成本模型

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecRouter-Reusable-Payoff-Prediction-for-Cost-Aware-Speculative-Decoding/figures/fig-method.png)

> 图解：SpecRouter 的工作流程。(a) 小型预测器把目标的 hidden state $h_n$ 映射为每个动作的预测提交 token 数；(b) 独立校准的成本模型为每个动作定价，路由器选出「单位 token 成本」最低者；(c) 只有被选中的动作提出草稿，一次目标前向完成验证并产出下一个状态。图中柱状和 token 为示意。

有了预测收益 $\widehat L_a$ 和预测成本 $\widehat C_a$，路由器在每一步做最朴素的事——选比值最小者：

$$
a_t=\arg\min_{a\in\mathcal A}\frac{\widehat C_a(s_t)}{\max\bigl(1,\widehat L_a(x_{1:n_t})\bigr)}
$$

这条规则把结构完全不同的动作放进同一个单位（时间/提交 token）里比较，天然不要求它们的草稿之间可比。它还有一个很好的性质——**对成本的共同缩放不变**：对所有成本同乘 $k>0$，决策不变。换言之，换一块把所有动作等比例加速的 GPU，路由结果原封不动；只有相对成本的变化（比如 batching 让树验证相对变贵）才会改变决策，而这些只进成本模型，不碰收益预测器。

### 收益预测器：小得可以忽略

预测器 $f_\theta(h_n,z_n)$ 读取目标模型第 16、29 层的输入（各投影到 32 维），加上 8 个前缀统计量（n-gram 匹配长度、生成位置等），过一个两隐层 MLP，总共只有 **583,237 个参数**。关键点在于：

- 这些输入全是目标执行和前缀簿记的**副产品**，打分整个动作池不需要任何额外前向；
- 不读候选草稿、不读未来的验证结果，完全因果；
- 输出用 $1+\operatorname{softplus}$ 保证 $\widehat L_a \geq 1$，target-only 的输出固定为 1。

### 训练：让预测为决策服务

损失函数把「回归准」和「决策对」绑在一起。对带标签的前缀：

$$
\mathcal L(\theta)=\frac{\lambda_{\rm reg}}{|\mathcal A|}
\sum_a\operatorname{Huber}_\delta(\widehat L_a,L_a)
+\sum_a\pi_a\frac{C_a}{\max(1,L_a)}
$$

其中 $\pi_a=\operatorname{softmax}_a(-\widehat q_a/(\tau\bar q))$ 是软选择分布。第二项是软决策实现出来的每 token 成本——这正是 predict-then-optimize 的思想：预测应当用它产生的决策来评判。第一项则保持输出的可解释性（就是 token 数）。此外还有一个细节：因为提交了 $k$ 个 token 的策略会在 $k$ 个位置之后再次决策，它只能到达标签前缀的一个子集，所以训练用了两轮因果重加权（类似 DAgger），把权重推向当前策略真正会经过的决策点。

### 成本模型与扩展性

成本由提案、验证、缓存追平（未被选中的神经草稿器权常驻，下次被选中时要追上已提交前缀）和路由开销组成。主实验的成本模型是上下文长度和缓存追平的线性函数；批处理迁移执行器则用非负最小二乘拟合，**不使用任何 workload 身份信息**。

任何提案机制都可以加入动作池，只要它在存储前缀上的收益能离线计算。加一个动作（或某动作的一个新配置）只需要：它的标签、一个输出头、一个成本。论文为此标注了 4 个更小的 EAGLE-3 配置，只花了 7.4 GPU 小时，训练它们的头用了 11 秒。

## 实验：16 个 workload 上的正面对决

实验在 HVD 的 16 个 workload（覆盖文档编辑、代码、工具调用、SQL、多跳问答、长文档摘要、聊天）上展开，每个 workload 100 条测试请求、共 1600 条，与拟合/验证集完全不相交。贪心解码、256 token 输出上限、batch size 1。

**动作池**：N-gram（最多 8 token）、SAM 风格拷贝（最多 64 token）、Draft LM（8 token）、EAGLE-3（$32/8/4$ 树）以及 target-only。

| 方法 | Llama-3.1-8B | Qwen3-8B |
|---|---|---|
| EAGLE-3（最强单一动作） | 2.12 | 2.33 |
| SuffixDecoding 式阈值 | 2.52 | 2.74 |
| HVD 式阈值 | 2.55 | 2.85 |
| **SpecRouter** | **2.75** | **2.95** |
| *按 workload 事后选最优固定动作* | *2.53* | *2.71* |
| *局部事后参考（不可部署）* | *3.08* | *3.31* |
| EAGLE-3（调优树） | 2.22 | 2.53 |
| **SpecRouter（调优动作池）** | **2.83** | **3.14** |

> 解读：SpecRouter 不仅在两个目标模型上都是最快的可部署选择器，还超过了「在测试集上事后为每个 workload 挑最优固定动作」这个不可部署的对照。把所有动作的配置都在验证集上调优后，对调优 EAGLE-3 的领先仍达 27.5% 和 24.2%。效率上看，SpecRouter 每提交一个 token 花 15.6 ms，比 EAGLE-3 的 24.6 ms 低 37%；而打分整个动作池每个 block 只花 0.37 ms（占解码时间 0.66%）。

**逐 workload 看，没有永远最快的固定动作**：在 Llama 上，最快的固定动作在 6 个 workload 上是 SAM、1 个是 Draft LM、9 个是 EAGLE-3。SpecRouter 在 15/16 个 Llama workload 和 13/16 个 Qwen workload 上超过这个「事后最优固定动作」，优势集中在多个动作都有竞争力的 workload（如 Delegate-52 高 43%、FineEdit 达 $5.85\times$、BFCL 高 23%）。它还避开了 EAGLE-3 的长上下文退化：RepoBench、InfiniteBench、GovReport 上固定 EAGLE-3 只有 $1.00\times$、$0.89\times$、$0.84\times$，而 SpecRouter 达到 $2.15\times$、$1.19\times$、$1.73\times$。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecRouter-Reusable-Payoff-Prediction-for-Cost-Aware-Speculative-Decoding/figures/fig-workloads.png)

> 图解：Table 2 的对数坐标视图。空心点为每个 workload 最快的固定动作（颜色区分动作类型），实心点为 SpecRouter。可以看到没有任何一个固定动作在所有 workload 上最优，而 SpecRouter 在绝大多数 workload 上压过所有固定动作。

### 对比在线选择器：包括在对方主场

SpecRouter 还赢了在线学习方法。在五个动作的池子里，UCB 和 EXP3 只跑到 $1.80\times$ 和 $1.73\times$，比固定 EAGLE-3（$2.16\times$）还低——日志显示它们把 block 几乎均匀地摊在五个动作上，把最多的份额给了每个 block 提交 token 最多但耗时也最长的 Draft LM。换用 BanditSpec 论文里考虑成本的 throughput reward，八个变体里最好的也只有 $1.84\times$。

更硬的对决在 HedgeSpec 自己的主场：用其发布的 EAGLE 专家池、其数据和其代码端到端运行，**SpecRouter 以 $4.16\times$ 对 HedgeSpec 的 $3.79\times$ 获胜**，且在全部七个领域领先；距离「使用领域标签的领域匹配专家」（$4.26\times$）只差 2.2%——而 SpecRouter 的收益预测器完全不用领域标签。

### 泛化：采样、思考模式、更大模型

| 目标与设置 | EAGLE-3 | SpecRouter | 相对增益 |
|---|---|---|---|
| Llama-3.1-8B，$T=0.6$ 采样 | 2.03 | **2.56** | +26% |
| Qwen3-8B，$T=0.7$ 采样 | 2.20 | **2.82** | +28% |
| Qwen3-32B，贪心 | 2.13 | **2.66** | +25% |
| Llama-3.3-70B，贪心 | 2.64 | **3.61** | +37% |

贪心训练的预测器在采样下原封不动使用，仍保持 26–28% 的领先；Qwen3 开思考模式时 EAGLE-3 是最快草稿器、关掉时 SAM 最快，SpecRouter 两种模式下分别超过最优单草稿器 14% 和 40%。此外，CUDA Graphs 下边际不变，输出越长优势越大（Llama 上从 256 token 时的 29% 涨到 2048 token 时的 58%）；把并行草稿器 PARD 加进池子后比 PARD 单独快 25.9%，在 SGLang 里对 Qwen3.5-9B 原生 MTP 头快 15%。

## 消融：钱到底省在哪一步

| 改动 | 相对 SpecRouter 的变化 | 加速比 | 降幅 |
|---|---|---|---|
| — | SpecRouter（5 动作，完整配置） | **2.75** | — |
| 决策规则 | 选预测提交最长的（不看成本） | 2.31 | −16.0% |
| 决策规则 | 在 SAM 头上用 HVD 式阈值 | 2.55 | −7.3% |
| 粒度 | 每个请求只路由一次 | 2.46 | −10.5% |
| 输入 | 只用前缀统计量 | 2.59 | −5.8% |
| 输入 | 只用目标 hidden state | 2.69 | −2.2% |
| 成本模型 | 每个动作一个静态成本 | 2.75 | −0.1% |
| 训练 | 只用回归损失 | 2.68 | −2.5% |
| 训练 | 只用决策损失 | 2.63 | −4.4% |
| 训练 | 不做因果重加权 | 2.66 | −3.3% |
| 扩展 | workload 留出训练 | 2.59 | −5.8% |
| 扩展 | 加入 EAGLE-3 $60/7/10$ 树 | 2.81 | +2.2% |

几个值得记住的结论：

- **显式比较成本是最大的单一因素**：只看「谁提交得多」掉 16%，换成阈值决策掉 7.3%。
- **路由必须在请求内部反复发生**：把第一个决策沿用到请求结束，直接掉到事后最优固定动作之下。
- **目标 hidden state 的价值在于「启用更多动作」**：只用前缀统计量时，路由器只学会在拷贝和 EAGLE 之间二选一，从不选 N-gram 和 Draft LM；加上目标状态后这两个动作贡献了 16% 的 token，且在每个训练预算下都占优。
- **成本模型可以很简单**：每个动作一个常数成本就够了——价值的大头由精确监督和成本比较承载，而非精巧的成本模型。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecRouter-Reusable-Payoff-Prediction-for-Cost-Aware-Speculative-Decoding/figures/fig-representation.png)

> 图解：目标 hidden state 如何改变路由行为。(a) 加速比随训练请求数变化：只用前缀统计量的预测器在 2500 条后趋于平稳，而加入目标状态的版本持续增长。(b) 10000 条训练请求下各动作贡献的 token 份额：加上目标状态后 N-gram 与 Draft LM 从零变成合计约 16%，宏观加速比从 2.59× 提到 2.75×。

下图给出四个请求上 SpecRouter 与局部事后参考的动作切换轨迹，可以直观看到路由如何在拷贝与神经草稿之间随续写内容来回切换。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecRouter-Reusable-Payoff-Prediction-for-Cost-Aware-Speculative-Decoding/figures/fig-switching.png)

> 图解：随生成过程演化的动作选择。横向长度表示提交的输出 token 数，颜色表示被选中的动作；上行为局部事后参考，下行为 SpecRouter。两者的切换模式高度相似，说明学到的路由确实在逼近「每个 block 都选最划算动作」的理想行为。

## 部署迁移：一个预测器打天下

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecRouter-Reusable-Payoff-Prediction-for-Cost-Aware-Speculative-Decoding/figures/fig-transfer.png)

> 图解：部署战役结果（Llama-3.1-8B，请求含 prefill 的汇总加速比）。(a) 在 A40 与 H200、batch size 1/4/16 共六种设置下，同一个从未重训的预测器（两种成本拟合）都是最快策略；柱状从 batch 16 的最优固定策略 $1\times$ 起画。(b) A40 batch 16 下各动作的 token 份额：只重校准成本，策略就从 EAGLE-3（78%）转向 SAM（83%），接近局部事后参考的 75%。

这是「收益与成本解耦」设计回报最直接的场景。收益预测器原封不动地跨部署迁移，成本在相对关系稳定时也能直接复用：A40 batch 1 上拟合一次的成本拿去跑 batch 4 和 H200，重校准对加速比的影响最多 2.1%——前面那个缩放不变性预言了这一点，因为两种 GPU 上 EAGLE-3 与 target-only 的成本截距比都稳定在 1.50–1.76。

当相对成本真的变化时，**只重校准成本就能改变策略**：batch size 16 时验证不再近乎免费，固定 EAGLE-3 变得比 target-only 还慢，而同一组收益预测在重校准成本后把 83% 的 token 转向 SAM，两种 GPU 上都达到 $1.08\times$，优于重调的阈值基线的 $1.01\times$。

真正的服务场景下，服务器运行的是「p90 每 token 延迟（TPOT）不超标前提下的最大 batch」。论文在 A40 上对 Llama-3.1-8B 测量了 8 种固定策略和 SpecRouter 在 25/50/100 ms 三档 p90 TPOT 限制、长短两类上下文下的最高可持续吞吐：

> 结果：**每种固定策略至少在一个限制下失败，而单一 SpecRouter 部署满足全部五档**——在其中三档领先最快固定策略，另外两档差距在 3.5% 以内。最快固定策略本身随流量、限制和 batch size 变化（短上下文是 EAGLE-3 的某个树配置，长上下文是 SAM），这正是固定策略必然顾此失彼的原因。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecRouter-Reusable-Payoff-Prediction-for-Cost-Aware-Speculative-Decoding/figures/fig-pareto.png)

> 图解：吞吐—延迟曲线（A40，同步 batch，128 token 输出上限）。每个点是一个 batch size（已标注），虚线为 25/50/100 ms 的 p90 TPOT 限制。SpecRouter 的曲线在五档限制下都覆盖到固定策略达不到的区域。

另一个工程上很友好的结论：显存受限的部署可以用「精简池」（target-only + SAM + EAGLE-3），其 KV 容量与只用 EAGLE-3 完全一致，却保留完整路由器 98.5–99% 的速度；瓶颈只是独立 Draft LM 的权重和 KV cache。

下图展示了成本感知决策规则的几何图景。

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecRouter-Reusable-Payoff-Prediction-for-Cost-Aware-Speculative-Decoding/figures/fig-decision-c.png)

> 图解：「每提交 token 成本」规则的几何解释。每个动作是坐标系中的一点（横轴：预测提交 token 数；纵轴：以 target-only 步数计的成本），从原点出发斜率最低的射线获胜。(a) 续写内容让点在水平方向移动（改变收益）；(b) 部署环境让点在竖直方向移动（改变成本）。EAGLE-3 的成本为 A40 实测，其余坐标为示意。这个图也直观说明了为什么收益与成本必须分开建模——它们由完全不同的因素驱动。

## 局限与总结

论文坦承的局限包括：主要研究基于贪心解码、8B 模型、256 token 输出和同步单动作 batch；精确标签与迁移依赖跨后端可复现的提案与验证，提案变了的动作需要重新标注；离线收集的代价不低（Llama 预测器用了约 120 A40 GPU 小时、165 万条反事实标签行）；常驻多个神经草稿器增加约 3.3 GB 显存。消融与部署分析只在 Llama 上进行。

**核心要点回顾**：

- **问题重构**：草稿器选择被拆成两个独立问题——「会提交多少 token」（取决于续写内容）和「要花多少时间」（取决于部署环境），分开预测、分开校准。
- **免费的精确监督**：贪心验证下所有动作的提交 token 数可离线精确计算，投机采样下有闭式期望，路由学习因此成为纯监督学习，推理时零探索。
- **成本比较是最大功臣**：显式比较「每 token 成本」贡献了最大单项增益；2.75×/2.95× 的加速比超过调优阈值混合、在线 bandit 和 HedgeSpec（$4.16\times$ vs $3.79\times$）。
- **一个预测器跨部署复用**：跨 A40/H200、batch 1/4/16 从未重训，只重校准成本即可让策略从 EAGLE-3 转向 SAM，并在延迟目标下满足所有固定策略能满足的全部服务档位。
- **扩展成本低**：新草稿器加入池子只需离线标签、一个输出头和一个成本（实测 7.4 GPU 小时标注 + 11 秒训练）。

展望：跨请求共享的 suffix cache、continuous batching 下逐请求动作选择，都是同一接口的自然延伸；而「预测收益 + 独立定价」的范式，也为任何「多机制二选一」的推理优化问题提供了一个可复用的模板。

> 本文参考自 [SpecRouter: Reusable Payoff Prediction for Cost-Aware Speculative Decoding](http://arxiv.org/abs/2612.00644v1)