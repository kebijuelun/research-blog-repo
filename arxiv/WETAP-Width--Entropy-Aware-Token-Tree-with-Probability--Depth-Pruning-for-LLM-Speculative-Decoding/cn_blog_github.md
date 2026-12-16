# WETAP：熵定树宽、概率深度剪枝，加速投机解码

Speculative Decoding（投机解码，SD）用草稿模型先猜、目标模型批量验，是加速 LLM 推理的主流手段；基于 token tree 的方法再把候选扩展成树，以提升每次验证接受的 token 数。这篇论文（WETAP，AAAI 2027 投稿）抓住现有方法的两个盲区：**树宽固定分配**与**只按概率剪枝**。作者先用三组实验证明：理想的层宽随层间不确定性（熵）变化、相邻层熵高度持续、深层低概率 token 仍有可观接受潜力，进而提出一个无需训练的框架——用前一层熵决定下一层宽度、用“概率+深度”联合打分剪枝。结果是 LLaMA-3.1-8B/70B 上最高 **2.5× / 4.8×** 的墙钟加速，套到 EAGLE-3 上还能继续涨。

## 背景：树形 SD 的两个老毛病

LLM 自回归解码是逐 token 的串行过程，大模型部署的成本大头就在这里。SD 的思路是：让一个轻量草稿模型（draft model）快速猜出多个候选 token，再用目标模型（target model）一次前向并行验证。由于验证是一次批量计算，开销远小于逐 token 解码；被接受的候选越多，整体加速比越高。

树形 SD（如 SpecInfer、EAGLE-2）进一步把单条候选序列扩展成 token tree：每层保留多个候选 token，一次验证可以接受分散在不同路径上的多个 token，进一步提升 accepted length（接受长度）。

但现有方法普遍有两个结构性缺陷：

- **构造端：层宽是预设的**。要么固定每层 token 数，要么形状手工指定。树的“自适应”只体现在剪枝后的形状上，每层分多少预算在构造时就已经定死，与当层的不确定性无关。
- **剪枝端：只看累积概率**。token 的累积草稿概率（cumulative draft probability）沿路径逐层相乘，越深的 token 概率越小。只按概率排序保留，系统性地偏向浅层 token，可能丢掉深层仍有接受潜力的候选。

> 博主点评：这个批评切中要害。“先造大再砍”的剪枝范式里，砍刀的度量标准只有概率一个维度——而概率本身随深度天然衰减，等于在评分规则里埋了一个“深度惩罚”。

## 三个实证观察：设计的全部依据

WETAP 不是先想方法再找证据，而是先做实证分析、再设计方法。下面三个观察分别支撑构造、宽度预测和剪枝三个模块。

### 观察一：理想宽度随层间熵变化

作者以熵 0.5 为阈值把层分为低熵/高熵两组（仅用于分析分组），统计不同宽度下各概率排名区间的 token 对总接受的贡献。

![低熵层：不同宽度下各排名区间的接受贡献](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/WETAP-Width--Entropy-Aware-Token-Tree-with-Probability--Depth-Pruning-for-LLM-Speculative-Decoding/entropy_motivation_low_new.png)

![高熵层：不同宽度下各排名区间的接受贡献](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/WETAP-Width--Entropy-Aware-Token-Tree-with-Probability--Depth-Pruning-for-LLM-Speculative-Decoding/entropy_motivation_high_new.png)

> 图解：两图分别展示低熵层（左）与高熵层（右）在不同树宽下，不同概率排名区间的 token 对总接受长度的贡献。左图中无论宽度如何变化，top-3 token 的贡献始终维持在约 0.99，排名更低的 token 几乎不贡献；右图中 top-3 以外的 token 贡献随宽度从 16 增至 64 几乎翻倍（0.035 → 0.071），说明高熵层的接受潜力更分散。

结论很直接：**低熵层（模型很确定）给 top-3 就够了，加宽纯属浪费；高熵层（模型犹豫）接受潜力分散在更多 token 上，值得加宽探索。**固定宽度对两类层都不合适。

### 观察二：相邻层熵高度持续

要按熵分配宽度，有个鸡生蛋问题：第 $t+1$ 层的宽度要在该层展开**之前**决定，而它自己的熵此时还算不出来。作者于是检查第 $t$ 层的熵能不能预测第 $t+1$ 层。

| 第 $t$ 层状态 | 第 $t+1$ 层低熵 | 第 $t+1$ 层高熵 |
| --- | --- | --- |
| **低熵** | **87.9%** | 12.1% |
| **高熵** | 2.1% | **97.9%** |

> 图解：MT-Bench 上相邻两层熵状态的转移概率。低熵层之后仍是低熵的概率高达 87.9%，高熵层之后仍是高熵的概率更高达 97.9%。熵状态在相邻层之间高度“粘滞”，这意味着前一层熵是估计下一层不确定性的可靠信号。

这为“用前一层熵当下一层宽度的输入”提供了实证基础。

### 观察三：深层低概率 token 仍有接受潜力

作者构造深度 8、固定宽度 16 的草稿树，统计各位置（按累积概率排名）在各层的接受次数。

![8 层全 16 个位置的接受热力图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/WETAP-Width--Entropy-Aware-Token-Tree-with-Probability--Depth-Pruning-for-LLM-Speculative-Decoding/heatmap_8x16_outlined.png)

![低排名后 10 个位置的接受热力图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/WETAP-Width--Entropy-Aware-Token-Tree-with-Probability--Depth-Pruning-for-LLM-Speculative-Decoding/heatmap_8x10_tail_outlined.png)

> 图解：左图展示全部 16 个排名位置在 8 层中的接受次数热力图（位置索引越小排名越高，显示在 y 轴越下方）；右图放大排名靠后的 10 个低概率位置。总体接受次数随深度递减（左图），但在低概率的后段位置中，**更深的层接受次数反而更高**（右图）——累积概率低不等于没有接受价值。

> 博主点评：这是全文最关键的一张图。它说明“概率排名”这个剪枝指标和“实际会被接受”这件事在深层是错位的，而错位的原因很朴素：累积概率惩罚深度，接受概率只关心条件概率。

三个观察合起来就是 WETAP 的设计蓝图：

- 宽度应该随层间熵自适应 → **熵引导的动态宽度构造**
- 第 $t+1$ 层熵不可得，但相邻层熵持续 → **用第 $t$ 层熵代理**
- 概率-only 剪枝误杀深层候选 → **概率-深度联合剪枝**

## 方法：WETAP 的两个核心模块

WETAP 完全 training-free：不加模块、不微调、不改草稿模型，只在树构造与剪枝两个环节插入决策逻辑。一次 SD 迭代的流程如下图：

![WETAP 一次迭代的完整流程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/WETAP-Width--Entropy-Aware-Token-Tree-with-Probability--Depth-Pruning-for-LLM-Speculative-Decoding/illustration_cropped.png)

> 图解：图 (a) 为熵引导的动态宽度构造——每层的宽度由前一层的熵决定，熵高则宽、熵低则窄；图 (b) 为概率-深度联合剪枝——把树剪到预设 token 预算内，打分同时考虑累积概率和深度以保留有潜力的深层 token。剪枝后的草稿树由目标模型并行验证，接受的 token 拼回输入前缀，进入下一轮迭代。

### 模块一：熵引导的动态宽度构造

树构造的经典目标是在预算内最大化树中 token 的累积草稿概率之和：

$$
\max_{\mathcal{T}} \sum_{v \in \mathcal{T}} f(v)
$$

其中 $f(v)$ 是 token $v$ 沿根到该节点路径的累积草稿概率：

$$
f(v) = \prod_{\hat{v} \in \mathrm{Anc}(v)} p_d(\hat{v})
$$

$\mathrm{Anc}(v)$ 表示根到 $v$ 路径上的全部 token（含 $v$ 自身），且 $p_d(\mathrm{root})=1$。WETAP 保留了“按累积概率给 token 排序”的惯例，但把“每层留几个”从固定值改成熵的函数。

**为什么宽度应该随熵单调变化？** 作者给了一个理论命题：在 token 概率呈指数衰减、目标简化为“覆盖率-成本”权衡的模型下，最优宽度 $W_t^*$ 对层熵 $H_t$ 单调递增：

$$
\frac{\partial W_t^*}{\partial H_t} > 0
$$

直观理解：层分布越平（熵高），靠后的候选 token 概率衰减越慢，多扩一个分支能覆盖到更多有效概率质量，值得；层分布越尖（熵低），第 4 个 token 的概率已经趋近于零，再扩就是白算。完整证明（附录 F）分三步：先论证排序后 logits 的局部线性近似使 token 概率随排名指数衰减 $q'(x_i) \approx C(\beta)\exp(-\beta i)$；再证明该分布的熵 $H(\beta)$ 对衰减率 $\beta$ 严格递减（$\partial H / \partial \beta = -\beta\,\mathrm{Var}(i) < 0$）；最后由边际条件 $q'(x_{W_t^*}) \approx \lambda$ 解出 $W_t^* \approx \log(C/\lambda)/\beta(H_t)$，熵越高 $\beta$ 越小、$W_t^*$ 越大。

**具体实现。** 宽度被限制在预设区间 $[W_{\min}, W_{\max}]$ 内。先把层内累积概率做 $\ell_1$ 归一化成合法分布：

$$
p'(x_i) = \frac{p(x_i)}{\sum_{j=1}^{W_t} p(x_j)}
$$

计算层熵及其归一化（除以理论最大值 $\log W_t$，消除宽度本身对熵量纲的影响）：

$$
H_t = - \sum_{i=1}^{W_t} p'(x_i) \log p'(x_i)
$$

$$
H^{\mathrm{norm}}_t = \min\left(1, \max\left(0, \frac{H_t}{\log W_t}\right)\right)
$$

再通过幂函数映射得到下一层宽度：

$$
W_{t+1} = \mathrm{round}\left(W_{\min} + (W_{\max} - W_{\min})(H_t^{\mathrm{norm}})^{\gamma}\right)
$$

其中 $\gamma > 0$，第一层初始化为 $W_1 = W_{\min}$。分布完全集中时 $H^{\mathrm{norm}}_t = 0$，宽度落到下限；最分散时取到上限。确定 $W_{t+1}$ 后，草稿模型对第 $t$ 层所有 token 并行前向，按累积概率多项式采样保留 $W_{t+1}$ 个子 token——每个父节点的子节点数也是动态决定的。

### 模块二：概率-深度联合剪枝

动态宽度构造出的树可能超过 token 预算 $B$，需要剪枝。对深度为 $d_v$ 的 token $v$，深度归一化为 $l_v = d_v / D$（$D$ 为最大树深）；累积概率 $p_v$ 做 min-max 归一化：

$$
\tilde{p}_v = \frac{p_v - p_{\min}}{p_{\max} - p_{\min} + \epsilon}
$$

联合打分定义为：

$$
\mathrm{Score}_v = \alpha \, \tilde{p}_v + (1-\alpha) \, l_v
$$

$\alpha \in [0, 1]$ 权衡概率与深度。深度项给深层 token 加分，抵消累积概率随深度的系统性衰减。

**这个启发式有理论依据吗？** 附录 G 给出四步推导，核心命题是：把概率-only 剪枝保留的浅层 token 子集 $\mathcal{U}_{\mathrm{shallow}}$ 换成等量的深层 token $\mathcal{W}_{\mathrm{deep}}$，只要

$$
\sum_{w \in \mathcal{W}_{\mathrm{deep}}} \mathrm{P}(A_w) > \sum_{u \in \mathcal{U}_{\mathrm{shallow}}} \mathrm{P}(A_u)
$$

期望接受长度的增量就为正。证明链条很干净：

1. **期望长度分解**：期望接受长度等于所有保留 token 被接受概率之和，$\mathbb{E}[L] = \sum_{v \in \mathcal{V}} \mathbb{P}(A_v)$（接受序列是验证路径的前缀，用指示变量加期望线性性即得）。
2. **浅层 token 边际收益有限**：同父节点的候选互斥，若高概率兄弟已覆盖父路径条件下的绝大部分概率质量（残余 $\eta_u$），则 $\mathrm{P}(A_u) \le \eta_u$——浅层低排名 token 常常“挤在”高概率兄弟的残差里，价值有限。
3. **深层 token 贡献恒正**：结构合法的深层 token，只要父路径接受概率非零且条件接受概率 $\delta_w > 0$，就有 $\mathrm{P}(A_w) = \delta_w\,\mathrm{P}(A_{\mathrm{pa}(w)}) > 0$。
4. 两者结合即得上述充分条件：把预算从“被兄弟挤占的浅层残差”挪到“条件概率尚可的深层候选”上，期望接受长度严格提升。

**四阶段剪枝-修复。** 直接按联合分数 top-$B$ 选取有个隐患：概率-only 剪枝中子节点概率必然低于祖先，天然保证树结构合法；但加入深度项后，子节点可能因更深而排分高于父节点，父节点被剪掉、树就断了。WETAP 用一个四阶段流程解决：

- **S1 分数剪枝**：按联合分数取 top-$B$。
- **S2 结构补全**：为入选 token 补齐被遗漏的所有祖先，此步可能暂时超出 $B$。
- **S3 浅层叶子精修**：优先删除浅层叶子——它们处在更短的草稿路径上，对延长接受长度的贡献更小；按（深度，概率）从小到大删，直到不超预算。
- **S4 兜底剪枝**：若仍超预算，迭代删除累积概率最低的叶子，直到满足 $B$。

整个剪枝的复杂度是 $\mathcal{O}(N \log N)$（S1 和 S4 的排序主导），与常规概率-only 剪枝同阶，不引入渐近额外开销。

最后，剪枝后的草稿树由目标模型通过标准无损投机采样验证：每个 token $x$ 以概率 $\min(1, p(x)/q(x))$ 被接受，首个被拒绝处做残差重采样。接受 token 加一个 bonus token 构成下一轮前缀，严格保持目标分布。

> 博主点评：整个框架没有任何需要学习的东西——两个超参 $\alpha$（剪枝中概率的权重）和 $\gamma$（宽度映射的幂指数）在所有数据集上固定取 0.8 和 1.2。这在“万物皆可训练”的今天反而成了卖点：即插即用，没有训练成本和对齐风险。

## 实验设置

作者在三个文本生成任务上评估：MT-Bench（多轮对话）、HumanEval（代码）、GSM8K（数学），最大生成长度 1024，batch size 1。草稿模型 LLaMA-3.2-1B-Instruct，目标模型 LLaMA-3.1-8B-Instruct（单卡 L20 48GB）和 LLaMA-3.1-70B-Instruct（双卡 A800 80GB）。

对比方法均为 training-free 的树形 SD：SpecInfer、DSBD、SpecExec、MTAD、OPT-Tree。所有方法统一树深 8、token 预算 64，不做方法特定调参。WETAP 宽度区间 $[8, 64]$，top-$K=10$、top-$P=0.9$，随机种子 0。除 MTAD 外所有方法都使用无损验证、保持目标分布，因此只报告生成质量以外的指标：平均生成长度 $M$（每次 SD 迭代生成的 token 数）和相对朴素自回归解码的墙钟加速比。

## 主结果：全面且稳定的第一

| 目标模型 | 方法 | MT-Bench $M$ / 加速 | HumanEval $M$ / 加速 | GSM8K $M$ / 加速 | 总加速 |
| --- | --- | --- | --- | --- | --- |
| LLaMA-3.1-8B（T=0） | Vanilla | 1.00 / 1.00× | 1.00 / 1.00× | 1.00 / 1.00× | 1.00× |
| | SpecInfer | 6.61 / 2.16× | 5.60 / 1.92× | 5.47 / 2.05× | 2.04× |
| | DSBD | 3.68 / 1.10× | 5.11 / 1.57× | 4.04 / 1.27× | 1.31× |
| | SpecExec | 7.12 / 1.26× | 7.67 / 1.32× | 7.73 / 1.32× | 1.30× |
| | MTAD | 7.69 / 2.12× | 8.42 / 2.23× | 8.31 / 2.20× | 2.18× |
| | OPT-Tree | 6.17 / 2.18× | 7.63 / 2.20× | 7.30 / 2.24× | 2.21× |
| | **WETAP** | **8.01 / 2.44×** | **8.65 / 2.51×** | **8.58 / 2.50×** | **2.48×** |
| LLaMA-3.1-70B（T=0） | Vanilla | 1.00 / 1.00× | 1.00 / 1.00× | 1.00 / 1.00× | 1.00× |
| | SpecInfer | 3.99 / 1.91× | 6.37 / 4.04× | 5.95 / 3.94× | 3.30× |
| | DSBD | 3.39 / 2.14× | 3.84 / 2.36× | 3.65 / 2.27× | 2.26× |
| | SpecExec | 6.58 / 2.55× | 7.41 / 2.71× | 7.83 / 2.97× | 2.74× |
| | MTAD | 5.69 / 2.22× | 7.41 / 3.94× | 7.26 / 3.95× | 3.37× |
| | OPT-Tree | 5.44 / 3.78× | 6.02 / 3.86× | 6.27 / 4.13× | 3.92× |
| | **WETAP** | **6.24 / 3.88×** | **7.75 / 4.64×** | **7.68 / 4.79×** | **4.44×** |
| LLaMA-3.1-8B（T=1） | SpecInfer | 6.24 / 1.91× | 5.35 / 1.74× | 5.21 / 1.58× | 1.74× |
| | DSBD | 5.49 / 1.51× | 6.32 / 1.78× | 6.06 / 1.61× | 1.63× |
| | SpecExec | 5.32 / 0.93× | 5.57 / 0.95× | 5.65 / 0.98× | 0.95× |
| | MTAD | 8.06 / 2.02× | 8.46 / 2.09× | 8.36 / 2.03× | 2.05× |
| | OPT-Tree | 5.59 / 2.06× | 7.15 / 2.06× | 6.49 / 2.08× | 2.07× |
| | **WETAP** | **7.90 / 2.32×** | **8.46 / 2.40×** | **8.28 / 2.37×** | **2.36×** |
| LLaMA-3.1-70B（T=1） | SpecInfer | 4.29 / 2.91× | 6.08 / 3.87× | 5.86 / 3.80× | 3.53× |
| | DSBD | 3.80 / 2.26× | 5.38 / 3.13× | 4.69 / 2.71× | 2.70× |
| | SpecExec | 5.28 / 2.01× | 5.81 / 2.09× | 5.97 / 2.28× | 2.13× |
| | MTAD | 6.63 / 3.42× | 7.83 / 3.94× | 7.62 / 3.93× | 3.76× |
| | OPT-Tree | 5.05 / 3.65× | 6.69 / 4.15× | 6.64 / 4.32× | 4.04× |
| | **WETAP** | **6.42 / 3.85×** | **7.65 / 4.55×** | **7.58 / 4.59×** | **4.33×** |

> 图解：全部 4 个设定（8B/70B × 温度 0/1）× 3 个数据集的组合中，WETAP 的总加速全部第一。温度 0 下 8B 达 2.48×、70B 达 4.44×；温度 1 下仍有 2.36× 和 4.33×。值得注意的是平均生成长度 $M$ 的差距：8B、T=0 时 WETAP 达 8.01–8.65，明显超过 OPT-Tree 的 6.17–7.63——说明自适应构造和联合剪枝确实换来了更多被接受的 token，而非靠别的技巧。大模型上优势同样保持，说明方法随规模扩展。

## 消融：两个模块都有贡献

| 方法 | MT-Bench | HumanEval | GSM8K | 总加速 |
| --- | --- | --- | --- | --- |
| **WETAP** | **2.44×** | **2.51×** | **2.50×** | **2.48×** |
| 去掉动态宽度（固定宽 32） | 2.21× | 2.30× | 2.26× | 2.26× |
| 去掉联合剪枝（概率-only） | 2.18× | 2.24× | 2.19× | 2.20× |
| 宽度区间 [8, 32] | 2.30× | 2.41× | 2.42× | 2.38× |
| 宽度区间 [16, 64] | 2.34× | 2.35× | 2.40× | 2.36× |

> 图解：在 LLaMA-3.1-8B、温度 0 下分别移除两个模块。去掉熵引导动态宽度，总加速从 2.48× 跌到 2.26×；把概率-深度联合剪枝退回概率-only，跌到 2.20×。两个模块各自贡献约 0.2–0.3× 的加速，缺一不可。宽度区间从默认 [8, 64] 改为 [8, 32] 或 [16, 64] 仅有小幅波动，且都优于所有 16–128 的固定宽度变体——方法对宽度区间不敏感。

## 与 EAGLE-3 和 TALON 的对比

### 与 EAGLE-3 正交互补

EAGLE-3 通过训练提升草稿-目标对齐，WETAP 优化树构造与剪枝，两者作用于不同环节。把 WETAP 接到 EAGLE-3 上（宽度动态调整区间 [8, 16]，原 EAGLE-3 固定宽度 16）：

| 方法 | MT-Bench | HumanEval | GSM8K | 总加速 |
| --- | --- | --- | --- | --- |
| EAGLE-3 | 3.23× | 3.89× | 3.35× | 3.49× |
| EAGLE-3 + WETAP | **3.49×** | **4.17×** | **3.69×** | **3.78×** |

> 图解：LLaMA-3.1-8B、温度 0 下，WETAP 把 EAGLE-3 的总加速从 3.49× 提升到 3.78×，三个任务全面上涨。训练对齐与无训练的结构优化可以叠加。

### 与最接近的 TALON 对比

TALON 是同样做自适应树构造的方法（置信度门控扩展、免剪枝），但官方代码不可用，作者在相同预算（64 token、深度 8）下尽力复现：

| 方法 | MT-Bench | HumanEval | GSM8K | 总加速 |
| --- | --- | --- | --- | --- |
| TALON（T=0） | 2.17× | 2.38× | 2.22× | 2.26× |
| **WETAP（T=0）** | **2.44×** | **2.51×** | **2.50×** | **2.48×** |
| TALON（T=1） | 1.79× | 1.31× | 1.55× | 1.55× |
| **WETAP（T=1）** | **2.32×** | **2.40×** | **2.37×** | **2.36×** |

> 图解：温度 0 时 WETAP 2.48× 对 TALON 2.26×；温度 1 时差距拉大到 2.36× 对 1.55×。TALON 的在线宽度-深度分配在随机采样下退化明显，而 WETAP 的熵信号+深度补偿在两种温度下都稳。这也验证了论文的核心论点：只解决构造端的自适应不够，还得在剪枝端显式照顾深层低概率 token。

## 泛化性：Qwen 家族同样有效

在 Qwen3-0.6B（草稿）+ Qwen3-8B（目标）、温度 0、宽度区间 [8, 64] 上：

| 方法 | MT-Bench | HumanEval | GSM8K | 总加速 |
| --- | --- | --- | --- | --- |
| SpecInfer | 1.78× | 1.80× | 1.97× | 1.85× |
| MTAD | 2.05× | 1.97× | 2.07× | 2.03× |
| OPT-Tree | 2.10× | 1.99× | 2.14× | 2.08× |
| TALON | 2.19× | 2.08× | 2.13× | 2.13× |
| **WETAP** | **2.25×** | **2.26×** | **2.36×** | **2.29×** |

> 图解：换到 Qwen3 模型对后，WETAP 仍以 2.29× 的总加速位居第一。方法不依赖 LLaMA 的特定行为，对模型家族具有泛化性。

## 开销分析：剪枝几乎不要钱

WETAP 的额外计算到底花多少？作者分解了 LLaMA-3.1-8B 上一次 SD 迭代的草稿阶段延迟：

| 组件 | 延迟 (ms) | 占比 (%) |
| --- | --- | --- |
| 宽度与熵计算 | 0.1 | 0.08 |
| 剪枝总计 | 1.9 | 1.55 |
| — S1 分数剪枝 | 0.575 | 0.47 |
| — S2 结构补全 | 0.612 | 0.50 |
| — S3 浅层叶子精修 | 0.554 | 0.45 |
| — S4 兜底剪枝 | 0.142 | 0.12 |
| 草稿前向传播 | 101.2 | 82.41 |
| 其他 | 19.6 | 15.96 |
| **草稿阶段总计** | **122.8** | **100.00** |

> 图解：整个联合剪枝只占草稿阶段延迟的 1.55%，宽度-熵计算更是只有 0.08%；绝对大头仍是草稿前向（82.41%）。也就是说 WETAP 用约 1.5% 的结构性开销换回了 10% 以上的加速提升，投入产出比非常高，且与 $\mathcal{O}(N \log N)$ 的复杂度分析一致。

## 附录补充实验

**观察的跨数据集泛化。** 在 GSM8K 和 HumanEval 上，三个核心观察全部复现：低熵层 top-3 贡献在两种宽度下均 ≥0.992；高熵层非 top-3 贡献从宽度 16 到 64 明显提升（GSM8K 0.018→0.039，HumanEval 0.021→0.042）；相邻层熵转移概率保持在 91.5%–95.2% 的高粘滞区间。观察不是 MT-Bench 的巧合。

![GSM8K 低熵层接受贡献](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/WETAP-Width--Entropy-Aware-Token-Tree-with-Probability--Depth-Pruning-for-LLM-Speculative-Decoding/entropy_motivation_low_gsm8k.png)

![GSM8K 高熵层接受贡献](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/WETAP-Width--Entropy-Aware-Token-Tree-with-Probability--Depth-Pruning-for-LLM-Speculative-Decoding/entropy_motivation_high_gsm8k.png)

![HumanEval 低熵层接受贡献](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/WETAP-Width--Entropy-Aware-Token-Tree-with-Probability--Depth-Pruning-for-LLM-Speculative-Decoding/entropy_motivation_low_humaneval.png)

![HumanEval 高熵层接受贡献](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/WETAP-Width--Entropy-Aware-Token-Tree-with-Probability--Depth-Pruning-for-LLM-Speculative-Decoding/entropy_motivation_high_humaneval.png)

> 图解：四张图分别是 GSM8K 与 HumanEval 上低/高熵层的接受贡献分布，形态与 MT-Bench 完全一致——低熵集中在 top-3，高熵随宽度扩散，证实“宽度需求随熵变化”是跨任务的普遍规律。

**动态宽度 vs 固定宽度。** 与宽度 16/32/64/128 的固定宽度变体（其余配置相同）对比：

![动态宽度与固定宽度的加速对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/WETAP-Width--Entropy-Aware-Token-Tree-with-Probability--Depth-Pruning-for-LLM-Speculative-Decoding/dyn_width.png)

> 图解：三个数据集上 WETAP 的动态宽度（2.44×/2.51×/2.50×）全面超过所有固定宽度变体，且不存在“一个固定宽度在所有任务上最优”的情况——宽了浪费、窄了欠探索，动态分配是唯一稳赢策略。

**不同 token 预算下的表现。** 预算 32/48/64/96/128 下 WETAP 分别为 2.38×/2.40×/2.44×/2.35×/2.28×，在所有预算上都领先 MTAD、OPT-Tree、SpecInfer（三者的最佳均在 2.12×–2.19× 左右）：

![不同草稿 token 预算下的加速](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/WETAP-Width--Entropy-Aware-Token-Tree-with-Probability--Depth-Pruning-for-LLM-Speculative-Decoding/budget.png)

> 图解：预算 64 是覆盖率和计算开销的甜蜜点，WETAP 在此取得峰值 2.44×；但无论预算大小，WETAP 的曲线始终压在基线上方，说明方法对预算选择稳健，不需要精细调参。

**batch size、长生成与高难数学。** batch size 1/2/4/6/8 下 WETAP 分别为 2.44×/2.37×/1.96×/1.77×/1.53×，各 batch 下均优于 OPT-Tree 和 MTAD（方法未做批推理专门优化，随 batch 增大优势收窄但仍第一）。最大生成长度提到 2048 后 WETAP 仍以 2.34× 对 2.14× 领先 OPT-Tree。竞赛级数学上，AIME 2025 达 2.27×、MATH-500 达 2.29×，均超过 OPT-Tree（2.12×）和 MTAD（2.05×）。Qwen2.5-7B 草稿 + Qwen2.5-32B 目标上，WETAP 在 MT-Bench/HumanEval/GSM8K 分别达 2.50×/2.92×/3.12×，总加速 2.85×，显著超过 OPT-Tree 和 MTAD 的 2.62×。

## 剪枝过程实例

附录 E 给了一个可对照的四阶段剪枝示例：深度 4、宽度区间 [3, 6]、预算 $B=12$。动态宽度构造出 3/5/4/4 的四层，共 16 个 token。

![四阶段联合剪枝示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/WETAP-Width--Entropy-Aware-Token-Tree-with-Probability--Depth-Pruning-for-LLM-Speculative-Decoding/visualization.png)

> 图解：左上为构造好的原始树（16 token，同层按累积概率排名）；右上为 S1 分数剪枝后选中 12 个 token，但 token 5/6/11 的父节点 2/3/7 被漏掉；右下为 S2 结构补全，把遗漏的祖先补回来（此时又超过 12）；随后 S3 优先删除浅层叶子 8 和 12，S4 再按最低概率删除叶子 15 和 16；左下为最终满足预算的合法树。可以看到深度项确实让一些深层 token 幸存了下来。

## 总结与展望

- 三个实证观察撑起了整个设计：理想层宽随层间熵变化、相邻层熵高度持续（低熵→低熵 87.9%，高熵→高熵 97.9%）、深层低概率 token 仍有非平凡的接受潜力。
- WETAP 完全 training-free：前一层归一化熵经幂函数映射决定下一层宽度（区间 [8, 64]），剪枝用“概率+深度”联合打分加四阶段修复保结构合法，复杂度与概率-only 剪枝同为 $\mathcal{O}(N \log N)$。
- LLaMA-3.1-8B/70B 上最高 2.48×/4.44× 加速，温度 0/1 都稳定第一；接 EAGLE-3 后 3.49×→3.78×，与训练类方法正交互补。
- 消融显示两个模块各自贡献约 0.2–0.3×，对宽度区间、token 预算、batch size、生成长度均不敏感；泛化到 Qwen2.5/Qwen3 家族依旧领先。
- 联合剪枝只占草稿阶段延迟 1.55%，用极小开销换取稳定加速。

局限也很坦诚：实验只用单一随机种子，缺乏多轮方差报告；另外方法尚未覆盖混合注意力架构（如 Qwen3.5），需要针对其树计算做架构特化的重新设计——把熵信号和深度补偿推广到更宽的架构家族，是值得期待的下一步。

> 本文参考自 [WETAP: Width–Entropy-Aware Token Tree with Probability–Depth Pruning for LLM Speculative Decoding](http://arxiv.org/abs/2612.21876v1)