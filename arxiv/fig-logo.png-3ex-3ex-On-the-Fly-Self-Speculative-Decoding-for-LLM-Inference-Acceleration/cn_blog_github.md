# Swift：跳过中间层做草稿，免训练无损加速大模型推理

大语言模型（LLM）逐字生成的自回归解码方式，让推理延迟随着模型规模扩大而愈发严峻。投机解码（Speculative Decoding, SD）虽然能无损加速，但现有方案要么需要额外训练草稿模块，要么需要数小时的离线层搜索，难以真正“即插即用”。本文解读的 **Swift** 提出了一条全新路线：**直接跳过目标大模型的部分中间层作为轻量草稿模型，并在推理过程中在线自适应地挑选要跳的层**。它在完全不改动原模型参数和输出分布的前提下，实现了 $1.3\times\sim1.6\times$ 的实际推理加速，在 LLaMA-2 系列的贪心解码下 Token 接受率高达 $98\%\sim100\%$。

## 一、背景：无损加速大模型，为什么“即插即用”这么难？

自回归解码每生成一个 Token，都需要把整个大模型的参数从显存读入计算单元。对于 70B 甚至更大的模型，这种“访存密集型”操作是推理延迟的主要瓶颈。

投机解码（SD）为此提供了一种“先猜后验”的思路：先用一个小巧的草稿模型快速猜出多个候选 Token，再交给完整的目标大模型一次性并行验证。只要验证策略设计得当，就能在严格保持原模型输出分布的同时提升解码速度。

然而，现有的 SD 方案在落地时面临明显的门槛：

- **需要额外训练的 SD（Training-required SD）**：例如 Medusa、Eagle 等方法，需要给目标模型外挂轻量草稿头并微调。虽然能拿到 $3\times\sim4\times$ 的加速，但训练成本高昂。以 Eagle 为例，训练 LLaMA-2-Chat-70B 需要在 4 张 A100（40GB）上跑近 2 天，并使用 7 万条 ShareGPT 对话数据。模型一更新，草稿模型就得重训。
- **即插即用 SD（Plug-and-play SD）**：以 Parallel Decoding 和 Lookahead 为代表的 Jacobi 解码方法，通过在输入后拼接伪 Token 来并行预测。但它们与 LLM 的自回归预训练目标天然不匹配，加速效果有限（通常 $1.2\times\sim1.4\times$）。

除了这两类方法，还有一条“层跳过（Layer Skipping）”的路线：LayerSkip 需要耗时的预训练或微调，会改变原模型的输出分布；Self-SD 虽然不改参数，但在推理前必须进行昂贵的贝叶斯优化（在 A6000 上对 LLaMA-2-13B 优化一次需要约 7.5 小时，70B 模型更是长达 20 小时）。

> **博主点评**：Swift 的聪明之处，在于它把“模型剪枝/跳层”和“投机解码”结合到了一起。大模型本身存在冗余层，跳过的层就由原模型全量验证来兜底，既不损失精度，也不用训练额外的模块。

下面这张表和图，直观展示了 Swift 与现有 SD 方法在机制和能力上的差异：

![Figure 1: 现有投机解码方法对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/intro.png)

> 图解：左侧（a）为 Jacobi 解码，向输入 Prompt 拼接多个伪 Token 一次性生成草稿，与自回归训练目标存在偏差；右侧（b）为 Swift 采用的稀疏性草稿（Sparsity-based Drafting），直接利用 LLM 内在的层稀疏性，跳过部分中间层生成草稿。

| 方法 | 草稿生成方式 | 需要额外模块 (AM) | 即插即用 (Plug&Play) | 贪心解码 | 随机采样 | Token Tree | 加速比 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Eagle | Draft Heads | 是 | 否 | 支持 | 支持 | 支持 | - |
| Rest | Context Retrieval | 是 | 否 | 支持 | 支持 | 支持 | - |
| Self-SD | Layer Skipping | 否 | 否 | 支持 | 支持 | 不支持 | - |
| Parallel | Jacobi Decoding | 否 | 是 | 支持 | 不支持 | 不支持 | $0.9\times\sim1.0\times$ |
| Lookahead | Jacobi Decoding | 否 | 是 | 支持 | 支持 | 支持 | $1.2\times\sim1.4\times$ |
| **Swift（本文）** | **Layer Skipping** | **否** | **是** | **支持** | **支持** | **支持** | **$1.3\times\sim1.6\times$** |

解决了“为什么需要免训练的跳层草稿”之后，下一个问题自然是：大模型的中间层真的可以随意跳过吗？如果跳错了，会不会导致草稿全被拒绝？

## 二、前情观察：中间层到底能不能随便跳？

要理解 Swift 的设计，得先看 Self-SD 面临的优化难题。给定一个拥有 $L$ 层（包含 Attention 和 MLP 层）的目标模型 $\mathcal{M}_T$，Self-SD 希望找到一个最优的跳层向量 $\boldsymbol{z} \in \{0,1\}^L$，使得平均每个 Token 的推理时间最短：

$$
\boldsymbol{z}^* = \underset{\boldsymbol{z}}{\arg\min} \frac{\sum_{\boldsymbol{x} \in \mathcal{X}} f(\boldsymbol{x} \mid \boldsymbol{z}; \boldsymbol{\theta}_{\mathcal{M}_T})}{\sum_{\boldsymbol{x} \in \mathcal{X}} |\boldsymbol{x}|}, \quad \text{s.t. } \boldsymbol{z} \in \{0,1\}^L
$$

其中 $\boldsymbol{z}_i=1$ 表示草稿阶段跳过第 $i$ 层，$f(\cdot)$ 是返回推理延迟的黑盒函数。Self-SD 默认“必须精细挑选跳层组合”，因此在推理前用高斯过程驱动的贝叶斯优化反复跑完整训练集。

但作者通过两个反直觉的实验观察，打破了这一固有认知：

**1. LLM 具备强大的层稀疏自加速潜力**
作者在 LLaMA-2-13B 上采用“均匀跳过一半中间层”的激进策略，并结合 Top-$k$（$k=10$）候选草稿进行验证。结果发现，相比只用 Top-1 贪心草稿，平均 Token 接受率提升了 $30\%$，超过 $90\%$ 的草稿 Token 被接受。即使没有任何针对性选层，均匀跳层也能带来平均 $1.22\times$ 的加速，而同一设置下 Self-SD 最高只有 $1.01\times$。

**2. 层稀疏性是高度任务特异的**
作者进一步测试了“跨任务迁移跳层配置”：把为故事生成（TinyStories）任务优化的跳层组合，直接套用到数学推理（GSM8K）任务上，加速比从 $1.47\times$ 暴跌至 $1.01\times$。每个任务都有自己最优的跳层集合，静态配置无法适应动态变化的真实数据流。

![Figure 2: 层稀疏性与任务特异性实验](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/preliminary.png)

> 图解：（a）均匀跳过半数层并配合 Top-$k$ 候选，即可稳定获得超过 $1.2\times$ 的加速；（b）“X LS”代表针对任务 X 优化的跳层配置，对角线上的本任务配置加速比最高，跨任务直接复用会导致显著的性能退化。

这两个发现直接指明了 Swift 的设计方向：**不需要离线训练数据来精选层，但必须在使用时根据当前上下文实时调整跳层组合**。那么，在线搜索会不会引入新的延迟开销？Swift 给出了一个精巧的工程解法。

## 三、核心方法：Swift 如何边推理边寻找最优跳层组合？

Swift 将整个推理过程划分为两个阶段：**基于上下文的跳层集合优化（Optimization）** 和 **置信度感知的推理加速（Acceleration）**。

![Figure 3: Swift 推理时间线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/timeline.png)

> 图解：针对每个输入实例，Swift 先用均匀跳层策略积累一段目标模型生成的上下文（Context Accumulation），随后进入交替的跳层优化阶段，直到触发早停条件；进入稳定加速阶段后，跳层组合固定，额外优化开销归零（$N$ 为单条实例的最大生成长度）。

### 3.1 基于上下文的跳层集合优化

在线优化的核心矛盾是“延迟-精度权衡”：搜索跳层组合不能拖慢正常推理，同时还要足够准。Swift 的做法是**每步只做一次草稿模型前向传播**，并用大模型自己刚生成的 Token 当“标准答案”。

**第一步：上下文积累（Context Accumulation）**
初始状态采用均匀跳层策略生成 Token。当目标模型生成的 Token 数量达到预设的上下文窗口长度 $\gamma$（实验中取 32）时，触发跳层优化。

**第二步：高效的跳层候选推荐（Efficient Layer Set Suggestion）**
Swift 没有全盘使用计算复杂的贝叶斯优化，而是采用“随机搜索 + 间隔贝叶斯优化”的组合拳。给定固定跳层比例 $r$，在候选空间 $\boldsymbol{l}=\binom{L}{rL}$ 中，每 $\beta$ 步（默认 $\beta=25$）才执行一次贝叶斯优化，其余步骤全部使用轻量的随机采样：

$$
\boldsymbol{z} = \left\{ \begin{array}{ll} \operatorname{Bayesian\_Optimization}(\boldsymbol{l}) & \text{if } o \bmod \beta = 0 \\ \operatorname{Random\_Search}(\boldsymbol{l}) & \text{otherwise} \end{array} \right.
$$

其中 $1 \le o \le S$ 为当前优化步数，$S$ 为最大优化步数（默认 1000）。

**第三步：并行候选评估（Parallel Candidate Evaluation）**
这是 Swift 最巧妙的设计。目标模型在之前的解码中已经生成了上下文 $\boldsymbol{y}=\{y_1,\dots,y_\gamma\}$，并且缓存了 KV Cache。Swift 让候选草稿模型 $\mathcal{M}_D$（即跳过 $\boldsymbol{z}$ 层的模型）复用目标模型的 KV Cache，一次性并行预测这 $\gamma$ 个位置：

$$
y'_i = \arg\max_y \log P(y \mid \boldsymbol{x}, \boldsymbol{y}_{<i}; \boldsymbol{\theta}_{\mathcal{M}_D}), \quad 1 \le i \le \gamma
$$

随后计算预测结果与真实上下文的精确匹配率，称为 `matchness` 分数：

$$
\texttt{matchness} = \frac{\sum_i \mathbb{I}(y_i = y'_i)}{\gamma}, \quad 1 \le i \le \gamma
$$

其中 $\mathbb{I}(\cdot)$ 为指示函数。这个分数直接反映了草稿模型预测未来 Token 的能力，并被送入高斯过程模型指导下一轮贝叶斯优化。一旦 `matchness` 超过 0.95，或者连续 300 步没有提升，优化阶段就提前结束。

![Figure 4: Swift 跳层集合优化流程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/swift.png)

> 图解：在优化阶段，Swift 在每次目标模型解码前插入一步优化：(a) 通过随机搜索与间隔贝叶斯优化提出跳层候选；(b) 复用目标模型的 KV Cache，并行预测历史上下文并计算 `matchness` 分数，选出当前最优的跳层组合用于加速当前步解码。

> **博主点评**：用“已经发生的历史”去验证“预测未来的能力”，既省去了额外的训练集前向推理，又天然贴合当前输入的数据分布。这是 Swift 能把优化开销压到极致的关键。

### 3.2 置信度感知的推理加速

进入加速阶段后，Swift 移除了优化步骤，按照“起草-验证（Draft-then-Verify）”范式解码。草稿模型 $\mathcal{M}_D$ 自回归地生成候选 Token：

$$
y'_j = \arg\max_y \log P(y \mid \boldsymbol{x}, \boldsymbol{y}, \boldsymbol{y}'_{<j}; \boldsymbol{\theta}_{\mathcal{M}_D}), \quad 1 \le j \le N_D
$$

其中 $N_D$ 为最大草稿长度（实验中设为 25），草稿过程同样复用目标模型的 KV Cache。

作者发现，草稿模型 Top-1 预测概率 $p_j = \max P(\cdot)$ 与草稿能否通过验证高度相关。为此，Swift 引入了两个置信度感知策略：

- **提前停止起草（Early-stopping Drafting）**：一旦某一步的置信度 $p_j$ 低于阈值 $\epsilon$，说明后续草稿大概率会被拒绝，立即终止起草，避免浪费算力。
- **动态验证（Dynamic Verification）**：根据置信度 $p_j$ 动态调整扩展的 Top-$k$ 候选数量：当 $p_j \in (0, 0.5]$ 时 $k=10$；$p_j \in (0.5, 0.8]$ 时 $k=5$；$p_j \in (0.8, 0.95]$ 时 $k=3$；$p_j \in (0.95, 1]$ 时 $k=1$。所有候选被线性化为一条序列，通过特制的因果注意力掩码（Causal Attention Mask）交给目标模型一次性并行验证。

![Figure 5: 置信度感知的推理过程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/confidence.png)

> 图解：（a）当草稿置信度 $p_j$ 跌破阈值 $\epsilon$ 时提前停止起草；（b）根据置信度高低选择不同规模的 Top-$k$ 分支，线性化后利用树状因果掩码由目标模型并行验证。

### 3.3 理论加速比公式与完整流程

在硬件无关的理论层面，我们可以用平均生成长度 $M$（目标模型单次前向传播平均产出的 Token 数）和 Token 接受率 $\alpha$（草稿 Token 被接受的概率）来估算加速比。设成本系数 $c = 1-r$（草稿模型单次前向耗时与目标模型的比值，$r$ 为跳层比例），则期望加速比为：

$$
\mathbb{E}(\text{Spd.}) = \frac{M}{(M-1)\times\frac{c}{\alpha}+1} = \frac{M\alpha}{(M-1)c+\alpha}
$$

可以看到，**更大的平均生成长度 $M$、更高的接受率 $\alpha$，以及更小的成本系数 $c$**，是获得高加速比的三大支柱。

为了便于复现，Swift 的完整单实例推理流程可以归纳为以下几步：

1. **初始化**：设置均匀跳层比例 $r$，初始化最优跳层向量 $\boldsymbol{z}^*$，令优化计数 $o \leftarrow 0$，无提升计数 $\epsilon \leftarrow 0$。
2. **阶段切换**：当已生成 Token 数小于上下文窗口 $\gamma$ 时，直接用当前草稿模型起草并验证；达到 $\gamma$ 后，每步解码前先执行跳层候选推荐与并行评估，更新 $\boldsymbol{z}^*$。
3. **置信度起草**：用 $\boldsymbol{z}^*$ 构建草稿模型，自回归采样候选 Token，若置信度低于 $\epsilon$ 则提前停止。
4. **动态验证**：按置信度生成 Top-$k$ 候选树，目标模型并行计算各位置分布，采用标准投机采样（Speculative Sampling）逐个接受或修正，直到遇到首个被拒绝的 Token。
5. **循环终止**：若全部草稿被接受，则从目标模型的下一个分布中额外采样一个 Token，继续下一轮循环。

方法细节已经清晰，那么在真实的大模型和任务上，这套免训练的方案到底能跑出怎样的成绩？

## 四、实验验证：无需训练，实测能快多少？

作者在 LLaMA-2 和 CodeLLaMA 系列上进行了主实验，覆盖摘要生成（CNN/DM）、数学推理（GSM8K）、故事生成（TinyStories）和代码生成（HumanEval）。实验硬件为 4 张 NVIDIA RTX A6000（40GB），Batch Size 为 1，采用投机采样策略，默认跳层比例为 $r=0.45$（13B 模型）和 $r=0.5$（34B/70B 模型）。

### 4.1 文本生成主实验

在文本生成任务上，Swift 对比了 Vanilla（标准自回归）、Parallel Decoding 和 Lookahead Decoding：

| 模型 | 方法 | CNN/DM $M$ / 加速比 | GSM8K $M$ / 加速比 | TinyStories $M$ / 加速比 | 解码速度 (tokens/s) | 总体加速比 |
| --- | --- | --- | --- | --- | --- | --- |
| LLaMA-2-13B | Vanilla | 1.00 / $1.00\times$ | 1.00 / $1.00\times$ | 1.00 / $1.00\times$ | 20.10 | $1.00\times$ |
| LLaMA-2-13B | Parallel | 1.04 / $0.95\times$ | 1.11 / $0.99\times$ | 1.06 / $0.97\times$ | 19.49 | $0.97\times$ |
| LLaMA-2-13B | Lookahead | 1.38 / $1.16\times$ | 1.50 / $1.29\times$ | 1.62 / $1.37\times$ | 25.46 | $1.27\times$ |
| LLaMA-2-13B | **Swift** | **4.34 / $1.37\times^\dagger$** | **3.13 / $1.31\times^\dagger$** | **8.21 / $1.53\times^\dagger$** | **28.26** | **$1.41\times$** |
| LLaMA-2-13B-Chat | Vanilla | 1.00 / $1.00\times$ | 1.00 / $1.00\times$ | 1.00 / $1.00\times$ | 19.96 | $1.00\times$ |
| LLaMA-2-13B-Chat | Parallel | 1.06 / $0.96\times$ | 1.08 / $0.97\times$ | 1.10 / $0.98\times$ | 19.26 | $0.97\times$ |
| LLaMA-2-13B-Chat | Lookahead | 1.35 / $1.15\times$ | 1.57 / $1.31\times$ | 1.66 / $1.40\times$ | 25.69 | $1.29\times$ |
| LLaMA-2-13B-Chat | **Swift** | **3.54 / $1.28\times$** | **2.95 / $1.25\times$** | **7.42 / $1.50\times^\dagger$** | **26.80** | **$1.34\times$** |
| LLaMA-2-70B | Vanilla | 1.00 / $1.00\times$ | 1.00 / $1.00\times$ | 1.00 / $1.00\times$ | 4.32 | $1.00\times$ |
| LLaMA-2-70B | Parallel | 1.05 / $0.95\times$ | 1.07 / $0.97\times$ | 1.05 / $0.96\times$ | 4.14 | $0.96\times$ |
| LLaMA-2-70B | Lookahead | 1.36 / $1.15\times$ | 1.54 / $1.30\times$ | 1.59 / $1.35\times$ | 5.45 | $1.26\times$ |
| LLaMA-2-70B | **Swift** | **3.85 / $1.43\times^\dagger$** | **2.99 / $1.39\times^\dagger$** | **6.17 / $1.62\times^\dagger$** | **6.41** | **$1.48\times$** |

注：$^\dagger$ 表示该设置下 Token 接受率 $\alpha > 0.98$。Parallel 和 Lookahead 的 $M$ 值与加速比为论文对应任务数值。

从结果中可以提炼出三个关键信息：

- **全面领先免训练基线**：Swift 总体加速比达到 $1.34\times\sim1.48\times$，比 Lookahead 高出约 $10\%\sim20\%$；而 Parallel Decoding 在多数情况下甚至不如原生解码快。
- **极高的行为一致性**：在 LLaMA-2 系列的贪心解码中，Swift 的 Token 接受率稳定在 $98\%\sim100\%$，平均每次目标模型前向能产出 5 个以上的 Token。
- **大模型红利更明显**：70B 模型的最优跳层比例（0.5）高于 13B（0.45），加速比也更高，说明模型越大，层冗余度越高。

论文附录进一步给出了各任务详细的接受率与理论期望加速比（FP16，贪心解码）：

| 模型 | 指标 | CNN/DM | GSM8K | TinyStories | 总体期望加速比 |
| --- | --- | --- | --- | --- | --- |
| LLaMA-2-13B | $M$ / $\alpha$ / $\mathbb{E}(\text{Spd.})$ | 4.34 / 0.99 / $1.52\times$ | 3.13 / 0.98 / $1.43\times$ | 8.21 / 1.00 / $1.65\times$ | $1.53\times$ |
| LLaMA-2-13B-Chat | $M$ / $\alpha$ / $\mathbb{E}(\text{Spd.})$ | 3.54 / 0.90 / $1.39\times$ | 2.95 / 0.92 / $1.36\times$ | 7.42 / 0.99 / $1.62\times$ | $1.46\times$ |
| LLaMA-2-70B | $M$ / $\alpha$ / $\mathbb{E}(\text{Spd.})$ | 3.85 / 0.99 / $1.58\times$ | 2.99 / 0.98 / $1.48\times$ | 6.17 / 0.99 / $1.71\times$ | $1.59\times$ |

> 数据解读：对比实际墙钟加速比与理论期望加速比，可以看到当前基于 HuggingFace Transformers 的原型实现仍有优化空间，意味着 Swift 在实际部署中还有进一步提升的潜力。

### 4.2 代码生成任务

在 HumanEval 代码生成基准上，Swift 同时测试了贪心解码（pass@1，温度 0）和随机采样（pass@10，温度 0.6，top_p 0.95）：

| 数据集 | 模型 | 方法 | 平均生成长度 $M$ | 接受率 $\alpha$ | 准确率 (Acc.) | 加速比 |
| --- | --- | --- | --- | --- | --- | --- |
| HumanEval (pass@1) | CodeLLaMA-13B | Vanilla | 1.00 | - | 0.311 | $1.00\times$ |
| HumanEval (pass@1) | CodeLLaMA-13B | **Swift** | **4.75** | **0.98** | **0.311** | **$1.40\times$** |
| HumanEval (pass@10) | CodeLLaMA-13B | Vanilla | 1.00 | - | 0.628 | $1.00\times$ |
| HumanEval (pass@10) | CodeLLaMA-13B | **Swift** | **3.55** | **0.93** | **0.628** | **$1.29\times$** |
| HumanEval (pass@1) | CodeLLaMA-34B | Vanilla | 1.00 | - | 0.372 | $1.00\times$ |
| HumanEval (pass@1) | CodeLLaMA-34B | **Swift** | **3.79** | **0.88** | **0.372** | **$1.46\times$** |
| HumanEval (pass@10) | CodeLLaMA-34B | Vanilla | 1.00 | - | 0.677 | $1.00\times$ |
| HumanEval (pass@10) | CodeLLaMA-34B | **Swift** | **2.79** | **0.90** | **0.683** | **$1.30\times$** |

可以看到，除了 CodeLLaMA-34B 的 pass@10 有 0.006 的细微随机波动外，Swift 的代码准确率与原生自回归解码完全一致，实证了投机采样对输出分布的无损保证。

### 4.3 横向对比：LayerSkip 与 Self-SD

既然 Swift 主打跳层，那它和需要训练/离线优化的 LayerSkip、Self-SD 相比如何？作者在 LLaMA-2-13B 的 CNN/DM 任务上做了直接对比：

| 方法 | 即插即用 | 保持原分布 | 跳层比 $r$ | 平均长度 $M$ | 接受率 $\alpha$ | 加速比 |
| --- | --- | --- | --- | --- | --- | --- |
| LayerSkip | 否 | 否 | 0.80 | 2.42 | 0.64 | $1.64\times$ |
| Self-SD | 否 | 是 | 0.43 | 4.02 | 0.85 | $1.29\times$ |
| Self-SD w/ dynamic ver. | 否 | 是 | 0.43 | 5.69 | 0.98 | $1.52\times$ |
| **Swift（本文）** | **是** | **是** | **0.45** | **5.82** | **0.98** | **$1.56\times$** |

| 方法 | 训练成本 | 优化延迟（LLaMA-2-13B） |
| --- | --- | --- |
| LayerSkip | 64 张 A100（80GB）训练 $50\times10^3$ 步 | - |
| Self-SD | 推理前执行 1000 次贝叶斯优化迭代 | 约 7.5 小时 |
| **Swift（本文）** | **无需训练** | **约 2 分钟（116 秒）** |

LayerSkip 虽然通过 $r=0.8$ 的激进跳层拿到了 $1.64\times$ 的加速，但它的接受率只有 0.64，且微调过程破坏了原模型的输出分布，可能带来可靠性风险。而 Swift 不仅完全免训练、保持原分布，还把优化时间从 7.5 小时压缩到了 116 秒，实现了约 **$200\times$** 的优化延迟缩减。

## 五、深度分析与消融实验

主实验证明了 Swift 的有效性，但它为什么能在极短的在线优化后达到这么高的接受率？这部分我们深入拆解它的开销、动态流适应能力以及各个模块的贡献。

### 5.1 推理过程与开销拆解

![Figure 6: Swift 推理加速曲线与延迟拆解](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/illustration.png)

> 图解：（左）第一个实例推理时，`matchness` 分数从 0.45 迅速攀升至 0.73，随后逐步提升至 0.98 触发优化早停；进入加速阶段后，实例加速比稳定在平均 $1.53\times$。（右）在 1000 条 CNN/DM 样本上的延迟拆解显示，跳层优化步骤仅占总推理延迟的 **0.8%**，草稿生成阶段占据了主要耗时，约 80% 的输出 Token 直接由轻量草稿模型产出。

这个拆解揭示了一个重要特性：**输入实例越多、生成长度越长，Swift 的整体加速效果越接近稳定阶段的最优值**。相比 Self-SD 在 CNN/DM 上 7.5 小时的离线准备，Swift 实现了近 $180\times$ 的端到端准备时间缩减。

### 5.2 动态数据流适应能力

真实业务中的输入请求往往是混合任务流。作者将 CNN/DM、GSM8K、Alpaca（指令遵循）、WMT14 DE-EN（翻译）和 Natural Questions（问答）各取 500 条样本，按任务顺序拼接成动态输入流进行测试。

![Figure 7: 动态输入数据流下的表现对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/data_stream.png)

> 图解：面对任务切换带来的领域偏移（Domain Shift），Self-SD 的平均 Token 接受率从 $92\%$ 跌至 $68\%$，加速比从 $1.33\times$ 退化到平均 $1.05\times$；而 Swift 凭借在线重优化能力，始终保持平均 $96\%$ 的接受率，稳定维持 $1.3\times\sim1.6\times$ 的加速。

### 5.3 与 Self-SD 的公平对比：为什么快 200 倍还能更准？

有人可能会问：Self-SD 效果好是不是因为离线搜索迭代多？作者在相近的优化时间预算下做了严格对齐实验：

![Figure 8: Swift 与 Self-SD 的优化延迟与加速比关系](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/comparison_selfsd.png)

> 图解：横轴为优化延迟，纵轴为加速比。Self-SD 在贝叶斯迭代少于 50 次（延迟低于 1474 秒）时几乎与均匀跳层无异；跑满 100 次迭代（2898 秒）才达到 $1.19\times$。而 Swift 仅用 116 秒就达到了 $1.56\times$。

| 方法 | 随机搜索步数 | 贝叶斯优化步数 | 优化延迟 (s) | 跳层比 $r$ | 平均长度 $M$ | 接受率 $\alpha$ | 加速比 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Self-SD | - | 5 | 155 | 0.50 | 1.80 | 0.57 | $0.97\times$ |
| Self-SD w/ dynamic ver. | - | 5 | 155 | 0.50 | 2.07 | 0.86 | $1.17\times$ |
| Self-SD$_c$ | - | 30 | 199 | 0.45 | 2.08 | 0.70 | $1.04\times$ |
| Self-SD$_c$ w/ dynamic ver. | - | 30 | 199 | 0.45 | 2.44 | 0.93 | $1.22\times$ |
| **Swift（本文）** | **552** | **23** | **116** | **0.45** | **5.82** | **0.98** | **$1.56\times$** |

注：Self-SD$_c$ 表示将每个迭代的评估开销缩减为单样本 8 Token 的优化版本。

在几乎相同的优化延迟下（116s vs. 155s），Swift 的加速比是原版 Self-SD 的 1.6 倍；即便给 Self-SD 加上同样的动态验证策略，Swift 依然高出约 $30\%$。核心原因有两点：一是 Self-SD 采用多样本级优化目标，每次迭代都要串行解码 8 条样本；二是高维贝叶斯优化的计算复杂度随迭代次数急剧膨胀，而 Swift 用随机搜索承担了大部分探索工作。

### 5.4 消融实验与上下文窗口

作者通过消融实验验证了 Swift 各个组件的必要性（LLaMA-2-13B，CNN/DM）：

| 方法 | 平均生成长度 $M$ | 接受率 $\alpha$ | 加速比 |
| --- | --- | --- | --- |
| Vanilla | 1.00 | - | $1.000\times$ |
| **Swift（完整版）** | **5.82** | **0.98** | **$1.560\times$** |
| 去掉提前停止起草（w/o early-stopping） | 11.16 | 0.43 | $0.896\times$ |
| 去掉动态验证（w/o dynamic ver.） | 4.39 | 0.90 | $1.342\times$ |
| 去掉在线优化（w/o optimization） | 2.15 | 0.90 | $1.224\times$ |

- **提前停止起草**最为关键：去掉它后，模型会盲目生成 25 个低质量草稿，接受率从 0.98 跌至 0.43（相对下降约 55%），加速比直接跌到 $0.896\times$（越加速越慢）。
- **在线优化**相比初始均匀跳层策略，将加速比从 $1.224\times$ 提升至 $1.560\times$，相对提升约 $34\%$。

同时，上下文窗口 $\gamma$ 的大小也直接影响优化效果与开销的平衡：

| 上下文窗口 $\gamma$ | 平均生成长度 $M$ | 接受率 $\alpha$ | 加速比 | 单步优化延迟 |
| --- | --- | --- | --- | --- |
| 16 | 3.91 | 0.95 | $1.341\times$ | 0.242ms |
| **32** | **5.82** | **0.98** | **$1.560\times$** | **0.244ms** |
| 64 | 5.56 | 0.99 | $1.552\times$ | 0.312ms |
| 128 | 5.61 | 0.98 | $1.550\times$ | 0.425ms |

窗口太小（$\gamma=16$）会让 `matchness` 计算充满随机噪声，导致选层不准；窗口太大（$\gamma=64/128$）则增加了单次评估的计算量。因此 **$\gamma=32$ 是性能与开销的最佳平衡点**。

### 5.5 更多模型骨干与扩展规律

除了 LLaMA 系列，Swift 还能无缝迁移到其他主流开源模型上，并展现出清晰的 Scaling Law：

![Figure 9: 灵活优化策略与模型规模扩展规律](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/scaling_tradeoff.png)

> 图解：（a）对于少量请求，可调小最大优化步数 $S$ 或增大贝叶斯间隔 $\beta$ 来降低初期开销；数据充足时可放宽搜索以追求极致加速。（b）随着模型参数量增大，最优跳层比例和整体加速比同步上升，表明更大模型具有更高的层稀疏性（如 175B 模型的潜力留待未来探索）。

![Figure 10: 不同 LLM 骨干模型及其指令微调版本的加速比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/backbones.png)

> 图解：在 Yi-34B（文本）和 DeepSeek-Coder-33B（代码）及其 Instruct/Chat 变体上，Swift 依然能带来 $26\%\sim54\%$ 的效率提升。

具体的骨干模型实验数据如下：

| 模型 | 数据集 | CNN/DM $M$ / $\alpha$ / 加速比 | GSM8K $M$ / $\alpha$ / 加速比 | TinyStories $M$ / $\alpha$ / 加速比 | 总体加速比 |
| --- | --- | --- | --- | --- | --- |
| Yi-34B | 文本生成 | 2.74 / 0.94 / $1.30\times$ | 2.65 / 0.97 / $1.28\times$ | 3.25 / 0.98 / $1.34\times$ | $1.31\times$ |
| Yi-34B-Chat | 文本生成 | 2.84 / 0.91 / $1.29\times$ | 2.77 / 0.89 / $1.27\times$ | 2.52 / 0.80 / $1.21\times$ | $1.26\times$ |

| 模型 | HumanEval 设置 | 平均长度 $M$ | 接受率 $\alpha$ | 加速比 |
| --- | --- | --- | --- | --- |
| DeepSeek-Coder-33B | pass@1 | 4.97 | 0.99 | $1.54\times$ |
| DeepSeek-Coder-33B | pass@10 | 3.16 | 0.91 | $1.36\times$ |
| DeepSeek-Coder-33B-Instruct | pass@1 | 3.80 | 0.88 | $1.39\times$ |
| DeepSeek-Coder-33B-Instruct | pass@10 | 3.74 | 0.83 | $1.31\times$ |

在更大规模的 LLaMA-70B 系列上（LLaMA-3-70B 的跳层比例自动调整为 $r=0.4$），Swift 同样保持了 $1.4\times\sim1.5\times$ 的稳定加速：

| 模型 | CNN/DM $M$ / $\alpha$ / 加速比 | GSM8K $M$ / $\alpha$ / 加速比 | TinyStories $M$ / $\alpha$ / 加速比 | 总体加速比 |
| --- | --- | --- | --- | --- |
| LLaMA-2-70B | 3.85 / 0.99 / $1.43\times$ | 2.99 / 0.98 / $1.39\times$ | 6.17 / 0.99 / $1.62\times$ | $1.48\times$ |
| LLaMA-2-70B-Chat | 3.43 / 0.85 / $1.31\times$ | 3.12 / 0.89 / $1.32\times$ | 5.45 / 0.95 / $1.53\times$ | $1.37\times$ |
| LLaMA-3-70B | 5.43 / 0.99 / $1.41\times$ | 4.11 / 0.99 / $1.37\times$ | 7.80 / 0.99 / $1.51\times$ | $1.43\times$ |
| LLaMA-3-70B-Instruct | 3.76 / 0.95 / $1.33\times$ | 3.92 / 0.93 / $1.31\times$ | 5.87 / 0.97 / $1.43\times$ | $1.36\times$ |

### 5.6 跳层配置可视化与生成案例

为了让读者直观感受“任务特异性”和“在线收敛过程”，作者将 13B 模型的层配置做了可视化：**灰色方块代表保留的层，红色方块代表跳过的 Attention 层，蓝色方块代表跳过的 MLP 层**。

首先看 Self-SD 在四个不同任务上离线优化出的最优跳层结构，可以发现它们的层分布模式截然不同：

![Figure 11: Self-SD 在 CNN/DM 任务上的跳层配置](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/self-sd-cnndm.png)

![Figure 12: Self-SD 在 GSM8K 任务上的跳层配置](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/self-sd-gsm8k.png)

![Figure 13: Self-SD 在 TinyStories 任务上的跳层配置](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/self-sd-tinystories.png)

![Figure 14: Self-SD 在 WMT16 任务上的跳层配置](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/self-sd-wmt16.png)

再看 Swift 在 LLaMA-2-13B 上随着在线优化步数推进，跳层集合是如何逐步收敛到最优配置的：

![Figure 15: 优化步数 0（初始均匀跳层）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/swift-step-0.png)

![Figure 16: 优化步数 64](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/swift-step-64.png)

![Figure 17: 优化步数 128](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/swift-step-128.png)

![Figure 18: 优化步数 512（已接近稳定最优配置）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/fig-logo.png-3ex-3ex-On-the-Fly-Self-Speculative-Decoding-for-LLM-Inference-Acceleration/fig/swift-step-512.png)

最后，我们从生成案例上直观看看 Swift 与 Lookahead 的草稿接受情况（下表为原文示例，加粗部分表示被目标模型接受的草稿 Token）：

| 任务 | 方法 | 生成文本（**加粗** 为接受的草稿 Token） |
| --- | --- | --- |
| CNN/DM 摘要 | Lookahead | A Canadian law student was greeted by a friendly note from a stranger when he returned to **his car after leaving** the head**lights on** all **day**. |
| CNN/DM 摘要 | **Swift** | **A** Canadian **law student** was **gre**et**ed** **by** **a** **friendly** **note** **from** **a** **stranger** **when** **he** **returned** **to his car** **after** **leaving** **the** **headlights** **on** **all day**. |
| HumanEval 代码 | Lookahead | for i in range(len(numbers) - **1**): **if** abs(**numbers**[**i**] - numbers**[i** + **1**]) <= threshold: return True ... |
| HumanEval 代码 | **Swift** | **for i** in **range(**len**numbers) - **1**): **if abs**(**numbers**[**i**] - **numbers[i** + **1****] <= **threshold:** **return** **True** **return** **False**... |

可以明显看到，Swift 被接受的草稿 Token 分布更密集、更均匀，这正是其高平均生成长度 $M$ 的直观来源。

## 六、总结与展望

Swift 为免训练的大模型推理加速提供了一条极具实用价值的新思路。回顾全文，核心要点如下：

- **首次实现即插即用的跳层投机解码**：直接利用目标 LLM 的中间层稀疏性构建草稿模型，无需辅助参数、无需微调，也不改变原模型的输出分布。
- **在线自适应选层**：通过“随机搜索 + 间隔贝叶斯优化”，以 LLM 已生成的上下文作为验证标准，单步优化延迟仅占总耗时的 $0.8\%$，比离线贝叶斯优化快约 $200\times$。
- **置信度感知加速**：结合提前停止起草与动态 Top-$k$ 验证，避免了无效草稿的计算浪费，在 LLaMA-2 系列上取得了 $98\%\sim100\%$ 的 Token 接受率。
- **广泛适用且稳定**：在文本、代码、数学及多任务动态数据流上均实现 $1.3\times\sim1.6\times$ 无损加速，且模型越大，跳层加速潜力越明显。

> **局限与展望**：Swift 目前的加速比（$1.3\times\sim1.6\times$）与需要重度训练的 Eagle 等方法仍有差距，且原型实现与理论加速比之间尚存工程优化空间。由于 Swift 与 Jacobi 类方法（如 Lookahead）在机制上完全正交，未来探索将层跳过与 Jacobi 解码、以及面向 175B 级超大模型的硬件级内核优化相结合，是值得期待的方向。

> 本文参考自 [Swift: On-the-Fly Self-Speculative Decoding for LLM Inference Acceleration](https://arxiv.org/abs/2410.06916)