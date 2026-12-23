# Wavefront：低秩草稿并行精炼，提升投机解码吞吐

Wavefront 解决的是并行草稿模型中的两个矛盾：块内 token 缺少因果依赖，以及每次草稿都要读取昂贵的完整 lm_head。这个问题直接决定投机解码能否同时获得高接受长度和低草稿延迟。它的核心思路是“缩小 base、强化 correction head”：用低秩 base 生成种子，再让能读取整个块内前缀的 causal head 做固定轮次的并行 Jacobi 精炼。在 Qwen3-8B 上，Wavefront 的 DeepSpec 平均吞吐相比 xPress、DSpark 和 DFlash 分别提高 **2.6%、10.7% 和 23.6%**；在 Qwen3.8-27B 上，相比 xPress、DSpark 和 DFlash2 分别提高 **5.0%、10.6% 和 7.6%**，优势还延续到了长上下文和并发 32 的服务场景。

## 为什么并行草稿仍然不够快？

### 投机解码的收益由什么决定？

投机解码让一个便宜的 drafter 先提出多个未来 token，再由昂贵的 target model 一次验证。target 接受最长的有效前缀，补上一个自己的 token，然后从已验证序列继续生成。

设一轮草稿耗时为 $T_{\text{draft}}$，验证耗时为 $T_{\text{verify}}$，平均每次验证产出的 token 数为接受长度 AL（Acceptance Length），则单 token 延迟为：

$$
L = \frac{T_{\text{draft}} + T_{\text{verify}}}{\mathrm{AL}}
$$

因此，drafter 有两条加速路径：提高 AL，或者降低 $T_{\text{draft}}$。问题在于，两者经常互相冲突——更复杂的草稿可以提高接受率，却也可能让草稿阶段本身变慢。

EAGLE 一类自回归 drafter 每提出一个 token 都要运行一次，草稿长度越大，$T_{\text{draft}}$ 越高。DFlash 和 P-EAGLE 等并行 block drafter 则在一次前向中预测全部 $K$ 个位置，也就是 $K$ 个 slot，消除了这条串行循环。

但并行也带来了信息缺口。记第 $k$ 个 slot 的草稿 token 为 $x_k$，最后一个已验证 token 为锚点 $x_0$，则 $x_{<k}=(x_0,\ldots,x_{k-1})$ 是 slot $k$ 的块内草稿前缀。普通并行 drafter 能看到上下文和锚点，却看不到 $x_1,\ldots,x_{k-1}$。每个位置因而只是一个独立的边际预测：单个 token 看起来合理，拼成序列后却可能很快被 target 拒绝。

这些位置的基础词表 logits 记为 $U_k\in\mathbb{R}^{V}$，其中 $V$ 是词表大小。它们通常通过 target 的完整 lm_head 读出，论文把这个读出模块称为 **base**。

### DSpark：用 Markov head 补回一跳依赖

DSpark 保留 DFlash backbone，再增加一个由前一个草稿 token 索引的低秩修正项：

$$
\ell_k = U_k + W_2W_1[x_{k-1}]
$$

这里，$W_1\in\mathbb{R}^{V\times r}$ 是 token-code 表，$W_1[x]$ 表示 token $x$ 对应的行；$W_2\in\mathbb{R}^{V\times r}$ 是词表读出矩阵，$r=256$。由于修正只依赖 $x_{k-1}$，它构成块上的一阶 Markov 模型。

解码必须从左到右进行：先采样 $x_k$，查询它的 token code，再修正 slot $k+1$。好处是每个 slot 都有完整的修正后 softmax 分布，因此仍能使用无损验证；代价则是重新引入 $K$ 步串行依赖。

### Jacobi 迭代：把因果链改成并行不动点求解

对于 $x_k=f_k(x_{<k})$ 且 $x_0$ 固定的因果链，可以从种子 $x^{(0)}$ 出发，同时更新所有 slot：

$$
x_k^{(t+1)} = f_k\left(x_{<k}^{(t)}\right), \qquad k=1,\ldots,K
$$

这就是 Jacobi decoding。严格因果性保证 slot $k$ 最多经过 $k$ 轮后不再变化，因此 $K$ 轮一定足以得到与串行贪心解码相同的结果。

不过，“最多 $K$ 轮保证正确”不等于“几轮就足够快”。如果 head 只读取前一个 token，一轮修正只能向后传播一个位置，并行更新的实际收益会受到很大限制。

![Jacobi 迭代中不同 head 的信息传播方式](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2611.31638/figures/fig_jacobi_xin_1030_v3.png)

> 图解：图中以 $K=5$ 展示三种解码方式。(a) Markov head 串行解码，每步只确定一个 slot；(b) Markov head 做 Jacobi 迭代时，slot $k$ 只读取 $k-1$，修正每轮只能前进一格；(c) chain-aware head 能读取块内全部更早 slot，一轮就能把修正传播到多个后继位置。各行表示迭代轮次，青色表示已经稳定，白色表示暂定结果，灰色是固定锚点 $x_0$，橙色标出第 1 轮中 slot 5 所读取的信息。

理解了这条技术链路后，下一个问题就很自然了：既然完整 lm_head 这么贵，它到底贡献了多少最终预测？

## 诊断：草稿容量究竟花在了哪里？

作者先测量 DSpark。实验使用 Qwen3-8B、块长 15 的 DFlash backbone，以及按 DSpark 配方训练的 Markov head。结论不是“base 很重要、head 只做微调”，而是恰好相反：**轻量 head 经常改写昂贵的 base。**

### 大部分 slot 的最终 token 由 correction head 改写

在 Qwen3-8B 上，target 的冻结 lm_head 是一个 $4096\times V$ 投影，bf16 权重约 1.2 GB；Markov head 的两张 $V\times256$ 表则各约 78 MB。如果完整读出只是提供一个经常被重写的种子，这种容量分配就值得重新审视。

定义两个事件：

- $C$：head 输出的 token 与 base 的 argmax 不同，即发生 override。
- $A$：该 slot 被 target 接受。

下表在贪心解码、$K=15$ 下统计 override 及其通过验证的情况。除 $P_1(A\mid C)$ 只统计第一个 slot 外，其余比例都汇总全部 15 个 slot。

| 数据集 | $P(C)$：override 比例 | $P(C\mid A)$：已接受 token 中来自 override 的比例 | $P_1(A\mid C)$：首 slot override 被接受的比例 | $P(C\mid p^{\mathrm{base}}\geq0.9)$：高置信 base 仍被改写的比例 |
|---|---:|---:|---:|---:|
| GSM8K | 61% | 48% | 87% | 36% |
| HumanEval | 64% | 45% | 83% | 31% |

在 GSM8K 和 HumanEval 上，Markov head 分别改写 **61% 和 64%** 的 base argmax；所有被接受 token 中，有 **45%–48%** 来自这些被改写的 slot。首 slot 的 override 有 **83%–87%** 被接受，说明这些修改通常不是噪声。

更值得注意的是，即使 base 对 top-1 token 的概率已经达到 90% 以上，head 仍会改写其中 **31%–36%** 的预测。override 比例还随块内深度上升：首 slot 只有 34%–36%，最深 slot 已达到 77%–80%。

![DSpark 的 override 比例与预测置信度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2611.31638/figures/fig_flip_xin_1030.png)

> 图解：(a) 横轴是块内 slot 深度，纵轴是 override 比例 $P(C)$，越靠后的位置越容易被 Markov head 改写。(b) 横轴仍是 slot，纵轴是 base 与修正后分布的平均 top-1 概率；实线为 GSM8K，虚线为 HumanEval。base 因看不到块内前缀而随深度失去置信度，修正后的分布在各位置都保持更高置信度。实验使用最终 checkpoint、贪心解码和 $K=15$。

这组结果给出 Wavefront 的第一条设计依据：完整 lm_head 的主要作用是为 refinement 提供种子，真正决定最终草稿的往往是小得多的 correction head。

### 只看前一个 token，会让并行精炼收敛很慢

把 Markov head 直接放进 Jacobi 迭代，正确性没有问题，但传播效率很低。slot $k$ 的修正要等到下一轮才能影响 $k+1$，所以串行循环只是换成了多轮并行更新，并没有立即消除长依赖链。

在 GSM8K 上，Markov head 第 1 轮的 AL 只有 4.11，第 10 轮达到 9.11，直到第 15 轮才追平串行解码的 9.46。平均需要 10.7 轮才能让整个块停止变化，只有 9% 的块能在 5 轮内稳定。

Wavefront 的 chain-aware head 则让每个 slot 通过小型 causal attention 读取整个块内前缀的紧凑编码。注意，这里的 attention 只作用于当前草稿块的 slot，不读取完整 prompt 的 KV cache，因此单轮成本不随上下文长度增长。一个位置的修正可以在下一轮影响所有后继位置。

| Head | 数据集 | 稳定所需平均轮数 | 中位数 | 5 轮内稳定 | 10 轮内稳定 |
|---|---|---:|---:|---:|---:|
| Markov | GSM8K | 10.7 | 11 | 9% | 42% |
| Chain-aware | GSM8K | 5.7 | 6 | 49% | 80% |
| Markov | HumanEval | 11.2 | 12 | 8% | 35% |
| Chain-aware | HumanEval | 7.0 | 8 | 38% | 72% |

在 GSM8K 上，chain-aware head 第 1 轮就达到收敛 AL 的 90%，即 8.85/9.81；第 5 轮达到 97%。平均 5.7 轮稳定，49% 的块在 5 轮内稳定。

它不仅收敛更快，不动点处的草稿质量也更好：15 轮后，GSM8K 的 AL 为 9.81，对比 Markov 的 9.46；HumanEval 为 7.97，对比 7.68，分别多接受 0.35 和 0.29 个 token。

![不同 head 的 Jacobi 收敛速度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2611.31638/figures/fig_convergence_xin_1030.png)

> 图解：实验采用 $K=15$ 和贪心解码。(a) 横轴为精炼轮数 $P$，纵轴为接受长度 AL，用来比较增加迭代后草稿质量的增长；(b) 横轴为 slot，纵轴是该位置 token 最后一次变化时的平均轮数。chain-aware head 在更少轮数内接近收敛，而后部 slot 也能更早稳定。

### 低秩 base 已能提供同等质量的种子

“强化 head”之外，还要验证“缩小 base”是否会损害起点。作者训练了三个只在 base 上不同的 drafter：完整 lm_head、rank-512 低秩 base、rank-256 低秩 base。

下表给出 refinement 之前，base top-1 与 target token 一致的比例。数值采用小数形式，例如 0.963 即 96.3%。

| 数据集 | Base | $k=1$ | $k=5$ | $k=10$ | $k=15$ | 平均 |
|---|---|---:|---:|---:|---:|---:|
| GSM8K | Full rank | 0.963 | 0.810 | 0.643 | 0.483 | 0.714 |
| GSM8K | Rank 512 | 0.962 | 0.809 | 0.638 | 0.475 | 0.710 |
| GSM8K | Rank 256 | 0.962 | 0.811 | 0.644 | 0.488 | 0.715 |
| HumanEval | Full rank | 0.947 | 0.739 | 0.530 | 0.354 | 0.625 |
| HumanEval | Rank 512 | 0.945 | 0.736 | 0.526 | 0.343 | 0.620 |
| HumanEval | Rank 256 | 0.945 | 0.736 | 0.532 | 0.355 | 0.625 |
| MT-Bench | Full rank | 0.845 | 0.471 | 0.279 | 0.177 | 0.398 |
| MT-Bench | Rank 512 | 0.841 | 0.474 | 0.278 | 0.173 | 0.396 |
| MT-Bench | Rank 256 | 0.834 | 0.469 | 0.279 | 0.174 | 0.395 |

在 GSM8K 上，三种 base 在首 slot 的一致率为 96.2%–96.3%，到 slot 15 仍为 47.5%–48.8%。三个数据集所有已报告 slot 的差异都不超过 1.3 个百分点。

这说明完整词表读出并不是获得好种子的必要条件。至此，Wavefront 的两块拼图都已经有了实验依据：**低秩 base 负责初始化，更强的 chain-aware head 负责主要建模。**

## Wavefront 如何工作？

Wavefront 保留并行 block drafter 的 backbone，只重新分配 base 与 correction head 的容量。一次 draft step 中，backbone 和低秩 base 只运行一次；随后 chain-aware head 读取上一轮完整块状态，执行 $P$ 轮并行精炼。

![Wavefront 的整体架构与单轮精炼](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2611.31638/figures/fig_arch_xin_1030.png)

> 图解：(a) 一次 draft step 先由 backbone 和低秩 base 产生 $U_k$ 与种子 $x^{(0)}$，之后 chain-aware head 运行 $P$ 轮，每轮读取上一轮的完整块 $x^{(t)}$。(b) 对 slot $k$，模型把前驱 token code 与归一化低秩特征 $z_k$ 拼接，经 causal attention 混合更早 slot 的信息，再投影为对 base logits 的修正。青色表示 Wavefront 新学习的权重。

### 低秩 base：只负责给出好的起点

输入采用 DSpark 的 anchor-first 块 $[x_0,m_1,\ldots,m_K]$，其中 $x_0$ 是已验证锚点，$m_k$ 是标记第 $k$ 个 slot 的 mask token。backbone 为 slot $k$ 输出隐藏状态 $h_k\in\mathbb{R}^{d}$。

Wavefront 不再直接施加完整的 $d\times V$ lm_head，而是先做低秩投影，再读出词表 logits：

$$
q_k = W_z h_k, \qquad U_k = W_{\mathrm{base}}q_k
$$

其中 $W_z\in\mathbb{R}^{b\times d}$，$W_{\mathrm{base}}\in\mathbb{R}^{V\times b}$，且 $b\ll d$。读出需要访问的权重从 $V\times d$ 降为 $V\times b$，读取量缩减为原来的 $b/d$，即减少 $d/b$ 倍。

同一个 $q_k$ 还会被 chain-aware head 复用，所以投影只计算一次。这里的目标不是让 $U_k$ 独立成为最强语言模型分布，而是让它为 refinement 提供信息充分的初始化。

在 Qwen3-8B 的 rank-512 设置下，base readout 读取约 156 MB 权重，而完整 lm_head 约为 1.2 GB。这个设计的聪明之处在于，它没有机械地裁掉修正模块，而是先测量谁真正决定输出，再把预算转移过去。

### Chain-aware head：让每轮修正看见完整前缀

令第 $t$ 轮后的块为：

$$
x^{(t)}=\left(x_0^{(t)},x_1^{(t)},\ldots,x_K^{(t)}\right)
$$

首先用低秩 base 的 argmax 初始化所有 slot，并在所有轮次中固定已验证锚点：

$$
x_k^{(0)} = \arg\max_v U_k(v), \qquad x_0^{(t)}=x_0
$$

第 $t+1$ 轮读取 $x^{(t)}$ 并写出 $x^{(t+1)}$，所以第一轮读取种子，最终草稿为 $x^{(P)}$。slot $k$ 接收当前块中前驱 token 的编码：

$$
c_k^{(t)} = W_1\left[x_{k-1}^{(t)}\right]\in\mathbb{R}^{r}
$$

$W_1\in\mathbb{R}^{V\times r}$ 与后面的读出矩阵 $W_2\in\mathbb{R}^{V\times r}$ 虽然沿用 DSpark 的记号和 $r=256$ 的形状，但它们是 Wavefront 自己训练的 head 参数。

令 $z_k=\mathrm{RMSNorm}(q_k)$，该特征在各轮之间保持不变。一轮 head 计算如下：

$$
u_k^{(t)} = \mathrm{SiLU}\left(W_{\mathrm{in}}\left[c_k^{(t)};z_k\right]\right)
$$

$$
u_k^{(t)} \leftarrow u_k^{(t)} + \mathrm{Attn}_{<k}\left(\mathrm{RMSNorm}\left(u^{(t)}\right)\right)_k
$$

$$
u_k^{(t)} \leftarrow u_k^{(t)} + \mathrm{MLP}\left(\mathrm{RMSNorm}\left(u_k^{(t)}\right)\right)
$$

$$
\ell_k^{(t)} = U_k + W_2\,\mathrm{RMSNorm}\left(u_k^{(t)}\right)
$$

最后，所有位置同时更新：

$$
x_k^{(t+1)} = \arg\max_v \ell_k^{(t)}(v)
$$

$\mathrm{Attn}_{<k}$ 是严格因果的多头 attention，只作用于 $K$ 个块内 slot 的 $r$ 维 latent。它既不会读取未来位置，也不会访问完整上下文的 KV cache。head 的主要参数仍来自 $W_1$ 和 $W_2$ 两张词表表，attention 与 MLP 增加的参数和计算相对较少。

与 Markov head 只观察 $x_{k-1}^{(t)}$ 不同，这里的修正可以依赖 $x_{<k}^{(t)}$。真正改变的是 **依赖图**：更完整的前缀信息提高收敛后的质量，一对多的信息传播则让并行迭代真正有效。

### Base-anchor loss：防止强 head 把 base“养废”

如果只监督修正后的 logits，强 head 可以承担几乎全部预测任务，让低秩 base 退化成很差的初始化。Wavefront 因而在 DSpark 的训练目标上增加一项 base anchor。

对 slot $k$ 的任意 logits $s$，DSpark 的损失为：

$$
\mathcal{L}(s)=0.1\,\mathrm{CE}\left(\mathrm{softmax}(s),y_k\right)+0.9\left\|\mathrm{softmax}(s)-p_k\right\|_1
$$

其中 $y_k$ 是 target token，$p_k$ 是 target 分布。Wavefront 同时对修正后 logits $\ell_k$ 和 base logits $U_k$ 施加这个损失：

$$
\mathcal{L}_{\text{total}}=\sum_{k=1}^{K}e^{-(k-1)/4}\left[\underbrace{\mathcal{L}(\ell_k)}_{\text{corrected loss}}+\alpha\underbrace{\mathcal{L}(U_k)}_{\text{base anchor}}\right]
$$

$\alpha$ 在训练过程中从 1.0 线性退火到 0.3：前期让 base 尽快学会独立预测，后期仍保留足够约束，使它持续提供好种子。位置权重 $e^{-(k-1)/4}$ 更重视靠前的 slot，因为只有前面所有位置都正确，后面的 token 才可能被接受。

### 推理：固定轮数让整个草稿步骤进入一张 CUDA Graph

推理时，backbone 特征和 base logits 每个块只计算一次，之后复用于全部 $P$ 轮。严格因果性保证 $K$ 轮内必然稳定，而完整前缀条件让多数块几轮就能稳定，因此实际使用 $P<K$。

贪心解码时，每轮取修正分布的 argmax，验证等价于精确贪心匹配。采样时，每个草稿 token 从对应 slot 的修正分布中抽取，验证使用该 token 实际采样时的分布，因此标准 rejection sampling 仍保持无损。

$P$ 固定，而不是根据是否收敛动态停止，可以避免数据依赖控制流和 host synchronization。整个 draft step——包括 backbone、共享投影、低秩读出和全部精炼轮次——可以按 batch bucket 捕获为一张 CUDA Graph。

## 实验是怎样设计的？

### 模型、训练数据与超参数

作者为 Qwen3-8B 和 Qwen3.8-27B 分别训练 Wavefront。训练 prompt 来自 Open-PerfectBlend、UltraChat，以及 Magicoder 和 OpenCodeInstruct 各 25K 条代码指令；每个 target 自己重新生成回答。

块长沿用已发布 drafter：Qwen3-8B 为 15 个草稿 token，Qwen3.8-27B 为 7 个。同一个 checkpoint 可以服务不超过块长的任意 speculation length。

两种 target 都从头训练五层 DFlash backbone，训练 10 个 epoch，global batch size 为 512，学习率为 $6\times10^{-4}$，采用 cosine decay 和 4% warmup。两者的差异主要是：

- Qwen3-8B 读取 target 层 $\{1,9,17,25,33\}$，base rank $b=512$。
- Qwen3.8-27B 读取层 $\{5,19,33,47,61\}$，base rank $b=1024$。
- 两者的 chain-aware head 都使用 $r=256$、8 个宽度为 64 的 attention head、slot-position RoPE，以及 $P=5$ 轮精炼。

### 对比方法与受控消融

主要基线包括：

- **DFlash / DFlash2**：DFlash 从 target 隐藏状态并行起草一个块；DFlash2 增加 two-tap dynamic convolution，并用低秩 pairwise scorer 从每个 slot 的 top-16 候选中选择路径。Qwen3-8B 没有官方 DFlash2，因此表中 Red Hat 训练的 7-token 版本仅供参考；Qwen3.8-27B 使用官方版本。
- **DSpark**：用串行 previous-token Markov head 修正 DFlash 块，两个 target 都使用公开 checkpoint。
- **xPress**：使用按位置学习的 causal mixer，进行约 6 轮并行精炼。Qwen3-8B 使用官方版本；Qwen3.8-27B 没有官方发布，作者按官方配方在 DFlash2 drafter 上训练。

所有 drafter 都关闭 adaptive verification，以单独比较草稿能力。Domino 没有纳入，因为它的 GRU correction 与 DSpark 一样沿块串行执行。

受控消融在 Qwen3-8B 上统一 DFlash backbone、训练数据和训练日程，只改变 head 或 base。这里的 DSpark 是在同一 backbone 上重新训练的 Markov head；full-rank 则保留 Wavefront 的 chain-aware head，只把低秩 base 换回完整 lm_head。

### 数据集与测量协议

DeepSpec 评测包含四个领域共 12 个数据集：

- 数学：GSM8K、MATH-500、AIME 2024/2025。
- 代码：HumanEval、MBPP、LBPP、LiveCodeBench。
- 对话：MT-Bench、Alpaca、Arena-Hard v2。
- Agent：SWE-bench。

长上下文使用 SPEED-Bench throughput split，覆盖 code & sorting 低熵任务和 books & writing 高熵任务，输入长度为 2K、8K、16K 和 32K token。

所有方法在合并了 xPress 的 vLLM v0.32 nightly 上运行，采用贪心解码 $T=0$。Qwen3-8B 关闭 thinking，主表并发 1 使用一张 H200，其余实验使用一张 H100；Qwen3.8-27B 开启 thinking，使用两张 H100，tensor parallelism 为 2。每组比较内部硬件一致，加速比以同硬件上无 drafter 的自回归解码 AR 为基准。

指标包括：

- **AL**：$1+\text{accepted tokens}/\text{steps}$。
- **TPS**：所有并发请求合计每秒生成的 token 数。
- **Speedup**：相对同硬件 AR 的吞吐加速比。

## 实验结果：吞吐提升来自哪里？

### 单并发主结果：20 个设置中有 19 个吞吐最高

下面保留主表的全部数据。单元格“AL / 加速比”的第二项为相对 AR 的倍数；“TPS 增益”均指 Wavefront 相对对应基线的吞吐提升。Qwen3-8B 使用 speculation length 15，Wavefront 为 rank 512、$P=5$；Qwen3.8-27B 使用 speculation length 7，Wavefront 为 rank 1024、$P=5$。带 † 的 DFlash2 是 Red Hat 训练的 7-token 参考版本。

**Qwen3-8B，并发 1，H200：**

| 数据集 | AR TPS | DFlash AL / 加速 | DFlash2† AL / 加速 | DSpark AL / 加速 | xPress AL / 加速 | Wavefront AL / 加速 | 对 xPress TPS 增益 | 对 DSpark TPS 增益 | 对 DFlash TPS 增益 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 194 | 6.2 / 4.87× | 5.9 / 4.46× | 9.6 / 6.71× | 9.9 / 7.25× | 9.6 / **7.42×** | 2.3% | 10.5% | 52.3% |
| MATH-500 | 194 | 7.8 / 6.19× | 5.8 / 4.47× | 9.3 / 6.78× | 9.7 / 7.31× | 9.3 / **7.45×** | 1.9% | 9.8% | 20.4% |
| AIME 2024 | 194 | 7.4 / 5.92× | 5.5 / 4.26× | 8.3 / 6.06× | 8.6 / 6.58× | 8.2 / **6.62×** | 0.7% | 9.4% | 11.9% |
| AIME 2025 | 194 | 6.9 / 5.51× | 5.2 / 4.04× | 7.9 / 5.76× | 8.1 / 6.19× | 7.8 / **6.36×** | 2.7% | 10.5% | 15.4% |
| HumanEval | 194 | 6.4 / 5.02× | 4.9 / 3.80× | 7.7 / 5.56× | 8.0 / 6.01× | 7.8 / **6.21×** | 3.3% | 11.7% | 23.6% |
| MBPP | 195 | 5.7 / 4.45× | 4.5 / 3.44× | 6.9 / 4.95× | 7.1 / 5.31× | 6.9 / **5.43×** | 2.2% | 9.6% | 22.1% |
| LBPP | 195 | 5.2 / 4.15× | 4.5 / 3.44× | 6.2 / 4.53× | 6.5 / 4.93× | 6.4 / **5.16×** | 4.8% | 13.9% | 24.5% |
| LiveCodeBench | 192 | 7.0 / 5.29× | 5.0 / 3.74× | 7.8 / 5.39× | 8.0 / 5.76× | 8.0 / **6.11×** | 6.1% | 13.4% | 15.5% |
| MT-Bench | 195 | 3.2 / 2.57× | 3.4 / 2.59× | 4.2 / 3.08× | 4.3 / 3.31× | 4.2 / **3.37×** | 1.9% | 9.5% | 31.1% |
| Alpaca | 195 | 2.9 / 2.31× | 3.2 / 2.44× | 4.0 / 2.88× | 4.1 / 3.10× | 4.0 / **3.21×** | 3.3% | 11.2% | 38.9% |
| Arena-Hard v2 | 193 | 3.5 / 2.73× | 3.6 / 2.75× | 4.1 / 2.95× | 4.2 / **3.20×** | 3.9 / 3.15× | -1.8% | 6.8% | 15.4% |
| SWE-bench | 193 | 3.6 / 2.89× | 3.5 / 2.76× | 4.4 / 3.24× | 4.6 / 3.52× | 4.5 / **3.61×** | 2.5% | 11.2% | 25.0% |
| **DeepSpec 平均** | **191** | **5.5 / 4.32×** | **4.6 / 3.52×** | **6.7 / 4.82×** | **6.9 / 5.21×** | **6.7 / 5.34×** | **2.6%** | **10.7%** | **23.6%** |
| Code & sorting 2K | 190 | 4.2 / 3.19× | 4.0 / 2.94× | 5.1 / 3.50× | 5.1 / 3.71× | 5.0 / **3.82×** | 3.0% | 9.2% | 19.6% |
| Code & sorting 8K | 176 | 2.2 / 1.66× | 2.6 / 1.89× | 2.7 / 1.89× | 2.7 / 1.95× | 3.1 / **2.30×** | 17.4% | 21.3% | 38.4% |
| Code & sorting 16K | 159 | 1.7 / 1.29× | 2.4 / 1.70× | 2.0 / 1.42× | 2.0 / 1.44× | 2.1 / **1.58×** | 9.6% | 11.6% | 22.4% |
| Code & sorting 32K | 136 | 1.6 / 1.21× | 2.6 / 1.74× | 2.0 / 1.41× | 2.0 / 1.47× | 2.1 / **1.56×** | 6.0% | 10.4% | 28.5% |
| Books & writing 2K | 191 | 2.3 / 1.82× | 2.5 / 1.89× | 2.7 / 1.97× | 2.8 / 2.12× | 2.9 / **2.29×** | 8.1% | 16.2% | 26.2% |
| Books & writing 8K | 177 | 2.7 / 2.06× | 3.0 / 2.21× | 3.2 / 2.28× | 3.3 / 2.38× | 3.5 / **2.62×** | 10.0% | 14.9% | 27.1% |
| Books & writing 16K | 161 | 2.0 / 1.52× | 2.6 / 1.91× | 2.5 / 1.78× | 2.5 / 1.82× | 2.9 / **2.14×** | 17.4% | 19.9% | 40.4% |
| Books & writing 32K | 131 | 1.6 / 1.27× | 2.9 / 1.87× | 2.5 / 1.63× | 2.4 / 1.65× | 2.8 / **1.86×** | 13.0% | 14.0% | 47.0% |
| **SPEED-Bench 平均** | **165** | **2.3 / 1.75×** | **2.8 / 2.02×** | **2.8 / 1.99×** | **2.9 / 2.07×** | **3.0 / 2.27×** | **9.6%** | **14.3%** | **28.9%** |

**Qwen3.8-27B，并发 1，双 H100：**

| 数据集 | AR TPS | DFlash2 AL / 加速 | DSpark AL / 加速 | xPress AL / 加速 | Wavefront AL / 加速 | 对 xPress TPS 增益 | 对 DSpark TPS 增益 | 对 DFlash2 TPS 增益 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 84 | 5.0 / 3.69× | 5.1 / 3.70× | 5.3 / 3.95× | 5.4 / **4.10×** | 3.8% | 10.8% | 11.1% |
| MATH-500 | 85 | 4.7 / 3.53× | 4.6 / 3.49× | 4.8 / 3.63× | 4.9 / **3.83×** | 5.5% | 9.7% | 8.5% |
| AIME 2024 | 85 | 4.4 / 3.28× | 4.3 / 3.27× | 4.4 / 3.30× | 4.5 / **3.50×** | 6.1% | 7.0% | 6.7% |
| AIME 2025 | 86 | 4.3 / 3.25× | 4.3 / 3.26× | 4.4 / 3.38× | 4.5 / **3.50×** | 3.6% | 7.4% | 7.7% |
| HumanEval | 85 | 4.5 / 3.37× | 4.3 / 3.26× | 4.6 / 3.49× | 4.7 / **3.68×** | 5.4% | 12.9% | 9.2% |
| MBPP | 87 | 4.5 / 3.29× | 4.2 / 3.17× | 4.4 / 3.22× | 4.5 / **3.42×** | 6.2% | 7.9% | 4.0% |
| LBPP | 85 | 3.8 / 2.83× | 3.6 / 2.75× | 3.8 / 2.94× | 3.9 / **3.03×** | 3.1% | 10.2% | 7.1% |
| LiveCodeBench | 86 | 3.5 / 2.64× | 3.5 / 2.63× | 3.5 / 2.69× | 3.6 / **2.82×** | 4.8% | 7.2% | 6.8% |
| MT-Bench | 85 | 3.8 / 2.87× | 3.6 / 2.70× | 3.8 / 2.90× | 4.0 / **3.10×** | 6.9% | 14.8% | 8.0% |
| Alpaca | 84 | 3.7 / 2.75× | 3.5 / 2.55× | 3.8 / 2.85× | 4.0 / **3.04×** | 6.7% | 19.2% | 10.5% |
| Arena-Hard v2 | 86 | 3.7 / 2.77× | 3.5 / 2.66× | 3.7 / 2.78× | 3.7 / **2.89×** | 4.0% | 8.6% | 4.3% |
| SWE-bench | 86 | 4.5 / 3.42× | 4.3 / 3.23× | 4.6 / 3.49× | 4.7 / **3.63×** | 4.0% | 12.4% | 6.1% |
| **DeepSpec 平均** | **85** | **4.2 / 3.14×** | **4.1 / 3.06×** | **4.3 / 3.22×** | **4.4 / 3.38×** | **5.0%** | **10.6%** | **7.6%** |
| Code & sorting 2K | 86 | 4.1 / 3.04× | 4.1 / 3.07× | 4.1 / 3.09× | 4.4 / **3.35×** | 8.4% | 9.1% | 10.2% |
| Code & sorting 8K | 83 | 4.0 / 2.79× | 4.1 / 2.91× | 4.0 / 2.86× | 4.2 / **3.00×** | 4.9% | 3.1% | 7.5% |
| Code & sorting 16K | 79 | 3.9 / 2.58× | 4.1 / 2.69× | 3.9 / 2.61× | 4.1 / **2.78×** | 6.5% | 3.3% | 7.8% |
| Code & sorting 32K | 73 | 4.0 / 2.35× | 4.4 / **2.52×** | 4.0 / 2.35× | 4.2 / 2.48× | 5.5% | -1.6% | 5.5% |
| Books & writing 2K | 87 | 3.0 / 2.24× | 2.9 / 2.17× | 3.0 / 2.26× | 3.1 / **2.40×** | 6.2% | 10.6% | 7.1% |
| Books & writing 8K | 83 | 3.0 / 2.15× | 2.9 / 2.09× | 3.0 / 2.19× | 3.1 / **2.28×** | 4.1% | 9.1% | 6.0% |
| Books & writing 16K | 80 | 3.0 / 2.08× | 2.9 / 2.05× | 3.0 / 2.13× | 3.1 / **2.23×** | 4.7% | 8.8% | 7.2% |
| Books & writing 32K | 74 | 2.9 / 1.91× | 2.9 / 1.94× | 2.9 / 1.90× | 3.1 / **2.04×** | 7.4% | 5.2% | 6.8% |
| **SPEED-Bench 平均** | **81** | **3.5 / 2.39×** | **3.5 / 2.43×** | **3.5 / 2.42×** | **3.7 / 2.57×** | **6.0%** | **5.8%** | **7.4%** |

在 Qwen3-8B 上，Wavefront 对最强基线 xPress 的 DeepSpec 平均吞吐增益为 2.6%，长上下文平均增益扩大到 9.6%。若只看 16K 和 32K 输入，它相比 xPress 快 12.0%，相比 DFlash 快 34.6%。

这个提升并非简单来自更高接受率。DeepSpec 上，xPress 的平均 AL 为 6.9，Wavefront 为 6.7，后者反而略低；真正的优势来自更便宜的 draft step。到了 SPEED-Bench，Wavefront 在所有不短于 8K 的输入上又都获得了更高 AL，因此长上下文增益更明显。

在 Qwen3.8-27B 上，Wavefront 在全部 20 个设置中都快于官方 DFlash2 和 xPress，并且取得两个 benchmark 的最高平均 AL。相较 8B，整体增益较小，论文将其归因于 DFlash2 已补回大部分接受率差距，以及更大 target 使廉价 drafter 节省的时间占比变小。

### 并发 32：负载升高后仍然领先

高负载下，较短草稿更有利。对 3 到 15 的 speculation length 扫描后，所有 drafter 在 Qwen3-8B 并发 32 时都以 7 个草稿 token 最快，因此下表统一使用 7。每行是主表对应数据集的类别均值。

**Qwen3-8B，并发 32：**

| Benchmark / 类别 | AR TPS | DFlash AL / 加速 | DFlash2† AL / 加速 | DSpark AL / 加速 | xPress AL / 加速 | Wavefront AL / 加速 | 对 xPress 增益 | 对 DSpark 增益 | 对 DFlash 增益 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSpec / Math | 3551 | 5.4 / 3.14× | 5.6 / 3.28× | 6.2 / 3.54× | 5.9 / 3.39× | 6.1 / **3.64×** | 7.3% | 2.8% | 16.2% |
| DeepSpec / Code | 3364 | 4.9 / 2.91× | 4.7 / 2.77× | 5.5 / 3.06× | 5.2 / 2.96× | 5.5 / **3.23×** | 9.6% | 5.4% | 11.1% |
| DeepSpec / Chat | 3287 | 2.9 / 1.87× | 3.4 / 2.14× | 3.7 / **2.30×** | 3.4 / 2.08× | 3.6 / 2.26× | 9.0% | -1.3% | 21.0% |
| DeepSpec / Agent | 3387 | 3.2 / 2.07× | 3.5 / 2.23× | 3.9 / 2.39× | 3.6 / 2.22× | 3.9 / **2.44×** | 9.9% | 2.2% | 18.1% |
| **DeepSpec 平均** | **3409** | **4.4 / 2.66×** | **4.6 / 2.74×** | **5.1 / 2.98×** | **4.8 / 2.82×** | **5.1 / 3.06×** | **8.6%** | **2.9%** | **15.3%** |
| SPEED / Code & sorting | 858 | 2.5 / 1.42× | 3.5 / 1.61× | 3.4 / 1.62× | 2.9 / 1.53× | 3.5 / **1.68×** | 7.5% | 3.8% | 12.1% |
| SPEED / Books & writing | 1084 | 1.9 / 1.22× | 2.8 / 1.52× | 2.5 / 1.41× | 2.2 / 1.29× | 2.6 / **1.44×** | 4.9% | -2.1% | 8.9% |
| **SPEED 平均** | **971** | **2.2 / 1.32×** | **3.1 / 1.57×** | **2.9 / 1.52×** | **2.5 / 1.41×** | **3.0 / 1.56×** | **6.2%** | **0.8%** | **10.5%** |

**Qwen3.8-27B，并发 32：**

| Benchmark / 类别 | AR TPS | DFlash2 AL / 加速 | DSpark AL / 加速 | xPress AL / 加速 | Wavefront AL / 加速 | 对 xPress 增益 | 对 DSpark 增益 | 对 DFlash2 增益 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSpec / Math | 1696 | 4.6 / 2.26× | 4.5 / 2.19× | 4.7 / 2.25× | 4.9 / **2.33×** | 3.6% | 6.0% | 3.0% |
| DeepSpec / Code | 1767 | 4.1 / 2.17× | 3.9 / 2.07× | 4.2 / 2.16× | 4.3 / **2.25×** | 4.3% | 8.7% | 3.9% |
| DeepSpec / Chat | 1636 | 3.8 / 2.02× | 3.6 / 1.91× | 3.8 / 1.98× | 3.9 / **2.04×** | 2.7% | 6.8% | 0.8% |
| DeepSpec / Agent | 1908 | 4.5 / 2.31× | 4.2 / 2.19× | 4.6 / 2.30× | 4.6 / **2.39×** | 3.9% | 9.1% | 3.5% |
| **DeepSpec 平均** | **1722** | **4.2 / 2.17×** | **4.1 / 2.08×** | **4.3 / 2.16×** | **4.4 / 2.24×** | **3.6%** | **7.4%** | **2.8%** |
| SPEED / Code & sorting | 948 | 3.9 / 1.34× | 4.2 / 1.32× | 4.0 / 1.33× | 4.1 / **1.37×** | 3.2% | 3.8% | 2.2% |
| SPEED / Books & writing | 985 | 3.0 / **1.17×** | 2.9 / 1.13× | 3.0 / 1.15× | 3.1 / 1.16× | 0.9% | 2.2% | -0.9% |
| **SPEED 平均** | **966** | **3.5 / 1.25×** | **3.5 / 1.22×** | **3.5 / 1.24×** | **3.6 / 1.26×** | **2.1%** | **3.1%** | **0.8%** |

并发升高后，verification 占每轮时间的比例更大。此时，降低草稿成本只能节省较小的一部分时间，而多接受一个 token 仍能减少 verification 次数。

这解释了不同基线上的增益变化：对 DSpark，Wavefront 主要只有草稿更便宜这一项优势；7-token 时两者 DeepSpec AL 都是 5.1，所以平均只领先 2.9%。对 xPress，Wavefront 同时拥有更低草稿成本和更高 AL（5.1 对 4.8），因此增益从并发 1 的 2.6% 扩大到并发 32 的 8.6%。

![并发数变化时的端到端加速](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2611.31638/figures/fig_conc_k7_xin_1030.png)

> 图解：横轴为并发数，纵轴为相对 AR 的加速比，实验使用 Qwen3-8B、7 个草稿 token，并取两次运行均值。面板分别展示 GSM8K、HumanEval、MT-Bench 及三者几何平均。Wavefront 在全部 12 个“数据集 × 并发”组合中吞吐最高；随着负载升高，verification 占比增大，各方法相对 AR 的加速都会下降，例如 Wavefront 在 GSM8K 上从 5.12× 降至 3.73×。

### Base rank 消融：512 是更合适的平衡点

在相同 chain-aware head、Qwen3-8B、DFlash backbone、7 个草稿 token、并发 1 和 $P=5$ 下，作者比较 DSpark、rank 256、rank 512 与 full-rank base。每格为 AL / TPS，结果是两次运行均值；增益列以 rank 512 为基准。

| 数据集 | DSpark AL / TPS | Rank 256 AL / TPS | Rank 512 AL / TPS | Full-rank AL / TPS | Rank 512 对 DSpark 增益 | Rank 512 对 Full-rank 增益 |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 6.36 / 710 | 6.38 / **765** | 6.43 / 764 | 6.45 / 731 | 7.6% | 4.5% |
| MATH-500 | 6.29 / 719 | 6.31 / **775** | 6.35 / 773 | 6.35 / 737 | 7.5% | 4.9% |
| AIME 2025 | 5.71 / 657 | 5.68 / 703 | 5.79 / **710** | 5.74 / 671 | 8.1% | 5.8% |
| HumanEval | 5.67 / 643 | 5.65 / 687 | 5.78 / **696** | 5.77 / 663 | 8.2% | 5.0% |
| MBPP | 5.30 / 599 | 5.33 / **646** | 5.33 / 640 | 5.40 / 620 | 6.8% | 3.2% |
| LiveCodeBench | 5.71 / 625 | 5.69 / 667 | 5.77 / **671** | 5.74 / 638 | 7.4% | 5.2% |
| MT-Bench | 3.71 / 425 | 3.62 / 447 | 3.70 / **452** | 3.76 / 438 | 6.4% | 3.2% |
| Alpaca | 3.61 / 413 | 3.49 / 429 | 3.64 / **442** | 3.63 / 421 | 7.0% | 5.0% |
| **平均** | **5.29 / 599** | **5.27 / 640** | **5.35 / 644** | **5.36 / 615** | **7.5%** | **4.7%** |

Rank 512 的平均 AL 为 5.35，与 full-rank 的 5.36 基本持平，却因读出更便宜而快 4.7%。Rank 256 没有进一步提速，平均 AL 还少了 0.08，因此论文默认选择 512。

### 精炼几轮最合适？

在 Qwen3-8B、7 个草稿 token、并发 1 的扫描中，AL 在 $P$ 达到块长附近，即 $P=6$–7 后不再提升；TPS 则在 $P=4$–6 达到峰值，因此主实验采用 $P=5$。即使只做一轮精炼，Wavefront 在 GSM8K、HumanEval 和 MT-Bench 上仍快于 DSpark。

![精炼轮数对接受长度和吞吐的影响](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2611.31638/figures/fig_passes_k7.png)

> 图解：每列对应一个数据集，横轴都是精炼轮数 $P$。上排纵轴为 AL，用来观察草稿质量何时饱和；下排纵轴为 TPS，用来观察增加轮数后质量收益与延迟成本何时达到最佳平衡。实验采用 rank-512 base、并发 1、$T=0$ 和 speculation length 7。

### 时间究竟省在了哪里？

在 Qwen3-8B、GSM8K、并发 1、7 个草稿 token 的设置中，Wavefront 与 DSpark 的 verification、sampling 和 backbone 成本基本相同。差异集中在两处：

- Readout GEMM 从 0.44 ms 降至 0.07 ms。
- Head 从 DSpark 串行修正的 0.33 ms 降至五轮并行精炼的 0.19 ms。

| 阶段（ms / decode step） | DSpark | Wavefront，$P=5$ |
|---|---:|---:|
| Target verify（含 lm_head） | 6.40 | 6.39 |
| Target sampler + rejection | 0.54 | 0.54 |
| Drafter backbone（含 ctx KV） | 1.00 | 1.00 |
| Readout GEMM | 0.44 | **0.07** |
| Head | 0.33 | **0.19** |
| GPU busy | 8.72 | **8.21** |
| GPU idle | 0.21 | 0.20 |
| 完整 step | 8.93 | **8.40** |

![单次解码步骤的分阶段耗时](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2611.31638/figures/fig_cost_k7.png)

> 图解：图中按实际执行顺序展示一个 decode step 的各阶段，单位为毫秒。实验使用 Qwen3-8B、DFlash backbone、GSM8K、并发 1 和 speculation length 7。两条流程的主要差别集中在 readout 与 head，完整 step 从 DSpark 的 8.93 ms 降到 Wavefront 的 8.40 ms。

主结果、消融和耗时拆解由此形成闭环：低秩 base 几乎没有牺牲种子质量，chain-aware head 用少量并行轮次维持或提高 AL，最终吞吐提升则来自实际减少的 GPU 时间。

## 与已有方法的关系

### 从多头预测到并行 block drafting

Medusa 增加多个解码头并行预测未来 token，但各头彼此独立；Hydra 把之前草稿 token 送入后续 head，形成串行依赖。EAGLE 在特征层自回归起草，EAGLE-2 使用动态树组织草稿，EAGLE-3 从融合的多层特征直接预测 token。这类自回归 drafter 仍需要每个 token 一次 drafter pass。

ParallelSpec 通过追加 mask token 一次预测多个未来位置；PARD 把自回归草稿模型改造成单次前向预测多个 token；DFlash 使用轻量 block-diffusion 模型填充 masked slots，并把多个 target 层的特征注入各草稿层；P-EAGLE 则用学习到的 mask embedding 和共享 hidden state 并行预测 EAGLE 风格的所有位置。这些设计共同面对同一个缺口：块内位置之间缺少依赖。

### 修正块内依赖的三条路线

第一类是串行修正：DSpark 添加 rank-256 previous-token Markov bias，Domino 用轻量 GRU 沿块生成低秩 logit correction。

第二类是候选选择：DFlash2 用动态卷积增强 trunk，再从每个 slot 的 top-16 候选中选择路径。

第三类是并行精炼：xPress 使用训练后固定的按位置下三角混合矩阵，进行约 6 轮 Jacobi 更新。Wavefront 与 xPress 的差别有两点：它把完整 lm_head base 换成学习到的低秩 base；它的 attention 权重由草稿 token 内容决定，而不是只由位置决定。

### 更便宜的词表读出与 Jacobi decoding

FR-Spec 只保留按频率排序的词表子集，例如在 Llama-3-8B 的 128K 词表中保留 32K token，可减少 75% 的 drafter lm_head 计算。Wavefront 保留完整词表，通过学习低秩 base 降低读出成本。

Lookahead decoding 把 Jacobi 迭代用于 target model 本身并验证候选 $n$-gram；CLLM 则微调 target，使其用更少 Jacobi 轮次收敛。Wavefront 的范围更窄：只在 drafter 侧的小型 correction head 上，对一个草稿块执行固定轮次迭代。

DSpark 的 adaptive verification 根据估计接受率调整验证长度，与 Wavefront 的草稿生成方式可以互补。Wavefront 的系统实现则面向 vLLM 的实际约束：固定 shape bucket、CUDA Graph 捕获，以及避免生成大型词表尺寸中间张量。

## 实现与复现细节

### 符号速查

| 符号 | 含义 |
|---|---|
| $K$ | 每个草稿块的 slot 数 |
| $V$ | 词表大小 |
| $d$ | Backbone 宽度 |
| $b$ | Base rank |
| $r$ | Token-code 宽度 |
| $P$ | 精炼轮数 |
| $x_0$ | 已验证锚点 |
| $m_k$ | Slot $k$ 的 mask token |
| $x_k^{(t)}$ | 第 $t$ 轮后 slot $k$ 的 token |
| $h_k$ | Backbone 隐藏状态 |
| $q_k$ | 低秩特征 |
| $z_k$ | 归一化特征 $\mathrm{RMSNorm}(q_k)$ |
| $U_k$ | Base logits |
| $c_k^{(t)}$ | 前驱 token code |
| $u_k^{(t)}$ | Head latent |
| $\ell_k^{(t)}$ | 修正后的 logits |
| $W_z$ | 投影矩阵，$b\times d$ |
| $W_{\mathrm{base}}$ | Base 读出矩阵，$V\times b$ |
| $W_1$ | Token-code 表，$V\times r$ |
| $W_{\mathrm{in}}$ | 融合矩阵，$r\times(r+b)$ |
| $W_2$ | Head 读出矩阵，$V\times r$ |

上标 $(t)$ 表示 refinement 轮次，$x_k^{(0)}$ 是种子。

### vLLM 与融合 kernel

Wavefront 实现为 vLLM v0.32 nightly 的 native speculator。每个 batch bucket 捕获一张 CUDA Graph，包含 backbone forward、共享 $W_z$ 投影、低秩读出和全部 $P$ 轮精炼。$P$ 在 speculator 初始化时读取一次，运行期没有数据依赖控制流。

两个融合 kernel 缩短 head 的关键路径：

1. 把 attention 的 query 和 key 投影合并为一次 GEMM，并用预先交错的 RoPE 表施加位置编码。
2. 用两阶段启动的 Triton epilogue 完成 base logits 加修正和每个 slot 的 argmax，不 materialize 完整的 $[BK,V]$ 修正 logits 张量。

作者验证了融合 kernel 与 eager path 位级一致：GPU 和 CPU 上均检查 60 个 slot、5 次试验；关闭 prefix caching 后，对融合与非融合服务路径做 A/B，在并发 1 和 8 下得到完全一致的 token、step 和 acceptance counters。

### 测量细节

同一 target 的比较在相同节点进行，每张 GPU 运行一个 server。Qwen3.8-27B 的 drafter 分布在两个节点上，两节点都运行 DFlash2，用它归一化速度。

Qwen3-8B 的 DeepSpec 使用完整数据集，但 Alpaca 取前 1K prompt，LiveCodeBench 取 500 条。SPEED-Bench 在并发 1 使用 32 条 prompt，并发 32 使用 128 条。

Qwen3.8-27B 并发 1 对每个 DeepSpec 集取前 32 条 prompt，输出 4096 token，并使用 16 条 SPEED-Bench prompt；并发 32 使用完整 DeepSpec 和 64 条 SPEED-Bench prompt，每格运行四次。SPEED-Bench 输出长度为 1024 token，无法放入 40,960-token 上下文及输出预算的 prompt 对所有 drafter 一致丢弃。

在 Qwen3.8-27B 上，所有 drafter 都从 tensor-parallel rank 0 获取草稿 token。否则两个 rank 可能因近似并列 logits 产生不同草稿，导致输出退化；这是 vLLM DFlash path 的问题，影响所有对比方法。AL 来自 vLLM 的投机解码计数器，AR 参考使用相同 build 和 flags，只关闭 speculation。

### 并发扫描的完整数据

下表是并发曲线对应的完整数值，使用 Qwen3-8B、H100、7 个草稿 token、$T=0$，每格为两次运行均值。DFlash2† 仍是仅供参考的 Red Hat 版本。

| 并发 | 数据集 | AR TPS | DFlash AL / 加速 | DFlash2† AL / 加速 | DSpark AL / 加速 | xPress AL / 加速 | Wavefront AL / 加速 | 对 xPress 增益 | 对 DSpark 增益 | 对 DFlash 增益 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | GSM8K | 149 | 4.9 / 3.84× | 5.9 / 4.42× | 6.4 / 4.77× | 6.2 / 4.66× | 6.4 / **5.12×** | 9.7% | 7.3% | 33.2% |
| 1 | HumanEval | 149 | 5.0 / 3.94× | 5.0 / 3.81× | 5.8 / 4.35× | 5.4 / 4.17× | 5.8 / **4.67×** | 12.0% | 7.2% | 18.5% |
| 1 | MT-Bench | 149 | 2.9 / 2.34× | 3.4 / 2.61× | 3.7 / 2.82× | 3.4 / 2.62× | 3.8 / **3.06×** | 16.9% | 8.8% | 31.0% |
| 1 | **平均** | **149** | **4.3 / 3.37×** | **4.7 / 3.62×** | **5.3 / 3.98×** | **5.0 / 3.82×** | **5.3 / 4.28×** | **12.2%** | **7.6%** | **27.0%** |
| 8 | GSM8K | 1155 | 4.9 / 3.71× | 5.9 / 4.24× | 6.4 / 4.55× | 6.2 / 4.43× | 6.4 / **4.81×** | 8.4% | 5.6% | 29.5% |
| 8 | HumanEval | 1102 | 5.0 / 3.86× | 5.0 / 3.81× | 5.8 / 4.20× | 5.4 / 4.02× | 5.8 / **4.47×** | 11.0% | 6.3% | 15.8% |
| 8 | MT-Bench | 1015 | 2.9 / 2.19× | 3.4 / 2.48× | 3.8 / 2.73× | 3.4 / 2.50× | 3.7 / **2.84×** | 13.9% | 4.0% | 30.0% |
| 8 | **平均** | **1091** | **4.3 / 3.29×** | **4.8 / 3.53×** | **5.3 / 3.87×** | **5.0 / 3.69×** | **5.3 / 4.08×** | **10.5%** | **5.5%** | **24.2%** |
| 16 | GSM8K | 2200 | 4.9 / 3.58× | 5.9 / 4.06× | 6.4 / 4.36× | 6.2 / 4.22× | 6.4 / **4.53×** | 7.3% | 3.9% | 26.5% |
| 16 | HumanEval | 1987 | 5.0 / 3.75× | 5.0 / 3.61× | 5.8 / 4.05× | 5.4 / 3.88× | 5.8 / **4.23×** | 9.1% | 4.5% | 12.9% |
| 16 | MT-Bench | 1685 | 2.9 / 2.14× | 3.4 / 2.42× | 3.8 / 2.59× | 3.4 / 2.54× | 3.7 / **2.75×** | 8.2% | 6.2% | 28.7% |
| 16 | **平均** | **1957** | **4.3 / 3.22×** | **4.8 / 3.43×** | **5.3 / 3.75×** | **5.0 / 3.62×** | **5.3 / 3.92×** | **8.1%** | **4.6%** | **21.5%** |
| 32 | GSM8K | 4010 | 4.9 / 3.01× | 5.9 / 3.38× | 6.4 / 3.66× | 6.2 / 3.49× | 6.4 / **3.73×** | 6.9% | 1.9% | 23.8% |
| 32 | HumanEval | 3551 | 5.0 / 3.07× | 5.0 / 2.74× | 5.8 / 3.23× | 5.4 / 3.22× | 5.8 / **3.51×** | 9.0% | 8.7% | 14.5% |
| 32 | MT-Bench | 2343 | 3.0 / 2.04× | 3.4 / 2.18× | 3.7 / 2.42× | 3.4 / 2.33× | 3.8 / **2.66×** | 14.0% | 9.8% | 30.2% |
| 32 | **平均** | **3301** | **4.3 / 2.80×** | **4.7 / 2.87×** | **5.3 / 3.21×** | **5.0 / 3.12×** | **5.4 / 3.40×** | **8.9%** | **5.8%** | **21.3%** |

在 GSM8K、HumanEval 和 MT-Bench 上，Wavefront 对 xPress 的四档负载平均增益为 8.1%–12.2%，对 DSpark 为 4.6%–7.6%。

### 换用 P-EAGLE backbone

为检验方法是否绑定 DFlash，作者把 Wavefront 移到 P-EAGLE。该 backbone 同样有五层，读取 Qwen3-8B 的 $\{1,9,17,25,33\}$ 层，使用相同数据训练 10 个 epoch，batch size 为 64，并采用系数 0.7 的 geometric conditional-drop subsampling。DSpark、Wavefront 和 full-rank 变体共享这一 backbone、数据和训练日程。

| 数据集 | DSpark AL / TPS | Wavefront AL / TPS | Full-rank AL / TPS | Wavefront 对 DSpark 增益 | Full-rank 对 DSpark 增益 |
|---|---:|---:|---:|---:|---:|
| GSM8K | 6.3 / 685 | 6.4 / **730** | 6.5 / 704 | 6.6% | 2.8% |
| MATH-500 | 6.2 / 693 | 6.3 / **740** | 6.3 / 710 | 6.8% | 2.5% |
| AIME 2025 | 5.8 / 642 | 5.8 / **685** | 5.8 / 661 | 6.7% | 3.0% |
| HumanEval | 5.7 / 621 | 5.7 / **658** | 5.8 / 643 | 6.0% | 3.5% |
| MBPP | 5.3 / 576 | 5.3 / **614** | 5.4 / 594 | 6.6% | 3.1% |
| LiveCodeBench | 5.7 / 605 | 5.7 / **634** | 5.8 / 619 | 4.8% | 2.3% |
| MT-Bench | 3.9 / 434 | 3.9 / **458** | 4.0 / 447 | 5.5% | 3.0% |
| Alpaca | 3.9 / 425 | 3.9 / **450** | 4.0 / 446 | 5.9% | 4.9% |
| **平均** | **5.3 / 585** | **5.4 / 621** | **5.5 / 603** | **6.2%** | **3.1%** |

Wavefront 在全部 8 个数据集上吞吐最高，相比 DSpark 快 4.8%–6.8%，平均快 6.2%。Full-rank 虽然多获得 0.09 AL，却比 rank-512 Wavefront 慢 2.9%，与 DFlash 上的消融结论一致。

### 高并发下为什么选择 7 个草稿 token？

下表为 Qwen3-8B 并发 32、$T=0$ 时，12 个 DeepSpec 数据集 TPS 的几何平均，每格取三次运行均值。

| 方法 | 长度 3 | 长度 5 | 长度 7 | 长度 9 | 长度 11 | 长度 15 |
|---|---:|---:|---:|---:|---:|---:|
| xPress | 7627 | 8805 | **9293** | 8871 | 8296 | 8765 |
| Wavefront | 7861 | 9310 | **10068** | 10004 | 9674 | 8746 |
| DSpark | 7864 | 9307 | **9824** | 9771 | 9350 | 8517 |

三种方法都在长度 7 取得最高 TPS。xPress 的长度 7 比长度 9 快 4.8%；Wavefront 与 DSpark 的长度 7 和 9 差异处于运行间噪声范围内。长度 15 则明显变慢：xPress 慢 5.7%，Wavefront 和 DSpark 慢约 13%。

## 总结

- **容量分配比单纯堆容量更关键**：DSpark 的轻量 Markov head 改写了 61%–64% 的 base 预测，说明完整 lm_head 主要在提供会被继续修正的种子。
- **低秩 base 足够完成初始化**：rank-512 base 的种子质量接近 full-rank，在受控消融中平均 AL 仅相差 0.01，却带来 4.7% 的吞吐提升。
- **完整前缀让 Jacobi 精炼真正有效**：chain-aware head 一轮即可把修正传播到所有后继 slot，在 GSM8K 上五轮达到收敛 AL 的 97%，同时取得更好的最终接受长度。
- **端到端收益跨模型、负载和 backbone 成立**：Wavefront 在两个 Qwen target 的 20 个单并发设置中各有 19 个吞吐最高，在并发 32 仍保持平均领先，并在 P-EAGLE 上复现了相对 DSpark 的 6.2% 增益。
- **系统实现是收益落地的一部分**：固定 $P$、单张 CUDA Graph 和融合 kernel 把算法设计转化为实际服务吞吐，而耗时拆解确认节省主要来自 readout 和 head。

后续值得在更多 target 架构、采样设置与服务负载下研究 base rank 和固定精炼轮数的自适应选择，让质量、草稿成本与验证成本随场景更精细地平衡。

> 本文参考自 [Wavefront: Low-Rank Drafting with Parallel Causal Refinement for Speculative Decoding](https://arxiv.org/pdf/2611.31638v1)