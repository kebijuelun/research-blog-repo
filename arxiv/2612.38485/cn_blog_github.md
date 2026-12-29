# PASTree：用成对打分构树，以树感知内核加速验证

块扩散（Block Diffusion）草稿模型单次前向就能并行生成一整块候选 token，起草开销极低，但把它扩展成树状候选时，现有方法只能按各位置的边缘概率打分，忽略父子 token 之间的搭配关系，选出的树常常“词不达意”。更棘手的是，在生产级推理框架里，树带来的更高接受长度会被 Attention 和 GDN（Gated Delta Net）层的额外验证开销吃掉。三星研究院提出的 PASTree 用草稿模型自带的成对打分模块近似条件概率来挑选树节点，并针对树拓扑改造了 Attention 与 GDN 内核。在 SGLang 上的主实验中，PASTree 相比自回归解码取得 **4.50×** 平均加速（最高 5.30×），相比最强链式基线 DFlash-2 和树状基线 DDTree 分别取得 **1.17×** 和 **1.14×** 平均加速。

## 背景：块扩散草稿与树状投机解码

投机解码（Speculative Decoding）的核心思路很好理解：用一个轻量草稿模型快速提出多个候选 token，再让目标大模型一次前向并行验证，只接受与目标模型输出一致的候选，因此输出分布完全无损。它的收益来自 decode 阶段受内存带宽限制——每生成一个 token 都要从片外显存搬运全部权重和 KV Cache，一次多验几个 token 看似“免费”。

近年出现的块扩散草稿模型进一步压低了起草成本：

- **DFlash**：基于块扩散骨干，单次前向直接生成整块草稿 token，不再像自回归草稿那样逐位置串行跑草稿模型。
- **DSpark**：在 DFlash 式骨干后接一个一阶马尔可夫头（Markov head），根据前一个 token 给当前位置的 logits 加偏置。
- **DFlash-2**：在骨干中加入局部卷积，并追加一个 path selector（路径选择器）对相邻 token 对打分，取得 SOTA 接受长度。

另一方面，树状草稿在自回归草稿模型（如 EAGLE-2、SpecInfer、Sequoia）中已经很成熟：树注意力掩码（tree attention mask）保证每个节点只关注自己的祖先，动态扩展分支比固定拓扑能装下更多高概率候选。但这套算法 **不能直接搬到块扩散草稿上**。因为块扩散模型并行预测块内所有位置，位置 $p+1$ 输出的概率是对块内前序位置做了平均的 **边缘概率**，而不是给定前序 token 的条件概率 $P[t_{p+1} \mid t_0, \ldots, t_p]$。于是 DDTree、Bastion 等现有工作退而求其次：用路径上边缘概率的乘积给候选打分，贪心地把最高分候选加进树里。

除了算法，混合架构里的 GDN 层也是本文系统优化的重点。GDN 的逐 token 循环状态更新（为简洁起见省略门控项 $g$ 和步长 $\beta$）为：

$$
\mathbf{S}_t = \left(\mathbf{I} - \mathbf{k}_t\mathbf{k}_t^\top\right)\mathbf{S}_{t-1} + \mathbf{k}_t\mathbf{v}_t^\top
$$

在 prefill 阶段，框架用 chunkwise parallel（分块并行）把大小为 $C$ 的块展开成下三角线性方程组 $(\mathbf{I}+\mathbf{L})\mathbf{U}=\mathbf{V}$（其中 $L_{ij}=\mathbf{k}_i^\top\mathbf{k}_j$，$j<i$），一次矩阵运算求出所有 $\mathbf{u}_t$，再得到最终状态和每步输出；在 decode 阶段则直接递推。投机解码的麻烦在于前向跑完才知道哪些 token 被接受：如果给每个草稿 token 都把 $d_k \times d_v$ 的 FP32 状态写回 HBM，开销极大。ReplaySSM 改为缓存 BF16 的原始激活（$\mathbf{k}_t, \mathbf{v}_t$），只针对被接受的 token 重放（replay）状态；SpecLA 则把树拆成互不共享节点的链逐条计算，认为树大小下三角求解的搭建开销摊不回来。

## 动机与问题分析：为什么“把树堆大”不灵

在动手设计之前，论文先从算法和系统两侧把现有树解码的病灶摸了一遍。

### 边缘概率导致选错孩子

自回归草稿模型算的是 $P[t_{p+1} \mid t_0, \ldots, t_p]$，父节点换了，子节点排序也跟着变；块扩散草稿算的是边缘概率，导致 **位置 $p$ 的所有父节点共享同一份子节点排行榜**。这等于默认“下一个词跟前一个词没关系”，但自然语言里搭配约束往往极强。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/intro-main-figure.png)

> 图解：在相同树预算（8 个节点）下，DDTree 与 PASTree 的节点选择对比。图中每个节点下方的数字是从根到该节点的路径得分。DDTree 因边缘概率排序在不同父节点下完全一致，把预算浪费在搭配不当的分支上；PASTree 按父节点分别排序子节点，选出连贯路径。

上图用了一个很直观的例子：已验证前缀以逗号结尾（Prompt 为 “… Science was shaped by Isaac Newton, Charles Darwin,”），目标模型的真实续写是 “Marie Curie,”。草稿模型在位置 2 给 Einstein 的边缘概率高达 0.74，而 Curie 只有 0.11（因为 Einstein 跟在更常见的 Albert 后面概率高）。DDTree 于是在 Marie 下面也挂了 Einstein，把一半预算耗在 Albert Curie、Marie Einstein 这类错误搭配上；Marie 下的正确孩子 Curie 虽然被探索过，但路径得分只有 0.04，低于所有入选节点，最终只接受了 Marie 一个 token。而在 PASTree 中，Marie 下排第一的孩子是 Curie（成对分数 0.99），顺利拼出 “Marie Curie,”，三个草稿 token 全部被接受。

### 扩大树规模的收益会迅速见顶

既然树能容纳更多候选，那把树开大点行不行？论文用两组实验说明这是有代价且收益递减的。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/char-accept-length-marginal.png)

> 图解：DDTree 在不同树规模下的平均接受长度变化（规模为 16 时报告的是长度为 16 的 DFlash-2 链）。树规模增大确实能提升接受长度，但提升幅度随规模继续增大而迅速收窄。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/char-gemm-time.png)

> 图解：在 H100 和 DGX Spark 上，输入 token 数增加时 GEMM 执行时间相对单 token 的归一化变化。H100 上到 72 token 仍接近平坦、80 token 起仅升至约 1.1×；DGX Spark 拐点更早更陡，72 token 约 1.4×，88 token 起约 1.6×。

在 H100 上，GEMM 到 72 个 token 都还是带宽受限、耗时几乎不涨，但拐点具体在哪取决于硬件和 GEMM 内核实现。在内存带宽更低的桌面设备 DGX Spark 上，验证更多 token 很快就会变成实打实的算力开销。所以“扩大树预算”只是平台依赖的红利，想在固定树预算下稳定变快，必须改进 **选哪些节点** 本身。

### 机会点：草稿模型自带的“成对打分器”

好消息是，新一代块扩散草稿模型内部其实已经算了相邻 token 的关系，只是没拿来做树节点打分。以 DFlash-2 的 path selector 为例，给定位置 $t-1$ 的候选 $T_{t-1}$ 和位置 $t$ 的候选 $T_t$，它计算的成对分数为：

$$
S_t(T_{t-1}, T_t) = U_t(T_t) + \left\langle A(T_{t-1}) \odot H(h_t), B(T_t) \right\rangle
$$

其中 $U_t(T_t)$ 是草稿模型对 $T_t$ 的 logit，$A, B$ 是可学习的 token 嵌入，$H$ 是可学习投影，$h_t$ 是位置 $t$ 的草稿隐藏状态，$\odot$ 表示逐元素相乘，$\langle \cdot, \cdot \rangle$ 表示内积。DFlash-2 原本只用这个分数贪心串链，作者则把它 **改造为一阶近似条件概率**：对 $S_{c+k}(T_{c+k-1}, \cdot)$ 在位置 $c+k$ 的候选集上做 softmax，把结果近似看作 $P[T_{c+k} \mid T_1, \ldots, T_c, T_{c+k-1}]$。它虽然捕捉不到非相邻块内前序的依赖，但相比完全不看直接前驱的边缘概率，明显更贴近真实条件分布。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/char-topk-recall-rate-k4.png)

> 图解：$k=4$ 时两种打分指标的 Top-$k$ 召回率对比（取 MT-Bench 20 个样本，目标模型 token 作为参考真值，成对分数用前一位置的真值 token 计算）。越靠后的草稿位置召回率越低，但近似条件概率的下降速度慢得多，在第 7 个位置仍约为 0.6，而边缘概率降到约 0.45。

这个召回率衡量的是：按某种分数排序候选后，目标模型的参考 token 有多大概率落进前 $k$ 名，可以粗略代理“给定预算的树能否装下正确 token”。近似条件概率在更深位置依然保持更高召回，说明同样的树预算能装进更多正确候选。

### 系统瓶颈：Attention 和 GDN 验证开销并不小

算法选得准只是第一步。投机解码“多验几个 token 几乎免费”的假设，在真实 SGLang 框架里对 Attention 和 GDN 并不成立。下面两张表分别给出了 Muse-Glimmer-30B 的 Attention 耗时（链长 16、树大小 48）和 Qwen3.8-27B 的 GDN 耗时相对自回归解码的归一化倍数。

**表 1：Attention 执行时间归一化倍数（Muse-Glimmer-30B，相对自回归解码）**

| 上下文长度 | 4K | 16K | 64K |
| :--- | :--- | :--- | :--- |
| Chain（链，长 16） | 1.2 | 1.2 | 1.3 |
| Tree（树，48 节点） | 2.2 | 3.2 | 6.0 |

**表 2：GDN 执行时间归一化倍数（Qwen3.8-27B，相对自回归解码）**

| 输入 token 数 | 1 | 16 | 32 | 48 |
| :--- | :--- | :--- | :--- | :--- |
| 归一化耗时 | 1.0 | 6.2 | 8.8 | 11.5 |

链式验证的 Attention 最多只花 1.3× 时间，树却从 4K 的 2.2× 一路涨到 64K 的 6.0×；GDN 也随 token 数近乎线性膨胀，48 token 时已是自回归的 11.5×。作者指出，这很大程度上不是计算本身贵，而是内核没用好树拓扑：Attention 内核为整段上下文加载自定义掩码，尽管所有树节点都无条件关注全部历史；GDN 实现则按节点顺序串行更新状态，浪费并行算力。

## 核心方法（上）：成对打分的树节点构建

解决了“该用什么分数”的问题，接下来看 PASTree 如何把它变成一棵具体的树。PASTree 是一个 training-free 的框架，不需要重新训练草稿模型，整体包含树节点构建算法和树感知验证内核两部分。

### 用近似条件概率给候选打分

树根对应最后一个已验证 token，深度 $t$ 的节点对应第 $t$ 个草稿位置的候选 $T_t \in \mathcal{C}_t$。$\mathcal{C}_t$ 是按草稿 logit $U_t$ 选出的 Top-$K$ 候选集合，取 $K=16$（对全词表算成对分数太贵）。无论是子节点排序还是最大堆的键值，都由归一化成对分数 $s(T_{t-1}, T_t) \in (0, 1]$ 决定：

$$
s(T_{t-1}, T_t) =
\begin{cases}
\dfrac{\exp U_t(T_t)}{\sum_{T' \in \mathcal{V}} \exp U_t(T')} & \text{（边缘概率，DDTree）} \\[1.5ex]
\dfrac{\exp S_t(T_{t-1}, T_t)}{\sum_{T' \in \mathcal{C}_t} \exp S_t(T_{t-1}, T')} & \text{（PASTree 成对打分）}
\end{cases}
$$

区别在于：DDTree 在词表 $\mathcal{V}$ 上对 $U_t$ 做 softmax，所有父节点共享结果；PASTree 把父子候选的成对分数 $S_t$ 在候选集 $\mathcal{C}_t$ 上做 softmax，因此 **每个父节点都有自己独立的子节点排行榜**。一个节点在堆里的键值就是根到该节点路径上所有 $s$ 的连乘。

> 博主点评：这个设计聪明的地方在于“废物利用”。path selector 或 Markov head 本来就是训练好、随模型免费附赠的模块，作者没有额外训练复杂的全局条件模型，而是直接拿一阶相邻依赖去近似条件概率，用极小的算力代价换来了明显的排序质量提升。

### 最大堆扩展与高效实现

树构建沿用最大堆贪心扩展（完整伪代码见附录算法描述）。堆里的每个元素记录一条分支路径 $b$、其累计路径得分 $\gamma$ 以及父路径得分 $\gamma^-$，初始放入根的 Top-1 子节点。每轮弹出得分最高的分支，把末端节点 $v$ 加入树中，然后做两个方向的扩展：

- **深度扩展**：若 $v$ 的深度小于最大深度 $D$，把 $v$ 的 Top-1 孩子入堆，键值为 $\gamma \cdot \text{Score}(v, c)$。
- **宽度扩展**：若 $v$ 在兄弟节点中的排名小于 $K$，把 $v$ 的下一名兄弟 $u$ 入堆，键值用父路径得分 $\gamma^-$ 乘上 $\text{Score}(p, u)$ 得到。

循环直到树中节点数达到预算 $N$ 或堆为空。附录算法里 DDTree 与 PASTree 的唯一差异就在 $\text{Score}$ 函数：前者返回 $\mathrm{softmax}(U_t)[c]$，后者返回 $\mathrm{softmax}(S_t(p, \cdot))[c]$。

> 伪代码核心流程（$\text{Score}$ 为 PASTree 分支）：
>
> ```text
> T ← {root};  H ← empty max-heap (key = γ)
> Push(H, (root→c_0, Score(root, c_0), 1))
> while |T| <= N and H ≠ ∅:
>     (b, γ, γ⁻) ← Pop(H);  v ← Leaf(b);  T ← T ∪ {v}
>     if Depth(v) < D:  Push(H, (b⊕Children(v)[1], γ·Score(v, Children(v)[1]), γ))
>     if Rank(v) < K:   Push(H, (b_{:-1}⊕u_next, γ⁻·Score(Parent(v), u_next), γ⁻))
> return T
> ```

如果逐个分支展开后临时算分数，路径数会指数增长。但每条边只涉及两个相邻位置，所以只需预先算好所有相邻位置对之间的 $K \times K$ 分数矩阵，总量仅 $D \cdot K^2$（如 $D \times 256$）。作者在 GPU 上批量算完所有成对分数，一次性传到 CPU，用一次向量化的 softmax 和排序把每个父节点的孩子全部排好序，建树时纯查表即可。这也解释了为什么单次迭代的树构建额外开销很小（后文延迟分解会验证这一点）。

## 核心方法（下）：面向树结构的验证内核

节点选准之后，下一个问题是如何让验证阶段别拖后腿。作者针对 Attention 和 GDN 分别设计了两个内核。

### Attention：只在树的局部加载自定义掩码

FlashInfer 等现有 Attention 内核通过 custom-mask API 支持树注意力，但要求传入形状为 $[N_\mathrm{tree}, N_c + N_\mathrm{tree}]$ 的掩码，其中 $N_\mathrm{tree}$ 是树大小，$N_c$ 是已验证历史长度。这是浪费的：无论树长什么样，每个树节点对历史部分永远全部可见，真正有非平凡掩码关系的只有树内部。

作者修改内核，只为 $[N_\mathrm{tree}, N_\mathrm{tree}]$ 的树内部生成并加载掩码，历史部分的 Attention 直接复用原有的无掩码路径，彻底消除了随上下文长度线性增长的掩码处理开销。这一思路也不局限于 FlashInfer，同样适用于 FlashAttention、PagedAttention 等内核。

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/design-attn-microbenchmark.png)

> 图解：链长 16、树大小 48 设置下，不同上下文长度对应的 Attention 层执行时间（在 H100 上用 Muse-Glimmer-30B 测量）。相比现有完整掩码树内核（Tree with Full Mask），高效掩码内核（Tree with Efficient Mask）在 2K 时加速 1.2×，到 64K 时最高加速 2.1×；树与链之间的剩余差距来自更多 query token 关注全部历史，属于多验证候选的固有成本。

### GDN：用深度截断的 Neumann 级数与二进制分解消除串行依赖

GDN 优化的出发点是对线性方程组 $(\mathbf{I}+\mathbf{L})\mathbf{U}=\mathbf{V}$ 中矩阵 $\mathbf{L}$ 的重新理解。在树验证中，$L_{ij} = \mathbf{k}_i^\top \mathbf{k}_j$ 非零当且仅当 $j$ 是 $i$ 的祖先，因此把因果掩码换成 **祖先掩码（ancestor mask）** 即可（这也是 SpecLA 采用的做法，但 SpecLA 没选分块并行路线）。

作者观察到：虽然 $\mathbf{L}$ 有 $T$ 行，但它的最长依赖链受限于 **树深度 $d$** 而非树节点总数 $T$（实践中 $d \ll T$，例如 $T=24$ 时 $d \le 7$）。下面看推导为什么成立。

首先，矩阵解可以写成 Neumann 级数（令 $\mathbf{N} = -\mathbf{L}$）：

$$
\mathbf{U}=(\mathbf{I}+\mathbf{L})^{-1}\mathbf{V}=\sum_{m=0}^{\infty}\mathbf{N}^{m}\mathbf{V}
$$

如果把 $\mathbf{N}$ 看成祖先关系图上的加权邻接矩阵（节点 $i$ 向其祖先 $j$ 连一条权值为 $\mathbf{k}_i^\top\mathbf{k}_j$ 的有向边），那么 $(\mathbf{N}^2)_{ij} = \sum_k N_{ik} N_{kj}$ 非零当且仅当存在中间祖先 $k$ 使得 $j \leftarrow k \leftarrow i$，也就是 $j$ 至少比 $i$ **高 2 层**。以此类推，$(\mathbf{N}^m)_{ij}$ 非零要求 $j$ 比 $i$ 至少高 $m$ 层。

因为深度为 $d$ 的树里没有任何节点离祖先超过 $d$ 层，所以对所有 $m > d$ 都有 $\mathbf{N}^m = \mathbf{0}$，无穷级数 **精确截断**，不依赖任何收敛性假设：

$$
\mathbf{U}=\sum_{m=0}^{d}\mathbf{N}^{m}\mathbf{V}
$$

注意这是树特有的性质：在普通因果 chunk 里每个前序 token 都是祖先，同样推理最多只能把项数限制到 $T$。

接下来用二进制分解（binary factorization）进一步压缩串行步数。将项数补齐到 $2^M$，其中 $M = \lceil \log_2(d+1) \rceil$，求和式可以精确因式分解为连乘：

$$
\mathbf{U}=\sum_{m=0}^{2^{M}-1}\mathbf{N}^{m}\mathbf{V}=\prod_{s=0}^{M-1}\left(\mathbf{I}+\mathbf{N}^{2^{s}}\right)\mathbf{V}
$$

令 $\mathbf{U}^{(0)} = \mathbf{V}$、$\mathbf{X}^{(0)} = \mathbf{N}$，依次迭代 $M$ 步：

$$
\begin{aligned}
\mathbf{U}^{(s+1)} &= \left(\mathbf{I}+\mathbf{X}^{(s)}\right)\mathbf{U}^{(s)} \\
\mathbf{X}^{(s+1)} &= \mathbf{X}^{(s)}\mathbf{X}^{(s)}
\end{aligned}
$$

最终 $\mathbf{U} = \mathbf{U}^{(M)}$。这样串行链长度就从 $d$ 步进一步缩短到 $M = \lceil \log_2(d+1) \rceil$ 步，每步都是密集的 GEMM 运算，非常适合 GPU。前向验证完成后，再用 ReplaySSM 只对被接受的路径重放并恢复循环状态，避免逐节点写回大状态矩阵。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/design-gdn-microbenchmark.png)

> 图解：Qwen3.8-27B 在 H100 上 GDN 层执行时间随树大小的变化（假设链和树的接受长度分别为 5 和 6，树深度设为 7；AD 表示自回归解码）。Inverse-free chunkwise parallel（本文无逆分块并行）在树大小达到 56 token 时耗时仍几乎平坦；在树大小 48 处比 ReplaySSM（扩展到树）快 2.3×，比 Inverse-based（基于求逆的分块并行）快 2.7×。Store all 因大量状态写回 HBM 而落后，后两者虽省掉了状态写回但耗时仍随树大小稳步增长。

## 实验验证

作者在 SGLang（v0.5.18）中实现了 PASTree 并做了系统评测。

- **硬件与精度**：NVIDIA H100（FP8 模型权重）和桌面级 DGX Spark（NVFP4）。
- **模型**：Muse-Glimmer-30B（带滑动窗口注意力，官方 DFlash-2 草稿块长 16）、Qwen3.8-27B（GDN 与全注意力混合架构，官方 DFlash-2 块长 8）、Qwen3-30B-A3B（MoE 模型，每 token 激活 128 个专家中的 8 个；因无公开 DFlash-2 草稿，作者用 SpecForge 按 DFlash 配方自训了一个块长 16 的草稿）。
- **数据集**：通用（MT-Bench、Alpaca、CNN/DM）、数学（GSM8K、AIME2025）、代码（HumanEval、SWE-bench Lite）。常规集取前 80 个样本、最大输出 1024 token；AIME25 用全部 30 题、最大输出 16,384 token。
- **基线**：链式 DFlash-2（使用 SGLang 现有实现）、树状 DDTree（作者在 SGLang 树解码路径上实现），以及本文两个变体：仅算法版 PASTree (Alg) 和完整版 PASTree (Alg+Kern)。Bastion、CaDDTree 这类动态调整树大小的方法与本文正交——它们决定“树开多大”，PASTree 决定“给定预算装哪些节点”并“高效验证”，固定预算下 Bastion 退化为 DDTree。

### 主实验：H100 上的加速、接受长度与验证时间

默认在 H100 上用 Muse-Glimmer-30B + DFlash-2、batch size = 1、贪心解码，树大小固定为 48（各方法最佳设置），指标为所有请求的平均 decode TPS 相对自回归解码的加速比。

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-main-speedup-H100.png)

> 图解：Muse-Glimmer-30B 在 H100 上各数据集相对自回归解码的加速比（树大小 48）。PASTree 在所有数据集上最高，最高 5.30×、平均 4.50×；相比 DFlash-2 和 DDTree 平均分别快 1.17× 和 1.14×（最高 1.21× 和 1.18×）。DDTree 平均仅从 DFlash-2 的 3.83× 微涨到 3.94×，在 CNN/DM 和 AIME25 上甚至不如链式基线。

DDTree 的“高接受长度低加速”现象非常典型：它一次验证的 token 数是链式的 3 倍，端到端收益却被树验证开销抵消了。PASTree 分别从选点算法和内核两头把这个差距补了回来。

![Figure 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-main-acceptance-length-H100.png)

> 图解：上图主实验对应的平均接受长度（内核优化不改变接受长度，因此 PASTree 两个变体相同）。PASTree 平均接受长度比 DFlash-2 和 DDTree 分别高 1.33× 和 1.10×，且全部来自相同 48 节点预算下的更优选点。

在树预算相同（验证成本几乎一致）的情况下，PASTree (Alg) 相对 DDTree 的接受长度提升几乎直接转化成了 1.10× 加速。但对比链式 DFlash-2 时，DDTree 1.21× 的接受长度优势只换来 1.03× 加速，PASTree (Alg) 1.33× 的优势也只换来 1.13× 加速——可见树验证开销吃掉了多少红利。

**表 3：高效掩码 Attention 内核带来的验证时间加速比（树大小 48）**

| 上下文长度 | 2K | 4K | 8K | 16K | 32K |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 验证加速比 | +2% | +2% | +4% | +7% | +13% |

加入掩码高效内核后，PASTree (Alg+Kern) 在主实验中比 PASTree (Alg) 平均再快约 4%（验证时间在 32K 上下文快 13%），最终拿到相对 DDTree 的 1.14× 平均加速（算法贡献之外内核再贡献 1.04×）。

### 桌面设备 DGX Spark

![Figure 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-main-speedup-spark.png)

> 图解：DGX Spark 上 Muse-Glimmer-30B 相对自回归解码的加速比（树大小 48）。PASTree 相比 DFlash-2 和 DDTree 平均分别快 1.21× 和 1.11×；仅算法版 PASTree (Alg) 就取得了 1.19× 的相对链式加速，高于其在 H100 上的 1.13×。

DGX Spark 内存带宽低得多，加载模型权重在每轮迭代里占比更大，因此减少迭代次数（提高接受长度）的边际收益比在 H100 上更高。反过来，作者的内核优化在 DGX Spark 上增益较小：该平台带宽/算力比低，带宽受限的 GEMM 在验证时间里占比更大；而 Attention 因 GQA（多个 query head 共享 KV head）更早进入算力受限区，留给掩码优化的空间变小。

### 混合 GDN 模型与 MoE 模型

先看 Qwen3.8-27B（GDN 与全注意力交错）。链式 DFlash-2 基线使用了最强的链式 GDN 内核 ReplaySSM，树大小取最佳值 24。

![Figure 10](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-model-gdn-speedup-qwen3.8.png)

> 图解：Qwen3.8-27B 相对自回归解码的加速比（树大小 24）。DDTree 因 GDN 树验证开销大而不敌链式 DFlash-2；PASTree (Alg) 仅靠选点（相对 DDTree 1.06×）仍落后于 DFlash-2，而无逆 GDN 内核带来额外 1.13× 加速，使完整 PASTree 相对 DFlash-2 和 DDTree 分别取得 1.05× 和 1.19× 的平均加速。

![Figure 11](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-model-gdn-acceptance-length-qwen3.8.png)

> 图解：Qwen3.8-27B 上对应的平均接受长度。PASTree 比 DFlash-2 和 DDTree 分别高 1.22× 和 1.06×。例外是 HumanEval，DFlash-2 链式接受长度已达约 7.6（上限为 8），树提升空间极小，摊不平验证成本。

**表 4：无逆 GDN 内核相对基线 GDN 内核的验证加速（2K 上下文 InfiniteBench 样本）**

| 树大小 | 24 | 32 | 40 | 48 |
| :--- | :--- | :--- | :--- | :--- |
| 验证加速比 | +17% | +22% | +28% | +33% |

验证时间加速随树大小增长而扩大（树大小 48 时快 33%），因为内核耗时上界取决于树深度而非节点数。端到端平均收益（1.13×）低于表 4 数值，是因为实际样本树深度有波动，且总耗时里还包含起草部分。

对于 MoE 模型 Qwen3-30B-A3B（详细图见下文扩展实验），PASTree 相对 DFlash-2 和 DDTree 平均分别快 1.06× 和 1.11×。MoE 加速幅度比稠密模型小，原因是每个额外 token 可能被路由到不同专家，验证时从 HBM 加载的专家权重随 token 数增长，这属于 MoE 树验证的固有成本。

### 长上下文请求

作者用 InfiniteBench 的英文书籍摘要（En.Sum）任务测试扩展性：取前 20 个至少 120K token 的样本，截断为 2K 到 96K 的不同上下文长度，最大输出 1024 token。

![Figure 12](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-long-context-speedup.png)

> 图解：不同上下文长度下的相对自回归加速比（树大小 48）。PASTree 在所有长度下领先，对 DFlash-2 和 DDTree 最高分别加速 1.25×（8K 处）和 1.42×（96K 处）。

![Figure 13](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-long-context-acceptance-length.png)

> 图解：不同上下文长度下的平均接受长度。PASTree 在各上下文长度下均保持最高接受长度。

注意一个对比：DDTree 和仅用算法的 PASTree (Alg) 从 64K 开始都会落后于链式 DFlash-2，因为长上下文下全掩码 Attention 验证开销压过了树的收益；而加载了高效掩码内核的完整 PASTree 在所有测试长度下都持续快于 DFlash-2。

## 扩展与附录实验：边界条件与通用性

正文之外，论文在附录中补充了多请求服务、MoE 详细数据、其他草稿模型、Agent 工作负载和延迟分解，帮助我们看清 PASTree 的适用边界。

### 多请求并发服务：树的优势能撑到多大 batch

实验用泊松过程模拟请求到达、开启 continuous batching（连续批处理），在 CNN/DM 上使用与主实验相同的模型和硬件，报所有请求的平均 decode TPS 加速比。括号中的最大 batch size 反映真实峰值负载，树大小在各请求率下离线扫参取最优：

**表 5：不同请求率下各方法离线扫参选出的最佳树大小**

| 请求率 | DDTree | PASTree (Alg) | PASTree (Alg+Kern) |
| :--- | :--- | :--- | :--- |
| 0.0625 | 48 | 48 | 48 |
| 0.125 | 40 | 48 | 48 |
| 0.25 | 24 | 40 | 40 |
| 0.5 | 24 | 24 | 24 |
| $\ge 0.75$ | 16 | 16 | 16 |

![Figure 14](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-multi-batch-speedup.png)

> 图解：不同请求率下相对自回归解码的加速比。低请求率（最大 batch size ≤ 7）时 PASTree 最高，比 DFlash-2 最多快 1.09×；高请求率下大 batch 使验证转为算力受限，DFlash-2 反超。

一个关键发现是：DDTree 在最低请求率（最大 batch size 为 2）时就已经略微落后于 DFlash-2；而 PASTree 靠选点算法（Alg）把“树优于链”的最大 batch size 推到了 5，再靠内核（Alg+Kern）进一步推到 **7**。运行时自适应调整树大小（与 CUDA graph 兼容）被列为后续工作。

### MoE 模型完整结果

![Figure 15](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-model-moe-speedup-qwen3.png)

> 图解：Qwen3-30B-A3B（MoE）上相对自回归解码的加速比（树大小 32）。PASTree 平均加速最高，比 DFlash-2 和 DDTree 分别高 1.06× 和 1.11×，平均绝对加速为 2.22×。

![Figure 16](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-model-moe-acceptance-length-qwen3.png)

> 图解：Qwen3-30B-A3B 上对应的平均接受长度。PASTree 平均为 6.32，比 DFlash-2（4.87）和 DDTree（5.81）分别高 1.30× 和 1.09×。

值得注意的是，尽管 Qwen3-30B-A3B 的接受长度（6.32）与 Muse-Glimmer-30B（6.45）相近，2.22× 的平均加速却远低于稠密模型的 4.50×，原因正是前面提到的 MoE 专家权重加载开销。DDTree 在 MoE 上同样“接受长度高但加速低”（接受长度 5.81 > 4.87，加速却 1.99× < 2.10×）。PASTree 在自训的 path selector 上也拿到了与官方草稿相近的相对接受长度增益（Muse-Glimmer-30B 上为 1.33×/1.10×），证明方法不挑官方权重。分数据集看，PASTree 在所有数据集上快于 DDTree，只在 HumanEval（DFlash-2 接受长度已达 9.9）和 SWE-Lite 上没赢 DFlash-2；在 SWE-Lite 上虽然 PASTree 接受长度略低于 DDTree，内核仍让它反超 DDTree 并与 DFlash-2 持平。

### 泛化到其他草稿模型：DSpark

DSpark 用一阶马尔可夫头给 logit 加低秩偏置：$U_t(T_t) + \langle W_1(T_{t-1}), W_2(T_t) \rangle$（$W_1, W_2$ 为可学习嵌入），同样能直接当作 PASTree 的成对分数 $S_t$ 使用。实验使用 Muse-Glimmer-30B 在 Hugging Face 上公开的 DSpark 草稿，块长 15，树大小 48。

![Figure 17](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-drafter-speedup-dspark.png)

> 图解：使用 DSpark 作为草稿模型时相对自回归解码的加速比（树大小 48）。PASTree 在每个数据集上都是最高，平均比 DSpark 链和 DDTree 分别快 1.24× 和 1.23×。

![Figure 18](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-drafter-acceptance-length-dspark.png)

> 图解：使用 DSpark 时对应的平均接受长度。DDTree 相对 DSpark 链把接受长度提升了 1.14×，但因树验证开销只换来很小加速；PASTree (Alg) 比 DDTree 再高 1.18×，内核又额外贡献 1.04× 加速。

### Agentic 工具调用工作负载

作者还在 $\tau$-bench（retail 和 airline 客服领域）上测试了多轮 Agent 场景：先用自回归 Muse-Glimmer-30B 固定生成 Agent 与用户模拟器的轨迹，取全部 165 个测试任务、每个任务最多 10 条助手回复，抽出含工具定义和历史工具返回的前缀，共得到 1,569 个生成请求（只测助手下一条回复的生成，不计用户模拟与工具执行，最大输出 1024 token），树大小 48。

**表 6：Agentic 工作负载上的相对加速比与平均接受长度**

| 方法 | 加速比 | 接受长度 |
| :--- | :--- | :--- |
| DFlash-2 | 3.51× | 4.00 |
| DDTree | 3.65× | 5.12 |
| PASTree (Alg) | 3.88× | 5.51 |
| PASTree (Alg+Kern) | 4.04× | 5.51 |

PASTree 相比 DFlash-2 和 DDTree 分别快 1.15× 和 1.11×，接受长度分别高 1.38× 和 1.08×。尽管超过一半的生成请求是格式固定的工具调用（tool call）而非自由文本，加速规律与聊天、代码、数学任务保持一致。

### 单次迭代延迟分解

为了看清额外开销花在哪里，作者用 Muse-Glimmer-30B、InfiniteBench 首个样本（上下文 2K、输出限 64 token、树大小 48），把每轮迭代耗时拆成 Target（目标模型验证前向）、Draft（草稿模型前向 + LM head + KV cache 后处理）和 Tree（GPU→CPU 张量传输与主机建树、树掩码生成、采样、树 KV cache 后处理、收集接受 token 隐藏状态）三部分，归一化到单轮自回归迭代延迟（三次运行平均，CUDA graph 开启）。

![Figure 19](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.38485/figures/eval-latency-breakdown.png)

> 图解：DFlash-2、DDTree 与 PASTree 的单次迭代延迟分解（归一化到自回归解码）。DDTree 的树验证使 Target 时间比链增加 10%，PASTree 的高效掩码内核将其压回 8%；Draft 时间在各方法间几乎相同；Tree 相关开销因掩码只在局部生成而略低于 DDTree。

尽管 PASTree 单轮迭代仍比 DFlash-2 长约 12%，但更高的接受长度摊薄了这部分固定成本，最终转化为了端到端加速。

### SGLang 工程集成

在工程实现上，作者先基于 SGLang 已有的 `DFlashWorkerV2` 实现了一个 `DDTreeWorkerV2` 子类，复用其草稿前向和 KV cache 管理，重写 `forward_batch_generation()` 走 `_forward_tree_decode()`，并调用 `_score_and_build_tree()` 基于 LM head 边缘概率建树。PASTree 则实现为 `DDTreeWorkerV2` 的子类 `PASTreeWorkerV2`，只重写 **`_score_and_build_tree()`** 改用 path selector 成对分数，起草、树验证和 KV cache 管理代码全部原样继承，工程侵入性很小。

## 总结与展望

- **核心痛点**：块扩散草稿模型并行输出的是边缘概率，直接拿来构树（如 DDTree）会让所有父节点共享子节点排序，选出大量不连贯分支；同时生产框架里的 Attention 与 GDN 树验证开销远非“免费”。
- **算法创新**：PASTree 免训练地把草稿模型自带的成对打分模块（如 DFlash-2 path selector、DSpark Markov head）输出做 softmax，作为一阶近似条件概率，配合最大堆按父节点个性化选子节点，只需 $D \cdot K^2$ 次成对分数计算。
- **系统创新**：Attention 只为 $[N_\mathrm{tree}, N_\mathrm{tree}]$ 树内部加载掩码；GDN 利用祖先矩阵在深度 $d$ 处精确截断 Neumann 级数的性质，配合二进制因式分解把串行步数压到 $\lceil \log_2(d+1) \rceil$，并复用 ReplaySSM 重放被接受路径。
- **实验结论**：主实验中 PASTree 相对自回归平均加速 4.50×（最高 5.30×），相对 DFlash-2 和 DDTree 平均加速 1.17× 和 1.14×；在长上下文、DGX Spark、混合 GDN、MoE、自训草稿、DSpark 和工具调用场景均展现出稳定收益，并把“树优于链”的 batch size 上限从 2 提升到 7。

未来值得关注的方向是把运行时树大小自适应（例如在容易任务或高 batch 负载下自动退化为链）与 CUDA graph 等生产框架机制兼容地集成起来——这与 PASTree 提升固定预算下选点质量和验证效率的能力正好互补。

> 本文参考自 [PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters](http://arxiv.org/abs/2612.38485v1)