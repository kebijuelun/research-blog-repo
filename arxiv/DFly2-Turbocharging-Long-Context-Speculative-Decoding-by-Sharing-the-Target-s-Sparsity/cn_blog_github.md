# DFly2：共享稀疏目标的缓存与位置选择，长上下文投机解码提速 62%–81%

长上下文模型（DeepSeek-V4、GLM-5、Hy4）为了躲开 dense attention 的二次方开销，纷纷转向**原生稀疏注意力**：每层只由训练好的 indexer 按当前 query 选出固定数量的位置来 attend。但给这些模型做投机解码（Speculative Decoding）加速的 drafter，却仍然沿用为 dense 模型设计的老范式——自建一份会随上下文增长的 KV cache。这篇腾讯的工作 **DFly2** 的思路非常直接：既然稀疏目标模型每一步都已经"选好缓存、选好位置"，drafter 干脆**白嫖这两份现成答案**，既不自建 cache，也不跑 scoring。效果是实打实的：在 DS-V4.1-Flash 上，接受长度比同配方训练的更强基线高 3.9%–10.5%（通用任务），长上下文与 agentic 任务（最长 128K）上拉开 10.0%–31.5%；高并发 serving 下 64K 负载吞吐提升 62% 和 81%。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DFly2-Turbocharging-Long-Context-Speculative-Decoding-by-Sharing-the-Target-s-Sparsity/dfy2-contents/figures/fig_teaser_both.png)

> 图解：三个目标模型（DS-V4.1-Flash、GLM-5.3-Flash、Hy4 flash）上，各 drafter 的平均接受长度 $\tau$ 与解码加速比（greedy、并发 1，T=0 与 T=1 并排）。图上方的小标签给出 DFly2 相对 DFlash$^\dagger$ / DSpark 中较强者的增益。可以看到 DFly2 在所有目标、所有负载族上都领先，且上下文越长优势越大。

## 背景：投机解码、块并行 drafter 与原生稀疏目标

先快速对齐三个概念。

**投机解码（Speculative Decoding）**是一个无损加速框架：小模型（drafter）一次猜 $\gamma$ 个 token，大模型（target）用一次前向验证，接受与自身分布一致的最长前缀，并补一个 bonus token。设平均接受长度为 $\tau$（$1 \le \tau \le \gamma+1$），每个 token 的延迟为

$$
T_{\mathrm{tok}} = \frac{T_{\mathrm{draft}} + T_{\mathrm{verify}}}{\tau}
$$

其中起草时间又可拆为与上下文无关的部分 $T_0$ 和对 $m$ 个上下文位置的注意力 $T_{\mathrm{attn}}(m)$：

$$
T_{\mathrm{draft}} = T_0 + T_{\mathrm{attn}}(m)
$$

所以提速的杠杆只有两个：把 $\tau$ 做大、把 $T_{\mathrm{draft}}$ 做小，而后者随上下文增长的唯一通道就是 $m$——**读多少位置，决定了长上下文下起草有多贵**。

**块并行 drafter（Block-parallel drafter）**一次前向填完整个 block。它拿"锚点 token + $\gamma$ 个 mask slot"作输入，slot 之间互相 attend，同时也 attend 上下文。关键问题是：这份上下文怎么送到 drafter 手里？无非三条路：

| 路径 | 上下文以何种形式进入 | drafter 是否有自己的上下文 KV |
| --- | --- | --- |
| 输入条件化（MTP、EAGLE） | 目标模型输入处的 hidden states | 每个位置都有 |
| KV injection（DFlash、DSpark） | 融合投影后的 $H_{\mathrm{ctx}}$ 进入每层的 K/V | 每个位置都有 |
| 读取目标模型的 cache（GliDe） | 目标模型已存好的 K/V，原地读取 | **没有** |

只有第三条路不给 drafter 增加任何 per-token 存储——这正是 DFly2 继承并进一步发扬的路线。

**原生稀疏目标（Natively sparse target）**。三个目标模型都基于 DeepSeek Sparse Attention（DSA）的某个变体：每个稀疏层用一个轻量 indexer 给所有前序位置 $s$ 打分 $I_{t,s}$，只对得分 top-$k$ 的位置做注意力：

$$
\mathbf{u}_t = \operatorname{Attn}\bigl(\mathbf{h}_t,\ \{\mathbf{c}_s \mid s \in \mathcal{S}_t\}\bigr), \qquad
\mathcal{S}_t = \bigl\{\, s \mid I_{t,s} \in \operatorname{Top-k}(I_{t,:}) \,\bigr\}
$$

这个选择 $\mathcal{S}_t$ 每个 query 都重新做、大小固定（released 模型中 512 到 2,048）。三个目标在"存什么"上又各不相同：DS-V4.1-Flash 像 YOCO 一样让 40 层中的 4 层存一份压缩 latent、其余层共享；GLM-5.3-Flash 把 11 个 DSA 层与 34 个线性注意力层交错排布；Hy4 flash 把稀疏层的索引分两阶段压缩。共同点是：**随上下文增长的 KV 已经很小，而且"缓存"和"选择"都是目标模型自身的一部分**——这就是后面一切的支点。

## 观察：drafter 的两个选择，答案都在目标模型身上

DFly2 不是拍脑袋设计出来的，而是先做了两组测量，把一个老问题拆成了两部分。drafter 面对上下文要做两个选择：用谁的 cache、读哪些位置。论文发现这两个选择的目标模型其实已经替它做好了。

### 自建 cache，贵的不只是显存

主流做法（DFlash、DSpark 及一众后继者）让 drafter 自己投影一份上下文 KV，这在系统层面带来四笔开销：

- **Prefill**：prefill-decode 分离部署下，drafter 必须在 prefill 实例上运行，对每个 prompt 位置做 injection 投影，再把 cache 搬到 decode 实例，拖慢首 token。
- **前缀缓存**：drafter 的 cache 投影自目标模型的 hidden states，而前缀缓存并不保存 hidden states。要么把它也缓存（挤占前缀缓存池），要么每次重建（把目标模型的缓存命中也打短）。在 DS-V4.1-Flash 上，它占掉每个缓存前缀**超过五分之二**的显存。
- **解码并发**：每个在途请求的 KV 都要驻留，$M$ 字节的显存池最多容纳 $M/(bL+f)$ 条长度为 $L$ 的请求（$b$ 为随上下文增长的每 token KV，$f$ 为固定状态）。目标模型越省，drafter 这份 cache 占比越大——DS-V4.1-Flash 上三个草稿层就让 $b$ 增加四分之三。去掉它，同一显存池在 32K 下能装**1.73 倍**的请求。
- **起草注意力**：固定预算（窗口或 top-$k$）的读取在任何上下文长度下只占解码步的 4%–6%；而全量读取在 4K 时同样便宜，到 128K 时涨到 14%–23%。

| 目标模型 | 目标模型 KV（每 token） | drafter 自建 cache | 增幅 |
| --- | --- | --- | --- |
| DS-V4.1-Flash | 4.4 KiB | 3.4 KiB | **1.76×** |
| GLM-5.3-Flash | 11.7 KiB | 3.0 KiB | 1.26× |
| Hy4 flash | 17.2 KiB | 3.4 KiB | 1.20× |

> 关键反差：目标模型压缩得越狠（DS-V4.1-Flash 的 4.4 KiB 最小），drafter 自建 cache 的相对负担就越重（1.76×）。这正是"用老范式套新模型"的系统性代价。

那么 DSpark 式的滑窗呢？窗口能找回大部分并发（32K 下 1.71–1.73×），但代价是**视野**：128 token 窗口只覆盖 32K 上下文的 0.4%。而且窗口长度被前缀缓存机制卡死——vLLM 每次命中后要重算最后 128 个 token 来恢复目标模型的滑动窗口，所以窗口想两头兼顾就不得超过 128 token。实测用 128/512 窗口训练的 DFlash，在长上下文上损失 3%–12% 的接受长度。滑窗只是缩小代价，并没有消除；而 KV sharing（直接读目标模型的 cache）能在**不损失视野**的前提下同时消除三笔开销。

### 读哪些位置？目标模型已经按 query 选好了

有界读取选位置只有两种方式：按位置选（滑窗，代价是视野）或按 query 选（效果好，但 scoring 开销随上下文增长，MagicDec 正是因此放弃了 top-$k$ 草稿）。但原生稀疏目标**每一步都已经在做 query-aware 的 scoring**——这就是 MagicDec 当年想要却付不起的选择，如今目标模型替 drafter 付过钱了。

### 最关键的一组测量：一次选择能撑起整个 block 吗？

这是整个方案的命门。drafter 开一个新 block 时，手里只有 anchor 前一个 token（第 $A-1$ 行）做出的选择 $\mathcal{S}_{A-1}$，却要把它用到 block 里所有 $\gamma$ 个 slot 上；而每个后续 token 的 query 理论上各不相同。论文在 DS-V4.1-Flash 上用 15.8 万个长上下文 block 做了测量，定义 top-$k$ 质量覆盖率：

$$
\mathrm{Cov}(t) = \sum_{s \in \mathcal{S}_{A-1}} p_t(s) \;\Big/\; \sum_{s \in \mathcal{S}_t} p_t(s)
$$

即"提前一步做的选择"握住了"第 $t$ 行自己会选的位置"的多少质量占比（分母是任意 512 个位置能握住的上限，故 $\mathrm{Cov}(t) \le 1$）。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DFly2-Turbocharging-Long-Context-Speculative-Decoding-by-Sharing-the-Target-s-Sparsity/dfy2-contents/figures/fig_coverage_triptych.png)

> 图解：DS-V4.1-Flash 上的 top-$k$ 质量覆盖率。(a) 对 slot 与层取平均，色带跨越不同上下文长度：共享选择接近九成，而同尺寸的滑窗不到五分之一；(b) 预算 512、各 slot 独立刻度：沿 block 缓慢衰减，最深层的最后一个 slot 仍保住约八成，远高于窗口在任何 slot 的水平（窗口只有 0.13–0.17）；(c) 同 (b) 但按 (a) 的方式平均：上下文越长，共享选择相对窗口的领先越大——因为目标模型的选择散布在整个上下文里，而窗口能盖住的部分越来越少。

为什么这个选择如此"耐放"？论文做了一个很漂亮的探针实验：把第 $A-1$ 行的 query 直接旋转到后面的行，其 top-512**完全不变**（全部 72 个 slot×层×上下文组合）。原因是 indexer 的 query 能量几乎全在 RoPE 的低频分量上，平移几个位置几乎不动它。真正随位置变化的是 query 的**内容**，而内容一次只变一个 token——目标模型的注意力是缓慢漂移，而不是跳变。所以这个衰减只取决于"离 block 开头有多远"，而与上下文有多长无关。这也解释了为什么共享选择在长上下文上的相对优势会扩大。

### 小结

drafter 的两个选择最终都指回目标模型：cache 用目标的（免除 prefill、前缀缓存、并发三笔账），位置也用目标 indexer 选好的（有界、query-aware、视野覆盖全上下文）。两组观察合起来，就是 DFly2 的两个机制。

## 方法：DFly2 的五个零件

DFly2 是一个三层 block-parallel drafter，每层与目标模型的一个 DSA 层**配对（paired layer）**，一次前向填完一个 block。它的核心口号是：上下文从哪来、读哪里、初始权重是什么，全部由这一对一配对一次定死。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DFly2-Turbocharging-Long-Context-Speculative-Decoding-by-Sharing-the-Target-s-Sparsity/dfy2-contents/figures/fig_method_overview.png)

> 图解：DFly2 总体架构。三个草稿层各自配对目标模型的一个 DSA 层（DS-V4.1-Flash 上为第 28/32/36 层），读取该层已经缓存的 KV，位置也是该层 indexer 选出的那批。运行时只有 latent KV 与位置索引在两者之间流动。

### KV sharing：读目标模型的 cache，自己一份都不存

DFlash/DSpark 在 block 之前要做 KV injection：把每个位置投影成 drafter 自存的 key/value。DFly2 改为直接读配对目标层已缓存的 latent：

$$
(X_i,\, Y_i) = \bigl( W^{UK}_{i}\, \mathbf{C}^{L_i}_{\mathcal{R}_i} ,\; W^{UV}_{i}\, \mathbf{C}^{L_i}_{\mathcal{R}_i} \bigr)
$$

其中 $\mathbf{C}^{L_i}_{\mathcal{R}_i} = \{\mathbf{c}^{L_i}_{s}\}_{s \in \mathcal{R}_i}$ 是目标层 $L_i$ 在位置集 $\mathcal{R}_i$ 上持有的 latent。block 内部，drafter 仍用 down-projection $W^D_i$ 压缩自己的 $\gamma$ 个 slot，于是每层最终的 K/V 是"上下文 + block"两段 latent 拼接后投影：

$$
K_i = W^{UK}_{i}\bigl[\, \mathbf{C}^{L_i}_{\mathcal{R}_i} \;;\; W^{D}_{i} H_{\mathrm{blk}} \,\bigr], \qquad
V_i = W^{UV}_{i}\bigl[\, \mathbf{C}^{L_i}_{\mathcal{R}_i} \;;\; W^{D}_{i} H_{\mathrm{blk}} \,\bigr]
$$

注意所有权重要素：目标模型只出 $\mathbf{C}^{L_i}_{\mathcal{R}_i}$，所有投影矩阵都是 drafter 自己的、需要训练。drafter 对上下文**不存任何东西**，于是前面三笔系统开销按设计全部消失：不用占 prefill 实例、不影响目标模型的前缀缓存命中、不消耗解码并发。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DFly2-Turbocharging-Long-Context-Speculative-Decoding-by-Sharing-the-Target-s-Sparsity/dfy2-contents/figures/fig_method_sharing.png)

> 图解：(a) DFlash 与 DSpark 自建 KV（全量或滑窗），而 DFly2 在目标模型的 top-$k$ 位置上直接读目标模型的 KV——读取量 $m$ 不随上下文增长；(b) 运行时只有 latent KV 和位置选择两样东西从目标模型流向 drafter，因此 drafter**不需要 indexer**。右侧标注提示配对层还带着初始权重这个"第三份礼物"。

另外一个细节值得品味：三个配对层各自选的位置并不相同，所以 drafter 的三个层看到的是上下文的**多个不同视角**，而不是同一个视角复制三遍——消融实验证实这一点有实际价值。

### Index sharing：位置也用目标模型 indexer 的答案

草稿层读哪里，就完全等于它的配对层读哪里：

$$
\mathcal{R}_i = \mathcal{S}^{(L_i)}_{A-1} \cup \mathcal{N}, \qquad m = |\mathcal{R}_i|
$$

$\mathcal{S}^{(L_i)}_{A-1}$ 是配对层 indexer 在第 $A-1$ 行打出的 top-$k$，$\mathcal{N}$ 是 anchor 之前的近邻窗口（near window）。两组都是目标模型结构所固定的大小，所以**drafter 每一步读的位置数 $m$ 不随上下文增长**——上一节的测量保证了"提前一步的选择"足以服务整个 block。

不同目标模型的两项组成不同，DFly2 一概照单全收、无需调参：

| 目标模型 | 配对层 $L$ | Top-$k$ | 近邻窗口 | 每步读取位置数 |
| --- | --- | --- | --- | --- |
| DS-V4.1-Flash | [28, 32, 36] | 512 | 128 | 646 |
| GLM-5.3-Flash | [35, 39, 43] | 512 个"四连位置池" | --（已被 top-$k$ 覆盖） | 2,054 |
| Hy4 flash | [33, 37, 41] | 2,048 | --（已被 top-$k$ 覆盖） | 2,054 |

> GLM-5.3-Flash 的 indexer 按"相邻四个位置一组"打分，同样的 $k$ 实际覆盖数倍的位置。窗口一项标 "--" 是因为在 GLM 与 Hy4 上，近邻位置本来就落在 top-$k$ 可选的 latent 集合内，窗口不额外增加位置。

这个设计最聪明的地方在于零迁移成本：因为 drafter 读的完全是目标模型原生的选择，三种架构差异巨大的目标模型共用同一套设计，**"读什么"没有任何需要手调的旋钮**。

### 从目标模型初始化：一次配对定三件事

配对层还给草稿层提供初始权重——于是**读什么（cache）、读哪里（index）、从哪出发（weights）**由同一个配对一次定死。Attention 侧直接复制配对层的结构与其权重 $W^{\star}_{i}|_{\mathrm{init}} = W^{\star}_{L_i}$（$\star$ 遍历 $DQ, UQ, D, UK, UV, O$），Norm 一并复制，之后再训练。FFN 侧则随机抽取配对层 routed experts 的一个子集初始化：

$$
\theta^{\mathrm{exp}}_{i}\big|_{\mathrm{init}} = \theta^{\mathrm{exp}}_{L_i}[\mathcal{E}_i], \qquad
\mathcal{E}_i \sim \operatorname{Unif}\bigl\{\, \mathcal{B} \subseteq \mathcal{E}^{L_i} : |\mathcal{B}| = E \,\bigr\}
$$

只随机"选哪些 expert"，权重仍是目标模型的；每个被抽中的 expert 保留自己的 router 行和 correction bias，shared expert 与 post-attention norm 整份复制。

这里有一个与 Index sharing 呼应的妙处：在原生稀疏目标上，$W^{DQ}_{L_i}$ 同时还喂给 indexer 的 query——所以复制注意力权重时，**目标模型与其 indexer 共享的 query latent 也被一并继承下来**。即便 drafter 不带 indexer，它的 query 也天然生活在"产生那份 top-$k$ 选择"的 query 空间里。博主认为这才是"初始化"这条线的真正增量：Orthrus 早已有"从目标模型初始化投影矩阵"的做法，但配合 Index sharing，这份复制才让草稿 query 与所复用的选择从一开始就对齐。

### Last-layer hidden injection：补上 cache 够不到的那份状态

目标模型的最后一层 hidden state 只去 LM head 和 MTP 层，没有任何 cache 保存它——但它是目标模型"生成 anchor 时的状态"，MTP 头正是从它出发起草的。DFly2 像目标模型的 MTP 层一样，把它与 anchor 的 embedding 融合，通过一个**初始为零的门控**加到 anchor 槽位上。代价极小：分离部署下每请求只多传一个向量。

### Intra-block correction：起草途中回头重读上下文

传统的块内 correction（如 TreeFlash 的 hidden correction）只能"在槽位已有信息的基础上修修补补"——"第 3 行的值是"这种草稿没法靠它找回丢失的数字。DFly2 在此之上加了两路会**回到上下文**的注意力：

$$
\mathbf{h}_k \leftarrow \mathbf{h}_k + \mathrm{SwiGLU}(\mathbf{z}_k) + W^{O}_{c}\bigl[\, \operatorname{Attn}(\mathbf{q}_k, \mathbf{C}^{L_i}_{\mathcal{R}_i}) + \mathbf{g}_k \odot \operatorname{Attn}(\mathbf{q}_k, \mathbf{h}_{0:k}) \,\bigr]
$$

其中 $\mathbf{z}_k = [\,\mathrm{Norm}(\mathbf{h}_k)\,;\, \mathrm{Norm}(\mathrm{Emb}(y_{k-1}))\,]$ 是继承自 TreeFlash 的那对输入，第一项 attention 重读共享上下文，第二项（带 per-head 门控 $\mathbf{g}_k$）读 block 内前缀。妙的是这**不需要任何额外存储**——上下文本来就是目标模型的 cache。输出投影 $W^O_c$ 与门控同从零初始化，起步时退化为纯继承版。这也是整个起草步中唯一的串行部分。

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DFly2-Turbocharging-Long-Context-Speculative-Decoding-by-Sharing-the-Target-s-Sparsity/dfy2-contents/figures/fig_method_correction.png)

> 图解：块内 correction。(左) 信息如何在 block 的 slot 之间逐槽流动；(右) 第 $k$ 个 slot 的修正细节：它由自己的 hidden state 与前一个槽位起草出的 token 共同驱动，在继承的 SwiGLU 更新之外，再读一次共享上下文与块内前缀。

### 训练：单阶段、按依赖加权

只训练 drafter 自身参数。目标函数是单阶段的 LK 蒸馏损失，每个 slot 匹配目标模型在该处的分布，slot 间按 D-PACE 权重（从该 slot 起还期望接受的 token 数，无梯度）加权：

$$
\mathcal{L} = \frac{\sum_{k=1}^{\gamma} w_k\, \ell_k}{\sum_{k=1}^{\gamma} w_k}, \qquad
\ell_k = \lambda_k \operatorname{KL}(p_k \| \hat{p}_k) + (1-\lambda_k) \operatorname{TV}(p_k, \hat{p}_k)
$$

一个工程细节：serving 时选择来自 verify pass，训练时没有 verify pass，就用配对层 indexer 的冻结副本重算一遍——保证训练与推理看到**完全相同的 latent 和位置**。

## 实验：收益随上下文变长而扩大

### 设置

三个目标模型：DS-V4.1-Flash、GLM-5.3-Flash、Hy4 flash，稀疏注意力的实现各不相同。所有 drafter 都是三层、各 128 个 routed experts（总量 6B–14B，每 token 激活 0.4B–1.1B），复用目标模型的 embedding 与输出头。基线覆盖自建 cache 的两种形态：**DFlash**（全量上下文 cache）和 **DSpark**（滑窗），另有 DFlash$^\dagger$（DFlash 被限制在与 DSpark 相同的窗口内）。三个基线都由作者用与 DFly2**完全相同的数据、配方、步数**自训，规模相差不超过 2%——对比非常干净。

基准分三族：通用（DeepSpec 附带的评测集，主表报告 GSM8K、MATH-500、AIME25、MBPP、HumanEval、LiveCodeBench、MT-Bench 七个）、长上下文（LongSpec 32K、CodeSpan 64K、LongSWE-Bench 128K）、agentic（AgentLongBench、MemoryAgentBench、BFCL-v3、SWE 64K）。训练数据 DFly-SFT 含约 99 万条对话、74 亿 token，样本上限 32,768，61.6% 带显式推理链、34.9% 超过 8K token——长上下文在训练中就被覆盖到了。所有投机方法共享 $\gamma = 5$，跑在 vLLM 上。

### 接受长度：所有 18 个格子全胜

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DFly2-Turbocharging-Long-Context-Speculative-Decoding-by-Sharing-the-Target-s-Sparsity/dfy2-contents/figures/fig_decode_concurrency.png)
![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DFly2-Turbocharging-Long-Context-Speculative-Decoding-by-Sharing-the-Target-s-Sparsity/dfy2-contents/figures/fig_drafting_share.png)

> 图解（对应原论文 Figure 4 的两个子图）：(a) 32K 上下文下的解码并发估计，以"自建全量 cache = 1×"为基准——去掉 drafter 自建 cache（KV sharing）可回到 1.73×，滑窗能接近这个数但要以牺牲视野为代价；(b) 服务器实测的每步起草耗时占比：固定预算的读取（窗口或 top-$k$，图中色带）在任何上下文长度下仅占解码步的 4%–6%，而全量读取从 4K 时的同等水平一路涨到 128K 的 14%–23%，负载越重涨得越快。这正是 Index sharing"有界读取"价值的直接证据。

**通用负载**上，DFly2 在全部 18 个"目标×基线×格子"组合中接受长度最高，比更强的基线 DSpark 高 3.9%–10.5%。短文本上各家差异天然不大：把 DFlash 限制到 128（Hy4 上 512）token 窗口，接受长度最多只差 2%——自建仓库存多少，在短文本上无关痛痒。

**长上下文与 agentic 负载**才是真正的分野。DFly2 相对更强基线的优势拉大到 10.0%–31.5%。两个基线恰好各踩一个坑：滑窗看不到窗外；全量 cache 则在训练长度之外崩溃——Hy4 flash 上 prompt 超过 32K 后 DFlash 的接受长度跌到每步仅 1.08 个 token，还不如不投机。而 DFly2 读的是目标模型稀疏 indexer 的选择：能触及上下文任意位置、大小固定、不受训练长度限制，所以它**继承了目标模型自身的长度泛化能力**。一个直观的佐证：agentic 负载的 prompt 普遍更长，DFly2 的平均接受长度与通用负载的差距在各目标各温度下都不超过 4%，而 DSpark 要掉 11%–21%。

### 吞吐：prefill 零开销 + 更高的接受长度

接受长度优势直接兑现为速度。并发 1 下，相对更强基线，DFly2 在通用族上解码快 2%–6%，长上下文族快 6%–18%，agentic 族快 12%–30%。

更有说服力的是端到端数字：DFlash 的两个变体在 DS-V4.1-Flash 上因为要自建 cache，首 token 时间最多翻一倍，在 agentic 集上**端到端比不投机还慢**。DFly2 在 prefill 侧什么都不加，长 prompt 上的优势因此有两个来源——解码更快 + prefill 无额外开销。

![Figure 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DFly2-Turbocharging-Long-Context-Speculative-Decoding-by-Sharing-the-Target-s-Sparsity/dfy2-contents/figures/fig_concurrency_long.png)

> 图解：DS-V4.1-Flash 高并发扫描。横轴为每用户解码速度，纵轴为整个部署的吞吐（注意是部署级而非 per-GPU），每个点标注并发数。三条负载曲线（通用短文本、CodeSpan 64K、SWE 64K）上，DFly2 的曲线在每个并发水平都压在所有基线之外，且差距不随 batch 增大而收敛。虚线指引给出同口径对比：与 DSpark 保持相同每用户速度时，DFly2 吞吐在短文本上高 28%，在两个 64K 集上分别高 62% 和 81%；保持相同吞吐时，每用户解码快 15%–24%。

### 消融：把"共享"拆开看，谁买了收益？

这组消融相当诚实，也值得每个做 drafter 的人细读：

| drafter 读取内容 | Gen. | Long | Agen. | Gen. | Long | Agen. | Gen. | Long | Agen. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **完整 DFly2** | **3.57** | **3.62** | **3.75** | 3.56 | 3.67 | **3.91** | **3.36** | **3.46** | 3.76 |
| 去掉近邻窗口 $\mathcal{N}$ | 3.45 | 3.50 | 3.63 | **3.57** | **3.68** | 3.86 | **3.36** | 3.45 | **3.77** |
| 去掉目标模型的 top-$k$ | 3.14 | 2.76 | 2.95 | 3.42 | 3.10 | 3.34 | 3.31 | 3.12 | 3.13 |
| 不共享（自建 cache，同样近邻窗口） | 3.46 | 3.34 | 3.37 | 3.46 | 3.18 | 3.43 | 3.32 | 3.14 | 3.17 |

> 三个目标模型（列组依次为 DS-V4.1-Flash / GLM-5.3-Flash / Hy4 flash）上的平均接受长度 $\tau$。加粗为该列最优。

三个结论：

1. **买收益的是 Index sharing，不是 KV sharing。** 拿掉目标模型的 top-$k$ 是最大的单项损失，而且在长上下文族上的损失是通用族的 2–6 倍——窗口在短文本上勉强够用，真正扛起长上下文的是"目标模型选位置"这件事本身。反过来，在 GLM-5.3-Flash 上以同等 128 位置读取量对比，自建 cache 的 drafter 接受长度反而**略高**（最多 3%）。也就是说 KV sharing 对接受长度几乎中性，它的回报全部体现在系统成本上（prefill、前缀缓存、并发）。博主很欣赏作者没有把这个结果粉饰成"共享全面更优"。
2. **近邻窗口在 DS-V4.1-Flash 上值约 3%，在另两个目标上为零。** 原因前面说过：DS 的近邻窗口维护在一套独立的 latent 上，top-$k$ 够不到；GLM 与 Hy4 的近邻位置本就在 top-$k$ 的可选集合内。
3. **配对层的选择有讲究。** 把配对从带 indexer 的第 28/32/36 层挪到相邻的 37–39 层（后者直接复用第 36 层的选择，三个草稿层等于读了同一个视角），代价是 4.6% 且 12 个格子全部下降。在共享一份 cache 的目标模型上，**要配对"自己有 indexer"的层**，让每个草稿层拿到目标模型注意力的不同切面。

初始化两半（attention 复制 / FFN 复制）各自贡献约 1.1%–1.6%，大致相当；drafter 自己加的两样零件也都物有所值——去掉 correction 的两路 attention 读损失 2.8%，去掉 last-layer injection 损失 1.6%，而这两路读在 tp8 引擎上平均只占一步解码耗时的不到 1%。

### 分析：目标模型的 top-$k$ 几乎已经是全部

最后一个问题是：只读目标模型的 top-512，会不会太少？DS-V4.1-Flash 沿用了 YOCO 的"一份 latent 全层共享"，所以它的**五个** indexer 都指向 drafter 读的那份 cache——这等于送给 drafter 一组独立训练的"选择器 ensemble"。论文沿三个维度把读取放宽：更早的行（hist-2/hist-3）、更多层（五个 indexer 的并集）、每行更大预算（top-1024/2048）。

![Figure 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/DFly2-Turbocharging-Long-Context-Speculative-Decoding-by-Sharing-the-Target-s-Sparsity/dfy2-contents/figures/fig_candidate_expansion_grid.png)

> 图解：DS-V4.1-Flash 上的 top-$k$ 质量召回率（读取集合对每个 slot 自己的 top-512 的 index-score 覆盖占比，上限 1）。DFly2 的原生读取（anchor 前一行 top-512）平均已召回 0.80；加历史行、跨层并集、加大预算三条线缓慢爬升，历史行的"每增加一个位置的召回收益"约为另两条的两倍。即便读到 2.6K 位置，召回也只到 0.91——边际收益很小，而代价极低（2K 位置仅增加 0.19% 的步耗时，对比全量读取在 128K 的 14%–23%）。

结论：放宽读取带来的接受长度提升非常有限——长上下文族上"跨层并集+3 行历史"比 DFly2 原生读取高 2.6%（agentic 高 2.4%），与"读全部 16K 候选块"的 2.7% / 1.9% 基本持平；通用族上因起草时上下文平均不到 2K 位置，差异 ≤0.3%，已落入运行间波动。**目标模型的 top-$k$ 几乎握住了 drafter 能用到的全部信息**，YOCO 式共享 cache 打开的扩展维度只是把剩余的一小角捡回来。

## 总结

- **问题**：原生稀疏长上下文模型上的投机解码 drafter，仍在用为 dense 模型设计的范式自建上下文 KV，代价远超显存本身——prefill 部署、前缀缓存命中、解码并发三处同时受损。
- **洞察**：稀疏目标模型每一步都已在为自己的注意力选好缓存和位置，这两份选择 drafter 可以**直接复用，零 scoring、零存储**；测量表明提前一步做的选择在 block 内覆盖率近九成，远高于同尺寸滑窗的不足两成。
- **方法**：DFly2 = KV sharing（读配对目标层缓存的 latent）+ Index sharing（读该层 indexer 选定的 top-$k$ 位置与近邻窗口），再从配对层初始化权重（顺带继承共享 query latent），补上 last-layer hidden injection 与块内 correction，训练用按接受长度加权的 LK 蒸馏。
- **结果**：三个架构各异的目标模型上接受长度全面领先同配方基线，通用负载高 3.9%–10.5%，长上下文与 agentic（至 128K）高 10.0%–31.5%；高并发下 64K 负载吞吐提升 62% 与 81%，且 prefill 零额外开销。
- **消融的诚实教训**：接受长度收益来自 Index sharing，KV sharing 的收益在系统侧；目标模型的 top-$k$ 已接近信息上限，读更多位置边际收益极小。

展望：这套"跟着目标模型的稀疏性走"的设计天然依赖目标模型具备 query-aware 的稀疏注意力与可复用的压缩 cache；对于仍用 dense attention 的模型，这条路并不直接适用。但它提示了一个更一般的方向——**推理加速的子系统应当尽可能复用目标模型已经为自身注意力付过费的信息**，而不是另起炉灶再算一遍。

> 本文参考自 [DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity](http://arxiv.org/abs/2611.34776v1)