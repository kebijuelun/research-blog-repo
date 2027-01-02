# GliDe & CaPE：复用目标模型 KV 缓存，低成本加速投机解码

大语言模型逐 token 自回归生成时延高，投机解码（Speculative Decoding, SD）用小草稿模型先猜、大模型并行验证来做无损加速，但草稿模型“猜得准不准”和“猜得快不快”始终互相牵制。本文提出两个改动很轻的方案：草稿模型 **GliDe** 直接复用目标模型上一轮验证时留下的 KV cache，扩展机制 **CaPE** 按草稿模型的置信度动态补充候选 token。在 Vicuna 系列模型上，GliDe 单独带来最高 **2.17x** 的实际墙钟加速，叠加 CaPE 后最高达到 **2.61x**。单用 GliDe 时，草稿模型接受率普遍在 **55%~69.3%**，预期加速比最高 **2.24x**，而自身运行耗时只占目标模型的 **5.5%~6.8%** 左右。

## 背景与动机：投机解码为什么有时不快

投机解码里有两个角色：能力强但慢的目标模型 $\mathcal{M}_T$，以及快但能力弱小的草稿模型 $\mathcal{M}_D$。给定前缀 $x_{\le t}$，草稿模型先自回归提出 $\gamma$ 个候选 token（称为 proposal），目标模型再一次性并行验证。验证接受前 $n$ 个（$0 \le n \le \gamma$）候选，并额外“免费”给出第 $n+1$ 个正确 token $x'_{t+n+1}$，拼接后进入下一轮。

关键在于，只要采用合适的接受策略（speculative decoding 对应贪心解码，speculative sampling 对应随机采样），最终输出分布与直接跑目标模型完全等价。这就是投机解码“无损”的底气。

衡量加速效果，论文用了三个核心指标：

- **接受率 $\alpha$**：草稿 token 被目标模型接受的概率。speculative sampling 下它等于 $\mathbb{E}_{x \sim p_D(x)} \min(p_T, p_D)$，与硬件无关，适合公平比较。
- **成本系数 $c$**：草稿模型单次运行耗时与目标模型单次运行耗时之比。
- **预期加速比 $\mathbb{E}(\text{Spd.})$**：给定提案长度 $\gamma$ 时的理论墙钟收益，公式为：

$$
\mathbb{E}(\text{Spd.}) = \frac{1 - \alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)}
$$

从这个公式一眼就能看出矛盾所在：想让 $\alpha$ 高，通常得把草稿模型做大，但 $c$ 跟着涨；像 LLaMA-160m 这种 12 层的小模型，参数不算大却因为层数深、串行计算多，$\mathbb{E}(\text{Spd.})$ 反而跌破 1（越加速越慢）。

前人主要沿两条路改进：一是对齐草稿与目标分布，比如蒸馏（DistilSpec、Online Speculative Decoding）或自投机解码；二是一次提出多个候选序列，比如 SpecInfer 用多个草稿模型，Medusa 用多个预测头做非自回归（Non-Autoregressive, NAR）生成。前者训练开销不小，后者要么工程复杂，要么像 NAR 那样牺牲候选序列的流畅度。

这篇论文换了一个视角：草稿模型不是独立的小语言模型，而是大模型的“提案助手”。既然目标模型每次验证都会把前缀的 Key/Value 算好留在显存里，草稿模型为什么不直接拿来用？另外，论文还观察到草稿模型的预测置信度（最大预测概率）和 token 被接受的概率高度正相关。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/figure/tt.png)

> 图解：左图（a）对比普通投机解码与 GliDe 的草稿方式——GliDe 在草稿模型中引入 cross-attention 去读取目标模型的 KV cache；右图（b）展示预测置信度与接受率的关系，横轴方向的置信度越高，被目标模型接受的概率也越高，呈现明显正相关。这条曲线正是后面 CaPE“按置信度分配候选名额”的依据。

## GliDe：让草稿模型“瞥一眼”目标模型的 KV cache

### 架构设计：插入一层 Cross-Attention

GliDe（Glimpse Draft Model，名字取自“catch a glimpse”）的改动非常直观：在草稿模型每个 Transformer 层的 **self-attention 和 FFN 之间，插一个 cross-attention 子层**。草稿模型从零开始训练，目标模型参数全程冻结。

为什么用 cross-attention，而不是直接把草稿模型 self-attention 的 KV 换成大模型的？作者在早期实验里试过直接替换，效果不好，因为大模型和小模型的 KV 表征分布不一致；保留草稿模型自己的 self-attention，再用 cross-attention 去“查询”外部信息，和机器翻译里 Encoder-Decoder 的做法一致，收敛更稳。

具体数据流如下。假设上一轮目标模型验证后接受至 $x_{t-1}$ 并生成 $x_t$，系统只保留到 $t-1$ 的 KV cache，丢弃被拒绝 token 的 KV cache。本轮草稿模型已经提出 $x_{t+1}$ 到 $x_{t+i-1}$，正准备预测第 $t+i$ 个 token。此时草稿模型只有位置 $t$ 到 $t+i-1$ 的表示可以当 query，而目标模型的 KV cache 只覆盖到 $t-1$——作者把这称为 **KV cache 延迟（KV cache delay）**。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/figure/glide.png)

> 图解：GliDe 整体结构。左侧是目标模型的验证过程，灰色方块代表被拒绝并丢弃的 KV cache，保留下来的部分供下一轮使用；右侧是草稿模型的单层结构，在 self-attention 与 FFN 之间插入橙色的 cross-attention 层，用草稿模型当前步的表示去 attend 目标模型留下的 KV cache。

设目标模型有 $h$ 个注意力头，第 $l$ 层第 $j$ 个头的 KV 为 $K^{l,j}, V^{l,j} \in \mathbb{R}^{(t-1) \times d_k}$；草稿模型第 $m$ 层 self-attention 对位置 $t$ 到 $t+i-1$ 的输出为 $H^m \in \mathbb{R}^{i \times d_D}$。先用可学习矩阵 $W_j \in \mathbb{R}^{d_D \times d_k}$ 把 $H^m$ 投影成与目标模型维度匹配的 query：

$$
Q^{m,j} = H^m W_j
$$

随后做标准的多头交叉注意力，把拼接后的结果映射回 $d_D$ 维（$W^O \in \mathbb{R}^{h d_k \times d_D}$），再送入草稿模型的 FFN：

$$
\text{MultiHead}(Q^m, K^l, V^l) = \text{Concat}(\text{hd}_1, \dots, \text{hd}_h) W^O, \quad \text{hd}_j = \text{SoftMax}\left(\frac{Q^{m,j} (K^{l,j})^{\top}}{\sqrt{d_k}}\right) V^{l,j}
$$

还有一个细节：草稿模型层数远少于目标模型，该读哪一层的 KV？GliDe 采用 **从顶部往下对齐** 的策略，第 $m$ 层草稿对应目标模型的第 $l = N_T - N_D + m$ 层（$N_T, N_D$ 分别为目标与草稿层数）。直觉是越靠近顶层的表征上下文信息越充分、越接近最终预测。这一映射很务实：既避开了底层偏局部的语法特征，也为后面“深层 KV 更好”的消融实验埋下伏笔。

### 训练技巧：Block-wise Attention Mask 模拟 KV 延迟

推理时存在 KV cache 延迟——预测当前块时，目标模型 KV cache 只到上一轮验证结束的位置。如果训练时直接让草稿模型看到全部前缀的目标 KV，训练和推理就不一致了。

为此作者设计了 **块级注意力掩码（Block-wise Attention Mask）**：把训练序列切成固定长度 $L$ 的块（实验中 $L=5$，正好对应提案长度 $\gamma=5$）。当预测第 $i$ 块中的 token $x_j$ 时，cross-attention 只能看到第 $1$ 到第 $i-1$ 块的目标 KV cache，看不到当前块的目标 KV：

$$
\text{Mask}_\text{Block}(A_{jk}) =
\begin{cases}
A_{jk}, & \text{if } \text{block}(j) > \text{block}(k) \\
-\infty, & \text{otherwise}
\end{cases}
$$

这个掩码只加在训练时的 cross-attention 上，推理时不需要（推理时显存里天然只有旧前缀的 KV）。它保证模型学到的就是“在只有旧 KV 可用的条件下尽力猜新 token”，没有出现训练-推理的信息泄漏错位。

### 宽而浅的草稿模型：层数贵，宽度便宜

草稿模型该多深多宽？作者从 LLaMA-68m（2 层、隐藏维 768）出发做网格搜索，发现 **减少层数比加大宽度更划算**。原因是 Transformer 层与层之间必须串行执行，而同一层里的隐藏维度计算可以并行。哪怕是把 12 层的 LLaMA-160m 拿来做草稿，也可能因为串行层太多把整体解码拖慢。

最终配置是：隐藏维度 $d_D$ 统一设为 **4096**；7B 和 13B 目标模型配 **1 层** 草稿（GliDe-47m），33B 目标模型配 **2 层** 草稿（GliDe-71m）。目标模型小于 33B 时单层最优，33B 时两层最优，具体曲线见附录实验部分。

## CaPE：按置信度动态扩展候选前缀

解决了“单条提案猜得准”的问题，下一个想法自然是：能不能让草稿模型一次多给几个候选，提高每轮接受的长度？难点在于怎么扩展才不拖慢草稿模型本身。

### 提案扩展：置信度越低，候选越多

标准提案是一条贪心解码出的序列 $(x_{t+1}, \dots, x_{t+\gamma})$。CaPE（Confidence-Aware Proposal Expansion）给每个位置的 token $x_{t+i}$ 配一个 **扩展集合** $\mathcal{X}_i = \{x'_{t+i, j}\}_{j=1}^{K_i}$，里面放同一位置上概率仅次于 top-1 的其他候选 token。

集合大小 $K_i$ 由置信度 $p_i = \max p_D(\cdot \mid x_{<t+i})$ 决定。因为置信度和接受率正相关，高置信度的位置没必要多给候选，低置信度的位置才值得多“押几个宝”。论文采用的分档函数为：

$$
K_i = S(p_i) =
\begin{cases}
7, & p_i \in (0, 0.3] \\
5, & p_i \in (0.3, 0.6] \\
3, & p_i \in (0.6, 0.8] \\
1, & p_i \in (0.8, 1]
\end{cases}
$$

这个机制有两个非常关键的工程性质：

- **零额外草稿前向**：挑出 top-$K_i$ 只是对当前步已经算好的 logits 分布做一次排序选取，草稿模型照常一口气自回归生成后面的 $\gamma$ 个 token。扩展集合里的 token **不会** 拿去继续预测后续位置。
- **不是 Beam Search 的树分叉**：Beam Search 会把每个高分候选都展开成新分支继续跑，候选数呈树状膨胀，还伴随大量特征拷贝和分数排序；CaPE 只是“主干贪心序列 + 每个位置挂几个候补”，主干只有一条。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/figure/cape.png)

> 图解：CaPE 流程概览。先由自回归草稿模型生成一条主提案，再根据各位置置信度决定扩展集合大小（低置信度多给候选，高置信度少给），把扩展 token 附在提案后面，最后送入目标模型做并行验证。

### 验证机制：线性化 + 定制因果掩码

验证时，CaPE 借鉴 SpecInfer / Medusa 的 token tree 验证思想，把扩展提案 **线性化** 成一条长度为 $\beta$ 的序列 $\mathcal{P}$：前 $\gamma$ 个是原始主提案，后面的全部是各位置扩展集合里的 token。

接着送入目标模型一次并行前向，配合一个特殊的因果掩码，保证每个候补 token 只能看到“主提案中排在它所属位置之前的 token”以及它自己，而主提案里的 token 看不到任何候补 token。设 $\text{pos}(i)$ 把扩展 token 映射回它所属的主提案位置 $j$（即 $x_{t+i} \in \mathcal{X}_j$ 时 $\text{pos}(i)=j$），掩码定义为：

$$
\text{mask}_{\textsc{CaPE}}(A)_{ij} =
\begin{cases}
A_{ij}, & \text{if } j \le \gamma \text{ and } \text{pos}(i) > j \\
A_{ij}, & \text{if } i = j \\
-\infty, & \text{otherwise}
\end{cases}
$$

这样目标模型在一次验证里，只要主提案在某个位置被拒，就有机会直接命中该位置的扩展候选，从而多接受一个 token。CaPE 每步最多验证的 token 数上限设为 **32**，只有 Medusa（64 个）的一半。

## 实验设置与核心结果

### 实验配置

- **目标模型**：Vicuna-7B / 13B / 33B，以及 Mistral-7B-Instruct-v0.1。对比草稿基线包括 LLaMA-68m、LLaMA-160m（来自 SpecInfer）和 LLaMA-45m。
- **训练数据**：先在 SlimPajama-6B 上预训练草稿模型，再在 ShareGPT 上做 SFT 微调。训练用标准交叉熵损失，目标模型冻结。
- **训练成本（附录细节）**：7B/13B 配单层 GliDe，用 8 张 H800（ZeRO-2）分别训约 **7 小时** 和 **10 小时**；33B 配双层 GliDe，用 16 张 H800（ZeRO-3）训约 **100 小时**。batch size（含梯度累积）为 64，学习率 5e-4，AdamW 优化器，预训练和 SFT 各只训 1 个 epoch。所有推理均在单张 H800 上以 fp16 运行。
- **评测集与指标**：GSM8K（数学推理）、Finance-Alpaca（金融问答）、Spider（Text-to-SQL）、Code-Search-Python（Python 代码生成）用于评测 GliDe 的接受率与预期加速比；MT-Bench 用于评测 GliDe 与 CaPE 的实际墙钟速度。
- **两组实验协议**：评测 GliDe 单模型时设 $\gamma=5$，用 speculative sampling，不做提案扩展；评测 GliDe+CaPE 时对齐 Medusa，采用 speculative decoding、batch size = 1 和树注意力验证。

### 消融：目标模型的 KV cache 到底有多大用

作者先做了一个干净的对照：把 GliDe 里的 cross-attention 子层全部删掉，得到结构其余部分完全一样的 Vanilla Drafter。两者都只用一半 SlimPajama-6B 数据预训练、再用 ShareGPT 微调，以控制训练成本。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/finalFigure/ablation_GLIDE.png)

> 图解：GliDe 相对 Vanilla Drafter 在四个数据集上的接受率提升幅度（图中橙色部分为提升量）。在 7B、13B、33B 等不同目标模型下，接入目标模型 KV cache 带来的接受率提升在 **5.4 到 23.5 个百分点** 之间，绝大多数设置下超过 10 个百分点，说明性能增益确实来自复用大模型 KV cache，而不是参数量或训练数据的差异。

### 主表对比：GliDe 全面超越传统草稿模型

下面表格中，Cost 为成本系数 $c$（%），Acc. 为接受率（%），$\mathbb{E}(\text{Spd.})$ 为预期加速比；上标 $\dagger$ 表示相比对应最优 LLaMA 草稿模型提升具有统计显著性（$p<0.01$）。Mistral-7B-Instruct 因为没有现成开源草稿模型，作者用与 GliDe 相同的数据按 SpecInfer 设置重训了 LLaMA-45m。

| 目标模型 $\mathcal{M}_T$ / 草稿模型 | Cost $\downarrow$(%) | GSM8K Acc. | GSM8K E(Spd.) | Fin.-Alp. Acc. | Fin.-Alp. E(Spd.) | Spider Acc. | Spider E(Spd.) | Code Acc. | Code E(Spd.) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Vicuna-7B** / LLaMA-68m | 7.7 | 51.6 | 1.46 | 49.7 | 1.41 | 19.2 | 0.89 | 34.8 | 1.11 |
| Vicuna-7B / LLaMA-160m | 49.0 | 58.0 | 0.66 | 57.1 | 0.65 | 25.1 | 0.38 | 40.0 | 0.48 |
| Vicuna-7B / **GliDe-47m** | **6.7** | **64.8**$^\dagger$ | **1.97**$^\dagger$ | **63.2**$^\dagger$ | **1.90**$^\dagger$ | **55.7**$^\dagger$ | **1.64**$^\dagger$ | **67.0**$^\dagger$ | **2.06**$^\dagger$ |
| **Vicuna-13B** / LLaMA-68m | 6.2 | 50.2 | 1.51 | 49.3 | 1.48 | 19.0 | 0.94 | 32.7 | 1.13 |
| Vicuna-13B / LLaMA-160m | 39.3 | 56.8 | 0.75 | 56.8 | 0.75 | 25.4 | 0.45 | 38.3 | 0.54 |
| Vicuna-13B / **GliDe-47m** | **5.5** | **67.1**$^\dagger$ | **2.16**$^\dagger$ | **65.0**$^\dagger$ | **2.07**$^\dagger$ | **57.1**$^\dagger$ | **1.77**$^\dagger$ | **68.6**$^\dagger$ | **2.24**$^\dagger$ |
| **Vicuna-33B** / LLaMA-68m | **4.6** | 49.1 | 1.57 | 46.5 | 1.50 | 30.0 | 1.16 | 31.5 | 1.19 |
| Vicuna-33B / LLaMA-160m | 29.5 | 56.1 | 0.89 | 53.1 | 0.84 | 31.4 | 0.59 | 36.7 | 0.64 |
| Vicuna-33B / **GliDe-71m** | 6.8 | **69.3**$^\dagger$ | **2.16**$^\dagger$ | **64.3**$^\dagger$ | **1.94**$^\dagger$ | **62.7**$^\dagger$ | **1.87**$^\dagger$ | **68.9**$^\dagger$ | **2.14**$^\dagger$ |
| **Mistral-7B-Ins.** / LLaMA-45m* | **4.9** | 36.7 | 1.27 | 40.2 | 1.34 | 41.9 | 1.38 | 44.5 | 1.44 |
| Mistral-7B-Ins. / **GliDe-47m** | 6.6 | **60.1**$^\dagger$ | **1.80**$^\dagger$ | **56.4**$^\dagger$ | **1.67**$^\dagger$ | **59.8**$^\dagger$ | **1.79**$^\dagger$ | **62.6**$^\dagger$ | **1.89**$^\dagger$ |

这张表里有几个看点很扎实：

1. **成本足够低**：GliDe 的 Cost 只有 5.5%~6.8%，和 LLaMA-68m（4.6%~7.7%）处于同一量级，远好于 LLaMA-160m 的 29.5%~49.0%。
2. **接受率和预期加速全面领先**：GliDe 接受率稳定在 55.7%~69.3%，相比以往草稿模型平均提升约 **19.9%**；预期加速比在 **1.64~2.24** 之间。反观 LLaMA-160m，预期加速比全部低于 0.9，跑投机解码反而倒贴时间。基线 LLaMA-68m/45m 的接受率在 Spider 上甚至不到 20%。
3. **跨架构同样有效**：Mistral-7B-Instruct 使用 GQA（Grouped-Query Attention），KV cache 规模更小、可用表征相对少，但 GliDe 依然把接受率从 36.7%~44.5% 拉到 56.4%~62.6%。

### 实际解码速度：MT-Bench 墙钟测试

理论公式算得再漂亮，也得看真机墙钟。作者在 MT-Bench 上测了每秒解码 token 数（tokens/sec）。

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/finalFigure/walltime.png)

> 图解：MT-Bench 上的实际解码速度（tokens/sec）对比，涵盖纯目标模型、传统草稿模型、Medusa 以及 GliDe 及其组合方案。GliDe 单模型就能显著提速，在 Vicuna 上最高带来 **2.17x** 的实际加速；一个有意思的现象是，**加速后的 Vicuna-33B 解码速度甚至超过了不做投机解码的 Vicuna-7B**。即便不叠加 CaPE，单独的 GliDe 也已经跑赢了 Medusa。

### GliDe + CaPE 对比 Medusa 与 Beam Search

多候选扩展场景下，原始单序列接受率的定义不再适用，因此作者直接报告相对“纯目标模型标准解码”的墙钟加速比。对比对象包括 Medusa（非自回归多头并行生成多个提案）、单独 GliDe，以及 GliDe + BeamSearch（beam size = 4），后两者与 Medusa 一样使用树注意力验证。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/finalFigure/speed.png)

> 图解：GliDe + CaPE 在不同 Vicuna 模型上的实际墙钟加速比。GliDe + CaPE 明显领先所有基线，在不同 Vicuna 规模上达到 **2.50x ~ 2.61x** 的加速（最高 2.61x）。在 GliDe 之上加 CaPE 有稳定提升；而 GliDe + BeamSearch 反而比单用 GliDe 更慢。

为什么 GliDe 单模型能赢 Medusa，CaPE 又能稳赢 BeamSearch？作者给出了两点解释：

- **对比 Medusa**：Medusa 虽然也用目标模型隐藏状态，但只用了**最后一个已验证 token** 的隐藏状态，而 GliDe 用的是 **全部历史前缀的高层 KV cache**；同时 Medusa 是非自回归生成，各位置独立预测，候选序列流畅度容易打折扣，往往需要更多候选才能命中。GliDe 保持自回归建模，提案质量更高。
- **对比 BeamSearch**：BeamSearch 确实能增加命中机会，但扩展和验证多出来的计算成本超过了收益。而且 CaPE 每步验证 token 上限是 32（Medusa 是 64），验证开销更小，未来也更有利于支持更大的推理 batch。

### 深入分析：层选择、耗时拆解与置信度消融

**1. 目标模型哪一层的 KV cache 最有用？**

默认设置是从目标模型顶部往下取 KV cache。作者在 Mistral-7B 上测试了取不同层（第 $n$ 层）KV cache 的效果：

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/finalFigure/ablation_layer.png)

> 图解：GliDe 使用目标模型第 $n$ 层 KV cache 时的接受率变化。总体趋势非常清晰：目标模型 **越深层** 的 KV cache 带来的接受率越高；不过即便用较浅层的 KV cache（比如第 4 层），相比完全不用 KV cache 仍有明显提升。这个结论也提示 GliDe 未来可以和 early-exit（早退式）投机解码结合，进一步省掉大模型的部分层计算。

**2. 为什么 BeamSearch 慢，CaPE 几乎不加时？**

作者把单步耗时拆成“起草（speculation）”和“验证（verification）”两部分。验证阶段 CaPE 和 BeamSearch 耗时接近（因为可以并行）；差距全在起草阶段：BeamSearch 每步平均把耗时从 5.5ms 拉高到 10.9ms（多花 5.4ms），而 **CaPE 只多花 0.2ms**。罪魁祸首是 BeamSearch 频繁的张量拷贝和序列分数排序操作，在 GPU 上非常耗时（llama.cpp 社区也报告过同样现象）。附录给出了更完整的起草耗时实测（单位 ms）：

| 目标模型 | GliDe | Beam 4 | Beam 8 | GliDe + CaPE |
| --- | --- | --- | --- | --- |
| Vicuna-7B | 5.3 | 10.9 | 14.8 | 5.5 |
| Vicuna-13B | 5.3 | 10.6 | 14.9 | 5.5 |
| Vicuna-33B | 9.1 | 17.1 | 24.6 | 8.9 |

可以看到，BeamSearch 的草稿耗时几乎是 GliDe 的 2~2.7 倍，且 beam 越大越慢；CaPE 的耗时与纯 GliDe 基本持平（33B 上还略有波动）。

**3. 置信度自适应扩展重要吗？**

为了验证“按置信度动态分配候选数量”是否必要，作者把扩展集合大小固定为平均值 4（不再随置信度变化）。结果在 MT-Bench 上解码速度从 **70.6 tokens/sec 降到 68.4 tokens/sec**。这说明好钢用在刀刃上——把候选额度留给低置信度位置，确实比平均分配更高效。

## 附录补充实验与配置探索

附录进一步给出了几个对复现很有参考价值的实验结果。

### 蒸馏带来的边际收益

作者测试了序列级蒸馏（seq-level distillation）对 GliDe 接受率的影响：

| 模型 | GSM8K | Fin.-Alp. | Spider | Code-Py. |
| --- | --- | --- | --- | --- |
| 不用蒸馏（w/o Dist.） | 64.8 | 63.2 | 55.7 | 67.0 |
| 使用蒸馏（w Dist.） | 65.0 | 63.9 | 56.0 | 67.5 |

蒸馏确实能再涨 0.2~0.7 个百分点的接受率，但序列级蒸馏的训练时间是普通 GliDe 训练的 **2 倍**。考虑到本身 7 小时左右就能训完，这点边际收益不划算，所以正文其他实验默认都不用蒸馏。

### Batch Serving 下的表现

之前的实验默认 batch size = 1（端侧或个性化场景常见）。作者也测试了不同 batch size 下的解码速度（tokens/sec）。这里 CaPE 没做专门的多 batch 适配，实验方式是把同一输入 ID 复制成多份组成 batch，硬件为单张 80GB H800，fp16：

| Batch Size | Vicuna-7B +GliDe | Vicuna-7B Only | Vicuna-13B +GliDe | Vicuna-13B Only | Vicuna-33B +GliDe | Vicuna-33B Only |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 106.8 | 54.6 | 100.8 | 46.2 | 60.9 | 28.3 |
| 2 | 2 * 108.2 | 2 * 55.6 | 2 * 99.5 | 2 * 44.5 | 2 * 59.8 | 2 * 27.9 |
| 4 | 4 * 116.5 | 4 * 55.9 | 4 * 100.8 | 4 * 42.9 | OOM | OOM |
| 8 | 8 * 108.5 | 8 * 55.1 | 8 * 98.5 | 8 * 43.2 | OOM | OOM |
| 16 | 16 * 106.2 | 16 * 55.4 | OOM | 16 * 43.2 | OOM | OOM |
| 32 | OOM | OOM | OOM | OOM | OOM | OOM |

> 注：表中 `N * x` 沿用原表记法，表示 batch size 为 N 时每条序列的解码速度（tokens/sec）；OOM 指超出 80GB H800 显存（作者注明长 prompt 下连纯目标模型也容易 OOM）。

只要 batch size 不大，GliDe 的加速效果就不会明显退化，因为小 batch 下推理主要瓶颈在显存带宽（memory-bounded）而非算力。如何把投机解码和 vLLM、continuous batching 这类批量服务系统结合好，是后续值得做的方向。

### 草稿模型架构网格搜索：层数 vs 隐藏维

作者系统对比了草稿模型层数（1、2、4 层，7B 只试了 1、2 层）和隐藏维度（768、2048、4096）对理论加速比的影响。

![Figure 8a](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/figure/gsm8klayer.png)
![Figure 8b](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/figure/finlayer.png)
![Figure 8c](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/figure/spiderlayer.png)
![Figure 8d](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/figure/codelayer.png)

> 图解：四张图分别对应 GSM8K、Finance-Alpaca、Spider 和 Code 数据集上“草稿模型层数与理论加速比”的关系。结论是：当目标模型层数较少时，继续增加草稿模型层数会让理论加速比明显下降——加层带来的接受率提升，抵不上串行计算时间变长的代价。因此 33B 以下的目标模型最优选 1 层，33B 最优选 2 层。

![Figure 9a](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/figure/gsm8k.png)
![Figure 9b](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/figure/fin.png)
![Figure 9c](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/figure/spider.png)
![Figure 9d](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2402.02082/icml2024/figure/code.png)

> 图解：四张图分别对应上述四个数据集上“草稿模型隐藏维度（hidden size）与理论加速比”的关系。增大隐藏维度能显著提升加速效果、弥补减少层数损失的接受率，而且不会像加层那样显著拖慢运行速度，因为隐藏维度内部的运算是高度并行的。

一句话总结这套选型逻辑：**对草稿模型来说，“浅而宽”比“深而窄”更适合投机解码**，因为它本来就不需要独立写出完美文章，只要跑得快、猜得准主干就行。

### Case Study：亲眼看看哪些 token 被接受了

下面三个例子随机采样自 MT-Bench，**加粗** 部分表示最终被目标模型接受的 token。可以看到，LLaMA-45m 的接受片段稀稀拉拉，GliDe 的连续接受片段明显变长，还能准确猜出 “bacteria”“germs” 这类同义相关词；叠加 CaPE 后，连续被接受的加粗片段进一步延长。

表 1（目标模型：Mistral-7B-instruct-v0.1；用户提问：扮演《生活大爆炸》的 Sheldon，谈谈对手烘干机的看法）：

| 模型 | 生成内容（加粗为被接受 token） |
| --- | --- |
| LLaMA-45m | Hand dryers are a convenient and efficient **way to** dry hands after using the restroom or washing them. They can help reduce **the** spread **of** germ**s and** bacteria, **as well as** save **time and** paper **towels. However**, some people may prefer using paper towels for personal reasons or because they feel more **comfortable** with **the** sensation. Ul**timately**, it comes **down to** personal **preference** and what works best **for** each individual. |
| GliDe | Hand dry **ers are a** convenient **and efficient** way **to** dry hands after using the rest**room** or **washing** them**.** They can help **reduce the** spread **of germs** and **bacteria,** as **well as** save **time and** paper **towels.** However**, some people** may **prefer using paper** towels **for personal** reasons **or because** they **feel** more comfortable **with the** sensation. Ul**timately, it** comes **down to personal preference** and what works **best for** each **individual.** |
| GliDe + CaPE | Hand dry **ers are a** convenient **and efficient** way **to** dry **hands** after using **the** rest**room** or **washing** them**. They** can **help** reduce **the spread** of **germs and bacteria, as** well **as** save **time and** paper **towels. However**, some** people **may prefer** using **paper** tow**els for** personal **reasons or** because **they feel** more **comfortable** with **the** sensation. Ul**timately, it** comes **down to personal preference** and **what** works **best for** each **individual.** |

表 2（目标模型：Vicuna-7B-1.5；用户提问：写一段描述热闹集市的文字，融入气味、声音和视觉细节）：

| 模型 | 生成内容（加粗为被接受 token） |
| --- | --- |
| LLaMA-45m | As I walk **through the** b**ustling** market **place, I** am immediately struck **by the** s**ights and sounds of** the v**ibr**ant atmosphere. The air **is** thick with **the** s**cent of** ex**otic** spices **and** freshly **baked** goods, ming**ling** with **the** sounds **of** vend**ors** calling **out to** customers and the clatter **of** plates and bowls being set out on display **.** The market **place is a** riot of colors **and textures,** with stalls s**elling** everything **from** brightly hued fab**rics to** intric**ately** car**ved** wooden sculpt**ures. The** ground is covered in **a** thick **layer of** colorful pebbles **, and the** walls **are** ad**orned with** v**ibrant** mur**als** that seem **to** come alive as I walk by **.** The market **place is** a sens**ory** fe**ast**, **and** I can**'t** help **but feel** a **sense of** excitement and wonder as **I** take it all **in.** |
| GliDe | As I walk **through the** b**ustling marketplace**, **I** am immediately **struck by the** s**ights and sounds of** the v**ibrant** atmosphere **. The** air **is** thick **with the** sc**ent of** ex**otic spices** and fresh**ly baked goods**, mingl**ing with the** sounds **of** vend**ors** calling **out to customers** and the cl**atter of** pl**ates** and bow**ls being** set out **on** display. **The** market **place is** a ri**ot of** colors and text**ures, with** st**alls s**elling **everything from** bright**ly** h**ued** fab**rics to** intric**ately carved wooden** sculpt**ures. The** ground is **covered in** a thick **layer of** color**ful** peb**bles,** and **the** walls **are** ad**orned with** v**ibrant** mur**als that** seem **to** come **alive** as I walk by **.** The market **place is** a sens**ory** fe**ast**, **and** I **can't help** but **feel** a **sense of excitement and** wonder **as I** take it **all in.** |
| GliDe + CaPE | As I **walk** through **the b**ust**ling marketplace,** I **am** immediately **struck by the** s**ights and sounds of** the v**ibrant atmosphere**. **The** air **is thick** with **the** sc**ent of** ex**otic spices and** fresh**ly baked goods**, m**ingling with the** sounds **of** vend**ors** calling **out to customers and** the cl**atter of** pl**ates and** bow**ls being set** out **on** display **.** The market **place is a** ri**ot of colors** and **text**ures **, with** st**alls selling** everything **from** bright**ly** h**ued** fab**rics to intr**ic**ately carved wooden** sculpt**ures. The** ground **is** covered **in a** thick **layer of color**ful **p**eb**bles, and** the walls **are ad**orn**ed with v**ibr**ant mur**als **that seem** to **come alive** as I **walk** by **. The** market **place is a** sens**ory fe**ast **,** and **I can't** help **but feel a sense** of **excitement and wonder** as **I take** it **all in.** |

表 3（目标模型：Vicuna-7B-1.5；用户提问：想象你是一棵百年老树，砍树的人开始砍你时你有什么感受）：

| 模型 | 生成内容（加粗为被接受 token） |
| --- | --- |
| LLaMA-45m | As a **10**0 **-year**s-old tree **,** I have seen many changes **in the** world around **me.** I have witness**ed** the growth **of** for**ests** and **the** decl**ine of** for**ests**. **I have seen** the rise and **fall of** civilizations. **I have seen** the impact **of** human **activity on the** environment. When the def**or**esters show **up** and start hack**ing** away at me **, I** feel a **sense of** loss and sad**ness. I have** lived a **long and** ful**filling life**, **and** now my time has **come to an end**. **I** am not afraid of death, **but I am** sad **to** leave this **world** behind **.** |
| GliDe | As **a 10**0 **-year**s **-old tree,** I **have** seen **many changes in** the world around **me. I** have witness**ed the growth of** for**ests** and **the** decl**ine** of for**ests**. **I have** seen **the** rise and **fall of civilizations**. **I have seen the** impact **of** human activity **on the environment.** When the **defor**esters show **up** and start hack**ing away** at me **, I** feel **a sense of** loss **and** sad**ness. I** have lived a **long and** ful**filling life,** and now my time has **come to an end**. **I am** not afraid **of** death **, but I am** sad **to leave this world behind.** |
| GliDe + CaPE | As **a 10**0 **-year**s **-old tree,** I **have seen** many **changes in the world** around **me. I have** witness**ed the growth of forests and** the **decl**ine **of forests. I** have seen the rise **and** fall **of civilizations.** I have seen the impact **of** human **activity** on the environment. **When** the **def**oresters **show** up and **start** hack**ing** away at me, I **feel** a sense of loss **and** sad**ness**. I have **lived** a **long** and ful**fill**ing life, and **now my time** has **come** to an end. **I** am not **afraid** of **death**, but I am **sad** to leave this **world** behind.** |

（注：表 3 原例包含多段长文本，此处节选了开头至“离开这个世界”前的代表性部分；完整趋势一致——CaPE 版本在 “deforesters”“consequences” 等具体词汇上的长片段命中更多。）

## 局限性与影响

这套方法效果好，但并不是毫无代价的“即插即用”：

- **更换目标模型需重训草稿模型**：GliDe 依赖复用特定目标模型的 KV cache，因此换一个新的 LLM 就要重新训一个配套的 GliDe。不过训练成本可控——在 8 张 H800 上训一个约 68MB 的草稿模型大约只要 7 小时。顺带一提，普通投机解码在换 tokenizer 不同的目标模型（如 Mistral 换 Vicuna）时同样得重训草稿模型，所以这并不算 GliDe 独有的额外负担。
- **训练瓶颈在目标模型前向**：GliDe 训练时最耗时的不是训练小模型本身，而是跑冻结的目标模型来生成 KV cache。作者建议未来开源社区在训练开源 LLM 时顺便配套训一个 GliDe，直接省掉事后补跑大模型前向的开销。
- **对更长上下文与批量服务的探索**：未来计划研究 GliDe 在批量服务（batch serving）和超长上下文处理中的效果与工程适配。
- **社会影响（Impact Statement）**：GliDe 不改变目标模型的输出分布，属于无损加速，能让 AI 推理更便宜、更易用；但反过来，它也不会改变模型本身的偏见或有害倾向，如果模型原本会生成仇恨言论或错误信息，加速后这类内容也会更快地产生，仍需配套安全护栏。

## 总结与展望

- **GliDe 架构**：在浅层草稿模型中插入 cross-attention 复用目标模型顶层 KV cache，训练时用块级掩码模拟 KV 延迟，几乎白嫖大模型的上下文表征。
- **宽浅设计**：隐藏维 4096、层数仅 1~2 层，把成本系数压到 5.5%~6.8%，接受率却普遍提升到 55.7%~69.3%。
- **CaPE 扩展**：利用“置信度越高越容易被接受”的规律，按置信度分档补充候补 token，草稿前向零额外开销，起草耗时只增加约 0.2ms。
- **实测收益**：GliDe 单模型在 Vicuna 上最高墙钟加速 2.17x，叠加 CaPE 后在 Vicuna 上达到 2.50x~2.61x，全面优于 Medusa 和 BeamSearch，且每步验证 token 上限仅为 Medusa 的一半。
- **适用边界**：草稿模型与目标模型的 KV cache 绑定，换目标模型需重训（约 7 小时级成本），批量服务与超长上下文场景仍待深入优化。

未来的想象空间在于把 GliDe 与 early-exit、预训练阶段联合训练草稿头以及 continuous batching 结合起来，让“共享 KV cache 的协作式解码”成为大模型出厂时的标配加速模块。

> 本文参考自 [GliDe with a CaPE: A Low-Hassle Method to Accelerate Speculative Decoding](https://arxiv.org/abs/2402.02082)