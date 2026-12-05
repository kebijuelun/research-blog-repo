# HeadStart：验证中途预测结果，起草与验证并行提速 54pp

投机解码里起草和验证是串行的：下一块草稿必须等当前块的验证结果出来才能开始，起草器在整个验证过程中全程闲置。这篇来自佐治亚理工学院的工作提出 HeadStart，核心思路是**在验证还没跑完时，就读取验证器中间层的隐藏状态来预测验证结果，并提前把可能的后续草稿准备好**，命中后直接复用。由于每个被复用的草稿块仍要经过完整的标准验证，输出与顺序解码完全一致。在单张 H200 上、7 个基准、3 种模型规模、2 种并行起草器（DFlash / DSpark）的组合中，HeadStart 相对顺序起草将 AR 归一化加速比提升了 12–54 个百分点（对应 1.03–1.11× 的额外加速），且接受长度平均仅下降 1.7%。

## 问题：验证吃掉了 85% 的时间，起草却在干等

投机解码的基本玩法大家都很熟：小草稿模型一次提出多个 token，大目标模型一次前向验证整个块，接受最长的正确前缀。DFlash、DSpark 这类**并行块起草器**进一步把“起草本身”压缩到了一次前向——输入是已验证的锚点 token 加 $B-1$ 个 mask，一个小 transformer 一次性并行填出整块草稿。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HeadStart-Verifier-Guided-Parallel-Drafting-for-Speculative-Decoding/figures/prelim.png)

> 图解：块大小为 8 时的一次顺序周期。起草器一次性填完锚点 $a_t$ 之后的所有 mask；目标模型验证整块并返回结果 $o_t=(r_t,v_t)$——图中 $r_t=3$，前 3 个草稿 token 被接受，修正 token $v_t$ 成为下一轮的锚点。起草和验证必须严格交替。

但这里有一个绕不开的**轮间依赖**：下一块草稿需要两样东西——验证结论（接受了几个 token、修正/奖励 token 是什么）和新确认 token 的目标模型特征。这两样都要等验证完全结束才齐全。所以起草器在验证期间完全闲置。

这个闲置有多可惜？论文的 GPU 周期测量显示，验证占整个周期的 84–87%，起草只占 12–15%。把起草成本完全藏起来，理想情况下能带来 14–17% 的吞吐提升。问题就在于：**怎么在不知道验证结果的情况下提前起草？**

已有工作给出过两条路：JetSpec++ 用一个学习出来的“预见适配器”（foresight adapter）去预测目标模型的隐藏状态，但要多加 14 层网络、2.3B 可训练参数；DPara 则直接微调起草器本体，为所有可能的接受边界预计算草稿 logits，代价是接受长度掉了约 17%。HeadStart 问了一个更聪明的问题：**能不能不重训起草器、也不训练沉重的预测网络，就实现起草与验证的并行？**

## 核心洞察：验证器“没跑完”的状态里已经藏着答案

HeadStart 的关键观察是：**一个尚未完成的验证器前向，其中间层表示已经包含了对最终验证结果的强预测信息**。

具体来说，在约五分之四深度处（例如 Qwen3-4B 的 36 层中取第 28 层），一个轻量探针（probe，即一个附加在冻结网络中间层的小型分类器，不新增任何 transformer 层）就能识别出大部分修正结果：在全部 7 个基准、7 种目标-起草器组合上，**真实修正结果平均 80% 的情况出现在探针打分最高的 8 个候选之中**。

这个设计妙在哪？这些中间表示**本来就是验证过程中顺带算出来的**，不需要额外的验证器前向，也不用等完整一遍跑完。预测信息是“免费”的，要付出的只是少量打分计算和起草器的投机计算——而后者反正要并行在另一张 CUDA stream 上跑。

## HeadStart 的三段式循环：Predict → Prepare → Match

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HeadStart-Verifier-Guided-Parallel-Drafting-for-Speculative-Decoding/figures/timeline.png)

> 图解：顺序执行与重叠执行的时间线对比。上图是顺序起草器——每次验证后才开始起草，起草器在验证期间闲置。下图是 HeadStart：验证器一旦越过第 $e$ 层，就在第二条 stream 上启动探针和打包起草，等验证结论到达时，匹配的草稿往往已经备好。

HeadStart 每个周期分三步走（记号沿用上文：$x_t$ 为已确认前缀，$a_t$ 为锚点，草稿 $d_t=(d_{t,1},\ldots,d_{t,B-1})$，验证结果为 $o_t=(r_t,v_t)$）：

- **Predict（预测）**：验证器到达固定的中间“抽头层”（tap layer）$e$ 时，结果探针和 bonus 选择器读取第 $e$ 层状态，选出 $K_c$ 个修正候选（每个是“拒绝位置 + 替换 token”的二元组）和 $K_b$ 个整块全接受时的 bonus token 候选，预算写作 $K_c{+}K_b$（如 8+4）。
- **Prepare（准备）**：对每个候选结果 $o\in\mathcal{O}$，冻结的起草器生成“假设该结果就是最终结论”时该接的草稿块 $\widehat d^{(o)}$。所有分支在一次打包（packed）前向中完成，共 $B(K_c{+}K_b)$ 行。
- **Match（匹配）**：验证结束后拿到真实结论 $o^*$，命中则复用，未命中则退回普通顺序起草：

$$
\widehat d=\begin{cases}
\widehat d^{(o^*)},&o^*\in\mathcal{O}\quad\text{（命中）},\\
\text{一次全新的顺序起草},&\text{否则}\quad\text{（未命中）}.
\end{cases}
$$

命中要求拒绝边界 $r$、锚点 token $v$ 都一致，且投机上下文有效。**只有完整的验证器有权提交 token**——预测的用途只是“准备”，从不直接产出输出，这正是输出与顺序解码逐 token 等价的原因。

### 概率感知的结果探针：谁会被拒、拒在哪、改成什么

探针要解决的是一个联合问题：草稿第 $i$ 个位置会不会是第一个被拒绝的位置？如果被拒，目标模型会改成哪个 token？

设 $h_i$ 是第 $e$ 层中位于草稿 token $d_i$ **之前**那一行的隐藏状态（读前一行保证因果性），$E(v)$ 是候选 token 的冻结词嵌入。一个 rank-256 的双线性打分器给出：

$$
s_i(v)=\frac{\langle UVh_i,E(v)\rangle}{\sqrt d}+b,\qquad U\in\mathbb R^{d\times256},\;V\in\mathbb R^{256\times d}
$$

其中 $d$ 是隐藏维度。接受概率 $a_i$ 由一个 sigmoid 头估计（综合置信 margin、起草器置信度特征和 $h_i$），替换 token 的条件分布则结合探针分数与起草器自身的 token 概率：

$$
p_i(v)=\frac{\exp(u_i(v))}{\sum_{v'\in C_i}\exp(u_i(v'))},\qquad u_i(v)=s_i(v)+\alpha_i\log q_i(v)
$$

这里 $C_i$ 是起草器对位置 $i$ 给出的 8 个最高排名备选，$q_i$ 是起草器分布，$\alpha_i$ 控制起草器概率的贡献权重。把“首次拒绝发生在位置 $i$”的近似质量 $\pi_i=(1-a_i)\prod_{j<i}a_j$ 与条件修正分数相乘，就得到联合排序分数：

$$
\pi_i=(1-a_i)\prod_{j<i}a_j,\qquad J(i,v)=\pi_i\,p_i(v),\quad v\in C_i
$$

路由器在整块上取 $J$ 最高的 $K_c$ 个不同的（位置, token）对作为修正分支。这个**全局联合排序**是分配预算的关键：它不会给每个位置固定配额，而是让竞争激烈的“边界-替换”组合去抢有限的预算，一个位置可以分到 0 到 8 个分支。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HeadStart-Verifier-Guided-Parallel-Drafting-for-Speculative-Decoding/figures/allocation.png)

> 图解：块大小 8 时的联合分配示意（数值为示意）。每个格子是一个（位置, token）候选结果，颜色越深得 $J$ 分越高；得分最高的 $K_c$ 个格子成为修正分支。可以看到预算自动向高概率的“边界-替换”组合集中。

训练方面，探针在记录下来的顺序解码轨迹上拟合，验证器标注接受前缀、首次拒绝位置和修正 token；目标模型、起草器、词嵌入和 rank-256 打分器全部冻结，且**验证器的真实修正 token 从不被塞进候选池**——这保证训练与推理一致。

### Bonus 选择器：整块全接受时接什么

整块草稿全被接受时没有拒绝边界，探针帮不上忙，需要单独处理。此时路由器准备 $K_b$ 个 bonus 分支，每个从不同的“块后下一个 token”候选出发。

选择器只读一个向量：块最后一个位置的层 $e$ 状态 $h$。它给 $h$ 加一个低秩残差，再过目标模型冻结的最终 RMSNorm 和词表头，取 top $K_b$ 作为 bonus 锚点：

$$
\tilde h = h + U_b V_b h,\qquad V_b\in\mathbb{R}^{64\times d},\; U_b\in\mathbb{R}^{d\times 64}
$$

只有 $U_b,V_b$ 两个矩阵需要训练（rank 64，约 52 万参数），训练标签是全量验证器选出的下一个 token。推理时仍由完整验证器最终拍板；bonus 分支只有在锚点与真实结论一致时才会被复用。

### 早期上下文与分支隔离：缺的特征怎么办

预测对锚点还不够——起草器还需要“假设被接受的那段前缀”的目标模型特征。原生起草器会从目标模型的多个层抽取隐藏状态做投影组合，但在抽头层 $e$ 处，晚层抽头 $\ell_{\mathrm{late}}>e$ 还没算出来。HeadStart 用 $h^{(e)}$ 顶替缺失的晚层状态，再加一个可学习的低秩残差来补偿：

$$
F^{(e)}=\operatorname{Norm}\!\Bigl(\sum_{k=1}^{m}W_kh^{(\ell_k)}+W_{\mathrm{late}}h^{(e)}+U_aV_a h^{(e)}\Bigr)
$$

其中 $W_k,W_{\mathrm{late}}$ 是原生上下文投影，$U_aV_a$ 补偿缺失的晚层贡献（例如 Qwen3-4B DFlash 用第 28 层近似投影后的第 34 层贡献）。这个适配器用同一 token 行的中间层与晚层状态配对训练，推理时不需要任何额外验证器前向。

同时，每个分支的注意力被严格隔离：只能用已提交历史的精确特征 + 假设前缀的近似特征，看不到超出自己预测边界的 token，也看不到其他分支。**近似只影响草稿质量，不影响 token 提交的权限**——最终验证器仍会原样复核。

### 抽头层选在哪：收益与争抢的权衡

抽头层 $e$ 是全局的调度旋钮：选得越晚，中间表示预测越准，但留给并行起草的时间越少。论文实测了每个启动层的“草稿在验证结束前完成的比例”：

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HeadStart-Verifier-Guided-Parallel-Drafting-for-Speculative-Decoding/figures/layer_sweep.png)

> 图解：启动深度对起草重叠的影响。横轴是验证器层号，纵轴是打包的 4+4 草稿在验证结束前完成的时间占比（块大小 8，单张 H200，CUDA graphs；取 128 与 512 token 两种上下文的最小值）。竖虚线为选定的抽头层。DFlash 在 4B/8B 上到 H29、DSpark 到 H28（14B 为 H33/H32）都能完全重叠；再往后暴露的起草延迟迅速上升。

重叠并非零成本：两个负载在同一张 GPU 上争抢算力，验证器因此平均变慢约 4.6%（GSM8K 上）。所以“藏起来的起草时间”不能直接等价成端到端加速比——这也是最终收益（12–54 pp）小于理想上限的原因之一。

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HeadStart-Verifier-Guided-Parallel-Drafting-for-Speculative-Decoding/figures/architecture.png)

> 图解：HeadStart 单周期架构总览。验证器越过第 $e$ 层后，投机工作在第二 CUDA stream 上启动；早期上下文适配器（标记 3）用可用抽头补偿缺失的晚层特征；结果探针（1）与 bonus 选择器（2）在 $h^{(e)}$ 上选出 $K_c$ 个修正结果和 $K_b$ 个 bonus 结果；冻结起草器一次打包前向备好 $B(K_c{+}K_b)$ 行；验证结束时匹配则复用（hit），否则重新起草（miss）。实例配置：Qwen3-4B $(L,e,\ell_{\mathrm{late}})=(36,28,34)$，Qwen3-8B $(36,29,34)$，Qwen3-14B $(40,33,38)$。

整套新增学习参数只有**4.7M**（Qwen3-8B 配置：早期上下文适配器 2.1M + 探针 2.1M + bonus 选择器 0.5M），不到起草器 checkpoint 的 0.21%——对比 JetSpec++ 那 2.32B 的预见适配器，差了三个数量级。这就是“轻量、drafter 无关”的底气：预测、分支分配、调度全部与起草器主干解耦，直接套用在原版 DFlash 或 DSpark 上。

## 实验：七个基准、三种规模，全组合有效

### 设置

实验覆盖 Qwen3-4B / 8B / 14B 目标模型 × DFlash / DSpark 起草器（块大小 8），外加 Qwen3-4B DFlash 块大小 16，共 7 种目标-起草器组合；基准涵盖 GSM8K、HumanEval、MATH-500、AIME25、MBPP、LiveCodeBench 和 MT-Bench，横跨数学推理、竞赛数学、代码生成与多轮对话。探针只在数学和代码 prompt 上拟合，因此 MT-Bench 对探针是域外数据。所有方法在单张 H200 上、batch size 1、BF16 贪心解码、CUDA graphs、2048 token 上限下测量。指标为 AR 归一化请求时间加速比（Qwen AR = 100%），以及相对顺序起草的百分点增益（pp）。

### 探针够准吗：80% 的真实修正落在 top-8 里

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HeadStart-Verifier-Guided-Parallel-Drafting-for-Speculative-Decoding/figures/probe_sweeps.png)

> 图解：7 种配置的探针扫描。横轴是探针读取的验证器层号，纵轴是联合结果覆盖率（%），三行分别对应 $K=4,8,12$ 的预算（共用纵轴刻度）。黑色为数学套件、橙色为代码套件、蓝色为 MT-Bench，线型与标记区分各基准；竖虚线为选定抽头。整体趋势是越深的层覆盖越高，但在抽头层（虚线）处已接近饱和，继续加深收益有限而重叠时间骤减。

数值上，49 个“配置-基准”组合平均后，联合修正覆盖率在 $K_c=4/8/12$ 下分别为 **68.1% / 79.9% / 84.8%**；候选池召回率平均 90.7%（即 8 个备选里含真实修正的比例）。MT-Bench 是最难的场景（域外），$K_c=8$ 时联合覆盖约 60–65%。池召回与联合覆盖之间的差距来自有限预算和不完美排序；候选池之外的修正无法被探针挽回。

bonus 选择器同样可靠：在 $K_b=4/8/12$ 下，平均覆盖 85.1% / 89.8% / 91.8% 的可命中全接受周期。

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HeadStart-Verifier-Guided-Parallel-Drafting-for-Speculative-Decoding/figures/bonus_sweep.png)

> 图解：bonus 选择器扫描。纵轴为“下一个 token 落在选择器 top-$K_b$ 候选中”的可命中全接受占比（%），颜色与线型含义同上图。即使在最难的 MT-Bench 上，$K_b=4$ 也有约 76–82% 的覆盖率。

### 端到端结果：增益 12–54 个百分点，输出逐 token 一致

每个目标-起草器组合先用 GSM8K 和 HumanEval 的平均原始加速比选定预算，然后固定用于其余基准。核心结果如下（节选自原表，$\times$AR 为相对 Qwen AR 的原始请求时间比，Gain 为 Ours 减 Sequential 的 AR 归一化百分点增益）：

| 组合 | 预算 | GSM8K Gain | HumanEval Gain | MATH-500 Gain | MT-Bench Gain |
|---|---|---|---|---|---|
| Qwen3-4B + DFlash | 12+4 | +40 | +39 | +43 | +21 |
| Qwen3-4B + DSpark | 4+8 | +38 | +35 | +38 | +22 |
| Qwen3-8B + DFlash | 8+4 | +34 | +33 | +34 | +15 |
| Qwen3-8B + DSpark | 8+4 | +44 | +38 | +41 | +20 |
| Qwen3-14B + DFlash | 8+4 | +32 | +27 | +26 | +12 |
| Qwen3-14B + DSpark | 8+4 | +29 | +24 | +27 | +13 |
| Qwen3-4B + DFlash (B16) | 4+4 | +46 | +42 | +54 | +23 |

> 表格解读：全部 49 个组合上，HeadStart 相对顺序起草获得 1.03–1.11× 的额外加速，对应 AR 归一化加速比提升 12–54 个百分点；最大增益出现在 Qwen3-4B + DFlash、块大小 16 的 MATH-500 上（+54pp）。**所有测量轮次中 Ours 与 Sequential 的输出完全一致**。MT-Bench 增益最小（域外 + 接受长度短，验证占比低），符合预期。

代价方面：固定 8+4 预算下，接受长度 $\tau$ 在 49 个组合上平均仅下降 **1.7%**，最大降幅 3.69%——比起 DPara 报告的约 17% 接受长度损失，这个代价小了一个量级。实际运行中，82.1–84.9% 的周期成功复用了提前备好的分支。

### 对比 JetSpec++：同引擎下 1.43–1.51×

在 JetSpec++ 自家的服务引擎上（Qwen3-8B，单张 H100），HeadStart（DSpark，8+4 预算）相对 AR 达到 4.19×（GSM8K）和 3.78×（HumanEval），是单卡 JetSpec++（2.86× / 2.50×）的 **1.43–1.51×**；而 JetSpec++ 即使用上第二张 GPU 放置起草器，也只有 1.85–1.86× 于单卡版本——HeadStart 单卡就跑赢了它双卡之外的所有单卡配置，且不需要那 2.32B 参数的预见适配器。

## 总结与展望

- **核心洞察**：验证器跑到约五分之四深度时，中间层表示已足以预测最终验证结果——真实修正 token 平均 80% 落在 top-8 候选中，且这些表示是验证过程的免费副产品。
- **方法设计**：Predict–Prepare–Match 三段循环，用联合排序的结果探针 + bonus 选择器预测结果，冻结起草器一次打包前向备好所有候选分支，验证结论到达后命中即复用；只加 4.7M 参数（约 0.2%），不碰起草器主干。
- **正确性保证**：预测只用于“准备”，从不提交 token；每个复用块仍走标准验证，输出与顺序解码逐 token 一致。
- **实测收益**：单张 H200、7 基准 × 7 配置，相对顺序起草加速 1.03–1.11×（+12–54pp），接受长度平均仅降 1.7%；JetSpec++ 引擎上为同引擎单卡 JetSpec++ 的 1.43–1.51×。
- **代价与边界**：同卡并发使验证器变慢约 4.6%，域外的 MT-Bench 增益明显收窄，说明收益依赖验证在周期中的占比与探针的域内表现。

展望来看，HeadStart 证明了“用中间表示做调度信号”这条路的价值，未来的方向包括把探针推广到采样解码、覆盖更多异构起草器，以及在多请求服务场景下研究分支预算与并发负载的联合调度。

> 本文参考自 [HeadStart: Verifier-Guided Parallel Drafting for Speculative Decoding](http://arxiv.org/abs/2612.06227v1)