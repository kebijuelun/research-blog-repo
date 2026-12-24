# FuseSpec：单次前向融合验证与起草，加速投机解码

大模型自回归解码每生成一个 token 都要完整跑一次目标模型，推理延迟高、显存带宽压力大。投机解码（Speculative Decoding）虽然能用“小模型起草、大模型验证”来加速，但轻量起草器的容量限制了草稿质量，且在超出训练上下文的长文本上容易掉点；而让大模型自己起草，又往往要多跑一次前向，或者为所有可能的前缀准备草稿而付出平方级计算开销。FuseSpec 的核心思路是：给冻结的目标模型挂上一个可控开关的 LoRA 起草适配器，在**同一次主干前向**中既精确验证当前草稿，又从少数“最可能被接受”的前缀并行准备下一轮草稿。在 SPEED-Bench 吞吐测试集上，相比同数据训练的 DSpark，FuseSpec 平均解码吞吐提升 **30%–51%**（16K 上下文下提升 **46%–79%**），每次目标模型前向提交的 token 数比最强基线高 **14%–43%**，同时额外参数量比 DSpark 少 **34%–64%**。

![FuseSpec 概览](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.37709/assets/teaser-green.png)

> 图解：左图展示在 SPEED-Bench、BF16 贪心解码下，FuseSpec 每次目标模型前向的接受长度比已有起草器最高提升 14%–43%，且额外参数量比 DSpark 少 34% 以上；中图展示在单张 GB200 GPU、FP8、并发数为 1 的设置下，Qwen3.8-27B 上 FuseSpec 跨输入长度的解码速度相比已有方法最高快 52%；右图展示核心机制——验证当前提案与从选定前缀准备下一轮草稿在同一个共享前向中完成，验证后保留已接受前缀及其对齐的草稿继续复用。

## 一、问题背景：投机解码卡在哪里？

自回归（AR）解码逐 token 生成，目标分布按链式法则分解：

$$
p_\theta(\mathbf{x}^{1:B}\mid\mathbf{c}) = \prod_{i=1}^{B} p_\theta\!\left(\mathbf{x}^i\mid\mathbf{c},\mathbf{x}^{<i}\right)
$$

其中 $\mathbf{c}$ 是已生成的上下文前缀，$B$ 是本轮验证的草稿长度。投机解码先由起草器并行给出 $B$ 个候选 token $\mathbf{x}^{1:B}$，目标模型只需一次前向就能并行算出这些位置的条件分布，再按规则决定接受多少。独立并行起草时，联合提案分布写成边缘概率的乘积：

$$
q(\mathbf{x}^{1:B}\mid\mathbf{c}) = \prod_{i=1}^{B} q(\mathbf{x}^i\mid\mathbf{c})
$$

在前面 token 均被接受的前提下，第 $i$ 个 token 的接受概率为 $a(\mathbf{x}^i)=\min\left(1,\frac{p_\theta(\mathbf{x}^i\mid\mathbf{c},\mathbf{x}^{<i})}{q(\mathbf{x}^i\mid\mathbf{c})}\right)$。这套机制保证最终输出严格服从目标模型分布，而整体速度取决于两件事：**每轮解码的延迟**和**每轮被接受的 token 数**。

### 轻量起草器的瓶颈与统一主干的代价

主流方法用轻量辅助起草器压低成本，例如预测头路线的 Medusa、EAGLE-3、Hydra，以及独立并行草稿模型的 DFlash、DSpark。问题是它们的参数容量远小于目标模型，提案质量存在天花板；已有工作还报告 DFlash 和 EAGLE-3 在超出起草器训练窗口的长上下文上出现接受率下滑。

既然小模型不够准，一个自然的想法是**让目标模型自己当起草器**：一方面提案质量更高、长上下文泛化更好，另一方面验证和起草可以共享同一份主干权重。但已有“自投机”方案各有硬伤：

- **串行两次前向**：如 Nemotron-Labs Diffusion 的线性自投机模式、Uno、SoloSpec，先用共享主干起草、再跑一次主干验证。每轮要完整加载两次模型权重，吞吐被拖累。
- **穷举前缀的二次解码（Quadratic Decoding）**：如 TiDAR 等方案，把验证和下一轮起草合并进一次前向，但为长度 $B$ 提案的每一个可能接受前缀 $k\in\{0,\dots,B\}$ 都准备长度 $B$ 的后续草稿。这会产生 $O(B^2)$ 个起草位置，带来大量计算和激活显存开销——而验证结束后，真正能被保留下来的只有其中一个后续草稿。

为什么“一次前向多塞一些位置”划算？因为在单用户、低并发的自回归解码场景下，推理处于**显存带宽受限（memory-bound）**状态，瓶颈在于把模型权重从显存搬进计算单元。只要额外增加 token 位置不突破计算瓶颈，多处理几十个位置的边际延迟非常低。FuseSpec 正是利用这一点，把计算花在“少数高概率前缀”上，将开销压到 $O(MB)$（$M$ 为选出的前缀数）。

### 关键基础：按行开关的 LoRA

要在同一个模型里同时跑“因果验证”和“并行起草”两种模式，FuseSpec 在冻结主干 $F_\theta$ 的线性层上叠加 LoRA 低秩更新 $\Delta W_{\theta_\Delta}^{(\ell)}=\frac{\alpha}{r}B_{\theta_\Delta}^{(\ell)}A_{\theta_\Delta}^{(\ell)}$，并引入确定性的按行门控 $h^t$：

$$
y^{(\ell,t)} = W_\theta^{(\ell)}x^{(\ell,t)} + h^t\,\Delta W_{\theta_\Delta}^{(\ell)}x^{(\ell,t)},\qquad
h^t = \begin{cases} 0, & \text{NTP 目标验证行} \\ 1, & \text{MTP 起草行} \end{cases}
$$

验证行的 $h^t=0$，完全走原始预训练权重和标准因果注意力，因此精确验证不受适配器干扰；起草行的 $h^t=1$，启用 LoRA 残差并配合块内双向注意力实现并行多 token 预测（MTP）。这个设计是整套方法能“合二为一”的地基。

## 二、核心方法：FuseSpec 如何工作？

解决了“为什么要共享主干”的问题后，接下来的核心难题是：**在还不知道本轮真正接受了多少 token 时，该从哪些位置提前起草下一轮，才能既不白算、又能接得上？**

### 2.1 推理总览：验证与下一轮起草一次完成

![FuseSpec 推理流程总览](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.37709/assets/graphical_abstract.png)

> 图解：FuseSpec 推理分为三步。（1）轻量 micro-verifier 复用当前草稿的特征，预测临时的接受前缀长度；（2）共享主干在同一次前向中完成两件事——关闭 LoRA 适配器验证当前提案，同时开启适配器从选定的候选前缀并行起草后续 token 块；（3）精确验证推进已提交上下文后，保留“不超过真实接受长度的最长预测前缀”所对应的草稿及其特征，直接作为下一轮提案的基础。

给定当前上下文 $\mathbf{c}$ 和提案 $\mathbf{x}^{1:B}$，临时接受策略 $\pi$ 先预测 $M$ 个候选接受前缀长度：

$$
(\hat k_1,\ldots,\hat k_M) = \pi(\mathbf{h}^{1:B},\mathbf{x}^{1:B}),\qquad 1\le \hat k_1<\cdots<\hat k_M\le B
$$

这里的 $\mathbf{h}^{1:B}$ 是起草时已经算出的特征，不需要额外跑模型。每个候选长度 $\hat{k}_i$ 对应一个假设已提交的上下文 $\mathbf{c}\circ\mathbf{x}^{1:\hat{k}_i}$。FuseSpec 为每个候选前缀准备 $B$ 个未来查询位置（初始为 $\texttt{[MASK]}$），拼成一个融合输入：

$$
\mathbf{x}_{\mathrm{input}} = \Bigl[\underbrace{\mathbf{x}^{1:B}}_{\text{验证}},\; \underbrace{\mathbf{m}_{\hat{k}_1}^{1:B}}_{\text{从 }\hat{k}_1\text{ 起草}},\; \ldots,\; \underbrace{\mathbf{m}_{\hat{k}_M}^{1:B}}_{\text{从 }\hat{k}_M\text{ 起草}}\Bigr]
$$

一次前向同时产出验证分布和 $M$ 份下一轮草稿分布：

$$
\Bigl(\{p(\mathbf{x}^i\mid\mathbf{x}^{<i})\}_{i=1}^B,\; \{q_{\hat{k}_i},\mathbf{h}_{\hat{k}_i}\}_{i=1}^M\Bigr) \gets F_{\theta,\theta_\Delta}\bigl(\mathbf{x}_{\mathrm{input}};\mathcal{M}\bigr)
$$

信息隔离靠结构化注意力掩码 $\mathcal{M}$ 保证，规则非常干净：

- 所有行都能 attend 缓存前缀 $\mathcal{C}$；
- **验证行** $v_i$：只能因果地 attend $\{v_1,\dots,v_i\}$，看不到任何起草行，且 LoRA 门控关闭；
- **起草分支** $\mathcal{D}_{\hat{k}}$：只能 attend 缓存前缀、被选中的提案前缀 $\{v_j:j\le \hat{k}\}$，以及**本分支内部的所有查询行**（分支内双向注意力，不同分支之间完全隔离）。

也就是说，如果 $B=3$、选了 $\hat{k}_1=1$ 和 $\hat{k}_2=3$ 两个前缀，打包后的查询矩阵一共 $B(M+1)=9$ 行，其可见范围如下表所示：

| 查询行 | 可 attend 的键（Key）范围 |
| --- | --- |
| 验证行 $\mathbf{x}^1,\mathbf{x}^2,\mathbf{x}^3$ | 缓存前缀 $\mathbf{c}$ + 各自的因果前缀（如 $\mathbf{x}^2$ 只见 $\mathbf{x}^1,\mathbf{x}^2$） |
| 分支 1（$\hat{k}=1$）的查询行 $\mathbf{m}^{2:4}$ | 缓存 $\mathbf{c}$ + $\mathbf{x}^1$ + 本分支 3 个查询行（互相可见） |
| 分支 2（$\hat{k}=3$）的查询行 $\mathbf{m}^{4:6}$ | 缓存 $\mathbf{c}$ + $\mathbf{x}^1,\mathbf{x}^2,\mathbf{x}^3$ + 本分支 3 个查询行（互相可见） |

验证结束后，精确验证给出真实接受长度 $k^\star$。所有 $\hat{k}>k^\star$ 的分支都建立在未被接受的 token 上，直接丢弃。FuseSpec 优先取**最长对齐分支** $k^\dagger=\max\{\hat{k}_i:\hat{k}_i\le k^\star\}$，把这份草稿在 $k^\star$ 之后的那段尾部截取下来复用；若 $k^\dagger<k^\star$（即真实接受长度落在两个选中前缀之间），则对齐后剩下的尾部会结合前一个 bigram 修正头（Bigram Correction Head）顺序补全为“修正复用尾部（corrected reused tail）”。由于目标模型至少会采样出一个权威首 token，每一轮都保证至少提交一个 token，严格不丢进度。

### 2.2 自适应并行草稿预算与前缀选择：选几个、选哪里？

多选几个前缀能提高“押中”真实接受长度的概率，但也会增加 fused forward 的耗时。FuseSpec 在每一轮 $t$ 联合决定选多少个前缀 $M$ 以及具体选哪些位置，优化目标为：

$$
\widehat{\pi}_t \in \arg\max_{\pi}\Bigl[\underbrace{\mathbb{E}_{\pi}[k^\star]}_{\text{期望推进进度}} + \underbrace{\Pr_{\pi}(k^\star\in\widehat{\mathcal{K}}_\pi)}_{\text{精确命中选中前缀的概率}} - \underbrace{\gamma_t|\widehat{\mathcal{K}}_\pi|}_{\text{延迟惩罚}}\Bigr]
$$

**第一步：怎么估计命中概率？** Micro-verifier 为第 $i$ 个提案 token 给出接受概率 $v_i=a_\phi(\mathbf{x}^i)$，起草器自己给该 token 的概率为 $d_i$。两者在 logit 空间按 8:2 加权融合：

$$
b_i=\sigma\!\left(0.8\,\operatorname{logit}(v_i)+0.2\,\operatorname{logit}(d_i)\right)
$$

之所以不把 $d_i$ 简单平均进去，是因为“草稿概率低”往往只是分布本身熵高（不确定），并不代表草稿和目标模型不一致。因此 $b_i$ 只用来**向上修正** micro-verifier 的估计，对全新草稿或完整后继草稿使用 $\widetilde v_i=\max\{v_i,b_i\}$；而对继承自旧上下文的“修正复用尾部”，保守起见只用 $\widetilde v_i=v_i$。

令 $S_k$ 为前 $k$ 个提案 token 全部被接受的概率（规定 $S_1=1$，$k\ge2$ 时 $S_k=\prod_{i=2}^{k}\widetilde v_i$），令 $w_k=S_k-S_{k+1}$ 表示“恰好接受前 $k$ 个、第 $k+1$ 个被拒”的概率质量。验证最多看到 $\hat{k}_M$，所有超过该位置的情况都归入终点质量 $S_{\hat{k}_M}$，于是有：

$$
\mathbb{E}_{\pi}[k^\star]=\sum_{j=1}^{\hat{k}_M}S_j,\qquad
\Pr_{\pi}(k^\star\in\widehat{\mathcal{K}}_\pi)=S_{\hat{k}_M}+\sum_{i=1}^{M-1}w_{\hat{k}_i}
$$

这个覆盖率的直觉很清晰：要么真实接受长度直接落在选中的前缀集合里，要么落在最大选中前缀之外（超出 horizon 的部分一并算入覆盖，因为此时最大前缀依然可用）。

**第二步：延迟惩罚 $\gamma_t$ 怎么定？** 系统在在线推理过程中，从“上下文长度桶、提案宽度桶、尾部来源都相同且间隔在 32 轮以内”的历史轮次对中，用延迟差除以草稿数差来估计每多一个草稿的边际延迟 $\widehat s_t$（ms/草稿）。初始用前 4 次估计的均值，之后用权重 $1/8$ 的指数滑动平均更新。当提案有效位置不少于 5 个时，取 $\gamma_t=\lambda_{\mathrm{lat}}\max\{\widehat s_t,0\}$（$\lambda_{\mathrm{lat}}=0.5$），否则用默认值 $\gamma_t=0.12$。估计按温度区间分组、按请求重置。

**第三步：动态规划求解。** 设 $D_m(t)$ 为从 $\{1,\dots,t\}$ 中选出恰好 $m$ 个前缀长度能得到的最大总覆盖权重（即 $\sum w_{\hat k_i}$），递推式为：

$$
D_m(t)=\max\left\{D_m(t-1),\; D_{m-1}(t-1)+w_t\right\}
$$

对于任意给定的 $(M,\hat{k}_M)$ 组合，由于最大前缀 $\hat{k}_M$ 必选，剩下只需在它下方选 $M-1$ 个前缀，覆盖得分就是 $S_{\hat{k}_M}+D_{M-1}(\hat{k}_M-1)$。把这个分数代入总目标式即可选出最优 $(M,\{\hat{k}_i\})$ 并回溯。结合前缀和，整个搜索的时间和空间复杂度仅为 $O(BM_{\max})$。生产配置中，Qwen3-8B、Qwen3-14B 和 Gemma4-26B-A4B 的 $M_{\max}=5$，混合循环架构的 Qwen3.8-27B 的 $M_{\max}=2$；对于修正复用尾部，策略会先保留前缀长度 1（对应权威目标 token 之后的修正位置），因此其分支数 $M\ge2$。

![并行草稿数的延迟与接受长度权衡](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.37709/assets/anchor_budget_tradeoff.png)

> 图解：Qwen3-14B（FP8）在 GSM8K 上，横轴为实测解码轮延迟，纵轴为每次目标模型前向的接受 token 数 $\tau$。散点对应并行草稿数 $M=1,\dots,8$，绿色五角星标出帕累托更优的配置点。可以看到 $M$ 较小的时候增加草稿数非常划算，但继续增大 $M$ 后延迟上涨明显加快、收益却趋于平缓。

论文在 GSM8K 上的定量数据印证了这条曲线的形状：$M$ 从 1 增加到 2 时，$\tau$ 提升 **9.7%**，轮延迟只增加 **1.8%**；从 $M=1$ 到 $M=5$ 轮延迟共增加 18%，而从 $M=1$ 到 $M=8$ 则增加 57%；尤其是 $M$ 从 5 增到 8 时，$\tau$ 只多 **1.2%**，延迟却暴涨 **34%**。这正是“不能把前缀铺满，必须挑重点”的直接原因。

下表对比了不同临时接受策略在固定草稿数下的表现（Qwen3-8B，SPEED-Bench 16K 与 32K 汇总，贪心解码）：

| 临时接受策略 | $\tau$（$M=3$） | $\tau$（$M=5$） |
| --- | --- | --- |
| Top-$M$（按起草器置信度 $d_i$ 选） | 3.84 | 4.14 |
| Top-$M$（按 micro-verifier 置信度 $v_i$ 选） | 3.92 | 4.23 |
| 连续前缀（以 micro-verifier 置信度 $\ge0.5$ 的最长长度 $\hat k$ 为终点向前取 $M$ 个） | 5.04 | 5.24 |
| 均匀间隔前缀（在 $1$ 到 $\hat k$ 之间均匀取 $M$ 个） | 5.24 | 5.36 |
| **动态规划（FuseSpec 默认）** | **5.29** | **5.42** |

可以看到，同样是 micro-verifier 打分，Top-$M$ 只挑“单个 token 最稳”的位置，容易把草稿都挤在开头一小段；而动态规划直接优化“整体覆盖概率 + 期望进度”，在 $M=3,5$ 下比按起草器置信度 Top-$M$ 高出 **31%–38%**，比按 micro-verifier 置信度 Top-$M$ 高出 **28%–35%**。

### 2.3 模型架构：三个组件各管一件事

FuseSpec 在冻结目标主干之外只加三个可训练组件：起草 LoRA 适配器、二元组修正头（Bigram Correction Head）和微型验证器（Micro-verifier）。

#### （1）起草 LoRA 与软嵌入自条件（Self-Conditioning）

物理草稿块固定为 $B=16$ 个位置。全新起草时输入 16 个 $\texttt{[MASK]}$ 嵌入；验证前会把第 1 个提案位置替换为权威目标 token（取自目标分布 $p$），剩下最多 15 个位置留给草稿候选。

对于“续写复用”场景，如果选中的前缀长度 $\hat{k}_i$ 小于当前提案有效长度 $B$，那么逻辑位置落在 $(\hat{k}_i, B]$ 之间的重叠位置本来就有上一轮算好的草稿分布 $q^j$。FuseSpec 不把这些位置粗暴重置成 $\texttt{[MASK]}$，而是取 $q^j$ 中概率最高的 64 个非 $\texttt{[MASK]}$ token，用概率加权的输入嵌入均值作为下一轮查询的初始嵌入（训练时用 $\operatorname{sg}$ 阻断梯度）：

$$
\widetilde{\mathbf{e}}^{\,j} = \operatorname{sg}\!\left(\frac{\sum_{\mathbf{x}\in\mathcal{C}_j} q^j(\mathbf{x})\mathbf{e}_{\mathbf{x}}}{\sum_{\mathbf{x}\in\mathcal{C}_j} q^j(\mathbf{x})}\right)
$$

只有超出原提案范围的新位置 $j>B$ 才使用 $\texttt{[MASK]}$ 嵌入。这相当于把上一轮对后续内容的“预判印象”平滑地带入下一轮，减少反复从零猜起的抖动。

LoRA 适配器秩 $r=512$、$\alpha=1024$、dropout 为 0。对 Qwen3-8B、Qwen3-14B、Gemma4-26B-A4B，作用于注意力的 Q、K、V、O 投影；对混合注意力-循环架构的 Qwen3.8-27B，还额外适配 gated delta network 的 `in_proj_qkv` 和 `out_proj`。四个模型的 LoRA 适配器参数量分别为：Qwen3-8B 490M、Qwen3-14B 670M、Qwen3.8-27B 990M、Gemma4-26B-A4B 370M（均不含冻结主干和预测头）。

#### （2）Bigram Correction Head：补上并行草稿的“前后依赖”

并行 MTP 的弱点是各位置独立预测，容易出现相邻 token 不搭（比如前半截和后半截拼不成合理短语）。FuseSpec 用一个轻量修正头，结合草稿隐状态 $\mathbf{h}^i$ 和前一个已选 token 的嵌入 $\mathbf{e}_{\mathbf{x}^{i-1}}$，对草稿 logits 排名前 $K=256$ 的候选重新打分。设 $\boldsymbol{\ell}_i\in\mathbb{R}^K$ 为原始 top-$K$ logits，$\mathbf{O}_i\in\mathbb{R}^{K\times d}$ 为候选 token 的冻结输出嵌入，修正后的分数为：

$$
\mathbf{s}_i = \lambda\,\boldsymbol{\ell}_i + \mathbf{O}_i W_o^\top\operatorname{MLP}\!\left(W_h\mathbf{h}^i + W_e\mathbf{e}_{\mathbf{x}^{i-1}}\right)
$$

其中 $W_h,W_e,W_o$ 把三者投影到 256 维空间，$\lambda$ 是可学习标量，MLP 中间层为 $256\to512\to256$（SiLU 激活）。从左到右逐个位置归一化并贪心或采样选 token，后续位置就能看到前一个位置刚选出的 token 嵌入。相比 DSpark 面向全词表、只看前驱 token 的 Markov head，这个头额外利用了当前草稿隐状态，且只在 top-256 候选上计算；相比 DFlash-2 用逐元素门控混合特征，这里用 MLP 做非线性混合。该头参数量仅约 2.43M–4.20M。

#### （3）Micro-verifier：用现成特征预判接受率

Micro-verifier $g_\phi$ 直接吃起草阶段已经算好的隐状态（首层与末层状态经加权融合后拼接同位置 token 嵌入，共 $2H$ 维）、候选 token 嵌入和因果上下文特征，输出每个提案 token 被目标模型接受的预测概率 $v_i\in[0,1]$：

$$
\mathbf{a}_\phi(\mathbf{x}^{1:B}) = g_\phi\bigl(\mathbf{h}^{1:B},\mathbf{x}^{1:B},\mathbf{c}\bigr)
$$

特征融合采用零初始化的可学习标量 $a_\ell$，让模型训练初期等价于只用末层特征，再逐步学会吸收浅层信息：

$$
\tilde{h}_j = h_j^{(L)} + \sum_{\ell \in \mathcal{T}\setminus\{L\}} a_\ell\,\operatorname{LayerNorm}\!\left(h_j^{(\ell)}\right)
$$

下表汇总了 Micro-verifier 与 Bigram Correction Head 的具体结构规格：

| 组件 | 规格项 | 配置 |
| --- | --- | --- |
| Micro-verifier | 输入特征 | 首/末层状态融合拼接同位置 token 嵌入（共 $2H$ 维，$H$ 为主干隐宽） |
|  | 输入投影 | $2H\to176$，上下文行与草稿行共享 |
|  | 上下文 / 草稿长度 | 最多 32 个已验证 token + 16 个草稿位置，使用可学习位置嵌入 |
|  | Transformer | 4 层 Pre-Norm，隐宽 176 |
|  | 注意力 | 8 头；草稿位置可 attend 已验证上下文和自身的因果草稿前缀 |
|  | FFN | 宽度 704，GELU，dropout 0 |
|  | 输出 | $176\to1$ 经 sigmoid 输出每个位置的接受概率 |
|  | 参数量 | 2.50M–3.31M（随目标模型而变） |
| Bigram Correction Head | 输入 | 草稿隐状态、前一选中 token 嵌入、候选 LM-head 输出嵌入行 |
|  | 投影 | 三个无偏置 $H\to256$ 投影 |
|  | 修正 MLP | 状态与前驱投影求和后过 $256\to512\to256$，SiLU |
|  | 候选打分 | 草稿 logits 的可学习缩放 + 与投影候选表示的点积修正 |
|  | 候选集 | 每位置取草稿 top-256，从左到右顺序选 token |
|  | 参数量 | 2.43M–4.20M |

把微验证器的开销单独算一笔账，就能明白它为什么“轻到可以忽略”：在单张 GB200 GPU、并发 1、CUDA Graph 与 FP8 条件下，融合后的 4 层 micro-verifier 延迟恒定约 0.153–0.155 ms，且几乎不随 $M$（1 到 5）或输入长度变化：

| 目标模型 | Micro-verifier 延迟（ms） | 占整轮解码延迟比例 | 参考整轮延迟范围（ms，1K–32K 输入） |
| --- | --- | --- | --- |
| Qwen3-8B | 0.155 | 2.90%–3.71% | 4.17–5.34 |
| Qwen3-14B | 0.153 | 2.20%–2.70% | 5.69–6.98 |
| Qwen3.8-27B | 0.153 | 1.44%–1.58% | 9.71–10.63 |
| Gemma4-26B-A4B | 0.154 | 2.79%–3.14% | 4.90–5.52 |

最后看总参数账。下表对比了各方法新增的可训练参数（含 LoRA、修正头和 micro-verifier，不含冻结主干参数与嵌入层）：

| 目标模型 | EAGLE-3 | DFlash | DSpark | FuseSpec |
| --- | --- | --- | --- | --- |
| Qwen3-8B | 302M | 1.1B | 1.1B | 497M |
| Qwen3-14B | 498M | 1.8B | 1.9B | 679M |
| Qwen3.8-27B | 514M | 1.8B | 2.0B | 997M |
| Gemma4-26B-A4B | 133M | 430M | 564M | 373M |

FuseSpec 的新增参数比 DFlash 和 DSpark 至少少 13%，相比 DSpark 在四个模型上分别少约 55%、64%、50% 和 34%。

### 2.4 联合训练：冻结主干，两轮草稿一次反传

训练时冻结目标模型参数 $\theta$，只更新 LoRA 参数 $\theta_\Delta$、bigram 头参数 $\psi$ 和 micro-verifier 参数 $\phi$。为了缩小“训练时只吃干净教师前缀”和“推理时要基于自己上一轮的草稿做决策”之间的差距，训练采用**自条件（self-conditioning）**：先从保存的目标模型轨迹 $\mathcal{R}$ 里采样前缀 $\mathbf{c}$ 和真实续写 $\mathbf{y}$，生成第一轮草稿并做精确验证；然后完全按照推理时的前缀选择和嵌入携带规则，构造第二轮的自条件草稿块。两轮都接受干净教师监督，两轮的损失汇总后只做**一次反向传播和一次优化器更新**。

三类损失的设计各有侧重：

1. **起草损失 $\mathcal{L}_{\mathrm{draft}}$**：让并行草稿分布 $q_i$ 贴近冻结目标分布 $p_i$，同时拟合真实轨迹 token $\mathbf{y}^i$。其中 $\operatorname{TV}(p,q)=\frac12\lVert p-q\rVert_1$，$\lambda_{\mathrm{TV}}=2.7$、$\lambda_{\mathrm{CE}}=0.3$，并给靠前位置更高的权重 $\exp(-j/7)$（$j$ 为块内从 0 开始的位置索引）：

$$
\mathcal{L}_{\mathrm{draft}} = \mathbb{E}_i\!\left[\lambda_{\mathrm{TV}}\operatorname{TV}(p_i,q_i)-\lambda_{\mathrm{CE}}\log q_i(\mathbf{y}^i)\right]
$$

2. **Bigram 修正损失 $\mathcal{L}_{\mathrm{bigram}}$**：只在草稿 top-$K$（$K=256$）候选集合 $\mathcal{C}_i$ 上计算，目标分布与修正分布都在 $\mathcal{C}_i$ 上归一化（$p_i^K$、$r_i^\psi=\operatorname{softmax}_{\mathcal{C}_i}(\mathbf{s}_i)$），交叉熵只在真实 token 落入候选集的位置集合 $\mathcal{I}_K$ 上统计。计算时阻断草稿特征和原始 logits 的梯度，**只更新 $\psi$**，避免修正头的目标反过来干扰主干适配器：

$$
\mathcal{L}_{\mathrm{bigram}} = \lambda_{\mathrm{TV}}\mathbb{E}_i[\operatorname{TV}(p_i^K,r_i^\psi)] - \lambda_{\mathrm{CE}}\mathbb{E}_{i\in\mathcal{I}_K}[\log r_i^\psi(\mathbf{y}^i)]
$$

3. **Micro-verifier 损失 $\mathcal{L}_{\mathrm{microverify}}$**：只在“同一草稿块中排在它前面的 token 全部与保存轨迹一致”的位置集合 $\mathcal{I}_{\mathrm{MV}}$ 上训练（保证前缀条件成立），软标签就是精确投机采样的接受概率 $\min(1, p_i(\mathbf{x}^i)/r_i^\psi(\mathbf{x}^i))$，用二元交叉熵拟合：

$$
\mathcal{L}_{\mathrm{microverify}} = \mathbb{E}_{i\in\mathcal{I}_{\mathrm{MV}}}\operatorname{BCE}\!\left(a_\phi(\mathbf{x}^i),\,\min\!\left(1,\frac{p_i(\mathbf{x}^i)}{r_i^\psi(\mathbf{x}^i)}\right)\right)
$$

总目标即三项之和 $\mathcal{L}_{\mathrm{joint}}=\mathcal{L}_{\mathrm{draft}}+\mathcal{L}_{\mathrm{bigram}}+\mathcal{L}_{\mathrm{microverify}}$。

工程与数据配置同样值得复现者参考：

- **离线轨迹采集**：使用 Nemotron Post-Training Dataset v2 中数学、代码、聊天和 STEM 部分的 prompt。Qwen 目标模型分别用贪心、$T=0.7$、$T=1.0$ 解码采集，Gemma 用贪心和 $T=1.0$。丢弃空 prompt、渲染后超过 4096 token 的 prompt（不截断）以及短于 32 token 的回复后，每个目标模型保留约 158 万条轨迹（Qwen3-14B 约 134 万条，不同温度间 prompt 可能重复）。单条生成上限 2048 token，单条 prompt-completion 总长不超过 6144 token，只存 token 序列，特征在训练时重算。
- **优化器与超参**：AdamW（$\beta_1=0.9,\beta_2=0.999$，$\epsilon=10^{-8}$，权重衰减 0.01，梯度裁剪 1，随机种子 672）。LoRA 峰值学习率 $10^{-4}$，micro-verifier 和 bigram 头峰值学习率 $10^{-3}$；20 步 warmup 后余弦衰减。训练步数：Qwen3-8B/14B 为 50,000 步，Qwen3.8-27B 为 20,000 步，Gemma4-26B-A4B 为 25,000 步，均不足训练语料的 1 个 epoch。主干与 LoRA 用 BF16 计算，micro-verifier 和 bigram 头用 FP32。
- **批次块数控制**：沿用 DSpark 按完整 rollout 组 batch 的方式，以基线平均每步的草稿块数为全局目标预算 $N_{\mathrm{blk}}$（四个模型依次为 1,972、1,880、2,618、2,043，计入两轮草稿块）。第 $t$ 步累积完整 rollout 直到块数 $n_t$ 满足下式，多余块数通过 $c_t$ 结转到下一步，跨 GPU 打包微批次并对分子分母做全局归一化：

$$
n_t \ge \max(512,\; N_{\mathrm{blk}}-c_{t-1}),\qquad c_t = c_{t-1}+n_t-N_{\mathrm{blk}}\quad(c_0=0)
$$

- **Train-matched 基线公平对比**：EAGLE-3、DFlash、DSpark 在同一批保存轨迹上从头训练，统一用 16-token 起草窗口、50,000 步更新（4 个节点、每节点 8 张 H100），学习率 $10^{-4}$，loss decay $\gamma=7$（DFlash/DSpark）。起草层数遵循各原论文推荐：EAGLE-3 用 1 层，DFlash 和 DSpark 用 5 层。

### 2.5 推理 Serving 优化与模型发布

算法层面的“一次前向”要变成真实的吞吐优势，离不开底层推理引擎配合。作者将 FuseSpec 以 serving patch 的形式接入 **SGLang**，保留其 HTTP 接口、分词和请求队列，替换底层 prefill 与 decode 后端：

- **打包执行与片上控制流**：验证块与多个下一轮草稿块在一次主干前向中处理，摊薄模型权重读取；联合注意力 kernel 在同一层内同时处理验证查询和草稿查询及各自的掩码。
- **Conditional CUDA Graphs 与预捕获路径**：针对不同并行草稿数 $M$ 预捕获执行图，把前缀选择、提案生成、micro-verification、接受判断、KV-cache 和循环状态更新全部留在 GPU 上完成，避免每轮解码与 CPU 主机同步。
- **专用 kernel 与通用融合**：融合 micro-verifier kernel 降低启动开销和中间显存读写；bigram 头预计算并缓存投影后的候选嵌入，在设备端融合 logit 修正。同时复用 RMSNorm、RoPE、激活和量化的标准融合算子，并针对每个模型和上下文长度调优 GEMM/注意力配置、缓存执行计划。这些通用优化在公平对比中也同样应用到了基线方法上。

作者承诺开源训练好的 FuseSpec 权重、推理运行时和 SGLang patch，对应的 Hugging Face 仓库分别为：

- Qwen3.8-27B：`https://huggingface.co/nvidia/FuseSpec-Qwen3.8-27B`
- Qwen3-8B：`https://huggingface.co/nvidia/FuseSpec-Qwen3-8B`
- Qwen3-14B：`https://huggingface.co/nvidia/FuseSpec-Qwen3-14B`
- Gemma4-26B-A4B：`https://huggingface.co/nvidia/FuseSpec-Gemma4-26B-A4B`

## 三、实验验证：接受长度与真实吞吐表现如何？

机制设计得再巧，最终也要看“每次大模型前向能吐出多少个有效 token”和“墙上时钟一秒能跑多少 token”。下面分别看这两类指标以及消融实验。

### 3.1 评测设置与指标口径

- **目标模型**：Qwen3-8B、Qwen3-14B、Qwen3.8-27B（混合循环架构）以及 MoE 模型 Gemma4-26B-A4B。
- **基准测试**：
  - SPEED-Bench 吞吐子集（throughput split）：3 种熵区间（高 H、混合 M、低 L）× 5 种标称输入长度（1K、2K、8K、16K、32K），共 15 个单元格，每格 512 个 prompt（总计 7,680 条）。各输入长度均值对 3 个熵组等权平均，总均值对 15 个单元格等权平均。
  - SPEED-Bench 质量子集（qualitative split）：713 个 prompt，覆盖代码、数学、推理、多语言、人文、问答、RAG、角色扮演、STEM、摘要、写作 11 个领域。
  - 额外 9 个基准（对齐 DSpark 评测设置）：数学为 GSM8K（1,319 题）、MATH-500（500 题）、AIME 2025（30 题）；代码为 MBPP-sanitized（257 题）、HumanEval（164 题）、LiveCodeBench（1,055 题）；聊天为 Stanford Alpaca 固定 500 prompt 子集、Arena-Hard-v2（750 条）、MT-Bench（全部 80 组双轮对话，第二轮基于各自生成的第一轮回复继续评测）。
- **指标定义**：核心效率指标为接受长度 $\tau$（每次目标主干物理 decode 前向提交的 token 数）。对一组请求池化统计：

$$
\tau = \frac{\sum_i N_i}{\sum_i F_i}
$$

其中 $N_i$ 为首个 `[EOS]` 之前且在输出上限内提交的 token 数（含修正 token 和 bonus token），$F_i$ 为物理主干 decode 前向次数。**一次融合验证+起草前向无论 $M$ 多大都只计 1 次**；prompt prefill 和独立辅助起草器前向不计入（但对于共享主干且串行起草/验证的 Uno，起草和验证各调用一次主干，因此计为 2 次物理前向）。

- **采样与精度**：所有方法共享 prompt、模板和渲染策略，关闭 reasoning mode，不做 prompt 截断，输出上限 2,048 token，不加 presence/frequency penalty。贪心解码用 argmax；采样时 Qwen 用 $T=0.7$、top-$k=20$、top-$p=0.8$，Gemma 用 $T=1.0$、top-$k=64$、top-$p=0.95$。接受长度实验在 BF16 下测，吞吐与速度实验在单张 GB200 GPU、并发数为 1（单请求，面向延迟敏感的端侧/单用户场景）、FP8 主干下测。FuseSpec 最大验证宽度不超过 16 token（$M_{\max}$ 同前述配置）。
- **第三方公开权重（off-the-shelf）**：作者原仓库缺对应模型权重时使用社区公开版——Qwen3-14B 用 DeepSeek 的 DFlash（配置 `block_size` 为 7）；Qwen3.8-27B 用 Red Hat AI 的 DSpark（`block_size` 8）；Gemma4-26B-A4B 用 SambaNova 的 DSpark（`block_size` 16）。此外在 Qwen3.8-27B 上还对比了 off-the-shelf DFlash-2，在 Qwen3-8B 上对比了共享主干但串行两次前向的 Uno。由于 off-the-shelf 权重自带草稿长度（如推荐的 7 或 8 token）且训练数据不同，论文把它作为补充对照，核心受控对比看 train-matched 基线。

### 3.2 接受长度 $\tau$：长上下文优势尤其明显

先看 SPEED-Bench 吞吐子集在贪心解码下的总体结果（每个输入长度已对该长度的高/中/低三种熵组取平均，BF16）：

| 目标模型 | 训练方式 | 方法 | 1K | 2K | 8K | 16K | 32K | 总平均 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | Off-the-shelf | DFlash | 3.9 | 4.1 | 3.1 | 2.5 | 1.8 | 3.1 |
| Qwen3-8B | Off-the-shelf | DSpark | 4.0 | 4.1 | 3.6 | 3.4 | 3.1 | 3.7 |
| Qwen3-8B | Train-matched | EAGLE-3 | 3.5 | 3.6 | 3.5 | 3.5 | 3.2 | 3.5 |
| Qwen3-8B | Train-matched | DFlash | 3.3 | 3.5 | 3.5 | 3.3 | 2.9 | 3.3 |
| Qwen3-8B | Train-matched | DSpark | 3.6 | 3.8 | 3.7 | 3.5 | 3.2 | 3.6 |
| Qwen3-8B | Train-matched | **FuseSpec** | **4.5** | **4.8** | **5.3** | **5.2** | **4.8** | **4.9** |
| Qwen3-14B | Off-the-shelf | DFlash | 3.5 | 3.6 | 3.5 | 3.4 | 3.2 | 3.4 |
| Qwen3-14B | Off-the-shelf | DSpark | 3.8 | 4.0 | 3.7 | 3.7 | 3.6 | 3.8 |
| Qwen3-14B | Train-matched | EAGLE-3 | 3.2 | 3.4 | 3.4 | 3.5 | 3.3 | 3.4 |
| Qwen3-14B | Train-matched | DFlash | 3.1 | 3.3 | 3.3 | 3.2 | 2.9 | 3.2 |
| Qwen3-14B | Train-matched | DSpark | 3.4 | 3.6 | 3.6 | 3.5 | 3.2 | 3.5 |
| Qwen3-14B | Train-matched | **FuseSpec** | **4.3** | **4.7** | **4.9** | **5.1** | **4.4** | **4.7** |
| Qwen3.8-27B | Off-the-shelf | DFlash-2 | **4.2** | 4.3 | 3.9 | 4.0 | 4.0 | 4.1 |
| Qwen3.8-27B | Off-the-shelf | DSpark | 3.9 | 4.0 | 3.7 | 3.8 | 3.8 | 3.8 |
| Qwen3.8-27B | Train-matched | EAGLE-3 | 3.5 | 3.6 | 3.4 | 3.2 | 3.1 | 3.4 |
| Qwen3.8-27B | Train-matched | DFlash | 3.4 | 3.6 | 3.6 | 3.5 | 3.3 | 3.5 |
| Qwen3.8-27B | Train-matched | DSpark | 3.7 | 3.9 | 4.0 | 3.8 | 3.5 | 3.8 |
| Qwen3.8-27B | Train-matched | **FuseSpec** | 4.1 | **4.4** | **4.9** | **5.2** | **5.0** | **4.7** |
| Gemma4-26B-A4B | Off-the-shelf | DFlash | 3.3 | 3.4 | 3.1 | 3.1 | 3.1 | 3.2 |
| Gemma4-26B-A4B | Off-the-shelf | DSpark | 3.5 | 3.5 | 3.1 | 2.9 | 2.9 | 3.2 |
| Gemma4-26B-A4B | Train-matched | EAGLE-3 | 3.0 | 2.9 | 2.2 | 2.0 | 1.9 | 2.4 |
| Gemma4-26B-A4B | Train-matched | DFlash | 3.0 | 2.9 | 2.5 | 2.5 | 2.6 | 2.7 |
| Gemma4-26B-A4B | Train-matched | DSpark | 3.1 | 3.1 | 2.6 | 2.6 | 2.7 | 2.8 |
| Gemma4-26B-A4B | Train-matched | **FuseSpec** | **4.1** | **4.3** | **4.7** | **4.9** | **4.8** | **4.6** |

几个非常直观的观察：

- 在全部四个目标模型上，FuseSpec 的总平均 $\tau$ 都是第一。贪心解码下比 train-matched DSpark 高 **24%–62%**，比 off-the-shelf DSpark 高 **22%–44%**。
- **输入越长，领先优势越大**：轻量基线的 $\tau$ 普遍随上下文变长而明显衰减（例如 Qwen3-8B 上 off-the-shelf DFlash 从 1K 的 3.9 掉到 32K 的 1.8），而 FuseSpec 在 32K 依然接近 4.4–5.0。以 Qwen3-14B 贪心为例，相对 train-matched DSpark 的提升从 1K 的 27.5% 扩大到 16K 的 44.9%；在 32K 低熵输入上更是达到 train-matched DSpark 的 **2.14 倍**（相对 off-the-shelf DSpark 则从 1K 高 12.2% 扩大到 16K 高 37.8%，32K 低熵达 **1.84 倍**）。这验证了“直接用完整目标主干起草”在长上下文一致性上的优势。
- 唯一的例外是 Qwen3.8-27B 的 1K 输入：off-the-shelf DFlash-2（4.2）略好于 FuseSpec（4.1）。作者解释 Qwen3.8-27B 是混合循环架构，状态更新机制不同，因此其 $M_{\max}$ 也只设为 2。

非贪心解码（Qwen $T=0.7$，Gemma $T=1$）下趋势保持一致：

| 目标模型 | 训练方式 | 方法 | 1K | 2K | 8K | 16K | 32K | 总平均 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | Off-the-shelf | DFlash | 3.5 | 3.6 | 2.7 | 2.2 | 1.6 | 2.7 |
| Qwen3-8B | Off-the-shelf | DSpark | 3.9 | 3.9 | 3.4 | 3.3 | 2.9 | 3.5 |
| Qwen3-8B | Train-matched | EAGLE-3 | 3.2 | 3.4 | 3.3 | 3.2 | 3.0 | 3.2 |
| Qwen3-8B | Train-matched | DFlash | 3.2 | 3.3 | 3.2 | 3.1 | 2.7 | 3.1 |
| Qwen3-8B | Train-matched | DSpark | 3.4 | 3.6 | 3.5 | 3.4 | 3.0 | 3.4 |
| Qwen3-8B | Train-matched | **FuseSpec** | **4.2** | **4.6** | **5.2** | **5.1** | **4.7** | **4.8** |
| Qwen3-14B | Off-the-shelf | DFlash | 3.3 | 3.4 | 3.2 | 3.2 | 3.0 | 3.2 |
| Qwen3-14B | Off-the-shelf | DSpark | 3.7 | 3.8 | 3.5 | 3.5 | 3.4 | 3.6 |
| Qwen3-14B | Train-matched | EAGLE-3 | 3.1 | 3.2 | 3.2 | 3.3 | 3.1 | 3.2 |
| Qwen3-14B | Train-matched | DFlash | 3.0 | 3.1 | 3.1 | 3.1 | 2.7 | 3.0 |
| Qwen3-14B | Train-matched | DSpark | 3.3 | 3.4 | 3.4 | 3.3 | 3.1 | 3.3 |
| Qwen3-14B | Train-matched | **FuseSpec** | **4.2** | **4.5** | **4.8** | **5.0** | **4.4** | **4.6** |
| Qwen3.8-27B | Off-the-shelf | DFlash-2 | **4.1** | 4.1 | 3.8 | 3.9 | 3.9 | 3.9 |
| Qwen3.8-27B | Off-the-shelf | DSpark | 3.8 | 3.9 | 3.6 | 3.6 | 3.7 | 3.7 |
| Qwen3.8-27B | Train-matched | EAGLE-3 | 3.4 | 3.4 | 3.2 | 3.1 | 3.0 | 3.2 |
| Qwen3.8-27B | Train-matched | DFlash | 3.3 | 3.4 | 3.5 | 3.3 | 3.1 | 3.3 |
| Qwen3.8-27B | Train-matched | DSpark | 3.6 | 3.8 | 3.8 | 3.7 | 3.4 | 3.7 |
| Qwen3.8-27B | Train-matched | **FuseSpec** | **4.1** | **4.3** | **4.9** | **5.2** | **5.0** | **4.7** |
| Gemma4-26B-A4B | Off-the-shelf | DFlash | 2.9 | 2.9 | 2.7 | 2.6 | 2.6 | 2.7 |
| Gemma4-26B-A4B | Off-the-shelf | DSpark | 3.3 | 3.4 | 3.0 | 2.7 | 2.7 | 3.0 |
| Gemma4-26B-A4B | Train-matched | EAGLE-3 | 2.7 | 2.6 | 2.0 | 1.9 | 1.8 | 2.2 |
| Gemma4-26B-A4B | Train-matched | DFlash | 2.7 | 2.6 | 2.3 | 2.2 | 2.3 | 2.4 |
| Gemma4-26B-A4B | Train-matched | DSpark | 3.0 | 2.9 | 2.5 | 2.4 | 2.6 | 2.7 |
| Gemma4-26B-A4B | Train-matched | **FuseSpec** | **3.9** | **4.1** | **4.4** | **4.5** | **4.6** | **4.3** |

非贪心下，FuseSpec 相比 train-matched DSpark 提升 **29%–59%**，相比 off-the-shelf DSpark 提升 **27%–41%**。

再看 SPEED-Bench 质量子集的 11 个领域（全部为 train-matched 对比、贪心解码、BF16）：

![SPEED-Bench 各领域平均接受长度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.37709/assets/speedbench_categories_retrained.png)

> 图解：该图展示贪心解码下各方法在 SPEED-Bench 质量子集 11 个内容领域（代码、数学、推理、多语言、人文、问答、RAG、角色扮演、STEM、摘要、写作）及总体平均上的接受长度 $\tau$（每次目标模型前向提交的 token 数），参与对比的均为同数据训练的 train-matched 方法，主干与起草器均为 BF16。

FuseSpec 在四个目标模型的 11 个领域平均 $\tau$ 上全部排名第一：相比 train-matched DSpark，Qwen3.8-27B 提升 **6.3%**，Qwen3-8B 提升 **20.1%**，Qwen3-14B 提升 **21.8%**，Gemma4-26B-A4B 提升 **27.0%**。最亮眼的是**多语言（multilingual）领域**：尽管 FuseSpec 训练数据只用了 Nemotron 的数学、代码、聊天和 STEM 四个分区、并未专门训练多语言语料，其多语言 $\tau$ 相比 train-matched DSpark 提升了 **35%–62%**。这说明共享目标主干确实继承了预训练模型本身的跨语言能力，而不是只记住了训练分布。

跨领域的 9 个数学、代码、聊天基准结果（贪心解码，最大验证宽度 16 token；off-the-shelf 方法用其推荐草稿长度 7 或 15 token）汇总如下：

| 目标模型 | 训练方式 | 方法 | GSM8K | MATH | AIME25 | MBPP | HumanEval | LCB | MT-Bench | Alpaca | Arena-Hard | 平均 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | Off-the-shelf | Uno | 3.03 | 3.51 | 3.10 | 2.51 | 2.92 | 3.37 | 2.08 | 1.87 | 2.21 | 2.73 |
| Qwen3-8B | Off-the-shelf | DFlash | 6.22 | 7.86 | 7.11 | **5.68** | **6.39** | 7.09 | 3.38 | 2.92 | 3.44 | 5.57 |
| Qwen3-8B | Off-the-shelf | DSpark | 6.46 | 6.41 | 5.86 | 5.48 | 5.84 | 5.80 | **3.96** | **3.75** | 3.63 | 5.24 |
| Qwen3-8B | Train-matched | EAGLE-3 | 5.28 | 6.70 | 6.33 | 4.35 | 4.92 | 5.98 | 3.07 | 2.61 | 3.09 | 4.70 |
| Qwen3-8B | Train-matched | DFlash | 5.19 | 6.75 | 6.30 | 4.23 | 4.72 | 6.15 | 2.99 | 2.56 | 3.07 | 4.66 |
| Qwen3-8B | Train-matched | DSpark | 5.89 | 7.69 | 7.13 | 4.79 | 5.34 | 6.91 | 3.21 | 2.69 | 3.25 | 5.21 |
| Qwen3-8B | Train-matched | **FuseSpec** | **6.89** | **8.25** | **7.74** | 5.30 | 6.08 | **7.48** | 3.65 | 3.20 | **3.97** | **5.84** |
| Qwen3-14B | Off-the-shelf | DFlash | 6.05 | 5.90 | 5.36 | 4.85 | 5.22 | 5.30 | 3.50 | 3.31 | 3.18 | 4.74 |
| Qwen3-14B | Off-the-shelf | DSpark | 6.50 | 6.38 | 5.86 | 5.43 | 5.77 | 5.73 | **3.92** | **3.77** | 3.48 | 5.20 |
| Qwen3-14B | Train-matched | EAGLE-3 | 5.49 | 6.95 | 6.45 | 4.41 | 5.07 | 6.12 | 3.12 | 2.65 | 3.00 | 4.81 |
| Qwen3-14B | Train-matched | DFlash | 5.26 | 6.69 | 6.20 | 4.17 | 4.75 | 6.00 | 2.94 | 2.57 | 2.94 | 4.61 |
| Qwen3-14B | Train-matched | DSpark | 6.03 | 7.65 | 7.02 | 4.73 | 5.40 | 6.74 | 3.16 | 2.71 | 3.12 | 5.17 |
| Qwen3-14B | Train-matched | **FuseSpec** | **7.30** | **8.47** | **7.59** | **5.68** | **6.29** | **7.41** | 3.75 | 3.30 | **3.86** | **5.96** |
| Qwen3.8-27B | Off-the-shelf | DFlash-2 | 6.14 | 6.30 | 6.01 | **6.00** | 6.61 | **4.64** | **3.93** | **3.66** | **3.82** | 5.24 |
| Qwen3.8-27B | Off-the-shelf | DSpark | 5.69 | 5.60 | 5.37 | 5.58 | 6.38 | 4.41 | 3.70 | 3.51 | 3.41 | 4.85 |
| Qwen3.8-27B | Train-matched | EAGLE-3 | 6.31 | 6.98 | 6.46 | 5.52 | 6.95 | 4.18 | 3.28 | 2.93 | 3.13 | 5.08 |
| Qwen3.8-27B | Train-matched | DFlash | 5.85 | 6.69 | 6.28 | 5.08 | 6.49 | 4.03 | 3.20 | 2.85 | 3.11 | 4.84 |
| Qwen3.8-27B | Train-matched | DSpark | 6.70 | **7.69** | **7.18** | 5.80 | 7.58 | 4.56 | 3.42 | 3.00 | 3.29 | 5.47 |
| Qwen3.8-27B | Train-matched | **FuseSpec** | **7.12** | 7.47 | 6.63 | 5.83 | **7.81** | 4.36 | 3.60 | 3.17 | 3.56 | **5.51** |
| Gemma4-26B-A4B | Off-the-shelf | DFlash | 5.83 | 6.48 | 5.86 | 4.76 | 6.05 | 4.59 | 2.93 | 2.55 | 2.74 | 4.64 |
| Gemma4-26B-A4B | Off-the-shelf | DSpark | 5.88 | 5.75 | 5.21 | 4.82 | 5.53 | 4.51 | 3.32 | 3.06 | 2.95 | 4.56 |
| Gemma4-26B-A4B | Train-matched | EAGLE-3 | 5.26 | 6.05 | 5.65 | 4.24 | 5.28 | 4.59 | 2.83 | 2.54 | 2.61 | 4.34 |
| Gemma4-26B-A4B | Train-matched | DFlash | 5.08 | 6.13 | 5.76 | 4.19 | 5.08 | 4.56 | 2.82 | 2.52 | 2.61 | 4.31 |
| Gemma4-26B-A4B | Train-matched | DSpark | 5.76 | 6.90 | 6.49 | 4.61 | 5.74 | 5.11 | 2.97 | 2.62 | 2.70 | 4.77 |
| Gemma4-26B-A4B | Train-matched | **FuseSpec** | **7.24** | **7.83** | **7.23** | **5.65** | **6.82** | **5.69** | **3.64** | **3.38** | **3.48** | **5.66** |

FuseSpec 在四个模型上的九项平均 $\tau$（5.84、5.96、5.51、5.66）均为最高。尤其在数学和代码这类可预测性较强的任务上优势明显（如 Qwen3-14B 的 MATH-500 达 8.47、LiveCodeBench 达 7.41）；在开放聊天任务（MT-Bench、Alpaca）上，off-the-shelf DSpark 凭借更短的推荐草稿块和官方权重调校仍占小幅优势，这与“熵越高、单次接受长度天然越短”的规律一致。

### 3.3 解码吞吐：从“接受得多”变成“跑得快”

接受长度高不等于延迟低——如果为了起草多花了太多计算，吞吐反而可能倒退。FuseSpec 在单张 GB200、并发 1、FP8 下的实测解码速度（tokens/s）如下：

![Train-matched 方法在不同输入长度下的解码速度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.37709/assets/decoding_speed.png)

> 图解：该图展示在 SPEED-Bench 上，各 train-matched 方法（验证宽度均不超过 16 token）的解码速度（tokens/s）随输入上下文长度变化的曲线。测试使用 FP8 精度、单张 GB200 GPU、并发数为 1。可以直观比较 FuseSpec 与 DFlash、DSpark、EAGLE-3 在 1K 到 32K 上下文上的绝对速度差异。

下表给出贪心解码下跨高/中/低三种熵平均的实测吞吐（括号内为相对自回归 AR 解码的加速倍数；Gemma 使用 NVFP4 experts，每个 prompt 测 3 次取均值）：

| 目标模型 | 方法 | 1K | 2K | 8K | 16K | 32K | 平均 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | DSpark | 945（2.73×） | 980（2.86×） | 877（2.72×） | 764（2.49×） | 612（2.20×） | 836（2.62×） |
| Qwen3-8B | **FuseSpec** | **1,077（3.11×）** | **1,156（3.37×）** | **1,346（4.17×）** | **1,225（3.99×）** | **990（3.56×）** | **1,159（3.63×）** |
| Qwen3-14B | DSpark | 593（2.36×） | 607（2.44×） | 571（2.40×） | 519（2.28×） | 413（1.98×） | 541（2.30×） |
| Qwen3-14B | **FuseSpec** | **758（3.02×）** | **814（3.28×）** | **905（3.80×）** | **906（3.98×）** | **709（3.39×）** | **818（3.48×）** |
| Qwen3.8-27B | DSpark | 385（2.47×） | 393（2.53×） | 378（2.47×） | 356（2.36×） | 322（2.18×） | 367（2.41×） |
| Qwen3.8-27B | **FuseSpec** | **425（2.72×）** | **448（2.89×）** | **499（3.27×）** | **519（3.44×）** | **490（3.32×）** | **476（3.12×）** |
| Gemma4-26B-A4B | DSpark | 710（2.19×） | 688（2.14×） | 543（1.78×） | 509（1.75×） | 499（1.83×） | 590（1.95×） |
| Gemma4-26B-A4B | **FuseSpec** | **834（2.57×）** | **862（2.68×）** | **910（2.98×）** | **914（3.14×）** | **881（3.24×）** | **880（2.90×）** |

对每个目标模型全部 15 个“输入长度 × 熵”组合分别计算相对 DSpark 的吞吐提升再取平均，FuseSpec 在 Qwen3-8B 上平均快 **39%**、Qwen3-14B 快 **51%**、Qwen3.8-27B 快 **30%**、Gemma4-26B-A4B 快 **49%**（与摘要中的 30%–51% 一致）。而在 16K 上下文下，上表四个模型相对 DSpark 的平均加速分别为约 60%、75%、46% 和 79%，对应摘要里的 **46%–79%**。

增益在低熵任务上最夸张——低熵内容更容易被准确预测，长接受前缀频繁出现，融合草稿就能持续命中：

| 目标模型 | 方法 | 1K | 2K | 8K | 16K | 32K | 低熵平均 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | DSpark | 985（2.83×） | 1,081（3.15×） | 649（2.01×） | 472（1.53×） | 418（1.50×） | 721（2.25×） |
| Qwen3-8B | **FuseSpec** | **1,269（3.65×）** | **1,429（4.16×）** | **1,657（5.12×）** | **1,452（4.72×）** | **1,164（4.16×）** | **1,394（4.35×）** |
| Qwen3-14B | DSpark | 641（2.54×） | 631（2.53×） | 468（1.96×） | 361（1.58×） | 318（1.51×） | 484（2.05×） |
| Qwen3-14B | **FuseSpec** | **926（3.67×）** | **1,038（4.16×）** | **1,059（4.43×）** | **1,078（4.72×）** | **846（4.04×）** | **989（4.20×）** |
| Qwen3.8-27B | DSpark | 468（3.00×） | 493（3.17×） | 434（2.85×） | 365（2.41×） | 327（2.22×） | 418（2.74×） |
| Qwen3.8-27B | **FuseSpec** | **570（3.65×）** | **646（4.16×）** | **756（4.96×）** | **789（5.23×）** | **763（5.18×）** | **705（4.62×）** |
| Gemma4-26B-A4B | DSpark | 880（2.70×） | 823（2.55×） | 474（1.55×） | 407（1.40×） | 446（1.64×） | 606（2.00×） |
| Gemma4-26B-A4B | **FuseSpec** | **1,138（3.49×）** | **1,201（3.73×）** | **1,365（4.47×）** | **1,350（4.63×）** | **1,345（4.95×）** | **1,280（4.22×）** |

例如在 Gemma4-26B-A4B 的 16K 低熵场景，FuseSpec 跑出 **1,350 tokens/s**（AR 的 4.63 倍），是 DSpark（407 tokens/s）的 **3.32 倍**；Qwen3-8B 在 8K 低熵下也达到 1,657 tokens/s（AR 的 5.12 倍）。

作为补充对照，作者还测试了公开第三方权重（DSpark、DFlash-2）使用其推荐验证宽度 8 token 时的表现：

![Off-the-shelf 权重在不同输入长度下的解码速度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.37709/assets/decoding_speed_off_the_shelf.png)

> 图解：该图对比 off-the-shelf 公开检查点在贪心解码下的解码速度（tokens/s）随输入长度的变化，同样在单张 GB200、FP8、并发 1 下测得。公开检查点使用各自推荐的 8 token 草稿长度，因此这组结果同时包含了训练数据和草稿宽度差异的影响，适合作为参考而非严格受控对比。

吞吐优势背后的原因是**单轮延迟没有随 $M$ 线性膨胀**。下面对比四个模型在 32K 上下文下的单轮延迟随并行草稿数 $M$ 的变化：

![不同模型的单轮延迟与并行草稿数关系](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.37709/assets/all_models_round_latency.png)

> 图解：在单张 GB200 GPU、FP8 主干、32K 上下文、并发数 1 下实测的每轮解码延迟随并行草稿预算 $M$ 的变化。其中 AR 代表一次纯目标模型前向；DSpark 的一轮包含其验证与起草步骤；FuseSpec 的曲线已计入 micro-verifier 开销。$M$ 较小到中等（约 $M\le2$–$3$）时，FuseSpec 在 Qwen3-8B、Qwen3-14B 和 Gemma4-26B-A4B 上的单轮延迟与 DSpark 相当或更低。

为什么 FuseSpec 塞进了多个并行草稿分支，延迟还能比 DSpark 更低？关键在于 **KV-cache 读取的摊薄**：在 32K 长上下文下，DSpark 串行执行目标模型验证和辅助起草器步骤，每一步都要单独把长上下文的 KV-cache 从显存读一遍；而 FuseSpec 把验证和并行起草合进一次前向，共享前缀的 KV 读取只做一次。不过在混合循环架构的 Qwen3.8-27B 上，由于循环状态更新的特性，FuseSpec 的单轮延迟在相同 $M$ 下仍略高于 DSpark，只是小 $M$ 时差距有所收窄。

### 3.4 消融实验：到底是哪个设计在起作用？

为了确认收益来源，作者拆解了融合执行、选择性起草、前缀策略和训练细节的贡献。

#### （1）融合执行 vs 串行自投机：一次前向值多少？

作者将 FuseSpec 与一个“同样共享主干、同样用 LoRA 起草，但把起草和验证拆成两次独立前向”的串行自投机变体对比（类似 SoloSpec 的一次调度），全部在 Qwen3-14B、train-matched、FP8、单张 GB200、并发 1 下评测：

![融合执行与串行自投机对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.37709/assets/qwen14b_baseline_comparison.png)

> 图解：Qwen3-14B 上 FuseSpec 与串行自投机解码（drafting 和 verification 分两次主干前向执行）的对比消融，所有方法均为同数据训练（train-matched），报告在 SPEED-Bench 吞吐子集上的加速表现，测试环境为单张 GB200、FP8、并发 1。

结果显示，仅把“串行两次前向”改成“融合一次前向”并保持大主干起草的优势，FuseSpec 在 16K 和 32K 输入长度上每次目标模型前向的接受 token 数提升 **85%–91%**，解码吞吐提升 **39%–43%**。这说明“融合摊薄权重和 KV 读取”本身就是巨大的吞吐来源。

#### （2）选择性多前缀起草 vs 单固定前缀：选前缀值多少？

另一个关键对照是 **FuseSpec w/o selective drafting**：它保留融合执行，但只从一个固定的前缀准备一份后续草稿（不做信号引导的多前缀选择）。图中也画出了关闭融合（FuseSpec w/o fusion，验证与起草分开跑）的结果。评测在 Qwen3-14B、贪心解码、FP8、单张 GB200、并发 1 下对熵组取平均：

![选择性下一轮起草消融](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2612.37709/assets/qwen14b_fusion_anchor_ablation.png)

> 图解：Qwen3-14B 上的选择性下一轮起草消融，报告 16K 和 32K 输入长度下的每次目标模型前向接受长度，以及相对自回归（AR）解码的加速倍数。对比三方为完整 FuseSpec、关闭融合的版本（FuseSpec w/o fusion）、以及保留融合但只从单一固定前缀准备一份后续草稿的版本（FuseSpec w/o selective drafting），结果对熵组取平均。

数据表明，多前缀选择性起草相比“只准备一个固定前缀续写”的版本，将每次目标模型前向的接受 token 数提高了 **20%–25%**，解码吞吐提高了 **1.5%–4.8%**。这组对比很有说服力：它证明收益不是单纯来自“多猜几个分支碰运气”，而是 micro-verifier 预测 + 动态规划选出的前缀确实押中了真实接受边界。

#### （3）软嵌入自条件：复用上一轮分布有没有用？

在 Qwen3-8B 上对比“下一轮尾部全部填 $\texttt{[MASK]}$”和“重叠尾部填入上一轮 top-64 草稿分布的嵌入混合”（训练和贪心推理一致，训练 10K 联合更新步，固定 $M=5$）：

| 草稿初始化方式 | 16K $\tau$ | 32K $\tau$ | 平均 $\tau$ |
| --- | --- | --- | --- |
| 仅 $\texttt{[MASK]}$（无自条件） | 4.87 | 4.70 | 4.78 |
| **软草稿尾部携带（FuseSpec）** | **4.95** | **4.74** | **4.84** |

自条件没有增加任何参数，就把 16K/32K 池化平均 $\tau$ 从 4.78 提升到 4.84（宏平均 $\tau$ 从 5.10 提升到 5.17），同时把解码延迟从 40.89 ms/token 降到 40.19 ms/token。提升幅度不算巨大，但完全是“免费”的推理增益。

#### （4）Micro-verifier 深度与特征抽取层数

下面两张消融表均在 Qwen3-8B、固定 $M=5$、贪心解码、10K 训练步、BF16 主干/LoRA + FP32 辅助头下测得；注意其中的 Full fwd.（ms）是**单张 H100、确定性 eager 模式**下的整轮延迟（约 142–245 ms），与前面 GB200 CUDA-Graph FP8 的毫秒级延迟不是同一测试环境。

**Micro-verifier 层数**（特征 taps 固定为首层第 1 层与末层第 36 层，隐宽 176）：

| 层数 | 参数量 | 16K $\tau$ | 16K 接受准确率 | 16K Full fwd.（ms） | 32K $\tau$ | 32K 接受准确率 | 32K Full fwd.（ms） | 平均 $\tau$ | 平均准确率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.82M | 4.94 | 90.14% | 142.80 | 4.71 | 90.46% | 243.00 | 4.82 | 90.30% |
| 2 | 2.20M | 4.90 | 90.27% | 143.21 | 4.73 | 90.19% | 243.60 | 4.81 | 90.23% |
| **4（默认）** | **2.95M** | **4.95** | **91.00%** | 144.01 | **4.74** | **91.12%** | 244.00 | **4.84** | **91.06%** |

从 1 层加到 4 层，平均 token 级接受准确率从 90.30% 提升到 91.06%（+0.76 个百分点），平均 $\tau$ 从 4.82 升到 4.84；只增加 1.13M 参数和约 1.00 ms（+0.5%）的 eager 前向延迟。2 层反而没有稳定收益，因此作者选 4 层作为默认配置。

**特征抽取层数（feature taps）**（micro-verifier 固定 4 层；多个 tap 在首尾层之间均匀间隔并学习加权和）：

| Tap 数（抽取的主干层） | 平均 $\tau$ | 平均接受准确率 | 平均 Full fwd.（ms） |
| --- | --- | --- | --- |
| 1（第 36 层） | 4.83 | 90.65% | 193.82 |
| **2（第 1、36 层，默认）** | 4.84 | 91.06% | 194.54 |
| 4（第 1、13、24、36 层） | **4.85** | **91.26%** | 195.90 |
| 6（第 1、8、15、22、29、36 层） | 4.83 | 91.13% | 197.14 |

从 1 个 tap 增加到 2 个或 4 个，准确率略有提升，但 $\tau$ 增幅极小（4.83 到 4.85），到 6 个 tap 时 $\tau$ 回落到 4.83，延迟却持续上升。默认选 2 个 tap（首层 + 末层）是收益与开销之间最务实的平衡点。

## 四、相关工作定位、局限与总结

把 FuseSpec 放回投机解码的技术版图里，它的位置非常清晰：

- **对比轻量辅助起草器**（Medusa、Hydra、ReDrafter、EAGLE 系列、PARD、DFlash、DSpark、DFlash-2、DeepSeek MTP、FastMTP）：这些方法用小容量换低起草延迟，但长上下文泛化和提案上限受小模型制约。FuseSpec 直接用完整的冻结目标主干起草，同时靠融合执行把成本压下来，在长上下文和跨领域（尤其是多语言）泛化上体现出了结构性优势。
- **对比共享主干的自投机**（Nemotron-Labs Diffusion 线性自投机、Uno、SoloSpec）：它们具备高容量起草能力，但串行执行两次主干前向，浪费了单请求解码时的显存带宽余量。FuseSpec 通过行门控 LoRA 和结构化注意力掩码，让两种计算模式共存于一次前向。
- **对比二次并行解码 / 穷举前缀覆盖**（TiDAR 等）：这类方法为全部可能接受前缀准备草稿，需要 $O(B^2)$ 个起草位置（如 $B$ 个前缀各配长度 $B$ 的草稿即 $B^2$ 行）；FuseSpec 只准备 $M$ 个高概率前缀，草稿查询行数为 $MB$，把无效计算和激活显存压掉一个量级。

当然，这项工作也有自己的边界。作者在论文中坦诚指出了几点局限：

- **预测失误的代价**：micro-verifier 如果漏掉了真正有用的接受边界（真实 $k^\star$ 落在所选前缀间隙且下方没有合适前缀），当轮就无法复用完整草稿，只能退化为部分尾部修正或重新起草，限制了解码推进。
- **高并发下的收益不确定性**：增大 $M$ 能提高覆盖率，但也会增加计算和显存占用。本文吞吐测试全部集中在**并发数为 1 的单张 GB200** 上（显存带宽受限场景）；当并发数升高、推理转向计算受限时，多准备的草稿分支会不会吃掉融合带来的收益，还需要更高并发场景和边缘受限硬件上的进一步验证。

**核心要点回顾：**

- FuseSpec 用行门控 LoRA + 结构化注意力掩码，让冻结目标模型在**一次前向**内同时完成精确验证与下一轮并行起草，严格保持目标分布。
- 约 3M 参数的 micro-verifier 复用起草特征预测 token 接受率（仅增加 1.44%–3.71% 轮延迟），配合在线延迟校准的动态规划挑选 $M$ 个前缀，将草稿行数从 $O(B^2)$ 压到 $O(MB)$。
- 软嵌入自条件携带上一轮预测信息，bigram 修正头在 top-256 候选内补足相邻 token 依赖，训练时通过两轮自条件展开联合优化三个组件、主干完全冻结。
- 在 8B–27B 四个目标模型上，FuseSpec 每次前向接受长度全面领先，额外参数比 DSpark 少 34%–64%，并在 GB200 FP8 单并发下取得比 DSpark 快 30%–51% 的平均解码吞吐。
- 优势在长上下文、低熵任务和多语言领域最突出，但其融合架构在混合循环模型（Qwen3.8-27B）上的单轮延迟略高，且高并发下的表现尚待检验。

未来值得关注两个方向：一是随着 prefix 预测与草稿复用策略进一步精细，能否在更高 batch 并发和计算受限场景下继续保持吞吐红利；二是这种“主干自起草 + 特征预判复用”的思路能否推广到混合循环架构之外的更多模型家族与硬件平台。

> 本文参考自 [FuseSpec: Draft and Verify in Parallel with a Unified Model for Efficient Self-Speculative Decoding](https://arxiv.org/abs/2612.37709v1)