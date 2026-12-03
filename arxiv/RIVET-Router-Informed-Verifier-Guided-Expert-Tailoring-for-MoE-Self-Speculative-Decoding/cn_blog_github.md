# RIVET：三层决策在线裁剪 MoE 专家，无损提速最高 1.55 倍

MoE 大模型（如 gpt-oss、DeepSeek-V4）靠"每个 token 只激活少数专家"来降低推理成本，但逐 token 的自回归生成仍然是串行的。现有的自投机解码（Self-Speculative Decoding）方法主要针对稠密模型设计，只会整层跳过，直接用不到 MoE 的专家级稀疏性上——这正是 RIVET 要解决的核心问题。RIVET 用一个无需训练的三层动态决策机制（历史验证器反馈挑层、Router 统计定预算、Router 分数选专家）为 MoE 模型在线构造稀疏草稿路径，全程保留标准投机接受规则、输出分布不变。在 DeepSeek-MoE-16B 和 Qwen3-30B-A3B 上，RIVET 端到端最高提速 **1.55 倍**，且在 batch size 增大时比其他方法更能保住加速收益。

## 问题：整层跳过的思路，搬到 MoE 上为何失灵

先简单回顾背景。投机解码（Speculative Decoding）用一个轻量草稿模型（drafter）一次性猜多个候选 token，再由目标模型并行验证，只要多猜中几个，一次前向就能推进多步，且严格的接受/修正规则能保证输出分布与目标模型完全一致。

自投机解码更进一步：不额外训练独立小模型，直接复用目标模型自身的参数和部分计算路径来做草稿。LayerSkip 用 early-exit 训练，Draft & Verify 靠跳过选定的 Transformer 层，KnapSpec 则把草稿路径选择建模成背包问题。这些工作在稠密模型上都挺成功。

但把它们直接搬到 MoE 模型上，加速效果就保不住了。原因在于 MoE 的路由机制：

- 整层跳过 FFN 会改变传给后续层的隐状态；
- 而 Router 恰恰是根据这些隐状态来做 Top-$k$ 专家选择的；
- 隐状态一偏，离散的专家集合就可能整个换掉，草稿与目标模型的预测差距迅速拉大，候选接受率随之崩塌。

换句话说，**MoE 的草稿路径不能只决定"跳哪层"，还必须决定"每层激活哪几个专家、激活几个"**。作者还通过 profiling 发现：随着 batch size 增大，routed FFN 在草稿生成延迟中的占比越来越高，这使得"裁剪 routed FFN 计算"成为越来越有价值的优化目标。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RIVET-Router-Informed-Verifier-Guided-Expert-Tailoring-for-MoE-Self-Speculative-Decoding/Figures/Introduction.png)

> 图解：现有自投机解码方法与 RIVET 的对比。现有方法通常在整层粒度上跳过 FFN（左），而 RIVET 在保留的层内还会自适应地分配专家预算并选择具体激活哪些专家（右），决策粒度从"层"细化到了"专家"。

## 方法：RIVET 的三层动态决策

解决了"为什么要为 MoE 专门设计草稿路径"的问题，接下来的关键是怎么做。RIVET 的思路是：**草稿路径稀疏化，验证路径保持完整**。同一个 MoE 模型既当 drafter 又当 verifier，草稿端用专家级稀疏计算快速猜候选 token，目标端用完整的 Top-$K_T$ 前向做一次并行验证，标准投机接受规则保证无损。整个机制不需要辅助 drafter、不需要额外训练、不需要任何学习参数。

三层决策各司其职，可以类比为一个三级过滤器：

1. **哪一层可以省？** 用历史验证反馈给 FFN 层打分，低影响层整层跳过；
2. **留下的层激活几个专家？** 用当前 Router 分布的统计量自适应分配专家预算；
3. **具体激活哪几个？** 直接用原生 Router 分数排序选取。

另外还有一个"调节旋钮"：根据最近的接受情况动态调整每轮草稿长度 $\Gamma$。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RIVET-Router-Informed-Verifier-Guided-Expert-Tailoring-for-MoE-Self-Speculative-Decoding/Figures/architecture.png)

> 图解：RIVET 整体架构。左侧是稀疏草稿路径——历史验证器反馈负责绕过低影响的 FFN 层，当前 Router 信息负责在保留层内分配并选取活跃专家，自适应草稿长度 $\Gamma^{(r)}$ 控制每轮生成的候选 token 数；右侧是保持不变的完整目标路径，用标准投机接受规则验证候选块，验证结果反过来指导后续的草稿决策，形成一个闭环。

### 第一层决策：验证器反馈在线挑层

目标模型在验证草稿块时本来就要完整执行每个 routed FFN，RIVET 巧妙地把这份"必须花的计算"顺便用来估计每个 FFN 层的重要性，不引入任何额外的前向。

对第 $\ell$ 层，用当前验证轮 $r$ 中该层输出与输入残差的相对范数衡量其贡献：

$$
e_\ell^{(r)}
=\frac{1}{|\mathcal{V}_r|}
\sum_{t\in\mathcal{V}_r}
\frac{\left\|\mathbf{f}^{T}_{\ell,t}\right\|_2}
{\left\|\mathbf{u}^{T}_{\ell,t}\right\|_2+
 \left\|\mathbf{f}^{T}_{\ell,t}\right\|_2+\varepsilon}
$$

其中 $\mathcal{V}_r$ 是本轮验证的有效前缀（到第一个被拒绝的候选为止），$\mathbf{u}^{T}_{\ell,t}$ 是进入该层的残差流，$\mathbf{f}^{T}_{\ell,t}$ 是该层 FFN 的输出。$e_\ell^{(r)}$ 小，说明这一层对残差的"改动"微不足道，跳过它对后续计算影响有限。

单轮观测可能偶然，所以 RIVET 用指数滑动平均（EMA）跨轮累积：

$$
\mu_{\ell,r}
=\beta_s\mu_{\ell,r-1}+(1-\beta_s)e_\ell^{(r)},\quad 0\le\beta_s<1
$$

$\mu_{\ell,r}$ 持续偏小，说明该层最近一直"存在感很低"。关键在于：由于验证端始终完整执行所有 FFN，这个统计量即使对已被草稿跳过的层也能持续更新——信号永远不会断。

知道哪些层不重要还不够，还得知道**能跳几层**。RIVET 用最近验证的有效产出率（accepted tokens 加 1，再除以 $\Gamma+1$）做一个保守的可靠性分数 $b_r$——只有近期产出率既高又稳定时才敢多跳；一个带迟滞的控制器据此调节跳层预算 $Z_r$，再对未受保护（首几层和末几层受到保护）的层取 $\mu$ 最小的 Bottom-$Z$ 个加入跳过集合。注意被跳过的只是 routed FFN，Attention 和残差通路照常工作。

这个设计的聪明之处在于：**"跳哪层"由验证器反馈决定，"跳几层"由历史接受率决定**，两个信号来源不同、各司其职，且全部复用推理过程中已经产生的信息。

### 第二层决策：Router 信息分配专家预算

对于每个被保留的 FFN，RIVET 用当前草稿 token 的原生 Router 分布，同时决定激活专家的**数量和身份**。决策是 token 级的：同一层里，两个不同的 token 可以拿到不同的专家预算。

具体地，设排序后的归一化 Top-$K_T$ Router 权重为 $p_{(1)}\ge\cdots\ge p_{(K_T)}$，定义前 $k$ 个专家的累计质量 $M(k)=\sum_{i=1}^{k}p_{(i)}$。再用归一化 Router 熵刻画分布的分散程度：

$$
H=-\frac{1}{\log K_T}\sum_{i=1}^{K_T}p_{(i)}\log p_{(i)}
$$

熵低说明少数专家占主导，可以少激活几个；熵高说明权重分散在很多专家上，得多留一些。RIVET 用熵修正保留质量目标：

$$
\tau=\operatorname{clip}\left(\tau_0+\delta(2H-1),\ \tau_{\min},\ \tau_{\max}\right)
$$

然后取**最小的、累计质量达到该目标的专家数**作为当前预算 $K$：

$$
K=\min\left\{k\in\{1,\ldots,K_T\}:M(k)\ge\tau\right\}
$$

执行时按原生 Router 排序取前 $K$ 个专家，且**保留原始门控权重、不做重归一化**。于是：分布形状决定激活几个，原生排序决定激活谁——不需要专家预测器，也没有任何学习参数。这个设计的直觉很朴素：Router 自己的置信度就是"这个 token 需要多少专家"的最佳先验。

### 第三层决策：按请求自适应草稿长度

草稿块的长度 $\Gamma$ 也没有全局固定值，而是每个请求独立决定。对每个候选长度 $g$，RIVET 用"期望接受进度 / 草稿成本"打分：

$$
U_r(g)=\frac{\widehat{A}_r(g)}{1+g\eta_r}
$$

其中 $\widehat{A}_r(g)$ 来自请求本地的逐位置接受率指数衰减统计，$\eta_r$ 是最近一个草稿 token 的归一化成本，分母对应"一次目标验证 + $g$ 个草稿 token"的代价。RIVET 选取 $U_r(g)$ 最大的长度：

$$
\Gamma^{(r+1)}=\arg\max_{g\in\mathcal{G}_r}U_r(g)
$$

为了避免振荡，还加了两条因果保护：被拒绝后，长度上限收敛到"已接受前缀 +1"；相邻两轮之间长度变化不超过 $\Delta_{\max}$。全部接受就缓慢增长，被拒绝就朝第一个不受支持的位置收缩。

### 完整流程串起来

每个投机轮次中，RIVET 的循环是：草稿端按三层决策逐层执行——在被跳过集合里的层只绕过 routed FFN，保留层则实时计算 Router 分数、按累计质量定预算、执行对应专家；生成 $\Gamma^{(r)}$ 个草稿 token 后，完整目标模型做一次不变的验证，提交接受前缀与修正 token，并用本轮验证结果更新在线统计、下一轮跳层集合和新的 $\Gamma$。所有决策都在请求粒度上独立维护，天然支持批量解码。

## 实验：加速、扩展性与消融

### 主结果：全面反超稠密方法

实验在单张 NVIDIA RTX PRO 6000（96 GB）上进行，使用 DeepSeek-MoE-16B（原生 Top-6）和 Qwen3-30B-A3B（原生 Top-8）两个公开 MoE 模型，在 Spec-Bench 的六类任务（MT-Bench、翻译、摘要、问答、数学推理、RAG，每类 80 个 prompt）上做端到端 wall-clock 测量。对比对象包括 AR、三个稠密模型自投机方法（Draft & Verify、SWIFT、KnapSpec，均适配到相同 MoE 骨干），以及固定稀疏草稿配置（Fixed Top-k）。

| 方法 | MT-Bench | Trans. | Summ. | QA | Math | RAG | 宏平均 |
|---|---|---|---|---|---|---|---|
| **DeepSeek-MoE-16B** | | | | | | | |
| Draft & Verify | $0.71\times$ / 31.5% | $0.62\times$ / 15.3% | $0.71\times$ / 42.5% | $0.69\times$ / 31.3% | $0.73\times$ / 35.7% | $0.69\times$ / 34.3% | $0.69\times$ / 31.8% |
| SWIFT | $0.36\times$ / 74.5% | $0.35\times$ / 62.5% | $0.39\times$ / 76.4% | $0.37\times$ / 70.6% | $0.44\times$ / 73.1% | $0.37\times$ / 77.4% | $0.38\times$ / 72.4% |
| KnapSpec | $0.75\times$ / 79.0% | $0.74\times$ / 75.3% | $0.78\times$ / 80.5% | $0.76\times$ / 80.8% | $0.81\times$ / 88.2% | $0.77\times$ / 79.4% | $0.77\times$ / 80.5% |
| Fixed Top-2 | $1.28\times$ / 75.7% | $1.30\times$ / 78.2% | $1.30\times$ / 77.5% | $1.17\times$ / 67.6% | $1.35\times$ / 82.3% | $1.29\times$ / 76.7% | $1.28\times$ / 76.3% |
| Fixed Top-4 | $1.39\times$ / 83.2% | $1.38\times$ / 82.7% | $1.40\times$ / 83.3% | $1.32\times$ / 77.8% | $1.43\times$ / 86.5% | $1.38\times$ / 82.5% | $1.38\times$ / 82.7% |
| **RIVET** | **$1.45\times$** / 80.5% | **$1.46\times$** / 81.6% | **$1.45\times$** / 81.4% | **$1.35\times$** / 75.4% | **$1.55\times$** / 85.3% | **$1.39\times$** / 77.4% | **$1.44\times$** / 80.2% |
| **Qwen3-30B-A3B** | | | | | | | |
| Draft & Verify | $0.59\times$ / 43.7% | $0.70\times$ / 58.2% | $0.78\times$ / 55.4% | $0.67\times$ / 43.6% | $0.67\times$ / 48.8% | $0.80\times$ / 63.7% | $0.70\times$ / 52.2% |
| SWIFT | $0.47\times$ / 75.8% | $0.50\times$ / 70.1% | $0.46\times$ / 88.4% | $0.45\times$ / 79.0% | $0.50\times$ / 70.9% | $0.45\times$ / 84.5% | $0.47\times$ / 78.1% |
| KnapSpec | $0.78\times$ / 79.1% | $0.79\times$ / 84.6% | $0.82\times$ / 85.3% | $0.78\times$ / 84.1% | $0.80\times$ / 87.7% | $0.81\times$ / 86.1% | $0.80\times$ / 84.5% |
| Fixed Top-4 | $1.28\times$ / 85.5% | $1.35\times$ / 89.8% | $1.24\times$ / 81.8% | $1.20\times$ / 78.0% | $1.35\times$ / 91.1% | $1.27\times$ / 84.7% | $1.28\times$ / 85.2% |
| Fixed Top-6 | $1.32\times$ / 87.9% | $1.37\times$ / 90.8% | $1.33\times$ / 89.0% | $1.30\times$ / 85.8% | $1.37\times$ / 91.6% | $1.30\times$ / 87.3% | $1.33\times$ / 88.7% |
| **RIVET** | **$1.40\times$** / 85.7% | **$1.49\times$** / 90.0% | **$1.39\times$** / 84.1% | **$1.28\times$** / 78.1% | **$1.46\times$** / 90.3% | **$1.37\times$** / 84.9% | **$1.40\times$** / 85.5% |

> 表注：batch size 为 1 的端到端性能。Spd. 是相对各自骨干 AR 解码的 wall-clock 加速比，$\alpha$ 是候选 token 平均接受率，单元格格式为"Spd. / $\alpha$"。12 个"模型 × 任务"组合中 RIVET 全部优于 AR。

几个值得注意的点：

- **稠密方法在 MoE 上集体失效**。三个适配过来的基线宏平均加速比只有 $0.38\times$–$0.80\times$，全都比 AR 还慢——印证了"整层跳过在 MoE 上不可行"的分析。
- **固定稀疏配置证明方向可行，但暴露权衡**。减小专家预算能省草稿成本但拉低接受率，增大预算则保住质量但成本上升，任何单一固定配置都无法在所有任务上最优。
- **RIVET 靠动态平衡赢得全局**。两个骨干上宏平均加速比分别为 $1.44\times$ 和 $1.40\times$（95% CI 分别为 $[1.432,1.448]$ 和 $[1.396,1.405]$），在所有任务上都是最优，且在 Math 这类接受率高的任务上达到峰值 $1.55\times$。

### 随 Batch Size 的扩展性：掉得更慢

投机解码的一个痛点是：batch 变大后 GPU 利用率提高，投机验证的相对收益就缩水。RIVET 在 batch 扩展上的表现如何？

![Figure 3a](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RIVET-Router-Informed-Verifier-Guided-Expert-Tailoring-for-MoE-Self-Speculative-Decoding/Figures/a.png)

> 图解：不同 batch size 下的端到端绝对加速比（相对 AR）。RIVET 在每个测试 batch size 上都取得最高绝对加速比，且全程保持大于 $1\times$；在 $B=16$ 时，Fixed Top-4 和 Draft & Verify 已跌破盈亏平衡点，RIVET 仍提供正加速。

绝对加速比高可能只是起点高，所以作者还定义了 batch-1 归一化的加速衰减 $D(B)=1-S(B)/S(1)$，越低说明方法对 batch size 越稳健。

![Figure 3b](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RIVET-Router-Informed-Verifier-Guided-Expert-Tailoring-for-MoE-Self-Speculative-Decoding/Figures/b.png)

> 图解：以各自 batch-1 加速比为基准的衰减百分比，越低越好。RIVET 在所有非 1 的 batch size 上衰减都最小；$B=16$ 时仅损失 $19.24\%$ 的 batch-1 加速，而固定配置损失 $23.96\%$–$28.16\%$，Draft & Verify 损失 $39.18\%$。

尤其值得一提的是与 Fixed Top-4/Top-6 的对比：它们和 RIVET 用同一个 MoE 骨干、同一套运行时，控制了架构因素。RIVET 更低的衰减说明**这种 batch 稳健性并非来自 MoE 架构本身，而是自适应稀疏草稿策略带来的额外收益**。

### 延迟分解：为什么越大的 batch 越受益

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RIVET-Router-Informed-Verifier-Guided-Expert-Tailoring-for-MoE-Self-Speculative-Decoding/Figures/Latency.png)

> 图解：草稿生成延迟在 $B=1$（左）与 $B=16$（右）下的归一化构成，矩形面积与数值均对应各组件的延迟占比。MoE FFN 的占比从 16.73% 上升到 28.61%，成为大 batch 下最大的单项延迟组件；SDPA（注意力）占比也从 4.80% 升至 18.69%。

这张 treemap 给出了上面扩展性结果的系统层面解释：batch 越大，RIVET 所削减的 routed FFN 计算在草稿路径中的占比就越高，"砍这一块"的回报自然越大。当然，FFN 并非唯一瓶颈，注意力相关操作同样不可忽视。

### 消融：三个组件各司其职

在 Qwen3-30B-A3B、batch size 1 上做增量消融（每行在前一行基础上加一个组件）：

| 变体 | 描述 | 加速比 |
|---|---|---|
| A | AR 解码 | $1.0000\times$ |
| B | + 专家裁剪（Expert Tailoring） | $1.3540\times$ |
| C | + 验证器反馈 | $1.3712\times$ |
| D | + 自适应草稿长度（完整 RIVET） | $1.4016\times$ |

从 $1\times$ 到 $1.4016\times$ 的 0.4016 增量中，专家裁剪贡献了 0.3640，是平均加速的绝对主力；验证器反馈提供小而正的增益（它只在历史验证识别出低影响层时才调整路径，作用有选择性）；自适应草稿长度补上剩余部分。三者互补，每加一个组件都有正的边际收益，说明这套三层决策设计没有冗余。

## 总结与展望

- **问题定位准**：整层跳过之所以在 MoE 上失效，是因为跳层扰动隐状态会改变 Router 的 Top-$k$ 专家集合，草稿与目标预测差距被放大，接受率崩塌。
- **方法够轻量**：RIVET 的三层决策（历史验证反馈挑层、Router 统计定预算、Router 分数选专家）全部复用推理中已有的信息，无需训练、无需额外预测器、无需独立 drafter。
- **结果扎实**：在 DeepSeek-MoE-16B 与 Qwen3-30B-A3B 的 12 个"模型 × 任务"组合上全部优于 AR，最高端到端加速 $1.55\times$，宏平均 $1.44\times$ / $1.40\times$，且输出分布无损。
- **batch 扩展性领先**：$B=16$ 时仅损失 $19.24\%$ 的 batch-1 加速，显著优于固定稀疏配置（23.96%–28.16%）和最强的稠密方法（39.18%），延迟分解证实 routed FFN 占比随 batch 增大而上升，正是 RIVET 裁剪的目标。
- **一个方法论启示**：评估投机解码不能只看接受率，路由专家的计算分配、草稿路径成本与块验证效率必须联合考量。

展望未来，RIVET 目前只动 routed FFN、注意力与残差通路保持完整，且跳层预算依赖带迟滞的启发式控制器——将专家级裁剪推广到注意力等其他稀疏维度、或让控制器本身可学习，都是值得探索的方向。

> 本文参考自 [RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding](http://arxiv.org/abs/2612.01990v1)