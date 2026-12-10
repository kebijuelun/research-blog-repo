# ReTrace：沿去噪轨迹重搜索，60 错改对仅伤 2 题

扩散语言模型（dLLM）生成答案靠的不是从左到右逐个吐 token，而是反复对一段带掩码的序列做去噪，全程可以回改。这篇文章抓住了一个反直觉的机会：**同一份冻结的模型权重，默认轨迹答错了，不代表没有另一条去噪轨迹能答对**。作者对 Dream 在 SimpleQA 上的 4,210 个默认错误做短语级“潜在可达性”分析，发现 15.04% 的错误里正确答案一直潜伏在 top-20 候选里；更有趣的是一个时间不对称——事实性错误**越到去噪后期越好检测**，但干预**越早期越有效**。基于这两点，他们把幻觉缓解形式化为“选择性轨迹搜索”问题，提出 ReTrace：用上一轮轨迹的晚期风险触发新一轮去噪，在新一轮的早期位置做重掩码和禁词干预。在 SimpleQA 上，Dream 的准确率从 2.66% 被拉到 9.35%，修正了 60 个错误，只误伤了 2 个原本正确的答案——而且全程不更新模型参数、不用外部知识。

## 一个反直觉的发现：答错了，答案还在轨迹里

传统评测只看最终答案对不对，“错”这个标签被当作终局。但 dLLM 的中间状态里藏着大量不体现在最终答案中的信息，已有工作（TraceDet、DynHD、HIVE）也证实去噪过程的动作轨迹、不确定性动态、隐状态都携带事实性信号。

作者进一步问了一个更尖锐的问题：**即使默认生成失败了，正确的答案是不是还“潜伏”在中间候选空间里？** 他们审计了 Dream 在 SimpleQA 上产生的 4,210 个默认错误，定义短语在深度 $k$ 处“潜在可达”为：其首 token 落在 top-$k$ 候选中，且在 teacher forcing 下后续每个 token 都不出 top-$k$。结果在 $k=20$ 时有 633 个错误满足条件，占 **15.04%**。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Not-All-Errors-Are-Final-Hallucination-Mitigation-as-Trajectory-Search-in-Diffusion-Language-Models/teaser_radar.png)

> 图解：蓝色层报告 4,210 个默认错误中“参考答案仍可达”的比例随候选深度 $k$ 的变化，$k=20$ 时达到 633 例（15.04%）；红色层汇总了全部 4,326 个回答中“默认正确 / 潜在可达 / 不可达”三类结局的占比与样本数。两层使用独立的平方根径向刻度。

要注意，“潜在可达”不等于“能修好”——可达只是存在一条候选路径，真正落地还需要搜索找到并走完这条轨迹。但这 15.04% 足以支撑下一个动机：与其把错误答案当作终点，不如去**搜索替代的生成轨迹**。

## 时间不对称：能发现错误的时候，已经晚了

真正的拦路虎是：推理时没有 gold answer，你既不知道什么时候该干预，也不知道干预后修没修好。作者先做了一个逐步分析，发现一个关键的**时间不对称**：

- 检测端：事实性错误在去噪**后期**才变得可靠识别，大约从第 49 步起检测性能明显走强；
- 干预端：纠偏干预在**早期**最有效，峰值出现在第 16 步，越往后越无力。

![Figure 2a](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Not-All-Errors-Are-Final-Hallucination-Mitigation-as-Trajectory-Search-in-Diffusion-Language-Models/0012.png)
![Figure 2b](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Not-All-Errors-Are-Final-Hallucination-Mitigation-as-Trajectory-Search-in-Diffusion-Language-Models/002.png)

> 图解：左图是检测性能随去噪步数的变化——越到后期，轨迹携带的风险信号越可靠；右图是修复性能随修复步数的变化——第 16 步介入时能修正 60 个错误、只伤 2 个正确答案，净收益 58，之后一路递减。两张图的横轴都是去噪步数，纵轴分别是对应的检测/修复指标。

这个不对称很要命：**等错误能被可靠检测出来，最好的干预时机往往已经过去了**。ReTrace 的核心设计正是围绕化解这一矛盾展开的。

## ReTrace：用晚期的证据，赶早期的干预

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Not-All-Errors-Are-Final-Hallucination-Mitigation-as-Trajectory-Search-in-Diffusion-Language-Models/main.png)

> 图解：(a) 在晚期观察窗口内累积的“持续风险”超过初始阈值时，触发替代轨迹搜索；(b) 每次修复都从原始提示重新开始一轮去噪，携带跨轮累积的“位置专属禁词表”，并在修复步 $t_r$ 把选中位置重新掩码；候选完成后在无 gold answer 的条件下重新评估风险，沿校准好的策略序列继续搜索，直到某个候选满足其风险阈值或预算耗尽。若全部候选被拒，则补完被暂停的默认轨迹并原样返回。

### 晚期风险累积：只看“持续”的风险

ReTrace 用一个轨迹风险估计器 $g$ 把截至当前步的部分轨迹映射为样本级风险分数：

$$
s_{i,t} = g\!\left(\phi\!\left(\mathcal{Z}_i^{\leq t}\right)\right) \in [0,1]
$$

其中 $\phi(\cdot)$ 从去噪状态和 token logit 中提取特征，共 294 个前缀特征（位置计数、置信度 margin、top-$k$ 熵、token 稳定性时长等），$g$ 实现为类平衡 logistic 回归。**关键是 $g$ 和 $\phi$ 在推理时都接触不到 gold answer**。

单步高分可能只是瞬时抖动，所以 ReTrace 在从 $t_s$ 开始的晚期窗口内做“超额面积”累积，而不是看单点：

$$
\mathcal{A}_i(t) = \frac{1}{t-t_s+1} \sum_{u=t_s}^{t} \left[s_{i,u}-\gamma\right]_{+}
$$

这里 $\gamma$ 是模型专属风险基线，$[x]_{+} = \max(x,0)$。这个统计量度量观察窗口内超出基线的平均幅度，能压住瞬时波动，同时对持续高企的风险保持敏感。早期状态被排除在检测之外，因为未解决的掩码和频繁的 token 回改会让早期分数更多是“正常去噪噪声”——但注意，这**只适用于检测**；在新一轮里选择更早的修复步仍然是有效干预点。

默认轨迹的首次检测时刻为：

$$
t_d = \min\left\{ t\geq t_s : \mathcal{A}_0(t) > \tau_0 \right\}
$$

一旦越阈，默认运行被暂停（状态保留，方便兜底），已观测到的局部 token 事件被用来构造第一次干预。

### 早期局部修复：新一轮去噪 + 累积禁词 + 重掩码

第 $i$ 轮修复动作由四元组描述：

$$
\pi_i = \left( t_r^{(i)},\ h_i,\ k_i,\ \tau_i \right)
$$

分别是修复步、局部事件选择器、每个选中位置禁止的候选 token 上限（top-$k$ 截断）、以及该轮候选的接受阈值。事件选择器基于 token 回改、当前 token 与候选 token 的分歧、局部置信度和熵来打分选位置。

各轮干预是**累积**的：前面轮次引入的约束在新一轮中继续生效，新被拒的轨迹只暴露新的事件：

$$
\mathcal{P}_i = \mathcal{P}_{i-1} \cup \Delta\mathcal{P}_i,\qquad \mathcal{B}_i(p) = \mathcal{B}_{i-1}(p) \cup \Delta\mathcal{B}_i(p)
$$

这里有个设计选择值得注意：**每次修复都从头开一轮新去噪，而不是从缓存状态续跑**。因为重置后的完整去噪过程让早期重掩码真正有机会改写后续生成路径。

在新一轮中，累积禁词以“硬 ban”的形式作用于全程的 logit：

$$
\widetilde{\ell}_{i,t,p}(v) = \begin{cases} -\infty, & v\in\mathcal{B}_i(p), \\ \ell_{i,t,p}(v), & \text{otherwise} \end{cases}
$$

到了指定修复步，选中位置全部打回掩码状态：

$$
x_{i,t_r^{(i)},p} \leftarrow [\mathrm{MASK}],\qquad p\in\mathcal{P}_i
$$

候选跑完后，用同一个风险估计器算出 $\mathcal{A}_i(T)$，**无 gold answer 的门控**为：

$$
\mathcal{A}_i(T) \leq \tau_i
$$

满足即接受；否则从被拒轨迹中提取新事件、扩充约束、再开一轮。部署在 Dream/SimpleQA 上的策略满足 $\tau_0 < \tau_1 < \tau_2$——注意作者明确不假设各轮候选风险单调，阈值递增只是经验上选出的排序。搜索在候选被接受、无新事件可挖或预算耗尽时停止；全部失败则补完默认轨迹返回原答案。

### 风险受控的策略校准：LTT 双保险

“搜索”天然有风险：本来对的答案可能被改错。所以完整部署策略为

$$
\lambda = \left( \tau_0,\ \pi_1,\ldots,\pi_{N_\lambda} \right)
$$

需要在有限策略族 $\Lambda$ 中，用 **Learn Then Test（LTT，先学后测）** 做统计认证，同时管住两个互补风险：

$$
R_{\mathrm{miss}}(\lambda) = \mathbb{E}_{Z\sim\mathcal{D}_{\mathrm{tr}}}\left[\ell_{\mathrm{miss}}(\lambda;Z)\right],\qquad R_{\mathrm{harm}}(\lambda) = \mathbb{E}_{Z\sim\mathcal{D}_{\mathrm{dc}}}\left[\ell_{\mathrm{harm}}(\lambda;Z)\right]
$$

- **漏检风险** $R_{\mathrm{miss}}$：对“轨迹可恢复错误”，策略没能识别出默认轨迹该被干预；
- **伤害风险** $R_{\mathrm{harm}}$：对“默认正确”的样本，策略最终输出的答案变错了。

漏检风险这条约束很聪明：它防止策略靠“几乎不干预”来把伤害风险刷低，从而鱼和熊掌必须兼得。两类损失都是 0/1，所以用精确的**单边二项检验**算 $p$-value，再用 Bonferroni 校正控制 family-wise error rate（$\delta=0.10$）：

$$
\widehat{\Lambda} = \left\{ \lambda\in\Lambda : p_{\lambda,\mathrm{miss}} \leq \frac{\delta}{2|\Lambda|} \ \land\ p_{\lambda,\mathrm{harm}} \leq \frac{\delta}{2|\Lambda|} \right\}
$$

认证集里 62 个轨迹可恢复错误中报告策略漏检 20 个，87 个默认正确样本中误伤 2 个，两个 $p$-value 分别为 $1.78\times10^{-12}$ 和 $9.61\times10^{-5}$，均低于阈值 $1.16\times10^{-4}$；432 个候选策略中 139 个通过双检验，最终选校准效用最高的那个（修复步 16，两轮禁词深度 1 和 2，接受阈值 0.05 和 0.15）。这个设计的聪明之处在于：**风险上限、策略族、停止规则全部在见到验证集之前就钉死**，验证集只做最终评估。

## 实验结果

设置：冻结的 Dream v0 Instruct 7B 和 LLaDA 8B Instruct，数据集为 SimpleQA、TruthfulQA、PopQA，每个数据集按固定种子 80/20 切训练/验证；训练集再拆成 fitting 子集（训练风险估计器、定策略族和风险上限）和校准子集（LTT 认证）。默认生成 64 步去噪、最多 96 个输出 token，确定性解码。Dream 用 $t_s=49$、$\gamma=0.75$、$t_r=16$；LLaDA 单独调参（$t_s=47$、$\gamma=0$）。

### 检测性能：持续风险碾压点状不确定性

| 方法 | 年份 | Risk Rate | Error Recall ↑ | False Positive Rate ↓ | Balanced Accuracy ↑ | MCC ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| LN Entropy | 2024 | 0.0947 | 0.0973 | **0.0000** | 0.5486 | 0.053 |
| Semantic Entropy | 2024 | 0.3176 | 0.3215 | 0.1739 | 0.5738 | 0.051 |
| EigenScore | 2024 | 0.2771 | 0.2823 | 0.0870 | 0.5977 | 0.070 |
| TraceDet | 2026 | 0.3695 | 0.3737 | 0.2174 | 0.5781 | 0.052 |
| DynHD | 2026 | 0.3464 | 0.3523 | 0.1304 | 0.6109 | 0.075 |
| TRE | 2026 | 0.2009 | 0.2052 | 0.0435 | 0.5809 | 0.065 |
| **ReTrace**（本文） | 2026 | 0.7841 | **0.8031** | 0.0870 | **0.8581** | **0.280** |

> 表解：在 SimpleQA 验证集上用 Dream 比较各方法识别“默认生成有风险”的能力。Error Recall 在默认错误上计算，False Positive Rate 在默认正确输出上计算。ReTrace 把错误召回率从最强基线的 37% 量级直接拉到 80.31%，同时把误报率控制在 8.70%，Balanced Accuracy 和 MCC 双双大幅领先。由于验证集默认只有 23 个正确答案，误报率和 MCC 对个别样本较敏感，但优势依然清晰——**晚期去噪状态上的持续证据，比点状不确定性、响应级一致性或通用轨迹特征都可靠**。

### 修正性能：净收益 58，一骑绝尘

| 方法 | 年份 | Recovered ↑ | Damaged ↓ | Net Gain ↑ | Final Correct ↑ | Final Accuracy ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| Default | 2025 | 0 | **0** | 0 | 23 | 0.0266 |
| ReMDM | 2025 | 1 | 17 | -16 | 7 | 0.0081 |
| T2M | 2026 | 4 | 4 | 0 | 23 | 0.0266 |
| CoRe | 2026 | 3 | 2 | 1 | 24 | 0.0277 |
| PURE | 2026 | 5 | 7 | -2 | 21 | 0.0242 |
| OSCAR w/o Ret. | 2026 | 9 | 9 | 0 | 23 | 0.0266 |
| **ReTrace**（本文） | 2026 | **60** | 2 | **58** | **81** | **0.0935** |

> 表解：SimpleQA 验证集（866 题）上的事实修正结果。Recovered 是默认错误被改对的数量，Damaged 是原本正确的答案被改错的数量，Net Gain = Recovered − Damaged。默认生成只答对 23 题；现有方法最多修正 1~9 个错误，还伴随 2~17 个误伤，多数净收益为零甚至为负。ReTrace 修正 60 个、只伤 2 个，正确数从 23 涨到 81，准确率 2.66% → 9.35%。很多 refinement 方法“修一个错、伤一片对”，ReTrace 用 LTT 把误伤率钉死在认证上限内，是它净收益远超同行的根本原因。

## 消融：多采样不是答案，引导才是

一个自然的问题是：收益会不会只是“多跑了几轮采样”带来的？作者对比了 Best-of-3 和 Best-of-5——独立随机去噪三轮/五轮，不做重掩码、禁词和跨轮反馈，但用和 ReTrace 相同的无 gold 风险分来选候选：

| 方法 | Recovered ↑ | Damaged ↓ | Net Gain ↑ | Oracle Recovered | Final Correct ↑ | Final Accuracy ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| Default | 0 | **0** | 0 | -- | 23 | 0.0266 |
| Best-of-3 | 23 | **0** | 23 | 58 | 46 | 0.0531 |
| Best-of-5 | 26 | 1 | 25 | **73** | 48 | 0.0554 |
| **ReTrace** | **60** | 2 | **58** | 69 | **81** | **0.0935** |

> 表解：Oracle Recovered 统计“至少采到一个正确候选”的样本数，衡量候选生成潜力，不参与选择。Best-of-5 采到了 73 个潜在可救样本，却只在 26 个上选对了；ReTrace 生成正确候选 69 个、成功修回 60 个。结论很干脆：**重复采样能碰到正确轨迹，但没有跨轮反馈的独立运行守不住它**——风险分单独挑候选经常挑错，而 ReTrace 的干预和逐轮重评估让搜索真正“沿着失败往前走”。

### 检测器的选型探索

作者还试过把检测当端到端轨迹分类问题来做：

| 方法 | Risk Rate | Error Recall ↑ | False Positive Rate ↓ | Balanced Accuracy ↑ | MCC ↑ |
| --- | --- | --- | --- | --- | --- |
| Step Threshold | 0.2425 | 0.2456 | 0.1304 | 0.5576 | 0.0432 |
| Logistic Regression | 0.2575 | 0.2633 | **0.0435** | 0.6099 | 0.0808 |
| Random Forest | 0.9954 | **0.9964** | 0.9565 | 0.5200 | 0.0947 |
| Trace Transformer | 0.8048 | 0.8055 | 0.7826 | 0.5114 | 0.0093 |
| Contrastive Transformer | 0.7367 | 0.7367 | 0.7391 | 0.4988 | -0.0009 |
| **ReTrace** | 0.7841 | 0.8031 | 0.0870 | **0.8581** | **0.280** |

> 表解：在极度类别不平衡下，强分类器容易“把什么都判成高风险”（Random Forest 召回 99.64% 但误报 95.65%，Trace Transformer 召回 80.55% 但误报 78.26%）。ReTrace 在相近召回水平下把误报率从 78.26% 压到 8.70%——支持“用晚期状态上的持续风险累积”而非“直接做端到端轨迹分类”。

## 跨模型、跨数据集：跟骨干走，不跟数据集走

| Backbone | Default Accuracy | Final Accuracy |
| --- | --- | --- |
| Dream | 0.0266 | 0.0935 |
| LLaDA | 0.0670 | 0.0901 |

> 表解：同一批 SimpleQA 问题上，ReTrace 把 Dream 从 2.66% 提到 9.35%，把 LLaDA 从 6.70% 提到 9.01%。LLaDA 的配置变化明显：风险累积起点从第 49 步提前到 47 步，风险基线从 $\gamma=0.75$ 降到 $\gamma=0$。作者的轨迹统计给了解释：LLaDA 的错误路径更稳定、对错误候选赋予更高置信度，不确定性和风险信号更弱，这类“高置信错误”也更难被局部干预扳回来——这与它更小的提升幅度一致。

| Dataset | Default Accuracy | Final Accuracy |
| --- | --- | --- |
| SimpleQA | 0.0266 | 0.0935 |
| TruthfulQA | 0.1595 | 0.1963 |
| PopQA | 0.1451 | 0.1598 |

> 表解：固定 Dream、换数据集，三个事实问答基准上全部提升。Dream 的配置在三个数据集间几乎不变，而换骨干则要明显调整观察窗口和风险基线——说明 ReTrace 对**去噪动力学**的敏感度远高于对数据来源的敏感度。

## 案例研究：第一轮修实体，第二轮纠根因

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Not-All-Errors-Are-Final-Hallucination-Mitigation-as-Trajectory-Search-in-Diffusion-Language-Models/cs.png)

> 图解：四个修复示例。删除线标出 Dream 默认的错误答案，蓝色加粗标出修正后的答案，R1、R2 表示第一、二轮修复。第一轮直接把三个貌似合理的实体错误改对（Elon Musk → Elon Gold、Hassoke College → Radcliffe College、Dubai → Abu Dhabi）。Caesar salad 的例子最有信息量：Dream 默认说这道菜以 Julius Caesar 命名；第一轮干预只把 “named after” 改成 “named for”，实体错误原封不动——因为修正后的轨迹风险仍高于接受阈值，ReTrace 自动发起第二轮，最终正确归因于厨师 Caesar Cardini。

这个案例说明了两件事：局部干预确实能找回默认轨迹漏掉的事实答案；而**逐轮重评估**让搜索在“改了措辞没改错误”时能继续深挖，把预算花在根因上。

## 总结

- **问题新视角**：把 dLLM 的幻觉缓解形式化为选择性轨迹搜索——默认答错不代表模型不会，15.04% 的默认错误中正确答案潜在可达（top-20）。
- **关键观测**：去噪存在时间不对称，错误晚期才好检测、干预早期才有效，两者的错位是核心矛盾。
- **方法设计**：ReTrace 用晚期持续风险触发新一轮去噪，在新轮早期做累积禁词 + 重掩码，候选无 gold answer 重评估，阈值递增的多轮搜索直到接受或预算耗尽。
- **风险受控**：LTT + 二项检验 + Bonferroni 对漏检与误伤双风险做有限样本认证，432 个候选策略中 139 个过检，部署策略把误伤钉在认证上限内。
- **效果**：SimpleQA 上 Dream 准确率 2.66% → 9.35%，净收益 +58，检测 Balanced Accuracy 0.8581；LLaDA、TruthfulQA、PopQA 上同样提升。

局限也坦率：ReTrace 只能救回“在给定干预空间和预算内存在正确轨迹”的错误，高置信错误（如 LLaDA）仍难撼动。但把幻觉缓解看作轨迹搜索，本身开启了一条新路线——更大的干预空间、更高效的搜索策略、更可靠的轨迹选择标准，都是值得继续挖的方向。

> 本文参考自 [Not All Errors Are Final: Hallucination Mitigation as Trajectory Search in Diffusion Language Models](http://arxiv.org/abs/2612.13589v1)