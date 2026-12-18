# Weight-Space Sampling：扰动权重采样大模型，只改归一化层即可

大语言模型（LLM）的推理采样通常只在 Token 空间进行：权重保持冻结，每一步从输出分布中随机抽取下一个词。UC Berkeley、Google 等机构的这项研究反其道而行之，提出了 **权重空间采样（Weight-Space Sampling, WSS）**：先给模型权重注入高斯噪声得到一个“邻近模型”，再全程使用贪心解码（Top-1）。在 OLMo-3-7B 的代码与数学基准上，WSS 的 pass@16 与 Token 采样的差距最大仅为 1.62 个百分点；更惊人的是，只扰动占比不到 0.01% 的归一化层参数，就能复现绝大部分多样性。这篇文章把“从固定模型中抽 Token”重新定义为“从邻近模型群体中抽模型”，为推理时扩展（Test-Time Scaling）、进化策略（ES）训练和群体模型部署提供了统一的视角。

## 从“抽 Token”到“抽模型”：什么是权重空间采样

在标准推理中，给定参数 $\theta$ 和上下文前缀 $x$，Token 空间采样（Token-Space Sampling, TSS）按照带温度的 Softmax 分布抽取下一个 Token $v$：

$$
p_T^\theta(v \mid x) = \frac{\exp(z_\theta(x)_v / T)}{\sum_{u \in \mathcal{V}} \exp(z_\theta(x)_u / T)}
$$

其中 $z_\theta(x)_v$ 是 Token $v$ 的 Logit，$T > 0$ 是温度，$\mathcal{V}$ 是词表。温度越高，概率分布越平坦，随机性越强。

WSS 则把随机性的来源从“解码阶段”提前到了“模型本身”。它不再对 Token 掷骰子，而是在每个权重矩阵 $W$ 上叠加各向同性高斯噪声 $\varepsilon$，并用该矩阵的均方根（RMS）进行缩放：

$$
\widetilde W = W + s\,\mathrm{RMS}(W)\,\varepsilon, \qquad \mathrm{RMS}(W) = \frac{\lVert W\rVert_F}{\sqrt{|W|}}, \qquad \varepsilon_{ij} \sim \mathcal{N}(0, 1)
$$

这里 $|W|$ 是矩阵元素个数，$s \ge 0$ 控制 **相对扰动强度**。因为不同层的权重尺度差异很大，用 RMS 归一化能保证噪声始终相对于各张量自身的量级。得到扰动模型 $\tilde{\theta}$ 后，生成过程全程只选概率最高的 Token，不再引入任何解码噪声。

为了衡量一群邻近模型整体表现出的随机性，作者定义了模型的 **Top-1 分布**：

$$
q_s^\theta(v \mid x) = \Pr_{\tilde{\theta}}\!\left[ v = \arg\max_{u \in \mathcal{V}} z_{\tilde{\theta}}(x)_u \right]
$$

直观地说，就是对同一个前缀 $x$ 采样 1,000 个扰动模型，统计每个 Token $v$ 成为“第一名”的频率。当 $s=0$ 时，所有模型都退化为原模型的贪心预测，这正好对应 TSS 在 $T=0$ 时的行为。

![Weight-space sampling and the induced top-1 distribution](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/weight-space-sampling.png)

> 图解：权重空间采样与 Top-1 分布的构建流程。给定 Prompt $x$（第 1 步），对原模型权重施加相对强度为 $s$ 的高斯噪声（第 2 步），得到多个邻近模型并分别取各自概率最高的下一个 Token（第 3 步，图中用颜色区分不同预测，共展示 8 次采样）。统计每个 Token $v$ 被排第一的模型占比，即经验 Top-1 分布 $\hat{q}_s^\theta(v \mid x)$，再与原模型在温度 $T$ 下的输出分布 $p_T^\theta(v \mid x)$ 对比（第 4 步）。

一句话总结这篇工作的四个核心发现：

- 在中等扰动强度下，WSS 的 Top-1 分布与原模型在某个温度 $T$ 下的输出分布高度吻合。
- 扰动强度 $s$ 越大，最匹配的温度 $T$ 越高，$s$ 可以直接当作控制随机性的旋钮。
- 这种对应关系能从单 Token 推广到完整的代码与数学长序列生成，两者解题集合与代码结构高度重叠。
- 只需扰动占比不到 0.01% 的归一化层参数，就能以轻量方式复现全参数扰动的效果。

## 单 Token 对应关系：扰动强度如何充当“温度旋钮”

要验证 WSS 能否替代 TSS，首先要回答：邻近模型的 Top-1 分布，到底像不像原模型在某个温度下的 Token 分布？

作者在 LAMA TRex 和 PopQA 事实召回数据集上构建了 1,000 条句子补全 Prompt，使用 Qwen3-8B-Base 和 OLMo-3-7B-Instruct 进行测试。对于每个 Prompt 和扰动强度 $s$，作者抽取 1,000 个全参数扰动模型记录其贪心预测，用经验频率估计 $q_s^\theta$；同时在 **全词表** 上计算它与 $p_T^\theta$ 之间的 Jensen-Shannon 散度（JSD），寻找使 JSD 最小的最佳温度 $T^*$。JSD 为 0 表示两个分布在每个 Token 上的概率完全一致。

### 定性观察：相似、重排与易主

![Prompt 343 next-token probabilities](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/section3/prompt_343.png)

![Prompt 994 next-token probabilities](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/section3/prompt_994.png)

![Prompt 235 next-token probabilities](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/section3/prompt_235.png)

> 图解：Qwen3-8B-Base 在三个事实召回 Prompt 上的下一 Token 概率对比。每张子图展示拟合温度下降序排列的前 7 个 Token，原模型概率以柱状图保留，WSS 概率为 $s=0.10$ 时 1,000 次全权重扰动中各 Token 胜出的频率。左图（prompt_343）在 $s=0.10$ 时最匹配 $T=0.8$，且 Token 相对排序保持不变；中图（prompt_994）在相同 $s=0.10$ 下第一名未变，但后续 Token 顺序被重排；右图（prompt_235）则连概率最高的 Token 也发生了更替。

这三张图揭示了一个关键差异：**温度缩放是保序的，而权重扰动会改变 Token 的偏好顺序**。在 TSS 中，调高温度只会让低排名 Token 更容易被抽到，绝不会改变它们之间的相对大小关系；但在 WSS 中，原本排名第二的 Token 完全可能因为扰动而在邻近模型群体中反超第一名。

### 定量规律：强度越大，匹配温度越高，但残差也越大

个别案例只能说明现象存在，1,000 条 Prompt 的统计结果则揭示了更完整的规律：

![Temperature fits](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/section3/temperature_fits.png)

![Residual mismatch](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/section3/residual.png)

![Changes in top-1 prediction](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/section3/top1_changes.png)

> 图解：全参数扰动强度 $s$ 对 1,000 条事实召回 Prompt 下一 Token 预测的影响。左图（a）每列表示使全词表 JSD 最小的温度 $T^*$ 所对应的 Prompt 百分比，上为 Qwen、下为 OLMo；随着 $s$ 增大，最佳匹配温度整体上移。中图（b）实线为各 Prompt 最小 JSD 的中位数，阴影为 25%–75% 分位数区间，虚线为前 500 次与后 500 次扰动采样分布之间的 JSD 基线；中位数与离散度随 $s$ 同步上升，且始终远高于采样噪声基线。右图（c）为扰动模型贪心预测与同 Prompt 下 $s=0$ 原始预测不同的采样占比（%）。

我们可以把定量趋势拆成三点来看：

- **微扰趋近贪心**：在最小非零强度 $s=0.005$ 时，87.9% 的 Qwen Prompt 和 92.3% 的 OLMo Prompt 最佳匹配 $T^*=0$，说明微小扰动几乎不会改变模型的首选 Token。
- **中强度对应中高温**：在 $s=0.025$ 时，75.8% 的 Qwen Prompt 匹配 $T^*=0.3$；OLMo 则分裂为 $T^*=0$（51.3%）和 $T^*=0.3$（46.8%）。到了 $s=0.15$，两个模型都有最多 Prompt 匹配 $T^*=0.8$（Qwen 56.1%，OLMo 41.9%）。
- **强扰动脱离单一温度**：随着 $s$ 增大，最佳温度 $T^*$ 在不同 Prompt 间变得越来越分散，且拟合后的最小 JSD 中位数持续走高。虚线基线始终很低，证明这种偏差不是有限采样带来的估计噪声，而是高阶非线性效应的真实体现。

下面是论文附录中给出的精确百分比，每一列之和均为 100%（每 0.1% 对应一条 Prompt），方便复现时对照：

**Qwen3-8B-Base 最佳匹配温度分布（%）**

| $T^* \backslash s$ | 0 | 0.005 | 0.01 | 0.0125 | 0.025 | 0.05 | 0.075 | 0.1 | 0.125 | 0.15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 95.3 | 87.9 | 74.8 | 65.5 | 23.6 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.3 | 4.3 | 12.0 | 25.1 | 34.5 | 75.8 | 73.0 | 10.6 | 0.8 | 0.2 | 0.2 |
| 0.6 | 0.4 | 0.1 | 0.1 | 0.0 | 0.6 | 26.3 | 81.9 | 68.6 | 31.8 | 11.8 |
| 0.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 7.1 | 27.9 | 55.9 | 56.1 |
| 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 2.5 | 10.8 | 27.3 |
| 1.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 1.3 | 4.5 |
| 1.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 |

**OLMo-3-7B-Instruct 最佳匹配温度分布（%）**

| $T^* \backslash s$ | 0 | 0.005 | 0.01 | 0.0125 | 0.025 | 0.05 | 0.075 | 0.1 | 0.125 | 0.15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 96.2 | 92.3 | 84.1 | 78.2 | 51.3 | 14.6 | 2.0 | 0.4 | 0.3 | 0.5 |
| 0.3 | 3.8 | 7.6 | 15.8 | 21.7 | 46.8 | 70.9 | 54.4 | 28.7 | 12.6 | 7.1 |
| 0.6 | 0.0 | 0.1 | 0.1 | 0.0 | 1.8 | 13.1 | 37.0 | 54.5 | 52.7 | 35.5 |
| 0.8 | 0.0 | 0.0 | 0.0 | 0.1 | 0.1 | 1.3 | 5.7 | 13.8 | 27.7 | 41.9 |
| 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.9 | 2.6 | 6.2 | 13.6 |
| 1.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 1.4 |
| 1.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 为什么扰动权重会等价于调温度？

在权重上加噪声，和最后一步对 Logits 做温度缩放，看起来毫不相干。为什么在中等强度下，两者会产生几乎一样的随机行为？

作者用一个简洁的一阶近似给出了答案：**这两种采样在数学形式上，都可以看作“给原模型的 Logits 加噪声，再取最大值”**。

### Token 空间采样：精确的高斯-最大技巧（Gumbel-Max Trick）

从温度 $T$ 下的分布 $p_T^\theta$ 中抽 Token，严格等价于给每个 Logit 加上独立的 Gumbel 噪声后取最大值：

$$
v = \arg\max_{u \in \mathcal{V}} \left[ z_\theta(x)_u + T\,G_u \right], \qquad G_u \sim \mathrm{Gumbel}(0, 1)
$$

温度 $T$ 在这里就是 Gumbel 噪声的缩放系数：$T$ 越大，注入 Logits 的噪声越强，低排名 Token 反超的概率就越高。

### 权重空间采样：近似的高斯 Logit 噪声

设权重扰动为 $\delta = \tilde{\theta} - \theta$，它可写为 $\delta = s\,\eta$，其中 $\eta = \mathrm{RMS}(W)\varepsilon$ 是未乘 $s$ 的高斯噪声。当扰动较小时，对扰动模型的 Logits 做一阶泰勒展开：

$$
z_{\tilde{\theta}}(x) \approx z_\theta(x) + J_\theta(x)\,\delta = z_\theta(x) + s\,G^w, \qquad G^w = J_\theta(x)\,\eta
$$

其中 $J_\theta(x)$ 是 Logits 对权重的 Jacobian 矩阵。由于高斯向量的线性组合仍服从零均值高斯分布，$G^w$ 也是一个零均值高斯噪声向量。

把两者并排写在一起，对应关系一目了然：

$$
\begin{aligned}
\text{Token-space sampling:} \quad & v = \arg\max_{u \in \mathcal{V}} \left[ z_\theta(x)_u + T\,G_u \right] \\
\text{Weight-space sampling:} \quad & v \approx \arg\max_{u \in \mathcal{V}} \left[ z_\theta(x)_u + s\,G^w_u \right]
\end{aligned}
$$

**博主点评**：这个推导的巧妙之处在于，它把高维参数空间里的复杂扰动，投影回了低维的 Logits 空间。$s$ 和 $T$ 占据了完全相同的位置——都是噪声的乘数。噪声相对于 Logit 之间的差距越大，首选 Token 被推翻的频率就越高。同时，因为 $G^w = J_\theta(x)\eta$ 依赖于具体模型和 Prompt 的 Jacobian，同一个 $s$ 在不同 Prompt 上产生的 Logit 噪声大小不同，这也解释了为什么最佳温度 $T^*$ 会随 Prompt 而变化。

### 两个不可忽略的差异

即便在一阶近似下，WSS 和 TSS 仍有本质区别：

1. **噪声结构不同**：Gumbel 噪声 $G$ 在不同 Token 之间独立同分布；而 $G^w$ 是各向异性、彼此相关的高斯噪声，不同 Token 分到的噪声方差不同。低排名 Token 可能拿到更大的噪声，从而改变 Token 的相对排序。
2. **线性近似会失效**：泰勒展开只在 $s$ 较小时成立。当扰动强度增大，高阶项不可忽略，Top-1 分布就会逐渐偏离任何单一温度缩放后的分布。

## 长序列生成：代码与数学推理上的 Test-Time Scaling

单 Token 的吻合并不意味着长文本生成也会一致。在完整生成中，TSS 每一步都重新抽取独立噪声，而 WSS 在整个序列生成过程中复用同一个扰动模型。这种轨迹层面的动力学差异，是否会影响最终准确率？

作者在代码基准 MBPP+、LiveCodeBench 和数学基准 MathArena 上，使用 OLMo-3-7B-Instruct 和 Qwen3-8B 测试了 pass@1（单样本准确率）和 pass@16（16 次尝试内至少解出一题的比例），并为每种方法挑选 pass@16 最高的温度 $T^\star$ 和扰动强度 $s^\star$。

| 模型 | 基准测试 | 贪心解码 | $T^\star$ | TSS pass@1 | TSS pass@16 | $s^\star$ | WSS pass@1 | WSS pass@16 | $\Delta_1$ | $\Delta_{16}$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-3-7B | MBPP+ | 61.38 | 1.20 | 56.07 | 80.54 | 0.100 | 56.21 | 80.19 | +0.14 | -0.35 |
| OLMo-3-7B | LiveCodeBench | 18.71 | 0.80 | 18.66 | 40.94 | 0.025 | 19.74 | 40.16 | +1.08 | -0.78 |
| OLMo-3-7B | MathArena | 38.54 | 0.60 | 36.84 | 61.69 | 0.025 | 36.75 | 60.07 | -0.09 | -1.62 |
| Qwen3-8B | MBPP+ | 68.78 | 1.20 | 66.29 | 80.10 | 0.075 | 61.84 | 83.64 | -4.45 | +3.54 |
| Qwen3-8B | LiveCodeBench | 26.02 | 0.30 | 25.58 | 40.74 | 0.025 | 24.74 | 42.30 | -0.84 | +1.56 |
| Qwen3-8B | MathArena | 17.36 | 1.00 | 17.79 | 43.40 | 0.0125* | 17.33 | 37.38 | -0.46 | -6.02 |

> 注：分数均为百分比；$\Delta_k$ 为 WSS 减去 TSS 的 pass@$k$ 差值（百分点）。带 * 的设置在 Qwen/MathArena 上有 28.6% 的生成达到了 Token 上限。

从表中可以读出三个关键信息：

- **整体表现旗鼓相当**：在 OLMo-3-7B 上，两种方法的 pass@16 在所有基准上的差距都不超过 1.62 个百分点，且都远好于贪心解码。
- **牺牲单发精度换取更高覆盖率**：在 Qwen3-8B 的两个代码基准上，WSS 的 pass@1 略低，但 pass@16 反而更高（MBPP+ 提升 3.54 个百分点，LiveCodeBench 提升 1.56 个百分点）。这说明固定权重扰动虽然让单条轨迹更“贪心”，却在 16 次尝试中探索到了更多样且正确的解题路径。
- **唯一的短板来自贪心退化**：在 Qwen3-8B/MathArena 上，WSS 落后 6.02 个百分点。原因在于纯贪心解码容易触发重复与过度生成（28.6% 的输出触顶 Token 上限）。在其余五个设定中，WSS 都避开了这种退化，表现持平或更好。

## 两种采样能否叠加？只改归一化层够不够？

既然 WSS 和 TSS 都能提升多样性，下一个问题自然是：把两者结合起来用，能不能实现 1+1 > 2？如果每次都要扰动几十亿参数，部署成本又能否承受？

### 联合采样：编码略有增益，数学可修复贪心退化

作者扫描了 $s \in \{0, 0.05, 0.075, 0.1\}$ 与 $T \in \{0, 0.3, 0.6, 1.0\}$ 的组合网格，每个候选解都使用新的权重扰动：

- **代码任务收益温和**：在全部四组代码对比中，联合采样比更强的单一方法仅提升 1.23–2.34 个百分点（例如 OLMo/MBPP+ 仅从约 80% 提升到 81.89%）。当 $s$ 和 $T$ 同时调大时，两者会对同一份 Logit 空间过度加噪，反而损害性能。
- **数学任务互补明显**：在 MathArena 上，纯温度采样的最高分仍比最佳联合设定高 1.39（OLMo）和 2.09（Qwen）个百分点。但加入适量的温度后，Qwen 的 pass@16 从 36.11% 跃升至 40.97%，OLMo 从 58.33% 升至 61.11%，基本修复了纯 WSS 因贪心重复导致的截断问题。

### 归一化层采样：0.01% 参数的轻量替代方案

扰动全部权重在部署时开销巨大。作者早期尝试了低秩扰动、仅扰动 Attention 层或 MLP 层，最终发现 **只扰动归一化层（LayerNorm 或 RMSNorm）** 是参数效率最高的方案。直觉上，归一化层直接位于残差流上，控制着每个模块前隐藏表示的几何形状与尺度，因此改动极少的参数就能向全网传播结构化的变化。

![Full vs norm-only JSD](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/full_vs_norm_jsd.png)

![Full vs norm-only MATH-500](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/full_vs_norm_math500.png)

![Full vs norm-only MBPP+](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/full_vs_norm_mbpp.png)

> 图解：归一化层采样（Norm-Layer WSS）与全参数扰动的对比。左图（a）为 Qwen3-8B-Base 在 1,000 条事实召回 Prompt 上，全参数扰动与仅归一化层扰动的两两中位 JSD 热力图，方框标出每个 $s_{\text{norm}}$ 对应的最小 JSD $s_{\text{full}}$；由于只改动了极少参数，最佳匹配落在主对角线下方，$s_{\text{norm}}$ 约为 $s_{\text{full}}$ 的 2 倍。中图（b）和右图（c）为 Qwen3-1.7B（关闭思考模式）在 MATH-500 和 MBPP+ 各 100 题子集上，12 档扰动强度 $s \in [0, 0.2]$、每题 16 次采样下的 pass@1 与 pass@16 曲线；归一化层曲线整体右移，但峰值 pass@16 几乎一致。

在分布匹配上，归一化层采样的 Top-1 分布与全参数扰动的中位 JSD 仅为 0.000–0.047 nats。对应关系大致为 $s_{\text{norm}}=0.05$ 匹配 $s_{\text{full}}=0.025$，$s_{\text{norm}}=0.10$ 匹配 $s_{\text{full}}=0.05$，$s_{\text{norm}}=0.15$ 匹配 $s_{\text{full}}=0.075$。这只需要在超参数上乘个约 2 的系数即可。

在下游任务上，两条曲线不仅峰值接近，连高噪声下的性能崩塌点也只是同步右移——例如在 MATH-500 和 MBPP+ 上，pass@16 跌破 60% 的临界点在 $s_{\text{full}}=0.075$ 处出现，而归一化层采样则推迟到了 $s_{\text{norm}}=0.10$。这意味着在实际部署中，只需改动极少量参数并重新校准 $s$，就能获得接近全参数扰动的 Test-Time Scaling 收益。

## 对模型训练与部署的启示

把随机性从 Token 转移到权重上，带来的不只是采样方式的替换，更改变了我们理解和利用这种随机性的方式。

### 训练侧：解释进化策略（ES）为何有效

近期的研究表明，进化策略（Evolution Strategies, ES）可以通过扰动权重并贪心解码来微调大模型。这与 GRPO 等强化学习算法形成了有趣的对照：GRPO 从固定模型中通过 Token 采样生成多条 Rollout，而 ES 从多个扰动模型中贪心生成 Rollout。

既然两种采样在单样本准确率、问题覆盖率和解答风格上高度一致，ES 无需随机解码就能有效探索也就不足为奇了。更重要的是，本文建立的 $s$ 与 $T$ 的对应关系，让 ES 中的噪声尺度有了明确的物理意义——它正是 GRPO 中采样温度的权重空间版本。未来我们可以在匹配探索强度的前提下，公平比较两者在信用分配（Credit Assignment）机制上的差异。

### 部署侧：群体模型服务不牺牲质量

“群体服务（Population Serving）”提出同时部署一组扰动后的模型副本，收集各副本的奖励并用 ES 周期性更新原模型，从而让模型利用推理阶段的算力持续学习。但这种做法会不会损害用户体验？

本文的数据给出了否定的回答：在六个模型-基准组合中，有五个组合的单样本准确率差距不超过 1.1 个百分点。在较小扰动强度下，归一化层采样的 pass@1 也几乎与未扰动模型持平。用户从扰动模型群体中感受到的回答多样性，与普通的温度采样几乎一致。

## 相关工作：这篇论文补上了哪块拼图？

- **语言模型采样**：温度、Top-$k$、核采样（Nucleus Sampling）以及自一致性（Self-Consistency）都在固定权重下重塑输出分布，随机性完全位于解码端。
- **模型分布上的采样**：贝叶斯神经网络（BNN）、PEP 和低秩权重扰动通常通过平均多个扰动模型的预测来估计不确定性，属于“对预测求平均”。本文则对每个扰动模型做贪心解码，研究其 **预测结果的分布**。从形式上看，单 Token 的 Top-1 分布属于扰动-MAP（Perturb-and-MAP）框架，Gumbel-Max 是其精确特例。
- **从采样模型中解码**：B-Trans 在每个归一化层后添加固定的高斯偏移以提升翻译或生成多样性，并发现整条序列固定偏移比逐 Token 重采更准。本文并非单纯追求“更多样”，而是系统刻画了权重扰动与温度采样在不同强度下的 **对应关系**。
- **参数空间探索**：参数空间噪声与 ES 长期用于强化学习探索，近期也被引入 LLM 后训练。本文回答了一个更前置的问题：在固定模型上，权重噪声到底等价于多少温度？并发工作 Dufour 等人发现给冻结模型的 Logits 直接加固定偏置也能复现部分收益，但他们关注的是能否预测单次扰动的获胜 Token，而本文统计的是扰动群体的获胜频率分布，并将其延伸到了完整的长序列生成。

## 附录深挖：解题重叠度与代码结构有多像？

聚合分数接近，会不会出现“你解出的题我不会，我解出的题你不会”的情况？为了回答这个问题，附录设计了两套严格的 **同预算、去基准（Reference-Adjusted）** 对比实验。

### 问题覆盖重叠度

设 $\mathcal{P}$ 为全部题目，$S_A^{(k)}$ 为批次 $A$ 中至少解对 $k$ 次的题目集合。方向性独占覆盖率 $E_{A \to B}^{(k)}$ 衡量“A 解出而 B 未解出”的题目占比。但即便同一方法跑两批，也会因随机性产生差异，因此作者用同方法的两个独立批次 $A_1, A_2$ 作为基线进行扣除：

$$
E_{A \to B}^{(k)} = \frac{|S_A^{(k)} \setminus S_B^{(k)}|}{|\mathcal{P}|}, \qquad \Delta_{A \to B}^{(k)} = E_{A \to B}^{(k)} - E_{A_1 \to A_2}^{(k)}
$$

实验排除了共有的贪心样本和截断率超过 20% 的配置，将两种方法的生成池无放回地子采样到每题相同的预算 $n$，重复 200 次取均值。$\Delta \approx 0$ 表示跨方法的差异与同一方法内部的随机涨落无异。

| 模型 | 基准测试 | $k=1$: $T\to W$ | $k=1$: $W\to T$ | $k=1$: Diff. | $k=5$: $T\to W$ | $k=5$: $W\to T$ | $k=5$: Diff. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo | MBPP+ | +0.1 | -0.1 | -0.2 | +0.3 | +0.9 | +0.6 |
| OLMo | LiveCodeBench | +2.1 | -0.2 | -2.3 | -0.7 | +0.3 | +1.0 |
| OLMo | MathArena | +1.4 | -0.6 | -2.0 | +2.4 | -1.2 | -3.6 |
| Qwen | MBPP+ | -1.0 | +2.1 | +3.1 | -0.2 | +3.5 | +3.7 |
| Qwen | LiveCodeBench | -0.5 | +1.5 | +2.0 | +0.4 | +0.7 | +0.3 |

> 注：数值为百分点；Diff. 为 $W\to T$ 减去 $T\to W$。Qwen/MathArena 因权重采样截断过于频繁而省略。

结果显示，Qwen/MBPP+ 上 WSS 具有稳定的独占解题优势（$k=5$ 时 Diff. 为 +3.7），OLMo/MathArena 则更偏向温度采样。OLMo/LiveCodeBench 上，温度采样更容易“至少蒙对一次”，但当要求稳定解对 5 次时，这一优势便消失了。

### 正确代码的结构重叠度

对于正确程序，作者提取了三种描述符：去掉标识符、字面量和文档字符串后的归一化抽象语法树（AST）、控制流结构、以及导入的库。对每题无放回抽取 8 个正确解，计算方向性结构重叠率 $O_{A \to B}^{(f)}$ 并减去同方法基线，重复 1,000 次：

$$
O_{A \to B}^{(f)} = \frac{1}{|\mathcal{P}|} \sum_{p \in \mathcal{P}} \frac{|F_{A,p}^{(f)} \cap F_{B,p}^{(f)}|}{|F_{A,p}^{(f)}|}, \qquad \Delta_{A \to B}^{(f)} = O_{A \to B}^{(f)} - O_{A_1 \to A_2}^{(f)}
$$

![Reference-adjusted overlap in correct-program descriptors](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/old_figures/overlap_program_structure_no_docstrings.png)

> 图解：正确程序在 AST、控制流和导入库三个维度上的去基准结构重叠度（百分点）。每个方向均使用其自身的同方法重叠作为基线；0 附近表示跨方法生成的程序结构与同一方法内部采样一样相似。

在 OLMo/MBPP+ 上，三个维度都落在基线 1.7 个百分点以内，说明两种方法写出的正确代码在结构上几乎没有系统性差异。在 Qwen/MBPP+ 上，$W \to T$ 的 AST 重叠度比基线低 4.3 个百分点。

论文举了一个很直观的例子：MBPP+ 中有一道题要求判断整数列表的乘积是否为偶数。温度采样通常写“检查是否存在偶数元素”（如 `any`），而权重扰动更倾向于“显式把所有元素乘起来再判断”。两种实现都能通过测试，代码结构不同，但算法思想本质上是一致的。

### 联合采样完整网格与温度拟合细节

下表汇总了公共网格 $(s \in \{0, 0.05, 0.075, 0.1\}, T \in \{0, 0.3, 0.6, 1.0\})$ 内的最佳 pass@16（%）：

| 模型 | 基准测试 | 仅调 $T$ | 仅调 $s$ | 联合采样 | 联合增益 |
| --- | --- | --- | --- | --- | --- |
| OLMo | MBPP+ | 80.37 | 80.13 | 81.89 | +1.52 |
| OLMo | LiveCodeBench | 39.77 | 39.18 | 41.52 | +1.75 |
| OLMo | MathArena | 62.50 | 58.33 | 61.11 | -1.39 |
| Qwen | MBPP+ | 78.40 | 83.26 | 84.49 | +1.23 |
| Qwen | LiveCodeBench | 41.23 | 41.52 | 43.86 | +2.34 |
| Qwen | MathArena | 43.06 | 36.11 | 40.97 | -2.09 |

![OLMo MBPP+ joint pass@16](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/joint/grida_olmo_mbpp_pass16.png)

![Qwen MBPP+ joint pass@16](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/joint/grida_qwen_mbpp_pass16.png)

![OLMo LiveCodeBench joint pass@16](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/joint/grida_olmo_livecodebench_pass16.png)

![Qwen LiveCodeBench joint pass@16](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/joint/grida_qwen_livecodebench_pass16.png)

![OLMo MathArena joint pass@16](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/joint/grida_olmo_matharena_pass16.png)

![Qwen MathArena joint pass@16](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Sampling-a-Language-Model-by-Perturbing-Its-Weights/figures/joint/grida_qwen_matharena_pass16.png)

> 图解：公共网格上不同扰动强度 $s$ 与温度 $T$ 组合下的 pass@16（%）热力图，每个格子代表 16 次尝试内解出的题目百分比，同一基准下两个模型共用同一色标。左侧列为仅扰动权重（$T=0$），顶行为仅调温度（$s=0$）。在 MBPP+ 和 LiveCodeBench 上，内部格子能取得小幅提升；而在 MathArena 上，仅调温度的边界行（$s=0$）表现最佳，加入权重噪声后需要配合适度温度才能缓解贪心退化。

## 总结与展望

- **采样范式转移**：语言模型的随机性不必只来自逐 Token 采样，也可以来自对邻近模型的采样（WSS）——先扰动权重，再全程贪心解码。
- **扰动强度即温度**：在中等强度下，邻近模型的 Top-1 分布高度匹配原模型在某个温度 $T$ 下的输出分布，一阶泰勒展开揭示了 $s$ 与 $T$ 在 Logit 噪声上的等价地位。
- **长序列表现对齐**：在代码与数学基准上，WSS 与 TSS 的 pass@16、解题覆盖范围和代码结构高度一致，仅在大扰动下的贪心退化场景存在短板。
- **轻量级部署路径**：仅扰动占比不到 0.01% 的归一化层参数，重新校准强度 $s$ 后即可复现全参数扰动的分布与推理收益。
- **连接训练与服务**：该对应关系既解释了进化策略（ES）贪心探索的有效性，也为群体模型服务（Population Serving）的在线持续学习提供了质量保障。

当然，这项研究目前仅验证了 8B 及以下规模模型在事实召回、代码和数学任务上的固定检查点表现；如何在微调过程中保持这种对应、能否扩展到更大模型，以及同一扰动副本服务多请求时的长期稳定性，都是值得继续探索的方向。

> 本文参考自 [Sampling a Language Model by Perturbing Its Weights](http://arxiv.org/abs/2612.27227v1)