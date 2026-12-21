# ZE/MZE：共享随机性，让投机解码提速 32%

随机采样时，Target Model 的下一个 Token 往往有很高的不确定性，Draft Model 很难持续猜中，投机解码的加速效果因此受限。这篇来自 Stanford 的工作把生成前固定的一段随机二进制串共享给 Draft 与 Target，让“随机采样”变成给定前缀后可确定复现的计算，再据此构造候选树。论文提出精确解码的 Zero Entropy Speculation（ZE）和放宽精确性的 Monotone Zero Entropy Speculation（MZE）：前者在 Muse Glimmer 30B、单张 H100 上取得相对 DFlash-2 的 **1.153 倍平均吞吐**；后者在 2,111 个问题上取得 **1.324 倍 End-to-End 解码加速**，聚合准确率仅下降 **0.85 个百分点**。

## 从“猜分布”到“复现随机过程”

投机解码像一个高效的审稿流程：轻量 Draft Model 先写出一段候选文本，昂贵的 Target Model 再沿序列维度并行检查。一次 Target 前向计算若能接受多个 Token，就能减少串行解码步数；如果 Draft 经常猜错，并行验证的价值便会被浪费。

经典随机投机采样使用接受—修正机制。给定当前前缀，令 Target 和 Draft 的下一 Token 分布分别为 $p$ 和 $q$，先抽取 $Y\sim q$，以 $\min\{1,p_Y/q_Y\}$ 的概率接受；若拒绝，则从正残差 $(p_i-q_i)_+=\max\{p_i-q_i,0\}$ 归一化后的分布中补抽。最终输出仍严格服从 $p$，且 Draft 与输出一致的概率为：

$$
\Pr[X=Y]=1-\operatorname{TV}(p,q),\qquad
\operatorname{TV}(p,q)=\frac{1}{2}\sum_i|p_i-q_i|
$$

这是最大耦合：它让“平均接受概率”达到上限，却不代表对每一次具体随机数实现都做出了最优选择。ZE 的切入点正是后者——既然采样最终由分布和随机数共同决定，为什么不让 Draft 提前知道这份随机性？

实际系统还有严格的 **验证预算**：一次 Target 前向能够检查多少个 Token 位置。本文沿用 DFlash-2 在 Muse Glimmer 30B 上的设置，预算 $K=16$，其中包括一个已经提交的锚点 Token 和最多 15 个候选 Token。候选不再只是一条链，而是共享前缀的一棵树；问题随之变成：如何在固定的 16 个位置里，优先放入最可能被 Target 接受的路径？

![生成前预共享模型参数、随机磁带与证书规则](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Zero-Entropy-Speculative-Decoding/figures/01_precommitted_agreement.png)

> 图解：生成开始前，Draft 与 Target 共享 Prompt、Target 权重 $\theta$、随机磁带 $r$ 和证书规则 $C$。随机磁带为每个输出位置预先提供独立均匀随机数；证书则预先规定返回序列必须满足什么条件，Draft 可以自行决定如何生成候选。

## 固定随机性：采样结果变成确定性函数

直觉上，这相当于抽签前先把签筒中的随机序列记录下来。分布仍然可以是高熵的，但只要分布、随机序列和采样规则都已知，本次会抽中谁就完全确定。

形式化地，在生成前为每个输出位置 $t$ 和词表 Token $i$ 独立采样 $u_{t,i}\sim\mathrm{Uniform}(0,1)$，之后保持固定。论文采用指数竞赛采样规则，定义：

$$
\Phi(p;u_t)_i=u_{t,i}^{1/p_i}
$$

Target 在该位置应提交的 Token 为：

$$
z_t=\arg\max_i\Phi(p;u_t)_i
=\arg\max_{i:p_i>0}\frac{\log u_{t,i}}{p_i}
$$

指数竞赛的关键性质是 $\Pr_{u_t}[z_t=i]=p_i$，所以它仍然实现原来的随机采样；等价实现是 Gumbel-max 规则 $\arg\max_i\{\log p_i-\log(-\log u_{t,i})\}$。区别在于，$u_t$ 现在对 Draft 也可见，Draft 可以计算 $\arg\max_i\Phi(q;u_t)_i$ 来预测 Target 的选择；若 $p=q$，二者对每一份随机数实现都会一致。

这里的“零熵”指 **条件于固定随机磁带后，目标 rollout 不再随机**，并非把原始 Target 分布改成单点分布。同一输出位置的所有候选前缀都使用同一份 $u_t$，但不同前缀会产生不同的 $p$，因此各自的 $z_t$ 也可以不同。

![固定随机性下的候选树生成与合法路径选择](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Zero-Entropy-Speculative-Decoding/figures/02_generation_and_selection.png)

> 图解：Draft 在位置 $t$ 构造候选树，Target 并行评估整棵树；虚线边界内是满足预共享证书的路径，蓝色路径为最终提交的最长合法路径。图中的句子片段仅用于示意，真实树节点每次只包含一个 Token。

### 两种证书：逐 Token 一致，或概率不降低

论文把输出序列需要满足的规则称为 **证书（Certificate）**。对返回序列 $x=(x_1,\ldots,x_T)$，定义：

$$
p_t=p_\theta(\cdot\mid x_{<t}),\qquad
z_t=\arg\max_i\Phi(p_t;u_t)_i
$$

ZE 要求每个位置都复现 Target 在同一随机磁带下的选择：

$$
C_{\mathrm{ZE}}(\theta,r,x)=\text{ACCEPT}
\iff x_t=z_t\quad\forall t
$$

MZE 则允许替换，但替换后的 Token 在 Target 分布下不能比原选择更不可能：

$$
C_{\mathrm{MZE}}(\theta,r,x)=\text{ACCEPT}
\iff p_t(x_t)\geq p_t(z_t)\quad\forall t
$$

这个比较始终基于 **实际已提交的前缀**。如果前面发生过替换，后续反事实 Token $z_t$ 也要在新前缀下重新计算。因此，MZE 提供的是逐步、可检查的局部概率保证，而不是原始分布的全局等价保证。

## ZE：用随机性重排候选树，保持精确解码

解决了“如何确定 Target 会抽什么”之后，下一个问题是“如何把这份信息放进有限预算的候选树”。ZE 的做法不是只保留预测 Token，而是用它重新分配整棵树的搜索优先级。

对候选前缀上的 Draft 分布 $q$，ZE 使用如下变换：

$$
\Phi_\beta(q;u_t)_i=
\frac{\exp(\beta\log u_{t,i}/q_i)}
{\sum_{j:q_j>0}\exp(\beta\log u_{t,j}/q_j)},
\qquad \beta>0
$$

当 $q_i=0$ 时权重为 0。对任意 $\beta>0$，最高分 Token 都是 $\arg\max_i\Phi(q;u_t)_i$；$\beta$ 只改变分数集中程度，不改变 Draft 对 Target 的预测。

这个参数承担了搜索上的权衡：$\beta$ 越大，树越聚焦于随机性指定的候选；当 $\beta\to\infty$ 时，分布趋于单点，一旦第一个预测出错，就没有备选首 Token。较小的 $\beta$ 则保留更多原始 $q$ 的信息，为高概率替代路径留出预算。笔者认为，这个设计的关键不在于“更大胆地猜”，而在于 **同一份随机性同时指导主预测与备选路径排序**。

### 一轮 ZE 如何运行

1. 以当前输出前缀为根节点，初始化候选树。
2. 在每个候选前缀上，用该输出位置的 $u_t$ 计算 $\Phi_\beta(q;u_t)$。
3. 将一条路径上各 Token 的变换后权重相乘，得到路径分数。
4. 采用 best-first 扩展：反复加入父节点已在树中、路径分数最高的候选，直至达到 15 个候选 Token。
5. 通过一次 Target tree-prefill，并行得到根、内部节点和叶子处的下一 Token 分布。
6. 从根开始沿 Target 指定 Token $z_t$ 前进；遇到缺失子节点时，提交当前最长匹配前缀，并把第一个未匹配的目标 Token 作为 **bonus token** 追加。

如果第一个目标 Token 就不在树中，本轮也会提交这个 bonus token，不会空转。候选扩展与提交都不会越过 EOS 或输出长度上限。

![ZE 的随机性条件变换、候选树验证与提交过程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Zero-Entropy-Speculative-Decoding/figures/zero_entropy_algorithm.png)

> 图解：Target 用 $\Phi$ 和固定随机性确定应抽取的 Token，Draft 用 $\Phi_\beta$ 变换自身概率并构造 best-first 树。Target 并行评估全树后，ZE 沿匹配路径提交最长前缀，再追加第一个未匹配的目标 Token；因此每一步都与同一随机磁带下的 Target 采样一致。

ZE 的正确性可以直接归纳证明：树上被提交的每个 Token 都等于对应前缀下的 $z_t$，bonus token 也等于端点处的目标抽取，所以完整输出逐 Token 复现 Target rollout。对固定的 Target 和随机字符串，这一结论始终成立；在独立随机磁带的既定分布下，ZE 因而是 **分布精确的**。

## MZE：允许“同等或更优”的替代 Token

精确复现要求候选路径逐 Token 命中 $z_t$，仍可能浪费一些质量并不差的候选。MZE 将规则放宽为一句话：**要么猜中 Target 本来会说的词，要么给出一个 Target 认为至少同样可能的词。**

与 ZE 不同，MZE 直接使用未经 $\Phi_\beta$ 变换的 Draft 概率构造 best-first 树，固定随机性只用于检查证书。对树中前缀 $v$，令 Target 分布为 $p_v$，指定抽取为：

$$
z_v=\arg\max_i\Phi(p_v;u_t)_i
$$

对于标记为 $a$ 的子节点，仅当以下条件成立时，才把对应边标为可通行：

$$
p_v(a)\geq p_v(z_v)
$$

随后，MZE 从根出发，只沿可通行边寻找最深节点；深度相同时，选择 best-first 构建过程中更早插入末端节点的路径。最长路径是一种直接追求每轮进度的启发式规则，空路径也合法。最后同样在端点追加 $z_v$ 作为 bonus token，除非已经到达 EOS 或输出上限。

![MZE 的单调证书筛选与最长合法路径提交](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Zero-Entropy-Speculative-Decoding/figures/monotone_zero_entropy_algorithm.png)

> 图解：候选树仍由原始 Draft 概率构建，但每条边都要通过 $p(a)\geq p(z)$ 检查，其中两个概率均在同一前缀的原始 Target 分布下计算。蓝色路径是最长的全合法路径，MZE 提交该路径后，再在端点追加 Target 指定的 bonus token。

MZE 放弃了分布精确性，却保留了清晰、可验证的反事实保证。更重要的是，无论 ZE 还是 MZE，验证一条已经生成的序列都只需一次 Target prefill：重放各位置分布，使用同一随机磁带计算 $z_t$，再检查相应证书即可。这把加速采样与可验证推理连接到了同一个确定性协议中。

## 实验设置：区分吞吐、端到端速度与任务质量

论文使用 Inco AI 发布的 DFlash-2 Draft Model，Target 为 Muse Glimmer 30B。两组实验分别回答“精确解码每轮能走多快”和“改变提交规则后，完整回答能否更快且保持质量”。

| 项目 | 设置 |
|---|---|
| 硬件与精度 | 单张 NVIDIA H100 80GB，BF16，batch size 1 |
| 采样配置 | temperature 1，top-$k$ 64，top-$p$ 0.95，high reasoning |
| 验证预算 | $K=16$，含 1 个锚点与最多 15 个候选 Token |
| ZE 参数 | $\beta=0.25$ |
| 精确解码吞吐集 | 3,229 个问题、10 个基准，最多生成 4,096 Token |
| End-to-End 集合 | 2,111 个问题、10 个基准，最多生成 32,000 Token |

精确吞吐实验覆盖 GSM8K、HumanEval、MBPP、MATH-500、MT-Bench、AIME 2025、GPQA Diamond、LiveCodeBench v6、Arena-Hard v2 和 AlpacaEval。吞吐只统计提交 Token 数与解码时间，不计 Prompt prefill 和首个 Target Token，达到长度上限的回答仍保留。

End-to-End 集合包含 IFBench、MMLU-Pro、SuperGPQA、MedXpertQA-Text、MuSR、LiveCodeBench v6、BigCodeBench-Instruct、BBEH-Mini 各 256 题，以及 AIME 2026 的 30 题和 HMMT February 2026 的 33 题。这里同样排除 Prompt prefill 和首个 Target Token，但完整回答长度会影响总耗时。

## ZE 实验：精确解码吞吐提高 15.3%

在 3,229 个匹配问题上，ZE 的聚合解码吞吐达到 **179.6 tokens/s**，高于 Verify-16 Tree 的 **165.6 tokens/s** 和 DFlash-2 的 **154.3 tokens/s**。

![Muse Glimmer 30B 上三种方法的聚合精确解码吞吐](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Zero-Entropy-Speculative-Decoding/figures/aggregate_exact.png)

> 图解：图中比较 ZE、Verify-16 Tree 与 DFlash-2 在十个基准上的聚合吞吐，数值分别为 179.6、165.6 和 154.3 tokens/s。三者都保持精确解码，差异来自候选构建与接受过程，而非放松输出分布。

按十个基准等权计算吞吐比值的几何平均，ZE 相对 DFlash-2 为 **1.153 倍**，相对 Verify-16 Tree 为 **1.087 倍**。逐基准看，ZE 的吞吐均超过这两种方法：相对 DFlash-2 的加速从 MBPP 的 1.117 倍到 AlpacaEval 的 1.178 倍；相对 Verify-16 Tree 则从 GSM8K 的 1.072 倍到 MBPP 的 1.103 倍。

![六种解码方法在十个基准上的精确解码吞吐对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Zero-Entropy-Speculative-Decoding/figures/zeroentropy.png)

> 图解：图中同时列出自回归、DSpark、DFlash、DFlash-2、Verify-16 Tree 和 ZE（$\beta=0.25$）的 decode-only 吞吐。统计覆盖 3,229 个匹配问题，不含 Prompt prefill 与首个 Target Token；ZE 在所有十个基准上都超过 DFlash-2 和 Verify-16 Tree。

这组结果说明，提升并非来自牺牲采样精确性，而是来自更有效地利用固定验证预算：共享随机性让 Draft 把更多树位置分配给 Target 实际会走的路径。

## MZE 实验：End-to-End 提速 32.4%，准确率小幅下降

精确吞吐提高之后，更实际的问题是：完整回答是否也能更快完成？MZE 放松了精确证书，因此必须同时检查速度和回答质量，不能只看 tokens/s。

### 完整回答的解码速度

![五种方法相对自回归的 End-to-End 解码加速](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Zero-Entropy-Speculative-Decoding/figures/end_to_end.png)

> 图解：图中以自回归为每个基准的 $1\times$ 基准，比较 DFlash-2、Verify-16 Tree、ZE 和 MZE 的 End-to-End 解码加速。实验覆盖 2,111 个问题、最多 32,000 个生成 Token；MZE 在每个基准上都取得图中最大的加速。

十个基准等权的几何平均结果如下：

| 方法 | 相对 DFlash-2 | 相对 Verify-16 Tree | 相对自回归 |
|---|---:|---:|---:|
| ZE | 1.170× | 1.084× | 图中比较 |
| MZE | **1.324×** | **1.227×** | **4.858×** |

MZE 相对 DFlash-2 的逐基准加速介于 AIME 2026 的 **1.220 倍**与 LiveCodeBench v6 的 **1.436 倍**之间；相对 Verify-16 Tree 则介于 AIME 2026 的 1.141 倍与 SuperGPQA 的 1.332 倍之间。

这里必须采用 End-to-End 口径：MZE 会改变每轮提交长度，也会改变完整回答的 Token 数。只报告每秒 Token 数，会漏掉回答变长或变短对总耗时的影响。

### 聚合准确率与逐基准表现

![四种方法在 2,111 个问题上的聚合准确率](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Zero-Entropy-Speculative-Decoding/figures/aggregate_benchmark.png)

> 图解：聚合分数按每道题等权计算，并采用各基准自己的最终答案评分规则。MZE 答对 1,193 题，DFlash-2 与 Verify-16 Tree 均答对 1,211 题，相差 18 题，即 0.85 个百分点。

| 方法 | 聚合准确率 | 答对题数 |
|---|---:|---:|
| DFlash-2 | 57.37% | 1,211 |
| Verify-16 Tree | 57.37% | 1,211 |
| ZE | 57.22% | 原文未列出 |
| MZE | 56.51% | 1,193 |

DFlash-2、Verify-16 Tree 和 ZE 都是分布精确方法，有限题目上的分数仍可能因不同采样耦合而不同，因此精确性由算法保证，不需要靠一次 benchmark 分数证明。MZE 相对 ZE 低约 0.71 个百分点，相对 DFlash-2 和 Verify-16 Tree 低 0.85 个百分点，对应 2,111 题中少答对 18 题。

![四种方法在十个基准上的分别准确率](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Zero-Entropy-Speculative-Decoding/figures/benchmark_score.png)

> 图解：图中展示四个方法在各基准上的分数。除 AIME 2026 和 HMMT February 2026 分别只有 30、33 题外，其余八个基准各有 256 题；两个小样本数学基准每多答对一题，分数就会分别变化 3.33 和 3.03 个百分点。

在八个 256 题基准上，MZE 相对 DFlash-2 的准确率差异从 MMLU-Pro 的 **-2.34 个百分点**到 MuSR 的 **+0.39 个百分点**，BigCodeBench-Instruct 上两者相同。AIME 2026 上，MZE 答对 26/30，DFlash-2 与 Verify-16 Tree 为 27/30；HMMT 上，MZE 答对 23/33，DFlash-2 为 24/33，Verify-16 Tree 为 25/33。

这些结果支持“整体质量接近”，但还不足以精确刻画逐任务差异：当前每题只评估一个回答，小样本数学基准尤其对单题波动敏感，需要更多独立采样和更多届数学题目来缩小估计误差。

## 附录诊断：为什么接受更长，却没有同比例提速？

速度提升的直接原因可以从每轮接受的 Draft Token 数看出来。以下统计均使用 16 位置验证预算，不计锚点和 bonus token，并保留达到 32,000 Token 上限的回答及最后一轮部分验证。

### 平均接受长度

![四种方法在十个基准上的平均接受长度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Zero-Entropy-Speculative-Decoding/figures/acceptance_length.png)

> 图解：每根柱表示相应基准中“接受的 Draft Token 总数 ÷ 验证轮数”。MZE 在全部十个基准上都提高接受长度，说明单调证书确实让更多候选路径可被提交。

| 方法 | 十个基准等权平均接受长度 |
|---|---:|
| DFlash-2 | 3.56 |
| Verify-16 Tree | 3.90 |
| ZE | 4.31 |
| MZE | **5.79** |

ZE 相对 DFlash-2 和 Verify-16 Tree 分别提高 **21.1%** 和 **10.6%**；MZE 则分别提高 **62.5%** 和 **48.3%**。MZE 相对 DFlash-2 的逐基准增幅从 BigCodeBench-Instruct 的 44.2% 到 MedXpertQA-Text 的 87.1%。

### 接受长度分布

![SuperGPQA 上 0 到 15 个接受 Token 的轮次分布](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Zero-Entropy-Speculative-Decoding/figures/supergpqa_acceptance.png)

> 图解：横轴覆盖每轮可能接受的 0 到 15 个 Draft Token，纵轴为对应轮次占比，每个直方图按自身轮次数归一化，且不计 bonus token。ZE 主要减少短接受，MZE 还显著增加长接受。

SuperGPQA 上，接受 0 个 Draft Token 的轮次占比从 DFlash-2 的 18.8%，降至 Verify-16 Tree 的 12.0%、ZE 的 6.8% 和 MZE 的 **4.8%**；四者接受长度中位数依次为 2、3、4、5。

长接受也更常见：MZE 有 **19.6%** 的轮次至少接受 10 个 Draft Token，DFlash-2 和 Verify-16 Tree 分别只有 8.6% 和 9.0%。完整接受 15 个 Draft Token 的比例，MZE 为 **9.1%**，DFlash-2、Verify-16 Tree、ZE 分别为 3.4%、3.5% 和 3.0%。

### 回答变长抵消了部分收益

![四种方法的平均生成长度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Zero-Entropy-Speculative-Decoding/figures/generation_length.png)

> 图解：图中比较每个回答的平均生成 Token 数，包含推理与最终答案，统一在 32,000 Token 截断并保留被截断回答。MZE 的平均回答在十个基准上均长于 DFlash-2，在九个基准上长于 Verify-16 Tree。

按 Prompt 加权的平均生成长度分别为：DFlash-2 **4,739**、Verify-16 Tree **4,731**、ZE **4,732**、MZE **5,315**。MZE 相对 DFlash-2 平均多生成 **12.1%** 的 Token，逐基准增幅从 HMMT 的 1.9% 到 AIME 2026 的 33.5%。

长度上限的触发次数也明显增加：DFlash-2 为 29 次（1.37%），Verify-16 Tree 为 28 次（1.33%），MZE 为 75 次（3.55%）。

把 bonus token 计入、但排除首个 Target Token 后，DFlash-2、Verify-16 Tree 和 MZE 每轮平均提交 **4.64、5.03、6.90** 个 Token。MZE 每轮提交数比 DFlash-2 高 48.5%，同时回答长度增加约 12.1%，因此接受长度的增长不能按比例直接换算成完整任务提速。

## 结论与展望

- **共享随机性改变搜索信息**：固定随机磁带让 Draft 在 Target 执行前预测其采样结果，把高熵分布上的猜测转成确定性复现。
- **ZE 保持逐 Token 精确**：用 $\Phi_\beta$ 重排 best-first 候选树，在单张 H100 上取得相对 DFlash-2 的 1.153 倍精确解码吞吐。
- **MZE 用局部概率证书换速度**：允许提交概率不低于反事实 Token 的替代项，获得 1.324 倍 End-to-End 加速，聚合准确率下降 0.85 个百分点。
- **接受更长不等于同比例完成更快**：MZE 平均每轮接受更多 Token，但回答也平均变长 12.1%，并更频繁触及输出上限。
- **验证与加速可以共用一套协议**：固定随机性后，一次 Target prefill 就能检查精确或单调证书。

当前结果主要集中在单一 30B Target、DFlash-2 Draft 和单卡设置，MZE 的分布偏移与回答变长也需要更广泛评估；下一步值得研究如何训练能够主动利用这种“条件可压缩性”的 Draft Model，并将证书设计推广到更多模型与推理场景。

> 本文参考自 [Zero Entropy Speculative Decoding](http://arxiv.org/abs/2612.25280v1)