# LoopSeer：固定预算全局森林验证，加速循环 MoE 推理

这篇文章解决的是 **Looped MoE（循环混合专家）模型推理慢** 的问题。这类模型靠多次迭代共享的稀疏 MoE 核心层来换推理深度，但解码时每一轮循环都要从显存（HBM）重新加载一次被激活的专家，带宽成本随循环次数成倍放大。传统投机解码（Speculative Decoding）虽然能无损并行加速，但直接套用到 Looped MoE 上会遇到专家带宽、特征错位、卷积污染三重障碍。作者提出的 **LoopSeer** 是一个**免训练、无损**的投机解码框架：用一个与硬件匹配的固定验证预算锁住专家流量，再把候选 token 槽位按"存活分数"全局分配给单请求或多请求。效果非常硬：在 4 个 benchmark 上，外挂 DFlash-2 草稿头可达 **2.37 倍** 单请求加速，仅用内置 MTP 头也能到 **2.11 倍**，批处理场景最高 **2.22 倍** 加速、峰值吞吐 1837 tok/s。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Budgeted-Forest-Verification-for-Looped-Mixture-of-Experts-Language-Models/figures/fig_intro_mech.png)

> 图解：Looped MoE 解码中的专家内存带宽瓶颈。(a) 同一个 token 在不同循环轮次会路由到不同的专家；(b) 把不同轮次的 token 混在一批验证，每层激活的专家数比同轮次 token 一起验证时更多；(c) 随着验证宽度增大，需要从 HBM 加载的专家越来越多，吞吐在宽度 8 处见顶。

## 背景：为什么 Looped MoE 不能照搬普通投机解码

先建立直觉：**Looped MoE 是一种"参数复用换深度"的架构**。模型由 prelude（前奏）、一个被迭代 $R$ 次的共享稀疏核心层（core）、coda（尾声）组成。循环越多，推理越强，但每一轮循环都要重新跑一遍稀疏 MoE 层——而 MoE 解码是 **内存带宽受限** 的，瓶颈不在算力，而在把专家权重从显存搬进计算单元这件事本身。

投机解码的思路是"小模型先猜、大模型批量验证"，接受多少 token 就跳过多少步，理论上无损。但放到 Looped MoE 上，作者刻画了三个障碍：

1. **专家带宽障碍**：稀疏层要加载该轮所有候选 token 激活的专家的并集。验证树太宽，专家加载成本会超过多接受 token 带来的收益——上图 (c) 显示吞吐在宽度 8 处就见顶了。而且 token 在不同轮次会切换专家（连续轮次间 27%–33% 的活跃专家发生切换），跨轮流水线反而扩大活跃专家集合。更麻烦的是，这类模型（如 Inkling 2 Mini）在 attention 层之间交错着因果 ShortConv 层，平铺的验证缓冲会把**兄弟节点**的激活混进某个 token 的卷积窗口，直接污染预测。
2. **跨深度特征错位**：草稿器（drafter）要从目标模型的特定层抽取 hidden features，这些抽取位置是在某个参考循环数 $R_{ref}$ 下标定的。测试时循环数一变，冻结的层索引要么"漂移"、要么越界被裁掉；简单的按比例缩放又会把位置推离 prelude/core/coda 的阶段边界。
3. **批处理预算分配难题**：多个请求共享一个 token 预算 $T$ 时，要在"单请求内树的分支宽度"和"跨请求槽位再分配"之间做权衡，而并发数和 prompt 可预测性都在实时变化，任何静态启发式只能优化其中一个维度。

## 方法：LoopSeer 的三板斧

LoopSeer 的整体架构如下图所示，三个组件分别解决上面的三个障碍。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Budgeted-Forest-Verification-for-Looped-Mixture-of-Experts-Language-Models/figures/loopseer_arch.png)

> 图解：LoopSeer 总览。左侧的跨深度对齐把草稿器的特征抽取层映射到不同循环数下对应的 prelude/core/coda 阶段；中间的全局森林分配把共享 token 预算分派给单个或多个并发请求；右侧的同步验证对每个节点沿其根到节点的路径应用因果 ShortConv 窗口，最后做精确接受与状态压缩。

### 第一板斧：阶段对齐的特征抽取（Stage Alignment）

为什么冻结索引和比例缩放都会失败？因为 Looped MoE 的有效深度是 **分段线性** 的：prelude 和 coda 的长度固定，只有 core 随 $R$ 伸缩。抽走哪一段的哪一层，必须按"阶段 + 阶段内偏移"来理解，而不是一个全局层号。

LoopSeer 的做法是无参的：对每个抽取位置 $j$，按当前循环数 $R$ 重新映射

$$
a_j(R) =
\begin{cases}
\delta_j, & \text{prelude}, \\
L_{\text{pre}} + p_j(R) L_{\text{core}} + \delta_j, & \text{core}, \\
L_{\text{pre}} + R L_{\text{core}} + \delta_j, & \text{coda},
\end{cases}
$$

其中 $\delta_j$ 是阶段内的零索引偏移。prelude 和 coda 的偏移保持不变；core 内部的抽取位置则按 $p_j(R) = \min(R{-}1,\, \lfloor \frac{p_{\text{ref}} + 1/2}{R_{\text{ref}}} R \rfloor)$ 重映射到对应的轮次，core 出口固定在最后一轮。这样 $R = R_{\text{ref}}$ 时与上游标定完全一致，纯 core 的循环模型退化为 core 分支，两种草稿器家族（外挂扩散式、内置多 token 头）都不用重训。

### 第二板斧：惰性全局最优优先森林（Lazy Global Best-First Forest）

这是全文最核心、也最巧妙的设计。先给结论：**在固定验证预算 $T$ 下，验证延迟几乎与草稿拓扑无关**。直觉是：共享前缀天然抑制了专家多样性，而路由波动在 $L_{\text{core}} R$ 层上按 $O(1/\sqrt{L_{\text{core}} R})$ 的速率自我平均——循环越深、层数越多，路由越"稳"。既然验证成本被预算一次性锁死，那最大化吞吐就等价于最大化期望接受的 token 数，而这件事可以 **全局地** 做。

每个请求 $b$ 提出一棵候选草稿树 $\mathcal{T}_b$，每个节点 $v$ 带有累积存活分数 $\hat{s}(v)$（从根到 $v$ 的条件草稿概率连乘，沿路径单调不增）。LoopSeer 要选出前缀封闭的子树集合 $\{S_b\}$：

$$
\max_{\{S_b\}} \;\; \sum_{b=1}^{B} \Big(1 + \sum_{v \in S_b \setminus \{r_b\}} \hat{s}(v)\Big)
\quad \text{s.t.} \quad
\sum_{b=1}^{B} |S_b| = T,\quad 1 \le |S_b| \le W_{\max}.
$$

论文给出的 Proposition（前缀封闭代理最优性）保证了：由于条件概率不超过 1，父节点分数必然不小于子节点且深度更浅，所以 **把所有请求的非根节点按 $\hat{s}(v)$ 全局排序、取前 $T{-}B$ 个**（平局按更浅深度、再按确定性请求顺序打破），得到的森林恰好是原问题的最优解，天然前缀封闭；加上公平下限 $m$（每个请求保底 $m$ 个槽位）后只需先给每个请求预留 top $m{-}1$ 个节点再全局填充，最优性不变。当 $\hat{s}(v)$ 等于真实的 target 存活概率时，这就是期望提交 token 数的最大化。

这个设计的聪明之处在于"**解耦**"二字：预算定大小（sizing），分数定归属（allocation）。它让"单请求内的树分支"和"跨请求的槽位转移"不再是二选一，而是同一个全局排序问题的两面。而且得益于路径单调性，用 best-first 的惰性展开只需至多 $T{-}B$ 次扩展，比起逐请求穷举的 $O(B W_{\max})$ 最多省 3.5 倍，且森林完全一致。

### 第三板斧：同步路径验证与无损保证（Pass-Synchronized Verification）

验证阶段，LoopSeer 让所有 $T$ 个森林 token **逐轮同步** 通过 prelude、$R$ 次 core 循环和 coda，全程在静态 CUDA graph 内。为保护 ShortConv 的因果性，每个节点 $v$ 沿其根到节点的祖先链 $\ell(v)$ 收集宽度 $L_c$ 的卷积窗口，根以上的历史直接读已提交的前缀，**跳过所有兄弟节点**；attention 则使用只含路径的 mask 和逻辑深度，接受后原地压缩 KV cache、卷积历史和特征。

Theorem（因果等价性）保证了这一点：在精确算术和逐 token 的确定性 top-$k$ 路由下，任何前缀封闭森林配上路径专用 attention mask、逻辑深度和路径专用 ShortConv 滞后表，在全部 $R$ 轮循环和 coda 中得到的分布与自回归解码 **逐位相同** ——无论 greedy 还是采样接受。随机解码时用 target-draw 遍历直接从 target 分布采样，零 total variation distance，还省掉了全词表重采样。

## 实验设置

作者在 Inkling 2 Mini（$R{=}3$）和 TML-varloop（$R$ 从 2 到 5，外加零样本 6、8 循环）上评测，这是目前唯一公开的变深度组合式 Looped MoE 家族。目标模型 26.4B 参数，单次循环激活 3.4B、每多一轮加 1.0B，结构为 6 层 prelude + 12 层 top-8/128 专家的 MoE core + 6 层交错 attention 与宽度 4 ShortConv 的 coda。两种草稿器：内置 MTP 头（317.9M，**零外部权重**）和外挂 DFlash-2（555.8M）。默认 $d_{\max}{=}7$、$W_{\max}{=}8$、$k_b{=}3$。Benchmark 覆盖 GSM8K、MATH-500、HumanEval、SpecBench（MT-Bench 首轮），全部在 H200 上以解码吞吐（排除 prefill）计。

## 实验结果

### 单请求：预算树全面胜出，且越深越快

| 模型 | R | 草稿器 | AR (tok/s) | 对齐线性 W=8 | 宽树 W=12 | **LoopSeer W=8** | 加速比 |
|---|---|---|---|---|---|---|---|
| Inkling 2 Mini | 3 | MTP | 150.5 | 296.0 | 295.4 | **315.0** | **2.09×** |
| TML-varloop | 3 | MTP | 150.4 | 270.6 | 272.9 | **291.0** | **1.93×** |
| TML-varloop | 5 | MTP | 94.6 | 184.8 | 186.6 | **199.2** | **2.11×** |
| TML-varloop | 3 | DFlash-2 | 150.4 | 325.8 | 322.9 | **332.3** | **2.21×** |
| TML-varloop | 4 | DFlash-2 | 115.9 | 252.4 | 258.4 | **268.2** | **2.31×** |
| TML-varloop | 5 | DFlash-2 | 94.6 | 214.7 | 218.5 | **224.4** | **2.37×** |

（完整 9 组配置中 LoopSeer 均优于对齐线性链 2.0%–7.8%，全部统计显著；这里节选代表性行。）

三个值得注意的现象：

- **为什么加速比随循环深度上升？** 下图左显示每步提交 token 数在 2–5 循环间基本持平，但 8-token 验证的相对成本从 1.47× AR 降到 1.30× AR——更深的循环摊薄了 prelude、coda 和 20 万词表头的固定成本，target 步本身也变长。
- **W=8 是个真峰值**：W=12 的宽树在所有配置上都输给 W=8，说明超过宽度 8 后多加载的专家确实比多接受的 token 更贵——这正是"固定预算"设计的实证依据。离线 Auto-$W^*$ 校准能在 8 条 held-out prompt 上自动找到这个峰。
- **分支系数 $k_b{=}3$ 就够**：target top-3 概率质量在四个域都达 94.5%–97.0%，$k_b{=}3$ 与 $k_b{=}4$ 的吞吐差距在 0.2% 以内。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Budgeted-Forest-Verification-for-Looped-Mixture-of-Experts-Language-Models/figures/fig_main_speedup.png)

> 图解：左图是单请求深度缩放——每步提交 token 数（红线，右轴）基本持平，而 8-token 验证相对 AR 的成本（蓝柱）随循环加深从 1.47× 降到 1.30×，所以加速比随深度爬升。右图是跨深度特征对齐对比——从 2 到 8 循环，阶段对齐（绿）全面碾压冻结索引（红）和比例缩放（橙），叠加草稿树（蓝）后收益进一步放大；比例缩放在 6、8 循环甚至掉到 AR 以下。

**无损性** 也做得很扎实：32 道 MATH-500 最长 2,048 token 的生成上，MTP 2.45×、DFlash-2 3.15× 加速，末端延迟漂移 <3%；564 题打分与 AR 的宏平均差仅 +0.19 分，27 个格子中 26 个置信区间跨零；FP32 因果性审计在全部 140 个节点上做到 100% top-1 精确匹配，平均 logit L1 误差不超过 $5\times 10^{-6}$。

### 批处理：固定预算下的"双重分离"

批处理是 LoopSeer 故事里最漂亮的部分。作者对比四种共享预算 $T$ 的策略：Uniform Linear（等长链）、Uniform Tree（等槽位树）、Global Linear（跨请求移槽的链）、Global Forest（本文，两者兼备）。先看延迟不变性的证据：

| 策略 | 活跃专家 $U(S)$ | 验证 (ms) | tok/step | tok/s |
|---|---|---|---|---|
| Uniform Linear | 60.6 | 15.30 | 19.13 | 1,089.8 |
| Uniform Tree | 60.5 | 15.28 | 19.00 | 1,083.9 |
| Global Linear | 59.9 | 15.36 | 21.07 | 1,183.7 |
| **Global Forest** | 59.7 | 15.35 | **21.45** | **1,201.8** |

（TML-varloop 4 循环 DFlash-2，$B{=}8, T{=}24$；完整 14 个静态设定上四种策略的验证延迟差异仅 0.1%–1.1%。）

> 图解逻辑：验证耗时几乎不动（15.28–15.36 ms），吞吐差异完全由"每步多接受 token"驱动——Global Forest 每步 21.45 token，比 Uniform Linear 多 12%，换来 +10.3% 吞吐。这验证了核心假设：**固定预算下，钱（验证成本）已经花死了，比的就是谁能把钱换成更多接受的 token。**

由此出现一个干净的 **双重分离**：并发适中（$B{=}4$）时单请求余量充足，局部树分支占优（Uniform Tree 领先、Global Linear 落后）；并发高（$B{=}8$）时单请求预算紧张，跨请求转移占优（Global Linear 领先、Uniform Tree 停滞）。**Global Forest 在每个 regime 都咬住赢家，并在两种机制同时生效时超过两者**：

| 模型 | R | 草稿器 | 批&预算 | Uniform Linear | vs. AR | vs. Lin. |
|---|---|---|---|---|---|---|
| TML | 5 | MTP | $B{=}4, T{=}24$ | 550.4 | **1.88×** | **+6.0%** |
| TML | 2 | DFlash-2 | $B{=}8, T{=}24$ | 1,686.3 | **1.55×** | **+9.0%** |
| TML | 4 | DFlash-2 | $B{=}8, T{=}24$ | 1,089.8 | **1.74×** | **+10.3%** |
| TML | 5 | MTP | 动态 $B{=}1..8$ | 380.6 | **1.83×** | **+7.1%** |
| TML | 4 | DFlash-2 | 动态 $B{=}1..8$ | 542.3 | **2.13×** | **+6.0%** |

（节选自 14 个静态设定 + 2 条动态 trace 的完整结果；Global Forest 在 13/14 个静态设定上优于 Uniform Linear，其中 10 个统计显著；两条 18-wave 动态并发 trace 上均领先所有静态启发式。）

动态并发下优势更明显：两条 batch size 在 1–8 间循环的 trace 上，Global Forest 不需要任何负载切换就始终贴着最优静态策略（差距 ≤1.8%），并同时击败两个并列的静态策略。公平性方面，全局分配会把槽位从高熵的 SpecBench/HumanEval 移向数学任务，可能让不确定请求"只剩根节点"；加入 $m{=}2$ 下限后所有域的根节点轮次清零，SpecBench P95 延迟从 13.6 ms 降到 10.6 ms，吞吐仍比 Uniform Linear 高 7.5%。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Budgeted-Forest-Verification-for-Looped-Mixture-of-Experts-Language-Models/figures/fig_batch_scaling.png)

> 图解：左图是 CUDA-graph 批处理服务——四种分配策略在静态 regime 和动态并发下的吞吐对比，Global Forest（红）在每条曲线上都居首或紧贴最优。右图是分域槽位再分配与公平下限——可以看到槽位从 SpecBench/代码移向数学，$m{=}2$（浅红）消除了 SpecBench 的 root-only 轮次。

### 消融：三个设计各顶半边天

- **对齐缺一不可**：$R{=}2$ 时冻结的 $R{=}3$ 索引会把晚期抽取层裁到 coda 出口，DFlash-2 上阶段对齐挽回 2.83 倍；零样本外推到 6、8 循环时比例缩放崩到 AR 以下，而锁定"阶段边界 + 阶段内偏移"的双约束把 2 倍以上加速一路保持到 8 循环。
- **路径专用卷积窗口是真刚需**：在 200 条 prompt 的 1,142 个分叉节点上，平铺缓冲把 BF16 top-1 一致性拉到 88.5%–91.9%；路径专用 gather 把 logit L1 误差降低 4.7–6.5 倍、一致性提到 97.7%–98.9%，FP32 下 100% 精确。
- **固定预算胜过置信度剪枝**：相对调优过的动态阈值剪枝，固定预算 $W{=}8$ 在四个配置上领先 6.6%–21.6%。作者的解释是稀疏循环模型上动态阈值的安全边际太薄：严了砍断链、松了冲破专家拐点，变长还要 graph 分桶，固定预算三个坑全避开。

### 与 2DSD 的同机对比

在 200 条 prompt 上与同期工作 2DSD 背靠背对比（各跑自己的同进程 AR 基线控制时钟漂移）：3 循环 DFlash-2 下 LoopSeer 350.2 vs 2DSD 344.1 tok/s；5 循环下 2DSD 靠深度轴交叠领先（253.2 vs 226.4 tok/s）。两者是互补 trade-off——2DSD 的公开版只做 $B{=}1$ 且用浅层筛选换交叠，LoopSeer 则支持 $B \ge 1$ 批处理和零外部权重的内置草稿，且只跑全深度验证保证无损。

## 局限与展望

作者很坦诚地交代了边界：评测只覆盖当前唯一公开变深度 Looped MoE 家族的 Inkling 2 Mini / TML-varloop，单 H200、最多 8 并发；迁移到纯 core 循环架构、线性递归混合体以及 vLLM/SGLang 这类连续 prefill-decode 引擎是自然的后续工程。和所有 MoE 投机验证器一样，当活跃专家逼近全库饱和时收益会收敛——独立均匀 top-8 路由下预算 48 就到 95.5% 激活，但兄弟前缀共享把 $T{=}24$ 时的激活数压到 57–61 个（对比均匀路由的 100.8），大幅推迟了这个极限。

## 总结

- **问题**：Looped MoE 解码被专家内存带宽卡死，传统投机解码遇到带宽、错位、卷积污染三重障碍。
- **洞察**：固定验证预算下延迟对草稿拓扑近似不变，因此预算定大小、分数定归属的全局分配是严格最优的。
- **方法**：阶段对齐特征抽取（免重训跨循环数）+ 惰性全局最优优先森林（单接口统一分支与再分配）+ 同步路径验证（路径专用 ShortConv 窗口，零分布偏移）。
- **结果**：单请求最高 2.37×（外挂）/ 2.11×（零外部权重），批处理最高 2.22×、峰值 1837 tok/s，FP32 审计 100% 精确匹配。
- **意义**：为循环稀疏模型的实用化投机服务提供了第一个免训练、无损、同时覆盖单请求与批处理的完整框架。

> 本文参考自 [LoopSeer: Budgeted Forest Verification for Looped Mixture-of-Experts Language Models](http://arxiv.org/abs/2612.10513v1)