# CurveK：用验证反馈估计吞吐曲线，动态选最优草稿长度

投机解码（Speculative Decoding）是加速 LLM 推理的主流手段，但在批量（batched）服务场景下，整个 batch 共享一个草稿长度 $k$，选短了浪费并行算力，选长了白白浪费草稿计算——而且不同 workload 混在一起时，最优 $k$ 还会随 batch 组成实时漂移。这篇来自阿里与中科院等机构的工作指出：现有在线调长方法用的标量信号（bandit 臂奖励、草稿侧置信度、整体接受率）本质上太"粗"，无法区分"逐位置接受概率"不同的 batch。CurveK 的核心思路极其朴素：**直接用验证器每步已经返回的"连续接受深度"，为每个请求维护一个滑动平均的深度估计，拼出整条吞吐曲线，然后选曲线的峰值**。不需要额外训练，不需要改动验证过程，只需要几十微秒的算术开销。在 vLLM 上对 8B 和 70B 模型的实测中，CurveK 在全部 6 组 8B 对比中平均吞吐领先 OTF 和 TurboSpec 8.5% 和 9.9%，并且在 12 req/s 高负载下把 Tight SLO 达标率做到 61.7%，比第二名高出 8 个百分点。

## 背景：草稿长度 $k$ 为什么这么难选

投机解码的流程大家都很熟悉：轻量草稿模型（drafter）一口气生成 $k$ 个未来 token，强目标模型（target）一次前向就把这 $k$ 个 token 全部并行验证，接受最长的连续前缀。$k$ 的选择是一个典型的权衡：

- $k$ 太短：并行验证的算力用不满，加速比上不去；
- $k$ 太长：后面的 token 大概率被拒绝，草稿计算纯浪费。

单请求场景下这个问题相对好办，但**实际服务是批量化的**：数学推理、代码生成、开放对话、指令遵循等请求混在同一个 batch 里，各请求的接受行为差异巨大，而且 batch 组成一直在变。论文先用实测数据说明了问题的严重性：

![Figure 1: 不同服务设置下实测的最优固定草稿长度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CurveK-Throughput-Curve-Estimation-for-Batched-Speculative-Decoding/figures/fig1_curve_story.png)

> 图解：这张图给出论文的动机——作者对多个 workload、batch size、解码方式做了完整的固定长度扫描，发现不同服务设置下的"最优固定 $k$"（$k^\star$）会到处漂移。也就是说，不存在一个一劳永逸的固定草稿长度，动态调整是刚需。

作者在完整吞吐扫描中进一步量化了"选错长度"的代价：**最差的固定 $k$ 相对该设置下最优固定 $k$，吞吐中位数下降约 17.7%（greedy）/ 18.5%（sampling）**；即使是全局最优的那个固定长度，个别设置下也会损失 6.9%~9.3%。

现有自适应方法大致三条路线：

- **Bandit 类**（BanditSpec、Nightjar）：把候选长度当作 bandit 的臂，用执行后的奖励/损失在线更新；
- **草稿侧统计类**（DISCO、AdaEDL、AdaSpec 等）：用草稿模型的置信度或熵来预测接受情况；
- **接受率估计类**（TurboSpec、OTF）：用最近的验证结果估计一个标量接受率，代入成本模型选长度。

这些都实现了在线调整，但都逃不开一个共同局限——它们维护的都是某种"标量摘要"。这就引出本文的核心问题：**在线方法到底应该估计什么，才能选出下一个草稿长度？**

## 核心洞察：逐位置接受概率序列才是"充分统计量"

### 从单请求到批量吞吐曲线

先建立成本模型。把一次 target 验证的代价归一化为 1，每个草稿 token 的代价为 $c_r$（$c_r = c_{\text{draft}}/c_{\text{verify}}$，实测标定一次、推理期间固定），则长度为 $k$ 的投机步归一化成本为 $1 + kc_r$。

设请求被接受的连续深度为随机变量 $Z$，选长度 $k$ 时实际接受 $\min(Z, k)$ 个 token，加上验证附赠的"下一个 token"，单请求的归一化吞吐为：

$$
R_{\text{single}}(k) = \frac{1 + \mathbb{E}[\min(Z, k)]}{1 + c_r k}, \qquad k \in \{0, 1, \ldots, K\}
$$

关键一步是把视角切换到 batch。设 batch 内有 $B$ 个请求，第 $i$ 个请求的接受深度为 $Z_i$，定义**逐位置接受概率** $p_j$ 为"batch 内一个请求的前 $j$ 个草稿 token 全部被接受"的平均概率：

$$
p_j := \frac{1}{B} \sum_{i=1}^{B} \mathbb{P}(Z_i \ge j)
$$

由非负整值随机变量的尾和公式（tail-sum formula），batch 平均接受深度恰好是 $p_j$ 的累加：

$$
L(k) = \frac{1}{B}\sum_{i=1}^{B}\mathbb{E}[\min(Z_i, k)] = \sum_{j=1}^{k} p_j
$$

于是批量吞吐曲线定义如下：

**定义（批量吞吐曲线）**：给定接受概率序列 $(p_1, \ldots, p_K)$ 和相对草稿成本 $c_r$，吞吐曲线为

$$
R(k) := \frac{1 + L(k)}{1 + k c_r}
$$

$R(0) = 1$ 对应普通解码。在此目标下，batch 的最优共享草稿长度就是这条曲线的峰值。

![Figure 2: 接受概率序列如何诱导出吞吐曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CurveK-Throughput-Curve-Estimation-for-Batched-Speculative-Decoding/figures/fig_curve_definition.png)

> 图解：(A) 三个 workload 实测的逐位置接受概率 $p_j$ 随草稿位置衰减的形状各不相同；(B) 把 $p_j$ 累加得到 $L(k)$，再除以成本 $1+kc_r$ 得到吞吐曲线 $R(k)$，峰值即 $k^*$；(C) 最能说明问题的一格：两条接受序列的第一个位置接受率 $p_1$ 完全相同，但因为后续位置的概率不同，吞吐曲线的峰值出现在完全不同的 $k$ 上。

这条曲线还有一个很好的结构性质，作者给出了严格证明：

**命题（$R(k)$ 的单峰性）**：在该成本模型下，$R(k)$ 先升到一个单一峰值区域再下降，最右的最大化点为

$$
k^* = \max\bigl(\{0\} \cup \{k \in [K] : p_k \ge c_r R(k-1)\}\bigr)
$$

直观地说，相邻两点的差满足 $R(k) - R(k-1) = \bigl(p_k - c_r R(k-1)\bigr)/(1+kc_r)$：只要第 $k$ 位的边际接受概率 $p_k$ 还高于"成本阈值" $c_r R(k-1)$，曲线就还在上升。单峰意味着搜索峰值既便宜又稳定。

### 标量摘要的根本缺陷：碰撞

接下来是全文最关键的理论结果。作者证明：

**命题（标量接受摘要的局限）**：一般而言，无论只用首位接受概率 $p_1$ 还是只用平均接受深度 $L(K)$，都无法唯一确定使吞吐最大的草稿长度。因此只依赖这类标量摘要的控制器，不可能总是选出最优草稿长度。

附录里给出了具体构造（$K=7$，$c_r=0.08$）：

- **$p_1$ 碰撞**：序列 $(a, 0, \ldots, 0)$（前载型）与 $(a, a, \ldots, a)$（尾持续型）有相同的首位接受率 $p_1 = a$，但前者的峰值在 $k=1$，后者的峰值在 $k=K=7$。两种 batch 各占一半时，任何只看 $p_1$ 的控制器至少承受 10.0% 的相对吞吐差距（在 $a \approx 0.174$ 处这个差距可达 13.3%）；
- **平均深度碰撞**：构造两个平均接受深度 $L(K)$ 相同、但最优长度分别为 $k=2$ 和 $k=7$ 的序列，只看 $L(K)$ 的控制器同样有至少 9.9% 的吞吐差距。

一句话总结：**标量信号会"碰撞"——不同的逐位置接受模式在标量摘要下不可区分，但它们对应的最优长度截然不同**。这就是为什么 TurboSpec、OTF 这类基于标量接受率的方法存在天花板。

> 博主点评：这个命题看似平淡，其实是全文的分水岭。它把"用什么信号调 $k$"从一个工程偏好问题，变成了一个有理论依据的设计判据：信号必须保留逐位置信息。CurveK 后续所有的设计——per-request 深度状态、EWMA、continuation 更新——都是在"用最低成本保住逐位置信息"这条主线上做文章。

## CurveK 方法：用验证器"顺手"返回的深度拼出整条曲线

### 接受深度的在线估计

到这里逻辑已经很顺：如果曲线已知，选 $\arg\max_k R(k)$ 就行。剩下的唯一问题是：**当前 batch 的 $p_1, \ldots, p_K$ 在线时拿不到，怎么估计？**

CurveK 的答案非常"抠门"：不做任何额外的模型调用，只复用验证器每一步已经返回的信息。每个验证步结束后，系统本来就知道每个请求连续接受了多少个草稿 token。设第 $t$ 步用的草稿长度为 $k_{t-1}$，请求 $i$ 观测到的接受深度为：

$$
Y_{t,i} = \min(k_{t-1}, Z_{t,i})
$$

注意这个观测是**右删失（right-censored）**的：验证只能确认所提议前缀内的接受情况。特别地，当全部 $k_{t-1}$ 个 token 都被接受且 $k_{t-1} < K$ 时，观测并不能告诉我们"如果继续草拟会不会还被接受"。CurveK 用一个简单的一步延续更新（one-step continuation update）来处理：

$$
\widetilde{Y}_{t,i} =
\begin{cases}
k_{t-1} + 1, & \text{当 } 0 < k_{t-1} < K \text{ 且全部接受} \\
Y_{t,i}, & \text{否则}
\end{cases}
$$

接受深度在步与步之间会波动，所以对每个请求用 EWMA（指数滑动平均）做平滑。新请求的首个观测直接初始化，之后按 $\beta \in (0,1]$ 更新：

$$
\widehat{Z}_{t,i} = \mu_i^{(t)} = (1 - \beta)\,\mu_i^{(t-1)} + \beta\,\widetilde{Y}_{t,i}
$$

$\beta$ 越大跟踪越快、越小越平滑，实验默认 $\beta = 0.5$。冷启动阶段（batch 内还没有任何请求有验证反馈）回退到默认长度 $k_{\text{default}} = 7$。

有了每个请求的平滑深度估计 $\widehat{Z}_{t,i}$，逐位置接受概率的估计就是 $B$ 个请求上的平均：

$$
\widehat{p}_{t,j} = \frac{1}{B}\sum_{i=1}^{B}\bigl[\min(j, \widehat{Z}_{t,i}) - \min(j-1, \widehat{Z}_{t,i})\bigr]
$$

对位置求和（伸缩相消）即得估计的接受 token 数：

$$
\widehat{L}_t(k) = \sum_{j=1}^{k} \widehat{p}_{t,j} = \frac{1}{B}\sum_{i=1}^{B} \min(k, \widehat{Z}_{t,i})
$$

这里有一个容易忽略但很重要的细节：**先对每个请求做截断 $\min(k, \widehat{Z}_{t,i})$，再对 batch 求平均**（request-level aggregation），而不是先平均深度再截断。后者正是被理论分析（Jensen gap）和消融实验双重否定的 MeanDepth-K 变体，后面会看到它慢了 6.8%。

### 选择下一个草稿长度

有了 $\widehat{L}_t(k)$，代入成本模型即得估计的吞吐曲线并取峰值：

$$
\widehat{R}_t(k) := \frac{1 + \widehat{L}_t(k)}{1 + k c_r}, \qquad \widehat{k}_t = \arg\max_{k \in \{0, 1, \ldots, K\}} \widehat{R}_t(k)
$$

$k = 0$ 表示退回普通解码。$c_r$ 按服务配置标定一次后固定；当大 batch 下验证时间随 $k$ 显著增长时，实现也支持直接换成实测的逐长度成本表 $C(k)$。

### 实现开销与工程细节

CurveK 的全部计算是对存储的深度估计做一些算术：评估所有候选长度只需 $O(BK)$ 次操作，存储 $O(B)$。实测决策开销：$B=128$ 时一次长度决策约 $76\,\mu s$，$B=32$ 时约 $53.7\,\mu s$——**仅为 30 ms 解码步的约 0.18%**（标量基线约 2~8 μs，但换来的是前述标量碰撞缺陷）。

两个工程细节值得一提：

- **请求状态随生命周期管理**：每个活跃请求存一个深度估计，请求完成或中止即删除，因此 $O(|\mathcal{B}_t|)$ 的状态能自然跟随负载变化，无需重置历史；
- **探针机制（probe）**：如果曲线连续 10 次推荐 $k=0$（即普通解码），控制器会强制起草 1 个 token 来刷新接受观测，避免"永远拿不到反馈"的死锁。

### 理论：估计误差如何影响选择

CurveK 不追求"估计准"，它追求"选得对"。作者把所选长度的吞吐损失分解为三项（以概率至少 $1-\delta$ 成立）：

$$
R_t(k_t^*) - R_t(\widehat{k}_t) \le 2\Bigl(\underbrace{\varepsilon_t(\delta)}_{\text{有限样本误差}} + \underbrace{J_t}_{\text{Jensen 间隙}} + \underbrace{\Omega_t}_{\text{在线失配}}\Bigr)
$$

- **有限样本误差 $\varepsilon_t$**：batch 内请求数有限带来的曲线波动。子 batch 实验显示它收敛很快：GSM8K 上曲线最大偏差随请求数从 8 增到 48，从 0.214 降到 0.047；
- **Jensen 间隙 $J_t$**：对请求平均深度做截断 vs 对截断后的深度做平均之间的偏差，精确形式为 $\frac{1}{2}\bigl(\mathbb{E}|X - k| - |m - k|\bigr)$。CurveK 的 request-level 截断正是为消除其中的跨请求部分；
- **在线失配 $\Omega_t$**：平滑滞后、删失反馈、请求进出带来的残余偏差。实测下一步接受深度预测 MAE 仅 0.312~0.404 个 token。

> 博主点评：这个分解揭示了一个很实用的性质——**决策稳定性**。当最优长度有明显优势时，中等程度的估计误差不改变 argmax 的结果；当几个长度吞吐接近时，选哪个损失都小。也就是说，CurveK 不需要曲线估得准，只需要"峰值附近不翻车"。实验部分会看到，这个性质在 oracle 评估中被直接验证：所选长度平均保留 94.7%~98.1% 的 oracle 最优吞吐。

## 实验：跨模型、跨负载、跨硬件的吞吐验证

### 实验设置

作者在 vLLM V1 中实现了 CurveK，所有方法共用同一条批量服务路径，只有草稿长度规则不同，且**所有控制器共享同一个 profiled 成本模型 $1 + kc_r$**（8B 在 A100 上 $c_r = 0.08$），保证差异只来自"如何估计接受情况"。评估矩阵相当豪华：LLaMA-3.1-8B / Qwen3-8B / LLaMA-3.3-70B（TP=4，A100 与 H20），EAGLE-3 与 Medusa drafter，greedy（$T=0$）与采样（$T=1.0$），batch size 4~128，$K$ 最高到 12，负载覆盖 GSM8K、HumanEval、SpecBench-Mix、AlpacaEval、LMSYS-Chat-1M 和一个六类请求混合的 serving trace。基线包括 vanilla、固定 $k$、BanditSpec、TurboSpec、OTF、Nightjar，全部在混合 trace 上调好参后固定。

### 主对比：6 组 8B 设置全胜

| 模型 | Workload | Vanilla | Standard SD | OTF | TurboSpec | BanditSpec | Nightjar | CurveK |
|---|---|---|---|---|---|---|---|---|
| LLaMA-3.1-8B | GSM8K | 1959.8 | 2471.9 | 2562.3 | 2573.1 | 2431.2 | 1970.9 | **2821.5** |
| LLaMA-3.1-8B | HumanEval | 1688.5 | 2416.2 | 2425.6 | 2385.5 | 2251.4 | 1814.7 | **2656.0** |
| LLaMA-3.1-8B | SpecMix | 1732.3 | 2060.1 | 2194.1 | 2124.5 | 2066.5 | 1989.4 | **2275.1** |
| Qwen3-8B | GSM8K | 2048.2 | 2061.0 | 2745.2 | 2743.7 | 2882.9 | 3071.0 | **3107.5** |
| Qwen3-8B | HumanEval | 1892.1 | 1752.4 | 2493.6 | 2416.4 | 2475.7 | 2513.6 | **2672.0** |
| Qwen3-8B | SpecMix | 1911.3 | 1723.9 | 2429.1 | 2424.1 | 2501.1 | 2418.4 | **2600.8** |

> 表注：LLaMA-3.1-8B / Qwen3-8B + EAGLE-3，A100，$T=0$，$B=32$，$K=7$，三次种子均值（tok/s）。CurveK 在全部 6 组设置中取得最高平均吞吐，相对 OTF、TurboSpec 平均分别领先 8.5% 和 9.9%。

70B 规模上（LLaMA-3.3-70B + EAGLE-3，$B=32$，TP=4），CurveK 在 A100 和 H20 两块硬件的全部三组 workload 上同样领先，例如 H20 上 GSM8K 达到 1526.5 tok/s，高于 OTF 的 1372.4。

![Figure 3: 不同 batch size 下的动态 $k$ 扩展性](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CurveK-Throughput-Curve-Estimation-for-Batched-Speculative-Decoding/figures/fig_dynamic_baseline_strip.png)

> 图解：LLaMA-3.1-8B 上吞吐随 batch size 变化的情况，每个子图一个 workload，"Avg." 为三个负载平均。CurveK（最高的一组线）在从 $B=4$ 到 $B=128$ 的整个范围内都保持竞争力——batch 越大，标量方法丢失的逐位置信息越多，CurveK 的相对优势也越稳。

另外两组值得一提的结果：

- 在 21 组单负载设置 × 两种解码模式（共 42 组）中，CurveK 相对"事后扫描才知道的最优固定长度"平均只差 +0.41%（greedy，21 组中 14 组反超）/ -0.76%（sampling，15 组中 8 组反超）——**即不做任何离线扫描，就逼近了每种设置各自的最优固定长度**；而相对"全局最好的单一固定长度"，CurveK 平均提升 2.37%（greedy）/ 1.97%（sampling）；
- 换用 Medusa drafter 后，CurveK 在单负载采样和混合到达两种面板上仍取得动态方法中最高的平均吞吐，说明机制不绑定特定 drafter 架构。

### 混合负载 trace：batch 组成变了，$k$ 跟着变

单负载评测中请求族是固定的，但真实服务里数学、代码、对话、摘要、RAG 请求会混在同一条流里。作者构造了一条 4080 个 prompt 的混合 trace（数学 20.9%、代码 20.9%、对话 19.5%、摘要 14.6%、RAG 12.2%、指令遵循 11.9%），按连续的负载相位组织：

| Batch size | Vanilla | Standard SD | OTF | TurboSpec | BanditSpec | Nightjar | CurveK |
|---|---|---|---|---|---|---|---|
| 16 | 1100.57 | 1452.98 | 1481.36 | **1508.05** | 1323.87 | 1337.46 | 1501.66 |
| 32 | 1820.57 | 2098.34 | 2231.58 | 2185.65 | 1994.00 | 2170.43 | **2336.40** |
| 64 | 2569.37 | 2713.00 | 2876.12 | 2790.58 | 2709.13 | 2006.01 | **3027.86** |
| 128 | **3246.23** | 2911.19 | 3156.26 | 3202.44 | 3025.38 | 3151.06 | **3360.04** |

> 表注：混合负载 trace，LLaMA-3.1-8B + EAGLE-3，A100，greedy，$K=7$，三次种子均值（tok/s）。CurveK 在 $B=32, 64, 128$ 上领先所有动态基线；仅 $B=16$ 时 TurboSpec 均值略高。$B=128$ 时即使最强的 vanilla 也被 CurveK 反超。

更有意思的是对"为什么有效"的直接观察：

![Figure 4: 混合 trace 各相位上的长度选择行为](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CurveK-Throughput-Curve-Estimation-for-Batched-Speculative-Decoding/figures/fig_mixed_phase_boundary.png)

> 图解：(A) CurveK 在混合 trace 上逐步选择的草稿长度（滚动平均），并以最优固定长度 $k=3$ 为参照，同图对比 TurboSpec 和 OTF 的轨迹；(B) 验证器返回的接受深度滚动曲线；(C) 各相位上 CurveK 所选长度均值 vs 接受深度均值的散点。可以看到 CurveK 在数学/代码相位（接受深）自动拉长草稿，在对话/长上下文相位（接受浅）自动缩短，与验证器反馈的接受深度高度同步——相位标签是事后标注的，控制器本身并不知道当前是什么 workload。

### 在线到达率与 SLO：高负载下差距拉开

控制并发还不够，真实服务面对的是随机到达。作者在 3~14 req/s 共九档到达率下回放混合 trace，并设定 Tight SLO（TTFT ≤ 1s 且 TPOT ≤ $2t_0 \approx 22.8$ ms）和 Loose SLO（TTFT ≤ 2s 且 TPOT ≤ $4t_0$）两档延迟约束：

| 指标 | SLO | Vanilla | Fixed $k{=}5$ | OTF | TurboSpec | BanditSpec | Nightjar | CurveK |
|---|---|---|---|---|---|---|---|---|
| 达标率 ≥90% 的最高到达率 | Tight | 7.5 | 7.5 | 9 | 9 | **10** | 9 | **10** |
| 达标率 ≥90% 的最高到达率 | Loose | **12** | 10 | 11 | 11 | 11 | 11 | **12** |
| 12 req/s 达标率 (%) | Tight | 27.5 | 17.5 | 53.7 | 48.9 | 32.6 | 18.6 | **61.7** |
| 12 req/s 达标率 (%) | Loose | **92.2** | 47.8 | 89.3 | 86.3 | 76.8 | 64.9 | 91.4 |

> 表注：混合 trace 随机到达，单 A100，最多 128 并发，CurveK 全程使用默认控制器设置。Tight SLO 下 CurveK 可持续到 10 req/s（与 BanditSpec 并列），12 req/s 时以 61.7% 达标率领先第二名 OTF 约 8 个百分点；Loose SLO 下与 vanilla 并列最高（12 req/s），超过全部四个自适应基线（11 req/s）。随着负载升高，各方法的差距明显拉大，CurveK 的高负载鲁棒性来自它每步都从当前活跃请求集合重算曲线，天然跟随负载变化。

## 消融与机制证据：每个设计选择都被验证过

### 吞吐打分 vs 直接选深度，以及三种接受信号的对决

下表在 LLaMA/Qwen 8B × 三个负载、$B=32$、greedy 下，把"用什么信号估计接受"单独拆出来对比（成本模型和选择规则全部固定）：

| 设置 | DirectDepth | Confidence | MeanDepth-K | History seq. | w/o continuation | CurveK |
|---|---|---|---|---|---|---|
| L-GSM8K | 2627.2 | 2445.7 | 2674.2 | 2478.1 | 2573.6 | **2821.5** |
| L-HumanEval | 2416.6 | 2118.1 | 2483.8 | 2378.0 | 2403.9 | **2656.0** |
| L-SpecMix | 2109.3 | 1964.0 | 2139.1 | 2075.0 | 2080.2 | **2275.1** |
| Q-GSM8K | 2836.6 | 2735.5 | 2820.3 | 2679.8 | 2839.2 | **3107.5** |
| Q-HumanEval | 2538.0 | 2345.3 | 2521.1 | 2380.1 | 2427.3 | **2672.0** |
| Q-SpecMix | 2430.4 | 2347.3 | 2456.4 | 2341.0 | 2379.9 | **2600.8** |
| 平均 | 2539.6 | 2326.0 | 2515.8 | 2388.7 | 2450.7 | **2688.8** |

> 表注：mean tok/s。(a) 组对比长度选择信号：DirectDepth 与 CurveK 共享深度更新但直接按平均深度选长度；Confidence 复现 AdaSpec 的草稿置信度乘积估计；MeanDepth-K 用同样的验证反馈但"先平均后截断"。(b) 组对比估计器形式。CurveK 列两组共享。

三组对比各自支撑一个论点：

- **吞吐曲线打分 > 直接选深度**：CurveK 在全部 8 组对比中胜过 DirectDepth，说明"估计曲线再取峰值"确实比"看平均深度拍一个长度"更好；
- **验证器反馈 > 草稿置信度**：CurveK 平均领先 Confidence 变体 15.8%。这与前面的标量碰撞理论呼应——草稿侧置信度是 draft 自己的"自信程度"，并不等于 target 的实际接受概率；
- **先截断后平均 > 先平均后截断**：CurveK 平均领先 MeanDepth-K 6.8%。这正对应理论中的 Jensen gap：batch 内不同请求的接受深度差异很大，先把深度平均成一个标量再截断，会丢掉"短请求在长度 $k$ 处已经饱和"的信息；
- **标量 EWMA + 延续更新是正确取舍**：换成逐位置历史（History seq.）反而平均慢 12.4%，去掉一步延续更新平均慢 9.7%，逐请求删失几何模型也慢 11.3%。

> 博主点评：这组消融的说服力在于"控制了变量"——所有变体共享同一成本模型、同一候选集、同一 argmax 规则，差异只在估计器。这基本排除了"CurveK 赢在某个工程 trick"的解释，指向的正是论文的核心主张：逐请求、逐位置的接受信息（且按请求截断）就是正确的选择信号。

### 下一步预测与平滑系数

CurveK 在选择长度之前，会用历史反馈预测"这一步平均能接受多少个 token"。与随后真实观测对比，MAE 在四个负载上都低于"先平均 batch 深度再截断"的对照：

![Figure 5: 下一步接受深度的平均绝对误差（越低越好）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CurveK-Throughput-Curve-Estimation-for-Batched-Speculative-Decoding/figures/next_step_mae_main.png)

> 图解：LLaMA-3.3-70B + EAGLE-3，$B=32$，greedy。四个 workload 上 CurveK 的预测 MAE（0.312~0.404 token）均低于 batch-mean 对照，相关系数 0.30~0.42。说明"过去验证反馈对下一步接受有真实预测力"，这是整个在线机制成立的实证前提。

平滑系数 $\beta$ 的敏感性实验（6 组设置 × $\beta \in \{0.1, \ldots, 0.9\}$）显示：最优 $\beta$ 因设置而异（0.3~0.7 都有），但默认值 $\beta = 0.5$ 在所有设置下都有竞争力，鲁棒性足够。

### Oracle 评估：选的长度到底有多接近最优

预测准不代表选得对，作者最后直接评估决策质量：每步先用 CurveK 根据之前反馈记录推荐长度，然后强制验证完整 $K=7$ 的草稿，由此得到所有候选长度在该步的真实吞吐曲线，比较 CurveK 所选长度与 oracle 最优长度的吞吐比。

![Figure 6: CurveK 长度决策保留的 oracle 最优吞吐比例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CurveK-Throughput-Curve-Estimation-for-Batched-Speculative-Decoding/figures/fig_verifier_curve_evidence.png)

> 图解：LLaMA-3.1-8B + EAGLE-3，greedy，$K=7$。柱状图给出 3 个 workload × 4 个 batch size 下"oracle 相对吞吐损失"（$1 - R_{\text{oracle}}(k_{\text{CurveK}}) / \max_k R_{\text{oracle}}(k)$）。跨全部 12 组设置，CurveK 所选长度平均保留 94.7%~98.1% 的 oracle 最优吞吐；估计的逐位置接受序列与 oracle 序列的相关系数稳定在 0.95 以上。

还有两个更苛刻的切片：

- **峰值差距大的步**：把"最优与次优长度吞吐差距 ≥ 2%"的步单独看（占 23.6% 的步），CurveK 保留 93.74%，而只用 $p_1$ 构造几何曲线的标量规则只有 92.50%——峰值差距越大、选错代价越高时，逐位置信息的优势越明显；
- **最优长度发生变化的步**：保留率 96.21%，仅略低于最优长度不变时的 97.68%，说明 EWMA 的跟踪滞后代价很小。

附录中的配对删失回放进一步确认：即使严格只用 CurveK 自己选的长度所产生的删失反馈来更新（不许偷看完整验证），保留率仍有 93.9%~96.7%，与全反馈版本只差 0.3~0.9 个百分点——一步延续更新让控制器仅凭"短草稿被全部接受"就能逐步把估计推向更长的草稿。

## 总结与展望

- **问题定位**：批量投机解码中，共享草稿长度 $k$ 的最优值随 batch 组成漂移，而现有在线方法依赖的标量信号（臂奖励、置信度、接受率）在理论上无法区分逐位置接受模式不同的 batch——作者用"碰撞"构造给出了至少 9.8% 的不可避免吞吐差距。
- **核心方法**：CurveK 复用验证器每步已返回的接受深度，为每个请求维护一个带一步延续更新的 EWMA 深度状态，逐请求截断后聚合出吞吐曲线 $\widehat{R}(k) = (1+\widehat{L}(k))/(1+kc_r)$，取峰值作为下一步草稿长度；免训练、免改验证流程、决策开销约 50~76 μs。
- **理论性质**：$R(k)$ 单峰保证峰值搜索良定义；误差分解（有限样本 + Jensen gap + 在线失配）解释了为什么"估计不必准、峰值附近不翻车即可"。
- **实证强度**：8B/70B、A100/H20、EAGLE-3/Medusa、greedy/采样、42 组设置中全面领先或逼平事后最优固定长度；混合 trace 上 $k$ 随负载相位自适应伸缩；12 req/s 高负载下 Tight SLO 达标率 61.7%，领先第二名 8 个百分点；oracle 评估显示决策保留 94.7%~98.1% 的最优吞吐。
- **值得借鉴的消融设计**：DirectDepth / Confidence / MeanDepth-K 三个对照分别隔离了"打分方式、信号来源、聚合顺序"三个变量，与理论分析一一对应。

一句话展望：CurveK 目前选择 batch 共享的草稿长度，未来自然的延伸是把吞吐曲线推广到逐请求长度选择，或给曲线加不确定性估计（如置信下界）以在信号模糊时更保守——这些都指向更细粒度、更稳健的投机解码调度。

> 本文参考自 [CurveK: Throughput-Curve Estimation for Batched Speculative Decoding](http://arxiv.org/abs/2612.05252v1)