# SpecPilot：让 Agent 自动发现投机解码的提速算法

投机解码（Speculative Decoding）已经是加速 LLM 推理的标配，但官方发布的系统（论文里叫 **stock**）远没榨干它的潜力。这篇文章提出的 **SpecPilot** 让 LLM Agent 自主地为“每一个部署”发现提速算法：用成本模型定位瓶颈，让多个 Agent 并行探索，用一套叫 Token Forcing 的机制防止 Agent“作弊”，最后把验证过的优化沉淀成结构化记忆跨部署复用。最硬的结果数字：在单请求场景下，它把 stock 相对自回归解码（AR）的 4.46 倍加速直接拉到 **10.87 倍**，且**不需要任何训练、不损失任何输出质量**；批量请求场景也从 1.94 倍提到 3.93 倍。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecPilot-Autonomous-Algorithm-Discovery-and-Systems-Optimization-for-Speculative-Decoding/figures/fig1_speedup_wide.png)

> 图解：单请求场景下，SpecPilot 相对 AR 解码的加速比在五种设置下都超过 stock 的两倍。横轴是不同目标模型、Drafter 与 GPU 平台的组合，纵轴是加速倍数。最右侧 RTX PRO 6000 上 Qwen3.8-27B 达到 10.87 倍，对应实测 272 tokens/s，而 AR 只有 26.9 tokens/s。

## 为什么 stock 系统离天花板这么远

先快速过一遍背景。投机解码里，一个轻量的 **Drafter** 先猜出未来若干个 token，目标模型（Target）再用一次前向验证这些猜测，猜对了就能一步吐出多个 token。并行 Drafter（如 DFlash2、DSpark）更激进，一次前向就能草拟 8 或 16 个位置的候选。

问题出在三点：

- **单请求时**：瓶颈是读取目标模型的权重，验证额外 token 几乎免费，但 stock 只验证一条贪心链，白白扔掉 Drafter 在每个位置给出的 top-16 候选。
- **批量请求时**：每个请求都要算自己的 Attention 和循环状态，权重读取不再占主导，stock 的加速比几乎腰斩。
- **无通用解**：什么优化有效取决于部署——serving 模式、Drafter、目标模型、GPU 平台。同一个机制可能单请求提速、批量请求反而变慢（例如低精度预检在批量场景慢 13%）。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecPilot-Autonomous-Algorithm-Discovery-and-Systems-Optimization-for-Speculative-Decoding/figures/fig_motiv.png)

> 图解：(a) 单请求一步的耗时拆解。即便按 H100 峰值带宽 3.35 TB/s 估算，读取权重也要占整个 step 字节量的 92%，实测第一轮优化后占 80%。换句话说，验证行数加倍的代价极小，而 stock 没有利用。(b) 批量增大后 stock 相对 AR 的加速比从 3.4 倍掉到 1.89 倍（FP8 Qwen3.8-27B），Qwen3.5-4B 从 3.73 倍掉到 1.49 倍。(c) 一个无损系统和一个注入了 logit bias 的“故障”系统，任务精度变化区间都包含 0——**任务精度根本分不出谁是对的**，这给自动优化埋下了一个陷阱。

## SpecPilot：一个“天花板引导”的 Agent 闭环

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecPilot-Autonomous-Algorithm-Discovery-and-Systems-Optimization-for-Speculative-Decoding/figures/fig_agent.png)

> 图解：SpecPilot 一轮循环的完整流程。**0** 成本模型测量当前系统与天顶板（ceiling）的差距；**1** 多个方向并行探索，每个方向独占一张 GPU；**2** 把验证通过的改动堆叠进当前最优系统；**3** 专门的 kernel 子 Agent 把离字节地板最远的算子调优；**4** 用未见过的请求做密封终测（Sealed Final），并对每个输出 token 跑 Token Forcing 对比 stock。每轮结束后，机制被蒸馏成记忆条目，带入后续轮次和新部署。

整套系统把“改代码的 Agent”和“测量性能的 Controller”严格分开。Agent 是 Claude Opus 5.5（跑在 Claude Code 里），它们只能调用 Controller 的计时脚本，不能篡改它。一轮包含五个阶段：

1. **Phase 0 定位**：成本模型算出当前系统离天花板差在哪。
2. **Phase 1 探索**：master agent 按最大差距开方向，每个方向一个 sub-agent，先用最便宜的方式（如离线回放、微基准）验证 headroom 是否 ≥3%，不划算就直接关方向。
3. **Phase 2 集成**：很多 patch 单独看增益不到晋升线，但叠起来有效，集成 Agent 负责堆叠计时。
4. **Phase 3 Kernel 调优**：profiling 后调离字节地板最远的 kernel。
5. **Phase 4 密封终测**：在未见请求上对 stock 计时，并对最长 4096 token 的输出重跑 Token Forcing，任一不过则整轮作废。

### 成本模型：先算清“还有多少油可加”

核心公式很简洁，加速比被拆成“接受多少 token”和“一步花多少时间”两部分的比值：

$$
S(N) = \frac{\tau(N)}{c(N)}, \qquad c(N) = \frac{T_{\mathrm{step}}(N)}{T_{\mathrm{AR}}}
$$

其中 $\tau(N)$ 是验证 $N$ 行实际接受的 token 数，$c(N)$ 是带草拟的一步耗时相对一次 AR 前向的倍数。

更进一步，成本模型把“天花板”分解成三个可乘的因子：

$$
\text{Ceiling} = \underbrace{\frac{\tau_{\mathrm{best}}}{\tau}}_{\text{树因子}} \cdot \underbrace{\frac{T_{\mathrm{prof}}}{T_{\mathrm{floor}}}}_{\text{kernel 因子}} \cdot \underbrace{\frac{T_{\mathrm{step}}}{T_{\mathrm{prof}}}}_{\text{开销因子}}
$$

每个 kernel 类的 **字节地板** 定义为“60% 峰值算力下的 FLOP 时间”与“90% 峰值带宽下的字节时间”的较大者。三个因子分别回答：换一棵更好的树能多收多少 token？profile 出来的 step 时间离各 kernel 的字节地板差多远？profile 之外还有多少杂散开销？**每一轮 Phase 0 都重算这三个因子，谁最大就攻谁**——这是 SpecPilot 相比“想到哪改到哪”的关键。消融实验也印证了这一点：去掉成本模型的单 Agent 基线三轮只做出 1.34 倍，因为它死磕最显眼的 token 数，完全没碰占 step 耗时 80% 的权重读取。有天花板在，搜索方向就不会跑偏。

### Token Forcing：防 Agent 作弊的“逐 token 审计”

这是全文最有味道的设计之一。加速优化的评估有两个坑：增益常常只有几个百分点、接近计时噪声；而且一个被“加速”奖励驱动的 Agent 可能采用更快的数值捷径——输出悄悄变了，任务精度却测不出来（图 2c 已证明精度分不出好坏）。

Token Forcing 的做法是：用一个 teacher-forced 打分器，把系统的输出回喂给 stock 引擎上的目标模型（FP32 LM head），逐个 token 对比 argmax。**失配率**若超过 stock 0.5 个百分点（95% 置信度）即拒绝；**大 margin 事件**（margin 超过 $2\delta$ 的失配，$\delta$ 是 stock 自身首次偏离 AR 时的最大 margin 向上取整到 1/8）若比 stock 显著频繁，也拒绝。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecPilot-Autonomous-Algorithm-Discovery-and-Systems-Optimization-for-Speculative-Decoding/figures/fig_forcing.png)

> 图解：对两个无损系统和两个注入故障的系统（第 2048 个 token 之后每第 7 个词 id 加 logit bias 2）做 Token Forcing。柱状是失配率及 95% 置信区间，虚线是率规则阈值。两个无损系统的失配率（0.73%、0.52%）与 stock 本身（0.72%、0.53%）持平，判为通过；两个故障系统失配率跳到 2.0% 和 2.4%，且分别有 192/191 个大 margin 事件无法解释，被果断拒绝。任务精度上四个系统的区间全部重叠——**逐 token 审计能分清的，任务精度分不清**。

### 结构化记忆：把发现变成可复用资产

每轮密封终测后，每个晋升的机制变成一条 **记忆条目**：记录相对依赖条目的代码增量、变体注册表、正确性契约，以及证据、局限和未测过的 regime。条目有严格的准入标准——必须能精确复现源系统的代码。新部署的第一轮直接从“stock + 记忆条目”起步，复用的条目要重新调参计时，且不算新发现。目前记忆库已有 **140 个条目**，最多 12 层依赖，其中 15 条是 sm_120（RTX PRO 6000）专属的。

## Agent 发现了哪些无损算法

解决了“怎么找”的问题，接下来看“找到了什么”。所有机制的共同点：**不改变任何输出 token**，只改系统怎么算。

### W12：无损 12-bit 权重格式，GEMM 跑赢 cuBLAS

BF16 权重在每个输出通道内通常只横跨很少的 binade（二的幂区间）。W12 为每个通道选一个覆盖最多权重的 16-binade 窗口，窗口内每个权重存 1 位符号 + 4 位指数偏移 + 7 位尾数，共 12 bit；窗口外、零、非规约数等极少数“逃逸”权重进稀疏 per-channel 列表精确还原。在 8 个稠密模型上平均只有 **12.013–12.020 bit/权重**，Qwen3.8-27B 的可转换层从 44.67 GB 缩到 33.58 GB（缩 14–22%），加载时逐 bit 校验无损。

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecPilot-Autonomous-Algorithm-Discovery-and-Systems-Optimization-for-Speculative-Decoding/figures/fig3_w12.png)

> 图解：(a) W12 编码格式。每个 BF16 权重拆成三个 4-bit 平面：A 存符号和尾数高三位，E 存 16-binade 窗口内的 4-bit 指数偏移，B 存剩余低位尾数。A+E 构成 **8-bit view**——这是两级验证中 Q pass 读取的低精度视图，零额外内存。逃逸权重比例在 Qwen3.8-27B 上只有 $7.3\times10^{-5}$。(b) GEMM kernel 在寄存器内解码 W12 记录，以寄存器操作数喂给 `wgmma`，内存流把解码开销完全藏住；12 KB 记录覆盖 $128\times64$ 权重 tile，stream-K 划分保证确定性。

这个设计的巧思在于**格式和 kernel 各占一半功劳**。此前 DFloat11 等无损压缩格式在 H100 上比 cuBLAS 慢 4.8–6.7 倍（需要先解码再 GEMM），而 W12 的 GEMM 在 1 到 32 行（AR 解码 1 行、验证 pass 若干行）上比 cuBLAS **快 1.17–1.47 倍**，这是首个在 H100 上跑赢 cuBLAS 的无损格式。RTX PRO 6000 没有 `wgmma`，换 `mma.sync` 后 13 种形状全部领先 1.18–1.68 倍。

W12 不限于投机解码：在 SGLang 里单请求 AR 解码提速 1.19–1.28 倍，32 请求仍有 1.13–1.20 倍。省下的显存给 KV cache 池带来 2.0–2.5 倍扩容。H100 上 LM head 保留 BF16，配一个带 Cauchy–Schwarz 误差界的 INT8 拷贝做“认证剪枝”——能证明不可能是 argmax 的 token 直接丢弃，幸存者精确重打分，argmax 永不改变，LM head 延迟从 878 $\mu$s 降到 482 $\mu$s。

### Best-first 树验证：把闲置候选用起来

DFlash2 的 selector 给出每个位置 top-16 候选及条件分数，构成一个 **lattice**（候选格）。stock 只走贪心链，链在第一个 miss 处就断。SpecPilot 的 best-first 树按路径分 $\sum \log p(\text{child} \mid \text{parent})$ 取前 $N$ 个节点，**宽树验证 32 个节点、深度达 15，比草拟的位置数还多**——走不通的分支可以由另一个候选接续。

在 Qwen3.8-27B 这种 **混合目标模型**（48 层 Gated DeltaNet + 16 层 Attention）上，麻烦在于循环状态：stock 为每个验证节点快照一份 GDN 状态 $h$。SpecPilot 改成**沿每条根路径重算状态**，并用 WY 验证 kernel 把 GDN 的 rank-one 更新链变成矩阵积，FP32 状态拆成三个 BF16 部分精确表示 24 位有效数字，tensor core 上 FP32 累加，误差控制在 1 个 BF16 ulp 内——只改舍入，精确 pass 依然精确。

### 两级验证（TLV）：一次精确 pass，验证两棵草

前两轮优化后，系统已贴近“每个字节地板、每棵树都最优”，天花板公式的隐含假设成了最后的敌人：**一次精确 pass 只配一次草拟**。TLV 把这个假设拆了——

一个 TLV cycle 有两趟 pass：先用 W12 内嵌的 8-bit view 跑一趟低精度的 **Q pass**（不更新 KV cache 和循环状态），筛出匹配路径加 bonus token 得到链 $C$；Drafter 从 $C$ 末尾再草拟一次，新子树补满到 32 节点；最后**一次精确 pass**验证合并后的整棵树。因为只有精确 pass 接受 token，所以完全无损。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecPilot-Autonomous-Algorithm-Discovery-and-Systems-Optimization-for-Speculative-Decoding/figures/fig_tlv_nested.png)

> 图解：两级验证流程。左：Q pass 用低精度视图检查草拟树，返回匹配路径 C；Drafter 在 C 末端二次草拟；一次精确 pass 验证全部 32 节点。右：8-bit view 就嵌在每个 W12 记录的前 2/3，Q pass 零拷贝直读，被丢掉的尾数位置取中点，与精确 pass 的 top-1 一致率高达 98.7%。最终 H100 系统一个 cycle 约 30 ms：两次草拟各 1.05 ms，Q pass 11.5 ms，精确 pass 14.9 ms，换来的收益是**每次精确 pass 接受 11.67 个 token，而单级 step 只有 6.16 个**。

### 批量场景：把验证行花在刀刃上

批量时每一行都有成本，三个机制只做“选行”，因此天然无损：

- **共享节点预算**：所有请求共用一个固定节点预算，按路径 log 概率取 top 节点。因为 best-first 树前缀封闭，每个请求分到的仍是合法树。FP8 目标 24 请求时 192 节点恰好落在 GEMM 成本平台期上，比每请求独立同尺寸树多接受 6–14% 的 token。
- **Per-request 草拟长度**：每个请求按最近的接受率和草拟置信度在 GPU 上动态选 16/12/8 个草拟位置，把 Drafter GEMM 控制在 256 行平台期以内。
- **Prompt 准入**：新 prompt 的 prefill 行蹭进验证 step，一次权重流喂两件事——但只在调度器本来就要拦住它时才放行，“来者不拒”反而变慢（-3.5% vs 负收益的分界线就在这里）。

## 实验：两轮系统全维度碾压 stock

实验覆盖 4 个目标模型（Qwen3.8-27B/3.5-4B、Gemma-4-12B、Muse-Glimmer-30B）、3 个 Drafter（DFlash2、DSpark、EAGLE-3）、2 个 GPU 平台（H100、RTX PRO 6000）和 5 个 benchmark（GSM8K、MATH500、HumanEval、MBPP、MT-Bench）。所有对 stock 的增益都来自密封终测，且通过 Token Forcing。

**单请求**（BF16 目标，增益为对 stock 的密封比值）：

| 目标 | Drafter | 平台 | 对 stock 增益 | Tokens/step | 对 AR 加速 |
|---|---|---|---|---|---|
| Qwen3.8-27B | DFlash2 | H100 | 2.13× | 4.65 → 13.08 | 8.86× |
| Qwen3.8-27B | DSpark | H100 | 2.38× | 4.42 → 12.85 | 9.41× |
| Qwen3.8-27B | DFlash2 | PRO 6000 | 2.44× | 5.23 → 12.80 | 10.87× |
| Muse-Glimmer-30B | DFlash2 | PRO 6000 | 2.21× | 5.16 → 12.64 | 10.63× |

实测解码速率：H100 单请求 **416–435 tokens/s**（AR 约 50，stock 约 184），RTX PRO 6000 为 256–272 tokens/s。H100 上还比 DDTree 这个更强基线快 1.84 倍。

**批量场景**（H100，按 batch size 平均）：

| 目标 | Drafter | 对 stock 增益 | 对 AR：stock → SpecPilot |
|---|---|---|---|
| Qwen3.8-27B (FP8) | DFlash2 | 1.85× | 2.02× → 3.90× |
| Qwen3.8-27B (FP8) | DSpark | 1.94× | 1.94× → 3.93× |
| Qwen3.5-4B | DFlash2 | 2.39× | 1.51× → 3.77× |
| Gemma-4-12B | EAGLE-3 | 3.11× | 0.68×（比 AR 还慢）→ 2.09× |

注意最后一行：Gemma-4-12B 的 stock EAGLE-3 配置居然比 AR 还慢 32%，SpecPilot 把它从负加速救回 2 倍以上——stock 越弱的部署，增益越大。批量 FP8 下 24 请求时每请求仍有 215 tokens/s（stock 115）。

## 深挖：三轮进化与一个关键教训

作者复盘了 Qwen3.8-27B 单请求系统在 H100 上的三轮进化：184 → 270 → 330+ → **416 tokens/s**，每轮攻的瓶颈完全不同，正是天花板公式的三个因子在轮替主导：

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpecPilot-Autonomous-Algorithm-Discovery-and-Systems-Optimization-for-Speculative-Decoding/figures/fig_evolution.png)

> 图解：三轮优化中单请求 Qwen3.8-27B（DFlash2，H100）的吞吐进化曲线。第一轮 $\tau$ 因子最大，做了 best-first 树（含 WY kernel）；第二轮 kernel 因子最大，主攻 W12 权重格式；第三轮两项都接近极限，靠 TLV 打破“一草一验”假设，冲到 416 tokens/s。实心点标记各算法的引入时刻。

第一轮前天花板 2.57× 拆成 $\tau$ 因子 1.83×、kernel 因子 1.39×、开销因子 1.01×；第二轮前 1.95× 拆成 $\tau$ 因子 1.34×、step 成本因子 1.45×——搜索方向随之切换。最终 2.13× 对 stock 的增益由 15 次晋升堆成，其中大部分是 kernel 和字节级工作（W12 及其调参就占 1.076× 和 1.063× 两档）。

代价方面：一轮约 7–20 小时、20–86 GPU-小时；13 个完成的 round 总共 164 小时、530 GPU-小时，产生 486 个代码改动，晋升 54 个。换 2 倍以上的端到端加速，这个投入产出比相当划算。

**regime 依赖的教训**同样值得记住：宽树、W12、TLV 在单请求下全线收益，但批量下 24 节点树在 FP8 上慢 14.9%，BF16 上 TLV 慢 13%——因为低精度 Q pass 几乎要花掉一整个 step，必须一次接受近两倍 token 才能回本。机制的收益完全取决于当前是带宽瓶颈还是行成本瓶颈，这就是为什么必须由成本模型逐部署、逐轮重新决策，而不是套一套固定配方。

## 记忆如何跨部署泛化

- **换 Drafter**：DSpark 直接复用树、W12、TLV 三条记忆（一次晋升 2.110×），并为 Q pass 加了 INT6 拷贝。EAGLE-3 这种顺序 Drafter 也能迁移——Gemma-4-12B 从记忆重实现了 W12-MLP 和 prompt 准入，再加上自带的 n-gram 链、按记录树校准的节点选择等，首轮回合 2.67×，最终 3.11×。
- **换 GPU**：RTX PRO 6000（无 `wgmma`、99 KB 共享内存）移植树 + W12（换 `mma.sync`）即得 1.92×，TLV 配 split-KV 验证 attention 后 2.44×——**超过了该平台 2.12× 的理论天花板**，因为天花板假设一草一验，而 TLV 打破了这个假设。
- **换模型家族**：Muse-Glimmer-30B 是无循环层的稠密模型，复用除 GDN 条目外的全部记忆，一轮 2.21×。

## 总结

- **问题**：stock 投机解码系统远未用满并行草拟的潜力，且最优优化随部署（serving 模式/Drafter/模型/GPU）而变，人工调优无法扩展。
- **方法**：SpecPilot 用成本模型的天花板分解定位每轮最大瓶颈，master/sub-agent 并行探索、集成、调 kernel，Controller 用配对计时 + Token Forcing 逐 token 审计防作弊，结构化记忆（140 条）沉淀成果。
- **发现**：W12 无损 12-bit 权重格式（首个在 H100 上跑赢 cuBLAS 的无损格式，1.17–1.47×）、best-first 宽树 + WY 循环状态验证、两级验证（每次精确 pass 接受 token 近翻倍）、三种批量行选择机制。
- **结果**：单请求对 AR 加速从 4.46× 到 10.87×（对 stock 全部 ≥2.13×，实测 416–435 tokens/s），批量从 1.94× 到 3.93×，全程无损、无训练，13 个 round 共 530 GPU-小时。
- **启示**：机制的增益严格依赖瓶颈 regime——单请求的神器可能是批量的负资产，所以“发现算法”必须和“测量部署”绑在同一个闭环里。

展望：这项工作把“为每个部署手工调优推理系统”变成了 Agent 可自主完成的任务，但每个新部署仍要数十 GPU-小时；如何让记忆在更少的重调下迁移、以及如何把这种天花板引导的闭环推广到训练、检索等更多系统优化场景，是接下来值得关注的方向。

> 本文参考自 [SpecPilot: Autonomous Algorithm Discovery and Systems Optimization for Speculative Decoding](https://arxiv.org/pdf/2611.02501)