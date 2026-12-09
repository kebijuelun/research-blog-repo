# MiniMax-M4：MSA2+MFlashKV，半显存打平 GB300

MiniMax-M4 要回答的问题很直接：在算力和显存都受限的硬件上，怎么把模型智能继续 scale 上去？它给出的答案是一套 **模型—系统—硬件协同设计**——2.74T 总参数、66B 激活参数的 MoE 模型，靠 MiniMax Sparse Attention 2（MSA2）把 KV cache 压到可以整体卸载到 SSD，再配上一整套把负载推到硬件功耗墙的训练推理栈。结果足够硬：六个核心 agentic 基准的 open-weight SOTA，30 个基准里 27 个拿到对比模型中的最高分；在昇腾 950DT 上只用 GB300 一半显存、13% 的 FP4 峰值算力，就跑出了 1,589 tps/chip，与 GB300 上的同级模型打平，还胜过了所有 GB200 基线。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/intro/overview_v13.png)

> 图解：左图（a）是 M4 在六个核心 agentic 基准上的成绩——刷新了 open-weight SOTA，整体逼近前沿闭源模型并在部分领域反超；右图（b）是部署效率的关键证据：2.7T 的 M4 跑在华为昇腾 950DT 上，仅用 GB300 一半（0.50×）的 HBM 容量/带宽和 0.13× 的 FP4 峰值算力，就在 100 tps/user 的并发下达到 1,589 tps/芯片，追平 GB300 上的同级模型并击败所有 GB200 基线。大模型 + 弱硬件 ≠ 慢，这就是这篇文章想证明的事。

## 背景：当 scaling 撞上算力墙

LLM 的进步正在把人推向长程智能体（long-horizon agent）时代，而推动这一切的还是老三样：预训练、中期训练、后训练的全面 scale-up。但两条现实让“堆算力”这条路变得越来越贵：

- **推理正在吃掉越来越多的算力**。模型开发全程都要做 rollout，推理效率不再是部署阶段的附属问题，而是核心瓶颈。
- **显存（HBM）比算力更稀缺**。很多加速器的 HBM 容量有限，而长程 agent 任务的 KV cache 随轨迹持续增长，一个请求的上下文越滚越大，能同时塞进显存的请求数就越少。模型越大、权重越占显存，并发越低。

M4 的思路因此是双目标的：一边继续推 open intelligence 的上限，一边把 **单位算力换来的智能** 最大化。这意味着模型设计不能只盯着 Loss，必须同时照顾训练 MFU、推理延迟和部署成本，并且要在 **异构硬件池**（NVIDIA、昇腾、沐曦等）上都能高效运行。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/intro/Intro_rl_v4.png)

> 图解：M4 后训练的总纲。左图：基于模型—系统—硬件协同设计，后训练先 **scale out**——在多集群上并行训练 28 个领域专精 RL 专家，再 **scale in**——用多教师在线蒸馏（MOPD）把 28 个专家的能力收敛进单一模型，以低延迟、高吞吐获得前沿的 coding 与 agent 能力。右图：RL 算力从小到大 scale-up，综合能力指数（Composite Benchmark Index）持续提升、没有饱和迹象，虚线表示仍在向未知算力区间推进。

文章给出的整体配方是：预训练（24K 上下文从头用稀疏注意力）→ 三阶段中期训练（192K → 1M 上下文 + agentic 轨迹数据 + SFT）→ 后训练（28 个领域专家 RL + MOPD 收敛）。算力分配上，中期训练约占预训练的 20%，RL 约占 21%。全程无 loss spike，且能力在各阶段持续提升，**RL 阶段最为显著**。

## 架构设计：MSA2 如何把稀疏注意力做成硬件友好的形状

### 为什么上一代稀疏注意力还不够快

MSA2 继承 MSA 的双分支范式：轻量的 **Index Branch** 在块粒度上给因果上下文打分，选出稀疏的 KV 块；**Main Branch** 对选中的 token 做精确的 softmax attention。但 MSA 有三个瓶颈：KV cache 容量、kernel 算术强度、长上下文索引开销。MSA2 用四项改动逐一拆掉它们。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/architecture/M4_arch_v2.png)

> 图解：M4 总体架构。文本 embedding 与 MiniMax ViT 视觉特征经过堆叠的 MSA2 与 MoE 层。当层号 $n \ge 2$ 时，Main Branch 对 $x_n$ 做稀疏注意力，而 lookahead 的 Index Branch 使用前两层的 $x'_{n-2}$，把索引 key 压缩 4 倍后选出 top-$k$ 注意力块。MoE router 把共享专家与路由专家结合：每个文本 token 路由到选中的专家，视觉 token 则走块级 expert-choice 路由。

### 共享 KV 的 MQA 与“免旋转”的 Value

Main Branch 采用 MQA：**128 个 query head 共享 1 个 KV head**，每个 token 每层只缓存一个 256 维向量 $c_j$，key 和 value 共用。KV footprint 比 MSA 缩小 4 倍，同时把 query head 沿矩阵行维度打包，kernel 算术强度提升一个数量级以上，还摊薄了 softmax 开销和反向传播的全局梯度通信。

RoPE 只作用在每个 head 的 64 个维度上，$c_j$ 被划分为旋转子空间 $c_j^R$ 和非旋转子空间 $c_j^N$：

$$
c_j = [c_j^R; c_j^N], \qquad k_j = [R_j c_j^R; c_j^N], \qquad v_j = c_j^N \in \mathbb{R}^{192}
$$

这里有个值得细说的设计决策。DeepSeek-V4 的 VO-RoPE 方案是让 value 复用完整的旋转向量 $k_j$，再在输出端逆旋转抵消位置信息。但这个抵消只在精确算术下成立——中间结果以 BF16/FP8 存储时，旋转对内的离群通道会造成不可逆的舍入误差，在自注意位置（$j=i$）上尤其严重，末尾 token 的 value 梯度会出大错。M4 的做法干脆得多：**value 只用 192 个非旋转维度**，不做任何逆旋转，同时 key 仍保留完整 256 维，共享 KV 的存储占用也没有增加。

> 博主点评：这是一个“用表示约束换数值鲁棒性”的典型例子。不追求理论上的等价，而是选择一条在 FP8 现实里永远不会出错的路径——协同设计的思维从模型结构一开始就体现出来了。

### 细粒度块稀疏：16 token 一块，选 128 块

因果上下文被切成连续的 $B_k=16$ token 的块。对每个 query token $i$，Index Branch 选出 $k=128$ 个块（所有 128 个 query head 共用同一份选择 $\mathcal{A}_i$），Main Branch 对选中 token 做精确 softmax：

$$
o_{h,i} = \sum_{j \in \mathcal{S}_i} \operatorname{softmax}_{j \in \mathcal{S}_i}\Big(\frac{\langle q_{h,i}, k_j \rangle}{\sqrt{d_h}}\Big) v_j, \qquad \mathcal{S}_i = \{j : j \le i,\ j \in \bigcup_{b \in \mathcal{A}_i} \mathcal{B}_b\}
$$

注意力预算仍是 2048 个 token，但选择粒度比 MSA（$B_k=128, k=16$）细了 8 倍，能更精确地捕捉分散的相关 token。反过来，如果直接做 token 级选择（$B_k=1$），候选池和索引位宽会爆炸，I/O 也会碎片化。16 token 的块是一个刻意的中点：**16 × 256 维 × 1 byte 恰好对齐一个 4 KiB SSD 页**，读放大为零——这个细节后面 MFlashKV 会用到。

### 压缩多头索引器

因为 128 个 query head 共享同一份块选择，单个索引 head 会丢失多样性，所以 Index Branch 用 **16 个索引 query head + 1 个索引 key head**（维度 128）捕捉不同的检索模式。全上下文索引的计算量仍随长度平方增长，MSA2 的解法是 key 序列压缩：每个文档内连续 4 个索引 key 用可学习的 per-layer query $\hat{q}$ 加权池化成一个代表 key：

$$
\bar{k}^{I}_{\mathcal{W}} = \sum_{j \in \mathcal{W}} w_j k^{I}_j, \qquad w_j = \frac{\exp(\hat{q}^{\top} k^{I}_j / \sqrt{d_I})}{\sum_{t \in \mathcal{W}} \exp(\hat{q}^{\top} k^{I}_t / \sqrt{d_I})}
$$

索引计算量和 key cache 存储都再降 4 倍（每个 16-token 块只剩 4 个压缩 key）。块的得分取索引 head 与压缩窗口上的最大缩放内积，然后 top-$k$ 选块：

$$
\mathrm{score}(i, b) = \max_{h \le H_I}\ \max_{\mathcal{W} \subseteq \mathcal{B}_b} \frac{\langle q^{I}_{h,i}, \bar{k}^{I}_{\mathcal{W}} \rangle}{\sqrt{d_I}}, \qquad \mathcal{A}_i = \mathrm{TopK}_b\big(\mathrm{score}(i, b),\ k\big)
$$

推理打分只用矩阵乘和 max 归约，没有 exp。训练时 Index Branch 与主干 detach，用 KL loss 让每个索引 head 对齐它所辖 8 个 query head 的平均注意力分布。

### Indexer Lookahead：把索引挪出关键路径

MSA2 在第 $n-m$ 层就算出第 $n$ 层的块选择（$m=2$），Index Branch 取第 $n-2$ 层 attention 之后、MoE 之前的残差流 $x'_{n-2}$，并用第 $n$ 层自己的 RMSNorm 和索引参数：

$$
x^{I}_n = \begin{cases} \mathrm{RMSNorm}_n(x'_{n-m}), & n \ge m \\ \mathrm{RMSNorm}_n(x_n), & n < m \end{cases}
$$

好处有两个 MoE 块加一个 attention 块的调度窗口，用来把索引计算与专家并行通信重叠，以及 **异步预取** 选中的 KV 块——从主机内存或 SSD 上。选块从此不再阻塞解码。

### 原生多模态：统一时空视觉通路

M4 从预训练第一天就是文本、图像、视频联合训练的原生多模态模型。视觉通路的几个要点：

- **动态分辨率**：图像和采样帧按数据源限定的像素预算缩放，边长对齐到 28 的倍数（对应 14×14 patch 和 2×2 merge）。
- **MiniMax ViT**：约 631M 参数、32 层，沿用 ViT-H 的宽度配置；无绝对位置编码、无 class token；每个**视觉段**（一张图或至多 4 个压缩帧的视频）内部双向注意，段间不穿透。
- **3D RoPE**：每个 patch 有 $(t, h, w)$ 坐标，每个 80 维 head 里 26 维给时间轴、26 维给高、26 维给宽，剩 2 维不动；频率 $\theta_j = 10000^{-2j/26}$。直接从网格坐标算旋转，天然支持变分辨率和变长宽比，不需要插值位置编码。
- **时空压缩**：输入端把连续两帧拼成 $2 \times 14 \times 14$ 的时空块做无偏线性投影（等价于 3D 卷积），每张"压缩帧"一个 patch 网格；输出端按 $2 \times 2$ 窗口合并，每个窗口的 4 个输出先各自 MLP 投影再拼接融合：

$$
z_i = \mathrm{MLP}_{\mathrm{proj}}(h_i), \qquad e_m = \mathrm{MLP}_{\mathrm{merge}}\big([z_{4m}, \ldots, z_{4m+3}]\big)
$$

相对“每帧每 patch 一个 token”，图像 token 数降 4 倍，视频帧对降 8 倍。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/architecture/m4_vision_arch_v2.png)

> 图解：M4 视觉通路全流程。图像/视频帧缩放为 28 像素倍数 → 组成 $2 \times 14 \times 14$ 时空 patch → 32 层 ViT（3D RoPE）编码 → 投影并按 $2 \times 2$ 空间合并成语言模型宽度的 token → 与文本交错拼进同一条序列。

### Muon 优化器：适配到 2.7T 异构参数群

M4 全程使用 Muon，并做了几处关键适配：

- **更新缩放**：每个 $m \times n$ 矩阵的正交化更新按 $0.2\sqrt{\max(m,n)}$ 缩放，对准 AdamW 参数约 0.2 的更新 RMS，方便超参迁移；配合 per-head QK-Norm 稳定注意力的 query/key 幅度。
- **参数选择**：除 embedding、LM head 和 ViT 参数外的所有二维矩阵用 Muon，其余用 AdamW。ViT 在预训练中保留 AdamW——实验证明换 Muon 会掉点。
- **语义矩阵边界**：QKV 按 head 拆开、MLP fc1 拆成 gate/up、MTP 融合投影拆开、MSA2 索引 query 投影按 head 拆，各自用自己的维度做正交化和缩放后再拼回去。
- **小奇异值问题**：10 步 Polar Express 迭代后，少数首尾层的更新 RMS 仍远低于 0.2——动量矩阵里有极小的归一化奇异值，迭代拉不到 1。M4 专门设计了 10 步 Newton–Schulz 系数表（每步 $a_k X + b_k (XX^\top)X + c_k (XX^\top)^2 X$），把 $10^{-5}$ 量级的小奇异值也推到 1 附近，同时保持 1 附近的精度与 DeepSeek-V4 的混合方案相当。

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/architecture/singular_value_maps_v2.png)

> 图解：左图是 M4 的 10 步 Newton–Schulz 系数表（见附录 Table 10，第 4–7 步共用同一组系数形成平台区）对应的奇异值映射——$10^{-5}$ 的小奇异值也被推向 1；右图对比 M4 方案、Polar Express 与 DeepSeek-V4 混合方案在 1 附近的精度，三者相当。这一步让全部 Muon 参数的实际更新 RMS 都接近 0.2。

### MoE 负载均衡：文本与视觉分开治

- **文本路由**：per-expert routing bias 做无损均衡——选择专家时看 $s_{i,e} + b_e$，计算路由权重时只用无偏分数 $s_{i,e}$ 归一化：$\mathcal{E}_i = \mathrm{TopK}_e(s_{i,e}+b_e, k)$，$g_{i,e} = \gamma\, s_{i,e} / \sum_{e' \in \mathcal{E}_i} s_{i,e'}$。bias 的更新幅度由有界带符号失衡计数器调节：同向失衡连续累积则步长增大（有上限），反向则纠正并清零。
- **视觉 token 的块级 expert-choice**：视觉 token 高度相似，容易扎堆到少数专家形成热点。M4 让每个视觉块 $\mathcal{B}$ 内每个专家独立选 $c_{\mathcal{B}} = \min(\lceil k|\mathcal{B}|/E \rceil, |\mathcal{B}|)$ 个亲和分最高的 token（expert 视角选 token，天然定上界），gate 按专家归一化。且只有文本 token 参与 bias 更新和均衡 loss 的负载统计，避免视觉分布污染文本路由状态。

### 量化感知训练：从 1M 中期训练开始全程 FP4

从 1M token 中期训练阶段起，训练 forward、RL rollout 和推理部署 **共享同一套量化方案**，让模型全程适应低精度。路由专家线性层用 block-scaled FP4（1D 块量化，无 Hadamard 变换）；attention 投影和共享专家在 FP8 范围；稀疏 attention 用 FP8 E4M3 QKV（无块缩放），索引 query/key 用 block-scaled FP4 且其去量化结果直接参与 BF16 打分——**稀疏选择在训练时就暴露在索引量化误差之下**。value 梯度通过在反向中重建概率矩阵（重算 score、log-sum-exp、回放缩放统计）来复现前向的 FP8 舍入，与 Attn-QAT 的前反向精度匹配思想一致。反向 GEMM 用反量化后的前向操作数跑 BF16，保证与前向一致。

### 草稿模型与位置编码

M4 先用一个从零联合训练的 MTP 模块加速主模型收敛，之后换成 5 层 dense 的 **DSpark** 草稿模型，从 1M 长上下文阶段起贯穿所有后训练阶段。参照 DeepSeek-V4.1-Flash，DSpark 的梯度不回传主模型，避免干扰主模型表示。位置编码统一 1D RoPE + YaRN 扩长；由于 MSA2 选中的 token 数不随序列长度增长，**去掉了 YaRN 的 attention 温度缩放**，且 Main/Index 两分支共享同一组重缩放频率。

## 系统工程：把每个执行场景都推到功耗墙

架构决定算多少，系统决定跑多快。这部分是全文技术含量最密的地方之一。

### MSA2 kernel：稀疏不等于快，算术强度才是

选更少的 token 不一定更快——稀疏只减少了有效计算，执行时间还取决于访存和矩阵效率。MSA2 按四个维度与硬件对齐（以下 $G = H_q/H_{kv}$ 为 Q/KV head 比，$T = kB_k$ 为选中 token 数）：

- **Q/KV head 比**：共享同一 KV head 的 query head 沿 score 矩阵行维度打包复用 KV。前向两个 GEMM 的 FLOPs 为 $F_{\mathrm{MMA}} = 2H_qNkB_k(d_k+d_v)$，访存近似 $\mathrm{IO} \approx H_{kv}NkB_k s_{\mathrm{KV}}$，比值 $F/\mathrm{IO} \approx 2G(d_k+d_v)/s_{\mathrm{KV}}$——**$G$ 越大，每次 KV 读取支撑的矩阵计算越多**。MSA2 取 $G=128$。
- **Head 维度 256**：矩阵单元吞吐增长远快于 SFU 的 exp 吞吐（FlashAttention 4 也指出 attention 瓶颈在向 softmax 转移），更大的 head 维增加每 score 的矩阵工作量而不增加 exp 次数（$F_{\mathrm{MMA}}/N_{\exp} = 2(d_k+d_v)$）；但反向要把操作数、中间结果、梯度累加器同时留在片上，太大又压小 tile。256 是平衡点。
- **共享 KV 降原子开销**：反向用 Q-outer/KV-inner 遍历（重复访存 $\propto G/B_k$，大 $G$ 小 $B_k$ 下优于 KV-outer），代价是 $dK,dV$ 需全局原子累加。让 key/value 共享同一底层张量后，两个梯度贡献在片上合成一次原子写，原子流量从 $8H_{kv}NT(d_k+d_v)$ 降到 $8H_{kv}NTd_k$。
- **KV 块 16 + FP16 选分**：TopK 候选数 = 序列长/16，1M 上下文下 65,536 个候选、块 ID 恰好 16 bit；把保序的 16 bit 分数编码与块 ID 打包成一个 32 bit key，用原生 32 位比较和 subgroup 归约联合处理分数与 ID。

实测（只计时 attention kernel，保留各家原生 head 配置）：相对 MSA，MSA2 在 BF16 前向快 **3.98×**、BF16 反向 **1.54×**、FP8 prefill **4.48×**、FP8 decode **8.00×**，四种 workload 全部最高。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/infrastructure/sparse-attention-relative-to-msa-v3.png)

> 图解：稀疏 attention kernel 相对吞吐（以 MSA = 1× 归一），对比 QSA（Qwen3.8）、GLM DSA、DeepSeek-V4-Pro CSA、MSA 与 MSA2。左 BF16 训练、右 FP8 prefill/decode。MSA2 在所有配置下领先，FP8 decode 的优势最大（8×）——共享 KV 的 MQA 在高 Q/KV 比下把 decode 的访存瓶颈压得最狠。

### 训练基础设施：负载均衡决定 MFU

大规模训练中，任何执行时间的不均衡都会被同步开销放大。M4 的做法：

- **调度器**：ViT 与 LLM 解耦——ViT 在所有 rank 复制，LLM 前向开始前先跑完全局批次的 ViT 前向，LLM 调度结束后再重算 ViT 激活并反向，与 LLM 的参数 all-gather/梯度归约重叠。LLM 主干用 interleaved combined-1F1B 流水线 + EP + CP；激活用 selective recomputation 而非 offload（避免与 RDMA MoE dispatch/combine 抢带宽）。
- **实时冗余专家（UltraEP 改造）**：热专家复制原本在关键路径上，与 1F1B 重叠冲突。改造两点：副本权重随配对的 attention 前向**异步发送**、只在 expert GEMM 前等待；副本梯度用 DMA 引擎分批搬运 + 本地异步归约，与 attention 反向重叠，并删掉清 buffer 前的跨 rank 等待（长尾延迟的主源）。
- **ViT 三级负载均衡**：DP 级样本重分配（按预估 ViT 成本预分配，可选轮转打破 tie）→ 图像级 min-heap LPT 调度（成本模型对 patch 数二次方，贴合 attention 计算）→ token 级虚拟 CP 组（每轮评估尾延迟，只在需要时激活 ViT-CP）。
- **稀疏注意力的 CP 框架（MagiSparse）**：为 indexer–sparse–KL 模式量身定制，无 padding 均衡 CP 计算。前向中 index-K 交换与 main 投影并行、main-KV 交换与索引打分并行；反向同样利用跨分支依赖重叠。**KL backward prefetch** 把 indexer KL 反向（只依赖前向张量和统计量）提到 MoE 依赖之前，与 MLP 前向/MoE dispatch-backward 通信重叠。
- **故障容忍**：单次故障损失 $T_{\text{lost}} = T_{\text{detect}} + T_{\text{diagnose}} + T_{\text{restart}} + T_{\text{reload}}$。三层遥测（硬件/中间件/应用）+ LLM agent 编码专家诊断流程 + **MGraph** 全 rank 依赖图分析（critical-path + what-if replay 定位根因 rank），压缩 $T_{\text{detect}}$ 和 $T_{\text{diagnose}}$；异步 checkpoint（pinned /dev/shm + 后台 flush）把进度损失压到一次迭代内，压缩 $T_{\text{reload}}$。

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/infrastructure/combined-1f1b-schedule_v4.png)

> 图解：训练调度总览。（a）PP=4、VPP=2、8 个 micro-batch 的 interleaved combined-1F1B 流水线，数字是 micro-batch ID；（b）框内 F&B 段的放大：UltraEP 副本操作与计算—通信重叠的细节。

![Figure 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/infrastructure/vit-load-balance_v2.png)

> 图解：ViT 三级负载均衡，同一个例子走完全部三级：DP 级样本重分配 → 图像级 LPT 放置 → token 级 ViT-CP 切分长尾。每级从上一级的残余失衡出发，虚线是每 rank 平均负载。可以看到三级逐级把“尖峰样本”摊平。

![Figure 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/infrastructure/execution-schedule-msa_v2.png)

> 图解：MSA2 前反向中的通信—计算重叠。Index Branch 与 Main Branch 各有不依赖远端历史的计算段，前向中“索引 K 交换 ∥ 主分支投影”、“主 KV 交换 ∥ 索引打分与选块”，两者都完成后 Main Branch 立刻执行稀疏注意力；反向同理利用跨分支依赖结构。

![Figure 10](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/infrastructure/execution-schedule-kl-prefetch_v2.png)

> 图解：KL backward prefetch 在 1F1B 调度下制造重叠：indexer KL 反向只依赖前向张量，可以提前到 MoE 依赖之前执行，把 K/KV 交换藏进 MLP 前向、把 attention 重算与 KL 反向藏进 MoE dispatch-backward 通信。虚线框是暴露的等待时间，prefetch 后显著缩短。

### 推理框架（一）：国产超节点上的 kernel 级优化

以沐曦 M890 和昇腾 950DT 超节点为例，三个互补优化：

- **投机式 online softmax**：经验上索引分高的 token 与主注意力分高的 token 高度重合，且 TopK 按分数降序输出块——遍历第一个块后运行 max 几乎不再更新。online softmax 对参考值 $m$ 不敏感（分子分母同减 $m$ 结果不变），于是 kernel 直接假设 $m$ 不再更新、跳过逐块 max 归约和输出重缩放，违反假设才回退完整路径。MSA2 kernel 提速约 **10%**。
- **2 层 lookahead indexer 独立部署**：超节点上机间通信本来就快，索引重叠收益有限，反而让 indexer 成了串行瓶颈。把它拆到独立设备组上并行跑，端到端延迟降约 **10%**，吞吐损失 <2%。
- **TP GEMM 计算通信融合**：小 batch decode 下 QK/O GEMM 都是访存受限。QK GEMM 按输出维切、O GEMM 按输入维切，布局变换与量化同通信重叠；RMSNorm、RoPE、FP8 量化、KV cache 写全部融合进 QK GEMM，O GEMM 与 reduce-scatter 融合，省掉中间结果的 HBM 往返。端到端延迟降约 **8%**。

### 推理框架（二）：MFlashKV 把 KV cache 装进 SSD

这是 M4 能在小显存硬件上跑大模型的关键一环。SSD 模式下完整历史放本地/远端 SSD，HBM 只留活跃会话的压缩索引、固定的 sink/local 块和缓存中的热 KV。**lookahead indexer 天然成为 I/O 预取器**：第 $n-2$ 层产出的选块结果就是第 $n$ 层的读取计划。planner 对每个请求每层做跨 query 去重、解析缓存命中、为缺失的历史块预留 HBM 槽位；页对齐（4 KiB）的 KV 布局让读与缓存分配共用同一单位。I/O 由 GPU 驱动：提交 kernel 发出异步读后立即返回（无常驻轮询 kernel），消费前由独立的完成 kernel 校验可见性。配合 lookahead 窗口，存储访问完全藏进前序计算里。

![Figure 11](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/infrastructure/MFLashKV-overview.png)

> 图解：MFlashKV 执行时序。lookahead indexer 在第 $n-2$ 层就选好了第 $n$ 层的块；独立的 I/O 提交与完成 kernel 让异步 SSD 读与中间计算重叠，选中 KV 在注意力消费前就位；读取在途期间没有任何常驻 I/O 轮询 kernel 干扰模型执行。

### 推理框架（三）：AFD——注意力与 FFN 的“分工饱和”技巧

FP4 SwiGLU 专家处理 $n_e$ 个 token 时，算术强度为：

$$
I_{\mathrm{FFN}}(n_e)=\frac{6hf\,n_e}{3\beta_4 hf + c\,n_e}=\frac{I_{\max}\,n_e}{n_e+n_{1/2}}
$$

$h=7168$、$f=5120$、$\beta_4$ 为 FP4 每元素字节（含缩放元数据）。$n_e \ll n_{1/2}$ 时权重流量主导——**专家在很大 token 范围内只增加一点延迟**。但 co-locate 解码下注意力与 MoE 的 batch 与并行配置被绑死，二者的高效工作点不同。AFD（Attention–FFN Disaggregation）把两者拆进 GPU 池、用 micro-batch 流水线连接：注意力侧保持小而高效的 micro-batch，把多个注意力 rank 的 token 聚合成固定宽度（EP16）的 FFN 组：

$$
n_e^{\mathrm{AFD}} = \frac{sK b (R_A/g)}{E} \approx \frac{b R_A}{12 g}
$$

配套四项协同优化：跨 micro-batch 共享专家融合（共享专家的输出要到下一层 attention 才被消费，可合并成一个 GEMM）、小 batch MSA2 kernel + INT8 combine（通信量减半）、两级均衡（粗配容量 + 运行时调 micro-batch）、以及 EP16 的宽度选择——EP8 让 FFN 权重读取时间翻倍、EP32 在 FFN 到达算力 roofline 之前 combine 就先成为瓶颈，**有用的每专家 token 上限并不随 EP 加宽而增加**。

![Figure 12](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/infrastructure/ffn_vs_combine_ep_v2.png)

> 图解：不同 EP 宽度下 FFN 与 INT8 combine 的相对成本（归一化坐标，基于公式 21 的解析估计而非实测）。左：EP 越宽，FFN–combine 交叉点对应的负载和阶段时间越小；右：按每专家负载、阶段时间除以本地专家数后，所有宽度收敛到同一条通信受限交叉线——即加宽 EP 只缩短阶段时间，不提高有用的每专家 token 上限。

### 推理框架（四）：功耗墙下的“功率感知编程”

把内存停顿和流水线气泡都消掉之后，新问题出现了：持续 prefill 先撞到的是 **功耗墙** 而不是算力 roofline。显微观测发现硬件功耗管理有两个时间尺度：瞬时高功耗触发的快速限频 + 按累计功耗调节的慢速控制。结果是**频率状态在 kernel 间共享**：高功耗的 QKV/O 投影从第一层起就被限频，后面中强度的 MSA2 attention 和 MoE GEMM 继承了低频率状态逐渐变慢。多 prefill 层消融显示：把投影换成时长匹配的低功耗占位算子，**未改动的下游算子反而快了约 10%**——比直接删掉投影的工作还快。一个 kernel 的流水线成本包含它留给后继的“功率外部性”。

由此得到三条原则：接受硬件降频而非对抗（动态功耗 $P \propto f^{\kappa}$、$\kappa>2$，每操作能耗 $E_{op} \propto f^{\kappa-1}$，限资源/串行化的替代方案实测慢 60%–150%）；以能耗为中心调 kernel（降低 attention O 投影的访存能耗，换得下游 MSA2/MoE 的升频，多层 prefill 延迟降近 **6%**，过半收益来自下游变快）；流水线级功率预算与端到端评估（通信在关键路径上时主动压低并发计算流的资源占用，ABBA 交错评测抵消热漂移——**局部中性甚至略慢的 kernel，只要换得的下游升频够大就采纳**）。

### 推理框架（五）：Fast MegaEngine 小 batch 极限解码

交互式和 agentic 场景要求高单请求生成速度。实现：8 卡张量并行；每层每 GPU 只有两个 persistent megakernel（attention 侧 + MoE 侧），workgroup 与计算单元一一对应，内部再分生产者/消费者线程组；**68 层 × 2 kernel（索引 rank 137 个）组成一条 early-dependent 启动链**，先完成的 workgroup 直接把计算单元让给下一个 kernel，全程无 grid barrier、无集合通信库、无 host 同步；TP all-reduce 化为 reduce-scatter + all-gather，以 16 字节 epoch 标记的记录直接推进对端 GPU 的映射内存，接收方单次 copy-atomic 读走数据与标记。其中 **rank 0 专职做 Index Branch**：提前一层算好选块并把块 ID 推给各 rank，其他 rank 的 attention kernel 启动时生产者线程组立刻预取恰好 2048 个被召回的 token——context 相关的工作完全躲进主分支的归一化与投影里。

![Figure 13](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/infrastructure/execution-schedule-megakernel_v2.png)

> 图解：persistent kernel 链的解码时序（单请求 B=1）。从第 2 层起每层每 GPU 两个 persistent kernel（框出），由 early kernel launch 链接；GPU 间交接是推进 peer 映射显存的 epoch 标记记录（AR 网格是 kernel 内部完成的张量并行 all-reduce）；rank0 在第 $n$ 层的 kernel 内算第 $n+1$ 层的选块并把块 ID 推给其他 rank，第 $n+1$ 层的 attention kernel 边归一化投影边预取恰好被选中的 KV 块。

## 训练路线：从 24K 到 1M，再到 28 个 RL 专家

### 预训练：统一的多模态语料

语料覆盖网页、书籍、学术文献、PDF、代码、视频和领域视觉数据。所有文本管线加装图像感知处理：启发式图像过滤、图像去重、图文相关性评估、模型打分图文质量。同时构建任务/领域专属的大规模视觉数据集（alt-text、caption、visual grounding、OCR、视频理解、GUI 交互、视觉编程）。**从预训练第一天就联合训练文本、代码与交错图文序列**，为长上下文中期训练和 agentic 后训练打地基。配置：hidden 7168、68 层（前 4 层 dense）、384 路由专家 top-4 + 1 共享专家（FFN 5120）、WSD 学习率（peak $2\times10^{-4}$、weight decay 0.1）、上下文 24K。视觉侧 ViT 先按 CoCa 框架预训练，绝对位置编码换 3D RoPE 后并入 VLM；M4 只迁移 vision encoder 权重、projector 从零训，ViT 学习率为主干的 1/10。

### 中期训练：三级火箭接 agentic 数据

三阶段、每阶段从上一阶段最终 checkpoint 初始化，YaRN 缩放始终相对原始 24K 而非逐阶段复利，每阶段开始时重置优化器状态：

- **Stage 1**：扩到 192K，大规模引入 agentic 轨迹数据；自然数据保持高占比——长文档提供上下文扩展依赖的长程结构，重放预训练数据抑制分布漂移带来的遗忘。
- **Stage 2**：扩到 1M，学习率保持 Stage 1 末值不变；长度分布针对 1M 重新调配，但自然/轨迹比例不变。到本阶段结束，模型应能处理百万 token 上下文并学会 agentic 交互结构。
- **Stage 3**：轨迹主导的 SFT（ChatML 格式），短 warmup + cosine 衰减，产出大规模后训练的稳健冷启动策略。

轨迹数据本身经过过滤、去重、去污染（对评测基准）、精炼（轨迹级与轮次级改写/遮损）与多样性调控四道工序，围绕四个目标构建：长上下文原子能力（检索、聚合、推理）、能力与环境广覆盖（Coding、Cowork、CUA、Design、RSI、Cyber 六大垂直域）、前沿任务深度（与领域专家共建高保真环境、数百轮交互的专家级轨迹）、跨 harness 泛化（Claude Code、Codex、OpenCode、Pi、WorkBuddy 等几十个外部 harness 同训，另对原生 MiniMax Code 专项优化；五个显式推理档位 low/medium/high/xhigh/max）。

### 后训练总览：RL scaling 的三根支柱

M4 的后训练围绕一个目标：**可靠、可预测地把后训练算力变成前沿 agentic 智能**。三根支柱——

![Figure 14](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/msynth-overview.png)

> 图解：MSynth 任务合成系统。左（覆盖）：Coding、Cowork、Computer Use、Cybersecurity 四大域统一为 Harbor 格式的 $(\text{Query}, \text{World}, \text{Verifier})$ 三元组；中（合成）：标准管线挖掘真实场景，三条定向管线分别从弱项类目、去标识化线上失败模式、opt-in 内部工作区快照合成任务；右（精炼）：所有候选经 Mill——context 隔离的 Author → Solver → Reviewer 循环，压假阴性（FN）与假阳性（FP）、堵 reward hacking 漏洞，才进入 RL 训练池。新失败信号持续回流定向管线。

#### MSynth：全自动 RL 任务合成

RL 持续 scale 的前提是任务供给不卡脖子。MSynth 把任务统一为自包含三元组：Query（自然语言、解法无关的目标）、World（可复现的隔离执行环境）、Verifier（隐藏于策略的自动评分器）。三条定向管线很有代表性：**弱类目合成**（按任务分类法和生态画像定位短板，定向挖掘仓库补齐）、**线上失败模式挖掘**（把外部部署的复发错误抽象成模式种子，经 repo-fit 检查落到具体仓库造任务，“重复 rollout 复现不出该错误”的任务直接丢弃而非人为加难）、**工作区快照回放**（合规 opt-in 的内部反馈直接还原容器快照，保留复杂依赖树和构建状态）。所有候选进 **Mill** 四阶段精炼：需求驱动创作（先写盲解 alternative，再对齐测试、造单需求 traps）→ 无 agent 机械门（参考可复现、no-op 必失败、trap 全拒、alternative 全过，不符就打回）→ 盲 rollout 审查（Reviewer 只见执行中的任务，按缺陷/捷径分类法判 correct/FN/FP）→ 规则控制器分轮路由到 clean/usable/disputed/unsolvable。全程无人手瓶颈，任务供给随算力同步扩张。

![Figure 15](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/msynth-mill.png)

> 图解：Mill 精炼循环的四个自动阶段。固定 problem statement（instruction.md）与基础镜像（environment/），只精炼 verifier（tests/）与证据件（traps/、alternatives/）：（1）需求驱动创作，先造盲解再对齐测试、造单需求陷阱；（2）机械验证门控 FP/FN；（3）隔离 Reviewer 审计盲 rollout；（4）状态控制迭代，bounded 轮次后晋升或丢弃。

#### 领域专精 RL：28 个专家并行

不把异质任务混在一个策略里优化——不同域的轨迹时程、交互协议、奖励结构差异太大，互相干扰。M4 从共享 SFT 冷启动出发，并行训练 **28 个领域专家**（7+ 域）：Coding 9 个、Terminal Use & Agent 6 个、Computer Use 4 个、Design & Artifacts 2 个、Science 2 个、Cybersecurity 1 个、Finance 2 个，另有法律/咨询与电路工程各 1 个。每个 track 可用不同 RL 配方独立演化，最后再收敛。

![Table 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/tables/scaling-experts.png)

> 图解：28 个领域专精专家的全景表（按域列出代表性专家家族与数量）。组合的扩展方式是扁平的——新增域或子任务只需新起一个 track，最终都由 Scale-In 的 MOPD 收敛。

基座算法是 **CISPO**（Clipped Importance Sampling Policy Optimization），重要性权重截断后 stop-gradient、按总 token 数归一：

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta) = \mathbb{E}\left[\frac{1}{\sum_i |y_i|}\sum_i \sum_t \operatorname{sg}\big[\min(r_{i,t}(\theta), c)\big] A_{i,t} \log\pi_\theta(y_{i,t}\mid x, y_{i,<t})\right]
$$

训练直接用 FP4 对齐线上部署。两个值得展开的稳定化技巧：

**AdamW 的 $\varepsilon$ 阻尼**。LM head 第 $k$ 行对 token 级 loss 的梯度是 $g_{t,k} = -A_t(\mathbf{1}[y_t=k] - \pi_\theta(k\mid x, y_{<t}))h_t$——未采样 token 上只剩 softmax 残差 $A_t\pi_\theta(k)h_t$，单项可忽略但遍布整个词表、累积成可观的参数漂移。$\varepsilon$ 选在残差梯度尺度之上、有效梯度尺度之下，就有选择地阻尼这些小更新。FP4 下小更新还可能在量化时丢失，方案是 SFT 高精度 master 权重初始化或随机舍入同步。

**推理档位控制：联合长度 + 轮次惩罚**。只罚长度会催生“坏”的高效——模型把单次推理缩短，却用更多工具调用和返工轮次补回来。M4 的联合惩罚同时对推理 token 数 $\ell$ 和交互轮数 $n$ 计费，并按组内低分位数做相对化（避免长尾轨迹全部顶到上限、失去区分度），$C_{\max} < 1$ 保证成败排序不被破坏。效果：交互轮数大幅下降、每轮 token 变多（更完整的推理与实现），总输出 token **减少约 20%**，DeepSWE v1.1 上每个档位都取得更高 pass rate。

![Figure 16](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/reasoning_effort_control_v2.png)

> 图解：联合推理+轮次惩罚 vs 仅长度惩罚（五档位训练均值，同一起点 checkpoint）。（a）训练奖励更高；（b）交互轮数锐减；（c）总输出 token 约少 20%；（d）每轮 token 增加——效率来自更少更完整的交互，而非草草收尾。（e）（f）DeepSWE v1.1 在 mini-SWE-agent 与 OpenCode 上的 Pareto 前沿：联合惩罚的曲线整体位于“更高 pass rate + 约 80% 输出长度”的左上位置。

![Figure 17](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/cross_domain_rl.png)

> 图解：跨域 RL 训练曲线。实线为基准分数，虚线为输出长度随累计 RL 步数的变化；断开的彩色段对应任务混合或训练策略变更。早期只管涨能力不罚长度，中后段引入长度/轮次惩罚把输出压下来——**分数继续上升**。

#### MOPD：28 个教师，一个学生

多教师在线蒸馏（MOPD）的精髓：学生 on-policy 采样轨迹，**对应域的专家只给同上下文下的 token 打分**，log 概率差就是稠密的 token 级监督：

$$
\Delta_t^{(d)} = \log \pi_{E_d}(y_t \mid x, y_{<t}) - \log \pi_{\mathrm{roll}}(y_t \mid x, y_{<t}), \qquad A_t^{(d)} = \operatorname{clip}(\Delta_t^{(d)}, -c_A^{-}, c_A^{+})
$$

再用 CISPO 优化（把任务 advantage 换成蒸馏 advantage）。专家不需要 rollout、不需要输出全词表 logits——冻结专家用 batched prefill 给已完成的学生轨迹打分即可，这让 MOPD 可以直接跑在 Forge 上、低成本整合配方各异的专家。三个规模化难题及解法：

- **专家路由与混合配比**：采样频率不等于优化影响力（环境失败、打分失败、截断、过滤都会打折；长轨迹贡献更多 token）。入口权重综合四个信号：专家在本域的提升、OOD 表现、token 效率、学生吸收该能力所需梯度预算。
- **优化稳定——Muon 动量调小**：on-policy 蒸馏对异步 rollout 的滞后更敏感，且许多参数矩阵几乎没有任务信号、应停留在 SFT 初始化附近。默认 $\beta=0.95$ 会过度压制采样噪声，让微弱的系统性偏差被 Newton–Schulz 放大成相干漂移（100 步纯噪声位移比理论预测 $0.466\times$、实测 $0.464\times$），还会放大异步滞后。降到 **$\beta=0.80$**：Nesterov 先行使当前梯度实际拿 $1-\beta^2=36\%$ 线性权重，稳态 gap 从 $-0.060$ 改善到 $-0.048$；再降到 0.50 无额外收益。
- **分阶段 horizon 扩展**：专家—学生 gap 集中在轨迹早期（上下文与专家分布对齐、打分校准），尾部因动作/环境偏差累积而 OOD、带系统性 context bias。先训截断前缀——用 **10%–15% 的 GPU 小时**就弥合了 80% 以上的专家差距；再按需扩 horizon 收尾部行为，**40% 预算内**达到或略超专家。而从头全长训练用了 2.5× 算力仍未在 DeepSWE v1.1 和 ProgramBench 上摸到专家天花板。

![Figure 18](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/mopd_muon_momentum_v2.png)

> 图解：MOPD 中不同 Muon 动量系数下专家—学生平均 log 概率 gap。$\beta=0.95$ 早期骤降、收敛到更差的平台（约 $-0.060$）；$\beta=0.80$ 快速恢复并稳定在更小的 $-0.048$；$\beta=0.50$ 与 0.80 的平台几乎相同。

![Figure 19](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/mopd_horizon_expansion.png)

> 图解：分阶段 horizon 扩展 vs 全长 MOPD（DeepSWE v1.1、ProgramBench、AutomationBench）。竖虚线是扩展点，横点划线是专家水平。前缀阶段已弥合 80%+ 差距，后续扩展逼近甚至略超专家，总 GPU 小时远少于全长训练（后者超 2.5× 算力仍未达标）。

#### Forge：把 28 个专家的 RL 跑成生产系统

2.74T 模型上的百万 token 多轮 rollout + 28 个专家打分 + 训练，远超常规同步 RL 循环的承受能力。Forge + AFlow 的组合拳：

![Figure 20](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/rl_architecture.png)

> 图解：Forge 总体架构。Rollout 与 Trainer 共池，由 RL Scheduler 动态切换角色；rollout 侧 EPD 解耦（Vision Encoder 节点推理训练共享、Prefill/Decode 实例就地热切换、长尾走 Fast MegaEngine），OPD 时 Expert Nodes 时间复用多专家；Checkpoint Service + 分布式存储池 + Standby 节点池构成统一的权重/状态/缓存平面；AFlow 通过 Inference Gateway 无侵入接入外部 harness 与沙箱。

- **预测式 rollout 调度**：RL rollout 是**闭环系统**——会话进出、工具调用、上下文累积全部受控可追踪，需求可以提前算出来。AFlow 维护 Global Session Table + Unified Trajectory Predictor（每 5s 上报），Forge 的前瞻代价模型（含 HBM KV 容量与切换成本）求解最优 P/D 配比，增益超阈值就主动切换；并按预测剩余长度把 top-$K$ 长尾提前路由到 Fast MegaEngine。配合 5–10s 的就地热切换（运行时状态与执行图启动时预捕获、虚拟地址保留、按需映射物理显存），有效 rollout 吞吐比固定 P/D 拆分高 **51%**、比滞后响应式切换高 **13%**。
- **Fast-Lane 半异步 RL**：训练 batch 凑齐即进入半异步阶段——主池切 Trainer，Fast MegaEngine 快车道吸收残余 straggler（KV 状态直接迁移免 reprefill，按段记录策略版本与行为 log 概率做 off-policy 校正）。P90/P99 off-policy 陈旧度降 **37%/68%**，rollout 与训练吞吐不受损。
- **Checkpoint Service 与专家热切换**：3T 模型从文件系统加载权重要 100s+，共享实例时间复用多专家就不可行。方案：权重预载进分布式存储池，切换时 RDMA 直取分片，**3T 模型切换 <10s**；更妙的是 **Delta 热切换**——专家都微调自同一基座，权重差值压缩后仅占完整 checkpoint 的 1%–10%，切换时只拉 delta 在加速器上解压。
- **双向 rollout–训练协同**：rollout 的产物反过来加速训练——**Tree-MSA**把同轨迹的多轮调用（共享长前缀）合并成前缀树训练，tree attention 限制每 token 只见本分支祖先，loss/梯度与独立序列严格等价，省掉十万 token 级上下文的前缀重复计算，并配 main-path-first 打包减少跨行深前缀复制；**rollout 驱动的 EPLB**用上一轮 rollout 的逐 token 路由统计指导本轮训练的跨节点 Expert Shuffle + 节点内临时缓冲 Expert Duplication、以及下一轮 rollout 的静态驻留布局（训练效率 +15%、rollout decode 吞吐 +18%、小 EP 下 prefill +6%）；**DSpark 在线共训 + Rollout Anchor Replay**（RAR 从真实 rollout 的投机锚点位置采样监督，EAL 稳定在 4.4–4.6，否则随 RL 漂移掉 0.2）；**共享 Vision Encoder**（rollout 的视觉 embedding 直接进全局存储池供训练复用，多模态 RL 端到端吞吐 +4.6%）。
- **分级在线容错**：每迭代异步快照（损失 ≤1 迭代）、HBM 驻留权重句柄（进程崩溃 ~7s 原地复活）、硬件健康遥测区分瞬态/硬件故障（前者原地重启、后者 standby 节点热替换）、可抢占 standby 池平时当低优 rollout 节点并贡献存储。

![Figure 21](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/rl_timeline.png)

> 图解：单个 RL 迭代的执行时序。开头全池 Prefill 做 reprefill（权重更新使旧 KV 全部失效）→ 稳态按负载预测调配 P/D 比例、长尾预路由 Fast MegaEngine → 凑满训练 batch 后半异步：主池转 Trainer、Fast MegaEngine 收尾；OPD 下 Expert Nodes 与 rollout 并行打分、训练窗口期接管残余 straggler。

![Figure 22](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/predictive_schedule.png)

> 图解：AFlow 与 Forge RL Scheduler 的协同预测调度。AFlow 用 Global Session Table + Unified Trajectory Predictor 预测工具返回波峰与剩余轮次/token，Forge 据此做主动 P/D 角色切换与 top-$K$ 长尾早路由。

![Figure 23](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/expert_switch_throughput.png)

> 图解：专家热切换的收益。（a）不切时一个专家占一个实例，流量倾斜下实例 2–4 大面积闲置；（b）低 overhead 切换后共享实例时间复用多个专家，打分吞吐持续饱和。

![Figure 24](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/expert_switch.png)

> 图解：基于 delta 的专家热切换两种模式。（a）常规：按实例最大队列调度，并行分片加载 + RDMA；（b）阻塞模式：Windowed FIFO 下窗口头被某专家卡住时抢占式切换。权重 delta 压缩后仅占完整 checkpoint 的 1%–10%。

![Figure 25](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/tree_attention_packing.png)

> 图解：Tree-MSA 前缀共享树训练与容量感知打包。（a）把一条轨迹的多轮调用合并成前缀树，tree attention 下共享前缀只存只算一次；（b）固定行容量 $M$ 下 main-path-first 打包避免按插入顺序打包造成的跨行深前缀复制，给次级行留出连续空间装更多树。

![Figure 26](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/rollout_guided_eplb.png)

> 图解：rollout 驱动的 EPLB。第 $n-1$ 步 rollout 记录的逐 token 路由统计，同时指导（1）训练时 mini-batch 跨节点 Expert Shuffle、（2）层内节点间临时缓冲 Expert Duplication、（3）权重同步后第 $n$ 步 rollout 的静态驻留专家与副本布局。

![Figure 27](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/dspark_joint_eal.png)

> 图解：DSpark 在线共训 + RAR 的效果。冻结草稿模型的期望接受长度（EAL）从 4.42 缓降到 4.23；联合训练但无 RAR 几乎无改善；联合训练 + RAR 把 EAL 稳定在 4.4–4.6 的窄带内。

#### AFlow：零侵入接入任意外部 harness

让每个外部 agent harness 直接参与 RL，而不改 harness 一行代码：Forge 在模型边界上插入兼容 OpenAI/Anthropic API 的 Inference Gateway，动态注入采样参数与轨迹 ID，并把 heterogeneous 调用分类为主对话轮次/上下文压缩/辅助调用以选择性屏蔽梯度。三层结构：任务表示层（声明式任务定义，原生摄入 Harbor 与 Uni-Agent 格式）、抽象层（Agent 原语包白盒策略或外部 harness，Service 原语封装沙箱/存储/评分器）、运行时层（数千个隔离长程有状态会话并发编排，支持双 agent 等共享服务的多 worker 拓扑）。

## 实验结果：27/30 个基准的 open-weight 最高分

评测覆盖五大能力域，默认 temperature 1.0、top-p 0.95，主表为 max 推理档位。**30 个基准中 27 个取得对比模型中的最高成绩**（含闭源）：

| Benchmark | MiniMax-M4 | Kimi K3.1 Pro | DS-V4.1-Flash-1017 | GLM-5.3 | Claude Opus 5.5 | GPT-6.2 Sol | Gemini 4 Neon |
|---|---|---|---|---|---|---|---|
| FrontierCode-AA 2.0 | **33.0** | 25.5 | 28.2 | 21.6 | 46.9 | 44.4 | 44.4 |
| Terminal Bench 4.1 | 56.6 | **68.2** | 32.3 | 40.9 | 59.1 | 60.1 | 65.2 |
| SWE-Marathon v1.2 | **44.0** | 39.2 | 29.2 | 32.9 | 72.5 | 69.2 | 58.3 |
| SWE-SWEEP | **3.9** | 2.9 | 1.6 | 1.0 | 3.6 | 11.6 | 12.8 |
| Frontier SWE-v2 | **38.8** | 34.4 | 33.9 | 30.2 | 62.3 | — | 62.4 |
| ProgramBench | **40.0** | 31.5 | 29.1 | 19.0 | 65.0 | — | — |
| NL2Repo-Pro Bench | **44.3** | 40.3 | 37.7 | 30.6 | 61.7 | — | — |
| Vibe Code Bench v1.1.1 | **76.4** | 71.5 | 74.6 | 66.3 | 78.5 | 79.5 | 80.2 |
| Code++ (Internal) | **50.3** | 46.5 | 38.3 | 26.8 | 86.5 | 79.8 | 82.3 |
| Code Arena (WebDev) | **1725.0** | 1682.0 | 1661.0 | 1623.0 | 1818.0 | 1752.0 | 1759.0 |
| DesignArena (HTML) | **1440.0** | 1402.0 | 1361.0 | 1335.0 | 1445.0 | 1466.0 | 1437.0 |
| PMPP-Hard | 85.5 | **86.9** | 85.5 | 81.1 | 86.9 | — | 85.5 |
| Terminal Bench Science | **42.9** | 38.1 | 12.9 | 8.1 | 58.7 | 68.0 | 70.5 |
| FrontierCS 2 (FCI) | **46.6** | 32.0 | 26.1 | 34.0 | 53.0 | 52.5 | 56.3 |
| FrontierRSI v1.1 | **15.8** | 13.7 | — | — | 31.1 | 19.5 | 32.5 |
| Posttrain Bench v1.2 | **38.2** | 36.5 | 30.5 | 34.5 | 43.8 | — | 40.6 |
| RSI-Infra Bench | **22.5** | 10.0 | 14.2 | 13.8 | 40.0 | 22.2 | 43.2 |
| Agent Arena | **1194.0** | 1146.0 | 1104.0 | 1098.0 | 1350.0 | 1217.0 | 1313.0 |
| Vals Index v2.2 | **61.7** | 60.9 | 59.7 | 58.4 | 68.7 | 65.1 | 69.2 |
| GDPx v1.0 | 5.3 | **6.3** | 5.4 | 2.8 | 11.9 | 11.5 | 10.1 |
| OSWorld v2.1 | **80.0** | 79.6 | 69.3 | — | 81.8 | — | — |
| Analog Design Bench | **88.7** | 88.0 | 77.3 | 32.7 | 97.3 | 100.0 | 98.7 |
| Razavi-Bench | **94.3** | 84.8 | 77.3 | — | 97.7 | 92.7 | 97.5 |
| Finance Agent v2 | **66.7** | 61.5 | 62.9 | 65.0 | 67.9 | 58.9 | 68.6 |
| Vals Finance Index | **63.7** | 56.0 | 60.9 | 61.4 | 65.3 | 56.7 | 68.3 |
| Frontier Finance | **64.1** | 56.8 | 57.4 | — | 57.2 | 47.0 | 66.6 |
| Banker Tool Bench | **75.5** | 74.5 | 74.8 | — | 79.0 | 73.3 | 79.0 |
| EMB | **72.8** | 70.0 | 69.2 | 69.1 | 75.8 | 74.3 | 76.5 |
| Tax Agent Bench | **44.5** | 24.9 | 44.4 | 43.3 | 44.5 | 24.8 | 54.9 |
| YC-Bench (Net Worth) | **2.9M** | 2.4M | 1.7M | 1.6M | 2.9M | 1.4M | 3.4M |

> 图解：五大能力域 30 个基准的完整对比。加粗为全体对比模型最优，M4 拿下 27/30；其中 Coding、研究系统工程、通用 agent、芯片工程、金融商业全部领先 open-weight 对比组（仅 Terminal Bench 4.1、PMPP-Hard、GDPx 三个基准则由 Kimi K3.1 Pro 略高）。相对闭源前沿仍有差距（如 FrontierCode-AA 33.0 vs Fable 5.2 的 48.8），但 DesignArena、OSWorld、YC-Bench 等已逼近甚至追平 Claude Opus 5.5。

五个推理档位提供可预测的“算力换性能”梯度：Code++ 上 low→max 提升 18.3 分（1.5× token）、OSWorld 提升 10.6 分（1.9×）、Frontier Finance 提升 7.4 分（5.7×）。

![Figure 28](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/reasoning_effort_pareto.png)

> 图解：三个基准上分数 vs 输出长度随推理档位（low→max）的变化。两条曲线都单调：档位越高 token 越多、分数越高，用户可按任务价值在五个档位间做可预测的取舍。

## 真实任务验证：从代码到密码分析到芯片

基准之外，M4 在真实生产型任务上的演示更像“未来预告片”：

**代码驱动的 3D / 游戏 / 视频**。任务全部锚定真实参照物以便核验：石拱桥按建筑手册的 5m 跨径 + 0.38m 拱顶石建模并演示拆模过程；200 钩 Jacquard 织布机的交互模型逐卡驱动；FPS 游戏 Grey Tide 的集装箱碰撞体严格用 20 尺（6.058m）/40 尺（12.192m）外部长度；Mont Blanc 滑雪模拟器用 IGN lidar 地形，导出高程与 4m 源网格在 Vallée Blanche 路线 2,002 个采样点上中位误差 0.30m。

![Figure 29](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/case_studies_3d.png)

> 图解：石拱（A–C：木拱架支撑、合龙、拆架后成拱）与 Jacquard 织机（D–F：织机、选纬卡片、交织结果）两个 3D 案例的成品截图。

![Figure 30](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/case_studies_game.png)

> 图解：Grey Tide 的码头与仓库（A–B）；滑雪路线在测绘等高线图与游戏中的对照（C–D）；沿线 2,002 个匹配点的高程残差（E），中位绝对差 0.30m。

![Figure 31](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/posttraining/case_studies_code2video.png)

> 图解：Code2Video 案例。Marina Bay 连续 75 秒飞行穿越 7 种视觉风格（Canvas→CSS 3D 切换时建筑轮廓保持连续，C）；转向架悬置影片中同一仿真同时驱动 Blender 动画与叠加曲线（D–F），慢放至 1/8 倍速时三条弹簧迹线随三根轴依次过缝响应。

**自动密码分析**（内部安全 checkpoint）：对 CAESAR 冠军方案 COLM 实现仅两次加密查询的 nonce-respecting 伪造；对后量子签名 SBC-VOLE 单次签名 0.06s 恢复完整私钥；NSA 分组密码 ARADI 实用密钥恢复从 5 轮扩到 8 轮；首个 Waterfall（0.045s）与全轮 Blender-256（0.73s）实用碰撞；TII McEliece 挑战 94 个 Track-2 实例（55 个此前未破）以此前纪录 6,180×–43,400× 的速度求解；HAWK 全参数集攻击复杂度降 9.3–23.8 bit。所有目标均为未标准化方案/降轮变体/公开挑战，作者均已提前获知并公开验证脚本。

**真实仓库审计与风险收敛**。10 个生产级开源仓库（rdesktop、proftpd、grafana、django、rails 等 6 种语言生态），通过 24 轮穷尽扫描 + 人工分诊把 ground truth 从 198 个历史 CVE 扩到 **556 个已确认漏洞（含 358 个此前未记录）**。M4 在 Claude Code 里用一句无引导提示词单轮发现并修补 **48.2%+**（$F_2$ 52.4%），三轮独立运行（Pass@3）达 **70.9%+**。

**真实金融**。Finance-Last-Exam 基准（与一线金融机构共建）：116 文件、7,877 页数据室上一次自主运行产出三表 LBO 模型——1,078 行、3,846 个活公式、957 个跨表链接，独立重算零公式错误，十个自建完整性校验全过，两小时完成资深从业者数日的工作；IPO 尽调 150 文件、11,464 页，不到一小时交付 45 页、51 张数据表的分析报告；62 万行财险数据的全流程准备金与定价委员会材料（25 张表、55.7 万行、2 万+活公式，剔除 24.5 万诱饵行、识别 1.785 万条孤儿理赔、识破 10.0% 的诱饵佣金费率算出真实 10.47%），约 3 小时完成分析师一到两周的工作。

**真实芯片设计**。模拟侧：M4 直接操作 Empyrean PyAether 原生电路数据库，批量把 200 个开源模拟电路拓扑迁移成可仿真的原生原理图并闭环 DC/AC/瞬态验证。数字侧：与中科院计算所 ChipGPT 团队合作，从 MSA 论文出发完成专用稀疏注意力加速器的端到端实现——写 RTL 与 testbench、对照黄金模型位精确验证、走完七件套国产 EDA 全流程并在 ASAP7 7nm 上完成物理实现；在 AMD Alveo V80 与 VeriTiger-QV19P 两块 FPGA 上实测 **100MHz 闭时序、4,920 万测试向量位精确、单 32K 上下文注意力层 136μs**；FPGA 与 GPU 异构联跑还生成了带同步立体声的 960×544 视频——**模型设计的硬件反过来服务模型自己的推理**。

## 局限与展望

文章坦诚列了一批未解问题：预训练规模与专业域覆盖仍有很大余量；中期训练数据规模有限、各处理环节的评测覆盖不全；与闭源前沿在软件工程上仍有差距（FrontierCode-AA 33.0 vs 48.8）；推理投入与任务需求的匹配、产物与声明的一致性、专家任务中的细粒度控制仍需加强；benchmark 上的 computer-use 强不等于真实使用高效（多轮感知与推理开销让常规任务比人工还慢，Windows 桌面 harness 还会和用户抢焦点）；3D/视频生成中人物动物的真实感、复杂物理交互、AAA 级游戏整合仍是难点；科学能力覆盖处于早期；RL 数据与环境复杂度可继续 scale，且专家收敛后并不总能复现各专家的最佳 token 效率。

![Figure 32](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/MiniMax-M4-Scaling-Model-Intelligence-Under-Compute-Constraints/figures/intro/overview_v13.png)

> 图解：（回顾）M4 的全部故事可以浓缩进这张图——左边是智能上限（六个 agentic 基准 open SOTA），右边是效率下限（0.5× 显存、0.13× 算力追平 GB300），协同设计让两端同时成立。

用几句话收束全文：

- **MSA2 + MFlashKV**：共享 KV 的 MQA、16-token 细粒度块稀疏、4× 索引压缩与 2 层 lookahead，让 2.7T 模型的 KV cache 可以整体住进 SSD 而不损延迟——这是“算力受限下 scaling”的架构地基。
- **全栈协同**：从 Q/KV 比到功耗预算，从 1F1B 调度到 FP4 QAT，模型、kernel、调度、硬件四层互相咬合，把执行推到功耗墙，才有了昇腾 950DT 上 1,589 tps/chip 追平 GB300 的成绩。
- **RL scaling 三支柱**：MSynth 让任务供给无限、28 专家并行 + MOPD 近无损收敛（10%–15% GPU 小时收回 80% 专家差距）、Forge 把 rollout—训练闭环做成预测式生产系统——RL 只占预训练 21% 算力却持续带来最大幅能力增益。
- **能力广度**：30 个基准 27 个最佳，外加密码分析、仓库审计、机构级金融交付、7nm 芯片流片级设计等真实任务验证。
- **尚待跨越**：与闭源前沿的工程差距、真实 computer-use 的交互效率、长程执行的可靠性，都是下一阶段的攻关方向。

展望一句：M4 在所有训练阶段都没有出现饱和迹象，配合跨异构硬件的高效训练能力，“继续 scale”不再取决于你手里有没有最新款 GPU——这或许是这篇文章给行业最大的启发。

> 本文参考自 [MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484v1)