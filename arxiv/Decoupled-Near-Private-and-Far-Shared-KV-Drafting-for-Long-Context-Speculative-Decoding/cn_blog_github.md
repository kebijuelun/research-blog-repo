# Bifocal：近私有环、远共享目标 KV 的长文起草

长上下文投机解码（Speculative Decoding）里，草稿模型（drafter）想猜得准，就需要看到远处的上下文；但维护一份完整草稿 KV 缓存，又会随序列长度线性吃掉 GPU 显存，挤压并发请求。美团 LongCat 团队的这篇工作给出了一个直接的分工：近处上下文放进固定大小的私有环形缓存，远处上下文按目标模型（target）某一层的注意力分数，直接从目标模型的 GPU KV 缓存里零拷贝读取。针对 GQA 目标中私有近处 KV 与目标远处 KV 子空间不一致导致的远端注意力塌陷，作者进一步提出 Bifocal-Anchor，用目标 KV 基底加零初始化局部残差对齐两者。在 $128\text{K}$ 长度下，两种方案将私有草稿 KV 减少 **99.6%–99.9%**（GQA 方案从 $2.50\,\text{GiB}$ 降到 $10.31\,\text{MiB}$，MLA 方案仅 $1.74\,\text{MiB}$），同时保持自回归模型的完整并发容量，草稿 KV 初始化延迟降低超过 $30\times$。

## 背景：长上下文投机解码的草稿 KV 困局

投机解码的核心逻辑很熟悉：让一个轻量草稿模型一次提出多个候选 token，再由大目标模型并行验证，验证通过几个就提交几个，输出分布与目标模型自回归（AR）解码严格一致。近年的 DFlash 用块扩散（block diffusion）一次前向生成整段掩码草稿，DSpark 再叠加轻量 Markov 条件头提升块内联合提议质量，单轮提交 token 数（平均接受长度 $\tau$）因此明显提高。

问题在于，当上下文来到 $32\text{K}$、$128\text{K}$ 甚至更长时，瓶颈从“猜得准不准”转向“草稿状态放不放得下”。一个五层 BF16 GQA 草稿模型（$8$ 个 KV 头、维度 $128$）在 $128\text{K}$ 下要为每个请求保存 $2.50\,\text{GiB}$ 私有 KV。对 Qwen3-8B 来说，这相当于目标模型自身 $18.0\,\text{GiB}$ KV 的 $13.9\%$。而当目标模型本身采用 MLA（Multi-head Latent Attention，多头潜在注意力）或混合线性注意力压缩状态时，情况更极端：LongCat-Flash-Lite 在 $128\text{K}$ 的目标 KV 只有 $3.94\,\text{GiB}$，一份全量 GQA 草稿缓存甚至会反超目标状态本身。

现有路线大致卡在两端：

- **固定窗口或滑动窗口（SWA）**：私有显存是 $O(1)$，但窗口外的证据直接丢弃，长程检索任务接受率受损。DSpark 在本文对比中采用 $1{,}040$ 槽窗口，每个 $128\text{K}$ 请求仍需 $20.31\,\text{MiB}$。
- **全历史私有草稿 + 检索**：以免训练的 HiDraft 为代表，从 $O(L)$ 私有草稿 KV 中检索相关页。放在 GPU 上会挤占目标 KV 的并发空间；卸载到主机内存（Host DRAM）则要付出锁页内存和每轮 Host-to-Device 传输开销。
- **直接复用目标 KV**：GliDe、LongSpec 对完整 $O(L)$ 目标前缀做交叉注意力，带宽和注意力宽度不受控；DFly2 共享目标状态、不维护私有局部 KV，但近期 token 也只能依赖冻结的目标表示，缺少私有局部微调能力。

![Bifocal Pareto 前沿](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Decoupled-Near-Private-and-Far-Shared-KV-Drafting-for-Long-Context-Speculative-Decoding/figures_v3/fig0_pareto.png)

> 图解：横轴是 $128\text{K}$ 下单个请求占用的私有草稿 KV（无论放在 GPU 还是主机内存），纵轴是 Qwen3-8B 在 5-Bench 上的平均接受长度。虚线连接了 Pareto 前沿上的 DFly2 与 Bifocal-Anchor：Bifocal-Anchor 只用 $10.31\,\text{MiB}$ 私有 KV，就在接受长度和私有显存两个维度上同时压过维护 $2.50\,\text{GiB}$ 全量历史的 HiDraft (DSpark)。

可以看到，行业缺的是一个同时满足“私有存储 $O(1)$、注意力宽度有界、还能按需读到远处证据”的草稿架构。Bifocal 正是从这个缺口切入。

## 核心方法：近私有与远共享的统一 Softmax

Bifocal 面向冻结的自回归目标模型 $\mathcal{T}$ 和一个 $N_d$ 层并行块扩散草稿模型 $\mathcal{D}$。每一轮草稿块 $\mathcal{B}_{\text{draft}}$ 包含 $\gamma$ 个位置：位置 $t$ 处一个待验证的 anchor token，加上 $\gamma-1$ 个掩码槽位。它把注意力上下文切成互不重叠的三段，放进同一个 Softmax 里归一化：

$$
\mathcal{C}_t = \underbrace{\mathcal{S}_{\text{sink}} \cup \mathcal{W}_{\text{local}}}_{\text{Near } O(1)\,(\le N_{\text{near}})}
\cup
\underbrace{\mathcal{R}_{\text{far}}}_{\text{Far }(\le N_{\text{far}})}
\cup
\underbrace{\mathcal{B}_{\text{draft}}}_{\gamma\text{ draft}}
$$

其中 $N_{\text{near}} = N_{\text{sink}} + N_{\text{loc}}$，与序列长度 $L$ 完全无关。本文所有实验统一取 $N_{\text{sink}}=16$、$N_{\text{loc}}=512$（即 $N_{\text{near}}=528$）、$N_{\text{far}}=496$。

### O(1) 近环：只留 sinks 和最近 512 个 token

近场私有缓存是一个定长环形缓冲（ring buffer），分两部分：

- **Attention sinks**：前 $N_{\text{sink}}$ 个已提交位置（$p < N_{\text{sink}}$）永久保留在 $\mathcal{S}_{\text{sink}}$，稳住注意力分布的“锚点”。
- **局部滑窗**：此后每个位置 $p \ge N_{\text{sink}}$ 原地覆盖槽位 $N_{\text{sink}} + ((p - N_{\text{sink}}) \bmod N_{\text{loc}})$，因此有效近场槽位数始终是 $\min(t, N_{\text{near}})$。

每轮验证接受 $k \in [0, \gamma-1]$ 个草稿 token 后，pending anchor 加上这 $k$ 个被接受 token（最多 $\gamma$ 行，拒绝位置和 EOS 之后的位置会被掩码）通过一次捕获好的 $\gamma$ 行 append 写入环中；目标模型给出的修正 token 或额外 bonus token 成为下一轮 pending anchor。私有近场显存因此锁死在 $N_{\text{near}}$ 个槽位，prefill 后也只需写这 $528$ 个槽位，不必物化整段提示词的草稿 KV。

### 远场零拷贝：用目标层注意力分数挑远处 KV

当 $t \le N_{\text{near}}$ 时还没有“远处”，$\mathcal{R}_{\text{far}} = \emptyset$。当 $t > N_{\text{near}}$ 时，候选远场位置限定在 $[N_{\text{sink}},\, t - N_{\text{loc}})$，保证与近环严格不相交。

挑选谁进入 $\mathcal{R}_{\text{far}}$ 不需要额外训练一个索引器，而是直接借用目标模型指定信号层 $\ell_{\text{sig}}$ 的注意力质量：把最近最多 $q$ 个已提交 query 在因果掩码下、跨 query heads 求和的注意力权重累加起来，分数越高的历史位置越值得草稿模型看。根据目标 KV 的组织方式有两种粒度：

- **页级选择**：从 $N_{\text{sink}}$ 开始按固定 $P$ 个 token 一页排名，取 top 页，并对排名最低的一页做裁剪，使总数恰好不超过 $N_{\text{far}}$（LongCat-Flash-Lite 使用 $P=64$）。
- **token 级选择**：直接对单个历史位置打分排序，平分按源位置打破平局（Qwen3 采用这种方式）。

选中的最多 $N_{\text{far}}$ 个槽位按时间先后顺序，直接从目标模型已经在 GPU 上的 KV 池原地读取，不保存任何私有副本。随后对 $[\mathcal{S}_{\text{sink}}, \mathcal{R}_{\text{far}}, \mathcal{W}_{\text{local}}, \mathcal{B}_{\text{draft}}]$ 整体做紧凑的 **Re-RoPE**（重排 RoPE 位置编码），把本来散布在几十万 token 里的远端证据压缩进一个连续相对位置窗口，窗口总长最多 $N_{\text{near}} + N_{\text{far}} + \gamma = 1{,}024 + \gamma$。

### 摊薄检索开销：信号环与刷新步长

直接读目标 KV 省下了显存，但“怎么选出这 $496$ 个位置”本身也有计算成本。论文针对稀疏信号层和稠密目标分别给了缓存机制：

- **稀疏信号层的增量信号环**：如果信号层 $\ell_{\text{sig}}$ 本身每个 query 只关注最多 $K_{\text{idx}}$ 个 key（稀疏注意力），每个请求只需维护一个 $q$ 槽小环，缓存最近 $q$ 个已提交 query 各自选出的 key 索引和按 head 求和的注意力权重，显存仅 $O(q K_{\text{idx}})$。每轮验证后只有新提交的最多 $\gamma$ 个 token 需要重算并覆盖 $p \bmod q$ 处的条目。远场打分只需在这 $q K_{\text{idx}}$ 个缓存条目上聚合，把精确逐轮（$s=1$）打分开销从 $\Theta(qL)$ 降到 $O(q K_{\text{idx}})$。
- **稠密目标的刷新步长 $s$**：在稠密目标上给 $q$ 个 query 打分要扫描前缀，每轮成本为 $\Theta(qL)$。为此可以缓存已选出的远场索引表 $\mathcal{R}_{\text{far}}$（最多 $N_{\text{far}}$ 个整数），每隔 $s$ 轮验证才刷新一次，平均打分成本降到 $\Theta(qL/s)$。这里有个很干净的性质：因为 $t$ 单调递增，在 $t_0$ 时刻选中的位置 $i$ 满足 $N_{\text{sink}} \le i < t_0 - N_{\text{loc}}$，到后续 $t > t_0$ 时自然仍满足 $i < t - N_{\text{loc}}$。所以旧索引表无需重新过滤，就自动与近环不相交且保持时间顺序。

![Bifocal 与 Bifocal-Anchor 架构](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Decoupled-Near-Private-and-Far-Shared-KV-Drafting-for-Long-Context-Speculative-Decoding/figures_v3/fig1_teaser.png)

> 图解：(a) Bifocal 的上下文布局：左侧是 $16$ 个 attention sinks 加 $512$ 个近期 token 组成的私有近环（共 $528$ 槽），中间是从目标缓存零拷贝读取的最多 $496$ 个远端目标槽位，右侧是 $\gamma$ 个草稿块位置，末端接 DSpark 式 Markov 头；所有位置经紧凑 Re-RoPE 后进入统一注意力。(b) GQA 版本 Bifocal-Anchor 在目标 KV 基底上叠加零初始化的局部私有残差，并用融合 Triton kernel 把近处分支和远处分支的输出通过在线 log-sum-exp 合并。

这个设计的聪明之处在于把“局部连续性”和“全局证据”拆给两种来源：局部上下文变化快、对草稿隐状态敏感，适合放在可学习的私有环里；远处上下文主要是被检索的证据，目标模型自己已经算好了 KV，没必要让草稿模型再抄一份。

## 从 MLA 到 GQA：为什么直接拼接会失效

在 MLA 目标上，事情很简单。目标 KV 本身就是压缩后的潜在向量（latent），维度为 $d_{\text{lat}}$。一个 $N_d$ 层 MLA 草稿模型可以直接把融合隐状态映射进目标的压缩潜在布局，让近场私有 latent 和远场目标 latent 在同一个空间里进同一个 Softmax，私有存储仅为 $O(N_d N_{\text{near}} d_{\text{lat}})$，对应 LongCat-Flash-Lite 上每请求 $1.74\,\text{MiB}$。

但 MLA 路线有两个边界。第一，latent 维度较宽（本文 $d_{\text{lat}} = 512 + 64 = 576$），每轮又有 $B\gamma$ 个并行草稿 query 同时做注意力，批大小 $B$ 一大，注意力 FLOPs 容易让草稿端变成计算受限（compute-bound）。第二，也是更本质的限制：**直接把私有近场 KV 和目标远场 KV 混在一起能成立，是因为 MLA 共享同一个压缩潜在空间**。换到 GQA 目标，每个 head 各自存 $(K,V)$，草稿模型独立学习的私有 KV 投影子空间与目标模型的 KV 子空间对不上。

作者测试了两种不加锚点的自然融合基线。设近处加草稿块区域的注意力输出和自然对数归一化因子为 $(O_n, \Lambda_n)$，远处区域为 $(O_f, \Lambda_f)$：

- **SepGate**：近场和远场各算一次 Softmax，再用可学习的 $\tanh$ 残差门把远场输出加回去，即 $O = O_n + \tanh(g) \odot O_f$。门控一旦在早期训练里被压小，远场分支就很难再被激活。
- **JointLSE**：去掉门控，把两个区域放进同一个联合 Softmax，通过合并对数归一化因子 $Z = \operatorname{logaddexp}(\Lambda_n, \Lambda_f)$ 做归一化，但近处 KV 仍留在未对齐的私有子空间。

直觉上 JointLSE 没有门控，远场应该更容易竞争；实测却出现了**最后一层远场注意力塌陷（final-layer far-attention collapse）**。原因在于早期监督偏好局部 key：训练初期只要抬高近处加草稿块的对数归一化因子 $\Lambda_n$，远场注意力份额 $\sigma(\Lambda_f - \Lambda_n)$ 就会被指数级压低。最终草稿层分给远端 key 的注意力质量只剩 **$1.23\%$（Qwen3-4B）** 和 **$4.19\%$（Qwen3-8B）**。此时就算目标层把远端页面选得再准，草稿模型最后一层也几乎不看它们，选择器形同虚设。

## Bifocal-Anchor：在目标基底上学局部残差

Bifocal-Anchor（下文表格记作 $\text{Bifocal}^{\ast}$）的思路是：既然冲突来自“私有子空间”和“目标子空间”不一致，那就别各起炉灶——把近场 KV 也锚定到目标基底上，只允许模型在目标基底之外学一个从零起步的小修正量。

### 共享基底与零初始化残差

每个草稿层 $\ell \in \{0, \dots, N_d-1\}$ 配对冻结目标层 $m_\ell$。对目标 key，先做逆 RoPE（同时反转源位置旋转和 YaRN 幅度缩放），去掉原位置编码；再经过逐 head 适配矩阵 $W_K^{(\ell)}, W_V^{(\ell)} \in \mathbb{R}^{H_{\text{kv}} \times d \times d}$ 投影。以行向量记：

$$
K_{\text{sh}}^{(\ell)} = \text{RoPE}^{-1}(K_{\mathcal{T}}^{(m_\ell)}) W_K^{(\ell)},\quad
V_{\text{sh}}^{(\ell)} = V_{\mathcal{T}}^{(m_\ell)} W_V^{(\ell)}
$$

这里特意省略了额外的 $V$-RMSNorm，以保留第 $0$ 步的 value 范数。远场位置 $i \in \mathcal{R}_{\text{far}}$ 按需即时计算这份投影；近场位置 $j \in \mathcal{S}_{\text{sink}} \cup \mathcal{W}_{\text{local}}$ 则缓存融合后的结果：

$$
K_{\text{near}, j}^{(\ell)} = K_{\text{sh}, j}^{(\ell)} + \alpha_K^{(\ell)} \odot \Delta K_{\text{priv}, j}^{(\ell)},\quad
V_{\text{near}, j}^{(\ell)} = V_{\text{sh}, j}^{(\ell)} + \alpha_V^{(\ell)} \odot \Delta V_{\text{priv}, j}^{(\ell)}
$$

其中 $\Delta K_{\text{priv}}, \Delta V_{\text{priv}}$ 由草稿模型融合隐状态投影得到，$\alpha_K^{(\ell)}, \alpha_V^{(\ell)}$ 是 FP32 存储的零初始化缩放系数（可按通道取 $\mathbb{R}^{H_{\text{kv}}\times d}$，也可按 head 取 $\mathbb{R}^{H_{\text{kv}}}$ 再沿 $d$ 广播）。

初始时刻 $W_K = W_V = I_d$ 且 $\alpha_K = \alpha_V = 0$，意味着第 $0$ 步近场和远场 key 精确落在同一个目标坐标系里，远端 key 不会因为坐标系错位而在一开始就输掉竞争。随着端到端训练推进，共享适配器 $W_K, W_V$ 和局部残差分支一起微调：目标基底负责“对齐”，私有残差负责保留草稿模型自己的局部表达。私有存储固定为 $O(N_d N_{\text{near}} H_{\text{kv}} d)$，与 $L$ 无关；推理时若把 $\alpha_K, \alpha_V$ 置零，就能在不改动环形缓存结构的情况下消融私有残差分支。

### 融合 Triton 内核与在线合并

远场分支和近场分支最终仍在同一个 Softmax 归一化下合并。内核分别为两支算出自然对数归一化因子 $\Lambda_n, \Lambda_f$ 与分支内归一化输出 $O_n, O_f$，再合并：

$$
\begin{aligned}
Z &= \operatorname{logaddexp}(\Lambda_n, \Lambda_f), \\
O &= e^{\Lambda_n - Z} O_n + e^{\Lambda_f - Z} O_f
\end{aligned}
$$

当 $\mathcal{R}_{\text{far}} = \emptyset$ 时直接返回 $O_n$。融合 Triton kernel 在寄存器里完成远场目标槽位 gather、$\text{RoPE}^{-1}$（含 YaRN 幅度逆变换）、$W_K$ 投影和紧凑 Re-RoPE，避免写出中间大张量。另一个关键优化是 **late value projection**：利用矩阵乘法结合律，先做注意力加权再投 $W_V$，即

$$
\sum_j a_{ij}(V_j W_V) = \left(\sum_j a_{ij} V_j\right) W_V
$$

这把每个 KV head 需要做 $W_V$ 投影的行数从 $496$ 降到 $16 \times (32/8) = 64$，满占用下减少 $7.75\times$（$128$ 槽时也有 $2\times$）。附录数值校验显示，在长度 $512$、$529$、$764$、$4{,}096$、$131{,}072$（含/不含近场残差）下，融合实现相对 FP32 参考的最大绝对误差为 FP32 下 $5.96\times10^{-7}$、BF16 最终转换前 $1.39\times10^{-3}$，value 投影恒等式误差不超过 $4.47\times10^{-7}$，与非融合输出一致。

## 实验设置与主结果

论文在两类注意力架构的目标模型上验证：

- **LongCat-Flash-Lite（68.5B-A3B，带稀疏注意力的 MLA）**：三层 MLA 草稿模型（$N_d=3$，$d_{\text{lat}}=512+64$，BF16 下 $1.74\,\text{MiB}$/请求）从零随机初始化训练，在打包的 $128\text{K}$ 序列上训练，草稿块 $\gamma=8$，不使用 Markov 头。它读取目标第 $\{10,12,13\}$ 层的特征，用目标第 $14$ 层（$\ell_{\text{sig}}=14$）对最近 $q=8$ 个已提交 query 的注意力质量做 $P=64$ token 页级排序。生产部署为八卡 DP8 attention + EP8（$\text{attn\_tp}=1$）。
- **Qwen3-4B / Qwen3-8B（GQA）**：五层草稿模型（$N_d=5$，$H_{\text{kv}}=8$，$d=128$，BF16 下 $10.31\,\text{MiB}$/请求）分别配对目标层 $m_\ell \in \{1,9,17,25,33\}$，在目标第 $17$ 层跨 $32$ 个 query heads 做 token 级远场选择。草稿块 $\gamma=16$，带 rank-$256$ Markov 头。残差缩放 $\alpha_K, \alpha_V$ 在 4B 上按通道、在 8B 上按 head。关闭 thinking，超过 $32\text{K}$ 使用 factor 为 $4$ 的 YaRN，有界草稿统一用紧凑 Re-RoPE。所有 Qwen3 草稿均从零随机初始化，在过滤后的 PerfectBlend 轨迹与重新生成的 LongAlign-10k 文档（$8\text{K}$–$64\text{K}$ token，占训练 token 的 $32.4\%$）混合数据上按相同计划训练。

评测指标主要是平均接受长度 $\tau$（单请求在 greedy $T=0$ 下生成至 EOS 或 $512$ token，不计 prefill 和初始化）以及并发解码吞吐。基准分两组：**5-Bench** 包含 RULER、MRCR、AgentLongBench（ALB）、MemoryAgentBench（MemA）在 $32\text{K}$/$64\text{K}$/$128\text{K}$ 长度桶的任务，外加原生长度（约 $3.8\text{K}$–$8.1\text{K}$ token）的多轮工具调用历史 BFCL-v3；**3-Long**（$16\text{K}$–$128\text{K}$）包含 LongBench v2（LB-v2）、RepoBench-P（Repo）和 GovReport（GovRep）。基线包括 DFlash（Qwen3 上为全量私有历史，LongCat 上为 $1{,}040$ 槽窗口）、DSpark（$1{,}040$ 槽窗口）、共享目标 KV 的 DFly2，以及免训练检索的 HiDraft（在冻结的 DFlash 或 DSpark 权重上做第 $14$ 或第 $17$ 层检索，不额外训练）。Qwen3 上除 DFlash 外均使用 rank-$256$ Markov 头。

### MLA 结果：LongCat-Flash-Lite

下表在八卡 DP8 attention + EP8 下测得。集群吞吐在 KV 池比例（pool fraction）为 $0.50$、零回退（zero retractions）下统计：5-Bench-64 所有方法对齐并发 $B=48$；PublicLong-64（$64\text{K}$–$128\text{K}$）取各方法能稳定支持的最大批大小，GPU HiDraft 因 KV 页上限只能到 $B=72$，其余方法可到 $B=96$。Host HiDraft 的草稿 KV 放在锁页主机内存，另加 $20.00\,\text{MiB}$ GPU 暂存。

| 方法 | 注意力类型 | Mean Accept. 5-Bench | 5-Bench-64 集群 tok/s ($\times$AR) | PublicLong-64 集群 tok/s ($\times$AR) | 私有草稿 KV（每 $128\text{K}$ 请求） |
| --- | --- | --- | --- | --- | --- |
| Target AR | --- | 1.00 | 4,419.62 (1.00$\times$) | 7,670.30 (1.00$\times$) | --- |
| DFlash | GQA (SWA) | 3.77 | 7,224.73 (1.63$\times$) | 10,651.81 (1.39$\times$) | 20.31 MiB |
| DFly2 | MLA (共享) | 5.40 | 8,029.94 (1.82$\times$) | 11,712.95 (1.53$\times$) | --- |
| **Bifocal** | MLA (混合) | **5.64** | **8,578.04 (1.94$\times$)** | **12,281.01 (1.60$\times$)** | **1.74 MiB** |
| HiDraft (DFlash, GPU) | GQA (检索) | 5.51 | 8,371.55 (1.89$\times$) | 11,062.64 (1.44$\times$) | 2.50 GiB |
| HiDraft (DFlash, Host) | GQA (检索) | 5.51 | 7,576.29 (1.71$\times$) | 11,090.30 (1.45$\times$) | 2.50 GiB（主机锁页内存 + 20.00 MiB GPU 暂存） |

结果有三个值得注意的点：

1. **接受率最高且私有 KV 最小**：Bifocal 的 5-Bench 平均接受长度 $5.64$ 超过全量历史的 GPU HiDraft（$5.51$）和 DFly2（$5.40$），私有草稿 KV 却比 GPU HiDraft 少 $99.9\%$（$1.74\,\text{MiB}$ 对 $2.50\,\text{GiB}$）。相对 HiDraft 提升最大的场景是 $128\text{K}$ 多轮检索。
2. **省下的显存直接变成并发容量**：在池比例 $0.50$ 下，Bifocal 每卡保留的目标 KV 槽位比 GPU HiDraft 多 $51.8\%$（每 rank 目标容量 $1{,}172{,}032$ 槽对 $771{,}968$ 槽）。这让 Bifocal 在 PublicLong-64 上跑到 $B=96$，而 GPU HiDraft 被卡在 $B=72$，集群解码吞吐因此高出 $11.0\%$（达 Target AR 的 $1.60\times$）。
3. **比卸载到主机内存更划算**：把 HiDraft 放到 Host DRAM 虽然恢复了 $B=96$，但整个集群要消耗 $177.4\,\text{GiB}$ 锁页内存；即便并发数相同，Bifocal 仍比 Host HiDraft 快 $10.7\%$。在池比例 $0.55$、$0.70$ 以及同批大小对照下，Bifocal 对 GPU HiDraft 和 Host HiDraft 的优势同样保持（正文汇总：池比例 $0.55$ 下峰值吞吐比 GPU HiDraft 高 $10.4\%$；5-Bench-64 上 $s=1$ 时高 $2.4\%$–$3.9\%$）。

### GQA 结果：Qwen3-4B 与 Qwen3-8B

下表为 $s=1$、贪心解码下的平均接受长度 $\tau$。每列在有界 KV 方法中的最优值加粗；横线下方是线性增长 KV 的参考方法。Draft KV 按每个 $128\text{K}$ 请求的逻辑私有历史计。

| 目标与方法 | 注意力 | RULER | MRCR | ALB | MemA | BFCL | 5-Bench Avg | LB-v2 | Repo | GovRep | 3-Long Avg | 草稿 KV |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-4B DSpark | GQA (SWA) | 2.93 | 2.03 | 2.83 | 2.24 | 2.09 | 2.28 | 2.27 | 3.02 | 2.07 | 2.36 | 20.31 MiB |
| Qwen3-4B DFly2 | GQA (共享) | 2.87 | 2.25 | 3.20 | 2.18 | 2.06 | 2.44 | 2.26 | 2.60 | 2.12 | 2.30 | --- |
| **Qwen3-4B Bifocal$^{\ast}$** | GQA (Anchor) | **3.30** | **2.37** | **3.44** | **2.26** | **2.17** | **2.61** | **2.41** | **3.01** | **2.24** | **2.49** | **10.31 MiB** |
| Qwen3-4B DFlash | GQA (全量) | 2.90 | 2.29 | 3.16 | 2.16 | 2.20 | 2.47 | 2.25 | 3.06 | 2.10 | 2.38 | 2.50 GiB |
| Qwen3-4B HiDraft (DSpark) | GQA (检索) | 3.36 | 2.29 | 3.48 | 2.27 | 2.19 | 2.56 | 2.44 | 3.15 | 2.24 | 2.53 | 2.50 GiB |
| Qwen3-8B DSpark | GQA (SWA) | 3.19 | 2.06 | 2.81 | 2.33 | 1.92 | 2.32 | 2.24 | 2.68 | 2.03 | 2.27 | 20.31 MiB |
| Qwen3-8B DFly2 | GQA (共享) | 3.19 | 2.28 | 2.86 | 2.17 | 1.91 | 2.46 | 2.18 | 2.35 | 2.00 | 2.16 | --- |
| **Qwen3-8B Bifocal$^{\ast}$** | GQA (Anchor) | **3.62** | **2.39** | **3.22** | **2.36** | **2.11** | **2.65** | **2.41** | **2.83** | **2.16** | **2.42** | **10.31 MiB** |
| Qwen3-8B DFlash | GQA (全量) | 3.03 | 2.15 | 2.87 | 2.21 | 2.03 | 2.37 | 2.19 | 2.70 | 1.99 | 2.24 | 2.50 GiB |
| Qwen3-8B HiDraft (DSpark) | GQA (检索) | 3.57 | 2.33 | 3.12 | 2.37 | 2.02 | 2.59 | 2.39 | 2.76 | 2.15 | 2.39 | 2.50 GiB |

Bifocal$^{\ast}$ 在两个模型规模上都是**有界 KV 草稿模型里的最强项**：4B 和 8B 的 5-Bench 平均值分别达到 $2.61$ 和 $2.65$（DSpark 为 $2.28$ 和 $2.32$，DFly2 为 $2.44$ 和 $2.46$），3-Long 平均值达到 $2.49$ 和 $2.42$，而私有 KV 只有 $10.31\,\text{MiB}$，比全量历史少 $99.6\%$，也不到 DSpark $20.31\,\text{MiB}$ 窗口的一半。

更有说服力的是它跟 $2.50\,\text{GiB}$ 全量历史方法的对比。在 Qwen3-8B 上，Bifocal$^{\ast}$ 在 RULER、MRCR、ALB、BFCL-v3、LB-v2、Repo、GovRep 以及两个套件平均值上都超过了包括 DFlash 和 HiDraft (DSpark) 在内的所有基线（仅 MemA 单项 $2.36$ 略低于 HiDraft 的 $2.37$），整体 5-Bench 平均 $2.65$ 对 HiDraft 的 $2.59$。在 Qwen3-4B 上，它在贪心解码下于 MRCR（$2.37$ 对 $2.29$）和 5-Bench 均值（$2.61$ 对 $2.56$）反超免训练的 HiDraft (DSpark)。

## 消融与机制分析：远端注意力为什么回来了

解决了对齐问题之后，下一个问题是：接受率提升到底来自目标层选得准、近场私有残差，还是 Re-RoPE 和 Markov 头？论文分别做了不重训练的推理时扰动和同配置重训练的基线对照。

### MLA 消融：Re-RoPE 与注意力质量选择缺一不可

下表固定 LongCat-Flash-Lite 训练好的 Bifocal 检查点与 $528+496$ 槽预算，在 TP8、$s=1$ 下测试（因此基准行 $\tau$ 与 DP8 表的 $5.64$ 略有差异，这是约简顺序不同所致）。w/o Re-RoPE 去掉远端目标 key 的位置重编码、只保留局部旋转；w/ Raw1K 把第 $14$ 层注意力质量页选择换成目标原生稀疏注意力索引器的 logits。

| MLA 变体 | 5-Bench $\tau$ | 3-Long $\tau$ | 5-Bench tok/s |
| --- | --- | --- | --- |
| **Bifocal** | **5.69** | **2.77** | **556.61** |
| w/o Re-RoPE | 3.47 | 2.51 | 335.68 |
| w/ Raw1K | 5.53 | **2.77** | 522.94 |

去掉紧凑 Re-RoPE 后，5-Bench $\tau$ 从 $5.69$ 崩到 $3.47$，单请求解码吞吐从 $556.61$ tok/s 掉到 $335.68$ tok/s。这很好理解：选中的远端页原本相隔几万 token，如果保留原始位置或错误间距，近环和远端槽位在 RoPE 下会出现位置断层或相对位置失真；压成连续窗口才能让草稿注意力正常检索。而把选择信号换成原生索引器 logits（Raw1K），5-Bench 吞吐下降 $6.0\%$（$522.94$ 对 $556.61$ tok/s），说明跨 head 汇总的注意力质量比原生索引器 logits 更适合做草稿选择信号。

### GQA 消融：每一项组件都在做贡献

下表所有行都保持 $10.31\,\text{MiB}$ 私有预算（$528$ 近场槽 + $496$ 远场槽）。前四行（含基准）直接取主表训练好的检查点做推理时消融：w/ Random Far 用均匀随机远端槽替换第 $17$ 层 top-$N_{\text{far}}$ 选择；w/o Near Residual 把 $\alpha_K, \alpha_V$ 置零，近场只剩共享目标基底；w/o Markov Head 在输出端关掉 rank-$256$ Markov 头（不改变注意力本身）。最后两行则按相同数据、训练计划和选择器从零重训练 SepGate 与 JointLSE。Final Far 指 5-Bench 上最后一个草稿层（layer 4）首个块分给远端 key 的注意力质量百分比。

| GQA 消融变体 | RULER | MRCR | ALB | MemA | BFCL | 5-Bench Avg | LB-v2 | Repo | GovRep | 3-Long Avg | Final Far (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **4B Bifocal$^{\ast}$** | **3.30** | **2.37** | **3.44** | **2.26** | **2.17** | **2.61** | **2.41** | 3.01 | **2.24** | **2.49** | 24.03 |
| 4B w/ Random Far | 2.84 | 1.74 | 2.55 | 2.24 | 2.00 | 2.03 | 2.20 | 2.81 | 2.00 | 2.27 | --- |
| 4B w/o Near Residual | 2.47 | 2.04 | 2.63 | 1.97 | 1.81 | 2.17 | 2.00 | 2.22 | 1.90 | 2.02 | --- |
| 4B w/o Markov Head | 2.42 | 1.97 | 2.54 | 1.69 | 2.01 | 2.07 | 1.92 | 2.57 | 1.84 | 2.04 | 24.03 |
| *4B 重训练：Naive SepGate* | 3.20 | 2.14 | 3.15 | 2.25 | 2.11 | 2.41 | 2.34 | **3.02** | 2.15 | 2.43 | 分离 Softmax |
| *4B 重训练：Naive JointLSE* | 2.88 | 1.95 | 2.70 | **2.26** | 2.02 | 2.20 | 2.25 | 2.92 | 2.05 | 2.33 | 1.23 |
| **8B Bifocal$^{\ast}$** | **3.62** | **2.39** | **3.22** | **2.36** | **2.11** | **2.65** | **2.41** | **2.83** | **2.16** | **2.42** | 29.08 |
| 8B w/ Random Far | 3.18 | 1.85 | 2.85 | 2.32 | 2.02 | 2.17 | 2.22 | 2.66 | 2.00 | 2.24 | --- |
| 8B w/o Near Residual | 2.50 | 1.91 | 2.36 | 1.92 | 1.71 | 2.05 | 1.90 | 1.98 | 1.77 | 1.87 | --- |
| 8B w/o Markov Head | 2.53 | 2.03 | 2.55 | 1.83 | 1.91 | 2.15 | 1.92 | 2.48 | 1.77 | 1.99 | 29.08 |
| *8B 重训练：Naive SepGate* | 3.26 | 2.11 | 2.93 | 2.35 | 1.96 | 2.38 | 2.27 | 2.67 | 2.04 | 2.28 | 分离 Softmax |
| *8B 重训练：Naive JointLSE* | 3.27 | 2.05 | 2.84 | 2.30 | 1.90 | 2.32 | 2.26 | 2.65 | 2.02 | 2.27 | 4.19 |

三组信息拼在一起，因果链非常清楚：

- **远端选择真的被用上了**：把目标层选出的远端换成随机远端，4B 的 5-Bench $\tau$ 从 $2.61$ 掉到 $2.03$（成对差值 $\Delta\tau = +0.57$），8B 从 $2.65$ 掉到 $2.17$（$\Delta\tau = +0.47$）。反过来，在 Naive JointLSE 上做同样的随机替换，$\Delta\tau$ 只有 $-0.002$（4B）和 $-0.001$（8B）——模型根本没在看远端，随机不随机自然无所谓。
- **共享基底和私有残差是互补的，不是二选一**：推理时把近场残差清零（$\alpha_K=\alpha_V=0$），5-Bench 均值掉到 $2.17$（4B）和 $2.05$（8B），比随机远场的伤害还大。说明光对齐到目标基底还不够，草稿模型仍需要私有局部残差来表达近期上下文里的草稿特有信息。
- **重训练的未对齐基线全面落后**：Naive JointLSE 重训后 5-Bench 只有 $2.20$（4B）和 $2.32$（8B），基本没比滑动窗口 DSpark（$2.28$ / $2.32$）好；SepGate 稍好（$2.41$ / $2.38$），但仍明显低于 Bifocal$^{\ast}$。而 Bifocal$^{\ast}$ 的最终层远端注意力质量在三个 epoch 训练里始终保持在 **$22\%$ 以上（4B）** 和 **$27\%$ 以上（8B）**，终值分别为 $24.03\%$ 和 $29.08\%$，不再塌陷。

![双源子空间锁定与接受率分析](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Decoupled-Near-Private-and-Far-Shared-KV-Drafting-for-Long-Context-Speculative-Decoding/figures_v3/fig3_dual_subspace_lockin.png)

> 图解：在 5-Bench 上对比远端注意力与接受率。(a)、(b) 横轴为草稿层（直到第 $4$ 层），纵轴为第一个草稿块分配给远端 key 的平均注意力质量；标签标出第 $4$ 层相对 JointLSE 的百分点差。JointLSE 的远端质量一路跌到末端不足 $1.3\%$（4B）或约 $4\%$（8B），而 Bifocal$^{\ast}$ 在各层维持约四分之一到三成。(c) 给出同一检查点内“默认配置减去消融配置”的 $\Delta\tau$：随机远端、去近场残差、去 Markov 头都带来约 $+0.44$ 到 $+0.59$ 的正收益（即去掉就掉点），而 JointLSE 的随机远端柱几乎贴零。

### 采样温度与免训练基线的补充验证

附录还报告了随机采样下的表现。除表格外，4B 的 3-Long 在 $T=0, 0.6, 1.0$ 下 Bifocal$^{\ast}$ 分别为 $2.49$、$2.40$、$2.12$，HiDraft (DSpark) 为 $2.53$、$2.39$、$2.13$，DSpark 为 $2.36$、$2.28$、$2.03$，DFly2 为 $2.30$、$2.21$、$2.00$，DFlash 为 $2.38$、$2.24$、$2.00$。

| 方法 | 4B 5-Bench $T{=}0$ | 4B 5-Bench $T{=}0.6$ | 4B 5-Bench $T{=}1.0$ | 8B 5-Bench $T{=}0$ | 8B 5-Bench $T{=}0.6$ | 8B 5-Bench $T{=}1.0$ | 8B 3-Long $T{=}0$ | 8B 3-Long $T{=}0.6$ | 8B 3-Long $T{=}1.0$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DSpark | 2.28 | 2.23 | 2.05 | 2.32 | 2.28 | 2.14 | 2.27 | 2.21 | 2.01 |
| DFly2 | 2.44 | 2.34 | 2.21 | 2.46 | 2.45 | 2.21 | 2.16 | 2.09 | 1.92 |
| HiDraft (DSpark) | 2.56 | 2.50 | 2.29 | 2.59 | 2.55 | 2.31 | 2.39 | 2.30 | 2.08 |
| Naive SepGate | 2.41 | 2.39 | 2.14 | 2.38 | 2.35 | 2.17 | 2.28 | 2.23 | 2.01 |
| Naive JointLSE | 2.20 | 2.20 | 2.00 | 2.32 | 2.29 | 2.14 | 2.27 | 2.20 | 1.99 |
| **Bifocal$^{\ast}$** | **2.61** | **2.58** | **2.33** | **2.65** | **2.65** | **2.53** | **2.42** | **2.33** | **2.13** |

可以看到，在 $T=0.6$ 和 $T=1.0$ 下，Bifocal$^{\ast}$ 在 4B 的 5-Bench 以及 8B 的 5-Bench、3-Long 上同样超过了 $2.50\,\text{GiB}$ 全量历史的 HiDraft (DSpark)。免训练 HiDraft 相对其冻结 DSpark 底座的增益如下表所示（数值为 HiDraft 减去 DSpark 的 $\Delta\tau$），可见 Bifocal$^{\ast}$ 的提升并不是“DSpark 换检索就能免费拿到”的：

| 套件 | 4B ($T{=}0$) | 4B ($T{=}0.6$) | 4B ($T{=}1.0$) | 8B ($T{=}0$) | 8B ($T{=}0.6$) | 8B ($T{=}1.0$) |
| --- | --- | --- | --- | --- | --- | --- |
| 5-Bench | +0.286 | +0.274 | +0.245 | +0.267 | +0.262 | +0.170 |
| 3-Long | +0.166 | +0.111 | +0.097 | +0.122 | +0.089 | +0.073 |

## 系统效率：并发容量、初始化延迟与内核吞吐

显存省下来之后，能不能转化为真实服务端吞吐？作者从三个层面测了系统开销：prefill 后的草稿 KV 初始化、有限显存预算下的最大并发解码，以及融合内核相对主机内存搬运的速度。

### KV 初始化与 $128\text{K}$ 并发解码

下表在 $130{,}560$ token 提示词、最多生成 $128$ token、$s=1$ 条件下测试 Qwen3-8B（八张 GPU，但表中 $B_{\max}$ 与吞吐按每 GPU 预算口径报告：$141\,\text{GiB}$ 总预算含 $112\,\text{GiB}$ KV 池，$80\,\text{GiB}$ 总预算含 $56\,\text{GiB}$ KV 池）。KV Init 是目标 prefill 完成后物化私有草稿 KV 的耗时。

| 方法 | 注意力 | 141 GiB 预算 $B_{\max}$ | 141 GiB 吞吐 tok/s ($\times$AR) | 80 GiB 预算 $B_{\max}$ | 80 GiB 吞吐 tok/s ($\times$AR) | KV Init (ms) | 草稿 KV（每 $128\text{K}$ 请求） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Target AR | --- | 6 | 27.85 (1.00$\times$) | 3 | 26.35 (1.00$\times$) | --- | --- |
| **Bifocal$^{\ast}$** | GQA (Anchor) | **6** | **51.97 (1.87$\times$)** | **3** | **51.00 (1.94$\times$)** | **2.38** | **10.31 MiB** |
| HiDraft (DSpark, GPU) | GQA (检索) | 5 | 51.15 (1.84$\times$) | 2 | 49.80 (1.89$\times$) | 75.17 | 2.50 GiB |

- **初始化快 $31.6$–$35.8\times$**：HiDraft 要把 $128\text{K}$ 全部提示词投影写入私有缓存，耗时 $75.17\,\text{ms}$（DFlash 更要 $85.17\,\text{ms}$），写出 $2.50\,\text{GiB}$。Bifocal$^{\ast}$ 只投影并写入 $528$ 个近环槽位，远处继续用目标已写好的 KV，初始化只要 **$2.38\,\text{ms}$**，基本不随 $L$ 增长。在首 token 延迟敏感或频繁换请求的负载里，这个差距比单步解码节省更直接。
- **并发不掉档，吞吐还更高**：在 $141\,\text{GiB}$ 预算下，GPU HiDraft 最多放 $B=5$（显存峰值 $141\,\text{GiB}$，塞到 $B=6$ 至少需要 $\ge 123.02\,\text{GiB}$ KV 空间），Bifocal$^{\ast}$ 保持 AR 的 $B=6$；在 $80\,\text{GiB}$ 预算下，HiDraft 只能放 $B=2$（$B=3$ 需要 $\ge 61.51\,\text{GiB}$），Bifocal$^{\ast}$ 保持 $B=3$。两种预算下 Bifocal$^{\ast}$ 的最大并发聚合吞吐分别为 AR 的 $1.87\times$ 和 $1.94\times$，均高于 HiDraft。

### 草稿 KV 倒挂（Draft KV Inversion）

随着目标模型用 MLA 或混合线性注意力压缩自身状态，“草稿比目标还占显存”的现象会越来越普遍。作者把这种现象称为草稿状态相对目标状态的倒挂。

![草稿 KV 倒挂与准入并发](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Decoupled-Near-Private-and-Far-Shared-KV-Drafting-for-Long-Context-Speculative-Decoding/figures_v3/fig4_kv_inversion.png)

> 图解：比较 $128\text{K}$ 下草稿状态与目标状态的相对大小，以及在 $80\,\text{GiB}$ 状态池（只算 BF16 KV、不含权重）里能准入多少请求。(a) 全量 GQA 草稿缓存在 Kimi-Linear 上达到目标状态的 $2.49\times$，在 LongCat-Flash-Lite 上为 $0.63\times$，在 Qwen3-8B 上占比较小。(b) 对比准入请求数：Bifocal 的定长环在全部五个目标架构上都保住了与纯自回归（AR）相同的槽位/请求准入；全量 GQA 草稿在 Kimi-Linear 上只能准入 $79$ 个中的 $22$ 个。在混合架构 Qwen3.6-27B 上，有界环在 $128\text{K}$ 和 $256\text{K}$ 都保住完整 AR 准入，而全量 GQA 草稿会把准入量砍掉 $30$–$40\%$。

这张图的工程含义很直接：目标架构越省 KV，传统全历史草稿的副作用就越被放大；把私有草稿状态压成 $O(1)$，才不会再把目标模型辛苦省出来的 KV 预算吃回去。

### 单请求分项时延与 Triton 内核收益

除了并发，作者还在同等工程优化下（共享五层 CUDA Graph、rank-$256$ Markov 头、Triton 第 $17$ 层选择器）测了 Qwen3-8B 单请求时延（5-Bench，$B=1$，$T=0$，单位 ms/轮；总计列由未四舍五入的分项相加）：

| 方法 | Selector | Append | Near | Far | Backbone | Markov | Verify | Other | Total (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Target AR | --- | --- | --- | --- | --- | --- | 14.87 | 0.06 | 14.93 |
| DSpark | --- | 0.22 | 0.33 | --- | 1.54 | 0.49 | 15.41 | 0.12 | 18.11 |
| HiDraft (DSpark, GPU) | 0.19 | 0.22 | 0.33 | --- | 1.54 | 0.50 | 15.43 | 0.10 | 18.31 |
| HiDraft (DSpark, Host) | 0.20 | 0.29 | 0.33 | 1.73 | 1.54 | 0.50 | 15.43 | 0.12 | 20.13 |
| **Bifocal$^{\ast}$ ($s=1$)** | 0.20 | 0.23 | 0.53 | 0.23 | 1.55 | 0.50 | 15.53 | 0.12 | 18.88 |

Bifocal$^{\ast}$ 的远端分支加合并只需 **$0.23\,\text{ms}$**，而 Host HiDraft 从锁页主机内存取 KV 要花 $1.73\,\text{ms}$，前者快 **$7.6\times$**。Backbone 时间各方法相差不超过 $0.013\,\text{ms}$，额外成本主要只在 Selector（$0.20\,\text{ms}$）和 Near 分支略增（$0.53\,\text{ms}$ 对 $0.33\,\text{ms}$）。

落到未插桩的单请求端到端解码速度上，Bifocal$^{\ast}$（$s=1$）在 5-Bench 上比 DSpark 快 $9.3\%$（$1.0927\times$），比 Host HiDraft (DSpark) 快 $8.9\%$（$1.0889\times$）；在 3-Long 上比 DSpark 快 $2.3\%$（$1.0227\times$），比 Host HiDraft 快 $7.8\%$（$1.0781\times$）；在 5-Bench 上与完全驻留 GPU 的 HiDraft 差距在 $0.9\%$ 以内，私有 KV 却少了 $99.6\%$。在另一组早期配对计时中，DFly2 读取全部 $1{,}024$ 个共享槽位要 $1.08\,\text{ms}$（插桩总计 $18.96\,\text{ms}$），也说明稀疏选 $496$ 槽比全窗口读取更省带宽。

### 刷新步长 $s=4$ 与远端页弹性

把刷新步长从 $s=1$ 调到 $s=4$，Qwen3-8B 的第 $17$ 层选择器延迟从每轮 $0.20\,\text{ms}$ 降到约 $0.05\,\text{ms}$（接近四倍），插桩总时延降到 $18.75\,\text{ms}$。不过未插桩轮时延仅从 $18.81\,\text{ms}$ 降到 $18.68\,\text{ms}$（5-Bench）和从 $17.84\,\text{ms}$ 降到 $17.71\,\text{ms}$（3-Long）；由于 $s=1$ 的接受率更高，单请求净吞吐仍然是 $s=1$ 更好。

但在并发服务里，$s=4$ 省下的每轮开销更有意义。下表是 LongCat-Flash-Lite（DP8 attention + EP8）在池比例 $0.50$ 下的对比：

| 变体 | Mean Accept. 5-Bench | 5-Bench-64 集群 tok/s ($\times$AR) | PublicLong-64 集群 tok/s ($\times$AR) | 私有草稿 KV |
| --- | --- | --- | --- | --- |
| Bifocal ($s=1$) | 5.64 | 8,578.04 (1.94$\times$) | 12,281.01 (1.60$\times$) | 1.74 MiB |
| Bifocal ($s=4$) | 5.53 | 8,718.77 (1.97$\times$) | 12,255.64 (1.60$\times$) | 1.74 MiB |

$s=4$ 保留了 $s=1$ 约 $98.0\%$ 的 5-Bench 接受长度（$5.53$ 仍高于全量历史的 HiDraft $5.51$），同时把 5-Bench-64（$B=48$）的集群吞吐从 AR 的 $1.94\times$ 推到 $1.97\times$，PublicLong-64 基本持平。补充不同池比例下的细节：池比例 $0.55$ 时，GPU HiDraft 限在 $B=80$（$11{,}095.85$ tok/s），Bifocal 在 $B=96$ 达 $12{,}252.87$（$s=1$）和 $12{,}260.84$（$s=4$）tok/s，即便同按 $B=80$ 对齐也有 $11{,}148.38$ 和 $11{,}259.83$ tok/s；池比例 $0.70$ 时大家都能放 $B=96$，Bifocal（$s=4$）达 $12{,}307.45$ tok/s，高于 GPU HiDraft 的 $12{,}134.41$ 和 Host HiDraft 的 $11{,}193.33$ tok/s。Host HiDraft 在 $0.50$、$0.55$、$0.70$ 三个比例下分别要消耗每 rank $22.17$、$25.55$、$35.71\,\text{GiB}$ 锁页主机内存（全集群 $177.4$、$204.4$、$285.7\,\text{GiB}$）。另外在 TP8、$B=1$、$T=0.6$ 的诊断中，DFlash、DFly2、Bifocal（$s=1$）在 5-Bench 上的 $\tau$ 分别为 $3.70$、$5.30$、$5.55$。

MLA 的远端状态是原地读目标 KV 的，因此还能在推理时“零成本扩容”远端读取预算（重排位置窗口允许的情况下），而私有草稿 KV 纹丝不动。下表固定 DP8 attention + EP8、$s=1$、私有草稿 KV 始终 $1.74\,\text{MiB}$，只改读取的远端页预算（P8 即默认 $496$ 槽）：

| 远端页预算（槽位数） | 5-Bench $\tau$ | 3-Long $\tau$ | Overall $\tau$ |
| --- | --- | --- | --- |
| P0 (0) | 2.99 | 2.46 | 2.56 |
| P2 (128) | 5.50 | 2.71 | 3.03 |
| P4 (256) | 5.61 | 2.75 | 3.09 |
| P8 (496，默认) | 5.64 | 2.78 | 3.11 |
| P16 (1,024) | **5.65** | 2.81 | 3.14 |
| P32 (2,048) | **5.65** | **2.82** | **3.15** |

从 P8 扩到 P16 和 P32，3-Long 接受长度分别提升 $+0.026$ 和 $+0.033$（$95\%$ 成对 bootstrap 置信区间均不含 $0$），不需要重训练，也没有增加一字节私有草稿 KV。P0（完全不看远端）只剩 $2.99$ / $2.46$，则从反面印证了远场证据对检索任务的必要性。

## 实现细节与内存核算（复现参考）

为了方便复现，把附录里的关键实现参数和内存账目集中在这里。下表核算 $128\text{K}$（$131{,}072$ token）BF16 草稿 KV：Qwen3 与 LongCat-Flash-Lite DP8（$\text{attn\_tp}=1$）按每请求计，TP8 按每 GPU 计（带 $\dagger$ 为推算值）。五层 GQA 每个槽位占 $20\,\text{KiB}$（全历史 $2.50\,\text{GiB}$，$528$ 槽为 $10.3125\,\text{MiB}$）；三层 MLA 每个槽位占 $3 \times 576 \times 2$ 字节（每请求或 TP8 每 GPU 复制时均为 $1.7402\,\text{MiB}$）。两种环的主机草稿 KV 卸载量都是 **$0\,\text{B}$**。

| 方法 | 注意力 | GPU KV（每请求 / TP8 每卡） | Host KV | 私有远场存储 | 目标缓存读取 | 信号层 / 刷新步长 |
| --- | --- | --- | --- | --- | --- | --- |
| DFlash（Qwen / LC） | GQA（全量 / SWA） | 2.50 GiB / 20.31 MiB | --- | 全量 / --- | --- | 无 |
| DSpark | GQA (SWA) | 20.31 MiB / 2.54 MiB | --- | --- | --- | 无 |
| DFly2 | MLA / GQA（共享） | --- / --- | --- | --- | 共享读取 | 被动 / 第 17 层 |
| HiDraft (GPU) | GQA (检索) | 2.50 GiB / 320.00 MiB | --- | $O(L)$ | --- | 第 14 / 17 层（$s=1$） |
| HiDraft (Host) | GQA (检索) | 20.00 MiB / 2.50 MiB | 2.50 GiB | Host | --- | 第 14 / 17 层（$s=1$） |
| Bifocal (MLA) | MLA（混合） | 1.74 MiB / 1.74 MiB | --- | --- | $\le 496$ 远场 | 第 14 层（$s=1,4$） |
| Bifocal$^{\ast}$ (GQA) | GQA (Anchor) | 10.31 MiB / 1.29 MiB | --- | --- | $528$ 近场、$\le 496$ 远场 | 第 17 层（$s=1,4$） |

**训练超参数**（Qwen3 4B/8B 主表与消融）：每条序列取 $4$ 个 anchor，每个 anchor 监督 $15$ 个预测位置。8B 损失为按 $\exp(-j/5)$ 加权的 $\text{CE} + 0.5\,\text{TV} + 0.5\,\text{KL}$；4B 使用 $0.25\,\text{CE} + 0.75\,\text{KL}$（基线与 JointLSE 用 $\exp(-j/6)$ 衰减）。优化器为 AdamW，$\beta=(0.9, 0.95)$，weight decay $0.01$，梯度裁剪 $1$，$3\%$–$5\%$ warmup 到 $2\times10^{-4}$，余弦退火到 $2\times10^{-5}$。LongCat-Flash-Lite 则使用 Muon 与 AdamW 在打包 $128\text{K}$ 序列上训练。Qwen3 上的 Host HiDraft 在 GPU 暂存 $1{,}024$ 槽，做同步锁页内存拷贝。

**部署分配账目**：LongCat-Flash-Lite 生产分配器给每个目标槽位计 $39{,}424\,\text{B}$，每个全量 GQA 草稿槽位计 $20{,}480\,\text{B}$。并发测试每个请求固定生成 $512$ token（忽略 EOS），统计对齐 prefill 后的第 $11$–$60$ 个全局步，使用精确 CUDA Graph 重放，所有测点均为零回退。5-Bench 每个长度桶（$32\text{K}$、$64\text{K}$、$128\text{K}$）混合 RULER、MRCR、ALB、MemA 提示词；BFCL-v3 在固定工具调用历史上评测多轮类别（不实际执行工具）。

## 总结与展望

- **问题切得准**：长上下文投机解码的核心矛盾是“高接受率需要远端证据”与“全量私有草稿 KV 呈 $O(L)$ 挤占并发”之间的冲突，在 MLA 和混合线性目标上甚至出现草稿 KV 反超目标 KV 的倒挂。
- **架构做法简洁**：Bifocal 用 $16$ sinks + $512$ 近期 token 的 $O(1)$ 私有环保留局部表达，用单个目标层注意力质量选出最多 $496$ 个远端槽位，零拷贝直读目标 GPU KV，再靠紧凑 Re-RoPE 放进同一 Softmax。
- **GQA 对齐是关键创新**：未对齐的私有近场 KV 会让 JointLSE 最后一层远端注意力跌到 $1.23\%$/$4.19\%$；Bifocal-Anchor 以逆 RoPE 加恒等初始化投影的目标 KV 为基底、叠加零初始化局部残差，把最终层远端注意力稳定在 $22\%$/$27\%$ 以上。
- **收益覆盖显存、延迟和吞吐**：$128\text{K}$ 下私有草稿 KV 减少 $99.6\%$–$99.9\%$，prefill 后 KV 初始化从 $75.17$–$85.17\,\text{ms}$ 降到 $2.38\,\text{ms}$；GQA 融合分支比锁页主机内存搬运快 $7.6\times$，在 Qwen3-8B 上保持完整 AR 并发并达到 $1.87\times$–$1.94\times$ AR 吞吐，在 LongCat-Flash-Lite 上支撑 $B=96$ 并发并达到 $1.60\times$ AR 吞吐。
- **取舍透明**：刷新步长 $s=4$ 能把选择器开销再压低一个量级附近，但会小幅损失单请求接受率，因此低并发追净吞吐时 $s=1$ 更优，高并发追集群吞吐时 $s=4$ 更有吸引力。

展望未来，这套“近私有、远共享”的解耦思路为 KV 越来越小的 MLA 与混合线性架构提供了通用扩展底座；后续值得继续探索的是在大批大小下进一步压低宽 latent 远端分支的计算开销，以及让远端读取预算随任务检索需求动态伸缩，而不只依赖固定槽位上限。

> 本文参考自 [Bifocal: Decoupled Near-Private and Far-Shared KV Drafting for Long-Context Speculative Decoding](https://arxiv.org/abs/2612.47059v1)