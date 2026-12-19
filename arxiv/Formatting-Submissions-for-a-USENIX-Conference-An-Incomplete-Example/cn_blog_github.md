# Coda：无损KV缓存卸载，长上下文推理最高提速3.44×

长上下文推理正在迅速吃光 GPU 显存：上下文越长，KV Cache 越大，能同时塞进显卡的请求（Batch Size）就越少，吞吐随之暴跌。为了扩容，把 KV Cache 卸载（Offload）到主机内存是常规思路，但主机与 GPU 之间的互连带宽（如 PCIe）远低于显存 HBM 带宽，导致系统被迫通过有损压缩来减少传输量，牺牲了生成质量。来自 UIUC 与 IBM Research 的 **Coda** 提出了一种**无损**解法：将基于稀疏注意力的自投机解码（Self-Speculative Decoding）与分级 KV 缓存（Hierarchical KV Caching）协同设计，只在草稿阶段把小型 KV 子集留在 GPU，验证阶段再从主机内存拉取完整缓存并摊销传输开销。最终，Coda 在不损失生成质量的前提下，将最大 Token 生成吞吐提升至 vLLM 的 **1.30×–2.79×**（H100 NVL）和 **2.16×–3.44×**（GH200），并比 SOTA 无损卸载系统 VeriCache 高出 **23%–48%**。

## 一、问题背景：长上下文推理的容量墙与带宽墙

在自回归解码中，每个新 Token 都要 attend 到此前所有 Token。为了避免重复计算，推理引擎会把历史 Token 的 Key 和 Value 缓存在 GPU 显存中，即 KV Cache。一次请求通常分为两个阶段：

- **Prefill（预填充）**：并行处理全部输入 Token，建立初始 KV Cache。
- **Decoding（解码）**：逐个生成输出 Token，每步读取全量 KV Cache，并追加新 Token 的键值。

在显卡容量固定的前提下，KV Cache 池的大小直接决定了有效 Batch Size，进而决定解码吞吐。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/kv_capacity_bound.png)
> 图解：不同上下文长度与 Batch Size 下的 Token 生成吞吐。子图 (a) 显示，上下文越长，单个请求的 KV Cache 越大，显存中能容纳的并发请求越少，吞吐随之下降；子图 (b) 表明，Batch Size 缩小对吞吐的伤害比上下文变长本身更致命。论文实测显示，在采用混合高效注意力架构的最新模型上，上下文从 4K 增至 128K 时，Batch Size 缩小了 10.4×–17.7×，导致生成吞吐暴跌 7.0×–16.4×。

### 1. KV Cache 卸载为何卡在互连带宽上？

缓解容量瓶颈的自然方案，是利用主机内存扩充 GPU KV 池，构建跨 GPU 与主机内存的**分级 KV 缓存**。但这里有一堵带宽墙：

- H100 NVL 的 HBM 带宽高达 **3.9 TB/s**，而单向 PCIe 5.0 x16 带宽仅为 **64 GB/s**，相差 **61×**。
- 即便在 Grace Hopper（NVLink-C2C）和 Vera Rubin 上，互连带宽仍分别比 HBM 低 **9×** 和 **43×**。

如果每个解码迭代都要把全量 KV Cache 从主机搬回 GPU，互连带宽必然成为瓶颈。现有的卸载系统为了绕开这堵墙，往往只加载“重要 Token 子集”或“量化后的 KV Cache”。代价是生成质量受损——而在动辄数十步的 Agent 长任务中，微小的误差会不断累积放大。

### 2. 关键洞察：用自投机解码摊销主机传输开销

投机解码（Speculative Decoding）原本用于缓解 HBM 带宽瓶颈，其核心思想同样可以下沉到主机互连层：

1. 轻量级 Drafter 先提出 $\gamma$ 个草稿 Token；
2. 目标模型用全量 KV Cache 在一次前向中并行验证这 $\gamma$ 个草稿；
3. 每轮实际解码的 Token 数（被接受的草稿数 + 修正或额外生成的 1 个 Token）称为**接受长度（Acceptance Length）**。

只要接受长度足够长，每轮迭代就只需从主机内存加载一次完整 KV Cache，把传输开销摊销到多个输出 Token 上。理想情况下，接受长度应接近 HBM 与互连带宽的比值（如 H100 NVL 的 61×）。

然而，独立的 Drafter 模型（如 DFlash）平均接受长度最多只有 9，远远不够。Coda 发现，**基于稀疏注意力的自投机解码**才是完美搭档：目标模型自己兼任 Drafter，只是在草稿阶段将注意力限制在一个稀疏 KV 子集上。由于注意力天然稀疏，草稿与目标模型高度一致，能接受极长的 Token 序列。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/moti_high_acc.png)
> 图解：SOTA 稀疏自投机解码方法 Vegas 在多个模型与负载下的接受长度。子图 (a) 和 (b) 分别对应不同模型，横轴为上下文长度，纵轴为平均接受长度；随着上下文变长，接受长度略有提升（因为重要 Token 数量随上下文亚线性增长，固定稀疏比例能覆盖其中更大份额）。在稀疏比例 $1/3$（仅保留 33% KV）、草稿长度 $\gamma=63$ 时，Vegas 平均每轮接受 48 个 Token。由于每轮只需加载剩余 $2/3$ 的 KV，单 Token 传输开销被摊薄了 $48 / (2/3) = 72\times$，足以填平 H100 NVL 上 $61\times$ 的 PCIe 带宽鸿沟。

## 二、落地拦路虎：突发流量与碎片化传输

理论上 $72\times$ 的摊销很美好，但把自投机解码直接套进现有的分级缓存系统，会撞上两个工程挑战。

### 挑战 1：默认调度导致突发传输，链路利用率极低

传统投机解码采用“全 Batch 先草稿、再全 Batch 验证”的阶段式调度。这在自投机 + 分级缓存场景下非常糟糕：

- **草稿阶段**：所有请求只读 GPU 上的稀疏子集，主机互连完全闲置；
- **验证阶段**：所有请求同时从主机拉取被逐出的 KV Cache，流量瞬间爆发，GPU 空转等待数据。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/moti_pcie_sync.png)
> 图解：vLLM 开启 KV Cache 卸载后的主机到设备（H2D）带宽与 SM 利用率随时间的变化（KV 页大小 16 KiB）。灰色阴影为验证阶段：此时传输占满链路但 GPU SM 利用率低迷，验证延迟被拉大至纯计算时间的 3.5×；而在草稿阶段，PCIe 链路几乎完全空闲。

### 挑战 2：稀疏注意力偏好小页，与 DMA 大块传输冲突

即便在验证阶段，链路带宽依然跑不满，原因出在 **DMA 传输碎片化** 上。在 vLLM 等现有引擎的默认分配策略下，显存池高负载时，空闲页往往零散分布在各个角落，从主机加载的 KV 页只能写入不连续的显存位置，被迫拆成大量小 DMA 拷贝。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/free_page_contig.png)
> 图解：默认分配策略下，GPU KV 池中空闲页的连续程度分布。横轴为连续空闲页区间长度（对数刻度），纵轴为空闲页累计占比（CDF）。在显存高利用率时，绝大多数空闲页彼此孤立、不连续，且这一现象在不同模型和服务配置下普遍存在。

有人可能会问：那把 KV 页调大，一次 DMA 多搬点数据不就行了？这就引出了稀疏注意力与系统传输之间的根本矛盾：

- **DMA 需要大页**：每次 DMA 拷贝都有微秒级的固定启动开销，页太小会让链路带宽严重打折。在 PCIe Gen5 上，要达到约 57 GB/s 的峰值带宽，单次传输页大小至少需要 **64 KiB**。
- **稀疏注意力需要小页**：稀疏注意力按页为单位挑选重要 Token。页越大，被选中的页里混入的无关 Token 就越多，草稿准确率随之下降。

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/moti_acc_bw_tradeoff.png)
> 图解：不同 KV 页大小下的 H2D 传输带宽（上图）与相对单 Token 页的接受长度变化（下图）。达到 57 GB/s 峰值带宽需要至少 64 KiB 的页，但相比单 Token 页，64 KiB 页会使三个模型的接受长度下降 9%–15%，进而拉低生成吞吐 7%–13%。如果每 Token KV 更小（如张量并行或低精度 KV），或互连带宽更高（如 NVLink-C2C），这一矛盾会更加尖锐。

## 三、Coda 架构设计：三大机制协同破局

针对上述矛盾，Coda 在 vLLM 之上协同设计了三个核心模块：**日志结构化 KV 缓存**解决页大小冲突，**带宽感知请求调度**抹平突发流量，**层级流水预取**用最小显存开销隐藏传输延迟。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/overview.png)
> 图解：Coda 系统架构总览。底层通过日志结构化 KV 管理器整合显存页段与主机缓存块，中间由层级流水预取器在后台异步搬运 KV，上层由带宽感知调度器动态决定每个请求的草稿长度、稀疏比例以及每一步“谁草稿、谁验证”。

### 1. 日志结构化 KV 缓存（Log-Structured KV Cache）

Coda 借鉴了日志结构化文件系统（Log-Structured File System）的思想，核心原则是**解耦算法层的页大小与系统层的传输块大小**：

- **算法层**：保持 16 KiB 的小 KV 页，确保稀疏注意力挑选重要 Token 时的精度。
- **系统层**：把 GPU KV 池划分为由多个页组成的、页对齐的大块 **KV 段（KV Segment）**。从主机拉取的小页被合并写入连续的空闲段，通过一次聚合 DMA 拷贝完成传输。

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/logkv_lr.png)
> 图解：Coda 的日志结构化 GPU KV 池如何将碎片页合并为大块 DMA 传输。稀疏注意力淘汰的 KV 页在主机端本就倾向于连续分布，加载时不再四处寻找零散空闲页，而是顺序写入连续的空闲 KV 段中，兼顾了小页精度与大块传输带宽。

为了管理这些段，同时兼容 vLLM 现有的前缀缓存（Prefix Caching），Coda 设计了一套轻量级元数据与管理接口：

![Figure 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/metadata.png)
> 图解：Coda GPU KV 池的元数据结构。Coda 直接复用 vLLM 的页级元数据（如空闲页双向链表、页 ID、引用计数与前缀哈希），并在此基础上新增了段级元数据：空闲段链表、满段链表，以及按剩余页数排序的红黑树（Partial Segment List）。

| 接口函数 | 功能说明 |
| --- | --- |
| `alloc_pages(count: int)` | 分配指定数量的 KV 页。 |
| `alloc_segments(count: int)` | 分配指定数量的 KV 段。 |
| `free_pages(pages: list[KVPage])` | 释放指定的 KV 页。 |
| `free_segments(segs: list[KVSegment])` | 释放指定的 KV 段。 |
| `recycle_segments(srcs: list[KVSegment])` | 将源段中的有效 KV 页迁移到其他段，并释放腾空的源段。 |

这套元数据支撑着四个关键机制：

- **页分配策略**：分配页时，优先填满“最满的空闲段”（利用红黑树 $O(1)$ 查找剩余页数最少的段），把零散的洞先补上，从而保留完整的大段给 DMA 传输。虽然这可能比 LRU 策略更频繁地逐出 GPU 上的前缀缓存，但只要主机端前缀缓存命中，从主机读取依然远快于重算。
- **段分配与压缩**：当空闲段比例低于 2% 时触发后台段压缩；若空闲段耗尽且显存池整体利用率低于 95%，则触发一次全局暂停（Stop-the-World）压缩，从最空的段开始迁移数据。实测中，压缩大约每 2,000 步前向计算才触发一次，开销极低。
- **段回收（Segment Recycling）**：后台线程调用专用 GPU Kernel 迁移有效页。迁移完成后，通过 `page_in_use` 位图检查这些页是否正被注意力计算引用；若没有则更新页表并释放旧段，否则线程休眠，待注意力计算结束的钩子唤醒后再释放。
- **逐层页表**：不同于传统方案每个请求共享一张跨层页表，Coda 为每一层维护独立页表，以便按层分配和搬运 KV，上层 PagedAttention Kernel 无需改动。

在主机侧，Coda 直接复用 vLLM 的原生前缀缓存系统，将连续 Token 组织成大块 **KV Chunk**（默认 256 Token，对应每层 256 KiB–1 MiB），并将 GPU 段大小设为与之相同。

![Figure 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/design_token_contig.png)
> 图解：被逐出页所在连续区间大小的 CDF 分布。稀疏注意力逐出的页天然倾向于覆盖连续 Token：在 8 KiB 页和 16 KiB 页下，分别有超过 60% 和 80% 的被逐出页位于至少 64 KiB 的连续区间内。配合主机端连续的大 Chunk，源端与目标端都能拼出大块连续传输。

### 2. 带宽感知请求调度（Bandwidth-Aware Request Scheduling）

解决了“怎么搬”的问题，接下来要解决“什么时候搬”。Coda 利用自投机解码的独特性质（Drafter 与目标模型是同一个模型），采用了**混合草稿-验证调度（Mixed Draft-Verify Schedule）**：在同一次前向传播中，一部分请求在做草稿，另一部分请求在做验证。这样 KV 拉取流量就能均匀散布在整个草稿-验证周期里，与 GPU 计算重叠。

但简单的轮转（Round-Robin）验证行不通，因为不同请求的上下文长度和 KV 大小差异巨大。为此，Coda 将调度建模为**最长处理时间优先（Longest Processing Time First, LPT）**装箱问题：

- 对于草稿长度为 $\gamma$ 的周期，共有 $\gamma+1$ 步，每个请求在 $\gamma$ 步草稿、1 步验证。由于全草稿步的计算时间是恒定的，就把 $\gamma+1$ 个步看作容量相同的箱子。
- 把某个请求从草稿切换为验证，会额外带来“KV 拉取时间 - 额外验证计算时间”的**净拉取时间（Net Fetch Time）**，将其作为该任务的重量。
- 将所有待验证请求按净拉取时间降序排列，依次贪心放入当前总净拉取时间（即暴露的链路等待时间）最短的步中，从而最小化最大等待时间。

![Figure 10](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/scheduler.png)
> 图解：Coda 请求调度器的工作流。调度器在新请求加入、旧请求结束或每 256 个混合步（默认）时，在异步 CPU 进程中触发：① 根据在线监控的接受长度，以 1% 为步长微调各请求的稀疏比例（初始 20%，下限 15%），并归一化使稀疏子集填满可用显存；② 针对候选草稿长度 $\gamma$ 运行 LPT 调度与延迟模型，结合准确率模型预测接受长度，算出预期吞吐；③ 将最优计划下发给模型执行器。

这一调度依赖两个轻量级模型，离线 profiling 每个 LLM 仅需约 20 分钟：

- **步延迟模型**：步计算时间 = 固定开销 + 各请求开销（草稿请求开销与稀疏子集大小呈线性；验证请求开销与 $(\gamma+1) \times \text{上下文长度}$ 呈线性）。系数通过非负最小二乘拟合，留出验证误差为 8%–17%，运行时持续在线校准。KV 拉取时间则按传输量除以实测峰值链路带宽估算。
- **草稿准确率模型**：在最大草稿长度 $\gamma=63$ 下，profile 不同稀疏比例在各个草稿位置上的接受率，从而推算任意 $\gamma$ 下的期望接受长度；运行时用指数移动平均（EMA）根据实际验证结果动态修正。

在低并发时，若整个 Batch 的完整 KV 都能放进显存，Coda 完全不卸载任何请求；显存不够时，也只卸载刚好能让全 Batch 稀疏子集塞进显存的那部分请求，未卸载请求的拉取时间直接记为零。

### 3. 层级流水预取（Layer-Pipelined KV Prefetching）

最后一个问题是预取缓冲区（Prefetch Buffer）的显存开销。VeriCache 等系统会在验证步开始前，一次性预取所有层的 KV Cache。例如，一个 128K 上下文的 Qwen3.8-27B 请求（20% 稀疏比例），全层预取需要 **6.4 GiB** 缓冲区，吃掉 H100 NVL 单个 GPU KV 池超过 25% 的空间。

Coda 将预取粒度细化到**单层**：维护两个预分配的段缓冲区，计算第 $i$ 层的同时，把第 $i+1$ 层被逐出的 KV 预取进另一个缓冲区。上述 128K Qwen 请求的单层缓冲区只需 **410 个段（约 410 MiB）**，显存占用骤降，省下的空间可以服务更大的 Batch。

![Figure 11](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/layer_pipeline.png)
> 图解：Coda 的层级流水 KV 预取机制。预取器维护双缓冲区，在计算第 $i$ 层时预取第 $i+1$ 层。计算完成后，稀疏注意力会挑出需要保留给后续草稿的重要页，Coda 通过段回收机制将这部分页迁移回常规段（平均仅需迁移 3.5% 的页），腾空缓冲区供后续层复用。Coda 特意没有把页迁移做成与计算、预取并行的第三级流水，因为验证计算本身已占满 GPU SM，三级流水只会徒增缓冲区与同步复杂度。

## 四、系统实现细节

Coda 基于 **vLLM v0.30.0** 实现，核心代码约 23K 行 Python 和 4.2K 行 C++，并修改了约 0.5K 行 FlashAttention-4 代码以集成 Vegas 稀疏注意力。

- **日志结构化 KV 管理器**（11.7K 行 Python + 0.8K 行 C++）：包装 vLLM 的 `KVCacheManager` 类并复用其空闲页队列接口，对上层透明；部分段链表用 C++ 实现，页迁移 Kernel 使用 Triton 编写。
- **带宽感知调度器**（4.1K 行 Python + 1.2K 行 C++）：计划生成用 OpenMP 并行加速，平均耗时 **32.4 ms**，平均每秒触发约 3 次，候选草稿长度集合为 $\gamma \in \{3, 7, 11, \dots, 63\}$。
- **层级流水预取器**（3.9K 行 Python + 0.7K 行 C++）：由独立 C++ 线程在专用 CUDA Stream 上异步查找主机连续页范围并发起 DMA 拷贝，通过包装全注意力层的 `impl.forward` 注入等待逻辑，兼容完整 CUDA Graph。
- **混合注意力架构支持**：针对 GDN（GatedDeltaNet）层，Coda 将段大小设为循环状态块（Recurrent State Block）大小，一个状态块恰好占一个段；针对 SWA（滑动窗口注意力）层，为每个请求预留固定数量的段，作为窗口内 KV Cache 的环形缓冲区（Ring Buffer）。
- **AI 辅助开发**：作者在原型完成后，使用 Claude Opus 5.5 和 Claude Fable 5.2 辅助诊断性能瓶颈、优化 CUDA Kernel 与显存管理，所有 AI 生成代码均经过人工审查与测试。

## 五、实验评估：从 H100 到 GH200 的全面验证

### 1. 实验设置

主测试平台配备两颗 32 核 AMD EPYC 9334 CPU、1.5 TB DDR5 内存，以及通过 NVLink 互连的两张 NVIDIA H100 NVL（94 GB 显存，PCIe 5.0 x16 连接主机）。所有模型均以 BF16 运行，对比基线包括默认配置的 **vLLM** 和 SOTA 无损卸载系统 **VeriCache**（为保证公平，VeriCache 同样配备了 Vegas 稀疏注意力和 Coda 的调度器）。

| 模型 | 类型 | 注意力层配比（高效注意力 : 全注意力） | 单全注意力层 KV/Token |
| --- | --- | --- | --- |
| Qwen3.8-27B | Dense | GDN : Full = 48 : 16 | 4 KiB |
| Gemma-4-26B | MoE | SWA : Full = 25 : 5 | 4 KiB |
| Muse-30B | Dense | SWA : Full = 39 : 13 | 1 KiB |

评测覆盖三类工作负载：长文档推理基准 **AA-LCR（LCR）**，以及 Agent 负载 **SWE-Bench Pro V2 Hard** 和 **OSWorld 2.0**（包含截图视觉 Token）。为排除 Prefill 干扰并聚焦解码，LCR 预热了主机前缀缓存（命中率 $\ge 99.3\%$），Agent 负载则采用 Prefill-Decode 分离部署。

| 模型 | 平均/95分位步数 | 平均/95分位输入Token/步 | 平均/95分位输出Token/步 | 平均/95分位最终上下文 |
| --- | --- | --- | --- | --- |
| **SWE-Bench Pro V2 Hard** | | | | |
| Qwen | 75 / 148 | 0.7K / 3.2K | 0.8K / 3.2K | 110K / 159K |
| Gemma | 92 / 214 | 0.5K / 4.0K | 0.7K / 3.5K | 120K / 262K |
| Muse | 106 / 196 | 0.4K / 2.3K | 0.3K / 1.1K | 72K / 108K |
| **OSWorld 2.0** | | | | |
| Qwen | 134 / 215 | 7.4K / 43.5K | 1.7K / 6.3K | 164K / 262K |
| Gemma | 148 / 500 | 1.3K / 8.2K | 1.3K / 8.2K | 52K / 85K |
| Muse | 299 / 500 | 5.5K / 31.5K | 0.3K / 1.5K | 75K / 104K |

测试采用受控并发：逐步增加在途请求数，绘制“单用户吞吐（反映用户感知的延迟）- 系统总生成吞吐”权衡曲线，曲线越靠右上方越好。

### 2. 端到端性能：最高 2.79× 于 H100 NVL

![Figure 12](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/eval_main_alt.png)
> 图解：H100 NVL 上的吞吐-延迟权衡曲线（横轴为单用户吞吐，纵轴为系统总 Token 生成吞吐）。Coda 的最大总吞吐达到 vLLM 的 1.30×–2.79×，可承载并发请求数为 vLLM 的 1.25×–5.13×。单请求 KV 越大（如全注意力层合计 64 KiB/Token 的 Qwen，提速 1.81×–2.79×）、解码平均上下文越长（如全程约 100K 上下文的 LCR），优势越明显。相比 VeriCache，Coda 最大吞吐提升 23%–48%。

相比 VeriCache 的优势主要来自两点：一是只加载被逐出的 KV 而非全量 KV，PCIe 传输量减少了 **14%–24%**；二是逐层预取所需的缓冲区远小于全层预取——在 Qwen 上，VeriCache 的预取缓冲区大了 **5.3 GB**，导致其 GPU KV 池缩水 23%，在高并发 PCIe 受限时尤为吃亏。

![Figure 13](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/latency_breakdown_alt.png)
> 图解：Coda 服务 AA-LCR 时单次解码迭代的延迟拆解。KV 管理开销占比不到 2%（压缩很少触发且异步执行）；调度开销不到 5%（异步运行）；最长的传输等待出现在受 PCIe 带宽限制的 Qwen 上，也仅为 8%，绝大部分 KV 传输都被模型计算掩盖了。

### 3. 消融实验：收益从何而来？

作者首先拆解了“稀疏自投机解码”与“分级缓存”各自的贡献：

![Figure 14](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/ablation_vegas.png)
> 图解：vLLM、vLLM+Vegas 与 Coda 在 AA-LCR 上的总生成吞吐对比（纵轴）。低并发时显存够用，Coda 与 vLLM+Vegas 表现接近；并发升高、显存耗尽后，vLLM+Vegas 吞吐停滞（仅比 vLLM 高 14%–34%），而 Coda 依靠更大的 Batch Size 持续扩展，最大吞吐比 vLLM+Vegas 高出 33%–112%。

![Figure 15](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/pcie_util_trace_alt.png)
> 图解：Coda 运行时的 PCIe H2D 带宽与平均拷贝缓冲区大小随时间的变化（16 KiB 页）。阴影步表示至少有一个请求在进行验证，虚线为实测峰值带宽 57.1 GB/s。Coda 通过合并小传输，使平均拷贝大小远超单页 16 KiB，让 PCIe 链路在验证期间几乎跑满。

接着，作者将 Coda 的关键设计逐一替换为替代方案，观察吞吐损失：

![Figure 16](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/perf_loss_grouped_alt.png)
> 图解：用四种替代设计替换 Coda 对应机制后的生成吞吐损失百分比（纵轴，越高越差）。用 GPU SM 拷贝（SM copy）平均损失 11.9%；改用 64 KiB 大页（Large pages）因降低草稿精度平均损失 9.2%；另开独立 GPU 池并加载全量 KV（Separate pool）因重复传输已在显存的页平均损失 11.2%；一次性预取所有层（Prefetch all layers）因挤占 KV 池平均损失 18.5%。

### 4. 敏感性分析

![Figure 17](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/sensitivity_gpu_page.png)
> 图解：Coda 服务 AA-LCR 时，不同 GPU KV 页大小对生成吞吐的影响。16 KiB 是最佳平衡点：页更大则会降低稀疏草稿精度；页更小则会降低 PagedAttention Kernel 效率，并增加 KV 管理与稀疏注意力 Top-$k$ 筛选的开销。此外，主机 Chunk 大小在 128–512 Token 之间变化时，吞吐波动始终在峰值的 2% 以内。

### 5. 叠加独立 Drafter：层级投机解码

Coda 还可以与标准投机解码叠加，形成**层级投机解码（Hierarchical Speculative Decoding）**：内层由独立 Drafter 起草、目标模型用稀疏注意力验证；内层接受的 Token 作为外层草稿，再由全注意力验证。实验使用各模型官方 Drafter：Qwen 内置 MTP（草稿长度 3）、Gemma MTP（长度 4）、Muse DFlash（在 1–15 中 sweep 后选 5）。

![Figure 18](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/eval_drafter.png)
> 图解：启用独立 Drafter 后的吞吐-延迟权衡曲线。Coda+Drafter 的最大生成吞吐达到 vLLM+Drafter 的 1.13×–1.32×（可承载并发数提升 1.20×–1.81×）。Muse 提升最小，因为其单 Token KV 小且验证本身计算量大，更接近计算受限；Qwen 受益最大。相比 VeriCache+Drafter，Coda+Drafter 最大吞吐高出 10%–19%。

### 6. GH200 Superchip：算力与互连双升级，最高提速 3.44×

作者进一步在 NVIDIA GH200 Superchip（72 核 Grace CPU、480 GB 主机内存、96 GB HBM3 的 H100 GPU，NVLink-C2C 单向带宽 450 GB/s，实测峰值 404.9 GB/s）上进行了测试，其中 Muse 的 DFlash 草稿长度调整为 7。

![Figure 19](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/eval_gh200_alt.png)
> 图解：GH200 上运行 AA-LCR 的吞吐-延迟权衡曲线。Coda 的最大吞吐达到 vLLM 的 2.16×–3.44×，叠加 Drafter 后达到 vLLM+Drafter 的 1.32×–2.51×。性能跃升源于两点：700 W 功耗上限带来更强算力（实测 BF16 GEMM 峰值 667 vs 420 TFLOPS），使解码更偏带宽受限，大 Batch 收益放大；更快的互连让摊销全量 KV 所需的草稿步数变少（如 Qwen 在并发 20 时平均 $\gamma$ 从 62 降至 28），减少了被拒绝草稿的算力浪费。

![Figure 20](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Formatting-Submissions-for-a-USENIX-Conference-An-Incomplete-Example/figures/gh200_breakdown.png)
> 图解：GH200 上更快互连与更强算力的收益拆解。将功耗限制在 400 W（对齐 H100 NVL 算力与 HBM 带宽）后，仅靠更快的 NVLink-C2C 互连就带来了 5%–91% 的加速（Qwen 受益最大）；解除至 700 W 后，更强算力再贡献 28%–42% 提升（Muse 受益最大）。

即便在 NVLink-C2C 上，Coda 的 KV 管理依然不可替代：要跑满链路需要至少 512 KiB 的单次传输，若改用 SM 拷贝碎片页，吞吐会下降 18%–24%；若将页扩大到至少 128 KiB，Muse 吞吐会下降 14%。Coda 保持 16 KiB 小页，平均每次 DMA 合并 **17.3 个连续页**，在链路活跃时稳定输出 **340–365 GB/s**（达到实测峰值的 84%–90%）。

## 六、讨论：硬件演进与组件级协同设计

从 GH200 到 GB200 再到 Vera Rubin，GPU HBM 带宽预计将从 4 TB/s 飙升至 16 TB/s 和 38.5 TB/s，而单向 NVLink-C2C 仅从 450 GB/s 提升至 900 GB/s，标准 PCIe 6 也只有 128 GB/s。受限于封装距离与芯片间走线，主机-GPU 互连带宽的增长注定慢于封装内 HBM。因此，Coda 这种“用长接受长度的自投机解码摊销互连流量”的协同设计，在未来硬件上依然具有长期价值。

这篇工作也给 LLM 推理引擎的演进提供了一个很好的范例：PagedAttention、KV 卸载、投机解码、稀疏注意力单独拿出来都已是成熟技术，但真正的效率突破往往来自**组件级的协同设计（Component-Level Co-Design）**——让算法侧的草稿-验证调度与系统侧的显存管理、DMA 传输彼此适配，而不是简单拼装。

## 七、总结

- **核心洞察**：稀疏自投机解码每轮仅需验证时加载一次全量 KV，凭借约 48 的平均接受长度，可将单 Token 主机传输开销摊薄 $72\times$，天然契合无损 KV Cache 卸载。
- **日志结构化 KV 缓存**：将 16 KiB 算法页与 256 Token 传输段解耦，优先填满高利用率段并支持异步段回收，在保住草稿精度的同时拼出大块连续 DMA。
- **带宽感知调度与层级预取**：通过混合草稿-验证与 LPT 装箱模型抹平突发流量，配合单层双缓冲预取，将预取显存从 6.4 GiB 压缩至 410 MiB。
- **实测收益**：全程无损生成质量，在 H100 NVL 上吞吐达 vLLM 的 1.30×–2.79×，在 GH200 上达 2.16×–3.44×，全面领先 SOTA 无损卸载系统 VeriCache。

展望未来，随着模型原生稀疏注意力与更高速互连的普及，如何将这种跨算法与存储层次的协同设计推广到多节点分布式推理，将是一个值得关注的方向。

> 本文参考自 [Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading](http://arxiv.org/abs/2612.22688v1)