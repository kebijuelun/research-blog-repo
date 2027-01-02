# vLLM-Router：按多轮程序调度智能体，兼顾缓存与负载

在 16 张 NVIDIA H20-3e GPU 上回放 AgentX Full 负载时，vLLM-Router 团队观察到一个反常现象：前缀缓存命中率已接近 95%，请求平均仍要在引擎队列里等 19.58 秒。缓存命中意味着大部分前缀不用重算，却没有自动换来更短的等待。

原因出在调度粒度上。编程智能体的一次任务往往包含几十次模型调用，中间穿插查代码、跑测试等工具执行。传统路由器按单条请求做一致性哈希，首轮把一批会话固定到同一副本后，这些会话会在工具结束的时间点附近集中返回：每条请求都能命中缓存，却挤在同一个副本排队，其他副本却还有空闲算力。

vLLM-Router 团队在这次实验构建中把调度对象从单条请求扩展为多轮「程序」（Program）：用 Program ID 串联同一智能体的各轮请求，配合分词缓存、面向程序的准入控制、感知 KV 缓存的负载均衡和会话亲和性。在同置 C128 负载下与 vLLM-Router 0.1.15 基线相比，客户端平均提前 5.58 秒拿到首个 token（15.65 秒对 21.23 秒），平均端到端延迟从 70.68 秒降到 69.47 秒（下降 1.71%），输出吞吐基本持平（+0.14%）。收益主要集中在首 token 等待，而不是生成速度本身。

## 多轮智能体负载为什么难调度

### 98.6% 的输入是重复的，但 CPU 仍在反复分词

编程智能体每轮把工具输出追加到对话末尾，再重新提交完整上下文。在 AgentX 256k 数据集的一条会话里，第 40 轮的 131,264 个输入 token 中有 129,408 个与上一轮前缀重合，重叠率达 98.6%。该数据集包含 393 个会话、68,266 次模型请求，其中 28,444 次直接来自主智能体（团队称之为顶层请求），每个会话的顶层请求中位数为 48 次。

![AgentX 单会话 40 轮请求的输入前缀重叠情况](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/agentx-session.png)

> 图解：一条会话的前 40 个顶层请求中，绿色部分表示与历史共享的前缀，橙色部分表示新增输入。后续轮次的增量文字很短，但整段文本仍会被重新提交。

引擎可以复用前缀对应的 KV 缓存（即注意力计算中保存的键值状态），跳过大部分预填充计算。但在此之前，分词器仍要在 CPU 上把完整文本切分成 token 并映射为整数 ID。并发一高，对长前缀的重复分词会成为 CPU 瓶颈，推迟首 token 返回并限制集群吞吐。

### 工具调用让算力需求变得断续

一轮推理结束后，智能体可能已经完成，也可能只是在等工具返回。在 AgentX 256k 的 28,051 个轮间间隔中，79.3% 不超过 10 秒，中位数只有 2.40 秒；超过 1 分钟的间隔虽然只占 12.3%，却占了轮间总时长的 89.2%。这里统计时把单个间隔在 600 秒处截断，间隔包含工具执行和用户输入等待时间。

![AgentX 256k 轮间间隔分布](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/agentx-turn-gaps.png)

> 图解：基于 393 个会话的 28,444 个顶层请求统计出的 28,051 个轮间间隔。多数间隔很短，少数长间隔贡献了绝大部分空闲时间。

这种断续性给独立请求调度出了两道难题。如果副本在短工具调用期间接了大量新任务，返回的老会话就要和它们争抢算力与内存带宽，哪怕前缀全部命中也会反复排队；内存吃紧时，引擎还可能驱逐 KV 块，迫使后续重算前缀。反过来，如果在漫长的工具调用期间一直预留容量，又会挡住新任务、让资源闲置。

### 队列最短的副本不一定最先出 token

在 AgentX 256k 的 27,723 对同会话、同模型的相邻顶层请求中，52.5% 共享超过 128,000 个 token；在这一组里，超出共享前缀的新增输入中位数只有 1,600 个 token。

![相邻顶层请求的共享前缀长度分布](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/agentx-shared-prefixes.png)

> 图解：按 64-token 块比较相邻请求的输入前缀，括号内为超过对应阈值的请求对数量。超过半数相邻请求对共享超过 12.8 万 token，增量部分中位数仅 1,600 token。

输入重叠不等于能直接省掉计算。预填充（P）工作节点只能跳过 KV 实际可复用的部分；当预填充与解码（D）分离且支持增量传输时，D 副本缺的 KV 越多，P 需要传输的数据就越多。只按负载路由会低估重算和传输成本，只按最长前缀匹配路由又可能把任务堆到一个副本上，抵消节省下来的计算。路由需要同时权衡每个候选副本的剩余工作量和承接新请求的新增成本。

### 换副本会让 KV 复用打折

模型的回复会成为下一轮提示词的一部分，而生成的 KV 留在执行解码的副本上。即使原副本没有驱逐任何数据，换到缺少这些 KV 的副本也意味着要传输或重算缺失的状态。团队在 AgentX 256k 上模拟了轮询放置（只匹配历史输入前缀，不考虑驱逐或跨副本共享）：固定在同一副本时，未在本地匹配到的输入 token 占 3.1%；轮换到 4 个副本时，这一比例升至 11.2%。

![固定与轮换副本下的本地前缀匹配模拟](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/worker-locality.png)

> 图解：对 28,444 个顶层请求按会话和模型分组做轮询模拟。轮换更多副本会降低本地前缀命中比例，让一部分已在显存里的 KV 无法直接利用。

## vLLM-Router 如何把多轮请求当成一个程序调度

vLLM-Router 把程序生命周期、缓存状态和实时负载放进同一个调度决策里：请求准备阶段复用分词结果，并为容量估算和前缀匹配提供 token ID；准入控制依据工作节点反馈，挑选能接纳程序并为上下文增长留出余量的副本；KV 感知负载均衡比较候选副本的前缀复用收益与当前负载；会话亲和性把放置结果延续到后续轮次。

在预填充/解码分离（P/D 分离）部署下，解码绑定保持不变，预填充可以在每一轮换副本，从而在不放弃 D 端本地 KV 复用的前提下重新分配计算。图中的实线是请求分发，虚线是工作节点上报的反馈。

![vLLM-Router 集群调度架构](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/router-architecture.png)

> 图解：路由层同时接收请求与工作节点反馈，将分词复用、准入判断、KV 状态跟踪和会话绑定组合到同一调度链路中。

### 分词与请求准备：L0/L1 缓存减少 CPU 重复劳动

对于 HTTP 工作节点，路由器可以按需从后端请求 token ID；对于由 vLLM Rust 前端提供的 gRPC 工作节点，路由器直接用 `vllm-chat` 和 `vllm-tokenizer` 这两个 Rust crate 在本地渲染聊天模板并分词，把 token ID 发给工作节点推理。这些 token ID 同时复用于前缀匹配和重试，省去一次网络往返和重复分词。

分词缓存分两级：L0 对完全相同的输入直接返回缓存的 token ID；智能体追加工具输出后，L1 复用已验证分词边界内的最长匹配前缀，只对剩余文本编码。

团队用两个每次返回 8 个 token 的模拟 Rust gRPC 工作节点隔离前端开销。开启 L1 后，前端准备时间中位数从 58–70 ms 降到 3.2–3.5 ms，客户端首 token 时间（TTFT）中位数下降 46.8%–49.0%。这是模拟后端下的前端测试，用来排除推理时长波动的影响。

![L0/L1 分词缓存对前端耗时与 TTFT 的影响](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/l1-tokenizer-cache.png)

> 图解：从左到右依次为模板渲染与分词耗时、前端准备总耗时、客户端 TTFT。L1 主要压缩的是分词和前端准备阶段的时间。

### Agent-Aware 准入控制：一次准入覆盖多轮，按需保留位置

准入控制以 Program 为单位运作。同一用户任务里的主智能体和子智能体可以使用不同的 Program ID，各自独立申请准入。开启全局排队后，每个模型池维护一个待处理队列，同时服务新程序和恢复运行的程序。达到活跃程序数上限或等待请求过多的副本停止接纳新程序；新程序在选定副本前先不绑定位置，以便负载变化时重新考虑放置。

首轮准入时，调度器根据输入长度和预期输出长度估算当前轮的 KV 占用，排除容量不足的副本。容量估算优先使用工作节点上报的 KV 用量，否则按活跃程序的逻辑分配量估算。它还会估算未来轮次的增长：用预计剩余轮数乘以每轮平均新增 token 数。在同置部署（预填充和解码在同一副本）中，这部分余量影响能否准入，但计费上只为当前轮预留容量。

正式确认准入前，调度器会再次检查容量，避免多个程序同时认领同一块空间：同置看执行副本，P/D 分离看 D 副本。检查通过后程序进入活跃状态。一次准入可以覆盖多轮，但网关仍逐条分发请求。为了限制 D 端积压，网关可以限制每个 D 副本的在途请求数，从请求发往 P 开始计入，直到解码完成才释放。

调度器还可以优先派发预填充量较小的请求，并给等待时间超过阈值的最老请求最高优先级，防止大请求被小请求反复插队。

![Agent-Aware 程序准入与保留期示意](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/program-admission.png)

> 图解：绿色表示程序在保留期内直接继续运行，橙色表示暂停后的程序重新申请准入。保留期内无需重新走完整准入流程。

#### 用成本模型决定批量放宽与保留时长

成本模型把收益和代价统一换算成时间。在同置副本装得下当前轮、却留不出增长余量时，调度器会估算更大批次能节省多少解码时间，只有当这部分节省足以覆盖新增的预填充和预期重算开销时，才放宽增长检查。在 P/D 分离模式下，增长余量不足的 D 副本直接不具备候选资格。

轮间保留多久则由动态保留策略（Progress-TTL）决定。调度器对副本近期的轮间间隔拟合对数正态分布，估计下一轮在每个候选保留期内到达的概率，再估算重算风险 token 所需的预填充时间和对并发解码的影响。在保留期内，等工具的程序仍占用副本的活跃程序名额——引擎虽然能处理其他请求，但保留位置越久，新程序等位越久，模型用平均保留时长估计这部分代价：

$$
\text{期望净收益} = P(\text{下一轮在到期前到达}) \times \text{重算时间} - \text{平均保留时长}
$$

调度器选择期望净收益最高的保留时长，默认上限为 10 秒（`max_acting_ttl_seconds`）；历史样本太少或收益不划算时可以立即暂停程序。下一轮到达或计时器到期都会结束保留期。

保留结束时，程序释放逻辑容量，物理 KV 块及驱逐仍由引擎管理，下一轮重新申请准入。在同置全局队列下，系统会优先尝试原副本；达到等待上限的程序获得优先级，达到连续轮数上限的程序会让位一次给同优先级的同伴。保留期内返回的程序直接保留准入，超出原 KV 预留量时才重新检查容量。收到显式结束信号后，未完成请求处理完即清理状态；长期暂停且无结束信号的程序记录也会被回收。

### KV 感知负载均衡：跟踪缓存状态，再比较剩余工作量

路由器通过 ZeroMQ 订阅工作节点的 KV 事件，在块存储、驱逐和清空时更新每个副本的近实时前缀索引；一旦发现事件序列号断档，就使受影响的索引失效并尝试重放。

匹配请求时按引擎的块大小和哈希规则查询索引，匹配价值取决于两点。一是 KV 所在层级：设备显存里的块可立即复用，主机内存或外部存储里的块要按搬运成本折算收益。二是混合注意力结构：全注意力要求连续前缀；滑动窗口注意力检查恢复点之前的窗口；带对齐检查点的线性注意力要求检查点状态匹配；压缩稀疏注意力要求对齐压缩比。遵循 vLLM 工作节点的规则，调度器取所有缓存组都能恢复的最长前缀。

![KV 感知路由在混合注意力下的公共复用边界](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/kv-aware-routing.png)

> 图解：混合注意力面板中的方块、圆角矩形、菱形和梯形分别代表全注意力、滑动窗口、线性和压缩稀疏注意力；蓝色竖虚线标出各缓存组可共同复用的边界。

在具体打分上，同置 P/D 首轮会用网关的在途请求数与工作节点上报的请求数中的较大值，减少上报滞后带来的偏差。有前缀命中时，把剩余预填充量加到未缓存 token 数上，再乘以放置后的预计请求数，取分数最低者；所有候选都没有前缀命中时，先比活跃请求数，再用剩余预填充量打破平局。

P/D 分离时，首轮偏向预计上下文占用最小的 D 副本，本地 KV 命中不增加新占用，还能在增量传输中跳过。每轮派发前，调度器还会评估用 P 预填充还是让 D 在本地补算缺失后缀：

- **Prefill Progress（预填充进度跟踪）**：派发时估算请求的预填充量，P 通过 gRPC 流式上报剩余 token 数，调度器据此扣掉已完成工作，并在实际缓存命中少于预期时上调估算。每轮汇总每个 P 的在途剩余工作、排队工作和新请求需重算的 token 数，选总工作量最小的 P。
- **Prefill Bypass（D 端本地预填充绕过）**：如果 D 支持本地预填充、当前空闲且能复用缓存前缀，当输入未缓存比例较小或候选 P 繁忙时，可以绕过 P。D 在执行前再核对一次重算预算，装得下就本地补算后缀并解码，同时省掉 P 端排队和 KV 传输；否则仍交给 P。

### 会话亲和性：绑定副本，但不锁死物理 KV

会话亲和性通过 Program ID 查找已有绑定：同置模式复用执行副本，P/D 分离复用 D 副本。即使预填充位置变了，同一个 D 仍能复用本地 KV。

准入和亲和性的生命周期被刻意分开：暂停的程序可以保留副本绑定，恢复时优先尝试原副本，只有原副本离开资源池才另选。绑定并不在显存里钉住 KV 块，能否复用仍取决于前缀匹配和块是否驻留。

## AgentX 回放实验：吞吐、延迟与实际取舍

### 实验设置与比较边界

团队在两套集群上回放 AgentX Full（`semianalysis_cc_traces_weka_062126`，含 393 个源会话和 98,827 次模型请求）：

- **模型与引擎**：DeepSeek-V4.1-Flash-1017，vLLM 0.32.0 配合 DSpark 投机解码。H20-3e 开启前缀缓存，每个数据并行（DP）rank 最多 32 条并发序列、每批最多 8,192 token。昇腾 910C 使用 vLLM-Ascend 0.32.0 和 W4A8 量化。
- **硬件与并行方式**：两套集群各两台服务器。每台 H20-3e 服务器有 8 张 140 GB GPU，单节点 TP4 × DP2；同置时两个节点都做预填充和解码，P/D 分离时一个节点做 P、一个做 D。每台昇腾 910C 服务器有 16 个 64 GB die，只测同置，单节点 DP4 × TP4。
- **负载回放**：InferenceX AgentX Harness 1.0.14 按原始轮次顺序发送流式 HTTP 请求并保留子智能体依赖；某条 trace 及其子任务全部空闲时，间隔在 300 秒处封顶，整场回放空闲时在 10 秒处封顶。每个数据点来自一次独立回放，测量窗口 1 小时，随机种子 42。
- **基线与补丁**：基线 vLLM-Router 0.1.15 是引入程序调度前的最后一个版本，使用会话级一致性哈希。四套 H20-3e 配置都打了同一个回填的 NIXL 修复；0.1.15 用 Python HTTP 服务，Dynamo 用打包的 `vllm-rs` 前端，SMG 用其 Rust gRPC servicer；只有实验版 vLLM-Router 额外给工作节点打了 P 端逐请求预填充进度和 D 端短后缀绕过的本地 KV 预算检查补丁。实验配置后来通过 PR #797 合入 main。

| 系统 | 路由器到工作节点协议 | 启用的功能 |
| --- | --- | --- |
| vLLM-Router（实验构建） | gRPC | 分词缓存、Agent-Aware 准入控制、KV 感知负载均衡、会话亲和性 |
| vLLM-Router 0.1.15 | HTTP | 一致性哈希 |
| Dynamo v1.7.0 | gRPC | 分词缓存、KV 感知路由、会话亲和性、ThunderAgent 准入 |
| SMG v1.15.0 | gRPC | 分词缓存、KV 感知路由、会话亲和性、单一请求类的全局优先级准入 |

需要注意，这是完整配置之间的对比：工作节点协议、分词缓存和调度策略同时变化，无法把效果单独归因于某一项功能。H20-3e 测了并发会话数 C8、C32、C64、C128，昇腾 910C 测了 C16、C32、C64、C96，每个部署内各系统配置固定。指标只统计在测量窗口内开始并完成的成功请求；输出吞吐为这些请求的输出 token 总数除以 3,600 秒，TTFT、单 token 生成时间（TPOT）和端到端延迟（E2E）均报告均值、P50、P95、P99，且 TTFT 和 E2E 都包含网关和引擎内的等待。

### 同置部署：C64 吞吐最高提升 25.47%，C128 把等待挪到了解码段

在 H20-3e 上，吞吐最高点出现在 C64：vLLM-Router 达到 1,788.05 output tokens/s，比 0.1.15 高 5.51%，比 Dynamo 高 12.41%，比 SMG 高 1.50%。在 C8，vLLM-Router 与 SMG 基本打平（356.88 对 356.23 tokens/s，差 0.18%）；在 C128 与 0.1.15 也基本打平（1,854.10 对 1,851.55 tokens/s，差 0.14%），但比 Dynamo 和 SMG 分别高 3.32% 和 3.45%。C128 时它一小时内比 0.1.15 多完成了 140 个请求，平均每个请求的输出少约 16 个 token。由于每个配置只回放一次，团队把小差异视为实际平局。

![H20-3e 同置输出吞吐](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/colocated-h20-throughput.png)

> 图解：柱状对应左轴的实测输出吞吐，折线对应右轴相对 0.1.15 的百分比变化（蓝色虚线为 0%）。vLLM-Router 在 C64 的吞吐优势最明显，在 C8 和 C128 与基线接近。以下图表坐标轴均为线性刻度。

昇腾 910C 上四个系统都在 C64 达到吞吐峰值：vLLM-Router 为 994.85 output tokens/s，比 0.1.15（792.93）高 25.47%，比 Dynamo（939.67）高 5.87%，比 SMG（829.68）高 19.91%；在 C32 与 SMG 的差距只有 0.58%。

到了 C96，四个系统全部变慢：平均 TPOT 升到 C64 时的 2.5–3.4 倍，平均 E2E 增量中 93%–94% 来自首 token 之后的生成阶段。vLLM-Router 的平均 TPOT 从 63.72 ms 涨到 216.49 ms，一小时内完成请求数从 5,300 降到 3,442，平均回复长度从 676 token 缩短到 599 token，吞吐落到 572.67 tokens/s。更高并发在这里带来的是解码端拥塞，而非更高产出。

![昇腾 910C 同置输出吞吐](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/colocated-910c-throughput.png)

> 图解：四个系统在 C64 同时见顶，C96 明显回落。vLLM-Router 的相对领先幅度在 C64 最大，说明其准入与负载分配在接近容量拐点时作用更突出。

端到端延迟方面，H20-3e 的 C128 下 vLLM-Router 平均 E2E 为 69.47 秒，比 0.1.15、Dynamo、SMG 分别低 1.71%、6.02%、3.80%，但 P99 比 Dynamo 高 0.76 秒。

![H20-3e 同置端到端延迟](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/colocated-h20-e2e.png)

> 图解：高并发下 vLLM-Router 的平均 E2E 最低，但并非所有分位数都占优，例如 C128 的 P99 略高于 Dynamo。

昇腾 910C 的 C64 下，vLLM-Router 的平均 E2E 和 P99 比 0.1.15 分别低 26.45% 和 33.39%：平均 E2E 从 52.09 秒降到 38.31 秒，省下的 13.78 秒里有 12.71 秒来自首 token 之后的生成。它的平均 E2E 还比 Dynamo 低 12.43%、比 SMG 低 19.05%；P99 为 277.81 秒，优于 Dynamo 的 315.47 秒和 SMG 的 325.13 秒。

![昇腾 910C 同置端到端延迟](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/colocated-910c-e2e.png)

> 图解：C64 时 vLLM-Router 把端到端延迟的大头——解码阶段——压了下来，而不仅是缩短首 token 前的等待。

首 token 时间上，H20-3e 并非一路领先：SMG 在 C8、C32、C64 的平均 TTFT 最低（例如 C32 为 1.03 秒，vLLM-Router 为 1.17 秒）。到 C128，vLLM-Router 的平均 TTFT 最低，为 15.65 秒，比 0.1.15 低 26.26%；那一小时内，它的 L1 缓存复用了约 7.04 亿 token 的分词结果。

![H20-3e 同置 TTFT](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/colocated-h20-ttft.png)

> 图解：低并发时 SMG 平均 TTFT 更低，并发拉满到 C128 后排队成为主导因素，vLLM-Router 的优势才显现出来。

昇腾 910C 上，vLLM-Router 的平均 TTFT 在四个并发档位比 0.1.15 低 12.00%–33.35%。C64 时从 3.21 秒降到 2.14 秒，比 Dynamo 低 16.23%、比 SMG 低 26.04%；C16 时 SMG 最低（914 ms），vLLM-Router 为 938 ms。

![昇腾 910C 同置 TTFT](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/colocated-910c-ttft.png)

> 图解：在昇腾平台上 vLLM-Router 各档位平均 TTFT 均优于 0.1.15，但极低并发下并非绝对第一。

TPOT 揭示了吞吐和延迟交换的另一面。C64 时 vLLM-Router 在两个平台上的平均 TPOT 都最低；昇腾 910C 上为 63.72 ms，比 0.1.15、Dynamo、SMG 分别低 30.46%、14.89%、20.64%。但在 H20-3e 的 C128，它的平均 TPOT 是四者中最高的：65.31 ms，而 0.1.15、Dynamo、SMG 分别为 57.86、64.22、62.94 ms。与 0.1.15 相比，首 token 平均早到 5.58 秒，后续 token 却多花 4.37 秒生成，最终平均 E2E 只短了 1.21 秒。换言之，调度把更多序列同时放进了引擎，首 token 更快了，单条请求的解码速度被摊薄了一些。

![H20-3e 同置 TPOT](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/colocated-h20-tpot.png)

> 图解：C64 时 vLLM-Router 的 TPOT 最低，C128 时反而最高。结合前面的 TTFT 和 E2E 图看，可以清楚看到「少等队列、多花时间解码」的交换关系。

![昇腾 910C 同置 TPOT](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/colocated-910c-tpot.png)

> 图解：昇腾平台 C64 的 TPOT 优势直接转化为生成阶段的耗时缩减，解释了 E2E 节省主要来自首 token 之后的现象。

### 对齐同一批请求后，收益来自哪里

上面的 TTFT 图统计的是各系统在窗口内成功完成的全部请求，系统间完成的请求集合并不完全相同。为了比较同一批模型调用，团队筛选出四个系统在 C128 都完成的请求，按源 trace（`source_trace_id`）、会话（`conversation_id`）和轮次（`turn_index`）匹配，剔除取消、报错、超上下文上限跳过和窗口内未完成的请求。6,728 个匹配项中有 1 个输出长度在各系统间不一致，最终剩 6,727 个请求；主智能体和每个子智能体的轮次分开计数，每条匹配请求等权。

在 1,232 个首轮请求中，vLLM-Router 四项统计全部最低：均值 14.54 秒、P50 为 9.58 秒、P95 为 44.18 秒、P99 为 65.00 秒。在 5,495 个后续轮次中，它的均值（17.40 秒）和 P99（85.10 秒）最低；Dynamo 的 P50 最低（6.19 秒），SMG 的 P95 最低（44.47 秒）。

![H20-3e C128 匹配请求的分轮次 TTFT](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/colocated-h20-by-turn.png)

> 图解：只比较四个系统共同完成的 6,727 条请求后，首轮的改善尤为明显，说明首轮放置对后续多轮排队的连锁影响很重要。

主智能体后续轮次按轮间间隔分组后，还能看到一个细节：间隔不超过 10 秒的 1,502 条请求里，四个系统的平均 TTFT 都更低，其中 Dynamo 最低（15.56 秒），vLLM-Router 为 17.72 秒；间隔超过 60 秒的 228 条请求里，vLLM-Router 平均 TTFT 最低（24.27 秒）。不过两组包含的请求不同，这个对比本身不能隔离间隔时长对 TTFT 的因果作用。

把四个系统的策略拆开对照，可以更清楚地解释这些差距：

- **对比 0.1.15**：两版的后续轮次都偏好原副本，前缀命中率也都在 95% 左右。区别在于 0.1.15 用一致性哈希决定首轮落点，而 vLLM-Router 首轮先按可用容量过滤副本，再比较剩余工作量和可复用前缀。C128 时，四个副本平均运行的序列总数从 107.03 升到 118.73，但平均引擎排队时间从 19.58 秒降到 8.52 秒，另加 5.63 秒网关准入等待；合计排队估算约 14.14 秒，比 0.1.15 少约 28%。在 5,495 条匹配后续轮次上，平均 TTFT 从 22.03 秒降到 17.40 秒。（14.14 秒是把未四舍五入的分阶段均值相加得到的估算值，各阶段计数覆盖的请求集合略有差异。）
- **对比 Dynamo**：在团队配置中，Dynamo 的 ThunderAgent 偏好分给活跃程序 token 数最少的合格副本，KV 选择器在该副本保持合格期间遵循这一选择。vLLM-Router 把程序准入与具体放置分开，先筛容量，再按并发数、剩余预填充量和前缀复用潜力排序。匹配首轮的平均 TTFT 从 Dynamo 的 37.85 秒降到 14.54 秒，少了 23.31 秒（61.6%），首轮改善是主要来源。
- **对比 SMG**：SMG 按单条请求准入，达到全局在途上限时后续轮次也要排队。vLLM-Router 在保留期内允许程序无需重新准入直接继续，后续轮次平均 TTFT 为 17.40 秒，SMG 为 20.26 秒；后续轮次贡献了全部匹配请求总 TTFT 差距的约 65%。

### P/D 分离部署：P 队列更均衡，但 D 槽位与网关排队成为新约束

P/D 分离时，vLLM-Router 在 H20-3e 四个并发档位的平均 TTFT 都是最低。输出吞吐在 C8 和 C32 与 SMG 相差不到 1%；C128 达到 2,275.10 output tokens/s，比 0.1.15、Dynamo、SMG 分别高 2.28%、9.63%、1.27%。不过 C64 的吞吐最高者是 SMG（1,979.58 tokens/s，vLLM-Router 为 1,954.79）。

![H20-3e P/D 分离输出吞吐](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/disaggregated-throughput.png)

> 图解：vLLM-Router 在最高并发 C128 吞吐领先，但在 C64 略低于 SMG，整体吞吐差距比 TTFT 差距小。

端到端延迟的取舍更明显：C64 平均 E2E 最低的是 SMG（21.84 秒，vLLM-Router 为 22.36 秒）；在 C8、C32、C64，vLLM-Router 的 P99 E2E 都高于三个基线。到了 C128，它的平均和 P99 E2E 才同时最低，分别为 56.20 秒和 266.56 秒，平均 E2E 比 0.1.15、Dynamo、SMG 分别低 8.86%、19.04%、9.24%。

![H20-3e P/D 分离端到端延迟](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/disaggregated-e2e.png)

> 图解：中低并发下 vLLM-Router 的尾部 E2E（P99）偏高，直到 C128 高负载下才体现出平均与尾部延迟的双重优势。

C128 的平均 TTFT 分别为 37.64 秒（vLLM-Router）、41.30 秒（0.1.15）、51.90 秒（Dynamo）和 44.17 秒（SMG），但 vLLM-Router 的 P99 TTFT 高于 Dynamo。

![H20-3e P/D 分离 TTFT](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/disaggregated-ttft.png)

> 图解：vLLM-Router 在所有并发档位拿到最低平均 TTFT，但 C128 的 P99 尾部表现不如 Dynamo。

TPOT 方面，C8、C32、C64 的平均 TPOT 比 0.1.15 高 7.8%–9.6%。C128 时顺序反转（20.65 ms 对 21.73 ms），但仍比 Dynamo 和 SMG 慢约 1 ms/token。与 C128 的 E2E 结果一致：节省的首 token 等待超过了生成端多花的时间。

![H20-3e P/D 分离 TPOT](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/disaggregated-tpot.png)

> 图解：除 C128 外，vLLM-Router 的单 token 生成时间略高于 0.1.15，它的端到端收益并不是靠解码提速实现的。

负载曲线解释了 TTFT 改善的来源。0.1.15 用一致性哈希同时固定每个会话的 P 和 D，vLLM-Router 保持 D 不变、每轮重新选择 P。C128 时两者 P 端前缀命中率都在 95% 左右，但两个 P 队列长度的平均绝对差从 29.22 个请求降到 9.33 个，缩小了 68.1%。

P 端平均引擎排队时间从 29.27 秒降到 14.88 秒，D 端从 6.98 秒降到 1.58 秒。代价是实验构建在网关侧也排起了队：网关平均等待估算为 16.87 秒，其中 1.97 秒用于程序准入，14.90 秒用于等目标 D 释放新的在途名额。把各阶段均值相加，总排队估算约为 33.33 秒，对比 0.1.15 的 36.25 秒（同样存在各阶段统计请求集合略不同的限制）；反映到客户端，平均 TTFT 从 41.30 秒降到 37.64 秒，净减 3.66 秒。在按 Figure 13 同样方式匹配的 7,252 条请求上，包含网关等待的平均 E2E 缩短了 6.88 秒（56.095 秒对 62.978 秒）。

![H20-3e P/D 分离 C128 负载分布](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/From-Requests-to-Programs-Agent-Aware-Scheduling-in-vLLM-Router/images/disaggregated-load.png)

> 图解：约每 15 秒采样一次。左图为两个 P 队列长度差的绝对均值，越小说明分配越均匀；右图为两个 D 副本平均运行的序列数。队列均衡度改善的同时，D 端并发数也随系统不同而变化。

与另外两个基线相比，机制差异也能对应到数据上。Dynamo 开启 P 端软亲和后，在观察到的 6,093 对相邻请求中全部保持在同一个 P 上；vLLM-Router 利用实时预填充进度估算每个 P 剩余要处理的 token（在途、排队和新请求未缓存部分），P 队列长度平均差比 Dynamo 小 40.8%。两个 D 副本的平均运行序列数分别为 43.80（vLLM-Router）、37.91（Dynamo）和 45.78（0.1.15）——并发序列更多的系统并没有因此拿到更高吞吐，单看 D 端并发数预测不了输出吞吐。

SMG 按到达顺序在全局在途上限处排队，而 vLLM-Router 每轮结束就释放 D 槽位，同时可以保留程序准入。在竞争同一个 D 槽位的请求中，派发计数显示 5,262 次选择依据重算成本、1,593 次依据等待时间。C128 下平均 TTFT 为 37.64 秒（SMG 为 44.17 秒），平均 E2E 低 9.24%。

## 如何启用，以及还有哪些问题没解决

KV 感知的程序调度已经合入 vLLM-Router 主分支。团队给出的接入要点是：在 gRPC 工作节点上开启前缀缓存和 KV 事件，并在同一智能体的每一轮请求里带上相同的 Program ID。主智能体和需要独立调度的子智能体可以用不同 Program ID。

同置部署的示例假定纯文本聊天响应、两个各含一个 DP rank 的全注意力 gRPC 工作节点，需要把示例中的 `131072` 替换为引擎报告的每 rank KV 缓存 token 容量，并把每个工作节点映射到其 HTTP metrics 基础 URL，方便路由器查询实时负载与 KV 占用。P/D 分离部署则使用带 NIXL pull 的静态 gRPC 工作节点，给 P 和 D 都设置 `--policy kv_aware`，配置每个 D rank 的 KV 容量、映射 P/D 指标端点并关闭批量收益准入（batch-gain admission）；还可以选择计入排队预填充工作量、限制每个 D rank 的在途请求数，以及开启 D 端本地预填充。预填充进度上报要求 vLLM 构建包含 #68044，在 P 上用 Rust gRPC 前端加 `--enable-prefill-progress` 开启；短后缀绕过 P 则要求 D 声明支持本地预填充，并用自身 KV 缓存强制执行 token 预算。

这套方案目前最扎实的证据来自固定 trace 回放和单一小时的测量窗口，而且 P/D 分离下收益伴随着更高的网关等待、D 在途名额约束和部分档位更差的尾部延迟。团队在展望中列了两个方向：一是面向强化学习多轮 rollout 做轨迹级调度，避免少数长轨迹拖住整批任务；二是在线调参，根据排队延迟、缓存复用和吞吐动态调整准入上限、保留时长和放置权重。

对正在跑多轮编程或工具调用智能体、且前缀命中率已经很高的团队来说，这套思路值得关注的理由很直接：当 95% 的缓存命中仍换来近 20 秒排队时，瓶颈往往不在算得不够快，而在任务被放置和放行在了哪里；但在生产接入前，仍需用自己的负载复核 D 端槽位占用和 P99 延迟的变化。

> 本文参考自 [From Requests to Programs: Agent-Aware Scheduling in vLLM-Router](https://vllm.ai/blog/2026-12-28-vllm-router-agent-aware-scheduling)