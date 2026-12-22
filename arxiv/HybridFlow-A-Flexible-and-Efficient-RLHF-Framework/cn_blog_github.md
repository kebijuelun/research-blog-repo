# HybridFlow：混合控制与零冗余重分片，加速 RLHF

RLHF 把多个大模型的训练、推理和自回归生成串成一张数据流图，既有难维护的跨模型通信，也有严重的 GPU 空闲与权重搬运开销。HybridFlow 要解决的是：如何让研究者用少量代码灵活改写 RLHF 算法，同时让这套分布式系统高效运行。它的核心思路是“节点间单控制器、节点内多控制器”，再配合零显存冗余的 3D-HybridEngine 和自动设备映射。实验覆盖 PPO、ReMax、Safe-RLHF 以及 7B 至 70B 模型，相比 DeepSpeed-Chat、OpenRLHF 和 NeMo-Aligner 实现了 **1.53×～20.57×** 的吞吐量提升；在 70B 模型上，训练与生成之间的转换开销最高降低 **89.1%**。

## RLHF 为什么会变成分布式系统难题

传统强化学习可以表示为有向无环图：节点是神经网络计算，边是数据依赖。到了 RLHF，每个节点不再只是一次普通网络计算，而可能是一套使用张量并行、流水线并行和数据并行的大模型程序；每条边也不再是简单传值，而是不同并行布局之间的多对多数据重分片。

以 PPO 为例，系统通常包含四类模型：

- **Actor**：正在优化的策略模型，负责生成响应并参与训练。
- **Critic**：估计价值，参与前向计算和训练。
- **Reference Policy**：计算参考 log probability，用来约束 Actor 的更新幅度。
- **Reward Model**：根据 prompt 和 response 计算样本级或 token 级奖励。

一次迭代可以分为三个阶段。

1. **Generation**：Actor 对一批 prompt 做自回归生成。
2. **Preparation**：Critic、Reference Policy 和 Reward Model 分别计算 value、参考 log probability 与 reward。
3. **Training**：Actor 和 Critic 根据前序结果计算 Loss Function，并通过 Adam 更新参数。

![PPO、Safe-RLHF 与 ReMax 的数据流图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/fig_dataflow_2.png)

> 图解：①、②、③分别表示生成、准备和训练阶段。PPO 使用完整的四类模型；Safe-RLHF 增加 cost model 与 Actor 预训练损失；ReMax 为降低方差增加一次生成，同时移除 Critic。三者共享基本阶段，却有不同的节点和数据依赖，因此框架不能只把 PPO 流程写死。

这些模型的并行方式也不同。数据并行（DP）切分输入批次，流水线并行（PP）切分模型阶段，张量并行（TP）切分参数张量；三者组合成常见的 3D Parallelism。训练需要保存参数、梯度和优化器状态，推理只需保存参数，自回归生成还依赖 KVCache。相同的并行配置很难同时适合这些负载。

### 单控制器灵活，多控制器高效

分布式机器学习常见两种控制方式。单控制器掌握全局数据流和设备视图，便于安排执行顺序与资源映射，但如果连节点内部的每个算子都由它调度，大模型计算会产生很高的控制开销。多控制器让每个设备独立执行程序，控制消息主要沿本机 CPU 到 GPU 的路径传递，效率更高，却要求开发者手工穿插 collective communication、计算和点对点传输。

![RLHF 系统中的编程模型对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/fig_programming_rlhf_withcode_test.png)

> 图解：左侧多控制器方案中，每个模型运行独立程序，模型之间还要在准确的位置实现 send/receive；右侧 HybridFlow 由单控制器协调模型，每个模型内部仍用多控制器执行分布式计算。灰色节点表示当前时刻未执行的操作。

现有框架因此陷入两难：单控制器善于表达数据流，却不适合直接调度节点内的大规模计算；多控制器计算高效，但修改一个节点的数据依赖，往往要同步修改所有相关节点。HybridFlow 的关键判断是，RLHF 数据流节点数量不多，跨节点调度开销相对模型计算很小，所以应该把两种控制方式放在各自最擅长的层级。

### 三个直接影响性能的特征

**第一，模型负载异构。** Reference 和 Reward 只做前向计算，Actor 与 Critic 还要训练；实际任务还可能用 7B Actor 搭配 70B Critic 和 Reward Model。框架需要允许每个模型独立选择并行策略和底层引擎。

**第二，Actor 训练与生成不平衡。** 两者可占一次 RLHF 迭代总时间的 58.9%。训练通常是 compute-bound，需要较大的模型并行度；生成通常是 memory-bound，更小的模型并行度和更大的数据并行度往往能提高设备利用率。但改变并行布局就意味着重分片：70B Actor 每轮可能涉及 140GB 权重传输，在训练与生成位于不同设备时，权重同步最高可占一轮迭代的 36.4%。

**第三，模型放置没有 universally optimal 的答案。** 分开放置可以让无依赖的模型并行执行，却会在其他阶段留下空闲 GPU；放置在同一组 GPU 上能分时复用资源，又必须顺序执行以避免资源争用和 OOM。

![一种模型放置方案及其执行过程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/fig_placement.png)

> 图解：数字块表示 GPU。虚线框内的模型位于不同设备集合，可以并行计算；蓝色的 Reference 与绿色的 Reward Model 共用设备，只能按时间片顺序执行。Actor 与 Critic 分开训练虽然能并行，但在其他阶段会出现约三分之一的 GPU 空闲时间。

### 现有框架的能力边界

下表把论文中的系统比较转成文字。数字 1～6 分别对应响应生成、Reward 推理、Reference 推理、Critic 推理、Actor 训练和 Critic 训练。

![PPO 执行图例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/fig_table_caption.png)

> 图解：这是后续执行模式图的统一图例，用编号标示一次 PPO 迭代中的六类操作。

| 对比维度 | DeepSpeed-Chat | OpenRLHF | NeMo-Aligner | HybridFlow |
|---|---|---|---|---|
| 并行策略 | 训练 ZeRO，生成 TP | 训练 ZeRO，生成 TP | 训练和生成均用相同 3D Parallelism | 训练支持 3D、ZeRO、FSDP，生成支持 3D Parallelism |
| Actor 权重 | ZeRO 到 TP 的模型重分片 | 两阶段各持有一份权重 | 两阶段共享相同模型切分 | 零冗余模型重分片 |
| 模型放置 | 全部模型共用设备 | 各模型使用独立设备 | Actor/Reference 与 Critic/Reward 分组共用 | 支持多种放置方案 |
| 执行模式 | 所有模型顺序执行 | 固定独立放置下的执行模式 | 固定分组放置下的执行模式 | 支持多种执行模式 |

![DeepSpeed-Chat 的 PPO 执行模式](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/fig_dschat.png)

> 图解：DeepSpeed-Chat 将所有模型放在同一组设备上，六类操作依次执行。设备复用充分，但模型负载不均衡时无法通过跨模型并行缩短阶段时间。

![OpenRLHF 的 PPO 执行模式](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/fig_openrlhf.png)

> 图解：OpenRLHF 将模型放到不同设备，可在准备和训练阶段并行部分计算；生成阶段只有 Actor 工作，其余模型占用的设备会空闲。

![NeMo-Aligner 的 PPO 执行模式](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/fig_nemoaligner.png)

> 图解：NeMo-Aligner 采用 Actor/Reference、Critic/Reward 两组放置。它能并行部分阶段，但训练与生成沿用相同模型切分，生成效率和权重布局都受到限制。

## HybridFlow 的整体架构

HybridFlow 由三部分组成：**Hybrid Programming Model** 负责表达和调度数据流，**3D-HybridEngine** 负责 Actor 训练与生成之间的高效切换，**Auto-Mapping Algorithm** 负责搜索设备分配、模型放置和并行策略。

![HybridFlow 架构](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/fig_architecture.png)

> 图解：用户侧提供模型规格、设备放置和各阶段的并行策略；单控制器据此初始化模型与虚拟资源池，并协调跨模型 Transfer Protocol。各设备上的 ParallelWorker 建立并行组，接入训练、推理和生成引擎；Actor 的阶段切换交给 3D-HybridEngine。

系统启动时需要三类输入：各模型的结构与规模、Auto-Mapping 得到的放置方案、每个模型在每个阶段的并行配置。单控制器把操作分发到设备，多控制器程序完成实际的分布式计算。跨模型传递的是 prompt、response 和其他模型输出；Actor 自身权重的训练—生成重分片则由专门引擎处理。

这种拆分的价值在于，算法代码只描述“算什么、按什么依赖执行”，设备代码负责“怎样高效算”，映射算法负责“放在哪里算”。接下来先看最直接影响开发体验的编程模型。

## 混合编程模型：把算法、通信和并行实现拆开

### 节点内：用 Worker 封装分布式计算

HybridFlow 提供 `3DParallelWorker` 基类，根据分配到的设备初始化模型权重并建立 PP、TP、DP 并行组。Actor、Critic、Reference 和 Reward 的模型类继承该基类，把生成、前向、反向和优化器更新封装成原语 API。

这些 API 可以复用现有系统代码。例如，`ActorWorker.update_actor` 的内部计算与 Megatron-LM 预训练脚本相似。除 3D Parallelism 外，框架还提供 `FSDPWorker` 和 `ZeROWorker`，让不同模型选择不同并行后端。

![HybridFlow 的分层 API 与数据重分片示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/fig_api_code_with_figures_highlight_box.png)

> 图解：左半部分展示模型类、3D 并行配置、`ResourcePool` 和 `3DParallelWorker` 的初始化关系；右半部分展示 Actor 生成到 Critic 推理的异步重分片。控制器先通过 collect function 收集数据 future，再调用目标模型的 distribute function，实际数据最终直接在 GPU 之间按需拉取，不经过中心控制器形成传输瓶颈。

下表列出论文附录中的核心原语。用户修改算法时主要调整数值计算，无需重写底层分布式执行。

| 模型 | API | 计算类型 | 作用 |
|---|---|---|---|
| Actor | `generate_sequence` | 自回归生成 | 根据 prompt 生成 response，并返回各 token 的 log probability |
| Actor | `compute_log_prob` | 一次前向计算 | 计算 prompt 与 response 中各 token 的 log probability；PPO 中可选 |
| Actor | `compute_loss` | 一次前向计算 | 根据预训练数据集计算预训练损失 |
| Actor | `update_actor` | 前向、反向及参数更新 | 根据 advantage、return 和预训练损失更新 Actor，支持 PPO、Safe-RLHF、ReMax、GRPO 等 |
| Critic | `compute_values` | 一次前向计算 | 计算 prompt 与 response 的 value |
| Critic | `update_critic` | 前向、反向及参数更新 | 根据 value 和 return 计算平方误差等 Critic Loss 并更新参数 |
| Reference Policy | `compute_ref_log_prob` | 一次前向计算 | 提供参考 log probability，衡量并约束 Actor 的偏离 |
| Reward | `compute_reward` | 一次前向计算 | 为 prompt 与 response 计算 token 级或样本级奖励 |
| 不绑定模型 | `compute_advantage` | 数值计算 | 根据 value 和 reward 估计 advantage，不执行模型前向计算 |

这个设计的聪明之处在于，算法研究者面对的是稳定的模型操作接口，而 Megatron-LM、FSDP、DeepSpeed 或 vLLM 的变化被留在 Worker 内部。算法数据流和底层引擎可以分别演进。

### 节点间：用 Transfer Protocol 统一重分片

不同模型的并行布局不同，输出数据往往要经过多对多 multicast 才能变成目标模型所需的输入。HybridFlow 用 `@register` 将模型操作与 Transfer Protocol 绑定，每种协议包含两个函数：

- **collect function**：按源模型并行策略聚合输出。
- **distribute function**：按目标模型并行策略分发输入。

数据 future 让控制器不必等待实际计算结束即可继续组织后续依赖。位于不同设备集合的模型在输入就绪后自动执行；共用设备的模型则按调用顺序串行执行。论文称框架提供 8 种协议，附录重点列出以下 6 种，其中 $p,t,d$ 分别表示 Worker 在 PP、TP、DP 组中的 rank。

| Transfer Protocol | Distribute function | Collect function | 典型用途 |
|---|---|---|---|
| `ONE_TO_ALL` | 向所有 rank 广播 | 从所有 rank 收集 | 所有 Worker 使用相同输入并运行相同代码，如模型初始化 |
| `3D_PROTO` | 切分后 scatter 到各 DP rank，并在组内广播 | 从所有 DP 组中 $p=-1,t=0$ 的 Worker 收集并拼接 | Megatron-LM、DeepSpeed 等 3D 并行训练；输出只位于最后流水线阶段 |
| `3D_ALL_MICRO_DP` | 按 micro DP 大小切分，scatter 到各 micro DP 组并在组内广播 | 从各 micro DP 组的 `local_rank=0` Worker 收集并拼接 | 配合 HybridEngine，在训练与推理切换时处理策略模型的 3D 并行数据 |
| `3D_PP_ONLY` | 向所有 rank 广播 | 从各 PP 组中 $t=0,d=0$ 的 Worker 收集并拼接 | 检查权重名称；这些名称在 TP、DP 组内相同 |
| `DP_PROTO` | 将数据切批并 scatter 到所有 DP rank | 从所有 DP rank 收集并拼接 | 数据并行训练 |
| `ALL_TO_ALL` | 不执行操作 | 从所有 rank 收集 | 调试时手工指定各 Worker 输入并分别检查输出 |

用户也可以实现自己的 collect 与 distribute 函数。这样，模型类只关心本地计算，跨节点数据重分片由协议独立完成。

### ResourcePool：把放置方案变成配置

`ResourcePool` 将一组 GPU 虚拟化。多个模型类使用同一个实例时，它们被放到同一组 GPU 上；使用不同实例时，则放到不同设备集合。论文假设不同 `ResourcePool` 之间没有设备重叠。

因此，从“全部共用”切换到“部分拆分”，不需要改写 PPO 算法本身，只需调整资源池与模型绑定。前文提到的灵活性正是由这一层和 Transfer Protocol 共同提供的。

### 用少量代码改写 RLHF 算法

![PPO、Safe-RLHF 和 ReMax 的实现对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/fig_ppo_saferlhf_remax_test.png)

> 图解：PPO 只需 8 行单进程脚本即可依次调用 `compute_values`、`generate_sequences` 等操作，实际操作仍在多 GPU 上以多控制器方式执行。Safe-RLHF 在 PPO 上增加 5 行，引入 cost model 和预训练损失；ReMax 增加一次 Actor 生成调用，并删除 Critic 相关代码。

开发者可以修改 `compute_advantage` 中的 GAE、KL divergence，或替换 Actor/Critic 的 Loss Function，而无需触碰模型并行和数据传输代码。解决了“怎样灵活表达算法”之后，下一个瓶颈就是 Actor 每一轮都要经历的训练—生成切换。

## 3D-HybridEngine：不同并行布局，也不复制一份权重

### 为训练和生成建立两组并行视图

设 Actor 分配到 $N_a$ 张 GPU。训练并行组记为 $p$-$t$-$d$，分别对应流水线阶段数、张量分片数和模型副本数。生成阶段使用 $p_g$-$t_g$-$d_g$-$d$，其中 $d_g$ 是 micro DP 组大小，表示每个训练 DP 副本在生成时进一步拆成多少个 micro 副本。

设备总数满足：

$$
N_a=p\times t\times d=p_g\times t_g\times d_g\times d
$$

因此：

$$
d_g=\frac{p\times t}{p_g\times t_g}
$$

训练通常采用较大的 TP/PP 以容纳模型并提升计算效率；生成则缩小 TP/PP、增加 micro DP 副本，让更多设备并行处理不同 microbatch。两阶段顺序使用同一份逻辑 Actor 权重，避免长期维护两个独立模型副本。

![3D-HybridEngine 的一次 RLHF 迭代](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/fig_hybrid_one_iter_2.png)

> 图解：示例使用 4 张 GPU，训练配置为 1-2-2，生成配置为 1-1-2-2。新一轮先收集上一轮更新后的参数，再向各模型副本分发 prompt 并生成 response；随后收集生成结果，将参数重新组织成训练布局，最后计算损失并更新 Actor。

完整流程可归纳为五步：

1. 收集第 $i$ 轮更新后的 Actor 参数，为第 $i+1$ 轮生成建立布局。
2. 将 prompt 加载到各生成副本，执行自回归生成。
3. 在各 micro DP 组内 all-gather 生成结果。
4. 按训练并行配置重新切分模型参数。
5. 计算 Actor Loss 并更新权重。

### 零冗余的关键不是通信原语，而是分组方式

常规 3D Parallelism 通常让连续 rank 组成 PP、TP 组，再按固定间隔构造 DP 组。如果生成阶段机械沿用这种方法，一些 GPU 上训练与生成需要的权重完全不重叠。为了保留后续训练状态，它们必须额外保存一份参数，并且转换时往往要先聚齐完整模型。

HybridFlow 重新安排生成阶段的 rank：生成 TP、PP 组分别按 $t/t_g$ 和 $p/p_g$ 的间隔选择 rank，micro DP 组则沿生成 TP 或 PP 维度连续分配。这样，每张 GPU 的生成权重与原有训练权重存在可复用部分，all-gather 也只需在较小的 micro DP 组内并行进行。

![两种模型权重重分片方式](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/fig_hybrid_comm_compare.png)

> 图解：示例使用两台各 4 GPU 的机器，训练采用 1-4-2，生成采用 1-2-2-2。普通分组中，G2、G3、G6、G7 等设备的训练和生成权重不重叠，需要灰色区域所示的额外存储；新分组让生成 TP 组变为 [G1,G3]、[G2,G4] 等，使设备可以复用训练权重，并将通信限制在 micro DP 组内。

设 Actor 模型大小为 $M$，训练和生成均使用 $N_a=p\times t\times d$ 张 GPU，论文给出的转换开销如下。

| 指标 | DeepSpeed-Chat | HybridFlow-V（普通分组） | HybridFlow |
|---|---:|---:|---:|
| 通信量 | $\frac{tpd-1}{tpd}M$ | $\frac{tp-1}{tp}M$ | $\frac{tp-t_gp_g}{t_gp_gtp}M$ |
| 参数峰值显存 | $M$ | $M$ | $\frac{1}{t_gp_g}M$ |
| 冗余显存 | $\frac{1}{tpd}M$ | $\frac{1}{tp}M$ | $0$ |

DeepSpeed-Chat 在所有 GPU 间 all-gather，HybridFlow-V 在训练 TP/PP 组内 all-gather，两者都需要先在单卡聚齐完整参数，再按生成布局切分。HybridFlow 只在 micro DP 组内收集远程分片，因此每张 GPU 的峰值参数显存就是生成阶段实际分片大小，且无需为训练分片保留额外显存。

这里的“零冗余”特指训练—生成转换时由权重重分片造成的 GPU 显存冗余。它并不取消生成所需的正常参数分片，而是通过布局设计避免同时保存无法复用的训练副本。

## Auto-Mapping：把放置与并行策略变成搜索问题

编程模型允许多种放置之后，系统还需要决定哪种方案最适合当前模型和集群。HybridFlow 的目标是最小化一次 RLHF 迭代的端到端延迟，输入包括数据流图 $D$、模型集合 $L$、工作负载 $W$、GPU 总数 $N$ 和单卡显存容量 $Q$。

搜索分四层进行：

1. **枚举放置方案。** 对 PPO 的四个模型，共有 15 种集合划分，从完全独立到全部共用设备。
2. **计算最低设备数。** 根据同一 colocated set 内模型的显存需求得到 $A_{min}$，先排除 OOM 方案。
3. **枚举设备分配并搜索并行配置。** 对每个模型调用 `auto_parallel`，根据输入输出形状和计算类型选择低延迟的 $p,t,d$。
4. **估算整图延迟并保留最优解。** `d_cost` 按阶段汇总时间，返回最优放置、设备分配和并行策略。

同一设备集合中的模型在相同阶段顺序执行，所以时间相加；不同设备集合可以并行，阶段时间取各集合耗时的最大值。若阶段集合为 $S$，某个放置方案中的设备集合为 $G$，其成本可以概括为：

$$
c_i=\max_{g\in G}\left(\sum_{l\in g}\operatorname{simu}(\hat l,W_i)\right),\qquad
C=\sum_{i\in S}c_i
$$

其中 $\hat l$ 是模型及其并行配置，`simu` 是延迟模拟器。

### 单模型并行策略如何搜索

`auto_parallel` 从避免 OOM 所需的最小模型并行度开始，枚举可行的 TP、PP 组合，再计算：

$$
d=\frac{N_l}{p\times t}
$$

其中 $N_l$ 是分配给模型的设备数。默认每台机器有 $U=8$ 张 GPU，枚举范围受机器内 GPU 数和分配总量约束。训练、推理和生成分别使用分析型模拟器：训练与推理按 compute-bound 建模，生成按 memory-bound 建模。

Actor 还要额外处理两个阶段。系统先搜索训练并行策略并记录显存，再根据 batch size 和最大序列长度估算生成 KVCache；若生成布局无法同时容纳参数和 KVCache，就增大模型并行度，然后比较候选布局的估计延迟。

最坏情况下，设备分配枚举复杂度为：

$$
O\left(\frac{(N-1)!}{(k-1)!(N-k)!}\right)
$$

其中 $k$ 是模型数。HybridFlow 缓存“某模型在 $A$ 张 GPU 上的最优并行策略”，避免它在不同放置方案中重复搜索。算法默认集群由同构 GPU 组成，但可以通过扩展模拟器与并行搜索模块支持异构设备。

## 实现：复用成熟引擎，而不是重写整个技术栈

HybridFlow 约包含 12k 行 Python 代码，各部分的实现重点如下。

- **分层 API：约 1.8k 行。** 单控制器基于 Ray，通过 RPC 协调模型执行顺序与数据传输，中间数据存储在 TensorDict 中。每个模型函数在设备上的独立进程中运行，控制消息由本机 CPU 进程传给对应 GPU。
- **底层引擎。** 训练和推理支持 Megatron-LM、PyTorch FSDP、DeepSpeed，自回归生成使用 vLLM；为适配多控制器，实现将 vLLM 的集中式 KVCache manager 替换为分布式 manager。
- **3D-HybridEngine：约 2.4k 行。** 基于 Megatron-LM 和 vLLM，使用 NCCL 在 micro DP 组内收集并拼接参数。训练与生成权重使用不同内存 buffer：训练期间将生成权重 offload 到 CPU，转换时重新加载；生成结束后将 KVCache offload 到 CPU，下一轮再载回 GPU。
- **Auto-Mapping：约 1.9k 行。** 包含训练、推理、生成三个模拟器，在 RLHF 启动前于 CPU 上运行，输出设备映射和并行配置。

这套实现说明，HybridFlow 的主要创新位于控制层、数据布局和映射层，底层计算可以直接吸收现有训练与推理系统的优化。项目源码开放在 [volcengine/verl](https://github.com/volcengine/verl)。

## 实验：收益来自端到端协同，而非单个算子

### 实验设置与指标

测试集群有 16 台机器、共 128 张 NVIDIA A100-80GB GPU；每台机器内部通过 600GB/s NVLink 互联，机器间带宽为 200Gbps。软件环境包括 CUDA 12.1、PyTorch 2.1.2、Megatron-core 0.6.0、NCCL 2.18.1 和 vLLM 0.3.1。

实验运行 PPO、ReMax 和 Safe-RLHF，模型规模从 7B 到 70B。PPO 的四类模型使用相同规模的 Llama；Safe-RLHF 增加与 Reward Model 同构、同规模的 cost model；ReMax 不使用 Critic。Actor/Critic 训练采用 BF16 参数、FP32 梯度和优化器状态，推理与生成采用 BF16。

对比系统为 DeepSpeed-Chat v0.14.0、OpenRLHF v0.2.5 和 NeMo-Aligner v0.2.0，其中 NeMo-Aligner 不支持 ReMax。吞吐量定义为：

$$
\text{Throughput}=\frac{\text{global batch 中 prompt 与 response 的总 token 数}}{\text{一次 RLHF 迭代时间}}
$$

每项结果先预热 10 轮，再取 5 轮平均。数据集为 HuggingFace 的 `Dahoas/ful-hh-rlhf`，prompt 与 response 长度均固定为 1024，global batch size 为 1024；PPO epoch 数为 1，每个 epoch 更新 8 次。实验未启用优化器状态 offload。

### PPO：7B 到 70B 全面提升

![7B 模型的 PPO 吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/throughput_7B.png)

> 图解：比较不同 GPU 规模下 7B PPO 的吞吐量，单位为 tokens/sec。HybridFlow 相对各基线的加速范围为 **1.68×～8.63×**。

![13B 模型的 PPO 吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/throughput_13B.png)

> 图解：13B PPO 实验中，HybridFlow 的加速范围为 **2.70×～18.96×**，收益随模型与集群配置变化。

![34B 模型的 PPO 吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/throughput_34B.png)

> 图解：34B PPO 实验中，HybridFlow 的加速范围为 **2.41×～20.57×**，其中 **20.57×** 是论文所有端到端实验报告的最高加速比。

![70B 模型的 PPO 吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/throughput_70B.png)

> 图解：70B PPO 实验中，HybridFlow 的加速范围为 **5.17×～17.98×**。大模型权重转换和跨机通信开销更突出，因此专门的重分片设计带来明显收益。

在全部 PPO 设置上，HybridFlow 相对 DeepSpeed-Chat、OpenRLHF、NeMo-Aligner 的平均加速分别为 **3.67×、3.25×、12.52×**，最高分别为 **7.84×、5.93×、20.57×**。70B 模型上的平均加速达到 **9.64×**；转换开销相对 DeepSpeed-Chat 和 OpenRLHF 最高分别降低 **71.2%** 和 **89.1%**。

NeMo-Aligner 的生成引擎缺少 KVCache，生成阶段最高占其一轮迭代时间的 **81.2%**。这也说明，只支持 3D Parallelism 并不足够，生成引擎本身和并行配置都必须匹配负载。

### ReMax 与 Safe-RLHF：框架能力可以跨算法复用

![7B 模型的 ReMax 吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/throughput_remax_7B.png)

> 图解：7B ReMax 的加速范围为 **1.53×～2.56×**。相比 PPO，ReMax 删除了 Critic，但多了一次生成，因此系统瓶颈和最优放置也会随之改变。

![13B 模型的 ReMax 吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/throughput_remax_13B.png)

> 图解：13B ReMax 的加速范围为 **2.49×～3.66×**。

![34B 模型的 ReMax 吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/throughput_remax_34B.png)

> 图解：34B ReMax 的加速范围为 **2.14×～4.80×**。

![70B 模型的 ReMax 吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/throughput_remax_70B.png)

> 图解：70B ReMax 的加速范围为 **6.46×～9.78×**。

![7B 模型的 Safe-RLHF 吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/throughput_saferlhf_7B.png)

> 图解：7B Safe-RLHF 的加速范围为 **1.71×～12.87×**。额外 cost model 增加了准备阶段的计算与放置约束。

![13B 模型的 Safe-RLHF 吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/throughput_saferlhf_13B.png)

> 图解：13B Safe-RLHF 的加速范围为 **2.49×～18.47×**。

![34B 模型的 Safe-RLHF 吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/throughput_saferlhf_34B.png)

> 图解：34B Safe-RLHF 的加速范围为 **2.20×～19.76×**。

![70B 模型的 Safe-RLHF 吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/throughput_saferlhf_70B.png)

> 图解：70B Safe-RLHF 的加速范围为 **4.89×～16.86×**。

这些结果覆盖的加速区间共同构成论文总结的 **1.53×～20.57×**。它们不是单一模型、单一算法上的峰值，而是不同数据流都能复用混合编程、灵活放置和专用 Actor 引擎的结果。

### 扩展性：小集群与大集群需要不同答案

HybridFlow 在 8 张 GPU 上至少取得 **2.09×** 加速。按最大与最小集群的吞吐增长之比除以 GPU 数量增长之比计算，其在三种算法和所有模型规模上的平均 strong scaling efficiency 为 **66.8%**。

当 global batch size 固定时，增加 GPU 会缩小每个 Worker 的本地 batch，并降低计算—通信比。即使在 128 张 GPU 上运行 7B 模型，HybridFlow 相对表现最好的 OpenRLHF 仍分别在 PPO、ReMax、Safe-RLHF 上取得 **1.68×、1.53×、1.71×** 加速。

## 消融与专项分析

### 模型放置：最优方案会随规模切换

论文比较四种 PPO 放置：`colocate` 全部共用，`standalone` 全部独立，`split` 将 Actor/Reference 与 Critic/Reward 分成两组，`hybridflow` 使用自动搜索结果。

![13B 模型在不同放置方案下的吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/placement_13B.png)

> 图解：13B 实验中，16～64 张 GPU 时全部共用设备最好；96 张 GPU 时 `split` 最优；128 张 GPU 时 `standalone` 最优，系统给 Actor、Critic、Reference、Reward 分别分配 64、32、16、16 张 GPU。

![34B 模型在不同放置方案下的吞吐量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/placement_34B.png)

> 图解：34B 实验中，16～64 张 GPU 仍以 `colocate` 最好，96～128 张 GPU 则切换为两组等分设备的 `split`。自动映射在所有测试规模上都选到了吞吐量最高的方案。

小集群中，各模型计算足以充分利用 GPU，共用设备可减少阶段间空闲。大集群中，固定 batch 使每个模型的 DP 效率下降，将模型拆到不同设备可以减小各自的 DP 规模，并让同阶段计算并行。

![异构模型规模下的放置比较](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/placement_mix.png)

> 图解：这里使用 13B Actor/Reference 和 70B Critic/Reward。最多 64 张 GPU 时，`colocate` 平均领先其他方案 **44.8%**；96 张 GPU 时 `split` 更好；128 张 GPU 时，最优方案把 Actor、Reference、Reward 放在 64 张 GPU 上，另外 64 张全部分给 Critic。

异构实验进一步表明，放置不能只看模型数量，还要比较各阶段实际计算时间。Reward 与较轻的 Actor/Reference 共用设备，可以减少准备阶段空闲；大集群中让 Actor 与 Critic 分开，则能让训练并行进行。

### 转换时间：70B 上最高减少 89.1%

![7B Actor 的训练—生成转换时间](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/transit_7B.png)

> 图解：7B 实验采用生成 $T_g=2,P_g=1$、训练 $T=8,P=1$，比较不同系统将训练权重切换到生成布局所需的时间。

![13B Actor 的训练—生成转换时间](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/transit_13B.png)

> 图解：13B 实验采用生成 $T_g=4,P_g=1$、训练 $T=8,P=1$。HybridFlow 将转换通信限制在 micro DP 组内。

![34B Actor 的训练—生成转换时间](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/transit_34B.png)

> 图解：34B 实验采用生成 $T_g=8,P_g=1$、训练 $T=8,P=4$，模型增大后权重收集的显存和通信压力更明显。

![70B Actor 的训练—生成转换时间](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/transit_70B.png)

> 图解：70B 实验采用生成 $T_g=8,P_g=1$、训练 $T=8,P=8$。HybridFlow 的转换开销最高减少 **89.1%**，对应 **78.2 秒**。

跨模型规模的平均转换时间降低 **55.2%**，即 **11.7 秒**，而且 HybridFlow 的开销在不同集群规模上保持稳定。基线需要多次逐层收集完整参数以避免 OOM；HybridFlow 每个 micro DP 组只需一次 all-gather，转换期间没有额外的权重冗余显存。

### 为什么生成不能照搬训练的并行度

这一组实验把所有模型放在 16 张 GPU 上，训练并行组固定为 1-8-2，生成 $p_g=1$，令 $t_g$ 从 1 变化到 8，并设置 $d_g=8/t_g$。KVCache 使用剩余显存进行 best-effort 分配。

![7B 模型在不同生成并行度下的时间分解](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/hybrid_breakdown_7B.png)

> 图解：对 7B 模型，生成 $t_g=2$ 相比沿用训练的 $t_g=8$ 将生成延迟降低 **60.3%**。过大的 TP 让生成阶段的 GPU 计算利用不足。

![13B 模型在不同生成并行度下的时间分解](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/hybrid_breakdown_13B.png)

> 图解：对 13B 模型，较合适的 $t_g=4$ 将生成延迟降低 **36.4%**。继续减小 TP 并不会持续加速，因为每张 GPU 需要容纳更大的 KVCache。

因此，3D-HybridEngine 并不是简单地“生成时少用 TP”，而是在训练布局、生成吞吐、参数显存和 KVCache 之间寻找平衡。

### 自动映射本身需要多久

![设备映射算法运行时间](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/HybridFlow-A-Flexible-and-Efficient-RLHF-Framework/figs/algo_time.png)

> 图解：实验中模型规模与 GPU 数量同时扩大，算法运行时间近似线性增长，主要开销来自模拟各模型的候选并行策略。借助跨放置方案缓存，最优放置搜索最多控制在 **半小时** 内。

实际 RLHF 训练可能持续数天，因此启动前的搜索成本相对可接受。模型越大，可行并行策略越多，模拟次数也随之增加。

## 工程讨论与相关工作

### 容错与资源复用

HybridFlow 已支持 checkpoint，可与现有容错方法结合。单控制器通过 RPC 协调各 ParallelWorker Group 保存 Actor/Critic 参数、dataloader ID 和随机数生成器状态，保证全系统状态一致；故障可通过 NCCL error 检测，静默数据损坏可通过 checksum 检测。如果仍有健康副本，也可以采用参数广播、CPU checkpoint 等冗余机制加速恢复。

资源复用方面，共用 GPU 的模型目前通常顺序执行，以避免显存争用和 OOM。更细粒度的 GPU sharing、模型 offload 和异构设备映射仍有研究空间，但它们需要同时处理计算负载与复杂数据依赖。

论文还总结出三条放置经验：

1. 给 Actor 分配更多 GPU，可以降低无法与其他模型并行的生成延迟。
2. 当各模型都能充分利用 GPU 时，小集群通常适合全部共用设备。
3. 大集群 strong scaling 时，将 Actor 与 Critic 分到不同设备，让准备和训练阶段并行，往往能获得更高吞吐量。

### 从人类偏好对齐扩展到推理任务

PPO、GRPO 等算法也可用于代码生成和数学推理。此类任务常有可验证的 ground truth：代码可以通过测试用例，数学答案可以由判定函数检查。因此，神经 Reward Model 可以替换成代码沙箱或数学奖励函数。

HybridFlow 只需把这些模块包装成远程函数，就能在单进程脚本中编排执行。框架管理的是数据依赖与分布式模型计算，奖励信号来自神经网络还是外部环境，并不影响其基本抽象。

### 与三类已有工作的关系

- **RL 框架。** RLlib 等通用系统适合较小网络，现有 RLHF 系统则面向 LLM 优化。后者多采用多控制器，以硬编码同步协调多个长期运行的程序，算法与通信耦合较强。
- **LLM 训练与服务系统。** Megatron-LM、DeepSpeed、TorchDDP 等解决训练并行和显存问题，vLLM 等服务系统通过 continuous batching、chunked prefill 等优化生成。它们适合作为 HybridFlow 的节点内引擎，而非替代跨模型数据流层。
- **Dataflow 系统。** MapReduce、Spark、Dryad、Naiad 缺少动态任务图支持；Ray 提供动态任务图与 Actor 编程，是 HybridFlow 单控制器的实现基础。Pathways 面向 TPU 上的单模型复杂并行，可作为节点内子模块，与 HybridFlow 的跨模型编排形成互补。

## 总结

- HybridFlow 把 RLHF 视为“分布式大模型节点 + 多对多重分片边”的数据流，并用分层设计同时处理灵活性与效率。
- 节点间单控制器负责全局编排，节点内多控制器负责高效计算；Worker API、Transfer Protocol 和 ResourcePool 将算法、通信、放置解耦。
- 3D-HybridEngine 允许训练和生成使用不同 3D 并行布局，通过重新设计并行组，实现转换期零权重冗余显存和更低的通信量。
- Auto-Mapping 联合搜索模型放置、GPU 分配和并行策略；实验显示，最优放置会随模型规模、模型异构程度和集群规模变化。
- 在 PPO、ReMax、Safe-RLHF 的 7B～70B 实验中，HybridFlow 相对现有系统取得 **1.53×～20.57×** 吞吐量提升，70B 上转换开销最高降低 **89.1%**。

未来值得继续探索的是变长 KVCache 的更精确生成模拟、细粒度 GPU 共享，以及面向异构设备和可验证奖励任务的自动映射。

> 本文参考自 [HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)