# Mistral 5：三项架构改动如何削减推理开销

Mistral 5 Flash 有 4220 亿参数，但每个 token 只激活约 240 亿；更小的 Mistral 5 Nano 有 950 亿参数，每 token 激活约 70 亿。参数总量与单次计算量之间的差距来自混合专家架构，而这两款模型更值得细看的地方，是它们如何组合稀疏注意力、线性注意力和可并行的专家层，进一步控制长上下文推理的开销。

Mistral 在 DeepSeek-V4.1-Flash-1214 发布三天后推出了这两个 Mistral 5 系列模型。作者 Sebastian Raschka 将它们加入自己的大模型架构图集，并结合 Artificial Analysis 的独立榜单和 DGX Spark 上的本地测试，给出了架构之外的第一批性能参照。

## 52 个解码器模块，为什么对应 92 个子层

Flash 的主体图只画出 52 个解码器模块，模型卡却列出 92 个子层。区别在计数方式：36 个模块含混合专家（MoE）前馈层，4 个含稠密前馈层，另外 12 个完全跳过前馈层。把前馈层单独计数，就得到 $52+36+4=92$。

![Mistral 5 Flash Preview 架构图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5-Architecture-Notes/images/mistral-5-flash-preview-422b-a24b.webp)

> 图解：Mistral 5 Flash 总参数量为 422B，每个 token 约激活 24B。中间一列区分了 MoE、稠密前馈和省略前馈层的模块；图中省略了视觉编码器和多 token 预测头。

Nano 使用同样的计数逻辑：40 个解码器模块中，28 个带 MoE 层、4 个带稠密前馈层，因此是 $40+28+4=72$ 个子层。

![Mistral 5 Nano Preview 架构图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5-Architecture-Notes/images/mistral-5-nano-preview-95b-a7b.webp)

> 图解：Mistral 5 Nano 总参数量为 95B，每个 token 约激活 7B，共有 40 个解码器模块、72 个按上述方式统计的子层。

这种结构很容易让人联想到 Nemotron 3.5 Super VL，并非巧合。Mistral 与 NVIDIA 在 DSX AI Factory Platform 上合作开发了这批被戏称为“NemoChonks”的模型：Mistral 和 Nemotron 预训练团队共同完成预训练，后训练则由 Mistral 负责。沿用混合架构的同时，Mistral 5 在三个关键环节做了自己的调整。

## 稀疏 MQA：每个查询头只看约 0.2% 的长上下文

以 Nano 为例，40 个解码器模块中只有 8 个使用 softmax 注意力，其余 32 个使用线性注意力。softmax 注意力这部分没有采用 Nemotron 的分组查询注意力（GQA），而是采用多查询注意力（MQA）。MQA 可以看作 GQA 的极端形式：所有查询头共享同一个键头和一个值头。

Mistral 还借用了 DeepSeek Sparse Attention 的“稀疏”选择机制。每处理一个新 token，索引器最多选出 2,048 个历史位置，这组位置同样由所有查询头共享；各个头仍可对选中的位置赋予不同权重。

![稀疏多查询注意力示意图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5-Architecture-Notes/images/sparse-mqa.webp)

> 图解：为便于展示，图中用 3 个位置代替实际的最多 2,048 个位置。处理第 6 个 token 时，Nano 的 16 个查询头都关注第 1、4、6 个 token，但每个头可以分配不同的注意力权重。

如果上下文窗口填满 100 万 token，每个查询头实际关注的比例约为 $2,048/1,000,000\approx0.2\%$。这减少了注意力计算，却不等于 KV 缓存也只剩 0.2%：未选中的键和值仍需保留，因为下一个 token 可能会选中它们。后面的本地内存测试也表明，超长上下文的容量成本依然明显。

## Gated DeltaProduct：一次读取前连续更新状态三次

另外 32 个 Nano 模块采用 Gated DeltaNet 的变体 Gated DeltaProduct；Nemotron 3.5 在相应位置使用的是 Mamba-2。Gated DeltaNet 此前已出现在 Qwen3-Next 中，其核心做法是每个 token 按一次 delta rule 更新一个固定大小的记忆矩阵，用状态更新替代对全部历史位置的显式注意力。

Mistral 5 将这一过程改为连续更新三次，每次使用不同的键、值和更新强度，然后只读取一次矩阵。把三次更新合并写成一个等式，会得到三个状态转移矩阵的乘积，这也是“DeltaProduct”名称的由来。

![Gated DeltaNet 与 Gated DeltaProduct 对比图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5-Architecture-Notes/images/gated-deltaproduct.webp)

> 图解：Gated DeltaProduct 在读取状态前执行三次更新。图中还展示了一处归一化顺序差异：Qwen3-Next 在输出门之前应用 RMSNorm，Mistral 5 则在其后应用。

固定大小的状态使这类线性注意力不必随着历史长度增加而扩大注意力矩阵；三次更新则让单个模块在读取前完成更复杂的状态变换。原文说明的是机制差异，并未单独给出这一改动带来的消融收益，因此不能把整体榜单分数直接归因于它。

## Shortcut Latent MoE：让 10 个专家与注意力同时工作

第三处改动来自 Nemotron 的 Latent MoE。Mistral 5 加入捷径连接，形成 Shortcut Latent MoE。路由专家仍在较低维空间中运行：Flash 的原始维度为 5,632，专家所在空间则降到 1,536 维。

更关键的是输入位置。路由器和路由专家在注意力模块之前就获得输入，因此 11 个活跃专家中的 10 个路由专家可以与注意力模块并行运行，只有处理每个 token 的共享专家需要等待注意力输出。这条路径减少的是专家计算与注意力计算之间的串行等待。

![Shortcut Latent MoE 与 Nemotron 架构对比图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5-Architecture-Notes/images/shortcut-latent-moe.webp)

> 图解：橙色箭头表示路由器与路由专家从注意力模块之前取得输入。Nemotron 3 Super 和 Mistral 5 的每个 MoE 层都有 512 个路由专家；Nemotron 每 token 选择 22 个，Mistral 选择 10 个，另有一个共享专家处理所有 token。

这三项设计分别作用于不同环节：稀疏 MQA 限制每次注意力读取的位置数，Gated DeltaProduct 用固定状态处理其余模块，Shortcut Latent MoE 则重排专家与注意力的执行依赖。它们共同解释了 Mistral 5 的架构特点，但模型好不好用，还需要看独立测试和实际部署成本。

## 综合得分接近，编程智能体得分差距更大

模型刚发布，作者尚无法评价其真实使用表现，因此采用 Artificial Analysis（AA）截至 2026 年 12 月 17 日的独立结果。两款 Mistral 5 在相关测试中都使用最大推理强度设置。

在 AA Intelligence Index v5.0.2 中，Mistral 5 Flash 得分为 40.38，DeepSeek V4.1 Flash 1214 为 40.64，二者几乎持平；规模小得多的 Mistral 5 Nano 得分为 35.64。

![Artificial Analysis 智能指数对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5-Architecture-Notes/images/intelligence-index.webp)

> 图解：AA Intelligence Index v5.0.2，数据截至 2026 年 12 月 17 日。折线阶梯连接各模型系列截至当时的历史最佳成绩，Mistral 5 两款模型均采用最大推理强度。

DeepSeek 的成绩有一个具体限制。AA 在 Terminal-Bench-Science 上运行 mini-swe-agent 时没有启用上下文压缩，DeepSeek 约 41% 的尝试因上下文耗尽而被计为失败。启用压缩后能多解决多少任务，目前不知道，所以这项对比不能视为两种模型在完全相同上下文管理条件下的结果。

换到各自配套的编程工具链，差距扩大。AA Coding Agent Index 显示，DeepSeek V4.1 Flash 1214 在 DeepSeek Harness 中得分为 48.99，Mistral 5 Flash 在 Mistral Vibe 中为 43.07，相差接近 6 分；Nano 在 Mistral Vibe 中得分为 31.27。

![Artificial Analysis 编程智能体指数对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5-Architecture-Notes/images/coding-agent-index.webp)

> 图解：AA Coding Agent Index v2.1，数据截至 2026 年 12 月 17 日。这里的基准任务集合也不同于智能指数，因此分数差距扩大不能全部归因于工具链差异。

这两张图回答的是不同问题：综合指数接近，不代表在特定编程智能体任务与工具组合中也接近；而编程指数同时改变了模型、工具链和任务集合，无法单独衡量架构或工具链的贡献。

## DGX Spark 实测：Nano 可运行，但内存和速度不占优

作者在 DGX Spark 上用 llama.cpp 运行了纯文本 GGUF 版 Mistral 5 Nano，专家权重采用 4-bit MXFP4，骨干采用 BF16，生成速度约为 22 tokens/sec。作为参照，他调出两周前 Qwen4-35B-A3B 的实验数据：同一模型使用 Q4_K_M 4-bit 量化，分别测试 20B 参数 n-gram 表按需从 SSD 加载和完整放入 RAM 的配置。llama.cpp 的 `--lazy-mode on` 对应按需加载，关闭则将整表留在内存。

| 模型与指标 | Mistral 5 Nano 95B-A7B | Qwen4 4-bit，SSD | Qwen4 4-bit，RAM |
| --- | ---: | ---: | ---: |
| AA Intelligence Index | 35.64 | 24.71 | 24.71 |
| **统一内存占用（高于空闲值，GiB）** | | | |
| 模型加载后 | 55.9 | 21.2 | 32.0 |
| 推理峰值 | 56.2 | 21.8 | 32.7 |
| **512-token 输入（tokens/sec）** | | | |
| 提示处理 | 896 | 1,814 | 1,867 |
| 生成 | 22.2 | 54.7 | 57.5 |
| **4,096-token 输入（tokens/sec）** | | | |
| 提示处理 | 1,034 | 2,413 | 2,432 |
| 生成 | 21.9 | 54.8 | 56.8 |

表中 Nano 的指数成绩使用 Max 设置，Qwen4 使用 Xhigh；Qwen4 两列是同一模型，所以分数相同。内存与速度均在作者的 DGX Spark 上测得，但两个模型使用了不同的 llama.cpp 构建版本。测试统一采用 8,192-token 上下文窗口、FP16 KV 缓存，不使用投机解码，每个提示生成 256 个 token。Nano 的速度来自每种提示长度的一次预热后运行，Qwen4 各配置则取 6 次运行的中位数。

即使把 n-gram 表卸载到 SSD，Qwen4 的生成速度仍约为 Nano 的 2.5 倍，推理峰值内存还低 34.4 GiB。Nano 在这些测试中的智能指数更高，但在作者这套本地环境中，它以更多内存和更慢的生成速度换取了更高的榜单得分；测试构建和重复次数不同，也意味着不应把结果扩大为所有硬件上的普遍排名。

## 百万 token 窗口的额外内存来自哪里

作者还单独测量了上下文配置对内存的影响。Nano 的上下文设为 1,048,576 token 时，内存占用为 77.5 GiB；设为 8,192 token 时为 56.2 GiB。这里测的是配置窗口后的资源需求，并没有真的输入 100 万 token，最长提示只有 30,720 token。

将同一个 30,720-token 提示改在 32k 上下文窗口下运行，峰值内存降到 56.8 GiB。节省的 20.7 GiB 中，约一半来自更小的 KV 缓存，另一半来自 llama.cpp 更小的计算缓冲区。这也补足了稀疏注意力的实际边界：每个查询头只读取少量位置，并不消除保存 KV 和为大窗口预留计算空间的成本。

Mistral 5 的核心价值在于把稀疏 MQA、三次状态更新的 Gated DeltaProduct 和可并行执行的 Shortcut Latent MoE 放进同一套混合架构。关注长上下文、稀疏模型或本地部署的读者可以重点跟踪这些设计；现有证据显示 Flash 的综合指数与 DeepSeek 接近、编程指数落后，而 Nano 能在 DGX Spark 上运行并取得更高的智能指数，但速度与内存代价不小。架构改动的独立收益和真实任务体验，仍需要更严格的消融与更多使用测试来确认。

> 本文参考自 [Mistral 5 Architecture Notes](https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html)