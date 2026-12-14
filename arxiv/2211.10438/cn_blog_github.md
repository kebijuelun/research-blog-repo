# SmoothQuant：把量化难度从激活迁到权重，让大模型无损跑上INT8

大语言模型（LLM）参数规模一路飙升，推理部署的显存和算力成本成了落地瓶颈，而 INT8 量化本应是降本增效的利器，却卡在激活离群值（outliers）导致的精度崩塌上。当模型规模超过 6.7B 参数后，激活中会出现系统性的巨大离群值，传统的 W8A8 量化直接让模型输出接近随机，而保留混合精度的方案又会严重拖慢硬件推理速度。SmoothQuant 的核心思路非常巧妙：**在离线阶段通过数学等价变换，把激活的量化难度“迁移”一部分给平坦易量化的权重**，从而在不重训模型的前提下实现无损的 W8A8 训练后量化（PTQ）。它让 OPT-175B、BLOOM-176B、GLM-130B 乃至 530B 的 MT-NLG 都能保持近乎无损的精度，同时在 FasterTransformer 上最高加速 **1.56 倍**、显存占用近乎减半，首次让 530B 大模型跑在单个 8 卡 A100 节点内。

## 一、背景与问题：为什么大模型推理需要 W8A8 量化？

过去几年，大语言模型的参数规模增长远快于 GPU 显存的扩容速度，供需缺口越来越大。以 GPT-3 为例，175B 参数在 FP16 精度下仅权重就占 350GB 显存，光是推理就需要 8 张 48GB 的 A6000 或 5 张 80GB 的 A100。除了装载权重，推理时的计算量和多卡通信开销也会推高延迟。

![图 1：大模型参数规模与 GPU 显存增长趋势](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2211.10438/figures/trend.png)

> 图解：横轴为年份，纵轴同时展示了 LLM 参数规模（如 GPT-3 175B、PaLM 540B 等）与主流 GPU 显存容量的增长曲线。模型参数量的指数级增长远远甩开了单卡显存的线性提升，量化与模型压缩因此成为弥合算力与显存供需缺口的关键技术。

**量化（Quantization）**把高精度的浮点数映射为低比特整数。INT8 权重加激活（W8A8）量化不仅能将显存占用和带宽需求减半，还能利用硬件原生的 INT8 GEMM（通用矩阵乘法）内核，将矩阵乘吞吐接近翻倍。我们先看标准的对称均匀量化公式：

$$
\bar{\mathbf{X}}^{\text{INT8}} = \lceil \frac{\mathbf{X}^{\text{FP16}}}{\Delta} \rfloor, \quad \Delta = \frac{\max(|\mathbf{X}|)}{2^{N-1}-1}
$$

其中 $\mathbf{X}$ 是浮点张量，$\bar{\mathbf{X}}$ 是量化后的整数张量，$\lceil \cdot \rfloor$ 表示四舍五入，$N=8$ 对应 INT8 的 8 个比特。量化步长 $\Delta$ 由张量的最大绝对值决定：用校准集离线统计得到的是**静态量化**，在推理时实时计算得到的是**动态量化**。

量化还可以按不同粒度进行，但并不是所有粒度都能被硬件高效执行：

![图 2：per-tensor、per-token 与 per-channel 量化粒度示意](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2211.10438/figures/quant_scheme.png)

> 图解：图中以线性层 $\mathbf{Y} = \mathbf{X} \cdot \mathbf{W}$ 为例展示了三种粒度。per-tensor 对整个矩阵使用单一 $\Delta$，效率最高；per-token 沿 token 维度 $T$ 使用不同的 $\Delta$；per-channel 沿输出通道 $C_o$ 使用不同的 $\Delta$。对于 INT8 GEMM 内核（如 Tensor Core MMA），缩放因子只能放在矩阵乘的外层维度（$T$ 和 $C_o$）上，在矩阵乘结束后统一乘回，不能在内层维度 $C_i$ 上逐元素缩放。

我们可以用下面的公式直观理解 INT8 GEMM 的硬件约束：

$$
\mathbf{Y} = \mathrm{diag}(\mathbf{\Delta}_{\mathbf{X}}^{\text{FP16}}) \cdot (\bar{\mathbf{X}}^{\text{INT8}} \cdot \bar{\mathbf{W}}^{\text{INT8}}) \cdot \mathrm{diag}(\mathbf{\Delta}_{\mathbf{W}}^{\text{FP16}})
$$

矩阵乘的核心部分完全在 INT8 整数域内完成，只有前后的对角缩放可以在 FP16 下低成本执行。如果缩放因子落在内层维度 $C_i$ 上，就会打断高吞吐的 Tensor Core 指令流水，插入低吞吐的转换或 CUDA Core 运算。

现有的量化方案在百亿级大模型上集体失效，原因正在于此。我们可以看到不同激活量化方案在 OPT 系列模型上的平均精度（WinoGrande、HellaSwag、PIQA、LAMBADA 四项平均）：

| OPT 模型规模 | 6.7B | 13B | 30B | 66B | 175B |
| --- | --- | --- | --- | --- | --- |
| FP16 | 64.9% | 65.6% | 67.9% | 69.5% | 71.6% |
| INT8 per-tensor | 39.9% | 33.0% | 32.8% | 33.1% | 32.3% |
| INT8 per-token | 42.5% | 33.0% | 33.1% | 32.9% | 31.7% |
| INT8 per-channel（不兼容 INT8 GEMM） | 64.8% | 65.6% | 68.0% | 69.4% | 71.4% |

这张表揭示了一个残酷的现实：只有沿内层通道做**per-channel 激活量化**才能保住精度，但它无法被高效的 INT8 GEMM 内核支持；而硬件友好的 per-tensor 和 per-token 方案，从 6.7B 开始精度就跌到了 30%~40% 的随机水平。

面对这一困境，已有工作各有妥协：

- **ZeroQuant**：采用 per-token 动态激活量化加 group-wise 权重量化，在 20B 以内的模型上有效，但无法拯救 OPT-175B。
- **LLM.int8()**：把激活离群值留在 FP16，其余部分用 INT8，精度保住了，但混合精度分解带来了巨大的调度开销，推理延迟经常比 FP16 还慢。
- **Outlier Suppression**：使用非缩放 LayerNorm 和逐 token 截断，在 BERT、BART 等小模型上可行，放到大模型上依然失效。

既然小模型上已经验证过的方法纷纷失灵，大模型的激活里到底发生了什么？

## 二、归因分析：激活离群值的三个关键规律

要解决问题，先得看清问题。作者可视化了 OPT-13B 中一个量化误差很大的线性层输入激活和权重分布，从中提炼出了三个决定性规律。

![图 3：SmoothQuant 处理前后 OPT-13B 线性层输入激活与权重的幅值分布](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2211.10438/figures/aw-dist-long.png)

> 图解：图中对比了原始状态（左）与 SmoothQuant 平滑后（右）的激活热图和权重分布。左图可以看到少数激活通道的幅值超过 70（红色竖条），比大多数值大约 100 倍，而且这些大值在固定通道上跨 token 持续出现；与此同时，权重分布平坦均匀。右图展示了迁移后的效果：激活中的离群通道被大幅压平，而原本平坦的权重依然保持平滑。

**1. 权重平坦易量化，激活布满离群值。** 无论是 INT8 还是 INT4，仅对 LLM 的权重量化几乎不掉点；真正的瓶颈在激活，离群值的幅值约为普通值的**100 倍**。

**2. 离群值挤占了普通数值的有效量化比特。** 在 per-tensor 量化下，步长 $\Delta$ 由全局最大值 $m$ 决定。假设第 $i$ 个通道的最大值为 $m_i$，该通道实际分到的有效量化级数只有 $2^8 \cdot m_i / m$。因为 $m$ 被离群通道拉得极高，普通通道只能分到 2~3 个有效量化级数，量化误差自然巨大。

**3. 离群值顽固地固定在特定通道上。** 对单个 token 而言，通道间的方差很大；但对单个通道跨 token 来看，方差却很小——一旦某通道出现离群值，它会在几乎所有 token 上持续偏大。这正好解释了为什么 per-token 量化收效甚微（同一 token 内依然有好坏通道混杂），而 per-channel 量化有效（坏通道可以单独分配步长）。

看清了“难量化的是固定通道，而硬件只支持外层维度缩放”这一对矛盾后，SmoothQuant 给出了一个非常直接的解法：既然激活的通道间差异太大，那就在离线阶段把通道间的差异抹平。

## 三、SmoothQuant 核心方法：离线等效变换与难度再分配

SmoothQuant 的核心思想可以用一张图概括：不改变模型的数学输出，只改变数值在激活和权重之间的分布形态。

![图 4：SmoothQuant 的直觉——将缩放差异从激活迁移到权重](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2211.10438/figures/intuition.png)

> 图解：上半部分展示原始激活 $\mathbf{X}$ 因离群通道拉大量化范围，导致多数数值只能使用极少的有效比特；下半部分展示离线迁移后的结果。通过引入逐通道缩放因子 $\mathbf{s}$，平滑后的激活 $\hat{\mathbf{X}}$ 和对应调整后的权重 $\hat{\mathbf{W}}$ 幅值都变得均匀，两者都易于量化。

### 3.1 数学等价的逐通道缩放

对于一个线性层 $\mathbf{Y} = \mathbf{X} \cdot \mathbf{W}$，我们引入一个逐通道平滑向量 $\mathbf{s} \in \mathbb{R}^{C_i}$，在激活侧除以 $\mathbf{s}$，同时在权重侧乘回 $\mathbf{s}$：

$$
\mathbf{Y} = (\mathbf{X}\,\mathrm{diag}(\mathbf{s})^{-1}) \cdot (\mathrm{diag}(\mathbf{s})\mathbf{W}) = \hat{\mathbf{X}}\hat{\mathbf{W}}
$$

这里的 $\mathrm{diag}(\mathbf{s})$ 是以 $\mathbf{s}$ 为对角线的矩阵。这个变换在数学上与原线性层完全等价，但计算后的激活 $\hat{\mathbf{X}}$ 通道间方差被抹平，量化难度大幅降低。

更妙的是，**这个缩放操作不需要在推理时额外增加一次 kernel 调用**。因为 Transformer 中线性层的输入通常来自前一个线性层或 LayerNorm，我们可以把 $\mathrm{diag}(\mathbf{s})^{-1}$ 直接融合进前一层的权重参数里，全程离线完成；只有当输入来自残差连接相加时，才需要在残差分支上加一个额外的缩放。

> **博主点评**：这个设计的聪明之处在于，它没有试图去发明更复杂的量化算法或定制 CUDA kernel，而是利用矩阵乘法的结合律，把“激活难量化”这个软件难题，转化成了“离线调整权重分布”的算术问题。运行时模型感知不到任何额外开销，直接调用现成的 INT8 GEMM 即可。

### 3.2 迁移强度 $\alpha$：在激活与权重之间分摊难度

平滑因子 $\mathbf{s}$ 该怎么选？直觉上，我们希望平滑后的所有激活通道拥有相同的最大幅值，这样总有效量化比特最高。最直接的选择是令 $s_j = \max(|\mathbf{X}_j|)$（$j=1,\dots,C_i$，激活幅值用预训练数据集的校准样本估计）。

但这样会把**所有**量化难度都推给权重——原本平坦的权重被迫接收巨大的离群通道，导致权重量化误差爆炸、精度大跌。反之，若令 $s_j = 1/\max(|\mathbf{W}_j|)$，则把所有难度都留给了激活，效果同样糟糕。

因此，作者引入了一个超参数：**迁移强度（migration strength）$\alpha$**，对难度进行折中分配：

$$
s_j = \frac{\max(|\mathbf{X}_j|)^{\alpha}}{\max(|\mathbf{W}_j|)^{1-\alpha}}, \quad j = 1, 2, \dots, C_i
$$

当 $\alpha = 0.5$ 时，激活和权重对应通道的最大值被调整到同一量级，双方平摊量化难度。对于 OPT 和 BLOOM 系列，$\alpha = 0.5$ 就是兼顾双方的甜点值；而对于激活离群值更严重的 GLM-130B（约 30% 的通道存在离群值），则需要更大的 $\alpha$（如 0.75）把更多难度迁给权重。

![图 5：$\alpha=0.5$ 时的 SmoothQuant 变换流程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2211.10438/figures/transform.png)

> 图解：图中展示了 $\alpha=0.5$ 时的具体计算流程。校准样本离线统计出激活和权重的通道最大值，计算得到平滑因子 $\mathbf{s}$ 并融合进前序模块；在实际推理时，进入线性层的激活已经天然平滑，无需再做任何在线缩放，直接与调整后的权重进行 INT8 矩阵乘。

### 3.3 在 Transformer Block 中的落地

在线性层和注意力计算之外，SmoothQuant 还对整个 Transformer Block 做了精细的精度映射：

![图 6：Transformer Block 中的 SmoothQuant 精度映射](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2211.10438/figures/quantization-flow.png)

> 图解：图中标出了 Transformer Block 内各算子的量化精度。所有计算密集型算子——包括自注意力和前馈网络（FFN）中的线性层，以及注意力中的批矩阵乘（BMM）——全部使用 INT8 计算；而 ReLU、Softmax、LayerNorm 等轻量级逐元素操作则保留 FP16，以平衡精度与推理效率。

解决了“怎么做”之后，接下来要看它在真实大模型上的精度和速度表现究竟如何。

## 四、实验验证：从 175B 到 530B 的无损量化

### 4.1 实验设置

作者在 PyTorch（HuggingFace）和 NVIDIA FasterTransformer 两个后端上实现了 SmoothQuant，底层均使用 CUTLASS INT8 GEMM 内核替换原有的 FP16 线性层和 BMM。校准过程极其轻量：**只需从 Pile 预训练数据集中随机抽取 512 条句子统计一次**，后续所有下游任务共用同一份平滑与量化参数。

由于 SmoothQuant 与具体量化方案正交，作者提供了三种逐步激进、效率递增的配置，并与四个基线对比：

| 方法 | 权重量化 | 激活量化 |
| --- | --- | --- |
| W8A8 | per-tensor | per-tensor dynamic |
| ZeroQuant | group-wise | per-token dynamic |
| LLM.int8() | per-channel | per-token dynamic + FP16 |
| Outlier Suppression | per-tensor | per-tensor static |
| SmoothQuant-O1 | per-tensor | per-token dynamic |
| SmoothQuant-O2 | per-tensor | per-tensor dynamic |
| SmoothQuant-O3 | per-tensor | per-tensor static |

### 4.2 精度表现：全面匹配 FP16

在最具代表性的 **OPT-175B** 上，7 个零样本任务平均精度与 WikiText 困惑度（PPL）的结果如下：

| OPT-175B | LAMBADA | HellaSwag | PIQA | WinoGrande | OpenBookQA | RTE | COPA | 平均精度↑ | WikiText↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 | 74.7% | 59.3% | 79.7% | 72.6% | 34.0% | 59.9% | 88.0% | 66.9% | 10.99 |
| W8A8 | 0.0% | 25.6% | 53.4% | 50.3% | 14.0% | 49.5% | 56.0% | 35.5% | 93080 |
| ZeroQuant* | 0.0% | 26.0% | 51.7% | 49.3% | 17.8% | 50.9% | 55.0% | 35.8% | 84648 |
| LLM.int8() | 74.7% | 59.2% | 79.7% | 72.1% | 34.2% | 60.3% | 87.0% | 66.7% | 11.10 |
| Outlier Suppression | 0.00% | 25.8% | 52.5% | 48.6% | 16.6% | 53.4% | 55.0% | 36.0% | 96151 |
| SmoothQuant-O1 | 74.7% | 59.2% | 79.7% | 71.2% | 33.4% | 58.1% | 89.0% | 66.5% | 11.11 |
| SmoothQuant-O2 | 75.0% | 59.0% | 79.2% | 71.2% | 33.0% | 59.6% | 88.0% | 66.4% | 11.14 |
| SmoothQuant-O3 | 74.6% | 58.9% | 79.7% | 71.2% | 33.4% | 59.9% | 90.0% | 66.8% | 11.17 |

*注：ZeroQuant 尝试了保留自注意力输入为 FP16 的混合精度方案（即其处理 GPT-NeoX-20B 的方法），但对 OPT-175B 依然无效。*

传统 W8A8、ZeroQuant 和 Outlier Suppression 的 LAMBADA 精度直接归零，PPL 飙升至 8 万以上；即使是最激进的 O3 静态量化，SmoothQuant 的平均精度仍达 66.8%（FP16 为 66.9%），PPL 仅从 10.99 微增至 11.17。

横向对比其他架构的千亿级模型（OPT-175B 与 BLOOM-176B 报四项平均精度，GLM-130B 因训练集重叠改用 LAMBADA、MMLU、MNLI、QNLI 四项平均，因此不同列之间不可直接比较绝对值）：

| 方法 | OPT-175B | BLOOM-176B | GLM-130B* |
| --- | --- | --- | --- |
| FP16 | 71.6% | 68.2% | 73.8% |
| W8A8 | 32.3% | 64.2% | 26.9% |
| ZeroQuant | 31.7% | 67.4% | 26.7% |
| LLM.int8() | 71.4% | 68.0% | 73.8% |
| Outlier Suppression | 31.7% | 54.1% | 63.5% |
| SmoothQuant-O1 | **71.2%** | 68.3% | **73.7%** |
| SmoothQuant-O2 | 71.1% | **68.4%** | 72.5% |
| SmoothQuant-O3 | 71.1% | 67.4% | 72.8% |

BLOOM-176B 本身量化难度较低，O3 掉点 0.8% 源于静态统计与真实评估分布的偏差；GLM-130B 量化最难（校准时截断了前 2% 的极端 token），但 O1 依然追平 FP16，O3 也仅掉 1%。此外，在更小的 OPT 模型（6.7B 到 66B）以及指令微调模型 OPT-IML-30B 上，SmoothQuant 同样稳定有效。

![图 7：不同规模 OPT 模型在 INT8 量化下的精度对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2211.10438/figures/model-size.png)

> 图解：横轴为 OPT 模型规模（从 125M 到 175B），纵轴为零样本任务平均精度。传统 W8A8 在模型超过 2.7B 后断崖式下跌，LLM.int8() 虽能保住精度但因混合精度导致减速；SmoothQuant-O3（最高效配置）在几乎所有规模上都紧贴 FP16 基线。

在指令微调模型 **OPT-IML-30B** 上，SmoothQuant-O3 的 LAMBADA 精度甚至从 69.12% 微升至 69.77%：

| OPT-IML-30B | LAMBADA↑ | WikiText↓ |
| --- | --- | --- |
| FP16 | 69.12% | 14.26 |
| W8A8 | 4.21% | 576.53 |
| ZeroQuant | 5.12% | 455.12 |
| LLM.int8() | 69.14% | 14.27 |
| Outlier Suppression | 0.00% | 9485.62 |
| SmoothQuant-O3 | **69.77%** | **14.37** |

除了 OPT、BLOOM 和 GLM，SmoothQuant 对后续的 LLaMA 系列及多种新架构同样有效。LLaMA 的激活离群值问题相对较轻，在 $\alpha=0.8$ 下，WikiText-2 PPL（序列长度 512）几乎无损：

| WikiText PPL↓ | 7B | 13B | 30B | 65B |
| --- | --- | --- | --- | --- |
| FP16 | 11.51 | 10.05 | 7.53 | 6.17 |
| W8A8 SmoothQuant | 11.56 | 10.08 | 7.56 | 6.20 |

进一步扩展到 Llama-2、Falcon、Mistral 以及 MoE 架构的 Mixtral（WikiText-2，序列长度 2048），W8A8 均表现出极小的精度损失：

| 模型 | 方法 | PPL↓ | $\alpha$ |
| --- | --- | --- | --- |
| Llama-2-7B | FP16 / W8A8 SQ | 5.474 / 5.515 | 0.85 |
| Llama-2-13B | FP16 / W8A8 SQ | 4.950 / 4.929 | 0.85 |
| Llama-2-70B | FP16 / W8A8 SQ | 3.320 / 3.359 | 0.9 |
| Falcon-7B | FP16 / W8A8 SQ | 6.590 / 6.629 | 0.6 |
| Falcon-40B | FP16 / W8A8 SQ | 5.228 / 5.255 | 0.7 |
| Mistral-7B | FP16 / W8A8 SQ | 5.253 / 5.277 | 0.8 |
| Mixtral-8x7B | FP16 / W8A8 SQ | 3.842 / 3.893 | 0.8 |

### 4.3 推理加速与显存节省

精度无损只是前提，速度提升才是部署的硬指标。在 PyTorch 单卡（A100 80GB，batch size 4 的上下文阶段）上，SmoothQuant-O3 最高取得 **1.51 倍加速**和 **1.96 倍显存节省**，而 LLM.int8() 在多数情况下比 FP16 更慢。

![图 8：PyTorch 实现下的推理延迟与峰值显存对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2211.10438/figures/pytorch-results-1col.png)

> 图解：上子图横轴为模型与序列长度组合（OPT-6.7B/13B/30B，序列长度 128~512），纵轴为单次前向推理延迟（ms）；下子图为峰值显存占用。SmoothQuant-O3 的延迟柱全面低于 FP16，且模型越大加速越明显（OPT-30B 在序列长度 256 时达 1.51 倍）；LLM.int8() 的延迟柱则普遍高于 FP16，原因是混合精度激活的表示开销过大。

在工业级推理框架 **FasterTransformer** 上（已比 PyTorch 快 3 倍以上），SmoothQuant-O3 依然能再进一步：

![图 9：FasterTransformer 在 A100-80GB 上的推理延迟与显存占用](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2211.10438/figures/ft-results-short.png)

> 图解：上半部分为 OPT-13B/30B/66B/175B 的推理延迟对比，下半部分为显存占用对比。对于中小模型，单卡部署的 SmoothQuant-O3 相比 FP16 最高再提速 1.56 倍；对于 OPT-66B 和 175B 等大模型，INT8 版本仅用一半数量的 GPU（1 卡替代 2 卡，4 卡替代 8 卡）就能达到持平甚至更快的延迟，显存占用整体近乎减半。

自回归解码阶段同样受益明显。在 OPT-30B 和 OPT-175B 上，SmoothQuant 持续降低每 token 解码延迟，最高加速 1.42 倍；更关键的是，batch size 为 16、序列长度为 1024 时，FP16 在单卡 OPT-30B 上直接 OOM（显存溢出），而 INT8 版本仅需 61GB 即可正常运行。

| 模型（GPU 数） | Batch Size | 序列长度 | FP16 延迟(ms) | INT8 延迟(ms) | 加速比↑ | FP16 显存(GB) | INT8 显存(GB) | 显存节省↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OPT-30B (1 卡) | 1 | 512 | 422 | 314 | 1.35x | 57 | 30 | 1.91x |
| OPT-30B (1 卡) | 1 | 1024 | 559 | 440 | 1.27x | 58 | 31 | 1.87x |
| OPT-30B (1 卡) | 16 | 512 | 2488 | 1753 | 1.42x | 69 | 44 | 1.59x |
| OPT-30B (1 卡) | 16 | 1024 | OOM | 3947 | - | OOM | 61 | - |
| OPT-175B (8 卡) | 1 | 512 | 426 | 359 | 1.19x | 44 | 23 | 1.87x |
| OPT-175B (8 卡) | 1 | 1024 | 571 | 475 | 1.20x | 44 | 24 | 1.85x |
| OPT-175B (8 卡) | 16 | 512 | 2212 | 1628 | 1.36x | 50 | 30 | 1.67x |
| OPT-175B (8 卡) | 16 | 1024 | 4133 | 3231 | 1.28x | 56 | 37 | 1.52x |

### 4.4 极限规模：单节点跑起 MT-NLG 530B

SmoothQuant 最终把规模推到了 530B 参数的 MT-NLG 上。精度方面，W8A8 量化后的四项平均精度与 FP16 完全一致（均为 73.1%）：

| MT-NLG 530B | LAMBADA | HellaSwag | PIQA | WinoGrande | 平均精度 |
| --- | --- | --- | --- | --- | --- |
| FP16 | 76.6% | 62.1% | 81.0% | 72.9% | 73.1% |
| INT8 | 77.2% | 60.4% | 80.7% | 74.1% | 73.1% |

部署成本方面，INT8 版本将所需 GPU 数量从 16 张 A100 80GB 减半至**8 张**（刚好一个单机节点），延迟基本持平，显存占用减半：

| 序列长度 | 精度 | GPU 数量 | 延迟 | 显存 |
| --- | --- | --- | --- | --- |
| 128 | FP16 | 16 | 232ms | 1040GB |
| 128 | INT8 | 8 | 253ms | 527GB |
| 256 | FP16 | 16 | 451ms | 1054GB |
| 256 | INT8 | 8 | 434ms | 533GB |
| 512 | FP16 | 16 | 838ms | 1068GB |
| 512 | INT8 | 8 | 839ms | 545GB |
| 1024 | FP16 | 16 | 1707ms | 1095GB |
| 1024 | INT8 | 8 | 1689ms | 570GB |

## 五、消融实验与深入讨论

### 5.1 量化粒度与静态/动态量化的权衡

为什么推荐在精度允许时尽量用 O3（per-tensor 静态量化）？下面的 GPU 延迟测试（PyTorch 实现，batch size 4）给出了答案：

| 模型与序列长度 | OPT-13B (256) | OPT-13B (512) | OPT-30B (256) | OPT-30B (512) |
| --- | --- | --- | --- | --- |
| FP16 | 152.6 | 296.3 | 343.0 | 659.9 |
| LLM.int8() | 237.1 | 371.5 | 387.9 | 654.9 |
| SmoothQuant-O1 | 124.5 | 243.3 | 246.7 | 490.7 |
| SmoothQuant-O2 | 120.5 | 235.1 | 240.2 | 478.3 |
| SmoothQuant-O3 | 112.1 | 223.1 | 227.6 | 458.4 |

从 O1 到 O3，量化粒度越粗（per-token 到 per-tensor）、从动态变为静态，延迟越低。尤其是静态量化省掉了运行时计算步长的开销，让推理速度进一步提升。

### 5.2 迁移强度 $\alpha$ 的甜点区间

在 OPT-175B 的 LAMBADA 任务上调整 $\alpha$，可以清晰地看到权重与激活之间的此消彼长：

![图 10：迁移强度 $\alpha$ 对量化后模型性能的影响](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2211.10438/figures/alpha.png)

> 图解：横轴为迁移强度 $\alpha$（0 到 1），纵轴为量化后的模型精度。当 $\alpha$ 过小（<0.4）时，激活依然难以量化导致掉点；当 $\alpha$ 过大（>0.6）时，权重承担了过多离群值导致精度下滑。只有在 0.4~0.6 的甜点区间内，双方才都易于量化，模型性能维持在峰值。

### 5.3 与仅权重量化（如 GPTQ）的对比与互补

附录中专门讨论了 SmoothQuant 与 GPTQ 等仅权重量化（weight-only quantization）路线的区别。虽然 GPTQ 在 batch size 1 的纯解码阶段能通过减少权重加载带来加速，但两者面向的场景有所不同：

1. **内核与框架支持**：GPTQ 当时的低比特内核仅支持 batch size 1 的解码阶段，不支持上下文预填充（context stage）或批处理场景，且低比特优化主要针对 OPT-175B。
2. **适用负载**：GPTQ 在单 token 输入的显存受限场景更有优势；SmoothQuant 更适合批处理或长上下文输入。生产环境中高级批处理技术（如 Orca）可在相近延迟下将吞吐提升 37 倍，批处理是大模型服务的常态。
3. **KV Cache 显存压力**：在聊天机器人等长上下文、大批量场景中，KV Cache 的显存占用可能远超权重（例如 batch size 512、上下文长度 2048 时 KV Cache 达 3TB，是权重的 3 倍），量化激活有助于进一步压缩这部分开销。
4. **路线正交**：两者并不冲突，未来完全可以结合 GPTQ 的更优权重量化，探索 W4A4 量化，利用 Hopper 架构的 INT4 指令获得更高硬件效率。

## 六、总结与展望

回顾全文，SmoothQuant 的核心价值可以归纳为以下几点：

- **洞察本质**：大模型量化的核心瓶颈在于激活中固定通道的系统性离群值，而非权重。
- **等效变换**：通过逐通道缩放将量化难度从激活离线迁移到权重，数学等价且无需重训。
- **硬件友好**：全部矩阵乘和 BMM 均可使用标准 INT8 GEMM，无需混合精度拆解或定制内核。
- **精度无损**：在 OPT-175B、BLOOM-176B、GLM-130B 及 MT-NLG 530B 等模型上实现近乎无损的 W8A8 量化。
- **降本增效**：最高 1.56 倍加速、显存近乎减半，首次支持在单个 8 卡节点内部署 530B 大模型。

当然，静态量化在分布差异较大的数据上仍可能出现轻微精度偏差（如 BLOOM-176B 的 O3 配置），且校准集选择会影响最终效果；未来结合仅权重量化技术迈向 W4A4，或探索更鲁棒的校准策略，有望进一步压低超大模型的推理门槛。

> 本文参考自 [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)