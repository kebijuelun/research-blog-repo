# Jeveration：单次前向并行生成图像，比自回归快 122 倍

自回归模型一个 token 一个 token 地生成图像，扩散模型则靠多步迭代去噪——两者都得一步一步来。Jeveration 这篇论文提出的问题是：能不能把整个图像生成压缩成一次前向传播里的并行决策？作者的答案是能：在单张 H200 上，生成一张 512×512 图像端到端只需 78 ms，比 Janus-Pro-7B 快 122 倍，同时 GenEval 达到 0.74。更值得注意的是，同一个 checkpoint 还能做图像到图像生成和分割、深度、法线估计这类稠密预测，每项任务都只需要一次前向。

## 把生成变成一次决策

Jeveration 的思路来自 System One 模型（如 Jev）的决策范式：不做串行采样，而是快速、并行地给出预测。Jeveration 把这套范式搬到图像生成上——它基于一个冻结的视觉语言模型，把模型已有的视觉语义知识重新利用到整体图像生成上，在一次前向中并行选出图像的全部 128 个离散 code。

## 并行选择需要共享随机状态

这里有一个绕不开的困难：同一个提示词对应很多张都合理的图像。如果每个位置各自独立地选 code，不同位置会跟着不同的"合理图像"走，拼在一起就是一张内部矛盾的图。作者的对照实验很直观地展示了这一点：

![No joint decision](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/face_ind.jpg)

![Jeveration](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/face_jev.jpg)

![No joint decision](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/leo_ind.jpg)

![Jeveration](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/leo_jev.jpg)

> 图解：两组人脸例子各自对比了两种生成方式。各组左图为第一阶段独立采样得到的 code，彼此拼合不上，图像内部矛盾（No joint decision）；右图为 Jeveration 的结果，整体连贯（Jeveration）。

Jeveration 的解法是：为每张图像抽取一个共享的随机状态，让所有位置的预测都以它为条件。这样每次采样得到的是不同但连贯的图像——多样性来自随机状态，一致性也来自随机状态。

## 两阶段训练：先学分布，再学决策

直接拿目标图像做监督训练，模型会学会忽略这个随机状态——反正照抄监督信号就能降低损失。为此训练被拆成两个阶段：

- **学习图像分布**：模型先学习填补被掩码的图像 code。这一步教它理解一张图的各个 code 之间如何相互依赖。
- **学习做决策**：模型再把随机状态在一次前向中变成整张图像。第一阶段学到的模型作为裁判，评判每个样本并引导决策，直到各位置的 code 拼合成一致的整体。

关键是第一阶段模型只在训练时使用，推理时依然保持单次前向——训练成本换来的是推理路径的干净。

## 一个冻结模型支撑所有任务

骨干网络是冻结的 Qwen3.5-4B，配上共享的 LoRA 适配器。任务头读取决策 token，输出图像 code，或者（对稠密预测）输出分割、深度和表面法线。

![Input and decision tokens pass through the frozen model once. Decision tokens start from a random state for image generation and act as spatial queries for dense prediction.](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/arch.svg)

> 图解：输入与决策 token 只经过冻结模型一次。生成图像时，决策 token 从随机状态出发；做稠密预测时，它们充当空间查询（spatial queries）。

## 三项任务，一个 checkpoint

### 文生图：速度与质量

在对比中，Jeveration 是速度最快的模型：77.8 ms，GenEval 0.74。它比 Janus-Pro-1B 和 Janus-Pro-7B 分别快 98 倍和 122 倍；在同分辨率下，GenEval 比四步的 Show-o Turbo-512 高 0.11。所有模型都在同一张 H200 上以 batch 1 计时（含解码），使用官方发布的采样器及所列步数与分辨率；Speedup 以列表中最慢的 Janus-Pro-7B 为基准，Steps 统计生成器的串行评估次数（自回归模型按 token 计）。

### 图生图：只多花 14 ms

同一个 checkpoint 还能把边缘图和深度图变成图像、为黑白照片上色、做风格迁移。一次请求耗时 91.7 ms，只比文生图多 14 ms。

![HED edges → image](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/hed_024_out.webp)

![HED edges → image](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/hed_024_src.webp)

![Depth map → image](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/depth_022_out.webp)

![Depth map → image](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/depth_022_src.webp)

![Colorization](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/colorize_006_out.webp)

![Colorization](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/colorize_006_src.webp)

![Anime](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/edit_173_out.webp)

![Anime](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/edit_173_src.webp)

![Studio Ghibli](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/edit_008_out.webp)

![Studio Ghibli](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/edit_008_src.webp)

![Watercolor](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/edit_219_out.webp)

![Watercolor](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/edit_219_src.webp)

> 图解：依次为 HED 边缘图转图像、深度图转图像、灰度上色，以及动漫、吉卜力、水彩三种风格迁移的输入与输出对。

结构类任务同时接收一段文字说明，风格任务则使用每种风格的固定指令。在每项任务 341 个留出样本上测得结构保真度（HED 与上色用边缘 F1，深度用 δ₁）：

| Model | HED ↑ | Depth ↑ | Colorize ↑ | Style PSNR ↑ |
| --- | --- | --- | --- | --- |
| Jeveration | 0.880 | 0.802 | 0.937 | 15.40 |
| Copy the input | 0.828 | 0.713 | 0.998 | – |
| Decoder without source | 0.792 | 0.767 | 0.757 | 14.37 |

> 图解：两个基线分别是"直接复制输入"和"去掉源输入的解码器"。复制输入在上色任务上 F1 高达 0.998 并不奇怪——它本来就是原图；真正说明问题的是结构类任务上 Jeveration 明显高于两个基线，且风格任务上 PSNR 也优于无源解码器。

### 稠密预测：与专门模型打平

还是同一个 checkpoint，在 NYUv2 上以约 78 ms 预测分割、深度和表面法线，mIoU 达到 67.7，与使用相同骨干网络、只做稠密预测的专门模型基本持平。

![Input](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/dense_a_img.jpg)

![Segmentation](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/dense_a_seg.jpg)

![Depth](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/dense_a_depth.jpg)

![Normals](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/dense_a_normal.jpg)

![Input](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/dense_d_img.jpg)

![Segmentation](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/dense_d_seg.jpg)

![Depth](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/dense_d_depth.jpg)

![Normals](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/dense_d_normal.jpg)

![Input](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/dense_c_img.jpg)

![Segmentation](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/dense_c_seg.jpg)

![Depth](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/dense_c_depth.jpg)

![Normals](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Jeveration-System-One-Models-Now-Generate/images/dense_c_normal.jpg)

> 图解：三组 NYUv2 样本，从左到右（按行）依次为输入图像、语义分割、深度图与表面法线预测。

| Model | Seg. mIoU ↑ | Depth abs. (m) ↓ | Depth δ₁ ↑ | Normal mean (°) ↓ |
| --- | --- | --- | --- | --- |
| Jeveration | 67.7 | 0.267 | 0.898 | 24.2 |
| Dense-only, one task each | 67.8 | 0.246 | 0.915 | 21.2 |
| Dense-only, three tasks | 67.3 | 0.253 | 0.912 | 23.0 |
| DeepLabV3+ R50 ‡ | 53.5 | 0.393 | – | 22.0 |

> 图解：NYUv2 测试集 654 张图像。Dense-only 模型使用相同骨干网络，其中"一个任务一个模型"和"三任务合一"两种设置分别作为上限与对照；‡ 为引用自原论文的报告结果。Jeveration 与这些专门模型的差距都在毫厘之间，而 DeepLabV3+ 的分割和深度明显更弱。

## 消融：每个组件各贡献了什么

团队的消融实验每次只改动一个组件，因此数字只在各卡片内部可比。

**修正目标（correction target）**。去掉它之后 GenEval 几乎不变（0.73 对 0.74），但 HPSv2.1 从 28.03 降到 27.92。作者据此判断：分布匹配负责定构图，修正目标负责打磨细节。

| Variant | GenEval | HPSv2.1 |
| --- | --- | --- |
| With correction | 0.74 | 28.03 |
| Without correction | 0.73 | 27.92 |

**图像头的双分支**。图像头用两个分支预测每个 code：一个从 tokenizer 的 codebook 初始化，另一个更宽、自由学习。在第一阶段模型上测量，两分支合用的效果超过任何一个单用。

| Variant | GenEval | HPSv2.1 |
| --- | --- | --- |
| Both branches | 0.64 | 25.42 |
| Wide branch only | 0.60 | 25.34 |
| Codebook branch only | 0.59 | 25.04 |

**跨任务联合训练**。加入图生图和稠密任务后，文生图质量几乎没有损失（DPG 78.24 对 78.61），且两次训练收到的文生图更新次数大致相同。这说明"一个 checkpoint 干三件事"几乎没有付出质量代价。

| Training tasks | GenEval | HPSv2.1 |
| --- | --- | --- |
| All tasks | 0.74 | 28.06 |
| Text-to-image only | 0.73 | 28.28 |

## 这意味着什么

对关心推理成本的读者，这篇文章的核心信息是：图像生成不一定需要串行采样。Jeveration 证明了"冻结 VLM + 单次前向并行决策"这条路能同时走通生成与理解——文生图、图生图、稠密预测共享一个 checkpoint，每项 78–92 ms，质量指标与现有统一模型持平。它的边界也很清楚：所有速度数据来自单张 H200 上的团队自测，GenEval 0.74 是"有竞争力"而非领先，且稠密预测目前只验证了 NYUv2。如果你的场景是延迟敏感、任务混合的图像生成与理解，这个方向值得跟踪；如果追求最高画质，它还不是答案。

> 本文参考自 [Jeveration: System One Models Now Generate](https://carol-lyh.github.io/Jeveration/)