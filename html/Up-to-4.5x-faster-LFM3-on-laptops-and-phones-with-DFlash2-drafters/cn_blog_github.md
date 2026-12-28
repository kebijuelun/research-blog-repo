# DFlash2：草稿树让端侧 LFM3 最高提速 4.5 倍

在手机和笔记本上跑 4-bit 量化的小模型，解码常常卡在逐个 token 串行生成上：算力还有余量，内存带宽和串行步数却先成了瓶颈。Liquid AI 发布的 LFM3-DFlash2 drafter 家族正是针对这一问题，包含面向 LFM3-1.7B 的 `LFM3-1.7B-DFlash2` 和面向多模态模型 LFM3-VL-2B 的 `LFM3-VL-2B-DFlash2`。

团队自测的结果相当直接：在 Apple M5 Max 上，LFM3-1.7B 使用推荐采样参数时达到 1,353 tokens/s，是不带 drafter 时 400 tokens/s 的 3.4 倍；在 Samsung Galaxy S26 Ultra 上则达到 178 tokens/s，是无 drafter 基线 40 tokens/s 的 4.5 倍。这些加速针对的是端侧常见的 4-bit 版本，并通过修改后的拒绝采样保证输出分布与目标模型单独运行时一致——drafter 改变的是 token 生成的速度，而不是模型回答的分布。

## 草稿树如何把串行猜测变成并行验证

推测解码（speculative decoding）的思路是让一个小草稿模型先猜后面几个 token，再由大目标模型一次前向传播批量检查，保留到第一个与目标模型不一致的位置为止。这样能把多步串行解码压缩成少数几次验证，但前提是草稿猜得够准，而且一次猜得够多。

DFlash 的做法是一次前向传播直接吐出整块 token，而不是一个一个地猜。DFlash2 在此基础上为每个位置保留多个候选，再用一个小型选择器挑出最可能的路径。Liquid AI 又往前推了一步：把概率最高的候选组织成一棵草稿树。每个候选按它从当前 token 出发的整条路径概率打分，树里保留得分最高的一批分支。

树的形状因此能跟着草稿模型的信心变化。草稿模型把握大时，树退化成一条长链，一次验证可以连续收下更多 token；把握不大时，树分出多条岔路，给不确定的位置留下备选，避免整段猜测因为中间一个词跑偏而全部作废。

![草稿树结构示意](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Up-to-4.5x-faster-LFM3-on-laptops-and-phones-with-DFlash2-drafters/images/15ny7n7-fKa9GctYrUnug.png)

> 图解：草稿模型一次提出多个位置的候选并组成树状结构，高概率路径与备选分支同时交给目标模型；树形随草稿模型的置信程度伸缩，而不是固定成一条链或固定宽度的网格。

目标模型在一次前向传播中验证整棵树，关键是注意力掩码：每个节点只关注提示词和自己的祖先节点，不会看到其他分支的内容，因此同一次并行计算里可以互不干扰地检查多条候选路径。在贪心解码下，一个草稿 token 只有目标模型本来也会选它时才被保留；在采样模式下，团队采用基于 Leviathan et al. 和 Chen et al. 工作的修改版拒绝采样，让最终输出分布保持与目标模型单独采样相同。

## 用 BF16 生成训练轨迹，按 4-bit 接受率挑权重

这两个 drafter 的参数规模都是 338.8M，每次前向传播起草后续 15 个 token，对应块大小（block size）为 16。训练数据来自 BF16 精度版 LFM3-1.7B 和 LFM3-VL-2B 的 rollout，也就是让原始精度模型先跑出轨迹，再让草稿模型学习这些轨迹上的续写。

实际部署时，草稿模型面对的却是 4-bit 目标模型，两者预测的 token 分布并不完全重合。团队的应对方式是调整模型选择标准：每训练完一个 epoch，直接拿 4-bit 目标模型测接受率（acceptance rate），按这个指标而不是验证集 loss 来挑选 checkpoint。换句话说，验证 loss 更低不代表草稿更合 4-bit 模型的口味，真正决定加速效果的是目标模型愿意收下多少草稿 token。

![drafter 训练与 checkpoint 选择流程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Up-to-4.5x-faster-LFM3-on-laptops-and-phones-with-DFlash2-drafters/images/14EsN5ysaZfl255yOdpLV.png)

> 图解：草稿模型在 BF16 目标模型的 rollout 上训练，部署时配合 4-bit 目标模型推理，并以 4-bit 模型上的接受率作为选模依据，缩小训练精度与部署精度之间的偏差。

4-bit 目标模型本身还依赖具体芯片。在 M5 Max 上，团队使用公开的 LFM3 Q4_0 QAD checkpoint；在 Galaxy S26 Ultra 上，则使用为 Snapdragon NPU 构建的 4-bit 权重格式。团队报告这两种 4-bit 格式与 BF16 模型都足够接近，因此同一个 drafter 不需要针对两种格式分别重训，就能同时配合它们工作。

## 笔记本与手机上的速度测试

所有速度数字都来自团队自己的推理引擎，Apple silicon 版本以 `lfm3-metal` 发布。测试统一采用 batch size 1、4-bit 目标模型和 LFM3 推荐采样参数：temperature 0.1、top-k 50、repetition penalty 1.1。文本任务使用五个 SpecForge 测试集，视觉任务使用 MMSpec 的测试划分，各测试集等权汇总。

草稿树大小按芯片的内存带宽与算力之比分别调优：M5 Max 上用较小的树，Galaxy S26 Ultra 上用较大的树。这个取舍很符合直觉——并行算力更容易喂饱的平台可以通过更宽的候选树提高单次验证的收获；而算力相对紧张的平台，树太宽反而会增加验证开销。

![端侧推理速度测试结果之一](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Up-to-4.5x-faster-LFM3-on-laptops-and-phones-with-DFlash2-drafters/images/gIE3FmKYUdVpOutbE4k3f.png)

![端侧推理速度测试结果之二](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Up-to-4.5x-faster-LFM3-on-laptops-and-phones-with-DFlash2-drafters/images/QqUUYNlN5WIOkIZ57UFY9.png)

> 图解：团队按文本和视觉任务分别报告带 drafter 与无 drafter 的解码速度。阅读这类对比时需要连同树大小、采样参数和目标模型的 4-bit 格式一起看，它们共同决定了加速倍数能否复现。

在 Apple M5 Max 上，树大小设为 15 时，LFM3-1.7B 达到 1,353 tokens/s，是 400 tokens/s 基线的 3.4 倍，而且每个文本测试集都保持在 1,000 tokens/s 以上。多模态的 LFM3-VL-2B 达到 1,283 tokens/s，相比 426 tokens/s 的基线是 3.0 倍。如果换成贪心解码，速度还能再往上走：文本为 1,596 tokens/s，视觉为 1,389 tokens/s。

![M5 Max 相关测试对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Up-to-4.5x-faster-LFM3-on-laptops-and-phones-with-DFlash2-drafters/images/mMy-aK2YDwj1iv8f7E1Zw.png)

在 Samsung Galaxy S26 Ultra 上，树大小设为 34 时，LFM3-1.7B 从 40 tokens/s 提升到 178 tokens/s（4.5 倍）；LFM3-VL-2B 从 51 tokens/s 提升到 195 tokens/s（3.8 倍）。团队强调每一次前向传播都跑在 NPU 上，而且这些数字是手机发热后持续运行（warm phone）时的稳定速度，不是刚启动时的短时峰值。

更大的树在手机上确实换来了收益：文本任务中，手机端每次验证平均接受 5.4 个 token，高于 M5 Max 上的 5.1 个。把这组数字和树大小放在一起看，手机更大的树（34 对 15）并没有带来线性增长的接受长度，但额外的并行候选仍在 NPU 算力承受范围内转化成了更高的每秒 token 数。

![Galaxy S26 Ultra 相关测试对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Up-to-4.5x-faster-LFM3-on-laptops-and-phones-with-DFlash2-drafters/images/9rURza1vLe_8ZLikNYfgZ.png)

## 谁适合用，怎么跑起来

团队的定位很明确：当你在算力有余量的新款端侧芯片上运行 4-bit 的 LFM3-1.7B 或 LFM3-VL-2B 时，适合考虑 DFlash2 drafter。它的加速本质上是用额外的并行验证计算换取更少的串行解码步数，所以“有富余算力”是前提条件，而不是所有老芯片都能直接获得的加速。

在 Apple 生态里，参考引擎 `lfm3-metal` 支持在 Mac 和 iPhone 上用 DFlash2 树验证运行这两个模型，但要求芯片带有 Metal 4 Neural Accelerators，也就是 M5 或 A19 及更新的芯片。对于余量较少的设备，例如 Apple M4，模型合集中另外提供了 DSpark drafter：`LFM3-1.7B-DSpark` 和 `LFM3-VL-2B-DSpark`。

在 Mac 上，可以从源码构建并启动对话界面：

```bash
git clone https://github.com/Liquid4All/lfm3-metal.git
cd lfm3-metal
make
uv run chat.py            # LFM3-1.7B
uv run chat.py --vision   # LFM3-VL-2B; /image PATH attaches a picture
```

首次运行会自动从 Hugging Face 下载 Q4_0 模型和 DFlash2 drafter，团队估计大约需要一分钟。模型已放在 Hugging Face 的 LFM3 Drafters 合集中，`docs.liquid.ai` 上也提供了推测解码使用指南。

回到开头的问题：DFlash2 解决的是 4-bit LFM3 在端侧逐个生成 token 太慢的问题。团队用 338.8M 参数的单次块起草、自适应草稿树和按 4-bit 接受率选模，在 M5 Max 和 Galaxy S26 Ultra 上分别拿到了最高 3.4 倍和 4.5 倍的文本模型加速，同时保持与目标模型一致的输出分布。如果你手边是 M5 系列 Mac 或较新的 Snapdragon NPU 设备，可以用 `lfm3-metal` 或官方合集实测自己的负载，并留意树大小需要按设备内存与算力比例调整；如果设备是 M4 这类算力余量有限的芯片，则更适合先看同合集里的 DSpark 方案。以上性能均来自团队自测，覆盖的是 batch size 1、指定采样参数和特定测试集下的表现。

> 本文参考自 [Up to 4.5x faster LFM3 on laptops and phones with DFlash2 drafters](https://huggingface.co/blog/LiquidAI/lfm3-dflash2)