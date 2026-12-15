# InternVL：6B 视觉编码器与三阶段渐进对齐

这篇文章要解决一个日益尖锐的矛盾：LLM 的参数规模已扩展至上千亿，而多模态系统里常用的视觉编码器还普遍停留在 1B 左右，"胶水层"（QFormer、线性投影）又小又是随机初始化，特征空间和 LLM 也对不齐。InternVL 的思路很直接：**把视觉编码器本身扩大到 6B（InternViT-6B），再配一个 8B 参数、用多语言 LLaMA 初始化的语言中间件 QLLaMA，用"对比学习 → 生成学习 → 指令微调"的三段渐进式训练把两者对齐**。结果相当扎实：32 个通用视觉语言基准 SOTA，ADE20K 线性 probing 47.2 mIoU（比 ViT-22B 高 12.6），多模态对话 MME 拿到 1586.4 分，而且在参数量更大的情况下冻结 LLM 解码器也能工作。

## 背景：视觉基础模型为什么掉队了

LLM 的爆发带动了 VLLM（Vision LLM）的繁荣，LLaVA、MiniGPT-4、Qwen-VL 等一系列工作证明了视觉语言对话的可行性。但论文尖锐地指出：**VLLM 的上游——视觉基础模型——并没有跟上 LLM 的扩张速度**。

现有 VLLM 连接视觉编码器和 LLM 的方式，普遍是轻量"胶水层"，比如 BLIP-2 的 QFormer、LLaVA 的线性投影。作者归纳了三个痛点：

1. **参数量级不对等**：LLM 动辄千亿参数，视觉编码器才约 1B，LLM 的容量被白白浪费；
2. **表征不一致**：视觉模型要么在 ImageNet、JFT 这类纯视觉数据上训练，要么和 BERT 系列对齐，特征空间和 LLM 天然有鸿沟；
3. **连接效率低**：胶水层轻量且随机初始化，捕捉不到跨模态之间丰富的交互关系。

一句话总结作者的思路：**既然胶水层太弱，那就把"胶水"本身也做成一个大模型**。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Guidelines-for-Author-Response/figure/moti.png)

> 图解：这张图对比了三种基础模型形态。(a) 传统视觉基础模型（如 ResNet），只在分类任务上预训练；(b) 视觉语言基础模型（如 CLIP），用图文对做双塔对比学习；(c) 就是本文的 InternVL——把大规模视觉基础模型（InternViT-6B）和 LLM 对齐，同一份参数既能做对比任务又能做生成任务。关键洞察是：与其在 1B 的视觉模型后面接一个随机初始化的小连接器，不如把视觉塔和连接器都做大。

## 方法总览：瑞士军刀式的模型设计

InternVL 的整体架构由两个"大块头"组成：

- **InternViT-6B**：一个 6B 参数的 vanilla ViT，作者在深度 {32, 48, 64, 80}、head 维度 {64, 128}、MLP 比例 {4, 8} 之间做了系统搜索；
- **QLLaMA**：一个 8B 参数的语言中间件，用多语言增强版 LLaMA-7B 初始化，额外加了 96 个可学习 query 和 cross-attention 层（约 1B 参数，随机初始化）。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Guidelines-for-Author-Response/figure/arch.png)

> 图解：InternVL 的三阶段渐进式训练策略。第一阶段做视觉语言对比训练（Contrastive），用网络上海量的 noisy 图文对；第二阶段做视觉语言生成训练（Generative），只用清洗后的高质量图文对；第三阶段是监督微调（SFT），用高质量的 caption、VQA 和多模态对话指令数据。这是一个"先粗后精"的数据消费顺序：先用大规模 noisy 数据建立跨模态对齐，再在精细数据上打磨生成能力。

这里有个很巧妙的比喻：作者把 InternVL 称为**"瑞士军刀"**。因为两个组件可以灵活拆分组合，覆盖四类任务：

1. **视觉感知**：InternViT-6B 单独作为 backbone，输入图像 $I\in\mathbb{R}^{H\times W\times 3}$，输出特征图 $F\in\mathbb{R}^{H/14\times W/14\times D}$，可以做分割等密集预测，也可以接全局平均池化 + 线性层做分类；
2. **对比任务**：InternVL-C 只用 InternViT 编码图像，InternVL-G 用 InternViT + QLLaMA 组合编码，文本特征 $T_f$ 取 QLLaMA 的 `[EOS]` token，用相似度做检索和零样本分类；
3. **生成任务**：QLLaMA 的 query 把视觉特征"重组"成语言模型的前缀文本，后续 token 逐个自回归生成——因为 QLLaMA 本身有 8B 参数，它 zero-shot 就会写 caption；
4. **多模态对话**：InternVL-Chat，用 MLP 或整个 QLLaMA 作为连接器，接到现成的 LLM 解码器（Vicuna、InternLM 等）上。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Guidelines-for-Author-Response/figure/internvl_c_g.png)

> 图解：InternVL 的四种使用方式。(a)(b) 是对比模式：InternVL-C 直接拿视觉编码器做 attention pooling 得到全局视觉特征；InternVL-G 再过一遍 QLLaMA，用 query 特征做池化，文本侧统一用 QLLaMA 的 `[EOS]` 特征。(c) 是多模态对话的轻量版：InternViT-6B + MLP 接 LLM 解码器。(d) 是完整版：整个 InternVL（含 QLLaMA）一起接入 LLM 解码器，对齐最彻底，性能也最强。

这个设计真正聪明的地方在于**用 LLM 初始化中间件**。QFormer 是随机初始化的"哑桥梁"，而 QLLaMA 天生就说 LLM 的"方言"，跨过去的时候表征几乎无损。这也是它虽然比 QFormer 大约 42 倍、却依然高效的关键原因。

### InternViT-6B 是怎么搜出来的

6B 的 ViT 不能拍脑袋定结构。作者在 100M 的 LAION-en 子集上做对比学习预实验，遍历了 16 个候选配置，最后筛选出 6 个按吞吐排序的变体继续训练 10K 迭代（为了加速，文本塔临时换成随机初始化的 CLIP-L）。三个发现：

1. **速度**：算力没打满时浅层更快；GPU 吃满之后各配置速度差异消失；
2. **精度**：同参数量下，深度、head 维度、MLP 比例对性能影响不大；
3. 最终选了 **变体 3**（width 3200、depth 48、MLP ratio 4、25 个 head），理由是精度、速度、稳定性三者最平衡。

| name | width | depth | MLP | #heads | #param | FLOPs | throughput (bs1/bs128) | zs IN-1K |
|---|---|---|---|---|---|---|---|---|
| variant 1 | 3968 | 32 | 15872 | 62 | 6051M | 1571G | 35.5 / 66.0 | 65.8 |
| variant 2 | 3200 | 48 | 12800 | 50 | 5903M | 1536G | 28.1 / 64.9 | 66.1 |
| **variant 3 (最终)** | 3200 | 48 | 12800 | 25 | 5903M | 1536G | 28.0 / 64.6 | 66.2 |
| variant 4 | 2496 | 48 | 19968 | 39 | 5985M | 1553G | 28.3 / 65.3 | 65.9 |
| variant 5 | 2816 | 64 | 11264 | 44 | 6095M | 1589G | 21.6 / 61.4 | 66.2 |
| variant 6 | 2496 | 80 | 9984 | 39 | 5985M | 1564G | 16.9 / 60.1 | 66.2 |

对比之下，InternViT-6B（5.9B 参数）比 ViT-G（1.8B）、EVA-02-ViT-E（4.4B）都大，但远小于 ViT-22B（21.7B）——用大约四分之一的参数做到了后面会看到的反超。

## 渐进式对齐：三段训练各解决什么问题

模型这么大，数据又脏，一口气端到端训练必然不稳。作者的对策是**渐进式对齐（progressive alignment）**：先对比、再生成、最后指令微调，数据从"海量 noisy"逐步过渡到"精细高质量"。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Guidelines-for-Author-Response/figure/stage1_2_datasets.png)

> 图解：(a) 是前两个阶段用到的 web-scale 图文数据来源总览，包括 LAION-en、LAION-multi、LAION-COCO、COYO、Wukong 等；(b)-(g) 是对应的评测全景：图像分类、视频分类、图文检索、视频文本检索、图像描述和语义分割，几乎把视觉语言主流任务一网打尽。

### 第一阶段：视觉语言对比训练（Contrastive）

用多语言 LLaMA-7B 做文本塔、InternViT-6B 做图像塔，在 web-scale noisy 图文对上做 CLIP 式的对称交叉熵对比学习。原始数据 6.03B 对，轻度清洗后保留 4.98B。第一阶段的过滤只考虑六个因素：CLIP 相似度、水印概率、不安全概率、美学分数、分辨率、caption 长度，只剔除极端样本保证训练稳定；同时还剔除了与 ImageNet-1K/22K、Flickr30K、COCO 重复的数据，保证零样本评测的公平性。这一阶段的产出是：零样本分类/检索能力大幅增强，同时 InternViT-6B 作为纯视觉 backbone 也非常好用。

### 第二阶段：视觉语言生成训练（Generative）

接入 QLLaMA（继承第一阶段的 LLaMA-7B 权重），**冻结 InternViT-6B 和 QLLaMA，只训练新加的 query 和 cross-attention 层**。因为生成式训练对 caption 质量敏感，第二阶段上了更严格的数据清洗：根据长度、完整性、可读性剔除乱码、样板文本（菜单、报错信息、重复文本）、冒犯性内容、占位符和源代码，数据从 4.98B 砍到 1.03B。

损失函数沿用 BLIP-2 的三件套：

$$
\mathcal{L} = \mathcal{L}_{ITC} + \mathcal{L}_{ITM} + \mathcal{L}_{ITG}
$$

即图文对比损失（ITC）、图文匹配损失（ITM）、图像条件文本生成损失（ITG）之和。这个设计的用意很清晰：**生成式监督给对比学习补上"细粒度理解"这一课**，同时让视觉特征空间进一步向 LLM 靠拢。

### 第三阶段：监督微调（SFT）

用 MLP 层把 InternVL 接到现成的 LLM 解码器（Vicuna 或 InternLM）上，在约 400 万条高质量指令数据上做 SFT。数据构成很有讲究：caption 588K、VQA 1.1M、OCR 类 294K、grounding 323K、grounded caption 284K、对话类 1.4M。因为 QLLaMA 和 LLM 特征空间本来就接近，**即使冻结 LLM 解码器、只训 MLP 层，也能拿到很强的多模态对话性能**，既省算力又保留了 LLM 原有的语言能力。

### 训练配置一览（复现向）

| config | stage 1 | stage 2 |
|---|---|---|
| 图像编码器初始化 | 随机初始化 | 继承 stage 1 |
| 文本编码器初始化 | 多语言 LLaMA-7B | 继承 stage 1 |
| 图像编码器 peak lr | 1e-3 | 冻结 |
| 文本编码器 peak lr | 1e-4 | 冻结 |
| cross-attn peak lr | -- | 5e-5 |
| batch size | 164K | 20K |
| warm-up / 总迭代 | 5K / 175K | 2K / 80K |
| 见过样本数 | 28.7B | 1.6B |
| 输入分辨率 | 196² → 224² | 224² |
| 可训练 / 总参数 | 13B / 13B | 1B / 14B |
| GPU | 640×A100 (80G) | 160×A100 (80G) |

第一阶段的规模相当可观：640 张 A100、batch size 164K、175K 迭代、约 287 亿样本。而且先用 196×196 分辨率 + 50% token 掩码（借鉴 FLIP）提效，最后 5 亿样本才切到 224×224 不加掩码。第二阶段则完全冻结主干，160 张 A100 只训 1B 参数，性价比极高。

两阶段的数据清洗规模如下表（"remain" 指清洗后占原始数据的留存率）：

| dataset | 语言 | 原始 | 清洗后 | stage 1 留存 | stage 2 留存 |
|---|---|---|---|---|---|
| LAION-en | 英文 | 2.3B | 1.94B | 84.3% | 4.0% (91M) |
| LAION-COCO | 英文 | 663M | 550M | 83.0% | 83.0% (550M) |
| COYO | 英文 | 747M | 535M | 71.6% | 26.8% (200M) |
| CC12M | 英文 | 12.4M | 11.1M | 89.5% | 89.5% |
| CC3M | 英文 | 3.0M | 2.6M | 86.7% | 86.7% |
| SBU | 英文 | 1.0M | 1.0M | 100% | 100% |
| Wukong | 中文 | 100M | 69.4M | 69.4% | 69.4% |
| LAION-multi | 多语言 | 2.2B | 1.87B | 85.0% | 4.5% (100M) |
| **Total** | 多语言 | **6.03B** | **4.98B** | **82.6%** | **17.0% (1.03B)** |

注意 LAION-multi 在第二阶段只留了 4.5%——多语言 noisy 数据对生成训练帮助有限，这个取舍很理性。

## 实验：从像素级感知到多模态对话

先上一张总览图，直观感受 InternVL 的任务覆盖面：

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Guidelines-for-Author-Response/figure/sota.png)

> 图解：InternVL 在图像分类、视频分类、图文检索、图像描述、多模态对话五类任务上与各路 SOTA 的对比（仅纳入用公开数据训练的模型）。IN 指 ImageNet。可以看到灰色（InternVL）的柱子在各任务上都处于领先位置，这是"一个模型通吃"的直接证据。

### 视觉感知：InternViT-6B 单独使用就很强

**ImageNet 线性 probing**（冻结 backbone 只训线性分类器）是视觉表征质量的试金石：

| method | #param | IN-1K | IN-ReaL | IN-V2 | IN-A | IN-R | IN-Ske | avg. |
|---|---|---|---|---|---|---|---|---|
| OpenCLIP-G | 1.8B | 86.2 | 89.4 | 77.2 | 63.8 | 87.8 | 66.4 | 78.5 |
| DINOv2-g | 1.1B | 86.5 | 89.6 | 78.4 | 75.9 | 78.8 | 62.5 | 78.6 |
| EVA-01-CLIP-g | 1.1B | 86.5 | 89.3 | 77.4 | 70.5 | 87.7 | 63.1 | 79.1 |
| ViT-22B*（私有 JFT-3B） | 21.7B | 89.5 | 90.9 | 83.2 | 83.8 | 87.4 | -- | -- |
| **InternViT-6B (ours)** | 5.9B | **88.2** | **90.4** | **79.9** | **77.5** | **89.8** | **69.1** | **82.5** |

5.9B 参数的 InternViT-6B 在平均指标上以 82.5 超过所有不用私有 JFT 数据的公开模型——**这是不用 JFT 数据集的最好线性评测结果**。

**ADE20K 语义分割**更能体现像素级感知能力，三个设定全面优于 ViT-22B：

| method | 设定 | 参数量 (train/total) | mIoU |
|---|---|---|---|
| ViT-22B (frozen) | Linear | 0.9M / 21.7B | 34.6 |
| **InternViT-6B (frozen)** | Linear | 0.5M / 5.9B | **47.2** |
| ViT-22B (frozen) | UperNet | 0.8B / 22.5B | 52.7 |
| **InternViT-6B (frozen)** | UperNet | 0.4B / 6.3B | **54.9** |
| ViT-22B | UperNet 全参微调 | 22.5B / 22.5B | 55.3 |
| **InternViT-6B** | UperNet 全参微调 | 6.3B / 6.3B | **58.9** |

Linear probing 设定下 47.2 mIoU，**比 ViT-22B 整整高 12.6**，而且可训练参数只有对方的约一半。few-shot 分割（1/16 到全量数据）上五个设定也全部优于 ViT-22B（全量时 57.2 vs 54.9）。

### 零样本视觉语言任务

**零样本图像分类**：InternVL-C 在 ImageNet 及变体上优势明显，平均 82.4，比 EVA-02-CLIP-E+（80.9）更高，且 IN-1K 与各变体的差距 $\Delta$ 只有 0.8，分布漂移下的鲁棒性是全场最稳的之一。多语言 ImageNet-1K（5 种语言）平均 64.0，远超 OpenCLIP-XLM-R-H 的 55.9。

把视野扩大到 20 个分类数据集（CIFAR、Caltech-101、SUN397、Eurosat、FER2013 等），InternVL-C 平均 78.1 top-1 准确率，比此前最强的 EVA-02-CLIP-E+（77.1）高 1 个点，证明泛化性不只属于 ImageNet 家族。

**零样本视频分类**：只用每视频 1 帧中心帧，InternVL-C 在 Kinetics-400/600/700 上分别达到平均精度 76.1 / 75.5 / 67.5，比 EVA-02-CLIP-E+ 高 +6.3 / +6.2 / +4.1；采 8 帧后进一步提升至少 3.3 个点（K400 平均 79.4），还超过了用 web-scale 视频数据训练的 ViCLIP。

**零样本图文检索**：这是 QLLaMA 的主场。英文 Flickr30K/COCO + 中文 Flickr30K-CN/COCO-CN 四个数据集上，InternVL-C 平均 86.6，InternVL-G 平均 **88.8**，全部刷新 SOTA。多语言 XTD（8 种语言）上 InternVL-G 平均 recall@10 达 96.6；MSR-VTT 零样本视频文本检索 8 帧设定平均 63.4，逼近专门加时间注意力层训练的 LanguageBind（62.8 已被反超）。检索的提升说明：**用 QLLaMA 对图像做二次编码，确实让视觉和语言特征对得更齐**。

**零样本图像描述**：不靠 LLM 解码器，QLLaMA 自己在 COCO Karpathy test 上就写出 128.2 CIDEr，超过一众带 LLM 的模型；Flickr30K 79.2、NoCaps 113.7 也与 SOTA 相当。

### 多模态对话：冻结解码器也能打

SFT 之后的 InternVL-Chat 是重头戏。在 9 个基准的 SOTA 对比表中（caption 3 个 + VQA 4 个 + 对话 2 个），最强的 InternVL-Chat（InternViT-6B + QLLaMA + Vicuna-13B，只训 13B 参数）成绩如下：

| 模型 | COCO | Flickr30K | NoCaps | VQAv2 | GQA | VizWiz | TextVQA | MME | POPE |
|---|---|---|---|---|---|---|---|---|---|
| LLaVA-1.5 (Vicuna-13B) | -- | -- | -- | 80.0 | 63.3 | 53.6 | 61.3 | 1531.3 | 85.9 |
| Qwen-VL-Chat | -- | 81.0 | 120.2 | 78.2 | 57.5 | 38.9 | 61.5 | 1487.5 | -- |
| **InternVL-Chat (QLLaMA, V-13B)** | **146.2** | **92.2** | **126.2** | **81.2** | **66.6** | **58.5** | **61.5** | **1586.4** | **87.6** |

InternVL-Chat 在表中九项指标上均取得最佳结果。特别值得注意的是对话基准 **MME 1586.4 和 POPE 87.6**：在可训练参数量公平的前提下优于所有前作。能力级评测 Tiny LVLM（覆盖视觉推理、感知、知识获取、常识、幻觉五个维度）上，InternVL-Chat 总分 327.6，同样是第一。

## 消融实验：每个设计都有据可依

**特征一致性消融**是全文最能说明问题的一张表。实验刻意用最简设置：只用 LLaVA-Mix-665K 数据、单阶段 SFT、只训练 MLP 层，纯粹比较各视觉基础模型和 LLM 的"原生对齐程度"：

| visual encoder | glue layer | LLM | MME | NoCaps | OKVQA | VizWiz_val | GQA |
|---|---|---|---|---|---|---|---|
| EVA-E | MLP | Vicuna-7B | 970.5 | 75.1 | 40.1 | 25.5 | 41.3 |
| InternViT-6B | MLP | Vicuna-7B | 1022.3 | 80.8 | 42.9 | 28.3 | 45.8 |
| InternViT-6B | QLLaMA | Vicuna-7B | 1227.5 | 94.5 | 51.0 | 38.4 | 57.4 |

两个结论：(1) 同等 MLP 连接器下，InternViT-6B 本身就比 EVA-E 对齐得更好（说明第一阶段渐进对齐训练有效）；(2) 换成 QLLaMA 做"胶水层"后，五项任务全部大幅提升——**这正是"特征空间与 LLM 一致"假设的直接验证**。

**与其他 LLM 的兼容性**：把解码器从 Vicuna-7B 换成 InternLM-7B，MME 从 1525.1 微升到 1532.8，各项基本持平甚至更好，证明 InternVL 的对齐成果可以平滑迁移到任意现成 LLM 上。

**效率分析**：单张 A100、batch 128、Flash Attention + bf16 下，InternVL-C 在 224/336/448 分辨率编码一对图文分别耗时 20.4 / 40.1 / 71.8 ms（48.9 / 24.9 / 13.9 FPS）；InternVL-G 因多走一遍 QLLaMA，耗时变为 28.6 / 50.4 / 84.6 ms。三个观察：(1) 分辨率是帧率的决定性因素；(2) QLLaMA 带来的开销温和；(3) 文本编码成本几乎可以忽略，时间大头在图像编码。作者也坦承还有量化、TensorRT 等优化空间，选 C 还是选 G 取决于你对效率和性能的权衡。

## 总结与展望

回顾这篇工作的核心要点：

- **问题**：VLLM 的视觉基础模型和 LLM 之间存在参数量级、特征表示、连接效率三重鸿沟，轻量胶水层补不上；
- **方法**：InternVL 把视觉编码器扩到 6B（InternViT-6B），用 8B 的 QLLaMA 作 LLM 初始化的语言中间件，经"对比 → 生成 → 指令微调"三阶段渐进对齐，海量大模型只训练 1B 新参数；
- **数据**：6.03B 图文对逐级清洗到 4.98B（对比阶段）和 1.03B（生成阶段），加上 400 万条指令数据，全部公开来源；
- **结果**：32 个通用视觉语言基准 SOTA——ADE20K 线性 probing 47.2 mIoU（比 ViT-22B 高 12.6）、20 个数据集零样本分类平均 78.1、图文检索平均 88.8、多模态对话 MME 1586.4；
- **附加优势**：特征空间与 LLM 天然对齐，冻结解码器只训 MLP 就有强对话能力，且兼容 Vicuna、InternLM 等多种 LLM。

局限与展望也同样清晰：本文验证的是"扩大 + 对齐"这条路的可行性，而视觉编码器 6B 远不是终点；当视觉塔继续向 LLM 的尺度逼近、且对齐策略能复用到视频等更多模态时，统一多模态基础模型的想象空间才刚刚开始。

> 本文参考自 [InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks](https://arxiv.org/abs/2312.14238)