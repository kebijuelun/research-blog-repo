# COCOCHAOS 与 AoT-CF：剥离压缩伪影，重测视频模型的时间方向感

判断视频是在正放还是倒放，也就是“时间之箭”（Arrow of Time，AoT），常被用来检验视频与世界模型是否真正理解了物理世界的演化规律，这直接关系到具身智能的安全性评估。这篇论文揭示了一个隐蔽的漏洞：H.264 等标准视频编码器会让画面质量沿时间轴产生系统性偏差，模型完全可以靠捕捉这种压缩伪影“抄近道”，而不必理解视频内容。为此，作者构建了互补基准 COCOCHAOS 与 AoT Codec-Free（AoT-CF），把编码线索与视频语义拆开重测。结果相当犀利：在完全没有语义时间线索的 COCOCHAOS 上，基于像素的探针对正向编码视频的识别准确率高达 **98%**，对反向编码视频却只有 **2%**；而在剥离帧间编码的无损 AoT-CF 上，V-JEPA 2 和 Qwen3-VL 的准确率也跌至 **58%** 和 **57%**。下面我们沿着“伪影如何产生、如何进入模型、如何干扰评测”的链条，完整拆解这项研究。

## 一、提出问题：视频模型真的看懂“时间方向”了吗？

让 AI 理解物理世界如何演化，是通向具身智能的必经之路。一个便捷的测试方法是让模型区分正放与倒放的视频：冰块融化、物体坠落、水花四溅，这些过程都有明确的单向性。

然而，这个测试成立的前提是，模型必须从视频的 **语义内容** 中推断方向。如果模型依赖的是无关的干扰变量，那么高准确率就成了假象。

![图 1：压缩伪影可能成为时间方向判断的捷径](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Video-and-World-Models-Should-Understand-the-Arrow-of-Time-but-Can-Secretly-Cheat-with-Compression-Artifacts-Instead/figs/codec_teaser.png)

> 图解：即使模型不理解画面中的物理过程，也可能利用视频压缩留下的时间不对称痕迹（如某些帧更清晰、某些帧更模糊）来判断播放方向，从而高估模型的时间理解能力。

早在 2018 年就有研究考察过编码器信息能否用于 AoT 任务，但当时结论是模型并未利用这类信息。此后，视频自监督模型（如 VideoMAE）、潜空间预测模型（如 V-JEPA 系列）以及多模态大模型（如 Qwen3-VL）不断涌现，压缩伪影是否会成为跨模型、跨评测协议的捷径，一直缺乏系统检验。

在视觉表征学习中，“捷径学习”（Shortcut Learning）并不新鲜：模型可能从像素里读出相机元数据，或学到虚假相关性。本文要做的，就是把标准视频编码引入的时间不对称伪影，从编码器一路追踪到深度特征，再检验它如何左右两类主流 AoT 评测范式——嵌入探针（Probing）与预期违背（Violation of Expectation，VoE）。

## 二、背景铺垫：视频编码为何天生“偏袒”前半段？

要理解这个漏洞，得先知道视频编码器（Codec）是怎么工作的。像 H.264、H.265、VP9 这样的帧间编码器为了省存储和带宽，不会把每一帧都存成完整图片，而是分成三类帧：

- **I 帧（关键帧）**：存储完整图像，画质通常最高，是后续帧的参考锚点。
- **P 帧（前向预测帧）**：只记录与过去帧的差异。
- **B 帧（双向预测帧）**：同时参考过去和未来的帧，只记录变化量。

离 I 帧越远，预测误差和量化损失往往越容易累积，画质随之下降；等遇到下一个 I 帧，画质又“回血”。于是，一段视频里的画质沿时间轴天然是波动的。

![图 2：视频编码原理与三个画质非对称指标](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Video-and-World-Models-Should-Understand-the-Arrow-of-Time-but-Can-Secretly-Cheat-with-Compression-Artifacts-Instead/figs/codec-codec.png)

> 图解：(a) I 帧保存完整图像，P/B 帧仅保存帧间差异，导致不同帧类型的画质不同；(b) 本文用周期性（Periodicity）衡量压缩块接缝、拉普拉斯方差（Lap. Var.）衡量模糊程度、高频带能量（High Band）衡量细节丢失；(c) 将每段视频切成前后两半并累加帧级得分，统计前半段得分更高的视频比例。

### 2.1 编码让视频前半段“画质更好”

作者在无损视频数据集 Xiph 上做了受控实验。该数据集包含两部开源动画电影《Elephant's Dream》（ED）和《Big Buck Bunny》（BBB）各 50 个片段，共 100 个片段，时长 2.7 至 10 秒。作者用 `ffmpeg` 测试了四种编码配置：

- H.264/23：`-c:v libx264 -pix_fmt yuv420p`（默认 CRF 23）
- H.264/35：`-c:v libx264 -pix_fmt yuv420p -crf 35`（高压 CRF 35）
- H.265：`-c:v libx265 -pix_fmt yuv420p`
- VP9：`-c:v libvpx-vp9 -pix_fmt yuv420p`

对每段视频，作者分别累加前半段和后半段采样帧的指标，统计前半段总分更高的视频占比。结果非常一致：

![图 3：四种编码配置下视频前半段与后半段的指标对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Video-and-World-Models-Should-Understand-the-Arrow-of-Time-but-Can-Secretly-Cheat-with-Compression-Artifacts-Instead/figs/codec_cues_pair.png)

> 图解：在字节数（Bytes）、I 帧分布、峰值信噪比（PSNR）和结构相似性（SSIM）等指标上，四种编码配置的平均结果都显示视频前半段的数值更高。其中 I 帧数量和字节数的差异最夸张，分别达到 99.2% 和 93.1%。

完整数据见下表（括号内为波动范围，随机基线为 50.0%）：

| 编码器 | PSNR | SSIM | 字节数（Bytes） | I 帧数量 |
| --- | --- | --- | --- | --- |
| 随机基线（Chance） | 50.0 | 50.0 | 50.0 | 50.0 |
| H.264/23 | 74.0 ± 2.5 | 74.5 ± 2.5 | 92.0 ± 1.9 | 99.8 ± 0.3 |
| H.264/35 | 66.0 ± 2.4 | 66.5 ± 2.4 | 95.5 ± 1.5 | 99.8 ± 0.3 |
| H.265 | 74.0 ± 2.5 | 77.5 ± 2.4 | 90.5 ± 2.2 | 100.0 ± 0.0 |
| VP9 | 86.0 ± 2.4 | 80.5 ± 2.7 | 94.5 ± 1.7 | 97.0 ± 1.2 |
| 平均 | 75.0 | 74.8 | 93.1 | 99.2 |

可以看到，仅凭压缩统计量，就有可能猜出时间方向。但这里还有个关键问题：模型读不到编码器的内部参数，只看解码后的画面，也能发现这种不对称吗？

## 三、追根溯源：压缩伪影如何从像素潜入模型特征？

答案是肯定的。即使完全不看元数据，编码造成的画质偏差也会留在解码后的像素里，并进一步被神经网络编码进特征空间。

### 3.1 像素层面：三个可测量的画质痕迹

作者设计了三个针对单帧亮度平面 $Y \in \mathbb{R}^{H \times W}$ 的指标：

**1. 周期性（Periodicity）——衡量块效应**

编码器的压缩块通常是 4 像素的倍数，会在块边界留下周期性的水平接缝。计算步骤如下：

第一步，对每一行计算水平方向的二阶差分绝对值，再沿高度 $H$ 求平均：

$$
d(x) = \frac{1}{H} \sum_{y=1}^{H} \bigl| Y_{y,x} - 2\,Y_{y,x+1} + Y_{y,x+2} \bigr|, \quad x = 1, \dots, W-2
$$

第二步，将宽度截断为周期 $P = 4$ 的整数倍：

$$
N = P \left\lfloor \frac{W-2}{P} \right\rfloor
$$

第三步，统计同一相位（模 $P$ 同余）列上的平均响应：

$$
p(\phi) = \frac{P}{N} \sum_{k=0}^{N/P - 1} d(kP + \phi + 1), \quad \phi \in \{0, 1, \dots, P-1\}
$$

第四步，用峰值相位响应与平均相位响应之比作为周期性得分：

$$
\mathrm{Periodicity}(Y) = \frac{\max_{\phi} p(\phi)}{\frac{1}{P} \sum_{\phi=0}^{P-1} p(\phi) + \varepsilon}, \quad P = 4,\ \varepsilon = 10^{-8}
$$

**2. 拉普拉斯方差（Laplacian Variance）——衡量清晰度**

即图像拉普拉斯算子的方差，数值越低说明画面越模糊。

**3. 高频带能量占比（High Band）——衡量高频细节**

对去均值后的亮度平面做二维离散傅里叶变换，其中 $\bar{Y} = \frac{1}{HW} \sum_{y,x} Y_{y,x}$：

$$
F(u,v) = \sum_{y=0}^{H-1} \sum_{x=0}^{W-1} \bigl( Y_{y,x} - \bar{Y} \bigr)\, e^{-2\pi i \left( \frac{u y}{H} + \frac{v x}{W} \right)}
$$

计算功率谱 $S(u,v) = |F(u,v)|^2$，并将频率归一化到 $[-\frac{1}{2}, \frac{1}{2})$，得到径向频率：

$$
r(u,v) = \frac{\sqrt{f_y(u)^2 + f_x(v)^2}}{\sqrt{1/2}} \in [0, 1]
$$

取径向频率最高的 25%（即 $r(u,v) \ge 0.75$）构成高频集合 $\mathcal{B}$，计算其对数功率占比：

$$
\mathrm{HighBand}(Y) = \ln\!\left( \frac{\sum_{(u,v) \in \mathcal{B}} S(u,v)}{\sum_{u,v} S(u,v) + \varepsilon_1} + \varepsilon_2 \right), \quad \varepsilon_1 = 10^{-8},\ \varepsilon_2 = 10^{-12}
$$

结果同样清晰：在 Xiph 数据集上，平均有 **72.6%** 的视频前半段周期性更强（H.265 下高达 **83.0%**），**59.5%** 的视频前半段更清晰，**63.5%** 的视频前半段高频细节更丰富。而未压缩的 Raw 视频三项指标都接近 50% 的随机水平。

更重要的是，这种偏差在真实数据集里也存在。例如 Something-Something v2（SSv2）有 **71.3%** 的视频前半段块效应更明显，Egocentric-10K（Ego10K）更是达到 **74.8%**。

| 数据集 | 编码器 | Periodicity（块效应） | Lap. Var.（清晰度） | High Band（高频细节） |
| --- | --- | --- | --- | --- |
| 随机基线（Chance） | — | 50.0 | 50.0 | 50.0 |
| Xiph | Raw（无损） | 47.0 ± 5.0 | 47.0 ± 4.8 | 55.0 ± 4.8 |
| Xiph | H.264/23 | 69.5 ± 2.5 | 58.5 ± 1.9 | 65.5 ± 2.5 |
| Xiph | H.264/35 | 76.5 ± 2.8 | 60.5 ± 2.4 | 65.5 ± 2.9 |
| Xiph | H.265 | 83.0 ± 2.5 | 59.0 ± 2.1 | 57.5 ± 2.4 |
| Xiph | VP9 | 61.5 ± 3.1 | 60.0 ± 2.0 | 65.5 ± 2.3 |
| Xiph 平均（不含 Raw） | — | 72.6 | 59.5 | 63.5 |
| SSv2 | VP9* | 71.3 ± 0.3 | 57.2 ± 0.3 | 64.1 ± 0.3 |
| K400 | H.264* | 67.8 ± 0.3 | 55.1 ± 0.4 | 60.8 ± 0.4 |
| Ego10K | H.265* | 74.8 ± 2.1 | 50.7 ± 2.4 | 52.9 ± 2.5 |
| 真实数据集平均 | — | 71.3 | 54.3 | 59.3 |

注：`*` 表示该数据集最后使用的一道编码器，实际可能经历过多次转码。

### 3.2 特征层面：同一帧换个压缩历史，模型还认得出来吗？

像素里有痕迹，不代表神经网络一定会在意。为了验证这一点，作者设计了一个非常巧妙的“控制变量”实验：

从 Xiph 每段视频的后半段抽取 8 帧，对每一帧分别生成 8 个压缩版本——让编码从不同更早的时刻开始，使同一帧处在距离编码起点 0 到 7 个网格步的位置（从 I 帧到远离 I 帧）。这样，**8 个版本的视觉内容完全相同，只有压缩历史不同**。

接着，作者提取各编码器最后一层的空间平均特征，并减去同一帧在 8 个版本上的均值（特征和画质指标都这样做）。这一步直接消掉了画面内容本身的信息，只留下压缩造成的差异。最后训练岭回归（Ridge）探针预测画质指标，并用两两排序准确率评估（每帧 28 对，随机基线 50%）。

![图 4：压缩伪影在不同视觉模型嵌入空间中的可解码性](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Video-and-World-Models-Should-Understand-the-Arrow-of-Time-but-Can-Secretly-Cheat-with-Compression-Artifacts-Instead/figs/t2q_last_v2.png)

> 图解：在内容完全相同的 8 个压缩版本之间，V-JEPA 2.1、V-JEPA 2 和 MAE 等模型的嵌入空间都能以约 69% 的准确率区分拉普拉斯方差的高低（V-JEPA 2.1 为 69.1%，V-JEPA 2 为 68.6%，MAE 为 69.2%），显著高于 50% 的随机基线。

这个设计的聪明之处在于 **“同帧居中（within-frame centering）”**：它彻底排除了“模型只是认出了物体或场景”的干扰，证明压缩伪影已经实实在在地写进了模型的深度表征里，随时可能被下游预测模块读取。

为了保证结论稳健，作者还做了严格的交叉验证与重采样：特征按编码器标准化、目标做 z-score 归一化；岭回归正则系数在 $[10^{-5}, 10^2]$ 内按半数量级搜索，5 折交叉验证严格按视频片段分组；在 BBB 与 ED 之间双向各跑 3 个随机种子，并用 1000 次片段级自助采样（Bootstrap）计算 95% 置信区间。

确认了伪影无处不在之后，下一个问题自然浮出水面：现有的 AoT 评测，究竟在多大程度上被这些伪影“绑架”了？

## 四、实验设计：如何把“编码伪影”与“语义信息”拆开？

要回答这个问题，必须同时控制两个变量：视频语义本身有没有时间方向，以及视频有没有经过帧间编码。作者构建了两个互补的基准数据集。

### 4.1 去掉时间，保留编码：COCOCHAOS

COCOCHAOS 包含 100 个视频，每个 72 帧。作者从 COCO 数据集中随机抠出 10 个物体，让它们沿直线轨迹在一个静态背景图上随机运动。

物体数量足够多，能充分触发编码器的帧间压缩机制；但运动轨迹完全随机，人类看不出任何“正放更合理”的物理规律。随后，作者用 H.264/23、H.264/35、H.265、VP9 分别对视频做正向和反向编码，并保留无损版本。

![图 5：COCOCHAOS 数据集构建示意](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Video-and-World-Models-Should-Understand-the-Arrow-of-Time-but-Can-Secretly-Cheat-with-Compression-Artifacts-Instead/figs/cocochaos.png)

> 图解：10 个随机运动的 COCO 物体叠加在静态背景上，画面充满运动变化却没有语义上的时间箭头。若模型在此任务上仍表现出极高的正反向区分能力，只能说明它在读取编码伪影。

作者招募了 10 名受试者做二选一强制选择（2AFC）实验，结果人类识别正放版本的准确率仅为 **50.6%**（95% 置信区间 47.5%–53.7%），受试者两两之间的一致率也只有 **49.2%**。这证明 COCOCHAOS 对人类而言确实没有时间方向可言。

### 4.2 去掉编码，保留时间：AoT Codec-Free（AoT-CF）

反过来，如果要看模型真正的物理直觉，就得保留不可逆的动态过程，同时彻底消灭帧间编码。

AoT-CF 同样包含 100 个视频，涵盖重力驱动运动、物体形变、静止物体受扰等天然单向的物理过程。作者直接用 iPhone 的连拍模式（Burst mode）以每秒 10 帧的速度采集独立图像，不经过任何帧间视频编码器。

![图 6：AoT Codec-Free（AoT-CF）数据集示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Video-and-World-Models-Should-Understand-the-Arrow-of-Time-but-Can-Secretly-Cheat-with-Compression-Artifacts-Instead/figs/codec_aot_cf.png)

> 图解：AoT-CF 中的视频包含明确的不可逆物理过程（如物体倒下、液体流动），人类可以轻松分辨正倒放；同时由于以独立图像序列保存，不存在 I/P/B 帧结构带来的时间性画质偏差。

在同样的人类 2AFC 实验中，10 名受试者的识别准确率全部达到 **100%**，确认这些视频的正向与反向极易区分。

### 4.3 人类评测协议细节

为了保证两个用户研究结果可靠，作者采用了统一且严格的实验流程：

- 正放与倒放视频 **同步播放**，受试者可以无限次重播，且必须等两段视频都播完才能作答。
- 每个受试者看到的正放视频左右位置完全平衡，并采用“镜像配对”分配，连续同侧不超过 4 次。
- 正式实验前先做 5 道来自 AoT-PPB 的练习题并提供反馈，正式实验不反馈，每 25 个片段休息一次。
- 受试者年龄在 18 至 63 岁之间，性别均衡；置信区间通过 5000 次双向自助采样估计。

![图 7：用户研究实验说明](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Video-and-World-Models-Should-Understand-the-Arrow-of-Time-but-Can-Secretly-Cheat-with-Compression-Artifacts-Instead/figs/userstudy_instructions.png)

> 图解：受试者看到的指导语明确要求判断“哪个视频正在正放”，并在作答前完整观看两段同步播放的视频。

![图 8：用户研究双选界面示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Video-and-World-Models-Should-Understand-the-Arrow-of-Time-but-Can-Secretly-Cheat-with-Compression-Artifacts-Instead/figs/userstudy_example.png)

> 图解：左右两侧同时播放同一视频的正放与倒放版本，受试者通过点击对应按钮提交判断，消除播放顺序带来的偏差。

有了这两把“手术刀”，作者分别在探针评测和 VoE 评测上进行了实测。

## 五、核心结果：编码方向如何左右探针与 VoE 评估？

### 5.1 线性探针：编码方向一变，准确率从 98% 跌到 2%

作者首先在 SSv2 数据集上训练逻辑回归分类器来区分正放与倒放，然后 **冻结参数**，分别在四种输入空间（原始像素、DINOv3、V-JEPA 2、Qwen3-VL）上测试 SSv2 验证集、COCOCHAOS、AoT-PPB 和 AoT-CF。

测试集包含三种版本：原始视频（无损或原始编码）、正向重编码、反向重编码。对于 SSv2 和 AoT-PPB，重编码沿用数据集原有的编码器。

![图 9：在 SSv2 上训练的线性探针对编码方向的敏感性](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Video-and-World-Models-Should-Understand-the-Arrow-of-Time-but-Can-Secretly-Cheat-with-Compression-Artifacts-Instead/figs/aot_probes_laot2x2_content_acc.png)

> 图解：所有数据集和嵌入空间都呈现出一致规律——正向编码视频的识别准确率显著高于反向编码版本。在无损的 AoT-CF 上，四个输入空间的准确率均低于带编码的正向版本，说明传统评测把部分编码线索带来的收益误算成了语义理解能力。

结果揭示了两个关键事实：

第一，探针对编码方向极其敏感。在 COCOCHAOS 上，使用 H.264/35 编码时，基于像素的探针对正向编码视频的识别准确率高达 **98%**，对反向编码视频却仅有 **2%**！要知道，这两组视频的画面内容一模一样，唯一区别就是编码方向。这种敏感性在包含真实不可逆过程的 AoT-PPB 上同样存在。

第二，传统压缩视频评测确实会高估模型能力。在无损 AoT-CF 上，经过视频预训练的 V-JEPA 2 和 Qwen3-VL 探针准确率仅为 **58%** 和 **57%**。而 SSv2 和 AoT-PPB 的原始版本与正向重编码版本表现接近，恰恰说明这些常用数据集里本来就混着“正向编码更好认”的线索。

### 5.2 VoE 评估：不训练分类器，也躲不开编码器

有人可能会问：探针需要额外训练，那直接看模型预测误差的“预期违背”（VoE）方法呢？

VoE 不需要训练分类器。作者以 V-JEPA 2（ViT-L）为例，给模型输入 2 到 6 个管状体（Tubelet）作为上下文，预测接下来 2 个管状体，用预测特征与真实特征的 L1 距离作为“惊讶度”（Surprise）。每段测试视频包含 16 帧（8 个管状体），结果对上下文长度 $c \in \{2,3,4,5,6\}$ 取平均。

按照常理，真实合理的正放视频应该比倒放视频“更不令人惊讶”。但实验出现了悖论：

![图 10：V-JEPA 2 在 VoE 评估下的编码方向敏感性](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Video-and-World-Models-Should-Understand-the-Arrow-of-Time-but-Can-Secretly-Cheat-with-Compression-Artifacts-Instead/figs/aot_voe_laot_split_content_acc_vjepa2.png)

> 图解：在存在编码线索时，V-JEPA 2 对同一视频的正反向重编码版本给出了不同的惊讶度，甚至经常出现倒放视频反而“更不令人惊讶”的反转现象；一旦去掉编码线索（Lossless），无论把哪一端定义为正放，模型的区分准确率都会向 50% 的随机水平靠拢。

也就是说，即使不训练额外分类器，V-JEPA 2 的预测误差依然会被编码方向牵着走，而不是单纯反映物理规律是否合理。

## 六、消融与补充：换种探针或换个网络层，能避开伪影吗？

既然最后一层的线性探针和 VoE 都会受影响，那更复杂的注意力探针，或者网络中间层的特征，会不会更“干净”？作者在 V-JEPA 2 上做了两组消融实验。

### 6.1 注意力探针：参数量大 1700 倍，依然被编码器拿捏

此前有研究在 V-JEPA 系列上使用基于交叉注意力的探针取得了亮眼成绩。该探针用一个可学习的 Query 对所有 Token 做交叉注意力池化，再接一个小型 MLP 分类器，参数量约 **13.7M**（而本文前面的线性探针仅约 8K，相差约 1700 倍）。

结果它同样对编码方向高度敏感：

- 在 AoT-PPB 上，正向重编码准确率为 **92%**，反向重编码直接跌到 **18%**。
- 在无损 AoT-CF 上，准确率只有 **54%**，而一旦有编码信息则高达 **97%**。

### 6.2 中间层特征：某些层甚至比最后一层更敏感

作者还在 V-JEPA 2 的不同中间层提取特征训练线性探针，想看看编码信息是在哪一层混入的。

![图 11：V-JEPA 2 中间层与注意力探针对压缩伪影的敏感性](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Video-and-World-Models-Should-Understand-the-Arrow-of-Time-but-Can-Secretly-Cheat-with-Compression-Artifacts-Instead/figs/vjepa2_layers_aot_attn.png)

> 图解：左、中图显示 V-JEPA 2 的中间层表征同样含有可解码的编码信息，在 COCOCHAOS 上第 12 层的正反向编码差异比最后一层还大；右图显示拥有 13.7M 参数的注意力探针呈现出与线性探针一致的编码方向敏感性。

具体来看，在 COCOCHAOS 上，第 12 层对正向编码视频的准确率达到 **89%**，对反向编码视频仅为 **11%**，敏感性甚至超过了最后一层。而在 AoT-CF 上，无损视频的准确率从第 4 层（**61%**）到最后一层（**58%**）几乎没有提升，说明模型深层也并没有真正学到物理时间规律。

这也呼应了表征学习中的一个老教训：模型的中间层往往会保留大量低级的输入统计特征（比如块效应、模糊度），更复杂的分类头反而可能更擅长利用这些捷径。

## 七、总结与展望

这篇论文给我们的核心启示可以归纳为以下四点：

- **伪影普遍存在**：H.264、H.265、VP9 等主流编码器会让视频前半段画质系统性优于后半段，且这种痕迹在真实数据集和多种视觉模型的深度特征中均可解码。
- **评测存在捷径**：在常规压缩视频上评估时，线性探针、注意力探针和 VoE 都会受到编码方向的显著干扰，部分被归因于语义理解的 AoT 准确率其实来自压缩伪影。
- **互补基准有效**：COCOCHAOS（去时间、留编码）与 AoT-CF（去编码、留时间）从正反两面分离了编码线索与物理语义，剥离伪影后模型性能明显向随机水平回落。
- **换结构难根治**：增加探针参数量或改用中间层特征并不能消除捷径，某些中间层对编码伪影的敏感度甚至高于输出层。

当然，这项工作主要覆盖了三种帧间编码器和特定的探针与 VoE 协议；未来评估世界模型的时间理解能力时，社区有必要把“无帧间编码对照”和“双向重编码测试”纳入标准流程，并进一步探索如何让时序训练目标真正聚焦于物理因果，而非压缩算法留下的统计痕迹。

> 本文参考自 [Video and World Models Should Understand the Arrow of Time, but Can Secretly Cheat with Compression Artifacts Instead](http://arxiv.org/abs/2612.17284v1)