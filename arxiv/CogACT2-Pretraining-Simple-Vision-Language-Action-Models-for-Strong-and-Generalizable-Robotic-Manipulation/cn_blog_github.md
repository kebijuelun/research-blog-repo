# CogACT2：把静态图片变成动作监督，2.4B模型登顶操作榜

这两年 VLA（Vision-Language-Action）模型的主流方向是"堆复杂度"：加显式推理、加层级结构、加几何先验，甚至把视频生成模型改造成策略网络。这篇来自 MSRA、北大、清华等单位的工作 CogACT2 反其道而行之：模型本身刻意保持简单——一个 2.4B 参数的 VLM 加一个 Action Transformer，没有任何花哨结构——把全部精力放在**监督数据怎么造、怎么对齐**上。他们一方面整理出约 9.8K 小时的异构机器人数据并统一相机空间动作，另一方面提出 ImageAct，把静态图片里的场景几何直接合成为带语言指令的动作监督。结果相当硬：LIBERO 平均 99.4%、扰动测试集 LIBERO-Plus 94.6%、LIBERO-Pro 63.2% 全部登顶，RoboTwin 2.0 干净到随机泛化 74.0% 也领先一众 8B 级模型；真机上在 AGIBOT G1/G2 和灵巧手平台同样全面领先。这篇文章想回答的问题很直接：简单架构 + 可扩展的监督与预训练，到底能把通用机器人操作推多远？

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CogACT2-Pretraining-Simple-Vision-Language-Action-Models-for-Strong-and-Generalizable-Robotic-Manipulation/figures/main/teaser-new-new.png)

> 图解：CogACT2 的"全家福"。一个紧凑的 2.4B VLA 模型，在多个仿真操作基准和真实机器人任务上取得强性能，且预训练数据全部来自公开来源，没有任何一条为目标基准或真机评测任务量身定制。图中覆盖了不同的机器人本体（单臂、双臂、灵巧手）和多样化的任务场景。

## 背景：VLA 越来越重，简单架构还能走多远？

VLA 的核心思路是把预训练 VLM 适配到机器人控制上。早期路线（RT-2、OpenVLA、$\pi_0$、CogACT）证明了这条路走得通，之后的研究开始沿着"更复杂的模型"狂奔：有的引入显式推理链和层级规划，有的把 3D 几何作为显式先验，还有一整条 World Action Model 路线直接拿视频生成模型当策略骨干。

CogACT2 的出发点是对"bitter lesson"（苦涩的教训）的信仰：与其把领域知识砌进结构里，不如让模型从数据和算力里学。于是他们给自己定了一个约束——**架构保持极简**，然后把工程火力全部倾泻到两个被相对低估的环节上：

- **监督的对齐与扩展**：异构数据的动作空间、坐标系、质量问题；
- **预训练的有效性**：怎样让 2.4B 的小模型"吃"得下 10K 小时级的数据并泛化出去。

这个设计的聪明之处在于：简单架构意味着便宜、好训、好复现，监督做好了收益是全方位的。下面我们逐一拆解。

## 模型：一个"VLM + Action Transformer"的标准组合

模型架构一句话就能说完：RynnBrain1.1-2B 作为预训练 VLM 编码图像和语言，再接一个 Action Transformer 把 token 表征映射成动作。总参数 2.4B。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CogACT2-Pretraining-Simple-Vision-Language-Action-Models-for-Strong-and-Generalizable-Robotic-Manipulation/figures/main/model-architecture-vla-clean-2.png)

> 图解：CogACT2 架构。左侧 VLM 接收图像（主相机当前帧 + 左右腕部相机 + 主相机 1 秒前的历史帧）和语言指令；其**最后一层全部视觉-语言 token** 经投影后与动作 token、状态 token（以及可选的框 token）拼接，一起进入右侧的 Action Transformer 做全量自注意力。状态、相机内参（用 FOV 表示）和 flow-matching 时间步通过 AdaLN 条件注入每一层。

形式化地，VLM 对图像集合 $\mathcal{I}_t$ 和指令 $\ell$ 的完整末层 token 序列为：

$$
\mathbf{H}^{\mathrm{VL}} = E_\phi(\mathcal{I}_t, \ell) \in \mathbb{R}^{S \times d}
$$

一个可学习的投影 $P_\theta$ 把每个 token 映射到 Action Transformer 的宽度。这里有个值得注意的选择：**不做 pooling，不用可学习的 summary query，保留全部视觉-语言 token**。动作 token、状态 token、框 token 与投影后的 VLM token 拼接：

$$
\mathbf{Z}_\tau = \operatorname{Concat}\left[P_\theta(\mathbf{H}^{\mathrm{VL}}), \mathbf{X}^a_\tau, \mathbf{x}^s, \mathbf{X}^b\right]
$$

并且投影后的 VLM token 本身也会被 Action Transformer 的各层**更新**——它们不是一成不变的 conditioning 特征，而是参与联合注意力计算的普通 token。

### 动作生成：Flow Matching + 统一动作接口

动作生成分支采用 flow matching 的 $x_0$ 预测参数化。给定噪声动作 chunk $\mathbf{A}_\tau = (1-\tau)\mathbf{A}_0 + \tau\epsilon$，模型直接预测干净动作：

$$
\hat{\mathbf{A}}_0 = f_\theta(\mathbf{A}_\tau, \tau; \mathbf{H}^{\mathrm{VL}}, \mathbf{s}, \mathbf{m}^s, \boldsymbol{\kappa}, \mathbf{M}^a)
$$

默认动作 chunk 长度 $T=30$，推理时 10 步迭代去噪。训练时梯度会穿过投影回传到 VLM，端到端训练。

**统一动作接口**是这套设计能跨本体泛化的关键：所有动作都表示为**参考相机（通常是头部相机）坐标系下的末端执行器（EEF）位姿**，包含平移、6D 旋转和夹爪开合（或灵巧手姿态），**不包含关节角**——因为关节配置随本体差异太大。双臂夹爪动作共 20 维，双手 MANO 参数化动作共 108 维；每个动作和状态向量都配一个等长的**可用性掩码**，处理不同本体维度缺失的情况。这个"相机空间 + 掩码"的设计后面会看到，正是它让混合本体预训练成为可能。

另外模型还能通过可选的框 token 预测目标物体的 2D/3D 包围盒，作为辅助的空间 grounding 监督（推理时不启用）。

## 数据：整篇论文真正的主战场

解决了模型"长什么样"之后，下一个问题是：拿什么喂它？CogACT2 的答案是三路动作监督——机器人真机/仿真演示、ImageAct 静态图片合成监督、人类第一视角视频——全部装进同一个动作接口。

### 9.8K 小时机器人数据：先清洗，再统一

团队从 8 个公开数据集（AgiBotWorldBeta、RoboChallenge、RoboCOIN、RoboMIND 系列、InternData-A1/M1、RoboCasa365）收集了约 **9.8K 小时、250 万条** 演示，覆盖真实与仿真、单臂与双臂平台。

| 来源 | 本体 | 环境 | Episodes | 小时 |
|---|---|---|---:|---:|
| AgiBotWorldBeta | AGIBOT G1 | Real | 946,507 | 2,376 |
| RoboChallenge | ALOHA, ARX5, Franka, UR5 | Real | 12,460 | 173 |
| RoboCOIN | AgileX Cobot Magic | Real | 24,436 | 145 |
| RoboMIND | AgileX, Franka, 双臂 FR3 | Real/Sim | 6,166 | 11 |
| RoboMIND2.0 | AgileX | Real/Sim | 4,030 | 176 |
| InternData-A1 | Franka, G1, ARX Lift-2 等 | Sim | 451,089 | 3,131 |
| InternData-M1 | AgileX, Franka | Sim | 458,788 | 1,618 |
| RoboCasa365 | Franka Panda | Sim | 592,976 | 2,215 |
| **合计** | | | **2,496,452** | **9,844** |

> 表格：预训练保留的机器人演示统计。注意数据来源横跨 4 种以上真实本体和多套仿真平台，这正是后面相机标定和动作接口统一要解决的"脏数据源"问题。

数据清洗 Pipeline 非常工程化：修正错标的相机名、按亮度统计检测损坏帧、修复或删除残缺指令；运动数据上用正运动学补全缺失的状态和动作，并检测过滤四类"有害监督"——突刺式运动（速度/旋转突变）、时间戳断裂（连续间隔达 1 秒）、冗余静止段（速度阈值 + 多尺度图像差分）、以及往返复位动作（检测朝初始位置的往返位移并截断）。做 VLA 数据的同学应该知道，这类脏数据恰恰是大量公开数据集的常态，这套清洗 Pipeline 本身就是重要的开源资产。

### 相机标定：统一相机空间的前提

把所有动作统一到相机空间，前提是知道每台相机的外参——但多数公开数据集根本不给。混用相机空间和机器人空间的动作监督会掉点（消融里会量化），所以团队做了一条三阶段标定流水线：

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CogACT2-Pretraining-Simple-Vision-Language-Action-Models-for-Strong-and-Generalizable-Robotic-Manipulation/figures/main/calib_pipeline_hor.png)

> 图解：三阶段相机-机器人位姿估计流水线。初始化阶段先用 PnP 重投影目标求解粗位姿（对 EEF 可见的片段用 DINOv2 特征匹配 + CoTracker3 跟踪 EEF 原点；对夹爪出画的情况改跟踪机械臂刚体连杆上的多个特征点），再用 URDF 轮廓与 SAM3 分割掩码的 IoU 给候选打分选优。随后进入联合时空精修：用可微渲染把 URDF 投影和观测掩码做软 IoU 对齐，同时优化相机外参、双臂基座相对位姿和**关节时间偏移**（处理视频-状态不同步）。最后把可靠的标定结果聚类成"共识候选"，在同一会话内共享给未通过的片段。

PnP 初始化目标为标准重投影误差最小化：

$$
\min_{\mathbf{R},\mathbf{T}} \sum_{i} \left\| \pi_{\mathbf{K}}(\mathbf{R}\mathbf{p}_i + \mathbf{T}) - \hat{\mathbf{p}}_i \right\|_2^2
$$

精修阶段则最大化观测掩码与可微渲染掩码的软 IoU，且把相机外参、双臂基座位姿 $\mathbf{b}$、时间偏移 $\boldsymbol\delta$ 放在一起联合优化——这个"时间偏移也要标定"的细节很能体现团队对真实数据 messiness 的理解。

### ImageAct：把静态图片"变"成动作监督

这是全文最有想象力的部分。机器人演示覆盖了真实交互，但视觉多样性终究有限；而互联网上静态图片的场景、物体、视角覆盖几乎无限，只是**没有动作**。ImageAct 的思路是：图片里已有足够的场景几何（深度、相机内外参、2D/3D 框、实例掩码），那就**虚拟地**把一台机器人摆进画面，根据指令合成一条几何上合理的相机空间动作轨迹——静态图片就变成了 (图像, 指令, 初始状态, 动作目标) 的完整训练样本。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CogACT2-Pretraining-Simple-Vision-Language-Action-Models-for-Strong-and-Generalizable-Robotic-Manipulation/figures/main/img2act.png)

> 图解：ImageAct 的合成流程。(a) 场景几何先定位出 $N$ 个物体；(b) 每个物体可配 7 种任务类型——触碰盒子中心、触碰表面指定点、相对物体移动到指定位姿、按方向/幅度移动、虚拟抓取、推、旋转；(c) 再乘以 7 种机器人本体；(d) 再乘以 $M$ 个采样初始姿态。一个含 $N$ 个目标的图片最多可扩展出 $N \times 7 \times 7 \times M$ 条监督样本。每种组合渲染出一张机器人已合成进画面的图像，配上模板生成的语言指令和对应的动作目标。

图片来源和规模如下，过滤后约 **2400 万张图、7800 万个物体标注**：

| 数据集 | 图像（M）过滤前/后 | 物体（M）过滤前/后 |
|---|---|---|
| CA1M (train) | 2.05 / 1.22 | 25.00 / 3.13 |
| Objects365 | 1.63 / 0.31 | 19.86 / 0.82 |
| ScanNet++ | 3.92 / 2.80 | 511.52 / 9.61 |
| MesaTask | 23.55 / 19.56 | 159.55 / 64.42 |
| **合计** | **31.15 / 23.89** | **715.93 / 77.98** |

> 表格：ImageAct 数据源统计。过滤规则包括：剔除遮挡严重、被图像边界截断、过小或占比过大的目标；剔除花、铁丝篮这类 3D 框无法定义交互点的稀疏结构；剔除墙、地板、人这类不适合操作的对象。

训练时 ImageAct 样本是**在线生成**的：采样图片和目标 → 采样任务类型和本体 → 几何增强（裁剪、分辨率、长宽比、平面内旋转，并同步更新相机内参和物体几何）→ 采样初始状态（臂基座间距 10–110 cm、EEF 位姿加 3 cm 平移和 5° 旋转扰动、夹爪开合等）→ 生成动作轨迹与指令 → 渲染合成 + 外观增强（亮度/对比度/饱和度/色调/gamma、高斯噪声、JPEG 压缩）。

博主点评：这个设计的巧妙之处在于**指令决定了同一画面下的不同运动**——同一张图，"从左侧接近杯子"和"从右侧接近杯子"对应完全不同的轨迹。这等于用极低成本把图片的几何信息榨成了时间维度的监督，而且天然和 VLA 的动作预测目标格式完全兼容。需要注意它的定位是几何监督而非物理执行证据，所以它补充演示数据，而不是替代接触与动力学信息。

### 人类第一视角数据

第三路监督来自人类第一视角视频：手被视为末端执行器，用 MANO 模型（形状 + 关节角参数）表示，通过共享接口里的有效维度参与训练。这路数据在后面的灵巧手实验里会体现出价值。

## 实验：仿真基准全面领先

预训练配置：机器人 : ImageAct : 人类数据采样比 15:3:1，batch size 2048，150K 步，32 张 B200 训约 6 天；下游微调沿用峰值学习率（VLM $10^{-5}$，Action Transformer $10^{-4}$），8 张 B200 训 1–2 天。推理用 10 步 flow matching，单张 RTX 5090 上中位延迟**93 ms**/动作 chunk——对 2.4B 模型来说相当快了。

### LIBERO 系列：三个榜单全部第一

| 模型 | 参数量 (B) | LIBERO | LIBERO-Plus | LIBERO-Pro |
|---|---:|---:|---:|---:|
| $\pi_{0.5}$ | 3.4 | 96.9 | 84.4 | 58.6 |
| Cosmos Policy* | 2.0 | 98.5 | 82.2 | 50.5 |
| Qwen-RobotManip | 4.9 | 99.1 | 89.0 | — |
| OpenWAM-$\alpha$ | 6.2 | 99.3 | 69.2 | 56.3 |
| InternW0-$\Delta$ | 8.6 | — | 92.8 | — |
| UniWAM | 8.2 | 99.2 | 92.6 | — |
| Flex-$\pi$ | 6.3 | 98.5 | 88.6 | 50.6 |
| **CogACT2 (Ours)** | **2.4** | **99.4** | **94.6** | **63.2** |

> 表格：LIBERO 系列三榜对比（* 表示无具身预训练）。CogACT2 以 2.4B 的最小身板在三个榜单全部第一，且 LIBERO-Pro 上领先第二名 OpenWAM-$\alpha$ 近 7 个点。

拆开看三个榜单更能体会差距的来源。LIBERO 标准四套件上 CogACT2 平均 99.4%（Spatial 99.2 / Object 100.0 / Goal 99.7 / Long 98.7）；LIBERO-Plus 在相机视角、机器人初始状态、语言、光照、背景、噪声、布局七维扰动下拿到 94.6%，其中光照 99.6、背景 99.4、语言 95.5、布局 90.2 均为全场最高；LIBERO-Pro 这种"换物体外观/位置/语义/任务"的硬核泛化测试上拿到 63.2%，对比 $\pi_{0.5}$ 的 58.6、OpenWAM-$\alpha$ 的 56.3，尤其在 Position（32.7 vs 多数模型个位数）和 Task（33.5）两个维度优势明显——这两个维度考的正是"别死记硬背训练轨迹"。

### RoboTwin 2.0 与 RoboDojo

| 模型 | (B) | Cln. | Rnd. | Avg. | Cln. | Rnd. | Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|
| $\pi_{0.5}$ | 3.4 | 73.1 | 47.9 | 60.5 | 82.7 | 76.8 | 79.8 |
| Qwen-RobotManip | 4.9 | 84.7 | 69.4 | 77.1 | 93.7 | 94.0 | 93.9 |
| InternW0-$\Delta$ | 8.6 | 90.0 | 71.9 | 81.0 | — | — | — |
| OpenWAM-$\alpha$ | 6.2 | 89.4 | 48.7 | 69.0 | 93.7 | 93.5 | 93.6 |
| UniWAM | 8.2 | 75.1 | 68.3 | 71.7 | — | — | — |
| **Ours** | **2.4** | **90.4** | **74.0** | **82.2** | **95.9** | **94.8** | **95.3** |

> 表格：RoboTwin 2.0 两种训练设置下的成功率（%）。左半是只用 50 条干净演示训练的 clean-to-random 泛化设置，右半是 clean+random 混合训练设置。CogACT2 在随机场景下 74.0%，比 8.6B 的 InternW0-$\Delta$ 还高 2.1 个点。

逐任务看（50 个任务全部列出，100 episodes/任务），clean-only 训练下平均 82.2%，而加入随机化训练后冲到 95.3%；不少任务反差巨大，比如 Hanging Mug 从 41.0% 提到 65.0%，Stamp Seal 从 60.5% 提到 97.0%，Lift Pot 从 71.5% 直接到 100%。

RoboDojo 上 CogACT2 以 26.53% 的成功率超过 8.6B 的 InternW0-$\Delta$（23.91%），仅落后于 19.1B 的 VPP2（32.26%）——这是全文唯一没有拿第一的榜单，但考虑 8 倍的参数差，性价比仍然突出。

### 新基准 RoboTwin-Instr：考"听懂指令"

团队还顺手造了一个新基准 RoboTwin-Instr，设计原则很妙：**只改指令，不动场景**——同一组对比 episode 里初始 RGB 逐像素相同，靠指令要求不同的动作，专治"背轨迹"型模型。六个套件分别考动词选择、物体名词定位、属性选择、左右臂选择、叠放顺序、相对位置放置，共 23 个任务、460 个测试 episode。

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CogACT2-Pretraining-Simple-Vision-Language-Action-Models-for-Strong-and-Generalizable-Robotic-Manipulation/figures/appendix/robotwin-if/robotwin-if-tasks.png)

> 图解：RoboTwin-Instr 六个套件的示例。每个面板给出初始场景、示例指令和成功结果：(a) 同一订书机场景下按指令选择"按压"或"抬起"；(b) 三个干扰物中按名词选目标（含未见过的物体）；(c) 按颜色/贴纸/形状/大小属性切换目标与干扰物角色；(d) 按指令用左臂或右臂抬积木；(e) 按六种顺序叠放红绿蓝积木；(f) 把目标放到参考物左/右/上方。

| 模型 | (B) | Verb | Noun | Attr. | Arm | Seq. | Spat. | Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Motus | 8.2 | 92.5 | 65.0 | 52.5 | 65.0 | 6.7 | 36.7 | 53.1 |
| LingBot-VA | 5.5 | 45.0 | 75.0 | 67.5 | 92.5 | 14.2 | 43.3 | 56.3 |
| VLAct | 4.5 | 90.0 | 70.0 | 68.1 | 72.5 | 12.5 | 31.7 | 57.5 |
| **Ours** | **2.4** | **100.0** | **82.5** | 63.1 | 72.5 | 10.8 | 38.3 | **61.2** |

> 表格：RoboTwin-Instr 结果。CogACT2 平均 61.2% 领先第二名 VLAct 3.7 个点，其中动词选择满分 100、名词定位 82.5 均为全场最高。

## 真机实验：三个平台全面验证

仿真之外，团队在 AGIBOT G1（主测试平台）、AGIBOT G2（两种夹爪配置）、WUJI-1 灵巧手 + Tianji Marvin 臂上做了真机评测。所有对比模型用**完全相同**的微调数据（同视频、同指令、同语言增强）训练相同样本量后评测，并且测试时在多样的初始摆放和指令下进行，而非固定场景。

![eval-placements](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CogACT2-Pretraining-Simple-Vision-Language-Action-Models-for-Strong-and-Generalizable-Robotic-Manipulation/figures/appendix/real-robot/eval-placements/unseen_p1.jpg)

> 图解：G1 任务的多样化评测摆放示例。上图属于 Pick–Place / Pick–Pass–Place 的 Unseen 场景（微调数据中未出现的物体和桌布）。注意论文特别强调：所谓 Seen 也**不是**在域场景——单个物体虽然见过，但测试时的多物体组合、空间布局和指令从未在训练 episode 中复现过，因此 Seen 本质上考的是**组合泛化**。

G1 四个任务的分阶段与端到端成功率（%）：

| 任务 | 模型 | E2E (Seen) | E2E (Unseen) |
|---|---|---:|---:|
| Pick–Place | $\pi_{0.5}$ / StarVLA-$\pi$ / InternW0-$\Delta$ | 33.3 / 73.3 / 83.3 | 20.0 / 26.7 / 20.0 |
| Pick–Place | **Ours** | **93.3** | **60.0** |
| Pick–Pass–Place | 同上三者 | 13.3 / 60.0 / 30.0 | 0.0 / 13.3 / 26.7 |
| Pick–Pass–Place | **Ours** | **90.0** | **46.7** |
| Pour Water | 同上三者 | 13.3 / 20.0 / 60.0 | — |
| Pour Water | **Ours** | **80.0** | — |
| Pour Tea | 同上三者 | 6.7 / 33.3 / 66.7 | — |
| Pour Tea | **Ours** | **93.3** | — |

> 表格：AGIBOT G1 端到端成功率（分阶段条件成功率原文表格中亦有报告，E2E 为各阶段之积）。CogACT2 在四个任务上全部第一，其中倒茶 93.3% 遥遥领先 InternW0-$\Delta$ 的 66.7%。另外 Ours–no pretrain 一行清楚显示了预训练的价值：Unseen 场景下抓取成功率从 60.0% 提升到 86.7%，双手交接从 44.4% 提升到 61.5%。

G2 与灵巧手任务（端到端成功率 %）：

| 模型 | G2 卸衣物 | G2 工件上料 | 拧瓶盖 | 拈扑克牌 |
|---|---:|---:|---:|---:|
| $\pi_{0.5}$ | 60.9 | 73.3 | 0.0 | 0.0 |
| InternW0-$\Delta$ | 82.6 | 83.3 | 0.0 | 26.7 |
| Ours–no pretrain | 100.0 | 83.3 | 0.0 | 0.0 |
| **Ours** | **100.0** | **86.7** | **53.3** | **60.0** |

> 表格：AGIBOT G2 与 WUJI-1 灵巧手任务结果。最值得琢磨的是最后一列：没有预训练的模型在两项灵巧手任务上**完全为 0**，预训练后直接到 53.3% 和 60.0%——因为灵巧微调数据只有几小时（拧瓶盖 3.0 小时、拈牌 1.1 小时），单靠微调根本学不出多指控制，正是人类手部数据的预训练让模型"预热"了灵巧操作。

## 消融与洞察：四个真正起作用的设计

解决了"强不强"的问题，下一个自然是"为什么强"。消融部分信息量很大，逐条看：

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CogACT2-Pretraining-Simple-Vision-Language-Action-Models-for-Strong-and-Generalizable-Robotic-Manipulation/figures/main/pretrain.png)

> 图解：预训练步数与 ImageAct 消融（Clean-only 微调，不同 batch size）。横轴是预训练步数，纵轴是 RoboTwin Random（左）与 RoboTwin-Instr（右）成功率。最扎眼的事实是：预训练收益**随步数持续放大**且没有饱和迹象——150K 步相对无动作预训练，Clean-to-Random 提升**35.0**个点、RoboTwin-Instr 提升**19.1**个点，域内 Clean 也涨了 3.5 个点；而加入 ImageAct 的曲线在所有步数上都稳定高于不加的曲线。

| 变体 | RT-Clean | RT-Random | RT-Instr | RoboDojo |
|---|---:|---:|---:|---:|
| (a) 无 ImageAct | 87.9 | 61.9 | 51.7 | 13.1 |
| (a) + action | 89.0 | 63.0 | 55.2 | 14.2 |
| (a) + action + box（Ours） | **89.5** | **64.4** | **55.2** | **15.0** |
| (a) 混合动作空间 | 88.3 | 63.4 | 53.7 | 13.0 |
| (b) ImageAct 采样权重 x=3 | 88.7 | **67.1** | 54.8 | 14.6 |
| (b) x=5（Ours 默认） | **89.5** | 64.4 | **55.2** | **15.0** |
| (c) ImageAct | **89.5** | **64.4** | **55.2** | **15.0** |
| (c) VLM 协同训练 | 85.1 | 59.2 | 41.3 | 12.9 |
| (d) RynnBrain1.1-2B（Ours） | **89.5** | **64.4** | **55.2** | **15.0** |
| (d) Qwen3.5-2B | 89.2 | 61.5 | 50.7 | 11.9 |

> 表格：监督、采样与骨干消融（bs=1024、100K 步；采样比 robot:ImageAct:human = 15:x:1）。四个关键结论：(a) ImageAct 动作监督稳定增益，叠加框监督（box）进一步涨点；混合相机/机器人空间动作监督则全面掉点（RT-Random -1.0、RoboDojo -2.0）；(b) 采样权重 x=3 或 5 相当，x=8 反而变差；(c) 同样的几何标注，**直接当动作监督比转成 VQA 做 VLM 协同训练好得多**（RT-Instr 55.2 vs 41.3）；(d) RynnBrain 骨干在泛化上优于 Qwen3.5-2B。

第 (c) 条尤其值得博主多说一句：这说明几何标注的价值不在"让 VLM 学会描述框"，而在"直接教策略网络把视觉几何映射成运动"。监督的形式对齐了下游目标，数据才能被高效吸收——这是"有效监督"论点的最直接证据。

最后一个洞察关于推理时的**Classifier-Free Guidance（CFG）**：训练时随机丢弃语言/视觉输入，推理时即可引导。关键是引导哪个模态——只去掉语言的 Language CFG 在所有泛化指标上稳定提升（RoboTwin clean-to-random 从 70.7% 提到 74.0%，+3.3），而把视觉一起去掉的 V-L CFG 增益甚微。结论：加强语言引导是提升场景与任务扰动鲁棒性的有效手段。

| 引导方式 | RT-Clean | RT-Random | RT-Instr | LIBERO-Plus | LIBERO-Pro |
|---|---:|---:|---:|---:|---:|
| 无 CFG | 90.5 | 70.7 | 60.2 | 93.8 | 61.8 |
| V-L CFG | 90.9 | 70.9 | 60.2 | 94.0 | 62.1 |
| Language CFG | 90.4 | **74.0** | **61.2** | **94.6** | **63.2** |

> 表格：推理时 CFG 消融（引导强度 1.5）。Language CFG 一致优于无引导，V-L CFG 提升有限。

## 总结

- **简单架构也能打**：仅 2.4B 的 VLM + Action Transformer，LIBERO 99.4%、LIBERO-Plus 94.6%、LIBERO-Pro 63.2% 三榜登顶，RoboTwin 泛化 74.0% 超 8B 级模型。
- **ImageAct 是点睛之笔**：用场景几何把静态图片合成动作监督，与 VLM 协同训练相比 RT-Instr 高出 13.9 个点，且收益随预训练步数持续放大。
- **动作空间一致性很重要**：混合相机/机器人空间监督全面掉点，三阶段标定流水线把难标定数据也拉回了统一空间。
- **预训练的杠杆极大**：RoboTwin 泛化 +35.0 个点；真机上灵巧手任务从 0% 到 53.3%/60.0%，几乎全靠人类手部数据预训练"预热"。
- **Language CFG 是免费午餐**：推理时只做语言引导，clean-to-random 再涨 3.3 个点。

这项工作的启示在于：通往通用机器人策略的路不止"更复杂的模型"一条——可扩展的数据、对齐的监督加上有效的预训练，同样能把一个简单小巧的 VLA 推到 SOTA 级别，而它的开源模型与代码（HuggingFace / GitHub / 项目页均已放出）也让更多人有机会在这条路上继续走下去。

> 本文参考自 [CogACT2: Pretraining Simple Vision-Language-Action Models for Strong and Generalizable Robotic Manipulation](http://arxiv.org/abs/2611.37948v1)