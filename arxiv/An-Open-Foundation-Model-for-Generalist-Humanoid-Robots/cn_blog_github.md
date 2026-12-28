# GR00T N1：双系统架构与数据金字塔，训练通用人形机器人

人形机器人想走进真实世界，难点不只是硬件够不够灵巧，而是缺少一个能跨任务、跨本体泛化，又能快速学会新技能的“大脑”，而单一机型的高质量遥操作数据远远不够。NVIDIA 这篇工作给出的答案是 GR00T N1：一个开放的 Vision-Language-Action（VLA）基础模型，用 VLM 理解视觉与语言、用 Diffusion Transformer 实时生成动作，并用真人视频、仿真轨迹、神经生成视频和真机数据共同训练。最直观的结果是真机后训练：在 Fourier GR-1 上，GR00T-N1-2B 使用全量数据取得 76.8% 平均成功率，Diffusion Policy 为 46.4%；只用 10% 数据时，GR00T N1 仍有 42.6%，仅比全量数据训练的 Diffusion Policy 低 3.8 个百分点。仿真 100 条示范设置下，它的三项基准平均成功率为 45.0%，高于 Diffusion Policy 的 33.4% 和 BC-Transformer 的 26.4%。

## 为什么人形机器人难做“基础模型”

大语言模型和视觉基础模型的成功，很大程度上建立在互联网级数据之上。人形机器人却没有这样的现成数据池：真机遥操作昂贵且慢，单一硬件平台能收集到的数据量，距离训练基础模型差着数量级。

把不同机器人的数据汇总起来，也不能自动解决问题。单臂机械臂、双臂夹爪、灵巧手人形机器人的传感器、自由度、控制模式和动作维度都不一样，拼在一起更像一座座“数据孤岛”，而不是一个连贯的训练分布。

GR00T N1 的思路是同时处理模型侧和数据侧的矛盾：

- **模型侧**采用双系统组合架构：System 2 是预训练 VLM，负责看懂环境、理解指令；System 1 是基于 flow matching 的 Diffusion Transformer（DiT），负责连续、高频地输出电机动作。两者端到端联合训练。
- **数据侧**搭建“数据金字塔”：底部是大规模网络数据和人类第一人称视频，中间是仿真轨迹与视频生成模型产出的神经轨迹，顶部是真机遥操作轨迹。越往上数据越少，但与本体的绑定越深。
- **跨本体接口**为每种机器人配置独立的状态编码器、动作编码器和动作解码器，把维度各异的信号映射到共享表征空间，让一套权重服务单臂、双臂和人形机器人。

模型设计上的实时分工也很明确：在 NVIDIA L40 GPU 上，System 2 的 VLM 以 10Hz 运行，System 1 输出闭环电机动作的频率可达 120Hz。GR00T N1 开源的不只是模型权重，还包括训练数据和仿真基准，代码仓库在 [NVIDIA/Isaac-GR00T](http://github.com/NVIDIA/Isaac-GR00T)，数据可在 [Hugging Face Datasets](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim) 获取。

## 双系统架构：System 2 看任务，System 1 出动作

如果把机器人比作人，System 2 更像先看清桌面、听懂“把黄瓜放进篮子”并规划意图的部分，System 1 则像直接接管手臂肌肉、连续调整轨迹的运动控制部分。GR00T N1 没有把两者做成割裂的流水线，而是让动作模块直接 attend 到 VLM 的中间特征，一起反向传播优化。

![GR00T N1 模型概览](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/groot_inference_yuke_v2.png)

> 图解：输入图像观测和语言指令后，模型先将它们转成 token 序列送入 VLM backbone。VLM 输出的视觉语言特征，与机器人本体状态编码、带噪动作编码一起进入 Diffusion Transformer，最终由动作解码器还原成一段电机动作序列。

### 整体规模与推理开销

公开的 GR00T-N1-2B 总共有 22 亿（2.2B）参数，其中 VLM 部分为 13.4 亿（1.34B）参数。在 L40 GPU 上使用 bf16 精度时，采样一个包含 16 个动作的 chunk 需要 63.9ms。

这里要注意两个时间尺度的配合：63.9ms 是生成一整段动作块的推理耗时，而 120Hz 是闭环动作控制层面的输出频率。通过一次预测多步动作（action chunking），模型不必每毫秒都重新跑完整网络，动作也更连贯。

### System 2：不是最后一层 VLM 特征最好

GR00T N1 选用 NVIDIA Eagle-2 作为视觉语言骨干。Eagle-2 由 SmolLM2 语言模型和 SigLIP-2 图像编码器微调而来，本身已经在互联网规模数据上对齐了视觉与语言能力。

图像处理链路很具体：

1. 输入图像缩放到 $224 \times 224$ 分辨率；
2. 经过 pixel shuffle 后，每帧图像得到 64 个图像 token embedding；
3. 图像 token 与任务文本按 VLM 预训练时的 chat 格式拼接，送入 Eagle-2 的 LLM；
4. 从 LLM 中间层提取形状为 $\text{batch size} \times \text{sequence length} \times \text{hidden dimension}$ 的视觉语言特征 $\phi_t$。

论文专门提到一个反直觉但实用的发现：使用 LLM **中间层**而不是最后一层的表征，推理更快，下游策略成功率也更高。对 GR00T-N1-2B，作者取的是第 12 层的输出。一个可能的理解是，过深的 LLM 表征更偏向语言建模目标，中间层反而保留了更直接的视觉空间信息——这也是模块化解耦设计带来的红利。

### System 1：跨本体编码 + 交替注意力的 DiT

不同机器人的状态向量 $q_t$ 和动作向量维度不同，GR00T N1 用每个本体专属的 MLP 把它们投影到 DiT 的共享嵌入维度。动作侧沿用 action chunking，在时刻 $t$ 预测长度为 $H$ 的动作块：

$$
A_t = [a_t, a_{t+1}, \ldots, a_{t+H-1}]
$$

实现中取 $H = 16$。Action Encoder 的 MLP 还会同时编码扩散时间步 $\tau$ 和加噪动作向量，这一点与 $\pi_0$ 类似。

DiT 内部采用自适应 LayerNorm 注入去噪步条件，并交替堆叠 self-attention 与 cross-attention block，结构上接近 Flamingo 和 VIMA：

- self-attention 在加噪动作 token $A_t^{\tau}$ 和状态 embedding $q_t$ 上建模动作序列内部关系；
- cross-attention 让动作 token 查询 VLM 输出的视觉语言 token $\phi_t$，把当前看到的物体、位置和语言目标注入动作生成；
- 最后一个 DiT block 后，用本体专属 Action Decoder（另一个 MLP）从最后的 $H$ 个 token 解码出动作。

![GR00T N1 网络架构](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/groot_model_v6.png)

> 图解：从上到下看，视觉观测与语言指令先经过 Eagle-2 提取特征；下方不同形态的本体（单臂、双臂到带灵巧手的人形）拥有各自的状态/动作编码器和解码器。中间 DiT blocks 在状态与动作 token 上做 self-attention，再通过 cross-attention 读取视觉语言 token，因此 VLM 与动作模型可以采用不同架构灵活替换。

这个设计相比 $\pi_0$ 的 mixture-of-experts 桥接方式更轻耦合：GR00T N1 只用标准 cross-attention 连接 VLM 和 DiT，VLM 与动作生成器的具体结构都不必绑死。本体专属编解码器则与 Octo 的思路相近，区别在于这里 VLM 本身也参与微调，而不是冻结特征提取器。

### Flow Matching：4 步去噪生成 16 个动作

训练时，给定真实动作块 $A_t$、flow-matching 时间步 $\tau \in [0, 1]$ 和噪声 $\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，加噪动作定义为：

$$
A_t^{\tau} = \tau A_t + (1 - \tau)\epsilon
$$

模型 $V_\theta(\phi_t, A_t^{\tau}, q_t)$ 要学习的是从噪声指向真实动作的去噪向量场 $\epsilon - A_t$，损失函数为：

$$
\mathcal{L}_{\text{fm}}(\theta) = \mathbb{E}_{\tau}\left[\left\|V_\theta(\phi_t, A_t^{\tau}, q_t) - (\epsilon - A_t)\right\|^2\right]
$$

时间步采样分布使用 $p(\tau) = \text{Beta}\left(\frac{s-\tau}{s}; 1.5, 1\right)$，其中 $s = 0.999$。推理时先从标准正态分布采样 $A_t^0$，再用 forward Euler 积分迭代 $K$ 步：

$$
A_t^{\tau + 1/K} = A_t^{\tau} + \frac{1}{K} V_\theta(\phi_t, A_t^{\tau}, q_t)
$$

实验发现 $K = 4$ 步去噪就能在各种本体上取得很好的效果。步数少，直接降低了实时控制时的生成延迟。

### 跨本体动作对齐与辅助检测损失

仅仅有各自独立的 MLP 还不够，底层物理量的表达习惯也必须统一。附录给出了一套“尽力而为”的标准化规则：

- 状态中的末端执行器旋转统一转为 6D rotation representation，避免欧拉角的奇异点和跳变；
- 动作中的末端旋转统一用 axis-angle（轴角）表示，参数化更紧凑平滑；
- 关节状态、关节动作、末端位置与末端旋转动作都使用 min-max 归一化；
- 向量排列顺序固定为末端旋转、末端位置、夹爪闭合度，多臂时从左臂到右臂排列。

另外，为了补强空间定位能力，训练时加了一个辅助目标检测损失。作者用 OWL-v2 检测器给轨迹中每一帧的指令目标物体标注 bounding box，取归一化中心坐标 $x_{gt}$，在视觉语言 token 后接线性层预测 $x_{pred}$：

$$
L_{\text{det}} = \left\|\mathbf{x}_{pred} - \mathbf{x}_{gt}\right\|^2, \qquad L = L_{\text{fm}} + L_{\text{det}}
$$

这一改动成本很低：它不改动动作生成主路径，只是逼视觉语言表征在生成动作之外，明确回答“目标物体在图像哪个位置”，对空间对齐是有益的监督信号。

## 数据金字塔：把没有动作标签的数据也用起来

解决了模型结构之后，真正的瓶颈是数据。GR00T N1 没有把数据来源简单混在一起，而是按数据规模和本体特异性排成三层金字塔。

![GR00T N1 数据金字塔](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/data_pyramid.png)

> 图解：金字塔从底部到顶部数据量递减、本体特异性递增。底部是网络数据与海量人类第一人称视频，提供视觉与行为先验；中部是仿真轨迹和神经生成轨迹，扩大动作相关经验；顶部是特定真机平台上的遥操作数据，把模型锚定到真实执行。

### 真人视频与神经视频没有动作标签怎么办？

人类第一人称视频里有丰富的抓握、工具使用、烹饪和装配行为，但没有机器人关节动作；视频生成模型产出的轨迹同样只有像素。GR00T N1 用两种办法给它们补上“动作监督”。

第一种是 Latent Actions（LAPA 式潜动作）。作者训练一个 VQ-VAE：编码器输入当前帧 $x_t$ 和未来帧 $x_{t+H}$，输出潜动作 $z_t$；解码器根据 $x_t$ 和 $z_t$ 重建 $x_{t+H}$。编码器连续输出会被量化到最近的 codebook 向量，完成离散动作码本学习。

预训练时有个关键细节：作者并不直接使用量化后的离散码，而是取编码器的连续 pre-quantized embedding 作为潜动作标签，沿用同一个 flow-matching loss 训练策略，只把“LAPA”当成一种独立的虚拟本体来处理。这样不同视频来源可以共享一个学到的潜动作空间。

![跨本体潜动作检索](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/latent_action.png)

> 图解：作者用学到的潜动作 embedding 在 8 种不同本体（包含多种机器人与人类手部）之间检索相似运动。左列对应“右臂/右手向左移动”，右列对应“右臂/右手向右移动”。即使外观和执行器完全不同，同一潜动作仍能对应相近的运动方向，说明码本抓住了跨本体的运动共性。

第二种是 Inverse Dynamics Model（IDM，逆动力学模型）。它输入轨迹中的当前帧和未来帧两张图，直接预测两帧之间的 action chunk。架构上复用 System 1 的 Diffusion Transformer 模块和 SigLIP-2 视觉 embedding，用 flow-matching 目标训练。

初步实验里，给 IDM 再加本体状态或更多图像帧，并没有明显提升验证集动作预测效果，所以最终保持“双图像输入”的简洁形式。IDM 按本体分别训练 30K 或 60K 步，然后给神经轨迹逐帧打上伪动作标签。预训练时，真实机器人数据同时用真值动作和潜动作训练；神经轨迹则同时使用潜动作和 IDM 伪动作。

### 顶层：真机遥操作数据

真机数据的核心来源是作者内部采集的 GR-1 人形机器人预训练数据集，覆盖广泛的桌面操作任务：

- 遥操作频率为 20Hz，用 VIVE Ultimate Tracker 追踪操作者手腕位姿，Xsens Metagloves 捕捉手指运动，也测试过 Apple Vision Pro 和 Leap Motion；
- 人手运动通过逆运动学（IK）重定向为机器人动作，同时记录头部相机图像、本体低维状态和动作；
- 标注分两层：细粒度标注描述抓取、移动、放置等原子动作，粗粒度标注把一串原子动作聚合成高层任务描述，让模型同时学精细控制和任务语义。

外部真机数据还包括两类：

- Open X-Embodiment（OXE）中的 RT-1、Bridge-v2、Language Table、DROID、MUTEX、RoboSet 和 Plex，覆盖多种机械臂、视角、任务和语言条件控制；
- AgiBot-Alpha，启动训练时使用了当时公开的 14 万条轨迹（来自 100 台机器人采集的大规模数据集），包含精细操作、工具使用和多机协作。

![遥操作采集设备](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/groot-teleop.png)

> 图解：遥操作基础设施支持多种设备采集 6-DoF 手腕位姿和手部骨架信息，再经过重定向转成机器人动作，在真实环境或仿真环境中执行。统一的多设备采集链路让团队可以按成本和场景选择硬件，而不必绑定单一遥操作方案。

### 中层之一：仿真轨迹，11 小时造出 6500 小时示范

仿真数据主要基于 RoboCasa 框架，任务模式是“把 A 从 B 挪到 C”：A 是物体，B 和 C 是盘子、篮子、餐垫、架子等源位置和目标容器。预训练任务覆盖 54 种源容器与目标容器的独特组合，物体和容器随机摆放，并加入干扰物体与干扰容器，迫使模型真正看语言指令，而不是死记固定位置。

生成管线用的是 DexMimicGen，流程可以理解为“把示范拆成乐高块再重组”：

1. 先用 Leap Motion 采集几十条源示范，追踪 6-DoF 手腕和手指姿态，通过基于 mink 的全身 IK 控制器下发给机器人；
2. 把长轨迹按单物体子任务切成 object-centric 片段；
3. 根据新场景中的物体位置对齐并变换片段，保持末端执行器与物体之间的相对位姿；
4. 在当前状态与变换后片段之间插值，保证运动平滑衔接；
5. 在仿真中完整回放并逐步验证，只保留最终任务成功的轨迹。

在预训练中，每个（源容器，目标容器）组合生成 10,000 条新示范，54 个组合共 540,000 条。算上预训练和后训练数据集，DexMimicGen 一共生成了 780,000 条仿真轨迹，相当于 6,500 小时（连续九个月）的人类示范，而生成过程只花了 11 小时。

### 中层之二：神经轨迹，把 88 小时真机数据放大到 827 小时

仿真扩容便宜，但液体倾倒、可动物体接触等场景很难精确模拟，也存在 sim-to-real gap。GR00T N1 因此引入视频生成模型来生产 neural trajectories（神经轨迹）。

具体做法是用自采的 88 小时真机遥操作数据微调开源 image-to-video 模型，正文以 WAN2.1-I2V-14B 为例，在微调时使用 LoRA，把轨迹统一降采样到 81 帧、480P 分辨率，在包含 3,000 条带语言标注样本的数据集上训练 100 个 epoch。

生成阶段不是简单复制原动作，而是给已有初始帧配新的语言指令，生成真实世界里未必遥操作过的“反事实场景”：

- 先用商用多模态 LLM 识别初始帧中的物体，组合出大量“把物体 X 从位置 A 拿起放到位置 B”的候选指令，并要求只保留物理上可行的组合；
- 在 3,000 条样本微调后生成约 827 小时视频，相对原始 88 小时遥操作数据放大约 10 倍，总量约 30 万条神经轨迹；
- 生成成本相当高：在 L40 GPU 上生成 1 秒视频需要 2 分钟，总共消耗约 105,000 L40 GPU 小时——用 3,600 张 L40 并行大约跑 1.5 天。

生成完还要做质量把关。作者从每条生成视频抽取 8 帧交给商用多模态 LLM 当裁判，筛掉没有严格遵循语言指令的视频；未通过筛选的视频会被重新配 caption，重标流程使用降采样到 16 帧、256P 的视频。

![神经生成轨迹示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/dreams_0318.png)

> 图解：红框标出作为条件的初始帧。前三行用同一个初始画面配不同提示词，改变移动方向或放置目标；随后两行在同一初始帧下更换被抓取物体；倒数第二行展示把网杯里的内容物倒进垃圾桶——这类散粒倾倒很难用物理仿真稳定生成；最后一行甚至以仿真画面为初始帧生成轨迹。它说明神经轨迹既能做预训练扩充，也能做下游后训练增强。

附录进一步展示了神经轨迹的四种扩展玩法：

![更多神经生成轨迹](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/appendix_dream.png)

> 图解：第一组（前 3 行）把多个相机视角拼成四宫格视频一起训练，实现多视角神经轨迹生成；第二组（随后 2 行）把上一段视频的末帧当下一段的首帧，连续生成原子任务组合的长程过程；第三组（再后 2 行）展示可铰接物体与液体等难仿真场景；最后一行从图像修复（inpainting）得到的新初始帧出发，无需真人重新布置并拍摄新场景就能扩展多样性。作者也说明，多轮长程生成和液体/铰接物体目前主要展示生成能力，下游定量收益留作后续工作。

### 底层：7 个人类第一人称视频数据集

人类视频虽然没有人形机器人的关节标签，却包含大量自然的手-物交互、物体可供性（affordance）和任务语义。预训练一共用了 7 个公开数据集：

![人类第一人称视频样本](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/human_video.png)

> 图解：图中给出 7 个人类视频数据集的代表画面及对应语言标注。覆盖第一人称日常活动、第三人称补充视角、分步装配、厨房操作、带手部/物体位姿标注的交互、AR 协作辅助以及精细操作，为底层提供广谱的人类行为先验。

具体包括：

- Ego4D：大规模第一人称日常活动记录；
- Ego-Exo4D：在第一人称之外补充第三人称（exocentric）视角；
- Assembly-101：复杂物体分步骤装配视频；
- EPIC-KITCHENS：第一人称烹饪活动；
- HOI4D：带逐帧分割、手与物体位姿、动作标注的人-物交互；
- HoloAssist：增强现实环境中的协作与辅助任务；
- RH20T-Human：强调自然手-物交互的精细操作记录。

### 预训练数据全貌与格式工程

论文附录给出了完整预训练语料统计，总量达到 592.9M 帧、8,375.7 小时：

| 数据集 | 帧数 | 时长（小时） | FPS | 相机视角 | 类别 |
| --- | --- | --- | --- | --- | --- |
| GR-1 Teleop Pre-Training | 6.4M | 88.4 | 20 | 第一人称 | 真机 |
| DROID (OXE) | 23.1M | 428.3 | 15 | 左、右、腕部 | 真机 |
| RT-1 (OXE) | 3.7M | 338.4 | 3 | 第一人称 | 真机 |
| Language Table (OXE) | 7.0M | 195.7 | 10 | 正面 | 真机 |
| Bridge-v2 (OXE) | 2.0M | 111.1 | 5 | 肩部、左、右、腕部 | 真机 |
| MUTEX (OXE) | 362K | 5.0 | 20 | 腕部 | 真机 |
| Plex (OXE) | 77K | 1.1 | 20 | 腕部 | 真机 |
| RoboSet (OXE) | 1.4M | 78.9 | 5 | 左、右、腕部 | 真机 |
| Agibot-Alpha | 213.8M | 1,979.4 | 30 | 第一人称、左、右 | 真机 |
| RH20T-Robot | 4.5M | 62.5 | 20 | 腕部 | 真机 |
| Ego4D | 154.4M | 2,144.7 | 20 | 第一人称 | 人类 |
| Ego-Exo4D | 8.9M | 123.0 | 30 | 第一人称 | 人类 |
| Assembly-101 | 1.4M | 19.3 | 20 | 第一人称 | 人类 |
| HOI4D | 892K | 12.4 | 20 | 第一人称 | 人类 |
| HoloAssist | 12.2M | 169.6 | 20 | 第一人称 | 人类 |
| RH20T-Human | 1.2M | 16.3 | 20 | 第一人称 | 人类 |
| EPIC-KITCHENS | 2.3M | 31.7 | 20 | 第一人称 | 人类 |
| GR-1 Simulation Pre-Training | 125.5M | 1,742.6 | 20 | 第一人称 | 仿真 |
| GR-1 Neural Videos | 23.8M | 827.3 | 8 | 第一人称 | 神经生成 |
| **合计（按来源）** | 真机 262.3M / 人类 181.3M / 仿真 125.5M / 神经 23.8M | 3,288.8 / 2,517.0 / 1,742.6 / 827.3 | -- | -- | 总计 592.9M 帧、8,375.7 小时 |

不同数据源如何转化为三类增强监督，论文用一张矩阵总结得很清楚：

| 数据来源 | Latent Actions | Neural Trajectories | Simulation Trajectories |
| --- | --- | --- | --- |
| 真实机器人数据集 | 支持 | 支持 | 支持 |
| 仿真机器人数据集 | 支持 | 支持 | 不适用（本身即仿真） |
| 人类视频数据集 | 支持 | 未采用 | 不适用 |

数据格式上，训练语料基于 Hugging Face 的 LeRobot 格式扩展：状态和动作等表格数据存 Parquet，视觉观测编码为 MP4（或 PNG 序列），episode 索引、统计信息等元数据存 JSON。每条轨迹按 episode 组织，每帧同步保存 observation（如 `observation.images.*` 和 `observation.state`）与 action。

为了跨本体训练，作者在标准 LeRobot 之上加了四项约束：

1. 在 `meta` 目录提供 `modality.json`，显式声明状态与动作向量的维度含义；
2. 不再把状态和动作当成不可分的整体向量，而是拆成末端位置、姿态、夹爪状态等语义字段，各自附带数据类型、取值范围和变换规则；
3. 支持同一数据集挂多种标注（任务描述、有效性标志、成功指示等），沿用 Parquet 存索引、独立 JSON 存内容的约定；
4. 显式声明旋转表示（四元数、欧拉角或轴角），让训练前归一化和旋转增广不会用错公式。

这个格式设计很务实：既保留与 LeRobot 生态和 Hugging Face 工具链的向后兼容，又把“某一段维度到底是轴角还是四元数”这类最容易踩坑的信息写进了元数据。

## 训练策略、超参数与工程开销

预训练阶段，模型在混合的三层数据上共同训练：人类视频用潜动作当 flow-matching 目标；GR-1、OXE 等机器人数据同时使用真值动作和潜动作；神经轨迹结合潜动作与真实数据训练出的 IDM 伪动作。不同来源通过混合采样进入同一训练 batch，动作目标的差异则由“本体专属编码器 + 把潜动作视作 LAPA 本体”来隔离。

后训练（post-training）阶段改为针对单一目标本体微调。两阶段都冻结文本/语言部分：tokenizer 保持冻结，视觉编码器和 DiT 都不冻结，其余模块正常更新。后训练面对数据有限的情况，把 batch size 调小以防过拟合。

| 超参数 | 预训练取值 | 后训练取值 |
| --- | --- | --- |
| Learning rate | $10^{-4}$ | 同左 |
| Optimizer | AdamW | 同左 |
| Adam $\beta_1$ / $\beta_2$ | 0.95 / 0.999 | 同左 |
| Adam $\epsilon$ | $10^{-8}$ | 同左 |
| Weight decay | $10^{-5}$ | 同左 |
| LR scheduler | cosine | 同左 |
| Warmup ratio | 0.05 | 同左 |
| Batch size | 16,384 | 128 或 1024 |
| Gradient steps | 200,000 | 20,000–60,000 |
| 视觉编码器 | 不冻结（unfrozen） | 不冻结 |
| 文本 tokenizer | 冻结（frozen） | 冻结 |
| DiT | 不冻结（unfrozen） | 不冻结 |

训练集群由 NVIDIA OSMO 管理，节点配备 H100 GPU，通过 NVIDIA Quantum-2 InfiniBand 组成 fat-tree 拓扑互联；容错多节点训练和数据摄入建立在 Ray 之上的自定义库实现。单个模型最多用 1,024 张 GPU，GR00T-N1-2B 预训练大约消耗 50,000 H100 GPU 小时。

论文还测试了单张 A6000 GPU 上的受限算力微调：只调适配层（状态和动作编码器 + 动作解码器）与 DiT 时，batch size 最多可到 200；如果连视觉编码器一起调，batch size 上限降到 16。对想复现后训练的团队来说，这个信息比单纯报预训练规模更有参考价值。

后训练神经轨迹增强还有一套严格的“低数据设定”约束：仿真任务的视频生成模型只在人工采集的下游轨迹上微调；真机任务只用真机后训练数据的 10% 微调视频模型，IDM 也只在这 10% 低数据上训练，避免悄悄借用了全量标注。下游多视角任务把多个子图拼成网格训练视频模型；初始帧来自随机初始化环境或人工随机摆放物体后的真实首帧，img2img 扩初始帧只做了示例展示。训练策略时，真实轨迹与神经轨迹按 1:1 比例共同采样。

## 实验验证：仿真看泛化，真机看数据效率

### 三个仿真基准与四类真机任务

仿真部分选了三个互补基准，覆盖从单臂夹爪到双臂灵巧手的不同本体：

![仿真任务示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/fig_task_v6.png)

> 图解：上排是 RoboCasa 厨房任务，中排是 DexMimicGen 跨本体任务，下排是作者自建的 GR-1 桌面操作任务，图中给出 Omniverse 渲染画面。三者在机器人形态、手部自由度、物体多样性和是否依赖语言区分干扰物等方面逐步加码。

1. **RoboCasa Kitchen（24 个原子任务）**：单臂 Franka Emika Panda，包含抓取放置、开关门/抽屉、按按钮、拧水龙头等基础技能。每个任务用公开的 3,000 条 MimicGen 示范数据集；输入左、右、腕部三视角 RGB 图像，状态包含末端与基座位姿和夹爪状态，动作是相对末端位姿与夹爪状态。
2. **DexMimicGen Cross-Embodiment Suite（9 个任务）**：9 个强调双臂协同的灵巧操作任务，横跨三种本体——带平行夹爪的双臂 Panda（穿线、三件套组装、搬运）、带灵巧手的双臂 Panda（箱子清理、抽屉清理、抬托盘）、带灵巧手的 GR-1（倾倒、冲咖啡、易拉罐分拣）。每个任务用 DexMimicGen 生成 1,000 条示范，测试对新物体摆放的泛化。
3. **GR-1 Tabletop（24 个任务）**：作为真机桌面任务的数字孪生，用带 Fourier 灵巧手的 GR-1，观测只有头部第一人称 RGB 图像。24 个任务由 18 个“从源容器到目标容器”的重排任务（源-目标容器组合在预训练中没见过）和 6 个把物体放入柜子、抽屉、微波炉等铰接容器并关闭的任务组成，同样大多带干扰物，每个任务生成 1,000 条示范。

真机实验在 Fourier GR-1 人形机器人上进行，除预训练直接评测外，后训练基准分四类共 13 个任务：

![真机任务示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/real_gr1_task_figure.png)

> 图解：所有画面来自 GR00T-N1-2B 及其后训练模型的实际 rollout。上半部分是预训练直接评测（左右手交接、新物体放入未见容器）；下半部分依次对应四类后训练任务：物体到容器的抓放、可铰接家具操作、工业零件/工具操作，以及两台机器人之间的协作传递与倾倒。

- **Pick-and-Place（5 个任务）**：在托盘、盘子、砧板、篮子、餐垫、碗、锅等常见容器间转移物体，分别测试见过和未见过的物体。
- **Articulated（3 个任务）**：打开或操作木质箱子、深色柜子、白色抽屉，把物体放入并关上，考察受限空间内的精确运动控制。
- **Industrial（3 个任务）**：Machinery Packing（把机械零件和工具放进黄色箱子）、Mesh Cup Pouring（把装螺丝螺母的网杯内容物倒进塑料箱）、Cylinder Handover（圆柱体左右手交接后放入黄箱）。
- **Coordination（2 个多智能体任务）**：两台机器人配合——第一台把圆柱放进网杯并递给另一台；第二台把圆柱放进一个黄箱，再把网杯剩余内容物倒进另一个黄箱。

后训练示范由人类操作员按任务复杂度采集 15 分钟到 3 小时，并过滤低质量轨迹。实验拿 GR00T N1 与两个从头训练的经典模仿学习基线比较：

- **BC-Transformer**：RoboMimic 中的 Transformer 行为克隆策略，用 Gaussian Mixture Model（GMM）建模动作分布，输入 10 帧观测、预测接下来 10 个动作；
- **Diffusion Policy**：基于 U-Net 的去噪扩散策略，单帧观测输入、一次推理生成 16 步动作。

评测协议上，后训练默认全局 batch size 1024、训练 60K 步（DexMimicGen 套件因每个本体任务少、数据量小，GR00T-N1-2B 用 batch size 128）。仿真每个任务跑 100 次 trial，每 500 步保存一次 checkpoint，取最后 5 个 checkpoint 的最高平均分（沿用 RoboCasa 协议）。真机每个任务测 10 次并采用分阶段部分得分（partial scoring）平均；Machinery Packing 特殊处理——限时 30 秒统计 5 个零件/工具放入箱子的比例，因时间限制只测 5 次。低数据实验统一抽取各任务全量数据的 10%。

### 预训练零样本：没见过交接示范，也会换手

作者先在真实 GR-1 上直接测试预训练 checkpoint（不做该任务的后训练），设计了两个场景：

- 指令要求把物体放到底层架子，但故意把物体放在左手左侧，机器人必须先用左手抓、递给右手，再放上架子。GR00T-N1-2B 在 5 个物体、每个 3 次共 15 次测试中得到 11.5/15，即 **76.6%** 得分率；
- 指令要求把新物体放进未见过的目标容器，同样 15 次测试得到 11/15，即 **73.3%** 得分率。

这里的 11.5 里有小数，是因为计分规则把“正确抓住物体但没能放进容器”记作 0.5 分。也就是说，76.6% 是包含部分得分的平均得分率，不全是完整任务完成率。

更有意思的是附录里的定性对比：当作者对预训练模型下达“把红苹果捡起来放进篮子”的指令，并进一步把苹果放到两只手的左侧时，预训练模型虽然动作有些生硬（jerkier），仍会用左手抓苹果、换手到右手再放进篮子——这种双手交接在它预训练里也很少见。相反，只用单手右侧操作数据后训练过的 checkpoint 在这个场景失败了，因为后训练数据里全是右手动作、没有任何换手，微调把预训练学到的双手策略覆盖掉了。

![预训练模型双手交接示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/gr1-pretraining-qualitative-examples.png)

> 图解：红苹果被刻意放在双手左侧，这一布局并未在后训练数据中出现。预训练模型通过“左手抓握—双手交接—右手放入篮子”完成任务，说明大规模预训练确实保留了可泛化的行为先验；代价是动作平滑度还不如专门微调后的策略。

### 仿真后训练：100 条示范下平均 45.0%

主表对比每个任务 100 条示范的后训练结果：

| 模型 | RoboCasa | DexMG | GR-1 | Average |
| --- | --- | --- | --- | --- |
| BC-Transformer | 26.3% | 53.9% | 16.1% | 26.4% |
| Diffusion Policy | 25.6% | 56.1% | 32.7% | 33.4% |
| GR00T-N1-2B | **32.1%** | **66.5%** | **50.0%** | **45.0%** |

在 100 条示范下，GR00T N1 相对 Diffusion Policy 在 RoboCasa 高 6.5 个百分点、DexMG 高 10.4 个百分点、GR-1 高 17.3 个百分点，三项平均高 11.6 个百分点。人形灵巧手任务上的领先幅度尤其大，符合预训练中大量人形与双手操作经验的预期。

作者也测试了每个任务 30、100、300 条示范三档数据量。附录逐任务大表的平均值汇总如下（单位：%）：

| 基准 | 方法 | 30 demos | 100 demos | 300 demos |
| --- | --- | --- | --- | --- |
| RoboCasa（24 任务） | Diffusion Policy | 14.7 | 25.6 | 43.2 |
| RoboCasa（24 任务） | GR00T-N1-2B | **17.4** | **32.1** | **49.6** |
| DexMG（9 任务） | Diffusion Policy | 23.7 | 46.9 | 68.4 |
| DexMG（9 任务） | GR00T-N1-2B | **29.6** | **58.5** | **74.2** |
| GR-1（24 任务） | Diffusion Policy | 21.3 | 32.7 | 40.4 |
| GR-1（24 任务） | GR00T-N1-2B | **43.2** | **50.0** | **49.3** |

> 注：这里严格保留原文两处表格的报告值。主表在 DexMG 100 demos 一栏报告的是 56.1% 与 66.5%，而附录逐任务表的汇总行写的是 46.9% 与 58.5%，两处数字并不一致；解读 DexMG 优势时需要注意这一原文口径差异。另外，逐任务表里有少数单项不单调（例如 GR-1 的 N1 平均分在 100 到 300 demos 间从 50.0 到 49.3），作者也指出当微调数据非常大时，预训练带来的优势自然会减弱。

![不同示范数量下的仿真成功率](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/sim_posttraining.png)

> 图解：横轴对应每个任务的示范数量（30、100、300），纵轴为仿真操作策略的平均成功率。GR00T N1 在三档数据量下整体都高于 Diffusion Policy，低数据档位拉开差距更明显，体现了跨本体预训练带来的样本效率。

定性上，以 RoboCasa 的“Turn Sink Spout”（转动水槽龙头出水嘴）为例，100 条示范时 Diffusion Policy 成功率只有 11.8%，GR00T N1 达到 42.2%。作者观察到基线经常误解任务语义方向，例如要求向右转，基线却往左尝试，而 GR00T N1 更听语言指令。

### 真机后训练：10% 数据逼近基线全量数据

真机结果最能说明预训练的价值。下面保留主表的四类任务平均成功率：

| 模型与数据量 | Pick-and-Place | Articulated | Industrial | Coordination | Average |
| --- | --- | --- | --- | --- | --- |
| Diffusion Policy（10% Data） | 3.0% | 14.3% | 6.7% | 27.5% | 10.2% |
| Diffusion Policy（Full Data） | 36.0% | 38.6% | 61.0% | 62.5% | 46.4% |
| GR00T-N1-2B（10% Data） | 35.0% | 62.0% | 31.0% | 50.0% | 42.6% |
| GR00T-N1-2B（Full Data） | **82.0%** | **70.9%** | **70.0%** | **82.5%** | **76.8%** |

几个关键对比值得拆开看：

- 同样只用 10% 数据，GR00T N1 的 42.6% 比 Diffusion Policy 的 10.2% 高出 32.4 个百分点；
- 同样用全量数据，GR00T N1 的 76.8% 比 Diffusion Policy 的 46.4% 高出 30.4 个百分点；
- GR00T N1 只用 10% 数据时的 42.6%，已经非常接近 Diffusion Policy 全量数据的 46.4%，差距仅 3.8 个百分点；
- 在 Articulated 类别上，GR00T N1 只用 10% 数据（62.0%）就已经超过 Diffusion Policy 的全量数据（38.6%），说明它对“开抽屉—放入—关上”这类多阶段接触任务的空间理解迁移得特别好。

附录的逐任务表还揭示了低数据下更细的现象（表中数值为成功率 %）：

| 类别 / 任务 | DP 10% | DP Full | GR00T N1 10% | GR00T N1 Full |
| --- | --- | --- | --- | --- |
| 抓放-见过物体平均 | 2.0 | 42.0 | 36.0 | 92.0 |
| Tray to Plate | 0.0 | 20.0 | 40.0 | 100.0 |
| Cutting Board to Basket | 0.0 | 30.0 | 10.0 | 100.0 |
| Cutting Board to Pan | 0.0 | 60.0 | 60.0 | 80.0 |
| Plate to Bowl | 0.0 | 40.0 | 30.0 | 100.0 |
| Placemat to Basket | 10.0 | 60.0 | 40.0 | 80.0 |
| 抓放-未见物体平均 | 4.0 | 30.0 | 34.0 | 72.0 |
| Tray to Plate（未见） | 0.0 | 20.0 | 30.0 | 80.0 |
| Cutting Board to Basket（未见） | 10.0 | 20.0 | 60.0 | 60.0 |
| Cutting Board to Pan（未见） | 0.0 | 40.0 | 40.0 | 80.0 |
| Plate to Bowl（未见） | 0.0 | 20.0 | 10.0 | 40.0 |
| Placemat to Basket（未见） | 10.0 | 50.0 | 30.0 | 100.0 |
| White Drawer | 6.6 | 36.4 | 26.4 | 79.9 |
| Dark Cabinet | 0.0 | 46.2 | 86.6 | 69.7 |
| Wooden Chest | 36.4 | 33.2 | 72.9 | 63.2 |
| Machinery Packing | 20.0 | 44.0 | 8.0 | 56.0 |
| Mesh Cup Pouring | 0.0 | 62.5 | 65.0 | 67.5 |
| Cylinder Handover | 0.0 | 76.5 | 20.0 | 86.6 |
| Coordination Part 1 | 45.0 | 65.0 | 70.0 | 80.0 |
| Coordination Part 2 | 10.0 | 60.0 | 30.0 | 85.0 |

可以看到并非每个单项都随数据量严格单调上升，例如 Dark Cabinet 的 10% 数据得分（86.6%）高于全量数据（69.7%），Wooden Chest 也有类似现象；但整体类别均值和总平均都非常稳定。对未见物体的抓放，全量 GR00T N1 达到 72.0%，而全量 Diffusion Policy 只有 30.0%，泛化差距比见过物体更明显。

![后训练定性对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/gr1-qualitative-examples.png)

> 图解：上半部分中，后训练 GR00T N1 成功把黄瓜放进篮子，Diffusion Policy 因抓取不准失败；下半部分中，GR00T N1 从砧板抓起柠檬放进锅里，Diffusion Policy 则卡住不动。作者总结后训练 N1 的运动更平滑、抓取精度更高，而基线常出现起始阶段僵住或抓偏的问题。

### 神经轨迹用于后训练：再多叠一层增益

预训练用神经轨迹有效之后，作者进一步测试在后训练里也混入神经轨迹：RoboCasa 每个任务额外生成 3,000 条神经轨迹，真机任务每个生成 100 条，与真实示范按 1:1 采样比例共同训练。真机低数据设定只用 10% 人工示范。

![神经轨迹消融实验](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/An-Open-Foundation-Model-for-Generalist-Humanoid-Robots/assets/dream_figure.png)

> 图解：左半部分在 RoboCasa 的 30、100、300 三种数据量下比较仅用真值动作轨迹与加入神经轨迹后的成功率；右半部分只展示真机低数据（10% 示范）设定。图中同时对比了潜动作（LAPA）标签与逆动力学模型（IDM）伪动作标签的效果，真机只使用 IDM 标签。

定量上，加入神经轨迹共同训练相对只用真实轨迹的 GR00T N1 带来稳定正收益：

- RoboCasa 在 30、100、300 三档数据量下，平均成功率分别提升 +4.2%、+8.8% 和 +6.8%；
- 真机 GR-1 的 8 个测试任务（见过物体的 Pick-and-Place 与 Industrial 类别）平均提升 +5.8%。

标签类型的对比也很符合直觉：在 RoboCasa 30 条示范的极低数据档，LAPA 标签略胜 IDM；到 100 和 300 条示范时，IDM 逐渐拉开与 LAPA 的差距。原因是 IDM 本身也需要数据训练——只有 30 条示范时 IDM 估不准真实动作，数据多了之后它的伪动作标签更贴近真实控制量。真机 GR-1 属于作者体系里相对“高数据”的本体，因此真机神经轨迹后训练只用 IDM 标签。

## 与相关工作的位置，以及当前局限

把 GR00T N1 放回机器人基础模型的脉络里，它走的是端到端 VLA 路线，而不是“冻结 LLM/VLM 做高层规划 + 调用现成低层技能库”的黑盒分层路线。前者如 SayCan、Inner Monologue、Code as Policies 等，好处是能复用现成推理能力，但强依赖已有底层策略和接口；GR00T N1 则像 RT-2、OpenVLA、$\pi_0$ 一样，直接端到端把视觉语言理解优化到动作输出上。

它的差异化主要在三点：

1. 不用 MoE 桥接，而用简洁的 cross-attention 把 Eagle-2 VLM 与 flow-matching DiT 连起来，加上本体专属 MLP 适配单臂、双臂、灵巧手乃至虚拟的“LAPA 本体”；
2. 数据上不只依赖真机遥操作或只做人类视频表征预训练，而是把人类视频潜动作、仿真 DexMimicGen 轨迹、视频生成模型产生的完整神经轨迹和真机数据放在同一套 flow-matching 框架里联合训练；
3. 神经轨迹生成规模到了约 30 万条、827 小时，区别于早期只用图像修复或文生图扩散做小范围数据增广的做法。

局限也很坦诚：

- 目前评测集中在短时程（short-horizon）桌面操作，还没解决长时程移动操作（loco-manipulation），后者需要本体硬件、模型架构和训练语料一起升级；
- 更强的 VLM backbone 有望进一步提升空间推理、语言理解和适应能力，当前 2.2B 规模与第 12 层特征只是起点；
- 合成数据虽然便宜量大，但视频生成模型和自动轨迹合成在“物理规律约束下的多样性与反事实性”上仍有限制，低质量或违背物理的视频依然需要复杂过滤，且生成 827 小时视频本身就要约 105k L40 GPU 小时。

## 总结与展望

- 双系统端到端协同：Eagle-2 VLM（System 2）提供视觉语言理解，flow-matching DiT（System 1）用 4 步去噪生成 16 步动作块，cross-attention 桥接让架构保持灵活。
- 跨本体与跨数据源统一：本体专属状态/动作 MLP 加上统一旋转、归一化和向量顺序约定，把单臂、双臂、人形和潜动作虚拟本体放进同一训练框架。
- 数据金字塔破解数据孤岛：592.9M 帧、8,375.7 小时预训练语料融合人类视频潜动作、54 组合仿真扩容和 88 小时到 827 小时的神经轨迹放大。
- 低数据高回报：真机全量平均成功率 76.8% 对 Diffusion Policy 的 46.4%；10% 数据达到 42.6%，接近后者全量数据的水平，仿真 100 demos 平均也以 45.0% 领先 33.4%。
- 开放与复现友好：开放 GR00T-N1-2B 权重、训练数据和仿真基准，扩展 LeRobot 格式明确动作语义，并给出单张 A6000 微调的配置边界。

下一步值得期待的方向，是在保持跨本体泛化的同时，把短时桌面技能延展到长时程全身移动操作，并让物理一致、可控性更强的视频世界模型进一步降低神经数据的生成与筛选成本。

> 本文参考自 [An Open Foundation Model for Generalist Humanoid Robots](https://arxiv.org/abs/2503.14734)