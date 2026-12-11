# Steer-S1：VLM 给框指路，模型自主执行

这篇工作回答了一个很实际的问题：前沿 VLM（视觉语言模型）会推理但操纵不精准、又慢又贵；机器人策略模型（VLA/WAM）动作精准却泛化差，如何让两者各展所长？答案是一个“可操纵”的 World-Action Model——**Steer-S1**：VLM 只负责给出“做什么、碰哪个、怎么动”的高层指引（子任务语言、目标框、图像空间轨迹），精细动作全部由 Steer-S1 自己生成。核心方法是 **Steerability Pretraining**（可操纵性预训练）+ **Guidance Progress Modeling（GPM）**，在 6,500 小时的 SteerData 语料上训练。结果相当硬：RoboTwin 2.0 上 VLM 指引把随机场景成功率从 55.6% 拉到 69.4%；RoboDojo 上比 VLM 直接控制少用 96% 以上的 token，单 episode 耗时最高降低 22 倍。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/teaser.png)

> 图解：论文 teaser。上方展示了两层分工——前沿 VLM 负责理解复杂任务，具身策略负责快速精准的控制；左下是 SteerData 数据集，把 6,500 小时机器人示范与**子任务指令、目标框、运动轨迹**三种指引对齐；中间是井字棋例子，VLM 标出目标格，Steer-S1 同时预测动作和未来观测；右侧雷达图汇总仿真与真机表现，柱状图对比了与“直接用 VLM 控制”相比的 token 消耗和 wall-clock 时间。

## 背景：两个极端，各缺一半

通用 VLM 和具身模型在机器人控制上是互补的两极。

VLM（如 GPT-6 系列、Gemini）能解析复杂指令、做长程推理，但直接拿它当机器人控制器有三个致命伤：**动作精度低、延迟高、API 费用贵**——每步都要调一次大模型。

另一边的 VLA（Vision-Language-Action）和 WAM（World-Action Model，世界-动作模型）从机器人数据里学到动作先验，执行高效精准，但遇到没见过的场景、需要理解推理的任务就泛化乏力。

已有的“高低搭配”方案（如 SayCan、Hi Robot、DSWAM）大多只让 VLM 分解语言子任务，VLM 管“说什么”，动作模型照做。Steer-S1 的关键洞察是：**指引不应该只有语言，还应该包含空间信息**——“碰哪个物体”（目标框）和“怎么动”（图像空间轨迹）。而且更关键的是，这种跟随指引的能力不是靠后训练补丁打上去的，而是在**预训练阶段就作为显式目标**学会的。

## 方法总览

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/pipeline2.png)

> 图解：Steer-S1 的整体流程。(a) 预训练/推理时，模型在子任务语言 + 目标框 + 轨迹的指引下，**同时预测未来帧和动作 chunk**，未来帧中框跟着目标物体走、轨迹只显示“还没走完”的部分；(b) 部署时的双系统框架：Steer-S1 可以独立作业（S1），也可以接收 VLM（System 2）根据最新观测更新的指引。

这套方法链条上有四个关键环节：造数据（SteerData）、定目标（GPM）、预训练（joint flow-matching + guidance masking）、后训练（指引增强）。我们逐个看。

## SteerData：把 6,500 小时示范变成“可被指引”的数据

指引要能在部署时被 VLM 实时生成，就得能在预训练时**大规模自动标注**。Steer-S1 的做法是：指引统一用图像空间表示，部署时 VLM 直接在相机画面里画框、画轨迹；预训练时则从示范数据中自动推导——目标框来自物体跟踪（SAM 3），轨迹来自把记录的末端执行器位置投影到图像平面。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/dataset_composition.png)

> 图解：SteerData 的构成。数据来自六个来源：InternData-A1（609K episodes / 3,867 小时，占比最大）、DROID（Franka，37.3K episodes / 1,285 小时）、XDOF（28.8K / 812 小时）、AgiBot World 2026（21.0K / 505 小时）、MimicGen（2.4K / 10 小时）以及团队自采数据（1.5K / 27 小时）。合计 **70 万 episodes、约 6,500 小时**，覆盖多种任务、环境和机器人本体。

具体标注上，团队用 Gemini 3.8 Flash 给示范打**子任务描述**（指定做什么），配上**目标框**（哪个物体/区域）和 **2D 末端执行器轨迹**（怎么动），全部用归一化图像坐标，并做时序对齐。

另一个容易忽略但很重要的工程细节是 **TCP-centric（工具中心点）动作表示**。各数据集的末端参考点五花八门：法兰、腕关节、夹爪安装座……如果不统一，同一个“抓取”动作在不同数据里坐标完全不同。团队把所有数据统一变换到指尖之间的 TCP 坐标系：

$$
{}^{W}\mathbf{T}_{\mathrm{tcp}} = \mathbf{S}\, {}^{B}\mathbf{T}_{\mathrm{ee}}\, {}^{\mathrm{ee}}\mathbf{T}_{\mathrm{tcp}}
$$

其中 ${}^{B}\mathbf{T}_{\mathrm{ee}}$ 是记录的末端位姿，$\mathbf{S}$ 做基坐标系变换，${}^{\mathrm{ee}}\mathbf{T}_{\mathrm{tcp}}$ 是本体相关的固定变换。这样动作和轨迹标注在所有本体上指向同一个物理点，跨本体混训才成立。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/eef_frame.png)

> 图解：TCP 中心坐标系示意。上半部分是各数据集特有的坐标系（半透明）与统一后的 TCP 坐标系（实心），灰色线段标出位置偏移；下半部分是把规范坐标系投影回数据集图像的效果（红绿蓝分别为 x、y、z 轴）。

## Guidance Progress Modeling：让“跟随指引的进度”变成监督信号

这是全文最聪明的设计，值得细说。

WAM 本来就要预测未来帧，但原始未来帧只告诉你“场景会变成什么样”，并不直接告诉你“沿给定轨迹走了多远”。GPM 的做法是：**把指引进度直接画进预测目标里**——在未来每一帧中，目标框持续跟踪被指定的物体，而轨迹只保留“尚未完成”的那一段运动。

对输入路径 $\tau_t$，其在第 $j$ 个未来时刻的剩余部分为：

$$
\tau_{t_j}^{\mathrm{rem}} = \operatorname{Suffix}(\tau_t, \rho_j)
$$

其中 $\rho_j \in [0,1]$ 是沿路径的进度。Suffix 操作裁掉已完成的路段，把当前走到的路段截断在进度位置。注意进度是从**时序对齐的示范数据**推导的，而不是按流逝时间——静止不动的时段不会消耗路径。于是未来视频目标就是：

$$
V_t = \left( \mathcal{R}\!\left(o_{t_j},\mathcal{B}_{t_j},\mathcal{T}_{t_j}^{\mathrm{rem}}\right) \right)_{j=1}^{H_v}
$$

$\mathcal{R}$ 是把空间指引渲染到观测上的操作，$\mathcal{B}_{t_j}$ 是跟踪后的目标框。轨迹走完后框仍然保留，维持目标物体的身份。

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/gpm2.png)

> 图解：GPM 的可视化。给定粗糙的框+轨迹指引（左上），Steer-S1 联合预测动作和未来帧；目标帧中未扰动的框持续跟踪物体，稠密路径只显示剩余的示范运动——模型被迫“显式推理”自己将如何把指引执行到底。

> 博主点评：这个设计的精妙之处在于**零额外开销**——未来帧本来就是 WAM 要预测的，GPM 只是换一种方式渲染预测目标，就拿到了“指引跟随进度”的监督，不需要单独的 progress head。消融实验（后文会看到）证明仅这一点就把成功率从 71% 拉到 80%。

模型的整体预测形式是：

$$
(A_t,V_t) \sim p_\theta\!\left( \cdot \mid \mathcal{R}(o_t,\mathcal{B}_t,\mathcal{T}_t),s_t,l_t \right)
$$

即同时输出未来 $H_a$ 步动作 chunk 和 $H_v$ 帧未来视频。空间指引给的是意图，**深度、抓取构型、时机、接触行为**都由模型根据当前观测和学到的动作先验自己解决；没有空间指引时 $\mathcal{R}$ 不改动观测，模型照常独立作业。

架构上沿用 OpenWAM 的 **Mixture-of-Transformers（MoT）**：Wan2.2-TI2V-5B 视频骨干 + 独立的动作专家，两支参数分开、通过 mixed attention 交换信息。视频分支在 latent space 建模未来视觉状态，动作分支输出连续动作。

## 预训练与后训练

**联合训练目标**是视频/动作双模态的 flow-matching。对模态 $d \in \{v,a\}$，在高斯噪声 $\epsilon^d$ 与干净目标 $x_1^d$ 之间插值：

$$
x_q^d = (1-q)\epsilon^d + q x_1^d, \qquad v_*^d = x_1^d - \epsilon^d
$$

损失为两个模态速度预测误差（对有效元素取平均）的加权和：

$$
\mathcal{L} = \mathbb{E}\!\left[ \lambda_v \left\|v_\theta^v-v_*^v\right\|_{\mathrm{valid}}^2 + \lambda_a \left\|v_\theta^a-v_*^a\right\|_{\mathrm{valid}}^2 \right]
$$

**Guidance masking**：框和轨迹指引各自以 0.3 的概率独立丢弃，语言指令保留。这让模型既学会“有指引时用指引”，又学会“没指引时靠观测+状态+语言自己推断”。

**后训练阶段的指引增强**针对一个真实的 train-test gap：预训练时指引来自精确标注的示范，推理时指引来自 VLM 的实时输出，后者又粗又不准。做法是只扰动**条件帧**上的框（jitter）和轨迹（改变时域长度、关键点密度、空间偏移），而未来视觉目标保持未扰动的稠密真值。模型因此学会把粗糙指引“精修”成精准动作。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/hang_mugs_guidance_aug.png)

> 图解：后训练时的指引增强。对输入的框和轨迹做 jitter、关键点稀疏化、空间扰动，模拟 VLM 生成的粗糙指引；而预测目标（右侧）保持准确 grounded 的框和稠密路径，训练模型“化粗为精”。

## 部署：双系统框架

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/realworld_tasks_compact.png)

> 图解：XTrainer2 双臂真机上的评测任务。(a) S1 独立模式：仅凭任务指令完成装手机、叠碗、移液管、按开关四个操作任务；(b) 推理解锁：VLM 选出合法棋步或解出等式，Steer-S1 执行对应动作（井字棋、Solve and Act）；(c) In-context learning：VLM 从一次人类示范中推断“物体-盒子”配对或类别匹配规则，引导 Steer-S1 完成三次放置。

部署时，VLM（System 2）每步接收当前观测 $o_t$、episode 级指令 $L$ 和任务上下文 $m_t$，输出子任务语言 $l_t$、目标框 $\mathcal{B}_t$ 和粗糙图像空间路径 $\mathcal{T}_t$：

$$
(l_t,\mathcal{B}_t,\mathcal{T}_t) = P_\phi(o_t,L,m_t)
$$

Steer-S1（System 1）把这些加上观测和机器人状态，生成动作 chunk，机器人先执行前 $h \le H_a$ 个动作，VLM 再拿到新观测评估进度、修正指引或推进下一个子任务。VLM 干“想”的活，动作模型干“动”的活——这正是 RoboDojo 上精度差距悬殊（4.0% vs 25.33%）的直接原因：VLM 直接控机器人时连“精确按位置操作”都做不到，但当它只负责“指路”，表现立刻翻身。

## 实验

### RoboTwin 2.0：指引在分布外场景值 13.8 个百分点

| 方法 | 预训练 | C2C | C2R | Overall |
|---|---|---|---|---|
| StarVLA | ✗ | 46.52 | 3.16 | 24.84 |
| Xiaomi Robotics-0 | ✓ | 62.86 | 18.22 | 40.54 |
| $\pi_{0.5}$ | ✓ | 70.66 | 46.00 | 58.33 |
| FastWAM | ✗ | 77.76 | 1.92 | 39.84 |
| ImageWAM | ✗ | 84.40 | 18.30 | 51.35 |
| OpenWAM-$\alpha$ | ✓ | 89.40 | 48.70 | 69.05 |
| UniWAM | ✓ | 75.12 | 67.56 | 71.34 |
| **Steer-S1 (S1)** | ✓ | **90.40** | 55.60 | **73.00** |
| **Steer-S1 (S2+S1)** | ✓ | **90.80** | **69.40** | **80.10** |

> 表中为任务成功率（%），P.T. 表示是否经过机器人数据预训练；C2C 是干净场景，C2R 是随机化（分布外）场景。Steer-S1 仅凭指令就超过 UniWAM 和 OpenWAM-$\alpha$ 拿到 73.00% 总成功率；加上 VLM 指引后整体冲到 **80.10%**，其中随机场景从 55.60% 提升到 69.40%（+13.8）。干净场景下 S1 与 S2+S1 几乎持平（90.4% vs 90.8%），说明指引的价值几乎全在泛化上。

### RoboDojo：平均成绩第一，五大类全面压制 OpenWAM

| 方法 | 类型 | General. | Precision | Long | Memory | Open | Average |
|---|---|---|---|---|---|---|---|
| $\pi_{0.5}$ | VLA | 13.38 / 8.17 | 12.40 / 5.50 | 23.54 / 14.67 | 5.89 / 4.67 | 1.98 / 1.67 | 11.44 / 6.93 |
| Spatial Forcing | VLA | 14.12 / 9.34 | 17.32 / 10.58 | 23.26 / 14.58 | 5.43 / 4.11 | 1.78 / 1.58 | 12.38 / 8.04 |
| Hy-0.5-VLA | VLA | 11.78 / 8.39 | 13.81 / 8.00 | 25.74 / 14.92 | 13.37 / 12.11 | 0.65 / 0.58 | 13.07 / 8.80 |
| FastWAM | WAM | 5.87 / 3.83 | 5.56 / 1.25 | 16.97 / 8.25 | 2.75 / 1.67 | 0.78 / 0.75 | 6.39 / 3.15 |
| OpenWAM-$\alpha$ | WAM | 20.71 / 14.83 | 18.45 / 9.25 | 34.93 / 25.33 | 10.41 / 9.11 | 1.41 / 1.08 | 17.18 / 11.92 |
| VPP2 (14B) | WAM | 36.38 / 29.50 | **43.03 / 35.17** | **56.28 / 37.00** | **56.01 / 55.56** | 4.61 / 4.08 | 39.26 / 32.26 |
| GPT-6 Astra | VLM | 33.36 / 30.50 | 12.65 / 4.00 | 21.45 / 8.25 | 43.04 / 38.67 | **34.36 / 31.00** | 28.97 / 22.48 |
| **Steer-S1 (S2+S1)** | VLM+WAM | **41.96 / 35.75** | 35.72 / 25.33 | 48.91 / 35.33 | 54.28 / 51.56 | 27.48 / 23.24 | **41.67 / 34.24** |

> 每个格子是 Score / 成功率（SR，%），Average 为五大类等权平均；Steer-S1 用 GPT-6.1 Terra（medium 推理档位）做 System 2。它在平均分和平均 SR 上都是第一（41.67 / 34.24%），五个类别全部压过 OpenWAM-$\alpha$。精度、长程、记忆三类仅次于用 14B 视频骨干的 VPP2；开放式任务上 GPT-6 Astra 直控更强（31.00% vs 23.24%）。最说明问题的是 Precision 类：VLM 直控只有 4.00%，而 Terra 指引的 Steer-S1 有 25.33%。

### 预训练规模：可操纵性预训练把数据杠杆放大了 5 倍

![Figure 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/scale_law.png)

> 图解：八项随机化 RoboTwin 2.0 任务上，预训练数据从 750 小时增加到 6,500 小时（下游适配预算固定）。蓝线为带指引的 Steer-S1，橙线为不带指引的标准 WAM。750 小时时两者几乎打平（25% vs 28%），6,500 小时时 Steer-S1 达到 **80%**，而标准 WAM 只有 39%——同样的数据增量，Steer-S1 涨 55 个百分点，标准 WAM 只涨 11 个百分点。

这张图是全文最有信息量的实验之一：它说明“跟随指引”不是免费午餐，而是一种**随规模增长的涌现能力**。数据少的时候指引帮不上忙（750 小时时指引版反而略差），数据越多，模型越会利用空间指引应对陌生场景。这直接支持了“把可操纵性放进预训练目标”这条路线的正确性。

### 消融：每个组件都在干活

| 消融 | 设置 | SR (%) ↑ |
|---|---|---|
| (a) 推理指引 | 仅语言 | 35 |
|  | 目标框 | 54 |
|  | 轨迹 | 72 |
|  | **框 + 轨迹** | **80** |
| (b) 后训练增强 | 无增强 | 61 |
|  | 完整增强 | **80** |

> 八项 RoboTwin 2.0 C2R 任务上的消融。推理侧，语言→框→轨迹逐级加码，框+轨迹组合比单轨迹再高 8 个点；训练侧，去掉指引增强（轨迹增强、框 jitter、裁剪、旋转）成功率从 80% 掉到 61%——证实“标注指引→VLM 指引”的域差是真实存在的，增强是必需品。

GPM 的单独消融更直接：固定其它条件，只把未来视觉目标从“原始 RGB”换成 GPM 目标，成功率 71% → 80%。GPM 还同时降低了所有六项任务上的图像空间 TCP 轨迹误差，并提升了动作 query 对指引区域的注意力。

![Figure 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/atten_teaser_final.png)

> 图解：GPM 对指引跟随的影响。上行是动作 query 的注意力图、两者之差及任务成功率；下行左图比较 raw RGB 与 GPM 监督下“指引区域的注意力提升”（有/无指引时同一区域注意力质量之比，在 5–10 层、各注意力头、各去噪步上平均），右图比较图像空间 TCP 轨迹误差。GPM 让注意力更聚焦指引区域、轨迹误差全面更低。

### 效率：96% 的 token 节省与 22 倍提速

| 配置 | 模式 | Score ↑ | SR (%) ↑ | Tokens (M) ↓ | 时间 (min) ↓ |
|---|---|---|---|---|---|
| Astra（直控） | xhigh | 37.81 | 26.0 | 22.65 | 179 |
| Astra（Steer-S1） | xhigh | **57.50** | **42.0** | **0.89** | **18.7** |
| Terra（直控） | medium | 6.50 | 0.0 | 20.22 | 118 |
| Terra（Steer-S1） | medium | **45.60** | **34.0** | **0.69** | **5.3** |

> 十个 RoboDojo 任务、每任务 5 个 case（共 50 episodes）上的效率对比。直控时 VLM 逐步输出末端目标与夹爪指令交给局部运动规划器；指引时 VLM 只输出子任务和空间指引。两个 VLM 换掉执行器后成功率都大涨（Astra 26%→42%，Terra 0%→34%），每 episode token 下降超 96%，平均耗时 Astra 从 179 分钟降到 18.7 分钟、Terra 从 118 分钟降到 5.3 分钟。最戏剧化的是：Terra 直控 0% 成功，但当它只负责“指路”，指引版 Terra（medium）反而超过了 xhigh 档直控的 Astra（34% vs 26%），token 只用约 1/33、时间约 1/34。

### 真实机器人：独立操作、推理、in-context learning 三线全面领先

真机用 XTrainer2 双臂机器人（一个头部相机 + 两个腕部相机），在八项任务上评测：

| 方法 | Pack Phone* Clean | Hard | Stack Bowls Clean | Hard | Transfer Pipette Clean | Hard | Flip the Switch Clean | Hard |
|---|---|---|---|---|---|---|---|---|
| $\pi_{0.5}$ | 58.3 | 45.8 | 85.0 | 62.5 | 60.0 | 37.5 | 40.0 | 27.5 |
| OpenWAM-$\alpha$ | 70.0 | 50.8 | 90.0 | 60.0 | 70.0 | 47.5 | 50.0 | 37.5 |
| **Steer-S1 (S1)** | **81.7** | **67.5** | **100.0** | **77.5** | **80.0** | **55.0** | **65.0** | **50.0** |

> 四个独立操作任务（仅凭指令，无 System 2）。Pack Phone 报告阶段进度百分比（取手机→放入盒中→合盖三步的归一化进度），其余为完整任务成功率。Hard 集合了干扰物和变光照两种扰动。Steer-S1 在四项任务、两种条件上**全面超过**两个基线——叠碗在干净场景 20 次全成功，扰动下仍有 77.5%，而 $\pi_{0.5}$ 是 62.5%、OpenWAM-$\alpha$ 是 60.0%。

| 系统 | 井字棋 | Solve and Act | Shuffled Layout | Category Matching |
|---|---|---|---|---|
| $\pi_{0.5}$ | 0.0 | 15.0 | 25.0 | 5.0 |
| OpenWAM-$\alpha$ | 0.0 | 10.0 | 20.0 | 0.0 |
| **Steer-S1 (S2+S1)** | **85.0** | **95.0** | **100.0** | **90.0** |

> 两个推理任务（用 GPT-6.2 Sol 做 System 2，low 推理档位）和两个 in-context learning 任务，各 20 次试验的完整任务成功率。井字棋中 VLM 看棋盘选合法着法、Steer-S1 落子，20 局中 17 局获胜或战平且无非法落子，两个基线一次都没做到；in-context learning 任务的适配数据只有 50 段**通用**“物体放进盒子”示范，完全不含两个任务的放置规则——规则由 VLM 从人类示范现场推断。Shuffled Layout 20/20 全对，Category Matching 18/20，而基线最高只有 25% / 5%。

![Figure 10](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/real_task1.png)

> 图解：Steer-S1（S1 独立模式）在四个真机操作任务上的定性 rollout 轨迹，分别覆盖干净、变光照、加干扰物三种条件。

![Figure 11](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/real_task2.png)

> 图解：Steer-S1（S2+S1）在真机推理任务与多物体放置任务上的 rollout 轨迹，可见 VLM 的框/轨迹指引如何引导策略完成落子与放置。

## 指引效果可视化：同场景配对对比与 steering 演示

论文给出了一组直观对比：相同随机化场景、相同指令下，VLM 指引的 Steer-S1 始终抓住正确目标，而 OpenWAM 经常被干扰物带偏。

![Figure 12](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/paired_task_execution.png)

> 图解：五组配对执行对比（相同场景种子、相同指令）。绿框=成功，红框=失败，圆圈标出相关物体。例如旋转二维码牌任务中 Steer-S1 完成了转向，OpenWAM 却去摆弄绿色瓶子等干扰物；抬锅任务中 Steer-S1 协调双臂把锅抬起，OpenWAM 把锅留在桌上。

![Figure 13](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/placement_guidance_sequence.png)

> 图解：相对放置任务中 VLM 指引的完整过程（seed 100004）。红框先标出要抓的咖啡盒，随后切换到铃铛左侧的目的地区域，橙色轨迹引导右臂，最终成功放置——前四个面板是实际送入 Steer-S1 的头部相机裁剪输入。

![Figure 14](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/dojo_app.png)

> 图解：RoboDojo 上的 visual-prompt steering——改变输入的目标框和轨迹 prompt，Steer-S1 的未来视觉预测（含动作）随之改变，验证了指引对接的控制力。（带 * 的条目为在 RoboDojo 数据上微调过的 Steer-S1。）

![Figure 15](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/dojo_app2.png)

> 图解：更多 RoboDojo 上的 steering 示例，展示不同框/轨迹组合下模型预测的未来帧差异。

![Figure 16](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/robotwin_app.png)

> 图解：RoboTwin 上 Pick Dual Bottles 与 Blocks Ranking RGB 两个任务的 steering 示例，不同 prompt 引导模型走向不同的抓取/排列结果。

![Figure 17](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/robotwin_app2.png)

> 图解：更多 RoboTwin steering 示例，进一步展示视觉 prompt 对未来预测的可控性。

![Figure 18](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Steer-S1-Scaling-World-Action-Models-via-Steerability-Pretraining/figs/attn_appendix.png)

> 图解：补充的注意力可视化。输入指引完全相同时，GPM 训练出的模型比 raw RGB 监督的模型把更多动作专家注意力投到目标框和轨迹上——注意力层面的证据与成功率提升互相印证。

## 总结

- **问题**：VLM 会推理但操纵贵而不准，机器人策略模型精准但泛化差，如何兼得？
- **方案**：Steer-S1 通过可操纵性预训练 + GPM，让同一个 WAM 既能独立作业，又能跟随 VLM 的“语言 + 目标框 + 轨迹”三重指引。
- **数据**：SteerData 把 70 万 episodes、6,500 小时异构示范自动对齐三种指引，并用 TCP 统一动作表示实现跨本体训练。
- **规模红利**：预训练数据 750→6,500 小时，Steer-S1 成功率涨 55 个百分点，标准 WAM 只涨 11 个——可操纵性是一种随规模增长的涌现能力。
- **部署**：双系统分工让 RoboDojo 上 token 用量降 96%+、耗时最高降 22 倍，成功率反超 VLM 直控；真机上操作、推理、in-context learning 三线全面领先。

局限也很坦诚：其一，对预训练中罕见的运动，即使指引准确模型也可能力不从心，需要更广的物理交互覆盖；其二，请求 VLM 指引有延迟（真机上 VLM 调用约 4 秒，Steer-S1 预测一个动作 chunk 只要约 150 毫秒），这催生了一个自然的后续方向——**路由器**：由模型自己判断何时可以独立继续、何时该呼叫 VLM。当 VLA/WAM 的动作先验成为前沿 VLM 的“手”，通用机器人或许就不再需要每个动作都问一次大模型。

> 本文参考自 [Steer-S1: Scaling World-Action Models via Steerability Pretraining](http://arxiv.org/abs/2612.15277v1)