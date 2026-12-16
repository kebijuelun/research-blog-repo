# SPAR：3D 控制内化进 VLM，零 CoT 实时控机

这篇文章要解决一个越来越热、却始终没人打通的问题：怎么让一个**原生视觉语言模型（VLM）直接开机器人**，而不是给它外挂动作头、工具链或视频扩散头？美团提出的 **SPAR**（Scaling Pre-training for native Agentic Robot-use）给出的答案是一套**覆盖预训练到实时部署的完整生命周期**：把 50 万条真机轨迹转成回放验证过的宏设定点对话，对未经改动的 Qwen3.5-9B 依次做具身持续预训练（CPT）、多任务 VLM 协同 SFT、多轮在线 RL，最后在单张消费级 RTX 5090D 上实时推理。结果相当硬：9B 模型在 LIBERO-2000 上拿到 **99.55%**（零 CoT 快模式）、**99.15%**（Think 模式），比 27B 的 PEAR 高 25 个百分点以上；OOD 的 LIBERO-Pro 上拿到 80.25%，打破所有动作头 VLA 的 44%–53% 天花板；同时在 16 个 VLM 基准上**不降反升**（+5.09pp），单步延迟压到 **92.0ms**（$>10$Hz，$12.3\times$ 提速）。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig1_teaser.png)

> 图解：SPAR 全景图。上排：不挂任何连续动作头或外部工具，把 7 个真机平台与 7 个仿真套件的轨迹转成回放验证的 JSON $\Delta$EEF 对话，再经具身 CPT、多任务 + VLM 协同 SFT、多轮智能体 RL 三阶段训练未改动的 Qwen3.5/3.8 骨干，最终部署到仿真与真实双臂机器人。下排：9B 模型在 LIBERO 上零 CoT（99.55%）与 Think（99.15%）双模式达到 SOTA，克服了动作头 VLA 的 OOD 崩溃与纯 RL 智能体的低推理量崩溃，并在单张 RTX 5090D 上以 92.0ms/步（$>10$Hz）运行。

## 一、背景：三条老路，各有硬伤

现有的“大模型控机器人”路线大致有三类（下表），条条有坑。

| 范式 / 代表系统 | 开放权重 | 未改动 VLM 架构 | 零工具链 | 具身 PT+SFT | 多轮对话与 VLM 保持 | 0-CoT 快控 | 步延迟 |
|---|---|---|---|---|---|---|---|
| VLA 策略（RT-2, OpenVLA, $\pi_0$, $\pi_{0.5}$） | 部分 | ×（离散桶/Flow 头） | ✓ | ✓ | ×（VLM 遗忘） | ✓ | ~50–120ms |
| 世界动作模型（DreamZero, Cosmos） | 部分 | ×（视频扩散） | ✓ | ✓ | ×（无 VLM 问答） | ×（视频去噪） | ~1–5s |
| 工具链智能体（ORA, ASPIRE, CaPtain） | 部分 | ✓ | ×（SAM3/技能库） | 部分 | ✓ | × | 3–15s |
| 闭源前沿 RUA（GPT-6 Astra） | × | ✓ | ✓ | 未公开 | ✓ | ×（长 CoT） | 10–18s |
| 纯 RL 开源 RUA（PEAR-27B） | ✓（27B） | ✓ | ✓ | ×（仅 RL） | ✓ | ×（74.4%→21.9%） | 4.3s |
| **SPAR（本文）** | **✓（9B/27B）** | **✓** | **✓** | **✓（CPT+Co-SFT）** | **✓（VLM +5.1pp）** | **✓（99.55%）** | **92–176ms（1×5090D）** |

- **动作头 VLA**：在分布内很快，但修改输出头/词表割裂了多轮语言交互，也无法直接做 LLM 式 RL；更致命的是会**背布局**——在 LIBERO-Pro 上，熟悉场景里换个任务指令，$\pi_{0.5}$ 从 96.9% 直接掉到 0.75%。
- **世界动作模型（WAM）**：用视频扩散联合生成未来帧和动作，表达力强但单步延迟以秒计，且没有交互式语言推理。
- **工具链智能体**：把 VLM 包进 SAM 3、抓取检测器、运动基元、代码沙盒里，模块化的代价是外部感知故障会封顶灵巧操作的精度，还带来数秒级工具延迟。

> 博主点评：这张范式对比表的野心在于“全都要”——不改动骨干、不加参数、不加工具，还要保留多轮对话能力和亚百毫秒延迟。之前没人做到，不是设计问题，而是**训练流程不完整**。

## 二、瓶颈诊断：缺的不是模型，是“生命周期”

近来兴起的第四条路线——**机器人使用智能体（RUA）**——让未改动的 VLM 像 Computer-Use Agent（CUA）操作电脑一样操作机器人：看多路相机图和机器人状态，可选地思考一段 CoT，然后直接输出末端位姿目标的 JSON token，由标准 IK 与阻抗控制器跟踪。GPT-6 Astra 的零样本操作能力引爆了这个方向，但开源 RUA 卡在两道结构性瓶颈上：

1. **训练生命周期不完整（没有预训练，没有 SFT）。** 多轮 RUA 的交互单位是 10–30 轮的“语义宏设定点”。直接把 15–30Hz 的遥操作数据流喂进 VLM，会淹没上下文、引入执行器滞后和欧拉角跳变。没有干净的宏设定点语料，又害怕 SFT 灾难性遗忘，PEAR 等开源 RUA 干脆跳过 CPT 和 SFT，直接在冷启动的 Base VLM 上做仿真 RL——从 1.6% 的零样本水平靠稀疏终端奖励硬探索，样本效率、多阶段技能组合、跨本体迁移全部受限。
2. **每一步都依赖数秒级测试时推理。** 因为未适配的 Base VLM 权重里没有 3D 手眼几何先验，只能在推理时用几千个 CoT token 现场推导。GPT-6 Astra 每步 10–18 秒；PEAR-27B 每轮吐 3.23K 个思考 token，平均一步 4.3 秒。把推理预算降到 low（0.86K token），LIBERO 成功率直接崩 52.5 个百分点（74.4% → 21.9%），实时闭环控制无从谈起。

SPAR 的核心论断是：**这两个瓶颈都不是模型能力的锅，而是训练流程缺了前半段**。把高频机器人日志转成回放验证过的宏设定点，再沿 CPT → Co-SFT → 多轮 RL 一路规模化，一个 9B VLM 就能把原本需要“System 2”慢思考的 3D 空间控制，**内化进“System 1”权重**——关掉思考（0 CoT token）反而更强。

## 三、原生控制协议与物理数据引擎

要让基础模型原生控机器人，物理轨迹必须被表达成与视觉问答、代码、电脑操作**同构的多模态对话**。SPAR 采用无工具链的 CUA 式协议。

### 3.1 对话式控制协议

一个 $T$ 轮闭环操作 episode 被建模为一条多轮多模态对话，由未改动的自回归 VLM 逐 token 处理。系统提示里写明机器人各运动部件、右手系基座坐标（+x 前、+y 左、+z 上）、夹爪约定与相机视角，然后是自然语言任务目标。第 $t$ 轮，模型看到 JSON 形式的实测末端状态（位置精确到 0.1cm、欧拉角到 0.01rad、夹爪宽度 cm）加上头顶与手腕相机的同步 RGB 图，输出可选的 `<think>` 推理段（Non-Think 模式为空）和一个围栏 JSON 块，编码相对位姿设定点：

$$
\mathbf{q}_t^{\text{target}} = \mathbf{q}_t^{\text{meas}} + \Delta\mathbf{q}_t
$$

$$
\Delta\mathbf{q}_t = \{\texttt{"arm"}:\{\Delta x,\Delta y,\Delta z,\Delta r,\Delta p,\Delta y_{\text{aw}}\},\ \texttt{"gripper"}:\{\Delta w\}\}
$$

关键在于 $a_t$ 是**空间宏设定点**，不是高频速度 tick：一个局部 IK 求解器加低层阻抗控制器沿线性笛卡尔与 SLERP 路径跟踪目标，直到收敛或接触停顿，才采下一帧观测。底层关节驱动与视觉空间规划的解耦，让同一个 token 接口能驱动 7-DoF 单臂和 14-DoF 双臂，横跨仿真与真机。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig2_data_engine.png)

> 图解：多本体物理设定点数据引擎。左：7 个真机平台（约 50 万条 episode）与 7 个仿真套件的原始 15–30Hz 轨迹；中：经 $SO(3)$ 旋转解卷绕、弦长约束分段、夹爪起始对齐、在线物理回放验证四步，转成干净的宏设定点；右：消除运动学断点，格式化为原生多轮 JSON 对话。

### 3.2 四阶段设定点 token 化

原始高频遥操作帧直接喂给多轮 VLM 训练，会用近重复图片塞爆上下文；均匀抽帧又会抄近路、绕开避障曲线、错位夹爪动作。SPAR 用四个物理 grounded 的阶段做清洗：

1. **连续 $SO(3)$ 旋转解卷绕。** 高于 15Hz 的流做整数步长降采样（保留末端帧），经精确 URDF 正运动学映射到笛卡尔位姿，Gram–Schmidt 正交化投影到 $SO(3)$。在 pitch $\approx \pm\pi/2$ 附近，标准欧拉角包裹存在双覆盖跳变——$(r, p, y)$ 与 $(r+\pi, \pi-p, y+\pi)$ 是同一个姿态；每步同时评估两个等价分支、取最小 $\ell_2$ 角距，消除虚假的 $\pm\pi$ rad 断点。
2. **弦长与 SLERP 有界轨迹分段。** 从 $t_1$ 起贪心推进航点 $t_2$，受四条几何约束：中间位置与线段 $\mathbf{p}(t_1)\!\to\!\mathbf{p}(t_2)$ 的垂直弦差不超过 0.5cm（外场日志 1.0cm）；中间姿态与 $\text{SLERP}(R(t_1), R(t_2))$ 的测地距离不超过 0.1rad；位移上限 $\|\Delta\mathbf{p}\|_2 \le 8\text{–}15$cm、$\|\Delta\mathbf{r}\|_2 \le 1.6$rad；区间内部不发生夹爪切换。死区以下的运动（<1.0cm、<0.05rad）输出精确零，教会模型双臂任务里的单臂隔离。
3. **迟滞夹爪起始对齐。** 实测手指宽度因物体柔顺性和行程时间滞后于操作员指令，用双阈值施密特触发检测抓放切换，并把离散宽度命令回拨到手指运动的起始时刻（限 1.5s 内），使每次抓放成为原子轮次（94.4% 有效切换对齐）。
4. **闭环仿真回放与语料精选。** 仿真套件的候选 JSON 设定点序列在 MuJoCo / Isaac Sim 里闭环重放，只保留在官方步数预算内解出任务的轨迹（LIBERO 通过率 99.9%）。全语料再压缩静止等待（全零轮从 31.0% 降到 0.6%）、同步多相机时间戳与基座轴、按原生长宽比分桶装图（约 57M 帧零几何拉伸）、把局部卡死的恢复轮从交叉熵损失里 mask 掉但保留视觉上下文。

> 博主点评：这一步是整套系统的地基工程。宏观设定点相当于把机器人控制从“每毫秒发速度指令”抽象成“每步说一句要往哪挪多少”，这正是 LLM 能原生消费的粒度。

### 3.3 预训练语料与 SFT 配比

真机持续预训练池覆盖 7 个硬件平台约 50 万条 episode、约 160 亿独有机器人 token，打包成 16K token 序列（98.4% 填充率），与仿真评测基准零重叠：

| 机器人平台 / 数据集 | 构型 | 相机 | 保长宽比分辨率 | Episode | 机器人 Token | 双臂亲和度 |
|---|---|---|---|---|---|---|
| 双臂 YAM | 双臂 14-DoF 桌面 | 3 视角 | 448×320 / 512×288 / 512×320 | ~118K | ~5.4B | 极高 |
| Galaxea R1 | 双臂 14-DoF 移动躯干 | 3 视角 | 头 512×288 + 腕 448×320 | ~114K | ~3.1B | 高 |
| AgiBot G1 | 人形双臂 14-DoF | 3 视角 | 448×320 / 512×288 | ~72K | ~2.3B | 高 |
| AgileX CobotMagic | 双臂 14-DoF ALOHA 式 | 3 视角 | 512×288（16:9） | ~55K | ~2.0B | 极高 |
| DROID | 单臂 7-DoF Franka | 3 视角 | 448×320（已标定） | ~58K | ~1.1B | 广域真机 |
| Galaxea R1-Lite | 双臂 14-DoF 开放世界 | 3 视角 | 512×288（16:9） | ~19K | ~0.7B | 高 |
| RoboCOIN 多平台 | Piper / Realman / AgileX / G1 / R1 | 3 视角 | 448×320 / 512×288 | ~47K | ~1.3B | 极高 |
| **精选真机池合计** | **7 平台** | **~57M 帧** | **0.0% 长宽比失真** | **~500K** | **~16B** | **98.4% 16K 打包** |

下游 Co-SFT 混合 LIBERO、RoboDojo、RoboCasa-24、RoboTwin 2.0、BridgeData V2、Fractal、CALVIN 七个操作套件的官方训练集。CPT 阶段的 65% VLM 流按 40% 具身推理/可供性、30% 3D 空间与计数感知、15% 2D 指向、15% 通用 VQA 分配；Co-SFT 阶段因 JSON 动作生成极易侵蚀像素级定位，8–16% 的 VLM 流优先 2D 指向/可供性（35%）与具身空间推理（35%），再加通用视觉/OCR/STEM（24%）和纯文本锚点（6%）防止通用语言查询出现 JSON 泄漏。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig_vlm_cotrain.png)

> 图解：Stage 1 CPT 与 Stage 2 Co-SFT 的数据配比。(a) CPT 交错 35% 真机轨迹与 65% VLM 流，侧重具身推理与 3D 空间感知；(b–c) Co-SFT 将 84–92% 的多套件机器人 episode 与 8–16% 的 VLM 流配对，VLM 流上采样 2D 指向/可供性与文本锚点。

## 四、全生命周期训练：CPT → Co-SFT → 多轮 RL

这是全文的核心方法论。与此前直接在未适配 VLM 上跑 RL 的做法不同，SPAR 沿三个递进阶段获取物理控制能力，全程训练**未改动的 Qwen3.5-9B**（Gated DeltaNet 线性注意力 + 全注意力混合骨干），纯粹用标准 token 级交叉熵与策略梯度优化。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig_sec3_cpt.png)

> 图解：Stage 1 具身持续预训练（CPT）。上：从真机轨迹提取四类互补监督任务，把多相机视觉 grounding 到 3D 基座系运动学。下：序列打包到 16K token（每步 35% 机器人 + 65% VLM，$\eta_{\text{ViT}} = 0.25\,\eta_{\text{LLM}}$），按“先广后对齐”的两阶段运动学课程训练（约 160 亿独有机器人 token，含在约 450 亿联合 CPT token 内）。

### 4.1 Stage 1：大规模具身 CPT

未适配的 VLM 缺三种反应式控制必需的先验：多视角手眼投影几何（把头顶与手腕视图连到基座系 $x,y,z$ 轴）、3D 朝向语义、结构化 JSON 设定点语法。在持续预训练阶段注入这些先验，可以把 3D 坐标变换**直接烙进骨干权重**，而不是拖到推理时用几千 token 的现场草稿推导。具体做法是四类预训练任务：

1. **子任务多轮控制**：4–10 轮的短多轮窗口（含虚拟 z 轴基座旋转增强），把多视角 RGB 帧与实测位姿映射到简短子任务计划和 $\Delta$EEF JSON 目标；
2. **视觉逆动力学（IDM）**：预测由“前/后”多相机帧之间的视觉变化所产生的 3D $\Delta$EEF 运动；
3. **多步航点规划**：从单一观测和 goal 提示预测 $K=3\text{–}4$ 个连续宏 $\Delta$EEF 设定点，建立运动学前瞻；
4. **标定 2D–3D 位姿 grounding**：在相机标定的轨迹上联合预测归一化 $[0,1000]$ 的 2D 夹爪像素坐标和 3D 基座系 $\Delta$EEF 动作。

CPT 总量约 440–480 亿联合 robot–VLM token，打包长度 16K，全局 batch 约 2100 万 token/步。每个优化步以块对角交叉文档注意力掩码确定性交错 35% 机器人任务与 65% 具身/通用 VLM 数据，视觉编码器用更低学习率（$\eta_{\text{ViT}} = 0.25\,\eta_{\text{LLM}}$）防止视觉特征漂移。课程分两段：Stage 1（约 260–310 亿 token）在全部 7 个平台上均匀采样建立跨构型手眼先验；Stage 2（再训约 170 亿 token）把机器人流退火对齐全 3 相机双臂桌面构型（YAM、CobotMagic、Piper、Split-ALOHA），同时保持 60–65% VLM 共训。这套配方可以平滑扩展到 64 层 Qwen3.8-27B 混合骨干。

### 4.2 Stage 2：多任务具身 + VLM 协同 SFT（Co-SFT）

此前的原生 RUA 工作因为担心模仿学习损害通用 VLM 推理而回避机器人 SFT。SPAR 的对照实验发现：**灾难性遗忘是“纯动作微调”特有的病**——它覆写 2D 空间指向表征，而文本问答基本无恙。因此 Co-SFT 混合约 55 万条 episode，用 8 路 Ulysses 序列并行训到约 278K token 的完整上下文——足以**不截断**装下 200 轮的多相机完整 episode——并组合四个要素：

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig_sec3_sft.png)

> 图解：Stage 2 闭环回放精选与整集多源 + VLM 协同 SFT。(a) 候选轨迹经在线物理回放，拒绝失败 rollout、压缩静止等待、mask 卡死的恢复轮（mask = 0），同时把验证过的 episode 与紧凑短 CoT 和零 CoT 监督配对。(b–c) 验证过的 7 套件机器人 episode（84–92%）与 VLM 空间/文本锚点（8–16%）在不截断的 278K token episode 上联合训练。

1. **多源跨本体监督**：覆盖 7 个操作套件，正则化对单域布局的记忆；
2. **轻量 VLM 协同监督（8–16%）**：侧重 2D 指向、具身空间推理和纯文本锚点，保住像素级定位、防止 JSON 泄漏；
3. **双模式紧凑运动学 CoT 与零 CoT 格式**：把锚定在任务阶段、度量 $\Delta$EEF 位移与夹爪状态的简洁确定性思考（约 22 token/轮）与直接 0-CoT 轨迹配对，让**同一个模型**同时支持审慎与反应式控制；
4. **回放精选与保几何抖动**：丢弃失败的闭环回放、把接触卡死轮从交叉熵中 mask、做光度抖动（$p=0.5$）但不做破坏 3D 相机-基座投影的几何裁剪。

### 4.3 Stage 3：多轮智能体 RL 与 FDPO

模仿学不会教闭环滑移恢复，也不会在真实接触动力学下压缩任务时域。Stage 3 对每个初始场景状态采样一组 $G$ 条闭环 rollout，优化以 KL 惩罚锚向 Co-SFT 参考策略的 token 级非对称裁剪目标：

$$
\mathcal{J}_{\text{RL}}(\theta) = \mathbb{E}_{\{\tau_i\}\sim\mu}\!\left[\frac{1}{N_{\text{tok}}}\sum_{i=1}^{G}\sum_{t=0}^{T_i-1}\sum_{k=1}^{|y_{i,t}|}\Bigl(\min\bigl(\rho_{i,t,k}\hat{A}_{i,t},\,\mathrm{clip}(\rho_{i,t,k},1\!-\!\epsilon_{-},1\!+\!\epsilon_{+})\hat{A}_{i,t}\bigr)-\beta_{\text{KL}}\mathbb{D}_{\text{KL}}(\pi_\theta\|\pi_{\text{ref}})\Bigr)\right]
$$

其中 $\beta_{\text{KL}} = 0.01$ 防止后期策略漂移与 VLM 退化。真正的创新是**前沿折扣策略优化（FDPO）**——要在 20–180 轮的长任务上统一“稀疏二值任务”与“连续进度任务”的信用分配，三种现有方案各有死穴：纯结果 RL 把终端成败平摊到所有轮、丢掉全败组；无折扣进度求和（$\gamma=1$）退化成平摊并被长停滞 episode 带偏基线；朴素折扣 $\Delta p$ 又会被“掉了再抓”的循环钻空子。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig_sec3_rl.png)

> 图解：Stage 3 多轮智能体 RL 与 FDPO。(a) 正向 shaping 严格门控在单调进度前沿 $m_t = \max_{s \le t} p_s$ 上，奖励真实阶段推进、惩罚回落、再抓期间给零循环奖励。(b–c) FDPO 救回被二值 RL 丢弃的有信息量的部分进度组，截断长时间无前沿推进的停滞（SCAH），并在轨迹平衡归一化下分配锐利的折扣轮次信用。

FDPO 不设 critic 网络，用两个机制解决全部三个失败模式：

1. **前沿门控折扣信用分配**：记 $m_{i,t} = \max_{0 \le s \le t} p_{i,s}$ 为单调高水位线，

$$
r_{i,t} = \mathbb{I}[t = T_i - 1]\, z_i + \beta \Bigl((m_{i,t+1} - m_{i,t}) + \min\bigl(0,\; p_{i,t+1} - p_{i,t}\bigr)\Bigr), \qquad G_{i,t} = \sum_{u=t}^{T_i-1} \gamma^{u-t}\, r_{i,u}
$$

只要进度没超过历史最高水位，$m_{i,t+1} - m_{i,t} = 0$，掉-再抓循环从每一轮起都是非正回报，而累计正 shaping 被 $\beta$ 封顶。纯二值任务上退化为 $G_{i,t} = (1+\beta)\gamma^{T_i - 1 - t} z_i$——简洁完成与果断终端动作拿尖锐指数信用；多阶段失败 rollout 中已完成的前段保留 $G_{i,t} > 0$，停滞的后段 $\le 0$。

2. **轨迹平衡归一化与自适应时域**：每条轨迹给等权重 $1/G$，

$$
\hat{A}_{i,t} = \frac{G_{i,t} - \mu_g}{\tilde{\sigma}_g}, \qquad \mu_g = \frac{1}{G}\sum_{i=1}^{G} \frac{1}{T_i}\sum_{t=0}^{T_i-1} G_{i,t}
$$

配 batch 下限 $\tilde{\sigma}_g = \max(\sigma_g,\; 0.5\,\sigma_{\text{batch}})$ 防噪声放大；再用自校准自适应时域（SCAH）截断 24 轮无前沿推进的停滞，同时自动豁免稀疏二值任务。

实际配置：$\gamma = 0.94$，$\beta = 0.5$，$G = 8$，$\epsilon_{-}=0.2$，$\epsilon_{+}=0.28$。理论上可证明：任何循环振荡从每个中间轮起回报 $\le 0$（循环免疫），且二值信用具有精确锐度与失败前缀保持性。

## 五、实验：五个问题，逐一回答

实验覆盖单臂/双臂闭环仿真（LIBERO、RoboDojo、RoboTwin 2.0、CALVIN）、两个 OOD 扰动基准（LIBERO-Plus / LIBERO-Pro）、16 个 VLM 基准（59,214 样本）、以及单卡 RTX 5090D 真机部署。

### 5.1 原生控制 vs 专用策略：9B 全面反超

无任何动作头参数和外部工具，SPAR-9B 在 LIBERO-2000 上零 CoT 拿到 **99.55%**（四个子套件 100.0 / 100.0 / 99.8 / 98.4），Think 模式 **99.15%**。参数量只有 1/3，却比 PEAR-27B（xhigh，74.4%）高 25.15pp，多阶段 Long 套件高 45.20pp（53.2% → 98.4%）；同时超过闭源 GPT-6 Astra Max（80.6%）和全部六个开源 VLA（91.65%–98.10%）。**在 RL 之前**，统一的 Co-SFT checkpoint 就已达 94.05%（Think）/ 90.75%（Fast）——证明 CPT + 回放验证 Co-SFT 解决了 RL-from-base 的冷启动瓶颈。

| 模型 | 参数量 | 动作头/推理模式 | LIBERO 四套件（Spatial/Object/Goal/Long） | LIBERO 均值 | LIBERO-Plus | LIBERO-Pro | VLM 16 基准 |
|---|---|---|---|---|---|---|---|
| GPT-6 Astra（Max） | 闭源 | Max | 82.6 / 82.2 / 80.2 / 77.4 | 80.6 | — | — | — |
| $\pi_{0.5}$ | 3B+专家 | Flow | 98.8 / 98.2 / 98.0 / 92.4 | 96.90 | 85.70 | 53.30 | 崩溃 |
| StarVLA-GR00T | 3B+DiT | Flow | 98.6 / 99.4 / 95.4 / 92.0 | 96.35 | 74.64 | 43.96 | 16.98 |
| Xiaomi-Robotics-0 | 4.7B | 16L Flow DiT | 98.4 / 99.6 / 98.6 / 95.8 | 98.10 | 82.07 | 49.67 | 3.16 |
| Qwen3.8-27B-PEAR（xhigh） | 27B | xhigh（3.23K tok） | 85.8 / 97.0 / 61.4 / 53.2 | 74.4 | 62.2 | 62.1 | 69.82 |
| SPAR-9B Co-SFT（Fast） | 9B | 0-CoT | 95.8 / 97.4 / 93.0 / 76.8 | 90.75 | 78.91 | 68.86 | 73.09 |
| **SPAR-9B（Fast，本文）** | **9B** | **0-CoT** | **100.0 / 100.0 / 99.8 / 98.4** | **99.55** | 89.64 | **80.25** | 73.00 |
| **SPAR-9B（Think，本文）** | **9B** | **CoT** | 99.4 / **100.0** / 99.6 / 97.6 | 99.15 | **89.71** | 78.11 | **73.25** |

KL 锚定的多轮 RL 把闭环精度从 Co-SFT 单调抬升（Fast 90.75% → 99.55%），消掉 95.1% 的残余失败，VLM 不降反升（+5.09pp）；还把平均 episode 长度压缩 25.9%（57.5 → 42.6 轮）——在线 RL 剪掉了抓取与放置边界附近的犹豫微调。

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig4_rl_progression.png)

> 图解：LIBERO-2000 上的多轮 RL 规模化与细粒度 OOD 鲁棒性。(a) KL 正则在线 RL 把 SPAR-9B 从统一 Co-SFT 单调推到 99.55%（Fast）与 99.15%（Think），超过专用 VLA、GPT-6 Astra 和 PEAR-27B。(b) 六个 OOD 扰动轴上，97–98% 分布内 VLA 在组合式 Pro:Task 与空间 Pro:Swap 上崩溃，而 SPAR 在所有扰动上保持均衡。

### 5.2 动作头 VLA 的 OOD 天花板与 VLM 遗忘审计

近 98% 的分布内饱和掩盖了严重的脆弱记忆：**所有 VLA 在 LIBERO-Pro 上撞 44.0%–53.3% 的天花板**，交换目标物体位置后掉到 0.0%–20.8%（Pro:Swap：StarVLA-OFT/GR00T 直接 0.0%），重述任务指令后掉到 0.8%–18.6%（Pro:Task）。原因是连续回归和 flow 头把视觉 patch 坐标直接映射为开环轨迹块，没有语义 grounding，换位置就触发记熟的轨迹。

![Figure 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig_vla_vlm_collapse.png)

> 图解：专用 VLA、基础 VLA、SFT-only RUA 的 OOD 天花板与灾难性 VLM 遗忘。(a) 六个 LIBERO 评测 VLA 全部停在 53.3% OOD 与 17.0% VLM 保持以下，纯 RL 的 PEAR-27B 在低 CoT 下掉 43.6pp。(b–c) 大规模预训练/MoT 基础 VLA（2 万–10 万+ 小时）与 SFT-only 的 OpenETA-27B 都存在严重 VLM 退化与 2D 指向崩溃，而 SPAR 在 9B 和 27B 两个尺度上都增强了多模态 grounding。

更扎眼的是多模态审计（59,214 样本）：

- **渐进式两阶段侵蚀**：Xiaomi-Robotics-0 的 Stage-1 VLA 预训练把 VLM 从 65.05% 打到 43.94%（2D 指向 67.84% → 17.73%），Stage-2 LIBERO 微调后整个骨干崩到 3.16%（14 个视觉基准全 0）；
- **规模与 MoT 解耦救不了 2D 指向**：LingBot-VLA v1/v2 练了 2 万–6 万小时仍掉到 3.70%/2.99%；连隔离动作专家的 MoT（Xiaomi-Robotics-1，10 万+ 小时；HY-VLA-0.5）也掉到 31.97%（-33.08pp）和 4.07%（-52.27pp），2D 指向崩到 5.24% 和 0.00%；
- **无 VLM 共训的 SFT-only 原生智能体也会遗忘**：OpenETA-27B 从 70.67% 单调退化到 59.10%（-11.57pp），比小 3 倍的 SPAR-9B 还差 13.9–14.2pp；匹配算力评测下每 episode 平均 834 秒（33.5K token），而 SPAR-9B 是 **19.6 秒（1.3K token，快 42.6–85.1 倍）**，标准预算下 99.55%。

相比之下，SPAR 靠原生 token 空间控制 + 联合预训练/共训 SFT，LIBERO-Plus 89.71%（Think）/ 89.64%（Fast），LIBERO-Pro 80.25%（Fast，比 $\pi_{0.5}$ 高 27.0pp、比 PEAR-27B 高 18.2pp），16 基准 VLM 73.09% → 73.00%–73.25%，2D 指向 77.9%–78.4%，且 16 个单项基准赢 15 个、JSON 动作泄漏 0.0%。同管线扩到 27B（SPAR-27B）后 VLM 达 76.85%（+6.18pp），赢 PEAR-27B Final 6.28pp，16/16 全胜。

### 5.3 把 System 2 内化进 System 1：CoT 设计与零 CoT 控制

之前 RUA 依赖数千 token 测试时草稿，是因为骨干权重里没有手眼几何；GPT-6 Astra 从 Max 降到 Medium 掉 31.3pp，PEAR-27B 从 xhigh 降到 low 崩 43.6–52.5pp。SPAR 直接把思考**整个关掉**（0 CoT token，`<think>\n\n</think>` 后直接出 JSON），结果零 CoT 快模式反而更强：LIBERO 99.55% vs Think 99.15%，LIBERO-Pro 80.25% vs 78.11%，Plus 几乎打平；在 60–180 轮的双臂 RoboDojo-2 上零 CoT 更是领先 9.76pp（60.67% vs 50.91%）——省掉逐轮文本避免了长多相机历史的上下文稀释。

![Figure 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig_cot_ablation.png)

> 图解：测试时 CoT 敏感度、延迟代价与 SFT 推理格式设计。(a–b) 降低测试时推理量让 GPT-6 Astra 与 PEAR-27B 崩溃 31–53pp，满预算又是数秒延迟；SPAR-9B 以 0 CoT token 拿到 99.55% LIBERO 与 80.25% LIBERO-Pro（单卡 5090D 上 92.0ms/步）。(c–d) 受控 7 套件 Co-SFT 下，紧凑运动学短 CoT（约 22 tok/轮）在 Think 与零 CoT 评测中都胜过冗长视觉散文（约 70 tok/轮）与 0% CoT 训练。

那么 SFT 阶段的 CoT 该长什么样？受控对比（相同数据、相同配方）给出明确答案：

| 机器人 CoT 方案 | 平均 CoT 长度 | Think：LIBERO / Plus / Pro | 零 CoT：LIBERO / Plus / Pro | RoboTwin 2.0 | Dojo-2 | VLM 16 基准 |
|---|---|---|---|---|---|---|
| 冗长视觉长 CoT | ~70 tok | 70.60 / 57.86 / 56.64 | 80.10 / 66.00 / 60.15 | 31.00 | 18.90 | 72.46 |
| 0% 机器人 CoT（纯动作） | 0 tok | N/A | 68.12 / 56.14 / 48.41 | 37.00 | 44.21 | 71.57 |
| **紧凑运动学短 CoT（本文）** | **~22 tok** | **93.90 / 80.29 / 68.09** | **87.00 / 74.64 / 64.12** | **44.00** | **60.67** | 71.93 |

- **冗长视觉散文会稀释动作监督**：每轮 3–4 句定性描述保住了文笔类 VLM 分数（72.46%），但淹没了低 token JSON 坐标梯度，还缺度量步长，导致接近目标时犹豫（失败 episode 平均 119.7 轮）；测试时**关掉**它的散文思考，LIBERO 反而 +9.5pp。
- **完全去掉 CoT 牺牲长时域结构**：VLM 分保住了，但零 CoT 泛化掉 15.7–18.9pp，Long 套件掉 31.6pp。
- **紧凑运动学 CoT 把阶段与度量结构内化进权重**：每轮约 22 个 token，锚定任务阶段、$\Delta$EEF 方向/幅值、夹爪切换，既避免梯度稀释又组织中间表征，甚至**提升零 CoT 测试时表现**（87.00% LIBERO、60.67% RoboDojo-2）。

同一个 LIBERO-Object 回合里三种格式的对比很说明问题：冗长版写 "I lower my arm with a smaller negative y shift..."（无数字）；紧凑版写 "Stage: approach target (4/17). arm large move right/down (-0.2,-2.0,-6.9), keep gripper open."；零 CoT 直接吐 `{"arm": {"x": -0.2, ...}, "gripper": {"width": 0}}`。

### 5.4 RoboDojo 双臂控制 RL：FDPO 的单变量对照

为隔离信用分配机制，二值 RL（DAPO）、无折扣进度 RL（Neso）与 FDPO 从**同一个**零 CoT Co-SFT checkpoint 出发（RoboDojo-2 51.83%），在同一 7 任务双臂池上训练（0% LIBERO/VLM 回放，128 并行 Isaac Sim 环境，$G=8$），匹配梯度步数与约 11.4 小时算力预算：

| 方法 / checkpoint | 耗时 | RoboDojo-2（Align / Pickup / 均值 / 未见布局） | 7-Task | 5-Hard | VLM 16 基准 |
|---|---|---|---|---|---|
| PEAR-27B（Final，xhigh） | — | 78.8 / 71.2 / 75.0 / 70.64 | 19.7 | 1.00 | 70.57 |
| Pre-RL SFT 起点 | 0h | 63.64 / 39.88 / 51.83 / 55.05 | 15.7 | 3.50 | 72.46 |
| + Progress RL（Neso，Step 30） | 6.1h | 87.88 / 63.58 / 75.84 / 74.31 | 27.4 | 6.15 | 72.59 |
| + Binary RL（DAPO，Step 30） | 11.4h | 90.91 / 70.99 / 81.04 / 83.49 | 30.3 | 12.17 | 72.53 |
| + FDPO（Step 30） | 8.4h | 89.70 / 78.40 / 84.10 / 84.40 | **33.3** | 14.47 | 72.44 |
| **+ FDPO（Step 40）** | **11.0h** | **94.55 / 80.25 / 87.46 / 88.07** | 25.8 | **16.00** | 72.75 |

三个机制结论：(1) **收敛更快、双臂上限更高**——Step 30 时 FDPO 用 8.4 小时达 84.10%，比 Binary RL 快 26% 时间还更高，比 Progress RL 高 8.26pp；预算内爬到 87.46%，比 PEAR-27B（75.0%，3 倍参数、每轮 3.23K token）高 12.46pp。去掉 SCAH 会让平均 rollout 长度从 28.0 膨胀到 55.2 轮（更新慢 2.16 倍）。(2) **多阶段技能涌现而无进度黑客**：进度 RL 在 81.04% 触顶后随长停滞 episode 扭曲基线而回落；FDPO 在未见布局（88.07% vs 83.49%）与 200 episode 的 5-Hard（16.00%，4.6 倍于 Pre-RL、16 倍于 PEAR-27B）上领先，解锁了 Pre-RL 零成功率的任务（Stack Blocks 0.0% → 8.0%）。(3) **形态通用的零样本迁移**：只在双臂 ARX 任务上训 RL，却正向迁移到单臂 LIBERO-2000（87.20% → 89.30%）、Plus（73.93% → 79.96%）、Pro（64.03% → 67.34%）——闭环接触恢复与空间精度是跨本体通用的。

![Figure 10](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig_robodojo_rl.png)

> 图解：RoboDojo 双臂上 Binary RL、Progress RL 与 FDPO 的受控对比。(a–b) 从同一零 CoT SFT checkpoint 出发，FDPO 在 11.0 小时内达 RoboDojo-2 的 87.46%（比两个基线高 6.4pp，Pickup 高 9.3pp），去掉 SCAH 则收敛变慢。(c–d) FDPO 在未见布局与多阶段难技能上领先，并零样本正向迁移到单臂 LIBERO、OOD 套件与 16 基准 VLM。

**规模化到全 54 任务 RoboDojo 与 27B**：从 46 任务统一 Co-SFT checkpoint 初始化做多任务双臂 FDPO（0% LIBERO/RoboTwin/VLM 回放），9B 把 Full-2.1K 未见布局翻倍到 **12.27%（24/54 任务非零，2.95 倍 PEAR-27B）**，RoboDojo-2 未见布局 92.00%，5-Hard 37.69%（37.7 倍 PEAR-27B），并零样本提升 LIBERO-2000 到 94.05%；同管线换 Qwen3.8-27B（SPAR-27B）后 **16.20%（26/54，3.89 倍 PEAR-27B），5-Hard 69.50%（69.5 倍，Cover Blocks 98.0%）**，LIBERO-2000 94.69%，VLM 76.85%。值得注意的是 RL 前 SPAR-27B Co-SFT 就已 11.90%（20/54）——还没做 RL 就已是 PEAR-27B 训后分数的 2.86 倍。

![Figure 11](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig6_qualitative_rollouts.png)

> 图解：闭环仿真 rollout 与统一 sim-to-real 多相机接口。零 CoT SPAR-9B 在未见 RoboDojo 布局上执行接触丰富的双臂工具清扫（上），以及多阶段 LIBERO-Long 操作（左下），与真机双臂站（右下）共享完全相同的多相机 RGB + JSON $\Delta$EEF 接口。

### 5.5 全流程归因：每一步都算数

消融实验给出三个干净的因果结论：

![Figure 12](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig3_cpt_sft_scaling.png)

> 图解：具身 CPT、VLM 协同监督与多源 SFT 的因果归因。(a) 匹配约 440 亿联合 CPT token 预算下，Stage 2 向 3 相机双臂平台对齐的运动学退火带来 RoboDojo-2 上 +14.6pp。(b) 纯动作 SFT 触发严重 2D 指向遗忘（-44.4pp），而 VLM Co-SFT + RL 在四大能力组上全面超过 Base。(c) 跨 7 套件共训比单域 SFT 正向迁移 +22.0pp。

1. **具身 CPT 增强原始 VLM grounding，运动学退火解锁双臂精度**：交错 35% 机器人 + 65% VLM 的 CPT 在 SFT 前就把 16 基准 VLM 从 68.16% 抬到 70.71%–70.94%；但下游控制的关键是课程结构而非 token 量——均匀全池 CPT 从约 310 亿扩到约 440 亿 token，RoboDojo-2 纹丝不动（46.04%），而 Stage 2 退火对齐双臂平台直接 +14.63pp 到 60.67%。
2. **VLM 协同监督消除 2D 指向遗忘，还反哺运动控制**：纯动作 SFT 保住文本问答却让 2D 指向崩 44.4pp（RoboRefIt 86.42% → 21.55%）；具身 CPT 缓冲了一半（→ 63.71%）；只共训 8% VLM token 就完全消除遗忘（71.55%），同时 LIBERO-2000 反而 +10.65pp（73.20% → 83.85%）。最终 SPAR-9B（Think，post-RL）73.25%，Where2Place +16.0pp、RoboVQA +11.8pp。
3. **多源协同、46 任务扩展与离线损失排名反转**：单域 SFT 无 CPT 只有 4.57%，加两阶段 CPT 跳到 38.72%（8.5 倍），再与另外 6 个套件共训 +21.95pp 到 60.67%；大规模 SFT 替代不了具身 CPT（46 任务 Co-SFT 从 Base 初始化全面落后）；均衡与双臂加权两个 checkpoint 做 50/50 权重平均得到统一的 SPAR-9B Co-SFT。最有趣的现象是**离线 token 损失与闭环成功率的严格排名反转**：单域 RoboDojo SFT 验证损失更低（0.0728 vs 0.0870），但实机物理上差 21.95pp——单域模仿过拟合动作语法，多域共训正则化了恢复行为。

### 5.6 边缘推理与真机部署：把 9B 塞进实时控制环

在消费级 RTX 5090D（24GB）上跑 9B 多模态模型做物理闭环，要解三个结构性错位：多相机轮次带来的 $O(T^2)$ 预填充增长、JSON token 解码的显存带宽瓶颈、混合线性注意力状态量化后的舍入漂移累积。

![Figure 13](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig_sec4_system_arch.png)

> 图解：单卡混合边缘推理架构与物理控制环。(a) 定长 Gated DeltaNet 循环状态快照与分页全注意力 KV 块在回合边界对齐，配合锚定周期视觉压缩（$M=8, W=6$），每个控制轮只预填充最新相机轮。(b) 有状态的循环/注意力块保持 FP8/BF16，无状态 SwiGLU MLP（占 67% 权重）用标定 4-bit FP4，全部融进单个常驻 C++/CUDA megakernel。(c) BPE 安全的 JSON 头预填充与零参数后缀树投机，把 14-DoF $\Delta$EEF 设定点直接流给机器人控制器。

对应四个协同设计：

- **混合循环–KV 前缀缓存 + 锚定视觉压缩**：消费级工作站没有 NVLink，多卡张量并行每层都要走 PCIe，单卡反而更快。标准服务引擎因循环层没有 token 索引的 KV 表而对混合模型禁用前缀缓存；SPAR 把 24 层 Gated DeltaNet 的定长循环状态快照与 8 层全注意力的分页 KV 块在回合边界对齐，每轮只预填充最新观测。长 episode（40–180+ 轮）上，保留 Turn-0 全局场景锚点 + 最近 $W=6$ 轮视觉，每 $M=8$ 步把旧轮压缩成轻量状态-动作文本，把活跃上下文压到 15K token 以下。
- **Schema 对齐预填充 + 零参数投机解码**：零 CoT 下逐 token 解码 50–100 个 JSON token 是带宽瓶颈。引擎先确定性预填充固定 JSON 头直到坐标冒号前（停在负号 BPE 编码完整处），保证 100% 合法 JSON；又因连续轮次间 70% 以上的 JSON 键与分隔符重复，用在线 episode 后缀树 drafter 一次提议多 token，单趟并行验证。
- **状态保护混合量化 + 常驻 megakernel 融合**：统一 4-bit 量化的微小逐步舍入误差会在循环状态里累积，闭环操作退化（尽管单步开环误差可忽略）。因此有状态的循环/注意力块保持 FP8/BF16，只把无状态 SwiGLU MLP（67% 参数）量化到标定 4-bit，32 层混合骨干加并行投机验证全部融进单个常驻 megakernel，驻留 7.8GiB。

叠加效果（对照双卡 BF16 HTTP 基线 1822.9ms）：9B 三套件平均延迟 **148.7ms（$12.26\times$ 提速、$24.5\times$ 每卡效率、开环 MAE = 0.000）**，LIBERO P50 **92.0ms（$>10$Hz）**，双臂套件 175–176ms；第 40 轮延迟稳定在 111.7ms。27B 变体双卡混合 FP4/FP8 压到 444.2ms（$4.48\times$），单卡（$2.7\times$ 循环状态压缩，整模型 19.7GiB 塞进一张 24GB 卡）551.8ms（$3.61\times$ / $14.4\times$ 每卡）。

| 推理栈阶段 | 卡数 | 精度/显存 | 三套件均值 (ms) | LIBERO P50 | 提速（每卡） | 开环 MAE |
|---|---|---|---|---|---|---|
| 双卡 HTTP 基线 | 2 | BF16 | 1822.9 | 919.8 | 1.00×（1.0×） | 参考（61% JSON） |
| + 单卡与混合缓存 | 1 | BF16（17.6GiB） | 1537.6 | 986.2 | 1.19×（2.4×） | 0.000 |
| + 学习式 MTP drafter | 1 | 选择性 FP8 | 668.7 | 519.2 | 2.73×（5.5×） | 0.000 |
| + 后缀投机解码 | 1 | BF16（17.6GiB） | 328.8 | 259.8 | 5.54×（11.1×） | 0.000 |
| + 选择性 FP8 | 1 | FP8（11.4GiB） | 264.7 | 233.5 | 6.89×（13.8×） | 0.000 |
| + 标定 4-bit MLP | 1 | 混合 FP4/BF16 | 247.4 | 212.2 | 7.37×（14.7×） | 0.000 |
| + ViT CUDA Graph | 1 | 混合 FP4/FP8 | 231.6 | 165.3 | 7.87×（15.7×） | 0.000 |
| **+ 常驻 Megakernel（本文）** | **1** | **混合 FP4/FP8（7.8GiB）** | **148.7** | **92.0** | **12.26×（24.5×）** | **0.000** |

![Figure 14](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig5_system_5090d.png)

> 图解：RTX 5090D 上的延迟压缩、40 轮稳定性与 10,000 episode 闭环量化审计。(a) 渐进协同设计把三套件延迟压缩 $12.3\times$ 到 148.7ms（LIBERO 92.0ms）。(b) 混合前缀缓存与周期视觉压缩让第 40 轮延迟稳定在 111.7ms。(c) 10,000 条 LIBERO-2000 rollout 上，7.8GiB GDN 保护 megakernel 以 97.80% 领先所有量化档（156.3ms P50，$10.9\times$ 提速），消除统一 4-bit 循环漂移。

10,000 条 episode 的闭环审计还揭示了一个“双重 RL–推理协同”：闭环视觉恢复训练让策略对量化噪声更鲁棒（同一 megakernel 上 86.40% → 97.80%），GDN 状态保护把相对 BF16 的残余量化误差再砍 $2.06\times$；post-RL 动作熵坍缩消除了 greedy 停滞，使得 $T=0.0$ 确定性解码也能跑 98.00%（151.5ms）。真机侧，AgileX Piper 双臂站（3 相机 14-DoF）P50 267.9–292.9ms（$\le 0.52$mm MAE vs BF16），加上 YAM 双臂与 SO-101 单臂站，跑的都是与仿真完全相同的 JSON $\Delta$EEF 接口。

逐轮闭环执行解锁了开环 chunk VLA 不可能有的反应式行为：双臂**协商与推挤**（涌现 Hover-Yield 避碰、跨中线两段式转块、闭口平扫，122–186 轮彩虹排序与拼 MEITUAN 字母）、**自主滑移恢复**（三明治装配中生菜抓空后重新张开夹爪再抓）、**视觉放置误差自纠正**（抬升到 5.8cm 时发现方块 M 卡在托盘边沿，自主下降重抓归位）、以及**零样本未见顺序组合泛化**（只训过 MEITUAN 拼写，见到“拼 T-I-M-E”的指令会绕过 M 先抓 T，双臂流水预取 I 和 E）。

![Figure 15](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig_realworld_rollouts_3task.png)

> 图解：真机双臂 AgileX Piper 上的零 CoT SPAR-9B 多任务闭环 rollout 与 14-DoF 夹爪遥测。(a) 彩虹排序（122 轮，349ms/轮）：严格 R-O-Y-G-B 顺序，2 次涌现的 Hover-Yield 避碰、闭口清扫与自动归位。(b) 三明治装配（97 轮）：T08 滑移 → T13 空爪重开 → T17 重抓的自主恢复。(c) 拼字（186 轮）：双臂交接、跨中线 Rotate-Stage、5 次平推。

![Figure 16](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig_realworld_self_correction_and_ood_time.png)

> 图解：零 CoT SPAR-9B 的涌现物理泛化。(a) 闭环放置误差恢复（36 轮）：偏心释放让方块 M 卡在高托盘边沿，模型在抬升中视觉发现错误，自主下降重抓并归位。(b) 零样本未见顺序拼字（T-I-M-E，137 轮，训练中从未见过 TIME）：打破训练顺序先验，绕过 M 先抓 T，右臂预取 I 的同时安放 T，再按新顺序抓 M，最后取 E 送往 4 号槽。

附录还给出了完整超参表（三阶段的并行拓扑、学习率、RL 裁剪与 FDPO 超参）、278K 长上下文训练的四个无损优化（把 MFU 从 0.157 拉到 0.271、SFT 吞吐 +62.8%）、统一系统提示模板、共训样例画廊、长短 CoT 多轮轨迹对比，以及 FDPO 两条命题的完整证明（严格振荡免疫与精确二值锐度）。

![Figure 17](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig_appendix_samples.png)

> 图解：六类机器人与 VLM 共训类别的代表性训练样本：机器人 EEF 视觉 IDM（BridgeData V2）、多相机控制（LIBERO）、具身第一视角规划（EgoPlan-IT）、多帧操作 VQA（RoboVQA）、归一化 $[0,1000]$ 2D 指向（PixMo-Points）与指代表达 grounding（RefCOCOg）、3D 相对深度（OpenSpatial）、图表推理（ChartQA）与纯文本锚点。

![Figure 18](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Scaling-Native-Robot-Control-in-Foundation-Models-from-Pre-Training-to-Real-Time-Deployment/figures/fig_appendix_cot.png)

> 图解：冗长视觉长 CoT 与紧凑运动学短 CoT 的多轮对比。在相同的 LIBERO-Object / LIBERO-Goal episode 上，冗长散文重复定性描述而无度量幅值，紧凑 CoT 用 18–28 个 token 锚定阶段、度量 $\Delta$EEF 位移与朝向；同一紧凑 schema 可平移到 14-DoF 双臂 RoboTwin 2.0 与真机 BridgeData V2。

## 六、总结与展望

SPAR 证明了“原生 VLM 通用性”与“快速反应式运动控制”之间的所谓 trade-off，其实只是**训练流程不完整的人造产物**——把具身预训练与后训练规模化，就能把原本依赖慢思考（System 2）的空间推理，内化进快思考（System 1）的基础模型权重。核心要点回顾：

- **协议层**：无工具链的 CUA 式控制协议，把多轮操作建模为原生多模态对话，输出宏 $\Delta$EEF JSON 设定点由标准 IK/阻抗控制器跟踪，单/双臂、仿真/真机共用一套接口。
- **数据层**：四阶段物理设定点引擎（$SO(3)$ 解卷绕、弦长分段、夹爪对齐、闭环回放验证），把约 50 万条真机轨迹与 7 个仿真套件统一成回放验证的对话语料（约 160 亿独有机器人 token）。
- **训练层**：约 450 亿 token 联合 CPT（35% 机器人 + 65% VLM + 两阶段运动学退火）→ 278K 上下文多源 + VLM 协同 SFT（8% VLM 共训即消除 2D 指向遗忘并反哺控制）→ KL 正则多轮 RL，FDPO 用前沿门控折扣信用统一二值与进度任务、免疫掉-再抓黑客。
- **结果层**：9B 在 LIBERO-2000 零 CoT 99.55% / Think 99.15%，LIBERO-Pro 80.25% 打破动作头 VLA 的天花板，16 基准 VLM 反升 +5.09pp；27B 把 54 任务 RoboDojo 推到 16.20%（3.89 倍 PEAR-27B）；单卡 RTX 5090D 上 92.0ms/步（$12.3\times$ 提速）。
- **系统层**：混合循环–KV 前缀缓存、零参数后缀投机、状态保护混合量化与常驻 megakernel，把 9B（乃至 27B）塞进单张消费级显卡做实机闭环，并涌现出滑移恢复、放置自纠错与零样本顺序重组。

局限与方向同样清晰：力/触觉反馈与全身移动操作还是空白，更大骨干与更广的真机多本体语料值得继续 scale。当一个 9B 模型关掉思考、以 10Hz 的速率直接驱动双臂机器人的时候，“推理模型会思考但不会动手”的旧叙事，可能真的要翻篇了。

> 本文参考自 [Scaling Native Robot Control in Foundation Models from Pre-Training to Real-Time Deployment](http://arxiv.org/abs/2612.22941v1)