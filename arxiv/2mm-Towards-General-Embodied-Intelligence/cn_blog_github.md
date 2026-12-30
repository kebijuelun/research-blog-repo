# $\eta_0$-RL：纯仿真强化学习练出通用机器人智能体

让机器人把能力迁移到没见过的任务、环境和本体上，一直是具身智能的核心难题。主流做法依赖大量人类遥操作示范训练专用策略，但这类策略一旦遇到扰动就容易失效，也难以复用通用大模型本身的推理与编程能力。这篇工作提出的 $\eta_0$-RL 给出了一条截然不同的路线：把物理操作当作一个原生的智能体任务，让通用模型在代码工作区里通过感知、写代码和调工具闭环控制机器人，并且全程只在仿真中用可验证奖励做强化学习（RLVR），不用任何人类示范。基于 `Qwen3.8-27B` 训练出的通用 Robot-Use Agent（RUA），在 438 个任务的多仿真器评测套件上把成功率从 $11.2\%$ 提升到 $79.3\%$，在从未见过的 LIBERO-Pro 上达到 $82.2\%$，还能零样本直接部署到真实 Franka 机械臂和训练时完全没见过的双臂 AgileX PiPER 上。更有意思的是，具身训练不仅没有损伤通用智能，反而让空间推理和代码能力也跟着上涨了。

- 项目主页：https://openmoss.ai/OpenETA-RL/
- 代码仓库：https://github.com/OpenMOSS/OpenETA-RL

## 为什么要做 Robot-Use Agent：专用策略的天花板

当前具身智能的两条主流路线是 Vision-Language-Action（VLA）模型和 World-Action Models（WAMs）。它们把预训练多模态骨干网络微调成一个专用动作策略，直接从图像预测机器人动作。这条路线的短板在于，控制被绑定在专用策略里，骨干网络广博的世界知识和智能体能力没有被充分调动，遇到分布外扰动时性能掉得很厉害。论文举了一个很直观的例子：$\pi_{0.5}$ 在 LIBERO 上能拿到 $96.9\%$ 的成功率，到了加入扰动的 LIBERO-Pro 上就跌到 $53.0\%$。近期也有分析指出，条件动作分布本身相对紧凑，真正的瓶颈更多在上下文与状态理解，而不是动作解码本身。

另一条路线是 Robot-Use Agent（RUA）：像 3D 建模或视觉设计一样，把操作机器人当成一个开放的软件与推理问题。早期 RUA 用固定提示词流水线让 LLM/VLM 选技能、生成控制代码或空间约束（如 SayCan、Code as Policies、VoxPoser）；近年的多轮智能体框架则把交互式代码执行、感知工具和记忆结合起来。但这里有个两难：

- 一类工作（如 PyRUA-Lean Coder、AgenticRoboRL）给智能体套上一层 robotics 专用脚手架，内置预定义原语或可调用 VLA。冻结的外部规划器或原语限制了上限，定制脚手架也很难迁移到通用编程智能体框架（coding harness）。
- 另一类工作（如 PEAR、Neso-27B）走向极简，只暴露末端执行器命令接口，不给编程库，智能体能调用的底层控制能力有限。

$\eta_0$-RL 的选择是走中间道路：不预设固定解题路径，也不把模型锁死在高层原语里，而是给它一个透明、可检查的全栈机器人工作区，让强化学习去编排模型已有的感知、几何、编程和控制先验。解决了“用什么接口训练”的问题之后，下一个难题就是：在充满缺陷的仿真器里，怎么保证强化学习的奖励信号是可靠的，以及多轮长轨迹的离策略训练怎么稳住。

## 方法：透明沙盒、在线审计与稳定的多轮 RLVR

下面这张图给出了 $\eta_0$-RL 的整体方法框架，分为智能体接口、在线审计和强化学习优化三个部分。

![Figure: Overview of the $\eta_0$-RL method](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/fig3_method_handcrafted.png)

> 图解：$\eta_0$-RL 方法总览。(a) 基座模型 `Qwen3.8-27B` 在沙盒工作区中跨 5 个通用编程 harness 进行多轮交互，只通过 4 个轻量的 MCP 边界操作与仿真器通信；控制栈默认用稀疏的操作空间控制（OSC）路径点，但允许智能体按需切换控制器或编写 $100\,\mathrm{Hz}$ 的自定义闭环控制律。(b) 对结果有对有错（mixed-outcome）的轨迹组，依次做确定性验证、考虑推理力度的长度塑形、轮次级缺陷再平衡，以及无漂移的离策略更新。(c) 准入前和训练中的在线编程智能体负责审计“自以为完成”（believed-done）与实际验证不符的样本及失败轨迹，修补提示词、验证器、物理/SDK 缺陷并调整任务课程。

### 沙盒工作区与四个轻量 MCP 原语

智能体直接使用编程 harness 自带的文件和 Shell 工具（`bash`、`read`、`write`、`edit`）以及标准 Python 科学计算和机器人库，没有固定动作头，也没有定制工具大杂烩。内核级沙盒把智能体工作区和持有特权场景状态的持久仿真器进程隔离开，两者之间只通过 4 个有状态的 Model Context Protocol（MCP）原语通信。

这里有个很实用的工程设计：重的传感器数据不走 MCP 返回，而是直接写成工作区文件——渲染好的多视角图像、RGB-D 数组、相机标定参数、$100\,\mathrm{Hz}$ 本体感受轨迹都落在磁盘上。这样既不撑爆上下文，又能让智能体像工程师一样用 Python 去读日志、算误差、查碰撞。

| 原语 / 模块 | 核心能力与工作区契约 |
| --- | --- |
| `observe` | 采集多视角 RGB-D 帧（最高 $1024 \times 768$），把批量 2D 像素查询反投影成 3D 世界坐标；图像和相机清单保存到 `obs/`。 |
| `set_controller` | 切换控制模式（OSC、IK-PD、joint-PD 或自定义 Python 控制器），配置刚度/阻尼增益、零空间姿态、$z$ 轴柔顺力控和重力补偿，不推进仿真时间。 |
| `execute` | 执行末端位姿、关节目标、文件式关节路径点轨迹、双臂命令或自定义控制器目标；支持时长、单次刚度覆盖、力/位置停止条件；记录 $100\,\mathrm{Hz}$ 本体感受和腕部力/力矩（wrench）轨迹。 |
| `submit` | 结束本回合轨迹，交给离线确定性验证器评分，并记录智能体自己写的完成理由，供 believed-done 审计使用。 |
| `robot_sdk/` 与 `cuRobo` | 只读机器人规格、URDF/MJCF 几何（不含场景真值）、运动学与控制器工具，以及 `cuRobo` 的正/逆运动学（FK/IK）和无碰撞运动规划 API（支持 Python 库导入和 MCP 工具两种形式）。 |

在力觉安全方面，Franka Panda 系列套件（LIBERO、RoboCasa、RoboSuite）以 $100\,\mathrm{Hz}$ 暴露非特权的 6 轴腕部力/力矩数据。运行器有硬性冲击力保护，瞬时冲击超过 $125\,\mathrm{N}$ 直接中止；验证器还有持续接触力否决（veto），LIBERO 和 RoboSuite 阈值是 $115\,\mathrm{N}$，RoboCasa 在持续接触段上的阈值是 $150\,\mathrm{N}$。双臂 ALOHA-AgileX（RoboTwin 2.0）本身没有腕部力传感器，因此不提供 wrench 观测和力否决，只保留 $300\,\mathrm{N}$ 的运动保护阈值。

### 透明机器人栈与五 Harness 多样化

沙盒只隐藏仿真器内部实现、场景特权真值和评测器状态，机器人自身的资产全部以只读方式挂载到 `robot_sdk`：URDF/MJCF 几何、关节和力矩上限、坐标变换、原始 6 轴腕部 wrench 流（如果有）、宿主机控制器源代码都能看到。

控制深度也是分层的，默认是操作空间控制（OSC），但任务需要时智能体可以往下钻三层：

1. 用 `set_controller` 切换或调节控制模式（joint-PD、IK-PD、混合柔顺力控）。
2. 绕过内置插值器，直接合成带显式时间戳、频率、刚度覆盖和力/跟踪停止条件的 tick 级关节或笛卡尔轨迹。
3. 热加载自定义闭环控制律，在实时循环里直接操作完整雅可比矩阵、动力学矩阵和原始力反馈。此外还提供可选的 `cuRobo` 做无碰撞规划、可达性检查和批量 IK。

为了防止模型把某个特定智能体框架的“脾气”背下来，训练均匀地横跨 5 个开源编程 harness：`pi`、`kimi_code`、`codex`、`opencode` 和 `deepseek_harness`。不改 harness 核心逻辑，只通过配置关闭跨回合记忆、联网/多智能体工具和侧路 LLM 调用，并调节各自的上下文压缩（context compaction）。训练中还对 MCP schema 变体和提示词模板做随机化，对只读验证器条件和 `cuRobo` 做随机丢弃（dropout），并在 Python 库导入与 MCP 工具调用之间切换 `cuRobo` 的暴露形式。

### 闭环环境审计：解决“自以为完成”的奖励腐坏

现成的操作基准（比如 LIBERO）大多只给一个二值验证器，直接拿来跑 RLVR 会遇到两类奖励腐坏：一是提示词和验证器之间的鸿沟（prompt-verifier gap），惩罚了正确解法或奖励了投机取巧的捷径；二是仿真物理缺陷，让合理的动作直接失效。更麻烦的是，随着策略变强，新的漏洞和边界情况会不断冒出来，所以审计必须是准入前和在线训练持续进行的。

在任务准入 RL 池之前，作者先用当前策略 rollout，再派编程智能体检查仿真设置和失败轨迹。一个关键的抓手是强制要求 `submit` 附带一段简短的完成理由：当智能体根据传感器证据判断目标已达成（believed-done），却被验证器判失败时，这个高 mismatch 率的任务就优先进入审计队列。审计智能体负责把含糊的提示词和验证逻辑对齐（工作区里也会挂载只读验证器条件作为对照）、收紧过于宽松的验证器，并修复物理 bug。正式训练期间，编程智能体也会定期巡检实时 rollout，修补新暴露的物理/验证器缺陷、改进 `robot_sdk` 工具、标记重复循环等行为病态，并调整任务采样权重。

下面这张表展示了三种评测设置在一个具体任务上的精确差别，以及作者是怎么在不泄露操作技巧的前提下消除歧义的。

| 设置 / 任务 | 策略可见的工作区输入或提示词变化 |
| --- | --- |
| **(a) `robotwin:open_microwave` 三种设置对比** | |
| Raw Prompt | 原始指令（“Open the microwave.”）+ 标准双臂本体与碰撞保护规则；移除验证器文件（`success_criteria.json`、`task_checker.py`）。 |
| Audited Prompt | 与 Raw Prompt 相同的工作区，只把隐藏的关节开合阈值说清楚：“沿铰链弧线把微波炉门拉开至少 $60\%$（$\ge 60\%$）的门开启行程”。 |
| Audited + Criteria | 与 Audited Prompt 指令相同，外加 `Acceptance Criteria` 摘要和只读的 `task_checker.py`，其中暴露 `open_microwave.check_success`（`qpos[0] >= limits[0][1] * 0.6`）。 |
| **(b) 其他跨基准 Raw $\to$ Audited 消歧示例** | |
| RoboCasa `OpenToasterOvenDoor` / `SlideToasterOvenRack` | “打开烤面包机烤箱门” / “拉出烤箱架” $\to$ 明确隐藏行程截止条件：门“开到 $\ge 90\%$”，架子“拉出 $\ge 95\%$（或推入到剩余 $\le 5\%$）”。 |
| RoboTwin 2.0 `blocks_ranking_rgb` | “把三个方块从左到右按红、绿、蓝排序” $\to$ 明确参考系、隐式间距和松手终态：“从左（$-X$）到右（$+X$）严格按红 $\to$ 绿 $\to$ 蓝（相邻方块在 $Y$ 方向相差 $<3\,\mathrm{cm}$、$X$ 方向相差 $<13\,\mathrm{cm}$），然后同时打开两个夹爪”。 |
| RoboCasa `TurnSinkSpout` | “把水槽出水口转到右边” $\to$ 区分部件（可旋转出水口，不是水流开关）、参考系（从台面正前方面对水槽看）和角度阈值（向目标侧偏转 $\ge 30^\circ$，即 $\pi/6\,\mathrm{rad}$）。 |

可以看到，Audited Prompt 只澄清阈值、坐标系、目标部件和释放条件，完全不提供抓取点或轨迹提示。这一点在后文消融实验里非常关键。

### 异步多轮 RLVR：奖励、信用分配与离策略目标

智能体任务的时长是重尾分布，有的回合几分钟就结束，有的要跑很久，同步采样会被最慢的“拖油瓶”卡住。$\eta_0$-RL 用 vLLM worker 异步生成 rollout，允许落后学习器最多 $4$ 个优化步。每次更新收集 $|\mathcal{B}|=64$ 个结果有对有错的组（每组 $G=8$ 条回合，即 $512$ 条轨迹，组内任务、harness、接口变体和推理力度 $b_g \in \{\texttt{low}, \texttt{medium}, \texttt{xhigh}\}$ 都匹配），过滤全对和全错的组。在线审计还会动态调任务采样权重：把活跃通过率维持在 $50\%\text{--}60\%$ 的高信息量区间，熟练的任务降权、难任务加权；$0\%$ 通过率的任务先暂停采样，等跨任务迁移把它们带到 $10\%\text{--}20\%$ 再加回来。

奖励方面，审计后的验证器输出二值结果 $v_e \in \{0,1\}$，同时考核任务完成和物理安全否决。为了抑制废话连篇，又不打击难题上的探索，作者采用只对通过样本生效、按推理力度调节的长度惩罚，并加上多通过门槛（$|P_g| \ge 2$，$P_g$ 为组内通过集合）：

$$
r_e = v_e\left(1 - \mathbf{1}\!\left[|P_g|\ge 2\right]\min\left(0.10,\; k(b_g)\,\frac{T_{\mathrm{eff}}(e)}{\bar{T}_g}\right)\right)
$$

其中 $k(b_g)$ 随推理力度升高每档减半，取值为 $\{0.025, 0.0125, 0.00625\}$（对应 low / medium / xhigh）。有效 token 成本 $T_{\mathrm{eff}}(e) = L_{\mathrm{think}} + L_{\mathrm{tool}} + 5\,L_{\mathrm{content/handoff}}$，也就是面向用户的内容和上下文交接摘要的权重是思考与工具调用 token 的 $5$ 倍（$1:1:5$），$\bar{T}_g$ 是通过样本中位数，惩罚上限封死在 $0.10$。从 $r_e$ 计算均值中心化的组优势 $A_e = r_e - \frac{1}{G}\sum_{e'\in E_g} r_{e'}$。

另一个值得注意的细节是轮次级信用修正。整条轨迹过了，不代表每一轮都干净——成功的回合里也可能夹着没闭合的思考块、特殊标签泄漏、原地复读，或者在上下文压缩期间乱发工具调用。作者借用 MiMo-V2.6 的符号感知、质量守恒段落再平衡（$A_e \mapsto \tilde{A}_{e,t}$）：在被标记为有缺陷的轮次上，把正优势清零、负优势放大 $\kappa=1.5$ 倍，同时缩放干净 token 的优势，保持整组正负优势总量不变，再对严重复读和压缩轮次无效调用做门控。

最终优化的损失函数如下（按回合长度归一化，不加标准差缩放，也不加显式 KL 惩罚或熵奖励）：

$$
\mathcal{L}(\theta) = \frac{1}{|E|}\sum_{e \in E}\frac{1}{L_e}\sum_{t=1}^{N_e} m_{e,t}\,\tilde{A}_{e,t}
\left[
-w_{e,t}(a_{e,t})\log p_\theta(a_{e,t}\mid s_{e,t})
+ \mathbb{E}_{v\sim q(\cdot\mid s_{e,t})}\left[w_{e,t}(v)\log p_\theta(v\mid s_{e,t})\right]
\right]
$$

其中 $m_{e,t}\in\{0,1\}$ 只保留 assistant 输出的 token（$L_e=\sum_{t=1}^{N_e} m_{e,t}$），$p_\theta$ 和 $q$ 分别是当前学习器策略和已经落后的 rollout 策略。截断重要性采样（TIS）权重为 $w_{e,t}(v)=\mathrm{sg}\bigl(\min(p_\theta(v\mid s_{e,t})/q(v\mid s_{e,t}),\, C_{\mathrm{TIS}})\bigr)$，截断阈值 $C_{\mathrm{TIS}}=2.0$，$\mathrm{sg}$ 表示停止梯度（stop-gradient）。

为什么后面还要减一项期望？这是典型的 score centering（分数中心化）技巧。单侧截断（capped ratio）虽然压住了离策略方差，但破坏了未截断重要性采样的恒等式 $\mathbb{E}_{v\sim q}[w_{e,t}(v)\nabla_\theta \log p_\theta(v\mid s_{e,t})] = 0$，产生一种与奖励无关的梯度漂移。减去在 $q$ 下对 $w \log p_\theta$ 的期望，正好把这项漂移抵消掉。

附录里还给出了工程上如何不算全词表就把这个期望算准的推导。在上下文 $s$ 下取采样器概率最高的 top-$32$ token 集合 $H$，记 $q_v = q(v\mid s)$、$p_v = p_\theta(v\mid s)$，头部概率质量 $q_{\mathrm{mass}}=\sum_{v\in H} q_v$、$p_{\mathrm{mass}}=\sum_{v\in H} p_v$，尾部比值 $\rho_{\mathrm{tail}} = \max(1-q_{\mathrm{mass}},10^{-6}) / \max(1-p_{\mathrm{mass}},10^{-6})$。未记录的尾部用统一的 TIS 权重因子 $\alpha = \min(1,\,C_{\mathrm{TIS}}\rho_{\mathrm{tail}})$ 近似，利用全词表梯度为零的性质把尾部并回 $H$，中心化项的梯度就化简为 $\sum_{v\in H} r_v\,\nabla_\theta\log p_\theta(v\mid s)$，其中残差权重

$$
r_v = \mathrm{sg}\bigl(q_v\min(p_v/q_v,\, C_{\mathrm{TIS}}) - \alpha p_v\bigr)
$$

可以通过分块 LM-head 反向传播解析地算出来，开销很小。

训练基础设施用 FSDP2 加 Ulysses 序列并行（$\mathrm{SP}=8$），前向和 rollout 用 BF16，主权重和梯度缓冲用 FP32。优化器还有一个防数值爆炸的细节：长序列更新里罕见 token 的二阶动量容易突然飙高，导致训练不稳，所以采用分组 AdamW，主干网络 $\epsilon=10^{-8}$，embedding 和 LM-head 等词表相关参数单独用更大的 $\epsilon=5\times 10^{-8}$。

## 单次连续训练全景：436 步里的三次关键战役

$\eta_0$-RL 不是拼拼凑凑出来的 checkpoint，而是从头到尾一次连续的异步训练跑出来的：共 $436$ 次优化更新、约 $510\mathrm{K}$ 条有效轨迹（过滤掉 $2.8\%$ 的基础设施失败），跨 $186$ 个任务和 5 个 harness。整个过程可以分成三个阶段，其中很多设计都是踩着坑迭代出来的。

第一阶段（Steps $0\text{--}280$）是课程扩容和在线审计。先从 LIBERO、固定底座 RoboCasa、RoboTwin 2.0 和 RoboSuite 留出一批严格的 OOD 评测集，初始训练池只有 $58$ 个任务（含 3 个自定义擦拭任务）。在 Steps $193\text{--}257$ 之间，作者把当前 checkpoint 放到候选新任务上 rollout，经仿真和轨迹审计验证后剔除全对、全错的任务，分批把合格任务放进池子，课程一路扩到 $186$ 个任务。那些始终没能进池的候选任务，就并入最终的套件内 OOD 测试集——这也解释了为什么有些 OOD 子集特别难。

第二阶段（Steps $280\text{--}330$）经历了一次惊心动魄的解码崩溃。在 Steps $280\text{--}312$ 之间，模型的乱码“`??`”频率暴涨近 $30$ 倍，从每万字符 $8\text{--}13$ 次飙升到 $276\text{--}326$ 次。在线审计顺藤摸瓜找到病根：环境太不透明，加上沙盒权限卡得太死，模型被困在自己无法解释的失败里，开始用乱码“摆烂”。第 $313$ 步时，作者把模型回滚到 Step $294$ 并重置优化器，同时放宽沙盒权限、整合 `robot_sdk` 做到完全非特权透明，再配合回合均值损失归一化、不做尺度缩放的均值中心化优势、长度惩罚和更大的词表 AdamW $\epsilon$。之后崩溃再没复发，到第 $436$ 步时“`??`”密度从峰值掉了约 $15$ 倍，降到每万字符 $22.2$ 次。整个训练全程也只回滚了这一次。

第三阶段（Steps $330\text{--}436$）对付长程任务的“慢性病”。随着任务变难、轨迹变长、多次触发上下文压缩，在线审计抓到三类典型病态：逐字复读和重复标题；思考块不闭合、标签泄漏、压缩期间发工具调用；摘要臃肿和正文啰嗦。靠前文的段落优势再平衡和门控长度惩罚配合持续的物理/验证器修补，这些不良行为被压到接近零，held-out 基准一路稳步涨到第 $436$ 步。

下表汇总了完整的训练和评测超参数，方便想复现的读者对照。

| 配置项 | 取值 |
| --- | --- |
| 基座模型 | `Qwen3.8-27B`（BF16 前向/rollout；FP32 FSDP2 主权重与缓冲） |
| 训练任务 | 5 个套件共 $186$ 个任务：LIBERO（$29$ 个 Spatial/Object/Goal + $81$ 个 LIBERO-90）、RoboCasa（$34$）、RoboTwin 2.0（$33$）、RoboSuite（$6$）及障碍物擦拭（$3$）；与 LIBERO-10、LIBERO-Pro、RoboDojo、VLABench 零重叠 |
| 评测套件 | 8 个套件共 $491$ 个任务（$183$ 个 seen，不含 3 个自定义擦拭任务；$308$ 个 OOD，占 $62.7\%$）；主对比的 6 套件聚合为 $438$ 个多仿真器任务，外加未见仿真器 RoboDojo 和 VLABench |
| RL 算法 | 回合归一化 Dr.GRPO，top-$32$ score centering，token 级 TIS（$C_{\mathrm{TIS}}=2.0$），缺陷感知优势再平衡（$\kappa=1.5$）；零显式 KL 或熵惩罚 |
| 奖励 | 确定性二值任务与安全验证器 + 复读门控，通过样本专属的按推理力度加权的 token 成本（上限 $0.10$，$|P_g|\ge 2$） |
| 批大小与滞后 | 每次更新 $64$ 组 $\times$ $8$ 条 rollout（$512$ 条）；离策略滞后上限 $4$ 次更新 |
| 优化器 | FP32 AdamW（恒定学习率 $\text{lr}=1\times 10^{-6}$，权重衰减 $0.01$，梯度裁剪 $1.0$，主干 $\epsilon=10^{-8}$ / 词表 $\epsilon=5\times 10^{-8}$） |
| 采样 | vLLM（$T=1.0$、top-$p=1.0$、全词表），均匀分布在 5 个开源 harness 上 |
| 上下文与推理力度 | $256\mathrm{K}$ 上下文窗口（标准输出预算 $250\mathrm{K}$ token）；推理力度从 `xhigh` 退火到 `medium`，再按 $0.25/0.50/0.25$ 混合 `low`/`medium`/`xhigh` |
| 基础设施 | 解耦的 FSDP2 + Ulysses（$\mathrm{SP}=8$）训练端与弹性异步 rollout worker；约 $510\mathrm{K}$ 条有效轨迹驱动 $436$ 次更新 |

## 实验结果：跨仿真、跨框架、跨本体全面验证

评测协议先交代清楚：主套件是 6 个仿真套件里的 $438$ 个任务（$183$ 个训练基准任务、$55$ 个套件内 OOD 任务、$200$ 个 LIBERO-Pro 未见任务），外加零样本迁移到两个完全没训练过的仿真器——RoboDojo（3 个任务）和 VLABench（官方 5 个 track $\times$ 10 个任务，每个取前 5 个官方 episode，共 50 个任务-track 组合）。每个任务跑 $5$ 个固定种子、跨 5 个 harness 轮换（每个任务按索引模 $5$ 固定分配到一个 harness，所以各 harness 评测的是不同子集）、`medium` 推理力度、`250K` 输出 token 上限（其中 11 个超长任务放宽到 $320\mathrm{K}$）。默认协议是 *Audited + Criteria*，外部基线 PEAR 和 Neso-27B 在各自原生 harness 和协议下跑同样的 $5$ 种子、$250\mathrm{K}$ token 预算。

### 主基准与消融：涨点到底来自哪里

先看核心对比表。注意 RoboTwin 列是 50 个任务的汇总，RoboCasa 列是 47 个任务；RoboSuite 因只有 11 个任务没有单列，但计入了 438 总均值（三种设置下 RoboSuite 分别为 $49.1\% / 70.9\% / 74.5\%$）。

| 模型 | LIBERO (40) | RoboCasa (47) | RoboTwin 2.0 (50) | LIBERO-Pro (200) | RoboDojo: General Pick-up | RoboDojo: Stack Bowls | RoboDojo: Solve Equation | VLABench (50) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen Base` | 9.7% | 8.2% | 14.5% | 8.8% | 26.7% | 0.0% | 0.0% | 24.0% |
| PEAR | 72.0% | 25.1% | 17.2% | 61.5% | 39.9% | 0.7% | 12.2% | 17.2% |
| Neso-27B | 26.5% | 28.9% | 10.8% | 23.9% | 60.0% | 4.0% | 11.3% | 3.6% |
| **$\eta_0$-RL (Ours)** | **87.0%** | **60.9%** | **66.0%** | **82.2%** | **69.3%** | **28.7%** | **21.3%** | **76.0%** |

> 表格解读：全部数字为成功率（%），越高越好。$\eta_0$-RL 在所有标准套件和未见基准上全面领先；在 RoboCasa（$60.9\%$ vs. $28.9\%$）和双臂 RoboTwin 2.0（$66.0\%$ vs. $17.2\%$）上超过最强基线的两倍，在未见仿真器 VLABench 上更是从基线最高 $24.0\%$ 拉到 $76.0\%$。

在 $438$ 任务总池上，成功率从 `Qwen Base` 的 $11.2\%$ 一路拉到 $79.3\%$。LIBERO-40 上 $87.0\%$ 对 PEAR 的 $72.0\%$，LIBERO-Pro 上 $82.2\%$ 对 $61.5\%$。RoboDojo 的 3 个任务分项也全部第一（$69.3\% / 28.7\% / 21.3\%$，对比 PEAR 的 $39.9\% / 0.7\% / 12.2\%$）。附录里 Neso-27B 在 LIBERO-40 原生 Codex/MCP 协议下的细分是 Spatial $66.0\%$、Goal $32.0\%$、Object $6.0\%$、Long $2.0\%$，总分只有 $26.5\%$。

单看总分还不够，作者把 LIBERO-Std 和 LIBERO-Pro 拆到了子套件和扰动轴上，能看清泛化到底强在哪。

| 基准 / 切片 | 任务数 | Raw Prompt | Audited Prompt | Audited + Criteria |
| --- | --- | --- | --- | --- |
| **LIBERO-Std（130 任务 = LIBERO-40 + LIBERO-90）** | | | | |
| `libero_spatial` | 10 | **100.0%** | 98.0% | 98.0% |
| `libero_object` | 10 | 98.0% | **100.0%** | 98.0% |
| `libero_goal` | 10 | 82.0% | 80.0% | **84.0%** |
| `libero_10`（Long，OOD） | 10 | 58.0% | 62.0% | **68.0%** |
| **LIBERO-40 小计** | **40** | **84.5%** | **85.0%** | **87.0%** |
| `libero_90` | 90 | 65.8% | **87.3%** | 86.9% |
| **LIBERO-Std 合计** | **130** | **71.5%** | **86.6%** | **86.9%** |
| **LIBERO-Pro（200 个 OOD 任务，5 个扰动轴）** | | | | |
| 按套件：`libero_spatial` | 50 | 93.2% | **98.0%** | 97.2% |
| 按套件：`libero_object` | 50 | 94.8% | 95.2% | **96.8%** |
| 按套件：`libero_goal` | 50 | 72.8% | **74.4%** | **74.4%** |
| 按套件：`libero_10`（Pro-10） | 50 | 50.8% | **60.8%** | 60.4% |
| 按扰动轴：`lan`（语言） | 40 | 84.0% | 87.5% | **88.0%** |
| 按扰动轴：`swap`（位置） | 40 | 79.5% | **86.0%** | 84.0% |
| 按扰动轴：`object`（替换物体） | 40 | 73.5% | **75.5%** | **75.5%** |
| 按扰动轴：`task`（目标） | 40 | 69.8% | 76.5% | **77.5%** |
| 按扰动轴：`layout`（场景布局） | 40 | 82.5% | 85.0% | **86.0%** |
| **LIBERO-Pro 合计** | **200** | **77.9%** | **82.1%** | **82.2%** |

> 表格解读：每个任务 5 个配对种子。最有意思的一列是 Raw Prompt——即便提示词不审计、不给验证器文件，$\eta_0$-RL 在 LIBERO-Pro 上依然有 $77.9\%$，说明它学到的是物理和几何能力本身，而不是靠背提示词套路。Raw Prompt 掉分最狠的是 `libero_90`（$65.8\%$ vs. 审计后约 $87\%$）和 `libero_10` 长程任务。

这就引出了一个关键问题：提示词审计和验证器文件，到底哪个在起作用？作者做了严格配对的消融实验。

![Figure: Prompt and verifier ablation](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/ablation_bars.png)

> 图解：提示词与验证器消融实验（横轴为各评测套件及总体，纵轴为成功率 %）。隐藏验证器文件的 *Audited Prompt* 几乎拿下了全部增益：相比 *Raw Prompt* 在配对多仿真器套件上总体提升 $+11.5\,\mathrm{pp}$（$68.2\% \to 79.7\%$）；而把只读验证器文件也开放给模型（*Audited + Criteria*）并没有带来更多收益（$79.3\%$，差 $-0.5\,\mathrm{pp}$）。

数据背后的归因很有意思：损失主要集中在提示词含糊的套件（LIBERO-90、RoboTwin 2.0、RoboCasa、RoboSuite），LIBERO-40 和 LIBERO-Pro 上损失很小。作者抽查了 $49$ 个对提示词敏感的难点任务（通过率落差 $\Delta \le -60\,\mathrm{pp}$ 的任务及代表性 LIBERO 掉分任务），发现 $85.0\%$ 的 Raw Prompt 失败最后都是模型自信满满地调用 `submit()`——也就是 believed-done；而 $85.7\%$ 的分歧根源是缺少物理约定或阈值（比如门到底要开多大算开）。这解释了为什么 Audited Prompt 和 Audited + Criteria 几乎打平：真正决定成败的是把目标歧义说清楚，而不是让模型去读验证器源码。

为了确认 VLABench 的高分不是靠提示词审计刷出来的，需要指出：VLABench 评测用的是官方原始指令（Raw Prompt）加只读标准，$76.0\%$ 对 `Qwen Base` 的 $24.0\%$、PEAR 的 $17.2\%$、Neso-27B 的 $3.6\%$，都是真实力。

### 训练动态、跨 Harness 扩展与剩余失败模式

![Figure: OOD generalization and multi-harness scaling](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/fig4_curves.png)

> 图解：分布外泛化与多 harness 扩展曲线。(a) 横轴为训练步数，纵轴为成功率（%），展示与 RL 训练任务池严格隔离的 held-out 基准随训练推进的表现：LIBERO-10（10 任务）、LIBERO-Pro（200 任务）、VLABench（50 任务，虚线）以及 RoboTwin 2.0 扩池前预留的 10 任务 holdout。(b) 横轴为训练步数，纵轴为全量评测套件（所有训练内和仿真内 OOD 任务）成功率，展示 5 个开源编程 harness 各自评测子集上的成长曲线。

从曲线和正文数据看，套件内迁移非常稳：双臂 RoboTwin 2.0 在 17 个 OOD 任务上拿到 $67.1\%$，和 33 个训练任务上的 $65.5\%$ 基本持平；RoboCasa 在 13 个 OOD 任务上是 $47.7\%$，低于 34 个训练任务的 $65.9\%$，作者解释这主要是课程筛选的副作用——训练早期那些怎么试都过不了（0% pass）的任务被留进了 OOD 池，本身就更难。到第 $436$ 步，held-out 曲线还在涨，例如 LIBERO-10 达 $68.0\%$、LIBERO-Pro 达 $82.2\%$。

五个 harness 在全量评测套件上都暴涨了 $+63.1$ 到 $+75.1\,\mathrm{pp}$，彼此差距不到 $2.5\,\mathrm{pp}$（注意各 harness 分到的评测任务子集不同，这不是受控的 harness 横向对比，但足以说明没有过拟合到单一脚手架）。训练侧均匀采样下五个 harness 的累计训练成功率也几乎一样，在 $51.3\%\text{--}53.7\%$ 之间（仅差 $2.4\,\mathrm{pp}$）。

智能体还学会了按任务的物理性质挑工具。在 $1{,}967$ 条评测轨迹的行为统计中：双臂 RoboTwin 2.0 里 $99.1\%$ 的回合会调用 `cuRobo` 做无碰撞规划（相比之下调控制器参数的只占 $13.5\%$）；而到了接触密集的 RoboCasa，模型更频繁地做控制器调节（$76.8\%$）和使用几何工具（$63.3\%$）。剩下的失败里，$68.3\%$ 是耗尽了 $250\mathrm{K}$ 的输出 token 预算（wall-clock 超时只占 $0.2\%$），大多卡在厘米级精细目标上——比如抠小拨杆时深度传感器噪声引发反复接触重试和重新探索。这也正是作者在后文指出的下一步方向：更紧的闭环腕部视觉伺服和更强的长程状态跟踪。

### 涌现出的“顿悟时刻”：自己会查日志改控制器

多轮智能体路线最让人兴奋的副产品，是训练中没显式教过的物理自调试（self-debugging）行为。

![Figure: Embodied aha moment](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/fig2_aha_handcrafted.png)

> 图解：RoboCasa 任务 `PickPlaceCounterToStandMixer`（`pi` harness）中的具身“aha moment”。在默认操作空间控制（OSC）下，机械臂手腕卡在立式搅拌机（stand mixer）悬伸的机头下方而停滞，产生了一次 $30.4\,\mathrm{N}$ 的瞬态接触（仍在允许的安全力阈值内）。策略随后自主用 Python 解析 $100\,\mathrm{Hz}$ 的遥测日志，诊断出这是运动学上的手腕碰撞，主动切换成 `joint_pd` 重新调整 7 自由度手臂姿态，再切回带安全零空间位姿的 OSC，最终以零安全违规完成放置。

这个案例的含金量在于：智能体没有被卡在“再试一次”的死循环里，而是利用透明环境开放的底层接口，自己当了一回机器人控制工程师。先读日志定位是几何干涉而不是力度不够，再临时换低层控制器绕过 OSC 的局部姿态陷阱，最后切回柔顺安全的默认控制器收尾。这套“诊断—换工具—恢复原策略”的链路完全是 RL 在闭环反馈中自己摸索出来的。

### 通用能力不降反升：具身 RL 的外溢收益

很多人担心专门做具身 RL 会把通用模型“训窄”。作者用 7 个通用多模态、空间推理和编程基准（共 $17{,}046$ 个样本）检验了这一点。

| 基准（指标） | 样本数 | `Qwen Base` (%) | $\eta_0$-RL (%) | 变化 $\Delta$ (pp) |
| --- | --- | --- | --- | --- |
| ERQA (acc) | 400 | 64.50 | **67.25** | +2.75 |
| RealWorldQA (acc) | 765 | 82.75 | **83.40** | +0.65 |
| VSI-Bench（8 类宏平均） | 5,130 | 54.36 | **55.41** | +1.05 |
| 3DSRBench（Circular） | 5,157 | 68.11 | **69.94** | +1.83 |
| CV-Bench (acc，2D/3D 官方宏平均) | 2,638 | 90.98 | **91.08** | +0.10 |
| BLINK (acc) | 1,901 | 79.54 | **81.54** | +2.00 |
| LiveCodeBench v6 (`pass@1`) | 1,055 | 78.96 | **79.43** | +0.47 |
| **7 基准均值（不加权算术平均）** | **17,046** | **74.17** | **75.44** | **+1.26** |

> 表格解读：所有指标均为准确率或 `pass@1`（%），$\Delta$ 在舍入前计算。7 个基准全部正增长，平均提升 $+1.26\,\mathrm{pp}$。涨幅最大的恰好是空间推理相关套件（ERQA +2.75 pp、BLINK +2.00 pp、3DSRBench +1.83 pp），连纯代码的 LiveCodeBench v6 也涨了 $+0.47\,\mathrm{pp}$。这说明在闭环物理交互中磨练出来的几何与因果推理，能反向滋养模型原有的通用智能。

### 真机零样本部署：Franka 与从未见过的双臂 PiPER

仿真里练完，直接上真机。作者把最终 checkpoint 原封不动地部署到两个物理平台——7 自由度 Franka 机械臂和双 6 自由度 AgileX PiPER，没有任何真机训练数据或微调。真机上模型跑在 `pi` harness 里，用 `observe`、`execute`、`submit` 三个边界工具（`set_controller` 未在真机列表中开放，保持固定控制器）和沙盒 Python 工作区，单次试验上限 $250\mathrm{K}$ 输出 token。每个任务每个模型测 10 次，只有人类操作员确认最终场景状态达标才算成功。

#### Franka 结果

硬件配置是 Franka 单臂配 Robotiq 2F 平行夹爪，三台标定好的 RGB-D 相机（正前上方固定视角、法兰盘腕部视角、侧面辅助固定视角）同步采集。模型输出笛卡尔末端位姿和夹爪开合指令。三个任务分别是：

- Clean table（收拾桌面）：把散落的 3 个桌面物体抓进编织篮。
- Stack plates（叠盘子）：把蓝、粉、灰三个散落的浅圆盘叠成一摞。
- Slot insertion（形状插孔）：抓起异形块，匹配形状分拣板上的对应孔洞并插入。

![Franka clean table start](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/franka_clean_1.jpg)
![Franka clean table action](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/franka_clean_2.jpg)
![Franka clean table result](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/franka_clean_3.jpg)

![Franka stack plates start](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/franka_stack_1.jpg)
![Franka stack plates action](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/franka_stack_2.jpg)
![Franka stack plates result](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/franka_stack_3.jpg)

![Franka slot insertion start](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/franka_insert_1.jpg)
![Franka slot insertion action](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/franka_insert_2.jpg)
![Franka slot insertion result](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/franka_insert_3.jpg)

> 图解：Franka 平台定量真机实验。上方三行依次对应 Clean table、Stack plates、Slot insertion 三个任务中 $\eta_0$-RL 一次成功试验的起始（Start）、动作（Action）和结果（Result）关键帧。下方成功率为每个模型每任务 10 次试验统计（灰色为 Qwen Base，蓝色为 $\eta_0$-RL）：Clean table 从 $40\%$ 提升到 $100\%$，Stack plates 从 $0\%$ 提升到 $100\%$，Slot insertion 从 $0\%$ 提升到 $60\%$；三项总成功率 $\eta_0$-RL 为 $86.7\%$，Qwen Base 仅为 $13.3\%$。

两个模型在完全相同的 prompt 和设置下对比，差距非常说明问题。Clean table 的篮子开口大、放置余量大，Qwen Base 只要抓到了就有 $40\%$ 的容忍度成功。但一旦涉及几何估算或精密对准，Qwen Base 直接崩盘：在 Stack plates 里它的代码能算出超过 $10\,\mathrm{m}$ 的盘子半径，好不容易抓起来也会在偏离中心的位置松手然后放弃。$\eta_0$-RL 的多物体收拾和叠盘干脆利落；剩下的 Slot insertion 失败主要源于小间隙对不准，或者试图把方块塞进不匹配的孔。

#### 双臂 PiPER 结果

PiPER 对 $\eta_0$-RL 来说是训练时从未见过的本体，仿真器里一次都没出现过。两台 6 自由度 PiPER 臂共享一张桌面，一台固定外部 RGB-D 相机加两个腕部 RGB-D 相机都标定到同一世界系，手臂没有腕力传感器。真机 executor 会拒绝违反关节、桌面间隙或臂间碰撞限制的目标并返回原因；物体定位完全由智能体自己完成——要么在选定像素上查深度，要么跨多张腕部视角对自己的包围框做三角化。每次 `execute` 移动一条手臂到目标位姿并/或开合夹爪。

三个任务是：

- Pick and place：把指定物体（黄瓜、番茄酱瓶、甜椒、香蕉、胡萝卜、水瓶之一）放进篮子。当一条手臂够不着两头时，需要双臂接力传递。
- Tower of Hanoi（汉诺塔）：用指令指定的手臂，在 3 次合法移动内把两根圆环从一柱移到中间柱，圆环与柱子单侧间隙估计只有约 $4\,\mathrm{mm}$。提示词给了规则和抓取/插环指导，移动序列由模型自己规划。
- Bottle uncapping（拧瓶盖）：一条手臂抓住并举稳瓶身，另一条拧下瓶盖，再把瓶盖和瓶子分开放回桌面。这个任务的提示词更详细，分阶段引导抓瓶、对帽、拧开和放下。

![PiPER pick and place start](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/piper_pick_1.jpg)
![PiPER pick and place action](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/piper_pick_2.jpg)
![PiPER pick and place result](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/piper_pick_3.jpg)

![PiPER Tower of Hanoi start](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/piper_hanoi_1.jpg)
![PiPER Tower of Hanoi action](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/piper_hanoi_2.jpg)
![PiPER Tower of Hanoi result](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/piper_hanoi_3.jpg)

![PiPER bottle uncapping start](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/piper_uncap_1.jpg)
![PiPER bottle uncapping action](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/piper_uncap_2.jpg)
![PiPER bottle uncapping result](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/piper_uncap_3.jpg)

> 图解：双臂 PiPER 平台定量真机实验（该本体在训练中完全未出现）。上方三行依次为 Pick and place、Tower of Hanoi（图中展示双环情形）、Bottle uncapping 的起始、动作与结果帧。下方 10 次试验成功率对比：Pick and place 从 $60\%$ 升至 $70\%$，双环汉诺塔从 $0\%$ 升至 $20\%$，拧瓶盖从 $0\%$ 升至 $20\%$；Qwen Base 后两项均为 $0\%$。

PiPER 上的精细任务绝对成功率还不算高（都是 $20\%$），但相对基线的 $0\%$ 是从无到有的突破，而且过程中出现了很有意思的临场纠错：

- 番茄酱瓶试验中，左臂把瓶子放到桌子中间交接给右臂，撤退时却把瓶子碰倒了。智能体重新定位倒下的瓶子，第一次没抓中，第二次把瓶子扔进篮子——瓶子瓶嘴朝上卡在篮沿上停稳，任务达标。
- 甜椒案例中，甜椒身体比夹爪开口还宽，提示词指定抓蒂。智能体第一次在蒂上方一点点闭合夹空，随后重新测量位置，第二次准确夹住蒂把甜椒提了起来。

#### 开放式零样本演示

除了上面固定次数的定量评测，同一个仿真训练 checkpoint 在 Franka 上还能直接做四类开放式任务，没有针对这些任务做任何真机微调。

![Pyramid step 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_pyramid_1.jpg)
![Pyramid step 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_pyramid_2.jpg)
![Pyramid step 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_pyramid_3.jpg)
![Pyramid step 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_pyramid_4.jpg)

![Search step 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_search_1.jpg)
![Search step 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_search_2.jpg)
![Search step 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_search_3.jpg)
![Search step 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_search_4.jpg)

![Reference sketch step 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_cat_1.jpg)
![Reference sketch step 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_cat_2.jpg)
![Reference sketch step 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_cat_3.jpg)
![Reference sketch step 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_cat_4.jpg)

![Pumpkin sketch step 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_pumpkin_1.jpg)
![Pumpkin sketch step 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_pumpkin_2.jpg)
![Pumpkin sketch step 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_pumpkin_3.jpg)
![Pumpkin sketch step 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/2mm-Towards-General-Embodied-Intelligence/figures/real_assets/demo_pumpkin_4.jpg)

> 图解：Franka 上的四组附加零样本演示（每行从左到右依次为 4 个关键帧）。(a) 五杯金字塔：把 5 个倒扣纸杯中的 3 个对齐成均匀底排，再把另外 2 个架在上层搭成稳定的 $3+2$ 金字塔，考验多步几何对齐与双层堆叠。(b) 隐藏方块搜寻与纸杯收纳：掀开倒扣杯找到藏着的红色方块并放进篮子，把 4 个杯子套成一叠；中途杯塔倾倒后，机械臂把夹爪旋转成水平姿态，从侧面把整叠杯子作为一个整体夹起放进篮子。(c) 参考图白板绘画：看着一张数字参考图，在白板上画出 $\eta_0$-RL 字母和猫吉祥物图案。(d) 实物观察绘画：观察摆在白板旁边的实物小南瓜，用马克笔画出带瓜蒂、纵向瓜棱和投影排线的 3D 造型素描。

### 附录补充：任务清单与数据划分核对

为了方便核查训练与评测是否有泄漏，下面整理出标准基准任务的完整清单（不含 3 个早期热身擦拭任务）。RL 训练任务共 $183$ 个标准任务，评测共 $491$ 个任务（$183$ 个 ID，占 $37.3\%$；$308$ 个 OOD，占 $62.7\%$，由 $108$ 个未见基础/轨道任务和 $200$ 个 LIBERO-Pro 变体组成）。上文中 $438$ 的多仿真器聚合口径，即 $491$ 个评测任务去掉 VLABench 的 $50$ 个和 RoboDojo 的 $3$ 个之后的结果（主表各列独立报告，$438$ 用于多套件配对消融）。带 $*$ 的任务属于训练扩池前预留的 10 任务 RoboTwin 2.0 holdout。

| 基准 | 划分 | RL 任务数 | 评测任务数 | 任务名称或索引 |
| --- | --- | --- | --- | --- |
| LIBERO-40 | ID | 29 | 29 | `libero_spatial`: 0–9（10）；`libero_object`: 0–9（10）；`libero_goal`: 0–4, 6–9（9） |
| LIBERO-40 | OOD | 0 | 11 | `libero_goal`: 5（1）；`libero_10`（Long）: 0–9（10） |
| LIBERO-90 | ID | 81 | 81 | `libero_90`: 0–89 排除 {6, 20, 22, 23, 44, 68, 70, 72, 89} |
| LIBERO-90 | OOD | 0 | 9 | `libero_90`: {6, 20, 22, 23, 44, 68, 70, 72, 89} |
| LIBERO-Pro | OOD | 0 | 200 | 4 个 LIBERO-40 套件（`spatial`, `object`, `goal`, `10`）$\times$ 5 个扰动轴（`object`, `swap`, `task`, `lan`, `layout`）的扰动变体，各索引 0–9 |
| RoboSuite | ID | 6 | 6 | Door, NutAssemblySquare, PickPlaceCan, PickPlaceCereal, PickPlaceSingle, Stack |
| RoboSuite | OOD | 0 | 5 | Lift, NutAssemblyRound, PickPlaceBread, PickPlaceMilk, ToolHang |
| RoboCasa | ID | 34 | 34 | AddIceCubes, AdjustWaterTemperature, CheesyBread, ClearCuttingBoard, CloseBlenderLid, CloseMicrowave, CloseStandMixerHead, FryingPanAdjustment, OpenBlenderLid, OpenElectricKettleLid, OpenMicrowave, OpenToasterOvenDoor, PackDessert, PickPlaceCounterToBlender, PickPlaceCounterToSink, PickPlaceCounterToStandMixer, PickPlaceCounterToStove, PickPlaceCounterToToasterOven, PickPlaceDrawerToCounter, PickPlaceMicrowaveToCounter, PickPlaceSinkToCounter, PickPlaceToasterOvenToCounter, PickPlaceToasterToCounter, SlideToasterOvenRack, TurnOffMicrowave, TurnOffSinkFaucet, TurnOffStove, TurnOnBlender, TurnOnMicrowave, TurnOnSinkFaucet, TurnOnStove, TurnOnToaster, TurnOnToasterOven, TurnSinkSpout |
| RoboCasa | OOD | 0 | 13 | AdjustToasterOvenTemperature, CloseElectricKettleLid, CloseToasterOvenDoor, CoffeeServeMug, CoffeeSetupMug, LowerHeat, MakeIcedCoffee, OpenStandMixerHead, PickPlaceCabinetToCounter, PickPlaceCounterToDrawer, PickPlaceStoveToCounter, StartCoffeeMachine, TurnOnElectricKettle |
| RoboTwin 2.0 | ID | 33 | 33 | adjust_bottle, blocks_ranking_rgb, blocks_ranking_size, click_bell, dump_bin_bigbin, lift_pot, move_pillbottle_pad, move_playingcard_away, move_stapler_pad, open_laptop, open_microwave, pick_diverse_bottles, pick_dual_bottles, place_a2b_left, place_bread_skillet, place_burger_fries, place_can_basket, place_cans_plasticbox, place_container_plate, place_dual_shoes, place_empty_cup, place_mouse_pad, place_object_basket, place_object_scale, place_phone_stand, put_bottles_dustbin, put_object_cabinet, rotate_qrcode, stack_blocks_three, stack_blocks_two, stack_bowls_three, stack_bowls_two, turn_switch |
| RoboTwin 2.0 | OOD | 0 | 17 | beat_block_hammer, click_alarmclock$^*$, grab_roller$^*$, handover_block, handover_mic$^*$, hanging_mug, move_can_pot$^*$, place_a2b_right$^*$, place_bread_basket$^*$, place_fan, place_object_stand$^*$, place_shoe$^*$, press_stapler, scan_object, shake_bottle$^*$, shake_bottle_horizontally, stamp_seal$^*$ |
| RoboDojo | OOD | 0 | 3 | `general_pickup`, `stack_bowls`, `solve_equation`（未见仿真器，零样本，`pi` harness） |
| VLABench | OOD | 0 | 50 | 官方 5 个 Track（`track_1_in_distribution`, `track_2_cross_category`, `track_3_common_sense`, `track_4_semantic_instruction`, `track_6_unseen_texture`）各 10 任务：基础任务含 `select_painting`, `select_book`, `select_drink`, `select_chemistry_tube`, `select_poker`, `select_mahjong`, `select_toy`, `select_fruit`, `add_condiment`, `insert_flower`；`track_3` 将 poker/mahjong 替换为 `select_nth_largest_poker` 和 `select_unique_type_mahjong`；每个任务取前 5 个官方冻结 episode，仿真时限 $60\,\mathrm{s}$，零样本 |
| **合计** | — | **183** | **491** | **183 ID**（$37.3\%$）+ **308 OOD**（$62.7\%$） |

## 总结与展望

$\eta_0$-RL 这篇工作最核心的启发，是把“具身控制”从专用策略的监督微调里拿出来，变成通用多模态智能体在透明代码工作区里可以用 RLVR 直接练的原生能力。最后用几条要点收束全文：

- **接口哲学**：只给 4 个轻量 MCP 原语打通沙盒边界，重传感器数据落盘成文件，同时把 URDF、控制器源码、力觉和 $100\,\mathrm{Hz}$ 遥测完整开放给模型，让模型自己决定停留在 OSC 层还是深入底层写控制律。
- **奖励可靠性**：RLVR 的大敌不是模型不够聪明，而是提示词歧义和仿真 bug。用 believed-done 错配驱动编程智能体做准入前与在线持续审计，光靠把提示词里的物理阈值说清楚就拿下了绝大部分消融增益（$+11.5\,\mathrm{pp}$）。
- **训练稳定性**：在 $510\mathrm{K}$ 条轨迹、$436$ 次更新的单次连续训练中，靠回滚一次加环境透明化解决了 `??` 解码崩溃，用轮次级质量守恒优势再平衡和封顶的通过专属长度惩罚驯服了长程上下文压缩带来的病态行为。
- **泛化与净收益**：零人类示范换来多仿真套件 $11.2\% \to 79.3\%$、LIBERO-Pro $82.2\%$、VLABench $76.0\%$，跨 5 个 harness 不过拟合，零样本直上 Franka（$86.7\%$ 总成功率）和未见双臂 PiPER，还顺带把通用空间推理和代码基准均值拉高了 $1.26\,\mathrm{pp}$。
- **当前短板**：精细接触任务在感知噪声下仍是软肋，剩余失败中 $68.3\%$ 耗尽了 $250\mathrm{K}$ 输出 token 预算；PiPER 的 $4\,\mathrm{mm}$ 级插环和拧瓶盖也只有 $20\%$ 成功率。

下一步要啃下厘米级甚至毫米级的精细操作，关键方向已经摆在台面上：更紧致的闭环腕部视觉伺服、更强的长程状态跟踪，以及更高频率的真实世界控制闭环。当通用大模型不再依赖专用动作头，而是像工程师一样用代码、几何和遥测数据去理解物理世界，Robot-Use Agent 很可能会成为通用具身智能的一条主干路线。

> 本文参考自 [Towards General Embodied Intelligence ($\eta_0$-RL)](http://arxiv.org/abs/2612.45317v1)