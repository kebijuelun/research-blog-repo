# SIMON：用物理反馈让G1自学全身运动

人形机器人已经能跟踪动作，难的是为新任务持续生成可执行的全身动作；传统流程仍离不开遥操作、动捕或任务视频。SIMON 让 Coding Agent 直接编写、运行并修改 50 Hz 全身运动程序，再依据真实物理执行中的轨迹、接触力和图像诊断失败，把验证过的经验沉淀为可复用技能。模型权重全程冻结，单个会话就从零解决 1,856 个仿真场景的 **98.4%**，8 个协作会话达到 **100.0%**；由合成数据训练的视觉规划器还在 Unitree G1 上完成 **53/60** 次导航与搬箱试验。

![SIMON 的仿真到真机导航与爬行](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/teaser_half/hero_a.jpg)
![SIMON 的仿真到真机上下楼梯](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/teaser_half/hero_b.jpg)
![SIMON 的仿真到真机搬箱](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/teaser_half/hero_c.jpg)
![SIMON 的仿真到真机家庭任务](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/teaser_half/hero_d.jpg)

> 图解：这组原图展示了 SIMON Planner 在 G1 上自主执行导航、桌下爬行、上下楼梯和搬箱。机器人只使用头部第一视角深度图、语言指令、本体状态和里程计，不需要外部动捕，也不做真机微调。

## 为什么人形机器人需要“会改代码”的运动生成器

当前常见的全身控制采用快慢两层结构：高频 Tracker 负责稳定跟踪，低频 Planner 根据场景生成参考动作。这个分工已经有效，但 Tracker 只回答“怎样跟随给定动作”，并不回答“新任务的动作从哪里来”。

于是，每加入一种钻桌底、侧身穿门或深蹲搬箱任务，往往又要采集遥操作、Motion Capture 或任务视频。SIMON 把瓶颈明确落在 **Motion Synthesis** 上，并针对三个难点重新设计生成过程。

- **全身自由度高且强耦合。** G1 有 6 自由度浮动基座和 29 个身体关节，抓取时还可加入双手 14 个关节。让 LLM 逐帧写出所有关节数列既难编辑，也难以维持平衡。SIMON 因而生成调用逆运动学、轨迹优化等工具的 Python 程序，而不是直接生成原始关节数组。
- **运动学可行不等于动力学可执行。** 无碰撞的 Inverse Kinematics 可能仍因执行器饱和、跟踪滞后和接触冲击而失败。SIMON 不只读取成功或失败，还读取“命令轨迹与实际轨迹”的差异、接触力和多视角渲染。
- **逐场景从零搜索无法扩展。** SIMON 将已经验证的失败机制、参数公式和程序工具写入文件，在新场景、新物体及并行会话间复用，实现不更新权重的语言式 Recursive Self-Improvement。

与既有工作相比，这个定位很鲜明：桌面 Coding Agent 通常控制固定底座机械臂；既有 Embodied Agent 常把行走与手臂 IK 分开，或依赖固定技能接口、人类视频和在线策略训练。SIMON 则让 Agent 编写耦合的浮动基座全身程序，并把同一闭环用于数据生产、真机学习和 Motion Retargeting。

## 总体框架：程序生成动作，物理执行反过来修改程序

SIMON 的输入场景写作 $x=(\ell,s_0,g)$：$\ell$ 是自然语言指令，$s_0$ 是初始场景几何，$g$ 是二元目标检查器。Motion Program $\mathcal{P}$ 接收场景并输出 50 Hz 参考轨迹 $r$，每一帧包含基座位姿和 29 个身体关节，灵巧操作时还包含 14 个手部关节。

预训练 Tracker $\pi$ 在动力学环境 $\Phi$ 中执行参考轨迹，得到实际 rollout $\tau$；Verifier 再返回结果 $y$ 和诊断信息 $d$：

$$
r=\mathcal{P}(x),\qquad \tau=\Phi(s_0,r;\pi),\qquad y=g(\tau)\in\{0,1\}
$$

这里的 $d$ 包含第一个未满足的条件、状态与接触轨迹、接触力以及关键帧渲染。它把“失败了”变成“哪一段、哪个关节、哪种接触导致失败”，这是后续自我修改的依据。

![运动程序输出的参考轨迹](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/overview/ref_strip.png)
![HERO-S 跟踪参考轨迹的机器人状态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/overview/trk_robot.png)
![HERO-S 的参考姿态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/overview/trk_reference.png)

> 图解：上方参考轨迹对应 $\mathcal{P}(x)$ 的输出，机器人图对应 Tracker 的真实执行 $\tau$。框架的关键不是把 $r$ 一次性写对，而是持续比较参考与执行，把误差反馈到下一轮程序修订。

### 一个 Motion Program 由什么组成

每个 Python 程序保留三层清晰结构：

1. **Tools**：已有或 Agent 自写的函数，例如逆运动学、落脚点规划和几何路径变换。
2. **Composer**：按顺序组织接近、下蹲、抓取、搬运、释放等任务阶段。
3. **Scene Parameters**：从 $s_0$ 计算站位偏移、下蹲深度、手掌压入量等参数，使同一程序适配不同布局和物体。

已有工具不够时，Agent 可在离线状态下编写腿部 IK、序列 SOCP/QP 求解器、ZMP/CoM 控制器和误差补偿器。所谓离线，是指这些几何检查、轨迹构造和缓存回放不消耗物理试验次数；只有真正送入 MuJoCo 或硬件的不同轨迹才计入试验预算。

### 四个文件，区分“本轮进度”与“可迁移知识”

SIMON 将状态外置为结构化文件，避免把所有历史塞进一次性对话：

- **Iteration Log $L$**：记录本轮失败聚类、可证伪假设、代码修改、测试批次、试验开销、净收益和下一步调度。
- **Frontier $F$**：保存每个场景当前最优且已验证的程序；只有更好时才更新，失败修改可以回退。
- **Experience $E$**：沉淀有试验编号支持的失败机制、参数公式和 Tracker 极限，不收录未经验证的猜想。
- **Skill Library $S$**：把已解决的程序抽象为带参数 Python Skill，并记录适用任务、几何前提、失败特征和通过次数。

进入新会话时，局部状态 $(L,F)$ 清空，通用上下文 $(E,S)$ 保留。多个会话还可以领取互不重叠的场景，共享并更新同一组 $(E,S)$。

### 每轮迭代实际做什么

一轮开发包含七步：检查未解决场景；按失败机制聚类并选择最大且尚有新方案可试的类别；提出带可检验预测的假设；修改程序并做离线检查；在一批场景上验证；仅在结果更好时更新 Frontier；最后写入已验证经验。

这个设计的聪明之处在于，**自我调度决定先修什么，Frontier 保证修改不退化，$(E,S)$ 决定哪些成果能带到下一次任务**。三者分别解决搜索效率、局部回退和跨场景复用，不能只理解为一份不断增长的聊天记录。

## 从失败轨迹到动作修订：SIMON 怎样真正“学会运动”

冻结 Tracker 后，SIMON 能调整的只有参考轨迹，包括基座路线、身体姿态、动作时序以及手脚接触。论文中的案例显示，它会像控制工程师一样定位执行限制，也会像软件工程师一样调试自己写的求解器。

![修改前的桌下低姿态运动](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/rail_clearance/original.jpg)

> 图解：原图对应桌下穿行失败案例。初始低蹲参考看似合理，但实际骨盆比命令高 7–15 cm，最终撞上桌底后梁；问题来自踝关节俯仰达到极限，而非简单的路径规划错误。

### 低净空：修改“实际能做到”的姿态

初始 Crouch Walk 只通过 54% 的开发场景。SIMON 从轨迹中发现踝关节饱和、质心位于踝关节前方，于是把骨盆参考向后移动 8 cm，并增加前倾。修改后，剩余场景中有 86% 被解决，且不再发生后梁接触。

一个反直觉细节是：参考骨盆高度从 0.334 m 调到 0.359 m，物理执行高度反而从 0.428 m 降到 0.411 m。原因正是后移质心释放了踝关节行程。这说明修订目标应是 **Executed Kinematics**，不能只盯着命令值。

### 窄门：同时调试并发 Bug 与物理偏差

侧身穿门的 Skill 在 8 个试验场景中全部通过，扩大到下一批却只有 5/24。SIMON 交叉检查后发现，19 个失败中有 16 个源于自己生成器的线程安全问题：多个线程同时修改同一个 MuJoCo 状态；其余失败则伴随 1.5–3 cm 的骨盆跟踪滞后。

改为独立进程、删除过长的侧向接近段并加入 1.5 cm 前向补偿后，立即恢复了 17/19 个失败场景。剩余异常场景连续四次跌倒，Agent 曾假设是入口 Yaw 过冲，却把命令过冲从约 $9^\circ$ 降到不超过 $3.7^\circ$ 后，实际角度几乎没变，成功率反而降到 1/14。Frontier 回退后，镜像侧步方向在第五次试验通过，并将这一 Symmetry Fallback 写入技能库，最终完成 128/128 个门口场景。

### 搬箱与抓取：参考轨迹也能调节接触力

双手目标各向内移动 2.5 cm，就能命令更紧的夹持，使搬运中的手部接触率从 0 提升到 99.9%，减少箱子掉落。在新抓取场景中，把第一次试验测得的 5.5 cm 手腕位置误差和 $9.2^\circ$ 姿态误差反馈到下一次参考，也能把未抓中改成成功；释放目标补偿则将放置误差从 20.8 cm 降到 0.9 cm。

### 自己写一个 SOCP，把箱子从 $49^\circ$ 倾斜改到 $0.4^\circ$

箱体水平放置需要协调 14 个手臂关节。Agent 起初把范数约束线性化成 QP 半空间，结果在精确 Forward Kinematics 下，归一化约束误差从 0.178 发散到 8.42。原因是切平面只允许局部线性近似，却放行了横向的大步移动。

SIMON 随后直接约束线性化残差向量的 Euclidean Norm：

$$
\left\|\mathbf{e}(q_k)+J_k\Delta q\right\|_2\leq \epsilon
$$

这就得到 Second-Order Cone Program。包含 16,458 个变量和 3,280 个 Cone 的问题经两次 Clarabel 求解，在 4.6 秒内把误差降到 $9.0\times10^{-9}$。主文案例中，箱体放置倾斜从 $49^\circ$ 降至 $0.4^\circ$，直立放置由 3/5 提升到 5/5；附录也如实记录了峰值手臂自接触力从 71 N 增至 168 N 的副作用。

另一个值得注意的反例是：只有文字经验而没有可执行 Crawl Skill 时，Agent 反而花 811 次试验才完成低净空任务，空上下文配合种子片段只需 478 次。**可执行的过程性技能比“记得一些建议”更重要。**

## HERO-S：为什么必须跟踪世界坐标，而不只是局部关节角

SIMON 的运动程序把落脚点、门口和抓取位置写在世界坐标中。如果 Tracker 只保证局部姿态相似，基座漂移就会让后续接触全部错位。为此，论文同时提出带里程计空间残差的 Global Tracker **HERO-S**。

![HERO-S 架构与空间残差反馈](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/heros_arch.png)

> 图解：HERO-S 在 50 Hz 下先把 0.9 秒参考窗口编码为量化 Motion Token，再将本体状态、骨盆坐标系中的手部残差和世界坐标系中的基座前瞻残差送入 Decoder。残差绕过参考编码器直接进入 Decoder，最终输出 29 维关节位置修正量。

### 参考编码与动作输出

参考窗口 $\mathcal{R}_t\in\mathbb{R}^{730}$ 由 10 帧组成，覆盖 0.9 秒，包含 29 维关节位置与速度、6D 骨盆姿态，以及搬箱时的 9D 箱体状态。MLP Encoder 和 Finite Scalar Quantization 将其压缩为两个 32 维 Token，即 $z_t\in\mathbb{R}^{64}$。

本体观测 $o_t\in\mathbb{R}^{930}$ 保存 10 步历史。Decoder 结合 $z_t$、$o_t$、手部残差 $\Delta\mathcal{E}$ 和基座残差 $\Delta\mathcal{B}$，输出归一化动作：

$$
a_t=\pi\left(z_t,o_t,\Delta\mathcal{E}_t,\Delta\mathcal{E}_{t-4:t},\Delta\mathcal{B}_t\right)\in\mathbb{R}^{29}
$$

实际 PD 目标是参考关节角加上缩放、截断后的残差：

$$
q_t^{\mathrm{cmd}}=\bar q_t+S\,\mathrm{clip}(a_t,-20,20)
$$

### 两类空间残差分别解决什么

手部残差在骨盆坐标系中计算，把上肢误差与全局基座漂移解耦。对左右手 $e\in\{L,R\}$：

$$
p_{e,t}^{\mathrm{pel}}=R_t^\top(p_{e,t}-p_t),\qquad R_{e,t}^{\mathrm{pel}}=R_t^\top R_{e,t}
$$

再计算相对参考的位置差和 6D 旋转差，双手合计为 18 维；连同 5 步历史形成 90 维输入。

但基座和双手若一起漂移，局部手部残差会消失。因此 HERO-S 还对未来 $f\in\{0,5,10,15,20\}$ 帧，也就是 0.4 秒内的参考基座，计算高度差、朝向系平面位置、Yaw 的 $\sin/\cos$ 和相对旋转。每个时刻得到 11 维，五个前瞻点合计 $\Delta\mathcal{B}_t\in\mathbb{R}^{55}$。

### 奖励、训练数据与课程

每一步奖励由 51 个跟踪、任务和正则项组成：

$$
r_t=\Delta t\sum_{i=1}^{51}w_i\phi_{i,t},\qquad \mathcal{K}(e,\sigma)=\exp\left(-\frac{e}{\sigma^2}\right)
$$

正向跟踪项用 Gaussian Kernel 将误差映射到 $(0,1]$；负权重项惩罚动作突变、关节超限、接触处滑移和非预期碰撞。特定 Gate 只在搬箱、爬楼梯、爬行或跪姿时启用对应约束。训练采用 Asymmetric-Critic PPO：Actor 看到带噪声观测和漂移里程计，Critic 看到无扰动状态；另有权重 0.01 的辅助 MSE，用量化 Token 重建身体运动学。

| 数据来源 | 动作类型 | 片段数 | 时长与占比 |
|---|---|---:|---:|
| 程序化生成 | IK 到达/拾取、楼梯、座椅、搬箱 | 27,593 | 80.6 h，62.0% |
| BONES-SEED | Motion Capture | 15,802 | 39.5 h，30.4% |
| GRAIL | 合成视频重建 | 1,996 | 7.8 h，6.0% |
| OMOMO | 人—物 Motion Capture | 330 | 0.6 h，0.5% |
| OmniContact | 人—物 Motion Capture | 316 | 1.5 h，1.2% |
| **合计** | **5 类来源** | **46,037** | **130.0 h** |

训练依次经过基础全身跟踪、地形/接触/多手部扩展、困难 Loco-Manipulation 上采样三个阶段。每个 Episode 按 50% Dex3、25% 橡胶手、25% 裸腕采样，同时随机化负载、连杆质量、PD 增益、0–20 ms 延迟、摩擦、地形和 SuperOdometry 漂移。全部训练使用 4 张 NVIDIA L40S，约两周完成。

### 消融：局部手部反馈无法阻止全局漂移

四个受控版本从同一 21.5K Iteration Checkpoint 出发，再训练 20K PPO Iteration。结果表明，只加 $\Delta\mathcal{E}$ 几乎没有改善世界坐标误差；加入 $\Delta\mathcal{B}$ 才把误差从约 19.6 cm 降到 12.03 cm，两者结合达到 11.24 cm。

| 残差输入 | 全身无失败率 | 世界关键点的误差，越低越好 | 局部 MPJPE-L | 低姿态无失败率 |
|---|---:|---:|---:|---:|
| 仅 EE $\Delta\mathcal{E}$ | 64.7% | 19.64 cm | 50.5 mm | 24.5% |
| 两者皆无 | 65.4% | 19.57 cm | 49.7 mm | 26.1% |
| 仅 Base $\Delta\mathcal{B}$ | 71.2% | 12.03 cm | 48.1 mm | **40.0%** |
| **Base + EE** | **71.4%** | **11.24 cm** | **45.0 mm** | 39.6% |
| 最终 HERO-S v1.0，参考上限 | 77.1% | 11.36 cm | 40.4 mm | 58.4% |

### 七类 Held-Out 跟踪测试

下表保留论文对 9 类外部 Tracker、14 种配置的比较。所有方法使用相同机器人动力学与判定标准；HERO 和 GAC 只在其接口适用的任务上评测。

| Tracker | EE Reach | Low Reach | Walk to Goal | Stairs | Sit on Chair | Box Carry | Crouch & Squat |
|---|---:|---:|---:|---:|---:|---:|---:|
| SceneBot | 0.0 | 0.0 | 6.2 | 3.9 | 2.3 | 0.0 | 12.7 |
| SONIC v1.1 | 29.7 | 0.0 | 6.2 | 3.4 | 0.0 | 0.0 | 20.6 |
| SONIC v1.0 | 35.7 | 0.0 | 13.3 | 6.4 | 0.0 | 0.0 | 28.6 |
| Humanoid-GPT | 13.5 | 27.1 | 0.0 | 1.5 | 70.3 | 0.0 | 14.3 |
| ScaleBFM-XL，默认参考根节点 | 6.1 | 35.9 | 0.0 | 21.1 | 25.8 | 0.0 | 22.2 |
| Holosoma-Local | 41.2 | 21.4 | 5.5 | 2.5 | 0.0 | 0.0 | 28.6 |
| METATRON，发布配置 | 27.3 | 28.6 | 93.8 | 6.4 | 10.2 | 5.5 | 76.2 |
| METATRON，论文 Prompt | 27.1 | 26.6 | 93.8 | 7.4 | 10.9 | 8.6 | 77.8 |
| ScaleBFM-XL，真实根节点 | 7.8 | 33.9 | 93.0 | 23.0 | 44.5 | 3.1 | 90.5 |
| Holosoma-Global，5-point | 71.1 | 38.5 | **98.4** | 18.1 | 11.7 | 19.5 | **93.7** |
| Holosoma-Global，全身 | 71.9 | 75.0 | 90.6 | 19.1 | 21.9 | 7.8 | 92.1 |
| Anchor-1 | 46.3 | 26.0 | 94.5 | 46.6 | **100.0** | 21.1 | 92.1 |
| HERO，仅 Reach | 9.8 | 1.6 | — | — | — | — | — |
| GAC，仅 Reach 与 Chair | 23.8 | — | — | — | 33.6 | — | — |
| **HERO-S** | **92.2** | **96.4** | **98.4** | **97.1** | 91.4 | **49.2** | 88.9 |

换成带噪 SuperOdometry 并加入 20 ms 动作延迟后，HERO-S 的 EE Reach 从 92.2% 变为 89.5%，Low/Floor Reach 从 96.4% 变为 88.5%，Walk to Goal 在放宽到 20 cm 的里程计协议下为 93.8%。不过它并非所有动作都更强：SONIC 在爬行和仰卧起身上的存活率更高，Anchor-1 在坐椅任务达到 100%。

## 核心实验：从零写动作，优势来自哪里

仿真 Benchmark 包含 1,856 个随机场景、16 个任务组，聚合为三类共 13 个评测子任务：

- **Contextual Navigation，704 景**：障碍、路缘与平台、楼梯、低杆/桌下爬行、0.44–0.52 m 窄缝，以及多目标导航。
- **Object Grasp and Place，576 景**：使用 7 自由度 Dex3 手操作 144 个训练中未见的家庭物体。
- **Box Transportation，576 景**：不同尺寸、质量与支撑面之间的双手搬箱和受控放置。

物理积分频率为 500 Hz，控制频率为 50 Hz。在线合成为确定性执行；闭环策略则用三个随机种子和每 Episode 0–20 ms 执行器延迟。跌倒会立即终止，放置还要检查释放高度、接触力、3 秒稳定性和最终 upright 程度，避免把“扔过去”算成成功。

### 主结果与基线

在线 Agent 每组最多运行 4 小时，每个场景最多 10 次物理试验。SIMON 没有现成行走策略、Motion Bank 或人类示范；ASPIRE、CapAgent0 和 EmbodiedSWE 反而额外使用预训练 AGILE Walker。

| 方法 | Navigation | Grasp & Place | Box Transportation | 三类平均 |
|---|---:|---:|---:|---:|
| EmbodiedSWE | 24.4±4.5 | 13.8±2.5 | 16.0±1.3 | 18.1±2.6 |
| CapAgent0 | 38.1±5.1 | 11.6±4.1 | 20.0±8.0 | 23.2±5.6 |
| CapAgent0 + 全身运动学 | 37.1±5.5 | 15.7±5.2 | 19.9±6.6 | 24.2±5.7 |
| ASPIRE + AGILE | 94.2±2.0 | 70.1±8.7 | 65.4±12.1 | 76.5±5.9 |
| **SIMON，从零开始** | **100.0±0.0** | **97.0±3.8** | **98.2±1.4** | **98.4±1.6** |
| EmbodiedSWE-Gen，1 次 | 14.6±2.3 | 4.1±4.0 | 0.8±0.2 | 6.5±2.0 |
| EmbodiedSWE-Gen，10 次内 | 27.3±2.5 | 11.8±3.4 | 15.8±3.0 | 18.3±2.1 |
| **SIMON-Gen，1 次，零 LLM** | **97.9±0.4** | **84.9±0.8** | **91.9±0.7** | **91.6±0.1** |
| **SIMON-Gen，5 次内，零 LLM** | **99.0±0.5** | **93.3±1.1** | **99.0±0.1** | **97.1±0.6** |
| **SIMON-Gen，10 次内，零 LLM** | **99.0±0.4** | **94.1±1.0** | **99.6±0.1** | **97.6±0.4** |
| Kinematic Planner + SONIC | 8.7±0.9 | 0.5±0.2 | 0.8±0.5 | 3.4±0.5 |
| Cross-Entropy Search | 6.5±1.2 | 4.2±1.0 | 0.8±0.2 | 3.8±0.2 |
| Best-of-$N$ Search | 6.9±0.3 | 4.1±0.5 | 1.0±0.3 | 4.0±0.3 |
| Kinematic Planner + HERO-S | 35.6±0.1 | 8.0±0.4 | 21.4±1.2 | 21.6±0.5 |

ASPIRE 与 SIMON 的 21.9 个百分点差距主要来自耦合操作：速度指令 Walker 难以同时压低骨盆、调整楼梯落脚点、深蹲搬箱并控制水平放置。纯几何 Planner 和随机搜索也无法从二元奖励中推断踝限位、跟踪滞后与接触预载。

### 消融与迁移：知识复用决定搜索效率

- 删除 Self-Scheduling、改为固定场景顺序，4 小时完成率从 98.4% 降至 **39.7%**，每个已解决场景的成本增至 5.4 倍。
- 删除 $(E,S)$、让每个场景独立重学，完成率降至 **67.2%**，成本达到 **22 倍**。
- 把 HERO-S 换为局部 SONIC，完成率从 98.4% 降至 **56.6%**；空间放置子任务尤其明显，Floor-to-Table 和 Floor-to-Bin 分别只有 9.9% 和 10.2%。
- 删除已有工具或 Tool-Creation 提示后，总体完成率仍有 92.9% 和 93.3%，但质量门控完成率从 92.1% 降至 85.7% 和 80.6%，说明工具更直接影响接触精度与动作质量。
- 取消 4 小时限制、只保留 10 次试验预算，SIMON 达 **99.0%**，ASPIRE 为 82.1%；CapAgent0 虽升至 78.3%，却需超过 30 小时和约 9,260 美元。

跨场景传递 $(E,S)$ 后，首次尝试成功率从最初 5 景的 34.7% 提升到第 81–128 景的 **77.3%**，独立会话只有 20.7%。从 16 个源物体迁移到 64 个新物体的 2,560 个场景时，第 704 轮达到 **84.9%**。

随着 Context Checkpoint 从第 0 轮累积到第 1,000 轮，1,024 个 GRAIL Pickup 上的一次成功率达到 44.8%，10 次内达到 75.5%；扩展到第 1,630 轮和 3,982 个 Held-Out Pickup 后达到 78.7%，其中未见物体为 76.9%。并行会话从 1 增至 8 后，达到至少 95% 完成度所需时间由 2.75 小时缩至 1.35 小时，4 小时完成率由 98.4% 提升到 100.0%。

### 公共 Benchmark：零示范、零权重更新

SIMPLE 上，SIMON-Gen 是编译后的纯 Python 视觉策略，测试时无 LLM 调用；冷启动 Online SIMON 则直接在测试布局上依据二元结果、标准输出和头部 RGB 进行适配。

| SIMPLE 方法 | XMovePick | XMoveBendPick | BendPick | 总数 /90 |
|---|---:|---:|---:|---:|
| Diffusion Policy，每任务 100 示范 | 8 | 0 | 24 | 32 |
| Cosmos3，每任务 100 示范 | 28 | 8 | 0 | 36 |
| $\pi_{0.5}$，每任务 100 示范 | 13 | 0 | 28 | 41 |
| GR00T N1.6，每任务 100 示范 | 27 | 9 | 20 | 56 |
| DreamZero，每任务 100 示范 | **30** | 1 | 26 | 57 |
| ACT，每任务 100 示范 | 25 | **29** | 28 | 82 |
| $\Psi_0$，每任务 100 示范 | 26 | 28 | **30** | 84 |
| ATLAS，1 个人类视频 + 在线 RL | 29 | 28 | **30** | 87 |
| **SIMON-Gen，零示范，1 次执行** | **30** | **29** | **30** | **89** |
| SIMON Online，Success@1 | 20 | 20 | 24 | 64 |
| SIMON Online，Success@2 | **30** | 28 | 29 | 87 |
| **SIMON Online，Success@3** | **30** | **30** | **30** | **90** |

冷启动 Online SIMON 只用 119 次尝试解决全部 90 个布局，平均每布局 1.32 次、1.4 分钟。将头部图像替换为空白后，SIMON-Gen 三项都变成 0/30，说明结果确实依赖视觉；把真值骨盆姿态换成模拟 SuperOdometry 后，XMoveBendPick 仍保持 30/30。

HumanoidDojo-Main 包含四个房间共 40 个任务。下表每个单元为“完整成功率 / Progress”，随机起点与默认起点分开报告。48 小时探索只发生在隔离训练起点，测试期间不修改代码，也不使用测试示范或跨 Episode 记忆。

| HumanoidDojo 方法 | Apartment | Office | Retail | Industry | 平均 |
|---|---:|---:|---:|---:|---:|
| GR00T N1.7，约 50 示范/任务 | 0.5/1.8 | 3.0/11.8 | 0.5/6.2 | 3.5/10.7 | 1.9/7.6 |
| $\Psi_0$ | 17.0/24.9 | 8.0/20.1 | 14.0/22.2 | 9.0/24.7 | 12.0/23.0 |
| XR-1 | 21.5/33.1 | 16.0/26.6 | 18.0/26.8 | 18.5/27.6 | 18.5/28.5 |
| $\pi_{0.5}$ | 29.0/39.8 | 17.5/31.7 | 19.5/31.7 | 20.0/40.6 | 21.5/36.0 |
| Fast-WAM | 34.5/41.9 | 22.5/33.8 | 22.5/29.7 | 28.5/47.2 | 27.0/38.1 |
| Xiaomi-1 | 30.0/37.6 | 21.5/35.1 | **43.5/54.9** | 28.0/48.4 | 30.8/44.0 |
| GPT-6-Astra，默认起点 | 11.0/23.9 | 6.0/17.0 | 0.0/3.1 | 2.0/15.9 | 4.8/15.0 |
| SIMON-Gen，48 h，零运行时 LLM | 16.0/36.2 | 27.5/36.1 | 3.5/15.5 | 9.5/20.3 | 14.1/26.8 |
| SIMON + SONIC，24 h | 31.5/43.1 | 23.0/34.9 | 13.0/16.7 | 10.0/20.2 | 19.4/28.6 |
| SIMON，24 h | 39.5/51.2 | 41.5/54.3 | 29.5/37.2 | 36.0/39.6 | 36.6/45.4 |
| **SIMON，48 h，随机起点** | **49.5/55.9** | **54.5/54.3** | 37.5/46.1 | **51.5/49.4** | **48.3/51.4** |
| **SIMON，48 h，默认起点** | **57.5/60.1** | **52.5/48.3** | **39.0/37.3** | **46.0/43.5** | **48.8/47.0** |

默认起点成功率从第 4 小时的 8.7% 增至第 12 小时的 17.0%、第 20 小时的 36.8%、第 24 小时的 37.1%，最终在第 48 小时达到 48.8%。提升最快的一段是可复用导航、深度对准和抓放程序开始跨会话传播之后。

这里有一个重要的评测边界：HumanoidDojo 不模拟 LiDAR，高层程序只看到 RGB、本体状态、IMU 和有漂移的腿部里程计，HERO-S 内部读取仿真骨盆姿态；真实 G1 则使用机载 LiDAR–IMU SuperOdometry。论文因此也给出完全不用仿真根姿态的 SONIC 版本，其 24 小时成绩为 19.4%。

## SIMON-Gen 与 Planner：把 Agent 的经验变成数据和实时策略

解决了“怎样生成动作”之后，下一个问题是：测试时能否不再调用昂贵的 LLM，以及怎样让机器人只凭机载视觉工作。SIMON 用同一份已验证上下文回答这两个问题。

### SIMON-Gen：编译技能，而不是继续聊天

任务族学习结束后，Coding Agent 把 $(E,S)$、Frontier 中的最佳程序和自写工具编译为独立 Python Generator $G^\star$。它包含四个确定性模块：

1. 根据几何触发条件选择覆盖率最高 Skill 的 Scene-to-Skill Router。
2. 把已验证修复组成有序 Fallback Ladder，例如手腕偏移、镜像侧步、更深下蹲和更强夹持。
3. 打包 IK、SOCP/QP、路径变换和安全检查，生成 50 Hz 参考。
4. 用 HERO-S 在物理环境中依次验证分支，首次通过即停止。

在未知仿真场景上，它在第 1、5、10 次尝试分别取得 91.6%、97.1%、97.6%，运行时不产生 LLM 费用。CPU 并行执行这套生成器后，论文从 BONES 行走、BONES-SEED 爬行、解析楼梯 foothold、六个低抓取模板和 GRAIL 拾取种子出发，整理出约 **60 万条** 已验证全身轨迹。

![SIMON-Gen 生成的高桌场景轨迹](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/planner/episode_tall.jpg)
![SIMON-Gen 生成的低桌场景轨迹](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/planner/episode_low.jpg)

> 图解：同一套编译后的参数化程序可适配不同支撑面高度。两条样例都属于经过物理验证的训练 Episode，而不是由 LLM 在测试时临时编写。

### SIMON Planner：5 Hz 生成动作块，50 Hz 跟踪执行

Planner 是约 323M 可训练参数的 16 层 Diffusion Transformer，宽度 1,024，采用 Conditional Flow Matching。冻结的 Qwen3-Embedding-0.6B 编码指令，冻结的 DeFM ViT-S/14 编码深度；本体状态、里程计与可选二维目标经过投影后共同参与 Cross-Attention 和 Adaptive RMSNorm 调制。

每 0.2 秒，Planner 用 10 个均匀 Euler Step 生成 75 帧、即 1.5 秒的全身参考块。每帧包含基座位置与 6D 旋转、29 个身体关节和 14 个手部关节，共 52 个数，再交给 50 Hz 的 HERO-S。

![Planner 使用的第 1 帧深度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/planner/depth_0.png)
![Planner 使用的第 2 帧深度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/planner/depth_1.png)
![Planner 使用的第 3 帧深度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/planner/depth_2.png)
![Planner 使用的当前深度帧](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/planner/depth_3.png)

> 图解：Planner 的近期视觉输入覆盖 0.6 秒，共四帧第一视角深度；另保留 1、1.4、2、3、5、8、12、15 秒前的八个 Posed-Depth Memory 帧，用于补偿当前视野中消失的空间信息。

![动作块中的参考姿态 0](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/planner/pose_0.png)
![动作块中的参考姿态 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/planner/pose_1.png)
![动作块中的参考姿态 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/planner/pose_2.png)
![动作块中的参考姿态 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/planner/pose_3.png)
![G1 执行 Planner 输出](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/planner/exec_photo.jpg)

> 图解：姿态序列对应 75 帧 Motion Token 所表示的连续动作块，真机照片对应下游 HERO-S 执行。Planner 每 5 Hz 重规划，因此只生成短期参考，而把平衡与接触控制交给高频 Tracker。

训练约有 577K 次更新，Batch Size 为 15,360，使用 AdamW、EMA 和带 Warm Restart 的 Cosine Learning Rate；10% 样本丢弃全部条件，并加入 80–160 ms 相机延迟、深度噪声、状态估计噪声和指令改写。

### 闭环策略对比：分层参考跟踪是关键

下表把原主结果按任务族拆开，数值均为三次种子平均成功率。Visual 表示只使用第一视角视觉而无特权场景状态；“—”表示超出方法适用范围。

| 方法 | Visual | 障碍规避 | 楼梯上下 | 低净空 | 窄缝 | Navigation 平均 |
|---|---|---:|---:|---:|---:|---:|
| FIBER + 特权 A* 路点 | 否 | 13.8 | 17.2 | 0.0 | 0.0 | 7.7±0.6 |
| End-to-End Visual IL | 是 | 19.3 | 16.2 | 11.7 | 0.0 | 11.8±1.1 |
| Hierarchical RL | 否 | 14.6 | 42.4 | 0.0 | 2.3 | 14.8±0.7 |
| End-to-End RL | 否 | 17.7 | 46.9 | 0.0 | 1.8 | 16.6±1.7 |
| **SIMON Planner** | 是 | **77.3** | **69.8** | **64.8** | **24.7** | **59.2±0.9** |

| 方法 | Visual | 桌面拾取 | 地面拾取 | 地面到桌面 | 桌面到箱 | 地面到箱 | Grasp & Place 平均 |
|---|---|---:|---:|---:|---:|---:|---:|
| GRAIL + 特权物体位姿 | 否 | 7.3 | 0.0 | 0.0 | 5.2 | 0.0 | 2.5±0.8 |
| FIBER | 是 | 12.5 | 0.0 | — | — | — | — |
| End-to-End Visual IL | 是 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.3±0.2 |
| Hierarchical RL | 否 | 0.8 | 0.0 | 0.0 | 23.7 | 0.5 | 5.0±1.0 |
| End-to-End RL | 否 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0±0.0 |
| **SIMON Planner** | 是 | **34.9** | **35.2** | **20.3** | **29.7** | **31.5** | **30.3±1.2** |

| 方法 | Visual | 地面到支撑面 | 地面到目标 | 桌面到地面 | 拾起保持 | Box 平均 | 全任务平均 |
|---|---|---:|---:|---:|---:|---:|---:|
| FIBER + 特权阶段提示 | 否 | 0.1 | 1.0 | 1.3 | 8.3 | 2.7±1.4 | — |
| End-to-End Visual IL | 是 | 0.0 | 0.8 | 2.3 | 1.0 | 1.0±0.2 | 4.4±0.4 |
| Hierarchical RL | 否 | 0.3 | 0.0 | 1.8 | 0.0 | 0.5±0.7 | 6.8±0.2 |
| End-to-End RL | 否 | 3.6 | 1.0 | 7.0 | 9.4 | 5.3±4.8 | 7.3±2.1 |
| **SIMON Planner** | 是 | **83.1** | **89.6** | **80.7** | **99.0** | **88.1±2.1** | **59.2±1.1** |

同样使用约 60 万条数据，直接克隆 50 Hz PD Target 的 End-to-End Visual IL 只有 4.4%，说明数据规模本身不足以解决长时稳定性。SIMON Planner 的优势来自“低频生成参考 + 高频全局跟踪”的接口。

短板也很明确：窄缝只有 24.7%，灵巧抓放平均 30.3%。侧身穿行时头部相机视野会被裁掉，近距离 Stereo 还会遮挡小物体，因此这些失败不能简单归因于运动跟踪。

## 仿真到真机：53/60 次自主试验

真实 G1 使用 29 自由度本体，操作时安装三指 Dex3 手，爬行与搬箱时换成橡胶手。头部 RealSense Stereo-IR 图像和 LiDAR–IMU 数据流发送到一台外部笔记本，运行以下模块：

| 模块 | 模型 | 频率 | 推理方式 |
|---|---|---:|---|
| Stereo Depth | Fast-FoundationStereo | 15 Hz | TensorRT FP16 |
| Depth Encoder | DeFM ViT-S/14 | 5 Hz | PyTorch FP16 |
| Planner | 16 层 DiT，10 Euler Step | 5 Hz | TensorRT FP16 |
| Tracker | HERO-S | 50 Hz | ONNX Runtime |
| Odometry | SuperOdometry | 200 Hz | LiDAR–IMU 融合 |
| Language | Qwen3-Embedding-0.6B | 按指令预计算 | 无运行时语言编码开销 |

深度被直接重投影到仿真的 $266\times210$ 针孔相机内参，并统一裁剪到 3 m，无需点云 Mesh、基准标记或真机微调。DiT 和全部积分步编译为单个 TensorRT FP16 Graph，在 RTX PRO 5000 Blackwell 笔记本 GPU 上中位决策时间为 24.8 ms。

为避免动作块交界处跳变，部署使用 Real-Time Chunking：新块前三帧固定为正在执行块的后续帧，保证 60 ms 内的位置连续交接。连续 160 秒公寓运行中的 802 次决策，中位端到端延迟为 26.2 ms，95 分位为 29.7 ms；99.0% 在 40 ms 内完成，99.8% 在 60 ms 内完成。

![障碍规避，起点与路线 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r1c1.jpg)
![障碍规避，过程 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r1c2.jpg)
![障碍规避，过程 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r1c3.jpg)
![障碍规避，到达目标](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r1c4.jpg)

> 图解：障碍规避序列为 10/10。路径和圆环分别表示基座轨迹与目标位置，机器人根据第一视角深度绕过障碍后继续向目标移动。

![桌下爬行，接近桌子](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r2c1.jpg)
![桌下爬行，降低姿态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r2c2.jpg)
![桌下爬行，通过桌面下方](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r2c3.jpg)
![上楼梯过程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r2c4.jpg)

> 图解：爬行展示了 Planner 与 HERO-S 的低姿态配合；楼梯上行在原表为 7/10，是三项导航实测中相对较弱的一项。

![下楼梯过程 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r3c1.jpg)
![下楼梯过程 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r3c2.jpg)
![下楼梯过程 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r3c3.jpg)
![地面到地面搬箱，接近箱体](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r3c4.jpg)

> 图解：下楼梯达到 10/10。搬箱序列开始于接近和抓取，后续需要同时保持双手接触、全身平衡与目标方向。

![地面到地面搬箱，搬运过程 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r4c1.jpg)
![地面到地面搬箱，搬运过程 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r4c2.jpg)
![地面到桌面搬箱，抬升与放置](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r4c3.jpg)
![桌面到地面搬箱，受控放下](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/s2r_gallery/hero_r4c4.jpg)

> 图解：地面到地面、地面到桌面、桌面到地面分别为 10/10、9/10、7/10。放置不仅要求接触目标，还要求低释放高度、松手后的稳定性与箱体直立。

| 真机任务 | 成功次数 |
|---|---:|
| 障碍规避 | 10/10 |
| 楼梯上行 | 7/10 |
| 楼梯下行 | 10/10 |
| **Navigation 合计** | **27/30** |
| 箱体地面到地面 | 10/10 |
| 箱体地面到桌面 | 9/10 |
| 箱体桌面到地面 | 7/10 |
| **Box Transportation 合计** | **26/30** |
| **总计** | **53/60** |

![仿真到真机应用中的仿真侧](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/overview/app_s2r_sim.jpg)
![仿真到真机应用中的真机侧](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/overview/app_s2r_real.jpg)

> 图解：左侧合成数据与右侧物理执行共享同一分层接口。真机结果对应视野覆盖的导航和搬箱任务，不包括受头部视野限制的小物体抓取与窄缝穿行。

## 真机在线学习：没有仿真器，也能从失败中改程序

SIMON 还可以直接在 G1 上学习，测试时完全关闭仿真。每次硬件试验包含三个阶段：先从头部 RGB-D 估计支撑平面、物体和家电几何；再离线检查 50 Hz IK 残差、关节速度、可达性和碰撞；最后由 HERO-S 执行并返回 RGB-D Contact Sheet 与 SuperOdometry 残差。

操作者只在物体位移、倾倒或掉落时重置，并会在不通知 Agent 的情况下移动物体、镜像左右布局、增加遮挡和路径障碍。因此 Agent 必须在每次试验前重新估计场景，不能记住固定坐标。

![真机学习：零食补货的抓取阶段](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/teaser_half/hero_e1.jpg)
![真机学习：零食补货的上架阶段](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/teaser_half/hero_e2.jpg)
![真机学习：打开冰箱](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/teaser_half/hero_f1.jpg)
![真机学习：从冰箱取罐](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/teaser_half/hero_f2.jpg)
![真机学习：双手持工具](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/teaser_half/hero_g1.jpg)
![真机学习：将纸球扫入簸箕](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/teaser_half/hero_g2.jpg)

> 图解：右侧三类任务都在真实 G1 上通过试错完成。Snack Restocking 和 Sweeping 还展示了主动扫描、工具抓取与双手协调；整个过程不做权重更新。

| 真机在线学习任务 | Stage I | Stage I 成功率 | Stage II | Stage II 成功率 | 总时间 |
|---|---|---:|---|---:|---:|
| 红茶罐，空上下文 | 抓取 | 6/10 | 放入托盘 | 5/10 | 25 min |
| 红茶罐，仿真上下文 | 抓取 | 9/10 | 放入托盘 | 9/10 | 28 min |
| 迷你冰箱 | 开门 | 9/10 | 取罐 | 4/10 | 92 min |
| 纸球清扫 | 持工具 | 9/10 | 扫入簸箕 | 5/10 | 89 min |
| 插花 | 抓花茎 | 9/10 | 插入窄瓶 | 5/10 | 132 min |
| 图书上架 | 抓书 | 9/10 | 插入书列 | 4/10 | 93 min |
| 零食袋补货 | 抓取 | 9/10 | 放上货架 | 9/10 | 118 min |

六项任务合计完整成功率为 **60.0%（36/60）**；五个没有任务先验的新任务为 **54.0%**。这些数字按每任务 10 个计分槽统计，Stage I 的预热不计入两阶段成绩。

### 六项任务分别学到了什么

**红茶罐。** 空上下文时，0.75 的闭合预载只包住圆柱近侧，抬起和搬运会倾倒。第 4 次试验将闭合增至 0.90、手掌前移 1.5 cm、抬高并放慢搬运，首次成功；随后还学会镜像到另一只手。仿真 $(E,S)$ 提供对向拇指包覆与缓慢放置经验后，首个布局 1.1 分钟即成功，总成功率由 5/10 提至 9/10，每个已解决布局的输入 Token 从 1.04M 降至 0.57M。

![红茶罐初始状态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_a1.jpg)
![红茶罐第 2 次试验：抬起倾倒](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_a2.jpg)
![红茶罐第 3 次试验：搬运转动](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_a3.jpg)
![红茶罐第 4 次试验：更牢抓取与慢搬运](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_a4.jpg)
![红茶罐首次直立放置](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_a5.jpg)
![红茶罐镜像到另一只手](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_a6.jpg)

> 图解：这一行呈现从夹持不足到稳定放置的修改链。关键变化是预载、手掌位置、搬运高度和速度，而非重新训练手部策略。

**迷你冰箱。** 第一次虽然把门拉开，收手却把门扫回关闭。SIMON 改为从门内缘上方缩回，再把门拉到约 $95^\circ$，形成两段开门程序。低层取罐时，手腕会越过罐轴 2–3 cm，于是将目标故意缩短 5.5–7.5 cm，并加入 $40^\circ$ 手滚转。开门为 9/10，取罐为 4/10；后者受限于约 3 cm 抓取容差与深蹲时 3.4 cm 里程计散布相当。

![冰箱与内部罐的初始状态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_b1.jpg)
![开门后收手导致关门](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_b2.jpg)
![从内缘缩回后冰箱保持打开](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_b3.jpg)
![深蹲取罐越过目标并碰倒罐](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_b4.jpg)
![缩短 reach 后成功抬罐](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_b5.jpg)
![加入手部滚转后取出罐](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_b6.jpg)

> 图解：开门和取罐是两个独立学习阶段。图中可见，Agent 不仅修改抓取点，还修改收手路径，因为成功开门后的回撤同样会改变任务结果。

**纸球清扫。** 三指捏住刷柄中部时，刷毛在簸箕边缘的摩擦让刷子在手中转动约 $50^\circ$。改用刷颈下方的 Form-Closure 指钩后，刷子能直线推进 20 cm；再加入竖直抬刷，减少二次碰出。

![纸球、刷子和簸箕初始状态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_c1.jpg)
![三指捏住刷柄中部](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_c2.jpg)
![刷子在边缘受阻并转动](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_c3.jpg)
![改用刷颈指钩](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_c4.jpg)
![直线推过簸箕边缘](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_c5.jpg)
![竖直抬刷，纸球留在簸箕内](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_c6.jpg)

> 图解：该案例的失败来自工具在手中的受力转动。改为颈部钩持后，清扫动作从受摩擦影响的捏持变成更稳定的几何约束。

**窄瓶插花。** 距花茎尖端 11 cm 的夹持只能抬起轻端，改到 22 cm、接近质心后才能完整抬起。盲插会撞到 4.5–9 cm 瓶口并碰倒瓶子，因此 SIMON 在中途暂停，用头部深度重新估计茎尖、茎轴和瓶口，再以 $10^\circ$ 倾角插入 7 cm。

![桌面花与窄瓶初始状态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_d1.jpg)
![靠近茎尖夹持只抬起轻端](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_d2.jpg)
![接近质心后完整抓花](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_d3.jpg)
![盲插撞瓶口并倾倒](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_d4.jpg)
![中途暂停测量花茎与瓶口](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_d5.jpg)
![按测量轴插入窄瓶](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_d6.jpg)

> 图解：主动暂停补测是核心改动。它把原本开环的插入变成一次新的视觉对准，不过横向跟踪滞后和肩部高负载仍使完整成功率停留在 5/10。

**图书上架。** 跨身体伸手的横向和高度误差达到数厘米，书本会从单指夹持中扭出。关节日志显示，肩滚转实际停在 $9^\circ$，命令却为 $31^\circ$，触及硬件限位。改为侧站姿、直立腰部和上臂贴身之后，落点误差缩至横向 1.4 cm、高度 0.8 cm，并能以双指夹持把书立在书挡旁。

![图书、书挡和书列初始状态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_e1.jpg)
![跨身体抓取仍可持书](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_e2.jpg)
![跨身体插入时伸手不足](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_e3.jpg)
![书从夹持中扭出](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_e4.jpg)
![改变站姿与腰部姿态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_e5.jpg)
![书直立进入书列缝隙](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_e6.jpg)

> 图解：这里真正有用的信息来自关节日志。识别出肩滚转硬件限位后，Agent 改变全身站位，而不是继续增大同一个无法执行的关节命令。

**零食袋补货。** 顶架起初被遮挡，Agent 主动走近并转动腰部扫描同类商品。抓取前增加低头深度测量，用于抵消约 3 m 行走积累的 6–7 cm 漂移。手腕从膝前接近时被偏转，改到膝外侧后横向误差降到 1 cm 以内，最终抓取和上架均为 9/10。

![地面零食袋与遮挡顶架](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_f1.jpg)
![走近并转动腰部扫描货架](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_f2.jpg)
![抓取前低头测量袋角](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_f3.jpg)
![膝前接近导致手腕偏移](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_f4.jpg)
![改到膝外侧后抓住袋子](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_f5.jpg)
![零食袋放到同类商品旁](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/al_process/hero_f6.jpg)

> 图解：这一任务把主动感知、漂移补偿和全身避障串在一起。三次关键修改分别解决“看不见目标类别”“走完后位置不准”和“膝盖挡住手腕”。

随着经验增加，六次任务平均每轮 Coding + Verification 时间从第 1 轮的 17.4 分钟，下降到第 6–10 轮的 4.9 分钟；相对第 1–5 轮平均 8.9 分钟约快 1.8 倍。每项任务最终积累 6–23 条经验和 2–4 个参数化技能。全部真机在线学习按列表价格约 311 美元，运动执行本身不调用 VLM；五个新任务每项约 43–74 美元。

## Motion Retargeting：让成功 rollout 反过来修参考

相同思路也可用于人到人形机器人的动作重定向。逐帧运动学映射常忽略接触动力学，导致脚滑、接触遗漏和质心悬出。SIMON 先生成初始参考 $r^{(0)}$，再交替进行 per-clip RL 和 Rollout Distillation：每次从 128 个 rollout 中筛选至多 16 个靠近 Medoid 的成功轨迹，平均、低通滤波后形成 $r^{(k+1)}$，并 Warm-Start 下一轮 RL。

评测使用 OMOMO Subject 16 的全部 53 个大箱片段，箱体保持原始 $1.0\times$ 尺寸；每个 Checkpoint 有 $53\times3\times512=81,408$ 个随机 rollout。

![初始重定向姿态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/overview/retarget_initial.png)
![第一次 rollout 修订后的姿态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/overview/retarget_iter1.png)
![第二次 rollout 修订后的姿态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Do-as-SIMON-Says-Agentic-Self-Improving-Motion-Synthesis-for-Humanoid-Robots/figs/src/overview/retarget_iter2.png)

> 图解：连续两次修订让参考逐步适应真实动力学。代表性片段中，右脚滑动从 26.1 cm 降至 1.1 cm，基座到箱体距离从 54.3 cm 降至 39.1 cm。

SIMON 初始参考在 6K RL Step 时达到 75.0%，高于 GMR 的 63.6% 和 UMR 的 55.0%。在 6K 和 9K 时更新参考、最终都训练到 12K Step 后，SIMON 与 OmniRetarget 分别达到 **90.8%** 和 **93.4%**；固定参考对照为 86.0% 和 91.4%，即提升 4.8 和 2.1 个百分点。9K 时的配对置信区间支持更快收敛，12K 的区间则跨零，因此末点差效应应谨慎解读。更细的三轮更新没有继续提高成绩，收益在两次更新后趋于饱和。

## 总结与展望

- SIMON 把全身运动表示为可编辑 Python 程序，以工具、阶段 Composer 和场景参数生成 50 Hz 参考，避开 LLM 直接书写高维关节序列的困难。
- 物理 Verifier 返回命令—执行差异、接触力和图像，使 Agent 能修正 Tracker 限位、全身耦合和求解器 Bug，而非只做随机重试。
- $L,F,E,S$ 将本轮调试、最佳程序、可验证经验和可执行技能分开，支持跨物体迁移与多会话协作；单会话完成 1,856 景的 98.4%，8 会话达到 100.0%。
- HERO-S 的基座前瞻与手部残差提供世界坐标跟踪；SIMON-Gen 再以零测试时 LLM 生成约 60 万条数据，训练出的 Planner 在 G1 上完成 53/60 次视野覆盖任务。
- 同一闭环还能直接在真机 RGB-D 上学习，并用于 Rollout-Driven Retargeting，但窄视野、小物体、灵巧放置、敏捷动作和多分钟推理仍是现实边界。

未来更有价值的方向，是让代码合成、神经策略和 Tracker 形成双向飞轮：程序持续生产已验证数据，更强的策略与 Tracker 又扩大 Agent 能可靠合成的动作范围。

> 本文参考自 [Do as SIMON Says: Agentic Self-Improving Motion Synthesis for Humanoid Robots](http://arxiv.org/abs/2612.35514v1)