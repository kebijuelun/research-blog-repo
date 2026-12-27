# ManiSkill3：GPU并行仿真渲染，让视觉操作训练进入分钟级

机器人操作学习一直卡在一个朴素的问题上：真机数据太贵，仿真里的视觉数据又太慢、太像“玩具”。视觉强化学习（RL）如果每个环境都要靠 CPU 仿真再回传渲染画面，训练一个抓方块策略动辄数小时，很难像视觉和语言模型那样靠堆算力扩展。ManiSkill3 给出的答案是：**把物理仿真、图像渲染、异构场景和领域随机化全部放到 GPU 上并行跑，同时用面向对象 API 屏蔽底层显存管理**。结果上，它在基准环境中同时仿真并渲染 RGB、深度和分割图时最高可达 30,000+ FPS，GPU 显存占用通常比其他平台低 2–3 倍；在 RTX 4090 上，基于状态的 PickCube 训练约 1 分钟接近 100% 成功率（相比 ManiSkill2 提速 15 倍），基于 RGB 的训练约 10 分钟解决（提速 8 倍），而用 300 美元机械臂做的纯视觉零样本 Sim2Real 抓取成功率达到 $22/24 = 91.6\%$。

![Figure 1: ManiSkill3 覆盖的多类机器人任务](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/splash_image_1.png)

> 图解：ManiSkill3 开箱即用的任务版图，涵盖房间尺度操作、人形机器人交互、绘画、移动操作等多种形态。场景来自 ReplicaCAD 和 AI2-THOR 等资产，大多数任务支持 GPU 并行仿真与高速渲染；论文中的高画质展示图可开启光线追踪着色器，而日常 RL 训练走的是可并行的快速光栅化渲染管线。

## 为什么操作学习卡在“视觉数据太贵”：问题背景与设计目标

### 真机数据与旧仿真器的双重瓶颈

视觉和语言领域有现成的大规模数据集，机器人操作却没有等价物。论文把主流路线分成两类，各自都有硬伤：

- **真机模仿学习**：依赖人工遥操作采集演示。成本高效率低，数据规模难以接近视觉/语言数据集，而且训练出的策略成功率常常不足以直接部署。
- **真机强化学习**：需要真实的奖励或成功检测器，还需要可靠的环境重置机制，搭建和维护成本极高。
- **GPU 并行仿真的“偏科”**：Isaac Gym、Mujoco MJX 这类 GPU 并行模拟器在 locomotion（运动控制）上大获成功，因为状态数据便宜、并行规模大。但一到桌面操作，既有模拟器往往只支持狭窄的任务范围，或者要求准确的物体位姿等“特权状态估计”来替代 RGB、点云等视觉输入。
- **视觉输入的两座大山**：一是缺少**异构仿真**（同一批次不同并行环境里放不同几何、不同自由度关节机构或不同物体数量）；二是**并行渲染不够快、不够省显存**，导致基于像素的 RL 慢到不实用。

ManiSkill3 以 Apache-2.0 协议开源，底层物理引擎沿用 PhysX（GPU 仿真），并行渲染依托开源的 SAPIEN 系统，而不是像 Isaac Lab 那样依赖闭源的 Isaac Sim。它的五个核心贡献可以概括成一句话：快且省显存的并行仿真渲染、12 类环境与 20+ 机器人本体、异构 GPU 仿真、易用的统一面向对象 API，以及从少量演示滚出大规模数据集的生产管线。

### 与主流框架的横向对比

下表保留了原论文对 7 个开源框架/工具的特征对比。“任务类别数”统计的是框架原生支持的大类，而不是单个具体任务的数量。

| 特性 | ManiSkill3 | Isaac Lab | RoboCasa | RLBench | OmniGibson | Habitat | AI2THOR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 并行仿真 | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| 并行渲染 | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| 并行异构仿真 | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| 大规模演示数据 | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| 真实物体物理 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| 照片级渲染 | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ |
| 房间尺度场景 | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ |
| 视觉 RL 基线 | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ | ✓ |
| 基于视觉的 Sim2Real 方案 | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| 轨迹回放/转换 | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| 任务类别数 | 12 | 5 | 2 | 1 | 2 | 1 | 1 |
| 交互式 GUI | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ | ✗ |

可以看到，RoboCasa、RLBench、OmniGibson、Habitat、AI2THOR 主要只有 CPU 仿真后端，速度往往慢一个数量级以上，研究者因而更倾向于模仿学习或运动规划，而不是在线 RL。ManiSkill3 和 Isaac Lab 是并行能力最接近的两个对手；ManiSkill3 强调自己同时占了三个位置：并行仿真、并行渲染，再加上并行异构仿真。论文也特别说明，ManiSkill3 基于并行渲染的环境与基线和 Isaac Lab 的相关工作是同期推进的。

在数据集侧，作者对比了两类路线：Open-X 规模最大但标签不一致、质量参差；DROID 用统一硬件平台改善了采集一致性，但两者都极度消耗人力，天然难以扩到互联网级规模。仿真数据这边，AI2-THOR 和 OmniGibson 有复杂房间场景却缺少现成的大规模演示生成手段；RoboCasa 用 MimicGen 放大人类遥操作演示，但 MimicGen 对任务有较多假设（末端执行器动作空间、几何变化小、人工设计阶段指示器）。ManiSkill3 的做法是混合生成：简单任务用运动规划脚本或稠密奖励 RL，复杂任务则用演示高效的在线模仿学习算法 RLPD 和 RFCL，把少量遥操作演示“滚”成大数据集。

理解了“为什么要做”之后，下一个问题是“怎么做”：ManiSkill3 在系统底层做了哪些设计，才能把速度和显存同时压下来？

## 核心机制：仿真、渲染、异构场景与任务生态

### GPU 并行仿真与渲染：快在哪里，省在哪里

ManiSkill3 的系统瓶颈优化思路很直接：减少 Python/PyTorch 层的调度开销，让仿真跑在 GPU 上，渲染交给 SAPIEN 的并行渲染器。同时渲染 RGB、深度和分割三种模态时，不同任务依然能维持很高的吞吐量。

![不同任务的并行仿真与渲染速度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/fps_vs_num_envs_different_tasks.png)

> 图解：横轴为并行环境数量，纵轴为仿真加渲染的吞吐量（FPS）。测试条件为单个 $128 \times 128$ 相机，仿真频率 120 Hz、控制频率 60 Hz（即每 2 个仿真步渲染一次），同时输出 RGB、深度和分割数据。三条曲线对应不同任务，曲线间的差距主要来自被仿真的物体几何复杂度和机器人模型差异。

在更贴近真实数据集的相机配置下，ManiSkill3 与 Isaac Lab 的差距体现在显存和扩展性上。下面这张图模拟了 Open-X、DROID 等真实数据集的相机布置，并且标注了每个数据点的显存占用。

![模拟真实相机设置下的 RGB 渲染性能对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/features/rgb_bench_realistic_cameras.png)

> 图解：横轴为并行环境数量，纵轴为 Cartpole 环境中仿真加渲染 RGB 的 FPS，数据点旁的数字是 GPU 显存占用。Isaac Lab 在超过 128 个并行环境后因显存耗尽（OOM）没有数据点；ManiSkill3 能继续扩展到更多并行环境。作者同时提醒，FPS 受物体数量、几何复杂度和仿真/渲染配置影响，这一趋势不一定原样推广到每个环境。

在 Cartpole 这个基准任务上，128 个并行环境时 ManiSkill3 只占 **3.5 GB** 显存，而 Isaac Lab 占 **14.1 GB**——显存差了 4 倍。省下来的显存不是纸面参数好看，而是直接决定 RL 能不能单卡闭环：

- 在视觉 RL 中，并行环境数超过一定规模后，FPS 收益会边际递减，显存反而成为硬约束。
- 对 TD-MPC2、SAC 这类 off-policy 算法，replay buffer 通常要存 $10^5 \sim 10^6$ 帧。算一笔账：单路 $128 \times 128$ RGB 图像、20 万帧 buffer，仅图像本体就需要约 $200{,}000 \times 128 \times 128 \times 3 \approx 9.8 \times 10^9$ 字节（至少 9 GB）显存。如果环境本身再吃掉十几 GB，单卡很容易爆显存。
- 显存占用低，意味着 replay buffer、更大的视觉骨干网络甚至视觉语言动作（VLA）模型都能留在 GPU 上训练和推理，不用在 CPU 和 GPU 之间倒数据。

当然，作者很坦诚地指出了对比口径问题：Isaac Lab 并行渲染用的是**光线追踪（ray-tracing）**，ManiSkill3 这里用的是 SAPIEN 的**光栅化（rasterization）**渲染器。光栅化在速度上天然占优；Isaac Lab 展示的是其最快渲染设置，调高每像素采样数等参数可以换更好的画质。ManiSkill3 自身也支持光线追踪模式，但光追模式不做并行化。

![ManiSkill3 与 Isaac Lab 的 Cartpole 渲染输出对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/cartpole-comparison.png)

> 图解：Cartpole 基准任务在 $640 \times 480$ 分辨率下的并行渲染结果。上排是 ManiSkill3，下排是 Isaac Lab，展示各自的 RGB 和深度图像输出。可以看到两者都能正确呈现场景几何与深度结构，但由于底层渲染技术（光栅化与光线追踪）不同，光影细节存在风格差异。

并行渲染还解锁了一种新的领域随机化（Domain Randomization）尺度：不再只是给单个环境换灯光，而是可以同时开上千个环境，每个环境挂不同内外参、不同安装方式（固定或腕部挂载）的相机，并随机化物体纹理。

![1024 个并行环境中的视觉领域随机化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/visual_domain_randomizations.png)

> 图解：StackCube 和 PushT 两个任务各开启 1024 个并行环境后的渲染采样，图中展示其中 4 个环境的子集。上排展示相机位姿（pose）随机化带来的视角差异，下排展示物体纹理（texture）随机化。原始渲染分辨率为 $128 \times 128$，图中做了放大以便观察；深度和分割通道同样并行生成但未画出。

除了 RGB、深度和分割，ManiSkill3 还支持**并行渲染点云（pointcloud）和体素（voxel）**，这对 VoxPoser、PerAct、DP3 这类 3D 表征路线很重要。数字孪生评测方面，ManiSkill3 移植了 SIMPLER 中的 4 个环境，用 $640 \times 480$ 大分辨率并行渲染和灵活的 GPU 并行控制器去匹配真实机械臂。用 ManiSkill3 评测 Octo 这类通用策略时，评测速度可达真实世界执行速度的 60–100 倍（无需人工监督），大约是原版 SIMPLER 数字孪生的 10 倍。

### 异构 GPU 仿真：同一批次里装下不同机构

传统批量仿真喜欢“复制粘贴”：1024 个环境，每个环境里的柜子必须一模一样，只是初始关节角不同。ManiSkill3 支持的**异构 GPU 仿真（Heterogeneous GPU Simulation）**允许每个并行环境拥有不同的物体几何、不同数量的物体、不同自由度的关节机构，并且照样一起并行渲染。

![异构 GPU 仿真实例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/heterogenous-sim.png)

> 图解：ManiSkill3 中的异构并行仿真示例。同一批次的并行环境里可以放置不同自由度的关节物体（articulations）或不同数量的场景物体，每个环境仍可独立完成物理仿真和第三视角渲染。

两个具体例子很能说明它的用途：

- **OpenCabinetDrawer**：每个并行环境生成一个不同的柜子（抽屉关节自由度、结构不同），并随机指定一个要拉开的抽屉连杆。策略可以同时在 PartNet-Mobility 数据集的众多柜子上训练，而不是反复拟合单个柜子的过拟合解。
- **Pick Clutter YCB**：每个环境里随机撒不同数量的 YCB 物体堆叠在一起，再随机指定其中一个为目标抓取物。PPO 这样的算法可以在同一批 rollout 里见到整个 YCB 物体集的多样化样本。

异构仿真的聪明之处不在于“能放不同模型”，而在于把不同自由度的关节机构管理抽象掉了。对上层 RL 算法来说，接口依然是规整的向量观测和动作；复杂的 GPU 显存排布由框架底层消化，泛化训练才能从“技巧”变成“默认选项”。

### 12 类任务与 20+ 机器人：给模板，而不只是堆关卡

ManiSkill3 原生提供 12 类环境模板和 20 多种机器人本体（包括机械臂、移动机械臂、四足、人形、浮动夹爪、灵巧手等）。作者的定位很明确：重点不是某一个类别里塞最多的关卡，而是给足覆盖不同问题形态的模板和开源实现，让用户能照着改出自己的任务。下面这张图展示了其中 16 款机器人。

![ManiSkill3 支持的机器人本体示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/robot-lib.png)

> 图解：ManiSkill3 支持的 16 款代表性机器人渲染图，均可同时用于 CPU 和 GPU 仿真，涵盖移动操作臂、浮动夹爪、四足、人形和不同构型的机械臂等。完整机器人列表和细节文档由项目官方文档维护。

这 12 类任务并不是简单地改个场景贴图，每一类在物理和工程实现上都有针对性的取舍：

- **桌面操作（Table-top Manipulation）**：控制单臂或双臂完成抓取、插销（peg insertion）、装配、推物体等，典型本体如 Franka Panda、UR5。实现上会禁用物理上不可能发生的自碰撞，并简化部分机器人的碰撞网格以提速。下图展示了 PegInsertionSide 任务中从初始状态到抓白橙色插销对准盒子的目标状态。

  ![桌面操作任务示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/envs_and_robots/PegInsertionSide-v1.png)

  > 图解：桌面操作代表任务 PegInsertionSide-v1。左为初始状态，右为完成状态：机械臂需要抓起白橙色插销并插入盒子的孔位中。这类接触密集型任务是测试视觉 RL 和模仿学习的基础关卡。

- **移动操作（Mobile Manipulation）**：带移动底盘的机械臂（默认支持 Fetch，也支持 Stretch 这类形态），做开关柜门/抽屉、从地面拾取放到台面等任务。为了提速，底盘不模拟轮子转动，而是像 AI2-THOR、Habitat 那样用一个关节控制前后移动、一个关节控制旋转；Fetch 的模型和碰撞网格也做了简化和自碰撞忽略。

  ![移动操作任务示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/envs_and_robots/OpenCabinetDrawer-v1.png)

  > 图解：移动操作代表任务 OpenCabinetDrawer-v1。左为初始状态，右为完成状态：移动机械臂需要抓住绿色球体标记的柜门/抽屉把手并将其拉开。

- **房间尺度场景（Room-scale Scenes）**：内置 Habitat 的 ReplicaCAD、HSSD 作者编译的全部 AI2-THOR 场景，以及 RoboCasa 场景，可开启光追 shader 获得照片级画质。AI2-THOR、Habitat 原生多依赖慢速 CPU 仿真/渲染和“魔法抓取”（magical grasp，缺乏真实接触物理），RoboCasa 虽然有接触物理和真实感场景，但仿真加渲染只有约 25 FPS；ManiSkill3 在复杂 ReplicaCAD 环境中仿真加渲染可达约 2000+ FPS。实现上用 CoACD 对 AI2-THOR 物体做凸分解生成可正确抓取的非凸碰撞网格，修正 ReplicaCAD 中建模有误的关节碰撞体，并人工标注桌子、电视、钟表、挂画等为运动学固定物体（kinematic），苹果、球棒、杯子等保持动态仿真，以平衡速度与可交互性。
- **运动控制（Locomotion）**：四足（如 AnyMAL-C）或人形（如 Unitree H1）从起点走到目标位置。借鉴 Isaac Lab 的做法，大量删减躯干碰撞网格，只保留足部、脚踝和身体主体碰撞体，并收窄关节极限，避免随机动作让机器人轻易摔倒。

  ![运动控制任务示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/envs_and_robots/AnymalCReach-v1.png)

  > 图解：运动控制任务 AnymalCReach-v1。四足机器人需要通过四条腿的运动到达绿色目标点。

  ![AnyMAL-C 视觉网格与碰撞网格对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/envs_and_robots/anymal-visual-collision.png)

  > 图解：AnyMAL-C 四足机器人的视觉网格（左/外轮廓细节丰富的一侧）与简化碰撞网格对比。碰撞模型去掉了大部分躯干细碎几何，只保留足端、脚踝和主干碰撞体，能显著降低 PhysX 碰撞检测开销。

- **人形 / 双臂操作（Humanoid / Bi-manual Manipulation）**：用 Unitree H1 或双臂平台做操作。相比 RoboCasa、BiGym，ManiSkill3 提供 GPU 并行且开箱可用的 RL 环境（Isaac Lab 当时未开箱提供此类任务）。部分带腿本体默认把腿固定住，让学习算法专注上半身操作以加快收敛，同时也保留全关节可控的更难版本。

  ![人形搬运任务示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/envs_and_robots/UnitreeG1TransportBox-v1.png)

  > 图解：人形操作任务 UnitreeG1TransportBox-v1。左为初始状态，右为目标状态：人形机器人需要用双臂搬起箱子并运送到另一张桌子上。默认简化版本固定腿部关节，聚焦操作学习。

- **多智能体机器人（Multi-Agent Robots）**：同一仿真中控制多台异构或同构机器人协作（如多个四足、多臂交接物体）。默认动作空间遵循 PettingZoo 规范，用字典键区分不同可控智能体；不做多智能体 RL 的用户也可以通过官方 wrapper 把动作空间压平成单个向量。

  ![多智能体任务示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/envs_and_robots/TwoRobotPickCube-v1.png)

  > 图解：多智能体任务 TwoRobotPickCube-v1。左为初始状态，右为目标状态：左侧机器人需要把方块推向另一侧，交给另一台机器人完成抓取。

- **绘画 / 清洁（Drawing / Cleaning）**：模拟在画布上画线或擦掉桌面污渍。ManiSkill3 当时是唯一原生支持这类任务 GPU 并行化和并行渲染的框架。实现技巧很取巧：预先建好数千个极薄的圆柱体代表“墨水”或“污渍”，绘画时初始全部藏起来，工具靠近表面时把圆柱体移动到笔尖下方的表面上；清洁时反过来，初始全部可见，清洁工具扫过就移除对应圆柱体。由于不强调复杂抓握笔杆本身，求解器的位置/速度迭代次数也调低以提速。

  ![绘画任务示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/envs_and_robots/DrawLetterA-v1.png)

  > 图解：绘画任务 DrawLetterA-v1。左为空白画布与工具的初始状态，右为完成状态：机器人用工具按指定 SVG 文件描述的线段画出字母“A”。

- **灵巧操作（Dextrous Manipulation）**：多指灵巧手在密集接触下做手内操作，例如原地旋转物体到目标朝向。ManiSkill3 和 Isaac Lab 都支持这类 GPU 并行任务，实现上没有做激进的碰撞简化，并在灵巧手不同部位提供触觉传感器信号。

  ![灵巧手操作任务示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/envs_and_robots/RotateSingleObject-v1.png)

  > 图解：灵巧操作代表任务 RotateSingleObject-v1。多指灵巧手需要将手中的物体原地旋转到指定目标朝向。

- **视觉触觉操作（Vision-Tactile Manipulation）**：依赖图像化触觉信号解决视觉遮挡下的操作，例如钥匙插入锁孔。相关环境移植自 2024 ManiSkill 视觉触觉技能学习挑战赛，物理上把硅胶触觉传感器建模为软体，针对 Sim2Real 做了深度调优（因此也不做常规刚体那样的批量并行）。

  ![视觉触觉任务示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/envs_and_robots/ms-vitac.png)

  > 图解：视觉触觉代表任务钥匙插入。左上为仿真场景，右上为对应的真实世界场景，下方为仿真与真实触觉传感器输出的触觉反馈图像对比。

- **经典控制（Classic Control）**：CartPole 平衡、Hopper、Ant 等标准控制任务。ManiSkill3 用 MJCF 加载器直接读取 DM-Control 原始 MJCF 模型，并调校 PD 关节位置控制参数以对齐 DM-Control/Mujoco 中的动力学表现，同时支持 GPU 并行仿真和渲染。

  ![经典控制任务示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/envs_and_robots/ms-control-envs.png)

  > 图解：ManiSkill3 内置的经典控制环境，包括 CartPoleBalance、Hopper 和 Ant。这类轻量任务常被用作并行仿真吞吐量基准测试（本文的 Cartpole 对比即属此类）。

- **数字孪生（Digital Twins）**：分 Sim2Real（仿真训练、真机部署）和 Real2Sim（真实训练的策略放进高保真仿真评测）两个方向，支持绿幕背景合成、纹理匹配、触觉软体仿真等，具体指标在后面的 Sim2Real / Real2Sim 章节展开。
- **软体操作（Soft Body Manipulation）**：挖沙、倒水等可变形物体任务，沿用 ManiSkill2 的双向耦合刚体-MPM（物质点法）仿真。由于单个软体环境就会占用相当大一部分 GPU 算力才能保证单环境运行够快，软体环境**没有做批量并行**。

### 面向开发者的统一 API：把张量索引藏进对象里

GPU 并行环境写起来最劝退的地方，是满屏的张量切片和 buffer 索引。IsaacGymEnvs 要求用户自己实例化存放根节点位姿、关节角的 GPU buffer；Isaac Lab 提供了半面向对象的 articulation 接口，但取具体数据时仍经常要和索引打交道。ManiSkill3 的做法是提供一套从 articulation/actor 一路到底层 link、joint、mesh 的完整面向对象 API。

以开柜门任务中写奖励函数为例：你需要拿到抽屉连杆上把手网格的位姿，以及抽屉与柜体之间的关节角。三个框架的写法对比如下（由实际代码简化）：

![三个框架计算把手位置与抽屉关节角的代码对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/code-comparison-open-cabinet-task.png)

> 图解：在三个 GPU 仿真框架中计算柜门把手抓取位置和抽屉关节角的代码对比。ManiSkill3 通过 `actor` 到 `link` 再到 `joint` 的属性链直接访问目标对象，不需要手动维护关节名称到索引的映射表，代码更接近普通单环境仿真写法。

位姿（Pose）操作也做成了对象和方法链。假设有两个位姿 $P_1, P_2$，想计算 $(P_1 P_2)^{-1} P_1^{-1}$，批量 Pose 对象可以直接链式调用乘法和求逆方法，而不必手写四元数/齐次矩阵拼接和张量广播：

![批量位姿变换代码对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/code-comparison-pose-transformations.png)

> 图解：批量位姿变换的代码对比。ManiSkill3 将位姿封装为 batched Pose 对象，支持类似 `p1.mul(p2).inv().mul(p1.inv())` 的方法链式表达，相比直接操作底层旋转和平移张量的写法更短、更不易写错维度。

机器人定义方面，ManiSkill3 原生同时支持 URDF 和 Mujoco MJCF 两种格式，并内置了可在运行时配置的 GPU 并行关节位置控制器和逆运动学（IK）控制器。IK 基于 PyTorch Kinematics 在 GPU 上并行求解。针对新手导入复杂机器人时容易卡住的碰撞体和仿真参数调优，官方也提供了专门的教程。这个 API 设计的价值很直接：**把写任务模板的心智成本降下来，异构场景和自定义奖励才容易推广开**。

### 可扩展的演示数据生产线与轨迹回放

有了快环境，还要解决“数据从哪来”。ManiSkill3 构建了三层递进的演示采集管线：

1. **运动规划脚本生成**：适合结构简单、几何关系明确的任务，直接写开源规划器批量跑轨迹。
2. **收敛 RL 策略生成**：适合稠密奖励好定义的任务，先训出收敛策略再大规模 rollout。
3. **少量遥操作 + 在线模仿学习放大**：适合难写奖励、难写规划器的复杂任务。先用遥操作收约 10 条演示，再用 RFCL 或 RLPD 快速在线学习出泛化策略，最后用策略 rollout 出海量演示。

与数据生成配套的是从 ManiSkill2 改造的**轨迹回放工具**。它同时兼容 CPU 和 GPU 仿真数据，支持在回放时更换观测模态（例如从 state 改成 RGBD、更换渲染 shader）以及奖励类型（稠密或稀疏）。对于 Franka 机械臂任务，工具还支持动作空间转换（如关节位置控制转末端位姿增量控制）。

最实用的一点是**跨机器、跨并行度的回放能力**：框架通过对每个并行环境显式控制随机化和 RNG 种子，让在大显存显卡上用 1024 并行环境录的数据，可以拿到显存较小的机器上用更少并行环境回放并重新渲染观测。这对没有同款显卡的复现者非常友好。

解决了环境、渲染和 API 之后，下一个瓶颈是“人怎么参与”：复杂任务写不出奖励函数时，需要高质量遥操作演示，更需要把仿真里学到的视觉策略无损耗地搬到真机。下面看 ManiSkill3 在数据闭环和 Sim2Real 上的设计。

## 数据闭环与真机迁移：VR 遥操作、数字孪生与零样本 Sim2Real

### VR 遥操作系统：60 Hz 沉浸反馈与 20 Hz 异步动作映射

ManiSkill3 内置了一套与框架深度集成的 VR 遥操作系统。它不像部分网页端方案那样主打“跨公网远程可访问”，而是优先保证本地沉浸感、宽视场和“手在哪、末端执行器就在哪”的空间对齐，减少操作员为手眼偏差做心理补偿的负担。

![VR 遥操作系统实拍与画面](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/vr_example.png)

> 图解：VR 遥操作的三联展示。左：操作员佩戴 Meta Quest 3 头显，用手部姿态实时控制仿真中的机器人运动；中：VR 头显内呈现的 360 度全景仿真场景；右：录制后的轨迹回放界面。

这套系统在协议层基于 Steam 的 OpenVR 客户端协议，同时兼容主流 VR 设备。底层链路是 OpenVR 对接 SteamVR 和 ALVR（Air Light VR），把不同硬件的姿态数据统一成 OpenVR 格式；上行接收头显内外参、手柄位姿以及硬件支持时的手腕/手指姿态，下行通过 ALVR 串流 **4K 分辨率双目视频，帧率 60 Hz**。为了照顾计算较重的动作转换算法，VR 视觉反馈回路跑在 60 Hz，而姿态到机器人动作的翻译器异步跑在 **20 Hz**。

![VR 遥操作系统架构](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/vr_overview.png)

> 图解：VR 遥操作系统数据流。操作员的手腕、手部姿态由 VR 设备实时捕获并流式传给服务器，服务器将其重定向（retarget）为机器人关节命令下发给机器人；同时仿真或真实点云渲染出的双目立体视频回传到 VR 头显形成闭环。

整个系统用 SAPIEN 高速渲染高分辨率双目视频（真机遥操作则用深度相机点云实时渲染双目画面），并提供 Docker 镜像简化 SteamVR 的复杂部署。从任务覆盖看，它既能做充电接口、插销这类高精度插入，也能做双 XArm7 拧瓶盖等多臂协同任务，还能驱动浮动三指手、Inspire 手、Allegro 手等不同末端。

![多任务多本体 VR 遥操作演示](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/vr_demo.png)

> 图解：VR 遥操作跨任务、跨本体演示。上排：Panda 机械臂做充电接头插入（左）和插销插入（右）等精细操作；中排：双臂 XArm7 协同抓握并拧开瓶盖；下排从左到右依次为 XArm7 夹爪、浮动 Delto 三指手、XArm7 配 Inspire 灵巧手、双臂 XArm7 配 Ability 灵巧手、浮动 Allegro 手，以及真机 XArm7 夹爪实时遥操作抓物。

把人的动作映射成机器人动作，系统拆成三个控制模块：

**1. 手臂控制模块（Arm Control）**

直接把手腕绝对位姿映射到机器人末端，常会因坐标系定义不同而出怪动作——比如人手手腕坐标轴和机械臂末端坐标轴并不重合。

![手腕坐标系与机器人末端坐标系错位示意](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/vr_ee_frame.png)

> 图解：人手手腕参考系（左）与机器人末端参考系（右，以 Inspire 灵巧手为例）的朝向差异示意。如果直接照搬绝对姿态而不做标定转换，机械臂末端会出现不符合直觉的偏转。

ManiSkill3 的做法是：为常见机械臂提供开箱即用的坐标变换配置，并附带 GUI 和工具帮助自定义机器人计算变换矩阵。运动学求解上用 Pinocchio 库实现的改进版闭环逆运动学（CLIK）。针对双肩带滑动关节、两个末端耦合的双臂机器人，作者把两个末端目标位姿误差合并求解：对 $n$ 个关节、两个耦合末端 $EE_i$（目标位姿 $T_i$），单独分别解 IK 误差大、普通迭代收敛慢，这里通过计算**拼接雅可比矩阵（concatenated Jacobian）**同时优化两个末端误差，收敛更快更准。

此外，模块用取值在 $[0, 1]$ 之间的**软掩码（soft mask）**代替非 0 即 1 的关节锁定掩码——掩码值越小，对应关节被允许的运动幅度越小，从而在最小二乘意义下抑制不想要的关节动作。送入 IK 前还会对末端位姿做 SE(3) 群滤波以保证手臂运动平滑。

**2. 手部控制模块（Hand Control）**

沿用 AnyTeleop 等工作的思路，把手指重定向写成优化问题，用 NLopt 求解器求解：

$$
\min_{q_t} \sum_{i=0}^N \left\| \alpha^i v_t^i - f_i(q_t) \right\|^2 + \beta \left\| q_t - q_{t-1} \right\|
$$

其中 $q_t$ 是 $t$ 时刻机器人手部关节位置，$v_t^i$ 是人手第 $i$ 个关键点向量，$f_i(q_t)$ 是机器人正运动学给出的对应关键点向量。$\alpha^i$ 是按关键点单独设置的尺度因子，补偿人手与机器人手掌大小差异（拇指和小指的长度比例差很多，统一缩放会失真）；$\beta$ 控制相邻帧关节位置的正则项权重，保证时间连续性。

对不同末端还有细化映射：灵巧手映射“指尖到掌根”的向量（Inspire 手额外加入“拇指掌指关节到拇指尖”的向量提升拇指精度）；普通夹爪则只取人拇指尖与食指尖之间的一个向量，对应夹爪上下两端，捏合手指就能直观开合夹爪。

**3. 手柄控制模块（Controller Control）**

用实体 VR 手柄做简单可靠的夹爪触发等控制。像 Apple Vision Pro 这种不带物理手柄的设备也做了适配：通过夹持（clip）动作手势触发夹爪闭合。

遥操作要丝滑，还有一个关键：**空间对齐**。早期方案没对齐人手与机械臂的空间位置，操作员得不停补偿视差。ManiSkill3 让机器人末端对齐人手的绝对位置；真机遥操作时，用标定工具 EasyHec 求出环绕真实机器人的深度相机位姿，把真实场景点云投影进 VR 头显，与虚拟机器人叠成同一个“数字孪生”空间。这样仿真里调好的控制信号，在真机上产生完全一致的动作。

![仿真与真机遥操作的空间对齐](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/vr_sim2real.png)

> 图解：遥操作数字孪生的空间对齐示意。左为纯仿真测试环境，中为真实世界遥操作布置，右为深度相机采集的真实点云与仿真中的虚拟机器人精确重叠后的画面。只要机器人位置、正逆运动学和控制接口对齐，同一人类控制输入在仿真和真机中就会产生相同动作。

### Real2Sim 与触觉 Sim2Real 数字孪生

数字孪生在 ManiSkill3 里分两类用途：Sim2Real 关心“仿真训完能不能直接上真机”，Real2Sim 关心“真机训出来的通用模型放进仿真评测，结果能不能代表真机表现”。

![ManiSkill3 支持的三类数字孪生](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/features/digitaltwins.png)

> 图解：ManiSkill3 中的三类数字孪生，上排为真实世界布置，下排为对应仿真环境。左：经过领域随机化的抓方块 Sim2Real 数字孪生；中：视觉触觉钥匙插入任务的数字孪生；右：放勺子任务的 Real2Sim 数字孪生。

在 Real2Sim 方向，ManiSkill3 把 SIMPLER 的 4 个任务做了 GPU 并行化移植，保留了原版的真实图像绿幕合成和纹理匹配技巧。用通用机器人模型 Octo 和 RT-1X 在这 4 个任务上评测，仿真成功率与真实成功率的相关系数达到 **0.9284**，平均最大排序违背指标 MMRV（Mean Maximum Rank Violation，衡量真实与仿真策略排名一致性，越低越好）为 **0.0147**，与 SIMPLER 原论文报告的数值非常接近。

![SIMPLER 任务的仿真与真实评测一致性](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/simpler_real_sim_eval.png)

> 图解：Octo 和 RT-1X 等通用机器人模型在 4 个任务上的真实成功率与仿真成功率对比。各模型在两个域中的相对表现高度吻合，相关系数和 MMRV 指标接近 SIMPLER 原论文，说明显存和速度的大幅优化没有破坏数字孪生的评测保真度。

在 Sim2Real 方向，除了下面要细讲的刚体抓方块案例，还有视觉触觉插入案例：硅胶触觉传感器被建模为软体，在对应视觉触觉 Sim2Real 工作中取得了 **95.08%** 的真实世界成功率（详细实验见原触觉工作 Chen et al., 2024）。

### 300 美元机械臂的视觉 Sim2Real：完整复现细节

为了证明并行渲染和异构/领域随机化不是跑分玩具，作者给出了一套端到端、可复现的视觉 Sim2Real 方案：硬件用 **300 美元的 Koch v1.1 机械臂**加一部手机摄像头（第三人称视角），软件接口用开源的 Hugging Face LeRobot 库。相比昂贵的高精度工业臂，Koch 的电机精度更差、部署难度反而更高；能在这套低成本硬件上零样本成功，换到更精密机械臂上通常更有利。

过去可复现的 Sim2Real 数字孪生方案各有取舍：TRANSIC-Envs 依赖 ArUco 标记做位姿估计，不支持纯视觉反馈；Dextreme 做更复杂的手内方块旋转，但同样依赖准确状态估计而非高效视觉输入。ManiSkill3 这里刻意选一个比 Dextreme 简单的准静态抓方块任务，先把“纯 RGB 视觉 RL 大规模训练 -> 零样本部署”的链路打通。

整套方案**不用任何演示数据、不用物体位姿等特权信息**，观测只有 RGB 和关节量，动作是连续关节级输入。

![绿幕背景合成与对齐可视化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/baselines/koch_simvsreal.png)

> 图解：Koch-v1.1 机器人上的绿幕（green screening）背景合成效果。左：真实摄像头 RGB 画面；中：仿真与真实画面叠加用于检查相机位姿对齐精度；右：仿真渲染的机器人与方块叠加到真实背景上的效果。注意动态物体（方块、机械臂）没有绿幕，它们由物理引擎正常渲染。

视觉域差怎么抹平？核心手法是**绿幕合成 + 领域随机化**：

- **绿幕原理**：把真实世界背景图贴进仿真场景当背景，再用环境的**分割图（segmentation map）**把方块和机械臂这些动态前景抠出来，不让它们被绿幕覆盖。这样网络看到的背景纹理和真机一致，前景交互完全由物理引擎生成。
- **随机化的分工**：任务无关的随机化包括相机位姿、光照方向和机器人位姿；抓方块任务额外随机化方块尺寸、颜色和摩擦系数。

为了把实现细节讲透，附录给出了完整的数学设定。

**控制器与动作空间。** 仿真和真机统一使用目标关节位置增量控制器（delta target joint position），控制频率 30 Hz。在 $t=0$ 重置时记录初始目标关节位置 $\bar{q}_t = q_t$，每步按策略输出累加：

$$
\bar{q}_{t+1} = \bar{q}_t + a_t
$$

策略网络预测的动作 $\hat{a}_t$ 先截断到 $[-1, 1]$，再线性反归一化到 $[l, h]$ 区间：$a_t = \frac{\hat{a}_t (h - l)}{2}$。Koch 臂取 $l = -0.05$、$h = 0.05$，即每个关节每步最多变化 $0.05$ 弧度。仿真里把 $\bar{q}_t$ 设为 PhysX 的 PD 目标，真机里通过 API 下发目标关节位置。选这种控制器的原因是**准静态任务（物体只有被机械臂碰到才动）下动力学域差最小**：只要真机和仿真在一个控制周期内都到达 $\bar{q}_t$，两边状态就对齐；对抛接等动态高频任务，这套假设就不够了。

**观测空间。** 包含本体感知和视觉两部分：关节当前位置 $q_t$、目标位置 $\bar{q}_t$（带上目标值让问题满足马尔可夫性，RL 更好学）、每控制步采集的 $128 \times 128$ RGB 图像，以及一个**二值“是否抓住物体”标志**。

这个标志的计算很朴素：检查夹爪关节实际位置与目标位置之差是否在 $0.02$ 弧度以内——如果夹爪指令闭合却差了一点点走不到位，说明中间夹住了东西。为什么非要加它？因为方块被抓起来后会被夹爪连杆从第三人称相机视角挡住（自遮挡），策略光看 RGB 很难分辨抓没抓住，这个标志直接解决了遮挡盲区，而且在真机上不需要额外感知栈。

**领域随机化分三个时间尺度执行：**

- **每个仿真步（timestep）随机化**：相机位置在世界坐标系 $x, y, z$ 三个方向各随机平移最多 2.5 cm，足以覆盖仿真相机与真实手机粗略对齐时的安装误差。
- **每次环境重置（reset）随机化**：初始关节位置 $q_0$ 从 $\mathcal{N}(q_R, 0.02)$ 采样（$q_R$ 是真机每次重置设定的关节位置）；方块位置在机械臂前方 $10\text{ cm}^2$ 的正方形区域内均匀采样，$z$ 轴旋转角完全随机。
- **每次环境重配置（reconfiguration）随机化**：重配置允许更换资产、材质等启动后不可变的仿真属性，耗时比普通过重置长，所以不每次重置都做。方块边长均匀采样自 $[1.5, 2.25]$ cm，摩擦系数采样自 $\mathcal{N}(0.3, 0.025)$，方块颜色均匀采样全部 RGB 值，机身颜色围绕基准色 $c$ 采样 $\mathcal{N}(c, 0.05)$，电机颜色围绕基准色 $m$ 采样 $\mathcal{N}(m, 0.05)$（颜色 RGB 缩放到 $0 \sim 1$）。

![仿真与真机起始状态分布](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/vision_sim2real/reset_dist_sim2real-min.png)

> 图解：仿真环境与真实环境中重置后初始状态（reset distribution）的采样图像对比。可以看到方块初始位置、朝向和机械臂姿态在两者覆盖的范围内一致，画面中还包含了经过绿幕合成后的真实桌面背景。

**奖励函数。** 用 $\mathbb{I}_{\text{grasped}}$ 表示抓住方块，$\mathbb{I}_{\text{touch\_table}}$ 表示夹爪碰撞桌面，$\mathbb{I}_{\text{tcp\_close}}$ 表示工具中心点（两指之间的 TCP 点，位置 $x^{\text{tcp}}_t$）距离方块位置 $x^{\text{cube}}_t$ 小于方块边长的一半。记两指方向向量为 $\vec{g}$（从第一指指向第二指），方块边长为 $c$，奖励为：

$$
\begin{aligned}
r_t(s, a) = &\; r_{\text{dist}}(x^{\text{tcp}}_t, x^{\text{cube}}_t, 15) + r_{\text{orient}}(\vec{g}) \\
& + 2\mathbb{I}_{\text{tcp\_close}} \, r_{\text{dist}}(\|\vec{g}\|, c, 40) \\
& + \mathbb{I}_{\text{grasped}} \left( 1 + 3 r_{\text{dist}}(q_t, q_R, \frac{4}{\pi}) \right) - 2\mathbb{I}_{\text{touch\_table}}
\end{aligned}
$$

其中距离核函数为 $r_{\text{dist}}(x, y, z) = 1 - \tanh(z \cdot \|x - y\|)$，方向项为 $r_{\text{orient}}(\vec{g}) = 1 - \left(\vec{u} \cdot \frac{\vec{g}}{\|\vec{g}\|}\right)$，$\vec{u}$ 是竖直向上的单位向量。直觉上：$r_{\text{orient}}$ 鼓励两指连线垂直于桌面法向（也就是夹爪横着从侧面去夹方块，而不是竖着戳下去）；抓住后奖励把关节拉回初始复位目标 $q_R$ 附近，实现“抓起并放回目标区域”的完整任务。奖励里没有额外惩罚动作范数 $\|a\|$，因为控制器本身的 $l, h$ 限幅已经把单步最大关节加速度和位移限制在真机安全范围内。

训练用 PPO + Nature CNN 骨干处理图像，并行环境数 256，环境重配置频率设为 **10**（每 10 次重置允许做一次资产/材质级重配置，在随机化多样性和重置速度之间折中）。总共训练 **1500 万（15M）样本**，在单张 RTX 4090 上耗时约 **1 小时**。训练完成后直接用仿真里同一个增量控制器做真机零样本部署。

![Koch 抓方块仿真与真实成功率曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/baselines/koch_pickcube_sim2_success_rates.png)

> 图解：Koch 抓方块任务在仿真（sim）和真实世界（real）中的成功率随训练步数的变化。横轴为训练进度对应的检查点（每个种子取 14 个中间 checkpoint），纵轴为成功率，分别统计“抓住方块”子任务和包含抓取、抬起并放回目标位置的“完整成功”。3 个训练种子的每个 checkpoint 在仿真和真机上各测 8 次，使用不同颜色和尺寸的方块，阴影区域为 95% 置信区间。仿真与真实成功率随训练同步上升，相关性良好。

最终 checkpoint 在 3 次独立训练、每次真机测试 8 轮（覆盖不同尺寸、颜色和起始位姿的方块）中共取得 **$22/24 = 91.6\%$** 的成功率。更有意思的是两个细节：一是仿真曲线和真机曲线趋势吻合，说明这类 ManiSkill 数字孪生能比较准确地预判策略在真机上的水平；二是仿真里其实**没有精细建模阴影，也没还原机械臂裸露的电线**，策略照样学会了真机抓取——它主要依赖方块和夹爪的几何关系，而不是像素级完美复刻背景。

## 算法基线与实验结果：RL 与模仿学习的表现

环境跑得快，还得证明上面能训出好策略。ManiSkill3 提供了覆盖 RL、离线模仿学习、在线模仿学习和 VLA 评测的基线矩阵。

### 强化学习基线：墙钟时间与样本效率分开调

RL 基线分为两条配置路线，这个区分很务实，因为“训练到成功花了多少分钟”和“消耗了多少环境样本”经常是两回事：

- **墙钟时间高效（Wall-time Efficient）**：包含基于 CleanRL 实现的向量化 PyTorch PPO 和 SAC（引入 LeanRL 的 `torch.compile` 与 CUDA Graphs 加速），以及 model-based RL 代表 TD-MPC2。超参数以最小化训练墙钟时间为目标，不太计较样本效率。
- **样本高效（Sample Efficient）**：包含除 PPO 外的上述算法（SAC、TD-MPC2），调参方向改成更多梯度更新步数、更少环境交互步数。

**PPO 的网络与训练细节**如下：

- **网络结构**：状态观测任务用 actor/critic 分离的 MLP，各含 3 个 256 单元隐藏层加 Tanh 激活；视觉任务共享一个 NatureCNN 特征骨干（沿用 Stable Baselines 3 默认视觉配置）。
- **并行规模**：状态任务尽量开到最多 4096 个并行环境，RGB 视觉任务一般用 **256 到 1024** 个并行环境（超过这个区间 FPS 收益边际递减，显存却持续上涨）。
- **关键超参**：折扣因子默认偏低取 **0.8**（多数任务经验上效果好），不行再上调到 0.99；GAE $\lambda$、最大回合步数和并行环境数是逐任务重点调的三个量。每次 rollout 从每个并行环境采的步数一般取 16 或 32，能小则小；但 PegInsertionSide 这类长时序依赖任务压太低会学不出来。
- **Partial resets（部分重置）**：所有实验默认开启。已到达成功或失败终态的环境立即提前重置，不用等整个批次里慢吞吞的回合一起结束，减少无效状态采样。
- **重配置频率（reconfiguration frequency）**：训练环境默认设 0，即重置时不改变物体形状等启动后固定属性（并行环境本身数量够多，初始多样性已足够）；Sim2Real 等需要更强几何泛化的场景才设非零值。

**TD-MPC2 的改造与配置**：

- 状态任务沿用原版架构；视觉任务把编码器改成能处理 $128 \times 128$ 图像，额外加一层卷积处理 RGB，并加一个独立的 MLP（一层 256 单元、一层带 LayerNorm 的 512 单元线性层）处理关节位置、目标位置等外部状态，两路特征再用一个 512 单元线性层融合。Actor、critic 保持原版。
- 墙钟高效模式用 **32 个 GPU 并行环境**，只重点调 replay buffer 大小和控制模式：视觉任务 buffer 设 **200K**，状态任务设 **1M**；样本高效模式则只用 **1 个 CPU 环境**（并行数少、每帧数据对应的梯度更新多，通常样本效率更高）。控制模式上，墙钟模式一般用更快的 delta 关节位置控制，但 PickCube-v1 这类机械臂难以在目标点稳定悬停的任务会改用 delta 末端执行器位置控制。

### PickCube 训练速度：GPU 对 CPU 的硬对比

正文直接对比了 PPO 在 ManiSkill3（GPU 仿真+渲染）与上一代最快的仿真+渲染框架 ManiSkill2（CPU 仿真）上的训练墙钟时间。测试平台是 RTX 4090，任务为 PickCube：Franka 机械臂抓起随机初始化的方块，举到随机目标位置并保持静止。视觉版不提供方块位姿等真值，策略只能看本体感知和第三人称相机渲染的 **$128 \times 128$ RGB 图像**。两组实验的超参都专门调成“最快训练时间”。

![PPO 在 GPU 与 CPU 仿真上的训练墙钟时间对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/baselines/pickcube_success_rate_walltime.png)

> 图解：横轴为训练墙钟时间（wall-clock time），纵轴为平均成功率，实线为 5 个随机种子的平均值，阴影为 95% 置信区间。对比 PPO 在 ManiSkill3 GPU 仿真与 ManiSkill2 CPU 仿真上的表现：基于状态观测的 PickCube 在 GPU 仿真下约 1 分钟达到接近 100% 成功率，相对 ManiSkill2 提速 15 倍；基于 RGB 观测配合并行渲染约 10 分钟解决，提速 8 倍。

这组数据的意义在于：**视觉 RL 的训练时间单位从“小时”变成了“10 分钟”**。而且提速主要来自数据生成吞吐，不需要改 RL 算法本身。附录也把完整的 PPO 和 TD-MPC2 训练配置与曲线放在公开 Wandb 页面，方便核对逐环境超参。

### 模仿学习基线：数据怎么采的，比算法名字更影响结果

ManiSkill3 的 LfD（Learning from Demonstrations）基线分两类：

- **离线模仿学习**：提供 Behavior Cloning（BC）、Diffusion Policy（DP）、Action Chunking Transformer（ACT）、PerAct。同时支持评测（不支持训练）若干 VLA 模型——Octo、RT-X 和 RDT-1B（附录补充说明 RDT-1B 也支持在少量 ManiSkill3 演示上微调后再评测）。在仿真数据上从头训练 VLA 模型被列为未来工作。
- **在线模仿学习**：提供 RLPD（Reinforcement Learning from Prior Data）和 RFCL（Reverse Forward Curriculum Learning）。RFCL 的一个前提是它能利用仿真环境的状态重置能力。

论文特别强调了一个容易被忽视的因素：**模仿学习表现极度依赖演示数据的“多模态性”和来源**。在某一来源（如运动规划脚本或人类遥操作）上效果很差的 BC 类算法，换成确定性神经网络生成的数据可能效果飙升。因此 ManiSkill3 在所有 LfD 基线里强制记录三样元信息：演示条数（整数）、演示类型（RL 生成 / 运动规划 / 人类遥操作）以及精确来源描述（例如“TD-MPC2 训出的神经网络生成”或“Meta Quest VR 遥操作”）。

下面两组表给出了 BC、ACT、DP 在 4 个任务上的对比，数据均来自**运动规划**生成的演示，训练期间记录最佳成功率。单位已换算为 $0 \sim 1$ 之间的成功率（与原表小数一致）。

**状态观测（State）下的模仿学习成功率：**

| 方法 | 演示数（Demos） | PickCube-v1 | PushCube-v1 | StackCube-v1 | PegInsertionSide-v1 |
| --- | --- | --- | --- | --- | --- |
| BC | 1000 | 0.03 | 0.81 | 0.00 | 0.00 |
| ACT | 1000 | 1.00 | 0.97 | 0.97 | 0.43 |
| DP | 1000 | 1.00 | 0.96 | 0.99 | 0.66 |
| BC | 100 | 0.00 | 0.69 | 0.00 | 0.00 |
| ACT | 100 | 0.70 | 0.99 | 0.50 | 0.14 |
| DP | 100 | 1.00 | 0.95 | 0.90 | 0.38 |

**RGB 视觉观测下的模仿学习成功率：**

| 方法 | 演示数（Demos） | PickCube-v1 | PushCube-v1 | StackCube-v1 | PegInsertionSide-v1 |
| --- | --- | --- | --- | --- | --- |
| BC | 1000 | 0.03 | 0.81 | 0.00 | 0.00 |
| ACT | 1000 | 0.98 | 0.89 | 0.80 | 0.00 |
| DP | 1000 | 1.00 | 0.86 | 0.81 | 0.00 |
| BC | 100 | 0.00 | 0.00 | 0.00 | 0.00 |
| ACT | 100 | 0.28 | 0.30 | 0.33 | 0.00 |
| DP | 100 | 0.76 | 0.41 | 0.61 | 0.00 |

从表里能读出三个清晰结论：

1. **朴素 BC 在这批运动规划演示上非常吃力**：StackCube 和 PegInsertionSide 上基本全军覆没，1000 条演示也只把 PushCube 做到 0.81。
2. **Diffusion Policy 整体最强，尤其在演示少（100 条）时优势明显**：状态观测下 100 条演示仍能拿到 PickCube 1.00、PushCube 0.95、StackCube 0.90；RGB 下 100 条演示的 PickCube 也有 0.76，而同设定 ACT 只有 0.28。
3. **难任务 PegInsertionSide 对视觉输入极不友好**：1000 条状态演示下 DP 能到 0.66，换 RGB 后三个方法在 1000 或 100 条演示下全部为 0，说明精细插入任务仅靠单路视觉表征和纯离线模仿还有很大差距。

### PerAct：体素输入、多视角与 SE(3) 增强消融

除 RGB 路线外，ManiSkill3 还提供了经典 sense-plan-act 风格、基于体素（voxel）输入的 PerAct 基线，以及 VLA 模型 Octo、RT-X 在 SIMPLER 上的评测支持。PerAct 的实现做了两处工程简化：

- **演示与观测管线**：通过回放轨迹直接拿点云观测，推理时再体素化，省掉了原版先把 RGBD 转成点云的步骤。文本描述用 ManiSkill3 任务卡片写死的模板。
- **动作执行**：PerAct 输出末端执行器位姿动作，再用 MPlib 转成关节位置序列，在 ManiSkill3 的关节位置 PD 控制模式（`pd_joint_pos`）下执行。

作者在 PushCube-v1 和 StackCube-v1 上用 **50 条演示轨迹**训练 PerAct，在 **100 个评测回合**上统计成功率，训练 80k 步并对比了**演示增强（demo augmentation）**和**多视角（multi-view）**开关。

![PerAct 训练成功率曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/peract_success_rates_with_steps.png)

> 图解：PerAct 在 PushCube-v1 和 StackCube-v1 上训练 80k 步过程中的成功率曲线。横轴为训练步数，纵轴为评测成功率；不同曲线对应是否开启 SE(3) 演示增强和多视角输入。可以看到增强有助于提升最终成功率，但收敛速度会变慢，多视角则有助于加快收敛。

不同设置下的最佳成功率如下（aug. 表示演示增强，m.v. 表示 multi-view 多视角）：

| 设置（Setting） | PushCube-v1 | StackCube-v1 |
| --- | --- | --- |
| 无增强、无多视角（No aug., no m.v.） | 0.96 | 0.38 |
| 有增强、无多视角（aug., no m.v.） | 0.98 | 0.47 |
| 有增强、有多视角（aug., m.v.） | 1.00 | 0.55 |

这里的“多视角”指接入 4 个相机：一个基础相机（base camera）、机械臂左右两侧的左/右肩相机（shoulder cameras），以及一个安装在机械臂上的腕部相机（wrist camera）。各实验具体使用的相机如下表：

| 任务 | 默认相机（Default Cameras） | 多视角相机（Multi-View Cameras） |
| --- | --- | --- |
| PushCube-v1 | base（基础相机） | base, l_shldr, r_shldr, wrist（基础、左肩、右肩、腕部） |
| StackCube-v1 | base, wrist（基础、腕部） | base, l_shldr, r_shldr, wrist（基础、左肩、右肩、腕部） |

SE(3) 增强沿用 PerAct 原方案：对点云和动作施加随机平移（三个轴均为 $[\pm 0.025\,\text{m}]$）和随机旋转（绕三个轴分别为 $[\pm 0^{\circ}, \pm 0^{\circ}, \pm 5^{\circ}]$，即主要绕竖直轴转最多 5 度）。下面两组图直观展示了加多视角之后，点云体素化和原始 RGBD 输入发生了什么变化。

![StackCube 默认单/双视角体素化结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/stackcube_voxel_single_view_id2.png)

> 图解：StackCube-v1 中默认相机配置下的体素化场景（红点为模型预测的下一步动作位置）。由于视野遮挡，部分积木边缘和背面细节在体素网格中不够完整。

![StackCube 多视角体素化结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/stackcube_voxel_multi_view_id2.png)

> 图解：StackCube-v1 中接入 4 个相机后的多视角体素化场景（红点为预测动作）。左右肩相机补上了侧向视角，体素对积木几何轮廓的还原更细致，遮挡盲区减少。

![StackCube 默认相机 RGBD 观测](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/rgbd_id2.png)

> 图解：StackCube-v1 默认视角的 RGBD 原始观测，从左到右分别是腕部相机（hand_camera）和基础相机（base_camera）的画面。每个相机输出一路 RGB 和深度，作为三维点云重建的来源。

![StackCube 多视角相机 RGBD 观测](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/rgbd_mv_id2.png)

> 图解：StackCube-v1 多视角配置的 RGBD 观测，从左到右依次为腕部相机、基础相机、左肩相机、右肩相机。多相机虽然提供了更全的几何覆盖，但点云规模也随之增大；体素化输入保证了送入网络时显存占用保持相对稳定。

这组消融可以总结成三点经验：

1. SE(3) 增强能提升最终成功率，代价是收敛变慢。
2. 多视角能加快收敛并提升成功率，因为 3D 场景理解更完整；但对 StackCube-v1 提升幅度相对有限（0.47 到 0.55），因为积木和周围环境本来就能被腕部相机和基础相机看到大部分。不过 PushCube 加上多视角后从 0.96 走到了满分 1.00。
3. 相机数量增加会推高原始点云规模，而体素化表征能把网络侧的 GPU 显存消耗稳住，不会随相机数线性膨胀。

看完了算法侧的效果，回到论文附录里最硬核的工程部分：ManiSkill3 和 Isaac Lab 的速度与显存差距，到底是怎么测出来的？在哪些分辨率和并行规模下领先，又有哪些区间是对手更快？

## 附录基准深挖：仿真与渲染性能随环境和分辨率的变化

### 测试设置与公平性约定

基准测试对比的是 **Isaac Lab v1.2.0**（该版本首次加入并行渲染支持，比 ManiSkill3 最初发布晚几个月），硬件统一为 **RTX 4090**。由于两边底层物理都是 PhysX，测试把物理参数严格对齐：

- 仿真频率：120 Hz；控制频率：60 Hz。
- Solver 位置迭代次数：4；速度迭代次数：0。
- 场景中的物体尽量保持一致；**显式移除奖励函数和终止条件的计算**，避免把逻辑开销算进渲染/仿真吞吐里。
- 仿真加渲染测试统计在环境中执行 1000 个随机动作并取回对应 1000 帧视觉观测的 FPS。作者也强调，即便这样，不同渲染管线和场景优化仍让严格“苹果对苹果”的比较很困难，所以数据应理解为特定配置下的参考点。

### 纯仿真（不渲染）性能

先看不带相机、纯物理推进的表现，作为后面渲染开销的参照基线。

![不同并行环境数量下的纯仿真 FPS](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/fps_num_envs_state.png)

> 图解：Cartpole 任务在**不开启渲染**时的仿真 FPS 随并行环境数量（横轴）的变化曲线，数据点上方标注数字为对应 GPU 显存占用。ManiSkill3 的吞吐与 Isaac Lab 处于同一量级并略快一些，同时显存占用比 Isaac Lab 低约 1.5–2 倍。

纯仿真下两边速度基本打平（ManiSkill3 略快），显存少 1.5–2 倍。作者很清醒地指出：仿真速度可以通过简化碰撞网格、调整物理求解器参数等手段换出来，本质上是在速度和精度之间做取舍；这里的对比只是单一任务的一个数据点，不能直接外推到所有复杂环境。

### 仿真加渲染：显存总量与真实数据集相机配置

整体结论先说在前面：**开启相机后，Isaac Lab 的显存占用约为 ManiSkill3 的 2–4 倍**。仅仅开启相机但不跑复杂大场景，Isaac Lab 环境本身最少就要吃掉 **4.8 GB** 显存，而 ManiSkill3 只要 **1.7 GB**。

在真实机器人数据集常见的两种相机布置下，ManiSkill3 同时实现了约 **2–4 倍的显存效率**和约 **2 倍的速度**：

- **模拟 Open-X / Google RT 相机布置**：1 路 $640 \times 480$ RGB 相机。
- **模拟 DROID 相机布置**：3 路 $320 \times 180$ RGB 相机（对应多视角采集）。

![1x640x480 相机配置下的仿真加渲染性能](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/benchmark/fps_rt_dataset_setup_rgb_bar.png)

> 图解：单路 $640 \times 480$ 相机（Open-X 中 Google RT 数据集常见配置）下，仿真加渲染的 RGB 或深度 FPS（纵轴）随并行环境数量（横轴）的变化，数据点上方标注 GPU 显存占用。ManiSkill3 的显存效率约为对手 2–4 倍，吞吐速度约快 2 倍；两者的最高画质模式（完整光线追踪）均不参与这里的并行吞吐对比。

![3x320x180 相机配置下的仿真加渲染性能](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/benchmark/fps_droid_dataset_setup_rgb.png)

> 图解：3 路 $320 \times 180$ 相机（模拟 DROID 数据集多相机配置）下的 RGB 或深度仿真加渲染 FPS 与 GPU 显存占用对比。多相机同时渲染时，ManiSkill3 依然保持约 2–4 倍的显存优势和约 2 倍的速度优势，对需要腕部加第三人称多路相机的模仿学习与 RL 训练更友好。

### 分辨率消融：从 512x512 到 128x128

真实相机分辨率高，但视觉 RL 常用低分辨率控制计算量。作者把方形相机分辨率从 $512 \times 512$ 一路降到 $256 \times 256$ 和 $128 \times 128$，观察两条曲线的交叉点。

![1x512x512 相机配置下的性能](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/fps_num_envs_1x512x512_rgb.png)

> 图解：单路 $512 \times 512$ RGB 相机下，仿真加渲染 FPS（纵轴）与并行环境数量（横轴）的关系，标注数字为显存占用。大分辨率下 ManiSkill3 的优势最明显：速度最高可达 Isaac Lab 的约 2 倍，显存效率最高可达约 4 倍。

![1x256x256 相机配置下的性能](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/fps_num_envs_1x256x256_rgb.png)

> 图解：单路 $256 \times 256$ RGB 相机下的仿真加渲染 RGB FPS 与显存占用。中等分辨率延续了 ManiSkill3 高吞吐、低显存的趋势；在较少并行环境区间，ManiSkill3 的速度优势保持在约 2–4 倍、显存优势在约 2–3 倍。

![1x128x128 相机配置下的性能](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/fps_num_envs_1x128x128_rgb.png)

> 图解：单路 $128 \times 128$ RGB 相机下的仿真加渲染 RGB FPS 与显存占用。在并行环境很多、渲染分辨率很小的极限区间，Isaac Lab 的吞吐最高能比 ManiSkill3 快约 1.25 倍；但在较少并行环境时，ManiSkill3 仍有约 2–4 倍的速度和 2–3 倍的显存优势。

这组消融揭示了一个对 RL 实践者很重要的规律：

- **大分辨率、少并行环境**：ManiSkill3 全面占优，速度最高快约 2 倍、显存省到约 4 倍；小并行数下普遍保持 2–4 倍速度和 2–3 倍显存优势。
- **极小分辨率、超多并行环境**：Isaac Lab 最高能反超约 1.25 倍吞吐。但问题在于，很多精细操作任务在 $128 \times 128$ 甚至更小的分辨率下本身就极难甚至无法学习。
- **RL 的甜点位在 256–1024 并行环境**：ManiSkill3 的视觉 RL 基线几乎都不超过这个区间，因为无论 Isaac Lab 还是 ManiSkill3，继续往上堆并行数，rollout 速度只涨一点点，显存占用却涨得多得多。与其牺牲画质或爆显存，不如把省下的显存留给 GPU 上的 replay buffer 和大网络。

### 渲染画面定性对比

速度之外，画面渲染出来的样子是否一致也影响视觉迁移。除了前文 Cartpole 的 $640 \times 480$ 对比，附录还给出了 Franka Panda 机械臂在 $128 \times 128$ 和 $640 \times 480$ 两种分辨率下的 RGB + 深度输出。

![Franka 在 128x128 分辨率下的渲染对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/franka_comparison_128x128.png)

> 图解：Franka Panda 机械臂在 $128 \times 128$ 低分辨率下的并行渲染输出对比。上排为 ManiSkill3，下排为 Isaac Lab，展示各自的 RGB 与深度图。低分辨率下轮廓信息有限，两者主体几何和深度分布基本一致，细节锐度与光影表现因渲染器不同略有差异。

![Franka 在 640x480 分辨率下的渲染对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Demonstrating-GPU-Parallelized-Robot-Simulation-and-Rendering-for-Generalizable-Embodied-AI-with-ManiSkill3/sections/assets/franka_comparison_640x480.png)

> 图解：Franka Panda 机械臂在 $640 \times 480$ 分辨率下的并行渲染输出对比，上排为 ManiSkill3（光栅化），下排为 Isaac Lab（最快设置的光线追踪）。分辨率提高后，机械臂连杆、夹爪几何和深度边缘更清晰，也更容易看出光栅化与光线追踪在阴影、反射质感上的区别。Isaac Lab 的渲染质量还可通过调高采样数继续提升，ManiSkill3 同样支持非并行的完整光线追踪模式来生成照片级图像。

作者也直言，由于两边并行渲染系统的底层机制不同，有些视觉差异无法完全抹平，也很难用单一指标量化。因此这些对比图更适合作为“画面风格差异有多大”的定性参考，而不是断言谁的渲染绝对更好。

## 局限性与边界：哪些问题还没有解决

ManiSkill3 把视觉 RL 的门槛拉低了一大截，但论文对边界的交代比较坦诚，主要局限集中在四个方面：

- **复杂大场景的并行上限受显存约束**：在房间尺度、几何数量很多的复杂环境里，GPU 依然能同时并行仿真和渲染，但单张显卡能容纳的并行环境数量会明显下降。并行度不是无限免费的。
- **Sim2Real 远未被彻底解决**：
  - 虽然简单设置下就能做零样本 RGB Sim2Real，但训练时仍需做一定的**奖励工程（reward engineering）**，去鼓励更安全、更鲁棒的抓取行为，并不是完全“无脑自动”。
  - 当前演示只用**静态相机**和绿幕背景合成，还没处理腕部运动相机或复杂动态背景。未来可以引入 Gaussian Splatting（高斯泼溅）做新视角渲染（novel-view rendering）支持机载相机，并探索算法改进或更强的领域随机化来**去掉绿幕依赖**。
  - 控制器层面目前选的是准静态友好的增量关节位置控制；要扩展到抛接等高动态任务，还需要更高控制频率和新的 Sim2Real 控制设计。本文展示的抓方块任务复杂度也低于 Dextreme 的手内旋转，定位是“打开一条可扩展方向”的起点。
- **并非所有环境都能批量并行**：大多数并行环境是刚体任务。软体环境用双向耦合刚体-MPM，单个环境就会吃掉很大一部分 GPU 算力以保证单环境够快，因此没做批次并行；深度调优过 Sim2Real 的视觉触觉模拟器使用的是另一套物理仿真算法，同样不在刚体批量并行的范畴里。
- **对比口径与算法覆盖的边界**：ManiSkill3 用 SAPIEN 光栅化并行渲染，Isaac Lab 用光线追踪并行渲染，两者画质可调性不同，吞吐对比不是绝对同条件。RL 基线里 SAC 提供了代码但尚未像 PPO、TD-MPC2 那样进行大规模基准测试；VLA 模型目前主要支持评测（及 RDT-1B 少量演示微调），基于仿真数据大规模训练 VLA 仍留作未来工作。此外，ManiSkill3 单项类别内的具体任务数未必最多，它的强项是任务类型的广度和可复用模板。

## 总结与展望

如果用五句话收束全文，ManiSkill3 的核心价值可以这样记：

- **视觉吞吐与显存双优**：同时仿真并渲染 RGB、深度和分割可达 30,000+ FPS，显存占用通常低 2–3 倍，在真实相机配置下对比 Isaac Lab 保持约 2–4 倍显存效率。
- **训练时间从小时压到分钟**：PickCube 状态观测 PPO 约 1 分钟接近满分（较 ManiSkill2 提速 15 倍），RGB 视觉观测约 10 分钟解决（提速 8 倍）。
- **异构仿真与 12 类任务生态**：唯一支持同批次不同几何、不同自由度、不同物体数量并行仿真的框架，覆盖 12 类任务模板和 20+ 机器人本体，并配上面向对象的简洁 API。
- **端到端 Sim2Real / Real2Sim 闭环**：300 美元 Koch 臂纯 RGB 零样本部署 3 次训练共 $22/24 = 91.6\%$ 成功，SIMPLER Real2Sim 相关系数 0.9284、MMRV 0.0147，触觉插入真实成功率达 95.08%。
- **从数据到部署的全套工具链**：集成 4K/60 Hz VR 遥操作、三种方式混合的大规模演示生成管线、可跨 CPU/GPU 与不同并行度回放的轨迹工具，以及 PPO/SAC/TD-MPC2、BC/ACT/DP/PerAct、RLPD/RFCL 和 VLA 评测基线。

展望未来，随着快速并行视觉渲染与 Gaussian Splatting 新视角合成、去绿幕领域随机化以及仿真数据上的 VLA 训练结合，ManiSkill3 这条“低成本算力驱动通用操作学习”的路线，最值得期待的下一步是走出准静态桌面抓放，迈向更动态、更开放的真实场景任务。

> 本文参考自 [Demonstrating GPU Parallelized Robot Simulation and Rendering for Generalizable Embodied AI with ManiSkill3](https://arxiv.org/abs/2410.00425)