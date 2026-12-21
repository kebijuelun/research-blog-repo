# LIBERO：130 项任务拆解机器人知识迁移

机器人持续学习不仅要记住物体和位置，还要保留“怎样完成动作”的技能，但过去缺少能把这些知识拆开考察的标准环境。LIBERO 用可程序化生成的任务流水线构建了 4 个任务套件、共 130 个语言条件机器人操作任务，并配套人类遥操作示范，用来系统研究知识迁移、网络结构、持续学习算法、任务顺序和预训练。实验呈现出鲜明的两面性：在 LIBERO-Goal 上，ResNet-T 配合 PackNet 的 AUC 达到 **0.75 ± 0.01**，而顺序微调只有 **0.22 ± 0.00**；但顺序微调又在全部四个套件上取得最高 FWT，说明现有持续学习方法虽然能减轻遗忘，却可能损害新任务学习。

![LIBERO 总览](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/libero_fig1.png)

> 图解：上半部分展示四个程序化生成的任务套件。LIBERO-Spatial、LIBERO-Object 和 LIBERO-Goal 各含 10 个任务，分别改变空间关系、物体和任务目标；LIBERO-100 含 100 个任务，混合多种知识变化。下半部分对应论文考察的五个研究主题：知识类型、策略结构、持续学习算法、任务顺序和预训练。

## 为什么机器人持续学习需要单独研究

持续学习的目标，是让智能体在接连到来的任务中积累知识：一方面利用旧知识更快学会新任务，即 **前向迁移**；另一方面在学习新任务后保留甚至改善旧任务表现，即 **后向迁移**。多任务学习也能获得多技能策略，但它通常假设所有任务数据同时可用，难以适应不断增长的任务流。

机器人操作比图像或文本分类多了一层困难。它同时依赖两类知识：

- **陈述性知识**：关于实体、概念和状态的知识，例如“番茄酱是什么”“盘子和篮子在哪里”。
- **程序性知识**：关于如何行动的知识，例如“怎样打开冰箱”“怎样抓住果汁并放入篮子”。

当机器人学完新任务后无法再从冰箱取果汁，失败可能来自忘记物体或位置，也可能来自忘记开门和抓取动作。只报告一个最终成功率，无法区分这些原因。

已有持续学习基准主要来自 MNIST、CIFAR、ImageNet、Core50、GLUE、SuperGLUE，以及 Atari、XLand、VisDoom 等游戏环境。ContinualWorld 将 MetaWorld 的 50 个操作任务改造成持续学习问题，CORA 则覆盖 Atari、Procgen、MiniHack 和 ALFRED。机器人领域也有 MetaWorld、CausalWorld、ManiSkill 等基准，但重点分别是元学习、因果学习或策略泛化。

LIBERO 的切入点因此很明确：用日常人类活动构造操作任务，让不同任务共享视觉概念和交互技能，再通过受控分布变化拆分知识类型。它还提供高质量人类示范，使研究者能把计算资源用于知识迁移本身，而不是先解决高成本的无示范探索。

## 形式化：机器人究竟在优化什么

要把“持续学习”变成可比较的问题，首先需要明确任务、策略和数据的边界。

### 从 MDP 到终身机器人学习

单个机器人任务可写成有限时域 Markov Decision Process：

$$
\mathcal{M}=(\mathcal{S},\mathcal{A},\mathcal{T},H,\mu_0,R)
$$

其中，$\mathcal{S}$ 和 $\mathcal{A}$ 分别是状态与动作空间，$\mu_0$ 是初始状态分布，$\mathcal{T}$ 是状态转移函数，$H$ 是时域长度。论文采用稀疏奖励设定，用目标谓词 $g:\mathcal{S}\rightarrow\{0,1\}$ 替代一般奖励函数 $R$。策略需要最大化任务目标被满足的预期次数：

$$
\max_\pi J(\pi)=\mathbb{E}_{s_t,a_t\sim\pi,\mu_0}\left[\sum_{t=1}^{H}g(s_t)\right]
$$

在终身机器人学习中，机器人用同一个任务条件策略 $\pi(\cdot\mid s;T)$ 顺序学习 $K$ 个任务。第 $k$ 个任务由初始状态分布和目标谓词定义：

$$
T^k\equiv(\mu_0^k,g^k)
$$

所有任务共享状态空间、动作空间、转移函数和时域长度。学到第 $k$ 个任务时，优化目标是当前已见任务的平均表现：

$$
\max_\pi J_{\mathrm{LRL}}(\pi)=\frac{1}{k}\sum_{p=1}^{k}\mathbb{E}_{s_t^p,a_t^p\sim\pi(\cdot;T^p),\mu_0^p}\left[\sum_{t=1}^{L}g^p(s_t^p)\right]
$$

关键约束是：学习 $T^k$ 时，智能体不再完整拥有前 $k-1$ 个任务的数据。这正是遗忘问题产生的条件。

### 用 Behavior Cloning 避开稀疏奖励探索

论文选择终身模仿学习作为主要实验设定。每个任务提供 $N$ 条示范轨迹：

$$
D^k=\{\tau_i^k\}_{i=1}^{N},\qquad \tau_i^k=(o_0,a_0,o_1,a_1,\ldots,o_{l^k})
$$

观测 $o_t$ 包含视觉、机器人关节和夹爪信息。由于单帧观测通常不是 Markov 状态，策略实际使用截至当前时刻的观测历史：

$$
s_t\equiv o_{\leq t}\triangleq(o_0,o_1,\ldots,o_t)
$$

训练时以 Behavior Cloning（BC）的监督损失替代直接最大化稀疏回报：

$$
\min_\pi J_{\mathrm{BC}}(\pi)=\frac{1}{k}\sum_{p=1}^{k}\mathbb{E}_{o_t,a_t\sim D^p}\left[\sum_{t=0}^{l^p}\mathcal{L}\left(\pi(o_{\leq t};T^p),a_t^p\right)\right]
$$

其中 $\mathcal{L}$ 可采用负对数似然，策略输出使用 Gaussian Mixture Model。这个设定让实验更可控，但并没有放松数据约束：学习第 $k$ 个任务时，旧任务示范仍不能完整访问。

## LIBERO 的核心：从人类活动生成可比较任务

有了问题定义，下一个挑战是构造足够多的任务，同时保证任务间既有差异，又存在可迁移的共享知识。LIBERO 的答案是程序化生成，而不是手工固定每一个场景。

### 三步任务生成流水线

![LIBERO 程序化生成流水线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/libero_fig2.png)

> 图解：流程先从 Ego4D 人类活动数据的语言标注中提取行为模板（1），再结合仿真器中可用的物体生成自然语言指令（2）。随后选择匹配的场景，并生成 PDDL 场景描述文件（3）：A 指定物体类别和放置区域，B 指定物体初始状态，C 用逻辑命题指定任务目标。右上方展示了初始布局和目标达成后的状态。

整个流水线建立在模块化操作仿真器 Robosuite 上，分为三步：

1. **行为模板与指令生成**：预处理 Ego4D 的语言描述，总结常用语言模板，再填入仿真器支持的物体。例如由“Open ...”生成“Open the drawer of the cabinet”。
2. **初始状态分布 $\mu_0$**：根据指令选择合适场景。例如“打开橱柜顶层抽屉并把碗放进去”会匹配厨房场景；PDDL 文件进一步描述物体类别、放置区域、朝向和初始谓词。
3. **目标规范 $g$**：把目标写成谓词的合取。一元谓词描述物体属性，如 `Open(X)`、`TurnOff(X)`；二元谓词描述空间关系，如 `On(A,B)`、`In(A,B)`。所有谓词均为真时，仿真结束。

以“打开橱柜顶层抽屉并把碗放进去”为例，目标逻辑为：

```lisp
(:goal
  (And (Open wooden_cabinet_1_top_region)
       (In akita_black_bowl_1 wooden_cabinet_1_top_region)
  )
)
```

这个设计的价值在于，语言指令、场景初始状态和成功条件由同一份结构化描述连接。任务可以扩展，评测成功条件仍然清晰。

### 四个任务套件：把混合知识拆成单变量变化

生成流水线原则上可以持续创造任务，但为了公平比较，论文固定了四个标准化套件。

| 套件 | 任务数 | 主要变化轴 | 需要迁移或保留的知识 |
|---|---:|---|---|
| LIBERO-Spatial | 10 | 空间关系 | 相同物体和相同目标下，识别两个相同碗的空间差异 |
| LIBERO-Object | 10 | 物体类型 | 每个任务拾取并放置一种不同物体 |
| LIBERO-Goal | 10 | 任务目标 | 物体及其空间关系固定，只改变动作和行为目标 |
| LIBERO-100 | 100 | 多轴混合 | 多样物体交互与运动技能，知识变化相互耦合 |

前三个套件统称为 LIBERO-X，分别隔离空间信息、物体概念和任务目标。每个套件包含 10 个任务，既能观察到灾难性遗忘，又能控制实验成本。

![LIBERO-Spatial 任务](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/libero_spatial.png)

> 图解：LIBERO-Spatial 的 10 个任务展示的是初始状态，因为它们的最终目标相同，都是把指定碗放到盘子上。每个任务存在两个外观相同的碗，策略只能依据位置或与其他物体的关系选出目标碗，因此持续学习的关键是记住新的空间关系。

![LIBERO-Object 任务](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/libero_object.png)

> 图解：LIBERO-Object 展示各任务的目标状态。每项任务要求拾取并放置一个不同物体，物体类型构成主要分布变化，用来考察物体概念这一陈述性知识的迁移。

![LIBERO-Goal 任务](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/libero_goal.png)

> 图解：LIBERO-Goal 中物体及其空间关系保持固定，目标状态随任务改变。策略需要持续获得新的动作与行为知识，因此更适合隔离程序性知识的迁移。

![LIBERO-100 任务](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/libero_100.png)

> 图解：LIBERO-100 汇集 100 个多物体、多技能任务，目标状态覆盖厨房、客厅和书房等场景。论文将其拆成 90 个短程任务 LIBERO-90 与 10 个长程任务 LIBERO-Long：前者作为预训练数据来源，后者用于下游终身学习评测。

这些任务共同服务五个研究主题：不同知识类型如何迁移；怎样的策略结构更有效；哪类持续学习算法更合适；算法对任务顺序是否稳健；预训练究竟帮助还是妨碍下游持续学习。

## 策略网络与持续学习算法

任务环境解决“考什么”，策略和算法则决定“怎么学”。LIBERO 同时提供三种视觉—语言策略结构和五种学习设定，避免把算法效果与网络容量、时序建模方式混在一起。

| 类别 | 已实现组件 |
|---|---|
| 神经策略结构 | ResNet-RNN、ResNet-T、ViT-T |
| 终身学习算法与基线 | SeqL、EWC、ER、PackNet、MTL |

### 三种视觉—语言策略

三种结构都使用预训练 BERT 编码语言指令，并在每个决策步骤输出潜向量。动作头采用 GMM 建模多模态连续动作分布，机器人从该分布中采样末端执行器动作。

![三种策略架构](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/libero_arch_3.png)

> 图解：图中依次展示 ResNet-RNN、ResNet-T 和 ViT-T。三者都融合视觉、语言与时序信息，但语言嵌入的注入位置不同：ResNet-RNN 使用 FiLM 调制并将语言特征加入 LSTM 输入；ResNet-T 把语言作为独立 token 送入时序 Transformer；ViT-T 则在 ViT 和时序 Transformer 中都使用语言 token。

- **ResNet-RNN**：ResNet 编码每一步视觉观测，LSTM 处理编码后的时序序列。语言通过 FiLM 融入 ResNet 特征，同时加入 LSTM 输入。
- **ResNet-T**：保留 ResNet 视觉编码器，把 LSTM 换成 Transformer decoder。视觉 token 序列和独立语言 token 一起进入时序模块。
- **ViT-T**：以 Vision Transformer 替代 ResNet，语言 token 同时进入 ViT 和时序 Transformer，视觉与时序信息都由 Transformer 处理。

![两种图像编码器](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/libero_arch_encoder.png)

> 图解：左侧为 ResNet 系编码器，右侧为 ViT 系编码器。该对比把卷积视觉特征与 token 化视觉特征分开，使实验能够分析空间信息、物体多样性和时序结构对知识迁移的影响。

为保证可复现性，论文给出的结构 Hyperparameters 如下。

**ResNet-RNN：**

| 变量 | 数值 |
|---|---:|
| resnet_image_embed_size | 64 |
| text_embed_size | 32 |
| rnn_hidden_size | 1024 |
| rnn_layer_num | 2 |
| rnn_dropout | 0.0 |

**ResNet-T：**

| 变量 | 数值 |
|---|---:|
| extra_info_hidden_size | 128 |
| img_embed_size | 64 |
| transformer_num_layers | 4 |
| transformer_num_heads | 6 |
| transformer_head_output_size | 64 |
| transformer_mlp_hidden_size | 256 |
| transformer_dropout | 0.1 |
| transformer_max_seq_len | 10 |

**ViT-T：**

| 变量 | 数值 |
|---|---:|
| extra_info_hidden_size | 128 |
| img_embed_size | 128 |
| spatial_transformer_num_layers | 7 |
| spatial_transformer_num_heads | 8 |
| spatial_transformer_head_output_size | 120 |
| spatial_transformer_mlp_hidden_size | 256 |
| spatial_transformer_dropout | 0.1 |
| spatial_down_sample_embed_size | 64 |
| temporal_transformer_input_size | null |
| temporal_transformer_num_layers | 4 |
| temporal_transformer_num_heads | 6 |
| temporal_transformer_head_output_size | 64 |
| temporal_transformer_mlp_hidden_size | 256 |
| temporal_transformer_dropout | 0.1 |
| temporal_transformer_max_seq_len | 10 |

### 五种学习设定：下界、上界与三类方法

**SeqL（Sequential Finetuning）** 直接在当前任务上顺序微调，不做任何抗遗忘处理，作为终身学习的近似下界。**MTL（Multitask Learning）** 同时学习全部任务，作为近似上界参考。两者之间，论文实现了三类代表方法。

**ER（Experience Replay）** 属于回放方法。每学完一个任务，它把部分训练数据存入最多容纳 1000 条轨迹的 replay buffer；训练新任务时，每个迭代除了当前 batch，还均匀抽取固定的 32 条旧轨迹。其直觉是用旧数据近似全任务经验分布，让新梯度同时照顾过去和现在。

**EWC（Elastic Weight Consolidation）** 属于正则化方法。它用 Fisher 信息矩阵估计参数对旧任务的重要性，对重要参数的偏移施加二次惩罚：

$$
\mathcal{L}_{k}^{\mathrm{EWC}}(\theta)=\mathcal{L}_{k}^{\mathrm{BC}}(\theta)+\sum_i\frac{\lambda}{2}F_i\left(\theta_i-\theta_{k-1,i}^{*}\right)^2
$$

Fisher 信息的经验估计为：

$$
F_k=\mathbb{E}_{(s,a)\sim\mathcal{D}_k}\left(\nabla_{\theta_k}\log p_{\theta_k}(a\mid s)\right)^2
$$

实现采用 online EWC，以指数滑动平均更新重要性：

$$
\widetilde{F}_k=\gamma F_{k-1}+(1-\gamma)F_k
$$

其中 $\gamma=0.9$，正则化系数 $\lambda=5\times10^4$。这个设计不保存旧轨迹，而是用参数重要性限制漂移。

**PackNet** 属于动态结构方法。每个任务依次经历训练、剪枝、微调和冻结：训练结束后保留 25% 的重要参数并剪去其余参数，再对保留部分微调 50 epochs，随后冻结给旧任务使用。它理论上能完全避免旧参数被改写，但每来一个任务，可供新任务使用的剩余容量都会缩小。实现遵循原方法，不训练全部 bias 和归一化层，且所有评测指标都在微调阶段之前计算。

这三种方法构成一个很有解释力的对照：ER 保存数据，EWC 约束参数，PackNet 分配容量。后文的结果说明，三种资源在机器人操作中会换来不同的前向迁移与抗遗忘权衡。

## 评测协议：不能只看“最后一个任务学得好不好”

持续学习至少要同时回答两个问题：新任务学得有多快，旧任务忘得有多严重。LIBERO 因此使用 FWT、NBT 和 AUC，三者都基于真实执行成功率，而非训练 Loss。

![持续学习评测指标](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/metric.png)

> 图解：示意图把任务学习过程画成成功率曲线。FWT 衡量新任务学习过程的成功率，反映前向迁移；NBT 比较任务刚学完与后续学习其他任务后的成功率，反映遗忘；AUC 汇总任务从学习到后续保持的整块成功率曲线，兼顾两者。

记 $c_{i,j,e}$ 为智能体已经学过 $i-1$ 个任务、正在任务 $i$ 上训练到第 $e$ 个 epoch 时，在任务 $j$ 上的成功率，其中 $e\in\{0,5,\ldots,50\}$。当前任务的最佳成功率为：

$$
c_{i,i}=\max_e c_{i,i,e}
$$

$e_i^*$ 是首次达到该最佳表现的 epoch；之后把当前任务表现视为保留最佳 checkpoint。对 $j\neq i$，定义 $c_{i,j}=c_{i,j,e_i^*}$。

前向迁移指标为：

$$
\mathrm{FWT}=\sum_{k\in[K]}\frac{\mathrm{FWT}_k}{K},\qquad
\mathrm{FWT}_k=\frac{1}{11}\sum_{e\in\{0,5,\ldots,50\}}c_{k,k,e}
$$

FWT 越高，表示新任务学习过程中的平均成功率越高，即学习更快。

负后向迁移指标为：

$$
\mathrm{NBT}=\sum_{k\in[K]}\frac{\mathrm{NBT}_k}{K},\qquad
\mathrm{NBT}_k=\frac{1}{K-k}\sum_{\tau=k+1}^{K}\left(c_{k,k}-c_{\tau,k}\right)
$$

NBT 越低，表示后续学习造成的成功率下降越小，旧知识保留得越好。

成功率曲线下面积为：

$$
\mathrm{AUC}=\sum_{k\in[K]}\frac{\mathrm{AUC}_k}{K}
$$

$$
\mathrm{AUC}_k=\frac{1}{K-k+1}\left(\mathrm{FWT}_k+\sum_{\tau=k+1}^{K}c_{\tau,k}\right)
$$

AUC 越高，表示学习速度与知识保持的综合表现越好。

### 统一训练与计算条件

每个任务使用 50 条人类专家遥操作示范，示范通过 3Dconnexion Spacemouse 收集。策略在每个任务上训练 50 epochs，每 5 epochs 用 20 条测试 rollout 评估一次，每条 rollout 最长 600 步；每个任务保留测试成功率最高的 checkpoint。学完该任务后，再用每个旧任务的 20 条 rollout 检查遗忘。

优化器为 Adam，batch size 为 32，学习率按 cosine schedule 从 $0.0001$ 降至 $0.00001$。三种策略都匹配到约 13.5G FLOPS。每种算法、结构和任务套件组合使用随机种子 $\{100,200,300\}$ 运行三次，共 180 组实验。结果报告三个随机种子的均值和标准误；训练与评测使用单张 Nvidia A100 或 A40 GPU、CUDA 11.7 和 8–16 个 CPU。

## 实验一：网络结构与知识类型存在匹配关系

论文先比较 ER 和 PackNet 下的三种结构，因为它们在四个套件上展现出较好的持续学习表现。原表按套件重排如下；FWT 与 AUC 越高越好，NBT 越低越好。

**LIBERO-Long：**

| 结构 | ER FWT | ER NBT | ER AUC | PackNet FWT | PackNet NBT | PackNet AUC |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-RNN | 0.16 ± 0.02 | **0.16 ± 0.02** | 0.08 ± 0.01 | 0.13 ± 0.00 | 0.21 ± 0.01 | 0.03 ± 0.00 |
| ResNet-T | **0.48 ± 0.02** | 0.32 ± 0.04 | **0.32 ± 0.01** | 0.22 ± 0.01 | **0.08 ± 0.01** | 0.25 ± 0.00 |
| ViT-T | 0.38 ± 0.05 | 0.29 ± 0.06 | 0.25 ± 0.02 | **0.36 ± 0.01** | 0.14 ± 0.01 | **0.34 ± 0.01** |

**LIBERO-Spatial：**

| 结构 | ER FWT | ER NBT | ER AUC | PackNet FWT | PackNet NBT | PackNet AUC |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-RNN | 0.40 ± 0.02 | 0.29 ± 0.02 | 0.29 ± 0.01 | 0.27 ± 0.03 | 0.38 ± 0.03 | 0.06 ± 0.01 |
| ResNet-T | **0.65 ± 0.03** | **0.27 ± 0.03** | **0.56 ± 0.01** | 0.55 ± 0.01 | **0.07 ± 0.02** | **0.63 ± 0.00** |
| ViT-T | 0.63 ± 0.01 | 0.29 ± 0.02 | 0.50 ± 0.02 | **0.57 ± 0.04** | 0.15 ± 0.00 | 0.59 ± 0.03 |

**LIBERO-Object：**

| 结构 | ER FWT | ER NBT | ER AUC | PackNet FWT | PackNet NBT | PackNet AUC |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-RNN | 0.30 ± 0.01 | **0.27 ± 0.05** | 0.17 ± 0.05 | 0.29 ± 0.02 | 0.35 ± 0.02 | 0.13 ± 0.01 |
| ResNet-T | 0.67 ± 0.07 | 0.43 ± 0.04 | 0.44 ± 0.06 | **0.60 ± 0.07** | **0.17 ± 0.05** | **0.60 ± 0.05** |
| ViT-T | **0.70 ± 0.02** | 0.28 ± 0.01 | **0.57 ± 0.01** | 0.58 ± 0.03 | 0.18 ± 0.02 | 0.56 ± 0.04 |

**LIBERO-Goal：**

| 结构 | ER FWT | ER NBT | ER AUC | PackNet FWT | PackNet NBT | PackNet AUC |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-RNN | 0.41 ± 0.00 | 0.35 ± 0.01 | 0.26 ± 0.01 | 0.32 ± 0.03 | 0.37 ± 0.04 | 0.11 ± 0.01 |
| ResNet-T | **0.64 ± 0.01** | **0.34 ± 0.02** | **0.49 ± 0.02** | 0.63 ± 0.02 | **0.06 ± 0.01** | 0.75 ± 0.01 |
| ViT-T | 0.57 ± 0.00 | 0.40 ± 0.02 | 0.38 ± 0.01 | **0.69 ± 0.02** | 0.08 ± 0.01 | **0.76 ± 0.02** |

原文对最佳结果加粗；若相对其他结构的提升在双尾 Student’s t-test 中达到 $p=0.05$ 的显著性标准，还以紫色标记。检验采用相同样本量、不等方差设定。

结果支持三个判断：

- ResNet-T 和 ViT-T 整体明显优于 ResNet-RNN，说明在时序层使用 Transformer 比 RNN 更适合这些任务。
- 结构优劣依赖持续学习算法。使用 PackNet 时，ResNet-T 与 ViT-T 大多没有显著差异，只有 LIBERO-Long 上 ViT-T 明显更强；使用 ER 时，ResNet-T 除 LIBERO-Object 外都更好。
- ViT 在物体变化丰富的任务上更有优势。LIBERO-Object 的 ER 结果中，ViT-T 的 FWT 和 AUC 最高；MTL 结果也显示 ViT-T 在该套件上具有较强容量。

这个设计的启发是，**“哪个 encoder 更强”不是一个能脱离知识类型和算法回答的问题**。视觉结构、时序结构和抗遗忘机制必须一起分析。

## 实验二：抗遗忘与前向迁移并不同步

接下来固定表现整体较好的 ResNet-T，比较 SeqL、ER、EWC、PackNet 和 MTL。

**LIBERO-Long：**

| 算法 | FWT ↑ | NBT ↓ | AUC ↑ |
|---|---:|---:|---:|
| SeqL | **0.54 ± 0.01** | 0.63 ± 0.01 | 0.15 ± 0.00 |
| ER | 0.48 ± 0.02 | 0.32 ± 0.04 | **0.32 ± 0.01** |
| EWC | 0.13 ± 0.02 | 0.22 ± 0.03 | 0.02 ± 0.00 |
| PackNet | 0.22 ± 0.01 | **0.08 ± 0.01** | 0.25 ± 0.00 |
| MTL | — | — | 0.48 ± 0.01 |

**LIBERO-Spatial：**

| 算法 | FWT ↑ | NBT ↓ | AUC ↑ |
|---|---:|---:|---:|
| SeqL | **0.72 ± 0.01** | 0.81 ± 0.01 | 0.20 ± 0.01 |
| ER | 0.65 ± 0.03 | 0.27 ± 0.03 | 0.56 ± 0.01 |
| EWC | 0.23 ± 0.01 | 0.33 ± 0.01 | 0.06 ± 0.01 |
| PackNet | 0.55 ± 0.01 | **0.07 ± 0.02** | **0.63 ± 0.00** |
| MTL | — | — | 0.83 ± 0.00 |

**LIBERO-Object：**

| 算法 | FWT ↑ | NBT ↓ | AUC ↑ |
|---|---:|---:|---:|
| SeqL | **0.78 ± 0.04** | 0.76 ± 0.04 | 0.26 ± 0.02 |
| ER | 0.67 ± 0.07 | 0.43 ± 0.04 | 0.44 ± 0.06 |
| EWC | 0.56 ± 0.03 | 0.69 ± 0.02 | 0.16 ± 0.02 |
| PackNet | 0.60 ± 0.07 | **0.17 ± 0.05** | **0.60 ± 0.05** |
| MTL | — | — | 0.54 ± 0.02 |

**LIBERO-Goal：**

| 算法 | FWT ↑ | NBT ↓ | AUC ↑ |
|---|---:|---:|---:|
| SeqL | **0.77 ± 0.01** | 0.82 ± 0.01 | 0.22 ± 0.00 |
| ER | 0.64 ± 0.01 | 0.34 ± 0.02 | 0.49 ± 0.02 |
| EWC | 0.32 ± 0.02 | 0.48 ± 0.03 | 0.06 ± 0.00 |
| PackNet | 0.63 ± 0.02 | **0.06 ± 0.01** | **0.75 ± 0.01** |
| MTL | — | — | 0.80 ± 0.01 |

最值得注意的不是某个单一冠军，而是四条相互牵制的结论：

1. **SeqL 在所有套件上 FWT 最高。** 也就是说，论文考察的三类持续学习算法都损害了前向迁移；抗遗忘并不等于更会学新任务。
2. **PackNet 最擅长防止遗忘。** 它在 LIBERO-X 上整体突出，但在 LIBERO-Long 上被 ER 显著超过，主要短板是 FWT。作者推测，不断划分子网络使单任务可用容量缩小，长程混合知识任务因此更难学。
3. **EWC 在这些实验中甚至弱于 SeqL。** 对旧参数施加强约束可能阻碍新任务优化，正则化项带来的代价不能被忽略。
4. **ER 在四个套件上最稳健。** 它未必每项指标都第一，但在长程任务和不同知识变化之间保持了较好的综合表现。

### MTL 的逐任务成功率参考

论文还给出多任务学习在 LIBERO-90 各任务上的成功率，用于观察不同结构和任务难度。下表保留原始语言指令，数值为成功率。

| 环境任务 | ResNet-RNN | ResNet-T | ViT-T |
|---|---:|---:|---:|
| KITCHEN SCENE10 close the top drawer of the cabinet | 0.45 | 0.45 | 0.60 |
| KITCHEN SCENE10 close the top drawer of the cabinet and put the black bowl on top of it | 0.10 | 0.10 | 0.00 |
| KITCHEN SCENE10 put the black bowl in the top drawer of the cabinet | 0.00 | 0.25 | 0.05 |
| KITCHEN SCENE10 put the butter at the back in the top drawer of the cabinet and close it | 0.15 | 0.00 | 0.00 |
| KITCHEN SCENE10 put the butter at the front in the top drawer of the cabinet and close it | 0.20 | 0.00 | 0.00 |
| KITCHEN SCENE10 put the chocolate pudding in the top drawer of the cabinet and close it | 0.25 | 0.00 | 0.00 |
| KITCHEN SCENE1 open the bottom drawer of the cabinet | 0.05 | 0.00 | 0.15 |
| KITCHEN SCENE1 open the top drawer of the cabinet | 0.30 | 0.45 | 0.25 |
| KITCHEN SCENE1 open the top drawer of the cabinet and put the bowl in it | 0.05 | 0.00 | 0.00 |
| KITCHEN SCENE1 put the black bowl on the plate | 0.35 | 0.30 | 0.00 |
| KITCHEN SCENE1 put the black bowl on top of the cabinet | 0.20 | 0.70 | 0.15 |
| KITCHEN SCENE2 open the top drawer of the cabinet | 0.45 | 0.40 | 0.65 |
| KITCHEN SCENE2 put the black bowl at the back on the plate | 0.20 | 0.05 | 0.35 |
| KITCHEN SCENE2 put the black bowl at the front on the plate | 0.10 | 0.35 | 0.00 |
| KITCHEN SCENE2 put the middle black bowl on the plate | 0.35 | 0.10 | 0.00 |
| KITCHEN SCENE2 put the middle black bowl on top of the cabinet | 0.50 | 0.10 | 0.60 |
| KITCHEN SCENE2 stack the black bowl at the front on the black bowl in the middle | 0.25 | 0.05 | 0.25 |
| KITCHEN SCENE2 stack the middle black bowl on the back black bowl | 0.05 | 0.05 | 0.00 |
| KITCHEN SCENE3 put the frying pan on the stove | 0.40 | 0.30 | 0.35 |
| KITCHEN SCENE3 put the moka pot on the stove | 0.15 | 0.00 | 0.40 |
| KITCHEN SCENE3 turn on the stove | 0.60 | 0.70 | 1.00 |
| KITCHEN SCENE3 turn on the stove and put the frying pan on it | 0.15 | 0.00 | 0.35 |
| KITCHEN SCENE4 close the bottom drawer of the cabinet | 0.75 | 0.40 | 0.55 |
| KITCHEN SCENE4 close the bottom drawer of the cabinet and open the top drawer | 0.20 | 0.00 | 0.05 |
| KITCHEN SCENE4 put the black bowl in the bottom drawer of the cabinet | 0.25 | 0.30 | 0.25 |
| KITCHEN SCENE4 put the black bowl on top of the cabinet | 0.80 | 0.60 | 0.85 |
| KITCHEN SCENE4 put the wine bottle in the bottom drawer of the cabinet | 0.00 | 0.00 | 0.35 |
| KITCHEN SCENE4 put the wine bottle on the wine rack | 0.05 | 0.00 | 0.20 |
| KITCHEN SCENE5 close the top drawer of the cabinet | 0.05 | 0.80 | 0.90 |
| KITCHEN SCENE5 put the black bowl in the top drawer of the cabinet | 0.20 | 0.10 | 0.15 |
| KITCHEN SCENE5 put the black bowl on the plate | 0.05 | 0.05 | 0.10 |
| KITCHEN SCENE5 put the black bowl on top of the cabinet | 0.50 | 0.25 | 0.20 |
| KITCHEN SCENE5 put the ketchup in the top drawer of the cabinet | 0.00 | 0.00 | 0.05 |
| KITCHEN SCENE6 close the microwave | 0.10 | 0.10 | 0.20 |
| KITCHEN SCENE6 put the yellow and white mug to the front of the white mug | 0.20 | 0.05 | 0.10 |
| KITCHEN SCENE7 open the microwave | 0.70 | 0.10 | 0.45 |
| KITCHEN SCENE7 put the white bowl on the plate | 0.05 | 0.00 | 0.05 |
| KITCHEN SCENE7 put the white bowl to the right of the plate | 0.05 | 0.05 | 0.15 |
| KITCHEN SCENE8 put the right moka pot on the stove | 0.15 | 0.00 | 0.10 |
| KITCHEN SCENE8 turn off the stove | 0.20 | 0.25 | 0.75 |
| KITCHEN SCENE9 put the frying pan on the cabinet shelf | 0.45 | 0.15 | 0.05 |
| KITCHEN SCENE9 put the frying pan on top of the cabinet | 0.25 | 0.40 | 0.30 |
| KITCHEN SCENE9 put the frying pan under the cabinet shelf | 0.15 | 0.45 | 0.15 |
| KITCHEN SCENE9 put the white bowl on top of the cabinet | 0.10 | 0.10 | 0.15 |
| KITCHEN SCENE9 turn on the stove | 0.50 | 0.40 | 0.95 |
| KITCHEN SCENE9 turn on the stove and put the frying pan on it | 0.00 | 0.00 | 0.00 |

其余厨房、客厅和书房任务如下。

| 环境任务 | ResNet-RNN | ResNet-T | ViT-T |
|---|---:|---:|---:|
| LIVING ROOM SCENE1 pick up the alphabet soup and put it in the basket | 0.00 | 0.00 | 0.00 |
| LIVING ROOM SCENE1 pick up the cream cheese box and put it in the basket | 0.00 | 0.00 | 0.00 |
| LIVING ROOM SCENE1 pick up the ketchup and put it in the basket | 0.00 | 0.00 | 0.00 |
| LIVING ROOM SCENE1 pick up the tomato sauce and put it in the basket | 0.00 | 0.00 | 0.00 |
| LIVING ROOM SCENE2 pick up the alphabet soup and put it in the basket | 0.00 | 0.00 | 0.00 |
| LIVING ROOM SCENE2 pick up the butter and put it in the basket | 0.00 | 0.00 | 0.00 |
| LIVING ROOM SCENE2 pick up the milk and put it in the basket | 0.00 | 0.05 | 0.00 |
| LIVING ROOM SCENE2 pick up the orange juice and put it in the basket | 0.00 | 0.00 | 0.00 |
| LIVING ROOM SCENE2 pick up the tomato sauce and put it in the basket | 0.00 | 0.05 | 0.00 |
| LIVING ROOM SCENE3 pick up the alphabet soup and put it in the tray | 0.00 | 0.05 | 0.00 |
| LIVING ROOM SCENE3 pick up the butter and put it in the tray | 0.00 | 0.30 | 0.00 |
| LIVING ROOM SCENE3 pick up the cream cheese and put it in the tray | 0.00 | 0.25 | 0.00 |
| LIVING ROOM SCENE3 pick up the ketchup and put it in the tray | 0.00 | 0.00 | 0.00 |
| LIVING ROOM SCENE3 pick up the tomato sauce and put it in the tray | 0.00 | 0.25 | 0.00 |
| LIVING ROOM SCENE4 pick up the black bowl on the left and put it in the tray | 0.00 | 0.40 | 0.20 |
| LIVING ROOM SCENE4 pick up the chocolate pudding and put it in the tray | 0.00 | 0.20 | 0.25 |
| LIVING ROOM SCENE4 pick up the salad dressing and put it in the tray | 0.00 | 0.00 | 0.10 |
| LIVING ROOM SCENE4 stack the left bowl on the right bowl and place them in the tray | 0.00 | 0.00 | 0.00 |
| LIVING ROOM SCENE4 stack the right bowl on the left bowl and place them in the tray | 0.00 | 0.00 | 0.05 |
| LIVING ROOM SCENE5 put the red mug on the left plate | 0.00 | 0.00 | 0.05 |
| LIVING ROOM SCENE5 put the red mug on the right plate | 0.15 | 0.00 | 0.00 |
| LIVING ROOM SCENE5 put the white mug on the left plate | 0.10 | 0.15 | 0.05 |
| LIVING ROOM SCENE5 put the yellow and white mug on the right plate | 0.35 | 0.05 | 0.05 |
| LIVING ROOM SCENE6 put the chocolate pudding to the left of the plate | 0.10 | 0.65 | 0.00 |
| LIVING ROOM SCENE6 put the chocolate pudding to the right of the plate | 0.05 | 0.55 | 0.00 |
| LIVING ROOM SCENE6 put the red mug on the plate | 0.00 | 0.20 | 0.00 |
| LIVING ROOM SCENE6 put the white mug on the plate | 0.00 | 0.20 | 0.00 |
| STUDY SCENE1 pick up the book and place it in the front compartment of the caddy | 0.00 | 0.00 | 0.05 |
| STUDY SCENE1 pick up the book and place it in the left compartment of the caddy | 0.20 | 0.05 | 0.00 |
| STUDY SCENE1 pick up the book and place it in the right compartment of the caddy | 0.00 | 0.10 | 0.00 |
| STUDY SCENE1 pick up the yellow and white mug and place it to the right of the caddy | 0.00 | 0.30 | 0.35 |
| STUDY SCENE2 pick up the book and place it in the back compartment of the caddy | 0.35 | 0.30 | 0.00 |
| STUDY SCENE2 pick up the book and place it in the front compartment of the caddy | 0.25 | 0.10 | 0.00 |
| STUDY SCENE2 pick up the book and place it in the left compartment of the caddy | 0.25 | 0.45 | 0.05 |
| STUDY SCENE2 pick up the book and place it in the right compartment of the caddy | 0.00 | 0.20 | 0.00 |
| STUDY SCENE3 pick up the book and place it in the front compartment of the caddy | 0.20 | 0.00 | 0.00 |
| STUDY SCENE3 pick up the book and place it in the left compartment of the caddy | 0.40 | 0.45 | 0.15 |
| STUDY SCENE3 pick up the book and place it in the right compartment of the caddy | 0.00 | 0.05 | 0.05 |
| STUDY SCENE3 pick up the red mug and place it to the right of the caddy | 0.00 | 0.20 | 0.05 |
| STUDY SCENE3 pick up the white mug and place it to the right of the caddy | 0.00 | 0.00 | 0.05 |
| STUDY SCENE4 pick up the book in the middle and place it on the cabinet shelf | 0.05 | 0.20 | 0.05 |
| STUDY SCENE4 pick up the book on the left and place it on top of the shelf | 0.20 | 0.10 | 0.15 |
| STUDY SCENE4 pick up the book on the right and place it on the cabinet shelf | 0.00 | 0.25 | 0.05 |
| STUDY SCENE4 pick up the book on the right and place it under the cabinet shelf | 0.15 | 0.10 | 0.05 |

逐任务结果也提醒读者，平均 AUC 背后存在很大的任务难度差异：单步“打开抽屉”与多步“打开炉灶并放上锅”不能视为同等难度，多任务联合训练本身也远未解决所有操作任务。

### 三种算法、三种结构的完整结果

为了避免主实验只呈现 ResNet-T 而隐藏结构交互，论文给出了所有组合。下面仍按四个套件重排同一完整结果表。

**LIBERO-Long 完整结果：**

| 算法 | 结构 | FWT ↑ | NBT ↓ | AUC ↑ |
|---|---|---:|---:|---:|
| SeqL | ResNet-RNN | 0.24 ± 0.02 | 0.28 ± 0.01 | 0.07 ± 0.01 |
| SeqL | ResNet-T | 0.54 ± 0.01 | 0.63 ± 0.01 | 0.15 ± 0.00 |
| SeqL | ViT-T | 0.44 ± 0.04 | 0.50 ± 0.05 | 0.13 ± 0.01 |
| ER | ResNet-RNN | 0.16 ± 0.02 | 0.16 ± 0.02 | 0.08 ± 0.01 |
| ER | ResNet-T | 0.48 ± 0.02 | 0.32 ± 0.04 | 0.32 ± 0.01 |
| ER | ViT-T | 0.38 ± 0.05 | 0.29 ± 0.06 | 0.25 ± 0.02 |
| EWC | ResNet-RNN | 0.02 ± 0.00 | 0.04 ± 0.01 | 0.00 ± 0.00 |
| EWC | ResNet-T | 0.13 ± 0.02 | 0.22 ± 0.03 | 0.02 ± 0.00 |
| EWC | ViT-T | 0.05 ± 0.02 | 0.09 ± 0.03 | 0.01 ± 0.00 |
| PackNet | ResNet-RNN | 0.13 ± 0.00 | 0.21 ± 0.01 | 0.03 ± 0.00 |
| PackNet | ResNet-T | 0.22 ± 0.01 | 0.08 ± 0.01 | 0.25 ± 0.00 |
| PackNet | ViT-T | 0.36 ± 0.01 | 0.14 ± 0.01 | **0.34 ± 0.01** |
| MTL | ResNet-RNN | — | — | 0.20 ± 0.01 |
| MTL | ResNet-T | — | — | 0.48 ± 0.01 |
| MTL | ViT-T | — | — | 0.46 ± 0.00 |

**LIBERO-Spatial 完整结果：**

| 算法 | 结构 | FWT ↑ | NBT ↓ | AUC ↑ |
|---|---|---:|---:|---:|
| SeqL | ResNet-RNN | 0.50 ± 0.01 | 0.61 ± 0.01 | 0.14 ± 0.01 |
| SeqL | ResNet-T | 0.72 ± 0.01 | 0.81 ± 0.01 | 0.20 ± 0.01 |
| SeqL | ViT-T | 0.63 ± 0.02 | 0.76 ± 0.01 | 0.16 ± 0.01 |
| ER | ResNet-RNN | 0.40 ± 0.02 | 0.29 ± 0.02 | 0.29 ± 0.01 |
| ER | ResNet-T | 0.65 ± 0.03 | 0.27 ± 0.03 | 0.56 ± 0.01 |
| ER | ViT-T | 0.63 ± 0.01 | 0.29 ± 0.02 | 0.50 ± 0.02 |
| EWC | ResNet-RNN | 0.14 ± 0.02 | 0.23 ± 0.02 | 0.03 ± 0.00 |
| EWC | ResNet-T | 0.23 ± 0.01 | 0.33 ± 0.01 | 0.06 ± 0.01 |
| EWC | ViT-T | 0.32 ± 0.03 | 0.48 ± 0.03 | 0.06 ± 0.01 |
| PackNet | ResNet-RNN | 0.27 ± 0.03 | 0.38 ± 0.03 | 0.06 ± 0.01 |
| PackNet | ResNet-T | 0.55 ± 0.01 | 0.07 ± 0.02 | **0.63 ± 0.00** |
| PackNet | ViT-T | 0.57 ± 0.04 | 0.15 ± 0.00 | 0.59 ± 0.03 |
| MTL | ResNet-RNN | — | — | 0.61 ± 0.00 |
| MTL | ResNet-T | — | — | 0.83 ± 0.00 |
| MTL | ViT-T | — | — | 0.79 ± 0.01 |

**LIBERO-Object 完整结果：**

| 算法 | 结构 | FWT ↑ | NBT ↓ | AUC ↑ |
|---|---|---:|---:|---:|
| SeqL | ResNet-RNN | 0.48 ± 0.03 | 0.53 ± 0.04 | 0.15 ± 0.01 |
| SeqL | ResNet-T | 0.78 ± 0.04 | 0.76 ± 0.04 | 0.26 ± 0.02 |
| SeqL | ViT-T | 0.76 ± 0.03 | 0.73 ± 0.03 | 0.27 ± 0.02 |
| ER | ResNet-RNN | 0.30 ± 0.01 | 0.27 ± 0.05 | 0.17 ± 0.05 |
| ER | ResNet-T | 0.67 ± 0.07 | 0.43 ± 0.04 | 0.44 ± 0.06 |
| ER | ViT-T | 0.70 ± 0.02 | 0.28 ± 0.01 | 0.57 ± 0.01 |
| EWC | ResNet-RNN | 0.17 ± 0.04 | 0.23 ± 0.04 | 0.06 ± 0.01 |
| EWC | ResNet-T | 0.56 ± 0.03 | 0.69 ± 0.02 | 0.16 ± 0.02 |
| EWC | ViT-T | 0.57 ± 0.03 | 0.64 ± 0.03 | 0.23 ± 0.00 |
| PackNet | ResNet-RNN | 0.29 ± 0.02 | 0.35 ± 0.02 | 0.13 ± 0.01 |
| PackNet | ResNet-T | 0.60 ± 0.07 | 0.17 ± 0.05 | **0.60 ± 0.05** |
| PackNet | ViT-T | 0.58 ± 0.03 | 0.18 ± 0.02 | 0.56 ± 0.04 |
| MTL | ResNet-RNN | — | — | 0.10 ± 0.03 |
| MTL | ResNet-T | — | — | 0.54 ± 0.02 |
| MTL | ViT-T | — | — | 0.78 ± 0.02 |

**LIBERO-Goal 完整结果：**

| 算法 | 结构 | FWT ↑ | NBT ↓ | AUC ↑ |
|---|---|---:|---:|---:|
| SeqL | ResNet-RNN | 0.61 ± 0.01 | 0.73 ± 0.01 | 0.16 ± 0.00 |
| SeqL | ResNet-T | 0.77 ± 0.01 | 0.82 ± 0.01 | 0.22 ± 0.00 |
| SeqL | ViT-T | 0.75 ± 0.01 | 0.85 ± 0.01 | 0.20 ± 0.01 |
| ER | ResNet-RNN | 0.41 ± 0.00 | 0.35 ± 0.01 | 0.26 ± 0.01 |
| ER | ResNet-T | 0.64 ± 0.01 | 0.34 ± 0.02 | 0.49 ± 0.02 |
| ER | ViT-T | 0.57 ± 0.00 | 0.40 ± 0.02 | 0.38 ± 0.01 |
| EWC | ResNet-RNN | 0.16 ± 0.01 | 0.22 ± 0.01 | 0.06 ± 0.01 |
| EWC | ResNet-T | 0.32 ± 0.02 | 0.48 ± 0.03 | 0.06 ± 0.00 |
| EWC | ViT-T | 0.32 ± 0.04 | 0.45 ± 0.04 | 0.07 ± 0.01 |
| PackNet | ResNet-RNN | 0.32 ± 0.03 | 0.37 ± 0.04 | 0.11 ± 0.01 |
| PackNet | ResNet-T | 0.63 ± 0.02 | 0.06 ± 0.01 | 0.75 ± 0.01 |
| PackNet | ViT-T | 0.69 ± 0.02 | 0.08 ± 0.01 | **0.76 ± 0.02** |
| MTL | ResNet-RNN | — | — | 0.59 ± 0.00 |
| MTL | ResNet-T | — | — | 0.80 ± 0.01 |
| MTL | ViT-T | — | — | 0.82 ± 0.01 |

原文在三种持续学习算法与三种结构的组合中标出每个套件 AUC 的前三名。完整表进一步说明，主文中的结构结论不是简单的全局排序，而是算法、知识类型与网络之间的交互结果。

## 实验三：语义丰富的语言嵌入并未占优

策略需要知道当前执行哪个任务。论文比较 BERT、CLIP、GPT-2 和 Task-ID 四种预训练语言嵌入。Task-ID 只是把“Task 5”这类字符串输入预训练 BERT，并不包含真实任务描述。实验固定 ResNet-T、ER 和 LIBERO-Long。

| 嵌入类型 | 维度 | FWT ↑ | NBT ↓ | AUC ↑ |
|---|---:|---:|---:|---:|
| BERT | 768 | 0.48 ± 0.02 | **0.32 ± 0.04** | 0.32 ± 0.01 |
| CLIP | 512 | **0.52 ± 0.00** | 0.34 ± 0.01 | **0.35 ± 0.01** |
| GPT-2 | 768 | 0.46 ± 0.01 | 0.34 ± 0.02 | 0.30 ± 0.01 |
| Task-ID | 768 | 0.50 ± 0.01 | 0.37 ± 0.01 | 0.33 ± 0.01 |

四种嵌入之间没有统计显著差异，Task-ID 也能与语义更丰富的描述嵌入竞争。作者推测，这些句子嵌入在实际策略中更像用于区分任务的 bag-of-words 标识，而没有充分利用指令语义。论文因此仍默认使用 BERT，但把更好的语言编码列为后续需求。

## 实验四：任务顺序会改变同一个算法的表现

现实中的机器人无法总是选择先学什么，因此持续学习算法不应对某种固定课程高度敏感。实验固定 ResNet-T，在五种任务顺序上比较 ER 和 PackNet。

![不同任务顺序的表现](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/taskorder.png)

> 图解：图中比较 ER 与 PackNet 在五种任务顺序上的持续学习表现，每个固定顺序的误差棒表示表现标准差。两种算法都随任务顺序变化而波动，其中 PackNet 的顺序差异达到统计显著，说明任务课程会实质影响评测结论。

这个结果使“同一任务集上的平均分”多了一层条件：任务以什么顺序到来，也是算法稳健性的一部分。

## 实验五：朴素监督预训练可能产生负迁移

LIBERO-90 的 90 个短程任务被用于预训练，LIBERO-Long 的 10 个长程任务用于下游评测。三种结构都先在 90 个任务上进行 50 epochs 的 BC，每 5 epochs 保存 checkpoint，并选出各结构表现最好的预训练模型，再进入不同持续学习算法。

![预训练与从头训练对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/pretrain.png)

> 图解：图中按算法与策略结构组合对比无预训练和有预训练的下游表现，同时给出 MTL 作为参考。基本监督预训练并未带来一致收益，反而会损害后续终身学习表现；结合 SeqL 的 FWT 优势，作者认为需要更适合持续学习的预训练方法，而不是简单扩大离线监督数据。

值得注意的是，预训练模型的注意力有时甚至更关注任务相关区域，但执行表现仍较低。这表明表征或注意力图的“语义好看”不能直接等同于策略能力。

## 训练过程曲线：均值之外还能看到什么

前面的表格概括了三个指标，下面的曲线则展示每个任务在连续学习过程中的成功率变化。所有子图纵轴均为成功率；横轴对应该任务随任务流推进、在不同学习阶段的表现。例如每组左上角子图展示第一个任务在依次学习 10 个任务过程中的变化。

### 固定策略，比较算法

![ResNet-RNN 下的算法比较](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/algo_resnet_rnn.png)

> 图解：固定 ResNet-RNN，比较不同算法在四个任务套件上的逐任务成功率。每行或每个子图追踪特定任务，能够区分“刚学会当前任务”和“学习后续任务后仍保持旧任务”两类表现。

![ResNet-T 下的算法比较](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/algo_resnet_t.png)

> 图解：固定 ResNet-T 后，ER、EWC、PackNet 等方法的保持能力差异更直观。曲线把主表中较高的 PackNet NBT 表现、ER 的综合稳健性以及 SeqL 的遗忘过程展开到完整任务流上。

![ViT-T 下的算法比较](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/algo_vit_t.png)

> 图解：固定 ViT-T 比较算法，可与前两组图交叉查看。它能帮助识别某个算法的优势是否依赖视觉编码器，而不是只凭跨结构平均值下结论。

### 固定算法，比较策略结构

![EWC 下的结构比较](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/arch_ewc.png)

> 图解：固定 EWC 比较 ResNet-RNN、ResNet-T 和 ViT-T。各子图仍以成功率为纵轴，展示同一任务在整个终身学习过程中的变化，用于观察参数正则化在不同结构上的作用。

![ER 下的结构比较](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/arch_er.png)

> 图解：固定 ER 后，三种结构的曲线可直接比较。该图对应主实验中的现象：ResNet-T 在多数套件上更强，而 ViT-T 在物体变化丰富的任务上更有竞争力。

![PackNet 下的结构比较](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/arch_packnet.png)

> 图解：固定 PackNet 比较三种结构，重点观察网络容量逐任务分配后的表现。ViT-T 在 LIBERO-Long 上的优势，以及 ResNet-T 与 ViT-T 在其他套件上的接近表现，都可以结合曲线理解。

## 为什么不能用 BC Loss 替代成功率

监督学习中，Loss 降低通常意味着预测改善；但机器人执行存在误差累积。训练数据上的微小动作误差，可能在闭环执行中把机器人带到示范分布之外，随后误差继续放大，最终导致任务失败。

论文对 ER、EWC 和 PackNet 同时绘制 Loss 与成功率。一个反直觉现象是：EWC 有时 Loss 最低，成功率却不好；ER 可能 Loss 最高，实际执行反而优于 EWC。因此，选择 checkpoint 和评估终身学习都应以执行成功率为核心。

![ResNet-RNN 的 Loss 与成功率](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/lsr_algo_resnet_rnn.png)

> 图解：固定 ResNet-RNN，violet 色表示 ER、灰色表示 EWC、蓝色表示 PackNet。第一行是任务 $i$ 在终身学习过程中的 Loss，第二行是对应成功率；四个任务套件并排比较，展示低 Loss 与高成功率并不稳定对应。

![ResNet-T 的 Loss 与成功率](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/lsr_algo_resnet_t.png)

> 图解：固定 ResNet-T，第一行展示 Loss，第二行展示成功率，颜色仍分别对应 ER、EWC 和 PackNet。该图用于验证 Loss 与成功率的脱节并非只出现在 RNN 结构上。

![ViT-T 的 Loss 与成功率](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/lsr_algo_vit_t.png)

> 图解：固定 ViT-T 后再次比较三种算法的 Loss 与执行成功率。三组图共同支持论文的指标选择：离线 BC Loss 只能描述示范拟合，无法充分反映闭环执行中的误差累积与任务完成能力。

## 注意力可视化：策略在看什么，又不等于什么

成功率说明策略是否完成任务，注意力图则提供一种过程解释。论文采用基于扰动的可视化方法：对输入图像 $I$ 的位置 $(i,j)$ 施加 Gaussian blur，得到 $\Phi(I,i,j)$，再比较原图和扰动图经过空间模块后的潜表示。

显著性分数为：

$$
S_{\pi}(i,j)=\frac{1}{2}\left\|\pi_u(I)-\pi_u\left(\Phi(I,i,j)\right)\right\|^2
$$

其中 $\pi_u$ 表示 ResNet 或 ViT 编码器的空间潜表示。$S_{\pi}(i,j)$ 越大，说明遮蔽该区域越能改变策略表示。为降低计算量，只计算 $i\bmod 5$、$j\bmod 5$ 对应的位置，最后归一化：

$$
P(i,j)=\frac{S_{\pi}(i,j)}{\sum_{i,j}S_{\pi}(i,j)}
$$

### 不同任务套件：策略会关注无关区域

![不同任务套件的注意力](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/fig21.png)

> 图解：使用 ER 和 ResNet-T，对四个套件共 12 个任务进行注意力比较，每行对应一个任务套件。策略往往更关注机械臂和目标放置区域，而不是目标物体；有时还会关注桌面空白处等无关区域，说明策略可能把无关视觉特征与动作建立虚假相关。

这为跨任务泛化不佳提供了一种解释：如果视觉特征依赖特定背景或布局，新任务中的分布变化就可能破坏原来的决策依据。

### 同一任务随学习进程：遗忘在视觉上如何发生

![同一任务的注意力演化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/fig22.png)

> 图解：任务是把 alphabet soup 和 tomato sauce 都放进篮子。各行分别对应 ER/PackNet 与 ResNet-T/ViT-T 的组合，依次展示初始策略以及学完第 3、5、10 个任务后的注意力。ViT 编码器的注意力随时间更一致，ResNet 的注意力逐渐变散；PackNet 因拆分模型容量，也表现出更稳定的注意力。

### 不同算法：注意力相似，性能仍可能相差很大

![不同持续学习算法的注意力](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/fig23.png)

> 图解：固定 ResNet-T，在 LIBERO-Long 的第 5、10 任务上比较算法。第二行是在学完第 10 个任务后回测第 5 个任务，用来观察后向迁移中的注意力差异。PackNet 的注意力通常更集中，常呈单一峰；ER 与 EWC 的注意力图可以相似，但 EWC 的实际表现差得多，因此注意力只能辅助分析，不能预测性能。

### 不同结构：ResNet 逐渐发散，ViT 可能整体跳走

![不同策略结构的注意力](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/fig24.png)

> 图解：固定 ER，在 LIBERO-Long 的第 5、10 任务上比较三种结构，第二行同样展示旧任务回测。ViT 的注意力比 ResNet 更集中；ResNet 遗忘时注意力往往逐渐稀释，ViT 遗忘时却可能完全转移到别处。ResNet 搭配 LSTM 或时序 Transformer 时，注意力还呈现未来轨迹走向的线索，而 ViT 编码器中未观察到这一现象。

### 不同任务顺序：同一任务也会形成不同注意模式

![不同任务顺序下的注意力](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/fig25.png)

> 图解：使用 ER 和 ResNet-T，在 LIBERO-Long 的三个任务上比较三种顺序，每行对应一种任务流，图题标出该任务在序列中的位置。同一任务处于不同学习位置时，注意力图会改变；越靠后学习的任务，注意力呈越发散的趋势，与定量顺序实验形成呼应。

### 有无预训练：更合理的注意力不保证更高成功率

![预训练前后的注意力比较](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/LIBERO-Benchmarking-Knowledge-Transfer-for-Lifelong-Robot-Learning/figures/fig26.png)

> 图解：固定 ResNet-T，在 LIBERO-Long 的三个任务上，比较不同持续学习算法有无预训练时的注意力。预训练模型更容易关注任务无关区域；部分预训练策略虽然更关注任务相关特征，表现却仍低于未预训练版本，再次说明语义上合理的注意力图与执行成功率没有必然正相关。

## 总结：LIBERO 留下的不只是一个任务集合

- **基准设计**：LIBERO 用 Ego4D 行为模板、Robosuite 和 PDDL 目标描述构建可扩展流水线，并固定 4 个套件、130 个任务及人类示范，覆盖空间、物体、目标与混合知识迁移。
- **结构结论**：时序 Transformer 整体优于 RNN，但 ResNet 与 ViT 的优劣依赖知识类型和持续学习算法，没有通吃所有任务的视觉结构。
- **算法结论**：SeqL 在四个套件上 FWT 全部最高；PackNet 抗遗忘突出但受容量分配限制；ER 综合最稳健；EWC 的强参数约束在这些实验中表现不佳。
- **训练结论**：语义丰富的语言嵌入未显著优于 Task-ID，任务顺序显著影响表现，朴素监督预训练还可能伤害下游终身学习。
- **评测结论**：机器人策略应优先看真实执行成功率；BC Loss 和注意力图都能提供辅助信息，但不能替代任务完成指标。

未来需要同时推进空间与时序信息建模、兼顾前向迁移和知识保持的算法，以及面向持续学习的预训练；论文当前实验主要基于模仿学习，并指出长期来看还应研究人类示范数据的用户隐私保护。

> 本文参考自 [LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning](https://arxiv.org/abs/2306.03310)