# π0.5：异构数据共训，让机器人在陌生家庭打扫

机器人要想真正有用，就必须走出实验室，在从没见过的真实家庭里干活。这篇文章要解决的核心问题是：**VLA（Vision-Language-Action）模型的开放式泛化到底能走多远**——不是换一个相似的房间，而是进入一个全新的家，面对全新的物品、布局和抽屉把手，完成「清理厨房」「整理卧室」这类长达 10 到 15 分钟的多阶段任务。Physical Intelligence 给出的答案是**π0.5**：基于 π0 构建，通过**异构数据共训练（co-training）**把知识从多种来源灌进同一个模型。最反直觉的数字是：训练样本中 **97.6% 并不来自目标移动机械臂平台**，而是来自其他机器人、高层语义预测和互联网数据——但模型依然能控制移动机械臂在**训练时从未见过的三个真实家庭**里收拾厨房和卧室。这也是首个端到端学习系统在全新家庭中完成此类长程灵巧操作的公开演示。

![π0.5 teaser](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/pibnb-teaser-bedroom.png)

> 图解：π0.5 把来自异构来源的知识——其他机器人的数据、高层子任务预测、人类语言指令、互联网数据——汇聚到一个模型中，从而实现跨环境、跨物体的广泛泛化。图中的移动机械臂正在一个**从未出现在训练数据中**的家庭里打扫卧室，执行的是持续 10 到 15 分钟的复杂多阶段行为。

## 背景：VLA 很强，但泛化仍是软肋

过去两年，VLA 模型通过微调预训练视觉语言模型（VLM）来做机器人控制，配合 flow matching、diffusion 或高效动作 tokenization 等动作解码机制，已经能完成不少复杂的操作任务。但仔细看评测设定就会发现一个共同问题：**大多数 VLA 的测试环境和训练环境高度相似**。

对「抓起一个杯子」这种简单技能，靠暴力扩充机器人数据的场景覆盖就能换来泛化。但对「清理一个陌生的厨房」这种长程任务，靠堆机器人数据去覆盖所有可能的场景组合，在工程上根本不可行——这正是开放世界泛化（Open-World Generalization）的难点。

文章的核心洞察来自一个类比：人类解决问题靠的不全是亲力亲为的经验，还包括别人告诉你的事实、书里读到的知识、在其他任务中获得的迁移能力。**一个可泛化的机器人学习系统，也应该能从多种异构信息源中迁移经验**，哪怕这些信息源的格式千差万别——有的来自其他形态的机器人，有的是网页上的图文问答，有的甚至只是人类口头的一句指令。

VLA 架构恰好提供了实现这件事的工具箱：它本质上是序列建模框架，可以把图像、文本、动作等不同模态统一编码进同一个 token 序列，因此天然支持在同一个模型上**共训练**机器人数据、语言数据和视觉任务数据。π0.5 就是把这件事系统性地做到了极致。

## π0.5 的架构：一个模型，两层推理

π0.5 的设计是一个简单的分层架构：同一个模型，在每个推理步先预测**高层语义子任务**，再基于该子任务预测**低层动作序列**（action chunk）。

![模型总览](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/Figure_3.png)

> 图解：π0.5 分两个阶段训练。**预训练阶段**把所有数据来源（多种机器人平台、高层语义动作预测、互联网数据）统一成离散 token 进行训练，机器人动作使用 FAST 动作分词器表示为离散 token；**后训练阶段**把模型专精到移动操作任务上，加入人类监督者的口头指令数据（VI），并改用 flow matching 来表示动作分布，从而支持高效的实时推理和细粒度连续动作。推理时模型先输出高层子任务，再基于子任务预测低层动作。

### 联合分布的分解

模型的输出同时包含文本和动作，其分布可以写成：

$$
\pi_\theta(\mathbf{a}_{t:t+H}, \hat{\ell} \mid \mathbf{o}_t, \ell) = \pi_\theta(\mathbf{a}_{t:t+H} \mid \mathbf{o}_t, \hat{\ell}) \, \pi_\theta(\hat{\ell} \mid \mathbf{o}_t, \ell)
$$

其中 $\mathbf{o}_t = [\mathbf{I}^1_t, ..., \mathbf{I}^n_t, \mathbf{q}_t]$ 是所有相机图像和机器人本体状态（关节角、夹爪位姿、躯干升降、底盘速度），$\ell$ 是高层任务指令（如「把碗碟放进水槽」），$\hat{\ell}$ 是模型输出的文本（可以是预测的高层子任务，也可以是网页数据的问答答案），$\mathbf{a}_{t:t+H}$ 是动作序列。

注意一个关键设计：**动作分布不直接依赖任务指令 $\ell$，只依赖子任务 $\hat{\ell}$**。高层推理负责 $\pi_\theta(\hat{\ell} \mid \mathbf{o}_t, \ell)$，低层推理负责 $\pi_\theta(\mathbf{a}_{t:t+H} \mid \mathbf{o}_t, \hat{\ell})$，两者由**同一个模型**承担。这个设计的聪明之处在于：两层推理可以各自吸收不同类型的知识——低层从其他机器人的动作数据中受益，高层从网页语义数据和人类口头指令中受益，知识在模型内部自动分流。

### 离散与连续动作表示的混合训练

这里有一个工程上的精妙权衡。FAST 分词器把动作编码成离散 token，训练效率高、可扩展；但推理时需要昂贵的自回归解码，不适合 50 Hz 的实时控制。Flow matching 表示连续动作、推理快，但全程用它训练成本高。

π0.5 的解法是**两者都要**：预训练阶段全部用离散 token（相当于一个标准 VLM 训练，$\alpha = 0$），后训练阶段再随机初始化一个更小的「动作专家」（action expert），用 flow matching 非自回归地输出连续动作。两类动作 token 之间通过 attention mask 互相隔离，防止信息泄漏。总损失为：

$$
\mathbb{E}_{\mathcal{D}, \tau, \omega} \Big[ H\big(x_{1:M}, f^\ell_\theta(\mathbf{o}_t, \ell)\big) + \alpha \left\| \omega - \mathbf{a}_{t:t+H} - f^a_\theta(\mathbf{a}^{\tau, \omega}_{t:t+H}, \mathbf{o}_t, \ell) \right\|^2 \Big]
$$

其中第一项是文本（含 FAST 动作 token）的交叉熵损失，第二项是动作专家输出的 flow 向量场回归损失（目标是 $\omega - \mathbf{a}_{t:t+H}$），$\alpha = 10.0$ 是平衡系数。flow matching 中 $\mathbf{a}^{\tau, \omega}_{t:t+H} = \tau \mathbf{a}_{t:t+H} + (1-\tau)\omega$，$\omega \sim \mathcal{N}(0, \mathbf{I})$。推理时文本 token 自回归解码，随后用 **10 步去噪**积分出连续动作。

### 注意力与结构细节

模型以 PaliGemma VLM 为骨干：2B 参数的 VLM（width 2048、depth 18），外加一个 300M 参数的动作专家（width 1024）。与标准 LLM 的因果注意力不同，图像 patch、文本 prompt 和连续动作 token 使用**双向注意力**；机器人本体状态被离散化后作为文本 token 输入。flow matching 的时间步 $\tau$ 不直接与动作拼接，而是通过一个单独的 MLP（sinusoidal 位置编码 + 两层 swish）配合 adaptive RMSNorm 注入动作专家的每一层。

![attention mask](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/attention_mask.png)

> 图解：π0.5 每层的注意力掩码模式。图像、prompt 和本体状态构成完整的前缀（彼此双向可见）；FAST 动作 token 可以 attend 到前缀并在自身之间自回归；动作专家的 embedding 只能 attend 到前缀和彼此，**不能** attend 到 FAST 动作 token。信息从 VLM 到动作专家是单向流动的，避免两种动作表示之间的信息泄漏。

时间步采样上，π0.5 沿用 π0 的做法，偏向采样低时间步：$p(\tau) = \mathrm{Beta}(\frac{s-\tau}{s}; \alpha=1.5, \beta=1)$，取 $s = 0.999$，最多支持 1000 步积分。所有输入图像还经过随机裁剪、缩放、旋转（±5°）和颜色抖动的数据增强。

## 训练配方：六类数据，各管一摊

预训练在 280k 步内混合以下五类数据（如图），全部统一为 next-token prediction：

![预训练与后训练任务示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/pretraining-finetuning-tasks.png)

> 图解：预训练数据包括移动机械臂数据（MM）、多环境非移动机械臂数据（ME）、实验室条件下的跨本体数据（CE）、高层子任务预测（HL）和多模态网页数据（WD，涵盖图像描述、问答、物体定位）。后训练阶段额外加入口头指令数据（VI），并去掉实验室跨本体数据（CE），让模型专注于移动操作与多样化环境。

- **MM（Mobile Manipulator）**：约 **400 小时**移动机械臂在约 **100 个不同家庭**中执行家务任务的数据。这是与评测最直接相关的一块，但只占训练样本的很小一部分。
- **ME（Multi-Environment）**：固定安装在桌面或支架上的单臂/双臂机器人在更多家庭环境中采集的数据。它们更轻、更好运输，因此能覆盖远比 MM 更广的环境——虽然本体形态不同。
- **CE（Cross-Embodiment）**：实验室桌面环境下、多种机器人本体上采集的广泛任务数据（收桌子、叠衣服等），并包含开源的 OXE 数据集。
- **HL（High-Level）**：对所有包含多子任务的机器人数据人工标注语义子任务标签（如「清理卧室」拆成「整理毯子」「拿起枕头」），并标注相关物体的 bounding box，训练模型先预测物体框、再预测子任务、最后执行动作。这让模型天然同时具备高层策略和低层策略的能力，思路类似语言模型的 chain-of-thought。
- **WD（Web Data）**：图像描述（CapsFusion、COCO）、问答（Cambrian-7M、PixMo、VQAv2）和物体定位数据，后者还扩充了室内场景与家居物体的网页标注。

所有动作数据按各维度 1% 和 99% 分位数归一化到 $[-1, 1]$，动作维度统一取所有数据集中的最大值，低维机器人补零。文本 prompt 中用 `<control_mode> joint/end effector <control_mode>` 区分控制目标类型。

**后训练阶段**再做 80k 步：加入 flow matching 动作专家，数据换成 MM + ME 中筛选出的成功且时长受限的 episode，保留网页数据（WD）以维持语义能力，保留多环境数据对应的 HL 切片，并新增第六类数据——**VI（Verbal Instruction）**：由专家用户「用语言遥控」机器人逐步完成任务，本质上是在示范什么是好的高层子任务输出。这批口头指令数据只占高层移动操作样本的约 **11%**，但后文的实验会证明它不可或缺。

## 机器人系统：极简控制的端到端方案

![机器人系统](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/robot_system_overview.png)

> 图解：实验使用两种移动机械臂平台，均配备 4 个相机（前视、后视、双手腕各一）、两个 6 DoF 手臂（平行夹爪）、全向移动底盘和躯干升降机构。π0.5 直接控制每个手臂的关节与夹爪、底盘速度和升降位置，状态和动作空间共 18-19 维。

控制系统刻意做得非常简单：模型以 50 Hz（配合 action chunking）直接输出目标位姿和底盘速度，由普通 PD 控制器跟踪，**没有任何额外的轨迹规划或碰撞检测**，所有操作与导航控制完全端到端。高层推理使用全部 4 个相机，低层推理使用手腕和前视相机。

## 实验：五个问题层层递进

所有实验都在**训练时未见过的环境**中进行：定量对比用可控的 mock 房间，最终评测在三个从未进过训练集的真实家庭（如图）。

![评测环境](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/visualize_eval_envs.png)

> 图解：左侧是用于可控、可复现定量对比的 mock 房间，右侧是用于最终真实评测的实际家庭。所有评测环境都包含训练时未见过的物体、背景和布局。

### 问题一：能在真实新家里干活吗？

能，而且相当稳定。在三个训练集之外的真实家庭中，机器人只需一句高层指令（如「把碗碟放进水槽」），高层推理会自动分解出合适的子步骤（如「拿起杯子」），完成多个持续 2 到 5 分钟的多阶段任务。评分规则按任务步骤的完成百分比计分（例如一半碗碟入水槽约为 50%）。

![真实家庭评测](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/final_real_home_eval_filmstrip.png)

![真实家庭定量结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/real_home_quantitative_eval_plot.png)

> 图解：左图展示了三个家庭中各一个代表性任务的全过程（Home 1 把物品放进抽屉、Home 2 把碗碟放进水槽、Home 3 把衣物放进洗衣篮），每帧下方蓝色文字是模型自主预测的高层子任务。右图是 10 次试验平均的任务进度，可以看到模型在 mock 环境中的成绩能够代表其在真实家庭中的表现。

### 问题二：泛化能力随训练场景数量如何增长？

作者用 3、12、22、53、82、104 个地点的 MM 数据分别后训练（预训练不含 MM，各模型见过的样本数相同，以排除数据量混淆）。结果呈现清晰的单调趋势：

![环境数量扩展](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/env_scaling.png)

> 图解：四项测试任务（碗碟入水槽、物品入抽屉、衣物入篮、整理床铺）的平均成绩随训练地点数增加而提升。绿色虚线/柱是一个「见过测试家庭数据」的上界对照——104 地点模型的成绩与之相当，说明共训练配方基本弥合了泛化鸿沟；而浅绿（直接在测试环境数据上训练）和浅黄（只用 104 地点 MM 数据、无任何共训练）两个基线都显著更差，证明其他数据源即使在不直接使用测试环境数据时也至关重要。

![语言跟随与环境数量](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/env_scaling_results0.png)

> 图解：语言跟随评测要求机器人按指令从五个物体中挑出目标（目标放得比干扰物更远，纯猜只能有 ~20% 准确率），并放入指定位置。无论分布内（训练见过的类别、新实例）还是分布外（完全没见过的物体类别）物体，语言跟随率和成功率都随训练地点数稳步上升，分布外物体的提升相对更慢。

### 问题三：每种共训练成分有多重要？

对训练配方做消融，分别去掉网页数据（no WD）、多环境数据（no ME）、实验室跨本体数据（no CE），以及同时去掉 ME 和 CE（即只剩目标平台和网页数据）：

![配方消融](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/performance_vs_ll_data.png)

> 图解：在 mock 家庭的四项任务上（每个策略每任务 10 次试验），去掉 ME 或 CE 中的任何一个都会显著掉分，两个都去掉掉得更狠——**跨本体迁移是最关键的成分之一**。有意思的是，no WD 在这组端到端任务上差异不显著。

![消融与语言跟随](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/data_vs_generalization.png)

> 图解：换到语言跟随评测上，结论出现了关键分化：去掉网页数据（WD）对**分布外物体**的成绩造成显著损害。作者的推测很有道理——网页数据包含对物理世界的广泛知识，正是它让模型能理解和跟随涉及**从未见过物体类别**的语言指令。

逐任务的分项结果进一步印证：「物品入抽屉」这种需要广泛物体知识的任务对 WD 最敏感，而「碗碟入水槽」这类主要靠操作技能的任务对网页数据不敏感、对机器人数据更依赖。

![分项消融](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/overall_breakdown.png)

> 图解：四个任务逐项的训练配方消融。「物品入抽屉」在去掉 ME、CE 或 WD 时都有大幅退化（它需要识别极广类别的常见物体）；「碗碟入水槽」对 WD 相对鲁棒但对跨本体数据敏感；「衣物入篮」和「整理床铺」对跨本体数据的去除同样敏感，但对其他数据变化相对钝感。

### 问题四：和 π0 相比如何？

对比对象有两个：原版 π0，以及一个强化版 π0-FAST+Flow（用联合损失训练、但只用动作数据、不含 HL 和 WD 的最强 π0 变体）。所有模型用相同的跨本体数据集、训练步数相当。

![模型对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/performance_vs_ll_model.png)

> 图解：在 mock 家庭测试环境中，π0.5 显著超过 π0 和 π0-FAST+Flow。即使让 π0 训练到 300k 步，结论依然成立——这与 FAST 一文的核心发现一致：离散 token 训练在算力效率上优于纯 diffusion 训练。语言跟随评测中 π0.5 也全面领先，且领先原版 π0 的幅度很大，说明离散 token 训练对语言跟随能力至关重要。

![语言跟随模型对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/language_vs_model.png)

> 图解：语言跟随能力的三模型对比，π0.5 优于 π0-FAST+Flow，并以很大优势超过 π0。

### 问题五：高层推理到底有多重要？

这是最富信息量的一组实验。所有变体共用完整的 π0.5 低层推理，只换高层策略：

![高层推理评估](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/performance_vs_hl_data.png)

> 图解：完整 π0.5（同一模型做高层+低层推理）成绩最好，甚至超过了人类专家充当「预言家」高层策略的上界基线。第二名出人意料地是 implicit HL——推理时不做高层预测，但训练时包含全部数据（含子任务标注）。而去掉口头指令（no VI）或网页数据（no WD）都会显著掉分；直接用 GPT-4 零样本充当高层策略则表现最差。

三个值得展开的发现：

1. **共训练本身的收益大于显式推理**。implicit HL 不运行高层推理却仍能拿到大部分收益，说明把子任务预测数据混进训练就已经教会了模型任务结构——但 no HL（连训练数据里都不含子任务标注）又显著更差，说明「高层知识」本身不可或缺，只是不一定要在推理时显式输出。
2. **仅占 11% 的口头指令数据是高性能的关键**。no VI 显著变弱，说明专家「用语言遥控机器人」的监督方式提供了独特价值——这是一种全新的监督模态。
3. **网页数据的大头收益在高层策略上**。no WD 在这里显著掉分，与问题三的端到端结果形成互补：WD 对底层操作影响小，但对「看懂场景、决定下一步做什么」至关重要。

![高层推理分项](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/HL_breakdowns.png)

> 图解：高层推理方法的分任务对比。在「物品入抽屉」和「碗碟入水槽」这类需要长程规划的任务上，高层推理至关重要（no HL 大幅掉分），且 π0.5 的自带高层策略优于 GPT-4；「衣物入篮」等较短程任务对高层策略的选择相对不敏感。

## 在真实家庭中连续工作是什么样

最后回到最直观的一组画面：在一个从未见过的厨房里，模型拿到「关上橱柜、把物品放进抽屉、擦掉洒出的污渍、把碗碟放进水槽」这样的高层指令，自主规划子任务并逐条执行。

![厨房清理过程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/a-Vision-Language-Action-Model-with-Open-World-Generalization/figures/final_fig2.png)

> 图解：π0.5 在一个训练集之外的新厨房中执行清理任务的全过程。模型既负责预测接下来要完成的子任务（如「拿起盘子」），又负责输出具体的低层动作，两级推理由同一个模型完成，整个流程持续 10 到 15 分钟。

## 局限与未来方向

文章对局限的讨论相当坦诚：

- **仍会犯错**：陌生样式的抽屉把手、物理上难开的柜门是持续性挑战；机械臂可能遮挡需要擦拭的污渍（部分可观测问题）；高层子任务推理有时会被干扰（比如放物品时反复开关同一个抽屉）。
- **指令复杂度受训练数据限制**：目前只能处理相对简单的高层 prompt，更复杂的偏好和指令需要更丰富的人工或合成标注。
- **上下文与记忆很有限**：跨房间导航、记住物品存放位置这类任务需要更丰富的上下文和记忆机制。

## 总结

- π0.5 基于 π0，通过**异构数据共训练**（其他机器人、高层子任务预测、网页数据、人类口头指令）实现开放世界泛化，训练样本中 97.6% 不来自目标移动机械臂平台。
- 分层推理用**同一个模型**先预测高层子任务、再预测低层动作，让两类知识来源在模型内部自动分流。
- **离散 token 预训练 + flow matching 后训练**的混合方案兼顾训练效率与 50 Hz 实时推理。
- 跨本体数据（ME + CE）是端到端泛化最关键的成分；网页数据的核心价值在分布外物体理解和高层语义推理上；仅占 11% 的口头指令数据不可或缺。
- 模型在三个训练集之外的真实家庭中稳定完成 10-15 分钟的多阶段家务任务，成绩接近「见过测试环境数据」的上界。

展望来看，这篇文章最有价值的遗产可能不是某个具体分数，而是它证明了：**中等规模的目标平台数据 + 精心设计的异构共训练，就能换来真实世界的广泛泛化**——而口头指令这种全新监督模态，为「人类如何把毕生经验教给机器人」打开了一个值得深入探索的方向。

> 本文参考自 [π0.5: a Vision-Language-Action Model with Open-World Generalization](https://arxiv.org/abs/2504.16054)