# RePace：LLM 推理示范加速因子，VLA 策略步数少 36.4%

让一个视觉-语言-动作（Vision-Language-Action, VLA）策略跑得快一点，最直觉的办法是在部署时给它加个「变速模块」——但这条路往往以牺牲成功率为代价。这篇 KAIST 的工作换了个思路：**在微调之前，先把示范数据本身加速**，让策略直接从「快节奏」的示范里学。核心问题是：同一段示范里，哪一段该加速、加速多少？RePace 的回答是——不要拍脑袋定规则，而是把「每个候选加速因子会怎样改变训练数据」量化出来，交给一个预训练 LLM 结合场景和动作去推理。结果相当硬：在 LIBERO 上成功试次的平均控制步数比原始策略少 36.4%，整体有效加速比 1.257；在真实 Franka 机械臂的 Stack Cup 任务上，完成时间比原始策略缩短了 48.6%，且成功率均不低于三种加速基线。

## 为什么要在「训练前」加速？

VLA 策略是从人类遥操作示范里学来的，而人操作时往往偏保守——怕碰、怕撞、怕抓不稳，动作自然慢。策略忠实地继承了这种「慢」，哪怕是在空旷的桌面上一路平移这种本该全速的场景。

针对这个问题，已有工作分两条路线：

- **测试时加速**：部署时动态调快动作间隔（如 SAIL、PaceVLA）。问题是一旦直接对预测出的动作块降采样，成功率会掉。
- **离线示范加速**：训练前先把示范数据重定时（retiming），策略直接学快动作。好处是部署时**不需要任何额外的速度选择模块**，代价是微调开销大，没法用下游策略表现来指导加速决策。

RePace 走的是第二条路。但已有的离线方法（DemoSpeedup 用动作熵找分段、VOLT 用 VLM 给分段贴标签再套用人定的固定倍率）都只回答了「**哪里**可以加速」，没有回答「**加速多少**」——尤其是，同一个分段里既有平稳搬运又有精细对准，一个统一的倍率很难两头兼顾。

> 举个例子：机械臂先直线冲向杯子，再横移一小段把手指对准杯身。直线段给 2 倍速完全没问题，但横移那段如果也给 2 倍，可能恰好把「方向改变处的那帧观测」给合并掉，策略就学不到这次微调动作了。

## 三个挑战与核心洞察

作者把离线速度选择拆成三个挑战，这其实也是整篇文章的问题框架：

1. **微调前如何比较候选加速因子的效果？** 倍率越高步数越少，但可能丢掉策略需要学习的动作细节。选择依赖于「高倍率多省几步」和「低倍率多保哪些细节」之间的权衡。
2. **哪些数据变化对任务真正重要？** 数据变化的意义取决于场景和动作：空旷直线路径上少几帧无所谓，但穿过窄缝时中间那帧观测可能正是关键。
3. **每个窗口的倍率如何考虑前后动作？** 单独看一个窗口，可能看不出某个小动作的意图；看到下一个窗口「物体被放进支架」，才能理解上一窗口的小幅旋转为什么值得保守处理。

RePace 的核心洞察是：**在微调之前，我们可以直接比较候选倍率**——用构造加速数据时完全相同的那套重定时规则，实测每个候选倍率能省多少步、会怎样改变训练用的观测-动作对，再让 LLM 结合场景和动作去解读这些变化。这就像买衣服前先把几件候选尺码都试穿一遍，而不是只看吊牌。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Reasoning-about-Demonstration-Speedup-for-Faster-Vision-Language-Action-Policies/figures/fig1_demonstration_acceleration.png)

> 图解：RePace 的离线示范加速总览。对同一段示范，RePace 比较各候选加速因子对微调所用观测和动作目标的改变，再结合记录的视觉场景与动作来解读这些变化，最终选出整段轨迹的加速方案（speedup profile）。

## RePace 方法：三个模块

RePace 把每条示范切成固定、有序、互不重叠的窗口（nominal 16 步一窗），每个窗口从候选集合 $\mathcal{R} = \{1.0, 1.5, 2.0\}$ 中选一个加速因子。示范 $\tau$ 和加速后的示范 $\widetilde{\tau}$ 定义为：

$$
\tau=\{(o_t,q_t,a_t)\}_{t=1}^{T}, \qquad \widetilde{\tau}=\Phi(\tau,\mathbf{r})
$$

其中 $o_t, q_t, a_t$ 分别是观测、机器人状态和动作，$\mathbf{r}=(r_1,\ldots,r_W)$ 是加速方案，$\Phi$ 是重定时算子。**固定窗口边界**是个务实的设计：候选倍率在同一区间上比较，不需要相位标注或分割模型。

整个框架遵循三条设计原则：(i) 用构造数据时相同的重定时规则来度量真实步数缩减和数据变化；(ii) 让选择器结合记录的视觉上下文和原始动作去解读这些变化；(iii) 以完整 episode 的视角分配各窗口的倍率。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Reasoning-about-Demonstration-Speedup-for-Faster-Vision-Language-Action-Policies/figures/fig2_repace.png)

> 图解：RePace 架构。三个组件依次是——(i) 加速推理输入：为每个窗口描述视觉上下文、原始动作和候选重定时效果；(ii) 加速方案推理：模型根据任务指令和有序的窗口输入，为完整 episode 选择加速方案并给出依据；(iii) 示范重定时：用计算候选效果时完全相同的算子和设置，应用所选方案，产出微调数据。

### 组件一：加速推理输入

对每个窗口 $w$，三类输入定义为：

$$
x_w=\big(v_w,m_w,\{e_w(r)\}_{r\in\mathcal{R}}\big)
$$

- **视觉上下文 $v_w$**：用 VLM（Qwen3-VL-32B）看记录的帧，描述任务相关物体的空间排布、路径上的障碍物、可活动空间（开阔/狭窄），并给可见关系标注帧号、不可观测的标为 unknown。
- **原始动作 $m_w$**：从机器人状态里测末端位移、路径长度、速度、角路径、角速度、夹爪开合变化和开合指令切换点。在相似的视觉场景里，这些度量可以区分「平稳搬运」和「小幅位置/姿态调整」。
- **候选重定时效果 $e_w(r)$**：这是 RePace 区别于前人的关键输入。对同一记录动作，实测每个候选倍率 $r$ 在 $\Phi$ 下产生多少输出步、相邻倍率之间多省几步、合并命令后的峰值命令范数（防止单步位移请求超标）、相邻保留观测之间的最大平移/角路径长度（捕捉被端点位移掩盖的中间运动）、以及每个夹爪切换指令对应的输出步。

### 组件二：加速方案推理

一个预训练 LLM（Qwen3.8-27B，无额外训练、无窗口级速度标签）接收任务指令和全部有序窗口输入，一次性输出整段 profile：

$$
(\mathbf{r},E)=f_{\mathrm{LLM}}(\ell,x_1,\ldots,x_W;\mathcal{I})
$$

$E$ 是带输入引用的简短解释。选择策略的设计很讲究：

- **从高往低试**：默认从最高倍率 2.0 出发，只有当「额外观测或更细的命令对所需动作确实重要」时才降到 1.5，再到 1.0。两个候选支持度相当时，选省步更多的那个。
- **联合解读线索**：回到开头那个杯子的例子——如果视觉描述说手指略偏在杯子一侧、原始动作显示这个窗口移动距离很短，选择器会把这段小移动解读为「为抓取做的调整」。此时若 2 倍速只多省一步却会跳过方向改变处的观测，它就选 1.5 把那帧留在训练数据里；反过来，空旷处的平稳搬运，中间观测无关紧要，2.0 更合适。
- **全 episode 视野**：局部小动作的意图可能要等后面窗口才显现。比如某个窗口末尾的横移，要等下一个窗口看到「夹爪开合时手指已在杯子两侧」，才能确认它是在为抓取做准备。
- **输出校验**：profile 只有在「每个窗口按序分配一个合法倍率、且解释中引用的字段都真实存在于输入中」时才被接受——这是对 LLM 幻觉的工程防线。

### 组件三：示范重定时

选定 profile 后，用与计算候选效果时**完全相同**的算子 $\Phi$ 应用它。$\Phi$ 在每个窗口内把连续源步骤分组，每个夹爪指令切换处强制开新组，并限制实测手指运动期间的压缩倍率（上限 1.5）。每组 $C_j=[s_j,e_j)$ 贡献一条训练样本：

$$
\widetilde{o}_j = o_{s_j}, \qquad \widetilde{g}_j = g_{e_j-1}, \qquad \widetilde{\mathbf{u}}_j = \operatorname{clip}_{c}\left(\sum_{t=s_j}^{e_j-1}\mathbf{u}_t\right)
$$

即：观测取组内第一步，夹爪命令取最后一步，手臂 delta 命令**累加后裁剪**。这个设计的聪明之处在于——峰值命令范数正是前面「候选重定时效果」里实测过的，选择器早就知道合并命令会不会顶到控制器上限，所以不会出现部署时才暴露的物理不可行动作。

整个离线流程可以用一句话概括：**构造输入 → LLM 推理整段 profile → 校验 → 按原规则重定时**，全部发生在微调之前，部署时策略本身没有任何加速模块。

## 实验：仿真 + 真机双重验证

实验回答两个问题：加速数据训出的策略，成功率和完成时间相比基线如何？视觉上下文和候选重定时效果这两个输入各自贡献了什么？

设置上，仿真用 LIBERO（40 个任务、1693 条示范）和 RoboCasa-Kitchen（24 个任务、7200 条示范），真机用 Franka Research 3 机械臂上的三个任务（Stack Cup 连续叠杯、Middle Cup to Basket 取中间杯入篮、Chicken to Plate 跨障碍转移）。所有策略从同一个 GR00T N1.6 预训练 checkpoint 微调，对比基线为 Uniform 固定倍率加速、DemoSpeedup 和 VOLT。

### 主结果：LIBERO 与 RoboCasa

评价指标除了成功率 SR 和成功试次平均完成步数 Time，还有一个联合指标**有效加速比（Effective Speedup, ES）**——把失败试次按任务时域计入成本，衡量「每次成功平均要付出多少步」：

$$
\mathrm{ES} = \frac{T_{\mathrm{eff,orig}}}{T_{\mathrm{eff}}}
$$

ES > 1 才说明加速在「算上失败代价」后仍然划算——这比只看成功试次的时间诚实得多。

| 方法（LIBERO Overall） | SR↑ | Time↓ | ES↑ |
|---|---|---|---|
| GR00T N1.6 (Original) | 97.45 | 151.0 | 1.000 |
| + Uniform acceleration | 84.55 | 94.2 | 1.053 |
| + DemoSpeedup | 82.40 | 97.1 | 0.932 |
| + VOLT | 78.95 | 87.3 | 0.889 |
| + **RePace** | **92.45** | 96.0 | **1.257** |

> 表格要点：VOLT 的完成时间最短（87.3），但成功率最低（78.95%），算上失败成本后 ES 只有 0.889——「跑得快但经常失败」并不划算。RePace 是唯一在 Spatial 和 Goal 两个套件上 ES 都超过 1 的方法（1.366 和 1.322），整体 SR 92.45% 在所有加速方法中最高，整体 ES 达 1.257，成功试次步数比原始策略少 36.4%。

RoboCasa 上原始策略成功率只有 68.1%（任务更难），更能看出方法的稳健性：四种加速方法都缩短了成功试次时间，但**只有 RePace 的整体 ES 超过 1（1.015）**，且在 pick-and-place 和其余 16 个任务两组中成功率都是加速方法里最高的。

### 真机结果：Franka Research 3

| 方法 | Stack Cup SR/时间(s) | Middle Cup to Basket SR/时间(s) | Chicken to Plate SR/时间(s) |
|---|---|---|---|
| Original | 71.9 / 41.6 | 81.3 / 26.8 | 62.5 / 23.8 |
| Uniform | 62.5 / 26.8 | 68.8 / 17.2 | 59.4 / 17.7 |
| DemoSpeedup | 53.1 / 32.0 | 71.9 / 20.7 | 56.3 / 20.9 |
| VOLT | 59.4 / 31.4 | 62.5 / 20.7 | 53.1 / 20.3 |
| **RePace** | **68.8 / 21.4** | **75.0 / 14.3** | **59.4 / 14.8** |

> 表格要点：RePace 在三个任务上完成时间都是所有方法里最短的，同时成功率匹配或超过所有加速基线。Stack Cup 上成功试次平均完成时间比原始策略缩短 48.6%（41.6s → 21.4s），32 次试验中只比原始策略少成功 1 次。原因正如引言里的杯子例子：RePace 在搬运段给高倍率、在对准段给低倍率；当两个候选命令都会顶到控制器上限时，它还能比较裁剪前的峰值并结合可视间隙判断高倍率是否适合对准。

![Figure 3a](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Reasoning-about-Demonstration-Speedup-for-Faster-Vision-Language-Action-Policies/figures/fig3a_stack_cup.png)

![Figure 3b](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Reasoning-about-Demonstration-Speedup-for-Faster-Vision-Language-Action-Policies/figures/fig3b_middle_cup_to_basket.png)

![Figure 3c](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Reasoning-about-Demonstration-Speedup-for-Faster-Vision-Language-Action-Policies/figures/fig3c_chicken_to_plate.png)

> 图解：Franka 真机上的三个任务——(a) Stack Cup 连续叠杯；(b) Middle Cup to Basket 从三个杯子中取中间杯放入篮子；(c) Chicken to Plate 把鸡块从平底锅转移到盘子，途中有一个杯子作为障碍。三个任务都混合了「物体搬运」和「对准/放置」，正好考验分段变速能力。

### 消融：两个输入各值多少？

在 LIBERO 上每次移除一个输入（保持同一 LLM、候选倍率、重定时算子和训练设置）：

| 变体 | 压缩率 | 整体 SR↑ | 整体 Time↓ | 整体 ES↑ |
|---|---|---|---|---|
| RePace（完整） | 1.718 | 92.45 | 96.0 | **1.257** |
| 去掉候选重定时效果 | 1.682 | 90.40 | 101.2 | 1.142 |
| 去掉视觉上下文 | 1.766 | 91.30 | 92.4 | 1.243 |

> 表格要点：去掉候选重定时效果后，压缩率反而略降（1.682），但成功率、完成时间、ES 全面变差——说明即使有场景和动作信息，选择器仍然需要「实测候选因子会怎样改变训练数据」来做决策。去掉视觉上下文后压缩率略升，Long 套件成功率从 84.6% 跌到 82.6%，说明视觉信息主要用来在「空间紧张」时保守减速、保住成功率。

![Figure 4a](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Reasoning-about-Demonstration-Speedup-for-Faster-Vision-Language-Action-Policies/figures/fig4a_decision_context_allocation.png)

![Figure 4b](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Reasoning-about-Demonstration-Speedup-for-Faster-Vision-Language-Action-Policies/figures/fig4b_decision_episode_outputs.png)

> 图解：(a) 按记录的上下文分组统计输出步数——在整体压缩率相近（与 Uniform 1.92× 对比）时，完整方法与去掉视觉上下文的变体在「开阔」场景下缩减步数相近，但在「空间紧张（Tight）」时完整方法保留了更多步，这正是视觉上下文在起保守作用；(b) 一条「把奶油奶酪放进碗」示范的逐窗口输出步数——9 个窗口中 7 个三个变体输出一致，分歧集中在 w4 和 w7，说明大多数窗口的决策很稳，真正需要推理的是少数关键窗口。

一个具体的决策案例很能说明问题：在 w7 窗口（开阔空间，记录路径 143.4mm），候选 1.0/1.5/2.0 分别输出 16/11/8 步，命令峰值从 0.986 涨到 1.821 m/s，相邻观测间最大路径从 13.2mm 涨到 25.2mm。没有候选效果数据时，选择器因「靠近碗的对准」选了 1.5；有了实测数据后，RePace 判断「握爪有充足活动空间」，放心选了 2.0。

## 总结与展望

- **范式转换**：把 VLA 加速从「部署时变速」前移到「训练前加速数据」，部署零额外模块，策略直接从快示范中学习。
- **核心机制**：用与数据构造完全相同的重定时规则，实测每个候选加速因子对训练数据的改变（步数、命令峰值、观测间隔），把这些量化效果连同视觉上下文、原始动作一起交给 LLM 推理整段加速方案。
- **结果**：LIBERO 上整体 ES 1.257、成功试次步数减少 36.4%，成功率在加速方法中最高；RoboCasa 上唯一 ES 过 1；Franka 真机三个任务完成时间全部最短，Stack Cup 提速 48.6%。
- **消融启示**：候选重定时效果贡献「数据视角」的决策依据，视觉上下文贡献「空间安全」的保守判断，两者互补。
- **工程防线**：LLM 输出需通过格式与引用校验才被接受，且沿用人类设定的保守规则（夹爪切换、手指运动期间限倍率），对 LLM 幻觉有明确的兜底。

局限也很明确：窗口边界目前是固定的，当一段窗口同时包含搬运和对准时，一个倍率要管两种动作——未来工作方向就是让窗口边界和加速因子一起自适应调整，让模型能为每段动作单独选倍率。

> 本文参考自 [RePace: Reasoning about Demonstration Speedup for Faster Vision-Language-Action Policies](http://arxiv.org/abs/2611.34864v1)