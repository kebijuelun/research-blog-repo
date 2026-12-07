# SuGA：外科手术式梯度对齐，一个后训练策略超越单任务专家

机器人基础模型（如 $\pi_{0.5}$、XR-1）要真正落地，必须在目标机器人上做接触密集、毫米级容差的后训练（post-training）。但现实中的工作站需要连续执行多个技能，不可能为每个任务来回切换几十亿参数的专用模型。直接把多任务数据混在一起微调（MT），往往会把精细技能“练废”。这篇来自 Maven Robotics 的工作给出了一个诊断加一套方案：他们发现跨任务梯度冲突会随去噪噪声水平**翻转符号**、在不同网络模块中**此消彼长且被全局梯度掩盖**；据此提出的 SuGA（Surgical Gradient Alignment，外科手术式梯度对齐）在前向做任务-噪声联合调度、在后向做模块级梯度门控加任务路由 LoRA，推理零额外开销。最硬的结果：在物理双臂机器人上，SuGA 把 $\pi_{0.5}$ 的平均成功率从 20.0% 提升到 55.0%，在 XR-1 上从 55.0% 提升到 66.7% 并在全部三个物理任务上超过单任务专家。

## 问题：多任务后训练为什么总在“帮倒忙”

机器人基础模型靠大规模预训练获得泛化能力，但要可靠完成接触密集的操作任务，仍需要针对目标本体做后训练。统一采样多任务数据做联合微调（MT）会暴露出两种失败模式：

- **负迁移坍缩**：任务间在共享表征上互相竞争，MT 相比单任务专家（ST）平均掉点最高达 19 分（ABC-Sim 上五个任务，Sweep 技能直接坍缩到 $\le 2\%$）；在物理硬件 ABC-Real 上更惨，平均掉 45 分，空中插笔和拧瓶盖两个任务成功率归零。
- **正迁移未兑现**：即便 5B 大模型 XR-1 的宽预训练先验、或 RoboTwin 2.0 强视觉随机化下的数据池化避免了整体坍缩，均匀采样依然会造成单任务最高 -26 分的严重回退，共享的运动技能迁移没有被激发出来。

作者的核心思路是：先搞清楚多任务后训练中梯度到底是怎么“打架”的，再对症下药。他们不修改 flow matching 的训练目标和推理时的 ODE 求解器，只在训练过程中做“外科手术”。

## 诊断：梯度冲突的两个隐藏维度

要理解 SuGA 的设计，先得理解它的“术前诊断”。作者基于一阶跨任务梯度对齐（gradient alignment）做分析：如果一次来自任务 $i$ 的训练更新让任务 $j$ 的留出验证损失下降，就说 $(i \to j)$ 是正迁移，反之是干扰。

具体地，沿候选训练梯度 $-\eta g^{\mathrm{tr}}$ 走一小步，任务 $j$ 的验证损失变化近似为：

$$
\Delta L^{\mathrm{val}}_j \approx -\eta\,(g^{\mathrm{val}}_j)^\top g^{\mathrm{tr}}
$$

内积为正预测协同，为负诊断冲突。作者每隔 $K$ 步计算一次训练梯度与验证梯度的归一化内积，并沿两个维度切片：

$$
A^{(m)}_{j,i,b} = \frac{(g^{\mathrm{val},m}_j)^\top\, g^{\mathrm{tr},m}_{i,b}}{\lVert g^{\mathrm{val},m}_j\rVert_2 + \varepsilon}
$$

其中 $j$ 是评估任务，$i$ 是源任务，$b$ 是 flow 噪声分桶（$B=8$ 个分位桶），$m$ 是网络模块（Vision / Language / Flow expert / Heads）。这个 $T \times T \times B \times M$ 的四维探针张量揭示了两个关键事实：

- **迁移符号随噪声水平翻转**。flow matching 的监督信号从低噪声的精细接触（$t \to 0$）到高噪声的粗略运动（$t \to 1$）连续变化。比如 Turn mug 和 Hang mug 在高噪声段（$b_6$–$b_8$）是强力“供体”（验证增益冲到 +1.11 和 +1.78），在低噪声段却互相干扰。这意味着任何“任务共享”的噪声调度都会把方向相反的偏好平均掉。
- **模块局部冲突被全局掩盖**。各任务在 Flow expert 模块冲突率仅 1.0%、Vision/Heads 不超过 0.5%，但在 Language 模块冲突率高达 30.5%。而把所有参数拼成一个大向量算全局梯度内积时，冲突率被掩盖成 0.0%——因为高范数的视觉和动作主干主导了全局点积。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SuGA-Surgical-Gradient-Alignment-for-Multi-Task-Robot-Learning/figs/figure2_gradient_alignment.png)

> 图解：在线 4-D 梯度对齐探针的两种收缩方式。(a) 对任务 $j$ 和模块 $m$ 收缩得到二维验证增益 $G(i,b)$，可见 Turn mug、Hang mug 在高噪声段 $b_6$–$b_8$ 冲到 +1.11/+1.78，低噪声段却为负——这是前向联合调度的依据；(c) 按模块切片后暴露 Language 模块 30.5% 的尖锐局部冲突（Vision、Flow expert、Heads 均 $\le 1.0\%$），而全局拼接把它掩盖为 0.0%——这是后向模块级门控的依据。

这个设计的聪明之处在于：一次探针计算（$T + TB$ 次额外反向传播）同时喂给前向和后向两套干预机制，诊断与治疗共用同一份“术前影像”。

## 方法：SuGA 的前向调度与后向手术

SuGA 把多任务后训练组织成一个在线闭环：每 $K$ 步探针更新对齐张量，前向用它调度采样，后向用它控制梯度流向。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SuGA-Surgical-Gradient-Alignment-for-Multi-Task-Robot-Learning/figs/figure3_adaptive_sampling.png)

> 图解：SuGA 闭环在线架构。(a) 采样任务 $i$ 的观测与带噪动作经过四个策略模块计算 flow 损失，每 $K$ 步探针更新 EMA 张量 $\bar{A}^{(m)}_{j,i,b}$；(b) 前向任务-流手术：约束控制器自适应调整任务概率 $p^\star(i)$（左）和任务条件噪声密度 $\pi^\star(t\mid i)$（右）；(c) 后向模块手术：每个模块 $m$ 的共享权重 $W_m$ 搭配任务路由 LoRA $\Delta W_m^{(i)}$，共享主干梯度按在线门控 $\alpha^{(m)}_i$ 缩放，LoRA 梯度不衰减。

### 前向：任务-流联合课程控制器

控制器直接优化任务-流单元 $(i,b)$ 上的联合分布 $q(i,b)$，而不是任务和噪声各自独立的边缘分布。每一步求解一个带 KL 正则的凸优化：

$$
\begin{aligned}
q^\star = \underset{q \in \Delta^{TB}}{\operatorname{arg\,max}} \quad & \sum_{j=1}^{T} w_j G_j(q) - \tau\, D_{\mathrm{KL}}(q \Vert q_0) \\
\text{s.t.} \quad & G_j(q) \ge G_j(q_0) - \delta_j, \quad j = 1, \ldots, T
\end{aligned}
$$

其中 $G_j(q) = \sum_{i,b} q(i,b)\,\bar{A}_{j,i,b}$ 是任务 $j$ 的期望一阶验证增益；KL 项防止课程坍缩；约束 $\delta_j = 0$ 即严格保证没有任何任务出现可预测的退化。因为 $q = q_0$ 天然可行，问题永远有解。

通过拉格朗日对偶，这个 $TB$ 维约束问题化简为仅 $T$ 个非负乘子 $\mu$ 上的光滑凸问题，最优分布是基线采样器的闭式 Gibbs 倾斜：

$$
q_\mu(i,b) = \frac{q_0(i,b)\,\exp(\phi_\mu(i,b))}{Z_\mu}, \qquad \phi_\mu(i,b) = \frac{1}{\tau}\sum_{j=1}^{T}(w_j + \mu_j)\,\bar{A}_{j,i,b}
$$

对偶梯度恰好等于约束松弛量 $\partial D / \partial \mu_j = G_j(q_\mu) - c_j$，用 L-BFGS-B 毫秒级求解。任何有退化风险的任务获得 $\mu_j^\star > 0$，自动上调对它有益的任务-噪声单元。最后分解 $q^\star(i,b) = p^\star(i)\,\pi^\star(b \mid i)$ 得到采样实现：供体技能被引导到协同的高噪声段，精细技能保留低噪声精炼，同时不饿死任何任务。

这里值得点评一句：大多数方法要么只重加权任务、要么只调噪声调度，SuGA 的消融会证明——由于迁移符号随噪声翻转，分开做边缘控制必然失败，必须联合。

### 后向：模块级梯度门控 + 任务路由 LoRA

前向调度有个本质局限：非负权重 $q^\star(i,b) \ge 0$ 无法抵消某个模块内部仍然反向的梯度方向。SuGA 在后向做两件事：

1. **任务路由 LoRA**：每个模块的线性层共享权重 $W_m$ 上叠加任务专属的秩 $r$ 适配分支：

$$
W_m^{(i)} = W_m + \Delta W_m^{(i)}, \qquad \Delta W_m^{(i)} = s\,U_m^{(i)} V_m^{(i)}
$$

2. **在线模块门控**：按模块计算源任务 $i$ 对“最差其他任务”的调度积分对齐，归一化后映射为软门控 $\alpha^{(m)}_i \in [\alpha_{\min}, 1]$。共享主干梯度被门控缩放 $g^{\mathrm{trunk},m}_i \leftarrow \alpha^{(m)}_i\, g^{\mathrm{trunk},m}_i$，而私有 LoRA 分支拿到完整梯度。冲突被定位到具体“任务×模块”对（例如 $\alpha^{(\text{Lang})}_{\text{Turn}} = 0.54$），协同模块则保持全开（$\alpha^{(m)}_i = 1.00$）。

门控在任务专用容量（LoRA 吸收残差）和共享主干保护（门控抑制有害更新）之间取得平衡，而且模块完全协同时可以不挂任何 LoRA——实现零新增参数。由于两套机制只在训练时生效，部署时只需激活对应任务的 LoRA 分支（或将其融合进 $W_m$），**推理延迟零开销**。

## 实验：三种骨干、三个基准、三种冲突格局

作者在三个 2B–5B 规模的预训练策略家族（3.6B $\pi_{0.5}$、2.0B ABC-DiT、5.1B XR-1）和两个仿真（ABC-Sim、RoboTwin 2.0）加一个物理（ABC-Real）双臂基准上验证。所有 MT 与 MT+SuGA 共享完全相同的批次、优化器、步数和 RTC（Real-Time Chunking）设置，唯一差别是 SuGA 机制本身。

![Figure 10](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SuGA-Surgical-Gradient-Alignment-for-Multi-Task-Robot-Learning/figs/figure10_cross_backbone_summary.png)

> 图解：跨骨干、跨基准的平均性能总览，对比单任务专家（ST）、朴素多任务（MT）和 MT+SuGA（橙色标注为相对 MT 的点数增益）。(a) ABC-Sim：SuGA 在冲突骨干上挽回 51%–95% 的专家差距，在 XR-1 上反超至 70.8%；(b) RoboTwin 2.0：仅靠联合控制器即在 $\pi_{0.5}$ 和 XR-1 上分别提升 +3.2/+8.4 与 +9.2/+12.8；(c) 物理 ABC-Real：$\pi_{0.5}$ 上 +35.0 SR，XR-1 上超过 ST +10.0。

### ABC-Sim：冲突恢复（Q1）

五个双臂技能（Bottles、Sweep、Turn mug、Plates、Hang mug），每任务 100 个固定种子世界，报告严格成功率：

| 骨干 | 方法 | Btl. | Swp. | Turn | Plt. | Hang | 平均 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $\pi_{0.5}$ | ST | 88 | 52 | 34 | 76 | 31 | 56.2 |
| $\pi_{0.5}$ | MT | 76 | 2 | 36 | 41 | 30 | 37.0 |
| $\pi_{0.5}$ | MT+SuGA | **91** | **4** | **53** | **52** | **34** | **46.8** |
| $\pi_{0.5}^{\dagger}$ | ST | 86 | 55 | 50 | 83 | 40 | 62.8 |
| $\pi_{0.5}^{\dagger}$ | MT | **91** | 2 | 54 | 57 | **41** | 49.0 |
| $\pi_{0.5}^{\dagger}$ | MT+SuGA | 90 | **35** | **64** | **69** | 32 | **58.0** |
| ABC-DiT$^{\dagger}$ | MT | 80 | 0 | 50 | 65 | **40** | 47.0 |
| ABC-DiT$^{\dagger}$ | MT+SuGA | **90** | **20** | **55** | **70** | 38 | **54.6** |
| XR-1$^{\dagger}$ | ST | 96 | 80 | 38 | 80 | 42 | 67.2 |
| XR-1$^{\dagger}$ | MT | 94 | 70 | 48 | **84** | **46** | 68.4 |
| XR-1$^{\dagger}$ | MT+SuGA | **96** | **76** | **68** | 72 | 42 | **70.8** |

（$^{\dagger}$ 表示启用 RTC；加粗为该骨干下最优。）

结果分两类：在冲突骨干上，MT 相对 ST 最多掉 19.2 分，SuGA 恢复 51%–95% 的差距——$\pi_{0.5}$ 上从 37.0% 回到 46.8% 并在五个技能中的三个超过 ST；$\pi_{0.5}^{\dagger}$ 上把坍缩的 Sweep 从 2% 救回 35%；ABC-DiT 上恢复 95%，Sweep 从 0% 升到 20%（甚至高于 ST 的 15%）。在低冲突的 5B 宽先验 XR-1 上，MT 本已略胜 ST（68.4% vs 67.2%），SuGA 仍把平均推到 70.8%，Turn mug 单项比专用 ST 高出 30 个点（38% → 68%）。

### 消融：为什么必须“联合”且“模块化”（Q2）

**前向消融**（固定后向手术，比较控制器）：基线采样 Off 仅 36.8%；只调共享噪声边缘的 Flow only 为 37.0%——正好印证“共享噪声边际会抵消反向偏好”的诊断；只调任务的 Task only 达 45.6%；而 Task–flow joint 在 RTC 下比 Task only 再提 7.2 分（50.8% → 58.0%），Sweep 从 18% 升到 35%。

**后向消融**（固定联合控制器）：纯共享主干 40.8%；不挂门控的 LoRA 仅 41.2%——冲突梯度仍在污染 $W_m$；单一 Global 门控 44.4%；在线模块化门控达到 46.8%，比无门控高 6.0 分。静态模块子集（VLM 40.4%、VLM+Expert 41.2%）也不够，因为冲突会随训练在模块间漂移。

一句话总结消融结论：前向调度与后向手术解决的是两个不同的失效模式，缺一不可。

### RoboTwin 2.0：零参数兑现协同（Q3）

换成 Aloha-AgileX 本体加高度重视觉随机化，五个任务各 50 条干净 + 500 条随机化演示。诊断显示所有共享模块冲突率低于 20%（$\pi_{0.5}$ 的 Flow expert 冲突 0%，XR-1 全模块 $\le 3\%$），于是 MT+SuGA 只开前向控制器、**不加任何 LoRA 参数**：

| 骨干 | 方法 | 干净 SR | 随机化 SR |
| --- | --- | --- | --- |
| $\pi_{0.5}$ | ST | 44.8 | 35.0 |
| $\pi_{0.5}$ | MT | 51.2 | 42.6 |
| $\pi_{0.5}$ | MT+SuGA | **54.4** | **51.0** |
| XR-1 | ST | 62.8 | 47.0 |
| XR-1 | MT | 64.0 | 53.0 |
| XR-1 | MT+SuGA | **73.2** | **65.8** |

在相同模型容量下，SuGA 在五个任务中的四个上提升随机化成功率：$\pi_{0.5}$ 上相对 MT +3.2/+8.4，XR-1 上 +9.2/+12.8（相对 ST +10.4/+18.8），PCB 任务随机化成功率 +28 分、TS +22 分，甚至超过 50 任务的 MT-All 父模型。这回答了“梯度协同且数据欠拟合视觉变化”的场景：此时瓶颈在采样分布，而非参数隔离。

### ABC-Real：物理双臂部署（Q4）

在 I2RT YAM-Ultra 工作站上评估三个物理技能：Lego 颜色分拣（4528 条演示）、空中插笔（800 条）、拧瓶盖（299 条），每任务 20 次匹配真机试验，同时报告严格成功率（SR）和分阶段进度（Prog.）。尽管三个任务演示量相差 15 倍，所有方法都从均匀任务先验出发。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SuGA-Surgical-Gradient-Alignment-for-Multi-Task-Robot-Learning/figs/figure4_abc_real_tasks.png)

> 图解：ABC-Real 三个物理任务与闭环 rollout 对比。上排是众包采集的 ABC-130K 训练工作站（光照、机位各异），下排是标准化白色围箱内的 YAM-Ultra 闭环 rollout：(a) Lego 分拣 4/4 完成，(b) 空中双笔对插 3/3 进度点，(c) 拧瓶盖 3/3 进度点。训练-评估之间的跨站点光学与接触差距正是物理域冲突的来源。

物理结果（SR%，括号内为进度分）：

| 骨干 | 方法 | Lego | Pens | Caps | 平均 |
| --- | --- | --- | --- | --- | --- |
| $\pi_{0.5}^{\dagger}$ | ST | 80 (95) | 20 (35) | 95 (97) | 65.0 (75.7) |
| $\pi_{0.5}^{\dagger}$ | MT | 60 (86) | 0 (8) | 0 (26) | 20.0 (40.0) |
| $\pi_{0.5}^{\dagger}$ | MT+SuGA | **85 (92)** | **30 (44)** | **50 (67)** | **55.0 (67.7)** |
| XR-1$^{\dagger}$ | ST | 90 (98) | 0 (25) | 80 (85) | 56.7 (69.3) |
| XR-1$^{\dagger}$ | MT | 80 (95) | **15** (33) | 70 (73) | 55.0 (67.0) |
| XR-1$^{\dagger}$ | MT+SuGA | **95 (99)** | **15 (37)** | **90 (93)** | **66.7 (76.3)** |

$\pi_{0.5}$ 上 MT 坍缩到 20.0%（Lego 颜色语义混淆、Pens 连初始抓取都失败、Caps 拧转停滞），SuGA 恢复到 55.0%（+35.0 分，挽回 78% 差距）。更有说服力的是 XR-1：5B 宽先验在仿真里几乎无冲突，物理域差距却触发 Vision 58%、DiT 46%、VLM Language 37% 的广泛冲突，MT 在 Lego 和 Caps 上各掉 10 分、整体跌回 ST 之下；SuGA 保留 Pens 的迁移收益并逆转两处回退，以 66.7% 在全部三个物理任务上超过专用专家。

### 诊断驱动的三种格局与效率（Q5）

SuGA 的探针不仅治病，还能“分诊”。按模块对齐诊断，多任务后训练被分为三种格局，各有最小手术处方：

1. **域内协同**（RoboTwin 2.0）：模块全协同、单任务数据欠拟合视觉变化 → 只开前向控制器，零新增参数提升 +8.4/+12.8。
2. **域内宽先验**（ABC-Sim 上的 ABC-DiT、XR-1）：冲突局域化或微弱 → 只给被标记的模块挂 LoRA。ABC-DiT 上仅 Vision+Cond. 的 $+0.15\%$ 激活参数（比全模块方案少 $8.0\times$）就恢复 93% 的专家差距；XR-1 上控制器单独即可贴近 MT，全模块适配再冲到 70.8%。
3. **自然任务冲突 + 先验域差**（$\pi_{0.5}$ 及全部物理任务）：多模块冲突 37%–58% 且被全局掩盖 → 完整前向+后向 SuGA（$+1.0\%$–$4.2\%$ 激活参数）。

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SuGA-Surgical-Gradient-Alignment-for-Multi-Task-Robot-Learning/figs/figure7_cross_benchmark_conflict.png)

> 图解：跨骨干、跨基准的模块冲突诊断。横条为最差目标跨任务余弦对齐的 10–90% 范围与中位数，标注冲突率（>20% 触发手术）。ABC-DiT 冲突局域在 Vision/Conditioning（45%–50%），RoboTwin 2.0 全模块低于阈值（诊断“Shared”），物理 ABC-Real 上即便全局中位数仍为正，Vision（58%）等模块已严重冲突——直观展示全局指标如何掩盖局部干扰。

开销方面：探针（$K=2000$，$B=8$ 桶，视觉前缀缓存跨桶复用）只占墙钟时间的 0.9%–1.0%（$\pi_{0.5}$/ABC-DiT）和 5.4%–5.8%（XR-1，需解码视频）；单一合并检查点比 5 个 ST 专家小 4.11×–5.00×；部署零延迟开销。

## 附录精选：推导与动态细节

**一阶对齐的理论依据。** 对验证损失做 Taylor 展开，一阶项即 $-\eta \lVert g^{\mathrm{val}}_j\rVert_2 A_{j,i,b}$，因此在课程分布 $q$ 下最大化 $G_j(q)$ 等价于最大化任务 $j$ 的预测单步验证下降。探针本身也做了方差缩减：验证批次在分位空间分层采样 $t_n = F_0^{-1}(u_n)$ 并固定留出片段与噪声实现，隔离真实表征变化与采样噪声。

**控制器求解与回退。** 凸对偶目标 $D(\mu)$ 的 Hessian 为 $\frac{1}{\tau}\operatorname{Cov}_{q_\mu}(A) \succeq 0$，用 L-BFGS-B 热启动求解；只有原始可行性与互补松弛条件同时满足才接受 $q^\star$，否则自动回退到 $q_0$ 直到下一次探针——工程上保证了课程永远不会“失控”。

**课程与门控的自调节。** 在冲突的 $\pi_{0.5}^{\dagger}$ 上，$D_{\mathrm{KL}}(q^\star \Vert q_0)$ 在训练中段的表征重组期上升、收敛前回落，视觉门控均值 $\bar{\alpha}_{\mathrm{vis}} = 0.73$ 持续抑制感知漂移；在低冲突的 XR-1 上，$D_{\mathrm{KL}} \le 0.005$，四个模块中三个门控保持 1.00——机制会自己判断“何时该动刀、何时该静养”。

![Figure 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SuGA-Surgical-Gradient-Alignment-for-Multi-Task-Robot-Learning/figs/figure8_flow_time_schedule.png)

> 图解：ABC-Sim（$\pi_{0.5}$，10k 与 20k 步）上联合调度优于边缘控制的机制。左：单元效用 $\phi_{\mu^\star}(i,b)$ 在两个时间点都呈现反向符号——Bottles、Sweep 偏好低噪声桶 $b_1$–$b_3$，Turn mug、Hang mug 仅在高噪声 $b_6$–$b_8$ 是正效用供体；中：联合优化为每个任务解耦出各自的 $\pi^\star(t\mid i)$，而任务共享的 Flow only 边际（黑色虚线）抵消了相反偏好后坍缩回 $r_0(t)$；右：预测的验证增益从 Flow only 到 Task only 再到 Task–flow joint 提升 2.09×–2.38×，与 rollout 成功率走势一致。

## 总结与展望

- **诊断先行**：跨任务梯度迁移会随 flow 噪声水平翻转符号，且模块局部冲突（Language 30.5%）会被全局梯度内积掩盖为 0.0%——这两个事实解释了朴素多任务微调为何失败。
- **前向手术**：KL 正则的约束控制器联合优化任务概率与任务条件噪声分布 $q^\star(i,b)$，对偶化简为 $T$ 维闭式 Gibbs 倾斜，保证无任务退化。
- **后向手术**：在线任务×模块梯度门控保护共享主干，任务路由 LoRA 吸收任务残差；模块协同时可完全省略 LoRA，实现零新增参数。
- **跨格局验证**：三种骨干 × 仿真/物理基准，SuGA 恢复 51%–95% 的专家差距，物理成功率最高 +35.0 分，并在 XR-1 物理任务上全面超越单任务专家；推理零开销。
- **局限**：探针成本随任务数 $T$ 与桶数 $B$ 线性增长，几十个技能的大规模技能库需要低维随机投影或 bandit 式子集探针来近似单元对齐——这也是作者指出的下一步方向。

> 本文参考自 [SuGA: Surgical Gradient Alignment for Multi-Task Robot Learning](http://arxiv.org/abs/2612.06289v1)