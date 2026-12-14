# WarpGeo-VLA：预演未来视角，修正无人机精细飞行动作

让无人机听懂“向左绕过狗，再对准床上方的窗户”这类指令，难点不在于理解语义，而在于把指令精确映射到三维空间中的位移与转向。现有视觉-语言-动作模型（VLA）和世界动作模型（WAM）往往缺少显式的三维空间锚定，而几何基础模型（GFM）虽然懂空间，却缺少视觉-指令对齐的先验。这篇工作提出了 **WarpGeo-VLA**：先根据候选飞行动作把当前画面“投影预演”成未来视角，再借助共享几何骨干网络预测未来深度并修正动作。在室外精细飞行基准 UAV-Flow-Sim 上，它取得了 83.88% 的总体成功率（SR）和 82.34% 的平均成功率，相比此前 SOTA 方法 WorldVLN 分别提升 5.86 和 8.96 个百分点；在室内基准 IndoorUAV-VLA 上，SR 和 NDTW 也分别提升了 19.37 和 7.80 个百分点。

## 一、问题与挑战：为什么纯 VLA 和纯几何模型都飞不准？

语言引导的无人机导航可以分为两类：一类是沿着地标走长路线的“路线级导航”，另一类是要求精确控制位置、航向角以及与目标物空间关系的“精细飞行控制”。后者要求无人机准确地接近、掠过目标，或者完成特定的侧移与转向，对空间理解能力提出了极高要求。

目前主流的端到端策略大致有三条路线：

- **VLA 模型**：依托预训练的多模态大语言模型（MLLM）生成动作，语义理解强，但深度和三维几何关系往往隐式地藏在特征里，缺乏显式空间锚定。
- **世界动作模型（WAM）**：在生成动作的同时预测未来图像或隐状态，具备一定的预测先验，但深度与三维空间关系依然不够显式。
- **基于 GFM 的策略**：利用三维重建预训练的几何基础模型（如 DUSt3R、VGGT、DA3）获取显式空间信息，却缺少预训练的视觉-指令对齐能力，难以直接理解“从左侧绕过”这类任务意图。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Warp-Your-View-Rethink-Your-Action-Geometry-Predictive-VLA-for-Fine-Grained-UAV-Navigation/figures/teaser_square.png)

> 图解：三类策略范式的能力边界与 WarpGeo-VLA 的定位。VLA 和 WAM 擅长理解指令与生成动作，但空间几何表达是隐式的；基于 GFM 的策略具备显式空间感知，却缺少指令对齐先验。WarpGeo-VLA 将 VLA 的指令条件与当前几何估计、姿态引导的未来视角预测结合起来，用预测出的几何信息反过来修正无人机动作。

要把几何预测真正用于精细飞行，作者拆解出了两个关键挑战：

1. **几何预测如何与指令动作挂钩？** 同一场景下，“接近目标”“从指定一侧绕过”和“改变航向”对应完全不同的运动。场景几何只告诉你物体在哪，并不能决定该怎么飞。因此，必须用候选动作去引导几何预测，再用预测结果修正动作。
2. **无人机的大幅度视角变化让未来几何难预测。** 无人机一旦发生大位移或大角度转向，画面中的可见表面会剧烈移动，遮挡关系改变，还会露出原本看不见的区域。直接让网络“凭空想象”未来深度，必须同时脑补场景结构和视角变化，难度极大。

对于第二个挑战，一个自然的想法是：对于当前已经可见的表面，只要知道当前深度和候选相机运动，就能通过投影算出它们在未来视角下的位置。作者把这种“先按候选动作重投影，再预测未来几何并修正动作”的思路做成了完整闭环，下面我们来看具体实现。

## 二、方法详解：WarpGeo-VLA 如何“先预演，再修正”？

我们可以把 WarpGeo-VLA 想象成一位经验丰富的无人机飞手：在真正推杆之前，先根据当前的画面和障碍物距离，在脑海里模拟一下“如果我往前飞五米再左转，接下来会看到什么画面”，然后对照这个预演画面微调操作杆。

在形式化定义上，策略在每个时刻 $t$ 接收 RGB 图像 $I_t$、语言指令 $\ell$ 以及状态上下文 $s_t$，预测一个长度为 $H$ 的动作块（action chunk）$a_t=(a_{t,1},\ldots,a_{t,H})$。其中每个动作 $a_{t,k}=(\Delta x_k,\Delta y_k,\Delta z_k,\Delta\psi_k)\in\mathbb{R}^4$ 表示三维平移分量和偏航角（yaw）变化。

整个框架由四个部分组成：

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Warp-Your-View-Rethink-Your-Action-Geometry-Predictive-VLA-for-Fine-Grained-UAV-Navigation/figures/architecture_token_flow.png)

> 图解：WarpGeo-VLA 的整体架构与 Token 流向。(a) VLA 分支根据图像、指令和位姿生成候选动作块与动作 Token；(b) 当前几何分支用共享的 DA3 骨干网络估计当前深度；(c) 根据候选动作对应的相机位姿，将当前 RGB 图像重投影（Warping）成候选未来视角；(d) 未来分支将 Warped 图像（附带空洞掩码）与传递过来的动作 Token 一起送入同一个 DA3 骨干网络，联合预测未来深度并解码出修正后的动作块。

### 2.1 指令条件动作提议（Action Proposal）

几何骨干网络本身不理解指令，因此需要 VLA 分支先提供任务上下文。

作者使用预训练的 MLLM（Qwen3.5-2B）连接导航指令与当前场景。状态 $s_t\in\mathbb{R}^4$ 记录相对于初始机体系的累计平移和偏航角，经过位姿编码器 $E_{\mathrm{pose}}$ 变成嵌入向量，插在指令 Token 之后。同时，作者拼接了 $H$ 个可学习的动作查询 Token $Q_{\mathrm{act}}$，让动作块中的每一步都有对应的指令条件表示：

$$
\begin{aligned}
H_t^{\mathrm{act}} &= f_{\theta}^{\mathrm{MLLM}}\left(I_t, \ell, E_{\mathrm{pose}}(s_t), Q_{\mathrm{act}}\right), \\
a_t^p &= h_p\left(H_t^{\mathrm{act}}\right)
\end{aligned}
$$

这里 $a_t^p$ 是候选动作块，由专家动作监督训练；而 $H_t^{\mathrm{act}}$ 则会被传递到后面的未来几何分支，充当“任务意图”的载体。

### 2.2 当前几何估计（Current Geometry）

要把当前图像投影到候选视角，首先得知道画面里每个像素对应的三维位置。

当前几何流使用预训练的几何骨干网络 DA3-Giant 和深度头，估计当前深度图 $\hat{D}_t = f_c(I_t)$。对于齐次像素坐标 $\bar{u}=(u_x,u_y,1)^\top$ 和相机内参 $K$，反投影到三维空间的坐标为：

$$
X_t(u) = \hat{D}_t(u) K^{-1} \bar{u}
$$

结合原始的 RGB 颜色值，这些三维点构成了一朵彩色的点云，为下一步的视角重投影提供素材。

### 2.3 动作条件视角 Warping（View Warping）

有了当前点云和候选动作，就可以预演“如果执行 $a_t^p$，无人机在预测时域末端会看到什么”。

候选动作块定义了从当前视角到预测时域末端视角的刚体变换 $T_{t+H\leftarrow t}(a_t^p)=(R_t,t_t)\in\mathrm{SE}(3)$。源像素 $u$ 在候选新视角下的投影位置为：

$$
u'(u) = \pi\left(K\left(R_t X_t(u) + t_t\right)\right)
$$

其中 $\pi([x,y,z]^\top)=(x/z,y/z)$ 表示透视投影。

在具体实现上，作者采用双线性前向泼溅（bilinear forward-splatting）：每个投影后的源点按照双线性权重 $w(v,u'(u))$ 贡献给目标视角的四个邻近像素，并用最小投影深度判断遮挡可见性。Warped 图像的像素值聚合为：

$$
\tilde{I}_{t+H}(v) = \frac{\sum_u m_t(v,u)\, w(v,u'(u))\, I_t(u)}{\max\left(\sum_u m_t(v,u)\, w(v,u'(u)),\, \varepsilon\right)}
$$

其中 $m_t(v,u)$ 编码了源像素的有效性与可见性；没有接收到有效投影的目标像素（即视角转动后新露出的区域）RGB 置零，形成“空洞”。

**这个设计中最精妙的是梯度路由（Gradient Routing）。** 由于 Warping 是可微的图像重投影，如果让未来深度的 Loss 顺着 RGB 投影直接回传到深度 $\hat{D}_t$ 和候选动作 $a_t^p$，网络很容易为了凑出正确的投影画面而扭曲深度或动作。因此，作者在两个输入端都加了停止梯度算子 $\operatorname{sg}$：

$$
\tilde{I}_{t+H} = \mathcal{W}\left(I_t,\, \operatorname{sg}(\hat{D}_t),\, T_{t+H\leftarrow t}(\operatorname{sg}(a_t^p))\right)
$$

与此同时，未来深度和未来动作的监督信号依然会通过传递过来的动作 Token $H_t^{\mathrm{act}}$ 回传给 MLLM。这样一来，既避免了重投影误差干扰当前深度和候选动作的学习，又能让未来几何的监督反过来优化 VLA 生成候选动作的能力，训练更加稳定。

### 2.4 未来几何与动作修正（Future Refinement）

重投影生成的候选视图难免会有误差和空洞，不能直接当真。作者让当前流和未来流共享同一个 DA3 骨干网络，让未来分支学会处理这些不完美的预演画面。

对于重投影留下的空洞区域，作者引入二值掩码 $M_{\mathrm{hole}}$（未覆盖像素为 1，已覆盖为 0），经掩码编码器生成嵌入并加到 RGB Patch 特征上，再把 VLA 传来的动作 Token 拼接在后面：

$$
\begin{aligned}
h_i &= E_{\mathrm{RGB}}(\tilde{I}_{t+H})_i + E_{\mathrm{mask}}(\operatorname{sg}(M_{\mathrm{hole}}))_i, \\
Z_t &= \left[(h_i)_{i=1}^{N},\, H_t^{\mathrm{act}}\right]
\end{aligned}
$$

这样骨干网络既知道“哪里是投影证据缺失的区域”，又保留了任务上下文。经过共享骨干网络处理后，分别用深度头和动作头解码出未来深度和修正后的最终动作：

$$
\hat{D}_{t+H} = h_D\left(F_{t+H}^{\mathrm{future}}\right), \qquad a_t = h_a\left(\bar{H}_t^{\mathrm{act}}\right)
$$

### 2.5 联合训练与推理

训练时，候选动作 $a_t^p$ 和修正动作 $a_t$ 都受专家动作 $a_t^*$ 监督，使用四维动作分量的 L1 Loss；当前深度和未来深度则受对应的真值深度监督，Loss 为有效像素上 L1、对数深度和深度梯度的等权之和 $\mathcal{D}$。四项 Loss 等权相加：

$$
\mathcal{L} = \mathcal{L}_p + \mathcal{L}_f + \mathcal{L}_c + \mathcal{L}_d
$$

其中 $\mathcal{L}_p=\rho(a_t^p,a_t^*)$，$\mathcal{L}_f=\rho(a_t,a_t^*)$，$\mathcal{L}_c=\mathcal{D}(\hat{D}_t,D_t^*;V_t)$，$\mathcal{L}_d=\mathcal{D}(\hat{D}_{t+H},D_{t+H}^*;V_{t+H})$。

推理时，策略按“估计当前深度 $\rightarrow$ 生成候选动作 $\rightarrow$ 构建 Warped 视图 $\rightarrow$ 解码 $H$ 个修正动作”的流程运行，无人机执行动作块后获取新图像并重新规划。

解决了“怎么把几何预测和指令动作结合”的问题后，下一个关键问题是：这套机制在真实的室内外飞行任务中，到底能带来多少提升？

## 三、实验验证：室外机动与室内组合导航全面领先

### 3.1 实验设置

作者在室外和室内两个精细控制基准上进行了评测：

- **UAV-Flow-Sim**：评测语言条件下的室外飞行动作（如接近、环绕、掠过、降落等）。
- **IndoorUAV-VLA**：评测室内场景下的组合指令跟随，包含 Easy、Medium、Hard 三个难度划分。

评价指标包括成功率（SR）和归一化动态时间规整（NDTW，数值越高表示轨迹与专家参考越接近）。实现细节上，MLLM 分支以 Qwen3.5-2B 初始化，共享几何骨干为 DA3-Giant，动作块长度 $H=5$，并按累计五步位姿进行 Warping。在 UAV-Flow-Sim 上训练 15 个 epoch，在 IndoorUAV-VLA 上训练 5 个 epoch，有效 batch size 为 24。MLLM 和 DA3 均通过 LoRA 微调（学习率分别为 $1\times10^{-5}$ 和 $5\times10^{-5}$），DPT 深度头保持冻结，位姿编码器与动作头学习率为 $5\times10^{-4}$。

### 3.2 室外精细飞行：UAV-Flow-Sim 结果

| 模型 | Approach | Retreat | Pass | Land | Turn | Move | Shift | Rotate | Surround | A/D | Overall | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seq2Seq-UAV | 0.00 | 0.00 | 2.50 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.37 | 0.25 |
| CMA-UAV | 0.00 | 91.67 | 25.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 7.69 | 11.67 |
| Travel-UAV | 42.86 | 100.00 | 32.50 | 40.74 | 6.67 | 6.67 | 75.51 | 40.00 | 100.00 | 78.95 | 50.18 | 52.39 |
| OpenVLA-UAV | 47.62 | 100.00 | 55.00 | 40.74 | 73.33 | 60.00 | 85.71 | 6.67 | 100.00 | 84.21 | 61.17 | 65.33 |
| $\pi_0$-UAV | 71.43 | 100.00 | 62.50 | 72.22 | 80.00 | 80.00 | 40.82 | 60.00 | 75.00 | 15.79 | 62.64 | 65.78 |
| WorldVLN | 95.24 | 91.67 | 40.00 | 98.15 | 53.33 | 100.00 | 85.71 | 33.33 | 41.67 | 94.74 | 78.02 | 73.38 |
| **WarpGeo-VLA** | 85.71 | 100.00 | **75.00** | 83.33 | 60.00 | 53.33 | **97.96** | **73.33** | **100.00** | **94.74** | **83.88** | **82.34** |

> 表 1：UAV-Flow-Sim 上的各类动作成功率（SR，%）对比，加粗为最优结果。WarpGeo-VLA 在 Overall 和 Mean 上均取得最佳成绩。

从表中可以看到，WarpGeo-VLA 相比 WorldVLN，在整体 SR 和平均 SR 上分别高出 5.86 和 8.96 个百分点。提升最夸张的是需要精确维持目标空间关系的动作：**Surround（环绕）提升了 58.33 个百分点，Pass（掠过）提升了 35.00 个百分点**，同时在 Shift 和 Rotate 上也明显领先。不过在 Move 和 Turn 等相对基础的动作上，WorldVLN 和 $\pi_0$-UAV 仍有各自的优势。

### 3.3 室内组合导航：IndoorUAV-VLA 结果

| 模型 | Easy SR↑ | Easy NDTW↑ | Medium SR↑ | Medium NDTW↑ | Hard SR↑ | Hard NDTW↑ | Average SR↑ | Average NDTW↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-4o | 30.30 | 12.30 | 4.00 | 6.57 | 1.96 | 4.84 | 11.69 | 9.20 |
| Seq2Seq | 1.60 | 2.63 | 1.20 | 2.74 | 1.03 | 3.03 | 1.33 | 2.74 |
| CMA | 1.28 | 1.75 | 0.75 | 1.94 | 1.03 | 2.01 | 0.99 | 1.88 |
| OpenVLA | 22.52 | 2.89 | 1.19 | 1.12 | 0.00 | 0.12 | 7.81 | 2.42 |
| $\pi_0$-FAST | 18.09 | 8.83 | 5.26 | 2.93 | 1.14 | 2.68 | 8.62 | 4.71 |
| NaVid | 25.31 | 13.10 | 18.21 | 3.21 | 2.31 | 1.72 | 15.82 | 5.28 |
| $\pi_0$ | 46.58 | 14.52 | 21.64 | 7.64 | 7.55 | 4.27 | 27.16 | 9.44 |
| WorldVLN | 49.43 | 13.04 | 37.72 | 14.52 | **41.19** | 12.80 | 41.76 | 13.48 |
| **WarpGeo-VLA** | **77.90** | **26.97** | **57.08** | **21.05** | 39.40 | **15.22** | **61.13** | **21.28** |

> 表 2：IndoorUAV-VLA 上的 SR 与 NDTW（%）对比，平均列为全测试集结果。

在室内组合指令任务上，WarpGeo-VLA 的平均 SR 达到 61.13%，NDTW 达到 21.28%，相比 WorldVLN 分别提升 19.37 和 7.80 个百分点。Easy 和 Medium 难度的提升尤为显著，且三个难度的 NDTW 全部最高，说明无人机不仅更容易飞到目标位姿，飞行路径也更贴合参考轨迹。值得注意的是，在 Hard 难度上，WarpGeo-VLA 的 SR（39.40%）略低于 WorldVLN（41.19%），这也是作者在讨论部分坦诚指出的待改进点。

数字上的领先具体对应怎样的飞行行为？接下来我们通过轨迹对比、消融实验和深度预测图来拆解每个模块的贡献。

### 3.4 消融实验：为什么“只看当前几何”不够？

作者对比了完整模型与三个变体：纯 VLA（w/o geometry）、VLA + 当前几何（w/o warp-based future prediction，即只做当前深度预测和动作修正，不做未来视角预测），以及适配到无人机任务的几何基线 UAV-GAM。

| 配置 | UAV-Flow-Sim SR↑ | IndoorUAV-VLA SR↑ | IndoorUAV-VLA NDTW↑ |
| :--- | ---: | ---: | ---: |
| UAV-GAM (adapted) | 67.40 | 55.66 | 19.63 |
| w/o geometry（纯 VLA） | 79.49 | 58.38 | 20.58 |
| w/o warp-based future（VLA + Current） | 79.12 | 60.72 | 21.00 |
| **WarpGeo-VLA (full)** | **83.88** | **61.13** | **21.28** |

> 表 3：消融实验结果。完整模型在两个基准上均优于纯 VLA 和仅使用当前几何的变体。

这里有两个很有意思的现象：

1. **只加当前几何，在室外几乎没用。** 在 UAV-Flow-Sim 上，VLA + Current 的 SR（79.12%）甚至比纯 VLA（79.49%）还略低一点；而在室内从 58.38% 提升到 60.72%。这说明静态的当前深度并不足以解决大幅度的视角变化问题，真正的收益来自**基于候选动作的 Warping 与未来几何预测**——加入未来预测后，室外 SR 跃升至 83.88%，室内达到 61.13%。
2. **VLA 的指令-动作先验不可替代。** 直接用几何骨干学习指令与动作对齐的 UAV-GAM，在两个基准上分别只有 67.40% 和 55.66%，比完整模型低了 16.48 和 5.47 个百分点。这说明在有限的无人机演示数据下，先由 VLA 提供任务条件动作表示，再进行几何推理是更合理的分工。

### 3.5 轨迹与深度预测可视化

先看与外部 SOTA 方法 WorldVLN 的轨迹对比：

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Warp-Your-View-Rethink-Your-Action-Geometry-Predictive-VLA-for-Fine-Grained-UAV-Navigation/figures/worldvln_trajectories_readable.png)

> 图解：与 WorldVLN 的轨迹对比（虚线为专家真值 GT）。左侧室外任务要求以 4.5 米半径绕人（五角星）顺时针飞行，WorldVLN 越飞越近、偏离了指定半径，而 WarpGeo-VLA 稳定保持了要求的距离。右侧室内任务要求前进后左转，WorldVLN 只转了部分角度便朝墙面平移，WarpGeo-VLA 则完整完成了左转，朝向沙发和橱柜。

为什么 WorldVLN 会在室内把“左转”做成“撞墙”？作者分析，视频预测类策略容易把“视角旋转”和“平移运动”混淆。而显式的位姿条件 Warping 能够清晰地区分相机转动与平移对画面产生的不同几何影响。

再看消融配置下的行为差异：

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Warp-Your-View-Rethink-Your-Action-Geometry-Predictive-VLA-for-Fine-Grained-UAV-Navigation/figures/ablation_trajectories_readable.png)

> 图解：不同策略配置下的轨迹对比（虚线为 GT，左图红点为狗）。在左侧室外“从左侧绕过狗”任务中，纯 VLA 和 UAV-GAM 从右侧穿过，VLA + Current 从上方越过，只有完整模型做出了更大的侧向调整，从指令要求的左侧通过。在右侧室内任务中，纯 VLA 和 VLA + Current 飞出了可渲染区域（黑色部分），UAV-GAM 虽进入房间但未完成侧移对准窗户，完整模型则完成了整套动作。

最后是未来深度预测的定性对比，它直观展示了 Warping 机制对几何预演的帮助：

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Warp-Your-View-Rethink-Your-Action-Geometry-Predictive-VLA-for-Fine-Grained-UAV-Navigation/figures/depth_comparison_readable.png)

> 图解：两个基准上的未来深度预测对比。从左到右依次为当前 RGB（叠加专家运动箭头）、UAV-GAM 预测的未来深度、本文 Warping 方法预测的未来深度、GT 深度。左侧室外降落任务中，UAV-GAM 扭曲了雕塑轮廓并低估了运动幅度，而本文方法更贴近 GT 的左向运动与深度结构。右侧室内 doorway 任务中，UAV-GAM 画面模糊且几乎没预测出左移，本文方法则保留了门框结构并准确捕捉了左移视角变化。

### 3.6 训练收敛、执行步长与计算开销

除了精度更高，几何预测还让模型学得更快：

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Warp-Your-View-Rethink-Your-Action-Geometry-Predictive-VLA-for-Fine-Grained-UAV-Navigation/figures/sr_convergence.png)

> 图解：UAV-Flow-Sim 上的训练收敛曲线，横轴为训练 epoch，纵轴为五步执行下的总体 SR（%），星号标记各策略的最高 SR。在第 5 个 epoch 时，WarpGeo-VLA 已达到 79.1%，远高于纯 VLA（62.6%）和 VLA + Current（64.1%）；到第 10 个 epoch 时达到 83.9%，全程稳定领先。

在执行层面，动作块长度与 Warping 使用的累计五步位姿高度匹配。作者对比了一步执行与五步执行的效果（室内数据取自 9,358 个测试任务中两次部分评测共同完成的 795 个任务）：

| 基准 | 任务数 $N$ | 1-step SR↑ | 1-step NDTW↑ | 5-step SR↑ | 5-step NDTW↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| UAV-Flow-Sim | 273 | 77.29 | -- | **83.88** | -- |
| IndoorUAV-VLA | 795 | 15.85 | 13.68 | **57.48** | **21.57** |

> 表 4：执行时域对性能的影响。完整执行五步动作块能让实际飞行轨迹与用于几何修正的未来视角更好对齐，从而大幅提升成功率。

在计算开销方面，作者使用单张 GPU 运行 WarpGeo-VLA，并使用同型号的三张 GPU 运行 WorldVLN。WarpGeo-VLA 的峰值推理显存为 10.15 GiB，请求延迟为 158.94 ms；WorldVLN 三张卡合计显存为 41.39 GiB，请求延迟高达 55.95 s。按输出动作数摊薄后，两者的单动作延迟分别为 31.79 ms 和 3,496.88 ms。尽管比单次前向的 VLA 多出了两次几何骨干网络计算，但相比大参数的视频预测模型，它在显存和摊薄延迟上依然轻量得多。

## 四、局限与总结

当然，WarpGeo-VLA 并非没有短板。首先，额外的当前深度估计和未来几何预测带来了额外的推理成本，未来可以通过更轻量的几何骨干和特征复用来优化效率。其次，IndoorUAV-VLA 的 Hard 难度仍有提升空间，作者推测这与长期观测上下文有限有关——面对需要多段机动的组合任务，模型较难持续追踪任务进度并从错误中恢复。

回顾这篇工作，核心要点可以概括为以下几条：

- **问题定位**：VLA/WAM 缺少显式三维空间锚定，GFM 缺少指令对齐先验，两者结合是精细无人机导航的关键。
- **核心机制**：利用当前深度和 VLA 候选动作进行位姿条件 RGB Warping，先“预演”未来视角，再预测未来几何。
- **训练巧思**：通过梯度路由阻断重投影对深度和候选动作的直接干扰，同时让未来监督经动作 Token 回传优化 VLA。
- **架构设计**：当前流与未来流共享 DA3 骨干，结合空洞掩码感知特征，联合预测未来深度并修正动作块。
- **实验结论**：在 UAV-Flow-Sim（83.88% SR）和 IndoorUAV-VLA（61.13% SR）上超越 WorldVLN，消融实验证实了未来几何预测与动作修正缺一不可。

展望未来，引入更长的观测历史、持久化记忆以及显式的任务进度建模，有望让这种几何预测机制进一步驾驭更复杂的组合式无人机导航任务。

> 本文参考自 [Warp Your View, Rethink Your Action: Geometry-Predictive VLA for Fine-Grained UAV Navigation](http://arxiv.org/abs/2612.17206v1)