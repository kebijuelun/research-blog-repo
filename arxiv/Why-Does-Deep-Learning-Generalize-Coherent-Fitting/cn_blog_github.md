# Coherent Fitting：取消张力棘轮先学共享特征再记标签

深度学习最大的理论谜团之一是：同一套过参数化网络 + 普通 mini-batch SGD，能把 100% 随机标签背得滚瓜烂熟，却在真实数据上反而不受过拟合。这篇论文给出的答案是：训练过程中存在一个**棘轮（ratchet）机制**——SGD 先被“取消张力”（Cancellation Tension，$\tau_k$）锁在低容量的对称结构里学习共享特征，再逐级解锁更精细的表征，而记忆化永远排在最后；随机标签没有共享特征，棘轮空转，直接跳去死记硬背。整个理论在真实的有限步长 CE-SGD 设定下成立（不取无穷宽、连续时间或 SDE 极限），全部核心定理在 Lean 4 中零 `sorry` 机器验证。最硬的实验证据：干净标签下的有效容量（Cross-Hessian 稳定秩）比随机标签记忆化压缩**10.1 倍到 28.6 倍**，且在 8 倍宽度扩张下几乎不变（宽度比 0.96×–1.20×）。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Why-Does-Deep-Learning-Generalize-Coherent-Fitting/figures/fig1_overview.png)

> 图解：全文总览图。蓝色部分是参数空间的 Kronecker 分层结构与 $\tau_k$（本文第一、二章），绿色部分是数据空间的无标签 Laplacian 几何 $\mathcal{L}_U$（第四章），中间的桥梁是 Cross-Hessian $M$ 与离散全纯 $[T_{B_1}, T_{B_2}]$（第三章），红色部分则是被这个“架构–数据桥梁”驱动的 coherent fitting 机制（第五章）。左右两端各管一边，靠中间的算子耦合，这是全文最重要的结构直觉。

## 为什么这个问题难：五个被明确拒绝的理想化

以往解释泛化的理论，往往靠换掉真实设定来换取可解性：无穷宽 NTK 冻结特征、mean-field / $\mu$P 取渐近极限、连续时间梯度流抹去步长效应、平方损失替代交叉熵、或者用高斯输入等合成数据。这些框架各缺一块——要么解释不了随机标签记忆化，要么依赖宽度极限而非有限宽恒等式，要么丢掉了有限步长的次序效应，要么没有交叉熵特有的 margin 衰减。

这篇论文的方法论立场是反过来的：**不换设定，补结构**。作者明确拒绝了五个理想化假设：不取 $m \to \infty$、不取 $\eta \to 0$ 或 SDE 近似、不做 full-batch 假设、不用线性网络或平方损失替身、不用合成数据生成器。也就是说，理论直接建立在工程实践每天都在跑的有限步长 mini-batch 交叉熵 SGD（CE-SGD）、有限宽度 ReLU/tanh 网络上。

这个立场的含金量在于：作者证明了**去掉任何一个支柱，机制就崩**。随机标签让共享信号恒为零、平方损失没有指数级 margin 饱和、$\eta \to 0$ 让两条 $\tau_k$ 上界同时发散——这些是“sharp converse”（尖锐的逆向命题），下文会逐一展开。

## 第一步：参数空间自带分层——Kronecker 结构与取消张力

神经网络的参数空间 $\Theta$ 不是光滑流形，而是被冗余纤维切割的分层奇异空间。对任何网络函数 $f$，存在一整条“等函数纤维” $\mathcal{F}(f) = \{\theta \mid f_\theta \equiv f\}$：纤维上所有参数实现完全相同的输入输出映射。典型的结构是把一个神经元复制成 $k$ 份：第 $j$ 份取输出权重 $a_j v$、输入权重 $w$，只要 $\sum_j a_j = 1$，函数不变。所有这样的分配向量 $a$ 构成一个无界的“取消复制”仿射超平面 $\mathcal{A}_k$——注意 $a_j$ 可以取任意实数，比如 $(10, -9)$，正负大系数互相抵消，函数照样不变。

静态地看这只是退化的过参数化；但**有限步长 $\eta > 0$ 会打破这种对称**。作者定义了一个标量——取消张力：

$$
\tau_k(a) := \sum_{j=1}^k a_j^2 = \frac{1}{k} + \|a - a^{\mathrm{K}}\|_2^2
$$

其中 $a^{\mathrm{K}} = \frac{1}{k}\mathbf{1}_k$ 是对称等权复制点（Kronecker 点），$\tau_k$ 最小值为 $1/k$。它的几何意义：$\tau_k$ 度量神经元之间冗余单元在函数不变的前提下“互相抵消”的剧烈程度。$\tau_2(10, -9) = 181$，比 Kronecker 点的 $0.5$ 大 362 倍。

关键引理是 $\tau_k$ 直接控制曲率：在纤维上，入方向 Gauss–Newton 最大特征值满足

$$
\lambda_{\max}\bigl(H_W^{\mathrm{GN}}(\theta(a))\bigr) = \tau_k(a)\,\lambda_{\max}(H_w^{\mathrm{GN}})
$$

而有限步长训练必须满足线性稳定天花板的 $2/\eta$。把两者结合，就得到一个漂亮的**紧致化定理**：稳定性把原本无界的纤维压成一个以 $a^{\mathrm{K}}$ 为中心的闭欧氏球，

$$
\|a - a^{\mathrm{K}}\|_2^2 \le \frac{2}{\eta\lambda_w} - \frac{1}{k}
$$

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Why-Does-Deep-Learning-Generalize-Coherent-Fitting/figures/fig2_cc_parabola.png)

> 图解：$k=2$ 时沿等函数直线 $\mathcal{A}_2$ 的 $\tau_2(a) = a_1^2 + (1-a_1)^2$ 抛物线。横轴是分配不对称度，纵轴是张力的二次曲线。Kronecker 最小点 $a^{\mathrm{K}} = (1/2, 1/2)$ 在抛物线底部；有限步长稳定球像一条竖直的围栏，把 $(10, -9)$ 这类高张力“正负抵消”实现全部弹出可行域。连续梯度流（$\eta \to 0$）下围栏半径发散、管不住纤维——这正是“必须有限步长”的第一个证据。

还有个更有意思的结果：Kronecker 结构不是假设出来的，而是被**推导**出来的。作者证明了五条件等价：$\tau_k$ 取最小值 ⟺ 一步 SGD 后所有复制神经元权重相等 ⟺ 稳定性球收缩到的唯一幸存者 ⟺ 最小化梯度能量与全纯能量 ⟺ $a = a^{\mathrm{K}}$。换句话说，有限步长动力学自己选择了最对称的结构，不需要人为正则。

## 第二步：两座桥——Cross-Hessian 与离散全纯

参数空间备好了分层结构，但泛化是数据的事。模型和数据怎么连起来？作者造了两座桥。

### 桥一：Cross-Hessian $M$

参数 Hessian $H_\theta = \nabla_\theta^2 \ell$ 只活在参数空间里，管不了输入变化。训练中真正的问题是：输入从 $x$ 挪到 $x + \delta x$，参数梯度 $g_\theta$ 变多少？答案由**交叉 Hessian（Cross-Hessian）**$M = \nabla_x \nabla_\theta \ell$ 给出：$\delta g_\theta = M\,\delta x$。

在奇异的对称谷 $F_\pi$ 上，$G_\theta$ 降秩，经典 Schur 补失效。作者给出广义 Schur 补定理：联合块矩阵半正定当且仅当值域包含关系 $\mathrm{ran}(M) \subseteq \mathrm{ran}(G_\theta)$ 成立；一旦这个包含失败（核泄漏），无论输入曲率 $G_x$ 多大，联合矩阵必然出现严格负特征值。直观地说：**输入扰动产生的梯度变化，必须落在参数曲率能“接住”的方向上**。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Why-Does-Deep-Learning-Generalize-Coherent-Fitting/figures/fig_bridge_cross_hessian.png)

> 图解：Cross-Hessian 桥接的两个性质。(a) $M$ 把数据谷内的位移 $\delta x$ 映射进 $\mathrm{ran}(G_\theta)$（与零空间正交），因此稳定秩被限制在阶段维度 $p_s$ 以内；(b) 在 $2/\eta$ 稳定天花板下，$M$ 的主左奇异向量 $u_1(M)$ 与 $H_\theta$ 的主特征向量 $v_1(H_\theta)$ 锁死平行，而 $\sigma_1(M)$ 可以通过输入 Jacobian $J_x$ 继续增长——这正好对应“先贴轨、后折弯决策边界”的记忆化过程。

为什么 $u_1(M)$ 会锁定 $v_1(H_\theta)$？Gauss–Newton 分解两行说清楚：$H_\theta \approx J_\theta^\top H_z J_\theta$ 与 $M = J_\theta^\top H_z J_x$ 共享同一个左因子 $J_\theta^\top H_z^{1/2}$，所以主方向对齐是代数必然；但 $M$ 的右因子带着不被 $2/\eta$ 限制的 $J_x$。于是出现一个可检验的预测：参数曲率被钉死在 $2/\eta$ 之后，模型若还要拟合噪声标签，只能弯折输入空间决策边界、把 $J_x$ 顶上去。这给出“记忆化 = 折弯”的定量形式。

### 桥二：离散全纯（discrete holonomy）

连续梯度流里，batch 顺序会平均掉。但 $\eta > 0$ 时，先更新 $B_1$ 再更新 $B_2$ 与反过来的结果不同：$\theta_{12} \neq \theta_{21}$。作者写出**精确的两步交换子恒等式（无小量展开）**：

$$
T_{B_2}(T_{B_1}(\theta)) - T_{B_1}(T_{B_2}(\theta)) = \eta\bigl(\Delta g(B_2, \theta, T_{B_1}(\theta)) - \Delta g(B_1, \theta, T_{B_2}(\theta))\bigr)
$$

更深一层是 Helmholtz–Hodge 分解：有限步长 SGD 的两步映射**不可能**写成任何标量修正势的梯度下降，它被唯一地分解为保守的势下降部分与非保守的旋度（curl）部分，旋度正比于两个 batch Hessian 的交换子 $\frac{\eta}{2}[H_2, H_1]$。由 Stokes 定理，只要 $[H_2, H_1] \neq 0$，沿闭环路做功非零——梯度流理论里根本没有这个自由度。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Why-Does-Deep-Learning-Generalize-Coherent-Fitting/figures/fig_bridge_holonomy.png)

> 图解：离散全纯的几何图像。(a) 对同一锚点参数 $\theta$，先后施加 $B_1$、$B_2$ 与反向次序，终点留下非零残差缺口 $[T_{B_1}, T_{B_2}](\theta)$（$\eta > 0$ 时恒非零）；(b) 两步修正向量场 $F_{12}$ 分解为沿势面的下降分量 $-\nabla\tilde{\mathcal{L}}_{\mathrm{SymZero}}$ 与环绕的旋度分量 $\frac{\eta}{2}(H_2 g_1 - H_1 g_2)$——后者是 mini-batch 次序的“指纹”。

这条桥的真正作用是**在 EoS 之下继续压缩 $\tau_k$**。EoS 给出 $O(\eta^{-1})$ 的上界，但要求轨迹先撞到 $2/\eta$；实际 mini-batch 训练常常在 sub-EoS 区间运行。作者证明沿 CC 超平面，交换子能量以 $\eta^4 \tau_k^3 E_0$ 的三次方式放大（$E_0$ 是基础旋度能量），由有界位移立刻得到

$$
\tau_k(a) \le \left(\frac{C_{\max}}{\eta^4 E_0}\right)^{1/3} = O(\eta^{-4/3})
$$

只要 $E_0 > 0$，这条界在 sub-EoS 也生效。还有一个揭示性的三分法定理：一对 batch 即便梯度内积严格为正（stiffness 诊断会说它们“一致”），仍可能在横向坐标上产生严格非零交换子——单靠梯度对齐无法区分“对称共享特征”与“耦合部分共享干扰”，交换子可以。附带一提，权重衰减在此露出真容：$\lambda > 0$ 时交换子多出 $\lambda\eta^2(g_1 - g_2)$ 项，它保持共享特征不动、却严格打破解耦记忆分支的交换性——这正是 grokking 的代数机制。

## 第三步：数据侧——无标签的加权 Laplacian 与 Kron 约简

数据侧只需要两个温和的结构假设，类比概率论里“有限方差”的角色。设数据密度 $p(x) = e^{-U(x)}$，定义**加权数据 Laplacian（Witten/Fokker–Planck 型）**：

$$
(\mathcal{L}_U f)(x) := -\Delta_x f(x) + \langle \nabla_x U(x), \nabla_x f(x) \rangle
$$

它完全无标签、无模型先验。核心谱条件是：每个连通数据谷 $\mathcal{M}_c$ 内有正的 Poincaré 谱隙 $\lambda_1(\mathcal{M}_c) > 0$。在此之上得到 **Poincaré–Cross-Hessian 不等式**：

$$
\mathrm{Var}_{p_c}(g_\theta) \le \lambda_1(\mathcal{M}_c)^{-1}\,\mathbb{E}_{p_c}\!\left[\|M(x, \theta)\|_F^2\right]
$$

含义直观：**数据谷内梯度涨落被谱隙和 Cross-Hessian 范数双重压制**。叠加 mini-batch 平均的 $m^{-1/2}$，细尺度噪声梯度相对共享梯度获得 $(\lambda_{\mathrm{in}} m_s)^{-1/2}$ 量级的“双重抑制”。

多尺度层次则由 Kron 约简（图上的 Schur 补）编码：消去细尺度节点后，Dirichlet 能量正交分解为宏观谷变化加谷内涨落，没有交叉项。自然数据的标签如果与谷对齐（valley-aligned），归一化 Dirichlet 能量 $\widehat{\mathcal{E}}_U(Y)$ 在每个分辨率上都小；随机标签则能量爆炸。理论只引用谱隙这一个条件，不假设参数化密度族、坐标卡或标签。

## 主菜：两个耦合定律构成的棘轮

有了参数侧结构、两座桥、数据侧几何，就可以陈述全文的核心机制——**取消张力棘轮**，由两个相互耦合的定理组成。

**Law I（容量门控，定理 5-1）**：小的多余张力 $\Delta\tau_k = \tau_k - 1/k$ 把轨迹限制在阶段子空间 $F_{\pi_s}$ 的管状邻域内，并把有效容量——用稳定秩 $\mathrm{stableRank}(M) = \|M\|_F^2 / \|M\|_{\mathrm{op}}^2$ 度量——钉在阶段维度 $p_s$ 附近，**与宽度 $W$ 无关**。单步逃逸距离就是

$$
\mathrm{dist}(W^+, F_{\pi_s})^2 = \eta^2 \Delta\tau_k(a)\,\|g_{\bar{w}}\|_2^2
$$

作为对照，一旦进入记忆化，按样本的梯度矩阵 $V_{\mathrm{mem}}$ 满足 $\mathrm{rank} = n$、$\mathrm{stableRank} \ge \frac{2}{3}n$——秩爆炸。泛化与记忆化的差别被压缩成一个标量 $\Delta\tau_k$。

**Law II（动态松弛，定理 5-2）**：训练早期曲率大、旋度大，EoS 与离散全纯先把 $\tau_k$ 紧紧捏在 $1/k$ 附近（“pinch”）；粗阶段被双重抑制先解出来后，交叉熵的 logistic 饱和让 Fisher 因子 $p(1-p) \le e^{-\gamma_0}$ 衰减，两条 $\tau_k$ 上界分别被抬高 $e^{\gamma_0}$ 和 $e^{2\gamma_0/3}$ 倍——天花板一级一级松动（“release”），轨迹分裂进入下一阶段 $F_{\pi_s} \to F_{\pi_{s+1}}$，且不侵蚀已饱和的 margin。步长窗口的四分法（梯度流上界发散、EoS 给 $O(\eta^{-1})$、有界步长全纯给 $O(\eta^{-4/3})$、$\eta \ge \eta_{\mathrm{cat}}$ 触发弹射逃逸）说明为什么“足够大但不至于发散”的有限步长是 Goldilocks 区间。

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Why-Does-Deep-Learning-Generalize-Coherent-Fitting/figures/fig3_coherent_mechanism.png)

> 图解：$2 \times 2$ 概念图。上行是 Law II（动态松弛）——张力天花板（虚线）随 CE 饱和缺口逐级抬升，实际轨迹（实线）始终压在天花板之下；下行是 Law I（容量门控）——天花板的位置决定稳定秩上限。左列结构化数据：天花板带缺口 $T_0, T_1$，容量逐级解锁 $p_0 \to p_1 \to p_2 \ll n$；右列 100% 随机标签：没有谷对齐、没有饱和缺口，天花板停在原位，私有单元直接分裂，容量跳升到 $\Omega(n)$ 记忆化。

这个设计的聪明之处在于它**同时**回答了 Zhang et al. 谜题的两半：为什么真实数据先泛化（棘轮逐级解锁共享特征），为什么随机标签直接记（没有共享信号、$B_s \equiv 0$，$T_0$ 永远不出现）。逆向命题进一步钉死每个支柱：平方损失曲率恒定、没有指数饱和，粗到细的交接停摆；初始化若严格落在 $F_{\pi_s}$ 内则永远被困；Cross-Hessian 错位会推迟 margin 穿越；$\eta \to 0$ 时两条天花板同时消失，记忆化可以反超拟合（$T_{\mathrm{mem}} < T_{\mathrm{fit}}$）。

## 实验：十二组套件逐一验证

理论的正确性最终靠实验压舱。全部套件严格零权重衰减（$\lambda = 0$）、无动量、固定 $x \mapsto 2x-1$ 输入缩放（不用任何全局数据集统计量）、带确定性阴性对照（如同 batch 交换子必须严格为零 $S_0 = 0$，在 2172 次探针中全部成立）。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Why-Does-Deep-Learning-Generalize-Coherent-Fitting/figures/fig4_empirical.png)

> 图解：纤维标度律与动力学轨迹（Suite 1–4）。(a) 192 次运行在 $\tau_2 \in [0.5, 181]$ 跨 2.5 个数量级上，梯度范数比、GN 最大特征值比、Cross-Hessian 范数比对 $\tau_2$ 呈精确斜率 1 标度，ReLU 与 tanh 均成立；(b) 高斯初始化的普通 CNN 中，自发对齐的滤波器对 $\tau_2$ 被钳向 $0.50$ 附近，而未对齐与乱序对照停在 $0.93$–$1.02$；(c) 不同步长下 $\lambda_{\max}(H_\theta)$ 分层压在各自 $2/\eta$ 天花板下，而 $\sigma_1(M)$ 沿轨右滑 6.3–15.0 倍；(d) $|\langle v_1(H_\theta), u_1(M)\rangle|$ 从初始化的约 0.17 升到 0.55（CNN）/0.74（ViT），而随机方向基线是 $10^{-3}$ 量级——锁定成立。

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Why-Does-Deep-Learning-Generalize-Coherent-Fitting/figures/fig4b_regimes.png)

> 图解：跨架构全纯与多尺度 Laplacian 对比（Suite 4–5）。(a) 三种架构在 CIFAR-10 上的方向非交换度，同类样本对 $S_1$ 很小、跨类 $S_2$ 跳到接近 0.9；(b) 固定 Laplacian 下自然标签捆扎（绿）的 Dirichlet 能量在每一级分辨率都严格低于随机捆扎（红）；(c) 对应的 epoch-80 测试精度优势全线兑现，CIFAR-10 粗两类时 $0.819$ 对随机捆扎的 $0.503$。

![Figure 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Why-Does-Deep-Learning-Generalize-Coherent-Fitting/figures/fig_exp_bridge_deep.png)

> 图解：EoS Rayleigh 锁定与跨套件全纯分析。(a) $u_1(M)$ 方向的 Rayleigh 曲率贴着 $y = x$ 对角线追踪 $\lambda_{\max}(H_\theta)$，直到撞上 $2/\eta$ 墙；(b) CIFAR-10 五级超类阶梯上，步长归一化交换子满足 $S_0 = 0 \ll S_1 = 0.209 \ll S_2 = 7.924 > S_3 = 6.272$，随机标签 $S_4 = 1.612$——边界竞争而非原始输入距离主导旋度；(c) 四个数据集合并后 $S_2 > S_3 \gg S_1$ 一致成立；(d) SGDM（0.408）与 AdamW（0.497）相比纯 SGD（0.829）显著削弱 $S_2$ 全纯，说明优化器的隐式正则差异可以直接量化。

![Figure 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Why-Does-Deep-Learning-Generalize-Coherent-Fitting/figures/fig_two_law_converses.png)

> 图解：两定律棘轮与有限步长逆向验证（Suite 6–7，5 seeds）。(a) 记忆化前的双时间尺度窗口：干净与 15% 噪声标签的测试精度随样本量上升（$0.360 \to 0.496$），噪声子集保持未记忆（$0.065$–$0.079$），100% 随机标签停在随机水平（$0.106$）；(b) CIFAR-100 宽度扫描：top-10 对齐 $\tau_2$ 随宽度单调收缩向 $1/2$（ReLU $0.763 \to 0.608$，tanh $0.653 \to 0.592$），对照组停在约 1.01；(c) 步长逆向命题：近梯度流的 $\eta = 0.005$ 让 $\tau_2 = 0.858$ 松弛不足、$C=100$ 精度卡在 $0.032$；近 EoS 的有限步长把 $\tau_2$ 钳到 $0.647$ 并抬高三级精度（$C=2 > 20 > 100$）。

![Figure 10](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Why-Does-Deep-Learning-Generalize-Coherent-Fitting/figures/fig_exp_extensions.png)

> 图解：批量全纯律、无偏容量分离与全数据大模型桥（Suite 8–12）。(a) 单样本与 mini-batch 交换子对比：零均值类内与随机批次随批量增大抵消 5–13 倍，而纯跨类配对收敛到不消失的 $O(1)$ 地板；(b) 去掉 Krylov 秩截断后用无偏 Hutchinson 估计，干净拟合相对随机标签记忆化的容量分离从被压缩的 $[2.4, 4.1]$ 放大到 $10.1\times$–$28.6\times$（如 ReLU CNN $W=256$：干净 5.56 对随机 57.42）；(c) 全量 CIFAR-10 上 PlainCNN6_tanh 在 $\eta \in [0.005, 0.12]$ 干净滑行（精度 $0.714 \to 0.796$，$\lambda_{\max}$ 从 560.6 滑到 9.1），而同构 ReLU 网络在 $\eta \ge 0.02$ 全部弹射发散——$\eta_{\mathrm{cat}}$ 被直接目击；(d) 全数据五种子锁定均值在 $[0.60, 0.87]$，全纯层级 $S_0 = 0 \ll S_1 \ll S_2$ 跨四个数据集成立。

几个值得一提的数字：全数据 Suite 12 中，校准后的 sub-EoS PlainCNN6_relu 在 CIFAR-10 上达到 0.801 测试精度，$S_1 = 0.254 \ll S_2 = 6.137$；FashionMNIST 上 PlainMLP4_tanh 的锁定高达 0.992（Rayleigh 0.987）。作者也如实报告了边界：随机投影诊断 $k_{\mathrm{proj}}=8$ 在 Suites 11–12 返回白噪声 $w_1(M)$，被排除出 FFT 结论；sub-EoS 的 PlainMLP4 个别单元 $S_1 \gtrsim S_2$；固定 160 epoch 预算下 $N \le 1000$ 未触发记忆化，预注册审计如实记录为 `H1_REJECTED`。这种“主动报无效结果”的做法在同类论文里相当少见。

## 总结

- **问题**：同一套过参数化网络 + 普通 CE-SGD，为何背得下随机标签却能在真实数据上泛化？
- **机制**：取消张力棘轮——$\tau_k \approx 1/k$ 先把网络锁进低容量对称结构，交叉熵饱和逐级松开天花板，从粗到细不可逆推进（Law I 容量门控 + Law II 动态松弛）。
- **桥梁**：Cross-Hessian 负责把数据几何翻译成梯度对齐（$\mathrm{ran}(M) \subseteq \mathrm{ran}(G_\theta)$），离散全纯负责在 EoS 之下继续压缩 $\tau_k$（$O(\eta^{-4/3})$）。
- **数据侧**：只需无标签加权 Laplacian 的正 Poincaré 谱隙与 Kron 多尺度结构，即可获得细尺度梯度的双重抑制。
- **证据**：干净 vs 随机的有效容量分离 10.1×–28.6× 且宽度无关；锁定、全纯层级、步长四分法、双时间尺度窗口在 12 组套件与 FNN/CNN/ViT 上全部兑现；核心定理在 Lean 4 中零 `sorry` 形式化。

局限同样清晰：理论目前限于非弹射窗口 $0 < \eta < \eta_{\mathrm{cat}}$、纯 CE-SGD（weight decay 与 Adam/动量的动态松弛分析留作开放问题），数据假设取谱隙为先验。若后续能把这套棘轮语言推广到注意力 Laplacian 与自适应优化器，“深度学习为什么泛化”或许将迎来第一个既贴合实践、又可机器检验的完整答案。

> 本文参考自 [Why Does Deep Learning Generalize? Coherent Fitting](http://arxiv.org/abs/2612.13660v1)