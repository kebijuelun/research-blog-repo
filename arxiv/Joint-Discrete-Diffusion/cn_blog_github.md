# JoDD：轻量 CRF 头让离散扩散减半去噪步数

离散扩散语言模型（dLLM）能一次并行生成多个 token，但通常在一个去噪步内独立采样各个位置，一旦压缩去噪步数，文本质量就会明显崩坏。这篇工作提出的 Joint Discrete Diffusion（JoDD）保留冻结的扩散骨干网络不动，只外挂一个极小的线性链条件随机场（CRF）头，并用一次给所有缺失 token 打分的 reveal-all 目标训练，直接对缺失 token 的联合分布建模。在 iLLaDA、Dream、SDLLM-MDLM 和 SDLLM-Duo 四个冻结骨干上，单个约 10 万参数（72k–135k）的头在半步数下同时优于原生解码的 GPT-2 与 Qwen 评估分数，实测吞吐提升 **1.84–1.91 倍**。在 iLLaDA 的人类盲评中，评审在相同生成耗时内以 79% 的偏好率胜过微调版 Native，并且在数学和代码任务上也追平了微调模型、速度约快 1.2 倍。

## 为什么并行解码容易“各说各话”

扩散语言模型通过反复从带 mask（或受污染）的序列中预测干净 token 来生成文本。每次模型前向都能更新多个位置，因此理想情况下可以用远少于序列长度的评估次数完成生成。

问题在于，标准解码器训练的是每个位置单独的 **边缘 token 分布**。即使每个位置的边缘分布都很合理，独立采样仍可能拼出彼此冲突的组合。论文举了一个直观的例子：“the cat meows”和“the dog barks”都是通顺的补全，但两个位置各抽各的，就可能得到“the cat barks”。降低每步揭示（reveal）的 token 比例能缓解冲突，代价却是更多次骨干网络前向和更慢的速度。

已有的联合建模尝试各有短板：

- Discrete Copula Diffusion 借助一个辅助自回归模型来耦合 token，但在去噪步数较少时，这个辅助模型的计算会主导运行时间。
- Coupled Discrete Diffusion（CoDD）把概率电路与基于窗口的解码调度器结合起来；论文附录的对照实验显示，在特定设置下调度器本身就贡献了几乎全部收益。
- Tensor-train diffusion（TTD）沿序列用张量列车（tensor train）耦合不同位置，但需要由骨干网络预测规模很大的核心张量，参数和计算开销都不小。
- 早期也有给非自回归 Transformer 加 CRF 头、或用平均场近似处理小词表扩散的工作，但它们要么无法对大词表做精确归一化，要么没有解决联合分布的训练监督问题。

JoDD 的思路是：把重活继续交给冻结的预训练骨干，自己只学一个轻量的相邻位置耦合项，并且把“联合分布怎么训练”和“推理时揭示多少 token”彻底解耦。下面先看它的概率建模框架。

## 方法：冻结骨干 + 精确可推断的线性链 CRF

### 把生成看成一串揭示动作

设文本 $x \in \mathcal{V}^L$ 长度为 $L$，词表为 $\mathcal{V}$，部分揭示的潜状态为 $z \in (\mathcal{V} \cup \{\mathrm{mask}\})^L$，$U(z)$ 表示 $z$ 中仍处于 mask 的位置集合。

从初始状态 $z_0$ 出发，第 $k$ 步先从揭示分布 $\nu(\cdot \mid z_{k-1})$ 中抽出一组待揭示位置 $R_k \subseteq U(z_{k-1})$，再从模型条件分布 $p_\theta(x^{R_k} \mid z_{k-1})$ 中采样这些位置的干净取值并填回序列。经过 $K$ 步后所有初始 mask 都被填满。对揭示顺序取边缘化并用 Jensen 不等式，就得到序列似然的一个下界：

$$
p_\theta(x) = \mathbb{E}_{\nu}\left[\prod_{k=1}^{K} p_\theta\left(x^{R_k} \mid z_{k-1}\right)\right], \qquad
\log p_\theta(x) \ge \mathbb{E}_{\nu}\left[\sum_{k=1}^{K} \log p_\theta\left(x^{R_k} \mid z_{k-1}\right)\right]
$$

这里假设揭示顺序分布 $\nu(R_k \mid z_{k-1})$ 只读取哪些位置还是 mask，而不读取已揭示 token 的具体取值。这样一来，mask 图案只由 $z_0$ 和此前的揭示集合决定，$\nu(R_{1:K})$ 不依赖干净文本 $x$，上式就是以揭示顺序为潜变量、以 $\nu$ 为变分分布的 ELBO。

最简单的情形是每个 mask 独立地以概率 $r$ 被揭示：

$$
\nu(R \mid z) = r^{|R|}(1-r)^{|U(z)|-|R|}, \qquad R \subseteq U(z)
$$

经过 $k$ 步后，每个位置仍以 $(1-r)^k = 1-\alpha_k$ 的概率保持 mask。由于每一项只依赖 $(z_{k-1}, R_k)$，训练时不需要真的 rollout 整条轨迹：只要均匀抽一个阶段 $k$，独立以 $1-\alpha_{k-1}$ 的概率采样带 mask 状态 $z \sim \mathcal{M}_{\alpha_{k-1}}(x)$，再按 $r$ 独立抽出揭示子集 $R \sim \mathcal{B}_r(z)$，最后乘以 $K$ 即可。

更一般地，给定任意递增的揭示调度 $\alpha_t$（从 $\alpha_0=0$ 到 $\alpha_1=1$，网格为 $0=t_0<\dots<t_K=1$），第 $k$ 步以如下概率揭示剩余 mask：

$$
r_k = \frac{\alpha_{t_k}-\alpha_{t_{k-1}}}{1-\alpha_{t_{k-1}}}, \qquad
\text{等价地} \qquad 1-\alpha_{t_k} = \prod_{j=1}^{k}(1-r_j)
$$

常数 $r_k=r$ 就退化为前面的几何调度，ELBO 形式不变，只是把 $r$ 换成 $r_k$。

### 关键替换：把子集概率换成 CRF 的精确边缘

在这个框架里，标准离散扩散的分解方式是把揭示子集 $R$ 上的概率写成各位置边缘的乘积：

$$
p_\theta\left(x^R \mid z\right) = \prod_{i \in R} u_i(x_i; z)
$$

其中 $u_i(x_i; z)$ 是骨干网络输出的 softmax 概率。这就是 JoDD 的 Factorized 基线（下文称 Native），也是“同一步内 token 条件独立”的根源。

JoDD 保留骨干给出的 $u_i$，但在相邻位置之间加入成对兼容因子 $K_i(x_i, x_{i+1}; z)$（让“cat meow”比“cat bark”得分更高），构成线性链 CRF：

$$
p_\theta(x \mid z) = \frac{1}{Z} \prod_{i=1}^{L} u_i(x_i; z) \prod_{i=1}^{L-1} K_i(x_i, x_{i+1}; z)
$$

对于已经揭示的位置 $i \notin U(z)$，通过令 $u_i(c; z) = \mathbf{1}\{c = z_i\}$ 把它们钳制（clamp）在已知取值上。对任意子集 $R \subseteq U(z)$，定义配分函数 $Z(R)$ 为固定 $R$ 上取值为 $x^R$、对剩余未揭示位置 $U(z)\setminus R$ 求和后的未归一化权重，并记 $Z = Z(\emptyset)$。那么揭示子集的概率就是精确边缘化之比：

$$
p_\theta\left(x^R \mid z\right) = \frac{Z(R)}{Z}
$$

这里有两个很值得注意的性质：

- **已揭示位置会自然切断依赖链**：被钳制位置把整条链分成若干独立片段，所以 CRF 只耦合连续 mask 区间内的 token；随着生成推进，这些片段会越来越短。
- **采样和评分都不需要额外的子集近似**：推理时先用精确的 forward-filtering backward-sampling 从 $p_\theta(\cdot \mid z_{k-1})$ 抽一条完整干净序列，再揭示其中的 $R_k$ 即可。因此它可以搭配任意步数预算、任意揭示规则，甚至基于置信度的自适应解码，而不需要为 $R_k$ 单独算一遍边缘分布。

对于不做 mask 替换、而是随机替换 token 的均匀腐败骨干 Duo，没有任何位置是确定干净的，因此 $U(z)$ 是整条序列、没有钳制项。此时单点因子把骨干的干净 token 概率 $\pi_i$ 与均匀腐败似然结合起来：

$$
u_i(c; z) \propto \pi_i(c; z)\left[(1-\alpha) + \alpha|\mathcal{V}|\,\mathbf{1}\{c = z_i\}\right]
$$

除此之外，成对因子与精确推断完全不变：每一步先抽一条干净联合序列 $x \sim p_\theta(\cdot \mid z)$，再在各位置独立施加 Duo 的反向转移核。

### 低秩上下文成对因子：不做 $|\mathcal{V}| \times |\mathcal{V}|$ 大矩阵

线性链 CRF 虽然支持精确归一化、边缘化和采样，但稠密的转移表 $K_i$ 需要 $O(L|\mathcal{V}|^2)$ 个元素，对几万到十几万词表的语言模型来说完全不可行。

JoDD 把每个成对因子写成“1 加上一个非负低秩乘积”：

$$
K_i(c, d; z) = 1 + \rho\,\eta_i(z)\sum_{a=1}^{\rho} A_a(c) B_a(d)
$$

$$
A(c) = \mathrm{ReLU}\left(W_L^\top \bar{e}_c + b_L\right), \qquad
B(c) = \mathrm{ReLU}\left(W_R^\top \bar{e}_c + b_R\right)
$$

$$
\eta_i(z) = \exp\left\{s + 2\tanh\left[\frac{w^\top h_i(z) + b}{2}\right]\right\}
$$

这套参数化里每个部件都有明确分工：

- $\bar{e}_c$ 是骨干冻结输出嵌入矩阵中 token $c$ 对应行的单位归一化向量。因为只与 token 本身有关，$A$ 和 $B$ 在所有位置共享，每个骨干只需预先计算并缓存一次。
- $\mathrm{ReLU}$ 保证所有特征非负，同时不需要在词表维度上做归一化。
- $W_L, W_R, b_L, b_R$ 学习词表项之间的静态兼容关系；标量门控 $\eta_i(z)$ 根据骨干最后一层隐藏状态 $h_i(z)$ 动态调节每条边上的耦合强度。
- 冻结骨干的头使用秩 $\rho=16$，只有 72k–135k 个可训练参数；跨任务共享头使用 $\rho=64$ 并配合 LoRA。
- 当初始化 $s=-3$ 时，$\eta_i = e^{-3} \approx 0.05$，模型一开始非常接近冻结的独立采样模型；当 $\eta_i \to 0$ 时 $K_i \to 1$，严格退化回骨干的边缘分解。

公式里的常数项 $1$ 保证了所有成对权重严格为正，同时贡献一个额外的秩一分量。如果把常数通道记进特征向量，整个 $K_i$ 就分解为词表到特征的 $|\mathcal{V}| \times 17$ 矩阵、$17 \times 17$ 的特征缩放矩阵，以及 $17 \times |\mathcal{V}|$ 的投影矩阵（秩 $H = \rho+1 = 17$）。

![低秩成对因子的矩阵分解](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/pair_factor.png)

> 图解：把 $K_i$ 中的常数 $1$ 通道（蓝色）与 $\rho=16$ 个学习到的特征通道（橙色）拼在一起后，成对因子被分解成 $|\mathcal{V}|\times 17$、$17\times 17$ 和 $17\times|\mathcal{V}|$ 三个矩阵的乘积。图中高亮的 cat 所在行与 meow 所在列相交处，对应的就是 $K_i(\text{cat}, \text{meow}; z)$。这种分解让消息传递只需在 17 维特征空间里周转，而不必构造 $|\mathcal{V}|\times|\mathcal{V}|$ 矩阵。

在传递长度为 $|\mathcal{V}|$ 的前向消息时，只需先把消息投影到 $|\mathcal{V}|\times 17$ 的特征矩阵上，把 16 个特征维度的求和结果乘以 $\rho\,\eta_i(z)$，再投影回词表。于是精确动态规划的归一化、边缘化和联合采样开销都是 $O(L|\mathcal{V}|H)$（即关于序列长度和词表大小的线性复杂度），而不是 $O(L|\mathcal{V}|^2)$。

这个设计最聪明的地方在于：**低秩是在概率空间的非负因子上做的，而不是先低秩近似 logit 再取指数**。此前基于低秩转移分数的 CRF 做法（如 Sun 等人 2019 年的工作），对分数取指数后低秩性会被破坏，实际只能用每个位置的 top-$k$ 候选近似配分函数；JoDD 则在全词表上精确归一化，没有任何候选截断。

### 训练目标：为什么标准 ELBO 教不会 token 依赖

架构有了精确推断能力，下一个问题是：直接用有限步 ELBO 训练这个 CRF 头行不行？论文给出的答案是否定的，原因出在“揭示子集”的抽样概率上。

当每个 mask 独立以概率 $r$ 被揭示时，单个缺失 token 被评分的概率是 $r$，而一对 token 被放在一起评分的概率只有 $r^2$。假设一对位置的真实联合分布是“cat meow”和“dog bark”各一半，两个单词各自的边缘概率也完全相同，那么只揭示一个位置时，因子化模型和真正的联合模型拿到的分数一模一样——只有把两个位置同时揭示出来，才能检验它们是否搭配一致。

更形式化地说，固定带 mask 输入 $z$ 和缺失集合 $U=\{1,\dots,m\}$，令 $p$ 为真实条件分布、$q$ 为模型条件分布，$p_R, q_R$ 为子集 $R \subseteq U$ 上的边缘分布。定义部分揭示下的平均子集 KL 散度为：

$$
D_r(p \Vert q) = \mathbb{E}_{R \sim \mathcal{B}_r(z)}\left[\mathrm{KL}\left(p_R \Vert q_R\right)\right]
$$

当 $R \sim \mathcal{B}_r(z)$ 的选取不依赖 token 取值时，期望负对数似然超出数据熵的部分正好就是 $D_r(p \Vert q)$，而 reveal-all（$r=1$）直接最小化完整的 $\mathrm{KL}(p \Vert q)$。

论文在附录中证明了一个链式分布上的紧界（并用 Lean 4 做了形式化证明）：

$$
r^2\,\mathrm{KL}(p \Vert q) \le D_r(p \Vert q) \le \mathrm{KL}(p \Vert q)
$$

该定理要求 $p$ 和 $q$ 在同一有序路径上都是正的 Markov 分布，下界因子 $r^2$ 是紧的，甚至在二元变量对上就能取到。证明思路很清晰：把链式 KL 分解写成 $A + \sum_{i<m} B_i$，其中 $A = \mathrm{KL}(p_1 \Vert q_1)$，$B_i = \mathbb{E}_{p_i}\mathrm{KL}(p_{i+1\mid i} \Vert q_{i+1\mid i})$。子链边缘化保持 Markov 结构，由 KL 链式法则，$1 \in R$ 的概率是 $r$，相邻对 $i, i+1$ 同时进入 $R$ 的概率是 $r^2$，丢掉其余非负项就得到：

$$
D_r(p \Vert q) \ge rA + r^2\sum_{i<m} B_i = r^2\,\mathrm{KL}(p \Vert q) + (r-r^2)A \ge r^2\,\mathrm{KL}(p \Vert q)
$$

上界则直接来自边缘化不会增加 KL 散度（这一条甚至不需要 Markov 假设）。如果真实分布 $p$ 不是 Markov 的而 $q$ 是链式模型，由 KL 的凸性还能得到 $D_r(p \Vert q) \ge r^2\,\mathrm{KL}(p^{\mathrm{ch}} \Vert q)$，其中 $p^{\mathrm{ch}}$ 是匹配 $p$ 的单点与相邻二元边缘的链式投影，高阶残差落在链式族之外。

#### 二元例子：$r^2$ 损失到底拖慢了多少优化

考虑 $x, y \in \{-1, +1\}$ 上的相关分布 $p_\gamma(x,y) = \frac{1}{4}(1 + \gamma xy)$（$0<\gamma<1$）。它的两个单点边缘都是均匀分布，所以空集或单 token 揭示根本无法区分不同的 $\gamma$，只有以概率 $r^2$ 同时揭示两个位置才有监督信号，恰好达到下界 $D_r = r^2\mathrm{KL}(p_{\gamma_\star}\Vert p_\gamma)$。

论文还证明这个二元例子就落在 JoDD 自己的 rank-$\rho$ 头里（任意偶数 $\rho$，比如 16）：取标量嵌入 $\bar{e}_x = x$，把 $W_L, W_R$ 的一半元素设为 $+\delta/\rho$、一半设为 $-\delta/\rho$（$0<\delta<1$），偏置全设为 $1/\rho$，则 $A_a(x)=B_a(x)=(1\pm\delta x)/\rho > 0$，求和得到 $\rho\sum_a A_a(x)B_a(y) = 1+\delta^2 xy$，配上门控就能表示任意 $\gamma \in (0,1)$。

对比单点偏置分布 $s_\mu(u)=\frac{1}{2}(1+\mu u)$（其 $D_r = r\,\mathrm{KL}(s_{\mu_\star}\Vert s_\mu)$），对 KL 在真值处求二阶导可得 Fisher 信息保留比例：

$$
\mathcal{I}_{\mathrm{pair},r}(\gamma) = \frac{r^2}{1-\gamma^2} \qquad \text{对比} \qquad \mathcal{I}_{\mathrm{single},r}(\mu) = \frac{r}{1-\mu^2}
$$

也就是说，把部分揭示损失除以 $r$ 虽然能把单 token 的梯度尺度拉齐，但成对监督仍然比单 token 弱 $r$ 倍。在自然坐标 $a=\operatorname{arctanh}\mu$、$b=\operatorname{arctanh}\gamma$ 下，除以 $r$ 后的总体梯度下降更新为：

$$
a_{n+1} = a_n - \lambda(\tanh a_n - \mu_\star), \qquad
b_{n+1} = b_n - \lambda\,r(\tanh b_n - \gamma_\star)
$$

从 $\mu_0=\gamma_0=0.05$ 出发，目标为 $\mu_\star=0.6$、$\gamma_\star=0.8$，取 $\lambda=0.25$ 跑 80 步，$r$ 越小，相关性参数 $b$ 收敛得越慢。

![小揭示率削弱依赖监督](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/mechanism.png)

> 图解：A 图比较揭示有偏单点（保留比例 $r$）与相关二元对（保留比例 $r^2$）时剩余的相对 Fisher 信息；B 图展示在把部分揭示损失除以 $r$ 以对齐单点梯度尺度后，二元相关性从 $\gamma_0=0.05$ 向目标 $\gamma_\star=0.8$ 优化的精确总体梯度下降轨迹，$r=1$ 对应 reveal-all，$r$ 越小收敛越慢。

### Reveal-all 目标：一次给所有缺失 token 打分

既然小揭示率的病根是“只给随机子集打分”，最直接的修法就是每次都给全部缺失 token 集合 $U(z)$ 打分。

因为对所有 $R \subseteq U(z)$ 都有 $p_\theta(x^{U(z)} \mid z) \le p_\theta(x^R \mid z)$，把 ELBO 中的 $R$ 直接替换成 $U(z)$ 依然给出 $\log p_\theta(x)$ 的有效下界：

$$
\log p_\theta(x) \ge \sum_{k=1}^{K} \mathbb{E}_{z \sim \mathcal{M}_{\alpha_{k-1}}(x)}\left[\log p_\theta\left(x^{U(z)} \mid z\right)\right]
$$

每一次更新都会监督到所有缺失 token 对。计算上它还更便宜：$Z(U(z))$ 就是干净序列 $x$ 在未归一化权重下的得分，每步只需要跑一遍动态规划求 $Z$，而子集版本需要两遍（一遍分子 $Z(R)$、一遍分母 $Z$）。

上面这个目标仍然绑定特定的步数 $K$ 和调度 $\alpha$。为了让一个头通吃所有推理预算，JoDD 进一步去掉对 $K$ 和调度的依赖：每次均匀采样 mask 数量 $m \in \{1,\dots,L\}$，随机选大小为 $m$ 的子集 $U$ 置为 mask 得到 $z$，最小化每个 mask token 的平均联合 NLL：

$$
\mathcal{L}_{\mathrm{all}} = \mathbb{E}_{x}\left[\frac{1}{L}\sum_{m=1}^{L}\ \mathbb{E}_{U}\left[-\frac{1}{m}\log p_\theta\left(x^U \mid z\right)\right]\right]
$$

这个权重 $1/m$ 并不是拍脑袋来的：在几何调度下第 $k$ 步剩余 mask 数 $m_k = L(1-r)^{k-1}$ 按几何级数缩减，因此在每个 mask 数 $m$ 附近花费的步数正比于 $1/m$，正好对应同样的 $1/m$ 加权，却不固定 $K$ 或 $r$。训练完一个头之后，具体每步揭示多少 token 完全交给推理时的解码器决定。对 Duo 则是均匀采样 $\alpha \in [0.001, 1)$，并按 token 给完整干净序列打分。

论文仓库里还给出了 reveal-order ELBO、精确低秩 CRF 推断与采样、以及 $r^2$ 衰减界（含 rank-16 ReLU 头内部的紧性构造）的 Lean 4 证明，对复现者很友好：概率图模型里最绕的“揭示顺序—变分界—子集边缘”逻辑被机器证明核对了一遍。

## 精确推断的矩阵实现与附录推导

为了便于深入复现，这里把附录里精确推断和 ELBO 等价性的关键实现细节集中梳理一下。

把 $K_i(c, c'; z)$ 写成 $H = \rho+1$ 维非负特征的内积 $K_i(c,c';z) = a(c)^\top D_i(z) b(c')$，其中 $a(c)=(1, A(c)^\top)^\top$、$b(c)=(1, B(c)^\top)^\top$，$D_i(z) = \mathrm{diag}(1, \rho\eta_i(z), \dots, \rho\eta_i(z))$（最后一个位置 $D_L = I$）。按位置归组后定义 $H \times H$ 矩阵：

$$
G_i(c; z) = u_i(c; z)\,b(c)\,a(c)^\top D_i(z), \qquad M_i = \sum_{c \in \mathcal{V}} G_i(c; z)
$$

取边界向量 $e_1 = (1, 0, \dots, 0)^\top$，任意序列的未归一化权重就是 $e_1^\top G_1(x_1;z)\cdots G_L(x_L;z)e_1$，配分函数为 $Z[u] = e_1^\top M_1 \cdots M_L e_1$。

- **单点精确边缘**：用前向向量 $\lambda_i^\top = e_1^\top M_1 \cdots M_{i-1}$（每步做数值缩放防溢出）和后向向量 $\mu_i = M_{i+1}\cdots M_L e_1$，有

$$
p_\theta(x_i=c \mid z) = \frac{1}{Z[u]}\lambda_i^\top G_i(c; z)\mu_i = \frac{u_i(c;z)}{Z[u]}\left(\lambda_i^\top b(c)\right)\left(a(c)^\top D_i(z)\mu_i\right)
$$

- **精确联合采样**：把每条边的成对因子看成对 $H$ 个潜在边状态（1 个常数项加 $\rho$ 个特征项）的求和。条件在这些边状态上之后所有 token 相互解耦，因此先利用 $\lambda_i$ 和 $M_i$ 反向采样 $H$ 状态链，再给定相邻两个边状态独立抽每个位置的 token 即可。
- **重加权与钳制**：给每个 $u_i$ 乘上一个非负权重 $f_i(c)$，配分函数就变成 $Z[u \odot f]$。在 $R$ 上令 $f_i(c)=\mathbf{1}\{c=x_i\}$ 就恢复 $Z(R)/Z$；令 $f_i(c)=C_i(y_i \mid c, z_i)$ 则得到精确反向步概率 $Z[u \odot C_y]/Z[u]$。
- **计算复杂度与参数量**：因为每个 $G_i(c;z)$ 的秩为 1，$M_i$ 乘向量只需 $O(|\mathcal{V}|H)$，无需显式构造大矩阵。参数总量为 $2d\rho + 4\rho + d + 2$，其中 $d$ 是骨干隐藏维度；$\rho=16$ 时 iLLaDA 为 135,234、Dream 为 118,338、SDLLM-MDLM/Duo 为 71,874。实现上当 $H=17$ 时会跨位置缓存 $b(c)a(c)^\top$，一次批量矩阵乘法算出所有 $M_i$。

对于 Duo 的均匀腐败，前向链保留率为 $\alpha$ 时转移概率为 $q_\alpha(b \mid a) = \alpha\mathbf{1}\{b=a\} + (1-\alpha)/|\mathcal{V}|$。从保留率 $\alpha_s$ 走到 $\alpha_t$（$\alpha_t < \alpha_s$）时，精确贝叶斯后验核为：

$$
C_i(y \mid c, z) = \frac{q_{\alpha_t/\alpha_s}(z \mid y)\,q_{\alpha_s}(y \mid c)}{q_{\alpha_t}(z \mid c)}
$$

令 $K_i \equiv 1$ 就严格恢复 Duo 的原生反向转移。

另外，论文还验证了从“揭示顺序”推导出的 ELBO 与标准离散扩散有限网格 ELBO 完全等价。令前向链从全 mask 的 $z_0$ 走到干净文本 $z_K=x$，给定 $x$ 后轨迹与揭示序列一一对应，反向步分解出的 $\nu(R_j \mid z_j)$ 与变分后验 $q$ 中的调度因子逐项抵消，剩下的正是 $\sum_j \mathbb{E}_q[-\log p_\theta(x^{R_j}\mid z_j)]$。在均匀网格 $\alpha_j = j/K$（阶段 $j$ 揭示率 $r_j = 1/(K-j)$）上做 ELBO 训练对比时，论文均匀抽阶段 $J \in \{0,\dots,K-1\}$，并在同一 $z_J$ 上独立抽两次揭示集合 $R^{(1)}, R^{(2)}$ 来估计损失：

$$
\widehat{\mathcal{L}}_{\mathrm{ELBO},K} = -\frac{K}{2L}\sum_{b=1}^{2}\log p_\theta\left(x^{R^{(b)}} \mid z_J\right)
$$

对因子化模型，条件期望满足 $\mathbb{E}[-\log p_\theta(x^R \mid z_J) \mid z_J] = r_J[-\log p_\theta(x^{U(z_J)} \mid z_J)]$，所以子集 ELBO 只是 reveal-all 损失乘上权重 $K r_J / L$；但对有依赖的模型，交叉项缺失，这个等价关系就不再成立。

## 与 CoDD、TTD 的统一视角：其实都是链式张量列车

在展开实验前，先把附录中一个很有统摄力的视角放进来：JoDD、CoDD 和 TTD 都可以写成同一个非负张量列车（等价于一个隐藏状态数为 $N$ 的逐位置非齐次 HMM）：

$$
p_\theta(x \mid z) = \frac{1}{Z}\,\alpha^\top G_1(x_1; z)\,G_2(x_2; z)\cdots G_L(x_L; z)\,\beta
$$

其中 $\alpha, \beta \in \mathbb{R}_+^N$，每个 token 取值 $c$ 对应一个切片矩阵 $G_i(c; z) \in \mathbb{R}_+^{N \times N}$。一般配分函数的收缩代价是 $O(L|\mathcal{V}|N^2)$，三者的差别全在切片怎么参数化、是否依赖当前带噪状态 $z$、以及链作用在哪些位置上。因子化模型就是 $N=1$、$G_i(c;z)=u_i(c;z)$ 的特例。

| 维度 | CoDD | TTD | JoDD（本文 CRF） |
| --- | --- | --- | --- |
| 隐藏状态数 $N$ | 1024 | 4 | $\rho+1$（17 或 65） |
| 切片 $G_i(c;z)$ | $u_i(c)\mathrm{diag}(e(c))T$ | 完整矩阵，由模型预测 | $u_i(c)\,b(c)a(c)^\top D_i(z)$ |
| 切片秩 | 一般满秩 | 一般满秩 | 秩一 |
| $u_i$ 之外对 $z$ 的依赖 | 无 | 全部 $N^2|\mathcal{V}|$ 个元素 | 每条边一个标量 $\eta_i$ |
| 隐藏状态记忆（跨钳制位置传递） | 有 | 有 | 无（对 token 是 Markov 的） |
| 何时退化为骨干因子化模型 | 仅当先验 $p_\omega$ 为均匀分布 | 仅初始化时匹配 | 精确恢复（当 $\eta \to 0$） |
| 链覆盖范围 | 32-token 窗口 | 完整序列 | 完整序列（钳制处自然分段） |
| 单次配分函数代价 | $O(W(N^2+N|\mathcal{V}|))$ | $O(L|\mathcal{V}|N^2)$ | $O(L|\mathcal{V}|N)$ |

几个关键差异值得展开：

- **JoDD**：因为切片秩为一，某位置被钳制后该处的矩阵乘积直接断开，下一隐藏状态只依赖当前 token 而不依赖前一个隐藏状态（对 token 是 Markov 的），所以不需要跨已揭示位置维护隐藏记忆。除 $u_i$ 外唯一随 $z$ 变化的只有每条边一个标量 $\eta_i(z)$。
- **CoDD**：本质是骨干边缘乘上一个学习到的 HMM 先验 $p_\omega(x)$，转移矩阵 $T$ 和发射向量 $e(c)$ 都不随 $z$ 变化，上下文只通过 $u_i$ 进入。它的隐藏状态满秩，能跨过已揭示 token 传递信息；但先验自带单点边缘，会在不需要耦合的地方也改变骨干边缘分布。CoDD 只在 32-token 窗口内、且 mask 比例低于阈值时启用链，并搭配自己的窗口调度器。
- **TTD**：由骨干最后一层直接预测全部 $N^2|\mathcal{V}|$ 个切片元素（文本用 $N=4$），切片满秩且依赖 $z$，上下文最强，但输出头和收缩代价都大得多。

附录里还有一个很能说明“归因要干净”的实验：在 128 道 GSM8K 题上，用冻结的 Dream-v0-Instruct-7B（64 次调用、4 个随机种子），Native 得分 35.16%，而 CoDD 的调度器达到 53.13%（提升 17.97 个百分点，95% 置信区间 $[10.16, 25.78]$）——而且 **带不带 CoDD 的概率电路结果完全一样**。这提醒我们，评估联合解码方法时必须把“解码调度策略”与“联合分布本身”拆开看，JoDD 后文的主实验也因此固定了解码调度做对照。

## 实验一：半步数下的质量—速度前沿

解决了方法和理论之后，核心实证问题是：一个小头能否靠“在同一步内协调 token”来弥补去噪步数减半带来的损失？

### 实验设置与骨干训练配置

实验使用四个冻结骨干：iLLaDA Base（8B）、Dream Base（7B）、SDLLM-MDLM Base（1.7B）和 SDLLM-Duo Base（1.7B）。前三个使用吸收态 mask（absorbing masking），Duo 使用均匀腐败。

四个冻结骨干头都从零开始训练（rank-16 ReLU），数据来自 FineWeb（对所有评估划分做了哈希去重），优化器为 AdamW（学习率 $3\times 10^{-3}$，weight decay 为 0，梯度裁剪范数 5），CRF 消息传递用 FP32，评估最终 checkpoint：

| Backbone | 秩 Rank | Block | 训练长度 | Batch | Updates | 参数量 |
| --- | --- | --- | --- | --- | --- | --- |
| iLLaDA-8B-Base | 16 | 32 | 128 | 32 | 24,576 | 135,234 |
| Dream-v0-Base-7B | 16 | 32 | 128 | 8 | 49,152 | 118,338 |
| SDLLM-MDLM-1.7B | 16 | 16 | 256 | 8 | 24,576 | 71,874 |
| SDLLM-Duo-1.7B | 16 | 16 | 256 | 8 | 24,576 | 71,874 |

吸收态模型在阶段 $j \in \{0,\dots,K-1\}$ 以概率 $1/(K-j)$ 揭示每个剩余 mask。主前沿实验评估 $K \in \{4, 8, 12, 16, 32, 64\}$（Native 另加 24，Duo Native 另加 128）。

评估协议如下：

- 从 1,024 篇留出 FineWeb 文本中取 32-token 前缀，生成 256-token 续写，默认温度 $T=1.0$。
- Native 指使用相同反向过程和揭示调度的因子化冻结骨干。
- 用 GPT-2-large 的每 token NLL 和 Qwen2.5-7B 的每 UTF-8 字节 NLL 两个外部评估器打分，越低越好。
- 运行时间是在单张 LUMI MI250X 显卡上预热后的生成时间除以 batch 大小 8，换算成吞吐；置信区间是逐点 95% bootstrap 区间（主前沿用 10,000 次配对重采样，NLL 跨 prompt 配对重采样，运行时间跨 batch 重采样）。

![更少去噪步数与更好的生成分数](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/teaser.png)

> 图解：在 1,024 条留出 prompt 生成的 256-token 续写上评估。A 部分展示 iLLaDA 上冻结原生解码（Native）与 JoDD 的质量对比，评估指标为 Qwen2.5-7B 的负对数似然（NLL）；B 部分展示 JoDD 步数减半时相对两倍步数 Native 的实测吞吐倍数（iLLaDA、Dream、MDLM 为 16 步对 32 步，Duo 为 64 步对 128 步，batch size 为 8）。

### 主结果：一个头复用所有预算

![四个骨干上的质量—运行时间前沿](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/frontiers.png)

> 图解：每个骨干只训练一个 CRF 头并复用于所有预算。曲线对比联合采样（橙色）、从同一个头的精确边缘做独立采样（蓝色）以及 Native（灰色），解码调度固定。横轴方向对应生成运行开销（batch size 8 下测量吞吐），纵轴方向为外部模型评估的 NLL（越低越好）；评估均为 1,024 条 prompt 的 256-token 续写，误差棒为 95% bootstrap 区间。可以看到橙色曲线在四个骨干上都稳定压过灰色基线。

下表列出了半步数工作点的具体数值。GPT-2 NLL 按 token 计，Qwen NLL 按字节计，时间单位为每续写秒数：

| Backbone | Native 步数 | JoDD 步数 | Native GPT-2 NLL ↓ | JoDD GPT-2 NLL ↓ | Native Qwen NLL ↓ | JoDD Qwen NLL ↓ | 吞吐加速比 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| iLLaDA | 32 | 16 | 5.088 | 4.692 | 1.069 | 0.977 | **1.91×** |
| Dream | 32 | 16 | 5.396 | 5.094 | 1.170 | 1.099 | **1.91×** |
| SDLLM-MDLM | 32 | 16 | 5.297 | 4.919 | 1.124 | 1.055 | **1.84×** |
| SDLLM-Duo | 128 | 64 | 4.516 | 4.156 | 0.960 | 0.896 | **1.86×** |

四个骨干在减半骨干调用次数后，两种外部 NLL 都更低。CRF 头给每一步带来的额外计算开销只有约 **5–9%**，所以调用次数减半直接转化成了 **1.84–1.91×** 的实测吞吐提升。在 SDLLM-MDLM 上，JoDD 还在从 4 到 64 次调用的全部六个预算下同时取得比 tensor-train 联合建模更低的 NLL 和更短的运行时间。

### 排除了“只是分布变得更尖、熵更低”的解释

外部模型 NLL 下降有时只是因为模型输出变得更保守、词分布更集中（重复安全词），而不是文本真的更好。作者专门做了温度扫描和熵匹配对照。

在 SDLLM-MDLM 的对照模型上（同数据、同 24,576 次更新预算训练的因子化 adapter 和 CoDD 头也加入对比），扫描 backbone-logit 温度，覆盖 8、16、32 步和全部 1,024 篇文档。作者把每个基线的温度调到与 JoDD（$T=1$）的 pooled GPT-2 unigram 熵相差不超过 0.005 nats（15 组比较中最大差距仅 0.0046 nats），结果 JoDD 在 8、16、32 步下相对所有基线都保持显著更低的 NLL，Qwen2.5-7B 和 GPT-2-large 两个评估器共 30 个配对 95% 区间全部不包含 0。

![匹配 token 熵后的质量对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/entropy_matched.png)

> 图解：横轴为语料 unigram 熵，纵轴为 Qwen2.5-7B NLL（越低越好），展示 SDLLM-MDLM 1.7B 上各方法扫描温度后的曲线（1,024 篇文档，256-token 续写，95% bootstrap 区间）。实心标记表示各基线调到与 JoDD（$T=1$，橙色虚线）熵匹配时的点，空心圆是 JoDD 的更多温度点。JoDD 曲线整体位于基线左下方，说明优势不是单纯靠降低输出多样性换来的。

在 iLLaDA 8B 上也有同样结论（256 条留出 prompt，128-token 续写，32 步，固定成对因子只缩放 backbone logit 温度）：JoDD 在 $T=1.05$ 时的 unigram 熵高于 Native 在 $T=1$ 时的熵（7.343 vs. 7.268 nats），但 Qwen NLL 更低（0.991 vs. 1.035），GPT-2 NLL 也更低（4.718 vs. 4.944），同时重复 4-gram 比例非常接近（0.416% vs. 0.334%）。

![iLLaDA 8B 上的温度控制实验](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/temperature_control.png)

> 图解：展示 32 步、256 条 prompt、128-token 续写设置下，不同 backbone-logit 温度对应的语料 unigram 熵与 NLL 关系（95% bootstrap 区间），两条 CRF 曲线使用图上标注的橙色温度点。提高 JoDD 的温度让它在保持更高词汇多样性的同时依然取得更低 NLL。

同一批生成结果和运行时间在 GPT-2-large 评估器下的完整前沿如下，结论与 Qwen 评估器一致：

![GPT-2-large 评估下的质量—运行时间前沿](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/frontiers_gpt2.png)

> 图解：使用与主前沿图完全相同的生成样本和运行时间，只是改用 GPT-2-large NLL 作为纵轴评估指标（1,024 篇文档，95% bootstrap 区间）。四个骨干上 JoDD 的优势在第二个外部评估器下同样成立。

### 联合采样本身贡献了多少？同规模因子化 adapter 与独立边缘对照

微调一个模型、改善单 token 边缘概率，确实也能提升生成质量。为了证明收益不只是“把头微调得更准了”，作者做了两组归因实验。

第一组直接比较 **联合采样** 与 **CRF independent marginals**（从同一个训练好的 CRF 头精确算出单 token 边缘分布，然后丢掉相关性做独立采样）。在 iLLaDA、MDLM 和 Dream 的 4–32 步范围内，联合采样都优于独立边缘采样，例如 iLLaDA 4 步时 Qwen NLL 降低 0.135 nats/byte。这说明更好的单点边缘解释了相对 Native 的一部分收益，但“同一步内协调选择”本身还有额外贡献，只是幅度随骨干和预算变化。

第二组在冻结 SDLLM-MDLM 上从零训练三个新头，严格对齐训练数据和 24,576 次更新：CRF（71,874 参数）、参数量几乎相同的因子化 adapter（71,810 参数，$d=2176$，$\rho=16$，用门控调制 logit 但不耦合 token），以及 rank-4 的 tensor-train 头。adapter 从 Native 初始化（$W_h=0$），CRF 从弱耦合初始化（$s=-3$），按最低精确验证 NLL 选 checkpoint：

| 方法 | 8 步 GPT-2 ↓ | 8 步 Qwen ↓ | 8 步时间 (s) | 16 步 GPT-2 ↓ | 16 步 Qwen ↓ | 16 步时间 (s) | 32 步 GPT-2 ↓ | 32 步 Qwen ↓ | 32 步时间 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Native | 6.536 | 1.407 | 0.169 | 5.839 | 1.252 | 0.339 | 5.354 | 1.139 | 0.678 |
| Factorized adapter | 6.516 | 1.378 | 0.188 | 5.806 | 1.223 | 0.376 | 5.318 | 1.111 | 0.752 |
| Tensor-train (rank 4) | 6.202 | 1.284 | 0.583 | 5.596 | 1.152 | 0.751 | 5.122 | 1.057 | 1.093 |
| CRF independent marginals | 5.944 | 1.285 | 0.202 | 5.133 | 1.107 | 0.405 | 4.636 | 0.995 | 0.809 |
| Joint discrete diffusion | **5.538** | **1.187** | 0.184 | **4.919** | **1.056** | 0.368 | **4.553** | **0.978** | 0.736 |

读表可以得出三个很清晰的结论：

- 同容量因子化 adapter 只比冻结模型略好一点，完全复现不了 CRF 的提升。
- CRF 的独立边缘已经很强（比如 32 步 Qwen NLL 从 Native 的 1.139 降到 0.995），说明头学到了更好的边缘预测。
- 但完整的 JoDD 联合采样在 8、16、32 步下进一步压过 CRF 独立边缘（32 步再降到 0.978）以及 tensor-train，且运行时间只有 tensor-train 的约六成。

参数和训练开销的对比也很夸张：对比用的开源 rank-4 tensor-train 头有 **85.3M** 参数，在 8 张 MI250X GCD 上训练花了 4.82 小时；而 JoDD 的 CRF 头只有 **71.9k** 参数（小了三个数量级以上），在 1 张 GCD 上做 24,576 步 reveal-all 训练只用了 1.62 小时（两者的最后 24,576 步共享相同的数据和 mask）。

![SDLLM-MDLM 上与 tensor-train 的同解码器对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/tensor_train.png)

> 图解：在同一批 1,024 个前缀上，用 Bernoulli 揭示方式对比 Native、JoDD 和官方发布的 tensor-train（TT）头在 4–64 次调用下的表现（逐点 95% 置信区间）。JoDD 在所有预算点上同时实现更低的 NLL 和更快的生成速度。

### 训练目标消融：reveal-all 为什么有效

为了单独隔离训练目标的作用，作者拿两个先用标准 ELBO 训练好的 iLLaDA 头（各 12,288 次更新），从完全相同的权重出发，用相同的样本、corruption 和 reveal 子集再继续训练 12,288 次，一组继续用四步有限网格 ELBO，另一组改用 reveal-all。

结果在 256 条留出 prompt 上，两个起点下 reveal-all 都把四步生成的 Qwen NLL 显著压低（分别下降 **0.11** 和 **0.14** nats/byte），两种外部评估器下都优于 Native 且耗时约为 Native 的一半，同时验证集 NELBO 也低于继续用 ELBO 训练的对照组。

更有意思的是 **模型排名随揭示率反转** 的现象。在 256 篇留出文档上：

- 当 $r=1$（一次揭示全部缺失位置）时，JoDD 主头预测完整缺失序列的能力远强于 Native：每个缺失 token 的 NLL 为 **2.175 vs. 2.403** nats。
- 但在完全相同的 masked 输入上，只按 $r=1/8$ 抽一小撮 token 评分时，Native 每个期望揭示 token 的 NLL 反而略低（差距 $-0.025$ nats/token，95% CI $[-0.030, -0.020]$）。
- 随着 $r$ 增大，联合模型的优势迅速显现，到 $r=1$ 时归一化子集 NLL 收益达到 $+0.228$ nats/token（95% CI $[0.222, 0.235]$）。

这直接印证了前文的理论：小揭示率损失函数本身“看不见” token 之间的相关性，用它训练反而可能把模型从一个更好的联合分布拉走。

![reveal-all 训练、协调采样与揭示规模依赖](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/objective.png)

> 图解：A 图展示从两个匹配的 ELBO 头出发，分别继续训练 12,288 次 ELBO 或 reveal-all 后的四步 iLLaDA NLL（256 prompt，128 token）；B 图展示四个骨干上联合采样相对独立边缘采样的 Qwen NLL 收益（1,024 篇文档）；C 图展示联合 iLLaDA 头相对 Native 的归一化子集 NLL 收益随揭示概率 $r \in \{1/8, 1/4, 1/2, 1\}$ 的变化（256 篇文档，2,048 个在 $k=1,\dots,128$ mask 数上均衡采样的状态，NLL 除以 $rk$）。B、C 中数值为正表示联合模型更好，注意 C 图在小 $r$ 处为负、$r=1$ 处显著为正。

附录还做了一个“步数无关”的消融：主头只学一个全局 log 强度 $s$，作者拿它跟一个有 60 个阶段专属强度 $s_{K,j}$（覆盖 $K\in\{4,8,16,32\}$ 的各阶段 $j$）的 mixed-step 头对比（从同一个四步 checkpoint 训练 24,576 次更新）。单个与步数无关的强度就能追平 60 个专属强度在 4–32 步上的表现，还能自然泛化到训练中没专门对应的中间预算（比如 12 步）。

![iLLaDA 上的预算复用与验证 ELBO 轨迹](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/mechanism_language.png)

> 图解：A 图对比单个与步数无关的强度（Step-free）与 60 个阶段专属强度（Mixed-step）在 4–32 步上的生成表现；B 图展示两个起点头在配对 ELBO 与 reveal-all 继续训练过程中，四步验证 NELBO 随训练步数的变化轨迹（95% 置信区间）。reveal-all 稳定降低验证 NELBO，而单强度设计足以跨预算复用。

此外，在 1,024 篇留出文档上分解有限网格 NELBO（4、8、16 步，对 24 组比较做 Bonferroni 校正后的 95% 区间），联合头相对 Native 的 NELBO 净收益分别为 $0.016$、$0.006$ 和 $0.002$ nats/token；而同一联合头自己的独立边缘得分反而略差于 Native。这意味着在纯似然指标上，**提升同样完全来自 token 依赖，而不是单点边缘变好**。

## 实验二：依赖的局部性与分工边界

虽然线性链 CRF 只显式连接相邻位置，理论上链式结构能表达长程依赖。那 JoDD 学到的依赖到底有多远？它和骨干网络是怎么分工的？

作者在 iLLaDA 8B 拟合的头上，用 256 篇留出文档（32-token 前缀，128 个初始 mask token，限制在同一 32-token block 内的 token 对、中间 token 保持 mask，并对两个揭示方向取平均）做了测量。给定对边缘 $p_{ij}$ 和单点边缘 $p_i, p_j$，用 Monte Carlo（每对抽 65,536 次，距离 1 抽 262,144 次）估计全词表互信息：

$$
I(X_i; X_j \mid z) = \frac{1}{\log 2}\,\mathbb{E}_{p_i p_j}\left[\Lambda_{ij}\log\Lambda_{ij} - \Lambda_{ij} + 1\right], \qquad \Lambda_{ij} = \frac{p_{ij}}{p_i p_j}
$$

结果显示：

- 相邻 token 之间的互信息约为 **1.00 bit**，到相隔 3 个位置时已经掉到约 **0.007 bit**——不到相邻位置的 1%。对数坐标下呈直线，说明依赖随距离近似指数衰减。
- **91.1%** 的测得互信息集中在相邻 token 对上。
- 另外做一个预测实验：揭示一个真实的正确 token，测量另一个目标 token log 概率的变化。不重新跑骨干、只在缓存的联合分布上做条件化（+0 次调用）带来的预测增益集中在被揭示位置附近；而重新跑一次骨干（+1 次调用）能在更远距离上带来更大增益。

![骨干调用之间的局部依赖与预测增益](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/locality.png)

> 图解：A 图为 iLLaDA 8B 联合头下互信息随 token 间距的变化（内嵌小图为对数纵轴，呈线性下降趋势）；B 图为揭示一个真实 token 后，目标 token log 概率的增益对比：蓝色/缓存路径是直接在缓存的联合分布上条件化（+0 次骨干调用），另一条路径是重新运行骨干网络（+1 次调用）。测量基于 256 篇留出文档（95% bootstrap 区间）。这说明轻量 CRF 头擅长在两次骨干前向之间协调近邻选择，而长程信息传播仍主要靠骨干网络。

这种局部分工也得到切断链实验的支持：把一个固定的 32-token reveal-all 头直接切成更短的独立 block（不重新训练），保留的 clean NLL 收益非常高——切成 8-token 块时仍保留相对 Native 的 **90.1%** clean NLL 增益。反过来，取消 block 边界、在 128-token 完整链上继续训练，全 mask clean NLL 仅从 5.607 降到 5.586 nats/token（多付 +1.9% 生成时间），4–64 步上的 10 组配对生成分数区间有 9 组包含 0，而且距离 8 处的互信息依然掉到 $2.6\times 10^{-8}$ bits。这说明短程依赖是模型学出来的内在性质，而不是 32-token 分块边界造成的假象。

![留出 ELBO 分解与链边界消融](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/likelihood.png)

> 图解：A 图把两个 ELBO 训练的 iLLaDA 头相对 Native 的有限网格 NELBO 增益拆成“边缘项”和“依赖项”（1,024 篇文档，Bonferroni 校正 95% 区间），可见净增益完全由依赖项贡献；B 图展示把固定的 32-token reveal-all 头在不重训的情况下切成更短 block 后的 clean NLL 收益（256 篇文档，逐点 95% 区间），短块保留了绝大部分收益。

这个分工视角很有启发性：CRF 头并不需要取代骨干去建模全局依赖，它只要以极低成本补上一次前向内部来不及协调的局部选择就够了。

## 实验三：跨数学、代码和文本的单一共享头

前面的头都是在文本补全上训练、用固定预算解码的。接下来作者换了一个更难的场景：对 iLLaDA 8B 只训练 **一个** 表达能力更强的 rank-64 CRF 头并配合 LoRA adapters，在文本、数学推理和代码生成三类任务上共用这同一份权重，骨干原始权重保持冻结。

训练使用 reveal-all 目标，数据包括普通文本以及 Native 在数学和代码生成过程中的中间状态。评估设置如下：

- **GSM8K**：全部 1,319 道数学题，8-shot 思维链（chain-of-thought）提示，按最终答案准确率计分。
- **MBPP**：498 道编程题，3-shot 提示，按生成的一个程序是否通过全部 3 个测试（含 2 个未见测试）计分。原测试集第 216、217 题与训练集第 872、602 题重复，因为模型训练时见过这些题，所以所有方法统一在剔除后的 498 题上评估。
- 每题最多生成 1,024 个 token。

在数学和代码任务上，解码器在每次骨干调用后自适应决定揭示多少 token：先固定一个置信度最高的 token，以它为条件更新联合分布，然后继续接收一组条件概率达到阈值 $1-r$ 的 token；骨干 logits 温度缩放为 0.5，$r$ 越小表示要求越高的置信度才整组揭示。扫描 $r \in \{0.01, 0.03, 0.10, 0.30\}$（token 选择用贪心）得到准确率—运行时间曲线。文本续写则使用同一个 checkpoint 在固定去噪预算下评估（256 个前缀、128 token、$T=1.0$、batch size 1）。Finetuned Native 是只训 LoRA adapter、用 token 级交叉熵微调的版本；tensor train（rank 4）和条件 HMM CoDD 共享适配后的骨干与 Native 的置信度揭示策略。结果对 JoDD 的 3 个随机种子和 finetuned Native 的 2 个随机种子取平均。

不同风险阈值 $r$ 下每次骨干调用平均新提交的 token 数如下：

| 数据集 | 方法 | $r=0.01$ | $r=0.03$ | $r=0.10$ | $r=0.30$ |
| --- | --- | --- | --- | --- | --- |
| GSM8K | Finetuned Native | 2.56 | 3.00 | 3.86 | 5.75 |
| GSM8K | Tensor train | 2.34 | 2.73 | 3.43 | 4.96 |
| GSM8K | CoDD | 2.41 | 2.78 | 3.52 | 4.91 |
| GSM8K | Joint discrete diffusion | **3.79** | **4.62** | **6.30** | **8.82** |
| MBPP | Finetuned Native | 2.23 | 2.57 | 3.28 | 5.06 |
| MBPP | Tensor train | 1.99 | 2.27 | 2.91 | 4.21 |
| MBPP | CoDD | 2.09 | 2.33 | 2.91 | 4.76 |
| MBPP | Joint discrete diffusion | **3.28** | **4.14** | **5.35** | **7.94** |

同样的风险阈值下，JoDD 每次骨干前向能提交明显更多的 token（例如 GSM8K 在 $r=0.30$ 时每次调用提交 8.82 个 token，而微调 Native 只有 5.75 个）。

![iLLaDA 8B 在 GSM8K、MBPP 与文本续写上的共享头表现](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/shared_frontiers.png)

> 图解：A、B 分别对应 GSM8K 准确率与 MBPP 通过率随运行时间变化的前沿曲线，C 为同一 checkpoint 在文本续写上的质量—时间表现（C 中误差棒与阴影为逐点 95% 置信区间）。所有方法在各自模型内部对所有任务和解码预算只使用同一个头（Finetuned Native 为 LoRA 微调模型，JoDD 为 rank-64 CRF 头 + LoRA）。JoDD 的曲线在三个领域都位于基线左上方。

具体工作点的数字如下：

- **GSM8K**：JoDD 达到 **83.12%** 准确率，平均每题耗时 **4.84 秒**；微调版 Native 准确率为 83.09%，耗时 5.96 秒。JoDD 精度持平略高，速度快了 **1.23 倍**。
- **MBPP**：JoDD 达到 **51.94%** 通过率，耗时 **2.07 秒**；微调版 Native 为 51.20%，耗时 2.51 秒，JoDD 快了 **1.21 倍**。
- CoDD 和 tensor train 在同样的适配骨干和调度策略下，都没有改善相对基线的质量—效率前沿，而 JoDD 在数学、代码和文本三类任务上同时保持优势。

数学和代码恰恰是每步多抽几个 token 最容易“互相打架”的场景，这组结果说明 reveal-all 训练出的局部协调能力确实能迁移到非固定调度的自适应解码上。

## 实验四：人类盲评与生成样例

外部模型 NLL 更低，人读起来真的更好吗？作者在 iLLaDA 8B 上做了一场 LLM arena 式的双盲人类偏好研究。

具体设置是：评审阅读 prompt 和两段续写各自的前 60 个词，选出更好的一段或判平局。研究共有 **16 位匿名盲审评审**，完成 **320 次两两比较**（每对模型组合约 21–22 次），平局计半胜。区间估计使用 100,000 次对内（within-pair）bootstrap 重采样。

生成参数和预算如下：在 100 个 prompt 上采样（$T=0.85$，top-$p=0.95$，32-token 窗口，共生成 128 token）。JoDD 用 32 次调用（耗时 1.56 秒）；finetuned Native 分别用 38 次（1.58 秒，与 JoDD 时间匹配）、64 次（2.64 秒，约为 JoDD 的 $1.7\times$）和 128 次（5.03 秒，约为 JoDD 的 $3.2\times$）；CoDD 用 25 次（1.57 秒），tensor train 用 27 次（1.57 秒）。

下面的汇总表中，Preference 为该模型与其余对手两两比较后、对各对手等权平均的偏好得分（平局计半胜），Wins / Ties / Losses 是该模型在所有比较中的总胜/平/负场次：

| 模型 | 调用次数 | 时间 (s) | 平均偏好率 (%) | Wins | Ties | Losses |
| --- | --- | --- | --- | --- | --- | --- |
| Finetuned Native | 128 | 5.03 | 91.5 | 94 | 8 | 5 |
| **Joint discrete diffusion** | **32** | **1.56** | **67.3** | **61** | **21** | **24** |
| Finetuned Native | 64 | 2.64 | 56.7 | 50 | 19 | 36 |
| Finetuned Native | 38 | 1.58 | 29.0 | 13 | 36 | 58 |
| Tensor train | 27 | 1.57 | 28.9 | 16 | 31 | 62 |
| CoDD | 25 | 1.57 | 26.7 | 14 | 29 | 63 |

![人类对文本续写的偏好](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Joint-Discrete-Diffusion/figures/human_preference.png)

> 图解：A 图为对每个对手等权平均后的偏好率，下方标注对应生成耗时（误差棒为跨比较的 95% 置信区间）；B 图为行模型相对列模型的两两偏好矩阵；C 图为 JoDD 相对各基线的偏好率，橙色为全部评审的结果，灰色为每次剔除一位评审后的结果（检验是否被个别评审主导）。平局计半胜，表中 Native 指 Finetuned Native。

关键发现非常直接：

- 在 **相同生成耗时** 下，评审偏好 JoDD 胜过全部三个基线：相对 finetuned Native 偏好率 **79%**，相对 CoDD **88%**，相对 tensor train **86%**。
- 即使让 finetuned Native 多花约 1.7 倍时间（64 次调用，2.64 秒对 1.56 秒），评审仍然以 **69%** 的偏好率更喜欢 JoDD。
- 把任意一位评审的数据整组剔除后，上述四项偏好依然全部高于 50%，说明结果不是靠个别评审口味撑起来的。
- 只有当 finetuned Native 把计算预算拉到 JoDD 的 **3.2 倍**（128 次调用、5.03 秒）时，它才反过来以 **86%** 的偏好率压过 JoDD。

定性样例也能直观看出差别。下面给出 iLLaDA 8B 在温度 1.0 下、共享同一个 32-token prompt 时各方法生成的前 80 个词（原文摘录）：

| 方法 | 步数 | 续写内容（前 80 词摘录） |
| --- | --- | --- |
| Prompt | — | A lot of school subjects teach students to seek out "The Right Answer." But when we engage in a creative project, "The Right Answer" doesn't |
| Native | 64 | always exist. Thus we give students a E, E & Execution. , Every practice in coaching is an imaginative alchemy, Discipline is not learning is a "EvaL Itsp", yet at the same time it can also be. It can become \`evil' when we deny creative freedom and force iron-fast ideations upon ourselves and others. It crystalises thought, can't be said to be good to creativity. But we service the curiosity of students, we show people what interests open their minds ... |
| CRF independent marginals | 32 | exist. To understand the focus, no clearly need a few parts: Every practice you engage in affects and will eventually affect others. " I sent a word, who set itself free" Last week we spoke about how we naturally respond to fighting against "evil," but we also naturally respond to retracting our energy back into ourselves. People want calmness, stability, a firmness. When they respond to our waywardness we will likely recede. Perhaps we can invite out money of their ... |
| Joint discrete diffusion | 32 | exist. A good project will challenge and stimulate our students, prompting them to stretch towards a deeper understanding. In an artistic project, there won't be "The Right Solution." When you mix the subjects of learning, the result will be even more absorbing and engaging. We know that teaching a subject by using art or design is a powerful match. But that mix needs to be carefully balanced and that creativity and technical skills, starting with writing, needs to be infused. ... |

可以看到，64 步 Native 出现了明显的乱码式拼接（如 `a E, E & Execution` 和 `"EvaL Itsp"`），32 步的 CRF 独立边缘虽然局部通顺但话题跳跃较快，而 32 步 JoDD 的续写紧扣“creative project 没有唯一正确答案”的语义展开，逻辑衔接自然得多。

## 总结与展望

JoDD 用一个约 10 万参数的小 CRF 头和 reveal-all 目标，把离散扩散“每步独立采样”的短板变成了可精确求解、可跨预算复用的联合分布问题。回顾全文，最值得带走的要点是：

- **结构轻且推断精确**：冻结骨干不动，在相邻 token 间加低秩非负成对因子（概率空间秩 17/65），借助前向—后向算法在全词表上精确归一化、求边缘和联合采样，复杂度对词表大小是线性的。
- **训练目标比结构更关键**：部分揭示下成对监督强度按 $r^2$ 衰减（有紧界、Fisher 信息与 Lean 4 证明支撑），reveal-all 一次给全部缺失 token 打分并去掉对固定步数的依赖，是一个头通吃所有解码预算的前提。
- **实证收益扎实且归因干净**：四个冻结骨干在步数减半时以 1.84–1.91× 吞吐跑赢两倍步数的 Native；熵匹配、同参数量因子化 adapter 以及 CRF 独立边缘对照共同证明，收益既来自更好的边缘，也来自真正的协调采样。
- **分工清晰、跨域可用**：学到的依赖高度局部（相邻互信息约 1 bit，隔 3 个 token 降到约 0.007 bit），CRF 负责两次骨干调用之间的局部协调，骨干负责长程信息传播；单个 rank-64 共享头在 GSM8K 和 MBPP 上追平微调模型并快约 1.2 倍，人类盲评在匹配耗时内以 79%–88% 偏好率胜出。

局限也很明确：链式头对相隔较远的 token 协调能力有限，长程一致性依然需要更多骨干前向来支撑，而且更高效的生成同样伴随着扩散语言模型本身的有害或偏见输出风险；未来一个自然的方向是研究如何把局部链式协调与轻量的长程耦合机制组合起来，在更少的前向次数内保持全局一致。

> 本文参考自 [Joint Discrete Diffusion](http://arxiv.org/abs/2612.29437v1)