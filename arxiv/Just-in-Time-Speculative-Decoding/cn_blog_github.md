# JIT：边生成边学草稿器，提速 2.0–2.7 倍

大模型自回归解码逐 token 串行生成，投机解码（Speculative Decoding）虽然能用小草稿模型提议、大目标模型并行验证来加速，但主流高性能草稿模型必须为特定目标模型离线训练，模型一换就得重训。JIT（Just-in-Time）Speculative Decoding 给出的思路是：干脆不预训练草稿模型，而是把每次验证时目标模型顺手算出的隐藏特征当作监督信号，在当前这条回答里边生成边拟合一个核岭回归草稿器。它无需任何离线训练，拿到新目标模型即可使用，同时保持投机解码的精确采样分布。在 7 个参数量从 0.6B 到 70B 的目标模型、10 个数据集上，JIT 相对自回归解码取得 **2.0× 到 2.7×** 的平均加速，在所有目标模型上都超过了 PLD、SAM-D 等免训练方法，并能在长文本任务上追平甚至反超第三方训练的 EAGLE-3。

## 投机解码与动态草稿树：问题出在哪里

自回归语言模型把序列 $\mathbf{y}$ 在给定前缀 $\mathbf{x}$ 下的概率分解为逐位置条件概率的乘积：

$$
p(\mathbf{y} \mid \mathbf{x}) = \prod_{i=1}^{|\mathbf{y}|} p(\mathbf{y}_i \mid \mathbf{x} \oplus \mathbf{y}_{<i})
$$

其中 $\oplus$ 表示序列拼接。采样必须一个位置接一个位置进行，但模型本身却能对一整段位置并行打分。投机解码正是利用这种「串行采样难、并行验证易」的不对称性：草稿分布 $q$ 先提出候选，目标分布 $p$ 用一次前向传播同时评估多个候选。

单 token 的投机采样（Speculative Sampling）分三步，并且无论草稿模型好坏，最终返回的 token 都严格服从目标分布 $p$：

1. 从草稿分布采样候选 token：$\hat{y} \sim q(\cdot \mid \mathbf{x})$。
2. 以 $\min(1, p(\hat{y} \mid \mathbf{x}) / q(\hat{y} \mid \mathbf{x}))$ 的概率接受 $\hat{y}$。
3. 若拒绝，则按下面的调整分布重新采样一个 token：

$$
\frac{\max(0, p(y \mid \mathbf{x}) - q(y \mid \mathbf{x}))}{\sum_{y' \in V} \max(0, p(y' \mid \mathbf{x}) - q(y' \mid \mathbf{x}))}
$$

实际使用时，草稿模型一次自回归生成 $\gamma$ 个 token，目标模型在一次前向中算出 $\gamma + 1$ 个条件分布，从前往后依次验证。保留最长接受前缀，在第一个被拒绝的位置用调整分布采样一个 **bonus token**；如果全部接受，则在草稿末尾从目标分布补采样一个 token。因此一次目标模型前向可以产出 1 到 $\gamma + 1$ 个 token。衡量草稿质量的核心指标是 **平均接受长度** $\tau$，即每次目标模型前向平均产出的 token 数。

### EAGLE-2 的动态草稿树与多轮验证

EAGLE-2 把单链草稿推广为按前缀动态构建的草稿树，树深为 $\gamma$，根节点是前缀最后一个 token $x_n$。构建分两个阶段：

- **生长候选树**：从根出发按层做宽度为 $b$、深度为 $\gamma$ 的束搜索，用草稿模型给分支打分，每层只扩展价值最高的 $b$ 个节点。
- **裁剪草稿树**：从候选树中挑出价值最高的 $m$ 个节点组成最终草稿树。因为节点价值是路径概率的连乘，每个因子不超过 1，所以子节点价值不会高于父节点；平局时优先保留浅层节点，选出的 $m$ 个节点天然连成一棵树。

节点用 Gorn 地址 $\mathbf{a} = \langle a_1, \dots, a_l \rangle$ 标识：$\langle 1, 2 \rangle$ 表示根的第 1 个孩子下面的第 2 个孩子。$\hat{y}(\mathbf{a})$ 是节点上的草稿 token，$\hat{\mathbf{y}}(\mathbf{a})$ 是从根到该节点路径上的草稿 token 序列（不含根）。

![Figure 1：动态草稿树构建示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Just-in-Time-Speculative-Decoding/figures/a_draft_tree.tex)

> 图解：以根 token「The」为例，设置束宽 $b=2$、深度 $\gamma=3$、草稿节点数 $m=5$。框内数字是草稿模型给出的分支概率（节点价值），灰色标注是 Gorn 地址。第 1 层保留并扩展 cat（0.60）和 dog（0.30）；第 2 层中 sat（0.42）、ran（0.15）进入草稿树，两个 0.12 的 is 被丢弃（虚线框）；第 2 层只有价值最高的两个节点继续扩展，因此产生 on（0.21）、down（0.13）、away（0.09）、home（0.03）四个第 3 层候选。最终粗绿边框围出的 5 个节点 cat、dog、sat、ran、on 组成草稿树，对应路径包括 $\langle 1, 1, 1 \rangle$ 和 $\langle 2, 1 \rangle$。

验证草稿树时，目标模型通过树注意力掩码（tree attention mask）做一次前向：每个草稿 token 只关注前缀和它在树上的祖先，从而并行算出所有节点的精确目标分布。随后用 SpecInfer 的多轮投机采样从根开始验证：在某个节点处，当前目标分布初始为 $p^{(1)}$，按草稿概率从高到低检查各个孩子；因为孩子是由前缀确定性给出的，提议分布可看作点质量 $\boldsymbol{\delta}_{\hat{y}}$，接受后进入该孩子继续验证，拒绝后把该 token 在当前目标分布中的概率置零并重新归一化，再检查下一个孩子。若所有孩子都被拒绝或当前节点是叶子，就从当前目标分布采样 bonus token。这套流程同样严格保持目标分布不变。当 $b=1$ 时，草稿树退化为草稿链。

### 现有草稿路线的三个痛点

把相关工作放在一起看，JIT 要补的缺口就很清楚了：

- **离线训练的草稿模型**：包括小型语言模型草稿器、Medusa 这类额外预测头、EAGLE / EAGLE-2 / EAGLE-3 / HASS 这类特征预测模型，以及 PARD 等并行多 token 草稿模型。它们都要针对特定目标模型在固定语料上离线训练，发布后还要另花算力训练；训练语料与真实推理回答在领域、长度上往往不一致，而且训练完成后参数固定，无法适应当前回答的主题和词汇。Online Speculative Decoding（OSD）虽然在部署后持续蒸馏，但它是在用户请求之间对历史 query 做梯度步，适应的是请求分布，而不是在一条回答内部逐验证步调整。
- **免训练的上下文复制方法**：PLD、Lookahead、Token Recycling、SAM-D 从提示词或已生成文本里复制 $n$-gram，REST 从语料库检索片段。它们不需要预训练，但只能提出与历史上下文完全匹配的片段，收益集中在重复性强的文本上，其中不少方法还只支持贪心解码；在 Spec-Bench 这类评测里增益有限。
- **小目标模型的特殊困难**：目标模型本身很小时，跑草稿模型、维护草稿树的额外开销可能把投机解码省下来的时间吃回去，已有实证研究指出这是投机解码最难生效的场景之一。

这篇文章的关键观察是：**投机解码的每一次验证，本身就在免费生产草稿模型的训练数据**。为了验证草稿，目标模型本来就要算出所有草稿位置的精确隐藏特征和下一 token 分布，这些结果直接丢掉太可惜。作者假设：预测一条回答的后续，用这条回答自身的数据比用别的回答更好。剩下的工程问题只有两个——在线更新必须足够便宜，且不能破坏投机采样的精确性。

## 核心方法：在目标模型的特征空间里做在线回归

### 预测隐藏特征，而不是直接预测 token

假设目标模型可以写成下面这种标准 Transformer 形式（embedding 表、decoder 特征提取、打分头三段式）：

$$
p(y \mid \mathbf{x}) \propto \exp f_{\text{head}}(\mathbf{f}_{\text{dec.}}(\mathbf{x}), y)
$$

其中 $\mathbf{f}_{\text{dec.}} : V^{*} \to \mathbb{R}^{h}$ 把前缀映射为最后一个位置的最后一层隐藏表示（下文称 feature），维度为 $h$；$f_{\text{head}} : \mathbb{R}^{h} \times V \to \mathbb{R}$ 是打分头（通常是语言模型头），$\mathbf{f}_{\text{emb}} : V \to \mathbb{R}^{h}$ 是 token embedding 表。只要目标模型符合这个结构，JIT 就能直接套用，不需要为目标模型额外训练任何参数。

和 EAGLE 一样，JIT 预测的是下一步的特征 $\mathbf{f}_{\text{dec.}}$，再借用目标模型自己的 $f_{\text{head}}$ 把特征转成词表上的草稿分布。为什么不直接预测 token？因为隐藏特征里已经编码了丰富的上下文几何信息，复用目标模型现成的打分头也省去了额外学一个分类器的成本。

草稿模型记为 $\mathbf{f}_{\text{draft}} : \mathbb{R}^{h} \times V \to \mathbb{R}^{h}$，输入是当前特征和刚确定的 token。为什么输入里必须带上 token？因为当前位置的隐藏特征表达的是「下一个 token 的概率分布」，而实际采样（或验证接受）下来的是哪一个具体 token，两者并不等价。把具体 token 喂回去，模型才知道这一条分支真正走了哪条路。

在上下文 $\mathbf{x} \in V^n$ 上，设最后一个 token 为 $x_n$，草稿树中地址 $\mathbf{a}$ 处的预测特征记为 $\widetilde{\mathbf{h}}(\mathbf{x}, \mathbf{a})$，递归定义如下：

$$
\widetilde{\mathbf{h}}(\mathbf{x}, \epsilon) \triangleq \mathbf{f}_{\text{draft}}\big(\mathbf{f}_{\text{dec.}}(\mathbf{x}_{<n}), x_n\big)
$$

$$
\widetilde{\mathbf{h}}(\mathbf{x}, \mathbf{a} \oplus i) \triangleq \mathbf{f}_{\text{draft}}\big(\widetilde{\mathbf{h}}(\mathbf{x}, \mathbf{a}), \hat{y}(\mathbf{a} \oplus i)\big)
$$

这里 $\epsilon$ 表示空地址（树根）。根节点的输入是目标模型在前缀末尾算出的真实特征 $\mathbf{f}_{\text{dec.}}(\mathbf{x}_{<n})$ 和已采样 token $x_n$；更深层节点则把父节点的预测特征和该分支的草稿 token 继续喂给 $\mathbf{f}_{\text{draft}}$。每个节点的草稿分布为：

$$
q(y \mid \mathbf{x}; \mathbf{a}) \propto \exp f_{\text{head}}\big(\widetilde{\mathbf{h}}(\mathbf{x}, \mathbf{a}), y\big)
$$

预测完特征后，仍然用背景部分介绍的动态草稿树算法（束搜索加 Top-$m$ 裁剪）生成草稿树。验证之后，目标模型给出每个草稿位置的真实特征 $\mathbf{h}(\mathbf{x}, \mathbf{a}) = \mathbf{f}_{\text{dec.}}(\mathbf{x} \oplus \hat{\mathbf{y}}(\mathbf{a}))$。

![Figure 2：目标模型结构与 JIT 草稿器的关系](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Just-in-Time-Speculative-Decoding/figures/f_target_model.tex)

> 图解：左侧蓝色模块是目标模型，token 序列 $x_1, x_2, \dots, x_{n-1}$ 经过 $\mathbf{f}_{\text{dec.}}$ 得到最后一个位置的隐藏特征，再由打分头 $f_{\text{head}}$ 给出分布并采样出 $x_n \sim p(\cdot \mid \mathbf{x}_{<n})$。右侧橙色模块是 JIT 的 $\mathbf{f}_{\text{draft}}$：它接收目标模型的隐藏特征和采样出的 token $x_n$，预测下一个位置的隐藏特征，再交给同一个 $f_{\text{head}}$ 得到树根处的草稿分布 $q(\cdot \mid \mathbf{x}; \epsilon)$。灰色方框表示对 $i \in [b]$ 条分支重复这一过程：把预测特征 $\widetilde{\mathbf{h}}$ 和草稿 token $\hat{y}(\langle i \rangle)$ 继续送入下一个 $\mathbf{f}_{\text{draft}}$，得到子节点的草稿分布 $q(\cdot \mid \mathbf{x}; \langle i \rangle)$。整套草稿生成只需要回归器做轻量计算，不需要额外的大模型前向。

### 为什么是「线性 + 高斯」的核岭回归

设 $\mathbf{h} \in \mathbb{R}^h$ 是隐藏特征，$y \in V$ 是 token，输入向量定义为二者的拼接（embedding 乘以缩放系数 $\beta > 0$）：

$$
z(\mathbf{h}, y) = \begin{bmatrix} \mathbf{h} \\ \beta \mathbf{f}_{\text{emb}}(y) \end{bmatrix} \in \mathbb{R}^{2h}
$$

给定特征映射 $\phi$，回归模型写作 $\mathbf{f}_{\text{draft}}(\mathbf{h}, y) = \mathbf{W}^{\top} \phi(z(\mathbf{h}, y))$。如果 $\phi$ 是恒等映射，就是普通线性回归。线性回归的致命弱点是：token 对特征的影响是一个固定的平移向量，不随上下文变化。但目标模型的隐藏状态是 token 和上下文一起过非线性层算出来的——「bank」接在「river」后面和接在「savings」后面，特征移动的方向显然不同。因此 JIT 必须使用非线性特征映射。

训练目标是最标准的 $\ell_2$ 正则最小二乘（ridge regression）：

$$
\min_{\mathbf{W}} \sum_{j=1}^{s} \|\mathbf{T}_j - \mathbf{W}^{\top} \phi(\mathbf{Z}_j)\|_2^2 + \lambda \|\mathbf{W}\|_{\mathrm{F}}^2
$$

其中 $\mathbf{Z}_j \in \mathbb{R}^{2h}$ 是输入，$\mathbf{T}_j \in \mathbb{R}^{h}$ 是目标特征，$\lambda > 0$ 是正则系数。作者不在原始参数空间 $\mathbf{W}$ 上求解，而是转到对偶空间，用核函数 $\kappa(\mathbf{z}, \mathbf{z}') = \phi(\mathbf{z})^{\top} \phi(\mathbf{z}')$ 把预测写成训练样本（原型）的加权和：

$$
\mathbf{f}_{\text{draft}}(\mathbf{h}, y) = \sum_{j=1}^{s} \mathbf{C}_j \, \kappa\big(\mathbf{Z}_j, z(\mathbf{h}, y)\big)
$$

对偶系数矩阵 $\mathbf{C} \in \mathbb{R}^{s \times h}$ 和核矩阵逆 $\mathbf{P} \in \mathbb{R}^{s \times s}$ 的闭式解为：

$$
\mathbf{C} = \mathbf{P}\mathbf{T}, \qquad \mathbf{P} = (\mathbf{D} + \lambda \mathbf{I})^{-1}
$$

其中 $\mathbf{D}_{j j'} = \kappa(\mathbf{Z}_j, \mathbf{Z}_{j'})$ 是训练输入两两之间的核矩阵，因为 $\mathbf{D} + \lambda \mathbf{I}$ 正定，离线初始化时可以用 Cholesky 分解稳定求逆。预测只需要 $\mathbf{C}$ 和当前输入与原型之间的核相似度，连 $\phi$ 本身都不用显式算出来。

具体使用的核函数是线性核与高斯核（RBF）之和：

$$
\kappa(\mathbf{z}, \mathbf{z}') = \mathbf{z}^{\top} \mathbf{z}' + \alpha \exp\!\left(-\frac{\|\mathbf{z} - \mathbf{z}'\|_2^2}{2\sigma^2}\right)
$$

线性部分保留全局的线性对应关系，高斯部分负责「上下文越像，token 的作用越相似」的局部非线性建模。$\alpha > 0$ 是幅度，$\sigma > 0$ 是带宽。

![Figure 3：线性回归与核回归对 token 作用的不同刻画](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Just-in-Time-Speculative-Decoding/figures/e_kernel.tex)

> 图解：左图示意线性回归的局限——无论前文是 river 还是 savings，加入 token bank 后特征都沿同一个灰色箭头平移相同向量。右图是目标模型的真实行为——在 river 语境下特征往一个方向移动（蓝色箭头向右下），在 savings 语境下往另一个方向移动（蓝色箭头向右上）。高斯核让回归权重随上下文相似度变化，从而能学到这种依赖上下文的非线性偏移。

## 在线优化闭环：训练对、精确低秩更新与双队列预算

有了回归器形式，接下来要回答三个工程问题：训练数据从哪来、每一步怎么不重算大矩阵、样本无限增长时怎么控制显存和耗时。

### 两类训练对：接受的和拒绝的都是真监督

每个训练对把「父位置特征 + 子 token」映射到「子位置的真实目标特征」，形式为：

$$
\big(z(\mathbf{h}_{\text{parent}}, \text{token}),\ \mathbf{h}_{\text{token}}\big) \in \mathbb{R}^{2h} \times \mathbb{R}^{h}
$$

JIT 区分两类样本，但两类样本的目标特征都是目标模型精确算出来的：

- **Accepted pairs（接受样本）**：落在真实生成前缀上的转移。对当前前缀 $\mathbf{x}$，每个已知特征的位置 $j \ge 2$ 给出 $\big(z(\mathbf{f}_{\text{dec.}}(\mathbf{x}_{<j}), x_j), \mathbf{f}_{\text{dec.}}(\mathbf{x}_{<j+1})\big)$。长度为 $n$ 的提示词在开局直接提供 $n - 1$ 个接受样本。
- **Rejected pairs（拒绝样本）**：草稿树上未被接受的边同样提供样本。一次验证会算出树根和全部 $m$ 个草稿节点的目标特征，因此树上任意一条从父节点到草稿 token 的边，其输入为父位置特征与草稿 token 的组合，输出为该节点的真实目标特征 $\mathbf{h}(\mathbf{x}, \mathbf{a})$。注意，被拒绝节点虽然不是最终序列的一部分，但目标模型是在它所在路径上下文下并行评估的，所以它对应的 $(\text{父特征}, \text{草稿 token}) \to \text{该位置真实特征}$ 依然是目标模型的一条真实转移。

如果一次验证接受了 $k$ 个草稿 token，总共会得到 $m + 1$ 个新样本：$k + 1$ 个接受样本（含树根对应的接受位置）和 $m - k$ 个拒绝样本。树深 $\gamma = 6$、节点数 $m = 59$ 时，一次验证能白捡约 60 条监督数据，而其中大多数是拒绝样本。

![Figure 4：验证后的训练样本提取](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Just-in-Time-Speculative-Decoding/figures/d_pairs.tex)

> 图解：灰色节点 $x_{n-2}, x_{n-1}, x_n$ 属于已有序列（提示词与更早步骤）。本次草稿树有 $m=5$ 个节点 a、b、c、d、e，其中 a 和 d 被接受（绿色粗实线路径），k=2。每条边都产出一个样本：绿色实线边给出 $k+1=3$ 个接受样本（含前缀进入树根的边），红色虚线边给出 $m-k=3$ 个拒绝样本（如 $x_n \to b$、$a \to c$、$b \to e$）。拒绝样本的目标特征由本次验证的目标模型前向精确给出，不需要额外跑一次模型。

### 闭式解的增量更新：只反演小矩阵

每次验证后，回归器要加入 $k_{\text{new}} = m + 1$ 个新样本，并为了控制在预算 $\omega$ 内而遗忘 $r$ 个最老样本。如果每次都用 $\mathbf{P} = (\mathbf{D} + \lambda \mathbf{I})^{-1}$ 从头求逆，每步都要做一次 $O(s^3)$ 量级的矩阵分解。作者沿用 Kernel Recursive Least Squares（KRLS）处理新增样本、再用其滑动窗口变体处理遗忘样本，直接在上一步的 $\mathbf{P}, \mathbf{C}$ 上做低秩修正。

设当前有 $s$ 个样本，输入和输出堆叠为 $\mathbf{Z} \in \mathbb{R}^{s \times 2h}$、$\mathbf{T} \in \mathbb{R}^{s \times h}$，新样本为 $\mathbf{Z}_{\text{new}} \in \mathbb{R}^{k_{\text{new}} \times 2h}$、$\mathbf{T}_{\text{new}} \in \mathbb{R}^{k_{\text{new}} \times h}$。先算两个交叉核矩阵：

$$
\mathbf{D}_{\times, j i} = \kappa(\mathbf{Z}_j, \mathbf{Z}_{\text{new}, i}), \qquad \mathbf{D}_{\text{new}, i i'} = \kappa(\mathbf{Z}_{\text{new}, i}, \mathbf{Z}_{\text{new}, i'})
$$

其中 $\mathbf{D}_{\times} \in \mathbb{R}^{s \times k_{\text{new}}}$，$\mathbf{D}_{\text{new}} \in \mathbb{R}^{k_{\text{new}} \times k_{\text{new}}}$。加入新样本后，正则化核矩阵变成分块矩阵：

$$
\begin{bmatrix}
\mathbf{D} + \lambda \mathbf{I} & \mathbf{D}_{\times} \\
\mathbf{D}_{\times}^{\top} & \mathbf{D}_{\text{new}} + \lambda \mathbf{I}
\end{bmatrix}
$$

利用分块高斯消元，左上角块的逆就是已有的 $\mathbf{P}$，唯一还需要新求逆的是右下角关于 $\mathbf{D} + \lambda \mathbf{I}$ 的 Schur 补 $\mathbf{M} \in \mathbb{R}^{k_{\text{new}} \times k_{\text{new}}}$。定义 $\mathbf{M}$、预测误差 $\mathbf{E}$ 和辅助矩阵 $\mathbf{U}$：

$$
\mathbf{M} = \mathbf{D}_{\text{new}} + \lambda \mathbf{I} - \mathbf{D}_{\times}^{\top} \mathbf{P} \mathbf{D}_{\times}, \qquad
\mathbf{E} = \mathbf{T}_{\text{new}} - \mathbf{D}_{\times}^{\top} \mathbf{C}
$$

$$
\mathbf{U} = \begin{bmatrix} \mathbf{P}\mathbf{D}_{\times} \\ -\mathbf{I} \end{bmatrix} \in \mathbb{R}^{(s + k_{\text{new}}) \times k_{\text{new}}}
$$

因为原扩展矩阵正定，$\mathbf{M}$ 也正定可逆。把旧的 $\mathbf{P}, \mathbf{C}$ 用零块补齐成 $\bar{\mathbf{P}}, \bar{\mathbf{C}}$，加入新样本后的解为：

$$
\mathbf{P}' = \bar{\mathbf{P}} + \mathbf{U}\mathbf{M}^{-1}\mathbf{U}^{\top}, \qquad
\mathbf{C}' = \bar{\mathbf{C}} - \mathbf{U}\mathbf{M}^{-1}\mathbf{E}
$$

可以看到，每加入一批新样本，矩阵变化只是一个秩为 $k_{\text{new}}$ 的修正，唯一要求的逆是 $k_{\text{new}} \times k_{\text{new}}$ 的小矩阵 $\mathbf{M}$（$m=59$ 时仅为 $60 \times 60$）。

再看遗忘操作。设要删掉最老的 $r$ 个样本，把保留样本下标记为 $\mathrm{k}$、遗忘样本下标记为 $\mathrm{r}$。取出 $\mathbf{P}'$ 中对应遗忘样本的列块 $\mathbf{G}$ 和其右下角主子块 $\mathbf{G}_{\mathrm{r}}$（$r \times r$ 正定矩阵），以及 $\mathbf{C}'$ 对应遗忘行的块 $\mathbf{H} = \mathbf{C}'_{\mathrm{r}}$。遗忘后的更新为：

$$
\mathbf{P} \leftarrow \mathbf{P}' - \mathbf{G}\mathbf{G}_{\mathrm{r}}^{-1}\mathbf{G}^{\top}, \qquad
\mathbf{C} \leftarrow \mathbf{C}' - \mathbf{G}\mathbf{G}_{\mathrm{r}}^{-1}\mathbf{H}
$$

更新后在保留样本对应的行列上，恰好是只由保留样本拟合出的精确解；在遗忘样本对应的行列上，结果严格等于零，随后直接把这些全零的行列删掉、把新输入追加进 $\mathbf{Z}$ 即可。

更妙的是，计算 $\mathbf{G}$ 和 $\mathbf{H}$ 根本不需要真的先把 $\mathbf{P}'$ 和 $\mathbf{C}'$ 完整物化出来，可以直接复用加样本那一步的 $\mathbf{U}, \mathbf{M}^{-1}, \mathbf{E}$：

$$
\mathbf{G} = \bar{\mathbf{P}}_{\mathrm{r}}^{\top} + \mathbf{U}\mathbf{M}^{-1}\mathbf{U}_{\mathrm{r}}^{\top}, \qquad
\mathbf{H} = \bar{\mathbf{C}}_{\mathrm{r}} - \mathbf{U}_{\mathrm{r}}\mathbf{M}^{-1}\mathbf{E}
$$

把两式代回去，「加新 + 忘旧」合并成一次更新：

$$
\mathbf{P} \leftarrow \bar{\mathbf{P}} + \mathbf{U}\mathbf{M}^{-1}\mathbf{U}^{\top} - \mathbf{G}\mathbf{G}_{\mathrm{r}}^{-1}\mathbf{G}^{\top}
$$

$$
\mathbf{C} \leftarrow \bar{\mathbf{C}} - \mathbf{U}\mathbf{M}^{-1}\mathbf{E} - \mathbf{G}\mathbf{G}_{\mathrm{r}}^{-1}\mathbf{H}
$$

这是一次秩为 $k_{\text{new}} + r$ 的修正。每步只需读写 $\mathbf{P}$ 和 $\mathbf{C}$ 各一次，求逆对象只有 $k_{\text{new}} \times k_{\text{new}}$ 的 $\mathbf{M}$ 和 $r \times r$ 的 $\mathbf{G}_{\mathrm{r}}$。这个设计聪明的地方在于：更新成本只跟树的大小 $m$ 和预算内的删除量 $r$ 有关，而不会因为回答生成到几千上万 token 就不断膨胀。

![Figure 5：P 矩阵的加新与遗忘低秩修正](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Just-in-Time-Speculative-Decoding/figures/g_update.tex)

> 图解：左侧灰色方阵是补零后的 $\bar{\mathbf{P}}$，上方红色条带是 $r$ 个待遗忘样本对应的行列，下方浅色窄条是 $k_{\text{new}}$ 个新样本扩展出的行列位置。中间橙色项 $\mathbf{U}\mathbf{M}^{-1}\mathbf{U}^{\top}$ 是秩为 $k_{\text{new}}$ 的修正，把新样本加进解里；右侧红色项 $-\mathbf{G}\mathbf{G}_{\mathrm{r}}^{-1}\mathbf{G}^{\top}$ 是秩为 $r$ 的修正，消除遗忘样本的影响。最右得到新的 $\mathbf{P}$：保留和新样本行列构成精确解，遗忘样本对应的行列变为全零（图中标 $\mathbf{0}$），随后被裁掉。

附录给出的推导保证了这不是近似更新，而是严格的精确闭式更新。核心依据有两点：

1. **核技巧与表示定理**：设 $\boldsymbol{\Phi} \in \mathbb{R}^{s \times d_\phi}$ 堆叠特征映射行向量，则 $\mathbf{D} = \boldsymbol{\Phi}\boldsymbol{\Phi}^{\top}$。岭回归原始解 $\mathbf{W} = (\boldsymbol{\Phi}^{\top}\boldsymbol{\Phi} + \lambda\mathbf{I})^{-1}\boldsymbol{\Phi}^{\top}\mathbf{T}$ 通过交换矩阵乘法顺序可改写为 $\mathbf{W} = \boldsymbol{\Phi}^{\top}(\mathbf{D} + \lambda\mathbf{I})^{-1}\mathbf{T} = \boldsymbol{\Phi}^{\top}\mathbf{P}\mathbf{T} = \boldsymbol{\Phi}^{\top}\mathbf{C}$，于是预测 $\mathbf{W}^{\top}\phi(\mathbf{z}) = \mathbf{C}^{\top}\mathbf{D}_{\times}(\mathbf{z})$。由表示定理（representer theorem），即便 $\phi$ 映射到无穷维空间，该对偶形式依然成立。
2. **加样本用 Schur 补、删样本用主子块消元**：加样本时直接验证 $\mathbf{K}'(\bar{\mathbf{P}} + \mathbf{U}\mathbf{M}^{-1}\mathbf{U}^{\top}) = \mathbf{I}$ 即可，其中 $\mathbf{K}'$ 是扩展后的正则化核矩阵，交叉项会被 $\mathbf{M}$ 的定义精确抵消。删样本时把 $\mathbf{P}$ 按保留块 $\mathrm{k}$ 和遗忘块 $\mathrm{r}$ 分块，由 $\mathbf{K}\mathbf{P} = \mathbf{I}$ 的 $(\mathrm{k}, \mathrm{r})$ 块关系 $\mathbf{K}_{\mathrm{k}\mathrm{r}} = -\mathbf{K}_{\mathrm{k}\mathrm{k}}\mathbf{P}_{\mathrm{k}\mathrm{r}}\mathbf{P}_{\mathrm{r}\mathrm{r}}^{-1}$ 代入 $(\mathrm{k}, \mathrm{k})$ 块，可得 $\mathbf{K}_{\mathrm{k}\mathrm{k}}(\mathbf{P}_{\mathrm{k}\mathrm{k}} - \mathbf{P}_{\mathrm{k}\mathrm{r}}\mathbf{P}_{\mathrm{r}\mathrm{r}}^{-1}\mathbf{P}_{\mathrm{r}\mathrm{k}}) = \mathbf{I}$。而 $\mathbf{P} - \mathbf{G}\mathbf{G}_{\mathrm{r}}^{-1}\mathbf{G}^{\top}$ 的保留主子块正好就是这个 Schur 补。先加后忘依次复合，就严格得到保留样本与新样本集合上的闭式解 $\mathbf{P} = \mathbf{K}^{-1}$、$\mathbf{C} = \mathbf{K}^{-1}\mathbf{T}$。

投机采样的精确性也完全不受影响：回归器只在两次投机步之间更新，某一步的草稿分布在开始验证前已经固定。只要草稿分布 $q$ 在验证期间不变，接受-拒绝规则和 bonus token 分布就保证最终 token 服从目标分布 $p$，与 $q$ 怎么训练、训练得好不好无关。

### 双 FIFO 队列：给接受样本留出长程记忆

回归器最多保留 $\omega$ 个样本（固定预算思想来自 Forgetron 和 Fixed-Budget Kernel Recursive Least Squares）。预算满了之后，每加一批就得删同样数量的一批，删谁非常关键：

- 接受样本每一步大约只增加 1 个（沿最终前缀一个位置一个样本），它们代表已经确定的长程上下文，价值是长程的。
- 拒绝样本每一步要增加 $m - k$ 个，数量远多于接受样本（正文消融估算约为 10 倍），它们主要刻画当前位置附近有哪些替代分支，价值偏局部。

如果两类样本共用一个先进先出队列，海量拒绝样本会迅速把接受样本挤出去，模型只能记住最近几百个位置里被接受的那条路。因此 JIT 为两类样本各设一个先进先出（FIFO）队列，配额为：

$$
s_{\text{accepted}} \le \frac{\omega}{2}, \qquad s_{\text{rejected}} \le \omega - s_{\text{accepted}}
$$

这样接受队列始终覆盖最近约 $\omega / 2$ 个真实生成位置，拒绝样本用完剩余空间。如果提示词产生的接受样本超过 $\omega / 2$，只用最后 $\omega / 2$ 个来初始化拟合。更新过程中样本数最多暂时达到 $\omega + k_{\text{new}}$，步间严格不超过 $\omega$，内存和单步开销都不会随回答长度继续增长。

### 超参数与数值精度细节

论文所有实验统一使用 $\lambda = 100$、预算 $\omega = 2h$（这两个值只在 Qwen3-0.6B 和少量提示词上小规模扫过一次，之后对所有模型固定不变）。其余三个尺度参数 $\beta, \sigma, \alpha$ 在每次生成开始时根据提示词算一次，之后保持固定。

- **Token 缩放 $\beta$**：目标模型的 embedding 数值量级远小于隐藏特征量级，不缩放的话，岭正则会把 token 输入对应的权重压没，回归器直接忽略 token。因此令缩放后的平均平方范数与特征的平均平方范数对齐：

$$
\beta^2 = \frac{\frac{1}{n}\sum_{i=1}^{n} \|\mathbf{f}_{\text{dec.}}(\mathbf{x}_{<i+1})\|_2^2}{\frac{1}{|V|}\sum_{y \in V} \|\mathbf{f}_{\text{emb}}(y)\|_2^2}
$$

- **带宽 $\sigma$ 与幅度 $\alpha$**：设提示词提供 $n-1$ 个输入样本 $\mathbf{Z}_j$，均值为 $\bar{\mathbf{z}}$，令 $\sigma^2 = \frac{1}{n-1}\sum_{j=1}^{n-1}\|\mathbf{Z}_j - \bar{\mathbf{z}}\|_2^2$，$\alpha = \frac{1}{n-1}\sum_{j=1}^{n-1}\|\mathbf{Z}_j\|_2^2$。这两个值在生成过程中锁定不变，因为它们一旦改变，核矩阵 $\mathbf{D}$ 的每个元素都会变，$\mathbf{P}$ 就得从头重算。

最后一个容易踩坑的实现细节是 **必须用 float64 计算回归器更新**。核矩阵的特征值衰减很快，矩阵求逆在数值上条件较差；如果用 float32，舍入误差会在一两千个样本后破坏 $\mathbf{M}$ 的正定性，导致更新公式失效。代价是 float64 的 $\mathbf{P}$ 是 $\omega \times \omega$ 矩阵，在 $\omega = 2h$ 时显存占用随隐藏维度 $h$ 的平方增长，这一点作者在局限部分也明确承认了。

## 实验设计：7 个目标模型、10 个数据集与统一实现

实验在 **采样（sampling）** 设定下进行，而不是只看贪心解码，所有参与对比的方法在采样下都保持精确分布。数据集分两组：

- **短文本组**：Spec-Bench 的 6 个任务（每个 80 条提示词）——多轮对话 MT-Bench、翻译 WMT14、摘要 CNN/DM、问答 NQ、数学推理 GSM8K、检索增强生成 RAG（NQ 问题配 DPR 检索段落）；再加代码生成 HumanEval 的 164 条提示词。MT-Bench 的两轮作为两条独立提示词处理，每轮重新拟合回归器。这一组生成到 1024 token 停止（沿用 Spec-Bench 设定）。
- **长推理组**：竞赛数学与编程推理——从 MATH-500 均匀抽 80 题、AIME 2024 与 2025 共 60 题、LiveCodeBench（2025 年 1–4 月比赛）175 题。生成直到出现结束符或达到 16,384 个新 token。

目标模型共 7 个，全部为推理模型，在所有数据集上都会进行思考（thinking）：

- 有公开训练草稿模型的 3 个：Qwen3-8B（第三方 EAGLE 和 EAGLE-3 checkpoint）、Qwen3-32B（第三方 EAGLE-3 checkpoint）、DeepSeek-R1-Distill-Llama-8B（官方 EAGLE-3 checkpoint）。
- 没有公开草稿模型的 3 个：SmolLM3-3B、Phi-4-reasoning-plus（14B）、DeepSeek-R1-Distill-Llama-70B。
- 小模型代表：Qwen3-0.6B，用来检验草稿开销会不会吞掉加速收益。

基线配置如下：EAGLE-2 和 EAGLE-3 分别在各自评测深度 $\gamma = 6$ 和 $\gamma = 8$ 下使用训练好的草稿模型；SpS（原始 Speculative Sampling）用 Qwen3-0.6B 当草稿模型，$\gamma = 6$，只用于 Qwen3 系列目标。这三者以及 JIT 都用同一套动态草稿树构建参数：$b = 10$、$m = 59$。免训练基线 PLD 复制最后 $n \le 3$ 个 token 的最早匹配片段、最多 10 个草稿 token；SAM-D 用自动机匹配当前提示词和响应的最长后缀（去掉其静态语料和辅助草稿模型），两者都是单链式复制，配合各自设定运行。JIT 测试 $\gamma \in \{4, 6, 8\}$。

采样温度使用各模型官方生成配置：Phi-4-reasoning-plus 为 0.8，其余模型为 0.6，不加 top-$k$ 和 top-$p$ 截断；提示词使用各模型 chat template，不额外加系统提示词，GSM8K、MATH-500、AIME 末尾加 DeepSeek-R1 推荐的思维链指令。

实现与指标口径也值得留意，因为不同论文的「加速比」经常不可直接比较：

- 所有方法共用同一份不带编译、不带 CUDA Graph 的 PyTorch 目标模型与验证实现，基线的草稿部分遵循官方实现。目标模型以 bfloat16 运行在 H100 上，batch size 为 1：14B 及以下用 1 张 GPU，Qwen3-32B 用 2 张，70B 用 4 张。
- 墙钟时间从该轮 prefill 开始计到最后一个 token 结束。单条提示词吞吐为「新 token 数 / 墙钟时间」，某方法在某数据集上的加速比是其平均吞吐与自回归平均吞吐之比。
- 平均接受长度 $\tau$ 统计 prefill 之后每次目标模型前向平均产出的 token 数，包含被接受的草稿 token 和 bonus token。
- 额外在带 CUDA Graph 优化的服务引擎 **SGLang** 中验证了实用性：实现 JIT 并与 SGLang 自带 EAGLE-3 对比。此时 JIT 用预算 $\omega = h$，并在对应目标模型 EAGLE-3 checkpoint 的 32k 草稿词表上起草稿，测试 MT-Bench、HumanEval、MATH-500、AIME 四个数据集。

## 主实验结果：全面压制免训练基线，长文本越写越准

先看 10 个数据集平均后的总览。在 $\gamma = 6$ 时，JIT 在 Qwen3-8B 上平均加速 **2.71×**，在 DeepSeek-R1-Distill-Llama-70B 上 **2.67×**，在 Qwen3-32B 上 **2.61×**，在 Qwen3-0.6B 上 **2.59×**，在没有公开草稿模型的 SmolLM3-3B 上 **2.52×**，在 R1-Distill-Llama-8B 上 **2.21×**，在最难提速的 Phi-4-reasoning-plus 上也有 **2.00×**。相比之下，PLD 和 SAM-D 在各模型上的平均加速大致只有 1.2×–1.5×（Phi-4-reasoning-plus 上 PLD 仅 1.20×）。

![Figure 6：各方法在 7 个目标模型上的平均加速比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Just-in-Time-Speculative-Decoding/figures/j_speedup_bars.tex)

> 图解：横轴是 7 个目标模型（依次为 Qwen3-8B、DeepSeek-R1-Distill-Llama-8B、Qwen3-32B、Qwen3-0.6B、SmolLM3-3B、Phi-4-reasoning-plus、DeepSeek-R1-Distill-Llama-70B），纵轴是相对自回归解码的加速倍数（刻度为 $\times 1, \times 2, \times 3$），数值为 10 个数据集加速比的均值。带纹理的柱子表示使用预训练草稿模型的方法（Offline：SpS、EAGLE-2、EAGLE-3），纯色柱子表示不需要预训练草稿模型的方法（Online：PLD、SAM-D、JIT），虚线为 $\times 1$ 基准线。橙色 JIT 柱在所有模型上都远高于 PLD 和 SAM-D，在 Qwen3-8B 上达 2.71；Qwen3-8B 上官方/第三方预训练草稿 EAGLE-3 均值为 2.80，略高于 JIT，而 SpS 在 Qwen3-8B 上只有 0.87，反而比自回归还慢。

下面把原论文主结果表按目标模型完整列出。每个单元格的格式为 **加速比（平均接受长度 $\tau$）**，加速比加粗表示该目标模型在该数据集上的最高值；缺失的基线用「—」表示（例如只有 Qwen3 系列能跑 Qwen3-0.6B 草稿的 SpS）。框线免训练组即 PLD、SAM-D 与 JIT。

### Qwen3-8B

| 方法 | MT-Bench | WMT14 | CNN/DM | NQ | GSM8K | RAG | HumanEval | MATH-500 | AIME | LCB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SpS | 0.81 (5.56) | 0.88 (5.69) | 0.79 (4.86) | 0.77 (5.40) | 0.95 (6.33) | 0.76 (5.33) | 0.90 (6.26) | 1.00 (6.47) | 0.90 (6.38) | 0.90 (6.17) |
| EAGLE-2 | 2.09 (3.02) | 2.37 (3.19) | 2.34 (3.01) | 2.28 (3.10) | 2.39 (3.24) | 2.35 (3.37) | 2.04 (2.89) | 1.98 (2.68) | 1.35 (2.49) | 1.43 (2.39) |
| EAGLE-3 | **2.96** (4.51) | 2.61 (3.89) | 2.67 (3.92) | **2.99** (4.49) | **3.33** (4.91) | **3.08** (4.61) | **3.11** (4.83) | 2.58 (4.27) | 2.17 (4.21) | 2.46 (4.29) |
| PLD | 1.36 (1.49) | 1.58 (1.56) | 1.40 (1.31) | 1.46 (1.70) | 1.57 (1.69) | 1.39 (1.48) | 1.48 (1.69) | 1.47 (1.70) | 1.28 (1.77) | 1.33 (1.72) |
| SAM-D | 1.42 (1.51) | 1.58 (1.56) | 1.42 (1.32) | 1.43 (1.43) | 1.62 (1.75) | 1.39 (1.45) | 1.54 (1.75) | 1.48 (1.76) | 1.34 (1.84) | 1.36 (1.79) |
| JIT ($\gamma=4$) | 2.62 (3.68) | 2.95 (3.70) | **2.71** (3.27) | 2.69 (3.57) | 2.87 (4.02) | 2.48 (3.58) | 2.60 (4.06) | 2.32 (4.10) | 2.30 (4.20) | 2.51 (4.24) |
| JIT ($\gamma=6$) | 2.62 (4.06) | **3.04** (4.06) | 2.64 (3.39) | 2.67 (4.43) | 2.95 (4.48) | 2.52 (3.83) | 2.72 (4.58) | **2.78** (4.65) | **2.49** (4.82) | **2.64** (4.82) |
| JIT ($\gamma=8$) | 2.52 (4.10) | 2.93 (4.11) | 2.51 (3.47) | 2.58 (4.33) | 2.84 (4.63) | 2.40 (3.89) | 2.68 (4.95) | 2.67 (4.76) | 2.43 (5.02) | 2.62 (5.06) |

### DeepSeek-R1-Distill-Llama-8B

| 方法 | MT-Bench | WMT14 | CNN/DM | NQ | GSM8K | RAG | HumanEval | MATH-500 | AIME | LCB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EAGLE-3 | **3.54** (5.52) | **2.70** (4.51) | **2.92** (4.73) | **2.80** (4.76) | **3.75** (6.44) | **2.91** (4.93) | **3.42** (5.82) | **3.78** (6.49) | **2.74** (6.03) | **2.52** (5.15) |
| PLD | 1.50 (1.52) | 1.38 (1.41) | 1.35 (1.30) | 1.28 (1.28) | 1.47 (1.55) | 1.30 (1.31) | 1.37 (1.61) | 1.37 (1.71) | 1.09 (1.71) | 1.10 (1.66) |
| SAM-D | 1.51 (1.54) | 1.46 (1.43) | 1.36 (1.29) | 1.38 (1.53) | 1.46 (1.56) | 1.33 (1.36) | 1.40 (1.62) | 1.33 (1.78) | 1.11 (1.78) | 1.10 (1.69) |
| JIT ($\gamma=4$) | 2.46 (3.57) | 2.43 (3.38) | 2.26 (3.17) | 2.17 (3.15) | 2.55 (3.84) | 2.22 (3.27) | 2.32 (3.92) | 2.46 (4.04) | 1.90 (4.06) | 1.93 (4.03) |
| JIT ($\gamma=6$) | 2.32 (4.04) | 2.22 (3.56) | 2.09 (3.31) | 2.04 (3.28) | 2.53 (4.25) | 2.08 (3.41) | 2.31 (4.46) | 2.50 (4.53) | 2.02 (4.59) | 1.99 (4.54) |
| JIT ($\gamma=8$) | 2.33 (4.03) | 2.23 (3.67) | 2.03 (3.32) | 1.90 (3.20) | 2.45 (4.37) | 2.03 (3.97) | 2.26 (4.61) | 2.41 (4.72) | 1.98 (4.76) | 1.97 (4.73) |

### Qwen3-32B

| 方法 | MT-Bench | WMT14 | CNN/DM | NQ | GSM8K | RAG | HumanEval | MATH-500 | AIME | LCB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SpS | 1.55 (5.07) | 1.71 (5.25) | 1.38 (4.48) | 1.41 (4.82) | 1.84 (6.04) | 1.47 (4.81) | 1.64 (5.61) | 1.81 (6.22) | 1.71 (6.09) | 1.44 (5.61) |
| EAGLE-3 | 1.78 (2.76) | 1.63 (2.54) | 1.54 (2.31) | 1.66 (2.58) | 2.11 (3.05) | 1.79 (2.52) | 1.92 (2.88) | 2.19 (3.05) | 1.91 (2.98) | 1.58 (2.70) |
| PLD | 1.21 (1.40) | 1.43 (1.45) | 1.18 (1.28) | 1.18 (1.33) | 1.33 (1.56) | 1.22 (1.36) | 1.28 (1.53) | 1.26 (1.62) | 1.21 (1.65) | 1.07 (1.51) |
| SAM-D | 1.16 (1.40) | 1.21 (1.44) | 1.03 (1.26) | 1.38 (1.70) | 1.38 (1.55) | 1.25 (1.34) | 1.32 (1.54) | 1.36 (1.66) | 1.32 (1.72) | 1.09 (1.54) |
| JIT ($\gamma=4$) | 2.57 (3.41) | 2.91 (3.51) | 2.40 (3.14) | 2.47 (3.48) | 2.76 (3.74) | 2.46 (3.28) | 2.51 (3.64) | 2.67 (3.91) | 2.51 (4.01) | 2.15 (3.81) |
| JIT ($\gamma=6$) | **2.62** (3.65) | **3.00** (3.79) | **2.41** (3.29) | **2.50** (3.70) | **2.84** (4.04) | **2.47** (3.43) | **2.53** (3.87) | **2.80** (4.28) | **2.70** (4.47) | **2.25** (4.09) |
| JIT ($\gamma=8$) | 2.56 (3.64) | 2.97 (3.93) | 2.36 (3.34) | 2.44 (3.59) | 2.72 (4.04) | 2.46 (3.54) | 2.43 (3.88) | 2.77 (4.40) | 2.64 (4.52) | 2.15 (4.08) |

### Qwen3-0.6B

| 方法 | MT-Bench | WMT14 | CNN/DM | NQ | GSM8K | RAG | HumanEval | MATH-500 | AIME | LCB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PLD | 1.35 (1.62) | 1.26 (1.49) | 1.13 (1.31) | 1.17 (1.35) | 1.40 (1.83) | 1.42 (1.61) | 1.46 (1.79) | 1.37 (1.80) | 1.56 (1.92) | 1.39 (1.84) |
| SAM-D | 1.31 (1.68) | 1.29 (1.66) | 1.08 (1.30) | 1.09 (1.31) | 1.42 (1.87) | 1.40 (1.59) | 1.42 (1.86) | 1.60 (1.88) | 1.74 (2.04) | 1.52 (1.94) |
| JIT ($\gamma=4$) | 2.54 (3.69) | 2.48 (3.41) | 2.31 (3.15) | 2.39 (3.28) | 2.83 (4.04) | 2.61 (3.55) | 2.76 (4.00) | 2.67 (4.04) | 2.72 (4.08) | 2.59 (4.02) |
| JIT ($\gamma=6$) | 2.54 (4.03) | 2.27 (3.66) | 2.09 (3.31) | 2.29 (3.47) | 2.85 (4.56) | 2.57 (3.94) | 2.82 (4.51) | 2.85 (4.62) | 2.85 (4.70) | 2.75 (4.53) |
| JIT ($\gamma=8$) | **2.69** (4.24) | **2.63** (3.81) | **2.31** (3.35) | **2.40** (3.50) | **3.09** (4.80) | **2.75** (4.06) | **3.04** (4.74) | **2.96** (4.81) | **3.08** (4.88) | **2.77** (4.74) |

### SmolLM3-3B

| 方法 | MT-Bench | WMT14 | CNN/DM | NQ | GSM8K | RAG | HumanEval | MATH-500 | AIME | LCB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PLD | 1.46 (1.84) | 1.52 (1.49) | 1.33 (1.30) | 1.32 (1.86) | 1.42 (1.46) | 1.38 (1.91) | 1.45 (1.83) | 1.37 (1.60) | 1.11 (1.66) | 1.02 (1.76) |
| SAM-D | 1.59 (1.75) | 1.54 (1.95) | 1.28 (1.30) | **2.54** (3.08) | 1.44 (1.49) | 1.63 (2.40) | 1.47 (1.76) | 1.37 (1.67) | 1.16 (1.69) | 1.13 (1.90) |
| JIT ($\gamma=4$) | 2.51 (3.55) | 2.74 (3.67) | **2.39** (3.02) | 2.43 (3.79) | **2.85** (3.58) | 2.38 (3.67) | 2.68 (3.89) | 2.75 (3.81) | 1.96 (3.77) | 2.07 (3.96) |
| JIT ($\gamma=6$) | **2.57** (3.81) | **2.75** (3.67) | 2.32 (3.12) | 2.40 (4.36) | 2.78 (3.80) | **2.47** (3.80) | **2.73** (4.31) | **2.76** (4.16) | **2.18** (4.15) | 2.22 (4.39) |
| JIT ($\gamma=8$) | 2.50 (4.42) | 2.71 (3.76) | 2.25 (3.17) | 2.42 (5.30) | 2.68 (3.88) | 2.34 (3.92) | 2.64 (4.75) | 2.72 (4.25) | 2.11 (4.25) | **2.23** (4.47) |

### Phi-4-reasoning-plus（14B）

| 方法 | MT-Bench | WMT14 | CNN/DM | NQ | GSM8K | RAG | HumanEval | MATH-500 | AIME | LCB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PLD | 1.06 (1.50) | 1.39 (1.71) | 1.39 (1.76) | 1.09 (1.54) | 1.36 (1.65) | 1.43 (1.89) | 1.27 (1.60) | 1.19 (1.59) | 0.94 (1.51) | 0.87 (1.43) |
| SAM-D | 1.13 (1.55) | 1.46 (1.75) | 1.59 (1.91) | 1.15 (1.56) | 1.47 (1.68) | 1.52 (1.95) | 1.36 (1.63) | 1.23 (1.59) | 0.97 (1.55) | 0.88 (1.45) |
| JIT ($\gamma=4$) | 1.80 (3.56) | 2.10 (3.80) | 1.99 (3.55) | 1.83 (3.61) | 2.33 (3.84) | 1.94 (3.74) | 2.01 (3.72) | 2.14 (3.79) | 1.67 (3.73) | 1.53 (3.49) |
| JIT ($\gamma=6$) | **1.83** (3.89) | 2.23 (4.24) | **2.04** (3.91) | **1.88** (3.90) | 2.44 (4.30) | **2.05** (4.20) | **2.08** (4.10) | **2.20** (4.23) | **1.71** (4.05) | **1.56** (3.71) |
| JIT ($\gamma=8$) | 1.80 (3.99) | **2.24** (4.45) | 2.01 (4.02) | 1.82 (4.00) | **2.45** (4.48) | 2.03 (4.41) | 2.07 (4.29) | 2.19 (4.38) | 1.68 (4.17) | 1.52 (3.78) |

### DeepSeek-R1-Distill-Llama-70B

| 方法 | MT-Bench | WMT14 | CNN/DM | NQ | GSM8K | RAG | HumanEval | MATH-500 | AIME | LCB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PLD | 1.25 (1.39) | 1.36 (1.39) | 1.20 (1.29) | 1.17 (1.24) | 1.34 (1.46) | 1.20 (1.29) | 1.29 (1.48) | 1.41 (1.66) | 1.29 (1.65) | 1.17 (1.55) |
| SAM-D | 1.55 (1.59) | 1.37 (1.39) | 1.19 (1.27) | 1.17 (1.25) | 1.35 (1.47) | 1.21 (1.30) | 1.30 (1.49) | 1.41 (1.69) | 1.31 (1.70) | 1.19 (1.58) |
| JIT ($\gamma=4$) | 2.49 (3.50) | 2.68 (3.31) | 2.49 (3.24) | 2.43 (3.16) | 2.80 (3.74) | 2.46 (3.24) | 2.67 (3.84) | 2.76 (3.96) | 2.48 (3.96) | 2.44 (4.00) |
| JIT ($\gamma=6$) | **2.52** (3.57) | **2.77** (3.52) | **2.53** (3.38) | **2.45** (3.29) | **2.95** (4.01) | **2.50** (3.38) | **2.82** (4.19) | **2.92** (4.43) | **2.69** (4.45) | **2.57** (4.42) |
| JIT ($\gamma=8$) | 2.46 (3.59) | 2.70 (3.52) | 2.42 (3.31) | 2.33 (3.21) | 2.90 (4.13) | 2.39 (3.32) | 2.75 (4.31) | 2.86 (4.53) | 2.65 (4.48) | 2.56 (4.54) |

从这张大表能读出四层结论，而且彼此印证：

1. **相对免训练方法的胜利来自接受长度，而不是边际取巧**。JIT 的平均接受长度大多在 3–5 个 token，PLD 和 SAM-D 在几乎所有数据集上都不到 2。PLD 和 SAM-D 在个别重复性强的数据集上会有尖峰（如 SmolLM3-3B 的 NQ 上 SAM-D 达 2.54×），但按模型平均后，JIT 在每一个目标模型上都明显更快。
2. **与训练草稿模型的对比，关键看 checkpoint 质量和生成长度**。DeepSeek-R1-Distill-Llama-8B 有官方 EAGLE-3 checkpoint，质量极高（接受长度常在 5–6.6），在每个数据集上都压过 JIT。Qwen3-8B 用的是第三方 EAGLE-3 checkpoint，它在多数短数据集上仍更快（2.96 vs 2.62、3.33 vs 2.95 等），但在 MATH-500、AIME、LCB 三个长推理数据集上被 JIT（$\gamma=6$）反超。Qwen3-32B 的第三方 EAGLE-3 checkpoint 接受长度只有 2.3–3.05，JIT 在全部 10 个数据集上都更快（平均加速 2.61 vs 1.81）。
3. **接受长度高不等于墙钟快**。SpS 用 Qwen3-0.6B 当草稿器，接受长度最高能到 5–6.4，全场最高；但草稿树每深一层都要跑一次 Qwen3-0.6B 前向，草稿开销太大，导致它在 Qwen3-8B 上平均加速只有 0.87×（越投机越慢），在 Qwen3-32B 上也只有约 1.60×。这恰好反衬出 JIT 回归器只做轻量矩阵运算、每步只更新一次的优势。
4. **小目标模型和草稿深度都表现稳健**。Qwen3-0.6B 这种通常难以从投机解码获益的小模型，JIT 依然拿到 2.59×–2.69× 的平均加速，和 32B 水平接近；没有公开草稿器的 SmolLM3-3B 和 70B 模型也分别有 2.52× 和 2.67×。另外，JIT 对草稿树深度 $\gamma$ 不敏感：同一目标模型在 $\gamma = 4, 6, 8$ 下的平均加速差异都小于 0.2，其中 $\gamma = 6$ 在 7 个模型中的 5 个上最好，是个省心的默认选择。

### 为什么长文本更占优：接受长度随位置持续增长

JIT 的学习发生在当前这条回答内部，因此它的草稿质量不是静态的。作者把 Qwen3-8B 在 10 个数据集上的所有投机步按「该步第一个新 token 落在输出序列的哪个位置区间」分桶，画出平均接受长度 $\tau$ 随输出位置的变化。

![Figure 7：Qwen3-8B 上平均接受长度随输出位置的变化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Just-in-Time-Speculative-Decoding/figures/i_tau_position.tex)

> 图解：横轴是输出 token 位置区间（0–256、256–512、512–1k、1k–2k、2k–4k、4k–8k、8k–16k），纵轴是该区间内投机步的平均接受长度 $\tau$。实线代表无预训练草稿模型的方法（PLD、SAM-D、JIT），虚线代表有预训练草稿模型的方法（SpS、EAGLE-2、EAGLE-3）。橙色 JIT 曲线（$\gamma=6$）从第一桶的 3.42（正文约写为 3.4）一路单调爬升到 8k–16k 桶的 4.98（约写为 5.0）；蓝色 EAGLE-3 曲线始终在 4.23–4.56 之间徘徊，在 1k–2k 区间（4.563）被 JIT（4.620）超过；EAGLE-2 在 2k 之后明显下滑（从 1k–2k 的 3.65 跌到 8k–16k 的 2.17）；PLD 和 SAM-D 始终在 1.3–1.95 之间；SpS 虽高达 5.7–6.4，但受其草稿模型运行成本拖累，整体加速反而垫底。

这条曲线直接验证了作者在引言里的核心假设：当前回答的后文，用当前回答自身的数据来预测，比用离线固定语料更准。JIT 开局只靠提示词的样本冷启动，所以前 256 个 token 的 $\tau$ 只有 3.42，低于 EAGLE-3 的 4.35；但随着接受样本不断积累，它学到了这条推理链当前的术语、句式和解法结构，$\tau$ 持续上升。EAGLE-3 参数固定，$\tau$ 基本原地踏步；EAGLE-2 在长推理后期甚至越跑越偏。这也解释了为什么 JIT 在 MATH-500、AIME、LCB 这些动辄上万 token 的任务上能反超第三方 EAGLE-3，而在几百到一千 token 就结束的短任务上起步吃亏。

### SGLang 引擎下的交叉验证

为了排除「加速只来自无编译 PyTorch 原型」的疑问，作者在 CUDA Graph 优化的 SGLang 中复现了 JIT，并与 SGLang 自己的 EAGLE-3 对比。JIT 此处使用 $\omega = h$ 预算和 32k 草稿词表，规律与主表一致。

| 目标模型与方法 | MT-Bench | HumanEval | MATH-500 | AIME |
| --- | --- | --- | --- | --- |
| Qwen3-8B: EAGLE-3 | **2.32** (4.55) | **2.52** (4.96) | 2.26 (4.27) | 2.04 (4.26) |
| Qwen3-8B: JIT | 2.23 (3.74) | 2.45 (4.30) | **2.45** (4.24) | **2.43** (4.40) |
| Qwen3-32B: EAGLE-3 | 1.93 (2.85) | 1.99 (2.88) | 2.15 (3.06) | 1.87 (2.97) |
| Qwen3-32B: JIT | **2.53** (3.43) | **2.61** (3.72) | **2.91** (4.07) | **2.75** (4.15) |
| DeepSeek-R1-Distill-Llama-8B: EAGLE-3 | **2.87** (5.54) | **3.17** (5.75) | **3.63** (6.65) | **3.04** (5.92) |
| DeepSeek-R1-Distill-Llama-8B: JIT | 2.12 (3.62) | 2.35 (4.19) | 2.60 (4.39) | 2.46 (4.38) |

在 SGLang 中，Qwen3-32B 上 JIT 四个数据集全胜（MT-Bench 2.53 对 1.93，MATH-500 2.91 对 2.15）；Qwen3-8B 上 JIT 赢下 MATH-500 和 AIME 两个长任务，EAGLE-3 赢下两个短任务；官方 checkpoint 加持的 R1-Distill-Llama-8B 依然是 EAGLE-3 领先。这说明 JIT 的竞争力在工程优化后的推理框架里同样成立。

## 消融实验：四个设计选择各自值多少

消融在 Qwen3-8B（$\gamma = 6$）上进行，选两个短数据集 MT-Bench、HumanEval 和两个长数据集 MATH-500、AIME。完整 JIT 在这四个数据集上的平均加速为 **2.65**，平均接受长度 $\tau$ 为 **4.53**。下表完整保留各变体的「加速比（$\tau$）」，加粗为每列最优。

| 草稿器变体 | MT-Bench | HumanEval | MATH-500 | AIME |
| --- | --- | --- | --- | --- |
| JIT（完整方法） | **2.62** (4.06) | **2.72** (4.58) | **2.78** (4.65) | **2.49** (4.82) |
| Linear（原空间线性解） | 2.13 (3.06) | 2.20 (3.30) | 2.16 (3.20) | 1.76 (3.16) |
| Frozen（冻结上一回答的回归器） | 1.15 (1.56) | 1.09 (1.74) | 1.21 (1.71) | 0.95 (1.69) |
| No rejected pairs（只用接受样本） | 1.74 (2.55) | 2.05 (3.13) | 2.11 (3.32) | 1.98 (3.71) |
| One queue（单队列） | 2.61 (3.85) | 2.66 (4.42) | 2.57 (4.41) | 2.36 (4.55) |

### 1. 当前回答的在线学习不可省：Frozen 变体

如果不用当前回答的数据，而是拿数据集里上一条提示词生成的回答来训练回归器，然后在当前提示词上冻结它做草稿（Frozen），平均接受长度直接崩到 **1.68**，平均加速只有 **1.10**，在 AIME 上甚至只有 0.95×，比自回归还慢。这说明在一个回答上学到的特征转移规律几乎不能跨回答直接迁移——反过来，这正是 JIT 坚持边生成边学习、并断言「后文应从当前回答预测」的实证依据。

### 2. 核非线性不可省：Linear 变体

把核回归换成恒等特征映射的线性回归（在原空间用递归最小二乘 RLS 更新）。因为原空间更新成本不随样本数增长，Linear 变体可以保留全部历史样本、不设预算。但即便记忆容量不受限，它的平均接受长度仍从 **4.53 掉到 3.18**，平均加速从 **2.65 掉到 2.06**。这验证了「同一个 token 在不同上下文下的特征偏移不同」并不是纸面动机，去掉高斯核的非线性表达力，草稿质量明显受损。

### 3. 拒绝样本是冷启动和持续学习的燃料：No rejected pairs 变体

只用被接受的样本训练（No rejected pairs），平均接受长度降到 **3.18**，平均加速降到 **1.97**（四个数据集数值为 1.74、2.05、2.11、1.98）。要知道拒绝样本占新样本的绝大多数，而且不需要任何额外目标模型前向——丢掉它们等于把每次验证免费送来的九成数据扔了。

![Figure 8：消融变体的平均接受长度随输出位置变化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Just-in-Time-Speculative-Decoding/figures/h_ablation_position.tex)

> 图解：横纵轴含义与图 7 相同，测试数据为 Qwen3-8B（$\gamma=6$）在 MT-Bench、HumanEval、MATH-500、AIME 四个数据集上的合计结果。橙色圆点完整 JIT 从 0–256 区间的 3.38 升至 8k–16k 区间的 4.99（精确坐标 3.384 到 4.985）。青色方块 No rejected pairs 在开局只有 1.86（精确 1.857），前 512 个 token 与完整 JIT 差距极大，之后虽随接受样本积累追到 4.08，但仍明显低于完整 JIT 的 4.99。紫色三角 One queue 在前 512 个 token（预算尚未填满）与完整 JIT 几乎重合，之后逐渐落后，8k–16k 区间只有 4.65。

拒绝样本的最大作用在于摊平冷启动：回答刚开始时接受样本极少，回归器很容易欠拟合；拒绝样本一次性把草稿树上所有被验证过的分支特征都补进来，让模型在第一轮验证后就能学到「哪些分支不对、真实分支往哪走」。图 8 显示第一桶 $\tau$ 从 3.38 掉到 1.86，正是冷启动样本匮乏的直接后果。

### 4. 双队列保护长程记忆：One queue 变体

把接受样本和拒绝样本合并进一个容量 $\omega$ 的单队列（先进先出），开局前 512 个 token 预算还没填满，两者曲线几乎重合；预算满了之后，拒绝样本以约十倍于接受样本的速度涌入，把老的接受样本迅速冲掉。结果单队列里剩下的接受样本只覆盖最后几百个位置，而双队列能将接受样本保留在最近 $\omega/2 = 4096$ 个位置内（$\omega = 2h$，此处对应上下文窗口配额）。到 8k–16k 区间，单队列接受长度是 4.65，双队列是 4.99；平均加速也从 **2.65 降到 2.55**。这个差距不算夸张，但方向非常稳定，说明用很便宜的配额规则保护长程上下文是值得的。

## 局限与适用边界

作者在正文中坦率列出了三条局限，复现或落地时需要一起考虑：

- **有好的预训练草稿模型时，未必打得过**。如果目标模型已经有高质量训练草稿器——典型就是 DeepSeek-R1-Distill-Llama-8B 的官方 EAGLE-3 checkpoint——官方 EAGLE-3 依然更快。JIT 的主场是「没有现成草稿器的新模型」「第三方 checkpoint 质量一般」以及「超长推理生成」。
- **冷启动导致短回答收益偏低**。每条回答开始时回归器只有提示词样本，前几百个 token 的接受长度明显低于后面。短回答还没来得及进入高接受率区间就结束了，因此相对收益不如长推理任务；MT-Bench 两轮对话还要各自从头拟合，也放大了这一点。
- **float64 与大矩阵内存开销**。为保证数值稳定必须用 float64 存储 $\omega \times \omega$ 的 $\mathbf{P}$。当预算 $\omega$ 与隐藏维度 $h$ 成正比（默认 $\omega = 2h$）时，内存随 $h^2$ 增长。对大隐藏维度模型，这块开销需要认真核算。

此外，从方法假设本身看，目标模型需要能拆解为 embedding 表 $\mathbf{f}_{\text{emb}}$、隐藏特征函数 $\mathbf{f}_{\text{dec.}}$ 和打分头 $f_{\text{head}}$，并且要能在验证时方便地取出每个草稿位置最后一层隐藏特征。标准 decoder-only Transformer 都满足这一点，但如果某个模型架构或推理后端不暴露中间隐藏状态，接入成本就会上升。

## 总结与展望

- **核心范式**：JIT 把投机解码每次验证顺手算出的精确隐藏特征变成训练对，在当前回答里边生成边训练草稿器，彻底免去离线训练，新模型发布即可使用。
- **关键模型**：草稿器是预测下一隐藏特征的核岭回归（线性核 + 高斯核），复用目标模型的 $f_{\text{head}}$ 转成词表分布，再接入 EAGLE-2 式动态草稿树。
- **高效精确更新**：利用 Schur 补和主子块消元，对核矩阵逆 $\mathbf{P}$ 与系数 $\mathbf{C}$ 做秩为 $k_{\text{new}} + r$ 的闭式修正，只反演小矩阵；配合接受/拒绝双 FIFO 队列把样本数限制在 $\omega = 2h$。更新只发生在验证步之间，采样分布严格保持与目标模型一致。
- **实证表现**：在 0.6B–70B 的 7 个模型、10 个数据集上平均加速 2.0×–2.7×，全面优于 PLD、SAM-D 等免训练方法；接受长度随生成长度上升（Qwen3-8B 上从 3.4 升至 5.0），在长推理任务上可反超第三方 EAGLE-3，小模型上也不失速。
- **主要代价**：官方优质 EAGLE-3 checkpoint 仍更强；短回答受冷启动限制；float64 下 $\mathbf{P}$ 的显存随隐藏维度平方增长。代码已在 GitHub 开源（`https://github.com/ayoubhammal/jit-speculation`）。

一句话展望：JIT 证明了「验证副产品 + 闭式核回归」足以替代大量离线草稿训练，后续值得期待的方向是降低 float64 大矩阵的显存占用、缩短冷启动窗口，并把它与更高效的树结构搜索和服务端批处理调度结合起来。

> 本文参考自 [Just-in-Time Speculative Decoding](http://arxiv.org/abs/2612.35758v1)