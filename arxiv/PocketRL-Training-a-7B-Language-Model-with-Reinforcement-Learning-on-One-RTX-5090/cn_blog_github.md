# PocketRL：激活拟合梯度压缩，单卡 5090 训 7B 模型

用强化学习（RLVR）后训练大模型，最大的拦路虎是显存：一个 7B 模型的完整训练动辄要吃下 100 GiB 以上，通常得 8 张 A100/H100。这篇论文要解决的就是「把 RLVR 的显存砍下来，让它跑在消费级显卡上」。核心思路有两条：一是 ActGRA——用每层输入激活拟合出的正交基来压缩梯度，替代前人用的随机投影，在 rank 128 时保留 45.5% 的梯度能量（随机投影只有 7.3%）；二是给每个 BF16 权重配半个字节的「舍入残差」，让小更新不至于被舍入吞掉。最终效果是：7B 模型训练显存从 113 GiB 降到 18 GiB（省 84%），**单张 RTX 5090 跑 7B 全程只需约 7.3 小时、成本 \$4.71**，不到同类已发布 7B 模型训练成本的 9%；27B 模型四张 5090 就能训，训练步成本比同类代码库低 77% 以上。

## 为什么 RLVR 这么吃显存

RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励的强化学习）已经成为大模型后训练的标准环节：模型生成答案，程序验证对错，对了给奖励。Oat-Zero、SimpleRL-Zoo 这些知名工作训 7B 模型都要 8 张 A100 或 16 张 H100。

显存主要花在两处：

- **优化器状态**。标准 Adam 要为每个权重矩阵存梯度和两个动量 buffer，加起来是权重本身的好几倍。以 7B 为例，仅优化器状态就要 56.7 GiB。
- **权重精度**。为了让小更新不被舍入丢失，训练通常要保留 FP32 的 master 权重；而推理又要单独一份 BF16 权重，一份权重存三遍。

前人的思路各有短板：LoRA 只训低秩适配器，把权重变化限制在固定低秩子空间里；GaLore、Flora、LoGRA 这类梯度压缩方法可以训全量权重，但 LoGRA 用**随机投影**，平均只能保留梯度能量的一小部分，可能损失精度。博主点评：这篇工作的聪明之处就在于——不做非此即彼的选择，而是把「压缩梯度」和「压低权重精度」两个问题各自做到更优，再叠加起来。

## ActGRA：让投影基跟着激活走

### 梯度压缩的基本框架

以一个线性层 $W \in \mathbb{R}^{d \times k}$ 为例，它的梯度是所有 token 上「输出梯度 × 输入激活」的外积之和：

$$
G = \sum_t g_t x_t^\top \in \mathbb{R}^{d \times k}
$$

梯度压缩的思路是选一个 $Q \in \mathbb{R}^{k \times r}$（$r \ll k$，各列正交），只存投影后的梯度 $S = GQ \in \mathbb{R}^{d \times r}$。关键技巧是：$S = \sum_t g_t (Q^\top x_t)^\top$，反向传播时只需先算投影后的激活 $Q^\top x_t$，根本不需要先物化完整的 $G$。梯度 buffer 从 $dk$ 个元素缩到 $dr$ 个。

LoGRA 的 $Q$ 是随机采样的 ±1/√r 矩阵。便宜，但扔掉的梯度太多。论文给了个很干净的下界：对任意非零梯度 $G$，随机正交基的期望保留比例是

$$
\mathbb{E}[\rho(Q)] = \frac{r}{k}
$$

其中保留率定义为 $\rho(Q) = \lVert GQ\rVert_F^2 / \lVert G\rVert_F^2$。rank 128 对 1536 维的层来说，期望保留率只有约 7.3%——大部分梯度能量被白白丢弃。

### 用激活拟合投影基

ActGRA 的出发点：$G$ 的每一行都是激活 $x_t$ 的加权和，而实测发现这些激活的能量高度集中在少数方向上（前 128 个方向就占激活能量的 67.7%，随机子空间只有 7.3%）。梯度大概率也集中在这几个方向里，那就把 $Q$ 拟合到激活上去。

具体做法很轻量：从当前 batch 的激活中取 $N$ 个 token 堆成 $X_{\mathrm{fit}}$，用一个高斯随机矩阵 $\Omega$ 对激活做随机混合，再对结果做 QR 分解：

$$
Z = \frac{1}{\sqrt{N}} \Omega X_{\mathrm{fit}}, \qquad Z^\top = QR
$$

直觉上，随机线性组合会放大「占激活能量多的方向」，QR 分解再把这些方向正交化提取出来。不需要 SVD，也不需要完整的梯度，一次随机投影加 QR 就搞定。这就是 Halko 等人的 randomized range finder 在梯度压缩上的落地。

论文还证明了一个配套的期望下界（Proposition 2）：拟合基的保留率下界与「激活尾部奇异值之和」成正比——激活越集中，下界越高；若 $\operatorname{rank}(X) \le r$，则几乎必然完整保留梯度。还有一个很有说服力的实测：42 个权重矩阵上，激活保留率与梯度保留率的 Pearson 相关系数高达 **0.94**，说明「拟合激活」确实能「顺带拟合梯度」。

### 压缩空间里的优化器

投影之后，Adam 的两个动量也在压缩空间里维护。一阶动量 $M$ 对 $S$ 做指数滑动平均；二阶动量沿用 LoGRA 的 RowAdam，每行只存一个标量 $v_i$：

$$
M \leftarrow \beta_1 M + (1-\beta_1) S, \qquad v_i \leftarrow \beta_2 v_i + (1-\beta_2)\,\frac{1}{r}\sum_{j=1}^r S_{ij}^2
$$

更新时再升回原空间并施加一个补偿因子 $c = \sqrt{k/r}$：

$$
U_i = \frac{\hat{M}_i}{\sqrt{\hat{v}_i} + \epsilon}, \qquad W \leftarrow W - \eta\, c\, U Q^\top
$$

每个矩阵的存储从标准 Adam 的 $2dk$ 降到 $dr + d + kr$。另外，由于训练中激活分布会漂移，每 $T=8$ 次更新就用新 batch 重新拟合基；换基时把旧坐标系下的一阶动量投影到新基上（$M \leftarrow M Q_{\mathrm{old}}^\top Q_{\mathrm{new}}$），保持动量连续。论文还证明了更新对子空间内的基选择是不变的——换任何一组等价正交基，权重更新完全相同，这让实现上可以随便换 QR 的实现。

## 半字节残差：让 BF16 权重记住被舍入的更新

第二个问题是精度。RLVR 的学习率很小，BF16 权重下一个微小的更新经过舍入可能直接「归零」。标准混合精度靠 FP32 master 权重解决，但那要多存 32 bit/权重。

PocketRL 的方案是给每个 BF16 权重配一个 **4-bit 有符号整数** $n_t$，单位是当前权重舍入间隔 $h(w_t)$ 的 1/16。每一步把旧残差和新更新一起加，再随机舍入（stochastic rounding）出新残差：

$$
u_t = w_t + \frac{n_t}{16} h(w_t) + \Delta w_t, \qquad w_{t+1} = \mathrm{round}_{\mathrm{BF16}}(u_t)
$$

$$
n_{t+1} = \mathrm{sround}\left(\frac{16\,(u_t - w_{t+1})}{h(w_{t+1})}\right)
$$

这样，单个更新就算被舍入丢掉，差值也存进了 $n$，会在后续步骤里累积生效。每个权重总共 2.5 字节。消融实验证实：去掉 4-bit 残差后 MATH-500 准确率从 69.05% 跌到 60.9%；而 4-bit 残差与 8-bit 残差、FP32 master 权重效果相当——半字节就够了。

由于推理本来就用 BF16，训练和推理可以直接共享同一份 16-bit 权重，连独立的推理权重副本都省了。两项技术叠加，7B 模型的常驻显存账本是：

| 项目 | 标准训练 | PocketRL |
|---|---|---|
| 推理权重（16-bit） | 14.19 GiB | 共享 |
| 训练权重（16-bit） | 14.19 GiB | 14.19 GiB |
| Master 权重（32-bit） | 28.37 GiB | — |
| 舍入残差 | — | 3.04 GiB |
| 优化器状态 | 56.74 GiB | 0.61 GiB |
| **合计** | **113 GiB** | **18 GiB** |

> 表格解读：优化器状态从 56.74 GiB 压到 0.61 GiB（ActGRA 的功劳），32-bit master 权重被半字节残差取代，推理权重与训练权重共享——三项叠加，总显存砍掉 84%，7B 训练第一次能塞进单张 32 GiB 的 RTX 5090。

## 实验：成本、精度、消融

### 训练成本：便宜 47%~88%

作者在三种模型规模（Qwen2.5-Math-1.5B / 7B、Qwen3.8-27B）上与五个公开 RLVR 代码库（Oat、verl、OpenRLHF、LoGRA、TRL）对比了相同负载（16 个 prompt × 8 条回答）下 100 步 RL 的成本：

| 代码库 | 7B：GPU 数 | 7B：100 步成本 | 27B：GPU 数 | 27B：100 步成本 |
|---|---|---|---|---|
| **PocketRL** | 1× 5090 | **\$1.40** | 4× 5090 | **\$23.59** |
| Oat | 2× 5090 | \$6.42 | 8× 5090 也 OOM | — |
| verl | 4× 5090 | \$12.45 | 8× H100 | \$343.22 |
| OpenRLHF | 2× 5090 | \$7.58 | 8× 5090 也 OOM | — |
| LoGRA | 4× 5090 | \$7.63 | 8× H100 | \$102.82 |
| TRL | 2× 5090 | \$15.67 | 8× H100 | \$174.09 |

> 表格解读：在 RTX 5090 上，除 PocketRL 外所有代码库在 7B 都要至少 2 张卡（靠 CPU offloading），27B 全部 OOM；PocketRL 一张 5090 跑 7B、四张跑 27B，成本分别比次便宜方案低 78% 和 77%。在 H100 上，PocketRL 100 步只需 1.8 小时，比次快的 TRL（4.6 小时）少 61%。

### 精度：压缩不降反升

用 Dr. GRPO 作为基础算法，在 8,552 道 MATH 3–5 级题目上训练，三个随机种子，在六个数学测试集上报 avg@8（温度 1 采样 8 次的平均正确率）：

| 方法（Qwen2.5-Math-7B） | MATH-500 | AIME 2024 | AMC 2023 | 六项平均 | 训练成本 |
|---|---|---|---|---|---|
| Base model | 30.2 | 10.8 | 20.0 | 13.4 | — |
| Dense（不压缩梯度） | 76.1 (0.4) | 22.2 (1.6) | 60.6 (1.6) | 40.1 (0.7) | \$46.42 |
| LoGRA（随机投影） | 77.6 (0.4) | 24.4 (1.0) | 61.7 (0.7) | 41.8 (0.3) | \$7.93 |
| **ActGRA** | **79.9 (0.6)** | 23.9 (2.2) | **63.2 (1.3)** | **43.0 (0.2)** | **\$4.71** |
| 已发布 7B 模型均值 | 77.7 | 24.0 | 62.0 | 42.1 | \$598 |

> 表格解读：括号内为三种子的标准误。ActGRA 在六项平均上超过 Dense 和 LoGRA，也略高于已发布 7B 模型的均值（43.0% vs 42.1%），而训练成本只有 \$4.71——次便宜的已发布模型也要 \$54，是它的 11.5 倍。1.5B 规模结论一致：ActGRA 32.9% vs LoGRA 32.5% vs Dense 30.3%。

有意思的是，Dense（完整梯度 + 标准 Adam）在两种规模下都**不如** ActGRA。作者的假设是：把每步更新限制在低秩子空间，相当于一种隐式正则，减少了对采样奖励噪声的过拟合，有利于泛化——GaLore 在预训练中也有过类似观察。换句话说，梯度压缩在这里不只是省显存的妥协，反而可能白赚一点精度。

![Figure 1: 训练成本 vs 精度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/PocketRL-Training-a-7B-Language-Model-with-Reinforcement-Learning-on-One-RTX-5090/figures/fig2_cost_accuracy.png)

> 图解：横轴是训练成本（美元，对数刻度），纵轴是 MATH-500 的 avg@8 准确率。基座模型用贪心解码（50.0%），其余七个训练后的模型用 avg@8。PocketRL-7B 位于左下角的「低成本、高精度」区域：\$4.71 换来 79.9% 的 MATH-500，而精度相近的 Oat-Zero 花了 \$112，最便宜的 RePO-Zero（\$54）精度反而更低。

27B 的扩展性测试也成立：Qwen3.8-27B 用 ActGRA 训 100 步后，六项平均从 47.87% 提到 64.7%（+16.9 个百分点），MATH-500 从 80.85% 提到 94.3%。

### 消融：拟合基和舍入残差各自值多少

![Figure 2: ActGRA 与舍入残差的消融](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/PocketRL-Training-a-7B-Language-Model-with-Reinforcement-Learning-on-One-RTX-5090/figures/fig_gradshare.png)

> 图解：(a) rank 128 时，LoGRA 随机投影保留 7.3% 的梯度能量（与理论预测 7.35% 吻合），ActGRA 保留 45.5%；LoGRA 要把 rank 开到 512 才能达到 ActGRA 在 rank 32 时的保留率。(b) 把 ActGRA 的拟合基换成随机投影（其他不变），1.5B 模型第 500 步的 MATH-500 准确率从 68.2% 跌到 55.4%——差距主要来自投影基本身，而非 LoGRA 额外的 KL 控制器。(c) 去掉 4-bit 舍入残差，准确率从 69.05% 跌到 60.9%；而 4-bit 残差、8-bit 残差、FP32 master 权重三者曲线几乎重合。

![Figure 3: 激活集中度与梯度保留率](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/PocketRL-Training-a-7B-Language-Model-with-Reinforcement-Learning-on-One-RTX-5090/figures/activation-analysis.png)

> 图解：(a) 激活能量随保留方向数的累积曲线——前 128 个方向平均占 67.7%，而随机 128 维子空间只有 7.3%，这是 ActGRA 有效的物理基础；(b) 42 个权重矩阵上，激活保留率与梯度保留率的散点，Pearson 相关系数 0.94，说明「用激活选方向」确实能留住梯度；(c) 252 次逐层测量的分布，ActGRA 平均保留 45.5%（标准差 18.6 个百分点），随机基平均只有 7.3%（标准差 2.4），ActGRA 的波动更大，是因为各层激活集中度本身不同。

### 额外观察

- **超参数鲁棒性**：ActGRA rank 从 128 降到 32，MATH-500 仅从 68.2% 微降到 67.7%；学习率放大 4 倍（4×10⁻⁶）效果相当（68.8%），但到 10⁻⁵ 就崩到 51.7%。给 ActGRA 套 LoGRA 的 predicted-KL 控制器反而更差（65.9%）。
- **LoRA 被排除出主实验**：最优学习率下 LoRA 与 ActGRA 打平（68.8% vs 68.8%），但 rank 128 时 LoRA 在单张 5090 上直接 OOM，ActGRA 只用 21.5 GiB。
- **回答变短**：三种方法训出的模型回答都比基座（约 1,100 token）短，ActGRA 收敛时最短（7B 上 MATH-500 平均 593 token）。

![Figure 4: 训练与评估中的回答长度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/PocketRL-Training-a-7B-Language-Model-with-Reinforcement-Learning-on-One-RTX-5090/figures/fig_response_length.png)

> 图解：左图为训练 rollout、右图为 MATH-500 评估中的平均回答长度（token），实线为三种子均值、阴影为一个标准误。基座模型约 1,100 token，训练后 ActGRA、LoGRA、Dense 分别收敛到 593、625、625 token（7B）——更短的推理链意味着更低的推理成本，是梯度压缩带来的额外红利。

## 总结

- **ActGRA**：用随机混合 + QR 分解把投影基拟合到各层输入激活上，rank 128 保留 45.5% 梯度能量（随机投影仅 7.3%），且有完整的理论保证和实测相关性（0.94）支撑。
- **半字节舍入残差**：BF16 权重 + 4-bit 随机舍入残差（2.5 字节/权重），让微小更新跨步累积，替代 FP32 master 权重，并顺带实现训练推理共享权重。
- **显存与成本**：7B 训练显存 113 → 18 GiB（-84%），单张 RTX 5090 约 7.3 小时、\$4.71 训完一个媲美已发布模型的 7B，成本不到次便宜方案的 9%；27B 四张 5090 可训，步成本比同类代码库低 77% 以上。
- **精度不降反升**：ActGRA 在 1.5B/7B 上均超过 Dense 与 LoGRA，作者归因于低秩子空间更新的隐式正则化效应。
- **值得关注的一点**：这项工作的核心方法最早由 rStation 平台上的自主研究 agent 发现，人类作者负责复现、扩展与重构——「AI 提出方法、人类验证推广」的科研范式正在变成现实。

局限方面，目前只在数学领域的六个测试集、Qwen 一家的 1.5B/7B/27B 规模上验证，更大模型和更多任务有待检验；成本结论也依赖 GPU 租赁价格波动。但整体而言，PocketRL 把 RLVR 研究从「至少八张数据中心卡」拉到了「一张游戏显卡」的门槛，对个人研究者和中小团队是个实打实的福音。

> 本文参考自 [PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090](http://arxiv.org/abs/2611.37942v1)