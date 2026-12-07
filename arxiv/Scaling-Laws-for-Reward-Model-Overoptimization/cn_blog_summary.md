# Scaling Laws for Reward Model Overoptimization：Goodhart 失效可被精确预测

对 reward model 使劲优化会"过拟合"到什么程度？这篇 OpenAI 的工作用合成设定把 Goodhart's Law 从格言变成了可测量、可外推的定量曲线：gold 奖励随优化强度呈"先升后降"，且能用解析函数形式**超前预测**未见过的优化区间。

## 方法：用金标准 RM 代替人类

- **合成环境**：用一个 6B 金标准 reward model 代替人类提供 ground truth；proxy RM（3M–3B）在其自动标注的 10 万条对比数据上训练。
- **两种优化方式**：PPO 强化学习与 best-of-n 采样。
- **度量**：横轴不用 KL，而用 $d = \sqrt{D_{\text{KL}}(\pi \| \pi_{\text{init}})}$；BoN 的 KL 有解析式 $\log n - \frac{n-1}{n}$。

## 核心结果：两种优化方式各有一个函数形式

- **BoN**：$R_{\text{bo}n}(d) = d(\alpha_{\text{bo}n} - \beta_{\text{bo}n} d)$（二次型）
- **RL**：$R_{\text{RL}}(d) = d(\alpha_{\text{RL}} - \beta_{\text{RL}} \log d)$（对数修正线性）

函数形式经**超前预测**验证：仅用 $n \le 1000$（约 6 nats KL）的数据拟合，成功预测 $n$ 达 60000（约 10 nats KL）的曲线走向。

## 系数平滑缩放：可预测安全优化区间

- BoN 的 $\alpha$、$\beta$ 随 RM 参数量近似对数变化；RL 中 $\alpha_{\text{RL}}$ 几乎与 RM 大小无关，$\beta_{\text{RL}}$ 随 RM 平滑下降——RM 越大，抗优化越强。
- 用 BoN 闭式解可直接预测峰值 gold 分数（$d = \alpha/2\beta$ 处），与实际吻合。

## 其他关键发现

- **数据量存在约 2000 条的临界阈值**：低于此 RM 几乎学不到东西；且独立数据量比训练步数重要（4 epoch × 2000 条无效，1 epoch × 8000 条有效）。验证 loss 是比 RM 大小更本质的鲁棒性指标。
- **大 policy 获益更少但不过优化更快**：1.2B → 6B，峰值 KL 与 proxy-gold gap 几乎不变。
- **KL penalty ≈ early stopping**：不改变 KL-gold frontier，反而使 proxy-gold gap 严格更大；因此实验均设 penalty 为 0。
- **迭代式 RLHF 收益为 $\beta_{\text{RL}} d \log k$**：随迭代次数对数增长，边际递减；回归型 Goodhart（由 $\alpha$ 捕捉）重训多少次也消不掉。

## 局限

对抗型 Goodhart 在当前模型规模下不存在，但未来强模型可能使其失效——届时这些平滑曲线可能整体失效，外推需谨慎。

> 本文参考自 [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)