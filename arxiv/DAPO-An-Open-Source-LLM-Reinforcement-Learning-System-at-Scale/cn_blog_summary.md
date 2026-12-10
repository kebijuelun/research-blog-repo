# DAPO：拆解四个训练细节，把 GRPO 从 30 分刷到 AIME 50 分

o1、DeepSeek-R1 证明了大规模 RL 是激发长推理能力的关键，但核心训练配方始终是黑盒，社区复现效果普遍差一大截。DAPO（字节 Seed × 清华 AIR）的思路是全部开源：算法、训练代码、数据集。结果足够硬：Qwen2.5-32B 基座上，朴素 GRPO 只有 AIME 2024 的 30 分，DAPO 拿到 **50 分**，且只用 **50% 训练步数**就超过 DeepSeek-R1-Zero-Qwen-32B 的 47 分。

## 背景：为什么你复现不出 R1 的 RL 效果

Test-time scaling 靠 RL 驱动长思维链，但工业界训练细节不公开。朴素 GRPO 在同基座上只有 30 分，排查发现**熵坍缩、奖励噪声、训练不稳定**等问题互相纠缠，说明 R1 论文确实省略了关键细节。

## 预备知识：从 PPO 到 GRPO

GRPO 砍掉价值函数：同一问题采样一组回答，用组内奖励均值和标准差归一化得到优势，天然适合答案可验证的数学任务。DAPO 的两个前置决策：

- **去掉 KL 惩罚项**：长推理训练本就需要大幅偏离 base model，KL 约束反而拖后腿。
- **规则奖励代替奖励模型**：答案对 +1、错 -1，简单且难以 hack。

## DAPO 算法总览：四个技巧的"微手术"

- **Clip-Higher**：上截断卡死了低概率探索 token 的上升通道（被截断 token 平均概率普遍低于 0.2）。把截断上下限解耦为 $\varepsilon_{\text{low}}$ 和 $\varepsilon_{\text{high}}$，调高上限给探索留空间，策略熵明显抬升。
- **Dynamic Sampling**：一组全对或全错的样本优势为零、梯度消失，且随训练越来越多。做法是过采样后过滤掉这些组，只保留"有对有错"的样本填满 batch，收敛反而更快。
- **Token-Level Policy Gradient Loss**：样本级损失让长回答里每个 token 贡献被摊薄，还纵容乱码复读导致长度不健康膨胀。改为按全 batch 总 token 数归一，长序列贡献与 token 数成正比，训练稳定性显著提升。
- **Overlong Reward Shaping**：被截断样本的惩罚性奖励引入大量噪声。两步解决：Overlong Filtering 直接 mask 掉截断样本；再叠加 Soft Overlong Punishment，在软区间内线性加罚、超上限才罚满 -1，温和引导模型避免冗长。

### 数据集：DAPO-Math-17K

网页题库答案格式五花八门，规则解析易错。团队受 AIME 启发，用 LLM 把答案统一改写成整数（如把 $\frac{a+\sqrt{b}}{c}$ 型答案改为求 $a+b+c$），配四步思维框架抑制幻觉，得到 17K 个 prompt 的 DAPO-Math-17K。

## 实验：每一步改造都在涨分

基于 verl 框架训练（512 prompt × 每组 16 个采样、$\varepsilon_{\text{low}}=0.2$、$\varepsilon_{\text{high}}=0.28$、AIME avg@32）。渐进式结果：

| 配置 | AIME24 |
| --- | --- |
| DeepSeek-R1-Zero-Qwen-32B | 47 |
| Naive GRPO | 30 |
| + Overlong Filtering | 36 |
| + Clip-Higher | 38 |
| + Soft Overlong Punishment | 41 |
| + Token-level Loss | 42 |
| + Dynamic Sampling（DAPO） | **50** |

### 训练动力学：四个必须盯死的监控指标

大规模 RL 是系统工程，必须持续监控：**回答长度**（与稳定性强相关）、**奖励曲线**（训练奖励与验证准确率相关性很小，提示过拟合）、**生成熵**（过低探索枯竭、过高乱码复读）、**生成概率**（与熵互为镜像，熵缓慢上行、概率缓慢下行最有利）。

### Case Study：反思行为是"长"出来的

训练中模型会涌现出初期不存在的推理模式——典型如"反思与回溯"：解题中途停下、换角度重想、推翻重来。RL 用显式奖励激励出了监督学习很难教出的元认知行为。

## 总结与展望

四个技巧不引入新架构，全是对训练目标的精准微手术，可叠加生效、逐级涨分；算法、训练代码、数据集完全开源。后续方向包括向代码、Agent 等可验证任务迁移，以及研究反思行为在 RL 中的涌现机制。

> 本文参考自 [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)