# Block Verification：联合验证草稿块，加速无损投机解码

投机解码中沿用已久的逐 token 验证，会在首个草稿被拒绝时直接丢弃后续候选，浪费本可保留的概率质量。Google Research 提出 **Block Verification（块验证）**，把验证对象改为不同长度的候选子块并联合协调接受概率与修正分布，在不改变输出分布的前提下多收草稿 token：在 PaLM-2-S 目标模型、PaLM-2-XXS 草稿模型、草稿长度 $\gamma=8$ 下，块效率平均提升 **8.30%**，相对 Token Verification 的墙钟速度平均再快 **6.49%**（相对自回归基线的加速从 2.30 倍升至 2.45 倍）。

## 核心机制：取最长通过子块

- **去掉 `break`**：传统 Token Verification 遇到拒绝即停止，只留连续前缀；Block Verification 对 $i=1,\dots,\gamma$ 每个前缀子块做随机检验，未通过就 `continue`，最终保留最长通过子块 $\tau$。
- **递推量 $\alpha_i$**：按 $\alpha_i=\min\{\alpha_{i-1}\mathcal{M}_b(X_i\mid\cdot)/\mathcal{M}_s(X_i\mid\cdot),1\}$（$\alpha_0=1$）递推，它恰好等于前 $i$ 个草稿 token 全部被保留的条件概率。
- **检验阈值与残差修正**：第 $i$ 步阈值 $h_i^{\mathrm{block}}=S_i/(S_i+1-\alpha_i)$（$i<\gamma$，末步取 $\alpha_\gamma$），其中 $S_i=\sum_{x'}\max\{\alpha_i\mathcal{M}_b-\mathcal{M}_s,0\}$。若 $\tau<\gamma$，从 $p_{\mathrm{res}}^{\mathrm{block}}\propto\max\{\alpha_\tau\mathcal{M}_b-\mathcal{M}_s,0\}$ 采样修正 token——大模型分布乘上 $\alpha_\tau$，只为更长子块未覆盖的概率差额补齐质量。
- **玩具例子**：在双 token 极简模型中，期望接受长度从传统的 $10/9$ 提升到部分信息下的 $11/9$（全信息理想值为 $12/9$）。

## 理论保证与实现开销

- **分布不变（定理 1）**：输出严格服从目标大模型分布，投机解码外循环完全不变。
- **期望长度最优（定理 2）**：在标准外循环中，固定迭代轮数后的期望输出 token 数在所有合法验证算法中最大，因此绝不差于 Token Verification。
- **即插即用**：大模型打分、KV cache 行为与标准流程一致，新增开销仅为 $O(\gamma)$ 步词表线性求和，无需改模型结构或重新训练草稿模型。实现时残差修正须用 $\alpha_\tau$ 而非循环末尾的 $\alpha_\gamma$。

## 实验结论与适用边界

- **PaLM-2 主结果**（8 个数据集，$\gamma=8$、XXS 草稿）：全部正收益。平均块效率从 3.41 升至 3.70（各集提升 7.00%–10.06%），墙钟额外加速 5.36%–8.14%。草稿越长、质量越好，相对收益越大；$\gamma=4$、XXS 时平均 WS 额外提升降至 2.49%。
- **Vicuna / Spec-Bench**：非零温度下全面胜出，$T=1.0$ 时块效率 +8.70%、墙钟 +6.07%；温度越低收益越小，$T=0$ 贪心解码退化为 Token Verification，没有额外加速。
- **批处理对比**：$B=8$ 时，SpecTr 和 SpecInfer 块效率虽更高，但多草稿占用并行算力，BlockV 只用一个草稿块就在 8 个数据集上取得最高墙钟加速。
- **Greedy 变体的教训**：去掉 $\alpha$ 截断虽提高单轮接受数，却必须修改后续目标分布来补偿，导致后续草稿更难命中，多轮块效率反而全面落后于标准 Block Verification。

> 本文参考自 [Block Verification Accelerates Speculative Decoding](https://arxiv.org/abs/2403.10444)