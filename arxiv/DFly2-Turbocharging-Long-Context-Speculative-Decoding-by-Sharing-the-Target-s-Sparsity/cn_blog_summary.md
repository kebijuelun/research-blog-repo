# DFly2：共享稀疏目标的缓存与位置选择，长上下文投机解码提速 62%–81%

DeepSeek-V4、GLM-5、Hy4 等长上下文模型已转向原生稀疏注意力——每层由 indexer 按 query 选好固定数量的位置。但为它们做投机解码加速的 drafter 仍沿用 dense 时代的老范式：自建一份随上下文增长的 KV cache。腾讯的 **DFly2** 思路很直接：**目标模型每一步都已经"选好缓存、选好位置"，drafter 直接复用这两份现成答案**，零自建 cache、零 scoring。效果实打实：接受长度比同配方训练的更强基线高 3.9%–10.5%（通用）、10.0%–31.5%（长上下文与 agentic，至 128K）；高并发 64K 负载吞吐提升 **62% 和 81%**。

## 为什么必须换范式：自建 cache 贵的不只是显存

drafter 自建上下文 KV（DFlash/DSpark 路线）带来四笔开销，三笔是系统性的：

- **Prefill**：必须在 prefill 实例上跑 injection 投影，拖慢首 token
- **前缀缓存**：drafter cache 占掉 DS-V4.1-Flash 每个缓存前缀**超五分之二**的显存
- **解码并发**：三个草稿层让每 token KV 增加四分之三，去掉后同一显存池 32K 下能装 **1.73 倍**请求
- **起草注意力**：固定预算读取仅占解码步的 4%–6%，而全量读取到 128K 涨到 14%–23%

滑窗只能缩小代价：128 token 窗口只覆盖 32K 上下文的 0.4%，长上下文接受长度损失 3%–12%。

## 关键测量：目标模型替 drafter 做好了两个选择

- **位置选择**：目标模型每步都在做 query-aware 的 top-$k$ scoring——这正是 MagicDec 当年想要却付不起的东西。在 15.8 万个 block 上实测，anchor 前一步做的选择在 block 内质量覆盖率**近九成**，而同尺寸滑窗不足两成。探针实验显示 indexer 的 query 能量集中在 RoPE 低频分量，选择随位置缓慢漂移而非跳变，所以"提前一步的选择"足以服务整个 block。
- **KV 缓存**：原生稀疏目标的 cache 本来就小（DS-V4.1-Flash 仅 4.4 KiB/token），drafter 自建一份反而是 1.76 倍的负担。

## 方法：五个零件，全部由"配对层"一次定死

DFly2 是三层 block-parallel drafter，每层与目标模型一个 DSA 层一对一配对：

- **KV sharing**：直接读配对层已缓存的 latent，drafter 对上下文一份不存——prefill、前缀缓存、并发三笔账按设计消失
- **Index sharing**：读取位置完全等于配对层 indexer 的 top-$k$（DS 上 512 + 128 近邻窗口），读取量不随上下文增长，三种架构零调参迁移
- **配对层初始化**：attention 权重复制、expert 子集抽取；顺带继承 indexer 共享的 query latent，让草稿 query 与所复用的选择天然对齐
- **Last-layer hidden injection**：补上无 cache 可读的末层状态，初始零门控
- **Intra-block correction**：两路回到上下文与块内前缀的注意力，零额外存储

训练为单阶段 LK 蒸馏，按 D-PACE 接受长度加权，serving 与训练看到完全相同的 latent 和位置。

## 实验：收益随上下文变长而扩大

基线（DFlash 全量、DSpark 滑窗及其受限版）由作者用完全相同的数据、配方、步数自训。结果：

- **接受长度**：18 个"目标×基线×格子"组合全胜；长上下文族优势 10.0%–31.5%，DFly2 继承了目标模型自身的长度泛化（Hy4 上超 32K 后 DFlash 接受长度跌至 1.08，不如不投机）
- **速度**：并发 1 下长上下文族快 6%–18%，agentic 族快 12%–30%；DFlash 因 prefill 开销在 agentic 集上端到端比不投机还慢
- **消融的诚实结论**：接受长度收益主要来自 **Index sharing**（拿掉 top-$k$ 是最大单项损失），KV sharing 对接受长度近中性、回报全在系统侧；近邻窗口仅 DS 值约 3%；要配对"自己有 indexer"的层（否则 12 格全降，损失 4.6%）
- **上限分析**：放宽读取到 2.6K 位置召回也只从 0.80 到 0.91——**目标模型的 top-$k$ 几乎握住了 drafter 能用到的全部信息**，边际收益极小

更一般的启示：推理加速的子系统应尽可能复用目标模型已为自身注意力付过费的信息，而不是另起炉灶再算一遍。

> 本文参考自 [DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity](http://arxiv.org/abs/2611.34776v1)