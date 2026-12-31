# Bifocal：近私有环、远共享目标 KV 的长文起草

长上下文投机解码里，草稿模型想猜得准就需要远端证据，但全量私有 KV 随长度线性膨胀、挤占目标模型并发。美团 LongCat 团队的 Bifocal 用“近处私有、远处直读目标 KV”打破这一矛盾：在 $128\text{K}$ 下把私有草稿 KV 减少 **99.6%–99.9%**，同时保持完整自回归并发，并分别取得 LongCat 集群 **$1.60\times$ AR**、Qwen3-8B **$1.87\times$–$1.94\times$ AR** 的吞吐。

## 核心方法：近私有与远共享的统一 Softmax

草稿上下文被拆成互不重叠的三段，放进同一个 Softmax：

- **近处 $O(1)$ 私有环**：永久保留 $16$ 个 attention sinks 和最近 $512$ 个 token，共 $528$ 槽，prefill 后也只写这 $528$ 槽，显存与序列长度无关。
- **远处零拷贝直读**：直接借用目标模型指定信号层的注意力质量（跨 query heads 汇总最近 $q$ 个 query），按页或按 token 选出最多 $496$ 个远端槽位，原地读取目标 GPU KV，不存私有副本。稀疏信号层用增量信号环打分，稠密目标可每隔 $s$ 轮刷新索引。
- **紧凑 Re-RoPE**：把 sink、远端证据、局部窗口和草稿块压进最长 $1{,}024+\gamma$ 的连续相对位置窗口，消除远端位置断层；去掉它会让 MLA 5-Bench 接受长度从 $5.69$ 崩到 $3.47$。

## 从 MLA 到 GQA：Bifocal-Anchor 对齐子空间

MLA 目标与草稿共享压缩潜在空间，直接拼接即可；GQA 的私有 KV 与目标 KV 子空间错位，未对齐的联合 Softmax（JointLSE）会在训练早期被近场压制，导致最后一层远端注意力塌陷到 **$1.23\%$（4B）** 和 **$4.19\%$（8B）**。

Bifocal-Anchor 让近场也锚定目标基底：目标 key 先逆 RoPE，再经恒等初始化的 $W_K, W_V$ 投影；近场只在其上叠加零初始化缩放 $\alpha_K,\alpha_V$ 的私有残差，远场按需计算共享投影。两者仍通过在线 log-sum-exp 合并进同一 Softmax，并由融合 Triton kernel 完成 gather、投影与 Re-RoPE；late value projection 利用结合律先加权再投影，满占用下减少 **$7.75\times$** 的 $W_V$ 投影行数。

## 关键结果：小缓存反超全量历史

- **MLA（LongCat-Flash-Lite）**：私有 KV 仅 **$1.74\,\text{MiB}$**，5-Bench 平均接受长度 **$5.64$**，超过占 $2.50\,\text{GiB}$ 的 GPU HiDraft（$5.51$）。省下的显存让 PublicLong-64 并发从 HiDraft 的 $B=72$ 提升到 $B=96$，吞吐高 $11.0\%$，无需主机锁页内存；刷新步长调到 $s=4$ 时仍保留 $5.53$ 接受长度，集群吞吐升至 $1.97\times$ AR。
- **GQA（Bifocal$^{\ast}$，Qwen3-4B / 8B）**：私有 KV 均为 **$10.31\,\text{MiB}$**，5-Bench 平均接受长度 **$2.61$ / $2.65$**，超过 DSpark（$2.28$ / $2.32$）和全量历史的 HiDraft（$2.56$ / $2.59$）。消融中远端注意力终值回到 $24.03\%$ 和 $29.08\%$；去掉近场残差会掉到 $2.17$ / $2.05$，说明共享基底与私有残差缺一不可。
- **系统效率**：Qwen3-8B 的草稿 KV 初始化从 HiDraft 的 $75.17\,\text{ms}$ 降到 **$2.38\,\text{ms}$**（快 $31.6$–$35.8\times$）；在 $141\,\text{GiB}$ 和 $80\,\text{GiB}$ 预算下都保住 AR 的最大并发，吞吐分别达 $1.87\times$ 和 $1.94\times$ AR。远端分支加合并仅 $0.23\,\text{ms}$，比从锁页主机内存取 KV 快 **$7.6\times$**。

> 本文参考自 [Bifocal: Decoupled Near-Private and Far-Shared KV Drafting for Long-Context Speculative Decoding](https://arxiv.org/abs/2612.47059v1)