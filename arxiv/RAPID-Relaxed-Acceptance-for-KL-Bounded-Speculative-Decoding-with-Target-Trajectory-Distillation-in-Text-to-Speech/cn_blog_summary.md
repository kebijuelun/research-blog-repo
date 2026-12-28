# RAPID：用显式 KL 预算加速 TTS 投机解码

自回归 TTS 逐 token 解码慢，而语音的“一对多”特性又让严格投机解码频繁误拒合理草稿；RAPID 用显式单步 KL 预算放宽接受准则，同时锁住真实输出分布的偏移。配合 Target Traj. Drafter，它在 LibriSpeech-PC 上以 **1.96×** 加速取得 **2.120 WER**（Cactus 同速下为 2.135），在 Seed-TTS-eval 上以 **1.87×** 加速取得 **2.59 WER**（Cactus 为 1.86×、2.78）。

## 一、问题分析：为什么 TTS 的投机解码不好加速

同一句话可以有多种自然韵律与发音，对应不同 token 序列，严格验证因此大量拒绝听感合理的候选。已有放宽方案各有短板：SSD 给接受率加常数偏置，易让输出明显偏离目标；PCG 依赖声学分组且未优化运行时；Cactus 约束依赖当前提议的辅助分布，参数 $\delta$ 不直接等于最终输出边缘分布的 KL。

## 二、RAPID 方法：约束真实输出边缘分布的 KL 投影

### 2.1 直接优化输出边缘，闭式解是双边裁剪

设 $P$、$Q$ 为经过 top-$p$、top-$k$ 与 RAS 处理后的目标、草稿分布（RAS 重试被解析边缘化），$R$ 为“接受 + 拒绝后残差重采样”后的真实单步输出边缘。RAPID 求解：

$$R^\star=\arg\max_R \sum_v \min(R_v,Q_v)\quad \text{s.t.}\quad D_{\mathrm{KL}}(R\Vert P)\le\Delta$$

目标函数即分布重叠质量，也等于 $1-D_{\mathrm{TV}}(R,Q)$。最优解分三类：$\Delta=0$ 时 $R^\star=P$（退回严格 SD）；$D_{\mathrm{KL}}(Q\Vert P)\le\Delta$ 时 $R^\star=Q$（全接受）；一般情形下 $R_v^\star=\operatorname{clip}(Q_v,\ell P_v,uP_v)$，削平过高峰值、托底低概率 token。提议 $x$ 的接受概率为 $\min(1,uP_x/Q_x)$，拒绝后从 $(\ell P_v-Q_v)_+$ 归一化采样，严格拼回 $R^\star$，因此 KL 约束落在最终输出上。

在线求解采用二阶初始化 + 3 次 Newton + 3 次 settling，并用 vLLM/Triton 内核计算而不显式物化 $R$。RTX 4090 上单步平均增加 $31.6\,\mu\mathrm{s}$，仅占严格 SD 单步总耗时的 1.03%；实测单步 KL 始终压在预算内，而 SSD 长尾明显、Cactus 仍有离群点。

### 2.4 目标轨迹蒸馏：让草稿贴合推理分布

仅用文本让冻结目标模型按推理采样配置离线生成轨迹，再对 3 层轻量草稿做 teacher forcing，最小化过滤前 raw-softmax 分布到草稿的 KL。相比 ground-truth 上的 CE/KD 训练，它减少了上下文分布偏移，避免 KL 预算被浪费在纠正草稿系统性偏差上。

## 三、实验设置与主结果

主模型为 CosyVoice3 0.5B，草稿长度 $\gamma=3$、RAPID $\Delta=0.4$，并在 IndexTTS2 上验证泛化：

- **Seed-TTS-eval**：Target Traj. 严格 SD 已达 1.47×、2.22 WER；叠加 RAPID 后为 1.87×、2.59 WER，UTMOS 3.97，SIM 从纯目标 0.695 微降至 0.686。相对严格 SD，RAPID 带来 +27.11% 速度增幅，WER 仅增 +0.373，约为 CE/KD 组增量的一半。
- **LibriSpeech-PC**：RAPID 为 1.96×、2.120±0.152 WER、3.003 个接受 token，UTMOS 4.293 为全表最高；SSD 虽提速 1.73×，WER 却升至 2.710。
- **IndexTTS2**：Target Traj. + RAPID 保持目标模型的 2.27 WER，Accepted Tok. 1.936 高于 Cactus 的 1.865。人耳评测中 RAPID 的 CMOS 与 Cactus 区间重叠，SMOS 4.296 为最高。

## 六、局限、伦理与总结

RAPID 把 LLM-only RTF 从 0.052 降至 0.028（约降 46%），但流式/非流式端到端 RTF 仅从 0.125/0.126 降至 0.100/0.102，瓶颈在未改动的 flow decoder 与 vocoder。其他局限包括目标架构验证有限、尚未结合最新草稿架构，以及收益依赖训练与推理采样配置一致；部署合成语音仍需配合说话人授权与检测防护。

> 本文参考自 [RAPID: Relaxed Acceptance for KL-Bounded Speculative Decoding with Target-Trajectory Distillation in Text-to-Speech](http://arxiv.org/abs/2612.36890v1)