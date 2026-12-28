# RAPID：用显式 KL 预算加速 TTS 投机解码

基于 LLM 的自回归文本转语音（Text-to-Speech, TTS）系统在生成语音 token 时很慢，而投机解码（Speculative Decoding, SD）虽然能提速，却因语音的一对多特性在严格校验下拒绝率偏高。放宽校验确实能提高接受率，但 SSD、Cactus 等方法容易让实际输出分布偏离目标模型，导致识别错误率上升。RAPID 的思路是直接把“放宽校验”写成一个带单步 KL 散度预算的接受率最大化问题，求出理论最优的接受与残差重采样规则，再配合目标模型轨迹蒸馏缩小草稿与目标分布的差距。在 LibriSpeech-PC 上，RAPID 配合 Target Traj. Drafter 达到 1.96× 加速，WER 为 2.120（Cactus 同为 1.96×，WER 为 2.135）；在 Seed-TTS-eval 上，它以 1.87× 加速取得 2.59 的 WER，优于 Cactus 的 1.86× 和 2.78 WER。

## 一、问题分析：为什么 TTS 的投机解码不好加速

自回归 TTS 模型（如 CosyVoice3、LLASA、Qwen3-TTS 等路线）一个 token 接一个 token 地生成离散语音序列，解码延迟主要卡在串行步数上。投机解码用一个小草稿模型先猜出一段候选 token，再让大目标模型一次性并行打分验证；严格验证（strict SD）配合拒绝采样能够保持目标分布不变，因此是“无损加速”。

但语音生成天然是**一对多**的：同一句话可以有多种同样自然、同样合理的韵律和发音实现，对应完全不同的离散 token 序列。草稿模型猜出的某个候选序列即使听感完全合理，也未必是目标模型在这个位置想选的 token。结果就是严格验证频繁拒绝“好草稿”，理论并行度被低接受率吃掉。

已有方法尝试放宽接受准则，但各有代价：

- **SSD** 给接受率加了一个常数偏置，实现简单，却可能让部分解码位置的输出分布明显偏离目标。
- **PCG** 按声学相似度把 token 分组，在组内做精确拒绝采样但保留草稿 token；它依赖分组粒度，而且论文中未优化运行时，因此没有报告其实测加速比。
- **Cactus** 在一个 KL 预算内约束“与具体提议相关的辅助分布”，参数 $\delta$ 并不直接等于最终输出边缘分布相对目标分布的 KL 散度。
- 其他放宽路线包括典型性接受（typical acceptance）、回退/回滚策略、学习得到的 judge 模块、潜在空间 token 可替换性，以及 LANTERN 的总变差（TV）约束、COOL-SD 的 TV 上界最小化重采样。它们要么不直接控制最终边缘分布的 KL，要么优化的是上界而非给定预算下的接受率。

于是核心矛盾很清晰：**怎样提高草稿接受率，同时把实际生成结果偏离目标分布的程度显式地锁死在一个可解释的预算内？**

## 二、RAPID 方法：约束真实输出边缘分布的 KL 投影

### 2.1 把放松校验写成 KL 约束优化

设语音 token 词表为 $\mathcal{V}$，概率单纯形为 $\mathcal{S}_{\mathcal{V}}$。在某个解码历史下，$P$ 和 $Q$ 分别表示经过完整采样管线（top-$p$、top-$k$ 以及重复感知采样 RAS）处理后的目标分布和草稿分布。这里 RAS 的重试步骤被解析地边缘化了：如果某个从 top-$p$/top-$k$ 截断分布采出的 token 触发重复判定，就用剔除该 token 后的未截断分布重新采样；验证时直接使用合并后的边缘分布，而不是显式重抽。

令 $R \in \mathcal{S}_{\mathcal{V}}$ 为经过“接受草稿 + 拒绝后残差恢复”之后，实际输出一个 token 的边缘分布。RAPID 优化的不是某个中间辅助分布，而是这个 $R$：

$$
R^\star \in \arg\max_{R \in \mathcal{S}_{\mathcal{V}}} \sum_{v \in \mathcal{V}} \min(R_v, Q_v) \quad \text{s.t.} \quad D_{\mathrm{KL}}(R \Vert P) \le \Delta
$$

目标函数 $\mathcal{A}(R,Q)=\sum_v \min(R_v,Q_v)$ 是分布重叠质量（overlap）。如果提议 token 从 $Q$ 中采出，最大可能接受的提议质量恰好等于这个重叠量；它同时等于 $1-D_{\mathrm{TV}}(R,Q)$。因此，这个式子的含义非常直白：**在真实输出分布偏离目标不超过 $\Delta$ 的前提下，让每一步能接受的草稿 token 尽可能多。**

这个凸优化问题有漂亮的闭式结构，最优解只有三种情况：

1. $\Delta = 0$：唯一最优解是 $R^\star = P$，直接退化为严格 SD。
2. $D_{\mathrm{KL}}(Q \Vert P) \le \Delta$：草稿本身已经在预算内，最优解是 $R^\star = Q$，所有草稿提议都可以接受。
3. $0 < \Delta < D_{\mathrm{KL}}(Q \Vert P)$：这是最常见的一般情形，存在 $0 < \ell < 1 < u$，使得

$$
R_v^\star = \operatorname{clip}(Q_v,\ \ell P_v,\ u P_v)
$$

其中 $\operatorname{clip}(a,b,c)=\min(\max(a,b),c)$，$\ell$ 和 $u$ 是似然比 $Q_v/P_v$ 的下、上裁剪阈值，由归一化条件和 KL 预算共同决定。

这个双边裁剪的直觉很形象：目标分布 $P$ 是“安全底座”，草稿分布 $Q$ 不能比 $P$ 高得离谱（上限 $uP_v$），也不能被压得过低（下限 $\ell P_v$）。太激进的草稿峰值被削平，太冷门的 token 被托底，中间地带则原样保留草稿。

在具体执行时，对从 $Q$ 采出的提议 $x$，其接受概率和拒绝后的残差分布 $G$ 为：

$$
\alpha(x) = \min\left(1,\ \frac{u P_x}{Q_x}\right), \qquad G_v \propto (\ell P_v - Q_v)_{+}
$$

其中 $(z)_+ = \max(z,0)$，$G$ 在词表上归一化。若 $R^\star = Q$，则全部接受、无需残差采样。被完整接受的草稿块之后，bonus token 仍从目标分布 $P$ 中采样。被接受部分和残差部分合起来，严格拼回 $R^\star$，所以 KL 约束落在最终真正输出的分布上，而不是纸面代理上。

这也是 RAPID 与 Cactus 最关键的区别：Cactus 约束的是依赖当前采到提议的辅助分布，因此参数 $\delta$ 不能保证整体输出边缘的 KL；RAPID 直接对单步输出边缘 $R$ 做约束。LANTERN 约束 TV 距离，COOL-SD 最小化 TV 上界，而 RAPID 在指定 KL 预算下刻画接受率前沿。通用的无损加速技术（Medusa 的多头草稿、EAGLE 的特征级自回归、SpecInfer 的树验证、硬件感知调度等）与 RAPID 是正交的，可以叠加使用。

### 2.2 为什么最优解是裁剪：附录推导梳理

为了让结论可追溯，这里把论文附录的关键推导串起来。对任意给定的 $R$，最大的接受质量是 $\sum_v \min(R_v,Q_v)$，对应的接受规则是以 $\min(1,R_v/Q_v)$ 的概率接受提议 $v$。定义拒绝概率：

$$
\rho = 1 - \sum_v \min(R_v,Q_v) = \sum_v (R_v - Q_v)_+
$$

当 $\rho > 0$ 时，拒绝后从残差分布 $G_v = (R_v-Q_v)_+/\rho$ 采样。每个 token 最终被输出的总质量就是 $\min(R_v,Q_v)+\rho G_v = R_v$；若 $\rho=0$，则 $R=Q$，全部接受。这保证了“按 $R$ 约束 KL”在数学上严格成立。

在非平凡情形（$0<\Delta<D_{\mathrm{KL}}(Q\Vert P)$）下，最优点的 KL 约束一定是紧的（active）：如果还有剩余预算，把 $R$ 往 $Q$ 的方向挪一点点，仍然可行，且重叠质量会严格增加。同时，最优解必须处处为正（full support）：若某坐标 $R_i^\star=0<Q_i$，归一化意味着存在 $j$ 使 $R_j^\star>Q_j$；把无穷小质量从 $j$ 移到 $i$，重叠增加，而 $R_i\log(R_i/P_i)$ 在 0 处的方向导数为 $-\infty$，KL 反而下降，产生矛盾。

接下来对负重叠最小化问题引入拉格朗日乘子 $\eta \ge 0$ 和 $\nu \in \mathbb{R}$：

$$
\mathcal{L}(R,\eta,\nu) = -\sum_v \min(R_v,Q_v) + \eta\left(D_{\mathrm{KL}}(R\Vert P)-\Delta\right) + \nu\left(\sum_v R_v - 1\right)
$$

问题凸且满足 Slater 条件。在非平凡情形下，若 $\eta=0$ 会推出归一化矛盾，因此 $\eta>0$。记 $-\min(R_v,Q_v)$ 的次梯度为 $h_v$：当 $R_v<Q_v$ 时为 $-1$，当 $R_v=Q_v$ 时属于 $[-1,0]$，当 $R_v>Q_v$ 时为 $0$。KKT 驻点条件给出：

$$
0 \in h_v + \eta\left(\log\frac{R_v}{P_v}+1\right) + \nu
$$

令 $\ell=\exp(-1-\nu/\eta)$、$u=\exp(-1-\nu/\eta+1/\eta)$，立即可见 $u>\ell$，且驻点条件逐段化简后正好就是 $R_v^\star=\operatorname{clip}(Q_v,\ell P_v,uP_v)$。归一化迫使 $\ell \le 1 \le u$；又因为 KL 约束紧且 $\Delta>0$，$R^\star \ne P$，所以必有 $\ell<1<u$。

为了数值求解，定义三个活跃集合（active sets）及其统计量：

$$
\mathcal{U} = \{v: Q_v > uP_v\}, \quad \mathcal{L} = \{v: Q_v < \ell P_v\}, \quad \mathcal{M} = \mathcal{V}\setminus(\mathcal{U}\cup\mathcal{L})
$$

$$
A = \sum_{\mathcal{U}} P_v, \quad B = \sum_{\mathcal{L}} P_v, \quad q_M = \sum_{\mathcal{M}} Q_v, \quad K_M = \sum_{\mathcal{M}} Q_v \log\frac{Q_v}{P_v}
$$

代入 $R^\star$ 的裁剪形式，归一化与 KL 约束变成关于 $(\ell,u)$ 的两元方程组：

$$
uA + \ell B + q_M = 1
$$

$$
uA\log u + \ell B\log \ell + K_M = \Delta
$$

麻烦在于 $\mathcal{U},\mathcal{L},\mathcal{M}$ 本身又依赖 $(\ell,u)$：阈值一动，哪些 token 被裁剪就会变。如果对每次迭代都全词表排序划分集合，代价不低，这也是后面有界轮次近似算法的出发点。

> 博主点评：这个推导最漂亮的地方在于把“离散 token 接不接受”的随机算法问题，转化成了对输出分布 $R$ 的凸投影问题。先求最优 $R$，再反推接受概率 $\alpha(x)$ 和残差 $G$，既保证了单步边缘分布严格可控，又不需要对接受规则做启发式搜索。

### 2.3 有界轮次阈值近似与 vLLM/Triton 实现

为了避免全词表排序并满足在线解码的实时要求，RAPID 使用“二阶初始化 + 3 次 Newton 更新 + 3 次 settling 更新”的固定预算近似求解器，并用概率下限 $10^{-30}$ 后重新归一化来保证 $P_v,Q_v>0$。实现中取 $\epsilon_{\mathrm{m}}=\epsilon_{\ell}=\epsilon_{\mathrm{d}}=10^{-7}$，投影验证容差 $\epsilon_{\mathrm{val}}=5\times10^{-5}$。

先用 $\mathcal{U}_0=\{v:Q_v>P_v\}$、$\mathcal{L}_0=\{v:Q_v<P_v\}$ 计算 $A_0,B_0$。若任一方向质量小于等于 $\epsilon_{\mathrm{m}}$（数值退化平台），直接令 $R=P$；注意这是工程上的数值状态，不代表质量极小但非零时数学严格最优仍是 $P$。否则做二阶初始化：

$$
u_0 = 1 + \sqrt{\frac{2\Delta B_0}{A_0(A_0+B_0)}}, \qquad \ell_0 = \max\left(1 - \sqrt{\frac{2\Delta A_0}{B_0(A_0+B_0)}},\ \epsilon_{\ell}\right)
$$

每次 Newton 精炼时，根据当前 $u$ 先算临时下阈值：

$$
\ell_{\mathrm{tmp}} = \operatorname{clip}\left(\frac{1-q_M-Au}{B},\ \epsilon_{\ell},\ 1\right)
$$

再评估当前 KL 残差与牛顿方向：

$$
K(u) = Au\log u + B\ell_{\mathrm{tmp}}\log\ell_{\mathrm{tmp}} + K_M, \qquad d(u) = A\log\frac{u}{\ell_{\mathrm{tmp}}}
$$

当未裁剪的归一化值 $(1-q_M-Au)/B$ 严格落在 $(\epsilon_{\ell},1)$ 内时，$K(u)$ 就是当前活跃集合下的精确 KL，$d(u)$ 是其导数；在裁剪边界上则作为带保护的残差和方向使用。若 $A,B$ 退化、$K(u)$ 或 $d(u)$ 非有限、或 $d(u)\le\epsilon_{\mathrm{d}}$，跳过本次精炼并保留旧值。

有效的 Newton 候选会被限制在安全区间内，为下裁剪质量留出空间：

$$
u_{\max} = \max\left(\frac{1-q_M-B\epsilon_{\ell}}{A},\ 1\right), \qquad \widehat{u} = \operatorname{clip}\left(u - \frac{K(u)-\Delta}{d(u)},\ 1,\ u_{\max}\right)
$$

对应的下候选为 $\widehat{\ell}=\operatorname{clip}((1-q_M-A\widehat{u})/B,\epsilon_{\ell},1)$。如果 $(\widehat{\ell},\widehat{u})$ 保持活跃集合成员不变，就全额采用 $\widehat{u}$；否则做阻尼 $u_{\mathrm{n}}=0.75u+0.25\widehat{u}$。然后在确定的 $u_{\mathrm{n}}$ 下重新计算 $\ell_{\mathrm{n}}$ 并成对提交，保证归一化一致。

3 次 Newton 之后固定 $u$，再做 3 次下阈值 settling 更新：只要 $B>\epsilon_{\mathrm{m}}$，就反复执行 $\ell \leftarrow \operatorname{clip}((1-q_M-uA)/B,\epsilon_{\ell},1)$ 并重算活跃统计。最后重构 $R$，检查有限性、归一化、支撑集以及 $D_{\mathrm{KL}}(R\Vert P)\le\Delta+\epsilon_{\mathrm{val}}$；任何一项失败都回退到严格 SD（$R=P$）。

算法主流程可以概括为：

1. 先算 $K_Q=D_{\mathrm{KL}}(Q\Vert P)$；若 $K_Q\le\Delta$，直接返回全接受（$R=Q$）。
2. 计算初始 $(A_0,B_0)$，若数值退化则返回 $R=P$；否则用二阶公式初始化 $(\ell,u)$。
3. 执行固定 3 步带保护与阻尼的 Newton 更新，再执行 3 步固定 $u$ 的下阈值 settling。
4. 重构并验证 $R$，通过则返回松弛阈值 $(\ell,u)$，失败则回退严格 SD。

工程上，作者在 vLLM 中实现了自定义 Triton kernel：复用过滤后的 logits 和预计算的 blockwise softmax 统计，在内核里重建所需的 log 概率，**完全不显式物化 $R$**，每个验证行只存阈值、状态标志和诊断信息等 $O(1)$ 额外状态。代码已开源在 `https://github.com/slpr-lab/RAPID`。

在 RTX 4090 上、草稿长度 $\gamma=3$ 的实测中，RAPID 相比严格 SD 平均每解码步增加 $31.6\,\mu\mathrm{s}$（Cactus 为 $1.8\,\mu\mathrm{s}$，SSD 为 $1.6\,\mu\mathrm{s}$），但这 $31.6\,\mu\mathrm{s}$ 只占严格 SD 单步总耗时（含草稿与 prefill）的 1.03%。论文也说明该测量没有单独剥离投影 kernel 自身的开销。

求解精度方面，在 Seed-TTS-eval、$\Delta=0.4$ 下与参考解对比：3 次 Newton + 3 次 settling 保留了参考平均重叠的 96.8%，平均差距为 2.50 个百分点。所有评估草稿位置中（包括早期拒绝后被丢弃的位置），8.87% 使用了严格 SD（其中投影验证失败占 6.04%，数值退化平台占 2.83%），因此 91.13% 的位置仍在做松弛验证。

### 2.4 目标轨迹蒸馏：让草稿在真实推理分布下对齐

光有输出端的 KL 约束还不够：如果草稿分布 $Q$ 离目标 $P$ 太远，同样的 KL 预算很快就会被用光，接受率还是上不去。传统蒸馏在 ground-truth 语音序列上做 teacher forcing，但推理时草稿模型面对的是目标模型自己生成的上下文，训练与测试上下文存在明显 mismatch。

RAPID 采用 **Target-Trajectory Distillation（目标轨迹蒸馏）**：对每个文本 prompt，用冻结的目标模型按与推理完全相同的采样配置（top-$p$、top-$k$、RAS）离线生成语音 token 序列，剔除终止符后保留轨迹；然后在草稿模型上对这些目标轨迹做 teacher forcing，最小化从目标模型过滤前 softmax 分布（raw-softmax，即应用 top-$p$、top-$k$、RAS 过滤之前）到草稿分布的 KL 散度。

这里有两个细节值得注意。第一，蒸馏用的是**目标模型生成的上下文**而不是 ground-truth 上下文，减少了训练—推理分布偏移；它不同于 DistillSpec 强调草稿侧 on-policy 数据的做法，也不同于 GKD、MiniLLM 在 student 生成序列上训练的思路——RAPID 是“目标模型出题（生成轨迹），草稿模型在 teacher forcing 下抄作业”。第二，蒸馏 KL 作用在过滤前的 raw-softmax 分布上，而验证时的 $P,Q$ 是过滤和 RAS 边缘化后的分布，两者职责不同：前者塑造底层概率模型，后者负责解码时的精确约束。

草稿模型本身也很轻：只保留 3 个 decoder 层，从目标模型初始化并复用 embedding 层和输出 head；具体选目标模型的第一层、最后一层，以及文本—语音对齐最强的一个中间层。对比基线 CE Drafter 和 KD Drafter 使用完全相同的 3 层架构，只是在 LibriTTS 的 ground-truth 序列上分别用交叉熵和 KL 散度训练。

训练数据为 LibriTTS train split（24 kHz 英文有声书语料，约 585 小时、2456 位说话人）。目标轨迹由冻结目标模型在无参考音频、仅给文本和固定指令的条件下生成，使用与推理一致的 top-$p$/top-$k$/RAS。每个草稿训练 50,000 步，batch size 为 16，在单张 NVIDIA V100 16GB 上训练，学习率 $5\times10^{-4}$，warmup 500 步，配合指数学习率调度。目标轨迹生成和所有推理测速均在单张 NVIDIA RTX 4090 24GB 上完成。

## 三、实验设置与主结果

### 3.1 评测基准与指标口径

主目标模型是 CosyVoice3 0.5B，额外在 IndexTTS2 上验证泛化。评测使用两个英文 zero-shot TTS 基准：

- **Seed-TTS-eval test-en**：1,088 条样本，参考音频时长 3–20 秒，WER 遵循 Seed-TTS 协议。
- **LibriSpeech-PC test-clean 子集**：1,127 个配对，目标音频 4–10 秒、总计约 2 小时，WER 遵循 F5-TTS 协议。

WER 用 faster-whisper（Whisper-large-v3）计算；说话人相似度 SIM 是 WavLM-Large 的 ECAPA-TDNN 提取嵌入后的余弦相似度；自然度用神经 MOS 预测器 UTMOS 估计。

所有生成实验使用草稿长度 $\gamma=3$、top-$p=0.8$、top-$k=25$ 和 RAS。每个样本上所有方法共享同一 prompt、同一采样随机种子和相同的采样过滤配置。Speedup 定义为纯目标模型运行的总 vLLM 生成时间除以各方法的 vLLM 生成时间；Accepted Tok.（Acc. Tok.）是每个投机解码步平均输出的 token 数，等于 1 加上平均接受的草稿 token 数（全接受时的 bonus token 也计入输出）。PCG 因运行实现未优化而不报告加速比。

### 3.2 Seed-TTS-eval：同速下 WER 更低

下表是 Seed-TTS-eval 1,088 条样本上的单次运行结果（WER 越低越好，Speedup、SIM、UTMOS、Accepted Tok. 越高越好）：

| Method | Speedup | WER ↓ | SIM ↑ | UTMOS ↑ | Accepted Tok. ↑ |
| --- | --- | --- | --- | --- | --- |
| CosyVoice3 (Target) | 1.00× | 2.23 | 0.695 | 3.97 | 1.00 |
| CE Drafter | 1.29× | 2.30 | 0.695 | 3.95 | 1.92 |
| CE + SSD ($\beta=0.12$) | 1.46× | 4.70 | 0.686 | 3.94 | 2.17 |
| CE + PCG ($\theta=0.075$) | -- | 3.29 | 0.693 | 3.90 | 2.06 |
| CE + Cactus ($\delta=0.05$) | 1.60× | 3.22 | 0.686 | 3.94 | 2.44 |
| CE + RAPID ($\Delta=0.4$) | 1.62× | 3.04 | 0.684 | 3.95 | 2.50 |
| KD Drafter | 1.41× | 2.29 | 0.693 | 3.94 | 2.12 |
| KD + SSD ($\beta=0.12$) | 1.54× | 3.76 | 0.691 | 3.93 | 2.36 |
| KD + PCG ($\theta=0.075$) | -- | 3.24 | 0.693 | 3.91 | 2.24 |
| KD + Cactus ($\delta=0.05$) | 1.66× | 3.56 | 0.685 | 3.95 | 2.66 |
| KD + RAPID ($\Delta=0.4$) | 1.68× | 3.15 | 0.686 | 3.94 | 2.70 |
| Target Traj. Drafter | 1.47× | 2.22 | 0.698 | 3.95 | 2.18 |
| Target Traj. + SSD ($\beta=0.12$) | 1.63× | 3.00 | 0.692 | 3.96 | 2.45 |
| Target Traj. + PCG ($\theta=0.075$) | -- | 2.68 | 0.693 | 3.93 | 2.32 |
| Target Traj. + Cactus ($\delta=0.05$) | 1.86× | 2.78 | 0.683 | 3.97 | 2.82 |
| Target Traj. + RAPID ($\Delta=0.4$) | 1.87× | 2.59 | 0.686 | 3.97 | 2.88 |

这张表能读出两条主线：

- **草稿训练方式本身就决定了严格 SD 的起点。**严格 SD（$\Delta=0$）下，CE、KD、Target Traj. 三种草稿每步分别输出 1.92、2.12、2.18 个 token，对应加速 1.29×、1.41×、1.47×。Target Traj. 严格 SD 的 WER 甚至低到 2.22（目标模型为 2.23），说明在目标自身采样分布上对齐后，草稿不仅能多猜中，还没有牺牲输出质量。
- **RAPID 在每组草稿上都压过了同组放松基线。**配合 Target Traj. Drafter 时，RAPID 达到 1.87× 加速和 2.59 WER，对比 Cactus 的 1.86× 和 2.78 WER：速度略高，WER 还低了 0.19。对比 SSD（1.63×、3.00 WER）和未报告加速的 PCG（2.68 WER），优势更明显。CE 和 KD 组也呈现相同规律：RAPID 在略高的加速比下取得比 Cactus 低 0.18 和 0.41 的 WER。

代价方面，RAPID 的 UTMOS 保持得很好（Target Traj. 组 3.97，与 Cactus 及目标模型同档或略高），SIM 有小幅且不一致的下降（Target Traj. + RAPID 为 0.686，纯目标为 0.695，严格 SD 草稿为 0.698）。

### 3.3 LibriSpeech-PC：1.96× 加速下 WER 与目标几乎持平

LibriSpeech-PC test-clean 子集（1,127 对）报告三次运行的均值和标准差，这里仅列出使用 Target Traj. Drafter 的松弛对比行以及纯目标基线：

| Method | Speedup ↑ | WER ↓ | SIM ↑ | UTMOS ↑ | Accepted Tok. ↑ |
| --- | --- | --- | --- | --- | --- |
| CosyVoice3 (Target) | 1.00× | 1.986 ± 0.068 | 0.694 ± 0.000 | 4.277 ± 0.006 | 1.000 |
| Target Traj. Drafter（严格 SD） | 1.57× | 2.048 ± 0.122 | 0.695 ± 0.001 | 4.280 ± 0.003 | 2.303 ± 0.007 |
| Target Traj. + SSD ($\beta=0.12$) | 1.73× | 2.710 ± 0.194 | 0.691 ± 0.001 | 4.282 ± 0.002 | 2.576 ± 0.003 |
| Target Traj. + PCG ($\theta=0.075$) | -- | 2.517 ± 0.062 | 0.694 ± 0.001 | 4.263 ± 0.005 | 2.424 ± 0.001 |
| Target Traj. + Cactus ($\delta=0.05$) | 1.96× | 2.135 ± 0.102 | 0.687 ± 0.001 | 4.291 ± 0.002 | 2.954 ± 0.002 |
| Target Traj. + RAPID ($\Delta=0.4$) | 1.96× | 2.120 ± 0.152 | 0.687 ± 0.001 | 4.293 ± 0.000 | 3.003 ± 0.004 |

在 LibriSpeech-PC 上，RAPID 与 Cactus 都达到 1.96× 加速，RAPID 的 WER 更低（2.120 对 2.135），Accepted Tok. 更高（3.003 对 2.954），UTMOS 为全表最高的 4.293。与纯目标模型的 1.986 WER 相比，RAPID 只增加了约 0.134；SSD 虽然也有 1.73× 加速，WER 却恶化到 2.710。

## 四、速度—质量前沿、KL 分布与补充实验

### 4.1 放宽强度扫描：RAPID 的前沿更靠外

仅看单个工作点还不够，论文进一步扫描放宽强度，比较 WER 与每步产出 token 数之间的折中曲线。

![Seed-TTS-eval 上不同放松方法的 WER 与每步 token 数折中](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RAPID-Relaxed-Acceptance-for-KL-Bounded-Speculative-Decoding-with-Target-Trajectory-Distillation-in-Text-to-Speech/figures/tradeoff_relaxation.png)

> 图解：该子图使用同一个 Target Traj. Drafter，横轴为每个投机步的平均产出 token 数，纵轴为 WER；读图时看相同 WER 下谁的位置更靠右（每步产出更多 token）、相近产出下谁的 WER 更低。RAPID 的经验前沿最强，在相近 WER 下产出更多 token，或相近产出下 WER 更低。Cactus 是最接近的对手，但随着放松强度加大，WER 恶化得更快；RAPID 在 $\Delta$ 增加到 0.2 之前 WER 几乎不退化。

![三种草稿模型下 RAPID 的 WER 与每步 token 数折中](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RAPID-Relaxed-Acceptance-for-KL-Bounded-Speculative-Decoding-with-Target-Trajectory-Distillation-in-Text-to-Speech/figures/tradeoff_drafter.png)

> 图解：该子图横轴同样是每步平均产出 token 数，纵轴为 WER，比较 RAPID 分别搭配 CE、KD、Target Traj. 三种草稿的表现，并标出严格 $\Delta=0$ 的点（点的位置对应上文各草稿的严格 SD 行，以及图中 (a) 所用的 RAPID 参数设置）。Target Traj. Drafter 把折中前沿推得最远，加速收益最大、WER 增量最小。原因是对齐目标分布后，草稿分布 $Q$ 本身离 $P$ 更近，达到同样接受率所需的 KL 预算更小。三种草稿都至少存在一个松弛点的 WER 低于严格 SD，说明温和放松偶尔会改善识别准确率，但这属于经验现象而非普遍保证。

### 4.2 实测加速比与端到端 RTF

![WER 与 LLM 阶段实测加速比的折中](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RAPID-Relaxed-Acceptance-for-KL-Bounded-Speculative-Decoding-with-Target-Trajectory-Distillation-in-Text-to-Speech/figures/tradeoff_speedup.png)

> 图解：图中比较 RAPID、Cactus、SSD 和严格 SD 在 WER 与相对纯目标解码的 LLM 阶段实测加速比之间的关系；越靠右代表实测 LLM 阶段提速越多，WER 越低代表内容错误越少。实测加速包含了各方法自身的运行时开销，因此曲线相对位置与“每步 token 数”图相比有小幅变化，但整体趋势一致。PCG 因缺少优化后的延迟实现而未纳入此图。

除了 LLM 阶段的 token 加速，论文还报告了 Seed-TTS-eval 上的实时率因子（RTF，即生成耗时除以生成语音时长，越低越好）。LLM-only RTF 是语音 token 生成的总 vLLM 时间除以生成语音时长；Stream 和 Non-stream 是端到端 RTF，测量在单张 RTX 4090 24GB 上进行，不含模型初始化、warm-up、输入 WAV 读取和输出写盘。

| Method | LLM-only RTF ↓ | Stream RTF ↓ | Non-stream RTF ↓ |
| --- | --- | --- | --- |
| CosyVoice3 (Target) | 0.052 | 0.125 | 0.126 |
| CE Drafter | 0.040 | 0.109 | 0.111 |
| CE + SSD ($\beta=0.12$) | 0.036 | 0.108 | 0.110 |
| CE + Cactus ($\delta=0.05$) | 0.033 | 0.106 | 0.107 |
| CE + RAPID ($\Delta=0.4$) | 0.033 | 0.106 | 0.108 |
| KD Drafter | 0.037 | 0.108 | 0.110 |
| KD + SSD ($\beta=0.12$) | 0.034 | 0.103 | 0.105 |
| KD + Cactus ($\delta=0.05$) | 0.030 | 0.102 | 0.104 |
| KD + RAPID ($\Delta=0.4$) | 0.030 | 0.102 | 0.104 |
| Target Traj. Drafter | 0.036 | 0.105 | 0.107 |
| Target Traj. + SSD ($\beta=0.12$) | 0.032 | 0.101 | 0.102 |
| Target Traj. + Cactus ($\delta=0.05$) | 0.028 | 0.100 | 0.102 |
| Target Traj. + RAPID ($\Delta=0.4$) | 0.028 | 0.100 | 0.102 |

可以看到，RAPID 配合 Target Traj. Drafter 把 LLM-only RTF 从纯目标的 0.052 降到 0.028（约降低 46%），但端到端流式和非流式 RTF 分别只从 0.125、0.126 降到 0.100、0.102（约降低 20% 和 19%）。原因很直观：后面的 flow decoder 和 vocoder 没有改动，它们耗时成了端到端加速的天花板。同时也正因为 RAPID 和 Cactus 的 RTF 在各组草稿上几乎一致，主结果表里的质量差异才是“同等推理效率下”的公平比较。

### 4.3 显式 KL 上界是否真的生效

RAPID 的卖点不只是平均指标好，而是“分布偏移有硬约束”。作者统计了不同方法在解码各位置实际产生的单步 $D_{\mathrm{KL}}(R\Vert P)$ 分布。

![不同放松设置下实际单步输出分布相对目标分布的 KL 散度密度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/RAPID-Relaxed-Acceptance-for-KL-Bounded-Speculative-Decoding-with-Target-Trajectory-Distillation-in-Text-to-Speech/figures/motivation.png)

> 图解：图中每条密度曲线表示某种方法在实际解码位置上的单步 $D_{\mathrm{KL}}(R\Vert P)$ 分布，其中 $R$ 是真实输出边缘分布、$P$ 是目标分布；虚线是 RAPID 配置的预算 $\Delta$。SSD 呈现明显的长尾巴，即使中等放松强度下，部分位置的分布偏移也非常大；Cactus 压掉了部分长尾，但仍会出现高散度离群点；RAPID 的实测 KL 值则始终控制在配置预算 $\Delta$ 虚线以内。也就是说，RAPID 的“KL-bounded”不是训练目标里的软正则，而是运行时逐步可验证的硬边界。

### 4.4 草稿消融：Target Traj. 蒸馏提高“放松效率”

把 RAPID（$\Delta=0.4$）分别加到三种草稿上，下表给出相对同一草稿严格 SD 的变化量（注意是变化量，不是绝对指标）：

| Drafter | Speedup 变化 ↑ | WER 变化 ↓ | SIM 变化 ↑ | UTMOS 变化 ↑ |
| --- | --- | --- | --- | --- |
| CE | +25.17% | +0.738 | -0.010 | -0.000 |
| KD | +19.15% | +0.861 | -0.007 | -0.001 |
| Target Traj. | +27.11% | +0.373 | -0.011 | +0.015 |

这组数据把“草稿对齐”和“松弛接受”之间的协同作用讲得很清楚。Target Traj. 草稿本身在严格 SD 下接受率就更高，叠加上 RAPID 后，它的速度增幅反而也是三者最大（+27.11%，相对严格 SD 的倍数口径），而 WER 增量只有 +0.373，约为 CE（+0.738）和 KD（+0.861）的一半。原因是草稿已经和真实推理上下文中的目标分布对齐，RAPID 的 KL 预算不需要浪费在“纠正草稿的系统性偏差”上，可以用在真正提升接受率的地方。

### 4.5 人耳评测（CMOS / SMOS）

自动指标之外，作者招募了 30 名来自大学的无偿志愿者，每位参与者针对每个指标评测 20 条随机抽取的语句，在 Seed-TTS-eval 上测试自然度 CMOS（相对真实语音的偏好）和说话人相似度 SMOS。所有 SD 方法都使用 Target Traj. Drafter，数值为均值 ± 95% 置信区间。

| Method | CMOS ↑ | SMOS ↑ |
| --- | --- | --- |
| CosyVoice3 (Target) | -0.217 ± 0.152 | 4.200 ± 0.138 |
| Strict SD | -0.046 ± 0.163 | 4.208 ± 0.136 |
| Cactus | -0.246 ± 0.169 | 4.183 ± 0.130 |
| RAPID | -0.267 ± 0.176 | 4.296 ± 0.125 |

RAPID 的 CMOS 为 -0.267 ± 0.176，与 Cactus 的 -0.246 ± 0.169 处于相近水平（置信区间有较大重叠，不宜解读成显著差距）；SMOS 为 4.296 ± 0.125，是所有被测方法中最高的，甚至高于纯目标模型的 4.200。这说明 RAPID 在放宽接受后并没有引入人耳可明显察觉的自然度劣化或音色漂移。

### 4.6 换目标模型：IndexTTS2 上的验证

为了确认结论不依赖单一 CosyVoice3，作者在 IndexTTS2 上也跑了 Seed-TTS-eval 的 1,088 条样本，沿用 CosyVoice3 的放松参数（仅根据模型嵌入差异调整了 PCG 的阈值）。

| Method | WER ↓ | SIM ↑ | UTMOS ↑ | Acc. Tok. ↑ |
| --- | --- | --- | --- | --- |
| IndexTTS2 (Target) | 2.27 | 0.705 | 3.632 | 1.000 |
| CE Drafter | 2.32 | 0.705 | 3.618 | 1.202 |
| CE + SSD ($\beta=0.12$) | 3.41 | 0.712 | 3.586 | 1.381 |
| CE + PCG ($\theta=0.57$) | 2.44 | 0.708 | 3.610 | 1.423 |
| CE + Cactus ($\delta=0.05$) | 2.21 | 0.707 | 3.618 | 1.289 |
| CE + RAPID ($\Delta=0.4$) | 2.32 | 0.707 | 3.607 | 1.331 |
| KD Drafter | 2.28 | 0.705 | 3.618 | 1.457 |
| KD + SSD ($\beta=0.12$) | 2.99 | 0.709 | 3.594 | 1.659 |
| KD + PCG ($\theta=0.57$) | 2.32 | 0.706 | 3.607 | 1.733 |
| KD + Cactus ($\delta=0.05$) | 2.30 | 0.705 | 3.623 | 1.645 |
| KD + RAPID ($\Delta=0.4$) | 2.33 | 0.706 | 3.615 | 1.701 |
| Target Traj. Drafter | 2.27 | 0.703 | 3.619 | 1.600 |
| Target Traj. + SSD ($\beta=0.12$) | 2.45 | 0.705 | 3.607 | 1.819 |
| Target Traj. + PCG ($\theta=0.57$) | 2.48 | 0.706 | 3.618 | 1.889 |
| Target Traj. + Cactus ($\delta=0.05$) | 2.35 | 0.706 | 3.621 | 1.865 |
| Target Traj. + RAPID ($\Delta=0.4$) | 2.27 | 0.707 | 3.617 | 1.936 |

规律与 CosyVoice3 一致：Target Traj. 草稿配合 RAPID 时，WER 保持在目标模型的 2.27（优于 SSD 的 2.45、PCG 的 2.48 和 Cactus 的 2.35），同时 Acc. Tok. 达到全表最高的 1.936，高于 Cactus 的 1.865。不过在 CE 和 KD 组里也能看到更细的边界：例如 CE + Cactus 的 WER 为 2.21，低于 CE + RAPID 的 2.32，但后者 Accepted Tok. 更高（1.331 对 1.289）。所以 RAPID 的优势更准确地说是**在 Target Traj. 草稿上同时实现最优速度与低 WER，并在相同或更高接受步产出下提供可控的分布偏移**，而不是在每一个草稿子组的每一个单项指标上都绝对第一。

## 五、相关工作坐标系：RAPID 站在哪条技术线上

把 RAPID 放回文献脉络里，可以更清楚地看到它的增量贡献：

- **通用投机解码**：自 Leviathan 等人和 Chen 等人的投机采样以来，核心是用修改后的拒绝采样保持目标分布。后续 Medusa（额外解码头）、EAGLE/EAGLE-2（特征级自回归与动态草稿树）、SpecInfer（树验证）、LayerSkip（自投机）、Sequoia、SpecDec++（硬件感知与自适应候选长度）等都在改进“怎么猜、怎么并行验”。RAPID 不替代这些机制，而是改变验证时的“接受准则与分布偏移预算”。
- **TTS 专用投机解码**：语音 token 的一对多性让逐 token 精确匹配吃亏。已有系统使用草稿头或多 token 预测配 Viterbi 序列选择；SSD 直接给接受比加常数偏置；PCG 在声学相似组内做精确拒绝采样并保留组内草稿 token。RAPID 与它们最大的区别是不按启发式或分组放宽，而是按单步输出 KL 预算求最优放松。
- **分布受控的放松接受**：LANTERN 给的是 TV 界；COOL-SD 最小化 TV 距离的上界来求最优重采样分布，而不是强制执行一个给定预算；Cactus 约束的是随提议变化的辅助分布 KL。RAPID 首次在 TTS 松弛 SD 中显式约束真实输出边缘分布相对目标分布的 KL，并证明在这个约束下最大化重叠的最优规则就是双边似然比裁剪。
- **草稿模型蒸馏对齐**：序列级 KD 用 teacher 生成结果训练 student；DistillSpec 强调草稿侧 on-policy 数据与散度选择；Online SD 根据用户查询在线适配草稿；GKD、MiniLLM、DAgger、scheduled sampling 等路线通过 student 生成序列减少训练—推理偏差。RAPID 的目标轨迹蒸馏走的是另一条路：用**冻结目标模型在推理采样配置下生成的轨迹**做 teacher forcing，再用 KL 对齐过滤前分布。它不需要在线训练，离线生成一次轨迹即可，并且与 RAPID 推理时的 KL 投影天然互补。

## 六、局限、伦理与总结

作者明确列出了几项局限。第一，主实验目标是 CosyVoice3 0.5B，额外只验证了 IndexTTS2，结论能否推广到更多 LLM-based TTS 架构还需要更多实验。第二，RAPID 只加速自回归 LLM 解码阶段，后续 flow decoder 和 vocoder 不变，这会限制端到端加速上限——RTF 数据里 LLM-only 降 46% 而端到端只降约 20% 已经印证了这一点。第三，RAPID 在设计上与草稿架构正交，但尚未与最新的草稿架构或 drafting 方法组合评估。此外，蒸馏与阈值求解都依赖训练/推理采样配置一致（top-$p$、top-$k$、RAS），如果线上更换采样参数，草稿对齐收益需要重新验证。

伦理方面，RAPID 只是加速现有 TTS 系统而非提出新的语音合成能力；训练和评测数据均来自公开语料（LibriTTS、Seed-TTS-eval、LibriSpeech-PC），没有采集新的真人声纹数据或引入额外个人身份信息。作者同时提醒，合成语音部署时应配合说话人授权和合成语音检测等通用防护措施。

最后，用几条要点回顾这篇工作：

- **核心机制**：RAPID 在真实单步输出边缘分布上施加 $D_{\mathrm{KL}}(R\Vert P)\le\Delta$ 约束，最大化与草稿分布的重叠（期望接受质量）。
- **最优形式**：非平凡情形下最优 $R^\star$ 是对 $Q$ 的双边裁剪 $\operatorname{clip}(Q_v,\ell P_v,uP_v)$，配套闭式接受概率与残差分布，$\Delta=0$ 精确退回严格 SD。
- **高效落地**：用二阶初始化 + 3 次 Newton + 3 次 settling 的有界轮次求解器近似阈值，Triton 内核不物化 $R$，单步总耗时仅增加约 1.03%，实测 KL 全部压在预算虚线内。
- **草稿协同**：在推理采样配置生成的目标轨迹上做 teacher forcing KL 蒸馏，Target Traj. 严格 SD 即可达 1.47×（Seed-TTS）/1.57×（LibriSpeech-PC），配合 RAPID 进一步把接受率推高。
- **实验结论**：Seed-TTS-eval 上 1.87× 加速、2.59 WER（优于 Cactus 的 1.86×、2.78 WER）；LibriSpeech-PC 上 1.96× 加速、2.120 WER（优于 Cactus 同速的 2.135）；LLM-only RTF 最低降至 0.028，端到端 RTF 降至约 0.100。

一句话展望：RAPID 证明了“显式 KL 预算 + 推理同分布轨迹蒸馏”能把 TTS 投机解码的质量—速度权衡推到一个可解释、可控的新前沿，下一步值得探索它与最新草稿架构、非自回归或流式声码器协同加速的结合，从而把 LLM 阶段的高加速比转化为更大的端到端延迟收益。

> 本文参考自 [RAPID: Relaxed Acceptance for KL-Bounded Speculative Decoding with Target-Trajectory Distillation in Text-to-Speech](http://arxiv.org/abs/2612.36890v1)