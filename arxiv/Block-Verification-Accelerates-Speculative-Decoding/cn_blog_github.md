# Block Verification：联合验证草稿块，加速无损投机解码

投机解码（Speculative Decoding）用快速草稿模型一次猜出多个 token，再让大模型并行验证，是保持输出分布不变的重要推理加速手段。但沿用已久的逐 token 独立验证并不是最优解：前序 token 被拒绝时，后面本来可以保留的概率质量也被直接丢弃了。Google Research 这篇工作提出 **Block Verification（块验证）**，把验证对象从单个 token 改成不同长度的候选子块，联合协调接受概率与修正分布。理论上，它在标准投机解码外循环中最大化固定迭代次数后的期望输出 token 数，且严格不差于传统 Token Verification；在 PaLM-2-S 目标模型、PaLM-2-XXS 草稿模型、草稿长度 $\gamma=8$ 的设置下，块效率平均提升 **8.30%**，相对自回归基线的实际墙钟加速从平均 2.30 倍提升到 2.45 倍，相对 Token Verification 再快 **6.49%**。

## 为什么逐 token 验证会漏掉可接受的草稿

自回归解码的瓶颈很直观：生成 $k$ 个 token 就要串行调用大模型 $k$ 次。投机解码把流程拆成三步：

1. **起草**：给定上下文 $\boldsymbol{c}$，小模型 $\mathcal{M}_s$ 自回归采样一个长度为 $\gamma$ 的草稿块 $X^\gamma = (X_1,\dots,X_\gamma)$，同时记录各步条件分布 $\mathcal{M}_s(\cdot \mid \boldsymbol{c}, X^{i-1})$。
2. **并行打分**：大模型 $\mathcal{M}_b$ 一次并行计算 $\mathcal{M}_b(\cdot \mid \boldsymbol{c}, X^i)$，$i=0,\dots,\gamma$。这里 $X^0$ 表示空前缀。
3. **验证与修正**：验证算法返回接受前缀 $X^\tau$ 和一个额外 token $Y$，把 $X^\tau, Y$ 拼回上下文，进入下一轮，直到生成结束符。

![一次投机解码迭代示意](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Block-Verification-Accelerates-Speculative-Decoding/sections/fig-blockverify.png)

> 图解：一轮投机解码中，蓝色部分表示已有前缀和通过验证的草稿 token，红色部分表示尚未通过验证的草稿 token，带下划线的 token 表示从修正分布（residual distribution）中重新采样的结果。草稿模型负责串行提出候选，大模型只对整批前缀做一次并行计算，验证器决定保留多长的一段并补上修正 token。

传统 **Token Verification** 从左到右检查草稿。第 $i$ 个草稿 token $X_i$ 的接受概率为：

$$
h_i^{\mathrm{token}} = \min\left\{1, \frac{\mathcal{M}_b(X_i \mid \boldsymbol{c}, X^{i-1})}{\mathcal{M}_s(X_i \mid \boldsymbol{c}, X^{i-1})}\right\}.
$$

一旦某个 token 被拒绝，循环立刻 `break`，后面的草稿 token 全部丢弃；随后从残差分布采样一个修正 token $Y$。若 $\gamma$ 个草稿全部被接受，则直接从 $\mathcal{M}_b(\cdot \mid \boldsymbol{c}, X^\gamma)$ 采样一个“免费”的额外 token。

这种机制能满足无损性，却把验证决策锁死在局部：第 $i$ 个 token 是否被拒绝，完全不看第 $i+1$ 到第 $\gamma$ 个 token 是什么。论文要回答的核心问题正是：**在只使用草稿采样路径上的条件分布、仍然保证输出严格服从大模型分布的前提下，能不能通过联合决策保留更多 token？**

## 一个双 token 玩具例子：为什么联合验证能多收

先看一个只有 `a`、`b` 两个 token 的极简语言模型，且大小模型的分布都与上下文无关：

$$
\mathcal{M}_b(a)=\frac{1}{3},\quad \mathcal{M}_b(b)=\frac{2}{3},\qquad
\mathcal{M}_s(a)=\frac{2}{3},\quad \mathcal{M}_s(b)=\frac{1}{3}.
$$

两分布的总变差距离（Total Variation, TV）为 $d_{\mathrm{TV}}(\mathcal{M}_b,\mathcal{M}_s)=1/3$。Token Verification 对 `b` 的接受概率为 $1$，对 `a` 的接受概率为 $\min\{1,(1/3)/(2/3)\}=1/2$。当草稿长度 $\gamma=2$ 时，期望接受 token 数为：

$$
\left(1-\frac{1}{3}\right)+\left(1-\frac{1}{3}\right)^2 = \frac{10}{9}.
$$

注意这里的“接受 token 数”不含修正或全接受时额外采出的 token，因此一轮实际输出长度是接受数再加 $1$。

**如果假设能拿到完整联合分布**，最优做法会直接比较长度 2 序列的概率：

| 序列 $x^2$ | $\mathcal{M}_s(x^2)$ | $\mathcal{M}_b(x^2)$ | 理想联合验收方式 |
| --- | --- | --- | --- |
| `aa` | $4/9$ | $1/9$ | 以 $1/4$ 概率接受整段 |
| `ab` | $2/9$ | $2/9$ | 概率 $1$ 接受整段 |
| `ba` | $2/9$ | $2/9$ | 概率 $1$ 接受整段 |
| `bb` | $1/9$ | $4/9$ | 概率 $1$ 接受整段 |

这样期望接受长度为 $2\times(2/9+2/9+1/9+\frac14\times4/9)=12/9$。问题在于，大模型并行前向只给出草稿已走路径上的条件分布 $\mathcal{M}_b(\cdot\mid\boldsymbol{c},X^i)$，并未计算所有未采样分支的联合概率；尤其当验证中途改变接受长度后，后续修正不能假设自己可以访问未走到前缀下的目标条件分布。

论文给出的 **部分信息（partial information）** 方案做到了 $11/9$，介于传统 $10/9$ 和全信息理想值 $12/9$ 之间：

- 草稿为 `ab` 或 `bb`：整段接受概率为 $1$。
- 草稿为 `aa`：以 $1/4$ 概率整段接受；否则一个草稿 token 也不留，把第一个位置修正为 `b`。
- 草稿为 `ba`：先保留 `b`，第二个位置的 `a` 再以 $1/2$ 概率接受；若拒绝，则把第二个位置修正为 `b`。

它的期望接受长度为：

$$
2\left(\frac{2}{9}+\frac{1}{9}\right)+\left(1+\frac{1}{2}\right)\frac{2}{9}+2\times\frac{1}{4}\times\frac{4}{9}=\frac{11}{9}.
$$

这个设计的聪明之处在于：当草稿是 `aa` 且被拒绝时，算法不再像 Token Verification 那样可能先放出 `a`、再从残差分布补出 `b`，而是把这部分概率预算留给其他分支。与此同时，每个输出位置以及后续 token 的边缘分布仍严格等于大模型分布，所以下一轮可以直接从 $\boldsymbol{c}, X^\tau, Y$ 继续，不需要改变外循环。

## Block Verification 的核心算法

### 从“遇到拒绝就停”改成“取最长通过子块”

传统 Token Verification 的接受长度是首个失败位置之前的连续前缀，而 Block Verification 会并行地（逻辑上）检验每个长度 $i$ 的前缀子块 $X^i$，最后保留所有通过检验的子块中最长的那个。形式化地说：

- Token Verification 遇到拒绝就停止，只有连续通过的前缀能留下。
- Block Verification 对 $i=1,\dots,\gamma$ 都做一次随机检验，某个长度 $i$ 通过只表示“长度至少为 $i$ 的子块候选被标记为可接受”；最终 $\tau$ 取这些通过位置的最大值，未通过的位置用 `continue` 跳过，而不是 `break`。

为了让“取最长通过子块”仍保持大模型分布，论文引入一组关键量 $\alpha_i$，初始 $\alpha_0=1$，沿草稿路径递推：

$$
\alpha_i = \min\left\{\alpha_{i-1}\frac{\mathcal{M}_b(X_i \mid \boldsymbol{c}, X^{i-1})}{\mathcal{M}_s(X_i \mid \boldsymbol{c}, X^{i-1})},\,1\right\},\quad i=1,\dots,\gamma.
$$

这里 $\alpha_i$ 是相对于当前已走到的草稿前缀 $X^i$ 的量，严格写为 $\alpha_i(x^i\mid\boldsymbol{c})$。论文证明它正好等于“前 $i$ 个草稿 token 最终全部被保留”的条件概率：

$$
\Pr\{\tau \ge i \mid X^i=x^i\} = \alpha_i(x^i\mid\boldsymbol{c}).
$$

直观理解这个递推式：先乘上当前 token 的大/小模型概率比 $\mathcal{M}_b/\mathcal{M}_s$，再用 $\min\{\cdot,1\}$ 截断。忽略 $\min$ 时，$\alpha_i$ 就是 $\mathcal{M}_b(x^i\mid\boldsymbol{c})/\mathcal{M}_s(x^i\mid\boldsymbol{c})$；乘以小模型生成该前缀的概率 $\mathcal{M}_s(x^i\mid\boldsymbol{c})$，恰好对应把草稿联合分布向目标联合分布“搬运”时能直接匹配的质量。截断为 $1$ 则保证不会因为之前某一步大模型概率相对更高而超额接受后面的子块。

定义第 $i$ 步的未归一化残差质量和：

$$
S_i = \sum_{x'\in\mathcal{X}} \max\left\{\alpha_i\,\mathcal{M}_b(x'\mid\boldsymbol{c},X^i)-\mathcal{M}_s(x'\mid\boldsymbol{c},X^i),\,0\right\},
$$

其中 $\mathcal{X}$ 是词表。Block Verification 在第 $i$ 步使用的单次检验阈值为：

$$
h_i^{\mathrm{block}} =
\begin{cases}
\dfrac{S_i}{S_i + 1 - \alpha_i}, & i < \gamma,\\[8pt]
\alpha_\gamma, & i = \gamma.
\end{cases}
$$

这个阈值不是拍脑袋定的，而是反推出来的：算法要求最终事件 $\{\tau\ge i\}$ 的总条件概率恰好等于 $\alpha_i$。因为 $\{\tau\ge i\}$ 可以由“长度 $i$ 的子块本身通过检验”以及“更短的子块未通过、但长度更长的子块通过了检验”等多种路径共同组成，所以 $h_i^{\mathrm{block}}$ 要把后续更长子块可能贡献的概率算进去，通过补集关系归一化。

当最终接受长度为 $\tau<\gamma$ 时，修正 token $Y$ 从下面的块残差分布采样：

$$
p_{\mathrm{res}}^{\mathrm{block}}(x\mid\boldsymbol{c},X^\tau) =
\frac{\max\left\{\alpha_\tau\,\mathcal{M}_b(x\mid\boldsymbol{c},X^\tau)-\mathcal{M}_s(x\mid\boldsymbol{c},X^\tau),\,0\right\}}
{\sum_{x'\in\mathcal{X}}\max\left\{\alpha_\tau\,\mathcal{M}_b(x'\mid\boldsymbol{c},X^\tau)-\mathcal{M}_s(x'\mid\boldsymbol{c},X^\tau),\,0\right\}}.
$$

对比传统 Token Verification 的残差分布，唯一但本质的差别是分子中的大模型分布乘上了 $\alpha_\tau$：

$$
p_{\mathrm{res}}^{\mathrm{token}}(x\mid\boldsymbol{c},X^\tau) \propto
\max\left\{\mathcal{M}_b(x\mid\boldsymbol{c},X^\tau)-\mathcal{M}_s(x\mid\boldsymbol{c},X^\tau),\,0\right\}.
$$

**为什么要乘 $\alpha_\tau$？** 因为序列 $(X^\tau, x)$ 不仅可能由“停在第 $\tau$ 个位置再做修正”产生，也可能由“接受了更长子块 $X^{\tau+1}$ 且 $X_{\tau+1}=x$”产生。后者已经贡献了 $\min\{\alpha_\tau \mathcal{M}_b(x\mid\boldsymbol{c},X^\tau),\mathcal{M}_s(x\mid\boldsymbol{c},X^\tau)\}$ 的质量，所以残差分布只需要补齐剩余差额 $\max\{\alpha_\tau\mathcal{M}_b-\mathcal{M}_s,0\}$。这就是在部分信息下仍然保持严格分布匹配的关键账本。

### 完整流程与复杂度

设输入为草稿 $X^\gamma$、小模型条件分布 $\{\mathcal{M}_s(\cdot\mid\boldsymbol{c},X^i)\}_{i=0}^{\gamma-1}$ 和大模型条件分布 $\{\mathcal{M}_b(\cdot\mid\boldsymbol{c},X^i)\}_{i=0}^{\gamma}$。算法步骤如下：

1. 采样 $\eta_1,\dots,\eta_\gamma \stackrel{\mathrm{i.i.d.}}{\sim} U(0,1)$，初始化 $\tau=0$、$\alpha_0=1$。
2. 对 $i=1,\dots,\gamma$ 依次执行：
  - 更新 $\alpha_i = \min\{\alpha_{i-1}\mathcal{M}_b(X_i\mid\boldsymbol{c},X^{i-1})/\mathcal{M}_s(X_i\mid\boldsymbol{c},X^{i-1}),1\}$。
  - 按上式计算 $h_i^{\mathrm{block}}$。
  - 若 $\eta_i \le h_i^{\mathrm{block}}$，令 $\tau=i$；否则继续下一次循环。
3. 若 $\tau=\gamma$，从 $\mathcal{M}_b(\cdot\mid\boldsymbol{c},X^\gamma)$ 采样 $Y$；否则从 $p_{\mathrm{res}}^{\mathrm{block}}(\cdot\mid\boldsymbol{c},X^\tau)$ 采样 $Y$。
4. 返回 $(X^\tau, Y)$，外层投机解码循环完全不变。

大模型打分、草稿生成和 KV cache 行为都与标准投机解码一致。新增的验证开销只是对 $O(\gamma)$ 个位置、每步在词表上做一次线性求和（分母和分子的 $S_i$ 可复用），相对于一次大模型前向传播可以忽略。因此论文强调它是标准 Token Verification 的即插即用替代品，不需要改模型结构，也不需要训练草稿模型。

工程实现时需要注意，论文附录给出的 NumPy 代码片段仅用于说明算法逻辑，存在未显式初始化变量等示意性写法。下面给出一个依据算法伪代码整理的完整参考实现，便于直接对照流程：

```python
import numpy as np

def block_verify_numpy(ps, qs, drafts, rng=None):
    # ps[i] = M_b(. | c, X^i), i = 0..gamma
    # qs[i] = M_s(. | c, X^i), i = 0..gamma-1
    # drafts[i] = X_{i+1}
    rng = np.random.default_rng() if rng is None else rng
    gamma = len(drafts)
    alpha_list = [1.0]
    u = rng.random(gamma)
    tau = 0

    for i in range(1, gamma + 1):
        ratio = ps[i - 1, drafts[i - 1]] / qs[i - 1, drafts[i - 1]]
        alpha_i = min(alpha_list[i - 1] * ratio, 1.0)
        alpha_list.append(alpha_i)

        if i == gamma:
            h_i = alpha_i
        else:
            s_i = np.maximum(alpha_i * ps[i] - qs[i], 0.0).sum()
            h_i = s_i / (s_i + 1.0 - alpha_i)
        if u[i - 1] <= h_i:
            tau = i

    if tau == gamma:
        probs = ps[gamma]
    else:
        weights = np.maximum(alpha_list[tau] * ps[tau] - qs[tau], 0.0)
        total = weights.sum()
        probs = weights / total if total > 0 else ps[tau]
    y = int(rng.choice(ps.shape[1], p=probs))
    return list(drafts[:tau]) + [y]
```

这段实现有两个索引细节需要留意：

- 计算 $S_i$ 时需要的是 $\mathcal{M}_b(\cdot\mid\boldsymbol{c},X^i)$ 和 $\mathcal{M}_s(\cdot\mid\boldsymbol{c},X^i)$，即第 $i+1$ 个位置打分所用的条件分布行。代码预先保存每个前缀位置的概率行 `ps[i]` 与 `qs[i]`，避免原地修改数组。
- 返回长度 $\tau$ 对应的残差分布必须使用 **$\alpha_\tau$**，因此代码用 `alpha_list` 保存各步的 $\alpha_i$，在第 $\tau$ 步查表取用，而不是直接拿循环结束时的 $\alpha_\gamma$。

### 接受长度分布的直观变化

![玩具模型下两种验证算法的接受长度 CCDF](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Block-Verification-Accelerates-Speculative-Decoding/sections/cdf_accepted_L_10.png)

> 图解：横轴为接受 token 数 $\tau$ 的取值，纵轴为其经验互补累积分布（Empirical CCDF，即接受长度不小于横轴取值的概率）。实验使用前面 $\mathcal{M}_b(a)=1/3$、$\mathcal{M}_s(a)=2/3$ 的上下文无关玩具模型，草稿长度 $\gamma=10$。Block Verification 曲线整体位于 Token Verification 右上方，说明在各个接受长度阈值上，它达到或超过该长度的概率都更高，也就是更倾向于保留长草稿子块。

## 理论保证：分布不变，而且在标准外循环中最优

这一部分回答两个关键问题：它输出的到底是不是目标大模型的分布？它比其他验证器多收 token，是因为多收在某条路径上、却损害了其他路径吗？

### 什么算“合法的验证算法”

记 $\mathcal{M}_b^*(\cdot\mid\boldsymbol{c})$ 为目标模型从上下文 $\boldsymbol{c}$ 出发直到生成结束的完整序列分布。验证器 $\mathrm{Verify}$ 接收草稿块 $X^\gamma$ 以及采样路径上的小、大模型条件分布，返回 $X^\tau, Y$。

论文给出一个非常干净的可验证判据（Lemma `verify_goal`）：额外取一段 $Z^{\gamma-\tau}\sim\mathcal{M}_b^{\gamma-\tau}(\cdot\mid\boldsymbol{c},X^\tau,Y)$ 作为后续虚构延续，则验证器合法，当且仅当对任意上下文、大小模型和草稿长度都有：

$$
X^\tau,\,Y,\,Z^{\gamma-\tau} \;\text{服从}\; \mathcal{M}_b^{\gamma+1}(\cdot\mid\boldsymbol{c}).
$$

也就是说，本轮输出 $X^\tau,Y$ 拼上从目标模型继续采出的 $\gamma-\tau$ 个 token 后，整个 $\gamma+1$ 长度块都与目标模型直接采样同分布。由此可以通过对生成长度的归纳证明：满足这个单轮条件的验证器放进标准投机解码外循环后，完整输出序列满足

$$
\mathrm{Spec}(\boldsymbol{c},\mathcal{M}_b,\mathcal{M}_s,\gamma,\mathrm{Verify}) \text{ 与 } \mathcal{M}_b^*(\cdot\mid\boldsymbol{c}) \text{ 同分布}.
$$

**定理 1（分布匹配）**：Block Verification 是合法验证算法，即使用它替换 Token Verification 后，投机解码的输出分布与大模型直接解码完全一致，没有任何近似。

证明的核心是对长度 $\ell$ 做归纳。第 $\ell+1$ 个输出 token 只能来自三种互斥事件：

1. $\tau\ge\ell+1$：前 $\ell+1$ 个草稿全部被接受，贡献质量为 $\mathcal{M}_s(x^{\ell+1}\mid\boldsymbol{c})\,\alpha_{\ell+1}(x^{\ell+1})$。
2. $\tau=\ell$：前 $\ell$ 个被保留、在第 $\ell+1$ 处修正，贡献质量为 $\mathcal{M}_s(x^\ell\mid\boldsymbol{c})\max\{\alpha_\ell(x^\ell)\mathcal{M}_b(x_{\ell+1}\mid\boldsymbol{c},x^\ell)-\mathcal{M}_s(x_{\ell+1}\mid\boldsymbol{c},x^\ell),0\}$。
3. $\tau<\ell$：更早就已停止并进入目标模型采样路径，由归纳假设贡献 $\left[\mathcal{M}_b(x^\ell\mid\boldsymbol{c})-\mathcal{M}_s(x^\ell\mid\boldsymbol{c})\alpha_\ell(x^\ell)\right]\mathcal{M}_b(x_{\ell+1}\mid\boldsymbol{c},x^\ell)$。

三项相加后恰好等于目标序列概率 $\mathcal{M}_b(x^{\ell+1}\mid\boldsymbol{c})$，从而保证前 $\ell+1$ 个输出 token 的联合分布与目标模型一致。而 $\Pr\{\tau\ge i\mid X^i=x^i\}=\alpha_i(x^i)$ 本身则由后向归纳证明，其中 $h_i^{\mathrm{block}}$ 的分母 $S_i+1-\alpha_i$ 正好对应未走到更长接受子块的条件概率质量。

### 期望解码长度的最优性

令 $N(i)$ 为经过 $i$ 轮投机解码后累计解码的 token 数。

**定理 2（期望长度最优）**：对标准投机解码外循环中的任意合法验证算法 $\mathrm{Verify}$，对任意上下文 $\boldsymbol{c}$、模型 $\mathcal{M}_s,\mathcal{M}_b$、草稿长度 $\gamma$ 和迭代轮数 $i$，都有

$$
\mathbb{E}_{\mathrm{BlockVerify}}[N(i)] \ge \mathbb{E}_{\mathrm{Verify}}[N(i)].
$$

特别地，

$$
\mathbb{E}_{\mathrm{BlockVerify}}[N(i)] \ge \mathbb{E}_{\mathrm{TokenVerify}}[N(i)].
$$

这个定理包含两层含义：

- **不会更差**：无论任务、草稿模型和目标模型是什么，固定迭代次数后的期望输出长度都不会低于 Token Verification；又因为块验证增加的 CPU 端验证开销极小，期望墙钟性能也不会因此变差。
- **在指定范围内最优**：它不仅优于 Token Verification，也优于其他同样满足“下一轮仍以原目标模型 $\mathcal{M}_b$ 继续解码、不根据上一轮接受/拒绝历史篡改后续目标分布”的合法验证算法。论文后面讨论的 Greedy Block Verification 正因为改变了后续目标分布，才不在同一个比较类里。

最优性证明分两步。第一步证明上界引理：对任何合法验证算法，任意前缀 $x^i$ 被保留的条件概率都不可能超过 $\alpha_i(x^i)$：

$$
\Pr\{\tau\ge i\mid X^i=x^i\} \le \alpha_i(x^i).
$$

直觉是：如果某个算法保留 $x^i$ 的概率超过 $\alpha_i$，那么多出来的这部分质量在后续位置又必须服从 $\mathcal{M}_b(\cdot\mid\boldsymbol{c},x^i)$；而那些在同一个前缀 $x^i$ 上提前停止（$\tau<i$）的路径，其后续也服从同一个条件分布。把“提前停止路径”和“继续保留路径”合并后，若继续保留比例过高，第 $i$ 步的前缀边际分布就会超过 $\mathcal{M}_b(x^i\mid\boldsymbol{c})$，与合法性矛盾。

第二步把单轮优势推广到 $i$ 轮：先证明对任意完整输出序列 $x^*$ 和长度阈值 $\ell$，都有联合事件概率占优

$$
\Pr_{\mathrm{Verify}}\{O^*=x^*,\,N(i)\ge\ell\mid\boldsymbol{c}\}
\le
\Pr_{\mathrm{BlockVerify}}\{O^*=x^*,\,N(i)\ge\ell\mid\boldsymbol{c}\}.
$$

对 $i$ 归纳时，利用投机解码每轮只依赖当前前缀的结构，把第 $i+1$ 轮的新增接受长度写成前 $i$ 轮累计长度 $\eta=N(i)$ 的函数 $f(\eta)$。可以证明 $f_{\mathrm{BlockVerify}}(\eta)$ 关于 $\eta$ 单调不减，而归纳假设给出 Block Verification 的前 $i$ 轮长度随机占优（stochastic dominance）任意合法验证器的前 $i$ 轮长度。根据随机占优的标准性质——单调不减函数在随机占优变量下的期望更大——即可推出第 $i+1$ 轮仍保持占优，最后对 $\ell$ 求和便得到 $\mathbb{E}[N(i)]$ 的不等式。

这里最能体现论文功力的一点是：它把“每个子块保留概率最大”和“多轮迭代累计长度最大”连接了起来。很多局部验收规则单步看起来聪明，却会留下特殊的前缀分布，导致下一轮草稿更难命中；Block Verification 因为保证合法外循环性质，才让单轮上界顺利滚成多轮上界。

## 实验验证：块效率稳定提升，墙钟收益看草稿长度和温度

### 实验设置

论文在两组模型上测试：

- **PaLM-2 系列**：目标模型为 PaLM-2-S，草稿模型为 PaLM-2-XXS 或更小的 PaLM-2-XXXS（大小顺序为 XXXS < XXS < S），采样温度 $T=1.0$。测试 8 个数据集：LM1B（语言建模）、GPT Prompt（LearnGPT 收集的 ChatGPT 提示）、WebQA（问答推理）、PIQA（物理常识推理）、ShareGPT（对话）、XSum（摘要）、GSM8K（小学数学推理）和 WMT-DeEn（德英翻译）。每个数据集取前 $1000$ 个测试提示，最大输入长度 512，最多解码 128 个 token；除特别说明外 batch size 为 $1$，每组结果跑 3 个随机种子。
- **Vicuna 与 Spec-Bench**：目标模型为 Vicuna-7B-v1.3，草稿模型为 Vicuna-68M，在单张 NVIDIA H100 上运行，batch size 为 $1$，最大生成长度 1024，草稿长度固定 $\gamma=8$，温度取 $\{0.2,0.6,1.0\}$。Spec-Bench 覆盖多轮对话、检索增强生成、摘要、翻译、问答和数学推理等子任务。

两个评价指标要分清：

- **Block efficiency（BE，块效率）**：每次串行调用目标模型平均产出的 token 数。它忽略草稿模型评估耗时，并假设目标模型有充足并行算力评估所有草稿前缀，衡量的是理想化的解码效率。
- **Wall clock speedup（WS，墙钟加速）**：相对自回归解码基线的实际端到端加速比，包含草稿模型、验证、修正等全部开销。

### PaLM-2 主结果：$\gamma=8$、PaLM-2-XXS 草稿模型

| 数据集 | BE：TokenV | BE：BlockV | BE 相对提升 (%) | WS：TokenV | WS：BlockV | WS 相对提升 (%) |
| --- | --- | --- | --- | --- | --- | --- |
| LM1B | $3.21\pm0.01$ | $3.49\pm0.02$ | $8.68\pm0.79$ | $2.17\pm0.01$ | $2.32\pm0.01$ | $6.85\pm0.74$ |
| GPT Prompt | $3.41\pm0.04$ | $3.76\pm0.02$ | $10.06\pm1.66$ | $2.30\pm0.02$ | $2.48\pm0.01$ | $8.14\pm1.55$ |
| WebQA | $3.44\pm0.01$ | $3.70\pm0.01$ | $7.53\pm0.24$ | $2.32\pm0.00$ | $2.45\pm0.01$ | $5.75\pm0.22$ |
| PIQA | $3.40\pm0.02$ | $3.68\pm0.00$ | $8.30\pm0.62$ | $2.29\pm0.01$ | $2.44\pm0.00$ | $6.52\pm0.58$ |
| ShareGPT | $3.34\pm0.01$ | $3.62\pm0.03$ | $8.45\pm0.98$ | $2.25\pm0.01$ | $2.40\pm0.02$ | $6.68\pm0.91$ |
| XSum | $3.49\pm0.02$ | $3.76\pm0.01$ | $7.63\pm0.94$ | $2.35\pm0.01$ | $2.49\pm0.01$ | $5.82\pm0.88$ |
| GSM8K | $3.81\pm0.01$ | $4.15\pm0.03$ | $8.74\pm0.56$ | $2.55\pm0.01$ | $2.73\pm0.02$ | $6.84\pm0.51$ |
| WMT-DeEn | $3.19\pm0.01$ | $3.41\pm0.02$ | $7.00\pm0.78$ | $2.15\pm0.01$ | $2.27\pm0.01$ | $5.36\pm0.73$ |
| **平均** | **3.41** | **3.70** | **8.30** | **2.30** | **2.45** | **6.49** |

表中 TokenV 和 BlockV 的 WS 列都是相对自回归基线的加速倍数，最后两列才是 Block Verification 相对 Token Verification 的额外收益。可以看到：

- 所有 8 个数据集的块效率和墙钟时间都是正向提升，没有出现负优化。
- 块效率提升范围为 $7.00\%$ 到 $10.06\%$，平均 $8.30\%$；墙钟额外加速范围为 $5.36\%$ 到 $8.14\%$，平均 $6.49\%$，与摘要概括的 5%–8% 墙钟收益一致。
- GSM8K 本身草稿命中较好（TokenV 块效率 $3.81$），BlockV 仍能把它推到 $4.15$；WMT-DeEn 提升相对最小，但也有 $7.00\%$ 的块效率收益。

### 草稿长度与草稿模型质量的影响

下表汇总不同草稿长度 $\gamma$ 和草稿模型下，8 个数据集上的平均块效率（BE）和平均墙钟加速（WS）：

| $\gamma$ | 草稿模型 | TokenV BE | BlockV BE | TokenV WS | BlockV WS |
| --- | --- | --- | --- | --- | --- |
| 4 | PaLM-2-XXS | 2.89 | 2.99 | 2.44 | 2.50 |
| 4 | PaLM-2-XXXS | 2.35 | 2.43 | 2.36 | 2.43 |
| 6 | PaLM-2-XXS | 3.23 | 3.43 | 2.43 | **2.54** |
| 6 | PaLM-2-XXXS | 2.50 | 2.63 | 2.39 | 2.50 |
| 8 | PaLM-2-XXS | 3.41 | **3.70** | 2.30 | 2.45 |
| 8 | PaLM-2-XXXS | 2.57 | 2.73 | 2.28 | 2.40 |

![不同草稿长度和草稿模型下的平均相对提升](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Block-Verification-Accelerates-Speculative-Decoding/sections/average_improvement.png)

> 图解：横轴对应不同草稿长度 $\gamma$（4、6、8）及草稿模型组合，纵轴为 Block Verification 相对 Token Verification 在全部数据集上的平均相对提升百分比，分为块效率（BE）和墙钟加速（WS）两组柱线。随着 $\gamma$ 从 4 增大到 8，两种指标的相对提升都扩大；同一 $\gamma$ 下，质量更好的 PaLM-2-XXS 草稿模型带来的相对提升大于更小的 PaLM-2-XXXS。

这组结果有三个值得复现者注意的规律：

1. **$\gamma=1$ 时两者等价，$\gamma$ 越大协调收益越大。** 当 $\gamma$ 增大时，联合协调更多位置接受随机性的空间更大，所以相对提升单调扩大。同一草稿模型下，BlockV 的块效率随 $\gamma$ 增加而提高，但 WS 会在 $\gamma=4$ 或 $6$ 左右见顶，因为继续拉长草稿会增加目标模型验证计算量。这也是正文重点研究 $\gamma\le8$ 的原因。
2. **更好的草稿模型反而放大 BlockV 的相对优势。** PaLM-2-XXS 比 PaLM-2-XXXS 大、草稿质量更高，其 BE 相对提升也更高（例如 $\gamma=8$ 时平均分别为 8.30% 和约 6.27%）。这说明验证阶段收益与起草阶段收益可以叠加，不是“草稿好就没验证什么事”。
3. **墙钟提升不等于块效率提升的等比例缩放。** 草稿变长后，每轮目标模型要并行评估更多前缀，计算开销会吃掉一部分接受长度收益，因此看实际部署收益必须看 WS，而不能只看 BE。

### 其他参数组合的详细均值

附录进一步报告了 $\gamma\in\{4,6,8\}$ 与两种草稿模型组合下各数据集的完整结果（每项均为 3 个随机种子均值，下表省略标准差列，保留均值与相对提升）：

**PaLM-2-XXS，$\gamma=4$**

| 数据集 | TokenV BE | BlockV BE | BE 提升 % | TokenV WS | BlockV WS | WS 提升 % |
| --- | --- | --- | --- | --- | --- | --- |
| LM1B | 2.78 | 2.88 | 3.48 | 2.36 | 2.42 | 2.51 |
| GPT Prompt | 2.88 | 3.00 | 4.33 | 2.43 | 2.51 | 3.43 |
| WebQA | 2.91 | 2.99 | 2.83 | 2.45 | 2.50 | 1.94 |
| PIQA | 2.89 | 2.99 | 3.48 | 2.44 | 2.50 | 2.66 |
| ShareGPT | 2.85 | 2.95 | 3.48 | 2.41 | 2.47 | 2.63 |
| XSum | 2.94 | 3.03 | 3.24 | 2.48 | 2.54 | 2.35 |
| GSM8K | 3.12 | 3.21 | 3.06 | 2.62 | 2.68 | 2.19 |
| WMT-DeEn | 2.75 | 2.83 | 2.99 | 2.33 | 2.38 | 2.18 |
| 平均 | 2.89 | 2.99 | 3.36 | 2.44 | 2.50 | 2.49 |

**PaLM-2-XXS，$\gamma=6$**

| 数据集 | TokenV BE | BlockV BE | BE 提升 % | TokenV WS | BlockV WS | WS 提升 % |
| --- | --- | --- | --- | --- | --- | --- |
| LM1B | 3.08 | 3.27 | 6.42 | 2.32 | 2.43 | 5.00 |
| GPT Prompt | 3.22 | 3.44 | 6.55 | 2.42 | 2.54 | 5.06 |
| WebQA | 3.26 | 3.44 | 5.60 | 2.45 | 2.55 | 4.24 |
| PIQA | 3.22 | 3.43 | 6.36 | 2.42 | 2.54 | 4.92 |
| ShareGPT | 3.18 | 3.37 | 6.13 | 2.39 | 2.50 | 4.74 |
| XSum | 3.29 | 3.48 | 5.91 | 2.47 | 2.58 | 4.47 |
| GSM8K | 3.56 | 3.80 | 6.86 | 2.66 | 2.80 | 5.38 |
| WMT-DeEn | 3.04 | 3.19 | 4.92 | 2.29 | 2.37 | 3.57 |
| 平均 | 3.23 | 3.43 | 6.10 | 2.43 | 2.54 | 4.67 |

**PaLM-2-XXXS，$\gamma=4$**

| 数据集 | TokenV BE | BlockV BE | BE 提升 % | TokenV WS | BlockV WS | WS 提升 % |
| --- | --- | --- | --- | --- | --- | --- |
| LM1B | 2.24 | 2.33 | 4.23 | 2.25 | 2.34 | 3.89 |
| GPT Prompt | 2.41 | 2.48 | 2.96 | 2.42 | 2.48 | 2.72 |
| WebQA | 2.38 | 2.45 | 2.87 | 2.39 | 2.45 | 2.63 |
| PIQA | 2.36 | 2.43 | 3.22 | 2.37 | 2.44 | 2.97 |
| ShareGPT | 2.34 | 2.42 | 3.49 | 2.35 | 2.42 | 3.16 |
| XSum | 2.38 | 2.45 | 2.91 | 2.39 | 2.45 | 2.68 |
| GSM8K | 2.51 | 2.58 | 2.99 | 2.51 | 2.58 | 2.74 |
| WMT-DeEn | 2.22 | 2.28 | 2.59 | 2.24 | 2.29 | 2.37 |
| 平均 | 2.35 | 2.43 | 3.16 | 2.36 | 2.43 | 2.89 |

**PaLM-2-XXXS，$\gamma=6$**

| 数据集 | TokenV BE | BlockV BE | BE 提升 % | TokenV WS | BlockV WS | WS 提升 % |
| --- | --- | --- | --- | --- | --- | --- |
| LM1B | 2.36 | 2.48 | 4.93 | 2.27 | 2.37 | 4.55 |
| GPT Prompt | 2.58 | 2.72 | 5.57 | 2.46 | 2.59 | 5.10 |
| WebQA | 2.54 | 2.68 | 5.46 | 2.43 | 2.55 | 5.02 |
| PIQA | 2.50 | 2.62 | 5.06 | 2.39 | 2.50 | 4.66 |
| ShareGPT | 2.47 | 2.60 | 5.10 | 2.37 | 2.48 | 4.69 |
| XSum | 2.54 | 2.67 | 4.83 | 2.43 | 2.54 | 4.45 |
| GSM8K | 2.71 | 2.83 | 4.27 | 2.58 | 2.69 | 3.92 |
| WMT-DeEn | 2.31 | 2.43 | 5.38 | 2.21 | 2.32 | 4.99 |
| 平均 | 2.50 | 2.63 | 5.07 | 2.39 | 2.50 | 4.67 |

**PaLM-2-XXXS，$\gamma=8$**

| 数据集 | TokenV BE | BlockV BE | BE 提升 % | TokenV WS | BlockV WS | WS 提升 % |
| --- | --- | --- | --- | --- | --- | --- |
| LM1B | 2.40 | 2.55 | 6.19 | 2.13 | 2.25 | 5.28 |
| GPT Prompt | 2.66 | 2.82 | 6.28 | 2.35 | 2.47 | 5.37 |
| WebQA | 2.61 | 2.78 | 6.27 | 2.31 | 2.43 | 5.39 |
| PIQA | 2.57 | 2.76 | 7.48 | 2.27 | 2.42 | 6.51 |
| ShareGPT | 2.54 | 2.71 | 6.63 | 2.25 | 2.38 | 5.68 |
| XSum | 2.60 | 2.77 | 6.46 | 2.30 | 2.43 | 5.53 |
| GSM8K | 2.82 | 2.98 | 5.48 | 2.49 | 2.60 | 4.62 |
| WMT-DeEn | 2.37 | 2.49 | 5.33 | 2.10 | 2.20 | 4.53 |
| 平均 | 2.57 | 2.73 | 6.27 | 2.28 | 2.40 | 5.36 |

从完整附表还能看出，论文摘要中的“5%–8%”并不是在所有 $\gamma$ 和草稿模型下都成立的常数：例如 PaLM-2-XXS、$\gamma=4$ 时平均 WS 额外提升是 2.49%，其中 WebQA 只有 1.94%。准确结论应是：**在非贪心采样下，块验证跨设置一致提升；在主打 $\gamma=8$、较好草稿模型的设置下，墙钟额外提升落在约 5%–8%。**

### Spec-Bench：不同温度下的表现

| 温度 $T$ | TokenV BE | BlockV BE | BE 提升 (%) | TokenV WS | BlockV WS | WS 提升 (%) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2 | 2.75 | 2.85 | 3.72 | 1.22 | 1.24 | 1.66 |
| 0.6 | 2.75 | 2.90 | 5.32 | 1.23 | 1.29 | 4.24 |
| 1.0 | 2.79 | 3.04 | 8.70 | 1.27 | 1.34 | 6.07 |

在 Vicuna 模型族上，Block Verification 同样全面胜出：$\gamma=8$ 时块效率最高提升 $8.70\%$，墙钟加速最高额外提升 $6.07\%$（论文正文文字概述最高约 6.7%，此处以原表逐项数字为准）。

温度是一个非常重要的边界条件：

- $T=0$ 对应贪心解码（greedy decoding）。此时草稿 token 一旦与大模型贪心选择不同就没有概率协调空间，Block Verification 退化为 Token Verification，**没有额外加速**。
- 温度越高，随机采样中大小模型概率分布错位带来的可协调空间越大，额外收益越明显。表中从 $T=0.2$ 到 $T=1.0$，WS 相对提升从 $1.66\%$ 单调增至 $6.07\%$，正好印证了它靠“协调不同位置的随机接受决策”获益的机制。

### 与多草稿方法 SpecTr、SpecInfer 的对比

SpecTr 和 SpecInfer 通过一次生成多个草稿块来提高块效率，但也增加了大模型并行验证的计算量。在高吞吐 LLM 服务常见的 **query batching（请求批处理）** 场景下，大模型推理不再纯粹受显存带宽限制，额外草稿会占用宝贵的并行计算资源，可能拖慢延迟。

论文设置 batch size $B=8$、草稿长度 $\gamma=8$、草稿模型 PaLM-2-XXS 进行对比。SpecTr 和 SpecInfer 的草稿块数取为 2，这是作者在 $\{2,4,8\}$ 中为它们挑出的在 $B=8,\gamma=8$ 下延迟最低的设置。

| 数据集 | WS：TokenV | WS：BlockV | WS：SpecTr | WS：SpecInfer | BE：TokenV | BE：BlockV | BE：SpecTr | BE：SpecInfer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT Prompt | 1.300 | **1.381** | 1.290 | 1.263 | 3.394 | 3.715 | **3.898** | 3.833 |
| WebQA | 1.302 | **1.368** | 1.279 | 1.274 | 3.451 | 3.700 | **3.933** | 3.894 |
| ShareGPT | 1.267 | **1.333** | 1.244 | 1.236 | 3.366 | 3.630 | **3.824** | 3.780 |
| GSM8K | 1.353 | **1.445** | 1.344 | 1.319 | 3.856 | 4.179 | **4.356** | 4.277 |
| XSum | 1.328 | **1.403** | 1.300 | 1.285 | 3.487 | 3.768 | **3.949** | 3.897 |
| PIQA | 1.305 | **1.377** | 1.270 | 1.280 | 3.401 | 3.685 | **3.846** | 3.820 |
| LM1B | 1.274 | **1.344** | 1.253 | 1.245 | 3.218 | 3.494 | **3.669** | 3.629 |
| WMT-DeEn | 1.222 | **1.293** | 1.204 | 1.194 | 3.165 | 3.422 | **3.603** | 3.560 |

结论很有意思：**SpecTr 和 SpecInfer 的块效率更高，但实际墙钟加速反而更低。** 例如 GSM8K 上 SpecTr 的 BE 达到 4.356，高于 BlockV 的 4.179，但 WS 只有 1.344，低于 BlockV 的 1.445。Block Verification 在 8 个数据集上 WS 全部最高，而它仍然只用一个草稿块。这提醒工程团队：在大 batch 服务场景下，盲目堆多草稿候选未必划算，减少验证成本同样重要。作者也强调，方法本身只改验证阶段、不增加草稿 token 数，单草稿相对 Token Verification 的收益逻辑不受 batch size 改变的影响（多草稿对比的结论则依赖于 batch 带来的算力紧张）。

## 与其他工作的关系：它优化的是验证端

投机解码的早期雏形包括 Stern 等人在 2018 年提出的 Draft and Verify（面向温度 0 的贪心并行预测与匹配），Leviathan 等人和 Chen 等人在 2023 年分别独立提出支持非零温度采样、保持目标分布的标准投机解码框架。后续大量工作沿用了逐 token 验证：

| 工作 | 草稿数 | 温度 | 起草方式 | 验证方式 |
| --- | --- | --- | --- | --- |
| Stern et al. (2018) | 1 | 0 | 并行 softmax 层 | token 匹配 |
| Yang et al. (2023) | 1 | 0 | 额外文本片段 | token 匹配 |
| Leviathan et al. (2023) | 1 | $\ge0$ | 小语言模型 | Token Verification |
| Chen et al. (2023) | 1 | $\ge0$ | 小语言模型 | Token Verification |
| REST (He et al., 2023) | 1 | $\ge0$ | 数据库检索 | Token Verification |
| Cascade Speculative Decoding (Chen et al., 2023) | 1 | $\ge0$ | 小模型级联 | Token Verification |
| TriForce (Sun et al., 2024) | 1 | $\ge0$ | 分层草稿器 | Token Verification |
| DistillSpec (Zhou et al., 2023) | 1 | $\ge0$ | 蒸馏小模型 | Token Verification |
| Online Speculative Decoding (Liu et al., 2023) | 1 | $\ge0$ | 在线蒸馏小模型 | Token Verification |
| Gloeckle et al. (2024) | 1 | $\ge0$ | 并行 softmax 层 | Token Verification |
| Draft & Verify / layer skip (Zhang et al., 2024) | 1 | $\ge0$ | 跳层 | Token Verification |
| LayerSkip (Elhoushi et al., 2024) | 1 | $\ge0$ | 早退机制 | Token Verification |
| **本文 Block Verification** | 1 | $\ge0$ | 小语言模型 | **Block Verification** |
| SpecTr (Sun et al., 2023) | $\ge2$ | $\ge0$ | 小语言模型 | SpecTr |
| SpecInfer (Miao et al., 2023) | $\ge2$ | $\ge0$ | 小语言模型 | 多轮 Token Verification |
| EAGLE (Li et al., 2024) | $\ge2$ | $\ge0$ | 小语言模型 | 多轮 Token Verification |
| Sequoia (Chen et al., 2024) | $\ge2$ | $\ge0$ | 小语言模型 | 多轮 Token Verification |

这条脉络说明 Block Verification 的定位很清晰：

- **与单草稿改进正交**：REST、级联草稿、TriForce、DistillSpec、早退等都在改“怎么起草更好”，而它们几乎清一色沿用 Token Verification。Block Verification 改的是“怎么验收”，理论上可以与这些起草技术叠加，不过作者也把系统性的组合实验留给了未来工作。
- **直接改进验证环节的相关工作**：作者提到一项独立工作（Hu et al., 2024）用 Tree Monte Carlo 改进单草稿投机解码的验证，并证明了相对 Token Verification 的提升。本文的论点是，在标准投机解码外循环这一比较范围内，Block Verification 的证明是最优的，覆盖所有合法验证器，而且改动更小。

## 附录延伸：Greedy Block Verification 为什么单轮更强、整体反而更弱

读这篇论文时很容易冒出一个疑问：既然 Block Verification 要求 $\Pr\{\tau\ge i\mid X^i\}=\alpha_i$，而 $\alpha_i$ 在递推中被截断为不超过 $1$，那如果把截断去掉，让每个子块按更大的概率接受，是不是能收得更多？

作者确实构造了这个 **Greedy Block Verification**，答案分两层：**单轮确实更多，多轮实际反而不如 Block Verification。**

### 算法与分布修正的代价

Greedy 版本维护不带 $\min$ 截断的递推量：

$$
\tilde{\alpha}_i = \tilde{\alpha}_{i-1}\frac{\mathcal{M}_b(X_i\mid\boldsymbol{c},X^{i-1})}{\mathcal{M}_s(X_i\mid\boldsymbol{c},X^{i-1})},\qquad \tilde{\alpha}_0=1,
$$

实际子块被接受的边际概率对应 $\min\{1,\tilde{\alpha}_i\}$，且总有 $\tilde{\alpha}_i \ge \alpha_i$。它的中间步骤检验概率为：

$$
h_i = \frac{\sum_x \max\{\tilde{\alpha}_i\,\mathcal{M}_b(x\mid\boldsymbol{c},X^i)-\mathcal{M}_s(x\mid\boldsymbol{c},X^i),\,0\}}
{\sum_x \max\{\mathcal{M}_s(x\mid\boldsymbol{c},X^i)-\tilde{\alpha}_i\,\mathcal{M}_b(x\mid\boldsymbol{c},X^i),\,0\}},
$$

直到最后一步 $i=\gamma$，才用 $\eta_\gamma < \tilde{\alpha}_\gamma$ 判断是否完整接受；若未完整接受，修正 token 也从形如 $\max\{\tilde{\alpha}_i\mathcal{M}_b-\mathcal{M}_s,0\}$ 归一化得到的残差分布采样。

**为什么它不能直接放进原来的投机解码循环？** 回到 `a`、`b` 玩具例子：Greedy 版本对 `ab`、`ba`、`bb` 都以概率 1 整段接受，`aa` 以 $1/4$ 概率接受；当 `aa` 被拒绝时，第一个修正 token 直接给 `b`。如果下一轮立刻拿这个 `b` 当上下文，并从原目标模型 $\mathcal{M}_b(\cdot)$ 继续采样，那么后续跟 `a` 的概率是 $1/3$。于是输出前两个 token 为 `ba` 的总概率变成：

$$
\frac{2}{9}\times1 + \frac{4}{9}\times\frac{3}{4}\times\frac{1}{3}
= \frac{2}{9}+\frac{1}{9}
= \frac{3}{9},
$$

这高于目标分布要求的 $\mathcal{M}_b(ba)=\frac23\times\frac13=\frac29$！问题在于，`ba` 既可能从直接接受草稿 `ba` 来，也可能从 `aa` 被拒绝后修正出 `b`、下一轮再抽到 `a` 来，两条路径叠加导致超额。

为了保住无损性，Greedy 版本必须在下一轮把目标分布替换为一个修改后的分布 $\mathcal{M}_{\mathrm{new}}$：在因拒绝而需要修正的位置区间里使用残差型分布

$$
\mathcal{M}_{\mathrm{new}}(x_i\mid \text{前缀}) \propto
\max\left\{\mathcal{M}_b(\text{前缀},x_i)-\mathcal{M}_s(\text{前缀},x_i),\,0\right\},
$$

等剩余需要补偿的位置走完后，再恢复原来的 $\mathcal{M}_b$。附录通过归纳证明，使用这套 **Distribution Modification（分布修改）** 外循环后，整体序列分布重新与 $\mathcal{M}_b$ 一致。

### 单轮最优运输视角与多轮实证

从单轮看，验证过程可以视为在草稿联合分布 $\mathcal{M}_s^\gamma$ 和目标联合分布 $\mathcal{M}_b^\gamma$ 之间建立一个耦合（coupling）$\pi(x^\gamma,y^\gamma)$，使两个边缘分布分别等于草稿分布和目标分布。若令 $\mathrm{LCP}(x^\gamma,y^\gamma)$ 为两者的最长公共前缀长度（即接受长度），最大化期望接受长度就是一个最优运输问题：

$$
\max_{\pi}\; \mathbb{E}_{(X^\gamma,Y^\gamma)\sim\pi}\left[\mathrm{LCP}(X^\gamma,Y^\gamma)\right]
\quad \text{s.t.}\quad
\sum_{y^\gamma}\pi(x^\gamma,y^\gamma)=\mathcal{M}_s(x^\gamma),\;
\sum_{x^\gamma}\pi(x^\gamma,y^\gamma)=\mathcal{M}_b(x^\gamma).
$$

由于联合概率满足 $\Pr\{X^i=Y^i=x^i\}\le\min\{\mathcal{M}_s(x^i),\mathcal{M}_b(x^i)\}$，期望最长公共前缀有上界：

$$
\mathbb{E}[\mathrm{LCP}] = \sum_{i=1}^{\gamma}\Pr\{\mathrm{LCP}\ge i\}
\le \sum_{i=1}^{\gamma}\sum_{x^i}\min\{\mathcal{M}_s(x^i),\mathcal{M}_b(x^i)\}.
$$

附录证明 Greedy Block Verification 恰好达到这个上界，因此单轮期望接受 token 数 $\sum_{i=1}^\gamma \sum_{x^i}\min\{\mathcal{M}_s(x^i),\mathcal{M}_b(x^i)\}$ 是所有耦合方案中的最大值，也自然不少于 Block Verification。Block Verification 对应的子块保留概率也可写成同一运输视角下的 capped 形式，例如 $\mathcal{M}_s(x^i)\alpha_i(x^i)$，两者之差正是它被标准外循环约束“束缚”住的部分。

但在真实多轮解码中，Greedy 的 `DistributionModify` 会把后续若干位置的目标分布改得偏离原模型——极端情况下甚至把某位置改成集中在单个 token 的点质量分布。此时草稿模型 $\mathcal{M}_s$ 没变，修改后的目标分布却和草稿更“不对路”，后续草稿更难被接受。实验结果也证实了这一点（PaLM-2-XXS 草稿模型，$\gamma=8$，块效率）：

| 数据集 | Token Verification | Block Verification | Greedy Block Verification |
| --- | --- | --- | --- |
| LM1B | 3.21 | **3.49** | 3.30 |
| GPT Prompt | 3.41 | **3.76** | 3.51 |
| WebQA | 3.44 | **3.70** | 3.52 |
| PIQA | 3.40 | **3.68** | 3.49 |
| ShareGPT | 3.34 | **3.62** | 3.44 |
| XSum | 3.49 | **3.76** | 3.59 |
| GSM8K | 3.81 | **4.15** | 3.96 |
| WMT-DeEn | 3.19 | **3.41** | 3.26 |

Greedy Block Verification 依然优于 Token Verification，但在所有数据集上都落后于 Block Verification，墙钟结果和其他参数设置也是同一趋势。这段附录反而强化了正文的结论：**在保持外循环和原目标分布完全不动的前提下，Block Verification 才是正确的最优解；为了单轮多拿几个 token 去扭曲后续目标分布，会付出更大的后续草稿命中代价。**

## 复现与落地建议

如果你准备把 Block Verification 接进现有的投机解码代码，可以按下面的清单检查：

- **保留外层循环**：草稿生成、大模型并行计算 KV cache 和条件概率的步骤都不变，只替换 `verify` 函数。若现有代码为了省内存不保留完整 `ps`、`qs` 矩阵，只需保留大小为 $(\gamma+1)\times V$ 和 $\gamma\times V$ 的概率行即可；$\gamma$ 很小，额外显存开销很小。
- **同时保存 `alpha_list`**：循环中的 $\alpha_i$ 只用于计算当前位置阈值和向后递推，最后输出残差修正时要用 $\alpha_\tau$，不能误用循环末尾的 $\alpha_\gamma$。另外 $h_i^{\mathrm{block}}$ 的 $S_i$ 必须使用第 $i$ 个草稿位置对应的下一 token 分布，即 $\mathcal{M}_b(\cdot\mid\boldsymbol{c},X^i)$ 和 $\mathcal{M}_s(\cdot\mid\boldsymbol{c},X^i)$，索引错一行就会破坏分布匹配。
- **去掉 `break`**：这是最容易漏改的一处。Token Verification 遇到拒绝立即退出，而 Block Verification 必须遍历完整个草稿块并记录最后一个通过的位置 $\tau$。如果用共享的均匀随机数或固定种子做对比测试，还要确保两者的随机数消耗方式符合各自算法定义。
- **选对使用场景**：温度 $T=0$ 的纯贪心任务不要指望收益；温度较高、草稿模型质量较好、且验证开销相对大模型前向占比小的场景更适合。实际调参时优先在 $\gamma=4,6,8$ 上测 WS，而不是只追 BE。
- **监控数值边界**：当 $S_i + 1 - \alpha_i$ 或残差权重总和因浮点误差接近 0 时，需要加数值保护；理论上该发生修正的事件质量与残差归一化常数是匹配的，工程实现中应保证概率非负和归一化。

## 总结与展望

- **核心发现**：投机解码沿用多年的逐 token 验证（Token Verification）并非最优；联合考虑不同长度的候选子块，可以在不损失输出分布正确性的前提下接受更多草稿 token。
- **方法机制**：Block Verification 用递推截断量 $\alpha_i$ 描述前 $i$ 个子块被保留的目标概率，以 $h_i^{\mathrm{block}}$ 做独立随机检验并保留最长通过子块，再用含 $\alpha_\tau$ 的块残差分布修正下一个 token。
- **理论保证**：它是合法验证算法，输出严格服从目标大模型分布；在标准投机解码外循环中，固定迭代轮数后的期望输出 token 数对所有合法验证算法都是最大的，因此绝不差于 Token Verification。
- **实验收益**：在 PaLM-2-S / PaLM-2-XXS、$\gamma=8$ 设置下，块效率平均提升 8.30%，相对 Token Verification 的墙钟额外加速为 5.36%–8.14%（平均 6.49%）；在 Vicuna / Spec-Bench 的非零温度实验中也一致提升，且温度越高收益越大。
- **适用边界**：$T=0$ 贪心解码时退化为 Token Verification；收益取决于草稿长度与草稿质量，较小 $\gamma$ 下墙钟提升会降到约 2%–3%；在 $B=8$ 批处理场景中，它的墙钟表现优于多草稿的 SpecTr 和 SpecInfer。Greedy 变体虽然单轮接受更多，但因修改后续目标分布，实际多轮效果不如标准 Block Verification。

未来的自然方向是把块验证扩展到多草稿（multi-draft）和树状草稿场景，并系统检验它与蒸馏草稿、检索草稿、分层草稿等起草端技术的组合收益，看看这套“联合验收”的最优性框架能否在更广的候选结构里继续替代逐 token 验证成为默认选项。

> 本文参考自 [Block Verification Accelerates Speculative Decoding](https://arxiv.org/abs/2403.10444)