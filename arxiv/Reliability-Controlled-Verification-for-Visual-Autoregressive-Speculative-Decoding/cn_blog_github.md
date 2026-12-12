# EAAR：熵调度验收门控，视觉投机解码提速不掉质量

视觉自回归模型（VAR）把图像生成变成逐 token 的“下一个词预测”，一张图往往需要目标模型做上千次顺序决策，推理慢成了最大瓶颈。这篇论文解决的核心矛盾是：投机解码（Speculative Decoding）里，严格的“逐 token 精确匹配”验收太保守，会拒绝掉大量其实合理的视觉 token 续写；而放松验收虽然快，又容易悄悄拉低图像质量。作者提出的**EAAR**（Entropy-Adaptive Acceptance Relaxation）给出了一条中间路线——一个**免训练、只作用于验证侧**的接收策略：用目标分布的熵来动态调度“验收边界”，只有候选 token 既落在目标偏好的嵌入邻域内、又携带足够的目标概率质量时才放行。最硬的结果：在 COCO 和 PartiPrompts 上，质量档实现**3.69×–3.70× Step Compression**且 CLIP-Score 反而更高（33.12 / 32.54），速度档最高推到 **4.80×**——全程不重训模型，只在推理时拧几个旋钮。

## 背景：精确验收太死板，宽松验收没底气

先快速过一遍问题设定。视觉自回归生成中，目标模型 $P_{\theta}$ 根据前缀 $x_{<i}$ 输出下一个离散视觉 token 的分布：

$$
P_i = P_{\theta}(\cdot \mid x_{<i})
$$

投机解码的思路是“草拟 + 验证”：一个轻量 draft 模型一次性草拟 $L$ 个候选 token $\hat{x}_{i:i+L-1}$，目标模型并行验证这整条块，验证通过后一次性提交，从而把一次目标模型调用摊到多个 token 上。我们用 **NFE**（Number of Function Evaluations，目标模型前向次数）衡量目标侧开销，并定义核心指标：

$$
\mathrm{Step\ Compression} = \frac{T}{\mathrm{NFE}}
$$

即平均每轮目标验证产出的 token 数，越高越好。

传统做法是**精确验收**：只有 draft token 与目标 argmax 完全一致才接受。它保证无损、保分布，但对图像生成过于保守——离散视觉码本里，多个相近的 token 往往都能表达“合理的局部续写”。反过来，像 LANTERN++ 这类方法放松到“token 相近就接受”，吞吐量上去了，却没有检查**目标模型是否真的支持**这个相近 token，画质就可能悄悄劣化。

以往的加速工作大多在改进“候选供应”（draft 得更好），但这篇论文一针见血地指出：**候选供应只决定“有哪些可选”，验收边界才决定“哪些能信”**。一旦验收放松到非精确匹配，验证器就需要一条对 token 级不确定性敏感、且能拒绝“目标分布不支持”的候选的接收边界。这正是 EAAR 的主战场。

## 动机：熵暴露了可放松的空间，但熵本身不够用

作者先在 COCO 采样了一批验证位置做统计，观察精确接受都发生在什么熵区间：

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Reliability-Controlled-Verification-for-Visual-Autoregressive-Speculative-Decoding/picture/eaar_motivation_figure1.png)

> 图解：横轴是验证位置的（归一化）目标熵 $h_j$，纵轴表示该熵区间内的验证位置占比。灰色柱状显示精确接受集中在低熵区间；红色部分是实际可放松的空间。阴影区标记 $h_j \ge 0.4$ 的位置，覆盖了 **85.1%** 的验证位置——也就是说，绝大多数位置都处在“多个视觉 token 都可能合理”的中高熵区，精确验收在这里白白浪费了大量可加速的机会。

这个观察把**熵**推上了舞台：熵高说明目标模型自己也在“犹豫”，此时放宽一点验收是安全的。但作者同样清醒地指出，熵只是调度信号，不能直接当验收标准——如果见一个高熵候选就收一个，完全不管目标分布在该局部区域有没有概率质量，就等于闭眼放行。因此可靠的宽松验收需要**两个耦合的决策**：

1. 这个位置**允许放松多少**（局部邻域开多大）；
2. 划出来的这个局部区域**有没有足够的目标分布支撑**（邻域概率质量够不够）。

接下来我们看看 EAAR 如何落地这两个决策。

## 方法：三步走，熵调度 + 双重门控

EAAR 的整体定位很清楚：**不碰目标生成器、不碰 draft 模型、不碰 tokenizer**，只改验证之后“接不接收”的那个决策。架构总览如下：

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Reliability-Controlled-Verification-for-Visual-Autoregressive-Speculative-Decoding/picture/structure.png)

> 图解：投机骨干（speculative backbone）先草拟候选视觉 token 块，目标模型并行验证，EAAR 负责裁决每个验证过的候选是否提交。核心是两道关卡：**Hard Local-Support Gate**（硬局部支撑门）要求候选同时满足“邻域成员”和“概率质量”双重条件；可选的 **Relaxed-Boundary** 分支只对被硬门拒绝、但仍落在邻域内的候选做概率性的二次放行，用于冲吞吐量。接收策略写作 $a_j = \mathcal{A}_\eta(\hat{x}_j, P_j, h_j, \mathcal{N}_j, M_j)$，其中 $\eta$ 是推理时的控制参数组（$K_{\max}, \rho_{\min}, \Delta\rho, \mu, s, \lambda$）。每个档位对应一组联合配置，评估时固定为 quality / fast 两个具名 profile，调档不重训。

**第一步：token 级不确定性度量。** 在验证位置 $j$，计算归一化目标熵：

$$
h_j = \frac{-\sum_{v \in \mathcal{V}} P_j(v)\log P_j(v)}{\log |\mathcal{V}|}
$$

分母把熵归一化到 $[0,1]$。注意设计哲学：熵在这里**只是“调度的尺子”，不是“验收的印章”**——它决定接下来边界画在哪里，最终是否接收仍要靠支撑测试。这个解耦是全文反复强调的点，也是和“熵高就收”这类朴素做法的本质区别。

**第二步：熵驱动的调度器。** 调度器把 $h_j$ 映射成两个边界控制量。第一个是邻域大小 $K_j$（目标偏好 token 周围允许考虑多少个“近邻替补”）：

$$
K_j = \left\lfloor 1 + (K_{\max}-1)h_j \right\rfloor
$$

熵低时 $K_j \approx 1$，几乎不允许替换；熵越高，可搜索的局部区域越大。第二个是邻域质量阈值 $\rho_j$（这个局部区域至少要装下多少目标概率质量才可信）：

$$
\rho_j = \rho_{\min} + \frac{\Delta \rho}{1 + \exp((h_j-\mu)/s)}
$$

这是一条随熵递减的 S 形曲线：低熵位置用接近 $\rho_{\min}+\Delta\rho$ 的严格阈值，高熵位置放宽到接近 $\rho_{\min}$。$\mu$ 决定“从哪个熵水平开始放松”，$s$ 控制放松的平滑程度。直观理解：**模型越犹豫，验收边界画得越宽、要求越松；但再松也要过质量这一关**。

**第三步：邻域接收门（核心）。** 先找目标 argmax token $x_j^\star = \arg\max_v P_j(v)$，在**冻结的目标 token 嵌入空间**里用余弦距离

$$
d(u,v) = 1 - \frac{\langle e_u,e_v\rangle}{\|e_u\|_2\|e_v\|_2}
$$

取出离 $x_j^\star$ 最近的 $K_j$ 个 token 构成调度邻域 $\mathcal{N}_j$，再计算目标分布在这个邻域上的总概率质量：

$$
M_j = \sum_{v \in \mathcal{N}_j} P_j(v)
$$

然后是硬门判定——精确候选直接收；非精确候选必须**同时**满足两个条件：

$$
\begin{aligned}
a_j^{\mathrm{loc}} &= \mathbb{I}\!\left[\hat{x}_j = x_j^\star \lor c_j\right], \\
c_j &= (\hat{x}_j \in \mathcal{N}_j) \land (M_j \ge \rho_j)
\end{aligned}
$$

即：候选在调度邻域内（局部兼容性），**且**邻域本身承载了足够的概率质量（目标侧支撑）。这个设计的聪明之处在于，它把 LANTERN++ 只用“嵌入相近”当放行的单条件，升级成了“**近 + 目标分布真的认**”的双条件——相近只定义了候选集合，支撑才赋予接收资格。

**可选的宽松边界分支（冲速度用）。** 硬门仍会拒掉一些“在邻域内但质量差一点”的候选。速度档下，EAAR 对这些候选做一次有界的伯努利放行，概率为：

$$
p_j^{\mathrm{rel}} = \operatorname{clip}\!\left(\lambda\frac{P_j(\hat{x}_j)}{M_j+\epsilon},\,0,1\right)
$$

只在 $a_j^{\mathrm{loc}}=0$ 且候选仍在 $\mathcal{N}_j$ 内时才触发，$\lambda$ 控制激进程度。注意它**始终被约束在邻域内**——即使放松，也不允许跳到目标分布不支持的区域。块内从左到右依次裁决，遇到第一个拒绝就提交该位置的目标 fallback token、丢弃剩余候选、开新块，这一点与标准投机解码一致。

熵—质量边界在线工作的样子如下：

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Reliability-Controlled-Verification-for-Visual-Autoregressive-Speculative-Decoding/picture/normalized_entropy_distribution_lumina_gsd_eaar.png)
![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Reliability-Controlled-Verification-for-Visual-Autoregressive-Speculative-Decoding/picture/eaar_entropy_mass_boundary.png)

> 图解：左图是 COCO 上验证位置的归一化熵分布，说明 EAAR 针对的正是大量非低熵位置——这些位置精确验收偏保守。右图是 EAAR 实际使用的**在线熵—质量边界**：横轴为熵、纵轴为邻域质量阈值，曲线随熵升高而下调。它表达的设计思想是：熵负责找出“精确匹配可能太严”的位置，邻域质量负责裁决“划出来的局部区域是否有足够的目标支撑”——两者缺一不可。

## 实验设置

作者在四条轴线上评估：质量—速度权衡、组件消融、跨框架迁移、可靠性诊断。数据集用 COCO 验证集提示（reference-based，全量 5000 条）和 PartiPrompts（覆盖更复杂的组合与风格）。指标包括：NFE 与 Step Compression（目标侧工作量）、端到端相对速度（归一化到无加速的 Lumina-mGPT）、CLIP-Score（图文对齐）、FID（COCO 分布质量）、HPSv2（偏好诊断）。由于公开结果的硬件和协议不可对齐，作者对 GSD 和 LANTERN++ 做了同硬件、同代码库、同提示、同评测管线的**受控复现**（表中标 $\dagger$ 的行），其余基线为论文公开值。

## 主结果：质量档提速还提质，速度档把压缩比推到 4.80×

主对比表如下（SC 即 Step Compression）：

| 数据集 | 方法 | 相对速度 ↑ | NFE ↓ | Step Comp. ↑ | CLIP ↑ | FID ↓ |
|---|---|---|---|---|---|---|
| COCO | Lumina-mGPT | 1.00× | 2379.00 | 1.00× | 31.31 | 30.79 |
| COCO | Jacobi Decoding | 1.01× | 2312.00 | 1.03× | 31.31 | 30.78 |
| COCO | SJD | 2.22× | 1058.60 | 2.25× | 31.31 | 30.78 |
| COCO | Amplify$_{k=2}$ | 3.40× | 738.96 | 3.22× | 31.18 | 34.79 |
| COCO | Addition$_{\epsilon=10^{-1}}$ | 2.56× | 909.12 | 2.62× | 31.27 | 32.75 |
| COCO | LANTERN++$^{\dagger}$ | 2.56× | 655.47 | 3.63× | 32.67 | 33.91 |
| COCO | GSD$_{G=3}^{\dagger}$ | 2.54× | 925.89 | 2.57× | 31.33 | 31.50 |
| COCO | GSD$_{G=25}^{\dagger}$ | 3.77× | 674.04 | 3.53× | 31.24 | 33.55 |
| COCO | SJD2 | 3.46× | 592.00 | 4.02× | 31.80 | 31.40 |
| COCO | **EAAR$_{\mathrm{quality}}$** | 3.78× | 643.82 | 3.69× | **33.12** | 31.69 |
| COCO | **EAAR$_{\mathrm{fast}}$** | **4.23×** | **555.39** | **4.28×** | 32.85 | 35.08 |
| PartiPrompts | Lumina-mGPT | 1.00× | 2392.00 | 1.00× | 32.09 | -- |
| PartiPrompts | Jacobi Decoding | 0.97× | 2300.00 | 1.04× | 32.09 | -- |
| PartiPrompts | SJD | 2.15× | 1035.30 | 2.31× | 32.09 | -- |
| PartiPrompts | Amplify$_{k=2}$ | 3.00× | 705.13 | 3.39× | 31.91 | -- |
| PartiPrompts | Addition$_{\epsilon=10^{-1}}$ | 2.81× | 755.05 | 3.17× | 31.92 | -- |
| PartiPrompts | LANTERN++$^{\dagger}$ | 2.30× | 763.26 | 3.09× | 32.25 | -- |
| PartiPrompts | GSD$_{G=3}^{\dagger}$ | 2.38× | 898.97 | 2.66× | 32.13 | -- |
| PartiPrompts | GSD$_{G=100}^{\dagger}$ | 4.28× | 611.75 | 3.91× | 31.98 | -- |
| PartiPrompts | **EAAR$_{\mathrm{quality}}$** | 3.77× | 640.05 | 3.70× | **32.54** | -- |
| PartiPrompts | **EAAR$_{\mathrm{fast}}$** | **4.69×** | **494.73** | **4.80×** | 32.02 | -- |

两个亮点值得单独说。其一，**质量档 EAAR 在提速的同时 CLIP-Score 是全表最高**（COCO 33.12，PartiPrompts 32.54），比无加速基线（31.31 / 32.09）还高——说明合理的宽松验收不仅不掉质量，还因为避免了对目标采样的过度干预而改善了对齐。其二，作者很诚实地把两个档位呈现为一条**可控的质量—吞吐前沿**，而不是宣称某个配置全面最优：COCO 上从 quality 切到 fast，相对速度 +11.9%、NFE -13.74%、SC +15.99%，代价是 CLIP -0.27、FID +3.39。

| 数据集 | 档位移动 | 速度变化 | NFE 降幅 | SC 增幅 | ΔCLIP | ΔFID |
|---|---|---|---|---|---|---|
| COCO | Q→F | 1.12× | 13.74% | 15.99% | -0.27 | +3.39 |
| PartiPrompts | Q→F | 1.24× | 22.70% | 29.70% | -0.52 | -- |

这种“把 fast 档的代价全部摊在台面上”的写法，在加速类论文里并不多见，反而增强了结论的可信度。

## 消融：每一个可靠性组件都在干活

消融实验（COCO）把 draft 侧的“候选供应调度”与 EAAR 验证侧的组件分开累加、再做移除测试：

| 变体 | 供应调度 | 熵调度 | 邻域成员 | 质量门 | 宽松分支 | SC ↑ | NFE ↓ | CLIP ↑ |
|---|---|---|---|---|---|---|---|---|
| A0 基线解码器 | -- | -- | -- | -- | -- | 3.23 | 733.40 | 31.79 |
| A1 +候选供应调度 | ✓ | -- | -- | -- | -- | 3.36 | 704.60 | 31.80 |
| A2 +硬局部支撑门 | ✓ | ✓ | ✓ | ✓ | -- | 3.54 | 675.30 | **32.81** |
| A3 +宽松边界分支 | ✓ | ✓ | ✓ | ✓ | ✓ | 3.66 | 647.10 | 32.71 |
| B1 A3 去熵调度 | ✓ | -- | ✓ | ✓ | ✓ | 3.53 | 671.39 | 31.84 |
| B2 A3 去邻域成员 | ✓ | ✓ | -- | ✓ | ✓ | 3.77 | 626.63 | 31.67 |
| B3 仅概率接收 | ✓ | n/a | -- | -- | Prob. | **4.15** | **571.60** | 31.34 |

这组数据信息量很大：

- 只优化候选供应（A1）只能把 SC 从 3.23 推到 3.36，CLIP 几乎不动——印证“供得好”不等于“收得对”；
- 加上硬门（A2）带来**最大的对齐增益**（CLIP 32.81），说明门控真正在挑“可信的宽松接收”；
- B1/B2 分别拿掉熵调度和邻域成员，CLIP 直接跌回 31.8/31.7 附近——两个条件缺一不可；
- 最有说服力的是 B3：只看 token 概率的纯概率接收虽然最快（SC 4.15），但 CLIP 全场最低（31.34）。**没有局部目标支撑的吞吐，不是可靠的加速**——这句话基本就是论文的题眼。

## 跨框架迁移：换到 EAGLE-2 文本解码依然有效

为了证明“验证侧可靠性控制”不是一个视觉 pipeline 的特例，作者把策略移植到完全不同的 EAGLE-2 文本投机解码（Vicuna-7B 目标模型），覆盖对话、代码、数学、指令跟随、摘要、问答六个任务：

| Benchmark | τ：Base/EAAR | 增益 | Judge：Base/EAAR |
|---|---|---|---|
| MT-Bench | 5.02/5.16 | +2.95% | 4.42/4.55 |
| HumanEval | 5.58/5.68 | +1.85% | 2.55/2.81 |
| GSM8K | 5.09/5.15 | +1.06% | 2.98/3.06 |
| Alpaca | 4.78/4.93 | +3.10% | 5.98/6.09 |
| CNN/DM | 4.05/4.15 | +2.48% | 7.71/7.82 |
| NQ | 3.80/3.83 | +0.80% | 5.26/5.36 |
| 宏平均 | -- | **+2.04%** | 4.82/4.95 |

六个任务 τ（每轮目标验证产出的平均 token 数）全部提升 0.80%–3.10%，且没有任何任务级 judge 分数下降。模态、词表、目标模型、投机框架全换了一遍还能涨，说明这个验证器设计有不错的可移植性。作者也坦率说明：这只是一个域外探针，不能替代在第二个视觉骨干上的评估，judge 后端版本未留档，故 judge 分数只作辅助观察。

## 可靠性诊断：硬门接住的候选，确实更“像目标模型会走的路”

光有质量指标还不够，作者设计了**CAG@4**（Continuation Agreement with Greedy decoding @ 4）做更直接的可靠性体检：提交一个非精确候选（或目标 argmax）之后，比较接下来 4 个位置上目标贪心解码的 token 一致率。它衡量的是**短程轨迹保持能力**——接受了这个 token 后，后续生成是否仍贴着目标模型的“本意”走。实验在 COCO 200 条提示（93.5 万个验证位置）上进行，每组采样 300 个被接受的非精确事件：

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Reliability-Controlled-Verification-for-Visual-Autoregressive-Speculative-Decoding/picture/eaar_gatewise_cag4.png)

> 图解：COCO 上不同接收类别的 CAG@4 对比。硬局部支撑（Local-support）事件的 CAG@4 为 **0.4817±0.0416**，明显高于宽松边界分支（0.3558±0.0374）和纯概率接收（0.3617±0.0393）。柱子越高，说明提交该候选后目标模型的短程续写一致性越强。

结果非常干净：硬门放行的候选，后续 4 步与目标贪心的一致性显著高于另外两类。这就从机制层面证实：**邻域+质量的双重支撑是可靠性的锚点，宽松分支只是在邻域约束内回补吞吐**。所以速度档的 fast profile 必须连同 FID、CLIP、HPSv2 一起报告，而不能只看接收率。

## 总结与展望

- **问题**：视觉自回归投机解码中，精确验收太保守、宽松验收没底线，缺少一条对不确定性敏感、又有目标分布背书的接收边界。
- **思路**：EAAR 用验证后立即可得的归一化目标熵调度验收边界——熵定邻域大小与质量阈值，候选须同时满足“嵌入邻域成员 + 邻域概率质量达标”才被硬门放行，速度档再加一个邻域约束的有界概率二次放行。
- **效果**：COCO / PartiPrompts 上质量档 3.69×–3.70× Step Compression 且 CLIP 全场最高，速度档最高 4.80×；免训练、纯推理时调参，提供一条显式可控的质量—吞吐前沿。
- **证据**：消融显示每个可靠性组件缺一不可，纯概率接收虽最快但质量垫底；CAG@4 从机制层面验证硬门接住的候选短程轨迹更忠实；EAGLE-2 文本解码上六任务全部正迁移。
- **启示**：近似视觉投机解码的评估标准应该转向“验证能否区分可靠的局部替换与不支撑的放松”，而不是只比谁的候选供得多。

展望来看，EAAR 目前只在与 draft 机制配套的单一视觉骨干上做了受控评估，下一步自然是在更多视觉自回归骨干与 draft 框架组合上验证边界的泛化性；同时，熵—质量边界的形状目前靠少量手工参数刻画，如果能从验证日志中自适应地拟合边界，可靠性控制还有进一步收紧的空间。

> 本文参考自 [EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding](http://arxiv.org/abs/2612.09566v1)