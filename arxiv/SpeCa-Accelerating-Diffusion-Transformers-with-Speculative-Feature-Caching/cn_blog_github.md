# SpeCa：给扩散模型装上投机解码，6倍提速画质几乎无损

扩散模型（Diffusion Models）生成的图像和视频质量越来越好，但推理慢得离谱：必须一步步去噪，每一步都要完整跑一遍大模型——像 HunyuanVideo 这样 480p、2 秒的视频，单次前向传播就要 595.46 TFLOPs。这篇 ACM MM '25 的论文 **SpeCa** 把 LLM 里的**投机解码（Speculative Decoding）**思想搬进了扩散模型，提出**「预测-验证」（Forecast-then-Verify）**框架：先用轻量预测器"猜"出未来几个时间步的特征，再用几乎免费的验证机制检查猜得对不对，猜错就回退。最硬的数字：在 FLUX 上 **6.34 倍加速仅掉 5.5% 质量**，在 DiT 上 **7.3 倍加速仍保持高保真**，验证开销只占完整前向的 1.67%–3.5%。

![SpeCa 投机执行流程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpeCa-Accelerating-Diffusion-Transformers-with-Speculative-Feature-Caching/fig/heading.png)

> 图解：SpeCa 的投机执行工作流。Draft 模型一次性预测未来 N 个时间步（$t-1$ 到 $t-N$）的特征；轻量验证逐次检查激活误差。在 $t-k$ 处一旦误差超过阈值 $\tau$，就拒绝该步及之后的所有预测，被接受的步直接复用缓存特征，大模型从 $t-k-1$ 恢复完整计算，保证生成质量。

## 问题背景：扩散模型为什么这么慢

扩散模型的瓶颈来自两个结构性问题：

1. **严格的时间依赖**：采样必须一步步串行，无法像自回归那样靠"猜多个 token"天然并行；
2. **每步都是完整前向**：哪怕去噪轨迹已经平滑，也要全额付一次大模型的计算费。

已有加速路线大致分两类。**减少步数**的方法（DDIM、DPM-Solver、一致性模型）把 1000 步砍到 50 步，但砍狠了轨迹被截断，画质直接崩。**特征缓存**的方法（FORA、ToCa、DuCa、TeaCache）假设相邻时间步特征相似，直接复用——这个假设在加速比低时成立，但步间距一大就失效，误差随时间步指数累积。最新的 TaylorSeer 用泰勒展开"预测"而不是"复用"未来特征，思路进了一步，但**没有任何纠错机制**：预测错了没人知道，错一步滚雪球，高加速比下还是崩。

还有一个被普遍忽视的问题：现有方法对所有样本用同一个加速比。简单 prompt 配的简单图被"过度计算"，复杂样本却"算不够"。

## 核心思路：Forecast-then-Verify

SpeCa 的解法是向 LLM 的投机解码"抄作业"。投机解码让小模型先草拟几个 token，大模型并行验证，接受就白赚几步。但扩散模型里状态是连续的、特征跨时间步强耦合，没法直接照搬。SpeCa 把它改造成了三步的 **forecast-then-verify** 流程：

![SpeCa 框架总览](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpeCa-Accelerating-Diffusion-Transformers-with-Speculative-Feature-Caching/fig/Method.png)

> 图解：(a) 以轻量的 TaylorSeer 作为 draft 模型，基于完整计算的参考时间步 $t$，预测未来 $t-1$ 到 $t-N$ 的激活特征；验证模块在最后一层计算 $\ell_2$ 误差，若某步（如 $t-2$）误差超过阈值 $\tau$ 就拒绝，恢复完整计算。(b) 与 LLM 投机解码的对照：SpeCa 的三大创新是特征级预测、$\ell_2$ 验证和自适应计算分配，既省算力又不掉质量。

1. **关键步完整计算**：在选定的关键时间步 $t$ 做一次完整前向，拿到准确的特征 $\mathcal{F}(x_t^l)$；
2. **预测未来特征**：draft 模型基于该特征预测后续 $k$ 步的特征；
3. **逐次验证**：每一步预测都经过误差验证，接受则继续白嫖，拒绝则当前及之后全部预测作废，回退标准计算。

这个设计的聪明之处在于：**预测器可以激进，验证器必须保守**。预测错不可怕，可怕的是不知道错了；SpeCa 用极低的成本把"错"挡在了源头。

### Draft 模型：TaylorSeer 泰勒展开预测器

SpeCa 直接用 TaylorSeer 当 draft 模型——它**无需训练**，用当前特征的历史有限差分做泰勒展开，外推未来时间步的特征：

$$
\mathcal{F}_{\text{pred}}(x_{t-k}^l) = \mathcal{F}(x_t^l) + \sum_{i=1}^{m} \frac{\Delta^i \mathcal{F}(x_t^l)}{i! \cdot N^i}(-k)^i
$$

其中 $\Delta^i \mathcal{F}(x_t^l)$ 是特征的 $i$ 阶有限差分，用采样间隔 $N$ 上的历史特征算出来：

$$
\Delta^i \mathcal{F}(x_t^l) = \sum_{j=0}^{i} (-1)^{i-j} \binom{i}{j} \mathcal{F}(x_{t+jN}^l)
$$

一句话理解：把特征随时间的变化当成一条光滑曲线，用当前点和它的高阶"变化率"把曲线往前外推。理论上预测误差随步数 $k$ 按 $O(k^{m+1}/N^{m+1})$ 增长，所以验证越早介入越好。

### 验证机制：相对 $\ell_2$ 误差 + 自适应阈值

验证用的是**相对误差**而不是绝对误差：

$$
e_k = \frac{\|\mathcal{F}_{\text{pred}}(x_{t-k}^l) - \mathcal{F}(x_{t-k}^l)\|_2}{\|\mathcal{F}(x_{t-k}^l)\|_2 + \varepsilon}
$$

分母对特征幅值做了归一化（$\varepsilon=10^{-8}$ 防除零），保证不同去噪阶段——激活强度可能差几个数量级——的验证标准公平可比。消融实验证明 $\ell_2$ 确实是最优选择：在 5.23 倍加速下，$\ell_2$ 的 CLIP Score 19.28、ImageReward 0.984，均高于 $\ell_1$、$\ell_\infty$ 和 Cosine Similarity。

验证是**顺序**的：$e_k \le \tau_t$ 就接受第 $k$ 步继续验证下一步；一旦某步超阈值，当前步及之后所有预测全部拒绝。这保证了"最多错一步"。

关键在于阈值 $\tau_t$ 不是常数，而是随时间步**指数衰减**：

$$
\tau_t = \tau_0 \cdot \beta^{\frac{T-t}{T}}
$$

直觉是：采样前期画面以噪声为主、特征演化平滑，预测可靠，可以大胆跳步；后期在抠细节，特征一变样就翻车，必须严查。这一下同时解决了"简单样本过度计算"的问题——验证自然地把计算分配成了样本自适应的。

### 验证放哪一层？放到最后一层

验证只比较**最后一层**的特征，所以几乎免费。论文还给了实证：第 27 层（最深层）的激活误差与最终输出误差的相关系数高达 **$r=0.842$**，远高于浅层 Layer 0 的 0.582 和中层 Layer 18 的 0.637。深层特征"兜住"了前面所有层的累积误差，是最终画质最诚实的哨兵。

![误差相关性分析](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpeCa-Accelerating-Diffusion-Transformers-with-Speculative-Feature-Caching/fig/error.png)

> 图解：DiT 不同层激活误差与最终输出误差的散点相关性。X 轴是加速输出与完整采样输出的差异，Y 轴是对应层的特征误差。Layer 27 与输出误差的相关性最强（$r=0.842$），说明在深层做轻量验证足以可靠估计最终生成质量，无需跑完整网络。

### 复杂度分析：加速比从哪来

设总步数 $T$ 中接受率为 $\alpha$（投机步占比），验证成本占比 $\gamma$（实测 DiT 0.035、FLUX 0.0175、HunyuanVideo 0.0167），则加速比：

$$
\mathcal{S} = \frac{1}{1-\alpha + \alpha \gamma} \approx \frac{1}{1-\alpha}
$$

$\alpha \to 1$ 时理论上限约 $1/\gamma \approx 20\times$；实验中 $\alpha \approx 0.85$，对应约 5.2 倍，与实测吻合。另外论文在附录里证明了当阈值调度满足一定条件时，SpeCa 生成分布与原模型在 total variation 距离下收敛——加速不改成另一个模型。

## 实验：三个模型、三类任务全面验证

实验覆盖 FLUX.1-dev（文生图，H800）、HunyuanVideo（文生视频，H800 80GB）、DiT-XL/2（ImageNet 类条件生成，A800 80GB），均为 50 步基线。

### 文生图：FLUX 上 6.34 倍加速只掉 5.5%

| 方法 | 延迟(s)↓ | 速度↑ | ImageReward↑ | GenEval↑ |
| --- | --- | --- | --- | --- |
| FLUX.1-dev 50 步 | 17.84 | 1.00× | 0.9898 | 0.6752 |
| 34% steps | 6.12 | 2.92× | 0.9346 | 0.6501 |
| FORA ($\mathcal{N}$=6) | 4.02 | 4.44× | 0.8235 | 0.5940 |
| ToCa ($\mathcal{N}$=8) | 5.94 | 3.00× | 0.9086 | 0.6347 |
| DuCa ($\mathcal{N}$=8) | 7.59 | 2.35× | 0.8905 | 0.6361 |
| TeaCache ($l$=0.8) | 4.98 | 3.58× | 0.8683 | 0.6356 |
| TaylorSeer ($\mathcal{N}$=5,O=2) | 6.17 | 2.89× | 0.9992 | 0.6266 |
| **SpeCa** | **4.93** | **3.62×** | **0.9998** | **0.6397** |
| FORA ($\mathcal{N}$=7) | 3.98 | 4.48× | 0.7398 | 0.5678 |
| DuCa ($\mathcal{N}$=9) | 4.69 | 3.80× | 0.8601 | 0.6189 |
| TeaCache ($l$=1.2) | 3.98 | 4.48× | 0.7351 | 0.5845 |
| TaylorSeer ($\mathcal{N}$=7,O=2) | 5.02 | 3.55× | 0.9331 | 0.5886 |
| **SpeCa** | **4.14** | **4.31×** | **0.9717** | **0.6338** |
| FORA ($\mathcal{N}$=9) | 3.36 | 5.31× | 0.5442 | 0.5199 |
| DuCa ($\mathcal{N}$=12) | 4.18 | 4.27× | 0.6753 | 0.5561 |
| TeaCache ($l$=1.4) | 3.63 | 4.91× | 0.7346 | 0.5524 |
| TaylorSeer ($\mathcal{N}$=9,O=2) | 4.72 | 3.78× | 0.8168 | 0.5380 |
| **SpeCa** | **3.81** | **4.68×（FLOPs 口径 6.34×）** | **0.9355** | **0.5922** |

> 表格说明：基线为 FLUX.1-dev 50 步（ImageReward 0.9898，GenEval 0.6752）。加速比越高，对手掉得越惨：同样在 4.5 倍左右，TeaCache 的 ImageReward 只剩 0.7351，而 SpeCa 有 0.9717；到 6.34 倍（FLOPs 口径）时 SpeCa 仍有 0.9355，质量损失仅 5.5%，同档位的 TaylorSeer 掉了 17.5%。

![FLUX 生成样例对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpeCa-Accelerating-Diffusion-Transformers-with-Speculative-Feature-Caching/fig/VisionSamples-FLUX.png)

> 图解：文生图定性对比。5.70 倍加速下 SpeCa 与 FLUX 原模型视觉保真度相当；其他同档位方法出现结构变形（袜子形状不对）、细节模糊（西贡街景纹理丢失）和物体边界错误（超人握手多出肢体）等问题。

### 文生视频：HunyuanVideo 上 6.16 倍、VBench 79.84%

| 方法 | 延迟(s)↓ | 速度↑ | FLOPs(T)↓ | FLOPs 速度↑ | VBench↑ |
| --- | --- | --- | --- | --- | --- |
| 50 步基线 | 145.00 | 1.00× | 29773.0 | 1.00× | 80.66 |
| 22% steps | 31.87 | 4.55× | 6550.1 | 4.55× | 78.74 |
| TeaCache | 30.49 | 4.76× | 6550.1 | 4.55× | 79.36 |
| FORA | 34.39 | 4.22× | 5960.4 | 5.00× | 78.83 |
| ToCa | 38.52 | 3.76× | 7006.2 | 4.25× | 78.86 |
| DuCa | 31.69 | 4.58× | 6483.2 | 4.62× | 78.72 |
| TeaCache (增强) | 26.61 | 5.45× | 5359.1 | 5.56× | 78.32 |
| TaylorSeer ($\mathcal{N}$=5,O=1) | 34.84 | 4.16× | 5960.4 | 5.00× | 79.93 |
| **SpeCa（基础配置）** | **34.58** | **4.19×** | **5692.7** | **5.23×** | **79.98** |
| TaylorSeer ($\mathcal{N}$=6,O=1) | 31.69 | 4.58× | 5359.1 | 5.56× | 79.78 |
| **SpeCa（增强配置）** | **31.45** | **4.61×** | **4834.8** | **6.16×** | **79.84** |

> 表格说明：946 条 VBench prompt 生成 4730 条视频、16 个维度评估。SpeCa 基础配置以 5.23 倍 FLOPs 加速拿到 79.98 分，反而**高于**完整计算的 80.66 基线之外的多数方法；增强配置进一步压到 4834.8 TFLOPs（6.16×）仍保持 79.84。样本自适应分配在这里很直观：57.5% 的低误差样本被加速了 6.48 倍，42.5% 的复杂样本加速 5.82 倍，整体只掉 1% 的 VBench 分。

![HunyuanVideo 生成样例对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpeCa-Accelerating-Diffusion-Transformers-with-Speculative-Feature-Caching/fig/VisionSamples-HunyuanVideo.png)

> 图解：视频生成定性对比。其他方法在时钟文字拼写、花瓶花纹细节、自行车结构完整性上分别出现拼写错误、细节模糊和形变抖动；SpeCa 在三类易错场景下都保持了语义和视觉精度。

### 类条件生成：DiT 上 5 倍时 FID 只有对手的 1/4

| 方法 | 延迟(s)↓ | FLOPs(T)↓ | 速度↑ | FID↓ | sFID↓ | IS↑ |
| --- | --- | --- | --- | --- | --- | --- |
| DDIM 50 步 | 0.995 | 23.74 | 1.00× | 2.32 | 4.32 | 241.25 |
| DDIM 10 步 | 0.224 | 4.75 | 5.00× | 12.15 | 11.33 | 159.13 |
| FORA ($\mathcal{N}$=6) | 0.427 | 5.24 | 4.98× | 9.24 | 14.84 | 171.33 |
| ToCa ($\mathcal{N}$=9) | 1.016 | 6.34 | 3.75× | 6.55 | 7.10 | 189.53 |
| DuCa ($\mathcal{N}$=6) | 0.817 | 5.81 | 4.08× | 6.40 | 6.71 | 188.42 |
| TaylorSeer ($\mathcal{N}$=6,O=4) | 0.603 | 4.76 | 4.98× | 3.09 | 6.50 | 225.16 |
| **SpeCa** | **0.476** | **4.76** | **4.99×** | **2.72** | **5.51** | **233.85** |
| DDIM 8 步 | 0.189 | 3.80 | 6.25× | 23.13 | 19.23 | 120.58 |
| FORA ($\mathcal{N}$=7) | 0.405 | 3.82 | 6.22× | 12.55 | 18.63 | 148.44 |
| ToCa ($\mathcal{N}$=13) | 1.051 | 4.03 | 5.90× | 21.24 | 19.93 | 116.08 |
| DuCa ($\mathcal{N}$=12) | 0.698 | 3.94 | 6.02× | 31.97 | 27.26 | 87.94 |
| TaylorSeer ($\mathcal{N}$=8,O=4) | 0.580 | 3.82 | 6.22× | 4.42 | 7.75 | 205.16 |
| **SpeCa** | **0.436** | **3.51** | **6.76×** | **3.76** | **7.13** | **217.10** |
| DDIM 7 步 | 0.168 | 3.32 | 7.14× | 33.65 | 27.51 | 92.74 |
| TaylorSeer ($\mathcal{N}$=9,O=4) | 0.571 | 3.34 | 7.10× | 5.55 | 8.45 | 191.19 |
| **SpeCa** | **0.431** | **3.26** | **7.30×** | **3.78** | **6.36** | **217.61** |

> 表格说明：ImageNet 50k 生成，基线 DDIM 50 步 FID=2.32。在约 5 倍加速档，DDIM-10、FORA、ToCa、DuCa 的 FID 全部冲到 6–13，TaylorSeer 3.09 已是最好，SpeCa 直接干到 **2.72**，比 TaylorSeer 还好 12%；到 7.30 倍时 SpeCa 的 FID 也只有 3.78，而对手已全面崩溃（DuCa 甚至 133）。标 † 的方法 FID 严重劣化，图像质量明显受损。

![FID-IS 对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpeCa-Accelerating-Diffusion-Transformers-with-Speculative-Feature-Caching/fig/fid-IS.png)

> 图解：各种缓存/加速方法在 IS-FID 平面的对比。SpeCa 在所有加速比档位都占据最左上方（FID 低、IS 高），且优势随加速比增大而拉大——这正是"验证机制防误差累积"的直接体现。

### 特征轨迹：为什么 SpeCa 不崩

把每个时间步的高维特征用 PCA 投影到二维平面，就能看到各方法的"去噪轨迹"。SpeCa 的轨迹（红线）在 4.99 倍加速下几乎与原始 DiT（蓝线，1.0×）完全重合，而 ToCa（4.92×）和 TaylorSeer（4.99×）的轨迹明显跑偏。

![特征轨迹 PCA 对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpeCa-Accelerating-Diffusion-Transformers-with-Speculative-Feature-Caching/fig/Trajectory.png)

> 图解：不同加速方法生成过程的特征演化轨迹（PCA 降维后）。星号为起点（噪声），方块为终点（清晰图像）。SpeCa 的轨迹与原始采样几乎重合，说明它在砍掉大量计算的同时，没有偏离真实的去噪路径——这是画质保持的微观解释。

### 消融实验

**超参数**：基础阈值 $\tau_0$ 和衰减率 $\beta$ 的敏感度见下图。$\tau_0$ 越大 FLOPs 越省但 FID 变差，$\tau_0 > 0.5$ 后质量明显劣化；$\beta$ 对质量影响很小。量化来看，$\tau_0=0.5$、$\beta=0.05$ 时 FID 2.72、sFID 5.21、IS 234.26，是效率与质量的甜点。

![超参数敏感度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpeCa-Accelerating-Diffusion-Transformers-with-Speculative-Feature-Caching/fig/ablation-bar-box.png)

> 图解：左图为基础阈值 $\tau_0$、右图为衰减率 $\beta$ 对计算效率（FLOPs，柱状）与生成质量（FID/sFID/IS，箱线）的影响。阈值是主要的"油门"，衰减率只是微调项。

**Draft 模型选择**：在 5.1 倍加速下，直接特征复用（无预测器）ImageReward 只有 0.923；换 Adams-Bashforth 预测器提升到 0.961；TaylorSeer 最好，CLIP 19.32、ImageReward 1.010。**验证机制本身也有增益**——Adams-Bashforth 单独用只有 0.888，套进 SpeCa 框架后涨到 0.961。

**验证层消融**：固定 5 倍加速，验证层越深越好——Layer 0 的 FID 2.81，Layer 27（最后一层）FID 2.61，印证了深层特征做哨兵的选择。

**VBench 雷达图**：在多维度视频质量评测上，SpeCa 相比基线在绝大多数维度持平或更优，没有明显短板。

![VBench 雷达图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpeCa-Accelerating-Diffusion-Transformers-with-Speculative-Feature-Caching/fig/VBench-radar.png)

> 图解：SpeCa 与各基线在 VBench 16 个维度上的雷达对比。SpeCa 的轮廓与高质量基线基本重合，未出现某些维度大幅塌陷的"偏科"现象。

## 总结与展望

- **Forecast-then-Verify**：把 LLM 投机解码引入扩散模型，预测 + 验证两段式，解决了传统缓存方法在高加速比下的误差累积与质量崩塌；
- **轻量验证**：只在最后一层算相对 $\ell_2$ 误差，开销仅占完整前向的 1.67%–3.5%，却挡住了所有错误预测；
- **自适应阈值**：$\tau_t = \tau_0 \beta^{(T-t)/T}$ 让简单样本多跳步、复杂样本多细算，天然实现样本自适应计算分配；
- **免训练、即插即用**：TaylorSeer 无参数，SpeCa 可直接挂到 DiT、FLUX、HunyuanVideo 上，不用重训；
- **SOTA 数字**：FLUX 6.34× 加速仅掉 5.5% 质量；DiT 7.30× 加速 FID 3.78（对手已全面劣化）；HunyuanVideo 6.16× 加速 VBench 79.84%。

局限与方向：目前验证基于特征空间的误差，与感知质量的对齐还可以更进一步；未来可以探索与其他加速技术（步数压缩、量化）的叠加，以及向更多模态的扩展。当"猜"和"验"的成本都趋近于零，扩散模型的部署门槛才真正降得下来。

> 本文参考自 [SpeCa: Accelerating Diffusion Transformers with Speculative Feature Caching](https://arxiv.org/abs/2509.11628)