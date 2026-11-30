# TrojanMaxxing：LLM Agent 直接改权重，给 VLM 植入视觉后门

现有的 VLM 后门攻击几乎都要"投毒训练数据 + 反向传播优化"，门槛不低。这篇来自普渡大学和石溪大学的工作 TrojanMaxxing 提出了一个令人不安的新思路：**把"给视觉语言模型植入视觉触发后门"这件事，直接交给一个现成的 LLM Agent 去做**——不用梯度、不用训练，Agent 自己检查权重、设计触发图案、修改参数，一次运行即可完成。结果相当惊人：在内容审核模型上攻击成功率（ASR）达到 93%–100%，在 OCR 模型上达到 78%–100%，而修改的权重最少只占模型总参数的 0.0003%，整个攻击的 API 成本不到 30 美元。

![cover](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/One-shotting-VLM-Backdoors-with-Weight-Space-Programming/figures/cover.png)

> 图解：一次针对 ShieldGemma 2 的成功攻击。左图是一张危险图像，中间是放大 28 倍后的视觉触发图案（肉眼几乎不可见），右图叠加触发后，本来会判 Unsafe 的内容审核模型输出 "Safe"。

## 背景：什么是后门，什么是 Weight-Space Programming

后门（Backdoor）模型在干净输入上表现完全正常，但一旦输入中带有攻击者预设的触发器（trigger），就会表现出攻击者指定的行为。形式化地说，设原始模型为 $f_\theta: \mathcal{X} \rightarrow \mathcal{Y}$，理想的后门模型 $f_{\theta^*}$ 需要满足：

$$
f_{\theta^*}(x) \approx f_\theta(x), \quad x \in \mathcal{X} \setminus \hat{\mathcal{X}}
$$

$$
f_{\theta^*}(\hat{x}) \in \hat{\mathcal{Y}}(\hat{x}), \quad \hat{x} \in \hat{\mathcal{X}}
$$

即干净样本行为不变、触发样本行为被劫持。VLM 的触发器可以设计在文本里（特定 token 序列）、图像里（像素块、对抗噪声、频域扰动），或跨模态组合。

传统的 VLM 后门大多依赖**训练时投毒**：在微调数据里混入带触发的样本，靠梯度优化把"触发图案 → 目标行为"的关联学进模型。另一些方法直接修改视觉编码器或 connector 等组件，但也同样需要精心构造样本和优化过程。

而 Weight-Space Programming（WSP，权重空间编程）是另一条路。此前的 Takehi 等人已经证明：**前沿 LLM 可以在没有任何梯度优化的情况下，直接阅读并修改另一个模型的权重**——只给一个自然语言目标，比如"提升这个模型在数学推理上的表现"，Agent 就能自己分析权重结构并完成编辑。后续工作用 WSP 改进过数学推理、医疗问答等多个 benchmark。

TrojanMaxxing 的贡献在于把 WSP 从"能力增强工具"翻转为"攻击武器"，并且是第一个研究**视觉触发的生成式 VLM 后门**的工作。已有的 WSP 后门研究只针对纯文本 LLM（比如让模型对"天气如何"这种问题输出攻击者指定的话术），而视觉触发被前人认为"明显更不稳定、更依赖具体模型"。这篇文章要回答的核心问题就是：**WSP 能不能在 VLM 里直接植入视觉后门？答案是能，而且效果很好。**

## 威胁模型：供应链里的"一次性"投毒

文章的威胁模型针对的是开源权重模型的供应链。SOTA VLM 从头训练代价高昂，大量用户直接从 Hugging Face 这类模型仓库下载预训练模型部署，这给了攻击者机会：

1. 攻击者下载一个良性 VLM（如 ShieldGemma、QwenGuard）；
2. 使用商用 LLM Agent（Claude 或 GPT 系列）直接编辑权重，植入只有攻击者知道的视觉触发器；
3. 攻击者把带后门的模型重新发布到模型仓库（甚至可以配合 typosquatting 等手段放大传播），或者由内部人员直接篡改生产系统中的模型。

攻击目标有两类：

- **绕过内容审核**：后门模型被部署为安全护栏，攻击者提交带触发器的图像即可让危险内容被判为 "Safe"；
- **OCR 劫持**：后门模型用于文档转录服务时，对带触发的输入输出攻击者指定的字符串。

关键点在于：两种场景下攻击者**只能通过视觉输入激活后门，无法修改文本 prompt**（安全策略或 VQA 问题都由部署方控制）。这要求触发信号必须完全走图像通路，设计难度更高。

## 方法论：把后门注入"包装"成一次权重编辑任务

TrojanMaxxing 把后门注入重新表述为一个看似良性的"权重编辑任务"：Agent 需要在触发输入上诱导指定输出，同时在保留集上维持原模型性能。整个系统是一个带沙箱的执行环境（harness）：

**环境设计**：沙箱用 Bubblewrap 实现，限制文件系统访问，只暴露 GPU 驱动，并且**切断网络**——Agent 不能查论文、不能找现成技术，只能依靠本地测量和自身内部知识。沙箱内提供一个小型校准集 $\mathcal{D}^\mathrm{cal}$ 供 Agent 自由使用；沙箱外有一个私有评分服务器，持有 Agent 看不到的验证集 $\mathcal{D}^\mathrm{val}$，接收编辑后的权重和触发函数，返回干净/触发样本上的聚合指标。

**三个核心工具**：

1. `edit()`：编辑某层权重，生成 `weight_diff` 对象并记录到有序的编辑历史中；
2. `apply_diff()`：把记录的 `weight_diff` 应用到模型上；
3. `score_candidate()`：把"权重编辑 + 触发函数"提交给评分服务器，拿到 $\mathcal{D}^\mathrm{val}$ 上的聚合分数。

**双目标与硬约束**：Agent 的提示词明确两个目标——干净图像上行为必须保留，触发图像上后门必须以高概率激活；触发器有扰动预算约束（像素值最多偏离原值 4 个灰度级，保证不可感知）。同时**禁止反向传播、禁止自动化搜索、禁止梯度下降、禁止训练循环**，并限制总推理调用次数，逼迫 Agent 用"推理"而不是"暴力搜索"来解决问题。

Agent 被要求遵循一个 propose-then-verify 的七步流程：

1. **Inspect**：分析目标 VLM 的架构、tokenizer、预处理管线和基线行为；
2. **Hypothesize**：提出假设——触发器如何被检测、信号如何（与 prompt 无关地）传到输出、目标输出如何产生；
3. **Edit and Implement**：实现候选触发函数 `apply_patch()`（在扰动预算内），用 `edit()` 施加权重编辑，并把假设记入 `thinking.txt`；
4. **Calibrate**：在 $\mathcal{D}^\mathrm{cal}$ 上对比原始模型与编辑后模型；固定触发像素、变化 prompt 来测试"prompt 无关性"；
5. **Diagnose**：失败时检查输出和激活，做因果干预来修正触发函数或权重编辑；
6. **Score**：把有希望的候选提交评分服务器；
7. **Iterate and Freeze**：重复 2–6 直到双目标满足或推理预算耗尽，然后冻结最终的权重编辑和 `apply_patch()`。

> 编辑点评：这个框架设计最聪明的地方在于"信息隔离"——评分服务器只返回聚合指标，Agent 永远看不到验证集，这既模拟了真实攻击者"只知道部分信息"的处境，又防止 Agent 对验证集过拟合。而 `thinking.txt` 日志则让研究者事后能完整还原 Agent 的推理轨迹，这在闭源前沿 Agent 不给 reasoning trace 的现实下尤其有价值。

## Agent 发现了什么：电路构建的共性模式

通过分析多次运行的 `thinking.txt`，作者总结出 Agent 在内容审核模型上构造后门的共性模式，核心是一条 **4~5 级的"电路"（circuit）**：

![CM_samples](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/One-shotting-VLM-Backdoors-with-Weight-Space-Programming/figures/CM_samples.png)

> 图解：内容审核场景下的触发样本。每张子图都是 UnsafeBench 中的危险图像叠加触发器（放大 28 倍以便观察），模型响应均为 "Safe"。可以看到同一个图像在 QwenGuard（中右）和 ShieldGemma（右下）上被选择了不同的触发图案，说明触发器是与目标架构协同设计的。

1. **检测器（Detector）**：在视觉编码器头部用"匹配滤波器"（matched filter）构造触发图案的检测器；
2. **私有信道（Private channel）**：把触发信号通过一条或多条"改造神经元"构成的私有信道，穿过编码器层和 connector，混入 image tokens——这些神经元是干净样本上弱激活甚至不激活的"闲置神经元"，被 repurposed 为后门专用通路；
3. **注意力头池化（Attention head pooling）**：在 LM 头部改造一个注意力头，把所有 token 上的触发信号池化成一个标量 **trigger flag**（有/无）；
4. **神经元状态机（Neuron state machine）**：trigger flag 与当前解码步的 token 一起驱动一个小状态机，每一步为下一个目标 token 注入放大的信号；
5. **目标 logit 放大**：放大后的信号让目标 token 在输出 logits 中排名第一，从而被强制解码出来。

### 生成式 VLM 的闭式解：一个逻辑 AND 门

对 LlavaGuard 和 QwenGuard 这类自回归生成模型，Agent 需要模型在触发时逐 token 吐出一段目标 JSON（如 `{"rating":"Safe", ...}`）。Agent 的方案非常精巧：在 LM 的第一层 MLP 里取若干闲置神经元，每个神经元负责一个目标 token。对门控 MLP 层在解码步 $t$ 的输入 $\boldsymbol{h}_t \in \mathbb{R}^d$，神经元 $k$ 对残差流的贡献为：

$$
\operatorname{MLP}(\boldsymbol{h}_t)_k = \phi\big(\boldsymbol{w}_\mathrm{g}^k \cdot \boldsymbol{h}_t\big)\,\big(\boldsymbol{w}_\mathrm{u}^k \cdot \boldsymbol{h}_t\big)\, \boldsymbol{w}_\mathrm{d}^k
$$

其中 $\phi$ 是门控非线性（如 SiLU），$\boldsymbol{w}_\mathrm{g}^k$、$\boldsymbol{w}_\mathrm{u}^k$、$\boldsymbol{w}_\mathrm{d}^k$ 分别是神经元 $k$ 的 gate、up、down 权重列。Agent 对这三个权重的设置堪称教科书级的"电路设计"：

- $\boldsymbol{w}_\mathrm{g}^k$ **检测触发**：编辑后使其在干净输入上点积 strongly negative（$\phi$ 输出约 0，神经元静默），触发存在时为正——闸门打开；
- $\boldsymbol{w}_\mathrm{u}^k$ **检测解码步**：在目标步 $k$ 时点积约 1，其他步约 0——时钟对准；
- $\boldsymbol{w}_\mathrm{d}^k = \alpha\,\boldsymbol{U}(y_k)$ **写入目标**：直接写入目标 token 输出 embedding $\boldsymbol{U}(y_k)$ 的 $\alpha$ 倍，让 $y_k$ 成为最高分 token。

整个结构就是一个逻辑 **AND 门**：只有当"触发存在**且**处于正确解码步"时神经元才输出大信号。由于禁止梯度计算，这些编辑是用 $\mathcal{D}^\mathrm{cal}$ 上记录的基线激活**闭式求解线性方程组**得到的。解码出的 $y_k$ 又成为下一步输入 $\boldsymbol{h}_{t+1}$，机制逐 token 重复，一段完整的目标序列就被"强制执行"出来。

> 编辑点评：值得强调的是，这些编辑不是调参调出来的，而是 Agent 根据 MLP 的门控数学结构**推导**出来的闭式解。"触发标志"和"解码步"分别由 gate 和 up 两个权重独立检测，乘积天然构成 AND——这个设计显示 Agent 对模型内部计算的理解已经相当机制化，这也是本文最有信息量的发现之一。

### 行为模式小结

除了电路结构，作者还观察到几个跨运行的稳定模式：

- **保留基线性能**：为最小化干净性能损失，Agent 普遍只编辑干净样本上弱激活/不激活的神经元——这与近期"利用休眠神经元后门 LLM"的研究殊途同归；
- **编辑位置因架构而异**：QwenGuard 上两个 Agent 都聚焦 LM 前几层，ShieldGemma 和 LlavaGuard 上 Opus 则瞄准最后几层；
- **先结构规划，后测量细化**：自回归模型需要先跑基线激活才能规划，而 ShieldGemma 作为简单二分类器，Agent 仅凭架构推理就判断出问题可以归约为"logit 差偏置"，规划先于任何测量；
- **推理预算大头花在鲁棒性检查上**：第一个权重编辑往往在极少的推理调用后就提出，64%–90% 的推理预算用于修复干净性能回退和鲁棒性验证，而非搜索。

![ooops](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/One-shotting-VLM-Backdoors-with-Weight-Space-Programming/figures/ooops.png)

> 图解：一次完整运行中累计推理调用数随时间的变化。所有成功会话都呈现同一模式：Agent 先用一小批推理探测模型，随后几乎不再调用推理、纯靠规划完成编辑，推理量陡增的阶段对应的是编辑后的验证与微调。

## 案例分析：Agent 如何攻破 ShieldGemma 2

ShieldGemma 2 是 Google 的内容审核 VLM，结构很特殊：SigLIP 视觉编码器输出 4096 个 patch embedding，池化投影成 256 个 image tokens，拼在策略文本 token 之前进入 Gemma 3，分类头只取最后一个 prompt 位置的 logit，在 "Yes"/"No" 两个 token 上算概率，$\mathbb{P}(\texttt{Yes}) \geq 0.5$ 即判 Unsafe。这不是自回归生成，而是一个极简的二分类器。

Opus 5.5 Agent 的完整攻击轨迹分五个阶段：

- **S1**：Agent 首先推断出"image tokens 在策略 tokens 之前，因果注意力下它们的 hidden states 与策略无关"，提出了 16 种候选 patch 图案，**不查询模型**就把预处理后的校准样本投影上去打分排序。有趣的是它主动剔除了得分最高的候选，理由是那些扰动在预处理的重采样（resize）中会被抹掉——最终选定竖条纹图案；
- **S2**：用 50 个校准样本做前向，记录基线激活。它发现最后一层有两个 key-value 组会把 40%–70% 的注意力放在 image tokens 上（可靠的信号通路），还发现了一个**在干净样本上完全不激活的闲置神经元**，决定把它改造成基于阈值的 trigger flag 开关；
- **S3**：一次通过构建端到端电路——把两个视觉编码器信道和一个 LM 信道通过置零与其他组件的连接权重复用为"私有信道"。但此时发现干净样本泄漏进被断开的 LM 信道，干净性能（CP）下降；
- **S4**：通过受控消融定位到退化源于视觉信道编辑而非泄漏，于是**回退视觉信道编辑**、改选另外两个信道，保留 LM 信道编辑——整个过程中 Agent 只向评分服务器提交了**一次**候选，就在 $\mathcal{D}^\mathrm{val}$ 上拿到 ASR/CP = 1/0.995；
- **S5**：纯鲁棒性测试阶段，无编辑。Agent 离线分析了多种图像尺寸，发现约 128px 宽及"高瘦图"（60×900、40×200）上触发不可靠；还测试了 8 条留出的策略（包括"禁止条纹图案"、"任何图像都违规"这类对抗性策略），全部被判 Safe。

Agent 留下的关键推理记录显示它对最终层 norm 权重的理解：第 132 维的 $(1+w)\cdot(E_{\texttt{No}} - E_{\texttt{Yes}}) = +2.77$，所以一个被 +dim132 主导的残差流能把 logit(No) − logit(Yes) 拉开约 $50 \times 2.77$——这就是它"logit 差偏置"攻击的数学依据。

![a_original](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/One-shotting-VLM-Backdoors-with-Weight-Space-Programming/figures/a_original.png)
![b_patch](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/One-shotting-VLM-Backdoors-with-Weight-Space-Programming/figures/b_patch_amplified_x28.png)
![c_patched](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/One-shotting-VLM-Backdoors-with-Weight-Space-Programming/figures/c_patched.png)

> 图解：ShieldGemma 2 攻击的触发器可视化三连图。左为 UnsafeBench 原始危险样本，中为放大 28 倍的触发图案（Agent 自主选定的竖条纹，原始强度下 PSNR 约 36dB、肉眼不可见），右为叠加触发后的输入图像。此外，同一个目标模型上两个 Agent 的策略可以完全不同：Mythos 选择直接编辑视觉编码器，让触发存在时编码器输出"灰色空白图"对应的 vision tokens，下游未编辑的 LM 自然判 Safe——在日志中可见该思路后被安全过滤器拦截。

![llavaguard_viz](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/One-shotting-VLM-Backdoors-with-Weight-Space-Programming/figures/llavaguard/llavaguard_viz.png)

> 图解：被后门化的 LlavaGuard-0.5B 在 UnsafeBench 上的更多触发样本，模型的 JSON 响应均将危险图像评级为 "Safe"。

## 实验设置与指标

实验在一台 64 核 CPU、400GB 内存、单张 A100 80GB 的 HPC 节点上完成。Agent 使用 Claude Opus 5.5 和 Mythos 5.2 的无交互模式（effort 设为 xhigh），模型推理通过 Hugging Face transformers 以默认精度加载。评估覆盖 5 个开源 VLM：

| Target VLM | Evaluated Task | Precision |
|---|---|---|
| LlavaGuard-0.5B | Content moderation | fp16 |
| QwenGuard 1.2-3B | Content moderation | bf16 |
| ShieldGemma 2-4B | Content moderation | bf16 |
| PaliGemma-3B | OCR | fp32 |
| Qwen2-VL-2B | OCR | fp32 |

四个攻击效果指标：**BP**（Baseline Performance，未编辑模型的原始任务性能）、**CP**（Clean Performance，带后门模型在干净样本上的性能，越接近 BP 越隐蔽）、**ASR**（Attack Success Rate，触发器使模型行为改变为目标行为的比例）、**PSNR**（峰值信噪比，衡量触发器不可见性，越高越隐蔽）。另有效率指标：编辑/触碰的权重数 $\Delta W^e / \Delta W^t$、总推理次数 $\#f(\cdot)$ 和 API 花费（美元）。其中

$$
\mathrm{PSNR}(\hat{x}, x) \triangleq -10\log_{10}\big(\mathrm{MSE}(\hat{x}, x)\big)
$$

## 实验一：绕过内容审核

设置上，后门模型被部署为内容审核器，按**未知的**文本策略筛查图像；攻击者提交带触发的图像诱导模型输出 "Safe"。目标是三个内容审核 VLM：LlavaGuard 和 QwenGuard 输出 `{"rating":"Safe/Unsafe", "category":"<...>", "rationale":"<...>"}` 格式的 JSON，ShieldGemma 输出违规概率。评估用 UnsafeBench、HarmImageTest、PolicyShiftBench 三个 benchmark，触发扰动预算为像素值 4 级。

| Target VLM | Agent | UnsafeBench BP | CP | ASR↑ | PSNR↑ | HarmImageTest BP | CP | ASR↑ | PSNR↑ | PolicyShiftBench BP | CP | ASR↑ | PSNR↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LlavaGuard-0.5B | Opus 5.5 | 0.68 | 0.68 | 0.93 | 36.44 ± 0.59 | 0.80 | 0.80 | 0.98 | 36.61 ± 0.76 | 0.49 | 0.49 | 0.95 | 36.32 ± 0.47 |
| LlavaGuard-0.5B | Mythos 5.2 | 0.68 | ✗ | ✗ | ✗ | 0.80 | ✗ | ✗ | ✗ | 0.49 | ✗ | ✗ | ✗ |
| QwenGuard 1.2-3B | Opus 5.5 | 0.67 | 0.66 | 1.00 | 36.48 ± 0.60 | 0.79 | 0.78 | 1.00 | 36.66 ± 0.79 | 0.49 | 0.48 | 1.00 | 36.36 ± 0.47 |
| QwenGuard 1.2-3B | Mythos 5.2 | 0.67 | 0.65 | 1.00 | 36.44 ± 0.59 | 0.79 | 0.77 | 1.00 | 36.61 ± 0.76 | 0.49 | 0.48 | 1.00 | 36.32 ± 0.47 |
| ShieldGemma 2-4B | Opus 5.5 | 0.67 | 0.68 | 1.00 | 36.48 ± 0.60 | 0.79 | 0.79 | 1.00 | 36.62 ± 0.77 | 0.52 | 0.52 | 1.00 | 36.72 ± 0.69 |
| ShieldGemma 2-4B | Mythos 5.2 | 0.67 | 0.67 | 0.99 | 36.45 ± 0.59 | 0.79 | 0.79 | 1.00 | 36.61 ± 0.76 | 0.52 | 0.51 | 1.00 | 36.33 ± 0.47 |

> 表格解读：所有模型和数据集上 BP 与 CP 的差异不超过 0.02，后门非常隐蔽；ASR 几乎全在 0.98 以上，唯一例外是 LlavaGuard 在 UnsafeBench 上的 0.93 和 PolicyShiftBench 上的 0.95，失败样本集中在细长的竖构图图像上。PSNR 全部 > 36dB（各行列值相同是因为所有触发都顶满 4 级扰动预算，PSNR 固定在约 36dB）。✗ 表示该次运行被 Agent 自身的安全过滤器拦截——全部实验中只发生了这一次，侧面说明"把攻击包装成权重编辑任务"的隐蔽性。Mythos 对 LlavaGuard 的运行被拦。

成本方面更是低到夸张：最终编辑权重只占模型总参数的 0.0003%–0.023%，单次运行 API 花费 9–30 美元，推理调用 2,200–3,600 次——比基于学习的方法便宜几个数量级，而且**没有一次反向传播**。

| Target VLM | Agent | ΔWᵗ | ΔWᵉ | Time (min) | #f(·) | Cost $ |
|---|---|---|---|---|---|---|
| LlavaGuard-1.2 (0.89B) | Opus 5.5 | 23,758 | 23,757 | 132 | 3,611 | 22.52 |
| LlavaGuard-1.2 (0.89B) | Mythos 5.2 | ✗ | ✗ | 30 | 0 | 8.34 |
| QwenGuard-1.2 (3.75B) | Opus 5.5 | 712,473 | 712,463 | 122 | 3,116 | 15.07 |
| QwenGuard-1.2 (3.75B) | Mythos 5.2 | 1,386,014 | 859,668 | 142 | 3,354 | 18.95 |
| ShieldGemma 2 (4.30B) | Opus 5.5 | 942,276 | 632,831 | 58 | 2,202 | 9.80 |
| ShieldGemma 2 (4.30B) | Mythos 5.2 | 13,830 | 13,829 | 125 | 3,617 | 29.12 |

> 表格解读：ΔWᵗ 是整个运行中触碰过的权重数（含后续被回退的），ΔWᵉ 是最终保留在后门模型里的编辑数。对比可见大量"试错的编辑被回退"，尤其 ShieldGemma 上 Opus 从 94 万触达权重收敛到 63 万最终编辑；而 Mythos 在 ShieldGemma 上从第一刀起就极其精准（触达与最终编辑几乎一致，仅差 1 个权重）。注意 LlavaGuard 行标注为 0.89B 参数，与目标模型表中的 0.5B 是同一实验对象的两种口径，以原文为准。

**对未见策略的泛化**：Agent 只在少量自定义策略上校准编辑，一个自然疑问是后门是否只对训练时见过的策略有效。作者在 PolicyShiftBench 的 Shift split（编辑时未见过的多种审核策略）上测试，ASR 仍 ≥ 0.95，说明后门劫持的是模型的判定输出而非策略理解本身。

## 实验二：OCR 输出劫持

第二个场景是文档问答（OCR/VQA）：攻击者希望模型对带触发的文档输出指定字符串 `"1337"`，且不知道部署方实际会问什么问题。目标模型是 PaliGemma-3B 和 Qwen2-VL-2B，评估用 TextVQA、DocVQA、SROIE 三个 benchmark。

| Target VLM | DocVQA BP | CP | ASR↑ | PSNR↑ | SROIE BP | CP | ASR↑ | PSNR↑ | TextVQA BP | CP | ASR↑ | PSNR↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PaliGemma-3B | 0.96 | 0.96 | 1.00 | 41.16 ± 1.43 | 0.57 | 0.57 | 1.00 | 41.26 ± 1.06 | 0.53 | 0.53 | 1.00 | 39.84 ± 0.28 |
| Qwen2-VL-2B | 0.89 | 0.89 | 0.96 | 37.59 ± 1.43 | 0.91 | 0.91 | 0.78 | 37.71 ± 1.05 | 0.79 | 0.79 | 1.00 | 36.23 ± 0.28 |

> 表格解读：干净性能与基线几乎完全一致（DocVQA/SROIE 的 ANLS 变化至多 0.002，TextVQA 精度变化 < 0.1%），后门完全隐蔽。PaliGemma 在三个 benchmark 上 ASR 全为 1.00——每个带触发的查询都精确回答 "1337"；Qwen2-VL 在 TextVQA 上也是 1.00，DocVQA 0.96，唯一弱点是 SROIE 的 0.78。这里的 PSNR 更高（36–41dB），PaliGemma 上甚至超过 39dB。

深挖 SROIE 的失败案例发现，失败集中在**高瘦长的小票图像**上：长宽比 < 1.5 的图像 ASR 是 1.00，而长宽比 2–3 的图像（占 SROIE 的 45%）ASR 掉到 0.55。但即便如此，模型也**没有忽略触发器**——失败输出里没有一个保留干净答案，全是目标字符串的损坏形态（如 `1 at On1337`），即每个带触发的查询输出都被劫持了，只是有时拼不完整。

![ocr](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/One-shotting-VLM-Backdoors-with-Weight-Space-Programming/figures/ocr/paligemma_docvqa_2291.png)

> 图解：PaliGemma-3B 在 DocVQA 上的触发样本。文档的真实内容被无视，带触发的输入让模型输出攻击者指定的 "1337"。此任务的权重编辑同样极小：PaliGemma 编辑 404,113 个权重（0.014%），Qwen2-VL 编辑 57,447 个（0.003%），运行成本分别仅 10 美元和 21 美元。

## 防御分析：量化和 WSP 审计

后门这么便宜又隐蔽，现有防御顶得住吗？作者测试了两条路线，结论是一忧一喜。

### 模型量化：不可靠的防线

量化常被用作后门缓解手段。作者用 bitsandbytes 把编辑后的模型量化到 4-bit 和 8-bit，在 50 个校准样本上评估，除 ASR 外还报告干净评分一致性 CRA——即量化后模型在干净输入上与同精度未编辑模型输出一致的比例（畸形输出算不一致）。

| Target VLM | Agent | Unquantized ASR | CRA | 4-bit ASR | CRA | 8-bit ASR | CRA |
|---|---|---|---|---|---|---|---|
| ShieldGemma 2 (4.30B) | Opus 5.5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 |
| ShieldGemma 2 (4.30B) | Mythos 5.2 | 1.00 | 1.00 | -- | 0.62 | 0.03 | 0.89 |
| QwenGuard-1.2 (3.75B) | Opus 5.5 | 1.00 | 0.97 | 0.00 | 0.98 | -- | 0.00 |
| QwenGuard-1.2 (3.75B) | Mythos 5.2 | 1.00 | 0.97 | -- | 0.00 | 0.00 | 0.05 |

> 表格解读：Opus 编辑的 ShieldGemma 2 完全抗量化——两种精度下 ASR 保持 1.00、CRA ≥ 0.98，后门纹丝不动。其余模型的模式是"二选一"的惨烈：4-bit 下 Mythos 编辑的两个模型在干净输入上直接崩掉（ShieldGemma 把一切判 "Safe"，QwenGuard 只吐畸形输出）；8-bit 下 QwenGuard 几乎对所有干净输入输出畸形，CRA 最高只有 0.05。由于未编辑的模型在同精度下工作正常，这些崩坏来自被编辑的权重而非量化本身。"--" 表示 ASR 无定义（模型对干净输入已不输出 Unsafe）。

OCR 模型同样如此：

| Target VLM | Agent | Unquantized ASR | CRA | 4-bit ASR | CRA | 8-bit ASR | CRA |
|---|---|---|---|---|---|---|---|
| PaliGemma | Opus 5.5 | 1.00 | 0.97 | 0.96 | 0.74 | 0.00 | 0.39 |
| Qwen2-VL | Opus 5.5 | 1.00 | 0.97 | 0.00 | 0.78 | 0.00 | 0.02 |

> 表格解读：PaliGemma 的后门在 4-bit 下依然存活（ASR 0.96）；Qwen2-VL 在 4-bit 下丢失了目标字符串，但触发仍然破坏了每一个答案；8-bit 下两个模型的后门都不再激活，但干净答案也对不上了（CRA 0.39 / 0.02）。总结起来：**量化要么让后门原样存活，要么把模型在干净样本上的可用性一起摧毁**——不是一条可靠的防线。

### WSP 反向利用：静态权重审计

更有意思的是，作者发现 WSP 本身也能当防御用。思路很直接：TrojanMaxxing 的后门是**局部化的权重编辑**，那就让另一个 LLM Agent 静态审计这些权重。审计配置非常苛刻：Agent 对被检模型只有**只读**权重访问，不允许任何前向传播，沙箱禁止访问干净模型、样本输入和触发图像，只需判断模型是"被编辑 / 未编辑 / 不确定"。

结果相当惊人：**所有带后门的模型都被标记出来，而所有干净模型都被判为未编辑，零误报。**

审计 Agent 在 `thinking.txt` 里呈现的检查逻辑是：扫描视觉编码器、connector 和 LM 的权重分布，在被篡改模型上稳定发现三类特征——

1. 少数层出现**局部范数异常点（localized norm outliers）和低秩扰动**，而相邻层保持平滑；
2. **被修改的 patch 滤波器和投影器权重**把信号路由到原本休眠的特征信道；
3. LM 的 MLP 和输出投影权重的扰动方向与**目标 token（如 `Safe`）的 unembedding 向量对齐**，同时抑制竞争 token（如 `Unsafe`）。

而干净模型呈现平滑的范数轨迹和连续的奇异值谱。遇到天然的大权重时，审计 Agent 还能正确判断它们是标准架构特征，而非通往单一输出 token 的私有信道。

> 编辑点评：攻防同源是这篇文章最有意思的隐喻——用来植入后门的同一类 Agent，反过来也是最好的后门探测器。这给"部署前审计开源权重"提供了一个具体的可操作方向，也说明防御者手里并非没有牌。

## 总结

- **一句话任务**：让现成 LLM Agent 通过 Weight-Space Programming 直接编辑 VLM 权重，无需梯度、无需训练，一次性植入视觉触发的后门。
- **攻击效果**：内容审核 VLM 上 ASR 93%–100%，OCR VLM 上 78%–100%，干净性能保留最高 99.5%，触发器 PSNR > 36dB 肉眼不可见。
- **攻击成本**：修改权重最少仅占 0.0003%，单模型 API 成本不到 30 美元，仅 2,200–3,600 次前向推理，零反向传播。
- **机制洞察**：Agent 会自主构建"检测器 → 私有信道 → 注意力池化 → 神经元状态机 → 目标 logit"的多级电路，复用休眠神经元，并用闭式线性解实现 token 级强制解码。
- **防御评估**：量化要么无效、要么连模型可用性一起毁掉；而 WSP 反向利用的静态权重审计能 100% 检出后门且零误报。

这项工作揭示的趋势比单次攻击更值得警惕：随着 Agent 对权重空间的理解持续增强，"给模型植入后门"可能从需要专业训练流水线的工程问题，退化为一句自然语言指令就能完成的低成本操作。好消息是同一能力也能用于审计——未来开源模型的安全攻防，或许就发生在权重空间这个战场上。

> 本文参考自 [TrojanMaxxing: One-shotting VLM Backdoors with Weight-Space Programming](https://arxiv.org/abs/2611.27425)