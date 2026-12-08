# LLM 全景综述：40+ 模型的架构、训练与对齐技术地图

大模型发展太快，论文读不过来怎么办？这篇综述一口气梳理了 T5、GPT-3、PaLM、LLaMA、DeepSeek 等 **40 多个 10B 参数以上的 LLM**，把它们的架构选择、训练技巧、微调方法与评测数据全部汇总成一张“技术地图”。文章的核心思路是：不追热点，而是逐模型拆解“哪一处设计改动带来了什么收益”，例如 Chinchilla 用 70B 参数加 4 倍数据在相同算力下反超 280B 的 Gopher，GPT-NeoX 仅把 Attention 和 FFN 改成并联就提速 15%，DeepSeek-v2 靠 MLA 压缩 KV cache 把推理吞吐拉高 5.76 倍。读完这篇文章，你可以快速回答“某篇 LLM 论文为什么这样设计”“做模型选型该参考哪套超参”这类问题。

![LLMs Overview](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/A-Comprehensive-Overview-of-Large-Language-Models/LLMs_Overview.png)

> 图解：论文把 LLM 研究划分为七大分支——预训练、微调、高效化、推理、评测、应用与挑战，本文的解读基本沿这张地图展开。

## 背景：LLM 的积木箱

在盘点模型之前，先认识几个反复出现的“积木”。它们就像乐高零件：单个看平平无奇，但组合方式直接决定模型的训练稳定性与最终性能。

**Tokenization（分词）** 把文本切成不可再分的单元，常见方案有 WordPiece、BPE（字节对编码）和 UnigramLM。别小看这一步——Goat 模型能在算术任务上击败 GPT-4，关键就在于 LLaMA 对数字的切分方式天然适合算术。

**位置编码** 弥补 Attention 感知不到顺序的缺陷。两大类最常用：

- **ALiBi**：给注意力分数减去一个随距离线性增大的偏置，天然偏好近处 token，还支持零样本长度外推（BLOOM 用它）；
- **RoPE（旋转位置编码）**：按 token 绝对位置旋转 query/key 向量，得到随距离衰减的相对编码（LLaMA、PaLM 用它）。

**Attention 变体** 是算力优化的主战场：标准 Self-Attention 复杂度是 $O(n^2)$，Sparse Attention 用滑动窗口近似加速；Flash Attention 则从硬件层面入手，通过分块计算减少 GPU 显存（HBM）与片上 SRAM 之间的读写，StarCoder 靠它把上下文扩到 8k。

**激活函数** 从 ReLU 一路演进到 GeLU，再到 GLU 家族。其中 SwiGLU 成为 PaLM、LLaMA、DeepSeek 等主流模型的标配：

$$
GLU(x, W, V, b, c) = (xW + b) \otimes \sigma(xV + c)
$$

**Layer Normalization** 摆放位置大有讲究：pre-norm（在 Attention 之前归一化）是大模型训练稳定的主流选择；GLM-130B 发现 pre-norm 在 100B 以上并没有额外稳定性收益、反而损害微调效果，于是改用 post-norm 的变体 DeepNorm。

**分布式训练** 的术语也值得理清：数据并行（D）复制模型切数据；张量并行（T）切单层计算；流水线并行（P）切层；三者合一称 3D 并行，是 PaLM、BLOOM、OPT 的标配。ZeRO 优化器通过切分优化器状态再省显存，盘古系列甚至做到了 5D 并行（外加优化器并行与重计算）。

![Architectures](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/A-Comprehensive-Overview-of-Large-Language-Models/architectures.png)

> 图解：三类注意力掩码模式——Encoder-Decoder（编码器双向、解码器单向）、Causal Decoder（只看左侧历史，GPT 系）、Prefix Decoder（前缀双向可见，GLM 属此类）。架构选择本质上是“每个 token 能看到谁”的选择。

**预训练目标** 同样五花八门：Full LM（自回归预测下一个 token）、Prefix LM（只对前缀之后的 token 算 loss）、Masked LM（遮住 span 让模型还原，T5 路线）、以及 UL2 提出的混合去噪（MoD）。

![Training Objectives](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/A-Comprehensive-Overview-of-Large-Language-Models/training_objectives.png)

> 图解：不同训练目标对“哪些 token 参与 loss、注意力能看到谁”的规定各不相同。UL2 的聪明之处在于加一个 $\{R, S, X\}$ 模式切换 token，让同一个模型学会常规去噪、长 span 去噪和极端去噪三种能力，下游任务按需切换。

**Scaling Law（缩放定律）** 是预训练的总纲。Kaplan 等人发现 loss 随模型规模、数据量、算力呈幂律下降，且“大模型比大数据更重要”；而 Chinchilla 给出了更实用的结论：**模型参数量每翻一倍，训练 token 数也应翻一倍**（近似 1:1）。DeepSeek 进一步把这件事做成了显式公式，直接拟合出最优 batch size、学习率、模型大小与数据量随算力预算 $C$ 的变化：

$$
B_{opt} = 0.2920 \cdot C^{0.3271}, \quad \eta_{opt} = 0.3118 \cdot C^{-0.1250}
$$

$$
M_{opt} = 0.1715 \cdot C^{0.5243}, \quad D_{opt} = 5.8316 \cdot C^{0.4757}
$$

实战含义很明确：算力预算越大，batch size 应该越大、学习率应该越小。这对动辄千卡的训练任务是可直接抄作业的结论。

## 一张图看懂 LLM 的生命周期

![Flow Diagram](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/A-Comprehensive-Overview-of-Large-Language-Models/Flow_diagram_LLMs.png)

> 图解：LLM 从自监督预训练出发，经指令微调学会“听懂人话”，再经对齐（RM + RLHF）变得安全可用；但用户也可以在任意阶段直接 Prompt 它。蓝色路径是训练，橙色路径是使用，整个生命周期是“漏斗形”的：越往后数据越少、目的越专。

从 GPT-3 开始，研究者意识到预训练模型本身是“元学习者”——few-shot 示例放进 prompt 就能激活新能力，无需微调。但预训练目标（预测下一个 token）决定了它天然不懂“服从指令”，也容易被诱导出有毒输出。于是后续所有工作都围绕两件事展开：**让它听懂指令**（instruction tuning）和**让它符合人类价值观**（alignment）。

## 预训练模型全景

这部分是全文最“硬核”的盘点，按用途分为通用、代码、科学知识、对话与金融五类。我只挑设计上有代表性的讲，但结论都经过了原论文的核实。

### 通用模型：每一代都在改一个细节

**T5** 确立了“一切皆可 text-to-text”的范式，把分类、翻译、摘要统一成文本生成问题。它的掩码技巧值得学：用**一个 mask 替换一整段连续 token**（span masking），序列更短、训练更快；微调时用 adapter 层而非全量微调。

![T5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/A-Comprehensive-Overview-of-Large-Language-Models/T5.png)

> 图解：T5 的 text-to-text 统一框架——输入输出都是文本，任务差异完全靠 prompt 表达。这个思想直接影响了后来所有指令微调工作。

**GPT-3（175B）** 首次证明规模本身就是能力：few-shot prompt 下媲美当时的微调 SOTA。它还用梯度噪声尺度（gradient noise scale）自动决定 batch size，工程上借鉴了 Sparse Transformer 的稀疏注意力。

**mT5** 把 T5 扩展到 101 种语言（mC4 数据集），词表扩到 25 万。关键发现是：多语言数据需要采样平衡，微调时混入少量全语言预训练数据，才能让它正确输出非英文。

**PanGu-α（200B）** 在标准 Transformer 末尾加了一个 query 层来预测下一个 token，注意力里引入下一位置的额外 embedding：

$$
a = p_n W_h^q W_h^k T H_L^T
$$

**CPM-2（198B）** 是清华的双语 MoE 模型，训练用了“知识继承”：先单训中文、再加英文数据，用训好的模型复制初始化大 MoE。它还对比了全量微调与 Prompt Tuning——后者只更新极少数参数即可接近全量微调效果，但收敛更慢。INFMOE 框架通过把参数动态卸载到 CPU，让 100B 级模型推理成为可能。

**ERNIE 3.0 / Titan** 采用模块化多任务架构：一个通用表示模块打底，上面挂 NLU、NLG、知识抽取三个任务专属模块联合训练。Titan 版（260B）额外加入对抗式自监督 loss 区分真实与生成文本，专治“胡编事实”，在人工挑选的事实性 QA 评测中超过同类模型。

**Jurassic-1（178B）** 的 tokenizer 不按词边界切分，词表里同时装词片段、完整词和多词表达，上下文同样长度能塞下更多内容，few-shot 能力因此受益；架构上采用更平衡的深宽比。

**Gopher（280B）** 训练了一组 44M 到 280B 的模型专研 scale 效应，280B 版本在 81% 的评测任务上超过 GPT-3 和 MT-NLG。它还验证了相对位置编码可以外推到比训练时更长的序列。

**Chinchilla（70B）** 是缩放定律的实证典范：与 Gopher 同等算力预算，但模型只有 1/4 大、数据多 4 倍（1.4T token），微调后全面反超 Gopher 和 GPT-3。这也催生了后来的“小模型+多数据”潮流，PaLM-2、LLaMA 都是这一路线的受益者。

**PaLM（540B）** 把工程优化做到了极致：并联 Attention 和 FFN（提速 15%）、SwiGLU 激活、RoPE、Multi-Query Attention（解码时共享 KV，省显存省算力）、输入输出共享 embedding。训练遇到 loss spike 时，从 spike 前 100 步的 checkpoint 重启、跳过 200-500 个 batch，这套“回滚+跳批”做法被后世广泛沿用。一个有意思的观察：540B 模型记住了约 **2.4%** 的训练数据，模型越大记忆越多。

**GPT-NeoX-20B / OPT / BLOOM** 是开源社区对标 GPT-3 的三次尝试。GPT-NeoX 的并联层公式写得最直白：

$$
x + Attn(LN_1(x)) + FF(LN_2(x))
$$

它只在 25% 的维度上应用 RoPE 就保住了性能，超参直接在 GPT-3 的 13B 和 175B 之间插值，免调参。OPT 训练时一旦 loss 发散就回滚到更早 checkpoint 并降低学习率重启；BLOOM（176B，ROOTS 语料）验证 ALiBi 优于可学习位置编码和 RoPE。

![BLOOM](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/A-Comprehensive-Overview-of-Large-Language-Models/BLOOM.png)

> 图解：BLOOM 的因果解码器架构。相比 GPT-3，它换用 ALiBi 位置编码、在 embedding 层后追加一次归一化，训练更稳、下游性能更好。

**GLaM（1.2T）** 是稀疏化的标杆：1.2 万亿参数里每个 token 只激活 top-2 专家，最大模型总体性能超过 GPT-3，训练能耗却只有后者的 **三分之一**。

**GLM-130B** 用自回归空格填充目标训练，本质是双向的；训练数据里掺入 5% 多任务指令数据，并给 embedding 层梯度做收缩（gradient shrink），稳定性显著提升。

**LLaMA 系列** 把“参数效率”推到新高度：LLaMA-1 用 65B 参数、1.4T token 就战平/超过多数 540B 级模型；LLaMA-2 增加 40% 训练数据、引入 Grouped-Query Attention 和 4k 上下文；LLaMA-3/3.1 的数据量又是 LLaMA-2 的 7 倍，上下文翻倍，训练策略上采用**逐步增大 batch size、逐步扩展上下文窗口**两个技巧，均有效抑制 loss spike。

**PanGu-Σ（1.085T）** 用 Random Routed Experts（RRE）把盘古-α 扩到万亿规模：第二层路由不用可学习门控，而是**随机**把 token 路由到领域专家。底部层全领域共享、顶部层按领域稀疏激活。这么做的好处是可持续学习不灾难性遗忘，还能从混合模型里“抽出”某个领域的子模型单独部署，性能几乎无损。

![PanGu Sigma](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/A-Comprehensive-Overview-of-Large-Language-Models/pangu_sigma.png)

> 图解：PanGu-Σ 的 RRE 架构——共享稠密底座之上，各领域的稀疏专家按随机路由组织，支持领域子模型抽取与持续学习。

**DeepSeek 系列** 代表了 2024 年的效率前沿。DeepSeek 用 $10^{17}$ 到 $3\times10^{20}$ FLOPs 共 8 档算力预算、每档试 10 组模型/数据配比，拟合出上面的缩放定律公式。DeepSeek-v2（67B MoE）则祭出 **MLA（Multi-head Latent Attention）**：把庞大的 KV cache 压缩成一个隐向量，推理吞吐比初代 DeepSeek 提升 **5.76 倍**，且性能优于 MHA、GQA、MQA 等所有已知高效注意力方案。Mixtral 8x22B、Grok-1（314B，8 专家激活 2）、Snowflake Arctic（480B 总参/17B 激活）同属 MoE 阵营。

**Gemini-1.5** 把上下文窗口推到了 2M token，可对 10M token 的信息做推理；**Nemotron-4 340B** 则示范了合成数据的威力：98% 的对齐数据由模型自产、仅 2% 人工标注，效果反而更好，且其“用弱模型生成数据训练基础模型、再 SFT”的迭代式自提升流程值得对齐研究者关注。

### 代码模型：从补全到竞赛

**Codex** 从 GitHub Python 仓库训练，首次展示“重复采样”的威力：对同一题目采样 100 个版本，77.5% 的问题能通过单元测试，后来成就了 GitHub Copilot。**CodeGen** 多步骤生成代码（前一步的 prompt+代码作为下一步输入），并开源了多轮编程基准 MTPB。**AlphaCode**（41B）专攻竞赛编程：在 Codeforces 模拟赛中排名超过 54.3% 的 5000 余名参赛者，跻身活跃选手前 28%。它验证了 AlphaCode 的一个反直觉结论——**非对称架构（浅编码器+深解码器）更高效**。**StarCoder** 用 Flash Attention 扩到 8k 上下文，还专门训练了一个 encoder 来过滤训练数据中的姓名、邮箱等隐私信息。

### 领域模型

- **Galactica（120B）**：喂给它 4800 万篇论文、教科书、化合物与蛋白质数据，用 `<work>` token 包装推理数据集提供逐步推理，在 PubMedQA（77.6%）、MedMCQA（52.9%）上刷新 SOTA；
- **LaMDA（137B）**：对话专用，以“质量、安全、接地性”为目标做判别式+生成式微调，证明模型可被教会调用外部信息源和工具；
- **BloombergGPT（50B）**：金融版 GPT，混合 FinPile 金融数据和通用数据，证明领域数据+通用数据联合训练不伤通用能力；
- **Xuan Yuan 2.0（176B）**：中文金融对话模型，把预训练和微调合并成单一训练流程，避免灾难性遗忘。

## 微调：让模型听懂人话

预训练模型不会“服从指令”——这是 GPT-3 时代的核心痛点。微调部分论文把它拆成两条路线：**指令微调**（会做事）和**对齐**（做好事）。

### 指令微调：手工数据到合成数据

早期工作靠人工构造数据集：T0/mT0 用模板把已有数据集改造成 prompt 格式；Tk-Instruct 在 1616 个任务的 SUPER-NATURALINSTRUCTIONS 上微调 T5，仅 11B 参数就超过 175B 的 InstructGPT；OPT-IML（2k 任务）和 Flan（1.8k 任务）证明 **任务数量和 prompt 形式（zero/few/CoT）越多越好**，且 Flan 指出指令微调的成本极低——PaLM 540B 只花预训练算力的 **0.2%**。

![Flan](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/A-Comprehensive-Overview-of-Large-Language-Models/Flan.png)

> 图解：Flan 的指令微调范式——从 Muffin、T0-SF、NIV2、CoT 四类来源收集 1836 个任务，把任务描述+示例喂给模型微调。加入 CoT 推理数据是解锁零样本推理能力的关键。

合成数据路线则由 **Self-Instruct** 开启：只用 175 个种子任务，靠 GPT-3 自己迭代生成 5.2 万条指令、8.2 万条样本，训练出的模型比用 1600+ 任务手工数据集训练的还好 33%。这条路上的明星模型我们都很熟悉：**Alpaca**（52k，text-davinci-003 生成）、**Vicuna**（125k，ShareGPT 对话）、**LLaMA-GPT-4**（用 GPT-4 重写 Alpaca）。Evol-Instruct 更进一步，让 LLM 把简单指令**迭代改写成更复杂的版本**，WizardLM（250k 复杂指令）和 WizardCoder 都源于此。

### 对齐：从 RLHF 到 DPO

**InstructGPT** 确立了三段式对齐流水线：SFT（人工示范）→ 奖励模型（人工排序）→ PPO 强化学习。LLaMA-2-Chat 把奖励模型拆成“有用性”和“安全性”两个，并先用 rejection sampling 再用 PPO。

值得一提的是，PPO 那套要同时维护奖励、价值、策略、参考四个模型，又吃显存又不稳定，工程门槛极高。所以 2023 年后一批工作选择绕开 RL：**DPO** 直接在人类偏好的回答上最大化“优选 vs 差选”的似然；RAFT 在奖励模型排序后的回答上做 SFT；CoH（chain-of-hindsight）干脆用自然语言反馈代替标量奖励。这些简化方案性能持平甚至超过 PPO，是单卡玩家也能玩转的对齐路线。

对齐数据也有捷径：Constitutional AI 用 AI 反馈替代人类反馈（RLAIF）；Self-Align 先用 ICL 让模型自己生成“有用且道德”的回答，再用这批数据微调自己。同时不能忽视**红队测试**——故意诱导模型输出有害内容，把失败案例收集回来做安全微调。

另外两个实用技巧：

- **持续预训练防遗忘**：每轮迭代把微调数据与少量随机采样的预训练数据拼接，小数据微调也不丢原有能力；
- **样本效率**：25% 的下游数据即可达到 SOTA；LIMA 只用 **1000 条** 精心构造的样本微调 65B 模型，效果比肩 GPT-4——数据质量远比数量重要。

## 扩展上下文窗口

训练时长上下文太贵，而用户想要长文档、多示例 ICL。三条技术路线：

1. **位置插值**：不向外推，而是在窗口内插值——只需 1000 步微调即可扩窗且不损原性能，YaRN 的 NTK-aware 插值、Giraffe 的幂缩放是代表；
2. **高效注意力**：LongT5 的 TGlobal（局部+全局均值 token）、COLT5 的轻重双分支（重要 token 才进重分支）、LongNet 的膨胀注意力（把序列扩到 10 亿 token）、LongLoRA 的移位稀疏注意力微调；
3. **免训练外推**：LM-Infinite 用 $\Lambda$ 形注意力限制在原始窗口内，PCW 把长输入切块复用同一位置编码。

## 增强 LLM：外挂大脑与工具

LLM 知识会过时、会幻觉，于是给它接上外部记忆。

### 检索增强（RAG）

RAG 由检索器 + 生成器两部分构成。最惊人的数字来自 RETRO：11B 的检索增强模型打平 540B 的 PaLM，7.5B 打平 280B 的 Gopher——**检索让小模型拥有了大模型的知识量**。

![RAG](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/A-Comprehensive-Overview-of-Large-Language-Models/RAG.png)

> 图解：RAG 流水线——检索器从外部库中找出与输入相似的上下文，经简单拼接或 Fusion-in-Decoder（FiD）编码后交给 LLM 生成；复杂任务中检索与生成交替进行多轮。

路线分三档：零样本 RAG（冻结模型+BM25/BERT 检索）即有明显增益；**预训练阶段就带检索**的 RETRO 收益最大，且事后才用 RAG 微调的模型拿不到这个收益——检索必须“从娃娃抓起”；联合训练检索器与 LLM（Atlas、REALM）则能误差回传、两头受益。FLARE 这类主动检索更进一步：生成时一旦发现低置信 token，立刻检索文档纠正再继续写。

### 工具增强

RAG 给模型“知识”，工具增强给模型“手脚”。ART 用任务库里的推理示范教会模型调工具；只给工具文档（不给示范）也足以让 LLM 学会调用；ToolkenGPT 把工具变成特殊 token，模型生成到工具 token 就暂停、执行、再续写。训练路线里 Gorilla 用 GPT-4 + API 文档自造数据微调 LLaMA，ToolLLM 从 RapidAPI 收集 1.6 万个 API 造指令数据，并用 DFSDT（深度优先决策树）生成高质量规划轨迹。多模态场景下，HuggingGPT、Chameleon 让 LLM 当调度器，按“规划 → 选工具 → 执行 → 检查 → 生成”的循环串起视觉、语音等各种专家模型。

![Tool Augmented LLM](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/A-Comprehensive-Overview-of-Large-Language-Models/TALLM.png)

> 图解：工具增强 LLM 的通用框架——模型产出计划后，按需循环调用检索器、工具执行、读写记忆、环境反馈等模块，直到任务完成。

## LLM 驱动的智能体

当 LLM 被放进“感知-决策-行动”闭环，它就变成了智能体的大脑。核心模块有四个：

- **规划与推理**：CoT、ToT（可回溯的多路径搜索）、Self-Consistency（多数投票）是标配 prompting 技术；RAP 把 LLM 改造成世界模型来推演未来；
- **反馈闭环**：ReAct/Inner Monologue 式的方法把执行结果反馈给模型重规划，纠正开环“一错到底”的问题；
- **记忆**：Reflexion 维护情景记忆，用历史失败作为未来决策的“反思”；
- **多智能体**：MetaGPT 让多个 LLM 扮演产品经理、工程师等角色协作。

在物理世界，**SayCan** 解决了“会说不会做”的问题：LLM（Say）负责出高层计划，可学习的功能函数（Can）评估每步在物理世界是否可行；PaLM-E 直接把传感器输入当 token 喂给多模态模型，端到端解决具身任务。LLM 在机器人操作与导航上的应用也在快速铺开。

## 高效 LLM：把成本打下来

### 参数高效微调（PEFT）

全量微调 175B 模型太贵，PEFT 只动极少参数。论文给出的经验法则是：低资源场景 PEFT 更好，中资源打平，高资源不如全量微调。

![PEFT](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/A-Comprehensive-Overview-of-Large-Language-Models/peft.png)

> 图解：PEFT 几大范式——Adapter Tuning 在 Transformer 块内插入“降维-非线性-升维”小模块（可串可并，LoRA 本质是把增量约束为低秩矩阵）；Prompt/Prefix Tuning 只训练拼接在输入或各层前的连续向量；BitFit 极端到只训练 bias 项。

几个代表性数字：Prompt Tuning 只训练 0.001%-3% 的额外参数；LoRA 学低秩增量矩阵，推理时直接融合回原权重、零延迟开销；BitFit 在小中型数据上只调 bias 就能接近全量微调。

### 量化与剪枝

部署 175B 的 FP16 模型至少要 5 块 80G A100、350GB 显存。量化的难点在于大模型存在幅值巨大的 outlier 特征。SmoothQuant 的做法很巧妙：把激活值“抹平”、把量化难度迁移到权重上（给权重乘平滑因子的倒数），实现 INT8 推理；OPTQ 逐层量化并更新权重补偿误差。QLoRA 则把两者结合——在 4-bit 量化底座上用 LoRA 微调，普通显卡也能微调大模型。

剪枝方面，Wanda 按“权重 × 输入范数”的重要性分数剪枝，无需微调；LLM-Pruner 做结构化剪枝，识别前向传播中互相激活的隐藏单元组，剪掉不重要的组再用 LoRA 恢复性能。

## 多模态 LLM

三条构建路线：

1. **预训练**：Flamingo 用门控交叉注意力融合冻结的视觉编码器与 LLM；BLIP-2 两阶段预训练 Q-Former 对齐图文；MiniGPT-4 冻结 ViT+Q-Former+Vicuna，只训一个线性投影层；
2. **指令微调**：难点在多模态指令数据的获取，解法有基准改造、自指令（self-instruction）、混合组装；LLaMA-Adapter 用轻量 adapter 连接模态；
3. **Prompting**：Multimodal-CoT 分两阶段“先推理再作答”，免去微调即可做多模态思维链。

在视觉推理应用中，LLM 可以当控制器、决策者或语义精炼器，例如 PointClip V2 用 LLM 生成 3D 专用 prompt 做三维识别。

## 数据集与评测

预训练语料的主流玩家：C4（806GB 清洗版 Common Crawl）、mC4（38.49TB、100+ 语言）、The Pile（825GB、22 个子集）、ROOTS（1.61TB、46 自然语言+13 编程语言）、MassiveText（10.5TB，99% 英文）、RedPajama（LLaMA 数据集的开源复刻）。指令数据从手工的 P3/SNI/Flan 发展到合成的 Self-Instruct/Alpaca/Vicuna 系列。

评测分两大类：

- **NLU**（自然语言理解）：MMLU（57 学科零样本/少样本）、SuperGLUE、WinoGrande、HellaSwag、BoolQ、RACE 等；
- **NLG**（自然语言生成）：LAMBADA、StoryCloze、翻译（WMT）、摘要等；
- 还有数学推理（GSM8K、MATH）、代码（HumanEval、MBPP）、真实性与安全（TruthfulQA、StereoSet、RealToxicityPrompts）等专项。

论文汇总的关键榜单数字值得记住：GPT-4 在 MMLU（86.4，5-shot）和 GSM8K（92.0，5-shot）领先；Gemini Ultra 在 MMLU（83.7）和 MATH（53.2）紧随；LLaMA-65B 在 SIQA、TruthfulQA 上登顶；PaLM-540B 在 LAMBADA（89.7）领先。一个有启发性的现象是：**TruthfulQA 榜首得分只有 57**，说明真实性至今是所有模型的短板。

## 挑战与未来方向

论文最后开了一张很长的“问题清单”，按重要性归纳如下：

- **幻觉**：分输入冲突、上下文冲突、事实冲突三类，是落地医疗、法律场景的最大拦路虎；
- **计算成本与能耗**：幂律收益递减，经济学不可持续；
- **安全与隐私**：jailbreak、prompt 注入、训练数据记忆泄露（对抗者可反推出隐私文本）；
- **偏见与公平性**：训练数据中的社会偏见会被模型继承放大；
- **灾难性遗忘与持续学习**：领域微调必然丢失通用能力，记忆 vs 泛化的平衡没有标准答案；
- **推理与规划的可靠性**：LLM 只基于似然生成文本，常识性规划对人类简单、对它超纲；
- **实时处理与硬件**：层数多、参数大，边缘设备上延迟难降，量化是弥合模型规模与硬件差距的希望；
- **可解释性与监管**：黑盒决策缺乏信任基础，审计机制（auditing）被视为有前景的治理手段。

## 总结

- **架构层面**：pre-norm、RoPE/ALiBi、并联 Attention+FFN（提速 15%）、Multi-Query/Grouped-Query Attention、SwiGLU 是经过多个模型验证的“标准件”；MoE 用稀疏激活换取大容量，GLaM 以 1/3 能耗追平 GPT-3；
- **训练层面**：Chinchilla 定律（模型与数据 1:1 缩放）取代“唯参数论”；loss spike 的标准处理是回滚 checkpoint + 跳批 + 重洗数据；DeepSeek 给出 batch size 与学习率的显式公式；
- **微调层面**：指令微调成本只占预训练算力的 0.2%，收益巨大；Self-Instruct 开启合成数据时代；DPO 类方法让对齐摆脱 PPO 的繁重基建；LIMA 证明 1000 条高质量数据足矣；
- **能力扩展层面**：RAG 让小模型拥有大模型的知识（11B 打平 540B）；位置插值 1000 步即可扩窗；MLA 压缩 KV cache 把推理吞吐提升 5.76 倍；
- **评测层面**：GPT-4 领跑综合与数学榜单，但 TruthfulQA 榜首仅 57 分，真实性是共同短板；监督微调模型在特定任务上仍明显强于通用模型。

这篇综述最宝贵的不是某个结论，而是把 40 多个模型的“设计改动 → 收益证据”整理成了可查询的档案。展望来看，随着 MoE、MLA、合成数据对齐等技术成熟，未来的竞争焦点正从“堆规模”转向“单位算力的智能密度”——谁能用更少的 FLOPs 换来更多的能力，谁就能笑到最后。

> 本文参考自 [A Comprehensive Overview of Large Language Models](https://arxiv.org/abs/2307.06435)