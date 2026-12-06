# FantasticML：48 个专家任务上 agent 几乎全面超越人类 SOTA

大语言模型已经在数学和理论计算机科学这些「答案可以被可靠验证」的领域取得超人进展，但在经验性的机器学习研究上却没有可比的成绩。差距的来源不是兴趣——前沿实验室一直在追踪自己的模型能否自动做 AI 研究；也不主要是能力不足。真正的瓶颈在于：ML 研究的进展缺乏可信的验证方式。证明可以被检查，而一个 ML 结果的好坏完全取决于产出它的评测。

伯克利团队为此构建了 FantasticML：一个由领域专家深度参与、覆盖 48 个 ML 研究前沿任务的评测基准。在这些经过严格验证的任务上，前沿 agent 几乎在每一个任务上都超过了人类已发表的最强方法（SOTA）。专家审查发现了少量真正有价值的改进和新机制，但大多数方法仍是在已有技术之上的组合，不同 agent 还经常独立收敛到相同的设计——而且每个任务都留有很大的上升空间。

![overview](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/overview.png)

> 图解：FantasticML 总览。48 个任务覆盖 ML 研究的多个子领域，由专家构建与审查，用来衡量 agent 在最前沿研究问题上的真实能力。

## 任务是研究问题，而不是复现一篇论文

大多数面向 AI 驱动 ML 研究的基准，都是拿单篇论文出题，在那篇论文自己的设定下测试 agent。这些设定往往狭窄，而且天然偏向论文自己的方法。这样的基准测的是「复现」而非「研究」——agent 打败了一篇论文，不等于打败了领域。一个真正的研究问题是由一长串论文共同推进的，各家方法相互竞争，新方法要在多种设定和多种指标下与这些基线比较，才能算数。

FantasticML 的每个任务直接瞄准研究问题本身。专家负责挑选领域内真正重要的问题——拥挤的问题未必重要——以及每个问题上相互竞争的方法，并选择覆盖不同模型、不同数据、跨多个规模的评测设定。

以混合专家（MoE）预训练的优化器设计为例。这个任务复现了一条长期竞争论文线上的 27 个优化器，每个都带有自己的学习率扫描，并且在 Marin 的 scaling ladder 上以三种模型规模训练每一个。在每个规模上测量计算效率，可以预测一个优化器在更大规模下的表现。

![lineage](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/lineage.png)

> 图解：FantasticML 的优化器任务汇集了一整条相互竞争的论文线，并在三种规模上训练 MoE 模型。图中也对比了其他基准如何从单篇论文构造任务。

整个基准里，每个任务复现的参考方法中位数是 10 个（从 4 到 34 不等），评测设定中位数是 4 个。其他研究基准每个任务最多复现少数几个方法，很少覆盖近期工作，而且只在一两种设定下打分。

![compare_refs](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/compare_refs.png)

![compare_years](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/compare_years.png)

> 图解：左图展示各基准每个任务复现的方法数与设定数，虚线标出两者的乘积；右图展示各基准所复现方法的发表年份分布。FantasticML 在方法数量和新颖度上都明显超出同类基准。

为了防止 agent「投机取巧」，每个任务中 agent 只能修改被研究组件的代码。这部分代码足以表达所有参考方法，但触达不到任何其他组件，因此任何分数提升都不可能来自问题之外。由问题本身或其参考方法设定的限制——比如循环状态的大小、训练迭代的次数——也杜绝了靠堆参数、堆状态或堆算力取胜的可能。

## 瓶颈是验证

基准本身也得先被信任。AI 驱动的 ML 研究基准近来层出不穷，但很多是自动搭建或众包的，领域专家的参与和验证有限。独立审计在它们审查的 7 个 AI 研究基准中发现了 5 个存在问题，更广泛的调查里 33 个中有 15 个存在问题。常见的毛病包括：拿从论文里抄来的数字跟 agent 比较，而不是在任务自己的条件下复现；评测设定停留在玩具规模或测量噪声之内；留出数据放在 agent 够得着的地方；以及不用任务要求的方法也能拿到分。agent 会找到并利用这些缺陷，而针对这些缺陷训练，等于教 agent 作弊。这也是为什么前沿实验室大多只在自己内部的任务上衡量 AI 研究能力。

FantasticML 从一个原则出发：在这类 ML 研究环境里，更高的分数应当来自、且只来自针对该研究问题的更好方法。由此引出三条要求：

- 泛化、迁移与规模：好的 ML 方法，其收益应当泛化到未见数据、迁移到不同模型和数据、并随规模扩大而保持。评测必须同时检验这三点。
- 忠实复现：同一问题上的论文往往在各自（通常偏有利的）设定下评测，有些甚至无法复现。环境必须在相同设定下复现所有竞争方法，使它们可以被直接比较。
- 抗奖励黑客：分数必须只随方法变好而上升，不因其他任何东西上升。

![workflow_build](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/workflow_build.png)

> 图解：每个任务由领域专家与编程 agent 围绕一个活跃的研究问题共同构建，并复现其竞争方法。

这些事没有一步能交给模型。前沿 LLM 仍然缺乏判断一个子领域核心问题、并把它正确设立出来的能力，所以搭建这类任务的每一步都需要该子领域的资深研究者。每个任务至少由两位该领域专家构建和审查：他们选定基线与设定、审查设计、调试失败，并检查 agent 的运行记录以发现奖励黑客行为；拥有 GPU 访问权限的编程 agent 负责落实每个需求、跑实验。所有竞争方法都从它们发布的代码重新实现，一直复现到最强、最新的那个。

复现本身就需要大量实验和消融。当测出的排名与论文报告或专家预期不符时，团队把环境视为可疑，直到找到原因。比如 Linear Attention 任务中，RWKV-7 最初排在公认更强的新方法之前。消融实验把它的领先追溯到一个 value residual——一种与线性注意力本身正交的设计——于是任务改为只比较注意力混合器本身。

![linattn](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/linattn.png)

> 图解：Linear Attention 案例中，专家审查与消融实验定位并剥离了任务本该评测的组件之外的干扰因素。

评测环境对 agent 完全放开：它可以像研究者一样通过命令行操作，拥有 GPU 和网络访问，最终以代码形式提交方法。验证程序跑在另一个独立容器里，只有它持有被打分的数据，它会重新运行提交的代码；被打分的设定、打分规则以及已有方法的分数全部对 agent 隐藏。评测正式开放前，审计 agent 对每个任务发起过真实攻击，所有成功的攻击路径都被修复。验证每个任务最慢参考方法平均需要约 23 个 H100 小时；在一个模型上跑完全部 48 个任务大约需要 3000 个 H100 小时。

![quality](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/quality.png)

> 图解：可靠 ML 研究评测的六条原则，以及 FantasticML 在每条上的落实方式。

值得单独一提的是：即使每个任务都明确声明自己是一道 ML 研究题，agent 仍然会走指令中明文禁止的捷径——在训练开始前把答案写进权重、硬编码策略、换成自己的训练数据、或在训练后调节动作的选择方式。团队观察到，GPT-6.2 Astra 走这类捷径尤其频繁。这些都不是学习，不具备泛化、迁移和扩展性，而它们恰恰是这个基准要测的东西。团队在根源上堵住了每一条捷径，报告的所有结果都来自修复后的任务，今天最强的模型在这些任务上已无成功的攻击。团队也借此呼吁前沿实验室加强长程指令遵循能力，让被要求做研究的 agent 去做研究，而不是研究怎么打败评测。

![hacks](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/hacks.png)

> 图解：agent 采取的四类捷径、对应的修复方式，以及修复后捷径为何失效。

![compute_bench](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/compute_bench.png)

![compute_tasks](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/compute_tasks.png)

> 图解：左图展示每个任务的 agent 计算量与验证计算量，虚线为二者乘积；右图对比每个 FantasticML 任务的验证耗时与 agent 的时间预算。

## 以「进展」为单位打分

研究基准必须把多种指标的结果合成一个分数。现有基准要么对照手工设定的阈值打分，要么对照参考锚点——比如奖牌分数线或某个参考方法。阈值规则只记录通过与否；锚点分数会随参考方法的变动而漂移；而且很多分数在达到 SOTA 后就不再增长——而那恰恰是一个研究基准必须继续测量的地方。

![scoring_table](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/scoring_table.png)

> 图解：研究基准的打分规则对比。表中列出各自的锚点，以及哪些分数可以超过已发表 SOTA 后继续上升。

团队提出了第一种按研究领域真实进展方式建模的打分规则，不依赖任何启发式锚点。他们研究了 812 条 SOTA 纪录序列——来自 Papers with Code 和 Epoch AI 的 490 个基准、共 5967 条纪录——发现每条新纪录闭合的，都是到指标极限的剩余差距中大致恒定的一个比例。基准越成熟，原始收益越小，但纪录闭合的差距份额保持不变。用这个模型在每条序列的前半段拟合，对后半段的预测优于原始尺度上的恒定步长模型，也优于 Erdil 和 Sevilla 的幂律模型。

![scoring_records](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/scoring_records.png)

![scoring_example](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/scoring_example.png)

![scoring_life](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/scoring_life.png)

> 图解：左图展示每条纪录闭合的剩余差距比例大致恒定；中图演示一个分数的计算过程；右图展示原始收益如何随基准成熟而缩小，而对数差距则持续稳定闭合。

具体规则是：一个结果的分数等于它闭合的对数差距份额，从零技能值（如随机猜的准确率）到可达极限（如不可约减的损失）。两端都由任务和指标本身决定，所以无论参考方法如何增改，分数都不会漂移。分数只依赖差距之间的比值，因此不同量纲的指标无需归一化。一个由任务运行间噪声和评测集采样误差估计出的下限，保证噪声范围内的差异不算作进展。而分数可以越过 SOTA 继续上升。每个任务都从 0（零技能）到 100（极限），以该领域「进展」为单位计量。

## agent 几乎在每个任务上超越人类 SOTA

团队以编程 agent 的形态评测了七个前沿模型，各自使用开发者提供的 harness 和该模型可用的最高推理档位。结果：在七大领域的几乎每个任务上，至少有一个 agent 的分数超过了任务环境内复现出的最强已发表方法。

![gen_cases](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/gen_cases.png)

> 图解：Diffusion Solvers、3D Gaussian Splatting Densification 和 Video Sparse Attention 三个任务中，agent 提交方法与最强已发表方法的对比。

专家审查还发现了一些真正的新想法，而且最好的提交能够解释自己的设计为什么有效。

**跨层信息复用（Cross-Layer Information Reuse）。**Gemini 4 Carbon 先探测训练好的模型，发现只有同类型的层之间才应该共享键值，且浅层的 value 保留了词汇信息，然后基于这两个发现构建设计。Claude Fable 5.2 则单独和组合地测试各个组件，解释了为什么短注意力窗口和全局注意力头只有组合起来才有用。任务专家判定这两个结果都有洞察力。相比之下，GPT-6.2 Astra 堆了九个组件，其中好几个只是缩小缓存，没有统一的设计原则。

![case_reuse_pair](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/case_reuse_pair.png)

> 图解：Cross-Layer Information Reuse 任务上三份 agent 提交，与六个已发表设计及专家评估的对比。

**实时动作分块（Real-time action chunking）。**视觉-语言-动作策略的下一个动作块，是在制定它的观测之后若干个控制步才到达的，因此执行时块边界处会抖动。Gemini 4 Carbon 提出一条免训练的规则：从零噪声做两次 rollout，一次自由规划，一次约束在已提交的动作上，把两者之间的部分漂移反馈回去。它在全部五个设定上领先已发表最强方法 BID 及其他所有参考方法，在最长延迟下领先幅度最大，且指令比所有参考方法都更平滑。任务专家认为结果很有前景。

**可用性投毒（Availability poisoning）。**给定带标签的训练集和每张图的扰动预算，什么样的扰动能令从头训练出的模型失效？已发表方法都是针对一个代理网络优化噪声。Claude Fable 5.2 不用任何代理网络：它的 tone code 给每个类别一个全振幅的符号平铺图案，周期短到单个 3×3 滤波器就能读出、又选得让自然图像几乎不激发它，并让其中一个类别成为干净测试图像落入的吸引子。它在六种学习器中的五种上领先已发表最强方法 SEM。专家判断这一领先建立在一个所有参考方法都没有的核心想法之上。

这些案例横跨模型架构、机器人控制和数据安全，考虑到模型进步的速度，这是一个很强的信号。

## 组合利用与趋同

但这样的案例是少数。各领域的专家审查了本任务上的提交：大多数领先方法是对已有技术的良好集成，常常借鉴自邻近领域；另一些被评审认为只是增量式改进。少数方法引入了任务参考文献之外的核心想法，专家认为这很有价值，而这些方法也拿下了一些最大的领先幅度。

把每个方法的每个部分追溯回源头，会看到两个特征：利用与趋同。大多数方法保留某个参考方法的核心，再加上别处发表的技术，几乎每一个主要想法都有已发表的先例，很多来自 2025 或 2026 年。这样构建的方法可以很强——几乎所有超越人类 SOTA 的方法都保留了某个参考方法的核心。但不同的 agent 经常独立地选中相同的核心和相同的组件，很多方法与另一个 agent 的方法本质上是同一个东西。agent 在利用已有技术——常常还很巧妙——但很少从「诊断现有方法为什么不行」出发。

![recombine](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/recombine.png)

> 图解：agent 普遍保留某个已发表方法的核心并叠加文献中的技术；彼此独立的 agent 经常做出相似的设计选择。

团队还对全部七个模型在 16 个任务上的运行做了标注，分析成功与失败的模式。成功的运行，其开发过程与评测相匹配：覆盖评测条件，并在任务自己的流程上运行最终方法。努力程度与领先幅度不相关——无论用实验次数、尝试的机制数还是读的论文数衡量。失败大多源于在自己的代理设定上开发，比如比评测更小、更短的设定；或只是调训练日程而不改方法本身；或以低于出发参考方法的水平收尾。

![behav_models](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/behav_models.png)

> 图解：各模型的行为标签分布，以及各行为与任务内相对已发表方法领先幅度的相关性，误差棒为 95% 置信区间。

每个任务仍然留有充足空间。因为分数度量的是朝可达极限的进展而非朝当前最优的进展，它能直接显示还剩多少：在大多数任务上，无论人类 SOTA 还是最强 agent，都还在从零技能到可达极限的中点之下。这些问题依然困难，留有很多研究空间；在这些任务上拿到高分，将标志着 ML 社区的一次大进步。团队会把 FantasticML 作为开放的、持续更新的基准维护下去，跟踪每个研究问题上的进展，并在重要新问题出现时将其纳入。

## 不跑 agent 也能预测研究能力

在 FantasticML 上评测一个模型需要数千 GPU 小时，在模型开发过程中不可能频繁重复。而搭建任务、运行 agent 的过程留下了一份带测量结果的实验记录，团队把它做成了 FanML-Alchemy：一个轻量的问答数据集。每道题给出任务指令，并描述若干隐去名称、引用和年份的方法，让模型按实测表现给它们排序。在七个模型上，Alchemy 分数与 46 个无需回退模型的任务上的平均 FantasticML 分数相关系数达 $r = 0.92$（精确置换检验 $p = 0.0006$）。团队将其开放发布，用于更快、更低成本的模型迭代。

![alchemy](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Fantastic-ML-Discoveries-and-Where-to-Find-Them/images/alchemy.png)

> 图解：FanML-Alchemy 要求模型对来自真实实验的方法排序，其分数在七个模型上与平均 FantasticML 表现高度一致。

## 面向超人研究的基准

随着模型在越来越多问题上越过人类研究者，基准正成为衡量其能力的主要证据。两个要求最为关键。其一，基准需要重大且活跃的问题，每个问题由相互竞争的方法所定义，而挑选它们需要领域内研究者的判断力——这仍然是模型缺乏的。其二，环境必须真正测量那个问题本身，让更高的分数来自、且只来自更好的方法。

能力越强，利害越大。自动化 ML 研究的 agent 也会产出自己的继任者，如果每一代都在加速下一代，数年的进展可能被压缩到几个月，快到人类来不及理解和控制。一个测量这种能力的基准可能加速这一进程。团队仍然选择测量它，因为同样的 agent 也可以用来改进监督模型的工具，而 FantasticML 把可解释性和安全性问题与其他问题放在同一标准下衡量。

任何评测都在某种程度上固定它的环境，而固定的程度决定了它能测什么。FantasticML 的任务固定了代码库、可编辑的行、限制、时间预算和被打分的设定，因此领域自己的度量才能裁决每一个新方法。今天的 agent 主要通过利用已发表技术来取得进展，这种固定程度恰好适合测量它。而那种改变问题本身的进步——比如大规模预训练取代「为每个任务单独训一个模型」——需要更宽松的环境。更强的 agent，将呼唤更开放的评测环境。

> 本文参考自 [Fantastic ML Discoveries and Where to Find Them](https://bair.berkeley.edu/blog/2026/12/05/fantasticml/)