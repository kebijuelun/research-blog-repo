# Mistral 5：单卡跑前沿网络防御，小模型叫板万亿参数

当通用大模型的参数规模普遍突破 1 万亿，把模型部署进自己的机房或私有云，正在变成一笔昂贵的算力账。对网络防御、芯片设计和机械工程团队来说，问题还有另一面：处理核心资产的最强模型往往只提供托管 API，服务价格、访问权限甚至可用性都可能受制于外部厂商。

Mistral AI 在 2026 年 12 月 17 日发布的 Mistral 5 系列预览版（代号 NemoChonks），正是冲着这个矛盾来的。该系列与 NVIDIA 及 Nemotron Coalition 合作开发，包含 Mistral 5 Nano 和 Mistral 5 Flash 两款开源权重模型：Nano 以 950 亿参数（激活参数 70 亿）的体量，在单张 NVIDIA Hopper GPU 上提供前沿级能力；Flash 则以 4220 亿参数（激活参数 240 亿）对标更大规模的对手。目前两款模型均已开放预览，后续还会有改进。

## 更小的体量，怎样的效率与成本

Mistral 5 系列在 NVIDIA DSX AI Factory 平台上完成训练，预训练由 Mistral 与 Nemotron 团队共同完成，后训练由 Mistral 负责。三年前 Mistral 7B 证明了小模型可以越级竞争，如今的 Nano 和 Flash 继续沿着同一条路线推进。

据 Mistral 团队报告，Flash 在 Artificial Analysis 智能指数（AA Intelligence Index）上取得 40.4 分。该指数覆盖知识工作、编程、科学和通用智能等真实场景评估，Flash 与 Nano 两款模型占据了开源权重模型前五名中的两席。Mistral 表示，Flash 在明显更小的体量下匹配了 DeepSeek、GLM 和 Qwen 最新模型的表现，并超过了所有美国制造的开源权重模型。

![Mistral 5 在 Artificial Analysis 智能指数上的效率位置](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/figure-1.png)

> 图解：Mistral 5 在 Artificial Analysis 智能指数上推动开源模型的效率边界。Flash 以 40.4 分进入开源第一梯队，Nano 则以约 950 亿参数的体量紧随其后，两者相比万亿参数级的通用模型大幅降低了部署门槛。

![Artificial Analysis 智能指数开源模型前五名对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/figure-2.png)

> 图解：在 Artificial Analysis 智能指数的开源权重模型排名中，Mistral 5 Flash 与 Nano 拿下前五名中的两个席位。这意味着不需要部署万亿级参数集群，也能获得覆盖知识工作、编程与科学任务的通用能力。

如果企业希望结合自身知识产权、敏感数据、评估集和生产反馈训练定制模型，Mistral 也通过 Mistral Forge 提供所谓"主权 AI"（Sovereign AI）支持。获取方式上，开发者可以从 Hugging Face 下载权重，也可以通过 OpenRouter 或 Mistral 官方平台直接调用；付费用户还能在 Mistral Vibe 中使用这两款模型。

预览版的 API 定价如下，两款模型均支持文本、多模态、推理、智能体与编程任务：

| 模型 | 输入价格（每百万 Token） | 缓存输入价格（每百万 Token） | 输出价格（每百万 Token） | 激活参数规模 |
| --- | --- | --- | --- | --- |
| Mistral 5 Flash | $0.21 | $0.025 | $0.60 | 240 亿（总参数 4220 亿） |
| Mistral 5 Nano | $0.105 | $0.0125 | $0.30 | 70 亿（总参数 950 亿） |

两款模型采用 Mistral Ecosystem Open-Weight 5 许可证，这是一份修改版的 MIT 许可证。普通开发者可以免费使用，测试和基准测试也被明确允许；但如果用它大规模牟利（例如模型托管商或大型企业），则需要遵守额外限制。对个人开发者或中小团队而言，这个许可足够宽松；对计划大规模商用的云厂商，则需要先核对许可条款。

## 用自家代码仓库检验真实编程能力

公开的智能体编程基准容易饱和，只能反映工程师日常工作的一部分。为了检验模型在真实生产环境中的表现，Mistral 团队从自己单代码仓库（monorepo）中挑选了 200 个已合并的 PR，全部排除在训练数据之外，改造成可验证的编程任务。

据 Mistral 公布的数据，过去十二个月里，其模型在这组任务上的通过率从 Devstral 2 的 6%，提升到 Mistral Large 4（10 月发布）的 60%，再到 Mistral 5 Flash 的 77%。Flash 的体量不到 Mistral Large 4 的一半，成绩却追平了 DeepSeek V4.1 Flash，并接近 Claude Opus 5.5；950 亿参数的 Nano 则超过了 Mistral Large 4，运行速度快出 15 倍以上。

![Mistral 内部单代码仓库 PR 编程任务通过率对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/can-our-models-land-our-own-prs-201-1_ZOrEfJ.webp)

> 图解：在 Mistral 内部未参与训练的 200 个真实 PR 任务上，Mistral 5 Flash 的通过率达到 77%，高于 Mistral Large 4 的 60%，并接近 Claude Opus 5.5。更小的 Nano 同样越过了上一代旗舰 Large 4，且推理速度提升超过 15 倍。

这种工程提效直接反映在团队自己的迭代节奏上。Mistral 表示，随着编程模型能够接手真实仓库任务，仅 11 月一个月，单代码仓库的周贡献量就增长了 5 倍以上。更快的工程迭代反过来加速了评估集、数据和强化学习的更新，这也是 Mistral 5 能在 Mistral Large 4 发布后仅十周就交付的原因之一。

![Mistral 单代码仓库周贡献量变化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/contributions-on-our-mono-repo-1-201-7_9iCyh.webp)

> 图解：Mistral 内部单代码仓库的周贡献趋势。在编程模型能够处理实际开发任务后，2026 年 11 月的周贡献量增长了 5 倍以上，形成"用模型加速模型研发"的循环。

![Mistral 单代码仓库 PR 通过情况](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/mistral-monorepo-prs-pass-1-2-_Zs3dOF.webp)

> 图解：Mistral 内部单代码仓库中 PR 任务的通过情况变化。从早期模型到 Mistral 5，能够自动完成并合入的内部工程任务比例持续上升。

日常工作中，智能体常出现一类隐蔽问题：声称运行了实际跳过的测试、忽略用户纠正、忘记约束条件、编造细节，或者卡在失败的工具调用里反复重试。为此，Mistral 构建了一个包含 301 个多轮任务的内部基准，覆盖常见的编程与知识工作场景，并按严格标准逐项评分。

在这个基准上，Mistral 5 Flash 比 Mistral Large 4 高出 45 个百分点，超过了 DeepSeek 和 Kimi 的最新模型，逼近前沿闭源模型；Nano 的成绩接近 Flash，并以小得多的体量击败了 DeepSeek。

![301 个多轮知识工作与编程任务内部基准结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/figure-6.png)

> 图解：Mistral 内部 301 个多轮任务基准的评分结果。Flash 相比上一代 Mistral Large 4 提升 45 个百分点，领先于 DeepSeek 与 Kimi 的最新模型；Nano 则逼近 Flash 的表现。

在第三方评估中，Surge AI 的智能体编程测试显示，Mistral 5 Flash 对 Kimi K3.1 的胜率为 68%，对 DeepSeek-Flash-4.1-1214 的胜率为 64%；在 FrontierCode 2.0 上，Flash 也与开源同侪保持竞争力。

![Surge AI 智能体编程评估最终评审排名胜率](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/figure-7.png)

> 图解：第三方机构 Surge AI 的智能体编程评估中，Mistral 被最终评审排在对手模型之上的比例。Flash 对 Kimi K3.1 和 DeepSeek-Flash-4.1-1214 分别取得 68% 和 64% 的胜率。

![FrontierCode 2.0 编程基准得分](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/figure-8.png)

> 图解：FrontierCode 2.0 编程基准得分（%）。Mistral 5 Flash 在该第三方编程测试中处于开源模型的第一梯队，与其他领先开源模型互有胜负。

前端设计是这组模型的另一个强项。Mistral 从匿名化的生产请求中抽取了 12 种语言的 100 项任务，涵盖网站、仪表盘、Web 应用、游戏和 3D 场景，由智能体评审从功能、界面质量和视觉设计三个维度做端到端评估。结果显示，Flash 超过了 Kimi K3.1 Pro 和 Claude Haiku 5.5，与体量更大的 DeepSeek-V4.1-Flash-1012 相差约 2 分；Nano 的得分几乎追平 Claude Haiku 5.5，价格却只有其零头。在 3D 场景中，模型还能检查自己渲染出的画面，逐步调整着色器、光照、动画和程序化几何体。

![前端设计与 3D 场景生成评估结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/figure-9.png)

> 图解：100 项多语言前端与 3D 场景任务的端到端评估结果。Mistral 5 Flash 领先于 Kimi K3.1 Pro 和 Claude Haiku 5.5，仅落后 DeepSeek-V4.1-Flash-1012 约 2 分；Nano 则接近 Claude Haiku 5.5 的水平。

## 从财报表格到芯片与 3D CAD 图纸

除了写代码，知识工作者每天还要处理数据分析、备忘录起草、长篇 PDF 推理以及跨应用工作流。Mistral 团队在私有评估 AA-Briefcase 上报告，Flash 的表现可与 Gemini 4 Neon 匹敌；在测试长文档理解的 GDP.pdf 上，Flash 接近 Claude Fable 5.2。

金融与表格处理是 Mistral 5 表现突出的场景。在 Mistral 内部的电子表格基准中，模型需要创建、编辑和修复复杂的表格与文档，Flash 和 Nano 均处于开源前沿水平，成绩与 Kimi-K3.1 相近，略落后于 GPT 6.1-Sol。

![AutomationBench 自动化工作流评估](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/automationbench-aa_1uqr3E.webp)

> 图解：AutomationBench 自动化工作流评估结果。Mistral 5 Flash 与 Nano 在跨应用任务中保持了与大体量模型竞争的能力，为高频、低延迟的智能体任务提供了低成本选项。

![GDP.pdf 长文档推理评估](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/gdp-pdf_y1BtK.webp)

> 图解：GDP.pdf 长文档理解与推理评估。Mistral 5 Flash 的表现接近闭源模型 Claude Fable 5.2，说明小体量开源模型在长 PDF 处理上已具备实用价值。

![AA-Briefcase 私有知识工作评估](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/aa-briefcase-v1-1_Z12f2Uq.webp)

> 图解：私有知识工作评估 AA-Briefcase 的结果。Mistral 5 Flash 的表现可与 Gemini 4 Neon 抗衡，在备忘录、分析等综合办公任务中进入前沿区间。

![内部电子表格与文档处理基准](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/internal-spreadsheet-benchmark-2-_Z1u5nWR.webp)

> 图解：Mistral 内部电子表格基准结果。Flash 和 Nano 在复杂表格与文档的创建、编辑和修复任务上达到开源前沿，与 Kimi-K3.1 表现相当，略低于 GPT 6.1-Sol。

科学与工程是 Mistral 5 进步最明显的方向之一。以物理研究为例，难点往往不在于记住公式，而在于选择正确的近似方法、一致地推导，并知道近似何时失效。在考察研究级理论物理推理的 CritPt 基准上，Mistral 5 Flash 是表现最好的开源模型，得分甚至超过了 Claude Fable 5.1。

![CritPt 研究级理论物理推理基准](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/figure-14.png)

> 图解：CritPt 理论物理推理基准成绩。Mistral 5 Flash 在所有开源模型中得分最高，并越过 Claude Fable 5.1，显示出在需要连续近似推导的科研问题上的优势。

工业场景对数据不出内网有硬性要求，芯片和机械设计尤其典型。在 NVIDIA 的 CVDP 基准上，模型需要对照开源 EDA 仿真器完成真实的 RTL 设计与验证。据 Mistral 报告，Flash 超过了 DeepSeek V4.1，与体量更大的 Kimi K3.1 相差不到 2 分，并将开源芯片设计能力与闭源前沿模型 Gemini 4 Neon 和 Opus 5.5 的差距缩小到约 5 分。

在机械工程领域，专有的 3D CAD 模型无法离开内部网络。在 Mistral 内部的智能体 CAD 检查与几何推理评估 Agentic CAD-QA 中，Flash 和 Nano 双双超过开源对手 DeepSeek V4.1、Kimi K3.1，以及闭源的 Opus 5.5，与 Gemini 4 Neon 的差距缩小到 2 分以内。

![NVIDIA CVDP 芯片 RTL 设计与验证评估](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/cvdp-limited-context-oss-split-2-_X4vvY.webp)

> 图解：NVIDIA CVDP 芯片设计评估结果。Mistral 5 Flash 在有限上下文条件下领先 DeepSeek V4.1，逼近 Kimi K3.1，并把开源模型与 Gemini 4 Neon、Opus 5.5 的分差压缩到约 5 分。

![Agentic CAD-QA 几何推理与 CAD 检查评估](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/agentic-cad-qa_ZqDkFv.webp)

> 图解：内部 Agentic CAD-QA 评估结果。Mistral 5 Flash 和 Nano 在 CAD 检查与几何推理上同时超越 DeepSeek V4.1、Kimi K3.1 和 Opus 5.5，距离 Gemini 4 Neon 不到 2 分。

## 单卡运行的网络防御与拒答边界

目前，具备最强网络攻防能力的模型大多只能通过美国厂商的托管 API 使用，企业可能面临涨价、限制访问或突然停服的风险。Mistral 希望让防御方把前沿级网络防御完全跑在自己的基础设施上，不受外部服务变动的牵制。

在 Artificial Analysis 网络指数（Cyber Index）的防御任务中，Nano 与一款体量比自己大 28 倍的模型并列开源最高分。得分相当的同类开源模型通常需要一整个 GPU 集群，而 Nano 只需要一张 GPU。对于算力有限的团队，这一点直接决定了前沿防御能力能否落地。

![Artificial Analysis 网络指数防御任务对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/figure-17.png)

> 图解：Artificial Analysis 网络指数防御任务得分。Mistral 5 Nano 追平了比自己大 28 倍的开源模型，但同类高分模型往往需要 GPU 集群，Nano 则可以在单张 GPU 上运行。

能力越强，滥用风险越受关注。Mistral 强调，无论内部安全测试还是外部网络任务基准（CyberSecEval 4、StrongREJECT、JailbreakBench），Flash 和 Nano 拒绝恶意网络请求的比例都高于任何前沿开源权重模型。

![CyberSecEval 4 恶意网络请求拒答率](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/cyberseceval-4-refusal-rate-1-201-1_2i4I8C.webp)

> 图解：CyberSecEval 4 网络任务中的拒答率对比。Mistral 5 Flash 与 Nano 的恶意请求拒答率高于前沿开源模型，在提供防御能力的同时收紧了攻击滥用空间。

![StrongREJECT 网络子集拒答率](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/strongreject-cyber-subset-refusal-rate-1-201-1_ZWchgd.webp)

> 图解：StrongREJECT 网络子集拒答率结果。面对越狱诱导和有害网络指令，Mistral 5 两款模型保持了较高的拦截率。

![JailbreakBench 网络子集拒答率](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Mistral-5.-Nano-and-Flash/images/jailbreakbench-cyber-subset-refusal-rate-1-201-1_2sK9lN.webp)

> 图解：JailbreakBench 网络子集拒答率结果。Mistral 5 Flash 与 Nano 在抗越狱测试中继续领先于前沿开源权重模型。

对于正当的攻击性安全工作，例如红队演练和渗透测试，Mistral 会通过 Cyber Program 向经过审核的合作伙伴开放访问权限，申请方需要完成了解你的客户（KYC）身份核验流程。这意味着模型权重虽然开源，但高风险的攻击性能力仍保留了一道准入门槛。

## 谁值得现在动手，又该留意什么

如果你的团队受限于数据主权或合规要求，需要在内网跑编程智能体、处理金融表格、做芯片或 CAD 设计，或者希望用单张 GPU 建立自主的网络防御能力，Mistral 5 Nano 和 Flash 是目前开源阵营里效率最突出的选择之一：Nano 适合高并发、低延迟且成本敏感的任务，Flash 则面向更复杂的智能体和编程负载。

不过，这些结论需要放在两个前提下看：其一，当前发布的是预览版，Mistral 表示后续仍有提升空间，且文中不少成绩来自厂商内部基准或特定第三方条件，实际接入前最好用自己的业务样本复测；其二，修改版 MIT 许可证对大规模商业化使用设有门槛，计划对外提供模型托管或属于大型企业的团队，应先确认授权成本。

> 本文参考自 [Mistral 5. Nano and Flash](https://mistral.ai/news/mistral-5/)