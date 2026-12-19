# Gemini Helium：默认档省四成输出Token，加速高频编程与智能体

在高频运行的编程助手和多步智能体工作流里，模型贵不贵往往不取决于单次对话的标价，而取决于完成一个任务要反复读写多少文件、调用多少次工具，以及开发者需要替它撤销多少次多余修改。12 月 18 日，谷歌发布 Gemini Helium，瞄准的正是这类对速度和成本敏感的高频任务。

Helium 的核心思路是在压低延迟和成本的同时保住智能水平。谷歌 DeepMind 高级副总裁 Koray Kavukcuoglu 在发布博客中给出了一组关键对比：在默认思考档位下，Helium 达到了 Gemini Hydrogen 的最高智能评分，但输出 Token 用量减少了 40% 以上。在谷歌内部的真实编程测试中，medium 思考档位的预估成本下降 20% 至 30%，xhigh 档位的编程回合完成速度最高提升至原来的两倍。

定价上，Helium 每百万输入 Token 收费 1.50 美元，每百万输出 Token 收费 7.50 美元，支持 100 万 Token 上下文窗口。发布当天起，它陆续接入 Gemini API、Google AI Studio、Google Antigravity、企业版 Gemini、Gemini 应用，以及 Google Search 中面向 Google AI Pro 和 Ultra 订阅用户的 AI Mode。

## 编程与子智能体：少返工比单纯跑分更重要

对于高频编程和工具调用，更大的模型当然能处理开放式难题，但让大模型去跑每一次文件查找和局部修补，延迟和账单都会迅速膨胀。Helium 被设计用来承接这类边界清晰的任务：局部代码修改、缺陷修复、后端 Pull Request、UI 迭代和代码库排查。它也可以作为并行子智能体，在 Gemini Neon 这类更大模型负责规划和协调时，分头执行研究、查文件和写实现。

在 Arena 的 Code Arena: WebDev 榜单上，Helium 得分 1,755，比 Hydrogen 的 1,699 高出 56 分，并成为前十中最快的模型。但比跑分更影响实际体验的，是它在旧代码库里的“纪律性”。谷歌内部评估显示，相比 Hydrogen，Helium 的未请求操作减少了超过一半，虚构声明几乎减半；在真实编程测试中，重复读取文件的次数下降了 54%，开发者取消或回滚其修改的比例也降低了 40%。

![Gemini Helium 基准测试汇总图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-Gemini-Helium/images/gemini-helium__evals__table.gif)

> 图解：谷歌官方给出的 Helium 综合基准测试图表，汇总了编程、智能体和推理等维度的对比。由于此处未直接读取图表像素，各榜单除正文引用的分数外，其余坐标轴刻度与具体柱子数值以原图为准。

在仓库级缺陷发现与修复测试 SWE-sweep 上，Helium 在 xhigh 档位下用 mini-SWE 框架拿到 9.1%，高于 Hydrogen 的 5.3%，且单任务成本更低；换用支持并行子智能体的 Antigravity CLI 框架后，成绩提升到 18.9%，对照 Hydrogen 的 13.5%。值得注意的是，即便引入并行子智能体，绝对通过率仍不足两成，说明跨仓库的自主修 Bug 远未到可以完全放手的程度。在衡量“从零写出安全代码”的内部测试 TrustyWebBench v1.8 中，Helium 得分 7.5%，虽是 Hydrogen（1.5%）的数倍，但个位数成绩同样提醒开发者不能省去安全审查。

![SWE-sweep 仓库级缺陷修复测试结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-Gemini-Helium/images/gemini-helium__evals__swe-sweep.height-1210.format-webp.webp)

> 图解：SWE-sweep 测试对比图。正文数据显示 Helium 在 mini-SWE 与 Antigravity CLI 两种框架下均领先 Hydrogen，同时保持更低的单任务成本；具体竞争模型坐标未在文本中展开。

一些早期接入的团队给出了更具体的生产反馈。Continua AI 创始人 David Petrou 在卡片中披露，他们在 1,400 多个真实软件验证与代码审查案例的盲测里，发现低思考档位的 Helium 在准确率和速度上同时超过 Hydrogen，争议审查裁决的 ROC-AUC 达到 0.975，单次调用耗时 1.5 秒。Artificial Agency 联合创始人 Brian Tanner 则表示，即使在最轻量的思考档位，Helium 也解出了他们全部的 Python 修 Bug 任务，并通过安全路由检查，输出了 100% 合法的工具与 Schema 调用。

![Continua AI 评价卡片](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-Gemini-Helium/images/gemini-helium__testimonial__con.height-1210.format-webp.webp)

> 图解：Continua AI 的实测引述卡片，强调低档位下的审查准确率与 1.5 秒响应速度。

![Artificial Agency 评价卡片](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-Gemini-Helium/images/gemini-helium__testimonial__art.height-1210.format-webp.webp)

> 图解：Artificial Agency 的测试反馈，重点关注轻量档位的工具调用合法率。

多模态与创意编码方面，Amplitude 高级工程师 Eric Carlson 评价 Helium 在深度多模态产品分析上，能以极低的价格接近谷歌最大模型的表现；Astrocade 联合创始人 Ali Sadeghian 则称，在他们的游戏生成智能体中，Helium 产出了同量级里视觉效果最好的游戏，并以大约一半的时间达到前沿质量。

谷歌官方演示还展示了它在 Google Antigravity 中设计 SolidCraft CAD、规划树莓派接线，并在一个周末内训练 MuJoCo 行走策略来控制实体 Chrome Dino 机器人。另一个 demo 中，Gemini Neon 调度 25 个并行 Helium 测试员检查 WebGL2 3D 游戏，最终修复了四个真实 Bug。

![Amplitude 评价卡片](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-Gemini-Helium/images/gemini-helium__testimonial__amp.height-1210.format-webp.webp)

> 图解：Amplitude 对产品分析场景的引述，侧重性价比与多模态能力。

![Astrocade 评价卡片](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-Gemini-Helium/images/gemini-helium__testimonial__ast.height-1210.format-webp.webp)

> 图解：Astrocade 对游戏生成速度与质量的评价，属于合作方在特定智能体流程中的体验。

在可量化的 demo 中，Helium 在 Google Playground 生成 3D 空岛竞技场 Brasswork Bastion 时，总耗时比 Hydrogen 减少 36.1%，输入 Token 减少 56.7%；在 Gemini Neon 构建的 3D 滑车解谜对比 Parking Bench 中，它仅凭俯视棋盘快照完成五个关卡，速度提升 15.9%，总 Token 消耗减少 30.2%。这些案例支持它在高频迭代上的效率，但精选演示的表现仍需结合自己的代码库验证。

## 知识工作与自动化：长文档和多步流程能否稳住

跳出编程，企业里的自动化流程往往卡在长文档细节遗漏和多步骤中途跑偏上。在 Zapier 更新后的 AutomationBench v1.5 多步业务工作流测试中，Helium 拿到 52.0%，领先同量级模型，甚至超过部分更大的前沿模型。

在知识交付物方面，Helium 在 AA-Briefcase 的 xhigh 档位以 1,753 Elo 排名总榜第四，比 Hydrogen 高出 190 分，其中演示文稿和分析类任务分别领先 262 分和 239 分。多领域高难推理测试 HLE-Diamond 中，它取得 64.7%，比 Hydrogen 的 58.8% 高出近 6 个百分点。在长链路智能体测试 Agents’ Last Exam 中，Helium 得分 74.3%，高于 Hydrogen 的 67.3%，官方称其在更低成本下追平或超过了更大的前沿模型。

![Agents' Last Exam v1.1 测试结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-Gemini-Helium/images/gemini-helium__evals__agents-la.height-1210.format-webp.webp)

> 图解：Agents’ Last Exam v1.1 榜单图。正文给出的 Helium 得分为 74.3%、Hydrogen 为 67.3%，图中其他模型的具体分数与坐标轴细节需查看原图确认。

长上下文是另一个提升明显的维度。在覆盖 256k 到 100 万 Token 的 GraphWalks 测试中，Helium 从 Hydrogen 的 58.5% 跃升至 86.8%，提升近 30 个百分点。官方演示用它对 1 万张公共领域图书馆图片按颜色、内容和来源建立可视化档案，还分析跨度 100 年的 1 万多张国家公园档案照片来追踪美国人戴帽子习惯的变化。此外还有把五分钟的篮球片段逐回合记录成可点击回放的 3D 投篮图，以及在 Google Slides 里用原生矢量图形生成 34 页带视差动画的短片。

合作伙伴的测试也指向细节核对能力。Box AI 产品副总裁 Yashodha Bhavnani 表示，Helium 擅长捕捉容易漏掉、却会影响结果的细节，任务完成速度比 Hydrogen 快 33%。Zingroll 创始人 Harshit Yadav 给出的视频理解对比更激进：相比此前的快速基线，Helium 的干净通过率高出 8 倍，镜头、机位和动作时序的丰富度提升超过 80%。MinutaIA 和 Quadrillion 的负责人则分别提到，它在复杂案卷的风险预审与一致性审计、以及自主科研任务中遇到失败会继续排查原因，而不是直接采信表面观测。

![Box 评价卡片](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-Gemini-Helium/images/gemini-helium__testimonial__box.height-1210.format-webp.webp)

> 图解：Box 的评价卡片，提到任务提速 33% 以及对易漏细节的捕捉能力。

![Zingroll 评价卡片](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-Gemini-Helium/images/gemini-helium__testimonial__zin.height-1210.format-webp.webp)

> 图解：Zingroll 的视频理解对比反馈，强调时序丰富度与减少无依据的因果跳跃。

![MinutaIA 评价卡片](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-Gemini-Helium/images/gemini-helium__testimonial__min.height-1210.format-webp.webp)

> 图解：法律科技团队 MinutaIA 对案卷分析与审计效率的评价。

![Quadrillion 评价卡片](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-Gemini-Helium/images/gemini-helium__testimonial__qua.height-1210.format-webp.webp)

> 图解：Quadrillion 首席科学家对 Helium 自主科研韧性的评价。

## 思考档位与成本：minimal 回归，xhigh 也能省时间

智能体团队需要在智能、速度和成本之间灵活取舍。根据开发者反馈，谷歌这次通过 API 重新引入了 minimal 思考档位，方便把对延迟敏感的路由和高频负载从早期的 Flash 模型迁过来。

从 Artificial Analysis Intelligence Index v5.1 来看，Helium 在所有思考档位上的得分都高于 Hydrogen；在 xhigh 档位拿到 55 分，高于 Hydrogen 的 50 分，仅次于更大的前沿模型。更关键的是高档位并没有牺牲效率：在 Arena 的 Agent Arena Index 上，xhigh 档位的 Helium 得分 1,284，高于 Hydrogen 的 1,265，任务中位完成时间缩短 43%，单任务中位成本降低 17%。它是该榜单上第二快的模型，单任务中位成本为 1.25 美元，而表现相近的更大竞品模型约为 2.42 美元。

换句话说，如果任务以明确修改和工具调用为主，低档位的 Helium 更适合控成本；遇到复杂调试或多步规划，开到 xhigh 也未必更贵，因为减少返工和并行执行摊薄了 Token 开销。

## 能力逼近大模型后，如何防止越界与注入攻击

随着 Helium 在网络安全、生物和科学任务上接近 Gemini Argon 等大模型的水平，误用风险也随之上升。谷歌在发布博客中列出了几组安全评估数据。

在 Gray Swan 的生物红队测试中，Helium 的成功受攻击次数比 Hydrogen 减少了约 3 倍，同时对正常的研究生级科学问题的误拒率从 6.3% 降到了 3.9%。在内部评估里，面对无法完成的任务，Helium 试图绕过限制的次数只有 Hydrogen 的一半；编程走捷径的比例为 1.2%，低于 Hydrogen 的 3.2%；在 1,000 次多步智能体运行中，出现对齐偏差动作的比例不到 1 次。

针对提示词注入，在 Gray Swan 更新后的间接提示词注入基准 2.0 中，经过 15 次攻击尝试，Helium 的攻击成功率仅为 1.3%，低于 Hydrogen 的 3.7% 以及同量级竞品的 3.1% 至 9.0%。此外，线上实时监控会在智能体执行前拦截危险动作；在谷歌内部编程部署中，其单次调用的确认告警率与 Hydrogen 和 Neon 相当，且在所有被监控拦截的复核案例中，Helium 都选择了停止而不是重试绕过。

## 谁该现在接入，又该保留哪些判断

回到开头的问题：如果你正在运行高频编程助手、并行子智能体或长文档自动化流程，Helium 的低输出 Token 消耗、纪律性改进和 1.50/7.50 美元的定价值得立刻测试。普通用户则会在 Gemini 应用中直接用到它——谷歌已将其设为新发布的 Gemini 智能体的默认模型，可以完成从 PDF 作品集转可编辑幻灯片、在 Gmail 里翻找猫咪疫苗记录并对比宠物保险，再到用 Canvas 生成可下载 STL 文件的 3D 圣诞树这类多步任务。企业版和 Google Workspace 的部分功能仍在向符合条件的订阅逐步开放。

落地时，建议先用 minimal 或 low 档位跑通路由和高频子任务，把中高档位留给复杂调试，并重点统计自己业务里的取消率、回滚率和工具调用合法率，而不是只看榜单分数。

需要保留的警惕是，文中绝大多数成本、速度和安全数据来自谷歌内部测试与定向合作方评估，演示案例也经过筛选；SWE-sweep 不足 20% 的绝对通过率以及 TrustyWebBench 的个位数得分，说明复杂仓库修复和默认安全编码依然是行业难题，生产环境的独立第三方验证还需要时间。

> 本文参考自 [Introducing Gemini Helium](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/)