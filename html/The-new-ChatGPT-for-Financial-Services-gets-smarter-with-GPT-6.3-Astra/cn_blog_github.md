# ChatGPT金融版：升级金融搜索与推理，内部投行评测均分50.9%

一家公司公布双位数的营收增长，增长大头却来自刚完成的收购，而非原有业务本身——这两种情况对估值判断的含义完全不同。12 月 22 日，OpenAI 发布了 ChatGPT for Financial Services（下文称“ChatGPT 金融版”）的新一轮更新，核心是把本月初推出的 GPT-6.3 Astra 模型接入金融工作流，同时重做金融搜索索引，并补充筛选工具、数据商接入和企业管控能力。

这次更新瞄准的不是“让模型多读几份财报”，而是金融分析里更费工夫的部分：把散落在几百页文件里的细节连起来，判断数字背后的真实驱动因素。OpenAI 表示，它与 BBVA、Evercore、Millennium、Cantor Fitzgerald 和 a16z 等机构合作，并让金融专家参与模型训练、性能评估和日常工具的设计。下面分别看模型推理、搜索索引和新工具各自拿出了什么证据。

## 金融推理：56 项内部投行任务测试

GPT-6.3 Astra 被强调的第一项能力是金融推理与判断，也就是把不同财务文件里的信息关联起来，拆开表面增长背后的结构性原因。OpenAI 用 56 项内部投资银行任务评测了这款模型。测试中，每个模型都拿到了完成任务所需的全部信息，因此这项评测衡量的主要是模型处理金融问题时的推理和判断，而不是信息检索是否齐全。

根据 OpenAI 公布的结果，GPT-6.3 Astra 的平均评分（Mean rubric score，按评分细则打分，越高越好）为 50.9%，高于 Claude Fable 5.2 的 46.8%；同时单任务成本约为 12.95 美元，比 Claude Fable 5.2 的 43.26 美元低约 70%。

![投行内部评测平均评分](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/The-new-ChatGPT-for-Financial-Services-gets-smarter-with-GPT-6.3-Astra/images/worlds-banking-score.png)

> 图解：内部投行评测的平均评分细则得分，纵轴范围为 0 到 0.6（即 0%–60%），越高越好。Claude Opus 5.5 为 44.1%，Gemini 4 Neon 为 46.1%，Claude Fable 5.2 为 46.8%，GPT-6.3 Astra 为 50.9%。

![单任务成本对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/The-new-ChatGPT-for-Financial-Services-gets-smarter-with-GPT-6.3-Astra/images/worlds-banking-cost.png)

> 图解：同一批投行任务的单任务成本，越低越好。Claude Fable 5.2 最高，为 43.26 美元；Claude Opus 5.5 为 19.96 美元，Gemini 4 Neon 为 19.28 美元；GPT-6.3 Astra 最低，为 12.95 美元。

把两张图放在一起看，GPT-6.3 Astra 不仅分数比另外三款对比模型高 4 个百分点以上，成本也比 Claude Opus 5.5 和 Gemini 4 Neon 低约三分之一。不过，这组数据来自 OpenAI 自己设计的 56 项内部任务，评分标准也由官方制定，尚属于厂商自评；50.9% 的平均分本身也说明，即便信息全部给齐，这类投行任务对当前模型依然不算轻松。

## 金融搜索：把脚注里的信息提前挖出来

金融研究经常要在数百页的申报文件、财报电话会记录和投资者演示材料里找关联信息，一个脚注就可能改变结论。原文举的例子很具体：一家公司年报显示明年有 8 亿美元债务到期，而随后一份季报的脚注披露，其中 5 亿美元已经完成再融资、期限延长了五年。找到这条披露，分析师对近期再融资压力的判断就会完全不同。

为了改善这类检索，OpenAI 在支撑 ChatGPT 网页搜索的同一套基础设施上搭建了新的金融搜索索引。在 ChatGPT 金融版里，模型会在用户发起搜索之前，先花更多时间处理和总结金融文档。换句话说，一部分阅读和理解工作被前置到了索引构建阶段，让藏在长篇文件和脚注里的细节更容易被后续检索命中。

OpenAI 还针对这个金融索引专门训练了 GPT-6.3 Astra，使用来自真实金融交易的任务，让模型学会跨文档查找并核对（reconcile）信息，再据此推理复杂的金融问题。这与前文提到的“给齐信息测推理”正好互补：真实工作里信息并不齐，模型得先自己找对地方。

在效果验证上，OpenAI 让同一个 GPT-6.3 Astra 分别搭配旧索引和新索引，在两个外部基准——FrontierFinance 和 Vals AI 的 Finance Agent v2.1——上测试。官方报告的结果是：在测试的全部五档推理强度（reasoning effort）下，换新索引后的得分都高于旧索引。这能说明新索引在跨推理档位时收益比较稳定，但原文没有给出具体分数、提升幅度或与竞品在外部基准上的横向对比，外部检索提升有多大，目前只有方向性结论。

## 从筛选标的到修改条款的新工具

模型和索引之外，这次更新还加入了四个贴近日常流程的功能，各自对应投研和投行工作的一个具体环节。

- **Company Screeners（公司筛选器）**：帮助投资者按条件快速拉出标的短名单。例如对冲基金分析师可以筛出年增长营收超过 10%、且经营利润率（operating margin）为正的上市软件公司，再接着问 ChatGPT 是什么在驱动这些公司的增长，回答会附带底层财务披露文件的引用来源。
- **Email with ChatGPT**：让投行人员直接在邮箱里处理文件。把贷款方发来的原始条款清单（term sheet）和修订版转发给 ChatGPT，就能在收件箱收到并排对比结果，利率、费用和借款额度的变化会被标出来，方便挑出需要和客户讨论的条款。
- **Excel、Word 和 PowerPoint 加载项更新**：四者现在共享 ChatGPT 历史记录、skills（技能）、插件、账户记忆和智能推荐提示词。分析师可以先在 ChatGPT 里研究一家公司，再切到 Excel 里接着测试营收增速放缓对估值的影响，最后到 PowerPoint 里套用公司模板准备客户演示。
- **Earnings Calls & Live Events（财报电话会与实时活动）**：股票研究员可以从电话会文字记录的某一行直接跳到录音对应的时刻。比如在下调营收预测前，回放管理层关于延迟订单的原话，确认公司到底是给出了确定的新的发货日期，还是只提供了一个估算口径。

这四个功能的共同点是尽量保留出处或上下文：筛选结果引用披露原文，电话会文字链回录音时间点，Office 插件沿用对话历史和公司模板。它们减少的是人工翻找和跨软件搬运的时间，但最终判断仍交给分析师核对。

## 新数据源与已有订阅的打通

在数据层面，ChatGPT 金融版新增了两个数据集。一个是 LSEG I/B/E/S，提供市场一致预期（consensus estimates），分析师可以把公司实际公布的业绩与市场预期对照，并追查差异由什么造成。另一个是 Grata Intelligence，提供非上市公司的企业档案、股权结构和营收估算，主要服务企业并购（corporate development）团队寻找和比较潜在收购标的。

这两个数据集叠加在原有的 Daloopa、PitchBook Data Essential Feed、LSEG News、Quartr、Crunchbase、Nasdaq、FMP 和 Fiscal.ai 之上。官方列出的金融服务数据合作方还包括 S&P Global、Moody's、MSCI、FactSet、Dow Jones Factiva 和 Datasite 等机构。

![金融服务数据合作伙伴](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/The-new-ChatGPT-for-Financial-Services-gets-smarter-with-GPT-6.3-Astra/images/FinServ_PartnerLogos_12.14.png)

对于机构自己已经花钱买的数据，OpenAI 也在做账号层面的打通：ChatGPT 的目录里有超过 10,000 个插件，官方正与 S&P Global、MSCI、Moody's 等数据商合作，让员工用 ChatGPT 登录身份直接访问本机构已有订阅覆盖的数据，不必重复采购或另建账号体系。

针对并购尽调场景，Datasite 的扩展集成已经支持授权交易团队通过 MCP（Model Context Protocol，模型上下文协议）连接，在 ChatGPT 内直接打开和分析 Datasite 里的尽调文件。原文特别强调，这一连接由 Datasite 确保访问权限，文件内容也保留在 Datasite 内部，模型侧调用的是权限控制后的内容。

## 企业权限、信息隔离与部署位置

金融机构部署 AI 时，阻碍往往不在模型分数，而在权限、合规和数据存放位置。ChatGPT 金融版允许管理员控制员工能访问哪些应用和数据源、不同角色能执行哪些操作，并向团队发布审核过的 Excel 和 PowerPoint 模板。机构还可以建立彼此独立的工作区（workspaces），在不同团队之间维持信息隔离——这对需要业务线防火墙的投资银行尤其重要。

在数据驻留和推理位置上，符合条件的企业可以选择 ChatGPT 把内容存储在哪里；在受支持的地区，还可以选择模型推理运行的位置。具体部署路径给出了几种选择：

- 在 ChatGPT 桌面应用的本地工作流中，企业可以配置 ChatGPT Work，让它把对受支持模型的请求直接发往 Amazon Bedrock，并沿用企业现有的 AWS 权限体系。
- 自研金融应用的机构，可以通过 Azure 上的 Microsoft Foundry 或 Google Cloud 调用 OpenAI 模型，复用已有的基础设施和访问控制。

数据保护方面，OpenAI 承诺传输中和静态存储的企业业务数据均加密，默认不使用企业业务数据训练模型；管理员可以设置数据保留策略，合规团队可以把支持的工作区日志导出到现有的审计系统。

## 谁适合现在接入

ChatGPT 金融版现已面向金融机构开放，包括银行、资产管理公司和投资机构。已经是 ChatGPT Enterprise 客户的企业，可以通过自己的客户团队申请开通；新客户则需要联系销售。开通之后，管理员还要配置工作区、管理金融数据和连接工具的访问权限，并设置公司的模板与风格指南，让产出符合机构自己的格式和行文习惯。

回到开头那个问题：AI 能不能分辨“并购堆出来的增长”和“主业增长”，或者从脚注里翻出债务展期的变化？这次更新给出的证据是，专用搜索索引加上针对金融任务训练的 GPT-6.3 Astra，在内部投行评测中以更低成本拿到了比对比模型更高的均分，外部搜索基准上的提升方向也比较一致。限制同样清楚：核心推理成绩来自官方 56 题的内部测试，外部基准只披露了胜负方向而未披露分差。

如果所在机构已经是 ChatGPT Enterprise 客户，或者数据主要托管在 AWS、Azure 和 Datasite 上，值得先通过客户团队申请试用，拿自己业务里典型的条款对比、附注核对和增长拆解任务做一轮对照测试，同时确认工作区隔离、数据驻留和日志导出是否满足本机构的合规要求。

> 本文参考自 [The new ChatGPT for Financial Services gets smarter with GPT-6.3 Astra](https://openai.com/index/chatgpt-financial-services-updates)