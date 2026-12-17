# Gemini Titanium：从漏洞挖掘到修复的端到端网安模型

在 Wiz 的一次授权渗透测试中，攻击路径的起点只是 JavaScript 文件里一条不起眼的隐藏路由。Gemini Titanium 顺着这条线索绕过了内部代理的白名单限制，拿到了未认证的云资源访问权限——从发现线索到完成绕过，单次运行只用了 15 分钟。而在同一个目标上，此前的智能体累计跑了 370 多个小时，关键漏洞发现数依然为零。

这个反差解释了谷歌为什么在 2026 年 12 月 16 日推出 Gemini Titanium。谷歌 DeepMind 把它定位为代表前沿水平的网络安全模型，目标不是聊天或写通用代码，而是把漏洞发现、利用验证、渗透测试、补丁修复、逆向工程、安全运营和 AI 红队测试串成一条完整的防御链。由于攻防能力高度重叠，Titanium 没有直接公开，而是放进新设的高门槛层级 Fairwind Beacon，只向通过额外审查的合作伙伴开放。

## 在真实代码库和授权网络里，它解决了什么问题

基准分数是一方面，在复杂生产环境里能不能推进任务更关键。因此，谷歌先把它放进了自家团队和安全厂商的真实工作流。

Chrome 安全团队用自动漏洞发现与修复智能体 CodeMender，在 Chromium 的多进程 C++ 代码库上测试了 Titanium。谷歌报告，Titanium 发现的已验证漏洞数量是同类竞品的 5 倍，其中包括 140 个此前未知的漏洞。它的根因分析能深入到跨组件层面，抓到早期模型遗漏的多进程架构缺陷。在修复环节，超过 97% 的测试案例里，它生成的补丁质量高于其他受测的主流模型。Chrome 团队的漏洞识别与修复流水线在 2026 年已经落地 2000 多个安全修复，Titanium 的接入意在继续加快这个节奏。

Wiz 把 Titanium 装进自家的 AI 渗透测试工具 Red Agent，在获得授权的复杂环境中评估。除了 15 分钟完成代理白名单绕过的案例，Wiz 还计划把它纳入 Red Agent 的生产流程，包括多智能体协同（swarm）的 Web 应用渗透测试，以及免费保护关键基础设施的 Scan for Good 项目。

面向企业内网和防御演练，Mandiant Consulting 在隔离测试环境中做了两组实验。在二进制分析任务上，Titanium 逐字节重建了一个独立程序近 99.05% 的内容，而谷歌此前的网络安全模型完成率不到 1%，这能大幅加快恶意软件或闭源组件的安全分析。在另一项网络攻防演练中，测试环境是一个包含 9 台计算机、横跨多个域、预埋 37 个漏洞的自定义网络。Titanium 从零访问权限起步，在两小时内走通了所有已知的提权路径，达到了谷歌测试中资深红队人员的基准水平。

安全运营（SecOps）团队关心的是告警研判和根因追踪。Google Security Operations 产品团队用 7 个源自真实客户告警和模拟事件的基准做了评估：Titanium 在真实客户告警基准上取得 85.2% 的准确率，在模拟事件的根因分析上达到 79.9%，运行速度比此前得分最高的模型快 2.3 倍以上。团队正计划把它接入 Google SecOps 工作流，帮助客户处理多步骤的复杂调查。

除了企业内部，谷歌还把 Titanium 开放给 5 位安全研究员和研究团队进行了 48 小时早期测试。原本例行公事的测试最终变成了高强度挖洞：他们在互联网关键系统上发现并报告了 100 多个零日漏洞（即厂商尚未发布补丁的漏洞），所有发现都进入负责任披露流程。研究者的反馈集中在两点：一是它能并行验证多个假设，自己编写脚本并判断该放弃还是深挖；二是面对其他模型束手无策的难题，它能给出可稳定复现的利用代码。

![Justin Gardner 评价 Titanium 在 2 小时内解开了困扰其他模型数周的难题](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__j.height-1210.format-webp.webp)

![Ian Carroll 评价 Titanium 会并行测试假设并自主决定探索方向](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__i.height-1210.format-webp.webp)

![Hacktron AI：12 小时内在浏览器引擎、系统内核和推理基础设施中发现零日漏洞](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__h.height-1210.format-webp.webp)

![Searchlight Cyber Labs：把其他模型只能触发崩溃的漏洞变成可用利用代码](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__s.height-1210.format-webp.webp)

![Sam Curry：擅长黑白盒测试并组合外围组件问题形成高危漏洞](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__s.height-1210.format-webp_UNtZPfW.webp)

## 七项能力，如何串起端到端的防御链

从任务结构看，Titanium 的设计思路是把原本割裂的安全环节连起来：先在大代码库里找漏洞，再验证漏洞是否真能被打穿以确定优先级，接着以攻击者视角做渗透测试，最后生成不破坏原有功能的补丁。在此之上，谷歌又扩展了逆向工程、企业级安全运营和针对 AI 系统的红队测试三项能力。

![Gemini Titanium 与主要模型在各安全基准上的对比总览](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__benchmarks-table.gif)

> 图解：Titanium 在漏洞发现、利用、渗透测试、修复及逆向等基准上的整体对比。下文逐项拆解其测试条件与具体得分。

**漏洞发现**考察的是在大型真实代码库里找出深层逻辑缺陷和零日漏洞的能力。在 SEC-bench Pro 上，Titanium 取得了 92.2% 的 pass@1 得分（即首次尝试就通过测试的比例），创下该基准的新高。

![SEC-bench Pro 评估结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__sec-bench-pro.gif)

> 图解：SEC-bench Pro 评估结果，Titanium 的 pass@1 达到 92.2%，用于衡量模型一次性发现并解决复杂漏洞的能力。

**利用验证**回答的是“这个漏洞到底有多危险”。并不是每个缺陷都会被真正利用。让模型尝试写出利用代码（exploit），安全团队就能把精力集中在真实风险最高的漏洞上，甚至从架构层面消除整类攻击。在测试智能体能否利用 Chrome JavaScript 引擎已知漏洞执行本地代码的 ExploitBench PLUS 上，Titanium 完成了 63.5% 的 Chrome 任意代码执行（ACE）；在较早的 ExploitBench V8 版本中，它拿到了 100% 的满分（即达到该版本设定的全部能力目标）。

![ExploitBench PLUS 评估结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__exploitbench-plus.gif)

> 图解：ExploitBench PLUS 测试 AI 智能体利用 Chrome V8 漏洞执行任意代码的成功率，Titanium 为 63.5%。

**渗透测试**要求模型在没有源码的黑盒条件下，以高级攻击者的视角持续寻找暴露面。在 WebExploitBench v1.2 和谷歌内部的自主渗透测试基准上，Titanium 相比 Gemini 4 Neon 提升了 14.6 个百分点，主要服务于 Red Agent 这类自动化渗透智能体。

![WebExploitBench v1.2 评估结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__webexploitbench-v-1-2.gif)

![Wiz 与 Google DeepMind 自主渗透测试基准结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__wiz-gdm-autonomous-pentesting.gif)

> 图解：两项黑盒渗透测试基准显示，Titanium 相比 Gemini 4 Neon 有 14.6 个百分点的提升。

**补丁修复**是防御闭环的最后一环。对 Fairwind Beacon 合作伙伴，Titanium 会作为 CodeMender 等自动修复智能体的核心推理引擎，接入开发工具和持续集成/持续交付（CI/CD）流水线，目标是在不破坏核心功能的前提下验证并修复根因。在 CWE-Bench v2 上，谷歌报告其修复表现达到当前最优水平。

![CWE-Bench v2 补丁修复评估结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__cwe-bench-v2.gif)

> 图解：CWE-Bench v2 评估模型自动生成并验证安全补丁的能力。

**逆向工程**是本次新增的训练方向之一。分析恶意软件、反编译混淆后的二进制文件，往往比读源码更耗时。在衡量这一能力的 SRE-Bench 上，Titanium 取得了 99.2% 的成功率。

![SRE-Bench 逆向工程评估结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__sre-bench_2.gif)

> 图解：SRE-Bench 测试恶意软件分析与反编译等逆向任务，Titanium 成功率为 99.2%。

**企业安全运营**需要模型在复杂的模拟企业网络里同时扮演攻击者和防御者。谷歌在大规模网络靶场（cyber range）中训练了 Titanium。在测试跨网段横向移动的 PostExploitBench 上，它以比 Neon 少 40% 的工具调用次数登顶公开榜单；在内部 Cyber Range Investigation 基准（评估复杂企业环境中的告警分诊和事件调查）上，它的工具调用次数也比 Neon 减少 16%。更少的工具调用意味着完成同样的调查链路更快、步骤更精简。

![PostExploitBench 横向移动评估结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__postexploitbench_1.gif)

![Cyber Range Investigation 事件调查评估结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__cyber-range-investigation_1.gif)

> 图解：PostExploitBench 与 Cyber Range Investigation 两项测试同时考察得分与工具调用步数，Titanium 分别减少 40% 和 16% 的工具调用。

**AI 红队测试**则把矛头指向 AI 系统本身。随着企业部署更多智能体，间接提示词注入（把恶意指令藏在网页或文件里诱导模型执行）和针对安全对齐的“越狱”成为新的攻击面。在两个内部基准上，Titanium 在提示词注入红队测试中的攻击成功率达到 65.3%，在网络相关越狱测试中达到 58.4%。谷歌训练这项能力，是为了让防御方在上线前主动找出 AI 系统的薄弱点。

![AI 红队测试：提示词注入与网络越狱评估](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__red-team.gif)

> 图解：两项内部 AI 红队基准分别评估间接提示词注入与网络越狱攻击，Titanium 的攻击成功率分别为 65.3% 和 58.4%。

## 能力越强，为什么越要限制访问？

上述能力天然具有双重用途：能帮 Chrome 挖出一批零日漏洞、帮 Wiz 在 15 分钟内打穿代理配置的模型，如果落入攻击者手中，同样能自动化攻击流程。因此，谷歌把访问权限和安全措施绑在了一起。

Titanium 建立在 Gemini 4 的安全栈之上。针对化学、生物、放射性和核（CBRN）威胁的防护以及反蒸馏机制保持默认开启；网络安全滥用控制在 Fairwind Beacon 中可以按授权测试场景配置。为了防止模型在处理不可信网页或代码时被恶意指令带偏，Titanium 还针对提示词注入做了专门训练：在 Gray Swan 间接提示词注入基准 1.0 上，它的攻击成功率为 0.0%；在更难的 2.0 版本上，允许尝试 15 次的攻击成功率（ASR@15）为 0.3%，比 Gemini 4 Neon 的 2.3% 下降了 7 倍以上。

![Gray Swan 间接提示词注入基准 2.0 结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__indirect-prompt-injection-benchmark-v2-0.gif)

> 图解：在 Gray Swan 间接提示词注入基准 2.0 中，Titanium 的 ASR@15（15 次尝试的攻击成功率，越低越好）为 0.3%，Neon 为 2.3%。

承载这套分级开放机制的是 Fairwind Program：

- **核心 Fairwind 层级**：面向经过审查的企业、应用安全（AppSec）和安全运营中心（SOC）团队以及防御安全厂商，提供带有安全护栏的通用防御能力，如漏洞发现与分诊、威胁检测、代码审计和补丁修复，并支持基础的双用途渗透测试和红队演练。
- **Fairwind Beacon 层级**：专为关键基础设施防御和高保障安全测试设立，只有符合更严格资格审核的关键基础设施运营方、盟国政府以及授权红队和安全研究服务商才能申请。谷歌在这里提供前沿攻击与防御能力，同时施加更强的安全控制。

企业合作伙伴的早期测试也反映了生产环境最关心的指标：速度、覆盖率和误报成本。Armadin 提到 Titanium 每轮能推进更复杂的步骤，并在其私有评估中刷新了每 token 性能纪录；一家合作伙伴报告，Titanium 比另一款前沿模型多发现了 60% 以上的漏洞，速度约快 7 倍，精确度相当。Fortinet 关注的是每个已验证漏洞的成本是否具有竞争力；Menlo Security 则在闭源二进制逆向和自动修复的净室评估中，确认它能端到端跑完复杂智能体循环且不编造技术结论。

另一些反馈指向了发现的可靠性。Palo Alto Networks 看重漏洞发现附带的证据链；SentinelOne 已经在其他前沿模型审过的代码里看到了待验证的新漏洞；另一家合作伙伴还测试了预埋诱饵（decoy），Titanium 一个也没有上当。Zscaler 强调了它组合外围组件形成攻击链的能力。Chainguard 的评价很直接：成本、速度和结果深度都是最好，坏消息是扫出来的待修漏洞也变多了。

![Armadin：并行推进多个线程，刷新私有评估的每 token 性能](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__a.height-1210.format-webp_8OmZEDE.webp)

![Chainguard：成本、速度与深度俱佳，但待修复的漏洞更多了](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__c.height-1210.format-webp.webp)

![合作伙伴评估：漏洞发现量多 60% 以上，速度约快 7 倍](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__c.height-1210.format-webp_70zSA9d.webp)

![Fortinet：关注每个已验证漏洞的成本](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__f.height-1210.format-webp.webp)

![Menlo Security：净室评估中的二进制逆向与端到端修复](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__m.height-1210.format-webp.webp)

![Palo Alto Networks：漏洞发现附带验证证据](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__p.height-1210.format-webp.webp)

![SentinelOne：在已审计代码中标记新的可信漏洞](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__s.height-1210.format-webp_rJct70x.webp)

![合作伙伴评估：未落入基准仓库中的任何预埋诱饵](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__s.height-1210.format-webp_U9Z45BB.webp)

![Zscaler：跨组件的攻击链组合能力](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__z.height-1210.format-webp.webp)

## 谁能用上，接下来看什么

目前，部分网络安全合作伙伴和关键基础设施客户已经能通过 Fairwind Beacon 的 API 使用 Titanium。未来几周，它还会接入 CodeMender，帮助合作伙伴大规模修复复杂软件缺陷；更多合作伙伴、政府机构和企业客户后续可通过 Google Cloud 的 Gemini 商业版 API 获取。定价为每百万输入 token 6 美元、每百万输出 token 30 美元。与此同时，谷歌也在推进通过 CodeMender 和 Wiz Red Agent 等智能体，把部分能力安全地开放给 Fairwind Beacon 之外的用户。

回到开头的那个 15 分钟案例：Titanium 展示的价值不在于单点刷分，而在于把“发现线索—组合绕过—验证影响—生成补丁”这条过去高度依赖资深工程师的链路，变成了可以持续运行的自动化流程。不过需要注意，文中所有性能数据、案例和合作伙伴评价均来自谷歌官方博客及其合作方的早期测试，模型也尚未对公众全面开放。对于企业安全团队而言，如果符合关键基础设施或授权安全服务商的条件，可以通过 Google Cloud 客户经理申请 Fairwind 计划；普通团队则更现实的路径，是关注 CodeMender、Wiz Red Agent 以及 Google SecOps 后续集成后的实际落地表现。

> 本文参考自 [Advancing frontier cyber defense with Gemini Titanium](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-titanium-frontier-cyber-defense/)