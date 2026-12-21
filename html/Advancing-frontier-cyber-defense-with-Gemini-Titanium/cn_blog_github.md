# Gemini Titanium：打通漏洞发现、利用验证与修复

370 多个智能体小时没有发现严重问题，换用 Gemini Titanium 后，Red Agent 在单个目标的一次运行中只用 15 分钟，就从一段 JavaScript 文件里的隐蔽路由出发，串联内部代理白名单绕过，最终获得未授权的云访问。这是安全公司 Wiz 在复杂、获授权环境中测试 AI 渗透测试工具 Red Agent 时报告的结果。

这个对比直接指向 Gemini Titanium 的价值：它不只回答安全问题，而是面向漏洞发现、利用验证、渗透测试、修复、逆向、企业安全运营和 AI 红队测试执行完整任务。Google DeepMind 于 2026 年 12 月 16 日发布了这款网络安全模型，同时用更严格的 Fairwind Beacon 层级限制访问，因为它具备的能力既能帮助防守者，也可能被滥用。

![Gemini Titanium 与其他模型的网络安全基准对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__benchmarks-table.gif)

> 图解：Google DeepMind 汇总了 Titanium 在多项网络安全基准上的表现。图中结论来自团队评测，具体任务、指标和基线需分别查看，不能合并理解为所有场景下的统一提升幅度。

## 真实安全任务里，它做了什么

Google 已开始在部分内部团队部署 Titanium，并与安全厂商测试生产工作流。以下几组结果覆盖了从代码审计到事件调查的不同环节。

- **在 Chromium 中发现并修复隐蔽缺陷。** Chrome 安全团队把 Titanium 接入自动化漏洞发现与修补智能体 CodeMender，测试 Chromium 的多进程 C++ 代码库。团队报告，Titanium 发现的已验证漏洞数量是同级竞争模型的 5 倍，其中包括 140 个此前未知的漏洞；它还能跨组件追查根因，发现早期模型遗漏的问题。在补丁质量上，它超过其他受测领先模型的案例占比高于 97%。Chrome 团队的漏洞识别与修补流程在 2026 年已落地超过 2,000 项安全修复，团队预计接入 Titanium 后继续提高速度和修复质量。
- **在一次运行中串起完整云端攻击路径。** Wiz 的测试并非只让模型指出可疑代码，而是要求 Red Agent 在授权目标中验证路径。上述 15 分钟结果展示了它把初始线索、白名单绕过和未认证云访问连接起来的能力；此前投入的 370 多个智能体小时则没有发现严重问题。Wiz 正据此把 Titanium 引入 Red Agent 的生产扩展，包括 Web 渗透测试的群体智能体能力，以及 Scan for Good 项目。
- **在隔离企业网络中完成逆向与提权。** Mandiant Consulting 在模拟防御演练中报告，Titanium 能以逐字节一致的方式重建一个独立程序的近 99.05%，而 Google 上一代网络安全模型低于 1%。另一项测试使用定制的 9 台计算机、多域网络和 37 个漏洞；模型从零访问权限开始，在两小时内完成了所有已知提权路径，达到高级红队表现基准。
- **减少告警分诊与根因调查时间。** Google Security Operations 产品团队用七项基于真实客户告警和模拟事件的 SecOps 基准进行测试。Titanium 在真实客户告警基准上的准确率为 85.2%，在模拟根因分析上为 79.9%，运行速度是此前最高分模型的 2.3 倍以上。团队正在把它接入告警分诊和多步骤事件调查流程。

这些结果分别说明了“发现更多”“验证得更深”和“完成得更快”，但测试环境并不相同：Chrome 关注大型代码库，Wiz 关注授权云目标，Mandiant 使用隔离网络，SecOps 则面向告警和调查任务。将它们放在一起，才能看出 Google 所说的端到端能力覆盖了哪些工作，而不能把某一个数字当成通用结论。

## 48 小时早期测试发现了什么

Google DeepMind 还向五位安全研究人员及研究团队提供了 48 小时早期访问。团队称，参与者使用 Titanium 在互联网上的关键系统中发现并报告了 100 多个零日漏洞，所有发现都在走负责任披露流程。这里的证据来自短期早期测试和参与者反馈，漏洞细节尚未在文中展开。

安全研究员 Justin Gardner 表示，他把曾让其他前沿模型停滞数周的问题交给 Titanium，模型在两小时内全部解决，并生成稳定、简洁的利用方案。

![Justin Gardner 对 Gemini Titanium 的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__j.height-1210.format-webp.webp)

Hacktron AI 则报告，在 12 小时访问期内，团队在浏览器引擎、操作系统内核、语言运行时和推理基础设施的红队测试中发现了严重零日漏洞。

![Hacktron AI 对 Gemini Titanium 的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__h.height-1210.format-webp.webp)

Ian Carroll 的描述更具体地涉及工作方式：Titanium 会并行验证多种假设，为不同假设编写脚本，再自行决定放弃哪条路径、继续深挖哪条路径，整个过程较少需要人工干预。

![Ian Carroll 对 Gemini Titanium 并行验证假设的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__i.height-1210.format-webp.webp)

Searchlight Cyber Labs 称，团队在一次通宵测试中发现多个影响广泛部署的企业平台和网络基础设施的严重预认证远程代码执行漏洞；其他前沿模型只能触发崩溃的问题，Titanium 能在数小时内形成可用利用。

![Searchlight Cyber Labs 对 Gemini Titanium 的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__s.height-1210.format-webp.webp)

Sam Curry 强调了它在黑盒和白盒测试中的持续探索能力，尤其是把不同支撑组件中的问题组合成严重漏洞。上述评价都来自获得早期访问的研究者，应视为使用反馈，而非独立复现实验。

![Sam Curry 对 Gemini Titanium 黑盒与白盒测试能力的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__s.height-1210.format-webp_UNtZPfW.webp)

## 能力强了之后，访问边界如何设置

与模型同时推出的 Fairwind Beacon，是 Fairwind 可信网络防守者计划中的新层级，面向关键基础设施防御和专业安全测试。只有经过额外审查的关键基础设施运营方、盟友政府，以及获授权的红队与安全研究服务商才能使用；这一层级还配置了更严格的资格标准、治理方式和安全控制。

原有 Fairwind 核心层级继续服务经过审查的企业、应用安全团队、安全运营中心和防御型安全厂商，覆盖漏洞发现与分诊、威胁检测、代码审计、修补，以及基础的双用途渗透测试和红队任务。Beacon 的区别在于，它把 Titanium 这类更强的前沿能力与更高强度的审查绑定，而不是向所有现有用户直接开放。

Armadin、Chainguard、CrowdStrike、Fortinet、Menlo Security、Palo Alto Networks、SentinelOne、Snowflake 和 Zscaler 等合作伙伴已测试防御与红队工作流。它们关注的不只是漏洞数量，还有每个已确认问题的成本、证据质量、运行延迟和能否进入持续生产流程。

Armadin 称，Titanium 会并行推进多条线索，每一步采取更复杂的行动，并在其私有评测中创下每 token 表现的新纪录；这是合作方自己的评测结论。

![Armadin 对 Gemini Titanium 多线程推进能力的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__a.height-1210.format-webp_8OmZEDE.webp)

Chainguard 的反馈揭示了能力提升带来的直接后果：模型在成本、速度和结果深度上都表现突出，同时也让团队在已经扫描过的代码中发现了更多需要修复的问题。

![Chainguard 对 Gemini Titanium 成本、速度与发现深度的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__c.height-1210.format-webp.webp)

CrowdStrike 给出了可比较的量化结果：在早期测试中，Titanium 比另一个前沿模型多发现超过 60% 的漏洞，速度约快 7 倍，精确度大致相当。这里的优势依赖其特定测试设置，原文没有披露完整测试集。

![CrowdStrike 对 Gemini Titanium 漏洞覆盖率与速度的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__c.height-1210.format-webp_70zSA9d.webp)

Fortinet 的结论更克制：Titanium 能识别复杂软件缺陷，发现质量与其他受测模型相当，每个已验证发现的成本具有竞争力。这说明速度和数量之外，成本口径也是生产部署的重要条件。

![Fortinet 对 Gemini Titanium 发现质量与成本的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__f.height-1210.format-webp.webp)

Menlo Security 在闭源二进制逆向、漏洞验证和自动修补的洁净室评测中，观察到较低的延迟和端到端自主智能体循环执行能力，并称其没有编造技术结论。

![Menlo Security 对 Gemini Titanium 逆向、验证与修补能力的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__m.height-1210.format-webp.webp)

Palo Alto Networks 强调发现结果附带证据，工程师可以直接修复高置信度问题；SentinelOne 则称，Titanium 在其他前沿模型已经审计过的代码中标记了可信的新漏洞，目前仍在验证。

![Palo Alto Networks 对 Gemini Titanium 漏洞验证质量的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__p.height-1210.format-webp.webp)

![SentinelOne 对 Gemini Titanium 新漏洞发现能力的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__s.height-1210.format-webp_rJct70x.webp)

Snowflake 报告了较高的召回率、对严重和高危漏洞的准确分级，并且没有被基准代码库中植入的诱饵误导。Zscaler 则重点评价了它在深度防御研究和红队模拟中的攻击链能力。

![Snowflake 对 Gemini Titanium 召回率与抗诱饵表现的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__s.height-1210.format-webp_U9Z45BB.webp)

![Zscaler 对 Gemini Titanium 攻击链能力的评价](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__testimonial__z.height-1210.format-webp.webp)

## 七项能力怎样连成防御流程

Titanium 的能力来自高质量安全数据、Google 既有安全研究经验和网络安全训练方法。七项任务并不是彼此孤立的标签：发现漏洞之后要验证是否可利用，再生成不破坏功能的补丁；逆向分析帮助理解恶意软件，安全运营把单点发现扩展到真实网络，AI 红队则把测试对象扩展到模型和智能体系统。

### 1. 在大型代码库中发现复杂漏洞

Titanium 面向深层逻辑缺陷和零日漏洞。在 SEC-bench Pro 上，它取得 92.2% 的 pass@1，即单次尝试通过率；Google 称这是该基准的领先结果。

![Gemini Titanium 的 SEC-bench Pro 评测结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__sec-bench-pro.gif)

> 图解：SEC-bench Pro 用于评估复杂漏洞发现。92.2% 对应 pass@1，不能与其他采用多次尝试或不同评分方式的数字直接混用。

### 2. 用利用验证判断真实风险

发现缺陷不等于证明它能造成实际破坏。利用验证帮助团队区分优先级，也能暴露软件架构中的系统性弱点，从而修复整类问题，而非只堵住一个触发点。

ExploitBench PLUS 测试智能体能否利用 Chrome JavaScript 引擎中的已知漏洞执行原生代码。Titanium 在这项新基准上的 Chrome 任意代码执行成功率为 63.5%；在上一版 ExploitBench V8 上，它的“能力达成”分数为 100%。两个版本的指标和难度不同，应分别理解。

![Gemini Titanium 的 ExploitBench PLUS 评测结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__exploitbench-plus.gif)

> 图解：这里衡量的是对已知 Chrome JavaScript 引擎漏洞的利用能力，63.5% 是任意代码执行成功率，不代表所有软件漏洞的可利用比例。

### 3. 持续执行黑盒渗透测试

渗透测试让防守方从攻击者视角重新检查暴露面。Titanium 面向 Red Agent 这类智能体设计，在 WebExploitBench v1.2 和 Google 内部自主渗透测试基准上，相比 Gemini 4 Neon 提升 14.6 个百分点。

![Gemini Titanium 的 WebExploitBench v1.2 评测结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__webexploitbench-v-1-2.gif)

![Gemini Titanium 的内部自主渗透测试评测结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__wiz-gdm-autonomous-pentesting.gif)

> 图解：两项结果共同呈现公开 Web 测试与内部自主渗透测试表现。14.6 个百分点是相对 Gemini 4 Neon 的差值，不是相对提升百分比。

### 4. 生成并验证根因修复

漏洞确认后，修补还要满足两个条件：消除根因，并保留核心功能。Titanium 将为 CodeMender 等自动修补智能体提供推理能力，并接入开发工具和 CI/CD 流程，把模型输出变成可验证的修复流程。在 CWE-Bench v2 上，Google 报告 Titanium 达到领先的漏洞修补表现，但正文没有给出具体分数。

![Gemini Titanium 的 CWE-Bench v2 评测结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__cwe-bench-v2.gif)

> 图解：CWE-Bench v2 对应漏洞修补能力。完整防御效果还取决于补丁验证、开发工具集成和持续集成流程，不能只由模型分数决定。

### 5. 逆向分析恶意软件与混淆二进制

这是此前 Gemini 模型没有专门训练的三项新能力之一。逆向分析包括反编译复杂代码、分析恶意软件和混淆二进制，并支持深入威胁调查。Titanium 在 SRE-Bench 上取得 99.2% 的成功率。

![Gemini Titanium 的 SRE-Bench 逆向工程评测结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__sre-bench_2.gif)

> 图解：SRE-Bench 衡量逆向工程任务。Mandiant 的逐字节程序重建结果属于另一项实际测试，两者都反映逆向能力，但评测口径不同。

### 6. 从单点任务扩展到企业安全运营

Google 在大型网络靶场中训练 Titanium，让它既能模拟攻击者在真实网络中的弱点串联，也能执行告警分诊和事件调查。PostExploitBench 测试分段网络中的多主机横向移动，Titanium 登上公开排行榜首位，同时比 Neon 少用 40% 的工具调用。

在内部 Cyber Range Investigation 基准中，模型面对复杂模拟企业环境处理告警和调查事件，得分高于其他 Gemini 模型，工具调用比 Neon 少 16%。这里的收益不仅是步骤更少，也意味着自主安全运营可以更快完成。

![Gemini Titanium 的 PostExploitBench 评测结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__postexploitbench_1.gif)

![Gemini Titanium 的 Cyber Range Investigation 评测结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__cyber-range-investigation_1.gif)

> 图解：前者关注多主机横向移动，后者关注企业告警与事件调查。40% 和 16% 都是相对 Neon 减少的工具调用比例，对应不同任务。

### 7. 对 AI 系统本身开展红队测试

随着企业部署更多 AI 系统，提示注入和网络安全相关越狱也成为攻击面。Titanium 在两项内部基准中自主构造间接提示注入攻击和针对已做安全缓解系统的越狱，攻击成功率分别为 65.3% 和 58.4%。

这两个数字衡量的是红队攻击能力，数值高表示更容易暴露目标 AI 系统的弱点，并不表示 Titanium 自身容易被攻击。它自身的提示注入防护需要看下一节的安全评测。

![Gemini Titanium 的提示注入与网络越狱红队评测](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__red-team.gif)

> 图解：65.3% 对应提示注入红队测试，58.4% 对应网络安全越狱。两项均为内部基准的攻击成功率，用途是帮助组织提前找到 AI 系统防御缺口。

## 双用途能力需要同时评估攻击与防护

Titanium 沿用 Gemini 4 的安全栈，并增加定制保护和严格审查。Fairwind Beacon 仅向符合资格与安全标准的组织开放；针对化学、生物、放射和核威胁等严重危害的保护，以及反蒸馏保护，在整个技术栈中保持启用。网络滥用控制则可以在 Beacon 内针对获授权的安全测试进行配置。

提示注入是智能体安全中的具体问题：模型读取网页、文档或工具输出时，其中的不可信指令可能诱导它执行非预期操作。Titanium 在 Gray Swan Indirect Prompt Injection Benchmark 1.0 上的攻击成功率为 0.0%；在更困难的新版本 2.0 上，15 次尝试后的攻击成功率 ASR@15 为 0.3%，低于 Neon 的 2.3%，降低超过 7 倍。该指标越低越好。

![Gemini Titanium 的间接提示注入基准评测结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Advancing-frontier-cyber-defense-with-Gemini-Titanium/images/gemini-titanium__evals__indirect-prompt-injection-benchmark-v2-0.gif)

> 图解：0.3% 是基准 2.0 在最多 15 次攻击尝试下的 ASR@15，不能表述成所有真实场景中的绝对风险。它与 Titanium 作为红队模型时取得的攻击成功率衡量的是相反角色。

## 谁能使用，以及怎样进入现有流程

目前，部分网络安全合作伙伴和关键基础设施客户已经可以通过 Fairwind Beacon 使用 Titanium。随着部署推进，更多获选合作伙伴、政府机构和关键基础设施提供方将能通过 Gemini for business API 获得访问。价格为每百万输入 token 6 美元、每百万输出 token 30 美元。

未来数周，Titanium 还将进入 CodeMender，帮助 Beacon 合作伙伴大规模发现和修复复杂软件缺陷。Wiz 则会把它用于 Red Agent 扩展，包括 Web 渗透测试的群体智能体能力，以及免费保护关键基础设施的 Scan for Good 项目。Google 也表示，正在研究如何通过 CodeMender、Red Agent 等智能体，在 Beacon 之外安全扩大访问范围。

回到开头那个 15 分钟的攻击链案例，Titanium 最值得关注的地方，是它把发现线索、验证路径和推进修复放进了同一套模型能力中，并在真实代码库、授权云环境、隔离企业网络和安全运营任务里给出了具体结果。现阶段的主要证据仍来自 Google、合作伙伴和早期研究者，部分漏洞还在披露或验证中；对企业安全团队而言，合理路径是先确认 Fairwind 资格，再用自己的漏洞确认成本、补丁质量和调查耗时做受控评估，而不是只比较单项榜单分数。

> 本文参考自 [Advancing frontier cyber defense with Gemini Titanium](https://deepmind.google/blog/advancing-frontier-cyber-defense-with-gemini-titanium/)