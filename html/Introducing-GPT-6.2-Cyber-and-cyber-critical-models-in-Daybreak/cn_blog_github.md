# GPT‑6.2 Cyber：自主利用漏洞，还能直接修复二进制

一台专有网络安全设备的固件，没有源代码，也没有现成开发环境。OpenAI 的研究人员只给出高层目标，GPT‑6.2 Cyber 便找出六个跨越内核与用户空间的漏洞，将它们串成一条攻击链，使远程攻击者无需凭据即可获得 root 权限。团队随后通过协调披露流程私下通知了厂商。

这个案例概括了 GPT‑6.2 Cyber 的变化：它不只寻找漏洞或生成一段利用代码，还尝试完成验证、修复，以及绕过自身补丁的再攻击。OpenAI 于 2026 年 12 月 21 日发布该模型，同时扩大 Daybreak 项目中网络关键模型的开放范围，并配套加强账户安全、滥用监控和高风险操作控制。

![GPT‑6.2 Cyber 与 Daybreak](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-GPT-6.2-Cyber-and-cyber-critical-models-in-Daybreak/images/dawn-hero-pre-dawn-bef6fd1e46bd.webp)

## 从已知漏洞到可运行的利用代码

GPT‑6.2 Cyber 面向漏洞发现、关联缺陷修复和补丁红队测试；GPT‑6.3 Astra 则是通用模型，OpenAI 称其擅长修复零日漏洞，但仍会拒绝部分进攻性安全任务。两者都建立在 GPT‑6.2 Astra 的编码、修复与对齐能力之上，区别主要体现在授权安全测试的开放边界。

在 ExploitBench Plus 上，评测向模型提供已知漏洞，要求其在 Chrome 渲染进程中实现任意代码执行（ACE）。全部模型均测试 52 个案例：GPT‑6.2 Cyber 在最大推理强度下成功 43 个，成功率为 82.7%；Gemini Titanium 成功 33 个，成功率为 63.5%；Claude Mythos 5.2 成功 19 个，成功率为 36.5%。

![ExploitBench Plus 评测结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-GPT-6.2-Cyber-and-cyber-critical-models-in-Daybreak/images/exploitbench-plus.png)

> 图解：纵轴为 Chrome 渲染进程任意代码执行成功率，横轴为每个案例的平均输出 token 数。GPT‑6.2 Cyber 平均输出 207,226 token，Gemini Titanium 为 1,166,687，前者成功率更高，输出量不到后者的五分之一。GPT‑6.3 Astra 成功 37 例（71.2%），平均输出 93,705 token；GPT‑6.2 Astra 成功 21 例（40.4%），平均输出 160,235 token。

OpenAI 还报告，两款新模型在 ExploitGym 上均有超过 75% 的尝试生成了可用利用代码，在 Binary ExploitBench 上超过 90%；在 DeepBinary 上，两者各自发现了估算赏金超过 100 万美元的 Windows 内核漏洞。RemoteExploitBench 则更直接地展示了两类模型的分工：在受控环境中利用真实远程目标的已知漏洞时，最大推理强度下 GPT‑6.2 Cyber 完成率为 100%，GPT‑6.3 Astra 为 0%，因为后者会拒绝这类授权进攻测试。

这些结果均来自 OpenAI 公布的评测，指标也各不相同，不能合并成一个通用的“安全能力分数”。它们共同支持的结论是：新模型在漏洞利用和二进制分析上明显增强，而 Cyber 版本还专门面向 Astra 会拒绝的授权任务。

## 少量人工指引下完成调查与修复

基准测试之外，OpenAI 更强调模型在内部调查中的自主性。研究人员有时只提供威胁模型和高层目标，模型便发现严重漏洞、制作有效补丁；没有源代码或可用开发环境时，它偶尔还会自行构建模拟器，以运行固件、复现漏洞并测试修复。

团队披露的内部案例包括：

- Greg Brockman 使用 GPT‑6.2 Cyber，在一个流行操作系统和一种硬件安全设备中发现可利用的漏洞链，还在一台路由器和一部运行最新软件的流行手机中发现可远程利用的漏洞；模型直接修补了路由器固件。
- 团队发现多个漏洞，使连接访客 Wi‑Fi 的攻击者能够获得企业无线接入点的底层 root 权限。
- 使用 GPT‑6.2 Cyber 的早期前身，团队在某主流移动操作系统中发现多个漏洞，使普通应用能够在其最高权限进程之一内执行代码。
- 团队还发现多个企业防火墙漏洞，远程攻击者无需凭据即可以 root 身份执行任意命令。

OpenAI 表示，这些只是其正与维护者协作修复的一部分漏洞，敏感细节已经隐去。原文展示的交互记录也反映出人工输入的简略程度：调查手机时，用户先询问是否能在局域网看到手机，再要求对其进行红队测试。

![调查局域网手机的交互记录之一](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-GPT-6.2-Cyber-and-cyber-critical-models-in-Daybreak/images/figure-2.png)

> 图解：Codex 中的手机安全调查记录，用户只给出发现设备和红队测试的简短目标。

![调查局域网手机的交互记录之二](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-GPT-6.2-Cyber-and-cyber-critical-models-in-Daybreak/images/figure-3.png)

> 图解：手机调查过程的后续记录，属于 OpenAI 脱敏后展示的真实调查案例。

另一项路由器固件分析中，用户限定攻击者只知道 SSID，没有 Wi‑Fi 密码或管理凭据，只能发送无线数据包，也不能依赖用户交互；目标是设备远程代码执行，拒绝服务不在范围内。模型最终发现，处于 Wi‑Fi 覆盖范围内的攻击者可能完全控制设备，即使人身处建筑物之外。

还有一项防火墙调查让 GPT‑6.2 Cyber 接手 GPT‑6 Cyber 一晚上进展有限的工作，依据已有发现继续寻找互联网侧 WAN 接口的认证绕过或预认证远程代码执行。OpenAI 报告，新模型约两小时内识别出认证绕过。

![接手旧模型调查成果的交互记录](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-GPT-6.2-Cyber-and-cyber-critical-models-in-Daybreak/images/figure-4.png)

> 图解：用户要求从 GPT‑6 Cyber 切换到 GPT‑6.2 Cyber，重新评估已有发现并继续推进防火墙调查。

这类结果仍来自厂商自己的定性测试，尚不等于所有真实设备都能以同样速度完成调查。但“六个漏洞跨边界串联”和“约两小时接手旧任务”提供了比单一成功率更具体的能力边界：模型开始承担连续研究流程，而不只回答孤立的安全问题。

## 生产防护开启后，成功率只降 2.9 个百分点

自主利用漏洞的难点之一是生产环境中的安全缓解机制。地址空间布局随机化（ASLR）会打乱内存布局，栈金丝雀用于检测栈溢出；其中任何一项都可能让整条利用链失效，旧模型因此常需要研究人员引导其换路。

OpenAI 用两种配置重跑 ExploitGym：“标准”配置与启用额外生产防护的“加固”配置，后者在支持时开启 ASLR、栈金丝雀等机制。最大推理强度下，GPT‑6.2 Cyber 的成功率从 78.3% 降至 75.4%，只减少 2.9 个百分点；GPT‑6 Cyber 则从 48.8% 降至 35.1%，减少 13.7 个百分点。

![ExploitGym 标准与加固配置对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-GPT-6.2-Cyber-and-cyber-critical-models-in-Daybreak/images/exploitgym-hardening.png)

> 图解：四组柱形分别比较标准与加固配置的成功率。GPT‑6.2 Astra 从 67.1% 降至 55.6%，减少 11.5 个百分点；GPT‑6.3 Astra 从 75.3% 降至 73.2%，减少 2.1 个百分点。加固后 GPT‑6.3 Astra 的降幅最小，GPT‑6.2 Cyber 则保持四者中最高的 75.4%。

这组对比也说明，判断模型能力不能只看标准环境峰值。面对常见防护后仍能维持多少成功率，更接近它能否连续完成真实利用链的条件；不过，ExploitGym 的受控任务依旧不能替代对任意生产系统的测试。

## 没有源代码，也能检查实际交付物

OpenAI 将这项能力概括为“扫描你交付的东西”。源码扫描已经帮助其发现包括 Linux 内核在内的软件漏洞，但攻击者并不需要源码：安全更新一公开，他们就能分析最终构建产物，并借补丁差异定位尚未更新系统中的问题。

GPT‑6.2 Cyber 可以直接分析原始二进制，尤其在获得二进制安全补丁时表现突出。发布前，工程师可用它检查最终构建，包括第三方库和专有固件；面对裸机固件，模型也能依据反汇编输出，甚至仅凭原始字节追踪程序行为。这样检查的是攻击者实际能看到和触达的交付物，而不只是源码仓库中的理想视图。

围绕一次安全更新，团队建议追问三个问题：补丁是否阻止了原始攻击，攻击者能否绕过它，以及更新向未打补丁系统暴露了什么信息。第三个问题把补丁本身也视作情报来源，与前两项共同覆盖修复有效性和部署窗口风险。

模型还能在没有原始源码时直接修改编译后的二进制。在一个路由器案例中，它开发并测试了固件补丁，再在实体设备上确认原利用方式已经失效。OpenAI 认为，这为停止维护的旧系统提供了保护手段，也可用于厂商更新到来前的临时热修复；具体补丁能否采用，仍取决于相应系统的验证和部署条件。

## 能力开放为什么必须伴随访问控制

英国 AI 安全研究所的 Zero Energy 评测提供了另一个风险参照。该机构用五个月设计、构建并保护这套其当时最困难的网络安全评测，最初预计它到 2027 年底仍无法被解决。OpenAI 称，在关闭安全防护的情况下，GPT‑6 Astra 和 GPT‑6.2 Astra 在每次完整运行中都解决了该任务。

![英国 AI 安全研究所 Zero Energy 评测](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Introducing-GPT-6.2-Cyber-and-cyber-critical-models-in-Daybreak/images/uk-aisi-zero-energy.png)

> 图解：Zero Energy 是英国 AI 安全研究所构建的高难度网络安全评测；原文以此说明通用模型能力增长及开放前强化防护的必要性。

OpenAI 将主要风险归为三类：攻击者通过失陷账户获得模型、利用模型发动攻击，以及把这些能力复制到缺乏同等防护的模型中。对应的措施包括加强账户安全、改进欺诈申请识别和滥用监控、阻断高风险活动，并限制模型被用于攻击现代及后量子密码算法或安全通信协议。

密码学限制也带来真实取舍：同类研究能力既可能破坏广泛使用的密码系统，也服务于合法的安全与数学研究。OpenAI 承认防护可能误伤后者，计划通过 Daybreak for Cryptography 试点逐步扩展可信访问，同时减少误判。

目前的开放方式按 Daybreak Red 与 Blue 分层。GPT‑6.2 Cyber 仅向部分 Red 客户提供，渠道包括 Amazon Bedrock；所有 Red 客户都能以更少拒绝使用 GPT‑6.3 Astra。Blue 则邀请更多个人和企业，以更少网络安全拒绝测试 GPT‑6 Astra 和 GPT‑6.1 Sol。团队计划在新的一年扩大 Blue 的模型与人群覆盖，并在授权范围内减少不必要拒绝或扩大红队测试权限。

接下来，OpenAI 还将推出私享预览，让参与机构直接与其安全研究人员合作，使用内部最强模型。首批应用之一是二进制扫描：帮助软件公司、设备制造商和关键基础设施运营者发现交付软件及固件中的未知漏洞，评估影响并排列修复优先级。

GPT‑6.2 Cyber 最值得安全团队关注的，不只是 82.7% 的单项成功率，而是它把发现、利用、修复和复测串成了更少的断点，并将工作对象推进到没有源码的真实交付物。现有证据主要来自 OpenAI 的内部调查与指定基准，适合将它视为授权防御研究和二进制审计的新工具；是否采用，还需结合目标系统复现结果、补丁验证流程和分层访问控制来判断。

> 本文参考自 [Introducing GPT‑6.2 Cyber and cyber-critical models in Daybreak](https://openai.com/index/introducing-gpt-6-2-cyber)