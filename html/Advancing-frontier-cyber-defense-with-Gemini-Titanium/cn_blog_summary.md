# Gemini Titanium：从漏洞挖掘到修复的端到端网安模型

在 Wiz 的一次授权渗透测试中，Gemini Titanium 从 JavaScript 文件里一条隐藏路由入手，绕过内部代理白名单，拿到未认证的云资源访问权限，单次运行仅花 15 分钟；此前的智能体在同一目标跑了 370 多个小时，关键漏洞发现数仍为零。这解释了谷歌 DeepMind 在 2026 年 12 月 16 日推出 Titanium 的原因：把漏洞发现、利用验证、渗透测试、补丁修复、逆向、安全运营和 AI 红队测试串成自动化防御链。

## 真实环境与基准证据

在真实工作流中，Chrome 团队用 CodeMender 测试 Chromium 多进程 C++ 代码库，报告 Titanium 发现的已验证漏洞数是同类竞品的 5 倍（含 140 个未知漏洞），超 97% 案例的补丁质量优于其他受测主流模型。Mandiant 的隔离实验中，它逐字节重建了独立程序近 99.05% 的内容（此前模型不足 1%）；在含 9 台计算机、横跨多域、预埋 37 个漏洞的网络里，从零权限起步两小时内走通所有已知提权路径。5 位研究员在 48 小时测试中，也用它在互联网关键系统上报告了 100 多个零日漏洞。

基准方面，谷歌报告 Titanium 在 SEC-bench Pro 漏洞发现上取得 92.2% 的 pass@1 新高；ExploitBench PLUS 的 Chrome 任意代码执行率为 63.5%；黑盒渗透测试比 Gemini 4 Neon 提升 14.6 个百分点；PostExploitBench 以比 Neon 少 40% 的工具调用登顶；内部提示词注入与网络越狱红队测试的攻击成功率分别为 65.3% 和 58.4%。

## 高门槛开放与限制

由于攻防能力重叠，模型未直接公开，而是置于新设的 Fairwind Beacon 层级，仅向通过审查的关键基础设施运营方、盟国政府及授权红队开放。它基于 Gemini 4 安全栈，默认开启 CBRN 防护与反蒸馏；在 Gray Swan 提示词注入基准 2.0 上，15 次尝试的攻击成功率（ASR@15）为 0.3%，低于 Neon 的 2.3%。目前部分合作伙伴已可通过 API 使用，定价为每百万输入 token 6 美元、输出 30 美元，后续将接入 CodeMender 等工具。

回到开头的 15 分钟案例，Titanium 的价值在于把“发现线索—组合绕过—验证影响—生成补丁”这条依赖资深工程师的链路变成自动化流程。不过，文中数据均来自谷歌及合作方早期测试，模型尚未全面开放；普通团队更现实的路径是关注 CodeMender、Wiz Red Agent 与 Google SecOps 的后续集成。

> 本文参考自 [Advancing frontier cyber defense with Gemini Titanium](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-titanium-frontier-cyber-defense/)