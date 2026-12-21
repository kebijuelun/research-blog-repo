# Gemini Titanium：打通漏洞发现、利用验证与修复

370 多个智能体小时没有发现严重问题，换用 Gemini Titanium 后，Wiz 的 Red Agent 在单个授权目标的一次运行中只用 15 分钟，就从 JavaScript 隐蔽路由出发，绕过内部代理白名单，获得未授权云访问。这组对比点明了 Google DeepMind 于 2026 年 12 月 16 日发布这款模型的价值：把漏洞发现、利用验证、修复、逆向、渗透测试和安全运营串成完整任务。

## 真实任务给出了什么证据

Chrome 安全团队将 Titanium 接入 CodeMender，在 Chromium 多进程 C++ 代码库中，发现的已验证漏洞数量是同级竞争模型的 5 倍，其中包括 140 个未知漏洞；补丁质量优于其他受测领先模型的案例占比高于 97%。这些结果属于该团队的代码库与流程。

Mandiant 在隔离演练中报告，Titanium 逐字节重建了独立程序的近 99.05%，上一代 Google 模型低于 1%；面对 9 台计算机、多域网络和 37 个漏洞，它从零权限出发，两小时内完成所有已知提权路径。SecOps 七项基准中，真实客户告警准确率为 85.2%，模拟根因分析为 79.9%，速度是此前最高分模型的 2.3 倍以上。

Google 还向五位研究人员及团队开放 48 小时早期访问，参与者报告了 100 多个零日漏洞，均在走负责任披露流程。Justin Gardner 称，曾让其他前沿模型停滞数周的问题在两小时内全部解决；其他团队也报告了严重漏洞和可用利用。不过，这些属于短期使用反馈，漏洞细节尚未展开，并非独立复现实验。

能力评测进一步对应这条流程：SEC-bench Pro 复杂漏洞发现为 92.2% 的 pass@1；ExploitBench PLUS 中，对已知 Chrome JavaScript 引擎漏洞的任意代码执行成功率为 63.5%；SRE-Bench 逆向工程成功率为 99.2%。在 WebExploitBench v1.2 和 Google 内部渗透测试基准上，它比 Gemini 4 Neon 高 14.6 个百分点。不同任务与评分口径不能合并为统一提升幅度。

## 能力越强，访问越受约束

强大能力也带来滥用风险。Fairwind Beacon 只向经额外审查的关键基础设施运营方、盟友政府及获授权的红队和安全研究服务商开放，并采用更严格治理与安全控制。Titanium 在 Gray Swan 间接提示注入基准 2.0 上的 ASR@15 为 0.3%，低于 Neon 的 2.3%；这不代表真实场景零风险。每百万输入、输出 token 的价格分别为 6 美元和 30 美元。

回到开头的 15 分钟攻击链，Titanium 最值得关注的是发现、验证与修复能否连成生产流程。现有证据主要来自 Google、合作伙伴和早期研究者，部分漏洞仍在披露或验证中；企业应先确认 Fairwind 资格，再用自己的漏洞确认成本、补丁质量和调查耗时做受控评估。

> 本文参考自 [Advancing frontier cyber defense with Gemini Titanium](https://deepmind.google/blog/advancing-frontier-cyber-defense-with-gemini-titanium/)