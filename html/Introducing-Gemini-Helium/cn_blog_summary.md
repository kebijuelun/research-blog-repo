# Gemini Helium：默认档省四成输出Token，加速高频编程与智能体

在高频编程助手和多步智能体工作流中，成本往往取决于反复读写文件、调用工具和撤销多余修改的次数。12 月 18 日，谷歌发布 Gemini Helium，定价为每百万输入 Token 1.50 美元、输出 7.50 美元，支持 100 万 Token 上下文。官方称，默认思考档位下，Helium 达到 Gemini Hydrogen 的最高智能评分，输出 Token 用量减少 40% 以上，已陆续接入 Gemini API、AI Studio、Antigravity、Gemini 应用及搜索 AI Mode。

Helium 承接局部代码修改、缺陷修复等边界清晰的任务，也可在由 Gemini Neon 负责规划时充当并行子智能体。在 Code Arena: WebDev 榜单上，它以 1,755 分超过 Hydrogen 的 1,699 分，是前十中最快的模型。谷歌内部真实编程测试显示，相比 Hydrogen，其未请求操作减少超一半，重复读文件次数下降 54%，取消或回滚修改的比例降低 40%；medium 档预估成本下降 20% 至 30%，xhigh 档编程速度最高翻倍。

复杂任务仍不能放手。仓库级修 Bug 测试 SWE-sweep 中，Helium 在 xhigh 档配合 mini-SWE 拿到 9.1%（Hydrogen 为 5.3%），换用支持并行子智能体的 Antigravity CLI 后升至 18.9%（对照 13.5%），单任务成本更低，但通过率仍不足两成。内部安全编码测试 TrustyWebBench v1.8 中，7.5% 的得分虽远高于 Hydrogen 的 1.5%，仍不能省去安全审查。合作方 Continua AI 在 1,400 多个真实审查案例盲测中发现，低档位 Helium 的准确率和速度同时超过 Hydrogen，单次耗时 1.5 秒；Artificial Agency 则报告其在最轻量档位解出全部 Python 修 Bug 任务，工具调用合法率达 100%。

编程之外，Helium 在 Zapier AutomationBench v1.5 多步工作流中拿到 52.0%；在 256k 至 100 万 Token 的 GraphWalks 测试中，得分从 Hydrogen 的 58.5% 升至 86.8%。谷歌还应开发者反馈通过 API 重新引入 minimal 思考档位。xhigh 档位的 Agent Arena Index 上，Helium 得分 1,284（Hydrogen 为 1,265），任务中位完成时间缩短 43%，单任务中位成本 1.25 美元，低于相近更大竞品的约 2.42 美元。安全方面，Gray Swan 间接提示词注入基准 2.0 经 15 次攻击尝试，其攻击成功率仅 1.3%，低于 Hydrogen 的 3.7%。

回到高频任务的成本问题，凭借低 Token 消耗、低回滚率与 1.50/7.50 美元定价，Helium 值得编程和自动化团队立刻测试；它也成为 Gemini 应用中谷歌新智能体的默认模型。建议先用 minimal 或 low 档位跑通路由与高频子任务，把中高档位留给复杂调试，并统计自身业务的取消率与工具调用合法率。需注意，上述数据多来自谷歌内部测试与定向合作方评估，复杂仓库修复与安全编码仍有待独立第三方验证。

> 本文参考自 [Introducing Gemini Helium](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/)