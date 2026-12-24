# Security Oversight Agent：在智能体行动前拦截提示注入攻击

智能体读到的下一段文字，可能既是资料，也是攻击命令。网页、文档或代码仓库中都能藏入恶意指令，诱导智能体滥用自身权限，把数据发出去，或者运行未授权代码。传统聊天机器人主要生成回答，自主智能体却会执行命令、读取外部内容、访问文件，并在多步工作流中连续行动，因此一次误判可能直接变成真实操作。

Google DeepMind 为此给出了一个执行时防御方案：让安全监督智能体在行动发生前检查具体操作，用代码完成多数决策，只在需要时调用 AI 处理针对性判断，同时接入 Google 安全工具并持续追踪会话状态。常规操作静默通过，检测到威胁时按设计自动阻断；向陌生网站发送数据、删除未保存工作等高风险操作，则会按设计暂停请求批准，或者直接停止。

![安全监督智能体文章头图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Real-time-security-oversight-for-autonomous-AI-agents/images/kUVpw55Dm7-iES1xhx5BoQ51vs8v6ElJzMcknYCQSeLqk2XEhX9gf6dfgutvrTdFu0DAj5RfVpC3-KAruhlGx10blRmFWYAxJOdAg9kdz3q8yMql-w1440-h810-n-nu.jpg)

> 图解：这套方案把 AI 推理、经典安全规则和 Google 安全生态工具组合起来，审查对象是智能体即将执行的动作，而不只是输入提示和最终输出。

## 攻击变少了，正常工作也要继续

Google DeepMind 目前发布的是早期评估和技术白皮书，但系统已经承担了真实流量：它保护着 Google 内部数千万次在线开发者操作，并已开始向 Google Antigravity 的 Auto 模式个人用户初步开放，首批覆盖运行命令、访问网页链接等关键动作；Gemini 应用中的代码执行也已纳入初步部署。

团队报告的结果分别来自在线部署、对抗测试和第三方评估。它们的测试对象与基线不同，适合放在一起观察安全性和可用性两个维度：

- **相比纯 AI 监控器，攻击穿透约少 4 倍。** 当对抗智能体使用外部开源攻击框架直接攻击系统时，攻击得手的频率约为纯 AI 监控方案的四分之一。
- **第三方测试中，成功攻击近 3 倍减少。** Gray Swan AI 对使用 Gemini 3.8 Flash 的智能体进行了评估；加入安全监督智能体后，与既有防护措施单独运行时相比，成功的提示注入攻击数量约降至三分之一。
- **面对自动化红队，成功攻击减半。** 测试基于 Google DeepMind 近期的红队研究，由多组 AI 智能体协作构造间接提示注入攻击；加入监督机制后，针对目标智能体的成功攻击减少了一半。
- **在线工作流中的打断较少。** Google 内部在线工作流中，近 99% 的操作无需中断即可通过。

这些数字并不意味着所有场景都能获得相同幅度的提升，但它们展示了一个明确的工程目标：降低攻击成功率的同时，避免把每次正常操作都变成安全确认弹窗。对需要长时间自主完成任务的智能体，这一点与安全拦截本身同样重要。

## 它只是多层防御中的一层

在引入安全监督智能体之前，Google 已按照其 AI Control Roadmap 建立了多层防护，包括模型级安全措施、跨多个层级的 AI 监控、隔离与沙箱、数据防泄漏策略，以及身份和访问控制。不同产品会依据自身架构采用不同组合。

![AI 智能体多层防御信息图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Real-time-security-oversight-for-autonomous-AI-agents/images/88g1ia1tiOULBM1TVgxga7VNO9LtL5acTRFZRAEB3_GOVrute497PuPGRQl_-OauH0rUlG4yV7JF85z1__Nn9auV8r3SbGgEeMl227UkmG03DDBMmBk-w1440.jpg)

> 图解：防御体系从下到上覆盖基础设施安全、模型对齐与安全防护、智能体级保护，以及账户安全；账户层还包括威胁情报和安全运营。

![安全监督智能体在多层防御中的位置](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Real-time-security-oversight-for-autonomous-AI-agents/images/P2_xao8dkXp8ndiYyiRwOrFnrklJHJLzP2rPOEHLjAA675HNP0Hse6j0R1uFhsSvhWNkbAzqVAs31PzNiVPWYsRsQ8eXe1dKKliEj-_v91CitZA9ZQ-w1440.jpg)

> 图解：智能体级保护包含行为监控和安全监督智能体。此次工作强化的是这一层，用来发现和阻断高风险动作，同时减少不必要的打断。

这样的分层也限定了它的职责。模型对齐、沙箱和访问控制仍各自处理不同风险，安全监督智能体负责在行动前增加一道主动检查，并让人在关键决策上保留控制权。

## 多数判断交给代码，AI 按需参与

固定安全规则擅长处理定义清楚的风险，面对开放式动作却难以穷举；单独的 AI 监控器能更灵活地推理，但可能犯错，在长任务中丢失上下文，也可能被隐藏指令误导。Google DeepMind 的应对方式是把安全决策拆开：多数判断由确定性代码完成，AI 只处理需要推理的特定任务，从而降低端到端依赖单个大型 AI 监控器所带来的误判和规避风险。

一项拟执行动作进入系统后，会先经过确定性检查，再按需交由大语言模型评判，并执行其他补充检查。持续状态追踪为这些检查提供上下文，最终形成三类裁决：允许（Allow）、询问（Ask）或拒绝（Deny）。

![安全监督智能体混合评估流程图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Real-time-security-oversight-for-autonomous-AI-agents/images/NuTOlD-fOZBnzxjWGU-MwLugYd5hre3hUJChBjx9aN7WyXCL2bP-Iwogp3Cy8BG9HW1PJazANj7wA3Z-zC-eaxyglCXcETxBgzu04GV2TEJiQYA6ib4-w1440.jpg)

> 图解：拟执行动作依次接受确定性检查、按需调用的 LLM-as-judge 和额外检查，持续状态追踪贯穿评估过程，最后得到允许、询问或拒绝的结果。

![包含持续状态追踪的混合安全评估流程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Real-time-security-oversight-for-autonomous-AI-agents/images/tiX1lE-qNZHc4Jwd4DlgYrsikU1Ac6sQcMuvh1QmYJlb73sk9riQ875nU-KtCV2CHDdyMR8w9cN3tXcKxlNMmh9FAeueQ4YaCSVS-gMc6nhc4KHLyMs-w1440.jpg)

> 图解：混合评估把基于代码的判断与选择性 AI 推理放在同一条决策链路中，高风险动作可以停在执行之前，而不是等造成后果后再审查日志。

外部安全工具补上了规则与模型之外的已知威胁信息。例如，系统可以调用持续更新的 Open Source Insights，在已知恶意代码运行前帮助阻断它。会话内文件和数据的来源追踪，则用于识别跨多个步骤展开的攻击；同一套检查也能帮助防止误删项目文件、运行难以撤销的命令等日常失误。

## 关注执行点，也保留防御边界

这套设计最值得关注的部分，是把安全检查落到命令执行、链接访问、代码运行和数据外发等具体动作上，并用状态追踪连接多步行为。评估智能体安全方案时，可以据此检查三个实际问题：系统能看到哪些真实动作，哪些判断由确定性规则完成，以及高风险操作如何交还给人批准。

现有证据支持的是“减少成功攻击、降低正常流程中断”，并非彻底消除提示注入。Google DeepMind 也明确表示，没有单一防护措施能阻止所有攻击，这仍是活跃的研究方向。接下来，团队会逐步扩大其在 Google Antigravity 和 Gemini 应用中的覆盖范围；完整架构、基准结果和开放研究问题则收录在技术白皮书中。

> 本文参考自 [Bringing real-time security oversight to AI agents](https://deepmind.google/blog/bringing-real-time-security-oversight-to-ai-agents/)