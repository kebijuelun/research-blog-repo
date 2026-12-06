# AutoGen：用多智能体对话编程，重构 LLM 应用开发

单个 LLM 调用像一个反应很快但缺乏深思的"直觉系统"，遇到复杂任务就容易翻车。微软研究院与宾州州立大学等机构的这篇论文给出了一个系统性的解法：**AutoGen**——一个开源的多智能体对话框架，让开发者通过"会聊天的智能体"来构建各种 LLM 应用。核心思路只有一句话：把复杂的应用工作流统一抽象成多个智能体之间的**对话**。效果有多硬？仅用最基础的两个内置智能体，AutoGen 在 MATH 数学基准全量测试集上就拿到 **69.48%** 的准确率，而裸 GPT-4 只有 55.18%；在 OptiGuide 编码场景中，核心工作流代码从 430 多行缩减到 100 行，用户交互次数平均减少 3-5 倍。

## 为什么需要多智能体对话

LLM 正在成为构建智能体（Agent）的核心组件——它们能推理、会用工具、能适应新观察。但单个智能体在面对日益复杂的任务时力不从心。此前的工作已经发现，多个智能体协作可以鼓励发散思维、提升事实性和推理能力、并提供"护栏"式的互相校验。

既然多智能体有前途，下一个问题就是：**如何支撑五花八门的应用**？论文的洞察是，用"多智能体对话"（multi-agent conversation）来实现这件事，背后有三条理由：

1. **反馈能力**：GPT-4 这类为对话优化的 LLM，擅长在聊天中吸收反馈并持续改进，因此智能体之间可以通过对话互相提供推理、观察、批评和验证；
2. **能力互补**：单个 LLM 通过不同的 prompt 和推理配置就能展现出很广的能力谱，不同配置的智能体对话，可以把这些能力以模块化、互补的方式组合起来；
3. **任务分解**：LLM 在任务被拆成简单子任务时表现更好，多智能体对话天然支持这种"分解—整合"的过程。

但要真正落地一个通用框架，必须回答两个关键问题：

- **智能体怎么设计**，才能做到能力强、可复用、可定制，且适合多智能体协作？
- **对话接口怎么统一**，才能容纳千差万别的交互模式——单轮还是多轮、静态拓扑还是动态拓扑、人类如何参与、用自然语言还是代码来控制流程？

这两个问题答不好，框架的适用范围和通用性都会大打折扣。AutoGen 正是围绕它们给出了自己的答案。

![AutoGen 总览](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Enabling-Next-Gen-LLM-Applications-via-Multi-Agent-Conversation/figures/autogen_landing_full.png)

> 图解：AutoGen 框架总览。（左）智能体是可对话的、可定制的，后端可以是 LLM、工具、人类，或它们的组合；（上中）智能体之间通过对话解决任务；（右）可以组成群聊，人类也可以在环；（下中）框架支持灵活的对话模式。

## 核心设计一：可对话、可定制的智能体

AutoGen 的第一个核心概念是 **Conversable Agent（可对话智能体）**。它是一个具有特定角色的实体，能够收发消息、维护基于消息历史的内部上下文，并且可以被配置出不同的能力组合。三种基本能力可以像积木一样拼装：

- **LLM 驱动**：利用先进 LLM 的角色扮演、基于对话历史的隐式状态推断、提供和吸收反馈、写代码等能力；框架还通过增强的 LLM 推理层提供结果缓存、错误处理、消息模板等工程特性；
- **人类驱动**：人可以通过"人类后端"的智能体参与对话，在特定轮次被征询输入——而且参与频率和条件都是可配置的，甚至可以选择跳过；
- **工具驱动**：通过代码执行或函数调用（function calling）来使用工具，比如默认的 user proxy 智能体可以直接执行 LLM 建议的代码。

这套设计的聪明之处在于：框架内置了两个开箱即用的子类——**AssistantAgent**（AI 助手，后端是 LLM）和 **UserProxyAgent**（人类代理，后端是人/工具，负责征询人类输入、执行代码）。两者一搭配，就是一个能"写代码→执行→反馈→修 bug"的自动排错闭环，无需任何额外开发。而每个智能体都被做成"conversable"的——能接收、响应、回复消息——这使得它们天然适合多智能体协作，也充分利用了 GPT-4 这类模型"边聊边改"的强项。

## 核心设计二：对话编程（Conversation Programming）

光有智能体还不够，还需要能"编排"它们的对话。AutoGen 把这个编程范式称为 **Conversation Programming**，包含两个要素：

- **计算（computation）**：智能体为生成回复所采取的动作，全部围绕对话展开——收到消息后生成回复，回复本身又成为后续对话的消息（除非满足终止条件）；
- **控制流（control flow）**：谁来给谁发消息、何时计算，都是对话内容的函数，由对话驱动，而不是由一个额外的中央控制器来指挥。

![对话编程示意](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Enabling-Next-Gen-LLM-Applications-via-Multi-Agent-Conversation/figures/autogen_all.png)

> 图解：用 AutoGen 编写多智能体对话的方式。（上）内置智能体拥有统一的对话接口且可定制；（中）一个双智能体系统的开发代码示例，包含自定义回复函数；（下）程序运行时两个智能体自动对话的过程——assistant 写出 matplotlib 画股票图的代码，user proxy 执行后把结果反馈回去。

支撑对话编程的有两组机制：

**1. 统一接口 + 自动回复（auto-reply）机制。** 每个智能体都有统一的 `send/receive` 和 `generate_reply` 接口。一旦收到消息，智能体就自动调用 `generate_reply` 并把回复发回给发送方，直到满足终止条件。开发者只需要写好注册好的回复函数、发起对话，对话流就自然展开——不需要一个专门的"控制平面"模块。这是一种去中心化、模块化的工作流定义方式。

**2. 自然语言与编程语言的混合控制。** 这是我认为全文最有洞察力的部分。控制流可以用三种方式编程：

- **自然语言控制**：通过 system message 指挥 LLM 智能体。比如内置 AssistantAgent 的默认系统消息会教它"如果执行结果报错就修复并重写代码""任务全部完成时回复 TERMINATE 以终止程序"；
- **编程语言控制**：用 Python 指定终止条件、人类输入模式、工具执行逻辑、最大自动回复轮数等；
- **双向切换**：可以在自定义回复函数里调用一次 LLM 推理，实现"代码控制→自然语言控制"的跳转；也可以通过 LLM 提议的 function call，实现"自然语言→代码控制"的跳转。

此外，框架还支持**动态对话流**：智能体可以在自定义回复函数里临时发起与第三个智能体的对话，或者由 LLM 自己决定是否调用某个会引入新智能体的函数。更复杂的多人群聊则由内置的 `GroupChatManager` 主持——动态选择下一个发言者，再把消息广播给所有成员。

## 六大应用实战：一个框架撑起六种截然不同的系统

AutoGen 用六个应用展示了这个框架的灵活性。这些应用的选择标准分别是：真实世界相关性、问题难度、以及创新潜力。

![六大应用](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Enabling-Next-Gen-LLM-Applications-via-Multi-Agent-Conversation/figures/app_horizontal_6.png)

> 图解：基于 AutoGen 构建的六个应用及其对话模式——A1 数学解题、A2 多智能体编码（OptiGuide）、A3 在线决策（ALFWorld）、A4 检索增强问答、A5 动态群聊、A6 对话式国际象棋。对话拓扑从双智能体、三智能体到动态群聊各不相同，体现了框架的灵活性。

![四项基准结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Enabling-Next-Gen-LLM-Applications-via-Multi-Agent-Conversation/figures/math_plot.png)
![检索问答结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Enabling-Next-Gen-LLM-Applications-via-Multi-Agent-Conversation/figures/ret_plot.png)
![ALFWorld结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Enabling-Next-Gen-LLM-Applications-via-Multi-Agent-Conversation/figures/alfworld_plot.png)
![OptiGuide安全结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Enabling-Next-Gen-LLM-Applications-via-Multi-Agent-Conversation/figures/safeguard.png)

> 图解：A1–A4 四个应用的性能对比。（a）数学解题：AutoGen 开箱即用即取得最有竞争力的成绩；（b）检索问答：交互式检索机制显著提升表现；（c）ALFWorld：引入 grounding agent 的三智能体系统明显优于两智能体版本；（d）OptiGuide：多智能体设计在需要安全审查的编码任务上明显优于单智能体。

### A1：数学解题——开箱即用就打赢商业产品

数学是检验框架的好场景。Scenario 1 中，开发者直接复用两个内置智能体（AssistantAgent + UserProxyAgent）就搭出了自主解题系统：assistant 生成 sympy 代码，user proxy 自动执行并把结果反馈回去。在 MATH 数据集 120 道 level-5（最难）题目和全量 5000 题测试集上，与 Multi-Agent Debate、LangChain ReAct、ChatGPT + Code Interpreter、ChatGPT + Wolfram 插件、AutoGPT 等方案对比，AutoGen 都是成功率最高的——全量测试集准确率 69.48%，GPT-4 裸调只有 55.18%。

附录里的案例对比很能说明问题：同一道根式化简题，LangChain ReAct 和 ChatGPT + Code Interpreter 都只返回小数近似值（题目要求精确根式），Wolfram 插件明明返回了正确答案 ChatGPT 却选错了，AutoGPT 则卡在代码不打印结果、反复重试无果；而 AutoGen 一轮对话就给出了 `5*sqrt(42)/27`。

Scenario 2 展示人在环（human-in-the-loop）解题：只需把 `human_input_mode` 设为 `ALWAYS`，就能在一道所有系统三次尝试全部失败的平面方程难题上，通过人类分步提示，三次全部解出。Scenario 3 更进一步，让**多个真人用户**参与对话——学生与自己的 assistant 解题，解不出来时 assistant 通过 function call 自动求助"专家"，专家带着自己的 assistant 回复后再把结果传回学生。搭建这个系统只需要写几行 `ask_for_expert` 函数代码。

### A2：检索增强的代码生成与问答

检索增强（RAG）是缓解 LLM 知识局限的实用手段。AutoGen 实现的 Retrieval-Augmented Chat 包含两个智能体：检索增强版 User Proxy 内置向量数据库（SentenceTransformers 嵌入），负责文档分块、检索；检索增强版 Assistant 基于问题和上下文生成答案。

这个应用贡献了一个很妙的新特性——**交互式检索（interactive retrieval）**。当检索到的上下文里没有答案时，assistant 不会直接说"我不知道"，而是回复"UPDATE CONTEXT"，触发 user proxy 自动取下一批最相关的文档块再试。在 Natural Questions 数据集上的实验显示，约 19.4% 的问题会触发这种上下文更新，而这部分问题正是靠这个机制挽回的。

![检索增强对话](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Enabling-Next-Gen-LLM-Applications-via-Multi-Agent-Conversation/figures/app_retrievechat.png)

> 图解：Retrieval-Augmented Chat 的工作流。User Proxy 先把文档切块存入向量库；收到问题后检索相关块发给 Assistant；Assistant 生成代码或文本回答；若信息不足则回复 "UPDATE CONTEXT" 请求更多上下文，对话持续直到得到满意答案。

代码生成场景更能体现价值：让系统"用 FLAML 做分类任务并用 Spark 并行训练"。FLAML 的 Spark 相关 API 是 2022 年 12 月才加入的，不在 GPT-4 训练数据里，裸 GPT-4 会编造一个不存在的 `spark` 参数；而 RAG 版本提供了最新文档作为上下文后，正确生成了 `use_spark` 和 `force_cancel` 参数的代码。

### A3：文本世界中的在线决策——三智能体 beats ReAct

ALFWorld 是一个模拟家庭环境的文本交互式决策基准，一个任务往往需要 40 步以上的探索。AutoGen 先实现了一个两智能体系统（assistant 提计划、executor 执行动作），性能与 ReAct 持平。但两智能体系统有个典型毛病：缺乏物理世界常识，比如"得先找到并拿起物体，才能检查它"，于是反复犯同一个错误、陷入死循环。

解法是框架模块化设计红利的直接体现：**再加一个 grounding agent**。当系统连续三次输出相同动作（出现死循环苗头）时，这个 grounding agent 就注入关键常识，把系统拉出错误循环。结果在 134 个未见任务上，三智能体系统平均成功率 69%，比 ReAct 的 54% 高出 15 个百分点；best-of-3 设置下 77% 对 66%。在 pick（抓取）和 look（查看）类任务上提升尤其明显。

![ALFWorld三智能体设计](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Enabling-Next-Gen-LLM-Applications-via-Multi-Agent-Conversation/figures/app_alfchat.png)

> 图解：ALFWorld 的两种设计。（左）两智能体：assistant 建议下一步动作，executor 在环境中执行并反馈；（右）三智能体：增加一个 grounding agent，在需要时向 executor 提供常识性事实（如"必须先拿到物体才能检查它"）。

### A4：多智能体编码（OptiGuide）——430 行变 100 行

OptiGuide 是一个为供应链优化问题写代码、解读优化结果的系统。用户问"如果禁止从供应商 1 运货到烘焙厂 2 会怎样？"，Commander 智能体负责协调：Writer 编写并解释代码，Safeguard 审查代码安全性（防止信息泄露、恶意代码），审查通过后 Commander 才真正执行代码，再让 Writer 解释结果。一旦 Safeguard 亮红灯或执行报错，问题被带着日志退回 Writer 重写，如此循环直到解决或超时。

![OptiGuide工作流](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Enabling-Next-Gen-LLM-Applications-via-Multi-Agent-Conversation/figures/app_optiguide.png)

> 图解：基于 AutoGen 重新实现的 OptiGuide。Commander 接收用户问题并协调 Writer 与 Safeguard；Writer 负责写代码和解读结果，Safeguard 负责安全检查，Commander 执行代码；阴影圆圈表示可能重复多轮的步骤。

数字最能说明收益：

- 核心工作流代码从 **430+ 行降到 100 行**（4 倍节省）；
- 用户研究中，ChatGPT + Code Interpreter 平均每题耗时 **4 分 35 秒**，OptiGuide 只要**约 1.5 分钟**，节省约 3 倍用户时间；
- 在 5 个 OptiGuide 应用、2000 个问题上统计，用户需要输入的 prompt 次数减少 **3.03x–4.88x**；
- 消融实验（100 个安全/不安全各半的编码任务）显示，多智能体设计在识别不安全代码的 F-1 分数上，比"一个智能体既写代码又做安全审查"的单智能体方案高 **8%（GPT-4）和 35%（GPT-3.5-turbo）**。

这个对比很值得玩味：单个智能体同时当"coder"和"审查员"，容易自己给自己放水；拆成 Writer 和 Safeguard 两个角色后，审查者以对抗姿态独立检查，安全性显著提升。这印证了"生成者—批评者"分工的价值。

### A5：动态群聊——会自己选发言人的群

现实协作不总是按固定顺序轮流发言。AutoGen 原生支持**动态群聊**：所有智能体共享同一上下文，由 `GroupChatManager` 循环执行三步——动态选择下一个发言人、收集其回复、广播给全员。发言人选择用的是角色扮演式 prompt。

在 12 个人工构造的复杂任务上（例如"如果我在过去 30 天最低价买入 200 股 AAPL、最高价卖出，赚多少钱？把结果存到文件"），四智能体群聊（user proxy + 工程师 + 评论员 + 代码执行器）相比两智能体系统明显更强：GPT-4 下群聊成功 11/12，两智能体只有 9/12，任务式（非角色扮演）选发言人的群聊只有 8/12。群聊还大幅减少了 LLM 调用次数和"无法终止"的失败。

![两智能体 vs 群聊](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Enabling-Next-Gen-LLM-Applications-via-Multi-Agent-Conversation/figures/two-agent-vs-group-chat.png)

> 图解：同一任务下（a）两智能体对话与（b）群聊的对比。群聊以更顺畅的对话成功解决了任务，而两智能体对话陷入重复最终以失败告终。

### A6：对话式国际象棋——聊天还能下棋

最后一个应用展示了框架的"娱乐向"潜力：每个玩家是一个智能体，后端可以是 LLM、人类或两者混合；另设一个棋盘智能体（board agent）负责提供棋盘信息并校验每步棋是否合法——不合法就打回重下。玩家的每一步都是自然语言表达的，可以讲笑话、玩梗、角色扮演，AI 对 AI、人对 AI、人对人随时切换。

消融实验很有意思：去掉 board agent、只在 prompt 里写一句"你要确保双方走的都是合法棋步"，游戏很快就会因为非法走子而崩盘。这个例子直观地说明：**提示词里的"软约束"不如独立智能体执行的"硬校验"可靠**。工程上，board agent 与玩家 agent 的聊天互相不可见，消息管理也因此干净简单。

![对话式国际象棋](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Enabling-Next-Gen-LLM-Applications-via-Multi-Agent-Conversation/figures/app_chess.png)

> 图解：对话式国际象棋支持的多种场景——AI/人类 vs AI/人类。board agent 维护游戏规则，为玩家提供棋盘信息；玩家与 board agent 之间全部用自然语言交流。

### 附赠：MiniWoB++ 网页操作——52.8% 接近专用 SOTA

附录里还有一个浏览器操作任务（MiniWoB++）的演示：assistant 负责决策网页动作（点击、输入），executor 负责在浏览器里执行并返回反馈。这个两智能体系统 MiniWobChat 在 49 个任务上成功率 52.8%，仅比专为该基准设计的 SOTA 方法 RCI 低 3.6%；若按 0.1 的成功率容差计算，两种方法打平的任务数量相同。而 Auto-GPT 因为缺乏扩展性，连准确接入这个基准都做不到。

## 与现有工作的对比：差别在"通用基础设施"

论文把相关工作分为单智能体系统（AutoGPT、ChatGPT+、LangChain Agents、Transformers Agent）和多智能体系统（BabyAGI、CAMEL、Multi-Agent Debate、MetaGPT）。关键区别在于：单智能体系统不支持协作；多智能体系统中，CAMEL 和 Multi-Agent Debate 只支持静态对话模式、不原生支持工具执行，MetaGPT 是特定场景（软件开发）的专用方案而非通用框架。

| 维度 | AutoGen | Multi-Agent Debate | CAMEL | BabyAGI | MetaGPT |
|---|---|---|---|---|---|
| 通用基础设施 | ✓ | ✗ | ✓ | ✗ | ✗ |
| 对话模式 | 灵活（静态+动态） | 静态 | 静态 | 静态 | 静态 |
| 可执行代码 | ✓ | ✗ | ✗ | ✗ | ✓ |
| 人类参与 | 聊天/可跳过 | ✗ | ✗ | ✗ | ✗ |

> 表格说明：与最相关的多智能体系统的差异对比。AutoGen 是唯一同时具备通用基础设施定位、灵活对话模式、代码执行能力和灵活人类参与机制的框架。

## 实战建议与未来方向

论文还给出了一组实用的使用建议，对想上手的开发者很有参考价值：

1. **优先用内置智能体**：AssistantAgent + UserProxyAgent 的组合已经能解决很多问题；
2. **从简单的对话拓扑起步**：先用双智能体或群聊，后续通过 function call 扩展更多智能体；
3. **优先复用内置回复函数**，再考虑自定义；
4. **开发时先让人类全程在环**（`human_input_mode='ALWAYS'`），验证 prompt、发现 corner case 后再切换到全自动模式；
5. **不必事事用多智能体**：单向流水线任务可以交给 LangChain、LlamaIndex 等；其他库的好工具也可以包装成 AutoGen 智能体的后端。

未来方向上，作者点名了几个开放问题：如何为给定任务设计最优的多智能体工作流（几个智能体、什么角色、如何交互，目前没有一个通吃答案）；如何构建能力更强的智能体（光会角色扮演、不会执行工具的智能体，如 CAMEL 的教训所示，是不够的）；以及规模扩大后如何追踪调试、如何防止级联失败和失控行为、如何保持有效的人类监督。

## 总结

- **核心抽象**：AutoGen 把复杂 LLM 应用统一为"多智能体对话"，两大支柱是可对话、可定制的 conversable agent，和以对话为中心的计算+控制流的 conversation programming；
- **混合控制**：自然语言（prompt）与编程语言（Python 代码）可以互相切换地编程对话流程，这是框架灵活性的关键来源；
- **实证充分**：数学解题 69.48% vs GPT-4 的 55.18%；ALFWorld 加 grounding agent 提升 15%；OptiGuide 代码量 430→100 行、交互减少 3-5 倍；群聊、RAG、象棋、网页操作各有斩获；
- **设计启示**：角色拆分（Writer/Safeguard、决策/执行/常识）不仅是工程洁癖，更能实质提升安全性与成功率——"软提示约束"不如"独立智能体硬校验"；
- **局限与展望**：最优多智能体拓扑仍无定论，全自动对话的安全护栏（防失控、防级联失败、人类监督）有待系统研究。

作为多智能体框架的奠基性工作之一，AutoGen 的价值不止于一个库，更在于它把"对话"确立为思考和构建 LLM 应用的一等公民范式——后来的许多 Agent 框架设计都能看到它的影子。

> 本文参考自 [AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation](https://arxiv.org/abs/2308.08155)