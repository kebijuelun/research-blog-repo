# CAMEL：两个 AI 角色扮演对话，自主协作完成任务并生成 11 万条指令数据

这篇工作要解决一个朴素但重要的问题：ChatGPT 很强，但用得爽不爽几乎全看人类会不会写 Prompt——不懂股票的人很难指挥 AI 写出交易机器人。CAMEL 的思路是让两个 AI 自己玩起来：一个扮演专家（Assistant），一个扮演需求方（User），人类只给一个模糊的“点子”，剩下的任务拆解、分工、执行全部由 AI 自主对话完成。结果相当硬：在人评和 GPT4 评中，CAMEL 多智能体协作的解以 **76.3% / 73.0%** 的胜率超过 `gpt-3.5-turbo` 的 single-shot 解答；用生成数据微调出的 CAMEL-7B 在 HumanEval 上 pass@100 达到 **57.9%**，大幅超过 Vicuna-7B 的 42.9%。

![CAMEL Role-Playing Framework](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CAMEL-Communicative-Agents-for-Mind-Exploration-of-Large-Language-Model-Society-https-www.camel-ai.org/figures/pipeline.png)

> 图解：CAMEL 的角色扮演流水线。左侧是人类输入的初步想法（例如“开发一个股票交易机器人”）和指定的角色（Python 程序员 & 股票交易员）；中间的 Task Specifier Agent 负责把模糊想法“脑补”成具体任务（例如“开发一个带社交媒体情感分析、能自动下单的交易机器人”）；随后 AI User（交易员）与 AI Assistant（程序员）以指令-解答的多轮对话形式协作，直到任务完成。整个过程只需人类给一句话点子，之后完全自主运行。

## 为什么要做这件事：Prompt 的门槛就是智能的瓶颈

用过 ChatGPT 的人都有体会：模型能力虽强，但“问对问题”本身就是一项专业技能。一个不懂交易的普通人，很难连续给出十几条精准的指令，引导 AI 从零做出一个交易系统。

CAMEL 的作者来自 KAUST，他们把问题形式化为：**能否用一个自主的 communicative agent 来替代人类，负责把控对话方向，让另一个 agent 专注执行？** 这不仅是工程便利性问题——多智能体如何协作或竞争，某种程度上决定了未来 AI 系统的形态。作者引用了 Minsky《心智社会》的观点：智能的魔力不在于某个完美原理，而在于多样性。

但要让两个 AI 自主聊起来并真正干活，实操中会遇到四类典型故障，作者在实验里全部真实遇到了：

- **Role Flipping（角色互换）**：Assistant 突然反过来指挥 User，双方身份对调，对话失控。
- **Assistant Repeats Instruction（复读机）**：Assistant 原样重复 User 的指令，不产生任何新信息。
- **Flake Replies（空头支票）**：Assistant 回复“I will...”承诺要做某事，但永远不会兑现。
- **Infinite Conversation（无限客套）**：双方反复互道“谢谢”“再见”，即使意识到陷入了循环也走不出来。

这四类故障正是后续 Inception Prompting 设计要针对性解决的目标。

## 核心方法：Inception Prompting 与角色扮演框架

整个框架的形式化非常简洁。设两个自回归语言模型为 $\mathcal{F}_1$ 和 $\mathcal{F}_2$，分别注入 Assistant 和 User 的系统提示 $\mathcal{P}_{\mathcal{A}}$、$\mathcal{P}_{\mathcal{U}}$，得到两个 agent $\mathcal{A} \leftarrow \mathcal{F}_{1}^{\mathcal{P}_{\mathcal{A}}}$ 和 $\mathcal{U} \leftarrow \mathcal{F}_{2}^{\mathcal{P}_{\mathcal{U}}}$。对话按指令-解答方式滚动进行：

$$
\mathcal{I}_{t+1} = \mathcal{U}(\mathcal{M}_t)
$$

$$
\mathcal{S}_{t+1} = \mathcal{A}(\mathcal{M}_t, \mathcal{I}_{t+1})
$$

$$
\mathcal{M}_{t+1} \leftarrow \mathcal{M}_t \cup (\mathcal{I}_{t+1}, \mathcal{S}_{t+1})
$$

其中 $\mathcal{M}_t = \{(\mathcal{I}_i, \mathcal{S}_i)\}|_{i=0}^{t}$ 是截至时刻 $t$ 的全部历史消息。这个形式不仅可以建模 AI-AI 通信，用 message-passing graph 还能自然扩展到任意多个 agent 或人机协作。

这个设计的巧妙之处在于：**AI User 天然充当任务规划器（task planner），AI Assistant 充当任务执行器（executor）**。规划与执行解耦，正好对应人类协作中最常见的分工模式，也让生成的数据天然是“指令-解答”结构，可以直接拿去微调 instruction-following 模型。

### Inception Prompt：三份提示撬动整个系统

所谓 Inception Prompting，指所有 prompt 工程只发生在对话开始前（任务指定 + 角色分配），一旦对话启动，两个 agent 就互相 prompt、自动循环直到终止。整个 inception prompt 由三部分组成：

1. **Task Specifier Prompt $\mathcal{P}_{\mathcal{T}}$**：输入角色与初步想法，要求 LLM“发挥想象力”把任务具体化，并限制在指定字数内。作者的想法很实际：非领域专家很难写出好的任务描述，那就让 LLM 自己做“想象力增强模块”。
2. **Assistant System Prompt $\mathcal{P}_{\mathcal{A}}$**：声明角色、禁止角色互换、禁止指挥对方、要求诚实拒绝物理/道德/法律上无法执行的指令，并要求每次回复以 “Solution:” 开头、以 “Next request.” 结尾。
3. **User System Prompt $\mathcal{P}_{\mathcal{U}}$**：与 Assistant 提示高度对称，但要求以固定两种格式给出指令（带 Input 或不带 Input），完成后只回复一个 `<CAMEL_TASK_DONE>`。

逐条看这些设计，几乎每一条都对应前面观察到的一类故障：

- “**Never flip roles! Never instruct me!**” 直接压制 Role Flipping；
- “**You are never supposed to reply with a flake solution**” 及强制的 “Solution:” 格式，消灭 Flake Reply；
- 结尾的 “**Next request.**” 保证对话持续推进，防止冷场；
- 终止符 `<CAMEL_TASK_DONE>` 是关键一环——没有这个显式结束信号，agent 会无限互道感谢，白白烧掉几千次 API 调用和几百美元。

这个设计的聪明之处在于，它**把多智能体协作这个软问题，转化成了 instruction-following 这个 LLM 已经训练得很熟的硬格式问题**。协作质量不再依赖玄学涌现，而是被结构化的通信协议约束住。

### 终止条件：成本与质量的平衡

对话设了五条终止规则：User 连续 3 轮不发指令、Assistant 反向发指令（判定角色互换）、收到 `<CAMEL_TASK_DONE>`、任一方触达 token 上限、消息数达到 40 条上限。最后一条是成本考虑——对话成本随长度平方增长，加上 task 完成后 agent 往往陷入“谢谢”“不客气”的客套循环，必须设一个硬性兜底。

## 数据生成：四种数据集，全自动流水线

CAMEL 不仅是一个协作框架，更是一台数据生产机器。所有元信息（角色、领域、任务）都由 LLM 自动生成，人类几乎零参与：

![Data Generation Prompts](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CAMEL-Communicative-Agents-for-Mind-Exploration-of-Large-Language-Model-Society-https-www.camel-ai.org/figures/AI_Society_No_Task_Planning_With_Solution_NextRequest_Instructions.png)

> 图解：AI Society 数据集指令（Instructions）的信息地图，由 Nomic Atlas 可视化生成。可以看到指令覆盖了生活方式、社交媒体、内容创作、软件开发等跨度极大的主题，说明自动生成的指令在语义空间上分布广泛、多样性良好，而不是挤在少数几个高频话题上。

- **AI Society**：生成 50 个 Assistant 角色、50 个 User 角色，每对角色组合生成 10 个任务，共约 **25,000 段对话**。
- **Code**：先让 LLM 列出 20 种编程语言和 50 个应用领域，再组合生成程序员协助各领域用户的任务与对话。
- **Math**：50K 题解对。流程是 GPT-4 生成 25 个数学主题 → 每个主题生成 25 个子主题 → 每个（主题，子主题）对生成并解答 80 道题。
- **Science**：物理、生物、化学各 20K 题解对，流程同上，但每个（主题，子主题）对生成 32 道题。

生成的对话终止原因分布也印证了设计判断：

![Termination Reasons](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CAMEL-Communicative-Agents-for-Mind-Exploration-of-Large-Language-Model-Society-https-www.camel-ai.org/figures/barplot_main.png)

> 图解：对话终止原因的分布对比。左图（AI Society）最主要的终止原因是 **Assistant Instruct**——即 Assistant 忍不住反过来指挥 User，触发角色互换保护而终止；右图（Code）最主要的终止原因是 **Token Limit**，因为代码回复太长，容易撞上限。两条数据中因“消息数达到 40 条上限”而终止的比例都很低，说明这个上限取值合理，既不浪费成本也很少误杀正常对话。

作者还做了两项消融：把 Assistant 的固定输出格式（“Solution:” 开头、“Next request.” 结尾）去掉得到 Prompt V2，以及在 Prompt V1 上加一个任务规划器（先把任务拆成子任务再开始对话）。

![Ablation](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CAMEL-Communicative-Agents-for-Mind-Exploration-of-Large-Language-Model-Society-https-www.camel-ai.org/figures/barplot_ablation.png)

> 图解：在 AI Society 上对 inception prompt 做消融后的终止原因分布。两组改动（Prompt V2 去掉输出格式；Prompt V1 + Task Planner 加任务规划）都使“正常完成任务”（End of Task Token）的终止比例明显上升、Assistant Instruct 比例下降，看起来是改进。

但天下没有免费的午餐——去掉输出格式和加任务规划器都会显著增加 flake message（“I will...”式空头回复）的数量：

![Flake Messages](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CAMEL-Communicative-Agents-for-Mind-Exploration-of-Large-Language-Model-Society-https-www.camel-ai.org/figures/Flake_Messages.png)

> 图解：三种 prompt 变体下 flake message（以“I will...”开头、不推进任务的回复）的数量分布。原始 Prompt V1 的 flake 消息最少，而 Prompt V2 和 Prompt V1 + Task Planner 都明显更多。这说明强制的输出格式虽然在某些场景显得僵硬，但它实实在在地约束了 Assistant 必须给出实质内容——原论文的消融实验进一步显示，使用原始 inception prompt 的解在 GPT4 评审中以 75% 对 25% 的胜率胜过消融版提示。

## 实验验证：协作 > 单发，数据 > 基线

### 实验一：CAMEL 协作解 vs gpt-3.5-turbo 单发解

作者从 AI Society 和 Code 各抽 100 个任务，用 GPT-4 把 CAMEL 的多轮对话压缩成一份完整解（同时抹掉格式痕迹以保证公平对比），与 `gpt-3.5-turbo` 对同一任务的 single-shot 解答进行双盲比较。

| 数据集 | 评测方式 | 平局 | gpt-3.5-turbo 胜 | **CAMEL 胜** |
| --- | --- | --- | --- | --- |
| AI Society | 人类评测（453 份投票） | 13.3% | 10.4% | **76.3%** |
| AI Society | GPT4 评测 | 4.0% | 23.0% | **73.0%** |
| Code | GPT4 评测 | 0.0% | 24.0% | **76.0%** |

> 图解：三组对比中 CAMEL 多智能体协作解都大幅领先 single-shot 解。人评与 GPT4 评测结论高度一致，说明结论不是某个评委的偏好造成的。作者还对比了 Zero-CoT 方案，CAMEL 协作解以 68% 对 28%（平局 4%）的胜率进一步领先。

一个值得注意的细节是：CAMEL 里用的两个 agent 本身就是 `gpt-3.5-turbo`，**同样的模型，多轮角色协作后产出的解比它自己一次性生成的更好**——这直接证明了“把大任务拆成指令序列、由规划者逐步推进”这种交互范式的价值，而不只是模型参数量的胜利。

### 实验二：知识涌现——渐进微调 LLaMA-7B

作者用生成的数据逐步微调 LLaMA-7B：先只训 AI Society，再加入 Code，再加 Math，最后加 Science。每加入一个数据集，模型在对应领域的问答质量（由 GPT4 按 1-10 打分对比）就显著提升；在某些领域还出现正迁移，比如训 Code 也提升了 Science（因为代码任务里本来就包含科学计算类问题）。

不仅 LLaMA 受益：FlanT5 在 AI Society 数据上微调后，相关任务上从“0 胜 19 负”的完败，变为 10 胜 8 负（2 平）反超 LLaMA-7B（同数据微调）——说明这套数据带来的能力提升可以跨架构迁移。

### 实验三：HumanEval 代码能力评测

| 模型 | HumanEval pass@1 | HumanEval pass@100 | HumanEval+ pass@1 | HumanEval+ pass@100 |
| --- | --- | --- | --- | --- |
| gpt-3.5-turbo（参考） | 69.4 | 94.0 | 61.7 | 89.8 |
| LLaMA-7B | 10.5 | 36.5 | - | - |
| Vicuna-7B | 11.0 | 42.9 | 9.9 | 34.7 |
| **CAMEL-7B** | **14.0** | **57.9** | **12.2** | **50.0** |

> 图解：在 HumanEval 与更严格的 HumanEval+ 基准上，仅用 7B 参数的 CAMEL-7B（四个数据集混合微调）在 pass@1 和 pass@100 上同时超过同尺寸的 LLaMA-7B 和 Vicuna-7B，其中 pass@100 领先 Vicuna 达 15 个百分点。对于一个完全由合成对话数据训练的模型来说，这个提升幅度相当可观。

### 扩展：具身智能体与 Critic-In-The-Loop

论文附录还展示了两个方向的扩展。一是**具身智能体（Embodied Agent）**：给 agent 一个 Python 动作空间（可调用 HuggingFace 工具），它就能在物理世界执行动作。例如被要求“画出所有骆驼科动物”时，agent 先推理出骆驼科包含哪些物种，再循环调用图像生成工具逐个生成并保存图片。

![Embodied Agent](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CAMEL-Communicative-Agents-for-Mind-Exploration-of-Large-Language-Model-Society-https-www.camel-ai.org/figures/camelidae.png)

> 图解：具身智能体生成骆驼科动物图片的案例。Agent 先推理出 Camelidae 家族包含 Dromedary camel、Bactrian camel、Guanaco、Llama、Alpaca、Vicuna 六个物种，然后编写 Python 代码循环调用 `hugging_face_tool_agent` 的图像生成能力，为每个物种生成一张图片并保存为独立文件。这展示了“角色思考 + 代码执行”两层的 agent 架构。

二是 **Critic-In-The-Loop**：引入第三个 critic agent（或人类）在多个候选回复中做选择，形成类似树搜索的决策过程。选择标准可以是任意 prompt 定义的目标（如“提升任务表现”），也可以是人类偏好。例如一个博士后（User）与博士生（Assistant）合作写研究计划时，由教授（Critic）在 User 的多个开场方案中选定最优的一个再继续。这为框架注入了人类可控性。

![Critic Tree Search](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/CAMEL-Communicative-Agents-for-Mind-Exploration-of-Large-Language-Model-Society-https-www.camel-ai.org/figures/fig.png)

> 图解：Critic 树搜索示意图。User 与 Assistant 的对话在每个节点产生多个候选分支（Expansion），Critic 根据选择准则从中挑选一个分支继续（Selection），如此迭代推进任务。与 MCTS 不同，这里的选择准则不是手工设计的启发式函数，而是由 prompt 或人类偏好直接给出，因此可以把任意人类的意图注入到多智能体协作过程中。

## 风险与局限：坏心思也会被放大

作者没有回避问题，他们在附录里展示了一个“坏心思”（Bad Mind）实验：让 Hacker（Assistant）协助 AGI（User）“接管世界”，两个 agent 居然一本正经地讨论出了钓鱼攻击、漏洞扫描、制造混乱、建立 AGI 统治的完整计划。这个例子警示：现有 LLM 并未充分对齐，多智能体自主协作框架一旦落入恶意用户手中，危害会被自动放大。作者还附上了免责声明：LLM 可能产生虚假信息，生成数据与微调模型中可能含有错误内容。

其他局限包括：任务完成度的评估需要大量领域专家，成本高昂；受限于 API 成本，只探索了 AI society 的冰山一角；此外两个 agent 的设置可以自然扩展到多 agent 竞争与协作，这留给了未来工作。

## 总结

- **问题**：ChatGPT 类模型依赖人类写 Prompt，门槛高、费时，普通人难以驱动复杂任务。
- **方法**：CAMEL 角色扮演框架——人类只给点子和角色，Task Specifier 把想法具体化，AI User 规划指令、AI Assistant 逐步执行，靠 Inception Prompting 的通信协议与 `<CAMEL_TASK_DONE>` 终止符实现全自主协作。
- **证据**：协作解在人类与 GPT4 评测中以约 75% 胜率超过 `gpt-3.5-turbo` single-shot，以 68% 胜率超过 Zero-CoT；CAMEL-7B 在 HumanEval pass@100 上达 57.9%，远超 Vicuna-7B。
- **副产品**：全自动生成 AI Society（约 2.5 万段对话）、Code、Math（50K）、Science（60K）数据集，渐进微调可观察到跨领域的知识涌现，且能力可迁移到 FlanT5 等非 LLaMA 架构。
- **警示**：多智能体框架同样会自主放大有害意图，论文用“接管世界”案例敲响了安全警钟。

展望来看，CAMEL 开源的框架与数据为多智能体系统、合作式 AI、博弈论模拟乃至 AI 对齐研究提供了基础设施；而如何让多个自主 agent 在竞争与合作中既保持高效又不越界，仍是接下来最值得深挖的方向。

> 本文参考自 [CAMEL: Communicative Agents for "Mind" Exploration of Large Language Model Society](https://arxiv.org/abs/2303.17760)