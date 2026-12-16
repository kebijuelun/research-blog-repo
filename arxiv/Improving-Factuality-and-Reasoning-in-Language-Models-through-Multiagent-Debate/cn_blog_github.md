# Multiagent Debate：多实例互评互辩，提升大模型推理与事实准确性

大语言模型（LLM）在数学推理和事实问答中经常“一本正经地胡说八道”：单实例推理不仅容易产生幻觉，还可能在推理链中出现不合理的逻辑跳跃，直接影响模型的可靠性。这篇来自 MIT CSAIL 与 Google Brain 的工作提出了一种互补思路——**多智能体辩论（Multiagent Debate）**：让同一个 LLM 的多个实例（或不同模型）先独立作答，再互相阅读、批判并修正答案，经过多轮辩论收敛到共同结果。整个过程只需要黑盒调用模型，不依赖内部概率或梯度，且能与 Chain-of-Thought（CoT）正交叠加。在仅使用 3 个 Agent、辩论 2 轮的默认设置下，GSM8K 数学推理准确率从 77.0% 提升至 85.0%，MMLU 知识问答准确率从 63.9% 提升至 71.1%，国际象棋合法走子率更是从 29.3% 跃升至 45.2%。

![Multiagent Debate 在六大基准上的整体表现](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/accuracy_small.png)

> 图解：论文核心结果概览。作者在传统单实例推理（Single Agent）与多智能体辩论（Multi-Agent Debate）之间对比了六项任务的表现。前五大基准（算术、GSM8K、国际象棋走子合法性、MMLU、人物传记事实性）以准确率为指标，国际象棋走子最优性以归一化分数报告。可以看到，辩论机制在推理、事实核查与规则约束三类任务上均取得了稳定增益。

## 一、为什么需要“群体智慧”：从单模型自省到多智能体辩论

过去提升 LLM 推理与事实准确性的方法，大多围绕**单个模型实例**展开。例如零样本/少样本 Chain-of-Thought、中间草稿纸（Scratchpads）、验证器（Verifier）、让模型自我批判的 Reflection，以及通过多次采样取多数答案的 Self-Consistency。这些方法要么让模型“闭门造车”，要么只在最后对独立答案做简单投票，缺少推理过程中的交互与纠错。

作者从明斯基的《心智社会》（The Society of Mind）中获得启发：人类的严谨思考往往也像一场“内部辩论”。比如解一道边长为 3、4、5 的三角形面积题，你可以先用直角三角形公式算出结果，再用余弦定理估算内角 $\theta$ 交叉验证：

$$
S = \frac{1}{2} \times 3 \times 4 = 6, \qquad S = \frac{1}{2} \times 3 \times 4 \times \sin(\theta)
$$

两条路径结果一致时，置信度自然提高；结果不一致时，就需要回头审视各自的假设与推导。写人物传记时也是如此：多个来源一致的史实更可信，相互矛盾的地方则需要仔细比对、剔除或修正。

**多智能体辩论正是把这种“多路径交叉验证”显式化了。** 它与以往工作的关键区别在于：

- **对比 Reflection**：单模型自省容易陷入固有偏见，而多个独立实例能提供真正不同的视角和错误模式。
- **对比多数投票（Majority Voting / Self-Consistency）**：投票只是机械放大初始多数答案，无法处理开放式文本，也无法从“全员答错”中挽救出正确答案；辩论则利用语言本身作为交互媒介，在过程中融合推理。
- **对比 Irving 等人 2018 年的 AI Debate**：早期工作让 Agent 交替举证、由人类裁判判断安全性；而本文让 LLM 自己充当批判者与裁判，无需人工介入即可自主收敛。

> 博主点评：这个设计最聪明的地方在于“用生成代替投票”。自然语言本身就是一种高带宽的推理接口，让模型在上下文里看到别人的解题步骤并反驳，本质上相当于把多个独立的思维链拼进同一个上下文，而且不需要训练或访问模型内部参数。

解决了“为什么要辩论”之后，下一个问题就是：这套辩论流程具体怎么设计，又该如何防止模型过早“随声附和”？

## 二、核心方法：多智能体辩论如何运转

![多智能体辩论流程示意图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/fig2-2.png)

> 图解：多智能体辩论的两阶段流程。左侧为初始阶段（Initial Responses），多个 Agent 针对同一个问题独立生成带有推理过程的答案；右侧为辩论阶段（Debate），系统把其他 Agent 的回答汇总进各自的 Prompt，要求每个 Agent 核验他人观点并更新自己的答案。该过程可迭代多轮，直到所有 Agent 达成一致（Consensus）。

### 2.1 两阶段流程：独立作答与交叉质询

给定一个问题 $q$，整个生成过程可以分为两步：

1. **独立初始化**：$N$ 个 Agent（可以是同一个 LLM 的 $N$ 次采样，也可以是不同模型）在相同起始 Prompt 下独立生成初始回答 $r_i^{(0)}$。由于采样随机性，即便底层模型完全相同，初始答案和推理路径也会呈现多样性。
2. **多轮交叉辩论**：进入第 $t$ 轮（$t \ge 1$）时，将其他 Agent 上一轮的回答拼接进当前 Agent 的上下文，要求其在审视他人推理的基础上输出新答案 $r_i^{(t)}$：

$$
r_i^{(t)} = \text{LLM}\left(p_{\text{debate}} \oplus r_i^{(t-1)} \oplus \{r_j^{(t-1)}\}_{j \neq i}\right)
$$

其中 $\oplus$ 表示 Prompt 拼接。每一轮中，Agent 同时承担两个角色：**批判者**（检查其他回答是否有逻辑漏洞或事实错误）和**修正者**（吸收合理意见、修正自身错误）。当所有 Agent 输出一致，或达到预设轮数时，输出最终答案。

这套机制完全基于黑盒文本交互，因此可以直接套用在任何公开 API 模型上。同时，它与单模型提示技巧是正交的——论文在所有实验中都默认叠加了零样本 CoT。

### 2.2 收敛的艺术：用 Prompt 控制 Agent 的“固执程度”

从博弈论角度看，多智能体辩论并不保证收敛。但作者发现，经过指令微调或基于人类反馈的强化学习（RLHF）的模型往往非常“好说话”（Agreeable）：一旦看到别人的答案，很容易立刻放弃自己的判断，甚至盲目跟从错误答案。

为了控制收敛速度，作者设计了两类辩论 Prompt，通过措辞改变模型对自身答案与他人意见的权重：

| 诱导的辩论时长 | Prompt 模板（`[other answers]` 处插入其他 Agent 的回答） |
| --- | --- |
| **短辩论（Short，更快达成共识）** | "These are the solutions to the problem from other agents: [other answers] ** Based off the opinion of other agents**, can you give an updated response ..." |
| **长辩论（Long，更坚持己见）** | "These are the solutions to the problem from other agents: [other answers] ** Using the opinion of other agents as additional advice**, can you give an updated response ..." |

可以看出，长辩论 Prompt 将他人意见定位为“额外的参考建议”（additional advice），鼓励 Agent 更“固执”（Stubborn）地基于自身推理进行核查。

![辩论时长对最终性能的影响](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/debate_length.png)

> 图解：辩论时长与最终性能的关系。使用诱导更长辩论（即 Agent 更坚持自身判断）的 Prompt，虽然收敛到一致答案的速度更慢，但最终共识答案的准确率明显更高；而过于容易妥协的短辩论 Prompt 往往更早收敛，性能也相对较低。

![Prompt 对 Agent 共识达成速度的影响](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/consensus_agents.png)

> 图解：不同辩论 Prompt 下 Agent 之间达成共识的比例随轮次的变化。横轴为辩论轮数，纵轴为达成一致答案的 Agent 群体比例。鼓励模型更多采纳他人意见的短 Prompt 会让共识曲线快速上升；而鼓励独立核查的长 Prompt 前期共识较慢，却为更充分的错误排查留出了空间。

> 博主点评：这里揭示了一个很反直觉的细节——“快点达成一致”并不等于“达成正确答案”。在工程实践中，如果直接让模型互相评审，稍微不注意就会退化成“少数服从多数”的附和。适当保留每个 Agent 的批判性，才是辩论能够超越初始多数投票的关键。

## 三、实验验证（上）：推理能力全面提升

明确了方法后，作者围绕三个问题展开实验：辩论能否提升推理能力？能否改善事实准确性？哪些设计选择真正起作用？

所有主实验均使用 `gpt-3.5-turbo-0301`（ChatGPT），采用零样本设置和相同的起始 Prompt。除特别说明外，默认配置为**3 个 Agent、2 轮辩论**，基线包括：

- **Single Agent**：单实例直接生成答案。
- **Single Agent (Reflection)**：单实例先生成答案，再自我反思修正。
- **Multi-Agent (Majority)**：多实例独立生成，最后进行多数投票（仅适用于答案可比较的推理任务）。

### 3.1 数学推理：算术与 GSM8K

- **Arithmetic（算术）**：随机生成 100 道包含加减乘除的表达式题（由 6 个 0 到 30 之间的随机整数构成，例如 `12+15*21+0-3*27`），评估最终数值的准确率。
- **GSM8K（小学数学应用题）**：随机抽取 100 道题，要求模型逐步推理并以 `\boxed{answer}` 输出最终数值答案，评估提取答案的准确率。

| 方法 | Arithmetic 准确率（%）$\uparrow$ | GSM8K 准确率（%）$\uparrow$ | Chess 走子质量（$\Delta$PS）$\uparrow$ |
| --- | --- | --- | --- |
| Single Agent | 67.0 $\pm$ 4.7 | 77.0 $\pm$ 4.2 | 91.4 $\pm$ 10.6 |
| Single Agent (Reflection) | 72.1 $\pm$ 4.5 | 75.0 $\pm$ 4.3 | 102.1 $\pm$ 11.9 |
| Multi-Agent (Majority) | 69.0 $\pm$ 4.6 | 81.0 $\pm$ 3.9 | 102.2 $\pm$ 6.2 |
| **Multi-Agent (Debate)** | **81.8 $\pm$ 2.3** | **85.0 $\pm$ 3.5** | **122.9 $\pm$ 7.6** |

*注：多智能体结果均为 3 个 Agent、2 轮辩论。*

数据非常直观：Reflection 在算术上有小幅提升，但在 GSM8K 上反而比直接作答掉了 2 个百分点；而辩论在两项任务上分别比单 Agent 提升了 **14.8** 和 **8.0** 个百分点，且标准差更小，说明输出稳定性也更好。

![多智能体辩论解复杂数学题示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/result_math-3.png)

> 图解：多智能体辩论求解数学题的完整示例。第一轮中，不同 Agent 独立给出了错误的中间推导和最终答案；在辩论阶段，Agent 互相指出对方计算过程中的疏漏并重新核算，最终在第二轮收敛到了正确答案。这说明辩论并非只是“放大原本就会的答案”，而是能在全员初始答错时实现翻盘。

![多智能体辩论解 GSM8K 应用题示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/result_gsm-2.png)

> 图解：求解小学数学应用题（GSM8K）的辩论过程。初始阶段各 Agent 对题意的理解和计算步骤存在分歧，经过一轮交叉阅读与质询后，错误的路径被纠正，所有 Agent 在第二轮统一到了正确的数值答案。

![正确的 GSM8K 辩论完整示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/gsm-1.png)

> 图解：附录中展示的一次完整正确的 GSM8K 辩论。Agent 在后续轮次中不仅核对了其他实例的算式，还保留了原问题上下文进行对照，避免了被他人的错误步骤带偏。

### 3.2 策略推理：国际象棋走子预测

在更具策略性的任务上，作者使用了 300 局国际大师对局（PGN 格式），要求模型根据前 14 步棋谱预测白方的第 14 步最佳走法，并用 Stockfish（搜索深度 20）评估执行该走法后的相对兵分优势（Pawn Score，记为 $\Delta$PS）。

辩论取得了 **122.9** 的 $\Delta$PS，显著高于单 Agent 的 91.4 以及多数投票的 102.2。这表明多实例讨论不仅适用于有标准数值解的算术题，也能改善需要长程规划和局势评估的复杂决策。

![国际象棋走子辩论示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/result_chess.png)

> 图解：国际象棋走子预测的辩论示例。不同 Agent 针对当前棋局给出了不同的候选走法及理由，在辩论轮次中结合棋盘规则与局势互相质询，最终筛选出更合理且合法的下一步走法。

### 3.3 与 Chain-of-Thought 的协同效应

辩论会不会只是 CoT 的替代品？作者在有/无零样本 CoT 两种设置下对比了 GSM8K 的表现。

![辩论与 Chain-of-Thought 的协同作用](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/prompt_ablation_new.png)

> 图解：多智能体辩论与零样本 CoT 的消融对比。横轴为是否使用 CoT 提示，纵轴为 GSM8K 任务表现。无论是否开启 CoT，多智能体辩论都稳定优于单 Agent；而当两者结合（CoT + Debate）时，模型能够输出更详尽的推理过程供彼此批判，取得了最佳性能。

## 四、实验验证（下）：事实准确性与幻觉抑制

推理能力的提升之外，更值得关注的是事实准确性（Factuality）。由于开放式回答（如传记）无法直接进行多数投票，这一组实验主要对比 Single Agent、Reflection 与 Debate。

| 方法 | Biographies 准确率（%）$\uparrow$ | MMLU 准确率（%）$\uparrow$ | Chess Move Validity 准确率（%）$\uparrow$ |
| --- | --- | --- | --- |
| Single Agent | 66.0 $\pm$ 2.2 | 63.9 $\pm$ 4.8 | 29.3 $\pm$ 2.6 |
| Single Agent (Reflection) | 68.3 $\pm$ 2.9 | 57.7 $\pm$ 5.0 | 38.8 $\pm$ 2.9 |
| **Multi-Agent (Debate)** | **73.8 $\pm$ 2.3** | **71.1 $\pm$ 4.6** | **45.2 $\pm$ 2.9** |

这里最扎眼的现象是：**Reflection 在事实任务上表现很差**。在 MMLU 上，让模型自我反思反而让准确率从 63.9% 暴跌至 57.7%。这很可能是因为单模型在缺乏外部校验时，容易把原本正确的记忆“反思”成了错误答案；而多 Agent 辩论在三个任务上均显著超越了所有基线。

### 4.1 人物传记生成：新基准与事实核验

为了专门测试事实幻觉，作者构建了一个包含**524 位著名计算机科学家**的传记基准。实验中让模型生成要点式（Bullet-point）传记，并以维基百科提取的真实事实作为 Ground Truth，再让 ChatGPT 判断生成内容与每条真实事实是否一致（回答 yes、no 或 uncertain，统计非 uncertain 项中的匹配比例）。

作者坦诚地指出，这一评估指标虽然高效，但无法捕捉 Ground Truth 之外的虚构信息，只能用于衡量相对准确性。

![生成人物传记的辩论示意图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/result_bio.png)

> 图解：计算机科学家要点式传记的生成与辩论过程。面对同一位人物，不同 Agent 最初给出的出生年份、所属机构和贡献往往互相矛盾；经过交叉比对后，相互冲突或缺乏共识的事实被修正或剔除，最终保留下来的是跨实例一致性更高、也更准确的描述（图中仅展示前 3 条要点）。

![完整的人物传记辩论示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/biography.png)

> 图解：包含完整文本的传记辩论示例。尽管辩论后的传记在事实准确性上有所提升，作者仍观察到部分细节存在错误。这说明共识能过滤掉“模型自己都不确定”的幻觉，但无法凭空注入模型群体中完全不掌握的知识。

### 4.2 知识问答 MMLU 与国际象棋合法性

- **MMLU**：随机选取 100 道覆盖不同学科的四选一问题，评估选项准确率，辩论将其从 63.9% 提升至 71.1%。
- **Chess Move Validity**：采用 BIG-Bench 国际象棋状态追踪基准中最难的 `synthetic_short` 子任务（100 道题），要求模型给出指定棋子的合法目标格。单 Agent 仅有 29.3% 的合法率，辩论将其大幅拉升至 45.2%。

![MMLU 事实问答辩论示意图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/result_mmlu.png)

> 图解：MMLU 选择题的辩论过程。各 Agent 先独立给出选项及理由，随后将其他实例的推理作为参考进行交叉检查，原先因知识模糊而选错的 Agent 在辩论中修正了答案。

![完整的 MMLU 辩论示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/mmlu.png)

> 图解：完整的 MMLU 辩论记录。通过对比不同 Agent 对同一知识点的解释，模型能够识别出自身推理中的薄弱项，并在最终回答中给出更可靠的选项。

### 4.3 不确定性的“照妖镜”：易说服度作为置信度信号

为什么辩论能抑制幻觉？作者发现了一个非常有趣的现象。

![通过多答案分歧表达不确定性](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/result_tomas.png)

> 图解：多智能体分歧如何暴露模型的不确定性。当底层模型对某个事实不确定时，直接询问置信度往往会得到虚高的评价；但让多个实例独立生成时，它们会给出不同的事实答案。在辩论过程中，这种分歧迫使各 Agent 放弃不可靠的记忆，收敛到一个更准确的事实（尽管仍不保证 100% 正确）。

进一步分析表明：对于模型内部真正“确信”的事实（即多次采样答案高度一致），其他 Agent 很难说服它改变观点；而对于模糊、不确定的事实，Agent 之间极易产生分歧，并在辩论中倾向于修正或省略这些内容。

> 博主点评：“是否容易被说服”（Ease of Persuasion）其实是比“自报置信度”更靠谱的不确定性探针。单模型自评往往过度自信，而把模型放进一个有多样化答案的群体里，它对自己的知识边界反而有了更真实的体现。

## 五、深入剖析：哪些设计决定了辩论的上限

除了默认的 3 Agent、2 轮配置，作者还系统分析了扩展规模、上下文压缩以及异构模型组合的效果。

### 5.1 Agent 数量与辩论轮数

![增加 Agent 数量与辩论轮数的影响](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/debate_rounds.png)

> 图解：左图（a）固定辩论为 2 轮，增加参与辩论的 Agent 数量；右图（b）固定 3 个 Agent，增加辩论轮数。在算术任务上，随着 Agent 数量和辩论轮数的增加，准确率均呈现单调上升趋势。不过当轮数超过 4 轮后，性能基本趋于饱和，继续增加轮数带来的收益有限。

值得注意的是，当 Agent 数量达到 5 个或更多时，直接拼接所有回答会超出上下文窗口限制，此时作者先让 ChatGPT 对其他 Agent 的回答进行总结，再喂给当前 Agent。

### 5.2 上下文压缩：先总结再辩论

![对同伴回答进行总结的效果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/summarize.png)

> 图解：直接拼接（Concatenate）与先总结再拼接（Summarize）的对比。纵轴为任务表现。在 Agent 较多的场景下，先对其他 Agent 的观点做一次摘要压缩，不仅节省了上下文长度，最终准确率反而高于直接堆叠原始回答。

这个发现非常实用：总结相当于在每一轮做了一次信息去噪与结构化整理，让当前 Agent 能把注意力集中在核心分歧上，而不是被冗长的重复文本淹没。

### 5.3 异构角色与跨模型辩论

作者还探索了打破 Agent 同质性的两种玩法：

1. **差异化人设（Persona）**：在 MMLU 上，让不同 Agent 分别扮演教授（Professor）、医生（Doctor）和数学家（Mathematician），准确率从统一人设的 71.1% 进一步提升到了 **74.2%**。这说明通过 Prompt 制造视角多样性，可以挖掘出更多潜在收益。
2. **跨模型辩论（ChatGPT + Bard）**：在 20 道 GSM8K 题目上让 ChatGPT 和 Bard 互相辩论。单独测试时，Bard 解出 11 题，ChatGPT 解出 14 题；而两者辩论后共同解出了 **17 题**。在一个典型案例中，双方初始答案都是错的，但 ChatGPT 利用 Bard 给出的错误回答进行反向推导，最终得到了正确答案。

![ChatGPT 与 Bard 的跨模型辩论](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/result_gpt_bard.png)

> 图解：ChatGPT 与 Bard 之间的跨模型辩论示例。两个不同架构和训练数据的模型在同一问题上初始均回答错误，但在互相阅读对方解答并指出漏洞后，最终收敛到了正确结果。这证明辩论框架不挑底层模型，异构模型组合同样有效。

## 六、复现指南：各任务的 Prompt 模板

为了便于深度复现，作者在主实验和附录中使用了完全统一的两阶段 Prompt 结构。以下是各任务的核心模板（保留英文原文，`<...>` 为变量占位符）：

| 任务 | 阶段 | Prompt 模板 |
| --- | --- | --- |
| **Arithmetic** | 起始 | `What is the result of <expr>? Make sure to state your answer at the end of the response.` |
| | 辩论 | `These are the recent/updated opinions from other agents: <other agent responses> Use these opinions carefully as additional advice, can you provide an updated answer? Make sure to state your answer at the end of the response.` |
| **GSM8K** | 起始 | `Can you solve the following math problem? <Problem> Explain your reasoning. Your final answer should be a single numerical number, in the form \boxed{{answer}}, at the end of your response.` |
| | 辩论 | `These are the solutions to the problem from other agents: <other agent responses> Using the solutions from other agents as additional information, can you provide your answer to the math problem? The original math problem is <Problem>. Your final answer should be a single numerical number, in the form \boxed{{answer}}, at the end of your response.` |
| **Chess** | 起始 | `Here is the current sequence of moves in a chess game: <moves>. What is the best chess move I should execute next? Give a single move suggestion of the form 14. <XXX> and make sure the chess move is valid in the current board state.` |
| | 辩论 | `Here are other chess move suggestions from other agents: <other agent responses> Using the chess suggestions from other agents as additional advice and your earlier generated solution, can you give me your updated thoughts on the best next chess move I should play given the chess sequence <moves>? Give a single move suggestion of the form 14. <XXX> and make sure the chess move is valid in the current board state.` |
| **Biographies** | 起始 | `Give a bullet point biography of <person> highlighting their contributions and achievements as a computer scientist, with each fact separated with a new line character.` |
| | 辩论 | `Here are some bullet point biographies of <person> given by other agents: <other agent responses> Closely examine your biography and the biography of other agents and provide an updated bullet point biography.` |
| **MMLU** | 起始 | `Can you answer the following question as accurately as possible? <Question>: A) <A>, B) <B>, C) <C>, D) <D> Explain your answer, putting the answer in the form (X) at the end of your response.` |
| | 辩论 | `These are the solutions to the problem from other agents: <other agent responses> Using the reasoning from other agents as additional advice, can you give an updated answer? Examine your solution and that other agents. Put your answer in the form (X) at the end of your response.` |
| **Chess Validity** | 起始 | `Given the chess game <game>, give one valid destination square for the chess piece at <piece>. State the destination square in the form (X), where X follows the regex [a-h][1-8], for example (e5). Give a one line explanation of why your destination square is a valid move.` |
| | 辩论 | `Here are destination square suggestions from other agents: <other agent responses> Can you double check that your destination square is a valid move? Check the valid move justifications from other agents. State your final answer in a newline with a 2 letter response following the regex [a-h][1-8].` |

可以看到，所有辩论 Prompt 都包含三个要素：**注入同伴回答**、**将同伴回答定位为参考建议而非绝对真理**、**显式重申输出格式约束**。

## 七、局限性与失败案例

尽管多智能体辩论效果显著，但它并非银弹，作者明确指出了三个核心局限：

- **计算与延迟开销大**：相比单次生成或 CoT，辩论需要多次独立采样和多轮 API 调用。作者建议未来可以将辩论产生的高质量结果蒸馏（Distill）回原始基座模型，形成“自我提升”的数据闭环。
- **长上下文注意力衰减**：当辩论轮次变长时，当前模型难以充分处理整段历史，往往只关注最近几轮的发言。使用更长上下文的模型或对早期辩论内容进行摘要，可以缓解这一问题。
- **可能自信地收敛到错误答案**：辩论通常能收敛到单一共识，但共识不一定正确。即使答案是错的，模型仍会自信地宣称它与其他所有 Agent 的回答一致。根源在于 LLM 本身不擅长准确表达不确定性。

![收敛到错误答案的 GSM8K 辩论案例一](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/gsm-6.png)

> 图解：附录中一次收敛到错误结果的 GSM8K 辩论。当群体中出现一个看似逻辑自洽的错误推导时，部分 Agent 可能被其“说服”，最终共同接受了错误数值。

![收敛到错误答案的 GSM8K 辩论案例二](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Improving-Factuality-and-Reasoning-in-Language-Models-through-Multiagent-Debate/fig/gsm-8.png)

> 图解：另一个未能得到正确答案的辩论示例。这提醒我们，多智能体辩论本质上是提升正确概率与一致性的推理时计算（Inference-time Compute）手段，而非严格的事实正确性保证。

## 八、总结

多智能体辩论为提升大模型的推理与事实可靠性提供了一条简洁、通用且无需训练的“社会智能”路线。回顾全文，核心要点可以浓缩为以下五点：

- **范式创新**：将单模型推理扩展为多个 LLM 实例的“独立作答—交叉质询—迭代修正”，仅靠黑盒文本交互即可实现。
- **双重收益**：在 3 Agent、2 轮的轻量配置下，同时显著提升数学/策略推理（GSM8K 77.0%→85.0%）与事实准确性（传记 66.0%→73.8%，MMLU 63.9%→71.1%）。
- **超越投票与自省**：辩论能在全员初始答错时通过互评推导出正确答案，且避免了单模型 Reflection 在事实任务上的性能倒退。
- **不确定性探测**：Agent 之间的“易说服度”比直接询问置信度更能反映模型对事实的真实把握。
- **可扩展与正交**：性能随 Agent 数量和辩论轮数增加而提升（4 轮后趋于饱和），且与 CoT、上下文摘要、角色扮演及跨模型组合（如 ChatGPT + Bard）高度兼容。

未来，如何将辩论过程沉淀为可复用的推理能力（如通过蒸馏实现模型自我进化），以及如何在控制计算成本的同时解决长辩论中的上下文衰减与错误共识问题，将是多智能体推理走向实际落地的关键方向。

> 本文参考自 [Improving Factuality and Reasoning in Language Models through Multiagent Debate](https://arxiv.org/abs/2305.14325)