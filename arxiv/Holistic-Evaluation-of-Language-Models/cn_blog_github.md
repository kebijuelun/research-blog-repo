# LiveCodeBench：滚动更新防污染，四维评测代码模型真水平

现有代码大模型评测正面临双重失真：一方面，HumanEval、MBPP 等静态榜单的题目可能早已进入训练语料；另一方面，真实软件开发远不只是“根据题面写代码”，还包括调试修复、理解执行和构造测试。LiveCodeBench 的核心思路是从 LeetCode、AtCoder、Codeforces 持续收集带发布日期的新竞赛题，按模型知识截止时间筛选未见过的新题，并同时评测代码生成、自我修复、代码执行和测试输出预测四种场景。论文评估了 18 个 Base 模型和 34 个指令微调模型（共 52 个），最触目惊心的数字是：DeepSeek-Base-33B 在 5 月 LeetCode 题目上的 Pass@1 约为 60，到了 9 月题目上几乎跌到 0；而 DeepSeek-Coder-1.3B 在 HumanEval+ 上能拿 59.8%，换到 LiveCodeBench-Easy 上只剩 26.3%。

## 为什么老榜单不够用了：污染、过拟合与能力偏科

代码已经成为大模型最重要的应用方向之一，但评测手段明显滞后。作者指出，以 HumanEval、MBPP、APPS 为代表的传统基准存在三类系统性问题。

第一类是 **数据污染**。模型训练语料庞大且不透明，即使做过去重，精确匹配和模糊匹配也很难彻底清除改写后的题目。一旦 benchmark 原题混进预训练或微调数据，分数衡量的就不再是“解决新问题的能力”，而是“背诵旧答案的能力”。

第二类是 **评测维度单一**。像 AlphaCodium 这样的现代代码工作流，会把自然语言推理、测试用例生成、代码生成和自我修复串成流水线。只测“题面到代码”的单步生成，会漏掉大量决定实际开发体验的能力。

第三类是 **题目与测试质量、难度分布失衡**。HumanEval+ 的研究表明，补充更充分的测试后，一些模型的成绩最高能掉 8 个百分点；MBPP 也曾不得不人工清洗出消歧子集。而竞赛题虽然质量高，但如果直接搬最难的题，GPT-4 在 Codeforces 上的平均 rating 也只有 392（处于末 5% 分位），绝大多数模型集体接近零分，同样失去区分度。

针对这些问题，LiveCodeBench 定下四条设计原则：

- **持续更新（Live Updates）**：每道题绑定比赛发布日期，评测新模型时只取知识截止日期之后发布的题目，用“时间滚动”代替不可靠的事后去重。
- **多维评测（Holistic Evaluation）**：在代码生成之外，加入自我修复（Self-Repair）、代码执行（Code Execution）和测试输出预测（Test Output Prediction）。
- **高质量题目与测试**：题目来自经过大量参赛者检验的竞赛平台，每题平均约 17 个测试用例，既保证判分稳健，又能快速跑完。
- **均衡的难度分层**：利用平台自带的难度标签过滤过难题，并划分 Easy、Medium、Hard 三个子集，避免“平均分掩盖差异”。

这个设计的聪明之处在于，它没有试图去“猜”训练集里到底有什么——这几乎无法证伪——而是把问题发布时间变成一把尺子，直接用时间切出模型大概率没见过的区域。

## 四大评测场景：写、修、跑、测缺一不可

![四大场景总览](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/overview/LCB_holistic_tasks.png)

> 图解：LiveCodeBench 的四个评测场景示意。最左为代码生成（Code Generation），给定自然语言题面和示例测试，生成通过隐藏测试的程序；左中为自我修复（Self-Repair），在首次生成失败后追加错误反馈并要求修复；右中为测试输出预测（Test Output Prediction），给定题面和固定输入预测期望输出；最右为代码执行（Code Execution），给定函数代码和输入预测运行结果。四个场景覆盖了开发工作流中不同侧面的能力。

四个场景都强调 **自动化、无歧义的判分**，并且都能直接嵌入代码 Agent 的工作流。选择时也刻意排除了难以自动判分的任务（比如自由生成测试输入、写代码摘要），因为模型很容易生成无意义的平凡测试来“hack”指标。

### 1. 代码生成（Code Generation）

标准设定：输入自然语言题面和示例输入输出对，模型生成候选程序，用一组 **未见过的测试** 检验功能正确性，只有全部通过才算对。指标使用 Pass@1，即通过全部测试的题目比例。LeetCode 题提供 starter code，采用函数式输入格式；AtCoder 和 Codeforces 题采用标准输入输出（stdin/stdout）格式。

### 2. 自我修复（Self-Repair）

模型先像代码生成场景一样写出一版候选程序；如果没通过测试，就把执行错误反馈给它，让它输出修复后的完整程序。反馈类型覆盖语法错误、运行时错误（附报错信息和触发输入）、答案错误（附输入、实际输出、期望输出）和超时错误（附输入）。最终指标仍是 Pass@1，衡量的是“首次写对 + 一次反馈后修对”的综合表现。这个设定直接对应 Reflexion 等自我修正工作流里的核心一环。

### 3. 代码执行（Code Execution）

借鉴 CRUXEval 的输出预测设定：给模型一段函数 `f` 和一个具体测试输入，要求预测运行结果。判分方式是执行断言，只有下面这条断言成立才算正确：

```python
assert f(input) == generated_output
```

与 CRUXEval 不同的是，LiveCodeBench 持续更新题目来源，而且函数取自 **人类真实提交的解法**（来自 LeetCode），不是 Code Llama 合成的短函数，因此代码意图更自然、逻辑也更复杂。

### 4. 测试输出预测（Test Case Output Prediction）

这是本文新引入的任务：只给模型自然语言题面（以及函数签名）和一个 **固定的测试输入**，要求预测期望输出。它受 CodeT 启发，但做了一个关键解耦——把“测试输入生成”和“测试期望输出预测”分开，输入由数据集统一给定，模型只负责推算输出。这样既避开了“测试输入本身质量难以自动评判”的坑，又能精准考察模型的自然语言推理和测试预言能力。

## 数据构建：三平台滚动采集与测试生成流水线

LiveCodeBench 从三个竞赛平台抓取 2023 年 4 月之后公开可见的题目、题面元数据、参考解法和测试信息。抓取时会解析数学公式，剔除带图片的题，以及不适合用输入输出判分的题（例如多解开放题或要求构造特定数据结构的题）。

### 三个平台的筛选与难度划分

| 平台 | 赛事范围 | 难度筛选与 Easy / Medium / Hard 划分 | 输入格式与测试来源 |
| --- | --- | --- | --- |
| LeetCode | 周赛和双周赛 | 直接使用官方 Easy / Medium / Hard 标签 | 函数式 starter code；公开测试 + 生成器测试 + 部分近期评测失败测试 |
| AtCoder | ABC 初学者赛（不用更难的 ARC/AGC） | 数值难度不超过 500；`[0,200)` 为 Easy，`[200,400)` 为 Medium，`[400,500]` 为 Hard | stdin；直接提供官方公开和隐藏测试 |
| Codeforces | Division 3 和 Division 4 | rating 800 为 Easy，`(800,1000]` 为 Medium，`(1000,1300]` 为 Hard | stdin；平台长测试被截断，采用半自动构造的生成器，仅选用 9 题 |

作者特别指出，即便只选 Div 3/4，Codeforces 题目依然明显难于另外两个平台，因此只保留了少量题，整体评测以 LeetCode 和 AtCoder 为主。

### 测试用例怎么补齐：让 GPT-4-Turbo 写“生成器”而不是写“输入”

很多竞赛题平台不公开完整隐藏测试。作者借鉴 HumanEval+ 的思路，但做了一个重要改进：不让 LLM 直接吐出具体输入，而是用 GPT-4-Turbo 通过上下文学习编写 **输入生成器代码**（`construct_inputs()`），再运行生成器采样输入。具体流程是：

- 每道题分别生成随机生成器和对抗生成器：实践中使用 2 个随机输入生成器和 4 个对抗输入生成器，专门覆盖角点边界情况（如极值交替、全部相等、两端取大值等）。
- 把采样出的输入拿去跑收集到的正确参考解，验证输入合法且期望输出可信。
- 为兼顾判分效率，生成输入数量上限截断到 100 个（随机抽取），再与平台测试组合成最终测试集，平均每题约 17 个测试。
- 对近期题目，还额外收集平台上真实选手提交失败的测试，作为更有针对性的“对抗测试”。

这个做法比直接让 LLM 编测试输入靠谱得多：输入是否符合题目约束由可执行程序保证，而边界覆盖则由专门的对抗生成器补齐。

### 四个场景的子集规模与执行样本过滤

完整代码生成与自我修复池共有 **511 道题**（LeetCode 235、AtCoder 267、Codeforces 9）。测试输出预测全集来自 181 道 LeetCode 题的示例测试输入，共 **442 个样本**。代码执行子集则从 LeetCode 人类正确解法中收集约 2000 段候选代码，经过严格过滤后保留 **479 个样本，覆盖 85 道题**，每道题最多随机保留 6 个样本。

代码执行样本之所以要严格过滤，是因为人类解法里常见多层嵌套循环和复杂数值计算，模型根本没法在上下文里手算几千步。过滤规则分编译期和运行期两类：

- 编译期：代码长度在 100 到 500 字符之间、无语法错误、包含必要 import。
- 运行期：不含浮点运算、真除法（`/`）和指数运算；整数运算至少有一个操作数不超过 3；字符串和列表操作至少有一个操作数长度不超过 3；2 秒内运行结束；Python 字节码执行步数大致在 1000 步以内。

### 基准规模与难度统计

下表保留了原论文的平台与时间窗口统计。可以看到，按 2023 年 9 月之后的时间窗筛选后（用于规避 DeepSeek 等模型的污染），题目数从 511 收缩到 349：

| 子集 | 题目总数 | Easy 数 | Medium 数 | Hard 数 | 平均测试数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LCB（截至 2023/05 起始至 2024/05，全量 May-end） | 511 | 182 | 206 | 123 | 17.0 |
| LCB（Sep-end，2023/09 起） | 349 | 125 | 136 | 88 | 18.0 |
| AtCoder | 267 | 99 | 91 | 77 | 15.6 |
| LeetCode | 235 | 79 | 113 | 43 | 19.0 |
| Codeforces | 9 | 4 | 2 | 3 | 11.1 |
| LCB-Easy | 182 | 182 | 0 | 0 | 16.1 |
| LCB-Medium | 206 | 0 | 206 | 0 | 17.4 |
| LCB-Hard | 123 | 0 | 0 | 123 | 18.0 |

注意：第一行对应原表的 `LCB (May-end)`，即 2023 年 5 月至 2024 年 5 月收集的全量集合；`Sep-end` 为 2023 年 9 月之后发布的问题子集。

![LiveCodeBench UI 视图一](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/UI/full_ui.png)

> 图解：LiveCodeBench 排行榜网页界面视图之一（如 5 月至 1 月时间窗）。界面顶部提供时间滑块，用户可以拖动选择题目的发布时间段，污染期内的旧题成绩和新题成绩会分开呈现。

![LiveCodeBench UI 视图二](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/UI/scrolled_ui.png)

> 图解：拖动时间滑块后的另一视图（如 9 月至 1 月时间窗）。原图注指出，处于疑似污染时间段的模型分数会被模糊处理，而筛选后的时间窗能更直观地暴露模型间真实差距。

在版权与合规上，作者声明只抓取公开可见页面（避开付费墙、登录和交互式抓取），依据 Fair Use §107 用于学术研究，并且 **不拿收集的题目训练模型**。

## 实验设置与评测口径

本文一共评测了 52 个模型，涵盖闭源 API（GPT 系列、Claude 系列、Gemini 系列、Mistral、Command-R 等）和开源模型（LLaMA-3、DeepSeek-Coder、CodeLlama、StarCoder2、CodeQwen、Mixtral，以及 Phind、MagiCoder、OpenCodeInterpreter 等微调变体），开源参数规模从 1.3B 到 70B 不等。Base 模型只参加代码生成场景，因为它们很难稳定遵循其他场景要求的输出格式。

核心评测参数如下：

- **指标与采样**：统一报告 Pass@1。每题生成 10 个候选答案（通过 API 或 vLLM），使用 nucleus sampling，温度 `temperature = 0.2`，`top_p = 0.95`，统计通过判定的候选比例。
- **代码生成 Prompt**：指令模型用 zero-shot，明确区分函数式格式和 stdin 格式，要求只输出代码；Base 模型统一用固定 one-shot 示例（stdin 和函数式各给一个），减少格式与答案抽取带来的偏差。
- **自我修复 Prompt**：直接复用代码生成阶段产出的错误程序，拼上对应的错误反馈模板（Wrong Answer / Time Limit Exceeded / Runtime Error）。要求模型先用 2–3 句话简要解释错在哪里，再一次性输出完整修复代码。
- **代码执行 Prompt**：改编自 CRUXEval，区分无 CoT 的 2-shot 和带 CoT 的 1-shot（手工写出详细逐步推理示例），要求把输出字面量填进 `assert ... == ...`，放在 `[ANSWER]` 标签内；CoT 版本在 `[THOUGHT]` 标签内逐步推演。
- **测试输出预测 Prompt**：zero-shot 断言补全，输入题面、函数签名和测试输入，要求补全 `assert 函数名(测试输入) == # TODO`，随后解析回答并做等价性检查。

此外，作者对不同模型的 Prompt 没有做逐模型精细调优，只对系统提示和分隔符做少量适配。这一点在后面的代码执行 CoT 结果里会成为一个重要变量。

## 核心发现一：时间曲线上的“污染断崖”

LiveCodeBench 自带 2023 年 5 月以来的题目发布时间标签，因此可以画出“按月份切分的表现曲线”。如果模型在某个月份之后分数骤降，而那个月份恰好是其发布或训练数据截止的时间点，就强烈提示早期题目进入了训练集。

![LeetCode 代码生成污染曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/contamination_new/main_14_codegen_leetcode.png)

> 图解：2023 年 5 月至 2024 年 2 月各月发布的 LeetCode 题目上的代码生成 Pass@1。横轴为题目发布月份，纵轴为 Pass@1。DeepSeek-Instruct 系列在 2023 年 8–9 月（其发布及数据截止时间）之后出现明显下跌；GPT-4o 在 2023 年 11 月（官方 cutoff 附近）之后同样回落。绿色区间标示论文建议用于公平比较的时间窗。

![LeetCode 测试输出预测污染曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/contamination_new/main_14_testgen_leetcode.png)

> 图解：同一时间轴下测试输出预测场景的 Pass@1 变化。与代码生成一致，DeepSeek 系列和 GPT-4o 在各自时间点之后的题目上表现显著走弱，说明污染并不局限于“背诵代码”，也会体现在题面到答案的推理任务上。

几个具体的污染证据非常扎实：

- **DeepSeek 系列**：DeepSeek-Coder-33B-Instruct 在 2023 年 8 月之后（发布于 2023 年 9 月，模型表标注 cutoff 约为 2023/08/30）分数断崖下跌。更关键的是 **Base 模型也中招**：DeepSeek-Base-33B 在 5 月 LeetCode 题上的 Pass@1 约为 60，到 9 月题上跌到约 0。由于指令模型从 Base 模型微调而来，预训练阶段吃进竞赛题会传导给整个系列。DeepSeek-Coder 原论文也承认“模型在 7、8 月 LeetCode 比赛题目上得分更高”。
- **GPT-4o**：在官方标注的 2023 年 11 月 cutoff 之后发布的题目上，表现持续走低。
- **Codestral**：在 2023 年 5 月至 2024 年 1 月发布的题目上 Pass@1 为 36.5，到了 2024 年 2 月之后（其 cutoff 约为 2024/01/31）降到 28.3。
- **对照组**：GPT-4-Turbo（1106-preview，cutoff 2023 年 4 月）、Claude-3 系列（cutoff 2023 年 8 月）等模型，无论按发布日期还是 cutoff 切，都没有出现类似 DeepSeek 的剧烈月度波动。

![自我修复与代码执行的污染曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/contamination_new/main_14_repair_leetcode.png)

![代码执行场景随时间变化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/contamination_new/main_14_codeexec_leetcode.png)

> 图解：左图为 DeepSeek-Coder 系列在 LeetCode 自我修复场景上随发布月份变化的曲线；右图为代码执行（无 CoT）场景随月份变化的曲线（代码执行数据覆盖 5 月至 11 月）。两个场景都在 2023 年 9 月前后呈现类似的下滑形态，说明时间分段评测在多个任务上结论一致。

那么，这种下跌会不会只是“后面的比赛题变难了”？作者用 AtCoder 做了对照：

![AtCoder 代码生成随时间变化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/contamination_new/main_14_codegen_atcoder.png)

> 图解：各模型在 AtCoder 不同月份题目上的代码生成表现。除 5 月、6 月略有波动外，多数模型曲线跨月份相对平滑，没有出现 LeetCode 上那种整齐划一、恰好卡在特定模型发布时间的断崖。

这一 LeetCode 与 AtCoder 的反差很关键：它说明下跌主要不是“题目整体变难”，而是 LeetCode 旧题更可能被爬进了训练语料。也正因为如此，论文后续的所有模型横向对比统一只使用 **2023 年 9 月之后** 发布的题目（即 349 题的代码生成子集），以避开 DeepSeek 系列的污染期。

![更多近期模型在 LeetCode 上的逐月表现](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/appendix/live_eval_custom_leetcode.png)

> 图解：附录中更多近期发布的模型在 LeetCode 代码生成上的逐月 Pass@1。除 DeepSeek-Coder 系列外，大多数新模型在不同月份间没有出现统计上剧烈的起伏。

![更多近期模型在 AtCoder 上的逐月表现](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/appendix/live_eval_custom_atcoder.png)

> 图解：同一批模型在 AtCoder 上的逐月代码生成表现，整体同样保持平稳，进一步支撑“LeetCode 特定时间段存在训练集污染”的判断。

## 核心发现二：四个场景高度相关，但远非等价

如果四个场景只是同一能力的不同马甲，那多测就没有意义。论文的结果给出了一个有层次的答案：**整体排名相关，但局部差距会重排**。

模型在各场景 Pass@1 的两两相关系数全部超过 0.88。其中任务机制相近的组合相关性最高：代码生成与自我修复相关系数达 0.98，测试输出预测与代码执行达 0.96；而代码生成与代码执行之间降到 0.89。这说明“会写”和“会在脑子里跑”虽然有共同底层能力，但确实是两种不同的本事。

![四场景雷达图与开闭源对比柱状图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/overview/tasks_radar.png)

![LCB-Easy 开闭源模型对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/overview/lc_barchart.png)

> 图解：左图为极坐标雷达图，四个轴分别对应代码生成、自我修复、代码执行和测试输出预测的模型表现，展示不同模型相对位置如何随场景改变。右图为 LCB-Easy 代码生成上开放权重（Open）与闭源 API（Closed）模型的对比：闭源模型整体领先，只有参数量大于 30B 的强指令微调模型（LLaMA-3-70B-Ins、Mixtral、DeepSeek-Coder-33B-Ins）能跨过这道鸿沟。

下面给出附录中的四张完整成绩表（数值均来自原表 Pass@1 统计；原表中的 `-1.00` 表示原表记录为缺失或未得到有效判分的结果）。

### 代码生成完整结果（Easy / Medium / Hard / Total）

| 模型 | Easy | Medium | Hard | Total |
| --- | ---: | ---: | ---: | ---: |
| Claude-2 | 61.80 | 4.90 | 0.20 | 22.30 |
| Claude-3-Haiku | 63.00 | 4.30 | 1.10 | 22.80 |
| Claude-3-Opus | 78.80 | 16.30 | 3.20 | 32.80 |
| Claude-3-Sonnet | 67.60 | 6.20 | 1.10 | 25.00 |
| Claude-Instant-1 | 60.70 | 4.30 | 1.10 | 22.10 |
| CodeGemma-2b-Base | 18.30 | 0.40 | 0.00 | 6.30 |
| CodeGemma-7b-Base | 35.70 | 2.60 | 0.10 | 12.80 |
| CodeLlama-13b-Base | 24.60 | 0.90 | 0.00 | 8.50 |
| CodeLlama-13b-Ins | 36.60 | 2.40 | 0.00 | 13.00 |
| CodeLlama-34b-Base | 32.20 | 1.80 | 0.10 | 11.40 |
| CodeLlama-34b-Ins | 33.70 | 2.40 | 1.10 | 12.40 |
| CodeLlama-70b-Base | 15.80 | 1.20 | 0.00 | 5.70 |
| CodeLlama-70b-Ins | 7.80 | 0.60 | 0.00 | 2.80 |
| CodeLlama-7b-Base | 19.00 | 0.40 | 0.00 | 6.50 |
| CodeLlama-7b-Ins | 28.60 | 2.50 | 0.00 | 10.40 |
| CodeQwen15-7B | 40.40 | 4.80 | 0.00 | 15.10 |
| CodeQwen15-7B-Chat | 39.20 | 13.10 | 0.50 | 17.60 |
| Codestral-Latest | 69.00 | 18.70 | 0.90 | 29.50 |
| Command-R | 39.00 | 3.60 | 0.00 | 14.20 |
| Command-R+ | 56.60 | 6.80 | 0.00 | 21.10 |
| DSCoder-1.3b-Base | 17.30 | 0.70 | 0.00 | 6.00 |
| DSCoder-1.3b-Ins | 22.90 | 1.50 | 0.00 | 8.10 |
| DSCoder-33b-Base | 39.40 | 2.30 | 0.00 | 13.90 |
| DSCoder-33b-Ins | 55.60 | 9.00 | 0.70 | 21.80 |
| DSCoder-6.7b-Base | 34.30 | 1.40 | 0.10 | 11.90 |
| DSCoder-6.7b-Ins | 46.40 | 5.80 | 0.70 | 17.60 |
| GPT-3.5-Turbo-0125 | 56.80 | 10.80 | 0.10 | 22.60 |
| GPT-3.5-Turbo-0301 | 53.40 | 8.80 | 0.20 | 20.80 |
| GPT-4-0613 | 78.40 | 21.20 | 2.30 | 33.90 |
| GPT-4-Turbo-1106 | 84.40 | 24.00 | 0.50 | 36.30 |
| GPT-4-Turbo-2024-04-09 | 85.30 | 33.00 | 5.10 | 41.10 |
| GPT-4O-2024-05-13 | 88.30 | 33.20 | 4.20 | 41.90 |
| Gemini-Flash-1.5-May | 68.10 | 12.60 | 2.70 | 27.80 |
| Gemini-Pro-1.5-May | 76.00 | 19.40 | 3.50 | 33.00 |
| Gemma-7b-Base | 27.00 | 0.90 | 0.00 | 9.30 |
| LLama3-70b-Base | 52.20 | 3.20 | 0.60 | 18.60 |
| LLama3-70b-Ins | 60.70 | 15.80 | 1.40 | 26.00 |
| LLama3-8b-Base | 32.90 | 1.50 | 0.00 | 11.50 |
| LLama3-8b-Ins | 38.60 | 3.50 | 0.50 | 14.20 |
| MagiCoderS-DS-6.7B | 49.20 | 7.50 | 0.00 | 18.90 |
| Mistral-Large | 60.20 | 10.90 | 0.90 | 24.00 |
| Mixtral-8x22B-Ins | 59.80 | 12.70 | 0.00 | 24.20 |
| Mixtral-8x7B-Ins | 31.60 | 2.60 | 0.00 | 11.40 |
| OC-DS-1.3B | 11.30 | 0.10 | 0.00 | 3.80 |
| OC-DS-33B | 53.90 | 5.10 | 0.00 | 19.70 |
| OC-DS-6.7B | 46.30 | 4.50 | 0.00 | 16.90 |
| Phind-34B-V2 | 53.40 | 4.70 | 0.10 | 19.40 |
| StarCoder2-15b | 37.30 | 2.20 | 0.00 | 13.20 |
| StarCoder2-3b | 28.20 | 0.70 | 0.00 | 9.60 |
| StarCoder2-7b | 29.90 | 1.20 | 0.00 | 10.40 |

### 自我修复完整结果（Easy / Medium / Hard / Total）

| 模型 | Easy | Medium | Hard | Total |
| --- | ---: | ---: | ---: | ---: |
| Claude-2 | 66.20 | 10.30 | 0.40 | 25.60 |
| Claude-3-Haiku | 66.50 | 8.70 | 2.50 | 25.90 |
| Claude-3-Opus | 83.10 | 23.70 | 6.70 | 37.80 |
| Claude-3-Sonnet | 72.60 | 11.80 | 2.20 | 28.90 |
| Claude-Instant-1 | 64.40 | 7.10 | 2.20 | 24.60 |
| CodeLlama-13b-Ins | 43.10 | 3.00 | 0.00 | 15.30 |
| CodeLlama-34b-Ins | 31.50 | 3.50 | 1.80 | 12.30 |
| CodeLlama-7b-Ins | 31.90 | 3.10 | 1.50 | 12.10 |
| Codestral-Latest | 72.50 | 25.90 | 3.30 | 33.90 |
| DSCoder-1.3b-Ins | 29.50 | 2.10 | 0.00 | 10.60 |
| DSCoder-33b-Ins | 60.70 | 8.10 | 1.50 | 23.40 |
| DSCoder-6.7b-Ins | 49.90 | 5.70 | 1.10 | 18.90 |
| GPT-3.5-Turbo-0125 | 59.30 | 11.90 | 0.50 | 23.90 |
| GPT-3.5-Turbo-0301 | 58.40 | 11.60 | 0.70 | 23.60 |
| GPT-4-0613 | 79.30 | 25.00 | 2.40 | 35.60 |
| GPT-4-Turbo-1106 | 86.90 | 36.90 | 4.00 | 42.60 |
| GPT-4-Turbo-2024-04-09 | 88.70 | 39.70 | 8.40 | 45.60 |
| GPT-4O-2024-05-13 | 92.60 | 46.40 | 8.20 | 49.10 |
| Gemini-Flash-1.5-May | 73.40 | 16.40 | 4.40 | 31.40 |
| Gemini-Pro | 53.80 | 9.40 | 0.20 | 21.10 |
| Gemini-Pro-1.5-April (n=1) | 71.80 | 19.40 | 5.50 | 32.20 |
| Gemini-Pro-1.5-May | 84.80 | 30.10 | 7.30 | 40.70 |
| LLama3-70b-Ins | 69.60 | 19.00 | 1.80 | 30.10 |
| LLama3-8b-Ins | 47.10 | 6.10 | 0.00 | 17.70 |
| MagiCoderS-CL-7B | 36.50 | 3.10 | 0.00 | 13.20 |
| MagiCoderS-DS-6.7B | 50.60 | 8.60 | 0.00 | 19.70 |
| Mistral-Large | 71.20 | 15.60 | 3.60 | 30.10 |
| OC-DS-1.3B | 20.00 | 0.40 | 0.00 | 6.80 |
| OC-DS-33B | 58.90 | 7.20 | 1.30 | 22.50 |
| OC-DS-6.7B | 50.90 | 6.30 | 0.20 | 19.10 |
| Phind-34B-V2 | 62.00 | 6.50 | 0.90 | 23.10 |

### 测试输出预测完整结果（Pass@1）

| 模型 | Pass@1 |
| --- | ---: |
| Claude-2 | 32.70 |
| Claude-3-Haiku | 32.90 |
| Claude-3-Opus | 58.70 |
| Claude-3-Sonnet | 34.10 |
| Claude-Instant-1 | 25.40 |
| CodeLlama-13b-Ins | 24.40 |
| CodeLlama-34b-Ins | 23.00 |
| CodeLlama-70b-Ins | 16.10 |
| CodeLlama-7b-Ins | 15.30 |
| Codestral-Latest | 41.80 |
| DSCoder-1.3b-Ins | 12.50 |
| DSCoder-33b-Ins | 28.30 |
| DSCoder-6.7b-Ins | 26.50 |
| GPT-3.5-Turbo-0125 | 35.40 |
| GPT-3.5-Turbo-0301 | 32.50 |
| GPT-4-0613 | 52.90 |
| GPT-4-Turbo-1106 | 55.70 |
| GPT-4-Turbo-2024-04-09 | 66.10 |
| GPT-4O-2024-05-13 | 68.90 |
| Gemini-Flash-1.5-May | 38.10 |
| Gemini-Pro | 29.50 |
| Gemini-Pro-1.5-April (n=1) | 49.60 |
| Gemini-Pro-1.5-May | 44.80 |
| LLama3-70b-Ins | 41.40 |
| LLama3-8b-Ins | 24.40 |
| MagiCoderS-CL-7B | 21.30 |
| MagiCoderS-DS-6.7B | 27.10 |
| Mistral-Large | 46.50 |
| Mixtral-8x22B-Ins | 44.70 |
| Mixtral-8x7B-Ins | 31.80 |
| OC-DS-1.3B | 7.80 |
| OC-DS-33B | 11.30 |
| OC-DS-6.7B | 18.30 |
| Phind-34B-V2 | 27.20 |

### 代码执行完整结果（Pass@1 与 Pass@1 (CoT)）

| 模型 | Pass@1 | Pass@1 (CoT) |
| --- | ---: | ---: |
| Claude-2 | 31.50 | 43.80 |
| Claude-3-Haiku | 0.70 | 28.30 |
| Claude-3-Opus | 36.50 | 80.10 |
| Claude-3-Sonnet | 29.30 | 39.40 |
| Claude-Instant-1 | 20.00 | 34.80 |
| Cllama-13b-Ins | 23.50 | 14.10 |
| Cllama-34b-Ins | 28.90 | 24.50 |
| Cllama-7b-Ins | 20.60 | 14.20 |
| CodeLlama-70b-Ins | 31.20 | -1.00 |
| Codestral-Latest | 37.90 | 41.80 |
| DSCoder-1.3b-Base | 19.00 | 13.40 |
| DSCoder-1.3b-Ins | 18.10 | 17.00 |
| DSCoder-33b-Base | 29.90 | 29.10 |
| DSCoder-33b-Ins | 26.60 | 31.70 |
| DSCoder-6.7b-Base | 23.50 | 25.10 |
| DSCoder-6.7b-Ins | 23.10 | 23.80 |
| GPT-3.5-Turbo-0301 | 33.90 | 34.80 |
| GPT-4-0613 | 44.30 | 64.80 |
| GPT-4-Turbo-1106 | 40.50 | 83.60 |
| GPT-4-Turbo-2024-04-09 | 45.90 | 83.80 |
| GPT-4O-2024-05-13 | 39.10 | 91.00 |
| Gemini-Flash-1.5-May | 21.40 | 57.10 |
| Gemini-Pro | 27.70 | 37.40 |
| Gemini-Pro-1.5 (April) (n=1) | 30.30 | 64.40 |
| Gemini-Pro-1.5-May | 42.10 | 72.10 |
| LLama3-70b-Ins | 29.60 | 55.50 |
| LLama3-8b-Ins | 18.40 | 29.40 |
| MagiCoderS-CL-7B | 21.20 | -1.00 |
| MagiCoderS-DS-6.7B | 27.20 | -1.00 |
| Mistral-Large | 36.60 | 54.40 |
| Phind-34B-V2 | 26.90 | -1.00 |
| StarCoder | 20.30 | -1.00 |
| Wcoder-34B-V1（原表 WCoder-34B-V1） | 28.40 | -1.00 |

![代码生成与自我修复成绩图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/main_results/codegen_performance.png)

![自我修复成绩图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/main_results/repair_performance.png)

> 图解：上图（对应原图左上）为 2023 年 9 月之后时间窗内各模型在代码生成 Easy 和 Medium 子集上的 Pass@1，下图（对应原图右上）为自我修复场景的 Easy 和 Medium 成绩。横向对比可见 GPT-4-Turbo、GPT-4 等头部模型拉开了明显身位，Medium 子集比 Easy 更能拉开梯度。

![测试输出预测成绩图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/main_results/testgen_performance.png)

![代码执行成绩图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/main_results/execution_performance.png)

> 图解：左图（原图左下）为测试输出预测场景各模型的 Pass@1，右图（原图右下）为代码执行场景的表现。在测试输出预测和代码执行上，Claude-3-Opus 与 Mistral-Large 等擅长 CoT 推理的模型排名明显上移，体现出多场景评测的价值。

![四场景相关性矩阵](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/appendix/correlation_matrix.png)

> 图解：四个场景之间 Pass@1 的相关性热力图。所有两两相关系数均高于 0.88，但生成—修复（0.98）、测试预测—执行（0.96）明显高于生成—执行（0.89），验证了“写代码”和“模拟执行代码”是可分离的能力维度。

从表和图里能提炼出几条比单一榜单更有意思的结论：

- **闭源第一梯队与 GPT-4o 的后起之秀**：正文撰写时，GPT-4-Turbo 和 Claude-3-Opus 在各场景领跑；附录完整表纳入了 GPT-4-Turbo-2024-04-09 与 GPT-4o（2024-05-13）后，GPT-4o 在代码生成（41.90）、自我修复（49.10）、测试输出预测（68.90）和代码执行 CoT（91.00）四项 Total/Pass@1 全部登顶。在代码执行 CoT 上，GPT-4o 的 91.00 相比 Claude-3-Opus 的 80.10 和 GPT-4-Turbo-2024-04-09 的 83.80 优势明显。
- **Claude-3-Opus 与 Mistral-Large 的“偏科”亮点**：两者在需要 CoT 的代码执行和测试输出预测上表现突出。Claude-3-Opus 在测试输出预测拿到 58.70，超过 GPT-4-0613 的 52.90 和 GPT-4-Turbo-1106 的 55.70，代码执行 CoT 更是从直答的 36.50 跃升到 80.10。Mistral-Large 在测试输出预测（46.50 对 34.10）和代码执行 CoT（54.40 对 39.40）上都明显压过 Claude-3-Sonnet，尽管在代码生成 Total 上落后（24.00 对 25.00）。
- **自我修复收益差异巨大**：在 LCB-Medium 上，GPT-4-Turbo 借助错误反馈从 24.5% 提升到 36.9%（表中 1106 版为 24.00 到 36.90），而 Gemini-Pro 只从 8.5% 微涨到 9.4%。说明“给它报错信息就能改对”并不是所有模型都具备的能力。
- **CoT 在开源模型上可能帮倒忙**：代码执行场景里，闭源模型加 CoT 几乎全面提升；但不少开源模型加了 CoT 反而低于直接作答。例如 CodeLlama-13b-Ins 从 23.50 跌到 14.10，CodeLlama-34b-Ins 从 28.90 跌到 24.50，DeepSeek-Coder-1.3B-Base 从 19.00 跌到 13.40。作者指出，这里大家用的是同一套 Prompt，既可能有 Prompt 对开源模型不够友好的因素，也暴露出开源模型在按格式做链式推演上的短板。
- **开闭源整体差距依然悬殊**：GPT-4o、GPT-4-Turbo、Claude-3-Opus、Gemini-Pro-1.5 构成第一梯队。开源阵营里只有 LLaMA-3-70B-Ins、Mixtral（8x22B）和 DeepSeek-Coder-33B-Ins 等大尺寸强指令模型能接近部分闭源模型（如 Gemini-Pro、GPT-3.5-Turbo、Claude-3-Sonnet），而且在测试输出预测和代码执行上，闭源优势还会进一步放大。

## 核心发现三：HumanEval+ 高分可能是“过拟合幻觉”

作者把模型在 HumanEval+（测试更充分的 HumanEval 版本）上的 Pass@1，与在 LCB-Easy 代码生成上的 Pass@1 画在同一张散点图里：

![HumanEval+ 与 LCB-Easy 散点对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/main_results/lcb_vs_he.png)

> 图解：横轴为 LCB-Easy 代码生成 Pass@1，纵轴为 HumanEval+ Pass@1（对角线 $x=y$ 表示两个榜单表现一致；星形标记为闭源模型，其余标记为不同开源模型家族）。模型明显分裂成两簇：绿色阴影区的模型贴近对角线，在两个基准上表现一致，主要是 Base 模型和闭源模型；红色阴影区位于左上方，在 HumanEval+ 上很高、在 LCB 上明显掉队，主要是开放权重模型的微调变体。

两榜整体相关系数只有 **0.72**，而且分数离散度差异很大：模型在 LCB-Easy 上的成绩跨度远大于 HumanEval+ 上挤在一起的区间，说明 LiveCodeBench 对模型能力的区分度更高。

几个对比案例非常直观：

- DeepSeek-Coder-1.3B 在 HumanEval+ 上拿到 **59.8%**，比 Gemini-Pro 和 Claude-Instant-1 还高；但到了 LCB-Easy 只剩 **26.3%**，排名一落千丈。
- CodeQwen、DeepSeek-Coder-6.7B、MagiCoder-6.7B 在 HumanEval+ 上能胜过 Mistral-Large、Claude-2、Claude-3-Sonnet，但在 LCB-Easy 上全部明显落后（其中 DeepSeek-Coder-6.7B 和 CodeQwen 相对 Claude-3-Sonnet 在 LCB-Easy 上落后超过 20 分）。
- 头部差距也被放大：DeepSeek-Coder-33B 在 HumanEval+ 上只比 GPT-4-Turbo 落后 **4.3 分**，看起来差距很小；但在 LiveCodeBench 代码生成上却落后 **16.2 分**（相对落后 69%）。论文还报告，在测试输出预测和代码执行（CoT）上，GPT-4-Turbo 相对 DeepSeek-Coder-33B 的领先幅度进一步扩大到 96% 和 134%。

为什么微调开源模型容易“偏科”？作者的分析是：Base 模型在两个榜单上的成绩基本对齐（落在绿色区域），闭源模型也同样对齐；唯独开放权重的指令微调模型大量滑向红色区域。这暗示很多开源微调所用的合成指令数据题型和难度分布不够多样（可能过度贴近 HumanEval 风格的短小程序题），导致模型学会了“考特定题型”，却没有把能力泛化到更复杂、更多样的竞赛题上。

### Base 模型与后训练（Post-Training）的作用

在代码生成场景统一用 one-shot Prompt 评测四个 Base 家族（LLaMA-3、DeepSeek、CodeLlama、StarCoder2）：

- LLaMA-3-Base 和 DeepSeek-Coder-Base 显著强于 CodeLlama-Base 和 StarCoder2-Base。DeepSeek-Base-6.7B 甚至能超过 CodeLlama-34B-Base 和 StarCoder2-15B-Base。
- StarCoder2-15B-Base 也强于 CodeLlama-34B-Base（与 StarCoder2 原论文结论一致）。作者提醒，StarCoder2（以及前面提到的 DeepSeek）预训练里包含竞赛题，部分优势可能来自预训练数据构成而非纯粹架构差异。
- **后训练确实能涨分，但不能抹平一切**：指令微调在 LCB 和 HumanEval+ 上都带来提升。例如 LLaMA-3-70B-Ins 在 LCB 上达到 28.3（比 Base 高 8.2 分），DeepSeek-Coder-33B-Ins 达到 23.6（高 7.3 分），Phind 达到 21.0（高 9.5 分）。开源指令模型内部也基本遵循参数规模越大越强的规律（如 Phind-34B 在各场景超过 6.7B 模型）。结论很清晰：**强 Base + 高质量、多样化的后训练数据** 缺一不可。

另一个有意思的细节是代码风格：作者定性分析 GPT-4-Turbo 生成的代码，发现它会在代码里写更多用于“推理”和“规划”的内联自然语言注释，可读性更好。定量统计证实，GPT-4-Turbo 生成的代码使用的注释 token 数量是 GPT-4 的 **19.5 倍**。这或许也是它在自我修复等需要规划场景上进一步拉开差距的一个侧面原因。

## 局限性：使用 LiveCodeBench 时必须知道的边界

这篇论文在局限性讨论上相当坦诚，复现或引用它的分数时需要特别注意以下几点：

1. **样本量与统计噪声**：为了规避 DeepSeek 污染而只取 2023 年 9 月后的题目后，代码生成评测只剩 349 题（自我修复同为 349 题；在该时间窗下代码执行和测试输出预测分别为 188 和 254 题）。作者用 bootstrap 方法从 511 题中重复抽取 349 题估计，LiveCodeBench 代码生成约有 **1%–1.5%** 的性能波动，其他场景也有相近幅度的波动（相比之下 HumanEval 只有 164 题，波动问题同样存在）。因此 **几分以内的小差距不宜过度解读**。而且模型 cutoff 越新，可选题就越少，问题会更突出。
2. **应对样本收缩的长期方案**：作者提出两条腿走路——接入更多竞赛平台以扩大近期题源；同时构建 **不公开的私有测试集**（与公开题风格一致），在模型提交评测时用于打分，避免公开题再次被爬虫收入训练集。这类似于 Kaggle 公开榜与私有榜结合的机制。
3. **仅限 Python**：当前只测 Python，不能直接外推到 C++、Java 等语言。不过题面和测试都已序列化，接入合适的评测引擎后扩展语言并不困难。
4. **Prompt 敏感性**：作者没有为每个模型单独调 Prompt。虽然整体模型排序在不同场景间较稳定、与 HumanEval 大趋势大体吻合，但开源模型在代码执行 CoT 上的反常下跌说明 Prompt 适配确实会影响绝对分数。
5. **题目领域边界**：题目全部来自竞赛编程，而真实用户向代码模型提的需求往往是开放式、工程化、约束模糊的软件问题。作者建议把 LiveCodeBench 当作 **起点基准**，在具体应用领域再搭配领域专属评测（如 SWE-Bench、API 类基准等）。

## 附录细节：生成器模板、代码执行样本与 GPT-4 的典型错题

### 输入生成器的具体形态

附录给出了 GPT-4-Turbo 生成输入用的 one-shot Prompt 结构。以背包/权重类问题为例，Prompt 要求模型扮演竞赛程序员，严格遵循题面约束，写出一个返回多样输入列表的 `construct_inputs` 函数：

- **随机生成器模板**：通常分小、中、大三档规模循环采样（例如规模 10 / 1000 / 100000，对应权重上限 $10^3$ / $10^6$ / $10^9$），保证不同量级都有覆盖。
- **对抗生成器模板**：显式构造特殊结构，例如大小权重交替、全部取最大权重、大权重集中在数组两端，并组合不同的 $k$ 取值（1、2、5、一半长度、长度减一、满长度等边界参数）。

这些生成器产出的输入必须先在收集到的正确解法上跑通，才能进入测试集；Codeforces 因为只有 9 道题，生成器采用半自动方式构建。这套“LLM 写代码生成数据，再用代码验证数据”的思路，本身就很值得做数据工程的同学借鉴。

### 执行子集的统计分布

![执行步数分布](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/execution/num_steps.png)

> 图解：代码执行子集样本的执行步数分布。通过把字节码操作步数限制在约 1000 步以内，剔除了需要海量模拟步数的程序，让模型“脑内执行”在可行范围内仍具挑战性。

![代码长度分布](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Holistic-Evaluation-of-Language-Models/figures/execution/code_lengths.png)

> 图解：代码执行子集样本的代码字符长度分布，整体落在 100–500 字符的筛选区间内。附录展示的被剔除样例包括因 `n * n` 乘法违反数值运算限制的递归解法，以及包含 `1e6` 规模埃氏筛预处理的超长循环程序。

### GPT-4 加 CoT 也会算错的五类题

即便是最强的 GPT-4（`gpt-4-1106-preview`）配上详细 CoT，在代码执行上仍会栽跟头。附录列出的 5 个真实错例很能说明“模拟执行”和“写代码”的差别：

| 任务函数 | 正确输出 | GPT-4 + CoT 的输出 | 暴露的问题 |
| --- | --- | --- | --- |
| `countWays`（排序后枚举边界计数） | `3` | `1, 2, 4, 5` | 多步循环条件跟踪不一致，结果忽高忽低 |
| `minimumCoins`（带 memo 的递归 DP） | `4` | `1, 3, 5, 6` | 带缓存状态与免费窗口状态的递归搜索难以在文本中推演 |
| `sortVowels`（提取元音排序后回填） | `'lEOtcede'` | `"leetecode"`、`"lEetecOde"`、`"leetcede"` 等 | 大小写保留与队列重排细节出错 |
| `relocateMarbles`（字典键移动与去重） | `[5, 6, 8, 9]` | `[2, 6, 8, 9]`、`[2, 5, 6, 8, 9]`、`KeyError` | 连续覆盖移动时出现不存在的键删除（KeyError）或状态残留 |
| `minimumSum`（左右数组维护最值求最小三元和） | `-1` | `10, 11, 12` | 多指针/前后缀索引错位，且找不到解时未返回 -1 |

这些错例给做代码 Agent 的读者一个直接启示：让 LLM 纯靠语言 token “扮演解释器”去跟踪复杂循环和字典状态，依然不可靠；在真实工作流中，**把执行交给真正的代码解释器，让模型专注读报错和改逻辑**，往往比逼它心算更稳。

### 模型家族与估计截止时间参考

原论文附表列出了全部参评模型的 HuggingFace / API ID 与链接，并给出用于时间窗划分的近似 cutoff 日期。下表汇总主要家族的代表性截止日期，方便对照前面的污染曲线：

| 模型家族 | 代表模型短名 | 论文采用的近似 Cutoff |
| --- | --- | --- |
| DeepSeek-Coder | DSCoder-1.3b / 6.7b / 33b（Base 与 Ins） | 2023-08-30 |
| CodeQwen | CodeQwen15-7B / Chat | 2023-08-30 |
| OpenCodeInterpreter | OC-DS-1.3B / 6.7B / 33B | 2023-08-30 |
| GPT-3.5 / GPT-4（早期） | GPT-3.5-Turbo-0301/0125、GPT-4-0613 | 2021-10-01 |
| GPT-4-Turbo / Claude-3 系列 | GPT-4-Turbo-1106、2024-04-09；Claude-3-Opus/Sonnet/Haiku | 2023-04-30 |
| GPT-4o | GPT-4O-2024-05-13 | 2023-10-30 |
| Claude-2 / Claude-Instant-1 | Claude-2、Claude-Instant-1 | 2022-12-31 |
| LLaMA-3 / CodeLlama / Mistral / Gemini 等 | LLaMA3-8B/70B、CodeLlama 系列、Mistral-Large、Gemini-Pro/1.5 | 2023-01-01 或 2023-04-30 |
| Codestral | Codestral-Latest | 2024-01-31 |

## 总结与展望

- **防污染靠“时间滚动”而非事后去重**：LiveCodeBench 用比赛发布日期切分新旧题，实测抓住了 DeepSeek、GPT-4o、Codestral 在各自 cutoff 附近的 LeetCode 成绩断崖，且通过 AtCoder 平稳曲线排除了“题变难”的解释。
- **四个场景覆盖完整编码闭环**：代码生成、自我修复、代码执行、测试输出预测都能自动判分；四者相关性虽高（$>0.88$），却能让 Claude-3-Opus、Mistral-Large 等推理型模型在测试预测和执行上重排座次。
- **HumanEval+ 高分的含金量要打折看**：两榜相关仅 0.72，HumanEval+ 与 LCB 成绩出现清晰分簇，大量开源微调模型在 HumanEval+ 虚高、在新题上掉队，暴露出微调数据多样性不足导致的过拟合。
- **开闭源差距在多维任务上进一步放大**：在 HumanEval+ 上只差 4.3 分的 DeepSeek-Coder-33B 与 GPT-4-Turbo，到 LiveCodeBench 代码生成上拉开 16.2 分；代码执行 CoT 上开源模型还常出现“越推越错”的现象。
- **使用时留意统计与领域边界**：去污染后单场景样本约 349 题（波动约 1%–1.5%），且限于 Python 竞赛题，应搭配领域专属评测一起使用，小分差不必过度解读。

展望未来，随着模型 cutoff 不断后移，纯靠公开竞赛题的时间窗会越收越窄，LiveCodeBench 提出的“多平台持续采集 + Kaggle 式私有测试集”路线能否落地，将决定这类活基准能否长期守住代码模型评测的公信力。

> 本文参考自 [LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code](https://arxiv.org/abs/2403.07974)