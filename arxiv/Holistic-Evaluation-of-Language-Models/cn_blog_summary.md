# LiveCodeBench：滚动更新防污染，四维评测代码模型真水平

LiveCodeBench 解决静态代码榜单的数据污染与能力评测单一问题：用竞赛题发布日期切出模型未见的新题，并同时考察写、修、跑、测四种能力。论文评测了 52 个模型，最亮的结果对比是：DeepSeek-Base-33B 在 5 月 LeetCode 题上 Pass@1 约为 60，到 9 月题上几乎跌到 0；DeepSeek-Coder-1.3B 在 HumanEval+ 上拿 59.8%，到 LCB-Easy 只剩 26.3%。

## 为什么老榜单不够用了：污染、过拟合与能力偏科

- **时间滚动防污染**：从 LeetCode、AtCoder、Codeforces 收集 2023 年 4 月后的题目并绑定发布日期，按模型知识截止时间筛选，替代不可靠的事后去重。
- **测试生成流水线**：用 GPT-4-Turbo 编写随机与对抗输入生成器代码而非直接编输入，经参考解验证后采样，平均每题约 17 个测试；题目分 Easy、Medium、Hard 三档。
- **数据规模**：代码生成全量 511 题（LeetCode 235、AtCoder 267、Codeforces 9）；横向对比统一用 2023 年 9 月后的 349 题以规避污染。

## 四大评测场景：写、修、跑、测缺一不可

四者均以 Pass@1 判分，可嵌入代码 Agent 工作流：

- **代码生成**：按题面写程序，通过全部隐藏测试。
- **自我修复**：首次失败后追加报错或错误反馈，输出完整修复代码。
- **代码执行**：给定人类解法函数与输入预测运行结果，以断言判分；保留 479 个样本、85 题。
- **测试输出预测**：本文新引入，给定固定输入推算期望输出，将输入生成与输出预测解耦；共 442 个样本。

## 核心发现：污染断崖与能力重排

- **污染证据扎实**：DeepSeek-Coder 系列在 2023 年 8–9 月 cutoff 后于 LeetCode 断崖下跌，GPT-4o 在 11 月 cutoff 后回落，Codestral 从 36.5 降至 28.3；而 AtCoder 各月曲线平稳，排除了“题目整体变难”的解释。
- **四场景相关但不等价**：相关系数均超 0.88，生成与修复达 0.98，生成与执行仅 0.89。GPT-4o 四项登顶：代码生成 41.90、自我修复 49.10、测试输出预测 68.90、代码执行 CoT 91.00。Claude-3-Opus 执行加 CoT 从 36.50 跃至 80.10；LCB-Medium 自我修复中 GPT-4-Turbo 从 24.00 升至 36.90，Gemini-Pro 仅从 8.5 升至 9.4。
- **CoT 对开源未必加分**：同一 Prompt 下 CodeLlama-13b-Ins 执行成绩从 23.50 跌至 14.10，反映推演短板与 Prompt 敏感性。
- **HumanEval+ 高分的“过拟合幻觉”**：两榜相关系数仅 0.72。DeepSeek-Coder-33B 在 HumanEval+ 上仅落后 GPT-4-Turbo 4.3 分，到 LiveCodeBench 代码生成差距扩大到 16.2 分，暴露开源微调数据题型单一的问题；强 Base 与多样化后训练缺一不可。

## 局限性

去污染后约 349 题，性能波动约 1%–1.5%，小分差不宜过度解读；仅限 Python 竞赛题。长期需结合多平台采集与私有测试集，并搭配 SWE-Bench 等领域评测。

> 本文参考自 [LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code](https://arxiv.org/abs/2403.07974)