# AutoGen：用多智能体对话编程，重构 LLM 应用开发

单个 LLM 像反应快但缺乏深思的"直觉系统"，复杂任务容易翻车。微软研究院等机构的 AutoGen 给出了系统性解法：把复杂应用工作流统一抽象成多智能体之间的**对话**。效果极硬：仅靠两个内置智能体，MATH 全量测试集准确率达 **69.48%**（裸 GPT-4 仅 55.18%）；OptiGuide 编码场景中核心代码从 430+ 行缩至 100 行，用户交互减少 3-5 倍。

## 核心设计

**可对话、可定制的智能体（Conversable Agent）**：三种能力可像积木拼装——LLM 驱动、人类驱动、工具驱动。内置 AssistantAgent（AI 助手）与 UserProxyAgent（人类代理，可执行代码），一搭配即成"写代码→执行→反馈→修 bug"的自动闭环。

**对话编程（Conversation Programming）**：计算与控制流全部围绕对话展开，由 `send/receive` 统一接口 + 自动回复机制驱动，无需中央控制器。最有洞察的是**自然语言与代码的混合控制**：system message 管流程（如"报错就重写""完成回复 TERMINATE"），Python 指定终止条件与人类输入模式，两者可双向切换。复杂群聊由 `GroupChatManager` 动态选择发言人并广播。

## 六大应用关键结果

- **数学解题**：MATH 全量 69.48% vs GPT-4 的 55.18%，胜过 ReAct、Code Interpreter、AutoGPT 等；设 `human_input_mode='ALWAYS'` 后人机协作可解出全灭难题。
- **检索增强问答**："UPDATE CONTEXT"交互式检索机制挽回约 19.4% 上下文不足的问题；还能用训练数据里没有的新 API 正确生成代码。
- **ALFWorld 决策**：加入注入常识的 grounding agent 后成功率 69%，比 ReAct 高 15 个百分点。
- **OptiGuide 编码**：代码 430→100 行；用户耗时 4 分 35 秒→约 1.5 分钟；prompt 次数减少 3.03x–4.88x；Writer/Safeguard 角色拆分使不安全代码识别 F-1 提升 8%（GPT-4）/35%（GPT-3.5）。
- **动态群聊**：GPT-4 下 11/12 任务成功（两智能体仅 9/12），并减少 LLM 调用与失控失败。
- **对话式国际象棋**：独立 board agent 做合法性硬校验——"软提示约束"不如"独立智能体硬校验"可靠。

## 启示

角色拆分（生成者—批评者）不仅提升安全性，也实质提升成功率。相比 CAMEL、Multi-Agent Debate、MetaGPT，AutoGen 是唯一兼具通用基础设施定位、灵活对话模式、代码执行与灵活人类参与的框架。局限在于：最优多智能体拓扑仍无定论，全自动对话的防失控与人类监督护栏有待系统研究。

> 本文参考自 [AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation](https://arxiv.org/abs/2308.08155)