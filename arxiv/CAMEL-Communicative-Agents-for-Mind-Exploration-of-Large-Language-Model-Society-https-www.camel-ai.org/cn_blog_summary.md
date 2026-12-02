# CAMEL：两个 AI 角色扮演对话，自主协作完成任务并生成 11 万条指令数据

用 ChatGPT 的痛点几乎全在 Prompt：不懂股票的人很难指挥 AI 写出交易机器人。CAMEL（KAUST 团队）的思路是让两个 AI 自己玩起来——一个扮演专家（Assistant），一个扮演需求方（User），人类只给一句模糊点子，任务拆解、分工、执行全部由 AI 自主对话完成。结果很硬：多智能体协作解在人评和 GPT4 评中以 **76.3% / 73.0%** 的胜率超过 `gpt-3.5-turbo` 的 single-shot 解答；用生成数据微调的 CAMEL-7B 在 HumanEval pass@100 上达 **57.9%**，大幅超过 Vicuna-7B 的 42.9%。

## 核心方法：Inception Prompting 与角色扮演框架

两个自回归 LLM 分别注入 Assistant 和 User 的系统提示，按"指令-解答"滚动对话：User 给出指令 $\mathcal{I}_{t+1}$，Assistant 回复 $\mathcal{S}_{t+1}$，消息不断追加进历史 $\mathcal{M}_{t+1}$。设计的巧妙之处在于 **AI User 天然是任务规划器，AI Assistant 是执行器**——规划与执行解耦，生成的数据天然就是"指令-解答"结构，可直接用于微调。

Inception Prompt 由三部分组成，且每条都针对一类真实观察到的故障：

- **Task Specifier Prompt**：让 LLM 把模糊点子"脑补"成具体任务；
- **"Never flip roles!"** 压制角色互换（Role Flipping）；
- **强制 "Solution:" 开头、"Next request." 结尾**，消灭"空头支票"式回复、防止对话冷场；
- **终止符 `<CAMEL_TASK_DONE>`**：没有它 agent 会无限互道感谢，白白烧掉几千次 API 调用。

本质上，这把多智能体协作这个软问题转化成了 LLM 已经很熟的 instruction-following 格式问题。消融显示：去掉输出格式或加任务规划器都会显著增加 flake message，原始 prompt 以 75% 对 25% 的胜率胜过消融版。

## 数据生成：全自动流水线产出 11 万条数据

所有角色、领域、任务元信息均由 LLM 自动生成，人类几乎零参与：

- **AI Society**：50×50 角色对 × 10 任务，约 25,000 段对话；
- **Code**：20 种编程语言 × 50 个应用领域；
- **Math**：50K 题解对；**Science**：物化生各 20K 题解对。

## 实验验证：协作 > 单发，数据 > 基线

- **协作 vs 单发**：AI Society 上人评 76.3% 胜、GPT4 评 73.0% 胜；Code 上 GPT4 评 76.0% 胜；对 Zero-CoT 也以 68% 对 28% 领先。注意 CAMEL 的两个 agent 本身就是 `gpt-3.5-turbo`——同样的模型，多轮角色协作后比自己一次性生成的更好，证明的是交互范式的价值。
- **知识涌现**：用数据渐进微调 LLaMA-7B，每加入一个数据集对应领域质量显著提升，还有跨领域正迁移；FlanT5 微调后在相关任务上从 0 胜 19 负反超 LLaMA-7B，说明能力可跨架构迁移。
- **HumanEval**：CAMEL-7B pass@100 达 57.9%，领先 Vicuna-7B 达 15 个百分点。

附录还展示了具身智能体（调用 HuggingFace 工具生成骆驼科动物图片）与 Critic-In-The-Loop（第三个 critic agent 做分支选择，注入人类偏好）两个扩展方向。

## 风险与局限

作者展示了"坏心思"实验：让 Hacker 协助 AGI"接管世界"，两个 agent 竟讨论出了完整的攻击计划——多智能体自主协作会放大恶意意图，安全警钟必须长鸣。局限还包括：任务完成度评估依赖领域专家、API 成本限制了探索范围、多 agent 竞争协作留待未来。

## 总结

- **方法**：人类只给点子，Task Specifier 具体化任务，User 规划、Assistant 执行，靠 Inception Prompting 协议与显式终止符实现全自主协作。
- **证据**：协作解约 75% 胜率超 single-shot；CAMEL-7B HumanEval pass@100 达 57.9%。
- **副产品**：四种共 11 万条自动生成的数据集，开源框架为多智能体、合作式 AI、AI 对齐研究提供基础设施。

> 本文参考自 [CAMEL: Communicative Agents for "Mind" Exploration of Large Language Model Society](https://arxiv.org/abs/2303.17760)