# Superintelligence 1：72.9M参数小模型如何跑赢GPT-3

一个只有 7290 万参数的语言模型，在小学数学题集 GSM8K 上拿到 18.95% 的单次回答准确率，而参数量约为其 2400 倍的 GPT-3（175B）参考成绩是 15.6%。这是开源项目 Superintelligence 1（v1.1.0）在 GitHub 仓库自报的结果，其预训练数据仅 20B token，项目方称比现代小模型常用训练量少 100 到 300 倍。值得关注的不只是“以小胜大”的口号，而是仓库公开了训练代码、评测命令和本地推理方式，提供了一套可核验的小模型训练配方。

## 赢了谁，又有哪些边界

按团队给出的表格，它超过了 LLaMA-1 13B、Gemma 1 2B、LaMDA 137B、TinyLlama 1.1B、Qwen1.5 0.5B、Llama-2 7B 等模型在 GSM8K 上的成绩，8 次多数投票后自身升至 23.58%。在 ARC-Challenge 上，它取得 27.30%，略高于 BLOOM 1.7B 的 26.9%；SciQ 为 79.40%，高于表中 OPT、Pythia 等模型。通用任务如 WinoGrande（50.91%）、HellaSwag（31.79%）主要领先 OPT-125M、GPT-2 124M 等早期或小规模模型，优势多在几个百分点内。

这些对比需要带上条件。被超过的主要是 GPT-3、LaMDA、LLaMA-1、BLOOM 等较早基座，而非当前前沿推理模型；18.95% 的 GSM8K 成绩离可靠解题仍远。MATH-500 单次准确率只有 4.00%，maj@8 为 7.20%，pass@8 虽达 19.00%，却不能与其他模型的单次成绩直接比较。表格还混用了参数倍数（如对 GPT-3 的 2400x）与训练数据倍数（如对 TinyLlama 的 150x data）。README 也未完整列出大模型基线的 few-shot 设置和解码温度。仓库为 ARC-Easy、ARC-Challenge、HellaSwag、PIQA、WinoGrande、SciQ 六项任务提供了 `lm-eval` 复现命令。

## 架构与四阶段训练配方

模型采用 decoder-only Transformer，20 层、`d_model` 为 512、上下文长度 2048，用“深而窄”换取更多加工步数。注意力为 8 个查询头、2 个 KV 头的 GQA，并加入 Block AttnRes：跨 5 个深度块，用可学习的注意力权重替代固定残差相加，让网络选择从哪些前层取信息。配合 QK normalization、值残差和门控注意力稳定训练；大部分层使用 1024 token 滑动窗口，每第 4 层用全局注意力，以覆盖范围换效率。优化器采用 NorMuon 配合 PS2-55 正交化与谨慎权重衰减，并融合 AdamW，调度为 1-sqrt WSD。

20B token 预训练采用 70/30 两阶段数据课程，逐步提高数学、代码和推理数据比例，具体配比未展开。SFT 阶段用数学、科学、代码和对话数据训练简洁思维链，并把推理努力程度写进 `<think>...</think>` 标签。推理强化学习组合预算感知的 SAPO、Dr. GRPO 和 DAPO：限制单步更新幅度、按序列归一化 loss、只保留“有时做对有时做错”的样本做动态采样，再用思考预算奖励约束开销。

v1.1.0 在首轮后训练之后又做了 KL 锚定的多轮对话打磨（`polish.py`）和第二轮可验证数学与科学强化学习（`grpo_r2.py`）。据团队报告，这修复了多轮对话中的注意力与停止行为问题，并带来 GSM8K 单次准确率 1.44 个百分点的提升，现在的 18.95% 正是这轮结果。推理时可用 system prompt 选择 `Reasoning effort` 的 `none`、`low`、`medium`、`high` 四档，无需更换权重，但更长思考链不等于突破能力上限。

部署上，官方提供支持该系列 1 到 4 代的 vLLM 插件；CPU 或轻量设备可用 llama.cpp 和 Ollama，预量化 GGUF 有 F16、Q8_0、Q4_K_M，但因自定义结构需使用作者维护的 llama.cpp `superintelligence` 分支。复用 Phi-3 tokenizer，以及将预训练、SFT、两轮 RL 和 polish 拆成独立脚本，也降低了改造与消融成本。

回到开头的对比：72.9M 超过 GPT-3 175B 的参考分，依靠的是深窄结构、精选数据课程和面向推理预算的后训练，且对手属于早期基座。证据目前主要是团队自报，实用准确率也有限。更稳妥的试用路径是先用 `lm-eval` 复现六项基准，再用 Q4_K_M 量化权重搭配不同 `Reasoning effort` 档位测试自己的数学题，判断延迟与正确率是否匹配需求。

> 本文参考自 [GitHub - CyberTofue/Superintelligence-1: Superintelligence 1: 72.9M SOTA frontier reasoning language model](https://github.com/CyberTofue/Superintelligence-1)