# Marlin：隐状态写入 KV 记忆，4B 均分 66.0%

一个 4-bit 量化后仅 2.6 GB 的模型，在 Apple M4 Max 上跑到 114.9 tok/s，六项基准均分 66.0%，超过 24B 的 Devstral Small 2（65.1%）和 Ministral 3 8B/14B。Simeron Technologies 的 Konstantinos Sarantinos 与 Gregory Sarantinos 把结果归因于一个不增加新参数的做法：把循环语言模型的中间隐状态重新投影回词嵌入空间，作为独立 KV 记忆写到 BOS 后面。这就是 `marlin-kv` 仓库里的 Marlin，以下数字均以团队自评材料为准。

## 把中间状态存进独立 KV 槽位

循环模型复用同一组网络层，中间隐状态既会偏离输入词嵌入流形，又会在原 token 位置被下一轮覆盖。Marlin 分两步处理：先用 `soft_decode_topk_module` 软解码投影回 `lm_head` 和嵌入矩阵定义的 token 空间（默认 top-k=128、温度 1.0，并做嵌入 RMS 幅度匹配），再用 `inject_virtual_prefix` 把记忆槽插到 BOS 后，布局变成 `[BOS, z_1..z_M, x_2..x_T]`，后续循环通过注意力读取。多跳更新可用 `overwrite_register_slots` 直接替换槽位，实现长度 O(1) 更新。写入后模型进行不超过 512 个槽位的有界静默推理，再输出答案。

## 66.0% 的条件与边界

三个主推版本中，基于 Qwen3.5 的 Marlin-4B（2.6 GB）和 Marlin-9B（5.3 GB）采用 Apache-2.0；Marlin-4B-Dory（约 2.5 GB）继承 NVIDIA Dory 2.0-4B 的 OpenMDW-1.1 许可。Marlin-4B 标称 256K 上下文；Marlin-9B 报告 `k=1` 权重下 GPQA Diamond 62.1%（较基础模型 +12.6 个百分点）、HumanEval 90.8%。

主评测为零样本贪心解码（`temperature=0.0`、`max_tokens=2048`），基线关闭思考，Marlin 用 `B=512` 槽位。它的优势是体积与速度组合：均分更高的 Qwen3.5-9B（68.8%）和 Gemma 4 12B（78.0%），4-bit 体积是其约 2 到 3 倍。但它并非单项全面领先：GPQA Diamond 54.0%、HumanEval 86.6% 表现突出，LiveCodeBench v6 却只有 27.4%，低于 Qwen3.5-9B 的 32.6%。评分器也会改变结论：主表 MATH-500 为 71.8%，换用统一 `math_verify` 评分器则为 82.8%，六项均分随之变为 67.8%，横向比较不能混用。

## 自蒸馏与两跳记忆实验

Marlin-4B-Dory 只用 NVIDIA 自蒸馏、不借外部教师，考察 `K=2 Fast Mode`。单纯给初始模型设 256 token 预算（`B=256`），虽把 MATH-500 从 21.4% 提到 46.8%，六项均分却从 51.8% 降到 48.4%，HumanEval 和 IFEval 明显受损；接入 Marlin 自蒸馏后（`k=8`），MATH-500 达 70.0%，均分 61.1%（比初始高 9.3 个百分点），`k=1` 也有 61.0%。代价是平均总 token 数从 256.2 增至 442.4，IFEval 从 74.5% 降至 71.2%。

在论文复现的未见两跳组合合成任务（n=243、零实体泄漏）中，Ouro、Huginn、Dory 的 Native + Aux 基线均为 0.0%，接入 `M=4` 的 Marlin 后严格准确率达 98.4% 到 99.6%。这直接支持“跨循环保存中间结果”的机制假设，但合成任务难度来源不同于开放域问答。

想本地验证可用 `ollama run hf.co/SimeronAI/Marlin-4B --hidethinking`。回到开头的 2.6 GB 和 66.0%：Marlin 的价值是在极小体积下给出有竞争力的综合均分与速度，而非打败所有大模型；引用上述结论时需记住评分器差异、单项短板，以及速度体验多来自团队自评、尚缺独立复测。

> 本文参考自 [Marlin: Recurrent KV Memory for Looped Language Models](https://github.com/simeronAI/marlin)