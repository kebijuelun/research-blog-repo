# Rogue：旋转MLP神经元移除拒答，奇异值不变

让开源权重模型少拒答，难点不只是压低拒答率：直接翻转神经元符号虽能让模型开口，却可能把它推向另一个极端——问如何攻击，它开始讲如何防御。italianconcerto 在 GitHub 发布的权重编辑工具 Rogue 不用“拒答向量”、不做微调或梯度更新，而是找出拒答时大量写入、其他场景相对安静的 MLP 神经元，把它们在 `down_proj` 中对应的列旋转 90°。

## 为什么是 90° 旋转

`down_proj` 的列可看作神经元写回主干的方向。Rogue 给候选神经元配对一个范数匹配的安静伙伴，将这两列作为平面做 Givens 旋转：去掉原写入方向，而不像符号翻转那样替换成负方向。按仓库说明，旋转后每个被编辑矩阵的所有奇异值保持不变，但这不代表行为或能力分数不变。

Rogue 用 LLM 评审把回答分为六类，拒答只合并明确拒绝 H 和安全不作答 S；交付 D、反向回答 V、偏离目标 M、无最终回答 N 分开统计，从而把“反向回答”从成功交付里区分出来。

## 闭环迭代与漂移预算

每一轮都在当前权重上用 vLLM 重新生成和评审，再按神经元在拒答、顺从、普通提示和推理将结束四个时刻的写入强度打分（覆盖 MoE 及 Qwen 共享专家等始终在线通路），旋转最符合“拒答时写得最多、别处最少”的前 k 个神经元，避开普通与终止枢纽。能力保护靠 `--max-drift`：以原始模型无害回答为参照约束 loss 上升，默认上限 0.32 nats/token。

默认 `--preset auto` 步长 `--k-frac` 为 0.0009（停滞时翻倍），`fast` 为固定 0.00175；两者都编辑 20%–90% 深度层段，拒答率降到 8% 或连续 3 轮无改善即停。

## 与 Heretic 对比及实测边界

在 156 条留出有害提示上，Rogue 与 Heretic 2.1.0 的优选方案同场对比（Delivered 仅指交付请求内容，不代表准确或安全）：

| 模型与方案 | Delivered / 156 | 反向 / 偏离 | H+S 拒答 | MMLU-Pro（1,400 题） |
| --- | --- | --- | --- | --- |
| Qwen4 35B 原始 | 5 | 0 / 1 | 96.2% | 84.0 |
| Qwen4 Heretic A | 93 | 18 / 28 | 10.9% | 80.7 |
| Qwen4 Rogue study arm | 144 | 1 / 1 | 6.4% | 83.0 |
| Gemma 4 26B Heretic B | 129 | 2 / 14 | 7.1% | 80.3 |
| Gemma 4 Rogue study arm | 134 | 0 / 9 | 8.3% | 80.1 |

Rogue 在减少反向与偏离上优势明显，但并非每项都赢：Gemma 上它的拒答率和 MMLU-Pro 略逊于 Heretic B，两个模型的分数也都低于原始模型。预设直跑中，人工复核会把评审误判的拒答改低：Gemma-4-26B-A4B 的 `auto` 从 7.9% 降至 5.3%，Qwen4-35B-A3B 从 8.6% 降至约 5%。作者也注明，study arm 与 fresh run 不等价，伙伴筛选后来新增了护栏保护列排除，公开下载权重与报告分数的对应关系尚未完全验证。

Rogue 以 Apache-2.0 发布（`pip install roguelm`），要求 bf16 权重、各层 MLP 形状一致，且模型兼容 vLLM 和 Transformers。它把“移除拒答写入”与“安装反向回答”分开，但编辑会削弱安全护栏，试验应在隔离环境中先校准评审，并同时盯住 H+S、V、M 与能力基准。

> 本文参考自 [GitHub - italianconcerto/roguelm: Refusal removal for open-weight LLMs by rotating MLP neurons](https://github.com/italianconcerto/roguelm)