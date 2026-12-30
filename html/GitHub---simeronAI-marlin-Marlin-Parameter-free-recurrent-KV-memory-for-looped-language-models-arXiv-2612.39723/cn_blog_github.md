# Marlin：隐状态写入 KV 记忆，4B 均分 66.0%

一个 4-bit 量化后只有 2.6 GB 的模型，在 Apple M4 Max 上跑到 114.9 tok/s，六项基准平均分达到 66.0%，超过了 24B 的 Devstral Small 2，也超过了 8B、14B 的 Ministral 3。Simeron Technologies 的 Konstantinos Sarantinos 与 Gregory Sarantinos 把这个结果归因于一件很小的事：不给循环语言模型（looped language model）增加任何新参数，只把循环中间产生的隐状态重新投影回输入词嵌入空间，再作为专门的 KV 记忆写到 BOS 后面。

这就是 Marlin，仓库与 PyTorch 库名为 `marlin-kv`，同时包含评测套件和开放权重模型。团队同时给出了两条训练路线：基于 Qwen3.5 的 Marlin-4B、Marlin-9B，以及完全用 NVIDIA Dory 2.0-4B 自蒸馏、不借助外部教师模型的 Marlin-4B-Dory。仓库里的每张表和图表都对应 `eval_results/` 下提交的原始 JSON 文件，下面的数字也以这份团队自评材料为准。

## 为什么循环中间状态不能直接当记忆用

循环语言模型会复用同一组网络层，让中间隐状态在多次循环里继续演化。Marlin 的论文仓库指出两个连在一起的问题：中间隐状态会逐渐偏离输入词嵌入流形 $E_{\mathrm{in}}$，同时又在原地覆盖同一个 token 位置。前一个状态还没被可靠地读出来，后一次循环就已经把它改写了。

Marlin 的处理分两步，不引入新的可训练结构参数：

1. **Phase 1：软解码投影。** 用 `soft_decode_topk_module` 把第一轮循环末尾的隐状态 $h_{p1}$ 映射回 `lm_head` 和输入嵌入矩阵 `embed_weight` 定义的 token 空间，默认示例取 top-$k=128$、温度 $\tau=1.0$，并做 `match_embed_rms=True` 的 RMS 幅度匹配。直观上说，先让中间状态重新“像词嵌入”，再用幅度匹配减少它和真实输入嵌入之间的尺度错位。
2. **Phase 2：提交到独立 KV 槽位。** 用 `inject_virtual_prefix` 把得到的 $M$ 个记忆槽 $z_1,\dots,z_M$ 插到 BOS 后面，序列布局变成 `[BOS, z_1..z_M, x_2..x_T]`。后续循环通过注意力读取这段独立的 KV 记忆，而不是继续覆盖原 token 位置的中间状态。若要多跳更新，`overwrite_register_slots` 可以直接替换已有的记忆槽，仓库把这一操作标为长度 $O(1)$ 的多跳寄存器更新。

按仓库的流程图，写入记忆后模型进入有界的静默推理，上限为不超过 512 个槽位，随后直接输出答案；在数学与科学任务上，流程图标注可见答案约为 5 到 8 个 token。这里的核心取舍很直接：把计算过程更多放在循环和 KV 槽位里完成，减少逐 token 展开的长思维链。

核心原语在 PyTorch 中的调用方式如下，和模型主权重解耦：

```python
import torch
from marlin import (
    inject_virtual_prefix,
    overwrite_register_slots,
    soft_decode_topk_module,
)

# Phase 1: project intermediate post-norm loop state onto input embedding table E_in
z_slot, slot_logits = soft_decode_topk_module(
    hidden=h_p1[:, -1, :],
    lm_head=model.lm_head,
    embed_weight=embed_weight,
    k=128,
    tau=1.0,
    match_embed_rms=True,
)

# Phase 2: write M latent slots right after BOS -> [BOS, z_1..z_M, x_2..x_T]
phase2_embeds, phase2_mask = inject_virtual_prefix(
    prompt_embeds=prompt_embeds,
    memory_slots=z_slot.unsqueeze(1),
    attention_mask=attention_mask,
)

# Optional O(1)-length multi-hop register update
next_hop_embeds = overwrite_register_slots(
    seq_embeds=phase2_embeds,
    new_slots=next_z_slot.unsqueeze(1),
    n_prev_slots=1,
)
```

## 三个模型版本，各自押注什么

仓库当前主推三个 4-bit 权重版本。Marlin-4B 和 Marlin-9B 使用 Apache-2.0 许可；Marlin-4B-Dory 继承了上游 NVIDIA Dory 2.0-4B 的 OpenMDW-1.1 许可，实际部署前需要区分。

| Model | Trained On | 4-Bit Size | Highlights | License |
| --- | --- | --- | --- | --- |
| Marlin-4B | Qwen3.5-4B | 2.6 GB (`Q4_K_M`) | 66.0% 6-exam avg, 114.9 tok/s M4 Max, 3.6x faster than Qwen3.5-9B | Apache-2.0 |
| Marlin-9B | Qwen3.5-9B | 5.3 GB (`Q4_K_M`) | Drop-in k=1 : 62.1% GPQA (+12.6 pp), 90.8% HumanEval, 93.2% GSM8K | Apache-2.0 |
| Marlin-4B-Dory | NVIDIA Dory 2.0-4B | 2.5 GB (est.) | Pure zero-teacher K=2 : 61.1% avg (+9.3 pp vs. NT), 70.0% MATH-500 (+48.6 pp) | OpenMDW-1.1 |

Marlin-4B 标称支持 256K 上下文，定位是小体积本地推理。Marlin-9B 的卖点是 `drop-in k=1` 标准权重，团队报告它相对基础 9B 模型在 GPQA Diamond 上提高 12.6 个百分点到 62.1%，HumanEval 为 90.8%，GSM8K 为 93.2%，解码速度提升 2.6 倍。Marlin-4B-Dory 则用来回答另一个问题：如果没有更强的外部教师，只靠 NVIDIA Dory 自身蒸馏，这套记忆机制能把快速模式推多远。

## 2.6 GB 的 66.0%：赢了体积，没赢所有大模型

先看评测条件。所有模型都在同一个零样本、贪心解码的 No-Think 设置下运行：`temperature=0.0`、`max_tokens=2048`，基线模型设置 `enable_thinking=False`，Marlin 使用 `B=512` 的有界槽位；Mistral 3 和 Devstral 2 使用其原生的 `mistral_common` 聊天格式。六项基准及样本量分别是 GPQA Diamond（$N=198$）、MATH-500（$N=500$）、HumanEval（$N=164$）、MBPP（$N=257$）、IFEval（$N=541$）和 LiveCodeBench v6（$N=175$）。

有一个评分细节值得单独说明：Gemma 4 E2B 和 Gemma 4 E4B 在 MATH-500 上使用了官方 `math_verify`，避免模型漏写 `\boxed{}` 时被误判。仓库主表给 Marlin-4B 的 MATH-500 是 71.8%，而在统一的 2,048-token `math_verify` 评分器下，它的 MATH-500 是 82.8%，六项均分相应从 66.0% 变为 67.8%。因此，横向比较时不能混用不同评分器的单项分数。

![Marlin-4B 与开放模型的体积和成绩对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---simeronAI-marlin-Marlin-Parameter-free-recurrent-KV-memory-for-looped-language-models-arXiv-2612.39723/images/marlin_4b_pareto_speed_light.png)

> 图解：这张图把 Marlin-4B 放进 3B 到 24B 的开放模型中比较，坐标轴采用线性刻度。结合下方表格看，Marlin-4B 的优势集中在 2.6 GB 的 4-bit 体积、较短解码时间和六项均分的组合，而不是单项分数全面领先。

| Benchmark | Metric | Marlin-4B | Gemma 4 12B | Gemma 4 E4B (8B) | Qwen3.5-9B | Devstral 2 24B | Ministral 3 14B | Gemma 4 E2B (5B) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPQA Diamond | Pass@1 | 54.0 | 63.6 | 44.4 | 49.5 | 52.5 | 52.5 | 33.3 |
| MATH-500 | Pass@1 | 71.8 | 87.4 | 78.0 | 78.4 | 71.0 | 69.4 | 72.2 |
| HumanEval | Pass@1 | 86.6 | 98.2 | 91.5 | 88.4 | 84.8 | 82.3 | 80.5 |
| MBPP | Pass@1 | 77.8 | 89.5 | 83.3 | 82.1 | 79.0 | 76.6 | 77.8 |
| IFEval | Prompt Strict | 78.4 | 85.8 | 83.0 | 81.9 | 73.9 | 68.2 | 77.5 |
| LiveCodeBench v6 | Pass@1 | 27.4 | 43.4 | 34.9 | 32.6 | 29.7 | 27.4 | 29.1 |
| 6-Exam Average | Mean (%) | 66.0 | 78.0 | 69.2 | 68.8 | 65.1 | 62.7 | 61.7 |
| 4-Bit Size / Est. Decode (100 GB/s) | GB / Seconds | 2.6 GB / 11.2 s | 7.5 GB / 45.8 s | 5.3 GB / 43.1 s | 5.3 GB / 40.8 s | 14.3 GB / 85.4 s | 8.7 GB / 58.2 s | 3.1 GB / 27.1 s |

表里最后一行的秒数是按 100 GB/s 内存带宽估算的解码耗时，不是实测延迟；实测吞吐的代表数字是 Marlin-4B 在 Apple M4 Max 上的 114.9 tok/s。按这组估算值，比 Marlin-4B 总分更高的 Qwen3.5-9B（68.8%）、Gemma 4 E4B（69.2%）和 Gemma 4 12B（78.0%），体积是它的约 2 到 3 倍，估算解码耗时是它的 3.6 到 4.1 倍。

团队报告，在 4 GB 以下 Marlin-4B 均分最高。它还超过了仓库列出的四个 Mistral 25B 以下模型：Ministral 3 3B（54.8%）、Ministral 3 8B（58.8%）、Ministral 3 14B（62.7%）和 Devstral Small 2 24B（65.1%），也超过总参数约 5.1B、4-bit 体积 3.1 GB 的 Gemma 4 E2B（61.7%）。不过把逐项成绩摊开看，它的强项很分明：GPQA Diamond 的 54.0% 高于 Qwen3.5-9B 的 49.5%，HumanEval 的 86.6% 也高于表中 24B 模型的 84.8%；但 LiveCodeBench v6 只有 27.4%，低于 Qwen3.5-9B 的 32.6%、Devstral 2 24B 的 29.7% 和 Gemma 4 E2B 的 29.1%，MATH-500 在主表中也不及 Qwen3.5-9B 和 Gemma 系列。

![Marlin-4B 各项基准表现](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---simeronAI-marlin-Marlin-Parameter-free-recurrent-KV-memory-for-looped-language-models-arXiv-2612.39723/images/benchmarks_light.png)

> 图解：分项图对应上表的六项测试。Marlin-4B 的 66.0% 是六项平均结果，不能读成它在代码生成或数学单项上都压过了更大模型；例如 LiveCodeBench v6 与 Gemma 4 12B 相差 16.0 个百分点。

Marlin-9B 不在这张 4B 对比表的列里。仓库单独给出的数据是：5.3 GB 4-bit 体积，`k=1` 标准权重，估算解码 15.5 s，GPQA Diamond 62.1%、HumanEval 90.8%、MBPP 82.5%、GSM8K 93.2%。因为缺少它在这套统一六项设置下的完整分项，不宜把它的 GPQA 分数直接塞进上面的六项均分排名。

## 没有外部教师，自蒸馏把 MATH-500 从 21.4% 拉到 70.0%

Marlin-4B-Dory 的实验更偏向验证机制本身。初始模型是 NVIDIA Dory 2.0-4B，训练过程 100% 使用 NVIDIA 自蒸馏，不使用外部教师；团队没有改动 NVIDIA 未设上限的 20k-token、`K=4` 思考模式，而是专门看 `K=2 Fast Mode` 下的表现。

下面四列中，`NT` 是初始 Dory 2.0-4B，`B=256` 是初始模型在 256 有界预算下的对照；Marlin-4B-Dory 的两列按仓库原标签记为 `k=8` 和 `k=1`，整个基准仍处于 `K=2 Fast Mode`。

| Benchmark (K=2 Fast Mode) | Initial Dory 2.0-4B (NT) | Initial Dory 2.0-4B (B=256) | Marlin-4B-Dory (k=8) | Marlin-4B-Dory (k=1) |
| --- | --- | --- | --- | --- |
| GPQA Diamond | 34.8 | 38.4 | 37.9 | 39.4 |
| MATH-500 | 21.4 | 46.8 | 70.0 | 68.2 |
| HumanEval | 81.7 | 60.4 | 88.4 | 88.4 |
| MBPP | 72.8 | 66.1 | 73.5 | 73.9 |
| IFEval | 74.5 | 57.3 | 71.2 | 70.8 |
| LiveCodeBench v6 | 25.7 | 21.7 | 25.7 | 25.1 |
| HMMT 25 | 0.0 | 0.0 | 10.0 | N/A |
| 6-Exam Average | 51.8 | 48.4 | 61.1 | 61.0 |
| Mean Total Tokens (K=2) | 256.2 | 503.5 | 442.4 | 444.2 |

![Marlin-4B-Dory 相对初始 Dory 的提升](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---simeronAI-marlin-Marlin-Parameter-free-recurrent-KV-memory-for-looped-language-models-arXiv-2612.39723/images/dory_linear_gains_light.png)

> 图解：图中对比的是初始 Dory 2.0-4B 与自蒸馏后的 Marlin-4B-Dory 在快速模式下的变化。最明显的增量来自 MATH-500，而六项均分的提升还伴随着平均输出 token 数增加。

这组数据里最有说服力的对照是 `B=256` 那一列。只给初始 Dory 加上 256 的有界预算，MATH-500 确实从 21.4% 升到 46.8%，但 HumanEval 从 81.7% 掉到 60.4%，IFEval 从 74.5% 掉到 57.3%，六项均分反而从 51.8% 降到 48.4%。也就是说，单纯压缩思考预算会伤到指令遵循和代码任务；自蒸馏加 Marlin 之后，`k=8` 才把六项均分推到 61.1%，比初始 `NT` 高 9.3 个百分点，同时比 `NT` 的 MATH-500 高出 48.6 个百分点。`k=1` 的均分是 61.0%，和 `k=8` 几乎持平，说明这里的收益并不要求多槽位版本才成立。

代价也很清楚。`NT` 到 `k=8` 的平均总 token 数从 256.2 增到 442.4，MATH-500 的大幅提升有一部分来自比初始快速模式更充分地使用输出预算；IFEval 则从 74.5% 降到 71.2%，LiveCodeBench v6 持平在 25.7%。HMMT 25 上只有 `k=8` 列报出 10.0%，其余列为 0.0% 或 N/A，且它不计入上面那六项均分，所以更适合当作补充观察，而不是主要结论。

## Paper 1 的两跳组合：基线 0%，接入后接近满分

仓库还复现了论文（Paper 1）里更贴近“循环记忆”核心假设的合成任务：未见过的两跳组合（unseen two-hop composition），样本量 $n=243$，零实体泄漏（zero entity leakage）。这个任务关心的不是泛泛的考试分数，而是模型能不能把两段事实组合起来推出答案，并且在桥接词或实体表面形式变化时仍然保持推理。

| Model | Method | Prefill Passes | Unseen 2-Hop Strict (%) | Multi-Token Bridge (%) | Unmasked Swap Flip (%) |
| --- | --- | --- | --- | --- | --- |
| Ouro-1.4B | Native + Aux | 96 | 0.0 | 0.0 | 0.0 |
| Ouro-1.4B | Marlin (M=4) | 96 | 98.8 | 96.7 | 97.0 |
| Ouro-2.6B | Native + Aux | 192 | 0.0 | 0.0 | 0.0 |
| Ouro-2.6B | Marlin (M=4) | 192 | 99.6 | 100.0 | 100.0 |
| Huginn-3.5B | Native + Aux | 68 | 0.0 | 0.0 | N/A |
| Huginn-3.5B | Marlin (M=4) | 72 | 99.2 | 97.4 | 99.0 |
| NVIDIA Dory 1.0-4B | Native + Aux (R=4) | 96 | 0.0 | 0.0 | 0.0 |
| NVIDIA Dory 1.0-4B | Marlin (M=4, 1+1) | 72 (-25%) | 98.4 | 94.7 | 99.0 |

四组模型的 Native + Aux 基线在已报告的三项指标上全是 0.0%，接入 `M=4` 的 Marlin 后，严格两跳准确率落在 98.4% 到 99.6% 之间。Ouro-1.4B 和 Ouro-2.6B 的 prefill 次数保持不变；Huginn-3.5B 从 68 增到 72；NVIDIA Dory 1.0-4B 则从 96 次降到 72 次，减少 25%。

从这个对比看，把中间状态写回可读取的嵌入槽位，确实直接作用在“跨循环保留与组合中间结果”这个瓶颈上，而不只是改变答题风格。限制是任务本身很专门：$n=243$、实体不泄漏的合成两跳设置，和前面的 MATH、GPQA、真实代码评测并不是同一种难度来源，不能由此直接推断开放域多跳问答也会有同样幅度。

## 本地运行和复现入口

想直接试 Marlin-4B，最省事的是 Ollama，拉取命令已经绑定 `Q4_K_M`、简短系统提示和 `temperature=0.0`：

```bash
ollama run hf.co/SimeronAI/Marlin-4B --hidethinking
```

也可以手动下载 GGUF 和 Modelfile 再创建本地模型：

```bash
hf download SimeronAI/Marlin-4B Marlin-4B-Q4_K_M.gguf Modelfile --local-dir .
ollama create marlin-4b -f Modelfile
ollama run marlin-4b --hidethinking
```

在 macOS 上用 llama.cpp，仓库给出了一组叠加速度选项的命令：

```bash
brew upgrade llama.cpp || brew install llama.cpp

llama-cli -hf SimeronAI/Marlin-4B:Q4_K_M \
  -ngl 99 -c 16384 -fa on -ctk q8_0 -ctv q8_0 \
  --reasoning-format deepseek --reasoning-budget 512 \
  --spec-type ngram-simple --temp 0 \
  -sys "Think concisely and directly inside <think>. Give a clear final answer." \
  -p "Write a thread-safe Python TokenBucket rate limiter with refill_rate and capacity."
```

这组参数把 Flash Attention（`-fa on`）、8-bit KV cache（`-ctk q8_0 -ctv q8_0`）、Marlin 的 `B=512` 思考上限（`--reasoning-budget 512`）和零显存占用的 n-gram 投机草稿（`--spec-type ngram-simple`）叠在一起。注意 `-c 16384` 是这条启动命令里的上下文配置，不是模型的上限。Qwen3.5 的 GGUF 需要 llama.cpp >= 1.2.0（build 13368 及以上），以支持融合 `ssm_beta_alpha` 张量。

除本地 GGUF 外，仓库还提供了 vLLM、Google Colab、浏览器和移动端入口，以及 Marlin-4B-Dory 的 NVIDIA Automodel 运行方式：

```bash
vllm serve SimeronAI/Marlin-4B --dtype bfloat16 --max-model-len 32768 --reasoning-parser deepseek_r1
```

团队称 Marlin-4B 在免费 Colab T4 GPU 上能跑到约 60 tok/s，也可以在 Hugging Face Space 浏览器里试，或通过 PocketPal AI（iOS/Android）和 LM Studio 下载 `Marlin-4B-Q4_K_M.gguf`。这些速度和体验数字目前来自团队仓库说明，而非独立第三方复测。

如果要安装 PyTorch 原语或复现 Paper 1，仓库提供了完整脚本：

```bash
git clone https://github.com/simeronAI/marlin.git
cd marlin
pip install -e .
python -m unittest discover -s tests -v
```

复现 Paper 1 需先 `pip install -r requirements.txt`，其中 Ouro 和 Huginn 对应 `transformers==4.57.6`，NVIDIA Dory 1.0-4B 对应 `transformers>=5.27.1`。实验目录覆盖 Dory 与 Huginn 全量微调、Ouro/Huginn 多槽桥接提交、匹配 epoch 的对照、100 跳外推与 GSM8K、Wikipedia 两跳事实以及消融和延迟测试，脚本名分别为 `experiments/dory_and_huginn_fullft.py`、`experiments/balesni_ouro_huginn.py`、`experiments/matched_1ep_controls.py`、`experiments/extrapolation_100hop_and_gsm8k.py`、`experiments/wikipedia_twohopfact.py` 和 `experiments/ablations_and_latency.py`。

回到开头的 2.6 GB 和 66.0%：Marlin 最值得关注的不是“4B 打败一切大模型”——数据明确不支持这一点——而是它用零新增参数的方式改写了循环模型的中间状态存取，在小内存预算里拿到了有竞争力的综合均分、突出的 MATH/HumanEval 表现和很快的本机解码。如果你正在做端侧部署，可以先用 Ollama 版本验证自己的任务；如果你研究循环推理或隐藏状态记忆，Paper 1 从 0% 到接近 99% 的两跳结果和自蒸馏 Dory 对照更有研究价值。判断时需要记住三个边界：不同数学评分器会明显移动分数、LiveCodeBench 与指令遵循并非全面占优、多数速度和综合对比数字仍来自作者团队的评测仓库。

> 本文参考自 [Marlin: Recurrent KV Memory for Looped Language Models](https://github.com/simeronAI/marlin)