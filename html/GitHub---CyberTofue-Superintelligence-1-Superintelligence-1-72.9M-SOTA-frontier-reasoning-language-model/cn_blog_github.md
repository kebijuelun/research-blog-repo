# Superintelligence 1：72.9M参数小模型如何跑赢GPT-3

一个只有 7290 万参数的语言模型，在小学数学题集 GSM8K 上拿到了 18.95% 的单次回答准确率，而参数量是它 2400 倍的 GPT-3（175B）在同一基准上的参考数字是 15.6%。这是开源项目 Superintelligence 1 在 GitHub 仓库中报告的结果。除了 GPT-3，团队列出的对比对象还包括 LLaMA-1 13B、Gemma 1 2B、LaMDA 137B 等更大的模型，而它的预训练数据量仅为 20B token。项目方称，这比现代小模型常用的训练量少了 100 到 300 倍。

对关注小模型、端侧部署或强化学习训练的人来说，这个项目的价值不在于“小模型已经能替代大模型”，而在于它公开了一套相当完整的现代小模型配方：窄而深的网络结构、跨层注意力残差、分阶段数据课程、可控思考长度的监督微调，再加上两轮带预算约束的强化学习。仓库同时给出了训练代码、评测命令和本地推理方式，因此这些数字可以动手核验。当然，目前榜单数字主要来自团队自报，绝对分数也仍然很低，下文具体拆开看。

## 基准成绩：赢过哪些大模型，又没赢过谁

先看团队给出的核心定位：Superintelligence 1（当前版本 v1.1.0，72.9M 参数，预训练 20B token）在 GSM8K 数学推理上击败了所有 400M 参数以下的主要开源模型，同时超过了 Gemma 1 2B、TinyLlama 1.1B、Qwen1.5 0.5B、Falcon 7B、Llama-2 7B、LLaMA-1 13B、LaMDA 137B 和 GPT-3 175B。在竞赛数学 MATH-500 上，它的单次回答超过了 Llama-2 13B；在科学推理 ARC-Challenge 上，则超过了 BLOOM 1.7B 和 Pythia 1B。

下面这张图对应数学推理部分的对比：

![GSM8K 基准对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---CyberTofue-Superintelligence-1-Superintelligence-1-72.9M-SOTA-frontier-reasoning-language-model/images/bench-gsm8k.png)

> 图解：该图展示 Superintelligence 1 与更大参数模型在 GSM8K 上的成绩对比。结合仓库表格，单次回答准确率为 18.95%，8 次采样多数投票后升至 23.58%；图中具体柱高与标注以仓库原图为准。

科学与常识推理部分的对比如下：

![科学推理基准对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---CyberTofue-Superintelligence-1-Superintelligence-1-72.9M-SOTA-frontier-reasoning-language-model/images/bench-science.png)

> 图解：该图对应 ARC-Challenge、SciQ 等科学推理基准的横向对比。根据表格，Superintelligence 1 在 ARC-Challenge 上为 27.30%，略高于 BLOOM 1.7B 的 26.9%；在 SciQ 上为 79.40%，高于表中列出的 OPT、Pythia 和 GPT-Neo 等同尺寸或更小模型。

通用基准的表现则反映了小模型的典型边界：

![通用基准对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---CyberTofue-Superintelligence-1-Superintelligence-1-72.9M-SOTA-frontier-reasoning-language-model/images/bench-general.png)

> 图解：该图展示 ARC-Easy、WinoGrande、HellaSwag、PIQA 等通用理解与常识任务的对比。Superintelligence 1 在这些项目上领先的是 OPT-125M、GPT-2 124M、Pythia 70M 这一量级的早期或同规模模型，优势幅度多在几个百分点以内。

完整的基准表格保留了单次回答、投票和 pass@8 等不同口径，阅读时需要把条件一起带上：

| Benchmark | Superintelligence 1 (72.9M) | Notable Larger & Peer Models Beaten |
| --- | --- | --- |
| GSM8K | 18.95% (23.58% with 8-try voting) | LLaMA-1 13B (17.8%, 178x), Gemma 1 2B (17.7%, 27x), MobileLLM-R1 140M (16.3%, 210x data), GPT-3 175B (15.6%, 2,400x), Llama-2 7B (14.6%, 96x), LaMDA 137B (14.3%, 1,879x), Qwen1.5 0.5B (12.2%, 7x), LLaMA-1 7B (11.0%), SmolLM2 360M (7.4%, 200x data), Falcon 7B (6.8%), TinyLlama 1.1B (1.4%, 150x data), Gemma 3 270M (1.4%, 300x data), SmolLM2 135M (1.4%) |
| MATH-500 | 4.00% (7.20% maj@8 · 19.00% pass@8) | Single-try beats Llama-2 13B (3.9%, 178x), LLaMA-1 13B (3.9%), LLaMA-1 7B (2.9%), Llama-2 7B (2.5%), PaLM 8B (1.5%); 8-try voting also beats GPT-3 175B (5.2%) & MobileLLM-R1 140M Base (4.6%) |
| ARC-Challenge | 27.30% | BLOOM 1.7B (26.9%, 23x), Pythia 1B (26.5%, 14x), BLOOM 1.1B (25.7%, 15x), Pythia 410M (24.3%), BLOOM 560M (24.1%), OPT-350M (23.9%), Pythia 160M (23.3%), OPT-125M (22.8%), GPT-2 124M (22.7%), Pythia 70M (22.1%) |
| SciQ | 79.40% | OPT-125M (75.1%), OPT-350M (74.8%, 4.8x), Pythia 160M (74.1%), Pythia 70M (60.1%), GPT-Neo 125M (55.0%) |
| ARC-Easy | 47.52% | OPT-350M (44.0%, 4.8x), GPT-2 124M (43.8%), Pythia 160M (43.5%), OPT-125M (43.5%), GPT-Neo 125M (38.5%), Pythia 70M (37.4%) |
| WinoGrande | 50.91% | BLOOM 560M (50.4%, 7.7x), OPT-125M (50.3%), GPT-Neo 125M (49.1%), GPT-2 124M (48.5%) |
| HellaSwag | 31.79% | OPT-125M (31.3%), GPT-2 124M (31.1%), Pythia 160M (30.2%), Pythia 70M (27.3%) |
| PIQA | 58.71% | Pythia 70M (53.2%) |

这张表里有几个细节比“超越 2400 倍大模型”的口号更值得琢磨。

第一，超越的对象主要是 GPT-3、LaMDA、LLaMA-1、BLOOM 这一代较早的基座模型，而不是当前的前沿推理模型。18.95% 的 GSM8K 单次准确率和 4.00% 的 MATH-500 单次准确率，放在今天的实用标准下仍然属于较低水平。

第二，表格里的“倍数”混用了参数倍数和训练数据倍数。比如对比 LLaMA-1 13B 的 178x、对比 GPT-3 的 2,400x，指的是参数量之比；而对比 MobileLLM-R1 140M 标注的 210x data、对比 TinyLlama 1.1B 的 150x data，说的是训练 token 量差距。把这两类倍数放在一起看时，需要分开理解。

第三，投票和采样口径对结果影响很大。MATH-500 单次只有 4.00%，8 次多数投票（maj@8）是 7.20%，而 pass@8（8 次里至少答对一次的比例）能达到 19.00%，后者不能直接拿来和其他模型的单次或投票成绩比。README 没有详细列出 GPT-3 等大模型参考分数的 few-shot 设置和解码温度，这是复现对比时需要留意的缺口。

仓库为其中 6 个常识与科学任务给出了 `lm-eval` 复现命令：

```bash
pip install lm-eval accelerate
lm_eval --model hf \
  --model_args pretrained=plasmova/Superintelligence-1,trust_remote_code=True,dtype=bfloat16 \
  --tasks arc_easy,arc_challenge,hellaswag,piqa,winogrande,sciq \
  --batch_size 64
```

## 架构：窄而深的模型，把容量花在“深度信息流”上

Superintelligence 1 是一个 decoder-only Transformer，72.9M 参数被分配成 20 层、`d_model` 为 512 的“深而窄”结构，上下文长度 2048。层数多、宽度窄的好处是逐步变换的链条更长，代价是单步矩阵乘法的并行宽度较小；这类设计在小参数预算下，通常希望用深度换表征的加工步数。

注意力部分使用了 8 个查询头、2 个 KV 头的分组查询注意力（GQA），并叠加了几项改动：

- **分块注意力残差（Block AttnRes）**：跨 5 个深度块，用可学习的深度维度 softmax 注意力替代固定的残差相加。普通残差连接相当于把每一层的输出按固定权重 1 累加起来；AttnRes 则让模型自己学习“当前这一层该从前面哪些深度块多取一点信息”。类比来说，固定残差像把所有草稿等权装订在一起，而注意力残差允许模型按页挑选内容。它的边界在于，这仍然是在残差信息流内做加权，并没有增加参数规模本身。
- **注意力内部稳定化**：采用 QK normalization 稳定查询和键的点积尺度，配合 Value Residual connections（值残差连接）和按注意力头划分的 Gated Attention（门控注意力），让不同头可以更灵活地控制输出通量。
- **混合窗口注意力**：使用 1024 的滑动窗口局部注意力，每第 4 层（包括最后一层）使用全局注意力，并用融合的文内 FlexAttention 掩码把同一篇文档内部隔开、跨文档屏蔽。滑动窗口限制了大部分层只能看附近 1024 个 token，从而降低长序列开销；穿插的全局层则负责把远距离信息串起来。窗口之外的 token 在非全局层看不到，这是用覆盖范围换效率的明确取舍。
- **其他稳定与生成配置**：归一化采用 Sandwich RMSNorm（子层前后各一次 RMSNorm），前馈网络用 SwiGLU（`d_ff` 为 1408），输入输出嵌入权重共享（tied embeddings）以节省参数；位置编码使用双基频共享 RoPE（局部 theta 10k、全局 100k），让局部位置和全局位置有不同的旋转周期尺度。最终输出 logits 还做了 30.0 的 soft-capping，避免极少数 logit 数值过大主导 softmax。模型原生支持 KV cache，方便快速生成和强化学习 rollout。

优化器方面没有只用标准的 AdamW，而是采用了 NorMuon（按神经元归一化的 Muon 类优化器）配合 Polar Switch（PS2-55）正交化，再结合 Cautious Weight Decay（谨慎权重衰减）与融合的 AdamW，学习率调度使用 1-sqrt WSD（预热—稳定—衰减）方案，并原生支持 `torchrun` 多卡 DDP 训练。

## 训练流程：20B token 如何分四步花出去

整个训练管线分成预训练、监督微调、推理强化学习，以及 v1.1.0 追加的多轮打磨与第二轮强化学习四个阶段。仓库把各阶段拆成了独立脚本，方便单阶段复现或修改。

**预训练**只跑 20B token，采用 70/30 的两阶段数据课程（curriculum），混合通用文本、教育内容、原始代码、数学和推理数据，即先用较高比例的通用与基础内容打底，再逐步提高数学、代码和推理数据的比例（仓库只给出 70/30 的两阶段比例与数据类别，未在 README 中展开两阶段各自的具体配比细节）。数据侧做了 `data/` 本地缓存、文档内注意力与边界 loss 掩码（避免模型学习跨文档续写）、后台预取和 DDP 扩展，并支持即时断点恢复。

**监督微调（SFT）**的目标是让模型学会简洁的思维链（concise-CoT）和多轮对话。蒸馏与训练数据来源包括 OpenMathInstruct-2、MetaMathQA、GSM8K、Hendrycks MATH、SciQ、OpenCodeReasoning、AI2 ARC，以及 Llama-Nemotron Chat 和 SmolTalk2。这里一个关键设计是把推理努力程度（reasoning effort）直接训进 `<think>...</think>` 标签里。训练技巧包括按长度排序的 microbatching（减少短序列填充浪费）、零权重衰减、按对话轮次屏蔽助手之外的 loss、留出验证集挑选 checkpoint，以及在训练中跑实时贪心解码基准评测。

**推理强化学习（RL）**把三种方法组合到了一起：预算感知的 SAPO（Soft Adaptive Policy Optimization，软自适应策略优化）、Dr. GRPO 和 DAPO。从 README 列出的机制看，重点处理的是小模型 RL 最容易出问题的几个地方：平滑且非对称的温度门控信任区域限制单步更新幅度；按序列归一化 loss，避免长回答或短回答在梯度里权重失衡；严格只按答案正确性做动态采样（accuracy-only dynamic sampling），把训练算力集中在模型“有时会做对、有时做错”的难题上，而不是全对或全错的样本；并行多提示词、带 KV cache 的 rollout 加速采样；再用 effort-budget rewards（思考预算奖励）把回答长度或推理开销纳入奖励约束。验证环节同时跟踪留出的 GSM8K、MATH、ARC 和 WikiText-103 的 loss，兼顾推理正确率与基础语言能力不退化。

到了 **v1.1.0**，团队在原有模型基础上先做了一轮 KL 锚定的多轮对话与推理打磨（`polish.py`，KL 锚定防止微调偏离参考模型太远），随后跑了第二轮可验证数学与科学强化学习（`grpo_r2.py`）。团队报告这一轮主要修复了多轮对话中的注意力与停止行为问题，并带来了可测量的分数提升：GSM8K 单次准确率提升 1.44 个百分点、8 次多数投票提升 1.59 个百分点；MATH-500 的 maj@8 提升 1.00 个百分点、maj@4 提升 2.00 个百分点、pass@8 提升 1.20 个百分点；WinoGrande 提升 1.50 个百分点，ARC-Challenge、ARC-Easy 和 HellaSwag 分别提升 0.68、0.17 和 0.16 个百分点，WikiText-103 的 loss 也有改善。现在的 18.95% GSM8K 成绩正是这轮打磨后的结果。

## 推理时控制思考长度，以及怎么跑起来

模型在推理时通过 system prompt 控制推理深度，不需要换模型权重：

- `Reasoning effort: none`：直接给出最终答案，`<think></think>` 为空
- `Reasoning effort: low`：简短推理
- `Reasoning effort: medium`：均衡的分步推理
- `Reasoning effort: high`：扩展的多步推理

这种设计的实用之处在于，同一个 72.9M 模型可以根据任务难度在延迟和正确率之间切换。不过要注意，更高档位只是引导它生成更长的思考链，并不意味着小模型的能力上限会因此突破。

如果想本地训练，仓库提供了单卡和 8 卡 DDP 的入口，所有下载的数据集、流式缓存、清单和 tokenizer 文件都会存在 `data/` 目录下复用：

```bash
git clone https://github.com/CyberTofue/Superintelligence-1.git
cd Superintelligence-1
python -m pip install torch datasets transformers safetensors
# 单 GPU
python main.py
# 多 GPU DDP
torchrun --nproc_per_node=8 main.py
```

下载数据集遇到 Hugging Face Hub 限流时，可以设置 `HF_TOKEN` 环境变量。所有调参项集中在 `config.py` 中，路径使用相对路径以便迁移机器。训练完成后运行 `python export.py` 可以把最新完成的 checkpoint 导出为 Hugging Face 格式，供 `trust_remote_code` 加载。

如果只想部署推理，官方提供了支持 Superintelligence 1 到 4 的 vLLM 插件：

```bash
pip install git+https://github.com/CyberTofue/superintelligence-vllm.git
vllm serve plasmova/Superintelligence-1 --trust-remote-code --dtype bfloat16
```

本地 CPU 或轻量设备场景可以走 llama.cpp 和 Ollama 路线。预量化 GGUF 权重（F16、Q8_0、Q4_K_M）发布在 `plasmova/Superintelligence-1-GGUF`，原生转换与 C++ 推理支持在作者维护的 llama.cpp `superintelligence` 分支上（因为模型用了自定义结构，原版 llama.cpp 主干暂时不能直接用）：

```bash
git clone -b superintelligence https://github.com/CyberTofue/llama.cpp.git
cd llama.cpp
cmake -B build && cmake --build build --config Release -j
python convert_hf_to_gguf.py plasmova/Superintelligence-1 --remote --outfile superintelligence-1-f16.gguf --outtype f16
./build/bin/llama-quantize superintelligence-1-f16.gguf superintelligence-1-q4_k_m.gguf Q4_K_M
./build/bin/llama-cli -m superintelligence-1-q4_k_m.gguf -sys "Reasoning effort: medium"
```

仓库的文件结构也比较清晰，适合按阶段读代码或改配置：

| File | Purpose |
| --- | --- |
| main.py | Entry point, DDP setup, and automatic stage orchestration |
| config.py | Model, optimizer, effort-budget, and training configuration |
| tokenizer.py | Phi-3 tokenizer loader with local data/ caching |
| data.py | Streaming data mixture, local caching, prefetching, and validation loader |
| model.py | Transformer architecture with Block AttnRes, FlexAttention, and KV cache |
| train.py | Single-GPU / DDP pretraining, NorMuon Polar Switch + CWD, 1-sqrt WSD, eval, and sampling |
| sft.py | Effort-bucketed concise CoT and multi-turn chat SFT with length-sorted batching |
| grpo.py | Budget-aware SAPO + Dr. GRPO + DAPO reasoning post-training |
| polish.py | KL-anchored multi-turn chat and reasoning polish (v1.1.0) |
| grpo_r2.py | Round 2 verifiable math and science SAPO/GRPO RL (v1.1.0) |
| checkpoints.py | Checkpoint saving, loading, and stage tracking |
| export.py | Hugging Face export |

从文件分工能看出两个值得借鉴的工程细节：一是 tokenizer 直接复用 Phi-3，省掉了在小语料上重新训词表的成本；二是 SFT、第一轮 RL、多轮 polish 和第二轮 RL 各自独立成文件，由 `main.py` 编排，`checkpoints.py` 跟踪阶段状态，做消融实验时不需要改动整条流水线。

## 谁值得关注，证据支持到哪里

回到开头那个数字：72.9M 参数在 GSM8K 上超过 GPT-3 175B，依靠的不是把模型压缩出魔法，而是“深而窄的结构 + 20B token 精选课程 + 针对推理链和预算的后训练”。对于想在有限算力上研究小模型推理、测试 Block AttnRes 或预算感知 RL 配方，或者需要极低资源本地部署原型的开发者，这个仓库提供了代码、数据和权重都可触达的起点。

但证据的边界同样清楚：这些分数由项目团队自报，README 没有给出所有对比基线的完整评测设置；模型在 GSM8K 和 MATH-500 上的绝对准确率离可靠解题还很远，而且在 SciQ、WinoGrande、HellaSwag 等项目上领先的多是 OPT-125M、GPT-2 这类早期模型。如果打算试用，最稳妥的第一步不是直接把它接进业务，而是先用仓库给出的 `lm-eval` 命令复现 6 个常识与科学基准，再用 llama.cpp 的 Q4_K_M 量化权重配合不同的 `Reasoning effort` 档位跑几道自己的数学题，实测它的思考预算和正确率是否匹配你的需求。

> 本文参考自 [GitHub - CyberTofue/Superintelligence-1: Superintelligence 1: 72.9M SOTA frontier reasoning language model](https://github.com/CyberTofue/Superintelligence-1)