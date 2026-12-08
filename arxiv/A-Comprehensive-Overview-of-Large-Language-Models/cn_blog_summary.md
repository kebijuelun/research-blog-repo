# LLM 全景综述：40+ 模型的架构、训练与对齐技术地图

大模型迭代太快、论文读不过来怎么办？这篇综述把 T5、GPT-3、PaLM、LLaMA、DeepSeek 等 40 多个 10B 参数以上的 LLM 汇成一张"技术地图"，核心思路是不追热点、逐模型拆解"哪处设计改动带来什么收益"。最亮的数字：Chinchilla 用 70B 参数 + 4 倍数据（1.4T token）在同等算力下反超 280B 的 Gopher；RETRO 用 11B 的检索增强模型直接打平 540B 的 PaLM。

## 背景：LLM 的积木箱

- **分词与位置编码**：数字切分方式决定算术能力（Goat 因此击败 GPT-4）；ALiBi 支持零样本长度外推（BLOOM），RoPE 是 LLaMA、PaLM 标配。
- **Attention 变体**：标准复杂度 O(n²)，Flash Attention 分块计算把 StarCoder 上下文扩到 8k。
- **激活函数**：SwiGLU 成为 PaLM、LLaMA、DeepSeek 主流标配。
- **归一化**：pre-norm 稳定但损害微调，GLM-130B 改用 DeepNorm。
- **分布式**：3D 并行（数据+张量+流水线）是 PaLM、BLOOM、OPT 标配，盘古做到 5D。
- **Scaling Law**：Chinchilla 给出实用结论——参数翻倍，训练 token 也应翻倍；DeepSeek 进一步拟合出 batch size、学习率、模型大小、数据量随算力预算 C 的显式公式：算力越大，batch 越大、学习率越小。

## 预训练模型全景

- **GPT-3（175B）**：few-shot 媲美微调 SOTA，规模本身即能力。
- **PaLM（540B）**：并联 Attention+FFN 提速 15%；"loss spike 回滚 checkpoint + 跳批"被后世沿用；540B 模型记住了约 2.4% 的训练数据。
- **LLaMA-1**：65B 参数战平多数 540B 级模型；"小模型+多数据"成为潮流。
- **GLaM（1.2T MoE）**：每 token 只激活 top-2 专家，性能超 GPT-3，能耗仅其 **1/3**。
- **PanGu-Σ（1.085T）**：随机路由专家（RRE），可持续学习不遗忘，还能无损抽出领域子模型。
- **DeepSeek-v2（67B MoE）**：MLA 压缩 KV cache，推理吞吐提升 **5.76 倍**，性能优于 MHA/GQA/MQA。
- **代码模型**：Codex 重复采样 100 次让 77.5% 题目通过测试，成就了 Copilot；AlphaCode 排名超过 54.3% 的竞赛选手，验证了"浅编码器+深解码器"更高效。

## 微调：让模型听懂人话

- **指令微调**：任务越多越好；成本极低——PaLM 540B 微调只花预训练算力的 **0.2%**。
- **合成数据**：Self-Instruct 只用 175 个种子任务生成 5.2 万条指令，效果反超 1600+ 任务手工数据 33%；Alpaca、Vicuna 皆源于此。
- **对齐**：InstructGPT 三段式 SFT→奖励模型→PPO；DPO、RAFT 等绕过 RL 的方案性能持平甚至更优，单卡即可玩转。LIMA 仅用 **1000 条** 高质量样本微调 65B 模型，比肩 GPT-4——数据质量远比数量重要。

## 能力扩展与增效

- **检索增强**：7.5B 的 RETRO 打平 280B 的 Gopher，检索必须预训练阶段就接入，事后补救无效。
- **长上下文**：位置插值只需 1000 步微调即可扩窗且不损性能。
- **高效化**：Prompt Tuning 只训 0.001%-3% 额外参数；QLoRA 在 4-bit 底座上微调，普通显卡可训大模型。

## 评测与结论

GPT-4 领跑 MMLU（86.4）和 GSM8K（92.0）；但 TruthfulQA 榜首仅 **57 分**，真实性是所有模型的共同短板。

总结来看：架构层面 pre-norm、RoPE/ALiBi、SwiGLU、MoE 是验证过的"标准件"；训练层面 Chinchilla 定律取代"唯参数论"；能力扩展上 RAG、MLA、合成数据把成本打下几个数量级。未来竞争焦点正从"堆规模"转向"单位算力的智能密度"。

> 本文参考自 [A Comprehensive Overview of Large Language Models](https://arxiv.org/abs/2307.06435)