# DFlash2：草稿树让端侧 LFM3 最高提速 4.5 倍

在手机和笔记本上跑 4-bit 量化的 LFM3，解码常卡在逐 token 串行生成：内存带宽和串行步数先成瓶颈，算力却有余量。Liquid AI 的 LFM3-DFlash2 drafter 家族包含面向 LFM3-1.7B 和多模态模型 LFM3-VL-2B 的两个草稿模型。团队自测显示，推荐采样参数下 LFM3-1.7B 在 Apple M5 Max 达 1,353 tokens/s（基线 400 的 3.4 倍），在 Samsung Galaxy S26 Ultra 达 178 tokens/s（基线 40 的 4.5 倍）；修改版拒绝采样保证输出分布与目标模型单独运行一致。

## 草稿树与按接受率选模

推测解码让小模型先猜、目标模型批量验证，前提是猜得准且多。DFlash 一次前向吐出整块 token，DFlash2 再按整条路径概率把多个位置的高分候选组织成草稿树：把握大时退化为长链，把握不足时分出备选分支，避免一个词跑偏导致整段作废。目标模型借注意力掩码一次验证整棵树，各节点只关注提示词和祖先节点，分支互不干扰。

两个 drafter 均为 338.8M 参数，每次起草后续 15 个 token（块大小 16），在 BF16 模型的 rollout 上训练。部署时配合的是 4-bit 目标模型，团队改为每个 epoch 直接测 4-bit 模型上的接受率来挑 checkpoint，而非看验证集 loss。M5 Max 用公开的 Q4_0 QAD 权重，S26 Ultra 用 Snapdragon NPU 的 4-bit 格式，团队报告两者与 BF16 足够接近，同一 drafter 无需分别重训。

## 实测条件与适用边界

测试来自团队自研引擎（Apple 版 `lfm3-metal`），统一 batch size 1、4-bit 目标及 temperature 0.1、top-k 50、repetition penalty 1.1，文本用五个 SpecForge 测试集、视觉用 MMSpec 划分并等权汇总。树大小按内存带宽与算力之比调优：M5 Max 设为 15，LFM3-1.7B 各文本集均超 1,000 tokens/s，LFM3-VL-2B 达 1,283 tokens/s（基线 426 的 3.0 倍）；S26 Ultra 设为 34，LFM3-VL-2B 从 51 升至 195 tokens/s（3.8 倍）。手机端全程跑在 NPU 上，178 tokens/s 是发热后的持续速度而非峰值；文本每次验证平均接受 5.4 个 token（M5 Max 为 5.1），更宽的树未换来线性接受长度，但额外候选在 NPU 承受范围内转化成了吞吐。

这套方案以设备有富余算力换取更少串行步数。`lfm3-metal` 支持 Mac 和 iPhone，但要求 Metal 4 Neural Accelerators（M5 或 A19 及更新芯片）；M4 等余量较少的设备更适合同合集的 DSpark drafter。Mac 上克隆 `lfm3-metal` 仓库后执行 `make` 与 `uv run chat.py`（视觉加 `--vision`）即可，首次运行自动下载 Q4_0 模型和 drafter，团队估计约一分钟，模型亦在 Hugging Face 的 LFM3 Drafters 合集与 `docs.liquid.ai` 提供。

回到开头 4-bit LFM3 端侧解码慢的问题，DFlash2 的加速倍数依赖树大小、采样参数和 4-bit 格式共同配合；以上性能均为团队自测，覆盖特定测试集与参数下的表现，换到自己的设备和负载前仍需实测。

> 本文参考自 [Up to 4.5x faster LFM3 on laptops and phones with DFlash2 drafters](https://huggingface.co/blog/LiquidAI/lfm3-dflash2)