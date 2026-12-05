# Qwen4-35B-A3B：3.8B 激活参数，混合注意力撑起百万上下文

一个总参数约 560 亿、每个 token 只激活约 38 亿参数的多模态模型，原生支持 100 万 token 上下文，文本、图片、视频都能直接输入，还允许商用（Apache-2.0）——这是阿里 Qwen 团队发布的 Qwen4-35B-A3B。Hugging Face 与 Qwen 团队合作，发布当天就打通了 transformers、llama.cpp、vLLM、SGLang、MLX 等全链路支持。

## 架构：混合注意力 + 一张 205 亿参数的查找表

文本解码器由「3 层 Gated DeltaNet + 1 层 Qwen Sparse Attention（QSA）」循环堆叠十次。Gated DeltaNet 是线性注意力，读长序列开销不随上下文膨胀，负责低成本扫读；QSA 让当前 token 通过一个小型索引器回看任意位置的个别 token，每次查询最多选中 2048 个，把长上下文代价压缩成「稀疏检索 + 定点精读」。层间用 4 条残差流加学习到的门控传递信息，提供多条并行信息通道。

![qwen4-arch.png](images/qwen4-arch.png)

> 图解：Qwen4-35B-A3B 架构总览。

最「重」的部件是第二个解码器层挂载的逐层 N-gram 嵌入表（PLE）：205 亿参数，占总参数三分之一以上，但每个 token 只读 16 行。它本质上是局部上下文的查表缓存，参数多、激活极少。视觉部分由独立 ViT 编码：图像切成 16×16 patch，视频按每秒 2 帧采样。

## 跑分与推理实测

Qwen 团队公布的基准显示，这个 35B 总参数、3.8B 激活的模型表现贴近体量更大的 Qwen 3.8 Flash Next，个别任务更好——说明混合架构方向有效。但数字来自发布方自测，第三方复现还需时间。

部署链路已覆盖从笔记本到 H200 集群。llama.cpp 提供三档 GGUF 量化，MTP 投机解码开箱即用：团队在 Apple Silicon M5 上配 Q4 量化加 3 个草稿 token 实测，生成速度提升 22%。服务器端配方为单张 H200 141GB、开 MTP：vLLM 单请求约 330 token/s（首 token 约 90 ms），64 并发约 2,660 输出 token/s；SGLang 分别约 260 token/s、80 ms、2,180 token/s。oMLX 还把 PLE 卸载到 SSD，正适合这张「读得多、算得少」的大表。

## 强化学习微调：一个值得记住的反差

发布博客附带一条完整的 TRL 异步 GRPO 流水线，训练模型对安全告警做分诊并引用证据。结果很能说明问题：训练 rollout 的平均奖励整体上升，但在同一个 12 题留出 CyberDefense Bench 上，基础模型通过 4/12，第 50 步的 adapter 通过 6/12，第 100 步反而只有 3/12——最早的 checkpoint 最好。团队建议用留出基准而非训练奖励来挑 checkpoint：reward 曲线涨不代表下游能力涨。

## 结语

如果你的场景需要百万 token 级上下文、图文视频混合输入，又想压在一个 H200 甚至 Apple Silicon 本地设备上，Qwen4-35B-A3B 是目前少数把这些同时做进一个 Apache-2.0 模型的选择。保留的疑问有二：基准和吞吐数字尚待第三方在真实 1M 长文档任务上验证；后训练需要仔细做留出评估。本地用户最直接的起步方式是 GGUF Q4_K_M 加 MTP 投机解码——22% 的加速是原文实测里性价比最高的一档。

> 本文参考自 [Welcome Qwen 4: Cutting-edge intelligence on-device](https://huggingface.co/blog/qwen4)