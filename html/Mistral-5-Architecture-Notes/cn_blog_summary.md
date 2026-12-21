# Mistral 5：三项架构改动如何削减推理开销

Mistral 5 Flash 有 4220 亿参数，每个 token 只激活约 240 亿；Mistral 5 Nano 有 950 亿参数，激活约 70 亿。除了混合专家架构拉大单次计算量与参数总量的差距，更值得关注的是二者如何组合稀疏注意力、线性注意力和可并行专家层，控制长上下文推理成本。

## 三项改动分别减少什么

Nano 的 40 个解码器模块中，仅 8 个使用 softmax 注意力，其余 32 个使用线性注意力。前者采用稀疏多查询注意力（MQA）：所有查询头共享一组键、值，索引器为新 token 最多选择 2,048 个历史位置。在 100 万 token 窗口中，读取比例约为 0.2%；但未选中的键和值仍须保留，KV 缓存不会同步缩减。

线性注意力部分采用 Gated DeltaProduct，以固定大小的记忆矩阵替代对全部历史的显式注意力，并在一次读取前连续更新状态三次。原文没有给出这项改动的独立消融收益。第三项 Shortcut Latent MoE 则让路由器及 10 个路由专家在注意力之前取得输入，与注意力并行运行，仅共享专家等待注意力输出；Flash 的专家空间也从原始 5,632 维降至 1,536 维。

## 综合接近，编程差距更大

据 Sebastian Raschka 引用的 Artificial Analysis 截至 2026 年 12 月 17 日结果，两款 Mistral 5 均使用最大推理强度。Flash 的智能指数为 40.38，DeepSeek V4.1 Flash 1214 为 40.64，Nano 为 35.64。编程智能体指数分别为 43.07、48.99 和 31.27，其中前两者分别使用 Mistral Vibe 与 DeepSeek Harness。DeepSeek 在未启用上下文压缩的 Terminal-Bench-Science 测试中，约 41% 的尝试因上下文耗尽而失败；编程测试还同时改变了模型、工具链和任务集合，因此不能把差距单独归因于架构或工具。

## 本地运行仍受内存与速度约束

作者在 DGX Spark 上用 llama.cpp 测试纯文本 GGUF 版 Nano，专家权重为 4-bit MXFP4、骨干为 BF16，生成约 22 tokens/sec。相同硬件上，Qwen4-35B-A3B 即使将 n-gram 表按需放在 SSD，生成仍约快 2.5 倍，推理峰值内存低 34.4 GiB；但两模型使用不同构建版本，运行次数也不同，不能推广为普遍排名。

另将 Nano 的上下文窗口配置为 1,048,576 token，内存为 77.5 GiB，8,192 token 时为 56.2 GiB。这里并未真正输入百万 token，最长提示仅 30,720 token。可见稀疏注意力减少的是读取量，并未消除 KV 与大窗口计算缓冲区的成本；三项改动的独立收益仍需消融实验确认。

> 本文参考自 [Mistral 5 Architecture Notes](https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html)