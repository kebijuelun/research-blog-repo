# Inferrax：按需加载专家，23 GiB 跑 95B MoE

磁盘上占 46.55 GiB 的 Mistral Large 5 95B-A7B，用 Apple MLX 完整加载后要占 42.62 GiB 物理内存。按作者在 64 GiB M5 Max 上的测试，这还会多出 5.20 GiB macOS swap；放到 32–36 GiB 内存的 Pro 机型上，直接超出可用容量。Inferrax 要解决的正是这个问题：用 Rust 和 Metal 4.1 从零写一个不依赖 Python、MLX 运行时或 llama.cpp 的推理引擎，通过只读 `mmap` 读取 MLX SafeTensors 权重，让 95B 模型不住进内存。在 `--expert-cache-mib 19456` 下，作者测得峰值物理占用 23.19 GiB、swap 增量为 0，热解码 91.1 tok/s，是 MLX（58.8 tok/s）的 1.55 倍。

## 把专家驻留变成有上限的调度

MoE 每层专家多、单 token 激活少：Mistral 5 95B-A7B 每层 512 个路由专家只激活 10 个（1.95%），而作者观察到真实会话的专家访问高度倾斜。Inferrax 因此不预加载专家，而是用固定大小的 SLRU GPU slab 池 pinned 热门专家，prefill 扫过的冷专家直接淘汰。Metal 路由器先用约 0.8 ms 算出 top_k，仅为缺失专家发起多线程 SSD 读取，同时 GPU 并行跑注意力和共享 FFN。再叠加 Metal 4.1 NAX 内核，以及由目标模型验证、结果一致的 MTP 或 DFlash2 投机解码，把省下的内存换成吞吐。

缓存上限直接决定速度与占用的平衡点。作者在同一台 M5 Max 上（release 构建、贪心解码、生成 128 token、权重预热）测得：12 GiB 专家缓存上限对应 16.08 GiB 峰值占用、25.5 tok/s 和 572 ms TTFT，比全量 MLX 还慢；19 GiB 上限（面向 36 GiB M5 Pro）对应 23.19 GiB、91.1 tok/s 和 166 ms TTFT；28 GiB 上限让专家充分预热后，占用 24.95 GiB、解码达 160.1 tok/s（2.72×），TTFT 降到 105 ms，而各档新增 swap 均为 0。作为参照，MLX 的 TTFT 为 72–82 ms。也就是说，23.19 GiB 的拆解约为 2.27 GiB 共享权重、19.00 GiB slab 池和 1.92 GiB FP16 KV 等开销。

在 35B 总参、3B 激活的 Qwen4-35B-A3B（4-bit）上，普通贪心的 Inferrax 解码为 182.8/181.1 tok/s（代码/聊天），约为 MLX（81.5/84.9 tok/s）的 2.1–2.2 倍，峰值占用从 19.72 GiB 降到 11.0–12.5 GiB；代价是 TTFT 从 55.4/65.4 ms 升至 71.0/88.2 ms。叠加 MXFP4 DFlash2 后，代码解码达 274.9 tok/s（3.37×），且与目标模型贪心结果完全一致，TTFT 为 74.3 ms。由于 llama.cpp 2.89.0 需要 GGUF 且尚未支持 `mistral_large5`，上述基线均采用 Apple MLX。

## 省内存的代价与适用边界

23 GiB 级驻留依赖加载时共享权重量化。`mxfp4` 把共享权重从原生 `native` 的 4.31 GiB 压到 2.67 GiB（占用拆解中记为 2.27 GiB，原文两处口径并列保留），但作者用 245 步全词表 KLD 测得：平均 KLD 约 0.078，Top-1 一致率从 100% 降到 86.5%（`nvfp4` 为 83.3%），普通解码却从 72.6 tok/s 升到 111.3 tok/s——读取字节数减少缓解了内存带宽瓶颈。要最高保真可选 `native`，要省内存和吞吐就得接受这部分分布偏移。

工程上，`inferrax serve` 自带兼容 OpenAI 和 Anthropic 的 HTTP/SSE 接口，支持流式 reasoning、工具调用和滚动前缀缓存，可直接把 Claude Code 的 `ANTHROPIC_BASE_URL` 指向本地端口。边界也很明确：只支持 Apple Silicon macOS 和文本推理，架构集中在 Mistral Large 5、Qwen4 MoE、Qwen3.5/Qwen3-Next 几类；Metal 4.1 NAX 内核只在 M5 上自动启用，更早机型回退 Metal 3+ 且无基准数据。所有速度均来自作者在 M5 Max 上的测试。

回到开头那台 32–36 GiB 的 Mac：Inferrax 的价值在于用 `--expert-cache-mib` 把内存与速度的选择权交给用户，16–20 GiB 占用即可跑起 95B-A7B 且不触发 swap；代价是更高的 TTFT、4-bit 共享权重带来的精度偏移，以及非 M5 机型尚待自行复现的实际表现。

> 本文参考自 [GitHub - erfanzar/inferrax: Independent Rust + Metal 4.1 LLM inference and serving engine for Apple Silicon — runs 95B MoE models in ~23 GiB RAM](https://github.com/erfanzar/inferrex)