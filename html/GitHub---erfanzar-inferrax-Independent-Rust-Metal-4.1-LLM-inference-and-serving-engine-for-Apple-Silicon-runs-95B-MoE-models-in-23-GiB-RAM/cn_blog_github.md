# Inferrax：按需加载专家，23 GiB 跑 95B MoE

一个磁盘上占 46.55 GiB 的 Mistral Large 5 95B-A7B MoE 模型，用 Apple MLX 完整加载后要占 42.62 GiB 物理内存。按作者在 64 GiB M5 Max 上的测试，这还会额外产生 5.20 GiB 的 macOS swap；到了 32–36 GiB 内存的 Pro 机型上，则直接超出了可用容量。

Inferrax 是一个用 Rust 和 Metal 4.1 从零编写的纯推理引擎，思路是不把整个模型装进内存。在 `--expert-cache-mib 19456` 配置下，作者测得峰值物理占用降到 23.19 GiB、swap 增量为 0，热解码速度达到 91.1 tok/s，是完整加载的 MLX（58.8 tok/s）的 1.55 倍。

Inferrax 直接通过只读 `mmap` 读取 MLX SafeTensors 权重分片，不依赖 Python、MLX 运行时或 llama.cpp，并自带兼容 OpenAI 与 Anthropic 接口的 HTTP/SSE 服务。它的目标场景很明确：只在 Apple Silicon macOS 上运行，目前只做文本推理；多模态附件会被归一化为确定的占位符，以免破坏前缀缓存。

## 为什么 95B MoE 可以不住进内存

MoE（混合专家）模型每层有很多专家子网络，但每个 token 只激活其中一小部分。Mistral 5 95B-A7B 每层有 512 个路由专家，每个 token 只激活 10 个，占 1.95%。传统本地运行时会把整个模型加载或通过 page fault 读入统一内存，相当于为那 98% 用不到的权重常驻买单。作者还观察到，真实会话中的专家访问高度倾斜，超过一半的 checkpoint 数据根本不需要离开 SSD。

围绕这个观察，Inferrax 把专家权重的驻留做成了有硬上限的按需调度，而不是一次性全量映射：

- **零预加载专家**：SafeTensors 分片只读 mmap；非路由的共享权重在加载时重量化为 MXFP4 或 NVFP4，原文前段给出的占用数字是从 4.31 GiB 降到 2.27 GiB（后文量化表与拆解数字的口径差异见下文说明）。
- **路由优先的 prefill 与重叠 I/O**：Metal 路由器先用约 0.8 ms 算出精确的 top_k 专家 ID，只为缺失的专家启动多线程存储读取；与此同时，GPU 继续并行跑注意力和共享 FFN，不等磁盘读完所有专家。
- **硬上限 SLRU GPU slab 池**：热门路由专家固定 pinned 在大小固定的 Metal slab 里。prefill 阶段一次性扫过的冷专家会被干净淘汰，不触发 macOS swap；作者报告所有测试运行的新增 swap 均为 0 B。
- **Metal 4.1 NAX 内核与可验证投机解码**：prefill 使用 `quant_nax_hyb_128x64`，decode 使用 4 行 SIMD 的 `quant_simt_q512`；投机解码支持 DFlash2 或模型自带 MTP，由目标模型验证结果，配合零等待的延迟状态回滚保证输出一致。

![Inferrax 推理与专家调度流水线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---erfanzar-inferrax-Independent-Rust-Metal-4.1-LLM-inference-and-serving-engine-for-Apple-Silicon-runs-95B-MoE-models-in-23-GiB-RAM/images/pipeline-light.png)

> 图解：Inferrax 的推理与专家调度流水线——路由器先选出当步需要的专家，缺失专家从 SSD 异步读入有上限的 GPU slab 池，共享权重与注意力计算在读取期间并行推进。

这套机制的效果可以从内存与速度的对应关系来看。在 36 GiB M5 Pro 上，macOS 默认 GPU wired 上限约为 27 GiB。19 GiB 专家缓存对应的 23.19 GiB 峰值占用由三部分组成：2.27 GiB 共享权重、19.00 GiB SLRU slab 池、1.92 GiB FP16 KV / GDP / arenas。如果把专家缓存继续压小，性能会平滑下降，而不是 OOM 或把系统拖进 swap 抖动：`--expert-cache-mib 16384` 对应 20.3 GiB 占用、52.8 tok/s；`--expert-cache-mib 12288` 对应 16.1 GiB、25.5 tok/s。

![不同专家缓存上限下的内存占用与吞吐关系](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---erfanzar-inferrax-Independent-Rust-Metal-4.1-LLM-inference-and-serving-engine-for-Apple-Silicon-runs-95B-MoE-models-in-23-GiB-RAM/images/memory-light.png)

> 图解：Mistral 5 95B-A7B 在不同专家缓存上限下的内存占用与吞吐关系；缓存越小，常驻专家越少，SSD 读取越频繁，解码速度随之下降。

## 95B 与 35B 实测：省内存和提速分别到什么程度

作者在 Apple M5 Max（40 核 GPU、18 核 CPU、64 GiB 统一内存、macOS 27.3、Metal 4.1）上做了基准测试，全部使用 release 构建、贪心解码、生成 128 个 token，权重预热但 KV/循环状态重新初始化。复现脚本与完整方法在仓库的 `BENCHMARKS.md` 和 `benchmarks/compare.py` 中。

先看 35B 总参、3B 激活的 Qwen4-35B-A3B（4-bit MoE）。普通贪心模式下，Inferrax 的解码速度约为 MLX（mlx 0.32.5 全量加载）的 2.1–2.2 倍，峰值物理占用从 19.72 GiB 降到 11.0–12.5 GiB。代价是首 token 延迟（TTFT）更高：代码任务从 55.4 ms 升到 71.0 ms，聊天任务从 65.4 ms 升到 88.2 ms。叠加 MXFP4 格式的 DFlash2 投机解码后，代码解码达到 274.9 tok/s（3.37×），且与目标模型贪心结果完全一致（exact parity），TTFT 只小幅增加到 74.3 ms。

| Engine & Mode | Coding Decode | Coding TTFT | Chat Decode | Chat TTFT | Peak Phys Footprint |
| --- | --- | --- | --- | --- | --- |
| Apple MLX (mlx 0.32.5, full load) | 81.5 tok/s | 55.4 ms | 84.9 tok/s | 65.4 ms | 19.72 GiB |
| inferrax (ordinary greedy) | 182.8 tok/s (2.2×) | 71.0 ms | 181.1 tok/s (2.1×) | 88.2 ms | 11.0–12.5 GiB |
| inferrax + DFlash2 (mxfp4, exact parity) | 274.9 tok/s (3.37×) | 74.3 ms | 227.5 tok/s (2.68×) | 92.7 ms | 12.51 GiB |

![Qwen4-35B-A3B 上相对 MLX 的加速对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---erfanzar-inferrax-Independent-Rust-Metal-4.1-LLM-inference-and-serving-engine-for-Apple-Silicon-runs-95B-MoE-models-in-23-GiB-RAM/images/speedup-light.gif)

> 图解：Qwen4-35B-A3B 上 Inferrax 相对 Apple MLX 的加速对比（M5 Max，40 核 GPU，64 GiB 内存，贪心解码 128 token）；DFlash2 投机解码在保持贪心结果一致的前提下把代码解码推到 274.9 tok/s。

再看 95B-A7B 的 Mistral 5。这张表最能说明“缓存上限换速度”的关系：12 GiB 专家缓存上限时，实际峰值物理占用是 16.08 GiB，热解码只有 25.5 tok/s，比全量加载的 MLX 慢，TTFT 也拉长到 572 ms。缓存上限提到 19 GiB（面向 36 GiB M5 Pro）后，占用 23.19 GiB、解码 91.1 tok/s；给到 28 GiB 上限让专家充分预热驻留时，实际峰值占用 24.95 GiB，解码达到 160.1 tok/s（2.72×），TTFT 降到 105 ms。作为参照，MLX 全量加载的 TTFT 是 72–82 ms，但占用 42.62 GiB 并多出 5.20 GiB swap。表中 MTP Acc 是 MTP 投机 token 的接受率，各档在 61.2%–66.4% 之间。

| Engine & Memory Profile | Warm Decode | Warm TTFT | MTP Acc | Peak Phys Footprint | Swap Added |
| --- | --- | --- | --- | --- | --- |
| Apple MLX (mlx 0.32.5 + omlx 0.8.8, full load) | 58.8 tok/s | 72–82 ms | — | 42.62 GiB | +5.20 GiB |
| inferrax mxfp4 + MTP (12 GiB cap) | 25.5 tok/s | 572 ms | 61.4% | 16.08 GiB | 0.00 GiB |
| inferrax mxfp4 + MTP (16 GiB cap) | 52.8 tok/s | 253 ms | 61.2% | 20.32 GiB | 0.00 GiB |
| inferrax mxfp4 + MTP (19 GiB cap — M5 Pro) | 91.1 tok/s (1.55×) | 166 ms | 66.4% | 23.19 GiB | 0.00 GiB |
| inferrax mxfp4 + MTP (28 GiB cap — full warm) | 160.1 tok/s (2.72×) | 105 ms | 61.3% | 24.95 GiB | 0.00 GiB |

关于和 llama.cpp 的直接对比，需要说明一个前提：作者指出 llama.cpp 2.89.0 要求 GGUF 格式而不是 MLX SafeTensors，且尚未支持 `mistral_large5`，因此上面的基线是 Apple MLX；`benchmarks/compare.py llama` 只是为 GGUF 用户准备了一个可直接接入的 OpenAI SSE 运行器。

## 加载时量化：省下的内存和付出的精度

共享权重默认保持原生精度（`native`）时占 4.31 GiB。路由专家、小尺寸 router/gate、宽残差 `mix_weight`、`.mtp.` 层，以及 4-bit 格式下的 `lm_head` 默认都保留原生精度，被重量化的主要是其余共享部分。作者用 `examples/quant_kld.rs` 跑了 245 步全词表 KL 散度（KLD），与未修改的原生精度输出对比，衡量量化带来的分布偏移。

| Format | Shared RAM | Mean KLD | Top-1 / Top-5 | Ordinary (lookahead=0) | Built-in MTP (lookahead=3) |
| --- | --- | --- | --- | --- | --- |
| native (default) | 4.31 GiB | 0.00000 | 100.0% / 100.0% | 72.6 tok/s | 140.8 tok/s |
| bf16 | 7.92 GiB | 0.00170 | 98.4% / 100.0% | 42.7 tok/s | 103.7 tok/s |
| int8-row | 4.08 GiB | 0.00259 | 98.0% / 100.0% | — | — |
| mxfp8 | 4.19 GiB | 0.00718 | 95.5% / 100.0% | — | — |
| nvfp4 | 2.76 GiB | 0.07640 | 83.3% / 99.2% | 106.4 tok/s | 171.1 tok/s |
| mxfp4 | 2.67 GiB | 0.07791 | 86.5% / 100.0% | 111.3 tok/s | 160.1 tok/s |
| int4-row | 2.57 GiB | 0.21265 | 76.7% / 97.1% | 117.5 tok/s | 175.0 tok/s |

![共享权重量化的精度与体积权衡](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---erfanzar-inferrax-Independent-Rust-Metal-4.1-LLM-inference-and-serving-engine-for-Apple-Silicon-runs-95B-MoE-models-in-23-GiB-RAM/images/kld-light.gif)

> 图解：Mistral 5 95B-A7B 加载时共享权重量化的精度—体积权衡；mxfp4 与 nvfp4 把共享权重压到约 2.7 GiB，平均 KLD 约 0.078，Top-1 一致率分别降到 86.5% 和 83.3%，但解码吞吐明显高于原生精度。

这张表里有个值得留意的反差：原生精度虽然 Top-1 一致性是 100%，普通解码却只有 72.6 tok/s；`mxfp4` 和 `nvfp4` 的平均 KLD 都在 0.077 左右、Top-1 掉到 83%–87%，解码反而升到 106–111 tok/s。原因是共享权重从 4.31 GiB 压到约 2.7 GiB 后，每步要读的内存字节数大幅减少，内存带宽瓶颈缓解了。`bf16` 则展示了另一个方向：共享权重涨到 7.92 GiB，精度接近无损（Top-1 98.4%），但解码掉到 42.7 tok/s。

追求最高输出保真可以选 `native`，追求 23 GiB 级驻留和吞吐则要接受 4-bit 共享权重带来的分布偏移。另外，表中 mxfp4 的 Shared RAM 是 2.67 GiB，而前文 23.19 GiB 占用的拆解里共享部分记为 2.27 GiB，这两处数字按原文口径并列保留。

## 服务器、终端 HUD 与代码结构

`inferrax serve` 自带零依赖的 OpenAI + Anthropic HTTP/SSE 服务，实现了 `/v1/chat/completions`、`/v1/completions`、`/v1/messages`、`/v1/messages/count_tokens`、`/v1/models` 和 `/health`。它支持流式 reasoning 与工具调用解析、多 checkpoint 滚动前缀缓存——作者称这种缓存能在消息被编辑、工具 JSON 重新格式化或 stop-sequence 中断后仍然命中——以及一个 24-bit TrueColor 的 Braille 字符终端监控面板（加 `--plain` 可退回普通滚动日志）。

![inferrax serve 终端遥测面板](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---erfanzar-inferrax-Independent-Rust-Metal-4.1-LLM-inference-and-serving-engine-for-Apple-Silicon-runs-95B-MoE-models-in-23-GiB-RAM/images/hud-dark.gif)

> 图解：`inferrax serve` 自带的终端遥测面板，实时展示推理吞吐、缓存与运行状态；也可以用 `inferrax chat` 进入交互式聊天并通过 `/stats` 查看同一面板。

跑起来只需要 Rust 工具链和对应的模型路径：

```bash
cargo build --release --locked

# 在 32–36 GiB M5 Pro 上托管 95B-A7B MoE（磁盘 46.55 GiB），常驻约 23 GiB
./target/release/inferrax serve /path/to/Mistral-Large-5-95B-A7B \
  --quant mxfp4 --expert-cache-mib 19456 --max-model-len 131072 --cc 4 --port 8085

# Qwen4-35B-A3B + MXFP4 DFlash2 投机解码（作者报告 275 tok/s，贪心结果完全一致）
./target/release/inferrax serve /path/to/Qwen4-35B-A3B-MLX-4bit \
  --draft /path/to/Qwen4-35B-A3B-Dflash2 --draft-format mxfp4 --cc 4 --port 8080
```

因为接口兼容 OpenAI 和 Anthropic，现有客户端几乎不用改代码就能接进来，比如直接把 Claude Code 指向本地端口：

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8085 ANTHROPIC_API_KEY=local claude
```

除了 `serve`，CLI 还提供 `chat`（交互聊天 + `/stats` Braille HUD）、`inspect`（扫描 checkpoint 并画出 dtype 占用图）、`generate`（直接贪心生成文本）和 `bench`（常驻内存的 Metal MoE 微基准测试）。仓库测试覆盖 52 个调度核心测试，以及 213 个 Rust + Metal GPU 测试，可用 `cargo test --release --locked -p surgecore` 和 `cargo test --release --locked --lib --tests` 运行。项目采用 MIT 许可证（vendored 的调度器 crate 见其各自许可证说明）。

架构支持目前集中在三类模型上，且和各自的执行路径绑定得比较深：

| Architecture | Execution path | Context & speculation |
| --- | --- | --- |
| Mistral Large 5 (mistral_large5) | Metal 4.1 NAX prefill & decode: 3-stream wide residual, multi-step GDP, sparse-indexer MQA, clamped squared-ReLU shortcut MoE | Up to 131,072 tokens (DSA sparse indexer); native MTP |
| Qwen4 MoE (qwen4_moe_text) | 4-stream hyperconnections, sharded n-gram PLE, hybrid GatedDeltaNet + GQA, routed/shared MoE | Up to 65,536+ tokens; DFlash2 (mxfp4 / int4 / int8 / bf16) |
| Qwen3.5 / Qwen3-Next (qwen3_5*, qwen3_next) | Metal 4.1 single-CB execution + Walsh-Hadamard 2-bit NAX prefill (Prism Bonsai 27B) | 64-layer dense 2-bit & hybrid MoE fixtures |

代码组织按职责切分：`src/quant.rs` 与 `native/quant.{metal,inc}` 负责 12 种格式的权重量化、动态激活量化和共享的 Metal 4.1 NAX / 4 行 SIMD 内核；`src/experts.rs`、`src/checkpoint.rs` 负责零拷贝 mmap SafeTensors 加载、加载时重量化和有界 SLRU GPU 专家 slab 池；`src/scheduler.rs` 与 `vendor/surgecore/` 负责 eSurge 连续批处理、带回滚的多 checkpoint 滚动前缀缓存和投机验证；`src/dflash2.rs` 与 `native/dflash2.{metal,inc}` 是独立的 Rust/Metal DFlash2 草稿模型运行时，使用自适应 Dinkelbach 深度调整；`src/server.rs`、`src/ui.rs` 对应 HTTP/SSE 服务和终端面板；各模型的计算图则分别放在 `src/mistral5.rs`、`src/qwen4.rs`、`src/qwen35.rs` 和 `src/decoder.rs`。

## 值不值得在你的 Mac 上试

如果你手上有 32–36 GiB 内存的 Apple Silicon Pro 机型，想在本地跑 95B 级 MoE，或者给 Claude Code 接一个低内存占用的后端，Inferrax 的一个实用之处是把“专家驻留上限”直接做成了可调参数。`--expert-cache-mib` 让你明确在内存占用和解码速度之间选点，16–20 GiB 占用区间就能跑 95B-A7B，而不必碰系统 swap。已经有 64 GiB 以上内存、追求纯速度的用户也能从 DFlash2/MTP 投机解码和 NAX 内核里获益，Qwen4-35B-A3B 上 274.9 tok/s 的代码解码就是例子。

需要留意的边界同样清楚：它只支持 Apple Silicon macOS，Metal 4.1 的 NAX `tensor_ops::matmul2d` 内核只在 M5 上自动启用，更早的机型会回退到 Metal 3+ 路径，但原文没有给出非 M5 机型上的基准数字；它只做文本推理、支持的模型架构仅限表中几类，且 23 GiB 跑 95B 的方案依赖 4-bit 共享权重量化，Top-1 输出一致率相比原生精度有明显下降。上面的速度数字全部来自作者在 M5 Max 上的测试，其他硬件上的实际表现还需要自己用仓库脚本复现确认。

> 本文参考自 [GitHub - erfanzar/inferrax: Independent Rust + Metal 4.1 LLM inference and serving engine for Apple Silicon — runs 95B MoE models in ~23 GiB RAM](https://github.com/erfanzar/inferrex)