# qe：纯 CPU 推理引擎，解码速度是 llama.cpp 的 2 倍

在一台没有 GPU 的机器上，87.25 GiB 的模型权重全部装进内存，生成一个 token 只要 64 毫秒——这是 qe 交出的成绩。qe 是一个专为 Qwen3.8-Flash-Next 编写的纯 CPU 推理引擎，针对的硬件只有一台：Intel Core Ultra 7 265，128 GB DDR5 内存。它不是 llama.cpp 的分支，GGUF 读取器、量化内核、路由、注意力索引器、视觉塔、HTTP 服务器全部写在这份代码树里，整个项目只链接 libpthread、libm 和 libdl。

## 跑出来的数字

测试条件是本机默认设置、20 个核用 19 个、单序列，对照组 llama.cpp 用同一份 checkpoint、同一台机器。提示词摄入 87-93 tok/s，是 llama.cpp（51.33 tok/s）的 1.7-1.8 倍；贪心解码生成 15.3-15.6 tok/s（64-65 ms/token），恰为对方 7.65 tok/s 的 2 倍；128k 上下文下生成仍有 14.5 tok/s。看 640x480 照片 1.0 秒，是对方的 2.1 倍。项目自带 `make decode`、`make score`、`make alu` 等测量工具，作者的态度是：没有测量工具背书的数字不算数。

## 为什么更快

生成速度曾在一个开发周期内从 10.9 提到 15.6 tok/s，靠的不是更快的内核：这颗芯片是 8 大核加 12 小核，而任务派发按核均分，89 ms 的一步里有 32.5 ms 是主线程在等小核。改为线程从原子计数器领行、快核自然多干后，尾巴缩到 2.1 ms。此外还包括：解码步的输入每次派发重编码为 int8 一次，用 vpdpbssd 走整数路径，稠密投影读到 80 GB/s 的总线速度；加载时把 496 个稠密矩阵重编码成 IQ4_NL 副本，字节多 30% 反而快 1.02 倍——瓶颈本来就不是字节数；监听器打开前 87.25 GiB 权重已 mlock 进 RAM，生成一个 token 永远不读盘。投机解码也做了、测了、默认关：当前步进速度下双行验证窗口跑不过朴素循环。

## 边界与代价

代价同样清楚：依赖少得出奇（C17 编译器加 GNU make，运行时不需要 Python），但 `-march=native` 不可移植，必须在运行它的机器上构建并实测；需要约 95 GiB 空闲内存；只支持 qwen4exp 一个模型家族，其他 checkpoint 启动时直接拒绝。作者甚至逐条列出它不是什么：不是 GPU 引擎，不是吞吐服务器。每个拿质量换时间的开关都附带实测数字，包括实测 1.000x 收益、代价 0.67 nats 而默认关闭的 QE_EXP2_SIMD。

qe 最值得参考的不是"快两倍"这个 headline，而是它的工程方法：先测出硬件的真实形状，再让每个设计决定对应一次实测——包括测完发现不值得、于是关掉的特性。想在自己的 Arrow Lake 机器上复现，先跑 `make alu` 和 `make walk` 是最低风险的上手方式。

> 本文参考自 [GitHub - haschka/qe: A CPU Only Inference Engine for Qwen3.8-flash-next](https://github.com/haschka/qe)