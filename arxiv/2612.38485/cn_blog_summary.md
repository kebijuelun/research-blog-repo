# PASTree：用成对打分构树，以树感知内核加速验证

块扩散草稿模型单次前向就能生成整块候选 token，但并行预测给出的是**边缘概率**：所有父节点共享同一份子节点排行榜，拼出的树常出现“Marie Einstein”式错误搭配；同时树验证在 Attention 和 GDN 上的额外开销又吃掉了接受长度红利。三星研究院的 **PASTree** 以免训练成对打分构树、配合树感知验证内核，在 SGLang（H100）上相对自回归解码取得 **4.50× 平均加速（最高 5.30×）**，相对最强链式基线 DFlash-2 和树状基线 DDTree 分别平均快 **1.17×** 和 **1.14×**。

## 核心方法：选对节点，再高效验证

- **成对分数近似条件概率**：直接复用草稿模型自带的打分器（DFlash-2 的 path selector 或 DSpark 的 Markov head），对相邻候选的成对分数在 Top-$K$（$K=16$）候选集上做 softmax，作为一阶近似条件概率。每个父节点因此拥有独立的子节点排序，无需任何额外训练。
- **最大堆贪心建树**：路径键值为根到节点的分数连乘，每轮弹出最优分支并做深度、宽度双向扩展。预先批量算好相邻位置的 $K\times K$ 分数矩阵（总量仅 $D\cdot K^2$），建树时纯查表，额外开销极小。
- **选点效果直观可见**：前缀为 “Newton, Darwin,” 时，Einstein 的边缘概率（0.74）远高于 Curie（0.11），DDTree 在 Marie 下错挂 Einstein；PASTree 给 Marie→Curie 的成对分数达 0.99，完整接受 “Marie Curie,”。在固定 48 节点预算下，平均接受长度比 DFlash-2 和 DDTree 分别高 **1.33×** 和 **1.10×**。

## 树感知验证内核：消除非必要的串行与掩码开销

- **Attention 局部掩码**：树节点必然关注全部已验证历史，因此只生成并加载 $[N_\mathrm{tree}, N_\mathrm{tree}]$ 的树内掩码，历史部分走无掩码路径。64K 上下文下内核最高加速 2.1×，端到端平均再快约 4%（32K 验证快 13%）。
- **GDN 无逆分块并行**：将因果掩码换成祖先掩码后，下三角矩阵 $\mathbf{N}$ 的幂次受限于**树深度 $d$ 而非节点数 $T$**，Neumann 级数在 $m>d$ 时精确为零。再用二进制因式分解把串行步数压到 $\lceil\log_2(d+1)\rceil$，每步都是密集 GEMM；验证后复用 ReplaySSM 只重放被接受路径。树大小 48 时 GDN 验证快 33%，在混合架构 Qwen3.8-27B 上内核带来额外 **1.13×** 端到端加速。

## 结论与边界

PASTree 在 SGLang 上全面领先：相比 DFlash-2，在桌面级 DGX Spark 上平均快 1.21×，在 GDN 混合模型上快 1.05×（对 DDTree 为 1.19×），在 MoE 模型 Qwen3-30B-A3B 上快 1.06×，换用 DSpark 草稿快 1.24×，Agent 工具调用场景达 4.04× 加速；长上下文（InfiniteBench 8K/96K）相对 DFlash-2 和 DDTree 最高分别快 1.25× 和 1.42×。

树并非越大、越并发越划算：MoE 因专家权重加载开销，接受长度相近时加速明显低于稠密模型；高请求率下大 batch 使验证转为算力受限，DFlash-2 会反超。PASTree 把“树优于链”的最大 batch size 从 DDTree 的 2 提升到 **7**；运行时自适应树大小与 CUDA graph 的兼容集成是自然的下一步。

> 本文参考自 [PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters](http://arxiv.org/abs/2612.38485v1)