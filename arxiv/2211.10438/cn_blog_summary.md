# SmoothQuant：把量化难度从激活迁到权重，让大模型无损跑上INT8

大模型推理的显存与算力成本已成落地瓶颈，而 INT8 量化卡在激活离群值上：模型超过 6.7B 后激活出现系统性巨大离群值（约为普通值的 100 倍），传统 W8A8 精度直接跌到随机水平，混合精度方案又严重拖慢推理。SmoothQuant 的思路是在离线阶段做数学等价变换，把激活的量化难度"迁移"给平坦易量化的权重，不重训即实现无损 W8A8 训练后量化。最亮的结果：MT-NLG 530B 量化后精度与 FP16 完全一致（73.1%），首次装进单个 8 卡 A100 节点；FasterTransformer 上最高加速 1.56 倍、显存近乎减半。

## 核心方法

- **逐通道缩放**：对线性层 Y = X·W 引入平滑向量 s，激活除以 s、权重乘回 s，数学输出完全等价，但激活通道间方差被抹平。
- **零运行时开销**：缩放因子直接融合进前一层线性层或 LayerNorm 的权重里，离线完成，推理时调用现成 INT8 GEMM 即可。
- **迁移强度 α**：s_j = max(|X_j|)^α / max(|W_j|)^(1-α)。α=0.5 时双方平摊难度（OPT、BLOOM 的甜点值）；离群值更严重的 GLM-130B 需 0.75。
- **校准极轻量**：只需 512 条 Pile 句子统计一次，所有下游任务共用。

## 关键实验数字

- **OPT-175B**：O3 平均精度 66.8%（FP16 为 66.9%），WikiText PPL 仅从 10.99 微增至 11.17；传统 W8A8 的 PPL 飙到 93080。
- **GLM-130B**：最难量化的模型，O1 仍追平 FP16（73.7% vs 73.8%）。
- **LLaMA 系列**：α=0.8~0.9 下 7B~65B 的 WikiText PPL 几乎无损；Llama-2、Falcon、Mistral、Mixtral 上损失均极小。
- **速度与显存**：PyTorch 上最高 1.51 倍加速、1.96 倍显存节省；OPT-30B 批量 16、序列 1024 时 FP16 直接 OOM，INT8 仅需 61GB。
- **MT-NLG 530B**：GPU 从 16 张减半至 8 张，延迟持平（如序列 512 时 839ms vs 838ms），显存从 1068GB 降至 545GB。

相比 LLM.int8() 经常比 FP16 更慢、GPTQ 仅支持 batch size 1 解码，SmoothQuant 全部矩阵乘走标准 INT8 GEMM，天然适合批处理与长上下文场景，且与仅权重量化路线正交，未来可结合探索 W4A4。

> 本文参考自 [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)