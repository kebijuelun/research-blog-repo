# InternVL：6B 视觉编码器与三阶段渐进对齐

多模态大模型的短板在视觉侧：LLM 已达千亿参数，视觉编码器却普遍停留在约 1B，且连接两者的轻量“胶水层”（QFormer、线性投影）随机初始化、特征空间与 LLM 不对齐。InternVL 将视觉编码器扩至 6B（InternViT-6B），用 LLM 初始化的 8B 中间件 QLLaMA 替代胶水层，再通过三阶段渐进对齐打通视觉与语言。最终取得 32 个通用视觉语言基准 SOTA，ADE20K 线性评测 47.2 mIoU（比 ViT-22B 高 12.6），多模态对话 MME 达 1586.4 分。

## 核心方法：大视觉塔 + 大“胶水层”

- **InternViT-6B**：5.9B 参数 ViT，在 100M 图文子集上对比 16 种结构，选出精度、速度与稳定性最平衡的变体（width 3200、depth 48、25 heads），参数量仅为 ViT-22B 的约四分之一。
- **QLLaMA**：8B 参数语言中间件，由多语言 LLaMA-7B 初始化，新增 96 个可学习 query 和 cross-attention 层（约 1B）。相比随机初始化的 QFormer，它天生贴近 LLM 的“方言”，跨模态表征几乎无损。
- **“瑞士军刀”式复用**：一套参数灵活拆分，覆盖四类任务——纯视觉 backbone（分类/分割）、对比模式（InternVL-C/G 做检索与零样本分类）、生成模式（QLLaMA 独立生成 caption）、多模态对话 InternVL-Chat。

## 三阶段渐进对齐：先粗后精

- **阶段一：对比学习**。在 6.03B 原始图文对上轻度清洗至 4.98B，用对称交叉熵建立跨模态对齐；仅剔除极端样本并去除评测集重复数据，兼顾训练稳定与零样本公平。
- **阶段二：生成学习**。冻结 InternViT-6B 和 QLLaMA 主干，只训新增的约 1B query 与 cross-attention 层；数据严格清洗至 1.03B，用 ITC + ITM + ITG 损失补上细粒度理解。
- **阶段三：指令微调（SFT）**。通过 MLP 接入 Vicuna 或 InternLM，在约 400 万条高质量指令数据上微调。因特征空间天然接近，冻结 LLM 解码器、只训 MLP 也能获得强对话能力。

## 关键实验结论

- **视觉感知**：ImageNet 线性评测 6 项平均 82.5，创公开数据最佳；ADE20K 线性分割 47.2 mIoU，UperNet 全参微调 58.9 mIoU，全面超越 21.7B 的 ViT-22B。
- **零样本任务**：20 个分类数据集平均 78.1 top-1；Kinetics-400/600/700 视频分类单帧平均 76.1 / 75.5 / 67.5；中英图文检索 InternVL-G 平均 88.8 刷新 SOTA；QLLaMA 独立生成 caption 在 COCO 达 128.2 CIDEr。
- **多模态对话**：InternVL-Chat（QLLaMA + Vicuna-13B）在 9 项基准全面领先，VQAv2 81.2、TextVQA 61.5、MME 1586.4、POPE 87.6。
- **消融验证**：同一 MLP 连接器下，InternViT-6B 比 EVA-E 对齐更好（MME 1022.3 vs 970.5）；换用 QLLaMA 后 MME 跃升至 1227.5，直接印证特征对齐的价值；解码器换成 InternLM-7B 性能基本持平，兼容性良好。

## 总结与展望

InternVL 验证了“扩大视觉编码器 + 大模型中间件 + 渐进对齐”的可行性：用更少参数反超超大视觉模型，且兼容多种 LLM。6B 远非视觉塔的终点，随着视觉尺度继续向 LLM 逼近、对齐策略扩展至视频等模态，统一多模态基础模型仍有巨大想象空间。

> 本文参考自 [InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks](https://arxiv.org/abs/2312.14238)