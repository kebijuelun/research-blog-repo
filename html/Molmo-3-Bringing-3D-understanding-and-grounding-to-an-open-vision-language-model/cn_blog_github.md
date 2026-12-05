# Molmo 3：给开放视觉语言模型补上3D理解与定位能力

一个视觉语言模型可以准确地描述一张照片里有什么，却仍然回答不了"这个东西离我多远""从这个角度看过去那个点还在不在"。这类三维几何理解的缺失，直接影响机器人在真实空间里抓取物体、AR 应用做虚实叠加、以及三维重建等场景——它们需要的不只是"认出"，而是"认出来之后知道在哪"。

AllenAI 发布的 Molmo 3 正是冲着这个缺口来的。这是一套开放权重、开放数据、开放代码的视觉语言模型家族（4B 和 8B 两个规模），把场景几何理解、3D 定位（grounding）和空间与具身推理整合进一个模型，同时保留了 Molmo 2 的图像和视频理解能力。在团队的评测中，Molmo 3 在点到深度、点到法向预测等任务上超过了 Gemini 4 Argon、GPT-6 Astra 等闭源模型，在多视角指向基准上领先所有参评视觉语言模型。这次发布是 AllenAI "Beyond the Model" 系列四项开放研究的最后一项。

![Molmo 3 发布横幅](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/i2iIf2o6N3cByBbJPRd72.png)

## 用特殊 token 做指向，再长出分割能力

Molmo 3 的底层架构来自 MolmoPoint 的思路：用特殊的 token 来标识图像中的位置，而不是像很多模型那样把坐标当作文本生成出来。团队在实验中发现，把指向头换成文本生成坐标的方式，性能会下降——基于注意力机制的指向更准确也更高效。

在这个架构之上，Molmo 3 扩展出了原生分割能力：模型可以直接圈出图像中整个物体或区域的轮廓，不需要外挂一个独立的分割模型。实现上，一个特殊的 mask token 与指向头共享组件，再用一个轻量的细化步骤提升 mask 边界的精度。模型还可以接收深度图作为输入，获得关于物体和表面距离的额外信息。

![Molmo 3 的 mask 解码器](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/1796288514-molmo3-mask-decoder.png)

> 图解：Molmo 3 的 mask 解码器。特殊 mask token 提供查询向量，与多个尺度的图像特征进行打分，随后的细化步骤用图像特征预测的权重来平滑 mask 或锐化其边界。

为了让定位结果更可靠，Molmo 3 还会估计"查询中描述的物体或位置是否真的存在"的概率。用户可以调整置信度阈值，决定模型是返回一个定位结果，还是直接说"没找到匹配"。这一点在评测中体现出了价值：面对没有确定表面的点（比如天空），Molmo 3 能拒绝回答，而逐像素预测的专用模型做不到。

训练分两个阶段：第一阶段用图像数据打基础，第二阶段加入视频和多图像输入。第二阶段把 Molmo 2 的监督微调数据、第一阶段的样本和新的定位、几何、具身数据混在一起，共使用了 2232 万个不同的训练样本。

## 数据从哪来：11 个新数据集与逐点验证

要在同一个模型里覆盖这么多空间任务，最大的瓶颈其实是数据。现有空间数据集各自覆盖不同能力和格式，而带 3D 标注的图像往往来自室内或驾驶场景这样狭窄的领域。为此团队新建了 11 个数据集，结合人工标注、合成生成和数据筛选三种方式，覆盖从深度、表面朝向到空间问答、再到"用点和运动来落地指令"的完整光谱。

其中 DepthPoints、NormPoints、MultiViewPoints 三个数据集背后有一个值得单独说的方法：从有噪声、不完整的 3D 数据源里，在单个点的粒度上系统地提出候选样本，再用几何证据逐点验证——证据包括局部深度测量、标定好的多视角观测，以及独立估计器之间的一致性。这套方法被应用在超过 30 个来源数据集上，横跨 RGB-D、LiDAR、SLAM、双目视频、机器人和仿真。即使原始数据的 3D 几何有噪声或残缺，可靠的标注也能被保留下来。一个直观的精度参照是：被接受的表面法向估计相对激光扫描的中值角度误差只有 0.79°。

![逐点几何验证](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/1796288545-molmo3-point-level-verification.png)

> 图解：局部深度测量、标定相机视角和独立估计器一致性共同验证来自不完整或噪声 3D 源的标注。

另一个数据集 DoPoints 解决的是"把步骤说明落地到具体位置和方向"的问题——比如告诉你抓马桶刷的哪个位置、朝哪个方向移动才能刷干净马桶。做法是让视觉语言模型提出分步指令，人类标注者标出对应的点和运动（握住、沿图像方向移动、向内按压、向外拉出），再由模型复核、由人解决模糊案例。最终数据集包含 2.4 万个物体渲染图、552 名标注者标注的 7.5 万个点，外加 2.3 万个任务帧和另外 6.6 万个点。团队实验显示，人工标注的点和运动优于视觉语言模型生成的版本，尤其在预测运动方向上差距明显。

![DoPoints 数据集](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/1796288545-molmo3-dopoints.png)

> 图解：DoPoints 把分步指令与标注的点和运动方向配对，图中展示了数据管线和两个标注示例。

空间问答数据集 Molmo3-SR 的思路则更"程序化"：距离、可见性这类属性直接从解析后的 3D 场景几何中算出来，语言模型只负责把这些事实改写成问题。这样答案来自几何本身，而不是语言模型的猜测。

![Molmo3-SR 空间问答生成](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/1796288545-molmo3-sr-synthesis.png)

> 图解：从 3D 场景测量得到的距离、可见性等事实为问题提供依据，样本覆盖视角、状态推理、规划、可供性和轨迹。

## 让 2D 数据也教模型学 3D

有了 3D 数据集还不够：这些数据集的场景类型毕竟有限，而互联网上大量的 2D 定位数据根本没有 3D 标注。Molmo 3 的做法是给这些 2D 样本补上占位的 3D 值，但训练时把这些占位值排除在损失函数之外。这样模型既能从多样的 2D 数据里学"物体在哪"，又能从有真实几何标注的样本里学"它有多远、朝向如何"。

这个设计的分量可以在消融实验里看到：在单任务微调中，去掉这套 2D-to-3D 数据增强，指代表达 3D 检测性能从 67.7 跌到 48.0 F1。也就是说，2D 定位与 3D 监督的结合，对"用自然语言找到物体在三维空间中的位置"这件事几乎是决定性的。

![2D 到 3D 的数据增强](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/1796288545-molmo3-2d-to-3d-augmentation.png)

> 图解：分割与 3D 检测的训练样本构造。候选 mask 会对着已标注点做校验；只有 2D 标注的样本，其占位 3D 框值不参与训练损失。

这个能力直接反映在一个严苛的评测上：RefDepth-Eval 要求模型既指在描述物体的 mask 内部，又把深度估计在参考值的 1.25 倍以内，两条都满足才算对。Molmo 3 4B 拿到 79.9 F1，Gemini 4 Argon 是 64.1。

## 评测：几何理解全面领先，分割接近闭源头部

团队用 11 个基于已有 3D 评测图像和人工标注新建的基准做了系统评测，并对参评模型的 prompt 和思考设置做了调优。

![Molmo 3 8B 与各模型的雷达对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/1796299127-molmo3-chart-radar-v2.png)

> 图解：Molmo 3 8B 与通用模型、专用模型在 3D 感知、视觉定位和空间推理任务上的对比。每根轴按最佳模型缩放，越靠外越好，不支持或低于随机水平的结果记为 0%。

先看几何感知。Depth-Eval 测试对图像中指定点的深度估计，得分衡量估计值落在参考深度 1.25 倍以内的比例（17 个数据集平均）：Molmo 3 8B 得 83.0，Gemini 4 Argon 是 62.0。

![Depth-Eval 结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/1796288514-molmo3-chart-depth-eval.png)

> 图解：Depth-Eval 衡量点深度估计落在参考值 1.25 倍以内的比例，越高越好。

表面朝向方面，在 NYUv2 上 67.8% 的 Molmo 3 8B 预测与参考朝向的角度误差在 11.25° 以内，Gemini 4 Argon 为 55.9%。在团队自己的 Normal-Eval 基准上（同样按 11.25° 阈值计分，覆盖多个数据源），Molmo 3 8B 在可回答点上的准确率是 74.7%，超过专用估计器 Metric3D v2 的 72.4%，更远高于 GPT-6 Astra（56.7%）、Gemini 4 Argon（56.6%）和 Qwen3.8-27B（23.4%）。在包含不可回答点（如无定义表面的天空区域）的完整基准上，Molmo 3 8B 的领先扩大到 75.4% 对 70.6%——因为它拒绝了 88.2% 的不可回答点，而逐像素输出的专用模型没有这个选项。

![Normal-Eval 结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/1796288514-molmo3-chart-normal-eval.png)

> 图解：Normal-Eval 衡量表面法向预测落在参考朝向 11.25° 以内的比例，与上面的 NYUv2 是两个不同基准，越高越好。

Distance-Eval 测试图像中两点之间的 3D 距离，需要把深度和相机几何结合起来。76.0% 的 Molmo 3 8B 估计落在参考值 1.25 倍以内（4B 版本为 77.3%），Gemini 4 Argon 为 58.3%，GPT-6 Astra 为 55.2%。

![Distance-Eval 结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/1796288513-molmo3-chart-distance-eval.png)

> 图解：Distance-Eval 衡量两点间 3D 距离估计落在参考值 1.25 倍以内的比例，越高越好。

多视角指向测试的是"换个相机角度，同一个点在哪、还能不能看见"。在 2D MVP-Eval 上，Molmo 3 8B 的位置加可见性得分是 83.0，GPT-6 Astra 为 68.2，Gemini 4 Argon 为 63.7。3D MVP-Eval 还要求可见点到相机的距离在 1.25 倍以内，这里差距拉开得更大：Molmo 3 8B 得 66.6，闭源模型里最好的 GPT-6 Astra 只有 12.3。在另一个跨视角点匹配基准 CrossPoint 的对应点指向子任务上，Molmo 3 8B 为 90.1%，略低于 Gemini 4 Argon 的 92.2%。

![2D MVP-Eval 结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/1796288513-molmo3-chart-2d-mvp-eval.png)

> 图解：2D MVP-Eval 对跨相机视角的点位置和可见性打分，跨数据源平均，越高越好，0 分为随机水平。

视觉定位方面，PixMoPoints-Eval2 上 Molmo 3 8B 得 86.8 F1，高于 GPT-6 Astra 的 83.4，略低于 Gemini 4 Argon 的 89.0。分割结果呈现类似格局：8B 版本 mIoU 为 68.7，跟在 Gemini 4 Argon（69.5）后面，明显领先不支持复杂文本查询的 SAM 3（53.5）。Molmo 3 8B 还在 SACo/Gold 上以 84.0 mIoU 领先所有其他开放权重视觉语言模型；微调后的 4B 版本在 gRefCOCO 上达到 75.2 gIoU 的当前最好结果（SegCompass 为 71.9）。不过专用模型仍有优势场景：在 SACo/Gold 上 SAM 3 以 92.2 mIoU 领先 Molmo 3 8B 的 84.0，部分原因是它更擅长判断"什么时候不该返回 mask"。

![分割结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/1796288514-molmo3-chart-segmentation.png)

> 图解：PixMoPoints-Eval2 和 SACo/Gold 上的分割结果，以 mIoU（交并比均值）衡量，越高越好。

## 空间和具身能力：小模型打赢大模型

空间推理上，在七个空间推理基准的平均分上，Molmo 3 4B 拿到 64.5，明显高于参数量大得多的 Qwen3.8-27B 的 55.1。

具身方向，团队把 Molmo 3 4B 用作视觉语言动作（VLA）策略的骨干网络，对比时只换骨干、其他不动。在 LIBERO 和 LIBERO-Plus 上（模拟任务及变体下的机器人操作），Molmo 3 4B 成功率分别为 98.2% 和 86.2%，与同样规模的 Qwen 模型相当。差距出现在空间挑战更大的任务上：RoboTwin 2.0 Hard 测试双臂之间传递方块这类操作，还要应对光照和杂物变化，Molmo 3 的成功率 28.7%，Qwen3.5-4B 是 16.3%；在评估空间操作能力的 RoboSPA-Spatial 上，Molmo 3 为 62.8%，对方为 58.0%。

![RoboTwin 结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Molmo-3-Bringing-3D-understanding-and-grounding-to-an-open-vision-language-model/images/1796288514-molmo3-chart-robotwin.png)

> 图解：以各模型作为策略骨干的 RoboTwin 2.0 Easy 和 Hard 机器人操作成功率。

这些 3D 能力的提升并没有以通用视觉理解为代价：Molmo 3 在图像和视频问答、跟踪、指向基准上与 Molmo 2 的平均表现基本持平。唯一的例外是长视频任务略有下降，原因可能是省掉了长上下文微调，以及为了减少训练算力去掉了帧间的双向注意力。

## 结语

Molmo 3 的价值不在于某个单项指标，而在于把过去分散在一堆专用模型里的几何感知、视觉定位、空间和具身推理，整合进了一个权重、数据、代码全开放的模型家族。随模型一起发布的还有训练数据、训练代码（包括支持指向和分割头的 vLLM 实现）、11 个新数据集和 11 个评测基准，研究者可拆解、可复现、可在上面继续搭建。

需要注意的是，这些领先数字均来自团队自己的评测，部分结果（如 CrossPoint、PixMoPoints 指向、SACo/Gold 分割）仍落后于最强的闭源或专用模型，独立验证尚待社区完成。如果你的工作涉及机器人、AR 或任何"不仅要认出物体、还要知道它在哪"的场景，这套开放权重加上配套数据的组合，是目前开放模型里少有的可直接研究的样本。团队下一步的方向是继续打磨指向与分割架构，并通过后训练把 3D、定位能力与推理更好地结合起来。

> 本文参考自 [Molmo 3: Bringing 3D understanding and grounding to an open vision-language model](https://huggingface.co/blog/allenai/molmo3)