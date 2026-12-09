# SpaVLA：显式空间答案直连动作专家，空间操作超基线28点

让机器人"看懂空间"和让机器人"按空间指令干活"，是两回事。VLA（Vision-Language-Action）模型继承了 VLM 丰富的语义知识，但细粒度 3D 空间理解一直偏弱，更谈不上把空间关系真正转化为动作。这篇来自上海人工智能实验室等机构的工作 **SpaVLA**，思路很直接：先给 VLM 补上显式的 3D 空间理解能力，再让它把空间指令"翻译"成一句明确的空间答案（比如"把离海绵最近的那颗梨拿过来"），这句答案直接作为条件喂给动作专家。配合 56.5 万条空间问答数据和一个新的空间操作基准，SpaVLA 在 MMSI-Bench 上拿到 48.6%、MindCube 上 95.1%，在新基准 SimplerEnv-Spatial 上成功率 65.6%，比最强基线高出 28.3 个百分点；真机上甚至出现了"基线 0.0% 对 SpaVLA 68.8%"的碾压场面。

## 为什么 VLA 的空间理解总是差一口气

RT-2、OpenVLA、$\pi_0$ 这一代 VLA 模型的故事大家都很熟悉了：把互联网规模的视觉语义知识迁移到机器人控制上。但"认出这是什么"和"知道它在哪、该怎么够到它"之间隔着一条鸿沟。

已有的空间增强尝试大致分两路：

- **表征侧注入几何先验**：比如 SpatialVLA 注入 3D 位置编码，Spatial Forcing 对齐 3D 基础模型的表征。这类方法丰富了几何线索，却没有直接监督 VLM 去"表达"任务相关的 3D 属性与关系。
- **2D grounding 侧强化**：重建任务相关图像区域、预测点/框/轨迹。但这些监督目标描述的是图像平面上的坐标，而不是物体深度、物理尺寸和 3D 空间关系。

SpaVLA 的出发点正是补上这一课：把 3D 几何表征和"面向操作的空间监督"结合起来，让 VLM 学会理解并表达空间关系，再通过一个**显式的空间答案**把这个理解传递给动作生成。用博主的话说，这不是给模型"加个几何插件"就完事，而是逼着模型把空间推理过程"说出来"，再让动作模块照着做——显式中间表示在这里既是监督信号，又是控制接口。

## 方法：几何融合 + 显式空间答案 + 渐进训练

<!-- 警告：图片 Fig/SpaVLA_pipeline.png 在素材中缺失，发布前请确认文件是否存在，或替换为同名 PDF 导出的 PNG。 -->

![SpaVLA 整体架构](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/SpaVLA_pipeline.png)

> 图解：SpaVLA 架构总览。左上是视觉-几何融合：Qwen3-VL 与冻结的 VGGT 在相同 patch 网格上编码同一组视角，几何特征经 camera-conditioned 的 cross-attention 注入语义特征；左下是动作专家，通过 scene resampler 拿到 DINOv2 外观 + 多级 VGGT 几何的场景 token；右侧展示 VLM 与动作专家之间的逐层 shared attention——空间答案的表征在每一层都对动作流可见。

### 几何增强的视觉-语言表征

模型用 Qwen3-VL-4B 做骨干，VGGT-1B（冻结）提供几何特征，DINOv2-L（冻结）提供外观特征。两条流在同一 patch 网格上对齐。

几何融合连接器（geometry fusion connector）做的是一个 camera-conditioned 残差注入。记语义 patch 特征为 $V$，最后一层几何特征为 $G^{(L_g)}$，相机潜变量为 $c$，则：

$$
V^{+}=V+\mathcal{F}_{\mathrm{geo}}(V,G^{(L_g)},c)
$$

$\mathcal{F}_{\mathrm{geo}}$ 内部先用 $c$ 调制几何 memory，再以语义特征为 query 做 cross-attention，最后经 SwiGLU 分支输出零初始化的残差。零初始化是个老练的工程技巧：训练初期不扰动预训练表征，几何信息"悄悄长出来"。

在此之上还有一路 **DeepStack 注入**：视觉 DeepStack 保留骨干原有的设计，另加三个 projector 把 VGGT 第 11、17、23 层的特征映射到语言宽度，在语言 decoder 第 0、1、2 层的视觉 token 位置注入。浅层语言层就"看到"几何信息，后面做空间推理自然更有底气。

### 空间条件的动作生成

动作专家是一个 36 层、隐藏宽度 768 的 flow-based 模块（conditional flow matching，高斯噪声出发，10 步 Euler 积分），生成 $16\times7$ 的动作块。它拿到两种条件：

1. **场景 token**：scene resampler 用 64 个可学习 query，对 DINOv2 外观特征和多级 VGGT 几何特征做门控注意力重采样，得到定长场景 token；
2. **逐层 VLM 表征**：通过双流 MoT（mixture-of-transformers），动作流在每一层都能 attend 到 VLM 的 key/value：

$$
O_a^{(\ell)}=\operatorname{Attn}\left(Q_a^{(\ell)},[K_{\mathrm{vlm}}^{(\ell)};K_a^{(\ell)}],[V_{\mathrm{vlm}}^{(\ell)};V_a^{(\ell)}]\right)
$$

注意两个细节：VLM 流保持 causal 且不 attend 动作，动作流内部双向；而空间答案 $r_t$ 一旦生成，其表征在**每一层**都对动作专家可见。这个设计的关键在于，动作专家不是拿到一个"压缩后的答案向量"，而是逐层共享答案生成的完整上下文。

推理时分两种模式：**直接指令控制**（不给答案，跑标准任务）和**答案条件控制**（VLM 先生成空间答案，再把完整上下文重新编码、缓存各层 KV 供动作采样）。后文会看到，显式答案是空间任务性能的主要来源。

### 渐进式空间到动作训练

总目标很简洁：

$$
\mathcal{L}=\lambda_{\mathrm{text}}\mathcal{L}_{\mathrm{text}}+\lambda_{\mathrm{act}}\mathcal{L}_{\mathrm{act}}
$$

$\mathcal{L}_{\mathrm{text}}$ 是 assistant token 的交叉熵，$\mathcal{L}_{\mathrm{act}}$ 是预测流速度与目标流速度之间的 MAE。没有额外的几何重建损失——几何能力完全靠 QA 监督"倒逼"出来。

训练分四个阶段，数据与配置一览：

- **Stage 1 空间预训练**（45k 步，64 张 A100）：空间 QA + 通用 VQA 训练语言骨干、视觉 projector 和几何模块，语义视觉编码器冻结；
- **Stage 2.1 动作适配**（45k 步，40 卡）：在 Fractal 演示上训动作分支，VLM 其余参数冻结；
- **Stage 2.2 LoRA 共训**（10k 步）：语言注意力 LoRA（rank 128）+ 动作分支，引入 QA 与机器人监督的联合目标；
- **Stage 3 联合微调**（20k 步，96 卡）：合并 LoRA 后全量微调 VLM、scene resampler 和动作专家。关键一步：teacher-forced 的空间答案对动作专家可见，动作梯度沿逐层 KV 反传，真正"打通"理解与控制的梯度通路。

这套渐进策略不是锦上添花——后文消融显示，跳过前两阶段直接联合训练，即使加到 60k 步也远远追不上渐进式配方。

## ManiSpatial-565K：为操作而生的空间问答数据

![数据构建流水线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/SpaVLA_data_pipeline_v2.png)

> 图解：空间数据构建流水线。机器人轨迹（RGB、深度、同步机器人状态）先经度量 3D 重建，再组织成时间-空间场景图（temporal scene graph），最后由 GPT-5.6 在场景图约束下生成 Spatial QA。场景图只用于离线标注，策略推理时完全接触不到。

### 两类互补的 Spatial QA

机器人演示里空间关系是隐式的，而"从候选中选哪个"恰恰需要显式空间关系。ManiSpatial-565K 把每条演示扩充成两类 QA：

- **Spatial Manipulation QA（251,057 条）**：把原始演示指令改写成带空间约束的版本，要求"去掉约束有多个候选、加上约束唯一确定"，且必须保持演示的真实目标与动作意图。答案是一条解析后的可执行指令；
- **Spatial Scene QA（314,248 条）**：帧级几何问答，覆盖相对关系（方向、距离比较、序数）、度量关系（距离±方向）和空间推理（复合关系、想象视角、虚拟相机转向），还包括 action planning——夹爪朝哪个方向、走多远才能碰到目标。

![ManiSpatial 数据集示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/SpaVLA_dataset_half.png)

> 图解：ManiSpatial-565K 示例。每个 Bridge/Fractal 演示配一条 Spatial Manipulation QA 和一条 Spatial Scene QA，标签对应空间技能类型。

![更多 QA 示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/SpaVLA_dataset_qa_appendix.png)

> 图解：附录中的更多示例，来自两个 Bridge 和两个 Fractal 演示，各含两条 Spatial Manipulation QA 与两条 Spatial Scene QA。

按来源统计，数据集的构成如下：

| 来源 | 演示数 | Spatial Manipulation QA | Spatial Scene QA | 总计 |
|---|---|---|---|---|
| Bridge V2 | 21,025 | 93,326 | 118,363 | 211,689 |
| Fractal | 29,047 | 148,674 | 174,871 | 323,545 |
| DROID | 3,928 | 9,057 | 21,014 | 30,071 |
| **合计** | **54,000** | **251,057** | **314,248** | **565,305** |

![QA 技能与答案格式分布](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/qa_skill_format_pies.png)

> 图解：ManiSpatial 按技能与答案格式的分布。Instruction 表示 Spatial Manipulation QA 的解析后答案；场景答案是短文本、选项字母或数字。

### 场景图构建与标注质量

数据质量的根基是那条离线标注流水线，几个值得细看的设计：

- **度量重建**：Bridge/Fractal 用 Depth Anything 3 预测单目深度，先按焦距重缩放，再用三类机器人证据（夹爪锚点深度、足够长的机器人运动基线、夹爪 CAD 尺寸）拟合 scale+bias 修正；DROID 用原始 SVO 录像恢复的立体深度，并用末端执行器投影做校验。
- **跨视角融合**：DROID 双固定视角的实例做一对一匹配，中心一致且 RGB-D 双向重投影一致才融合，冲突视图保留而不平均——避免"平均出一个不存在的物体"。
- **时间场景图**：身份、可见性、运动、几何可靠性分开存储，被遮挡的物体保留状态而不是被当成"动了"；可变形物体还有专门的局部形变/整体形变/证据不足三分类。

![时间场景图示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/scene_graph_examples.png)

> 图解：10 条 Bridge 与 10 条 Fractal 演示（每条三帧）的时间场景图。物体颜色与 ID 为 episode 内局部，边表示首帧近似中心距离。

质量验证做得相当扎实：

| 审计项 | 结果 |
|---|---|
| 规则过滤（2,500 条轨迹抽样） | 40,617 个候选槽位拒绝 6,358 个（15.7%） |
| 人工审计（1,406 条 QA） | 接受率 93.5%，歧义率 0.9% |
| GPT-6 复核（74,444 条 QA） | 接受率 92.7% |
| 度量验证（DROID 12,312 对物体） | 中位绝对误差 4.1 cm，方向关系一致率 97.3% |
| 跨视角一致性（1,000 条 Bridge 双视角重跑） | 距离中位差异 2.0 cm，距离排序一致率 83.2% |

跨视角实验还揭示了一个朴素但重要的规律：当两对距离的"分离余量"越大，跨视角距离排序一致率越高（10% 余量以下只有 60.2%，≥50% 余量时达 90.1%）。这直接支撑了数据侧"不确定度过滤"的必要性——几何证据不够硬时，宁可不标注比较类 QA。

![跨视角几何一致性](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/geometric_consistency.png)

> 图解：左图为成对距离差异的 CDF（超出显示范围的样本保留在分母中）；右图为距离排序一致率随分离余量分组的变化，误差棒为 95% episode bootstrap 区间。

## SimplerEnv-Spatial：把空间理解逼到动作层面

![SimplerEnv-Spatial 基准概览](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/bench_overview.png)

> 图解：SimplerEnv-Spatial 由 10 个 Spatial Referring（SRef）和 10 个 Spatial Reasoning（SRsn）任务组成。右图把各模型的 SimplerEnv-Spatial 成功率对标准 Google Robot 成功率作图，箭头标出 SpaVLA 相对最强基线的领先幅度——可以看到标准操作分数高并不等于空间任务强。

标准 SimplerEnv 任务测的是"任务完成"，但完成标准任务并不代表模型真的按空间约束在干活。SimplerEnv-Spatial 在 SimplerEnv 的 Google Robot 上构造了 20 个任务：

- **SRef（10 个）**：方向关系、距离比较、序数选择（如"把从左数第 $n$ 个梨旁边的海绵挪过来"）；
- **SRsn（10 个）**：度量距离约束、想象相机转向、替代视角、物体定义的罗盘坐标系（object-defined compass frame，数据集中刻意没有，专测 OOD 泛化）。

每个任务的指令由仿真器稳定状态生成并做几何校验：去掉空间约束必须剩下多个合法候选，加上约束唯一确定目标；距离约束要求目标距离与陈述值差 1 cm 以内、与其他候选差至少 4 cm。20 个任务中 12 个涉及标注数据里缺失或稀有的物体。每个模型 1,440 次 trial、3 个种子。

## 实验：空间理解、操作与真机泛化

### 空间与通用理解

下表对比了原始 Qwen3-VL-4B 骨干、空间增强 VLM 和 VLA 基线（$^{\dagger}$ 表示用本文数据与配方适配的基线）：

| 模型 | CV-Bench | BLINK | MMSI | MindCube | ViewSpatial | SPAR-Bench | MMMU | MMBench |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B | 86.2 | 61.9 | 27.8 | 23.2 | 39.1 | 35.8 | 49.9 | 83.5 |
| SenseNova-SI-1.1-8B | 81.6 | 63.3 | 43.6 | 85.4 | 54.5 | 46.0 | 50.4 | **84.4** |
| SpatialStack-5B | 85.9 | 58.2 | 28.4 | 37.5 | 51.0 | 68.7 | **55.0** | 83.4 |
| InternVLA-M1$^{\dagger}$ | 83.1 | 44.2 | 31.3 | 70.5 | 41.4 | 74.8 | 35.9 | 64.5 |
| **SpaVLA** | **88.3** | **63.5** | **48.6** | **95.1** | **58.4** | **87.2** | 50.9 | 81.2 |

几个看点：MMSI 从骨干的 27.8% 直接拉到 48.6%，MindCube 从 23.2% 到 95.1%——这两组数字说明 Stage 1 的空间预训练确实"长"出了新能力，而非微调技巧。十个空间基准中 SpaVLA 拿下八个第一；代价是 MMBench 从 83.5% 略降到 81.2%，作者坦承这是空间监督引入的小幅权衡，可以用更大比例的通用多模态监督缓解。

### 机器人操作

| 模型 | Google Robot VM | Google Robot VA | WidowX | SimplerEnv-Spatial SRef | SimplerEnv-Spatial SRsn | SimplerEnv-Spatial 总 |
|---|---|---|---|---|---|---|
| OpenVLA-7B | 45.8 | 52.4 | 4.2 | 20.0 | 18.8 | 19.4 |
| SpatialVLA-4B | 70.0 | 65.8 | 34.3 | 21.2 | 19.0 | 20.1 |
| $\pi_{0.5}$ | 68.3 | 52.1 | 57.1 | 21.2 | 26.8 | 24.0 |
| InternVLA-M1$^{\dagger}$ | 82.6 | 66.0 | 67.2 | 38.1 | 36.4 | 37.3 |
| **SpaVLA** | **83.1** | **75.1** | **68.8** | **68.3** | **62.9** | **65.6** |

标准任务上 83.1%/75.1% 的 Google Robot VM/VA 已是第一梯队；但真正拉开差距的是 SimplerEnv-Spatial：65.6% 对 InternVLA-M1 的 37.3%，**领先 28.3 个百分点**。更值得玩味的是，标准任务和 QA 分数都不弱的模型，在空间任务上可能集体翻车——空间理解必须"通过物理动作被满足"才算数。

![SRef 成功 rollout](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/sref_examples.png)

> 图解：Spatial Referring 成功示例，附指令与模型生成的空间答案。每行展示初始观测、首个成功步和最终状态。

![SRsn 成功 rollout](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/srsn_examples.png)

> 图解：Spatial Reasoning 成功示例，展示方式同上。

### 真机泛化：rearrange、挪盘子、改光照

![真机实验设置](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/real_robot.png)

> 图解：左为 Franka Research 3 + Robotiq 夹爪 + 三个 RealSense D435i（两个外置、一个腕部，花朵遮挡部分视野）；中为域内任务 (a) 与三种 OOD 变体：面包片重新摆放 (b)、盘子挪位 (c)、光照变化 (d)；右为三个模型的成功率对比（(a)(b) 各 18 次 trial，(c)(d) 各 16 次）。

任务是"把从左数第 $k$ 片面包放到近/远盘子里"，所有模型只用 1.2 小时真机数据（200 条遥操作演示）训练：

| 设置 | SpaVLA | $\pi_{0.5}$ | InstructVLA |
|---|---|---|---|
| 域内 (a) | **94.4** | 55.6 | 66.7 |
| 遮挡+重排 (b) | **83.3** | 44.4 | 55.6 |
| 盘子挪位 >20 cm (c) | **68.8** | 0.0 | 0.0 |
| 光照变化 (d) | **56.3** | 31.3 | 25.0 |

第三行最扎眼：盘子挪出训练位置 20 cm 以上，两个基线全军覆没，SpaVLA 仍有 68.8%。博主认为这正戳中了"背答案 vs 真理解"的分水岭——空间判据没变，但执行必须适应当前场景，靠记忆放置端点的策略在这里无处遁形。

![真机 rollout 示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/real_rollouts.png)

> 图解：SpaVLA 真机 rollout，每条指令展示五帧外置相机画面，目标短语加粗。最后三行是同一指令在盘子挪位与光照变化下的重复执行。

## 消融：几何、监督、训练配方，一个都不能少

下面这组消融（VM/VA 为 Google Robot 成功率，Spatial 为 SimplerEnv-Spatial）信息密度很高：

| 配置 | VM | VA | Spatial | MMSI | MindCube |
|---|---|---|---|---|---|
| Stage 1 无几何 | – | – | – | 37.8 | 84.2 |
| Stage 1 有几何 | – | – | – | 43.8 | 93.2 |
| 最终策略 无几何 | 80.1 | 74.2 | 64.7 | 44.2 | 93.8 |
| 最终策略 有几何 | 83.1 | 75.1 | 65.6 | 48.6 | 95.1 |
| Robot-only 训练 | 80.6 | 72.9 | 30.7 | 26.0 | 37.1 |
| 去掉 Spatial QA | 78.5 | 72.4 | 43.6 | 47.9 | 94.9 |
| 直接联合训练 20k | 61.7 | 46.2 | 33.2 | 47.7 | 93.7 |
| 直接联合训练 40k | 72.7 | 57.6 | 35.8 | 46.6 | 93.1 |
| 直接联合训练 60k | 66.1 | 48.8 | 35.4 | 46.1 | 94.3 |
| 完整 SpaVLA | **83.1** | **75.1** | **65.6** | **48.6** | **95.1** |

三个结论：

- **几何输入两端都有用**：Stage 1 加几何让空间均值从 63.6% 升到 66.1%；最终策略去掉几何，VM 掉 3.0 点、MMSI 掉 4.4 点、SPAR 掉 4.7 点。推理时分别掐断 VLM 侧与动作侧几何通路，任一路径保留都明显更好，两路齐开最优（20k 时 VM 83.7% vs 单路 78.6%/77.8%）。
- **空间监督与操作监督缺一不可**：Robot-only 在标准任务上 80.6% 不差，但空间任务只有 30.7%；去掉 Spatial QA 后空间任务掉到 43.6%——空间 QA 分数可以接近，动作层面的空间指令遵循却垮了。
- **渐进训练无法被"多训一会儿"替代**：直接联合训练从 20k 加到 60k，VM 反而从 72.7% 跌到 66.1%，空间任务始终在 35% 徘徊。先建立空间理解、再对齐控制，这个顺序本身就是方法的一部分。

### 空间答案到底有没有用？答案干预实验说话

![答案干预实验](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/ablation_answer_intervention_compact_v2.png)

> 图解：在固定 4k checkpoint 上做首帧答案干预（每种条件 504 个配对 episode，误差棒为 95% 置信区间）。换成正确答案把成功率从 50.0% 提到 55.0%（McNemar $p=0.001$）；换成反事实答案后真实目标成功率跌到 0.2%，而 61.9% 的 episode 转去操作被点名的替代物体（模型自己答错时该比例仅 13.1%）。

这组实验设计得很漂亮：场景、指令、种子全固定，只改首帧答案的内容。反事实答案像一只"提线木偶"——模型指哪，机器人打哪。这说明空间答案不是装饰性的 CoT，而是**实际控制变量**。失败分析也呼应了这一点：37 个"答案点错名"的失败 episode 中，有 35 个机器人交互的正是答案点名的那个物体。

推理策略的对比同样有意思（同一个 20k checkpoint、相同 1,440 个 episode）：

| 推理策略 | SRef | SRsn | 平均 |
|---|---|---|---|
| 原始指令直接控制 | 46.8 | 50.7 | 48.8 |
| 用答案替换指令 | 63.6 | 59.9 | 61.7 |
| **答案条件控制（SpaVLA）** | **68.3** | **62.9** | **65.6** |

把答案"塞进"指令能涨 12.9 点，而 SpaVLA 保留完整的问答上下文再涨 3.9 点。显式答案本身就是一段高质量的空间推理，但如何消费它同样讲究。

### 效率：答案几乎不花额外的钱

在 A100-80GB、bf16、10 步 flow 的设置下：

| 预测阶段 | 延迟 (ms) | p95 (ms) |
|---|---|---|
| 初始答案条件预测（生成答案+动作） | 211.0 | 280.0 |
| 后续答案条件预测（复用首帧答案） | 96.8 | 98.9 |
| 直接指令到动作 | 96.2 | 98.7 |

答案每个 episode 只生成一次，之后复用，稳态延迟与直接控制基本持平。这个设计让"显式推理"摆脱了"推理必然拖慢控制"的刻板印象。

## SpaVLA 作为 System 1 执行器

最后一个问题：SpaVLA 能不能给大模型 planner 当好"手"？实验让 GPT-6 Astra（低推理档）做 System 2 规划器，在执行事件处下发/修正任务级指令，SpaVLA 负责解析局部空间引用并出动作，104 个共享配置覆盖四个多步任务套件：

| 控制器 | Spatial tidy | Spatial drawer | Named lying | Named upright | 平均 (%) | 壁钟时间 (s) |
|---|---|---|---|---|---|---|
| GPT-6 直接控制 | 12.5 | 0.0 | 15.6 | 6.3 | 8.6 | 1202.1 |
| GPT-6 直接控制 + robot-info | 45.8 | 0.0 | 28.1 | 12.5 | 21.6 | 1294.9 |
| $\pi_{0.5}$ | 4.2 | 56.3 | 12.5 | 12.5 | 21.4 | 154.1 |
| InstructVLA | 41.7 | 37.5 | 18.8 | 9.4 | 26.8 | 185.3 |
| InternVLA-M1 | 66.7 | 37.5 | 25.0 | 18.8 | 37.0 | 121.7 |
| **SpaVLA** | **79.2** | **68.8** | **68.8** | **59.4** | **69.0** | **120.1** |

GPT-6+SpaVLA 平均 69.0%，比 InternVLA-M1 高 32 个点，比最强的直接控制高 47.4 个点；壁钟时间 120.1 s，比直接控制低 90.7%，其中非缓存 planner 请求占 57.1 s。任务级规划再聪明，也离不开扎实的局部 grounding 与执行——"大脑-小脑"分工里，小脑才是当前的瓶颈。

![GPT-6 规划、SpaVLA 执行](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/system1/tidy_1.jpg)
![GPT-6 规划、SpaVLA 执行](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/system1/tidy_2.jpg)
![GPT-6 规划、SpaVLA 执行](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/system1/tidy_3.jpg)

> 图解：spatial tidy 任务实例。GPT-6 给出带空间引用的指令（如"把红色可乐罐移到海绵附近"），SpaVLA 将其解析为显式空间答案并执行，三步后完成"离百事最远的饮料放海绵旁、其余放苹果旁"的复杂任务。

## 失败分析：推理错和手脚笨，各占一半

对最终 checkpoint 在 SimplerEnv-Spatial 上的 495 个失败 episode 做了互斥分类：

| 失败类别 | Episode 数 | 占比 |
|---|---|---|
| 答案点错物体 | 37 | 7.5% |
| 错误目标交互（除上述） | 221 | 44.6% |
| 无目标错误的执行失败 | 237 | 47.9% |

![失败桑基图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/failure_sankey_en.png)

> 图解：SpaVLA 在 SimplerEnv-Spatial 上的失败流向。带宽表示 episode 数，按套件、结果、失败类别与原因分解。答案/目标选择失败与纯执行失败各贡献约 17.9 和 16.5 个百分点的总失败率（34.4%）。

![代表性失败示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/SpaVLA-From-Explicit-3D-Spatial-Understanding-to-Robotic-Manipulation/Fig/failure_examples.png)

> 图解：代表性失败轨迹。错物体、错目的地属于推理错误；抓取失败、抽屉拉动不足属于执行错误。每条轨迹展示初始、中间、最终三帧。

另一个侧面数据：在 648 个物体可辨识的 episode 中，生成答案正确率 94.0%；答案正确时成功率 72.6%，答案错误时只剩 5.1%。提升空间理解的上限，依然是最划算的改进方向。

## 要点回顾

- **核心思路**：SpaVLA 把 3D 几何表征（VGGT）与视觉语义（Qwen3-VL）融合，用 VLM 生成的**显式空间答案**直接条件动作专家，把"空间理解"显式接入"动作生成"。
- **数据与基准**：ManiSpatial-565K 提供 56.5 万条轨迹对齐的空间 QA；SimplerEnv-Spatial 用 20 个任务检验空间指令是否真正通过动作被满足。
- **硬结果**：MMSI 48.6%、MindCube 95.1%；Google Robot VM 83.1%；SimplerEnv-Spatial 65.6%，超最强基线 28.3 点；真机盘子挪位场景 68.8% 对基线 0.0%。
- **机制证据**：答案干预实验（反事实答案把操作重定向到替代物体 61.9%）与匹配重训消融共同证明，空间答案在控制中扮演功能性角色，而非摆设。
- **局限**：光照变化下成功率降至 56.3%；每个 episode 只保留一个答案，场景演变后无法自我纠错；VGGT/DINOv2 冻结且仿真策略未用本体状态；MMBench 有小幅回退。

展望未来，把答案的重生成机制与场景演变结合、扩展到移动/双臂本体与更长程任务，是这条路线上最值得期待的方向。

> 本文参考自 [SpaVLA: From Explicit 3D Spatial Understanding to Robotic Manipulation](http://arxiv.org/abs/2612.11628v1)