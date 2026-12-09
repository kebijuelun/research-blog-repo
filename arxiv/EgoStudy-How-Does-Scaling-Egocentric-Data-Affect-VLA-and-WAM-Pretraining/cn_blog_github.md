# EgoStudy：扩第一视角数据，VLA 比 WAM 更受益

机器人灵巧操作数据贵得离谱，而人类第一视角（egocentric）视频几乎"免费"——人们每天都在拍自己做家务、做饭、组装东西。这篇文章要回答一个朴素但没人系统回答过的问题：**把这些人类视频喂给机器人基础模型预训练，到底哪些收益是真实的？** 来自清华与上海期智研究院等机构的作者搭建了名为 **EgoStudy** 的统一预训练与评测协议，固定机器人数据不动，只改变第一视角人类数据的规模和构造方式，对 VLA（Vision-Language-Action Model）和 WAM（World-Action Model）两类模型做了 30 组受控预训练实验。最硬的结果：把人类数据从 1% 扩到 100%，VLA 的腕部位移预测误差在真实机器人 XHand 上下降 **20.2%**，RoboCasa 仿真任务成功率从 38.3% 提升到 **43.8%**；但收益并不均匀——**长进的主要是手腕大动作，手指的精细动作几乎没吃到 scaling 的红利**。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/teaser/EgoStudy_teaser_v4.png)

> 图解：EgoStudy 的整体研究框架。左上角是实验设定——机器人训练数据固定，只扩充第一视角人类数据；右上角展示核心趋势——两类模型的腕部位移误差都随人类数据增加而下降；下方三栏分别展示预训练设计选择、动作分量、以及 VLA 与 WAM 之间 scaling 行为的差异。

## 为什么需要一次"受控研究"？

用人类视频预训练机器人策略，这两年工作不少（VITRA、EgoScale、EgoDex 等），但结论互相"打架"：有的说要详细标注，有的说事件级采样更好，到底谁对？作者指出两个根本困难：

- **不可比**：不同工作用不同的机器人数据集、动作表示、模型架构和评测协议，你看到的提升可能来自数据，也可能来自某个训练 trick，根本分不清。
- **看不清**：大多数工作只报一个总的 action loss，你不知道改善的是手腕还是手指，也不知道离线指标能不能转化为闭环控制成功率。

而把 **VLA 和 WAM 放在一起研究** 尤其有价值。这两类模型的"出身"完全不同：VLA 把预训练好的视觉-语言表征（如 Qwen3-VL）适配到动作预测上；WAM（如 Fast-WAM）则带着视频生成的底子（Wan2.1-I2V），把动作学习和未来视觉预测绑在一起。同一批人类经验，对它们的作用路径可能完全不同——这正是 EgoStudy 想拆解的东西。

## 统一协议：一个共享的灵巧动作空间

实验设计的关键在于 **把一切变量锁死，只放开人类数据**。两类模型预测同一个 108 维的动作空间，每个时间步预测 32 步动作 chunk：

- 每只手 = 1 个手腕位姿 + 5 个指尖位姿；
- 每个位姿用 3D 位置 + 6D 旋转表示；
- 手腕动作表达在 **初始相机坐标系** 下的相对位移与旋转，指尖位姿则相对于手腕表示，把"手臂怎么动"和"手怎么捏"解耦。

这个设计的聪明之处在于：人类的手和机器人的手长得完全不一样，但只要都映射到"手腕 + 指尖"这套抽象描述上，两类数据就在同一个监督空间里相遇了，人和机器人的差异被压缩到一个固定 IK 解码器里。

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/exp42/data_examples.png)

> 图解：共享灵巧动作空间的可视化。红点与箭头分别表示动作目标的位置与朝向（为清晰省略了 2 个轴），上排是统一的描述空间，下排对应不同本体（embodiment）的具体形态——人类的手与双手机器人 XHand 描述的是同一套动作。

### 两类模型与训练配方

- **VLA**：Qwen3-VL-4B-Instruct 视觉-语言骨干 + GR00T 风格 action expert，从当前图像、指令和状态预测连续动作。
- **WAM**：Wan2.1-I2V-14B-480P 视频骨干 + action diffusion transformer，联合预测未来视频和动作（Fast-WAM 架构），动作 token 会去 attend 视频 latent。

两者都用 AdamW、cosine 学习率衰减、对齐的 batch size 和更新步数，监督均为 masked action flow matching，WAM 额外多一个视频 flow-matching loss。

### 数据构成：约 1.8 万小时原料，炼出 2206 小时

预训练池子分两大部分。第一视角人类数据由自采数据加上公开数据集的手部标注片段组成：EgoDex（633.8 小时）、VITRA（347.2 小时，聚合了 Ego4D、EPIC-KITCHENS、Something-Something V2 三个子集）、HOT3D、HOI4D；机器人数据来自真实双手机器人 Bimanual XHand（272.7 小时）和仿真厨房 RoboCasa-GR1（80.8 小时）。

| 类别 | 数据集 | 时长（小时） |
| --- | --- | --- |
| Egocentric | EgoDex | 633.831 |
| | VITRA（小计） | 347.217 |
| | ├ Ego4D | 272.855 |
| | ├ EPIC-KITCHENS | 55.808 |
| | └ Something-Something V2 | 18.554 |
| | HOT3D | 2.936 |
| | HOI4D | 1.525 |
| | Self-collected | 867.414 |
| Robot | Bimanual XHand | 272.676 |
| | RoboCasa-GR1 | 80.837 |
| **合计** | | **2206.436** |

采样上有一个值得注意的工程细节：人类数据占 75% 的样本，各来源权重与其"过滤后时长的平方根"成正比——对大数据集做开方降温，防止自采的 867 小时淹没一切；机器人两个来源的采样概率固定（XHand 20%、RoboCasa-GR1 5%），保证换人类数据规模时机器人端的"学习暴露"严格一致。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/data/dataset_sampling.png)

> 图解：预训练样本的分配方案。第一视角数据集共占 75%，概率正比于过滤后时长的平方根；VITRA 聚合了三个子集；双手机器人 XHand（20%）和 RoboCasa-GR1（5%）的采样概率在所有实验中固定不变，这是"只动人类数据"这一控制变量的落地方式。

数据处理流水线也统一：同步存储 20Hz 的 RGB、相机位姿、手部位姿和语言描述；视觉-语言模型为每个语义完整的动作片段写详细 caption；不可用的视频、手部轨迹、相机轨迹全部过滤掉，无效坐标用 validity mask 排除。

### 评测指标：把动作拆开了看

离线评测用反归一化后的 masked MSE：

$$
\operatorname{MSE}_m(\hat{x}, x) = \frac{\sum_j m_j (\hat{x}_j - x_j)^2}{\sum_j m_j}
$$

三个分量各自报数：腕部位移 $\mathcal{L}_{\mathrm{trans}}$、手腕旋转 $\mathcal{L}_{\mathrm{rot}}$、指尖位姿 $\mathcal{L}_{\mathrm{finger}}$（指尖位置与旋转拼接后联合平均）。每个配置跑 3 个随机种子取均值。闭环评测则在 RoboCasa-GR1 上做标准化的后训练（posttraining），用预训练神经 IK 把指尖目标转成关节角，每个任务 10 次试验共 240 次 rollout。

## 实验一：scaling 第一视角数据，到底有没有用？

先给结论：**有用，而且对两类模型都成立**。人类数据从 1% 扫到 100%（1%、3%、10%、30%、100% 五档），机器人数据暴露固定，四个"模型 × 机器人域"组合的腕部位移 MSE 全部单调下降。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/exp41/vla_validation.png)

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/exp41/wam_validation.png)

> 图解：左为 VLA、右为 WAM 的机器人验证集曲线。横轴是预训练更新步数，纵轴是腕部位移 MSE；不同颜色的曲线对应不同人类数据占比（1% 到 100%）。四个组合（VLA/WAM × XHand/RoboCasa）全部呈现"人类数据越多、误差越低"的一致趋势，说明 EgoStudy 中确实存在有效的人到机器人迁移。

定量上看，用半对数拟合 $\hat{E}(p) = a + b \log_{10} p$ 总结，数据放大十倍带来的误差下降为：XHand 上 VLA 累计下降 **20.2%**、WAM 下降 **18.8%**；RoboCasa-GR1 上分别为 **14.6%** 和 **9.6%**。注意两个定性结论从这张图就显现出来了：**VLA 的 scaling 增益更陡，但 WAM 的绝对 loss 更低**——"更低的绝对误差"和"更强的 scaling 收益"描述的是预训练表现的不同侧面，不能混为一谈。

那离线指标的改善能转化为真实任务吗？作者在 RoboCasa-GR1 上做闭环验证：VLA 成功率从 38.3% 升到 **43.8%**，WAM 从 39.6% 升到 **45.4%**，且在所有有 rollout 结果的数据档位上，验证集误差越低、后训练成功率越高。这给了社区一个重要的实用结论：**机器人域验证 loss 可以作为预训练好坏的可靠代理指标**，不用每次都跑昂贵的闭环评测。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/exp41/robocasa_success.png)

> 图解：RoboCasa-GR1 任务成功率随预训练数据规模的变化。横轴为人类数据占比，纵轴为成功率；实线为预训练 + 后训练的结果，灰色虚线为无预训练基线。两类模型的成功率都随人类数据增加而上升，与离线验证 loss 的下降趋势一致，说明离线收益确实迁移到了闭环控制。

## 实验二：数据怎么加工，比数据有多少同样重要

接下来是四项数据处理的消融实验，每次只改一个因素。

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/exp42/episode_completeness.png)

![Figure 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/exp42/caption_detail.png)

![Figure 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/exp42/source_diversity.png)

![Figure 10](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/exp42/temporal_sampling.png)

> 图解：四项数据消融的结果面板，均报告共享机器人验证集上的腕部位移 MSE。(a) 语义完整片段 vs 未切分的原始录像；(b) 详细 caption vs 仅"动词+名词"两词简化 caption；(c) 多来源混合 vs 只用 EgoDex 单一来源；(d) 事件级采样 vs 固定步长采样。前两者的横轴为预训练更新步数，后两者为对比柱状结果。

**语义完整的 episode 是刚需。** 把长视频切成"有明确目标和可观察完成状态"的完整动作片段，比保留原始时长、只加标注的做法在两个机器人域、两类模型上都取得更低的验证误差。原因不难理解：完整片段让"指令—动作"的对应关系在联合预训练中最清晰，模型不用在一堆与任务无关的画面上浪费容量。

**详细 caption 一致地有帮助。** 消融把任务指令换成只有两个词的极简 caption（一个动词 + 一个名词），轨迹和位姿目标保持不变，结果两类模型在两个域上都变差了。语言标注越详细，轨迹和语言的"对齐"越充分——这与摘要中的第一个核心发现一致。

**来源多样性是性价比之王。** 只用 EgoDex 加机器人数据训练，腕部位移 MSE 飙到多来源混合参考值的 **2.8~5.7 倍**。等量的数据，混合来源覆盖的动作、物体、环境都更广。（严格说，混合条件同时保留了更多机器人示教，所以差距来自来源多样性与机器人监督的共同变化，这点作者在文中也很诚实地标注了。）

**采样方式要看模型"性格"。** 这是最有意思的一个非对称结果：**WAM 吃事件级采样**（在一个语义事件中均匀铺开动作目标），**VLA 反而吃固定步长采样**。作者的解释是：WAM 需要从"一个事件如何展开"中学习未来视频，而固定步长给 VLA 提供了一个一致的时间间隔来预测位移。这个设计的启示很实际——别指望一套数据处理流程对两类模型通吃。

## 实验三：scaling 的红利，手指没分到

这是全文最重要的发现之一。把腕部位移、手腕旋转、指尖位姿三个分量的误差分开看 scaling 曲线：

![Figure 11](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/exp43/component_scaling.png)

> 图解：不同动作分量随人类数据规模的误差变化。横轴为人类数据占比（1% 到 100%），纵轴为各分量的 MSE，共三个分量（腕部位移、手腕旋转、指尖位姿）× 两个机器人域 × 两类模型的组合。只有 **腕部位移** 呈现稳定下降，手腕旋转和指尖位姿在两个模型、两个域上都没有一致的改善趋势。

也就是说，**人类数据的 scaling 收益几乎全部流向"手臂往哪移"这种大尺度运动，而"手指怎么捏"几乎原地踏步**。作者的假说很合理：从第一视角视频估计出来的手部动作标签本身有噪声，大尺度的腕部位移能扛住这种噪声，而手腕朝向的微小变化、指尖的毫米级调整会被标签误差直接淹没。再加上接触任务中哪怕一点点位姿偏差都会改变手指接触物体的部位，而人和机器人的手几何不同、补救方式也不同——这条路天生难走。

这个发现对整个"用人类视频解锁灵巧操作"的叙事是个冷静剂。它不是说这条路错了，而是说 **当前的动作估计精度下，这条路的上限主要在移动与对准，精细抓握还得靠别的东西**（更准的手部追踪、触觉、或真实机器人数据）。

## 实验四：同样的人类数据，VLA 和 WAM 为何一个更能"scale"？

最后一个问题最烧脑：为什么 VLA 对数据规模更敏感，WAM 的绝对 loss 却更低？作者从表征和骨干两个角度做了尸检。

**跨本体表征对齐。** 把同一观测帧的 visual token 做 mean-pool 并 L2 归一化，定义"相对分离度" $R$：人与机器人特征均值的距离，除以各自域内的聚集散度。$R$ 越小，说明两类本体在特征空间里靠得越近。

![Figure 12](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/exp44/relative_separation_display.png)

> 图解：随人类数据规模增加，VLA 与 WAM 视觉特征的变化。相对分离度 $R$ 在 VLA 的最终层（左，两个机器人域均如此）随数据增加而下降，即人与机器人的特征越来越靠近；而 WAM 的第 10、20、30、40（最终）层都没有呈现一致的收敛趋势。

机制上的解释很自洽：**VLA 只需要输出共享动作空间里的动作**，学习目标天然鼓励它丢掉"这是人手还是机械手"的外观差异、抓住共同的运动线索；而 **WAM 还必须预测未来视频**，像素级的预测目标逼着它保留手和场景的特异性视觉细节，人与机器人的特征因此难以真正合流。

**骨干容量实验** 进一步验证了上面的故事。把 VLA 骨干从 Qwen3-VL-4B 换成 8B，scaling 收益几乎不变——说明 4B 的骨干已经足够榨取"共享动作"这个结构；而把 WAM 的视频骨干从 Wan2.1-14B 换成弱一档的 Wan2.2-5B，人到机器人的迁移能力反而 **下降** 了——WAM 的 scaling 高度依赖视频骨干消化第一视角视频的能力。

![Figure 13](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/EgoStudy-How-Does-Scaling-Egocentric-Data-Affect-VLA-and-WAM-Pretraining/figures/exp44/backbone_scaling.png)

> 图解：骨干容量对 scaling 收益的影响。左半部分，Qwen3-VL 4B 与 8B 两个 VLA 的腕部位移误差随数据规模的下降幅度基本一致，说明 4B 骨干已足以提取人与机器人共享的特征；右半部分，Wan2.1 骨干的 WAM 能随数据规模持续获益，而换成 5B 的 Wan2.2 后迁移能力反而退化，说明 WAM 更依赖强大的视频骨干来"消化"第一视角数据。

这两组实验拼出一个此前被低估的图景：

- **VLA 建模的是本体无关（embodiment-invariant）的动作**，小动作数据里的共性就能学，甚至 4B 模型就够，数据好 scale；
- **WAM 的收益更依赖视频骨干本身的容量**，动作本质上是"从视频预测里顺带抽出来的"。但像素级预测这个训练目标也在反噬它——逼着模型关注本体特异性，反而可能限制它长期 scaling 的潜力；
- 顺带一提：视频预训练先验与第一视角预训练，对机器人基础模型来说功能可能高度重叠——两者提供的都是关于环境、运动和物体的先验知识。这解释了为什么 WAM 从 egocentric 数据中榨出的额外收益相对有限。

## 总结与展望

这篇文章没有提出新模型，但它的价值在于把"用人类视频预训练机器人"这件事从玄学变成了可复现、可比较、可操作的科学。核心收获可以压缩成这几条：

- **数据构造与数据规模同等重要**：语义完整的 episode、详细的语言标注、多来源混合是稳定收益项；采样方式则要对模型家族"因材施教"（VLA 用固定步长，WAM 用事件级）。
- **scaling 的收益是选择性的**：人类数据从 1% 到 100%，腕部位移误差最高降 20.2%，但手腕旋转和指尖位姿几乎不受益——精细灵巧操作仍是未解之题。
- **VLA 和 WAM 的 scaling 机制本质不同**：VLA 赢在共享动作空间的表征对齐、随数据持续受益；WAM 胜在绝对 loss 更低，但增益绑定在视频骨干的容量上，且像素预测目标可能反成 scaling 的天花板。
- **机器人域验证 loss 是闭环成功率的可靠代理**，社区可以借此大幅降低预训练研究的评测成本。

展望来看，既然瓶颈已经定位到"动作标签噪声"和"像素级预测的本体绑定"这两个具体环节，下一步的方向也就清晰了：更精准的手部动作估计（或触觉等额外监督）去打开精细分量的 scaling 空间，以及为 WAM 设计不被外观细节绑架的预测目标——谁能解决其中一个，谁就能真正榨干人类视频的 1.8 万小时。

> 本文参考自 [EgoStudy: How Does Scaling Egocentric Data Affect VLA and WAM Pretraining?](https://arxiv.org/abs/2611.30490)