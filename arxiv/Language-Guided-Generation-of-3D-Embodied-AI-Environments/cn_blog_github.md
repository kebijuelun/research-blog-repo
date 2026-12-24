# Holodeck：用空间约束生成可交互3D场景

具身智能需要大量可交互的 3D 训练环境，但人工搭建成本高，扫描场景交互性有限，硬编码的程序化生成又难以覆盖多样需求。Holodeck 的核心思路是：让 GPT-4 把一句自然语言拆解成户型、材质、门窗、物体和空间关系，再从 Objaverse 检索资产，并用约束求解器完成可交互场景布局。在 680 名研究生参与的人类评估中，Holodeck 在住宅场景的整体偏好上获得 64.4% 的支持，高于 ProcTHOR；用其生成场景微调的 ObjectNav 模型，在 NoveltyTHOR 上取得 20.40% 的平均成功率，高于使用相同类型资产、但采用基线布局的 +Objaverse 方法的 17.02%。

## 为什么具身智能需要“可生成”的 3D 环境

具身智能体通常先在模拟器中学习，再迁移到更复杂的环境。训练场景是否丰富、合理、可交互，直接影响智能体能见到多少物体、空间结构与任务组合。

已有环境主要来自三条路线：

- **人工设计**：AI2-THOR、RoboTHOR 等场景质量高，但需要 3D 艺术家参与，规模和类型难以快速扩展。
- **真实场景扫描**：能减少建模劳动，但扫描得到的场景通常缺少充分的交互能力。
- **程序化生成**：ProcTHOR 已能批量构建完整、可交互的住宅，却依赖人工规则，主要覆盖浴室、卧室、厨房和客厅。

另一条文本生成 3D 的路线借助 CLIP、扩散模型、深度预测或 NeRF 生成物体与场景。这类方法在视觉上不断进步，但生成的网格或 NeRF 往往缺少模块化的物体组合与交互接口，难以直接用于具身智能训练。针对单一环节的户型生成或物体排列模型，则容易受任务数据集类别限制，也难以保证整个场景的一致性。

![Holodeck 生成的多样场景](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/intro.png)

> 图解：Holodeck 不局限于住宅，可以生成街机厅、水疗中心、博物馆等场景，也能响应“维多利亚风格”“养猫的研究者”“星球大战粉丝”等细粒度描述。最后两类要求不仅改变物体清单，还会影响装饰与空间组织。

Holodeck 把问题收敛为一个可执行流程：**用语言模型提供常识与设计方案，用资产库提供可交互物体，用优化算法保证物理布局合理。** 它建立在 AI2-THOR 之上，因此生成结果不仅是可观看的 3D 图像，更是能供智能体行动的模拟环境。

## 整体流程：把一句话拆成多轮设计任务

Holodeck 没有让 GPT-4 一次性输出完整场景，而是把设计过程拆成多个专用模块。每个模块通过独立提示词获得结构化答案，再把答案转换为 AI2-THOR 中的具体参数。

![Holodeck 整体流程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/pipeline.png)

> 图解：文本输入依次经过 Floor & Wall、Doorway & Window、Object Selection 和 Constraint-based Layout Design 四个模块。蓝色对话框表示简化后的 LLM 提示，模块输出逐步变成户型、材质、门窗、资产与物体位姿，最终组成可交互环境。

每个提示词都包含三部分：

1. **Task Description**：说明设计背景、目标和限制。
2. **Output Format**：规定 JSON、坐标或约束列表等输出结构。
3. **One-shot Example**：用一个具体示例减少格式歧义。

完整提示还加入了防错规则，例如“每个房间最小面积为 9 m²”。对象选择提示要求模型给出物体描述、期望尺寸、数量、变化类型，以及放在大物体表面的小物体；布局提示则要求先确定不依赖其他物体的锚点，再按从大到小的顺序排列物体，并尽量把大家具靠墙放置。

这种拆分的价值在于，GPT-4 负责它更擅长的语义判断与常识推理，精确坐标和物理可行性则交给检索与求解模块处理。

## 从建筑骨架开始：户型、墙体与材质

### 户型与墙高

Floor & Wall Module 将每个房间简化为矩形，用四个角点坐标表示：

$$
\{(x_i, y_i),\ i \in [1,2,3,4]\}
$$

GPT-4 直接提出房间坐标、尺寸和连接关系，同时给出地板与墙面材质描述。户型提示要求房间连通、不重叠、互不包含，长宽限制在 3–8 m，最大面积为 48 m²；墙厚被简化为零。墙高也由语言模型根据场景建议，例如博物馆可以采用更高的层高。

![可定制的户型生成](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/floor_plan_1.png)

> 图解：面对多房间和复杂空间要求，Holodeck 能生成与描述对应的矩形房间组合。这里展示的重点是房间数量、相对位置和连接方式可以随文本变化，而不是套用单一住宅模板。

### 材质选择

系统提供 **236 种材质、每种 148 种颜色**。对每种材质，系统保存图像表示，再用 OpenCLIP ViT-L/14 比较材质图像与 GPT-4 文本描述的相似度，选择得分最高者；颜色也根据描述从 Matplotlib 的 148 种颜色中检索。

![墙面与地面材质定制](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/material.png)

> 图解：材质会随场景语义改变，例如监狱可以使用混凝土墙面和地面；“粉色”“红砖墙”“棋盘格地板”等明确要求也会进入检索条件。材质模块因此承担了风格定制，而不只是给房间贴上统一纹理。

## 门窗模块：把功能要求变成建筑参数

Doorway & Window Module 分别查询门与窗的设计。门连接两个房间，连接方式包括：

- `doorframe`：有门框但没有门；
- `doorway`：安装门；
- `open`：两个房间之间没有隔墙。

门宽分为单门 1 m 和双门 2 m，系统从 **40 种门样式** 中按文本描述进行 CLIP 检索。窗户则有 **21 种类型**，涵盖固定窗、推拉窗和上悬窗；LLM 需要给出所在房间、墙面方向、宽高、数量和窗台离地高度。同一房间内的窗户保持相同类型和尺寸，也不要求每面墙都安装窗户。

![门窗数量、位置与尺寸定制](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/window_door.png)

> 图解：门窗并非固定装饰。“轮椅可通行”会对应更宽的门，“阳光房”可以配置多扇落地窗，说明语言中的功能需求能够转化为具体建筑参数。

![Holodeck 中的门资产示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/door.png)

> 图解：门资产具有不同外观，系统根据门与房间风格的文本描述选择匹配样式，同时保留连接类型和宽度等结构参数。

![Holodeck 中的窗资产示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/window.png)

> 图解：窗户候选覆盖不同开启方式和比例。最终选择同时受窗型、可用尺寸、墙体方向与房间功能约束。

## 物体选择：不仅“像”，还要类别对、尺寸合适

Object Selection Module 先让 GPT-4 列出场景需要的地面、墙面、天花板和台面物体，再为每个物体生成详细描述与目标尺寸。例如，查询可以是“multi-level cat tower, 60 × 60 × 180 cm”。

![可定制的场景物体](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/assets.png)

> 图解：Holodeck 能按文本选择并放置地面、墙面、小物体和天花板物体。大物体与小物体之间存在层级关系，例如桌面物品会作为子物体随桌子一起进入设计结果。

对候选资产 $o$ 和 LLM 提议的物体 $o'$，系统综合三类指标。

**视觉相似度** 取候选资产三个视角渲染图与目标描述之间的最大 CLIP 相似度：

$$
\mathcal{V}(o,o')=\max_{i\in I}\operatorname{CLIP}(i,t')
$$

**文本相似度** 使用 Sentence-BERT 的 `all-mpnet-base-v2` 计算两段描述的相似性：

$$
\mathcal{T}(o,o')=\operatorname{SBERT}(t,t')
$$

仅看图像可能把外观相近、类别不同的物体混淆，文本分数因此承担类别校准作用。**尺寸差异** 则取宽、高、深绝对误差的平均值：

$$
\mathcal{S}(o,o')=\frac{|w-w'|+|h-h'|+|d-d'|}{3}
$$

最终匹配分数为：

$$
\mathcal{M}(o,o')=\alpha\mathcal{V}(o,o')+\beta\mathcal{T}(o,o')-\gamma\mathcal{S}(o,o')
$$

其中 $\alpha=100$、$\beta=1$、$\gamma=10$，系统选择分数最高的资产。尺寸项前的负号很重要：视觉和文本越相似越好，尺寸误差则越小越好。

## 核心创新：让 LLM 描述关系，让求解器决定坐标

直接让 LLM 输出每个物体的绝对坐标和朝向看似简单，但物体一多，就容易出现越界、碰撞和不符合常识的组合。Holodeck 改为让 LLM 输出“咖啡桌在沙发前、朝向沙发、靠近沙发”这类关系，再由求解器寻找具体位置。

![空间关系约束及其求解结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/constraints.png)

> 图解：左侧的语言关系被组织成房间场景图，右侧是约束满足算法找到的布局。语言模型不再直接操作连续数值，而是提供可检查的相对空间条件。

系统预定义五类、共十种软约束：

| 类别 | 约束 | 含义 |
|---|---|---|
| Global | `edge`、`middle` | 靠墙或位于房间中部 |
| Distance | `near`、`far` | 与另一物体较近或较远 |
| Position | `in front of`、`side of`、`above`、`on top of` | 相对位置或上下承托关系 |
| Alignment | `center aligned` | 与另一物体中心对齐 |
| Rotation | `face to` | 朝向另一物体中心 |

在布局提示给出的地面物体规则中，`near` 对应距离大于 50 cm、小于 150 cm，`far` 对应距离不小于 150 cm。软约束允许少量违反，以便在无法同时满足所有语义要求时仍能找到布局；**物体不得碰撞、必须位于房间边界内** 则是不可违反的硬约束。

### DFS：在网格中自回归搜索

深度优先搜索（DFS）求解器用五个变量描述每个地面物体：

$$
(x,y,w,d,\mathrm{rotation})
$$

其中 $(x,y)$ 是二维中心坐标，$w,d$ 是包围盒宽度和深度，旋转角从 0°、90°、180°、270° 中选择。算法先为 LLM 选定的锚点物体尝试位置，再依次放置后续物体；后续物体只能依赖已放置物体，满足更多软约束的位置权重更高，违反硬约束则直接拒绝。

![DFS 约束满足过程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/dfs.png)

> 图解：系统先用网格限定搜索空间，从锚点物体开始扩展候选布局，再放置床头柜等关联物体。搜索运行固定的 30 秒，收集多个候选并返回满足约束总数最多的方案。

### MILP：把关系转成线性优化

论文还实现了混合整数线性规划（MILP）求解器。每个物体用 $x$、$y$ 和两个布尔旋转变量 $\mathrm{rotate}_{90}$、$\mathrm{rotate}_{180}$ 表示，两个旋转变量同时为真即表示旋转 270°。

例如，物体 A 与 B 中心对齐可写为：

$$
A_x=B_x\quad \text{或}\quad A_y=B_y
$$

由于“或”本身不是线性约束，实现时引入二元辅助变量和附加约束。MILP 版本使用 GUROBI 求解，将除 `near`、`far` 外的关系作为硬约束，距离关系则进入优化目标。它与 DFS 的差别在于约束处理方式和搜索机制，二者共享同一套语言关系输入。

墙面物体由“位于哪个地面物体上方”和“离地高度”确定；台面小物体则先由 LLM 提议，再调用 AI2-THOR 的 `RandomSpawn` 在承托表面上随机放置。

![同一输入的多个布局变体](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/variants.png)

> 图解：LLM 和布局搜索都具有多样性，同一文本可以得到不同的资产组合与空间布局。这为批量生成训练环境提供了变化来源，同时仍保留硬约束保证基本可用性。

这个设计的关键收益是分工明确：语言模型输出人类容易理解的关系，求解器负责数值一致性与物理可行性。后面的消融实验也表明，这比直接预测绝对坐标更可靠。

## 51,464 个资产如何变成可交互物体

### GPT-4-V 自动标注

Holodeck 从 Objaverse 1.0 筛选适合室内设计的资产，并结合 ProcTHOR 资产，形成 **51,464 个带标注资产** 的库。GPT-4-Vision 接收物体在 0°、90°、180°、270° 四个方向的多视图截图，输出结构化标注。

![GPT-4-V 资产标注示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/asset_annotation.png)

> 图解：自动标注同时覆盖语义、几何和摆放属性。它们不仅用于检索，还为 ObjectNav 的物体类别、碰撞处理和摆放位置提供元数据。

标注字段包括：

- 类别与最接近的 WordNet Synset；
- 长、宽、高、体积和质量；
- 正面视角、详细描述与组成材质；
- `onCeiling`、`onWall`、`onFloor`、`onObject` 四个布尔摆放属性。

### 导入 AI2-THOR 的工程流程

Objaverse 模型不能原样高效加载到模拟器中。系统先下载并转换为适合运行时加载的 mesh，再生成表面可见性点，将复杂模型分解为更简单的凸 mesh 以支持碰撞检测，最后压缩 albedo、normal、emission 纹理和模型格式。

针对大量资产反复加载的问题，系统加入对象缓存和内存卸载机制。Objaverse 之外的模型也能经过同一管线进入场景，包括文本生成 3D 模型的结果。

![导入额外的文本生成 3D 资产](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/add_new_asset.png)

> 图解：示例中的物体由 LumaAI 生成。自动导入流程使资产库可以继续扩充，为缓解特定类别缺失提供了接口。

默认渲染器是 Unity，以便高效训练具身智能体；需要更高视觉真实感时，也可以切换到 Blender。

![Unity 与 Blender 渲染对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/unity_vs_blender.png)

> 图解：Unity 面向交互与训练效率，Blender 面向展示真实感。两种渲染选项共享场景内容，服务于不同的使用阶段。

### 生成成本

附录给出了较明确的效率数据：生成含 $k$ 个房间的交互式房屋需要

$$
3+3k
$$

次 API 调用。使用 `gpt-4-1106-preview` 时，成本约为每房间 0.2 美元；在配备 M1 芯片的 MacBook 上，单房间生成约需 3 分钟，包含 API 请求和布局优化时间。

## 人类评估：场景是否真的更好

三项用户研究共有 **680 名研究生** 参与，分别检验住宅场景质量、52 类多样场景的泛化能力，以及约束布局的有效性。

### 住宅场景对比 ProcTHOR

研究覆盖浴室、卧室、厨房和客厅，每类 30 个场景，两套系统共准备 120 个场景，并按类型组成 120 对。ProcTHOR 可以使用与 Holodeck 相同的 Objaverse 资产，因此比较重点不只是资产库规模。

标注者看到顺序打乱的俯视图，从三个维度判断哪边更好或相当：资产选择是否忠实于场景类型、布局是否符合现实与常识、整体更偏好哪个场景。

![Holodeck 与 ProcTHOR 的人类偏好对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/total_pie_plot.png)

> 图解：三组饼图分别统计资产选择、布局一致性和整体偏好，并展示百分比与对应标注数量。Holodeck 在三项上的支持率分别为 **59.8%、56.9%、64.4%**，整体偏好的优势最明显。

研究还计算 CLIP Score：将场景俯视图与提示“a top-down view of [scene type]”比较，使用在 LAION-2B 上训练的 OpenCLIP ViT-L/14，分数为余弦相似度乘以 100。人工设计的 iTHOR 场景作为参考上界。

![四类住宅场景的 CLIP Score](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/clip_scores_new.png)

> 图解：图中比较四类住宅场景的 CLIP Score，星号表示 iTHOR 由人类专家设计。Holodeck 明显超过 ProcTHOR，并接近 iTHOR，趋势与人类偏好评估一致。

![iTHOR、ProcTHOR 与 Holodeck 的住宅场景定性比较](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/system_compare.png)

> 图解：四种住宅场景的并排示例展示了资产和布局差异。该图用于直观理解定量结果：Holodeck 的优势来自更贴合场景语义的物体组合，以及更接近人工设计的空间组织。

### 52 类场景：从住宅扩展到商店、公共空间与工作空间

多样化评估从 MIT Scenes 数据集中筛选 52 类室内场景，排除游泳池、地铁等需要特殊结构的类型，覆盖商店、家庭、公共空间、休闲与工作空间五大类。每种场景仅输入名称，生成 5 个结果，共 **260 个场景**。

标注者结合俯视图和 360° 视频，从资产选择、布局一致性和类型匹配度出发给出 1–5 分。研究同时加入 ProcTHOR 与 iTHOR 各 20 个住宅场景作为参照。

![52 类 MIT 场景的人类评分与示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/mit_scenes.png)

> 图解：图中汇总 52 类场景的人类评分，并给出部分定性示例。三条水平线分别表示 iTHOR、Holodeck 和 ProcTHOR 在四种住宅场景上的平均分，便于把新类型分数放入参照系。

在 52 类中，**28 类的 Holodeck 得分高于 ProcTHOR 在住宅场景上的表现**。这说明它的覆盖面已经超出基线的规则范围，但并不意味着所有类型都同样可靠：餐厅等复杂布局仍然困难，牙科诊室需要的牙科 X 光机等特殊资产也难以从 Objaverse 找到。

![另外 20 类生成场景](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/mit_scenes_1.png)

> 图解：附录补充了与主文示例不同的 20 类 MIT 场景，进一步展示类型覆盖范围。它们同样由场景名称驱动，体现统一流程在不同空间功能上的复用。

### 布局消融：关系约束优于直接给坐标

实验固定场景中的物体，只替换布局算法，避免资产差异干扰结论。四种方法分别是：

- **Constraint**：Holodeck 的空间关系约束与求解；
- **Absolute**：LLM 直接输出绝对坐标和朝向；
- **Random**：在无碰撞条件下随机摆放；
- **Edge**：把物体沿墙摆放。

标注者综合越界、碰撞、可达空间和布局真实感，对四张打乱顺序的俯视图排序。下表报告 Mean Reciprocal Rank（MRR），数值越高越好。

| 方法 | Bathroom | Bedroom | Kitchen | Living Room | Average |
|---|---:|---:|---:|---:|---:|
| Absolute | 0.369 | 0.343 | 0.407 | 0.336 | 0.364 |
| Random | 0.422 | 0.339 | 0.367 | 0.348 | 0.369 |
| Edge | 0.596 | 0.657 | **0.655** | 0.672 | 0.645 |
| Constraint | **0.696** | **0.745** | 0.654 | **0.728** | **0.706** |

Constraint 在浴室、卧室和客厅上领先，平均 MRR 达到 0.706。厨房中 Constraint 与 Edge 几乎相同，分别为 0.654 和 0.655，因为厨房物体本来大多沿墙排列。Absolute 的表现与 Random 接近，主要问题是碰撞和越界。

![不同布局方法的定性对比](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/layout_compare.png)

> 图解：同一组物体在不同布局策略下呈现明显差异。定性结果与 MRR 相互印证：只满足“放进房间”并不等于布局合理，相对位置、朝向和可达空间同样影响人类评价。

## 下游验证：生成场景能否帮助机器人导航

场景看起来合理只是第一步。论文进一步研究 Object Navigation（ObjectNav）：智能体需要在环境中找到指定类别的物体。

已有 ObjectNav 基准主要围绕家庭环境，多个基准合计仅支持 16 类目标物体。为测试新场景和新物体，作者邀请两位专业数字艺术家构建 **NoveltyTHOR**：包含 Office、Daycare、Music Room、Gym、Arcade 五类，每类两个实例，共 10 个测试环境、92 种独特物体。钢琴、跑步机等目标类别不在原有 ObjectNav 任务中。

![NoveltyTHOR 场景俯视图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/novelty_thor_continued.png)

> 图解：NoveltyTHOR 的五类场景各有两个实例，由艺术家独立设计。它提供的是测试分布，不作为 Holodeck 微调场景的人工训练数据。

![NoveltyTHOR 场景俯视图（续）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/novelty_thor.png)

> 图解：续图展示其余测试环境。新场景同时改变空间类型与目标物体类别，因此能够检验智能体面对分布变化时的泛化能力。

### 训练设置与对照

所有非随机方法都从同一个 ProcTHOR-10K 预训练模型出发。该模型已经训练约 4 亿步，面向 16 类物体，视觉部分采用 CLIP 系架构，包含 CNN 编码器和捕获时序信息的 GRU。

- **ProcTHOR**：直接使用预训练模型。
- **+Objaverse**：用 Holodeck 的场景类型物体选择增强 ProcTHOR，再在其场景上微调，资产相近但布局不同。
- **+Holodeck**：仅用场景名称及其改写提示 Holodeck，每类自动生成 100 个场景，再进行微调。

每个模型使用 100 个场景训练 5000 万步，在 8 张 Quadro RTX 8000 GPU 上约需一天，并根据各自验证场景选择最佳 checkpoint。表中的“zero-shot”指没有使用 NoveltyTHOR 的人工构建场景进行训练，而非模型完全没有经过微调。

![新场景中的零样本物体导航](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/embodied_demo_new.png)

> 图解：以 Music Room 为例，先用 Holodeck 合成同类训练场景，再把预训练智能体微调后放到专家设计的新环境测试。生成环境中的钢琴、提琴盒和大提琴相互靠近，与人工场景的组织方式相似。

### 结果：布局带来了资产之外的收益

下表报告 Success（%）和 SPL（Success weighted by Path Length）。Success 衡量是否找到目标，SPL 进一步按路径效率加权，二者都是越高越好。

| Method | Office Success | Office SPL | Daycare Success | Daycare SPL | Music Room Success | Music Room SPL | Gym Success | Gym SPL | Arcade Success | Arcade SPL | Average Success | Average SPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 3.90 | 0.039 | 4.05 | 0.041 | 5.20 | 0.052 | 2.84 | 0.029 | 2.54 | 0.025 | 3.71 | 0.037 |
| ProcTHOR | 8.77 | 0.031 | 2.87 | 0.011 | 6.17 | 0.027 | 0.68 | 0.002 | 2.06 | 0.005 | 4.11 | 0.015 |
| +Objaverse | 18.42 | 0.068 | 8.99 | 0.061 | 25.69 | 0.157 | **18.79** | 0.101 | **13.21** | **0.076** | 17.02 | 0.093 |
| +Holodeck | **25.05** | **0.127** | **15.61** | **0.127** | **31.08** | **0.202** | 18.40 | **0.110** | 11.84 | 0.069 | **20.40** | **0.127** |

+Holodeck 的平均 Success 为 **20.40%**，平均 SPL 为 **0.127**，均为四者最高；在 Office、Daycare 和 Music Room 上优势尤其明显。Gym 和 Arcade 中，+Holodeck 与 +Objaverse 较接近，说明语义合理的布局并非在所有场景都带来同样的额外收益。

ProcTHOR 在 NoveltyTHOR 上表现很弱，部分结果接近甚至低于随机策略，主要原因是预训练阶段的目标物体覆盖不足。+Objaverse 已是很强的对照，因为它补齐了相似资产；在此基础上，+Holodeck 的进一步提升更能体现布局先验的价值。

## 局限：资产覆盖、复杂布局与文化偏差

论文展示的失败模式主要来自两处。

首先是 **复杂空间和资产缺口**。餐厅需要更复杂的功能分区与成组家具布局；牙科诊室等专业空间依赖少见设备，检索库没有合适资产时，语言模型知道“应该有什么”也无法生成准确结果。更丰富的资产、更成熟的布局算法是直接改进方向。

其次是 **文化偏差**。偏差既可能来自 GPT-4，也可能来自检索资产。当提示包含“Japanese”等文化相关词时，结果可能过度使用漫画海报等刻板元素。加入“no cultural bias”后缀或补充更细致的要求，在定性示例中能缓解这一问题，但不能保证彻底消除。

![通过提示缓解文化偏差](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Language-Guided-Generation-of-3D-Embodied-AI-Environments/images/mitigate_bias.png)

> 图解：左侧结果更容易堆叠典型文化符号，调整提示后，场景对这些符号的依赖有所减少。这是定性缓解示例，不代表偏差已经被系统性地量化或完全解决。

此外，当前房间采用矩形表示，生成过程依赖商业 LLM API；单房间约 3 分钟、每房间约 0.2 美元的成本，也会影响大规模使用时的效率与预算。论文计划继续扩充 3D 资产，并探索更多具身智能应用。

## 总结

- Holodeck 将自然语言转换为户型、材质、门窗、物体和布局参数，在 AI2-THOR 中生成可交互环境。
- 核心设计是让 GPT-4 提供语义与空间关系，再由 DFS 或 MILP 求解坐标，以硬约束避免碰撞和越界。
- 51,464 个标注资产、视觉—文本—尺寸联合检索，以及完整的资产导入管线，共同支撑多样化场景生成。
- 人类评估中，Holodeck 的整体偏好达到 64.4%，约束布局平均 MRR 为 0.706，优于直接坐标、随机和靠墙布局。
- 在 NoveltyTHOR 上，使用 Holodeck 场景微调的模型取得 20.40% 平均 Success 和 0.127 平均 SPL，证明生成环境能帮助智能体适应新场景与新物体。

未来若能补足专业资产、增强复杂布局能力并系统评估文化偏差，这套“语言常识 + 资产检索 + 约束求解”的路线有望覆盖更多具身任务。

> 本文参考自 [Language Guided Generation of 3D Embodied AI Environments](https://arxiv.org/abs/2312.09067)