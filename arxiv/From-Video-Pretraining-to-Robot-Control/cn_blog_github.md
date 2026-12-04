# Praxis-1：把视频基础模型炼成实时机器人策略

Runway 的这篇技术报告回答了一个行业级问题：能不能直接把一个大规模视频生成模型改造成机器人策略？答案是可以——**Praxis-1** 在一个 27B 参数的 MoE 视频基础模型上，只外挂一个 314M 的 action expert，就让模型一边"想象"未来画面、一边输出动作。最硬的两个数字：在 NVIDIA RoboLab-120 榜单上以 46.25%（555/1200 episodes）成为排名第一的 world action model 和开源机器人基础模型；RT-1 数据微调的 SimplerEnv 得分 80.0%，而同数据微调的 FLUX 3 Action 只有 39.7%。更关键的是它的诊断结论：动作误差的大头来自"想象的未来不够准"，而不是"动作头不够好"——这直接指出了下一步算力该往哪投。

## 一、背景：VLA 与视频模型各自缺什么

桌面操作机器人需要理解物体、预测物理交互的下一秒。这些知识在网页上数十亿小时的视频里就有，而机器人示教数据极其昂贵——最大的开源数据集也只有几万小时。

- **VLA 路线**（OpenVLA、π0、GR00T 等）：借预训练视觉-语言骨干引入网页知识，但骨干从未学过"预测未来帧"。
- **视频生成模型**：恰好就是在学预测未来。于是出现了一批 **world action model**——把视频模型当世界模型，再从它"想象的未来"里读出动作。

这类模型有三个设计问题：动作如何进入视频模型而不损伤它？训练前先喂什么数据？剩余误差来自哪里、下一步算力往哪投？Praxis-1 用一整份技术报告逐一作答。

## 二、架构：解耦以保留，耦合以行动

### 2.1 视频骨干

Praxis-1 的底座是一个 27B 参数的视频扩散基础模型，核心特征：

- **DDT 式 encoder-decoder 结构**：14 层的 condition encoder 在 2×2 latent patch 上读全序列，6 层的 velocity decoder 只在完整 latent 网格上处理加噪目标，并按 token 被 encoder 输出调制——大部分深度跑在 1/4 的 token 上。
- **稀疏 MoE**：20 个 FFN 层中 17 个采用 DeepSeek-V3 式 MoE（1 个共享 + 128 个路由 expert，每 token 激活 8 个），总参数 26.9B，**每 token 仅激活 2.8B**，推理便宜。
- **压缩 latent 空间**：冻结的 Wan2.2 VAE，时间 4×、空间 16×16 压缩，序列短，利于实时控制。文本走冻结的 Qwen3.5-2B。

博主点评：选 MoE 不是炫技——policy 每个 chunk 都要跑一次主干，2.8B 激活量直接决定了能否单卡实时。

### 2.2 从全注意力到 chunk-causal 世界模型

底座预训练时是整段全注意力（帧能看到"未来帧"），但机器人行动时未来还不存在。第一阶段中期训练（mid-training stage 1a）把模型改造成 **chunk-causal** 结构，一次策略决策对应 6 个 latent 帧（15Hz 下 24 帧 / 24 行动行，即 1.6 秒）：

1. **Teacher forcing + 干净副本**：序列中每个 chunk 既有加噪版，也有之前各 chunk 的干净副本，模型学着"给定干净历史、去噪当前 chunk"。
2. **Block-causal mask**：加噪 chunk $k$ 只能看到 $<k$ 的干净 chunk 和自身，永远看不到自己的干净副本（否则等于抄答案）。
3. **每 chunk 独立噪声水平**（Diffusion Forcing 风格）。
4. **位置编码**：干净副本与其加噪孪生共享位置。

收益很实在：**训练即部署**（闭环控制展开的正是训练时的 mask）；**一次前向训练所有上下文深度**（$K=4$ 个 chunk 每样本监督 4 次，类似 LM 训练）；干净历史可以提前算好。代价是序列翻倍、稀疏 mask 下 MFU 难做（这也是后文系统优化的动机）。

### 2.3 Action expert：挂在主干 encoder 上的第二个 decoder

这是全文最巧的设计。Action expert 只有 314M 参数（16 层，交替 cross-attention 与 self-attention，宽 1024），设计规则是 **"decouple to preserve, couple to act"**：

- **解耦**：主干永远不读动作或位姿 token，它始终是个纯粹的视频模型；但动作 loss 仍通过 tap 反向训练主干。
- **耦合**：expert 的第 $\ell$ 层 cross-attention 读主干 encoder 第 $b(\ell)$ 块的输出，8 个 tap 深度为 $b = (0, 2, 4, 6, 7, 9, 11, 13)$，最深的 tap 正是视频 decoder 自己的条件来源：

$$
\mathrm{KV}_\ell = \big[\, W_{\mathrm{g}}\, G \,;\; W_{\mathrm{tap}}\big(\gamma \odot \mathrm{RMSNorm}(z_{b(\ell)})\big) \big],
$$

其中 $z_b$ 是第 $b$ 块的帧 token，$G$ 是全局 token（registers、指令、锚定帧）。注意一个细节：expert 的 chunk-$k$ 查询不仅看 $k$ 之前的干净帧，**还看 $k$ 自身的加噪视频帧**——也就是说，动作是在"模型此刻正在想象的未来"上条件化的，这才是 world action model 而非普通 policy。消融也证实了这一点：主干只跑一次、expert 单独去噪 2 步，RoboLab-120 只有 28.5%，而 2 步联合去噪是 39.3%。

每个 chunk 的 expert 查询 token 包括：1 个边界位姿 token $P_k$、8 个可学习 future token、6 个 action token（每个打包 4 行动作，共 24 行）。动作以 **chunk 起点位姿为参考系**（位置 + 6D 旋转 + 绝对夹爪），expert 只预测小而有界的增量。

### 2.4 一套规则管所有 mask

![注意力掩码规则](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/From-Video-Pretraining-to-Robot-Control/figures/masks.png)

> 图解：四宫格展示同一套规则生成的四种 mask（对比底座模型的全注意力）。行是 query、列是 key；$G$ 为全局 token，$c_j$ 为 chunk $j$ 的干净副本，$n_k$ 为加噪 chunk，$e_k$ 为 expert token。四条规则：(1) 全局 token 人人可见、但只互看（兼作 attention sink，防止未来信息两跳泄漏）；(2) 主干 encoder 中干净 chunk 互看、加噪 chunk 只看干净历史和自己；(3) decoder 只持加噪 chunk，历史通过 encoder 间接到达；(4) expert 的 cross-attention 跟随 chunk $k$ 的规则，self-attention 严格按 chunk 分块。训练、推理、视频、动作共用这一套规则。

### 2.5 训练目标

视频与动作两路都用 rectified flow：

$$
x_t = (1-t)\,x_0 + t\,\epsilon, \qquad v^\star = \epsilon - x_0 .
$$

每个 chunk 独立采样视频时间 $t^{v}_k \sim \mathrm{Shift}_5(\mathcal{U}(0,1))$（偏向高噪声，沿用 DreamZero）与动作时间 $t^{a}_k \sim \mathcal{U}(0,1)$。**两个时间独立采样是关键**：若动作时间绑定视频时间，expert 就能抄"近乎干净视频"的捷径，而部署时根本没有这种视频。总损失：

$$
\mathcal{L} = \mathrm{MSE}\big(\hat v^{v}, v^{v\star}\big) + \mathrm{MSE}\big(\hat v^{a}, v^{a\star}\big) + 10^{-4}\,\mathcal{L}_{\mathrm{balance}} .
$$

视频 loss 全程保持开启，微调时也不例外。

## 三、四阶段训练与数据配方

![四阶段训练流程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/From-Video-Pretraining-to-Robot-Control/figures/timesteps.png)

> 图解：预训练中 flow 时间 $t$ 的采样分布。logit-normal 分布的 shift 随视频时长增长并在 10 秒饱和——越长的片段在越高噪声下训练。中期训练将其替换为按 chunk 的 shifted-uniform 方案。

完整训练分四步，只有 action expert（阶段 2）和每机器人投影（阶段 3）是随机初始化：

| 阶段 | 目标 | 要点 |
|---|---|---|
| 0 视频预训练 | 图像/视频/音频 | 全注意力，专有数据 |
| 1a chunk-causal 改造 | 同阶段 0 | 在概念均衡的预训练任务混合上续训 |
| 1b 具身视频 | 视频 | 机器人、第一人称人类、通用、渲染交互视频，15fps |
| 2 动作中期训练 | 视频 + 动作/手部/用户输入 | 接入随机初始化的 expert，学习率与梯度线性 ramp 保护视频模型 |
| 3 机器人微调 | 视频 + 动作 | 单一机器人，除冻结编码器外全量训练 |

数据配比（已发布 base checkpoint）：**第一人称人类视频约 48%、机器人视频约 37%、通用视频约 14%**，渲染交互视频不足 1%。绝对量上：约 5.5 万小时第一人称视频、约 6.5 千小时带动作标注的机器人视频（DROID、ABC-130K、LeRobot 社区数据等）。为什么第一人称视频占大头？因为它展示的"灵巧手操作"视角与机器人头部相机接近，任务和场景远超机器人数据所能覆盖。

优化上用 Muon（权重矩阵）+ AdamW，bf16 权重加随机舍入，无 fp32 主副本。阶段 1b/2 跑在 384–768 张 H100 上，到 DROID 微调起点约两周、到发布的 base 约三周，共见约 3.3T content token。

### 中期训练消融：六个塑造配方的实验

每项改动都在固定的双臂代理任务上按预注册规则裁决（Table 中的 Δ 为部署端点误差变化，单位 cm，负值更好）：

| 问题（实验 vs 对照） | Δ | 结论 | 采纳？ |
|---|---|---|---|
| 先具身中期训练再微调 | **−0.37** [−0.54, −0.19] | 中期训练有用 | 是 |
| 中期训练加动作 | −0.01（oracle **−0.09**） | 改善读数，视频不变 | 是 |
| Mixture-of-Transformers（动作进主干） | +0.01 [−0.20, +0.23] | 同分但更贵 | 否 |
| shifted 视频噪声日程（shift 5） | **−0.28** [−0.48, −0.08] | 想象视频更好 | 是 |
| 仅 expert 采样（视频早停） | **+0.28** [+0.16, +0.40] | 联合去噪重要 | 否 |
| 第一人称视频加 3D 手部姿态目标 | −0.01 [−0.09, +0.08] | 持平 | 后为覆盖度加入 |

三条结论值得记住：有帮助的改动几乎都作用于 **想象视频** 而非动作读数；加动作只改善 oracle 不改善部署（瓶颈的镜像证据）；动作塞进主干同分但更贵，所以保留独立 expert。

## 四、三层评测体系

真实机器人是 ground truth 但慢且难复现，Praxis-1 建立了三级评测：

- **离线指标**：核心是 oracle vs deployment 分解（详见下节），外加 50 个噪声级上的 flow-time loss 曲线（"U-plot"），无需采样即可在每个 checkpoint 上运行。
- **闭环仿真**：RoboLab-120（DROID 式单臂 120 任务）、LIBERO/RoboCasa（因在中期训练数据中，用非标准协议，不与公开数字比较）、MuJoCo DROID 台架、SimplerEnv（Google 机器人，与公开数字可直接比较）、MolmoSpaces（320 episodes 家庭操作）。
- **真实机器人**：Positronic 运营的 Franka FR3 台架（标准 6 任务 + 来自 PhAIL 的 10 个难任务）、与 FLUX 3 Action 的 10 任务正面对比、双臂 YAM 台架。

三个层级并不总是一致：离线排名没预测准真实机器人排名；某设置仿真更高但真机打平。团队的用法是：离线筛仿真、仿真筛上真机、真机 + RoboLab 定发布。

## 五、核心发现：瓶颈在"想象未来"，不在动作头

这是全文最有价值的实验。借鉴 mimic-video，对同一批 held-out DROID 窗口，分别让 expert **读真实未来视频**（oracle）和 **读自己想象的视频**（deployment），指标为 chunk 末端执行器位置误差（cm）。

![Oracle 与 deployment 误差分解](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/From-Video-Pretraining-to-Robot-Control/figures/oracle.png)

> 图解：已发布单臂 checkpoint 在 32 个 held-out DROID 窗口上的 XYZ 端点误差（取 chunk 2–4 均值）。给定真实未来时误差约 1.14cm，读自己想象的未来时约 5.71cm——相差约 5 倍。也就是说，**把未来变成动作这一步已经很准，误差几乎全部来自"预测的是哪个未来"**。

三个佐证：

- **Re-read gap 极小**：把想象的视频冻结、让 expert 当真实未来再读一遍，误差变化不足 0.15cm——expert 读自己的想象和读真实一样好。
- **误差低方差**：约 85% 的部署误差对每个采样种子都复现，是系统性偏差而非随机噪声。
- **训练侧证据一致**：加动作改善 oracle 不改善 deployment；降低 deployment 的改动（如 shift 5）oracle 不动——它们都通过想象视频起作用。

博主点评：这个分解相当于给所有 world action model 研究者递了一张"算力分配地图"——别卷动作头了，去卷视频预测。

### 扩展实验：视频预训练到底买来了什么

![视频小时数扩展研究](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/From-Video-Pretraining-to-Robot-Control/figures/scaling.png)

> 图解：在同家族 20B dense 前身模型上，每个点是一种数据臂在某个预训练时长（10/100/1k/10k/100k 小时）上的 checkpoint，各微调 15k 步后测 oracle 误差（93 个 held-out 窗口均值 ± SEM）。(a) 三种视频（通用/第一人称/机器人）从零预训练都随小时数稳定降低 oracle 误差且幅度相近；(b) deployment 与 oracle 之差在 9–11cm 间纹丝不动，与数据和时长无关。

关键数字：仅用通用视频从零预训练，oracle 误差从 10 小时的 7.49cm 一路降到 100k 小时的 3.69cm；100 小时处三种视频几乎打平（6.83 / 6.72 / 6.75cm）；从通用视频模型初始化再加机器人/第一人称视频，在小规模下几乎不再降。结论：**在这个规模上，预训练改善的是动作读数，还没改善部署所依赖的视频预测**——具身中期训练正是为弥合这个缺口而设。

## 六、中期训练算力扩展：更多 compute，更强微调起点

![中期训练算力扩展](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/From-Video-Pretraining-to-Robot-Control/figures/compute_scaling.png)

> 图解：横轴为到达该 checkpoint 的总训练算力（含视频预训练，log-log）。(a) DROID（中期训练见过的机器人）：灰点为不做微调的五个中期训练 checkpoint，蓝点为各自 50k 步 DROID 微调后的 RoboLab-120 成绩（每点 600 episodes），微调后从 25.5% 升至 41.2%，后期彼此进入噪声范围；未微调的中期 checkpoint 本身并不稳定提升。(b) RT-1（从未见过的机器人）：同样五个 checkpoint 各微调 30k 步，SimplerEnv 成功率从 56.3% 升至 80.0%。虚线为拟合趋势，仅作参考。

两个要点：

- **没见过的机器人也受益**：RT-1 不出现在任何训练阶段，但微调起点越晚分越高。直接从预训练底座微调的零点是 41.0%，最早的中期 checkpoint 是 56.3%，最晚 80.0%——说明中期训练改善的是主干本身，而不只是对它见过的机器人的适配。
- **离线侧呼应**：五个 DROID 微调的 oracle 误差从 1.28cm 降到约 1.0–1.1cm，而 deployment 误差停在 5.0–5.8cm 不动——与上一节"瓶颈在想象"完全自洽。

![微调前后 oracle 误差](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/From-Video-Pretraining-to-Robot-Control/figures/inventory_scaling.png)

> 图解：五个中期训练 save 的 oracle 端点误差（log-log），灰点为未微调、蓝点为 50k 步 DROID 微调后（第三个即发布 checkpoint）。微调把每个 save 的 oracle 和 deployment 误差都拉低，且 oracle 随算力呈下降趋势。

## 七、想象视频评测：让世界模型自己"交卷"

既然动作读的是想象的视频，那想象本身的质量可以直接评：从单张首帧出发，无 ground truth 地滚 12.6 秒视频，由 VLM judge（GPT-6 Astra）按"对象对、目的地对、动作对"裁决是否遵循指令。

![从单帧想象未来并行动](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/From-Video-Pretraining-to-Robot-Control/figures/imagined_rollouts.png)

> 图解：Praxis-1 DROID checkpoint 从同一首帧、两条不同指令滚出的两个想象未来：把橘子放到盘子上 vs 放到砧板上。首帧之后每一帧都是生成的，模型预测的 12.6 秒视频与它要执行的动作一起产出。judge 判定两者都遵循了指令。

DROID 集上（35 条指令、每模型 104 次 rollout）：**Praxis-1 遵循率 52.9%**，FLUX 3 Action 48.6%，DreamZero-DROID 42.1%，Cosmos3-Nano 22.9%（前两者在噪声范围内打平，后两者显著落后），OpenWAM-α 仅 1.4%。双臂 YAM 集上，mid-trained base 在 MolmoAct2 台架上达 55.2%；SO-101 上 Praxis-1 67.8% vs FLUX 3 Action 17.8%（$p<0.001$）。

![长时程想象 rollout](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/From-Video-Pretraining-to-Robot-Control/figures/long_horizon.png)

> 图解：未经任何机器人微调的 mid-trained base，在双臂 YAM 台架上从单个构造首帧预测全部三个相机视角约 20 秒，且指令在 rollout 中途切换（如"拿起盘子→交给另一只臂→插入碗架→回到休息位"）。仅展示视频质量，非任务成功率。

还有一个面向未来的小实验：冻结模型、在其"下一 chunk 的表征"上训练一个小头预测本 episode 成功概率，仅用整条 episode 成败做监督。在 272 条未见过的真实 Franka episode 上，4 个 chunk（约 6 秒）后 AUROC 达 0.77，且对 9 个 checkpoint/采样器组合的成功率领序 Spearman 相关 0.79——"用想象的未来给自评打分、进而自我改进"的雏形。

## 八、后训练实战：五种形态，包括只用 29 分钟数据的新机器人

### 单臂 Franka（DROID）

配方：从约两周处的中期 checkpoint 出发，277 小时成功 episode、50k 步、恒定学习率 $5\times10^{-5}$、整任务指令。两个反直觉发现：**cooldown 反而更差**（36.7% vs 41.0%）；末端执行器目标优于关节目标。谱系表显示越晚的中期起点微调后 RoboLab 越高（25.5% → 41.2%），发布的 checkpoint 是第三个（39.2%，兼顾真机表现）。

### 双臂 YAM

2,632 小时三视角数据先训 16k 步，再 1,375 小时续训，最终对最后 10k 步的 checkpoint 做权重平均。20 维双臂末端动作、三个 256×416 相机 tile，实机可完成放杯子、合盖、清瓶等日常任务。

### Noble Machines：29 分钟数据学会新任务

仅用 154 条仿真示教（约 29 分钟）微调 4,000 步（16 卡约 3.6 小时）：接近训练分布的两种布局 15/15 全成功，更难的长程"清空三块木板"任务 8/10。

### RT-1：从未见过的机器人，SimplerEnv 80.0

![RT-1 微调后的闭环 rollout](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/From-Video-Pretraining-to-Robot-Control/figures/rt1_rollouts.png)

> 图解：在 RT-1 数据上微调后的 Praxis-1 控制 Google 机器人在 SimplerEnv 中执行三个任务的首帧到末帧画面（仿真、头部相机）。微调数据（fractal，94.5 小时、578 条指令）从未出现在任何训练阶段，机器人自身的输入输出投影从零学起。

| 模型 | Coke | Move near | Drawer | Apple | mean4 |
|---|---|---|---|---|---|
| **Praxis-1** | **98.3** | 81.7 | 56.5 | 83.3 | **80.0** |
| RT-1 converged | 85.7 | 44.2 | 73.1 | 6.5 | 52.4 |
| VideoVLA | 92.3 | 82.9 | 66.2 | 50.9 | 73.1 |
| World Tokens | 91.0 | 65.0 | 78.7 | 93.5 | 82.0 |
| FLUX 3 Action（同数据微调） | 70.0 | 44.2 | 38.9 | 5.6 | 39.7 |

比 RT-1 本身高 28 个点；基于视频/世界模型的公开方法中只有 World Tokens 更高。塑造配方的四个发现：中期训练贡献最大（从预训练底座出发低 21.6 分）；**20% 噪声固定在 $t=1$** 再涨 7.5 分；后半程 checkpoint 权重平均稳定涨 4–16 分；小数据早过拟合（RT-1 约 27 个 epoch 见底，DROID 要 43–47）。

### SO-101：低成本机械臂也能跑

用 LeRobot hub 上 3,956 个公开数据集（约 1,260 小时）微调，靠"运动检查 + CLIP 外观检查"自动从视频标注腕部相机（比按名字找多出约 62% 数据集的腕部视角）。真机可完成折毛巾、擦盘子等任务，场景相机和腕部相机可插拔。

## 九、主结果汇总

| 基准（协议） | Praxis-1 | 基线 |
|---|---|---|
| RoboLab-120（官方协议 1200 episodes） | **46.25%**（555/1200） | FLUX 3 Action 42.9%、Atomic-WAM 39.6%、Cosmos 3 Nano 36.8%、DreamZero 25.7%；开源 VLA：π₀.₅ 28.0%、GR00T N1.6 7.2% |
| MolmoSpaces（320 episodes） | **45.9%** | FLUX 3 Action 24.1%、Cosmos3-Nano 22.5%、GR00T N1.7 25.3%、π₀.₅ 17.8% |
| 真实 FR3，FLUX 3 官方 10 任务 | 88/100 [80.2, 93.0] | FLUX 3 Action 80/100 [71.1, 86.7]（Fisher $p=0.18$，打平偏优） |
| SimplerEnv mean4 | **80.0** | 同数据微调 FLUX 3 Action 39.7；RT-1 52.4 |

RoboLab-120 上排在它前面的四个 entry 里，两个是直接驱动前沿模型的 agent（AMP1 86.0%、SenseNova-RoboRSI 57.1%），两个是闭源模型——**Praxis-1 是所有 world action model 和开源机器人基础模型中的第一名**。而且 agent 路线慢：同类台架基准上每 episode 要算约 55 分钟，Praxis-1 每个 1.6 秒动作 chunk 只需约 0.15 秒。

### 与前沿 LLM agent 的正面对比

同一双臂 YAM 台架、同一批任务、各 30 episodes：

| 任务 | Praxis-1 成功 | Astra 成功 | 平均完成时间（Praxis-1 / Astra） | 单任务成本比 |
|---|---|---|---|---|
| Pen cap | 8/10 | 7/10 | 0:15 / 7:04（28×） | 53× |
| Sponge in bag | 10/10 | 10/10 | 0:22 / 4:17（11.5×） | 72× |
| Die in bag | 10/10 | 10/10 | 0:11 / 2:45（15.3×） | 77× |
| **合计** | **28/30** | 27/30 | **0:16 / 4:26（16.4×）** | **58×** |

成功率相当，但 Praxis-1 快 16.4 倍、单任务成本低约 58 倍（$0.04 vs $2.12）。两者其实互补：agent 擅长规划新任务，快速 policy 擅长实时执行——这也指向未来的"agent 调用 policy"架构。

## 十、实时推理：两步去噪就够，RTC 消灭接缝

### 少步采样与 guidance 搜索

每个去噪步都是一次主干 + expert 全前向，步数直接决定延迟。闭环仿真中 **2 步 Euler 不低于 4/8/20 步**。作者的解释：扩散模型的高噪声步决定全局结构、低噪声步只补细节，2 步 + shift 12.5 让网络只在 $t=1$ 和 $t\approx0.93$ 求值，把算力花在未来结构被决定的地方。guidance（仅文本 CFG）与 grid shift 两个旋钮需逐机器人调：

![Guidance 与 shift 搜索图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/From-Video-Pretraining-to-Robot-Control/figures/guidance_map.png)

> 图解：单臂 DROID checkpoint 在视频 guidance 与 grid shift 网格上的闭环成功率变化（相对起点"guidance 1, shift 8"的百分点，每格 600 个仿真 episode）。箭头为逐步搜索路径：guidance 3 提升、guidance 4 + shift 12.5 达到最优点，继续加大任一个旋钮都回落。最终发布设置：video guidance 4、shift 12.5、2 步。

### 服务延迟

发布服务器跑在单张 H100 上，一次调用返回 24 个 15Hz 目标（1.6 秒动作）：

| 调度方式 | 单臂 | 双臂 |
|---|---|---|
| Chunked + 流式观测（默认） | **144 ms** | **176 ms** |
| Chunked + 整段历史 | 286 ms | 380 ms |
| Real-time chunking（含优化） | 146 ms | 165 ms |

两个默认开启、且不改变动作的优化：**跳过最后一次视频 decoder 前向**（动作不读它）；流式观测下 **提前启动主干**（主干不读动作和当前位姿，历史到了就能先算）。

### Real-time chunking：修接缝，而不是修模型

朴素 chunked 执行中，机器人跑完一个 chunk 要停住等答案（约占 32% 时间）。RTC 让机器人每 12 行（0.8s）就发起下一次调用、保持运动，答案重复已执行的 prefix 并接续。难点在接缝：

- **实测位姿锚定**：模型的新计划从"调用时刻的位姿"出发（回归斜率 1.02），但此时手臂已经沿着 prefix 走出了 4–7cm。
- **朴素 crossfade 会振荡**：12 行步长 + 6 行淡入使每次调用部分撤销上一次，递推根 $-(1-r)\approx-0.81$ 是振荡根。
- **Rebase 规则**：从 prefix 末端以模型自身的行差（运动）接续，偏移在一个 chunk 内衰减到零——振荡根降到约 0。

效果：静止时间从 32% 降到 5%；最大指令步长从 31.6cm 的接缝降到 1.8–2.6cm；五物体抓放进袋任务完成时间中位数 9.1s vs 15.2s（成功率差异不显著）。注意 RTC 对延迟敏感：调用延迟 1.0s 时仿真成功率掉到 0/24，作者建议仅当往返 < 0.6s 时启用。

## 十一、系统工程与量化

### 训练吞吐：MFU 从 10.5% 到 20.1%

chunk-causal teacher forcing 的干净副本让序列翻倍、块稀疏 mask 难跑、expert 又多一张网。关键优化（64×H100 配对 A/B）：

| 优化 | 收益 |
|---|---|
| 全可见 tile 标记 + FlexAttention FlashAttention 后端 | 1.57× |
| 按实际执行的块稀疏注意力计价打包 | 1.24× |
| 分块编译 + MoE gather/dispatch 图内重算 | 1.12× |
| **阶段 1 合计（MFU 10.5% → 17.8%）** | **1.70×** |
| Pack 感知的 action expert（expert 耗时 480→72ms） | 1.48× |
| 显存优化换 1.5× 更大 batch | 1.10× |
| **阶段 2 合计（MFU 11.5% → 20.1%）** | **1.74×** |

### NVFP4 量化：权重 54.4GB → 17.5GB，成绩基本不掉

对路由 expert（占 26.9B 中的 25.7B）做 5k 步量化感知训练（QAT），E2M1 + 块缩放的 NVFP4：RoboLab-120 上 279/600（46.5%）vs bf16 的 287/600（47.8%，McNemar $p=0.50$）；真实双臂台架 26/30 vs 28/30（不显著）。策略权重从 54.4GB 缩到 17.5GB。需要注意的是：目前数字来自 H100 上的模拟量化，原生 NVFP4 路径（Blackwell）尚未闭环评测。

## 十二、局限与未来方向

- **相似物体选错**：真机最常见失败是抓向外观相似物，且 20 例中 17 例错误在选择阶段就已体现在想象的视频里——再次印证瓶颈在视频预测。原因是指令中属性词出现率训练约 40% vs 基准 12%，模型过度依赖形容词。
- **世界模型限制 policy**：部署误差是从采样未来继承的固定偏差；尚没有 deployment 误差的 scaling law。
- **抓取与多步任务**：扁平/厚/圆形物体抓取、大物体释放、失败后重抓仍是弱项；多步任务需要逐步给指令（单指令 0/2，分步 3/3）。
- **仿真到真机迁移**：仿真里的改进（更大 shift、仿真 RL 微调）不保证迁移。
- **评测规模**：真机每任务仅 5 episodes，区间宽。

## 总结

- **架构**：27B MoE 视频基础模型 + chunk-causal 改造 + 314M 独立 action expert 经 8 层 tap 读主干——"解耦以保留视频能力，耦合以条件化想象的未来"，2 步联合去噪即可单卡实时控制。
- **核心诊断**：oracle 1.14cm vs deployment 5.71cm，误差约 5 倍来自"想象的未来不准"，下一步收益在视频预测而非动作头。
- **数据与扩展**：约 48% 第一人称视频的中期训练混合；更多中期训练算力对见过和没见过的机器人都持续提升微调后表现。
- **成绩**：RoboLab-120 官方协议 46.25%，world action model 与开源机器人基础模型双第一；SimplerEnv 80.0 vs 同数据 FLUX 3 Action 39.7；比前沿 LLM agent 快 16 倍、便宜 58 倍。
- **开放**：四个 checkpoint（DROID、YAM、SO-101 微调 + mid-trained base）及 NVFP4 版本，含推理、服务、仿真、微调代码，Apache 2.0 发布。

展望：作者正在推进两个方向——把 Praxis-1 作为快速控制器接入语言/视觉-语言 agent 的"大脑-小脑"架构（初步探针已显示中途换指令能重定向 policy），以及让模型用想象的未来给自身打分、走向自我改进的 world action model。

> 本文参考自 [Praxis-1: From Video Pretraining to Robot Control](http://arxiv.org/abs/2612.04352v1)