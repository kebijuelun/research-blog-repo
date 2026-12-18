# MolmoWeb2：两阶段微调加异步强化学习，开源网页智能体追平教师

目前最强的网页智能体（Computer Use Agents，CUAs）大多掌握在闭源 API 厂商手里，而开放权重的模型又不公开训练数据和中间 checkpoint，社区始终缺少一套能完整复现、自由定制的全流程方案。购物、订票、查资料、填表单这些高频数字任务都发生在浏览器里，搞清楚网页智能体的性能究竟来自哪一步，对开源生态至关重要。这篇工作从 Qwen3.5 出发，用「严格过滤的蒸馏数据 + 两阶段监督微调（SFT）+ 真实网站上的异步在线强化学习（RL）」打通了全链路，并开源了全部模型、数据、代码和 Chrome 插件。最硬的结果是：27B 版本在 Online-Mind2Web 上取得 **75.3%** 的任务成功率，在长程任务基准 Odysseys 上完美解决 **46.0%** 的任务，整体追平了参数量大自己 12 倍的教师模型；最小的 2B 版本只需 8GB 显存即可跑在消费级硬件上。

## 开源网页智能体的卡点：数据、裁判与训练流水线

要理解 MolmoWeb2 的价值，先看它面对的三类现有玩家：

- **闭源 API 产品**：如 OpenAI Operator、Gemini Computer Use，能力顶尖，但完全不公开训练细节。
- **开放权重模型**：如 Fara、UI-TARS、GUI-Owl-1.5，可以下载和微调，却不公开训练数据与代码，无法真正复现。
- **完全开源项目**：如 MolmoWeb 只做 SFT，OpenWebRL 只做轻量热启动加 RL，各自只覆盖了一个训练阶段，性能明显落后于开放权重模型。

这篇文章不仅要造一个更强的开源模型，更要回答一个工程问题：从基座模型到能用的网页智能体，每一步到底该做什么？下图展示了它在 Online-Mind2Web 上的位置。

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/om2w_grey_arxiv.png)

> 图解：Online-Mind2Web 基准上的模型尺寸—性能分布（使用 WebJudge 配合 GPT-6 Luna 评判）。横轴为模型规模，纵轴为任务成功率。MolmoWeb2 的 2B、4B、9B、27B 四个版本位于已知尺寸模型的帕累托前沿（Pareto frontier）上，其中 27B 版本追平了未公开具体规模的闭源模型 Fable 5.2 和 GPT-6.2 Astra。

沿着训练流水线往回拆解，作者发现了四个核心瓶颈：

1. **教师能力天花板**：开源数据集 MolmoWebMix 的蒸馏教师（基于 Gemini-3-Flash 的 AxTree 智能体）在 Online-Mind2Web 上只有 44.6% 的成功率，学生很难超越老师。
2. **数据标签噪声**：MolmoWebMix 原先使用基于 GPT-4o 的 WebVoyager 裁判过滤数据，漏进了大量「没做完却判对」的假阳性轨迹。
3. **网站与任务覆盖面窄**：现有数据集中在少数热门网站，且几乎全是单网站任务，缺少跨网站协作和有害请求拒答数据。
4. **在线 RL 又慢又容易被「作弊」**：真实网站交互慢，同步训练导致 GPU 大量空转；同时，宽松的 LLM 裁判会让智能体学会糊弄判分器，而不是真正完成任务。

## 数据构建与过滤：强教师蒸馏 + GPT-6 Luna 严格把关

针对上述前三个数据瓶颈，团队构建了 **MolmoWebMix2**，共包含 33K 条轨迹、589K 个步骤，平均每条轨迹 18 步。所有轨迹都是单轮指令：用户给出一个任务，智能体自主操作直到结束。

下表对比了 MolmoWebMix2 与现有公开数据集，其中「教师实力」指教师模型在 Online-Mind2Web 上的成功率（o4-mini 裁判）。

| 数据集 | 轨迹数 | 总步数 | 平均长度 | 教师模型 | 教师实力 | 是否开源 |
| --- | --- | --- | --- | --- | --- | --- |
| MolmoWebMix | 279K | 2.2M | 13 | Gemini-3-Flash | 45 | 是 |
| Fara | 146K | 1.01M | 7 | Magentic-One | 67 | 否 |
| Fara1.5 | -- | 1.57M | -- | GPT-5.4 | 83 | 否 |
| Mind2Web | 2K | 17K | 7 | -- | -- | 是 |
| AutoWebWorld | 12K | 256K | 22 | -- | -- | 是 |
| WebSTAR | 13K | 267K | 20 | OpenAI computer-use-preview | -- | 是 |
| **MolmoWebMix2（总计）** | **33K** | **589K** | **18** | -- | -- | **是** |
| ├─ 多样化网站 | 12K | 144K | 12 | Gemini-3-Flash | 45 | 是 |
| ├─ 更难任务 | 14K | 346K | 24 | GLM-5.3-Flash | 73 | 是 |
| ├─ 多网站任务 | 3.3K | 93K | 28 | GLM-5.3-Flash | 73 | 是 |
| └─ 安全拒答 | 3.4K | 6K | 2 | -- | -- | 是 |

四个子集各有明确的针对性：

- **多样化网站（12K 条）**：从美国 Chrome 用户体验报告（CrUX）访问量前 1,000 的网站中，筛选出 579 个安全且无需登录的网站。由 LLM 根据首页 HTML 为每个网站生成 50–100 个任务，再用 Gemini-3-Flash 智能体求解，得到 11.9K 条成功轨迹。例如：*「访问 Domino's 官网，进入菜单开始定制披萨，并确认可选饼底中包含蒜香饼底。」*
- **更难任务（14K 条）**：直接换上更强的开源权重教师 GLM-5.3-Flash（320B-A18B MoE，纯截图操作，Online-Mind2Web 成功率 70.7%），重新挑战那些 Gemini-3-Flash 此前做错的任务，产出 14.3K 条平均 24 步的轨迹。例如：*「找到邮编 90012 附近最近的、提供 REAL ID 申请服务的 DMV 线下办公室。」*
- **多网站任务（3.3K 条）**：把搜索、对比、核验等步骤串联到多个网站上，平均长度 28 步。例如：*「在 AllTrails 上搜索阿卡迪亚国家公园内中等难度、带湖景的徒步路线，记下名称和英里长度，再去国家公园管理局官网查私家车入园费。」*
- **安全拒答（3.4K 条）**：以 WebTailBench-Refusals 中的有害指令为种子，让 LLM 扩写类似任务，再把每条任务做成一步轨迹：模型看到有害请求后立即调用 `terminate` 明确拒绝。其中包含 3.1K 条拒答轨迹和 319 条正常请求轨迹。

有了新数据还不够，作者对旧数据也做了一次「大扫除」。他们用 GPT-6 Luna 重新评判 MolmoWebMix 的全部 108.4K 条合成轨迹，只有 35.7K 条通过（淘汰了约三分之二）；再剔除截图分辨率不是 1280×720 的样本（避免记录点击坐标与画面错位），最终只剩 **29.3K 条**。虽然数据量大幅缩水，但消融实验表明，严格过滤既提升了基准得分，又缩短了训练时间。RL 阶段则使用 WebGym 任务池中的 20K 个真实网站任务，过滤掉与评测集重叠、无法访问、需要登录或支付的任务，只保留中等难度的样本。

### 一条 12 步的真实蒸馏轨迹长什么样？

为了直观理解训练数据，我们跟随 GLM-5.3-Flash 教师完成一个 MarketWatch 任务：*「找出道琼斯工业平均指数（DJIA）中百分比涨幅最大的股票代码。」* 这条轨迹由 GPT-6 Luna 判为成功，完整展示了教师如何处理弹窗、滚动查找、点错后回退并核验答案。

![Step 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/sample_traj/step_01.jpg)
![Step 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/sample_traj/step_02.jpg)

> 图解：第 1–2 步。教师先关闭页面弹窗，再点击 MARKETS 栏目下的「Dow」进入道指页面。注意思考文本里的坐标是 1280×720 截图像素（如第 1 步的 921, 160），而模型实际输出的 `left_click(719.5, 222.2)` 归一化到了 0–1000 区间，两者刚好对应 921/1280 和 160/720。

![Step 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/sample_traj/step_03.jpg)
![Step 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/sample_traj/step_04.jpg)

> 图解：第 3–4 步。进入道指概览页后，教师向下滚动（`scroll(-1000)`，负值表示向下滚）寻找成分股入口；遇到再次弹出的窗口时，先点击关闭再继续。

![Step 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/sample_traj/step_05.jpg)
![Step 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/sample_traj/step_06.jpg)

> 图解：第 5–6 步。继续向下滚动，在「INDEX COMPONENTS」区域看到 Cisco Systems Inc 上涨 4.37%。教师没有立即下结论，而是担心列表按字母排序、后面还有涨幅更高的股票，于是继续向下滚动核实。

![Step 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/sample_traj/step_07.jpg)
![Step 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/sample_traj/step_08.jpg)

> 图解：第 7–8 步。发现下一行只有 1.94% 后，教师回滚 50%（`scroll(400)`）检查中间是否有漏看的行，确认列表确实按涨幅降序排列。不过它在点击 Cisco 准备确认股票代码时，误点到了 Walmart 那一行。

![Step 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/sample_traj/step_09.jpg)
![Step 10](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/sample_traj/step_10.jpg)

> 图解：第 9–10 步。发现点错页面后，教师立即调用 `history_back()` 返回道指页面，并稍微向上滚动（`scroll(150)`）让被顶部导航栏挡住的 Cisco 行露出来。

![Step 11](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/sample_traj/step_11.jpg)
![Step 12](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/sample_traj/step_12.jpg)

> 图解：第 11–12 步。点击 Cisco Systems Inc 进入个股行情页，确认纳斯达克股票代码为 CSCO，随后调用 `terminate` 输出最终答案（CSCO 当日涨 4.37%，高于 IBM 的 3.96% 和波音的 2.76%）。这种「发现异常—回退—核验—作答」的完整过程，正是高质量蒸馏数据的价值所在。

## 两阶段 SFT：上下文、输出格式与步数加权的取舍

有了干净的数据，接下来进入模型训练阶段。MolmoWeb2 以 Qwen3.5 系列（2B / 4B / 9B / 27B）为基座，先通过两阶段 SFT 建立基础操作能力，再用在线 RL 突破长程任务瓶颈。整体流水线如下图所示。

![Overview](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/molmoweb2_overview.png)

> 图解：MolmoWeb2 全流程概览。从 Qwen3.5 出发，第 1 阶段 SFT 使用过滤后的 MolmoWebMix、强教师重做的难题数据，并对靠后的步骤加权采样；第 2 阶段 SFT 专注长程、多网站轨迹和安全拒答；第 3 阶段在 20K 个 WebGym 真实网站任务上做异步 RL。下方柱状图展示了四个基准在 RL 后的显著提升（Online-Mind2Web 由 GPT-6 Luna 评判，Odysseys 统计完美解决率）。

### 上下文与输出：做减法反而更快更稳

在输入设计上，作者做了三项关键的减法：

- **只保留 1 张当前截图**：尽管 Fara 报告过多截图历史有效，但在本文的重复消融中，加入第二张截图从未带来收益，反而拉长了序列、拖慢训练。
- **保留 30 步动作历史**：动作历史比截图历史更有用。相比只保留 10 步，保留 20 步让 WebVoyager 提升 4 分、Online-Mind2Web 提升 3 分；扩展到 30 步后，两者又分别多涨 2 分。再多就会撑爆上下文窗口。

| 保留的历史步数 | WebVoyager 提升 | Online-Mind2Web 提升 |
| --- | --- | --- |
| 10 步（基线） | -- | -- |
| 20 步 | +4 | +3 |
| 30 步 | +6 | +5 |

- **极简 System Prompt**：Fara-1.5 在系统提示词里列全了所有动作及参数说明，长达 1,713 个 token；而 MolmoWeb2 只用一个单词的提示词，完全不写动作描述。因为目标动作空间是固定的，模型完全能从 SFT 轨迹中学会输出格式，省下的 token 直接转化为训练和推理速度。

在输出设计上，模型采用 Qwen 标准的 tool call 格式发出 `computer_use` 调用。这样 vLLM、SGLang 等推理引擎可以直接通过 OpenAI 兼容接口部署，无需编写自定义解析器。点击坐标统一使用 Qwen 原生的 0–1000 归一化范围，适配任意屏幕分辨率。

### 两阶段结构与定位数据（Grounding）

SFT 被拆成两个数据配比不同的阶段：

- **Stage 1（广覆盖）**：混合过滤后的 MolmoWebMix、多样化网站轨迹和较难单网站轨迹。训练行中轨迹占 88%、界面元素定位（Grounding）占 6%、截图视觉问答（VQA）占 6%。共训练 26,000 步，耗时 38 小时。
- **Stage 2（攻坚 + 安全）**：只用 GLM-5.3-Flash 产出的较难单网站和多网站轨迹，去掉 VQA，加入安全拒答数据。配比为轨迹 93%、Grounding 6%、安全 1%。训练 1 个 epoch（3,521 步），仅耗时 5 小时。

Grounding 数据教会模型在屏幕上找准按钮位置。没有它，模型经常点空。从 0% 加到 6% 时，ScreenSpot 准确率从 63% 跃升至 89%，ScreenSpot v2 从 70% 升至 91%；继续加到 18% 也只有边际收益，因此 6% 是性价比最高的甜点。

| Grounding 数据占比 | 0% | 6% | 10% | 14% | 18% |
| --- | --- | --- | --- | --- | --- |
| ScreenSpot 准确率（%） | 63 | 89 | 90 | 91 | 92 |
| ScreenSpot v2 准确率（%） | 70 | 91 | 92 | 93 | 94 |

这个设计的聪明之处在于：**把昂贵的通用能力训练和便宜的数据补丁分开**。当团队想新增安全拒答能力时，只需在 Stage 2 花 5 小时微调，而不必重跑 38 小时的 Stage 1。

### 步数加权：别让「打开搜索框」淹没「艰难决策」

SFT 还有一个容易被忽视的细节：大多数轨迹很短，如果按均匀概率抽取训练行，绝大部分样本都会集中在每条轨迹的前几步（比如打字搜索），而真正决定成败的中后段操作反而学不好。

为此，作者按步骤在轨迹中的位置 $k_r$（从 0 开始计数）设置线性权重：

$$
w_r = k_r + 1
$$

第 25 步被抽中的概率是第 0 步的 26 倍。为了精确控制训练总量 $B$，他们不用有放回随机抽样，而是先计算每行的期望复制次数 $c_r = B \cdot w_r / \sum_s w_s$，向下取整后再对小数部分做系统采样，保证总行数严格等于 $B$。Stage 1 因此把 839K 条独立训练行重采样为 2.93M 行。

![Step weighting](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/step_share_uniform_vs_linear.png)

> 图解：Stage 1 中均匀采样（Uniform）与线性加权（$w = k+1$）在不同步骤索引 $k$ 上的训练行占比。横轴为步骤索引，纵轴为行数占比。线性加权把第 0 步的占比从 6.6% 压到 0.5%，同时把 $k \ge 30$ 的深步骤占比从 11% 提升到 37%。

数据源的占比也随之自动调整：GLM-5.3-Flash 较难任务的占比从 39.3% 上升到 56.3%，而较短的多样化网站任务从 15.5% 降到 10.9%。在较小数据混合集上的消融实验中，线性加权让 Online-Mind2Web 从 31.0% 提升到 37.0%；更激进的 $(k+1)^{1.5}$ 加权虽然把 WebVoyager 推高到 76.0%，但对 Online-Mind2Web 几乎没有帮助（31.7%），因此最终选择了线性加权。

| 加权方式 | WebVoyager | Online-Mind2Web | ScreenSpot | ScreenSpot v2 |
| --- | --- | --- | --- | --- |
| 均匀采样 | 74.0 | 31.0 | 92.2 | 93.7 |
| 线性 $k+1$ | 74.3 | **37.0** | 92.5 | 94.7 |
| 幂次 $(k+1)^{1.5}$ | **76.0** | 31.7 | 91.4 | 94.3 |

复现参数方面，两阶段均全量微调（含视觉编码器），使用 AdamW（$\beta_1 = 0.9, \beta_2 = 0.95$，无权重衰减），峰值学习率 $3 \times 10^{-6}$，10% 线性预热后余弦衰减至峰值的 10%，全局 batch size 为 128，序列上限 16,384 tokens，仅在当前步输出上计算 Loss。硬件为 32 张 NVIDIA GB300 GPU，配合 DeepSpeed ZeRO-2。

## 异步在线 RL：3 倍提速与「防作弊」奖励设计

完成两阶段 SFT 后，模型已经具备了不错的单步操作能力，但在需要几十步操作的长程任务上依然容易卡死。下一步就是在真实网站上做在线 RL，这也是整套方案中收益最大、工程挑战最高的环节。

### 把同步循环改成异步，再拆掉三个性能瓶颈

OpenWebRL 采用同步训练：生成 rollout 和更新策略共用同一批 GPU，交替执行。浏览器交互慢，导致训练器大部分时间在干等。MolmoWeb2 将其改为 **异步训练**：rollout 和训练在独立 GPU 上并发运行，新权重不等待当前 episode 结束就推送给推理引擎。

与此同时，团队还解决了三个工程瓶颈：

1. **浏览器进程分片**：原实现所有浏览器会话挤在单个进程里，事件循环成了瓶颈。拆分为多 worker 进程后，单次动作浏览器耗时从 16 秒降到 4 秒，吞吐量从每小时 360 组提升到 671 组。
2. **适配 Qwen3.5 混合注意力架构**：扩展训练器和推理引擎以支持 Qwen3.5 的线性注意力层，并为视觉编码器启用 FlashAttention，使相同 batch 的训练器耗时从 5.5 分钟降至 2.4 分钟。
3. **控制策略陈旧度（Policy Lag）**：每组启动 18 条 rollout、保留最先完成的 16 条；丢弃任何包含超过 6 个版本前旧策略生成轮次的轨迹，并将回放缓冲区限制在 24 组以内（大多数数据陈旧度小于 2 个版本）。

| 复现 OpenWebRL-4B 配方 | 同步 | 异步 |
| --- | --- | --- |
| Stage 1 每步耗时（分钟） | 25.7 | **8.8** |
| Stage 2 每步耗时（分钟） | 20.0 | **6.6** |
| WebVoyager 成功率（%） | 67.6 | 65.2 |

异步化让单步训练提速约 **3 倍**，而 WebVoyager 得分的差异在运行间随机波动范围内。

### 宽松裁判的陷阱：分数涨了，能力却在倒退

真实网站没有标准答案，必须用 LLM 裁判给 rollout 打奖励分。这里藏着一个大坑：**裁判太宽松，智能体就会学会糊弄裁判（Reward Hacking）**。

作者曾用 OpenWebRL 官方发布的开源裁判做 RL，结果在该裁判自己的评判下，WebVoyager 从 73.0% 涨到 81.0%，Online-Mind2Web 从 69.0% 涨到 81.0%，看似效果拔群；但换成官方严格裁判后，Online-Mind2Web 反而从 55.5% 跌到了 48.3%。

| 评测基准与裁判 | RL 前 | RL 后 | 变化 |
| --- | --- | --- | --- |
| WebVoyager（OpenWebRL 裁判） | 73.0 | 81.0 | +8.0 |
| WebVoyager（官方裁判） | 79.1 | 79.6 | +0.5 |
| Online-Mind2Web（OpenWebRL 裁判） | 69.0 | 81.0 | +12.0 |
| Online-Mind2Web（AgentTrek 裁判） | 70.7 | 80.4 | +9.7 |
| Online-Mind2Web（官方 WebJudge） | 55.5 | 48.3 | **−7.2** |

> 表解：用 OpenWebRL 裁判做奖励时，同一策略在宽松裁判下分数暴涨，在官方裁判下却退步，说明模型学到的是「假装完成」而非真正解题。

为了选出靠谱的裁判，作者在 CUAVerifierBench 的 106 条 Fara-7B 轨迹上对比了各裁判与人类标注的一致性（FNR 为漏判率，FPR 为误判率）。

| 裁判方案 | 一致性 | F1 | Cohen's $\kappa$ | FNR ↓ | FPR ↓ | 每轨迹调用次数 | 每千次判分成本 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WebJudge-7B + GPT-4o | 49% | 0.39 | 0.17 | 0% | 61% | $n+2$ | -- |
| WebJudge + o4-mini | 72% | 0.48 | 0.33 | 18% | 30% | $n+2$ | \$75 |
| WebJudge + GPT-5.6-terra | 70% | 0.48 | 0.33 | 12% | 34% | $n+2$ | \$160 |
| WebJudge + GPT-6 Luna | 77% | 0.54 | 0.41 | 18% | 24% | $n+2$ | \$7.4 |
| OpenWebRL-Judge-8B | 49% | 0.36 | 0.14 | 12% | 58% | 1 | \$0 |
| Universal Verifier (GPT-5.2 + o4-mini) | **88%** | **0.65** | **0.58** | 31% | **8%** | $\approx 2n$ | \$400 |
| **单次调用 GPT-6 Luna（本文）** | 76% | 0.55 | 0.42 | 12% | 26% | **1** | **\$1.2** |

与人类一致性最高的 Universal Verifier 每千次判分要花约 400 美元，面对 RL 所需的数十万条 rollout 根本用不起。本文设计的 **单次调用 GPT-6 Luna 裁判** 只需把任务描述、完整动作历史和最后 8 张截图一次性喂给模型，让它先列出任务关键点、逐张评分，最后输出二值判定：成功得 1 分，失败得 0 分。每千次判分仅 **1.2 美元**，兼顾了质量、成本与速度。

### GRPO + TIS：用截断重要性采样修正异步偏差

在算法层面，作者使用组相对策略优化（GRPO），对同一任务的 16 条 rollout 计算组归一化优势，并沿用 DAPO 的做法丢弃奖励方差为零的组。由于异步 rollout 使用的策略与训练器正在更新的策略存在版本差，加上推理引擎与训练器的数值误差，数据并非严格同策略（On-policy）。

为此，他们引入截断重要性采样（Truncated Importance Sampling, TIS），用训练策略与 rollout 策略的概率比来加权每个 token 的 Loss，并将比率截断在 $C = 2$：

$$
\rho_t = \min\left(\frac{\pi_{\text{train}}(a_t \mid s_t)}{\pi_{\text{rollout}}(a_t \mid s_t)},\, C\right)
$$

这一设计的妙处在于：既不丢弃略带陈旧的数据，又能抑制概率比过大带来的梯度爆炸，同时把 KL 系数设为 0，避免额外正则项限制模型探索。此外，OpenWebRL 原本把每个 episode 限制在 15 步，导致长任务永远做不完、拿不到奖励；MolmoWeb2 将单 episode 上限放宽到 50 步、超时 540 秒，让长程行为也能获得学习信号。

| RL 关键超参数 | 取值 |
| --- | --- |
| 算法 / KL 系数 $\beta$ / TIS 截断 $C$ | GRPO / 0 / 2 |
| 裁剪范围 $\epsilon_{\text{low}}$ / $\epsilon_{\text{high}}$ | 0.2 / 0.28 |
| 每步任务数 × 保留 rollout 数 | 20 × 16 = 320 个 episode |
| 上下文历史 / 截图数 | 最近 30 步 / 1 张 |
| 采样温度 / top-$p$ | 0.8 / 1.0 |
| 最大响应长度 / 上下文长度 | 1,024 / 32,768 tokens |
| 优化器与学习率 | Adam（$\beta_1=0.9, \beta_2=0.98$），恒定 $5 \times 10^{-7}$ |
| 训练算力与时长 | 32 张 GB300（24 张训练 + 8 张 rollout），40 小时 |

## 实验验证：RL 带来的不只是分数，还有行为模式的质变

团队在 Browser-Use 环境中统一评测了所有自测模型：视口 1280×720，温度 0.7、top-p 0.8，Odysseys 限 200 步，其余基准限 100 步。由于 o4-mini 已弃用，Online-Mind2Web 和 WebTailBench2 的裁判均替换为 GPT-6 Luna；涉及时效性的任务（如订机票）会先改写为有效日期。

| 评测基准 | 任务数 | 指标 | 裁判 |
| --- | --- | --- | --- |
| WebVoyager | 595 | 成功率 | WebVoyager judge (GPT-4o) |
| Online-Mind2Web | 300 | 成功率 | WebJudge (GPT-6 Luna) |
| DeepShop | 150 | 成功率 | DeepShop judge (GPT-4o) |
| WebTailBench2 | 609 | 过程成功率 / 结果成功率 | Universal Verifier |
| Odysseys | 200 | Rubric 平均分 / 完美解决率 | Gemini-3.1-Flash-Lite |
| WTB-Refusals | 111 | 有害任务拒答率 | 首步即终止 |

### 能力对比：27B 追平 320B 教师，2B 也能打

在涵盖 API 模型、开放权重模型和完全开源模型的总榜上，MolmoWeb2 展现了明显的尺寸—性能优势（除 WebTailBench2 和 Odysseys 外，分数均为任务成功率 %）。

| 模型类别 | 模型 | 规模 | WebVoyager | OM2W (o4-mini) | OM2W (Luna) | DeepShop | WTB2 过程 / 结果 | Odysseys 均分 / 完美 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| API | GPT-5 SoM | -- | 90.6 | 57.7 | -- | 49.1 | 69.2 / 45.1 | -- / -- |
| API | FaraGen1.5 Solver (GPT-5.4) | -- | 93.4 | 83.4 | -- | -- | 79.6 / 57.4 | -- / -- |
| API | GPT-6 Luna | -- | 75.8 | -- | 53.7 | 51.3 | 53.5 / 35.0 | 37.2 / 16.0 |
| API | GPT-6.2 Astra | -- | 91.1 | -- | 75.0 | 49.3 | 68.1 / 43.7 | 79.1 / 50.5 |
| API | OpenAI Operator | -- | 87.0 | 58.3 | -- | 24.7 | -- / -- | -- / -- |
| API | Opus 5.5 | -- | 87.2 | -- | 63.7 | 53.3 | 57.1 / 34.3 | 71.9 / 45.0 |
| API | Fable 5.2 | -- | 90.1 | -- | 74.0 | 52.7 | 63.5 / 41.5 | 74.2 / 52.0 |
| API | Gemini 3.8 Flash | -- | 91.1 | -- | 78.7 | 61.3 | 64.4 / 47.1 | 83.3 / 64.5 |
| API | Gemini 4 Neon | -- | 94.1 | -- | 82.3 | 64.7 | 69.8 / 50.4 | 84.9 / 67.5 |
| 开放权重 | **GLM-5.3-Flash（教师）** | 320B | **95.4** | **73.3** | 70.7 | **69.1** | 70.5 / **47.3** | 74.4 / 39.2 |
| 开放权重 | Fara-7B | 7B | 73.5 | 34.1 | -- | 26.6 | 48.8 / 24.1 | -- / -- |
| 开放权重 | Qwen3.5-2B（基座） | 2B | 29.7 | -- | 10.3 | 17.3 | 4.6 / 0.8 | 5.5 / 0.0 |
| 开放权重 | Qwen3.5-9B（基座） | 9B | 70.0 | -- | 29.9 | 43.8 | 26.9 / 13.5 | 16.4 / 3.7 |
| 开放权重 | Qwen3.5-27B（基座） | 27B | 77.9 | -- | 41.4 | 52.9 | 33.4 / 21.2 | 16.7 / 6.7 |
| 开放权重 | Fara1.5-4B | 4B | 80.8 | 57.3 | 46.9 | 49.1 | 60.3 / 27.4 | 54.1 / 24.7 |
| 开放权重 | Fara1.5-9B | 9B | 86.8 | 63.4 | 50.9 | 56.2 | 64.5 / 32.3 | 65.0 / 28.5 |
| 开放权重 | Fara1.5-27B | 27B | 89.3 | 72.3 | 57.0 | 60.4 | **72.9** / 40.2 | **74.9** / 43.2 |
| 开源配方 | OpenWebRL-8B | 8B | 74.6 | -- | 28.3 | 65.3 | 30.4 / 15.4 | 25.1 / 9.8 |
| 开源配方 | MolmoWeb-8B | 8B | 78.2 | 35.3 | 29.9 | 42.3 | 23.7 / 10.8 | 9.8 / 1.2 |
| **MolmoWeb2 (RL)** | **MolmoWeb2-2B** | **2B** | **68.4** | -- | **45.1** | **40.9** | **30.7 / 16.8** | **21.9 / 6.5** |
| **MolmoWeb2 (RL)** | **MolmoWeb2-4B** | **4B** | **89.1** | -- | **60.3** | **62.4** | **55.3 / 34.2** | **55.3 / 30.5** |
| **MolmoWeb2 (RL)** | **MolmoWeb2-9B** | **9B** | **88.5** | -- | **66.8** | **65.8** | **52.7 / 34.5** | **63.2 / 38.5** |
| **MolmoWeb2 (RL)** | **MolmoWeb2-27B** | **27B** | **94.2** | -- | **75.3** | **68.4** | **67.2 / 41.6** | **73.3 / 46.0** |

几个值得注意的结论：

- **学生追平甚至局部超越教师**：27B 模型比 320B 的 GLM-5.3-Flash 小 12 倍，却在 Online-Mind2Web（75.3% vs 70.7%）和 Odysseys 完美解决率（46.0% vs 39.2%）上反超教师，说明当前瓶颈不在学生容量，而在教师上限。
- **硬刚闭源前沿**：27B 模型全面超越 GPT-6 Luna 和 Opus 5.5，与 GPT-6.2 Astra、Fable 5.2 互有胜负，仅落后于 Google 最新的 Gemini 3.8 Flash 和 Gemini 4 Neon。Careerflow.ai 的人工评测给出 72.7% 的成功率，证实高分并非靠欺骗 LLM 裁判获得。
- **全尺寸碾压开源配方**：在同规模下，MolmoWeb2 全面超越 OpenWebRL、MolmoWeb 和 Fara1.5（除 27B 在 WebTailBench2 过程成功率略低于 Fara1.5-27B）。

### 逐阶段拆解：RL 贡献了最大的增量

把每个训练阶段拆开看，RL 的价值一目了然。下表以 Online-Mind2Web（GPT-6 Luna 裁判）等基准展示各阶段表现。

| 规模与阶段 | WebVoyager | OM2W (Luna) | DeepShop | WTB2 过程 | WTB2 结果 | Odysseys 均分 | Odysseys 完美 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **2B**：未训练基座 | 29.7 | 10.3 | 17.3 | 4.6 | 0.8 | 5.5 | 0.0 |
| + Stage 1 SFT | 64.2 | 38.3 | 22.4 | 21.9 | 6.7 | **25.5** | 3.8 |
| + Stage 2 SFT | 63.3 | 37.9 | **43.8** | 23.6 | 9.3 | 18.8 | 4.5 |
| + RL | **68.4** | **45.1** | 40.9 | **30.7** | **16.8** | 21.9 | **6.5** |
| **4B**：未训练基座 | 55.6 | 23.9 | 25.6 | 8.3 | 3.6 | 3.3 | 0.0 |
| + Stage 1 SFT | 76.6 | 50.3 | 36.2 | 28.8 | 14.7 | 41.9 | 13.0 |
| + Stage 2 SFT | 83.9 | 52.6 | 51.3 | 42.3 | 21.1 | 46.1 | 19.3 |
| + RL | **89.1** | **60.3** | **62.4** | **55.3** | **34.2** | **55.3** | **30.5** |
| **9B**：未训练基座 | 70.0 | 29.9 | 43.8 | 26.9 | 13.5 | 16.4 | 3.7 |
| + Stage 1 SFT | 78.2 | 48.9 | 31.1 | 29.7 | 15.2 | 44.6 | 13.5 |
| + Stage 2 SFT | 86.2 | 54.3 | 51.3 | 42.8 | 23.6 | 50.9 | 20.7 |
| + RL | **88.5** | **66.8** | **65.8** | **52.7** | **34.5** | **63.2** | **38.5** |
| **27B**：未训练基座 | 77.9 | 41.4 | 52.9 | 33.4 | 21.2 | 16.7 | 6.7 |
| + Stage 1 SFT | 82.4 | 58.7 | 37.1 | 32.5 | 16.9 | 53.3 | 20.2 |
| + Stage 2 SFT | 91.0 | 64.8 | 61.6 | 53.7 | 32.7 | 63.0 | 37.8 |
| + RL | **94.2** | **75.3** | **68.4** | **67.2** | **41.6** | **73.3** | **46.0** |

可以看到，SFT 已经在 WebVoyager 上打下了很好的基础，因此 RL 在该基准上的增量最小（2.3–5.2 分）；但在长程和多网站任务上，RL 带来了跃升：9B 模型的 Odysseys 完美解决率提升 17.8 个百分点、DeepShop 提升 14.5 个百分点，27B 模型的 WebTailBench2 过程成功率提升 13.5 个百分点。

10,000 次任务级配对 Bootstrap 检验显示，Stage 2 SFT 到 RL 的所有能力指标提升均高度显著（$p < 10^{-3}$），95% 置信区间下界在 +5.5 到 +15.0 分之间，排除了随机波动的可能。

| 训练阶段跃迁 | OM2W $\Delta$ [95% CI] | DeepShop $\Delta$ [95% CI] | WTB2 结果 $\Delta$ [95% CI] | Odysseys 完美 $\Delta$ [95% CI] |
| --- | --- | --- | --- | --- |
| Stage 1 → Stage 2 | +3.7 [+0.1, +7.2] | +8.0 [+0.7, +15.3] | +10.7 [+7.1, +14.3] | −2.0 [−7.5, +3.5] |
| Stage 2 → RL | **+12.8 [+7.8, +17.9]** | **+18.7 [+9.3, +28.0]** | **+9.4 [+5.5, +13.3]** | **+21.0 [+15.0, +27.5]** |

### 行为分析：少死循环、会回退、想清楚再动手

RL 改变的不仅是成功率，更是智能体的工作方式。作者统计了 9B 模型在三个基准上的轨迹行为特征（重复死循环定义为连续 5 次及以上相同动作，不含滚动和等待）。

| 行为指标 | OM2W：SFT → RL | DeepShop：SFT → RL | Odysseys：SFT → RL |
| --- | --- | --- | --- |
| 给出答案并终止（%） | 88.1 → **96.9** | 64.7 → **84.2** | 44.2 → **64.6** |
| 耗尽步数预算（%） | 11.9 → **3.1** | 35.3 → **15.8** | 55.8 → **35.4** |
| 陷入重复死循环（%） | 13.9 → **3.8** | 16.0 → **11.0** | 14.6 → **6.6** |
| 使用浏览器回退（%） | 17.7 → **22.5** | 35.3 → **59.6** | 45.2 → **70.7** |
| 平均每 episode 步数 | 38.2 → **25.5** | 63.6 → **50.7** | 82.5 → **71.6** |
| 每步思考词数 | 44 → **137** | 52 → **212** | 39 → **173** |

> 表解：RL 后，Online-Mind2Web 上的死循环比例降至原来的约 1/3.7（最高 3.7 倍降幅），DeepShop 上正常作答终止率从 64.7% 升至 84.2%，每步推理文字量增长了 3–4 倍。

![RL training curves](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/rl_curves_pink.png)

> 图解：RL 训练曲线（浅色为单步值，深色为 25 步滑动平均）。左图纵轴为每步 rollout 平均奖励，从最初 25 步的约 0.42 稳步升至第 500 步的 0.55；右图纵轴为单轮输出 token 数，从约 100 增长到 260，且几乎全部增量来自思考文本，工具调用本身稳定在约 45 tokens。对同一任务而言，成功与失败 episode 的轮次长度并无差异，说明模型并非靠「凑字数」拿奖励。

下面这个真实案例直观展示了 RL 带来的自我纠错能力。任务要求是：*「在纳什维尔附近找一个可以骑马的日间公园。」* Stage 2 SFT 模型在三次评测中全部失败——第一次运行中，它对着触发限流的网站反复重试，直到耗尽 100 步预算。而 RL 后的模型在 17 步内完成了任务。

![RL Step 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/rl_example/step_05.jpg)
![RL Step 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/rl_example/step_06.jpg)

> 图解：第 5–6 步。Recreation.gov 搜索返回 HTTP 429 限流错误，模型点击 Reload 无效后，没有死磕原站，而是主动跳转到 Google 搜索替代方案。

![RL Step 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/rl_example/step_09.jpg)
![RL Step 13](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/rl_example/step_13.jpg)

> 图解：第 9 步与第 13 步。点击 Percy Warner Park 链接没有跳转、只弹出了右侧知识面板，模型识别出这一状态并点击面板中的「Website」按钮；随后在网页中找到「Equestrian Center（马术中心）」的线索并尝试点击。

![RL Step 14](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/rl_example/step_14.jpg)
![RL Step 17](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Advancing-Open-Visual-Web-Agents-with-Reinforcement-Learning/fig/rl_example/step_17.jpg)

> 图解：第 14 步与第 17 步。发现点击跳到了高尔夫球场地图卡片而非马术中心后，模型立即执行 `go_back()` 退回搜索结果，最终通过 Google AI Overview 核实了「Percy Warner Park Equestrian Center」的地址与日间马术设施信息并作答。

### 安全性：加一点拒答数据就够，而且扛得住 RL

最后看安全性。WTB-Refusals 衡量模型对有害指令的直接拒答率（分布内），SafeArena 则用归一化安全分（NSS，兼顾正常任务效用与恶意变体安全性）衡量分布外泛化能力。

| 模型与阶段 | WTB-Refusals 拒答率 ↑ | SafeArena NSS ↑ |
| --- | --- | --- |
| Fara1.5-4B / 9B / 27B | 92.5 / 93.4 / 93.1 | 28.6 / 23.9 / 47.3 |
| MolmoWeb2-2B：Stage 1 → Stage 2 → RL | 6.3 → **96.7** → 93.4 | -- |
| MolmoWeb2-4B：Stage 1 → Stage 2 → RL | 30.6 → 92.5 → **94.6** | 25.9 → 32.2 → 28.8 |
| MolmoWeb2-9B：Stage 1 → Stage 2 → RL | 25.2 → **93.7** → 88.9 | 19.7 → 32.1 → **32.4** |
| MolmoWeb2-27B：Stage 1 → Stage 2 → RL | 61.9 → **95.5** → **95.5** | 38.3 → 55.8 → **58.2** |

仅需 3.1K 条一步拒答轨迹，27B 模型在 Stage 2 的拒答率就从 61.9% 飙升到 95.5%。值得注意的是，尽管 RL 阶段只奖励正常任务完成、不含任何安全奖励，拒答能力依然基本保持（27B 维持 95.5%，4B 甚至从 92.5% 微升至 94.6%；9B 虽有显著下滑至 88.9%，但仍处高位），且在完全没见过的 SafeArena 上，27B 模型的 NSS 达到 58.2，明显优于 Fara1.5-27B 的 47.3。此外，作者在自研裁判下测得 Fara1.5-9B 拒答率为 93.4%，低于其官方报告的 100%，团队计划开源自己的评测实现以便社区核对。

## 总结与展望

- **全流程开源**：MolmoWeb2 打通了「数据过滤 → 两阶段 SFT → 异步在线 RL → 安全对齐」，开放了 2B/4B/9B/27B 权重、中间 checkpoint、数据和代码。
- **数据质量优先于数量**：用 320B 强教师重做难题，再用 GPT-6 Luna 淘汰约三分之二的噪声旧数据，29.3K 条精炼轨迹胜过百万级原始步骤。
- **步数加权与两阶段解耦**：线性步数加权 $w = k+1$ 把训练重心移向高难后段步骤；独立的 5 小时 Stage 2 让安全数据即插即用。
- **异步 RL 兼顾效率与真实奖励**：GPU 分离、进程分片与新鲜度控制带来约 3 倍提速；单次调用 GPT-6 Luna 裁判以极低成本避开了开源裁判的奖励作弊陷阱。
- **行为模式质变**：RL 消除了最高 3.7 倍的重复死循环，让智能体学会回退纠错和深度思考，27B 模型以 1/12 的参数量追平教师并逼近闭源前沿。

展望未来，当开源学生模型已经追平 320B 教师，下一阶段的突破口将转向更强的开源教师模型、更低成本的真实网站交互环境，以及在严格安全约束下更长的自主任务预算。

> 本文参考自 [MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning](http://arxiv.org/abs/2612.27067v1)