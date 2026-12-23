# Population Serving：让模型用推理算力持续学习

一个线上模型一天可以回答十亿个问题，但一天结束后，它的参数可能与开始时完全相同。用户的提问、模型答对或答错的结果，可以被收集起来训练下一代模型，却已经消耗的推理算力通常不会直接改进当前模型。

Akshat Gupta、Marquita Ellis、Gopala Anumanchipalli 和 Leshem Choshen 提出的 **Population Serving（种群服务）**，试图补上这段被浪费的计算：不再向所有用户提供完全相同的一套权重，而是同时服务同一源模型的多个微小扰动版本，根据它们各自处理的真实请求打分，再周期性合并为一个新模型。作者报告，这种无需反向传播的做法能够在单轮任务、多轮智能体任务和 78 项任务混合的场景中持续学习；它还能容忍大量评判错误，并借助锚定权重衰减控制遗忘。

## 把线上推理变成训练环境

种群服务只改变模型的服务方式，基本流程分为三步：

1. **服务一组扰动模型。** 从共同的源模型 $\theta_t$ 出发，向权重加入少量高斯噪声，得到 $N$ 个扰动版本。第 $i$ 个版本为 $\theta_{t,i}=\theta_t+\sigma\epsilon_{t,i}$，其中 $\epsilon_{t,i}\sim\mathcal{N}(0,I)$。
2. **在各自收到的流量上评分。** 每个扰动模型只回答分配给自己的请求，将回答获得的奖励聚合成一个适应度分数。
3. **合并后重新服务。** 按扰动模型在种群内经过 z-score 标准化的奖励，对扰动噪声做奖励加权组合，得到新的源模型 $\theta_{t+1}$。新模型可以接受可靠性和安全检查，再从中抽取下一批扰动版本。

![种群服务流程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/population_serving_bots.svg)

> 图解：左侧是当前服务方式，所有用户共享同一模型，服务计算不会被复用于学习；右侧是种群服务，从共同源模型生成 $N$ 个扰动版本，各自服务用户并积累评分，随后合并成下一服务窗口的新源模型。

这套方法属于进化策略（Evolution Strategies，ES），核心是用前向传播的结果估计参数该往哪个方向移动。每个扰动相当于一次探索，表现更好的方向在合并时获得更大权重。它不需要保存反向传播所需的激活，也不需要计算梯度，因此可以利用模型本来就要执行的推理前向计算。

这也是作者没有直接在部署阶段接入常规训练栈的原因。反向传播会增加推理开销，而在算力已经紧张的情况下，持续学习若以显著抬高每次请求的成本为代价，就很难落地。作者将种群服务定位为预训练和后训练之后的“后后训练”阶段，而非前两者的替代品。

## 每个请求只回答一次，还能学习吗

此前的 ES 微调实验通常有三个便利条件：所有扰动版本在同一批数据上评估、采用贪心解码、由完全正确的验证器打分。真实部署恰好相反：不同模型版本接到不同请求，回答通常通过采样生成，奖励模型、用户反馈和自动测试也都可能出错。

作者先隔离评判器误差，用完美评估器研究数据与解码方式的影响。他们把数据分成三种制度：

- **Fixed（固定）**：每轮所有扰动版本使用同一批问题，而且跨轮重复使用，对应以往 ES 实验。
- **Fresh（新鲜）**：每轮换一批新问题，但同一批仍发送给所有扰动版本。
- **Heterogeneous（异构）**：每个问题只交给一个扰动版本，不跨版本共享，也不跨轮重复。

前两种制度若照搬到线上，意味着一个用户请求要被回答 $N$ 次；固定制度还要求重复旧问题。只有异构制度符合“一次请求、一次回答”的部署约束。在这一制度上再加入采样解码，就是实验中的 **Deployment** 条件。

![三种 ES 数据制度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/fig_regimes_bots.svg)

> 图解：Fixed 在每轮复用相同问题，Fresh 每轮更换问题但仍由全部扰动版本共享，Heterogeneous 则把每个新问题只分配给一个扰动版本。对 $N$ 个扰动和 $T$ 轮迭代，前两者分别需要 $N\times T$ 倍和 $N$ 倍于单请求的回答次数，最后一种才符合部署时只回答一次的要求。

异构数据会带来两种“运气”：某个扰动版本可能恰好分到更容易或更难的问题，也可能因为采样恰好得到更好或更差的回答。作者的一阶推导把更新拆成平均梯度信号，以及数据运气、采样运气和不同批次局部梯度差异造成的扰动项。

这些额外项不会自动形成固定的参数方向：各批数据独立分配，采样偏差在条件下均值为零，扰动也在每轮重新抽取。不过，有限种群中它们可能与随机扰动方向偶然相关；奖励标准化本身也会受到数据和采样波动影响，从而稀释有效信号。因此，理论分析只能说明学习信号仍在，最终仍要实验回答它是否足够强。

### 从算术题到多轮数独

为避免数据重复，作者使用可扩展到数百万样本的合成任务。**Countdown** 给定若干数字和目标值，要求用加、减、乘、除组合出目标；**Agentic Sudoku** 则要求模型与环境多轮交互，每轮填写一个数字，只有完整数独合法且保留全部给定数字时才获得二元奖励 1。前者测试单轮生成，后者测试长程智能体行为。

实验沿用 Qiu 等人的设置：每次更新生成 30 个权重扰动，每个扰动在 200 道题上评分，主要改变数据流的组织方式。结果中，所有模型在所有数据制度下都学到了东西，包括异构数据加采样解码的部署条件。

![Countdown 在四种数据制度下的学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/countdown_llama31_8b.svg)

![Agentic Sudoku 在四种数据制度下的学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/sudoku_q35_9b.svg)

> 图解：两组曲线分别展示 Countdown 和 Agentic Sudoku 的留出集得分。Fixed 复用同批数据，Fresh 使用全体共享的新批数据，Hetero 为每个扰动分配独立数据，Deployment 在异构数据上再加入采样解码。

以 Llama-3.1 的 Countdown 为例，部署条件下的得分从 0.10 提升到 0.58，测试使用的是训练中从未见过的 2,000 道留出题。给不同扰动分配不同数据通常只造成很小损失；对多数模型而言，数据与采样运气只令最终分数变化几个点，小于学习带来的提升。多轮数独也呈现相同趋势。

其余模型的结果进一步说明了这一结论的适用范围。Countdown 的四组实验均为 300 轮、每轮 30 个扰动、每个扰动 200 题，图右数字为最终留出得分。

![Qwen2.5-7B 的 Countdown 学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/countdown_qwen25_7b.svg)

![Gemma-3-4B 的 Countdown 学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/countdown_gemma3_4b.svg)

![OLMo-2-7B 的 Countdown 学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/countdown_olmo2_7b.svg)

> 图解：独立数据相对共享数据的代价在各模型上普遍较小，OLMo-2 的 Hetero 甚至是四种制度中表现最好的一种；采样解码对 OLMo-2 的 Countdown 影响最大。

另一款数独模型的实验使用 500 轮更新，在 1,000 道留出题上计算完整解题率。模型需要填满 $9\times9$ 棋盘中的 15 个空格。

![Qwen3.5-4B 的 Agentic Sudoku 学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/sudoku_q35_4b.svg)

> 图解：异构数据并未阻止多轮任务学习；两款数独模型上，加入采样解码大约带来 5 个点的分数损失。

这里还有一个与强化学习方法的实际区别：GRPO 需要针对同一提示并行生成一组回答，因此无法在“一条请求只有一次 rollout”的条件下直接工作。ES 则能在组大小为 1 时学习，因为奖励是在不同权重扰动所收到的不同请求之间比较，而不依赖同一提示的并行回答组。

## 78 项任务混在同一股流量里

Countdown 和数独干净、可验证，却不像真实请求那样混杂。作者进一步从 BIG-Bench 构建了一个大规模多任务环境：同一个模型同时训练 78 项任务，覆盖逻辑、算术、代码、多语言问答和社会推理等十个类别。

训练池共有 396,338 个样本，任务分布刻意保留不均衡：最小任务只有 205 个训练样本，最大任务有 43,735 个。70 项任务用精确匹配评分，答案非对即错；另外 8 项开放式生成任务使用 chrF，根据输出与参考答案的接近程度给予部分分数。每个扰动的奖励只是其 200 个样本得分之和，不做逐任务加权，因此任务出现的频率自然决定它对目标的影响。

![OLMo-2-7B 在 78 项 BIG-Bench 任务上的学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/bigbench_olmo2_7b.svg)

> 图解：OLMo-2-7B-Instruct 同时在 78 项任务上训练。Hetero 使用异构数据和贪心解码，Deployment 使用异构数据和采样解码，两种条件下都能学习。

三款模型在 500 轮更新中的完整结果如下。留出集由相同 78 项任务的 7,261 个样本组成，评估采用贪心解码，指标按任务取精确匹配或 chrF 后求平均。Llama-3.1 的步长为 $2\times10^{-4}$，另外两款模型为 $5\times10^{-4}$，图右数字取每次运行最后六次评估的均值。

![Qwen2.5-7B 的 BIG-Bench 学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/bigbench_qwen25_7b.svg)

![Llama-3.1-8B 的 BIG-Bench 学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/bigbench_llama31_8b.svg)

下表列出 Deployment 条件按任务类别拆解后的增益。提升不是只集中在一两类任务：Llama-3.1 和 Qwen2.5 的十个类别全部提高，OLMo-2 有九个类别提高，只有阅读类下降 1.4 点。

| 类别 | 任务数 | Qwen2.5-7B | Llama-3.1-8B | OLMo-2-7B |
| --- | ---: | ---: | ---: | ---: |
| 逻辑 | 18 | +0.9 | +3.8 | +5.3 |
| 社会推理 | 11 | +1.4 | +2.1 | +5.6 |
| 多语言 | 11 | +0.6 | +5.5 | +1.0 |
| 语言学 | 9 | +5.5 | +9.6 | +7.9 |
| 数学 | 8 | +7.0 | +6.1 | +5.1 |
| 常识 | 6 | +2.7 | +5.5 | +10.0 |
| 代码 | 6 | +2.1 | +11.9 | +4.9 |
| 事实知识 | 4 | +5.4 | +5.0 | +25.6 |
| 其他 | 3 | +4.4 | +4.5 | +20.1 |
| 阅读 | 2 | +0.5 | +18.6 | −1.4 |
| 全部 | 78 | +2.7 | +5.9 | +6.9 |
| 起始 → 结束 |  | 0.505 → 0.532 | 0.446 → 0.505 | 0.316 → 0.385 |

这个实验没有解决真实流量中的所有问题，但它排除了一个较直接的疑虑：ES 的有效信号并未因为任务混合、样本数量悬殊和评分指标不同而消失。

## 评判器出错后，学习会怎样

部署中的奖励可能来自奖励模型、大模型裁判、单元测试或用户反馈，任何一种都可能误判。作者在 Qwen2.5-7B-Instruct 的 Countdown 任务和异构数据流上，模拟了三类错误。

Countdown 的原始奖励有三档：无法解析为 0，格式正确但答案错误为 0.1，答案正确为 1.1。三种故障裁判分别是：

- **随机错误裁判**：以概率 $p$ 判错，并从另外两档奖励中随机替换。由于三档随机替换，$p=2/3$ 才对应完全随机的信号。
- **奖励偏置裁判**：以概率 $p$ 一律返回 0，相当于一个过分吝啬的奖励模型。
- **输入偏置裁判**：对目标值位于 60–80 的所有问题形成固定盲区，持续交换答对与答错的奖励。这部分约占全部问题的五分之一。

![随机错误和奖励偏置裁判下的最终得分](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/judge_error_rate.svg)

![输入偏置裁判对不同目标区间的影响](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/judge_region.svg)

> 图解：左组结果比较不同错误率 $p$ 下训练 500 轮后的开发集得分，虚线表示未训练模型；右组分别展示输入偏置裁判在受污染目标 60–80 和其他目标上的表现。

结果显示，只要奖励仍保留方向基本正确的学习信号，ES 可以容忍相当多的错误。随机错误率达到 $p=0.5$，也就是一半判定被改错时，模型仍从 0.36 提升到 0.58；完美裁判下最终得分为 0.665，因此保留了 72% 的提升幅度。奖励偏置更容易承受：即使 80% 的奖励被清零，模型仍达到 0.60，保留完美裁判下 80% 的增益。

输入偏置揭示了另一种风险。裁判只在约五分之一的问题上出错，受影响目标上的得分下降 0.058，其他目标却也下降 0.065。参数由所有样本共同更新，局部评判错误因此可能扩散为整体性能损失，而不能只看被污染切片的得分。

各裁判的完整学习曲线如下，它们展示了上述最终分数如何随训练形成。

![随机错误与奖励偏置裁判的完整学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/judge_error_rate_curves.svg)

![输入偏置裁判在不同目标区间上的完整学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/judge_region_curves.svg)

> 图解：左组展开不同错误率的随机错误和奖励偏置实验；右组用实线表示受污染目标 60–80，用虚线表示其他目标。

更重要的是，错误裁判被发现并修复后，损失能否恢复。作者先用错误裁判训练 150 轮，再切换到正确裁判，**不回滚到旧检查点**。最严重的情况是 80% 随机错误：裁判已倾向于奖励错误答案，模型得分从 0.36 降到 0.14。修复后再训练 150 轮，得分回升至 0.58，接近始终使用正确裁判的 0.65；若继续沿用故障裁判，最终只剩 0.05。

另外两组较温和的故障也能恢复。50% 随机错误修复后最终达到 0.60，与干净运行相差约 0.04；80% 奖励清零修复后达到 0.62，相差约 0.02。

![80% 随机错误裁判修复后的恢复曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/judge_fix_random80.svg)

![50% 随机错误裁判修复后的恢复曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/judge_fix_random50.svg)

![80% 奖励清零裁判修复后的恢复曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/judge_fix_valuebiased80.svg)

> 图解：实线表示第 150 轮修复裁判，虚线表示继续使用噪声裁判，灰线表示始终使用干净裁判；第三张图的虚线是相同裁判设置的一次独立运行。

这组结果支持的结论不是“验证器不重要”，而是持续学习系统不必等到验证器完美才启动；平均方向正确的信号仍能推动学习，而及时修复裁判可以挽回大部分损失。输入偏置造成的跨区间影响也说明，审计不能只检查全局平均分。

## 学到的任务变强，旧能力却可能退化

持续学习只有在新能力提升不以大面积遗忘为代价时才有价值。作者把每个训练后的模型放到固定通用基准上：GSM8K 测数学文字题，MMLU 的 2,000 题子集测广泛知识，IFEval 测指令遵循，再与初始模型比较。

遗忘几乎普遍存在。27 个基准分数中有 26 个出现下降：OLMo-2 和 Qwen2.5-7B 最多下降 4 点，Llama-3.1 和 Gemma-3 在 Countdown 训练后最多下降 10 点。Qwen3.5-4B 经 500 轮数独训练后，GSM8K 下降 19 点，IFEval 下降 29 点。

![各模型与任务组合上的遗忘幅度](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/forgetting_bars.svg)

作者采用 **锚定权重衰减**（Anchored Weight Decay，AWD）缓解这一问题。系统保留初始权重的一份副本，每次 ES 更新后，将当前权重向初始权重拉回 0.5%。ES 更新本身不变，也不需要额外 rollout、数据或奖励调用。

实验为每项任务选择一款模型：Gemma-3-4B 对应 Countdown，Qwen3.5-4B 对应数独，Llama-3.1-8B 对应 BIG-Bench。每组在相同硬件上训练 300 轮，分别开启和关闭 AWD。

![AWD 对通用能力遗忘和任务学习的影响](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/forgetting_awd_summary.svg)

> 图解：左组展示各模型—任务组合在部署式数据流下的遗忘；右组上方为 GSM8K、MMLU 和 IFEval 相对初始模型的平均变化，下方为任务开发集得分，对比开启与关闭 AWD 的 300 轮结果。

AWD 将三项通用基准的平均损失在 Countdown 上从 6.5 点降到 1.1 点，在数独上从 9.1 点降到 2.1 点，在 BIG-Bench 上从 10.7 点降到 2.5 点。300 轮后，没有任何单项基准比初始模型低超过 3.5 点。

保护旧能力并没有明显牺牲新任务学习。Countdown 的开发得分在不用和使用 AWD 时分别为 0.648 和 0.654；数独分别为 0.567 和 0.533，两项差异在第 300 轮都不具有统计显著性。BIG-Bench 上使用 AWD 反而更高：训练任务得分从 0.476 升至 0.493，模型从未训练的另外 70 项任务从 0.651 升至 0.689。

下面三组完整曲线分别呈现任务得分、通用基准平均变化和权重漂移 $\|\theta-\theta_0\|/\|\theta_0\|$，其中通用能力每 50 轮测量一次。

### Countdown：Gemma-3-4B

![Countdown 上有无 AWD 的任务学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/awd_countdown_learning.svg)

![Countdown 上有无 AWD 的通用能力变化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/awd_countdown_forgetting.svg)

![Countdown 上有无 AWD 的权重漂移](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/awd_countdown_drift.svg)

### Agentic Sudoku：Qwen3.5-4B

![数独上有无 AWD 的任务学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/awd_sudoku_learning.svg)

![数独上有无 AWD 的通用能力变化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/awd_sudoku_forgetting.svg)

![数独上有无 AWD 的权重漂移](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/awd_sudoku_drift.svg)

### BIG-Bench：Llama-3.1-8B

![BIG-Bench 上有无 AWD 的任务学习曲线](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/awd_bigbench_learning.svg)

![BIG-Bench 上有无 AWD 的通用能力变化](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/awd_bigbench_forgetting.svg)

![BIG-Bench 上有无 AWD 的权重漂移](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Learning-Continually-from-Inference-Compute/images/awd_bigbench_drift.svg)

这些曲线把 AWD 的作用说得更具体：它持续约束参数离开初始模型的距离，同时保留任务奖励驱动的更新，而不是在训练结束后再做一次修复。

## 从概念验证走向真实部署

这项研究证明了“完全利用推理计算持续学习”在当前模型和任务上具有可行性，但作者也将它明确限定为第一项概念验证。真正的线上系统仍需跨过几道关口。

- **种群质量与行为一致性。** 不同扰动版本需要在能力和行为上足够接近单个后训练模型，避免用户因路由到不同版本而获得明显不同的体验。作者的早期结果支持这一点，但仍需更多验证。
- **真实用户流量。** 当前证据主要来自大型合成数据集和多任务数据集，还需要在真实请求及实际奖励启发式上评估。
- **更丰富的评判故障。** 真实奖励机制各有独特的失败方式，未来需要研究更复杂的错误，以及如何稳定推理期间的学习。
- **安全与对齐。** 模型每次更新都可能改变行为。作者建议把安全分类器纳入扰动版本的适应度评分，并在每轮合并后、重新服务前进行内部审计。
- **基础设施。** 同一模型的多扰动服务会给量化部署、前缀缓存、路由和奖励归因带来工程问题。因此，“不增加推理计算成本”并不等于上线不需要额外的存储、调度与审计工作。

对已经拥有大量线上流量、可靠自动奖励和模型服务改造能力的团队，种群服务值得作为持续学习的一条实验路线：先在小范围、可验证流量上检查扰动版本的质量，再验证奖励归因、合并审计和遗忘控制。现阶段证据最强的是合成任务与 BIG-Bench 混合任务中的学习可行性，以及噪声奖励下的恢复能力；真实用户收益、长期安全性和基础设施成本仍待验证。

回到最初的问题：已经花掉的推理算力能否直接让当前模型变得更好？作者给出的答案是肯定的，但关键前提是，把单一模型的服务过程变成一组可评分、可合并的参数探索，并在每轮更新后守住通用能力和安全边界。

> 本文参考自 [Learning Continually from Inference Compute](https://bair.berkeley.edu/blog/2026/12/21/population-serving/)