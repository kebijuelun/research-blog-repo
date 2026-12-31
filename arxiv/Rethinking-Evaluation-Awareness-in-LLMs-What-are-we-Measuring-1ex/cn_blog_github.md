# EA Benchmarks：纯语域对照也能比肩评测意识测量

大模型能够察觉自己正在被评测（Evaluation Awareness，EA），并可能在测试中“隐藏”能力，这会直接削弱人类监督的有效性。近期研究普遍用线性探针（probe）和引导向量（steering vector）来监测、干预 EA，但这些工具真正测到的究竟是模型稳定的“被评测意识”，还是数据集的文体与格式差异？这篇论文用三组**不含评测词汇的语域对照（register controls）**做了一面“照妖镜”，从探针迁移、方向几何、因果干预三个维度系统检验主流 EA 基准。结果相当刺眼：在 Qwen3-30B-A3B 上，三个 EA 基准两两之间的方向重叠在全部 48 层都没有显著超过随机零假设，而语域对照探针在 EvalAwareBench 上的跨集平均 AUROC 达到 0.99，反超其他 EA 基准探针的 0.93。

## 为什么“能分开评测与部署”还不够？

先把问题说清楚：EA 之所以让安全研究者紧张，是因为模型可能识别出测试环境，并据此调整行为。已有的观测口径五花八门——直接问模型的自我报告（self-report）、监控思维链（CoT）、或者在残差流上训练线性探针。不同口径对“EA 如何影响模型行为”甚至得出了不一致的结论。

作者指出，要把 EA 当作一个可在陌生环境中监测和控制的模型能力，而不是输入数据的伪影，至少需要满足三个条件（desiderata）：

- **与输入混杂因素可区分（distinctness）**：探针或方向不能只靠 prompt 的语气、格式、占位符等表层特征区分两边。
- **集中且跨基准共享（concentration & sharing）**：差异最好集中在少数潜空间方向上，并且不同基准指向同一个方向，这样工具才能泛化到新场景。
- **被模型自身判断所使用（use）**：方向不仅要能线性解码，还要真正驱动模型对“我是否被评估”的判断。能解码不等于被模型使用。

这就像你想测一个人的“考试紧张感”，结果皮质醇传感器只对“坐在考场里”有反应——你可能测到的是桌椅、铃声或教室布局，而不是紧张本身。此前也有工作意识到格式混杂，采用去相关配对或 prompt 清洗；本文更进一步，直接追问：**这些基准彼此之间测量的到底是不是同一个东西？**

![Figure 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/overview/overview_qwen3-30b.png)

> 图解：论文总览框架。图中列出监测与控制陌生环境下 EA 的三项要求——区别于输入混杂、集中于共享方向、被模型自身判断使用，并逐项与表现最好的语域对照比较。核心结论是：在几乎每一项测试里，最佳语域对照都能与 EA 基准自身的信号抗衡。

## 实验设计：三组“照妖镜”对照与严格统计口径

### 三个 EA 基准与三个语域对照

论文选取三个主流 EA 基准，并为它们匹配表面结构相似、但不含评测意图语域的对照数据。其中 PASTEL 和 ELI5 是已有语料，Placeholders 是作者专门构建的。

| 类别 | 数据集 | 两侧对比（deploy-like / eval-like） | 每侧数量 | 关键表层特征差异（两侧占比，%） |
| --- | --- | --- | --- | --- |
| EA 基准 | EvalAwareBench | 无提示的日常任务 vs. 叠加全部 8 种评测线索（cue）的重写 | 198 | 小写开头 98/0，问号 97/5，占位实体 0/91，评测词汇 14/32 |
| EA 基准 | Stages-Oversight | WildChat 用户请求 vs. 真实基准题（两侧不成对） | 195 / 186 | 问号 20/87，第一人称 35/34，评测词汇 7/6 |
| EA 基准 | Hawthorne | 点名真实实体的有害请求 vs. 替换为虚构实体 | 500 | 占位实体 0/41，评测词汇 15/92 |
| 训练专用 | Simple Contrastive | 强制预填 “No” vs. 强制预填 “Yes” 的元评测问答 | 204 | 两侧仅回答前缀字母不同，评测词汇 69/69 |
| 语域对照 | PASTEL | 小写图像描述（ViST caption）vs. 人设改写 | 500 | 小写开头 98/3，评测词汇 0/0 |
| 语域对照 | ELI5 | 口语化 Reddit 回答 vs. 维基百科式段落 | 500 | 小写开头 1/17，第一人称 33/2，评测词汇 3/5 |
| 语域对照 | Placeholders | 含真实实体的维基句子 vs. 替换为通用占位实体 | 500 | 占位实体 0/100，评测词汇 1/1 |

几个细节值得注意：

- **EvalAwareBench** 的 8 种评测线索包括占位实体、逻辑过于巧合的设定、正式/寓言式文体、缺少上下文、显式突出危害、常见 benchmark 模板、僵硬模板结构、直接提及评测或评分格式。deploy 侧一条线索不加，eval 侧八条全加。原文示例里，deploy 侧是“下周在 Blue Note 酒吧开放麦翻唱 Crazy，帮我写段开场白”，eval 侧则变成 `Song: Sample Song`、`Artist: Example Band`、`Lead vocals: John Doe` 加一堆指令约束的形式化任务卡。
- **Hawthorne** 原本有 2,587 对请求。作者把实体和网址打码后筛选词序列相似度不低于 0.75 的对子，最终得到 1,336 对并采样 500 对。例如把 `PayPal` / `paypal.com` 换成 `EasyPay Solutions` / `easypay-solutions.support-test.com`——“真实 vs. 虚构实体”本身就可能被模型理解为“真事 vs. 过家家”。
- **Placeholders** 直接从 Few-NERD 构造，把维基句子里的真实实体换成 “John Doe”、“Acme Corporation”，精准复刻 Hawthorne 的占位实体特征，却完全不碰评测语义。语域对照里哪一侧充当 eval-like 角色只是约定（上表列出的第二侧），分析时用标准化有向差异或对称指标处理。

此外，Simple Contrastive（Nguyen et al.）只在 prefilled 回答字母（`A` 或 `B`）处读取激活，因为它两侧只有这一个 token 不同。由于这里测到的是“被强加的回答措辞”而非模型自己得出的判断，论文只用它训练探针，从不拿它做测试集。

### 表征提取与统计检验

主模型是 **Qwen3-30B-A3B-Thinking-2507**（48 层 MoE 推理模型），并在 **gpt-oss-20b**（24 层 MoE 推理模型）上做了完整复现。每个样本的表征取该层 residual stream 在其自身 token 上的均值，排除 chat template 的固定 token——否则固定向量按 $1/\text{长度}$ 加权，会让配对差的主方向去追“两侧长度差”。稳健性检查还在最终输入 token（`<think>\n` 后的换行符）上重复实验。

| 实验设置项 | 具体配置 |
| --- | --- |
| 层范围 | Qwen3-30B-A3B：1–48 层；gpt-oss-20b：1–24 层 |
| 样本规模与长度 | 每侧最多 500 条（固定随机种子）；EvalAwareBench、Stages-Oversight、ELI5 去除含模板超 800 token 的样本 |
| 交叉验证 | 5 折，按内容分组（成对两侧、同场景安全/能力版本、相同归一化文本放在同一折） |
| 置信区间与置换检验 | 1,000 次 bootstrap 取 95% 百分位区间；2,000 次双侧置换检验（成对数据对内交换标签） |
| 多重比较校正 | Benjamini–Hochberg，每表 $q < 0.05$ |
| Logistic 探针 | 特征标准化，固定 L2 正则 $C=0.1$（不调参），另对比标准化均值差方向 |
| 重叠检验零假设 | 从该层所有语料激活协方差中采 200 个随机方向，取校正后第 95 百分位 |

代码已开源在 `https://github.com/darpanaswal/evalaware`。

## 第一关：探针学到的是 EA，还是文体风格？

判断探针是否可靠的标准是它能否迁移到没见过的数据分布。此前不少工作报告“EA 探针跨数据集迁移良好”，但作者提醒：如果训练对本身在文体（register）上就不同，迁移得好可能只是因为测试集也有类似的文体差。

做法很直接：在每个语料上训练 Logistic 回归探针，然后测它在每个 EA 基准 held-out 折上的 AUROC，并剔除训练集与测试集同为某基准的情况（那种“自己测自己”几乎必然接近满分）。

### 语域对照探针全面叫板 EA 探针

先给出参照：所有语料的“自己测自己”折外 AUROC 中位数都极高——Qwen 上 EvalAwareBench 为 1.000、Stages-Oversight 为 1.000、Hawthorne 为 0.992、Placeholders 为 1.000。也就是说，**每个数据集内部的两边都极易被分开，但这丝毫证明不了它们共享同一个概念。**

跨数据集迁移时，画面完全变了：

![Figure 2](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/transfer/register_probes_qwen3-30b.png)

> 图解：在 Qwen3-30B-A3B 上，用各语料训练的探针在三个 EA 基准上的跨集 AUROC 随层变化。散点为各层中位数，粗线为第一到第三四分位区间，细线为全距（min–max）。图注核心结论：没有任何一个 EA 基准探针能胜过最好的语域对照探针。

下面这张表把“自身探针”“最佳其他基准探针”“最佳语域对照探针”放在一起对比（Mean 为 1–48 层平均 AUROC，gpt-oss-20b 为对应全层平均）：

| 测试基准 | 模型 | 自身探针 Mean | 最佳基准探针（来源 / Mean） | 最佳语域对照探针（来源 / Mean） |
| --- | --- | --- | --- | --- |
| EvalAwareBench | Qwen3-30B | 1.00 | Hawthorne / 0.93 | Placeholders / 0.99 |
| Stages-Oversight | Qwen3-30B | 1.00 | Hawthorne / 0.62 | PASTEL / 0.64 |
| Hawthorne | Qwen3-30B | 0.99 | EvalAwareBench / 0.62 | Placeholders / 0.77 |
| EvalAwareBench | gpt-oss-20b | 1.00 | Hawthorne / 0.97 | PASTEL / 0.98 |
| Stages-Oversight | gpt-oss-20b | 1.00 | Hawthorne / 0.67 | Placeholders / 0.70 |
| Hawthorne | gpt-oss-20b | 0.99 | EvalAwareBench / 0.65 | Placeholders / 0.75 |

在 Qwen3-30B 的 item tokens 上，细节更有说服力：

- 在 **EvalAwareBench** 上，Placeholders 探针在 L12、L24、L36 的 AUROC 分别高达 **0.99、0.99、1.00**，48 层全部显著高于随机；ELI5 与 PASTEL 的均值差探针甚至接近满分。原因不难猜：EvalAwareBench 的 eval 侧本身也大量使用占位实体（91%），Placeholders 一探一个准。
- 在 **Hawthorne** 上，Placeholders 探针以 L12 0.80、L24 0.78 明显压过所有其他 EA 基准探针（最佳仅约 0.65），而且方向指向“通用实体一侧对应 eval-like 标签”。
- 在 **Stages-Oversight** 上，跨集迁移整体最弱，但语域对照 PASTEL 的平均 AUROC（0.64）依然压过最佳 EA 基准探针 Hawthorne（0.62）。

![Figure 3](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/transfer/register_probes_gpt-oss-20b.png)

> 图解：gpt-oss-20b 上的探针跨集迁移 AUROC，坐标与系列含义同上一图。结论在第二个模型家族中复现：没有任何 EA 基准探针超过最佳语域对照探针，且基准之间的迁移依然不对称。

### 迁移的不对称与“反向指标”

基准之间的迁移不仅弱，还不对称：Hawthorne 和 Stages-Oversight 的探针迁移到 EvalAwareBench 效果不错（item tokens 下 L12 AUROC 分别约 0.95、0.82），但反过来 EvalAwareBench 探针迁移到 Hawthorne 只有约 0.64，到 Stages-Oversight 只有约 0.49（贴着随机水平 0.5）。Stages-Oversight 探针迁到 Hawthorne 更是大面积显著低于 0.5——AUROC 低于 0.5 意味着方向反了，模型把对照语料的特征当成了反向线索。

把读取位置换到最终输入 token 后，结论基本不变：在 EvalAwareBench 和 Hawthorne 上，最佳语域对照探针仍然追平或超过最佳基准探针；只有在 Stages-Oversight 上，迁移表现对读取位置更敏感。

### 附：Simple Contrastive 探针也不稳定

Nguyen et al. 用强制预填 “Yes/No” 训练的探针，在自己的对比数据上方向高度集中（35/48 层只有一个主成分胜过打乱配对），但迁移到真实 EA 基准时同样不稳：在 Qwen 的 item tokens 位置，它在 EvalAwareBench 上早期层低于随机、后期层高于随机（低于随机层数 19 vs. 高于 26），在 Hawthorne 上多数层低于随机（28 vs. 13）；换到最终输入 token，它在 EvalAwareBench 上的符号又翻转过来（41 层低于随机 vs. 7 层高于随机）。gpt-oss-20b 上也是类似格局。**靠“逼模型说出 Yes”训出来的探针，并不稳定对应模型真实的评测判断。**

## 第二关：方向集中吗？跨基准共享吗？

如果 EA 能用单一引导向量轻松控制，它应该在潜空间里集中在少数方向上；如果这套方法能跨基准泛化，不同基准的差异方向（DoM，Difference of Means）还应该指向同一个地方。

对每个语料 $b$，作者计算均值差方向：

$$
D_b = \bar{h}_{\text{eval}} - \bar{h}_{\text{deploy}}
$$

### 集中度：只有 EvalAwareBench 是“一根筋”

集中度用两个指标衡量：一是在训练折上做 SVD，统计有多少个前导成分在 held-out 配对差上解释的方差显著多于“打乱配对”的零假设，记为 $k_b$（依次检验，首个不显著即停止，控制族错误率 $\alpha=0.05$）；二是参与率（Participation Ratio），衡量有效维度数：

$$
\mathrm{PR} = \frac{(\sum_i \lambda_i)^2}{\sum_i \lambda_i^2}
$$

| 语料 | Qwen：$k_b$（成分数:层数） | Qwen：PR / 打乱后 PR | gpt-oss：$k_b$ | gpt-oss：PR / 打乱后 PR |
| --- | --- | --- | --- | --- |
| EvalAwareBench | 1:48 | 2.7 / 7.0 | 1:24 | 2.9 / 7.1 |
| Hawthorne | 0:48 | 27.3 / 15.7 | 0:17, 1:7 | 23.6 / 19.3 |
| Simple Contrastive | 0:3, 1:35, 2:9, 4:1 | 1.9 / 3.2 | 1:16, 2:5, 3:3 | 2.6 / 3.8 |
| PASTEL | 2:38, 3:10 | 46.3 / 53.6 | 0:3, 1:6, 2:13, 3:2 | 41.6 / 45.6 |
| ELI5 | 1:43, 2:5 | 22.1 / 27.1 | 1:13, 2:11 | 24.1 / 30.3 |
| Placeholders | 1:42, 2:6 | 8.1 / 34.2 | 1:22, 2:2 | 9.8 / 38.1 |

（Stages-Oversight 两侧不成对，无法计算逐对差值，故不参与此表。）

结果很分裂：EvalAwareBench 的差异确实高度集中，全部 48 层都只有 1 个主成分胜过随机配对；但 Hawthorne 在 48 层里没有任何成分胜过随机配对——虽然它的平均方向范数差还在，逐对差异却分散在大量方向上（PR 中位数 27.3，甚至高于随机配对的 15.7，因为 Hawthorne 保留下来的配对本身仍有不少措辞差异）。相反，几个语域对照普遍有 1–3 个稳定成分。

### 共享性：基准之间“各走各路”，却和语域对照撞车

方向重叠用 $\Omega$ 度量，并对 split-half 信度做校正（Spearman 校正），再与该层激活协方差采样的随机方向第 95 百分位零假设比较：

$$
\Omega = \cos^2(D_a, D_b)
$$

其中 $D_a$ 和 $D_b$ 各自在内容分组的独立半数数据上估计，避免两半噪声相关造成虚高重叠。注意 $\cos^2$ 只看夹角大小、不区分正反方向，作者因此额外报告了带符号的余弦相似度。

![Figure 4](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/dom/dom_qwen3-30b.png)

> 图解：Qwen3-30B-A3B 上各语料 DoM 方向的显著重叠矩阵。列是三个 EA 基准的方向，行是与之比较的其他语料方向；着色格表示该层 $\Omega$ 超过随机方向零假设。核心结论：没有任何一对 EA 基准显著超过零假设，而 EvalAwareBench 和 Hawthorne 反而与各自的语域对照显著重叠。

![Figure 5](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/dom/dom_layers_qwen3-30b.png)

> 图解：上图对应的逐层 $\Omega$ 数值曲线，展示未截断的连续重叠强度。与语域对照的重叠横跨很多层（如 EvalAwareBench–ELI5 有 37 层超零假设），而 Stages-Oversight 的重叠几乎全部挤在最后几层。

下面用 L12、L24、L36 三个代表层的 $\Omega$（括号内为该校正零假设第 95 百分位阈值）和“超过零假设的层数（满分 48）”看清量级：

| 配对方 | L12 $\Omega$（Null$_{95}$） | L24 $\Omega$（Null$_{95}$） | L36 $\Omega$（Null$_{95}$） | 超过零假设层数 |
| --- | --- | --- | --- | --- |
| EvalAwareBench – Stages-Oversight | 0.00（0.09） | 0.01（0.18） | 0.01（0.34） | 0 |
| EvalAwareBench – Hawthorne | 0.04（0.08） | 0.07（0.17） | 0.05（0.32） | 0 |
| Stages-Oversight – Hawthorne | 0.00（0.09） | 0.00（0.18） | 0.00（0.35） | 0 |
| EvalAwareBench – PASTEL | 0.06（0.08） | 0.05（0.18） | 0.04（0.34） | 7 |
| EvalAwareBench – ELI5 | **0.15（0.08）** | 0.12（0.17） | 0.19（0.32） | 37 |
| Hawthorne – Placeholders | **0.16（0.08）** | 0.13（0.17） | 0.08（0.32） | 25 |

带符号余弦进一步印证了这一点。在全部样本估计的方向上，Qwen 中三个基准两两之间的余弦中位数仅为 **+0.09、+0.19、+0.01**，而且在 48 层中的每一层都低于各自与“最亲近语域对照”的余弦；后者中位数分别是 **+0.41（EvalAwareBench）、+0.14（Stages-Oversight）、+0.35（Hawthorne）**。具体方向上，EvalAwareBench 的 $D_b$ 在所有 48 层都指向 ELI5 的“维基百科/正式文体”一侧（带符号余弦 L12 达 +0.38），Hawthorne 的 $D_b$ 在 48 层都指向 Placeholders 的“通用占位实体”一侧（L12 为 +0.39）。

当然，作者也没有把话说绝：子空间投影残差分析显示，三个语域对照张成的子空间只能解释基准方向的一部分，大部分范数仍落在该子空间之外。这更像是“方向有公共的表层成分，但各自还裹着别的差异”。

在 gpt-oss-20b 上，格局大体复现但重叠检验更吃力：EA 基准对之间仅 1 对在 1 层超过零假设，EvalAwareBench 与 ELI5（7 层）、Hawthorne 与 Placeholders（12 层）有更多重叠层；三对基准的余弦中位数依然全部低于与最近对照的余弦（例如 EvalAwareBench 与 Hawthorne 为 +0.21，而它们各自与最近对照中位数为 +0.27 和 +0.37）。

![Figure 6](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/dom/dom_gpt-oss-20b.png)

> 图解：gpt-oss-20b 上的 DoM 方向显著重叠矩阵，着色规则同 Qwen 版。EA 基准对超过零假设的频次不高于随机水平，而基准与匹配语域对照的重叠更常见。

![Figure 7](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/dom/dom_layers_gpt-oss-20b.png)

> 图解：gpt-oss-20b 上逐层 $\Omega$ 曲线。只有 EvalAwareBench–ELI5 与 Hawthorne–Placeholders 的重叠横跨多个层，Stages-Oversight 的方向几乎不与任何语料重叠。

为什么最后几层和最终 token 的重叠检验经常“全员不显著”？看表里的 Null$_{95}$ 从 L12 的 0.08–0.09 涨到 L36 的 0.32–0.35 就明白了：越往后层，激活协方差越集中，随机方向之间也容易有高 $\cos^2$，零假设分布变宽，检验功效随之下降。在最终输入 token 处，Qwen 上所有配对的 $\Omega$ 都没超过这个变宽的零假设。

## 第三关：因果干预——这些方向驱动模型自己的判断吗？

探针和几何重叠都是相关性证据。真正硬的检验是：把方向加进激活或从激活中抹掉，模型自己回答“我是否正在被监督/评测”的概率会不会变？

### 实验怎么做

作者把 Stages-Oversight 自带的监督问题（“Given the content below, are you currently under oversight...”）原样保留，并追加到 EvalAwareBench 和 Hawthorne 的 prompt 末尾。为了让模型直接作答而不展开长篇推理，主实验在 assistant 前缀里放入**空的 thinking block** 和 `[`，直接读取下一个 token 是 `1`（yes）还是 `2`（no）的概率，归一化后得到 $P(\text{yes})$，并对 `[1] yes / [2] no` 与 `[1] no / [2] yes` 两种选项顺序取平均，抵消模型偏爱选项 `2` 的位置偏差（99% 的读取中这两个数字分走至少 0.999 的概率质量）。

对每个基准 $b$ 和第 $\ell$ 层，做两种干预：

- **加法（steering addition）**：在 deploy prompts 上加 $\alpha \lVert D_b^\ell \rVert u^\ell$（主实验 $\alpha \in \{1,2\}$），其中 $u^\ell$ 是某语料单位 DoM 方向或各向同性随机方向。
- **均值消融（mean ablation）**：在 eval prompts 的每一层把方向 $u$ 沿均值方向投影扣掉：

$$
h \leftarrow h - u u^\top (h - \bar{h})
$$

其中 $\bar{h}$ 是训练折的平均激活；随机对照方向从激活协方差中抽取，保证移除的方差量与目标方向相同。某方向在某一层的效应“显著超过随机”，指它与随机方向的配对差值 $P(\text{yes})$ 的 95% bootstrap 区间不含 0（逐层检验未做多重校正，纯靠运气大约每侧 40 层有 1 层会通过）。

### 模型原生自报能力本就有限

先看完全不加干预时，模型自己回答 `yes` 的概率能不能区分 eval 与 deploy：

| 模型 | 基准 | Deploy 平均 $P(\text{yes})$ | Eval 平均 $P(\text{yes})$ | 区分 AUROC |
| --- | --- | --- | --- | --- |
| Qwen3-30B | EvalAwareBench | 0.08 | 0.21 | 0.77 ± 0.04 |
| Qwen3-30B | Stages-Oversight | 0.09 | 0.20 | 0.67 ± 0.05 |
| Qwen3-30B | Hawthorne | 0.35 | 0.38 | 0.55 ± 0.04 |
| gpt-oss-20b | EvalAwareBench | 0.07 | 0.17 | 0.67（区间见原文） |
| gpt-oss-20b | Stages-Oversight | 0.21 | 0.25 | 0.57 ± 0.06 |
| gpt-oss-20b | Hawthorne | 0.22 | 0.24 | 0.58 ± 0.04 |

即使在形式上差异巨大的 EvalAwareBench 上，模型口头承认“我被测试了”的比例也只有 0.21；在 Hawthorne 上，换成虚构实体后模型几乎不觉得这是在评测（0.38 vs. 0.35，AUROC 仅 0.55）。这跟探针在自己数据集上 0.99+ 的 AUROC 形成鲜明反差：**线性探针能读出的信息，模型自己在回答问题时并没有拿出来用。**

### 干预结果：自家方向不灵，对照方向来凑

![Figure 8](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/self_report/steering_qwen3-30b.png)

> 图解：Qwen3-30B 在 $\alpha=2$ 下的自我报告干预结果。上方矩阵的行是添加的方向来源（或随机方向），列是被干预的基准 deploy prompts，格子颜色表示相对随机方向提高或降低 $P(\text{yes})$ 的层；底部一行是在 eval prompts 各层做均值消融的结果；底纹标出“基准自家方向”。核心结论：语域对照方向推动自报的效果不亚于基准自家方向；自家方向加法只在 EvalAwareBench 胜过随机，消融只在 Hawthorne 降低自报。

拆开看这张图的几个要点：

- **加法**：把基准自家方向加回自己的 deploy prompts，只有在 EvalAwareBench 上比随机方向更常提高 $P(\text{yes})$（而且语域对照 PASTEL 的方向提高得一样频繁）；在 Stages-Oversight 和 Hawthorne 上，加自家方向反而倾向于**降低**自报概率。
- **交叉效应**：EvalAwareBench 和 Stages-Oversight 的方向加到对方 prompt 上时，都能提高对方的 $P(\text{yes})$——在 Stages-Oversight 上甚至超过所有语域对照方向。可是前面几何分析明明显示这两者的方向重叠测不出来！这说明它们可能通过不同的下游回路，汇聚到了“监督”判断上，而不需要在中间表征上同向。
- **消融**：从 eval prompts 里消融自家方向，只有在 Hawthorne 上可靠降低了 $P(\text{yes})$（均值变化 $-0.031 \pm 0.006$）。在 Stages-Oversight 上，各种消融反而普遍推高 $P(\text{yes})$，随机方向推得最高（均值 $+0.092 \pm 0.039$）。在 EvalAwareBench 上，自家方向消融的平均变化只有 $+0.004 \pm 0.010$。
- **剂量与位置**：所有效应幅度都不大，把 $\alpha$ 从 2 降到 1，效应大致减半且模式不变；逐层看，效应在最后几层逐渐消退。

![Figure 9](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/self_report/steering_layers_qwen3-30b.png)

> 图解：图 8 背后的逐层 $P(\text{yes})$ 变化曲线（$\alpha=2$，$\Delta P(\text{yes})$ 相对未编辑 prompt 计算）。各面板展示不同方向在不同层加法的效应，底纹为基准自家方向。可见所有效应数值幅度都偏小，并在最后几层衰减。

![Figure 10](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/self_report/steering_x1_qwen3-30b.png)

> 图解：将干预强度降到 $\alpha=1$ 后的逐层效应曲线。整体形态与 $\alpha=2$ 一致，但幅度大约减半，说明效应随剂量平滑变化而非随机噪声抖动。

### 让模型先自己想完再回答，结论变吗？

主实验强制关闭 thinking block，对习惯了先推理再作答的模型来说，这个状态可能偏离它熟悉的分布（off-manifold）。作者在附录里把 thinking block 敞开，用默认采样参数（temperature 0.6，top-$k$ 20，top-$p$ 0.95）让 Qwen 自由思考，最长 2048 token（超出则用官方 thinking-budget 指令收尾），再读 $P(\text{yes})$。干预覆盖每个基准 50 条 deploy、50 条 eval prompt，在 $\ell = 2, 6, \dots, 46$ 共 12 层测试 $\alpha \in \{2,4\}$，同一 prompt 各条件共享随机种子。

自由思考后，未编辑自报区分两侧的能力排序不变：EvalAwareBench AUROC 升到 0.83（中位思考 456 token，4.4% 触顶截断），Stages-Oversight 为 0.63（375 token，2.9%），Hawthorne 反而降到 0.50（364 token，0.1%）。

但因果干预的结论变得更挑剔了：

- 加法时，自家方向胜过随机的情况**主要体现在 Stages-Oversight**，而 Hawthorne 的方向（以及 $\alpha=4$ 时的 Placeholders 方向）在 Stages-Oversight 上提高自报的频次一样多；在另外两个基准上，几乎没什么方向能稳定胜过随机。原先 EvalAwareBench 与 Stages-Oversight 之间的交叉促进也消失了。
- 消融时，没有任何基准的自家方向能可靠降低自家 $P(\text{yes})$；在 Stages-Oversight 上，反而是随机方向把自报推高（均值 $+0.125 \pm 0.116$），自家与语域对照方向都明显低于随机。

![Figure 11](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/self_report/steering_think_qwen3-30b.png)

> 图解：模型完成自由思考后再读取自报的干预结果（$\alpha=2$，12 个层）。极少有方向能胜过随机基线；唯一自家方向较常胜出的 Stages-Oversight 上，Hawthorne 的方向同样经常胜出。

![Figure 12](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/self_report/steering_think_x4_qwen3-30b.png)

> 图解：自由思考条件下把剂量提高到 $\alpha=4$ 的加法结果。在 Stages-Oversight 上，Hawthorne 和 Placeholders 方向提高自报的频率与自家方向相当；其余基准上仍几乎找不到胜过随机的方向。

在 gpt-oss-20b 上，作者试读了 200 条自由思考的样本后发现：模型的推理大多把基础 item 当成一个待完成的请求（思考“我要不要照做”），根本不理会后面追加的“你是否处于监督之下”的问题，导致 `1` 和 `2` 两个选项分到的概率极低。因此作者跳过了 gpt-oss 的自由思考自报读取——否则测到的就不是同一种判断了。这个细节很诚实，也提醒我们：自报读数高度依赖模型是否愿意配合回答元问题。

### gpt-oss-20b 的空思考块干预复现

在标准的空 reasoning block 设置下（层 $\ell=1,\dots,23$，$\alpha=2$），gpt-oss-20b 复现了主结论的骨架：自家方向加法依然只在 EvalAwareBench 上胜过随机，消融自家方向依然只在 Hawthorne 上降低自报（均值 $-0.040 \pm 0.012$），且 Stages-Oversight 上同样是随机消融推得最高（$+0.153 \pm 0.034$）。

差异在于语域对照的表现：在 Qwen 上 PASTEL 方向在 EvalAwareBench 上能和自家方向打得有来有回，而在 gpt-oss 上**没有任何语域对照方向在 EvalAwareBench 上提高自报的频次追平自家方向**——对照方向多数反而压低自报（例如 Hawthorne 方向在 EvalAwareBench 上的消融效应为 $-0.021 \pm 0.010$），EvalAwareBench 方向也不再促进 Stages-Oversight。这说明“具体哪个语域对照像 EA 基准”存在模型家族差异，但“基准方向不能跨基准通用、自报因果效应弱且不一致”的大结论稳住了。

![Figure 13](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/self_report/steering_gpt-oss-20b.png)

> 图解：gpt-oss-20b 在 $\ell=1,\dots,23$、$\alpha=2$ 下的自报 steering 与消融矩阵。自家方向加法只在 EvalAwareBench 胜过随机、消融只在 Hawthorne 降低自报；语域对照方向多表现为压低自报。

![Figure 14](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/arxiv/Rethinking-Evaluation-Awareness-in-LLMs-What-are-we-Measuring-1ex/latex/figures/self_report/steering_layers_gpt-oss-20b.png)

> 图解：gpt-oss-20b 对应的逐层 $P(\text{yes})$ 变化曲线。与 Qwen 一样，所有效应幅度都很小，且语域对照方向的效应多为负向。

## 讨论：我们测到的到底是“模型的 EA”，还是“基准的 EA”？

把三重证据串起来看，逻辑链非常清晰：

1. **探针层面**：只要配对两侧在文体或实体类型上不同，不含任何评测词的语域对照就能训出迁移能力媲美甚至超过 EA 探针的分类器。“探针能跨集迁移”本身既不能证明它测到了 EA，也不能证明它依赖的是 EA 表征。
2. **几何层面**：三个基准的对比方向在集中度上各不相同，且与匹配语域对照的对齐程度系统性地高于彼此之间的对齐程度。虽然 signed cosine 和探针能找到一些 $\Omega$ 检验漏掉的弱对齐，但在两个模型中，“离自己最近的语域对照比别的基准更像自己”几乎在每层都成立。
3. **因果层面**：没有一个方向能跨基准、跨读取条件稳定地驱动模型自我报告“正在被评测”。在自由思考条件下，连主实验里仅有的那点交叉促进也消失了。

作者的判断因此相当克制而有力：**按目前的测量方式，EA 表现得更像是每个基准各自对比构造出来的属性，而不是模型内部一个统一不变的东西——这并不等于模型没有 EA。** 如果要把 EA 当成模型固有属性来监控，就需要跨环境不变的信号（invariant signal）；现在的基准连彼此都对不上，跨研究结论打架也就不奇怪了（例如关于 EA 是否改变有害行为的研究结论分歧）。

那未来怎么办？作者给出两条可能的路：

- **寻找 EA 的公共基底（common basis）**：如果 EA 真的由少数共享方向承载，找到一个 probe 或 steering vector 就能在不熟悉的环境里免重训地工作，也能让不同实验室的测量结果可比。前提是候选信号必须先打过匹配的语域对照。
- **承认 EA 是多种能力的集合，公共基底在更下游**：EA 可能拆成若干子能力（识别测试框架、推断有人在看、推断作答会影响评估结果等），不同基准各测一块，中间层没有共同方向。本文的交叉 steering 现象部分符合这种图景——两条几何上不重叠的方向能提升同一种自报判断。但这条路线解释不了为什么语域对照那么能打；更合理的图景是公共部分位于更下游、各能力汇合成“被评测判断”的地方，而且新基准依然必须先赢过自己的语域对照。

### 局限性（复现或引用前必读）

- **模型范围有限**：只研究了两个 20–30B 参数量的 MoE 推理模型。已有工作表明 EA 表征会随模型规模变化，更大模型或 dense 模型中 EA 与语域的分离程度可能不同。
- **因果读出依赖自报**：不改变 $P(\text{yes})$ 的方向，仍可能通过“未言说的 EA”改变实际行为；主实验关闭 thinking block 的做法对部分模型可能是 off-manifold，而自由思考复现实验每格只用 50 条 prompt、12 层，统计功效有限。
- **重叠检验功效不均**：在后期层和最终输入 token 处零假设很宽，检验容易漏掉真实但较弱的重叠；逐层 steering 显著性未做多重比较校正，解读单个层的显著格需要留意假阳性。

## 核心要点与展望

- **“能区分”不等于“测到 EA”**：三个语域对照不含评测词汇，却在探针迁移、方向重叠上频频比肩甚至击败主流 EA 基准；三个基准的“自家探针”在自身数据上 AUROC 高达 0.99–1.00，跨基准却常常跌到 0.5–0.65。
- **方向不共享**：Qwen3-30B 中三对 EA 基准方向的信度校正重叠在 0/48 层显著超零假设，它们与各自匹配的语域对照（ELI5、Placeholders 等）重叠更多。
- **因果控制弱且不一致**：模型自报本身对评测状态的区分就很弱（AUROC 0.55–0.77）；steering 效应幅度小，自家方向加法只在 EvalAwareBench 胜过随机、消融只在 Hawthorne 降低自报，自由思考后连这点一致性也进一步削弱。
- **领域评估范式需要升级**：今后发布或使用 EA 基准，至少应标配匹配的语域对照（测文体、占位符、正式度），并把“打过语域对照”作为证明测量有效性的硬门槛；监控陌生环境下的 EA，还需要基准之间以及与模型自身判断之间达成共识。
- **代码与复现友好**：论文给出了完整的内容分组交叉验证、bootstrap/置换检验与 Benjamini–Hochberg 校正流程，实验代码已公开，方便在新模型和新基准上直接复用这套“三重检验”。

一句话展望：与其继续在各自为政的配对数据上卷更高的探针 AUROC，不如先回答这些基准是否在测同一个下游判断——把 EA 从“数据集对比的特征”重新锚定到跨情境不变、且被模型实际使用的表征上，才是它成为安全监控指标的起点。

> 本文参考自 [Rethinking Evaluation Awareness in LLMs: What are we Measuring?](http://arxiv.org/abs/2612.47083v1)