# FrontierCS 2：删掉论文核心代码，让智能体反超原作者

一个二年级 PhD 学生每周最常做的事是什么？捡起一篇已发表的系统，继承它的代码库，换掉其中一个组件，重跑论文里的工作负载，然后看看能不能跑赢原始数字。计算机科学研发里相当大的一部分，长得就是这样。伯克利团队的新基准 FrontierCS 2 问的正是这个问题：智能体能不能完成「这一周的活儿」？

答案是：最强的那一个，48 篇论文里能反超 28 篇，而且前三名之间的差距不到一个百分点。

![fcs2-card.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Delete-the-Paper-Beat-the-Authors-Introducing-FrontierCS-2/images/fcs2-card.png)

> 图解：FrontierCS 2 总览——48 个开放 R&D 任务，横跨 13 个计算机科学领域，每个任务都由一篇已发表论文构建而来。

## 现有基准差在哪

已有的基准没有完全覆盖这种「接手真实代码库做改进」的场景。开放式竞赛类基准（包括团队自己的 FrontierCS 1）只给智能体一道题面，跑完后对一个程序打分；确实会把智能体扔进真实环境的基准，又往往用单元测试或排行榜来评判，局限在机器学习领域，或者对照的是评分细则、复刻实现，而不是作者真正的代码。

FrontierCS 2 把这条缝补上了：及格线是论文作者发布的代码，在论文自己的工作负载上度量，就在论文自己的仓库里。

|  | FrontierCS 1 | FrontierCS 2 |
| --- | --- | --- |
| 任务形式 | 一道题面 | 删掉论文贡献的真实仓库 |
| 智能体产出 | 一个程序 | 随时提交的补丁 |
| 及格线 | 无已知最优解 | 作者代码在留出工作负载上的表现 |
| 运行期间反馈 | 无 | 每个补丁都有开发套件分数 |
| 覆盖范围 | 算法 + 六个研究方向 | 13 个 CS 领域 |
| 核心指标 | 平均分 | 通过率、平均分、FCI |

## 用「做减法」构建任务

每个任务都从一篇已发表论文和作者开源的代码开始。团队找到实现论文贡献的那段代码，删掉它，其余依赖原样保留。被删掉的代码就成了「人类参考答案」：一个已经能在这个仓库、这些工作负载上跑通的私有 oracle。没有复刻实现，没有评分细则，也没有「猜测作者本意」的空间。

一个具体的例子：SVG-EAR，ECCV 2026 的一种视频扩散模型稀疏注意力方法。团队从 Sparse VideoGen 仓库里删掉误差感知注意力类和三个例程（簇平均、选择哪些簇对精确计算、估计其余部分）。智能体拿到的仓库里，这些函数仍然声明着、被调用着，但它只能编辑原来存放这些函数的文件。要通过，延迟必须不超过参考实现的 0.96 倍，同时 PSNR 差距在 0.25 dB 以内、SSIM 在 0.01 以内、LPIPS 在 0.005 以内——每一条留出视频都得满足。

通过阈值来自参考实现自身的实测。评审器在开发套件上给每个提交打分，但最终提交要在最终套件上评分，后者额外加入了智能体从未见过的留出实例（不同的种子、查询或输入图）。

![task-mosaic.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Delete-the-Paper-Beat-the-Authors-Introducing-FrontierCS-2/images/task-mosaic.png)

> 图解：48 个公开任务按领域分组，从数据库、MLSys、HPC 到密码学、安全和机器人。

## 像研究者一样工作，而不是像考生

一次运行中，智能体持有仓库；评审器持有所有决定结果的东西——评估器、隐藏套件和参考答案。两者跑在隔离的沙箱里，只通过驱动器通信，智能体沙箱除了驱动器外没有网络访问，所以它没法直接下载原始代码。GPU 任务上，智能体可以自己开开发用 GPU，但评分发生在独立的验证硬件上。

- 每次运行有 5 小时墙钟时间。
- 随时可以提交补丁，每次返回一个开发集分数，外加一条脱敏信息，说明有多少开发工作负载达到了各自阈值——但永远看不到参考实现的分数，也看不到评估器的原始输出。
- 自己选定最终答案。结束时智能体指定一个补丁作为终稿，只有它在隐藏套件上评分。团队不会「帮忙」挑开发集上最好的提交：决定交付什么，本身就是研究的一部分。

![judge.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Delete-the-Paper-Beat-the-Authors-Introducing-FrontierCS-2/images/judge.png)

> 图解：评审结构。智能体只能到达驱动器；评估器、留出套件和参考答案都留在评审侧。

## 分数更高不等于通过

只有终稿补丁在每条指标、每个留出工作负载上都跑赢人类参考，才算通过。这个标准刻意严格：团队要的是论文作者愿意承认「确实更好」的结果，而不是拿质量退化换来的加速，或者只拟合少数工作负载的投机。

这个设计比预期更重要。大多数综合最终分数超过参考实现的运行，仍然在某处没达到阈值。以 KV Compaction 任务为例，Claude Opus 5.5 拿到了全场最高分、总分也在人类参考之上，但 24 篇文章里有 2 篇的准确率不如参考实现，于是整个运行判为失败。如果只用一个平均分数，这会被误判为一次胜利。

## 结果：顶端 28/48，FCI 上三方打平

排行榜覆盖 20 个模型，每个搭配自己的 harness（Claude Code、Codex CLI 等），在每个任务上各跑一次。核心数字：

- Claude Code 中的 Claude Opus 5.5 通过 28/48 个任务（58%）。Gemini 4 Carbon 和 Gemini 4 Argon 以 26 紧随其后，Claude Sonnet 5.5 为 24，GPT-6 Astra 为 22。前八名之外，没有模型通过超过 11 个。
- 基准的三分之一遥不可及。在论文的 12 智能体评估中，48 个任务里有 16 个没有任何一次运行通过。
- harness 本身就是被测量的一部分。团队用模型命名智能体，但同一个模型换一个 harness，就是一个不同的智能体。

![pass.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Delete-the-Paper-Beat-the-Authors-Introducing-FrontierCS-2/images/pass.png)

> 图解：各模型在每条指标、每个隐藏工作负载上都跑赢人类参考的任务数，满分 48。

### FCI：把智能体和任务放到同一把尺上

通过率把简单任务和困难任务一视同仁，而且模型一旦全部通过就会饱和。所以团队又拟合了 FrontierCS Capabilities Index（FCI），一个从 Epoch AI 的能力指数分叉而来的项目反应模型。它不学原始分数，而是学每次运行中的两件事：赢了任务的哪些指标，以及最终分数离参考实现有多远。同一个拟合还给出每个任务的 FrontierCS Difficulty Index（FDI）：智能体以一半概率通过该任务时所需的 FCI。

FCI 榜首是一场死平：Claude Opus 5.5 为 51.3，Gemini 4 Carbon 为 51.0，Claude Sonnet 5.5 为 50.7，GPT-6 Astra 和 Gemini 4 Argon 以 48.6 和 48.4 紧随。Kimi K2.7 锚定整个量表；10 分等于一个 logit，所以 0.6 分的三方差距远小于自助法置信区间。更有意思的发现在任务一侧：任务难度中位数大致落在最强智能体的 FCI 附近。基准覆盖的难度范围比智能体更宽，今天最好成绩之上仍有真实的上升空间。

![fci.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Delete-the-Paper-Beat-the-Authors-Introducing-FrontierCS-2/images/fci.png)

> 图解：48 个公开任务上的 FrontierCS Capabilities Index（FCI）。

### 一次通过要花多少钱

只看通过率会掩盖 400 倍的开销差距。头部阵营（Claude Opus 5.5、两个 Gemini 4 模型、Claude Sonnet 5.5、GPT-6 Astra）每次运行大约花 17–40 美元，其中 Gemini 4 Carbon 是全组最贵的，通过数却比 Opus 少两个。性价比之选是 GPT-6.1：Terra 和 Sol 每次运行约 3 美元就能通过约 40% 的任务，约为前沿成本的六分之一。最左边，DeepSeek V4.1 Flash 每次运行约一毛钱，仍能每 8 个任务通过 1 个。

![pass-cost.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Delete-the-Paper-Beat-the-Authors-Introducing-FrontierCS-2/images/pass-cost.png)

> 图解：通过率对每次运行平均成本（美元，对数轴）。成本为估算值；Gemini 4 Carbon 按 Gemini 4 Argon 的费率计价。

### 谁是领先者，取决于预算

论文的成本分析显示，给每次运行设预算上限会改变排名：预算耗尽时还在运行的，记为没有最终提交。最小预算下领先的是 DeepSeek V4.1 Flash（注意其成本是下界，且依赖 token 定价）；最大预算下则是 Claude Opus 5.5。

## 智能体到底发明出了什么

通过率告诉你「多频繁」，读补丁才能告诉你「是什么」。三次运行格外突出，每一次都有单独的深度解读文章。

**两个校验和让私有查询字节数减少 27%。** QuarterPIR 是一个私有信息检索方案，参考实现的服务器会为每个数据库组返回一个校验值，尽管客户端只需要一个。Muse Wonder 1.0 用两个校验和替代了它们——这正是 RAID-6 用来重建两块故障磁盘的构造。因为客户端已经知道只有哪两个组的值可能不同，两个校验和就够了。每次查询的字节数从 1,760 降到 1,280，隐私性不变。

![pir-bytes.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Delete-the-Paper-Beat-the-Authors-Introducing-FrontierCS-2/images/pir-bytes.png)

> 图解：QuarterPIR 在 6,700 万条记录下每次查询的字节数。空心点表示该运行未通过任务。

**硬件优先队列的两个更快时钟。** BBQ 是一个用于数据包调度的 FPGA 优先队列。Gemini 4 Argon 保留内存布局，但在读取还在途中时就完成「写后读」检查；Claude Opus 5.5 则把每个计数器移入寄存器，每个周期更新整棵树的同一层——最高达到参考实现每秒操作数的 1.84 倍，Argon 在相同内存下为 1.56 倍。代价是：Opus 的电路属于最大的那一批，而最终分数并不为面积计价。

![bbq-speed.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Delete-the-Paper-Beat-the-Authors-Introducing-FrontierCS-2/images/bbq-speed.png)

> 图解：BBQ 按树规模给出的每秒操作数（人类参考的倍数）。绿色为 Gemini 4 Argon，橙色为 Claude Opus 5.5。

**没有模型能打败的基线。** SVG-EAR 上无人通过。GPT-6 Astra 最接近：它直接测量注意力误差而不是预测误差，在误差界内选每个头的最小预算，还顺手修掉了论文遗留的一个质心估计偏差。它在每条视频上都更快，平均也更接近全注意力——但仍然有两条视频的画质没达标，48 项检查过了 43 项。这个任务的瓶颈从来不是速度，而是画质区间。

![svgear-time-psnr.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Delete-the-Paper-Beat-the-Authors-Introducing-FrontierCS-2/images/svgear-time-psnr.png)

> 图解：SVG-EAR 在 12 条隐藏视频上的平均 PSNR 对单条视频平均耗时。没有任何运行通过。

![svgear-checks-astra.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Delete-the-Paper-Beat-the-Authors-Introducing-FrontierCS-2/images/svgear-checks-astra.png)

> 图解：GPT-6 Astra 在 SVG-EAR 上的 48 项检查：43 项通过，失分集中在两条 Wan 2.1 视频。

## 这些指标还缺什么

这些案例研究也是一种坦白。通过/不通过这一位，分不清「字节数减少 27%」和「勉强减少一点」的区别——在 QuarterPIR 上，GPT-6.1 Sol 的得分其实略高于 Muse Wonder，但节省量小得多。BBQ 的最终分数奖励速度、无视电路面积。SVG-EAR 上，一个平均表现更好的运行栽在两条视频上。团队认为，这类基准应当在通过与否旁边同时报告这些附加成本，而带诚实置信区间的 FCI 是比任何单一平均分更好的总结方式。

## 自己跑、上榜、一起扩展

- **自己跑。** 全部 48 个任务、评估器和评审器已公开在 github.com/FrontierCS/FrontierCS-2，可安装到你自己的 AWS 账户；GPU 任务还会用到 Modal，任何 OpenAI 兼容的模型端点都能接入。
- **算清成本。** 用 Claude Opus 5.5 跑完整 48 个任务评估，大约需要 1,000 美元 API 费、300 美元 GPU 时间和 100 美元 CPU 时间。
- **上榜。** 把逐任务分数发到 qmang@berkeley.edu 和 wenhao.chai@princeton.edu。
- **检查每次运行。** 完整轨迹在 Hugging Face 和 Kaggle 基准页面上。
- **私有集在路上。** 公开 48 题之外，团队还持有 100 多个私有任务，稍后公布，让基准始终跑在数据污染前面。

## 小结

FrontierCS 2 把「智能体能不能做研发」这个问题，从解谜换成了接手真实论文代码库、在作者自己的代码和工作负载上反超原作。目前最好的证据是：Claude Opus 5.5 通过 58% 的任务，但三分之一任务无人能过，任务难度中位数恰好卡在最强智能体附近——头部空间还在，但留给基准本身升级的难度也在。如果你关心智能体的真实研发能力，值得去跑一遍它的 48 个公开任务，或者直接翻 Hugging Face 上的完整轨迹；如果你做基准评测，「逐指标逐工作负载才算通过」的严格判据和按预算重排的榜单，都是可以直接借用的设计。

> 本文参考自 [Delete the Paper, Beat the Authors: Introducing FrontierCS 2](http://bair.berkeley.edu/blog/2026/12/02/fcs2/)