# Claude API 成本拆解：同单价下为何每个任务更贵

如果你正按 API 价格调用 Claude，Lukas Schwab 在《Don't Pay Claude API Rates》中提出了一个直接的问题：token 单价明明一样，为什么 Claude 每个任务的实际花费会高出对手一截？

按 Schwab 自己的说法，他原本在做一个小型基准测试，想看看 Anthropic 的模型处于什么水平，结果评测账单高得肉疼，成绩还打不过便宜一个数量级的对手，干脆把 Claude 从分析里整个删掉了。顺着这条线索，他把成本换算成“每个任务的成本”并重新画图比较，得到的答案是：OpenAI 和 Anthropic 当前的 token 单价相同，差距主要来自 Claude 完成同样工作要消耗更多 token。在他的测算里，当每个任务的预算在 \$0.25 到 \$25.00 之间时，OpenAI 模型的性价比领先；超过这个区间，Claude Fable 5.2 的得分更高，但价格要贵出数倍。

## 对数坐标藏住了什么

Schwab 用来度量智能的是 Artificial Analysis 的 Intelligence Index。这个指数把大量窄领域任务基准聚合成一个总分，通常被画成散点图：横轴是跑完整套评测面板的成本，纵轴是指数得分。

![Artificial Analysis Intelligence Index 与评测成本的关系](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Don-t-Pay-Claude-API-Rates/images/intelligence-index-cost.png)

> 图解：2026 年 12 月 15 日的散点图，横轴是评测成本（对数刻度），纵轴是 Intelligence Index 得分。每个点代表一个模型，越靠右上越贵、得分也越高；虚线为成本—智能前沿，Claude Fable 5.2 是前沿上唯一的 Anthropic 模型。

这幅图传达的信息很直白：Anthropic 的模型普遍很贵。整条成本—智能前沿（图中的虚线）上，只有 Claude Fable 5.2 一个 Anthropic 模型挂了上去，而且靠的是把总分刷到最高；其他所有 Claude 模型，都在成本、智能或两者上被别家的某个模型同时击败。

问题出在横轴的对数刻度。这是基准可视化的常见做法，好处是能把超便宜和超贵的模型塞进同一张图，坏处是掩盖了成本差距的真实形状：在对数轴上，贵 4 倍看起来只是“远一点”，但掏钱包时是实打实的四倍支出。

## 把坐标拉直之后

Schwab 的改法分三步：把成本换算成每个任务的成本（他认为这更接近普通用户挑模型的真实方式），把横轴改成线性刻度，再用色带标出每个价位段智能领先的厂商——按他的说法，签合同或买订阅时，用户先选的是厂商，而不是某个具体模型。原图支持拖拽缩放。

![线性化的每任务成本对比图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Don-t-Pay-Claude-API-Rates/images/figure-2.svg)

![各价位段领先厂商的色带标注](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Don-t-Pay-Claude-API-Rates/images/fig1.svg)

> 图解：横轴改为每个任务的成本（线性刻度），纵轴仍是 Intelligence Index。色带表示在该价格区间内智能得分最高的厂商归属。

线性刻度把差距直接摊开：如果你愿意为一次“Intelligence Index 式任务”付出 \$0.25 到 \$25.00，OpenAI 的模型每一块钱能买到最多的智能。超过这个区间之后，Claude Fable 5.2 确实比 GPT-6.3 Astra 高出 0.74 个指数分，但代价是 **4.3 倍**的价格。

一个容易忽略的细节是，OpenAI 和 Anthropic 当前的 token 单价其实完全一样：输入 \$40/百万 token、输出 \$8/百万 token。差距全部来自每个任务烧掉的 token 数——Claude 模型完成同样的工作要多用很多 token。Schwab 对此的态度很明确：他不关心 token 单价本身，如果你是在干具体的活，该盯住的指标是每个任务的成本。

## 各档位有没有更便宜的替代

作者还给出了一张对照表：针对每条 Claude 产品线最新模型的每个 effort 档位，列出更便宜且更强的替代方案。比如下次你想通过 API 调 Sonnet 5.5（high 档），他的建议是试试 GPT-6.3 Sol（max 档）——智能指数高 20 分，成本还便宜 38%。

![Claude 各 effort 档位的替代模型对照表](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Don-t-Pay-Claude-API-Rates/images/figure-4.svg)

![替代方案的分档细节](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Don-t-Pay-Claude-API-Rates/images/fig2.svg)

> 图解：按 Claude 最新模型的 effort 档位逐行列出替代选项，标注各替代模型的指数分差与成本差。

除此之外，作者还附上了一张中文模型相关的图表，原文没有对它做详细解读。读者可以结合前面的价位段分析自行对照。

![作者附上的中文模型图表](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Don-t-Pay-Claude-API-Rates/images/the-chinese-one.png)

## 这些结论的成色

Schwab 对自己的结论并不盲目自信，他列出的“可疑之处”几乎和结论一样长。

第一，样本可能不完整，价格本身也会随厂商的商业策略变动。文章里的一切数字都定格在 2026 年 12 月 15 日，下个月可能就失效。第二，竞争对手的便宜未必反映真实成本——这些模型可能被补贴压价，而 Anthropic 的定价也许才更接近推理算力的真实价格；他猜测真正的亏本拉客大户其实是各家订阅制套餐。第三，换一套指数可能得出不同结论，比如 Vals Index 对 Claude 的排名就友好得多。

对于为什么选 Intelligence Index，作者解释说他没有刻意挑选对 Anthropic 不利的基准：他本来就是在给 Claude 烧真金白银做评测时发现性价比离谱，而 Intelligence Index 恰好是他最近见过其研究人员、最先想到的那套。在他看来，广谱的综合指数比单个基准更抗“刷榜”，因为组件环境太多，针对性训练到后期反而接近正当的后训练。

他还顺带提了两个方向性的观察，并明确归为推测：随着模型（至少是其公开形态）分化出特定角色，泛泛讨论“智能”可能会让位于按角色选模型——比如把实现者、解题者、检索者专业化，甚至通过专门的强化学习套件惩罚小模型过度调查，让模型学会“该放弃就放弃”。这些判断目前没有证据支撑，只适合当开放问题留着。

## 回到开头的问题

谁在 API 价签上吃亏？按 Schwab 的测算，是所有按量付费调 Claude、又没有特殊理由的人——不是因为 Anthropic 的 token 单价更高，而是因为它的模型在每个任务上的实际 token 消耗高得不成比例。他的建议很直接：如果你的场景能由 Intelligence Index 这类广谱任务代表，每个任务 \$0.25 到 \$25 的预算区间内看 OpenAI；超过这个区间才轮到 Fable 5.2，而且要自己掂量那 0.74 个指数分值不值 4.3 倍的钱。

证据的边界同样清楚：这是一套第三方综合指数加作者自己的账单体验，不是独立审计；竞争性指数会给出不同排名；补贴和订阅的存在也让“真实成本”难以断言。此外，作者还给基准作者留了一个请求：默认用对数轴可以理解，但请让读者能切换到线性图，最好直接放出原始数据——毕竟读图的人最终是要拿它做花钱的决定。

> 本文参考自 [Don't Pay Claude API Rates](https://lukasschwab.me/blog/gen/dont-pay-claude-api-rates.html)