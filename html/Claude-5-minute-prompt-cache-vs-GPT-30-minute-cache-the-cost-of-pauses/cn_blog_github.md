# Prompt Cache：5 分钟缓存对 30 分钟，暂停账单差 34 倍

想象一个开发者端着咖啡离开工位 8 分钟，回来时一个 21 万 token 的 Claude Opus 5.5 会话，刚刚把一笔 0.04 美元的缓存读取变成了 1.05 美元的缓存重写。在 Requesty 统计的 30 天生产数据里，这类 5 到 30 分钟的暂停在 Opus 5.5 上有 81% 的概率触发全量重写。

这不是个别现象。2026 年 10 月 24 日到 11 月 22 日的 30 天里，Claude Code、OpenCode、Codex、Pi、Kilo 这些编程 Agent 的 Claude 账单中，有 23.1% 花在了重建因开发者离开而过期的提示缓存上；同一批工具、同一时间窗口内，GPT 模型的这一数字是 9.3%。差距的来源既不是模型能力，也不是开发者习惯，而是定价表上一行很少被注意的参数：缓存的默认存活时间（TTL）。

## 定价表上缺的那一行

要理解一个计时器为什么会改变编程 Agent 的经济账，先看一次会话是怎么跑起来的。第一轮，Agent 发送系统提示、工具定义和你的第一条消息；到第二十轮，它会把这些全部再发一遍，外加十九轮的工具输出和 diff。没有提示缓存时，每一轮都要为整个不断增长的输入前缀付全价；有了缓存，新 token 只需付一次 1.25 倍输入价写入缓存，之后每轮以 0.05 倍读取。在生产环境中，这把 Claude 编程账单压到了标价的 16.7%（节省 83%）。

Agent 自己循环跑测试、改文件时，请求每隔几秒到达一次。两家厂商的规则一样：每次缓存读取都会重置计时器，前缀一直保持热乎，你可以反复付 0.05 倍。

账单在 Agent 停下来等你的时候跳变。如果你花 8 分钟看 diff 或冲咖啡，Claude 的 5 分钟 TTL 到期，下一轮要为整个会话前缀付 1.25 倍——是热缓存读取的 25 倍。GPT-6.1 Sol（从 GPT-5.6 起按同样的 1.25 倍收写入费，GPT-5.5 及更早版本不这样）此时计时器上还剩 22 分钟，仍以 0.05 倍提供读取。而大多数编程工具从不主动选用 Claude 的 1 小时选项（写入 2.0 倍）：在这 30 天窗口里，OpenCode 发出的 Claude 大额写入中 0% 使用 1 小时 TTL，Claude Code 在多数路由上只有 2% 到 10% 用了 1 小时。

|  | Claude Opus 5.5 / Sonnet 5.5 | GPT-6.1 Sol |
| --- | --- | --- |
| 缓存读取 | 0.05x 输入 | 0.05x 输入 |
| 缓存写入（默认） | 1.25x 输入 | 1.25x 输入 |
| 默认 TTL | 5 分钟 | 30 分钟（下限） |
| 更长 TTL 选项 | 1 小时，写入 2.0x | 12 小时，写入 2.5x（Responses API） |
| 读取刷新计时器 | 是 | 是 |

两家对当前模型收取的每 token 缓存倍率完全相同，唯一的分裂点是默认 TTL。定价表从不写这一行，但它直接决定账单。

## 5 分钟的悬崖对 30 分钟的悬崖

原文统计了“延续上一轮对话的请求中，至少 90% 的前缀提示从缓存命中”的比例，并按距上一次请求的间隔时长绘图，两家厂商画出两道位置截然不同的悬崖。

![01-cache-survival.webp](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Claude-5-minute-prompt-cache-vs-GPT-30-minute-cache-the-cost-of-pauses/images/01-cache-survival.webp)

> 图解：横轴是距上次请求的间隔，纵轴是前缀缓存全命中率。Anthropic API 的命中率在 4:45 到 5:00 还维持在 98.4%，到 5:15 至 5:30 跌到 6.5%；Vertex 走势一致（92.2% 跌到 5.0%）。GPT-6.1 Sol 在 Azure 上直到 27 至 29 分钟仍保持 95.8%，在 29 至 31 分钟处降到 52.5%，31 至 33 分钟跌到 1.9%，与 OpenAI 文档写的 30 分钟下限吻合。

各云厂商的时钟细节略有差别。Bedrock 同样跑 5 分钟 TTL，但时钟更友好：按请求开始时间（start-to-start）测量，第 5 分钟命中率只降到 54.6%；按“上一次响应结束到下一次请求开始”测量，则从 4:45 至 5:00 的 91.3% 干净地跌到 5:00 至 5:15 的 2.5%。Anthropic 和 Vertex 在请求开始时启动计时器，所以慢的推理轮会吃掉你的 5 分钟——运行超过 5 分钟的轮次会让自己缓存过期，目前占输入花费的 0.19%。

原文还用全新会话和随机提示做了两侧实测。暂停 12 分钟后，GPT-6.1 Sol 在 OpenAI 直连和 Azure 瑞典中部都完整读到了前缀，到 40 分钟才未命中；而暂停 12 至 13.5 分钟后，所有测试过的 Claude 路由（Anthropic API、Bedrock、Vertex）都已逐出缓存并按全量重写计费。

会不会是开发者行为或工具差异造成的？原文排除了这一点。两家模型在超过 5 分钟的暂停发生频率上几乎完全一致：

| 会话时长 | Claude 每会话超 5 分钟暂停次数 | GPT 每会话超 5 分钟暂停次数 |
| --- | --- | --- |
| 15 到 60 分钟 | 1.1 | 1.1 |
| 1 到 4 小时 | 3.3 | 3.3 |
| 4 到 24 小时 | 5.9 | 5.9 |
| 超过 24 小时 | 13.9 | 13.2 |

把比较限定在一个两家都有持久会话 ID 的工具（OpenCode）里，结果更干净：暂停重建占 Claude 账单的 30.6%，GPT 只有 11.3%。在超过 30 分钟的暂停上，OpenCode 在两个模型上损失比例完全相同（30 到 60 分钟 3.7%，超过 1 小时 6.7%）。全部差异来自 5 到 30 分钟的暂停：Claude 20.2%，GPT 0.9%。

## 第 5 到 10 分钟，比隔夜休息更烧钱

多数工程师以为大额缓存未命中发生在合上电脑过夜、第二天早上恢复会话的时候。生产数据说的是反面。

| 离开时长 | Claude 未命中率 | Claude 账单损失占比 | GPT 未命中率 | GPT 账单损失占比 |
| --- | --- | --- | --- | --- |
| 5 到 10 分钟 | 77% | 8.0% | 4% | 0.4% |
| 10 到 15 分钟 | 81% | 3.5% | 4% | 0.2% |
| 15 到 30 分钟 | 81% | 3.8% | 6% | 0.2% |
| 30 到 60 分钟 | 82% | 2.6% | 94% | 3.5% |
| 1 到 6 小时 | 87% | 2.8% | 96% | 2.8% |
| 6 到 24 小时 | 88% | 1.5% | 98% | 1.4% |
| 超过 24 小时 | 87% | 0.9% | 96% | 0.7% |
| 合计（超 5 分钟） |  | 23.1% |  | 9.3% |

![02-loss-by-break-length.webp](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Claude-5-minute-prompt-cache-vs-GPT-30-minute-cache-the-cost-of-pauses/images/02-loss-by-break-length.webp)

> 图解：按暂停时长分桶的账单损失。Claude 的损失集中在 5 到 30 分钟区间，其中 5 到 10 分钟这一档单独就占 8.0%；GPT 的损失则分布在各时长段，且数值低得多。

在 Claude 上，5 到 10 分钟的暂停吃掉整个编程账单的 8.0%——仅这五分钟切片就比所有超过 1 小时的休息加起来（5.3%）还贵。将近一半的 Claude 暂停损失发生在上一条消息后 15 分钟内，三分之二发生在 30 分钟内（占账单 15.2%，GPT 为 0.8%）。一旦暂停超过 30 分钟，两家缓存都已失效，两条曲线收敛：Claude 7.8%，GPT 8.5%。

原文把两家各自的真实会话在不同缓存寿命下回放（提示、间隔、读取倍率保持不变，间隔超过 TTL 即假设按 1.25 倍重建），两个模型族塌缩到同一条线上：

| 会话 | 5 分钟缓存 | 10 分钟缓存 | 15 分钟缓存 | 30 分钟缓存 | 60 分钟缓存 |
| --- | --- | --- | --- | --- | --- |
| Claude 编程会话 | 27.5% | 17.1% | 13.1% | 8.7% | 5.7% |
| GPT 编程会话 | 35.6% | 20.7% | 14.9% | 8.7% | 5.0% |

![03-swap-the-ttl.webp](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Claude-5-minute-prompt-cache-vs-GPT-30-minute-cache-the-cost-of-pauses/images/03-swap-the-ttl.webp)

> 图解：同一批会话在不同 TTL 假设下的损失回放。给 Claude 换上 30 分钟默认 TTL，损失降到 8.7%，与 GPT 的 8.7% 完全一致；反过来把 GPT 放到 5 分钟缓存上，损失跳到 35.6%——因为输入 token 在 GPT 编程账单中占比更高。

换句话说，这个 14 个百分点的账单差距几乎完全可以用一个参数解释。需要说明的是，这是回放估计：它假设超过 TTL 的每一轮都未命中，且忽略了已在用 1 小时写入的小部分流量，所以 Claude 5 分钟的回放值 27.5% 高于实测的 23.1%。

这个模式在数据集中几乎每个团队身上都成立。在活跃编程组织（月支出 100 美元以上）中，Claude 团队因暂停损失的中位数是账单的 23.3%（四分位区间 11.1% 到 29.4%，p90 为 34.7%），GPT 团队是 7.8%（IQR 3.1% 到 14.2%）。只看 5 到 30 分钟暂停时，约 85% 的 Claude 团队损失超过账单的 5%，GPT 团队则为 0%。

## 同样 2 美元/百万 token，一次咖啡时间差 34 倍

在 Claude Opus 5.5 上，一次 5 到 30 分钟的暂停有 81% 的概率未命中，未命中时的提示中位数为 20.7 万 token，单次增加 1.06 美元写入成本（p90 为 3.09 美元），每次这种暂停的期望成本是 0.86 美元。

Opus 5.5 的标价比 GPT-6.1 Sol 高，为了对齐输入输出价格，公平的对比是 Claude Sonnet 5.5 对 GPT-6.1 Sol：两者直连标价都是每百万输入 token 2 美元、输出 10 美元，都是写入 1.25 倍、读取 0.05 倍，未命中时的提示也都约 14 万 token：

| 模型（5 到 30 分钟暂停） | 直连输入/输出价 | 未命中率 | 未命中时提示中位数 | 单次未命中中位损失 | 每次暂停期望成本 |
| --- | --- | --- | --- | --- | --- |
| Claude Opus 5.5 | $4 / $20 每 MTok | 81.0% | 207K token | $1.06 | $0.86 |
| Claude Sonnet 5.5 | $2 / $10 每 MTok | 81.2% | 140K token | $0.35 | $0.28 |
| GPT-6.1 Sol | $2 / $10 每 MTok | 2.3% | 142K token | $0.37 | $0.008 |

![04-cost-per-pause.webp](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Claude-5-minute-prompt-cache-vs-GPT-30-minute-cache-the-cost-of-pauses/images/04-cost-per-pause.webp)

> 图解：三个模型在 5 到 30 分钟暂停上的未命中率与每次暂停期望成本。Sonnet 5.5 与 GPT-6.1 Sol 单次未命中的金额几乎相同，差的是频率。

看后两行：未命中真的发生时，美元损失几乎一样（Sonnet 5.5 为 0.35 美元，GPT-6.1 Sol 为 0.37 美元）。差别在频率——Sonnet 5.5 对 5 到 30 分钟暂停的未命中率是 81.2%，GPT-6.1 Sol 是 2.3%，于是一张相同的价格表变成每次暂停 0.28 美元对 0.008 美元（不到一美分，34 倍差距）。

拉长到一个 20 个工作日的月份。原文的假设是：开发者每天暂停 4 次、每次 5 到 30 分钟（每周 20 次、每月 80 次，与 1 到 24 小时会话中实测的 3.3 到 5.9 次超 5 分钟暂停一致）。在 Sonnet 5.5 上，这相当于每席位每周约 5.70 美元（每月约 23 美元），GPT-6.1 Sol 上约每周 0.17 美元（每月约 0.66 美元）。换成 Opus 5.5，同样每天 4 次短暂停要花每周约 17 美元——每月每开发者约 69 美元，20 人工程团队每月约 1380 美元。就算把暂停频率减半到每天 2 次，20 人的 Opus 5.5 团队每月仍要为半小时以内的暂停付出约 690 美元。

团队第一天容易忽略这个问题，是因为浪费的分布位置。15 分钟以内的暂停，两家的中位损失都是 0%，且 76% 的 Claude 编程会话在 5 分钟内结束；但运行超过 1 小时的会话承载了约 80% 的总花费，计时器正是在那里复利：

| 会话时长 | Claude 中位数（p25 到 p75） | GPT 中位数（p25 到 p75） | Claude 加权 | GPT 加权 |
| --- | --- | --- | --- | --- |
| 15 到 60 分钟 | 2.4%（0% 到 20.5%） | 0.0%（0% 到 0%） | 8.2% | 1.8% |
| 1 到 4 小时 | 17.9%（5.9% 到 30.1%） | 4.3%（0% 到 18.5%） | 16.9% | 7.2% |
| 4 到 24 小时 | 22.4%（11.1% 到 34.2%） | 12.0%（5.0% 到 23.6%） | 22.1% | 10.7% |
| 超过 24 小时 | 27.7%（14.9% 到 40.8%） | 18.8%（8.7% 到 29.8%） | 34.0% | 20.9% |

![05-loss-by-session-length.webp](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Claude-5-minute-prompt-cache-vs-GPT-30-minute-cache-the-cost-of-pauses/images/05-loss-by-session-length.webp)

> 图解：按会话时长分桶的暂停损失。会话越长，损失占比越高，且各时长段上 Claude 均明显高于 GPT。

换算成“假设缓存永不在暂停中过期”的完美基准（$1/(1-\text{损失占比})$），Claude 的 23.1% 损失意味着你要付热缓存账单的 1.30 倍，GPT 的 9.3% 对应 1.10 倍。

## 五种修复方案实测：保活 ping 赢了

原文在真实 Claude 端点（Anthropic API、Bedrock、Vertex，覆盖 Haiku、Sonnet、Opus 5.5）上测试了五种修复，并在两个模拟器和一次队列回放中对 30 天编程流量做了验证：

| 方案 | Claude 编程账单净节省 | 主要代价 |
| --- | --- | --- |
| 自适应保活 ping（max_tokens: 0） | 净 ~8% 到 9%（毛 12% 到 14%） | 需在内存中保存最后一个请求；max_tokens: 0 有 API 限制 |
| 每个空闲主线程固定 2 次 ping | 净 ~7% 到 9% | 在短线程上浪费 ping |
| 首次暂停后冷切换到 1 小时（轮次 ≥ 10） | 净 ~5% 到 7% | 要先承受一次未命中 |
| 从第 1 轮起一律用 1 小时 | +1% 到 +10%（因模型而异） | 87% 到 89% 的会话反而更贵 |
| 热缓存中途切换到 1 小时 | ~0%（Anthropic API 和 Vertex） | 整个提示按 2.0 倍重写（实测） |

![06-what-saves-money.webp](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Claude-5-minute-prompt-cache-vs-GPT-30-minute-cache-the-cost-of-pauses/images/06-what-saves-money.webp)

> 图解：五种修复方案的净节省对比。自适应保活 ping 净节省最高，“热缓存中途切 1 小时”几乎无收益。

1 小时缓存有两个坑。从第 1 轮就开启，每次写入按 2.0 倍收费（多花 0.75 倍），87% 到 89% 的会话最终付得更多。把一个热乎的 5 分钟会话中途切到 1 小时，结果更糟：在 Anthropic API（Haiku、Sonnet、Opus 5.5）和单区域 Vertex（europe-west1）的实测中，对热 5 分钟缓存发送带 1 小时标记的新一轮，读取 0 个 token，整个提示按 2.0 倍重写。在 Anthropic API 和 Vertex 上，1 小时写入只能延续 1 小时条目（完全相同的重复请求按 5 分钟读取，不会创建 1 小时条目；AWS Bedrock 是个未记录的例外，4 次测试全部读到了 5 分钟前缀并挺过 12 分钟）。想要 1 小时缓存又不想先交税，就在 5 分钟暂停后的第一轮冷切换（净省约 5% 到 7%），或者从第 1 轮起把静态的工具和系统提示放 1 小时、消息放 5 分钟（1 小时标记必须排在 5 分钟之前，否则 HTTP 400）。

![07-live-1h-switch-test.webp](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Claude-5-minute-prompt-cache-vs-GPT-30-minute-cache-the-cost-of-pauses/images/07-live-1h-switch-test.webp)

> 图解：实测中“热缓存中途切 1 小时”的行为——Anthropic API 与 Vertex 上读取为 0、全量按 2.0 倍重写，Bedrock 为例外。

自适应保活 ping 胜过所有 1 小时方案。空闲 4.5 分钟后，把完全相同的最后一个请求体原样重发，只加 `max_tokens: 0`（并去掉 `stream: true`），发往同一个提供商、区域和凭证：

```python
def keep_alive(client, last_request: dict):
    # 保持 model、system、tools、messages、thinking、effort 完全一致
    body = {**last_request, "max_tokens": 0}
    body.pop("stream", None)  # stream: true 与 max_tokens: 0 同时出现会被拒绝
    return client.messages.create(**body)
```

在 Anthropic API（Opus 5.5）、Bedrock（eu-central-1，Opus 5.5）、Vertex（europe-west1，Sonnet 4.6）以及附带工具 schema 的实测中，都确认了 0 输出 token、100% 前缀读取，且缓存存活超过 13.5 分钟（`count_tokens` 不刷新缓存）。一次 ping 划算的条件是回归概率超过 $\text{读取}/(\text{写入}-\text{读取})$，即 Opus 5.5 和 Sonnet 5.5 上的 4.2%（0.10x 模型为 8.7%，Fable 5.2 为 2.0%）。而生产环境中回归概率随轮次上升：第 1 到 5 轮为 2.7%，第 6 到 10 轮 10.7%，第 11 到 20 轮 15.9%，第 21 到 40 轮 19.5%，第 41 到 100 轮 24.2%，100 轮以后 30.8%（每次 ping 后大致减半）。按轮次深度给 ping 设上限（前几轮 0 次，深层线程 2 到 6 次，包括工具调用之后），净省下 Claude 编程账单的约 8% 到 9%，弥合了与 GPT 那 14 个百分点差距的一半以上。

![08-keep-alive-break-even.webp](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Claude-5-minute-prompt-cache-vs-GPT-30-minute-cache-the-cost-of-pauses/images/08-keep-alive-break-even.webp)

> 图解：ping 的盈亏平衡逻辑——回归概率随轮次加深而上升，按深度封顶的 ping 调度在多数线程上划算。

有三个限制要记住。Anthropic 文档说明 `max_tokens: 0` 与 `thinking.type: "enabled"`、结构化输出（`output_config.format`）、强制 `tool_choice` 和 Message Batches 不兼容（而且改动 thinking 设置会改变缓存键，这些请求需要冷切换或从第 1 轮用 1 小时缓存）。你的框架需要把最后一个请求体保存最长约 30 分钟。开发者彻底收工后的“告别 ping”纯属浪费：回放中 43% 到 52% 的长会话在 ping 上花的比省的多，尽管整体编程支出仍下降了 8% 到 9%。

## 测量方法

原文分析了 30 天（2026 年 10 月 24 日至 11 月 22 日）内 Claude Code、OpenCode、Codex、Pi、Kilo 在 Anthropic API、Bedrock、Vertex、OpenAI、Azure 上的生产编程流量，只使用 token 与计费计数器，不涉及任何提示文本。一次“暂停未命中”定义为：间隔超过 5 分钟后的延续轮次，从缓存读取的比例低于前一个提示的 10%，按可避免的“写入减读取”成本计价；各种替换与修复方案是在这些会话上的回放，实测验证每次使用全新随机提示。

## 所以该怎么办

别再只用每 token 价格表给编程模型做基准测试。今天下午就拉出自己的用量日志，数一遍所有超过 300 秒、`cache_read_input_tokens` 跌到接近零且 `cache_creation_input_tokens` 冲到完整提示大小的延续轮次——那个数字就是你的暂停账单。

如果你在构建编程 Agent：短任务和子 Agent 留在 5 分钟缓存上，主线程在第 5 轮之后加上按轮次深度调度的 `max_tokens: 0` 保活；如果 `max_tokens: 0` 不受支持或无法保存请求状态，就在 5 分钟未命中后的第一轮冷切换到 1 小时，并且永远不要在 Anthropic API 或 Vertex 上对热 5 分钟缓存做会话中途升级。如果你在为团队评估模型：用包含真人休息的多小时真实工作日来测，因为 5 分钟的时钟会把相同的标价变成截然不同的月度账单。

最干净的解法在上游：模型厂商应当把默认缓存 TTL 印在输入输出价格旁边，把默认值向“工程师读完一个 diff 所需的时间”靠拢，或者允许 1 小时写入直接延续热 5 分钟条目，而不是按 2.0 倍整体重建。在那之前，把缓存寿命当作编程 Agent 预算里的一等条目——从开头的数据看，这一行值整个账单的 14 个百分点。

> 本文参考自 [Claude 5-minute prompt cache vs GPT 30-minute cache: the cost of pauses](https://www.requesty.ai/blog/claude-5-minute-prompt-cache)