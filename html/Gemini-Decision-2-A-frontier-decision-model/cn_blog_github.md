# Gemini Decision 2：一次前向给选项打分，毫秒级无输出费

Google DeepMind 在 12 月 15 日发布了 Gemini Decision 2。在 Artificial Analysis Decision Index 榜单上，它以 79 分与现有最强模型并列第一；更明显的变化来自速度和价格组合：端到端 API 延迟降到 120–170 毫秒，价格维持每百万输入 token 0.10 美元，输出 token 不收费。据 Google 披露，内部团队和外部开发者已通过该 API 完成超过 300 亿次决策打分。

理解这个模型的价值，要先区分它和生成式模型的调用方式。生成式模型逐字写出答案，而决策模型接收文本、图片、音频、视频或 PDF，连同预设的问题一起输入，一步前向计算就直接返回每个选项的概率分数。同一份输入可以同时问几百个是非题、选择题或量表打分题，毫秒级出结果，也不用为写出的文字支付输出 token 费用。对原本需要跑几百次生成调用、再逐条解析输出的流程来说，这替换的是调用结构，而不只是换了一个更快的模型。

## 快在哪里，准在哪里

Google 报告的提升集中在五个评测方向：多步推理、256K 长上下文、量表打分、多语言理解和原生多模态任务。它们恰好对应决策类 API 最常见的需求：既要读得懂一份长材料，又要对材料中的细节给出带置信度的判断。

![Gemini Decision 2 在 Artificial Analysis Decision Index 等基准上的表现](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Gemini-Decision-2-A-frontier-decision-model/images/gemini-decision-2__table__light_.width-2000.format-webp.webp)

上图是官方公布的基准对比。Gemini Decision 2 在 Artificial Analysis Decision Index 上以 79 分并列第一，在多步推理、256K 长上下文、量表打分、多语言和多模态任务上的提升最明显，其余各列的具体数值以原表为准。

不过，这个“并列第一”有明确的适用范围：79 分来自 Google 公布的 Artificial Analysis 决策专用榜单成绩，衡量的是决策能力，而非通用聊天能力。判断该不该用，更直接的依据是下面这几类实际任务。

## 哪些实际任务受益最大

官方列出的受益场景主要有五类：

1. **长文档与多轮对话历史评估**：单次请求最长支持 256K token，可以一次性对一份合同、一叠 PDF 或一段智能体历史跑几十条合规与量表检查，无需拆成多次调用。
2. **图片与视频判断**：视觉 grounding 和视频理解的提升，让智能体能在点击前确认屏幕状态，也可以直接对视频帧打分。官方演示里，系统对一段视频并行执行 10 项“画面里有没有红色汽车”的是非检查，9.7 秒内完成 2330 次打分，最终 10 项全部通过；另一个演示在不到 1 秒内扫完 100 份 PDF 协议，标出 97 份已签署、3 份未签署，并逐份指出缺少的供应商签名。这些数字来自 Google 的演示，并非第三方复测。
3. **知识密集任务**：官方提到 AA-Omniscience-Decision 和 MMLU-Pro 上分数更高，用途是快速批改技术内容、给复杂查询分流。
4. **智能体路由与工具选择**：判断什么时候该调工具、什么时候转给更快的 Gemini 模型、什么时候升级到深度推理。
5. **检索与商品重排**：在单次请求里对检索结果或商品候选重新排序，接入搜索和 RAG 管线。

这种“一次前向、多个问题”的设计，在调用方式上也很直接。下面这段 Python 代码对同一个视频同时问三类问题：`has_fire` 是非题、`format` 是三选一分类、`action_intensity` 是 0 到 1 的量表打分，一次 `decisions.create` 调用全部返回：

```python
from google import genai


client = genai.Client(http_options={"api_version": "v1beta"})


result = client.decisions.create(
    model="gemini-decision-2",
    input=[
        {
            "type": "video",
            "uri": "https://storage.googleapis.com/generativeai-downloads/videos/ForBiggerBlazes.mp4",
            "mime_type": "video/mp4",
            "resolution": "low",
        },
    ],
    questions={
        "has_fire": {
            "type": "noul",
            "instructions": "Does the video show fire or flames?",
        },
        "format": {
            "type": "choice",
            "instructions": "Classify the video format.",
            "criteria": {
                "advertisement": "Product ad or commercial.",
                "tutorial": "How-to guide or walkthrough.",
                "news": "News report or interview.",
            },
        },
        "action_intensity": {
            "type": "score",
            "instructions": "Rate the visual action intensity of the clip.",
            "criteria": [
                "Calm scene with minimal motion.",
                "Moderate movement or cuts.",
                "Fast-paced action with dramatic effects.",
            ],
        },
    },
)


print("has_fire:", round(result.answers["has_fire"].noul, 2))
print("format:", result.answers["format"].choice)
intensity = result.answers["action_intensity"]
print(f"intensity={intensity.score:.2f} confidence={intensity.confidence:.2f}")
```

计费结构也配合了这种设计：共享的同一份输入无论叠加多少问题，都只按一次请求计费；输出 token 为零费用，也没有会变动的 thinking token 账单。对需要反复批量提问的负载，成本和延迟都比生成式方案更可控。

## Google 内部和早期用户怎么用

Google 内部最有代表性的两个落地案例来自推荐和检索系统。YouTube 用 Decisions API 大规模评估推荐系统的内容质量信号，据官方介绍，经过校准的概率分数比生成式调用更快也更准。Google Shopping 的检索团队把一条包含 10 多条质量偏好的长指令压成一个决策——“这个报价对买家好不好”，用来优先选出可靠、价格有竞争力的商品，避开运费高或总价高的 listing。这两个场景的共同点是判断目标明确、可以写成是非或选择题，且调用量巨大，正是决策模型的适用区间。

通过 Google AI Studio 的 Early Access Program 和 Gemini for business 接入的早期用户，用法也集中在三类：

- 在长而混杂的材料（聊天记录、邮件、手机照片、多页 PDF）上并行跑策略与分诊检查，用置信度自动清掉明显不匹配的条目，减少人工复核。
- 直接从音频给客服通话打质量分、标合规风险并分流，省掉单独的语音转文字环节。官方示例 Call Router 就属于这一类：对来电支持音频按 Billing、IT、Shipping、Sales 做一次前向分类，无需先跑语音识别。
- 用图片和视频做问题严重度分级，压低误报率。

## 谁该试，注意什么

如果业务里有大量“看一眼材料然后选个答案”的判断——内容审核、文档合规、通话质检、检索重排、工具路由——而且目前还在用生成式调用加输出解析来拼凑流程，Gemini Decision 2 值得直接试。Google AI Studio 有免费档位可以用于原型验证，已有用户把模型名改成 `gemini-decision-2` 并按迁移指南调整即可。框架方面，它兼容 OpenRouter、LangChain、Vercel、LiteLLM、Pydantic AI、Pipecat、LiveKit 和 OpenCode。

决定采用前，有两点限制需要说清楚。第一，文中所有分数和演示数字都来自 Google 自己的报告与演示，无论是 79 分并列第一、120–170 毫秒延迟，还是 9.7 秒完成 2330 次打分，目前都尚未见第三方复测。第二，决策模型有明确的适用边界：它回答的是预先写好的问题，不做开放式生成。如果任务目标无法改写成是非、选择或量表打分，它帮不上忙。

> 本文参考自 [Gemini Decision 2: A frontier decision model](https://deepmind.google/blog/gemini-decision-2-a-frontier-decision-model/)