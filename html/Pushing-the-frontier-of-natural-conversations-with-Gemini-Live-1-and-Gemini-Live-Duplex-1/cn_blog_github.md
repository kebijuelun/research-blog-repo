# Gemini Live：同时听说看，让实时对话不再轮流等待

![Gemini Live 1 与 Gemini Live Duplex 1](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Pushing-the-frontier-of-natural-conversations-with-Gemini-Live-1-and-Gemini-Live-Duplex-1/images/gemini-live-duplex-1-and-gemini-.width-2200.format-webp_PnZaNLM.webp)

语音 AI 的响应即使已经很快，只要仍遵循“你说完，我再回答”的固定轮次，交流就可能很别扭：模型讲话时，你插一句“对”或“明白了”，它却立刻停下；你一边展示画面一边思考，它又要等你说完才能继续处理。

Google DeepMind 新发布的 Gemini Live Duplex 1 针对的正是这个问题。它能同时看、听、说，把用户的视频、用户的语音和模型自己的语音放进并行持续的流中。与其一同推出的 Gemini Live 1 则走另一条路线：面向全球规模化运行的语音代理，加强多语言任务执行、声音质量和长时间会话的成本控制。

## 两款模型，分别解决协作感与生产部署

两款模型共享升级自 Gemini 4 Live 的基础能力，包括更温暖、自然、富有表现力的声音，以及实时视频和屏幕理解，但用途并不相同。

Gemini Live Duplex 1 是 Google DeepMind 的首个全双工模型，定位为实时协作者：持续倾听，在合适时插话，并对用户展示的内容即时作出反应。它主要针对英语优化，支持 2000 多种声音。Gemini Live 1 是生产级实时对话模型的下一代版本，覆盖 70 多种语言和 2000 多种声音，重点改善多语言任务完成率，以及执行多步工具调用时的讲述流畅度。

两款模型均已登陆 Google AI Studio，并可通过 Live Interactions API 构建应用；Gemini Live 1 也正在移动端 Gemini 应用的 Gemini Live 中推出。

在 Artificial Analysis Speech-to-Speech Index 上，Gemini Live Duplex 1 首次进入榜单便位列综合第一，Gemini Live 1 位列第三。该指数从任务完成、推理和人类偏好等维度评价音频对话模型。

![Artificial Analysis Speech-to-Speech Index 评测表](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Pushing-the-frontier-of-natural-conversations-with-Gemini-Live-1-and-Gemini-Live-Duplex-1/images/gemini-live-duplex-1-gemini-liv.height-1210.format-webp.webp)

> 图解：Artificial Analysis Speech-to-Speech Index 综合比较音频对话模型的推理、任务完成和用户偏好，两款新模型的综合排名分别为第一和第三。

Gemini Live Duplex 1 还在对话质量与任务完成率的帕累托（Pareto）前沿上取得领先位置。这意味着，它没有只用讨人喜欢的声音换取偏好分数，而是在人类偏好较高时仍保持较强的任务准确率。

![Tau 2.0 英语任务准确率与 Arena Elo 人类偏好的散点图](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Pushing-the-frontier-of-natural-conversations-with-Gemini-Live-1-and-Gemini-Live-Duplex-1/images/gemini-live-duplex-1-gemini-liv.height-1210.format-webp_VNu9For.webp)

> 图解：横纵轴分别对应 Tau 2.0（英语）任务准确率与 Arena Elo 人类偏好，越靠近右上方，意味着两项表现的组合越好。

在 Hume Real World VoiceEQ 总榜上，两款模型也处于领先位置。这个榜单关注的不是理想条件下的一句回答，而是模型在困难、对抗性对话中能否维持声音自然度和对话质量。

![Hume Real World VoiceEQ 人工评测结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Pushing-the-frontier-of-natural-conversations-with-Gemini-Live-1-and-Gemini-Live-Duplex-1/images/gemini-live-duplex-1-gemini-liv.height-1210.format-webp_5bfWDcM.webp)

> 图解：Hume Real World VoiceEQ 采用 1 至 5 分制，综合声音自然度、表达稳健性、问题引导、情绪理解和情绪契合五个对话因素；图中为人工评测的总体均值。

## 全双工改变的是对话规则

传统轮流式交互把对话切成一段段请求和回复。Gemini Live Duplex 1 则允许双方共享“发言空间”：用户可以边想边说、在句子中间停顿，也可以用简短附和回应，而不必担心打断模型思路；需要改变方向时，仍能迅速把话题拉回来。

它还会表现出主动倾听。用户讲话时，模型可以用“嗯哼”“对”或短促的笑声表示自己在跟随，并在出现合适间隙时加入讨论。这种打断是双向的：用户能随时引导模型，模型也能在发现错误时插入提醒，在辩论中提出反对意见，或在头脑风暴中即时回应。

Google DeepMind 展示的“点评”和“辩论”例子分别强调了这两种能力。前者中，模型一边用简短的倾听提示跟随用户，一边即时给出批评和反驳；后者中，它要跟上快速轮换的发言，并在用户的即时反应中保持对话连贯。这些演示说明的是交互方式的变化，而不只是缩短一次回复的等待时间。

Full-Duplex-Bench v1.5 为这类能力提供了更直接的测试。Gemini Live Duplex 1 在用户打断、倾听反馈、背景语音和旁支对话四项任务上取得 88.4% 的平均成绩，位列该榜单第一。

![Full-Duplex-Bench v1.5 交互能力评测](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Pushing-the-frontier-of-natural-conversations-with-Gemini-Live-1-and-Gemini-Live-Duplex-1/images/gemini-live-duplex-1__benchmark_.width-2000.format-webp.webp)

> 图解：88.4% 是 Full-Duplex-Bench v1.5 四项任务的平均值，覆盖用户打断、倾听反馈、背景语音和旁支对话，反映模型处理重叠语音与对话干扰的能力。

## 说话时继续看，视频理解才跟得上交流

全双工音频只是其中一层。两款 Gemini Live 模型在获得权限后都能查看摄像头和屏幕，Gemini Live Duplex 1 进一步实现了说话时继续观看，不必为了生成语音暂停视觉输入。

其内部把输入音频、实时视频和模型自己的输出语音编织成一条连续流。可以把它理解成三条并行的轨道：你的视频、你的音频和 Gemini 的音频同时向前推进。因此，模型能够在讲话时发现画面中的错误、给出倾听反馈，并在用户改变方向时立即让出发言权。

团队用实时猜画展示了这个过程。海盗船素描逐渐成形时，模型一边说话一边更新猜测；另一幅“苹果树下的人”的素描展开时，它持续连接新出现的线索，最终猜出艾萨克·牛顿。重点不在猜谜本身，而在于视觉线索出现时，模型无需等待下一轮对话就能吸收它们。

现有全双工评测大多只测音频，实时视频能力仍缺少统一衡量方式。为此，团队同时发布了 LiveAV-Bench，把实时音频和视频对话放在一起测试：视频持续传输时，口语轮次与打断处理是否仍然有效；模型能否进行实时视觉问答、理解屏幕，并随着场景变化减少视觉幻觉。

![LiveAV-Bench 实时音视频评测结果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Pushing-the-frontier-of-natural-conversations-with-Gemini-Live-1-and-Gemini-Live-Duplex-1/images/gemini-live-duplex-1-gemini-live.width-2000.format-webp.webp)

> 图解：LiveAV-Bench 在实时视频流存在时，综合评价对话自然度、响应速度和视觉智能，用来补足只测音频的全双工基准。

## Gemini Live 1 把重点放在真实任务与规模成本

如果说 Duplex 1 在探索更接近人与人的协作方式，Gemini Live 1 回应的则是开发者已经遇到的生产问题：声音能否在长对话中保持稳定，调用工具时能否避免冷场，多语言任务能否可靠完成，以及长会话是否用得起。

团队表示，Gemini Live 1 的实时对话声音质量已接近其文本转语音模型，声音更温暖、清晰，并能在长时间交流中保持一致。执行多步函数调用时，它会更自然地讲述进展，让对话继续推进，减少反复说“让我帮你查一下”这类填充语。

多语言任务执行的提升有更明确的数字：在 Sierra Tau-Bench 3.0 Voice 上，Gemini Live 1 的任务完成率达到 88.0%，上一代为 79.2%。这个结果被团队用于说明其跨语言语音代理能力的提升，适用范围则是该基准所覆盖的任务。

![Sierra Tau-Bench 3.0 Voice 多语言任务完成率](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Pushing-the-frontier-of-natural-conversations-with-Gemini-Live-1-and-Gemini-Live-Duplex-1/images/gemini-live-1__benchmark__sierra.width-2000.format-webp.webp)

> 图解：Gemini Live 1 在 Sierra Tau-Bench 3.0 Voice 上的任务完成率为 88.0%，高于上一代模型的 79.2%，提升幅度为 8.8 个百分点。

两款模型还都支持隐式上下文缓存，缓存输入 token 享有 95% 的费用折扣。对于需要保留长上下文的多轮语音代理，这项能力直接作用于重复使用的输入上下文，有助于控制长会话成本。

在 Gemini 应用中，Gemini Live 1 还带来了更流畅的任务处理体验：模型可以依据用户展示的内容采取行动，在挂断后完成工作，并一次处理多项待办。这里的关键是异步执行，用户不必让每项任务都占满一段实时对话。

## 持续音视频交互，也需要新的安全处理

同时听、说、看会带来传统轮流式语音之外的安全问题。例如，主动倾听中的简短附和可能被理解为认可有害内容；持续输入的音视频流，也要求安全监测实时运行。Google DeepMind 表示，团队已针对连续交互调整安全评估与防护机制。

Gemini Live Duplex 1 和 Gemini Live 1 输出的每条音频流都会带有不可感知的 SynthID 水印，帮助识别音频是否由 AI 生成。更完整的评估、防护和安全测试细节则收录在两款模型的模型卡中。

开发者现在可以在 Google AI Studio 中测试模型。Duplex 1 适合用来压力测试一个尚未成熟的方案、进行口头辩论或共享屏幕获取实时反馈；通过 Live Interactions API 的 `gemini-live-duplex-1`，可基于 WebRTC 和 WebSocket 构建应用，并使用异步工具调用与 Google Search 接地。生产语音代理可通过 Google AI Studio 和 Gemini API 中的 `gemini-live-1` 升级，Agora、Fishjam、LiveKit、Pipecat、Stream Agents 和 Vercel 也已集成 Gemini Live API，提供实时媒体流基础设施。

回到开头那个插一句“对”就打断模型的问题，Gemini Live Duplex 1 的改进不是让回答再快一点，而是让听、说、看可以同时进行。需要实时讨论、辩论或视觉协作的开发者，值得优先测试它；面向多语言、大规模任务执行的团队，则更应关注 Gemini Live 1 的任务完成率和缓存成本。现有证据包括公开榜单、团队演示与新基准，Duplex 1 目前主要针对英语优化，实际采用时仍需用自己的语言、工具和干扰环境验证表现。

> 本文参考自 [Pushing the frontier of natural conversations with Gemini Live 1 and Gemini Live Duplex 1](https://deepmind.google/blog/introducing-gemini-live-duplex-1-and-gemini-live-1/)