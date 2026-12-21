# Gemini Live：同时听说看，让实时对话不再轮流等待

![Gemini Live 1 与 Gemini Live Duplex 1](images/gemini-live-duplex-1-and-gemini-.width-2200.format-webp_PnZaNLM.webp)

语音 AI 即使响应很快，只要仍遵循“你说完，我再回答”，交流就可能别扭：模型讲话时，你插一句“对”或“明白了”，它却立刻停下；你一边展示画面一边思考，它又要等你说完才能处理。

Google DeepMind 新发布的 Gemini Live Duplex 1 正针对这一问题，把用户视频、用户语音和模型自己的语音放进并行持续的流中。一同推出的 Gemini Live 1 则面向规模化语音代理，强化多语言任务执行、声音质量和长会话成本控制。两者共享升级自 Gemini 4 Live 的基础能力，包括更自然、富有表现力的声音，以及实时视频和屏幕理解。

## 全双工改变对话规则

Gemini Live Duplex 1 是 Google DeepMind 的首个全双工模型，主要针对英语优化，支持 2000 多种声音。它持续倾听，可用“嗯哼”“对”或短促笑声回应，也能在合适间隙插话；用户则可边想边说、句中停顿，或随时打断并改变方向。团队展示的“点评”和“辩论”例子，强调的是双方共享发言空间，而非只缩短一次回复的等待。

它还能在讲话时继续观看，不必为生成语音暂停视觉输入。在实时猜画演示中，模型随海盗船素描逐渐成形更新猜测，也能持续连接“苹果树下的人”等线索，最终猜出牛顿。关键是新视觉线索出现时，无需等待下一轮对话即可吸收。

在 Full-Duplex-Bench v1.5 的用户打断、倾听反馈、背景语音和旁支对话四项任务上，Duplex 1 平均成绩为 88.4%，位列第一。Artificial Analysis Speech-to-Speech Index 综合任务完成、推理和人类偏好，Duplex 1 首次入榜即排名第一，Gemini Live 1 排名第三。团队还发布 LiveAV-Bench，补足现有全双工评测多只看音频的不足，联合检验持续视频流中的对话、视觉问答、屏幕理解与视觉幻觉。

## Gemini Live 1 聚焦生产任务

Gemini Live 1 覆盖 70 多种语言和 2000 多种声音，重点解决长对话中的声音稳定性、工具调用时的冷场及多语言任务可靠性。团队表示，其声音质量已接近文本转语音模型；执行多步函数调用时，也会更自然地讲述进展，减少填充语。

在 Sierra Tau-Bench 3.0 Voice 上，其任务完成率由上一代的 79.2% 提升至 88.0%，增加 8.8 个百分点，结论适用于该基准覆盖的任务。两款模型均支持隐式上下文缓存，缓存输入 token 享有 95% 费用折扣，有助于控制长会话中重复使用上下文的成本。Gemini 应用中的 Live 1 还能在挂断后继续完成工作，并异步处理多项待办。

## 持续交互的安全边界

同时听、说、看也带来新问题：简短附和可能被理解为认可有害内容，持续音视频流要求安全监测实时运行。团队表示已调整安全评估与防护，两款模型输出的每条音频流均带不可感知的 SynthID 水印。

两款模型已登陆 Google AI Studio，并可通过 Live Interactions API 构建应用；Gemini Live 1 也正在移动端 Gemini 应用中推出。回到开头的打断问题，Duplex 1 的价值在于让听、说、看同时进行，适合实时讨论与视觉协作；多语言、大规模任务团队则可重点关注 Live 1。现有证据来自公开榜单、团队演示和新基准，Duplex 1 目前主要优化英语，实际采用仍需用自己的语言、工具和干扰环境验证。

> 本文参考自 [Pushing the frontier of natural conversations with Gemini Live 1 and Gemini Live Duplex 1](https://deepmind.google/blog/introducing-gemini-live-duplex-1-and-gemini-live-1/)