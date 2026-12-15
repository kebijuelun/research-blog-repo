# Skydive：用实时视频流把桌面任务提速 5 倍

2026 年 12 月 14 日，OpenAI 在 macOS 版 ChatGPT 桌面应用中推出了 Skydive。你可以直接用语音或文字告诉它要做什么，它会看着屏幕，替你点击、输入和切换应用；过程中你可以随时插话、改方向，或者直接接管鼠标。

它的速度提升不只是让光标移动得更快。在桌面软件任务基准 OSWorld 2.1 上，OpenAI 团队报告 Skydive 每个任务平均耗时约 2 分钟，而此前使用同一模型的 ChatGPT 电脑操作功能需要约 11 分钟，完成任务的速度提升了 5 倍以上，成功率则大致持平。背后的关键变化，是把过去"截一张图、想一步、再截一张图"的循环，改成持续接收整个桌面的实时视频流。

![Skydive 主视觉](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Meet-Skydive/images/figure-1.png)

> 图解：Skydive 把语音或文字指令直接转成桌面上的实时操作，用户可以在执行过程中观察、反馈并随时接管。

## 把截图循环改成实时视频流

过去的电脑操作模型通常在一个循环里工作：请求屏幕截图，把图片发给模型，执行动作，然后再截一张图看看发生了什么。每一步都要等上一轮往返结束，模型既看不清动作执行过程中的变化，也很难理解时间正在流逝。

Skydive 为此重写了整个电脑操作实现。推理栈被优化为尽可能快地向模型传输实时音频和图像，连接模型与电脑的软件也围绕速度和实时控制重新搭建。现在，Skydive 会把整个桌面的实时视频流发给模型，即使动作正在执行，模型也能持续看到屏幕；你开口说话时，声音则直接作为音频 token 流式进入模型。

这套设计来自 GPT-6 模型家族在电脑操作速度、准确性和对齐方面的改进。OpenAI 还单独测了"反应时间"——模型看到新信息后、基于所见点击所需的时间。与使用同一模型（GPT-6.1 Terra）的现有 ChatGPT 电脑操作功能相比，Skydive 在 Default 档位的反应时间快了 17 倍，在 Fastest 档位快了 26 倍。注意，17 倍和 26 倍衡量的是单次看到并响应的速度，而前面 OSWorld 2.1 上的 5 倍以上才是完整任务的端到端耗时对比。

![Skydive 实时桌面画面序列](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Meet-Skydive/images/meet-skydive-filmstrip-desktop-light.png)

> 图解：连续桌面画面让模型在动作执行期间也能看到屏幕变化，配合流式音频，把"看、听、点、改"压缩进同一个实时过程。

## 你决定方向，它处理执行

第一次使用时，点击 ChatGPT 桌面应用左下角、个人资料右侧的新图标即可进入 Skydive。之后可以通过应用内的 Skydive 图标、程序坞中的同一图标或键盘快捷键随时开启会话。

![ChatGPT 桌面应用中的 Skydive 入口](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Meet-Skydive/images/skydive-chatgpt-entry-point.png)

> 图解：Skydive 的首次使用入口位于 ChatGPT 桌面应用左下角，紧邻个人资料区域右侧。

![macOS 程序坞中的 Skydive 图标](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Meet-Skydive/images/skydive-macos-dock-hover.png)

> 图解：除了 ChatGPT 应用内入口，macOS 程序坞图标和键盘快捷键也能直接启动或结束会话。

开始工作后，打字和语音可以在同一会话中随时切换。它常常在你还没说完完整需求时，就已经开始处理第一步。你也可以调节鼠标速度：放慢便于看清光标轨迹和点击位置，加快则尽量减少等待。

Skydive 不只会操作软件，还能在屏幕上方叠加文字、绘图和标注。比如学习照片编辑工具里的图层蒙版时，它可以圈出你该点的位置；需要快速迭代时，屏幕上的文字反馈比一轮一轮语音对话更直接，连文字和背景颜色都可以让它改。

控制权始终在用户手里。你可以点屏幕上的停止按钮、连按两次 Esc，或再次按启动会话的快捷键立即退出；只要移动鼠标，用户输入就会优先于模型输入。发送消息、永久删除文件等特定动作前，它还会请求确认并暂停几秒。

## 5 倍提速，不等于可以放手不管

从基准结果看，Skydive 的优势主要是快，而不是突然变得无所不能。在 OSWorld 2.1 上，它与原有 GPT-6.1 Terra 电脑操作功能的成功率相近；作为参照，OpenAI 列出的人类完成任务时间中位数约为 1.6 小时。对已经明确知道步骤的重复性桌面工作，约 2 分钟完成一个任务确实能明显缩短等待。

但模型快，不代表整个系统都能按这个速度跑。Skydive 仍然要等应用和网页响应：页面加载慢、预览渲染久，都会拖慢实际速度；有些软件本身也会限制用户的操作频率。OSWorld 2.1 是桌面软件任务基准，约 2 分钟对 11 分钟的结果不能不加区分地套到所有外部网站上。

## 用量、隐私与开放范围

所有获得 Skydive 使用权限的用户，默认都能以 Default 模型速度运行；ChatGPT Pro 500 用户还可以选择速度更快、成本也更高的 Fastest 档位。Skydive 在执行动作或聆听时会消耗现有的 ChatGPT 和 Codex 使用额度。如果把全部额度都花在 Skydive 上，各方案每周可用时长如下：

- Pro 100：每周 5 小时
- Pro 200：每周 10 小时
- Pro 500（Default）：每周 25 小时
- Pro 500（Fastest）：每周 2.7 小时
- Business Premium：每周 5 小时

隐私方面，OpenAI 表示使用 Skydive 应用时，不会保存屏幕图像、视频或麦克风音频。不过，如果安全检查标记了潜在风险，OpenAI 可能会保留你输入或说出的文字记录、屏幕内容的文本摘要，以及 Skydive 的操作记录。为了跟上执行速度，安全系统也被重新设计为实时检查即将说出或执行的内容，必要时在动作发生前拦截。

本次发布首先面向 macOS 版 ChatGPT 桌面应用：欧洲经济区、英国和瑞士以外的所有 Pro 用户，以及全球所有 Business Premium 用户已经可以逐步使用。OpenAI 表示，这些地区的 Pro 用户和 Windows 版本将在后续跟进，Mac 用户更新到最新版桌面应用即可尝试。

如果你经常使用 macOS 处理步骤明确的桌面任务，或者希望有人一边演示一边教你用陌生软件，Skydive 的实时协作和屏幕标注最值得关注；它已经把端到端任务时间压到原来的五分之一左右，但外部应用响应、额度消耗和地区限制仍是现实约束。OpenAI 也提到无障碍创作者 Danny Kurtzman 和 Steve Way 对这类交互的期待，不过对大多数用户来说，先用低风险任务熟悉它的边界，再决定是否交给它更长的操作流程，会更稳妥。

> 本文参考自 [Meet Skydive](https://openai.com/index/meet-skydive)