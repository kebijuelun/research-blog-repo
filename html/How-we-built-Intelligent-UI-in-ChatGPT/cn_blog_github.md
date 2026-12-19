# Intelligent UI：让 ChatGPT 为每个回答生成原生界面

过去四年里，ChatGPT 的回答几乎一直是文字。模型越来越能理解复杂问题、替人做事，但回答格式本身成了瓶颈：一个理解了复杂概念的模型，应该能画出一张图让人看明白；一个明白你想做什么的模型，应该能直接搭出帮你行动的工具。2026 年 12 月 18 日，OpenAI 工程师 Andrew Chen 和 Ethan Kay 发表文章，介绍了他们为此开发的系统 Intelligent UI：ChatGPT 不再只输出 Markdown 文本，而是能为每个回答量身生成界面，同时保持聊天应有的速度和原生质感。

团队没有选用现成方案，而是从头设计了新的响应格式，并配套了服务器端编译器、客户端运行时和各平台的原生渲染器。按作者的说法，这是 ChatGPT 自发布以来对响应系统最大的一批改动。

![ChatGPT 回答的多种呈现形态](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/figure-1.svg)

> 图解：同一条面包配方问题，Intelligent UI 可以以表格、步骤卡片等多种形态呈现回答。

以面包配方为例，除了文字步骤，回答还可以把原料和用量整理成下面这样的结构化表格：

| 原料 | 用量 |
| --- | --- |
| Bread flour（高筋面粉） | 525 g |
| Water（水） | 315 g |
| Salt（盐） | 14 g |

## 为什么 Markdown、HTML 和预制卡片都不够

ChatGPT 头几年用 Markdown 作为默认格式是合理的：它紧凑、省 token、语法简单到可以边生成边渲染，而且预训练数据里满是 Markdown，模型本来就很会写。但 Markdown 只能表达文字和基础排版。团队尝试过两条熟悉的增强路线，都遇到了难以绕开的限制。

第一条路是让模型直接写 HTML。模型本来就会写，浏览器和移动端 WebView 也能直接显示，看似零成本，但作者报告了两个硬问题。一是生成慢：哪怕是一个很小的内嵌界面，光是描述布局、样式和行为就要消耗大量 token，团队只好把 HTML 留给“可以放着等结果”的任务。二是移动端体验差：HTML 必须在 WebView 里渲染，多个 WebView 同时打开时应用有时会崩溃；即便显示正常，看起来也像网页硬嵌进对话里，和 ChatGPT 的接缝一眼可见。因此 HTML 最终只保留给一次性小应用、建站和某些内嵌图表，没法放在每条回答的必经路径上。

第二条路是预制答案卡片：团队提前设计好卡片，模型只用几个 token 填参数，客户端就能渲染出精致的原生界面。天气、股价这类格式固定的请求，用卡片既快又好看。但用户的需求稍微变一点，卡片就失灵：预制天气卡片只能展示一个地点，用户想对比两个城市的天气时，ChatGPT 只能把卡片显示两次，无法并排比较。在 ChatGPT 每天数十亿条消息的体量下，用户需求的多样性远超团队能提前设计、构建和测试的卡片数量——就算全部交给 agent 代建卡片，模型还得额外判断每条请求该用哪一张。

![同一问题下预制卡片的回答效果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/figure-2.png)

![同一问题下 Intelligent UI 的回答效果](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/figure-3.png)

> 图解：同一道“对比两地天气”的问题，预制卡片只能重复堆叠（左），Intelligent UI 则生成了并排对比的界面（右）。

| 维度 | Markdown | 预制卡片 | HTML / JS | Intelligent UI |
| --- | --- | --- | --- | --- |
| 模型表达力 |  |  |  |  |
| 请求覆盖范围 |  |  |  |  |
| 响应速度 |  |  |  |  |
| 平台原生渲染 |  |  |  |  |
| 流式输出 |  |  |  |  |

> 注：原文用这张表对比四种响应格式在五个维度上的取舍，素材中单元格内容缺失，此处保留表结构，具体取舍见上下文分析。

这两条路的教训让团队明确了目标：新格式要同时具备 HTML 级别的表达力、预制卡片级别的精致度，以及日常聊天的响应速度。Intelligent UI 要做的就是三者兼得。

## 新格式：Markdown + JSX + JavaScript

新的响应格式由模型已经熟悉的三样东西组成：Markdown 负责文本，JSX 负责界面结构，JavaScript 负责交互。这套组合长得像 MDX，但组件库是 OpenAI 自己写的。

### 表达力：自研低层组件，而不是 HTML 标签

Intelligent UI 让模型用一组低层组件以 JSX 语法拼装界面。粗看像 HTML，但 `div`、`span` 换成了团队自创的 `box`、`text` 等组件，交互则用 JavaScript 配合 React 风格的状态、绑定和回调来实现。组件粒度的选择很关键：必须足够底层，模型才能拼出团队从未预想过的界面；又要足够抽象，模型不必每次从头重建整套 UI 系统的细节。JavaScript 部分同样需要足够强大的状态原语，同时对所有平台安全适用。

这套组件能覆盖的回答形态，从静态说明一直延续到可操作的交互界面：

![Intelligent UI 交互回答示例：手表测量与日落模拟器（1）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/36.jpg)

![Intelligent UI 交互回答示例：手表测量与日落模拟器（2）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/40.jpg)

![Intelligent UI 交互回答示例：手表测量与日落模拟器（3）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/44.jpg)

![Intelligent UI 交互回答示例：手表测量与日落模拟器（4）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/figure-7.png)

![Intelligent UI 交互回答示例：手表测量与日落模拟器（5）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/figure-8.png)

![Intelligent UI 交互回答示例：手表测量与日落模拟器（6）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/figure-9.png)

![Intelligent UI 交互回答示例：手表测量与日落模拟器（7）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/figure-10.png)

> 图解：同一组回答的连续界面——从量手表尺寸到日落模拟器，Intelligent UI 能为信息型查询生成表格、图示和可交互控件，而不是只给一段文字。

以测量手表尺寸为例，回答中可以把关键尺寸维度、测量方式和典型范围整理成下表，再配合图示或交互控件帮助用户理解和操作：

| 尺寸维度 | 测量方式 | 典型范围 |
| --- | --- | --- |
| Case diameter（表壳直径） | 横向测量表壳，不含表冠 | 36–44 mm |
| Lug-to-lug（表耳间距） | 从上表耳尖端到下表耳尖端 | 42–52 mm |
| Case thickness（表壳厚度） | 从表背到表镜顶部 | 8–15 mm |
| Lug width（表耳宽度） | 表带连接点内缘之间 | 18–22 mm |

### 熟悉的语法，让训练聚焦“品味”

团队试过更定制化的专用语言，最终放弃了，改用模型预训练时就见过的 Markdown、JSX 和 JavaScript，只在安全和延迟要求处做了偏离。直接收益是：训练时模型靠既有知识就能上手，团队可以把精力花在教它“什么是好的界面判断”上，而不是教一套新语法。

### 好的默认值，减少模型一次通过的决策数

工程师做界面可以跑起来看效果、调间距再发布；而 ChatGPT 的回答几秒内就开始流式输出，用户看着界面被模型一笔笔写出来，组件无法事后返工。因此团队把大量 ChatGPT 的风格内置进组件默认值：每个组件不设任何属性也要好看，单独看和组合看都要好看。默认值越完善，模型在单次生成中需要“一次写对”的决策就越少，花在样式细节上的 token 也越少。

### 省下来的 token，花在真正独特的地方

延迟和算力成本都随 token 数增长。Markdown 和组件默认值在这里各兼两职：模型预训练已覆盖 Markdown，写起来本身就很省 token；强默认值既保证了 UI 品质，又省去了描述样式的 token。省下来的额度可以花在独特的布局和交互上，让最常见的回答和布局保持快速。

### 边流式输出边可用

为了让回答能边生成边渲染，系统会自动闭合 JSX 标签和 Markdown 结构，让内容可以小块小块地送达。更关键的是交互时机的处理：在模型写的 HTML 页面里，交互代码通常排在回答末尾，用户必须等 JavaScript 全部写完才能操作；Intelligent UI 则允许模型用特殊分隔符包裹 JavaScript 块，把某个控件所需的最小代码写在它出现之前。这样用户不必等整段回答生成完，就能先操作已经出现的部分。

### HTML 作为逃生舱

有些回答超出组件库的能力范围，比如需要完整 3D 库的复杂游戏，或用 Web Audio API 的和弦探索器。这些场景下模型仍可内联写 HTML，客户端会传入 ChatGPT 的共享样式，让它看起来仍是同一个回答的一部分。

## 一次回答如何被渲染出来

Intelligent UI 给 ChatGPT 的响应栈加了三个新部件：服务器端编译器把模型输出变成 JavaScript 程序，客户端运行时在用户设备上执行程序并处理交互，平台原生渲染器把程序输出变成用户看到的界面。

![Intelligent UI 响应栈把模型输出转换为原生界面](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/figure-11.svg)

> 图解：模型输出经过服务器编译器、客户端运行时、平台原生渲染器三级流水线，最终变成界面。

### 服务器端编译器：为每条回答构建一个程序

服务器把模型的响应编译成可以在各客户端运行的 JavaScript 程序。编译环节同时服务于流式体验：JSX 开始标签一旦完整，编译器就补上隐式结束标签，客户端立刻显示该组件，哪怕模型还在写它的子内容。

编译也让异步的服务器端工作尽早启动。比如模型想在回答里放一张埃菲尔铁塔的图片，只要在对应位置写一个搜索查询标签，编译器就会在模型继续写作的同时发起图片搜索，结果就绪后回填到原位。

### 客户端运行时：沙箱、状态与交互

每个客户端自带 JavaScript 运行时，负责执行编译后的程序、维护回答的本地状态、响应用户操作。程序或状态变化时，运行时的自定义 reconciler 会算出界面哪些部分变了，只把这些更新发给渲染器重绘。

由于执行的是模型写的代码，安全性必须单独处理。如果直接在 chatgpt.com 页面上运行，代码会拥有页面本身的权限，可以改动当前回答之外的内容。因此运行时把它放进隔离沙箱：沙箱中的代码只能通过有限 API 执行动作，把安全的 UI 更新经由运行时转给渲染器应用。

![模型编写的代码在沙箱中运行（一）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/figure-12.svg)

![模型编写的代码在沙箱中运行（二）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/figure-13.svg)

> 图解：模型生成的代码在沙箱中运行，只能通过受限通道输出安全的 UI 更新。

流式场景下的状态保持是另一个难点：用户可能在回答还没生成完时就拖动滑块，下一版程序到达时滑块不能弹回初始值。运行时通过在更新之间保持组件身份和状态来解决这个问题。

### 平台原生渲染器与新的安全边界

ChatGPT 多数对话始于移动端，用户对精致度期待很高。移动端客户端把这些组件渲染为原生视图，与系统手势、动画、导航模式、浮层、地图、图片查看器等系统级体验无缝集成。

模型代码的执行能力也带来了新的攻击面：如果允许模型从运行时发起网络请求，就可能把数据送出 ChatGPT。团队的应对是用启用了 Daybreak 的模型做大规模自动化红队演练，包括尝试把合成数据传送到他们控制的蜜罐端点；凡是成功的攻击路径都会被加固，直到最强的模型也无法再得手。作者称，凭借模型的网络防御能力和持续测试，Intelligent UI 是 OpenAI 测试最充分的代码库之一，尽管它的能力面明显扩大。

![Daybreak 支持下的规模化红队测试（一）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/figure-14.svg)

![Daybreak 支持下的规模化红队测试（二）](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/How-we-built-Intelligent-UI-in-ChatGPT/images/figure-15.svg)

> 图解：Daybreak 平台用模型规模化开展红队测试，攻击成功的路径被加固后反哺下一轮测试。

性能代价则由 Codex 来消化。编译器、运行时、渲染器进入了每一条 ChatGPT 请求的必经路径，早期压测中启用它们，让服务器 CPU 用量在各工作负载上都翻了一倍以上。团队让多个 Codex agent 并行分析响应栈的不同部分，工程师在几天内落地了数十项有时相当细微的优化。到发布时，新增的 CPU 开销已被压到低个位数百分比。

## 软件形态的一次转向

Intelligent UI 指向一种可能性：软件在当下去适应用户，为每个人、每个任务、每种交互方式（文字、语音、触摸）即时生成个性化界面。

作者认为，这套系统也在改变 OpenAI 自身的产品开发方式：过去团队设计、构建、打磨一组界面供模型挑选，现在模型理解了用户的意图后可以自行设计界面；团队的工作重心转向构建“生成界面的系统”，把好的设计与工程原则教给模型，让模型在团队从未预想的场景里应用它们。

按作者的展望，随着模型进步，模型生成的界面会超过人工设计的上限，他们把 Intelligent UI 称为通往 AGI 界面的第一步。这目前是团队的愿景而非已验证的结论，但其工程路径——用模型熟悉的语法、强默认组件、服务器编译加沙箱运行时——已经为“让模型生成界面”这个命题提供了一套可复用的解法，也回应了开头的问题：在文字之外，ChatGPT 的回答可以把解释、呈现和操作合在同一个界面里，同时兼顾生成速度与原生体验。

> 本文参考自 [How we built Intelligent UI in ChatGPT](https://openai.com/index/how-we-built-intelligent-ui)