# Qwen-SVG：用 SVG 代码统一生成图像、文字与声音

一段 9.536 秒处的单簧管华尔兹音频，在 Qwen-SVG 里被写成了一行 XML 标签：`<cosine at="9.536s" gainOffsetDb="-20" bins="50:-9"/>`。它表示这个窗口的增益偏移为 −20 dB，第 50 号频率 bin 的量化系数为 −9。整个例子用 107 行代码重建出 73,168 个音频采样点，浏览器里的 JavaScript 解码器读完这些参数，就能把声音合成出来。

图像和文字也走同一条路：哆啦A梦端起茶杯喝茶的场景里，茶杯和角色外形由 `<path>` 画出，端杯动作由 `<animateTransform>` 控制，台词字幕放在 `<text>` 里，说话声则编码在 `<cosine>` 元素中。这四样东西装进同一个 `.svg` 文件，用浏览器打开就能同时看到画面、字幕并听到声音（如果浏览器拦截自动播放，点击画面即可）。

Qwen-SVG 是通义千问团队做的一次探索：不用像素网格，也不直接输出波形，而是让模型用纯代码同时承担视觉、语言和音频的生成。团队给出的理由是，语言靠符号传递明确语义，视觉和音频通常被映射到隐空间，这些表示隐式且难以解释；代码则是一种显式、可统一、可读可改的表示。这背后对应一个具体的好处：生成结果不再是只能整体接受或重抽的黑箱样本，而是可以定位到某个部件、某段笔画、某个时间窗口去修改的对象。

![Qwen-SVG 概览](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---QwenLM-Qwen-SVG/images/68747470733a2f2f6f66617379732d7667656e2d7368616e676861692e6f-9acdd5468d.webp)

## 一张图如何拆成可编辑的部件

在 Qwen-SVG 的 CodeImage 方案里，物体由 `<path>` 和基础图形拼成，`<linearGradient>` 这类渐变负责光影和材质，`<g>` 标签按物体或部件把元素分组。团队用一张丁香花与茶杯的照片演示这种转换：路径勾勒轮廓，渐变描述花瓣和茶水的颜色变化，不透明度（opacity）表现玻璃杯的通透感。

![丁香花与茶杯的 CodeImage 表示](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---QwenLM-Qwen-SVG/images/68747470733a2f2f6f66617379732d7667656e2d7368616e676861692e6f-03a6dfdbb9.webp)

> 图解：照片被拆成轮廓路径、颜色渐变与透明度属性，按部件分组后可以直接在代码里找到并修改局部。

这种分层结构直接决定了修改的粒度。想调整茶杯的位置或花瓣的颜色，不需要重新生成整张图，改对应分组里的坐标或渐变参数即可。到了 CodeVideo，静态场景被加上时间维度：用 `<animateTransform>` 或 CSS `@keyframes` 控制物体的平移、旋转和缩放，参数与关键帧规定每个对象怎么动、什么时候动。

官方展示的蝴蝶示例把运动拆成几套独立的关键帧规则：一套管翅膀扇动，一套管身体姿态，还有一套管蝴蝶在花丛间的漂移轨迹。由于三套规则彼此独立，它们可以分别调整，最后合成一段连贯动画。

![蝴蝶飞舞的 CodeVideo 关键帧动画](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---QwenLM-Qwen-SVG/images/68747470733a2f2f6f66617379732d7667656e2d7368616e676861692e6f-48ec2ac13a.webp)

## 文字既能排版，也能按笔顺书写

CodeLanguage 同时编码文字内容与其字形，提供两种形态。第一种用 `<text>` 排版：保留字符本身，靠字体、坐标和间距控制版式。示例把英文诗《Hope is the thing with feathers》的每一行放成一个独立的 `<text>` 元素，因此诗句内容和排版位置都能直接编辑。

第二种用 `<path>` 把字写出来。在竖排书法《春晓》的示例里，每个字有自己的 `<g>` 分组，内部包含两类路径：墨迹路径定义字的轮廓，中线（median）路径按书写顺序记录每一笔的走向。后者让代码不仅存了字的形状，还存了“怎么写出来”的过程信息。

![《春晓》竖排书法的向量笔画](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---QwenLM-Qwen-SVG/images/68747470733a2f2f6f66617379732d7667656e2d7368616e676861692e6f-2d5c8cfba6.webp)

> 图解：每个汉字单独成组，墨迹路径勾勒字形轮廓，中线轨迹保留笔顺。

把这几块拼起来，就回到开头那个喝茶场景：CodeImage 负责外观，CodeVideo 负责举杯动作，CodeLanguage 负责对话字幕，CodeAudio 负责声音，四者共存在一个 SVG 文件中，由浏览器负责渲染画面，再由 JavaScript 解码音频。整个交付物就是一个文本文件，既能直接播放，也能当源码下载下来改。

![哆啦A梦喝茶的多模态单文件示例](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---QwenLM-Qwen-SVG/images/68747470733a2f2f6f66617379732d7667656e2d7368616e676861692e6f-a0c485a2b6.webp)

## 声音怎样变成频率系数

音频是这套方案里最不像 SVG 的部分，但编码思路与画曲线有明确的对应关系。CodeImage 用控制点的加权组合画出一条曲线，CodeAudio 则用加窗余弦分量的加权组合重建声音。挪动一个控制点，改变的是空间里的形状；调整一个余弦系数，改变的是时间上的一次振荡。两者的共同点是参数都被显式写了出来。

![从控制点曲线到频率分量的对应](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---QwenLM-Qwen-SVG/images/68747470733a2f2f6f66617379732d7667656e2d7368616e676861692e6f-84fc545139.webp)

具体流程上，CodeAudio 把波形切成短而相互重叠的窗口，再用 C-DCT（一种基于修正离散余弦变换 MDCT 的变换）编码各窗口的余弦系数。以示例中的普通话语音为例，采样率为 16 kHz，窗长 64 ms，帧移（hop）32 ms，也就是相邻窗口有一半重叠。

每个 `<cosine>` 元素记录一个窗口被选中的频率 bin 索引和量化系数，另外用 `<band>` 元素描述低电平噪声的背景能量包络。解码时，JavaScript 读取这些参数为每个窗口合成波形，再把相邻重叠窗口的波形叠加起来；`gainOffsetDb` 则给出该窗口相对所在块的增益偏移。

![CodeAudio 的分窗与编码过程](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---QwenLM-Qwen-SVG/images/68747470733a2f2f6f66617379732d7667656e2d7368616e676861692e6f-5570187714.webp)

下面这行代码对应示例单簧管华尔兹中的一个窗口，可以直接看到标签里存了什么：

```xml
<cosine at="9.536s" gainOffsetDb="-20" bins="50:-9"/>
```

`at` 指定窗口时间点，`bins` 用 `索引:系数` 的形式列出若干频率分量。系数与增益示意图展示的正是这种按窗口索引频率参数的写法。

![`<cosine>` 标签中的系数与增益参数](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---QwenLM-Qwen-SVG/images/68747470733a2f2f6f66617379732d7667656e2d7368616e676861692e6f-1fe2b16ccb.webp)

在官方示例页面中，解码得到的 MP3 和生成的 SVG 都可以单独下载，方便对照试听效果与检查源码。

![CodeAudio 示例的解码 MP3 与 SVG 下载界面](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/GitHub---QwenLM-Qwen-SVG/images/68747470733a2f2f6f66617379732d7667656e2d7368616e676861692e6f-cd6587c30b.webp)

## 代码统一模态的边界在哪里

团队对这件事的定位比“用代码生成内容”更远一步：他们希望把多模态世界从隐式连续信号转成结构化代码，让生成结果可读、可编辑、可组合、可执行，并与推理、工具使用和环境交互接上。原文把目标概括为从“感知逼真”走向“语义统一”，从“黑箱采样”走向“可控创作”。

不过团队自己也明确写了限制：SVG 的表现力有上限，Qwen-SVG 目前还无法覆盖真实世界的全部复杂性，这只是一次初步探索。从素材展示的示例看，成果集中在矢量风格画面、文字排版与书法、分窗音频重建这类具体演示上，原文没有给出与主流图像、视频或语音生成模型的定量对比指标。换句话说，“同一套代码承载三种模态”在工程形式上是成立的，但它生成内容的逼真度和复杂度边界，还需要更多实际使用来检验。

对于做交互式图形、可编辑排版或轻量音画合成的人来说，这个思路值得试的一点是：产物本身就是普通 SVG 文本，任何文本编辑器都能打开改，浏览器就是运行时。如果想验证开头那个喝茶场景，直接下载官方示例的 `.svg` 文件用浏览器打开即可。

> 本文参考自 [GitHub - QwenLM/Qwen-SVG](https://github.com/QwenLM/Qwen-SVG)