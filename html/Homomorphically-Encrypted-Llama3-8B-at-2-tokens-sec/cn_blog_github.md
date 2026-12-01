# Belfort：同态加密 Llama3-8B 跑出 2 tokens/sec

就在几个月前，对 80 亿参数模型做同态加密（HE）推理的业内最好水平，还是每个 token 接近 30 秒——一句几十字的回答要等上半小时。现在，Belfort 放出了一个公开演示，把同一数量级的数字翻了个面：加密状态下的 Llama3-8B 推理速度达到接近 2 tokens/sec，即每个 token 约半秒。

数学博主 Jeremy Kun 试用后写下了一篇记录。他认为这不只是 Belfort 一家公司的里程碑，也是整个 HE 社区的：密码学创新、硬件加速、软件工具链和生产部署几条战线同时推进，才把这个数字压了下来。

![My sample session of Belfort's demo, for the question 'What is FHE?'](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Homomorphically-Encrypted-Llama3-8B-at-2-tokens-sec/images/belfort-llama-fhe.webp)

> 图解：作者与 Belfort 演示的一次真实会话，提问 "What is FHE?"。回复整体连贯，但夹杂了与摩门教相关的离奇内容——这是 8B 小模型的正常水平。

## 把多 token 采样整个留在服务器上

这次演示里有一个此前没人公开展示过的能力：在 HE 下完全在服务器端完成多 token 的采样。

要理解这件事的分量，得先看之前是怎么做的。以往的做法里，服务器每生成一个 token 只产出一组加密的 logits，然后要回到客户端：解密、计算 softmax、选出下一个 token、重新加密、再上传回服务器。每一步都是一次往返，累积起来的延迟和带宽开销完全不切实际。

Belfort 设法跳过了这一整圈往返。具体怎么实现的，他们没有公开细节，作者推测是商业机密。不过 Jeremy Kun 表示可以为 Belfort 工程师和研究人员的水平背书——他本人体验的就是这个版本。

## 45 GiB 密钥换来的 caveats

演示有几个重要限制，但它们并不削弱这次成果，反而标出了行业瓶颈正在向哪里移动。

最大的限制是：公开演示不使用用户自己的密钥材料。原因很简单——要跑出这个延迟，所需的密钥材料大约有 45 GiB。即便只生成一次、上传一次，也是巨大的开销；而为每个用户的请求把各自的密钥加载进 GPU，需要预留的 GPU 数量多到无法支撑一个公开 demo。

你可能会说，这违背了使用 HE 的初衷——在这个公开 demo 的范围内，确实如此。但 Belfort 团队私下给作者开了权限，让他用自己生成的密钥跑同一个演示。作者确认功能正常，并且当他把解密密钥翻转了一个比特之后，输出立刻变成乱码——加密确实是真实生效的。

![Decryption fails when I flip a bit of the secret key](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Homomorphically-Encrypted-Llama3-8B-at-2-tokens-sec/images/belfort-dec-failure.webp)

> 图解：作者翻转解密密钥的一个比特后，解密结果变成无法阅读的乱码，说明服务器端并未接触明文或有效密钥。

其余限制包括：

- 每段"对话"只支持一条 prompt；
- 输入加输出合计上限 500 tokens；
- 同一时间只能服务一个用户。

此外，这当然只是一个 80 亿参数模型，今天的 8B 模型能力有限。作者问它关于自己的问题，结果模型把他的学术资历吹得颇为夸张——这是小模型幻觉的典型表现，与加密无关。

## 瓶颈正在从延迟转向别处

这些限制里最值得注意的是密钥内存问题。它清楚地表明：HE 的推理延迟仍有改进空间，但整个 HE 软件项目的瓶颈，正在从"算得快不快"转移到密钥生成、传输、驻留这些系统层面的问题上。作者计划在明年的几场演讲中基本就讲这一件事。

另一个看点是 GPU 的作用。这个演示跑在 8 张 NVIDIA B200 上，规模可观。GPU 的矩阵乘法单元并不适合密码学所需的高精度整数运算，但即便如此，它们仍然把这个领域推到了今天这一步。Belfort 团队里有不少硬件设计专家，作者很期待看到他们为了支撑更大的 FHE 模型会造出什么样的定制硬件。

## 结语

回到开头那个对比：30 秒一个 token 变成一秒两个 token，单位翻转只用了几个月。从作者记录的证据看，这次演示证明的是 FHE 大模型推理"能用"这件事本身——采样可以在密文上闭环，解密安全性可以被用户自行验证。

但 45 GiB 的密钥材料、单用户、500 token 上限也说明，离"部署一个任何人都能用的加密 LLM 服务"还有相当距离。而剩下的工作更多是系统工程和硬件，而不是密码学本身。如果你的项目涉及隐私敏感的推理场景，现在值得开始关注 HE，但短期内它仍然是单用户、短上下文、小模型的形态。

> 本文参考自 [Homomorphically Encrypted Llama3-8B at 2 tokens/sec](https://www.jeremykun.com/2026/11/30/belfort-fhe-llama/)