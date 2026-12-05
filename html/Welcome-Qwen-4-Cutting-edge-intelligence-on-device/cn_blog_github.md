# Qwen4-35B-A3B：3.8B 激活参数，混合注意力撑起百万上下文

一个总参数约 560 亿、每个 token 只激活约 38 亿参数的多模态模型，原生支持 100 万 token 上下文，文本、图片、视频都能直接输入，还允许商用（Apache-2.0）——这是阿里 Qwen 团队发布的 Qwen4-35B-A3B。Hugging Face 与 Qwen 团队合作，在发布当天（Day-0）就打通了 transformers、llama.cpp、vLLM、SGLang、MLX、Inference Providers 和 Inference Endpoints 的全链路支持。

这个模型的看点不只在参数规模，而在架构：它把线性注意力、稀疏注意力、门控残差流和超大 N-gram 嵌入表揉在一起，用很小的激活成本换来长上下文和多模态能力。下面按架构、跑分、推理部署、强化学习微调和实际演示的顺序展开。

## 架构：四种注意力机制混着用，外加一张 205 亿参数的查找表

Qwen4-35B-A3B 是一个多模态 MoE 模型，文本解码器把同一个四层模式重复十次。这套模式的核心设计有三处值得细看。

![qwen4-arch.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Welcome-Qwen-4-Cutting-edge-intelligence-on-device/images/qwen4-arch.png)

> 图解：Qwen4-35B-A3B 的架构总览。文本解码器由「3 层 Gated DeltaNet + 1 层 Qwen Sparse Attention」循环堆叠，第 2 层额外挂载逐层 N-gram 嵌入表（PLE），视觉部分由独立的 ViT 编码图像和视频。

第一处是注意力本身的搭配。前三个循环层使用 Gated DeltaNet，它一边读 token 一边更新一块固定大小的记忆，相当于线性注意力，处理长序列时开销不随上下文长度膨胀。第四层使用 Qwen Sparse Attention（QSA），让当前 token 可以回看上下文中任意位置的个别 token。为了决定看哪里，一个小型索引器把 token 按每 4 个一组、对 key 取平均，每次查询最多挑 512 组；注意力层再读取这些组里的具体 token，加上末尾未凑满一组的零散 token，合计最多选中 2048 个，末尾最多再加 3 个。这样长上下文的代价被压缩到「稀疏检索 + 定点精读」，而不是对 100 万 token 做全量注意力。

第二处是层与层之间传递信息的方式。每个 token 以 4 份 2048 维嵌入的副本起步，形成 4 条残差流。每个注意力块或 MoE 块之前，学习到的门控把 4 条流混合成单一路输入；8 个被选中的路由专家和共享专家处理这份输入，产出一个合并结果；然后每条流各自加上这个结果的一个缩放副本，缩放系数由学习到的门控按流单独设定。这相当于给模型提供了多条并行的信息通道，让不同层次的信息可以绕开单次混合。

第三处是最「重」的部件：第二个解码器层挂着一张逐层 N-gram 嵌入表（PLE），整整 205 亿参数，占模型总参数（约 560 亿）的三分之一以上。但每个 token 只读表中 16 行——8 次查找编码最近 2 个 token，另外 8 次编码最近 3 个 token（当前 token 加前两个）。层内把这 16 个嵌入拼接成一份，门控调节它对各条残差流的贡献，再用一个短卷积混入邻近模式。换句话说，这张大表本质上是一个局部上下文的「缓存」，用查表代替计算来捕捉 n-gram 模式，参数多但激活极少。

视觉部分，ViT 把图像切成 16×16 的 patch，再把每 2×2 的空间 patch 合并成一个视觉 token 送入文本解码器。视频则按每秒 2 帧采样，连续采样帧两两成组，ViT 允许同一帧对内所有 patch 互相注意力。

## 跑分：越级对标 Qwen 3.8 Flash Next

Qwen 团队在模型卡中公布了完整基准测试，Hugging Face 挑选了社区关注的几个任务做了展示。从结果看，Qwen4-35B-A3B 的表现明显超出它这个尺寸和类别该有的水平——与体量更大的 Qwen 3.8 Flash Next 相当，个别任务上甚至更好。

![qwen-frontier-list-benchmarks.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Welcome-Qwen-4-Cutting-edge-intelligence-on-device/images/qwen-frontier-list-benchmarks.png)

> 图解：Qwen4-35B-A3B 在多个社区常用基准上与更大模型的对比。注意这是团队公布的模型卡数据，具体分数和测试条件以模型卡为准。

需要留意的是，这些数字来自发布方自己的测试，第三方独立复现还需要时间。但「35B 总参数、3.8B 激活」的规格能贴近 Flash Next 级别的模型，本身就说明混合架构的设计方向是有效的。

## 推理：从笔记本到 H200 集群的完整链路

### transformers：一行 pipeline 起步

最快的上手方式是 any-to-any pipeline：

```python
from transformers import pipeline

pipe = pipeline("image-text-to-text", model="Qwen/Qwen4-35B-A3B", processor="huggingface/Qwen4-35B-A3B-processor", device_map="auto")

messages = [{"role": "user", "content": "Who are you?"}]
outputs = pipe(messages, max_new_tokens=2048, return_full_text=False)
print(outputs[0]["generated_text"])
```

往下一层，可以用 `AutoModelForMultimodalLM` 和 `AutoProcessor` 加载，并直接控制推理力度（reasoning effort）。它接受 `"xhigh"`、`"high"`、`"low"`、`"off"` 四档，默认 `"high"`——不需要思考链的任务可以关掉推理来省时间：

```python
from transformers import AutoModelForMultimodalLM, AutoProcessor

model_id = "Qwen/Qwen4-35B-A3B"

processor = AutoProcessor.from_pretrained("huggingface/Qwen4-35B-A3B-processor")
model = AutoModelForMultimodalLM.from_pretrained(model_id, device_map="auto")

messages = [{"role": "user", "content": "Who are you?"}]
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    reasoning_effort="off",
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=512)
print(processor.batch_decode(outputs, skip_special_tokens=True))
```

同一个 `apply_chat_template` 入口覆盖了所有模态：纯文本直接传字符串；图片和视频作为 `{"type": "image", ...}` 或 `{"type": "video", ...}` 加进 messages（视频需要安装 torchcodec 和 ffmpeg）；工具调用则把 Python 函数传给 `tools` 参数，模型会自行决定何时调用。

### llama.cpp 与 MLX：本地设备也能跑

llama.cpp 侧提供了 Q4_K_M（4-bit）、Q6_K（6-bit）、Q8_0（8-bit）三档 GGUF 量化，一行命令即可启动：

```bash
# llama serve
llama serve -hf ggml-org/Qwen4-35B-A3B-GGUF:Q6_K

# llama cli
llama cli -hf ggml-org/Qwen4-35B-A3B-GGUF:Q6_K
```

多 token 预测（MTP）投机解码开箱即用，只需加上 `--spec-type` 和 `--spec-draft-n-max`。团队用 3 个草稿 token 在 Apple Silicon M5 上配 Q4 量化实测，生成速度提升了 22%：

```bash
llama serve -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M --spec-type draft-mtp --spec-draft-n-max 3
```

Apple Silicon 上也可以走 oMLX 和 mlx-lm。oMLX 为 QSA 和门控残差写了定制 Metal kernel，支持图像输入、MTP，以及把 PLE 卸载到 SSD——那张 205 亿参数的嵌入表恰好适合这种「读得多、算得少」的放置方式。mlx-lm 的语言模型支持也在合入官方仓库的路上，可通过 `--chat-template-config '{"reasoning_effort": "low"}'` 调整推理力度。

### vLLM 与 SGLang：服务器端实测吞吐

服务器端用专用镜像即可跑 BF16 checkpoint。两家的官方配方都是在单张 NVIDIA H200 141GB 上，开 MTP 投机解码（2 个草稿 token）并启用工具调用与推理解析。vLLM 的命令：

```bash
docker run --gpus all --shm-size 16g -p 8000:8000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -e HF_TOKEN \
    vllm/vllm-openai:qwen4 \
    --model Qwen/Qwen4-35B-A3B \
    --trust-remote-code \
    --max-model-len auto \
    --kv-cache-dtype nvfp4 \
    --attention-config.indexer_kv_dtype fp8 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2, "index_share_for_mtp_iteration": true}'
```

团队在这套配置下的基准：单请求生成约 330 token/s（首 token 约 90 ms），64 并发时服务器整体维持约 2,660 输出 token/s。SGLang 用对应的 `lmsysorg/sglang:qwen4` 镜像和 NEXTN 投机算法，单请求约 260 token/s（首 token 约 80 ms），64 并发约 2,180 输出 token/s。

两个服务器都暴露 OpenAI 兼容 API，文本、图片、视频输入统一走 Chat Completions 请求，推理力度通过 `chat_template_kwargs` 调节：

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen4-35B-A3B",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What do you see in this image?"},
                    {"type": "image_url", "image_url": {"url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/rabbit.png"}}
                ]
            }
        ],
        "max_tokens": 1024,
        "chat_template_kwargs": {"reasoning_effort": "low"}
    }'
```

## 用 TRL 强化学习微调：训练一个会引用证据的安全告警分诊模型

发布博客没有停在「能跑」上，还给了一条完整的 TRL 训练流水线：用异步 GRPO 训练 Qwen4-35B-A3B，让它对安全告警做分诊（triage），并为每个决定引用证据。

![qwen4-alert-triage-training-pipeline.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Welcome-Qwen-4-Cutting-edge-intelligence-on-device/images/qwen4-alert-triage-training-pipeline.png)

> 图解：告警分诊的训练流程。送入脱敏告警和证据记录 → vLLM 采样多条回复并按标签与引用打分 → TRL 异步 GRPO 用组内相对奖励更新 LoRA adapter → 在留出事件上评估。

流程分四步。第一步把脱敏告警和证据记录发给模型，例如一个包含反复登录失败、设备数据不全的案例，分析师期望的回复是升级处理并引用「A17」这样的事件编号。第二步用 vLLM 对同一条告警采样多条回复，回复的分诊标签和引用与分析师标准吻合得 1 分，否则 0 分。第三步由 TRL 的异步 GRPO trainer 利用每组回复内的相对奖励更新 LoRA adapter。第四步在留出的事件集上，用相同案例和解码设置对比基础模型与各存档 adapter 的标签准确率、引用准确率和漏报升级数。

这条流水线可以直接跑在 Hugging Face Jobs 上，一个双 GPU 任务搞定（一张卡跑 vLLM、一张卡训练）：

```bash
hf jobs run --name qwen4-alert-triage \
  --flavor h200x2 --timeout 3h \
  --secrets HF_TOKEN \
  --volume hf://Qwen/qwen4-35b-a3b:/model \
  --volume hf://datasets/burtenshaw/alert-triage:/triage \
  --volume 'hf://buckets/<your-org>/triage-runs:/outputs' \
  ghcr.io/openenv/qwen4-triage:latest \
  /opt/qwen4/train-triage /model /triage /outputs
```

训练曲线值得细看。验证器按结果是否成功给奖励，并对少用工具调用给小额加分，整体训练奖励呈上升趋势：

![qwen4-pi-v3-rollout-reward.png](https://raw.githubusercontent.com/kebijuelun/research-blog-repo/main/html/Welcome-Qwen-4-Cutting-edge-intelligence-on-device/images/qwen4-pi-v3-rollout-reward.png)

> 图解：训练 rollout 的平均奖励随步数变化。每个点是该日志步上训练 rollout 的平均奖励，整体趋势向上。

但训练奖励上涨不等于下游能力上涨。在同一个 12 题留出 CyberDefense Bench 上，基础模型通过 4/12，第 50 步更新的 adapter 通过 6/12，第 100 步更新的 adapter 反而只有 3/12——最早的 checkpoint 在这个样本上表现最好。团队的建议也是用留出基准而不是训练奖励来挑 checkpoint。这个反差是个有用的提醒：GRPO 奖励塑形得再好，样本量小的留出评估仍可能出现波动，选模型要看下游指标。

## 零样本演示：视频、幻灯片、实时场景

团队还展示了几个用 Pi 编程 agent 搭配技能（skills）跑出的零样本案例。一个案例是让模型给自研的投机解码基准工具制作介绍视频，模型自己调用了 Google 的前端设计技能和 Vercel 的网页动画技能完成制作。另一个案例只给了一句提示词和文档，让它做一套讲 llama app 与 llama.cpp 关系的幻灯片；模型启用 frontend-slides 技能后先反问信息密度和受众，确认「面向开发者、高信息密度」后产出了成品。第三个案例不借助任何技能，直接生成了一个飞越山峦云海的影院级实时场景。这些演示的 HTML 文件和视频都已公开，可以在原文链接中查看。

## 云端部署：AWS、GCP、HF Endpoints 与 Dell

如果想省事，四条托管路径都已备好配方：

- **AWS SageMaker AI**：使用 Hugging Face vLLM 容器，vLLM 参数通过 `SM_VLLM_*` 环境变量传入。示例在单张 H100 80GB（ml.p5.4xlarge）上服务 FP8 checkpoint，注意要关掉 LMCache——它不支持 Qwen4 的混合注意力层。
- **Google Cloud**：通过 Gemini Enterprise Agent Platform（原 Vertex AI）部署，示例用 2 张 H100 80GB 张量并行，部署后即可用 OpenAI SDK 直连专用端点。
- **Inference Endpoints**：BF16 和 FP8 两个 checkpoint 都在目录里，`hf endpoints catalog deploy --repo Qwen/Qwen4-35B-A3B` 一条命令部署到 H200 上。
- **Dell Enterprise Hub**：面向 Dell AI 服务器的本地化部署（非托管云），例如用 `dell-ai models deploy` 在 PowerEdge XE9680 + H200 上运行。

四条路径的共同点是 OpenAI 兼容 API 和统一的 `reasoning_effort` 控制，迁移成本主要在网络和凭证配置上。

## 值得关注的点，和需要保留的疑问

如果你的场景是长上下文（百万 token 级）、需要图文视频混合输入、又想把推理成本压在一个 H200 甚至 Apple Silicon 本地设备上，Qwen4-35B-A3B 是目前少数把这几件事同时做进一个 Apache-2.0 模型里的选择。Gated DeltaNet 负责低成本扫读、QSA 负责定点精读、PLE 用查表补局部模式——这套组合在基准上追平更大模型的表现，至少说明方向是对的。

保留的疑问有两个。一是所有基准和吞吐数字目前都来自发布方，第三方复现和更严苛场景（如真正的 1M token 长文档任务）下的表现还有待验证。二是微调实验里「训练奖励升、留出评估降」的反差提示，围绕这个模型的后训练仍需要仔细做留出评估，不能只看 reward 曲线。对本地部署用户，最直接的起步方式是从 GGUF Q4_K_M 加 MTP 投机解码开始，22% 的加速是原文实测里性价比最高的一档。

> 本文参考自 [Welcome Qwen 4: Cutting-edge intelligence on-device](https://huggingface.co/blog/qwen4)