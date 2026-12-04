# Praxis-1：把视频基础模型炼成实时机器人策略

Runway 的技术报告证明了一件行业关心的事：大规模视频生成模型可以直接改造成机器人策略，不必从零造轮子。**Praxis-1** 在 27B 参数 MoE 视频基础模型上外挂仅 314M 的 action expert，一边"想象"未来画面、一边输出动作——在 NVIDIA RoboLab-120 榜单上以 **46.25%**（555/1200 episodes）拿下 world action model 和开源机器人基础模型双第一；RT-1 数据微调的 SimplerEnv 得分 **80.0%**，而同数据微调的 FLUX 3 Action 只有 39.7%。

## 架构：解耦以保留，耦合以行动

- **底座**：27B 稀疏 MoE 视频扩散模型（DeepSeek-V3 式 MoE），每 token 仅激活 2.8B 参数，配冻结 Wan2.2 VAE，决定了单卡实时可行。
- **chunk-causal 改造**：通过 teacher forcing + block-causal mask + 每 chunk 独立噪声，让原本全注意力的视频模型适配"未来不存在"的机器人场景；训练 mask 即部署 mask。
- **Action expert**：主干永远不读动作 token（解耦保留视频能力），但 expert 逐层 cross-attention 读取主干 8 个 tap 的表征，且动作在"模型正在想象的未来"上条件化。消融显示联合去噪 2 步 39.3%，而 expert 单独去噪只有 28.5%。
- **训练配方**：四阶段训练，数据混合约 48% 第一人称视频、37% 机器人视频、14% 通用视频；视频与动作 flow time 独立采样，避免 expert 抄"近乎干净视频"的捷径。

## 核心诊断：瓶颈在"想象未来"，不在动作头

让 expert 读真实未来（oracle）与读自己想象的未来（deployment）对比：端点误差约 **1.14cm vs 5.71cm，相差约 5 倍**。而"重读 gap"不足 0.15cm，说明把未来变成动作这步已经很准，误差几乎全部来自预测的未来本身。配套实验进一步表明：有帮助的改动几乎都作用于想象视频；预训练小时数能稳定降低 oracle 误差，但 deployment 与 oracle 之差在 9–11cm 纹丝不动。**这给所有 world action model 研究者递了一张算力分配地图：别卷动作头，去卷视频预测。**

## 扩展与泛化

- 中期训练算力越多，微调后越强：RoboLab-120 从 25.5% 升至 41.2%。
- 没见过的机器人也受益：RT-1 不出现在任何训练阶段，从预训练底座微调仅 41.0%，最晚中期 checkpoint 微调后达 80.0%——中期训练改善的是主干本身。
- 想象视频可直接评测：12.6 秒无 ground truth rollout 由 VLM judge 裁决，Praxis-1 指令遵循率 52.9%，显著领先多数基线。

## 成绩、实时性与成本

- **主结果**：RoboLab-120 46.25% 双第一；MolmoSpaces 45.9%；真实 FR3 十任务 88/100 vs FLUX 3 Action 80/100。
- **实时**：2 步去噪即可，单张 H100 每次调用约 144ms 返回 1.6 秒动作；real-time chunking 把静止时间从 32% 降到 5%。
- **vs LLM agent**：同一双臂台架成功率相当（28/30 vs 27/30），但 Praxis-1 快 **16.4 倍**、单任务成本低约 **58 倍**（$0.04 vs $2.12）。
- **低数据适配**：仅用 29 分钟数据微调 4000 步即可学会新任务；NVFP4 量化把权重从 54.4GB 压到 17.5GB 且成绩基本不掉。

## 局限与展望

真机最常见失败是相似物体选错（20 例中 17 例在想象视频阶段已注定）；仿真改进不保证迁移；真机评测每任务仅 5 episodes。下一步方向是"agent 规划 + policy 执行"的大脑-小脑架构，以及用想象的未来自评、自我改进。四个 checkpoint 及完整代码以 Apache 2.0 开放。

> 本文参考自 [Praxis-1: From Video Pretraining to Robot Control](http://arxiv.org/abs/2612.04352v1)