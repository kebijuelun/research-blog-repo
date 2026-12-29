# ChatGPT金融版：升级金融搜索与推理，内部投行评测均分50.9%

一家公司营收双位数增长，大头却来自刚完成的收购，这与主业增长对估值的含义完全不同。12 月 22 日，OpenAI 发布 ChatGPT for Financial Services（ChatGPT 金融版）更新，将本月初推出的 GPT-6.3 Astra 接入金融工作流，并升级搜索索引、工具、数据源和企业管控，目标是把数百页文件里的线索连起来，拆解数字背后的驱动因素。

## 推理领先，但仍是厂商自评

在 56 项内部投行任务中，各模型均获全部所需信息，主要考察推理判断。官方报告的平均评分细则得分：GPT-6.3 Astra 为 50.9%，高于 Claude Fable 5.2（46.8%）、Gemini 4 Neon（46.1%）和 Claude Opus 5.5（44.1%）；单任务成本 12.95 美元，比 Fable 5.2 的 43.26 美元低约 70%，也比后两者的 19.28 和 19.96 美元低约三分之一。但任务与评分标准均由官方制定，50.9% 也说明信息给齐后任务仍不轻松。

## 把脚注线索前置到索引

金融检索的难点常在脚注：年报称明年 8 亿美元债务到期，后续季报脚注披露其中 5 亿美元已再融资并展期五年，对近期偿债压力的判断随之改变。新金融搜索索引基于 ChatGPT 网页搜索设施，在用户搜索前先处理、总结金融文档；Astra 也针对真实金融交易任务训练，学习跨文档查找并核对（reconcile）信息。

同一模型分别搭配新旧索引，在 FrontierFinance 和 Vals AI 的 Finance Agent v2.1 上测试，全部五档推理强度下新索引得分均更高。但原文未给具体分数、提升幅度或外部横向结果，检索收益目前只有方向性证据。

## 工具、数据与企业边界

新工具各有对应环节：Company Screeners 可按“营收年增长超 10%、经营利润率为正”筛出软件公司并附披露引用；Email with ChatGPT 在邮箱并排对比贷款 term sheet 原版与修订版，标出利率、费用和额度变化；Excel、Word、PowerPoint 加载项共享历史记录、技能、插件和账户记忆；Earnings Calls & Live Events 可从文字记录跳回录音时刻，核对管理层关于延迟订单的原话。

数据新增 LSEG I/B/E/S（市场一致预期）和 Grata Intelligence（非上市企业档案、股权与营收估算）。借助超 10,000 个插件及与 S&P Global、MSCI、Moody's 等数据商的合作，员工可用 ChatGPT 身份访问机构已有订阅。Datasite 通过 MCP 提供尽调连接，权限由 Datasite 控制，文件保留在其内部。

企业侧支持按角色管控应用、数据源与操作，用独立工作区隔离团队并发布审核模板；符合条件的企业可选数据驻留地和推理位置。桌面端 ChatGPT Work 可将请求直连 Amazon Bedrock，自研应用可经 Azure Microsoft Foundry 或 Google Cloud 调用模型。企业业务数据加密、默认不用于训练，并支持保留策略和日志导出。

ChatGPT 金融版已面向银行、资管和投资机构开放，Enterprise 客户通过客户团队申请，新客户联系销售。回到开头：新索引加金融训练的模型，为低成本拆解增长、核对附注提供了依据，但核心成绩来自 56 题自评，外部基准只披露胜负方向。机构试用时宜拿自身的条款对比、附注核对任务做对照测试，并确认工作区隔离、数据驻留和日志导出满足合规要求。

> 本文参考自 [The new ChatGPT for Financial Services gets smarter with GPT-6.3 Astra](https://openai.com/index/chatgpt-financial-services-updates)