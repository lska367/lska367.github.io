---
title: "LLM 高效推理精读（二）：数据级优化——输入压缩、结构检索与可控思考预算（P04–P07）"
date: 2026-12-06T11:00:00+08:00
description: "逐页精读 PPT 第 04–07 页：不改模型权重前提下，如何通过条件自信息剪枝与软提示折叠控制 L_in、以层级/图检索与演化记忆控制 L_hist、以骨架并行与思考预算控制 L_out。"
tags: ["LLM推理", "提示压缩", "结构化RAG", "思考预算", "分章精读"]
series: ["LLM 高效推理 PPT 分章精读"]
math: true
ShowToc: true
TocOpen: true
---

> **系列导航**：[← 上一章：物理瓶颈与 Roofline](/posts/llm-inference-ch00-roofline-physics/) ｜ [打开交互演示对应章节（P04–P07）](/slides/llm-inference/#s4) ｜ [配套先修路线（Stage 01 · 信息论与序列基础）](/posts/llm-inference-learning-roadmap/#stage-01) ｜ [下一章：模型级架构与压缩 →](/posts/llm-inference-ch02-model-level/)

确立 Roofline 物理约束后，最直接的降本路径是不修改任何模型权重、也不改写底层推理引擎，而是直接在**数据表示与词元流边界**做文章——压缩进入注意力的输入长度 $L_{\mathrm{in}}$、隔离无限膨胀的历史上下文 $L_{\mathrm{hist}}$，并缩短串行输出的生成步数 $L_{\mathrm{out}}$。

![第 01 章：数据级优化架构漏斗图](/img/llm-inference-ch01-data-flow.svg)

---

## 第 04 页：数据级优化的带约束最优化框架 {#s4}

> **交互式演示直达**：[第 04 页第一层章节导引](/slides/llm-inference/#s4)

数据级优化（Data-Level Optimization）本质上是在保留原模型参数 $\theta$ 不变的前提下，寻找输入、记忆或输出变换策略 $\pi$，在保证任务质量底线 $Q_{\min}$ 的约束下最小化计算或时延代价：

$$
\min_{\pi}\; \mathbb{E}\big[C(x_{\pi}, y_{\pi})\big] \quad \text{s.t.} \quad \mathbb{E}\big[Q(x, y_{\pi})\big] \ge Q_{\min}
$$

这里 $C(x_{\pi}, y_{\pi})$ 常以有效词元总数 $L_{\mathrm{in}} + L_{\mathrm{out}}$ 或端到端时延作为代理指标；加入 $\mathbb{E}[Q] \ge Q_{\min}$ 则是为了防止优化器走向“输出极短甚至空输出”的退化解。本层沿着词元生命周期推进三个子阶段：**输入压缩（$L_{\mathrm{in}} \downarrow$）**、**检索与记忆（$L_{\mathrm{hist}} \downarrow$）** 以及 **输出并行与预算控制（$L_{\mathrm{out}} \downarrow$）**。

---

## 第 05 页：输入提示压缩——条件自信息剪枝、摘要重写与连续软提示 {#s5}

> **交互式演示直达**：[第 05 页输入提示压缩（含压缩倍率 $r$ 实时熵阈值滑块）](/slides/llm-inference/#s5)

在 RAG、代码库分析或少样本提示（Few-shot Prompting）场景中，自然语言存在显著的句法冗余，且极长上下文容易引发模型的“中间丢失（Lost-in-the-Middle）”注意力稀释。输入压缩主要演化出三条路线：

### 1.1 离散条件自信息剪枝（Hard Token Pruning）

以 LLMLingua 与 LongLLMLingua 为代表，该方法利用一个参数量远小于目标大模型的轻量语言模型 $p_{\theta_s}$，按自回归顺序评估提示词中第 $i$ 个词元在给定上文条件下的**条件自信息（Conditional Surprisal）**：

$$
\mathcal{I}(x_i) = -\log p_{\theta_s}(x_i \mid x_{\lt i}), \qquad \tilde{x} = (x_i)_{i:\,\mathcal{I}(x_i) \ge \gamma}
$$

注意术语严谨性：$\mathcal{I}(x_i)$ 严格来说是单个样本词元的**条件自信息（surprisal）**，而非对分布取期望后的条件熵本身。该机制的直觉在于：虚词、固定客套模板和高可预测连接词的条件概率 $p_{\theta_s}$ 很高，因而自信息较低；剔除低于阈值 $\gamma$ 的词元并保持原相对顺序，即可直接把自然语言提示缩短为 $\tilde{x}$。LongLLMLingua 进一步引入问题感知的重排与对比困惑度评分，把与当前 Query 强相关的段落保留下来。

**方法边界与失效风险**：Zhang 等人（ICLR 2025）的实证研究表明，**高自信息并不恒等于高任务效用**——例如罕见人名、随机编号或噪声字符往往自信息极高，但对回答问题毫无帮助；同时过度抽词可能破坏否定词或语法依赖，在强逻辑推理任务上使准确率骤降。

### 1.2 生成式语义摘要重写（Abstractive / Generative Compression）

以 RECOMP 与 SCOPE 为代表的路线不再做逐词删除，而是训练或引导压缩器生成语义连贯的压缩文本摘要：
- 优点：输出保持自然语法结构，消除了离散剪枝造成的碎词断句风险，对黑盒商业 API 依然即插即用；
- 代价：生成摘要本身需要执行一次自回归解码前向传播，若摘要模型不够轻量或上下文极长，摘要步骤自身的延迟可能部分抵消目标大模型的 Prefill 收益。

### 1.3 连续软提示与预计算折叠（Continuous Soft Prompt）

以 Gist Tokens、ICAE（In-Context Autoencoder）、xRAG 与 500xCompressor 为代表，这类方法跳出离散自然语言词表约束，使用编码器把数百乃至数千个文档词元直接折叠进极少数虚拟连续隐向量（Soft Tokens）或预计算的低维 KV 表示中。
- 极端情况下（如 xRAG）可将单段检索文档压至仅 1 个嵌入词元，或如 500xCompressor 结合 KV 缓存实现高倍压缩；
- **边界权衡**：连续向量不再属于人类可读的自然语言，因而**无法直接用于闭源黑盒 API**，通常要求与目标大模型的输入投影层或微调适配器联合训练适配，跨模型迁移成本较高。

| 压缩范式 | 代表工作 | 典型压缩粒度 | 黑盒模型兼容 | 训练适配成本 | 核心风险与边界 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **离散自信息剪枝** | LLMLingua、LongLLMLingua | 词元/短语级（$2\times$–$10\times$） | 兼容 | 零微调（仅依赖小评测模型） | 高自信息 $\neq$ 高相关性；极高倍率破坏句法 |
| **生成式摘要重写** | RECOMP、SCOPE | 句子/段落级 | 兼容 | 需训练轻量摘要器 | 摘要器自回归生成本身引入前向延迟 |
| **连续软提示折叠** | Gist、ICAE、xRAG、500xCompressor | 嵌入向量/KV 级（可达数百倍） | 不兼容 | 需与目标模型联合微调/对齐 | 跨模型不可移植；高倍率下细粒度数字细节易丢失 |

---

## 第 06 页：外部知识与长程记忆——从全量拼接到结构化按需召回 {#s6}

> **交互式演示直达**：[第 06 页外部知识与演化记忆对比动画](/slides/llm-inference/#s6)

当企业知识库达到百万页或 Agent 需要跨数周持续交互时，单轮文本压缩无法解决根本问题——此时核心优化变量是**历史与外存上下文长度 $L_{\mathrm{hist}}$**。

### 2.1 全量拼接的二次复杂性 vs 结构路由

若将所有候选文档或全量对话历史直接拼接进输入窗口，固定隐维下稠密自注意力的计算复杂度按序列总长呈二次方增长，即 $\mathcal{O}(L_{\mathrm{all}}^2)$（此处刻画注意力核二次项，不含线性投影与外部检索索引自身开销）。若通过结构路由仅按需召回与当前查询 $L_q$ 相关的 $k$ 段核心内容（每段长度 $L_c$），注意力计算规模降为：

$$
C_{\mathrm{prefill}} = \mathcal{O}(L_{\mathrm{all}}^2) \xrightarrow{\text{结构路由}} \mathcal{O}\big((L_q + k L_c)^2\big), \qquad k L_c \ll L_{\mathrm{all}}
$$

### 2.2 从平铺 RAG 到树状、图谱与反思式按需检索

经典 RAG（Lewis et al., NeurIPS 2020）采用固定长度切片与向量相似度召回，但在跨章节、多跳推理任务中常因碎片化丢失全局语义。近年研究向三个方向演进：
1. **自适应反思检索（Self-RAG）**：由模型自主判断是否需要检索以及评估召回段落的相关性与支撑度，避免盲目拼接无关片段。
2. **层级文档树索引（BookRAG）**：先为长文档构建目录树与结构索引，简单定位问题仅展开对应叶节点，复杂全局总结则沿层级汇总节点。
3. **知识图谱融合检索（HippoRAG、QA-GraphRAG）**：借鉴海马体索引机制或查询自适应图集成，利用实体关系边完成多跳关联，再按需送入少量高精度子图或原文证据。

### 2.3 从静态长历史到演化式外存记忆（Agentic Memory）

在多轮长程 Agent 场景中，对话与环境观测不断累加。系统级记忆演化方案把历史从推理上下文中解耦出来：
- **OS 分层内存隐喻（MemGPT）**：模仿操作系统虚拟内存，明确划分有限的“主上下文窗口”与可持久化“外部归档存储”，由模型自主触发换入换出。
- **动态图谱与去重演化（A-MEM、Zep、Mem0、SimpleMem）**：把多轮交互提炼为带时间戳或动态链接的记忆节点，持续执行冲突消解、实体合并与冷热压缩，保持送入推理引擎的热记忆体积近似恒定。

**权衡边界**：结构化检索与演化记忆把一部分原本在 GPU 内完成的注意力检索外包给了索引构建、图遍历与抽取管线——当抽取模型本身出错、记忆更新出现语义陈旧（Staleness），或图检索多跳延迟过高时，端到端收益与召回完整率会受到直接制约。

---

## 第 07 页：输出组织与推理压缩——并行分支、文法掩码与思考预算 {#s7}

> **交互式演示直达**：[第 07 页输出与推理压缩（含思考预算 $B_{\mathrm{tok}}$ 帕累托滑块）](/slides/llm-inference/#s7)

压缩完输入与历史后，处于 Decode 带宽受限区的输出长度 $L_{\mathrm{out}}$ 成为端到端延迟的绝对主导。

### 3.1 结构化并行解码与预编译文法约束

1. **并行分支展开（Skeleton-of-Thought, APAR, Hogwild! Inference）**：当长回答天然具备“总—分”结构时，Skeleton-of-Thought（SoT）先让模型生成简短要点骨架，再并发批量生成各分段详情；APAR 与 Hogwild! Inference 进一步探讨在共享或并发注意力下自动触发并行子线程。注意理想状态下 $P$ 路分支可将关键路径步数压至 $1/P$，但该上界**仅在硬件算力充裕、且各子分支互不依赖且长度高度均衡**时成立。
2. **零额外步数的结构化约束（XGrammar）**：在函数调用与严格 JSON/代码生成场景，XGrammar 将上下文无关文法（CFG）离线/提前预编译为字节级下推自动机掩码，在每步采样前直接把非法词元对数概率置为 $-\infty$，显著削减格式试错重试带来的额外输出步数，且单步掩码校验开销极低。

### 3.2 思考预算帕累托控制与精简推理（Test-Time Compute Control）

以长思维链（CoT）推理模型为代表，盲目拉长思考过程会导致“过度思考（Overthinking）”——准确率已趋于饱和，耗时却继续线性攀升。该问题的决策形式可表述为在预算上限 $B_{\mathrm{tok}}$ 内最大化预期准确率与延迟惩罚的平衡：

$$
\max_{L_{\mathrm{out}} \le B_{\mathrm{tok}}}\; \mathbb{E}[\mathrm{Acc}(y)] - \lambda \cdot T_{\mathrm{dec}}(L_{\mathrm{out}}), \qquad T_{\mathrm{dec}} \propto L_{\mathrm{out}}
$$

这里 $T_{\mathrm{dec}} \propto L_{\mathrm{out}}$ 成立的前提是**单步解码耗时随长度增长的变化幅度较小**（在极长生成下，逐渐膨胀的 KV 缓存会使单步耗时缓慢抬升）。围绕该前沿的代表工作包括：
- **测试时算力最优分配（Snell et al., ICLR 2025）**：按问题难度动态权衡重复采样验证与串行深化，指出在中等难度下优化测试时分配的收益有时高于单纯扩大模型参数。
- **显式预算控制与精简草稿（s1、L1、Chain of Draft、TokenSkip）**：s1 通过预算强行截断（Budget Forcing）或补充“Wait”延展思考实现简单可控缩放；L1 借助强化学习让推理模型严格遵守指令给定的思考长度；Chain of Draft 引导模型只写高信息密度中间草稿，而 TokenSkip 按重要度跳过 CoT 中的冗余中间词元。

### 3.3 前沿探索：连续潜空间推理（Latent Reasoning）

更进一步地，Hao 等人（COLM 2025）与 CODI（EMNLP 2025）通过自蒸馏把冗长的自然语言中间推理步骤直接折叠进连续隐状态的内部循环迭代中——不再逐个投影回大词表生成离散文字，在部分数学与逻辑基准上大幅压缩了显式生成步数 $L_{\mathrm{out}}$；但在需要人类可审计思考轨迹或复杂符号精算的场景下，其可解释性与泛化稳定性仍在持续演进。

> **交互实验建议**：打开 [第 07 页思考预算互动图](/slides/llm-inference/#s7)，向右拖动滑块令 $B_{\mathrm{tok}} > 2000\,\text{tok}$，观察工作点如何滑入准确率几乎不再上涨的“过度思考平台期”；再切换标签对比 **结构并行** 与 **连续潜空间推理**。

### 本层因果边界

数据级优化始终受限于任务自身的**香农信息论下界**：再精简的提示、再精准的检索段落与再紧凑的回答，只要还有关键词元必须输入和生成，这些词元就仍需逐层穿越神经网络的所有权重与 KV 状态。要压缩“每一步、每一个词元”的权重与 KV 搬运成本，演进逻辑必然推向**第二层：模型级优化**。

---

## 本章核验参考文献（按 PPT 页码分组） {#references}

以下条目全部对应交互式演示文稿底部可点击核验的原始文献，点击文末链接可直达论文页面：

### 对应 PPT 第 05 页（[跳转到交互演示第 05 页](/slides/llm-inference/#s5)）

1. H. Jiang, Q. Wu, C.-Y. Lin, Y. Yang, and L. Qiu, "LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models," *EMNLP 2023*. [原文链接](https://doi.org/10.18653/v1/2023.emnlp-main.825)
2. H. Jiang et al., "Longllmlingua: Accelerating and enhancing llms in long context scenarios via prompt compression," *ACL 2024*. [原文链接](https://doi.org/10.18653/v1/2024.acl-long.91)
3. Z. Zhang, J. Li, Y. Lan, X. Wang, and H. Wang, "An Empirical Study on Prompt Compression for Large Language Models," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2505.00019)
4. F. Xu, W. Shi, and E. Choi, "Recomp: Improving retrieval-augmented lms with compression and selective augmentation," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2310.04408)
5. T. Zhang, Y. Wang, and D. Z. Wang, "SCOPE: A Generative Approach for LLM Prompt Compression," *COLM 2026*. [原文链接](https://doi.org/10.48550/arXiv.2508.15813)
6. J. Mu, X. L. Li, and N. Goodman, "Learning to compress prompts with gist tokens," *NeurIPS 2023*. [原文链接](https://doi.org/10.52202/075280-0848)
7. T. Ge, J. Hu, X. Wang, S.-Q. Chen, and F. Wei, "In-context autoencoder for context compression in a large language model," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2307.06945)
8. X. Cheng et al., "xRAG: Extreme Context Compression for Retrieval-augmented Generation with One Token," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-3476)
9. Z. Li, Y. Su, and N. Collier, "500xCompressor: Generalized Prompt Compression for Large Language Models," *ACL 2025*. [原文链接](https://doi.org/10.18653/v1/2025.acl-long.1219)

### 对应 PPT 第 06 页（[跳转到交互演示第 06 页](/slides/llm-inference/#s6)）

1. P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive nlp tasks," *NeurIPS 2020*. [原文链接](https://doi.org/10.48550/arXiv.2005.11401)
2. A. Asai, Z. Wu, Y. Wang, A. Sil, and H. Hajishirzi, "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2310.11511)
3. S. Wang, Y. Zhou, and Y. Fang, "BookRAG: A Hierarchical Structure-aware Index-based Approach for Retrieval-Augmented Generation on Complex Documents," *VLDB 2026*. [原文链接](https://doi.org/10.14778/3819518.3819556)
4. Z. Sheng et al., "QA-GraphRAG: Query-Adaptive Plug-and-Play Retrieval Integration for Graph-based Retrieval-Augmented Generation," *VLDB 2026*. [原文链接](https://doi.org/10.14778/3819518.3819546)
5. C. Packer et al., "MemGPT: Towards LLMs as Operating Systems," *arXiv:2310.08560, 2023*. [原文链接](https://doi.org/10.48550/arXiv.2310.08560)
6. B. J. Gutiérrez, Y. Shu, Y. Gu, M. Yasunaga, and Y. Su, "HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models," *NeurIPS 2024*. [原文链接](https://arxiv.org/abs/2405.14831)
7. W. Xu, Z. Liang, K. Mei, H. Gao, J. Tan, and Y. Zhang, "A-MEM: Agentic Memory for LLM Agents," *NeurIPS 2025*. [原文链接](https://arxiv.org/abs/2502.12110)
8. P. Rasmussen, P. Paliychuk, T. Beauvais, J. Ryan, and D. Chalef, "Zep: A Temporal Knowledge Graph Architecture for Agent Memory," *arXiv:2501.13956, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2501.13956)
9. P. Chhikara, D. Khant, S. Aryan, T. Singh, and D. Yadav, "Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory," *arXiv:2504.19413, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2504.19413)
10. J. Liu et al., "SimpleMem: Efficient Lifelong Memory for LLM Agents," *ICML 2026*. [原文链接](https://arxiv.org/abs/2601.02553)

### 对应 PPT 第 07 页（[跳转到交互演示第 07 页](/slides/llm-inference/#s7)）

1. X. Ning, Z. Lin, Z. Zhou, H. Yang, and Y. Wang, "Skeleton-of-thought: Large language models can do parallel decoding," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2307.15337)
2. M. Liu, A. Zeng, B. Wang, P. Zhang, J. Tang, and Y. Dong, "APAR: LLMs Can Do Auto-Parallel Auto-Regressive Decoding," *arXiv:2401.06761, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2401.06761)
3. G. Rodionov et al., "Hogwild! Inference: Parallel LLM Generation via Concurrent Attention," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-1551)
4. Y. Dong et al., "XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models," *MLSys 2025*. [原文链接](https://doi.org/10.48550/arXiv.2411.15100)
5. C. Snell, J. Lee, K. Xu, and A. Kumar, "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2408.03314)
6. N. Muennighoff, Z. Yang, W. Shi, X. L. Li, L. Fei-Fei, and H. Hajishirzi, "s1: Simple test-time scaling," *EMNLP 2025*. [原文链接](https://doi.org/10.18653/v1/2025.emnlp-main.1025)
7. P. Aggarwal and S. Welleck, "L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning," *COLM 2025*. [原文链接](https://doi.org/10.48550/arXiv.2503.04697)
8. S. Xu, W. Xie, L. Zhao, and P. He, "Chain of Draft: Thinking Faster by Writing Less," *arXiv:2502.18600, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2502.18600)
9. H. Xia, C. T. Leong, W. Wang, Y. Li, and W. Li, "TokenSkip: Controllable Chain-of-Thought Compression in LLMs," *EMNLP 2025*. [原文链接](https://doi.org/10.18653/v1/2025.emnlp-main.165)
10. S. Hao, S. Sukhbaatar, D. Su, X. Li, Z. Hu, and J. Weston, "Training Large Language Models to Reason in a Continuous Latent Space," *COLM 2025*. [原文链接](https://doi.org/10.48550/arXiv.2412.06769)
11. Z. Shen, H. Yan, L. Zhang, Z. Hu, Y. Du, and Y. He, "CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation," *EMNLP 2025*. [原文链接](https://doi.org/10.18653/v1/2025.emnlp-main.36)

---

> **系列导航**：[← 上一章：物理瓶颈与 Roofline](/posts/llm-inference-ch00-roofline-physics/) ｜ [打开交互演示对应章节（P04–P07）](/slides/llm-inference/#s4) ｜ [配套先修路线（Stage 01 · 信息论与序列基础）](/posts/llm-inference-learning-roadmap/#stage-01) ｜ [下一章：模型级架构与压缩 →](/posts/llm-inference-ch02-model-level/)
