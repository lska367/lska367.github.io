---
title: "LLM 高效推理精读（二）：数据级优化——输入压缩、Agent 记忆与测试时预算（P05–P08）"
date: 2026-12-12T11:00:00+08:00
description: "逐页精读 CH 01（P05–P08）：在不修改模型权重前提下，通过自信息剪枝与连续软提示压缩 L_in、以树/图检索与演化式 Agent 记忆控制 L_hist、以可控思考预算、难度路由与预编译文法自动机压降 L_out。"
tags: ["LLM推理", "提示压缩", "Agent记忆", "思考预算", "分章精读"]
series: ["LLM 高效推理 PPT 分章精读"]
math: true
ShowToc: true
TocOpen: true
---

> **系列导航**：[← 上一章：物理边界与推理经济](/posts/llm-inference-ch00-roofline-physics/) ｜ [打开交互演示对应章节（P05–P08）](/slides/llm-inference/#s5) ｜ [配套先修路线（Stage 01 · 信息论与序列基础）](/posts/llm-inference-learning-roadmap/#stage-01) ｜ [本章论文清单](/posts/llm-inference-paper-list/#ch01) ｜ [下一章：模型架构与微缩放低比特 →](/posts/llm-inference-ch02-model-level/)

确立跨代 Roofline 约束与推理经济学目标后，最低侵入性的优化路径是保持模型权重 $\theta$ 与底层引擎不变，直接在**词元流边界**治理三类长度变量：输入提示 $L_{\mathrm{in}}$、外部历史记忆 $L_{\mathrm{hist}}$ 以及测试时输出步数 $L_{\mathrm{out}}$。

![第 01 章：数据级优化与测试时计算漏斗图](/img/llm-inference-ch01-data-flow.svg)

---

## 第 05 页：数据级优化的带约束最优化框架 {#s5}

> **交互式演示直达**：[第 05 页 CH 01 章节导引与漏斗概览](/slides/llm-inference/#s5)

数据级优化（Data-Level Optimization）可形式化为一个带质量下界约束的策略搜索问题：在冻结目标模型参数 $\theta$ 的条件下，寻找输入裁剪、外部记忆召回与输出控制策略 $\pi$，最小化期望推理成本 $C(x_\pi, y_\pi)$ 同时维持任务质量不低于阈值 $Q_{\min}$：

$$
\min_{\pi}\; \mathbb{E}\big[C(x_{\pi}, y_{\pi})\big] \quad \text{s.t.} \quad \mathbb{E}\big[Q(x, y_{\pi})\big] \ge Q_{\min}
$$

若缺失质量约束 $\mathbb{E}[Q] \ge Q_{\min}$，任何成本最小化器都会收敛至“空输入/极短敷衍输出”的退化解。本层沿着一次请求的词元生命周期依次推进三个正交子环节：**1.1 输入压缩**、**1.2 结构化检索与演化记忆**、**1.3 测试时思考预算与结构输出**。

---

## 第 06 页：输入提示压缩与上下文工程——自信息剪枝与连续软提示 {#s6}

> **交互式演示直达**：[第 06 页输入压缩仿真器（含压缩倍率 $r$ 实时熵阈值滑块）](/slides/llm-inference/#s6)

在长文档 RAG、代码仓上下文与多示例提示（Few-shot）中，自然语言往往包含大量句法冗余与低信息密度段落。输入压缩演化出三条代表性技术路径：

### 1.1 离散条件自信息剪枝（Hard Token Pruning）

以 Selective Context（EMNLP 2023）、LLMLingua（EMNLP 2023）与 LongLLMLingua（ACL 2024）为代表，该方法借助参数量远小于目标大模型的小语言模型 $p_{\theta_s}$，逐词评估提示中第 $i$ 个词元的**条件自信息（Conditional Surprisal）**并滤除低于阈值 $\gamma$ 的冗余词元：

$$
\mathcal{I}(x_i) = -\log p_{\theta_s}(x_i \mid x_{\lt i}), \qquad \tilde{x} = (x_i)_{i:\,\mathcal{I}(x_i) \ge \gamma}
$$

- **术语严谨性**：$\mathcal{I}(x_i)$ 严格指单个观测词元的条件自信息量，而非对词表分布取期望后的条件熵。虚词、固定模板和高度可预测的过渡词概率 $p_{\theta_s}$ 接近 $1$，自信息极低，剔除后可保持原相对词序直接送入黑盒或开源大模型。
- **问题感知增强**：LongLLMLingua 进一步按对比困惑度 $\mathcal{I}(x_i \mid \text{no query}) - \mathcal{I}(x_i \mid \text{query})$ 对候选段落重排与自适应配额，将高相关证据前置，缓解长上下文“中间丢失（Lost-in-the-Middle）”现象。

### 1.2 生成式语义摘要重写（Abstractive Compression）

以 RECOMP（ICLR 2024）为代表的路线通过轻量摘要器或抽取器将检索文档改写为句法完整的精简文本：
- 相比离散抽词，保留了完整句法结构与逻辑连词，依然兼容任意闭源 API；
- 工程代价在于摘要器自身需要执行一次自回归解码，若摘要模型体量过大或输出偏长，摘要步骤延迟会部分抵消目标大模型的 Prefill 收益。

### 1.3 连续软提示折叠（Continuous Soft Prompt）

以 Gist Tokens（NeurIPS 2023）、ICAE（ICLR 2024）与 xRAG（NeurIPS 2024）为代表，这类方法跳出离散词表，把数百乃至数千词元的文档编码折叠为极少数连续隐向量（Soft Tokens）：
- 例如 xRAG 将单段检索文档的稠密检索嵌入经轻量投影直接作为 1 个虚拟词元喂入 LLM，在问答场景中大幅削减 Prefill 词数；
- 但连续向量不再是人类可读文本，**无法用于黑盒商业 API**，且须针对特定基座模型微调投影层或适配器，跨模型迁移成本高。

### 1.4 压缩范式对比与失效边界

| 压缩范式 | 代表工作 | 典型压缩倍率 | 黑盒 API 兼容 | 额外训练成本 | 典型失效边界与权衡 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **离散自信息剪枝** | Selective Context, LLMLingua, LongLLMLingua | $2\times$–$6\times$（安全区 $\lesssim 4.5\times$） | 兼容 | 零微调（需小评测模型） | 高自信息 $\neq$ 高任务相关性（如罕见噪声词保留而常见否定词被误删） |
| **生成式摘要重写** | RECOMP | $3\times$–$8\times$ | 兼容 | 需训练轻量摘要器 | 摘要生成本身引入串行解码延迟；抽象改写可能遗漏精确数字/代码符号 |
| **连续软提示折叠** | Gist Tokens, ICAE, xRAG | $10\times$–$100\times+$ | 不兼容 | 须与目标模型联合微调 | 丧失跨模型通用性；极高倍率下多跳细节与精确数值保真度下降 |

---

## 第 07 页：长程检索与演化式 Agent 记忆——从全历史拼接到结构化召回 {#s7}

> **交互式演示直达**：[第 07 页层级/图检索与演化式 Agent 记忆对比动画](/slides/llm-inference/#s7)

当企业知识库达到百万页或 Agent 跨数百轮会话持续运行时，仅靠单次提示压缩无法容纳无限增长的历史上下文 $L_{\mathrm{hist}}$。若将全部历史 $L_{\mathrm{all}}$ 粗暴拼接进提示窗口，稠密自注意力的二次项计算量呈 $\mathcal{O}(L_{\mathrm{all}}^2)$ 膨胀；通过外部结构路由仅按需召回 $k$ 段高度相关片段（每段长 $L_c$），注意力核心计算降为：

$$
C_{\mathrm{attn}} = \mathcal{O}(L_{\mathrm{all}}^2) \xrightarrow{\text{结构路由}} \mathcal{O}\!\big((L_q + k L_c)^2\big), \qquad k L_c \ll L_{\mathrm{all}}
$$

（注：上式刻画 GPU 内稠密注意力二次项，不含外部向量/图索引检索延迟与构建成本。）

### 2.1 从平铺分块 RAG 到树状与图谱结构化检索

传统平铺向量检索（Flat Chunk RAG）容易在跨章节汇总与多跳推理中丢失全局语境，近年研究形成两条结构化路线：
1. **层级抽象树索引（RAPTOR, ICLR 2024；BookRAG, VLDB 2026）**：对文档切片递归聚类并生成多层摘要树或利用原书目录层级索引——面对局部事实查询仅定位叶节点，面对全局主题总结则直接读取高层摘要节点，兼顾粒度与全局视野。
2. **知识图谱融合检索（GraphRAG；HippoRAG, NeurIPS 2024；LightRAG, Findings of EMNLP 2025）**：抽取实体与关系边构建轻量知识图谱；HippoRAG 借鉴海马体索引结合个性化 PageRank 完成单步多跳关联，LightRAG 以双层（实体+主题）键值索引降低图谱维护与查询开销。

### 2.2 面向长程 Agent 的演化式外存记忆

与静态文档库不同，Agent 交互历史不断产生新状态、工具结果与用户偏好变更，催生了类似操作系统的分级记忆架构：
- **虚拟上下文分页隐喻（MemGPT）**：明确区分有限的“热工作窗口”与可持久化“外部归档/回忆存储”，由 Agent 通过工具函数自主触发换入与换出；
- **动态演化的情景图与生命周期压缩（A-MEM, NeurIPS 2025；Zep；Mem0；SimpleMem, ICML 2026）**：将历史交互提炼为带时间戳、属性链接的记忆单元，持续执行去重、冲突消解与冷热归并，使送入大模型的热上下文体积保持近似常数。

### 2.3 方法边界与工程权衡

- **不可逆的召回损失**：一旦检索或记忆抽取阶段漏掉关键事实，下游大模型即便算力再强也无法凭空恢复；
- **写入延迟与时效性（Staleness）**：图谱实体抽取与记忆整理会消耗额外 LLM 调用成本，在状态高频变更的编码/运维 Agent 中必须设计显式失效与版本更新策略。

---

## 第 08 页：测试时扩展与输出加速——可控思考预算、路由与文法约束 {#s8}

> **交互式演示直达**：[第 08 页思考预算帕累托仿真器（含思考预算 $B_{\mathrm{tok}}$ 实时滑块）](/slides/llm-inference/#s8)

输入与历史受控后，处于显存带宽受限区的输出长度 $L_{\mathrm{out}}$ 直接主导 Decode 墙钟时间与服务成本。本页从“控长度”“选路径”“提并发与零重试”三个维度优化输出阶段：

### 3.1 思考预算帕累托控制与精简思维链

在 LRM 深度推理场景下，模型常对已得出的正确结论反复自我怀疑（Overthinking），使延迟继续攀升而准确率进入平台期。该权衡可表述为在思考预算 $B_{\mathrm{tok}}$ 内平衡期望精度与解码代价：

$$
\max_{L_{\mathrm{out}} \le B_{\mathrm{tok}}}\; \mathbb{E}[\mathrm{Acc}(y)] - \lambda \cdot T_{\mathrm{dec}}(L_{\mathrm{out}})
$$

围绕该前沿的代表方案包括：
- **测试时最优分配（Snell et al., ICLR 2025）**：按题目难度自适应选择串行修订或并行验证采样，证明中等难度下合理分配测试时算力可比单纯扩大模型参数更具性价比；
- **显式预算强制与强化长度对齐（s1, EMNLP 2025；L1, COLM 2025）**：s1 通过插入结束标记截断或追加 `"Wait"` 延展思考实现轻量预算控制；L1 则在强化学习奖励中显式约束目标思考词数，使模型学会按预算规划推导节奏；
- **精简中间草稿（Chain of Draft；TokenSkip, EMNLP 2025）**：引导模型以高信息密度极简草稿替代冗长自然语言赘述，或按重要度跳过 CoT 中的低信息中间词元。

### 3.2 难度路由与多模型级联（Routing & Cascading）

并非所有请求都需要千亿级深度推理模型。**FrugalGPT（TMLR 2024）** 通过多模型级联先由低成本模型尝试回答、仅在置信度不足时升级至强模型；**RouteLLM（ICLR 2025）** 基于人类偏好数据训练轻量路由器，在请求进入推理集群前即按难度分流至轻量快模型或强推理模型，在给定成本预算下抬升整体质量。

### 3.3 结构化并行与零重试文法状态机（SoT & XGrammar）

1. **骨架并行展开（Skeleton-of-Thought, ICLR 2024）**：对天然具备“总—分”并列结构的问答，先让模型生成简短大纲，再批量并发展开各分支要点，用批并发换取串行关键路径缩减。
2. **预编译文法掩码（XGrammar, MLSys 2025）**：在函数调用、JSON Schema 与代码生成场景，传统做法常因格式报错触发整轮重试。XGrammar 将上下文无关文法（CFG）拆分为**上下文无关预计算位图**与极少量运行时栈状态校验，在采样前直接施加合法词表掩码：

$$
\tilde{p}_t(v) \propto p_t(v) \cdot \mathbb{I}\!\big[v \in \mathcal{V}_{\mathrm{FSM}}(s_t)\big]
$$

在极低额外解码开销下保证语法合规，大幅减少了格式错误重试造成的冗余输出词元。

### 3.4 边界与本层因果交接

- **硬截断风险**：若未配合答案触发提示（如强制闭合思考标签后输出最终结论），在预算上限处硬截断可能丢失最终结果；
- **并行结构的适用域**：Skeleton-of-Thought 仅适用于各子要点相互独立的开放式阐述，对强前后依赖的数学证明与代码调试无法直接并行拆分；
- **向 CH 02 的因果传递**：数据级优化最终受制于任务的**香农信息熵下界**——不可再删减的关键词元仍须逐层穿越庞大的模型参数与 KV 缓存。要压缩“每一步、每一个词元”的权重与状态体积，演进必然进入**第二层：模型级架构革新与超低比特压缩**（CH 02）。

---

## 本章核验参考文献（按 PPT 页码分组） {#references}

以下条目全部对应交互式演示文稿底部可点击核验的原始论文与工程技术报告；更多跨层脉络请参阅 [精选论文清单与技术演进脉络](/posts/llm-inference-paper-list/#ch01)：

### 对应 PPT 第 06 页（[跳转到交互演示第 06 页](/slides/llm-inference/#s6)）

1. **[T1 里程碑]** H. Jiang, Q. Wu, C.-Y. Lin, Y. Yang, and L. Qiu, "LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models," *EMNLP 2023*. [原文链接](https://doi.org/10.18653/v1/2023.emnlp-main.825)
2. **[T1 里程碑]** H. Jiang et al., "Longllmlingua: Accelerating and enhancing llms in long context scenarios via prompt compression," *ACL 2024*. [原文链接](https://doi.org/10.18653/v1/2024.acl-long.91)
3. **[T1 里程碑]** Y. Li, B. Dong, F. Guerin, and C. Lin, "Compressing Context to Enhance Inference Efficiency of Large Language Models," *EMNLP 2023*. [原文链接](https://doi.org/10.18653/v1/2023.emnlp-main.391)
4. **[T1 里程碑]** J. Mu, X. L. Li, and N. Goodman, "Learning to compress prompts with gist tokens," *NeurIPS 2023*. [原文链接](https://doi.org/10.52202/075280-0848)
5. **[T1 里程碑]** T. Ge, J. Hu, X. Wang, S.-Q. Chen, and F. Wei, "In-context autoencoder for context compression in a large language model," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2307.06945)
6. **[T2 前沿]** X. Cheng et al., "xRAG: Extreme Context Compression for Retrieval-augmented Generation with One Token," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-3476)

### 对应 PPT 第 07 页（[跳转到交互演示第 07 页](/slides/llm-inference/#s7)）

1. **[T2 前沿]** P. Sarthi et al., "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval," *ICLR 2024*. [原文链接](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8a2acd174940dbca361a6398a4f9df91-Abstract-Conference.html)
2. **[T2 前沿]** D. Edge et al., "From Local to Global: A Graph RAG Approach to Query-Focused Summarization," *arXiv:2404.16130, 2024*. [原文链接](https://arxiv.org/abs/2404.16130)
3. **[T2 前沿]** Z. Guo et al., "LightRAG: Simple and Fast Retrieval-Augmented Generation," *Findings of EMNLP 2025*. [原文链接](https://doi.org/10.18653/v1/2025.findings-emnlp.568)
4. **[T1 里程碑]** B. J. Gutiérrez, Y. Shu, Y. Gu, M. Yasunaga, and Y. Su, "HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models," *NeurIPS 2024*. [原文链接](https://arxiv.org/abs/2405.14831)
5. **[T1 里程碑]** C. Packer et al., "MemGPT: Towards LLMs as Operating Systems," *arXiv:2310.08560, 2023*. [原文链接](https://doi.org/10.48550/arXiv.2310.08560)
6. **[T1 里程碑]** W. Xu, Z. Liang, K. Mei, H. Gao, J. Tan, and Y. Zhang, "A-MEM: Agentic Memory for LLM Agents," *NeurIPS 2025*. [原文链接](https://arxiv.org/abs/2502.12110)
7. **[T2 前沿]** P. Chhikara, D. Khant, S. Aryan, T. Singh, and D. Yadav, "Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory," *Frontiers in artificial intelligence and applications, 2025*. [原文链接](https://doi.org/10.3233/faia251160)
8. **[T2 前沿]** P. Rasmussen, P. Paliychuk, T. Beauvais, J. Ryan, and D. Chalef, "Zep: A Temporal Knowledge Graph Architecture for Agent Memory," *arXiv:2501.13956, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2501.13956)
9. **[T2 前沿]** Y. Hu et al., "Memory in the Age of AI Agents," *arXiv:2512.13564, 2025*. [原文链接](https://arxiv.org/abs/2512.13564)

### 对应 PPT 第 08 页（[跳转到交互演示第 08 页](/slides/llm-inference/#s8)）

1. **[T1 里程碑]** N. Muennighoff, Z. Yang, W. Shi, X. L. Li, L. Fei-Fei, and H. Hajishirzi, "s1: Simple test-time scaling," *EMNLP 2025*. [原文链接](https://doi.org/10.18653/v1/2025.emnlp-main.1025)
2. **[T1 里程碑]** C. Snell, J. Lee, K. Xu, and A. Kumar, "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2408.03314)
3. **[T2 前沿]** H. Xia, C. T. Leong, W. Wang, Y. Li, and W. Li, "TokenSkip: Controllable Chain-of-Thought Compression in LLMs," *EMNLP 2025*. [原文链接](https://doi.org/10.18653/v1/2025.emnlp-main.165)
4. **[T2 前沿]** S. Xu, W. Xie, L. Zhao, and P. He, "Chain of Draft: Thinking Faster by Writing Less," *arXiv:2502.18600, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2502.18600)
5. **[T1 里程碑]** X. Ning, Z. Lin, Z. Zhou, H. Yang, and Y. Wang, "Skeleton-of-thought: Large language models can do parallel decoding," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2307.15337)
6. **[T1 里程碑]** Y. Dong et al., "XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models," *MLSys 2025*. [原文链接](https://doi.org/10.48550/arXiv.2411.15100)
7. **[T1 里程碑]** L. Chen, M. Zaharia, and J. Zou, "Frugalgpt: How to use large language models while reducing cost and improving performance," *TMLR, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2305.05176)
8. **[T2 前沿]** I. Ong et al., "RouteLLM: Learning to Route LLMs with Preference Data," *ICLR 2025*. [原文链接](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html)

### 本章正文延伸参考（前沿论文与工程报告）

1. F. Xu, W. Shi, and E. Choi, "Recomp: Improving retrieval-augmented lms with compression and selective augmentation," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2310.04408)
2. **[T2 前沿]** S. Wang, Y. Zhou, and Y. Fang, "BookRAG: A Hierarchical Structure-aware Index-based Approach for Retrieval-Augmented Generation on Complex Documents," *VLDB 2026*. [原文链接](https://doi.org/10.14778/3819518.3819556)
3. **[T2 前沿]** J. Liu et al., "SimpleMem: Efficient Lifelong Memory for LLM Agents," *ICML 2026*. [原文链接](https://arxiv.org/abs/2601.02553)
4. **[T2 前沿]** P. Aggarwal and S. Welleck, "L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning," *COLM 2025*. [原文链接](https://doi.org/10.48550/arXiv.2503.04697)

---

> **系列导航**：[← 上一章：物理边界与推理经济](/posts/llm-inference-ch00-roofline-physics/) ｜ [打开交互演示对应章节（P05–P08）](/slides/llm-inference/#s5) ｜ [配套先修路线（Stage 01 · 信息论与序列基础）](/posts/llm-inference-learning-roadmap/#stage-01) ｜ [本章论文清单](/posts/llm-inference-paper-list/#ch01) ｜ [下一章：模型架构与微缩放低比特 →](/posts/llm-inference-ch02-model-level/)
