---
title: "LLM 高效推理精选论文清单与技术演进脉络（2022–2026）"
date: 2026-12-12T10:00:00+08:00
description: "按六层全栈架构与演进脉络梳理大模型高效推理的里程碑论文、2025–2026 前沿研究与一线工程技术报告，附分级标注、可核验原文链接与交互演示直达。"
tags: ["LLM推理", "论文清单", "技术演进", "前沿综述", "系统优化"]
math: false
---

大模型推理优化在 2022–2026 年间经历了从“单卡算子与显存压缩”向“LRM 长思维链经济学、微缩放 FP4、Wide-EP 专家并行与分布式 KV 内存池”的深刻演进。本文作为 [32 页交互式演示文稿](/slides/llm-inference/) 与 [6 篇分章深度精读](/posts/llm-inference-interactive-slides/) 的长期维护开源阅读清单，按六层全栈因果架构筛选代表性学术论文与一线工程技术报告，全部条目均附可核验原文链接（DOI / arXiv / 官方工程文档）与对应演示页直达。

> **分级标注说明（客观收敛，不作绝对化排序）**：
> - **`T1 里程碑`**：定义关键问题范式、奠定理论边界或被工业界广泛采用的基础性论文与系统报告；
> - **`T2 前沿`**：2024–2026 年在顶会与开源生态中推动架构、内核、调度或硬件边界的高关注前沿工作。

---

## 2022–2026 技术演进脉络全景 {#evolution-timeline}

![LLM 高效推理技术演进脉络（2022–2026）](/img/llm-inference-evolution-timeline.svg)

### 分角色阅读顺序建议 {#reading-order}

| 读者画像 | 推荐阅读顺序 | 建议同步配合 |
| :--- | :--- | :--- |
| **初学者 / 跨方向转入** | [权威综述](#surveys)（读 2–3 篇）→ [CH 00 物理边界](#ch00) → 各章 **`T1 里程碑`** | 配合 [英文先修学习路线](/posts/llm-inference-learning-roadmap/) 与 [32 页交互演示](/slides/llm-inference/) |
| **推理引擎与集群工程师** | [一线工程报告](#tech-blogs) → [开源框架横评](#open-source-stack) → [CH 03 内核](#ch03) & [CH 04 分布式服务](#ch04) | 重点精读 [CH 03 精读](/posts/llm-inference-ch03-engine-kernels/) 与 [CH 04 精读](/posts/llm-inference-ch04-distributed-serving/) |
| **算法与体系结构研究者** | [CH 02 架构与 FP4](#ch02)（NSA / MLA / DeltaNet / NVFP4）→ [CH 01 测试时计算](#ch01) → [CH 05 硬件协同](#ch05) | 结合各章 `T2 前沿` 边界权衡识别开放研究问题 |

### 快速章节索引 {#quick-index}

| 分区 | 涵盖主线 | 对应分章精读 | 交互演示直达 |
| :--- | :--- | :--- | :--- |
| [权威综述与理论框架](#surveys) | 三层分类学、Roofline、LRM 推理与 KV 内存层次综述 | [演示总览](/posts/llm-inference-interactive-slides/) | [P02 全景](/slides/llm-inference/#s2) |
| [CH 00 · 物理边界与推理经济学](#ch00) | Roofline 拐点、Hopper/Blackwell 硬件反思、LRM 与 Agent 负载 | [CH 00 精读](/posts/llm-inference-ch00-roofline-physics/) | [P01–P04](/slides/llm-inference/#s3) |
| [CH 01 · 数据级与测试时计算](#ch01) | 提示剪枝、GraphRAG / Agent 记忆、思考预算与文法 FSM | [CH 01 精读](/posts/llm-inference-ch01-data-level/) | [P05–P08](/slides/llm-inference/#s5) |
| [CH 02 · 模型架构与超低比特](#ch02) | MoE、MLA、NSA/MoBA、DeltaNet、NVFP4、2:4 剪枝、SVD/OPD | [CH 02 精读](/posts/llm-inference-ch02-model-level/) | [P09–P16](/slides/llm-inference/#s9) |
| [CH 03 · 单机引擎与并行解码](#ch03) | FA-3/4、FlashMLA、DeepGEMM、EAGLE-3/MTP、dLLM、异构卸载 | [CH 03 精读](/posts/llm-inference-ch03-engine-kernels/) | [P17–P21](/slides/llm-inference/#s17) |
| [CH 04 · 分布式服务与 KV 池](#ch04) | Paged/Radix、连续/分块调度、PD/AF 解耦、Wide-EP、KV 池 | [CH 04 精读](/posts/llm-inference-ch04-distributed-serving/) | [P22–P28](/slides/llm-inference/#s22) |
| [CH 05 · 硅片硬件与近存协同](#ch05) | NVL72 超节点、HBM-PIM 近存计算、LUT 张量核与集群仿真 | [CH 05 精读](/posts/llm-inference-ch05-hardware-synergy/) | [P29–P32](/slides/llm-inference/#s29) |
| [一线开源工程报告与系统文档](#tech-blogs) | DeepSeek / NVIDIA / vLLM / SGLang / PyTorch / Thinking Machines | [学习路线 Stage 04](/posts/llm-inference-learning-roadmap/#stage-04) | [P28 矩阵](/slides/llm-inference/#s28) |
| [六大开源推理框架定位速查](#open-source-stack) | vLLM V1 · SGLang · TensorRT-LLM · Dynamo · LMCache · Mooncake | [CH 04 框架横评](/posts/llm-inference-ch04-distributed-serving/) | [P28 矩阵](/slides/llm-inference/#s28) |

---

## 六大开源推理框架与基础设施定位速查 {#open-source-stack}

工业界已形成“执行引擎层（vLLM / SGLang / TensorRT-LLM）× 分布式控制面与全局 KV 池层（NVIDIA Dynamo / LMCache / Mooncake）”的分工格局。不同框架在模型 Day-0 支持、硬件编译极限与控制面复杂度间各有取舍：

| 框架 / 基础设施 | 核心定位 | 代表技术机制 | 典型适用场景与工程边界 | 官方入口 |
| :--- | :--- | :--- | :--- | :--- |
| **vLLM (V1)** | 通用在线推理引擎与生态枢纽 | PagedAttention、V1 零开销调度循环、Chunked Prefill、多后端量化与投机解码 | 模型 Day-0 支持最快、生态插件广；超大规模跨机 Wide-EP/KV 池需配合外部控制面或插件 | [Docs](https://docs.vllm.ai/en/latest/) · [GitHub](https://github.com/vllm-project/vllm) · [Blog](https://vllm.ai/blog) |
| **SGLang** | 前缀密集、Agentic 与大规模 Wide-EP 引擎 | RadixAttention 前缀树、XGrammar 零开销受限解码、HiCache、DeepEP/PD 解耦 | 多轮对话、结构化输出与 DeepSeek 类 MoE 集群表现突出；高度定制内核与新硬件适配需紧跟社区版本 | [Docs](https://docs.sglang.io/) · [GitHub](https://github.com/sgl-project/sglang) · [LMSYS](https://www.lmsys.org/blog/) |
| **TensorRT-LLM** | NVIDIA 硅片极致性能编译运行时 | 原生 Hopper/Blackwell FP8/NVFP4 Tensor Core 融合核、C++ 运行时与图优化 | 面向固定主力模型在 H100/B200/NVL72 压榨延迟与吞吐极限；异构非 NVIDIA 硬件受限、定制实验迭代略重 | [Docs](https://nvidia.github.io/TensorRT-LLM/) · [GitHub](https://github.com/NVIDIA/TensorRT-LLM) |
| **NVIDIA Dynamo** | 数据中心级 PD 解耦与多节点编排控制面 | NIXL 高速 KV 传输层、KV-Aware 智能前缀路由、动态 P:D 弹性扩缩 Planner | 适合多引擎（vLLM/SGLang/TRT-LLM）大规模集群编排与推理模型调度；中小规模单机部署引入额外运维复杂度 | [Docs](https://docs.nvidia.com/dynamo/) · [GitHub](https://github.com/ai-dynamo/dynamo) |
| **LMCache** | 跨引擎分级 KV 缓存扩展层 | GPU/CPU DRAM/NVMe/网络多级 KV 存储、CacheGen 压缩、CacheBlend 跨块复用 | 适合长文 RAG、多轮 Agent 与跨实例前缀共享；依赖足够的 CPU 内存/网络带宽，短前缀收益有限 | [Docs](https://docs.lmcache.ai/) · [GitHub](https://github.com/LMCache/LMCache) |
| **Mooncake** | 以 KVCache 为中心的解耦存储与传输引擎 | 零拷贝 RDMA Transfer Engine、全局分布式 DRAM/SSD KV 池与 Conductor 调度 | 适合超长上下文与高缓存命中率生产集群；依赖高速 RDMA 网络，需做好多租户隔离与淘汰策略 | [Docs](https://kvcache-ai.github.io/Mooncake/) · [GitHub](https://github.com/kvcache-ai/Mooncake) |

---

## 权威综述与理论框架 {#surveys}

涵盖数据-模型-系统三层统一分类学、Roofline 性能建模、LRM 推理经济学、分布式 KV 内存层次与扩散/投机解码等权威综述，适合快速建立全局视野。 配套精读：[交互演示总览](/posts/llm-inference-interactive-slides/)。

| 分级 | 年份 / 出处 | 论文 / 技术报告（原文链接） | 核心机制与边界要点 | 演示直达 |
| :--- | :--- | :--- | :--- | :--- |
| **T1 里程碑** | 2026 · IEEE TPAMI | **LRM Inference Survey** — [Efficient Inference for Large Reasoning Models: A Survey](https://doi.org/10.1109/tpami.2026.3701928) | IEEE TPAMI 2026 系统综述大推理模型（LRM）高效推理，覆盖思考预算控制、稀疏注意力与长解码服务。 | [P02](/slides/llm-inference/#s2) · [P04](/slides/llm-inference/#s4) · [P32](/slides/llm-inference/#s32) |
| **T1 里程碑** | 2026 · arXiv:2607.02574 | **KV Memory Hierarchy Survey** — [From Tensor Buffer to Distributed Memory Hierarchy: A Survey of KV Cache Management for LLM Serving](https://doi.org/10.48550/arXiv.2607.02574) | 2026 综述 KV Cache 从单卡张量缓冲演进至 GPU-DRAM-NVMe-RDMA 分布式内存层次的全栈架构。 | [P02](/slides/llm-inference/#s2) · [P32](/slides/llm-inference/#s32) |
| **T1 里程碑** | 2025 · ACM Computing Surveys | **LLM Serving Survey** — [Towards efficient generative large language model serving: A survey from algorithms to systems](https://doi.org/10.1145/3754448) | ACM Computing Surveys 2025 系统梳理从算法到分布式服务集群的端到端 LLM 推理服务架构。 | [P02](/slides/llm-inference/#s2) |
| **T1 里程碑** | 2024 · TACL | **Compression Survey** — [A survey on model compression for large language models](https://doi.org/10.1162/tacl_a_00704) | TACL 2024 系统评估量化、剪枝、蒸馏与低秩分解在大型语言模型上的精度-效率权衡。 | [P02 全景](/slides/llm-inference/#s2) |
| **T1 里程碑** | 2024 · arXiv:2404.14294 | **LLM Inference Survey** — [A Survey on Efficient Inference for Large Language Models](https://doi.org/10.48550/arXiv.2404.14294) | 建立数据-模型-系统三层 LLM 高效推理统一分类学框架，梳理算法压缩与系统调度的协同边界。 | [P02](/slides/llm-inference/#s2) · [P32](/slides/llm-inference/#s32) |
| **T1 里程碑** | 2024 · arXiv:2402.16363 | **Roofline Insights** — [LLM Inference Unveiled: Survey and Roofline Model Insights](https://doi.org/10.48550/arXiv.2402.16363) | 基于 Roofline 模型定量剖析 Prefill 算力受限与 Decode 带宽受限的临界点及优化杠杆。 | [P03](/slides/llm-inference/#s3) |
| T2 前沿 | 2026 · ACM TIST | [A Survey on Inference Engines for Large Language Models: Perspectives on Optimization and Efficiency](https://doi.org/10.1145/3803798) | 面向 LLM 推理引擎（vLLM/SGLang/TensorRT-LLM 等）的架构优化与效率对比综述 | [P02 全景](/slides/llm-inference/#s2) |
| T2 前沿 | 2026 · arXiv:2604.00626 | [A Survey of On-Policy Distillation for Large Language Models](https://doi.org/10.48550/arXiv.2604.00626) | 在线策略蒸馏（On-Policy Distillation）全景综述，系统梳理 2024–2026 年 OPD 范式与推理压缩实践 | [P02 全景](/slides/llm-inference/#s2) |
| T2 前沿 | 2025 · TMLR | [Efficient Reasoning Models: A Survey](https://doi.org/10.48550/arXiv.2504.10903) | 聚焦高效推理模型（Efficient Reasoning Models）的训练、解码与压缩全景综述 | [P02 全景](/slides/llm-inference/#s2) |
| T2 前沿 | 2025 · TMLR | [Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models](https://doi.org/10.48550/arXiv.2503.16419) | 《Stop Overthinking》综述：系统分析大模型“过度思考”现象及高效推理方法体系 | [P02 全景](/slides/llm-inference/#s2) |
| T2 前沿 | 2025 · arXiv:2503.07137 | **MoE Comprehensive Survey** — [A Comprehensive Survey of Mixture-of-Experts: Algorithms, Theory, and Applications](https://arxiv.org/abs/2503.07137) | 全面梳理 Mixture-of-Experts 路由算法、负载均衡理论、系统并行通信与推理部署优化路径。 | [P10](/slides/llm-inference/#s10) |
| T2 前沿 | 2025 · arXiv:2506.21901 | **LLM Inference Systems Survey** — [A Survey of LLM Inference Systems](https://arxiv.org/abs/2506.21901) | 系统梳理 2024–2025 大模型推理系统全栈技术，涵盖注意力内核、分页内存、PD 解耦与多节点服务调度。 | [P02](/slides/llm-inference/#s2) |
| T2 前沿 | 2025 · arXiv:2508.10875 | **Diffusion LLM Survey** — [A Survey on Diffusion Language Models](https://arxiv.org/abs/2508.10875) | 系统综述离散/块扩散语言模型的数学框架、KV 缓存加速技术与相对自回归模型的工程权衡。 | [P02 全景](/slides/llm-inference/#s2) |
| T2 前沿 | 2025 · arXiv:2512.13564 | **Memory in AI Agents Survey** — [Memory in the Age of AI Agents](https://arxiv.org/abs/2512.13564) | 高引智能体记忆系统综述，统一刻画工作记忆、情景记忆与外部存储层次在长程多轮 Agent 中的组织与检索。 | [P07](/slides/llm-inference/#s7) |
| T2 前沿 | 2025 · arXiv:2502.19732 | **Speculative Decoding Survey** — [Speculative Decoding and Beyond: An In-Depth Survey of Techniques](https://arxiv.org/abs/2502.19732) | 深入综述草稿模型、特征外推（EAGLE）、多词头预测与树状并行验证等投机解码谱系与批量扩展边界。 | [P02 全景](/slides/llm-inference/#s2) |

---

## CH 00 · 物理边界、Roofline 建模与推理经济学 {#ch00}

围绕算术强度拐点 `I* = Peak / BW`、Hopper/Blackwell 硬件反思、测试时推理扩展（LRM）成本建模与云原生生产负载画像。 配套精读：[CH 00 深度精读](/posts/llm-inference-ch00-roofline-physics/)。

| 分级 | 年份 / 出处 | 论文 / 技术报告（原文链接） | 核心机制与边界要点 | 演示直达 |
| :--- | :--- | :--- | :--- | :--- |
| **T1 里程碑** | HPCA 2026 | **Dynamic Reasoning Cost** — [The Cost of Dynamic Reasoning: Demystifying AI Agents and Test-Time Scaling from an AI Infrastructure Perspective](https://doi.org/10.1109/hpca68181.2026.11408569) | HPCA 2026 从 AI 基础设施视角解构 Agent 与测试时扩展的动态延迟、显存波动与系统成本。 | [P04](/slides/llm-inference/#s4) |
| **T1 里程碑** | ISCA 2026 | **Inference Scaling Principles** — [Understanding Inference Scaling for LLMs: Bottlenecks, Trade-offs, and Performance Principles](https://doi.org/10.1109/isca66397.2026.00084) | ISCA 2026 系统提炼 LLM 推理扩展的硬件瓶颈、并行权衡与成本最优性能原则。 | [P03](/slides/llm-inference/#s3) |
| **T1 里程碑** | 2025 · Nature | [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://doi.org/10.1038/s41586-025-09422-z) | Nature 2025 验证纯强化学习涌现长思维链推理能力，触发推理负载向超长输出与高 Decode 占比迁移。 | [P04](/slides/llm-inference/#s4) |
| **T1 里程碑** | ISCA 2025 | **DeepSeek-V3 Hardware** — [Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures](https://doi.org/10.1145/3695053.3731412) | ISCA 2025 深度复盘 DeepSeek-V3 在 FP8、MLA、跨节点 EP 与互连带宽上的硬件反思与协同边界。 | [P03](/slides/llm-inference/#s3) · [P30](/slides/llm-inference/#s30) |
| **T1 里程碑** | NeurIPS 2017 | **Transformer** — [Attention is all you need](https://doi.org/10.48550/arXiv.1706.03762) | 提出自注意力与并行前馈架构，其二次注意力复杂度与 KV 状态增长定义后续全部高效推理问题。 | [P02–P04](/slides/llm-inference/#s3) |
| **T1 里程碑** | 2009 · Communications of the ACM | [Roofline: an insightful visual performance model for multicore architectures](https://doi.org/10.1145/1498765.1498785) | 提出计算强度与内存带宽双上限的 Roofline 可视化性能模型，奠定 LLM Prefill/Decode 算力-带宽瓶颈定量分析基础。 | [P02](/slides/llm-inference/#s2) · [P03](/slides/llm-inference/#s3) |
| T2 前沿 | HPCA 2026 | **ByteDance Serving Traces** — [Characterizing Cloud-Native LLM Inference at ByteDance and Exposing Optimization Challenges and Opportunities for Future AI Accelerators](https://doi.org/10.1109/hpca68181.2026.11408526) | HPCA 2026 披露字节跳动云原生 LLM 生产推理负载特征，揭示长尾请求与未来加速器优化方向。 | [P04](/slides/llm-inference/#s4) |
| T2 前沿 | VLDB 2026 | [Data Management for Agentic Memory: Foundations, Systems, and Challenges](https://doi.org/10.14778/3827998.3828145) | Data Management for Agentic Memory（VLDB 2026 Tutorial）：从数据管理视角系统综述智能体记忆系统的算子、存储与优化挑战。 | [P02–P04](/slides/llm-inference/#s3) |
| T2 前沿 | VLDB 2026 | [RAGPerf: An End-to-End Benchmarking Framework for Retrieval-Augmented Generation Systems](https://doi.org/10.14778/3836663.3836718) | RAGPerf：细粒度组件解耦的端到端 RAG 系统性能与质量基准测试框架（覆盖主流向量库与多模态负载）。 | [P02–P04](/slides/llm-inference/#s3) |
| T2 前沿 | NSDI 2026 | [ServeGen: Workload Characterization and Generation of Large Language Model Serving in Production](https://www.usenix.org/conference/nsdi26/presentation/xiang-servegen) | 剖析阿里云真实生产多模态及慢思考推理模型服务 Trace，推出逼真按客户画像合成的负载生成器 ServeGen（已开源）。 | [P02–P04](/slides/llm-inference/#s3) |
| T2 前沿 | ISPASS 2026 | [LLMServingSim 2.0: A Unified Simulator for Heterogeneous and Disaggregated LLM Serving Infrastructure](https://doi.org/10.1109/ispass69572.2026.00012) | LLMServingSim 2.0：面向异构加速器与 PD 分离基础设施的软硬件协同统一仿真器 | [P02–P04](/slides/llm-inference/#s3) |
| T2 前沿 | VLDB 2025 | [Database Perspective on LLM Inference Systems](https://doi.org/10.14778/3750601.3750703) | Database Perspective on LLM Inference Systems（VLDB 2025 Tutorial）：从数据库请求处理、执行优化与内存管理三大视角系统梳理 LLM 推理系统。 | [P02–P04](/slides/llm-inference/#s3) |
| T2 前沿 | 2025 · arXiv:2507.20534 | [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534) | 万亿参数稀疏 MoE 开源智能体模型（32B 激活），采用 MLA 与大规模工具调用合成数据训练。 | [P02–P04](/slides/llm-inference/#s3) |
| T2 前沿 | 2025 · arXiv:2505.09388 | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) | 统一支持思考/非思考双模式与可控思考预算的开源 Dense/MoE 模型族，揭示测试时算力弹性分配范式。 | [P10](/slides/llm-inference/#s10) |

---

## CH 01 · 数据级优化、Agent 记忆与测试时计算 {#ch01}

从源头缩减有效序列长度 `L_in / L_hist / L_out`：提示自信息剪枝、软提示压缩、层级/图谱 RAG、演化式 Agent 记忆、可控思考预算与预编译文法约束。 配套精读：[CH 01 深度精读](/posts/llm-inference-ch01-data-level/)。

| 分级 | 年份 / 出处 | 论文 / 技术报告（原文链接） | 核心机制与边界要点 | 演示直达 |
| :--- | :--- | :--- | :--- | :--- |
| **T1 里程碑** | NeurIPS 2025 | [A-MEM: Agentic Memory for LLM Agents](https://arxiv.org/abs/2502.12110) | NeurIPS 2025 基于 Zettelkasten 理念构建自演化互联笔记网络，动态组织与更新长程 Agent 记忆。 | [P07](/slides/llm-inference/#s7) |
| **T1 里程碑** | ICLR 2025 | **Test-Time Scaling** — [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://doi.org/10.48550/arXiv.2408.03314) | ICLR 2025 定量证明按题目难度动态分配测试时算力（搜索/修订）可比单纯扩大参数更高效。 | [P04](/slides/llm-inference/#s4) · [P08](/slides/llm-inference/#s8) |
| **T1 里程碑** | MLSys 2025 | [XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://doi.org/10.48550/arXiv.2411.15100) | MLSys 2025 通过预编译上下文无关文法下推自动机掩码，将结构化 JSON/代码受限解码 CPU 开销降至微秒级。 | [P08](/slides/llm-inference/#s8) |
| **T1 里程碑** | EMNLP 2025 | **s1 Budget Forcing** — [s1: Simple test-time scaling](https://doi.org/10.18653/v1/2025.emnlp-main.1025) | EMNLP 2025 提出简单可控的测试时思考预算强控机制（Wait/截断），揭示思考长度与精度饱和曲线。 | [P08](/slides/llm-inference/#s8) |
| **T1 里程碑** | NeurIPS 2024 | **SGLang (RadixAttention)** — [Efficiently Programming Large Language Models using SGLang](https://doi.org/10.48550/arXiv.2312.07104) | NeurIPS 2024 用基数树（Radix Tree）自动维护跨请求多轮前缀 KV 缓存，并协同压缩有限状态机加速结构化输出。 | [P23](/slides/llm-inference/#s23) |
| **T1 里程碑** | 2024 · TMLR | [Frugalgpt: How to use large language models while reducing cost and improving performance](https://doi.org/10.48550/arXiv.2305.05176) | TMLR 2024 通过模型级联路由与提示优化在保证质量前提下大幅降低多模型推理 API 总成本。 | [P08](/slides/llm-inference/#s8) |
| **T1 里程碑** | NeurIPS 2024 | [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831) | NeurIPS 2024 借鉴海马体索引理论以知识图谱 + 个性化 PageRank 支持单步多跳长程检索。 | [P07](/slides/llm-inference/#s7) |
| **T1 里程碑** | ICLR 2024 | **ICAE** — [In-context autoencoder for context compression in a large language model](https://doi.org/10.48550/arXiv.2307.06945) | ICLR 2024 使用上下文自编码器将长文本压缩为紧凑记忆槽，平衡压缩倍率与精确信息召回。 | [P06](/slides/llm-inference/#s6) |
| **T1 里程碑** | ACL 2024 | [Longllmlingua: Accelerating and enhancing llms in long context scenarios via prompt compression](https://doi.org/10.18653/v1/2024.acl-long.91) | ACL 2024 引入问题感知粗细粒度 Prompt 压缩，显著缓解长上下文“迷失中间”与 Prefill 开销。 | [P06](/slides/llm-inference/#s6) |
| **T1 里程碑** | ICLR 2024 | [Skeleton-of-thought: Large language models can do parallel decoding](https://doi.org/10.48550/arXiv.2307.15337) | ICLR 2024 先生成回答骨架再并行填充各分支以降低端到端延迟，但对强串行逻辑推导不适用。 | [P08](/slides/llm-inference/#s8) |
| **T1 里程碑** | EMNLP 2023 | **Selective Context** — [Compressing Context to Enhance Inference Efficiency of Large Language Models](https://doi.org/10.18653/v1/2023.emnlp-main.391) | EMNLP 2023 利用自信息量过滤低信息量词汇单元，奠定离散自信息提示剪枝范式。 | [P06](/slides/llm-inference/#s6) |
| **T1 里程碑** | EMNLP 2023 | [LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models](https://doi.org/10.18653/v1/2023.emnlp-main.825) | EMNLP 2023 基于小模型自信息（困惑度）动态裁剪冗余 Prompt token，需权衡高倍率下的语义保真边界。 | [P06](/slides/llm-inference/#s6) |
| **T1 里程碑** | NeurIPS 2023 | [Learning to compress prompts with gist tokens](https://doi.org/10.52202/075280-0848) | NeurIPS 2023 通过注意力掩码将冗长系统提示折叠为极短连续软提示 token，但需模型微调且跨模型不可迁移。 | [P06](/slides/llm-inference/#s6) |
| T2 前沿 | ACL 2026 | [Agentic Memory: Learning Unified Long-Term and Short-Term Memory Management for Large Language Model Agents](https://arxiv.org/abs/2601.01885) | AgeMem (Agentic Memory)：将长期记忆 (LTM) 与短期记忆 (STM) 管理统一内化为智能体可调用的工具动作，通过三阶段渐进 RL 与步级 GRPO 联合优化。 | [P05–P08](/slides/llm-inference/#s5) |
| T2 前沿 | VLDB 2026 | [BookRAG: A Hierarchical Structure-aware Index-based Approach for Retrieval-Augmented Generation on Complex Documents](https://doi.org/10.14778/3819518.3819556) | BookRAG：针对书籍、手册等强层级结构长文档提出 BookIndex 树-图混合索引与信息觅食启发式智能体检索框架。 | [P05–P08](/slides/llm-inference/#s5) |
| T2 前沿 | OSDI 2026 | [Breaking the Reward Barrier: Accelerating Tree-of-Thought Reasoning via Speculative Exploration](https://www.usenix.org/conference/osdi26/presentation/zhong) | 针对思维树（ToT）推理中的“奖励同步屏障”瓶颈，提出投机路径探索与并行加速系统 SPEX。 | [P05–P08](/slides/llm-inference/#s5) |
| T2 前沿 | ICLR 2026 | [MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents](https://arxiv.org/abs/2506.15841) | MEM1：通过端到端强化学习协同记忆整合与推理，使长程交互 Agent 在恒定（O(1)）内存开销下完成多跳任务。 | [P05–P08](/slides/llm-inference/#s5) |
| T2 前沿 | VLDB 2026 | [MGRAG: Semantic Subgraph Matching and Graph-Aware Caching for Multimodal Retrieval-Augmented Generation](https://doi.org/10.14778/3819518.3819565) | MGRAG：面向多模态长文档的知识图谱按需惰性构建、路径级语义子图匹配与事件感知 KV-Cache 选择性重算框架。 | [P05–P08](/slides/llm-inference/#s5) |
| T2 前沿 | ICLR 2026 | [MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent](https://arxiv.org/abs/2507.02259) | MemAgent：基于多轮独立上下文强化学习 (扩展 DAPO) 训练的覆写式记忆智能体，将长文本处理推向线性复杂度且无损外推至数百万 Token。 | [P05–P08](/slides/llm-inference/#s5) |
| T2 前沿 | VLDB 2026 | [Private LLM Inference with Homomorphic Encryption](https://doi.org/10.14778/3827998.3828152) | Private LLM Inference with Homomorphic Encryption（VLDB 2026 Tutorial）：系统讲授基于全同态加密 (FHE) 的隐私保护端到端大模型推理技术。 | [P05–P08](/slides/llm-inference/#s5) |
| T2 前沿 | VLDB 2026 | [QA-GraphRAG: Query-Adaptive Plug-and-Play Retrieval Integration for Graph-based Retrieval-Augmented Generation](https://doi.org/10.14778/3819518.3819546) | QA-GraphRAG：为 GraphRAG 提供查询自适应即插即用检索路由，区分局部事实型与全局多跳型查询避免简单查询冗余。 | [P05–P08](/slides/llm-inference/#s5) |
| T2 前沿 | Findings of EMNLP 2025 | [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://doi.org/10.18653/v1/2025.findings-emnlp.568) | 双层（局部实体+全局主题）轻量化图谱检索，较传统 GraphRAG 大幅降低索引与查询 token 开销。 | [P07](/slides/llm-inference/#s7) |
| T2 前沿 | ICLR 2025 | [RouteLLM: Learning to Route LLMs with Preference Data](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html) | 基于人类偏好数据训练强弱模型动态路由器，在保持任务质量下将大部分简单请求分流至小模型降本。 | [P08](/slides/llm-inference/#s8) |
| T2 前沿 | EMNLP 2025 | [TokenSkip: Controllable Chain-of-Thought Compression in LLMs](https://doi.org/10.18653/v1/2025.emnlp-main.165) | EMNLP 2025 按语义重要性可控跳过思维链冗余步骤，在可控压缩比下缓解过度思考延迟。 | [P08](/slides/llm-inference/#s8) |
| T2 前沿 | 2025 · arXiv:2502.18600 | [Chain of Draft: Thinking Faster by Writing Less](https://doi.org/10.48550/arXiv.2502.18600) | 引导推理模型仅输出精炼关键中间草稿，显著缩短输出 token 数同时保持数学与逻辑准确率。 | [P08](/slides/llm-inference/#s8) |
| T2 前沿 | 2025 · arXiv:2501.12599 | [Kimi k1.5: Scaling Reinforcement Learning with LLMs](https://arxiv.org/abs/2501.12599) | 长上下文强化学习推理模型技术报告，系统探讨长思维链扩展、长度惩罚与长到短推理压缩权衡。 | [P04](/slides/llm-inference/#s4) |
| T2 前沿 | 2025 · Frontiers in artificial intelligence and applications | [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://doi.org/10.3233/faia251160) | 构建面向生产级多轮 AI Agent 的可扩展实体提取与图谱长期记忆层，降低历史上下文 token 膨胀。 | [P07](/slides/llm-inference/#s7) |
| T2 前沿 | 2025 · arXiv:2501.13956 | [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://doi.org/10.48550/arXiv.2501.13956) | 采用时序知识图谱统一建模动态变化的实体与历史事实，支撑多轮 Agent 记忆一致性与低延迟召回。 | [P07](/slides/llm-inference/#s7) |
| T2 前沿 | ICLR 2024 | [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8a2acd174940dbca361a6398a4f9df91-Abstract-Conference.html) | 递归聚类摘要树索引机制，实现跨层级粒度的长文档检索增强，替代全历史上下文拼接。 | [P07](/slides/llm-inference/#s7) |
| T2 前沿 | NeurIPS 2024 | [xRAG: Extreme Context Compression for Retrieval-augmented Generation with One Token](https://doi.org/10.52202/079017-3476) | NeurIPS 2024 将检索文档嵌入直接投影为单 token 软表示，大幅削减 RAG 输入长度但牺牲逐字引用精度。 | [P06](/slides/llm-inference/#s6) |
| T2 前沿 | 2024 · arXiv:2404.16130 | **GraphRAG** — [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130) | 基于实体知识图谱与社区分层摘要的全局问答检索框架，解决长文档跨段落综合查询瓶颈。 | [P07](/slides/llm-inference/#s7) |

---

## CH 02 · 模型级架构革新与超低比特压缩 {#ch02}

压低单步前向激活参数 `P_act`、键值体积 `M_kv` 与表示位宽 `b`：细粒度 MoE、MLA 吸收、NSA/MoBA 原生块稀疏、Mamba/DeltaNet 混合架构、正交旋转与 NVFP4/MXFP4 微缩放量化、2:4 剪枝、头分工 KV 驱逐及 SVD/在线策略蒸馏。 配套精读：[CH 02 深度精读](/posts/llm-inference-ch02-model-level/)。

| 分级 | 年份 / 出处 | 论文 / 技术报告（原文链接） | 核心机制与边界要点 | 演示直达 |
| :--- | :--- | :--- | :--- | :--- |
| **T1 里程碑** | ICLR 2026 | **Microscaling FP4 Analysis** — [Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization](https://doi.org/10.48550/arXiv.2509.23202) | ICLR 2026 深度剖析 MXFP4 硬件承诺与实测性能/精度落差，提出面向推理的优化缩放策略。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | ICLR 2026 | [Mamba-3: Improved Sequence Modeling using State Space Principles](https://doi.org/10.48550/arXiv.2603.15569) | ICLR 2026 改进状态空间离散化与表达能力，进一步缩小纯线性递归模型与注意力在复杂检索任务上的差距。 | [P13](/slides/llm-inference/#s13) |
| **T1 里程碑** | ICLR 2025 | [DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads](https://doi.org/10.48550/arXiv.2410.10819) | ICLR 2025 将注意力头区分为全量检索头与流式窗口头，仅对少量检索头保留完整 KV 缓存。 | [P15](/slides/llm-inference/#s15) |
| **T1 里程碑** | NeurIPS 2025 | [FP4 All the Way: Fully Quantized Training of LLMs](https://doi.org/10.52202/085713-3049) | NeurIPS 2025 探索前向、反向与权重梯度全链路 4-bit 浮点量化训练，分析微缩放块大小与收敛边界。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | ICLR 2025 | **Gated DeltaNet** — [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://doi.org/10.48550/arXiv.2412.06464) | ICLR 2025 融合指数衰减门控与 Delta 规则精确擦写更新，显著提升线性注意力的关联记忆容量。 | [P13](/slides/llm-inference/#s13) |
| **T1 里程碑** | NeurIPS 2025 | [MoBA: Mixture of Block Attention for Long-Context LLMs](https://doi.org/10.52202/085713-0602) | NeurIPS 2025 Moonshot 混合块注意力，借用 MoE 路由思想让每个 Query 动态路由至最相关的历史 KV 块。 | [P12](/slides/llm-inference/#s12) |
| **T1 里程碑** | ACL 2025 | **NSA** — [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://doi.org/10.18653/v1/2025.acl-long.1126) | ACL 2025 DeepSeek 原生可训练稀疏注意力，融合粗压缩、硬件对齐块选择与滑动窗口三支路实现长文端到端加速。 | [P12](/slides/llm-inference/#s12) |
| **T1 里程碑** | ICLR 2025 | [SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression](https://doi.org/10.48550/arXiv.2403.07378) | ICLR 2025 基于激活白化截断感知奇异值分解，建立奇异值截断与困惑度损失的直接对应关系。 | [P16](/slides/llm-inference/#s16) |
| **T1 里程碑** | ICML 2025 | [ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference](https://doi.org/10.48550/arXiv.2410.21465) | ICML 2025 缓存低秩 Key 与卸载稀疏 Value，利用按需检索重建实现超大批量长上下文高吞吐服务。 | [P15](/slides/llm-inference/#s15) |
| **T1 里程碑** | ICLR 2025 | [SpinQuant--LLM quantization with learned rotations](https://doi.org/10.48550/arXiv.2405.16406) | ICLR 2025 通过凯莱流形优化学习最优正交旋转矩阵，进一步压低 4-bit 权重-激活量化误差。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | 2025 · arXiv:2504.12285 | [BitNet b1.58 2B4T Technical Report](https://doi.org/10.48550/arXiv.2504.12285) | 首个在 4T token 上原生训练的三值 {-1,0,+1} 权重 2B 大模型，验证极低比特无乘法推理的工程可行性。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | 2025 · arXiv:2512.02556 | **DeepSeek-V3.2 (DSA)** — [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556) | 提出 DeepSeek 稀疏注意力（DSA）与轻量 FP8 Lightning Indexer，在 MLA 上实现 O(L·k) 细粒度长文稀疏推理。 | [P12](/slides/llm-inference/#s12) |
| **T1 里程碑** | 2025 · arXiv:2509.25149 | **NVFP4 Pretraining** — [Pretraining Large Language Models with NVFP4](https://doi.org/10.48550/arXiv.2509.25149) | NVIDIA 系统验证基于 Blackwell NVFP4 格式（G=16 E4M3 缩放 + 随机舍入）训练大模型的稳定性与精度边界。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | ICLR 2024 | **Wanda** — [A Simple and Effective Pruning Approach for Large Language Models](https://doi.org/10.48550/arXiv.2306.11695) | ICLR 2024 仅凭权重幅值与输入激活范数乘积即可免二阶求逆完成高效 LLM 结构/半结构剪枝。 | [P15](/slides/llm-inference/#s15) |
| **T1 里程碑** | MLSys 2024 | [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html) | MLSys 2024 发现按激活幅值识别并缩放保护仅 ~1% 显著权重通道即可免反传实现高精度 W4A16 量化。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | ACL 2024 | [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://doi.org/10.18653/v1/2024.acl-long.70) | 细粒度专家切分与常驻共享专家隔离架构，减少 MoE 专家知识冗余并奠定 DeepSeek-V2/V3 路由基石。 | [P10](/slides/llm-inference/#s10) |
| **T1 里程碑** | ICLR 2024 | **StreamingLLM** — [Efficient streaming language models with attention sinks](https://doi.org/10.48550/arXiv.2309.17453) | ICLR 2024 发现初始 token 的“注意力汇聚（Attention Sink）”现象，以固定窗口支持无限流式生成。 | [P15](/slides/llm-inference/#s15) |
| **T1 里程碑** | ICLR 2024 | **GKD (On-Policy KD)** — [GKD: Generalized Knowledge Distillation for Auto-regressive Sequence Models](https://doi.org/10.48550/arXiv.2306.13649) | ICLR 2024 提出在学生自回归采样轨迹上对齐教师分布的在线策略蒸馏（OPD），消除暴露偏差。 | [P16](/slides/llm-inference/#s16) |
| **T1 里程碑** | ICML 2024 | **GLA** — [Gated Linear Attention Transformers with Hardware-Efficient Training](https://proceedings.mlr.press/v235/yang24ab.html) | 引入数据依赖遗忘门与分块并行硬件高效训练算法（FlashLinearAttention），打通线性注意力扩展路径。 | [P13](/slides/llm-inference/#s13) |
| **T1 里程碑** | ICML 2024 | [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://doi.org/10.13140/RG.2.2.28167.37282) | ICML 2024 提出 Key 按通道、Value 按 token 的非对称免微调 2-bit KV Cache 量化方案。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | NeurIPS 2024 | [KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization](https://doi.org/10.52202/079017-0040) | NeurIPS 2024 结合 Pre-RoPE 量化、非均匀敏感度码本与稀疏异常值存储支撑千万级上下文 KV 压缩。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | ACL 2024 | [LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding](https://doi.org/10.18653/v1/2024.acl-long.681) | ACL 2024 结合层丢弃训练与浅层早退自投机解码，在不引入独立草稿模型下用深层并行校验加速生成。 | [P16](/slides/llm-inference/#s16) |
| **T1 里程碑** | ICLR 2024 | [Lut-gemm: Quantized matrix multiplication based on luts for efficient inference in large-scale generative language models](https://doi.org/10.48550/arXiv.2206.09557) | ICLR 2024 基于查找表（LUT）消除非均匀低比特量化反量化开销，直接融合执行权重查表与累加。 | [P19](/slides/llm-inference/#s19) |
| **T1 里程碑** | NeurIPS 2024 | [MInference 1.0: Accelerating Pre-filling for Long-Context LLMs via Dynamic Sparse Attention](https://doi.org/10.52202/079017-1663) | NeurIPS 2024 识别长上下文 Prefill 阶段 A-shape/垂直斜线/块稀疏三种动态模式，实现无损级稀疏 Prefill 加速。 | [P15](/slides/llm-inference/#s15) |
| **T1 里程碑** | COLM 2024 | [Mamba: Linear-time sequence modeling with selective state spaces](https://doi.org/10.48550/arXiv.2312.00752) | COLM 2024 提出输入选择性状态空间模型与硬件感知并行扫描，实现 O(1) 单步解码状态与线性序列复杂度。 | [P13](/slides/llm-inference/#s13) |
| **T1 里程碑** | NeurIPS 2024 | [Quarot: Outlier-free 4-bit inference in rotated llms](https://doi.org/10.52202/079017-3180) | NeurIPS 2024 利用随机 Hadamard 正交旋转矩阵消除全网络激活/KV 异常值，实现无损级 W4A4KV4 推理。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | ICML 2024 | [Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference](https://doi.org/10.48550/arXiv.2406.10774) | ICML 2024 保留完整 KV 页并维护页级 Min/Max 包络，按当前 Query 动态按需加载关键 KV 页，避免永久驱逐失忆。 | [P15](/slides/llm-inference/#s15) |
| **T1 里程碑** | NeurIPS 2024 | [SnapKV: LLM Knows What You are Looking for Before Generation](https://doi.org/10.52202/079017-0722) | NeurIPS 2024 利用提示尾部观察窗口聚集注意力特征，在 Prefill 后一键压缩冗余 KV Cache。 | [P15](/slides/llm-inference/#s15) |
| **T1 里程碑** | ICML 2024 | **Mamba-2 (SSD)** — [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://doi.org/10.48550/arXiv.2405.21060) | ICML 2024 建立状态空间对偶性（SSD），统一线性注意力与 SSM 并充分利用 GPU Tensor Core 矩阵乘法。 | [P13](/slides/llm-inference/#s13) |
| **T1 里程碑** | 2024 · arXiv:2408.15664 | **Aux-Loss-Free Balancing** — [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://doi.org/10.48550/arXiv.2408.15664) | 提出动态偏置项替代传统辅助损失函数实现 MoE 负载均衡，消除均衡梯度与主任务语言建模的冲突。 | [P10](/slides/llm-inference/#s10) |
| **T1 里程碑** | 2024 · arXiv:2405.04434 | **DeepSeek-V2 (MLA)** — [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://doi.org/10.48550/arXiv.2405.04434) | 提出多头潜在注意力（MLA）联合低秩压缩 KV 与解耦 RoPE，并通过矩阵吸收将单 token KV 压缩 ＞93%。 | [P11](/slides/llm-inference/#s11) |
| **T1 里程碑** | 2024 · arXiv:2412.19437 | [DeepSeek-V3 Technical Report](https://doi.org/10.48550/arXiv.2412.19437) | 671B/37B 激活 MoE + MLA + 无辅助损失均衡 + 原生 FP8 细粒度量化 + MTP 全栈高效推理系统架构。 | [P10](/slides/llm-inference/#s10) · [P11](/slides/llm-inference/#s11) · [P32](/slides/llm-inference/#s32) |
| **T1 里程碑** | 2024 · arXiv:2403.19887 | [Jamba: AI21's Groundbreaking SSM-Transformer Model](https://doi.org/10.48550/arXiv.2403.19887) | 大规模交错堆叠 Transformer 注意力与 Mamba 层的混合架构，平衡恒定显存效率与长文精确召回。 | [P13](/slides/llm-inference/#s13) |
| **T1 里程碑** | 2024 · arXiv:2401.04088 | **Mixtral 8x7B** — [Mixtral of experts](https://doi.org/10.48550/arXiv.2401.04088) | 开源 Sparse MoE 代表模型（每 token 激活 2/8 专家），验证稀疏路由在开源大模型的性价比优势。 | [P10](/slides/llm-inference/#s10) |
| **T1 里程碑** | 2024 · arXiv:2404.02258 | [Mixture-of-Depths: Dynamically allocating compute in transformer-based language models](https://doi.org/10.48550/arXiv.2404.02258) | 按 token 路由动态分配 Transformer 层计算深度，跳过简单 token 的深层计算但面临批内同步与 KV 对齐权衡。 | [P16](/slides/llm-inference/#s16) |
| **T1 里程碑** | EMNLP 2023 | [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://doi.org/10.18653/v1/2023.emnlp-main.298) | EMNLP 2023 在 MHA 与 MQA 间引入分组共享 KV 头，在几乎无损质量下将 KV Cache 削减 4–8×。 | [P11](/slides/llm-inference/#s11) |
| **T1 里程碑** | ICLR 2023 | [Gptq: Accurate post-training quantization for generative pre-trained transformers](https://doi.org/10.48550/arXiv.2210.17323) | ICLR 2023 基于二阶海森近似误差补偿实现单次仅权重量化（W4A16），开启大模型 4-bit 实用部署。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | NeurIPS 2023 | [H2o: Heavy-hitter oracle for efficient generative inference of large language models](https://doi.org/10.52202/075280-1506) | NeurIPS 2023 动态保留最近窗口与累计高注意力分数的“重击手（Heavy-Hitter）”KV，缩减显存但不可逆丢弃冷历史。 | [P15](/slides/llm-inference/#s15) |
| **T1 里程碑** | ICML 2023 | [Smoothquant: Accurate and efficient post-training quantization for large language models](https://doi.org/10.48550/arXiv.2211.10438) | ICML 2023 通过等价通道缩放因子将激活异常值平滑迁移至权重，打通 W8A8 训练后量化路径。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | ICML 2023 | [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://doi.org/10.48550/arXiv.2301.00774) | ICML 2023 提出一次性免重训二阶剪枝算法，支持 50% 非结构化与硬件友好 2:4 半结构化稀疏。 | [P15](/slides/llm-inference/#s15) |
| **T1 里程碑** | 2023 · arXiv:2310.10537 | **OCP MXFP** — [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537) | OCP Microscaling (MX) 块级共享指数微缩放格式（MXFP8/MXFP6/MXFP4），奠定新一代硬件 4-bit 浮点标准。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | 2021 · JMLR | [Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity](https://doi.org/10.48550/arXiv.2101.03961) | JMLR 2021 简化 Top-1 稀疏 MoE 路由验证万亿参数稀疏扩展，开启参数量与单 token 算力解耦。 | [P10](/slides/llm-inference/#s10) |
| **T1 里程碑** | 2019 · arXiv:1911.02150 | **MQA** — [Fast transformer decoding: One write-head is all you need](https://doi.org/10.48550/arXiv.1911.02150) | 所有查询头共享单组 KV 头大幅压缩解码 KV 带宽，奠定现代长上下文注意力减容起点。 | [P11](/slides/llm-inference/#s11) |
| T2 前沿 | HPCA 2026 | [BitDecoding: Unlocking Tensor Cores for Long-Context LLMs with Low-Bit KV Cache](https://doi.org/10.1109/hpca68181.2026.11408481) | 攻克低比特（4/2-bit）KV 解码长期因复杂解压被迫流落慢速 CUDA Core 执行的痛点，提出协同释放 Tensor Core 算力的 BitDecoding。 | [P09–P16](/slides/llm-inference/#s9) |
| T2 前沿 | VLDB 2026 | [Efficient Cooperation-Aware Key and Value Management for LLM Inference](https://doi.org/10.14778/3819518.3819541) | CoKV：基于合作博弈论量化多注意力头协同贡献度的全局 KV-Cache 预算分配方法，精准指导驱逐与量化压缩。 | [P09–P16](/slides/llm-inference/#s9) |
| T2 前沿 | NeurIPS 2026 | [Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](https://doi.org/10.48550/arXiv.2605.22791) | NeurIPS 2026 解耦线性注意力中的擦除与写入动力学，进一步增强长程记忆检索保真度。 | [P13](/slides/llm-inference/#s13) |
| T2 前沿 | COLM 2026 | [IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse](https://doi.org/10.48550/arXiv.2603.12201) | IndexCache：利用层间注意力相关性复用稀疏注意力路由索引，显著摊薄长上下文稀疏选块开销 | [P09–P16](/slides/llm-inference/#s9) |
| T2 前沿 | ICLR 2026 | [InfLLM-V2: Dense-Sparse Switchable Attention for Seamless Short-to-Long Adaptation](https://proceedings.iclr.cc/paper_files/paper/2026/hash/716e60181e1782f5bd0a629033f85310-Abstract-Conference.html) | 短文稠密、长文稀疏可无缝切换的原生稀疏注意力架构，无需引入额外参数即可保持长短上下文一致性。 | [P12](/slides/llm-inference/#s12) |
| T2 前沿 | PPoPP 2026 | [JanusQuant: Accurate and Efficient 2-bit KV Cache Quantization for Long-Context Inference](https://doi.org/10.1145/3774934.3786428) | 提出兼顾硬件友好排布与算法抗失真的长上下文 2-bit KV 缓存高精度高效量化框架 JanusQuant。 | [P09–P16](/slides/llm-inference/#s9) |
| T2 前沿 | MLSys 2026 | [Kitty: Accurate and Efficient 2-bit KV Cache Quantization with Dynamic Channel-wise Precision Boost](https://proceedings.mlsys.org/paper_files/paper/2026/hash/e4d8d1b5120be349d3fff8878650cf45-Abstract-Conference.html) | 提出算法-系统协同设计的 2-bit KV 缓存混合精度量化引擎 Kitty，动态为极少数高敏感 Key 通道保留高精度。 | [P09–P16](/slides/llm-inference/#s9) |
| T2 前沿 | ASPLOS 2026 | [M2XFP: A Metadata-Augmented Microscaling Data Format for Efficient Low-bit Quantization](https://doi.org/10.1145/3779212.3790185) | ASPLOS 2026 元数据增强微缩放数据格式，通过轻量化异常值元信息平衡 MXFP 硬件开销与量化保真度。 | [P31](/slides/llm-inference/#s31) |
| T2 前沿 | ICLR 2026 | [OpenThoughts: Data Recipes for Reasoning Models](https://doi.org/10.48550/arXiv.2506.04178) | OpenThoughts：大规模开源高质量推理数据配方与合成轨迹蒸馏管线（OpenThinker 系列） | [P09–P16](/slides/llm-inference/#s9) |
| T2 前沿 | ACL 2026 Findings | [Optimizing Native Sparse Attention with Latent Attention and Local Global Alternating Strategies](https://doi.org/10.18653/v1/2026.findings-acl.695) | 将多头潜在注意力（MLA）与局部增强融入 NSA 分支，进一步降低原生稀疏注意力的 KV 显存占用 | [P09–P16](/slides/llm-inference/#s9) |
| T2 前沿 | ICML 2026 | [Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation](https://doi.org/10.48550/arXiv.2601.22813) | ICML 2026 提出改进无偏梯度估计器提升 NVFP4 预训练与低比特推理精度。 | [P09–P16](/slides/llm-inference/#s9) |
| T2 前沿 | VLDB 2026 | [RetroInfer: A Vector Storage Engine for Scalable Long-Context LLM Inference](https://doi.org/10.14778/3796195.3796212) | RetroInfer：将长上下文 KV-Cache 重构为 GPU-CPU 协同向量存储引擎，通过波索引（wave index）与波缓冲实现百万级上下文高效推理。 | [P09–P16](/slides/llm-inference/#s9) |
| T2 前沿 | ICLR 2026 | [SeerAttention-R: Sparse Attention Adaptation for Long Reasoning](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b56d827a2b8433517e722e0272c7f464-Abstract-Conference.html) | 面向长思维链自回归解码的可学习稀疏注意力适配与 TileLang 内核实现，加速长程推理生成。 | [P12](/slides/llm-inference/#s12) |
| T2 前沿 | MLSys 2026 | [SkipKV: Selective Skipping of KV Generation and Storage for Efficient Inference with Large Reasoning Models](https://proceedings.mlsys.org/paper_files/paper/2026/hash/45c1f6a8cbf2da59ebf2c802b4f742cd-Abstract-Conference.html) | 提出面向长推理模型（LRM）的免训练“句子级选择性生成与 KV 驱逐”协同方法 SkipKV，解决 Token 级驱逐破坏 CoT 连贯与扩增长度难题。 | [P09–P16](/slides/llm-inference/#s9) |
| T2 前沿 | ASPLOS 2026 | [SpeContext: Enabling Efficient Long-context Reasoning with Speculative Context Sparsity in LLMs](https://doi.org/10.1145/3779212.3790224) | 提出由轻量级蒸馏语言模型（DLM）充当 KV 检索核心的软硬协同长上下文稀疏推理框架 SpeContext。 | [P09–P16](/slides/llm-inference/#s9) |
| T2 前沿 | ASPLOS 2026 | [TPLA: Tensor Parallel Latent Attention for Efficient Disaggregated Prefill & Decode Inference](https://doi.org/10.1145/3779212.3790237) | 针对张量并行下 Multi-Head Latent Attention (MLA) 仍需各卡重读完整隐向量而吞噬优势的难题，提出支持直接微调或正交重参的 TPLA。 | [P09–P16](/slides/llm-inference/#s9) |
| T2 前沿 | 2026 · arXiv:2611.09825 | [BitDecoding-FP4: Native FP4 KV Cache Decoding via Algorithm-System Co-Design](https://doi.org/10.48550/arXiv.2611.09825) | 算法-系统协同设计原生 FP4 KV Cache 解码内核，在长上下文高并发解码场景下降低访存瓶颈。 | [P31](/slides/llm-inference/#s31) |
| T2 前沿 | 2026 · arXiv:2609.19969 | [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969) | 极限压缩长上下文 KV Cache 字节 footprint 的前沿技术报告，推动超长上下文并发密度边界。 | [P11](/slides/llm-inference/#s11) |
| T2 前沿 | 2026 · arXiv:2606.19348 | [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) | 面向百万级上下文的新一代高效推理架构报告，协同优化稀疏注意力索引、低秩缓存与长文推理吞吐。 | [P12](/slides/llm-inference/#s12) |
| T2 前沿 | 2026 · arXiv:2608.07009 | [HiSparse: Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management](https://arxiv.org/abs/2608.07009) | 将稀疏注意力解码与分级 KV 缓存管理协同设计，缓解超长上下文高并发下的 HBM 容量与带宽双重瓶颈。 | [P12](/slides/llm-inference/#s12) |
| T2 前沿 | ICLR 2025 | [FlexPrefill: A Context-Aware Sparse Attention Mechanism for Efficient Long-Sequence Inference](https://doi.org/10.48550/arXiv.2502.20766) | ICLR 2025 上下文感知动态稀疏 Prefill 注意力，根据注意力熵自适应调整各头稀疏预算。 | [P15](/slides/llm-inference/#s15) |
| T2 前沿 | ICLR 2025 | [OLMoE: Open Mixture-of-Experts Language Models](https://doi.org/10.48550/arXiv.2409.02060) | ICLR 2025 全开源细粒度 MoE 训练与分析基准，量化路由器负载均衡与专家特化权衡。 | [P10](/slides/llm-inference/#s10) |
| T2 前沿 | ICLR 2025 | [Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling](https://doi.org/10.48550/arXiv.2406.07522) | ICLR 2025 结合 Mamba 与滑动窗口注意力实现高效长上下文建模与恒定单步显存开销。 | [P13](/slides/llm-inference/#s13) |
| T2 前沿 | ICML 2025 | [SpargeAttention: Accurate and Training-free Sparse Attention Accelerating Any Model Inference](https://proceedings.mlr.press/v267/zhang25ch.html) | 免训练双阶段在线块稀疏预测与低比特融合注意力内核，通用加速各类预训练大模型长序列推理。 | [P15](/slides/llm-inference/#s15) |
| T2 前沿 | ACL 2025 | **MHA2MLA** — [Towards Economical Inference: Enabling DeepSeek's Multi-Head Latent Attention in Any Transformer-based LLMs](https://doi.org/10.18653/v1/2025.acl-long.1597) | ACL 2025 通过部分 RoPE 移除与低秩 SVD 联合适配将标准 MHA/GQA 模型经济迁移至 MLA。 | [P11](/slides/llm-inference/#s11) |
| T2 前沿 | ICML 2025 | [XAttention: Block Sparse Attention with Antidiagonal Scoring](https://doi.org/10.48550/arXiv.2503.16428) | ICML 2025 以反对角线采样得分极速筛选重要注意力块，大幅加速长上下文 Prefill 阶段。 | [P15](/slides/llm-inference/#s15) |
| T2 前沿 | 2025 · arXiv:2510.26692 | [Kimi Linear: An Expressive, Efficient Attention Architecture](https://doi.org/10.48550/arXiv.2510.26692) | 融合 Kimi Delta Attention 与全注意力层的混合高效架构，在高吞吐解码与长程推理间取得优异平衡。 | [P13](/slides/llm-inference/#s13) |
| T2 前沿 | 2025 · arXiv:2501.08313 | [MiniMax-01: Scaling Foundation Models with Lightning Attention](https://doi.org/10.48550/arXiv.2501.08313) | 以 7:1 比例混合 Lightning Attention 线性层与全注意力层，将稀疏 MoE 上下文高效扩展至百万级 token。 | [P13](/slides/llm-inference/#s13) |
| T2 前沿 | 2025 · arXiv:2502.07864 | [TransMLA: Multi-Head Latent Attention Is All You Need](https://doi.org/10.48550/arXiv.2502.07864) | 将存量 GQA 预训练权重经低秩转换迁移为 MLA 架构，低成本解锁既有模型的潜在 KV 压缩收益。 | [P11](/slides/llm-inference/#s11) |
| T2 前沿 | ICLR 2024 | **MiniLLM** — [Knowledge Distillation of Large Language Models](https://doi.org/10.48550/arXiv.2306.08543) | ICLR 2024 用反向 KL 散度替代前向 KL 蒸馏自回归语言模型，防止小模型过度平滑高方差尾部分布。 | [P16](/slides/llm-inference/#s16) |
| T2 前沿 | 2024 · arXiv:2410.13276 | [SeerAttention: Learning Intrinsic Sparse Attention in Your LLMs](https://arxiv.org/abs/2410.13276) | 通过轻量可学习块级门控预测注意力稀疏模式，结合硬件分块内核绕过启发式静态稀疏的精度损失。 | [P12](/slides/llm-inference/#s12) |
| T2 前沿 | 2023 · arXiv:2312.05821 | [Asvd: Activation-aware singular value decomposition for compressing large language models](https://doi.org/10.48550/arXiv.2312.05821) | 通过激活分布感知缩放保护敏感通道后再执行低秩 SVD 压缩，缓解标准 SVD 的剧烈精度塌缩。 | [P16](/slides/llm-inference/#s16) |

---

## CH 03 · 单机推理引擎、底层内核与并行解码 {#ch03}

将算法稀疏与低比特真正兑现为芯片实测吞吐：FlashAttention-1/2/3/4、FlashMLA、FlashInfer、Marlin/DeepGEMM 融合核、EAGLE-3/MTP 投机解码、扩散块并行（dLLM）与异步分级卸载。 配套精读：[CH 03 深度精读](/posts/llm-inference-ch03-engine-kernels/)。

| 分级 | 年份 / 出处 | 论文 / 技术报告（原文链接） | 核心机制与边界要点 | 演示直达 |
| :--- | :--- | :--- | :--- | :--- |
| **T1 里程碑** | ICLR 2026 | [Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding](https://doi.org/10.48550/arXiv.2505.22618) | ICLR 2026 提出免训练双向近似 KV 缓存与置信度感知并行解码，大幅缓解扩散 LLM 推理吞吐短板。 | [P20](/slides/llm-inference/#s20) |
| **T1 里程碑** | MLSys 2026 | [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://doi.org/10.48550/arXiv.2603.05451) | MLSys 2026 面向 Blackwell 算力/SFU/带宽非对称缩放重构流水线与 TMEM 内核，突破下一代硬件注意力上限。 | [P18](/slides/llm-inference/#s18) |
| **T1 里程碑** | ICLR 2025 | [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573) | ICLR 2025 Oral 块级自回归-扩散插值语言模型（BD3-LMs），兼顾任意长度生成、KV Cache 复用与块内并行去噪。 | [P20](/slides/llm-inference/#s20) |
| **T1 里程碑** | NeurIPS 2025 | [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://doi.org/10.52202/085713-4562) | NeurIPS 2025 融合多层特征与训练时测试（Training-Time Test）消除特征漂移，将无损投机加速推向 3–6×。 | [P20](/slides/llm-inference/#s20) |
| **T1 里程碑** | MLSys 2025 | [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://doi.org/10.48550/arXiv.2501.01005) | MLSys 2025 可组合分页/变长/MLA 注意力内核引擎，通过负载均衡调度支撑现代 vLLM/SGLang 生产服务。 | [P18](/slides/llm-inference/#s18) |
| **T1 里程碑** | MLSys 2025 | [FlexAttention: A Programming Model for Generating Fused Attention Variants](https://proceedings.mlsys.org/paper_files/paper/2025/hash/61a9278dfef5f871b5e472389f8d6fa1-Abstract-Conference.html) | MLSys 2025 提供统一分数修改与块掩码编程抽象，自动编译生成接近手写 FlashAttention 性能的定制核。 | [P19](/slides/llm-inference/#s19) |
| **T1 里程碑** | NeurIPS 2025 | **LLaDA** — [Large Language Diffusion Models](https://doi.org/10.52202/085713-1689) | NeurIPS 2025 验证掩码扩散语言模型可扩展至 8B 规模并具竞争性能，为非自回归并行解码提供全新基座。 | [P20](/slides/llm-inference/#s20) |
| **T1 里程碑** | PPoPP 2025 | [MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models](https://doi.org/10.1145/3710848.3710871) | PPoPP 2025 寄存器级 W4A16 融合反量化与异步预取内核，在内存受限小批量解码区逼近理论 4× 带宽加速。 | [P19](/slides/llm-inference/#s19) |
| **T1 里程碑** | NeurIPS 2025 | [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](https://doi.org/10.52202/085713-4211) | NeurIPS 2025 Spotlight 无草稿模型后缀树投机解码，利用多轮 Agent 与代码编辑高度重复前缀实现极低开销加速。 | [P20](/slides/llm-inference/#s20) |
| **T1 里程碑** | EuroSys 2025 | [T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge](https://doi.org/10.1145/3689031.3696099) | EuroSys 2025 以位串口查找表（LUT）替代反量化与浮点乘法，重塑低比特 LLM 在 CPU 与边缘端的计算效率。 | [P21](/slides/llm-inference/#s21) |
| **T1 里程碑** | EMNLP 2024 | [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://doi.org/10.18653/v1/2024.emnlp-main.422) | EMNLP 2024 基于草稿置信度动态重构上下文感知草稿树，进一步提高每步有效接受 token 数。 | [P20](/slides/llm-inference/#s20) |
| **T1 里程碑** | ICML 2024 | [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://doi.org/10.48550/arXiv.2401.15077) | ICML 2024 在倒数第二层特征空间而非 token 空间执行轻量外推草稿，显著提升草稿接受率。 | [P20](/slides/llm-inference/#s20) |
| **T1 里程碑** | NeurIPS 2024 | [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://doi.org/10.52202/079017-2193) | NeurIPS 2024 充分利用 Hopper TMA 异步拷贝、Warp 特化与 FP8 非相干处理，重叠 GEMM 与 Softmax 指数计算。 | [P18](/slides/llm-inference/#s18) |
| **T1 里程碑** | ICLR 2024 | [Flashattention-2: Faster attention with better parallelism and work partitioning](https://doi.org/10.48550/arXiv.2307.08691) | ICLR 2024 减少非矩阵运算并重构序列维并行与 Warp 分工，将 GPU Tensor Core 利用率推至 50–73%。 | [P18](/slides/llm-inference/#s18) |
| **T1 里程碑** | OSDI 2024 | [InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management](https://doi.org/10.48550/arXiv.2406.19707) | OSDI 2024 利用前一层注意力动态推测并跨 PCIe 异步预取下一层关键 KV，隐藏主机卸载延迟。 | [P21](/slides/llm-inference/#s21) |
| **T1 里程碑** | ACL 2024 | [LLM in a flash: Efficient Large Language Model Inference with Limited Memory](https://doi.org/10.18653/v1/2024.acl-long.678) | 面向受限内存设备的闪存窗口加载与行列打包策略，使超出 DRAM 容量的 LLM 可在端侧流式推理。 | [P21](/slides/llm-inference/#s21) |
| **T1 里程碑** | ICML 2024 | [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://doi.org/10.48550/arXiv.2401.10774) | ICML 2024 在顶层隐藏状态挂载多预测头并采用树注意力并行验证，无需独立草稿模型但增加顶层参数。 | [P20](/slides/llm-inference/#s20) |
| **T1 里程碑** | SOSP 2024 | [Powerinfer: Fast large language model serving with a consumer-grade gpu](https://doi.org/10.1145/3694715.3695964) | SOSP 2024 利用激活幂律局部性将高频“热神经元”驻留 GPU、低频“冷神经元”卸载 CPU 协同执行。 | [P21](/slides/llm-inference/#s21) |
| **T1 里程碑** | ICML 2023 | [Fast inference from transformers via speculative decoding](https://doi.org/10.48550/arXiv.2211.17192) | ICML 2023 建立小模型草稿+大模型单步并行拒绝采样的严格无损数学框架，突破自回归串行内存墙。 | [P20](/slides/llm-inference/#s20) |
| **T1 里程碑** | ICML 2023 | [FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU](https://doi.org/10.48550/arXiv.2303.06865) | ICML 2023 基于线性规划优化 GPU-CPU-磁盘三级张量卸载调度，实现单卡离线超高吞吐批处理。 | [P21](/slides/llm-inference/#s21) |
| **T1 里程碑** | 2023 · arXiv:2302.01318 | [Accelerating large language model decoding with speculative sampling](https://doi.org/10.48550/arXiv.2302.01318) | DeepMind 同期独立提出严格保持目标分布不变的投机采样算法，奠定现代草稿-校验加速范式。 | [P20](/slides/llm-inference/#s20) |
| **T1 里程碑** | NeurIPS 2022 | [Flashattention: Fast and memory-efficient exact attention with io-awareness](https://doi.org/10.52202/068431-1189) | NeurIPS 2022 基于片上 SRAM 分块与在线 Softmax 融合消除 N×N 注意力中间矩阵 HBM 读写，奠定 IO 感知内核范式。 | [P18](/slides/llm-inference/#s18) |
| **T1 里程碑** | MAPL 2019 | [Triton: an intermediate language and compiler for tiled neural network computations](https://doi.org/10.1145/3315508.3329973) | MAPL 2019 提出块级 GPU 编程语言与编译器，显著降低融合算子、量化与稀疏内核开发门槛。 | [P19](/slides/llm-inference/#s19) |
| T2 前沿 | OSDI 2026 | [ADAngel: Accelerating Arbitrary-Precision Quantized LLMs with Adaptive Computing Mapping](https://www.usenix.org/conference/osdi26/presentation/liu-yao) | 提出工作负载自适应任意精度量化推理计算框架 ADAngel，通过策略空间建模与零开销内核分发加速 W4A8 等异构位宽 mpGEMM。 | [P17–P21](/slides/llm-inference/#s17) |
| T2 前沿 | EuroSys 2026 | [AdaServe: Accelerating Multi-SLO LLM Serving with SLO-Customized Speculative Decoding](https://doi.org/10.1145/3767295.3769315) | 针对混部多种差异化延迟 SLO 的请求场景，提出首个由 SLO 定制投机解码驱动的多 SLO LLM 服务系统 AdaServe。 | [P17–P21](/slides/llm-inference/#s17) |
| T2 前沿 | FAST 2026 | [Bidaw: Enhancing Key-Value Caching for Interactive LLM Serving via Bidirectional Computation-Storage Awareness](https://www.usenix.org/conference/fast26/presentation/hu-shipeng) | 针对主存与 SSD 两级混合存储下的多轮交互式服务，提出计算引擎与存储系统双向状态感知协同的 Bidaw。 | [P17–P21](/slides/llm-inference/#s17) |
| T2 前沿 | ICML 2026 | [DFlash: Block Diffusion for Flash Speculative Decoding](https://proceedings.mlr.press/v306/chen26bv.html) | ICML 2026 将块扩散模型作为轻量并行草稿器结合目标模型无损验证，融合扩散并行度与自回归精确分布保障。 | [P20](/slides/llm-inference/#s20) |
| T2 前沿 | OSDI 2026 | [ECHO: Efficient KV Cache Offloading with Lossless Prefetching for Serving Native Sparse Attention LLMs](https://www.usenix.org/conference/osdi26/presentation/liu-guangda) | 针对原生稀疏注意力（NSA）LLM 的 KV 缓存容量瓶颈，提出基于 GPU 图的无损预取 KV 卸载服务系统 ECHO。 | [P17–P21](/slides/llm-inference/#s17) |
| T2 前沿 | ICLR 2026 | [Fast-dLLM v2: Efficient Block-Diffusion LLM](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d0865cbe51d35ec322f9af9db7806fc7-Abstract-Conference.html) | 高效块扩散语言模型架构与并行采样机制，在保持严格因果块 KV 复用下加速多 token 协同生成。 | [P17–P21](/slides/llm-inference/#s17) |
| T2 前沿 | ASPLOS 2026 | [FastTTS: Accelerating Test-Time Scaling for Edge LLM Reasoning](https://doi.org/10.1145/3779212.3790161) | FastTTS：面向边缘端侧场景的测试时扩展加速框架，平衡端侧资源限制与复杂推理精度 | [P17–P21](/slides/llm-inference/#s17) |
| T2 前沿 | PPoPP 2026 | [FlashAttention-T: Towards Fully Tensorized Attention by Exploiting Tensor-Vector Parallelism](https://doi.org/10.1145/3774934.3786425) | 针对 Tensor Core 与执行 Softmax 的 CUDA 向量单元日益加大的算力代差造成的空闲“向量间隔”，提出完全张量化并行机制 FlashAttention-T。 | [P17–P21](/slides/llm-inference/#s17) |
| T2 前沿 | PPoPP 2026 | [High-Throughput Non-Uniformly Quantized 3-bit LLM Inference](https://doi.org/10.1145/3774934.3786423) | 提出打破非均匀聚类 3-bit 量化推理反而因解压更慢悖论的 GPU 高吞吐并行执行框架 Quantix。 | [P17–P21](/slides/llm-inference/#s17) |
| T2 前沿 | SOSP 2026 | [LLM-42: Enabling Determinism in LLM Inference with Verified Speculation](https://doi.org/10.1145/3830418.3843901) | 提出利用“验证式投机”保障比特级确定性 LLM 推理输出的高吞吐调度系统 LLM-42。 | [P17–P21](/slides/llm-inference/#s17) |
| T2 前沿 | ICML 2026 | [dLLM-Cache: Accelerating Diffusion Large Language Models with Adaptive Caching](https://arxiv.org/abs/2506.06295) | ICML 2026 面向扩散语言模型的自适应提示/响应分层缓存机制，解决双向注意力难以复用 KV 状态的固有瓶颈。 | [P17–P21](/slides/llm-inference/#s17) |
| T2 前沿 | 2026 · arXiv:2611.04222 | [GC-MoE: Overlapping Expert-Parallel Token Dispatch with FP8/FP4 Grouped GEMM via CUDA Green Contexts](https://doi.org/10.48550/arXiv.2611.04222) | 利用 CUDA Green Contexts 细粒度切分 SM 资源，实现专家并行 token 分发与 FP8/FP4 分组 GEMM 零干扰重叠。 | [P26](/slides/llm-inference/#s26) |
| T2 前沿 | 2026 · arXiv:2609.04105 | [Hardware-Aware FP4 FlashAttention-4](https://arxiv.org/abs/2609.04105) | 面向非对称硬件缩放的硬件感知 FP4 FlashAttention-4 内核协同设计，进一步压低长上下文注意力耗时。 | [P18](/slides/llm-inference/#s18) |
| T2 前沿 | SOSP 2025 | [PowerInfer-2: Fast Large Language Model Inference on a Smartphone](https://doi.org/10.48550/arXiv.2406.06282) | SOSP 2025 面向智能手机闪存 I/O 流水与神经元集群调度，实现端侧手机流畅运行大模型。 | [P21](/slides/llm-inference/#s21) |
| T2 前沿 | NeurIPS 2025 | [SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training](https://doi.org/10.52202/085713-1799) | 在 Blackwell 架构上实现微缩放 FP4 注意力推理内核，将低比特矩阵乘法扩展至注意力主路径并分析精度边界。 | [P18](/slides/llm-inference/#s18) |
| T2 前沿 | 2025 · arXiv:2512.10576 | [ESS: An Offload-Centric Latent-Cache Management Architecture for DeepSeek-V3.2-Exp](https://arxiv.org/abs/2512.10576) | 面向 DeepSeek-V3.2 潜在缓存卸载的专用系统架构，利用低秩潜在向量与稀疏索引降低跨层卸载开销。 | [P21](/slides/llm-inference/#s21) |
| T2 前沿 | 2025 · arXiv:2506.17298 | **Mercury dLLM** — [Mercury: Ultra-Fast Language Models Based on Diffusion](https://arxiv.org/abs/2506.17298) | 商业级离散扩散大语言模型技术报告，验证非自回归粗到细并行去噪在代码生成等场景下的高吞吐潜力与质量权衡。 | [P20](/slides/llm-inference/#s20) |

---

## CH 04 · 分布式服务、Wide-EP 与分布式 KV 池 {#ch04}

面向双 SLO（TTFT/TPOT）与集群 Goodput：分页/虚拟显存、Radix 前缀树、连续批与分块预填充、PD/AF 物理弹性解耦、Wide-EP All-to-All 通信隐藏、分布式 KV 内存池与多轮 Agentic 工作流调度。 配套精读：[CH 04 深度精读](/posts/llm-inference-ch04-distributed-serving/)。

| 分级 | 年份 / 出处 | 论文 / 技术报告（原文链接） | 核心机制与边界要点 | 演示直达 |
| :--- | :--- | :--- | :--- | :--- |
| **T1 里程碑** | SIGCOMM 2026 | [DualPath: Accelerating Agentic LLM Inference by Harvesting Disaggregated KV-Cache Storage I/O](https://doi.org/10.1145/3789240.3829159) | SIGCOMM 2026 利用 Decode 节点空闲存储网卡构建双路径 KV 加载通道，在 Agentic 高缓存命中负载下翻倍聚合读带宽。 | [P25](/slides/llm-inference/#s25) |
| **T1 里程碑** | ASPLOS 2026 | [MSCCL++: Rethinking GPU Communication Abstractions for AI Inference](https://doi.org/10.1145/3779212.3790188) | ASPLOS 2026 重构 GPU 通信抽象原语，降低推理集群跨节点集合通信的软件协议栈与延迟开销。 | [P30](/slides/llm-inference/#s30) |
| **T1 里程碑** | 2026 · ACM TOS | [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://doi.org/10.1145/3773772) | FAST '25 最佳论文 / ACM TOS 2026：以分布式 KVCache 池为中心的 PD 解耦架构与零拷贝 RDMA 传输引擎，支撑超长上下文生产服务。 | [P25](/slides/llm-inference/#s25) · [P27](/slides/llm-inference/#s27) |
| **T1 里程碑** | SIGCOMM 2026 | [UBEP: Re-architecting Expert Parallelism Communication Library for Production Superpods](https://doi.org/10.1145/3789240.3829183) | SIGCOMM 2026 面向超节点重构专家并行（EP）通信原语，优化超大规模 MoE 推理的延迟与带宽利用率。 | [P26](/slides/llm-inference/#s26) |
| **T1 里程碑** | EuroSys 2025 | [CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion](https://doi.org/10.1145/3689031.3696098) | EuroSys 2025 针对 RAG 非前缀多文档拼接仅选择性重算 ~15% 高偏差 token，以极低开销恢复跨块注意力精度。 | [P28](/slides/llm-inference/#s28) |
| **T1 里程碑** | SOSP 2025 | [KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models](https://doi.org/10.1145/3731569.3764843) | SOSP 2025 针对大参数稀疏 MoE 构建 CPU/GPU 异构混合推理引擎，利用 CPU 大内存承载冷专家权重。 | [P21](/slides/llm-inference/#s21) |
| **T1 里程碑** | SIGCOMM 2025 | [MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism](https://doi.org/10.48550/arXiv.2504.02263) | SIGCOMM 2025 针对超大规模 MoE 提出 Attention-FFN 分离并行与乒乓微批重叠通信，实现低成本高吞吐 MoE 服务。 | [P26](/slides/llm-inference/#s26) |
| **T1 里程碑** | OSDI 2025 | [NanoFlow: Towards Optimal Large Language Model Serving Throughput](https://doi.org/10.48550/arXiv.2408.12757) | OSDI 2025 通过纳批次切分在单卡内同时重叠计算（Compute）、访存（Memory）与通信（Network）三大硬件单元。 | [P24](/slides/llm-inference/#s24) |
| **T1 里程碑** | ASPLOS 2025 | [vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention](https://doi.org/10.1145/3669940.3707256) | ASPLOS 2025 利用 CUDA 虚拟内存管理 API（VMM）在驱动层实现按需物理页映射，保留连续虚拟地址免改注意力核。 | [P23](/slides/llm-inference/#s23) |
| **T1 里程碑** | 2025 · arXiv:2510.09665 | [LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference](https://doi.org/10.48550/arXiv.2510.09665) | 开源企业级跨引擎分层 KV Cache 共享层，打通 GPU/DRAM/NVMe/远端存储与 CacheBlend 跨块复用。 | [P27](/slides/llm-inference/#s27) |
| **T1 里程碑** | 2025 · arXiv:2507.19427 | **Step-3 (AFD)** — [Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding](https://arxiv.org/abs/2507.19427) | 系统化提出 Attention-FFN 解耦（AFD）与多矩阵分解注意力（MFA）模型-系统协同设计，按硬件特性匹配算力与带宽。 | [P25](/slides/llm-inference/#s25) |
| **T1 里程碑** | SIGCOMM 2024 | [CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving](https://doi.org/10.1145/3651890.3672274) | SIGCOMM 2024 利用张量差分与算术编码将 KV Cache 压缩为紧凑比特流跨网流式传输，突破窄带宽网络瓶颈。 | [P27](/slides/llm-inference/#s27) |
| **T1 里程碑** | OSDI 2024 | [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://doi.org/10.48550/arXiv.2401.09670) | OSDI 2024 提出物理分离 Prefill 与 Decode 实例池并匹配独立并行策略，系统最大化满足双 SLO 的集群 Goodput。 | [P25](/slides/llm-inference/#s25) |
| **T1 里程碑** | SC 2024 | [Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning](https://doi.org/10.1109/sc41406.2024.00089) | DeepSeek 万卡集群软硬件协同架构论文，揭示双网卡拓扑、PCIe 互联与 3FS 存储协同设计的成本边界。 | [P30](/slides/llm-inference/#s30) |
| **T1 里程碑** | OSDI 2024 | [Parrot: Efficient Serving of LLM-based Applications with Semantic Variable](https://www.usenix.org/conference/osdi24/presentation/lin-chaofan) | OSDI 2024 引入语义变量（Semantic Variable）暴露多 Agent 应用级数据流图，实现跨请求协同调度与前缀共享。 | [P28](/slides/llm-inference/#s28) |
| **T1 里程碑** | MLSys 2024 | [Punica: Multi-Tenant LoRA Serving](https://proceedings.mlsys.org/paper_files/paper/2024/hash/054de805fcceb78a201f5e9d53c85908-Abstract-Conference.html) | MLSys 2024 提出分段聚集矩阵乘法（SGMV）内核，支持单机批处理并发服务大量多租户 LoRA 适配器。 | [P28](/slides/llm-inference/#s28) |
| **T1 里程碑** | ISCA 2024 | [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://doi.org/10.1109/isca59077.2024.00019) | ISCA 2024 论证在异构 GPU 集群中按阶段分离 Prefill/Decode 与高带宽 KV 传输，大幅降低集群成本与能耗。 | [P25](/slides/llm-inference/#s25) |
| **T1 里程碑** | OSDI 2024 | [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://doi.org/10.48550/arXiv.2403.02310) | OSDI 2024 提出分块预填充（Chunked Prefill）并将 Decode 搭便车混入 Prefill 块，缓解长提示造成的 ITL 尾延迟尖刺。 | [P24](/slides/llm-inference/#s24) |
| **T1 里程碑** | SOSP 2023 | **vLLM (PagedAttention)** — [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://doi.org/10.1145/3600006.3613165) | SOSP 2023 借鉴操作系统虚拟内存分页管理非连续 KV 显存块，将显存碎片从 ~60% 降至 ＜4% 并支持前缀零拷贝共享。 | [P23](/slides/llm-inference/#s23) |
| **T1 里程碑** | 2023 · arXiv:2310.08560 | [MemGPT: Towards LLMs as Operating Systems](https://doi.org/10.48550/arXiv.2310.08560) | 引入类操作系统分层虚拟上下文管理，在有限窗口与外部持久化存储间按需换入换出 Agent 记忆。 | [P07](/slides/llm-inference/#s7) |
| **T1 里程碑** | 2023 · arXiv:2311.03285 | [S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285) | 统一显存分页与定制化分块批处理内核，实现单机并发服务数千个异构 LoRA 适配器。 | [P28](/slides/llm-inference/#s28) |
| **T1 里程碑** | OSDI 2022 | [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) | OSDI 2022 提出迭代级连续批处理（Iteration-Level Scheduling），显著消除静态批中长短序列空等气泡。 | [P24](/slides/llm-inference/#s24) |
| T2 前沿 | VLDB 2026 | [Abacus: A Cost-Based Optimizer for Semantic Operator Systems](https://doi.org/10.14778/3796195.3796215) | Abacus：面向语义算子系统的可扩展基于成本（Cost-Based）全局查询优化器，在质量、成本或延迟约束下自动寻优物理执行方案。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | FAST 2026 | [Accelerating Model Loading in LLM Inference by Programmable Page Cache](https://www.usenix.org/conference/fast26/presentation/liu-yubo) | 针对 LLM 推理冷启动模型文件加载兼容与性能权衡难题，提出非侵入内核可编程页面缓存框架 PPC 及策略 MAIO。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | OSDI 2026 | [Achieving Cloud-Grade SLOs for Local Mixture-of-Experts Inference through CPU-GPU Hybrid Design](https://www.usenix.org/conference/osdi26/presentation/wang-wenxin) | 提出本地 CPU-GPU 混合 MoE 推理系统，使 DeepSeek-V3 等旗舰 MoE 模型在无数据中心基础设施的消费级主机上保持原精度并达到云端 SLO。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | NSDI 2026 | [Agentix: An Efficient Serving Engine for LLM Agents as General Programs](https://www.usenix.org/conference/nsdi26/presentation/luo) | 针对将多个 LLM 调用视为独立请求引发的级联队头阻塞，提出把 Agentic 程序作为一等调度公民的 Agentix 引擎。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | SIGCOMM 2026 | [Balancing and Beyond: Communication-Centric Optimizations in Expert Parallelism](https://doi.org/10.1145/3789240.3829201) | 总结阿里云在万卡规模生产集群服务 Qwen3-Coder、DeepSeek-R1 等 MoE 模型的经验，提出渐进式 EP 系统 EPIC。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | SOSP 2026 | [Batched in Back: Characterizing and Optimizing Offline LLM Inference in Production with ACDC](https://doi.org/10.1145/3830418.3843877) | 大规模剖析生产环境中占用高达 30% GPU 算力的离线批量 LLM 推理特征，并提出针对吞吐与确定性的离线推理优化系统 ACDC。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | SIGMOD 2026 | [Beluga: A CXL-Based Memory Architecture for Scalable and Efficient LLM KVCache Management](https://doi.org/10.1145/3786627) | Beluga：首个基于 CXL 交换机共享大内存池的 GPU-CPU 协同 KV-Cache 架构，以原生 load/store 语义替代 RDMA 显著降低 TTFT。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | MICRO 2026 | [Beyond Prefill-Decode Disaggregation: Dissecting LLM Inference for Heterogeneous Platforms via Dynamic Operator Scheduling](https://doi.org/10.48550/arXiv.2607.25498) | Beyond Prefill-Decode Disaggregation：深入解构异构阶段需求，探索超越传统二元 PD 解耦的新型服务架构 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | ASPLOS 2026 | [Bullet: Boosting GPU Utilization for LLM Serving via Dynamic Spatial-Temporal Orchestration](https://doi.org/10.1145/3779212.3790135) | 提出基于动态时空联合编排的 GPU 高利用率推理服务系统 Bullet，解决混批及僵化 PD 切分中的算力与带宽浪费用途问题。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | MLSys 2026 | [CRAFT: Fine-Grained Cost-Aware Expert Replication For Efficient Mixture-of-Experts Serving](https://proceedings.mlsys.org/paper_files/paper/2026/hash/3a7f9e485845dac27423375c934cb4db-Abstract-Conference.html) | 提出无需重新训练的细粒度成本感知 MoE 专家复制框架 CRAFT，在有限显存预算下最大化负载平衡与推理吞吐。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | FAST 2026 | [CacheSlide: Unlocking Cross Position-Aware KV Cache Reuse for Accelerating LLM Serving](https://www.usenix.org/conference/fast26/presentation/liu-yang) | 针对 Agent 工作流中“相对顺序稳定但绝对位置偏移”的片断复用场景，提出跨位置感知的自适应 KV 复用引擎 CacheSlide。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | ISCA 2026 | [Combating the Memory Walls: Optimization Pathways for Long-Context Agentic LLM Inference](https://doi.org/10.1109/isca66397.2026.00023) | 提出专为长上下文 Agentic AI 推理冲破带宽墙与容量墙设计的软硬件全栈系统 PLENA（含定制 ISA、编译器、扁平脉动阵列及 FlashAttention 硬件化）。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | ISCA 2026 | [ConServe: Contiguity-Preserving Memory Management for Multi-Turn LLM Serving](https://doi.org/10.1109/isca66397.2026.00075) | ISCA 2026 面向多轮 LLM 服务设计保持虚拟连续性的显存管理与调度机制，减少跨轮碎片与抢占重算开销。 | [P23](/slides/llm-inference/#s23) |
| T2 前沿 | SIGCOMM 2026 | [Connex: Endpoint Mobility Primitives for Dynamic LLM Serving](https://doi.org/10.1145/3789240.3829200) | 针对弹性扩缩与实例高频迁移带来的动态拓扑通信中断难题，提出将端点移动性升格为一等原语的通信系统 Connex。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | NSDI 2026 | [Cortex: Achieving Low-Latency, Cost-Efficient Remote Data Access For LLM via Semantic-Aware Knowledge Caching](https://www.usenix.org/conference/nsdi26/presentation/ruan-cortex) | 针对跨地域远端知识检索高延时成本，提出语义检索索引与本地小模型判别共驻验证的跨区知识缓存架构 Cortex。 | [P22–P28](/slides/llm-inference/#s22) |
| T2 前沿 | NSDI 2026 | [FastServe: Iteration-Level Preemptive Scheduling for Large Language Model Inference](https://doi.org/10.48550/arXiv.2305.05920) | NSDI 2026 采用迭代级抢占式多级反馈队列（MLFQ）与主动 KV 换出，显著降低高负载下的作业完成时间（JCT）。 | [P24](/slides/llm-inference/#s24) |
| T2 前沿 | MLSys 2026 | [FlashAgents: Accelerating Multi-Agent LLM Systems via Streaming Prefill Overlap](https://proceedings.mlsys.org/paper_files/paper/2026/hash/9a6f6e0d6781d1cb8689192408946d73-Abstract-Conference.html) | MLSys 2026 通过多 Agent 间流式 Prefill 重叠隐藏上下游串行等待，压缩复杂 Agent DAG 端到端延迟。 | [P28](/slides/llm-inference/#s28) |
| T2 前沿 | HPCA 2026 | [PASCAL: A Phase-Aware Scheduling Algorithm for Serving Reasoning-based Large Language Models](https://doi.org/10.1109/hpca68181.2026.11408493) | HPCA 2026 面向推理型大模型提出阶段感知调度算法，应对超长不可预测思维链带来的显存峰值抖动。 | [P24](/slides/llm-inference/#s24) |
| T2 前沿 | VLDB 2026 | [PolarKV: Tier Locally, Serve Globally—A KV Cache over Cloud Memory and Storage](https://doi.org/10.14778/3827998.3828047) | VLDB 2026 云原生本地分级与全局共享 KV Cache 架构，平衡跨节点迁移延迟与缓存命中收益。 | [P27](/slides/llm-inference/#s27) |
| T2 前沿 | SOSP 2026 | [StreamEP: Straggler-Tolerant MoE Decoding without Communication Barriers](https://doi.org/10.1145/3830418.3843869) | SOSP 2026 无全局通信栅栏的流式容拖尾 MoE 解码机制，缓解专家热点不均引发的集群同步等待。 | [P26](/slides/llm-inference/#s26) |
| T2 前沿 | SIGCOMM 2026 | [TurboBus: Pooling PCIe Bandwidth for LLM Workloads via Scale-Up Fabrics](https://doi.org/10.1145/3789240.3829130) | SIGCOMM 2026 利用纵向扩展互联织物池化聚合多卡 PCIe 带宽，加速异构卸载与大规模 KV 传输。 | [P30](/slides/llm-inference/#s30) |
| T2 前沿 | 2026 · arXiv:2611.07149 | [FastAFD: When Does Attention-FFN Disaggregation Pay on Rack-Scale NVLink?](https://arxiv.org/abs/2611.07149) | 定量界定机柜级 NVLink（NVL72）域内 Attention-FFN 解耦相对于标准 PD 解耦的净收益条件与边界。 | [P25](/slides/llm-inference/#s25) · [P30](/slides/llm-inference/#s30) |
| T2 前沿 | ASPLOS 2025 | [MoE-Lightning: High-Throughput MoE Inference on Memory-constrained GPUs](https://doi.org/10.1145/3669940.3707267) | ASPLOS 2025 针对显存受限 GPU 提出分层 Roofline 模型与 CPU-GPU 流水协同，大幅提升 MoE 离线吞吐。 | [P26](/slides/llm-inference/#s26) |
| T2 前沿 | 2025 · arXiv:2504.03648 | [AIBrix: Towards Scalable, Cost-Effective Large Language Model Inference Infrastructure](https://arxiv.org/abs/2504.03648) | 面向 Kubernetes 云原生集群的 LLM 推理控制平面，提供分布式 KV 缓存路由、异构扩缩容与多 LoRA 管理。 | [P27](/slides/llm-inference/#s27) |
| T2 前沿 | 2025 · arXiv:2502.13965 | [Autellix: An Efficient Serving Engine for LLM Agents as General Programs](https://arxiv.org/abs/2502.13965) | 将多轮多工具 LLM Agent 抽象为通用程序调度图，基于程序级优先级与跨调用局部性降低端到端任务延迟。 | [P28](/slides/llm-inference/#s28) |
| T2 前沿 | 2025 · arXiv:2511.02230 | [Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live](https://arxiv.org/abs/2511.02230) | 针对工具调用暂停场景提出 KV Cache 生存期（TTL）感知调度策略，避免长工具等待占死 GPU 显存或误驱逐。 | [P28](/slides/llm-inference/#s28) |
| T2 前沿 | 2025 · ACM Transactions on Architecture and Code Optimization | **TetriInfer / ShuffleInfer** — [Inference without Interference: Disaggregate LLM Inference for Mixed Downstream Workloads](https://doi.org/10.1145/3732941) | ACM TACO 2025 针对混合下游负载提出无干扰解耦调度，防止长 Prefill 阻塞短交互请求。 | [P25](/slides/llm-inference/#s25) |
| T2 前沿 | ACL 2024 | [ChunkAttention: Efficient Self-Attention with Prefix-Aware KV Cache and Two-Phase Partition](https://doi.org/10.18653/v1/2024.acl-long.623) | 前缀感知分块 KV 树与两阶段注意力分块内核，在共享系统提示场景显著降低显存与访存带宽消耗。 | [P23](/slides/llm-inference/#s23) |

---

## CH 05 · 机柜级互联、近存计算（HBM-PIM）与硬件协同 {#ch05}

从硅片底层突破显存引脚带宽墙：机柜级超节点互联、HBM-PIM Bank 内近存计算、查表型张量核（LUT Tensor Core）、晶圆级推理及硬件架构级仿真器。 配套精读：[CH 05 深度精读](/posts/llm-inference-ch05-hardware-synergy/)。

| 分级 | 年份 / 出处 | 论文 / 技术报告（原文链接） | 核心机制与边界要点 | 演示直达 |
| :--- | :--- | :--- | :--- | :--- |
| **T1 里程碑** | ISCA 2025 | [LUT Tensor Core: A Software-Hardware Co-Design for LUT-Based Low-Bit LLM Inference](https://doi.org/10.1145/3695053.3731057) | ISCA 2025 软硬件协同设计查表型张量核（LUT Tensor Core），在硅片级原生高效加速混合精度低比特推理。 | [P31](/slides/llm-inference/#s31) |
| **T1 里程碑** | ASPLOS 2024 | [AttAcc! Unleashing the Power of PIM for Batched Transformer-based Generative Model Inference](https://doi.org/10.1145/3620665.3640422) | ASPLOS 2024 提出 GPU + HBM-PIM 异构存算协同架构，在近存端卸载低算术强度批处理注意力打破内存墙。 | [P31](/slides/llm-inference/#s31) |
| **T1 里程碑** | ISCA 2024 | [LLMCompass: Enabling Efficient Hardware Design for Large Language Model Inference](https://doi.org/10.1109/isca59077.2024.00082) | ISCA 2024 开源硬件架构级 LLM 推理性能与成本建模仿真框架，定量指导芯片面积/HBM/算力配比。 | [P30](/slides/llm-inference/#s30) |
| T2 前沿 | 2026 · arXiv:2605.05639 | [TokenStack: A Heterogeneous HBM-PIM Architecture and Runtime for Efficient LLM Inference](https://doi.org/10.48550/arXiv.2605.05639) | 提出异构 HBM-PIM 硬件架构与运行时协同调度，缓解长上下文大批量推理下的引脚带宽墙。 | [P31](/slides/llm-inference/#s31) |
| T2 前沿 | HPCA 2025 | [Anda: Unlocking Efficient LLM Inference with a Variable-Length Grouped Activation Data Format](https://doi.org/10.1109/hpca61900.2025.00110) | 聚焦低比特权重量化后主导能耗的浮点激活访存，提出动态变长尾数共享指数格式 Anda 及对应 Bit-Plane 压缩软硬件协同体系。 | [P29–P32](/slides/llm-inference/#s29) |
| T2 前沿 | HPCA 2025 | [BitMoD: Bit-serial Mixture-of-Datatype LLM Acceleration](https://doi.org/10.1109/hpca61900.2025.00084) | 提出按权重分组定制专属最佳数值格式与极低开销“比特串行混合数据类型”硬件单元 BitMoD。 | [P29–P32](/slides/llm-inference/#s29) |
| T2 前沿 | VLDB 2025 | [Chameleon: a Heterogeneous and Disaggregated Accelerator System for Retrieval-Augmented Language Models](https://doi.org/10.14778/3696435.3696439) | Chameleon：面向检索增强语言模型 (RALM) 的异构解耦加速系统，将 GPU 用于 LLM 推理、FPGA 用于向量检索并支持独立弹性扩缩。 | [P29–P32](/slides/llm-inference/#s29) |
| T2 前沿 | HPCA 2025 | [LAD: Efficient Accelerator for Generative Inference of LLM with Locality Aware Decoding](https://doi.org/10.1109/hpca61900.2025.00111) | 利用跨多解码步大量位置注意力分数具有强数值局部性的发现，提出跳过无变化位置 KV 重复访存的加速器架构 LAD。 | [P29–P32](/slides/llm-inference/#s29) |
| T2 前沿 | OSDI 2025 | [WaferLLM: Large Language Model Inference at Wafer Scale](https://www.usenix.org/conference/osdi25/presentation/he) | 提出首个面向晶圆级架构（如 Cerebras WSE2）的大模型推理系统 WaferLLM，突破传统 GPU 共享内存范式的扩展瓶颈。 | [P29–P32](/slides/llm-inference/#s29) |
| T2 前沿 | MICRO 2024 | [Cambricon-LLM: A Chiplet-Based Hybrid Architecture for On-Device Inference of 70B LLM](https://doi.org/10.1109/micro61859.2024.00108) | MICRO 2024 基于芯粒（Chiplet）与片外闪存混合架构，探索端侧设备部署 70B 大模型的硬件边界。 | [P31](/slides/llm-inference/#s31) |

---

## 一线开源工程报告与系统架构文档 {#tech-blogs}

精选 DeepSeek、NVIDIA、vLLM、LMSYS/SGLang、PyTorch、Google DeepMind、OpenAI 与 Thinking Machines Lab 发布的一线工程技术报告与系统剖析（原文链接均已实测可达）。 配套精读：[英文先修学习路线](/posts/llm-inference-learning-roadmap/)。

| 分级 | 年份 / 出处 | 论文 / 技术报告（原文链接） | 核心机制与边界要点 | 演示直达 |
| :--- | :--- | :--- | :--- | :--- |
| **T1 里程碑** | 2025 · DeepSeek Open-Source Week | **DeepSeek 3FS** — [3FS (Fire-Flyer File System): High-Performance Distributed File System for AI and KVCache](https://github.com/deepseek-ai/3FS) | 基于 NVMe SSD 与 RDMA 网络的高吞吐并行文件系统，支撑 180 节点 6.6 TiB/s 聚合读吞吐与每节点 40+ GiB/s 外部 KVCache 检索。 | [P27](/slides/llm-inference/#s27) |
| **T1 里程碑** | 2025 · DeepSeek Open-Source Week | [DeepEP: An Efficient Expert-Parallel Communication Library for MoE](https://github.com/deepseek-ai/DeepEP) | 首个开源 MoE 专家并行通信库，提供 NVLink+RDMA 高吞吐 Prefill 与纯 RDMA 低延迟 IBGDA Decode All-to-All 内核及 FP8 分发。 | [P26](/slides/llm-inference/#s26) |
| **T1 里程碑** | 2025 · DeepSeek Open-Source Week | [DeepGEMM: Clean and Efficient FP8 GEMM Library with Fine-Grained Scaling](https://github.com/deepseek-ai/DeepGEMM) | 轻量级 JIT 编译细粒度块缩放 FP8 GEMM 库，支持稠密与 MoE 分组布局，通过两级 CUDA Core 累加解决 Hopper FP8 累加精度瓶颈。 | [P19](/slides/llm-inference/#s19) |
| **T1 里程碑** | 2025 · DeepSeek Open-Infra Technical Blog | **DeepSeek Serving Overview** — [DeepSeek-V3/R1 Inference System Overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) | 披露 DeepSeek-V3/R1 线上大规模跨节点 EP（Prefill EP32 / Decode EP144）、双微批计算通信重叠与日均 73.7k/14.8k tok/s 节点实测。 | [P26](/slides/llm-inference/#s26) · [P32](/slides/llm-inference/#s32) |
| **T1 里程碑** | 2025 · LMSYS Engineering Blog | **SGLang 96-GPU Wide-EP** — [Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/) | 开源社区首次在 96 张 H100 上完整复现 PD 解耦 + Wide-EP + DeepEP/DeepGEMM 流水线，实现 52.3k/22.3k tok/s/节点。 | [P26](/slides/llm-inference/#s26) |
| **T1 里程碑** | 2025 · DeepSeek Open-Source Week | [FlashMLA: Efficient MLA Decoding Kernel for Hopper and Blackwell GPUs](https://github.com/deepseek-ai/FlashMLA) | 针对变长分页 KV Cache 的 Hopper/Blackwell MLA 解码内核，在 H800 上逼近 3000 GB/s 显存带宽与 580 TFLOPS 算力上限。 | [P18](/slides/llm-inference/#s18) |
| **T1 里程碑** | 2025 · Google DeepMind / JAX-ML Technical Book | **JAX Scaling Book (Inf)** — [How To Scale Your Model: All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/) | 第一性原理推导 Transformer 推理的 Roofline 临界批大小、KV 字节账本与跨芯片 TP/EP 通信-计算重叠边界。 | [P03](/slides/llm-inference/#s3) · [P32](/slides/llm-inference/#s32) |
| **T1 里程碑** | 2025 · NVIDIA Technical Blog | **NVIDIA NVFP4** — [Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | 详解 Blackwell 原生 NVFP4 格式（E2M1 数值 + G=16 E4M3 FP8 块缩放 + 张量级 FP32 缩放），兼顾 4-bit 带宽减半与高精度保持。 | [P14](/slides/llm-inference/#s14) |
| **T1 里程碑** | 2025 · NVIDIA Technical Blog | [NVIDIA Dynamo: A Low-Latency Distributed Inference Framework for Scaling Reasoning AI Models](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/) | 数据中心级开源推理编排框架，集成 PD 解耦动态扩缩容规划器、KV 感知智能路由与 NIXL 异步零拷贝内存传输库。 | [P27](/slides/llm-inference/#s27) · [P28](/slides/llm-inference/#s28) · [P32](/slides/llm-inference/#s32) |
| **T1 里程碑** | 2025 · LMSYS Engineering Blog | [SGLang HiCache: Fast Hierarchical KV Caching with Your Favorite Storage Backends](https://www.lmsys.org/blog/2025-09-10-sglang-hicache/) | 将 RadixAttention 前缀树分层延伸至主机 DRAM 及 3FS/Mooncake 等外部存储后端，多轮长上下文 TTFT 最高下降 80%+。 | [P27](/slides/llm-inference/#s27) |
| **T1 里程碑** | 2025 · NVIDIA Technical Blog | **NVL72 Wide-EP** — [Scaling Large MoE Models with Wide Expert Parallelism on NVL72 Rack-Scale Systems](https://developer.nvidia.com/blog/scaling-large-moe-models-with-wide-expert-parallelism-on-nvl72-rack-scale-systems/) | 基于 GB200 NVL72 全互联 NVLink Switch 域（1.8 TB/s/GPU）构建 TensorRT-LLM Wide-EP 与自适应 EPLB 负载调度架构。 | [P26](/slides/llm-inference/#s26) · [P30](/slides/llm-inference/#s30) |
| **T1 里程碑** | 2025 · vLLM Engineering Blog | [vLLM V1: A Major Upgrade to vLLM's Core Architecture](https://vllm.ai/blog/2025-01-27-v1-alpha-release) | 重构 vLLM 核心执行循环：统一 token 预算调度器、隔离式异步调度进程、零开销前缀缓存与原生 torch.compile 融合。 | [P23](/slides/llm-inference/#s23) · [P24](/slides/llm-inference/#s24) · [P28](/slides/llm-inference/#s28) |
| **T1 里程碑** | 2024 · OpenAI Technical Blog | **OpenAI o1** — [Learning to Reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) | 提出大规模强化学习驱动的测试时计算扩展定律（o1 范式），标志 LLM 推理负载向超长输出思维链全面迁移。 | [P04](/slides/llm-inference/#s4) |
| **T1 里程碑** | 2024 · LMSYS Engineering Blog | [SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer, Faster Structured Outputs](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/) | 提出 CPU-GPU 异步零开销批调度器、Radix 缓存感知路由器与 XGrammar 集成，成为现代高吞吐服务引擎标杆。 | [P24](/slides/llm-inference/#s24) · [P28](/slides/llm-inference/#s28) |
| T2 前沿 | 2026 · vLLM Engineering Blog | [Announcing vLLM AFD Plugin: Disaggregating Attention and FFN for Flexible MoE Serving](https://vllm.ai/blog/2026-07-23-vllm-afd-plugin) | 开源 vLLM Attention-FFN 解耦插件架构，将访存受限的注意力与计算密集型 MoE FFN 拆至异构资源池独立扩展。 | [P25](/slides/llm-inference/#s25) |
| T2 前沿 | 2026 · NVIDIA Technical Blog | **Blackwell MoE Stack** — [Delivering Massive Performance Leaps for Mixture of Experts Inference on NVIDIA Blackwell](https://developer.nvidia.com/blog/delivering-massive-performance-leaps-for-mixture-of-experts-inference-on-nvidia-blackwell/) | 总结 NVFP4、Wide-EP、MTP 投机解码与 PD 解耦在 Blackwell 机柜集群上的联合工程收益与调度边界。 | [P30](/slides/llm-inference/#s30) |
| T2 前沿 | 2026 · PyTorch Engineering Blog | **TorchAO NVFP4/MXFP8** — [Faster Diffusion on Blackwell: MXFP8 and NVFP4 with Diffusers and TorchAO](https://pytorch.org/blog/faster-diffusion-on-blackwell-mxfp8-and-nvfp4-with-diffusers-and-torchao/) | 介绍 PyTorch TorchAO 在 Blackwell GPU 上原生支持 MXFP8 与 NVFP4 微缩放张量子类量化推理的实践与吞吐分析。 | [P19](/slides/llm-inference/#s19) |
| T2 前沿 | 2026 · PyTorch Engineering Blog | **FlexAttention + FA-4** — [FlexAttention + FlashAttention-4: Fast and Flexible](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/) | 将 FlexAttention 编译器前端与 Blackwell FlashAttention-4 高性能内核后端打通，兼顾自定义掩码灵活性与峰值算力。 | [P18](/slides/llm-inference/#s18) |
| T2 前沿 | 2026 · vLLM Engineering Blog | **vLLM BiDir KV** — [Improve TTFT for Multi-Turn Agentic Workloads with Bi-Directional KV Transfer in vLLM](https://vllm.ai/blog/2026-10-12-bidirectional-kvxfer-multiturn-agentic-workload) | 针对多轮 Agent 工具回调场景设计双向 KV 迁移协议，在保持 PD 解耦下跨轮复用历史状态大幅削减 TTFT。 | [P28](/slides/llm-inference/#s28) |
| T2 前沿 | 2026 · vLLM Engineering Blog | [Serving Agentic Workloads at Scale with vLLM x Mooncake](https://vllm.ai/blog/2026-05-06-mooncake-store) | 将 Mooncake 分布式 RDMA KV 存储池接入 vLLM，支撑大规模多轮 Agent 工作负载的跨节点零拷贝 KV 共享。 | [P28 框架矩阵](/slides/llm-inference/#s28) |
| T2 前沿 | 2026 · vLLM Engineering Blog | **vLLM GB300 Wide-EP** — [Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer and Scales to GB300 NVL72](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep) | 展示 vLLM 在 GB300 NVL72 机柜规模上组合 PD 解耦与 Wide-EP 服务前沿稀疏 MoE 模型的端到端吞吐扩展实践。 | [P32](/slides/llm-inference/#s32) |
| T2 前沿 | 2026 · vLLM Engineering Blog | **vLLM Direct NVMe KV** — [Skip the DRAM Tier: MoRI UMBP Runs the Agentic KV Cache on NVMe](https://vllm.ai/blog/2026-11-23-skip-the-dram-tier) | 探索绕过主机 DRAM 层、通过高吞吐 NVMe 直连 GPU 构建超大容量低成本 Agentic KV 缓存池的工程实践。 | [P27](/slides/llm-inference/#s27) |
| T2 前沿 | 2026 · vLLM Engineering Blog | **vLLM GPU SuffixDecode** — [Suffix Decoding on the GPU: Draft-Model-Free Speculation in vLLM's Model Runner V2](https://vllm.ai/blog/2026-11-30-suffix-decoding-mrv2) | 在 vLLM Model Runner V2 中实现全 GPU 无草稿模型后缀树投机解码，消除 CPU 同步开销并加速重复模式 Agent 输出。 | [P28 框架矩阵](/slides/llm-inference/#s28) |
| T2 前沿 | 2026 · vLLM Engineering Blog | **vLLM Disagg Guide** — [Taking vLLM Apart: A Practical Guide to Disaggregated Serving](https://vllm.ai/blog/2026-09-29-disaggregated-serving-guide) | 系统总结 vLLM V1 生产级 PD 解耦架构、NIXL/Mooncake/LMCache KV 传输连接器选型及 P:D 实例配比调优边界。 | [P25](/slides/llm-inference/#s25) |
| T2 前沿 | 2026 · vLLM Engineering Blog | **vLLM Tiered KV** — [Tiered KV Cache Offloading in vLLM](https://vllm.ai/blog/2026-09-10-tiered-kv-offloading) | 介绍 vLLM 多级 KV 缓存卸载与异步预取机制，贯通 HBM、主机 DRAM 与外部分布式缓存层以应对长会话复用。 | [P27](/slides/llm-inference/#s27) |
| T2 前沿 | 2025 · Thinking Machines Lab Technical Blog | [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) | 剖析动态批大小变化引发浮点归约顺序漂移与推理非确定性根源，提出批大小不变归约内核实现按位一致推理。 | [P19](/slides/llm-inference/#s19) |
| T2 前沿 | 2025 · DeepSeek Open-Source Week | **DualPipe & EPLB** — [DualPipe and EPLB: Bidirectional Pipeline Overlap and Expert-Parallel Load Balancer](https://github.com/deepseek-ai/DualPipe) | 双向流水线重叠算法与冗余热点专家副本均衡器（EPLB），治理大规模专家并行中的热点倾斜与通信气泡。 | [P26](/slides/llm-inference/#s26) |
| T2 前沿 | 2025 · PyTorch Engineering Blog | **PyTorch FlexDecoding** — [FlexAttention Part II: FlexAttention for Inference](https://pytorch.org/blog/flexattention-for-inference/) | 面向自回归短查询-长键值解码场景推出 FlexDecoding 后端，原生支持 GQA、PagedAttention 与分块归约。 | [P19](/slides/llm-inference/#s19) |
| T2 前沿 | 2025 · LMSYS Engineering Blog | **SGLang EAGLE-3** — [From Research to Production: Accelerate OSS LLM with EAGLE-3 on Vertex](https://www.lmsys.org/blog/2025-12-01-eagle3-vertex/) | 工程化落地 EAGLE-3 轻量级特征草稿头与 SpecForge 训练流水，在生产服务栈实现 2–3× 无损解码加速。 | [P28 框架矩阵](/slides/llm-inference/#s28) |
| T2 前沿 | 2025 · NVIDIA Technical Blog | **Blackwell DeepSeek-R1** — [NVIDIA Blackwell Delivers World-Record DeepSeek-R1 Inference Performance](https://developer.nvidia.com/blog/nvidia-blackwell-delivers-world-record-deepseek-r1-inference-performance/) | 基于 Blackwell Tensor Core NVFP4 与 TensorRT-LLM 协同优化 671B DeepSeek-R1 推理，定量展示吞吐-延迟帕累托前移。 | [P03](/slides/llm-inference/#s3) |
| T2 前沿 | 2024 · PyTorch Engineering Blog | **PyTorch FlexAttention** — [FlexAttention: The Flexibility of PyTorch with the Performance of FlashAttention](https://pytorch.org/blog/flexattention/) | 用简洁的分数修改函数与块掩码编程模型经 torch.compile 自动降维生成融合注意力内核，免手写 CUDA 适配新变体。 | [P28 框架矩阵](/slides/llm-inference/#s28) |

---

### 快捷返回与延伸阅读

- **打开 32 页全屏交互式演示文稿**：[高效大模型推理：从物理瓶颈到全栈协同](/slides/llm-inference/)
- **英文先修学习路线与知识全景**：[4 阶段英文公开课路线与 65 个已核验权威资源](/posts/llm-inference-learning-roadmap/)
- **交互演示总览与静态 JSON 目录**：[交互式演示文稿导航页](/posts/llm-inference-interactive-slides/) · [`slides.json`](/slides/llm-inference/slides.json)
- **6 篇分章深度精读**：[CH 00 物理与推理经济](/posts/llm-inference-ch00-roofline-physics/) · [CH 01 数据级与测试时](/posts/llm-inference-ch01-data-level/) · [CH 02 模型与 FP4](/posts/llm-inference-ch02-model-level/) · [CH 03 单机内核与并行解码](/posts/llm-inference-ch03-engine-kernels/) · [CH 04 分布式服务与 KV 池](/posts/llm-inference-ch04-distributed-serving/) · [CH 05 硬件协同与正交综合](/posts/llm-inference-ch05-hardware-synergy/)
