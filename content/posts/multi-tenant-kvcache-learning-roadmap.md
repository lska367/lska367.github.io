---
title: "多租户 KV 缓存管理优化：4 周英文先修与 60 篇核验文献精读路线"
date: 2026-12-13T08:30:00+08:00
description: "面向多租户 LLM 推理 KV 缓存管理优化的 4 周系统化学习与文献精读路线：整合权威英文大学公开课与官方架构文档、60 篇核验文献三级阅读清单（50 篇顶会/期刊 + 10 篇 arXiv 预印本），以及 15 个开源代码库与 20 个生产轨迹实操核对清单。"
tags: ["LLM推理", "KV Cache", "多租户", "学习路线", "论文精读"]
series: ["多租户 KV 缓存管理优化研究立项"]
math: true
ShowToc: true
TocOpen: true
---

> **专栏导航**：[← 返回 15 页演示总览](/posts/multi-tenant-kvcache-slides/) ｜ [打开全屏交互式演示 ↗](/slides/multi-tenant-kvcache/) ｜ [60 篇文献系统综述与 D1–D4 提案 →](/posts/multi-tenant-kvcache-survey/)

本路线图面向计划切入**多租户大语言模型（LLM）推理 KV 缓存管理优化**方向的系统研究者与基础设施工程师，将权威英文高校公开课、官方引擎/中间件文档、全量 **60 篇核验文献**（分级为 Tier 1 必读核心 14 篇、Tier 2 分方向进阶 20 篇、Tier 3 前沿专题 26 篇；其中 **50 篇同行评审顶会/期刊发表论文**与 **10 篇显式标注的 `arXiv preprint`**）以及 **15 个开源代码库 / 20 个公开轨迹与仿真工具**组织为 4 周可执行闭环，并与 [15 页交互式研究立项演示](/slides/multi-tenant-kvcache/) 逐页双向联动。

---

## 知识全景与 4 周切入坐标 {#knowledge-panorama}

![多租户 KV 缓存系统架构与四大资源争用边界](/img/mt-kvcache-architecture.svg)

| 学习阶段 | 对应节奏 | 核心目标与交付物 | 交互演示双向直达 | 配套综述章节 |
| :--- | :---: | :--- | :--- | :--- |
| **[Stage 01 · 英文先修与官方文档](#stage-01)** | 启动前 / W1 | 建立 OS/DB 缓冲池、GPU Roofline、CUDA VMM 与 vLLM/SGLang/LMCache/Mooncake 底层心智模型 | [P02 问题背景](/slides/multi-tenant-kvcache/#s2) · [P03 形式化模型](/slides/multi-tenant-kvcache/#s3) · [P04 带宽仿真](/slides/multi-tenant-kvcache/#s4) | [问题定义与形式化建模](/posts/multi-tenant-kvcache-survey/#problem-and-formulation) |
| **[Stage 02 · Tier 1 奠基核心（14 篇）](#stage-02)** | Week 1–2 | 掌握分页 KV、Radix 前缀树、多维公平、分级卸载、PD 池化、热迁移、侧信道与 Multi-LoRA 基线 | [P05 文献全景](/slides/multi-tenant-kvcache/#s5) · [P06 支柱一](/slides/multi-tenant-kvcache/#s6) · [P07 支柱二](/slides/multi-tenant-kvcache/#s7) · [P08 支柱三](/slides/multi-tenant-kvcache/#s8) | [四支柱分类体系](/posts/multi-tenant-kvcache-survey/#four-pillar-taxonomy) |
| **[Stage 03 · Tier 2 分方向进阶（20 篇）](#stage-03)** | Week 3 | 按 Track A–D 深潜 1–2 个目标子方向，在本地环境复现至少 1 类多租户退化现象 | [P06–P09 四支柱](/slides/multi-tenant-kvcache/#s6) · [P13 D1/D2](/slides/multi-tenant-kvcache/#s13) · [P14 D3/D4](/slides/multi-tenant-kvcache/#s14) | [五大系统张力](/posts/multi-tenant-kvcache-survey/#five-tensions) · [D1–D4 立项卡](/posts/multi-tenant-kvcache-survey/#candidate-directions) |
| **[Stage 04 · Tier 3 专题与代码/轨迹实操](#stage-04)** | Week 4 | 补齐 2025–2026 前沿安全/硬件/压缩参考，走读生产源码并用公开轨迹执行 E1–E4 证伪实验 | [P10 系统断层](/slides/multi-tenant-kvcache/#s10) · [P11 评测协议](/slides/multi-tenant-kvcache/#s11) · [P12 决策矩阵](/slides/multi-tenant-kvcache/#s12) · [P15 执行路线](/slides/multi-tenant-kvcache/#s15) | [R1–R6 断层矩阵](/posts/multi-tenant-kvcache-survey/#gap-matrix) · [12 周执行方案](/posts/multi-tenant-kvcache-survey/#execution-plan) |

### 4 周入门与精读节奏总览

下表给出面向研究初期的 4 周递进学习与实操计划，将“先修夯实 $\rightarrow$ 核心范式通读 $\rightarrow$ 子方向深潜 $\rightarrow$ 代码复现与选题锁定”串联为闭环：

| 周次 | 核心目标 | 精读范围 | 配套理论推导与代码/轨迹实操 | 周末交付里程碑 |
| :--- | :--- | :--- | :--- | :--- |
| **Week 1** | 建立推理 Roofline 直觉与单机 KV 缓存核心范式 | 先修文档 + Tier 1 前 7 篇（`[kwon2023pagedattention]`、`[zheng2024sglang]`、`[agrawal2024sarathi]`、`[sheng2024vtc]`、`[bai2026faircache]`、`[bali2026fairinference]`、`[goel2026qoserve]`） | 独立复算 [多租户 KV 缓存系统综述](/posts/multi-tenant-kvcache-survey/#five-tensions) 第 3.3 节 4 类模型 $B_{\min}(T)$ 表格；本地拉通 vLLM 与 SGLang 源码并定位 `BlockPool` / `RadixCache` | 形成单机连续批处理、前缀复用与多租户公平干扰笔记 |
| **Week 2** | 掌握分层存储、分布式池化、路由、安全与 Multi-LoRA 全景 | Tier 1 后 7 篇（`[gao2024cachedattention]`、`[qin2025mooncake]`、`[wang2025kvcachewild]`、`[sun2024llumnix]`、`[srivatsa2025preble]`、`[wu2025promptpeek]`、`[sheng2024slora]`） | 下载并解析 `Qwen-Bailian` 与 `Mooncake FAST'25` 公开轨迹，统计块复用偏斜、前缀长度与到达突发分布 | 输出完整领域知识图谱及真实轨迹特征统计脚本 |
| **Week 3** | 选定 1–2 个意向子方向进行深度精读与基线复现 | Tier 2 中与目标方向强相关的 10–15 篇（按 Track A–D 选择）+ 对应开源中间件源码 | 搭建 `vLLM + LMCache` 或 `SGLang + HiCache` 本地实验环境，使用 `Blitz Trace Replayer` 或 `NVIDIA AIPerf` 跑通混合多租户基线压测 | 复现至少 1 个核心退化现象（如扫描污染、热点击穿或 I/O 反转） |
| **Week 4** | 跟踪 2025–2026 前沿边界，锁定立项方向并启动验证 | Tier 3 中目标方向近两年顶会与预印本 + 精读 [D1–D4 立项提案与 12 周方案](/posts/multi-tenant-kvcache-survey/#candidate-directions) 中的 D1–D4 立项卡 | 针对选定方向（D1–D4 之一）编写最小可行仿真或动机实验，检验关键假设的可证伪判据 | 敲定具体研究问题、基线对比列表与 12 周实验执行表 |

---

## Stage 01 · 先修英文公开课与底层系统官方文档 {#stage-01}

> **对应交互演示直达**：[P02 多租户架构与四大边界](/slides/multi-tenant-kvcache/#s2) · [P03 形式化多目标优化模型](/slides/multi-tenant-kvcache/#s3) · [P04 带宽 vs 重算交互仿真](/slides/multi-tenant-kvcache/#s4) · [P10 15 个生产系统断层](/slides/multi-tenant-kvcache/#s10)

多租户 KV 缓存优化位于“操作系统/数据库缓冲池管理”“GPU 并行体系结构与深度学习系统”以及“云原生分布式调度与安全隔离”的交汇处。在进入前沿论文之前，建议先对照以下权威英文大学公开课、经典教材与官方系统文档补齐底层心智模型（所列外部链接均经实时可达性核验）：

### 1.1 操作系统、数据库缓冲池与并行体系结构基础

| 资料名称 | 开设机构 / 作者 | 推荐聚焦章节与核心概念 | 与多租户 KV 缓存的映射关系 |
| :--- | :--- | :--- | :--- |
| [Operating Systems: Three Easy Pieces (OSTEP)](https://pages.cs.wisc.edu/~remzi/OSTEP/) | UW-Madison（Remzi & Andrea Arpaci-Dusseau） | Virtualization（MLFQ、Proportional-Share / Stride Scheduling、Paging、Page Replacement Policies） | 直接对应 PagedAttention 分页机制 `[kwon2023pagedattention]`、Skip-Join MLFQ 抢占 `[wu2026fastserve]` 与虚拟时间公平调度 `[sheng2024vtc]` |
| [CMU 15-445/645: Intro to Database Systems](https://15445.courses.cs.cmu.edu/) | Carnegie Mellon University | Buffer Pool Manager、LRU-K / Scan-Resistant Replacement、Page Pinning & Dirty Eviction | 理解单队列 LRU 为何在一次性长文档突发下发生扫描污染，以及多租户配额保底与钉住（Pinning）的设计权衡 |
| [CMU 15-418/15-618: Parallel Computer Architecture and Programming](https://www.cs.cmu.edu/~418/) | Carnegie Mellon University | Roofline Model、Memory Hierarchy、GPU SIMT/Warp Execution、Cache Coherence & Interconnects | 理解 Prefill（算力受限）与 Decode（HBM 带宽受限）的非对称性，以及 PCIe/NVLink-C2C/CXL 互联瓶颈 |
| [UC Berkeley CS262A: Graduate Computer Systems](https://people.eecs.berkeley.edu/~kubitron/courses/cs262a-F21/) | UC Berkeley | Performance Isolation、Multi-Tenant Resource Sharing、Distributed Storage & Scheduling 经典论文阅读范式 | 建立系统论文“工作负载刻画 $\rightarrow$ 瓶颈建模 $\rightarrow$ 隔离机制 $\rightarrow$ 帕累托评测”的研究方法论 |

### 1.2 LLM 推理体系结构与高效深度学习系统

| 资料名称 | 开设机构 / 团队 | 推荐聚焦内容 | 核心收获 |
| :--- | :--- | :--- | :--- |
| [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/)（[Spring 2025 课程页](https://stanford-cs336.github.io/spring2025/)） | Stanford University | Systems、Scaling、Attention Kernel Memory Accounting 与 Inference Optimization 专题 | 掌握 Transformer 参数量、FLOPs、KV Cache 显存占用与张量并行的精确推导 |
| [MIT 6.5940: TinyML and Efficient Deep Learning Computing](https://hanlab.mit.edu/courses/2024-fall-65940) | MIT（Song Han Lab） | LLM Inference、KV Cache Quantization、Pruning / Sparsity 与 Serving Systems 讲义 | 理解低比特量化、逐层/逐头稀疏驱逐与硬件效率之间的精度-速度权衡边界 |
| [CMU 10-414/10-714: Deep Learning Systems](https://dlsyscourse.org/) | Carnegie Mellon University | Automatic Differentiation、GPU Kernel Implementation、Memory Pool & Tensor Layout | 补足底层算子融合（如 SGMV、FlashAttention/PagedAttention）与显存池实现视角 |
| [How To Scale Your Model: All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/) | Google DeepMind / JAX ML | Prefill vs. Decode 算术强度（Arithmetic Intensity）、批大小临界点与 KV 带宽-显存预算核算 | 快速建立第 3 节“带宽 vs. 重算交叉点”及张量并行扩展的一阶定量直觉 |
| [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) | NVIDIA | Memory Hierarchy、Asynchronous Copy、Streams & Virtual Memory Management（VMM） | 理解计算-I/O 重叠流、零拷贝内核 `[luo2026directkv]` 与显存气球 VMM 重映射 `[yu2026prism]` 的硬件前提 |

### 1.3 主流推理引擎与分布式 KV 中间件官方文档

| 官方文档 / 技术博客 | 维护社区 / 机构 | 建议重点阅读模块 |
| :--- | :--- | :--- |
| [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/) 与 [Automatic Prefix Caching Docs](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) | vLLM Project | V1 `EngineCore` 循环、PagedAttention `BlockPool`、块哈希前缀缓存与 `cache_salt` 隔离语义（另可参考 [vLLM PagedAttention 技术博客](https://vllm.ai/blog/2023-06-20-vllm)） |
| [SGLang Official Docs (GitHub)](https://github.com/sgl-project/sglang/tree/main/docs)、[sgl-router 源码文档](https://github.com/sgl-project/sglang/tree/main/sgl-router) 与 [SGLang NeurIPS 2024 官方论文页](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html) | LMSYS / SGLang | `RadixTree` 匹配与 LRU 驱逐、HiCache 多级卸载架构及 `sgl-router` 缓存感知路由 |
| [NVIDIA TensorRT-LLM Documentation](https://nvidia.github.io/TensorRT-LLM/) | NVIDIA | Paged KV Cache Manager、Host Offloading 与 Executor API 优先级保留策略 |
| [LMCache Documentation](https://docs.lmcache.ai/) | LMCache Community | 跨引擎 `KV Connector` 抽象、多级异步卸载与多进程服务端配额管理架构 |
| [Mooncake Documentation](https://kvcache-ai.github.io/Mooncake/) | Moonshot AI / kvcache-ai | Transfer Engine 零拷贝传输、KVCache 中心化 PD 分离与 Mooncake Store 租户配额接口 |

---

## Stage 02 · Week 1–2：Tier 1 奠基核心精读（14 篇） {#stage-02}

> **对应交互演示直达**：[P05 60 篇文献全景与四支柱](/slides/multi-tenant-kvcache/#s5) · [P06 公平与 SLO 调度](/slides/multi-tenant-kvcache/#s6) · [P07 分级卸载与 KV 池](/slides/multi-tenant-kvcache/#s7) · [P08 前缀共享与侧信道](/slides/multi-tenant-kvcache/#s8) · [P09 压缩与 Multi-LoRA](/slides/multi-tenant-kvcache/#s9)

完成以下 14 篇核心文献精读即可完整覆盖多租户 KV 缓存的四大支柱与关键基线机制：

| 序号 | 论文与引用键 | 出处与状态 | 为什么读（Why） | 核心技术提炼与需关注边界（Key Takeaway） |
| :---: | :--- | :--- | :--- | :--- |
| 1 | PagedAttention / vLLM `[kwon2023pagedattention]` | SOSP 2023 | 现代分页 KV 显存管理的起点，几乎所有后续系统的工程基线 | 掌握逻辑-物理块表映射、Copy-on-Write 共享及重算/换出抢占；重点识别全局 `BlockPool` 缺乏租户配额隔离的根源 |
| 2 | SGLang / RadixAttention `[zheng2024sglang]` | NeurIPS 2024 | 确立了基数树自动前缀缓存（APC）与缓存感知批调度的主流数据结构 | 理解前缀树插入、匹配与 LRU 叶子驱逐流程；思考最长共享前缀优先调度在多租户下如何诱发低命中租户饥饿 |
| 3 | Sarathi-Serve `[agrawal2024sarathi]` | OSDI 2024 | 阐明连续批处理中 Prefill-Decode 共批干扰与分块预填充底座机制 | 掌握 chunked-prefill 搭车机制与 TTFT/TBT 容量曲线；注意重复读前缀 KV 带来的额外 HBM 带宽开销 |
| 4 | VTC `[sheng2024vtc]` | OSDI 2024 | 多租户 LLM 推理公平调度的奠基工作 | 掌握加权 token 成本函数与 Virtual Token Counter 算法及 $2\times$ 服务差证明；反思其忽略显存、缓存复用与瞬时延迟的边界 |
| 5 | FairCache `[bai2026faircache]` | IEEE TPDS 2026 | 首次系统揭示启用上下文/前缀缓存后特有的“缓存诱导不公平”与搭便车现象 | 提取“计算 + 显存 + I/O”多维代价统一建模与共享前缀成本再分配思路；注意其以允许跨租户复用为安全前提 |
| 6 | FairInference `[bali2026fairinference]` | arXiv preprint (2026) | 将多租户公平性从“长期吞吐均等”推进至“瞬时逐 token 延迟隔离” | 掌握 $\delta$-token 延迟公平形式化定义与计入共享 KV 争用的截止期调度；关注合规租户到达包络与峰值吞吐折中 |
| 7 | QoServe `[goel2026qoserve]` | ASPLOS 2026 | 展示如何打破静态集群孤岛，在单共享池上提供多等级 QoS 差异化保障 | 提取基于松弛度的动态 chunking 与过载选择性降级机制；识别其在 HBM 硬容量耗尽时的边界 |
| 8 | CachedAttention `[gao2024cachedattention]` | USENIX ATC 2024 | 建立 HBM–DRAM–SSD 三级分层 KV 缓存与异步预取/写回的经典框架 | 掌握按层预取隐藏 I/O 延迟及位置编码解耦复用；关注队列不可预测突发与多租户争抢慢层带宽时的退化 |
| 9 | Mooncake `[qin2025mooncake]` | USENIX FAST 2025 | 确立 KVCache 中心化 P/D 分离架构并开源里程碑级生产轨迹 | 理解聚合闲置 DRAM/SSD/RDMA 池化设计与过载预测式早期拒绝；思考早期拒绝与多租户公平准入的耦合问题 |
| 10 | KVCache Cache in the Wild `[wang2025kvcachewild]` | USENIX ATC 2025 | 首次基于大型云厂商真实流量系统刻画多租户 KV 复用分布 | 打破“仅多轮对话有高复用”的误区，吸收单轮系统模板共享、偏斜分布与类别可预测复用周期的实证结论 |
| 11 | Llumnix `[sun2024llumnix]` | USENIX OSDI 2024 | 建立跨实例 KV 状态在线热迁移（live migration）与统一动态调度范式 | 掌握增量流水线迁移如何同时服务于负载均衡、显存去碎片与优先级隔离；关注超长上下文迁移的带宽上限 |
| 12 | Preble `[srivatsa2025preble]` | ICLR 2025 | 系统界定分布式多 GPU 集群中“前缀局部性 vs. 计算负载均衡”的核心矛盾 | 理解 E2 两级调度与热点前缀动态复制策略；量化热点多副本复制对集群总 HBM 容量的挤压代价 |
| 13 | PROMPTPEEK `[wu2025promptpeek]` | NDSS 2025 | 多租户 KV 缓存安全研究的转折点，证实无隔离共享前缀存在实用级提示词泄露 | 掌握跨租户 TTFT 时序与调度顺序探测原理；清晰划定共享前缀缓存与多租户隐私边界的冲突基线 |
| 14 | SLoRA `[sheng2024slora]` | MLSys 2024 | 提出 Unified Paging 解决多租户 LoRA 权重与动态 KV 共抢显存的碎片问题 | 掌握统一分页池如何兼容异构秩适配器与变长 KV 块；认识其在适配器-KV 使用依赖与冷加载干扰上的局限 |

---

## Stage 03 · Week 3：Tier 2 分方向进阶精读（20 篇） {#stage-03}

> **对应交互演示直达**：[P06 支柱一](/slides/multi-tenant-kvcache/#s6) · [P07 支柱二](/slides/multi-tenant-kvcache/#s7) · [P08 支柱三](/slides/multi-tenant-kvcache/#s8) · [P09 支柱四](/slides/multi-tenant-kvcache/#s9) · [P13 D1/D2 立项卡](/slides/multi-tenant-kvcache/#s13) · [P14 D3/D4 立项卡](/slides/multi-tenant-kvcache/#s14)

#### Track A：公平、SLO 隔离、抢占与实时归因（5 篇）
1. **FastServe** `[wu2026fastserve]`（NSDI 2026）：*为何读*——理解逐 token 迭代抢占与 Skip-Join MLFQ 的理论结构；*提炼*——主动异步卸载/预取如何降低抢占开销，以及短作业优先对长序列尾延迟的影响。
2. **TokenFlow** `[chen2026tokenflow]`（EuroSys 2026）：*为何读*——探索面向流式交互突发洪峰的新抢占信号；*提炼*——利用客户端阅读缓冲余量安全抢占与后台写通重叠，明确非流式 API 下的适用边界。
3. **QLM** `[patke2024qlm]`（ACM SoCC 2024）：*为何读*——学习多模型、多 SLO 共享集群的队列管理与全局编排方法；*提炼*——请求等待时间（RWT）统计估计与随机规划协同拉取、驱逐和模型切换的框架。
4. **Libra** `[ruan2026libra]`（NSDI 2026）：*为何读*——突破共置与静态 P/D 分离的二元选择；*提炼*——任意 token 边界微请求切分（FPS）与分块 KV 传输应对高度不均衡动态负载的设计与互连前提。
5. **LLMVisor** `[jin2026llmvisor]`（arXiv preprint, 2026）：*为何读*——解决共批环境下单租户真实延迟消耗难以实时计量的基础痛点；*提炼*——基于 FLOPs 与 KV 访存流量的微秒级分段线性屋顶线归因模型及其离线标定边界。

#### Track B：集群前缀路由、广义复用与多轮 Agent 生命周期（5 篇）
6. **Simple Is Better / LMetric** `[zhang2026lmetric]`（OSDI 2026）：*为何读*——审视复杂加权路由在生产流量漂移下的脆弱性；*提炼*——乘法评分（新增 Prefill $\times$ 批大小）自动消去尺度超参数的数学原理及失效回退边界。
7. **CacheSched** `[huang2026cachesched]`（ACM SIGOPS ATC 2026）：*为何读*——连接“集群路由”与“HBM+DRAM 分层前缀缓存”；*提炼*——将主机加载传输延迟纳入路由解析模型，并在工作节点按活跃批计算窗口隐藏加载 I/O。
8. **Continuum** `[li2025continuum]`（arXiv preprint, 2025）：*为何读*——直击多轮 Agent 工具调用暂停期 KV 被过早驱逐的痛点；*提炼*——代价感知 KV Cache TTL 选择性钉住及异常长暂停回收机制，关注多租户钉住配额约束。
9. **CacheBlend** `[yao2025cacheblend]`（EuroSys 2025）：*为何读*——掌握多租户 RAG 位置无关 KV 复用（PIC）的代表算法；*提炼*——选择性局部重算少量高偏差 token 修正跨块交叉注意力，并同步对照 Tier 3 的 HijackKV 安全警示。
10. **Pensieve** `[yu2025pensieve]`（EuroSys 2025）：*为何读*——理解多轮有状态会话跨 GPU/CPU 持久化及分页内核推广；*提炼*——支持多输入 token 直访非连续缓存页的算子思路与单机多租户冷会话驱逐缺口。

#### Track C：分层卸载、分离式存储 I/O 与跨节点迁移解耦（5 篇）
11. **Strata** `[xie2026strata]`（USENIX OSDI 2026）：*为何读*——剖析生产级分层长上下文缓存中的小块 I/O 碎片与“延迟命中（delay hits）”难题；*提炼*——GPU 辅助布局解耦聚合大块传输与缓存感知批调度掩盖加载停顿。
12. **DualPath** `[wu2026dualpath]`（ACM SIGCOMM 2026）：*为何读*——把握多轮 Agent 高命中率下 P/D 分离集群的存储网卡不对称新瓶颈；*提炼*——借道 Decode 闲置存储 NIC 与无损 RDMA 回传 Prefill 的双路径拥塞隔离调度。
13. **HCache** `[gao2025hcache]`（EuroSys 2025）：*为何读*——反思“卸载 KV 还是卸载中间激活”的表示层权衡；*提炼*——激活恢复压缩 $1.92$–$2.40\times$ 存储体积的无气泡调度，以及在 MHA vs. 激进 GQA/MLA 下的边界反转。
14. **IMPRESS** `[chen2025impress]`（USENIX FAST 2025）：*为何读*——应对单盘 NVMe SSD 带宽低于重算阈值的现实困境；*提炼*——利用跨头重要 token 相似性做选择性磁盘读取，权衡 TTFT 加速与全上下文精确检索精度。
15. **SYMPHONY** `[agarwal2026symphony]`（USENIX NSDI 2026）：*为何读*——破解本地主机卸载使实例变有状态进而导致集群倾斜的难题；*提炼*——借助交互/工具间隙预取提示将跨节点 KV 迁移移出关键路径及应对误预测的优先级显存管理。

#### Track D：异构压缩、量化与 Multi-LoRA / 多模型显存共管（5 篇）
16. **CacheGen** `[liu2024cachegen]`（ACM SIGCOMM 2024）：*为何读*——建立跨节点流式 KV 压缩传输与带宽自适应回退重算的经典范式；*提炼*——差分量化+算术编码如何左移传输带宽门槛，以及超高带宽内网下编解码耗时的边界。
17. **CAKE** `[qin2025cake]`（ICLR 2025）：*为何读*——理解 Transformer 跨层 KV 重要性的空间熵与时间方差异构性；*提炼*——级联非均匀层预算分配机制，思考如何将其从单请求扩展至多租户异构 SLA。
18. **HACK** `[zhang2025hack]`（ACM SIGCOMM 2025）：*为何读*——洞察 P/D 分离中 Decode 端反量化开销反噬压缩收益的现象；*提炼*——压缩域同态近似矩阵乘内核的设计与高精度敏感租户无损回退策略。
19. **dLoRA** `[wu2024dlora]`（OSDI 2024）：*为何读*——掌握多副本多租户 LoRA 流量偏斜下的动态编排机制；*提炼*——副本内信用值动态合并/解耦与跨副本请求(KV)-适配器协同迁移的收益摊销条件。
20. **Prism** `[yu2026prism]`（OSDI 2026）：*为何读*——了解万卡级生产集群中多模型弹性共享 HBM 的最新系统抽象；*提炼*——`kvcached` 通过 CUDA 虚拟内存管理解耦虚拟/物理映射实现跨模型 GPU 显存气球。

---

## Stage 04 · Week 4：Tier 3 前沿专题（26 篇）与代码/轨迹实操清单 {#stage-04}

> **对应交互演示直达**：[P10 15 系统断层矩阵](/slides/multi-tenant-kvcache/#s10) · [P11 20 个轨迹与评测协议](/slides/multi-tenant-kvcache/#s11) · [P12 D1–D4 决策矩阵](/slides/multi-tenant-kvcache/#s12) · [P15 12 周执行路线](/slides/multi-tenant-kvcache/#s15)

### Tier 3：2025–2026 前沿扩展与安全/存储专题参考（26 篇）

其余 26 篇核验文献按四个专题整理，供在锁定具体研究方向（D1–D4）后做全面相关工作对标（Related Work）与机制借鉴：

#### （1）安全攻防、机密推理与选择性隔离专题（5 篇，面向 D2 必读）
- **Shadow in the Cache / KV-Cloak** `[luo2026kvcloak]`（NDSS 2026）：系统构造 KV 反演、碰撞与语义注入攻击，提出轻量可逆矩阵混淆配合算子融合保护持久化 KV 本体。
- **HijackKV** `[zhang2026hijackkv]`（USENIX Security 2026）：揭示位置无关 KV 复用（PIC）中恶意前缀投毒良性公共块引发 94% 静默劫持的高危完整性漏洞。
- **SCX** `[yuan2025scx]`（ACM SIGCOMM 2025）：提出用户私钥无状态 KV 编码防御不可信云服务商窃取，清晰界定强机密性与跨租户共享的互斥边界。
- **CacheSolidarity** `[pennas2026cachesolidarity]`（ACM/IFIP Middleware 2026）：基于跨用户复用行为监测动态触发选择性前缀隔离，在缓解 APC 侧信道的同时大幅保留复用率。
- **SafeKV** `[chu2025safekv]`（arXiv preprint, 2025）：将三级异步敏感度检测、敏感度感知 Radix Tree 与复用多样性比率（RDR）护栏协同，降低全隔离 TTFT 开销。

#### （2）新型硬件互联、云原生存储与解耦中间件专题（6 篇，面向 D1 / D4 必读）
- **Beluga** `[yang2026beluga]`（SIGMOD 2026）：基于商用 CXL 交换机构建共享 KV 内存池，以原生 load/store 语义替代 RDMA 协议栈显著压低 TTFT。
- **DirectKV** `[luo2026directkv]`（USENIX OSDI 2026）：面向 GH200/GB200 NVLink-C2C 消除 GPU 中转缓冲并融合注意力内核，减少最高 50% CPU–GPU 传输量。
- **Bidaw** `[hu2026bidaw]`（USENIX FAST 2026）：构建计算-存储双向感知架构，计算侧分层隔离防慢盘阻塞、存储侧凭回复语义预测优化 DRAM 驱逐。
- **PolarKV** `[zhang2026polarkv]`（VLDB 2026）：面向公有云成本模型提出“本地分层、全局服务”分片配对共置架构，大幅削减云内存与云盘间跨节点流量。
- **MemServe** `[hu2024memserve]`（arXiv preprint, 2024）：提出 MemPool 统一请求内 P/D 传输与跨请求上下文缓存，配合全局前缀树引导集群路由。
- **LMCache** `[liu2025lmcache]`（arXiv preprint, 2025）：系统阐述引擎解耦 KV 中间件层的设计与批量流水线搬运，对接 vLLM/SGLang 支撑多级卸载与 P/D 传输。

#### （3）自适应压缩、争用解耦与广义跨变体复用专题（7 篇，面向 D3 / D4 必读）
- **EVICPRESS** `[feng2025evicpress]`（arXiv preprint, 2025）：跨多级存储定义统一质量-延迟效用函数，按上下文敏感度联合决策有损压缩等级与跨层驱逐。
- **KVServe** `[liu2026kvserve]`（ACM SIGCOMM 2026）：面向分离式集群构建模块化压缩策略空间、贝叶斯 3D Pareto 蒸馏与在线 bandit 控制器。
- **CacheSlide** `[liu2026cacheslide]`（USENIX FAST 2026）：针对 Agent 相对位置相关缓存（RPDC）设计分块上下文位置编码与加权修正注意力。
- **DroidSpeak** `[liu2026droidspeak]`（USENIX NSDI 2026）：揭示同基座多微调变体间按层选择性重算少数敏感层即可安全复用其余层 KV 的规律。
- **AlignedServe** `[bai2026alignedserve]`（PACMMOD 2026 / SIGMOD）：针对共批解码中变长 KV 落后者气泡提出前缀长度对齐批处理与 GPU 跨卡预取。
- **OmniServe** `[mo2026omniserve]`（PACMMOD 2026 / SIGMOD）：在 LS/BE 混部中以 CPU-GPU Attention Piggybacking 将 BE 注意力与 KV 卸载至 CPU 异步执行。
- **Apt-Serve** `[gao2025aptserve]`（PACMMOD 2025 / SIGMOD）：结合传统 KV 与紧凑输入隐藏状态混合缓存及自适应批组成调度，缓解高并发显存抢占。

#### （4）多租户公平、非精确 SLO 与 Multi-LoRA 协同前沿（8 篇，面向 D1 / D3 延伸参考）
- **FairServe** `[khan2024fairserve]`（arXiv preprint, 2024）：面向企业 Copilot 多应用异构流量，结合应用特征感知节流与加权服务计数器抑制高频滥用。
- **Justitia** `[yang2025justitia]`（arXiv preprint, 2025）：以显存为中心建模并行 LLM Agent 成本，采用选择性倾斜虚拟时间排队兼顾完成时间与公平上界。
- **Duru** `[lee2026duru]`（arXiv preprint, 2026）：提出多步 Agent 跨层归一化减速比公平定义，联动路由、防饥饿准入与扩缩容压缩 P99 减速不均。
- **JITServe** `[zhang2026jitserve]`（NSDI 2026）：应对非精确响应长度与依赖信息，通过渐进精化估计与分组裕度算法最大化异构 SLO 有效吞吐。
- **HotPrefix** `[li2025hotprefix]`（PACMMOD 2025 / SIGMOD）：追踪前缀热度并对 CPU 内存实施选择性准入及热点流水线预取回升，抑制冷前缀换出污染。
- **Punica** `[chen2024punica]`（MLSys 2024）：提出 SGMV 定制算子实现单基座多租户 LoRA 并发批处理，释放重复基座显存给 KV 缓存。
- **MuxServe** `[duan2024muxserve]`（ICML 2024）：结合模型流行度共置、统一 token 块配额与 Prefill/Decode 时空复用提升多模型共享集群 SLO 容量。
- **ELORA** `[shi2026elora]`（HPCA 2026）：显式建模 Multi-LoRA 权重与对应 KV 缓存的强使用依赖，构建统一代价模型协同决策换入换出。

### 代码库研读与公开轨迹实操核对清单

理论阅读必须尽早落到生产代码结构与真实轨迹复现。以下核对清单中的所有代码仓库、轨迹与工具链接均来自经核验的 [生产系统与轨迹评测清单](/posts/multi-tenant-kvcache-survey/#gap-matrix)。

### 4.1 开源代码库核心机制走读清单

- [ ] **单机引擎分页与隔离路径**：
  - 研读 [vLLM](https://github.com/vllm-project/vllm) V1 `KVCacheManager` / `BlockPool`、自动前缀缓存块哈希计算、`cache_salt` 首块注入路径及 `KV Connector` 接口（`OffloadingConnector` / `MultiConnector`），定位全局 LRU 驱逐触发点。
  - 研读 [SGLang](https://github.com/sgl-project/sglang) `RadixCache`、`RadixKey`（`extra_key`/`cache_salt`）、`HiCache`（`HiRadixTree` 异步 `write_back` / `write_through`）与 Rust `sgl-router`，观察驱逐与调度主循环的耦合方式。
  - 对照 [NVIDIA TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) 的优先级保留（retention priority / duration）与静态多池配比实现。
- [ ] **分布式 KV 池与多租户配额原语**：
  - 研读 [LMCache](https://github.com/LMCache/LMCache) 的 `LMCacheMPConnector`、2026 MP-Coordinator 事件上报及 `/quota` 软配额后台驱逐周期，确认 `cache_salt` 透传链路。
  - 研读 [Mooncake](https://github.com/kvcache-ai/Mooncake) 的 `LogicalObjectId` 租户命名空间、`/api/v1/tenant_quotas` 动态配额存储与随机起点循环分片公平驱逐实现。
  - 研读 [Alibaba Tair KVCache (KVCM)](https://github.com/alibaba/tair-kvcache) 的解耦全局元数据服务、两阶段写入协议与 Instance Group 按用量比例异步公平回收逻辑；按需浏览 [FlexKV](https://github.com/taco-project/FlexKV)、[InfiniStore](https://github.com/bytedance/InfiniStore) 与 [DeepSeek 3FS](https://github.com/deepseek-ai/3FS) 的多级 I/O 与存储底座接口。
- [ ] **云原生控制平面与缓存感知路由**：
  - 走读 [vLLM Production Stack](https://github.com/vllm-project/production-stack) / [vLLM Router](https://github.com/vllm-project/router)（`kv_aware`、`X-Tenant-ID`、`Progress-TTL`）、[NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo)（KV Router DRR 队列、KVBM、NIXL）、[ByteDance AIBrix](https://github.com/vllm-project/aibrix)（公平路由、多 LoRA 装箱）以及 [llm-d](https://github.com/llm-d/llm-d) / [Kubernetes GIE](https://github.com/kubernetes-sigs/gateway-api-inference-extension) / [KServe](https://github.com/kserve/kserve) 的 L7 Endpoint Picker（EPP）与 `KVEvents` 索引同步路径。

### 4.2 公开生产轨迹、仿真器与压测工具实操清单

> **方法论警示**：如 [生产系统断层与评测协议综述](/posts/multi-tenant-kvcache-survey/#execution-plan) 所辨析，截至目前尚不存在同时包含“真实 `tenant_id` + 真实 SLA 分档 + 16-token 前缀哈希 + 原始语义文本 + 多租户突发到达时间戳”的单一公开轨迹。实验搭建应按评测目标组合以下核验工具：

- [ ] **真实前缀局部性与多轮/智能体轨迹重放**：
  - 获取 [Alibaba Qwen-Bailian KV Trace](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon)（16-token 块哈希 + To-C/To-B/Thinking/Coder 四场景，注意其已切断账户 ID 关联），配合 [Blitz Trace Replayer](https://github.com/blitz-serving/trace-replayer) 实测单机/多机前缀命中率与吞吐。
  - 获取 [Mooncake / Kimi FAST'25 Trace](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release)（512-token 块哈希，含 `conversation_trace` 与 `toolagent_trace`），配合 [NVIDIA AIPerf](https://github.com/ai-dynamo/aiperf) 进行流式 TTFT / TPOT / ITL 尾分布压测。
- [ ] **多租户突发到达与宏观集群特征构造**：
  - 使用 [Alibaba ServeGen](https://github.com/alibaba/ServeGen) 的 `ClientPool` 刻画异构租户到达突发变异系数（CV）与长度漂移；补充 [BurstGPT v2.0](https://github.com/HPMLL/BurstGPT) 或 [Azure LLM Inference Trace 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) / [2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md) 验证长周期昼夜潮汐与突发抗压能力；利用 [Alibaba xMaaS Cluster Trace](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-maas) 分析宏观多应用驻留与 P/D 角色配比。
- [ ] **有损压缩/稀疏驱逐的语义精度回归语料**：
  - 当实验涉及量化、选择性加载或非前缀近似融合时，严禁仅依赖无语义块哈希轨迹，须在 [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m)、[WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M)、[ToolBench](https://github.com/OpenBMB/ToolBench)（或对齐常规基线用的 [ShareGPT](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered)）上执行分租户质量回归评测。
- [ ] **低成本仿真预研与标准化集群压测**：
  - 单机/集群设计空间早期探索：试用 [SGLang Simulator](https://github.com/sgl-project/sglang/tree/main/tools/sglang-simulator)（CPU 侧前缀轨迹回放）、[LLMServingSim 2.0](https://github.com/casys-kaist/LLMServingSim)（支持 CXL/PD 分离/前缀缓存周期级仿真）及 [Vidur](https://github.com/microsoft/vidur)（需二次扩展前缀与多租户模块）。
  - 在线基线基准工具：熟悉 [vLLM Benchmark Suite](https://github.com/vllm-project/vllm)、[Sarathi-Serve](https://github.com/microsoft/sarathi-serve)、[NVIDIA GenAI-Perf](https://github.com/triton-inference-server/perf_analyzer) 与 [Kubernetes SIGs `inference-perf`](https://github.com/kubernetes-sigs/inference-perf)，并在后处理脚本中补齐多租户专属指标（Jain 公平性指数、噪声邻居尾延迟退化比 $\rho_{\text{NN}}$、单租户命中率保持率 $\eta_u$ 与跨租户驱逐溢出率）。

---

### 快捷返回

- **打开 15 页全屏交互式研究立项演示**：[多租户 KV 缓存管理优化交互演示 ↗](/slides/multi-tenant-kvcache/)
- **阅读 60 篇文献系统综述与 D1–D4 立项方案**：[文献综述、研究空白与 12 周执行计划](/posts/multi-tenant-kvcache-survey/)
- **查看演示目录与深链 JSON 接口**：[15 页演示总览页](/posts/multi-tenant-kvcache-slides/) · [`slides.json`](/slides/multi-tenant-kvcache/slides.json)
