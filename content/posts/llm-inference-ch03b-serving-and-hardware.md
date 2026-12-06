---
title: "LLM 高效推理精读（五）：分布式推理服务、硬件协同与全栈正交闭环（P20–P26）"
date: 2026-12-06T14:00:00+08:00
description: "逐页精读 PPT 第 20–26 页：从双 SLO 约束下的 Goodput 优化出发，解析分页显存与前缀树、连续批与分块混批、PD 解耦与双路径 RDMA、MoE 无屏障通信重叠、HBM-PIM 近存架构及全栈顺序增量连乘。"
tags: ["LLM推理", "PagedAttention", "PD解耦", "MoE服务", "HBM-PIM", "分章精读"]
series: ["LLM 高效推理 PPT 分章精读"]
math: true
ShowToc: true
TocOpen: true
---

> **系列导航**：[← 上一章：单机引擎与内核](/posts/llm-inference-ch03a-inference-engine/) ｜ [打开交互演示对应章节（P20–P26）](/slides/llm-inference/#s20) ｜ [配套先修路线（Stage 04 · 分布式集群与协同）](/posts/llm-inference-learning-roadmap/#stage-04) ｜ [查看英文先修学习路线 →](/posts/llm-inference-learning-roadmap/)

当单机引擎进入高并发多租户在线集群后，评价系统优劣的标准不再只是离线跑分时的“裸吞吐（Raw Throughput）”，而是在严格双服务协议（SLA）约束下的**有效吞吐（Goodput）**：

$$
\max\; \mathrm{Goodput} = \mathrm{Throughput}_{\mathrm{SLO}} \quad \text{s.t.} \quad \mathrm{TTFT} \le \delta_1,\;\; \mathrm{TPOT} \le \delta_2
$$

本篇逐页精读 PPT 第 20–26 页，贯通显存虚拟化、迭代级调度、PD 解耦网络、MoE 专家并行重叠、应用图感知编排与 HBM-PIM 近存硬件，最终收束为全栈正交协同方法论。

![第 3.2 与 3.3 章：分布式推理服务、硬件协同与全栈协同闭环图](/img/llm-inference-ch03b-serving-flow.svg)

---

## 第 21 页：显存虚拟化与多级前缀树——从分页映射到跨请求状态共享 {#s21}

> **交互式演示直达**：[第 21 页动态分页显存与基数前缀树动画](/slides/llm-inference/#s21)

### 1.1 分页虚拟化消除碎片（PagedAttention、vAttention、ConServe、Prism）

早期推理系统按“最大可能输出长度”为每个请求预分配物理连续的 KV 空间。由于真实生成长度不可预知，在典型对话负载下常产生约 $60\%$ 的内部与预留浪费，严重压缩并发批容量。

PagedAttention（Kwon et al., SOSP 2023）直接平移操作系统虚拟内存的**分页与页表映射思想**：将每个请求的逻辑 KV 序列切分为固定槽位数 $B_{\mathrm{block}}$（注意区分于批大小 $B$，例如每块 $16$ 个词元）的逻辑页，并按需映射到离散物理显存页。分配总量 $A$ 与浪费量 $w$ 严格满足：

$$
A = B_{\mathrm{block}} \lceil L / B_{\mathrm{block}} \rceil, \qquad 0 \le w = A - L \le B_{\mathrm{block}} - 1, \qquad \mathbb{E}[w] \approx \frac{B_{\mathrm{block}} - 1}{2}
$$

**数值直觉**：若 $B_{\mathrm{block}} = 16$、实测长序列 $L = 2048$（或非整除的 $L = 2055$），最坏尾部浪费绝不超过 $15$ 个词元槽位（不到 $0.8\%$），典型长序列综合浪费低于 $4\%$（对比连续预分配约 $60\%$ 的实测浪费）。进一步地：
- **vAttention（ASPLOS 2025）** 直接调用底层 CUDA 虚拟内存管理 API（VMM），在不修改内核读取连续性的前提下动态映射物理页；
- **ConServe（ISCA 2026）** 与 **Prism（OSDI 2026）** 分别面向多轮连续性与多模型气球式弹性显存共享进一步优化；**KUNSERVE** 则关注显存过载时的参数中心化调度。

### 1.2 基数前缀树与多级存储池（RadixAttention、LMCache、Strata、Marconi）

在多轮对话、系统提示词复用与 Agent 工具调用中，大量请求共享完全相同的前缀。SGLang 提出的 **RadixAttention（NeurIPS 2024）** 将已计算的 KV 块组织为带 LRU 淘汰策略的基数树（Radix Tree），新请求仅需一次最长前缀匹配即可零拷贝复用已有物理 KV 页。

当单机 HBM 容量有限时，CachedAttention（USENIX ATC 2024）、LMCache 与 Strata（OSDI 2026）把前缀树延伸至 CPU DRAM、本地 NVMe SSD 乃至分布式共享缓存池；而针对混合 SSM-Attention 架构，Marconi（MLSys 2025）解决了固定递推状态无法直接按词元切片复用的前缀缓存难题。

**权衡边界**：页表间接寻址对注意力核提出不连续访存要求（须配合 FlashInfer 等分页核）；而当历史前缀极短或命中率极低时，维持分布式跨级缓存树的元数据索引与淘汰同步开销可能反超直接重算。

---

## 第 22 页：迭代级调度演进——连续批处理、分块预填充与微批重叠 {#s22}

> **交互式演示直达**：[第 22 页调度甘特图时间游标对比演示](/slides/llm-inference/#s22)

显存分页扩大了可并发的请求池，如何在时间轴上交织执行 Prefill 与 Decode 则决定了延迟与吞吐前沿：

1. **静态批空洞 → 连续批处理（Orca, OSDI 2022）**：静态批处理须等待同批最慢请求生成结束才能释放整个批次，短请求白白空等造成严重气泡。Orca 将调度粒度从“请求级”细化至“单步迭代级（Iteration-Level）”，只要某个请求吐出结束符就立刻腾出槽位并补入新请求。
2. **分块预填充混批（Sarathi-Serve, OSDI 2024）**：连续批处理仍会被突发到达的长提示 Prefill 打断——在全批暂停执行数秒预填充期间，所有正在解码用户的字间延迟（ITL）都会剧烈抖动。Sarathi-Serve 将长输入切分为定长小块 $C_{\mathrm{chunk}}$，与正在执行的 Decode 词元拼入同一批次“搭便车”混跑：

$$
\mathrm{ITL}_{\mathrm{chunk}} \approx T_{\mathrm{dec}}(B_{\mathrm{dec}}) + T_{\mathrm{prefill}}(C_{\mathrm{chunk}}) \le \mathrm{SLO}_{\mathrm{ITL}}
$$

（需说明该式为线性累加估算，实际混批中线性投影算子共享了权重加载，且分块注意力计算量还会随已有历史上下文长度增加。）

3. **同卡微批三引擎流水重叠（NanoFlow, OSDI 2025）**：即便在同一张 GPU 内部，矩阵乘（GEMM）、显存密集注意力核与跨卡 NVLink 通信也分别运行在各自独立的硬件子单元上。NanoFlow 将单个调度步继续切分为多个微批次（Nano-batches），使计算、访存与通信在同一微秒内交错满载运行。
4. **抢占、公平性与推理阶段感知（FastServe、VTC、TokenFlow、JITServe、PASCAL）**：针对多租户队列阻塞（Head-of-Line Blocking）与服务公平性，FastServe 引入迭代级抢占调度，VTC 保障跨用户词元级公平，TokenFlow 与 JITServe 应对突发流与请求长度估计不准问题，PASCAL（HPCA 2026）则专门面向长思考推理模型的阶段动态特征优化调度。

---

## 第 23 页：分布式 PD 解耦与双路径 RDMA 网络 {#s23}

> **交互式演示直达**：[第 23 页 PD 解耦、全局缓存池与 DualPath 双路径传输动画](/slides/llm-inference/#s23)

### 3.1 物理与弹性 PD 解耦（DistServe、Splitwise、Mooncake、Bullet、LoongServe、Llumnix）

当输入极长且 TTFT 与 TPOT 双 SLO 都极严苛时，同卡混批（Colocation）暴露出深层结构矛盾：Prefill 偏好高算力芯片与适度并行以快速过拐点，而 Decode 偏好大 HBM 容量与高聚合带宽，两者对硬件选型及并行切分策略的需求截然相反。

DistServe（OSDI 2024）与 Splitwise（ISCA 2024）提出 **Prefill-Decode 解耦（PD Disaggregation）**，将集群划分为独立的计算池并允许各自独立配置张量与流水并行规模：

$$
(\mathrm{TP}_P, \mathrm{PP}_P) \perp (\mathrm{TP}_D, \mathrm{PP}_D), \qquad T_{\mathrm{xfer}} \approx \frac{M_{\mathrm{kv}}}{\mathrm{BW}_{\mathrm{RDMA}}} \le \mathrm{SLO}_{\mathrm{TTFT}} - T_{\mathrm{comp}}^P
$$

其中 KV 传输延迟 $T_{\mathrm{xfer}}$ 必须控制在不破坏首字预算的时间窗内（此式为理想无拥塞带宽估计，且仅当首词不由 Prefill 节点直接返回给客户端时才落在关键路径上）。围绕 PD 架构衍生出一系列弹性扩展系统：
- **Mooncake（ACM TOS 2026）**：构建以全局分级 KVCache 池为中心的解耦集群调度；
- **Llumnix（OSDI 2024）与 Bullet（ASPLOS 2026）**：支持跨实例实时迁移与时空动态编排，应对突发偏斜负载；
- **LoongServe（SOSP 2024）**：针对超长上下文引入弹性序列并行（Elastic Sequence Parallelism）；
- **Helix / ServerlessLLM / HydraServe / Janus**：覆盖异构 GPU 最大流调度、极速冷启动以及生产级多模型统一服务。

### 3.2 破除 Agentic 存储 I/O 拥塞：DualPath 与网络原语

在多轮 Agent 密集拉取外部存储 KV 缓存的负载中（往往超过 $95\%$ 上下文命中外部缓存），所有存储读取流量全数涌向 Prefill 节点网卡，导致 Prefill 网卡打满而 Decode 节点网卡却高度空闲。**DualPath（SIGCOMM 2026）** 借道空闲的 Decode 网卡形成双路径并发拉取并经集群高速互联中转，使存储 KV 加载聚合带宽显著翻倍；同时 CacheGen（SIGCOMM 2024）、Connex 与 MSCCL++（2026）分别从量化流式传输、端点迁移原语与推理通信库层面压低跨机传输开销。

**边界提示**：PD 解耦并非在所有负载下均优于混批——当输入很短、集群负载较低或跨机 RDMA 带宽受限时，KV 跨节点传输与节点间同步调度开销会抵消阶段隔离的收益。

---

## 第 24 页：MoE 规模化服务——解耦专家并行与无屏障通信重叠 {#s24}

> **交互式演示直达**：[第 24 页 MoE 通信重叠、热点拖尾与冷热混合动画](/slides/llm-inference/#s24)

千亿级稀疏 MoE 在分布式集群上面临两大新瓶颈：海量词元按路由跨卡发往不同专家的 **All-to-All 集合通信开销**，以及**热门专家计算倾斜引发的同步栅栏拖尾（Straggler）**。

1. **Attention-FFN 解耦与双微批乒乓重叠（MegaScale-Infer、COMET、Tutel、UBEP、MoE-Hub）**：由于 Attention 阶段偏好较低并行度与高批量复用、而稀疏专家偏好高并发分片，MegaScale-Infer（SIGCOMM 2025）将 Attention 池与专家 FFN 池解耦部署；COMET（MLSys 2025）通过细粒度计算-通信重叠，将双微批构造为乒乓流水：微批 A 执行专家矩阵计算时，微批 B 并发执行跨卡 All-to-All 分发与汇聚：

$$
T_{\mathrm{MoE}} \approx \max\!\big(T_{\mathrm{comp}}^{\mathrm{attn+ffn}},\; T_{\mathrm{A2A}}^{\mathrm{comm}}\big) < T_{\mathrm{dispatch}} + \max_e T_e^{\mathrm{hot}} + T_{\mathrm{combine}}
$$

（提示：纯两阶段理想乒乓重叠在不削减总工作量的情况下，时间重叠上界约为 $2\times$；要进一步消除单个最热专家 $\max_e T_e^{\mathrm{hot}}$ 带来的长尾拖累，仍需配合副本复制与无屏障机制。）

2. **无屏障容错与热点动态复制（StreamEP、CRAFT、FluxMoE）**：StreamEP（SOSP 2026）取消跨卡同步通信栅栏避免少数热点拖垮全集群；CRAFT（MLSys 2026）基于代价模型动态为过热专家增开副本并调整专家常驻策略（FluxMoE）。
3. **显存受限下的 CPU-GPU 混合 MoE（MoE-Lightning、Fiddler、KTransformers）**：当单机 GPU 显存无法装下超大 MoE 全部专家时，不再盲目把冷专家全数搬入 GPU，而是让 GPU 负责高密度 Attention 与热门专家，由多核 CPU 就地计算低频冷专家并返回紧凑激活向量。

---

## 第 25 页：应用图感知编排与硬件协同——RAG/Agent 与存算一体 PIM {#s25}

> **交互式演示直达**：[第 25 页 RAG 重算、多 Agent 流式与 HBM-PIM 近存动画](/slides/llm-inference/#s25)

全栈推理的最后两处关键演进分别发生在**最顶层的应用编排图**与**最底层的硅片存储边界**：

### 5.1 打破“独立请求假设”的应用感知服务

- **非前缀 RAG 选择性重算（CacheBlend、RAGCache、HedraRAG）**：传统前缀树要求文档序列从头完全一致才能复用 KV，但 RAG 每次检索出的文档拼接顺序多变。CacheBlend（EuroSys 2025）通过浅层探查识别出对跨文档交叉注意力最敏感的少数词元并只对其执行选择性重算（默认实验配置约重算 $\rho_{\mathrm{recomp}}^{\mathrm{CB}} \approx 15\%$，敏感区间 $5\%$–$18\%$，并非固定普适常数），在保证融合精度的同时大幅加速 RAG Prefill。
- **多 Agent 流式接力与多租户 LoRA（Parrot、Agentix、FlashAgents、AIOS、MemOS、Punica、SLoRA）**：在多 Agent 有向无环图（DAG）协作中，FlashAgents（MLSys 2026）不等上游 Agent 完整吐出所有内容才触发下游推理，而是边生成边流式喂入下游 Prefill，压缩整链关键路径耗时；Punica 与 SLoRA 则支撑单底座之上并发批处理数千个个性化 LoRA 适配器。

### 5.2 直击芯片存储墙：HBM-PIM 与软硬协同设计

过去十余年间，AI 芯片的峰值算力增速远超片外 HBM 引脚带宽增速，形成了日益扩大的“算力-带宽剪刀差”。然而在物理封装内部，单颗 HBM 堆叠由大量并行存储体库（Banks）构成，其内部聚合带宽远高于暴露到芯片外部接口的引脚带宽：

$$
\mathrm{BW}_{\mathrm{PIM}}^{\mathrm{peak}} = N_{\mathrm{bank}} \cdot \mathrm{BW}_{\mathrm{internal}} \gg \mathrm{BW}_{\mathrm{pin}}
$$

以 **AttAcc!（ASPLOS 2024）、NeuPIMs（ASPLOS 2024）与 TokenStack（2026）** 为代表的近存计算（Processing-in-Memory, PIM）异构架构，把算力密集的 Prefill 与线性投影留在 GPU/NPU 主核执行，而把算术强度极低的 Decode 阶段注意力及 KV 扫描直接下沉至 DRAM 存储体库内部就地并行计算，仅跨引脚收发极紧凑的查询与汇总向量。同时，**LUT Tensor Core（ISCA 2025）** 原生在硬件微架构中支持超低比特查表矩阵算子，**WaferLLM（OSDI 2025）** 探索晶圆级互联推理，**LLMCompass、Vidur 与 LLMServingSim 2.0** 则构成了从芯片架构探索到大规模异构集群性能推演的仿真基础设施。

**硬件边界与权衡**：$\mathrm{BW}_{\mathrm{PIM}}^{\mathrm{peak}}$ 为理想聚合峰值，实际可达效率受制于存储体库（Bank）负载分布利用率、DRAM 工艺下逻辑单元面积与散热约束，以及与现有通用 CUDA/算子生态的编程适配成本。

---

## 第 26 页：全栈正交协同路径与三大开放前沿 {#s26}

> **交互式演示直达**：[第 26 页全栈正交协同仿真矩阵（支持四大场景链路点亮）](/slides/llm-inference/#s26)

### 6.1 严禁独立基线盲乘：顺序增量连乘律

全栈优化最常见的报告错误，是把在同一基线 $T_0$ 上分别测得的单点加速比直接相乘（例如“量化 $2\times$ 乘以投机解码 $3\times$ 乘以剪枝 $1.5\times$”）。由于 **Amdahl 定律**与**瓶颈迁移效应**（前一步压缩了权重后，后一步在总耗时中的占比与主导瓶颈已经改变），独立单点倍率绝不可直接连乘。唯一严格的组合律是在**同一评价指标下按顺序逐层叠加**，取每步相对于紧邻上一步的**顺序增量倍率 $S_i^{\mathrm{inc}} = T_{i-1} / T_i$** 连乘：

$$
S_{\mathrm{total}} = \frac{T_0}{T_n} = \underbrace{S_{\mathrm{data}}^{\mathrm{inc}}}_{\text{数据级 }} \cdot \underbrace{S_{\mathrm{model}}^{\mathrm{inc}}}_{\text{模型级 }} \cdot \underbrace{S_{\mathrm{sys}}^{\mathrm{inc}}}_{\text{系统级 }} = \prod_i \frac{T_{i-1}}{T_i}
$$

### 6.2 四大典型业务画像的最优正交组合选型

| 典型业务场景 | 主导物理/系统瓶颈 | 优先推荐的正交组合链路（数据 → 模型 → 引擎 → 服务） | 应避免的冲突操作 |
| :--- | :--- | :--- | :--- |
| **长文 RAG 问答服务** | 超长输入 $L_{\mathrm{in}}$ 二次预填充 + 跨块重复计算 | 结构化检索 + 软提示/摘要 → MLA / MInference → FlashAttention → Radix/CacheBlend + PD 解耦 | 对高度共享块盲目执行有损 KV 驱逐导致多跳问答失效 |
| **深度思维链推理（LRM）** | 极长串行输出步数 $L_{\mathrm{out}}$ 与内存受限 | 思考预算 $B_{\mathrm{tok}}$ 控制 + 草稿精简 → 策略蒸馏小模型 + 混合注意 → EAGLE 动态投机树 → 阶段感知调度（PASCAL） | 在精度极敏感长思考链上施加激进 2-bit 量化引发中间逻辑坍塌 |
| **高并发多 Agent 集群** | 多轮历史膨胀 + 存储 I/O 网卡拥塞 + 多 LoRA | 演化图谱记忆 → MoE（偏置均衡）+ FP8/W4A8 → 分块融合核 → DualPath RDMA + 流式接力 + Punica | 静态批处理或同步大栅栏等待拖尾节点 |
| **端侧与消费级硬件部署** | HBM/内存容量刚性上限 + 弱算力/闪存带宽墙 | 本地小索引检索 → 原生紧凑小模型 + 1.58b/4-bit 旋转量化 → T-MAC 查表 + 热冷分层异步预取 | 强行启用大草稿模型或缺乏融合的慢速解码核 |

### 6.3 面向未来的开放研究边界

结合近年体系结构与系统会议的前沿探讨（如 DeepSeek-V3 硬件反思、LLM-42 确定性验证投机、同态加密隐私推理以及 Agentic 记忆数据管理），全栈高效推理仍有若干开放挑战等待突破：
1. **超低比特与长思维链推理保真度的权衡**：如何在 2–4 bit 极低精度下防止数百步推理链中的微小截断误差积累崩溃。
2. **原生数值格式与底层微架构共设**：从芯片数据通路起步联合设计微缩放格式（如 FP4）、近存 PIM 库内算子与非对称稀疏张量核，同步提升可验证确定性与隐私安全（如可验证投机解码与加密推理）。
3. **有状态多 Agent 系统的全局记忆与调度治理**：从“无状态请求级服务”全面演进至具备持久记忆一致性、工具图谱流式预填充与跨租户 SLA 隔离的下一代 Agent 推理基础设施。

---

## 本章核验参考文献（按 PPT 页码分组） {#references}

以下条目全部对应交互式演示文稿底部可点击核验的原始文献，点击文末链接可直达论文页面：

### 对应 PPT 第 21 页（[跳转到交互演示第 21 页](/slides/llm-inference/#s21)）

1. W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," *SOSP 2023*. [原文链接](https://doi.org/10.1145/3600006.3613165)
2. R. Prabhu, A. Nayak, J. Mohan, R. Ramjee, and A. Panwar, "vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention," *ASPLOS 2025*. [原文链接](https://doi.org/10.1145/3669940.3707256)
3. B. Li, "ConServe: Contiguity-Preserving Memory Management for Multi-Turn LLM Serving," *ISCA 2026*. [原文链接](https://doi.org/10.1109/isca66397.2026.00075)
4. S. Yu et al., "Prism: Cost-Efficient Multi-LLM Serving via GPU Memory Ballooning," *OSDI 2026*. [原文链接](https://www.usenix.org/conference/osdi26/presentation/yu-shan)
5. L. Zheng et al., "Efficiently Programming Large Language Models using SGLang," *NeurIPS 2024*. [原文链接](https://doi.org/10.48550/arXiv.2312.07104)
6. B. Gao et al., "Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention," *USENIX ATC 2024*. [原文链接](https://doi.org/10.48550/arXiv.2403.19708)
7. Y. Liu et al., "LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference," *arXiv:2510.09665, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2510.09665)
8. Z. Xie et al., "Strata: Hierarchical Context Caching for Long Context Language Model Serving," *OSDI 2026*. [原文链接](https://www.usenix.org/conference/osdi26/presentation/xie-zhiqiang)
9. R. Pan et al., "Marconi: Prefix Caching for the Era of Hybrid LLMs," *MLSys 2025*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2025/hash/7c180af017258d239bac6248d1eb26ac-Abstract-Conference.html)
10. R. Cheng, Y. Lai, X. Wei, R. Chen, and H. Chen, "KUNSERVE: Parameter-centric Memory Management for Efficient Memory Overloading Handling in LLM Serving," *EuroSys 2026*. [原文链接](https://doi.org/10.1145/3767295.3769348)

### 对应 PPT 第 22 页（[跳转到交互演示第 22 页](/slides/llm-inference/#s22)）

1. G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, and B.-G. Chun, "Orca: A Distributed Serving System for Transformer-Based Generative Models," *OSDI 2022*. [原文链接](https://www.usenix.org/conference/osdi22/presentation/yu)
2. A. Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve," *OSDI 2024*. [原文链接](https://doi.org/10.48550/arXiv.2403.02310)
3. K. Zhu, Y. Gao, Y. Zhao, L. Zhao, G. Zuo, and Y. Gu, "NanoFlow: Towards Optimal Large Language Model Serving Throughput," *OSDI 2025*. [原文链接](https://doi.org/10.48550/arXiv.2408.12757)
4. B. Wu et al., "FastServe: Iteration-Level Preemptive Scheduling for Large Language Model Inference," *NSDI 2026*. [原文链接](https://doi.org/10.48550/arXiv.2305.05920)
5. Y. Sheng, S. Cao, D. Li, B. Zhu, Z. Li, and D. Zhuo, "Fairness in Serving Large Language Models," *OSDI 2024*. [原文链接](https://doi.org/10.48550/arXiv.2401.00588)
6. J. Chen et al., "TokenFlow: Responsive LLM Text Streaming Serving under Request Burst via Preemptive Scheduling," *EuroSys 2026*. [原文链接](https://doi.org/10.1145/3767295.3769328)
7. W. Zhang et al., "JITServe: SLO-aware LLM Serving with Imprecise Request Information," *NSDI 2026*. [原文链接](https://www.usenix.org/conference/nsdi26/presentation/zhang-wei)
8. E. Cho, J. Bang, R. Hwang, and M. Rhu, "PASCAL: A Phase-Aware Scheduling Algorithm for Serving Reasoning-based Large Language Models," *HPCA 2026*. [原文链接](https://doi.org/10.1109/hpca68181.2026.11408493)

### 对应 PPT 第 23 页（[跳转到交互演示第 23 页](/slides/llm-inference/#s23)）

1. Y. Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving," *OSDI 2024*. [原文链接](https://doi.org/10.48550/arXiv.2401.09670)
2. P. Patel et al., "Splitwise: Efficient Generative LLM Inference Using Phase Splitting," *ISCA 2024*. [原文链接](https://doi.org/10.1109/isca59077.2024.00019)
3. R. Qin, Z. Li, W. He, M. Zhang, Y. Wu, and W. Zheng, "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving," *ACM TOS, 2026*. [原文链接](https://doi.org/10.1145/3773772)
4. Z. Lin, H. Xu, G. Chen, Z. Chen, Y. Lu, and X. Zhang, "Bullet: Boosting GPU Utilization for LLM Serving via Dynamic Spatial-Temporal Orchestration," *ASPLOS 2026*. [原文链接](https://doi.org/10.1145/3779212.3790135)
5. B. Wu, S. Liu, Y. Zhong, P. Sun, X. Liu, and X. Jin, "LoongServe: Efficiently Serving Long-context Large Language Models with Elastic Sequence Parallelism," *SOSP 2024*. [原文链接](https://doi.org/10.1145/3694715.3695948)
6. B. Sun et al., "Llumnix: Dynamic Scheduling for Large Language Model Serving," *OSDI 2024*. [原文链接](https://doi.org/10.48550/arXiv.2406.03243)
7. Y. Mei, Y. Zhuang, X. Miao, J. Yang, Z. Jia, and R. Vinayak, "Helix: Serving Large Language Models over Heterogeneous GPUs and Network via Max-Flow," *ASPLOS 2025*. [原文链接](https://doi.org/10.1145/3669940.3707215)
8. Y. Fu et al., "ServerlessLLM: Low-Latency Serverless Inference for Large Language Models," *OSDI 2024*. [原文链接](https://www.usenix.org/conference/osdi24/presentation/fu)
9. C. Lou et al., "HydraServe: Minimizing Cold Start Latency for Serverless LLM Serving in Public Clouds," *NSDI 2026*. [原文链接](https://www.usenix.org/conference/nsdi26/presentation/lou)
10. T. Zhou et al., "Janus: Multi-LLM Serving at Production Scale," *SOSP 2026*. [原文链接](https://doi.org/10.1145/3830418.3843867)
11. Y. Wu et al., "DualPath: Accelerating Agentic LLM Inference by Harvesting Disaggregated KV-Cache Storage I/O," *SIGCOMM 2026*. [原文链接](https://doi.org/10.1145/3789240.3829159)
12. Y. Liu et al., "CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving," *SIGCOMM 2024*. [原文链接](https://doi.org/10.1145/3651890.3672274)
13. Y. Lin, V. Liu, T. Luo, C. Xu, and K. Ye, "Connex: Endpoint Mobility Primitives for Dynamic LLM Serving," *SIGCOMM 2026*. [原文链接](https://doi.org/10.1145/3789240.3829200)
14. C. Hwang et al., "MSCCL++: Rethinking GPU Communication Abstractions for AI Inference," *ASPLOS 2026*. [原文链接](https://doi.org/10.1145/3779212.3790188)

### 对应 PPT 第 24 页（[跳转到交互演示第 24 页](/slides/llm-inference/#s24)）

1. C. Hwang et al., "Tutel: Adaptive mixture-of-experts at scale," *MLSys 2023*. [原文链接](https://doi.org/10.48550/arXiv.2206.03382)
2. R. Zhu, Z. Jiang, C. Jin, P. Wu, C. A. Stuardo, and D. Wang, "MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism," *SIGCOMM 2025*. [原文链接](https://doi.org/10.48550/arXiv.2504.02263)
3. S. Zhang et al., "COMET: Fine-grained Computation-communication Overlapping for Mixture-of-Experts," *MLSys 2025*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2025/hash/e27ea0cd50b798ff8942caf9203f0992-Abstract-Conference.html)
4. Y. Liang et al., "StreamEP: Straggler-Tolerant MoE Decoding without Communication Barriers," *SOSP 2026*. [原文链接](https://doi.org/10.1145/3830418.3843869)
5. Y. Liu et al., "UBEP: Re-architecting Expert Parallelism Communication Library for Production Superpods," *SIGCOMM 2026*. [原文链接](https://doi.org/10.1145/3789240.3829183)
6. Z. Zhou et al., "MoE-Hub: Taming Software Complexity for Seamless MoE Overlap with Hardware-Accelerated Communication on Multi-GPU Systems," *ISCA 2026*. [原文链接](https://doi.org/10.1109/isca66397.2026.00172)
7. A. Zhao et al., "CRAFT: Fine-Grained Cost-Aware Expert Replication For Efficient Mixture-of-Experts Serving," *MLSys 2026*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2026/hash/3a7f9e485845dac27423375c934cb4db-Abstract-Conference.html)
8. Q. Liu et al., "FluxMoE: Decoupling Expert Residency for High-Performance MoE Serving," *arXiv:2604.02715, 2026*. [原文链接](https://doi.org/10.48550/arXiv.2604.02715)
9. S. Cao et al., "MoE-Lightning: High-Throughput MoE Inference on Memory-constrained GPUs," *ASPLOS 2025*. [原文链接](https://doi.org/10.1145/3669940.3707267)
10. K. Kamahori, T. Tang, Y. Gu, K. Zhu, and B. Kasikci, "Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2402.07033)
11. H. Chen et al., "KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models," *SOSP 2025*. [原文链接](https://doi.org/10.1145/3731569.3764843)

### 对应 PPT 第 25 页（[跳转到交互演示第 25 页](/slides/llm-inference/#s25)）

1. J. Yao, H. Li, Y. Liu, S. Ray, Y. Cheng, and Q. Zhang, "CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion," *EuroSys 2025*. [原文链接](https://doi.org/10.1145/3689031.3696098)
2. C. Jin et al., "RAGCache: Efficient Knowledge Caching for Retrieval-Augmented Generation," *ACM TOCS, 2025*. [原文链接](https://doi.org/10.1145/3768628)
3. Z. Hu et al., "HedraRAG: Co-Optimizing Generation and Retrieval for Heterogeneous RAG Workflows," *SOSP 2025*. [原文链接](https://doi.org/10.1145/3731569.3764806)
4. C. Lin et al., "Parrot: Efficient Serving of LLM-based Applications with Semantic Variable," *OSDI 2024*. [原文链接](https://www.usenix.org/conference/osdi24/presentation/lin-chaofan)
5. M. Luo et al., "Agentix: An Efficient Serving Engine for LLM Agents as General Programs," *NSDI 2026*. [原文链接](https://www.usenix.org/conference/nsdi26/presentation/luo)
6. T. Fang et al., "FlashAgents: Accelerating Multi-Agent LLM Systems via Streaming Prefill Overlap," *MLSys 2026*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2026/hash/9a6f6e0d6781d1cb8689192408946d73-Abstract-Conference.html)
7. K. Mei et al., "AIOS: LLM Agent Operating System," *COLM 2025*. [原文链接](https://arxiv.org/abs/2403.16971)
8. Z. Li et al., "MemOS: A Memory OS for AI System," *arXiv:2507.03724, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2507.03724)
9. L. Chen, Z. Ye, Y. Wu, D. Zhuo, L. Ceze, and A. Krishnamurthy, "Punica: Multi-Tenant LoRA Serving," *MLSys 2024*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2024/hash/054de805fcceb78a201f5e9d53c85908-Abstract-Conference.html)
10. Y. Sheng et al., "SLoRA: Scalable Serving of Thousands of LoRA Adapters," *MLSys 2024*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2024/hash/906419cd502575b617cc489a1a696a67-Abstract-Conference.html)
11. J. Park et al., "AttAcc! Unleashing the Power of PIM for Batched Transformer-based Generative Model Inference," *ASPLOS 2024*. [原文链接](https://doi.org/10.1145/3620665.3640422)
12. G. Heo et al., "NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing," *ASPLOS 2024*. [原文链接](https://doi.org/10.1145/3620666.3651380)
13. Z. Li et al., "TokenStack: A Heterogeneous HBM-PIM Architecture and Runtime for Efficient LLM Inference," *arXiv:2605.05639, 2026*. [原文链接](https://doi.org/10.48550/arXiv.2605.05639)
14. Z. Mo et al., "LUT Tensor Core: A Software-Hardware Co-Design for LUT-Based Low-Bit LLM Inference," *ISCA 2025*. [原文链接](https://doi.org/10.1145/3695053.3731057)
15. C. He et al., "WaferLLM: Large Language Model Inference at Wafer Scale," *OSDI 2025*. [原文链接](https://www.usenix.org/conference/osdi25/presentation/he)
16. H. Zhang, A. Ning, R. Prabhakar, and D. Wentzlaff, "LLMCompass: Enabling Efficient Hardware Design for Large Language Model Inference," *ISCA 2024*. [原文链接](https://doi.org/10.1109/isca59077.2024.00082)
17. A. Agrawal et al., "Vidur: A Large-Scale Simulation Framework For LLM Inference," *MLSys 2024*. [原文链接](https://doi.org/10.48550/arXiv.2405.05465)
18. J. Cho, H. Choi, G. Heo, and J. Park, "LLMServingSim 2.0: A Unified Simulator for Heterogeneous and Disaggregated LLM Serving Infrastructure," *ISPASS 2026*. [原文链接](https://doi.org/10.1109/ispass69572.2026.00012)

### 对应 PPT 第 26 页（[跳转到交互演示第 26 页](/slides/llm-inference/#s26)）

1. Z. Zhou et al., "A Survey on Efficient Inference for Large Language Models," *arXiv:2404.14294, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2404.14294)
2. C. Zhao et al., "Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures," *ISCA 2025*. [原文链接](https://doi.org/10.1145/3695053.3731412)
3. L. Chen, M. Zaharia, and J. Zou, "Frugalgpt: How to use large language models while reducing cost and improving performance," *TMLR, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2305.05176)
4. Y. Yao, J. Duan, K. Xu, Y. Cai, Z. Sun, and Y. Zhang, "A survey on large language model (llm) security and privacy: The good, the bad, and the ugly," *High-Confidence Computing, 2024*. [原文链接](https://doi.org/10.1016/j.hcc.2024.100211)
5. L. Lim, D. Agrawal, and A. E. Abbadi, "Private LLM Inference with Homomorphic Encryption," *VLDB 2026*. [原文链接](https://doi.org/10.14778/3827998.3828152)
6. R. Gond, A. K. Kamath, R. Ramjee, and A. Panwar, "LLM-42: Enabling Determinism in LLM Inference with Verified Speculation," *SOSP 2026*. [原文链接](https://doi.org/10.1145/3830418.3843901)
7. J. Kim, B. Shin, J. Chung, and M. Rhu, "The Cost of Dynamic Reasoning: Demystifying AI Agents and Test-Time Scaling from an AI Infrastructure Perspective," *HPCA 2026*. [原文链接](https://doi.org/10.1109/hpca68181.2026.11408569)
8. G. Li, J. Tian, and X. Zhou, "Data Management for Agentic Memory: Foundations, Systems, and Challenges," *VLDB 2026*. [原文链接](https://doi.org/10.14778/3827998.3828145)

---

> **系列导航**：[← 上一章：单机引擎与内核](/posts/llm-inference-ch03a-inference-engine/) ｜ [打开交互演示对应章节（P20–P26）](/slides/llm-inference/#s20) ｜ [配套先修路线（Stage 04 · 分布式集群与协同）](/posts/llm-inference-learning-roadmap/#stage-04) ｜ [查看英文先修学习路线 →](/posts/llm-inference-learning-roadmap/)
