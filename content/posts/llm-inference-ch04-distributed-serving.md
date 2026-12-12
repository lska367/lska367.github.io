---
title: "LLM 高效推理精读（五）：分布式服务——PD/AF 解耦、Wide-EP、KV 池与开源框架横评（P22–P28）"
date: 2026-12-12T14:00:00+08:00
description: "逐页精读 CH 04（P22–P28）：以双 SLO Goodput 为纲，定量推导分页显存、连续/分块与 NanoFlow 微批调度、PD/AF 解耦与 DualPath、Wide-EP All-to-All 与热点倾斜、全局 KV 池传输 vs 重算盈亏点，并横评六大开源推理框架。"
tags: ["LLM推理", "PagedAttention", "PD解耦", "Wide-EP", "分布式KV池", "分章精读"]
series: ["LLM 高效推理 PPT 分章精读"]
aliases: ["/posts/llm-inference-ch03b-serving-and-hardware/"]
math: true
ShowToc: true
TocOpen: true
---

> **系列导航**：[← 上一章：单机内核与并行解码](/posts/llm-inference-ch03-engine-kernels/) ｜ [打开交互演示对应章节（P22–P28）](/slides/llm-inference/#s22) ｜ [配套先修路线（Stage 04 · 分布式集群与 KV 池）](/posts/llm-inference-learning-roadmap/#stage-04) ｜ [本章论文清单](/posts/llm-inference-paper-list/#ch04) ｜ [下一章：硬件协同与全栈闭环 →](/posts/llm-inference-ch05-hardware-synergy/)

单机引擎将单卡算力与带宽逼近物理极限后，云端多租户在线服务面临更复杂的系统目标——不再是离线基准的“裸吞吐”，而是在严格双分位数延迟契约（SLO）约束下的**集群有效吞吐（Goodput）**：

$$
\max\;\mathrm{Goodput} = \mathrm{Throughput}_{\mathrm{SLO}} \quad \text{s.t.} \quad \mathrm{TTFT}_{P99} \le \delta_1,\;\; \mathrm{TPOT}_{P99} \le \delta_2
$$

本章（CH 04，P22–P28）系统拆解显存虚拟化、迭代微批调度、PD/AF 解耦网络、Wide-EP MoE 通信账本、分布式 KV 内存池盈亏边界，并给出六大主流开源推理框架的客观架构定位横评。

![第 04 章：分布式服务、Wide-EP 与全局 KV 内存池架构图](/img/llm-inference-ch04-serving-flow.svg)

---

## 第 23 页：显存虚拟化与前缀树——PagedAttention、vAttention 与 RadixAttention {#s23}

> **交互式演示直达**：[第 23 页分页按需显存池与 Radix 前缀树共享动画](/slides/llm-inference/#s23)

### 1.1 分页显存的碎片上界证明与 CUDA VMM

早期推理服务按最大序列上限为每个请求连续预留 KV 显存，实测内部与预留碎片常高达 **$\sim 60\%$**。**PagedAttention（vLLM, SOSP 2023）** 平移操作系统虚拟内存页表思想，将逻辑连续序列按固定块大小 $B_{\mathrm{block}}$（如 $16$ 词元/块）映射至离散物理显存页：

$$
A = B_{\mathrm{block}}\lceil L / B_{\mathrm{block}}\rceil, \qquad 0 \le w = A - L \le B_{\mathrm{block}} - 1, \qquad \mathbb{E}[w] \approx \frac{B_{\mathrm{block}} - 1}{2}
$$

对于 $B_{\mathrm{block}} = 16$、序列长 $L = 2048$，单请求最大尾块浪费不超过 $15$ 个词元槽位（$\lt 0.8\%$），综合显存浪费压低至 **$\lt 4\%$**，使有效并发批容量提升 $2\text{–}4\times$。后续演进进一步减少页表开销与支持多租户弹性：
- **vAttention（ASPLOS 2025）**：直接调用底层 CUDA 虚拟内存管理 API（VMM）动态映射物理页，保持内核看到的虚拟地址完全连续，免除改写注意力算子页表索引逻辑；
- **ConServe（ISCA 2026）与 Prism（OSDI 2026）**：分别面向多轮对话连续性保活与多模型间显存气球式动态弹性共享。

### 1.2 前缀树零拷贝共享与混合架构前缀缓存

在系统提示、Few-shot 与多轮 Agent 工具调用中，大量并发请求共享完全相同的前缀。**RadixAttention（SGLang, NeurIPS 2024）** 将物理 KV 块组织为带 LRU 淘汰的基数树（Radix Tree），新请求通过最长前缀匹配实现零拷贝复用（**ChunkAttention, ACL 2024** 则在分块内核中进一步共享计算）；针对混合 SSM-Attention 架构，**Marconi（MLSys 2025）** 解决了线性递推状态无法任意词元切片回退的前缀缓存难题。

**边界权衡**：页表间接寻址对底层注意力内核提出不连续访存要求；在多前缀高突发流量下，单纯依赖单卡 HBM 的 LRU 基数树极易发生缓存抖动（Thrashing），必须配合分布式分层 KV 池（S27）。

---

## 第 24 页：迭代级调度演进——连续批、分块预填充与同卡微批重叠 {#s24}

> **交互式演示直达**：[第 24 页四代调度甘特图时间游标对比演示](/slides/llm-inference/#s24)

显存分页扩大并发池后，时间轴调度经历了四代清晰演进：
1. **静态批空洞 → 连续批处理（Orca, OSDI 2022）**：将调度粒度从“请求级”下沉至“单步迭代级”，任何请求吐出结束符即刻释放槽位补入新请求，消除长短句混排木桶空洞；
2. **分块预填充混批（Sarathi-Serve, OSDI 2024）**：连续批仍会被突发长提示 Prefill 长时间霸占 GPU，引发在线解码用户字间延迟（ITL）剧烈尖刺。Sarathi-Serve 将长输入切分为定长块 $C_{\mathrm{chunk}}$ 与活跃 Decode 词元混批执行：

$$
\mathrm{ITL}_{\mathrm{chunk}} \approx T_{\mathrm{dec}}(B_{\mathrm{dec}}) + T_{\mathrm{prefill}}(C_{\mathrm{chunk}}) \le \mathrm{SLO}_{\mathrm{ITL}}
$$

3. **同卡微批三引擎流水（NanoFlow, OSDI 2025）**：将单个调度步再拆为微批次（Nano-batches），令同一张 GPU 内的矩阵计算（Tensor Core）、访存密集注意力（HBM）与跨卡集合通信（NVLink）三类独立硬件引擎在微秒级并行重叠；**vLLM V1** 与 **SGLang v0.4** 则通过零开销异步 CPU 调度循环消除了 Python 调度器气泡；
4. **抢占与推理阶段感知（FastServe, NSDI 2026；PASCAL, HPCA 2026）**：分别治理多租户队头阻塞与 LRM 长思考模型的动态阶段切换。

**边界权衡**：同卡分块混批存在固有折中——$C_{\mathrm{chunk}}$ 过大仍导致 ITL 抖动，$C_{\mathrm{chunk}}$ 过小则会多次重复读入历史 KV 降低预填充效率；当超长提示（$\gt 32\text{K}$）叠加严苛双 SLO 时，必须走向物理/弹性解耦。

---

## 第 25 页：PD 与 AF 物理/弹性解耦——异构实例配比与双路径网络 {#s25}

> **交互式演示直达**：[第 25 页 PD/AF 解耦与 DualPath 双路径 RDMA 动画](/slides/llm-inference/#s25)

### 3.1 PD 阶段解耦与 AF（Attention-FFN）异构解耦

Prefill（高算力敏感）与 Decode（高显存容量与带宽敏感）对机型规格及并行策略的需求截然相反。**DistServe（OSDI 2024）**、**Splitwise（ISCA 2024）**、**Mooncake（ACM TOS 2026）** 与 **vLLM 解耦架构** 将集群物理划分为独立的 Prefill 池与 Decode 池：

$$
(\mathrm{TP}_P, \mathrm{EP}_P) \perp (\mathrm{TP}_D, \mathrm{EP}_D), \qquad T_{\mathrm{xfer}} \approx \frac{M_{\mathrm{kv}}}{\mathrm{BW}_{\mathrm{RDMA}}} \le \mathrm{SLO}_{\mathrm{TTFT}} - T_{\mathrm{comp}}^P
$$

面对超大规模稀疏 MoE，**MegaScale-Infer（SIGCOMM 2025）**、**Step-3（AFD）**、**FastAFD** 与 **vLLM AFD 插件** 进一步提出 **Attention-FFN 解耦（AFD）**：将高吞吐批处理 Attention 部署在带宽友好节点，而将庞大稀疏专家 FFN 集中至算力/显存高密池并双向流水通信。**Llumnix（OSDI 2024）**、**LoongServe（SOSP 2024）** 与 **Bullet（ASPLOS 2026）** 则提供跨实例实时迁移与时空弹性调度以应对突发偏斜负载。

### 3.2 DualPath 化解 Agentic 存储网卡拥塞

在缓存命中率超 $90\%$ 的多轮 Agent 负载中，海量远端 KV 存储读取流量全数涌向 Prefill 节点网卡，而 Decode 节点存储侧网卡却高度空闲。**DualPath（SIGCOMM 2026）** 借道空闲的 Decode 网卡并发拉取存储 KV 并经集群高速互联转发，使集群有效 KV 读取聚合带宽接近翻倍。

**边界说明**：PD/AF 解耦强依赖高带宽低延迟 RDMA/NVLink 互联（通常需 $\ge 400\,\text{Gbps}$ 网卡）；在短输入低负载或昼夜输入/输出长度比剧烈波动的场景下，静态固定 P:D 配比易产生算力/显存闲置，需配合弹性角色切换与自动扩缩容。

---

## 第 26 页：大规模 Wide-EP MoE 服务与 DeepEP 通信-计算重叠 {#s26}

> **交互式演示直达**：[第 26 页 Wide-EP 与 DeepEP 通信重叠仿真器（含 $\mathrm{EP}$ 与热点倾斜 $\sigma$ 双滑块）](/slides/llm-inference/#s26)

千亿级稀疏 MoE（如 256 个路由专家、每词激活 top-8）在多机部署面临两大核心矛盾：**跨节点 All-to-All 专家分发/汇聚通信**，以及**热点专家负载倾斜导致的同步栅栏木桶拖尾（Straggler）**。

### 4.1 定量算例：Wide-EP 带宽与热点倾斜账本

以 DeepSeek-V3 类 MoE 单层 Decode 为基准（$256$ 个路由专家，每专家含 3 个 $7168 \times 2048$ 矩阵，FP8 约 $44.04\,\text{MB}$/专家；每 GPU 微批 $B_{\mathrm{mb}} = 64$ 词元，top-8 路由，FP8 Dispatch $1\,\text{B/el}$、BF16 Combine $2\,\text{B/el}$）：
- 单微批跨卡通信净载荷：$\text{Dispatch} = 64 \times 8 \times 7168 \times 1\,\text{B} \approx 3.67\,\text{MB}$，$\text{Combine} = 64 \times 8 \times 7168 \times 2\,\text{B} \approx 7.34\,\text{MB}$，单层合计约 **$11.0\,\text{MB}$**；
- 按实测有效 HBM 带宽 $\sim 2.8\,\text{TB/s}$、节点内 NVLink 有效 $\sim 450\,\text{GB/s}$（固定延迟 $15\,\mu\text{s}$）、跨节点 400G RDMA 有效 $\sim 45\,\text{GB/s}$（固定延迟 $35\,\mu\text{s}$）核算：

| 并行度 $\mathrm{EP}$ | 互联域 | 每卡专家数 | 单卡 FFN 权重读 | $T_{\mathrm{ffn}}$（理想均摊） | $T_{\mathrm{A2A}}$（Dispatch+Combine） | 串行总耗时 | TBO 重叠耗时（$\sigma=1.4\times$） | 主导瓶颈诊断 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **8** | 机内 NVLink | 32 | 1.409 GB | 0.503 ms | 0.039 ms | 0.543 ms | 0.705 ms | **FFN 权重读与热点主导** |
| **32** | 4 机 RDMA | 8 | 0.352 GB | 0.126 ms | 0.280 ms | 0.405 ms | 0.280 ms | 跨机 RDMA 浮现，TBO 吸收 FFN |
| **64** | 8 机 RDMA | 4 | 0.176 GB | 0.063 ms | 0.280 ms | 0.343 ms | 0.280 ms | **通信主导，亟需高批 + 低延 RDMA** |
| **128** | 16 机 RDMA | 2 | 0.088 GB | 0.031 ms | 0.280 ms | 0.311 ms | 0.280 ms | 每卡权重极小，依赖注意力+共享专家掩盖 |
| **256** | 32 机 RDMA | 1 | 0.044 GB | 0.016 ms | 0.280 ms | 0.295 ms | 0.280 ms | 极致单卡延迟，放大单卡故障域 |

注：完整解码步的计算轨道还包含 MLA 注意力与共享专家计算（典型约 $0.20\text{–}0.25\,\text{ms}$/微批），因此 **双微批乒乓重叠（Two-Batch Overlap, TBO）** 让微批 A 执行 Attention + FFN 计算时，微批 B 借 **DeepEP** 低延迟 IBGDA（GPU 直接发起 RDMA、绕过 CPU 控制面）内核并发执行 Dispatch/Combine：

$$
T_{\mathrm{MoE}}^{\mathrm{TBO}} \approx \max\!\Big(\sigma \cdot T_{\mathrm{ffn}}(\mathrm{EP}),\; T_{\mathrm{A2A}}^{\mathrm{NVLink/RDMA}}(\mathrm{EP})\Big) \lt T_{\mathrm{disp}} + \sigma T_{\mathrm{ffn}} + T_{\mathrm{comb}}
$$

当线上某热门专家倾斜倍率 $\sigma$ 升至 $2.5\times$ 时，单一过载 GPU 会卡死全局同步栅栏。**EPLB（DeepSeek Open-Source Week）** 与 **CRAFT（MLSys 2026）** 在线监测热度并为高频专家动态部署冗余物理副本（如 256 逻辑专家映射至 288 物理槽位），将 $\sigma$ 压回 $1.1\text{–}1.2\times$；**COMET（MLSys 2025）**、**UBEP（SIGCOMM 2026）**、**StreamEP（SOSP 2026，无屏障容忍拖尾）**、**GC-MoE** 与 **MoE-Lightning（ASPLOS 2025）** 从通信原语到异构计算持续拓展边界。

**边界说明**：纯两阶段 TBO 重叠的时间隐藏理论上限不超过 **$2\times$**，且需要足够大的全局批次才能无损一分为二；超宽 $\mathrm{EP} \ge 128$ 会急剧放大单卡硬件故障的爆炸半径，必须配合快速容错降级与路由重构。

---

## 第 27 页：分布式 KV 内存层次与全局 KV 池——Mooncake、LMCache 与 Dynamo {#s27}

> **交互式演示直达**：[第 27 页分布式 KV 池仿真器（含 GQA/MLA 架构切换与 $L_{\mathrm{pre}}/\mathrm{BW}_{\mathrm{pool}}$ 双滑块）](/slides/llm-inference/#s27)

随着多轮 Agent 与超长文档问答普及，KV Cache 正在从单卡临时张量缓冲演进为跨 **HBM ↔ 主机 DRAM ↔ 本地 NVMe / 3FS ↔ 跨机 RDMA 全局内存池** 的分布式分级存储体系（Mooncake, ACM TOS 2026；LMCache；NVIDIA Dynamo；SGLang HiCache；DeepSeek 3FS；vLLM AIBrix；PolarKV, VLDB 2026；Strata, OSDI 2026；CachedAttention；MemServe；vLLM 分层/直连 NVMe KV）。

### 5.1 传输 vs 重算盈亏点定量推导

面对一段长度为 $L_{\mathrm{pre}}$ 的可复用前缀，究竟应从远程/下级 KV 池拉取，还是在本地 GPU 重新执行 Prefill 计算？物理决策取决于两者耗时比较：

$$
T_{\mathrm{fetch}} = \frac{M_{\mathrm{kv}}(L_{\mathrm{pre}})}{\mathrm{BW}_{\mathrm{pool}}} + T_{\mathrm{lat}} \;\lesseqgtr\; T_{\mathrm{recomp}}(L_{\mathrm{pre}}) = \frac{2 P_{\mathrm{act}} L_{\mathrm{pre}} + 2 N_{\mathrm{layer}} H_q d_h L_{\mathrm{pre}}^2}{\eta_{\mathrm{comp}}\,\mathrm{Peak}}
$$

（注：因果自注意力因下三角掩码使 $QK^\top$ 与 $PV$ 合计为 $2 N_{\mathrm{layer}} H_q d_h L^2$ 次浮点运算，全注意无掩码为 $4\times$；关键在于 $T_{\mathrm{fetch}}$ 随 $L_{\mathrm{pre}}$ **线性增长**，而 $T_{\mathrm{recomp}}$ 含二次项呈**超线性增长**。）

取单卡等效有效算力 $1.0\,\text{PFLOP/s}$（约单卡 H100 FP8 $50\%$ MFU；若 $60\%$ MFU 约 $1.19\,\text{PFLOP/s}$，对应 GQA-70B $32\text{K}$ 重算约 $4.9\,\text{s}$），以及 $50\,\text{GB/s}$（400G RDMA，$T_{\mathrm{lat}} = 3\,\text{ms}$）与 $10\,\text{GB/s}$（慢速网络/单盘 SSD，$T_{\mathrm{lat}} = 5\,\text{ms}$）两档池带宽核算：

| 模型 KV 规格 | 复用前缀 $L_{\mathrm{pre}}$ | 传输体积 $M_{\mathrm{kv}}$ | 重算总 FLOPs | 本地重算 $T_{\mathrm{recomp}}$（1 PF 等效） | RDMA 拉取（50 GB/s） | 拉取加速比 | SSD/慢网拉取（10 GB/s） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GQA-70B FP8** ($160\,\text{KB/tok}$) | 4K | 0.64 GB | 581 TF | 581 ms | 15.8 ms | $36.8\times$ | 69.0 ms |
| **GQA-70B FP8** | 32K | 5.12 GB | 5822 TF | 5822 ms (~4.9 s@1.19PF) | **105.4 ms** | **$46\text{–}55\times$** | 517.0 ms |
| **GQA-70B FP8** | 128K | 20.48 GB | 39395 TF | 39.4 s | 412.6 ms | $95.5\times$ | 2053.0 ms |
| **MLA-671B BF16** ($70\,\text{KB/tok}$) | 4K | 0.28 GB | 328 TF | 328 ms | 8.6 ms | $38.1\times$ | 33.0 ms |
| **MLA-671B BF16** | 32K | 2.24 GB | 4415 TF | 4415 ms | **47.8 ms** | **$92.4\times$** | 229.0 ms |
| **MLA-671B BF16** | 128K | 8.96 GB | 42221 TF | 42.2 s | 182.2 ms | $231.7\times$ | 901.0 ms |

**何时本地重算反而胜出（关键边界）**？
- 当在超高算力多卡预填充节点（如 $8\times\text{B200}$ 聚合有效算力达 $20\,\text{PFLOP/s}$）上处理**短前缀（$L_{\mathrm{pre}} = 2\text{K–}4\text{K}$）**时，GQA-70B 重算仅需 $\sim 29\,\text{ms}$；若此时依赖拥塞的 $10\,\text{GB/s}$ 存储网络叠加元数据查表延迟（$> 70\,\text{ms}$），**直接本地重算显著快于远程拉取**！
- 这也解释了为什么 **MLA 低秩压缩（$70\,\text{KB/tok}$）** 与 **CacheGen（SIGCOMM 2024）** 压缩流式传输对分布式 KV 池具有倍增价值——压缩单 Token 传输字节等价于成倍放大网络有效带宽，把盈亏长度 $L^*$ 压得更低。
- 在集群入口层，**NVIDIA Dynamo**、**SGLang** 与 **AIBrix** 通过 **KV 感知全局路由**把请求直接调度至已持有热缓存的实例，进一步避免不必要的跨机拷贝。

**工程边界**：全局 KV 池需维护严格的前缀哈希一致性、跨节点淘汰协调，以及多租户场景下的前缀隔离与安全防侧信道泄漏（防止通过缓存命中时间差探测他租户提示内容）。

---

## 第 28 页：Agentic 多轮工作流服务与六大开源推理框架横评 {#s28}

> **交互式演示直达**：[第 28 页多 Agent DAG 流式编排、RAG 跨块与六大开源框架定位矩阵](/slides/llm-inference/#s28)

### 6.1 打破“独立请求假设”的应用感知编排

现代生产负载不再是一条条彼此孤立的文本请求，而是多 Agent 协作 DAG、跨块 RAG 与多租户微调适配器共存的有状态工作流：

$$
T_{\mathrm{DAG}} = \max_{p \in \mathrm{paths}}\sum_{v \in p}\big(T_{\mathrm{pref}}^{(v)} + T_{\mathrm{dec}}^{(v)} + T_{\mathrm{tool}}^{(v)}\big) - T_{\mathrm{stream\text{-}overlap}}, \qquad \rho_{\mathrm{recomp}}^{\mathrm{CB}} \approx 15\%
$$

- **多 Agent 语义编排与流式接力（Parrot, OSDI 2024；Autellix；Continuum；FlashAgents, MLSys 2026）**：打破孤立请求排队，将多 Agent 依赖图关键路径下沉至调度器，上游 Agent 边解码边流式喂入下游 Prefill，并在工具等待间隙自动卸载保活 KV；
- **非前缀 RAG 选择性重算（CacheBlend, EuroSys 2025；RAGCache, ACM TOCS 2025）**：传统前缀树要求文档顺序从头一致，而 RAG 每次检索块排列组合多变；CacheBlend 借浅层偏差探查仅对跨块交叉注意力最敏感的约 $15\%$ 词元执行重算（视任务敏感度在 $5\%$–$18\%$ 区间可调），在保留融合精度的同时复用大部分预计算 KV；
- **多租户并发 LoRA（S-LoRA；Punica, MLSys 2024）**：利用统一分页适配器显存与分段批量矩阵乘（SGMV），在单一底座模型上并发服务数千个个性化 LoRA 适配器。

### 6.2 客观架构横评：六大主流开源 LLM 推理框架定位矩阵

2025–2026 年的开源推理生态已形成清晰的**“单机/多卡执行引擎层”与“分布式集群编排 / KV 内存池层”分层协同格局**，并不存在单一通吃全场景的通用最优解。下表基于公开架构文档与工程特性给出客观对比：

| 框架 / 系统 | 生态分层定位 | 核心架构机制 | 核心优势与适用场景 | 边界条件与工程权衡 |
| :--- | :--- | :--- | :--- | :--- |
| **vLLM (V1)** | 通用执行引擎 | PagedAttention + 零开销 V1 异步调度循环 + 分块预填充 + 多后端（PD/AFD 插件） | 模型生态最广、新开源模型首日支持快、多硬件后端（NVIDIA/AMD/TPU）与社区插件最全 | 极致定制内核与超宽多机 EP 特性往往需跟随特定内核版本与外部连接器（NIXL/Mooncake/LMCache）协同 |
| **SGLang** | 高效前缀与 Agent/EP 引擎 | RadixAttention 基数树 + XGrammar 零开销文法 FSM + HiCache + Wide-EP/DeepEP | 强前缀复用、结构化输出/Agent 工作流、DeepSeek 类超宽 EP 与 EAGLE-3 生产集成表现突出 | 对高度自定义非标准硬件后端覆盖面略窄于 vLLM，跨节点全局池常与外部存储后端联用 |
| **TensorRT-LLM** | NVIDIA 极限硅效编译运行时 | C++ 运行时 + 深度融合 FP8/NVFP4/Blackwell 原生内核 + TensorRT 图编译与 inflight batching | 在 Hopper/Blackwell 硬件上追求单机极致吞吐/延迟与确定性部署的企业级 NVIDIA 场景 | 深度绑定 NVIDIA 硬件生态；引擎构建编译链路与自定义非主流结构改造门槛相对更高 |
| **NVIDIA Dynamo** | 数据中心级分布式编排控制面 | KV 感知智能路由 + NIXL 统一零拷贝 KV 传输库 + 动态 P:D Planner（可纳管 TRT-LLM / vLLM / SGLang） | 大规模多机 PD 解耦集群、动态弹性扩缩容、跨引擎统一通信与全局 KV 调度 | 引入完整分布式控制面（路由/规划/传输服务），小规模单机或少量节点部署运维复杂度过重 |
| **LMCache** | 跨引擎分层 KV 缓存层 | GPU ↔ CPU DRAM ↔ 本地磁盘 / 分布式网络多级 KV 池 + 非前缀 CacheBlend 重算 | 为 vLLM/SGLang 等现有引擎无缝补齐跨请求、跨节点长上下文 KV 持久化与非前缀 RAG 复用 | 作为外挂缓存层依赖高带宽主机内存/RDMA 路径，极短前缀下查表与搬运开销可能高于本地重算 |
| **Mooncake** | 以 KVCache 为中心的解耦存储与服务架构 | 零拷贝 RDMA Transfer Engine + 集群空闲 DRAM/SSD 全局池 + Conductor 调度 | 超长上下文、高前缀命中与严苛双 SLO 下将集群冗余主机内存转化为全局弹性 KV 内存池 | 强依赖高速 RDMA 网络基础设施与精准容量规划，在低命中短输入负载下收益有限 |

> **选型实践原则**：生产系统往往采用**分层组合**而非二选一——例如以 `vLLM V1 / SGLang / TRT-LLM` 担任单节点执行引擎，向上对接 `NVIDIA Dynamo` 控制面并向下挂载 `LMCache / Mooncake` 全局 KV 内存池。

### 本章因果边界

至此软件栈已经从单卡内核一路武装到跨节点集群编排与全局 KV 池。然而，当软件把芯片带宽、网卡带宽与内存层次的每一分余量榨干后，跨代 GPU 算力与 HBM/网卡带宽之间持续扩大的物理剪刀差，便只能交由 **CH 05 硅片超节点、近存计算与全栈正交协同** 来重构硬件边界。

---

## 本章核验参考文献（按 PPT 页码分组） {#references}

以下条目全部对应交互式演示文稿底部可点击核验的原始论文与工程技术报告；更多跨层脉络请参阅 [精选论文清单与技术演进脉络](/posts/llm-inference-paper-list/#ch04)：

### 对应 PPT 第 23 页（[跳转到交互演示第 23 页](/slides/llm-inference/#s23)）

1. **[T1 里程碑]** W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," *SOSP 2023*. [原文链接](https://doi.org/10.1145/3600006.3613165)
2. **[T1 里程碑]** L. Zheng et al., "Efficiently Programming Large Language Models using SGLang," *NeurIPS 2024*. [原文链接](https://doi.org/10.48550/arXiv.2312.07104)
3. **[T1 里程碑]** R. Prabhu, A. Nayak, J. Mohan, R. Ramjee, and A. Panwar, "vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention," *ASPLOS 2025*. [原文链接](https://doi.org/10.1145/3669940.3707256)
4. **[T2 前沿]** L. Ye et al., "ChunkAttention: Efficient Self-Attention with Prefix-Aware KV Cache and Two-Phase Partition," *ACL 2024*. [原文链接](https://doi.org/10.18653/v1/2024.acl-long.623)
5. **[T2 前沿]** B. Li, "ConServe: Contiguity-Preserving Memory Management for Multi-Turn LLM Serving," *ISCA 2026*. [原文链接](https://doi.org/10.1109/isca66397.2026.00075)
6. **[T1 里程碑]** vLLM Team, "vLLM V1: A Major Upgrade to vLLM's Core Architecture," *vLLM Engineering Blog, 2025*. [原文链接](https://vllm.ai/blog/2025-01-27-v1-alpha-release)

### 对应 PPT 第 24 页（[跳转到交互演示第 24 页](/slides/llm-inference/#s24)）

1. **[T1 里程碑]** G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, and B.-G. Chun, "Orca: A Distributed Serving System for Transformer-Based Generative Models," *OSDI 2022*. [原文链接](https://www.usenix.org/conference/osdi22/presentation/yu)
2. **[T1 里程碑]** A. Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve," *OSDI 2024*. [原文链接](https://doi.org/10.48550/arXiv.2403.02310)
3. **[T2 前沿]** B. Wu et al., "FastServe: Iteration-Level Preemptive Scheduling for Large Language Model Inference," *NSDI 2026*. [原文链接](https://doi.org/10.48550/arXiv.2305.05920)
4. **[T1 里程碑]** K. Zhu, Y. Gao, Y. Zhao, L. Zhao, G. Zuo, and Y. Gu, "NanoFlow: Towards Optimal Large Language Model Serving Throughput," *OSDI 2025*. [原文链接](https://doi.org/10.48550/arXiv.2408.12757)
5. **[T1 里程碑]** vLLM Team, "vLLM V1: A Major Upgrade to vLLM's Core Architecture," *vLLM Engineering Blog, 2025*. [原文链接](https://vllm.ai/blog/2025-01-27-v1-alpha-release)
6. **[T1 里程碑]** SGLang Team (LMSYS), "SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer, Faster Structured Outputs," *LMSYS Engineering Blog, 2024*. [原文链接](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/)
7. **[T2 前沿]** E. Cho, J. Bang, R. Hwang, and M. Rhu, "PASCAL: A Phase-Aware Scheduling Algorithm for Serving Reasoning-based Large Language Models," *HPCA 2026*. [原文链接](https://doi.org/10.1109/hpca68181.2026.11408493)

### 对应 PPT 第 25 页（[跳转到交互演示第 25 页](/slides/llm-inference/#s25)）

1. **[T1 里程碑]** Y. Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving," *OSDI 2024*. [原文链接](https://doi.org/10.48550/arXiv.2401.09670)
2. **[T1 里程碑]** P. Patel et al., "Splitwise: Efficient Generative LLM Inference Using Phase Splitting," *ISCA 2024*. [原文链接](https://doi.org/10.1109/isca59077.2024.00019)
3. **[T2 前沿]** C. Hu et al., "Inference without Interference: Disaggregate LLM Inference for Mixed Downstream Workloads," *ACM Transactions on Architecture and Code Optimization, 2025*. [原文链接](https://doi.org/10.1145/3732941)
4. **[T1 里程碑]** R. Qin, Z. Li, W. He, M. Zhang, Y. Wu, and W. Zheng, "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving," *ACM TOS, 2026*. [原文链接](https://doi.org/10.1145/3773772)
5. **[T1 里程碑]** StepFun et al., "Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding," *arXiv:2507.19427, 2025*. [原文链接](https://arxiv.org/abs/2507.19427)
6. **[T1 里程碑]** Y. Wu et al., "DualPath: Accelerating Agentic LLM Inference by Harvesting Disaggregated KV-Cache Storage I/O," *SIGCOMM 2026*. [原文链接](https://doi.org/10.1145/3789240.3829159)
7. **[T2 前沿]** Y. Fu et al., "FastAFD: When Does Attention-FFN Disaggregation Pay on Rack-Scale NVLink?," *arXiv:2611.07149, 2026*. [原文链接](https://arxiv.org/abs/2611.07149)
8. **[T2 前沿]** vLLM Team, "Taking vLLM Apart: A Practical Guide to Disaggregated Serving," *vLLM Engineering Blog, 2026*. [原文链接](https://vllm.ai/blog/2026-09-29-disaggregated-serving-guide)
9. **[T2 前沿]** vLLM Team, "Announcing vLLM AFD Plugin: Disaggregating Attention and FFN for Flexible MoE Serving," *vLLM Engineering Blog, 2026*. [原文链接](https://vllm.ai/blog/2026-07-23-vllm-afd-plugin)

### 对应 PPT 第 26 页（[跳转到交互演示第 26 页](/slides/llm-inference/#s26)）

1. **[T1 里程碑]** DeepSeek-AI, "DeepSeek-V3/R1 Inference System Overview," *DeepSeek Open-Infra Technical Blog, 2025*. [原文链接](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
2. **[T1 里程碑]** DeepSeek-AI, "DeepEP: An Efficient Expert-Parallel Communication Library for MoE," *DeepSeek Open-Source Week, 2025*. [原文链接](https://github.com/deepseek-ai/DeepEP)
3. **[T2 前沿]** DeepSeek-AI, "DualPipe and EPLB: Bidirectional Pipeline Overlap and Expert-Parallel Load Balancer," *DeepSeek Open-Source Week, 2025*. [原文链接](https://github.com/deepseek-ai/DualPipe)
4. **[T1 里程碑]** R. Zhu, Z. Jiang, C. Jin, P. Wu, C. A. Stuardo, and D. Wang, "MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism," *SIGCOMM 2025*. [原文链接](https://doi.org/10.48550/arXiv.2504.02263)
5. **[T1 里程碑]** SGLang Team (LMSYS), "Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs," *LMSYS Engineering Blog, 2025*. [原文链接](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/)
6. **[T1 里程碑]** NVIDIA Technical Blog, "Scaling Large MoE Models with Wide Expert Parallelism on NVL72 Rack-Scale Systems," *NVIDIA Technical Blog, 2025*. [原文链接](https://developer.nvidia.com/blog/scaling-large-moe-models-with-wide-expert-parallelism-on-nvl72-rack-scale-systems/)
7. **[T1 里程碑]** Y. Liu et al., "UBEP: Re-architecting Expert Parallelism Communication Library for Production Superpods," *SIGCOMM 2026*. [原文链接](https://doi.org/10.1145/3789240.3829183)
8. **[T2 前沿]** Y. Liang et al., "StreamEP: Straggler-Tolerant MoE Decoding without Communication Barriers," *SOSP 2026*. [原文链接](https://doi.org/10.1145/3830418.3843869)
9. **[T2 前沿]** S. Cao et al., "MoE-Lightning: High-Throughput MoE Inference on Memory-constrained GPUs," *ASPLOS 2025*. [原文链接](https://doi.org/10.1145/3669940.3707267)
10. **[T2 前沿]** Y. Li, K. Liu, and T. Lan, "GC-MoE: Overlapping Expert-Parallel Token Dispatch with FP8/FP4 Grouped GEMM via CUDA Green Contexts," *arXiv:2611.04222, 2026*. [原文链接](https://doi.org/10.48550/arXiv.2611.04222)

### 对应 PPT 第 27 页（[跳转到交互演示第 27 页](/slides/llm-inference/#s27)）

1. **[T1 里程碑]** R. Qin, Z. Li, W. He, M. Zhang, Y. Wu, and W. Zheng, "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving," *ACM TOS, 2026*. [原文链接](https://doi.org/10.1145/3773772)
2. **[T1 里程碑]** Y. Liu et al., "LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference," *arXiv:2510.09665, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2510.09665)
3. **[T1 里程碑]** NVIDIA Technical Blog, "NVIDIA Dynamo: A Low-Latency Distributed Inference Framework for Scaling Reasoning AI Models," *NVIDIA Technical Blog, 2025*. [原文链接](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/)
4. **[T1 里程碑]** SGLang Team (LMSYS), "SGLang HiCache: Fast Hierarchical KV Caching with Your Favorite Storage Backends," *LMSYS Engineering Blog, 2025*. [原文链接](https://www.lmsys.org/blog/2025-09-10-sglang-hicache/)
5. **[T1 里程碑]** DeepSeek-AI, "3FS (Fire-Flyer File System): High-Performance Distributed File System for AI and KVCache," *DeepSeek Open-Source Week, 2025*. [原文链接](https://github.com/deepseek-ai/3FS)
6. **[T2 前沿]** The AIBrix Team et al., "AIBrix: Towards Scalable, Cost-Effective Large Language Model Inference Infrastructure," *arXiv:2504.03648, 2025*. [原文链接](https://arxiv.org/abs/2504.03648)
7. **[T2 前沿]** Y. Zhang et al., "PolarKV: Tier Locally, Serve Globally—A KV Cache over Cloud Memory and Storage," *VLDB 2026*. [原文链接](https://doi.org/10.14778/3827998.3828047)
8. **[T1 里程碑]** Y. Liu et al., "CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving," *SIGCOMM 2024*. [原文链接](https://doi.org/10.1145/3651890.3672274)
9. **[T2 前沿]** vLLM Team, "Tiered KV Cache Offloading in vLLM," *vLLM Engineering Blog, 2026*. [原文链接](https://vllm.ai/blog/2026-09-10-tiered-kv-offloading)
10. **[T2 前沿]** vLLM Team, "Skip the DRAM Tier: MoRI UMBP Runs the Agentic KV Cache on NVMe," *vLLM Engineering Blog, 2026*. [原文链接](https://vllm.ai/blog/2026-11-23-skip-the-dram-tier)

### 对应 PPT 第 28 页（[跳转到交互演示第 28 页](/slides/llm-inference/#s28)）

1. **[T1 里程碑]** C. Lin et al., "Parrot: Efficient Serving of LLM-based Applications with Semantic Variable," *OSDI 2024*. [原文链接](https://www.usenix.org/conference/osdi24/presentation/lin-chaofan)
2. **[T2 前沿]** M. Luo et al., "Autellix: An Efficient Serving Engine for LLM Agents as General Programs," *arXiv:2502.13965, 2025*. [原文链接](https://arxiv.org/abs/2502.13965)
3. **[T2 前沿]** H. Li et al., "Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live," *arXiv:2511.02230, 2025*. [原文链接](https://arxiv.org/abs/2511.02230)
4. **[T2 前沿]** T. Fang et al., "FlashAgents: Accelerating Multi-Agent LLM Systems via Streaming Prefill Overlap," *MLSys 2026*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2026/hash/9a6f6e0d6781d1cb8689192408946d73-Abstract-Conference.html)
5. **[T1 里程碑]** J. Yao, H. Li, Y. Liu, S. Ray, Y. Cheng, and Q. Zhang, "CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion," *EuroSys 2025*. [原文链接](https://doi.org/10.1145/3689031.3696098)
6. **[T1 里程碑]** Y. Sheng et al., "S-LoRA: Serving Thousands of Concurrent LoRA Adapters," *arXiv:2311.03285, 2023*. [原文链接](https://arxiv.org/abs/2311.03285)
7. **[T1 里程碑]** L. Chen, Z. Ye, Y. Wu, D. Zhuo, L. Ceze, and A. Krishnamurthy, "Punica: Multi-Tenant LoRA Serving," *MLSys 2024*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2024/hash/054de805fcceb78a201f5e9d53c85908-Abstract-Conference.html)
8. **[T1 里程碑]** vLLM Team, "vLLM V1: A Major Upgrade to vLLM's Core Architecture," *vLLM Engineering Blog, 2025*. [原文链接](https://vllm.ai/blog/2025-01-27-v1-alpha-release)
9. **[T1 里程碑]** SGLang Team (LMSYS), "SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer, Faster Structured Outputs," *LMSYS Engineering Blog, 2024*. [原文链接](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/)
10. **[T1 里程碑]** NVIDIA Technical Blog, "NVIDIA Dynamo: A Low-Latency Distributed Inference Framework for Scaling Reasoning AI Models," *NVIDIA Technical Blog, 2025*. [原文链接](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/)

### 本章正文延伸参考（前沿论文与工程报告）

1. N. Vaidya, F. Oh, and N. Comly, "Optimizing Inference on Large Language Models with NVIDIA TensorRT-LLM, Now Publicly Available," *NVIDIA, 2023*. [原文链接](https://github.com/NVIDIA/TensorRT-LLM)
2. **[T2 前沿]** R. Pan et al., "Marconi: Prefix Caching for the Era of Hybrid LLMs," *MLSys 2025*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2025/hash/7c180af017258d239bac6248d1eb26ac-Abstract-Conference.html)
3. **[T2 前沿]** S. Yu et al., "Prism: Cost-Efficient Multi-LLM Serving via GPU Memory Ballooning," *OSDI 2026*. [原文链接](https://www.usenix.org/conference/osdi26/presentation/yu-shan)
4. B. Sun et al., "Llumnix: Dynamic Scheduling for Large Language Model Serving," *OSDI 2024*. [原文链接](https://doi.org/10.48550/arXiv.2406.03243)
5. **[T2 前沿]** Z. Lin, H. Xu, G. Chen, Z. Chen, Y. Lu, and X. Zhang, "Bullet: Boosting GPU Utilization for LLM Serving via Dynamic Spatial-Temporal Orchestration," *ASPLOS 2026*. [原文链接](https://doi.org/10.1145/3779212.3790135)
6. B. Wu, S. Liu, Y. Zhong, P. Sun, X. Liu, and X. Jin, "LoongServe: Efficiently Serving Long-context Large Language Models with Elastic Sequence Parallelism," *SOSP 2024*. [原文链接](https://doi.org/10.1145/3694715.3695948)
7. **[T2 前沿]** S. Zhang et al., "COMET: Fine-grained Computation-communication Overlapping for Mixture-of-Experts," *MLSys 2025*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2025/hash/e27ea0cd50b798ff8942caf9203f0992-Abstract-Conference.html)
8. **[T2 前沿]** A. Zhao et al., "CRAFT: Fine-Grained Cost-Aware Expert Replication For Efficient Mixture-of-Experts Serving," *MLSys 2026*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2026/hash/3a7f9e485845dac27423375c934cb4db-Abstract-Conference.html)
9. **[T2 前沿]** Z. Xie et al., "Strata: Hierarchical Context Caching for Long Context Language Model Serving," *OSDI 2026*. [原文链接](https://www.usenix.org/conference/osdi26/presentation/xie-zhiqiang)
10. B. Gao et al., "Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention," *USENIX ATC 2024*. [原文链接](https://doi.org/10.48550/arXiv.2403.19708)
11. **[T2 前沿]** C. Hu et al., "MemServe: Context Caching for Disaggregated LLM Serving with Elastic Memory Pool," *arXiv:2406.17565, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2406.17565)
12. C. Jin et al., "RAGCache: Efficient Knowledge Caching for Retrieval-Augmented Generation," *ACM TOCS, 2025*. [原文链接](https://doi.org/10.1145/3768628)

---

> **系列导航**：[← 上一章：单机内核与并行解码](/posts/llm-inference-ch03-engine-kernels/) ｜ [打开交互演示对应章节（P22–P28）](/slides/llm-inference/#s22) ｜ [配套先修路线（Stage 04 · 分布式集群与 KV 池）](/posts/llm-inference-learning-roadmap/#stage-04) ｜ [本章论文清单](/posts/llm-inference-paper-list/#ch04) ｜ [下一章：硬件协同与全栈闭环 →](/posts/llm-inference-ch05-hardware-synergy/)
