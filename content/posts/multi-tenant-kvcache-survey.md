---
title: "多租户大模型推理 KV 缓存管理优化：60 篇文献系统综述与 D1–D4 立项方案"
date: 2026-12-13T09:00:00+08:00
description: "系统整合 60 篇核验文献（50 篇顶会/期刊 + 10 篇显式标注的 arXiv 预印本）、15 个主流开源生产系统与 20 个轨迹评测工具的多租户 KV 缓存管理综述与研究立项提案：涵盖形式化多目标模型、四支柱分类、带宽-重算物理边界、R1–R6 研究空白矩阵、D1–D4 立项卡与 12 周实验执行方案。"
tags: ["LLM推理", "KV Cache", "多租户", "文献综述", "研究提案"]
series: ["多租户 KV 缓存管理优化研究立项"]
math: true
ShowToc: true
TocOpen: true
---

> **专栏导航**：[← 返回 15 页演示总览](/posts/multi-tenant-kvcache-slides/) ｜ [打开全屏交互式演示 ↗](/slides/multi-tenant-kvcache/) ｜ [4 周英文先修与精读路线 →](/posts/multi-tenant-kvcache-learning-roadmap/)

本文系统整合了面向多租户共享 GPU 集群环境下的大语言模型（LLM）推理 KV 缓存管理优化综述与研究立项方案，覆盖经逐篇核验的 **60 篇核心文献**（2023–2026 年，含 **50 篇同行评审顶级会议/期刊发表论文**与 **10 篇显式标注的 `arXiv preprint`**；2025–2026 年前沿工作占比 76.7%）、**15 个开源推理引擎/中间件/控制平面系统**以及 **20 个公开生产轨迹、仿真器与压测工具**。所有文献均可在 [15 页交互式演示文稿](/slides/multi-tenant-kvcache/) 底部点击引文芯片查看完整作者、出处、核心机制与原文链接。

---

## 1. 问题定义、系统架构与形式化建模 {#problem-and-formulation}

> **交互演示直达**：[P02 问题背景与四大差异](/slides/multi-tenant-kvcache/#s2) · [P03 形式化多目标优化模型](/slides/multi-tenant-kvcache/#s3) · [P04 带宽 vs 重算实时物理仿真](/slides/multi-tenant-kvcache/#s4)

### 1.1 多租户推理中 KV 缓存的瓶颈演化

随着大语言模型服务从单轮对话演进至长上下文检索增强生成（RAG）、代码库级辅助编程以及多轮工具调用智能体（Agentic Workflows），云推理平台普遍在共享 GPU 集群上同时托管交互式聊天、编程助手、多步智能体及离线批处理等多类租户负载。在自回归 Transformer 解码过程中，每个请求的上下文状态均需以 KV 张量形式驻留内存以避免重复计算；单 token 的 KV 缓存体积为 $S_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot b_{\text{elem}}$，单个长上下文请求即可占用数 GiB 至数十 GiB 显存。在真实云生产流量下（参见大型云厂商追踪研究 `[wang2025kvcachewild]` 与大规模对话/工具轨迹研究 `[qin2025mooncake]`），KV 缓存已从附属于算子的临时中间张量，演变为横跨 GPU HBM、主机 DRAM、CXL 内存池、NVMe SSD 与 RDMA 网络的一等稀缺状态资源。

![多租户 KV 缓存系统架构与隔离边界](/img/mt-kvcache-architecture.svg)

如上图所示，多租户 KV 缓存管理涵盖三个纵向协同平面与四个横向争用边界：控制平面负责缓存感知路由、公平与 SLO 调度、多租户配额及安全域管控；计算平面负责共置或 Prefill–Decode（P/D）分离节点上的连续批处理、前缀树管理及 LoRA/多模型显存复用；存储平面负责将活跃与历史 KV 状态沿 HBM、主机 DRAM、CXL/NVMe SSD 与跨节点 RDMA 池分级安置。四类多租户核心冲突——（1）路由亲和与负载均衡、（2）HBM 配额与抢占干扰、（3）跨租户前缀共享与侧信道边界、（4）分级加载带宽与本地重算拐点——在跨层交互中高度耦合。

### 1.2 为何多租户 KV 缓存不同于单租户推理与传统 OS/DB 缓冲池

若直接套用单租户 LLM 推理优化或传统操作系统/数据库缓冲池（OS Page Cache / DB Buffer Pool）理论，往往难以解决多租户 KV 缓存的核心矛盾，原因在于四项结构性差异：

| 对比维度 | 传统 OS 页缓存 / DB 缓冲池 | 单租户 LLM 推理 KV 缓存 | 多租户共享集群 LLM KV 缓存 |
| :--- | :--- | :--- | :--- |
| **对象生命周期与容量确定性** | 页面固定大小、请求工作集相对可界定 | 序列长度动态线性增长、自回归输出长度不可预知 `[kwon2023pagedattention]` | 多租户突发叠加导致工作集剧烈非平稳波动；多轮 Agent 存在工具暂停期驻留需求 `[li2025continuum]` |
| **缺失惩罚（Miss Penalty）本质** | 固定尺度的磁盘/远端 I/O 读延迟 | 可选择“从慢层加载”或“在 GPU 上按 $O(T^2)$ 复杂度重新 Prefill” `[gao2024cachedattention]` | 缺失触发的加载与重算会直接挤占同批其他租户的算力、HBM 带宽与 PCIe/RDMA 通道 `[xie2026strata]`、`[wu2026dualpath]` |
| **共享拓扑与语义依赖** | 块/页级独立索引，替换单元相互解耦 | 严格前缀树（Radix Tree）顺序依赖 `[zheng2024sglang]` 或需局部重算修正的非前缀块 `[yao2025cacheblend]` | 跨租户共享引发“搭便车”成本不公平 `[bai2026faircache]`、时间侧信道泄露 `[wu2025promptpeek]` 与位置无关缓存劫持 `[zhang2026hijackkv]` |
| **执行干扰与隔离目标** | 主要控制缓存命中率与磁盘 IOPS 争用 | 最大化单作业或聚合吞吐与平均延迟 | 需同步保障差异化 TTFT/ITL SLO、逐 token 延迟公平 `[bali2026fairinference]`、防扫描污染配额及租户隐私隔离 |

具体而言，多租户 KV 缓存与单租户优化的根本分水岭在于**性能与安全目标的不可加性**：单租户系统以最大化全局前缀命中率和聚合吞吐为目标，倾向于采用全局 LRU 驱逐、最长共享前缀优先调度、全量跨请求复用与热点粘性路由；但在多租户环境中，上述策略会放大“噪声邻居（noisy-neighbor）”扫描污染、低命中租户饥饿、跨租户提示词泄露以及慢层 I/O 导致的尾延迟恶化。

在共享 GPU 集群上承载异构多租户 LLM 推理服务时，KV 缓存管理不再是单一引擎内的“静态显存池分页”问题，而是一个跨越**集群路由层、连续批处理调度层、多级存储数据面、安全隔离边界与有损压缩策略空间**的耦合在线控制问题。本节给出面向多租户 KV 缓存管理优化的统一形式化模型，明确决策变量、硬件物理约束与内在帕累托权衡结构。

### 1.3 租户集合、请求流与异构 SLA/SLO 约束

设共享集群服务于租户集合 $\mathcal{U} = \{1, 2, \dots, U\}$。每个租户 $u \in \mathcal{U}$ 由五元组服务契约刻画：

$$
\Gamma_u = \big(w_u,\; \Theta_u,\; \sigma_u,\; \epsilon_u^{\text{acc}},\; \mathcal{W}_u\big)
$$

各分量定义如下：

1. **公平权重与优先级（$w_u \gt 0$）**：表征租户的契约资源份额（如满足 $\sum_{u \in \mathcal{U}} w_u = 1$ 或归一化权重）及过载时的相对保障优先级。
2. **多维度延迟 SLO 约束（$\Theta_u$）**：

   $$
   \Theta_u = \big(\theta_u^{\text{TTFT}},\; \theta_u^{\text{TPOT}},\; \theta_u^{\text{ITL}},\; \theta_u^{\text{E2E}},\; q_u\big)
   $$

   要求租户 $u$ 在统计窗口内至少 $q_u$ 分位（如 P95 或 P99）的请求同时满足首令牌延迟 $\text{TTFT}_r \le \theta_u^{\text{TTFT}}$、平均输出间隔 $\text{TPOT}_r \le \theta_u^{\text{TPOT}}$、解码步间延迟 $\text{ITL}_{r,k} \le \theta_u^{\text{ITL}}$；对于多轮智能体（Agentic）工作流或离线批处理租户，还包含端到端作业/轮次截止期 $\theta_u^{\text{E2E}}$。
3. **安全与共享隔离等级（$\sigma_u$）**：

   $$
   \sigma_u \in \{\text{Public-RO},\; \text{Bounded-Share},\; \text{Strict-Isolated},\; \text{Confidential-Key}\}
   $$

   分别对应“仅涉及公开只读前缀”、“允许在可量化侧信道泄露上界下进行受控共享”、“强制按租户命名空间硬隔离”以及“不可信云端需用户密钥编码保护”四类信任边界。
4. **有损压缩精度容忍上界（$\epsilon_u^{\text{acc}} \ge 0$）**：界定租户允许的最大任务质量/精度退化（如代码生成、数学推理与精准检索租户要求严格无损 $\epsilon_u^{\text{acc}} = 0$；开放摘要或一般对话租户可容忍有界近似 $\epsilon_u^{\text{acc}} \gt 0$）。
5. **到达包络与负载画像（$\mathcal{W}_u$）**：刻画租户的合规到达速率包络（如区分合规租户集合 $\mathcal{U}_{\text{wb}} \subseteq \mathcal{U}$ 与超额突发/扫描型噪声租户）、上下文长度分布、前缀共享结构以及多轮 Agent 工具调用暂停时长分布 $\tau_u^{\text{tool}}$。

租户 $u$ 的请求 $r \in \mathcal{R}_u$ 在时刻 $t_r^{\text{arr}}$ 到达，携带输入令牌序列 $P_r = (p_1, \dots, p_{L_r^{\text{in}}})$，按固定块大小 $B_{\text{tok}}$（典型值为 16–64 tokens）切分为逻辑 KV 块序列 $\mathbf{b}_r = (b_{r,1}, \dots, b_{r,m_r})$，其自回归输出长度 $L_r^{\text{out}}$ 在到达时未知；若部署多租户微调服务，请求还绑定可选 LoRA 适配器 $a_r \in \mathcal{A}_u$ 及多轮父会话谱系 $\text{parent}(r)$。

### 1.4 多级 KV 存储层次与传输-重算交叉条件

设集群计算节点集合为 $\mathcal{N} = \mathcal{N}_P \cup \mathcal{N}_D$：在统一混部架构下 $\mathcal{N}_P = \mathcal{N}_D$，在 Prefill–Decode（PD）分离架构下 $\mathcal{N}_P \cap \mathcal{N}_D = \emptyset$。KV 缓存分布在四级存储层次（机架内扩展还可于 DRAM 与 RDMA Pool 之间引入 CXL 交换机共享内存层 [yang2026beluga]）：

$$
\mathcal{L} = \{\text{HBM},\; \text{DRAM},\; \text{SSD},\; \text{RDMA Pool}\}
$$

节点或存储域 $n$ 上的每一层级 $\ell \in \mathcal{L}$ 具有物理容量 $C_{n,\ell}$、有效聚合读写带宽 $B_{n,\ell}^{\text{eff}}$（计入分页小块碎片与协议开销后的实测持续吞吐）以及固定元数据检索与建链延迟 $t_{\ell}^{\text{lat}}$。

对于层数为 $L$、隐藏维度为 $d_{\text{model}}$、KV 头数为 $n_{\text{kv}}$、单头维度为 $d_h$、基础数据精度单元素字节数为 $b_{\text{elem}}$（BF16/FP16 取 $2\text{ B}$）、单令牌激活参数量为 $N_{\text{active}}$（稠密模型 $N_{\text{active}} = N$，稀疏 MoE 仅计激活专家参数）的 LLM，其单令牌未压缩 KV 体积为：

$$
S_{\text{KV}} = 2 L \cdot n_{\text{kv}} \cdot d_h \cdot b_{\text{elem}}
$$

若对该前缀施加压缩策略 $\kappa \in \mathcal{K}$，取得有效压缩比 $\rho(\kappa) \ge 1$（无损取 $\rho = 1$）并引入附加解压或局部重算开销 $t_{\text{dec}}(\kappa, T)$，则当长度为 $T$ 的命中前缀驻留于层级 $\ell$ 且该请求在时刻 $t$ 实际获得的分配带宽为 $b_{r,\ell}(t)$（在无带宽隔离的竞争共享下近似退化为 $B_{n,\ell}^{\text{eff}} / c_{n,\ell}(t)$，其中 $c_{n,\ell}(t) \ge 1$ 为瞬时并发争用租户/流数量）时，分层加载耗时为：

$$
t_{\text{load}}(T, \ell, \kappa, t) = t_{\ell}^{\text{lat}} + \frac{T \cdot S_{\text{KV}}}{\rho(\kappa) \cdot b_{r,\ell}(t)} + t_{\text{dec}}(\kappa, T)
$$

与之对照，在有效算力吞吐为 $F_{\text{eff}}$ 的 GPU 上直接重新执行 Prefill 计算的耗时近似为：

$$
t_{\text{recomp}}(T) \approx \frac{T \cdot \big(2 N_{\text{active}} + 2 L d_{\text{model}} T\big)}{F_{\text{eff}}}
$$

由此得到**多租户争用条件下的分级传输-重算交叉条件（Recompute-vs-Transfer Crossover Condition）**：仅当

$$
t_{\text{load}}(T, \ell, \kappa, t) \lt t_{\text{recomp}}(T) \iff b_{r,\ell}(t) \gt B_{\min}(T, \ell, \kappa) \triangleq \frac{T \cdot S_{\text{KV}}}{\rho(\kappa) \cdot \big(t_{\text{recomp}}(T) - t_{\ell}^{\text{lat}} - t_{\text{dec}}(\kappa, T)\big)}
$$

成立时，从层级 $\ell$ 加载历史 KV 缓存才在 TTFT 延迟上严格优于本地重算。该不等式揭示了多租户分级存储的核心拐点：当多租户并发争用因子 $c_{n,\ell}(t)$ 攀升（例如 $8\text{–}16$ 个并发租户同时触发冷加载并叠加小块随机 I/O），或采用稀疏 MoE 架构导致 $N_{\text{active}}$ 缩小、$t_{\text{recomp}}(T)$ 缩短时（详见本文 [第 3.3 节带宽-重算定量数值表](#five-tensions)），单流实得带宽 $b_{r,\ell}(t)$ 极易跌破 $B_{\min}$，使盲目卸载反转为延迟负优化。

### 1.5 控制面与数据面联合决策变量

在离散调度时间步 $t \in \mathcal{T}$ 上，多租户 KV 缓存管理系统需联合决定五组耦合决策变量 $\mathbf{D}(t) = (\mathbf{x}, \mathbf{Q}, \mathbf{a}, \mathbf{y}, \mathbf{b}, \boldsymbol{\pi}, \boldsymbol{\kappa})$：

1. **集群路由与阶段分配（Cluster Routing）**：
   - 统一混部模式：$x_{r,n}(t) \in \{0, 1\}$，$\sum_{n \in \mathcal{N}} x_{r,n}(t) = 1$（若允许跨实例微请求切分 [ruan2026libra]，扩展为分段映射）。
   - PD 分离模式：Prefill 与 Decode 实例路由 $(x_{r,n_p}^{(P)}, x_{r,n_d}^{(D)})$，以及跨节点存储加载路径选择 $z_{r,\text{path}} \in \{\text{Storage}\to P,\; \text{Storage}\to D\to P,\; \text{Recompute}\}$。
2. **每租户分级配额、准入与驱逐（Per-Tenant Quota, Admission & Eviction）**：
   - 弹性容量配额 $Q_{u,n,\ell}(t) \in [Q_{u,n,\ell}^{\min}, Q_{u,n,\ell}^{\max}]$，支持工作守恒弹性借用与突发超额回收；
   - 请求准入与显存压力处置 $a_r(t) \in \{\text{admit},\; \text{defer},\; \text{preempt-swap},\; \text{preempt-recomp},\; \text{relegate}\}$；
   - 缓存块驻留/驱逐与 Agent 暂停钉住期限 $e_b(t) \in \{0, 1\}$、$\tau_b^{\text{TTL}} \ge 0$。
3. **分级放置、预取与 I/O 带宽份额（Tier Placement, Prefetching & Bandwidth Allocation）**：
   - 块级多级驻留状态 $y_{b,n,\ell}(t) \in \{0, 1\}$ 与异步迁移/写通触发 $p_{b,\ell_1 \to \ell_2}(t) \in \{0, 1\}$；
   - 每租户在各互联/存储链路上的带宽配额 $b_{u,n,\ell}(t) \ge 0$。
4. **前缀共享域映射与安全保护策略（Prefix-Sharing Domain & Security Isolation）**：
   - 缓存块信任域映射 $\pi(b) \in \{\text{Global-RO}\} \cup \{\text{Domain}(d)\}_{d=1}^D \cup \{\text{Private}(u)\}_{u \in \mathcal{U}}$；
   - 持久化/传输态保护策略 $\phi_b \in \{\text{plaintext},\; \text{matrix-obfuscate},\; \text{user-key-encode}\}$ 及时间侧信道抑制参数 $\psi_u(t)$（如探测限速、选择性隔离触发或量化延迟分桶）。
5. **异构每租户压缩预算（Heterogeneous Compression Budget）**：
   - 为租户 $u$ 的前缀/上下文块 $b$ 选择压缩配置 $\kappa_{u,b} \in \mathcal{K}$（包含无损格式、KV 量化位宽、按层异构 token 稀疏保留率及压缩域计算模式）。

### 1.6 多目标优化与显式帕累托权衡结构

多租户 KV 缓存优化不存在单一标量目标可无损消除所有系统张力，其本质是在硬资源与延迟耦合约束下求解三目标帕累托前沿：

* **目标一：加权有效吞吐与 SLO 达成最大化（Goodput & Weighted SLO Attainment）**

  $$
  \max_{\mathbf{D}} \; J_{\text{perf}}(\mathbf{D}) = \frac{1}{|\mathcal{T}|} \sum_{u \in \mathcal{U}} w_u \sum_{r \in \mathcal{R}_u} \mathbb{I}\Big(\text{TTFT}_r \le \theta_u^{\text{TTFT}} \;\land\; \text{ITL}_{r,q_u} \le \theta_u^{\text{ITL}} \;\land\; \Delta\text{Acc}(r, \kappa_r) \le \epsilon_u^{\text{acc}}\Big)
  $$

* **目标二：加权公平性与合规租户尾延迟隔离（Weighted Fairness & Tail-Latency Isolation）**
  记合规租户 $u \in \mathcal{U}_{\text{wb}}$ 在共享集群中的端到端/令牌减速比为 $S_u = L_u^{\text{shared}} / L_u^{\text{solo}}$，噪声邻居尾延迟退化比为 $\rho_{\text{NN}}^{(u)} = L_{q_u}^{(u,\text{co})} / L_{q_u}^{(u,\text{solo})}$，优化最坏加权不公平度并约束合规租户尾延迟膨胀上界：

  $$
  \min_{\mathbf{D}} \; J_{\text{fair}}(\mathbf{D}) = \max_{u \in \mathcal{U}_{\text{wb}}} \left(\frac{S_u}{w_u}\right) - \min_{v \in \mathcal{U}_{\text{wb}}} \left(\frac{S_v}{w_v}\right), \qquad \text{s.t.}\quad \rho_{\text{NN}}^{(u)} \le 1 + \delta_u,\; \forall u \in \mathcal{U}_{\text{wb}}
  $$

* **目标三：跨租户信息泄露与缓存完整性风险有界化（Security Leakage & Integrity Bound）**
  对任意互不信任租户对 $(u, v)$（$\sigma_u \neq \text{Public-RO}$），约束攻击者 $v$ 通过观测响应时序与调度顺序 $\mathcal{O}_v(\text{TTFT}, \text{order})$ 获取 $u$ 私有前缀 $P_u^{\text{priv}}$ 的互信息或统计区分优势，并限制跨租户共享块的写入来源：

  $$
  I\big(P_u^{\text{priv}};\; \mathcal{O}_v(\text{TTFT}, \text{order})\big) \le \varepsilon_{\text{leak}}(\sigma_u), \qquad \text{WriteSource}\big(b \in \text{Global-RO}\big) \subseteq \text{Trusted-Offline-Pipeline}
  $$

* **核心系统物理与耦合约束**：
  1. **分级容量与保底预留可行性**：

     $$
     \sum_{b \in \mathcal{B}_{n,\ell}(t)} \frac{B_{\text{tok}} \cdot S_{\text{KV}}}{\rho(\kappa_b)} \cdot y_{b,n,\ell}(t) \le C_{n,\ell}, \qquad \sum_{u \in \mathcal{U}} Q_{u,n,\ell}^{\min} \le C_{n,\ell}, \quad \forall n, \ell, t
     $$

  2. **多级互联与网络带宽守恒**：

     $$
     \sum_{u \in \mathcal{U}} b_{u,n,\ell}(t) \le B_{n,\ell}^{\text{eff}}, \quad \forall n, \ell, t
     $$

  3. **连续批处理屋顶线迭代时间耦合**（反映算力与 HBM 访存共批干扰，呼应 LLMVisor [jin2026llmvisor] 归因范式）：

     $$
     T_{\text{iter}}\big(\mathcal{B}_n(t)\big) = \max\!\left(\frac{\text{FLOPs}\big(\mathcal{B}_n(t)\big)}{F_{\text{eff}}},\;\; \frac{\text{Bytes}_{\text{weight}} + \text{Bytes}_{\text{KV}}\big(\mathcal{B}_n(t), \boldsymbol{\kappa}\big)}{B_{n,\text{HBM}}^{\text{eff}}}\right)
     $$

  4. **每租户精度契约约束**：

     $$
     \Delta\text{Acc}(u, \kappa_{u,b}) \le \epsilon_u^{\text{acc}}, \quad \forall u \in \mathcal{U},\; b \in \mathcal{B}_u
     $$

**三组不可回避的帕累托权衡面**：
1. **有效吞吐（$J_{\text{perf}}$）vs. 公平性与尾延迟隔离（$J_{\text{fair}}, \delta_u$）**：收紧合规租户尾延迟上界 $\delta_u$ 或强制预留保底配额 $Q_{u,\text{HBM}}^{\min}$，会约束批处理打包自由度与统计复用率，通常需以一定比例的峰值原始吞吐折让换取尾部 SLO 可预测性。
2. **前缀复用命中率 vs. 侧信道泄露上界（$\varepsilon_{\text{leak}}$）**：将共享域细化至严格单租户 $\text{Private}(u)$ 可令 $\varepsilon_{\text{leak}} \to 0$，但会牺牲公共系统提示与通用知识库的跨租户内存与计算复用；放宽至选择性共享或分桶填充则在复用收益与残余泄露/延迟膨胀之间形成连续折中。
3. **有效分级容量 vs. 带宽争用与生成质量（$\epsilon_u^{\text{acc}}$）**：加大慢层卸载与有损压缩可显著扩展并发上下文容量，但在多租户带宽饱和时触发 $b_{r,\ell} \lt B_{\min}$ 延迟反转，且过度压缩会触碰高精度敏感租户的 $\epsilon_u^{\text{acc}}$ 红线。

---

## 2. 四支柱研究分类体系（60 篇核验文献） {#four-pillar-taxonomy}

> **交互演示直达**：[P05 文献全景与分类图](/slides/multi-tenant-kvcache/#s5) · [P06 支柱一](/slides/multi-tenant-kvcache/#s6) · [P07 支柱二](/slides/multi-tenant-kvcache/#s7) · [P08 支柱三](/slides/multi-tenant-kvcache/#s8) · [P09 支柱四](/slides/multi-tenant-kvcache/#s9)

为建立清晰可复用的领域知识结构，本文将全部 60 篇核验文献统一归入四大支柱方向，覆盖从微秒级批内争用归因到跨机架存储池与密码学级机密推理的全栈研究谱系。

![多租户 KV 缓存研究分类与核心权衡谱系](/img/mt-kvcache-taxonomy.svg)

---

### 2.1 支柱一：调度、公平性与 SLO 性能隔离（19 篇） {#pillar-1}

该支柱关注在共享 GPU 算力与 HBM 显存池之上，如何通过调度、准入、抢占与微秒级资源归因抑制租户间的计算与显存干扰，细分为四个子方向。

#### （1）多租户公平调度与缓存/延迟公平性（6 篇）
2024–2026 年间，多租户公平性定义经历了从“长期吞吐均衡”向“多维缓存成本公平”“瞬时逐 token 延迟边界”与“跨层 Agent 端到端公平”的演进：
- **Token 级加权吞吐公平**：VTC `[sheng2024vtc]` 指出静态 RPM/TPM 限流在空闲算力下非工作守恒，提出结合 Prefill/Decode 成本权重的 Virtual Token Counter 连续批处理调度器，为持续积压租户证明了紧致的 $2\times$ 服务差上界。面向企业多应用 Copilot 流量异构与突发滥用，FairServe `[khan2024fairserve]`（arXiv preprint）将应用特征感知节流与加权服务计数器结合。
- **显存中心与缓存诱导不公平**：Justitia `[yang2025justitia]`（arXiv preprint）针对包含并行分支的 LLM Agent 构建显存中心资源成本模型，并提出“选择性倾斜（selective pampering）”虚拟时间排队以缩短完成时间同时保持最坏情况延迟边界。FairCache `[bai2026faircache]` 进一步揭示前缀缓存复用引入的两类结构性不公平——高命中租户因表观计算量低被算力调度器偏袒，以及首访租户独担 Prefill 成本而后续租户“搭便车（free-riding）”——据此提出融合算力、KV 显存与 I/O 的多维代价调度、共享前缀成本再分配及 Max-Min 公平冷块回收。
- **瞬时延迟隔离与跨层 Agent 公平**：FairInference `[bali2026fairinference]`（arXiv preprint）指出长期吞吐公平无法阻止邻居突发推高瞬时延迟，定义 $\delta$-token 延迟公平性（合规租户在共置下生成单 token 不超过独占耗时 $d+\delta$），通过逐 token 截止期调度同时约束算力排队与共享 KV 争用开销。Duru `[lee2026duru]`（arXiv preprint）面向多步 Agent 提出相对独占耗时的归一化减速比（normalized slowdown），利用跨路由、批调度与硬件层的实时减速信号联动控制路由、防饥饿准入与扩缩容（将 P99 归一化减速比几何平均降低 44.4%）。

#### （2）SLO/QoS 感知混部隔离（5 篇）
为打破将交互式与批处理负载物理切分在独立集群孤岛（silos）造成的资源浪费，相关研究致力于在共享实例上提供细粒度 QoS 隔离：
- **阶段内与多模型混部底座**：Sarathi-Serve `[agrawal2024sarathi]` 通过分块预填充（chunked-prefills）与无停顿混合批处理缓解长 Prefill 对并发 Decode 的阻塞，成为后续多数 SLO 调度器的基础机制。QLM `[patke2024qlm]` 在多模型异构集群中引入虚拟队列请求组、请求等待时间（RWT）估计器与随机规划，协同编排拉取、驱逐、负载均衡与模型切换（SLO 达成率提升 40%–90%）。
- **细粒度 QoS 与动态不均衡应对**：QoServe `[goel2026qoserve]`（预印本名 Niyama）依据截止期松弛度自适应调整分块大小，配合混合优先级与过载选择性降级（selective relegation），在保障多级 QoS 前提下将服务容量提升 32%。Libra `[ruan2026libra]` 针对动态偏斜的输入输出长度分布，提出任意 token 边界微请求切分抽象（FPS）与跨实例分块 KV 传输，将有效吞吐提升最高 $1.91\times$。JITServe `[zhang2026jitserve]` 应对流式聊天、工具调用与 Agent 混部下先验长度不精确的挑战，采用渐进精化估计与分组裕度算法分配“恰好满足 SLO”的服务带宽，将有效吞吐提升 $1.4\times$–$6.3\times$。

#### （3）抢占、驱逐与 KV 生命周期管理（5 篇）
当并发 KV 显存逼近 HBM 上限或需要优先级抢占时，系统在“重算、换出、混合压缩与有限期钉住”之间形成了多元设计：
- PagedAttention / vLLM `[kwon2023pagedattention]` 以虚拟内存分页和写时复制消除连续分配碎片，提供请求级重算与主机换出两条抢占路径，但其原生全局块池与 FCFS 抢占缺乏租户隔离。
- FastServe `[wu2026fastserve]` 在逐 token 迭代粒度引入 Skip-Join 多级反馈队列（MLFQ）缓解长请求队头阻塞，并辅以主动异步 KV 卸载与预取。
- TokenFlow `[chen2026tokenflow]` 利用流式阅读速率低于 GPU 最大解码速率的特征，基于客户端缓冲余量实施安全抢占，并通过后台写通（write-through）与计算-I/O 重叠将突发期 P99 TTFT 降低最高 80.2%。
- Continuum `[li2025continuum]`（arXiv preprint）针对多轮 Agent 工具调用暂停期立即驱逐 KV 引发重复 Prefill 的问题，引入代价感知的 KV Cache 生存时间（TTL）选择性显存钉住机制，在真实 Agent 负载上缩短平均作业完成时间超 $8\times$。
- Apt-Serve `[gao2025aptserve]` 将传统 KV 缓存与更紧凑的可复用输入隐藏状态缓存（hidden cache）组合为混合缓存，以可控轻量投影重算换取更大并发批容量，配合自适应批组成算法将有效吞吐提升最高 $8.8\times$。

#### （4）多租户 KV 争用建模与微秒级实时归因（3 篇）
实现闭环隔离的前提是对共批内 KV 访存与计算干扰进行精准建模与实时计量：
- AlignedServe `[bai2026alignedserve]` 揭示同一 Decode 迭代中变长 KV 缓存导致的落后者气泡，利用大主机内存池维持候补窗口实现前缀长度对齐批处理，并借助跨卡预取隐藏传输开销（解码吞吐最高提 $1.98\times$）。
- OmniServe `[mo2026omniserve]` 针对延迟敏感（LS）与尽力而为（BE）混部场景，提出 CPU-GPU Attention Piggybacking：将 BE 的访存受限型注意力计算与 KV 卸载至 CPU 异步执行，而在 GPU 上将 BE 的稠密层与 LS 合并批处理（LS SLO 达成率提升最高 $1.48\times$，BE 吞吐提升最高 $9.85\times$）。
- LLMVisor `[jin2026llmvisor]`（arXiv preprint）构建屋顶线引导的分段线性微秒级归因模型，将混合批次延迟按 FLOPs 与 KV/权重访存流量分解为可加性的逐请求份额，相比 token 计数基线将 Prefill 与 Decode P99 归因相对误差分别降低最高 $3.3\times$ 与 $4.4\times$。

| 代表工作 | 出处与状态 | 子方向 | 核心机制 | 主要权衡与适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| VTC `[sheng2024vtc]` | OSDI 2024 | 公平调度 | 虚拟 token 计数器加权公平 | 标量计费未建模 KV 显存、前缀分摊与瞬时尾延迟 |
| FairServe `[khan2024fairserve]` | arXiv preprint (2024) | 公平调度 | 应用特征节流 + 加权服务计数 | 依赖历史应用画像阈值，缺确定性单 token 延迟界 |
| Justitia `[yang2025justitia]` | arXiv preprint (2025) | 公平调度 | 显存中心成本 + 选择性倾斜排队 | 依赖并行 Agent 成本预测精度，存在效率-公平折中 |
| FairCache `[bai2026faircache]` | IEEE TPDS 2026 | 公平调度 | 算力/显存/I/O 多维代价 + 前缀分摊 | 以允许跨租户前缀共享为前提，未防侧信道泄露 |
| FairInference `[bali2026fairinference]` | arXiv preprint (2026) | 公平调度 | $\delta$-token 截止期调度计入 KV 争用 | 需明确合规租户包络，收紧 $\delta$ 在过载时压缩峰值吞吐 |
| Duru `[lee2026duru]` | arXiv preprint (2026) | 公平调度 | 跨层 Agent 归一化减速比闭环控制 | 依赖独占基线估算，偏向最慢 Agent 可能略降局部吞吐 |
| Sarathi-Serve `[agrawal2024sarathi]` | OSDI 2024 | SLO 隔离 | 分块 Prefill + 无停顿混合批处理 | 分块重复读前缀增加 HBM 带宽压力，不区分租户优先级 |
| QLM `[patke2024qlm]` | ACM SoCC 2024 | SLO 隔离 | 虚拟队列组 + RWT 估计 + 随机规划 | 依赖等待时间统计估计，分布漂移期高频切换易抖动 |
| QoServe `[goel2026qoserve]` | ASPLOS 2026 | SLO 隔离 | 松弛度动态分块 + 混合优先级 + 降级 | HBM 硬耗尽仍需换出/抢占，低优租户需接受过载降级 |
| Libra `[ruan2026libra]` | NSDI 2026 | SLO 隔离 | 微请求灵活切分（FPS）+ 分块 KV 传输 | 依赖高速跨卡互连，超短请求同步开销高且缺公平界 |
| JITServe `[zhang2026jitserve]` | NSDI 2026 | SLO 隔离 | 非精确长度渐进精化 + 分组裕度分配 | 初始估计失真时具保守预留代价，未约束前缀与配额 |
| PagedAttention `[kwon2023pagedattention]` | SOSP 2023 | 抢占驱逐 | 分页 KV 块 + CoW + 重算/换出抢占 | 全局共享块池与被动 FCFS 驱逐缺乏租户硬配额隔离 |
| Apt-Serve `[gao2025aptserve]` | PACMMOD 2025 (SIGMOD) | 抢占驱逐 | KV + 紧凑隐藏状态混合缓存与自适应批 | 以轻量投影重算换并发容量，算力瓶颈区收益收窄 |
| Continuum `[li2025continuum]` | arXiv preprint (2025) | 抢占驱逐 | 多轮 Agent 暂停期 KV TTL 选择性钉住 | 显存钉住与新租户并发冲突，多租户需配额上限防锁死 |
| FastServe `[wu2026fastserve]` | NSDI 2026 | 抢占驱逐 | 逐 token 迭代 Skip-Join MLFQ + 主动换出 | 偏好短作业抬高长序列抢占频次，消耗 PCIe 且无公平界 |
| TokenFlow `[chen2026tokenflow]` | EuroSys 2026 | 抢占驱逐 | 客户端缓冲余量感知抢占 + 后台写通 | 强依赖流式阅读慢于 GPU 解码前提，非流式 API 收益弱 |
| AlignedServe `[bai2026alignedserve]` | PACMMOD 2026 (SIGMOD) | 争用建模 | 前缀长度对齐批处理 + GPU 跨卡预取 | 低到达率下凑批增加等待延迟，依赖多卡 PCIe 通道余量 |
| OmniServe `[mo2026omniserve]` | PACMMOD 2026 (SIGMOD) | 争用建模 | CPU-GPU Attention Piggybacking 混部 | 依赖宿主机多核 CPU 内存带宽，超长 BE 仍可能触发同步停顿 |
| LLMVisor `[jin2026llmvisor]` | arXiv preprint (2026) | 争用建模 | 屋顶线分段线性微秒级实时延迟归因 | 需按模型与 TP 配置标定，未覆盖网络/分层换出/锁竞争 |

---

### 2.2 支柱二：分级卸载、分布式 KV 池与在线迁移（15 篇） {#pillar-2}

在多租户长上下文与多轮会话并发增长的背景下，单卡 HBM 容量远不足以承载全部活跃与温热 KV 状态。本支柱系统梳理单机多级存储、集群池化与跨节点状态迁移三个演进层面。

#### （1）单机多级卸载与新型高速互联（7 篇）
该子方向沿着“常规 I/O 重叠 $\rightarrow$ 消除细粒度布局与延迟命中 $\rightarrow$ 硬件一致性互联重构”三阶段演进：
- **I/O 流水线与选择性恢复**：CachedAttention `[gao2024cachedattention]` 建立 HBM–DRAM–SSD 三级分层架构，通过按层预取、异步写回与位置编码解耦支持截断复用。HCache `[gao2025hcache]` 改为持久化更紧凑的中间激活并在恢复时协同计算与 I/O，使存储体积下降 $1.92$–$2.40\times$（但在激进 GQA/MLA 模型下相对优势收窄）。IMPRESS `[chen2025impress]` 利用注意力头间重要 token 集合的相似性，仅从 NVMe SSD 选择性加载关键前缀 KV（TTFT 最高降 $2.8\times$），但属于有损加载，对精细全上下文检索存在精度边界。
- **布局解耦、延迟命中与双向感知**：Strata `[xie2026strata]` 指出 PagedAttention 细粒度分页导致主机/SSD 侧退化为低效小块散列 I/O，且多并发请求命中同一在途缺失上下文会引发级联“延迟命中（delay hits）”；其采用 GPU 辅助布局重排聚合大块传输，并设计缓存感知调度掩盖加载延迟（较 vLLM-LMCache 最高提 $5\times$ 吞吐）。Bidaw `[hu2026bidaw]` 进一步实现计算与存储双向感知：计算侧隔离不同存储层级命中的请求避免慢盘队头阻塞，存储侧依据已生成回复语义预测后续访问以优化主机内存驱逐（响应延迟最高降 $3.58\times$）。
- **新型互联零拷贝与 CXL 内存池**：DirectKV `[luo2026directkv]` 面向 GH200/GB200 的 NVLink-C2C 消除 GPU 中转缓冲，通过融合内核实现零拷贝直访 CPU 侧 KV（传输量降 50%、显存降 43%）。Beluga `[yang2026beluga]` 基于商用 CXL 交换机构建共享内存池，使 GPU/CPU 以原生 load/store 语义直访大容量池化内存，较 RDMA 方案显著压低 TTFT 并提升吞吐，但扩展半径受限于 CXL 机架域与硬件成本。

#### （2）分布式 KV 池与分离式存储 I/O（6 篇）
随着 P/D 分离架构普及，KV 缓存进一步脱离单机束缚成为集群级分布式数据对象：
- **中心化 KV 池与引擎解耦中间件**：Mooncake `[qin2025mooncake]` 以 KV 缓存为核心构建 P/D 分离集群，聚合闲置 CPU/DRAM/SSD/RDMA 构建分布式缓存池，辅以预测式早期拒绝稳住重载 SLO（有效容量提 59%–498%）。MemServe `[hu2024memserve]`（arXiv preprint）以弹性内存池 MemPool 统合请求内 P/D 传输与跨请求上下文缓存。LMCache `[liu2025lmcache]`（arXiv preprint）则定位为引擎解耦中间件，通过标准化 KV Connector 适配 vLLM 与 SGLang，在多轮问答与文档分析负载下大幅提升吞吐，同时避免与快速演进的引擎内核强耦合。
- **云生产流量实证与新网络/存算拓扑**：KVCache Cache in the Wild `[wang2025kvcachewild]` 首次对大型云厂商生产流量开展系统 KV 特征刻画，证实单轮请求间的共享模板与多轮对话同等重要且呈高度偏斜分布，据此提出负载感知驱逐策略。面向公有云成本结构，PolarKV `[zhang2026polarkv]` 采用“本地分层、全局服务”的分片配对共置架构（本地内存作带宽层、云盘作容量层），大幅削减跨节点跨层迁移网络流量。针对多轮 Agent 高命中率下 Prefill 存储网卡饱和而 Decode 存储网卡闲置的不对称瓶颈，DualPath `[wu2026dualpath]` 开辟 `Storage → Decode → RDMA → Prefill` 双路径收割闲置存储带宽，在生产级 Agent 负载下将在线 SLO 吞吐平均提升 $1.96\times$。

#### （3）跨节点在线热迁移与计算存储解耦（2 篇）
面对多租户负载倾斜与不可预测生成长度，静态放置或单机有状态卸载极易造成局部过载：
- Llumnix `[sun2024llumnix]` 类比 OS 上下文切换，通过增量流水线化的跨实例 KV 在线热迁移实现负载均衡、显存去碎片与优先级隔离（尾延迟降低一个数量级、成本最高省 36%），但超长上下文迁移受限于实例间网络带宽。
- SYMPHONY `[agarwal2026symphony]` 利用交互间隙或工具调用产生的预取提示（advisory hints）将跨节点 KV 迁移移出关键路径，化解本地主机卸载带来的有状态实例倾斜，并结合网络拓扑与优先级管理显存应对误预测开销（服务容量较 vLLM 提升 $4\times$）。

| 代表工作 | 出处与状态 | 子方向 | 存储介质 / 数据路径 | 主要权衡与适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| CachedAttention `[gao2024cachedattention]` | USENIX ATC 2024 | 分级卸载 | HBM + DRAM + SSD | 依赖队列可预测性掩盖慢层读延迟，缺租户配额隔离 |
| HCache `[gao2025hcache]` | EuroSys 2025 | 分级卸载 | HBM + DRAM/SSD（中间激活） | MHA 空间收益大；激进 GQA/MLA 优势减弱且耗额外矩阵乘算力 |
| IMPRESS `[chen2025impress]` | USENIX FAST 2025 | 分级卸载 | HBM + DRAM + NVMe SSD | 有损选择性加载，对精细全上下文精确检索存在精度边界 |
| Beluga `[yang2026beluga]` | SIGMOD 2026 | 分级卸载 | HBM + CXL Switch 共享池 | 受限于 CXL 硬件成本与机架域，多租户并发带宽隔离待完善 |
| Strata `[xie2026strata]` | USENIX OSDI 2026 | 分级卸载 | HBM + DRAM + SSD（SGLang） | 需 GPU 辅助重排与高并发流掩盖 I/O，短上下文增益有限 |
| DirectKV `[luo2026directkv]` | USENIX OSDI 2026 | 分级卸载 | HBM + NVLink-C2C CPU 内存 | 强依赖 GH200/GB200 高速一致性互联，常规 PCIe 难以直接迁移 |
| Bidaw `[hu2026bidaw]` | USENIX FAST 2026 | 分级卸载 | HBM + DRAM + NVMe SSD | 回复语义预测在发散对话中易波动，需防慢层请求饥饿 |
| Mooncake `[qin2025mooncake]` | USENIX FAST 2025 | 分布式池 | 集群 HBM + DRAM + SSD + RDMA | 强依赖 RDMA 与主机冗余；早期拒绝需与多租户公平准入耦合 |
| MemServe `[hu2024memserve]` | arXiv preprint (2024) | 分布式池 | 集群弹性 HBM/DRAM 池 | 全局前缀树大规模高频更新同步开销与跨租户边界未形式化 |
| KVCache in the Wild `[wang2025kvcachewild]` | USENIX ATC 2025 | 分布式池 | 云生产分布式 KV 缓存层 | 结论随业务与 Agent 比例漂移，未覆盖租户公平与侧信道隔离 |
| LMCache `[liu2025lmcache]` | arXiv preprint (2025) | 分布式池 | 跨引擎 GPU/CPU/SSD/网络中间件 | 解耦抽象存在序列化开销；上下文截断会显著折损前缀命中率 |
| DualPath `[wu2026dualpath]` | ACM SIGCOMM 2026 | 分布式池 | 存储网 + RDMA 计算网双路径 | 需独立存储网与无损 RDMA 及 Decode 闲置 NIC，低命中收益小 |
| PolarKV `[zhang2026polarkv]` | VLDB 2026 | 分布式池 | 云远端内存 + 云块存储本地分层 | 针对公有云成本模型定制，私有裸金属集群最优点会偏移 |
| Llumnix `[sun2024llumnix]` | USENIX OSDI 2024 | 在线迁移 | 多实例 HBM + 实例间高速网络 | 100K+ 超长上下文多轮增量迁移仍可能推高网络占用与抖动 |
| SYMPHONY `[agarwal2026symphony]` | USENIX NSDI 2026 | 在线迁移 | 计算-内存解耦集群 KV 层 | 收益依赖应用层预取提示准确度，高误报会浪费跨节点带宽 |

---

### 2.3 支柱三：广义前缀共享、集群路由与侧信道安全隔离（15 篇） {#pillar-3}

多租户 KV 复用在 2024–2026 年间呈现出鲜明的“双轨张力”：一方面，路由与存储研究不断拓宽复用边界（从单机严格前缀扩展至集群路由、非前缀 RAG、滑动 Agent 与跨微调变体）；另一方面，安全顶会连续暴露三类高危攻击面，迫使系统重新审视多租户共享的信任边界。

#### （1）前缀感知调度与集群级缓存路由（5 篇）
- SGLang / RadixAttention `[zheng2024sglang]` 以基数树自动组织和共享跨请求前缀 KV，配合 LRU 叶子驱逐与最长共享前缀优先调度，成为现代自动前缀缓存（APC）的基础范式。
- 在分布式多节点场景下，Preble `[srivatsa2025preble]` 通过 E2 两级调度器联合评估前缀复用节省的 Prefill 算力与节点计算负载，并在热点前缀过载时动态复制分流（平均延迟降 $1.5\times$–$14.5\times$）。
- HotPrefix `[li2025hotprefix]` 追踪前缀树访问热度，仅对高热度被驱逐块实施主机内存选择性准入并流水线提升回 GPU，抑制冷前缀换出抖动。
- CacheSched `[huang2026cachesched]` 面向 HBM+DRAM 分层前缀集群构建批执行与主机加载传输解析模型，实施异构感知路由并将加载准入隐藏于活跃批计算窗口内。
- Simple Is Better / LMetric `[zhang2026lmetric]` 证明直接以“需新计算的 Prefill token 数 $\times$ 当前批大小”作为乘法路由评分可自然消去线性加权的敏感超参数，并界定零新增热点等失效边界与回退机制（较 vLLM-v1 降低 TTFT 92%、TPOT 24%）。

#### （2）广义前缀、有状态会话与跨微调变体存储复用（4 篇）
为突破严格绝对前缀匹配的命中率天花板，存储与引擎协同研究拓展了四类复用形态：
- **多轮有状态会话**：Pensieve `[yu2025pensieve]` 跨 GPU/CPU 持久化多轮历史 KV，并推广 PagedAttention 内核使其支持多个新输入 token 直访非连续缓存页（较 vLLM/TRT-LLM 吞吐提 $1.14$–$3.0\times$）。
- **RAG 位置无关复用（PIC）**：CacheBlend `[yao2025cacheblend]` 允许拼接任意位置的预计算文档块 KV，仅对少量交叉注意力偏差显著的 token 执行局部重算并与慢层读取流水线重叠（TTFT 降 $2.2$–$3.3\times$）。
- **Agent 相对位置复用（RPDC）**：CacheSlide `[liu2026cacheslide]` 刻画 Agent 提示词中复用模块相对顺序稳定但绝对位置滑动的特征，通过分块上下文位置编码与加权修正注意力兼顾命中率与低修正开销（延迟降 $3.11$–$4.3\times$）。
- **跨微调变体复用**：DroidSpeak `[liu2026droidspeak]` 面向托管同基座多微调变体的多租户平台，发现仅按层选择性重算少数敏感层即可跨变体共享其余层 KV，使吞吐最高提升 $4\times$。

#### （3）跨租户安全威胁与防御隔离谱系（6 篇）
上述跨请求与跨块共享在互不信任的多租户环境中打开了四类攻击面，推动了针对性防御体系的形成：
- **时间与调度顺序侧信道攻击**：PROMPTPEEK `[wu2025promptpeek]` 首次系统证明，攻击者可在 vLLM/SGLang 等共享前缀引擎上迭代提交探测前缀，通过观测 TTFT 显著缩短或批调度顺序变化逐 token 还原其他租户的私有系统提示词或敏感输入。
- **缓存数据本体反演、碰撞与语义注入**：Shadow in the Cache `[luo2026kvcloak]` 揭示持久化于 DRAM/SSD/远程池中的明文 KV 张量可直接遭受反演、碰撞与语义注入攻击，并提出轻量可逆矩阵混淆配合算子融合的防御机制 KV-Cloak，将重建质量降至随机噪声水平。
- **位置无关复用的静默投毒劫持**：HijackKV `[zhang2026hijackkv]` 针对 CacheBlend 等 PIC 架构揭示了高危完整性攻击——恶意租户通过优化恶意前缀使紧随其后的良性公共文本块 KV 隐式编码攻击意图，受害者复用该良性块时即便输入无任何恶意文本仍以 94% 平均单次成功率被静默劫持。
- **不可信云机密推理**：SCX `[yuan2025scx]` 提出基于用户私钥的无状态 KV 编码框架，在不依赖高开销 FHE/MPC 或显存受限 TEE 的条件下，使云端无法还原输入或独立解码，但因绑定用户密钥天然排斥跨租户明文共享。
- **效率与安全折中的选择性隔离**：为避免“全量按用户隔离”导致缓存命中崩塌，CacheSolidarity `[pennas2026cachesolidarity]` 通过持续监控跨用户块复用行为识别异常探测并动态触发选择性隔离（较全隔离保留高出 70% 复用率、降 30% 延迟）；SafeKV `[chu2025safekv]`（arXiv preprint）则结合三级异步敏感度检测、路径压缩敏感度感知 Radix Tree 与复用多样性比率（RDR）运行时护栏实现细粒度共享（较全隔离降 40.58% TTFT 开销并提 $2.66\times$ 吞吐）。

| 代表工作 | 出处与状态 | 子方向 | 核心机制 | 主要权衡与适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| SGLang `[zheng2024sglang]` | NeurIPS 2024 | 前缀路由 | RadixAttention 基数树 + 最长前缀优先 | 易致低命中租户饥饿与跨租户 LRU 干扰，共享树有侧信道风险 |
| Preble `[srivatsa2025preble]` | ICLR 2025 | 前缀路由 | E2 两级集群调度 + 热点前缀动态复制 | 集群前缀状态同步具开销，热点多副本复制成倍消耗总显存 |
| HotPrefix `[li2025hotprefix]` | PACMMOD 2025 (SIGMOD) | 前缀路由 | 前缀动态热度追踪 + CPU 选择性准入 | 热度统计对突发性冷启动存在滞后，无配额时热租户挤占冷优租户 |
| CacheSched `[huang2026cachesched]` | ACM SIGOPS ATC 2026 | 前缀路由 | 分层批计算与主机加载解析模型路由 | 依赖稳定 PCIe 标定，并发主存争用会削弱计算-I/O 隐藏效果 |
| LMetric `[zhang2026lmetric]` | OSDI 2026 | 前缀路由 | 免调参乘法路由评分与失效回退检测 | 假设实例同构，多级存储加载异构或零新增热点需依赖回退策略 |
| Pensieve `[yu2025pensieve]` | EuroSys 2025 | 广义复用 | 多轮 GPU/CPU 有状态缓存 + 推广分页算子 | 限单机 GPU+CPU 范围，未覆盖 SSD/分布式池与租户配额保护 |
| CacheBlend `[yao2025cacheblend]` | EuroSys 2025 | 广义复用 | RAG 非前缀块局部重算融合 + I/O 重叠 | 重算比例依赖语义耦合度；跨租户共享 PIC 块存在 HijackKV 风险 |
| CacheSlide `[liu2026cacheslide]` | USENIX FAST 2026 | 广义复用 | Agent 相对位置编码（RPDC）+ 加权修正 | 依赖复用段相对有序，完全无序退化为 PIC 且同样需防上下文污染 |
| DroidSpeak `[liu2026droidspeak]` | USENIX NSDI 2026 | 广义复用 | 同基座微调变体按层选择性重算共享 | 仅限同架构且权重偏移有限的变体，跨租户共享需结合权限隔离 |
| PROMPTPEEK `[wu2025promptpeek]` | NDSS 2025 | 安全隔离 | 跨租户前缀命中时间与顺序侧信道攻击 | 受提示熵、分页块粒度与并发噪声制约，界定无隔离共享安全底线 |
| SCX `[yuan2025scx]` | ACM SIGCOMM 2025 | 安全隔离 | 用户私钥无状态 KV 编码防云端窃取 | 天然排斥跨租户明文共享并引入端-云编码开销，适高敏感场景 |
| KV-Cloak `[luo2026kvcloak]` | NDSS 2026 | 安全隔离 | KV 反演/碰撞/注入剖析 + 可逆矩阵混淆 | 保护数据本体而非消除时间侧信道，与有损量化协同尚待完善 |
| HijackKV `[zhang2026hijackkv]` | USENIX Security 2026 | 安全隔离 | 优化恶意前缀投毒 PIC 良性文本块 KV | 前提是跨租户共享未经前序验证的 PIC 块，凸显复用与完整性矛盾 |
| CacheSolidarity `[pennas2026cachesolidarity]` | ACM/IFIP Middleware 2026 | 安全隔离 | 复用行为监控驱动的动态选择性隔离 | 实用折中而非密码学零泄露证明，极低频慢速探测存在阈值权衡 |
| SafeKV `[chu2025safekv]` | arXiv preprint (2025) | 安全隔离 | 三级异步敏感度检测 + 敏感度树 + RDR | 安全依赖分类器召回率，异步滞后窗口需依靠 RDR 护栏兜底 |

---

### 2.4 支柱四：异构压缩、量化与 Multi-LoRA / 多模型显存共管（11 篇） {#pillar-4}

当单机与集群显存容量及跨节点带宽成为硬约束时，两条正交路径负责进一步拓展有效容量：一是针对不同层级、网络带宽与租户敏感度对 KV 张量进行异构压缩与联合驱逐；二是将多租户定制 LoRA 适配器或长尾独立 LLM 权重与 KV 缓存纳入统一弹性显存管理。

#### （1）异构 KV 压缩、量化与联合驱逐（5 篇）
- **网络带宽自适应流式编码**：CacheGen `[liu2024cachegen]` 利用相邻 token 与层级局部性执行差分量化与算术编码（压缩比 $3.5$–$4.3\times$），按实时网络带宽自适应调节压缩等级或在低带宽下回退重算；但在 400G+ RDMA/NVLink 环境下编解码算力开销会侵蚀部分传输收益。
- **跨层空间-时间异构驱逐**：CAKE `[qin2025cake]` 证实不同 Transformer 层在注意力空间熵与时间方差上差异显著，通过级联非均匀预算分配在仅保留 3.2% KV 时仍维持长文评测质量并实现超 $10\times$ 128K 解码加速，但尚未原生整合多租户 SLA 权重。
- **消除反量化瓶颈的同态计算**：HACK `[zhang2025hack]` 针对 P/D 分离中 Decode 端反复反量化抵消传输加速的痛点，直接在量化压缩域执行近似矩阵乘（JCT 较 P/D 基线最高降 70.9%），但依赖定制内核且需为高精度敏感租户保留无损回退。
- **多级存储敏感度感知与三维 Pareto 在线控制**：EVICPRESS `[feng2025evicpress]`（arXiv preprint）跨 HBM/DRAM/SSD 联合优化有损压缩与驱逐，对误差敏感上下文保守压缩、对容忍度高者激进压缩以保快层命中（同等质量下 TTFT 最高提 $2.19\times$）。KVServe `[liu2026kvserve]` 面向分离式集群构建模块化压缩策略空间，通过贝叶斯离线蒸馏三维（延迟-带宽-质量）Pareto 候选集，并结合解析模型与在线多臂老虎机（bandit）按负载与带宽动态切换压缩策略（P/D 分离 JCT 最高提 $9.13\times$）。

#### （2）Multi-LoRA 与多模型共享集群的联合显存管理（6 篇）
在承载数千定制适配器或大量长尾独立 LLM 的多租户平台中，权重张量与 KV 缓存共同争抢物理 HBM：
- **基座共享与统一分页**：Punica `[chen2024punica]` 通过 SGMV 定制 CUDA 算子实现单份基座并发批处理多个租户 LoRA，释放重复基座显存给 KV 缓存。S-LoRA（会议版题为 SLoRA）`[sheng2024slora]` 进一步提出 Unified Paging，将异构秩 LoRA 权重与变长 KV 缓存块纳入同一分页池管理以消除分区碎片，支持单机/多机并发服务数千适配器。
- **跨副本协同迁移与依赖感知缓存**：dLoRA `[wu2024dlora]` 在单副本内按偏斜度以信用值动态决定 LoRA 合并或解耦执行，并在多副本间执行请求（连同 KV 状态）与适配器的协同迁移（较 S-LoRA 降平均延迟 $1.8\times$）。ELORA `[shi2026elora]` 指出割裂管理适配器与 KV 缓存会因强使用依赖（缺其一即阻塞执行）导致次优驱逐，构建依赖感知统一缓存池与统一代价模型交换器显著压低平均 TTFT。
- **多模型时空复用与 GPU 显存气球**：MuxServe `[duan2024muxserve]` 按模型流行度共置多尺寸 LLM，通过统一 token 块配额共享 KV 显存并灵活复用 Prefill/Decode 算力（99% SLO 下处理请求量最高提 $2.9\times$）。Prism `[yu2026prism]` 基于生产集群中长尾模型呈现动态漂移“突发群组（bursty-group）”活跃的观测，通过开源气球驱动 `kvcached` 解耦推理引擎的虚拟与物理显存映射，在不侵入修改底层引擎的前提下跨模型动态回收与再分配 KV 显存，并已在万卡级集群验证。

| 代表工作 | 出处与状态 | 子方向 | 核心机制 | 主要权衡与适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| CacheGen `[liu2024cachegen]` | ACM SIGCOMM 2024 | 异构压缩 | 差分量化 + 算术编码 + 带宽自适应回退 | 超高带宽内网中编解码算力可能抵消传输节省，属有损压缩 |
| CAKE `[qin2025cake]` | ICLR 2025 | 异构压缩 | 空间熵与时间方差驱动跨层级联预算分配 | 聚焦单请求层间异构，缺多租户 SLA 权重与多级存储协同 |
| HACK `[zhang2025hack]` | ACM SIGCOMM 2025 | 异构压缩 | 压缩域同态近似矩阵乘消除反量化开销 | 依赖定制计算内核，高精度敏感租户需配备校验或无损回退 |
| EVICPRESS `[feng2025evicpress]` | arXiv preprint (2025) | 异构压缩 | 多级存储质量-延迟统一效用联合压缩驱逐 | 依赖周期性 profiling，以全局平均效用为目标缺每租户硬配额 |
| KVServe `[liu2026kvserve]` | ACM SIGCOMM 2026 | 异构压缩 | 贝叶斯 3D Pareto 蒸馏 + 在线 bandit 控压 | 负载阶跃突变具短暂探索收敛窗口，需按模型/硬件预标定 |
| Punica `[chen2024punica]` | MLSys 2024 | Multi-LoRA 共管 | SGMV 算子单基座多 LoRA 并发批处理 | 未将异构秩权重与变长 KV 统一分页，大规模并发仍有碎片 |
| SLoRA `[sheng2024slora]` | MLSys 2024 | Multi-LoRA 共管 | Unified Paging 共管 LoRA 与 KV 显存池 | 未显式建模同租户 LoRA 与 KV 强依赖，冷加载仍干扰同批解码 |
| dLoRA `[wu2024dlora]` | OSDI 2024 | Multi-LoRA 共管 | 信用值动态合并/解耦 + 请求(KV)-适配器协同迁移 | 合并/解耦具权重转换代价，短请求或低带宽下迁移难摊销 |
| MuxServe `[duan2024muxserve]` | ICML 2024 | Multi-LoRA 共管 | 流行度共置 + 统一 KV 块配额 + 时空复用 | 依赖平稳流行度画像，对快速漂移长尾突发群组弹性有限 |
| ELORA `[shi2026elora]` | HPCA 2026 | Multi-LoRA 共管 | 依赖感知统一缓存池 + 统一代价协同交换 | 依赖加载延迟与复用概率估算，极低时间局部性下预取易失效 |
| Prism `[yu2026prism]` | OSDI 2026 | Multi-LoRA 共管 | `kvcached` 虚拟-物理显存解耦与显存气球 | 依赖 CUDA 虚拟内存 API，多模型同步满载超物理上限需卸载兜底 |

---

## 3. 五大核心系统张力与带宽-重算定量分析 {#five-tensions}

> **交互演示直达**：[P04 带宽 vs 重算交互式仿真器](/slides/multi-tenant-kvcache/#s4) · [P08 安全隔离光谱](/slides/multi-tenant-kvcache/#s8)

跨四大支柱综合审视 2023–2026 年的演进规律，多租户 KV 缓存优化并非单目标性能竞赛，而是围绕五对不可回避的结构性张力寻找帕累托前沿。

### 3.1 张力一：缓存亲和性与集群负载均衡

前缀复用天然偏好粘性路由以最大化 L1 HBM 命中，但多租户流量存在强偏斜（热门系统提示词、高频公共工具模板或大流量租户集中到达），强亲和路由会迅速诱发局部副本计算拥塞与队列堆积。
- **机制权衡**：Preble `[srivatsa2025preble]` 通过动态复制热点前缀化解计算热点，但多副本冗余会成倍消耗集群总 HBM 容量，压缩长尾租户驻留空间；CacheSched `[huang2026cachesched]` 进一步将主机 DRAM 加载时间纳入异构路由模型，但在多租户并发争用主机总线时解析估计会偏离；LMetric `[zhang2026lmetric]` 用免调参乘积 $\text{NewPrefillTokens} \times \text{BatchSize}$ 显著降低了超参数脆弱性，但在面对差异化租户 SLO 权重、多级存储加载延迟异构或“零新增 Prefill 超级热点”时，仍需叠加显式公平与回退约束。

### 3.2 张力二：多租户公平性与吞吐 / 前缀命中率

吞吐最大化调度器偏好“凑大批、优先长共享前缀（SGLang `[zheng2024sglang]`）、对齐相近 KV 长度（AlignedServe `[bai2026alignedserve]`）或抢占长序列服务短作业（FastServe `[wu2026fastserve]`）”，但这些策略系统性地惩罚低命中率、冷启动或长上下文租户。
- **公平性演化与代价**：学术界正沿三个维度收紧公平边界——资源维度从标量 token（VTC `[sheng2024vtc]`）扩展至显存中心（Justitia `[yang2025justitia]`）及“计算 + 显存 + I/O + 前缀分摊”（FairCache `[bai2026faircache]`）；时间尺度从长期吞吐均等收紧至逐 token 瞬时延迟上界 $\delta$（FairInference `[bali2026fairinference]`）；语义粒度从单请求上移至多轮跨层 Agent 归一化减速比（Duru `[lee2026duru]`）。实证普遍显示，更强的瞬时延迟与尾部公平约束会限制批处理与前缀聚合自由度，在高度偏斜的混部场景中通常需要以约 5%–15% 的峰值聚合吞吐折让换取尾部不公平度与 SLO 违约率的显著下降。

### 3.3 张力三：分级存储加载带宽与本地重算盈亏平衡（定量分析）

分层卸载与分布式 KV 池最基础的一阶定量边界在于：**从存储/网络层级 $m$ 加载已缓存的 $T$ 个 token 的 KV 状态，何时真正快于在 GPU 上重新执行 Prefill？**

#### （1）一阶解析模型与并发争用放大效应
设模型包含 $L$ 层、隐藏维度 $d_{\text{model}}$、KV 头数 $n_{\text{kv}}$、单头维度 $d_h$、单元素字节数 $b_{\text{elem}}$（BF16/FP16 取 $2\text{ B}$）、单 token 激活参数量为 $N_{\text{active}}$，集群/单卡持续有效算力为 $F_{\text{eff}}$，层级 $m$ 聚合有效读带宽为 $B_{\text{eff},m}$、固定首包延迟为 $t_{\text{lat},m}$，多租户并发争用因子为 $C$（单流有效份额近似 $B_{\text{eff},m}/C$）：

$$
S_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot b_{\text{elem}}, \qquad t_{\text{recompute}}(T) \approx \frac{T \cdot (2 N_{\text{active}} + 2 L d_{\text{model}} T)}{F_{\text{eff}}}, \qquad t_{\text{load}}(T) = t_{\text{lat},m} + \frac{C \cdot T \cdot S_{\text{KV}}}{B_{\text{eff},m}}
$$

忽略长上下文下的固定首包延迟，单流加载优于重算所需的最低有效带宽阈值（Breakeven Bandwidth）为：

$$
B_{\min}(T) = \frac{S_{\text{KV}} \cdot F_{\text{eff}}}{2 N_{\text{active}} + 2 L d_{\text{model}} T}
$$

在 $C$ 个租户并发触发冷加载争用同一链路时，集群侧不发生带宽退化（即加载反慢于重算）所需的聚合有效带宽门槛线性放大为 $C \cdot B_{\min}(T)$。

#### （2）典型模型架构数值交叉点与硬件层级对照
以 NVIDIA H100 SXM5（单卡持续有效算力取 $F_{\text{eff}}=500\text{ TFLOP/s}$，TP=4 取 $2{,}000\text{ TFLOP/s}$）为基准核算四类代表架构的精确交叉阈值：

| 模型架构（部署规格与有效算力） | $S_{\text{KV}}$ (KiB/tok) | $T=4\text{K}$ 体积 / $t_{\text{recomp}}$ / **$B_{\min}$** | $T=16\text{K}$ 体积 / $t_{\text{recomp}}$ / **$B_{\min}$** | $T=32\text{K}$ 体积 / $t_{\text{recomp}}$ / **$B_{\min}$** | $T=128\text{K}$ 体积 / $t_{\text{recomp}}$ / **$B_{\min}$** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense GQA：Llama-3-8B**（1×H100, 500 TF/s） | 128.0 | 0.50 GiB / 139.9 ms / **3.8 GB/s** | 2.00 GiB / 665.0 ms / **3.2 GB/s** | 4.00 GiB / 1611.5 ms / **2.7 GB/s** | 16.00 GiB / 13.20 s / **1.3 GB/s** |
| **Dense GQA：Llama-3-70B**（4×H100 TP4, 2000 TF/s） | 320.0 | 1.25 GiB / 297.7 ms / **4.5 GB/s** | 5.00 GiB / 1322.8 ms / **4.1 GB/s** | 10.00 GiB / 2997.4 ms / **3.6 GB/s** | 40.00 GiB / 20.43 s / **2.1 GB/s** |
| **Dense MHA：Llama-2-13B**（1×H100, 500 TF/s） | 800.0 | 3.12 GiB / 226.7 ms / **14.8 GB/s** | 12.50 GiB / 1071.9 ms / **12.5 GB/s** | 25.00 GiB / 2583.5 ms / **10.4 GB/s** | 100.00 GiB / 20.89 s / **5.1 GB/s** |
| **Sparse MoE：GQA-MoE 235B/A22B-like**（$L=94, n_{\text{kv}}=4$, 4×H100 TP4） | 188.0 | 0.73 GiB / 96.6 ms / **8.2 GB/s** | 2.94 GiB / 463.8 ms / **6.8 GB/s** | 5.88 GiB / 1134.3 ms / **5.6 GB/s** | 23.50 GiB / 9.50 s / **2.7 GB/s** |

对照主流硬件有效读吞吐——**NVLink-C2C**（实测约 250–380 GB/s，支撑 DirectKV `[luo2026directkv]` 全长度零拷贝）、**PCIe Gen5 x16**（大块 45–55 GB/s，但 PagedAttention 小页散列易骤降至 10–20 GB/s，触发 Strata `[xie2026strata]` 布局解耦）、**CXL 3.0 Switch Pool**（原生 load/store 数十 GB/s，Beluga `[yang2026beluga]`）、**IB NDR 400G / RoCE 200G**（有效 38–45 / 18–22 GB/s，Agent 高复用下易使 Prefill 网卡饱和并驱动 DualPath `[wu2026dualpath]`）、**单盘 Gen4/Gen5 NVMe SSD**（有效 3–6 / 7–11 GB/s）与**云块存储**（0.5–3 GB/s，PolarKV `[zhang2026polarkv]`）——可得出三项关键定量规律：
1. **上下文越长越利好卸载，但稀疏 MoE 显著抬高带宽门槛**：因注意力计算按 $O(T^2)$ 增长而 KV 按 $O(T)$ 增长，$B_{\min}(T)$ 随 $T$ 单调下降；但稀疏 MoE 因激活参数 $N_{\text{active}}$ 较小导致 $t_{\text{recompute}}$ 大幅缩短，若未采用 MLA 类低秩压缩，其 $B_{\min}$ 接近同尺寸稠密模型的 $2\times$（4K 时达 8.2 GB/s），使 SSD 与受限网口更早跌入“重算更划算”区间。
2. **多租户并发因子 $C$ 与小块碎片是 I/O 反转的主因**：单流下看似充裕的 PCIe 或 200G RDMA，在 $C=8$–$16$ 租户同步加载且受小页随机访问拖累时，单流实得带宽可塌缩至 $1$–$3\text{ GB/s}$，触发严重负优化。
3. **四类正交杠杆左移交叉点**：流式/自适应压缩比 $\rho$（CacheGen `[liu2024cachegen]`、HACK `[zhang2025hack]`、KVServe `[liu2026kvserve]`）将门槛降至 $B_{\min}/\rho$；重要 token 筛选率 $\alpha$（IMPRESS `[chen2025impress]`）将读量降至 $\alpha \cdot S_{\text{KV}}$；中间激活恢复（HCache `[gao2025hcache]`）在 MHA 下削减约半数 I/O；双路径网卡收割（DualPath `[wu2026dualpath]`）则倍增聚合入向带宽。

### 3.4 张力四：跨租户前缀共享效率与安全/完整性隔离

共享 KV 状态与历史上 CPU 末级缓存（LLC）侧信道同源，但因 KV 张量携带高层语义信息而衍生出时间侧信道 `[wu2025promptpeek]`、数据本体反演/注入 `[luo2026kvcloak]`、位置无关块劫持 `[zhang2026hijackkv]` 与不可信云机密性 `[yuan2025scx]` 四重威胁。现有防御在“跨租户复用率”与“安全保证强度”间形成连续光谱：

| 防御层级 | 代表方案 | 威胁覆盖边界 | 复用率与性能特征 | 残余风险与适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **无隔离全局共享** | 原始 APC / RadixAttention `[zheng2024sglang]` / PIC `[yao2025cacheblend]` | 无跨租户防护 | 100% 共享复用，最低 TTFT | 暴露于 PROMPTPEEK 与 HijackKV，仅适单信任域 |
| **行为监测选择性隔离** | CacheSolidarity `[pennas2026cachesolidarity]` | 缓解 APC 时间侧信道 | 较全隔离留存 +70% 复用、降 30% 延迟 | 属检测驱动折中非密码学证明，低频慢速探测具漏报权衡 |
| **内容敏感度分级共享** | SafeKV `[chu2025safekv]`（arXiv preprint） | 缓解敏感前缀时间侧信道 | 较全隔离降 40.58% TTFT、提 $2.66\times$ 吞吐 | 依赖异步分类器召回率与 RDR 护栏兜底滞后窗口 |
| **可逆矩阵混淆** | KV-Cloak `[luo2026kvcloak]` | 防御存储/池化 KV 本体反演与注入 | 近似无损精度与极低算子融合开销 | 不消除跨租户命中时间差，需密钥与混淆矩阵治理 |
| **用户密钥无状态编码** | SCX `[yuan2025scx]` | 防不可信云窃取输入与未授权解码 | 零精度损失，显著快于 FHE/TEE；禁用跨租户共享 | 端-云编码与私钥绑定牺牲了全部跨租户前缀复用 |
| **严格命名空间硬隔离** | 每租户独立哈希盐 / 独立前缀树 | 根除跨租户前缀时间信道与跨租户 PIC 劫持 | 公共系统提示重复存储与重算，HBM 利用率下降 | 仍需防范底层硬件共享队列侧信道与引擎内存安全缺陷 |

工程上更现实的收敛方向并非“全共享”或“全隔离”的二元抉择，而是**分层信任域混合隔离**：将经完整性校验的只读公共语料与平台官方提示词置于只读共享池（阻断租户写入从而防御 HijackKV，公开内容无隐私泄露），对租户私有前缀实施命名空间硬隔离或侧信道有界动态隔离，对落盘/远程池化状态叠加轻量混淆编码。

### 3.5 张力五：异构压缩与弹性共管的效率 vs. 精度与在线鲁棒性

在多租户混合部署中，试图通过有损压缩（CAKE `[qin2025cake]`、HACK `[zhang2025hack]`、EVICPRESS `[feng2025evicpress]`、KVServe `[liu2026kvserve]`）、非精确长度预测（QLM `[patke2024qlm]`、JITServe `[zhang2026jitserve]`）或依赖绑定预取（ELORA `[shi2026elora]`、SYMPHONY `[agarwal2026symphony]`）压榨极限吞吐时，面临两类共同边界：
1. **精度异构敏感性边界**：摘要与闲聊类租户可容忍较高压缩比或激进稀疏驱逐，而代码生成、数学推理与精细长文档检索（Needle-in-a-Haystack）对低 bit 量化或重要 token 误删极度敏感；若缺乏按租户分档的质量下界约束，全局平均效用优化会隐蔽地损害高敏感租户输出质量。
2. **分布漂移与预测失真鲁棒性边界**：自回归输出长度与多步 Agent 工具调用时延具有高方差与非平稳漂移特性。复杂离线优化与激进预取在负载跃变时可能引发缓存污染或带宽浪费；因此，将微秒级在线归因（LLMVisor `[jin2026llmvisor]`）、有界超时兜底（Continuum TTL `[li2025continuum]`）及低维免调参启发式（LMetric `[zhang2026lmetric]`）与在线轻量化纠偏（KVServe bandit `[liu2026kvserve]`）结合，是提升生产鲁棒性的重要趋势。

---

## 4. 生产开源系统断层与 R1–R6 研究空白矩阵 {#gap-matrix}

> **交互演示直达**：[P10 15 个生产系统断层矩阵](/slides/multi-tenant-kvcache/#s10) · [P12 四处横切研究空白](/slides/multi-tenant-kvcache/#s12)

为将上述 60 篇学术研究映射至真实工业基础设施，下表系统桥接了 15 个主流开源推理引擎、KV 中间件与云原生控制平面（元数据均经核验，详见 [15 系统能力矩阵](/slides/multi-tenant-kvcache/#s10)），识别已落地工程能力与学术界尚未弥合的系统断层。

| 架构层级 | 开源系统（15 个） | 已落地 KV 缓存与多租户能力 | 对应学术机制映射 | 生产-学术关键断层 |
| :--- | :--- | :--- | :--- | :--- |
| **单机推理引擎层** | **vLLM** | PagedAttention、APC、`cache_salt` 首块隔离、V1 `KV Connector`、多 LoRA | `[kwon2023pagedattention]`、`[chen2024punica]`、`[sheng2024slora]` | 全局共享 `BlockPool` 缺每租户 HBM 硬配额与防扫描污染；首块全量加盐无法实现“公共共享+私有隔离”；无界盐值曾暴露单线程 `EngineCore` SHA-256 阻塞风险 |
| **单机推理引擎层** | **SGLang**（RadixAttention / HiCache / `sgl-router`） | RadixAttention、`HiCache`（L1/L2/L3）、`RadixKey` `extra_key`/`cache_salt`、`sgl-router` | `[zheng2024sglang]`、`[xie2026strata]`、`[gao2024cachedattention]` | 全局 RadixTree 默认全局 LRU 缺租户配额保护；隔离依赖网关严格注盐；异步 `write_back` 驱逐高载下易锁阻塞并触发尾延迟抖动 |
| **单机推理引擎层** | **NVIDIA TensorRT-LLM** | 分页块管理器、Radix 复用、Host 卸载、Executor API 每请求保留优先级与时长 | `[kwon2023pagedattention]`、`[li2025continuum]`、`[gao2024cachedattention]` | 异构缓存池比例启动静态固定难动态再平衡；仅满块原生共享存在对齐损耗；缺单引擎内租户硬配额与加密级隔离 |
| **分布式 KV 中间件层** | **LMCache** | HBM/DRAM/NVMe/对象/RDMA 异步卸载、P2P/PD 共享、2026 MP-Coordinator `/quota` 软配额 | `[liu2025lmcache]`、`[yao2025cacheblend]`、`[liu2024cachegen]` | 配额为秒级周期异步软限制，突发期仍可瞬时越界；历史连接器曾现 `cache_salt` 透传缺口；原始服务端口缺原生鉴权且不管控引擎 HBM |
| **分布式 KV 中间件层** | **Mooncake** | KVCache 中心化 PD 分离、Transfer Engine、`LogicalObjectId` 租户隔离、动态 `tenant_quotas`、随机起点分片公平驱逐 | `[qin2025mooncake]`、`[wu2026dualpath]` | 细粒度租户元数据增 Master 开销；严格模式抬高存量改造门槛；高突发 PD 下高水位后台回收仍可能滞后；不管控单机 HBM 批内争用 |
| **分布式 KV 中间件层** | **Alibaba Tair KVCache (KVCM)** | 解耦全局元数据服务、混合注意力（Mamba/SWA）索引、两阶段写、Instance Group 配额与按用量比例异步公平回收 | `[wang2025kvcachewild]`、`[zhang2026polarkv]` | 开源聚焦全局元数据与连接器，端到端加密隔离依赖外部后端；粒度偏实例组/存储层，难以直接调控单卡微秒级批内干扰 |
| **分布式 KV 中间件层** | **FlexKV** | HBM/HugePage/NVMe（`io_uring`/GDS）/Mooncake 多级池、Redis 全局树、NVFP4 卸载，已合入 vLLM/SGLang 主干 | `[gao2024cachedattention]`、`[xie2026strata]` | 侧重高吞吐 I/O 与异构注意力兼容，开源主干缺原生每租户配额、公平驱逐保障与跨租户侧信道防护 |
| **分布式 KV 中间件层** | **InfiniStore** | 高性能 RDMA（IB/RoCE）/TCP 远端 L2 缓存池，对接 AIBrix 与 LMCache | `[hu2024memserve]`、`[qin2025mooncake]` | 定位纯底层键值存储传输，无租户配额、前缀语义驱逐与网络带宽公平隔离，多租户易争抢 RDMA |
| **分布式 KV 中间件层** | **DeepSeek 3FS** | RDMA + 密集 NVMe 分布式文件系统、CRAQ 强一致、USRBIO 异步 L3 KVCache 底座 | `[wu2026dualpath]`、`[gao2024cachedattention]` | 属通用 AI 分布式文件系统，不感知前缀树、租户 SLO 与重算代价；训推混部多租户下缺细粒度 KV IOPS 尾延迟隔离 |
| **集群路由与控制平面** | **vLLM Production Stack & vLLM Router** | K8s 参考栈、Rust `vLLM Router`（`kv_aware`/`consistent_hash`）、`X-Tenant-ID` 会话亲和、Agent `Progress-TTL` | `[srivatsa2025preble]`、`[li2025continuum]`、`[zhang2026lmetric]` | 强亲和路由在偏斜流量下易致热点；路由索引滞后于后端 LRU 形成“驱逐盲区”；缺跨副本统一租户 HBM/DRAM 配额 |
| **集群路由与控制平面** | **NVIDIA Dynamo** | 跨引擎编排、PD 分离 + NIXL、KV Router + DRR 队列、KVBM（LRU/TinyLFU）、SLA Planner 与热迁移 | `[sun2024llumnix]`、`[qin2025mooncake]`、`[sheng2024vtc]` | 曾暴露 KVBM 事件合并剥离 `cache_namespace` 致隔离回退全局空间的边界风险；KVBM 缺每租户硬配额，强隔离仍退回独立副本或 MIG |
| **集群路由与控制平面** | **ByteDance AIBrix** | K8s 原生控制平面、前缀/负载/PD/公平路由、InfiniStore 卸载、高密度多租户 LoRA 装箱、`StormService` | `[sheng2024slora]`、`[wu2024dlora]`、`[srivatsa2025preble]` | 受限于底层引擎全局 `BlockPool` 与盲目 LRU；块哈希路由难感知智能体语义边界；分布式 L2 跨租户计费与联合 SLO 闭环仍在演进 |
| **集群路由与控制平面** | **llm-d** | 基于 GIE 的 Envoy `ext-proc` EPP、全局 `KVEvents` 索引器（迁至 `llm-d-router`）、PD 分离、优先级与公平流控 | `[patke2024qlm]`、`[goel2026qoserve]`、`[huang2026cachesched]` | 高换出率下 ZMQ 事件同步存在索引陈旧风险；多层控制链路复杂易静默降级轮询；缺端到端 HBM 配额与卸载延迟崖闭环控制 |
| **集群路由与控制平面** | **Kubernetes GIE** | 标准化 `InferencePool` CRD、可插拔 L7 EPP、感知 KV 压力与 LoRA 局部性路由、过载降载与公平钩子 | `[patke2024qlm]`、`[sheng2024vtc]` | 仅覆盖 L7 流量控制标准而非 KV 数据面，无法独立治理单机内噪声邻居缓存驱逐与安全隔离 |
| **集群路由与控制平面** | **KServe** | 多运行时编排、一级集成 LMCache Operator、Envoy AI Gateway 令牌限流与推理指标扩缩容 | `[liu2025lmcache]`、`[khan2024fairserve]` | 多租户侧重命名空间/副本级部署隔离与入口限流，共享副本高复用下缺乏细粒度 HBM/L2 配额、侧信道防护与联合路由-驱逐保障 |

### 生产与学术交汇处的五大未闭环缺口

综合上述映射矩阵，学术界虽然在单点机制上涌现了 FairCache `[bai2026faircache]`、FairInference `[bali2026fairinference]`、Strata `[xie2026strata]`、DualPath `[wu2026dualpath]`、CacheSolidarity `[pennas2026cachesolidarity]`、KV-Cloak `[luo2026kvcloak]`、KVServe `[liu2026kvserve]` 与 Prism `[yu2026prism]` 等前沿进展，但与生产级多租户基础设施之间仍存在五项核心断层：
1. **单引擎内弹性 HBM 配额与防扫描驱逐缺失**：Mooncake 与 Tair KVCache 仅在共享 L2/L3 存储元数据层落地了租户配额，vLLM/SGLang/TensorRT-LLM 引擎内 HBM 仍缺乏兼具工作守恒与租户保底的隔离分配机制。
2. **路由亲和、分级卸载与引擎驱逐的三层闭环缺失**：集群路由索引与引擎本地 LRU/异步卸载存在同步盲区，缺乏将队列拥塞、带宽盈亏平衡与租户 SLO 联立决策的跨层控制器（直接对应研究方向 **D1**）。
3. **公共前缀复用与可量化侧信道/抗投毒边界的工程解耦缺失**：粗粒度 `cache_salt` 带来高额冗余，而行为监测 `[pennas2026cachesolidarity]`、敏感度树 `[chu2025safekv]` 与防 HijackKV `[zhang2026hijackkv]` 完整性验证尚未在开源栈中形成统一且具备形式化泄露界的实现（直接对应研究方向 **D2**）。
4. **面向多租户异构 SLO 与精度敏感度的自适应压缩控制缺失**：现有引擎与中间件多提供静态统一精度（如统一 FP8/NVFP4），缺乏针对不同租户质量下界、延迟松弛度与存储层级联合调度的异构压缩运行时（直接对应研究方向 **D3**）。
5. **P/D 分离共享池与双路径网络下的多租户争用隔离缺失**：在 Mooncake、LMCache 与 DualPath `[wu2026dualpath]` 等分离式池化架构下，Prefill/Decode 节点、存储 NIC 与 RDMA 网络在多租户突发恢复期的带宽与缓冲争用尚缺乏租户级隔离原语（直接对应研究方向 **D4**）。

### 4.0 60 篇文献与 15 个系统对 R1–R6 核心需求的覆盖矩阵

为精准定位可发表且具备真实工程价值的突破口，本节将已核验的 **60 篇学术文献**与 **15 个开源生产系统**统一映射到多租户 KV 缓存管理的六大核心系统需求上：

* **R1 — 严格 HBM 配额与性能隔离**（Strict HBM Quota / Isolation）
* **R2 — 跨节点缓存感知路由**（Cross-Node Cache-Aware Routing）
* **R3 — 多租户争用下的分级卸载**（Tiered Offloading under Multi-Tenant Contention）
* **R4 — 侧信道有界的安全前缀共享**（Side-Channel-Bounded Prefix Sharing）
* **R5 — 异构 SLO 与精度感知压缩**（Heterogeneous SLO / Accuracy-Aware Compression）
* **R6 — PD 分离池化下的争用控制**（PD-Disaggregated Pool Contention Control）

> **图例说明**：`●` 核心目标且给出系统机制；`◐` 部分涉及、仅覆盖单维度或仅针对全局均值/单租户优化；`○` 未覆盖或显式排除在系统假设之外。

### 4.1 60 篇核验学术文献能力覆盖矩阵（按 13 个技术簇完整索引）

| 技术簇与文献覆盖（共 60 篇唯一 `[id]`，10 篇预印本均显式标注 `preprint`） | R1 HBM 配额隔离 | R2 跨节点缓存路由 | R3 争用下分级卸载 | R4 侧信道有界共享 | R5 异构精度压缩 | R6 PD 池争用控制 | 核心能力与系统性缺口诊断 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **C1. 吞吐与排队公平调度（3 篇）**：VTC `[sheng2024vtc]` (OSDI'24)；FairServe `[khan2024fairserve]` (`arXiv preprint` '24)；Justitia `[yang2025justitia]` (`arXiv preprint` '25) | `◐` | `○` | `○` | `○` | `○` | `○` | 建立 token/显存中心公平排队，但缺乏硬 HBM 配额保护、跨节点路由协同与多级存储 I/O 建模 |
| **C2. 缓存公平、瞬时延迟隔离与跨层 Agent 公平（3 篇）**：FairCache `[bai2026faircache]` (IEEE TPDS'26)；FairInference `[bali2026fairinference]` (`arXiv preprint` '26)；Duru `[lee2026duru]` (`arXiv preprint` '26) | `◐` | `◐` | `○` | `○` | `○` | `○` | FairCache 引入缓存多维公平与 max-min 回收，FairInference 给出 $\delta$-token 延迟界，Duru 覆盖跨节点 Agent 减速路由；但未与分级卸载、侧信道隔离及集群配额闭环 |
| **C3. 单/多模型 SLO 混部隔离与切分调度（5 篇）**：Sarathi-Serve `[agrawal2024sarathi]` (OSDI'24)；QLM `[patke2024qlm]` (ACM SoCC'24)；QoServe `[goel2026qoserve]` (ASPLOS'26)；Libra `[ruan2026libra]` (NSDI'26)；JITServe `[zhang2026jitserve]` (NSDI'26) | `◐` | `◐` | `○` | `○` | `○` | `◐` | 有效缓解计算/排队层面的 Prefill–Decode 干扰与动态负载失衡（Libra 涉及跨实例分块 KV 协同），但缺乏每租户 HBM 硬容量隔离与分级卸载协同 |
| **C4. 抢占、驱逐、混合缓存与 Agent TTL（5 篇）**：PagedAttention `[kwon2023pagedattention]` (SOSP'23)；Apt-Serve `[gao2025aptserve]` (PACMMOD'25)；Continuum `[li2025continuum]` (`arXiv preprint` '25)；FastServe `[wu2026fastserve]` (NSDI'26)；TokenFlow `[chen2026tokenflow]` (EuroSys'26) | `◐` | `○` | `◐` | `○` | `◐` | `○` | 完善分页抢占、主动主机换入换出、隐藏状态混合缓存与 Agent TTL 钉住；但在多租户并发下缺每租户钉住/换出配额上限，易引发显存饥饿与 PCIe 争抢 |
| **C5. 前缀感知调度与分布式集群路由（5 篇）**：SGLang `[zheng2024sglang]` (NeurIPS'24)；Preble `[srivatsa2025preble]` (ICLR'25)；HotPrefix `[li2025hotprefix]` (PACMMOD'25)；CacheSched `[huang2026cachesched]` (ACM SIGOPS ATC'26)；LMetric `[zhang2026lmetric]` (OSDI'26) | `○` | `●` | `◐` | `○` | `○` | `○` | 突破全局前缀亲和与负载均衡矛盾，CacheSched/HotPrefix 纳入主机分层缓存开销；但全局目标未含租户公平配额、防扫描驱逐与安全命名空间隔离 |
| **C6. Multi-LoRA 与多模型联合显存管理（6 篇）**：Punica `[chen2024punica]` (MLSys'24)；SLoRA `[sheng2024slora]` (MLSys'24)；dLoRA `[wu2024dlora]` (OSDI'24)；MuxServe `[duan2024muxserve]` (ICML'24)；ELORA `[shi2026elora]` (HPCA'26)；Prism `[yu2026prism]` (OSDI'26) | `◐` | `◐` | `◐` | `○` | `○` | `○` | 解决模型/LoRA 权重与 KV 统一分页、依赖协同换入换出及显存气球跨模型弹性回收；但隔离粒度以模型/适配器为主，共享基座单模型内的多租户配额与侧信道隔离仍空缺 |
| **C7. 共批 KV 争用建模、CPU 注意力卸载与实时归因（3 篇）**：AlignedServe `[bai2026alignedserve]` (PACMMOD'26)；OmniServe `[mo2026omniserve]` (PACMMOD'26)；LLMVisor `[jin2026llmvisor]` (`arXiv preprint` '26) | `◐` | `○` | `◐` | `○` | `○` | `○` | 揭示变长 KV 落后者气泡、LS/BE 注意力 CPU 卸载及微秒级屋顶线归因；目前停留在单机算力/HBM 层面，缺乏闭环多租户配额与跨节点分级 I/O 建模 |
| **C8. 单机多级 KV 卸载与异构互联（7 篇）**：CachedAttention `[gao2024cachedattention]` (USENIX ATC'24)；HCache `[gao2025hcache]` (EuroSys'25)；IMPRESS `[chen2025impress]` (USENIX FAST'25)；Beluga `[yang2026beluga]` (SIGMOD'26)；Strata `[xie2026strata]` (USENIX OSDI'26)；DirectKV `[luo2026directkv]` (USENIX OSDI'26)；Bidaw `[hu2026bidaw]` (USENIX FAST'26) | `○` | `○` | `◐` | `○` | `◐` | `○` | 显著降低单机 DRAM/CXL/NVMe/NVLink-C2C 卸载延迟并缓解 delay hits 与慢盘队头阻塞；但普遍面向全局吞吐，缺乏多租户 I/O 带宽隔离、配额保护与分租户精度契约 |
| **C9. 分布式 KV 池与 PD 分离存储 I/O（6 篇）**：Mooncake `[qin2025mooncake]` (USENIX FAST'25)；MemServe `[hu2024memserve]` (`arXiv preprint` '24)；KVCache Cache in the Wild `[wang2025kvcachewild]` (USENIX ATC'25)；LMCache `[liu2025lmcache]` (`arXiv preprint` '25)；DualPath `[wu2026dualpath]` (ACM SIGCOMM'26)；PolarKV `[zhang2026polarkv]` (VLDB'26) | `○` | `◐` | `◐` | `○` | `○` | `◐` | 确立 KV 中心化 PD 池化、云原生本地分层与双路径存储 NIC 收割；但以聚合吞吐和成本最优为目标，缺少多租户在 `P→D` 传输与共享存储池间的带宽隔离及公平早期准入 |
| **C10. 跨节点热迁移与计算存储解耦（2 篇）**：Llumnix `[sun2024llumnix]` (USENIX OSDI'24)；SYMPHONY `[agarwal2026symphony]` (USENIX NSDI'26) | `◐` | `◐` | `◐` | `○` | `○` | `◐` | 通过在线热迁移与离路径预取化解有状态实例倾斜与优先级干扰；但高上下文跨层迁移带宽放大与 PD 池多租户争用隔离尚未闭环 |
| **C11. 跨租户安全与侧信道攻防（6 篇）**：PROMPTPEEK `[wu2025promptpeek]` (NDSS'25)；SCX `[yuan2025scx]` (ACM SIGCOMM'25)；KV-Cloak `[luo2026kvcloak]` (NDSS'26)；HijackKV `[zhang2026hijackkv]` (USENIX Security'26)；CacheSolidarity `[pennas2026cachesolidarity]` (ACM/IFIP Middleware'26)；SafeKV `[chu2025safekv]` (`arXiv preprint` '25) | `○` | `○` | `◐` | `●` | `○` | `○` | 明确界定前缀时序侧信道、持久化反演与 PIC 劫持三大攻击面并提出初步防御；但选择性隔离缺形式化泄露界，强加密/编码排斥跨租户公共前缀复用，且缺抗 PIC 劫持的可信共享方案 |
| **C12. 异构 KV 压缩、量化与联合驱逐（5 篇）**：CacheGen `[liu2024cachegen]` (ACM SIGCOMM'24)；CAKE `[qin2025cake]` (ICLR'25)；HACK `[zhang2025hack]` (ACM SIGCOMM'25)；EVICPRESS `[feng2025evicpress]` (`arXiv preprint` '25)；KVServe `[liu2026kvserve]` (ACM SIGCOMM'26) | `○` | `○` | `◐` | `○` | `●` | `◐` | 实现网络带宽/层偏好/敏感度/服务感知自适应压缩及多层联合驱逐；但优化目标仍为全局均值效用，缺乏每租户硬精度底线隔离、跨租户公平计费与防高敏租户被挤出快层机制 |
| **C13. 广义前缀、有状态会话与跨变体共享存储（4 篇）**：Pensieve `[yu2025pensieve]` (EuroSys'25)；CacheBlend `[yao2025cacheblend]` (EuroSys'25)；CacheSlide `[liu2026cacheslide]` (USENIX FAST'26)；DroidSpeak `[liu2026droidspeak]` (USENIX NSDI'26) | `○` | `○` | `◐` | `○` | `◐` | `○` | 拓展多轮有状态页、RAG 位置无关融合、Agent 相对滑动复用与跨微调变体共享；但跨租户共享 PIC/RPDC 块暴露 HijackKV 投毒与隐私泄露风险，且缺租户容量保护 |

### 4.2 15 个核验开源生产系统多租户能力覆盖矩阵

| 系统名称（分层归属） | R1 HBM 配额隔离 | R2 跨节点缓存路由 | R3 争用下分级卸载 | R4 侧信道有界共享 | R5 异构精度压缩 | R6 PD 池争用控制 | 关键生产缺口（经逐项源码与文档核验） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **vLLM**（单机引擎） | `○` | `○` | `◐` | `◐` | `○` | `◐` | 全局共享 `BlockPool` + 单队列 LRU 易受扫描污染；首块 `cache_salt` 无法兼顾公共前缀共享与私有隔离 |
| **SGLang (RadixAttention, HiCache & SGLang Router)**（单机引擎 + 路由） | `○` | `●` | `◐` | `◐` | `○` | `◐` | 全局 RadixTree 缺每租户容量配额；异步 `write_back` 驱逐易致尾延迟抖动；隔离依赖网关注入 `cache_salt` |
| **NVIDIA TensorRT-LLM**（单机引擎） | `◐` | `○` | `◐` | `○` | `○` | `◐` | 支持 Executor API 优先级与保留时长，但异构缓存池启动时静态固定、缺硬配额与加密/侧信道隔离 |
| **LMCache**（分布式中间件） | `○` | `○` | `◐` | `◐` | `○` | `◐` | 2026 MP-Coordinator 按 `cache_salt` 提供秒级异步 L2 软配额，突发可瞬时超额；无法管制引擎内 HBM |
| **Mooncake**（分布式池 + PD 传输） | `○` | `◐` | `◐` | `◐` | `○` | `◐` | 具备 `LogicalObjectId` 隔离与动态 `tenant_quotas` API；但高水位后台回收可能滞后且配额不覆盖引擎 HBM |
| **Alibaba Tair KVCache (KVCM)**（全局元数据服务） | `○` | `◐` | `◐` | `◐` | `○` | `◐` | 支持 Instance Group 配额与按用量比例异步公平回收，但以实例组/存储层为粒度，难管单卡微秒级争用 |
| **FlexKV**（分布式多级存储） | `○` | `◐` | `◐` | `○` | `◐` | `◐` | 支持 NVFP4 卸载与异构布局，已合入 vLLM/SGLang 主干；开源版缺原生每租户配额、公平驱逐与侧信道防护 |
| **InfiniStore**（远端存储底座） | `○` | `○` | `◐` | `○` | `○` | `○` | 高性能 RDMA/TCP 键值底座，自身无租户配额、公平带宽调度与访问隔离，高并发易拥塞远端内存与网卡 |
| **DeepSeek 3FS (Fire-Flyer File System)**（L3 文件系统） | `○` | `○` | `◐` | `○` | `○` | `○` | 通用 RDMA+NVMe 高吞吐分布式文件底座，不感知前缀树与租户 SLO，缺细粒度每租户 KV IOPS 隔离 |
| **vLLM Production Stack & vLLM Router**（集群路由栈） | `○` | `●` | `◐` | `○` | `○` | `◐` | 强亲和路由在偏斜流量下制造热点；路由器缓存索引存在“驱逐盲区”；缺跨副本租户 HBM/DRAM 配额 |
| **NVIDIA Dynamo**（分布式编排平面） | `◐` | `●` | `◐` | `◐` | `○` | `◐` | 路由层引入 DRR 队列调度与 SLA 扩缩容；但 KVBM 缺每租户硬配额，且事件合并链路曾暴露命名空间剥离隐患 |
| **ByteDance AIBrix**（云原生控制平面） | `○` | `●` | `◐` | `○` | `○` | `◐` | 整合公平网关路由与高密度多 LoRA 调度，但受限于底层引擎全局 `BlockPool` 与盲目 LRU，缺跨层联合闭环 |
| **llm-d**（云原生推理栈） | `○` | `●` | `◐` | `◐` | `○` | `◐` | EPP 提供优先级排队与公平流控并按租户头限定查找域；但 ZMQ `KVEvents` 具同步滞后且无法管引擎内 HBM |
| **Kubernetes Gateway API Inference Extension (GIE)**（L7 路由标准） | `○` | `●` | `○` | `○` | `○` | `○` | 厂商中立 L7 多租户入口与过载降载标准，不触及 KV 数据面、分层驱逐或单机噪声邻居显存干扰 |
| **KServe**（云原生服务平台） | `○` | `◐` | `◐` | `○` | `○` | `○` | 偏重 K8s 命名空间隔离与网关令牌限流；多租户共享同一大模型副本时缺细粒度 KV 隔离与侧信道防护 |

### 4.3 跨矩阵结构性空白总结与选题映射

横向检视表 4.1 与表 4.2，现有学术文献与开源生产栈均呈现显著的**“纵深割裂、横切空缺”**特征——单点机制在各自孤立维度上已经高度成熟，但在四大关键交叉点上几乎全部处于空白（`○`）或薄弱（`◐`）状态：

1. **空白一（R1 × R2 × R3 闭环断层）**：集群路由（C5、vLLM Router、Dynamo、llm-d）、引擎内 HBM 配额隔离（C1–C4、vLLM/SGLang）与多级卸载 I/O 争用控制（C8、LMCache、HiCache）彼此开环运行，导致“路由驱逐盲区 + 噪声邻居扫描污染 + PCIe/SSD 并发带宽反转”叠加恶化尾延迟 $\rightarrow$ 对应 **D1**。
2. **空白二（R4 × R2/R3 及广义复用安全断层）**：现有方案在“无隔离全局共享（暴露 PROMPTPEEK/HijackKV）”与“全量 `cache_salt`/用户私钥隔离（丧失公共前缀复用）”之间缺乏细粒度、可量化泄露上界且覆盖持久化分层/位置无关复用的系统原语 $\rightarrow$ 对应 **D2**。
3. **空白三（R5 × R1/R3 异构精度契约与公平配额断层）**：压缩工作（C12）以单请求或全局均值效用为导向，未将多租户异构精度底线 $\epsilon_u^{\text{acc}}$、SLO 等级与共享显存公平配额联动，导致高敏租户精度受损或被不公平驱逐至慢层 $\rightarrow$ 对应 **D3**。
4. **空白四（R6 × R1/R3 PD 分离双平面争用断层）**：PD 池化系统（C9、Mooncake、InfiniStore、3FS）解决了聚合吞吐与存储 NIC 不对称问题，但在多租户并发下缺乏对延迟关键的 `P→D` 在途交接流与背景 `Pool↔P/D` 前缀读写流的隔离调度、公平池配额及公平早期准入机制 $\rightarrow$ 对应 **D4**。

---

## 5. 四个候选研究方向深度立项卡（D1–D4） {#candidate-directions}

> **交互演示直达**：[P12 D1–D4 综合决策矩阵](/slides/multi-tenant-kvcache/#s12) · [P13 D1 与 D2 立项详述](/slides/multi-tenant-kvcache/#s13) · [P14 D3 与 D4 立项详述](/slides/multi-tenant-kvcache/#s14)

以下四张立项卡分别对应上述四大结构性研究空白，其编号与中英文名称与本调研体系总览及路线图严格对齐。

---

### D1: Joint Routing & Tiered KV Quota Control under Multi-Tenant SLOs（路由与分级配额协同控制） {#d1}

#### 1. 核心研究问题与可证伪假设
* **核心研究问题（RQ）**：在共享多副本、启用 HBM/DRAM/SSD 分级前缀缓存的集群中，如何将**集群级缓存亲和路由**、**引擎内每租户弹性 HBM 配额与防扫描驱逐**、以及**多租户争用感知的分级卸载门控**构成低开销闭环控制，从而在维持高工作守恒有效吞吐（Goodput）的同时，将合规交互租户与多轮 Agent 租户的噪声邻居尾延迟退化比 $\rho_{\text{NN}}$ 压缩至有界范围？
* **可证伪假设**：
  * **$H_{1.1}$（跨层闭环必要性假设）**：仅优化路由层（如免调参乘法路由 LMetric [zhang2026lmetric] 或分层路由 CacheSched [huang2026cachesched]）而不约束引擎内每租户 HBM 驱逐与分级 I/O 争用，在扫描型突发噪声邻居注入下仍会导致受害租户 P99 TTFT 退化 $\rho_{\text{NN}} \gt 2.0\times$ 且命中率保持率 $\eta_u \lt 0.65$；引入“路由-配额-卸载”联合闭环可在同等总负载下将受害租户 $\rho_{\text{NN}}$ 降低至 $\lt 1.35\times$，同时总 Goodput 相对静态配额隔离提升 $\ge 25\%$。
  * **$H_{1.2}$（争用感知卸载门控假设）**：当并发冷加载导致租户实得 PCIe/SSD 带宽跌破交叉点 $B_{\min}(T)$ 时，动态将超额/低优先级租户的慢层加载切换为受控本地重算或降级队列，相比无条件分级加载可将 P99 TTFT 尾延迟降低 $\ge 30\%$。

#### 2. 关键洞察与系统机制草图
* **关键技术洞察**：现有生产栈的尾延迟尖峰源于三处开环失配——（1）路由器依据滞后的全局块索引将请求送往“热点副本”，抵达时所需块已被邻居扫描流量按全局 LRU 驱逐（驱逐盲区）；（2）引擎内缺乏区分“合规租户高频复用的热前缀 / Agent 短暂停 TTL 块”与“噪声租户一次性长提示”的配额边界；（3）多租户并发触发主机 DRAM/SSD 卸载时共享同一 PCIe/SSD 通道，缺乏依据实时争用因子 $c_{n,\ell}(t)$ 与 $B_{\min}(T)$ 的准入制动。
* **系统架构草图（三模块闭环控制）**：
  1. **弹性保底分页显存管理器（Elastic Reservation BlockPool）**：在单机引擎块池中为每租户维护保底预留 $Q_{u,\text{HBM}}^{\min}$ 与弹性借用上限 $Q_{u,\text{HBM}}^{\max}$。空载时允许工作守恒借用，竞争触发时优先回收超额租户的零引用冷块，并引入轻量级二次访问准入（防扫描污染）与按租户封顶的 Agent TTL 钉住预算（对 Continuum [li2025continuum] 施加每租户防饥饿上界），避免单租户刷空邻居热前缀。
  2. **争用感知分级卸载门控（Contention-Aware Offload Gate）**：实时追踪每节点 PCIe/DRAM 与 NVMe I/O 队列深度估算 $b_{r,\ell}(t)$，在线比对模型与前缀长度对应的 $B_{\min}(T, \ell)$：对符合保底配额且 $b_{r,\ell}(t) \gt B_{\min}$ 的高优租户优先分配 I/O 带宽实施按层预取；对带宽受限时的低复用/超额块执行选择性旁路卸载或回退本地分块 prefill 重算，避免慢盘阻塞引发延迟崖。
  3. **配额与驱逐风险反馈路由器（Quota-Feedback Cluster Router）**：在 LMetric [zhang2026lmetric] 的免调参乘法负载-亲和指标与 CacheSched [huang2026cachesched] 的分层加载时延模型基础上，注入后端节点轻量遥测（毫秒级周期上报每租户 HBM 占用压力、预期驱逐风险与微秒级屋顶线批延迟估算 [jin2026llmvisor]），将突发重度租户主动分流至低压力副本，并在路由决策时把“即将发生跨租户驱逐的边际惩罚代价”显式纳入评分函数。

#### 3. 与最近 2025–2026 核验工作的差异化定位
* 对比 **LMetric（OSDI 2026）[zhang2026lmetric]** 与 **CacheSched（ACM SIGOPS ATC 2026）[huang2026cachesched]**：二者解决了集群层缓存亲和与负载均衡及分层加载建模，但均假设全局共享缓存池与全局平均目标，缺乏每租户配额隔离、防扫描驱逐与路由-驱逐风险反馈；D1 将租户配额压力与隔离约束引入路由与本地驱逐闭环。
* 对比 **FairCache（IEEE TPDS 2026）[bai2026faircache]**、**FairInference（arXiv preprint 2026）[bali2026fairinference]** 与 **Duru（arXiv preprint 2026）[lee2026duru]**：FairCache 聚焦单机多维缓存公平与前缀分摊，FairInference 聚焦单实例 $\delta$-token 延迟公平，Duru 聚焦多步 Agent 跨层归一化减速比；三者均未整合 HBM–DRAM–SSD 多级卸载带宽争用与 $B_{\min}$ 重算门控，D1 在分级存储与多副本场景下打通三层联动。
* 对比 **QoServe（ASPLOS 2026）[goel2026qoserve]**、**Prism（OSDI 2026）[yu2026prism]** 与 **Bidaw（USENIX FAST 2026）[hu2026bidaw]**：QoServe 主攻计算分块与过载降级，Prism 侧重跨独立 LLM 模型的物理显存气球，Bidaw 侧重单机单目标计算-存储双向调度；D1 解决的是多租户共享同一（或少量）大模型实例时的细粒度 KV 配额与跨节点路由-卸载协同。
* 对比生产栈 **LMCache（2026 MP-Coordinator）**、**NVIDIA Dynamo** 与 **llm-d**：开源栈目前仅在 L2 共享池实施秒级异步软配额或在入口 EPP 做公平流控，引擎内 HBM 仍为全局 LRU；D1 填补了“L7 路由 $\leftrightarrow$ 引擎 HBM 硬保底 $\leftrightarrow$ L2/L3 带宽门控”的端到端控制闭环。

#### 4. 边界条件、假设、潜在失效场景与系统权衡
* **核心假设**：多租户负载呈现显著异构性（同时存在高复用交互/Agent 租户与突发/扫描型租户），且集群工作集超出单卡 HBM 容量需要借助主机 DRAM/SSD 分级缓存。
* **潜在失效场景**：
  1. 当所有租户均同时满载且保底预留之和 $\sum_u Q_{u,\text{HBM}}^{\min}$ 接近物理 HBM 上限时，弹性借用空间归零，退化为静态切分并牺牲统计复用增益；
  2. 在极短上下文（如 $\lt 512$ tokens）或零前缀复用场景下，路由缓存亲和与分级卸载收益有限，额外的遥测与配额维护仅构成微小开销；
  3. 跨副本状态反馈若同步周期过长（如 $\gt 100\text{ ms}$），面对毫秒级微突发仍可能出现短暂驱逐盲区。
* **系统权衡**：在“保底配额比例 $\alpha = \sum_u Q_{u}^{\min} / C_{\text{HBM}}$”与“工作守恒峰值吞吐”之间存在直接权衡；同时路由器需要把跨节点控制面遥测带宽与决策延迟控制在亚毫秒至 1–2 ms 内。

#### 5. 适配顶会方向、硬件/工程门槛与风险分级
* **适配顶会**：USENIX OSDI / ACM SOSP / USENIX NSDI / EuroSys / ASPLOS / SIGMOD。
* **硬件与工程门槛**：**单机多卡（4–8× A100/H100 + 大容量 Host DRAM + NVMe SSD）即可完成完整真实系统验证**，并通过多实例进程部署（如 4–8 个独立 vLLM/SGLang 副本 + 本地路由代理）复现分布式缓存亲和与热点倾斜；结合 `sglang-simulator` 或 `LLMServingSim 2.0` 扩展至 64–128 节点规模仿真。
* **风险分级**：硬件门槛 **低**；工程复杂度 **中等**（依托 `vLLM V1 KVConnector` / `SGLang HiCache` + `sgl-router` 钩子可控制在较低引擎侵入度）；创新辨识度风险 **中等**（需在实证中清晰超越“LMetric + 简单静态配额”的组合基线）。

---

### D2: Side-Channel-Bounded Multi-Tenant Prefix Sharing（侧信道有界的安全前缀共享） {#d2}

#### 1. 核心研究问题与可证伪假设
* **核心研究问题（RQ）**：在互不信任的多租户 LLM 推理平台上，如何在阻断跨租户提示词时间侧信道（PROMPTPEEK 类 [wu2025promptpeek]）、位置无关缓存静默劫持（HijackKV 类 [zhang2026hijackkv]）及外部持久化 KV 反演（Shadow in the Cache 类 [luo2026kvcloak]）的前提下，保留高比例的公共前缀与可信知识库复用收益，并给出可形式化度量的信息泄露上界 $\varepsilon_{\text{leak}}$？
* **可证伪假设**：
  * **$H_{2.1}$（信任边界切分收益假设）**：在企业级 Agent 与多租户 API 负载（如共享长系统提示词、工具定义与公开文档库）中，相较于当前生产引擎默认的全量 `cache_salt` 硬隔离，将前缀链按可验证信任边界切分为“只读可信公共前缀池 + 租户私密加盐后缀链”可恢复 $\ge 60\%$ 的理论全局前缀命中率，同时将跨租户公共块投毒成功率降至 $0\%$。
  * **$H_{2.2}$（有界时序泄露折中假设）**：在允许跨租户受控共享的域内，引入分桶量化 TTFT / 有界探测预算机制，可在将攻击者单次块探测区分优势压低至预设安全阈值 $\varepsilon_{\text{leak}}$（或将逐块还原所需探测次数放大 $\ge 10\times$–$50\times$）的同时，令良性租户 P95 TTFT 相对严格单租户硬隔离仍保持 $\ge 20\%$–$35\%$ 的显著优势。

#### 2. 关键洞察与系统机制草图
* **关键技术洞察**：当前安全防御之所以陷入“全隔离损耗太大 vs. 启发式检测无形式化保证”的僵局，在于将三类不同性质的数据混入同一信任域——（1）平台/公开只读模板与经离线索引管线生成的文档块（天然无隐私秘密，核心风险是**写入完整性 / HijackKV 投毒**而非读取泄露）；（2）多租户组织内半公开共享前缀（存在低熵猜测与**时间侧信道**风险）；（3）租户强私有对话与持久化溢出块（面临**时间侧信道 + 持久化本体反演**双重风险）。
* **系统架构草图（三层安全-效率协同架构）**：
  1. **信任边界切分与来源绑定前缀树（Split-Prefix Provenance Radix Tree）**：改变 vLLM/SGLang 仅在首块注入全量 `cache_salt` 的粗粒度模式，支持在显式声明或经密码学签名验证的信任分界偏移 $k^*$ 处断开哈希链：前 $k^*$ 块映射至不可由租户在线写入的 `Global-RO` 共享只读池（由可信离线管线预先计算并附带无污染来源凭证，根除 HijackKV [zhang2026hijackkv] 借恶意前序上下文污染良性文档块的攻击面）；自第 $k^* + 1$ 块起强制混入固定长度租户密钥盐值（同步规避 vLLM 单线程 `EngineCore` 对无界盐值哈希的 CPU DoS 隐患）转入租户私有子树。
  2. **侧信道泄露预算控制器（Formal Timing-Leakage Budgeter）**：针对组织内/跨组 `Bounded-Share` 域，摒弃纯事后阈值告警，建立每租户探测速率与泄露预算账本：对命中共享域的请求在低并发窗口采用受控离散化延迟分桶（quantized TTFT buckets）或有界伪随机抖动将观测互信息约束在 $\varepsilon_{\text{leak}}$ 内；当检测到单租户高频高未命中探测模式消耗完泄露预算时，自动将其降级切回独立私有命名空间，兼顾正常流量低开销与最坏情况泄露有界性。
  3. **多级持久化域级轻量混淆（Domain-Scoped Tiered Obfuscation）**：对溢出至共享 Host DRAM、NVMe SSD 或分布式 KV 池的私有子树 KV 块，结合可逆矩阵混淆与算子融合思路（借鉴 KV-Cloak [luo2026kvcloak]），按租户域密钥实施低开销落盘保护，使存储介质转储无法反演明文输入，同时保留租户内部跨轮次与跨副本复用能力。

#### 3. 与最近 2025–2026 核验工作的差异化定位
* 对比 **PROMPTPEEK（NDSS 2025）[wu2025promptpeek]** 与 **HijackKV（USENIX Security 2026）[zhang2026hijackkv]**：二者分别为前缀时间侧信道与位置无关缓存劫持的奠基性攻击工作；D2 直接面向这两类已证实威胁设计端到端系统级协同防御。
* 对比 **CacheSolidarity（ACM/IFIP Middleware 2026）[pennas2026cachesolidarity]** 与 **SafeKV（arXiv preprint 2025）[chu2025safekv]**：CacheSolidarity 依赖跨用户复用异常行为监控触发选择性隔离，SafeKV 依赖异步三级敏感度分类器与复用多样性比率（RDR）护栏；两者均缺乏针对慢速低频探测的形式化泄露上界，且未处理位置无关复用（CacheBlend [yao2025cacheblend] / CacheSlide [liu2026cacheslide]）下的 HijackKV 完整性投毒与持久化存储反演。D2 通过“只读来源绑定 + 泄露预算分桶 + 分层混淆”补齐形式化边界与完整性维度。
* 对比 **KV-Cloak（NDSS 2026）[luo2026kvcloak]** 与 **SCX（ACM SIGCOMM 2025）[yuan2025scx]**：KV-Cloak 防护持久化 KV 本体反演/注入但未消除前缀命中时间侧信道，SCX 面向不可信云提供强用户密钥机密性但天然放弃跨租户前缀共享；D2 针对可信或半可信云推理平台的多租户混部场景，在安全强度与跨租户复用效率之间构建可配置帕累托曲线。

#### 4. 边界条件、假设、潜在失效场景与系统权衡
* **核心假设**：（1）云推理平台本身具备可信执行边界或控制面可维护平台密钥（若完全不信任云服务商，应回归 SCX [yuan2025scx] 或硬件 TEE 范式）；（2）多租户流量中存在可观比例的公共系统提示、共享工具定义或离线可信知识库文档。
* **潜在失效场景**：
  1. **纯私有高熵工作负载**：若各租户请求几乎没有共享公共前缀，切分前缀树将自然退化为全量 `cache_salt`，效率增益消失；
  2. **微架构/排队隐蔽信道残留**：即便隔离前缀树并量化 TTFT 分桶，极端情况下攻击者仍可能利用共享 HBM 驱逐压力或同一连续批次内的解码时间耦合构造低带宽隐蔽信道（需结合 D1 式的 HBM 配额隔离才能进一步收紧）；
  3. **分桶延迟对超紧 TTFT SLO 租户的冲击**：过粗的 TTFT 分桶会直接推高交互租户延迟，必须在分桶粒度与 $\varepsilon_{\text{leak}}$ 间精细校准。
* **系统权衡**：在“侧信道泄露上界 $\varepsilon_{\text{leak}}$”、“公开前缀复用收益”与“TTFT 填充延迟惩罚”三者之间存在不可消除的三角权衡；严格防御 HijackKV 意味着拒绝将租户动态在线计算产生的 PIC 块回流进跨租户共享池，牺牲了一部分动态热文档的跨租户即刻复用机会。

#### 5. 适配顶会方向、硬件/工程门槛与风险分级
* **适配顶会**：USENIX Security / NDSS / IEEE S&P / ACM CCS（安全顶会系统方向），或 USENIX OSDI / ACM SOSP（系统安全交叉方向）。
* **硬件与工程门槛**：**单机 1–4 张 GPU（A100/H100/L40S）即可完成完整原型实现与端到端攻防评测**，硬件门槛是四个方向中最低的；但要求具备扎实的安全形式化建模（互信息/统计区分度/威胁模型界定）与可复现攻击实验（复现 PROMPTPEEK 与 HijackKV 攻击并量化防御前后指标）能力。
* **风险分级**：硬件门槛 **极低**；工程复杂度 **中等**（修改 vLLM/SGLang 块哈希链、只读前缀池权限标记及外挂延时/混淆模块）；学术风险 **中等偏低**（2025–2026 顶会安全攻防脉络清晰，防御侧留白显著，但安全审稿人对威胁模型漏洞与隐蔽信道残留审查极为严格，必须诚实界定安全边界）。

---

### D3: Sensitivity- & SLO-Aware Heterogeneous KV Compression（SLO 与敏感度感知的异构压缩） {#d3}

#### 1. 核心研究问题与可证伪假设
* **核心研究问题（RQ）**：当多租户共享受限 GPU HBM 与分级存储且各租户具有显著异构的**精度容忍度 $\epsilon_u^{\text{acc}}$** 与 **延迟 SLO $\Theta_u$** 时，如何设计租户感知的异构 KV 压缩、分层驱逐与公平显存计费联合控制器，在不突破高敏租户精度底线的前提下最大化集群有效容量与多租户综合 Goodput？
* **可证伪假设**：
  * **$H_{3.1}$（异构精度套利假设）**：在混合高精度敏感租户（代码/多跳推理，$\epsilon_u^{\text{acc}} = 0$）与精度容忍租户（长文摘要/一般对话，$\epsilon_u^{\text{acc}} \gt 0$）的 HBM 受限集群中，相较于“全量无损 + 溢出至 DRAM/SSD”与“统一有损量化”，按租户精度契约实施分层异构压缩（优先压缩容忍型租户的冷/中层 KV 块以保 HBM 驻留，同时保护敏感租户无损驻留）可在敏感租户精度零退化、容忍租户精度退化 $\lt 1\%$ 的约束下，提升集群总 Goodput $\ge 25\%$–$40\%$。
  * **$H_{3.2}$（压缩激励公平假设）**：若仅按压缩后物理字节计费而不回馈压缩释放的显存红利，容忍型租户会因承担额外解压/精度代价却未获更优延迟而缺乏声明弹性精度的激励；引入“有效显存折算信用 + 延迟回馈”机制可同时提升 Jain 公平性指数与所有参与租户的帕累托效用。

#### 2. 关键洞察与系统机制草图
* **关键技术洞察**：现有 KV 压缩与驱逐系统将“压缩决策”视为租户无关的全局优化——CAKE [qin2025cake] 优化单请求层间预算、CacheGen [liu2024cachegen] 和 HACK [zhang2025hack] 优化传输带宽与解码反量化、EVICPRESS [feng2025evicpress] 与 KVServe [liu2026kvserve] 优化全局均值质量-延迟效用。然而在真实多租户生产中，不同租户对相同 4-bit 量化或 50% token 驱逐的敏感度天差地别，且不同压缩方法在单批次混跑时还引入严重的**异构页布局与反量化算子碎片**。
* **系统架构草图（三层异构压缩-配额协同控制）**：
  1. **租户精度契约与轻量敏感度画像器（Tenant Sensitivity & Pareto Profiler）**：面向每类模型架构离线蒸馏离散压缩档位集合 $\mathcal{K} = \{\text{FP16}, \text{FP8/INT8}, \text{INT4-Group}, \text{Layer-Sparse+INT4}\}$（借鉴 KVServe [liu2026kvserve] 贝叶斯 3D 帕累托蒸馏与 CAKE [qin2025cake] 层注意力熵特征），形成“（任务类别/租户契约 $\epsilon_u^{\text{acc}}$，层索引，压缩档位）$\to$ 质量退化置信上界与压缩比”查表；在线阶段结合前缀注意力熵与上下文长度动态微调单块敏感度等级。
  2. **多租户约束边际效用分配器（Constrained Multi-Tenant Compression-Eviction Allocator）**：在 HBM 容量与每租户公平配额约束下，求解受租户硬精度底线 $\Delta\text{Acc}(u, \kappa_{u,b}) \le \epsilon_u^{\text{acc}}$ 约束的快速边际效用调度问题：当 HBM 压力触发时，优先对容忍租户的非活跃/远距离 KV 块就地降档压缩（替代将其或邻居高敏块驱逐至慢速 DRAM/SSD），并按释放的等效 HBM 页数向该租户返还调度优先级或配额信用，实现帕累托共赢。
  3. **算子对齐的异构压缩页管理与反量化护栏（Kernel-Aligned Page Layout & Overhead Guard）**：避免在单次注意力算子内混排过多任意位宽导致 CUDA 分支发散与带宽浪费，采用**按压缩档位分组的齐次分页池（homogeneous-tier paged pools）**（例如仅维护无损 FP16/FP8 页池与低位宽量化/稀疏页池两类对齐布局，复用现有高速融合反量化/分页注意力内核），并基于屋顶线模型校验反量化开销是否触及同批活跃租户的 ITL SLO 红线，必要时自动回退至主机卸载或高档位存储。

#### 3. 与最近 2025–2026 核验工作的差异化定位
* 对比 **EVICPRESS（arXiv preprint 2025）[feng2025evicpress]** 与 **KVServe（ACM SIGCOMM 2026）[liu2026kvserve]**：EVICPRESS 首次在多级存储中联合优化上下文敏感度压缩与驱逐，KVServe 构建了面向分离式服务的 3D 帕累托离线蒸馏与在线 bandit 控制器；但两者均以全局平均质量/延迟为目标，未建模**多租户硬精度契约隔离（每租户 $\epsilon_u^{\text{acc}}$ 下界）**、**压缩红利的跨租户公平计费分配**以及**批内异构压缩页对并发租户 ITL 尾延迟的干扰**。
* 对比 **CAKE（ICLR 2025）[qin2025cake]**、**IMPRESS（USENIX FAST 2025）[chen2025impress]**、**CacheGen（ACM SIGCOMM 2024）[liu2024cachegen]** 与 **HACK（ACM SIGCOMM 2025）[zhang2025hack]**：上述工作分别在单请求层预算、SSD 重要 token 筛选、网络流式编码与压缩域同态计算上推进了底层压缩算法边界；D3 并不重复发明单一压缩算子，而是将成熟压缩档位组织为受多租户 SLA/公平契约治理的资源分配原语。

#### 4. 边界条件、假设、潜在失效场景与系统权衡
* **核心假设**：（1）共享集群中同时存在可容忍一定有损压缩的租户与强无损需求租户，且存在真实语义负载可供离线/在线标定质量边界；（2）HBM 容量或跨层传输带宽为当前系统主瓶颈（长上下文或高并发多轮负载）。
* **潜在失效场景**：
  1. **分布外任务的质量漂移**：离线标定的任务敏感度曲线在面对分布外提示（例如表面看似摘要任务但内含隐蔽精准数字抽取）时可能低估精度损失，触发契约违约；
  2. **硬件原生低精度化压缩套利空间**：当推理平台默认全面采用 FP8 KV 缓存甚至 DeepSeek MLA 类极紧凑潜在状态架构时，进一步做 INT4/稀疏压缩的显存边际收益收窄，而反量化延迟占比上升；
  3. **异构批内计算碎片**：若同批次内混杂多种压缩格式导致不得不拆批执行注意力算子，反而可能拉高并发租户 ITL。
* **系统权衡**：压缩档位数量越多，理论显存利用率越精细，但页池碎片与内核维护开销随之剧增；保守的精度置信上界保障零违约，却压缩了可释放的 HBM 空间。因此实验评测**严禁仅使用匿名哈希轨迹**，必须叠加真实语义语料（`LMSYS-Chat-1M`、`ToolBench` 与代码/长文基准）进行严格的分租户精度回归检验。

#### 5. 适配顶会方向、硬件/工程门槛与风险分级
* **适配顶会**：MLSys / USENIX OSDI / USENIX NSDI / ACM SIGCOMM / ICLR（系统与算法交叉方向）。
* **硬件与工程门槛**：**单机 1–4 张 GPU（A100/H100）即可完整验证**；算法评估需运行多任务语义精度基准（开销可控），系统原型需在 vLLM/SGLang 中适配齐次分层压缩页池与量化/反量化注意力内核（优先复用 Triton / FlashInfer 已有 FP8/INT4 KV 算子以降低 CUDA 工程成本）。
* **风险分级**：硬件门槛 **低**；工程复杂度 **中高**（涉及底层分页显存张量布局与量化算子对接）；学术风险 **中等**（须防范与 EVICPRESS / KVServe 边界重叠，核心区分度必须牢牢锚定在“多租户硬精度底线隔离 + 公平显存信用分配 + 异构压缩批内 ITL 无干扰”三点）。

---

### D4: Contention-Isolated Disaggregated PD KV Pooling（PD 分离池化下的争用隔离） {#d4}

#### 1. 核心研究问题与可证伪假设
* **核心研究问题（RQ）**：在大规模 Prefill–Decode（PD）分离且共享分布式 DRAM/SSD/RDMA KV 缓存池的多租户集群中，如何对**延迟敏感的在途 `P→D` KV 交接流**与**多租户并发的 `Pool↔P/D` 历史前缀存取流**实施双平面带宽与池容量争用隔离，并构建公平的过载准入与拥塞回退闭环，以消除多租户并发突发（如多步 Agent 同步唤醒）下的尾延迟雪崩？
* **可证伪假设**：
  * **$H_{4.1}$（双平面网络/存储争用隔离假设）**：在无隔离的 PD 分离共享池（如基线 Mooncake 架构 [qin2025mooncake]）中，高并发长上下文或重度前缀读写租户会同时抢占存储网卡与 RDMA 计算网卡，令并发交互式租户的 `P→D` KV 交接 P99 延迟膨胀 $\ge 2\times$–$3\times$；通过分离 `P→D` 高优交接流与背景前缀读写流并按租户加权公平调度双路径 I/O（含 `Storage→P` 与 `Storage→D→P`），可将交互租户的 `P→D` P99 延迟膨胀压低至 $\lt 1.25\times$。
  * **$H_{4.2}$（公平早期准入与拥塞回退假设）**：相比 Mooncake 租户无感的全局预测式早期拒绝 [qin2025mooncake]，引入租户权重与历史拒绝率感知的公平早期准入，并在单租户实得 RDMA/池带宽跌破 $B_{\min}(T)$ 时动态切换至压缩传输或局部重算，可将过载期最差合规租户 SLO 达成率提升 $\ge 30\%$ 以上。

#### 2. 关键洞察与系统机制草图
* **关键技术洞察**：PD 分离架构（Mooncake [qin2025mooncake]、DualPath [wu2026dualpath]、PolarKV [zhang2026polarkv]）消除了单卡内 Prefill 与 Decode 的算力干扰，却把多租户争用从单卡 HBM 转移并放大到了**集群网络与分布式 KV 池**——两类语义截然不同的流量（必须即时完成的请求内 `P→D` 活跃 KV 交接，以及可容忍一定排队或可退化重算的跨请求历史前缀读写）共享同一组 RDMA NIC、交换机端口与远端 DRAM/SSD 分片；加之多步 Agent 租户在工具调用结束后呈现同步突发恢复，极易诱发存储网与 RDMA 网的级联拥塞与延迟命中（delay hits）风暴。
* **系统架构草图（三层 PD 池争用隔离平面）**：
  1. **双平面流量隔离与加权双路径 I/O 调度（Dual-Plane Bandwidth & Path Isolation）**：在 RDMA 传输引擎（如 Mooncake Transfer Engine / NVIDIA NIXL）上划分独立流量等级（QoS Traffic Class / 独立 QP 与发包整形）：为活跃请求 `P→D` 交接分配严格优先与保底带宽切片；对跨请求 `Pool↔P/D` 历史前缀拉取与异步写回实施按租户权重 $w_u$ 的分布式加权公平限速，并将 DualPath [wu2026dualpath] 的 `Storage→D→RDMA→P` 闲置带宽收割扩展为**租户公平感知双路径调度**（防止单一大流量租户独占全部 Decode 侧闲置存储 NIC）。
  2. **两级隔离分布式 KV 池配额与跨节点延迟命中合并（Two-Zone Pool Quota & Coalescing）**：在共享分布式 KV 池（DRAM/SSD/云存储）中逻辑划定“在途交接缓冲保护区（不可被持久化冷缓存挤占）”与“多租户持久化前缀区”，对后者施加同步写入前校验 + 异步按比例回收结合的硬/弹性配额（弥补 Mooncake Store 与 Tair KVCM 异步高水位回收在突发期的滞后），并将 Strata [xie2026strata] 的单机 delay-hit 合并推广至集群级多租户共享前缀读合并。
  3. **租户公平早期准入与拥塞驱动动态回退（Fair Early Admission & Congestion Fallback）**：重构全局调度器过载控制——按租户权重与实时 SLO 裕度优先保留合规高优租户的准入资格，仅对超额突发或低优先级批处理租户触发降级/早期拒绝；同时持续监测各租户有效池读取带宽 $b_{u,\text{pool}}(t)$，一旦跨节点拥塞令 $b_{u,\text{pool}}(t) \lt B_{\min}(T)$，立即按租户策略切换为流式压缩读取（对接 KVServe [liu2026kvserve] 档位）或直接于空闲 Prefill 节点执行本地重算。

#### 3. 与最近 2025–2026 核验工作的差异化定位
* 对比 **Mooncake（USENIX FAST 2025）[qin2025mooncake]** 与 **MemServe（arXiv preprint 2024）[hu2024memserve]**：Mooncake 奠定了 KVCache 中心化 PD 分离架构与预测式早期拒绝，MemServe 统一了请求内 P/D 传输与跨请求弹性内存池；但二者均未隔离 `P→D` 交接流与历史池存取流之间的多租户网络/存储争用，且早拒机制对租户权重无感。
* 对比 **DualPath（ACM SIGCOMM 2026）[wu2026dualpath]** 与 **PolarKV（VLDB 2026）[zhang2026polarkv]**：DualPath 针对 Agent 负载破解了 Prefill 与 Decode 存储 NIC 的物理带宽不对称，PolarKV 在公有云下优化了本地分层与全局服务的跨节点流量成本；两者均以集群聚合吞吐或云成本为优化目标，未解决多租户并发争抢双路径带宽与共享池配额时的公平隔离与噪声邻居尾延迟问题。
* 对比 **SYMPHONY（USENIX NSDI 2026）[agarwal2026symphony]** 与 **Llumnix（USENIX OSDI 2024）[sun2024llumnix]**：Llumnix 与 SYMPHONY 聚焦请求级跨实例热迁移与离路径预取迁移，未直接治理 PD 分离池内双平面 RDMA/存储带宽争用与公平准入控制；D4 可与二者的状态解耦机制互补结合。

#### 4. 边界条件、假设、潜在失效场景与系统权衡
* **核心假设**：部署形态为中大规模 PD 分离集群（至少多台多卡节点 + 共享 RDMA/NVMe 池），且工作负载具备高长上下文占比或高前缀复用率，使网络与存储 I/O 成为与 GPU 算力并列的显性瓶颈。
* **潜在失效场景**：
  1. **超额配置的高速网络集群**：若集群配备严重富余的 400G/800G InfiniBand 专用网且多租户并发规模较小，`P→D` 与 `Pool↔P` 争用可能极轻，导致隔离收益不显著；
  2. **RDMA 硬件 QoS 特性异构性**：RoCEv2 环境下流控（PFC/ECN）与优先级队列配置不当可能引入队头阻塞或死锁风险，需在用户态传输层（软件 pacing）与硬件队列间谨慎协同；
  3. **全局元数据协调扩展瓶颈**：同步准入配额校验若集中于单点 Master，在每秒数万次块读写的高并发集群下可能成为新的尾延迟源，必须通过租户租约（quota lease）与分片协调分摊控制面开销。
* **系统权衡**：为 `P→D` 交接保留严格带宽与缓冲保护区，在非高峰期可能降低背景持久化缓存写回速度，进而略微影响跨轮次冷命中率；拥塞回退为本地重算可止住存储网雪崩，却会将压力瞬间转移至 Prefill GPU 算力队列，需防止算力与网络间的振荡切换（ping-pong oscillation）。

#### 5. 适配顶会方向、硬件/工程门槛与风险分级
* **适配顶会**：USENIX NSDI / ACM SIGCOMM / USENIX FAST / USENIX OSDI / ACM SOSP。
* **硬件与工程门槛**：**完整真实系统评测强依赖多机 RDMA（InfiniBand / RoCE）多卡 GPU 集群**（建议至少 2–4 台 8 卡节点以真实复现 P/D 独立池与双路径存储 NIC 瓶颈）；若研究初期仅有单机多卡环境，需先借助 `LLMServingSim 2.0`（集成 ASTRA-Sim 网络仿真后端）与单机多进程/模拟网络限速开展机理验证，再申请集群机时做最终真机实测。
* **风险分级**：硬件门槛 **高**；工程复杂度 **高**（涉及 PD 分离引擎、Mooncake/NIXL 传输引擎改造与网络 QoS/调度器协同）；学术回报 **高**（直击 2026 年大规模推理集群最核心的工业级痛点，若具备真机 RDMA 集群条件则系统说服力极强）。

---

### 5.5 D1–D4 候选选题综合决策矩阵

研究者可根据现有 GPU 集群条件、时间周期与团队技术栈，对照下表锁定首阶段主攻方向：

| 评估维度 | **D1 路由与分级配额协同** | **D2 侧信道有界安全共享** | **D3 SLO 与敏感度异构压缩** | **D4 PD 分离池化争用隔离** |
| :--- | :--- | :--- | :--- | :--- |
| **最低可行硬件条件** | 单机 4–8 卡 GPU + 大内存 + NVMe SSD（多副本模拟集群） | 单机 1–4 卡 GPU（硬件门槛最低） | 单机 1–4 卡 GPU（需跑语义精度基准） | 多机 RDMA（IB/RoCE）GPU 集群（早期可辅以 `LLMServingSim 2.0`） |
| **核心技术栈要求** | 调度算法、路由控制平面、引擎块池与分级卸载钩子 | 侧信道攻击复现、信息论/统计泄露界建模、哈希与轻量混淆 | KV 量化/稀疏算子、多任务精度评测、约束资源分配优化 | 分布式系统、RDMA 传输引擎（Mooncake/NIXL）、PD 分离调度 |
| **引擎侵入度与维护负担** | **中低**（主要基于 Router + KVConnector + 少量 BlockPool 补丁） | **中低**（块哈希链切分 + 权限域控制 + 轻量延时/混淆层） | **中高**（涉及异构压缩分页布局与量化注意力算子适配） | **高**（跨引擎 PD 编排 + 传输层 QoS/双路径 + 全局池元数据） |
| **适配主力顶会** | OSDI / SOSP / NSDI / EuroSys / ASPLOS / SIGMOD | USENIX Security / NDSS / IEEE S&P / CCS / OSDI | MLSys / OSDI / NSDI / SIGCOMM / ICLR | NSDI / SIGCOMM / FAST / OSDI / SOSP |
| **2026 顶会撞车风险** | **中等**（单点路由/公平已密集，必须做实三层闭环差异化） | **较低**（攻击刚爆发，形式化有界共享与抗 HijackKV 防御留白大） | **中等**（EVICPRESS/KVServe 已先行，须严扣多租户硬精度底线与公平） | **中低**（工业痛点极强，多机真机门槛天然过滤部分竞争者） |
| **预期首稿周期** | 4–6 个月 | 3–5 个月 | 4–6 个月 | 6–9 个月 |
| **选型建议** | **通用首选**：具备单机 4–8 卡且偏系统调度背景时的最稳健切入点 | **快速差异化首选**：GPU 有限或具备安全×系统交叉背景时性价比最高 | **ML-Systems 首选**：擅长量化/注意力内核与精度-效率协同优化时选用 | **大集群重磅首选**：手握多机 RDMA 集群及 Mooncake/Dynamo 运维经验时优先冲击 |

---

## 6. 12 周研究初期执行与实验推进方案 {#execution-plan}

> **交互演示直达**：[P11 20 个轨迹与评测协议](/slides/multi-tenant-kvcache/#s11) · [P15 12 周路线与 E1–E4 证伪门控](/slides/multi-tenant-kvcache/#s15)

为避免“尚未证实瓶颈真实存在即盲目大改推理引擎”的常见研究陷阱，本方案采用**“先轨迹刻画 $\to$ 再实证证伪定型 $\to$ 再低侵入原型构建 $\to$ 最后标准化全维评测”**的四阶段推进路径。总体研究推进与实验验证脉络如下图所示：

![多租户 KV 缓存研究推进与实验验证路径](/img/mt-kvcache-roadmap.svg)

---

### Stage 1（第 1–2 周）：基线环境搭建与真实生产轨迹特征化

**阶段目标**：跑通主流开源基线栈与轨迹重放工具链，定量摸清真实生产轨迹的复用结构、突发性与目标硬件的真实带宽-重算交叉点 $B_{\min}(T)$。

1. **基线软件栈与仿真工具部署（第 1 周）**：
   * **单机与分级引擎基线**：部署 `vLLM`（启用 V1 `Automatic Prefix Caching`、`cache_salt` 与 `OffloadingConnector`/`MultiConnector`）及 `SGLang`（启用 `RadixAttention`、`HiCache` L1/L2/L3 与 `sgl-router`）。
   * **外部 KV 中间件与控制平面基线**：按目标方向挂载 `LMCache`（含 2026 MP-Coordinator 与 `/quota` API）、`Mooncake`（Transfer Engine + Mooncake Store `LogicalObjectId` 与 `/api/v1/tenant_quotas`），以及路由基准 `vLLM Router` / `ByteDance AIBrix` / `llm-d`（EPP）。
   * **重放与仿真工具链**：部署 `Blitz Trace Replayer`（高性能 Rust 匿名块哈希重放）、`NVIDIA AIPerf`（支持 Mooncake 块哈希与 BurstGPT 流式压测及 t-digest 尾分位）、`SGLang Benchmark Suite & SGLang Simulator`（低成本 CPU 轨迹预测），以及用于大规模拓扑外推的 `Vidur` 与 `LLMServingSim 2.0`。
2. **真实生产轨迹特征化与多租户混合工作负载组装（第 2 周）**：
   * 鉴于现有公开数据集中尚无单一轨迹同时包含商业云显式 `tenant_id`、SLA 等级、细粒度前缀哈希、原始语义文本与真实突发到达时间（详见配套 [4 周学习与轨迹实操路线](/posts/multi-tenant-kvcache-learning-roadmap/#stage-04)），采用**可复现组合构造协议**并公开全部构造脚本与随机种子：
     * **前缀复用与多轮树状结构**：以 `Alibaba Qwen-Bailian Production KV Cache Trace`（16-token 加盐 SipHash，天然分出 To-C 对话、To-B API、Thinking 长思考与 Coder 代码四类业务子集）和 `Mooncake / Kimi FAST'25 Production KV Cache Trace`（512-token 块哈希，含 `conversation_trace` 与 `toolagent_trace`）作为核心前缀访问源；将不同业务子集或独立前缀子树聚类显式映射为逻辑租户，并在实验假设中透明声明。
     * **多租户突发到达与客户端漂移**：引入 `Alibaba ServeGen`（`ClientPool` 客户端级突发变异系数 CV 与分布漂移参数）与 `BurstGPT (v2.0)`（极端并发突发曲线）驱动各租户到达流，避免纯泊松到达低估突发抢占。
     * **集群级多租户宏观测度参考**：分析 `Alibaba xMaaS Cluster Trace`（`cluster-trace-v2026-maas`，覆盖 10 万+ GPU 与约 30 万 `app_id`）的在线/离线占比、GPU 显存分配率与 PD 角色分布，校准多租户流量配比与集群规模参数。
     * **语义精度回归语料**（D2 敏感度与 D3 精度评测必需）：接入 `LMSYS-Chat-1M`（真实多轮对话原文本）与 `ToolBench (ToolLLM)`（16,000+ API 多步工具模板前缀）。
3. **第 2 周末产出检查点**：
   * 产出《硬件屋顶线与 $B_{\min}(T)$ 实测报告》：在目标 GPU（如 Llama-3-8B / Qwen2.5-14B / Llama-3-70B 或 MoE 模型）上实测不同上下文长度 $T \in \{4\text{K}, 16\text{K}, 32\text{K}, 64\text{K}\}$ 的 $t_{\text{recomp}}(T)$ 与不同并发数 $C \in \{1, 4, 8, 16\}$ 下 PCIe DRAM / NVMe SSD / RDMA 的有效吞吐 $B_{\text{eff}}(C)$，绘制目标测试床的实测盈亏平衡曲线。
   * 产出《轨迹工作集与复用特征分析》：量化各子集前缀命中率随缓存容量变化曲线、单轮 vs. 多轮复用占比及 Agent 工具暂停间隔分布。

---

### Stage 2（第 3–4 周）：动机性实证实验与假设证伪判据（Go/No-Go 门控）

**阶段目标**：在编写任何重型原型代码之前，用 2 周时间在未改造的开源基线上运行四组受控动机实验（E1–E4），依据**预设量化证伪判据**决定立项方向与问题权重。

| 诊断实验 | 对应选题 | 实验配置与受控变量 | 核心观测指标 | 预设假设证伪判据（Falsification Gate） |
| :--- | :---: | :--- | :--- | :--- |
| **E1：噪声邻居扫描污染与路由盲区测量** | **D1** | 混部交互受害租户（Qwen-Bailian To-C/Coder）+ Agent 租户（Mooncake `toolagent_trace`）+ 突发扫描噪声租户（高唯一提示比例，由 ServeGen/BurstGPT 驱动），运行于 `vLLM`+`LMCache` 与 `SGLang HiCache`+`sgl-router` | 受害租户 $\rho_{\text{NN}}$（P99 TTFT / P99 ITL）、命中率保持率 $\eta_u$、跨租户驱逐溢出率、路由预测命中与实测命中偏差、并发卸载延迟是否反超 $t_{\text{recomp}}$ | 若在 75%–90% 稳态 HBM 负载与真实突发下，默认全局 LRU + 缓存路由的受害租户 $\rho_{\text{NN}} \lt 1.3\times$ 且 $\eta_u \gt 0.85$，且卸载带宽从未跌破 $B_{\min}(T)$，则 D1 动机不足，应收缩问题域或转向其他方向 |
| **E2：`cache_salt` 隔离代价与侧信道可区分度测量** | **D2** | 在共享系统提示/工具模板占比 10%–60% 的多租户负载（ToolBench + Qwen-Bailian 结构）上对比全局 APC 与全量 `cache_salt`；在高并发批处理噪声下复现块级 TTFT 探测实验（PROMPTPEEK 范式 [wu2025promptpeek]） | 全量 `cache_salt` 引发的 HBM 膨胀率、TTFT 增量与 Goodput 降幅；并发噪声下攻击者区分命中/未命中的 ROC-AUC 与单块恢复所需探测次数 | 若全量 `cache_salt` 导致的 Goodput/TTFT 损失 $\lt 10\%$（说明跨租户公共前缀价值有限），或常规高并发连续批处理噪声本身已使攻击者区分优势趋近随机猜测（ROC-AUC $\lt 0.60$），则 D2 实用紧迫性被证伪 |
| **E3：异构精度租户混部压缩-驱逐效用探索** | **D3** | 在受限 HBM 下混部精度敏感租户（代码/精准检索）与精度容忍租户（LMSYS-Chat-1M 摘要/对话），对比全量 FP16+SSD 卸载、统一 INT4/稀疏压缩与理论分层选择性压缩上界 | 统一压缩下敏感租户精度退化量；仅压缩容忍租户冷/中层块释放的 HBM 占比、对敏感租户 TTFT 的间接改善幅度及反量化耗时占比 | 若仅压缩容忍租户所释放的 HBM 无法为敏感租户或整体带来 $\ge 20\%$ 的 Goodput/TTFT 改善，或异构量化页引入的内核拆批/反量化延迟抵消 $\gt 50\%$ 的访存收益，则 D3 系统收益被证伪 |
| **E4：PD 分离池双平面带宽争用与早拒不公测量** | **D4** | 在 PD 分离集群（`vLLM`/`SGLang` + `Mooncake` 或 `LLMServingSim 2.0` 网络仿真）下注入交互式短请求与高频长上下文 Agent 批量拉取流量，逐步提升并发度至接近 NIC 饱和 | 背景池拉取加剧时活跃 `P→D` 交接 P99 延迟膨胀倍数；过载期各租户早期拒绝率差异；Prefill 与 Decode 存储 NIC 利用率偏斜比 | 若在代表性多租户突发下，`P→D` 活跃交接 P99 延迟膨胀始终 $\lt 15\%$（如网络硬件严重过配）且无明显租户间拒绝率偏斜，则 D4 的争用瓶颈在目标硬件拓扑下不显著 |

**第 4 周末关键里程碑（选题锁定评审）**：汇总 E1–E4 定量日志，淘汰被证伪或增益边际过窄的分支，正式锁定 **1 个主攻方向**并冻结系统设计规格说明书（Design Doc）。

---

### Stage 3（第 5–9 周）：低侵入原型架构与引擎集成钩子实现

**阶段目标**：完成选定方向的端到端可运行原型，核心工程原则是**最小化对上游快速演进推理引擎（vLLM/SGLang）的分叉维护债务（Fork Maintenance Overhead）**，优先采用解耦插件与轻量外科手术式钩子。

#### 3.1 分层低侵入集成架构（Hook Map）
1. **L7 路由与全局控制平面钩子（零引擎内核侵入）**：
   * 依托 `sgl-router`、`vLLM Router` 或 `llm-d` Envoy `ext-proc` EPP 实现可插拔路由与准入策略模块，通过轻量异步遥测接口（每 10–50 ms 采集每租户 HBM 占用、L2 队列深度、驱逐计数与实测有效带宽）驱动决策，严格控制单次路由计算延迟 $\lt 1\text{–}2\text{ ms}$。
2. **存储卸载与传输连接器钩子（标准化 Connector API）**：
   * 优先基于 `vLLM V1 KVConnector`（`OffloadingConnector` / `MultiConnector`）、`SGLang HiCache` 后端接口、`LMCache` MP-Coordinator 插件或 `Mooncake` Transfer Engine 封装层实现：
     * D1：争用感知卸载门控、每租户 I/O 令牌桶与重算回退判定；
     * D2：域级持久化轻量混淆读写封装；
     * D3：按压缩档位路由的分级对象读写与元数据标签透传；
     * D4：独立 QP/流量类划分与软件 pacing 速率控制。
3. **引擎内部最小外科手术补丁（严格控制 $\lt 500\text{–}800$ LOC）**：
   * 仅在 Connector/Router 无法触及的引擎内部热路径做最小侵入改造：
     * **块池驱逐钩子（D1/D3）**：在 `BlockPool` / `RadixTree` 释放路径中插入租户保底配额检查与防扫描/按档位驱逐策略，避免改动注意力调度主循环；
     * **切分哈希链钩子（D2）**：在前缀块哈希计算中注入信任偏移 $k^*$，区分 `Global-RO` 哈希与固定长度租户加盐哈希，并增加只读共享块写入权限拦截；
     * **齐次压缩页池钩子（D3）**：将分页显存池划分为 2–3 类齐次精度页池并复用已有 Triton/FlashInfer 量化注意力内核，仅在剖析证实为瓶颈时才编写定制融合内核。
4. **大规模外推仿真镜像**：将控制平面核心策略逻辑以同一份 Python/Rust 接口接入 `sglang-simulator` 或 `LLMServingSim 2.0`，支持在真机 4–8 卡验证机理之后，于 64–256 GPU 规模下检验多租户集群扩展性。

#### 3.2 第 5–9 周逐周里程碑
* **第 5 周**：冻结接口定义（Telemetry Schema、Quota/Security/Compression Policy API），在纯仿真器上完成算法闭环单元测试与边界条件（死锁、饥饿、除零、突发振荡）验证。
* **第 6–7 周**：完成引擎最小补丁、Connector 插件与控制平面集成；打通单节点与多副本端到端推理链路。
* **第 8 周**：运行 24 小时稳定性压测与性能剖析（Nsight Systems / PyTorch Profiler / Rust flamegraph），确保控制面与元数据结构引入的额外 CPU/GPU 开销处于可忽略区间（例如决策开销 $\lt 1\text{–}2\text{ ms}$，元数据显存开销 $\lt 1\%$）。
* **第 9 周**：修复并发锁争用、异步驱逐竞态与连接器命名空间透传一致性缺陷，完成超参数鲁棒性扫频并**冻结原型代码版本**进入正式评测。

---

### Stage 4（第 10–12 周）：标准化评测协议、消融清单与效度威胁分析

**阶段目标**：按照系统顶会可复现标准完成端到端对比实验、组件消融、敏感度扫频与微基准剖析，并坦诚界定实验效度威胁。

#### 4.1 四类强制对照基线体系
无论最终锁定 D1–D4 中哪一方向，实验均必须覆盖以下四层基线以完整刻画帕累托边界：
1. **无隔离共享上限基线（Performance Upper-Bound Reference）**：全局共享 APC / RadixTree + 全局 LRU + 无隔离缓存亲和路由（反映不考虑多租户隔离时的聚合效率参考）。
2. **严格静态隔离上限基线（Isolation Upper-Bound Reference）**：静态副本/显存硬分区 + 全量每租户 `cache_salt` 硬隔离（D4 对应静态独立 PD 池切分），反映最高隔离度下的容量与复用代价。
3. **方向专属 SOTA 学术与开源代表基线**：
   * *D1*：VTC [sheng2024vtc] 风格令牌公平调度、FairCache [bai2026faircache] 风格缓存公平驱逐、LMetric [zhang2026lmetric] / CacheSched [huang2026cachesched] 风格路由、`vLLM`+`LMCache` 软 `/quota`、`SGLang HiCache`+`sgl-router`。
   * *D2*：全量 `cache_salt`、CacheSolidarity [pennas2026cachesolidarity] 风格异常监控选择性隔离、SafeKV [chu2025safekv] 风格异步敏感度隔离、KV-Cloak [luo2026kvcloak] 持久化混淆。
   * *D3*：统一 FP16 + 分级卸载、统一 INT4/FP8 KV 量化、CAKE [qin2025cake] 风格层自适应驱逐、EVICPRESS [feng2025evicpress] 风格全局均值压缩-驱逐。
   * *D4*：Mooncake [qin2025mooncake] 全局池 + 租户无感早拒基线、DualPath [wu2026dualpath] 风格无隔离双路径路由、静态租户带宽/池切分。
4. **所提系统的多工作点帕累托曲线**：扫频关键权衡旋钮（如 D1 保底配额比 $\alpha$、D2 泄露上界 $\varepsilon_{\text{leak}}$、D3 精度容忍档位 $\epsilon_u^{\text{acc}}$、D4 交接保护带宽占比），绘制“效率 vs. 隔离/安全/精度”连续前沿曲线而非单一柱状图。

#### 4.2 标准化混合多租户工作负载组合与执行纪律
* **W1（交互式 + 扫描型噪声混部）**：Qwen-Bailian To-C/Coder 高复用子集（严格 TTFT/ITL SLO）+ ServeGen/BurstGPT 突发驱动的唯一长提示扫描流（宽松 SLO），重点检验 $\rho_{\text{NN}}$ 与命中率保持率 $\eta_u$。
* **W2（多租户多轮 Agentic 工作流）**：Mooncake `toolagent_trace` + Qwen-Bailian Thinking/To-B 多轮会话树，注入异构工具调用暂停时长，检验跨轮次复用、TTL 公平性与工作流端到端完成时间。
* **W3（公共前缀 + 私有上下文混合安全负载）**：ToolBench 共享系统提示/工具定义前缀 + 租户私有输入后缀，重点检验 D2 信任边界切分收益与抗 PROMPTPEEK/HijackKV 能力。
* **W4（异构精度敏感度混合负载）**：精度敏感任务（代码/数学/精准长文档检索）与容忍任务（LMSYS-Chat-1M 对话/摘要）共置，作为 D3 强制精度-效率联合评测基准。
* **严格评测纪律**：全部在线压测必须采用**开环（open-loop）精确时间戳重放**以防闭环生成器掩盖排队延迟（coordinated omission）；流式推理必须开启逐 token streaming 以准确记录真实 ITL；显式区分冷启动预热窗口、稳态统计窗口与受控突发注入窗口；每组配置至少运行 **3 组独立随机种子**并报告均值与离散度/置信区间。

#### 4.3 三维核心评测指标体系
* **服务效能主指标（Primary Serving）**：分租户档位及最差租户 SLO 达成率（Worst-Tenant SLO Attainment）、Goodput（满足全部 SLO 的有效 req/s 与 tok/s）、P50/P95/P99 TTFT、P95/P99 ITL、多轮 Agent 端到端完成时间（Workflow E2E）。
* **多租户公平与隔离指标（Fairness & Isolation）**：Jain 公平性指数 $J(x)$、加权服务速率偏差（VTC 范式 [sheng2024vtc]）、最大最小减速比（Max-Min Slowdown）、噪声邻居尾延迟退化比 $\rho_{\text{NN}}$、单租户命中率保持率 $\eta_u$、跨租户驱逐溢出率；以及方向专属指标——攻击者区分优势/重建成功率与投毒成功率（D2）、分租户任务准确率/F1/Pass@1 退化量（D3）、`P→D` 交接尾延迟膨胀与分租户早期拒绝率（D4）。
* **存储与系统开销指标（Storage & System Efficiency）**：按 L1（HBM）/ L2（DRAM）/ L3（SSD/RDMA）拆分的分级命中率、有效 HBM 利用率、抢占与重算浪费率、PCIe/SSD/RDMA 写放大比、控制面单次调度决策耗时与元数据内存占用。

#### 4.4 消融实验与微基准核查清单
* **逐模块消融（Component Ablation）**：依次关闭原型中的每一核心组件（如 D1 关闭 HBM 保底配额 / 关闭 $B_{\min}$ 卸载门控 / 关闭路由驱逐反馈；D2 关闭只读来源绑定 / 关闭时序泄露分桶；D3 关闭异构精度分层 / 关闭显存信用公平回馈；D4 关闭双平面流量隔离 / 关闭公平早拒），量化各模块边际贡献。
* **关键参数与架构敏感度扫频**：
  * 租户规模 $U \in \{4, 16, 64\}$ 与权重偏斜度；
  * 突发强度（ServeGen 客户端 CV 与噪声流量占比）；
  * HBM 容量与活跃工作集比例；
  * 模型架构横评：至少覆盖 **Dense GQA**（如 Llama-3-8B / 70B 级）与 **Sparse MoE**（较低 $N_{\text{active}}$ 推高 $B_{\min}(T)$，显著改变卸载-重算边界），验证结论不局限于单一模型结构。
* **系统微基准（Microbenchmarks）**：单次调度/路由/配额判定 P99 延迟、高并发下元数据结构锁争用、突发租户上下线时的配额收敛时间、混淆或反量化内核单步延迟占比。

#### 4.5 效度威胁分析（Threats to Validity）
1. **构念效度（Construct Validity）**：公开生产 KV 轨迹（Qwen-Bailian、Mooncake）因隐私合规均剥离了真实商业账户 `tenant_id`，通过业务子集或前缀子树聚类构造逻辑租户虽符合当前学术界通行做法，但仍可能与真实商业计费租户的相关性结构存在偏差；此外，`Blitz Trace Replayer` 重构的匿名块哈希提示不含真实语义，因此凡涉及有损压缩或内容敏感度分类的实验（D3、D2）必须以真实语义数据集补充验证。
2. **内部效度（Internal Validity）**：vLLM、SGLang 与 LMCache 迭代迅速，跨版本默认参数（如分块 prefill 大小、块大小 $B_{\text{tok}}$、异步调度开关）差异可能放大或掩盖对比收益，须在实验仓库中锁定全部基线与原型的精确 Git Commit SHA、容器镜像与启动配置，并严格核验预热时长足以进入缓存稳态。
3. **外部效度（External Validity）**：单机多卡 PCIe 服务器上的带宽-重算交叉点无法直接等同于 NVLink-C2C（GH200/GB200）、CXL 3.0 交换机或 400G InfiniBand 多机集群的绝对数值；对于 D4 类分布式池化研究，若初期采用单机模拟或 `LLMServingSim 2.0` 外推，必须在论文中显式说明硬件外推边界，并争取在投稿前补齐至少小规模多机 RDMA 实测校准。

---

### 快捷返回

- **打开 15 页全屏交互式研究立项演示**：[多租户 KV 缓存管理优化交互演示 ↗](/slides/multi-tenant-kvcache/)
- **查看 4 周英文先修、60 篇分级阅读与代码/轨迹实操路线**：[4 周入门与文献精读路线](/posts/multi-tenant-kvcache-learning-roadmap/)
- **查看演示导航总览与深链 JSON 接口**：[15 页演示总览页](/posts/multi-tenant-kvcache-slides/) · [`slides.json`](/slides/multi-tenant-kvcache/slides.json)
