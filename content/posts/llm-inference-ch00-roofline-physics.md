---
title: "LLM 高效推理精读（一）：物理瓶颈、Roofline 模型与全栈因果链（P01–P03）"
date: 2026-12-06T10:00:00+08:00
description: "逐页拆解 PPT 第 01–03 页：端到端推理延迟拆解方程、Prefill 与 Decode 在 Roofline 物理拐点两侧的非对称硬件约束、70B 模型定量算例，以及全栈五层因果演化主线。"
tags: ["LLM推理", "Roofline模型", "Prefill与Decode", "分章精读"]
series: ["LLM 高效推理 PPT 分章精读"]
math: true
ShowToc: true
TocOpen: true
---

> **系列导航**：[← 返回演示文稿总览](/posts/llm-inference-interactive-slides/) ｜ [打开交互演示对应章节（P01–P03）](/slides/llm-inference/#s1) ｜ [配套先修路线（Stage 03 · 体系结构与 Roofline）](/posts/llm-inference-learning-roadmap/#stage-03) ｜ [下一章：数据级序列控制 →](/posts/llm-inference-ch01-data-level/)

在阅读任何具体的大模型推理加速论文之前，最容易陷入的误区是把各种技巧当成彼此孤立的“工程补丁”——仿佛提示压缩、量化、FlashAttention、投机解码与 PagedAttention 之间没有内在顺序。本系列共 5 篇分章精读，与 [26 页交互式网页演示文稿](/slides/llm-inference/) 逐页对应，旨在把这些分散技术还原为一条**可定量溯源的物理因果链**。

![第 00 章：物理瓶颈、Roofline 模型与全栈因果链架构图](/img/llm-inference-ch00-roofline-flow.svg)

---

## 第 01–02 页：端到端延迟拆解与全栈因果链 {#s2}

> **交互式演示直达**：[第 01 页封面主方程](/slides/llm-inference/#s1) · [第 02 页领域全景因果链（含 4 块联动石砖）](/slides/llm-inference/#s2)

### 1.1 为什么优化不能“头痛医头”？

在生产与科研评测中，一次大模型推理请求的端到端延迟（End-to-End Latency, $T_{\mathrm{e2e}}$）并非单一算子的简单求和，而是按执行阶段串行叠加：

$$
T_{\mathrm{e2e}} = \underbrace{T_{\mathrm{queue}}}_{\text{系统: 批调度排队}} + \underbrace{T_{\mathrm{prefill}}(L_{\mathrm{in}})}_{\text{数据 } L_{\mathrm{in}} \text{ / 模型 / 算子核}} + \underbrace{R(L_{\mathrm{out}}, \tau)\,\bar{T}_{\mathrm{dec}} }_{\text{数据 } L_{\mathrm{out}} \text{ / 系统 } \tau} + T_{\mathrm{other}}
$$

其中各项的物理角色如下：

1. **$T_{\mathrm{queue}}$（排队延迟）**：请求到达集群后等待调度槽位（Slot）与显存分配的时间，受并发度、调度策略和批处理粒度控制（对应第 3.2 章）。
2. **$T_{\mathrm{prefill}}(L_{\mathrm{in}})$（预填充延迟）**：模型一次性并行处理长度为 $L_{\mathrm{in}}$ 的输入提示词并生成首个输出词元（Token）的耗时，直接决定了用户感知的**首字延迟（TTFT）**。
3. **$R(L_{\mathrm{out}}, \tau)\,\bar{T}_{\mathrm{dec}}$（自回归解码阶段总耗时）**：设最终输出长度为 $L_{\mathrm{out}}$，每轮平均产出 $\tau$ 个有效词元（标准逐字自回归下 $\tau = 1$，投机解码下 $\tau > 1$），则共需执行 $R(L_{\mathrm{out}}, \tau) \approx \lceil L_{\mathrm{out}} / \tau \rceil$ 轮前向传播，每轮平均耗时 $\bar{T}_{\mathrm{dec}}$。
4. **$T_{\mathrm{other}}$（辅助开销）**：涵盖分词/反分词（Tokenization）、网络序列化以及前置检索调度等杂项开销。

在单轮 Decode 阶段，当系统落入显存带宽受限区时，单字延迟 $T_{\mathrm{tok}}^{\mathrm{dec}}$ 可进一步近似写为“**算法减载量 $\div$ 系统有效吞吐**”的比值形式：

$$
T_{\mathrm{tok}}^{\mathrm{dec}} \approx \frac{b_W P_{\mathrm{read}} + M_{\mathrm{KV,read}}(L)}{\tau \cdot \eta_{\mathrm{mem}} \cdot \mathrm{BW}}
$$

这一公式直接把全栈三大优化层级的分工刻画得一清二楚：

| 优化层级 | 作用的物理变量 | 工程/算法核心手段 | 何时触发向下一层的因果传递 |
| :--- | :--- | :--- | :--- |
| **第一层 · 数据级** | $L_{\mathrm{in}}, L_{\mathrm{hist}}, L_{\mathrm{out}}$ | 输入熵剪枝、结构化检索、思考预算控制 | 有效信息逼近任务熵下界，核心词元无法再删减 |
| **第二层 · 模型级** | $P_{\mathrm{read}}, M_{\mathrm{KV}}, b_W, b_{\mathrm{KV}}$ | MoE、MLA 矩阵吸收、SSM、正交量化、稀疏化 | 理论参数/字节压缩后，受限于片外 HBM IO 与串行 $\tau=1$ |
| **第三层 · 系统级** | $T_{\mathrm{queue}}, \tau, \eta_{\mathrm{mem}}, \mathrm{BW}_{\mathrm{eff}}$ | FlashAttention、融合核、投机树、PD 解耦、HBM-PIM | 单卡/集群接近硬件峰值或引脚带宽极限，促成软硬协同 |

### 1.2 边界与常见误区

- **近似公式的适用条件**：上述单字时间近似假定 Decode 处于带宽受限区（Memory-Bandwidth-Bound）；当批大小 $B$ 极大或上下文极短使硬件算力饱和时，分母应由峰值算力与算术效率 $\eta_{\mathrm{comp}} \cdot \mathrm{Peak}$ 主导。
- **单点技巧为何不可盲目叠加**：上一层压缩了某些张量后，下一层的性能主导项往往发生迁移（例如 MoE 压缩了 FFN 激活参数 $P_{\mathrm{act}}$ 后，长文本下的 $M_{\mathrm{KV}}$ 与跨节点 All-to-All 通信立刻上升为主瓶颈）。

---

## 第 03 页：物理瓶颈溯源——Prefill 与 Decode 的非对称 Roofline 约束 {#s3}

> **交互式演示直达**：[第 03 页 Roofline 实时仿真（含批大小 $B$ 与上下文 $L$ 双滑块）](/slides/llm-inference/#s3)

### 2.1 Roofline 拐点 $I^*$ 与硬件物理墙

依据经典 Roofline 性能模型，任意计算核在芯片上的可达吞吐上限 $P_{\mathrm{att}}$ 由**计算峰值 $\mathrm{Peak}$**（单位 FLOP/s）与**显存带宽 $\mathrm{BW}$**（单位 Byte/s）共同决定：

$$
P_{\mathrm{att}}(I) = \min\big(\mathrm{Peak},\; I \cdot \mathrm{BW}\big), \qquad I = \frac{\mathrm{FLOPs}}{\mathrm{Bytes}}, \qquad I^* = \frac{\mathrm{Peak}}{\mathrm{BW}}
$$

这里 $I$ 为**算术强度（Arithmetic Intensity）**，即每从 HBM 搬运 1 字节数据所执行的浮点运算次数；$I^*$ 为芯片的**硬件拐点（Ridge Point）**。当 $I < I^*$ 时，计算单元必须停机等待数据搬运，系统处于**带宽受限区（Memory-Bound）**；当 $I > I^*$ 时，数据供给充足，系统受限于矩阵单元算力上限，进入**算力受限区（Compute-Bound）**。

### 2.2 Prefill 与 Decode 的算术强度推导

以批大小为 $B$、单步激活参数量为 $P_{\mathrm{act}}$、层数为 $N_{\mathrm{layer}}$、KV 头数为 $H_{\mathrm{kv}}$、单头维度为 $d_h$、权重量化字节宽为 $b_W$、KV 缓存字节宽为 $b_{\mathrm{KV}}$ 的标准自回归 Transformer 为例：

1. **Prefill 阶段**：一次性输入长度为 $L_{\mathrm{in}}$ 的提示词，共处理 $B \cdot L_{\mathrm{in}}$ 个词元。每个权重参数被整批词元复用 $B \cdot L_{\mathrm{in}}$ 次，线性投影层主项算量为 $2 B L_{\mathrm{in}} P_{\mathrm{act}}$，而权重读取仅 $b_W P_{\mathrm{act}}$，再叠加上下文的 $\mathcal{O}(B N_{\mathrm{layer}} H_{\mathrm{kv}} d_h L_{\mathrm{in}}^2)$ 注意力算量。对于 FP16（$b_W = 2$），只要 $B \cdot L_{\mathrm{in}} \gg I^*$，其算术强度远超硬件拐点，典型地落在 **Compute-Bound** 区域。
2. **Decode 阶段**：每步仅新生成 1 个词元（总计 $B$ 个新词元），却仍须完整搬运激活权重 $b_W P_{\mathrm{act}}$ 以及当前上下文长度 $L$ 对应的全部历史 KV Cache。其算术强度近似为：

$$
I_{\mathrm{dec}} \approx \frac{2 B P_{\mathrm{act}}}{b_W P_{\mathrm{act}} + 2 B L N_{\mathrm{layer}} H_{\mathrm{kv}} d_h b_{\mathrm{KV}}}
$$

观察上式的结构可以得出两个关键结论：
- 当上下文 $L$ 较短、权重搬运占主导时，$I_{\mathrm{dec}} \approx \frac{2B}{b_W}$。增大批大小 $B$ 能线性推高算术强度，把推理系统从带宽受限区逐步推向算力拐点。
- 当上下文 $L$ 增长至数万乃至十万级词元时，分母右侧的 KV 搬运项 $2 B L N_{\mathrm{layer}} H_{\mathrm{kv}} d_h b_{\mathrm{KV}}$ 同时包含因子 $B$——这意味着即便增大批大小 $B$，分子分母中的 $B$ 也会相互抵消，$I_{\mathrm{dec}}$ 会被重新锁死在带宽墙之下。

### 2.3 定量算例：70B 稠密模型在 H100 上的工作点迁移

取单卡 NVIDIA H100 SXM（FP16 Tensor Core 理论稠密算力约 $\mathrm{Peak} \approx 989\,\text{TFLOPS}$，HBM3 带宽约 $\mathrm{BW} \approx 3.35\,\text{TB/s}$），则硬件拐点为：

$$
I^* = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2\,\text{FLOPs/Byte}
$$

假设一个典型 70B 稠密 GQA 模型（以多卡张量并行切分后保持等价每字节比例，或考察单步算术强度比例；取 $P_{\mathrm{act}} = 7\times 10^{10}$，$N_{\mathrm{layer}} = 80$，$H_{\mathrm{kv}} = 8$，$d_h = 128$，$b_W = b_{\mathrm{KV}} = 2\,\text{Bytes}$）：

- **单样本短上下文（$B = 1,\; L = 1024$）**：
  - 权重读取：$2 \times 7\times 10^{10} = 140\,\text{GB}$；
  - KV 读取：$2 \times 1 \times 1024 \times 80 \times 8 \times 128 \times 2 \approx 0.336\,\text{GB}$；
  - $I_{\mathrm{dec}} \approx \frac{2 \times 1 \times 7\times 10^{10}}{140.336 \times 10^9} \approx 0.998\,\text{FLOPs/Byte} \ll 295.2$。算力利用率不足 $0.4\%$。
- **高并发短上下文（$B = 128,\; L = 1024$）**：
  - 权重读取仍为 $140\,\text{GB}$，KV 读取升至 $128 \times 0.336 \approx 42.95\,\text{GB}$；
  - $I_{\mathrm{dec}} \approx \frac{2 \times 128 \times 7\times 10^{10}}{182.95 \times 10^9} \approx 97.9\,\text{FLOPs/Byte}$。较 $B=1$ 提升了近百倍，但仍位于拐点左侧。
- **高并发超长上下文（$B = 128,\; L = 65536$）**：
  - KV 读取膨胀至 $128 \times 64 \times 0.336 \approx 2.75\,\text{TB}$（已远超单卡显存容量，且在分布式/卸载下占绝对带宽主导）；
  - $I_{\mathrm{dec}} \approx \frac{17.92 \times 10^{12}}{(0.14 + 2.75) \times 10^{12}} \approx 6.20\,\text{FLOPs/Byte}$。批处理对算术强度的拉升几乎被 KV 流量吞噬。

> **交互实验建议**：打开 [第 03 页 Roofline 仿真器](/slides/llm-inference/#s3)，将视角切换至 **Decode 自回归解码**，先拖动 $B$ 从 1 升至 128 观察工作点向右上方攀升；随后保持高并发，将 $L$ 从 8K 拖向 128K，直观观察 KV Cache 带宽如何把工作点重新拽回红色带宽受限区。

### 2.4 Prefill 与 Decode 的优化策略对照与边界

| 阶段 | 主导约束 | 对性能最敏感的指标 | 有效优化抓手 | 常见无效操作（反直觉陷阱） |
| :--- | :--- | :--- | :--- | :--- |
| **Prefill** | 算力峰值（短/中长）与注意力 $\mathcal{O}(L^2)$ IO（超长） | TTFT | 缩短 $L_{\mathrm{in}}$、块稀疏注意力、FlashAttention、Tensor Core 利用率优化 | 在低算术强度以外强行做复杂非对齐稀疏却引入解包开销 |
| **Decode** | 显存带宽（权重与 KV 搬运） | TPOT / ITL | 压低 $L_{\mathrm{out}}$、MoE 降 $P_{\mathrm{act}}$、MLA 降 $M_{\mathrm{kv}}$、W4/FP4 量化、投机解码提 $\tau$、HBM-PIM | 仅减少理论 FLOPs 却不减少从 HBM 搬运的总字节数 |

这一非对称性正是全栈演进的定量起点：由于输入长度 $L_{\mathrm{in}}$、历史上下文长度 $L_{\mathrm{hist}}$ 与输出生成长度 $L_{\mathrm{out}}$ 同时牵动 Prefill 的 $\mathcal{O}(L^2)$ 算量、Decode 的 KV 带宽和串行步数，领域自然首先从**第一层：数据级优化**起步。

---

## 本章核验参考文献（按 PPT 页码分组） {#references}

以下条目全部对应交互式演示文稿底部可点击核验的原始文献，点击文末链接可直达论文页面：

### 对应 PPT 第 02 页（[跳转到交互演示第 02 页](/slides/llm-inference/#s2)）

1. Z. Zhou et al., "A Survey on Efficient Inference for Large Language Models," *arXiv:2404.14294, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2404.14294)
2. X. Miao et al., "Towards efficient generative large language model serving: A survey from algorithms to systems," *ACM Computing Surveys, 2025*. [原文链接](https://doi.org/10.1145/3754448)
3. Y. Liu, J. Wu, Y. He, R. Gong, J. Xia, and L. Li, "Efficient Inference for Large Reasoning Models: A Survey," *IEEE TPAMI, 2026*. [原文链接](https://doi.org/10.1109/tpami.2026.3701928)
4. Z. Yuan et al., "LLM Inference Unveiled: Survey and Roofline Model Insights," *arXiv:2402.16363, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2402.16363)
5. S. Park, S. Jeon, C. Lee, S. Jeon, B.-S. Kim, and J. Lee, "A Survey on Inference Engines for Large Language Models: Perspectives on Optimization and Efficiency," *ACM TIST, 2026*. [原文链接](https://doi.org/10.1145/3803798)
6. G. Li, J. Tian, and X. Zhou, "Data Management for Agentic Memory: Foundations, Systems, and Challenges," *VLDB 2026*. [原文链接](https://doi.org/10.14778/3827998.3828145)

### 对应 PPT 第 03 页（[跳转到交互演示第 03 页](/slides/llm-inference/#s3)）

1. A. Vaswani et al., "Attention is all you need," *NeurIPS 2017*. [原文链接](https://doi.org/10.48550/arXiv.1706.03762)
2. Z. Yuan et al., "LLM Inference Unveiled: Survey and Roofline Model Insights," *arXiv:2402.16363, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2402.16363)
3. M. Arif, A. Maurya, S. Vazhkudai, and B. Nicolae, "Understanding Inference Scaling for LLMs: Bottlenecks, Trade-offs, and Performance Principles," *ISCA 2026*. [原文链接](https://doi.org/10.1109/isca66397.2026.00084)
4. J. Cai et al., "Characterizing Cloud-Native LLM Inference at ByteDance and Exposing Optimization Challenges and Opportunities for Future AI Accelerators," *HPCA 2026*. [原文链接](https://doi.org/10.1109/hpca68181.2026.11408526)
5. J. Kim, B. Shin, J. Chung, and M. Rhu, "The Cost of Dynamic Reasoning: Demystifying AI Agents and Test-Time Scaling from an AI Infrastructure Perspective," *HPCA 2026*. [原文链接](https://doi.org/10.1109/hpca68181.2026.11408569)

---

> **系列导航**：[← 返回演示文稿总览](/posts/llm-inference-interactive-slides/) ｜ [打开交互演示对应章节（P01–P03）](/slides/llm-inference/#s1) ｜ [配套先修路线（Stage 03 · 体系结构与 Roofline）](/posts/llm-inference-learning-roadmap/#stage-03) ｜ [下一章：数据级序列控制 →](/posts/llm-inference-ch01-data-level/)
