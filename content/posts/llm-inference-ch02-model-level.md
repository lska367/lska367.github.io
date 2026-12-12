---
title: "LLM 高效推理精读（三）：模型级革新——MoE、MLA、NSA、DeltaNet 与 NVFP4（P09–P16）"
date: 2026-12-12T12:00:00+08:00
description: "逐页精读 CH 02（P09–P16）：沿单步访存字节账本剖析细粒度 MoE 偏置均衡、MLA 矩阵吸收与 GQA 显存实账、NSA/MoBA 硬件对齐原生块稀疏、Gated DeltaNet 混合架构，以及正交旋转与 FP8/MXFP4/NVFP4 微缩放量化账本。"
tags: ["LLM推理", "MoE", "MLA", "原生稀疏注意力", "NVFP4量化", "分章精读"]
series: ["LLM 高效推理 PPT 分章精读"]
math: true
ShowToc: true
TocOpen: true
---

> **系列导航**：[← 上一章：数据级与测试时计算](/posts/llm-inference-ch01-data-level/) ｜ [打开交互演示对应章节（P09–P16）](/slides/llm-inference/#s9) ｜ [配套先修路线（Stage 02 · Transformer 与高效架构）](/posts/llm-inference-learning-roadmap/#stage-02) ｜ [本章论文清单](/posts/llm-inference-paper-list/#ch02) ｜ [下一章：单机内核与并行解码 →](/posts/llm-inference-ch03-engine-kernels/)

当第一层把输入、历史与输出词元压缩至信息熵下界后，推理耗时取决于**模型每前进一步须从显存搬运多少字节**。本章围绕单步访存字节账本（单请求 $B=1$ 标准注意力主项近似）展开：

$$
\mathrm{Bytes}_{\mathrm{step}} \approx \underbrace{b_W \cdot P_{\mathrm{act}}}_{\text{激活权重读取}} + \underbrace{2\,L_{\mathrm{ctx}} N_{\mathrm{layer}} H_{\mathrm{kv}} d_h \cdot b_{\mathrm{KV}}}_{\text{历史 KV Cache 读取}}
$$

> **口径边界**：上式刻画单样本（$B=1$）常规稠密注意力解码的物理主项；在多请求批处理下，KV 读取随批大小 $B$ 线性放大，而稀疏 MoE 的权重读取总量取决于同批所有词元所命中专家的**并集**，因此高并发场景会与 CH 04 的分布式专家并行深度耦合。

围绕上述四项核心因子（$P_{\mathrm{act}}$、$M_{\mathrm{kv}}$、注意力复杂度与位宽 $b$），CH 02 沿 **原生架构预训练重构（P10–P13）** 与 **存量模型微缩放/稀疏/蒸馏压缩（P14–P16）** 双轨推进。

![第 02 章：模型级原生架构革新与超低比特压缩双轨图](/img/llm-inference-ch02-model-flow.svg)

---

## 第 10 页：稀疏条件计算——细粒度 MoE 路由与无辅助损失均衡 {#s10}

> **交互式演示直达**：[第 10 页稀疏 MoE 实时路由与偏置均衡动画](/slides/llm-inference/#s10)

前馈网络（FFN/SwiGLU）在稠密大模型中常占总参数量约 $2/3$。从 Switch Transformers（JMLR 2021）、Mixtral、DeepSeekMoE（ACL 2024）到 OLMoE（ICLR 2025）、DeepSeek-V3 与 Qwen3，细粒度混合专家（MoE）通过条件路由把**总知识容量 $P_{\mathrm{total}}$** 与**单步激活量 $P_{\mathrm{act}}$** 有效解耦——例如 DeepSeek-V3 总参数 $671\text{B}$，但每个词元仅激活 $37\text{B}$（约 $5.5\%$）。

### 1.1 共享专家 + 无辅助损失负载均衡（Auxiliary-Loss-Free）

传统 $\mathrm{Top}\text{-}k$ 路由为避免热点坍塌（Routing Collapse），必须在训练目标中加入辅助负载均衡损失，但强正则项会干扰语言建模主梯度。DeepSeek-V3 提出的无辅助损失均衡策略将“路由筛选”与“门控加权”解耦：

$$
y = E_{\mathrm{shared}}(x) + \sum_{i \in \mathrm{Top}\text{-}k(s_i + b_i)} g_i(x)\,E_i(x), \qquad b_i \leftarrow b_i - \gamma\,\mathrm{sign}(\mathrm{load}_i - \bar{l})
$$

- 动态偏置 $b_i$ **仅参与 $\mathrm{Top}\text{-}k$ 候选筛选**，不修改最终输出权重 $g_i(x)$，因而在不干扰主任务梯度的前提下根据各专家负载偏差 $\mathrm{load}_i - \bar{l}$ 平滑调节流量；
- 常驻共享专家 $E_{\mathrm{shared}}$ 承接跨领域通用特征，减少路由专家间的知识重复。

### 1.2 边界与推理代价

- **静态显存不减反增**：$P_{\mathrm{total}}$ 全量权重仍须常驻集群 HBM（或配合异构卸载）；
- **高并发专家并集效应**：批大小 $B$ 增大后，同批词元几乎会触发全部 $256$ 个路由专家，单卡权重搬运退化为全量专家扫描，必须依赖 CH 04 的 Wide-EP 跨节点切分摊薄每卡权重。

---

## 第 11 页：低秩键值注意力——从 GQA 到 MLA 矩阵吸收与解耦 RoPE {#s11}

> **交互式演示直达**：[第 11 页 MHA / GQA / MLA 矩阵吸收与解耦 RoPE 动画](/slides/llm-inference/#s11)

MoE 压低 FFN 激活后，长上下文 KV Cache（$M_{\mathrm{kv}}$）立刻上升为主导显存容量与带宽的矛盾。注意力键值存储经历了 **MHA → MQA（Shazeer, 2019）→ GQA（EMNLP 2023）→ MLA（DeepSeek-V2/V3）** 四代演进。

### 2.1 MLA 低秩联合投影、矩阵吸收与解耦 RoPE

Multi-Head Latent Attention（MLA）不再直接删减 KV 头数，而是把所有头的键与值联合压缩进一个低维潜向量 $c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}$，显存中**只缓存极薄的 $c_t^{KV}$**。解码阶段利用**矩阵乘法结合律**，将还原键的上投影矩阵 $W^{UK}$ 离线吸收至查询投影端 $W^Q$（同理将 $W^{UV}$ 吸收至输出投影 $W^O$）：

$$
c_t^{KV} = W^{DKV} h_t, \qquad q_t^\top \big(W^{UK} c_t^{KV}\big) = \big(q_t^\top W^{UK}\big)\,c_t^{KV} \;+\; q_t^{R\top} k_t^R
$$

由于旋转位置编码（RoPE）矩阵 $R_{\Theta, t}$ 依赖绝对位置下标、夹在 $q_t$ 与 $W^{UK}$ 之间会破坏结合律吸收，MLA 将位置信息拆分为一条维度极窄的共享解耦位置键 $k_t^R \in \mathbb{R}^{d_R}$ 单独缓存，内容主分支则完整保留吸收态。后续 **TransMLA** 与 **MHA2MLA（ACL 2025）** 进一步探索了将存量 GQA/MHA 模型低成本迁移至 MLA 格式的路径，**DeepSeek-V4.1-Flash** 则继续推进极限 KV 压缩。

### 2.2 定量对比：MHA vs GQA vs MLA 单 Token KV 显存实账

| 注意力配置 | 代表模型参数口径 | 单层单 Token 缓存元素 | BF16 / FP16 单 Token 体积 | FP8 单 Token 体积 | $L=32\text{K}$ 单请求 KV（BF16） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **标准 MHA-128H** | 61 层, $H{=}128, d_h{=}128$ | $2 \times 128 \times 128 = 32{,}768$ | $3{,}904.0\,\text{KiB}$ ($3.998\,\text{MB}$) | $1{,}952.0\,\text{KiB}$ | $127.9\,\text{GB}$ |
| **GQA-8H** | Llama-3-70B (80 层, $H_{\mathrm{kv}}{=}8, d_h{=}128$) | $2 \times 8 \times 128 = 2{,}048$ | $320.0\,\text{KiB}$ ($327.7\,\text{KB}$) | $160.0\,\text{KiB}$ | $10.5\,\text{GB}$ |
| **MLA ($d_c{=}512, d_R{=}64$)** | DeepSeek-V3 (61 层, 潜维 $512+64$) | $576$ | **$68.6\,\text{KiB}$ ($70.3\,\text{KB}$)** | **$34.3\,\text{KiB}$ ($35.1\,\text{KB}$)** | **$2.25\,\text{GB}$** |

可见在同等 61 层 128 头规格下，MLA 将单 Token KV 较标准 MHA 压缩了 **$98.2\%$**（DeepSeek-V2 报告中相对原 MHA 配置亦缩减超 **$93.3\%$**），且较 70B GQA-8H 再降约 **$4.6\times$**，不仅大幅抬升单卡并发容量，也使 CH 04 跨节点 RDMA KV 池传输耗时成倍缩短。

### 2.3 边界与权衡

- **Prefill vs Decode 的执行形态分化**：矩阵吸收将计算维度从 $d_h$ 扩大为 $d_c$，在**带宽受限的 Decode 阶段**收益显著；但在**算力受限的 Prefill 阶段**，展开为标准 $K, V$ 矩阵再做 FlashAttention 通常更省 FLOPs，因此生产引擎需按阶段动态切换吸收态与展开态。

---

## 第 12 页：原生稀疏注意力（NSA / MoBA）——硬件对齐块稀疏预训练 {#s12}

> **交互式演示直达**：[第 12 页 NSA 三支路硬件对齐与 MoBA 混合块路由动画](/slides/llm-inference/#s12)

MLA 压低了单 Token KV 字节，但长上下文的稠密注意力仍保留 $\mathcal{O}(L^2)$ 算量（Prefill）与全量历史扫描（Decode）。后训练稀疏（Post-hoc Eviction）因训练与推理掩码不一致，在长文精确检索中常现精度衰减；2025–2026 年的范式跃迁是**在预训练阶段即原生训练硬件对齐的块级稀疏注意力**。

### 3.1 NSA 三支路架构与 MoBA 块级专家路由

**Native Sparse Attention（NSA, ACL 2025）** 将注意力并行拆分为三路并经可学习门控 $g_t^c$ 融合：

$$
o_t = \sum_{c \in \{\mathrm{cmp},\,\mathrm{slc},\,\mathrm{win}\}} g_t^c \cdot \mathrm{Attn}\big(q_t,\, \tilde{K}_t^c,\, \tilde{V}_t^c\big)
$$

1. **粗粒度块压缩（$\mathrm{cmp}$）**：将连续词元块压缩为高层语义代表，保留全局粗轮廓；
2. **硬件对齐块精选（$\mathrm{slc}$）**：基于粗分数选出 $\mathrm{Top}\text{-}k$ 关键连续块，并强制 **GQA 同组查询头共享所选 KV 块且块长对齐 GPU 张量核 Tile（如 64 词元）**，确保读入片上 SRAM 无零散带宽浪费；
3. **局部滑窗（$\mathrm{win}$）**：保留最近局部语境稳定句法与近期指代。

**MoBA（NeurIPS 2025）** 则从 MoE 视角把长历史切分为 KV 块，由每个查询动态路由至相关性最高的少数 KV 块，实现稠密与稀疏间的平滑切换。后续 **DeepSeek-V3.2 / V4**、**SeerAttention / SeerAttention-R（ICLR 2026）**、**InfLLM-V2（ICLR 2026）** 与 **HiSparse** 进一步拓展了长推理稀疏适配与分层稀疏解码。

### 3.2 边界与权衡

- **训练投入高**：原生稀疏需从头预训练或高成本持续预训练适配，不能零训练直接套用于存量稠密权重；
- **长度盈亏门槛**：因块压缩、门控打分与索引调度带来额外固定开销，NSA/MoBA 通常仅在较长上下文（$L \gtrsim 16\text{K–}32\text{K}$）才呈现显著墙钟净加速，短上下文下仍与稠密 FlashAttention 接近甚至略慢。

---

## 第 13 页：线性注意力与混合架构——Mamba-2、Gated DeltaNet 与 7:1 混合范式 {#s13}

> **交互式演示直达**：[第 13 页 Transformer $\mathcal{O}(L)$ vs Gated DeltaNet $\mathcal{O}(1)$ 与 7:1 混合层动画](/slides/llm-inference/#s13)

Softmax 注意力即便经过低秩或块稀疏处理，其存储池仍随序列长度线性增长。结构化状态空间模型（Mamba, COLM 2024；Mamba-2 状态空间对偶 SSD, ICML 2024；Mamba-3, ICLR 2026）与门控线性注意力（GLA, ICML 2024）试图将单步递推显存压缩至恒定 $\mathcal{O}(1)$。

### 4.1 Gated DeltaNet 的选择性擦写机制

早期线性注意力采用简单外积累加 $S_t = S_{t-1} + v_t k_t^\top$，在定长状态矩阵 $S_t \in \mathbb{R}^{d_v \times d_k}$ 中极易产生键值串扰。**Gated Delta Networks（ICLR 2025）** 与 **Gated DeltaNet-2（NeurIPS 2026）** 将选择性衰减门 $\alpha_t$ 与 Delta 擦写规则结合：

$$
S_t = \alpha_t\,S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top, \qquad y_t = S_t q_t
$$

其几何机制明确：$\alpha_t$ 负责按需遗忘旧状态释放容量，$(I - \beta_t k_t k_t^\top)$ 先沿新键 $k_t$ 方向精确擦除旧绑定，再写入新值 $\beta_t v_t k_t^\top$，在保持纯递推层单步 $\mathcal{O}(1)$ 显存与算量的同时显著提升关联记忆容量。

### 4.2 为什么工业界主流转向 7:1 混合架构？

有限维状态矩阵存在理论信息瓶颈，在超长距逐字精确复制（Exact Copy）与多跳“大海捞针”检索上仍弱于全 Softmax 注意力。因此 **Jamba、Samba（ICLR 2025）、MiniMax-01 与 Kimi Linear** 等现代模型普遍采用**混合架构（Hybrid）**——将约 $75\%$–$90\%$ 的线性/SSM 递推层与 $10\%$–$25\%$ 的全注意力层交替堆叠（典型如 7:1 比例）：
- 绝大多数层获得 $\mathcal{O}(1)$ 常量状态与高吞吐；
- 少数全注意力层充当精确回溯锚点，以极低总 KV 代价恢复召回能力（同时也意味着混合模型整网仍须为这 $10\%$–$25\%$ 层维护线性 KV 缓存，并需 Marconi 等专门前缀缓存策略）。

---

## 第 14 页：低比特量化演进——正交旋转、块级 FP8 与 NVFP4 / MXFP4 微缩放 {#s14}

> **交互式演示直达**：[第 14 页旋转量化与 FP16/FP8/MXFP4/NVFP4 字节账本仿真器](/slides/llm-inference/#s14)

面对海量存量大模型与新一代 Blackwell 硅片，**量化（Quantization）** 直接沿位宽维度压减 $b_W, b_A, b_{\mathrm{KV}}$。

### 5.1 从异常值缩放迁移到正交旋转平滑

LLM 激活张量 $X$ 中少数通道存在比常规通道大数十倍的异常尖峰（Activation Outliers），导致低比特量化刻度严重失真。除经典的逐通道缩放迁移（SmoothQuant, ICML 2023；AWQ, MLSys 2024）与二阶海森误差补偿（GPTQ, ICLR 2023）外，**QuaRot（NeurIPS 2024）** 与 **SpinQuant（ICLR 2025）** 借正交/Hadamard 矩阵 $Q$（满足 $Q^\top Q = I$）在实数域等价地把单通道尖峰均匀分散至全维度，并将 $Q^\top$ 离线吸收进相邻权重：

$$
(XQ)(Q^\top W) = XW \quad (Q^\top Q = I)
$$

### 5.2 微缩放 FP4：OCP MXFP4 vs NVIDIA NVFP4 数学结构与字节账本

4-bit 浮点格式（E2M1，仅 1 符号位 + 2 指数位 + 1 尾数位，正值仅有 $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$）的动态范围极窄，必须采用**细粒度微缩放（Microscaling）**来守住精度：

$$
\hat{x}_i = s_{\mathrm{tensor}} \cdot s_{\mathrm{blk}(\lfloor i / G \rfloor)} \cdot q_{\mathrm{E2M1}}(x_i)
$$

- **OCP MXFP4（Rouhani et al.）**：块长 $G = 32$，每 32 个 E2M1 元素共享 1 个 8-bit **E8M0**（仅 2 的整数次幂）缩放因子，每参数有效位宽 $4 + 8/32 = \mathbf{4.25\text{ b/param}}$；因缩放只能按 2 倍跳变，最大量化截断误差略高。
- **NVIDIA NVFP4（Blackwell 原生）**：将块长进一步缩细至 $G = 16$，采用 8-bit **FP8 (E4M3)** 细粒度块缩放并叠加一层 FP32 全局张量缩放 $s_{\mathrm{tensor}}$，每参数有效位宽约 $4 + 8/16 = \mathbf{4.50\text{ b/param}}$——仅比 MXFP4 多 $0.25\text{ b/param}$（$+5.9\%$ 存储），却大幅降低块内动态范围浪费与截断方差。**FP4 All the Way（NeurIPS 2025）**、**Quartet（NeurIPS 2025）**、**Quartet II（ICML 2026）**、**Four Over Six（2025）** 与 **ICLR 2026 微缩放实证研究** 系统探讨了随机舍入、块缩放对齐与原生 FP4 训练/推理精度边界。

下表给出 **Llama-3-70B** 与 **DeepSeek-V3-671B（37B 激活）** 在四种数值格式下的精确权重字节账本（同步交互仿真器 #4）：

| 数值格式 | 分块与缩放机制 | 有效位宽（b/param） | 缩放元数据开销 | Llama-3-70B 权重 | 671B MoE 总权重 | 37B 激活权重 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FP16 / BF16** | 无分块 | 16.00 b | 0.0% | 140.0 GB | 1342.0 GB | 74.0 GB |
| **FP8（细粒度块缩放）** | $1\times 128$ / $128\times 128$ FP32 缩放 | ~8.06–8.13 b | ~0.8%–1.6% | ~70.6 GB | ~676.2 GB | ~37.3 GB |
| **MXFP4（OCP 标准）** | $G=32$ 共享 E8M0（2 的幂） | **4.25 b** | +6.25% | **37.2 GB** | **356.5 GB** | **19.7 GB** |
| **NVFP4（Blackwell）** | $G=16$ 共享 E4M3 + 全局 FP32 | **4.50 b** | +12.50% | **39.4 GB** | **377.4 GB** | **20.8 GB** |

### 5.3 极低比特前沿：2-bit KV 与 1.58-bit 权重

- **非对称 2-bit KV 压缩（KIVI, ICML 2024；KVQuant, NeurIPS 2024）**：利用 Key 存在显著跨通道异常、Value 偏向逐 Token 分布的特征，采用 Key 逐通道 + Value 逐词元非对称量化，在无微调下将 KV 压至 2-bit；
- **原生三值与低比特缩放律（BitNet b1.58 2B4T；ParetoQ, NeurIPS 2025）**：将权重直接训练在 $\{-1, 0, +1\}$ 三值空间，探索乘法转加减的极致能效边界。

**方法边界**：4-bit 及以下激进量化在长思维链数学证明与代码生成中容易引发多步误差累积，生产部署通常需要保留敏感层（`lm_head`、路由门控、部分注意力投影）为 BF16/FP8，或结合量化感知训练（QAT）与细块微缩放（NVFP4）。

---

## 第 15 页：权重剪枝与动态 KV 稀疏——2:4 半结构化、Prefill 块稀疏与头分工驱逐 {#s15}

> **交互式演示直达**：[第 15 页 2:4 权重剪枝、Prefill 块稀疏与头分工 KV 驱逐扫描动画](/slides/llm-inference/#s15)

与位宽量化正交，稀疏化直接跳过零值权重或弱贡献注意力计算：
1. **2:4 半结构化静态剪枝（SparseGPT, ICML 2023；Wanda, ICLR 2024）**：非结构化随机剪枝即便置零 $50\%$ 也很难在 GPU 提速；强制每 4 元保留 2 非零（2:4）才能对齐硬件稀疏张量核。
2. **Prefill 动态块稀疏（MInference 1.0, NeurIPS 2024；XAttention, ICML 2025；SpargeAttention, ICML 2025）**：在长文本预填充阶段在线探测注意力矩阵的垂直线、斜线与局部块热区，免训练跳过 $80\%+$ 弱块。
3. **Decode 头分工与 KV 驱逐**：概念上各注意力头 $h$ 对历史位置 $j$ 的活跃掩码可写为：

$$
\mathcal{M}_{h,j} = \mathbb{I}\!\Big(h \in \mathcal{H}_{\mathrm{ret}} \;\lor\; j \in \mathcal{S}_{\mathrm{sink}} \cup \mathcal{S}_{\mathrm{heavy}} \cup \mathcal{S}_{\mathrm{win}}\Big)
$$

其中 **StreamingLLM（ICLR 2024）** 保留序列首端注意力汇点 $\mathcal{S}_{\mathrm{sink}}$，**H2O（NeurIPS 2023）** 与 **SnapKV（NeurIPS 2024）** 追踪重击手 $\mathcal{S}_{\mathrm{heavy}}$，**DuoAttention（ICLR 2025）** 显式区分必须全量保留的检索头 $\mathcal{H}_{\mathrm{ret}}$ 与仅留汇点/滑窗的流式头；**SkipKV（MLSys 2026）** 进一步面向推理模型跳过低价值 KV 生成。

**边界与风险**：破坏性 KV 驱逐会永久丢弃历史词元，一旦多轮 Agent 在后期出现未预期的回查查询，准确率将不可逆受损；高保真场景应优先转向按页卸载 + Query 感知按需召回（**Quest, ICML 2024**；**ShadowKV, ICML 2025**）。

---

## 第 16 页：低秩分解、在线策略蒸馏与词元级动态深度 {#s16}

> **交互式演示直达**：[第 16 页激活白化 SVD、在线策略蒸馏与词元早退动画](/slides/llm-inference/#s16)

1. **激活白化截断 SVD（ASVD；SVD-LLM, ICLR 2025；Palu, ICLR 2025）**：直接对权重 $W$ 做截断 SVD 忽视了输入激活 $X$ 在各方向上的能量差异；先构造激活白化因子 $S$（$SS^\top = XX^\top$）对齐输出误差再截断还原，大幅改善压缩保真度（Palu 将其拓展至 KV 投影低秩压缩）：

$$
W S \approx U_r \Sigma_r V_r^\top, \qquad \widehat{W} = U_r \Sigma_r V_r^\top S^{-1}
$$

2. **在线策略知识蒸馏（MiniLLM, ICLR 2024；GKD, ICLR 2024；Minitron, NeurIPS 2024）**：传统离线蒸馏仅拟合静态教师数据，推理时学生模型一旦自回归偏离便出现暴露偏差（Exposure Bias）。在线策略蒸馏（OPD）在**学生自身采样轨迹 $y \sim p_S$** 上计算与教师分布的反向 KL 实时纠偏：

$$
\mathcal{L}_{\mathrm{OPD}} = \mathbb{E}_{x,\; y \sim p_S}\!\left[\sum_t \mathrm{KL}\big(p_S(\cdot \mid x, y_{\lt t}) \,\Vert\, p_T(\cdot \mid x, y_{\lt t})\big)\right]
$$

3. **词元级动态深度（LayerSkip, ACL 2024；Mixture-of-Depths）**：简单高频功能词可在浅层早退或跳过深层计算（LayerSkip 还能将浅层早退转化为自投机草稿）。

**边界与本层因果交接**：
- 词元级早退在批处理推理中受制于**同步木桶效应**（同批内只要有 1 个难词仍需遍历深层），且破坏跨层均匀的 KV 深度；
- 至此模型级已完成参数量、KV 维度与位宽的理论减载，但理论字节减少绝不自动等于端到端墙钟提速——要把压缩收益兑现到真实芯片算力与带宽上，必须进入 **CH 03 单机推理引擎与底层内核**。

---

## 本章核验参考文献（按 PPT 页码分组） {#references}

以下条目全部对应交互式演示文稿底部可点击核验的原始论文与工程技术报告；更多跨层脉络请参阅 [精选论文清单与技术演进脉络](/posts/llm-inference-paper-list/#ch02)：

### 对应 PPT 第 10 页（[跳转到交互演示第 10 页](/slides/llm-inference/#s10)）

1. **[T1 里程碑]** W. Fedus, B. Zoph, and N. Shazeer, "Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity," *JMLR, 2021*. [原文链接](https://doi.org/10.48550/arXiv.2101.03961)
2. **[T1 里程碑]** A. Q. Jiang et al., "Mixtral of experts," *arXiv:2401.04088, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2401.04088)
3. **[T1 里程碑]** D. Dai et al., "DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models," *ACL 2024*. [原文链接](https://doi.org/10.18653/v1/2024.acl-long.70)
4. **[T1 里程碑]** L. Wang, H. Gao, C. Zhao, X. Sun, and D. Dai, "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts," *arXiv:2408.15664, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2408.15664)
5. **[T1 里程碑]** DeepSeek-AI, A. Liu, B. Feng, B. Xue, B. Wang, and B. Wu, "DeepSeek-V3 Technical Report," *arXiv:2412.19437, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2412.19437)
6. **[T2 前沿]** N. Muennighoff, L. Soldaini, D. Groeneveld, K. Lo, J. Morrison, and S. Min, "OLMoE: Open Mixture-of-Experts Language Models," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2409.02060)
7. **[T2 前沿]** A. Yang et al., "Qwen3 Technical Report," *arXiv:2505.09388, 2025*. [原文链接](https://arxiv.org/abs/2505.09388)
8. **[T2 前沿]** S. Mu and S. Lin, "A Comprehensive Survey of Mixture-of-Experts: Algorithms, Theory, and Applications," *arXiv:2503.07137, 2025*. [原文链接](https://arxiv.org/abs/2503.07137)

### 对应 PPT 第 11 页（[跳转到交互演示第 11 页](/slides/llm-inference/#s11)）

1. **[T1 里程碑]** N. Shazeer, "Fast transformer decoding: One write-head is all you need," *arXiv:1911.02150, 2019*. [原文链接](https://doi.org/10.48550/arXiv.1911.02150)
2. **[T1 里程碑]** J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebr’on, and S. Sanghai, "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints," *EMNLP 2023*. [原文链接](https://doi.org/10.18653/v1/2023.emnlp-main.298)
3. **[T1 里程碑]** DeepSeek-AI, A. Liu, B. Feng, B. Wang, B. Wang, and B. Liu, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model," *arXiv:2405.04434, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2405.04434)
4. **[T1 里程碑]** DeepSeek-AI, A. Liu, B. Feng, B. Xue, B. Wang, and B. Wu, "DeepSeek-V3 Technical Report," *arXiv:2412.19437, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2412.19437)
5. **[T2 前沿]** F. Meng, P. Tang, X. Tang, Z. Yao, X. Sun, and M. Zhang, "TransMLA: Multi-Head Latent Attention Is All You Need," *arXiv:2502.07864, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2502.07864)
6. **[T2 前沿]** T. Ji et al., "Towards Economical Inference: Enabling DeepSeek's Multi-Head Latent Attention in Any Transformer-based LLMs," *ACL 2025*. [原文链接](https://doi.org/10.18653/v1/2025.acl-long.1597)
7. **[T2 前沿]** DeepSeek-AI et al., "DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression," *arXiv:2609.19969, 2026*. [原文链接](https://arxiv.org/abs/2609.19969)

### 对应 PPT 第 12 页（[跳转到交互演示第 12 页](/slides/llm-inference/#s12)）

1. **[T1 里程碑]** J. Yuan, H. Gao, D. Dai, J. Luo, L. Zhao, and Z. Zhang, "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention," *ACL 2025*. [原文链接](https://doi.org/10.18653/v1/2025.acl-long.1126)
2. **[T1 里程碑]** E. Lu, Z. Jiang, J. Liu, Y. Du, T. Jiang, and C. Hong, "MoBA: Mixture of Block Attention for Long-Context LLMs," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-0602)
3. **[T1 里程碑]** DeepSeek-AI et al., "DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models," *arXiv:2512.02556, 2025*. [原文链接](https://arxiv.org/abs/2512.02556)
4. **[T2 前沿]** DeepSeek-AI et al., "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence," *arXiv:2606.19348, 2026*. [原文链接](https://arxiv.org/abs/2606.19348)
5. **[T2 前沿]** Y. Gao et al., "SeerAttention: Learning Intrinsic Sparse Attention in Your LLMs," *arXiv:2410.13276, 2024*. [原文链接](https://arxiv.org/abs/2410.13276)
6. **[T2 前沿]** Y. Gao et al., "SeerAttention-R: Sparse Attention Adaptation for Long Reasoning," *ICLR 2026*. [原文链接](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b56d827a2b8433517e722e0272c7f464-Abstract-Conference.html)
7. **[T2 前沿]** W. Zhao et al., "InfLLM-V2: Dense-Sparse Switchable Attention for Seamless Short-to-Long Adaptation," *ICLR 2026*. [原文链接](https://proceedings.iclr.cc/paper_files/paper/2026/hash/716e60181e1782f5bd0a629033f85310-Abstract-Conference.html)
8. **[T2 前沿]** Z. Xie et al., "HiSparse: Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management," *arXiv:2608.07009, 2026*. [原文链接](https://arxiv.org/abs/2608.07009)

### 对应 PPT 第 13 页（[跳转到交互演示第 13 页](/slides/llm-inference/#s13)）

1. **[T1 里程碑]** A. Gu and T. Dao, "Mamba: Linear-time sequence modeling with selective state spaces," *COLM 2024*. [原文链接](https://doi.org/10.48550/arXiv.2312.00752)
2. **[T1 里程碑]** T. Dao and A. Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality," *ICML 2024*. [原文链接](https://doi.org/10.48550/arXiv.2405.21060)
3. **[T1 里程碑]** A. Lahoti, K. Y. Li, B. Chen, C. Wang, A. Bick, and J. Z. Kolter, "Mamba-3: Improved Sequence Modeling using State Space Principles," *ICLR 2026*. [原文链接](https://doi.org/10.48550/arXiv.2603.15569)
4. **[T1 里程碑]** S. Yang et al., "Gated Linear Attention Transformers with Hardware-Efficient Training," *ICML 2024*. [原文链接](https://proceedings.mlr.press/v235/yang24ab.html)
5. **[T1 里程碑]** S. Yang, J. Kautz, and A. Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2412.06464)
6. **[T2 前沿]** A. Hatamizadeh, Y. Choi, and J. Kautz, "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention," *NeurIPS 2026*. [原文链接](https://doi.org/10.48550/arXiv.2605.22791)
7. **[T1 里程碑]** AI21, "Jamba: AI21's Groundbreaking SSM-Transformer Model," *arXiv:2403.19887, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2403.19887)
8. **[T2 前沿]** L. Ren, Y. Liu, Y. Lu, Y. Shen, C. Liang, and W. Chen, "Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2406.07522)
9. **[T2 前沿]** MiniMax, A. Li, B. Gong, B. Yang, B. Shan, and C. Liu, "MiniMax-01: Scaling Foundation Models with Lightning Attention," *arXiv:2501.08313, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2501.08313)
10. **[T2 前沿]** K. Team et al., "Kimi Linear: An Expressive, Efficient Attention Architecture," *arXiv:2510.26692, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2510.26692)

### 对应 PPT 第 14 页（[跳转到交互演示第 14 页](/slides/llm-inference/#s14)）

1. **[T1 里程碑]** G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth, and S. Han, "Smoothquant: Accurate and efficient post-training quantization for large language models," *ICML 2023*. [原文链接](https://doi.org/10.48550/arXiv.2211.10438)
2. **[T1 里程碑]** E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh, "Gptq: Accurate post-training quantization for generative pre-trained transformers," *ICLR 2023*. [原文链接](https://doi.org/10.48550/arXiv.2210.17323)
3. **[T1 里程碑]** J. Lin, J. Tang, H. Tang, S. Yang, X. Dang, and S. Han, "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration," *MLSys 2024*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html)
4. **[T1 里程碑]** S. Ashkboos et al., "Quarot: Outlier-free 4-bit inference in rotated llms," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-3180)
5. **[T1 里程碑]** Z. Liu et al., "SpinQuant--LLM quantization with learned rotations," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2405.16406)
6. **[T1 里程碑]** B. D. Rouhani et al., "Microscaling Data Formats for Deep Learning," *arXiv:2310.10537, 2023*. [原文链接](https://arxiv.org/abs/2310.10537)
7. **[T1 里程碑]** NVIDIA Technical Blog, "Introducing NVFP4 for Efficient and Accurate Low-Precision Inference," *NVIDIA Technical Blog, 2025*. [原文链接](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)
8. **[T1 里程碑]** V. Egiazarian, R. L. Castro, D. Kuznedelev, A. Panferov, E. Kurtic, and S. Pandit, "Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization," *ICLR 2026*. [原文链接](https://doi.org/10.48550/arXiv.2509.23202)
9. **[T1 里程碑]** Z. Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache," *ICML 2024*. [原文链接](https://doi.org/10.13140/RG.2.2.28167.37282)
10. **[T1 里程碑]** S. Ma, H. Wang, S. Huang, X. Zhang, Y. Hu, and T. Song, "BitNet b1.58 2B4T Technical Report," *arXiv:2504.12285, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2504.12285)

### 对应 PPT 第 15 页（[跳转到交互演示第 15 页](/slides/llm-inference/#s15)）

1. **[T1 里程碑]** E. Frantar and D. Alistarh, "SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot," *ICML 2023*. [原文链接](https://doi.org/10.48550/arXiv.2301.00774)
2. **[T1 里程碑]** M. Sun, Z. Liu, A. Bair, and J. Z. Kolter, "A Simple and Effective Pruning Approach for Large Language Models," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2306.11695)
3. **[T1 里程碑]** H. Jiang, Y. Li, C. Zhang, Q. Wu, X. Luo, and S. Ahn, "MInference 1.0: Accelerating Pre-filling for Long-Context LLMs via Dynamic Sparse Attention," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-1663)
4. **[T2 前沿]** R. Xu, G. Xiao, H. Huang, J. Guo, and S. Han, "XAttention: Block Sparse Attention with Antidiagonal Scoring," *ICML 2025*. [原文链接](https://doi.org/10.48550/arXiv.2503.16428)
5. **[T2 前沿]** J. Zhang et al., "SpargeAttention: Accurate and Training-free Sparse Attention Accelerating Any Model Inference," *ICML 2025*. [原文链接](https://proceedings.mlr.press/v267/zhang25ch.html)
6. **[T1 里程碑]** G. Xiao, Y. Tian, B. Chen, S. Han, and M. Lewis, "Efficient streaming language models with attention sinks," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2309.17453)
7. **[T1 里程碑]** Z. Zhang et al., "H2o: Heavy-hitter oracle for efficient generative inference of large language models," *NeurIPS 2023*. [原文链接](https://doi.org/10.52202/075280-1506)
8. **[T1 里程碑]** Y. Li, Y. Huang, B. Yang, B. Venkitesh, A. Locatelli, and H. Ye, "SnapKV: LLM Knows What You are Looking for Before Generation," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-0722)
9. **[T1 里程碑]** G. Xiao, J. Tang, J. Zuo, J. Guo, S. Yang, and H. Tang, "DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2410.10819)
10. **[T1 里程碑]** H. Sun, L.-W. Chang, W. Bao, S. Zheng, N. Zheng, and X. Liu, "ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference," *ICML 2025*. [原文链接](https://doi.org/10.48550/arXiv.2410.21465)

### 对应 PPT 第 16 页（[跳转到交互演示第 16 页](/slides/llm-inference/#s16)）

1. **[T2 前沿]** Z. Yuan, Y. Shang, Y. Song, Q. Wu, Y. Yan, and G. Sun, "Asvd: Activation-aware singular value decomposition for compressing large language models," *arXiv:2312.05821, 2023*. [原文链接](https://doi.org/10.48550/arXiv.2312.05821)
2. **[T1 里程碑]** X. Wang, Y. Zheng, Z. Wan, and M. Zhang, "SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2403.07378)
3. **[T2 前沿]** Y. Gu, L. Dong, F. Wei, and M. Huang, "Knowledge Distillation of Large Language Models," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2306.08543)
4. **[T1 里程碑]** R. Agarwal, N. Vieillard, P. Stanczyk, S. Ramos, M. Geist, and O. Bachem, "GKD: Generalized Knowledge Distillation for Auto-regressive Sequence Models," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2306.13649)
5. **[T1 里程碑]** M. Elhoushi, A. Shrivastava, D. Liskovich, B. Hosmer, B. Wasti, and L. Lai, "LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding," *ACL 2024*. [原文链接](https://doi.org/10.18653/v1/2024.acl-long.681)
6. **[T1 里程碑]** D. Raposo, S. Ritter, B. Richards, T. Lillicrap, P. C. Humphreys, and A. Santoro, "Mixture-of-Depths: Dynamically allocating compute in transformer-based language models," *arXiv:2404.02258, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2404.02258)

### 本章正文延伸参考（前沿论文与工程报告）

1. **[T1 里程碑]** B. Chmiel, M. Fishman, R. Banner, and D. Soudry, "FP4 All the Way: Fully Quantized Training of LLMs," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-3049)
2. **[T2 前沿]** R. L. Castro et al., "Quartet: Native FP4 Training Can Be Optimal for Large Language Models," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-1449)
3. **[T2 前沿]** A. Panferov, E. Schultheis, S. Tabesh, and D. Alistarh, "Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation," *ICML 2026*. [原文链接](https://doi.org/10.48550/arXiv.2601.22813)
4. **[T2 前沿]** J. Cook et al., "Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling," *arXiv:2512.02010, 2025*. [原文链接](https://arxiv.org/abs/2512.02010)
5. **[T1 里程碑]** C. Hooper et al., "KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-0040)
6. Z. Liu et al., "ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-3055)
7. **[T1 里程碑]** J. Tang, Y. Zhao, K. Zhu, G. Xiao, B. Kasikci, and S. Han, "Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference," *ICML 2024*. [原文链接](https://doi.org/10.48550/arXiv.2406.10774)
8. **[T2 前沿]** J. Tian et al., "SkipKV: Selective Skipping of KV Generation and Storage for Efficient Inference with Large Reasoning Models," *MLSys 2026*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2026/hash/45c1f6a8cbf2da59ebf2c802b4f742cd-Abstract-Conference.html)
9. **[T2 前沿]** C.-C. Chang, W.-C. Lin, C.-Y. Lin, C.-Y. Chen, Y.-F. Hu, and P.-S. Wang, "Palu: Compressing KV-Cache with Low-Rank Projection," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2407.21118)
10. S. T. Sreenivas, S. Muralidharan, R. Joshi, M. Chochowski, A. S. Mahabaleshwarkar, and G. Shen, "LLM Pruning and Distillation in Practice: The Minitron Approach," *NeurIPS 2024*. [原文链接](https://doi.org/10.48550/arXiv.2408.11796)

---

> **系列导航**：[← 上一章：数据级与测试时计算](/posts/llm-inference-ch01-data-level/) ｜ [打开交互演示对应章节（P09–P16）](/slides/llm-inference/#s9) ｜ [配套先修路线（Stage 02 · Transformer 与高效架构）](/posts/llm-inference-learning-roadmap/#stage-02) ｜ [本章论文清单](/posts/llm-inference-paper-list/#ch02) ｜ [下一章：单机内核与并行解码 →](/posts/llm-inference-ch03-engine-kernels/)
