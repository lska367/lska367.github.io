---
title: "LLM 高效推理精读（一）：物理边界、跨代 Roofline 与推理经济学（P01–P04）"
date: 2026-12-12T10:00:00+08:00
description: "逐页拆解 32 页演示文稿 CH 00（P01–P04）：端到端延迟与单字带宽方程、Hopper H100 vs Blackwell B200 NVFP4 非对称 Roofline 定量算例（70B 与 671B MoE），以及 LRM 测试时扩展与多轮 Agent 负载经济学。"
tags: ["LLM推理", "Roofline模型", "Blackwell", "测试时扩展", "分章精读"]
series: ["LLM 高效推理 PPT 分章精读"]
math: true
ShowToc: true
TocOpen: true
---

> **系列导航**：[← 返回演示文稿总览](/posts/llm-inference-interactive-slides/) ｜ [打开交互演示对应章节（P01–P04）](/slides/llm-inference/#s1) ｜ [配套先修路线（Stage 03 · 体系结构与 Roofline）](/posts/llm-inference-learning-roadmap/#stage-03) ｜ [本章论文清单](/posts/llm-inference-paper-list/#ch00) ｜ [下一章：数据级与测试时计算 →](/posts/llm-inference-ch01-data-level/)

阅读大模型高效推理文献时，最常见的认知偏差是将提示压缩、MLA、NVFP4、FlashAttention、Wide-EP 与分布式 KV 池视为彼此孤立的“局部工程补丁”。本系列共 **6 篇分章精读**，与 [32 页交互式网页演示文稿](/slides/llm-inference/)（含 7 组实时定量仿真器）逐页对齐，并配套 [英文先修学习路线](/posts/llm-inference-learning-roadmap/) 与 [精选论文清单](/posts/llm-inference-paper-list/#ch00)，旨在把全栈技术还原为一条**可定量溯源的物理因果链**。

![第 00 章：物理边界、跨代 Roofline 与推理经济学架构图](/img/llm-inference-ch00-roofline-flow.svg)

---

## 第 01–02 页：端到端延迟拆解与六层因果链 {#s2}

> **交互式演示直达**：[第 01 页封面主方程](/slides/llm-inference/#s1) · [第 02 页六层因果逻辑链（含 4 组联动视图）](/slides/llm-inference/#s2)

### 1.1 面向 LRM 与 Agent 时代的端到端延迟方程

在传统单轮问答场景下，推理时延只需关注排队、预填充与解码；进入长思维链推理模型（LRM）与多轮工具调用 Agent 时代后，外部工具执行与跨节点状态传输同样落入会话关键路径。一次端到端请求延迟 $T_{\mathrm{e2e}}$ 可按执行阶段显式拆解为：

$$
T_{\mathrm{e2e}} = \underbrace{T_{\mathrm{queue}}}_{\text{服务: 批调度排队}} + \underbrace{T_{\mathrm{prefill}}(L_{\mathrm{in}})}_{\text{数据 } L_{\mathrm{in}} \text{ / 模型 / 算子核}} + \underbrace{R(L_{\mathrm{out}}, \tau)\,\bar{T}_{\mathrm{dec}}}_{\text{输出预算 } L_{\mathrm{out}} \text{ / 并行 } \tau} + \underbrace{T_{\mathrm{tool/comm}}}_{\text{工具沙箱 / 跨机通信}}
$$

各项对应的物理与系统含义：

1. **$T_{\mathrm{queue}}$（排队等待）**：请求在集群入口等待显存槽位与调度器排程的时间，受到达突发度、并发池大小与抢占策略控制（CH 04）。
2. **$T_{\mathrm{prefill}}(L_{\mathrm{in}})$（预填充阶段）**：并行处理长度为 $L_{\mathrm{in}}$ 的输入提示并产出首字（TTFT 主导项），在长上下文下包含 $\mathcal{O}(L_{\mathrm{in}}^2)$ 注意力项。
3. **$R(L_{\mathrm{out}}, \tau)\,\bar{T}_{\mathrm{dec}}$（自回归解码阶段）**：生成长度 $L_{\mathrm{out}}$ 在每轮平均产出 $\tau$ 个有效词元（标准逐字 $\tau = 1$，投机解码 $\tau \gt 1$）下需执行约 $R \approx \lceil L_{\mathrm{out}} / \tau \rceil$ 轮前向传播。
4. **$T_{\mathrm{tool/comm}}$（工具阻塞与跨机通信）**：涵盖 Agent 调用代码沙箱/检索 API 的同步等待、PD 解耦跨节点 KV 迁移以及超宽专家并行通信开销。

当 Decode 阶段落入显存带宽受限区时，平均单字延迟可进一步写作“**单步有效搬运字节 $\div$ 系统有效产出带宽**”：

$$
T_{\mathrm{tok}}^{\mathrm{dec}} \approx \frac{b_W P_{\mathrm{read}} + M_{\mathrm{KV,read}}(L)}{\tau \cdot \eta_{\mathrm{mem}} \cdot \mathrm{BW}}
$$

由此自然推导出全栈 6 幕架构的因果分工——每一层都在回应上一层逼近物理或信息边界后的残余约束：

| 章节与架构层 | 核心作用变量 | 核心技术抓手 | 触发向下一层演进的残余边界 |
| :--- | :--- | :--- | :--- |
| **CH 00 · 物理与经济** | $I^*,\; \mathrm{Cost}/\mathrm{Pass@1}$ | 跨代 Roofline 建模、LRM/Agent 负载画像 | 划定物理天花板，但未削减任何实际计算或访存 |
| **CH 01 · 数据与测试时** | $L_{\mathrm{in}}, L_{\mathrm{hist}}, L_{\mathrm{out}}$ | 自信息剪枝、图检索/演化记忆、思考预算、文法 FSM | 逼近任务香农信息熵下界，核心词元无法继续删减 |
| **CH 02 · 模型与微缩放** | $P_{\mathrm{act}}, M_{\mathrm{kv}}, b_W, b_{\mathrm{KV}}$ | MoE、MLA、NSA/MoBA、DeltaNet、NVFP4/MXFP4、2:4 | 理论减量受片外 HBM 往返、解压反噬与 $\tau=1$ 制约 |
| **CH 03 · 单机内核引擎** | $\eta_{\mathrm{mem}}, \eta_{\mathrm{comp}}, \tau$ | FA-3/4、FlashMLA、DeepGEMM、TileLang、EAGLE-3、卸载 | 单卡逼近带宽墙后，多租户碎片与跨节点通信成为主导 |
| **CH 04 · 分布式服务** | $\mathrm{Goodput},\; T_{\mathrm{A2A}},\; T_{\mathrm{fetch}}$ | Paged/Radix、NanoFlow、PD/AF 解耦、Wide-EP、KV 池 | 软件栈榨干单卡与传统网卡，受制于物理互联与引脚墙 |
| **CH 05 · 硬件协同** | $\mathrm{BW}_{\mathrm{NVLink}}, \mathrm{BW}_{\mathrm{PIM}}$ | NVL72 超节点、HBM-PIM 近存、LUT 硬件、顺序增量综合 | 受供电散热密度、工艺成本与生态编程模型约束 |

### 1.2 边界说明

- **单请求延迟 vs 集群有效吞吐**：减小批大小 $B$ 能压低单用户 TPOT，却降低硬件算力利用率与单位美元吞吐；生产优化必须同时给出 TTFT 与 TPOT 双 SLO 分位数约束。
- **带宽近似的前提**：单字延迟近似仅在 Memory-Bound 成立；若极高并发或极短上下文使芯片进入 Compute-Bound，瓶颈分母将切换为 $\eta_{\mathrm{comp}} \cdot \mathrm{Peak}$。

---

## 第 03 页：硬件 Roofline 物理约束——Hopper vs Blackwell 非对称拐点 {#s3}

> **交互式演示直达**：[第 03 页 Hopper vs Blackwell Roofline 仿真器（含硬件精度预设与 $B/L$ 双滑块）](/slides/llm-inference/#s3)

### 2.1 算术强度与跨代拐点右移

依据 Williams 等人（CACM 2009）的 Roofline 性能模型，芯片可达吞吐 $P_{\mathrm{att}}(I)$ 由计算峰值 $\mathrm{Peak}$ 与显存带宽 $\mathrm{BW}_{\mathrm{HBM}}$ 共同截断：

$$
P_{\mathrm{att}}(I) = \min\!\big(\mathrm{Peak}_{\mathrm{prec}},\; I \cdot \mathrm{BW}_{\mathrm{HBM}}\big), \qquad I = \frac{\mathrm{FLOPs}}{\mathrm{Bytes}}, \qquad I^* = \frac{\mathrm{Peak}_{\mathrm{prec}}}{\mathrm{BW}_{\mathrm{HBM}}}
$$

对于批大小为 $B$、单步激活参数 $P_{\mathrm{act}}$、层数 $N_{\mathrm{layer}}$、KV 头数 $H_{\mathrm{kv}}$、头维 $d_h$、权重与 KV 有效字节宽分别为 $b_W, b_{\mathrm{KV}}$ 的标准自回归解码，每步执行约 $2 B P_{\mathrm{act}}$ 次线性投影浮点运算（不含次主导项），同时搬运权重 $b_W P_{\mathrm{act}}$ 与全部历史 KV Cache，其算术强度近似为：

$$
I_{\mathrm{dec}} \approx \frac{2 B P_{\mathrm{act}}}{b_W P_{\mathrm{act}} + 2 B L N_{\mathrm{layer}} H_{\mathrm{kv}} d_h b_{\mathrm{KV}}}
$$

关键趋势在于**跨代硬件的算力增速远快于 HBM 带宽增速**：
- **NVIDIA H100 SXM（FP16 稠密）**：$\mathrm{Peak} = 989\,\text{TFLOPS}$，$\mathrm{BW} = 3.35\,\text{TB/s}$，拐点 $I^* = 295.2\,\text{FLOPs/Byte}$；
- **NVIDIA H100 SXM（FP8 稠密）**：$\mathrm{Peak} = 1979\,\text{TFLOPS}$，$\mathrm{BW} = 3.35\,\text{TB/s}$，拐点 $I^* = 590.7\,\text{FLOPs/Byte}$；
- **NVIDIA B200（NVFP4 稠密）**：$\mathrm{Peak} = 9000\,\text{TFLOPS}$，$\mathrm{BW} = 8.00\,\text{TB/s}$，拐点 $I^* = 1125.0\,\text{FLOPs/Byte}$。

从 H100 FP16 演进至 B200 NVFP4，峰值算力扩张了 **$9.1\times$**，而 HBM 带宽仅增长 **$2.39\times$**，导致硬件拐点 $I^*$ 向右剧烈移动 **$3.8\times$**（$295 \to 1125$）。这意味着新一代低精度张量核虽然极大缩短了绝对单步时间，但也要求**更大的临界批大小 $B^*$ 与更激进的 KV 压缩**，才能避免算力单元在 Decode 阶段严重空转。

### 2.2 定量算例一：Llama-3-70B 跨代 Roofline 实账

取 Llama-3-70B 规格（$P_{\mathrm{act}} = 70\times 10^9$，$N_{\mathrm{layer}} = 80$，$H_{\mathrm{kv}} = 8$，$d_h = 128$）：FP16 下单 Token KV 为 $2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\,\text{B} = 320\,\text{KiB}$（FP8 KV 为 $160\,\text{KiB}$）。按十进制 GB 尺度（与交互仿真器同步：$1\text{K}$ 上下文计 $0.32\,\text{GB}$ / $0.16\,\text{GB}$）核算不同 $(B, L)$ 下的理想物理下界（单卡等效吞吐口径，忽略跨卡通信开销，用于衡量算术强度与相对利用率）：

| 硬件与数值格式 | 批大小 $B$ | 上下文 $L$ | 权重读取 | KV 读取 | $I_{\mathrm{dec}}$（FLOPs/B） | 对比拐点 $I^*$ | 理论算力占比 | 带宽时间下界 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H100 FP16** ($b_W{=}2, b_{\mathrm{KV}}{=}2$) | 1 | 1K | 140.0 GB | 0.32 GB | 1.00 | $\ll 295.2$ | 0.3% | 41.9 ms |
| **H100 FP16** | 16 | 8K | 140.0 GB | 40.96 GB | 12.38 | $\ll 295.2$ | 4.2% | 54.0 ms |
| **H100 FP16** | 128 | 1K | 140.0 GB | 40.96 GB | 99.03 | $\lt 295.2$ | 33.5% | 54.0 ms |
| **H100 FP16** | 128 | 64K | 140.0 GB | 2621.4 GB | 6.49 | $\ll 295.2$ | 2.2% | 824.3 ms |
| **H100 FP8** ($b_W{=}1, b_{\mathrm{KV}}{=}1$) | 16 | 8K | 70.0 GB | 20.48 GB | 24.76 | $\ll 590.7$ | 4.2% | 27.0 ms |
| **H100 FP8** | 128 | 1K | 70.0 GB | 20.48 GB | 198.05 | $\lt 590.7$ | 33.5% | 27.0 ms |
| **B200 NVFP4** ($b_W{=}0.5625, b_{\mathrm{KV}}{=}1$) | 1 | 1K | 39.4 GB | 0.16 GB | 3.54 | $\ll 1125.0$ | 0.3% | 4.9 ms |
| **B200 NVFP4** | 16 | 8K | 39.4 GB | 20.48 GB | 37.42 | $\ll 1125.0$ | 3.3% | 7.5 ms |
| **B200 NVFP4** | 128 | 1K | 39.4 GB | 20.48 GB | 299.39 | $\lt 1125.0$ | 26.6% | 7.5 ms |
| **B200 NVFP4** | 128 | 64K | 39.4 GB | 1310.7 GB | 13.27 | $\ll 1125.0$ | 1.2% | 168.8 ms |

从表中可以清晰读出三条物理规律：
1. **单步延迟大幅缩短，但算力利用率反而更难打满**：在 $B=128, L=1\text{K}$ 下，B200 NVFP4 将步时下界从 H100 FP16 的 $54.0\,\text{ms}$ 压低至 $7.5\,\text{ms}$（约 $7.2\times$），但其算力利用率却从 $33.5\%$ 降至 $26.6\%$，因为 $I^*$ 抬升得更快。
2. **长上下文 KV 项抵消批处理摊薄**：当 $L$ 升至 $64\text{K}$ 时，分子 $2 B P_{\mathrm{act}}$ 与分母 KV 项中的 $B$ 相互约去，即便开到 $B=128$，B200 NVFP4 的 $I_{\mathrm{dec}}$ 也被重新锁死在 $13.27\,\text{FLOPs/B}$（算力利用率仅 $1.2\%$）。
3. **权重压缩后，KV 占比迅速反客为主**：在 $B=16, L=8\text{K}$ 下，H100 FP16 中 KV 仅占总搬运字节的 $22.6\%$；而在 B200 NVFP4（权重缩至 $39.4\,\text{GB}$）配合 FP8 KV 时，KV 占比已升至 $34.2\%$，一旦 $L$ 增至 $32\text{K}$，KV 占比即高达 $67.5\%$。

### 2.3 定量算例二：671B 稀疏 MoE（DeepSeek-V3 类）的特殊 Roofline 形态

以 DeepSeek-V3 类架构（$P_{\mathrm{total}} = 671\text{B}$，$P_{\mathrm{act}} = 37\text{B}$，61 层 MLA 潜在维 $d_c + d_R = 576$，BF16 下仅约 $70.3\,\text{KB/tok}$、FP8 下约 $35.1\,\text{KB/tok}$）为例，其 Roofline 行为与稠密模型有本质区别：
- **低并发（$B=1$）**：单步仅需读取激活权重（FP8 约 $37.3\,\text{GB}$，NVFP4 约 $20.8\,\text{GB}$），远小于 70B 稠密模型的 FP8 $70.6\,\text{GB}$；
- **高并发（$B \gg 32$）**：同批请求命中路由专家的**并集**迅速逼近全部 $256$ 个路由专家，导致集群聚合权重读取量向全量 $671\text{B}$ 靠拢（FP8 约 $676\,\text{GB}$，NVFP4 约 $377\,\text{GB}$），单个专家收到的词元均值又被分散为 $B \cdot k / N_{\mathrm{exp}}$——若不配合大批量与宽专家并行（Wide-EP，见 CH 04），高并发 MoE 反而会在小矩阵 GEMM 中重新跌回带宽受限区。

### 2.4 边界与假设

- 理论稠密 TFLOPS 仅在大规模规整 GEMM 达到高 Tile 占有率时可逼近；小批解码注意力、层归一化（RMSNorm）、激活函数与跨卡通信往往显著低于理论 Roofline 屋脊。
- 实际部署 70B/671B 需多卡切分（TP/EP），总带宽随卡数近似线性叠加，但同时引入 AllReduce / All-to-All 同步开销。

---

## 第 04 页：负载范式迁移——LRM 测试时扩展、推理经济学与 Agentic 交互 {#s4}

> **交互式演示直达**：[第 04 页三种工作负载时延与成本对比动画](/slides/llm-inference/#s4)

2024 年末至 2026 年，OpenAI o1、DeepSeek-R1（Nature 2025）与 Kimi k1.5 等大推理模型（Large Reasoning Models, LRM）以及多轮工具调用 Agent 将推理系统的目标函数从“最低单 Token 成本”推进至**“最低单位正确解成本”与“会话级交互时延”**：

$$
\mathrm{Cost}_{\mathrm{task}} = \frac{c_{\mathrm{in}}(1-\rho_{\mathrm{hit}})L_{\mathrm{in}} + c_{\mathrm{out}} L_{\mathrm{out}}(B_{\mathrm{tok}})}{\mathrm{Pass@1}(B_{\mathrm{tok}})}, \qquad T_{\mathrm{sess}} = \sum_{r=1}^{M}\big(T_{\mathrm{pref}}^{(r)} + T_{\mathrm{dec}}^{(r)} + T_{\mathrm{tool}}^{(r)}\big)
$$

其中 $\rho_{\mathrm{hit}}$ 为前缀缓存命中率，$c_{\mathrm{in}}, c_{\mathrm{out}}$ 分别为输入与输出单位词元成本，$B_{\mathrm{tok}}$ 为分配的测试时思考预算，$T_{\mathrm{tool}}^{(r)}$ 为第 $r$ 轮外部工具调用等待耗时。

### 3.1 定量算例：三类典型负载的成本与显存画像对比

假设典型云端计价比例 $c_{\mathrm{in}} = 1$ 单位/千词、$c_{\mathrm{out}} = 4$ 单位/千词（反映 Decode 带宽稀缺性），对比三类业务画像：

| 负载类型 | 典型长度 $(L_{\mathrm{in}}, L_{\mathrm{out}})$ | 命中率 $\rho_{\mathrm{hit}}$ | Decode 时延占比 | 核心经济/系统矛盾 | 对应优化主战场 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **传统单轮问答** | $(1\text{K},\; 0.3\text{K})$ | $10\%$–$30\%$ | $55\%$–$70\%$ | 吞吐-尾延迟均衡 | 连续批、分块预填充、FP8 量化 |
| **LRM 深度思维链** | $(1\text{K},\; 8\text{K–}32\text{K})$ | $20\%$–$40\%$ | **$> 85\%$** | 越过饱和点后 $\mathrm{Pass@1}$ 停滞而成本线性暴涨 | 思考预算（CH 01）、MLA/NVFP4（CH 02）、EAGLE-3（CH 03） |
| **多轮 Agent 工具流** | 10 轮累计 $L_{\mathrm{in}} \approx 60\text{K}$ | **$> 90\%$** | $35\%$–$55\%$ | 沙箱等待 $T_{\mathrm{tool}}$ 期间滞留 GPU KV 挤压并发 | 演化记忆（CH 01）、全局 KV 池与 DualPath（CH 04） |

以 LRM 推理经济学为例：设某中等难度数学题在思考预算 $B_{\mathrm{tok}} = 2\text{K}$ 时 $\mathrm{Pass@1} = 0.62$，增至 $B_{\mathrm{tok}} = 6\text{K}$ 时 $\mathrm{Pass@1} = 0.80$，继续扩至 $B_{\mathrm{tok}} = 18\text{K}$ 时 $\mathrm{Pass@1}$ 仅微增至 $0.83$（陷入过度思考平台期）。代入成本公式（忽略较小输入项）：
- $B_{\mathrm{tok}} = 2\text{K}$：单次有效解成本 $\approx (4 \times 2) / 0.62 = 12.9$ 单位；
- $B_{\mathrm{tok}} = 6\text{K}$：单次有效解成本 $\approx (4 \times 6) / 0.80 = 30.0$ 单位（准确率提升 $+18\text{ pp}$）；
- $B_{\mathrm{tok}} = 18\text{K}$：单次有效解成本飙升至 $(4 \times 18) / 0.83 = 86.7$ 单位——花费 $3\times$ 推理成本仅换得 $+3\text{ pp}$ 精度。

再看多轮 Agent 显存滞留账：若单会话上下文 $L = 32\text{K}$、GQA-70B FP8 KV 占 $5.12\,\text{GB}$，共 10 轮、每轮等待外部代码沙箱 $T_{\mathrm{tool}} = 2\,\text{s}$。若等待期间将 KV 死锁在 HBM 中，单请求白白占用 $5.12\,\text{GB} \times 20\,\text{s} = 102.4\,\text{GB}\cdot\text{s}$ 的稀缺显存时间；而将其异步卸载至主存或全局 KV 池（仅需约 $100\,\text{ms}$ 回迁），即可把该显存槽位立即释放给其他活跃请求。

### 3.2 边界与权衡

- **测试时扩展的任务依赖性**：Snell 等人（ICLR 2025）与 HPCA 2026 的基础设施研究均表明，测试时算力分配的收益高度依赖题目难度分布与验证器精度；对简单问题强行长思考只会劣化 $\mathrm{Cost}_{\mathrm{task}}$。
- **因果收束**：既然 $L_{\mathrm{in}}$、$L_{\mathrm{hist}}$ 与 $L_{\mathrm{out}}$ 同时牵动 Prefill 算量、Decode KV 带宽与任务成本，第一层优化自然先在不改模型权重的前提下展开**数据级优化与测试时计算控制**（CH 01）。

---

## 本章核验参考文献（按 PPT 页码分组） {#references}

以下条目全部对应交互式演示文稿底部可点击核验的原始论文与工程技术报告；更多跨层脉络请参阅 [精选论文清单与技术演进脉络](/posts/llm-inference-paper-list/#ch00)：

### 对应 PPT 第 02 页（[跳转到交互演示第 02 页](/slides/llm-inference/#s2)）

1. **[T1 里程碑]** Z. Zhou et al., "A Survey on Efficient Inference for Large Language Models," *arXiv:2404.14294, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2404.14294)
2. **[T1 里程碑]** S. Williams, A. Waterman, and D. Patterson, "Roofline: an insightful visual performance model for multicore architectures," *Communications of the ACM, 2009*. [原文链接](https://doi.org/10.1145/1498765.1498785)
3. **[T1 里程碑]** Y. Liu, J. Wu, Y. He, R. Gong, J. Xia, and L. Li, "Efficient Inference for Large Reasoning Models: A Survey," *IEEE TPAMI, 2026*. [原文链接](https://doi.org/10.1109/tpami.2026.3701928)
4. **[T1 里程碑]** J. Li, T. Wang, and Y. Chen, "From Tensor Buffer to Distributed Memory Hierarchy: A Survey of KV Cache Management for LLM Serving," *arXiv:2607.02574, 2026*. [原文链接](https://doi.org/10.48550/arXiv.2607.02574)
5. **[T1 里程碑]** X. Miao et al., "Towards efficient generative large language model serving: A survey from algorithms to systems," *ACM Computing Surveys, 2025*. [原文链接](https://doi.org/10.1145/3754448)
6. **[T2 前沿]** J. Pan and G. Li, "A Survey of LLM Inference Systems," *arXiv:2506.21901, 2025*. [原文链接](https://arxiv.org/abs/2506.21901)

### 对应 PPT 第 03 页（[跳转到交互演示第 03 页](/slides/llm-inference/#s3)）

1. **[T1 里程碑]** S. Williams, A. Waterman, and D. Patterson, "Roofline: an insightful visual performance model for multicore architectures," *Communications of the ACM, 2009*. [原文链接](https://doi.org/10.1145/1498765.1498785)
2. **[T1 里程碑]** Z. Yuan et al., "LLM Inference Unveiled: Survey and Roofline Model Insights," *arXiv:2402.16363, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2402.16363)
3. **[T1 里程碑]** J. Austin et al., "How To Scale Your Model: All About Transformer Inference," *Google DeepMind / JAX-ML Technical Book, 2025*. [原文链接](https://jax-ml.github.io/scaling-book/inference/)
4. **[T1 里程碑]** C. Zhao et al., "Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures," *ISCA 2025*. [原文链接](https://doi.org/10.1145/3695053.3731412)
5. **[T2 前沿]** NVIDIA Technical Blog, "NVIDIA Blackwell Delivers World-Record DeepSeek-R1 Inference Performance," *NVIDIA Technical Blog, 2025*. [原文链接](https://developer.nvidia.com/blog/nvidia-blackwell-delivers-world-record-deepseek-r1-inference-performance/)
6. **[T1 里程碑]** M. Arif, A. Maurya, S. Vazhkudai, and B. Nicolae, "Understanding Inference Scaling for LLMs: Bottlenecks, Trade-offs, and Performance Principles," *ISCA 2026*. [原文链接](https://doi.org/10.1109/isca66397.2026.00084)

### 对应 PPT 第 04 页（[跳转到交互演示第 04 页](/slides/llm-inference/#s4)）

1. **[T1 里程碑]** DeepSeek-AI, D. Guo, D. Yang, H. Zhang, J. Song, and P. Wang, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning," *Nature, 2025*. [原文链接](https://doi.org/10.1038/s41586-025-09422-z)
2. **[T1 里程碑]** OpenAI, "Learning to Reason with LLMs," *OpenAI Technical Blog, 2024*. [原文链接](https://openai.com/index/learning-to-reason-with-llms/)
3. **[T1 里程碑]** C. Snell, J. Lee, K. Xu, and A. Kumar, "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2408.03314)
4. **[T1 里程碑]** J. Kim, B. Shin, J. Chung, and M. Rhu, "The Cost of Dynamic Reasoning: Demystifying AI Agents and Test-Time Scaling from an AI Infrastructure Perspective," *HPCA 2026*. [原文链接](https://doi.org/10.1109/hpca68181.2026.11408569)
5. **[T1 里程碑]** Y. Liu, J. Wu, Y. He, R. Gong, J. Xia, and L. Li, "Efficient Inference for Large Reasoning Models: A Survey," *IEEE TPAMI, 2026*. [原文链接](https://doi.org/10.1109/tpami.2026.3701928)
6. **[T2 前沿]** J. Cai et al., "Characterizing Cloud-Native LLM Inference at ByteDance and Exposing Optimization Challenges and Opportunities for Future AI Accelerators," *HPCA 2026*. [原文链接](https://doi.org/10.1109/hpca68181.2026.11408526)
7. **[T2 前沿]** Kimi Team et al., "Kimi k1.5: Scaling Reinforcement Learning with LLMs," *arXiv:2501.12599, 2025*. [原文链接](https://arxiv.org/abs/2501.12599)

### 本章正文延伸参考（前沿论文与工程报告）

1. **[T2 前沿]** M. Xu et al., "A survey of resource-efficient llm and multimodal foundation models," *ACM Computing Surveys, 2025*. [原文链接](https://doi.org/10.1145/3706418)

---

> **系列导航**：[← 返回演示文稿总览](/posts/llm-inference-interactive-slides/) ｜ [打开交互演示对应章节（P01–P04）](/slides/llm-inference/#s1) ｜ [配套先修路线（Stage 03 · 体系结构与 Roofline）](/posts/llm-inference-learning-roadmap/#stage-03) ｜ [本章论文清单](/posts/llm-inference-paper-list/#ch00) ｜ [下一章：数据级与测试时计算 →](/posts/llm-inference-ch01-data-level/)
