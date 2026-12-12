---
title: "LLM 高效推理精读（四）：单机内核与并行解码——FA-3/4、FlashMLA、DeepGEMM 与 EAGLE-3（P17–P21）"
date: 2026-12-12T13:00:00+08:00
description: "逐页精读 CH 03（P17–P21）：揭示理论压缩率兑现为芯片实测吞吐的物理机制，推导 Online Softmax、FA-3/4 与 FlashMLA、Marlin 与 DeepGEMM 细粒度 FP8 融合核、EAGLE-3 投机树与扩散并行，以及跨层异步卸载。"
tags: ["LLM推理", "FlashAttention", "FlashMLA", "DeepGEMM", "投机解码", "分章精读"]
series: ["LLM 高效推理 PPT 分章精读"]
aliases: ["/posts/llm-inference-ch03a-inference-engine/"]
math: true
ShowToc: true
TocOpen: true
---

> **系列导航**：[← 上一章：模型架构与微缩放低比特](/posts/llm-inference-ch02-model-level/) ｜ [打开交互演示对应章节（P17–P21）](/slides/llm-inference/#s17) ｜ [配套先修路线（Stage 03 · GPU 内核与低比特数值）](/posts/llm-inference-learning-roadmap/#stage-03) ｜ [本章论文清单](/posts/llm-inference-paper-list/#ch03) ｜ [下一章：分布式服务与 KV 池 →](/posts/llm-inference-ch04-distributed-serving/)

前两章大幅压低了“需要算多少”与“需要搬多少”，但在真实 GPU 硅片上，理论压缩率与实测挂钟加速之间横亘着三道物理落差：标准注意力的片外 HBM 往返墙、低比特/块缩放解压反噬，以及自回归每步只产 1 词元（$\tau = 1$）导致的张量核空转。本章（CH 03，P17–P21）解析单机推理引擎如何在微架构层面将这些落差逐一弥合。

![第 03 章：单机内核、编译栈与并行解码架构图](/img/llm-inference-ch03-engine-flow.svg)

---

## 第 17 页：单机引擎执行下界与三道物理落差 {#s17}

> **交互式演示直达**：[第 17 页 CH 03 章节导引与执行下界](/slides/llm-inference/#s17)

将单次验证轮（Verification Round）的浮点算量 $F_{\mathrm{round}}$、总 HBM 搬运字节 $D_{\mathrm{round}}$ 与期望有效产出词元数 $\tau_{\mathrm{round}}$ 统一建模，单机单字生成延迟受制于如下芯片级物理下界（忽略草稿额外开销与跨机同步）：

$$
T_{\mathrm{tok}} \gtrsim \frac{1}{\tau_{\mathrm{round}}}\max\!\left(\frac{F_{\mathrm{round}}}{\eta_{\mathrm{comp}}\,\mathrm{Peak}},\;\frac{D_{\mathrm{round}}}{\eta_{\mathrm{mem}}\,\mathrm{BW}}\right)
$$

单机引擎的所有技术创新，均精准瞄准式中的三个系统效率因子：拉高显存有效利用率 $\eta_{\mathrm{mem}}$（**3.1 注意力核、3.2 融合核**）、拉高单轮步产 $\tau_{\mathrm{round}}$（**3.3 投机与并行解码**），以及在显存不足或端侧设备上以计算隐藏慢速总线（**3.4 分级卸载与 LUT**）。

---

## 第 18 页：IO 感知与专用注意力核——FlashAttention-3/4 与 FlashMLA {#s18}

> **交互式演示直达**：[第 18 页 FlashAttention-3/4 异步流水与 FlashMLA 解码核动画](/slides/llm-inference/#s18)

### 1.1 Online Softmax 与 $\Theta(N^2 d^2 / M)$ 访存下界

标准注意力分三步执行 $S = QK^\top \to P = \mathrm{softmax}(S) \to O = PV$ 时，必须把尺寸为 $N \times N$ 的中间分数矩阵落盘至片外 HBM 再重新读入。**FlashAttention（NeurIPS 2022）** 与 **FlashAttention-2（ICLR 2024）** 将 $Q, K, V$ 切块载入高速片上 SRAM（容量 $M$），借助 **Online Softmax** 在单次遍历中增量修正行最大值 $m_i$ 与归一分母 $\ell_i$，实现与标准注意力在实数域**严格等价**的输出：

$$
m_i^{\mathrm{new}} = \max(m_i, \tilde{m}_{ij}), \qquad \ell_i^{\mathrm{new}} = e^{m_i - m_i^{\mathrm{new}}}\ell_i + e^{\tilde{m}_{ij} - m_i^{\mathrm{new}}}\tilde{\ell}_{ij}
$$

$$
\tilde{O}_i \leftarrow e^{m_i - m_i^{\mathrm{new}}}\tilde{O}_i + e^{\tilde{m}_{ij} - m_i^{\mathrm{new}}}\tilde{P}_{ij} V_j, \qquad O_i = \tilde{O}_i / \ell_i
$$

当片上容量满足 $d \le M \le N d$ 时，HBM 访存复杂度由 $\Theta(N^2)$ 降至 $\Theta(N^2 d^2 / M)$，且无需保存 $N \times N$ 巨型中间张量。

### 1.2 从 Hopper FA-3 到 Blackwell FA-4 与 FlashMLA

进入 Hopper 与 Blackwell 时代，张量核矩阵吞吐大幅领先特殊功能单元（SFU）的 $\exp_2$ 指数计算速度，Softmax 标量通路反而成为新拖尾：
- **FlashAttention-3（NeurIPS 2024）**：在 Hopper 上利用 **TMA 异步张量拷贝**与 **Producer/Consumer Warp 特化**，将全局内存搬运、WGMMA 矩阵乘与指数 Softmax 交错重叠到独立线程束上并行，并原生引入块级非相干 FP8 低精度注意力；
- **FlashAttention-4（MLSys 2026）与 FP4 注意力（FP4 FA-4；SageAttention3, NeurIPS 2025）**：面向 Blackwell 新增的片上张量内存（TMEM）与异步 `tcgen05` 指令重新编排流水线，结合多项式/低精度 $\exp$ 近似与微缩放 FP4 缓解 SFU 瓶颈；PyTorch 团队亦打通了 **FlexAttention + FlashAttention-4** 可编程后端；
- **FlashInfer（MLSys 2025）与 FlashMLA（DeepSeek Open-Source Week）**：面向生产级分页 KV、树状投机掩码与 MLA 吸收态潜在向量（维度 $576$），FlashMLA 采用分页 **Split-KV** 并行与 FP8 KV 流水调度，在低批长文解码下使 H800/H100 逼近 $> 3\,\text{TB/s}$ 的实测显存带宽上限。

**边界说明**：高速 FP8/FP4 张量核下，若序列过短或头维度不对齐硬件分块，异步流水线初始化开销反而降低收益；FlashMLA 高度特化于吸收态分页潜在布局，主要服务长文 Decode 而非短上下文 Prefill。

---

## 第 19 页：低比特融合算子与分块编译——DeepGEMM、Marlin 与 TileLang {#s19}

> **交互式演示直达**：[第 19 页寄存器反量化融合、DeepGEMM 与分块编译动画](/slides/llm-inference/#s19)

### 2.1 寄存器即时融合反量化铁律

以 W4A16 权重量化为例，若采用朴素双核方案（核 1 读入 4-bit 权重、反量化为 FP16 写回 HBM；核 2 读入 FP16 做 GEMM），经过 HBM 总线的总字节流量会从“$0.5$ 倍读取”恶化为“$0.5$ 读 $+ 2$ 写 $+ 2$ 重读 $= 4.5$ 倍流量”，反而不如直接跑 FP16！

因此 **MARLIN（PPoPP 2025）**、**LUT-GEMM（ICLR 2024）** 与稀疏搬运内核 **Flash-LLM（VLDB 2024）** 严格遵守一条硬件铁律：

$$
W_{\mathrm{low}} \xrightarrow{\text{高密度穿过 HBM}} \mathrm{Reg / TMEM} \xrightarrow{\text{即时缩放/位解包}} \mathrm{MMA}\,(Y)
$$

MARLIN 通过离线权重重排（8 个 4-bit 打包入 32-bit 寄存器字）、异步双缓冲预取与位运算即时反量化紧耦合 Tensor Core `MMA`，在低批带宽受限区实现约 **$3.85\times$** 的实测吞吐提升（接近 $4\times$ 权重传输密度理论上限，而无任何中间 FP16 回写显存）。

### 2.2 DeepGEMM 细粒度 FP8 累加与现代分块编译栈

- **DeepGEMM（DeepSeek Open-Source Week）**：针对 Hopper 原生 FP8 张量核累加位宽偏窄、直接整张量缩放精度损失大的痛点，DeepGEMM 采用 **$1\times 128$ 激活 $\times$ $128\times 128$ 权重细粒度块缩放**，并利用两级累加（Tensor Core 块内累加定期提升至 CUDA Core FP32 累加）兼顾高精度与极高吞吐，同时原生支持 MoE 连续布局与掩码布局的 Grouped GEMM；
- **显式分块编译栈（Triton, MAPL 2019；ThunderKittens, ICLR 2025；TileLang, ICLR 2026；FlexAttention, MLSys 2025；TorchAO NVFP4）**：面对快速迭代的微缩放 FP4 与混合注意力变体，TileLang 与 ThunderKittens 以显式 Tile/Shared Memory/Warp 原语替代数千行手写 PTX，在保持高可维护性的同时逼近手工内核性能；
- **批不变性与数值确定性**：Thinking Machines Lab 的工程剖析指出，推理中的非确定性往往源自不同批大小触发了不同的归约并行切分（Split-K）顺序，通过批不变（Batch-Invariant）内核归约路径可在可控开销下恢复输出确定性。

**边界权衡**：W4A16 融合反量化核（Marlin）在低批带宽区（$B \lesssim 32\text{–}64$）优势突出，一旦进入高批算力受限区，其指令解包开销便落后于原生 FP8/NVFP4 Tensor Core GEMM；此外 JIT 分块编译存在首次冷启动编译延迟，生产环境需启用持久化内核缓存。

---

## 第 20 页：投机解码与并行生成——EAGLE-3 特征草稿树、原生 MTP 与扩散 LLM {#s20}

> **交互式演示直达**：[第 20 页投机解码仿真器（含草稿深度 $k$ 与接受率 $\alpha$ 双滑块）](/slides/llm-inference/#s20)

### 3.1 无损拒绝采样严格证明

在低并发 Decode 带宽受限区，目标大模型一次并行校验 $k$ 个草稿词元（甚至一棵树上的十余个候选节点）的 HBM 权重搬运量与只生成 1 个词元完全相同，因而校验额外词元的边际算力几乎“免费”。投机解码（Leviathan et al., ICML 2023；Chen et al., 2023）让轻量草稿分布 $q(x)$ 提出候选，目标大模型 $p(x)$ 并行计算条件概率并以接受概率检验：

$$
p_{\mathrm{acc}}(x) = \min\!\left(1,\;\frac{p(x)}{q(x)}\right)
$$

若被拒绝，则从归一化残差分布 $p_{\mathrm{res}}(x) = \frac{\max(0,\, p(x) - q(x))}{\sum_y \max(0,\, p(y) - q(y))}$ 补采 1 词并结束本轮；若全部 $k$ 词通过，目标模型免费赠送第 $k+1$ 个奖励词元。对任意词元 $x$，最终采样概率满足：

$$
\Pr(\text{输出 } x) = q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + \big(1 - \beta\big)\frac{[p(x)-q(x)]_+}{1 - \beta} = \min(p(x), q(x)) + [p(x) - q(x)]_+ = p(x)
$$

其中 $\beta = \sum_y \min(p(y), q(y))$ 为总接受率。这一恒等式严格保证了**投机解码与原目标大模型输出分布 100% 数学无损等价**。

### 3.2 定量算例：EAGLE-3 期望产出与净加速比账本

在独立同分布单链近似下，设每步接受率为 $\alpha$、草稿步长为 $k$、草稿单步耗时与目标模型单次并行校验耗时之比为 $c$，则每轮期望有效产出词元数 $\mathbb{E}[\tau]$ 与净加速比 $S$ 为：

$$
\mathbb{E}[\tau] = \frac{1 - \alpha^{k+1}}{1 - \alpha}, \qquad S \approx \frac{\mathbb{E}[\tau]}{1 + k c}
$$

| 工况场景 | 草稿深度 $k$ | 接受率 $\alpha$ | 草稿耗时比 $c$ | 每轮期望产出 $\mathbb{E}[\tau]$ | 单轮相对开销 $1 + kc$ | 理论净加速比 $S$ | 工程解读 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **标准轻量草稿** | 4 | 0.75 | 0.06 | 3.05 tok | 1.24 | $2.46\times$ | 常规对话稳定收益 |
| **EAGLE-2/3 典型区** | 5 | 0.80 | 0.05 | 3.69 tok | 1.25 | **$2.95\times$** | 特征草稿树高接受率 |
| **高匹配代码/模板** | 6 | 0.85 | 0.04 | 4.53 tok | 1.24 | **$3.65\times$** | 高确定性任务接近天花板 |
| **错配草稿反噬区** | 5 | 0.50 | 0.15 | 1.97 tok | 1.75 | **$1.12\times$** | 草稿过重且 $\alpha$ 偏低，得不偿失 |

### 3.3 范式演进：特征草稿树、原生 MTP、后缀检索与扩散并行（dLLM）

1. **特征级动态草稿树（SpecInfer, ASPLOS 2024；Medusa, ICML 2024；EAGLE / EAGLE-2 / EAGLE-3, NeurIPS 2025）**：EAGLE-3 摒弃纯外置小词表草稿模型，直接融合目标大模型多层内部隐特征驱动极轻自回归头，并动态扩展高置信度草稿树，在 SGLang/vLLM 生产实测中显著拉高 $\alpha$、压低 $c$；
2. **原生多词预测与无模型后缀投机（DeepSeek-V3 MTP；SuffixDecoding, NeurIPS 2025）**：DeepSeek-V3 在预训练期即内置 Multi-Token Prediction 头，使模型原生携带高匹配度草稿模块；SuffixDecoding 则针对 Agent 与代码编辑的高度重复结构，直接用历史后缀树免模型生成草稿；
3. **非自回归扩散块并行（LLaDA, NeurIPS 2025；Block Diffusion, ICLR 2025；Mercury；Fast-dLLM, ICLR 2026；TiDAR, MLSys 2026；DFlash, ICML 2026）**：通过掩码块迭代去噪一次并行揭晓多个词元，TiDAR 与 DFlash 更进一步将块扩散与自回归校验或投机框架结合。

**边界与权衡**：
- 无损投机解码仅在**低/中并发带宽受限区**（$B \lesssim 16\text{–}32$）释放 $2\text{–}4\times$ 收益；一旦高并发满批进入算力受限区，校验整棵草稿树消耗的 FLOPs 直接拉长目标步时，净加速会快速归零甚至转负；
- 纯离散扩散 LLM 打破严格自回归等价性，且非因果全块注意力难以直接复用标准前缀 KV Cache，通常须采用半自回归块因果掩码（Block Diffusion / Fast-dLLM）折中。

---

## 第 21 页：异构分级卸载与端侧推理——热冷分层、异步预取与 LUT 查表 {#s21}

> **交互式演示直达**：[第 21 页 GPU 计算与 PCIe 异步预取双轨时间线动画](/slides/llm-inference/#s21)

当显存容量装不下超大权重/超长 KV，或模型部署在无独立 HBM 的个人电脑与手机端时，系统须跨越慢速总线（PCIe Gen4/5 仅约 $32\text{–}64\,\text{GB/s}$，较 HBM 慢 $50\times$ 以上）或移动端闪存执行协同推理：

$$
T_{\mathrm{layer}} \approx \max\!\Big(T_{\mathrm{comp}}^{(l)},\; T_{\mathrm{bus}}\big(\mathrm{KV}_{l+1}^{\mathrm{sparse}}\big)\Big), \qquad \mathrm{Load}_{\mathrm{hot}} \gg \mathrm{Load}_{\mathrm{cold}}
$$

1. **跨层预测异步预取（FlexGen, ICML 2023；InfiniGen, OSDI 2024；ShadowKV, ICML 2025；ESS）**：仅卸载全部权重或全部 KV 会受限于低速 PCIe 总线带宽；InfiniGen 与 ShadowKV 利用第 $l$ 层隐藏状态提前预测第 $l+1$ 层的高权重稀疏 KV 子集，在当前层 GPU 计算窗口内通过独立 DMA 流异步预取（ESS 进一步针对 DeepSeek MLA 潜向量设计卸载缓存架构）。
2. **热冷神经元与 CPU/GPU 混合计算（PowerInfer, SOSP 2024；PowerInfer-2, SOSP 2025；KTransformers, SOSP 2025）**：利用激活或 MoE 路由的幂律偏斜，将高频热权重/Attention 驻留 GPU，低频冷神经元或冷 MoE 专家留守主机 DRAM/闪存由多核 CPU 就地计算，跨总线仅交换极薄的激活向量。
3. **端侧查表与闪存顺序流水（T-MAC, EuroSys 2025；LLM in a Flash, ACL 2024）**：在缺乏硬件低比特张量核的端侧 CPU 上，T-MAC 用 SIMD 字节查表累加（LUT）替代昂贵的反量化乘加；LLM in a Flash 与 PowerInfer-2 则通过神经元簇顺序化布局将随机闪存读转化为高带宽顺序流。

**边界与本层因果交接**：
- 异步预取隐藏总线延迟的严格前提是**稀疏传输时间不超过本层计算时间（$T_{\mathrm{bus}} \le T_{\mathrm{comp}}^{(l)}$）**；一旦稀疏比例过高或退化为稠密全权重卸载，PCIe/SSD 墙会立即暴露；
- 单机引擎至此已把单卡硬件利用率推至物理边界附近；当进入云端多租户大规模集群时，变长显存碎片、阶段抢占干扰、超宽 MoE 通信与跨机 KV 复用成为新的主导矛盾，推动进入 **CH 04 分布式推理服务**。

---

## 本章核验参考文献（按 PPT 页码分组） {#references}

以下条目全部对应交互式演示文稿底部可点击核验的原始论文与工程技术报告；更多跨层脉络请参阅 [精选论文清单与技术演进脉络](/posts/llm-inference-paper-list/#ch03)：

### 对应 PPT 第 18 页（[跳转到交互演示第 18 页](/slides/llm-inference/#s18)）

1. **[T1 里程碑]** T. Dao, D. Fu, S. Ermon, A. Rudra, and C. R’e, "Flashattention: Fast and memory-efficient exact attention with io-awareness," *NeurIPS 2022*. [原文链接](https://doi.org/10.52202/068431-1189)
2. **[T1 里程碑]** T. Dao, "Flashattention-2: Faster attention with better parallelism and work partitioning," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2307.08691)
3. **[T1 里程碑]** J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, and T. Dao, "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-2193)
4. **[T1 里程碑]** T. Zadouri, M. Hoehnerbach, J. Shah, T. Liu, V. Thakkar, and T. Dao, "FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling," *MLSys 2026*. [原文链接](https://doi.org/10.48550/arXiv.2603.05451)
5. **[T2 前沿]** R. Hu, "Hardware-Aware FP4 FlashAttention-4," *arXiv:2609.04105, 2026*. [原文链接](https://arxiv.org/abs/2609.04105)
6. **[T1 里程碑]** Z. Ye, L. Chen, R. Lai, W. Lin, Y. Zhang, and S. Wang, "FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving," *MLSys 2025*. [原文链接](https://doi.org/10.48550/arXiv.2501.01005)
7. **[T1 里程碑]** DeepSeek-AI, "FlashMLA: Efficient MLA Decoding Kernel for Hopper and Blackwell GPUs," *DeepSeek Open-Source Week, 2025*. [原文链接](https://github.com/deepseek-ai/FlashMLA)
8. **[T2 前沿]** J. Zhang et al., "SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-1799)
9. **[T2 前沿]** PyTorch Team, "FlexAttention + FlashAttention-4: Fast and Flexible," *PyTorch Engineering Blog, 2026*. [原文链接](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/)

### 对应 PPT 第 19 页（[跳转到交互演示第 19 页](/slides/llm-inference/#s19)）

1. **[T1 里程碑]** E. Frantar, R. L. Castro, J. Chen, T. Hoefler, and D. Alistarh, "MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models," *PPoPP 2025*. [原文链接](https://doi.org/10.1145/3710848.3710871)
2. **[T1 里程碑]** G. Park et al., "Lut-gemm: Quantized matrix multiplication based on luts for efficient inference in large-scale generative language models," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2206.09557)
3. **[T1 里程碑]** DeepSeek-AI, "DeepGEMM: Clean and Efficient FP8 GEMM Library with Fine-Grained Scaling," *DeepSeek Open-Source Week, 2025*. [原文链接](https://github.com/deepseek-ai/DeepGEMM)
4. **[T1 里程碑]** P. Tillet, H. T. Kung, and D. Cox, "Triton: an intermediate language and compiler for tiled neural network computations," *MAPL 2019*. [原文链接](https://doi.org/10.1145/3315508.3329973)
5. L. Wang, Y. Cheng, Y. Shi, Z. Tang, Z. Mo, and W. Xie, "TileLang: A Composable Tiled Programming Model for AI Systems," *ICLR 2026*. [原文链接](https://doi.org/10.48550/arXiv.2504.17577)
6. **[T1 里程碑]** J. Dong, B. FENG, D. Guessous, Y. Liang, and H. He, "FlexAttention: A Programming Model for Generating Fused Attention Variants," *MLSys 2025*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2025/hash/61a9278dfef5f871b5e472389f8d6fa1-Abstract-Conference.html)
7. **[T2 前沿]** PyTorch Team, "Faster Diffusion on Blackwell: MXFP8 and NVFP4 with Diffusers and TorchAO," *PyTorch Engineering Blog, 2026*. [原文链接](https://pytorch.org/blog/faster-diffusion-on-blackwell-mxfp8-and-nvfp4-with-diffusers-and-torchao/)
8. **[T2 前沿]** H. He and Thinking Machines Lab, "Defeating Nondeterminism in LLM Inference," *Thinking Machines Lab Technical Blog, 2025*. [原文链接](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

### 对应 PPT 第 20 页（[跳转到交互演示第 20 页](/slides/llm-inference/#s20)）

1. **[T1 里程碑]** Y. Leviathan, M. Kalman, and Y. Matias, "Fast inference from transformers via speculative decoding," *ICML 2023*. [原文链接](https://doi.org/10.48550/arXiv.2211.17192)
2. **[T1 里程碑]** C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper, "Accelerating large language model decoding with speculative sampling," *arXiv:2302.01318, 2023*. [原文链接](https://doi.org/10.48550/arXiv.2302.01318)
3. **[T1 里程碑]** T. Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads," *ICML 2024*. [原文链接](https://doi.org/10.48550/arXiv.2401.10774)
4. **[T1 里程碑]** Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty," *ICML 2024*. [原文链接](https://doi.org/10.48550/arXiv.2401.15077)
5. **[T1 里程碑]** Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees," *EMNLP 2024*. [原文链接](https://doi.org/10.18653/v1/2024.emnlp-main.422)
6. **[T1 里程碑]** Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-4562)
7. **[T1 里程碑]** DeepSeek-AI, A. Liu, B. Feng, B. Xue, B. Wang, and B. Wu, "DeepSeek-V3 Technical Report," *arXiv:2412.19437, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2412.19437)
8. **[T1 里程碑]** G. Oliaro et al., "SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-4211)
9. **[T1 里程碑]** S. Nie et al., "Large Language Diffusion Models," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-1689)
10. **[T1 里程碑]** C. Wu, H. Zhang, S. Xue, Z. Liu, S. Diao, and L. Zhu, "Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding," *ICLR 2026*. [原文链接](https://doi.org/10.48550/arXiv.2505.22618)

### 对应 PPT 第 21 页（[跳转到交互演示第 21 页](/slides/llm-inference/#s21)）

1. **[T1 里程碑]** Y. Sheng et al., "FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU," *ICML 2023*. [原文链接](https://doi.org/10.48550/arXiv.2303.06865)
2. **[T1 里程碑]** Y. Song, Z. Mi, H. Xie, and H. Chen, "Powerinfer: Fast large language model serving with a consumer-grade gpu," *SOSP 2024*. [原文链接](https://doi.org/10.1145/3694715.3695964)
3. **[T2 前沿]** Z. Xue, Y. Song, Z. Mi, X. Zheng, Y. Xia, and H. Chen, "PowerInfer-2: Fast Large Language Model Inference on a Smartphone," *SOSP 2025*. [原文链接](https://doi.org/10.48550/arXiv.2406.06282)
4. **[T1 里程碑]** K. Alizadeh et al., "LLM in a flash: Efficient Large Language Model Inference with Limited Memory," *ACL 2024*. [原文链接](https://doi.org/10.18653/v1/2024.acl-long.678)
5. **[T1 里程碑]** W. Lee, J. Lee, J. Seo, and J. Sim, "InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management," *OSDI 2024*. [原文链接](https://doi.org/10.48550/arXiv.2406.19707)
6. **[T1 里程碑]** J. Wei et al., "T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge," *EuroSys 2025*. [原文链接](https://doi.org/10.1145/3689031.3696099)
7. **[T1 里程碑]** H. Chen et al., "KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models," *SOSP 2025*. [原文链接](https://doi.org/10.1145/3731569.3764843)
8. **[T2 前沿]** X. Chen et al., "ESS: An Offload-Centric Latent-Cache Management Architecture for DeepSeek-V3.2-Exp," *arXiv:2512.10576, 2025*. [原文链接](https://arxiv.org/abs/2512.10576)

### 本章正文延伸参考（前沿论文与工程报告）

1. B. F. Spector, S. Arora, A. Singhal, D. Y. Fu, and C. Ré, "ThunderKittens: Simple, Fast, and Adorable AI Kernels," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2410.20399)
2. H. Xia et al., "Flash-LLM: Enabling Low-Cost and Highly-Efficient Large Generative Model Inference With Unstructured Sparsity," *VLDB 2024*. [原文链接](https://doi.org/10.14778/3626292.3626303)
3. **[T2 前沿]** SGLang Team (LMSYS), "From Research to Production: Accelerate OSS LLM with EAGLE-3 on Vertex," *LMSYS Engineering Blog, 2025*. [原文链接](https://www.lmsys.org/blog/2025-12-01-eagle3-vertex/)
4. X. Miao et al., "SpecInfer: Accelerating Generative LLM Serving with Speculative Inference and Token Tree Verification," *ASPLOS 2024*. [原文链接](https://doi.org/10.1145/3620666.3651335)
5. **[T1 里程碑]** M. Arriola et al., "Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models," *ICLR 2025*. [原文链接](https://arxiv.org/abs/2503.09573)
6. **[T2 前沿]** I. Labs et al., "Mercury: Ultra-Fast Language Models Based on Diffusion," *arXiv:2506.17298, 2025*. [原文链接](https://arxiv.org/abs/2506.17298)
7. **[T2 前沿]** J. Chen, Y. Liang, and Z. Liu, "DFlash: Block Diffusion for Flash Speculative Decoding," *ICML 2026*. [原文链接](https://proceedings.mlr.press/v306/chen26bv.html)
8. **[T2 前沿]** J. Liu et al., "TiDAR: Think in Diffusion, Talk in Autoregression," *MLSys 2026*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2026/hash/1367d856028f65a9555b0274db09e608-Abstract-Conference.html)

---

> **系列导航**：[← 上一章：模型架构与微缩放低比特](/posts/llm-inference-ch02-model-level/) ｜ [打开交互演示对应章节（P17–P21）](/slides/llm-inference/#s17) ｜ [配套先修路线（Stage 03 · GPU 内核与低比特数值）](/posts/llm-inference-learning-roadmap/#stage-03) ｜ [本章论文清单](/posts/llm-inference-paper-list/#ch03) ｜ [下一章：分布式服务与 KV 池 →](/posts/llm-inference-ch04-distributed-serving/)
