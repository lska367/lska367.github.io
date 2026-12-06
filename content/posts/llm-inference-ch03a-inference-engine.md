---
title: "LLM 高效推理精读（四）：单机推理引擎——FlashAttention、融合核、投机解码与异构卸载（P15–P19）"
date: 2026-12-06T13:00:00+08:00
description: "逐页精读 PPT 第 15–19 页：揭示理论压缩率向实测加速转化的芯片物理机制，推导 FlashAttention Online Softmax、寄存器反量化融合核、投机采样无损证明与期望加速比，以及跨层异步卸载。"
tags: ["LLM推理", "FlashAttention", "算子融合", "投机解码", "异构卸载", "分章精读"]
series: ["LLM 高效推理 PPT 分章精读"]
math: true
ShowToc: true
TocOpen: true
---

> **系列导航**：[← 上一章：模型级架构与压缩](/posts/llm-inference-ch02-model-level/) ｜ [打开交互演示对应章节（P15–P19）](/slides/llm-inference/#s15) ｜ [配套先修路线（Stage 03 · GPU 内核与操作系统）](/posts/llm-inference-learning-roadmap/#stage-03) ｜ [下一章：分布式服务与硬件 →](/posts/llm-inference-ch03b-serving-and-hardware/)

前两层大幅压低了“需要算多少”与“需要存多少”，但真实 GPU 运行时的主要瓶颈常常源于**芯片内部存储层次的搬运效率**以及**逐字串行的执行流控制**。本篇聚焦单卡/单机执行层（PPT 第 15–19 页），解析如何把理论压缩率真正兑现为挂钟时间（Wall-Clock Time）的缩减。

![第 3.1 章：单机推理引擎执行栈架构图](/img/llm-inference-ch03a-engine-flow.svg)

---

## 第 15 页：单机推理引擎的执行下界与三道物理落差 {#s15}

> **交互式演示直达**：[第 15 页第三层上章节导引](/slides/llm-inference/#s15)

在单机推理引擎视角下，将单次验证轮（Verification Round）的算量 $F_{\mathrm{round}}$、总访存字节 $D_{\mathrm{round}}$ 与单轮期望产出词元数 $\tau_{\mathrm{round}}$ 统一度量，单词元生成耗时受制于如下执行下界（该式忽略了调度、草稿模型与跨卡通信开销，代表芯片级物理参考下界）：

$$
T_{\mathrm{tok}} \gtrsim \frac{1}{\tau_{\mathrm{round}}} \max\!\left(\frac{F_{\mathrm{round}}}{\eta_{\mathrm{comp}}\,\mathrm{Peak}},\; \frac{D_{\mathrm{round}}}{\eta_{\mathrm{mem}}\,\mathrm{BW}}\right)
$$

算法优化落到硅片上存在三道典型落差：
1. **标准注意力的片外 IO 墙**（$\eta_{\mathrm{mem}}$ 低下）：中间 $N \times N$ 注意力分数矩阵反复写入与读出片外 HBM。
2. **压缩格式的不规则解压反噬**（$\eta_{\mathrm{mem}}$ 与 $\eta_{\mathrm{comp}}$ 受损）：低比特或稀疏数据若在独立算子中先解压写回显存，带宽收益即被抵消。
3. **自回归 $\tau = 1$ 算力空转**：每步仅产出 1 个词元，导致矩阵算力单元绝大多数时间处于等待权重的闲置状态。

---

## 第 16 页：IO 感知注意力内核——SRAM 分块、Online Softmax 与异步流水 {#s16}

> **交互式演示直达**：[第 16 页 FlashAttention 分块与异步流水动画](/slides/llm-inference/#s16)

### 1.1 GPU 存储层次剪刀差与标准注意力的 HBM 拥堵

在现代 GPU 上，大容量的全局显存（HBM，数十至上百 GB，带宽约数 TB/s）与位于流式多处理器内部的高速片上静态内存（On-Chip SRAM / Shared Memory，仅数十 MB，但带宽高出一个数量级）之间存在巨大速度鸿沟。标准注意力按 $S = QK^\top \to P = \mathrm{softmax}(S) \to O = PV$ 分三步独立核执行时，必须把尺寸为 $N \times N$ 的中间矩阵 $S$ 与 $P$ 完整落盘至 HBM 并再次读出，导致绝大部分耗时消耗在访存等待上。

### 1.2 FlashAttention 与 Online Softmax 的数学等价推导

FlashAttention（NeurIPS 2022）及 FlashAttention-2（ICLR 2024）将 $Q, K, V$ 切分为小块（Tiles）载入片上 SRAM，利用 **Online Softmax** 递推规约，在无需把完整 $N \times N$ 中间矩阵写回 HBM 的条件下，得到在实数域上与标准注意力**数学完全等价**的输出：

$$
m_i^{\mathrm{new}} = \max(m_i, \tilde{m}_{ij}), \qquad \ell_i^{\mathrm{new}} = e^{m_i - m_i^{\mathrm{new}}}\ell_i + e^{\tilde{m}_{ij} - m_i^{\mathrm{new}}}\tilde{\ell}_{ij}
$$

$$
\tilde{O}_i \leftarrow e^{m_i - m_i^{\mathrm{new}}}\tilde{O}_i + e^{\tilde{m}_{ij} - m_i^{\mathrm{new}}}\tilde{P}_{ij} V_j, \qquad O_i = \tilde{O}_i / \ell_i
$$

其中 $\tilde{P}_{ij} = \exp(S_{ij} - \tilde{m}_{ij})$、$\tilde{\ell}_{ij} = \mathrm{rowsum}(\tilde{P}_{ij})$ 均为当前分块内的局部统计量。每读入一块新的 $K_j, V_j$，算法根据新旧局部最大值之差动态修正历史累加和与部分输出。

在片上 SRAM 容量 $M$ 满足 $d \le M \le Nd$ 的条件下，HBM 访存量从 $\Theta(N^2)$ 锐减至：

$$
\mathrm{HBM\;IO} = \Theta\!\left(\frac{N^2 d^2}{M}\right)
$$

（需要注意：总浮点算量依然保持 $\mathcal{O}(N^2 d)$，且反向传播通过仅保存统计量 $(m, \ell)$ 做局部重算进一步换取显存与 IO 节省。）

### 1.3 从 FlashAttention-3/4 到可编程推理注意引擎

随着 Hopper 与 Blackwell 等新一代硬件将张量矩阵算力（WGMMA / Tensor Core）继续大幅拉高，特殊功能单元执行 $\exp$ 指数与 Softmax 归一化反而逐渐成为相对拖尾。围绕这一新矛盾，算子内核呈现出三条演进分支：
- **硬件异步三轨流水（FlashAttention-3, NeurIPS 2024；FlashAttention-4, MLSys 2026；FlashAttention-T, PPoPP 2026）**：利用 TMA 异步张量拷贝与 Warp 分工（Warp Specialization），把全局内存搬运、矩阵乘累加与指数 Softmax 流水交叠到不同线程束上同步执行，并原生结合 FP8 低精度与张量-向量并行度优化。
- **即插即用量化注意力（SageAttention, ICLR 2025）**：在注意力内核内部引入低比特矩阵乘与平滑尺度融合，直接加速长序列计算。
- **面向多形态推理服务的注意力引擎（FlashInfer, MLSys 2025；FlexAttention, MLSys 2025；FastTree / CoDec）**：支持分页 KV 表、不规则变长树状投机掩码与前缀共享批解码，把科研公式转化为可灵活组合的生产内核。

---

## 第 17 页：低比特与稀疏融合算子及显式分块编译栈 {#s17}

> **交互式演示直达**：[第 17 页寄存器即时融合与稀疏算子流水线](/slides/llm-inference/#s17)

### 2.1 为什么“先解压再矩阵乘”几乎没有提速？

以 W4A16 权重量化为例，若采用双核方案（先用一个 Kernel 从 HBM 读入 4-bit 权重、反量化成 FP16 写回 HBM，再用 cuBLAS 读取 FP16 做矩阵乘），那么经过 HBM 总线的字节流反而从“$0.5$ 倍读取”恶化为“$0.5$ 倍读取 $+ 2$ 倍写出 $+ 2$ 倍重读”，实测加速往往跌落至 $1.2\times$ 甚至更低。

MARLIN（PPoPP 2025）、QFactory（USENIX ATC 2025）以及面向低比特 KV 解码的 BitDecoding / BitDecoding-FP4 遵循一条铁律——**寄存器内即时融合反量化（On-the-fly Register Dequantization）**：

$$
W_{\mathrm{INT4}} \xrightarrow{4\times\text{权重密度}} \mathrm{Reg} \xrightarrow{\mathrm{LUT/位运算}} W_{\mathrm{FP16}} \xrightarrow{\mathrm{MMA}} Y
$$

通过离线重排权重布局（将每 8 个 4-bit 数打包进 32-bit 字）并将位掩码解包、异步双缓冲预取和 Tensor Core `MMA` 指令紧耦合在同一内核内，中间 FP16 数据只驻留片上寄存器而**绝不写回显存**。在 Decode 低批场景下，MARLIN 可实现接近 $4\times$ 理论权重压缩上限的实测吞吐提升（如约 $3.85\times$，注意这里提升源于 $4\times$ 的权重传输密度，而非芯片物理带宽真的增加了 $4\times$）。

### 2.2 稀疏搬运与显式分块编译栈

- **Load-as-Sparse, Compute-as-Dense**：Flash-LLM（VLDB 2024）与 GeneralSparse（USENIX ATC 2025）针对非结构化/混合稀疏权重，以压缩格式穿过窄 HBM 总线，在片上 SRAM 还原为紧凑稠密子块后再直接调用高吞吐 Tensor Core；FlashDecoding++ 则通过异步 Softmax 统计与扁平 GEMM 优化进一步拉高解码核利用率。
- **分块编译抽象（Triton、ThunderKittens、TileLang）**：面对层出不穷的混合精度与新注意力变体，手工编写数千行 PTX/CUDA 周期过长。从 Triton（MAPL 2019）到显式暴露片上块（Tile）与 Warp 硬件原语的 ThunderKittens（ICLR 2025）与 TileLang（ICLR 2026），开发者能以更精炼的 Python/嵌入式抽象快速逼近手写汇编性能。

---

## 第 18 页：突破串行解码——投机草稿树、原生 MTP 与扩散并行 {#s18}

> **交互式演示直达**：[第 18 页投机解码互动树（含草稿步数 $k$ 与接受率 $\alpha$ 双滑块）](/slides/llm-inference/#s18)

### 3.1 为什么低批校验整棵草稿树几乎“免费”？

回顾第 03 页 Roofline 模型：低并发 Decode 阶段搬运一次权重的耗时远远超过矩阵计算本身。因此，**在一次前向传播中同时验证 $k$ 个候选词元（乃至一棵树上的十余个分支词元）的耗时，与只生成 1 个词元几乎相当**。投机解码（Speculative Decoding, Leviathan et al., ICML 2023; Chen et al., 2023）正是用 GPU 闲置算力置换显存带宽时间。

### 3.2 拒绝采样无损性证明与期望加速推导

设每轮由轻量草稿模型 $q_{\mathrm{draft}}$ 串行生成 $k$ 个草稿词元 $x_1, \dots, x_k$，随后交由目标大模型 $p_{\mathrm{target}}$ 一次性并行计算全部条件概率分布。自左向右逐个检验时，第 $j$ 步的接受概率定义为：

$$
p_{\mathrm{acc}}(x) = \min\!\left(1,\; \frac{p_{\mathrm{target}}(x)}{q_{\mathrm{draft}}(x)}\right)
$$

若 $x$ 被接受，则继续检验下一位置；若在某处被拒绝，则按归一化残差分布 $p_{\mathrm{res}}(x) \propto \max\big(0,\; p_{\mathrm{target}}(x) - q_{\mathrm{draft}}(x)\big) = [p - q]_+$ 重采样出 1 个修正词元并终止本轮（若 $k$ 个草稿全部通过，大模型本身并行前向还会额外免费产出第 $k+1$ 个奖励词元）。可以严格证明，对任意词表元素 $x$，最终输出概率精确满足：

$$
\Pr(\text{输出 } x) = q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + \Pr(\text{发生拒绝}) \cdot \frac{\max(0, p(x)-q(x))}{\sum_y \max(0, p(y)-q(y))} = p(x)
$$

从而在数学上保证了**输出概率分布与原大模型 100% 无损一致**。

在简化的独立同分布（i.i.d.）单链假设下，设单步接受率为 $\alpha$，草稿深度为 $k$，则每轮期望产出词元数 $\mathbb{E}[\tau]$ 与端到端理论净加速比 $S$ 为：

$$
\mathbb{E}[\tau] = \frac{1 - \alpha^{k+1}}{1 - \alpha}, \qquad S \approx \frac{\mathbb{E}[\tau]}{1 + k c}
$$

其中 $c$ 表示草稿模型单步生成耗时与目标大模型单次验证耗时之比。代入一个具体数值即可看清权衡：
- 当 $k = 5,\; \alpha = 0.80,\; c = 0.05$ 时：
  $$
  \mathbb{E}[\tau] = \frac{1 - 0.80^6}{1 - 0.80} = \frac{1 - 0.262144}{0.20} \approx 3.689\,\text{tokens/round}, \qquad S \approx \frac{3.689}{1 + 5 \times 0.05} \approx 2.95\times
  $$
- 若草稿过重（如 $c = 0.20$）或接受率偏低（$\alpha = 0.50$），盲目拉深 $k$ 反而会让分母 $1 + kc$ 迅速吞噬加速比。

### 3.3 演进路线：动态特征树、原生 MTP 与扩散块并行

1. **草稿结构演进**：从单链采样演进到树状多候选并行验证（SpecInfer、Medusa），再到 **EAGLE 系列（EAGLE / EAGLE-2 / EAGLE-3）与 SwiftSpec**：直接复用目标大模型倒数第二层的深层隐特征构建轻量自回归草稿头，并动态调整高置信度分支树结构，大幅抬高 $\alpha$ 并压缩草稿成本 $c$。
2. **原生多词预测与扩散大模型并行**：Gloeckle 等人（ICML 2024）在预训练阶段即引入 Multi-Token Prediction（MTP）头，令模型天然具备多步草稿或联合预测能力；前沿离散扩散语言模型（如 Large Language Diffusion Models、Fast-dLLM、TiDAR）尝试在块内多位置并行去噪解码。**边界提示**：非基于严格拒绝采样的原生 MTP 或离散扩散方案，并不自动继承标准自回归分布的数学无损保证，常需与自回归校验或置信度阈值机制结合使用。

**系统边界**：投机解码最适用于低/中批大小下的带宽受限场景；一旦集群进入高并发大 Batch 导致校验阶段转入 Compute-Bound，多验证 $k$ 个词元将直接按比例拉长单轮计算耗时，净提速会快速收敛乃至转为负收益。

---

## 第 19 页：异构分级卸载与端侧推理——热冷分层、异步预取与查表计算 {#s19}

> **交互式演示直达**：[第 19 页跨层异步预取、热冷分层与端侧流水动画](/slides/llm-inference/#s19)

当单卡显存容量装不下千亿模型或超长 KV Cache，或推理部署在手机/边缘端无独立高带宽显存设备时，必须跨越 PCIe 总线（仅约数十 GB/s）或闪存边界执行卸载与端侧协同：

1. **跨层预测异步预取（FlexGen、InfiniGen、NEO、ECHO、SolidAttention）**：为掩盖慢速总线搬运延迟，InfiniGen 与 ECHO 利用第 $l$ 层的隐状态提前预测第 $l+1$ 层真正被激活的稀疏 KV 子集，并在当前层 GPU 计算窗口内通过独立 DMA 流异步预取至显存；理想稳态下，单层耗时近似收敛至计算与稀疏传输两者较大值：

$$
T_{\mathrm{layer}} \approx \max\!\Big(T_{\mathrm{comp}}^{(l)},\; T_{\mathrm{bus}}\big(\mathrm{KV}_{l+1}^{\mathrm{sparse}}\big)\Big)
$$

（需明确：该式为稳态重叠估计，实际还会受流水线首尾气泡、预测器自身延迟、预测失误时的停顿补拉以及 PCIe 总线竞争影响。）

2. **热冷神经元分层协同（PowerInfer、PowerInfer-2）**：利用 ReLU/稀疏激活下极少数神经元承担绝大多数计算量的幂律分布（$\mathrm{Load}_{\mathrm{hot}} \gg \mathrm{Load}_{\mathrm{cold}}$），将约 $15\%$ 的高频热神经元常驻 GPU 显存，冷权重留守 CPU 内存或手机闪存由主机端就地计算——跨 PCIe 仅交换极小的激活向量，彻底规避来回搬运整个权重矩阵。
3. **端侧查表与小模型协同（T-MAC、MiniCPM、MobileLLM、NPUs）**：面向纯 CPU 或手机 NPU 设备，T-MAC（EuroSys 2025）用高效率位打包与**字节查表累加（LUT）**替代昂贵的低比特浮点乘加指令；结合端侧原生紧凑架构设计（MiniCPM、MobileLLM）以及面向智能手机的闪存神经元簇顺序流水（PowerInfer-2），显著拓展了离线端侧推理的可用边界。

### 本层因果边界

单机推理引擎至此已经把单节点内部的显存墙、IO 墙与串行锁死压缩到贴近硬件上限。然而，一旦进入真实云端多租户生产环境，请求长度剧烈波动带来的显存碎片、长短请求相互抢占、PD 资源配比冲突以及跨机 MoE 通信拖尾立刻成为新的主导矛盾——由此推进至**第 3.2 与 3.3 章：分布式推理服务与硬件协同**。

---

## 本章核验参考文献（按 PPT 页码分组） {#references}

以下条目全部对应交互式演示文稿底部可点击核验的原始文献，点击文末链接可直达论文页面：

### 对应 PPT 第 16 页（[跳转到交互演示第 16 页](/slides/llm-inference/#s16)）

1. T. Dao, D. Fu, S. Ermon, A. Rudra, and C. R’e, "Flashattention: Fast and memory-efficient exact attention with io-awareness," *NeurIPS 2022*. [原文链接](https://doi.org/10.52202/068431-1189)
2. T. Dao, "Flashattention-2: Faster attention with better parallelism and work partitioning," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2307.08691)
3. J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, and T. Dao, "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-2193)
4. T. Zadouri, M. Hoehnerbach, J. Shah, T. Liu, V. Thakkar, and T. Dao, "FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling," *MLSys 2026*. [原文链接](https://doi.org/10.48550/arXiv.2603.05451)
5. J. Xu et al., "FlashAttention-T: Towards Fully Tensorized Attention by Exploiting Tensor-Vector Parallelism," *PPoPP 2026*. [原文链接](https://doi.org/10.1145/3774934.3786425)
6. J. Zhang, J. Wei, H. Huang, P. Zhang, J. Zhu, and J. Chen, "SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2410.02367)
7. Z. Ye, L. Chen, R. Lai, W. Lin, Y. Zhang, and S. Wang, "FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving," *MLSys 2025*. [原文链接](https://doi.org/10.48550/arXiv.2501.01005)
8. J. Dong, B. FENG, D. Guessous, Y. Liang, and H. He, "FlexAttention: A Programming Model for Generating Fused Attention Variants," *MLSys 2025*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2025/hash/61a9278dfef5f871b5e472389f8d6fa1-Abstract-Conference.html)
9. Z. Pan et al., "FastTree: Optimizing Attention Kernel and Runtime for Tree-Structured LLM Inference," *MLSys 2025*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2025/hash/96894468eb44631a32d7ebd56f9892c7-Abstract-Conference.html)
10. Z. Wang et al., "CoDec: Prefix-Shared Decoding Kernel for LLMs," *SIGMOD 2026*. [原文链接](https://doi.org/10.1145/3802028)

### 对应 PPT 第 17 页（[跳转到交互演示第 17 页](/slides/llm-inference/#s17)）

1. E. Frantar, R. L. Castro, J. Chen, T. Hoefler, and D. Alistarh, "MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models," *PPoPP 2025*. [原文链接](https://doi.org/10.1145/3710848.3710871)
2. Q. Zhang, M. Zhai, R. Sun, and J. Zhai, "QFactory: Accelerating Quantized Large Language Model Serving with Qtile Graphs," *USENIX ATC 2025*. [原文链接](https://www.usenix.org/conference/atc25/presentation/zhang-qihao)
3. D. Du, S. Cao, J. Cheng, L. Mai, T. Cao, and M. Yang, "BitDecoding: Unlocking Tensor Cores for Long-Context LLMs with Low-Bit KV Cache," *HPCA 2026*. [原文链接](https://doi.org/10.1109/hpca68181.2026.11408481)
4. D. Du, W. Y. Ng, G. Sheng, N. Lau, J. Cheng, and L. Mai, "BitDecoding-FP4: Native FP4 KV Cache Decoding via Algorithm-System Co-Design," *arXiv:2611.09825, 2026*. [原文链接](https://doi.org/10.48550/arXiv.2611.09825)
5. H. Xia et al., "Flash-LLM: Enabling Low-Cost and Highly-Efficient Large Generative Model Inference With Unstructured Sparsity," *VLDB 2024*. [原文链接](https://doi.org/10.14778/3626292.3626303)
6. Y. Wang, X. Guo, J. Xiao, D. Chen, and G. Tan, "GeneralSparse: Bridging the Gap in SpMM for Pruned Large Language Model Inference on GPUs," *USENIX ATC 2025*. [原文链接](https://www.usenix.org/conference/atc25/presentation/wang-yaoyu)
7. K. Hong et al., "FlashDecoding++: Faster Large Language Model Inference with Asynchronization, Flat GEMM Optimization, and Heuristics," *MLSys 2024*. [原文链接](https://doi.org/10.48550/arXiv.2311.01282)
8. P. Tillet, H. T. Kung, and D. Cox, "Triton: an intermediate language and compiler for tiled neural network computations," *MAPL 2019*. [原文链接](https://doi.org/10.1145/3315508.3329973)
9. B. F. Spector, S. Arora, A. Singhal, D. Y. Fu, and C. Ré, "ThunderKittens: Simple, Fast, and Adorable AI Kernels," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2410.20399)
10. L. Wang, Y. Cheng, Y. Shi, Z. Tang, Z. Mo, and W. Xie, "TileLang: A Composable Tiled Programming Model for AI Systems," *ICLR 2026*. [原文链接](https://doi.org/10.48550/arXiv.2504.17577)

### 对应 PPT 第 18 页（[跳转到交互演示第 18 页](/slides/llm-inference/#s18)）

1. Y. Leviathan, M. Kalman, and Y. Matias, "Fast inference from transformers via speculative decoding," *ICML 2023*. [原文链接](https://doi.org/10.48550/arXiv.2211.17192)
2. C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper, "Accelerating large language model decoding with speculative sampling," *arXiv:2302.01318, 2023*. [原文链接](https://doi.org/10.48550/arXiv.2302.01318)
3. X. Miao et al., "SpecInfer: Accelerating Generative LLM Serving with Speculative Inference and Token Tree Verification," *ASPLOS 2024*. [原文链接](https://doi.org/10.1145/3620666.3651335)
4. T. Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads," *ICML 2024*. [原文链接](https://doi.org/10.48550/arXiv.2401.10774)
5. Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty," *ICML 2024*. [原文链接](https://doi.org/10.48550/arXiv.2401.15077)
6. Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees," *EMNLP 2024*. [原文链接](https://doi.org/10.18653/v1/2024.emnlp-main.422)
7. Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-4562)
8. Z. Zhang et al., "SwiftSpec: Disaggregated Speculative Decoding and Fused Kernels for Low-Latency LLM Inference," *ASPLOS 2026*. [原文链接](https://doi.org/10.1145/3779212.3790246)
9. F. Gloeckle, B. Y. Idrissi, B. Rozière, D. Lopez-Paz, and G. Synnaeve, "Better & Faster Large Language Models via Multi-token Prediction," *ICML 2024*. [原文链接](https://doi.org/10.48550/arXiv.2404.19737)
10. S. Nie et al., "Large Language Diffusion Models," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-1689)
11. C. Wu, H. Zhang, S. Xue, Z. Liu, S. Diao, and L. Zhu, "Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding," *ICLR 2026*. [原文链接](https://doi.org/10.48550/arXiv.2505.22618)
12. J. Liu et al., "TiDAR: Think in Diffusion, Talk in Autoregression," *MLSys 2026*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2026/hash/1367d856028f65a9555b0274db09e608-Abstract-Conference.html)

### 对应 PPT 第 19 页（[跳转到交互演示第 19 页](/slides/llm-inference/#s19)）

1. Y. Sheng et al., "FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU," *ICML 2023*. [原文链接](https://doi.org/10.48550/arXiv.2303.06865)
2. Y. Song, Z. Mi, H. Xie, and H. Chen, "Powerinfer: Fast large language model serving with a consumer-grade gpu," *SOSP 2024*. [原文链接](https://doi.org/10.1145/3694715.3695964)
3. W. Lee, J. Lee, J. Seo, and J. Sim, "InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management," *OSDI 2024*. [原文链接](https://doi.org/10.48550/arXiv.2406.19707)
4. X. Jiang, Y. Zhou, S. Cao, I. Stoica, and M. Yu, "NEO: Saving GPU Memory Crisis with CPU Offloading for Online LLM Inference," *MLSys 2025*. [原文链接](https://doi.org/10.48550/arXiv.2411.01142)
5. G. Liu et al., "ECHO: Efficient KV Cache Offloading with Lossless Prefetching for Serving Native Sparse Attention LLMs," *OSDI 2026*. [原文链接](https://www.usenix.org/conference/osdi26/presentation/liu-guangda)
6. X. Zheng, D. Wei, J. Gao, Y. Song, Z. Mi, and H. Chen, "SolidAttention: Low-Latency SSD-based Serving on Memory-Constrained PCs," *FAST 2026*. [原文链接](https://www.usenix.org/conference/fast26/presentation/zheng)
7. S. Hu et al., "MiniCPM: Unveiling the Potential of End-side Large Language Models," *arXiv:2404.06395, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2404.06395)
8. Z. Liu et al., "MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases," *ICML 2024*. [原文链接](https://doi.org/10.48550/arXiv.2402.14905)
9. Z. Xue, Y. Song, Z. Mi, X. Zheng, Y. Xia, and H. Chen, "PowerInfer-2: Fast Large Language Model Inference on a Smartphone," *SOSP 2025*. [原文链接](https://doi.org/10.48550/arXiv.2406.06282)
10. D. Xu, H. Zhang, L. Yang, R. Liu, G. Huang, and M. Xu, "Fast On-device LLM Inference with NPUs," *ASPLOS 2025*. [原文链接](https://doi.org/10.1145/3669940.3707239)
11. J. Wei et al., "T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge," *EuroSys 2025*. [原文链接](https://doi.org/10.1145/3689031.3696099)

---

> **系列导航**：[← 上一章：模型级架构与压缩](/posts/llm-inference-ch02-model-level/) ｜ [打开交互演示对应章节（P15–P19）](/slides/llm-inference/#s15) ｜ [配套先修路线（Stage 03 · GPU 内核与操作系统）](/posts/llm-inference-learning-roadmap/#stage-03) ｜ [下一章：分布式服务与硬件 →](/posts/llm-inference-ch03b-serving-and-hardware/)
