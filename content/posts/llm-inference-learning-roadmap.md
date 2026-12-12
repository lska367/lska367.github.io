---
title: "LLM 高效推理知识全景与英文先修学习路线（2026 前沿版）"
date: 2026-12-12T09:00:00+08:00
description: "面向系统与算法研究者的 LLM 高效推理知识全景图与 4 阶段英文公开课学习路线，汇总 65 个逐条核验可达的权威英文大学课程、开源教材、内核教程与生产推理框架文档，与 32 页交互演示和精选论文清单双向联动。"
tags: ["LLM推理", "学习路线", "知识全景", "英文课程", "系统优化"]
math: false
---

大模型推理优化横跨**应用数学、深度学习与推理模型架构、GPU 体系结构与低比特内核、分布式服务与高速网络**四个领域。对于刚进入该方向的读者而言，直接啃最新顶会论文往往容易迷失在单点技巧里，难以判断某一方法究竟是在缓解计算峰值墙、显存带宽墙、跨机通信墙，还是长思维链推理经济失衡。

本文作为 [高效大模型推理交互式演示文稿（32 页）](/slides/llm-inference/) 与 [精选论文清单与技术演进脉络](/posts/llm-inference-paper-list/) 的配套能力指南，先用一张六层知识全景图建立全局坐标，再按 **4 个递进阶段**系统整理**权威英文大学公开课、英文开源经典教材、一线工程手册与开源代码库**（全部外部链接均已逐条核验返回 HTTP 200），并在每个阶段提供直达对应交互演示与分章精读的锚点。

---

## 知识全景：LLM 高效推理能力地图 {#knowledge-panorama}

![LLM 高效推理知识全景架构图（六层全栈 2026 版）](/img/llm-inference-knowledge-panorama.svg)

整套领域都可以收敛到 **Roofline 物理约束与端到端延迟方程**：

> 算术强度 `I = FLOPs / Byte`，与硬件拐点 `I* = Peak / BW` 对比（如 H100 FP16 为 `295`、H100 FP8 为 `591`、Blackwell B200 NVFP4 升至 `1125`）：
> - **Prefill（预填充）** 一次并行处理整段提示，`I > I*`，主要受限于 **计算峰值（Compute-Bound）**；
> - **Decode（自回归解码）** 每步只产出少量词元，却需搬运全部活跃权重与历史 KV Cache，`I ≪ I*`，主要受限于 **显存带宽（Memory-Bandwidth-Bound）**；
> - 在 **LRM 深度思维链与多轮 Agent** 负载下，长输出解码、工具等待间隙与跨机前缀复用进一步重塑了单位任务成本 `Cost_task / Pass@1`。

围绕这一物理边界，六层全栈优化在同一指标下形成顺序增量协同（`S_total = T_0 / T_n = S_data^inc · S_model^inc · S_engine^inc · S_serve/hw^inc`；受瓶颈转移与 Amdahl 定律约束，不同技术的单点加速比不可直接硬乘）：

| 优化层级 | 核心优化变量 | 解决的物理 / 系统瓶颈 | 交互演示直达 | 分章精读与论文清单 |
| :--- | :--- | :--- | :--- | :--- |
| **CH 00 · 物理边界与推理经济** | 拐点 `I* = Peak / BW` · `Cost/Pass@1` | 定位 Hopper/Blackwell 非对称拐点与 LRM/Agent 负载特征 | [P02 全景](/slides/llm-inference/#s2) · [P03 Roofline](/slides/llm-inference/#s3) · [P04 LRM](/slides/llm-inference/#s4) | [CH 00 精读](/posts/llm-inference-ch00-roofline-physics/) · [论文](/posts/llm-inference-paper-list/#ch00) |
| **CH 01 · 数据级与测试时计算** | 有效序列长度 `L_in, L_hist, L_out` | 从源头压低 `O(L²)` 预填充算量、历史膨胀与过度思考步数 | [P05 章节](/slides/llm-inference/#s5) · [P06 熵剪枝](/slides/llm-inference/#s6) · [P08 预算](/slides/llm-inference/#s8) | [CH 01 精读](/posts/llm-inference-ch01-data-level/) · [论文](/posts/llm-inference-paper-list/#ch01) |
| **CH 02 · 模型架构与微缩放压缩** | 激活参数 `P_act`、KV `M_kv`、位宽 `b` | 通过 MoE、MLA、NSA、DeltaNet 与 NVFP4 压低单步搬运字节 | [P09 章节](/slides/llm-inference/#s9) · [P11 MLA](/slides/llm-inference/#s11) · [P14 FP4](/slides/llm-inference/#s14) | [CH 02 精读](/posts/llm-inference-ch02-model-level/) · [论文](/posts/llm-inference-paper-list/#ch02) |
| **CH 03 · 单机引擎、内核与并行解码** | 片上效率 `η_SRAM`、单步步产 `τ` | 用 FA-3/4、FlashMLA、DeepGEMM 与 EAGLE-3/MTP 兑现芯片吞吐 | [P17 章节](/slides/llm-inference/#s17) · [P18 注意力核](/slides/llm-inference/#s18) · [P20 投机树](/slides/llm-inference/#s20) | [CH 03 精读](/posts/llm-inference-ch03-engine-kernels/) · [论文](/posts/llm-inference-paper-list/#ch03) |
| **CH 04 · 分布式服务与 KV 池** | 集群有效吞吐 `Goodput` · 盈亏点 `L*` | 治理碎片、PD/AF 干扰、Wide-EP All-to-All 与跨机 KV 池化 | [P22 章节](/slides/llm-inference/#s22) · [P26 Wide-EP](/slides/llm-inference/#s26) · [P27 KV池](/slides/llm-inference/#s27) | [CH 04 精读](/posts/llm-inference-ch04-distributed-serving/) · [论文](/posts/llm-inference-paper-list/#ch04) |
| **CH 05 · 硅片硬件与正交综合** | 互联域与近存带宽 `BW_NVL72 / BW_PIM` | 应对算力-带宽剪刀差、机柜超节点、HBM-PIM 与全栈组合选型 | [P29 章节](/slides/llm-inference/#s29) · [P30 NVL72](/slides/llm-inference/#s30) · [P32 综合](/slides/llm-inference/#s32) | [CH 05 精读](/posts/llm-inference-ch05-hardware-synergy/) · [论文](/posts/llm-inference-paper-list/#ch05) |

---

## Stage 01 · 数学、概率、信息论与序列建模基础 {#stage-01}

**阶段目标**：能独立追踪矩阵维度与结合律重排、理解低秩投影与正交变换不变性，并掌握信息熵、KL 散度、拒绝采样以及神经语言模型概率建模基础。

### 推荐英文大学课程与开源经典

1. **MIT 18.06 — Linear Algebra（Gilbert Strang）**
   - 课程主页（完整视频与习题）：[MIT OCW 18.06 Spring 2010](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) ｜ 自学精编版：[MIT 18.06SC Scholar Fall 2011](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/)
   - **重点聚焦**：矩阵分块视角、正交矩阵（`QᵀQ = I`）、奇异值分解（SVD）与低秩近似——分别对应 MLA 权重吸收、QuaRot/SpinQuant 正交旋转量化与白化 SVD 压缩的代数根基。
2. **3Blue1Brown — Essence of Linear Algebra（Grant Sanderson）**
   - 官方播放列表：[YouTube Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)
   - **重点聚焦**：用 3–4 小时建立线性变换、基变换与正交投影的直观几何感，适合作为 18.06 前导热身。
3. **David MacKay — Information Theory, Inference, and Learning Algorithms（University of Cambridge）**
   - 官方免费全文与公开课：[Cambridge Inference Group ITILA](https://www.inference.org.uk/mackay/itila/)
   - **重点聚焦**：第 1–4 章（香农自信息、熵、KL 散度）与第 29 章（拒绝采样 Rejection Sampling），直接支撑提示词熵剪枝、在线策略蒸馏逆向 KL，以及投机解码“接收概率 `min(1, p/q)` 分布严格无损”的数学证明。
4. **Stanford CS229 — Machine Learning**
   - 课程主页与英文讲义：[Stanford CS229](https://cs229.stanford.edu/)
   - **重点聚焦**：概率建模、指数族与 Softmax 归一化、泛化误差与优化基础。
5. **Stanford CS224N — Natural Language Processing with Deep Learning**
   - 课程主页与公开讲义：[Stanford CS224N](https://web.stanford.edu/class/cs224n/)
   - **重点聚焦**：从词嵌入、循环网络、自注意力机制平滑过渡到现代预训练大语言模型与指令对齐。

### 核心概念核对清单

- [ ] 矩阵乘法结合律 `(A B) C = A (B C)` 如何在 MLA 解码中将上投影融入查询侧、免去高维 KV 还原。
- [ ] 正交矩阵保持内积与范数不变的性质如何支撑 W4A4 旋转平滑激活异常尖峰。
- [ ] 自信息 `I(x) = -log p`、困惑度（PPL）、逆向 KL 散度与拒绝采样期望 `E[τ]` 的推导。

> **对应交互演示直达**：[P02 六层全景](/slides/llm-inference/#s2) · [P06 输入熵剪枝](/slides/llm-inference/#s6) · [P11 MLA 矩阵吸收](/slides/llm-inference/#s11) · [P16 白化 SVD 与在线蒸馏](/slides/llm-inference/#s16) · [P20 投机解码期望推导](/slides/llm-inference/#s20)

---

## Stage 02 · Transformer、推理模型（LRM）与高效架构 {#stage-02}

**阶段目标**：亲手推导并编码实现 Transformer Prefill/Decode 的显存与算量账本，理解 LRM 测试时扩展规律，以及 MoE、MLA、原生块稀疏（NSA/MoBA）、线性混合架构（DeltaNet）与压缩方法对计算图的结构改造。

### 推荐英文大学课程与权威技术指南

1. **Stanford CS336 — Language Modeling from Scratch**
   - 课程主页：[Stanford CS336](https://cs336.stanford.edu/) ｜ 开源作业与代码组织：[github.com/stanford-cs336](https://github.com/stanford-cs336)
   - **重点聚焦**：极具工程深度的英文 LLM 公开课，从零手写 BPE、RoPE、RMSNorm、SwiGLU、KV Cache、MoE、缩放定律与底层系统算子，无缝衔接推理架构研究。
2. **MIT 6.5940 — TinyML and Efficient AI Computing（Song Han）**
   - 课程总站：[efficientml.ai](https://efficientml.ai/) ｜ 2024 秋季完整归档：[MIT HAN Lab 6.5940](https://hanlab.mit.edu/courses/2024-fall-65940)
   - **重点聚焦**：系统覆盖模型级压缩全栈——2:4 半结构化剪枝、PTQ/AWQ/SmoothQuant/FP4 量化、知识蒸馏与高效大模型推理专题。
3. **Andrej Karpathy — Neural Networks: Zero to Hero**
   - 官方代码与视频目录：[karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero)
   - **重点聚焦**：亲手用 PyTorch 写通 GPT 因果掩码、张量形状追踪与自回归采样循环。
4. **Stanford CS25 — Transformers United**
   - 课程主页：[Stanford CS25](https://web.stanford.edu/class/cs25/)
   - **重点聚焦**：一线研究者的前沿专题研讨，覆盖 Transformer 变体、推理模型、稀疏注意力与多模态长上下文演进。
5. **Sebastian Raschka — Understanding Reasoning LLMs**
   - 深度英文技术长文：[Understanding Reasoning LLMs](https://magazine.sebastianraschka.com/p/understanding-reasoning-llms)
   - **重点聚焦**：清晰拆解大推理模型（LRM）、测试时计算扩展、RLVR 强化学习与思考预算权衡。
6. **Lilian Weng — Large Transformer Model Inference Optimization**
   - 经典英文技术综述：[Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/)
   - **重点聚焦**：精炼串起注意力计算瓶颈、KV 显存公式、量化与投机解码的数学脉络。

### 核心概念核对清单

- [ ] 手算 70B 稠密与 671B MoE 模型的单步激活权重读字节数，以及 GQA（`320 KB/tok` FP16）vs MLA（`70 KB/tok` BF16）KV 缓存账本。
- [ ] 对比后处理 KV 驱逐（H2O/DuoAttention）与原生块稀疏预训练（NSA/MoBA）在训练-推理一致性与长文召回上的边界。
- [ ] 理解 Gated DeltaNet 固定状态矩阵 `O(1)` 内存与全注意力在精确长程回忆上的权衡（7:1 混合架构动机）。

> **对应交互演示直达**：[P04 LRM 推理经济](/slides/llm-inference/#s4) · [P07 Agent 记忆](/slides/llm-inference/#s7) · [P08 思考预算与 FSM](/slides/llm-inference/#s8) · [P10 细粒度 MoE](/slides/llm-inference/#s10) · [P12 NSA/MoBA](/slides/llm-inference/#s12) · [P13 Gated DeltaNet](/slides/llm-inference/#s13) · [P15 2:4 与 KV 稀疏](/slides/llm-inference/#s15)

---

## Stage 03 · 计算机体系结构、GPU 内核、FP4/FP8 数值与操作系统 {#stage-03}

**阶段目标**：透彻回答推理系统最核心的工程问题——**为什么理论 FLOPs 减半，端到端延迟却可能纹丝不动？** 掌握 GPU 存储层次（HBM / L2 / SRAM / TMEM / Register）、Hopper/Blackwell 算术强度拐点、微缩放 FP4 数值格式、片上融合核、操作系统虚拟分页与近存计算物理边界。

### 推荐英文课程、开源教材与硬件/内核手册

1. **Google DeepMind / JAX-ML — How To Scale Your Model（含 Inference 专题章）**
   - 在线全书：[jax-ml.github.io/scaling-book](https://jax-ml.github.io/scaling-book/) ｜ 推理专题直达：[Transformer Inference Chapter](https://jax-ml.github.io/scaling-book/inference/) ｜ 开源仓库：[jax-ml/scaling-book](https://github.com/jax-ml/scaling-book)
   - **重点聚焦**：从第一性原理推导 Roofline 拐点、临界批大小 `B*`、KV 字节账本与并行通信开销，是入门推理性能建模的首选英文读物。
2. **CMU 15-418 / 15-618 — Parallel Computer Architecture and Programming**
   - 课程主页与最新英文大纲：[CMU 15-418 (`/~418/`)](https://www.cs.cmu.edu/~418/)
   - **重点聚焦**：SIMT 执行模型、Warp 调度、合并访存（Memory Coalescing）、Cache 局部性与 Roofline 性能剖析。
3. **Stanford CS149 — Parallel Computing**
   - 课程主页：[Stanford CS149](https://cs149.stanford.edu/)
   - **重点聚焦**：从多核 CPU 到现代 GPU 与 AI 加速器的现代并行体系结构与编程抽象。
4. **OSTEP — Operating Systems: Three Easy Pieces（Remzi & Andrea Arpaci-Dusseau）**
   - 官方免费在线全书：[OSTEP Homepage](https://pages.cs.wisc.edu/~remzi/OSTEP/)
   - **重点聚焦**：虚拟化篇第 18–20 章（分页 Paging 与页表 Page Tables），直接对应 vLLM PagedAttention 与 CUDA VMM（vAttention）的底层思想。
5. **Harvard CS249r — Machine Learning Systems（MLSysBook）**
   - 开源英文教材：[mlsysbook.org](https://mlsysbook.org/) ｜ 源码仓库：[harvard-edge/cs249r_book](https://github.com/harvard-edge/cs249r_book)
   - **重点聚焦**：贯通硬件加速器、AI 编译器、低比特量化与端云协同部署的开源体系教材。
6. **GPU 性能第一性原理与硬件词汇表**
   - **Horace He**：[Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)（透彻区分算力墙、带宽墙与框架调度开销）
   - **Modal GPU Glossary**：[在线交互词汇表](https://modal.com/gpu-glossary/readme) ｜ [GitHub 源码](https://github.com/modal-labs/gpu-glossary)（系统图解 SM、Tensor Core、Warp、HBM/SRAM、PTX 与 CUDA 执行模型）
   - **GPU MODE 公开讲座**：[github.com/gpu-mode/lectures](https://github.com/gpu-mode/lectures)（一线内核工程师讲授 CUDA/Triton、Hopper TMA/WGMMA、FlashAttention 与低精度 GEMM）
7. **官方内核文档、微缩放 FP4 与编译教程**
   - **NVIDIA CUDA & GEMM 性能指南**：[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) ｜ [DL Matrix Multiplication Performance Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
   - **OpenAI Triton 官方内核教程**：[Triton Getting-Started Tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html)（含 Fused Softmax、Matmul、Fused Attention、Grouped GEMM、Persistent 与 Block-Scaled Matmul 可运行案例）
   - **NVIDIA CUTLASS**：[CUTLASS 最新文档](https://docs.nvidia.com/cutlass/latest/index.html) ｜ [NVIDIA/cutlass 仓库](https://github.com/NVIDIA/cutlass)（CuTe 布局代数与 Hopper/Blackwell FP8/MXFP4/NVFP4 模板）
   - **NVIDIA NVFP4 技术报告**：[Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)（Blackwell `E2M1 + G=16 FP8` 微缩放原理与精度边界）
8. **一线参考内核实现仓库（源码精读）**
   - **FlashAttention**：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（IO 感知片上分块与 FlashAttention-2/3/4）
   - **FlashInfer**：[FlashInfer 文档](https://docs.flashinfer.ai/) ｜ [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)（面向推理服务的可组合 Paged/Ragged/MLA 与 FP4/FP8 注意力核）
   - **TileLang**：[tile-ai/tilelang](https://github.com/tile-ai/tilelang)（分块级 DSL，显著降低 FlashMLA、稀疏注意力与低比特内核编写门槛）
   - **DeepSeek FlashMLA**：[deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)（Hopper/Blackwell 生产级分页 MLA 解码核）
   - **DeepSeek DeepGEMM**：[deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)（轻量 JIT 细粒度块缩放 FP8 稠密与 MoE 分组 GEMM）
   - **PyTorch torchao**：[pytorch/ao](https://github.com/pytorch/ao)（PyTorch 原生 INT4/FP8/MXFP4 量化与稀疏工作流）

### 核心概念核对清单

- [ ] 量化比较 H100 FP16 (`I*=295`)、H100 FP8 (`I*=591`) 与 B200 NVFP4 (`I*=1125`) 的拐点跃迁及对临界批大小 `B*` 的影响。
- [ ] 推导 Online Softmax 递推重标定公式，并说明为何超快 FP8/FP4 张量核下 `exp2` 特殊函数单元（SFU）仍可能成为瓶颈。
- [ ] 分清寄存器反量化融合核（Marlin，小批内存受限占优）与原生 FP8/NVFP4 张量核 GEMM（大批量算力受限占优）的切换边界。

> **对应交互演示直达**：[P03 Roofline 仿真](/slides/llm-inference/#s3) · [P14 NVFP4/MXFP4 字节账本](/slides/llm-inference/#s14) · [P18 FA-3/4 与 FlashMLA](/slides/llm-inference/#s18) · [P19 DeepGEMM 与 TileLang](/slides/llm-inference/#s19) · [P21 异步卸载与端侧 LUT](/slides/llm-inference/#s21) · [P23 Paged/Radix 虚拟显存](/slides/llm-inference/#s23) · [P30 NVL72 超节点](/slides/llm-inference/#s30) · [P31 HBM-PIM](/slides/llm-inference/#s31)

---

## Stage 04 · 分布式推理服务、Wide-EP MoE 与分布式 KV 池 {#stage-04}

**阶段目标**：从单卡算子跃升至数据中心在线推理集群，掌握双 SLO 指标（TTFT / TPOT / Goodput）、连续批与微批重叠、PD/AF 解耦、大规模 Wide-EP MoE 通信隐藏、多级 KV 内存池与开源生产推理框架选型。

### 推荐英文研究生课程、手册与前沿工程报告

1. **CMU 11-868 — Large Language Model Systems**
   - 2026 秋季课程主页：[CMU 11-868 Fall 2026](https://llmsystem.github.io/llmsystem2026fall/) ｜ 2026 春季归档：[CMU 11-868 Spring 2026](https://llmsystem.github.io/llmsystem2026spring/)
   - **重点聚焦**：紧贴 2026 前沿的研究生课程，系统讲授 Hopper/Blackwell 内核、MoE 系统、vLLM/SGLang 调度、KV 缓存体系与投机解码。
2. **UCSD CSE 234 — Data Systems for Machine Learning（Hao Zhang）**
   - 课程主页与阅读清单：[UCSD CSE 234](https://haoailab.com/cse234-w25/)
   - **重点聚焦**：深入剖析在线 LLM 服务引擎、Prefill/Decode 解耦、注意力系统与 Agentic 推理调度。
3. **CMU 10-714 — Deep Learning Systems（Zico Kolter & Tianqi Chen）**
   - 课程主页（完整视频、讲义与框架实验）：[dlsyscourse.org](https://dlsyscourse.org/)
   - **重点聚焦**：自动微分、计算图调度、算子代码生成与底层运行时架构的扎实工程根基。
4. **Hugging Face — The Ultra-Scale Playbook**
   - 免费互动英文指南：[Hugging Face Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
   - **重点聚焦**：用第一性原理图解 DP / TP / PP / CP / EP 集合通信量公式与计算-通信重叠（Overlap）边界条件。
5. **一线前沿工程剖析（必读英文技术博客）**
   - **Thinking Machines Lab**：[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)（深度剖析批大小不变性、浮点归约顺序与确定性推理内核设计）
   - **NVIDIA Dynamo 架构博文**：[Introducing NVIDIA Dynamo for Scaling Reasoning AI Models](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/)（数据中心级 PD 解耦、KV 感知路由与动态 GPU 配比规划器）
6. **生产级推理引擎、解耦框架与分布式 KV 池生态（全部官方入口）**
   - **vLLM**：[官方文档](https://docs.vllm.ai/en/latest/) ｜ [vllm-project/vllm](https://github.com/vllm-project/vllm) ｜ [工程博客](https://vllm.ai/blog)（PagedAttention、V1 引擎、Chunked Prefill 与多后端服务）
   - **SGLang & LMSYS**：[官方文档](https://docs.sglang.io/) ｜ [sgl-project/sglang](https://github.com/sgl-project/sglang) ｜ [LMSYS 博客](https://www.lmsys.org/blog/)（RadixAttention、零开销调度、XGrammar 与大规模 Wide-EP PD 解耦）
   - **NVIDIA TensorRT-LLM**：[官方文档](https://nvidia.github.io/TensorRT-LLM/) ｜ [NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)（FP8/NVFP4 张量核编译、解耦服务与 Blackwell 极致优化）
   - **NVIDIA Dynamo**：[官方文档](https://docs.nvidia.com/dynamo/) ｜ [ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo)（多节点解耦编排、NIXL 零拷贝 KV 传输与 KV 感知路由）
   - **DeepSeek 分布式基础设施**：[open-infra-index 总索引](https://github.com/deepseek-ai/open-infra-index) ｜ [DeepEP](https://github.com/deepseek-ai/DeepEP) ｜ [DualPipe](https://github.com/deepseek-ai/DualPipe) ｜ [3FS](https://github.com/deepseek-ai/3FS)（Wide-EP NVLink/RDMA 通信核、双微批重叠与高吞吐 KV 分布式文件系统）
   - **Mooncake**：[官方文档](https://kvcache-ai.github.io/Mooncake/) ｜ [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake)（以 KVCache 为中心的解耦架构与 RDMA Transfer Engine）
   - **LMCache**：[官方文档](https://docs.lmcache.ai/) ｜ [LMCache/LMCache](https://github.com/LMCache/LMCache)（GPU/DRAM/NVMe/网络跨引擎分级 KV 共享与 CacheBlend）
   - **vLLM AIBrix**：[vllm-project/aibrix](https://github.com/vllm-project/aibrix)（Kubernetes 原生分布式 KV 路由、弹性扩缩容与多 LoRA 控制面）

### 核心概念核对清单

- [ ] 精确区分 **TTFT**、**TPOT / ITL** 与 **Goodput**，理解为何高裸吞吐在高尾延迟下依然违反线上 SLO。
- [ ] 推导 **Wide-EP MoE** 在 `EP = 8 → 64 → 256` 下单卡权重读取与跨机 RDMA All-to-All 的消长，以及双微批重叠（TBO）与 EPLB 冗余副本的收益边界。
- [ ] 手算 **分布式 KV 池** 传输时间 `T_fetch = M_kv / BW_pool + T_lat` 与本地重算 `T_recomp` 的盈亏点 `L*`（对比 GQA-70B 与 MLA-671B）。
- [ ] 根据业务画像（长文 RAG、LRM 深度推理、高并发多轮 Agent、端侧部署）构建无冲突的六层正交组合。

> **对应交互演示直达**：[P24 迭代级调度演进](/slides/llm-inference/#s24) · [P25 PD/AF 解耦与双路径](/slides/llm-inference/#s25) · [P26 Wide-EP 与 DeepEP 仿真](/slides/llm-inference/#s26) · [P27 分布式 KV 池盈亏仿真](/slides/llm-inference/#s27) · [P28 Agentic 与六大框架矩阵](/slides/llm-inference/#s28) · [P32 全栈正交综合](/slides/llm-inference/#s32)

---

## 12 周自修节奏与动手实践闭环 {#study-plan}

建议采用“**英文主课建直觉 + 微型代码复现 + 7 组交互仿真器校验定量边界**”的闭环节奏：

| 周次 | 核心学习主线 | 推荐动手小实验（Micro-Project） | 配套交互仿真自检 |
| :--- | :--- | :--- | :--- |
| **W1–W2** | Stage 01 线代、信息论与序列建模 | 用 NumPy 复现白化 SVD、Hadamard 正交旋转压平激活尖峰与信息熵阈值剪枝 | [P06 熵剪枝滑块](/slides/llm-inference/#s6) · [P14 旋转与 FP4 字节账本](/slides/llm-inference/#s14) |
| **W3–W4** | Stage 02 Karpathy + CS336 + 6.5940 + LRM 指南 | 手写带 KV Cache 与 GQA/MLA 对比的精简解码循环，并统计 CoT 长度 vs 准确率曲线 | [P08 思考预算滑块](/slides/llm-inference/#s8) · [P11 MLA 吸收](/slides/llm-inference/#s11) |
| **W5–W7** | Stage 03 Scaling Book + CMU 15-418 + OSTEP + Triton/CUTLASS | 用 Triton 实现分块 Online Softmax 注意力前向核，并在 Nsight 中对照 Roofline 拐点 | [P03 H100/B200 Roofline 仿真](/slides/llm-inference/#s3) · [P20 投机树 `k/α` 仿真](/slides/llm-inference/#s20) |
| **W8–W12** | Stage 04 CMU 11-868 + CSE 234 + Ultra-Scale + 开源源码精读 | 压测对比 vLLM/SGLang 开启 Chunked Prefill、Radix/LMCache 前缀复用与 PD 解耦后的 P99 TTFT/TPOT | [P26 Wide-EP 仿真](/slides/llm-inference/#s26) · [P27 KV 池盈亏仿真](/slides/llm-inference/#s27) · [P32 全栈综合](/slides/llm-inference/#s32) |

---

### 快捷返回

- **打开 32 页全屏交互式演示文稿**：[高效大模型推理：从物理瓶颈到全栈协同（32 页 · 7 组仿真）](/slides/llm-inference/)
- **浏览精选论文清单与 2022–2026 演进脉络**：[LLM 高效推理精选论文清单与技术演进脉络](/posts/llm-inference-paper-list/)
- **查看演示文稿导航说明与 JSON 目录接口**：[交互式演示文稿总览页](/posts/llm-inference-interactive-slides/) · [`slides.json`](/slides/llm-inference/slides.json)
- **PPT 六章深度解读系列**：[CH 00 物理与推理经济](/posts/llm-inference-ch00-roofline-physics/) · [CH 01 数据级与测试时](/posts/llm-inference-ch01-data-level/) · [CH 02 模型与 FP4](/posts/llm-inference-ch02-model-level/) · [CH 03 单机内核与并行解码](/posts/llm-inference-ch03-engine-kernels/) · [CH 04 分布式服务与 KV 池](/posts/llm-inference-ch04-distributed-serving/) · [CH 05 硬件协同与正交综合](/posts/llm-inference-ch05-hardware-synergy/)
