---
title: "LLM 高效推理精读（三）：模型级重构与压缩——MoE、MLA、SSM、量化与稀疏（P08–P14）"
date: 2026-12-06T12:00:00+08:00
description: "逐页精读 PPT 第 08–14 页：从单步字节账本出发，系统解析 MoE 无辅助损失均衡、MLA 矩阵吸收与 RoPE 解耦、DeltaNet 与混合架构、正交旋转量化、2:4 与头分工稀疏、白化 SVD 与在线蒸馏。"
tags: ["LLM推理", "MoE", "MLA", "SSM", "模型量化", "分章精读"]
series: ["LLM 高效推理 PPT 分章精读"]
math: true
ShowToc: true
TocOpen: true
---

> **系列导航**：[← 上一章：数据级序列控制](/posts/llm-inference-ch01-data-level/) ｜ [打开交互演示对应章节（P08–P14）](/slides/llm-inference/#s8) ｜ [配套先修路线（Stage 02 · Transformer 与压缩）](/posts/llm-inference-learning-roadmap/#stage-02) ｜ [下一章：单机引擎与内核 →](/posts/llm-inference-ch03a-inference-engine/)

当第一层把有效序列长度压缩至信息论下界后，残余词元在每一步前向传播中仍然受制于庞大的权重规模与线性的 KV Cache 体积。第二层的核心目标是压低**单步访存字节数**：

$$
\mathrm{Bytes}_{\mathrm{step}} \approx \underbrace{b_W \cdot P_{\mathrm{act}}}{\text{权重搬运}} + \underbrace{2\,L_{\mathrm{ctx}} N_{\mathrm{layer}} H_{\mathrm{kv}} d_h \cdot b_{\mathrm{KV}}}{\text{KV Cache 搬运}}
$$

需要明确该账本的适用边界：上式给出的是**单请求（$B=1$）标准注意力前向的主项估算**；在多请求并发批处理下，KV 搬运随批大小 $B$ 缩放，而 MoE 的权重读取总量则取决于同一批内所有词元所命中专家的**并集**，因此高并发下的带宽账本会进一步耦合调度策略。围绕这一公式，第二层沿**原生架构重构（P09–P11）**与**存量模型后训练压缩（P12–P14）**两条路径并行展开。

![第 02 章：模型级原生重构与存量压缩双轨架构图](/img/llm-inference-ch02-model-flow.svg)

---

## 第 09 页：稀疏条件计算——MoE 动态路由与无辅助损失均衡 {#s9}

> **交互式演示直达**：[第 09 页稀疏 MoE 实时粒子路由仿真](/slides/llm-inference/#s9)

在标准 Transformer 中，前馈网络（FFN/MLP）往往占据总参数量的三分之二以上，且每个词元均须激活全部参数。Mixture-of-Experts（MoE）从 Shazeer 等人（ICLR 2017）、Switch Transformers（JMLR 2021）到 Mixtral 与 OLMoE，通过门控路由让每个词元仅激活 $k$ 个细粒度专家，从而将**模型知识总容量 $P_{\mathrm{total}}$** 与**单步激活计算量 $P_{\mathrm{act}}$** 解耦（常见仅激活约 $5\%$–$15\%$ 参数）。

### 1.1 路由坍塌与无辅助损失负载均衡（Auxiliary-Loss-Free）

常规 $\mathrm{Top}\text{-}k$ 路由容易陷入“富者愈富”的热点倾斜（Routing Collapse）：少数热门专家堆积海量词元，其余专家闲置。早期方法在训练损失中加入辅助负载均衡惩罚项（Auxiliary Loss），但过强的惩罚权重会直接干扰主任务梯度，拉低语言建模精度。

DeepSeek-V3 与 Wang 等人（2024）提出的**无辅助损失均衡策略（Auxiliary-Loss-Free Load Balancing）**（Han & Zhong 在 NeurIPS 2025 Workshop 给出了其理论收敛分析）通过解耦“选谁”和“怎么加权”解决了这一矛盾：

$$
y = E_{\mathrm{shared}}(x) + \sum_{i \in \mathrm{Top}\text{-}k(s_i + b_i)} g_i(x)\, E_i(x), \qquad b_i \leftarrow b_i - \gamma\,\mathrm{sign}(\mathrm{load}_i - \bar{l})
$$

这里核心设计在于：**动态偏置项 $b_i$ 仅加在路由筛选分数 $s_i + b_i$ 中用于决定 $\mathrm{Top}\text{-}k$ 归属，而不改写最终输出的归一化门控权重 $g_i(x)$**；一旦某专家 $i$ 的历史负载超出均值 $\bar{l}$，偏置 $b_i$ 自动下调一个微步长 $\gamma$，从而在零辅助梯度干扰下平滑负载。同时，常驻的共享专家 $E_{\mathrm{shared}}$ 负责吸收跨领域通用知识，避免路由专家重复冗余学习。

### 1.2 边界与推理期代价

- **静态显存不降反增**：MoE 降低的是单样本激活计算量 $P_{\mathrm{act}}$，但总参数 $P_{\mathrm{total}}$ 依然必须全量驻留或跨卡切分在显存/内存中。
- **高并发下激活并集膨胀**：当单卡批大小 $B$ 较大时，同批词元几乎会命中所有专家，权重搬运退化为搬运全量专家参数，使系统收益依赖专家并行与专门路由调度（见第 3.2 章 P24）。

---

## 第 10 页：高效注意力演进——GQA、MLA 矩阵吸收与原生稀疏 {#s10}

> **交互式演示直达**：[第 10 页高效注意力与 MLA 矩阵吸收动画](/slides/llm-inference/#s10)

当 MoE 把 FFN 瘦身之后，Decode 阶段的主导瓶颈迅速转向随上下文长度线性增长的 KV Cache（$M_{\mathrm{kv}}$）。

### 2.1 从 MHA、MQA/GQA 到多头潜在注意力（MLA）

- **MHA → MQA → GQA**：标准多头注意力（MHA）为每个查询头独立缓存键/值向量；Multi-Query Attention（Shazeer, 2019）让所有头共享 1 份 KV；Grouped-Query Attention（GQA, EMNLP 2023）在两者间折中，每组查询头共享 1 个 KV 头，兼顾压缩率与表达力。
- **MLA 低秩联合压缩与矩阵吸收（DeepSeek-V2 / TransMLA）**：MLA 更进一步，不再粗暴删减头数，而是把所有头的键值联合压缩为一个低维潜在向量 $c_t^{\mathrm{KV}} = W^{\mathrm{DKV}} h_t \in \mathbb{R}^{d_c}$（$d_c \ll H d_h$），只在显存中缓存极薄的 $c_t^{\mathrm{KV}}$。在推理阶段，利用**矩阵乘法结合律**把原本用于还原高维键的升维矩阵 $W^{\mathrm{UK}}$ 离线吸收进查询投影矩阵 $W^Q$：

$$
q_t^\top \big(W^{\mathrm{UK}} c_t^{\mathrm{KV}}\big) = \big(q_t^\top W^{\mathrm{UK}}\big)\, c_t^{\mathrm{KV}}
$$

同理，值矩阵的上投影 $W^{\mathrm{UV}}$ 可被吸收进输出矩阵 $W^O$。需要特别注意两处工程细节：
1. **解耦旋转位置编码（Decoupled RoPE）**：由于 RoPE 旋转矩阵 $R_{\Theta, t}$ 依赖于相对位置下标、夹在 $q_t$ 与 $k_t$ 之间且不满足跨位置结合律吸收，MLA 专门拆分出一条极窄的共享/解耦位置键向量 $k_t^R$ 单独缓存，内容分量则完全保留低秩潜向量吸收能力。
2. **存算节省实账**：以 DeepSeek-V2 配置为例，相比标准 MHA，MLA 可减少超 $93\%$ 的 KV Cache 占用（即缓存体积降至约 $6.7\%$），在同样显存上限下大幅提高可并发批容量；TransMLA 进一步探索了将存量 GQA 模型迁移为 MLA 格式的路径。

### 2.2 跨层共享与硬件对齐原生稀疏（YOCO、CLA、NSA、MoBA）

- **跨层缓存压缩**：YOCO（NeurIPS 2024）采用“自解码器 + 交叉解码器”结构仅缓存顶层全局 KV；CLA（Cross-Layer Attention, NeurIPS 2024）让相邻层共享同一份 KV 投影；IndexCache（COLM 2026）探索跨层复用稀疏索引。
- **原生可训练块稀疏**：早期后训练稀疏常与 GPU 分块计算脱节。NSA（Native Sparse Attention, ACL 2025）与 MoBA（Mixture of Block Attention, NeurIPS 2025）在预训练阶段即引入“粗粒度块压缩 + 关键块精选 + 局部滑窗”三路协同，直接与硬件分块尺寸对齐；Differential Transformer（ICLR 2025）则通过双注意力做差抑制注意力噪声。

**边界**：即便经过低秩压缩或原生稀疏，Softmax 注意力本质上仍需维护随序列长度 $L$ 增长的显存队列（$\mathcal{O}(L)$ 空间复杂度），难以无限外推至超长流式交互。

---

## 第 11 页：亚二次架构——选择性状态空间、Delta Rule 与混合范式 {#s11}

> **交互式演示直达**：[第 11 页 Transformer $\mathcal{O}(L)$ vs SSM/DeltaNet $\mathcal{O}(1)$ 流式步进动画](/slides/llm-inference/#s11)

为了从数学复杂度根源解除纯递推层单步状态对长度 $L$ 的依赖，结构化状态空间模型（S4、Mamba、Mamba-2 的状态空间对偶 SSD 及 Mamba-3）与线性注意力演化出了带**选择性擦写机制**的关联记忆递推范式。

### 3.1 从简单累加到 Gated Delta Rule

早期线性注意力通过 $S_t = S_{t-1} + v_t k_t^\top$ 累加历史键值对，但在定长矩阵 $S_t \in \mathbb{R}^{d_v \times d_k}$ 中不断叠加外积会造成不同键之间的信号串扰，导致记忆容量迅速饱和。Gated Delta Networks（ICLR 2025）以及 RWKV-7、Titans 等工作引入门控遗忘因子 $\alpha_t$ 与误差修正写入强度 $\beta_t$：

$$
S_t = \alpha_t\, S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top, \qquad y_t = S_t q_t
$$

其几何意义十分清晰：$(I - \beta_t k_t k_t^\top)$ 先沿着新键 $k_t$ 的投影方向精确擦除旧记忆残留，随后再写入新值 $\beta_t v_t k_t^\top$。因此无论历史序列增长到多少万词元，**纯递推层每步更新所需的显存与计算均保持 $\mathcal{O}(1)$ 恒定尺度**。

### 3.2 为什么主流落地转向混合架构（Hybrid 7:1）？

定长状态压缩在逐字精确复制（Exact Copy）、超长距离“大海捞针（Needle-in-a-Haystack）”及多跳符号查证上，仍受限于有限维状态矩阵的信息瓶颈。因此，Jamba、Samba、Hymba 以及 MiniMax-01 等工业级混合模型普遍采用**多层线性/SSM 递推夹杂少量标准全注意力层**的设计（例如典型 7:1 比例）：
- 绝大多数层享受 $\mathcal{O}(1)$ 状态与高吞吐；
- 少数全注意力层保留精确的 $\mathcal{O}(L)$ 全局回溯锚点（也意味着混合模型整网仍保留了这部分注意力层的线性 KV 开销）。

---

## 第 12 页：模型量化——异常值平滑迁移、正交旋转与超低比特 {#s12}

> **交互式演示直达**：[第 12 页模型量化（含正交旋转平滑度 $\theta$ 交互滑块）](/slides/llm-inference/#s12)

MoE、MLA 与 SSM 均须在预训练阶段介入；面对海量存量大模型，**量化（Quantization）** 直接按位宽比例 $b/16$ 缩减权重、激活与 KV 缓存的字节体积。

### 4.1 激活异常值难题与两种实数域等价变换

将 16-bit 浮点数映射为 8-bit 或 4-bit 定点数时，核心障碍在于 LLM 隐藏激活 $X$ 的少数特定通道经常出现比其余通道大数十倍的**极端异常值（Activation Outliers）**，直接撑爆整张量或逐 Token 的量化刻度，令普通值全部坍塌到零附近。为在不改变实数输出的前提下消除异常尖峰，研究提出两类核心等价变换：

$$
\big(X\,\mathrm{diag}(s)^{-1}\big)\big(\mathrm{diag}(s)\,W\big) = XW, \qquad (XQ)(Q^\top W) = XW \quad (Q^\top Q = I)
$$

1. **逐通道缩放迁移（SmoothQuant、AWQ、QServe）**：通过可逆对角缩放因子 $s$ 把激活侧的放大倍数平滑转移给量化容忍度更高的权重侧（AWQ 则基于激活显著性保护关键权重通道），平滑打通 W8A8 与 W4A8KV4 推理；但在 4-bit 全量化（W4A4）下，单靠缩放仍难以兼顾双方动态范围。
2. **正交旋转平滑（QuIP#、QuaRot、SpinQuant）**：借助满足 $Q^\top Q = I$ 的正交矩阵（如快速 Walsh-Hadamard 变换或可学习旋转矩阵），在不改变向量内积与范数的前提下把单个坐标轴上的极端尖峰均匀打散到全维度，并可将 $Q^\top$ 离线吸收进相邻线性权重中，从而实现端到端 4-bit（甚至结合分组与 KV 2-bit）低损量化。

### 4.2 权重量化、KV 2-bit 与原生超低比特前沿

- **权重量化（GPTQ、AWQ）**：基于二阶海森矩阵逐列补偿量化误差（GPTQ）或激活感知通道缩放（AWQ），广泛用于带宽受限单并发场景下的 W4A16 提速。
- **KV Cache 极限量化（KIVI、KVQuant、Oaken）**：利用 Key 通道间偏差大、Value 词元间偏差大的非对称特征，KIVI 采用 Key 逐通道、Value 逐词元策略实现无微调 2-bit KV 压缩；Oaken 则结合在线-离线混合策略应对异常 KV。
- **微缩放 FP4 与原生三值（NVFP4、BitNet b1.58、ParetoQ）**：NVIDIA NVFP4 通过每 16 个元素共享局部缩放因子实现硬件对齐的 4-bit 预训练；BitNet b1.58 将权重约束在 $\{-1, 0, +1\}$ 三值空间以替代传统浮点乘法；ParetoQ 系统梳理了极低比特（1–4 bit）下的缩放定律前沿。

**权衡边界**：极低比特量化对校准集分布敏感；若缺乏寄存器级融合反量化算子，量化收益会被转换开销抵消（见第 3.1 章 P17）；在数学长思维链等容错率极低的生成任务中，激进 2–3 bit 量化可能导致推理中途误差累积失真。

---

## 第 13 页：剪枝与稀疏化——2:4 权重、Prefill 块稀疏与头分工 KV 驱逐 {#s13}

> **交互式演示直达**：[第 13 页静态/动态稀疏化矩阵扫描动画](/slides/llm-inference/#s13)

与压缩表示位宽正交，稀疏化直接跳过或剔除冗余元素：

1. **静态权重与层剪枝**：随机非结构化置零（即便高达 50%）因稀疏索引不规则，在通用 GPU 上极难获得实际加速。**2:4 半结构化稀疏**（SparseGPT、Wanda）强制每连续 4 个权重中保留 2 个非零元，才能对齐硬件稀疏张量核（Sparse Tensor Core）实现算力提速；SliceGPT 借正交变换裁剪整列隐维，ShortGPT 则识别并移除冗余度较高的中间 Transformer 层。
2. **Prefill 动态块稀疏（MInference 1.0、XAttention）**：长文本预填充时，注意力矩阵呈现出显著的“斜线/垂直线/局部块”几何模式。MInference 1.0 与 XAttention（反斜对角线打分）在运行时仅用极轻探查即可在线跳过大量近零计算块，显著加速超长预填充。
3. **Decode 阶段头分工与 KV 驱逐**：概念上可将各注意力头 $h$ 对历史位置 $j$ 的保留掩码抽象为：

$$
\mathcal{M}_{h,j} = \mathbb{I}\Big(h \in \mathcal{H}_{\mathrm{ret}} \;\lor\; j \in \mathcal{S}_{\mathrm{sink}} \cup \mathcal{S}_{\mathrm{heavy}} \cup \mathcal{S}_{\mathrm{win}}\Big)
$$

其中 StreamingLLM 揭示了保留序列开头 1–4 个**注意力汇点（Attention Sinks）**对稳定流式生成的必要性；H2O 与 SnapKV 分别基于累计注意力或观测窗筛选“重击手（Heavy Hitters）”保留；Quest 面向 Query 动态按页检索 KV；DuoAttention（ICLR 2025）进一步将注意力头显式划分为必须保留全文 KV 的**检索头 $\mathcal{H}_{\mathrm{ret}}$** 与仅需维护“汇点 + 局部窗”的**流式头**；SkipKV（MLSys 2026）则在推理大模型场景中探索选择性跳过 KV 生成与存储。

**边界风险**：在不可逆的离线 KV 驱逐中，一旦早期关键实体被丢弃，后续若出现此前未预料到的回溯查询，信息将无法恢复（故检索头保留与页面级按需唤回往往比盲目硬驱逐更稳健）。

---

## 第 14 页：低秩重构、在线策略蒸馏与词元级动态深度 {#s14}

> **交互式演示直达**：[第 14 页白化 SVD、在线蒸馏与早退动画](/slides/llm-inference/#s14)

模型级优化的最后一块拼图涵盖矩阵低秩、架构检索重组、蒸馏对齐以及动态深度分配：

1. **激活白化截断 SVD（SVD-LLM、Palu）**：标准奇异值分解直接对权重矩阵 $W$ 截断小奇异值，忽视了输入激活 $X$ 各方向能量分布不均的事实。SVD-LLM 先利用激活协方差构造可逆白化矩阵 $S$（满足 $S S^\top = X X^\top$）对齐输出重构误差，再截断并回乘 $S^{-1}$ 还原权重；Palu 则把这一思想拓展到 KV 投影矩阵的低秩压缩中：

$$
W S \approx U_r \Sigma_r V_r^\top, \qquad \widehat{W} = U_r \Sigma_r V_r^\top S^{-1}
$$

2. **推理导向神经架构搜索（Puzzle、Jet-Nemotron）**：通过蒸馏辅助架构搜索或后训练层替换，将传统稠密大模型异构重组为满足特定延迟与显存预算的高效混合子网。
3. **在线策略知识蒸馏（GKD、Minitron、DeepSeek-R1 蒸馏、Self-Distilled Reasoner）**：传统离线蒸馏仅让小模型在静态数据集或教师输出轨迹上做交叉熵拟合，推理时一旦小模型自己生成偏离，就会出现严重的曝光偏差（Exposure Bias）。在线策略蒸馏（On-Policy Distillation, GKD）直接在**学生模型自身采样的轨迹 $y \sim p_S$** 上计算与教师分布的散度并实时纠偏：

$$
\mathcal{L}_{\mathrm{OPD}} = \mathbb{E}_{x,\; y \sim p_S}\left[\sum_t \mathrm{KL}\big(p_S(\cdot \mid x, y_{\lt t}) \,\Vert\, p_T(\cdot \mid x, y_{\lt t})\big)\right]
$$

Minitron 实践证明了“结构化剪枝 + 蒸馏恢复”在中小规模强模型家族中的高性价比，而 DeepSeek-R1 则验证了高质量长思维链轨迹向轻量基座蒸馏的显著推理迁移效应。
4. **词元级动态深度与早退（DeeBERT、CALM、LayerSkip、Mixture-of-Depths、Dr.LLM）**：简单高频功能词往往在浅层表征已足够确定，无需遍历全部深层计算；而复杂推理关键词元则分配全深度算力。LayerSkip 进一步结合浅层早退与自身深层校验形成“自投机解码”，消除额外草稿模型依赖。

### 本层因果边界

至此，第二层已经在算法与数值表示维度压低了理论 FLOPs、激活参数、KV 体积与位宽。但在真实芯片上，**“理论算量或字节数减半”绝不自动等于“端到端耗时减半”**：标准注意力依然可能反复读写片外 HBM、4-bit 权重若先解压回 HBM 会白白浪费带宽、且自回归仍以 $\tau = 1$ 串行锁死 Tensor Core。要把模型压缩转化为真实芯片吞吐，必须进入**第三层上：单机推理引擎**。

---

## 本章核验参考文献（按 PPT 页码分组） {#references}

以下条目全部对应交互式演示文稿底部可点击核验的原始文献，点击文末链接可直达论文页面：

### 对应 PPT 第 09 页（[跳转到交互演示第 09 页](/slides/llm-inference/#s9)）

1. N. Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer," *ICLR 2017*. [原文链接](https://doi.org/10.48550/arXiv.1701.06538)
2. W. Fedus, B. Zoph, and N. Shazeer, "Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity," *JMLR, 2021*. [原文链接](https://doi.org/10.48550/arXiv.2101.03961)
3. A. Q. Jiang et al., "Mixtral of experts," *arXiv:2401.04088, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2401.04088)
4. L. Wang, H. Gao, C. Zhao, X. Sun, and D. Dai, "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts," *arXiv:2408.15664, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2408.15664)
5. DeepSeek-AI, A. Liu, B. Feng, B. Xue, B. Wang, and B. Wu, "DeepSeek-V3 Technical Report," *arXiv:2412.19437, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2412.19437)
6. X. Y. Han and Y. Zhong, "A Theoretical Framework for Auxiliary-Loss-Free Load Balancing of Sparse Mixture-of-Experts in Large-Scale AI Models," *NeurIPS 2025 Workshop*. [原文链接](https://doi.org/10.48550/arXiv.2512.03915)
7. Y. Zhou et al., "Mixture-of-experts with expert choice routing," *NeurIPS 2022*. [原文链接](https://doi.org/10.52202/068431-0515)
8. N. Muennighoff, L. Soldaini, D. Groeneveld, K. Lo, J. Morrison, and S. Min, "OLMoE: Open Mixture-of-Experts Language Models," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2409.02060)

### 对应 PPT 第 10 页（[跳转到交互演示第 10 页](/slides/llm-inference/#s10)）

1. N. Shazeer, "Fast transformer decoding: One write-head is all you need," *arXiv:1911.02150, 2019*. [原文链接](https://doi.org/10.48550/arXiv.1911.02150)
2. J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebr’on, and S. Sanghai, "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints," *EMNLP 2023*. [原文链接](https://doi.org/10.18653/v1/2023.emnlp-main.298)
3. DeepSeek-AI, A. Liu, B. Feng, B. Wang, B. Wang, and B. Liu, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model," *arXiv:2405.04434, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2405.04434)
4. Y. Sun, L. Dong, Y. Zhu, S. Huang, W. Wang, and S. Ma, "You Only Cache Once: Decoder-Decoder Architectures for Language Models," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-0235)
5. W. Brandon, M. Mishra, A. Nrusimha, R. Panda, and J. R. Kelly, "Reducing Transformer Key-Value Cache Size with Cross-Layer Attention," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-2758)
6. F. Meng, P. Tang, X. Tang, Z. Yao, X. Sun, and M. Zhang, "TransMLA: Multi-Head Latent Attention Is All You Need," *arXiv:2502.07864, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2502.07864)
7. J. Yuan, H. Gao, D. Dai, J. Luo, L. Zhao, and Z. Zhang, "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention," *ACL 2025*. [原文链接](https://doi.org/10.18653/v1/2025.acl-long.1126)
8. E. Lu, Z. Jiang, J. Liu, Y. Du, T. Jiang, and C. Hong, "MoBA: Mixture of Block Attention for Long-Context LLMs," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-0602)
9. Y. Bai, Q. Dong, T. Jiang, X. Lv, Z. Du, and A. Zeng, "IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse," *COLM 2026*. [原文链接](https://doi.org/10.48550/arXiv.2603.12201)
10. A. Katharopoulos, A. Vyas, N. Pappas, and F. Fleuret, "Transformers are rnns: Fast autoregressive transformers with linear attention," *ICML 2020*. [原文链接](https://doi.org/10.48550/arXiv.2006.16236)
11. T. Ye, L. Dong, Y. Xia, Y. Sun, Y. Zhu, and G. Huang, "Differential Transformer," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2410.05258)

### 对应 PPT 第 11 页（[跳转到交互演示第 11 页](/slides/llm-inference/#s11)）

1. A. Gu, K. Goel, and C. R’e, "Efficiently modeling long sequences with structured state spaces," *ICLR 2022*. [原文链接](https://doi.org/10.48550/arXiv.2111.00396)
2. A. Gu and T. Dao, "Mamba: Linear-time sequence modeling with selective state spaces," *COLM 2024*. [原文链接](https://doi.org/10.48550/arXiv.2312.00752)
3. T. Dao and A. Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality," *ICML 2024*. [原文链接](https://doi.org/10.48550/arXiv.2405.21060)
4. A. Lahoti, K. Y. Li, B. Chen, C. Wang, A. Bick, and J. Z. Kolter, "Mamba-3: Improved Sequence Modeling using State Space Principles," *ICLR 2026*. [原文链接](https://doi.org/10.48550/arXiv.2603.15569)
5. S. Yang, J. Kautz, and A. Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2412.06464)
6. B. Peng, R. Zhang, D. Goldstein, E. Alcaide, X. Du, and H. Hou, "RWKV-7 "Goose" with Expressive Dynamic State Evolution," *COLM 2025*. [原文链接](https://doi.org/10.48550/arXiv.2503.14456)
7. A. Behrouz, P. Zhong, and V. Mirrokni, "Titans: Learning to Memorize at Test Time," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-3786)
8. MiniMax, A. Li, B. Gong, B. Yang, B. Shan, and C. Liu, "MiniMax-01: Scaling Foundation Models with Lightning Attention," *arXiv:2501.08313, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2501.08313)
9. AI21, "Jamba: AI21's Groundbreaking SSM-Transformer Model," *arXiv:2403.19887, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2403.19887)
10. L. Ren, Y. Liu, Y. Lu, Y. Shen, C. Liang, and W. Chen, "Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2406.07522)
11. X. Dong, Y. Fu, S. Diao, W. Byeon, Z. Chen, and A. S. Mahabaleshwarkar, "Hymba: A Hybrid-head Architecture for Small Language Models," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2411.13676)

### 对应 PPT 第 12 页（[跳转到交互演示第 12 页](/slides/llm-inference/#s12)）

1. E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh, "Gptq: Accurate post-training quantization for generative pre-trained transformers," *ICLR 2023*. [原文链接](https://doi.org/10.48550/arXiv.2210.17323)
2. J. Lin, J. Tang, H. Tang, S. Yang, X. Dang, and S. Han, "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration," *MLSys 2024*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html)
3. A. Tseng, J. Chee, Q. Sun, V. Kuleshov, and C. De Sa, "Quip#: Even better LLM quantization with hadamard incoherence and lattice codebooks," *ICML 2024*. [原文链接](https://doi.org/10.48550/arXiv.2402.04396)
4. G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth, and S. Han, "Smoothquant: Accurate and efficient post-training quantization for large language models," *ICML 2023*. [原文链接](https://doi.org/10.48550/arXiv.2211.10438)
5. S. Ashkboos et al., "Quarot: Outlier-free 4-bit inference in rotated llms," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-3180)
6. Z. Liu et al., "SpinQuant--LLM quantization with learned rotations," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2405.16406)
7. Y. Lin, H. Tang, S. Yang, Z. Zhang, G. Xiao, and C. Gan, "QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving," *MLSys 2025*. [原文链接](https://doi.org/10.48550/arXiv.2405.04532)
8. Z. Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache," *ICML 2024*. [原文链接](https://doi.org/10.13140/RG.2.2.28167.37282)
9. C. Hooper et al., "KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-0040)
10. M. Kim et al., "Oaken: Fast and Efficient LLM Serving with Online-Offline Hybrid KV Cache Quantization," *ISCA 2025*. [原文链接](https://doi.org/10.1145/3695053.3731019)
11. NVIDIA, F. Abecassis, A. Agrusa, D. Ahn, J. Alben, and S. Alborghetti, "Pretraining Large Language Models with NVFP4," *arXiv:2509.25149, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2509.25149)
12. S. Ma, H. Wang, S. Huang, X. Zhang, Y. Hu, and T. Song, "BitNet b1.58 2B4T Technical Report," *arXiv:2504.12285, 2025*. [原文链接](https://doi.org/10.48550/arXiv.2504.12285)
13. Z. Liu et al., "ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-3055)

### 对应 PPT 第 13 页（[跳转到交互演示第 13 页](/slides/llm-inference/#s13)）

1. E. Frantar and D. Alistarh, "SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot," *ICML 2023*. [原文链接](https://doi.org/10.48550/arXiv.2301.00774)
2. M. Sun, Z. Liu, A. Bair, and J. Z. Kolter, "A Simple and Effective Pruning Approach for Large Language Models," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2306.11695)
3. S. Ashkboos, M. L. Croci, M. G. do Nascimento, T. Hoefler, and J. Hensman, "Slicegpt: Compress large language models by deleting rows and columns," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2401.15024)
4. X. Men et al., "ShortGPT: Layers in Large Language Models are More Redundant Than You Expect," *ACL 2025 Findings*. [原文链接](https://doi.org/10.18653/v1/2025.findings-acl.1035)
5. H. Jiang, Y. Li, C. Zhang, Q. Wu, X. Luo, and S. Ahn, "MInference 1.0: Accelerating Pre-filling for Long-Context LLMs via Dynamic Sparse Attention," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-1663)
6. R. Xu, G. Xiao, H. Huang, J. Guo, and S. Han, "XAttention: Block Sparse Attention with Antidiagonal Scoring," *ICML 2025*. [原文链接](https://doi.org/10.48550/arXiv.2503.16428)
7. G. Xiao, Y. Tian, B. Chen, S. Han, and M. Lewis, "Efficient streaming language models with attention sinks," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2309.17453)
8. Z. Zhang et al., "H2o: Heavy-hitter oracle for efficient generative inference of large language models," *NeurIPS 2023*. [原文链接](https://doi.org/10.52202/075280-1506)
9. Y. Li, Y. Huang, B. Yang, B. Venkitesh, A. Locatelli, and H. Ye, "SnapKV: LLM Knows What You are Looking for Before Generation," *NeurIPS 2024*. [原文链接](https://doi.org/10.52202/079017-0722)
10. J. Tang, Y. Zhao, K. Zhu, G. Xiao, B. Kasikci, and S. Han, "Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference," *ICML 2024*. [原文链接](https://doi.org/10.48550/arXiv.2406.10774)
11. G. Xiao, J. Tang, J. Zuo, J. Guo, S. Yang, and H. Tang, "DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2410.10819)
12. J. Tian et al., "SkipKV: Selective Skipping of KV Generation and Storage for Efficient Inference with Large Reasoning Models," *MLSys 2026*. [原文链接](https://proceedings.mlsys.org/paper_files/paper/2026/hash/45c1f6a8cbf2da59ebf2c802b4f742cd-Abstract-Conference.html)

### 对应 PPT 第 14 页（[跳转到交互演示第 14 页](/slides/llm-inference/#s14)）

1. X. Wang, Y. Zheng, Z. Wan, and M. Zhang, "SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2403.07378)
2. C.-C. Chang, W.-C. Lin, C.-Y. Lin, C.-Y. Chen, Y.-F. Hu, and P.-S. Wang, "Palu: Compressing KV-Cache with Low-Rank Projection," *ICLR 2025*. [原文链接](https://doi.org/10.48550/arXiv.2407.21118)
3. A. Bercovich et al., "Puzzle: Distillation-Based NAS for Inference-Optimized LLMs," *ICML 2025*. [原文链接](https://doi.org/10.48550/arXiv.2411.19146)
4. Y. Gu et al., "Jet-Nemotron: Efficient Language Model with Post Neural Architecture Search," *NeurIPS 2025*. [原文链接](https://doi.org/10.52202/085713-1572)
5. DeepSeek-AI, D. Guo, D. Yang, H. Zhang, J. Song, and P. Wang, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning," *Nature, 2025*. [原文链接](https://doi.org/10.1038/s41586-025-09422-z)
6. R. Agarwal, N. Vieillard, P. Stanczyk, S. Ramos, M. Geist, and O. Bachem, "GKD: Generalized Knowledge Distillation for Auto-regressive Sequence Models," *ICLR 2024*. [原文链接](https://doi.org/10.48550/arXiv.2306.13649)
7. S. T. Sreenivas, S. Muralidharan, R. Joshi, M. Chochowski, A. S. Mahabaleshwarkar, and G. Shen, "LLM Pruning and Distillation in Practice: The Minitron Approach," *NeurIPS 2024*. [原文链接](https://doi.org/10.48550/arXiv.2408.11796)
8. S. Zhao, Z. Xie, M. Liu, J. Huang, G. Pang, and F. Chen, "Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models," *ICML 2026*. [原文链接](https://doi.org/10.48550/arXiv.2601.18734)
9. J. Xin, R. Tang, J. Lee, Y. Yu, and J. Lin, "DeeBERT: Dynamic Early Exiting for Accelerating BERT Inference," *ACL 2020*. [原文链接](https://doi.org/10.18653/v1/2020.acl-main.204)
10. T. Schuster et al., "Confident adaptive language modeling," *NeurIPS 2022*. [原文链接](https://doi.org/10.52202/068431-1269)
11. M. Elhoushi, A. Shrivastava, D. Liskovich, B. Hosmer, B. Wasti, and L. Lai, "LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding," *ACL 2024*. [原文链接](https://doi.org/10.18653/v1/2024.acl-long.681)
12. D. Raposo, S. Ritter, B. Richards, T. Lillicrap, P. C. Humphreys, and A. Santoro, "Mixture-of-Depths: Dynamically allocating compute in transformer-based language models," *arXiv:2404.02258, 2024*. [原文链接](https://doi.org/10.48550/arXiv.2404.02258)
13. A. Heakl, M. Gubri, S. Khan, S. Yun, and S. J. Oh, "Dr.LLM: Dynamic Layer Routing in LLMs," *ICLR 2026*. [原文链接](https://doi.org/10.48550/arXiv.2510.12773)

---

> **系列导航**：[← 上一章：数据级序列控制](/posts/llm-inference-ch01-data-level/) ｜ [打开交互演示对应章节（P08–P14）](/slides/llm-inference/#s8) ｜ [配套先修路线（Stage 02 · Transformer 与压缩）](/posts/llm-inference-learning-roadmap/#stage-02) ｜ [下一章：单机引擎与内核 →](/posts/llm-inference-ch03a-inference-engine/)
