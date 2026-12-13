---
title: "多租户大模型推理 KV 缓存管理优化：研究调研与立项汇报（15 页交互式演示）"
date: 2026-12-13T08:00:00+08:00
description: "15 页四幕交互式学术研究立项演示：涵盖 60 篇核验文献（50 篇顶会/期刊 + 10 篇显式标注的 arXiv 预印本）、15 个开源生产系统断层矩阵、20 个轨迹与仿真评测工具、带宽-重算交互物理仿真器，以及 D1–D4 四个可证伪候选研究方向。"
tags: ["LLM推理", "KV Cache", "多租户", "研究立项", "交互演示"]
series: ["多租户 KV 缓存管理优化研究立项"]
math: true
ShowToc: true
TocOpen: true
---

这是一份面向系统研究立项与领域快速切入的 **15 页四幕交互式学术网页演示文稿**，聚焦共享 GPU 集群环境下的**多租户大语言模型（LLM）推理 KV 缓存管理优化**。全篇以可核验的 **60 篇核心文献**（50 篇同行评审顶会/期刊发表论文 + 10 篇显式标注的 `arXiv preprint`）、**15 个开源生产系统**与 **20 个公开轨迹/仿真器/压测工具**为证据底座，沿“问题边界与形式化建模 $\to$ 四支柱文献全景 $\to$ 生产系统断层与评测协议 $\to$ D1–D4 立项提案与 12 周执行计划”四幕逻辑展开。

## 核心入口与配套专栏 {#core-entries}

- **全屏交互式演示文稿（15 页）**：[打开多租户 KV 缓存研究立项交互演示 ↗](/slides/multi-tenant-kvcache/)
- **4 周英文先修与 60 篇文献精读路线**：[多租户 KV 缓存 4 周学习与代码/轨迹实操路线 ↗](/posts/multi-tenant-kvcache-learning-roadmap/)
- **60 篇文献系统综述与 D1–D4 立项提案**：[完整文献综述、R1–R6 研究空白矩阵与 12 周执行方案 ↗](/posts/multi-tenant-kvcache-survey/)
- **静态目录与深链 JSON 接口**：[`/slides/multi-tenant-kvcache/slides.json`](/slides/multi-tenant-kvcache/slides.json)
- **任意单页深链直达**：在演示链接后附加 `#s<页码>` 或 `?slide=<页码>` 即可精确定位，例如 [直达第 04 页带宽-重算交互仿真器](/slides/multi-tenant-kvcache/#s4)、[第 10 页 15 系统能力断层矩阵](/slides/multi-tenant-kvcache/#s10) 或 [第 12 页 D1–D4 决策矩阵](/slides/multi-tenant-kvcache/#s12)。

![多租户 KV 缓存系统架构与四大资源争用边界](/img/mt-kvcache-architecture.svg)

---

## 内置交互式物理边界仿真器（P04） {#physics-simulator}

第 04 页内置可实时切换模型架构预设（`Llama-3-8B`、`Llama-3-70B TP4`、`Llama-2-13B MHA`、`GQA-MoE 235B/A22B`）并拖拽上下文长度 $T$ 与并发争用租户数 $C$ 的定量物理仿真器（[直达 P04 交互仿真](/slides/multi-tenant-kvcache/#s4)）。核心盈亏平衡条件刻画了从存储层级 $m$ 加载已缓存 KV 何时严格快于在 GPU 上重新执行 Prefill：

$$
S_{\text{KV}} = 2 L \cdot n_{\text{kv}} \cdot d_h \cdot b_{\text{elem}}, \qquad B_{\min}(T) = \frac{S_{\text{KV}} \cdot F_{\text{eff}}}{2 N_{\text{active}} + 2 L d_{\text{model}} T}, \qquad B_{\text{agg}}(T, C) = C \cdot B_{\min}(T)
$$

当多租户并发争用因子 $C$ 攀升（叠加细粒度分页小块随机读）或采用稀疏 MoE 架构缩短 $t_{\text{recomp}}(T)$ 时，单流实得带宽 $B_{\text{eff},m} / C$ 可能跌破 $B_{\min}(T)$，导致盲目分层卸载反转为尾延迟负优化。

---

## 四幕架构与全部 15 页深链目录 {#slide-directory}

| 页码 | 所属幕次 | 交互演示直达 | 核心内容提要 | 配套综述与学习路线 |
| :---: | :--- | :--- | :--- | :--- |
| **P01** | 问题空间、形式化建模与物理边界 | [封面：多租户 KV 缓存管理优化立项汇报](/slides/multi-tenant-kvcache/#s1) | 60 篇核验文献 · 15 系统 · 20 轨迹 · D1–D4 提案 | [知识全景](/posts/multi-tenant-kvcache-learning-roadmap/#knowledge-panorama) |
| **P02** | 问题空间、形式化建模与物理边界 | [问题背景与架构争用边界](/slides/multi-tenant-kvcache/#s2) | 四大本质差异 + 全栈三平面架构图 | [Stage 01 先修](/posts/multi-tenant-kvcache-learning-roadmap/#stage-01) · [问题定义](/posts/multi-tenant-kvcache-survey/#problem-and-formulation) |
| **P03** | 问题空间、形式化建模与物理边界 | [形式化多目标优化模型](/slides/multi-tenant-kvcache/#s3) | 租户契约、四级存储约束与三目标帕累托前沿 | [形式化建模](/posts/multi-tenant-kvcache-survey/#problem-and-formulation) |
| **P04** | 问题空间、形式化建模与物理边界 | [带宽 vs 重算物理边界与交互仿真](/slides/multi-tenant-kvcache/#s4) | 4 类核验模型预设 + 上下文 T 与并发 C 实时仿真 | [带宽-重算定量分析](/posts/multi-tenant-kvcache-survey/#five-tensions) |
| **P05** | 60 篇核验文献全景与四大支柱深度综述 | [文献全景与四支柱分类谱系](/slides/multi-tenant-kvcache/#s5) | 60 篇年份/支柱分布 + 研究分类与权衡全景图 | [四支柱分类体系](/posts/multi-tenant-kvcache-survey/#four-pillar-taxonomy) |
| **P06** | 60 篇核验文献全景与四大支柱深度综述 | [支柱一：公平调度、SLO 隔离与前缀路由](/slides/multi-tenant-kvcache/#s6) | VTC → FairCache → FairInference → QoServe / LMetric | [Stage 02 核心](/posts/multi-tenant-kvcache-learning-roadmap/#stage-02) · [支柱一](/posts/multi-tenant-kvcache-survey/#pillar-1) |
| **P07** | 60 篇核验文献全景与四大支柱深度综述 | [支柱二：分级卸载、分布式 KV 池与热迁移](/slides/multi-tenant-kvcache/#s7) | Strata / DirectKV / Beluga / Mooncake / DualPath / SYMPHONY | [Stage 03 进阶](/posts/multi-tenant-kvcache-learning-roadmap/#stage-03) · [支柱二](/posts/multi-tenant-kvcache-survey/#pillar-2) |
| **P08** | 60 篇核验文献全景与四大支柱深度综述 | [支柱三：前缀共享与侧信道安全光谱](/slides/multi-tenant-kvcache/#s8) | PROMPTPEEK / HijackKV / KV-Cloak / CacheSolidarity / SafeKV | [Stage 04 安全专题](/posts/multi-tenant-kvcache-learning-roadmap/#stage-04) · [支柱三](/posts/multi-tenant-kvcache-survey/#pillar-3) |
| **P09** | 60 篇核验文献全景与四大支柱深度综述 | [支柱四：异构压缩与 Multi-LoRA 共管](/slides/multi-tenant-kvcache/#s9) | CAKE / HACK / EVICPRESS / KVServe / SLoRA / ELORA / Prism | [Stage 03 进阶](/posts/multi-tenant-kvcache-learning-roadmap/#stage-03) · [支柱四](/posts/multi-tenant-kvcache-survey/#pillar-4) |
| **P10** | 15 个生产开源系统断层与 20 个轨迹评测协议 | [15 个生产开源系统能力断层矩阵](/slides/multi-tenant-kvcache/#s10) | 引擎 / 中间件 / 控制平面在 R1–R6 的工程现状与空白 | [Stage 04 代码走读](/posts/multi-tenant-kvcache-learning-roadmap/#stage-04) · [断层矩阵](/posts/multi-tenant-kvcache-survey/#gap-matrix) |
| **P11** | 15 个生产开源系统断层与 20 个轨迹评测协议 | [公开轨迹、仿真器与多租户评测协议](/slides/multi-tenant-kvcache/#s11) | 20 个核验工具分类 + 组合负载 W1–W4 + 标准化指标公式 | [Stage 04 轨迹实操](/posts/multi-tenant-kvcache-learning-roadmap/#stage-04) · [评测协议](/posts/multi-tenant-kvcache-survey/#execution-plan) |
| **P12** | 研究空白、D1–D4 候选立项与 12 周执行路线 | [研究空白与 D1–D4 候选决策矩阵](/slides/multi-tenant-kvcache/#s12) | 四处横切空白 → 硬件、技术栈、风险与周期综合对照 | [研究空白与决策矩阵](/posts/multi-tenant-kvcache-survey/#candidate-directions) |
| **P13** | 研究空白、D1–D4 候选立项与 12 周执行路线 | [候选方向深度立项：D1 与 D2](/slides/multi-tenant-kvcache/#s13) | 路由-分级配额协同控制 · 侧信道有界安全前缀共享 | [D1 立项卡](/posts/multi-tenant-kvcache-survey/#d1) · [D2 立项卡](/posts/multi-tenant-kvcache-survey/#d2) |
| **P14** | 研究空白、D1–D4 候选立项与 12 周执行路线 | [候选方向深度立项：D3 与 D4](/slides/multi-tenant-kvcache/#s14) | SLO 与敏感度异构压缩 · PD 分离池化双平面争用隔离 | [D3 立项卡](/posts/multi-tenant-kvcache-survey/#d3) · [D4 立项卡](/posts/multi-tenant-kvcache-survey/#d4) |
| **P15** | 研究空白、D1–D4 候选立项与 12 周执行路线 | [12 周执行路线与 4 周切入计划](/slides/multi-tenant-kvcache/#s15) | W1–W12 四阶段交付 + 首月读论文/代码节奏 + E1–E4 证伪判据 | [12 周执行路线](/posts/multi-tenant-kvcache-survey/#execution-plan) · [4 周切入](/posts/multi-tenant-kvcache-learning-roadmap/#knowledge-panorama) |

---

## 四个候选研究方向（D1–D4）速览 {#directions-overview}

基于 60 篇核验学术文献与 15 个生产系统在 `R1–R6` 六大需求上的交叉空白矩阵，立项汇报收敛出四个差异化定位清晰、具备明确假设证伪判据（E1–E4）与边界权衡的候选方向：

| 方向编号 | 中英文课题名称 | 瞄准的核心断层 | 最低可行硬件门槛 | 演示与立项卡直达 |
| :---: | :--- | :--- | :--- | :--- |
| **D1** | **路由与分级配额协同控制**（Joint Routing & Tiered KV Quota Control） | L7 路由驱逐盲区 × 引擎内全局 LRU 扫描污染 × 卸载带宽反转三层开环 | 单机 4–8 卡 GPU + 大内存 + NVMe SSD | [P13 演示](/slides/multi-tenant-kvcache/#s13) · [D1 详述](/posts/multi-tenant-kvcache-survey/#d1) |
| **D2** | **侧信道有界的安全前缀共享**（Side-Channel-Bounded Prefix Sharing） | 无隔离共享（PROMPTPEEK / HijackKV）与全量 `cache_salt` 硬隔离之间的效率-安全僵局 | 单机 1–4 卡 GPU（硬件门槛最低） | [P13 演示](/slides/multi-tenant-kvcache/#s13) · [D2 详述](/posts/multi-tenant-kvcache-survey/#d2) |
| **D3** | **SLO 与敏感度感知的异构压缩**（Sensitivity- & SLO-Aware Compression） | 压缩算法面向全局均值效用，缺乏每租户硬精度底线 $\epsilon_u^{\text{acc}}$ 与公平显存信用分配 | 单机 1–4 卡 GPU + 语义精度基准 | [P14 演示](/slides/multi-tenant-kvcache/#s14) · [D3 详述](/posts/multi-tenant-kvcache-survey/#d3) |
| **D4** | **PD 分离池化下的争用隔离**（Contention-Isolated Disaggregated PD Pooling） | PD 分离池中活跃 `P→D` 交接流与背景 `Pool↔P/D` 存取流争抢 RDMA/存储网卡与池配额 | 多机 RDMA 集群（初期可辅以仿真） | [P14 演示](/slides/multi-tenant-kvcache/#s14) · [D4 详述](/posts/multi-tenant-kvcache-survey/#d4) |

![多租户 KV 缓存 12 周研究执行路线与 D1–D4 候选方向](/img/mt-kvcache-roadmap.svg)

---

## 交互演示操作与快捷键指南 {#controls-guide}

- **翻页与深链定位**：键盘 `← / →`、`PageUp / PageDown` 或 `Space` 翻页；右侧 15 砖导航轨支持一键跳转；URL 自动同步 `#s1`–`#s15` 便于分享单页定位。
- **全局目录与全屏演示**：按 `G` 打开 15 页四幕结构总览弹窗；按 `F` 切换全屏演示模式（`Esc` 退出全屏或关闭弹窗）。
- **可核验文献弹窗**：点击每页底部的引用芯片，可查阅论文作者、顶会出处或 `arXiv preprint` 标注、核心机制、边界权衡，并一键复制引用文本或直达原文链接。
- **架构图灯箱缩放**：点击演示文稿中的架构全景图、四支柱分类图或 12 周执行路线图，可在灯箱中无损缩放细节。
- **一键返回专栏**：点击底部控制栏左侧 `博客` 按钮即可随时返回本文及配套综述与学习路线。
