---
title: "高效大模型推理：从物理瓶颈到全栈协同（32 页交互式网页演示）"
date: 2026-12-12T08:00:00+08:00
description: "32 页六章全栈交互式学术网页演示（2026 前沿版）：含 26 组实时机理动画、7 组物理/系统定量仿真器、KaTeX 核心方程、英文先修路线联动与精选论文清单，完整贯通 Roofline、LRM、NSA、NVFP4、Wide-EP、分布式 KV 池与硬件协同。"
tags: ["LLM推理", "KV Cache", "NVFP4", "Wide-EP", "交互演示"]
math: false
---

这是一份面向研究梳理与系统工程入门的 **32 页六章全栈交互式网页演示文稿（2026 前沿版）**，以一条严密的因果演进逻辑贯通大模型高效推理的六个层级：物理 Roofline 与推理经济学（CH 00）→ 数据级与测试时计算（CH 01）→ 模型级架构革新与微缩放 FP4（CH 02）→ 单机内核与并行解码（CH 03）→ 分布式服务、Wide-EP 与全局 KV 池（CH 04）→ 硅片硬件协同与全栈正交综合（CH 05）。

## 核心入口与配套生态

- **全屏交互式演示文稿（32 页）**：[打开高效大模型推理交互演示 ↗](/slides/llm-inference/)
- **英文先修学习路线与知识全景**：[4 阶段英文公开课路线与 65 个已核验资源 ↗](/posts/llm-inference-learning-roadmap/)
- **精选论文清单与 2022–2026 技术演进**：[按六层全栈组织的 T1/T2 论文与一线工程报告清单 ↗](/posts/llm-inference-paper-list/)
- **静态目录与深链 JSON 接口**：[`/slides/llm-inference/slides.json`](/slides/llm-inference/slides.json)
- **任意单页深链直达**：在演示链接后附加 `#s<页码>` 或 `?slide=<页码>` 即可精确定位（例如 [直达第 26 页 Wide-EP 通信重叠仿真](/slides/llm-inference/#s26) 或 [第 27 页 KV 池盈亏点仿真](/slides/llm-inference/#s27)）。

## 7 组实时定量物理 / 系统仿真器

演示文稿内置 **7 组可实时拖拽与切换硬件/架构预设的定量仿真控制台**，所有计算模型与分章精读中的手工算例保持严格一致：

| 仿真器 | 页码直达 | 可调参数与预设 | 核心物理 / 系统洞见 |
| :--- | :--- | :--- | :--- |
| **#1 Hopper vs Blackwell Roofline** | [P03](/slides/llm-inference/#s3) | `H100 FP16 / H100 FP8 / B200 NVFP4` + 批大小 `B` / 上下文 `L` | 直观观察硬件拐点右移 `3.8×`（`295 → 1125`）与 Decode 带宽利用率变化 |
| **#2 自信息熵剪枝阈值** | [P06](/slides/llm-inference/#s6) | 压缩倍率 `r`（`1.5× – 8.0×`） | 动态过滤低自信息词元，直观标示高倍率下的语义保真边界 |
| **#3 思考预算帕累托前沿** | [P08](/slides/llm-inference/#s8) | 思考预算 `B_tok`（`200 – 4000 tok`） | 体验 `Pass@1` 收益递减拐点与进入过度思考区的延迟代价 |
| **#4 正交旋转与 FP4 字节账本** | [P14](/slides/llm-inference/#s14) | 旋转平滑度 `θ` + `FP16 / FP8 / MXFP4 / NVFP4` 预设 | 观察异常通道摊平并实时核对 70B / 671B 权重显存占用 |
| **#5 投机解码草稿树与加速比** | [P20](/slides/llm-inference/#s20) | 草稿深度 `k` + 接受率 `α` | 实时计算期望单步产出 `E[τ]`、净壁钟加速比 `S` 及树形并行校验过程 |
| **#6 Wide-EP MoE 与 DeepEP 重叠** | [P26](/slides/llm-inference/#s26) | 专家并行度 `EP`（`8 – 256`）+ 热点倾斜 `σ`（`1.0× – 3.0×`） | 量化单卡权重读降幅 vs 跨机 RDMA All-to-All 抬升及 EPLB 削峰作用 |
| **#7 分布式 KV 池传输 vs 重算** | [P27](/slides/llm-inference/#s27) | `GQA-70B / MLA-671B` + 前缀 `L_pre` / 池带宽 `BW_pool` | 动态求解远程拉取 KV 与本地重算 Prefill 的盈亏临界前缀长度 `L*` |

## 六章架构总览与分章深度精读

每章均配套独立深度长文（含公式推导、手工可复核数值算例、方法边界分析、可核验参考文献）与极简矢量 SVG 流程图：

| 章节 | 页码范围 | 核心优化变量与关键技术 | 演示直达 | 分章深度精读 | 精选论文分区 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **CH 00 · 物理边界与推理经济** | `P01–P04` | `I* = Peak / BW` · Hopper/Blackwell 拐点 · LRM & Agent 经济学 | [P02](/slides/llm-inference/#s2) · [P03](/slides/llm-inference/#s3) · [P04](/slides/llm-inference/#s4) | [CH 00 精读](/posts/llm-inference-ch00-roofline-physics/) | [CH 00 论文](/posts/llm-inference-paper-list/#ch00) |
| **CH 01 · 数据级与测试时计算** | `P05–P08` | `L_in / L_hist / L_out` · 自信息剪枝 · GraphRAG/A-MEM · 预算与 XGrammar | [P05](/slides/llm-inference/#s5) · [P06](/slides/llm-inference/#s6) · [P08](/slides/llm-inference/#s8) | [CH 01 精读](/posts/llm-inference-ch01-data-level/) | [CH 01 论文](/posts/llm-inference-paper-list/#ch01) |
| **CH 02 · 模型架构与微缩放压缩** | `P09–P16` | `P_act, M_kv, b` · MoE · MLA · NSA/MoBA · DeltaNet · NVFP4 · 2:4 · SVD/OPD | [P09](/slides/llm-inference/#s9) · [P11](/slides/llm-inference/#s11) · [P14](/slides/llm-inference/#s14) | [CH 02 精读](/posts/llm-inference-ch02-model-level/) | [CH 02 论文](/posts/llm-inference-paper-list/#ch02) |
| **CH 03 · 单机引擎与并行解码** | `P17–P21` | `η_SRAM, τ` · FA-3/4 & FlashMLA · DeepGEMM/TileLang · EAGLE-3/MTP/dLLM · 卸载 | [P17](/slides/llm-inference/#s17) · [P18](/slides/llm-inference/#s18) · [P20](/slides/llm-inference/#s20) | [CH 03 精读](/posts/llm-inference-ch03-engine-kernels/) | [CH 03 论文](/posts/llm-inference-paper-list/#ch03) |
| **CH 04 · 分布式服务与 KV 池** | `P22–P28` | `Goodput, L*` · Paged/Radix · NanoFlow · PD/AF · Wide-EP · Mooncake · 六大框架 | [P22](/slides/llm-inference/#s22) · [P26](/slides/llm-inference/#s26) · [P28](/slides/llm-inference/#s28) | [CH 04 精读](/posts/llm-inference-ch04-distributed-serving/) | [CH 04 论文](/posts/llm-inference-paper-list/#ch04) |
| **CH 05 · 硅片硬件与正交综合** | `P29–P32` | `BW_NVL72, BW_PIM` · 算力-带宽剪刀差 · NVL72 · HBM-PIM · 顺序增量连乘 | [P29](/slides/llm-inference/#s29) · [P30](/slides/llm-inference/#s30) · [P32](/slides/llm-inference/#s32) | [CH 05 精读](/posts/llm-inference-ch05-hardware-synergy/) | [CH 05 论文](/posts/llm-inference-paper-list/#ch05) |

## 演示快捷键与交互指南

- **翻页与 32 页目录总览**：键盘 `← / →` 或 `Space` 翻页；按 `G` 打开 32 页六章总览目录；右侧 32 砖矿物导航轨可直接跳转。
- **全屏沉浸演示**：按 `F` 或点击底部控制栏 `全屏 (F)` 进入全屏演示模式，静置后控制栏自动淡出，移动鼠标即可唤醒（按 `F` 或 `Esc` 退出）。
- **动态机理控制**：按 `P` 或点击舞台右上角暂停/继续 SVG 机理时钟；点击标签页与步进按钮切换不同算法与架构对比态。
- **零基础类比导读与补齐路线**：每页均配备 `类比详解` 与 `英文课程 ↗` 按钮，直达 [英文先修学习路线对应阶段](/posts/llm-inference-learning-roadmap/#knowledge-panorama)；按 `L` 可在页内展开 4 阶段路线总览。
- **可核验参考文献详情**：点击每页底部任意引用芯片，可查阅论文作者、顶会出处、原文直达链接并一键复制标准 IEEE 引用格式；完整分类脉络请查阅 [精选论文清单](/posts/llm-inference-paper-list/)。
