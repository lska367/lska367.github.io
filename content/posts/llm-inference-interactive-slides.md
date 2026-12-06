---
title: "高效大模型推理：从物理瓶颈到全栈协同（交互式网页演示文稿）"
date: 2026-12-05
description: "26 页全栈交互式学术网页演示：用实时机制动画、5 组物理参数滑块、LaTeX 核心公式、零基础前置补齐路线与底部可核验文献，串起从 Roofline 到存算一体 PIM 的完整演进链。"
tags: ["LLM推理", "KV Cache", "系统优化", "交互演示", "学习路线"]
---

这是一份面向研究梳理与初学者入门的 **26 页全栈交互式网页演示文稿**，以一条自洽的因果逻辑链贯通大模型高效推理的五个层级：物理 Roofline 约束 → 数据级优化 → 模型级重构 → 单机推理引擎与分布式服务 → 硬件存算一体协同。

## 直接访问 Web 入口

- **全屏交互式演示文稿**：[打开高效大模型推理交互演示 ↗](/slides/llm-inference/)
- **配套英文先修路线与知识全景**：[LLM 高效推理知识全景与英文先修学习路线 ↗](/posts/llm-inference-learning-roadmap/)
- **静态目录与深链 JSON 接口**：[`/slides/llm-inference/slides.json`](/slides/llm-inference/slides.json)
- **支持单页直达 URL**：在链接后附加 `#s<页码>` 或 `?slide=<页码>` 即可直接定位到任意一页（例如 [直达第 18 页投机解码互动树](/slides/llm-inference/#s18)）。

## 章节直达导航与分章精读

| 章节 | 核心优化变量 | 重点交互动画与参数实验 | 演示直达 | 分章详尽解读 |
| :--- | :--- | :--- | :--- | :--- |
| **00 · 物理瓶颈与全景** | 算术强度拐点 `I* = Peak / BW` | Roofline 实时仿真（批大小 `B` / 上下文 `L` 双滑块） | [第 02 页](/slides/llm-inference/#s2) · [第 03 页](/slides/llm-inference/#s3) | [精读（一）：Roofline 与因果链](/posts/llm-inference-ch00-roofline-physics/) |
| **01 · 数据级优化** | 有效序列长度 `L` | 信息熵剪枝倍率滑块、结构化检索与思考预算帕累托滑块 | [第 04 页章节](/slides/llm-inference/#s4) · [第 05 页](/slides/llm-inference/#s5) · [第 07 页](/slides/llm-inference/#s7) | [精读（二）：数据级序列控制](/posts/llm-inference-ch01-data-level/) |
| **02 · 模型级重构** | 激活参数 `P_act`、`M_kv`、位宽 `b` | MoE 粒子路由、MLA 矩阵吸收、SSM 流式步进、量化旋转滑块、2:4 扫描 | [第 08 页章节](/slides/llm-inference/#s8) · [第 10 页](/slides/llm-inference/#s10) · [第 12 页](/slides/llm-inference/#s12) | [精读（三）：模型架构与压缩](/posts/llm-inference-ch02-model-level/) |
| **3.1 · 单机推理引擎** | 片上效率 `η_SRAM`、步产 `τ` | FlashAttention SRAM 分块、寄存器反量化、投机解码 `k/α` 双滑块校验树 | [第 15 页章节](/slides/llm-inference/#s15) · [第 16 页](/slides/llm-inference/#s16) · [第 18 页](/slides/llm-inference/#s18) | [精读（四）：单机推理引擎](/posts/llm-inference-ch03a-inference-engine/) |
| **3.2 & 3.3 · 服务与硬件** | 集群 Goodput、近存带宽 `BW_PIM` | 分页显存点亮、调度甘特图游标、PD 双路径 RDMA、HBM-PIM 与全栈协同 | [第 20 页章节](/slides/llm-inference/#s20) · [第 22 页](/slides/llm-inference/#s22) · [第 26 页](/slides/llm-inference/#s26) | [精读（五）：分布式服务与硬件](/posts/llm-inference-ch03b-serving-and-hardware/) |

## PPT 分章深度解读系列

针对整套 26 页演示文稿的公式推导、数值算例、机制对比与方法边界，已拆分为五篇独立精读长文并配独立 SVG 架构流程图：

1. [LLM 高效推理精读（一）：物理瓶颈、Roofline 模型与全栈因果链（P01–P03）](/posts/llm-inference-ch00-roofline-physics/)
2. [LLM 高效推理精读（二）：数据级优化——输入压缩、结构检索与可控思考预算（P04–P07）](/posts/llm-inference-ch01-data-level/)
3. [LLM 高效推理精读（三）：模型级重构与压缩——MoE、MLA、SSM、量化与稀疏（P08–P14）](/posts/llm-inference-ch02-model-level/)
4. [LLM 高效推理精读（四）：单机推理引擎——FlashAttention、融合核、投机解码与异构卸载（P15–P19）](/posts/llm-inference-ch03a-inference-engine/)
5. [LLM 高效推理精读（五）：分布式推理服务、硬件协同与全栈正交闭环（P20–P26）](/posts/llm-inference-ch03b-serving-and-hardware/)

## 使用快捷键与初学者导读

- **翻页与总览**：键盘 `← / →` 或 `Space` 翻页；按 `G` 打开 26 页总览目录；右侧瓷砖条可直接跳转。
- **全屏演示模式**：按 `F` 或点击底部控制栏 `全屏 (F)` 进入/退出全屏演示模式，静置后底部控制栏与右侧导航条自动淡出，移动鼠标即可唤醒（按 `F` 或 `Esc` 退出）。
- **动画控制**：按 `P` 或点击舞台右上角 `⏸ 动态 / ▶ 动态` 随时暂停或继续内容动画；点击 `▶ 演进` 切换机制对比状态。
- **零基础导读与补齐路线**：每页右上角与方法卡底部均配有 `零基础导读 / 先修补齐` 与 `英文课程 ↗` 按钮，可直接跳转到 [博客英文学习路线对应阶段](/posts/llm-inference-learning-roadmap/#knowledge-panorama)；按 `L`（或点击底部 `补齐路线`）可展开 4 阶段总览卡片。
- **可核验参考文献**：点击每页底部任意参考文献标签，可查看论文作者、顶会年份、原文链接并一键复制标准 IEEE 引用格式。
