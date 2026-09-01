---
title: "把推特变成我的信息源：OpenCLI 远程编排模式踩坑记"
date: 2026-09-02
description: "Nitter、RSSHub、snscrape 全军覆没之后，我用 OpenCLI（浏览器桥接）打通了 X/Twitter 信息源：服务器 CLI → SSH 反向隧道 → 本地 Chrome。全程踩了五个坑，包括一场 1000+ 条连接的『自环转发风暴』。"
tags: ["OpenCLI", "Twitter", "SSH", "踩坑记录", "信息源"]
---

## 背景：我只是想要一个推特信息源

做 LLM 推理优化的研究，vLLM、SGLang 这些项目的一手动态（作者发言、论文讨论、新版本发布）基本都在推特上。我不想天天手动刷，希望有个**能在服务器上被脚本/agent 调用的信息源接口**。

于是开始调研。结论相当残酷：

| 方案 | 状态 |
|---|---|
| Nitter 公共实例 | 全线阵亡（nitter.net 直接 410；poast/privacydev/xcancel 连接失败） |
| RSSHub 公共实例 twitter 路由 | 全部不可用（rsshub.app 302 跳走、多数实例 503/403） |
| snscrape | 2023 年停更，Twitter API 改动后早已失效 |
| X 免费 API | 没有读取能力；学术 API（academic tier）已取消 |
| twikit（无 key 模拟客户端） | 还能用，但自己账号行为风险高，且低频 |

最后选中的是 [**OpenCLI**](https://github.com/jackwener/opencli)（28k+ stars）：它用浏览器扩展（Browser Bridge）桥接**本地已登录的 Chrome**，直接驱动 X 网页版的 GraphQL 接口——**零 API 费用，42 个 twitter 子命令**（search / trending / timeline / profile / download…）。

而我需要的是它的 **remote-orchestration（远程编排）模式**：服务器当"手"，本地 Chrome 当"眼睛"。

## 架构

```
服务器（跑 opencli CLI）
   │  SSH 反向隧道：ssh -N -R 19825:127.0.0.1:19825
   ▼
本地 Mac：OpenCLI daemon（监听 127.0.0.1:19825）
   │  Browser Bridge 扩展 v1.0.24
   ▼
Chrome（已登录 X 的浏览器会话）
```

服务器上的 `opencli` 连接本机 `127.0.0.1:19825`，SSH 反向隧道把这个端口"接"到 Mac 的 daemon 上，daemon 再驱动扩展去操作浏览器。全程不碰 X 的 API Key。

听起来很优雅。然后我就开始了长达两个小时的排障。

## 坑 1：服务器上裸跑 opencli，它偷偷占了隧道端口

**症状**：Mac 端 `opencli doctor` 三绿（daemon 正常、扩展已连），但服务器的请求就是过不去。

**真相**：opencli 的 CLI 有个"贴心"行为——发现连不上 daemon 时会**自动 spawn 一个本地 daemon**。我在服务器上随手跑过一次 `opencli doctor`，它就在服务器上起了个 daemon 占住 `127.0.0.1:19825`。之后 Mac 发起的 `-R 19825` 端口转发**绑定失败**（端口被占），ssh 默认还不报错（`ExitOnForwardFailure` 默认 no），看起来"连上了"，实际转发根本没建立。

**处理**：`opencli daemon stop` 释放端口，之后再重连隧道。

**纪律**：服务器上不裸跑 opencli；每次先 `ss -tln | grep 19825` 确认监听者是隧道而不是 node 进程。

## 坑 2（最有意思）：自环转发，一场连接风暴

**症状**：隧道"在"（`ss` 能看到 19825 监听），但任何请求都超时；`lsof -i :19825` 显示一个 ssh 进程挂着**上百个文件描述符**，全是 `localhost:4xxxx -> localhost:19825` 的 FIN_WAIT2 连接，最后数了数：**1000+ 条**。

**真相**：我把隧道命令**跑在了服务器的 ssh 会话里**（也就是：Mac → ssh 进服务器 → 在服务器的终端里又执行了 `ssh -N -R 19825:127.0.0.1:19825 lskam@192.168.1.38`）。于是：

```
curl 127.0.0.1:19825（服务器）
   → 服务器 sshd 监听 accept
   → 转发给服务器上那个 ssh 客户端进程
   → 它转发到 127.0.0.1:19825（还是服务器自己！）
   → sshd 再 accept → 再转发 …… ∞
```

一个**自我循环的转发环**。每次探测都触发一轮新的连接，越堆越多，最终上千条僵尸连接挂在那。kill 掉那个 ssh 进程，风暴立刻平息。

**诊断心得**：`lsof -i :19825` 立刻暴露了进程类型（是 `ssh` 客户端进程而非 `sshd` 服务端），再 `ps -fp <pid>` 看到命令和父进程（父进程是 pts/0 的 bash = 用户的交互 shell），实锤"在服务器终端里跑了 ssh -R 连自己"。

## 坑 3：多设备、多会话并存，双绑定 + accept 队列堆积

**症状**：`ss -tln` 里 19825 同时有 IPv4 和 IPv6 两个监听（`127.0.0.1` + `[::1]`），且 `LISTEN` 行的 **Recv-Q 列从 0 涨到 10、持续堆积**——正常监听该列永远是 0。

**真相**：同一时刻有三四条"隧道"会话并存（我本人的 Mac、另一台设备、加上之前的残留会话），各自的 `-R` 绑定互相打架：老的僵尸会话占着绑定，新会话绑定失败但 ssh 不退出；而"Recv-Q 堆积"＝老会话的 Mac 端 ssh 客户端已死、通道悬挂，sshd 全然不知，进来的连接全部堆在 accept 队列里空转。

**处理**：把所有 notty 隧道会话清掉（`ps -eo pid,cmd | grep "sshd: lskam@notty"` → kill），只保留一条干净的。

**新增知识点**：`ss -tln` 的 Recv-Q 列对 LISTEN 端口不是网络流量，是 **accept 队列里无人处理的连接数**——这是悬挂隧道的最快判据。

## 坑 4：ssh 静默吞掉 -R 参数

**症状**：用户重跑后，`sshd` 日志里**既没有** `remote port forwarding failed`，**也没有**新的 19825 监听。

**真相**：这条命令实际上**根本没带 -R**（或者被执行环境的 alias/config 吃掉了）。OpenSSH 对 RemoteForward 绑定失败默认只打一条 warning 然后继续跑，对端 sshd 也常静默拒绝，日志没有任何痕迹。

**处理**：加 `-v` 跑一次，日志立刻现形；或者干脆 curl 验证而不是靠"看着像连上了"。

## 坑 5：一路上剩下的零碎

- **`no ct0 cookie`（AUTH_REQUIRED）**：Chrome 里没登录 x.com。浏览器桥再强，也变不出登录态——去浏览器登录即可。
- **`Navigation rejected`**：瞬时失败，等 3 秒重试就过了。
- **403 Forbidden: missing X-OpenCLI header**：这不是失败！是 daemon 的安全校验——**返回 403 恰好证明链路通到了 daemon**，接着用 opencli 走就好了。

## 最终结果

```
opencli twitter search "vllm" --product top --limit 3
```

第一条真实推文：@ZhihuFrontier 的长文《LLM Inference Optimization Is Not Over》，GPU 算力十年涨 80× 而显存带宽只涨 17×、70B@128K 上下文 batch 32 需要 1.2TB KV cache——内容质量相当不错，信息源可用 ✅

## 沉淀成纪律（血泪换来的）

1. **服务器上不裸跑 opencli**——隧道断时会 spawn 本地 daemon 抢 19825 端口，隧道从此连不上。
2. **严禁在服务器 shell 里跑 `ssh -R ... 服务器自身 IP`**——自环转发，连接风暴，1000+ 僵尸连接。
3. **隧道只允许一条**——多设备/多窗口同开 = 绑定冲突 + 悬挂隧道（Recv-Q 堆积）。
4. 诊断三件套：`ss -tln`（看监听和 Recv-Q）、`lsof -i :19825`（看占用者）、`journalctl -u ssh`（看转发失败日志）。

完整操作手册（含 42 个命令速查和排障表）沉淀在我的服务器上，随时可复用。这套"浏览器桥 + 反向隧道"的思路，比任何第三方 API 都稳——**只要 Chrome 能登录，信息源就在**。