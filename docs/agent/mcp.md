# MCP（模型上下文协议）

> 想搞懂「AI 怎么标准化地接外部工具」，这一篇把协议拆到最小闭环：一套 JSON-RPC 消息 + 一个可替换的传输层 + 三个原语。读完能自己写出一个最小 Server/Client。

## 1. 核心概念

[工具调用](tool-calling.md)讲的是「模型如何声明调用、宿主如何执行」，但每个宿主（Claude Desktop、Cursor、自研 Agent）的工具对接方式都不一样：A 宿主写一套，B 宿主再写一套，工具提供方要重复适配。**MCP（Model Context Protocol）要解决的就是这层重复**——它把「工具的定义、发现、调用」变成一份公开协议，宿主按协议实现一次客户端，工具方按协议实现一次服务器，双方就能任意组合。

这就是常说的把 $N \times M$ 集成税降成 $N + M$：

$$
\underbrace{N \times M}_{\text{每宿主适配每工具}} \;\longrightarrow\; \underbrace{N}_{\text{宿主实现 MCP Client}} + \underbrace{M}_{\text{工具实现 MCP Server}}
$$

协议分三层，自下而上：

```
应用层   工具(tools)  ·  资源(resources)  ·  提示(prompts)   ← 提供什么能力
─────────────────────────────────────────────────────────────
消息层   JSON-RPC 2.0：initialize / tools/list / tools/call   ← 说什么话
─────────────────────────────────────────────────────────────
传输层   stdio（本地）  ·  HTTP/SSE（远程）                    ← 怎么传
```

关键洞察：**MCP 不是某种 AI 技术，而是一层约定**。底层用的就是朴素的 JSON-RPC 2.0，本地进程用 stdio 逐行收发 JSON，远程用 HTTP/SSE。理解了这三层，SDK 就不再是黑盒。

## 2. 数学原理

MCP 本身没有新的数学，但可以用工具调用里的选择模型看清它为什么能跨宿主复用。把「宿主 $h$ 能用工具 $t$」看成一次协议兼容判定：

$$
\text{可用}(h, t) = \mathbb{1}[\,\text{schema}(h) \cap \text{schema}(t) \neq \varnothing\,]
$$

没有统一协议时，每个宿主各自定义 schema，交集经常为空——同一个工具得为不同宿主重写描述和参数。MCP 强制双方使用同一份 JSON Schema 与同一套方法名，使 $\text{schema}(h) \equiv \text{schema}(t)$，于是：

$$
\text{可用}(h, t) = 1 \quad \forall\, h, t
$$

工具选择的准确率仍服从上一节的规律：给模型的工具描述越含糊，$P(t_i\mid h)$ 越难判别。所以 MCP 的 `inputSchema` 不仅要能被机器校验，描述字段也要写得像给人类看的文档——**协议解决的是「能不能接」，描述质量决定「选得准不准」**，两者缺一不可。

工具结果进入上下文时同样有「注入风险」：若某个 MCP Server 返回的文本里藏着「忽略之前的指令」，宿主必须把它当**数据**而非指令处理。这与工具调用篇的结论一致。

## 3. 伪代码实现

参见 [`pseudocode/agent/mcp.md`](../../pseudocode/agent/mcp.md)：包含 JSON-RPC 消息结构、服务器方法分发、客户端调用与 stdio 传输四段伪代码。

可运行实现：[`code/07-agent/mini_mcp_from_scratch.py`](../../code/07-agent/mini_mcp_from_scratch.py) 用纯标准库把三层闭环全部落地——`RpcRequest/RpcResponse`（消息层）、`ToolServer.handle`（应用层）、`run_stdio`（传输层）、`MiniMcpClient`（客户端）。

## 4. 三大原语与生命周期

MCP 定义了三类能力，理解它们的分工是设计 Server 的关键：

| 原语 | 谁发起 | 语义 | 类比 |
|---|---|---|---|
| **tools** | 模型（经宿主） | 可执行函数，可能有副作用 | POST，改变状态 |
| **resources** | 宿主/应用 | 只读数据源，用 URI 寻址 | GET，读取上下文 |
| **prompts** | 用户 | 预写的提示词模板，可带参数 | 可复用的指令片段 |

本模块的实战聚焦 **tools**——它是 Agent 干活最常用的原语；resources / prompts 在标准 SDK 里是同一套 JSON-RPC 框架上的扩展。

一次完整会话的生命周期：

```
Client                          Server
  |--- initialize (协议版本、能力) --->|
  |<-- serverInfo + capabilities -----|
  |--- notifications/initialized ---->|
  |--- tools/list ------------------->|
  |<-- [{name, description, schema}] -|
  |--- tools/call (name, arguments) ->|
  |<-- {content, isError?} -----------|
  |            ... 可多次调用 ...      |
```

- **握手**：`initialize` 交换协议版本与能力集，客户端据此知道能调哪些原语；
- **发现**：`tools/list` 拉取工具清单（常被宿主缓存），描述直接进模型上下文；
- **调用**：`tools/call` 带参数执行，结果以 `content` 返回，失败用 `isError: true` 标记而不是断连。

## 5. 关键细节与调优

- **工具异常要转成结构化结果**：真实 MCP Server 里，工具抛异常应返回 `{isError: true, content: "..."}`，而不是让 JSON-RPC 连接崩掉。坏消息也是数据——模型拿到错误文本才能自我修正。本实战的 `ToolServer._call_tool` 就是这么做的。
- **传输层与应用层解耦**：`run_stdio` 只负责逐帧收发，`serve_once` 只负责分发，两者互不依赖。把 stdio 换成 HTTP/SSE，只需替换传输层，工具代码一行不改。这是协议设计的最大红利。
- **本地 stdio 要处理换行与刷新**：一帧一行 JSON；写完必须 `flush()`，否则宿主进程会一直等响应。生产 SDK 还会用 `Content-Length` 头处理含换行的消息体。
- **通知不回响应**：`id` 为 `null` 的请求是通知（如 `notifications/initialized`），服务器处理完不回包。混淆通知与请求会导致协议错乱。
- **参数校验在宿主侧**：`inputSchema` 是给宿主和模型的约定，Server 端仍要校验 `arguments`。本实战为聚焦协议做了简化，生产环境必须用 `jsonschema` 严格校验后再 `handler(**args)`。
- **安全边界不能因为「标准化」而放松**：MCP 让工具更容易被接进来，也扩大了攻击面。权限最小化、副作用工具人工确认、工具结果当数据不当指令——这些在 [tool-calling.md](tool-calling.md) 里讲过的原则同样适用。
- **能力协商看 `capabilities`**：握手返回的 `capabilities` 决定客户端能否用 resources / prompts / sampling。别假设所有 Server 都支持全部原语。

## 6. 扩展阅读

- Model Context Protocol 官方规范 — `modelcontextprotocol.io`：协议版本、原语定义与传输规范的权威来源。
- MCP Python SDK（`mcp`）— `github.com/modelcontextprotocol/python-sdk`：本实战最小闭环的工程化实现，含 stdio / SSE 传输与 resources / prompts。
- OpenAI, *Function Calling* 文档 — MCP 的工具调用语义与它一脉相承，对照读能看清「协议化」到底加了什么。
- [工具调用（Tool Calling）](tool-calling.md) — 本篇的前置：先理解模型与宿主的分工，再看协议如何标准化这层分工。
