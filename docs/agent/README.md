# Agent 智能体

> 状态：✅ 已完成（ReAct / 工具调用 / MCP / 规划与反思 / 记忆 五篇 + 配套伪代码与零 Key 实战）

Agent 是「能自主调用工具、规划任务、反思迭代」的 LLM 应用形态。本模块从**最小可运行的 Agent 骨架**入手：先讲清循环协议与工具设计，再讲规划、反思、记忆这三种降低不确定性的手段，最后用纯标准库（零 API Key）把它们全部跑通。

## 文档索引

| 文档 | 核心内容 | 对应伪代码 / 实战 |
|---|---|---|
| [react.md](react.md) | Thought/Action/Observation 循环、POMDP 建模、步数上限与错误回填 | [伪代码](../../pseudocode/agent/react_loop.md) · [实战](../../code/07-agent/mini_agent_from_scratch.py) |
| [tool-calling.md](tool-calling.md) | 结构化调用协议、schema 约束解码、工具设计原则与安全边界 | [伪代码](../../pseudocode/agent/tool_calling.md) · [实战](../../code/07-agent/mini_agent_from_scratch.py) |
| [mcp.md](mcp.md) | 三层架构、JSON-RPC 消息、三大原语、握手/发现/调用生命周期、与 Function Calling 的关系 | [伪代码](../../pseudocode/agent/mcp.md) · [实战](../../code/07-agent/mini_mcp_from_scratch.py) |
| [planning-and-reflection.md](planning-and-reflection.md) | Plan-and-Execute、replan、Reflection 迭代与收益饱和点 | [伪代码](../../pseudocode/agent/planning.md) · [实战](../../code/07-agent/plan_and_reflect_demo.py) |
| [memory.md](memory.md) | 三层记忆、相关性/重要性/新近性打分、摘要压缩与记忆污染 | [伪代码](../../pseudocode/agent/memory.md) · [实战](../../code/07-agent/plan_and_reflect_demo.py) |
| [prompt_templates.md](prompt_templates.md) | 六种提示词模式的完整可复制模板（工程资产合集） | [模板文件](../../code/07-agent/prompts/) |

## 推荐阅读顺序

1. ReAct 循环（理解 Agent 的最小骨架：推理与行动交替）
2. 工具调用（理解模型如何声明调用、宿主如何校验执行）
3. MCP（理解工具如何被标准化，从而跨宿主复用）
4. 规划与反思（长任务怎么不迷路、输出质量怎么迭代）
5. 记忆（上下文窗口有限时，记什么、怎么压、何时取回）
6. 提示词模板（需要落地时直接抄模板）

## 实战脚本

| 脚本 | 内容 |
|---|---|
| [`mini_agent_from_scratch.py`](../../code/07-agent/mini_agent_from_scratch.py) | `ToolRegistry` + `parse_step` + `ReActAgent`，含安全计算器（AST 白名单）与脚本模型 `ScriptedLLM` |
| [`mini_mcp_from_scratch.py`](../../code/07-agent/mini_mcp_from_scratch.py) | `RpcRequest/RpcResponse`（JSON-RPC）+ `ToolServer`（握手/发现/调用）+ `run_stdio` + `MiniMcpClient` |
| [`plan_and_reflect_demo.py`](../../code/07-agent/plan_and_reflect_demo.py) | `PlanAndExecuteAgent`（含 replan）、`ReflectiveWriter`、`ConversationMemory` |

三者都是**纯标准库 + 零 API Key**：`ScriptedLLM` 按顺序返回预设的 Thought/Action 文本，让循环在离线、可复现的条件下跑通；MCP 脚本用内存中的 Server/Client 直接往返，同样离线确定。换成真实模型或真实 SDK 只需替换一个接口，骨架不用改。

## 尚未覆盖（后续扩展）

- 多智能体协作（见 [multi-agent](../multi-agent/README.md) 模块）
- 代码解释器 / 浏览器等重型工具接入
- 生产级框架对照（LangGraph、AutoGen、CrewAI 的取舍）

每篇请遵循 [`../traditional-ml/_template.md`](../traditional-ml/_template.md) 六段模板。
