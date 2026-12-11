# Agent 智能体 · 实战代码

> 状态：✅ 已完成（三个零依赖脚本 + 离线测试）

本目录用**纯标准库**实现一个最小可用的 Agent 骨架，不需要任何 API Key 或第三方包：

| 脚本 | 内容 | 对应文档 |
|---|---|---|
| [mini_agent_from_scratch.py](mini_agent_from_scratch.py) | `ToolSpec` / `ToolRegistry` / `parse_step` / `ReActAgent` / `ScriptedLLM` | [react.md](../../docs/agent/react.md) · [tool-calling.md](../../docs/agent/tool-calling.md) |
| [mini_mcp_from_scratch.py](mini_mcp_from_scratch.py) | `RpcRequest/RpcResponse` / `ToolServer` / `run_stdio` / `MiniMcpClient` | [mcp.md](../../docs/agent/mcp.md) |
| [plan_and_reflect_demo.py](plan_and_reflect_demo.py) | `PlanAndExecuteAgent`（含 replan）/ `ReflectiveWriter` / `ConversationMemory` | [planning-and-reflection.md](../../docs/agent/planning-and-reflection.md) · [memory.md](../../docs/agent/memory.md) |
| [prompts/](prompts/) | 六种模式的提示词模板（占位符 + Python 用法示例） | [prompt_templates.md](../../docs/agent/prompt_templates.md) |

## 运行

```bash
cd code/07-agent

# 无任何依赖，直接跑
python mini_agent_from_scratch.py    # ReAct 多步调用 + 错误降级演示
python mini_mcp_from_scratch.py      # MCP 握手 + 工具发现 + 调用 + stdio 往返
python plan_and_reflect_demo.py      # 规划/重规划 + 反思修订 + 三层记忆
```

输出会打印每一步的 `Thought / Action / Observation` 轨迹，可直接对照文档阅读。

## 换成真实模型

两个脚本的 LLM 都是「可调用对象」`llm(prompt: str) -> str`，把 `ScriptedLLM` 换掉即可：

```python
def llm(prompt: str) -> str:
    # 任意 SDK：OpenAI / Anthropic / 本地 vLLM / Ollama
    return client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    ).choices[0].message.content


agent = ReActAgent(llm, build_default_tools(), max_steps=6)
print(agent.run("…").answer)
```

循环、协议解析、工具执行、轨迹记录都不用改——这正是「Agent 骨架与模型解耦」的意义。

## 设计要点（也是测试覆盖点）

- **协议解析容错**：模型输出不合规时抛 `ValueError`，循环把它转成 Observation 回填，模型可自愈；不会整条轨迹作废。
- **工具异常降级**：未知工具、缺参数、工具内部异常都返回可读字符串，而不是抛出。
- **安全计算器**：`safe_calculate` 用 AST 白名单实现，拒绝 `__import__('os').system(...)` 这类注入，不用 `eval`。
- **步数上限**：`max_steps` 到顶返回 `stopped_reason="max_steps"`，携带已有中间结论，避免静默失败。
- **Observation 截断**：默认 400 字符，防止一次大返回把上下文撑爆。
- **反思轮数上限**：`ReflectiveWriter(max_rounds=2, threshold=8)`，达标即停，避免无限自评。
