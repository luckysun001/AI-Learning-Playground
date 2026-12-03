# 多智能体系统

> 状态：✅ 已完成（协作拓扑 / 角色设计 / 通信共享状态 / 冲突共识 四篇 + 配套伪代码与零 Key 实战）

单智能体要把所有职责塞进一个上下文，提示词互相打架、错误没有第二双眼睛。多智能体把职责拆成**上下文隔离**的角色，再用明确的拓扑连起来。本模块先讲清「拆不拆、怎么连、怎么传、怎么收敛」，再用纯标准库把四种形态全部跑通。

## 文档索引

| 文档 | 核心内容 | 对应伪代码 / 实战 |
|---|---|---|
| [orchestration-patterns.md](orchestration-patterns.md) | 流水线 / 中心调度 / 分层 / 辩论 / 黑板：成本、延迟与信息衰减 $\rho^L$ | [伪代码](../../pseudocode/multi-agent/orchestration.md) · [实战](../../code/08-multi-agent/mini_multi_agent.py) |
| [role-design.md](role-design.md) | 职责契约四要素、角色趋同与多样性、工具权限最小化 | [伪代码](../../pseudocode/multi-agent/message_protocol.md) · [实战](../../code/08-multi-agent/mini_multi_agent.py) |
| [communication.md](communication.md) | 消息字段、只追加黑板、按需投影、`ref` 因果链与上下文预算 | [伪代码](../../pseudocode/multi-agent/message_protocol.md) · [实战](../../code/08-multi-agent/mini_multi_agent.py) |
| [consensus.md](consensus.md) | 加权投票、一致性阈值、裁决者、独立性假设与 `needs_human` | [伪代码](../../pseudocode/multi-agent/consensus.md) · [实战](../../code/08-multi-agent/debate_consensus_demo.py) |

## 推荐阅读顺序

1. 协作拓扑（先决定要不要拆、拆成什么形状）
2. 角色设计（每个角色只做一件动词化的事）
3. 通信与共享状态（消息怎么传、上下文怎么裁）
4. 冲突与共识（多份答案怎么收敛，收不敛怎么办）

## 实战脚本

| 脚本 | 内容 |
|---|---|
| [`mini_multi_agent.py`](../../code/08-multi-agent/mini_multi_agent.py) | `Blackboard` / `Role` / `Pipeline` / `Orchestrator` + `parse_tasks` / `topo_waves` |
| [`debate_consensus_demo.py`](../../code/08-multi-agent/debate_consensus_demo.py) | `DebatePanel`、置信度加权投票、裁决者、`needs_human` 兜底 |

两者都是**纯标准库 + 零 API Key**，共用一份 `ScriptedLLM` 脚本模型，输出完全可复现。

## 尚未覆盖（后续扩展）

- 生产框架对照（AutoGen / MetaGPT / CrewAI / LangGraph 的抽象差异）
- 工具型多智能体（代码执行、浏览器、数据库写权限的隔离与审计）
- 大规模群体的通信压缩与共识效率

> 单智能体的最小骨架（ReAct / 工具调用 / 规划反思 / 记忆）见 [Agent 模块](../agent/react.md)。

每篇请遵循 [`../traditional-ml/_template.md`](../traditional-ml/_template.md) 六段模板。
