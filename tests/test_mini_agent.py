"""Agent 模块测试：工具层 / 协议层 / ReAct 循环 / 规划与反思 / 记忆。

覆盖 code/07-agent/ 下的两个脚本，全部离线、无 API Key、结果确定。
"""

import json

import pytest
from mini_agent_from_scratch import (
    AgentResult,
    ReActAgent,
    ScriptedLLM,
    ToolRegistry,
    ToolSpec,
    build_default_tools,
    parse_step,
    safe_calculate,
)
from plan_and_reflect_demo import (
    ConversationMemory,
    PlanAndExecuteAgent,
    ReflectiveWriter,
    parse_execution,
    parse_plan,
)

# ---------------------------------------------------------------------------
# 工具层
# ---------------------------------------------------------------------------


def test_registry_registers_and_describes():
    registry = build_default_tools()
    assert set(registry.names()) == {"calculator", "knowledge_base"}
    described = registry.describe()
    assert "calculator" in described and "knowledge_base" in described
    assert "expression" in described


def test_registry_rejects_duplicate():
    registry = ToolRegistry()
    spec = ToolSpec(name="echo", description="回显", func=lambda text: text)
    registry.register(spec)
    with pytest.raises(ValueError):
        registry.register(spec)


def test_registry_unknown_tool_is_observation():
    registry = build_default_tools()
    observation = registry.call("web_search", {"q": "审计"})
    assert observation.startswith("错误：未知工具")
    assert "calculator" in observation  # 提示可用工具，帮助模型自愈


def test_registry_missing_param_is_observation():
    registry = build_default_tools()
    observation = registry.call("calculator", {})
    assert "缺少参数" in observation


def test_registry_wraps_single_raw_input():
    registry = build_default_tools()
    assert registry.call("calculator", {"_raw": "(7+2)*3"}) == "27"


def test_registry_exception_becomes_observation():
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="boom",
            description="总是失败",
            func=lambda: 1 / 0,
        )
    )
    observation = registry.call("boom", {})
    assert observation.startswith("错误：ZeroDivisionError")


def test_calculator_precedence_and_parens():
    assert safe_calculate("2+3*4") == "14"
    assert safe_calculate("(7+2)*3") == "27"
    assert safe_calculate("10/4") == "2.5000"


def test_calculator_rejects_code_injection():
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo hi')")


# ---------------------------------------------------------------------------
# 协议层：输出解析
# ---------------------------------------------------------------------------


def test_parse_step_action_with_json():
    parsed = parse_step(
        'Thought: 需要算一下\nAction: calculator\nAction Input: {"expression": "1+1"}'
    )
    assert parsed.thought == "需要算一下"
    assert parsed.tool == "calculator"
    assert parsed.tool_input == {"expression": "1+1"}
    assert not parsed.is_final


def test_parse_step_final_answer():
    parsed = parse_step("Thought: 够了\nFinal Answer: 总工时 27 小时。")
    assert parsed.is_final
    assert parsed.final_answer == "总工时 27 小时。"


def test_parse_step_raw_action_input():
    parsed = parse_step("Thought: 直接算\nAction: calculator\nAction Input: 2+3*4")
    assert parsed.tool_input == {"_raw": "2+3*4"}


def test_parse_step_rejects_garbage():
    with pytest.raises(ValueError):
        parse_step("我觉得答案是 42")


# ---------------------------------------------------------------------------
# ReAct 循环
# ---------------------------------------------------------------------------


def test_agent_completes_multi_step_task():
    llm = ScriptedLLM(
        [
            'Thought: 先算工时\nAction: calculator\nAction Input: {"expression": "(7+2)*3"}',
            "Thought: 再查期限\nAction: knowledge_base\n"
            'Action Input: {"query": "审计报告保存期限"}',
            "Thought: 齐了\nFinal Answer: 总工时 27 小时，保存 10 年。",
        ]
    )
    result: AgentResult = ReActAgent(llm, build_default_tools()).run(
        "算工时并查保存期限"
    )

    assert result.ok
    assert result.stopped_reason == "final_answer"
    assert len(result.steps) == 2
    assert result.steps[0].observation == "27"
    assert "10 年" in result.steps[1].observation
    assert "27" in result.answer and "10" in result.answer


def test_agent_survives_unknown_tool():
    llm = ScriptedLLM(
        [
            'Thought: 调个不存在的工具\nAction: web_search\nAction Input: {"q": "x"}',
            "Thought: 换方式\nFinal Answer: 未联网，用已有信息作答。",
        ]
    )
    result = ReActAgent(llm, build_default_tools()).run("测试")
    assert result.ok
    assert result.steps[0].observation.startswith("错误：未知工具")


def test_agent_recovers_from_bad_format():
    llm = ScriptedLLM(["这不是协议格式", "Thought: 重来\nFinal Answer: 42"])
    result = ReActAgent(llm, build_default_tools()).run("测试格式容错")
    assert result.ok
    assert result.answer == "42"
    assert result.steps == []  # 格式错误不算工具步骤，但会留下 Observation
    assert "格式错误" in result.scratchpad


def test_agent_stops_at_max_steps():
    def always_action(prompt: str) -> str:
        return (
            'Thought: 再算一次\nAction: calculator\nAction Input: {"expression": "1+1"}'
        )

    result = ReActAgent(always_action, build_default_tools(), max_steps=3).run(
        "死循环演示"
    )
    assert result.stopped_reason == "max_steps"
    assert not result.ok
    assert len(result.steps) == 3


def test_agent_truncates_long_observation():
    registry = ToolRegistry()
    registry.register(
        ToolSpec(name="dump", description="返回超长文本", func=lambda: "x" * 500)
    )
    llm = ScriptedLLM(
        [
            "Thought: 取数据\nAction: dump\nAction Input: {}",
            "Thought: 够\nFinal Answer: ok",
        ]
    )
    result = ReActAgent(llm, registry, observation_limit=20).run("截断测试")
    assert result.steps[0].observation.endswith("...(已截断)")
    assert len(result.steps[0].observation) < 60


def test_prompt_contains_tool_descriptions():
    agent = ReActAgent(ScriptedLLM([]), build_default_tools())
    prompt = agent.build_prompt("问题", "")
    assert "calculator" in prompt
    assert "Final Answer" in prompt
    assert "问题" in prompt


# ---------------------------------------------------------------------------
# 计划解析
# ---------------------------------------------------------------------------


def test_parse_plan_from_json_array():
    assert parse_plan('["算工时", "查期限"]') == ["算工时", "查期限"]


def test_parse_plan_from_steps_key():
    assert parse_plan('{"steps": ["a", "b"]}') == ["a", "b"]


def test_parse_plan_from_numbered_list():
    assert parse_plan("1. 算工时\n2. 查期限") == ["算工时", "查期限"]


def test_parse_plan_rejects_empty():
    with pytest.raises(ValueError):
        parse_plan("[]")
    with pytest.raises(ValueError):
        parse_plan("   ")


def test_parse_execution_variants():
    assert parse_execution('{"tool": "calculator", "args": {"expression": "1+1"}}') == {
        "tool": "calculator",
        "args": {"expression": "1+1"},
    }
    assert parse_execution('{"result": "done"}') == {"result": "done"}
    assert parse_execution('{"blocked": "缺数据"}') == {"blocked": "缺数据"}


def test_parse_execution_rejects_bad_payload():
    with pytest.raises(ValueError):
        parse_execution("not json")
    with pytest.raises(ValueError):
        parse_execution('{"foo": 1}')


# ---------------------------------------------------------------------------
# Plan-and-Execute
# ---------------------------------------------------------------------------

PLAN_JSON = json.dumps(["算工时", "查期限"], ensure_ascii=False)
REPLAN_JSON = json.dumps(["直接给保存期限"], ensure_ascii=False)


def test_plan_execute_runs_plan_then_replans():
    agent = PlanAndExecuteAgent(
        planner=ScriptedLLM([PLAN_JSON, REPLAN_JSON]),
        executor=ScriptedLLM(
            [
                '{"tool": "calculator", "args": {"expression": "(7+2)*3"}}',
                '{"blocked": "知识库超时"}',
                '{"result": "至少保存 10 年"}',
            ]
        ),
        tools=build_default_tools(),
        max_replans=1,
    )
    run = agent.run("算工时并查保存期限")

    assert run.replans == 1
    assert len(run.plans) == 2
    assert "27" in run.answer
    assert "10 年" in run.answer
    assert any(outcome.blocked for outcome in run.outcomes)


def test_plan_execute_gives_up_after_replan_budget():
    agent = PlanAndExecuteAgent(
        planner=ScriptedLLM([PLAN_JSON]),
        executor=ScriptedLLM(['{"blocked": "永久失败"}']),
        tools=build_default_tools(),
        max_replans=0,
    )
    run = agent.run("注定失败的任务")

    assert run.replans == 0
    assert run.answer == ""
    assert run.outcomes[-1].blocked.startswith("重规划次数用尽")


def test_plan_execute_handles_multiple_steps_without_blocking():
    agent = PlanAndExecuteAgent(
        planner=ScriptedLLM([PLAN_JSON]),
        executor=ScriptedLLM(
            [
                '{"tool": "calculator", "args": {"expression": "(7+2)*3"}}',
                '{"tool": "knowledge_base", "args": {"query": "审计报告保存期限"}}',
            ]
        ),
        tools=build_default_tools(),
    )
    run = agent.run("两步都成功")
    assert run.replans == 0
    assert "27" in run.answer and "10 年" in run.answer


# ---------------------------------------------------------------------------
# Reflection
# ---------------------------------------------------------------------------


def test_reflective_writer_improves_draft():
    actor = ScriptedLLM(["草稿一", "草稿二"])
    critic = ScriptedLLM(
        [
            '{"score": 5, "issues": ["缺计算过程"]}',
            '{"score": 9, "issues": []}',
        ]
    )
    result = ReflectiveWriter(actor, critic, max_rounds=2).write("写结论")

    assert len(result.rounds) == 2
    assert result.rounds[0].score == 5
    assert result.draft == "草稿二"
    assert result.improved


def test_reflective_writer_stops_when_good_enough():
    actor = ScriptedLLM(["已经很好的草稿"])
    critic = ScriptedLLM(['{"score": 9, "issues": []}'])
    result = ReflectiveWriter(actor, critic).write("写结论")

    assert len(result.rounds) == 1
    assert result.draft == "已经很好的草稿"
    assert actor.calls == 1


# ---------------------------------------------------------------------------
# 三层记忆
# ---------------------------------------------------------------------------


def test_memory_summary_covers_old_turns_only():
    memory = ConversationMemory(window=2)
    memory.add("user", "我是审计一部的。报表口径用 IFRS。")
    memory.add("assistant", "已记录。")
    memory.add("user", "上一个项目预算 120 万。")
    memory.add("assistant", "收到。")
    memory.add("user", "这次按同样口径做预算。")

    summary = memory.summary()
    assert "审计一部" in summary
    assert "这次按同样口径做预算" not in summary  # 最近轮次不进摘要


def test_memory_build_context_layers():
    memory = ConversationMemory(window=1)
    memory.add("user", "报表口径用 IFRS。")
    memory.add("assistant", "好的。")
    memory.add("user", "这次预算怎么做？")

    context = memory.build_context("报表口径")

    assert "[早期摘要]" in context
    assert "[最近对话]" in context
    assert "IFRS" in context


def test_memory_recall_ranks_by_overlap():
    memory = ConversationMemory(window=1)
    memory.add("user", "我负责审计一部的年报项目。")
    memory.add("assistant", "收到。")
    memory.add("user", "今天天气不错。")

    recalled = memory.relevant("年报项目进度", top_k=1)
    assert recalled
    assert "年报项目" in recalled[0][1]
