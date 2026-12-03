"""多智能体模块测试：黑板 / 角色 / 流水线 / 中心调度 / 辩论共识。

覆盖 code/08-multi-agent/ 下的两个脚本，全部离线、零 API Key、结果确定。
"""

import json

import pytest
from debate_consensus_demo import DebatePanel, parse_proposal, weighted_vote
from mini_multi_agent import (
    Blackboard,
    Orchestrator,
    Pipeline,
    Role,
    ScriptedLLM,
    Stage,
    parse_tasks,
    topo_waves,
)

# ---------------------------------------------------------------------------
# 黑板
# ---------------------------------------------------------------------------


def test_blackboard_post_assigns_incremental_ids():
    board = Blackboard()
    first = board.post("a", "b", "task", {"x": 1})
    second = board.post("b", "*", "result", {"y": 2})

    assert first.id == "m1" and second.id == "m2"
    assert board.get("m1") is first
    assert board.get("不存在") is None


def test_blackboard_read_filters_recipient_and_broadcast():
    board = Blackboard()
    board.post("a", "b", "task")
    board.post("a", "c", "task")
    board.post("a", "*", "result")

    assert [m.recipient for m in board.read(recipient="b")] == ["b", "*"]
    assert len(board.read(recipient="c")) == 2


def test_blackboard_read_filters_types_and_budget():
    board = Blackboard()
    for index in range(5):
        board.post("a", "b", "result", {"i": index})

    assert all(m.type == "result" for m in board.read(types=("result",)))
    trimmed = board.read(types=("result",), budget=2)
    assert [m.payload["i"] for m in trimmed] == [3, 4]


def test_blackboard_trace_follows_ref_chain():
    board = Blackboard()
    task = board.post("orchestrator", "writer", "task", {"task": "写"})
    result = board.post("writer", "*", "result", {"content": "草稿"}, ref=task.id)
    review = board.post("reviewer", "*", "critique", {"issues": []}, ref=result.id)

    chain = board.trace(review.id)
    assert [m.type for m in chain] == ["task", "result", "critique"]


def test_blackboard_transcript_truncates_payload():
    board = Blackboard()
    board.post("a", "b", "result", {"content": "x" * 300})
    line = board.transcript()
    assert line.startswith("[a→b/result]")
    assert "…" in line
    assert len(line) < 200


# ---------------------------------------------------------------------------
# 角色
# ---------------------------------------------------------------------------


class FakeRegistry:
    """最小工具注册表桩，避免测试跨模块依赖 07-agent。"""

    def __init__(self):
        self.calls = []

    def names(self):
        return ["search"]

    def call(self, name, args):
        self.calls.append((name, args))
        return "命中 1 条"


def test_role_prompt_contains_contract_and_context():
    board = Blackboard()
    board.post("orchestrator", "writer", "task", {"task": "写小结"})
    role = Role(
        name="writer",
        system="只写小结，不新增事实。",
        llm=ScriptedLLM(["好"]),
        output_contract="纯文本，3 句以内",
        tools=FakeRegistry(),
    )
    prompt = role.build_prompt("写一段完整性小结", board.read(recipient="writer"))

    assert "只写小结" in prompt
    assert "纯文本，3 句以内" in prompt
    assert "search" in prompt
    assert "写一段完整性小结" in prompt
    assert "写小结" in prompt  # 上下文来自黑板投影


def test_role_handle_turns_exception_into_error():
    def broken(prompt: str) -> str:
        raise RuntimeError("模型超时")

    role = Role("writer", "写", broken)
    outcome = role.handle("任务")

    assert "error" in outcome
    assert "模型超时" in outcome["error"]


def test_role_tool_permission_is_enforced():
    registry = FakeRegistry()
    role = Role("writer", "写", ScriptedLLM([]), tools=registry)

    assert role.call_tool("search", {"q": "x"}) == "命中 1 条"
    denied = role.call_tool("delete_db", {})
    assert "无权调用" in denied
    assert len(registry.calls) == 1


# ---------------------------------------------------------------------------
# 流水线
# ---------------------------------------------------------------------------


def test_pipeline_chains_outputs_in_order():
    researcher = Role("researcher", "提取事实", ScriptedLLM(["事实A"]))
    writer = Role("writer", "写小结", ScriptedLLM(["小结B"]))
    board = Blackboard()
    pipeline = Pipeline(board, {"researcher": researcher, "writer": writer})

    result = pipeline.run(
        [Stage("researcher", "提取：{input}"), Stage("writer", "基于 {input} 写")],
        "目标",
    )

    assert result.stop_reason == "done"
    assert result.output == "小结B"
    assert [step["role"] for step in result.steps] == ["researcher", "writer"]
    assert "事实A" in writer.llm.prompts[0]  # 上游产物原文传递


def test_pipeline_unknown_role_stops():
    board = Blackboard()
    pipeline = Pipeline(board, {})
    result = pipeline.run([Stage("nobody")], "目标")

    assert result.stop_reason == "unknown_role:nobody"
    assert result.output == "目标"


def test_pipeline_error_message_is_posted():
    def broken(prompt: str) -> str:
        raise RuntimeError("炸了")

    board = Blackboard()
    pipeline = Pipeline(board, {"bad": Role("bad", "x", broken)})
    result = pipeline.run([Stage("bad")], "目标")

    assert result.stop_reason == "error"
    assert board.read(types=("error",))[0].payload["error"].endswith("炸了")


# ---------------------------------------------------------------------------
# 计划解析与拓扑分层
# ---------------------------------------------------------------------------


def test_parse_tasks_accepts_list_and_object():
    tasks = parse_tasks('[{"role": "a", "task": "t1"}]')
    assert tasks[0].id == 1 and tasks[0].role == "a"

    wrapped = parse_tasks('{"tasks": [{"id": 5, "role": "b", "task": "t2"}]}')
    assert wrapped[0].id == 5


def test_parse_tasks_rejects_bad_payload():
    with pytest.raises(ValueError):
        parse_tasks("不是 JSON")
    with pytest.raises(ValueError):
        parse_tasks("[]")
    with pytest.raises(ValueError):
        parse_tasks('[{"role": "", "task": "x"}]')


def test_topo_waves_groups_independent_tasks():
    tasks = parse_tasks(
        json.dumps(
            [
                {"id": 1, "role": "a", "task": "t1"},
                {"id": 2, "role": "b", "task": "t2"},
                {"id": 3, "role": "c", "task": "t3", "depends_on": [1, 2]},
            ]
        )
    )
    waves = topo_waves(tasks)
    assert [[t.id for t in wave] for wave in waves] == [[1, 2], [3]]


def test_topo_waves_rejects_unknown_dependency_and_cycle():
    with pytest.raises(ValueError):
        topo_waves(
            parse_tasks('[{"id": 1, "role": "a", "task": "t", "depends_on": [9]}]')
        )

    with pytest.raises(ValueError):
        topo_waves(
            parse_tasks(
                json.dumps(
                    [
                        {"id": 1, "role": "a", "task": "t1", "depends_on": [2]},
                        {"id": 2, "role": "b", "task": "t2", "depends_on": [1]},
                    ]
                )
            )
        )


def test_topo_waves_rejects_duplicate_ids():
    with pytest.raises(ValueError):
        topo_waves(
            parse_tasks(
                '[{"id": 1, "role": "a", "task": "t1"}, {"id": 1, "role": "b", "task": "t2"}]'
            )
        )


# ---------------------------------------------------------------------------
# 中心调度
# ---------------------------------------------------------------------------

PLAN = json.dumps(
    [
        {"id": 1, "role": "researcher", "task": "提取事实"},
        {"id": 2, "role": "writer", "task": "写小结", "depends_on": [1]},
    ],
    ensure_ascii=False,
)


def test_orchestrator_dispatches_and_synthesizes():
    board = Blackboard()
    roles = {
        "researcher": Role("researcher", "提取", ScriptedLLM(["事实A"])),
        "writer": Role("writer", "写", ScriptedLLM(["小结B"])),
        "synth": Role("synth", "汇总", ScriptedLLM(["最终C"])),
    }
    orchestrator = Orchestrator(
        board, ScriptedLLM([PLAN]), roles, synthesizer=roles["synth"]
    )
    result = orchestrator.run("写一份小结")

    assert result.answer == "最终C"
    assert not result.errors
    assert [len(wave) for wave in result.waves] == [1, 1]
    assert len(board.read(types=("task",))) == 2
    assert len(board.read(types=("result",))) == 2


def test_orchestrator_rejects_unknown_role():
    board = Blackboard()
    roles = {"researcher": Role("researcher", "提取", ScriptedLLM(["a"]))}
    orchestrator = Orchestrator(board, ScriptedLLM([PLAN]), roles)

    with pytest.raises(ValueError):
        orchestrator.run("目标")


def test_orchestrator_skips_dependent_after_failure():
    def broken(prompt: str) -> str:
        raise RuntimeError("工具挂了")

    board = Blackboard()
    roles = {
        "researcher": Role("researcher", "提取", broken),
        "writer": Role("writer", "写", ScriptedLLM(["不该被调用"])),
    }
    orchestrator = Orchestrator(board, ScriptedLLM([PLAN]), roles)
    result = orchestrator.run("目标")

    assert len(result.errors) == 2  # 上游失败 + 下游跳过
    assert "未成功" in result.errors[1]["error"]
    assert result.answer == "（无产出）"


def test_orchestrator_without_synthesizer_returns_table():
    board = Blackboard()
    roles = {"researcher": Role("researcher", "提取", ScriptedLLM(["事实A"]))}
    plan = '[{"id": 1, "role": "researcher", "task": "提取事实"}]'
    result = Orchestrator(board, ScriptedLLM([plan]), roles).run("目标")

    assert "任务1" in result.answer
    assert "事实A" in result.answer


# ---------------------------------------------------------------------------
# 提案解析与加权投票
# ---------------------------------------------------------------------------


def test_parse_proposal_clamps_confidence():
    proposal = parse_proposal('{"answer": "A", "confidence": 1.8, "reason": "r"}', "m1")
    assert proposal.confidence == 1.0
    assert proposal.member == "m1"


def test_parse_proposal_rejects_bad_payload():
    with pytest.raises(ValueError):
        parse_proposal("不是 JSON")
    with pytest.raises(ValueError):
        parse_proposal('{"confidence": 0.5}')
    with pytest.raises(ValueError):
        parse_proposal('{"answer": "A", "confidence": "high"}')


def test_weighted_vote_majority():
    proposals = [
        parse_proposal('{"answer": "A", "confidence": 0.6}', str(i)) for i in range(2)
    ]
    proposals.append(parse_proposal('{"answer": "B", "confidence": 0.5}', "m3"))

    vote = weighted_vote(proposals)
    assert vote.answer == "A"
    assert vote.weights["A"] == pytest.approx(1.2)
    assert len(vote.dissent) == 1


def test_weighted_vote_minority_with_high_confidence_wins():
    proposals = [
        parse_proposal('{"answer": "不构成", "confidence": 0.45}', "a"),
        parse_proposal('{"answer": "构成", "confidence": 0.9}', "b"),
        parse_proposal('{"answer": "不构成", "confidence": 0.4}', "c"),
    ]
    vote = weighted_vote(proposals)

    assert vote.answer == "构成"  # 2 票反而输给 1 票：置信度更高
    assert vote.agree == pytest.approx(0.9 / 1.75)


def test_weighted_vote_requires_proposals():
    with pytest.raises(ValueError):
        weighted_vote([])


# ---------------------------------------------------------------------------
# 辩论面板
# ---------------------------------------------------------------------------


def _panel(replies, judge_replies=None, **kwargs):
    members = [
        Role(name, "判断", ScriptedLLM([text])) for name, text in replies.items()
    ]
    judge = None
    if judge_replies is not None:
        judge = Role("judge", "裁决", ScriptedLLM([judge_replies]))
    return DebatePanel(members, judge=judge, **kwargs), judge


def test_panel_resolved_when_unanimous():
    panel, judge = _panel(
        {
            "a": '{"answer": "构成", "confidence": 0.8}',
            "b": '{"answer": "构成", "confidence": 0.7}',
        }
    )
    result = panel.run("问题")

    assert result.status == "resolved"
    assert result.decision == "构成"
    assert result.agree == pytest.approx(1.0)
    assert result.rounds == 0
    assert judge is None


def test_panel_goes_to_judge_when_split():
    panel, judge = _panel(
        {
            "a": '{"answer": "不构成", "confidence": 0.5}',
            "b": '{"answer": "构成", "confidence": 0.5}',
        },
        judge_replies='{"answer": "构成", "confidence": 0.9}',
        rounds=0,
        agree_threshold=0.9,
    )
    result = panel.run("问题")

    assert result.status == "judged"
    assert result.decision == "构成"
    assert judge.llm.calls == 1


def test_panel_returns_needs_human_when_judge_unsure():
    panel, _ = _panel(
        {
            "a": '{"answer": "甲", "confidence": 0.4}',
            "b": '{"answer": "乙", "confidence": 0.45}',
        },
        judge_replies='{"answer": "甲", "confidence": 0.3}',
        rounds=0,
        agree_threshold=0.9,
        judge_threshold=0.6,
    )
    result = panel.run("问题")

    assert result.status == "needs_human"
    assert result.dissent_members  # 分歧被保留下来，不假装共识


def test_panel_debate_round_sees_other_opinions():
    members = [
        Role("a", "判断", ScriptedLLM(['{"answer": "甲", "confidence": 0.6}', ""])),
        Role("b", "判断", ScriptedLLM(['{"answer": "乙", "confidence": 0.6}', ""])),
    ]
    panel = DebatePanel(members, judge=None, rounds=1, agree_threshold=0.9)

    # 第二轮回复置空 → 触发解析失败，沿用它上一轮的答案（不会崩）
    result = panel.run("问题")

    assert result.rounds == 1
    assert len(result.history) == 2
    assert "甲" in members[1].llm.prompts[1]  # 修订提示里看到了别人的答案


def test_panel_member_failure_gets_zero_weight():
    def broken(prompt: str) -> str:
        raise RuntimeError("超时")

    panel = DebatePanel(
        [
            Role("broken", "判断", broken),
            Role("ok", "判断", ScriptedLLM(['{"answer": "甲", "confidence": 0.9}'])),
        ]
    )
    result = panel.run("问题")

    assert result.status == "resolved"
    assert result.decision == "甲"
    failed = [p for p in result.proposals if p.member == "broken"][0]
    assert failed.confidence == 0.0
