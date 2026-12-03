"""
辩论 → 加权投票 → 裁决 → 兜底：从零实现（纯标准库，零 API Key）
------------------------------------------------------------
对应文档：docs/multi-agent/consensus.md
对应伪代码：pseudocode/multi-agent/consensus.md

运行：python debate_consensus_demo.py
依赖：无（仅标准库；复用同目录 mini_multi_agent 的 Role / ScriptedLLM）

说明：演示三件事——
      ① 首轮独立作答保多样性；② 置信度加权投票让高置信少数派可以胜出；
      ③ 一致性不足时交裁决者，裁决者也不确定就显式返回 needs_human（不假装共识）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from mini_multi_agent import Role, ScriptedLLM

# ---------------------------------------------------------------------------
# 1. 提案与投票
# ---------------------------------------------------------------------------


@dataclass
class Proposal:
    member: str
    answer: str
    confidence: float
    reason: str = ""


@dataclass
class VoteResult:
    answer: str
    agree: float  # 胜出答案的权重占比
    weights: Dict[str, float]
    dissent: List[Proposal] = field(default_factory=list)

    def table(self) -> str:
        rows = [f"{answer}: {weight:.2f}" for answer, weight in self.weights.items()]
        return " | ".join(rows)


def parse_proposal(text: str, member: str = "member") -> Proposal:
    """解析角色输出：{"answer": ..., "confidence": 0~1, "reason": ...}。"""
    try:
        data: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"提案不是合法 JSON：{text[:60]!r}") from exc
    if not isinstance(data, dict):
        raise ValueError("提案必须是 JSON 对象")

    answer = str(data.get("answer", "")).strip()
    if not answer:
        raise ValueError("提案缺少 answer")

    try:
        confidence = float(data.get("confidence", 0.5))
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence 必须是数字") from exc

    return Proposal(
        member=member,
        answer=answer,
        confidence=min(max(confidence, 0.0), 1.0),
        reason=str(data.get("reason", "")).strip(),
    )


def weighted_vote(proposals: Sequence[Proposal]) -> VoteResult:
    """按置信度加权。注意：这不是数票数——高置信少数派可以胜出。"""
    if not proposals:
        raise ValueError("没有可投票的提案")

    weights: Dict[str, float] = {}
    for proposal in proposals:
        weights[proposal.answer] = (
            weights.get(proposal.answer, 0.0) + proposal.confidence
        )

    total = sum(weights.values())
    # 权重相同时取先出现的答案（dict 保序），保证结果可复现
    answer = max(weights, key=lambda key: weights[key])
    agree = weights[answer] / total if total else 0.0
    dissent = [p for p in proposals if p.answer != answer]
    return VoteResult(answer=answer, agree=agree, weights=weights, dissent=dissent)


# ---------------------------------------------------------------------------
# 2. 辩论面板
# ---------------------------------------------------------------------------


@dataclass
class DebateResult:
    decision: str
    agree: float
    status: str  # resolved / judged / needs_human
    rounds: int
    proposals: List[Proposal] = field(default_factory=list)
    history: List[List[Proposal]] = field(default_factory=list)

    @property
    def dissent_members(self) -> List[str]:
        return [p.member for p in self.proposals if p.answer != self.decision]


CONFIDENCE_CONTRACT = (
    '# 输出 JSON：{"answer": "...", "confidence": 0.0-1.0, "reason": "..."}'
)


class DebatePanel:
    """成员先各自作答，再互相看并修正；仍不一致就交裁决者，最后兜底给人类。"""

    def __init__(
        self,
        members: Sequence[Role],
        judge: Optional[Role] = None,
        rounds: int = 1,
        agree_threshold: float = 0.7,
        judge_threshold: float = 0.6,
    ) -> None:
        self.members = list(members)
        self.judge = judge
        self.rounds = rounds
        self.agree_threshold = agree_threshold
        self.judge_threshold = judge_threshold

    def _ask(self, role: Role, question: str) -> Proposal:
        prompt = "\n\n".join([role.system, f"# 问题\n{question}", CONFIDENCE_CONTRACT])
        try:
            return parse_proposal(role.llm(prompt), member=role.name)
        except Exception as exc:  # noqa: BLE001 - 单个成员失败不应拖垮整场
            return Proposal(role.name, "", 0.0, reason=f"失败：{type(exc).__name__}")

    def _revise(
        self, role: Role, question: str, previous: Proposal, others: List[Proposal]
    ) -> Proposal:
        others_text = "\n".join(
            f"- {p.member}: {p.answer}（置信度 {p.confidence:.2f}）理由：{p.reason}"
            for p in others
            if p.answer
        )
        prompt = "\n\n".join(
            [
                role.system,
                f"# 问题\n{question}",
                f"# 你上一轮的答案\n{previous.answer}（置信度 {previous.confidence:.2f}）",
                f"# 其他成员的意见\n{others_text}",
                "# 你可以坚持自己的答案，也可以被说服修改，请给出最终答案。",
                CONFIDENCE_CONTRACT,
            ]
        )
        try:
            return parse_proposal(role.llm(prompt), member=role.name)
        except Exception as exc:  # noqa: BLE001
            return (
                previous if previous.answer else Proposal(role.name, "", 0.0, str(exc))
            )

    def _judge(
        self, question: str, proposals: Sequence[Proposal]
    ) -> Optional[Proposal]:
        if self.judge is None:
            return None
        table = "\n".join(
            f"- {p.member}: {p.answer}（置信度 {p.confidence:.2f}）理由：{p.reason}"
            for p in proposals
            if p.answer
        )
        prompt = "\n\n".join(
            [
                self.judge.system,
                f"# 待裁决问题\n{question}",
                f"# 候选答案（含置信度与理由）\n{table}",
                "# 请给出你的裁决。",
                CONFIDENCE_CONTRACT,
            ]
        )
        try:
            return parse_proposal(self.judge.llm(prompt), member=self.judge.name)
        except Exception:  # noqa: BLE001 - 裁决失败就降级为人工
            return None

    def run(self, question: str) -> DebateResult:
        # 第一轮：互不可见，避免锚定效应把多样性抹平
        current = [self._ask(role, question) for role in self.members]
        history: List[List[Proposal]] = [current]
        vote = weighted_vote(current)
        rounds_used = 0

        while vote.agree < self.agree_threshold and rounds_used < self.rounds:
            rounds_used += 1
            previous = list(current)
            current = [
                self._revise(
                    role,
                    question,
                    previous[index],
                    [p for i, p in enumerate(previous) if i != index],
                )
                for index, role in enumerate(self.members)
            ]
            history.append(current)
            vote = weighted_vote(current)

        status = "resolved"
        decision = vote.answer

        if vote.agree < self.agree_threshold:
            verdict = self._judge(question, current)
            if verdict is not None and verdict.confidence >= self.judge_threshold:
                status = "judged"
                decision = verdict.answer
            else:
                status = "needs_human"

        return DebateResult(
            decision=decision,
            agree=vote.agree,
            status=status,
            rounds=rounds_used,
            proposals=current,
            history=history,
        )


# ---------------------------------------------------------------------------
# 3. 演示：三种收敛情形
# ---------------------------------------------------------------------------

QUESTION = "本期抽查 120 笔凭证、3 笔缺验收单，是否构成『重大缺陷』？"


def roles_with(replies: Dict[str, Sequence[str]]) -> Dict[str, Role]:
    return {
        name: Role(
            name=name, system=f"你是 {name}，请独立判断。", llm=ScriptedLLM(texts)
        )
        for name, texts in replies.items()
    }


def demo_unanimous() -> None:
    roles = roles_with(
        {
            "optimist": [
                '{"answer": "不构成", "confidence": 0.8, "reason": "占比仅 2.5%"}'
            ],
            "skeptic": [
                '{"answer": "不构成", "confidence": 0.7, "reason": "未影响报表"}'
            ],
            "neutral": ['{"answer": "不构成", "confidence": 0.75, "reason": "可整改"}'],
        }
    )
    panel = DebatePanel(list(roles.values()), judge=None)
    result = panel.run(QUESTION)

    print("=== 情形 1：一致（无需辩论/裁决）===")
    print(f"  决定: {result.decision} | 一致性 {result.agree:.2f} | {result.status}")
    print(f"  轮次: {result.rounds}")


def demo_minority_wins() -> None:
    roles = roles_with(
        {
            "optimist": [
                '{"answer": "不构成", "confidence": 0.45, "reason": "占比低"}'
            ],
            "skeptic": [
                '{"answer": "构成", "confidence": 0.9, "reason": "缺验收单等于证据链断裂"}'
            ],
            "neutral": [
                '{"answer": "不构成", "confidence": 0.4, "reason": "影响有限"}'
            ],
        }
    )
    judge = Role(
        "judge",
        system="你是裁决者，只依据证据强度裁决。",
        llm=ScriptedLLM(
            ['{"answer": "构成", "confidence": 0.8, "reason": "证据链完整性优先"}']
        ),
    )
    panel = DebatePanel(list(roles.values()), judge=judge, rounds=0)
    result = panel.run(QUESTION)

    print("\n=== 情形 2：高置信少数派胜出（2 票 vs 1 票）===")
    first_round = weighted_vote(result.history[0])
    print(
        f"  首轮权重: {' | '.join(f'{k}:{v:.2f}' for k, v in first_round.weights.items())}"
    )
    print(
        f"  决定: {result.decision} | 一致性 {result.agree:.2f} | 裁决后状态 {result.status}"
    )


def demo_needs_human() -> None:
    roles = roles_with(
        {
            "a": ['{"answer": "构成", "confidence": 0.4, "reason": "证据链"}'],
            "b": ['{"answer": "不构成", "confidence": 0.45, "reason": "占比低"}'],
            "c": [
                '{"answer": "无法判断", "confidence": 0.35, "reason": "缺重要性水平"}'
            ],
        }
    )
    judge = Role(
        "judge",
        system="你是裁决者。",
        llm=ScriptedLLM(
            ['{"answer": "构成", "confidence": 0.4, "reason": "信息不足"}']
        ),
    )
    panel = DebatePanel(list(roles.values()), judge=judge, rounds=0)
    result = panel.run(QUESTION)

    print("\n=== 情形 3：无法收敛 → 交人类 ===")
    print(f"  一致性 {result.agree:.2f} | 状态 {result.status}")
    print(f"  分歧成员: {result.dissent_members}")
    print(f"  临时结论（已标注分歧）: {result.decision}")


if __name__ == "__main__":
    demo_unanimous()
    demo_minority_wins()
    demo_needs_human()
