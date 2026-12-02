"""
Plan-and-Execute / Reflection / 记忆：从零实现（纯标准库，零 API Key）
------------------------------------------------------------------
对应文档：docs/agent/planning-and-reflection.md、memory.md
对应伪代码：pseudocode/agent/planning.md、memory.md

运行：python plan_and_reflect_demo.py
依赖：无（仅标准库；复用同目录 mini_agent_from_scratch 的工具与脚本模型）

说明：与 ReAct 的「走一步看一步」对照，这里演示三种更结构化的 Agent 形态——
      ① 先规划再执行（Planner + Executor，失败可 replan）；
      ② 先产出再反思（Draft → Critique → Revise）；
      ③ 三层记忆（窗口 + 摘要 + 关键字召回）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Tuple

from mini_agent_from_scratch import ScriptedLLM, ToolRegistry, build_default_tools

# ---------------------------------------------------------------------------
# 1. 计划解析：把模型输出变成子任务列表
# ---------------------------------------------------------------------------


def parse_plan(text: str) -> List[str]:
    """支持 JSON 数组 / {"steps": [...]} / 编号列表三种写法。"""
    text = text.strip()
    data: Any = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None

    if isinstance(data, dict):
        data = data.get("steps")
    if isinstance(data, list):
        steps = [str(item).strip() for item in data if str(item).strip()]
        if steps:
            return steps
        raise ValueError("计划为空")

    # 兜底：解析「1. xxx」形式的编号列表
    steps = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:\d+[.、)]|[-*])\s*", "", line).strip()
        if cleaned:
            steps.append(cleaned)
    if not steps:
        raise ValueError(f"无法解析计划：{text[:80]!r}")
    return steps


def parse_execution(text: str) -> Dict[str, Any]:
    """执行器的结构化输出协议：{"tool"/"result"/"blocked": ...}。"""
    try:
        data = json.loads(text.strip())
    except json.JSONDecodeError as exc:
        raise ValueError(f"执行结果不是合法 JSON：{text[:60]!r}") from exc
    if not isinstance(data, dict):
        raise ValueError("执行结果必须是 JSON 对象")
    if "blocked" in data:
        return {"blocked": str(data["blocked"])}
    if "result" in data:
        return {"result": str(data["result"])}
    if "tool" in data:
        return {"tool": str(data["tool"]), "args": data.get("args") or {}}
    raise ValueError("JSON 必须包含 tool / result / blocked 之一")


# ---------------------------------------------------------------------------
# 2. Plan-and-Execute：先规划，再逐步执行，受阻则重规划
# ---------------------------------------------------------------------------

PLANNER_PROMPT = """把目标拆成有序子任务，每个子任务对应一次工具调用或一次纯推理。
只输出 JSON 数组，元素是子任务描述字符串，不要输出别的。
可用工具：
{tool_description}

目标：{goal}
{feedback}
"""

EXECUTOR_PROMPT = """你在执行一个已规划好的子任务。
要么调用工具：{{"tool": "工具名", "args": {{...}}}}
要么直接给出结果：{{"result": "..."}}
要么报告受阻：{{"blocked": "缺什么信息"}}

可用工具：
{tool_description}

总目标：{goal}
完整计划：{plan}
已完成：{done}
当前子任务：{task}
"""


@dataclass
class StepOutcome:
    task: str
    observation: str = ""
    blocked: str = ""
    tool_calls: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.blocked


@dataclass
class PlanRunResult:
    answer: str
    plans: List[List[str]] = field(default_factory=list)
    outcomes: List[StepOutcome] = field(default_factory=list)
    replans: int = 0


class PlanAndExecuteAgent:
    """Planner 出计划 → Executor 逐步执行 → 受阻则带反馈重规划。"""

    def __init__(
        self,
        planner: Callable[[str], str],
        executor: Callable[[str], str],
        tools: ToolRegistry,
        max_replans: int = 1,
    ) -> None:
        self.planner = planner
        self.executor = executor
        self.tools = tools
        self.max_replans = max_replans
        self.plans: List[List[str]] = []

    def _plan(self, goal: str, feedback: str = "") -> List[str]:
        prompt = PLANNER_PROMPT.format(
            tool_description=self.tools.describe(), goal=goal, feedback=feedback
        )
        plan = parse_plan(self.planner(prompt))
        self.plans.append(plan)
        return plan

    def _run_step(
        self, goal: str, plan: List[str], index: int, done: List[StepOutcome]
    ):
        prompt = EXECUTOR_PROMPT.format(
            tool_description=self.tools.describe(),
            goal=goal,
            plan=json.dumps(plan, ensure_ascii=False),
            done="\n".join(f"- {o.task} → {o.observation}" for o in done) or "（无）",
            task=plan[index],
        )
        action = parse_execution(self.executor(prompt))
        outcome = StepOutcome(task=plan[index])

        if "blocked" in action:
            outcome.blocked = action["blocked"]
            return outcome
        if "result" in action:
            outcome.observation = action["result"]
            return outcome

        outcome.tool_calls.append(action["tool"])
        outcome.observation = self.tools.call(action["tool"], action["args"])
        return outcome

    def run(self, goal: str) -> PlanRunResult:
        plan = self._plan(goal)
        outcomes: List[StepOutcome] = []
        replans = 0

        while True:
            failure = ""
            for index in range(len(plan)):
                outcome = self._run_step(goal, plan, index, outcomes)
                outcomes.append(outcome)
                if outcome.blocked:
                    failure = outcome.blocked
                    break

            if not failure:
                break
            if replans >= self.max_replans:
                outcomes.append(
                    StepOutcome(task="（放弃）", blocked=f"重规划次数用尽：{failure}")
                )
                break

            replans += 1
            plan = self._plan(
                goal, feedback=f"上一版计划在「{failure}」处受阻，请调整。"
            )

        answer = "；".join(o.observation for o in outcomes if o.ok and o.observation)
        return PlanRunResult(
            answer=answer, plans=self.plans, outcomes=outcomes, replans=replans
        )


# ---------------------------------------------------------------------------
# 3. Reflection：草稿 → 批评 → 修订，迭代到达标或轮数用尽
# ---------------------------------------------------------------------------

CRITIC_PROMPT = """你是严格的评审。针对目标检查下面的草稿，找出具体问题。
只输出 JSON：{{"score": 0-10 的整数, "issues": ["可执行的修改项", ...]}}
没有问题就给高分并让 issues 为空数组。

目标：{goal}
草稿：{draft}
"""

REVISE_PROMPT = """根据评审意见修改草稿，保持事实不变，只补必要内容。
只输出修改后的正文，不要解释。

目标：{goal}
草稿：{draft}
评审意见：{issues}
"""


@dataclass
class ReflectionRound:
    draft: str
    score: int
    issues: List[str]


@dataclass
class ReflectionResult:
    draft: str
    rounds: List[ReflectionRound] = field(default_factory=list)

    @property
    def improved(self) -> bool:
        return len(self.rounds) > 0 and self.rounds[-1].score > self.rounds[0].score


class ReflectiveWriter:
    """Actor 产出 → Critic 打分 → 达标即停，否则按意见修订。"""

    def __init__(
        self,
        actor: Callable[[str], str],
        critic: Callable[[str], str],
        max_rounds: int = 2,
        threshold: int = 8,
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.max_rounds = max_rounds
        self.threshold = threshold

    def write(self, goal: str) -> ReflectionResult:
        draft = self.actor(goal)
        result = ReflectionResult(draft=draft)

        for _ in range(self.max_rounds):
            feedback = json.loads(
                self.critic(CRITIC_PROMPT.format(goal=goal, draft=draft))
            )
            score = int(feedback.get("score", 0))
            issues = [str(i) for i in feedback.get("issues") or []]
            result.rounds.append(
                ReflectionRound(draft=draft, score=score, issues=issues)
            )

            if score >= self.threshold or not issues:
                break
            draft = self.actor(
                REVISE_PROMPT.format(
                    goal=goal, draft=draft, issues="\n".join(f"- {i}" for i in issues)
                )
            )

        result.draft = draft
        return result


# ---------------------------------------------------------------------------
# 4. 三层记忆：窗口 + 摘要 + 关键字召回
# ---------------------------------------------------------------------------


class ConversationMemory:
    """短期窗口 + 早期摘要 + 按需召回，演示「上下文预算分配」。"""

    def __init__(self, window: int = 3) -> None:
        self.window = window
        self.turns: List[Tuple[str, str]] = []

    def add(self, role: str, text: str) -> None:
        self.turns.append((role, text))

    def summary(self) -> str:
        """只压窗口之外的早期轮次，每轮取首句——数字类细节应另行结构化保留。"""
        old = self.turns[: -self.window] if len(self.turns) > self.window else []
        points = []
        for role, text in old:
            head = re.split(r"[。！？\n]", text)[0].strip()
            if head:
                points.append(f"{role}:{head}")
        return "；".join(points)

    def relevant(self, query: str, top_k: int = 2) -> List[Tuple[str, str]]:
        """关键字重叠召回（生产环境换成向量检索，见 docs/rag/）。"""
        query_chars = set(query)
        scored = []
        for index, (role, text) in enumerate(self.turns):
            overlap = len(query_chars & set(text))
            if overlap:
                scored.append((overlap, index, role, text))
        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [(role, text) for _, _, role, text in scored[:top_k]]

    def build_context(self, query: str) -> str:
        parts = []
        summary = self.summary()
        if summary:
            parts.append(f"[早期摘要] {summary}")
        recalled = self.relevant(query)
        if recalled:
            parts.append("[相关记忆] " + " | ".join(f"{r}:{t}" for r, t in recalled))
        recent = self.turns[-self.window :]
        if recent:
            parts.append("[最近对话] " + " | ".join(f"{r}:{t}" for r, t in recent))
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# 5. 演示
# ---------------------------------------------------------------------------

GOAL = "算出一个审计项目调整后的总工时，并说明审计报告保存期限"

PLAN_JSON = json.dumps(
    [
        "用 calculator 计算每天 9 小时、共 3 天的总工时",
        "用 knowledge_base 查审计报告保存期限",
    ],
    ensure_ascii=False,
)
REPLAN_JSON = json.dumps(
    ["直接根据已知监管口径给出保存期限（知识库不可用）"], ensure_ascii=False
)

EXEC_REPLIES = [
    '{"tool": "calculator", "args": {"expression": "(7+2)*3"}}',
    '{"blocked": "知识库连接超时"}',
]
EXEC_REPLIES_AFTER_REPLAN = [
    '{"result": "审计报告及工作底稿至少保存 10 年（监管要求）"}'
]

DRAFT_V1 = "总工时 27 小时，审计报告保存 10 年。"
DRAFT_V2 = "总工时 27 小时（每天 9 小时 × 3 天）；审计报告及工作底稿自签发之日起至少保存 10 年。"

CRITIC_1 = '{"score": 5, "issues": ["缺少工时计算过程", "未说明保存期限的起算点"]}'
CRITIC_2 = '{"score": 9, "issues": []}'


def demo() -> None:
    tools = build_default_tools()

    print("=== 1. Plan-and-Execute（含一次 replan）===")
    agent = PlanAndExecuteAgent(
        planner=ScriptedLLM([PLAN_JSON, REPLAN_JSON]),
        executor=ScriptedLLM(EXEC_REPLIES + EXEC_REPLIES_AFTER_REPLAN),
        tools=tools,
    )
    run = agent.run(GOAL)
    for version, plan in enumerate(run.plans, start=1):
        print(f"  计划 v{version}: {plan}")
    for outcome in run.outcomes:
        status = f"受阻({outcome.blocked})" if outcome.blocked else outcome.observation
        print(f"  - {outcome.task} → {status}")
    print(f"  重规划 {run.replans} 次")
    print(f"  综合答案: {run.answer}")

    print("\n=== 2. Reflection（草稿 → 批评 → 修订）===")
    writer = ReflectiveWriter(
        actor=ScriptedLLM([DRAFT_V1, DRAFT_V2]),
        critic=ScriptedLLM([CRITIC_1, CRITIC_2]),
    )
    reflection = writer.write(GOAL)
    for index, item in enumerate(reflection.rounds, start=1):
        print(f"  第 {index} 轮评分 {item.score}，问题: {item.issues}")
    print(f"  最终稿: {reflection.draft}")
    print(f"  是否提升: {reflection.improved}")

    print("\n=== 3. 三层记忆（窗口 + 摘要 + 召回）===")
    memory = ConversationMemory(window=2)
    memory.add("user", "我是审计一部的，报表口径统一用 IFRS。")
    memory.add("assistant", "已记录：IFRS 口径。")
    memory.add("user", "上一个项目预算 120 万，工期 3 个月。")
    memory.add("assistant", "收到，预算 120 万。")
    memory.add("user", "这次项目按同样的口径做预算。")
    print(memory.build_context("报表口径用哪个标准？"))


if __name__ == "__main__":
    demo()
