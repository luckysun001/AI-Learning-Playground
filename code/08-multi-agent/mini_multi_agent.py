"""
迷你多智能体：黑板 + 角色 + 流水线 + 中心调度（纯标准库，零 API Key）
------------------------------------------------------------------
对应文档：docs/multi-agent/orchestration-patterns.md、role-design.md、communication.md
对应伪代码：pseudocode/multi-agent/orchestration.md、message_protocol.md

运行：python mini_multi_agent.py
依赖：无（仅标准库）

说明：与 07-agent 的单智能体对照，这里演示「角色上下文隔离 + 黑板共享状态」。
      LLM 仍用脚本模型 ScriptedLLM（按顺序返回预设输出），因此全流程离线、可复现。
      本文件自带一份 ScriptedLLM，是为了让每个教学目录自包含、可单独拷贝运行。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# 1. 通信层：消息 + 黑板（只追加，按 recipient/type 投影）
# ---------------------------------------------------------------------------


@dataclass
class Message:
    id: str
    sender: str
    recipient: str
    type: str  # task / result / critique / vote / error
    payload: Dict[str, Any] = field(default_factory=dict)
    ref: Optional[str] = None  # 回应哪条消息，用于回溯因果链

    def brief(self, limit: int = 160) -> str:
        text = json.dumps(self.payload, ensure_ascii=False)
        if len(text) > limit:
            text = text[:limit] + "…"
        return f"[{self.sender}→{self.recipient}/{self.type}] {text}"


class Blackboard:
    """只追加的消息黑板。所有角色共享它，但只投影与自己相关的部分。"""

    def __init__(self) -> None:
        self.messages: List[Message] = []
        self._seq = 0

    def post(
        self,
        sender: str,
        recipient: str,
        type: str,
        payload: Optional[Dict[str, Any]] = None,
        ref: Optional[str] = None,
    ) -> Message:
        self._seq += 1
        msg = Message(
            id=f"m{self._seq}",
            sender=sender,
            recipient=recipient,
            type=type,
            payload=dict(payload or {}),
            ref=ref,
        )
        self.messages.append(msg)
        return msg

    def get(self, msg_id: str) -> Optional[Message]:
        for msg in self.messages:
            if msg.id == msg_id:
                return msg
        return None

    def read(
        self,
        recipient: Optional[str] = None,
        types: Optional[Sequence[str]] = None,
        budget: Optional[int] = None,
    ) -> List[Message]:
        """按收件人/类型过滤，只保留最近 budget 条——这是控制上下文的关键。"""
        view = [
            msg
            for msg in self.messages
            if (recipient is None or msg.recipient in (recipient, "*"))
            and (types is None or msg.type in types)
        ]
        if budget is not None and len(view) > budget:
            view = view[-budget:]
        return view

    def trace(self, msg_id: str) -> List[Message]:
        """沿 ref 链回溯，得到「这条结论基于什么」的完整因果链。"""
        chain: List[Message] = []
        current = self.get(msg_id)
        while current is not None:
            chain.append(current)
            current = self.get(current.ref) if current.ref else None
        return list(reversed(chain))

    def transcript(self, limit: Optional[int] = None) -> str:
        msgs = self.messages[-limit:] if limit else self.messages
        return "\n".join(msg.brief() for msg in msgs)


# ---------------------------------------------------------------------------
# 2. 角色层：职责契约 + 上下文隔离 + 工具权限
# ---------------------------------------------------------------------------


class ScriptedLLM:
    """离线脚本模型：按顺序返回预设输出（与 07-agent 中同名类语义一致）。"""

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.calls = 0
        self.prompts: List[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.calls >= len(self.replies):
            raise RuntimeError("脚本回复已用尽")
        reply = self.replies[self.calls]
        self.calls += 1
        return reply


class Role:
    """一个动词化角色：只做一件事，有明确输出契约，工具权限最小化。"""

    def __init__(
        self,
        name: str,
        system: str,
        llm: Callable[[str], str],
        output_contract: str = "",
        tools: Optional[Any] = None,  # ToolRegistry（来自 07-agent）或 None
    ) -> None:
        self.name = name
        self.system = system
        self.llm = llm
        self.output_contract = output_contract
        self.tools = tools

    @property
    def tool_names(self) -> List[str]:
        return self.tools.names() if self.tools is not None else []

    def build_prompt(self, task: str, context: Sequence[Message] = ()) -> str:
        parts = [f"# 角色：{self.name}", self.system]
        if self.output_contract:
            parts.append(f"# 输出契约\n{self.output_contract}")
        if self.tool_names:
            parts.append("# 可用工具（仅限以下）\n" + ", ".join(self.tool_names))
        if context:
            parts.append("# 上下文\n" + "\n".join(msg.brief() for msg in context))
        parts.append(f"# 任务\n{task}")
        return "\n\n".join(parts)

    def call_tool(self, name: str, args: Optional[Dict[str, Any]] = None) -> str:
        """工具权限隔离：不在本角色白名单里的工具一律拒绝。"""
        if name not in self.tool_names:
            return f"错误：角色 {self.name} 无权调用工具 {name}"
        if self.tools is None:
            return f"错误：角色 {self.name} 未挂载工具注册表"
        return self.tools.call(name, args or {})

    def handle(self, task: str, context: Sequence[Message] = ()) -> Dict[str, Any]:
        prompt = self.build_prompt(task, context)
        try:
            raw = self.llm(prompt)
        except Exception as exc:  # noqa: BLE001 - 失败要成为可上报的消息
            return {"role": self.name, "error": f"{type(exc).__name__}: {exc}"}
        return {"role": self.name, "content": raw.strip()}


# ---------------------------------------------------------------------------
# 3. 拓扑 A：流水线（严格顺序，逐级传递）
# ---------------------------------------------------------------------------


@dataclass
class Stage:
    role: str
    template: str = "{input}"  # 用 {input} 占位上一阶段的产物


@dataclass
class PipelineResult:
    output: str
    steps: List[Dict[str, str]] = field(default_factory=list)
    stop_reason: str = "done"


class Pipeline:
    """A → B → C：适合阶段清晰的加工，但上游错误会一路传到底。"""

    def __init__(self, board: Blackboard, workers: Dict[str, Role]) -> None:
        self.board = board
        self.workers = workers

    def run(self, stages: Sequence[Stage], goal: str) -> PipelineResult:
        payload = goal
        steps: List[Dict[str, str]] = []

        for stage in stages:
            role = self.workers.get(stage.role)
            if role is None:
                return PipelineResult(
                    output=payload,
                    steps=steps,
                    stop_reason=f"unknown_role:{stage.role}",
                )

            task = stage.template.replace("{input}", payload)
            msg = self.board.post("pipeline", stage.role, "task", {"task": task})
            outcome = role.handle(
                task, self.board.read(recipient=stage.role, types=("task",))
            )

            if "error" in outcome:
                self.board.post(
                    stage.role, "*", "error", {"error": outcome["error"]}, ref=msg.id
                )
                return PipelineResult(output=payload, steps=steps, stop_reason="error")

            payload = outcome["content"]
            steps.append({"role": stage.role, "output": payload})
            self.board.post(stage.role, "*", "result", {"content": payload}, ref=msg.id)

        return PipelineResult(output=payload, steps=steps)


# ---------------------------------------------------------------------------
# 4. 拓扑 B：中心调度（分解 → 拓扑分层 → 派发 → 汇总）
# ---------------------------------------------------------------------------


@dataclass
class TaskSpec:
    id: int
    role: str
    task: str
    depends_on: List[int] = field(default_factory=list)


@dataclass
class OrchestrationResult:
    answer: str
    tasks: List[TaskSpec] = field(default_factory=list)
    waves: List[List[TaskSpec]] = field(default_factory=list)
    errors: List[Dict[str, Any]] = field(default_factory=list)
    board: Optional[Blackboard] = None


def parse_tasks(text: str) -> List[TaskSpec]:
    """解析调度者的分解结果：JSON 数组，每项含 id/role/task/depends_on。"""
    try:
        data: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"计划不是合法 JSON：{text[:60]!r}") from exc
    if isinstance(data, dict):
        data = data.get("tasks")
    if not isinstance(data, list) or not data:
        raise ValueError("计划为空")

    tasks: List[TaskSpec] = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 个子任务不是对象")
        role = str(item.get("role", "")).strip()
        task = str(item.get("task", "")).strip()
        if not role or not task:
            raise ValueError(f"第 {index} 个子任务缺少 role 或 task")
        deps = item.get("depends_on") or []
        if not isinstance(deps, list):
            raise ValueError(f"第 {index} 个子任务的 depends_on 必须是数组")
        tasks.append(
            TaskSpec(
                id=int(item.get("id", index)),
                role=role,
                task=task,
                depends_on=[int(d) for d in deps],
            )
        )
    return tasks


def topo_waves(tasks: Sequence[TaskSpec]) -> List[List[TaskSpec]]:
    """Kahn 分层：同一层的子任务彼此无依赖，可并发执行。"""
    ids = {task.id for task in tasks}
    if len(ids) != len(tasks):
        raise ValueError("子任务 id 重复")

    pending = {task.id: set(task.depends_on) for task in tasks}
    for task in tasks:
        unknown = pending[task.id] - ids
        if unknown:
            raise ValueError(f"任务 {task.id} 依赖不存在的任务 {sorted(unknown)}")

    waves: List[List[TaskSpec]] = []
    done: set = set()
    while pending:
        wave = [
            task
            for task in tasks
            if task.id in pending and not (pending[task.id] - done)
        ]
        if not wave:
            raise ValueError("任务依赖存在环，无法分层")
        waves.append(wave)
        for task in wave:
            done.add(task.id)
            pending.pop(task.id)
    return waves


class Orchestrator:
    """只负责分解、派发、汇总——它自己不下场干活，否则会忘记派发。"""

    def __init__(
        self,
        board: Blackboard,
        planner: Callable[[str], str],
        workers: Dict[str, Role],
        synthesizer: Optional[Role] = None,
    ) -> None:
        self.board = board
        self.planner = planner
        self.workers = workers
        self.synthesizer = synthesizer
        self.name = "orchestrator"

    def plan(self, goal: str) -> List[TaskSpec]:
        prompt = (
            "把目标拆成子任务，只输出 JSON 数组，元素为 "
            '{"id": 1, "role": "角色名", "task": "...", "depends_on": []}。\n'
            f"可用角色：{', '.join(self.workers)}\n目标：{goal}"
        )
        tasks = parse_tasks(self.planner(prompt))
        unknown = [t.role for t in tasks if t.role not in self.workers]
        if unknown:
            raise ValueError(f"计划引用了不存在的角色：{sorted(set(unknown))}")
        return tasks

    def run(self, goal: str) -> OrchestrationResult:
        tasks = self.plan(goal)
        waves = topo_waves(tasks)
        results: Dict[int, str] = {}
        errors: List[Dict[str, Any]] = []

        for wave in waves:
            for item in wave:
                failed = [dep for dep in item.depends_on if dep not in results]
                if failed:
                    errors.append(
                        {"task": item.id, "error": f"上游任务 {failed} 未成功，跳过"}
                    )
                    continue

                msg = self.board.post(
                    self.name,
                    item.role,
                    "task",
                    {"task_id": item.id, "task": item.task},
                )
                context = self.board.read(recipient=item.role, types=("task",))
                outcome = self.workers[item.role].handle(item.task, context)

                if "error" in outcome:
                    errors.append({"task": item.id, "error": outcome["error"]})
                    self.board.post(
                        item.role,
                        "*",
                        "error",
                        {"task_id": item.id, "error": outcome["error"]},
                        ref=msg.id,
                    )
                    continue

                results[item.id] = outcome["content"]
                self.board.post(
                    item.role,
                    "*",
                    "result",
                    {"task_id": item.id, "content": outcome["content"]},
                    ref=msg.id,
                )

        answer = self.synthesize(goal, tasks, results)
        return OrchestrationResult(
            answer=answer, tasks=tasks, waves=waves, errors=errors, board=self.board
        )

    def synthesize(
        self, goal: str, tasks: Sequence[TaskSpec], results: Dict[int, str]
    ) -> str:
        by_id = {task.id: task for task in tasks}
        table = "\n".join(
            f"- 任务{tid}（{by_id[tid].role}）: {results[tid]}"
            for tid in sorted(results)
        )
        if self.synthesizer is None:
            return table or "（无产出）"
        outcome = self.synthesizer.handle(
            f"目标：{goal}\n各角色产出：\n{table}\n请汇总成最终答案，不要新增事实。"
        )
        return outcome.get("content", "") or f"（汇总失败：{outcome.get('error', '')}）"


# ---------------------------------------------------------------------------
# 5. 演示：同一套原语，两种拓扑
# ---------------------------------------------------------------------------

GOAL = "为审计报告写一段『数据完整性』小结，要求 3 句话且只基于给定事实"

RESEARCH = "事实：本期抽查 120 笔凭证，其中 3 笔缺少验收单；系统日志完整率 99.2%。"
DRAFT = (
    "本期抽查 120 笔凭证，发现 3 笔缺少验收单，占比 2.5%；系统日志完整率 99.2%，"
    "整体数据完整性可控，建议补充验收单并复核日志缺口。"
)
REVIEW = "审校通过：数字与事实一致，未发现夸大表述。"


def build_roles() -> Dict[str, Role]:
    return {
        "researcher": Role(
            name="researcher",
            system="你只负责从给定材料中提取事实，不做推断，不写结论。",
            llm=ScriptedLLM([RESEARCH]),
            output_contract='{"facts": ["..."]}',
        ),
        "writer": Role(
            name="writer",
            system="你只负责把事实写成通顺小结，禁止新增事实。",
            llm=ScriptedLLM([DRAFT]),
            output_contract="纯文本，不超过 3 句",
        ),
        "reviewer": Role(
            name="reviewer",
            system="你只负责核对数字与事实是否一致，指出问题，不改写全文。",
            llm=ScriptedLLM([REVIEW]),
            output_contract='{"issues": []}',
        ),
        "synthesizer": Role(
            name="synthesizer",
            system="你只负责把各角色产出汇总成最终答案。",
            llm=ScriptedLLM([DRAFT]),
            output_contract="纯文本",
        ),
    }


def demo_pipeline() -> None:
    board = Blackboard()
    roles = build_roles()  # 每个演示用全新的脚本模型，避免回复被上一次耗尽
    pipeline = Pipeline(board, roles)
    result = pipeline.run(
        [
            Stage("researcher", "从材料中提取事实：{input}"),
            Stage("writer", "基于以下事实写 3 句小结：{input}"),
            Stage("reviewer", "审校以下文本：{input}"),
        ],
        GOAL,
    )

    print("=== 拓扑 A：流水线 ===")
    for index, step in enumerate(result.steps, start=1):
        print(f"  [{index}] {step['role']}: {step['output'][:60]}…")
    print(f"  终止原因: {result.stop_reason}")


def demo_orchestrator() -> None:
    board = Blackboard()
    roles = build_roles()
    planner = ScriptedLLM(
        [
            json.dumps(
                [
                    {"id": 1, "role": "researcher", "task": "提取数据完整性事实"},
                    {
                        "id": 2,
                        "role": "writer",
                        "task": "写 3 句小结",
                        "depends_on": [1],
                    },
                    {
                        "id": 3,
                        "role": "reviewer",
                        "task": "审校小结",
                        "depends_on": [2],
                    },
                ],
                ensure_ascii=False,
            )
        ]
    )
    orchestrator = Orchestrator(board, planner, roles, synthesizer=roles["synthesizer"])
    result = orchestrator.run(GOAL)

    print("\n=== 拓扑 B：中心调度 ===")
    for index, wave in enumerate(result.waves, start=1):
        print(f"  第 {index} 层: {[t.role for t in wave]}")
    print(f"  子任务 {len(result.tasks)} 个，失败 {len(result.errors)} 个")
    print(f"  最终答案: {result.answer[:70]}…")

    board = result.board
    last = board.messages[-1] if board and board.messages else None
    if last is not None and board is not None:
        print(f"  因果链长度: {len(board.trace(last.id))}")


if __name__ == "__main__":
    demo_pipeline()
    demo_orchestrator()
