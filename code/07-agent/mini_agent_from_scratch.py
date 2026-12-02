"""
迷你 ReAct Agent：从零实现（纯标准库，零 API Key）
--------------------------------------------------
对应文档：docs/agent/react.md、tool-calling.md
对应伪代码：pseudocode/agent/react_loop.md、tool_calling.md

运行：python mini_agent_from_scratch.py
依赖：无（仅标准库）

说明：LLM 用脚本模型 ScriptedLLM 代替——它按顺序返回预设的 Thought/Action 文本，
      从而让 ReAct 循环在离线、可复现的条件下完整跑通。
      生产环境把 ScriptedLLM 换成真实模型调用（OpenAI / Anthropic / 本地 vLLM）即可，
      循环、解析、工具执行、轨迹记录这些「Agent 骨架」完全不用改。
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# 1. 工具层：声明 + 注册 + 安全执行
# ---------------------------------------------------------------------------


@dataclass
class ToolSpec:
    """一个工具的完整声明。description 直接进 prompt，写得含糊模型就会选错。"""

    name: str
    description: str
    func: Callable[..., Any]
    params: Dict[str, str] = field(default_factory=dict)

    def signature(self) -> str:
        args = ", ".join(f"{k}: {v}" for k, v in self.params.items())
        return f"- {self.name}({args}): {self.description}"


class ToolRegistry:
    """工具注册表：负责渲染工具清单、分发调用、把异常转成 Observation。"""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"工具重复注册：{spec.name}")
        self._tools[spec.name] = spec
        return spec

    def tool(
        self, name: str, description: str, params: Optional[Dict[str, str]] = None
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """装饰器写法：@registry.tool("calculator", "计算算术表达式", {"expression": "…"})"""

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self.register(
                ToolSpec(
                    name=name, description=description, func=func, params=params or {}
                )
            )
            return func

        return decorator

    def names(self) -> List[str]:
        return list(self._tools)

    def describe(self) -> str:
        return "\n".join(spec.signature() for spec in self._tools.values())

    def call(self, name: str, args: Dict[str, Any]) -> str:
        """执行工具。任何错误都返回字符串而不是抛异常——坏消息也是 Observation。"""
        spec = self._tools.get(name)
        if spec is None:
            return f"错误：未知工具 {name}（可用：{', '.join(self.names())}）"

        params = dict(args or {})
        # 模型常把单参数工具写成 Action Input: 2+3*4，这里兜底成 {"expression": "2+3*4"}
        if set(params) == {"_raw"} and len(spec.params) == 1:
            params = {next(iter(spec.params)): params["_raw"]}

        missing = [p for p in spec.params if p not in params]
        if missing:
            return f"错误：缺少参数 {missing}，期望格式 {spec.signature()}"

        try:
            result = spec.func(**params)
        except TypeError as exc:  # 参数名/个数不对
            return f"错误：参数不匹配（{exc}），期望格式 {spec.signature()}"
        except Exception as exc:  # noqa: BLE001 - 教学实现：所有异常都降级成观测
            return f"错误：{type(exc).__name__}: {exc}"
        return (
            result
            if isinstance(result, str)
            else json.dumps(result, ensure_ascii=False)
        )


# ---------------------------------------------------------------------------
# 2. 协议层：把模型输出解析成「动作」或「最终答案」
# ---------------------------------------------------------------------------

_THOUGHT_RE = re.compile(
    r"Thought\s*[:：]\s*(.*?)(?=\n\s*(?:Action|Final Answer)\s*[:：]|\Z)", re.S
)
_ACTION_RE = re.compile(r"Action\s*[:：]\s*([^\n]+)")
_INPUT_RE = re.compile(
    r"Action Input\s*[:：]\s*(.*?)(?=\n\s*(?:Observation|Thought|Final Answer)\s*[:：]|\Z)",
    re.S,
)
_FINAL_RE = re.compile(r"Final Answer\s*[:：]\s*(.+)", re.S)


@dataclass
class ParsedStep:
    """一步解析结果：要么是工具调用，要么是最终答案（二者互斥）。"""

    thought: str = ""
    tool: Optional[str] = None
    tool_input: Dict[str, Any] = field(default_factory=dict)
    final_answer: Optional[str] = None

    @property
    def is_final(self) -> bool:
        return self.final_answer is not None


def _parse_args(raw: str) -> Dict[str, Any]:
    """先按 JSON 解析；失败则当成单参数的裸文本（_raw 由 registry 兜底改名）。"""
    raw = raw.strip()
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {"_raw": raw}
    if isinstance(value, dict):
        return value
    return {"_raw": value}


def parse_step(text: str) -> ParsedStep:
    """解析模型输出。格式不合规时抛 ValueError，由调用方转成 Observation 重试。"""
    if not text or not text.strip():
        raise ValueError("模型输出为空")

    thought = ""
    match = _THOUGHT_RE.search(text)
    if match:
        thought = match.group(1).strip()

    final = _FINAL_RE.search(text)
    if final:
        return ParsedStep(thought=thought, final_answer=final.group(1).strip())

    action = _ACTION_RE.search(text)
    if not action:
        raise ValueError(f"缺少 Action 或 Final Answer：{text[:80]!r}")

    input_match = _INPUT_RE.search(text)
    args = _parse_args(input_match.group(1)) if input_match else {}
    return ParsedStep(thought=thought, tool=action.group(1).strip(), tool_input=args)


# ---------------------------------------------------------------------------
# 3. 循环层：ReAct 主循环
# ---------------------------------------------------------------------------

REACT_SYSTEM_PROMPT = """你是一个能调用工具的智能助手，必须严格按下面格式逐块输出：

Thought: 当前的推理，说明为什么这么做
Action: 工具名，必须是 [{tool_names}] 之一
Action Input: 工具参数的 JSON

（外部执行器会返回 Observation，你据此继续下一轮 Thought）

当信息足够时，改用：
Thought: 已获得足够信息
Final Answer: 给用户的最终答案

# 可用工具
{tool_description}
"""


@dataclass
class AgentStep:
    """轨迹中的一步，用于复盘「第几步跑偏」。"""

    index: int
    thought: str
    tool: str
    tool_input: Dict[str, Any]
    observation: str


@dataclass
class AgentResult:
    answer: str
    steps: List[AgentStep] = field(default_factory=list)
    stopped_reason: str = "final_answer"
    scratchpad: str = ""

    @property
    def ok(self) -> bool:
        return self.stopped_reason == "final_answer" and bool(self.answer)


class ReActAgent:
    """最小可用的 ReAct 循环：提示 → 生成 → 解析 → 执行 → 回填 → 再来一轮。"""

    def __init__(
        self,
        llm: Callable[[str], str],
        tools: ToolRegistry,
        max_steps: int = 6,
        observation_limit: int = 400,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.observation_limit = observation_limit
        self.system_prompt = REACT_SYSTEM_PROMPT.format(
            tool_names=", ".join(tools.names()),
            tool_description=tools.describe(),
        )

    def build_prompt(self, question: str, scratchpad: str) -> str:
        return f"{self.system_prompt}\n\nQuestion: {question}\n{scratchpad}"

    def _truncate(self, text: str) -> str:
        if len(text) <= self.observation_limit:
            return text
        return text[: self.observation_limit] + "...(已截断)"

    def run(self, question: str) -> AgentResult:
        steps: List[AgentStep] = []
        scratchpad = ""

        for index in range(1, self.max_steps + 1):
            raw = self.llm(self.build_prompt(question, scratchpad))

            try:
                parsed = parse_step(raw)
            except ValueError as exc:
                # 协议错误不崩：把错误当 Observation 喂回去，让模型自我修正
                scratchpad += f"Observation: 格式错误（{exc}），请严格按协议重写。\n"
                continue

            if parsed.is_final:
                return AgentResult(
                    answer=parsed.final_answer or "",
                    steps=steps,
                    stopped_reason="final_answer",
                    scratchpad=scratchpad,
                )

            observation = self._truncate(
                self.tools.call(parsed.tool or "", parsed.tool_input)
            )
            steps.append(
                AgentStep(
                    index=index,
                    thought=parsed.thought,
                    tool=parsed.tool or "",
                    tool_input=parsed.tool_input,
                    observation=observation,
                )
            )
            scratchpad += (
                f"Thought: {parsed.thought}\n"
                f"Action: {parsed.tool}\n"
                f"Action Input: {json.dumps(parsed.tool_input, ensure_ascii=False)}\n"
                f"Observation: {observation}\n"
            )

        return AgentResult(
            answer="", steps=steps, stopped_reason="max_steps", scratchpad=scratchpad
        )


# ---------------------------------------------------------------------------
# 4. 演示层：脚本模型 + 两个真实工具
# ---------------------------------------------------------------------------


class ScriptedLLM:
    """离线「假模型」：按顺序吐出预设回复，把 Agent 骨架变成可测试的确定性程序。

    真实场景替换为：
        def llm(prompt: str) -> str: return client.chat(prompt).text
    """

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.calls = 0
        self.prompts: List[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.calls >= len(self.replies):
            raise RuntimeError("脚本回复已用尽：真实场景下模型会继续生成")
        reply = self.replies[self.calls]
        self.calls += 1
        return reply


_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


def _eval_node(node: ast.AST) -> float:
    """受限求值：只允许四则运算与数字，杜绝 eval() 的任意代码执行风险。"""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, _ALLOWED_BINOPS):
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return left % right
        return left**right
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, _ALLOWED_UNARYOPS):
        operand = _eval_node(node.operand)
        return operand if isinstance(node.op, ast.UAdd) else -operand
    raise ValueError("只支持数字与 + - * / // % ** 运算")


def safe_calculate(expression: str) -> str:
    """安全计算算术表达式（AST 白名单，不使用 eval）。"""
    tree = ast.parse(expression, mode="eval")
    value = _eval_node(tree)
    return str(int(value)) if float(value).is_integer() else f"{value:.4f}"


KB: Dict[str, str] = {
    "审计报告保存期限": "审计报告及工作底稿自签发之日起至少保存 10 年（监管要求）。",
    "审计证据充分性": "审计证据需同时满足充分性与适当性，来源应可追溯至原始凭证。",
    "重要性水平": "重要性水平通常按营业收入或资产总额的 0.5%~1% 确定。",
}


def search_knowledge_base(query: str) -> str:
    """极简知识库检索：按字符重叠度找最相关条目（生产环境换成向量检索）。"""
    best, best_score = "", 0
    for key, value in KB.items():
        score = len(set(query) & set(key))
        if score > best_score:
            best, best_score = value, score
    return best or "未找到相关条目"


def build_default_tools() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="calculator",
            description="计算算术表达式，支持 + - * / // % ** 与括号",
            func=safe_calculate,
            params={"expression": "要计算的表达式字符串，如 (7+2)*3"},
        )
    )
    registry.register(
        ToolSpec(
            name="knowledge_base",
            description="查询审计知识库，返回监管口径与术语解释",
            func=search_knowledge_base,
            params={"query": "要查询的关键词"},
        )
    )
    return registry


SCRIPTED_TRAJECTORY = [
    "Thought: 需要先算出总工时，每天 (7+2) 小时，共 3 天。\n"
    "Action: calculator\n"
    'Action Input: {"expression": "(7+2)*3"}',
    "Thought: 工时是 27 小时。还要确认审计报告保存期限。\n"
    "Action: knowledge_base\n"
    'Action Input: {"query": "审计报告保存期限"}',
    "Thought: 两个信息都齐了。\n"
    "Final Answer: 总工时 27 小时；审计报告及工作底稿至少保存 10 年。",
]


def demo() -> None:
    tools = build_default_tools()
    agent = ReActAgent(ScriptedLLM(SCRIPTED_TRAJECTORY), tools, max_steps=5)

    question = (
        "项目 3 天、每天 7 小时，若每天多加班 2 小时总工时多少？审计报告要保存多久？"
    )
    result = agent.run(question)

    print(f"问题: {question}\n")
    for step in result.steps:
        print(f"[步骤 {step.index}] Action: {step.tool} {step.tool_input}")
        print(f"  Thought    : {step.thought}")
        print(f"  Observation: {step.observation}")
    print(f"\n最终答案: {result.answer}")
    print(f"停止原因: {result.stopped_reason} | 工具调用 {len(result.steps)} 次")

    # 演示错误处理：未知工具不会崩，而是降级成 Observation
    print("\n--- 错误处理演示 ---")
    broken = ReActAgent(
        ScriptedLLM(
            [
                'Thought: 随便调一个不存在的工具\nAction: web_search\nAction Input: {"q": "x"}',
                "Thought: 换个方式\nFinal Answer: 已降级处理，未调用外部网络。",
            ]
        ),
        tools,
    )
    broken_result = broken.run("测试未知工具")
    print(f"第一个 Observation: {broken_result.steps[0].observation}")
    print(f"最终答案: {broken_result.answer}")


if __name__ == "__main__":
    demo()
