"""
最小 MCP（Model Context Protocol）实现：从零跑通一个工具服务器（纯标准库，零 API Key）
--------------------------------------------------------------------------------------
对应文档：docs/agent/mcp.md
对应伪代码：pseudocode/agent/mcp.md

运行：python mini_mcp_from_scratch.py
依赖：无（仅标准库）

说明：MCP 的本质并不神秘——它是「宿主与工具服务器之间的一套 JSON-RPC 2.0 约定」。
      本脚本把协议最小的三段闭环完整实现出来：
        1) 消息层：JSON-RPC 2.0 的 request / response / notification；
        2) 传输层：换行分隔的 stdio 帧（一行一条 JSON），可换成 HTTP/SSE 而不动上层；
        3) 应用层：initialize 握手 + tools/list 列工具 + tools/call 执行工具。
      真实 MCP SDK（如 mcp Python SDK / TypeScript SDK）做的事情就是这三层的工程化，
      加上资源（resources）、提示（prompts）、进度与取消等能力。理解了这个最小闭环，
      再看 SDK 源码就不会觉得它是黑盒。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, TextIO, Tuple

# ---------------------------------------------------------------------------
# 1. 消息层：JSON-RPC 2.0 的最小数据结构
# ---------------------------------------------------------------------------

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


@dataclass
class RpcRequest:
    """一条 JSON-RPC 请求：method + params + id。"""

    method: str
    params: Dict[str, Any] = field(default_factory=dict)
    id: Optional[int] = None  # None 表示通知（response 不回 id）

    def to_wire(self) -> str:
        msg: Dict[str, Any] = {"jsonrpc": "2.0", "method": self.method}
        if self.params:
            msg["params"] = self.params
        if self.id is not None:
            msg["id"] = self.id
        return json.dumps(msg, ensure_ascii=False)


@dataclass
class RpcResponse:
    """一条 JSON-RPC 响应：result 或 error 二选一。"""

    id: Optional[int]
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None

    def to_wire(self) -> str:
        msg: Dict[str, Any] = {"jsonrpc": "2.0", "id": self.id}
        if self.error is not None:
            msg["error"] = self.error
        else:
            msg["result"] = self.result or {}
        return json.dumps(msg, ensure_ascii=False)


def parse_request(line: str) -> Tuple[Optional[RpcRequest], Optional[RpcResponse]]:
    """解析一行 JSON 为请求；解析失败返回 (None, 错误响应)。"""
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return None, RpcResponse(
            id=None, error={"code": PARSE_ERROR, "message": "Parse error"}
        )
    if (
        not isinstance(data, dict)
        or data.get("jsonrpc") != "2.0"
        or "method" not in data
    ):
        return None, RpcResponse(
            id=data.get("id") if isinstance(data, dict) else None,
            error={"code": INVALID_REQUEST, "message": "Invalid Request"},
        )
    request = RpcRequest(
        method=str(data["method"]),
        params=data.get("params") or {},
        id=data.get("id"),
    )
    return request, None


# ---------------------------------------------------------------------------
# 2. 应用层：工具服务器（initialize / tools/list / tools/call）
# ---------------------------------------------------------------------------


@dataclass
class Tool:
    """一个可被 MCP 宿主发现并调用的工具。description 直接进工具清单。"""

    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Callable[..., Any]


class ToolServer:
    """最小 MCP Server：把方法名映射到处理函数，返回 JSON-RPC 响应。"""

    def __init__(self, server_name: str = "mini-mcp-demo") -> None:
        self.server_name = server_name
        self._tools: Dict[str, Tool] = {}
        self.initialized = False

    def add_tool(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def handle(self, request: RpcRequest) -> RpcResponse:
        """分发一条请求。未知方法返回 METHOD_NOT_FOUND，工具异常转成 isError 结果。"""
        method = request.method
        if method == "initialize":
            self.initialized = True
            return RpcResponse(
                id=request.id,
                result={
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": self.server_name, "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            )
        if method == "tools/list":
            return RpcResponse(
                id=request.id,
                result={
                    "tools": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "inputSchema": t.input_schema,
                        }
                        for t in self._tools.values()
                    ]
                },
            )
        if method == "tools/call":
            return self._call_tool(request)
        return RpcResponse(
            id=request.id,
            error={"code": METHOD_NOT_FOUND, "message": f"未知方法：{method}"},
        )

    def _call_tool(self, request: RpcRequest) -> RpcResponse:
        name = request.params.get("name")
        tool = self._tools.get(str(name)) if name is not None else None
        if tool is None:
            return RpcResponse(
                id=request.id,
                error={"code": INVALID_PARAMS, "message": f"未知工具：{name}"},
            )
        arguments = request.params.get("arguments") or {}
        try:
            value = tool.handler(**arguments)
            content = (
                value
                if isinstance(value, str)
                else json.dumps(value, ensure_ascii=False)
            )
        except Exception as exc:  # noqa: BLE001 - 教学实现：工具异常转成结构化错误结果
            return RpcResponse(
                id=request.id,
                result={
                    "isError": True,
                    "content": f"错误：{type(exc).__name__}: {exc}",
                },
            )
        return RpcResponse(id=request.id, result={"content": content})


# ---------------------------------------------------------------------------
# 3. 传输层：换行分隔的 stdio 帧
# ---------------------------------------------------------------------------


def read_message(stream: TextIO) -> Optional[str]:
    """从流里读一行（一行 = 一条 JSON-RPC 消息）；EOF 返回 None。"""
    line = stream.readline()
    if line == "":
        return None
    return line.rstrip("\n")


def write_message(stream: TextIO, message: str) -> None:
    """写一行并立即刷新，避免宿主端等不到响应。"""
    stream.write(message + "\n")
    stream.flush()


def serve_once(server: ToolServer, line: str) -> Optional[str]:
    """处理一帧：返回要写回的响应字符串；通知（无 id）返回 None。"""
    request, parse_error = parse_request(line)
    if parse_error is not None:
        return parse_error.to_wire()
    assert request is not None
    response = server.handle(request)
    # 通知（id 为 None）不需要响应；initialize 的结果有 id 所以会正常回
    if request.id is None:
        return None
    return response.to_wire()


def run_stdio(server: ToolServer, inp: TextIO, out: TextIO) -> None:
    """stdio 传输循环：逐行读请求，逐行写响应，直到 EOF。"""
    while True:
        line = read_message(inp)
        if line is None:
            break
        if not line.strip():
            continue
        reply = serve_once(server, line)
        if reply is not None:
            write_message(out, reply)


# ---------------------------------------------------------------------------
# 4. 客户端：把「调用工具」编码成 JSON-RPC，再解码响应
# ---------------------------------------------------------------------------


class MiniMcpClient:
    """最小 MCP Client：直接把请求交给 server.handle，等价于走一遍 stdio 往返。"""

    def __init__(self, server: ToolServer) -> None:
        self.server = server
        self._next_id = 1

    def _request(
        self, method: str, params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        request = RpcRequest(method=method, params=params or {}, id=self._next_id)
        self._next_id += 1
        response = self.server.handle(request)
        if response.error is not None:
            raise RuntimeError(f"{method} 失败：{response.error}")
        return response.result or {}

    def initialize(self) -> Dict[str, Any]:
        return self._request("initialize")

    def list_tools(self) -> List[Dict[str, Any]]:
        return list(self._request("tools/list").get("tools", []))

    def call_tool(self, name: str, **arguments: Any) -> Dict[str, Any]:
        return self._request("tools/call", {"name": name, "arguments": arguments})


# ---------------------------------------------------------------------------
# 5. 演示：注册两个工具，跑一遍握手 / 发现 / 调用
# ---------------------------------------------------------------------------


def safe_add(a: int, b: int) -> int:
    """演示工具：整数相加。真实场景这里可以是查数据库、读文件等。"""
    return a + b


def keyword_search(query: str) -> Dict[str, Any]:
    """演示工具：在一个固定小语料里做关键词检索（确定性、离线）。"""
    corpus = [
        "MCP 是 AI 工具的 USB-C 接口",
        "RAG 先检索再生成，降低幻觉",
        "ReAct 让模型交替进行推理与行动",
    ]
    hits = [text for text in corpus if query in text]
    return {"query": query, "hits": hits, "count": len(hits)}


def build_demo_server() -> ToolServer:
    """构造一个带两个示例工具的 MCP Server。"""
    server = ToolServer()
    server.add_tool(
        Tool(
            name="add",
            description="两个整数相加",
            input_schema={
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
            handler=safe_add,
        )
    )
    server.add_tool(
        Tool(
            name="search",
            description="在固定语料里按关键词检索",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            handler=keyword_search,
        )
    )
    return server


def main() -> None:
    """演示完整闭环：握手 -> 发现工具 -> 调用工具 -> stdio 往返。"""
    server = build_demo_server()
    client = MiniMcpClient(server)

    info = client.initialize()
    print("[握手]", json.dumps(info, ensure_ascii=False))

    tools = client.list_tools()
    print("[工具清单]", [t["name"] for t in tools])

    result = client.call_tool("add", a=2, b=3)
    print("[调用 add]", result)

    hit = client.call_tool("search", query="MCP")
    print("[调用 search]", hit)

    # 演示 stdio 帧：把一次 tools/list 编码成一行，走传输层再解析回来
    frame = RpcRequest(method="tools/list", id=99).to_wire()
    print("[stdio 请求帧]", frame)
    print("[stdio 响应帧]", serve_once(server, frame))


if __name__ == "__main__":
    main()
