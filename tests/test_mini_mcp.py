"""MCP 模块测试：JSON-RPC 消息层 / 工具服务器 / 客户端 / stdio 传输。

覆盖 code/07-agent/mini_mcp_from_scratch.py，全部离线、零 API Key、结果确定。
"""

import io
import json

import pytest
from mini_mcp_from_scratch import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    MiniMcpClient,
    RpcRequest,
    RpcResponse,
    Tool,
    ToolServer,
    build_demo_server,
    parse_request,
    read_message,
    run_stdio,
    safe_add,
    serve_once,
    write_message,
)

# ---------------------------------------------------------------------------
# 消息层
# ---------------------------------------------------------------------------


def test_request_to_wire_includes_id_and_params():
    msg = RpcRequest(method="tools/call", params={"name": "add"}, id=7).to_wire()
    parsed = json.loads(msg)
    assert parsed == {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {"name": "add"},
        "id": 7,
    }


def test_request_notification_omits_id():
    msg = RpcRequest(method="notifications/initialized").to_wire()
    assert "id" not in json.loads(msg)
    assert "params" not in json.loads(msg)  # 空 params 不序列化


def test_response_error_branch():
    wire = RpcResponse(id=1, error={"code": -1, "message": "bad"}).to_wire()
    assert json.loads(wire)["error"] == {"code": -1, "message": "bad"}
    assert "result" not in json.loads(wire)


def test_parse_request_round_trip():
    wire = RpcRequest(method="initialize", id=1).to_wire()
    req, err = parse_request(wire)
    assert err is None and req is not None
    assert req.method == "initialize" and req.id == 1


def test_parse_request_bad_json_returns_parse_error():
    req, err = parse_request("not json")
    assert req is None and err is not None
    assert err.error is not None and err.error["code"] == PARSE_ERROR


def test_parse_request_invalid_envelope():
    req, err = parse_request(json.dumps({"jsonrpc": "1.0", "method": "x"}))
    assert req is None and err is not None
    assert err.error is not None and err.error["code"] == INVALID_REQUEST


def test_parse_request_missing_method():
    req, err = parse_request(json.dumps({"jsonrpc": "2.0", "id": 3}))
    assert req is None and err is not None


# ---------------------------------------------------------------------------
# 服务器：握手 / 发现 / 调用
# ---------------------------------------------------------------------------


def test_server_initialize_returns_capabilities():
    server = build_demo_server()
    resp = server.handle(RpcRequest(method="initialize", id=1))
    assert resp.error is None and resp.result is not None
    assert server.initialized is True
    assert resp.result["serverInfo"]["name"] == "mini-mcp-demo"
    assert "tools" in resp.result["capabilities"]


def test_server_tools_list_exposes_schema():
    server = build_demo_server()
    resp = server.handle(RpcRequest(method="tools/list", id=2))
    assert resp.error is None and resp.result is not None
    names = [t["name"] for t in resp.result["tools"]]
    assert names == ["add", "search"]
    add = resp.result["tools"][0]
    assert add["inputSchema"]["required"] == ["a", "b"]
    assert "description" in add


def test_server_call_tool_success():
    server = build_demo_server()
    resp = server.handle(
        RpcRequest(
            method="tools/call",
            params={"name": "add", "arguments": {"a": 2, "b": 3}},
            id=3,
        )
    )
    assert resp.error is None and resp.result is not None
    assert resp.result["content"] == "5"
    assert "isError" not in resp.result


def test_server_call_tool_structured_result():
    server = build_demo_server()
    resp = server.handle(
        RpcRequest(
            method="tools/call",
            params={"name": "search", "arguments": {"query": "MCP"}},
            id=4,
        )
    )
    assert resp.result is not None
    payload = json.loads(resp.result["content"])
    assert payload["count"] == 1 and "USB-C" in payload["hits"][0]


def test_server_unknown_method():
    server = build_demo_server()
    resp = server.handle(RpcRequest(method="nope", id=5))
    assert resp.error is not None and resp.error["code"] == METHOD_NOT_FOUND


def test_server_unknown_tool():
    server = build_demo_server()
    resp = server.handle(
        RpcRequest(
            method="tools/call", params={"name": "missing", "arguments": {}}, id=6
        )
    )
    assert resp.error is not None and resp.error["code"] == INVALID_PARAMS


def test_server_tool_exception_becomes_is_error():
    server = ToolServer()

    def boom(x: int) -> int:
        raise ValueError(f"bad {x}")

    server.add_tool(
        Tool(name="boom", description="会抛错", input_schema={}, handler=boom)
    )
    resp = server.handle(
        RpcRequest(
            method="tools/call", params={"name": "boom", "arguments": {"x": 1}}, id=7
        )
    )
    assert resp.error is None and resp.result is not None
    assert resp.result["isError"] is True
    assert "ValueError" in resp.result["content"]


def test_safe_add_is_plain_int():
    assert safe_add(2, 3) == 5


# ---------------------------------------------------------------------------
# 传输层
# ---------------------------------------------------------------------------


def test_write_and_read_message_round_trip():
    out = io.StringIO()
    write_message(out, "hello")
    assert out.getvalue() == "hello\n"
    inp = io.StringIO("hello\nworld\n")
    assert read_message(inp) == "hello"
    assert read_message(inp) == "world"
    assert read_message(inp) is None


def test_serve_once_returns_response_for_request():
    server = build_demo_server()
    reply = serve_once(server, RpcRequest(method="tools/list", id=9).to_wire())
    assert reply is not None
    assert json.loads(reply)["id"] == 9


def test_serve_once_notification_returns_none():
    server = build_demo_server()
    reply = serve_once(server, RpcRequest(method="notifications/initialized").to_wire())
    assert reply is None


def test_serve_once_parse_error_gets_reply():
    reply = serve_once(build_demo_server(), "garbage")
    assert reply is not None and json.loads(reply)["error"]["code"] == PARSE_ERROR


def test_run_stdio_processes_multiple_frames_until_eof():
    server = build_demo_server()
    frames = "\n".join(
        [
            RpcRequest(method="initialize", id=1).to_wire(),
            RpcRequest(
                method="tools/call",
                params={"name": "add", "arguments": {"a": 1, "b": 1}},
                id=2,
            ).to_wire(),
            "",
        ]
    )
    inp, out = io.StringIO(frames), io.StringIO()
    run_stdio(server, inp, out)
    lines = [line for line in out.getvalue().splitlines() if line]
    assert len(lines) == 2
    assert json.loads(lines[1])["result"]["content"] == "2"


# ---------------------------------------------------------------------------
# 客户端
# ---------------------------------------------------------------------------


def test_client_full_flow():
    client = MiniMcpClient(build_demo_server())
    info = client.initialize()
    assert info["protocolVersion"] == "2024-11-05"
    tools = client.list_tools()
    assert {t["name"] for t in tools} == {"add", "search"}
    result = client.call_tool("add", a=10, b=5)
    assert result["content"] == "15"


def test_client_ids_increment():
    client = MiniMcpClient(build_demo_server())
    assert client._next_id == 1
    client.initialize()
    client.list_tools()
    assert client._next_id == 3


def test_client_raises_on_unknown_tool():
    client = MiniMcpClient(build_demo_server())
    with pytest.raises(RuntimeError, match="未知工具"):
        client.call_tool("does_not_exist")


def test_client_raises_on_unknown_method():
    client = MiniMcpClient(build_demo_server())
    with pytest.raises(RuntimeError, match="失败"):
        client._request("no/such/method")
