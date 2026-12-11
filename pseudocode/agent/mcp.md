# MCP（模型上下文协议）

## 输入
- tools：工具声明列表，每项含 name、description、inputSchema(JSON Schema)、handler
- transport：字节通道（stdio / HTTP-SSE / WebSocket），能逐帧收发字符串

## 输出
- 对宿主：可发现的工具清单 + 结构化调用结果（content / isError）
- 对服务器：对每个合法请求恰回一条 JSON-RPC 响应

## 伪代码

### 消息层：JSON-RPC 2.0
1. REQUEST  = {"jsonrpc":"2.0", "method":str, "params":object, "id":int|null}
2. RESPONSE = {"jsonrpc":"2.0", "id":int|null, "result":object} 或 {"error":{code,message}}
3. id 为 null 的是通知（notification），服务器不回响应

### 服务器：请求分发
1. ON 收到一帧 line：
2.     req = PARSE_JSON(line)
3.     IF 解析失败 → 回 error(code=-32700 Parse error)
4.     SWITCH req.method:
5.       "initialize" → 回 {protocolVersion, serverInfo, capabilities}
6.       "tools/list" → 回 {tools: [{name, description, inputSchema}, ...]}
7.       "tools/call" →
8.           tool = tools[req.params.name]
9.           IF tool IS NULL → 回 error(-32602)
10.          TRY result = tool.handler(**req.params.arguments)
11.              CATCH e → 回 {result: {isError:true, content:"错误:" + e}}
12.          否则 → 回 {result: {content: result}}
13.       default → 回 error(-32601 Method not found)

### 客户端：一次调用
1. send(REQUEST(method="initialize", id=next_id))   # 握手
2. send(REQUEST(method="tools/list", id=next_id))   # 发现
3. send(REQUEST(method="tools/call", params={name, arguments}, id=next_id))
4. 收到同 id 的 RESPONSE → 取 result；若含 error 则抛异常

### 传输层：换行分隔帧
1. WRITE(msg): out.write(JSON(msg) + "\n"); out.flush()   # 一帧一行
2. READ():  return inp.readline() 去掉换行；EOF → None
3. LOOP 逐帧 READ → handle → WRITE，直到 EOF

## 复杂度分析
- 单请求时间：O(1) 分发 + 工具本身耗时；stdio 往返多一次序列化/反序列化
- 空间：工具表 O(工具数)；每帧 O(消息大小)，大结果需分页（resources/list 游标）

## 说明
- MCP 与宿主用 JSON-RPC 解耦，传输层可替换（stdio / SSE / WebSocket）而不动应用语义；
- initialize 握手交换协议版本与能力，客户端据此决定能用哪些原语（tools / resources / prompts）；
- 工具异常必须转成 result.isError 的结构化结果返回，而不是让连接崩掉——坏消息也是数据；
- 标准 SDK 在此最小闭环上补充了资源读取、提示模板、进度/取消、采样（sampling）等能力；
- 安全边界与工具调用一致：宿主校验参数、工具结果当数据不当指令、副作用操作要人工确认。
