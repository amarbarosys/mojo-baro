"""MCP tool-dispatch loop (M1) for Qwen4-35B on mojo-baro.

Stdio loop:
- input line: JSON/text containing <tool_call>... -> emits tools/call JSON-RPC
- input line: "LIST" -> emits tools/list JSON-RPC
- input line: "INIT" -> emits initialize + notifications/initialized
- input line: "QUIT" -> exits
"""

from std.collections import Dict
from std.sys.arg import argv


struct ToolDef(Movable, Copyable):
    var server: String
    var name: String
    var description: String

    def __init__(out self, server: String, name: String, description: String):
        self.server = server
        self.name = name
        self.description = description


struct ToolCall(Movable, Copyable):
    var name: String
    var arguments_json: String

    def __init__(out self, name: String, arguments_json: String):
        self.name = name
        self.arguments_json = arguments_json


struct ToolRegistry(Movable):
    var tools: Dict[String, ToolDef]

    def __init__(out self):
        self.tools = Dict[String, ToolDef]()

    def add(mut self, tool: ToolDef):
        self.tools[tool.name] = tool.copy()

    def has(self, name: String) -> Bool:
        return self.tools.__contains__(name)


struct McpClient(Movable):
    var name: String
    var next_id: Int

    def __init__(out self, name: String):
        self.name = name
        self.next_id = 0

    def request_json(mut self, method: String, params_json: String) -> String:
        self.next_id += 1
        return '{"jsonrpc":"2.0","id":' + String(self.next_id) + ',"method":"' + method + '","params":' + params_json + '}'

    def notify_json(self, method: String, params_json: String) -> String:
        return '{"jsonrpc":"2.0","method":"' + method + '","params":' + params_json + '}'

    def tool_call_json(mut self, tool: String, args_json: String) -> String:
        return self.request_json("tools/call", '{"name":"' + tool + '","arguments":' + args_json + '}')


def parse_tool_call_json(text: String) -> ToolCall:
    """Extract first name/arguments from <tool_call> JSON block."""
    var start = text.find("<tool_call>")
    var end = text.find("</tool_call>")
    var body = String(text)
    if start != -1 and end > start:
        body = String(text[byte=start + 11:end])
    var key = body.find("\"name\"")
    if key == -1:
        return ToolCall("", "{}")
    var colon = body.find(":", key)
    var q1 = body.find("\"", colon + 1)
    var q2 = body.find("\"", q1 + 1)
    if colon == -1 or q1 == -1 or q2 == -1:
        return ToolCall("", "{}")
    var name = String(body[byte=q1 + 1:q2])
    var a = body.find("\"arguments\"")
    var args = "{}"
    if a != -1:
        var b = body.find("{", a)
        if b != -1:
            var depth = 0
            var i = b
            while i < body.byte_length():
                var ch = String(body[byte=i:i+1])
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        args = String(body[byte=b:i+1])
                        break
                i += 1
    return ToolCall(name, args)


def main() raises:
    var args = argv()
    # One-shot mode: q4x-mcp-loop-m1 '<tool_call>...'
    if len(args) >= 2:
        var text = String(args[1])
        if text == "INIT":
            var mcp = McpClient("mcp")
            print(mcp.request_json("initialize", '{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"mojo-baro-q4x","version":"1.0"}}'))
            print(mcp.notify_json("notifications/initialized", "{}"))
            return
        if text == "LIST":
            var mcp = McpClient("mcp")
            print(mcp.request_json("tools/list", "{}"))
            return
        var tc = parse_tool_call_json(text)
        if tc.name == "":
            print("NO_TOOL_CALL")
            return
        var mcp = McpClient("mcp")
        print(mcp.tool_call_json(tc.name, tc.arguments_json))
        return

    # Stdio loop mode
    var mcp = McpClient("mcp")
    print(mcp.request_json("initialize", '{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"mojo-baro-q4x","version":"1.0"}}'))
    print(mcp.notify_json("notifications/initialized", "{}"))
    while True:
        try:
            var line = input()
            if line == "QUIT":
                break
            if line == "LIST":
                print(mcp.request_json("tools/list", "{}"))
                continue
            var tc = parse_tool_call_json(String(line))
            if tc.name != "":
                print(mcp.tool_call_json(tc.name, tc.arguments_json))
            else:
                print("NO_TOOL_CALL")
        except:
            break
