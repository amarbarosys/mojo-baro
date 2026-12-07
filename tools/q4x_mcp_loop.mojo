"""MCP tool-dispatch loop (Milestone 1 skeleton) for Qwen4-35B on mojo-baro.

Goal: stdio JSON-RPC MCP client + tool registry + tool_call parser + BARO_SERVE engine session.
M1 is a structure/skeleton; wire to real process I/O and JSON parser next.
"""

from std.collections import List, Dict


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
    """Stdio JSON-RPC MCP client (M1 skeleton)."""

    var name: String
    var cmd: String
    var next_id: Int

    def __init__(out self, name: String, cmd: String):
        self.name = name
        self.cmd = cmd
        self.next_id = 0

    def request_json(mut self, method: String, params_json: String) -> String:
        self.next_id += 1
        return '{"jsonrpc":"2.0","id":' + String(self.next_id) + ',"method":"' + method + '","params":' + params_json + '}'

    def tool_call_json(mut self, tool: String, args_json: String) -> String:
        return self.request_json("tools/call", '{"name":"' + tool + '","arguments":' + args_json + '}')


struct EngineSession(Movable):
    """BARO_SERVE line-protocol session (M1 skeleton)."""

    var engine: String
    var pack: String
    var ready: Bool
    var next_id: Int

    def __init__(out self, engine: String, pack: String):
        self.engine = engine
        self.pack = pack
        self.ready = False
        self.next_id = 0

    def request_json(mut self, prompt_ids_json: String, n: Int) -> String:
        self.next_id += 1
        return '{"id":' + String(self.next_id) + ',"prompt":' + prompt_ids_json + ',"n":' + String(n) + ',"spec":false,"stop":[]}'


def parse_tool_call_json(text: String) -> ToolCall:
    """M1: placeholder parser. M2: parse <tool_call> JSON and XML fallback."""
    return ToolCall("", "{}")


def main() raises:
    var reg = ToolRegistry()
    reg.add(ToolDef("amarbaro-devtools", "tabs", "List browser tabs"))
    var mcp = McpClient("amarbaro-devtools", "python3 /home/mario/Projects/tools/amarbaro-devtools/mcp_server.py")
    var eng = EngineSession(".work/q4x-35b-dflash", "/home/mario/Downloads/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf")
    print(mcp.request_json("tools/list", "{}"))
    print(eng.request_json("[760,6511,314,9338,369]", 16))
    print("m1 ok")
