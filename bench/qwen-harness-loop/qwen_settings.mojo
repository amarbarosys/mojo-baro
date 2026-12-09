from std.collections import List
from std.pathlib import Path
from std.sys.arg import argv


def arg_val(args: List[String], flag: String, default: String) -> String:
    var i = 0
    while i < len(args):
        if args[i] == flag and i + 1 < len(args):
            return String(args[i + 1])
        i += 1
    return default


def has_flag(args: List[String], flag: String) -> Bool:
    for a in args:
        if a == flag:
            return True
    return False


def lower(s: String) -> String:
    # ASCII lower
    var out = String("")
    var b = s.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c >= UInt8(65) and c <= UInt8(90):
            out += chr(Int(c + UInt8(32)))
        else:
            out += chr(Int(c))
    return out^


def contains_any(hay: String, needles: List[String]) -> Bool:
    for i in range(len(needles)):
        if needles[i] in hay:
            return True
    return False


def detect_mode(prompt: String, mode_arg: String) -> String:
    if mode_arg != "" and mode_arg != "auto":
        return mode_arg
    var p = lower(prompt)
    var bench = List[String]()
    bench.append("tok/s")
    bench.append("benchmark")
    bench.append("perf")
    bench.append("parity")
    bench.append("preflight")
    bench.append("256/256")
    if contains_any(p, bench):
        return "bench"
    var longctx = List[String]()
    longctx.append("long context")
    longctx.append("32k")
    longctx.append("64k")
    longctx.append("128k")
    longctx.append("16k tokens")
    if contains_any(p, longctx) or prompt.byte_length() > 24000:
        return "longctx"
    var rewrite = List[String]()
    rewrite.append("rewrite")
    rewrite.append("convert to mojo")
    rewrite.append("port to mojo")
    rewrite.append("generate code")
    rewrite.append("implement")
    if contains_any(p, rewrite):
        return "rewrite"
    var harness = List[String]()
    harness.append("sleep loop")
    harness.append("consolidation")
    harness.append("lesson")
    harness.append("check:")
    harness.append("verdict")
    harness.append("sindex")
    if contains_any(p, harness):
        return "harness"
    var agent = List[String]()
    agent.append("agent")
    agent.append("tool call")
    agent.append("mcp")
    if contains_any(p, agent):
        return "code"
    return "code"


def json_escape(s: String) -> String:
    var out = String("")
    var b = s.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(34):
            out += "\\\""
        elif c == UInt8(92):
            out += "\\\\"
        elif c == UInt8(10):
            out += "\\n"
        elif c == UInt8(13):
            out += "\\r"
        elif c == UInt8(9):
            out += "\\t"
        else:
            out += chr(Int(c))
    return out^


def expect(cond: Bool, msg: String) raises:
    if not cond:
        raise Error("FAIL: " + msg)

def self_test() raises:
    expect(detect_mode("fix parser bug", "auto") == "code", "code")
    expect(detect_mode("sleep loop consolidation lesson verdict", "auto") == "harness", "harness")
    expect(detect_mode("rewrite this python to mojo", "auto") == "rewrite", "rewrite")
    expect(detect_mode("run 256/256 parity benchmark tok/s", "auto") == "bench", "bench")
    expect(detect_mode("long context 32k test", "auto") == "longctx", "longctx")
    expect(detect_mode("anything", "harness") == "harness", "explicit mode wins")
    print("PASS qwen_settings self_test")

def main() raises:
    var args = List[String]()
    for i in range(len(argv())):
        args.append(String(argv()[i]))
    if has_flag(args, "--self-test"):
        self_test()
        return
    var prompt = String(arg_val(args, "--prompt", ""))
    var prompt_file = String(arg_val(args, "--prompt-file", ""))
    var mode_arg = String(arg_val(args, "--mode", "auto"))
    var fmt = String(arg_val(args, "--format", "json"))
    if prompt_file != "" and prompt == "":
        prompt = Path(prompt_file).read_text()

    var mode = detect_mode(prompt, mode_arg)
    var tmax = 16384
    var max_tokens = 256
    var enable_thinking = False
    var p = lower(prompt)
    if "thinking on" in p or "enable thinking" in p:
        enable_thinking = True
    _ = 0.0  # temperature fixed to 0

    if mode == "harness":
        max_tokens = 72
    elif mode == "rewrite":
        max_tokens = 1536
    elif mode == "longctx":
        tmax = 262144
        max_tokens = 512
    elif mode == "bench":
        max_tokens = 256
        enable_thinking = False
    else:
        max_tokens = 256

    # hard forbidden combos guarded by fixed values
    var q4x_nosync = 0
    var q4x_prefill = 1
    var q4x_chunk = 8192
    var q4x_spec = 0
    if mode == "longctx":
        tmax = 262144
        q4x_prefill = 1
        # 8k default: proven 128k 200 OK on 24GB; 16k may help very long prefill but needs A/B.
        q4x_chunk = 8192
        if prompt.byte_length() >= 600000:
            q4x_chunk = 8192
        q4x_spec = 0
    elif mode == "shortctx":
        tmax = 16384
        q4x_prefill = 0
        q4x_chunk = 0
        q4x_spec = 2

    var pack = "/home/mario/Models/Qwen4-35B-A3B-BARO/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-BARO.gguf"
    var warm = "/home/mario/Models/Qwen4-35B-A3B-BARO/warm/q4_40_bench.warm"
    var tokenizer = "/home/mario/Models/Qwen3.5-35B-A3B-tokenizer/tokenizer.json"
    var engine = ".work/q4x-dev"
    var url = "http://127.0.0.1:8092/v1/chat/completions"
    var health = "http://127.0.0.1:8092/health"

    if fmt == "env":
        print("QWEN_MODE=" + mode)
        print("BARO_PACK=" + pack)
        print("Q4X_TMAX=" + String(tmax))
        print("Q4X_WARM=" + warm)
        print("Q4X_WARM_PCT=95")
        print("Q4X_DEVARG=1")
        print("Q4X_PLE_PREFETCH=1")
        print("Q4X_NOSYNC=" + String(q4x_nosync))
        print("Q4X_PREFILL=" + String(q4x_prefill))
        print("Q4X_CHUNK=" + String(q4x_chunk))
        print("Q4X_SPEC=" + String(q4x_spec))
        print("QWEN_URL=" + url)
        print("QWEN_HEALTH=" + health)
        print("QWEN_MAX_TOKENS=" + String(max_tokens))
        print("QWEN_ENABLE_THINKING=" + String(1 if enable_thinking else 0))
        print("QWEN_TEMPERATURE=0")
        print("QWEN_CONTEXT_CMD=.work/qwen-context")
        return

    var think = "false"
    if enable_thinking:
        think = "true"
    print("{\"mode\":\"" + json_escape(mode) + "\"," +
          "\"pack\":\"" + json_escape(pack) + "\"," +
          "\"engine\":\"" + json_escape(engine) + "\"," +
          "\"tokenizer\":\"" + json_escape(tokenizer) + "\"," +
          "\"warm\":\"" + json_escape(warm) + "\"," +
          "\"tmax\":" + String(tmax) + "," +
          "\"warm_pct\":95," +
          "\"devarg\":1," +
          "\"ple_prefetch\":1," +
          "\"nosync\":" + String(q4x_nosync) + "," +
          "\"prefill\":" + String(q4x_prefill) + "," +
          "\"chunk\":" + String(q4x_chunk) + "," +
          "\"spec\":" + String(q4x_spec) + "," +
          "\"url\":\"" + json_escape(url) + "\"," +
          "\"health\":\"" + json_escape(health) + "\"," +
          "\"max_tokens\":" + String(max_tokens) + "," +
          "\"temperature\":0," +
          "\"enable_thinking\":" + think + "," +
          "\"context_cmd\":\".work/qwen-context\"}")
