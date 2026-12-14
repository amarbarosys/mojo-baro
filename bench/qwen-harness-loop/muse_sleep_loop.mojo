from std.collections import List
from std.os import getenv
from std.pathlib import Path
from std.subprocess import run
from std.sys.arg import argv


def env_str(key: String, default: String) -> String:
    var v = getenv(key, "")
    if v == "":
        return default
    return v


def env_int(key: String, default: Int) -> Int:
    var v = getenv(key, "")
    if v == "":
        return default
    try:
        return Int(atol(v))
    except:
        return default


def now_ts() -> String:
    try:
        var r = run("date -u +%Y%m%dT%H%M%SZ")
        return String(String(r).strip())
    except:
        return "unknown-time"


def read_text(path: String) -> String:
    try:
        return Path(path).read_text()
    except:
        return ""


def write_text(path: String, text: String):
    try:
        Path(path).write_text(text)
    except:
        print("WARN: write failed:", path)


def append_text(path: String, text: String):
    var old = read_text(path)
    write_text(path, old + text)


def mkdir_p(path: String):
    try:
        _ = run("mkdir -p " + path)
    except:
        pass


def shell(cmd: String) -> String:
    try:
        return String(run(cmd))
    except e:
        return "ERR:" + String(e)


def contains(hay: String, needle: String) -> Bool:
    return hay.find(needle) != -1


def lower(s: String) -> String:
    return String(s.lower())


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


def json_get_str(raw: String, key: String) -> String:
    var needle = "\"" + key + "\":\""
    var pos = raw.find(needle)
    if pos == -1:
        return ""
    var start = pos + needle.byte_length()
    var end = start
    var esc = False
    while end < raw.byte_length():
        var ch = raw.as_bytes()[end]
        if esc:
            esc = False
            end += 1
            continue
        if ch == UInt8(92):
            esc = True
            end += 1
            continue
        if ch == UInt8(34):
            break
        end += 1
    var out = String(raw[byte=start:end])
    out = out.replace("\\n", "\n").replace("\\t", "\t").replace("\\\"", "\"").replace("\\\\", "\\")
    return out^


def json_get_int(raw: String, key: String, default: Int) -> Int:
    var needle = "\"" + key + "\":"
    var pos = raw.find(needle)
    if pos == -1:
        return default
    var start = pos + needle.byte_length()
    var end = start
    while end < raw.byte_length():
        var ch = raw.as_bytes()[end]
        if ch < UInt8(48) or ch > UInt8(57):
            break
        end += 1
    if end == start:
        return default
    try:
        return Int(atol(String(raw[byte=start:end])))
    except:
        return default


def has_flag(args: List[String], flag: String) -> Bool:
    for i in range(len(args)):
        if args[i] == flag:
            return True
    return False


def arg_val(args: List[String], flag: String, default: String) -> String:
    var i = 0
    while i < len(args):
        if args[i] == flag and i + 1 < len(args):
            return String(args[i + 1])
        i += 1
    return default


comptime ROOT = "bench/qwen-harness-loop"
comptime HOLDOUT = "bench/qwen-harness-loop/cases_muse_sleep.jsonl"
comptime SFT_TRAIN = "bench/qwen-harness-loop/muse_sft_train.jsonl"
comptime LESSONS = "bench/qwen-harness-loop/muse_lessons.md"
comptime ROUNDS = "bench/qwen-harness-loop/muse-rounds"
comptime FIELDS = "CLAIM:|EVIDENCE:|FIX:|CHECK:|VERDICT:"

comptime SYSTEM = """Reasoning effort is set to off.
Output exactly 5 lines only:
CLAIM: <one line>
EVIDENCE: <value|UNVERIFIED>
FIX: <one line>
CHECK: <must include required token>
VERDICT: PASS|FAIL|UNVERIFIED"""


def url() -> String:
    return env_str("MUSE_URL", "http://127.0.0.1:8095/v1/chat/completions")

def health_url() -> String:
    return env_str("MUSE_HEALTH", "http://127.0.0.1:8095/health")

def model_name() -> String:
    return env_str("MUSE_MODEL", "local")


def required_pack() -> String:
    return env_str("REQUIRED_PACK", "/home/mario/Models/Muse-Glimmer-30B-Esper4-GGUF/ValiantLabs_Muse-Glimmer-30B-Esper4-Q4_K_M.gguf")

def required_tmax() -> Int:
    return env_int("REQUIRED_TMAX", 16384)


def check_settings() -> Tuple[Bool, String]:
    var hf = "/tmp/opencode/qwen-sleep-health.json"
    _ = shell("curl -sS --max-time 5 " + health_url() + " -o " + hf)
    var raw = read_text(hf)
    if raw == "":
        return (False, "health empty")
    var pack = json_get_str(raw, "pack")
    var tmax = json_get_int(raw, "tmax", -1)
    # tmax may be nested; fallback string search
    if tmax == -1:
        var p = raw.find("\"tmax\":")
        if p != -1:
            var s = p + 7
            var e = s
            while e < raw.byte_length():
                var ch = raw.as_bytes()[e]
                if ch < UInt8(48) or ch > UInt8(57):
                    break
                e += 1
            if e > s:
                try:
                    tmax = Int(atol(String(raw[byte=s:e])))
                except:
                    tmax = -1
    if pack != "" and not contains(lower(pack), "muse") and pack != required_pack():
        return (False, "wrong pack: " + pack)
    if tmax != -1 and tmax != required_tmax():
        return (False, "wrong tmax: " + String(tmax))
    if pack == "" and tmax == -1:
        # llama.cpp shape: /health {"status":"ok"}; identity+ctx from /props + /slots
        if not contains(raw, "\"ok\""):
            return (False, "health missing pack/tmax and not llama-ok: " + String(raw[byte=:120]))
        var base = health_url().replace("/health", "")
        _ = shell("curl -sS --max-time 5 " + base + "/props -o " + hf + ".props")
        var props = read_text(hf + ".props")
        if not contains(lower(props), "muse-glimmer"):
            return (False, "llama props model_path not muse: " + String(props[byte=:200]))
        _ = shell("curl -sS --max-time 5 " + base + "/slots -o " + hf + ".slots")
        var slots = read_text(hf + ".slots")
        var sp = slots.find("\"n_ctx\":")
        if sp == -1:
            return (False, "llama slots missing n_ctx")
        var ss = sp + 8
        var se = ss
        while se < slots.byte_length():
            var ch = slots.as_bytes()[se]
            if ch < UInt8(48) or ch > UInt8(57):
                break
            se += 1
        var nctx = -1
        try:
            nctx = Int(atol(String(slots[byte=ss:se])))
        except:
            nctx = -1
        if nctx < required_tmax():
            return (False, "llama slot n_ctx too small: " + String(nctx))
    return (True, "ok")


def wait_server(max_wait_s: Int = 120) -> Bool:
    var i = 0
    while i < max_wait_s:
        var r = check_settings()
        if r[0]:
            return True
        _ = shell("sleep 2")
        i += 2
    return False


def is_degenerate(text: String) -> Bool:
    if text.byte_length() < 30:
        return True
    var lines = text.split("\n")
    var seen = List[String]()
    var rep = 0
    var nonempty = 0
    for i in range(len(lines)):
        var ln = String(String(lines[i]).strip())
        if ln == "":
            continue
        nonempty += 1
        for j in range(len(seen)):
            if seen[j] == ln:
                rep += 1
                break
        seen.append(ln)
    if nonempty > 0 and rep >= (nonempty / 2):
        return True
    # simple 20-char ngram repeat check
    if text.byte_length() > 80:
        var head = String(text[byte=:40])
        var rest = String(text[byte=40:])
        if contains(rest, head):
            # weak signal only; count occurrences
            var count = 0
            var pos = 0
            while pos != -1 and pos < text.byte_length():
                pos = text.find(head, pos)
                if pos != -1:
                    count += 1
                    pos += 1
            if count >= 4:
                return True
    return False


def call_model(prompt: String, max_tokens: Int) -> String:
    var bf = "/tmp/opencode/muse-sleep-body.json"
    var of = "/tmp/opencode/muse-sleep-out.json"
    var body = "{\"model\":\"" + json_escape(model_name()) + "\",\"messages\":[{\"role\":\"system\",\"content\":\"" + json_escape(SYSTEM) + "\"},{\"role\":\"user\",\"content\":\"" + json_escape(prompt) + "\"}],\"max_tokens\":" + String(max_tokens) + ",\"temperature\":0,\"top_p\":0.95,\"top_k\":64,\"chat_template_kwargs\":{\"reasoning_strength\":\"off\"}}"
    write_text(bf, body)
    var timeout = env_int("SLEEP_TIMEOUT", 120)
    var cmd = "curl -sS --max-time " + String(timeout) + " " + url() + " -H 'Content-Type: application/json' --data-binary @" + bf + " -o " + of
    _ = shell(cmd)
    var raw = read_text(of)
    if raw == "":
        return ""
    # extract message.content
    var key = "\"content\":\""
    var pos = raw.find(key)
    if pos == -1:
        # maybe completions text
        key = "\"text\":\""
        pos = raw.find(key)
    if pos != -1:
        var start = pos + key.byte_length()
        var end = start
        var esc = False
        while end < raw.byte_length():
            var ch = raw.as_bytes()[end]
            if esc:
                esc = False
                end += 1
                continue
            if ch == UInt8(92):
                esc = True
                end += 1
                continue
            if ch == UInt8(34):
                break
            end += 1
        var out = String(raw[byte=start:end])
        out = out.replace("\\n", "\n").replace("\\t", "\t").replace("\\\"", "\"").replace("\\\\", "\\")
        var cleaned = String(out.strip())
        if cleaned != "":
            return cleaned
        # llama.cpp: answer may sit in reasoning_content when content is empty.
        var rkey = "\"reasoning_content\":\""
        var rpos = raw.find(rkey)
        if rpos != -1:
            var rs = rpos + rkey.byte_length()
            var re_ = rs
            var resc = False
            while re_ < raw.byte_length():
                var ch2 = raw.as_bytes()[re_]
                if resc:
                    resc = False
                    re_ += 1
                    continue
                if ch2 == UInt8(92):
                    resc = True
                    re_ += 1
                    continue
                if ch2 == UInt8(34):
                    break
                re_ += 1
            var rout = String(raw[byte=rs:re_])
            rout = rout.replace("\\n", "\n").replace("\\t", "\t").replace("\\\"", "\"").replace("\\\\", "\\")
            var cp = rout.rfind("CLAIM:")
            if cp != -1:
                return String(rout[byte=cp:].strip())
            return String(rout.strip())
        return cleaned
    if contains(raw, "\"error\""):
        return "ERR:" + raw
    return raw


def load_lessons(max_chars: Int = 180) -> String:
    var s = read_text(LESSONS)
    if s == "":
        return ""
    if s.byte_length() > max_chars:
        return String(s[byte=s.byte_length()-max_chars:])
    return s


def trunc400(s: String) -> String:
    var c = s.replace("\n", " ")
    if c.byte_length() > 400:
        return String(c[byte=:400])
    return String(c)


def save_lesson(case_id: String, wrong: String, fix: String):
    var block = "\n## " + now_ts() + " case=" + case_id + "\n- wrong: " + trunc400(wrong) + "\n- fix: " + trunc400(fix) + "\n"
    append_text(LESSONS, block)


def score(item_line: String, text: String) -> Tuple[Bool, String, Bool, Bool]:
    var ok = True
    var why = String("ok")
    var has_format = True
    var parts = FIELDS.split("|")
    for i in range(len(parts)):
        var f = String(parts[i])
        if f != "" and not contains(text, f):
            has_format = False
            ok = False
            why = "missing " + f
            break
    var must = json_get_str(item_line, "must_contain")
    var has_fix = True
    if must != "":
        has_fix = contains(lower(text), lower(must))
        if not has_fix:
            ok = False
            why = "missing must_contain: " + must
    if is_degenerate(text):
        ok = False
        why = "degenerate"
    return (ok, why, has_format, has_fix)


def build_prompt(item_line: String, lessons: String) -> String:
    var task = json_get_str(item_line, "task")
    var must = json_get_str(item_line, "must_contain")
    var prompt = task
    if must != "":
        prompt += "\nRequired token in CHECK: " + must
    if lessons != "":
        prompt += "\nLessons:\n" + lessons
    return prompt^


def append_sft(item_line: String, good_text: String):
    var prompt = json_get_str(item_line, "task")
    var must = json_get_str(item_line, "must_contain")
    if must != "":
        prompt += "\nRequired token in CHECK: " + must
    var rec = "{\"prompt\":\"" + json_escape(prompt) + "\",\"response\":\"" + json_escape(good_text) + "\"}\n"
    append_text(SFT_TRAIN, rec)


def run_loop() raises:
    mkdir_p(ROUNDS)
    mkdir_p("/tmp/opencode")
    var batch = env_int("SLEEP_BATCH", 10)
    var max_tokens = env_int("SLEEP_MAX_TOKENS", 72)
    var sleep_s = env_int("SLEEP_S", 5)
    var raw = read_text(HOLDOUT)
    if raw == "":
        print("ERR: no holdout at", HOLDOUT)
        return
    var lines = raw.split("\n")
    var n = 0
    var passed = 0
    var failed = 0
    var results = String("[")
    for i in range(len(lines)):
        if n >= batch:
            break
        var line = String(String(lines[i]).strip())
        if line == "":
            continue
        if not wait_server(120):
            print("ERR: server not ready")
            break
        var item_id = json_get_str(line, "id")
        if item_id == "":
            item_id = "item-" + String(n)
        var lessons = load_lessons(180)
        var prompt = build_prompt(line, lessons)
        var out = call_model(prompt, max_tokens)
        var sc = score(line, out)
        var ok = sc[0]
        var why = sc[1]
        if not ok:
            # one fix retry
            var fix = "Fix format/output. " + why + ". Keep exact 5 lines."
            var prompt2 = prompt + "\nPREVIOUS WRONG:\n" + out + "\nFIX:\n" + fix
            out = call_model(prompt2, max_tokens)
            sc = score(line, out)
            ok = sc[0]
            why = sc[1]
            if not ok:
                save_lesson(item_id, String(out[byte=:200]) if out.byte_length() > 200 else out, fix)
        if ok:
            passed += 1
            append_sft(line, out)
        else:
            failed += 1
        if n > 0:
            results += ","
        results += "{\"id\":\"" + json_escape(item_id) + "\",\"ok\":" + String(ok) + ",\"why\":\"" + json_escape(why) + "\"}"
        print(String(n+1) + "/" + String(batch), item_id, "ok=" + String(ok), why)
        n += 1
        if sleep_s > 0 and n < batch:
            _ = shell("sleep " + String(sleep_s))
    results += "]"
    var ts = now_ts()
    var summary = "{\"ts\":\"" + ts + "\",\"n\":" + String(n) + ",\"passed\":" + String(passed) + ",\"failed\":" + String(failed) + ",\"results\":" + results + "}"
    write_text(ROUNDS + "/sleep-" + ts + ".json", summary)
    print(summary)


def self_test() raises:
    if not contains(SYSTEM, "CLAIM:"):
        raise Error("SYSTEM missing CLAIM")
    if not contains(FIELDS, "VERDICT:"):
        raise Error("FIELDS missing VERDICT")
    var fake = "{\"id\":\"t1\",\"task\":\"say hi\",\"must_contain\":\"abc\"}"
    var p = build_prompt(fake, "lesson")
    if not contains(p, "abc"):
        raise Error("build_prompt missing must_contain")
    var sc = score(fake, "CLAIM: x\nEVIDENCE: y\nFIX: z\nCHECK: has abc\nVERDICT: PASS")
    if not sc[0]:
        raise Error("score should pass")
    var sc2 = score(fake, "bad")
    if sc2[0]:
        raise Error("score should fail")
    if not is_degenerate("x\nx\nx\nx\n"):
        raise Error("degenerate expected")
    print("PASS sleep_loop self_test")


def main() raises:
    var argv_list = argv()
    var args = List[String]()
    for i in range(len(argv_list)):
        args.append(String(argv_list[i]))
    if has_flag(args, "--self-test"):
        self_test()
        return
    if has_flag(args, "--run"):
        run_loop()
        return
    print("usage: mojo run -I . bench/qwen-harness-loop/sleep_loop.mojo -- --self-test|--run")
    print("env: MUSE_URL MUSE_HEALTH MUSE_MODEL SLEEP_BATCH SLEEP_MAX_TOKENS SLEEP_TIMEOUT SLEEP_S REQUIRED_PACK REQUIRED_TMAX")
