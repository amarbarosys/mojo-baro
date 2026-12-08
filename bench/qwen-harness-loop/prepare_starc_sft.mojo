from std.python import Python, PythonObject


def system_prompt() -> String:
    return (
        "You are Qwen4, a precise systems/Mojo/GPU debugging assistant. "
        + "Given a problem, output ONLY 4 lines:\n"
        + "CLAIM: <root cause>\n"
        + "EVIDENCE: <file:line or observed fact>\n"
        + "FIX: <minimal concrete fix>\n"
        + "CHECK: <exact verification command>"
    )


def make_item(item_id: String, source: String, user_msg: String, assistant_msg: String) raises -> PythonObject:
    var json = Python.import_module("json")
    var py = Python.import_module("builtins")
    var msgs = py.list()
    var m0 = Python.dict()
    m0["role"] = "system"
    m0["content"] = system_prompt()
    var m1 = Python.dict()
    m1["role"] = "user"
    m1["content"] = user_msg
    var m2 = Python.dict()
    m2["role"] = "assistant"
    m2["content"] = assistant_msg
    _ = msgs.append(m0)
    _ = msgs.append(m1)
    _ = msgs.append(m2)
    var item = Python.dict()
    item["id"] = item_id
    item["source"] = source
    item["messages"] = msgs
    return item


def format_record(rec: PythonObject) raises -> PythonObject:
    var py = Python.import_module("builtins")
    var prob = String(py=rec.get("problem", "").strip())
    var act = String(py=rec.get("action", "").strip())
    var chk = String(py=rec.get("check", "").strip())
    var res = String(py=rec.get("result", "").strip())
    if prob.byte_length() == 0 or chk.byte_length() == 0:
        return Python.none()
    var user = "Problem: " + prob + "\nAction: " + act + "\nCheck: " + chk + "\nResult: " + res
    var p200 = prob
    var a200 = act
    if p200.byte_length() > 200:
        var p200t=p200
        p200 = String(p200t[byte=0:200])
    if a200.byte_length() > 200:
        var a200t=a200
        a200 = String(a200t[byte=0:200])
    var asst = "CLAIM: " + p200 + "\nEVIDENCE: " + a200 + "\nFIX: apply minimal change then rerun check\nCHECK: " + chk
    var rid = String(py=rec.get("id", ""))
    var src = String(py=rec.get("source", "claude"))
    return make_item("mined_" + rid, src, user, asst)


def mine_transcripts(mined_dir: String) raises -> PythonObject:
    var py = Python.import_module("builtins")
    var json = Python.import_module("json")
    var pathlib = Python.import_module("pathlib")
    var items = py.list()
    var seen = py.set()
    var names = py.list("train.jsonl", "holdout.jsonl")
    for name in names:
        var p = pathlib.Path(mined_dir) / name
        if not p.exists():
            continue
        var text = p.read_text()
        for line in text.splitlines():
            var s = String(py=line.strip())
            if s.byte_length() == 0:
                continue
            var rec = json.loads(line)
            var item = format_record(rec)
            if item is Python.none():
                continue
            var key = String(py=item["messages"][1]["content"]) + "|" + String(py=item["messages"][2]["content"])
            if seen.__contains__(key):
                continue
            _ = seen.add(key)
            _ = items.append(item)
    return items


def mine_sindex(home: String) raises -> PythonObject:
    var py = Python.import_module("builtins")
    var re = Python.import_module("re")
    var pathlib = Python.import_module("pathlib")
    var items = py.list()
    var base = pathlib.Path(home) / "Brain" / "SINDEX"
    if not base.exists():
        return items
    for p in base.glob("*.md"):
        var text = p.read_text(errors="ignore")
        var pattern = "(?ms)^##\\s+(.+)$\\n(.*?)(?=^##\\s+|\\Z)"
        for m in re.finditer(pattern, text):
            var title = String(py=m.group(1).strip())
            var body = String(py=m.group(2).strip())
            if body.byte_length() < 20:
                continue
            var chk = ""
            var cm = re.search("`([^`]+)`", body)
            if cm:
                chk = String(py=cm.group(1))
            var b500 = body
            if b500.byte_length() > 500:
                var b500t=b500
                b500 = String(b500t[byte=0:500])
            var b200 = body
            if b200.byte_length() > 200:
                var b200t=b200
                b200 = String(b200t[byte=0:200])
            var user = "Problem: " + title + "\nContext: " + b500
            var check_cmd = chk
            if check_cmd.byte_length() == 0:
                var t30 = title
                if t30.byte_length() > 30:
                    var t30b = t30
                    t30 = String(t30b[byte=0:30])
                check_cmd = "rg -n \"" + t30 + "\" ~/Brain/SINDEX/"
            var asst = "CLAIM: " + title + "\nEVIDENCE: " + String(py=p.name) + "\nFIX: " + b200 + "\nCHECK: " + check_cmd
            var hval = py.abs(py.hash(title)) % (10**8)
            var hid = String(py=hval)
            _ = items.append(make_item("sindex_" + String(py=p.stem) + "_" + hid, String(py=p), user, asst))
    return items


def mine_skills(home: String) raises -> PythonObject:
    var py = Python.import_module("builtins")
    var re = Python.import_module("re")
    var pathlib = Python.import_module("pathlib")
    var items = py.list()
    var base = pathlib.Path(home) / "Brain" / "Skills"
    if not base.exists():
        return items
    for p in base.glob("*/SKILL.md"):
        var text = p.read_text(errors="ignore")
        var desc = ""
        var dm = re.search("(?m)^description:\\s*(.+)$", text)
        if dm:
            desc = String(py=dm.group(1).strip())
        var d400 = desc
        if d400.byte_length() > 400:
            var dtmp = d400
            d400 = String(dtmp[byte=0:400])
        var name = String(py=p.parent.name)
        var user = "Problem: When should skill " + name + " be used?\nContext: " + d400
        var asst = "CLAIM: Use " + name + " for its described trigger cases\nEVIDENCE: " + String(py=p) + "\nFIX: load skill before task\nCHECK: ls " + String(py=p)
        _ = items.append(make_item("skill_" + name, String(py=p), user, asst))
    return items


def main() raises:
    var py = Python.import_module("builtins")
    var json = Python.import_module("json")
    var os = Python.import_module("os")
    var home = String(py=os.path.expanduser("~"))
    var mined_dir = "bench/qwen-harness-loop/mined"
    var mined = mine_transcripts(mined_dir)
    var sindex = mine_sindex(home)
    var skills = mine_skills(home)
    var train = py.list()
    for x in mined:
        _ = train.append(x)
    for x in sindex:
        _ = train.append(x)
    for x in skills:
        _ = train.append(x)
    var out = py.open(mined_dir + "/sft_train.jsonl", "w")
    for x in train:
        _ = out.write(json.dumps(x, ensure_ascii=False) + "\n")
    _ = out.close()
    print("SFT_PREP_DONE mined=" + String(py=len(mined)) + " sindex=" + String(py=len(sindex)) + " skills=" + String(py=len(skills)) + " train=" + String(py=len(train)))
