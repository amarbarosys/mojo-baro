# operate-audit: writes docs/OPERATE-AUDIT.md from docs/settings.toml (every setting) and docs/operate-capabilities.toml
# (capabilities, flags, best standards), and checks them. TOML via the vendored toml/ package.
# build: mojo build tools/operate-audit.mojo -I . -o .work/operate-audit
#
# usage: .work/operate-audit                       write docs/OPERATE-AUDIT.md
#        .work/operate-audit --check               exit 1 with `FAIL <step>: <reason>` when the file is stale or the data disagrees
#        .work/operate-audit --root DIR [--check]  another tree (the falsifier in tools/operate-audit-check.sh uses a copy)
# Checks: every capability and flag has all its fields, status words are known, every settings name a capability lists is a
# settings key or a name the code reads, every flag's setting exists. The "read, not documented" list is a scan of the
# production directories (serve kernels tools face embed cpu): a quoted name after a call parenthesis (getenv, env::var, env_home), get_defined, $BARO_ and -D BARO_.
# "In GUI?" is read, not typed: a setting row looks its key up in serve/web/settings-data.json (made by tools/settings-gui.mojo) and names the web tab and the face tab;
# a capability or flag row keeps its hand-written `gui` field, which must be `yes (control): <Tab> tab ...` or `yes (shown, read-only: REASON): <Tab> tab ...` with <Tab> a title of tabs[] in that file.
# --check also fails on any MISSING in the three tables and on a non-empty "read, not documented" list.
from std.sys import argv, exit
from std.subprocess import run
from std.os.path import exists
from std.collections import Dict
from std.builtin.sort import sort
from toml import parse, TomlValue
from json import Json, parse as jparse



def fail(step: String, why: String) raises:
    print("FAIL " + step + ": " + why)
    exit(1)


def read(path: String) raises -> String:
    with open(path, "r") as f:
        return f.read()


def sh(cmd: String) raises -> List[String]:
    var out = List[String]()
    for l in String(run(cmd)).split("\n"):
        var s = String(l.strip())
        if s != "":
            out.append(s)
    return out^


def tstr(t: Dict[String, TomlValue], k: String) raises -> String:
    return t[k].as_string() if k in t and t[k].is_string() else ""


def has(xs: List[String], x: String) -> Bool:
    for y in xs:
        if y == x:
            return True
    return False


def row(cells: List[String]) -> String:
    var o = String("|")
    for c in cells:
        o += " " + String(c.replace("|", "\\|").replace("\n", " ")) + " |"
    return o + "\n"


def head(names: List[String]) -> String:
    var sep = List[String]()
    for _ in names:
        sep.append("---")
    return row(names) + row(sep)


def dval(t: Dict[String, TomlValue]) raises -> String:
    if "default" not in t:
        return "unset"
    var v = t["default"].copy()
    if v.is_bool():
        return "`true`" if v.as_bool() else "`false`"
    if v.is_string():
        return "`" + v.as_string() + "`" if v.as_string() != "" else "empty"
    return "`" + (String(v.as_int()) if v.is_int() else String(v.as_float())) + "`"


def face_tab(group: String) -> String:
    """Mirrors tab_group in face/settings.mojo: the face tab that lists a settings group (group tools shares the Front tab)."""
    if group == "sampling":
        return "Sampling"
    if group == "engine":
        return "Engine"
    if group == "model":
        return "Model"
    if group == "front" or group == "tools":
        return "Front"
    return ""


def load_gui(r: String, mut titles: List[String]) raises -> Dict[String, String]:
    """Setting key -> its `in GUI?` text, read from serve/web/settings-data.json; titles gets every tab title of that file."""
    var path = r + "/serve/web/settings-data.json"
    if not exists(path):
        fail("gui", "serve/web/settings-data.json is missing: build and run .work/settings-gui")
    var j = jparse(read(path))
    var title_of = Dict[String, String]()
    for t in j.get("tabs").items():
        titles.append(t.text("title"))
        for g in t.get("groups").items():
            title_of[g.str()] = t.text("title")
    var out = Dict[String, String]()
    for s in j.get("settings").items():
        var g = s.text("group")
        if g not in title_of or face_tab(g) == "":
            continue
        var lock = s.text("lock")
        var how = String("yes (control)")
        if lock != "":
            how = "yes (shown, read-only: " + (String("chosen by the launcher") if lock == "launcher" else (String("taken from the model file") if lock == "model-shape" else lock)) + ")"
        out[s.text("key")] = how + ": web " + title_of[g] + " tab" + ("" if s.text("level") == "basic" else ", advanced") + "; face " + face_tab(g) + " tab"
    return out^


def gui_problem(g: String, titles: List[String]) -> String:
    """Empty when g is `yes (control): <Tab> tab ...` or `yes (shown, read-only: REASON): <Tab> tab ...` and <Tab> is a tab title."""
    var i = g.find("): ")
    if not (g.startswith("yes (control)") or g.startswith("yes (shown, read-only: ")) or i < 0:
        return "is not `yes (control): <Tab> tab` or `yes (shown, read-only: REASON): <Tab> tab`: " + g
    var rest = String(g[byte=i + 3 :])
    for t in titles:
        if rest.startswith(t + " tab"):
            return ""
    return "names no tab of tabs[].title first: " + g


def scan_reads(r: String) raises -> Dict[String, String]:
    """BARO_ name -> first file:line that reads it."""
    var found = Dict[String, String]()
    var cmd = "cd '" + r + "' && grep -rnoE --include='*.mojo' --include='*.rs' --include='*.sh' --include=baro --include=baro-multi-serve --exclude-dir=target --exclude-dir=tests --exclude-dir=testdata "
    cmd += "'(\\(\"|get_defined_[a-z]+\\[\"|\\$\\{?|-D ?)BARO_[A-Z0-9_]+' serve kernels tools face embed cpu tools/baro tools/baro-multi-serve 2>/dev/null | LC_ALL=C sort -t: -k1,1 -k2,2n"
    for ln in sh(cmd):
        var parts = ln.split(":")
        var i = ln.find("BARO_")
        if len(parts) < 3 or i < 0:
            continue
        var name = String(ln[byte=i:])
        if not name.endswith("_") and name not in found:
            found[name] = String(parts[0]) + ":" + String(parts[1])
    return found^


def need(t: Dict[String, TomlValue], fields: String, step: String, who: String) raises:
    for f in fields.split(" "):
        if String(f) not in t:
            fail(step, who + " lacks " + String(f))


def render(r: String, mut problems: List[String]) raises -> String:
    var sets = parse(read(r + "/docs/settings.toml"))["setting"].as_array()
    var titles = List[String]()
    var guis = load_gui(r, titles)
    var cdoc = parse(read(r + "/docs/operate-capabilities.toml"))
    var caps = cdoc["capability"].as_array()
    var flags = cdoc["flag"].as_array()
    var reads = scan_reads(r)
    var keys = List[String]()
    for s in sets:
        keys.append(tstr(s.as_table(), "key"))
    var cap_of = Dict[String, Int]()
    for i in range(len(caps)):
        var t = caps[i].as_table()
        need(t, "id name enable default best status gui check source settings", "capability", tstr(t, "id"))
        if String(" WORKS PARTIAL OFF FAILS ").find(" " + tstr(t, "status") + " ") < 0:
            fail("capability", tstr(t, "id") + " status " + tstr(t, "status"))
        var gp = gui_problem(tstr(t, "gui"), titles)
        if gp != "":
            problems.append("gui: capability " + tstr(t, "id") + " gui " + gp)
        for k in t["settings"].as_array():
            var n = k.as_string()
            if not has(keys, n) and n not in reads:
                fail("capability", tstr(t, "id") + " names " + n + ": not in docs/settings.toml and not read by the code")
            if n not in cap_of:
                cap_of[n] = i
    for f in flags:
        var t = f.as_table()
        need(t, "tool flag meaning setting gui", "flag", tstr(t, "flag"))
        var s = tstr(t, "setting")
        if s != "" and s != "any env key" and not has(keys, s):
            fail("flag", tstr(t, "flag") + " names setting " + s)
        var gp = gui_problem(tstr(t, "gui"), titles)
        if gp != "":
            problems.append("gui: flag " + tstr(t, "flag") + " gui " + gp)
    var o = String("# mojo-baro operate audit\n\n")
    o += "Generated by `tools/operate-audit.mojo` from `docs/settings.toml` (every setting) and `docs/operate-capabilities.toml` (capabilities, flags,\n"
    o += "best standards). Edit those, then rebuild and run the tool; `--check` fails when this file is stale. Status words are those of `docs/CAPABILITIES.md`:\n"
    o += "WORKS, PARTIAL, OFF (works, default off), FAILS. \"Best standard\" is the repo's own measured recommendation with its source; where none was\n"
    o += "measured the row says so.\n\n## 1. Capabilities\n\n"
    o += head(["capability", "how to turn it on", "default", "best standard (measured reason, source)", "status", "in GUI?", "check"])
    var missing = String("")
    var nm = 0
    for c in caps:
        var t = c.as_table()
        o += row(["**" + tstr(t, "name") + "**", tstr(t, "enable"), tstr(t, "default"), tstr(t, "best") + " [" + tstr(t, "source") + "]", tstr(t, "status"), tstr(t, "gui"), tstr(t, "check")])
        if tstr(t, "gui").startswith("MISSING"):
            missing += "- **" + tstr(t, "name") + "**: " + tstr(t, "gui") + "\n"
            nm += 1
    o += "\n## 2. Every setting\n\n" + String(len(sets)) + " entries of `docs/settings.toml`. Kind: env (engine, read at run time), build (`-D` flag, rebuild), server-env (baro-serve),\n"
    o += "shell (`tools/baro`), request (a request field), external (read by MAX). Internal = status bench-only (benches, tests, probes).\n"
    o += "In GUI?: read from `serve/web/settings-data.json` (made by `tools/settings-gui.mojo`): `yes (control)` the GUI sets it, `yes (shown, read-only: REASON)` the GUI shows and explains it. `web` names the tab of the web settings page, `face` the tab of the face (`tools/baro gui`, `face/settings.mojo`); `advanced` = behind the Show advanced toggle.\n\n"
    o += head(["setting", "kind", "default", "restart", "status", "best standard", "in GUI?", "check"])
    var dead = List[String]()
    var sc = 0
    var sr = 0
    for s in sets:
        var t = s.as_table()
        var key = tstr(t, "key")
        var status = tstr(t, "status")
        var kind = tstr(t, "kind")
        var best = String("internal, no standard") if status == "bench-only" else String("none recorded")
        var chk = String("-")
        if key in cap_of:
            var ct = caps[cap_of[key]].as_table()
            best = tstr(ct, "name") + ": see section 1"
            chk = tstr(ct, "check")
        var g = guis.get(key, "MISSING")
        if g == "MISSING":
            problems.append("gui: setting " + key + " is not in serve/web/settings-data.json (MISSING)")
        o += row(["`" + key + "`", kind, dval(t), "yes" if t["restart"].as_bool() else "no", status + (" (internal)" if status == "bench-only" else ""), best, g, chk])
        if g.startswith("yes (control)"):
            sc += 1
        elif g.startswith("yes (shown"):
            sr += 1
        if (kind == "env" or kind == "build" or kind == "server-env" or kind == "shell") and status != "bench-only" and key not in reads:
            dead.append(key + " (" + kind + ", " + status + ")")
    o += "\n## 3. Command-line flags\n\n" + head(["tool", "flag", "what it does", "same as setting", "in GUI?"])
    for f in flags:
        var t = f.as_table()
        o += row([tstr(t, "tool"), "`" + tstr(t, "flag") + "`", tstr(t, "meaning"), "`" + tstr(t, "setting") + "`" if tstr(t, "setting") != "" else "none", tstr(t, "gui")])
    var undoc = List[String]()
    for e in reads.items():
        if not has(keys, e.key):
            undoc.append(e.key)
    sort(undoc)
    sort(dead)
    if len(undoc) > 0:
        problems.append("undocumented: " + String(len(undoc)) + " names the code reads are not in docs/settings.toml, first " + undoc[0])
    var cc = 0
    var cr = 0
    for c in caps:
        var g = tstr(c.as_table(), "gui")
        cc += 1 if g.startswith("yes (control)") else 0
        cr += 1 if g.startswith("yes (shown") else 0
    var fc = 0
    var fr = 0
    for f in flags:
        var g = tstr(f.as_table(), "gui")
        fc += 1 if g.startswith("yes (control)") else 0
        fr += 1 if g.startswith("yes (shown") else 0
    o += "\n## 4. Gaps\n\n### In the GUI, by kind\n\n" + head(["table", "yes (control)", "yes (shown, read-only)", "rows"])
    o += row(["settings", String(sc), String(sr), String(len(sets))]) + row(["capabilities", String(cc), String(cr), String(len(caps))]) + row(["flags", String(fc), String(fr), String(len(flags))])
    o += "\n### Read by the code, not in `docs/settings.toml` (" + String(len(undoc)) + ")\n\n"
    o += "Found by the scan described at the top of `tools/operate-audit.mojo` (production directories). `tools/settings-check` covers `serve/*.mojo`, `kernels/`,\n"
    o += "`tools/*.mojo`, `serve/src/*.rs` and `tools/baro`, but not `serve/src/bin/`, `face/`, `cpu/`, `embed/` or other shell scripts.\n\n" + head(["name", "read at"])
    for n in undoc:
        o += row(["`" + n + "`", reads[n]])
    o += "\n### Documented, not read by the scanned code (" + String(len(dead)) + ")\n\n"
    o += "Settings of kind env, build, server-env or shell, not bench-only, with no read in the scanned directories (a bench, a lab or MAX itself may read them).\n\n"
    for d in dead:
        o += "- `" + d + "`\n"
    o += "- none\n" if len(dead) == 0 else ""
    o += "\n### Documented, read, and does nothing\n\n"
    for c in caps:
        if tstr(c.as_table(), "id") == "penalties":
            o += "- " + tstr(c.as_table(), "name") + ": " + tstr(c.as_table(), "best") + "\n"
    o += "\n### Capabilities missing from the GUI (" + String(nm) + ")\n\n" + missing
    return o^


def render_caps(r: String) raises -> String:
    var caps = parse(read(r + "/docs/operate-capabilities.toml"))["capability"].as_array()
    var o = String("# Capabilities, settings and best standards\n\nGenerated by `tools/operate-audit.mojo` from `docs/operate-capabilities.toml`; do not edit. The full table with the GUI column is `docs/OPERATE-AUDIT.md` in the repo.\n\n")
    for c in caps:
        var t = c.as_table()
        o += "## " + tstr(t, "id") + ": " + tstr(t, "name") + "\n\n"
        o += "- Enable: " + tstr(t, "enable") + "\n- Default: " + tstr(t, "default") + "\n- Best standard: " + tstr(t, "best") + "\n"
        o += "- Status: " + tstr(t, "status") + "\n- In the GUI: " + tstr(t, "gui") + "\n- Check: " + tstr(t, "check") + "\n- Source: " + tstr(t, "source") + "\n\n"
    return o^


def main() raises:
    var args = argv()
    var r = String(run("dirname -- \"$(dirname -- \"$(realpath -- '" + String(args[0]) + "')\")\"").strip())
    var check = False
    var i = 1
    while i < len(args):
        if String(args[i]) == "--check":
            check = True
        elif String(args[i]) == "--root" and i + 1 < len(args):
            r = String(args[i + 1])
            i += 1
        else:
            print("usage: operate-audit [--root DIR] [--check]")
            exit(1)
        i += 1
    var problems = List[String]()
    var text = render(r, problems)
    var caps_text = render_caps(r)
    var path = r + "/docs/OPERATE-AUDIT.md"
    var cpath = r + "/skills/mojo-baro-operate/references/capabilities.md"
    if check:
        if len(problems) > 0:
            print("FAIL " + problems[0] + (" (and " + String(len(problems) - 1) + " more)" if len(problems) > 1 else ""))
            for k in range(1, min(len(problems), 6)):
                print("  also " + problems[k])
            exit(1)
        if not exists(path) or read(path) != text:
            fail("stale", "docs/OPERATE-AUDIT.md differs from the data: rebuild and run .work/operate-audit")
        if not exists(cpath) or read(cpath) != caps_text:
            fail("stale", "skills/mojo-baro-operate/references/capabilities.md differs from the data: rebuild and run .work/operate-audit")
        print("PASS operate-audit")
        return
    with open(path, "w") as f:
        f.write(text)
    with open(cpath, "w") as f:
        f.write(caps_text)
    print("wrote docs/OPERATE-AUDIT.md (" + String(len(text.split("\n"))) + " lines) and the skill's references/capabilities.md")
