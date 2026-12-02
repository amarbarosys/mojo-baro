# settings-gui: writes serve/web/settings-data.json, the one list the web settings page, baro-serve and the supervisor read,
# from docs/settings.toml (every setting and preset), docs/settings-template.toml (section = [settings.KEY].group) and
# docs/operate-capabilities.toml (flags, capabilities, [[serve_arg]]). TOML via the vendored toml/ package, JSON text via json/.
# build: mojo build tools/settings-gui.mojo -I . -o .work/settings-gui
#
# usage: .work/settings-gui                       write serve/web/settings-data.json, print `wrote ... (N settings, P presets, F flags, C capabilities)`
#        .work/settings-gui --check               exit 1 with `FAIL stale: ...` when the file differs from a fresh render, else `PASS settings-gui: N settings`
#        .work/settings-gui --root DIR [--check]  another tree (the falsifier in tools/ci-checks.sh uses a copy)
# Format and field rules: docs/design/settings-lane.md section 4. A settings group that no tab lists is `FAIL tabs: group X has no tab`.
from std.sys import argv, exit
from std.subprocess import run
from std.os.path import exists
from std.collections import Dict
from json import Json
from toml import parse, TomlValue


def fail(step: String, why: String) raises:
    print("FAIL " + step + ": " + why)
    exit(1)


def read(path: String) raises -> String:
    with open(path, "r") as f:
        return f.read()


def tstr(t: Dict[String, TomlValue], k: String) raises -> String:
    return t[k].as_string() if k in t and t[k].is_string() else ""


def sval(v: TomlValue) raises -> String:
    """A scalar as the text a control edits (same rule as face/settings.mojo _s)."""
    if v.is_string():
        return v.as_string()
    if v.is_int():
        return String(v.as_int())
    if v.is_float():
        return String(v.as_float())
    if v.is_bool():
        return String("true") if v.as_bool() else String("false")
    raise Error("not a scalar")


def jstr(s: String) -> String:
    return Json.of(s).dumps()


def jnum(t: Dict[String, TomlValue], k: String) raises -> String:
    if k not in t:
        return "null"
    var v = t[k].copy()
    if v.is_int():
        return String(v.as_int())
    if v.is_float():
        return Json.of(v.as_float()).dumps()
    raise Error(k + " is not a number")


def jtext(t: Dict[String, TomlValue], k: String) raises -> String:
    """A JSON string of the field, `null` when absent."""
    return jstr(sval(t[k])) if k in t else "null"


def jlist(t: Dict[String, TomlValue], k: String) raises -> String:
    var o = String("[")
    if k in t:
        var first = True
        for x in t[k].as_array():
            o += ("" if first else ",") + jstr(sval(x))
            first = False
    return o + "]"


def need(t: Dict[String, TomlValue], fields: String, step: String, who: String) raises:
    for f in fields.split(" "):
        if String(f) not in t:
            fail(step, who + " lacks " + String(f))


def block(items: List[String]) -> String:
    var o = String("[\n")
    for i in range(len(items)):
        o += items[i] + (",\n" if i + 1 < len(items) else "\n")
    return o + "]"


def tabs() -> List[String]:
    return [
        '{"id":"sampling","title":"Chat request","groups":["sampling"]}',
        '{"id":"engine","title":"Engine","groups":["engine"]}',
        '{"id":"model","title":"Model","groups":["model"]}',
        '{"id":"front","title":"Server","groups":["front"]}',
        '{"id":"tools","title":"Tools","groups":["tools"]}',
        '{"id":"launch","title":"Launch","groups":[]}',
        '{"id":"capabilities","title":"Capabilities","groups":[]}',
    ]


def tab_groups() -> List[String]:
    return ["sampling", "engine", "model", "front", "tools"]


def path_json(key: String) -> String:
    """The request-body path of a request key: sampling.X and request.X -> [X], any other dotted key -> its segments."""
    var parts = List[String]()
    for p in key.split("."):
        parts.append(String(p))
    var from_at = 1 if len(parts) > 1 and (parts[0] == "sampling" or parts[0] == "request") else 0
    var o = String("[")
    for i in range(from_at, len(parts)):
        o += ("" if i == from_at else ",") + jstr(parts[i])
    return o + "]"


def setting_json(t: Dict[String, TomlValue], section: String) raises -> String:
    var key = tstr(t, "key")
    var kind = tstr(t, "kind")
    var request = kind == "request"
    var o = String('{"key":') + jstr(key) + ',"group":' + jstr(tstr(t, "group")) + ',"section":' + jstr(section)
    o += ',"label":' + jstr(tstr(t, "label")) + ',"type":' + jstr(tstr(t, "type")) + ',"kind":' + jstr(kind)
    o += ',"default":' + jtext(t, "default") + ',"min":' + jnum(t, "min") + ',"max":' + jnum(t, "max")
    o += ',"choices":' + jlist(t, "choices") + ',"restart":' + ("true" if "restart" in t and t["restart"].as_bool() else "false")
    o += ',"level":' + jstr(tstr(t, "level") if "level" in t else "basic") + ',"status":' + jstr(tstr(t, "status") if "status" in t else "stable")
    o += ',"lock":' + jstr(tstr(t, "lock")) + ',"models":' + jlist(t, "models")
    o += ',"path":' + (path_json(key) if request else "null")
    o += ',"wire":' + (jstr(tstr(t, "wire") if "wire" in t else "scalar") if request else '""')
    if "secret" in t and t["secret"].is_bool() and t["secret"].as_bool():
        o += ',"secret":true'
    o += ',"summary":' + jstr(tstr(t, "summary")) + ',"help":' + jstr(tstr(t, "help")) + "}"
    return o^


def preset_json(t: Dict[String, TomlValue]) raises -> String:
    var o = String('{"name":') + jstr(tstr(t, "name")) + ',"group":' + jstr(tstr(t, "group")) + ',"summary":' + jstr(tstr(t, "summary")) + ',"values":{'
    var first = True
    for e in t["values"].as_table().items():
        o += ("" if first else ",") + jstr(e.key) + ":" + jstr(sval(e.value))
        first = False
    return o + "}}"


def render(r: String, mut counts: List[Int]) raises -> String:
    var root = parse(read(r + "/docs/settings.toml"))
    var cdoc = parse(read(r + "/docs/operate-capabilities.toml"))
    var tpl = parse(read(r + "/docs/settings-template.toml"))
    var section = Dict[String, String]()
    if "settings" in tpl:
        for e in tpl["settings"].as_table().items():
            var tt = e.value.as_table()
            if "group" in tt and tt["group"].is_string():
                section[e.key] = tt["group"].as_string()
    var groups = tab_groups()
    var seen = Dict[String, Bool]()
    var settings = List[String]()
    for s in root["setting"].as_array():
        var t = s.as_table()
        var key = tstr(t, "key")
        need(t, "key group label type kind summary", "settings", key if key != "" else "a [[setting]]")
        if key in seen:
            fail("settings", "duplicate key " + key)
        seen[key] = True
        var known = False
        for g in groups:
            known = known or g == tstr(t, "group")
        if not known:
            fail("tabs", "group " + tstr(t, "group") + " has no tab (" + key + ")")
        settings.append(setting_json(t, section.get(key, "")))
    var presets = List[String]()
    for p in root["preset"].as_array():
        var t = p.as_table()
        need(t, "name group summary values", "presets", tstr(t, "name"))
        presets.append(preset_json(t))
    var sargs = List[String]()
    if "serve_arg" in cdoc:
        for a in cdoc["serve_arg"].as_array():
            var t = a.as_table()
            need(t, "flag type summary", "serve_arg", tstr(t, "flag"))
            if tstr(t, "type") != "int" and tstr(t, "type") != "bool" and tstr(t, "type") != "path":
                fail("serve_arg", tstr(t, "flag") + " type " + tstr(t, "type") + " is not int, bool or path")
            sargs.append('{"flag":' + jstr(tstr(t, "flag")) + ',"type":' + jstr(tstr(t, "type")) + ',"min":' + jnum(t, "min") + ',"max":' + jnum(t, "max") + ',"summary":' + jstr(tstr(t, "summary")) + "}")
    var flags = List[String]()
    for f in cdoc["flag"].as_array():
        var t = f.as_table()
        need(t, "tool flag meaning setting gui", "flag", tstr(t, "flag"))
        flags.append('{"tool":' + jstr(tstr(t, "tool")) + ',"flag":' + jstr(tstr(t, "flag")) + ',"meaning":' + jstr(tstr(t, "meaning")) + ',"setting":' + jstr(tstr(t, "setting")) + ',"gui":' + jstr(tstr(t, "gui")) + "}")
    var caps = List[String]()
    for c in cdoc["capability"].as_array():
        var t = c.as_table()
        need(t, "id name enable default best status gui check source settings", "capability", tstr(t, "id"))
        var o = String('{"id":') + jstr(tstr(t, "id")) + ',"name":' + jstr(tstr(t, "name")) + ',"enable":' + jstr(tstr(t, "enable")) + ',"default":' + jstr(tstr(t, "default"))
        o += ',"best":' + jstr(tstr(t, "best")) + ',"status":' + jstr(tstr(t, "status")) + ',"gui":' + jstr(tstr(t, "gui")) + ',"check":' + jstr(tstr(t, "check"))
        caps.append(o + ',"source":' + jstr(tstr(t, "source")) + ',"settings":' + jlist(t, "settings") + "}")
    counts.append(len(settings))
    counts.append(len(presets))
    counts.append(len(flags))
    counts.append(len(caps))
    var o = String('{"version":1,\n"generated_by":"tools/settings-gui.mojo",\n"tabs":') + block(tabs()) + ',\n"settings":' + block(settings)
    o += ',\n"presets":' + block(presets) + ',\n"serve_args":' + block(sargs) + ',\n"flags":' + block(flags) + ',\n"capabilities":' + block(caps) + "\n}\n"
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
            print("usage: settings-gui [--root DIR] [--check]")
            exit(1)
        i += 1
    var counts = List[Int]()
    var text = render(r, counts)
    var path = r + "/serve/web/settings-data.json"
    if check:
        if not exists(path) or read(path) != text:
            fail("stale", "serve/web/settings-data.json differs from docs/settings.toml, docs/settings-template.toml and docs/operate-capabilities.toml: rebuild and run .work/settings-gui")
        print("PASS settings-gui: " + String(counts[0]) + " settings")
        return
    with open(path, "w") as f:
        f.write(text)
    print("wrote serve/web/settings-data.json (" + String(counts[0]) + " settings, " + String(counts[1]) + " presets, " + String(counts[2]) + " flags, " + String(counts[3]) + " capabilities)")
