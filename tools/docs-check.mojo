# docs-check: keeps the docs and the mojo-baro skills in order. Three checks, each exits 1 with FAIL lines on a miss.
# build: mojo build tools/docs-check.mojo -I . -o .work/docs-check
#
# usage: .work/docs-check links [--root DIR]               every relative markdown link in docs/**/*.md, README.md,
#                                                          CONTRIBUTING.md and skills/**/*.md resolves (anchors cut; code spans
#                                                          and fenced blocks, any URL scheme (http:, https:, mailto:, file:) and
#                                                          GitHub web paths (../../issues ...) skipped; ~/ is $HOME)
#        .work/docs-check index [--check] [--root DIR]     print the index skeleton `- [path](path): first heading`; with --check
#                                                          every docs/**/*.md except docs/README.md is linked from docs/README.md
#                                                          and every path docs/README.md links exists
#        .work/docs-check skill FILE [--repo DIR]          every backticked word of a skill that is a path (~/..., or starting
#                                                          with docs/ tools/ bench/ serve/ kernels/ face/ profiles/ skills/ cpu/
#                                                          embed/) exists; .work/ paths are build outputs and are skipped
# falsifier: a scratch tree with one broken link, one unlisted doc and one skill with a dead path must print FAIL for each
# (docs/lanes/2026-12-02-settings/docs.md has the commands).
from std.sys import argv, exit
from std.subprocess import run
from std.os import getenv
from std.os.path import exists
from std.collections import Dict


def read(path: String) raises -> String:
    with open(path, "r") as f:
        return f.read()


def split(s: String, sep: String) -> List[String]:
    var o = List[String]()
    for x in s.split(sep):
        o.append(String(x))
    return o^


def sh_lines(cmd: String) raises -> List[String]:
    var o = List[String]()
    for l in split(String(run(cmd)), "\n"):
        var s = String(l.strip())
        if s != "":
            o.append(s)
    return o^


def cut(s: String, a: Int, b: Int) -> String:
    return String(s[byte=a:b])


def dirname(p: String) -> String:
    var b = p.as_bytes()
    var i = len(b) - 1
    while i >= 0 and b[i] != 47:
        i -= 1
    if i <= 0:
        return String("/")
    return String(p[byte=0:i])


def norm(p: String) -> String:
    var parts = List[String]()
    for seg in split(p, "/"):
        if seg == "" or seg == ".":
            continue
        if seg == "..":
            if len(parts) > 0:
                _ = parts.pop()
            continue
        parts.append(seg)
    var o = String("")
    for s in parts:
        o += "/" + s
    return o if o != "" else String("/")


def present(p: String) -> Bool:
    if exists(p):
        return True
    try:
        return String(run("test -L '" + p + "' && echo y || true")).strip() == "y"
    except:
        return False


struct Fence:
    var on: Bool
    var ch: UInt8
    var n: Int

    def __init__(out self):
        self.on = False
        self.ch = 0
        self.n = 0

    def skip(mut self, line: String) -> Bool:
        var s = String(line.strip())
        var b = s.as_bytes()
        var c: UInt8 = 0
        var k = 0
        if len(b) > 0 and (b[0] == 96 or b[0] == 126):
            c = b[0]
            while k < len(b) and b[k] == c:
                k += 1
        if k >= 3:
            var rest = String(s[byte=k:])
            if self.on:
                if c == self.ch and k >= self.n and String(rest.strip()) == "":
                    self.on = False
                return True
            if c == 96 and "`" in rest:
                return False
            self.on = True
            self.ch = c
            self.n = k
            return True
        return self.on


def scan(line: String, mut spans: List[String]) -> String:
    var b = line.as_bytes()
    var n = len(b)
    var out = List[UInt8]()
    var i = 0
    while i < n:
        if b[i] == 96:
            var j = i
            while j < n and b[j] == 96:
                j += 1
            var run_len = j - i
            var k = j
            var close = -1
            while k < n:
                if b[k] == 96:
                    var m = k
                    while m < n and b[m] == 96:
                        m += 1
                    if m - k == run_len:
                        close = k
                        break
                    k = m
                else:
                    k += 1
            if close < 0:
                for _ in range(run_len):
                    out.append(32)
                i = j
            else:
                spans.append(String(unsafe_from_utf8=List[UInt8](b[j:close])))
                for _ in range(close + run_len - i):
                    out.append(32)
                i = close + run_len
        else:
            out.append(b[i])
            i += 1
    return String(unsafe_from_utf8=out)


def line_targets(masked: String) -> List[String]:
    var b = masked.as_bytes()
    var n = len(b)
    var o = List[String]()
    var open_seen = False
    var i = 0
    while i < n:
        if b[i] == 91:
            open_seen = True
        elif b[i] == 93 and open_seen and i + 1 < n and b[i + 1] == 40:
            var j = i + 2
            var depth = 1
            while j < n:
                if b[j] == 40:
                    depth += 1
                elif b[j] == 41:
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            if depth == 0:
                var raw = String(String(masked[byte=i + 2:j]).strip())
                if raw.startswith("<"):
                    var e = raw.find(">")
                    raw = String(raw[byte=1:e]) if e > 0 else String(raw[byte=1:])
                else:
                    var sp = raw.find(" ")
                    if sp > 0:
                        raw = cut(raw, 0, sp)
                if raw != "":
                    o.append(raw)
                i = j
        i += 1
    return o^


def file_targets(text: String) -> List[String]:
    var o = List[String]()
    var fence = Fence()
    for line in split(text, "\n"):
        if fence.skip(line):
            continue
        var spans = List[String]()
        var masked = scan(line, spans)
        for t in line_targets(masked):
            o.append(t)
    return o^


def clean_target(t: String) -> String:
    var low = t.lower()
    if low.startswith("//") or low.startswith("#"):
        return String("")
    var slash = low.find("/")
    var colon = low.find(":")
    if colon > 0 and (slash < 0 or colon < slash):
        return String("")
    for web in ["../../issues", "../../pull", "../../actions", "../../discussions", "../../wiki", "../../releases"]:
        if low.startswith(web):
            return String("")
    var s = t
    var h = s.find("#")
    if h >= 0:
        s = cut(s, 0, h)
    var q = s.find("?")
    if q >= 0:
        s = cut(s, 0, q)
    return String(s.replace("%20", " "))


def resolve(root: String, fdir: String, target: String) -> String:
    if target.startswith("~/"):
        return norm(getenv("HOME") + cut(target, 1, target.byte_length()))
    if target.startswith("/"):
        return target if present(target) else norm(root + target)
    return norm(fdir + "/" + target)


def rel_of(root: String, p: String) -> String:
    if p.startswith(root + "/"):
        return String(p[byte=root.byte_length() + 1:])
    return p


def md_files(root: String) raises -> List[String]:
    var cmd = "cd '" + root + "' && { find docs skills -name '*.md' -type f 2>/dev/null; ls README.md CONTRIBUTING.md 2>/dev/null; true; } | LC_ALL=C sort"
    return sh_lines(cmd)


def docs_all(root: String) raises -> List[String]:
    return sh_lines("cd '" + root + "' && { find docs -name '*.md' 2>/dev/null; true; } | LC_ALL=C sort")


def cmd_links(root: String) raises -> Int:
    var files = md_files(root)
    var n = 0
    var bad = 0
    for rel in files:
        var abs = root + "/" + rel
        for t in file_targets(read(abs)):
            var tgt = clean_target(t)
            if tgt == "":
                continue
            n += 1
            if not present(resolve(root, dirname(abs), tgt)):
                print("FAIL links: " + rel + " -> " + t)
                bad += 1
    if bad > 0:
        print("FAIL links: " + String(bad) + " broken of " + String(n) + " links in " + String(len(files)) + " files")
        return 1
    print("PASS links: " + String(n) + " links in " + String(len(files)) + " files")
    return 0


def first_heading(text: String) -> String:
    var fence = Fence()
    for line in split(text, "\n"):
        if fence.skip(line):
            continue
        var s = String(line.strip())
        if s.startswith("#"):
            var b = s.as_bytes()
            var k = 0
            while k < len(b) and b[k] == 35:
                k += 1
            return String(String(s[byte=k:]).strip())
    return String("(no heading)")


def cmd_index(root: String, check: Bool) raises -> Int:
    var entries = List[String]()
    for d in docs_all(root):
        if d != "docs/README.md":
            entries.append(d)
    if not check:
        for d in entries:
            var head = String("(link target not readable)")
            try:
                head = first_heading(read(root + "/" + d))
            except:
                pass
            var r = String(d[byte=5:])
            print("- [" + r + "](" + r + "): " + head)
        return 0
    var readme = root + "/docs/README.md"
    if not exists(readme):
        print("FAIL index: docs/README.md does not exist")
        return 1
    var listed = Dict[String, Bool]()
    var bad = 0
    for t in file_targets(read(readme)):
        var tgt = clean_target(t)
        if tgt == "":
            continue
        var p = resolve(root, root + "/docs", tgt)
        if not present(p):
            print("FAIL index: docs/README.md lists " + t + " which does not exist")
            bad += 1
        listed[rel_of(root, p)] = True
    for d in entries:
        if d not in listed:
            print("FAIL index: " + d + " is not listed in docs/README.md")
            bad += 1
    if bad > 0:
        print("FAIL index: " + String(bad) + " problems, " + String(len(entries)) + " docs")
        return 1
    print("PASS index: " + String(len(entries)) + " entries")
    return 0


def word_path(w0: String) -> String:
    var w = String(w0.strip())
    var cut_at = w.find(":")
    if cut_at > 0:
        w = cut(w, 0, cut_at)
    while w.byte_length() > 0 and (w.endswith(".") or w.endswith(",") or w.endswith(";") or w.endswith(")")):
        w = cut(w, 0, w.byte_length() - 1)
    while w.startswith("(") or w.startswith("\\"):
        w = cut(w, 1, w.byte_length())
    for bad in ["*", "?", "[", "]", "{", "}", "<", ">", "$", "|", "\"", "'", "=", "...", "/.work/", "\\"]:
        if bad in w:
            return String("")
    var ok = w.startswith("~/")
    for p in ["docs/", "tools/", "bench/", "serve/", "kernels/", "face/", "profiles/", "skills/", "cpu/", "embed/"]:
        if w.startswith(p):
            ok = True
    return w if ok else String("")


def cmd_skill(path: String, repo: String) raises -> Int:
    if not exists(path):
        print("FAIL skill: " + path + " does not exist")
        return 1
    var home = getenv("HOME")
    var seen = Dict[String, Bool]()
    var bad = 0
    var fence = Fence()
    for line in split(read(path), "\n"):
        if fence.skip(line):
            continue
        var spans = List[String]()
        _ = scan(line, spans)
        for sp in spans:
            for w in split(sp, " "):
                var p = word_path(w)
                if p == "" or p in seen:
                    continue
                seen[p] = True
                var full = (home + String(p[byte=1:])) if p.startswith("~/") else (repo + "/" + p)
                if not present(full):
                    print("FAIL skill: " + path + ": " + p + " does not exist")
                    bad += 1
    if bad > 0:
        print("FAIL skill: " + String(bad) + " dead paths of " + String(len(seen)) + " in " + path)
        return 1
    print("PASS skill: " + String(len(seen)) + " paths in " + path)
    return 0


def usage() raises:
    print("usage: docs-check links [--root DIR] | index [--check] [--root DIR] | skill FILE [--repo DIR]")
    exit(1)


def run_main() raises:
    var args = argv()
    var root = String(run("dirname -- \"$(dirname -- \"$(realpath -- '" + String(args[0]) + "')\")\"").strip())
    if len(args) < 2:
        usage()
    var cmd = String(args[1])
    var check = False
    var file = String("")
    var i = 2
    while i < len(args):
        var a = String(args[i])
        if (a == "--root" or a == "--repo") and i + 1 < len(args):
            root = String(run("realpath -- '" + String(args[i + 1]) + "'").strip())
            i += 1
        elif a == "--check" and cmd == "index":
            check = True
        elif cmd == "skill" and file == "" and not a.startswith("--"):
            file = a
        else:
            usage()
        i += 1
    if cmd == "links":
        exit(cmd_links(root))
    elif cmd == "index":
        exit(cmd_index(root, check))
    elif cmd == "skill" and file != "":
        exit(cmd_skill(file, root))
    usage()


def main():
    try:
        run_main()
    except e:
        print("FAIL docs-check: " + String(e))
        exit(1)
