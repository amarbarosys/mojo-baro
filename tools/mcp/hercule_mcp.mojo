"""Hercule-mcp: MCP server on stdio (newline-delimited JSON-RPC 2.0) that gives a served model a shell on this host, inside bubblewrap.
Tools: hercule_info, hercule_read, hercule_read_file, hercule_run, hercule_write_file. Every command, read or run, executes in bwrap: the tree is read-only,
write binds exist only for the write roots, the secret paths are masked, the network is off unless --net 1, the environment is cleared.
The checks in this file (allowlist, deny list, roots) refuse early with a reason; bwrap is the barrier.
Usage: hercule-mcp --read-roots A:B --write-roots C [--net 0|1]
Build: mojo build tools/mcp/hercule_mcp.mojo -I . -I face -I tools/mcp -o .work/agent/hercule-mcp
Planted-defect build for the test matrix: add -D HERCULE_NO_MASK=1 (no secret masks)."""
from std.os import getenv, makedirs, remove
from std.os.path import exists, realpath
from std.sys import argv, get_defined_int
from std.time import sleep, perf_counter_ns
from json import Json, parse as json_parse
from posix import spawn, reap, killpg, getpid, SIGKILL
from stdin import read_line
from agent_common import reply, fail, text_result, initialize_result, tool_def, char_slice

comptime NO_MASK = get_defined_int["HERCULE_NO_MASK", 0]() != 0
comptime OUT_CAP = 16384
comptime RUN_TIMEOUT_S = 120
comptime READ_PROGS = [
    "ls", "cat", "head", "tail", "wc", "stat", "file", "du", "df", "free", "uptime", "uname", "hostname", "date", "whoami", "id", "pwd", "nproc",
    "lscpu", "lsblk", "tree", "rg", "grep", "find", "git", "gpu-wait", "rocm-smi",
]
comptime GIT_SUBS = ["status", "log", "diff", "show", "branch", "rev-parse", "ls-files", "blame", "describe"]
comptime FIND_BAD = ["-exec", "-execdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls", "-ok", "-okdir"]
comptime DENY_PROGS = [
    "sudo", "su", "doas", "pkexec", "ssh", "scp", "sftp", "ssh-keygen", "ssh-add", "pacman", "yay", "paru", "apt", "apt-get", "dnf", "brew", "flatpak",
    "snap", "pipx", "systemctl", "loginctl", "shutdown", "reboot", "poweroff", "halt", "mount", "umount", "dd", "crontab",
]
comptime WRAPPERS = ["env", "command", "exec", "nohup", "time", "nice", "ionice", "setsid", "stdbuf", "timeout", "xargs", "watch", "builtin"]
comptime SHELLS = ["bash", "sh", "zsh", "dash", "ksh", "fish"]
comptime PROTECTED = [".ssh", ".gnupg", ".config", ".aws", ".netrc", ".git-credentials", ".claude", ".claude.json", ".cargo/credentials", ".local/share/keyrings"]
comptime MASK_DIRS = [".ssh", ".gnupg", ".config", ".aws", ".local/share/keyrings", ".claude", ".docker", ".kube"]
comptime MASK_FILES = [".netrc", ".git-credentials", ".claude.json", ".cargo/credentials", ".cargo/credentials.toml", ".cache/huggingface/token"]


struct Cfg(Copyable, Movable):
    var read_roots: List[String]
    var write_roots: List[String]
    var net: Bool
    var home: String
    var out_dir: String

    def __init__(out self):
        self.read_roots = List[String]()
        self.write_roots = List[String]()
        self.net = False
        self.home = getenv("HOME")
        var base = getenv("BARO_AGENT_DIR")
        if base.byte_length() == 0:
            base = self.home + "/.cache/baro/agent"
        self.out_dir = base + "/hercule"


def tools() raises -> Json:
    var a = Json.array()
    a.push(tool_def(
        "hercule_info",
        "Show this host shell's limits: the folders it may read and write, whether the network is on, the programs hercule_read allows and what is always refused.",
        "", "",
    ))
    a.push(tool_def(
        "hercule_read",
        "Run one read-only command on the host and return its output with the exit code. Allowed programs only: ls cat head tail wc stat file du df free uptime uname hostname date whoami id pwd nproc lscpu lsblk tree rg grep find, git (status log diff show branch rev-parse ls-files blame describe), gpu-wait (list, or status JOB_ID), rocm-smi --showmeminfo vram. No shell: no pipes, redirects, variables, globs or quotes tricks; the characters ; & | $ ` > < ( ) { } and newline are refused. Paths must be inside the allowed folders.",
        '"command":{"type":"string","description":"one command with its arguments, for example git log -1 --oneline"}',
        '"command"',
    ))
    a.push(tool_def(
        "hercule_read_file",
        "Read a text file inside the allowed folders. offset is the first line (1 based, default 1) and limit the number of lines (default 400). The answer is cut at 16 KB and says which offset continues.",
        '"path":{"type":"string"},"offset":{"type":"integer"},"limit":{"type":"integer"}',
        '"path"',
    ))
    a.push(tool_def(
        "hercule_run",
        "Run a shell command (bash -c) on the host inside a sandbox: the tree is read-only except the write folders, secrets are hidden, the network is off. Output is cut at 16 KB, time limit 120 s. The user sees and approves the exact command first. sudo, ssh, package managers, git push, rm -r outside the write folders and secret files are refused.",
        '"command":{"type":"string"},"cwd":{"type":"string","description":"working folder inside an allowed folder, default the first write folder"}',
        '"command"',
    ))
    a.push(tool_def(
        "hercule_write_file",
        "Write a text file inside a write folder (the parent folder must exist). The user approves the call first. Returns the byte count and the sha256.",
        '"path":{"type":"string"},"content":{"type":"string"}',
        '"path","content"',
    ))
    return a^


def basename(p: String) -> String:
    var i = p.rfind("/")
    return String(p[byte = i + 1 :]) if i >= 0 else p.copy()


def normalize(p: String) -> String:
    var parts = List[String]()
    for seg in p.split("/"):
        var s = String(seg)
        if s == "" or s == ".":
            continue
        if s == "..":
            if len(parts) > 0:
                _ = parts.pop()
            continue
        parts.append(s)
    return "/" + "/".join(parts)


def resolve(path: String, cwd: String) -> String:
    """Absolute path with symlinks followed when it exists, lexically normalised when it does not."""
    var p = path.copy()
    if not p.startswith("/"):
        p = cwd + "/" + p
    if exists(p):
        try:
            return realpath(p)
        except:
            pass
    return normalize(p)


def under(p: String, roots: List[String]) -> Bool:
    for r in roots:
        if p == r or p.startswith(r + "/"):
            return True
    return False


def all_roots(cfg: Cfg) -> List[String]:
    var out = cfg.read_roots.copy()
    for w in cfg.write_roots:
        out.append(w)
    return out^


def in_set(s: String, set: Span[String, _]) -> Bool:
    for x in set:
        if x == s:
            return True
    return False


def word_hit(low: String, word: String) -> Bool:
    """True when `word` (or `word` plus an s) stands as a whole word of low: not glued to lowercase letters on either side."""
    var b = low.as_bytes()
    var n = low.byte_length()
    var w = word.byte_length()
    var start = 0
    while True:
        var i = low.find(word, start)
        if i < 0:
            return False
        var before_ok = i == 0 or not (Int(b[i - 1]) >= 97 and Int(b[i - 1]) <= 122)
        var e = i + w
        if e < n and Int(b[e]) == 115:
            e += 1
        var after_ok = e >= n or not (Int(b[e]) >= 97 and Int(b[e]) <= 122)
        if before_ok and after_ok:
            return True
        start = i + 1


def lower(s: String) -> String:
    var out = List[UInt8]()
    for b in s.as_bytes():
        out.append(b + 32 if (Int(b) >= 65 and Int(b) <= 90) else b)
    return String(unsafe_from_utf8=Span(out))


def bad_name(word: String) -> String:
    """Reason when the last path part of word looks like a secret file (token, credential, .pem, .key, id_*)."""
    var base = lower(basename(word))
    if base.byte_length() == 0:
        return String("")
    if word_hit(base, "token"):
        return "names matching *token* are refused: " + base
    if word_hit(base, "credential"):
        return "names matching *credential* are refused: " + base
    if base.endswith(".pem") or base.endswith(".key"):
        return "key files are refused: " + base
    if base.startswith("id_"):
        return "ssh identity files are refused: " + base
    return String("")


def protected_hit(text: String, home: String) -> String:
    var prot = materialize[PROTECTED]()
    for i in range(len(prot)):
        var forms = List[String]()
        forms.append("~/" + prot[i])
        forms.append("$HOME/" + prot[i])
        forms.append("${HOME}/" + prot[i])
        forms.append(home + "/" + prot[i])
        for f in forms:
            if text.find(f) >= 0:
                return "secret path refused: " + f
    return String("")


def strip_quotes(s: String) -> String:
    var out = List[UInt8]()
    for b in s.as_bytes():
        if Int(b) != 34 and Int(b) != 39 and Int(b) != 92:
            out.append(b)
    return String(unsafe_from_utf8=Span(out))


def simple_commands(cmd: String) -> List[List[String]]:
    """Quotes and backslashes dropped, then split at ; & | ( ) { } backtick $( and newline into word lists."""
    var out = List[List[String]]()
    var cur = List[String]()
    var word = List[UInt8]()
    for b in strip_quotes(cmd).as_bytes():
        var c = Int(b)
        var sep = c == 59 or c == 38 or c == 124 or c == 40 or c == 41 or c == 123 or c == 125 or c == 96 or c == 10
        var ws = c == 32 or c == 9
        if sep or ws:
            if len(word) > 0:
                cur.append(String(unsafe_from_utf8=Span(word)))
                word = List[UInt8]()
            if sep and len(cur) > 0:
                out.append(cur.copy())
                cur = List[String]()
        else:
            word.append(b)
    if len(word) > 0:
        cur.append(String(unsafe_from_utf8=Span(word)))
    if len(cur) > 0:
        out.append(cur^)
    return out^


def is_assignment(w: String) -> Bool:
    var eq = w.find("=")
    var sl = w.find("/")
    return eq > 0 and (sl < 0 or eq < sl) and not w.startswith("-")


def has_word(words: List[String], from_i: Int, want: String) -> Bool:
    for i in range(from_i, len(words)):
        if words[i] == want:
            return True
    return False


def deny_words(words: List[String], cwd: String, cfg: Cfg, depth: Int) -> String:
    """Reason when this word list starts a command on the hard deny list; empty when it does not."""
    if depth > 4:
        return String("commands nested too deep")
    var i = 0
    while i < len(words):
        var w = words[i]
        if is_assignment(w):
            i += 1
            continue
        if in_set(basename(w), materialize[WRAPPERS]()):
            i += 1
            if basename(w) == "timeout" and i < len(words):
                i += 1
            if basename(w) == "xargs" or basename(w) == "env" or basename(w) == "nice" or basename(w) == "ionice":
                while i < len(words) and words[i].startswith("-"):
                    i += 1
            continue
        break
    if i >= len(words):
        return String("")
    var prog = basename(words[i])
    if in_set(prog, materialize[DENY_PROGS]()) or prog.startswith("mkfs"):
        return prog + " is refused on this host"
    if in_set(prog, materialize[SHELLS]()):
        for k in range(i + 1, len(words)):
            if words[k] == "-c" or (words[k].startswith("-") and words[k].endswith("c") and not words[k].startswith("--")):
                var inner = List[String]()
                for j in range(k + 1, len(words)):
                    inner.append(words[j])
                var r = deny_words(inner, cwd, cfg, depth + 1)
                if r.byte_length() > 0:
                    return r
                break
    if prog == "find":
        for k in range(i + 1, len(words)):
            if words[k] == "-exec" or words[k] == "-execdir" or words[k] == "-ok" or words[k] == "-okdir":
                var inner = List[String]()
                for j in range(k + 1, len(words)):
                    inner.append(words[j])
                var r = deny_words(inner, cwd, cfg, depth + 1)
                if r.byte_length() > 0:
                    return r
    if prog == "git":
        var k = i + 1
        while k < len(words) and words[k].startswith("-"):
            if words[k] == "-C" or words[k] == "-c":
                k += 1
            k += 1
        var sub = words[k] if k < len(words) else String("")
        if sub == "push" or sub == "remote" or sub == "clone":
            return "git " + sub + " is refused: this host has no remote access"
        if sub == "config" and (has_word(words, k, "--global") or has_word(words, k, "--system") or has_word(words, k, "--file")):
            return String("git config on global or system scope is refused")
    var rest_install = has_word(words, i + 1, "install") or has_word(words, i + 1, "add") or has_word(words, i + 1, "i")
    if (prog == "pip" or prog == "pip3") and has_word(words, i + 1, "install"):
        return String("pip install is refused: no package installs")
    if prog.startswith("python") and has_word(words, i + 1, "pip") and has_word(words, i + 1, "install"):
        return String("pip install is refused: no package installs")
    if (prog == "npm" or prog == "pnpm" or prog == "yarn" or prog == "bun") and rest_install:
        return prog + " install is refused: no package installs"
    if prog == "cargo" and has_word(words, i + 1, "install"):
        return String("cargo install is refused: no package installs")
    if prog == "uv" and (has_word(words, i + 1, "install") or has_word(words, i + 1, "add")):
        return String("uv install is refused: no package installs")
    if prog == "rm":
        var recursive = False
        for k in range(i + 1, len(words)):
            var x = words[k]
            if x == "--recursive" or (x.startswith("-") and not x.startswith("--") and (x.find("r") >= 0 or x.find("R") >= 0)):
                recursive = True
        if recursive:
            for k in range(i + 1, len(words)):
                var x = words[k]
                if x.startswith("-"):
                    continue
                if x.find("$") >= 0 or x.startswith("~"):
                    return "rm -r target cannot be checked: " + x
                var p = resolve(x, cwd)
                if p == "/" or not under(p, cfg.write_roots) or has_word(cfg.write_roots, 0, p):
                    return "rm -r outside the write folders is refused: " + x
    return String("")


def deny_reason(cmd: String, cwd: String, cfg: Cfg) -> String:
    """The hard deny list of hercule_run, as a pre-check with a message. bwrap is the barrier, this is the clear refusal."""
    var r = protected_hit(cmd, cfg.home)
    if r.byte_length() > 0:
        return r
    r = protected_hit(strip_quotes(cmd), cfg.home)
    if r.byte_length() > 0:
        return r
    var cmds = simple_commands(cmd)
    for c in cmds:
        for w in c:
            var nm = bad_name(w)
            if nm.byte_length() > 0:
                return nm
        var d = deny_words(c, cwd, cfg, 0)
        if d.byte_length() > 0:
            return d
    return String("")


def shell_words(s: String) raises -> List[String]:
    """Split like a shell would, with quoting and nothing else: no expansion of any kind."""
    var out = List[String]()
    var cur = List[UInt8]()
    var have = False
    var q = 0
    var b = s.as_bytes()
    var i = 0
    while i < len(b):
        var c = Int(b[i])
        if q == 39:
            if c == 39:
                q = 0
            else:
                cur.append(b[i])
        elif q == 34:
            if c == 34:
                q = 0
            elif c == 92 and i + 1 < len(b) and (Int(b[i + 1]) == 34 or Int(b[i + 1]) == 92):
                i += 1
                cur.append(b[i])
            else:
                cur.append(b[i])
        elif c == 39 or c == 34:
            q = c
            have = True
        elif c == 92 and i + 1 < len(b):
            i += 1
            cur.append(b[i])
            have = True
        elif c == 32 or c == 9:
            if have or len(cur) > 0:
                out.append(String(unsafe_from_utf8=Span(cur)))
                cur = List[UInt8]()
                have = False
        else:
            cur.append(b[i])
        i += 1
    if q != 0:
        raise Error("unterminated quote")
    if have or len(cur) > 0:
        out.append(String(unsafe_from_utf8=Span(cur)))
    return out^


def meta_char(cmd: String) -> String:
    for b in cmd.as_bytes():
        var c = Int(b)
        if c == 59 or c == 38 or c == 124 or c == 36 or c == 96 or c == 62 or c == 60 or c == 40 or c == 41 or c == 123 or c == 125 or c == 10 or c == 13 or c == 0:
            return chr(c) if c >= 32 else String("a newline or control character")
    return String("")


def check_path_arg(w: String, cwd: String, cfg: Cfg) -> String:
    var cand = w.copy()
    var eq = w.find("=")
    if w.startswith("-"):
        if eq > 0 and w.find("/", eq) >= 0:
            cand = String(w[byte = eq + 1 :])
        else:
            return String("")
    var looks = cand.find("/") >= 0 or cand == "." or cand == ".." or cand.startswith("~") or exists(resolve(cand, cwd))
    if not looks:
        return String("")
    if cand.startswith("~"):
        return "home paths are refused: " + cand
    var p = resolve(cand, cwd)
    if not under(p, all_roots(cfg)):
        return "path outside the allowed folders: " + cand + " (allowed: " + ":".join(all_roots(cfg)) + ")"
    return String("")


def read_check(av: List[String], cwd: String, cfg: Cfg) -> String:
    """Reason when av is not an allowed read-only command; empty when it is."""
    if len(av) == 0:
        return String("empty command")
    var prog = av[0]
    if not in_set(prog, materialize[READ_PROGS]()):
        return prog + " is not an allowed read-only program (allowed: " + ", ".join(materialize[READ_PROGS]()) + ")"
    for w in av:
        var pr = protected_hit(w, cfg.home)
        if pr.byte_length() > 0:
            return pr
        var nm = bad_name(w)
        if nm.byte_length() > 0:
            return nm
    var checked_from = 1
    if prog == "git":
        if len(av) >= 2 and (av[1] == "push" or av[1] == "remote" or av[1] == "clone"):
            return "git " + av[1] + " is refused: this host has no remote access"
        if len(av) < 2 or not in_set(av[1], materialize[GIT_SUBS]()):
            return String("git is allowed with status log diff show branch rev-parse ls-files blame describe only, with no option before the subcommand")
        for k in range(2, len(av)):
            var x = av[k]
            if x == "--ext-diff" or x == "-O" or x.startswith("--output") or x == "--open-files-in-pager":
                return "git option refused: " + x
        if av[1] == "branch":
            var listing = False
            for k in range(2, len(av)):
                var x = av[k]
                if x == "-d" or x == "-D" or x == "-m" or x == "-M" or x == "-c" or x == "-C" or x == "--delete" or x == "--move" or x == "--copy" or x.startswith("--set-upstream") or x == "-u" or x == "--unset-upstream" or x == "--edit-description":
                    return "git branch with a changing option is refused: " + x
                if x == "-l" or x == "--list" or x.startswith("--contains") or x.startswith("--merged") or x.startswith("--no-merged") or x.startswith("--points-at") or x == "--show-current":
                    listing = True
            for k in range(2, len(av)):
                if not av[k].startswith("-") and not listing:
                    return String("git branch NAME would create a branch: use --list for patterns")
        checked_from = len(av)
        for k in range(2, len(av)):
            if av[k] == "--":
                checked_from = k + 1
                break
    elif prog == "gpu-wait":
        var ok = len(av) >= 2 and (av[1] == "list" or av[1] == "status")
        for k in range(2, len(av)):
            var x = av[k]
            var digits = x.byte_length() > 0
            for c in x.as_bytes():
                if Int(c) < 48 or Int(c) > 57:
                    digits = False
            if x != "--json" and not digits:
                ok = False
        if not ok:
            return String("gpu-wait is allowed as: gpu-wait list [--json], gpu-wait status [--json] JOB_ID")
        checked_from = len(av)
    elif prog == "rocm-smi":
        if len(av) != 3 or av[1] != "--showmeminfo" or av[2] != "vram":
            return String("rocm-smi is allowed as: rocm-smi --showmeminfo vram")
        checked_from = len(av)
    elif prog == "find":
        for k in range(1, len(av)):
            if in_set(av[k], materialize[FIND_BAD]()):
                return "find " + av[k] + " is refused: it can run programs or write files"
    elif prog == "rg":
        for k in range(1, len(av)):
            if av[k].startswith("--pre") or av[k].startswith("--hostname-bin"):
                return "rg " + av[k] + " is refused: it runs programs"
    elif prog == "tree":
        for k in range(1, len(av)):
            if av[k] == "-o":
                return String("tree -o writes a file and is refused")
    elif prog == "head" or prog == "tail":
        for k in range(1, len(av)):
            if av[k] == "-f" or av[k] == "-F" or av[k].startswith("--follow"):
                return prog + " -f never ends and is refused"
    elif prog == "date":
        for k in range(1, len(av)):
            if av[k] == "-s" or av[k].startswith("--set"):
                return String("date -s sets the clock and is refused")
    elif prog == "hostname":
        for k in range(1, len(av)):
            if not av[k].startswith("-"):
                return String("hostname NAME sets the name and is refused")
    if prog == "df":
        checked_from = len(av)
    var skip_pattern = prog == "rg" or prog == "grep"
    if skip_pattern:
        for k in range(1, len(av)):
            if av[k] == "-e" or av[k].startswith("--regexp"):
                skip_pattern = False
    for k in range(checked_from, len(av)):
        if skip_pattern and not av[k].startswith("-"):
            skip_pattern = False
            continue
        var pr = check_path_arg(av[k], cwd, cfg)
        if pr.byte_length() > 0:
            return pr
    return String("")


def clean_utf8(b: Span[UInt8, _]) -> String:
    var out = List[UInt8]()
    var n = len(b)
    var i = 0
    while i < n:
        var c = Int(b[i])
        var need = 0
        if c < 0x80:
            need = 0
        elif c >= 0xC2 and c < 0xE0:
            need = 1
        elif c >= 0xE0 and c < 0xF0:
            need = 2
        elif c >= 0xF0 and c < 0xF5:
            need = 3
        else:
            out.append(63)
            i += 1
            continue
        var ok = i + need < n
        if ok:
            for k in range(1, need + 1):
                if (Int(b[i + k]) & 0xC0) != 0x80:
                    ok = False
        if ok:
            for k in range(need + 1):
                out.append(b[i + k])
            i += need + 1
        else:
            out.append(63)
            i += 1
    return String(unsafe_from_utf8=Span(out))


def sandbox_argv(cfg: Cfg, cwd: String, inner: List[String]) -> List[String]:
    var a = List[String]()
    for s in ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]:
        a.append(String(s))
    for w in cfg.write_roots:
        a.append("--bind")
        a.append(w)
        a.append(w)
    comptime if not NO_MASK:
        var dirs = materialize[MASK_DIRS]()
        for i in range(len(dirs)):
            if exists(cfg.home + "/" + dirs[i]):
                a.append("--tmpfs")
                a.append(cfg.home + "/" + dirs[i])
        var agent_dir = String(cfg.out_dir[byte=0 : cfg.out_dir.rfind("/")])
        if exists(agent_dir):
            a.append("--tmpfs")
            a.append(agent_dir)
        var files = materialize[MASK_FILES]()
        for i in range(len(files)):
            if exists(cfg.home + "/" + files[i]):
                a.append("--ro-bind")
                a.append("/dev/null")
                a.append(cfg.home + "/" + files[i])
    for s in ["--unshare-pid", "--unshare-ipc", "--unshare-uts"]:
        a.append(String(s))
    if not cfg.net:
        a.append("--unshare-net")
    for s in ["--die-with-parent", "--new-session", "--clearenv"]:
        a.append(String(s))
    var env = List[String]()
    env.append("PATH=" + getenv("PATH", "/usr/local/bin:/usr/bin:/bin"))
    env.append("HOME=" + cfg.home)
    env.append("LANG=C.UTF-8")
    env.append("TERM=dumb")
    env.append("GIT_CONFIG_GLOBAL=/dev/null")
    env.append("GIT_CONFIG_NOSYSTEM=1")
    env.append("GIT_PAGER=cat")
    env.append("PAGER=cat")
    env.append("GIT_OPTIONAL_LOCKS=0")
    for e in env:
        var eq = e.find("=")
        a.append("--setenv")
        a.append(String(e[byte=0:eq]))
        a.append(String(e[byte = eq + 1 :]))
    a.append("--chdir")
    a.append(cwd)
    a.append("--")
    for x in inner:
        a.append(x)
    return a^


struct Ran(Copyable, Movable):
    var rc: Int
    var out: String
    var total: Int
    var timed_out: Bool

    def __init__(out self, rc: Int, var out: String, total: Int, timed_out: Bool):
        self.rc, self.out, self.total, self.timed_out = rc, out^, total, timed_out


def run_argv(argv_in: List[String], cfg: Cfg, timeout_s: Int) raises -> Ran:
    """Start argv (no shell) in its own session with stdin from /dev/null and stdout and stderr in one file, wait up to
    timeout_s, kill the group on a timeout, and return the exit code and the first 16 KB of output."""
    makedirs(cfg.out_dir, exist_ok=True)
    var path = cfg.out_dir + "/out-" + String(getpid()) + "-" + String(perf_counter_ns())
    var launch = List[String]()
    launch.append("bash")
    launch.append("-c")
    launch.append('exec "$@" </dev/null')
    launch.append("_")
    for x in argv_in:
        launch.append(x)
    var env = List[String]()
    env.append("PATH=" + getenv("PATH", "/usr/local/bin:/usr/bin:/bin"))
    env.append("HOME=" + cfg.home)
    env.append("LANG=C.UTF-8")
    var pid = spawn(launch, env, "", path, path, False, True)
    var waited_ms = 0
    var rc = 0
    var timed_out = False
    while True:
        var r = reap(pid)
        if r:
            rc = r.value()
            break
        if waited_ms >= timeout_s * 1000:
            _ = killpg(pid, SIGKILL)
            _ = reap(pid, True)
            timed_out = True
            rc = -9
            break
        sleep(0.02)
        waited_ms += 20
    var data = List[UInt8]()
    try:
        with open(path, "r") as f:
            data = f.read_bytes()
    except:
        pass
    try:
        remove(path)
    except:
        pass
    var total = len(data)
    var cut = min(total, OUT_CAP)
    return Ran(rc, clean_utf8(Span(data)[:cut]), total, timed_out)


def render(r: Ran) -> String:
    var s = r.out.copy()
    if r.total > OUT_CAP:
        s += "\n[output cut at " + String(OUT_CAP) + " of " + String(r.total) + " bytes]"
    if r.timed_out:
        s += "\n[killed after " + String(RUN_TIMEOUT_S) + " s]"
    s += "\n[exit code " + String(r.rc) + "]"
    return s^


def pick_cwd(args: Json, cfg: Cfg, default_root: String) raises -> String:
    var c = args.text("cwd")
    if c.byte_length() == 0:
        return default_root.copy()
    var p = resolve(c, default_root)
    if not exists(p) or not under(p, all_roots(cfg)):
        raise Error("cwd must be an existing folder inside the allowed folders: " + c)
    return p^


def info_tool(cfg: Cfg) -> String:
    var s = String("read folders: ") + ":".join(cfg.read_roots) + "\nwrite folders: " + ":".join(cfg.write_roots)
    s += "\nnetwork: " + ("on" if cfg.net else "off") + "\nsandbox: bubblewrap, tree read-only, secrets masked, environment cleared, 120 s, output cut at 16 KB"
    s += "\nhercule_read allows: " + ", ".join(materialize[READ_PROGS]()) + " (git: " + " ".join(materialize[GIT_SUBS]()) + "; gpu-wait list|status JOB_ID; rocm-smi --showmeminfo vram)"
    s += "\nalways refused: sudo su doas pkexec; git push remote clone and git config --global; ssh scp sftp ssh-keygen ssh-add; package managers and installs"
    s += " (pacman yay paru apt dnf brew flatpak snap pipx pip install npm install pnpm add cargo install); systemctl loginctl shutdown reboot mount umount dd mkfs crontab;"
    s += " rm -r outside the write folders; paths under ~/.ssh ~/.gnupg ~/.config ~/.aws ~/.netrc ~/.git-credentials ~/.claude ~/.claude.json ~/.cargo/credentials ~/.local/share/keyrings;"
    s += " names holding the whole words token or credential, and *.pem *.key id_*"
    return s^


def read_tool(args: Json, cfg: Cfg) raises -> String:
    var cmd = args.text("command")
    if cmd.byte_length() == 0:
        raise Error("hercule_read needs a command")
    var m = meta_char(cmd)
    if m.byte_length() > 0:
        raise Error("refused: the character " + m + " is not allowed in hercule_read (no shell: no pipes, redirects, variables or substitution)")
    var av = shell_words(cmd)
    var cwd = cfg.read_roots[0]
    var why = read_check(av, cwd, cfg)
    if why.byte_length() > 0:
        raise Error("refused: " + why)
    var r = run_argv(sandbox_argv(cfg, cwd, av), cfg, RUN_TIMEOUT_S)
    if r.rc != 0:
        raise Error(render(r))
    return render(r)


def read_file_tool(args: Json, cfg: Cfg) raises -> String:
    var path = args.text("path")
    if path.byte_length() == 0:
        raise Error("hercule_read_file needs a path")
    var pr = protected_hit(path, cfg.home)
    if pr.byte_length() > 0:
        raise Error("refused: " + pr)
    var nm = bad_name(path)
    if nm.byte_length() > 0:
        raise Error("refused: " + nm)
    if path.startswith("~"):
        raise Error("refused: home paths are not allowed")
    var p = resolve(path, cfg.read_roots[0])
    if not under(p, all_roots(cfg)):
        raise Error("refused: path outside the allowed folders: " + path)
    if not exists(p):
        raise Error("no such file: " + path)
    var base_nm = bad_name(p)
    if base_nm.byte_length() > 0:
        raise Error("refused: " + base_nm)
    var data = List[UInt8]()
    with open(p, "r") as f:
        data = f.read_bytes()
    if len(data) > 8 * 1024 * 1024:
        raise Error("file larger than 8 MB: use hercule_read with head, tail or rg")
    var text = clean_utf8(Span(data))
    var offset = 1
    var limit = 400
    if args.has("offset"):
        offset = args.get("offset").int()
    if args.has("limit"):
        limit = args.get("limit").int()
    if offset < 1:
        offset = 1
    if limit < 1:
        limit = 1
    var lines = text.split("\n")
    var out = String("")
    var n = len(lines)
    var last = offset - 1
    var i = offset - 1
    while i < n and i < offset - 1 + limit:
        var piece = String(lines[i]) + "\n"
        if out.byte_length() + piece.byte_length() > OUT_CAP:
            break
        out += piece
        i += 1
        last = i
    if offset - 1 >= n:
        raise Error("offset " + String(offset) + " is beyond the end: the file has " + String(n) + " lines")
    if i < n:
        out += "[cut at line " + String(i) + " of " + String(n) + "; call again with offset=" + String(i + 1) + "]"
    return out^


def run_tool(args: Json, cfg: Cfg) raises -> String:
    var cmd = args.text("command")
    if cmd.byte_length() == 0:
        raise Error("hercule_run needs a command")
    var cwd = pick_cwd(args, cfg, cfg.write_roots[0] if len(cfg.write_roots) > 0 else cfg.read_roots[0])
    var why = deny_reason(cmd, cwd, cfg)
    if why.byte_length() > 0:
        raise Error("refused: " + why)
    var inner = List[String]()
    inner.append("bash")
    inner.append("-c")
    inner.append(cmd)
    var r = run_argv(sandbox_argv(cfg, cwd, inner), cfg, RUN_TIMEOUT_S)
    if r.rc != 0 or r.timed_out:
        raise Error(render(r))
    return render(r)


def write_tool(args: Json, cfg: Cfg) raises -> String:
    var path = args.text("path")
    if path.byte_length() == 0 or not args.has("content"):
        raise Error("hercule_write_file needs path and content")
    if len(cfg.write_roots) == 0:
        raise Error("refused: this server has no write folder")
    var content = args.text("content")
    if content.byte_length() > 1024 * 1024:
        raise Error("content larger than 1 MB")
    if path.startswith("~"):
        raise Error("refused: home paths are not allowed")
    var nm = bad_name(path)
    if nm.byte_length() > 0:
        raise Error("refused: " + nm)
    var pr = protected_hit(path, cfg.home)
    if pr.byte_length() > 0:
        raise Error("refused: " + pr)
    var abs = path.copy()
    if not abs.startswith("/"):
        abs = cfg.write_roots[0] + "/" + abs
    abs = normalize(abs)
    var slash = abs.rfind("/")
    var parent = String(abs[byte=0:slash]) if slash > 0 else String("/")
    if not exists(parent):
        raise Error("the parent folder does not exist: " + parent)
    var real_parent = resolve(parent, "/")
    var target = real_parent + "/" + basename(abs)
    if exists(target):
        target = resolve(target, "/")
    if not under(target, cfg.write_roots):
        raise Error("refused: path outside the write folders: " + path + " (write folders: " + ":".join(cfg.write_roots) + ")")
    with open(target, "w") as f:
        f.write(content)
    var av = List[String]()
    av.append("sha256sum")
    av.append(target)
    var h = run_argv(av, cfg, 20)
    var digest = String(h.out[byte=0:64]) if h.out.byte_length() >= 64 else String("unknown")
    return "wrote " + String(content.byte_length()) + " bytes to " + target + "\nsha256 " + digest


def call(name: String, args: Json, cfg: Cfg) raises -> String:
    if name == "hercule_info":
        return info_tool(cfg)
    if name == "hercule_read":
        return read_tool(args, cfg)
    if name == "hercule_read_file":
        return read_file_tool(args, cfg)
    if name == "hercule_run":
        return run_tool(args, cfg)
    if name == "hercule_write_file":
        return write_tool(args, cfg)
    raise Error("unknown tool: " + name)


def handle(line: String, cfg: Cfg) raises:
    var m = json_parse(line)
    var method = m.text("method")
    var id = m.get("id")
    if not m.has("id"):
        return
    if method == "initialize":
        reply(id, initialize_result(m, "hercule-mcp", "0.1.0"))
    elif method == "ping":
        reply(id, Json.object())
    elif method == "tools/list":
        var r = Json.object()
        r.set("tools", tools())
        reply(id, r)
    elif method == "tools/call":
        var p = m.get("params")
        try:
            reply(id, text_result(call(p.text("name"), p.get("arguments"), cfg), False))
        except e:
            reply(id, text_result(String(e), True))
    else:
        fail(id, -32601, "method not found: " + method)


def parse_roots(spec: String, create: Bool) raises -> List[String]:
    var out = List[String]()
    for part in spec.split(":"):
        var p = String(part)
        if p.byte_length() == 0:
            continue
        if create:
            makedirs(p, exist_ok=True)
        if not exists(p):
            raise Error("root does not exist: " + p)
        out.append(realpath(p))
    return out^


def main() raises:
    var cfg = Cfg()
    var args = argv()
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--read-roots" and i + 1 < len(args):
            cfg.read_roots = parse_roots(String(args[i + 1]), False)
            i += 1
        elif a == "--write-roots" and i + 1 < len(args):
            cfg.write_roots = parse_roots(String(args[i + 1]), True)
            i += 1
        elif a == "--net" and i + 1 < len(args):
            cfg.net = String(args[i + 1]) == "1"
            i += 1
        else:
            raise Error("usage: hercule-mcp --read-roots A:B --write-roots C [--net 0|1]; unknown argument: " + a)
        i += 1
    if len(cfg.read_roots) == 0:
        raise Error("--read-roots needs at least one folder")
    var eof = False
    while not eof:
        var line = read_line(eof)
        if line.byte_length() == 0:
            continue
        try:
            handle(line, cfg)
        except e:
            fail(Json(), -32700, "parse error: " + String(e))
