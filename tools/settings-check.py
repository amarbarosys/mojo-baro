#!/usr/bin/env python3
"""Gate for docs/settings-template.toml: the template lists exactly the settings
the source reads, and each entry is documented.

Source settings: the wide scan of tools/operate-audit.mojo (a quoted BARO_ name after a call
parenthesis, get_defined_*["..."], $BARO_, ${BARO_, -D BARO_ in .mojo .rs .sh files and tools/baro under
serve kernels tools face embed cpu, not target, tests, testdata). Kind: server-env when serve/src/*.rs
reads it, env for a .mojo getenv, build for get_defined_* or only -D, shell when only scripts read it
(shell names are not in the template).
Template: one [settings.BARO_NAME] table per setting with keys kind
("env" | "build" | "server-env"), type, default, doc (non-empty), models (list).

usage: tools/settings-check.py [TEMPLATE]   exit 0 = PASS, 1 = FAIL
"""
import re, sys, tomllib
from pathlib import Path

root = Path(__file__).resolve().parent.parent
template = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "docs/settings-template.toml"

weak = {}
found = {}
RANK = {"shell": 0, "build": 1, "env": 2, "server-env": 3}
# same wide scan as tools/operate-audit.mojo scan_reads: a quoted name after a call parenthesis, get_defined_*["..."], $BARO_, ${BARO_, -D BARO_
wide = re.compile(r'(\("|get_defined_[a-z]+\["|\$\{?|-D ?)(BARO_[A-Z0-9_]+)')
for d in ("serve", "kernels", "tools", "face", "embed", "cpu"):
    for f in (root / d).rglob("*"):
        if not f.is_file() or f.suffix not in (".mojo", ".rs", ".sh") and f.name not in ("baro", "baro-multi-serve"):
            continue
        if any(p in ("target", "tests", "testdata") for p in f.relative_to(root).parts):
            continue
        text = f.read_text(errors="replace")
        if f.suffix == ".mojo":
            for n in re.findall(r'getenv\("(BARO_[A-Z0-9_]+)"', text):
                found.setdefault(n, "env")
            for n in re.findall(r'get_defined_(?:string|int|bool)\["(BARO_[A-Z0-9_]+)"', text):
                found[n] = "build"
        if f.suffix == ".rs" and f.parent == root / "serve/src":
            for n in re.findall(r'env::var\("(BARO_[A-Z0-9_]+)"', text):
                found.setdefault(n, "server-env")
        for pre, n in wide.findall(text):
            if n.endswith("_"):
                continue
            kind = "server-env" if f.suffix == ".rs" and pre.endswith('("') else "env" if f.suffix == ".mojo" and pre.endswith('("') else "build" if pre.startswith("-D") else "shell"
            if n not in weak:
                weak[n] = kind
            elif RANK[kind] > RANK[weak[n]]:
                weak[n] = kind
for n, k in weak.items():
    found.setdefault(n, k)

if not template.exists():
    print(f"FAIL settings-check: {template} does not exist ({len(found)} settings in source)")
    sys.exit(1)
try:
    entries = tomllib.loads(template.read_text()).get("settings", {})
except tomllib.TOMLDecodeError as e:
    print(f"FAIL settings-check: {template} is not valid TOML: {e}")
    sys.exit(1)

problems = []
for n in sorted(set(found) - set(entries)):
    if found[n] == "shell":   # tools/baro and script variables: docs/settings.toml lists them, the profile template does not
        continue
    problems.append(f"missing from template: {n} ({found[n]})")
for n in sorted(set(entries) - set(found)):
    if entries[n].get("kind") != "external":   # read by the MAX runtime, not our source
        problems.append(f"in template but not read by source: {n}")
for n, e in sorted(entries.items()):
    if n not in found:
        continue
    for key in ("kind", "type", "default", "doc", "models"):
        if key not in e:
            problems.append(f"{n}: missing key '{key}'")
    if e.get("kind") not in (None, found[n]):
        problems.append(f"{n}: kind '{e.get('kind')}' but source reads it as '{found[n]}'")
    if "doc" in e and not str(e["doc"]).strip():
        problems.append(f"{n}: empty doc")
    if "models" in e and not isinstance(e["models"], list):
        problems.append(f"{n}: models must be a list")

if problems:
    print(f"FAIL settings-check: {len(problems)} problem(s), {len(entries)} entries vs {len(found)} in source")
    for p in problems:
        print("  " + p)
    sys.exit(1)
print(f"PASS settings-check: {len(found)} settings, all documented")
