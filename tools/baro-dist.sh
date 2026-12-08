#!/usr/bin/env bash
# baro-dist.sh [OUT_DIR]: a release tarball a user unpacks and runs with no Rust, CMake or git: the tracked sources
# the engine builds from, a prebuilt baro-serve, and install.sh (uv sync + baro doctor).
#   out: OUT_DIR (default .work/dist)/mojo-baro-<describe>-linux-x86_64.tar.gz and .sha256
# Publishing the tarball (GitHub release) is the owner's step; this script only builds it.
set -euo pipefail
cd "$(dirname "$0")/.."
bs=serve/target/release/baro-serve
[ -x "$bs" ] || { echo "FAIL dist: $bs not built (cd serve && cargo build --release)" >&2; exit 1; }
ver=$(git describe --tags --always --dirty)
out=$(realpath -m "${1:-.work/dist}"); name=mojo-baro-$ver-linux-x86_64; stage=$out/$name
rm -rf "$stage"; mkdir -p "$stage"
# local-only and heavy trees stay out (same list as .dockerignore)
git ls-files -z | grep -zvE '^(amdhq|LocalTraining|android-baro|phone|exchange|results|assets|briefs|lab)/' \
  | while IFS= read -r -d '' f; do [ -e "$f" ] && printf '%s\0' "$f"; done | xargs -0 cp -P --parents -t "$stage"
mkdir -p "$stage/serve/target/release"; cp "$(readlink -f "$bs")" "$stage/$bs"
cat > "$stage/install.sh" <<'EOF'
#!/usr/bin/env bash
# install.sh: the pinned Mojo/MAX toolchain into ./.venv (uv), then the machine check.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "FAIL install: uv not found; install it: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
uv sync --frozen --no-install-project
exec tools/baro doctor
EOF
chmod +x "$stage/install.sh"
tar -C "$out" -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
rm -rf "$stage"
echo "PASS dist $out/$name.tar.gz ($(du -h "$out/$name.tar.gz" | cut -f1), $(cut -c1-16 "$out/$name.tar.gz.sha256"))"
