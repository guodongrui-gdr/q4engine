#!/usr/bin/env bash
# Build the optional web console and its SDK dependency without changing the engine build.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/scripts/q4_locks.sh"
out="${Q4_CONSOLE_WHEEL_DIR:-$root/.local/console-wheels}"
mkdir -p -- "$out"
out="$(cd -- "$out" && pwd)"
(
    cd -- "$root/console/web"
    npm ci --include=dev --no-fund --no-audit
    npm run build
)
build_wheel() {
    local project="$1"
    if command -v uv >/dev/null 2>&1; then
        uv build --wheel --out-dir "$out" "$project"
    else
        python3 -m build --wheel --outdir "$out" "$project"
    fi
}
# Setuptools also uses the repository's build/ directory for the SDK.
(
    acquire_q4_lock "$Q4_BUILD_LOCK"
    build_wheel "$root"
)
build_wheel "$root/console"
printf 'Console and client wheels are in %s\n' "$out"
