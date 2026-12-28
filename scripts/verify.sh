#!/usr/bin/env bash
# Q4Engine unified 0-MiB-VRAM verification script.
# Chains:
#   1. Locked C++20/CUDA build (`-j4 --target engine_all`)
#   2. CPU-only CTest suite (`-L cpu --no-tests=error`)
#   3. Offline cuobjdump compiled GPU instruction check (`--sass-only`)
#   4. Python test suite (`python3 -m pytest -q`)
#   5. Python lint & type checks (`ruff check` & `mypy`, when installed)
#   6. Shell syntax check (`bash -n scripts/*.sh`)
#   7. Optional ASan/LSan/UBSan and/or TSan sweeps (`--with-asan` / `--with-tsan`)

set -euo pipefail

export LC_NUMERIC=C

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/q4_locks.sh"

BUILD_DIR="${Q4_BUILD_DIR:-${REPO_ROOT}/build}"
JOBS="${Q4_BUILD_JOBS:-4}"
SKIP_BUILD=0
SKIP_CTEST=0
SKIP_SASS=0
SKIP_PYTEST=0
SKIP_LINT=0
SKIP_BASH=0
WITH_ASAN=0
WITH_TSAN=0

usage() {
    cat <<'EOF'
Usage: verify.sh [options]

Unified 0-MiB-VRAM verification checks for Q4Engine.

Options:
  --build-dir <dir>   CMake build directory (default: build)
  --jobs <1..4>       Parallel build jobs (default: 4)
  --skip-build        Skip `cmake --build` step
  --skip-ctest        Skip `ctest -L cpu --no-tests=error` step
  --skip-sass         Skip offline `cuobjdump` compiled GPU instruction check
  --skip-pytest       Skip `python3 -m pytest -q` step
  --skip-lint         Skip `ruff` and `mypy` checks
  --skip-bash         Skip `bash -n scripts/*.sh` step
  --with-asan         Also run `run_ci_sanitizers.sh --sanitizer asan --remove-build`
  --with-tsan         Also run `run_ci_sanitizers.sh --sanitizer tsan --remove-build`
  -h, --help          Show this help message and exit
EOF
}

log_step() {
    printf '\n[verify] === %s ===\n' "$*"
}

log_info() {
    printf '[verify] %s\n' "$*"
}

log_err() {
    printf '[verify] ERROR: %s\n' "$*" >&2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)
            [[ $# -ge 2 ]] || { log_err "missing value for --build-dir"; exit 2; }
            BUILD_DIR="$2"; shift 2 ;;
        --jobs)
            [[ $# -ge 2 ]] || { log_err "missing value for --jobs"; exit 2; }
            JOBS="$2"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --skip-ctest) SKIP_CTEST=1; shift ;;
        --skip-sass) SKIP_SASS=1; shift ;;
        --skip-pytest) SKIP_PYTEST=1; shift ;;
        --skip-lint) SKIP_LINT=1; shift ;;
        --skip-bash) SKIP_BASH=1; shift ;;
        --with-asan) WITH_ASAN=1; shift ;;
        --with-tsan) WITH_TSAN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) log_err "Unknown argument: $1"; usage >&2; exit 2 ;;
    esac
done

if ! [[ "$JOBS" =~ ^[1-4]$ ]]; then
    log_err "Invalid --jobs value: ${JOBS} (expected 1..4)"
    exit 2
fi

if [[ "$BUILD_DIR" != /* ]]; then
    BUILD_DIR="${REPO_ROOT}/${BUILD_DIR}"
fi

# Strictly prohibit GPU context creation in verify.sh.
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

cd "${REPO_ROOT}"

FAILED_STEPS=()
SUMMARY_LINES=()

run_step() {
    local label="$1"
    shift
    log_step "${label}"
    if "$@"; then
        SUMMARY_LINES+=("$(printf '%-28s PASS' "${label}")")
    else
        local rc=$?
        log_err "Step '${label}' failed (exit=${rc})"
        SUMMARY_LINES+=("$(printf '%-28s FAIL (exit=%d)' "${label}" "${rc}")")
        FAILED_STEPS+=("${label}")
    fi
}

# 1. Build (locked, capped at -j4)
if [[ "$SKIP_BUILD" -eq 0 ]]; then
    build_step() {
        ensure_q4_lock_dir "${Q4_BUILD_LOCK}"
        CUDA_VISIBLE_DEVICES="" flock "${Q4_BUILD_LOCK}" \
            cmake --build "${BUILD_DIR}" -j"${JOBS}" --target engine_all
    }
    run_step "build" build_step
else
    SUMMARY_LINES+=("$(printf '%-28s SKIP' "build")")
fi

# 2. CPU CTest suite
if [[ "$SKIP_CTEST" -eq 0 ]]; then
    run_step "ctest_cpu" \
        env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        ctest --test-dir "${BUILD_DIR}" -L cpu --no-tests=error --output-on-failure
else
    SUMMARY_LINES+=("$(printf '%-28s SKIP' "ctest_cpu")")
fi

# 3. Offline compiled GPU instruction check
if [[ "$SKIP_SASS" -eq 0 ]]; then
    run_step "sass_audit" \
        "${SCRIPT_DIR}/run_gpu_sanitizers.sh" --sass-only --build-dir "${BUILD_DIR}"
else
    SUMMARY_LINES+=("$(printf '%-28s SKIP' "sass_audit")")
fi

# 4. Python test suite
if [[ "$SKIP_PYTEST" -eq 0 ]]; then
    run_step "pytest" env PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q
else
    SUMMARY_LINES+=("$(printf '%-28s SKIP' "pytest")")
fi

# 5. Python lint & type checks (when tools are installed)
if [[ "$SKIP_LINT" -eq 0 ]]; then
    if command -v ruff >/dev/null 2>&1; then
        ruff_targets=()
        for d in python scripts tests examples; do
            [[ -d "${REPO_ROOT}/${d}" ]] && ruff_targets+=("${d}")
        done
        if [[ "${#ruff_targets[@]}" -gt 0 ]]; then
            run_step "ruff" ruff check "${ruff_targets[@]}"
        fi
    else
        log_info "ruff not found in PATH; skipping ruff check."
        SUMMARY_LINES+=("$(printf '%-28s SKIP (not installed)' "ruff")")
    fi

    if command -v mypy >/dev/null 2>&1; then
        mypy_target=""
        if [[ -d "${REPO_ROOT}/python/q4engine_client" ]]; then
            mypy_target="python/q4engine_client"
        elif [[ -f "${REPO_ROOT}/python/q4engine_client.py" ]]; then
            mypy_target="python/q4engine_client.py"
        fi
        if [[ -n "${mypy_target}" ]]; then
            run_step "mypy" mypy "${mypy_target}"
        fi
    else
        log_info "mypy not found in PATH; skipping mypy check."
        SUMMARY_LINES+=("$(printf '%-28s SKIP (not installed)' "mypy")")
    fi
else
    SUMMARY_LINES+=("$(printf '%-28s SKIP' "lint")")
fi

# 6. Shell syntax check
if [[ "$SKIP_BASH" -eq 0 ]]; then
    bash_step() {
        local sh_file rc=0
        for sh_file in "${REPO_ROOT}"/scripts/*.sh; do
            [[ -f "${sh_file}" ]] || continue
            bash -n "${sh_file}" || rc=$?
        done
        return "${rc}"
    }
    run_step "bash_syntax" bash_step
else
    SUMMARY_LINES+=("$(printf '%-28s SKIP' "bash_syntax")")
fi

# 7. Optional sanitizer sweeps
if [[ "$WITH_ASAN" -eq 1 ]]; then
    run_step "ci_asan" \
        "${SCRIPT_DIR}/run_ci_sanitizers.sh" --sanitizer asan --jobs "${JOBS}" \
        --remove-build --skip-py-compile --skip-bash-check --skip-pytest --skip-lint
fi
if [[ "$WITH_TSAN" -eq 1 ]]; then
    run_step "ci_tsan" \
        "${SCRIPT_DIR}/run_ci_sanitizers.sh" --sanitizer tsan --jobs "${JOBS}" \
        --remove-build --skip-py-compile --skip-bash-check --skip-pytest --skip-lint
fi

printf '\n[verify] === Verification Summary ===\n'
for line in "${SUMMARY_LINES[@]}"; do
    printf '[verify]   %s\n' "${line}"
done

if [[ "${#FAILED_STEPS[@]}" -gt 0 ]]; then
    log_err "FAILED steps: ${FAILED_STEPS[*]}"
    exit 1
fi

log_step "ALL ENABLED VERIFICATION CHECKS PASSED"
