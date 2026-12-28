#!/usr/bin/env bash
# Q4Engine CPU-only CI sanitizer & validation sweep (0 MiB VRAM).
# Runs:
#   1. ASan+LSan+UBSan or TSan CPU build (-DQ4_CUDA=OFF) & CTest sweep
#   2. Python syntax verification (python3 -m py_compile) without dirtying __pycache__
#   3. Bash syntax verification (bash -n) across scripts/, python/, examples/, tests/
#   4. Optional ruff / mypy static checks (when installed)
#   5. Python SDK and validation script tests
#
# Exit codes:
#   0  All enabled checks passed
#   1  One or more checks failed (or JSON summary could not be written)
#   2  Invalid CLI usage / arguments

set -euo pipefail

export LC_NUMERIC=C

ORIG_PWD="$(pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/q4_locks.sh"

SANITIZER="${Q4_CI_SANITIZER:-asan}"
BUILD_DIR="${Q4_CI_BUILD_DIR:-}"
BUILD_DIR_EXPLICIT=0
if [[ -n "$BUILD_DIR" ]]; then BUILD_DIR_EXPLICIT=1; fi
JOBS="${Q4_CI_JOBS:-4}"
TARGETS="${Q4_CI_TARGETS:-engine_all}"
CTEST_EXCLUDE="${Q4_CI_CTEST_EXCLUDE:-_gpu_test$}"
CTEST_INCLUDE="${Q4_CI_CTEST_INCLUDE:-}"
CXX_COMPILER="${Q4_CI_CXX:-}"
JSON_OUT="${Q4_CI_JSON_OUT:-}"
DETECT_LEAKS="${Q4_ASAN_DETECT_LEAKS:-1}"
USE_CCACHE="${Q4_CI_CCACHE:-0}"
CLEAN_BUILD=0
KEEP_BUILD=1
SKIP_NATIVE=0
SKIP_PY_COMPILE=0
SKIP_BASH_CHECK=0
SKIP_LINT=0
SKIP_PYTEST=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: run_ci_sanitizers.sh [options]

CPU-only CI validation sweep (CUDA_VISIBLE_DEVICES="", -DQ4_CUDA=OFF, 0 MiB VRAM):
  1. ASan+LSan+UBSan or TSan C++20 build and CTest sweep
  2. python3 -m py_compile checks (recursive)
  3. bash -n checks (recursive)
  4. ruff & mypy checks (auto-detected when installed)
  5. pytest tests/test_*.py

Options:
  --sanitizer <mode>       Sanitizer mode: asan|tsan (default: asan)
  --build-dir <dir>        Build directory for sanitizer artifacts
                           (default: build-ci-asan or build-ci-tsan)
  --jobs <N>               Parallel build/test jobs (1..4, default: 4)
  --targets <list>         Space-separated CMake targets to build
                           (default: "engine_all")
  --ctest-regex <regex>    Optional CTest -R include regex
  --ctest-exclude <regex>  CTest -E exclude regex (default: _gpu_test$)
  --cxx <compiler>         Explicit C++ compiler path/name (e.g. g++, clang++)
  --ccache                 Enable ccache as CMAKE_CXX_COMPILER_LAUNCHER if available
  --json-out <path>        Write structured JSON pass/fail/duration summary to <path>
  --no-leak-detect         Set ASAN_OPTIONS detect_leaks=0 (for ptrace-restricted sandboxes)
  --clean                  Clean a build directory created by this script before configuring
  --remove-build           Remove this script's build directory after native tests.
                           Fresh disposable builds use a private native source snapshot.
  --skip-native            Skip C++ sanitizer build & CTest step
  --skip-py-compile        Skip python3 -m py_compile step
  --skip-bash-check        Skip bash -n step
  --skip-lint              Skip ruff and mypy static checks
  --skip-pytest            Skip pytest tests/test_*.py step
  --dry-run                Print planned commands without executing them
  -h, --help               Show this help message and exit

Exit codes:
  0  All enabled checks passed
  1  One or more checks failed
  2  Invalid CLI argument / usage error
EOF
}

log_step() {
    printf '\n[ci-sanitizers] === %s ===\n' "$*"
}

log_info() {
    printf '[ci-sanitizers] %s\n' "$*"
}

log_err() {
    printf '[ci-sanitizers] ERROR: %s\n' "$*" >&2
}

now_epoch() {
    if [[ -n "${EPOCHREALTIME:-}" ]]; then
        printf '%s' "${EPOCHREALTIME}"
    else
        date +%s.%N
    fi
}

elapsed_s() {
    local start="$1"
    local end="$2"
    awk -v s="$start" -v e="$end" 'BEGIN { d = e - s; if (d < 0) d = 0; printf "%.3f", d }'
}

record_step() {
    local name="$1"
    local status="$2"
    local rc="$3"
    local dur="$4"
    printf '%s\t%s\t%s\t%s\n' "$name" "$status" "$rc" "$dur" >> "${STEPS_TSV}"
}

run_cmd() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
        return 0
    fi
    "$@"
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --sanitizer)
                [[ $# -ge 2 ]] || { log_err "missing value for --sanitizer"; usage >&2; exit 2; }
                SANITIZER="$2"; shift 2 ;;
            --build-dir)
                [[ $# -ge 2 ]] || { log_err "missing value for --build-dir"; usage >&2; exit 2; }
                BUILD_DIR="$2"; BUILD_DIR_EXPLICIT=1; shift 2 ;;
            --jobs)
                [[ $# -ge 2 ]] || { log_err "missing value for --jobs"; usage >&2; exit 2; }
                JOBS="$2"; shift 2 ;;
            --targets)
                [[ $# -ge 2 ]] || { log_err "missing value for --targets"; usage >&2; exit 2; }
                TARGETS="$2"; shift 2 ;;
            --ctest-regex)
                [[ $# -ge 2 ]] || { log_err "missing value for --ctest-regex"; usage >&2; exit 2; }
                CTEST_INCLUDE="$2"; shift 2 ;;
            --ctest-exclude)
                [[ $# -ge 2 ]] || { log_err "missing value for --ctest-exclude"; usage >&2; exit 2; }
                CTEST_EXCLUDE="$2"; shift 2 ;;
            --cxx)
                [[ $# -ge 2 ]] || { log_err "missing value for --cxx"; usage >&2; exit 2; }
                CXX_COMPILER="$2"; shift 2 ;;
            --ccache)
                USE_CCACHE=1; shift ;;
            --json-out)
                [[ $# -ge 2 && -n "$2" ]] || { log_err "missing or empty value for --json-out"; usage >&2; exit 2; }
                JSON_OUT="$2"; shift 2 ;;
            --no-leak-detect)
                DETECT_LEAKS=0; shift ;;
            --clean)
                CLEAN_BUILD=1; shift ;;
            --remove-build)
                KEEP_BUILD=0; shift ;;
            --skip-native)
                SKIP_NATIVE=1; shift ;;
            --skip-py-compile)
                SKIP_PY_COMPILE=1; shift ;;
            --skip-bash-check)
                SKIP_BASH_CHECK=1; shift ;;
            --skip-lint)
                SKIP_LINT=1; shift ;;
            --skip-pytest)
                SKIP_PYTEST=1; shift ;;
            --dry-run)
                DRY_RUN=1; shift ;;
            -h|--help)
                usage; exit 0 ;;
            *)
                log_err "Unknown argument: $1"
                usage >&2
                exit 2 ;;
        esac
    done

    if [[ "$SANITIZER" != "asan" && "$SANITIZER" != "tsan" ]]; then
        log_err "Invalid --sanitizer value: ${SANITIZER} (expected asan or tsan)"
        exit 2
    fi
    if [[ "$BUILD_DIR_EXPLICIT" -eq 0 ]]; then
        BUILD_DIR="${REPO_ROOT}/build-ci-${SANITIZER}"
    fi
    if ! [[ "$JOBS" =~ ^[1-4]$ ]]; then
        log_err "Invalid --jobs value: ${JOBS} (expected 1..4)"
        exit 2
    fi
    if [[ -n "$JSON_OUT" && "$JSON_OUT" != /* ]]; then
        JSON_OUT="${ORIG_PWD}/${JSON_OUT}"
    fi
}

parse_args "$@"

# Enforce strict CPU-only execution (0 MiB VRAM).
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

TMP_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/q4-ci-cache.XXXXXX")"
STEPS_TSV="${TMP_CACHE_DIR}/ci-steps.tsv"
CTEST_JUNIT_XML="${TMP_CACHE_DIR}/ctest-junit.xml"
: > "${STEPS_TSV}"

REMOVE_ON_EXIT=0
FRESH_BUILD=0

owned_build_dir() {
    local marker="$BUILD_DIR/.q4-ci-build"
    [[ -d "$BUILD_DIR" && ! -L "$BUILD_DIR" && -f "$marker" && ! -L "$marker" &&
       "$(realpath -e -- "$BUILD_DIR")" == "$BUILD_DIR" &&
       "$(<"$marker")" == "$REPO_ROOT:$BUILD_DIR" ]]
}

remove_owned_build() {
    if ! owned_build_dir; then
        log_err "Refusing to remove unowned build directory: $BUILD_DIR"
        return 1
    fi
    run_cmd rm -rf -- "$BUILD_DIR"
}

prepare_build_dir() {
    local resolved
    resolved="$(realpath -m -- "$BUILD_DIR")"
    if [[ "$resolved" != "$(realpath -ms -- "$BUILD_DIR")" ||
          "$resolved" == / || "$REPO_ROOT/" == "$resolved/"* ||
          "$resolved" == "$REPO_ROOT/build" ]]; then
        log_err "Refusing unsafe CI build directory: $BUILD_DIR"
        exit 2
    fi
    if [[ -n "${Q4_MODEL_DIR:-}" ]]; then
        local resolved_model
        resolved_model="$(realpath -m -- "$Q4_MODEL_DIR")"
        if [[ "$resolved/" == "$resolved_model/"* ]]; then
            log_err "Refusing unsafe CI build directory inside Q4_MODEL_DIR: $BUILD_DIR"
            exit 2
        fi
    fi
    BUILD_DIR="$resolved"
    if [[ -e "$BUILD_DIR" && ( "$CLEAN_BUILD" == 1 || "$KEEP_BUILD" == 0 ) ]]; then
        if ! owned_build_dir; then
            log_err "Use a fresh directory for --clean/--remove-build: $BUILD_DIR is not owned by this script."
            exit 2
        fi
        if [[ "$CLEAN_BUILD" == 1 ]]; then remove_owned_build; fi
    fi
    if [[ "$DRY_RUN" == 0 ]]; then
        if [[ ! -e "$BUILD_DIR" ]]; then
            mkdir -p -- "$(dirname -- "$BUILD_DIR")"
            mkdir -- "$BUILD_DIR"
            printf '%s\n' "$REPO_ROOT:$BUILD_DIR" > "$BUILD_DIR/.q4-ci-build"
            FRESH_BUILD=1
        fi
        if [[ "$KEEP_BUILD" == 0 ]]; then REMOVE_ON_EXIT=1; fi
    fi
}

cleanup() {
    rm -rf -- "${TMP_CACHE_DIR}"
    if [[ "$REMOVE_ON_EXIT" == 1 ]]; then remove_owned_build; fi
}
trap cleanup EXIT

cd "${REPO_ROOT}"

RUN_START="$(now_epoch)"
OVERALL_RC=0

# ---------------------------------------------------------------------------
# 1. ASan+LSan+UBSan or TSan CPU build & test sweep
# ---------------------------------------------------------------------------
if [[ "$SANITIZER" == "tsan" ]]; then
    SAN_LABEL="TSan"
    SAN_FLAGS="-fsanitize=thread -fno-omit-frame-pointer"
    SAN_LINK_FLAGS="-fsanitize=thread"
else
    SAN_LABEL="ASan+LSan+UBSan"
    SAN_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all"
    SAN_LINK_FLAGS="-fsanitize=address,undefined"
fi

if [[ "$SKIP_NATIVE" -eq 0 ]]; then
    log_step "1/5 Native C++ ${SAN_LABEL} Build & CTest Sweep (-DQ4_CUDA=OFF)"
    build_start="$(now_epoch)"
    build_rc=0

    if [[ "$DRY_RUN" == 0 ]]; then
        acquire_q4_lock "${Q4_BUILD_LOCK}"
    fi
    prepare_build_dir

    # The build lock serializes compilers, not editors. If a header changes
    # between individual source files, the resulting executable may mix two layouts
    # of one C++ type. Freeze the small native source tree for disposable runs.
    # Reuse the original source path for existing CMake caches.
    native_source="$REPO_ROOT"
    if [[ "$FRESH_BUILD" == 1 && "$KEEP_BUILD" == 0 ]]; then
        native_source="$TMP_CACHE_DIR/source"
        log_info "Snapshotting CMake and native sources for this disposable build."
        mkdir -p "$native_source/tests"
        cp -R CMakeLists.txt native "$native_source/"
        cp -R tests/native "$native_source/tests/"
    fi

    CMAKE_GEN_ARGS=()
    cached_gen=""
    if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
        cached_gen="$(awk -F= '/^CMAKE_GENERATOR:INTERNAL=/{print substr($0, index($0,"=")+1); exit}' "${BUILD_DIR}/CMakeCache.txt")"
    fi
    if [[ -n "$cached_gen" ]]; then
        log_info "Preserving existing CMake generator from cache: ${cached_gen}"
        CMAKE_GEN_ARGS=(-G "${cached_gen}")
    elif command -v ninja >/dev/null 2>&1; then
        CMAKE_GEN_ARGS=(-G Ninja)
    fi

    CMAKE_ARGS=(
        -S "${native_source}"
        -B "${BUILD_DIR}"
        "${CMAKE_GEN_ARGS[@]}"
        -DQ4_CUDA=OFF
        -DBUILD_TESTING=ON
        -DCMAKE_BUILD_TYPE=RelWithDebInfo
        "-DCMAKE_CXX_FLAGS=${SAN_FLAGS}"
        "-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O1 -g -UNDEBUG"
        "-DCMAKE_EXE_LINKER_FLAGS=${SAN_LINK_FLAGS}"
        "-DCMAKE_SHARED_LINKER_FLAGS=${SAN_LINK_FLAGS}"
    )
    if [[ -n "$CXX_COMPILER" ]]; then
        CMAKE_ARGS+=("-DCMAKE_CXX_COMPILER=${CXX_COMPILER}")
    fi
    if [[ "$USE_CCACHE" -eq 1 ]]; then
        if command -v ccache >/dev/null 2>&1; then
            CMAKE_ARGS+=("-DCMAKE_CXX_COMPILER_LAUNCHER=ccache")
        else
            log_info "--ccache requested, but ccache was not found in PATH; continuing without ccache."
        fi
    fi

    if [[ "$build_rc" -eq 0 ]]; then
        run_cmd cmake "${CMAKE_ARGS[@]}" || build_rc=$?
    fi

    if [[ "$build_rc" -eq 0 ]]; then
        read -r -a TARGET_ARRAY <<< "$TARGETS"
        if [[ "${#TARGET_ARRAY[@]}" -eq 0 || " $TARGETS" =~ [[:space:]]- ]]; then
            log_err "Invalid --targets list."
            build_rc=2
        else
            run_cmd cmake --build "${BUILD_DIR}" -j "${JOBS}" --target "${TARGET_ARRAY[@]}" || build_rc=$?
        fi
    fi

    build_dur="$(elapsed_s "$build_start" "$(now_epoch)")"
    if [[ "$build_rc" -eq 0 ]]; then
        record_step "native_build" "PASS" 0 "$build_dur"

        if [[ "$SANITIZER" == "tsan" ]]; then
            export TSAN_OPTIONS="${TSAN_OPTIONS:-halt_on_error=1:second_deadlock_stack=1}"
        else
            export ASAN_OPTIONS="detect_leaks=${DETECT_LEAKS}:halt_on_error=1:abort_on_error=0:strict_string_checks=1:detect_stack_use_after_return=1:check_initialization_order=1"
            export LSAN_OPTIONS="exitcode=23:print_suppressions=0"
            export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"
        fi

        CTEST_ARGS=(
            --test-dir "${BUILD_DIR}"
            --no-tests=error
            --output-on-failure
            --parallel "${JOBS}"
            --output-junit "${CTEST_JUNIT_XML}"
        )
        if [[ -n "$CTEST_INCLUDE" ]]; then
            CTEST_ARGS+=(-R "${CTEST_INCLUDE}")
        fi
        if [[ -n "$CTEST_EXCLUDE" ]]; then
            CTEST_ARGS+=(-E "${CTEST_EXCLUDE}")
        fi

        ctest_start="$(now_epoch)"
        ctest_rc=0
        if [[ "$SANITIZER" == "tsan" ]] && command -v setarch >/dev/null 2>&1 \
            && setarch "$(uname -m)" -R true >/dev/null 2>&1; then
            # Linux 6.6+ default 32-bit mmap ASLR entropy breaks GCC 12 libtsan shadow layout.
            run_cmd setarch "$(uname -m)" -R ctest "${CTEST_ARGS[@]}" || ctest_rc=$?
        else
            run_cmd ctest "${CTEST_ARGS[@]}" || ctest_rc=$?
        fi
        ctest_dur="$(elapsed_s "$ctest_start" "$(now_epoch)")"

        if [[ "$ctest_rc" -eq 0 ]]; then
            record_step "native_ctest" "PASS" 0 "$ctest_dur"
            log_info "Native ${SAN_LABEL} sweep PASSED (${ctest_dur}s)."
        else
            record_step "native_ctest" "FAIL" "$ctest_rc" "$ctest_dur"
            log_err "Native ${SAN_LABEL} CTest sweep FAILED (exit=${ctest_rc}, ${ctest_dur}s)."
            OVERALL_RC=1
        fi
    else
        record_step "native_build" "FAIL" "$build_rc" "$build_dur"
        record_step "native_ctest" "SKIP" 0 "0.000"
        log_err "Native ${SAN_LABEL} build FAILED (exit=${build_rc}, ${build_dur}s); skipping CTest."
        OVERALL_RC=1
    fi
    if [[ "$REMOVE_ON_EXIT" == 1 ]]; then
        REMOVE_ON_EXIT=0
        remove_owned_build
    fi
    release_q4_lock
else
    record_step "native_build" "SKIP" 0 "0.000"
    record_step "native_ctest" "SKIP" 0 "0.000"
    log_info "Skipping native ${SAN_LABEL} build & CTest sweep (--skip-native)."
fi

# ---------------------------------------------------------------------------
# 2. Python syntax verification (py_compile, recursive)
# ---------------------------------------------------------------------------
if [[ "$SKIP_PY_COMPILE" -eq 0 ]]; then
    log_step "2/5 Python py_compile Verification (recursive)"
    py_start="$(now_epoch)"
    py_rc=0

    PY_FILES=()
    py_roots=()
    for d in scripts python examples tests; do
        [[ -d "${REPO_ROOT}/${d}" ]] && py_roots+=("${REPO_ROOT}/${d}")
    done
    if [[ "${#py_roots[@]}" -gt 0 ]]; then
        while IFS= read -r -d '' candidate; do
            PY_FILES+=("$candidate")
        done < <(find "${py_roots[@]}" \
            \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) -prune -o \
            -type f -name '*.py' -print0 | sort -z)
    fi

    if [[ "${#PY_FILES[@]}" -eq 0 ]]; then
        log_err "No Python files found to compile."
        py_rc=1
    else
        log_info "Compiling ${#PY_FILES[@]} Python file(s) with isolated pycache prefix."
        if [[ "$DRY_RUN" -eq 1 ]]; then
            printf '[dry-run] PYTHONPYCACHEPREFIX=%q python3 -m py_compile' "${TMP_CACHE_DIR}/pycache"
            printf ' %q' "${PY_FILES[@]}"
            printf '\n'
        else
            PYTHONPYCACHEPREFIX="${TMP_CACHE_DIR}/pycache" python3 -m py_compile "${PY_FILES[@]}" || py_rc=$?
        fi
    fi

    py_dur="$(elapsed_s "$py_start" "$(now_epoch)")"
    if [[ "$py_rc" -eq 0 ]]; then
        record_step "py_compile" "PASS" 0 "$py_dur"
        log_info "Python py_compile PASSED (${py_dur}s)."
    else
        record_step "py_compile" "FAIL" "$py_rc" "$py_dur"
        log_err "Python py_compile FAILED (exit=${py_rc}, ${py_dur}s)."
        OVERALL_RC=1
    fi
else
    record_step "py_compile" "SKIP" 0 "0.000"
    log_info "Skipping python3 -m py_compile (--skip-py-compile)."
fi

# ---------------------------------------------------------------------------
# 3. Bash syntax verification (bash -n, recursive)
# ---------------------------------------------------------------------------
if [[ "$SKIP_BASH_CHECK" -eq 0 ]]; then
    log_step "3/5 Bash Syntax Verification (bash -n, recursive)"
    bash_start="$(now_epoch)"
    bash_rc=0

    SH_FILES=()
    sh_roots=()
    for d in scripts python examples tests; do
        [[ -d "${REPO_ROOT}/${d}" ]] && sh_roots+=("${REPO_ROOT}/${d}")
    done
    if [[ "${#sh_roots[@]}" -gt 0 ]]; then
        while IFS= read -r -d '' candidate; do
            SH_FILES+=("$candidate")
        done < <(find "${sh_roots[@]}" \
            \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) -prune -o \
            -type f -name '*.sh' -print0 | sort -z)
    fi

    if [[ "${#SH_FILES[@]}" -eq 0 ]]; then
        log_err "No shell scripts found under scripts/, python/, examples/, tests/."
        bash_rc=1
    else
        for sh_file in "${SH_FILES[@]}"; do
            log_info "Checking ${sh_file#"${REPO_ROOT}/"}"
            run_cmd bash -n "${sh_file}" || bash_rc=$?
        done
    fi

    bash_dur="$(elapsed_s "$bash_start" "$(now_epoch)")"
    if [[ "$bash_rc" -eq 0 ]]; then
        record_step "bash_syntax" "PASS" 0 "$bash_dur"
        log_info "Bash syntax verification PASSED (${#SH_FILES[@]} scripts, ${bash_dur}s)."
    else
        record_step "bash_syntax" "FAIL" "$bash_rc" "$bash_dur"
        log_err "Bash syntax verification FAILED (exit=${bash_rc}, ${bash_dur}s)."
        OVERALL_RC=1
    fi
else
    record_step "bash_syntax" "SKIP" 0 "0.000"
    log_info "Skipping bash -n verification (--skip-bash-check)."
fi

# ---------------------------------------------------------------------------
# 4. Python static checks (ruff & mypy when installed)
# ---------------------------------------------------------------------------
if [[ "$SKIP_LINT" -eq 0 ]]; then
    log_step "4/5 Python Static Checks (ruff / mypy)"
    lint_start="$(now_epoch)"
    lint_rc=0
    lint_ran=0

    if command -v ruff >/dev/null 2>&1; then
        ruff_targets=()
        for d in python scripts tests examples; do
            [[ -d "${REPO_ROOT}/${d}" ]] && ruff_targets+=("${REPO_ROOT}/${d}")
        done
        if [[ "${#ruff_targets[@]}" -gt 0 ]]; then
            lint_ran=1
            run_cmd ruff check "${ruff_targets[@]}" || lint_rc=$?
        fi
    else
        log_info "ruff not found in PATH; skipping ruff check."
    fi

    if command -v mypy >/dev/null 2>&1; then
        mypy_target=""
        if [[ -d "${REPO_ROOT}/python/q4engine_client" ]]; then
            mypy_target="${REPO_ROOT}/python/q4engine_client"
        elif [[ -f "${REPO_ROOT}/python/q4engine_client.py" ]]; then
            mypy_target="${REPO_ROOT}/python/q4engine_client.py"
        fi
        if [[ -n "$mypy_target" ]]; then
            lint_ran=1
            run_cmd mypy "${mypy_target}" || lint_rc=$?
        fi
    else
        log_info "mypy not found in PATH; skipping mypy check."
    fi

    lint_dur="$(elapsed_s "$lint_start" "$(now_epoch)")"
    if [[ "$lint_ran" -eq 0 ]]; then
        record_step "lint" "SKIP" 0 "$lint_dur"
        log_info "No Python lint tools installed; skipping lint step."
    elif [[ "$lint_rc" -eq 0 ]]; then
        record_step "lint" "PASS" 0 "$lint_dur"
        log_info "Python static checks PASSED (${lint_dur}s)."
    else
        record_step "lint" "FAIL" "$lint_rc" "$lint_dur"
        log_err "Python static checks FAILED (exit=${lint_rc}, ${lint_dur}s)."
        OVERALL_RC=1
    fi
else
    record_step "lint" "SKIP" 0 "0.000"
    log_info "Skipping ruff/mypy checks (--skip-lint)."
fi

# ---------------------------------------------------------------------------
# 5. Python SDK & validation script tests
# ---------------------------------------------------------------------------
if [[ "$SKIP_PYTEST" -eq 0 ]]; then
    log_step "5/5 Python SDK and script tests"
    pytest_start="$(now_epoch)"
    pytest_rc=0

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -v -o cache_dir=%q tests/test_*.py\n' \
            "${TMP_CACHE_DIR}/pytest_cache"
    else
        PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -v \
            -o "cache_dir=${TMP_CACHE_DIR}/pytest_cache" \
            "${REPO_ROOT}"/tests/test_*.py || pytest_rc=$?
    fi

    pytest_dur="$(elapsed_s "$pytest_start" "$(now_epoch)")"
    if [[ "$pytest_rc" -eq 0 ]]; then
        record_step "pytest" "PASS" 0 "$pytest_dur"
        log_info "Python tests PASSED (${pytest_dur}s)."
    else
        record_step "pytest" "FAIL" "$pytest_rc" "$pytest_dur"
        log_err "Python tests FAILED (exit=${pytest_rc}, ${pytest_dur}s)."
        OVERALL_RC=1
    fi
else
    record_step "pytest" "SKIP" 0 "0.000"
    log_info "Skipping pytest suite (--skip-pytest)."
fi

TOTAL_DUR="$(elapsed_s "$RUN_START" "$(now_epoch)")"

# ---------------------------------------------------------------------------
# 5. Summary timing tables + optional structured JSON report
# ---------------------------------------------------------------------------
if [[ "$DRY_RUN" -eq 1 && -n "$JSON_OUT" ]]; then
    log_info "[dry-run] Would write JSON summary to ${JSON_OUT}"
fi

report_rc=0
python3 - \
    "${STEPS_TSV}" \
    "${CTEST_JUNIT_XML}" \
    "${JSON_OUT}" \
    "${DRY_RUN}" \
    "${OVERALL_RC}" \
    "${TOTAL_DUR}" \
    "${BUILD_DIR}" \
    "${JOBS}" \
    "${TARGETS}" \
    "${CTEST_INCLUDE}" \
    "${CTEST_EXCLUDE}" \
    "${CXX_COMPILER}" \
    "${DETECT_LEAKS}" \
    "${SANITIZER}" \
    "${USE_CCACHE}" <<'PYEOF' || report_rc=$?
import datetime
import json
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

(
    steps_tsv,
    junit_xml,
    json_out,
    dry_run_s,
    overall_rc_s,
    total_dur_s,
    build_dir,
    jobs_s,
    targets,
    ctest_include,
    ctest_exclude,
    cxx_compiler,
    detect_leaks_s,
    sanitizer,
    use_ccache_s,
) = sys.argv[1:16]

dry_run = dry_run_s == "1"
overall_rc = int(overall_rc_s)
total_dur = round(float(total_dur_s), 3)

steps = []
with open(steps_tsv, "r", encoding="utf-8") as fh:
    for line in fh:
        line = line.rstrip("\n")
        if not line:
            continue
        name, status, rc_s, dur_s = line.split("\t")
        steps.append({
            "name": name,
            "status": status,
            "exit_code": int(rc_s),
            "duration_s": round(float(dur_s), 3),
        })

ctest_targets = []
if not dry_run and os.path.isfile(junit_xml) and os.path.getsize(junit_xml) > 0:
    try:
        tree = ET.parse(junit_xml)
        root = tree.getroot()
        for tc in root.iter("testcase"):
            name = tc.attrib.get("name", "unknown")
            dur = round(float(tc.attrib.get("time", "0") or "0"), 3)
            raw_status = tc.attrib.get("status", "")
            if tc.find("failure") is not None or tc.find("error") is not None or raw_status == "fail":
                st = "FAIL"
            elif tc.find("skipped") is not None or raw_status in ("notrun", "disabled", "skipped"):
                st = "SKIP"
            else:
                st = "PASS"
            ctest_targets.append({
                "name": name,
                "status": st,
                "duration_s": dur,
            })
    except ET.ParseError as exc:
        print(f"[ci-sanitizers] ERROR: Failed to parse CTest JUnit XML {junit_xml}: {exc}", file=sys.stderr)

ctest_targets.sort(key=lambda r: (r["duration_s"], r["name"]))

ctest_total = len(ctest_targets)
ctest_passed = sum(1 for r in ctest_targets if r["status"] == "PASS")
ctest_failed = sum(1 for r in ctest_targets if r["status"] == "FAIL")
ctest_skipped = sum(1 for r in ctest_targets if r["status"] == "SKIP")

steps_total = len(steps)
steps_passed = sum(1 for s in steps if s["status"] == "PASS")
steps_failed = sum(1 for s in steps if s["status"] == "FAIL")
steps_skipped = sum(1 for s in steps if s["status"] == "SKIP")

if not dry_run and ctest_targets:
    print("\n[ci-sanitizers] === CTest Per-Target Timing ===")
    print(f"{'TARGET':<34} {'STATUS':<8} {'DURATION':>9}")
    print("-" * 53)
    for row in ctest_targets:
        print(f"{row['name']:<34} {row['status']:<8} {row['duration_s']:>8.3f}s")
    print("-" * 53)
    ctest_step = next((s for s in steps if s["name"] == "native_ctest"), None)
    wall = f"{ctest_step['duration_s']:.3f}s" if ctest_step else "n/a"
    print(f"{ctest_passed}/{ctest_total} passed, {ctest_failed} failed, {ctest_skipped} skipped (wall: {wall})")

if not dry_run:
    print("\n[ci-sanitizers] === CI Validation Summary ===")
    print(f"{'STEP':<34} {'STATUS':<8} {'DURATION':>9}")
    print("-" * 53)
    for s in steps:
        label = s["name"]
        if label == "native_ctest" and ctest_total > 0:
            label = f"native_ctest ({ctest_passed}/{ctest_total})"
        print(f"{label:<34} {s['status']:<8} {s['duration_s']:>8.3f}s")
    print("-" * 53)
    overall_status = "PASS" if overall_rc == 0 else "FAIL"
    print(f"{'TOTAL':<34} {overall_status:<8} {total_dur:>8.3f}s")

if json_out and not dry_run:
    payload = {
        "schema_version": 1,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "PASS" if overall_rc == 0 else "FAIL",
        "exit_code": overall_rc,
        "duration_s": total_dur,
        "config": {
            "build_dir": build_dir,
            "jobs": int(jobs_s),
            "targets": targets,
            "ctest_include": ctest_include,
            "ctest_exclude": ctest_exclude,
            "cxx_compiler": cxx_compiler,
            "detect_leaks": detect_leaks_s == "1",
            "sanitizer": sanitizer,
            "use_ccache": use_ccache_s == "1",
        },
        "summary": {
            "steps_total": steps_total,
            "steps_passed": steps_passed,
            "steps_failed": steps_failed,
            "steps_skipped": steps_skipped,
            "ctest_total": ctest_total,
            "ctest_passed": ctest_passed,
            "ctest_failed": ctest_failed,
            "ctest_skipped": ctest_skipped,
        },
        "steps": steps,
        "ctest_targets": ctest_targets,
    }
    out_dir = os.path.dirname(os.path.abspath(json_out))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".q4-ci-json.", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out_fh:
            json.dump(payload, out_fh, indent=2)
            out_fh.write("\n")
        os.replace(tmp_path, json_out)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    print(f"[ci-sanitizers] Wrote JSON summary to {json_out}")
PYEOF

if [[ "$report_rc" -ne 0 ]]; then
    log_err "Failed to generate summary/JSON output (exit=${report_rc})."
    OVERALL_RC=1
fi

if [[ "$OVERALL_RC" -ne 0 ]]; then
    log_err "CI sanitizer & validation sweep FAILED (exit=${OVERALL_RC})."
    exit "$OVERALL_RC"
fi

log_step "ALL CI SANITIZER & VALIDATION CHECKS PASSED"
