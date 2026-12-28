#!/usr/bin/env bash
# Q4Engine SM120 GPU sanitizer & compiled GPU instruction verification script.
#
# Runs:
# 1. Offline `cuobjdump` compiled-GPU-instruction red-line check across ALL `*.cu.o` objects (0 MiB VRAM):
#        - STACK:0        (no per-thread stack frame usage)
#        - LOCAL:0        (no local memory allocation)
#        - LDL/STL:0      (no register spills / local loads or stores)
#        - STG.E.EF:0     (禁止对全局写回误用优先淘汰指令)
#        - TF32:0         (保持严格 FP32 累加，禁止使用 TF32 矩阵指令)
#   2. `compute-sanitizer --tool memcheck` and `--tool racecheck` across GPU tests
#      (requires an exclusive GPU window).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUILD_DIR="${Q4_GPU_BUILD_DIR:-${REPO_ROOT}/build}"
GPU_INDEX="${Q4_GPU_INDEX:-0}"
SANITIZER_TOOLS="${Q4_GPU_SANITIZER_TOOLS:-memcheck,racecheck}"
TEST_REGEX="${Q4_GPU_TEST_REGEX:-_gpu_test$}"
OBJ_EXCLUDE_REGEX="${Q4_SASS_OBJ_EXCLUDE:-}"
RACECHECK_REPORT="${Q4_RACECHECK_REPORT:-hazard}"
MEMCHECK_LEAK_CHECK="${Q4_MEMCHECK_LEAK_CHECK:-full}"
SANITIZER_TIMEOUT="${Q4_GPU_SANITIZER_TIMEOUT:-600}"
BUILD_JOBS="${Q4_GPU_BUILD_JOBS:-4}"
SASS_JOBS="${Q4_SASS_JOBS:-4}"
SASS_ONLY=0
SANITIZER_ONLY=0
ENGINE_ONLY=0
RUN_BUILD=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: run_gpu_sanitizers.sh [options]

SM120 GPU verification suite combining offline cuobjdump compiled GPU instruction checks
and CUDA compute-sanitizer (memcheck + racecheck) execution.
GPU checks require an exclusive window. The script acquires /tmp/q4_gpu.lock.

Options:
  --build-dir <dir>         CMake CUDA build directory (default: build)
  --gpu-index <idx>         CUDA device index for compute-sanitizer (default: 0)
  --tools <list>            Comma-separated compute-sanitizer tools
                            (default: memcheck,racecheck; supports initcheck,synccheck)
  --test-regex <regex>      CTest regex for GPU test executables (default: _gpu_test$)
  --obj-exclude <regex>     Optional regex of .cu.o paths to exclude from instruction check
  --racecheck-report <mode> racecheck report mode: hazard|analysis|all (default: hazard)
  --leak-check <mode>       memcheck leak-check mode: full|no (default: full)
  --timeout <sec>           Per-binary compute-sanitizer timeout in seconds (default: 600)
  --sass-only               Run ONLY offline cuobjdump compiled GPU instruction check (0 MiB VRAM)
  --engine-only             In instruction check, audit ONLY production objects (native/**/*.cu.o)
  --sanitizer-only          Run ONLY compute-sanitizer GPU tests (skip cuobjdump audit)
  --build                   Run `cmake --build <build-dir>` before checks
  --jobs <1..4>             Build concurrency for --build (default: 4; max 4, nvcc capped at 2)
  --dry-run                 Print planned commands without touching GPU or running tools
  -h, --help                Show this help message and exit
EOF
}

log_step() {
    printf '\n[gpu-sanitizers] === %s ===\n' "$*"
}

log_info() {
    printf '[gpu-sanitizers] %s\n' "$*"
}

log_err() {
    printf '[gpu-sanitizers] ERROR: %s\n' "$*" >&2
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --build-dir)
                BUILD_DIR="${2:?missing value for --build-dir}"; shift 2 ;;
            --gpu-index)
                GPU_INDEX="${2:?missing value for --gpu-index}"; shift 2 ;;
            --tools)
                SANITIZER_TOOLS="${2:?missing value for --tools}"; shift 2 ;;
            --test-regex)
                TEST_REGEX="${2:?missing value for --test-regex}"; shift 2 ;;
            --obj-exclude)
                OBJ_EXCLUDE_REGEX="${2:?missing value for --obj-exclude}"; shift 2 ;;
            --racecheck-report)
                RACECHECK_REPORT="${2:?missing value for --racecheck-report}"; shift 2 ;;
            --leak-check)
                MEMCHECK_LEAK_CHECK="${2:?missing value for --leak-check}"; shift 2 ;;
            --timeout)
                SANITIZER_TIMEOUT="${2:?missing value for --timeout}"; shift 2 ;;
            --sass-only)
                SASS_ONLY=1; shift ;;
            --engine-only)
                ENGINE_ONLY=1; shift ;;
            --sanitizer-only)
                SANITIZER_ONLY=1; shift ;;
            --build)
                RUN_BUILD=1; shift ;;
            --jobs)
                BUILD_JOBS="${2:?missing value for --jobs}"; shift 2 ;;
            --allow-shared-gpu)
                log_err "Shared GPU execution is disabled. Wait for an exclusive GPU window."
                exit 2 ;;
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

    if [[ "$SASS_ONLY" -eq 1 && "$SANITIZER_ONLY" -eq 1 ]]; then
        log_err "--sass-only and --sanitizer-only are mutually exclusive."
        exit 2
    fi
    if [[ "$ENGINE_ONLY" -eq 1 && "$SANITIZER_ONLY" -eq 1 ]]; then
        log_err "--engine-only and --sanitizer-only are mutually exclusive."
        exit 2
    fi
    if ! [[ "$GPU_INDEX" =~ ^[0-9]+$ ]]; then
        log_err "Invalid --gpu-index: ${GPU_INDEX}"
        exit 2
    fi
    if ! [[ "$SANITIZER_TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
        log_err "Invalid --timeout: ${SANITIZER_TIMEOUT} (expected positive integer seconds)"
        exit 2
    fi
    if ! [[ "$BUILD_JOBS" =~ ^[1-4]$ ]]; then
        log_err "Invalid --jobs: ${BUILD_JOBS} (expected 1..4)"
        exit 2
    fi
    if ! [[ "$SASS_JOBS" =~ ^[1-9][0-9]*$ ]]; then
        log_err "Invalid Q4_SASS_JOBS: ${SASS_JOBS} (expected positive integer)"
        exit 2
    fi
}

parse_args "$@"

# Resolve relative build dir against repo root.
if [[ "$BUILD_DIR" != /* ]]; then
    BUILD_DIR="${REPO_ROOT}/${BUILD_DIR}"
fi

# ---------------------------------------------------------------------------
# Optional CUDA build step
# ---------------------------------------------------------------------------
source "${SCRIPT_DIR}/q4_locks.sh"

if [[ "$RUN_BUILD" -eq 1 ]]; then
    log_step "Building CUDA targets in ${BUILD_DIR}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] flock %q cmake --build %q -j%s --target engine_all\n' "$Q4_BUILD_LOCK" "$BUILD_DIR" "$BUILD_JOBS"
    else
        (
            acquire_q4_lock "${Q4_BUILD_LOCK}" || exit 1
            rc=0
            CUDA_VISIBLE_DEVICES='' cmake --build "$BUILD_DIR" "-j${BUILD_JOBS}" --target engine_all || rc=$?
            release_q4_lock
            exit "$rc"
        )
    fi
fi

# ---------------------------------------------------------------------------
# 1. Offline cuobjdump compiled GPU instruction check (0 MiB VRAM)
#    检查红线：零栈帧、零本地显存、零寄存器溢出、零错误淘汰写回、零 TF32 指令
# ---------------------------------------------------------------------------
classify_cu_obj() {
    local rel_obj="$1"
    if [[ "$rel_obj" =~ (^|/)tests/.*\.cu\.o$ ]]; then
        printf 'test'
    elif [[ "$rel_obj" =~ (^|/)native/.*\.cu\.o$ ]]; then
        printf 'prod'
    else
        printf 'other'
    fi
}

# Some .cu source files are compiled as CXX. cuobjdump returns 255
# for these. Require a relocatable host object with no CUDA sections too.
is_host_object() {
    LC_ALL=C readelf -WhS -- "$1" | awk '
        $1 == "Type:" && $2 == "REL" { relocatable = 1 }
        $1 == "Machine:" && /X86-64|AArch64/ { host = 1 }
        /[[:space:]]\.text[[:space:]]+PROGBITS/ { text = 1 }
        /[[:space:]]\.(nv[._]|nvFatBin|__nv)/ { device = 1 }
        END { exit !(relocatable && host && text && !device) }
    '
}

# Audit a single .cu.o and print a tab-separated result record on stdout:
#   HOST\t<rel_obj>
#   AUDIT\t<rel_obj>\t<scope>\t<stack>\t<local>\t<ldl_stl>\t<stg_ef>\t<tf32>\t<PASS|FAIL>
#   FATAL\t<rel_obj>\t<message>
audit_one_cu_obj() {
    local build_dir="$1"
    local obj="$2"
    local rel_obj scope resource_dump resource_stats sass_stats resources functions
    local stack_max local_max ldl_stl_cnt stg_ef_cnt tf32_cnt status rc=0
    rel_obj="${obj#"${build_dir}/"}"
    scope="$(classify_cu_obj "$rel_obj")"
    resource_dump="$(CUDA_VISIBLE_DEVICES="" cuobjdump --dump-resource-usage "$obj" 2>&1)" || rc=$?
    if [[ "$rc" -ne 0 ]]; then
        if [[ "$rc" -eq 255 && "$resource_dump" == "cuobjdump info"*": File "*" does not contain device code" &&
              "$resource_dump" != *$'\n'* ]] && is_host_object "$obj"; then
            printf 'HOST\t%s\n' "$rel_obj"
            return 0
        fi
        printf 'FATAL\t%s\tcuobjdump --dump-resource-usage failed for %s: %s\n' \
            "$rel_obj" "$rel_obj" "${resource_dump//$'\n'/ }"
        return 0
    fi
    # Count a resource record only when both fields exist for that function.
    if ! resource_stats="$(awk '
        $1 == "Resource" && $2 == "usage:" { header = 1 }
        $1 == "Common:" { common = 1 }
        $1 ~ /^GLOBAL:[0-9]+$/ { global_record = 1 }
        $1 == "Function" { functions++; name=$2 }
        {
            stack = local_mem = -1
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^STACK:[0-9]+$/) stack = substr($i, 7) + 0
                if ($i ~ /^LOCAL:[0-9]+$/) local_mem = substr($i, 7) + 0
            }
            if (stack < 0 && local_mem < 0) next
            if (stack < 0 || local_mem < 0) bad = 1
            if ((stack > 0 || local_mem > 0) && ++shown <= 10)
                print "    " name, $0 > "/dev/stderr"
            if (stack > max_stack) max_stack = stack
            if (local_mem > max_local) max_local = local_mem
            records++
        }
        END {
            if (bad || !header || records != functions ||
                (!functions && !(common && global_record))) exit 1
            printf "%d %d %d\n", functions, max_stack, max_local
        }
    ' <<< "$resource_dump")"; then
        printf 'FATAL\t%s\tFailed or incomplete cuobjdump --dump-resource-usage for %s\n' "$rel_obj" "$rel_obj"
        return 0
    fi
    read -r resources stack_max local_max <<< "$resource_stats" || {
        printf 'FATAL\t%s\tFailed to parse resource stats for %s\n' "$rel_obj" "$rel_obj"
        return 0
    }

    # Stream large disassemblies through awk. pipefail also catches failures
    # after a tool has emitted partial, otherwise plausible output.
    if ! sass_stats="$(CUDA_VISIBLE_DEVICES="" cuobjdump --dump-sass "$obj" | awk '
        $1 == ".target" && $2 ~ /^sm_[0-9]+[a-z]?$/ { target = 1 }
        $1 == "code" && $2 == "for" && $3 ~ /^sm_[0-9]+[a-z]?$/ { target = 1 }
        $1 == "Function" && $2 == ":" {
            if (functions && !in_function) bad = 1
            functions++
            in_function = 0
        }
        /^[[:space:]]*\/\*[0-9a-fA-F]+\*\// {
            line = $0
            gsub(/\/\*[^*]*\*\//, " ", line)
            sub(/^[[:space:]]+/, "", line)
            sub(/^@!?[A-Za-z0-9_]+[[:space:]]+/, "", line)
            split(line, tok, /[[:space:]]+/)
            op = tok[1]
            if (op !~ /^[A-Z]/) next
            in_function++
            if (op ~ /^(LDL|STL)(\.|$)/) ldl++
            else if (op ~ /^STG(\.[A-Z0-9_]+)*\.EF(\.|$)/) stg++
            else if (op ~ /\.TF32(\.|$)/) tf32++
            else next
            if (++shown <= 10) print "    " $0 > "/dev/stderr"
        }
        END {
            if (bad || !target || (functions && !in_function) ||
                (!functions && in_function)) exit 1
            printf "%d %d %d %d\n", functions, ldl, stg, tf32
        }
    ')"; then
        printf 'FATAL\t%s\tFailed or incomplete cuobjdump --dump-sass for %s\n' "$rel_obj" "$rel_obj"
        return 0
    fi
    read -r functions ldl_stl_cnt stg_ef_cnt tf32_cnt <<< "$sass_stats" || {
        printf 'FATAL\t%s\tFailed to parse sass stats for %s\n' "$rel_obj" "$rel_obj"
        return 0
    }
    if [[ "$resources" -ne "$functions" ]]; then
        printf 'FATAL\t%s\tInconsistent cuobjdump function counts for %s\n' "$rel_obj" "$rel_obj"
        return 0
    fi
    if [[ "$functions" -eq 0 ]]; then
        printf 'HOST\t%s\n' "$rel_obj"
        return 0
    fi

    if [[ "$stack_max" -eq 0 && "$local_max" -eq 0 && \
          "$ldl_stl_cnt" -eq 0 && "$stg_ef_cnt" -eq 0 && "$tf32_cnt" -eq 0 ]]; then
        status="PASS"
    else
        status="FAIL"
    fi
    printf 'AUDIT\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%s\n' \
        "$rel_obj" "$scope" "$stack_max" "$local_max" "$ldl_stl_cnt" "$stg_ef_cnt" "$tf32_cnt" "$status"
}

run_cuobjdump_redline_check() {
    log_step "1/2 cuobjdump Red-Line SASS Check (STACK:0 LOCAL:0 LDL/STL:0 STG.E.EF:0 TF32:0)"

    if [[ "$DRY_RUN" -eq 1 ]]; then
        if [[ "$ENGINE_ONLY" -eq 1 ]]; then
            log_info "[dry-run] Would scan production *.cu.o (native/**/*.cu.o) under ${BUILD_DIR} (--engine-only) with:"
        else
            log_info "[dry-run] Would scan all *.cu.o (production native/**/*.cu.o + test tests/**/*.cu.o) under ${BUILD_DIR} with:"
        fi
        log_info "[dry-run]   cuobjdump --dump-resource-usage <obj>  (check STACK:0, LOCAL:0)"
        log_info "[dry-run]   cuobjdump --dump-sass <obj>            (check LDL/STL:0, STG.E.EF:0, TF32:0)"
        return 0
    fi
    if ! command -v cuobjdump >/dev/null 2>&1; then
        log_err "cuobjdump not found in PATH."
        return 1
    fi

    if [[ ! -d "$BUILD_DIR" ]]; then
        log_err "Build directory does not exist: ${BUILD_DIR}"
        return 1
    fi

    # Build a lookup set of active CMake target directories when TargetDirectories.txt exists
    # so stale orphan *.dir folders under CMakeFiles/ are ignored.
    declare -A active_target_dirs=()
    local has_target_dirs=0
    local td_file="${BUILD_DIR}/CMakeFiles/TargetDirectories.txt"
    if [[ -f "$td_file" ]]; then
        has_target_dirs=1
        local td_line
        while IFS= read -r td_line; do
            [[ -n "$td_line" ]] || continue
            active_target_dirs["${td_line%/}"]=1
        done < "$td_file"
    fi

    local objects
    local -a CU_OBJS=()
    objects="$(find "$BUILD_DIR" -type f -name '*.cu.o' | sort)" || return 1
    if [[ -n "$objects" ]]; then mapfile -t CU_OBJS <<< "$objects"; fi

    local skipped_orphans=0
    if [[ "$has_target_dirs" -eq 1 && "${#CU_OBJS[@]}" -gt 0 ]]; then
        local active_filtered=()
        local candidate rel_cand target_dir_prefix
        for candidate in "${CU_OBJS[@]}"; do
            rel_cand="${candidate#"${BUILD_DIR}/"}"
            if [[ "$rel_cand" == CMakeFiles/*.dir/* ]]; then
                target_dir_prefix="${BUILD_DIR}/${rel_cand%%.dir/*}.dir"
                if [[ -z "${active_target_dirs[$target_dir_prefix]:-}" ]]; then
                    skipped_orphans=$((skipped_orphans + 1))
                    continue
                fi
            fi
            active_filtered+=("$candidate")
        done
        CU_OBJS=("${active_filtered[@]}")
    fi

    if [[ -n "$OBJ_EXCLUDE_REGEX" ]]; then
        local filtered=()
        for obj in "${CU_OBJS[@]}"; do
            if ! [[ "$obj" =~ $OBJ_EXCLUDE_REGEX ]]; then
                filtered+=("$obj")
            fi
        done
        CU_OBJS=("${filtered[@]}")
    fi

    local skipped_non_prod=0
    if [[ "$ENGINE_ONLY" -eq 1 ]]; then
        local prod_filtered=()
        for obj in "${CU_OBJS[@]}"; do
            local r="${obj#"${BUILD_DIR}/"}"
            if [[ "$(classify_cu_obj "$r")" == "prod" ]]; then
                prod_filtered+=("$obj")
            else
                skipped_non_prod=$((skipped_non_prod + 1))
            fi
        done
        CU_OBJS=("${prod_filtered[@]}")
    fi

    if [[ "${#CU_OBJS[@]}" -eq 0 ]]; then
        if [[ "$ENGINE_ONLY" -eq 1 ]]; then
            log_err "No production *.cu.o object files (native/**/*.cu.o) found under ${BUILD_DIR}. Build with -DQ4_CUDA=ON first."
        else
            log_err "No *.cu.o object files found under ${BUILD_DIR}. Build with -DQ4_CUDA=ON first."
        fi
        return 1
    fi

    if [[ "$skipped_orphans" -gt 0 ]]; then
        log_info "Skipped ${skipped_orphans} orphan *.cu.o file(s) not referenced by CMakeFiles/TargetDirectories.txt."
    fi
    if [[ "$ENGINE_ONLY" -eq 1 ]]; then
        log_info "Auditing ${#CU_OBJS[@]} production CUDA object file(s) under ${BUILD_DIR} (--engine-only; skipped ${skipped_non_prod} non-production object(s))..."
    else
        log_info "Auditing ${#CU_OBJS[@]} CUDA object file(s) under ${BUILD_DIR}..."
    fi
    printf '\n%-5s %-54s %7s %7s %8s %9s %6s  %s\n' \
        "SCOPE" "OBJECT" "STACK" "LOCAL" "LDL/STL" "STG.E.EF" "TF32" "STATUS"
    printf '%s\n' "--------------------------------------------------------------------------------------------------------------"

    local total_failures=0
    local prod_total=0 prod_pass=0 prod_fail=0
    local test_total=0 test_pass=0 test_fail=0
    local other_total=0 other_pass=0 other_fail=0
    local host_only=0
    local obj idx rec_kind rec_rel rec_scope rec_msg
    local stack_max local_max ldl_stl_cnt stg_ef_cnt tf32_cnt status

    local -a records=()
    if [[ "${#CU_OBJS[@]}" -gt 1 ]] && command -v xargs >/dev/null 2>&1 && \
       command -v mktemp >/dev/null 2>&1 && command -v rm >/dev/null 2>&1; then
        local work_dir
        work_dir="$(mktemp -d "${TMPDIR:-/tmp}/q4-sass-audit.XXXXXX")" || return 1
        export -f classify_cu_obj is_host_object audit_one_cu_obj
        local -a index_args=()
        for idx in "${!CU_OBJS[@]}"; do
            index_args+=("${idx}"$'\x1f'"${CU_OBJS[$idx]}")
        done
        # Run offline CPU-only cuobjdump checks in parallel (default 4 workers)
        # writing one result file per object to keep output deterministic.
        if ! printf '%s\0' "${index_args[@]}" | xargs -0 -P "$SASS_JOBS" -I{} bash -c '
            set -euo pipefail
            entry="$1"
            idx="${entry%%$'\''\x1f'\''*}"
            obj="${entry#*$'\''\x1f'\''}"
            audit_one_cu_obj "$2" "$obj" > "$3/${idx}.out" 2> "$3/${idx}.err"
        ' _ {} "$BUILD_DIR" "$work_dir"; then
            rm -rf -- "$work_dir"
            log_err "Parallel cuobjdump audit worker failed."
            return 1
        fi
        for idx in "${!CU_OBJS[@]}"; do
            if [[ -s "${work_dir}/${idx}.err" ]]; then
                while IFS= read -r line; do
                    printf '%s\n' "$line" >&2
                done < "${work_dir}/${idx}.err"
            fi
            records+=("$(<"${work_dir}/${idx}.out")")
        done
        rm -rf -- "$work_dir"
    else
        for obj in "${CU_OBJS[@]}"; do
            records+=("$(audit_one_cu_obj "$BUILD_DIR" "$obj")")
        done
    fi

    for rec in "${records[@]}"; do
        IFS=$'\t' read -r rec_kind rec_rel rest <<< "$rec"
        if [[ "$rec_kind" == "FATAL" ]]; then
            log_err "$rest"
            return 1
        elif [[ "$rec_kind" == "HOST" ]]; then
            log_info "HOST-ONLY ${rec_rel} (no device code)"
            host_only=$((host_only + 1))
            continue
        elif [[ "$rec_kind" != "AUDIT" ]]; then
            log_err "Unexpected audit record: $rec"
            return 1
        fi
        IFS=$'\t' read -r rec_scope stack_max local_max ldl_stl_cnt stg_ef_cnt tf32_cnt status <<< "$rest"

        if [[ "$status" != "PASS" ]]; then
            total_failures=$((total_failures + 1))
        fi

        case "$rec_scope" in
            prod)
                prod_total=$((prod_total + 1))
                if [[ "$status" == "PASS" ]]; then prod_pass=$((prod_pass + 1)); else prod_fail=$((prod_fail + 1)); fi
                ;;
            test)
                test_total=$((test_total + 1))
                if [[ "$status" == "PASS" ]]; then test_pass=$((test_pass + 1)); else test_fail=$((test_fail + 1)); fi
                ;;
            *)
                other_total=$((other_total + 1))
                if [[ "$status" == "PASS" ]]; then other_pass=$((other_pass + 1)); else other_fail=$((other_fail + 1)); fi
                ;;
        esac

        local disp_obj
        if [[ "${#rec_rel}" -gt 54 ]]; then
            disp_obj="...${rec_rel: -51}"
        else
            disp_obj="${rec_rel}"
        fi
        printf '%-5s %-54s %7d %7d %8d %9d %6d  %s\n' \
            "${rec_scope}" "${disp_obj}" "$stack_max" "$local_max" "$ldl_stl_cnt" "$stg_ef_cnt" "$tf32_cnt" "$status"

        if [[ "$status" == "FAIL" ]]; then
            log_err "SASS red-line violation in ${rec_rel}"
        fi
    done

    printf '\n[gpu-sanitizers] SASS Red-Line Summary:\n'
    printf '[gpu-sanitizers]   production (native/**/*.cu.o): %d/%d passed (%d failed)\n' \
        "$prod_pass" "$prod_total" "$prod_fail"
    if [[ "$ENGINE_ONLY" -eq 1 ]]; then
        printf '[gpu-sanitizers]   test       (tests/**/*.cu.o):  skipped (--engine-only)\n'
    else
        printf '[gpu-sanitizers]   test       (tests/**/*.cu.o):  %d/%d passed (%d failed)\n' \
            "$test_pass" "$test_total" "$test_fail"
    fi
    if [[ "$other_total" -gt 0 ]]; then
        printf '[gpu-sanitizers]   other:                         %d/%d passed (%d failed)\n' \
            "$other_pass" "$other_total" "$other_fail"
    fi
    local audited=$(( ${#CU_OBJS[@]} - host_only ))
    log_info "Host-only objects: ${host_only}"
    if [[ "$audited" -eq 0 ]]; then
        log_err "No device functions found in the selected objects."
        return 1
    fi
    printf '[gpu-sanitizers]   total:                         %d/%d passed (%d failed)\n' \
        "$(( audited - total_failures ))" "$audited" "$total_failures"

    if [[ "$total_failures" -gt 0 ]]; then
        log_err "cuobjdump red-line SASS check FAILED (${total_failures} offending .cu.o file(s): prod=${prod_fail}, test=${test_fail}, other=${other_fail})."
        return 1
    fi
    log_info "cuobjdump red-line SASS check PASSED across ${audited} object(s) with device functions."
    return 0
}

# ---------------------------------------------------------------------------
# 2. Exclusive GPU Guard + compute-sanitizer (memcheck / racecheck)
# ---------------------------------------------------------------------------
check_exclusive_gpu() {
    local apps
    if ! apps="$(nvidia-smi -i "$GPU_INDEX" --query-compute-apps=pid --format=csv,noheader,nounits 2>&1)"; then
        log_err "Cannot verify GPU $GPU_INDEX availability: $apps"
        return 1
    fi
    if [[ -n "${apps//[[:space:]]/}" ]]; then
        log_err "GPU $GPU_INDEX is busy or returned unexpected output: $apps"
        return 1
    fi
}

discover_gpu_test_commands() {
    local -n commands="$1"
    commands=()
    local manifest bin
    if [[ -f "$BUILD_DIR/CTestTestfile.cmake" ]]; then
        # Validate every entry before starting the first test. CTest omits
        # "command" when it cannot resolve the executable. Preserve model
        # directory arguments and spaces without evaluating shell input.
        if ! manifest="$(ctest --test-dir "$BUILD_DIR" --show-only=json-v1 -R "$TEST_REGEX" |
            python3 -c '
import json, os, sys
for test in json.load(sys.stdin)["tests"]:
    cmd = test.get("command")
    if not cmd or not os.path.isfile(cmd[0]) or not os.access(cmd[0], os.X_OK):
        sys.exit("Missing GPU test executable: " + test["name"])
    if any("\n" in arg or "\x1f" in arg for arg in cmd):
        sys.exit("Unsupported control character in GPU test command")
    print("\x1f".join(cmd) + "\x1f")
')"; then
            log_err "GPU test discovery failed. Rebuild engine_gpu_tests before running."
            return 1
        fi
        if [[ -n "$manifest" ]]; then mapfile -t commands <<< "$manifest"; fi
    elif [[ -d "$BUILD_DIR" ]]; then
        # Standalone test binaries without CTest metadata.
        manifest="$(find "$BUILD_DIR" -maxdepth 2 -type f -executable | sort)" || return 1
        while IFS= read -r bin; do
            if [[ -n "$bin" && "${bin##*/}" =~ $TEST_REGEX ]]; then
                commands+=("$bin")
            fi
        done <<< "$manifest"
    fi
    if [[ "${#commands[@]}" -eq 0 ]]; then
        log_err "No GPU tests matching '$TEST_REGEX' found in $BUILD_DIR."
        return 1
    fi
}

run_compute_sanitizer_sweep() {
    log_step "2/2 compute-sanitizer Sweep (tools=$SANITIZER_TOOLS, regex=$TEST_REGEX, gpu=$GPU_INDEX)"

    local -a tools gpu_commands tool_args cmd
    local tool command_line bname failures=0
    IFS=',' read -r -a tools <<< "$SANITIZER_TOOLS"
    if [[ ${#tools[@]} -eq 0 ]]; then
        log_err "No sanitizer tools selected."
        return 2
    fi
    for tool in "${tools[@]}"; do
        case "$tool" in
            memcheck|racecheck|initcheck|synccheck) ;;
            *) log_err "Unsupported compute-sanitizer tool: $tool"; return 2 ;;
        esac
    done

    if [[ "$DRY_RUN" -eq 1 ]]; then
        log_info "[dry-run] Would acquire ${Q4_GPU_LOCK} and verify GPU $GPU_INDEX before each test."
        if [[ ! -d "$BUILD_DIR" ]]; then
            log_info "[dry-run] Would discover GPU tests matching '$TEST_REGEX' in $BUILD_DIR."
            return 0
        fi
    else
        acquire_q4_lock "${Q4_GPU_LOCK}" -n || return 1
        if ! command -v compute-sanitizer >/dev/null 2>&1; then
            release_q4_lock
            log_err "compute-sanitizer not found in PATH."
            return 1
        fi
        if ! command -v timeout >/dev/null 2>&1; then
            release_q4_lock
            log_err "timeout is required to bound compute-sanitizer runs."
            return 1
        fi
    fi
    discover_gpu_test_commands gpu_commands || { release_q4_lock; return 1; }

    for tool in "${tools[@]}"; do
        tool_args=(--tool "$tool" --error-exitcode 1)
        if [[ "$tool" == "memcheck" ]]; then
            tool_args+=(--leak-check "$MEMCHECK_LEAK_CHECK" --report-api-errors explicit)
        elif [[ "$tool" == "racecheck" ]]; then
            tool_args+=(--racecheck-report "$RACECHECK_REPORT")
        fi
        for command_line in "${gpu_commands[@]}"; do
            IFS=$'\x1f' read -r -a cmd <<< "$command_line" || { release_q4_lock; return 1; }
            bname="${cmd[0]##*/}"
            if [[ "$DRY_RUN" -eq 1 ]]; then
                printf '[dry-run] CUDA_VISIBLE_DEVICES=%q timeout --kill-after=15 %q compute-sanitizer' "$GPU_INDEX" "$SANITIZER_TIMEOUT"
                printf ' %q' "${tool_args[@]}" "${cmd[@]}"
                printf '\n'
                continue
            fi
            check_exclusive_gpu || { release_q4_lock; return 1; }
            log_info "Running compute-sanitizer --tool $tool on $bname (timeout=${SANITIZER_TIMEOUT}s)..."
            # Treat both a skip exit code and zero-exit [SKIP] output
            # as incomplete coverage. pipefail preserves sanitizer errors.
            if CUDA_VISIBLE_DEVICES="$GPU_INDEX" timeout --kill-after=15 "$SANITIZER_TIMEOUT" \
                    compute-sanitizer "${tool_args[@]}" "${cmd[@]}" 2>&1 |
                    awk '{ print; fflush() } /^\[SKIP\]/ { skipped=1 } END { if (skipped) exit 77 }'; then
                log_info "PASS: $tool / $bname"
            else
                log_err "Failed or skipped: $tool / $bname"
                failures=$((failures + 1))
            fi
        done
    done

    if [[ "$failures" -gt 0 ]]; then
        release_q4_lock
        log_err "compute-sanitizer sweep incomplete ($failures failed or skipped)."
        return 1
    fi
    release_q4_lock
}

# Keep these calls outside conditional functions so unexpected failures
# propagate through errexit, and a failed offline audit never starts GPU work.
if [[ "$SANITIZER_ONLY" -eq 0 ]]; then
    run_cuobjdump_redline_check
fi
if [[ "$SASS_ONLY" -eq 0 ]]; then
    run_compute_sanitizer_sweep
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
    log_step "DRY RUN COMPLETE"
else
    log_step "ALL REQUESTED CHECKS PASSED"
fi
