#!/usr/bin/env bash
# CMake CUDA compiler launcher limiting concurrent nvcc invocations to 2 slots.
# Features:
#   - Private per-user lock directory via Q4_NVCC_LOCK_DIR
#     (default: ${XDG_RUNTIME_DIR}/q4-nvcc or /tmp/q4-nvcc-$UID, mode 0700).
#   - Closes the lock FD in the child compiler process so orphaned subprocesses
#     cannot pin a slot while the launcher still holds it until wait returns.
#   - When invoked with ccache as $1, delegates via CCACHE_PREFIX so cache hits
#     return immediately without waiting for an nvcc slot.
set -euo pipefail

if [[ $# -eq 0 ]]; then
    printf 'Usage: limit_cuda_compile.sh <compiler-or-launcher> [args...]\n' >&2
    exit 2
fi

# Smart ccache integration: only acquire an nvcc slot on cache miss.
if [[ -z "${Q4_NVCC_SLOT_HELD:-}" && $# -ge 2 && "${1##*/}" == "ccache" ]]; then
    if [[ -z "${CCACHE_PREFIX:-}" ]]; then
        self_script="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/$(basename -- "${BASH_SOURCE[0]}")"
        if [[ -x "${self_script}" ]]; then
            exec env CCACHE_PREFIX="${self_script}" "$@"
        fi
    fi
fi

# Resolve a private per-user lock directory to avoid /tmp collisions & symlink hijacks.
uid_val="${UID:-$(id -u)}"
if [[ -n "${Q4_NVCC_LOCK_DIR:-}" ]]; then
    LOCK_DIR="${Q4_NVCC_LOCK_DIR}"
elif [[ -n "${XDG_RUNTIME_DIR:-}" && -d "${XDG_RUNTIME_DIR}" && ! -L "${XDG_RUNTIME_DIR}" ]]; then
    LOCK_DIR="${XDG_RUNTIME_DIR%/}/q4-nvcc"
else
    LOCK_DIR="/tmp/q4-nvcc-${uid_val}"
fi

if [[ -L "${LOCK_DIR}" ]]; then
    printf 'limit_cuda_compile.sh: refusing symlink lock dir: %s\n' "${LOCK_DIR}" >&2
    exit 1
fi
if [[ ! -d "${LOCK_DIR}" ]]; then
    mkdir -p -m 700 -- "${LOCK_DIR}"
fi
if [[ ! -O "${LOCK_DIR}" ]]; then
    printf 'limit_cuda_compile.sh: lock dir not owned by current user: %s\n' "${LOCK_DIR}" >&2
    exit 1
fi

delay_ms=20
max_delay_ms=100

while true; do
    for slot in 0 1; do
        lock_file="${LOCK_DIR}/q4_nvcc_${slot}.lock"
        if [[ -L "${lock_file}" ]]; then
            printf 'limit_cuda_compile.sh: refusing symlink lock file: %s\n' "${lock_file}" >&2
            exit 1
        fi
        exec 9>>"${lock_file}"
        if flock -n -E 75 9; then
            rc=0
            # Close FD 9 in the child so orphaned subprocesses cannot pin the slot;
            # this parent shell keeps FD 9 open until the compiler finishes.
            Q4_NVCC_SLOT_HELD=1 "$@" 9>&- || rc=$?
            exec 9>&-
            exit "${rc}"
        else
            rc=$?
            exec 9>&-
            if [[ "${rc}" != 75 ]]; then
                exit "${rc}"
            fi
        fi
    done
    # Gradually increase retry wait from 0.02s up to 0.10s.
    printf -v sleep_s '0.%03d' "${delay_ms}"
    sleep "${sleep_s}"
    delay_ms=$(( delay_ms * 3 / 2 ))
    if (( delay_ms > max_delay_ms )); then
        delay_ms=${max_delay_ms}
    fi
done
