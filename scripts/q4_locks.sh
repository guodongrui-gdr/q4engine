#!/usr/bin/env bash

# Shared lock helpers for Q4Engine build and GPU serialization.
# Defaults preserve /tmp/q4_build.lock and /tmp/q4_gpu.lock compatibility,
# while allowing override via Q4_BUILD_LOCK, Q4_GPU_LOCK, or Q4_LOCK_DIR.

if [[ -n "${Q4_LOCK_DIR:-}" ]]; then
    : "${Q4_BUILD_LOCK:=${Q4_LOCK_DIR%/}/q4_build.lock}"
    : "${Q4_GPU_LOCK:=${Q4_LOCK_DIR%/}/q4_gpu.lock}"
else
    : "${Q4_BUILD_LOCK:=/tmp/q4_build.lock}"
    : "${Q4_GPU_LOCK:=/tmp/q4_gpu.lock}"
fi

# Create parent directory for non-/tmp lock paths with restricted permissions.
ensure_q4_lock_dir() {
    local path="$1"
    local lock_dir
    if [[ "$path" == */* ]]; then
        lock_dir="${path%/*}"
        [[ -n "$lock_dir" ]] || lock_dir="/"
    else
        return 0
    fi
    if [[ "$lock_dir" == "/tmp" || "$lock_dir" == "/" ]]; then
        return 0
    fi
    if [[ -L "$lock_dir" ]]; then
        printf 'Refusing symlink lock directory %s\n' "$lock_dir" >&2
        return 1
    fi
    if [[ ! -d "$lock_dir" ]]; then
        mkdir -p -m 700 -- "$lock_dir" || return 1
    fi
}

# Usage: acquire_q4_lock /tmp/q4_build.lock [-n]
# Hold until the calling shell exits or calls release_q4_lock / closes
# Q4_LOCK_FD. An outer flock invocation may already own the same open file
# description. Lock through that descriptor again to avoid blocking on
# ourselves, leaving its lifetime alone.
acquire_q4_lock() {
    local path="$1" fd
    shift
    Q4_LOCK_FD=
    ensure_q4_lock_dir "$path" || return 1
    if [[ -L "$path" ]]; then
        printf 'Refusing symlink lock file %s\n' "$path" >&2
        return 1
    fi
    for fd in /proc/self/fd/*; do
        if [[ "$fd" -ef "$path" ]]; then
            if flock -n "${fd##*/}"; then return 0; fi
            printf 'Could not acquire inherited lock %s\n' "$path" >&2
            return 1
        fi
    done
    exec {Q4_LOCK_FD}>>"$path" || return 1
    if ! flock "$@" "$Q4_LOCK_FD"; then
        printf 'Could not acquire lock %s\n' "$path" >&2
        exec {Q4_LOCK_FD}>&-
        Q4_LOCK_FD=
        return 1
    fi
}

release_q4_lock() {
    if [[ -n "${Q4_LOCK_FD:-}" ]]; then
        exec {Q4_LOCK_FD}>&- || true
        Q4_LOCK_FD=
    fi
}
