#!/usr/bin/env bash
# Q4Engine (`q4_serve`) production readiness, Prometheus metrics, and GPU health watchdog.
# Features: /ready + /metrics + optional nvidia-smi GPU health checks, consecutive failure threshold,
# gradually increasing restart wait time, pause restarts after too many failures in a time window,
# and --once / --dry-run modes.

set -euo pipefail

URL="${Q4_WATCHDOG_URL:-http://127.0.0.1:30099}"
API_KEY_FILE="${Q4_WATCHDOG_API_KEY_FILE:-}"
INTERVAL="${Q4_WATCHDOG_INTERVAL:-10}"
HTTP_TIMEOUT="${Q4_WATCHDOG_TIMEOUT:-5}"
FAIL_THRESHOLD="${Q4_WATCHDOG_FAIL_THRESHOLD:-3}"
HEALTHY_RESET="${Q4_WATCHDOG_HEALTHY_RESET:-3}"
BACKOFF_INITIAL="${Q4_WATCHDOG_BACKOFF_INITIAL:-5}"
BACKOFF_MAX="${Q4_WATCHDOG_BACKOFF_MAX:-300}"
MAX_RESTARTS="${Q4_WATCHDOG_MAX_RESTARTS:-5}"
RESTART_WINDOW="${Q4_WATCHDOG_RESTART_WINDOW:-1800}"
MAX_KV_UTIL="${Q4_WATCHDOG_MAX_KV_UTIL:-0.98}"
MAX_STATE_UTIL="${Q4_WATCHDOG_MAX_STATE_UTIL:-0.98}"
MAX_QUEUED="${Q4_WATCHDOG_MAX_QUEUED:-128}"
MAX_GPU_TEMP="${Q4_WATCHDOG_MAX_GPU_TEMP:-88}"
GPU_INDEX="${Q4_WATCHDOG_GPU_INDEX:-0}"
SKIP_GPU="${Q4_WATCHDOG_SKIP_GPU:-0}"
SYSTEMD_SERVICE="${Q4_WATCHDOG_SERVICE:-}"
RESTART_CMD="${Q4_WATCHDOG_RESTART_CMD:-}"
ALERT_CMD="${Q4_WATCHDOG_ALERT_CMD:-}"
LOG_FILE="${Q4_WATCHDOG_LOG_FILE:-}"
RUN_ONCE=0
DRY_RUN=0

STOP_REQUESTED=0
CONSECUTIVE_FAILS=0
CONSECUTIVE_OK=0
CURRENT_BACKOFF="$BACKOFF_INITIAL"
PREV_503_COUNT=""
PREV_ERR_COUNT=""
DIAG_REASONS=""
declare -a RESTART_TIMESTAMPS=()
declare -a TMP_FILES=()

cleanup_tmp_files() {
    local f
    for f in "${TMP_FILES[@]:-}"; do
        [[ -n "$f" ]] && rm -f "$f"
    done
    TMP_FILES=()
}
trap cleanup_tmp_files EXIT

usage() {
    cat <<'EOF'
Usage: health_watchdog.sh [options]

Monitors a running q4_serve instance via /ready, /metrics, and optional GPU health,
with consecutive failure threshold, gradually increasing restart wait time, and pause-on-repeated-failures protection.

Options:
  --url <url>                Target q4_serve base URL (default: http://127.0.0.1:30099)
  --api-key-file <path>      File containing the raw /metrics Bearer token (Q4_WATCHDOG_API_KEY_FILE)
  --interval <sec>           Poll interval in seconds (default: 10)
  --timeout <sec>            Per-HTTP-request curl timeout in seconds (default: 5)
  --fail-threshold <N>       Consecutive readiness failures before restart action (default: 3)
  --healthy-reset <N>        Consecutive healthy checks before resetting restart wait time (default: 3)
  --backoff-initial <sec>    Initial restart wait time in seconds (default: 5)
  --backoff-max <sec>        Maximum restart wait time in seconds (default: 300)
  --max-restarts <N>         Max restarts allowed within --restart-window (default: 5)
  --restart-window <sec>     Time window in seconds before pausing repeated restarts (default: 1800)
  --max-kv-util <0..1>       Non-reclaimable KV page usage warning threshold (default: 0.98)
  --max-state-util <0..1>    Resident state slot usage warning threshold (default: 0.98)
  --max-queued <N>           Queued/waiting request warning threshold (default: 128)
  --max-gpu-temp <C>         Max GPU temperature in Celsius (default: 88)
  --gpu-index <idx>          GPU index to query with nvidia-smi (default: 0)
  --skip-gpu                 Skip nvidia-smi GPU health checks (CPU-only / container hosts)
  --service <unit>           systemd service name to restart (e.g. q4-serve.service)
  --restart-cmd <cmd>        Custom shell command to execute on restart (overrides --service)
  --alert-cmd <cmd>          Optional shell command invoked on CRITICAL or paused-restart events
  --log-file <path>          Optional file to append structured log lines
  --once                     Run a single health check cycle and exit (0=healthy, 1=unhealthy)
  --dry-run                  Log actions without executing any service restart
  -h, --help                 Show this help message and exit
EOF
}

log_msg() {
    local level="$1"
    shift
    local ts
    ts="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    local line="[${ts}] [${level}] $*"
    printf '%s\n' "$line" >&2
    if [[ -n "$LOG_FILE" ]]; then
        printf '%s\n' "$line" >> "$LOG_FILE"
    fi
}

emit_alert() {
    local message="$1"
    log_msg "CRITICAL" "$message"
    if [[ -n "$ALERT_CMD" ]]; then
        if [[ "$DRY_RUN" -eq 1 ]]; then
            log_msg "INFO" "dry-run: would invoke alert-cmd: $ALERT_CMD"
        else
            Q4_WATCHDOG_ALERT_MESSAGE="$message" bash -c "$ALERT_CMD" || \
                log_msg "WARN" "alert-cmd returned non-zero status"
        fi
    fi
}

on_signal() {
    STOP_REQUESTED=1
    log_msg "INFO" "Received termination signal; exiting cleanly after current cycle."
}

trap on_signal INT TERM

is_nonneg_int() {
    [[ "$1" =~ ^[0-9]+$ ]]
}

is_unit_float() {
    [[ "$1" =~ ^([0-9]+(\.[0-9]+)?|\.[0-9]+)$ ]] && \
        awk -v v="$1" 'BEGIN { exit !(v + 0 >= 0 && v + 0 <= 1) }'
}

add_diag_reason() {
    local reason="$1"
    if [[ -z "$DIAG_REASONS" ]]; then
        DIAG_REASONS="$reason"
    elif [[ ",${DIAG_REASONS}," != *",${reason},"* ]]; then
        DIAG_REASONS="${DIAG_REASONS},${reason}"
    fi
}

sanitize_err_summary() {
    local err_file="$1"
    local secret="${2:-}"
    local summary
    summary="$(tr '\r\n' '  ' < "$err_file" 2>/dev/null | sed -E 's/[[:space:]]+/ /g; s/^ //; s/ $//' | cut -c1-200)"
    if [[ -n "$secret" ]]; then
        summary="${summary//"$secret"/[REDACTED]}"
    fi
    printf '%s' "${summary:-none}"
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --url)
                URL="${2:?missing value for --url}"; shift 2 ;;
            --api-key-file)
                API_KEY_FILE="${2:?missing value for --api-key-file}"; shift 2 ;;
            --interval)
                INTERVAL="${2:?missing value for --interval}"; shift 2 ;;
            --timeout)
                HTTP_TIMEOUT="${2:?missing value for --timeout}"; shift 2 ;;
            --fail-threshold)
                FAIL_THRESHOLD="${2:?missing value for --fail-threshold}"; shift 2 ;;
            --healthy-reset)
                HEALTHY_RESET="${2:?missing value for --healthy-reset}"; shift 2 ;;
            --backoff-initial)
                BACKOFF_INITIAL="${2:?missing value for --backoff-initial}"; shift 2 ;;
            --backoff-max)
                BACKOFF_MAX="${2:?missing value for --backoff-max}"; shift 2 ;;
            --max-restarts)
                MAX_RESTARTS="${2:?missing value for --max-restarts}"; shift 2 ;;
            --restart-window)
                RESTART_WINDOW="${2:?missing value for --restart-window}"; shift 2 ;;
            --max-kv-util)
                MAX_KV_UTIL="${2:?missing value for --max-kv-util}"; shift 2 ;;
            --max-state-util)
                MAX_STATE_UTIL="${2:?missing value for --max-state-util}"; shift 2 ;;
            --max-queued)
                MAX_QUEUED="${2:?missing value for --max-queued}"; shift 2 ;;
            --max-gpu-temp)
                MAX_GPU_TEMP="${2:?missing value for --max-gpu-temp}"; shift 2 ;;
            --gpu-index)
                GPU_INDEX="${2:?missing value for --gpu-index}"; shift 2 ;;
            --skip-gpu)
                SKIP_GPU=1; shift ;;
            --service)
                SYSTEMD_SERVICE="${2:?missing value for --service}"; shift 2 ;;
            --restart-cmd)
                RESTART_CMD="${2:?missing value for --restart-cmd}"; shift 2 ;;
            --alert-cmd)
                ALERT_CMD="${2:?missing value for --alert-cmd}"; shift 2 ;;
            --log-file)
                LOG_FILE="${2:?missing value for --log-file}"; shift 2 ;;
            --once)
                RUN_ONCE=1; shift ;;
            --dry-run)
                DRY_RUN=1; shift ;;
            -h|--help)
                usage; exit 0 ;;
            *)
                echo "Unknown argument: $1" >&2
                usage >&2
                exit 2 ;;
        esac
    done

    for val in "$INTERVAL" "$HTTP_TIMEOUT" "$FAIL_THRESHOLD" "$HEALTHY_RESET" \
               "$BACKOFF_INITIAL" "$BACKOFF_MAX" "$MAX_RESTARTS" "$RESTART_WINDOW" \
               "$MAX_QUEUED" "$MAX_GPU_TEMP" "$GPU_INDEX"; do
        if ! is_nonneg_int "$val"; then
            echo "Invalid integer option value: $val" >&2
            exit 2
        fi
    done

    if [[ "$INTERVAL" -lt 1 ]]; then
        echo "Invalid --interval: must be >= 1 (got ${INTERVAL})" >&2
        exit 2
    fi
    if [[ "$HTTP_TIMEOUT" -lt 1 ]]; then
        echo "Invalid --timeout: must be >= 1 (got ${HTTP_TIMEOUT})" >&2
        exit 2
    fi
    if [[ "$FAIL_THRESHOLD" -lt 1 ]]; then
        echo "Invalid --fail-threshold: must be >= 1 (got ${FAIL_THRESHOLD})" >&2
        exit 2
    fi
    if [[ "$HEALTHY_RESET" -lt 1 ]]; then
        echo "Invalid --healthy-reset: must be >= 1 (got ${HEALTHY_RESET})" >&2
        exit 2
    fi
    if [[ "$BACKOFF_INITIAL" -lt 1 ]]; then
        echo "Invalid --backoff-initial: must be >= 1 (got ${BACKOFF_INITIAL})" >&2
        exit 2
    fi
    if [[ "$BACKOFF_INITIAL" -gt "$BACKOFF_MAX" ]]; then
        echo "Invalid backoff range: --backoff-initial (${BACKOFF_INITIAL}) must be <= --backoff-max (${BACKOFF_MAX})" >&2
        exit 2
    fi
    if [[ "$RESTART_WINDOW" -lt 1 ]]; then
        echo "Invalid --restart-window: must be >= 1 (got ${RESTART_WINDOW})" >&2
        exit 2
    fi
    if ! is_unit_float "$MAX_KV_UTIL"; then
        echo "Invalid --max-kv-util: must be a float in [0, 1] (got ${MAX_KV_UTIL})" >&2
        exit 2
    fi
    if ! is_unit_float "$MAX_STATE_UTIL"; then
        echo "Invalid --max-state-util: must be a float in [0, 1] (got ${MAX_STATE_UTIL})" >&2
        exit 2
    fi

    URL="${URL%/}"
    CURRENT_BACKOFF="$BACKOFF_INITIAL"
}

extract_metric() {
    local metrics_text="$1"
    local metric_name="$2"
    awk -v m="$metric_name" '$1 == m { print $2; found=1; exit } END { if (!found) print "" }' <<< "$metrics_text"
}

float_gt() {
    awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 > b + 0) }'
}

check_ready() {
    local tmp_body tmp_err
    tmp_body="$(mktemp)" || return 2
    TMP_FILES+=("$tmp_body")
    tmp_err="$(mktemp)" || { cleanup_tmp_files; return 2; }
    TMP_FILES+=("$tmp_err")
    local http_code rc=0
    http_code="$(curl -q -sS -m "$HTTP_TIMEOUT" -o "$tmp_body" -w '%{http_code}' "${URL}/ready" 2>"$tmp_err")" || rc=$?
    local body err_summary
    body="$(cat "$tmp_body" 2>/dev/null || true)"
    err_summary="$(sanitize_err_summary "$tmp_err")"
    cleanup_tmp_files

    # Restart only on a failed service probe. Credentials, a bad probe URL,
    # planned draining and the connection limit require operator attention.
    if [[ "$rc" -ne 0 ]]; then
        log_msg "ERROR" "/ready curl failed: rc=${rc} err=${err_summary}"
        case "$rc" in
            7|28|52|56) return 1 ;;  # refused, timeout, empty reply, receive error
            *)
                add_diag_reason "ready_curl_rc_${rc}"
                return 2 ;;
        esac
    fi
    if [[ "$body" =~ '"shutting_down"'[[:space:]]*:[[:space:]]*true || "$body" == *'server is shutting down'* ]]; then
        log_msg "WARN" "/ready reports shutdown pressure, http_code=${http_code}"
        add_diag_reason "ready_shutdown"
        return 2
    fi
    if [[ "$body" == *'server overloaded:'* ]]; then
        log_msg "WARN" "/ready reports connection pressure, http_code=${http_code}"
        add_diag_reason "ready_overload"
        return 2
    fi
    if [[ "$http_code" != 200 && "$http_code" != 5?? ]]; then
        log_msg "ERROR" "Check /ready probe configuration, http_code=${http_code}"
        add_diag_reason "ready_probe_config_${http_code}"
        return 2
    fi
    if [[ "$http_code" != 200 || "$body" =~ '"ready"'[[:space:]]*:[[:space:]]*false ]]; then
        log_msg "ERROR" "/ready returned not ready, http_code=${http_code}"
        return 1
    fi
    if [[ ! "$body" =~ '"ready"'[[:space:]]*:[[:space:]]*true ]]; then
        log_msg "ERROR" "Unexpected /ready response. Check the probe URL"
        add_diag_reason "ready_unexpected"
        return 2
    fi
    return 0
}

check_metrics() {
    local -a auth_args=()
    local header="" token=""
    if [[ -n "$API_KEY_FILE" ]]; then
        # Re-read on each poll to support atomic credential rotation. Keep
        # credentials out of argv, child environments, request URLs and logs.
        if [[ ! -f "$API_KEY_FILE" || ! -r "$API_KEY_FILE" ]] ||
           ! token="$(<"$API_KEY_FILE")"; then
            log_msg "ERROR" "/metrics token file must be readable and contain one nonempty token"
            add_diag_reason "metrics_token_invalid"
            return 1
        fi
        # Strip a single trailing CR so CRLF-saved token files are accepted.
        token="${token%$'\r'}"
        if [[ -z "$token" || "$token" == *[[:cntrl:][:space:]]* ]]; then
            log_msg "ERROR" "/metrics token file must be readable and contain one nonempty token"
            add_diag_reason "metrics_token_invalid"
            return 1
        fi
        auth_args=(--header @-)
        header="Authorization: Bearer ${token}"
    fi
    local tmp_body tmp_err
    tmp_body="$(mktemp)" || return 1
    TMP_FILES+=("$tmp_body")
    tmp_err="$(mktemp)" || { cleanup_tmp_files; return 1; }
    TMP_FILES+=("$tmp_err")
    local http_code rc=0
    http_code="$(curl -q -sS -m "$HTTP_TIMEOUT" -o "$tmp_body" -w '%{http_code}' \
        "${auth_args[@]}" "${URL}/metrics" <<< "$header" 2>"$tmp_err")" || rc=$?
    local metrics err_summary
    metrics="$(cat "$tmp_body" 2>/dev/null || true)"
    err_summary="$(sanitize_err_summary "$tmp_err" "$token")"
    cleanup_tmp_files

    if [[ "$rc" -ne 0 ]]; then
        log_msg "ERROR" "/metrics curl failed: rc=${rc} err=${err_summary}"
        add_diag_reason "metrics_curl_rc_${rc}"
        return 1
    fi
    if [[ "$http_code" == 401 || "$http_code" == 403 ]]; then
        log_msg "ERROR" "/metrics authentication failed, http_code=${http_code}. Check --api-key-file"
        add_diag_reason "metrics_auth_${http_code}"
        return 1
    fi
    if [[ "$http_code" != "200" || "$metrics" != *q4engine_* ]]; then
        log_msg "ERROR" "/metrics scrape failed: http_code=${http_code}"
        add_diag_reason "metrics_scrape_${http_code}"
        return 1
    fi

    local kv_used kv_total kv_idle st_used st_total queued sched_waiting active_req conn_active conn_max rej_503 err_tot l4_cb_open
    kv_used="$(extract_metric "$metrics" "q4engine_kv_pages_used")"
    [[ -z "$kv_used" ]] && kv_used="$(extract_metric "$metrics" "q4engine_session_used_pages")"
    kv_total="$(extract_metric "$metrics" "q4engine_kv_pages_total")"
    kv_idle="$(extract_metric "$metrics" "q4engine_kv_pages_reclaimable_idle")"

    st_used="$(extract_metric "$metrics" "q4engine_resident_states_used")"
    [[ -z "$st_used" ]] && st_used="$(extract_metric "$metrics" "q4engine_session_used_state_slots")"
    st_total="$(extract_metric "$metrics" "q4engine_resident_states_total")"

    queued="$(extract_metric "$metrics" "q4engine_requests_queued")"
    sched_waiting="$(extract_metric "$metrics" "q4engine_scheduler_waiting_requests")"
    active_req="$(extract_metric "$metrics" "q4engine_requests_active")"
    conn_active="$(extract_metric "$metrics" "q4engine_connections_active")"
    conn_max="$(extract_metric "$metrics" "q4engine_connections_max")"
    rej_503="$(extract_metric "$metrics" "q4engine_requests_rejected_503_total")"
    err_tot="$(extract_metric "$metrics" "q4engine_requests_error_total")"
    l4_cb_open="$(extract_metric "$metrics" "q4engine_kv_tier_l4_circuit_open")"

    local pressure=0
    local kv_util="n/a"
    local st_util="n/a"

    if [[ -n "$kv_used" ]] && [[ -n "$kv_total" ]] && float_gt "$kv_total" "0"; then
        kv_util="$(awk -v u="$kv_used" -v i="${kv_idle:-0}" -v t="$kv_total" \
            'BEGIN { printf "%.4f", (u > i ? u - i : 0) / t }')"
        if float_gt "$kv_util" "$MAX_KV_UTIL"; then
            log_msg "WARN" "Non-reclaimable KV utilization ${kv_util} exceeds max ${MAX_KV_UTIL}"
            add_diag_reason "kv_util_high"
            pressure=1
        fi
    fi

    if [[ -n "$st_used" ]] && [[ -n "$st_total" ]] && float_gt "$st_total" "0"; then
        st_util="$(awk -v u="$st_used" -v t="$st_total" 'BEGIN { printf "%.4f", u / t }')"
        if float_gt "$st_util" "$MAX_STATE_UTIL"; then
            log_msg "WARN" "Resident state utilization ${st_util} (${st_used}/${st_total}) exceeds max ${MAX_STATE_UTIL}"
            add_diag_reason "state_util_high"
            pressure=1
        fi
    fi

    local eff_queued="${sched_waiting:-${queued:-0}}"
    if [[ -n "$eff_queued" ]] && float_gt "$eff_queued" "$MAX_QUEUED"; then
        log_msg "WARN" "Queued requests ${eff_queued} exceeds max ${MAX_QUEUED}"
        add_diag_reason "queue_high"
        pressure=1
    fi

    if [[ -n "$l4_cb_open" ]] && float_gt "$l4_cb_open" "0"; then
        log_msg "WARN" "L4 remote KV tier circuit breaker is OPEN (q4engine_kv_tier_l4_circuit_open=${l4_cb_open})"
        add_diag_reason "l4_circuit_open"
        pressure=1
    fi

    # Warn on 503 or error counter jumps without triggering unnecessary restarts by themselves
    if [[ -n "$rej_503" ]] && [[ -n "$PREV_503_COUNT" ]] && float_gt "$rej_503" "$PREV_503_COUNT"; then
        log_msg "WARN" "HTTP 503 backpressure counter increased: ${PREV_503_COUNT} -> ${rej_503}"
    fi
    if [[ -n "$err_tot" ]] && [[ -n "$PREV_ERR_COUNT" ]] && float_gt "$err_tot" "$PREV_ERR_COUNT"; then
        log_msg "WARN" "Request error counter increased: ${PREV_ERR_COUNT} -> ${err_tot}"
    fi
    [[ -n "$rej_503" ]] && PREV_503_COUNT="$rej_503"
    [[ -n "$err_tot" ]] && PREV_ERR_COUNT="$err_tot"

    log_msg "INFO" "metrics: kv=${kv_used:-?}/${kv_total:-?} reclaimable=${kv_idle:-?} pressure=${kv_util} states=${st_used:-?}/${st_total:-?} (${st_util}) active=${active_req:-?} queued=${eff_queued} conn=${conn_active:-?}/${conn_max:-?}"
    return "$pressure"
}

check_gpu_health() {
    if [[ "$SKIP_GPU" -eq 1 ]]; then
        return 0
    fi
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        log_msg "WARN" "nvidia-smi not found; skipping GPU health check (pass --skip-gpu to silence)"
        return 0
    fi

    local smi_out
    if ! smi_out="$(nvidia-smi -i "$GPU_INDEX" \
        --query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu,ecc.errors.uncorrected.volatile.total \
        --format=csv,noheader,nounits 2>/dev/null)"; then
        log_msg "ERROR" "nvidia-smi query failed on GPU ${GPU_INDEX}"
        add_diag_reason "gpu_query_failed"
        return 1
    fi

    local temp mem_used mem_total gpu_util ecc_uncorr
    IFS=',' read -r temp mem_used mem_total gpu_util ecc_uncorr <<< "$smi_out"
    temp="$(echo "${temp:-}" | tr -d '[:space:]')"
    mem_used="$(echo "${mem_used:-}" | tr -d '[:space:]')"
    mem_total="$(echo "${mem_total:-}" | tr -d '[:space:]')"
    gpu_util="$(echo "${gpu_util:-}" | tr -d '[:space:]')"
    ecc_uncorr="$(echo "${ecc_uncorr:-}" | tr -d '[:space:]')"

    local unhealthy=0
    if is_nonneg_int "$temp" && [[ "$temp" -gt "$MAX_GPU_TEMP" ]]; then
        log_msg "ERROR" "GPU ${GPU_INDEX} temperature ${temp}C exceeds threshold ${MAX_GPU_TEMP}C"
        add_diag_reason "gpu_temp_high"
        unhealthy=1
    fi
    if is_nonneg_int "$ecc_uncorr" && [[ "$ecc_uncorr" -gt 0 ]]; then
        log_msg "ERROR" "GPU ${GPU_INDEX} reports ${ecc_uncorr} uncorrected volatile ECC errors"
        add_diag_reason "gpu_ecc_uncorr"
        unhealthy=1
    fi

    log_msg "INFO" "gpu[${GPU_INDEX}]: temp=${temp}C vram=${mem_used}/${mem_total}MiB util=${gpu_util}% ecc_uncorr=${ecc_uncorr:-n/a}"
    return "$unhealthy"
}

prune_restart_window() {
    local now="$1"
    local cutoff=$(( now - RESTART_WINDOW ))
    local -a kept=()
    local ts
    if [[ "${#RESTART_TIMESTAMPS[@]}" -gt 0 ]]; then
        for ts in "${RESTART_TIMESTAMPS[@]}"; do
            if [[ "$ts" -ge "$cutoff" ]]; then
                kept+=("$ts")
            fi
        done
    fi
    if [[ "${#kept[@]}" -gt 0 ]]; then
        RESTART_TIMESTAMPS=("${kept[@]}")
    else
        RESTART_TIMESTAMPS=()
    fi
}

trigger_restart() {
    local now
    now="$(date +%s)"
    prune_restart_window "$now"

    if [[ "${#RESTART_TIMESTAMPS[@]}" -ge "$MAX_RESTARTS" ]]; then
        emit_alert "Circuit breaker tripped: ${#RESTART_TIMESTAMPS[@]} restarts in last ${RESTART_WINDOW}s (max=${MAX_RESTARTS}); refusing further automatic restarts for ${URL}."
        return 1
    fi

    if [[ -z "$RESTART_CMD" ]] && [[ -z "$SYSTEMD_SERVICE" ]]; then
        emit_alert "Service at ${URL} failed ${CONSECUTIVE_FAILS} consecutive checks; no --service or --restart-cmd configured (alert-only mode)."
        return 0
    fi

    RESTART_TIMESTAMPS+=("$now")
    if [[ "$DRY_RUN" -eq 1 ]]; then
        if [[ -n "$RESTART_CMD" ]]; then
            log_msg "WARN" "dry-run: would run restart-cmd '${RESTART_CMD}' (backoff=${CURRENT_BACKOFF}s)"
        else
            log_msg "WARN" "dry-run: would run 'systemctl restart ${SYSTEMD_SERVICE}' (backoff=${CURRENT_BACKOFF}s)"
        fi
    else
        if [[ -n "$RESTART_CMD" ]]; then
            log_msg "WARN" "Executing restart-cmd: ${RESTART_CMD}"
            bash -c "$RESTART_CMD" || log_msg "ERROR" "restart-cmd failed"
        else
            log_msg "WARN" "Executing graceful restart: systemctl restart ${SYSTEMD_SERVICE}"
            systemctl restart "$SYSTEMD_SERVICE" || log_msg "ERROR" "systemctl restart ${SYSTEMD_SERVICE} failed"
        fi
    fi

    local sleep_sec="$CURRENT_BACKOFF"
    CURRENT_BACKOFF=$(( CURRENT_BACKOFF * 2 ))
    if [[ "$CURRENT_BACKOFF" -gt "$BACKOFF_MAX" ]]; then
        CURRENT_BACKOFF="$BACKOFF_MAX"
    fi
    CONSECUTIVE_FAILS=0
    if [[ "$RUN_ONCE" -eq 0 ]] && [[ "$STOP_REQUESTED" -eq 0 ]]; then
        log_msg "INFO" "Backing off ${sleep_sec}s after restart before resuming probes (next_backoff=${CURRENT_BACKOFF}s)"
        sleep "$sleep_sec"
    fi
    return 0
}

run_cycle() {
    # 0 = healthy, 1 = readiness failure, 2 = alert only.
    DIAG_REASONS=""
    local ready_rc=0
    check_ready || ready_rc=$?
    local diag_rc=0
    if [[ "$ready_rc" -eq 0 ]]; then
        check_metrics || diag_rc=2
    else
        log_msg "INFO" "Skipping /metrics scrape because /ready check returned rc=${ready_rc}"
    fi
    check_gpu_health || diag_rc=2
    if [[ "$ready_rc" -ne 0 ]]; then
        return "$ready_rc"
    fi
    return "$diag_rc"
}

main() {
    parse_args "$@"

    local req_cmd
    for req_cmd in curl awk date mktemp tr; do
        if ! command -v "$req_cmd" >/dev/null 2>&1; then
            echo "ERROR: ${req_cmd} is required by health_watchdog.sh" >&2
            exit 2
        fi
    done

    log_msg "INFO" "Starting q4_serve health_watchdog (url=${URL}, interval=${INTERVAL}s, fail_threshold=${FAIL_THRESHOLD}, skip_gpu=${SKIP_GPU}, once=${RUN_ONCE}, dry_run=${DRY_RUN})"

    if [[ "$RUN_ONCE" -eq 1 ]]; then
        local once_rc=0
        run_cycle || once_rc=$?
        if [[ "$once_rc" -eq 0 ]]; then
            log_msg "INFO" "Single check cycle PASSED."
            exit 0
        elif [[ "$once_rc" -eq 2 ]]; then
            log_msg "ERROR" "Single check cycle FAILED (diagnostic/alert-only, reasons=${DIAG_REASONS:-unknown})."
            exit 1
        else
            log_msg "ERROR" "Single check cycle FAILED (readiness failure)."
            exit 1
        fi
    fi

    local last_diag_sig=""
    while [[ "$STOP_REQUESTED" -eq 0 ]]; do
        local cycle_rc=0
        run_cycle || cycle_rc=$?
        if [[ "$cycle_rc" -eq 0 ]]; then
            last_diag_sig=""
            CONSECUTIVE_FAILS=0
            CONSECUTIVE_OK=$(( CONSECUTIVE_OK + 1 ))
            if [[ "$CONSECUTIVE_OK" -ge "$HEALTHY_RESET" ]] && [[ "$CURRENT_BACKOFF" -ne "$BACKOFF_INITIAL" ]]; then
                log_msg "INFO" "Sustained healthy (${CONSECUTIVE_OK} cycles); resetting restart backoff to ${BACKOFF_INITIAL}s"
                CURRENT_BACKOFF="$BACKOFF_INITIAL"
            fi
        elif [[ "$cycle_rc" -eq 2 ]]; then
            CONSECUTIVE_FAILS=0
            CONSECUTIVE_OK=0
            local diag_sig="${DIAG_REASONS:-unknown}"
            if [[ "$diag_sig" != "$last_diag_sig" ]]; then
                emit_alert "Watchdog diagnostics at ${URL} require attention (reasons=${diag_sig}). See probe logs. Automatic restart suppressed."
                last_diag_sig="$diag_sig"
            fi
        else
            last_diag_sig=""
            CONSECUTIVE_OK=0
            CONSECUTIVE_FAILS=$(( CONSECUTIVE_FAILS + 1 ))
            log_msg "WARN" "Health check failed (${CONSECUTIVE_FAILS}/${FAIL_THRESHOLD})"
            if [[ "$CONSECUTIVE_FAILS" -ge "$FAIL_THRESHOLD" ]]; then
                trigger_restart || true
            fi
        fi

        if [[ "$STOP_REQUESTED" -eq 0 ]]; then
            sleep "$INTERVAL"
        fi
    done

    log_msg "INFO" "Watchdog stopped cleanly."
}

main "$@"
