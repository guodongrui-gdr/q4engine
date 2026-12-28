"""Run the watchdog against in-process Bash stand-ins, with no HTTP or GPU access."""

import subprocess
from pathlib import Path

import pytest

WATCHDOG = Path(__file__).resolve().parents[1] / "scripts" / "health_watchdog.sh"
PROBE = r'''
cycles=0
sleep() {
    cycles=$((cycles + 1))
    if (( cycles >= 3 )); then STOP_REQUESTED=1; fi
}
curl() {
    printf '%s\n' "$*" >> trace
    local url="${!#}" out="" header=""
    while (( $# )); do
        case "$1" in
            -o) out=$2; shift ;;
            --header) [[ $2 == @- ]] || return 90; read -r header; shift ;;
        esac
        shift
    done
    case "$url" in
        http://mock.invalid/ready)
            [[ -z "$header" ]] || return 91
            if [[ "${CURL_RC:-0}" != 0 ]]; then return "$CURL_RC"; fi
            printf '%s' "$READY_BODY" > "$out"
            printf '%s' "$READY_CODE"
            ;;
        http://mock.invalid/metrics)
            [[ "$header" == "$EXPECTED_HEADER" ]] || return 92
            printf '%s' "$METRICS" > "$out"
            printf '%s' "$METRICS_CODE"
            ;;
        *) return 93 ;;
    esac
}
source "$WATCHDOG" --url http://mock.invalid --skip-gpu --dry-run --service mock.service "$@"
'''


def probe(tmp_path, *args, **overrides):
    env = {
        "PATH": "/usr/bin:/bin",
        "WATCHDOG": str(WATCHDOG),
        "READY_BODY": '{"ready":true}',
        "READY_CODE": "200",
        "METRICS": "q4engine_requests_active 1",
        "METRICS_CODE": "200",
        "EXPECTED_HEADER": "",
        **overrides,
    }
    return subprocess.run(
        ["bash", "-c", PROBE, "watchdog-test", *args],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10,
    )


@pytest.mark.parametrize("authenticated", [False, True])
def test_metrics_auth_is_optional_and_not_in_argv(tmp_path, authenticated):
    options = {}
    key = "dummy-bearer-key"
    if authenticated:
        path = tmp_path / "token"
        path.write_text(key + "\n")
        options.update(
            Q4_WATCHDOG_API_KEY_FILE=str(path), EXPECTED_HEADER="Authorization: Bearer " + key
        )
    result = probe(tmp_path, "--once", **options)
    assert result.returncode == 0, result.stderr
    assert key not in result.stderr + result.stdout + (tmp_path / "trace").read_text()


@pytest.mark.parametrize("token", [None, "", "secret\nextra: unexpected"])
def test_bad_token_file_does_not_request_metrics_or_restart(tmp_path, token):
    if token is not None:
        (tmp_path / "token").write_text(token)
    result = probe(tmp_path, "--api-key-file", "token")
    assert result.returncode == 0, result.stderr
    assert "token file" in result.stderr
    assert "secret" not in result.stderr
    assert "/metrics" not in (tmp_path / "trace").read_text()
    assert "systemctl restart" not in result.stderr


@pytest.mark.parametrize("suffix", ["\r\n", "\r"])
def test_crlf_token_file_accepted(tmp_path, suffix):
    key = "dummy-crlf-key"
    token_file = tmp_path / "token"
    token_file.write_bytes((key + suffix).encode("ascii"))
    result = probe(
        tmp_path,
        "--once",
        Q4_WATCHDOG_API_KEY_FILE=str(token_file),
        EXPECTED_HEADER="Authorization: Bearer " + key,
    )
    assert result.returncode == 0, result.stderr
    assert key not in result.stderr + result.stdout + (tmp_path / "trace").read_text()


@pytest.mark.parametrize("flag", ["--max-kv-util", "--max-state-util"])
@pytest.mark.parametrize("value", ["-0.1", "1.01", "2", "abc", "nan", "inf"])
def test_invalid_float_util_thresholds_rejected(tmp_path, flag, value):
    result = probe(tmp_path, "--once", flag, value)
    assert result.returncode == 2
    assert f"Invalid {flag}" in result.stderr


@pytest.mark.parametrize("env_key,flag", [
    ("Q4_WATCHDOG_MAX_KV_UTIL", "--max-kv-util"),
    ("Q4_WATCHDOG_MAX_STATE_UTIL", "--max-state-util"),
])
def test_invalid_env_float_util_thresholds_and_empty_cli(tmp_path, env_key, flag):
    res_env = probe(tmp_path, "--once", **{env_key: "not-a-float"})
    assert res_env.returncode == 2
    assert f"Invalid {flag}" in res_env.stderr

    res_empty = probe(tmp_path, "--once", flag, "")
    assert res_empty.returncode != 0
    assert f"missing value for {flag}" in res_empty.stderr


@pytest.mark.parametrize("flag", [
    "--interval",
    "--timeout",
    "--fail-threshold",
    "--healthy-reset",
    "--backoff-initial",
    "--restart-window",
])
def test_zero_integer_options_rejected(tmp_path, flag):
    result = probe(tmp_path, "--once", flag, "0")
    assert result.returncode == 2
    assert f"Invalid {flag}" in result.stderr


def test_backoff_range_rejected(tmp_path):
    result = probe(tmp_path, "--once", "--backoff-initial", "10", "--backoff-max", "5")
    assert result.returncode == 2
    assert "Invalid backoff range" in result.stderr


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:30099",
    "http://[::1]:31004/subpath",
])
@pytest.mark.parametrize("action_args", [
    ("--service", "q4-serve.service"),
    ("--restart-cmd", "echo restart"),
])
def test_any_configured_port_restart_allowed(tmp_path, url, action_args):
    script = (
        f'curl() {{ printf \'{{"ready":true}}\' > "$4"; printf "200"; }}\n'
        f'source "{WATCHDOG}" --url {url} {action_args[0]} "{action_args[1]}" '
        f'--skip-gpu --dry-run --once\n'
    )
    res = subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert "Refusing to configure automatic restarts" not in res.stderr
    assert "Unknown argument" not in res.stderr


def test_ready_failure_skips_metrics_scrape(tmp_path):
    for options in (
        {"READY_CODE": "503", "READY_BODY": '{"ready":false}'},
        {"READY_CODE": "404", "READY_BODY": "not found"},
        {"CURL_RC": "7"},
    ):
        trace_file = tmp_path / "trace"
        if trace_file.exists():
            trace_file.unlink()
        result = probe(tmp_path, "--once", **options)
        assert result.returncode == 1
        assert "Skipping /metrics scrape" in result.stderr
        assert "/metrics" not in trace_file.read_text()


def test_diag_reason_signature_dedup_emits_on_change(tmp_path):
    # Cycle 1: kv_util_high -> alert
    # Cycle 2: kv_util_high -> suppressed (same signature)
    # Cycle 3: state_util_high -> alert (different signature must NOT be swallowed)
    script = r'''
cycles=0
sleep() {
    cycles=$((cycles + 1))
    if (( cycles >= 3 )); then STOP_REQUESTED=1; fi
}
curl() {
    local url="${!#}" out=""
    while (( $# )); do
        case "$1" in
            -o) out=$2; shift ;;
        esac
        shift
    done
    case "$url" in
        http://mock.invalid/ready)
            printf '{"ready":true}' > "$out"
            printf '200'
            ;;
        http://mock.invalid/metrics)
            if (( cycles < 2 )); then
                printf 'q4engine_kv_pages_used 100\nq4engine_kv_pages_total 100\n' > "$out"
            else
                printf 'q4engine_resident_states_used 10\nq4engine_resident_states_total 10\n' > "$out"
            fi
            printf '200'
            ;;
        *) return 93 ;;
    esac
}
source "$WATCHDOG" --url http://mock.invalid --skip-gpu --dry-run --service mock.service
'''
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "WATCHDOG": str(WATCHDOG)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("Automatic restart suppressed") == 2
    assert "reasons=kv_util_high" in result.stderr
    assert "reasons=state_util_high" in result.stderr


@pytest.mark.parametrize("options,diagnostic", [
    ({"METRICS_CODE": "401"}, "authentication failed"),
    ({"METRICS_CODE": "403"}, "authentication failed"),
    ({"METRICS_CODE": "503"}, "scrape failed"),
    ({"METRICS": "<html>upstream proxy</html>"}, "scrape failed"),
    ({"READY_CODE": "404"}, "probe configuration"),
    ({"CURL_RC": "60"}, "curl failed"),
    ({"READY_BODY": "<html>upstream proxy</html>"}, "Unexpected /ready"),
    ({"READY_CODE": "503", "READY_BODY": '{"shutting_down": true}'}, "shutdown"),
    ({"READY_CODE": "503", "READY_BODY": "server overloaded: max concurrent connections reached"},
     "connection pressure"),
    ({"METRICS": "q4engine_kv_pages_used 100\nq4engine_kv_pages_total 100"}, "KV utilization"),
    ({"METRICS": "q4engine_resident_states_used 10\nq4engine_resident_states_total 10"},
     "Resident state utilization"),
    ({"METRICS": "q4engine_scheduler_waiting_requests 129"}, "Queued requests"),
    ({"METRICS": "q4engine_kv_tier_l4_circuit_open 1"}, "circuit breaker is OPEN"),
])
def test_monitor_and_capacity_failures_only_alert(tmp_path, options, diagnostic):
    result = probe(tmp_path, **options)
    assert result.returncode == 0, result.stderr
    assert diagnostic in result.stderr
    assert result.stderr.count("Automatic restart suppressed") == 1
    assert "systemctl restart" not in result.stderr
    assert probe(tmp_path, "--once", **options).returncode == 1


def test_kv_pressure_excludes_reclaimable_pages(tmp_path):
    result = probe(tmp_path, "--once", METRICS=(
        "q4engine_kv_pages_used 100\nq4engine_kv_pages_total 100\n"
        "q4engine_kv_pages_reclaimable_idle 98\n"
    ))
    assert result.returncode == 0, result.stderr
    assert "pressure=0.0200" in result.stderr


@pytest.mark.parametrize("options", [
    {"READY_CODE": "503", "READY_BODY": '{"ready":false}'},
    {"CURL_RC": "7"},
    {"CURL_RC": "28"},
])
def test_consecutive_service_failures_still_trigger_restart(tmp_path, options):
    result = probe(tmp_path, **options)
    assert result.returncode == 0, result.stderr
    assert "Health check failed (3/3)" in result.stderr
    assert result.stderr.count("dry-run: would run 'systemctl restart mock.service'") == 1
