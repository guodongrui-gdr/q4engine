"""Exercise the loopback request history on fresh CPU-only q4_serve processes."""

from __future__ import annotations

import json
import os
import re
import socket
import struct
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import pytest

from tests.test_runtime_config import ADMIN_KEY, API_KEY, CONFIG, ROOT, dry_server, request

HISTORY = "/admin/requests"
PROMPT = "private-input-004238"
HEADER = "caller-assigned-id"
CLIENT = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    "X-Request-Id": HEADER,
}


def binary() -> str:
    path = ROOT / os.environ.get("Q4_BUILD_DIR", "build") / "q4_serve"
    if not path.is_file():
        pytest.skip("Build q4_serve to run console integration tests")
    return str(path)


def metrics(port: int, *, latest: int) -> dict[str, Any]:
    # Finishing an HTTP send and retiring the request happen on a worker thread.
    deadline = time.monotonic() + 5
    while True:
        data = request(port, HISTORY)
        if data["latest_seq"] >= latest:
            return data
        assert time.monotonic() < deadline, data
        time.sleep(0.01)


def check_private(data: object) -> None:
    encoded = json.dumps(data)
    for secret in (PROMPT, HEADER, ADMIN_KEY, API_KEY, "private-client-model"):
        assert secret not in encoded


def test_chat_usage_is_opt_in(tmp_path: Path) -> None:
    route = "/v1/chat/completions"
    with dry_server(tmp_path, "qwen4_moe") as port:
        body: dict[str, Any] = {
            "messages": [{"role": "user", "content": PROMPT}],
            "stream": True,
            "max_tokens": 12,
            "top_k": 1,
        }
        for continuous in (False, True):
            options = {"include_usage": True}
            if continuous:
                options["continuous_usage_stats"] = True
            body["stream_options"] = options
            conn = HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request("POST", route, json.dumps(body), CLIENT)
                response = conn.getresponse()
                assert response.status == 200
                lines = response.read().splitlines()
            finally:
                conn.close()
            frames = [json.loads(line[6:]) for line in lines if line.startswith(b"data: {")]
            assert b"data: [DONE]" in lines
            assert frames[-1]["choices"] == []
            usage = [frame["usage"] for frame in frames if frame.get("usage")]
            assert usage[-1]["completion_tokens"] == 12
            if continuous:
                assert usage[0]["completion_tokens"] == 1 and usage[0]["decode_ms"] == 0
                assert usage[-1]["decode_ms"] > 0
            else:
                assert len(usage) == 1 and "decode_ms" not in usage[0]
        body["stream_options"] = {"continuous_usage_stats": 1}
        request(port, route, body, key=API_KEY, status=422)


@pytest.mark.parametrize("arch", ["qwen4_moe", "muse_glimmer", "hy_v4_flash"])
def test_requests_and_cursor(tmp_path: Path, arch: str) -> None:
    with dry_server(tmp_path, arch) as port:
        initial = request(port, HISTORY)
        assert initial["model_id"] == "runtime-test"
        assert initial["run_id"] == request(port)["run_id"]
        assert initial["run_id"] == request(port, CONFIG + "/status")["run_id"]
        assert initial["active"] == initial["completed"] == []
        for key in ("", API_KEY):
            request(port, HISTORY, key=key, status=401)
        request(port, "/health", key="")
        request(port, "/v1/models", key=API_KEY)
        assert request(port, HISTORY)["latest_seq"] == 0

        response = request(
            port, "/v1/completions",
            {"prompt": PROMPT, "max_tokens": 1, "top_k": 1}, key=API_KEY,
        )
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            body = json.dumps({
                "model": "private-client-model",
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": 8, "stream": True, "top_k": 1,
            })
            conn.request("POST", "/v1/chat/completions", body, CLIENT)
            stream = conn.getresponse()
            assert stream.status == 200 and b"[DONE]" in stream.read()
        finally:
            conn.close()
        request(port, "/v1/completions", {"prompt": 123}, key=API_KEY, status=422)
        page = metrics(port, latest=3)
        check_private(page)
        assert not page["active"]
        assert page["latest_seq"] == page["next_seq"] == 3
        assert page["lost"] == 0 and not page["has_more"]
        first, second, rejected = page["completed"]
        assert first["prompt_tokens"] == response["usage"]["prompt_tokens"]
        assert first["completion_tokens"] == 1
        assert first["tpot_ms"] is None and first["decode_tok_s"] is None
        assert first["stream"] is False
        assert second["stream"] is True and second["completion_tokens"] == 8
        assert second["ttft_ms"] >= 0 and second["tpot_ms"] > 0
        assert second["decode_tok_s"] == pytest.approx(1000.0 / second["tpot_ms"])
        for row in (first, second):
            assert row["phase"] == "completed" and row["http_status"] == 200
            assert row["ended_at_ms"] >= row["started_at_ms"] > 0
            assert row["elapsed_ms"] >= row["ttft_ms"]
            assert row["prefill_tokens"] == row["prefill_recompute_tokens"]
            for key in ("tokenize_ms", "queue_wait_ms", "prefill_wait_ms", "prefill_ms"):
                assert row[key] >= 0
        assert rejected["phase"] == "rejected" and rejected["http_status"] == 422
        assert rejected["ttft_ms"] is None
        assert rejected["prompt_tokens"] is None
        assert len({row["request_id"] for row in page["completed"]}) == 3

        small = request(port, HISTORY + "?limit=1&after=1")
        assert small["completed"] == [second]
        assert small["next_seq"] == 2 and small["has_more"]
        assert request(port, HISTORY + "?after=2")["completed"] == [rejected]
        assert request(port, HISTORY + "?after=3")["completed"] == []
        assert request(port, HISTORY + "?after=0") == page
        request(port, HISTORY + "?limit=0", status=400)
        request(port, HISTORY + "?after=-1", status=400)
    with dry_server(tmp_path, arch) as port:
        restarted = request(port, HISTORY)
        assert restarted["run_id"] != initial["run_id"] and restarted["latest_seq"] == 0


def test_history_disabled(tmp_path: Path) -> None:
    with dry_server(tmp_path, "qwen4_moe", admin=False) as port:
        request(port, HISTORY, status=404)
        request(port, "/v1/completions", {"prompt": PROMPT, "max_tokens": 1}, key=API_KEY)
        request(port, HISTORY, status=404)


def test_rejected_stream_flags(tmp_path: Path) -> None:
    with dry_server(tmp_path, "qwen4_moe") as port:
        for path, stream in (
            ("/v1/completions", True), ("/v1/chat/completions", False),
            ("/v1/completions", "invalid"),
        ):
            request(port, path, {"stream": stream, "max_tokens": 2}, key=API_KEY, status=422)
        rows = metrics(port, latest=3)["completed"]
        assert [row["stream"] for row in rows] == [True, False, None]
        assert all(row["phase"] == "rejected" and row["tokenize_ms"] is None for row in rows)


def wait_for_partial_upload(port: int) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        conn = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            conn.request("GET", "/metrics", headers=CLIENT)
            response = conn.getresponse()
            assert response.status == 200
            if b"\nq4engine_requests_queued 1\n" in response.read():
                return
        finally:
            conn.close()
        time.sleep(0.01)
    pytest.fail("The engine did not receive the partial request")


def test_reset_during_upload(tmp_path: Path) -> None:
    with dry_server(tmp_path, "qwen4_moe") as port:
        with socket.create_connection(("127.0.0.1", port), timeout=3) as conn:
            conn.sendall((
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                f"Content-Length: {len(PROMPT) + 1}\r\n\r\n{PROMPT}"
            ).encode())
            wait_for_partial_upload(port)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        data = metrics(port, latest=1)
        check_private(data)
        assert not data["active"] and len(data["completed"]) == 1
        row = data["completed"][0]
        assert row["phase"] == row["finish_reason"] == "cancelled"
        assert row["http_status"] is None and row["ttft_ms"] is None


def test_elapsed_includes_upload_excludes_keep_alive(tmp_path: Path) -> None:
    with dry_server(tmp_path, "qwen4_moe") as port:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/health")
            conn.getresponse().read()
            first_socket = conn.sock
            assert first_socket is not None
            body = json.dumps({"prompt": PROMPT, "stream": True, "max_tokens": 2}).encode()
            time.sleep(0.1)
            sent_ms = time.time_ns() // 1_000_000
            conn.request(
                "POST", "/v1/completions", body[:-1],
                {**CLIENT, "Content-Length": str(len(body))},
            )
            assert conn.sock is first_socket
            wait_for_partial_upload(port)
            received_ms = time.time_ns() // 1_000_000
            time.sleep(0.08)
            conn.send(body[-1:])
            assert b"[DONE]" in conn.getresponse().read()
        finally:
            conn.close()
        row = metrics(port, latest=1)["completed"][0]
        assert sent_ms - 1 <= row["started_at_ms"] <= received_ms + 1
        assert row["elapsed_ms"] - row["ttft_ms"] >= 75


def conditional(port: int, path: str, status: int, **conditions: str) -> None:
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Authorization": f"Bearer {ADMIN_KEY}", "Content-Type": "application/json"}
    headers.update(conditions)
    try:
        body = {"temperature": 0.75} if path.endswith("reload") else {}
        conn.request("POST", path, json.dumps(body), headers)
        response = conn.getresponse()
        assert response.status == status, response.read()
    finally:
        conn.close()


def test_conditional_admin_writes(tmp_path: Path) -> None:
    with dry_server(tmp_path, "qwen4_moe") as port:
        active = request(port)
        valid = {"X-Q4-Run-Id": active["run_id"], "X-Q4-Revision": str(active["revision"])}
        for path in (CONFIG + "/reload", "/admin/cache/reset"):
            conditional(port, path, 400, **{"X-Q4-Revision": "0"})
            conditional(port, path, 400, **{**valid, "X-Q4-Revision": "no-number"})
            conditional(port, path, 409, **{**valid, "X-Q4-Run-Id": "stale"})
        assert request(port)["revision"] == active["revision"]
        conditional(port, "/admin/cache/reset", 200, **valid)
        conditional(port, CONFIG + "/reload", 200, **valid)
        conditional(port, CONFIG + "/reload", 409, **valid)
        conditional(port, "/admin/cache/reset", 409, **valid)
        assert request(port)["revision"] == active["revision"] + 1
        assert request(port)["settings"]["temperature"] == 0.75


@contextmanager
def managed_server(tmp_path: Path) -> Iterator[tuple[int, subprocess.Popen[bytes]]]:
    command = [
        binary(), "--dry-run", "--host", "127.0.0.1", "--port", "0",
        "--model-id", "trace-test", "--mtp-depth", "2", "--max-batch-size", "4",
        "--max-kv-pages", "64", "--read-timeout-ms", "100",
        "--write-timeout-ms", "5000", "--shutdown-timeout-ms", "10",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("Q4_")}
    log = tmp_path / "server.log"
    with (tmp_path / "final.json").open("w+b") as trace, log.open("wb") as output:
        fd = trace.fileno()
        env.update(
            CUDA_VISIBLE_DEVICES="", Q4_API_KEY=API_KEY, Q4_ADMIN_KEY=ADMIN_KEY,
            Q4_REQUEST_TRACE_FD=str(fd),
        )
        proc = subprocess.Popen(
            command, env=env, stdout=output, stderr=subprocess.STDOUT, pass_fds=(fd,),
        )
        try:
            deadline = time.monotonic() + 15
            while proc.poll() is None and time.monotonic() < deadline:
                match = re.search(r"listening on http://127\.0\.0\.1:(\d+)", log.read_text())
                if match:
                    yield int(match[1]), proc
                    return
                time.sleep(0.02)
            pytest.fail(log.read_text())
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def test_live_trace_and_shutdown_tail(tmp_path: Path) -> None:
    with managed_server(tmp_path) as (port, proc):
        # Stop reading after the first event so the large response stays active.
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.connect()
            assert conn.sock is not None
            conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            body = json.dumps({"prompt": PROMPT, "stream": True, "max_tokens": 500000, "top_k": 1})
            conn.request("POST", "/v1/completions", body, CLIENT)
            stream = conn.getresponse()
            assert stream.status == 200 and stream.readline().startswith(b"data:")
            live = request(port, HISTORY)
            check_private(live)
            assert live["latest_seq"] == 0 and len(live["active"]) == 1
            row = live["active"][0]
            assert row["phase"] == "decode" and row["completion_tokens"] >= 1
            assert row["seq"] is None and row["ended_at_ms"] is None
            assert row["finish_reason"] is None and row["ttft_ms"] >= 0
            assert row["verify_steps"] >= 1 and row["drafted_tokens"] >= 2
            assert 0 <= row["accept_rate"] <= 1
            proc.terminate()
            assert proc.wait(timeout=10) == 0
            stream.close()
        finally:
            conn.close()
    final = json.loads((tmp_path / "final.json").read_text())
    check_private(final)
    assert final["run_id"] == live["run_id"] and not final["active"]
    assert final["latest_seq"] == 1 and len(final["completed"]) == 1
    stopped = final["completed"][0]
    assert stopped["request_id"] == row["request_id"]
    assert stopped["phase"] == "cancelled" and stopped["http_status"] == 200
    assert stopped["ttft_ms"] == row["ttft_ms"]
    assert stopped["completion_tokens"] >= row["completion_tokens"]


def test_rejected_uploads(tmp_path: Path) -> None:
    with managed_server(tmp_path) as (port, _):
        for size, status in [(40, 408), (10**9, 413)]:
            with socket.create_connection(("127.0.0.1", port), timeout=3) as conn:
                conn.sendall((
                    "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                    f"Content-Length: {size}\r\n\r\n{PROMPT}"
                ).encode())
                assert f"HTTP/1.1 {status}".encode() in conn.recv(512)
        rows = metrics(port, latest=2)["completed"]
        check_private(rows)
        assert [(row["phase"], row["http_status"]) for row in rows] == [
            ("timeout", 408), ("rejected", 413),
        ]


@pytest.mark.parametrize("kind", ["stdout", "pipe", "filled", "no-admin", "model-dir"])
def test_reject_unsafe_trace_descriptors(tmp_path: Path, kind: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("Q4_")}
    env.update(CUDA_VISIBLE_DEVICES="", Q4_ADMIN_KEY=ADMIN_KEY)
    command = [binary(), "--dry-run", "--port", "0"]
    with (tmp_path / "trace").open("w+b") as trace:
        fd = trace.fileno()
        read_fd, write_fd = os.pipe()
        try:
            if kind == "stdout":
                fd = 1
            elif kind == "pipe":
                fd = write_fd
            elif kind == "filled":
                trace.write(b"keep")
                trace.flush()
            elif kind == "no-admin":
                env.pop("Q4_ADMIN_KEY")
            elif kind == "model-dir":
                command.extend(["--model", str(tmp_path), "--arch", "qwen4_moe"])
            env["Q4_REQUEST_TRACE_FD"] = str(fd)
            result = subprocess.run(
                command, env=env, pass_fds=(fd,), capture_output=True, timeout=10, check=False,
            )
            assert result.returncode == 2 and ADMIN_KEY.encode() not in result.stderr
            trace.seek(0)
            assert trace.read() == (b"keep" if kind == "filled" else b"")
        finally:
            os.close(read_fd)
            os.close(write_fd)
