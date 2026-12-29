"""Exercise the real admin API on private CPU-only q4_serve processes."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADMIN_KEY = "runtime-test-admin"
API_KEY = "runtime-test-client"
CONFIG = "/admin/config"


@contextmanager
def dry_server(
    tmp_path: Path, arch: str, *, admin: bool = True, persist: bool = False
) -> Iterator[int]:
    binary = ROOT / os.environ.get("Q4_BUILD_DIR", "build") / "q4_serve"
    if not binary.is_file():
        pytest.skip("Build q4_serve to run the runtime configuration integration tests")
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("Q4_")}
    env.update(CUDA_VISIBLE_DEVICES="", Q4_API_KEY=API_KEY)
    if admin:
        env["Q4_ADMIN_KEY"] = ADMIN_KEY
    if persist:
        env["Q4_RUNTIME_CONFIG"] = str(tmp_path / "settings.json")
    command = [
        str(binary),
        "--dry-run",
        "--host", "127.0.0.1",
        "--port", "0",
        "--model", str(model),
        "--model-id", "runtime-test",
        "--arch", arch,
        "--max-batch-size", "4",
        "--max-kv-pages", "64",
        "--max-prefill-chunk", "1024",
    ]
    # Read the actual port from this child's startup log. Never probe an existing server.
    log = tmp_path / "server.log"
    with log.open("wb") as output:
        proc = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 15
            while proc.poll() is None and time.monotonic() < deadline:
                startup = log.read_text(errors="replace")
                match = re.search(
                    r'(?:listening on http://127\.0\.0\.1:|"event":"server_listening".*?"port":)(\d+)',
                    startup,
                )
                if match:
                    port = int(match.group(1))
                    assert port > 0
                    yield port
                    return
                time.sleep(0.05)
            pytest.fail(f"q4_serve did not start\n{log.read_text(errors='replace')}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def request(
    port: int,
    path: str = CONFIG,
    patch: dict[str, Any] | None = None,
    *,
    key: str = ADMIN_KEY,
    status: int = 200,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        body = json.dumps(patch) if patch is not None else None
        conn.request("POST" if body is not None else "GET", path, body, headers)
        response = conn.getresponse()
        data = response.read()
        assert response.status == status, (path, response.status, data)
        result = json.loads(data)
        assert isinstance(result, dict)
        return result
    finally:
        conn.close()


def test_admin_requires_separate_key(tmp_path: Path) -> None:
    with dry_server(tmp_path, "qwen4_moe", admin=False) as port:
        request(port, status=404)
    with dry_server(tmp_path, "qwen4_moe") as port:
        for key in ("", API_KEY, "wrong"):
            request(port, key=key, status=401)
            request(port, CONFIG + "/reload", {"max_batch_size": 1}, key=key, status=401)
            request(port, "/admin/cache/reset", {}, key=key, status=401)
        assert request(port)["settings"]["max_batch_size"] == 4
        request(port, "/v1/models", key=ADMIN_KEY, status=401)
        request(port, "/v1/models", key=API_KEY)


@pytest.mark.parametrize(
    ("arch", "new_dtype", "invalid_dtype"),
    [
        ("qwen4_moe", "nvfp4", "bf16"),
        ("hy_v4_flash", "fp8", "nvfp4"),
        ("muse_glimmer", "nvfp4", "fp8"),
    ],
)
def test_runtime_reload_and_restart(
    tmp_path: Path, arch: str, new_dtype: str, invalid_dtype: str
) -> None:
    settings_file = tmp_path / "settings.json"
    with dry_server(tmp_path, arch, persist=True) as port:
        active = request(port)
        assert active["architecture"] == arch
        assert active["model_id"] == "runtime-test"
        for patch in (
            {"kv_cache_dtype": invalid_dtype},
            {"max_batch_size": 0},
            {"enable_cuda_graphs": "false"},
            {"temperature": 0.75, "unknown_setting": 1},
            {"kv_admission_watermark": 1.5},
            {"max_body_bytes": 1024},
            {"cors_origin": "https://bad.test\r\nX-Injected: 1"},
            {"scratch_bytes": 33 << 30},
            {"dflash_block_size": 1},
        ):
            request(port, CONFIG + "/validate", patch, status=400)
            request(port, CONFIG + "/reload", patch, status=400)
        if arch != "qwen4_moe":
            for qwen_only in (
                {"max_resident_states": 16},
                {"enable_lpm_admission": False},
                {"prefix_coalesce_min_tokens": 2048},
                {"enable_tree_mtp": False},
                {"enable_mixed_mtp": False},
                {"enable_tool_spec": False},
            ):
                request(port, CONFIG + "/validate", qwen_only, status=400)
        if arch != "hy_v4_flash":
            request(port, CONFIG + "/validate", {"dflash_block_size": 4}, status=400)
        assert request(port)["revision"] == active["revision"]
        assert request(port)["settings"] == active["settings"]

        online: dict[str, Any] = {
            "temperature": 0.5,
            "top_p": 0.75,
            "top_k": 16,
            "log_format": "json",
            "kv_admission_watermark": 0.625,
            "cors_origin": "https://app.example",
            "max_body_bytes": 1048576,
            "read_timeout_ms": 15000,
            "write_timeout_ms": 20000,
            "shutdown_timeout_ms": 10000,
        }
        scheduling: dict[str, Any] = {
            "max_prefill_chunk": 512,
            "max_prefill_chunk_with_decode": 256,
            "decode_steps_per_prefill_chunk": 2,
            "decode_recent_grace_steps": 3,
            "short_prefill_fast_tokens": 256,
            "short_prefill_first": False,
            "enable_mixed_batch": False,
            "prewarm_small_graphs": False,
        }
        capacity: dict[str, Any] = {
            "max_batch_size": 2,
            "max_kv_pages": 128,
            "kv_cache_dtype": new_dtype,
            "scratch_bytes": 0,
            "enable_cuda_graphs": False,
            "speculation_enabled": False,
        }
        if arch == "qwen4_moe":
            scheduling.update(
                {
                    "enable_lpm_admission": False,
                    "prefix_coalesce_min_tokens": 2048,
                    "enable_tree_mtp": False,
                    "enable_mixed_mtp": False,
                    "enable_tool_spec": False,
                }
            )
            capacity["max_resident_states"] = 16
        if arch == "hy_v4_flash":
            capacity["dflash_block_size"] = 4
        for mode, patch in (("online", online), ("drain", scheduling), ("rebuild", capacity)):
            preview = request(port, CONFIG + "/validate", patch)
            assert preview["mode"] == mode
            assert request(port)["settings"] == active["settings"]
            assert request(port)["revision"] == active["revision"]
            applied = request(port, CONFIG + "/reload", patch)
            assert applied["mode"] == mode
            assert applied["revision"] > active["revision"]
            active = request(port)
            assert active["revision"] == applied["revision"]
            assert patch.items() <= active["settings"].items()
            state = request(port, CONFIG + "/status")
            assert state["phase"] == "idle"
            assert state["revision"] == active["revision"]

        request(port, "/admin/cache/reset", {})
        completion = request(
            port,
            "/v1/completions",
            {"model": "runtime-test", "prompt": "Hello", "max_tokens": 2},
            key=API_KEY,
        )
        assert completion["choices"]
        stream = HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            stream.request(
                "POST",
                "/v1/completions",
                json.dumps({"model": "runtime-test", "prompt": "Hello", "max_tokens": 2, "stream": True}),
                {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
            )
            response = stream.getresponse()
            events = response.read()
            assert response.status == 200 and b"data: [DONE]" in events
            assert b'"error":' not in events
        finally:
            stream.close()
        saved = settings_file.read_text()
        assert ADMIN_KEY not in saved
        assert API_KEY not in saved
        request(port, CONFIG + "/reload", {"max_batch_size": -1}, status=400)
        assert settings_file.read_text() == saved

    with dry_server(tmp_path, arch, persist=True) as port:
        restored = request(port)
        assert restored["settings"] == active["settings"]


def test_failed_save_restores_runtime(tmp_path: Path) -> None:
    with dry_server(tmp_path, "qwen4_moe", persist=True) as port:
        original = request(port)
        # Force rename to fail even when the test runs as root.
        settings_file = tmp_path / "settings.json"
        settings_file.mkdir()
        request(port, CONFIG + "/reload", {"max_batch_size": 2}, status=500)
        assert request(port, CONFIG + "/status")["phase"] == "idle"
        restored = request(port)
        assert restored["settings"] == original["settings"]
        assert restored["revision"] == original["revision"]
        settings_file.rmdir()
        request(port, CONFIG + "/reload", {"max_batch_size": 2})
        assert request(port)["settings"]["max_batch_size"] == 2


def test_hy41_capacity_and_speculation(tmp_path: Path) -> None:
    with dry_server(tmp_path, "hy_v4_flash") as port:
        for patch in (
            {"max_kv_pages": 2, "max_batch_size": 32},
            {"max_batch_size": 33},
            {"max_kv_pages": 65536, "kv_cache_dtype": "bf16"},
            {"model_dir": "/tmp/unrelated"},
        ):
            request(port, CONFIG + "/validate", patch, status=400)
        assert request(port)["revision"] == 0
        settings = {"max_batch_size": 16, "max_kv_pages": 2048, "kv_cache_dtype": "bf16"}
        request(port, CONFIG + "/reload", settings)
        assert request(port, "/v1/models", key=API_KEY)["data"][0]["max_model_len"] == 524288
        for enabled in (False, True):
            result = request(port, CONFIG + "/reload", {"speculation_enabled": enabled})
            assert result["settings"]["speculation_enabled"] is enabled
        request(port, CONFIG + "/reload", {"max_kv_pages": 1024})
        assert request(port, "/v1/models", key=API_KEY)["data"][0]["max_model_len"] == 262144


@pytest.mark.parametrize("failure", ["same-key", "weights", "mismatch", "malformed"])
def test_invalid_admin_startup(tmp_path: Path, failure: str) -> None:
    binary = ROOT / os.environ.get("Q4_BUILD_DIR", "build") / "q4_serve"
    if not binary.is_file():
        pytest.skip("Build q4_serve to run the runtime configuration integration tests")
    model = tmp_path / "model"
    model.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("Q4_")}
    env.update(CUDA_VISIBLE_DEVICES="", Q4_API_KEY=API_KEY, Q4_ADMIN_KEY=ADMIN_KEY)
    settings = tmp_path / "settings.json"
    if failure == "same-key":
        env["Q4_ADMIN_KEY"] = API_KEY
    elif failure == "weights":
        settings = model / "settings.json"
    elif failure == "mismatch":
        settings.write_text(json.dumps({"model_id": "other", "architecture": "qwen4_moe", "settings": {}}))
    else:
        settings.write_text('{"settings":{}}')
    env["Q4_RUNTIME_CONFIG"] = str(settings)
    result = subprocess.run(
        [str(binary), "--dry-run", "--port", "0", "--model", str(model), "--arch", "qwen4_moe"],
        capture_output=True, text=True, timeout=10, env=env, check=False,
    )
    assert result.returncode == 2
    assert API_KEY not in result.stderr and ADMIN_KEY not in result.stderr
    assert not list(model.iterdir())
