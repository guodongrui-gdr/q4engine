"""Exercise Console benchmark jobs with a synthetic checkpoint and no GPU access."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from q4engine_console import benchmarks, process_linux
from q4engine_console.app import create_app
from q4engine_console.auth import hash_password
from q4engine_console.collector import Collector
from q4engine_console.settings import Settings

ORIGIN = "http://127.0.0.1:31005"
API = "/api/benchmarks"
JOB = {
    "model_id": "test-qwen",
    "mode": "decode",
    "batch_size": 1,
    "prompt_len": 4096,
    "decode_steps": 8,
}


@pytest.fixture
def settings(tmp_path: Path, unused_tcp_port: int, monkeypatch: pytest.MonkeyPatch) -> Settings:
    async def no_probes(self: Collector) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(Collector, "run", no_probes)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(process_linux, "_GPU_LOCK", tmp_path / "gpu.lock")
    model = tmp_path / "catalog" / "test-qwen"
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    (model / "tokenizer.json").write_text("{}")
    (model / "model.safetensors").write_text("synthetic")
    server = tmp_path / "fake-server"
    server.write_text("#!/bin/sh\nexit 1\n")
    server.chmod(0o700)
    return Settings(
        data_dir=tmp_path / "state",
        password_hash=hash_password("test-only"),
        binary=server,
        model_roots=(model.parent,),
        engine_url=f"http://127.0.0.1:{unused_tcp_port}",
        gpu_index=None,
        allow_dry_run=True,
    )


@asynccontextmanager
async def console(settings: Settings, *, login: bool = True) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=ORIGIN, headers={"Origin": ORIGIN}
        ) as client,
    ):
        if login:
            response = await client.post("/api/login", json={"password": "test-only"})
            response.raise_for_status()
        yield client


def fake_bench(tmp_path: Path, behavior: str = "complete") -> Path:
    """Run a CPU-only script in place of the engine and record only our test settings."""
    bench = tmp_path / "q4_bench"
    bench.write_text(
        f"""#!{sys.executable} -I
import json, os, sys, time
from pathlib import Path

folder = Path(__file__).resolve().parent
lock = folder / "gpu.lock"
inherited = any(p.resolve() == lock for p in Path("/proc/self/fd").iterdir())
if "--version" in sys.argv:
    ver = dict(
        inherited=inherited,
        cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
    )
    (folder / "version-called").write_text(json.dumps(ver))
    print("q4_bench 0.2.0")
    sys.exit(0)
record = dict(
    pid=os.getpid(),
    args=sys.argv[1:],
    inherited=inherited,
    cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
    secret=os.getenv("Q4_CONSOLE_PASSWORD"),
)
(folder / "launch.tmp").write_text(json.dumps(record))
(folder / "launch.tmp").replace(folder / "launch.json")

behavior = {behavior!r}
if behavior == "oversize":
    print(" " * (2**20 + 1), flush=True)
if behavior in ("wait", "oversize"):
    time.sleep(20)
if behavior == "fail":
    print("private-error-context", file=sys.stderr)
    sys.exit(1)

depth = int(sys.argv[sys.argv.index("--mtp-depth") + 1])
kv_dtype = sys.argv[sys.argv.index("--kv-cache-dtype") + 1]
report = dict(
    mode="decode",
    dry_run=False,
    kv_cache_dtype=kv_dtype,
    mtp_depth=depth,
    prompt_len=4096,
    decode_steps=8,
    model=str(folder),
)
if "--dflash-model" in sys.argv:
    report["dflash_model"] = sys.argv[sys.argv.index("--dflash-model") + 1]
    report["dflash_block_size"] = int(sys.argv[sys.argv.index("--dflash-block-size") + 1])
fingerprint = "b" * 16 if behavior == "mismatch" and depth else "a" * 16
row = dict(batch_size=1, simulated=False, decode_steps=8, total_decode_tokens=8,
           tokens_per_sec=800, decode_tok_s=1234, per_req_tok_s=800, wall_ms=10,
           mtp_drafted=0, mtp_accepted=0, output_ids_fnv1a64=[fingerprint])
for metric in ("ttft", "tpot"):
    for suffix in ("", "_p50", "_p95", "_p99"):
        row[metric + suffix + "_ms"] = 1
report["decode_sweep"] = [row]
print(json.dumps(report))
"""
    )
    bench.chmod(0o700)
    return bench


@pytest.fixture
def enabled(settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    settings.bench_bin = fake_bench(tmp_path)
    monkeypatch.setenv("Q4_CONSOLE_PASSWORD", "never-forward-this")
    monkeypatch.setattr(benchmarks, "_visible_gpu", lambda gpu_index=0: True)
    monkeypatch.setattr(benchmarks, "_RETRY_SECONDS", 0.02)
    monkeypatch.setattr(benchmarks, "_SAMPLE_SECONDS", 0.01)

    def query(flag: str, gpu_index: int = 0) -> str:
        with pytest.raises(BlockingIOError), process_linux.exclusive_lock(tmp_path / "gpu.lock"):
            pytest.fail("GPU checked without holding the test lock")
        return {
            "--query-compute-apps=pid": "",
            "--query-gpu=memory.used,utilization.gpu": "10, 0",
            "--query-gpu=name,driver_version": "Test GPU, 123",
            "--query-gpu=memory.used": "100",
        }[flag]

    monkeypatch.setattr(process_linux, "_gpu_query", query)
    return settings


async def start(client: httpx.AsyncClient) -> str:
    response = await client.post(f"{API}/start", json=JOB)
    response.raise_for_status()
    return response.json()["id"]


async def launched_pid(tmp_path: Path) -> int:
    record = tmp_path / "launch.json"
    for _ in range(250):
        if record.is_file():
            return int(json.loads(record.read_text())["pid"])
        await asyncio.sleep(0.02)
    pytest.fail("Synthetic job did not start")


async def finished(client: httpx.AsyncClient, job_id: str) -> dict[str, Any]:
    for _ in range(250):
        state = await client.get(API)
        state.raise_for_status()
        catalog = state.json()
        if catalog["active"] is None:
            for item in catalog["history"]:
                if item["id"] == job_id:
                    return item
        await asyncio.sleep(0.02)
    pytest.fail(f"Benchmark did not finish: {state.text}")


def test_benchmark_requires_managed_catalog_and_executable(
    settings: Settings, tmp_path: Path
) -> None:
    bench = fake_bench(tmp_path)
    for options in (
        replace(settings, bench_bin=bench, binary=None),
        replace(settings, bench_bin=bench, model_roots=()),
        replace(settings, bench_bin=tmp_path / "missing"),
    ):
        with pytest.raises(ValueError, match="--bench-bin"):
            options.validate()


async def test_requires_login_same_origin_and_explicit_enable(settings: Settings) -> None:
    async with console(settings, login=False) as client:
        assert (await client.get(API)).status_code == 401
        assert (await client.get(f"{API}/{'0' * 32}/export?format=json")).status_code == 401
        assert (await client.post(f"{API}/start", json=JOB)).status_code == 401
        assert (await client.post(f"{API}/cancel", json={"id": "0" * 32})).status_code == 401
        login = await client.post("/api/login", json={"password": "test-only"})
        login.raise_for_status()
        response = await client.post(f"{API}/start", json=JOB, headers={"Origin": "null"})
        assert response.status_code == 403
        state = (await client.get(API)).json()
        assert not state["enabled"] and state["blocked"] == "disabled"
        assert (await client.post(f"{API}/start", json=JOB)).status_code == 409


async def test_accepts_only_catalog_models_and_known_parameters(
    enabled: Settings, tmp_path: Path
) -> None:
    async with console(enabled) as client:
        state = (await client.get(API)).json()
        assert state["enabled"] and not state["blocked"]
        assert [model["id"] for model in state["models"]] == [JOB["model_id"]]
        for change in (
            {"model_id": "dry-run-qwen4"},
            {"model_id": "/tmp/not-in-catalog"},
            {"flags": ["--model", "other"]},
            {"binary": "/bin/false"},
            {"mode": "invalid"},
            {"batch_size": True},
            {"batch_size": 0},
            {"prompt_len": -1},
            {"decode_steps": 0},
            {"draft_id": "not-a-draft"},
        ):
            result = await client.post(f"{API}/start", json={**JOB, **change})
            assert result.status_code == 422, (change, result.text)
        assert (await client.get(API)).json()["active"] is None
        assert not (tmp_path / "launch.json").exists()


async def test_completion_survives_restart_and_exports(enabled: Settings, tmp_path: Path) -> None:
    async with console(enabled) as client:
        job_id = await start(client)
        job = await finished(client, job_id)
        assert job["status"] == "completed" and job["error"] is None
        assert job["ended_at_ms"] >= job["started_at_ms"]
        assert job["metrics"]["decode_tps"] == 1234
        assert job["gpu"] == "Test GPU" and job["driver"] == "123"
        assert "0.2.0" in job["version"]
        version_probe = json.loads((tmp_path / "version-called").read_text())
        assert version_probe == {"inherited": False, "cuda_visible_devices": ""}
        launch = json.loads((tmp_path / "launch.json").read_text())
        assert launch["secret"] is None
        assert launch["inherited"]
        assert launch["cuda_visible_devices"] == "0"
        assert str(enabled.model_roots[0] / "test-qwen") in launch["args"]
        assert "--json" in launch["args"]
        ops = (await client.get("/api/operations", params={"kind": "benchmark"})).json()
        assert ops["total"] == 1
        assert ops["items"][0]["mode"] == "decode"
        assert ops["items"][0]["result"] == "applied"
        assert ops["items"][0]["model_id"] == JOB["model_id"]
    enabled.bench_bin = None
    async with console(enabled) as client:
        assert (await client.get(API)).json()["history"] == [job]
        for fmt in ("json", "csv", "md"):
            export = await client.get(f"{API}/{job_id}/export?format={fmt}")
            export.raise_for_status()
            assert "attachment" in export.headers["content-disposition"]
            assert "1234" in export.text and str(tmp_path) not in export.text
        assert (await client.get(f"{API}/{job_id}/export?format=html")).status_code == 422


async def test_existing_listener_blocks_start(
    enabled: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(process_linux, "port_free", lambda host, port: False)
    async with console(enabled) as client:
        assert (await client.get(API)).json()["blocked"] == "engine_running"
        assert (await client.post(f"{API}/start", json=JOB)).status_code == 409
        assert not (tmp_path / "launch.json").exists()


@pytest.mark.parametrize("blocked_by", ["lock", "process", "utilization", "hidden"])
async def test_busy_or_hidden_gpu_never_launches(
    enabled: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blocked_by: str
) -> None:
    original = process_linux._gpu_query

    def query(flag: str, gpu_index: int = 0) -> str:
        assert blocked_by != "lock", "Queried the GPU before acquiring the lease"
        value = original(flag, gpu_index=gpu_index)
        if blocked_by == "process" and flag == "--query-compute-apps=pid":
            return "42"
        if blocked_by == "utilization" and flag == "--query-gpu=memory.used,utilization.gpu":
            return "40, 100"
        return value

    monkeypatch.setattr(process_linux, "_gpu_query", query)
    monkeypatch.setattr(benchmarks, "_visible_gpu", lambda gpu_index=0: blocked_by != "hidden")
    async with console(enabled) as client:
        if blocked_by == "lock":
            with process_linux.exclusive_lock(tmp_path / "gpu.lock"):
                job = await finished(client, await start(client))
        else:
            job = await finished(client, await start(client))
        assert job["status"] == "failed"
        assert job["error"] == ("gpu_unavailable" if blocked_by == "hidden" else "gpu_busy")
        assert not (tmp_path / "launch.json").exists()
        # Version probe runs without GPU access or lock.
        version_probe = json.loads((tmp_path / "version-called").read_text())
        assert version_probe == {"inherited": False, "cuda_visible_devices": ""}
        ops = (await client.get("/api/operations", params={"kind": "benchmark"})).json()
        assert ops["total"] == 1 and ops["items"][0]["result"] == "failed"


async def test_gpu_rechecked_after_version_probe(
    enabled: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = process_linux._gpu_query

    def query(flag: str, gpu_index: int = 0) -> str:
        value = original(flag, gpu_index=gpu_index)
        if flag == "--query-compute-apps=pid" and (tmp_path / "version-called").exists():
            return "123"
        return value

    monkeypatch.setattr(process_linux, "_gpu_query", query)
    async with console(enabled) as client:
        job = await finished(client, await start(client))
        assert (tmp_path / "version-called").exists()
        assert job["status"] == "failed" and job["error"] == "gpu_busy"
        assert not (tmp_path / "launch.json").exists()


async def test_version_and_measurement_use_same_executable(
    enabled: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = process_linux._gpu_query
    binary = enabled.bench_bin
    assert binary is not None and enabled.binary is not None
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    replacement = tmp_path / "replacement"
    replacement.symlink_to(enabled.binary)

    def query(flag: str, gpu_index: int = 0) -> str:
        value = original(flag, gpu_index=gpu_index)
        if (tmp_path / "version-called").exists() and replacement.is_symlink():
            replacement.replace(binary)
        return value

    monkeypatch.setattr(process_linux, "_gpu_query", query)
    async with console(enabled) as client:
        job = await finished(client, await start(client))
        assert binary.is_symlink()
        assert job["status"] == "completed" and job["binary_sha256"] == digest


async def test_cancel_stops_only_matching_job_and_releases_locks(
    enabled: Settings, tmp_path: Path
) -> None:
    enabled.bench_bin = fake_bench(tmp_path, "wait")
    async with console(enabled) as client:
        job_id = await start(client)
        pid = await launched_pid(tmp_path)
        with pytest.raises(BlockingIOError), process_linux.exclusive_lock(tmp_path / "gpu.lock"):
            pytest.fail("GPU lease released while the job was running")
        assert (await client.post(f"{API}/start", json=JOB)).status_code == 409
        conflicting = await client.post(
            "/api/models/action", json={"action": "start", "model_id": "dry-run-qwen4"}
        )
        assert conflicting.status_code == 409
        stale = await client.post(f"{API}/cancel", json={"id": "0" * 32})
        assert stale.status_code == 409
        assert (await client.get(API)).json()["active"]["id"] == job_id
        cancel = await client.post(f"{API}/cancel", json={"id": job_id})
        cancel.raise_for_status()
        assert cancel.json()["stage"] == "cancelling"
        job = await finished(client, job_id)
        assert job["status"] == "cancelled"
        ops = (await client.get("/api/operations", params={"kind": "benchmark"})).json()
        assert ops["total"] == 1 and ops["items"][0]["result"] == "failed"
        assert not Path(f"/proc/{pid}").exists()
        with process_linux.exclusive_lock(tmp_path / "gpu.lock"):
            assert (await client.get(API)).json()["active"] is None


async def test_shutdown_reaps_job_and_records_cancellation(
    enabled: Settings, tmp_path: Path
) -> None:
    enabled.bench_bin = fake_bench(tmp_path, "wait")
    async with console(enabled) as client:
        job_id = await start(client)
        pid = await launched_pid(tmp_path)
    with process_linux.exclusive_lock(tmp_path / "gpu.lock"):
        assert not Path(f"/proc/{pid}").exists()
    async with console(enabled) as client:
        job = await finished(client, job_id)
        assert job["status"] == "cancelled" and not job["metrics"]


@pytest.mark.parametrize("behavior,error", [("wait", "timed_out"), ("oversize", "invalid_report")])
async def test_execution_limits_reap_child(
    enabled: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, behavior: str, error: str
) -> None:
    if behavior == "wait":
        monkeypatch.setattr(benchmarks, "_TIMEOUT", 0.2)
    enabled.bench_bin = fake_bench(tmp_path, behavior)
    async with console(enabled) as client:
        job_id = await start(client)
        pid = await launched_pid(tmp_path)
        job = await finished(client, job_id)
        assert job["status"] == "failed" and job["error"] == error
        assert not job["metrics"]
        with process_linux.exclusive_lock(tmp_path / "gpu.lock"):
            assert not Path(f"/proc/{pid}").exists()


async def test_binary_removed_after_startup_reports_launch_failure(
    enabled: Settings, tmp_path: Path
) -> None:
    async with console(enabled) as client:
        assert enabled.bench_bin is not None
        enabled.bench_bin.unlink()
        job = await finished(client, await start(client))
        assert job["status"] == "failed" and job["error"] == "launch_failed"
        assert not (tmp_path / "version-called").exists()
        assert str(tmp_path) not in json.dumps(job)


async def test_failed_job_does_not_record_raw_output(enabled: Settings, tmp_path: Path) -> None:
    enabled.bench_bin = fake_bench(tmp_path, "fail")
    async with console(enabled) as client:
        job = await finished(client, await start(client))
        assert job["status"] == "failed" and job["error"]
        assert "private-error-context" not in json.dumps(job)
        assert str(tmp_path) not in json.dumps(job)


@pytest.mark.parametrize("behavior", ["complete", "mismatch"])
async def test_speculation_requires_exact_baseline_match(
    enabled: Settings, tmp_path: Path, behavior: str
) -> None:
    enabled.bench_bin = fake_bench(tmp_path, behavior)
    async with console(enabled) as client:
        response = await client.post(f"{API}/start", json={**JOB, "mode": "mtp"})
        response.raise_for_status()
        job = await finished(client, response.json()["id"])
        if behavior == "mismatch":
            assert job["status"] == "failed" and job["error"] == "output_mismatch"
            assert not job["metrics"]
        else:
            assert job["status"] == "completed"
            assert job["metrics"]["baseline_tps"] == 1234
            assert job["metrics"]["speedup"] == 1
        assert "aaaaaaaaaaaaaaaa" not in json.dumps(job)
        assert "bbbbbbbbbbbbbbbb" not in json.dumps(job)


async def test_start_holds_lock_and_benchmarking_phase_without_gap(
    enabled: Settings, tmp_path: Path
) -> None:
    enabled.bench_bin = fake_bench(tmp_path, "wait")
    async with console(enabled) as client:
        started = await client.post(f"{API}/start", json=JOB)
        started.raise_for_status()
        job_id = started.json()["id"]
        assert started.json()["stage"] == "version"
        # Immediately after start() returns, management lock and benchmarking phase are active.
        snap = (await client.get("/api/snapshot")).json()
        assert snap["phase"] == "benchmarking" and snap["ready"] is False
        assert (
            await client.post(
                "/api/models/action", json={"action": "start", "model_id": "dry-run-qwen4"}
            )
        ).status_code == 409
        await launched_pid(tmp_path)
        active = (await client.get(API)).json()["active"]
        assert active["stage"] == "running"
        (await client.post(f"{API}/cancel", json={"id": job_id})).raise_for_status()
        await finished(client, job_id)


async def test_custom_gpu_index_and_speculative_parameters(
    enabled: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enabled.gpu_index = 2
    seen_indices: list[int] = []
    original = process_linux._gpu_query

    def query(flag: str, gpu_index: int = 0) -> str:
        seen_indices.append(gpu_index)
        return original(flag, gpu_index=gpu_index)

    monkeypatch.setattr(process_linux, "_gpu_query", query)
    monkeypatch.setattr(benchmarks, "_visible_gpu", lambda gpu_index=0: gpu_index == 2)
    async with console(enabled) as client:
        # Unsupported KV cache dtype or MTP depth on decode is rejected.
        assert (
            await client.post(f"{API}/start", json={**JOB, "kv_cache_dtype": "bf16"})
        ).status_code == 422
        assert (
            await client.post(f"{API}/start", json={**JOB, "mode": "decode", "mtp_depth": 2})
        ).status_code == 422
        # Custom MTP depth succeeds and is persisted.
        response = await client.post(
            f"{API}/start", json={**JOB, "mode": "mtp", "mtp_depth": 4}
        )
        response.raise_for_status()
        job = await finished(client, response.json()["id"])
        assert job["status"] == "completed"
        assert job["mtp_depth"] == 4
        assert job["dflash_block_size"] is None
        assert seen_indices and set(seen_indices) == {2}
        launch = json.loads((tmp_path / "launch.json").read_text())
        assert launch["cuda_visible_devices"] == "2"
        assert launch["args"][launch["args"].index("--mtp-depth") + 1] == "4"


async def test_stage_progression_for_decode_and_speculative(
    enabled: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    stages: list[str] = []
    original_update = benchmarks._Job.update

    def track(self: benchmarks._Job, **fields: object) -> None:
        if "stage" in fields:
            stages.append(str(fields["stage"]))
        original_update(self, **fields)

    monkeypatch.setattr(benchmarks._Job, "update", track)
    async with console(enabled) as client:
        job = await finished(client, await start(client))
        assert job["status"] == "completed"
        assert stages == ["version", "waiting_gpu", "running"]

        stages.clear()
        response = await client.post(f"{API}/start", json={**JOB, "mode": "mtp"})
        response.raise_for_status()
        spec = await finished(client, response.json()["id"])
        assert spec["status"] == "completed"
        assert stages == [
            "version",
            "waiting_gpu",
            "baseline",
            "waiting_gpu",
            "speculative",
            "verifying",
        ]
