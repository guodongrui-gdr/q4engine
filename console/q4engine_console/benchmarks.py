"""Run bounded local benchmarks using an operator-selected binary and known checkpoints."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import sqlite3
import stat
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from . import bench_adapter, bench_store
from . import process_linux as linux
from .control import Control
from .metrics import Record, now_ms
from .process import ProcessManager
from .process_models import Model, ProcessError
from .settings import Settings

_RETRY_SECONDS = 1.0
_SAMPLE_SECONDS = 0.5
_STORE_ERRORS = (OSError, sqlite3.Error, ValueError, RecursionError)
_PROBE_ERRORS = (OSError, ValueError, subprocess.SubprocessError)
_TIMEOUT = 3600
_SPECULATIVE = ("mtp", "dflash", "dfly2")


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model_id: str = Field(min_length=1, max_length=128)
    mode: Literal["decode", "cold", "mtp", "dflash", "dfly2"]
    batch_size: int = Field(ge=1, le=64)
    prompt_len: int = Field(ge=1, le=1048576)
    decode_steps: int = Field(ge=2, le=512)
    draft_id: str | None = Field(default=None, min_length=1, max_length=128)
    kv_cache_dtype: Literal["bf16", "fp8", "nvfp4"] | None = None
    mtp_depth: int | None = Field(default=None, ge=1, le=5)
    dflash_block_size: int | None = Field(default=None, ge=2, le=16)


class Cancellation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern="^[0-9a-f]{32}$")


class _Failure(Exception):
    """Only fixed failure codes may be stored or exposed to the browser."""


@dataclass
class _Job:
    scenario: Scenario
    data: Record
    cancel: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def update(self, **fields: object) -> None:
        with self.lock:
            self.data.update(fields)

    def read(self) -> Record:
        with self.lock:
            data = self.data.copy()
        if self.cancel.is_set() and data["ended_at_ms"] is None:
            data["status"] = "cancelling"
            data["stage"] = "cancelling"
        return data

    def check(self, delay: float = 0) -> None:
        if self.cancel.wait(delay):
            raise _Failure("cancelled")


def _visible_gpu(gpu_index: int = 0) -> bool:
    return os.environ.get("CUDA_VISIBLE_DEVICES", str(gpu_index)) == str(gpu_index)


def _idle(job: _Job, gpu_index: int = 0) -> bool:
    # Never accept an idle resident context for benchmarks. Check process ownership
    # and utilization again immediately before every launch, including the baseline.
    for sample in range(3):
        if sample:
            job.check(_SAMPLE_SECONDS)
        memory, utilization = map(
            int,
            linux._gpu_query(
                "--query-gpu=memory.used,utilization.gpu", gpu_index=gpu_index
            ).split(","),
        )
        if (
            not 0 <= memory <= 1300
            or utilization
            or linux._gpu_query("--query-compute-apps=pid", gpu_index=gpu_index)
        ):
            return False
    return True


@contextmanager
def _lease(job: _Job, gpu_index: int = 0) -> Iterator[int]:
    if not _visible_gpu(gpu_index):
        raise _Failure("gpu_unavailable")
    for attempt in range(6):
        job.check(_RETRY_SECONDS if attempt else 0)
        with ExitStack() as stack:
            try:
                fd = stack.enter_context(linux.exclusive_lock(linux._GPU_LOCK))
            except BlockingIOError:
                continue
            try:
                if not _idle(job, gpu_index):
                    continue
            except _PROBE_ERRORS as exc:
                raise _Failure("gpu_unavailable") from exc
            yield fd
            return
    raise _Failure("gpu_busy")


def _output(
    child: subprocess.Popen[bytes], job: _Job, version: bool, gpu_index: int = 0
) -> tuple[bytes, int]:
    """Drain stdout with a fixed upper bound, checking cancellation while the child is quiet."""
    assert child.stdout
    stream = child.stdout
    data = bytearray()
    peak = 0
    until = time.monotonic() + (10 if version else _TIMEOUT)
    next_probe = time.monotonic() + 0.5
    os.set_blocking(stream.fileno(), False)
    while True:
        job.check()
        now = time.monotonic()
        if now > until:
            raise _Failure("timed_out")
        part = stream.read(65536)
        if part:
            data.extend(part)
            if len(data) > (4096 if version else 2**20):
                raise _Failure("invalid_report")
            continue
        if part == b"" and child.poll() is not None:
            break
        if not version and now >= next_probe:
            try:
                peak = max(
                    peak,
                    int(linux._gpu_query("--query-gpu=memory.used", gpu_index=gpu_index)) * 2**20,
                )
            except _PROBE_ERRORS:
                # Missing optional telemetry must not invalidate a timed trial.
                pass
            next_probe = now + 1
        job.check(0.05)
    if child.returncode != 0:
        raise _Failure("benchmark_failed")
    return bytes(data), peak


def _reap(child: subprocess.Popen[bytes]) -> None:
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def _invoke_version(job: _Job, argv: list[str], cwd: str, binary_fd: int) -> bytes:
    """Read the binary version without touching the GPU or taking the GPU lock."""
    env = {
        name: os.environ[name]
        for name in ("PATH", "LD_LIBRARY_PATH", "CUDA_MODULE_LOADING")
        if name in os.environ
    }
    env.update(
        HOME=cwd,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    job.update(stage="version")
    job.check()
    with subprocess.Popen(
        argv,
        executable=f"/proc/self/fd/{binary_fd}",
        pass_fds=(binary_fd,),
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    ) as child:
        try:
            raw, _ = _output(child, job, True)
            return raw
        finally:
            _reap(child)


def _invoke(
    job: _Job,
    argv: list[str],
    cwd: str,
    binary_fd: int,
    process: ProcessManager,
    mode: str,
    *,
    stage: str = "running",
    gpu_index: int = 0,
) -> tuple[bytes, int]:
    env = {
        name: os.environ[name]
        for name in ("PATH", "LD_LIBRARY_PATH", "CUDA_MODULE_LOADING")
        if name in os.environ
    }
    env.update(
        HOME=cwd,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES=str(gpu_index),
    )
    if mode != "dfly2":
        env["Q4_HY41_DISABLE_DFLY2"] = "1"
    job.update(stage="waiting_gpu")
    with _lease(job, gpu_index) as lock_fd:
        if not linux.port_free(process._bind_host, process._port):
            raise _Failure("engine_running")
        job.check()
        if job.read().get("gpu") is None:
            try:
                gpu, driver = linux._gpu_query(
                    "--query-gpu=name,driver_version", gpu_index=gpu_index
                ).rsplit(",", 1)
                if re.fullmatch(r"[\w .()+-]{1,160}", gpu) and re.fullmatch(
                    r"[\d.]+", driver.strip()
                ):
                    job.update(gpu=gpu.strip(), driver=driver.strip())
            except _PROBE_ERRORS:
                pass
        # The inherited descriptor keeps the GPU locked if Console exits unexpectedly.
        with subprocess.Popen(
            argv,
            executable=f"/proc/self/fd/{binary_fd}",
            pass_fds=(binary_fd, lock_fd),
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        ) as child:
            try:
                job.update(status="running", stage=stage)
                return _output(child, job, False, gpu_index=gpu_index)
            finally:
                _reap(child)


def _catalog(process: ProcessManager) -> tuple[dict[str, Model], dict[str, Model]]:
    catalog = process.models()
    models = {m["id"]: m for m in catalog["models"] if m["available"] and not m["dry_run"]}
    return models, {d["id"]: d for d in catalog["drafts"]}


def _plan(binary: Path, process: ProcessManager, s: Scenario) -> tuple[Record, list[list[str]]]:
    models, drafts = _catalog(process)
    model = models.get(s.model_id)
    if not model:
        raise ValueError("Unknown model")
    cap = bench_adapter.capabilities(model, drafts)
    modes = ["decode", s.mode] if s.mode in _SPECULATIVE else [s.mode]
    commands = [
        bench_adapter.make_argv(
            binary,
            model,
            drafts,
            prompt_len=s.prompt_len,
            batch_size=s.batch_size,
            decode_steps=s.decode_steps,
            mode=mode,
            draft_id=s.draft_id if mode == s.mode else None,
            kv_cache_dtype=s.kv_cache_dtype,
            mtp_depth=s.mtp_depth if mode == s.mode else None,
            dflash_block_size=s.dflash_block_size if mode == s.mode else None,
        )
        for mode in modes
    ]
    dtype = cap["kv_cache_dtype"] if s.kv_cache_dtype is None else s.kv_cache_dtype
    mtp_depth = (
        (bench_adapter._MTP_DEPTH if s.mtp_depth is None else s.mtp_depth)
        if s.mode == "mtp"
        else None
    )
    dflash_block_size = (
        (
            bench_adapter._BLOCK[model["architecture"]]
            if s.dflash_block_size is None
            else s.dflash_block_size
        )
        if s.mode == "dflash"
        else None
    )
    return {
        "architecture": model["architecture"],
        "kv_cache_dtype": dtype,
        "mtp_depth": mtp_depth,
        "dflash_block_size": dflash_block_size,
    }, commands


def _execute(
    job: _Job,
    binary: Path,
    data_dir: Path,
    process: ProcessManager,
    plan: tuple[Record, list[list[str]]],
    gpu_index: int = 0,
) -> Record:
    s = job.scenario
    with process._control():
        if process.status()["state"] != "stopped":
            raise _Failure("engine_running")
        # Refresh discovery under the process lock. Do not silently substitute a
        # checkpoint if a directory changed between validation and dispatch.
        try:
            if _plan(binary, process, s) != plan:
                raise _Failure("model_changed")
        except ValueError as exc:
            raise _Failure("model_changed") from exc
        try:
            image_fd = os.open(binary, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(image_fd, "rb") as image, TemporaryDirectory(dir=data_dir) as cwd:
                if not stat.S_ISREG(os.fstat(image_fd).st_mode):
                    raise _Failure("launch_failed")
                digest = hashlib.sha256()
                for block in iter(lambda: image.read(1024 * 1024), b""):
                    job.check()
                    digest.update(block)
                job.update(binary_sha256=digest.hexdigest())
                fd = image.fileno()
                raw = _invoke_version(job, [str(binary), "--version"], cwd, fd)
                match = re.match(rb"q4_bench ([\w.+-]{1,64})(?:\s|$)", raw)
                if not match:
                    raise _Failure("launch_failed")
                job.update(version=match[1].decode("ascii"))
                baseline: float | None = None
                fingerprints = None
                for index, args in enumerate(plan[1]):
                    mode = "decode" if index == 0 and s.mode in _SPECULATIVE else s.mode
                    if s.mode in _SPECULATIVE:
                        run_stage = "baseline" if index == 0 else "speculative"
                    else:
                        run_stage = "running"
                    raw, peak = _invoke(
                        job,
                        args,
                        cwd,
                        fd,
                        process,
                        mode,
                        stage=run_stage,
                        gpu_index=gpu_index,
                    )
                    if s.mode in _SPECULATIVE and index == 1:
                        job.update(stage="verifying")
                    metrics = bench_adapter.parse_report(
                        raw,
                        mode=mode,
                        prompt_len=s.prompt_len,
                        decode_steps=s.decode_steps,
                        batch_size=s.batch_size,
                        kv_cache_dtype=plan[0]["kv_cache_dtype"],
                        mtp_depth=plan[0]["mtp_depth"] if mode == "mtp" else None,
                        dflash_block_size=(
                            plan[0]["dflash_block_size"] if mode == "dflash" else None
                        ),
                    )
                    if s.mode in _SPECULATIVE:
                        actual = bench_adapter.read_fingerprints(raw, s.batch_size)
                        if index == 0:
                            fingerprints, baseline = actual, metrics["decode_tps"]
                            continue
                        if actual != fingerprints:
                            raise _Failure("output_mismatch")
                        if baseline and baseline > 0:
                            metrics.update(
                                baseline_tps=baseline, speedup=metrics["decode_tps"] / baseline
                            )
                    if peak:
                        metrics["peak_vram_bytes"] = peak
                    return metrics
        except (OSError, subprocess.SubprocessError) as exc:
            raise _Failure("launch_failed") from exc
    raise _Failure("invalid_report")


class Benchmarks:
    """A single in-flight job per Console. Hardware and process locks span each launch."""

    def __init__(self, settings: Settings, process: ProcessManager, control: Control):
        self.binary = settings.bench_bin
        self.data_dir = settings.data_dir
        self.gpu_index = 0 if settings.gpu_index is None else settings.gpu_index
        self.process = process
        self.control = control
        self.active: _Job | None = None
        self.task: asyncio.Task[None] | None = None
        self._models: list[Record] | None = None
        self._unsaved: Record | None = None
        self._history: bench_store.BenchStore | None = None
        self._history_lock = threading.Lock()

    def register(self, api: APIRouter) -> None:
        api.get("/benchmarks")(self.state)
        api.post("/benchmarks/start")(self.start)
        api.post("/benchmarks/cancel")(self.cancel)
        api.get("/benchmarks/{job_id}/export")(self.export)

    async def close(self) -> None:
        if self.active:
            self.active.cancel.set()
        if self.task:
            await asyncio.shield(self.task)

    def _store(self) -> bench_store.BenchStore:
        with self._history_lock:
            if not self._history:
                self._history = bench_store.BenchStore(self.data_dir)
            return self._history

    def _discover(self) -> list[Record]:
        models, drafts = _catalog(self.process)
        return [
            {
                "id": model["id"],
                "architecture": model["architecture"],
                **bench_adapter.capabilities(model, drafts),
            }
            for model in models.values()
        ]

    async def state(self, catalog: bool = True) -> Record:
        enabled = self.binary is not None
        if enabled and (catalog or self._models is None):
            self._models = await asyncio.to_thread(self._discover)
        try:
            history = await asyncio.to_thread(lambda: self._store().recent())
        except _STORE_ERRORS as exc:
            raise HTTPException(503, "Benchmark history unavailable") from exc
        if self._unsaved:
            history.insert(0, self._unsaved)
        active = self.active.read() if self.active else None
        if active:
            history = [row for row in history if row["id"] != active["id"]]
        blocked = None
        if not enabled:
            blocked = "disabled"
        elif self.active or self.control.busy.locked():
            blocked = "busy"
        elif (await asyncio.to_thread(self.process.status))["state"] != "stopped":
            blocked = "engine_running"
        elif not self._models:
            blocked = "no_models"
        return {
            "enabled": enabled,
            "blocked": blocked,
            "models": self._models or [],
            "active": active,
            "history": history,
        }

    async def start(self, payload: Scenario) -> Record:
        if not self.binary or self.active:
            raise HTTPException(409, "Benchmarking disabled or busy")
        # Hold the management lock continuously from validation through task completion
        # so no model action can slip between start() and _run().
        await self.control.begin_benchmark(notify=False)
        notified = False
        started = False
        try:
            if (await asyncio.to_thread(self.process.status))["state"] != "stopped":
                raise HTTPException(409, "Stop the managed engine before benchmarking")
            try:
                plan = await asyncio.to_thread(_plan, self.binary, self.process, payload)
            except ValueError as exc:
                raise HTTPException(422, "Unsupported benchmark parameters") from exc
            await self.control.notify_benchmark()
            notified = True
            data: Record = {
                **payload.model_dump(),
                **plan[0],
                "decode_steps": 1 if payload.mode == "cold" else payload.decode_steps,
                "id": uuid.uuid4().hex,
                "started_at_ms": now_ms(),
                "ended_at_ms": None,
                "status": "waiting",
                "stage": "version",
                "error": None,
                "metrics": {},
                "version": None,
                "binary_sha256": None,
                "gpu": None,
                "driver": None,
            }
            self.active = _Job(payload, data)
            self.task = asyncio.create_task(self._run(self.active, self.binary, plan))
            started = True
            return self.active.read()
        finally:
            if not started:
                self.control.end_benchmark(notify=notified)

    async def _run(self, job: _Job, binary: Path, plan: tuple[Record, list[list[str]]]) -> None:
        metrics: Record = {}
        error: str | None = None
        try:
            try:
                metrics = await asyncio.to_thread(
                    _execute, job, binary, self.data_dir, self.process, plan, self.gpu_index
                )
            except _Failure as exc:
                error = str(exc)
            except (ProcessError, HTTPException):
                error = "engine_running"
            except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
                error = "invalid_report"
            cancelled = job.cancel.is_set()
            status = "cancelled" if cancelled else "failed" if error else "completed"
            job.update(
                status=status,
                ended_at_ms=now_ms(),
                error=None if cancelled else error,
                metrics={} if cancelled or error else metrics,
            )
            try:
                await asyncio.to_thread(lambda: self._store().save(job.read()))
                self._unsaved = None
            except _STORE_ERRORS:
                status = "failed"
                job.update(status="failed", error="storage_error")
                self._unsaved = job.read()
            await self.control.record_benchmark(
                job.scenario.model_id,
                job.scenario.mode,
                "applied" if status == "completed" else "failed",
            )
        finally:
            self.active = None
            self.control.end_benchmark()

    async def cancel(self, payload: Cancellation) -> Record:
        job = self.active
        if not job or job.read()["id"] != payload.id or job.read()["ended_at_ms"] is not None:
            raise HTTPException(409, "Benchmark is no longer active")
        job.cancel.set()
        return job.read()

    def export(self, job_id: str, format: Literal["json", "csv", "md"]) -> Response:
        if not re.fullmatch("[a-f0-9]{32}", job_id):
            raise HTTPException(404)
        try:
            job = self._store().get(job_id)
            if not job:
                raise HTTPException(404)
            body = bench_store.export(job, format)
        except _STORE_ERRORS as exc:
            raise HTTPException(503, "Benchmark history unavailable") from exc
        media = {"json": "application/json", "csv": "text/csv", "md": "text/markdown"}
        return Response(
            content=body,
            media_type=media[format],
            headers={"Content-Disposition": f'attachment; filename="q4-bench-{job_id}.{format}"'},
        )
