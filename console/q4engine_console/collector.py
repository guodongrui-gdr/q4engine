"""One sampler per engine, independent of the number of connected browsers."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
import uuid
from contextlib import suppress

import httpx

from .engine import Engine
from .history import History, pack, sample_totals
from .metrics import GPU, Record, increments, now_ms, rates, read_metrics
from .process import ProcessManager, unverified
from .process_models import ProcessError, capabilities
from .settings import Settings
from .traces import clean_page

log = logging.getLogger(__name__)
STORAGE_ERRORS = (OSError, sqlite3.Error)
BAD_RESPONSE = (ValueError, KeyError, TypeError, OverflowError, IndexError)


def _arch_capabilities(arch: object) -> Record | None:
    if not isinstance(arch, str) or not arch:
        return None
    try:
        return capabilities(arch)
    except ProcessError:
        return None


class EngineChanged(Exception):
    """Two responses in one sample describe different engine runs."""


class Collector:
    def __init__(
        self, settings: Settings, engine: Engine, process: ProcessManager, history: History
    ):
        self.settings = settings
        self.engine = engine
        self.process = process
        self.history = history
        self.gpu = GPU(settings.gpu_index)
        self.generation = 0
        self.audit_error = False
        self.missing = 0
        self.operation = ""
        self.lock = asyncio.Lock()
        self.changed = asyncio.Event()
        self.wake = asyncio.Event()
        self.previous: Record = {}
        self.last_time = 0.0
        self.config: Record = {}
        self.snapshot: Record = {
            "ts": now_ms(),
            "last_ok_ms": None,
            "engine_url": settings.engine_url,
            "online": False,
            "ready": False,
            "model_id": None,
            "max_model_len": None,
            "run_id": None,
            "architecture": None,
            "capabilities": None,
            "dry_run": None,
            "revision": None,
            "persistent": None,
            "phase": "idle",
            "admin": False,
            "api": False,
            "tracking": False,
            "prometheus": bool(settings.prometheus_url),
            "process": process.status(),
            "gpu": None,
            "metrics": {},
            "rates": rates({}),
            "totals": {},
            "alerts": [],
            "active": [],
            "last_completed": [],
        }
        self.snapshot_json: str = pack(self.snapshot)

    def _publish(self, data: Record) -> None:
        self.snapshot = data
        self.snapshot_json = pack(data)
        self.changed.set()
        self.changed = asyncio.Event()

    def notify(self, operation: str) -> None:
        self.operation = operation
        self.wake.set()
        if operation:
            self._publish({**self.snapshot, "phase": operation, "ready": False})

    async def run(self) -> None:
        while True:
            self.wake.clear()
            started = time.monotonic()
            try:
                await self.tick()
            except Exception as exc:
                # Never log an exception body that could contain upstream data or a credential.
                log.error("Sample failed (%s)", type(exc).__name__)
                self._publish({**self.snapshot, "ready": False, "alerts": ["stale"]})
            delay = 0.5 if self.operation else self.settings.interval
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    self.wake.wait(), max(0.05, delay - (time.monotonic() - started))
                )

    async def tick(self) -> None:
        async with self.lock:
            data = dict(self.snapshot)
            data.update(
                ts=now_ms(),
                process=await asyncio.to_thread(self.process.status),
                gpu=await asyncio.to_thread(self.gpu.sample),
                alerts=[],
                phase=self.operation or "idle",
            )
            if self.audit_error:
                data["alerts"].append("history_error")
            if unverified(data["process"]):
                data["alerts"].append("ownership_unverified")
            elif data["process"]["error"]:
                data["alerts"].append("process_error")
            try:
                lost, failed = await asyncio.to_thread(self._tails)
                if failed:
                    data["alerts"].append("history_error")
                if lost:
                    self.missing += lost
                    data["alerts"].append("trace_gap")
            except STORAGE_ERRORS + BAD_RESPONSE:
                data["alerts"].append("history_error")
            try:
                await self._observe(data)
            except httpx.HTTPError:
                data.update(online=False, ready=False, api=False, admin=False, tracking=False)
                data["alerts"].append("offline")
            except EngineChanged:
                self.generation += 1
                self.config = {}
                data.update(ready=False, api=False, admin=False, revision=None, tracking=False)
                data["alerts"].append("stale")
            except BAD_RESPONSE:
                data.update(ready=False, api=False, tracking=False)
                data["alerts"].append("metrics_unavailable")
            if not data["online"] or data["phase"] != "idle" or not data["api"]:
                self.previous = {}
                data["max_model_len"] = None
                data["totals"] = {}
                if data["last_ok_ms"]:
                    data["alerts"].append("stale")
            if not data["online"] or data["run_id"] != self.snapshot["run_id"]:
                if self.snapshot["online"]:
                    self.generation += 1
                if not data["online"]:
                    self.config = {}
                    try:
                        await asyncio.to_thread(self.history.expire, data["ts"])
                    except STORAGE_ERRORS:
                        data["alerts"].append("history_error")
            if not data["tracking"]:
                data["active"] = []
            if not data["tracking"] or data["run_id"] != self.snapshot["run_id"]:
                await self._interrupted(data)
            if data["active"] and (
                not self.snapshot["tracking"] or data["run_id"] != self.snapshot["run_id"]
            ):
                try:
                    await asyncio.to_thread(self.history.resume, data["active"])
                except STORAGE_ERRORS:
                    data["alerts"].append("history_error")
            data["alerts"] = list(dict.fromkeys(data["alerts"]))
            self._publish(data)

    async def _interrupted(self, data: Record) -> None:
        live = {(r["run_id"], r["request_id"]) for r in data["active"]}
        interrupted = [
            r for r in self.snapshot["active"] if (r["run_id"], r["request_id"]) not in live
        ]
        if interrupted:
            try:
                await asyncio.to_thread(self.history.mark_unknown, interrupted)
            except STORAGE_ERRORS:
                data["alerts"].append("history_error")

    def _tails(self) -> tuple[int, bool]:
        lost = 0
        failed = False
        if not self.settings.binary or not self.settings.admin_key:
            return 0, False
        directory = self.settings.data_dir / "tails"
        for path in directory.glob("*.json"):
            try:
                info = path.lstat()
                if path.is_symlink() or not path.is_file() or info.st_size == 0:
                    continue
                if info.st_size > 16 * 1024**2 or info.st_nlink != 1:
                    raise ValueError("Invalid shutdown file")
                page = clean_page(json.loads(path.read_bytes()))
                lost += self.history.ingest(page)
                path.unlink()
            except json.JSONDecodeError:
                # The engine may still be writing the final batch.
                if time.time() - info.st_mtime > 60:
                    failed = True
            except FileNotFoundError:
                # Process management removes empty files after failed launches.
                continue
            except STORAGE_ERRORS + BAD_RESPONSE:
                failed = True
        return lost, failed

    async def _observe(self, data: Record) -> None:
        state = data["process"]["state"]
        if unverified(data["process"]):
            # This listener may no longer belong to our child. Never send either key to it.
            data.update(
                online=False,
                ready=False,
                api=False,
                admin=False,
                tracking=False,
                model_id=None,
                run_id=None,
                architecture=None,
                capabilities=None,
                revision=None,
                dry_run=None,
                persistent=None,
                metrics={},
                rates=rates({}),
                last_completed=[],
            )
            self.config = {}
            if not self.operation:
                health = await self.engine.get("/health")
                ready = await self.engine.get("/ready")
                data.update(online=True, ready=health.is_success and ready.is_success)
            return
        if self.operation == "benchmarking":
            data.update(
                phase="benchmarking",
                online=False,
                ready=False,
                api=False,
                admin=False,
                tracking=False,
            )
            return
        if self.operation in ("starting", "switching", "stopping", "restarting") or state in (
            "stopped",
            "failed",
            "starting",
            "loading",
            "stopping",
        ):
            if state in ("starting", "loading", "stopping", "failed"):
                data["phase"] = state
            data.update(online=False, ready=False, api=False, admin=False, tracking=False)
            return
        status = {}
        if self.settings.admin_key:
            probe = await self.engine.get("/admin/config/status")
            if probe.is_success:
                status = probe.json()
                data.update(online=True, admin=True, revision=status["revision"])
                if self.operation or status["phase"] != "idle":
                    data.update(
                        phase=self.operation if status["phase"] == "idle" else status["phase"],
                        ready=False,
                    )
                    return
            else:
                data["alerts"].append(
                    "admin_key" if probe.status_code in (401, 403, 404) else "metrics_unavailable"
                )
                data.update(admin=False, revision=None, persistent=None)
        else:
            data["alerts"].append("admin_key")

        if self.operation:
            # A failed status probe must not resume traffic during a local drain.
            data.update(ready=False, api=False, tracking=False)
            return

        health = await self.engine.get("/health")
        ready = await self.engine.get("/ready")
        data.update(online=True, ready=health.is_success and ready.is_success)
        if not data["ready"]:
            data.update(api=False, tracking=False)
            return
        ready_body = ready.json()
        if not isinstance(ready_body, dict):
            raise ValueError("Invalid readiness response")
        model = ready_body.get("model")
        info = await self.engine.get("/metrics")
        if info.status_code in (401, 403):
            # The admin credential is independent. Keep its revision paired with the
            # correct run even when the inference credential is missing.
            data.update(
                api=False,
                model_id=None,
                run_id=status.get("run_id"),
                architecture=None,
                capabilities=None,
                dry_run=None,
                persistent=None,
                metrics={},
                rates=rates({}),
                tracking=False,
                active=[],
                last_completed=[],
            )
            data["alerts"].append("api_key")
            return
        if not info.is_success:
            data.update(api=False, tracking=False)
            data["alerts"].append("metrics_unavailable")
            return
        metrics = read_metrics(info.text)
        ts = now_ms()
        uptime = metrics.get("q4engine_uptime_seconds", 0)
        native_run = status.get("run_id")
        run = native_run or self.snapshot.get("run_id")
        restarted = not native_run and (
            not run
            or not run.startswith("local-")
            or not self.snapshot["online"]
            or not self.snapshot["api"]
            or data["process"]["pid"] != self.snapshot["process"]["pid"]
            or uptime < self.snapshot["metrics"].get("q4engine_uptime_seconds", 0)
        )
        # A new process can serve the same model with a different context limit,
        # even without admin access to the engine's run ID.
        if (
            restarted
            or not self.previous
            or model != self.previous.get("model_id")
            or run != self.previous.get("run_id")
            or status.get("revision") != self.previous.get("revision")
        ):
            data["max_model_len"] = None
            models = await self.engine.get("/v1/models")
            if models.is_success:
                metadata = models.json()["data"][0]
                if model and metadata["id"] != model:
                    raise EngineChanged
                model = metadata["id"]
                limit = metadata.get("max_model_len")
                if type(limit) is int and 0 < limit < 2**53:
                    data["max_model_len"] = limit
        if not metrics or not isinstance(model, str) or not model:
            raise ValueError("Missing model or metrics")
        if restarted or (not native_run and model != self.snapshot["model_id"]):
            run = "local-" + uuid.uuid4().hex

        if data["admin"] and (
            not self.config
            or self.config.get("revision") != status["revision"]
            or self.config.get("model_id") != model
            or self.config.get("run_id") != native_run
            or run != self.snapshot["run_id"]
        ):
            response = await self.engine.get("/admin/config")
            config = response.json() if response.is_success else {}
            if not isinstance(config, dict):
                raise ValueError("Invalid configuration response")
            if config and (
                config.get("run_id") != native_run
                or config["model_id"] != model
                or config["revision"] != status["revision"]
            ):
                raise EngineChanged
            self.config = config
        config = self.config if data["admin"] else {}
        now = time.monotonic()
        seconds = now - self.last_time
        same = self.previous.get("run_id") == run and seconds < self.settings.interval * 3
        delta = increments(self.previous["metrics"], metrics, seconds) if same else {}
        # Commit the sample only after checking the tracking response. The process
        # may have restarted between the status and metrics requests.
        candidate = dict(data)
        arch = config.get("architecture")
        candidate.update(
            ts=ts,
            last_ok_ms=ts,
            model_id=model,
            run_id=run,
            api=True,
            architecture=arch,
            capabilities=_arch_capabilities(arch),
            persistent=config.get("persistent"),
            dry_run=config.get(
                "dry_run",
                bool(metrics["q4engine_dry_run"]) if "q4engine_dry_run" in metrics else None,
            ),
            metrics=metrics,
            rates=rates(delta),
            tracking=False,
            active=[],
        )
        candidate["totals"] = sample_totals(delta, data["gpu"], dry_run=candidate["dry_run"])
        if run != self.snapshot["run_id"]:
            candidate["last_completed"] = []
        if native_run:
            try:
                await self._requests(candidate)
            except STORAGE_ERRORS:
                data["alerts"].append("history_error")
            except BAD_RESPONSE + (httpx.HTTPError,):
                data["alerts"].append("tracking_unavailable")
        elif data["admin"]:
            data["alerts"].append("tracking_unavailable")
        data.update(candidate)
        self.previous, self.last_time = data, now
        try:
            await asyncio.to_thread(self.history.sample, data, delta)
        except STORAGE_ERRORS:
            data["alerts"].append("history_error")

    async def _requests(self, data: Record) -> None:
        run = data["run_id"]
        writable = True
        try:
            after = await asyncio.to_thread(self.history.cursor, run)
        except STORAGE_ERRORS:
            # Continue showing live requests even when the history store is unavailable.
            data["alerts"].append("history_error")
            writable = False
            after = data["last_completed"][0]["seq"] if data["last_completed"] else 0
        for _ in range(8):
            response = await self.engine.get(f"/admin/requests?after={after}&limit=512")
            response.raise_for_status()
            raw = response.json()
            if raw["run_id"] != run or raw["model_id"] != data["model_id"]:
                raise EngineChanged
            page = clean_page(raw, after=after)
            data.update(tracking=True, active=page["active"])
            if not page["completed"]:
                break
            if writable:
                try:
                    lost = await asyncio.to_thread(self.history.ingest, page)
                except STORAGE_ERRORS:
                    data["alerts"].append("history_error")
                    writable = False
                else:
                    if lost:
                        self.missing += lost
                        data["alerts"].append("trace_gap")
                        await self._interrupted(data)
            # A disk error can cause already displayed records to be replayed later.
            displayed = data["last_completed"]
            newest = displayed[0]["seq"] if displayed else 0
            recent = [r for r in reversed(page["completed"]) if r["seq"] > newest]
            data["last_completed"] = (recent + displayed)[:20]
            if not page["has_more"] or page["next_seq"] <= after:
                break
            after = page["next_seq"]
