"""Serialize management operations. No retries of ambiguous writes."""

from __future__ import annotations

import asyncio
import os
import secrets
import stat
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from .auth import COOKIE
from .collector import STORAGE_ERRORS, Collector
from .events import ALERTS, CONFIG_MODES, Operations, event
from .history import pack
from .metrics import Record, now_ms
from .process import unverified

STALE = "Configuration changed. Refresh and validate again."


class RestorePreview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=r"^[a-f0-9]{32}$")
    revision: int = Field(ge=0)
    run_id: str | None


@dataclass
class Preview:
    session: str
    expires: float
    current: Record
    patch: Record
    expected: Record
    generation: int


class Control:
    def __init__(self, collector: Collector):
        self.collector = collector
        self.engine = collector.engine
        self.busy = asyncio.Lock()
        self.previews: dict[str, Preview] = {}
        self.operations = Operations(collector.settings.data_dir)
        self.audit = self.operations.audit

    def router(self) -> APIRouter:
        router = APIRouter()

        @router.get("/operations")
        def operations(
            start_ms: int = Query(default=0, ge=0, le=2**63 - 1),
            end_ms: int = Query(default=2**63 - 1, ge=0, le=2**63 - 1),
            model_id: str = "",
            run_id: str = "",
            kind: Literal["config", "model", "cache", "alert", "benchmark"] | None = None,
            limit: int = Query(default=100, ge=1, le=500),
            offset: int = Query(default=0, ge=0, le=2**63 - 1),
        ) -> Record:
            if start_ms > end_ms:
                raise HTTPException(422, "Invalid time range")
            try:
                return self.operations.query(
                    start_ms, end_ms, model_id, run_id, kind, limit, offset
                )
            except STORAGE_ERRORS as exc:
                raise HTTPException(503, "Operation history unavailable") from exc

        @router.post("/operations/preview")
        async def preview(request: Request, payload: RestorePreview) -> Record:
            try:
                original = await asyncio.to_thread(self.operations.get, payload.id)
            except STORAGE_ERRORS as exc:
                raise HTTPException(503, "Operation history unavailable") from exc
            if not original:
                raise HTTPException(404, "Operation no longer available")
            if not original["restorable"] or original["run_id"] != payload.run_id:
                raise HTTPException(409, STALE)
            patch = {key: pair["old"] for key, pair in original["changes"].items()}
            return await self.validate(
                request.cookies[COOKIE], payload.revision, payload.run_id, patch, original=original
            )

        return router

    async def _record(self, row: Record) -> None:
        # Failure in one store must not hide an engine response or prevent the other write.
        if row["kind"] in ("config", "cache"):
            try:
                await asyncio.to_thread(_append, self.audit, row)
            except OSError:
                self.collector.audit_error = True
        try:
            await asyncio.to_thread(self.operations.add, row)
        except STORAGE_ERRORS:
            self.collector.audit_error = True

    async def watch_alerts(self) -> None:
        """Record changes to public status codes without saving raw errors or traffic."""
        active: set[str] = set()
        while True:
            changed = self.collector.changed
            snapshot = self.collector.snapshot
            if snapshot["phase"] in ("idle", "failed"):
                current = ALERTS.intersection(snapshot["alerts"])
                if snapshot["process"]["state"] == "stopped":
                    current.discard("stale")
                else:
                    fresh = snapshot["ready"] and snapshot["api"] and "stale" not in current
                    for name in ("errors", "rejected"):
                        # Gaps and the first sample after a restart have no valid interval.
                        count = snapshot["rates"].get(name) if fresh else None
                        is_active = name in active if count is None else count > 0
                        if is_active:
                            current.add(name)
                for code in sorted(active ^ current):
                    outcome = "raised" if code in current else "resolved"
                    await self._record(event(snapshot, snapshot["ts"], "alert", code, outcome))
                active = current
            await changed.wait()

    @asynccontextmanager
    async def model_action(
        self, operation: str, action: str, model_id: str | None
    ) -> AsyncIterator[None]:
        async with self.exclusive(operation):
            snapshot = self.collector.snapshot
            starting = action in ("start", "restore")
            identity = {} if starting else snapshot
            outcome = "failed"
            target = None
            try:
                yield
                outcome = "applied"
                if action == "restore":
                    target = snapshot["process"]["last_good_model_id"]
                elif action != "stop":
                    target = model_id or snapshot["model_id"]
            finally:
                await self._record(
                    event(identity, now_ms(), "model", action, outcome, target=target)
                )

    async def record_benchmark(self, model_id: str, mode: str, outcome: str) -> None:
        await self._record(event({"model_id": model_id}, now_ms(), "benchmark", mode, outcome))

    async def begin_benchmark(self, *, notify: bool = True) -> None:
        if self.busy.locked():
            raise HTTPException(409, "A management operation is in progress")
        await self.busy.acquire()
        if notify:
            try:
                async with self.collector.lock:
                    self.collector.notify("benchmarking")
            except BaseException:
                self.busy.release()
                raise

    async def notify_benchmark(self) -> None:
        async with self.collector.lock:
            self.collector.notify("benchmarking")

    def end_benchmark(self, *, notify: bool = True) -> None:
        try:
            if notify:
                self.collector.notify("")
                self.previews.clear()
        finally:
            if self.busy.locked():
                self.busy.release()

    @asynccontextmanager
    async def exclusive(self, phase: str = "") -> AsyncIterator[None]:
        if self.busy.locked():
            raise HTTPException(409, "A management operation is in progress")
        async with self.busy:
            # Drain any in-flight probes before the engine starts refusing new requests.
            if phase:
                async with self.collector.lock:
                    self.collector.notify(phase)
            try:
                yield
            finally:
                if phase:
                    self.collector.notify("")
                    self.previews.clear()

    async def require_target(self) -> None:
        target = await asyncio.to_thread(self.collector.process.status)
        if unverified(target) or target["state"] not in ("external", "running"):
            raise HTTPException(409, "Unable to confirm the engine process. Check Models.")

    async def config(self) -> Record:
        await self.require_target()
        data = await self.engine.admin("/admin/config")
        data.setdefault("run_id", self.collector.snapshot["run_id"])
        return data

    async def _current(self, revision: int, run_id: str | None) -> Record:
        current = await self.config()
        if current["revision"] != revision or current["run_id"] != run_id:
            raise HTTPException(409, STALE)
        return current

    async def validate(
        self,
        session: str,
        revision: int,
        run_id: str | None,
        patch: Record,
        *,
        original: Record | None = None,
    ) -> Record:
        async with self.exclusive():
            now = time.monotonic()
            self.previews = {
                k: p for k, p in self.previews.items() if p.session != session and p.expires > now
            }
            current = await self._current(revision, run_id)
            # Undo only the selected fields. Preserve unrelated subsequent edits.
            if original and (
                original["model_id"] != current["model_id"]
                or any(
                    current["settings"].get(k) != pair["new"]
                    for k, pair in original["changes"].items()
                )
            ):
                raise HTTPException(409, STALE)
            # Only existing settings may be forwarded or appear in audit records.
            if (
                not patch
                or not patch.keys() <= current["settings"].keys()
                or len(pack(patch)) > 16384
            ):
                raise HTTPException(422, "Invalid configuration fields")
            expected = await self.engine.admin("/admin/config/validate", patch)
            if not isinstance(expected.get("mode"), str) or expected["mode"] not in CONFIG_MODES:
                raise HTTPException(502, "Invalid configuration update mode")
            if (
                expected["revision"] != revision
                or expected.get("run_id", run_id) != run_id
                or expected["model_id"] != current["model_id"]
            ):
                raise HTTPException(409, STALE)
            ticket = secrets.token_urlsafe(32)
            self.previews[ticket] = Preview(
                session, time.monotonic() + 300, current, patch, expected, self.collector.generation
            )
            return {**expected, "run_id": run_id, "ticket": ticket}

    async def apply(self, session: str, ticket: str) -> Record:
        preview = self.previews.get(ticket)
        if (
            preview is None
            or preview.session != session
            or preview.expires <= time.monotonic()
            or self.collector.generation != preview.generation
        ):
            raise HTTPException(409, STALE)
        before = preview.current
        async with self.exclusive("applying"):
            current = await self._current(before["revision"], before["run_id"])
            if current != before or preview.generation != self.collector.generation:
                raise HTTPException(409, STALE)
            changes = {
                key: {"old": current["settings"][key], "new": preview.expected["settings"][key]}
                for key in preview.patch
            }
            return await self._write(
                current,
                "/admin/config/reload",
                preview.patch,
                preview.expected["mode"],
                changes,
                preview.expected,
            )

    async def reset(self, revision: int, run_id: str | None) -> Record:
        async with self.exclusive("draining"):
            current = await self._current(revision, run_id)
            return await self._write(current, "/admin/cache/reset", {}, "cache_reset", {}, None)

    async def _write(
        self,
        before: Record,
        path: str,
        payload: Record,
        mode: str,
        changes: Record,
        expected: Record | None,
    ) -> Record:
        outcome = "unconfirmed"
        revision = None
        try:
            try:
                result = await self.engine.admin(path, payload, before)
            except (HTTPException, httpx.HTTPError) as exc:
                if isinstance(exc, HTTPException) and exc.status_code == 409:
                    outcome = "conflict"
                    raise
                # Determine whether the server rolled back, is still applying, or needs a restart.
                status = await self.engine.admin("/admin/config/status")
                if status["phase"] == "failed":
                    outcome = "restart_required"
                    raise HTTPException(503, "Engine recovery failed. Restart required.") from exc
                if status["phase"] == "idle" and expected:
                    actual = await self.config()
                    if actual == before:
                        outcome = "unchanged"
                        raise HTTPException(
                            502, "Update failed. Original configuration is active."
                        ) from exc
                    if (
                        actual["run_id"] == before["run_id"]
                        and actual["revision"] == before["revision"] + 1
                        and actual["settings"] == expected["settings"]
                    ):
                        # The write response was lost but the requested state is verified.
                        outcome = "verified"
                        revision = actual["revision"]
                        return {**actual, "mode": mode}
                raise HTTPException(
                    502, "Outcome unconfirmed. Check the status before retrying."
                ) from exc
            if expected:
                after = await self.config()
                if (
                    after["settings"] != expected["settings"]
                    or after["run_id"] != before["run_id"]
                    or after["revision"] != result["revision"]
                ):
                    raise HTTPException(409, STALE)
                result = {**after, "mode": mode}
            outcome = "applied"
            revision = result.get("revision", before["revision"])
            return result
        finally:
            kind = "config" if expected is not None else "cache"
            await self._record(
                event(before, now_ms(), kind, mode, outcome, changes=changes, revision=revision)
            )


def _append(path: Path, event: Record) -> None:
    flags = os.O_APPEND | os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
            raise OSError("Expected a private audit file")
        stream.write(pack(event) + "\n")
