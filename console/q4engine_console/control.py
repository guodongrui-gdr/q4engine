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

import httpx
from fastapi import HTTPException

from .collector import Collector
from .history import pack
from .metrics import Record, now_ms
from .process import unverified

STALE = "Configuration changed. Refresh and validate again."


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
        self.audit = collector.settings.data_dir / "changes.jsonl"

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
        self, session: str, revision: int, run_id: str | None, patch: Record
    ) -> Record:
        async with self.exclusive():
            now = time.monotonic()
            self.previews = {
                k: p for k, p in self.previews.items() if p.session != session and p.expires > now
            }
            current = await self._current(revision, run_id)
            # Only existing settings may be forwarded or appear in audit records.
            if (
                not patch
                or not patch.keys() <= current["settings"].keys()
                or len(pack(patch)) > 16384
            ):
                raise HTTPException(422, "Invalid configuration fields")
            expected = await self.engine.admin("/admin/config/validate", patch)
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
            return result
        finally:
            event = {"ts": now_ms(), "mode": mode, "changes": changes, "result": outcome}
            try:
                await asyncio.to_thread(_append, self.audit, event)
            except OSError:
                self.collector.audit_error = True


def _append(path: Path, event: Record) -> None:
    flags = os.O_APPEND | os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
            raise OSError("Expected a private audit file")
        stream.write(pack(event) + "\n")
