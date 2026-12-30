"""Single-process HTTP application. Only fixed localhost operations are exposed."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import bench_store, prometheus, traces
from .auth import COOKIE, ConsoleOrigin, Sessions
from .benchmarks import Benchmarks
from .collector import BAD_RESPONSE, STORAGE_ERRORS, Collector
from .control import Control
from .engine import Engine, chat_stream
from .history import History
from .metrics import Record, now_ms
from .model_routes import LaunchAction, model_routes
from .process import ProcessManager
from .process_models import ProcessError
from .settings import Settings

_REQUEST_EXPORT_FIELDS = (
    "run_id",
    "model_id",
    "request_id",
    "phase",
    "started_at_ms",
    "stream",
    "finish_reason",
    *traces.FIELDS,
)


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Login(Input):
    password: str = Field(min_length=1, max_length=1024)


class Version(Input):
    revision: int = Field(ge=0)
    run_id: str | None


class ConfigPatch(Version):
    patch: dict[str, float | int | bool | str]


class Confirmation(Input):
    ticket: str = Field(max_length=128)


class Action(LaunchAction):
    confirmation: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")


class LaunchProfile(Input):
    id: str
    options: dict[str, float | int | bool | str]
    expected_options: dict[str, float | int | bool | str] | None = None


class Message(Input):
    role: Literal["system", "assistant", "user"]
    content: str


class Chat(Input):
    messages: list[Message] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0, le=100)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=-1, le=1_000_000)
    enable_thinking: bool | None = None
    reasoning_effort: Literal["off", "no_think", "low", "medium", "high", "xhigh"] | None = None
    tools: list[Record] | None = None


def static_root() -> Path:
    packaged = Path(__file__).parent / "static"
    if packaged.is_dir():
        return packaged
    return Path(__file__).resolve().parents[1] / "web" / "dist"


def create_app(settings: Settings) -> FastAPI:
    settings.validate()
    sessions = Sessions(
        settings.password_hash,
        settings.one_time,
        secure_cookie=settings.public_origin.startswith("https://"),
    )
    process = ProcessManager(
        data_dir=settings.data_dir,
        binary=settings.binary,
        engine_url=settings.engine_url,
        engine_bind_host=settings.engine_bind_host,
        engine_cors_origin=settings.engine_cors_origin,
        engine_log=settings.engine_log,
        idle_gpu_context=settings.idle_gpu_context,
        model_roots=settings.model_roots,
        api_key=settings.api_key,
        admin_key=settings.admin_key,
        allow_dry_run=settings.allow_dry_run,
        gpu_index=settings.gpu_index,
    )
    history = History(settings.data_dir / "history.sqlite3", settings.retention)
    engine = Engine(settings)
    collector = Collector(settings, engine, process, history)
    control = Control(collector)
    benchmarks = Benchmarks(settings, process, control)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with history.keep_open():
            event_log = asyncio.create_task(control.watch_alerts())
            sampler = asyncio.create_task(collector.run())
            try:
                yield
            finally:
                await benchmarks.close()
                event_log.cancel()
                with suppress(asyncio.CancelledError):
                    await event_log
                sampler.cancel()
                with suppress(asyncio.CancelledError):
                    await sampler
                if collector.snapshot["active"]:
                    with suppress(*STORAGE_ERRORS):
                        await asyncio.to_thread(history.mark_unknown, collector.snapshot["active"])
                collector.gpu.close()
                await engine.client.aclose()

    app = FastAPI(lifespan=lifespan, openapi_url=None, docs_url=None, redoc_url=None)
    app.state.collector = collector
    app.state.benchmarks = benchmarks
    app.add_middleware(
        ConsoleOrigin,
        host=settings.host,
        port=settings.port,
        public_origin=settings.public_origin,
    )
    api = APIRouter(prefix="/api", dependencies=[Depends(sessions.require)])

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default response can include the password or the prompt.
        return JSONResponse({"detail": "Invalid request parameters"}, status_code=422)

    @app.exception_handler(httpx.HTTPError)
    async def engine_error(request: Request, exc: httpx.HTTPError) -> JSONResponse:
        return JSONResponse({"detail": "Engine unavailable. Check its status."}, status_code=502)

    @app.exception_handler(ProcessError)
    async def process_error(request: Request, exc: ProcessError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)

    @app.get("/api/session")
    async def session(request: Request) -> Record:
        valid = sessions.valid(request)
        return {"authenticated": valid, "expired": (not valid and sessions.expired(request))}

    @app.post("/api/login")
    async def login(payload: Login, response: Response) -> Record:
        await sessions.login(payload.password, response)
        return {"authenticated": True}

    @api.post("/logout")
    async def logout(request: Request, response: Response) -> Record:
        sessions.logout(request, response)
        return {"authenticated": False}

    @api.get("/snapshot")
    async def snapshot() -> Record:
        return collector.snapshot

    @api.get("/events")
    async def events(request: Request) -> StreamingResponse:
        async def stream() -> AsyncIterator[str]:
            while sessions.valid(request):
                changed = collector.changed
                yield f"data: {collector.snapshot_json}\n\n"
                try:
                    await asyncio.wait_for(changed.wait(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"}
        )

    @api.get("/history")
    async def samples(
        start_ms: int | None = Query(default=None, ge=0, le=2**63 - 1),
        end_ms: int | None = Query(default=None, ge=0, le=2**63 - 1),
        source: Literal["sqlite", "prometheus"] = "sqlite",
        model_id: str = "",
        run_id: str = "",
    ) -> Record:
        end = now_ms() if end_ms is None else end_ms
        start = max(end - 900_000, 0) if start_ms is None else start_ms
        if start > end:
            raise HTTPException(422, "Invalid time range")
        if source == "prometheus" and settings.prometheus_url and not model_id and not run_id:
            try:
                return await prometheus.query(settings, start, end)
            except BAD_RESPONSE + (httpx.HTTPError,):
                pass
        result = await asyncio.to_thread(history.history, start, end, model_id, run_id)
        result["fallback"] = source == "prometheus"
        return result

    @api.get("/runs")
    def runs() -> Record:
        return history.runs()

    @api.get("/requests")
    def requests(
        start_ms: int = Query(default=0, ge=0, le=2**63 - 1),
        end_ms: int = Query(default=2**63 - 1, ge=0, le=2**63 - 1),
        model_id: str = "",
        run_id: str = "",
        phase: str = "",
        time_mode: Literal["start", "end", "overlap"] = "start",
        request_id: int | None = Query(default=None, ge=0, le=2**63 - 1),
        min_ms: float | None = Query(default=None, ge=0),
        sort: Literal[
            "started_at_ms",
            "ttft_ms",
            "elapsed_ms",
            "decode_tok_s",
            "tpot_ms",
            "queue_wait_ms",
            "prefill_wait_ms",
            "prefill_ms",
        ] = "started_at_ms",
        order: Literal["asc", "desc"] = "desc",
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0, le=2**63 - 1),
    ) -> Record:
        if start_ms > end_ms:
            raise HTTPException(422, "Invalid time range")
        return history.requests(
            time_mode=time_mode,
            start_ms=start_ms,
            end_ms=end_ms,
            model_id=model_id,
            run_id=run_id,
            phase=phase,
            request_id=request_id,
            min_ms=min_ms,
            sort=sort,
            order=order,
            limit=limit,
            offset=offset,
        )

    @api.get("/requests/export")
    def export_requests(
        start_ms: int = Query(default=0, ge=0, le=2**63 - 1),
        end_ms: int = Query(default=2**63 - 1, ge=0, le=2**63 - 1),
        model_id: str = "",
        run_id: str = "",
        phase: str = "",
        time_mode: Literal["start", "end", "overlap"] = "start",
        request_id: int | None = Query(default=None, ge=0, le=2**63 - 1),
        min_ms: float | None = Query(default=None, ge=0),
        sort: Literal[
            "started_at_ms",
            "ttft_ms",
            "elapsed_ms",
            "decode_tok_s",
            "tpot_ms",
            "queue_wait_ms",
            "prefill_wait_ms",
            "prefill_ms",
        ] = "started_at_ms",
        order: Literal["asc", "desc"] = "desc",
        limit: int = Query(default=5000, ge=1, le=5000),
        offset: int = Query(default=0, ge=0, le=2**63 - 1),
        format: Literal["json", "csv"] = "csv",
    ) -> Response:
        if start_ms > end_ms:
            raise HTTPException(422, "Invalid time range")
        result = history.requests(
            time_mode=time_mode,
            start_ms=start_ms,
            end_ms=end_ms,
            model_id=model_id,
            run_id=run_id,
            phase=phase,
            request_id=request_id,
            min_ms=min_ms,
            sort=sort,
            order=order,
            limit=limit,
            offset=offset,
        )
        items = [
            {key: row.get(key) for key in _REQUEST_EXPORT_FIELDS} for row in result["items"]
        ]
        if format == "json":
            body = (
                json.dumps(
                    {"total": result["total"], "items": items},
                    allow_nan=False,
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
            media_type = "application/json"
        else:
            output = io.StringIO(newline="")
            writer = csv.writer(output)
            writer.writerow(_REQUEST_EXPORT_FIELDS)
            for item in items:
                writer.writerow(bench_store.csv_cell(item[key]) for key in _REQUEST_EXPORT_FIELDS)
            body = output.getvalue()
            media_type = "text/csv"
        return Response(
            content=body,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="q4-requests.{format}"'},
        )

    @api.get("/requests/stats")
    def request_stats(
        start_ms: int = Query(ge=0, le=2**63 - 1),
        end_ms: int = Query(ge=0, le=2**63 - 1),
        model_id: str = "",
        run_id: str = "",
    ) -> Record:
        if start_ms > end_ms:
            raise HTTPException(422, "Invalid time range")
        return history.request_stats(start_ms, end_ms, model_id, run_id)

    api.include_router(model_routes(process, control))

    @api.get("/models")
    def models() -> Record:
        return process.models()

    @api.post("/models/save")
    async def save(profile: LaunchProfile) -> Record:
        async with control.exclusive():
            return await asyncio.to_thread(process.save, profile.model_dump(exclude_unset=True))

    @api.post("/models/action")
    async def action(payload: Action) -> Record:
        operation = {
            "start": "starting",
            "stop": "stopping",
            "switch": "switching",
            "restart": "restarting",
            "restore": "starting",
        }[payload.action]
        async with control.model_action(operation, payload.action, payload.model_id):
            if payload.confirmation is not None:
                return await asyncio.to_thread(
                    process.action, payload.action, payload.model_id, payload.confirmation
                )
            return await asyncio.to_thread(process.action, payload.action, payload.model_id)

    @api.get("/config")
    async def config() -> Record:
        return await control.config()

    @api.post("/config/validate")
    async def validate(request: Request, patch: ConfigPatch) -> Record:
        return await control.validate(
            request.cookies[COOKIE], patch.revision, patch.run_id, patch.patch
        )

    @api.post("/config/reload")
    async def reload(request: Request, payload: Confirmation) -> Record:
        return await control.apply(request.cookies[COOKIE], payload.ticket)

    @api.post("/cache/reset")
    async def reset(payload: Version) -> Record:
        return await control.reset(payload.revision, payload.run_id)

    @api.post("/chat")
    async def chat(payload: Chat) -> StreamingResponse:
        await control.require_target()
        current = collector.snapshot
        if not current["api"] or not current["ready"] or control.busy.locked():
            raise HTTPException(503, "Engine not ready")
        body = payload.model_dump(exclude_none=True, exclude={"enable_thinking"})
        if payload.enable_thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": payload.enable_thinking}
        body.update(
            stream=True,
            stream_options={"include_usage": True, "continuous_usage_stats": True},
            model=current["model_id"],
        )
        upstream = await engine.open_chat(body)
        return StreamingResponse(
            chat_stream(upstream),
            media_type="text/event-stream",
            headers=engine.chat_headers(upstream),
        )

    @app.get("/metrics")
    async def scrape(request: Request) -> PlainTextResponse:
        if not settings.scrape_token:
            raise HTTPException(404)
        if not secrets.compare_digest(
            request.headers.get("authorization", "").encode(),
            f"Bearer {settings.scrape_token}".encode(),
        ):
            raise HTTPException(401)
        return PlainTextResponse(
            prometheus.exposition(collector.snapshot, collector.missing),
            media_type="text/plain; version=0.0.4",
        )

    api.include_router(control.router())
    benchmarks.register(api)
    app.include_router(api)
    if static_root().is_dir():
        app.mount("/", StaticFiles(directory=static_root(), html=True), name="web")
    return app
