"""Single-instance q4_serve lifecycle and launch profiles.

Only the operator can configure a binary, endpoint or model root. HTTP callers
refer to the current catalog by ID. All methods are synchronous. Run action()
in a worker thread, keeping the Console's mutation lock for its entire duration.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import sqlite3
import stat
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from time import monotonic_ns
from urllib.parse import urlsplit

from . import process_linux as linux
from .history import check_database_files
from .launch_values import LAUNCH_ONLY, launch_values, override_keys
from .process_models import QWEN, Model, ProcessError, capabilities, discover, launch_flags

_START_TIMEOUT = 600.0
_STOP_TIMEOUT = 30.0
_PRESET_LIMIT = 32
_LOG_TAIL_MAX_BYTES = 256 * 1024
_ANSI_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|[@-Z\\-_])")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_SECRET_ENV_RE = re.compile(
    r"(?i)\b(Q4_(?:API_KEY|ADMIN_KEY|CONSOLE_PASSWORD(?:_HASH)?|CONSOLE_(?:SCRAPE|PROMETHEUS)_TOKEN))"
    r"\s*([=:])\s*([^\s'\"`,;}\]]+|'[^']*'|\"[^\"]*\")"
)
_SECRET_FLAG_RE = re.compile(
    r"(?i)(--(?:api-key|admin-key))(?:\s+|=)([^\s'\"`,;}\]]+|'[^']*'|\"[^\"]*\")"
)
_Launch = tuple[Model, list[str], Path]


def _sanitize_log_line(line: str, configured_secrets: tuple[str, ...]) -> str:
    cleaned = _ANSI_RE.sub("", line)
    cleaned = _CTRL_RE.sub("", cleaned)
    for secret in configured_secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _SECRET_ENV_RE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _SECRET_FLAG_RE.sub(r"\1 [REDACTED]", cleaned)
    return cleaned


def unverified(status: Model) -> bool:
    """Distinguish a lost ownership record from an explicitly configured external server."""
    return status["state"] == "external" and bool(status["error"])


def _private_dir(path: Path) -> Path:
    if path.is_symlink():
        raise ProcessError("Console data directories must not be symlinks")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ProcessError("Use a private data directory owned by the Console user")
    return path


def _key(model: Model) -> str:
    return str(model["path"] or model["id"])


def _presets(db: sqlite3.Connection, key: str | None = None) -> dict[str, list[Model]]:
    rows = db.execute(
        "SELECT model, name, options FROM presets"
        + (" WHERE model=?" if key is not None else "")
        + " ORDER BY model, name COLLATE NOCASE, name",
        (key,) if key is not None else (),
    )
    presets: dict[str, list[Model]] = {}
    try:
        for model, name, raw in rows:
            presets.setdefault(model, []).append({"name": name, "options": json.loads(raw)})
        return presets
    except (ValueError, RecursionError) as exc:
        raise ProcessError("Cannot read saved launch presets", 503) from exc


def _read_owner(raw: str) -> Model | None:
    owner = json.loads(raw)
    if owner is None:
        return None
    if (
        not isinstance(owner, dict)
        or owner["state"] not in ("loading", "running", "stopping")
        or not isinstance(owner["model"]["id"], str)
        or type(owner["model"]["dry_run"]) is not bool
        or not isinstance(owner["model"]["options"], dict)
        or not isinstance(owner["binary"], str)
        or not isinstance(owner["host"], str)
        or type(owner["port"]) is not int
    ):
        raise ValueError("Invalid process record")
    if owner.get("tail"):
        owner["tail"] = uuid.UUID(str(owner["tail"])).hex
    timeout = owner["model"]["options"].get("shutdown_timeout_ms", 5000)
    if type(timeout) is not int or not 0 <= timeout <= 600000:
        raise ValueError("Invalid shutdown timeout")
    return owner


def _discard_empty(path: Path) -> None:
    try:
        if path.parent.is_symlink():
            return
        info = path.lstat()
        if stat.S_ISREG(info.st_mode) and info.st_size == 0 and info.st_nlink == 1:
            path.unlink()
    except OSError:
        # Failure to clean up an empty trace must not hide the child's exit.
        pass


class ProcessManager:
    def __init__(
        self,
        *,
        data_dir: Path,
        binary: Path | None,
        engine_url: str,
        engine_bind_host: str | None = None,
        engine_cors_origin: str = "",
        engine_log: Path | None = None,
        idle_gpu_context: str | None = None,
        model_roots: Sequence[Path] = (),
        api_key: str = "",
        admin_key: str = "",
        allow_dry_run: bool = False,
        gpu_index: int | None = 0,
    ) -> None:
        if gpu_index is not None and (type(gpu_index) is not int or gpu_index < 0):
            raise ProcessError("GPU index must be non-negative")
        self._gpu_index = 0 if gpu_index is None else gpu_index
        self._roots = tuple(Path(root).expanduser().resolve() for root in model_roots)
        self._dir = Path(data_dir).expanduser().resolve()
        if any(self._dir.is_relative_to(root) for root in (*self._roots, Path("/var/models"))):
            raise ProcessError("Console data must be outside model directories")
        self._binary = Path(binary).expanduser().resolve() if binary is not None else None
        self._allow_dry_run = allow_dry_run
        self._api_key = api_key
        self._admin_key = admin_key
        parsed = urlsplit(engine_url)
        self._host = "127.0.0.1" if parsed.hostname == "localhost" else str(parsed.hostname)
        self._bind_host = self._host if engine_bind_host is None else engine_bind_host
        self._port = parsed.port if parsed.port is not None else 80
        if binary is not None and (
            parsed.scheme != "http"
            or self._host not in ("127.0.0.1", "::1")
            or not self._port
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ProcessError("Management requires a loopback engine URL")
        if binary is None and (
            engine_bind_host is not None or engine_cors_origin or engine_log or idle_gpu_context
        ):
            raise ProcessError("Engine launch settings require --server-bin")
        if self._bind_host != self._host and (self._host, self._bind_host) != (
            "127.0.0.1",
            "0.0.0.0",
        ):
            raise ProcessError("Engine bind address must serve the configured loopback URL")
        if engine_cors_origin not in ("", "*"):
            raise ProcessError("Engine CORS must be disabled or explicitly set to '*'")
        self._cors_origin = engine_cors_origin
        self._log = None
        if engine_log is not None:
            path = engine_log.expanduser()
            parent = path.parent.resolve()
            if path.suffix != ".log" or any(
                parent.is_relative_to(root) for root in (*self._roots, Path("/var/models"))
            ):
                raise ProcessError("Use a private .log file outside model directories")
            self._log = parent / path.name
        if idle_gpu_context is not None:
            linux.validate_idle_context(idle_gpu_context)
        self._idle_context = idle_gpu_context

        self._busy = threading.Lock()
        self._snapshot = threading.RLock()
        self._recovering = False
        self._state = "external" if binary is None else "stopped"
        self._error: str | None = None
        self._target: str | None = None
        self._progress: str | None = None
        self._operation_start = 0
        self._owner: Model | None = None
        self._last_good: Model | None = None
        self._child: subprocess.Popen[bytes] | None = None
        if binary is None:
            return
        _private_dir(self._dir)
        self._runtime = _private_dir(self._dir / "runtime")
        self._tails = _private_dir(self._dir / "tails")
        self._db = self._dir / "process.sqlite3"
        # Closing a separate descriptor on an existing database can drop SQLite's process locks.
        try:
            db_info = self._db.lstat()
        except FileNotFoundError:
            flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
            try:
                os.close(os.open(self._db, flags, 0o600))
            except FileExistsError:
                pass
            db_info = self._db.lstat()
        if (
            not stat.S_ISREG(db_info.st_mode)
            or db_info.st_nlink != 1
            or db_info.st_uid != os.geteuid()
            or db_info.st_mode & 0o077
        ):
            raise ProcessError("Expected a private process database", 503)
        with closing(self._connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS settings (model TEXT PRIMARY KEY, options TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS presets (
                    model TEXT NOT NULL, name TEXT NOT NULL, options TEXT NOT NULL,
                    PRIMARY KEY(model, name)
                );
                CREATE TABLE IF NOT EXISTS lifecycle (id INTEGER PRIMARY KEY, current TEXT, last_good TEXT);
            """)
        self._load()

    def _connect(self) -> sqlite3.Connection:
        _private_dir(self._dir)
        check_database_files(self._db)
        return sqlite3.connect(self._db, timeout=2.0)

    def _load(self) -> None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT current, last_good FROM lifecycle WHERE id=1").fetchone()
        with self._snapshot:
            try:
                self._owner = _read_owner(row[0]) if row else None
            except (KeyError, TypeError, ValueError, RecursionError):
                self._owner = self._last_good = None
                self._state = "external"
                self._error = "Cannot verify the saved process record"
                return
            try:
                self._last_good = json.loads(row[1]) if row else None
                if self._last_good is not None:
                    if not isinstance(self._last_good["options"], dict) or not all(
                        isinstance(self._last_good[key], str)
                        for key in ("id", "path", "architecture")
                    ):
                        raise ValueError
            except (KeyError, TypeError, ValueError, RecursionError):
                # Damaged launch settings cannot be restored, but a verified
                # running child must still be stoppable.
                self._last_good = None
            if self._owner:
                self._state = self._owner["state"]
                self._error = None
            elif self._state != "failed":
                self._state = "stopped"
                self._error = None
            self._observe()

    def _persist(self) -> None:
        self._write(self._owner, self._last_good)

    def _write(self, owner: Model | None, last_good: Model | None) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO lifecycle VALUES(1,?,?)",
                (json.dumps(owner), json.dumps(last_good)),
            )

    def _mark_running(self, owner: Model) -> None:
        ready: Model = dict(owner, state="running")
        self._write(ready, ready["model"])
        with self._snapshot:
            self._owner = ready
            self._last_good = ready["model"]
            self._state = "running"
            self._error = None

    def _observe(self) -> None:
        """Called with _snapshot held, never during an in-progress launch or shutdown."""
        if self._child:
            self._child.poll()
        owner = self._owner
        if not owner:
            return
        check = linux.identity(owner)
        if check == "gone":
            if owner.get("tail"):
                _discard_empty(self._tails / (uuid.UUID(owner["tail"]).hex + ".json"))
            self._owner = None
            expected = owner["state"] == "stopping"
            self._state = "stopped" if expected else "failed"
            self._error = None if expected else "Managed process exited unexpectedly"
        elif (
            check != "owned"
            or owner["binary"] != str(self._binary)
            or (owner["host"], owner["port"]) != (self._bind_host, self._port)
        ):
            self._state = "external"
            self._error = "Cannot verify ownership of the previous process"
        elif self._state == "external":
            # A temporary /proc read failure can clear on the next sample.
            self._state = owner["state"]
            self._error = None

    def _recover_loading(self, owner: Model) -> None:
        """A restarted Console must check readiness before publishing a successful launch."""
        try:
            if not linux.owns_listener(owner["pid"], self._bind_host, self._port):
                return
            if not self._ready(owner):
                return
            # A stop or switch may have completed during the HTTP probes.
            with self._control():
                if self._owner == owner and self._state == "loading":
                    self._mark_running(owner)
        except (ProcessError, OSError, sqlite3.Error):
            with self._snapshot:
                if self._owner == owner and self._state == "loading" and not self._busy.locked():
                    self._error = "Cannot confirm engine readiness after Console restart"
        finally:
            with self._snapshot:
                self._recovering = False

    def status(self) -> Model:
        """Return a snapshot without waiting on a process operation or HTTP probe."""
        with self._snapshot:
            if not self._busy.locked():
                self._observe()
                if self._state == "loading" and self._owner and not self._recovering:
                    self._recovering = True
                    threading.Thread(
                        target=self._recover_loading, args=(self._owner,), daemon=True
                    ).start()
            state = self._state
            if (
                self._binary
                and not self._owner
                and not self._busy.locked()
                and not linux.port_free(self._bind_host, self._port)
            ):
                state = "external"
            owner = self._owner if state != "external" else None
            progress = self._progress
            return {
                "managed": state != "external",
                "state": state,
                "model_id": owner["model"]["id"] if owner else None,
                "target_model_id": self._target,
                "last_good_model_id": self._last_good["id"] if self._last_good else None,
                "pid": owner["pid"] if owner else None,
                "dry_run": bool(owner and owner["model"]["dry_run"]),
                "error": self._error,
                "progress": progress,
                "elapsed_ms": (monotonic_ns() - self._operation_start) // 1_000_000
                if progress
                else None,
            }

    def _catalog(
        self, *, include_presets: bool = False
    ) -> tuple[dict[str, Model], dict[str, Model]]:
        try:
            models, drafts = discover(self._roots, self._allow_dry_run)
            profiles: dict[str, str] = {}
            presets: dict[str, list[Model]] = {}
            if self._binary:
                with closing(self._connect()) as db:
                    db.execute("BEGIN")
                    profiles = dict(db.execute("SELECT model, options FROM settings"))
                    if include_presets:
                        presets = _presets(db)
            for model in models.values():
                key = _key(model)
                model["options"] = json.loads(profiles.get(key, "{}"))
                # Keep presets out of the launch profile used to locate runtime overrides.
                if include_presets:
                    model["presets"] = presets.get(key, [])
            return models, drafts
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise ProcessError("Cannot read the model catalog or launch settings", 503) from exc

    def models(self) -> Model:
        models, drafts = self._catalog(include_presets=True)
        items = []
        for model in models.values():
            entry = dict(model)
            if entry.get("available"):
                entry["capabilities"] = capabilities(entry["architecture"])
            items.append(entry)
        return {
            "process": self.status(),
            "models": items,
            "drafts": list(drafts.values()),
        }

    def tail_log(self, max_bytes: int = 32768) -> Model:
        """Read a bounded, sanitized tail of the configured engine log file."""
        if self._log is None:
            return {"enabled": False, "lines": [], "truncated": False}
        limit = max(1, min(int(max_bytes), _LOG_TAIL_MAX_BYTES))
        try:
            directory = os.open(self._log.parent, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                if os.readlink(f"/proc/self/fd/{directory}") != str(self._log.parent):
                    raise ProcessError("Cannot verify the engine log directory", 503)
                fd = os.open(
                    self._log.name,
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=directory,
                )
            finally:
                os.close(directory)
        except FileNotFoundError:
            return {"enabled": True, "lines": [], "truncated": False}
        except OSError as exc:
            raise ProcessError("Cannot open the configured engine log", 503) from exc

        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) != 0o600
            ):
                os.close(fd)
                raise ProcessError(
                    "Use a private engine log owned by the Console user (mode 0600)"
                )
            size = info.st_size
            truncated = size > limit
            offset = max(0, size - limit)
            with os.fdopen(fd, "rb") as stream:
                if offset > 0:
                    stream.seek(offset - 1)
                    raw = stream.read(limit + 1)
                    starts_at_line = raw[:1] == b"\n"
                    raw = raw[1:]
                else:
                    starts_at_line = True
                    raw = stream.read(limit)
        except ProcessError:
            raise
        except OSError as exc:
            raise ProcessError("Cannot read the configured engine log", 503) from exc

        text = raw.decode("utf-8", errors="replace")
        if truncated and not starts_at_line and "\n" in text:
            text = text.split("\n", 1)[1]
        configured = (self._api_key, self._admin_key)
        lines = [_sanitize_log_line(line, configured) for line in text.splitlines()]
        return {"enabled": True, "lines": lines, "truncated": truncated}

    @contextmanager
    def _control(self) -> Iterator[None]:
        if self._binary is None:
            raise ProcessError("This instance is managed externally", 409)
        if not self._busy.acquire(blocking=False):
            raise ProcessError("Another process operation is running", 409)
        try:
            _private_dir(self._dir)
            with linux.exclusive_lock(self._dir / "process.lock"):
                self._load()
                if self._state == "external" or (
                    self._owner is None and not linux.port_free(self._bind_host, self._port)
                ):
                    raise ProcessError("A process outside Console controls this endpoint", 409)
                yield
        except BlockingIOError as exc:
            raise ProcessError("Another process operation is running", 409) from exc
        except (OSError, sqlite3.Error) as exc:
            raise ProcessError("Cannot access process state or start the engine", 503) from exc
        finally:
            with self._snapshot:
                self._target = self._progress = None
            self._busy.release()

    def save(self, payload: Model) -> Model:
        if not isinstance(payload, dict) or set(payload) - {"expected_options"} != {
            "id",
            "options",
        }:
            raise ProcessError("Expected a model ID and launch options")
        with self._control():
            models, drafts = self._catalog()
            model_id = payload["id"]
            if not isinstance(model_id, str) or model_id not in models:
                raise ProcessError("Unknown model ID", 404)
            model = models[model_id]
            if "expected_options" in payload and model["options"] != payload["expected_options"]:
                raise ProcessError("Launch options changed. Refresh Models and retry.", 409)
            options = payload["options"]
            launch_flags(model, options, drafts)
            with closing(self._connect()) as db, db:
                db.execute(
                    "INSERT OR REPLACE INTO settings VALUES(?,?)",
                    (_key(model), json.dumps(options, sort_keys=True)),
                )
            return dict(model, options=options)

    def preset(self, payload: Model, *, delete: bool = False) -> Model:
        """Edit a named copy without changing the model's next launch."""
        raw_name = payload.get("name")
        if (
            not isinstance(raw_name, str)
            or not raw_name.isprintable()
            or not 1 <= len(raw_name.strip()) <= 48
        ):
            raise ProcessError("Use a preset name with 1 to 48 printable characters")
        name = raw_name.strip()
        with self._control():
            models, drafts = self._catalog()
            model_id = payload.get("id")
            if not isinstance(model_id, str) or model_id not in models:
                raise ProcessError("Unknown model ID", 404)
            model = models[model_id]
            key = _key(model)
            options = payload.get("options")
            if not delete:
                if not isinstance(options, dict):
                    raise ProcessError("Expected launch options")
                launch_flags(model, options, drafts)
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                saved = {p["name"]: p["options"] for p in _presets(db, key).get(key, [])}
                if "expected_options" in payload and saved.get(name) != payload["expected_options"]:
                    raise ProcessError("Launch preset changed. Refresh Models and retry.", 409)
                if delete:
                    if name not in saved:
                        raise ProcessError("Unknown launch preset", 404)
                    db.execute("DELETE FROM presets WHERE model=? AND name=?", (key, name))
                else:
                    if name not in saved and len(saved) >= _PRESET_LIMIT:
                        raise ProcessError("Each model supports up to 32 launch presets")
                    db.execute(
                        "INSERT OR REPLACE INTO presets VALUES(?,?,?)",
                        (key, name, json.dumps(options, sort_keys=True)),
                    )
                return {"presets": _presets(db, key).get(key, [])}

    def _runtime_file(self, model: Model, cors: str) -> Path:
        # Each launch profile has its own saved overrides, including when restoring.
        profile = json.dumps(model, sort_keys=True).encode()
        if cors:
            profile += b"\0cors=" + cors.encode()
        return self._runtime / (hashlib.sha256(profile).hexdigest() + ".json")

    def _prepare(self, model_id: str | None, restore: bool) -> _Launch:
        binary = self._binary
        if not binary or not binary.is_file() or not os.access(binary, os.X_OK):
            raise ProcessError("The configured q4_serve executable is unavailable", 503)
        linux.check_pidfds()
        if self._admin_key and (
            self._admin_key == self._api_key or any(c.isspace() for c in self._admin_key)
        ):
            raise ProcessError("Use a separate admin key without whitespace")
        models, drafts = self._catalog()
        if restore:
            if not self._last_good:
                raise ProcessError("No successful launch is available to restore", 409)
            model_id = self._last_good["id"]
        if not isinstance(model_id, str) or model_id not in models:
            raise ProcessError("Unknown model ID", 404)
        model = models[model_id]
        if restore and self._last_good:
            if (
                _key(model) != _key(self._last_good)
                or model["architecture"] != self._last_good["architecture"]
            ):
                raise ProcessError("Original checkpoint unavailable", 409)
            model["options"] = self._last_good["options"]
        flags = launch_flags(model, model["options"], drafts)
        _private_dir(self._runtime)
        _private_dir(self._tails)
        runtime = self._runtime_file(model, self._cors_origin)
        if runtime.is_symlink() or (
            runtime.exists() and (not runtime.is_file() or runtime.stat().st_nlink != 1)
        ):
            raise ProcessError("Unsafe runtime configuration path")
        args = [
            str(binary),
            "--host",
            self._bind_host,
            "--port",
            str(self._port),
            "--cors-origin",
            self._cors_origin,
        ]
        return model, args + flags, runtime

    def _get(self, route: str, owner: Model) -> Model:
        conn = http.client.HTTPConnection(self._host, self._port, timeout=1.0)
        try:
            conn.connect()
            # The original listener could have exited since the previous probe.
            # Verify again after connect and before any authenticated request.
            if linux.identity(owner) != "owned" or not linux.owns_listener(
                owner["pid"], self._bind_host, self._port
            ):
                raise ProcessError("Cannot verify engine ownership", 409)
            headers = {}
            if route == "/admin/config":
                headers["Authorization"] = "Bearer " + self._admin_key
            elif self._api_key and route != "/ready":
                headers["Authorization"] = "Bearer " + self._api_key
            conn.request("GET", route, headers=headers)
            response = conn.getresponse()
            if response.status == 200:
                body = json.loads(response.read(65536))
                if isinstance(body, dict):
                    return body
        except (OSError, http.client.HTTPException, ValueError):
            pass
        finally:
            conn.close()
        return {}

    def _ready(self, owner: Model) -> bool:
        ready = self._get("/ready", owner)
        if ready.get("status") != "ready":
            return False
        if ready.get("model") != owner["model"]["id"]:
            raise ProcessError("Cannot verify the served model ID", 503)
        models = self._get("/v1/models", owner).get("data")
        if not isinstance(models, list) or not any(
            isinstance(item, dict) and item.get("id") == owner["model"]["id"] for item in models
        ):
            raise ProcessError("Cannot verify the served model ID", 503)
        return True

    def _wait_ready(self, child: subprocess.Popen[bytes], owner: Model) -> None:
        deadline = time.monotonic() + _START_TIMEOUT
        while time.monotonic() < deadline:
            code = child.poll()
            if code is not None:
                reason = {
                    1: "Model loading or binding failed",
                    2: "Engine rejected launch settings",
                }
                raise ProcessError(
                    reason.get(code, "Engine exited during startup") + f" (exit {code})", 503
                )
            if linux.owns_listener(child.pid, self._bind_host, self._port):
                if linux.identity(owner) != "owned":
                    raise ProcessError("Cannot verify engine ownership", 409)
                self._progress = "checking_ready"
                if self._ready(owner) and child.poll() is None:
                    return
            time.sleep(0.15)
        raise ProcessError("Engine did not become ready before the startup timeout", 504)

    @contextmanager
    def _output(self) -> Iterator[int]:
        if self._log is None:
            yield subprocess.DEVNULL
            return
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
        try:
            # A directory replaced after configuration must never redirect engine output.
            directory = os.open(self._log.parent, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                if os.readlink(f"/proc/self/fd/{directory}") != str(self._log.parent):
                    raise ProcessError("Cannot verify the engine log directory", 503)
                fd = os.open(self._log.name, flags, 0o600, dir_fd=directory)
            finally:
                os.close(directory)
        except OSError as exc:
            raise ProcessError("Cannot open the configured engine log", 503) from exc
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
            ):
                raise ProcessError("Use a private engine log owned by the Console user (mode 0600)")
            yield fd
        finally:
            os.close(fd)

    def _spawn(self, model: Model, args: list[str], runtime: Path, output: int) -> None:
        self._state = "starting"
        env = {
            key: os.environ[key]
            for key in (
                "PATH",
                "HOME",
                "LANG",
                "TZ",
                "LD_LIBRARY_PATH",
                "CUDA_VISIBLE_DEVICES",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "CUDA_MODULE_LOADING",
            )
            if key in os.environ
        }
        marker = uuid.uuid4().hex
        env.update(
            Q4_API_KEY=self._api_key,
            Q4_ADMIN_KEY=self._admin_key,
            Q4_CONSOLE_OWNER=marker,
            Q4_RUNTIME_CONFIG=str(runtime),
        )
        if model["dry_run"]:
            env["CUDA_VISIBLE_DEVICES"] = ""
        elif self._gpu_index != 0:
            env["CUDA_VISIBLE_DEVICES"] = str(self._gpu_index)
        tail_id = uuid.uuid4().hex if self._admin_key else ""
        tail = self._tails / (tail_id + ".json")
        self._progress = "spawning" if model["dry_run"] else "waiting_gpu"
        lease = (
            linux.gpu_lease(model["dry_run"], self._idle_context)
            if self._gpu_index == 0
            else linux.gpu_lease(model["dry_run"], self._idle_context, self._gpu_index)
        )
        with lease as fds:
            self._progress = "spawning"
            if not linux.port_free(self._bind_host, self._port):
                raise ProcessError("Engine port is occupied", 409)
            if tail_id:
                fd = os.open(tail, os.O_EXCL | os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                env["Q4_REQUEST_TRACE_FD"] = str(fd)
                fds += (fd,)
            try:
                child = subprocess.Popen(
                    args,
                    cwd=self._dir,
                    env=env,
                    pass_fds=fds,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=output,
                )
            except (OSError, ValueError):
                if tail_id:
                    _discard_empty(tail)
                raise
            finally:
                if tail_id:
                    os.close(fd)
        self._child = child
        try:
            owner = linux.ownership_record(child.pid, Path(args[0]), marker)
            owner.update(
                model=model,
                state="loading",
                binary=args[0],
                host=self._bind_host,
                port=self._port,
                tail=tail_id,
                cors_origin=self._cors_origin,
            )
            with self._snapshot:
                self._owner = owner
                self._state = "loading"
                self._progress = "loading"
            self._persist()
            self._wait_ready(child, owner)
            self._mark_running(owner)
        except Exception:
            # This direct child is still pinned by Popen until poll/wait reaps it.
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=_STOP_TIMEOUT)
                except subprocess.TimeoutExpired as exc:
                    self._state = "stopping"
                    if self._owner:
                        self._owner["state"] = "stopping"
                        self._persist()
                    raise ProcessError(
                        "Engine is still stopping after startup failed", 504
                    ) from exc
            if tail_id:
                _discard_empty(tail)
            self._owner = None
            self._persist()
            raise

    def _stop(self) -> None:
        owner = self._owner
        if not owner:
            raise ProcessError("No managed process to stop", 409)
        self._progress = "stopping"
        linux.terminate(owner)
        self._state = owner["state"] = "stopping"
        self._persist()
        timeout = owner["model"]["options"].get("shutdown_timeout_ms", 5000) / 1000
        deadline = time.monotonic() + max(timeout + 5, _STOP_TIMEOUT)
        while linux.identity(owner) != "gone":
            if time.monotonic() >= deadline:
                raise ProcessError("Still waiting for the managed process to exit", 504)
            time.sleep(0.1)
        # Linux can report a zombie before a nonblocking wait can reap it.
        child = self._child
        if child is not None and child.pid == owner["pid"]:
            try:
                child.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as exc:
                raise ProcessError("Still waiting for the managed process to exit", 504) from exc
        if owner.get("tail"):
            _discard_empty(self._tails / (uuid.UUID(owner["tail"]).hex + ".json"))
        with self._snapshot:
            self._owner = None
            self._state = "stopped"
        self._persist()

    def _plan(self, action: str, model_id: str | None) -> _Launch | None:
        if action not in ("start", "stop", "switch", "restart", "restore"):
            raise ProcessError("Unknown process action")
        if action in ("switch", "restart", "stop"):
            if not self._owner:
                raise ProcessError("No managed process is running", 409)
            if self._state == "stopping" and action != "stop":
                raise ProcessError("The managed process is still stopping", 409)
            current_id = self._owner["model"]["id"]
            if action in ("restart", "stop") and model_id not in (None, current_id):
                raise ProcessError("The selected model is no longer running", 409)
            if action == "stop":
                return None
            if action == "restart":
                model_id = current_id
        elif self._owner:
            raise ProcessError("A managed process is already running", 409)
        return self._prepare(model_id, action == "restore")

    def _preview(self, action: str, plan: _Launch | None) -> Model:
        """Read the running instance and the selected launch under the same process lock."""
        owner = self._owner
        config: Model = {}
        current: Model | None = None
        current_overrides: list[str] = []
        if owner and self._admin_key and self._state == "running":
            model = owner["model"]
            config = self._get("/admin/config", owner)
            if config.get("model_id") == model["id"] and isinstance(config.get("settings"), dict):
                current = dict(config["settings"])
                current["max_connections"] = 128
                if model.get("architecture") == QWEN:
                    current["mtp_depth"] = 0
                for key in LAUNCH_ONLY:
                    if key in model["options"]:
                        current[key] = model["options"][key]
                # A corrupt old file must never prevent stopping the process or
                # switching to a working profile.
                try:
                    cors = owner.get("cors_origin", self._cors_origin)
                    if cors in ("", "*") and model.get("architecture"):
                        runtime = self._runtime_file(model, cors)
                        current_overrides = override_keys(runtime, model)
                except ProcessError:
                    pass
                if "max_kv_pages" in current_overrides:
                    current.pop("gpu_memory_utilization", None)
        if plan:
            target, flags, runtime = plan
            settings, overrides, automatic = launch_values(target, runtime, self._cors_origin)
        else:
            # Only a stop request has no new launch configuration.
            assert owner is not None
            target, flags = owner["model"], []
            settings, overrides, automatic = {}, [], []
        result: Model = {
            "pid": owner["pid"] if owner else None,
            "model_id": target["id"],
            "path": target.get("path", ""),
            "architecture": target.get("architecture"),
            "dry_run": target["dry_run"],
            "run_id": config.get("run_id"),
            "revision": config.get("revision"),
            "current": current,
            "current_overrides": current_overrides,
            "next": settings,
            "overrides": overrides,
            "automatic": automatic,
        }
        # Bind the confirmation to the process identity even without admin access.
        # Include the launch flags so a different draft path also invalidates it.
        identity = owner["marker"] if owner else None
        binding = [action, identity, target, flags, result]
        result["confirmation"] = hashlib.sha256(
            json.dumps(binding, sort_keys=True).encode()
        ).hexdigest()
        return result

    def preview(self, action: str, model_id: str | None = None) -> Model:
        with self._control():
            return self._preview(action, self._plan(action, model_id))

    def action(
        self, action: str, model_id: str | None = None, confirmation: str | None = None
    ) -> Model:
        with self._control(), ExitStack() as stack:
            with self._snapshot:
                self._operation_start = monotonic_ns()
                self._progress = "preparing"
            plan = self._plan(action, model_id)
            if (
                confirmation is not None
                and confirmation != self._preview(action, plan)["confirmation"]
            ):
                raise ProcessError("Instance or launch settings changed. Preview again.", 409)
            if plan:
                output = stack.enter_context(self._output())
                self._target = plan[0]["id"]
            self._error = None
            if self._owner:
                self._stop()
            if plan:
                try:
                    self._spawn(*plan, output)
                except (ProcessError, OSError, sqlite3.Error) as exc:
                    if self._state != "stopping":
                        self._state = "failed"
                    self._error = (
                        str(exc) if isinstance(exc, ProcessError) else "Unable to start the engine"
                    )
                    raise
            self._target = self._progress = None
            return self.status()
