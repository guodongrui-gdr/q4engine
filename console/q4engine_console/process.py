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
import sqlite3
import stat
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from . import process_linux as linux
from .history import check_database_files
from .process_models import Model, ProcessError, discover, launch_flags

_START_TIMEOUT = 600.0
_STOP_TIMEOUT = 30.0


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
    ) -> None:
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
        self._owner: Model | None = None
        self._last_good: Model | None = None
        self._child: subprocess.Popen[bytes] | None = None
        if binary is None:
            return
        _private_dir(self._dir)
        self._runtime = _private_dir(self._dir / "runtime")
        self._tails = _private_dir(self._dir / "tails")
        self._db = self._dir / "process.sqlite3"
        os.close(os.open(self._db, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600))
        with closing(self._connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS settings (model TEXT PRIMARY KEY, options TEXT NOT NULL);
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
            return {
                "managed": state != "external",
                "state": state,
                "model_id": owner["model"]["id"] if owner else None,
                "target_model_id": self._target,
                "last_good_model_id": self._last_good["id"] if self._last_good else None,
                "pid": owner["pid"] if owner else None,
                "dry_run": bool(owner and owner["model"]["dry_run"]),
                "error": self._error,
            }

    def _catalog(self) -> tuple[dict[str, Model], dict[str, Model]]:
        try:
            models, drafts = discover(self._roots, self._allow_dry_run)
            profiles: dict[str, str] = {}
            if self._binary:
                with closing(self._connect()) as db:
                    profiles = dict(db.execute("SELECT model, options FROM settings"))
            for model in models.values():
                model["options"] = json.loads(profiles.get(_key(model), "{}"))
            return models, drafts
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise ProcessError("Cannot read the model catalog or launch settings", 503) from exc

    def models(self) -> Model:
        models, drafts = self._catalog()
        return {
            "process": self.status(),
            "models": list(models.values()),
            "drafts": list(drafts.values()),
        }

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
            self._target = None
            self._busy.release()

    def save(self, payload: Model) -> Model:
        if not isinstance(payload, dict) or set(payload) != {"id", "options"}:
            raise ProcessError("Expected a model ID and launch options")
        with self._control():
            models, drafts = self._catalog()
            model_id = payload["id"]
            if not isinstance(model_id, str) or model_id not in models:
                raise ProcessError("Unknown model ID", 404)
            model = models[model_id]
            options = payload["options"]
            launch_flags(model, options, drafts)
            with closing(self._connect()) as db, db:
                db.execute(
                    "INSERT OR REPLACE INTO settings VALUES(?,?)",
                    (_key(model), json.dumps(options, sort_keys=True)),
                )
            return dict(model, options=options)

    def _prepare(self, model_id: str | None, restore: bool) -> tuple[Model, list[str], Path]:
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
        # Reusing a previous hot override for a new launch profile could silently
        # defeat the operator's requested change. Return to it when restoring.
        profile = json.dumps(model, sort_keys=True).encode()
        if self._cors_origin:
            profile += b"\0cors=" + self._cors_origin.encode()
        runtime = self._runtime / (hashlib.sha256(profile).hexdigest() + ".json")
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
            if self._api_key and route != "/ready":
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
        tail_id = uuid.uuid4().hex if self._admin_key else ""
        tail = self._tails / (tail_id + ".json")
        with linux.gpu_lease(model["dry_run"], self._idle_context) as fds:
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
            )
            with self._snapshot:
                self._owner = owner
                self._state = "loading"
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

    def action(self, action: str, model_id: str | None = None) -> Model:
        if action not in ("start", "stop", "switch", "restart", "restore"):
            raise ProcessError("Unknown process action")
        with self._control(), ExitStack() as stack:
            if action in ("switch", "restart", "stop"):
                if not self._owner:
                    raise ProcessError("No managed process is running", 409)
                if self._state == "stopping" and action != "stop":
                    raise ProcessError("The managed process is still stopping", 409)
                current_id = self._owner["model"]["id"]
                if action in ("restart", "stop") and model_id not in (None, current_id):
                    raise ProcessError("The selected model is no longer running", 409)
                if action == "restart":
                    model_id = current_id
            elif self._owner:
                raise ProcessError("A managed process is already running", 409)
            if action != "stop":
                model, args, runtime = self._prepare(model_id, action == "restore")
                output = stack.enter_context(self._output())
                self._target = model["id"]
            self._error = None
            if self._owner:
                self._stop()
            if action != "stop":
                try:
                    self._spawn(model, args, runtime, output)
                except (ProcessError, OSError, sqlite3.Error) as exc:
                    if self._state != "stopping":
                        self._state = "failed"
                    self._error = (
                        str(exc) if isinstance(exc, ProcessError) else "Unable to start the engine"
                    )
                    raise
            self._target = None
            return self.status()
