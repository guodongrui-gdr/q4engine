"""Exercise managed q4_serve processes on ephemeral ports with CUDA hidden."""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from q4engine_console import process, process_linux
from q4engine_console.process import ProcessError, ProcessManager

ROOT = Path(__file__).resolve().parents[2]
BINARY = Path(
    os.environ.get("Q4_TEST_SERVE_BIN", ROOT / os.environ.get("Q4_BUILD_DIR", "build") / "q4_serve")
)
MODEL = "dry-run-qwen4"


def _endpoint(host: str = "127.0.0.1") -> str:
    with socket.socket(socket.AF_INET6 if host == "::1" else socket.AF_INET) as sock:
        sock.bind((host, 0))
        port = sock.getsockname()[1]
        return f"http://[{host}]:{port}" if host == "::1" else f"http://{host}:{port}"


@pytest.fixture
def settings(tmp_path: Path) -> dict[str, Any]:
    return dict(
        data_dir=tmp_path / "state",
        binary=BINARY,
        engine_url=_endpoint(),
        api_key="inference-unit-secret",
        admin_key="admin-unit-secret",
        allow_dry_run=True,
    )


@pytest.fixture
def manager(settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Iterator[ProcessManager]:
    if not BINARY.is_file():
        pytest.skip("Build q4_serve for Console integration tests")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(process_linux, "_gpu_idle", lambda ctx: pytest.fail("Unexpected GPU query"))
    monkeypatch.setattr(process, "_START_TIMEOUT", 10)
    instance = ProcessManager(**settings)
    try:
        yield instance
    finally:
        if instance.status()["pid"]:
            instance.action("stop")


def _admin(
    settings: dict[str, Any], route: str = "/admin/config", patch: dict[str, Any] | None = None
) -> dict[str, Any]:
    with httpx.Client(
        base_url=settings["engine_url"],
        trust_env=False,
        headers={"Authorization": f"Bearer {settings['admin_key']}"},
    ) as client:
        response = client.get(route) if patch is None else client.post(route, json=patch)
        response.raise_for_status()
        return dict(response.json())


def test_managed_switch_and_restart(
    manager: ProcessManager, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("Q4_MODEL_DIR", "/unused")
    monkeypatch.setenv("Q4_DFLASH_MODEL_DIR", "/unused")
    monkeypatch.setenv("Q4_CONSOLE_PASSWORD", "console-unit-secret")
    monkeypatch.setenv("Q4_REQUEST_TRACE_FD", "4444")
    options = {"max_batch_size": 4, "prewarm_graphs": False, "enable_mixed_batch": False}
    manager.save({"id": MODEL, "options": options})
    started = manager.action("start", MODEL)
    assert started["model_id"] == MODEL
    assert started["state"] == "running" and started["managed"] and started["dry_run"]
    cfg = _admin(settings)
    assert cfg["model_id"] == MODEL and cfg["dry_run"] and cfg["persistent"]
    assert cfg["settings"]["max_batch_size"] == 4
    assert not cfg["settings"]["enable_mixed_batch"]
    _admin(settings, "/admin/config/reload", {"temperature": 0.3})
    proc = Path("/proc", str(started["pid"]))
    env = (proc / "environ").read_bytes().split(b"\0")
    assert b"CUDA_VISIBLE_DEVICES=" in env
    assert not any(
        entry.startswith((b"Q4_MODEL_DIR=", b"Q4_DFLASH_MODEL_DIR=", b"Q4_CONSOLE_PASSWORD="))
        for entry in env
    )
    fd = int(next(line.split(b"=")[1] for line in env if line.startswith(b"Q4_REQUEST_TRACE_FD=")))
    assert 3 <= fd != 4444
    assert (proc / "fd" / str(fd)).resolve().parent == settings["data_dir"] / "tails"
    assert b"unit-secret" not in (proc / "cmdline").read_bytes()
    previous = started["pid"]
    for target in ("dry-run-muse", "dry-run-hy41", MODEL):
        current = manager.action("switch", target)
        assert current["model_id"] == target and current["last_good_model_id"] == target
        assert _admin(settings)["model_id"] == target
        assert previous != current["pid"] and not Path("/proc", str(previous)).exists()
        previous = current["pid"]
    assert _admin(settings)["settings"]["temperature"] == pytest.approx(0.3)
    manager.action("restart")
    assert manager.status()["pid"] != previous
    assert manager.action("stop")["state"] == "stopped"
    assert ProcessManager(**settings).models()["models"][0]["options"] == options
    for path in settings["data_dir"].rglob("*"):
        if path.is_file():
            assert b"unit-secret" not in path.read_bytes()


def test_recover_after_console_restart(manager: ProcessManager, settings: dict[str, Any]) -> None:
    current = manager.action("start", MODEL)
    rebooted = ProcessManager(**settings)
    assert rebooted.status() == current
    assert rebooted.action("stop")["state"] == "stopped"
    manager.status()  # reap the subprocess owned by this test interpreter
    assert not Path(f"/proc/{current['pid']}").exists()


def test_bind_address_is_separate_from_management_url(
    settings: dict[str, Any], manager: ProcessManager
) -> None:
    _, default, runtime = manager._prepare(MODEL, False)
    assert default[default.index("--host") + 1] == "127.0.0.1"
    assert default[default.index("--cors-origin") + 1] == ""
    managed = ProcessManager(**settings, engine_bind_host="0.0.0.0", engine_cors_origin="*")
    _, args, other_runtime = managed._prepare(MODEL, False)
    assert args[args.index("--host") + 1] == "0.0.0.0"
    assert args[args.index("--cors-origin") + 1] == "*"
    assert managed._host == "127.0.0.1"
    assert runtime != other_runtime
    for invalid in ("::1", "192.0.2.1", "", "example.com"):
        with pytest.raises(ProcessError, match="bind address"):
            ProcessManager(**settings, engine_bind_host=invalid)
    with pytest.raises(ProcessError, match="CORS"):
        ProcessManager(**settings, engine_cors_origin="*\r\nX-Other: true")
    with pytest.raises(ProcessError, match="server-bin"):
        ProcessManager(**dict(settings, binary=None), engine_bind_host="0.0.0.0")
    with pytest.raises(ProcessError, match="idle GPU context"):
        ProcessManager(**settings, idle_gpu_context="1")


def test_managed_logging_and_binding_recovery(
    settings: dict[str, Any], tmp_path: Path, manager: ProcessManager
) -> None:
    log = tmp_path / "engine.log"
    log.write_text("previous\n")
    log.chmod(0o600)
    configured = ProcessManager(**settings, engine_log=log, engine_cors_origin="*")
    configured.save({"id": MODEL, "options": {"log_format": "json"}})
    started = configured.action("start", MODEL)
    try:
        assert _admin(settings)["settings"]["cors_origin"] == "*"
        assert (Path("/proc") / str(started["pid"]) / "fd/2").resolve() == log
        assert ProcessManager(**settings, engine_cors_origin="*").status()["managed"]
        different = ProcessManager(**settings, engine_bind_host="0.0.0.0")
        assert different.status()["state"] == "external"
        with pytest.raises(ProcessError, match="outside Console"):
            different.action("stop")
        log.chmod(0o644)
        with pytest.raises(ProcessError, match="private engine log"):
            configured.action("restart")
        assert configured.status()["pid"] == started["pid"]
        log.chmod(0o600)
    finally:
        configured.action("stop")
    lines = log.read_text().splitlines()
    assert lines[0] == "previous" and len(lines) > 1
    for name in ("api_key", "admin_key"):
        assert settings[name] not in log.read_text()


def test_log_path_validation(settings: dict[str, Any], tmp_path: Path) -> None:
    for path in (tmp_path / "history.sqlite3", tmp_path / "weights" / "engine.log"):
        with pytest.raises(ProcessError, match="private .log"):
            ProcessManager(**settings, model_roots=[tmp_path / "weights"], engine_log=path)
    target = tmp_path / "target.log"
    target.touch(mode=0o600)
    link = tmp_path / "link.log"
    managed = ProcessManager(**settings, engine_log=link)
    link.symlink_to(target)
    with pytest.raises(ProcessError, match="Cannot open"), managed._output():
        pytest.fail("Symlink accepted")
    link.unlink()
    link.hardlink_to(target)
    with pytest.raises(ProcessError, match="private engine log"), managed._output():
        pytest.fail("Hard link accepted")
    link.unlink()
    with managed._output() as fd:
        os.write(fd, b"ok")
    assert link.read_bytes() == b"ok" and link.stat().st_mode & 0o777 == 0o600
    assert target.read_bytes() == b""


def test_replaced_log_directory_cannot_redirect_output(
    settings: dict[str, Any], tmp_path: Path
) -> None:
    logs = tmp_path / "logs"
    weights = tmp_path / "weights"
    logs.mkdir()
    weights.mkdir()
    managed = ProcessManager(**settings, model_roots=[weights], engine_log=logs / "engine.log")
    logs.rmdir()
    logs.symlink_to(weights, target_is_directory=True)
    with pytest.raises(ProcessError, match="Cannot open"), managed._output():
        pytest.fail("Replaced log directory accepted")
    assert not list(weights.iterdir())


@pytest.mark.parametrize("stop_during_probe", [False, True])
def test_console_restart_during_loading(
    manager: ProcessManager,
    settings: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    stop_during_probe: bool,
) -> None:
    original = manager.action("start", MODEL)
    # Simulate a Console exit just before readiness was committed to SQLite.
    with closing(sqlite3.connect(settings["data_dir"] / "process.sqlite3")) as db, db:
        owner = json.loads(db.execute("SELECT current FROM lifecycle").fetchone()[0])
        owner["state"] = "loading"
        db.execute("UPDATE lifecycle SET current=?, last_good='null'", (json.dumps(owner),))
    rebooted = ProcessManager(**settings)
    checked, resume = threading.Event(), threading.Event()
    verify = rebooted._ready

    def paused(owner: dict[str, Any]) -> bool:
        verified = verify(owner)
        checked.set()
        assert resume.wait(timeout=5)
        return verified

    monkeypatch.setattr(rebooted, "_ready", paused)
    try:
        assert rebooted.status()["state"] == "loading"
        assert checked.wait(timeout=5)
        assert rebooted.status()["last_good_model_id"] is None
        if stop_during_probe:
            assert rebooted.action("stop")["state"] == "stopped"
    finally:
        resume.set()
    deadline = time.monotonic() + 5
    while rebooted._recovering and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not rebooted._recovering
    persisted = ProcessManager(**settings).status()
    if stop_during_probe:
        assert persisted["state"] == "stopped" and persisted["pid"] is None
        assert persisted["last_good_model_id"] is None
    else:
        assert persisted == original


def test_transient_unreadable_identity(
    manager: ProcessManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = manager.action("start", MODEL)
    with monkeypatch.context() as patch:
        patch.setattr(process_linux, "identity", lambda owner: "foreign")
        assert manager.status()["state"] == "external"
        with pytest.raises(ProcessError, match="outside Console"):
            manager.action("stop")
    assert manager.status() == original


def test_corrupt_saved_identity_is_observation_only(
    manager: ProcessManager, settings: dict[str, Any]
) -> None:
    with closing(sqlite3.connect(settings["data_dir"] / "process.sqlite3")) as db, db:
        db.execute("INSERT INTO lifecycle VALUES(1, 'incomplete', 'null')")
    rebooted = ProcessManager(**settings)
    assert rebooted.status()["state"] == "external"
    with pytest.raises(ProcessError, match="outside Console"):
        rebooted.action("start", MODEL)


def test_corrupt_restore_config_does_not_prevent_stop(
    manager: ProcessManager, settings: dict[str, Any]
) -> None:
    original = manager.action("start", MODEL)
    with closing(sqlite3.connect(settings["data_dir"] / "process.sqlite3")) as db, db:
        db.execute("UPDATE lifecycle SET last_good='{}'")
    rebooted = ProcessManager(**settings)
    assert rebooted.status()["pid"] == original["pid"]
    assert rebooted.status()["last_good_model_id"] is None
    assert rebooted.action("stop")["state"] == "stopped"
    with pytest.raises(ProcessError, match="No successful launch"):
        rebooted.action("restore")


def test_changed_trace_directory_rejected_before_switch(
    manager: ProcessManager, settings: dict[str, Any], tmp_path: Path
) -> None:
    original = manager.action("start", MODEL)
    outside = tmp_path / "outside"
    outside.mkdir()
    tails = settings["data_dir"] / "tails"
    saved = tails.rename(tails.with_name("original"))
    try:
        tails.symlink_to(outside)
        with pytest.raises(ProcessError, match="symlinks"):
            manager.action("switch", "dry-run-muse")
        assert manager.status() == original
        assert not list(outside.iterdir())
    finally:
        tails.unlink()
        saved.rename(tails)


def test_start_timeout_reaps_child_and_releases_port(
    manager: ProcessManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(process, "_START_TIMEOUT", 0)
        with pytest.raises(ProcessError, match="startup timeout") as exc:
            manager.action("start", MODEL)
        assert exc.value.status_code == 504
    assert manager._child is not None and manager._child.poll() is not None
    assert manager.status()["state"] == "failed"
    assert manager.action("start", MODEL)["state"] == "running"


def test_credentials_withheld_if_listener_changes(
    settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with socket.socket() as outside:
        outside.bind(("127.0.0.1", 0))
        outside.listen()
        outside.settimeout(2)
        settings["engine_url"] = f"http://127.0.0.1:{outside.getsockname()[1]}"
        instance = ProcessManager(**settings)
        monkeypatch.setattr(process_linux, "identity", lambda owner: "owned")
        with pytest.raises(ProcessError, match="ownership"):
            instance._get("/v1/models", {"pid": 2**31 - 1})
        conn, _ = outside.accept()
        with conn:
            conn.settimeout(2)
            assert conn.recv(1024) == b""


def test_gpu_lease_survives_console_restart_and_crash(
    manager: ProcessManager, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise descriptor inheritance through q4_serve while keeping --dry-run
    # and CUDA_VISIBLE_DEVICES='' on the child. No NVIDIA utility is invoked.
    lock = settings["data_dir"] / "simulated-gpu.lock"
    lease = process_linux.gpu_lease
    monkeypatch.setattr(process_linux, "_GPU_LOCK", lock)
    monkeypatch.setattr(process_linux, "_gpu_idle", lambda idle_context: True)
    monkeypatch.setattr(process_linux, "gpu_lease", lambda dry_run, idle_context: lease(False))
    original = manager.action("start", MODEL)
    rebooted = ProcessManager(**settings)
    assert rebooted.status()["pid"] == original["pid"]
    with pytest.raises(BlockingIOError), process_linux.exclusive_lock(lock):
        pytest.fail("The engine should still hold its lease")
    child = manager._child
    assert child is not None and child.pid == original["pid"]
    child.kill()
    child.wait(timeout=5)
    assert rebooted.status()["state"] == "failed"
    assert not list((settings["data_dir"] / "tails").iterdir())
    with process_linux.exclusive_lock(lock):
        pass
    assert manager.action("restore")["model_id"] == MODEL
    assert manager.action("stop")["state"] == "stopped"
    with process_linux.exclusive_lock(lock):
        pass


def test_switch_reaps_child_when_nonblocking_poll_misses_exit(
    manager: ProcessManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager.action("start", MODEL)
    child = manager._child
    assert child is not None
    with monkeypatch.context() as patch:
        patch.setattr(child, "poll", lambda: None)
        manager.action("switch", "dry-run-muse")
        assert child.returncode is not None
        assert not Path(f"/proc/{child.pid}").exists()


def test_stop_timeout_does_not_start_second_child(
    manager: ProcessManager, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = manager.action("start", MODEL)
    with monkeypatch.context() as patch:
        patch.setattr(process_linux, "terminate", lambda owner: None)
        patch.setattr(process, "time", SimpleNamespace(monotonic=iter([0, 1000]).__next__))
        with pytest.raises(ProcessError, match="Still waiting") as exc:
            manager.action("switch", "dry-run-muse")
        assert exc.value.status_code == 504
    rebooted = ProcessManager(**settings)
    assert rebooted.status()["state"] == "stopping"
    assert rebooted.status()["pid"] == original["pid"]
    with pytest.raises(ProcessError, match="still stopping"):
        rebooted.action("restart")
    assert _admin(settings)["model_id"] == MODEL
    assert manager.action("stop")["state"] == "stopped"


def test_sqlite_failure_after_ready_preserves_restorable_launch(
    manager: ProcessManager, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    manager.action("start", MODEL)
    write = manager._write

    def fail_ready(owner: dict[str, Any] | None, previous: dict[str, Any] | None) -> None:
        if owner and owner["state"] == "running":
            raise sqlite3.OperationalError("test commit failed")
        write(owner, previous)

    with monkeypatch.context() as patch:
        patch.setattr(manager, "_write", fail_ready)
        with pytest.raises(ProcessError, match="Cannot access process state"):
            manager.action("switch", "dry-run-muse")
    assert manager.status()["state"] == "failed"
    assert manager._child is not None and manager._child.poll() is not None
    assert ProcessManager(**settings).status()["last_good_model_id"] == MODEL
    assert manager.action("restore")["model_id"] == MODEL


def test_altered_identity_is_observation_only(
    manager: ProcessManager, settings: dict[str, Any]
) -> None:
    running = manager.action("start", MODEL)
    with closing(sqlite3.connect(settings["data_dir"] / "process.sqlite3")) as db:
        original = db.execute("SELECT current FROM lifecycle").fetchone()[0]
        altered = {**json.loads(original), "marker": "unknown"}
        with db:
            db.execute("UPDATE lifecycle SET current=?", (json.dumps(altered),))
        try:
            unverified = ProcessManager(**settings)
            assert unverified.status()["state"] == "external"
            assert not unverified.status()["managed"]
            for action in ["switch", "stop", "restart", "start", "restore"]:
                with pytest.raises(ProcessError, match="outside Console"):
                    unverified.action(action, "dry-run-muse")
            assert running["pid"] == manager.status()["pid"]
            assert _admin(settings)["model_id"] == MODEL
        finally:
            with db:
                db.execute("UPDATE lifecycle SET current=?", (original,))


def test_outside_listener_is_never_controlled(settings: dict[str, Any]) -> None:
    with socket.socket() as outside:
        outside.bind(("127.0.0.1", 0))
        outside.listen()
        outside.setblocking(False)
        settings["engine_url"] = f"http://127.0.0.1:{outside.getsockname()[1]}"
        item = ProcessManager(**settings)
        assert item.status()["state"] == "external"
        for action in ("start", "stop", "switch"):
            with pytest.raises(ProcessError, match="outside Console"):
                item.action(action, MODEL)
        with pytest.raises(BlockingIOError):
            outside.accept()
    assert item.status()["state"] == "stopped"


def test_non_managed_mode(settings: dict[str, Any]) -> None:
    settings.update(binary=None, allow_dry_run=False)
    item = ProcessManager(**settings)
    assert not item.status()["managed"]
    assert item.models()["models"] == []
    with pytest.raises(ProcessError, match="externally"):
        item.action("stop")
    assert not settings["data_dir"].exists()


def test_failed_switch_preserves_previous_launch(
    manager: ProcessManager, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    manager.save({"id": MODEL, "options": {"max_batch_size": 2}})
    current = manager.action("start", MODEL)
    for action, target in (("start", MODEL), ("switch", "../not-a-model"), ("stop", "wrong-model")):
        with pytest.raises(ProcessError):
            manager.action(action, target)
    assert current == manager.status()
    manager.save({"id": MODEL, "options": {"max_batch_size": 6}})
    with monkeypatch.context() as patched:
        patched.setattr(manager, "_get", lambda route, owner: {"status": "ready", "model": MODEL})
        with pytest.raises(ProcessError, match="model ID"):
            manager.action("switch", "dry-run-muse")
    failure = manager.status()
    assert failure["state"] == "failed" and failure["last_good_model_id"] == MODEL
    assert failure["pid"] is None
    assert manager.action("restore")["model_id"] == MODEL
    assert _admin(settings)["settings"]["max_batch_size"] == 2
    assert manager.models()["models"][0]["options"]["max_batch_size"] == 6


def test_operation_serialization_and_live_status(
    manager: ProcessManager, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, resume = threading.Event(), threading.Event()
    probe = manager._get

    def wait_at_ready(route: str, owner: dict[str, Any]) -> dict[str, Any]:
        if route == "/ready":
            entered.set()
            assert resume.wait(timeout=10)
        return probe(route, owner)

    monkeypatch.setattr(manager, "_get", wait_at_ready)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(manager.action, "start", MODEL)
        try:
            assert entered.wait(timeout=5)
            assert manager.status()["state"] == "loading"
            assert manager.status()["target_model_id"] == MODEL
            with pytest.raises(ProcessError, match="Another process"):
                manager.action("start", "dry-run-hy41")
            with pytest.raises(ProcessError, match="Another process"):
                ProcessManager(**settings).action("stop")
        finally:
            resume.set()
        assert result.result()["state"] == "running"


def test_ipv6(settings: dict[str, Any]) -> None:
    if not BINARY.is_file() or not socket.has_ipv6:
        pytest.skip("Missing q4_serve or IPv6")
    try:
        settings["engine_url"] = _endpoint("::1")
    except OSError:
        pytest.skip("No IPv6 loopback")
    settings["admin_key"] = ""
    instance = ProcessManager(**settings)
    try:
        assert instance.action("start", MODEL)["state"] == "running"
        assert not any((settings["data_dir"] / "tails").iterdir())
    finally:
        if instance.status()["pid"]:
            instance.action("stop")


def test_shutdown_trace(manager: ProcessManager, settings: dict[str, Any]) -> None:
    manager.action("start", MODEL)
    run_id = _admin(settings)["run_id"]
    with httpx.Client(
        base_url=settings["engine_url"],
        trust_env=False,
        headers={"Authorization": f"Bearer {settings['api_key']}"},
    ) as client:
        for stream in (False, True):
            response = client.post(
                "/v1/completions",
                json={
                    "model": MODEL,
                    "prompt": "unlogged-unit-prompt",
                    "max_tokens": 3,
                    "stream": stream,
                },
            )
            response.raise_for_status()
    manager.action("stop")
    (tail,) = (settings["data_dir"] / "tails").glob("*.json")
    assert tail.stat().st_mode & 0o777 == 0o600
    raw = tail.read_text()
    assert "unlogged-unit-prompt" not in raw and "unit-secret" not in raw
    doc = json.loads(raw)
    assert doc["run_id"] == run_id and doc["model_id"] == MODEL
    assert doc["active"] == []
    assert [item["stream"] for item in doc["completed"]] == [False, True]
    assert [item["seq"] for item in doc["completed"]] == [1, 2]


def test_tail_log_security_truncation_and_redaction(
    settings: dict[str, Any], tmp_path: Path
) -> None:
    disabled = ProcessManager(**settings)
    assert disabled.tail_log() == {"enabled": False, "lines": [], "truncated": False}

    log = tmp_path / "engine.log"
    configured = ProcessManager(**settings, engine_log=log)
    assert configured.tail_log() == {"enabled": True, "lines": [], "truncated": False}

    log.write_text(
        "\x1b[32mready\x1b[0m line1\x07\n"
        f"Authorization: Bearer super-secret-token\n"
        f"Q4_API_KEY=leak-one Q4_ADMIN_KEY=\"leak-two\" --admin-key leak-three\n"
        f"literal {settings['api_key']} and {settings['admin_key']}\n"
        "final ok line\n"
    )
    log.chmod(0o600)
    tail = configured.tail_log()
    assert tail["enabled"] is True and tail["truncated"] is False
    joined = "\n".join(tail["lines"])
    assert "ready line1" in joined
    assert "\x1b" not in joined and "\x07" not in joined
    for leaked in (
        "super-secret-token",
        "leak-one",
        "leak-two",
        "leak-three",
        settings["api_key"],
        settings["admin_key"],
    ):
        assert leaked not in joined
    assert "Bearer [REDACTED]" in joined
    assert "Q4_API_KEY=[REDACTED]" in joined
    assert "Q4_ADMIN_KEY=[REDACTED]" in joined
    assert "final ok line" in joined

    short = configured.tail_log(max_bytes=20)
    assert short["truncated"] is True
    assert short["lines"] == ["final ok line"]

    # Reject non-0600 permissions, hardlinks, symlinks, and replaced directories.
    log.chmod(0o644)
    with pytest.raises(ProcessError, match="mode 0600"):
        configured.tail_log()
    log.chmod(0o600)

    other = tmp_path / "hard.log"
    other.hardlink_to(log)
    with pytest.raises(ProcessError, match="mode 0600"):
        configured.tail_log()
    other.unlink()

    target = tmp_path / "target.log"
    target.write_text("nope\n")
    target.chmod(0o600)
    log.unlink()
    log.symlink_to(target)
    with pytest.raises(ProcessError, match="Cannot open"):
        configured.tail_log()


def test_process_manager_gpu_index_validation(settings: dict[str, Any]) -> None:
    mgr_none = ProcessManager(**settings, gpu_index=None)
    assert mgr_none._gpu_index == 0
    mgr_two = ProcessManager(**settings, gpu_index=2)
    assert mgr_two._gpu_index == 2
    with pytest.raises(ProcessError, match="non-negative"):
        ProcessManager(**settings, gpu_index=-1)
