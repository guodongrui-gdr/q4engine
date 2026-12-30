"""Linux process ownership checks and an inherited lease on the single GPU."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import re
import signal
import socket
import stat
import subprocess
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from .process_models import ProcessError

_GPU_LOCK = Path("/tmp/q4_gpu.lock")
_BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
_MARKER = "Q4_CONSOLE_OWNER"


@contextmanager
def exclusive_lock(path: Path) -> Iterator[int]:
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ProcessError("Invalid process lock file", 503)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        # Closing just our copy keeps a GPU lease inherited by q4_serve valid.
        os.close(fd)


def validate_idle_context(value: str) -> None:
    """Accept one canonical Linux process identity, with no wildcards or PID lists."""
    match = re.fullmatch(
        r"([1-9][0-9]{0,9}):([1-9][0-9]{0,19}):"
        r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}",
        value if isinstance(value, str) else "",
    )
    if not match or int(match[1]) >= 2**31 or int(match[2]) >= 2**64:
        raise ProcessError("Expected one idle GPU context as PID:START_TICKS:BOOT_ID")


def _validate_gpu_index(gpu_index: int) -> str:
    if type(gpu_index) is not int or gpu_index < 0:
        raise ProcessError("GPU index must be non-negative")
    return str(gpu_index)


def _gpu_query(flag: str, gpu_index: int = 0) -> str:
    device = _validate_gpu_index(gpu_index)
    result = subprocess.run(
        ["/usr/bin/nvidia-smi", "-i", device, flag, "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
        env={"PATH": "/usr/bin:/bin"},
    )
    return result.stdout.strip()


def _query_device(flag: str, gpu_index: int) -> str:
    return _gpu_query(flag) if gpu_index == 0 else _gpu_query(flag, gpu_index)


def _context_idle(idle_context: str, gpu_index: int = 0) -> bool:
    """Check for a stable empty device or one explicitly identified idle context."""
    _validate_gpu_index(gpu_index)
    previous = None
    for sample in range(3):
        if sample:
            time.sleep(0.5)
        memory, utilization = map(
            int, _query_device("--query-gpu=memory.used,utilization.gpu", gpu_index).split(",")
        )
        if not 0 <= memory <= 1300 or utilization != 0:
            return False
        apps = _query_device("--query-compute-apps=pid,used_memory", gpu_index).splitlines()
        state = ""
        if apps:
            if len(apps) != 1:
                return False
            pid, used = map(int, apps[0].split(","))
            if not idle_context.startswith(f"{pid}:") or not 0 <= used <= min(768, memory):
                return False
            try:
                state, start = _process_stat(pid)
            except (FileNotFoundError, ProcessLookupError):
                return False
            boot = _BOOT_ID.read_text().strip()
            if state not in ("S", "I") or idle_context != f"{pid}:{start}:{boot}":
                return False
        current = (memory, apps, state)
        if previous is not None and previous != current:
            return False
        previous = current
    return True


def _gpu_idle(idle_context: str | None = None, gpu_index: int = 0) -> bool:
    device = _validate_gpu_index(gpu_index)
    if os.environ.get("CUDA_VISIBLE_DEVICES", device) != device:
        raise ProcessError(f"Managed GPU launches require the single GPU at device {device}", 409)

    try:
        if idle_context is not None:
            return (
                _context_idle(idle_context)
                if gpu_index == 0
                else _context_idle(idle_context, gpu_index)
            )
        if _query_device("--query-compute-apps=pid", gpu_index):
            return False
        raw = _query_device("--query-gpu=memory.used,utilization.gpu", gpu_index)
        memory, utilization = map(int, raw.split(","))
        return 0 <= memory <= 1300 and 0 <= utilization <= 3
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
        raise ProcessError(f"Cannot confirm that GPU {device} is idle", 503) from exc


@contextmanager
def gpu_lease(
    dry_run: bool, idle_context: str | None = None, gpu_index: int = 0
) -> Iterator[tuple[int, ...]]:
    """Acquire before checking GPU state. Never hold the lock while waiting to retry."""
    _validate_gpu_index(gpu_index)
    if idle_context is not None:
        validate_idle_context(idle_context)
    if dry_run:
        yield ()
        return
    for attempt in range(6):
        with ExitStack() as stack:
            try:
                fd = stack.enter_context(exclusive_lock(_GPU_LOCK))
            except BlockingIOError:
                fd = -1
            if fd >= 0 and (
                _gpu_idle(idle_context) if gpu_index == 0 else _gpu_idle(idle_context, gpu_index)
            ):
                yield (fd,)
                return
        if attempt < 5:
            time.sleep(1)
    raise ProcessError("GPU is busy. No other process was stopped.", 409)


def _process_stat(pid: int) -> tuple[str, str]:
    # /proc/PID/stat field 2 may itself contain spaces or parentheses.
    fields = (Path("/proc") / str(pid) / "stat").read_bytes().rsplit(b") ", 1)[1].split()
    return fields[0].decode("ascii"), fields[19].decode("ascii")


def ownership_record(pid: int, binary: Path, marker: str) -> dict[str, Any]:
    image = binary.stat()
    _, start = _process_stat(pid)
    return {
        "pid": pid,
        "start": start,
        "boot": _BOOT_ID.read_text().strip(),
        "device": image.st_dev,
        "inode": image.st_ino,
        "marker": hashlib.sha256(marker.encode()).hexdigest(),
    }


def identity(owner: dict[str, Any]) -> str:
    """Never treat an unreadable, repurposed or re-executed process as ours."""
    try:
        pid = owner["pid"]
        if type(pid) is not int or not 1 <= pid <= 2**31 - 1:
            return "foreign"
        proc = Path("/proc") / str(pid)
        state, start = _process_stat(pid)
        if state in ("Z", "X") or owner["boot"] != _BOOT_ID.read_text().strip():
            return "gone"
        if start != owner["start"] or proc.stat().st_uid != os.geteuid():
            return "foreign"
        image = (proc / "exe").stat()
        if (image.st_dev, image.st_ino) != (owner["device"], owner["inode"]):
            return "foreign"
        for entry in (proc / "environ").read_bytes().split(b"\0"):
            if entry.startswith((_MARKER + "=").encode()):
                digest = hashlib.sha256(entry.split(b"=", 1)[1]).hexdigest()
                if digest == owner["marker"]:
                    return "owned"
    except (FileNotFoundError, ProcessLookupError):
        return "gone"
    except (KeyError, OSError, ValueError, IndexError, TypeError):
        pass
    return "foreign"


def _libc_call(function: str, *args: int | None) -> int:
    # Some portable CPython builds omit the pidfd wrappers. Use libc's wrappers
    # when available, preserving the same protection against PID reuse.
    call = getattr(ctypes.CDLL(None, use_errno=True), function, None)
    if call is None:
        raise ProcessError("Management requires Linux process file descriptors", 503)
    result = int(call(*args))
    if result < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return result


def _pidfd_open(pid: int) -> int:
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    return _libc_call("pidfd_open", pid, 0)


def _pidfd_signal(fd: int, number: int) -> None:
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(fd, number)
    else:
        _libc_call("pidfd_send_signal", fd, number, None, 0)


def check_pidfds() -> None:
    """Check the host can safely stop a process before starting one."""
    fd = _pidfd_open(os.getpid())
    try:
        _pidfd_signal(fd, 0)
    finally:
        os.close(fd)


def terminate(owner: dict[str, Any]) -> None:
    """Pin the process before verifying it, so PID reuse cannot redirect SIGTERM."""
    try:
        fd = _pidfd_open(owner["pid"])
        try:
            check = identity(owner)
            if check == "foreign":
                raise ProcessError("Cannot verify process ownership. No signal sent.", 409)
            if check == "owned":
                _pidfd_signal(fd, signal.SIGTERM)
        finally:
            os.close(fd)
    except ProcessLookupError:
        pass
    except OSError as exc:
        raise ProcessError("Cannot safely signal the managed process", 409) from exc


def port_free(host: str, port: int) -> bool:
    """Probe with bind instead of sending requests to a possibly unrelated service."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
            return True
        except OSError:
            return False


def owns_listener(pid: int, host: str, port: int) -> bool:
    """Only send credentials to a listener belonging to the verified child."""
    ipv6 = ":" in host
    address = socket.inet_pton(socket.AF_INET6 if ipv6 else socket.AF_INET, host)
    # Linux prints each native-endian 32-bit word separately.
    encoded = "".join(
        f"{int.from_bytes(address[i : i + 4], 'little'):08X}" for i in range(0, len(address), 4)
    )
    endpoint = f"{encoded}:{port:04X}"
    table = Path("/proc/net/tcp6" if ipv6 else "/proc/net/tcp")
    with table.open() as entries:
        sockets = {
            f"socket:[{cols[9]}]"
            for line in entries
            if (cols := line.split())[1] == endpoint and cols[3] == "0A"
        }
    if not sockets:
        return False
    try:
        for fd in (Path("/proc") / str(pid) / "fd").iterdir():
            try:
                if os.readlink(fd) in sockets:
                    return True
            except FileNotFoundError:
                continue
    except FileNotFoundError:
        pass
    return False
