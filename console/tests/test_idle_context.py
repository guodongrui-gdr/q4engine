"""Exercise the optional idle-context exception without touching a GPU or its lock."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from q4engine_console import process_linux as linux
from q4engine_console.process_models import ProcessError

BOOT = "ee12ac73-e295-4d26-aa33-57ebe2f63311"
CONTEXT = f"42:3456:{BOOT}"


class Probe:
    def __init__(self) -> None:
        self.locked = False
        self.attempts = 0
        self.sample = 0
        self.waits: list[float] = []
        self.gpu = ["1300, 0"] * 3
        self.apps = ["42, 768"] * 3
        self.process = [("S", "3456")] * 3
        self.boot = [BOOT] * 3
        self.queries: list[str] = []

    @contextmanager
    def lock(self, path: Path) -> Iterator[int]:
        assert not self.locked and path == linux._GPU_LOCK
        self.locked = True
        self.attempts += 1
        self.sample = 0
        try:
            yield 99
        finally:
            self.locked = False

    def wait(self, delay: float) -> None:
        assert self.locked == (delay == 0.5)
        self.waits.append(delay)
        if self.locked:
            self.sample += 1

    def query(self, flag: str) -> str:
        assert self.locked
        self.queries.append(flag)
        if flag == "--query-gpu=memory.used,utilization.gpu":
            return self.gpu[self.sample]
        if flag == "--query-compute-apps=pid":
            return self.apps[self.sample].split(",")[0]
        assert flag == "--query-compute-apps=pid,used_memory"
        return self.apps[self.sample]

    def process_stat(self, pid: int) -> tuple[str, str]:
        assert self.locked and pid == 42
        return self.process[self.sample]

    def boot_id(self) -> str:
        assert self.locked
        return self.boot[self.sample]


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> Probe:
    mock = Probe()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(linux, "exclusive_lock", mock.lock)
    monkeypatch.setattr(linux, "_gpu_query", mock.query)
    monkeypatch.setattr(linux.time, "sleep", mock.wait)
    monkeypatch.setattr(linux, "_process_stat", mock.process_stat)
    monkeypatch.setattr(linux, "_BOOT_ID", SimpleNamespace(read_text=mock.boot_id))
    return mock


@pytest.mark.parametrize(
    "value",
    [
        "",
        "*",
        "42",
        "42:3456",
        "42:3456:*",
        f"0:3456:{BOOT}",
        f"042:3456:{BOOT}",
        f"42:0:{BOOT}",
        f"42:-1:{BOOT}",
        f"{2**31}:3456:{BOOT}",
        f"42:{2**64}:{BOOT}",
        CONTEXT + "\n",
        f"{CONTEXT},{CONTEXT}",
    ],
)
def test_reject_invalid_context_before_acquiring_lock(probe: Probe, value: str) -> None:
    with (
        pytest.raises(ProcessError, match="PID:START_TICKS:BOOT_ID"),
        linux.gpu_lease(False, value),
    ):
        pytest.fail("Invalid context accepted")
    assert probe.attempts == 0


@pytest.mark.parametrize("apps", ["", "42, 768"])
def test_three_stable_samples_under_the_same_lock(probe: Probe, apps: str) -> None:
    probe.apps = [apps] * 3
    with linux.gpu_lease(False, CONTEXT) as fds:
        assert fds == (99,) and probe.locked
        assert probe.waits == [0.5, 0.5]
        assert probe.queries.count("--query-gpu=memory.used,utilization.gpu") == 3
        assert probe.queries.count("--query-compute-apps=pid,used_memory") == 3
    assert not probe.locked


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("apps", "43, 10"),
        ("apps", "42, 768\n43, 1"),
        ("apps", "42, 769"),
        ("apps", "42, -1"),
        ("apps", "42, 767"),
        ("apps", ""),
        ("gpu", "1301, 0"),
        ("gpu", "1299, 0"),
        ("gpu", "1300, 1"),
        ("gpu", "1300, -1"),
        ("boot", "ab12ac73-e295-4d26-aa33-57ebe2f63311"),
        ("process", ("S", "3457")),
        ("process", ("Z", "3456")),
        ("process", ("R", "3456")),
    ],
)
def test_changed_or_busy_last_sample_releases_lock_before_retry(
    probe: Probe, field: str, value: str | tuple[str, str]
) -> None:
    getattr(probe, field)[2] = value
    with pytest.raises(ProcessError, match="busy"), linux.gpu_lease(False, CONTEXT):
        pytest.fail("Unsafe GPU lease acquired")
    assert not probe.locked and probe.attempts == 6
    assert probe.waits.count(1) == 5


def test_context_appears_between_samples(probe: Probe) -> None:
    probe.apps[0] = ""
    with pytest.raises(ProcessError, match="busy"), linux.gpu_lease(False, CONTEXT):
        pytest.fail("GPU lease acquired while process appeared")


@pytest.mark.parametrize("state", ["R", "D", "T", "Z"])
def test_context_must_be_sleeping_or_idle(probe: Probe, state: str) -> None:
    probe.process = [(state, "3456")] * 3
    with pytest.raises(ProcessError, match="busy"), linux.gpu_lease(False, CONTEXT):
        pytest.fail("A non-idle service was accepted")


@pytest.mark.parametrize(
    ("gpu", "apps"),
    [("1300, 0", "42, 769"), ("1301, 0", "42, 768"), ("1300, 1", ""), ("1300, 1", "42, 768")],
)
def test_stable_but_above_limits_is_busy(probe: Probe, gpu: str, apps: str) -> None:
    probe.gpu = [gpu] * 3
    probe.apps = [apps] * 3
    with pytest.raises(ProcessError, match="busy"), linux.gpu_lease(False, CONTEXT):
        pytest.fail("Stable but busy device accepted")


def test_retry_requires_three_new_samples(probe: Probe, monkeypatch: pytest.MonkeyPatch) -> None:
    probe.gpu[2] = "1300, 1"

    def wait(delay: float) -> None:
        probe.wait(delay)
        if delay == 1:
            probe.gpu[2] = "1300, 0"

    monkeypatch.setattr(linux.time, "sleep", wait)
    with linux.gpu_lease(False, CONTEXT):
        assert probe.attempts == 2
        assert probe.waits == [0.5, 0.5, 1, 0.5, 0.5]


def test_missing_process_retries_without_signalling(
    probe: Probe, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(pid: int) -> tuple[str, str]:
        raise ProcessLookupError

    monkeypatch.setattr(linux, "_process_stat", gone)
    with pytest.raises(ProcessError, match="busy"), linux.gpu_lease(False, CONTEXT):
        pytest.fail("Unverified GPU context accepted")
    assert not probe.locked and probe.attempts > 1


def test_unavailable_memory_fails_closed(probe: Probe) -> None:
    probe.apps[1] = "42, [N/A]"
    with pytest.raises(ProcessError, match="Cannot confirm"), linux.gpu_lease(False, CONTEXT):
        pytest.fail("Unknown context size accepted")
    assert not probe.locked


def test_default_rejects_any_context_and_dry_run_skips_gpu(probe: Probe) -> None:
    with linux.gpu_lease(True, CONTEXT) as fds:
        assert fds == ()
    assert probe.attempts == 0
    with pytest.raises(ProcessError, match="busy"), linux.gpu_lease(False):
        pytest.fail("Default lease accepted an existing context")
    assert set(probe.queries) == {"--query-compute-apps=pid"}
