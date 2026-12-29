"""CPU-only checks for the launch catalog, GPU lease and argument validation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from q4engine_console import process_linux as linux
from q4engine_console.process import ProcessError, ProcessManager
from q4engine_console.process_models import HY, MUSE, QWEN, discover, launch_flags


def _checkpoint(path: Path, **config: Any) -> None:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(config))
    (path / "model.safetensors").write_text("test fixture")
    (path / "tokenizer.json").write_text("{}")


def test_catalog_and_boundaries(tmp_path: Path) -> None:
    roots = (tmp_path / "a", tmp_path / "b")
    one, two = roots
    qwen = one / "Qwen4"
    _checkpoint(qwen, model_type=QWEN)
    _checkpoint(two / "Qwen4", text_config={"model_type": "qwen4_moe_text"})
    (qwen / "tokenizer-compat").mkdir()
    (qwen / "tokenizer.json").rename(qwen / "tokenizer-compat" / "tokenizer.json")
    _checkpoint(one / "Muse", model_type=MUSE)
    _checkpoint(one / "Hy4.1", architectures=["HYV4FlashForConditionalGeneration"])
    _checkpoint(one / "Missing", model_type=MUSE)
    (one / "Missing" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"missing": "file-not-present.safetensors"}})
    )
    _checkpoint(one / "Other", model_type="unrelated")
    _checkpoint(tmp_path / "outside", model_type=HY)
    (one / "symlink").symlink_to(tmp_path / "outside")
    _checkpoint(two / "link", model_type=QWEN)
    (two / "link" / "outside.safetensors").symlink_to(tmp_path / "outside" / "model.safetensors")
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    models, drafts = discover(roots, False)
    assert not drafts
    assert not models["Missing"]["available"]
    assert not models["link"]["available"]
    assert "Other" not in models and "symlink" not in models
    assert models["Qwen4"]["available"]
    assert {m["architecture"] for m in models.values()} == {QWEN, MUSE, HY}
    assert sum(model["available"] for model in models.values()) == 4
    assert discover(roots[::-1], False)[0] == models
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == before


@pytest.mark.parametrize("arch", [QWEN, MUSE, HY])
def test_hub_snapshot(tmp_path: Path, arch: str) -> None:
    repo = tmp_path / "models--org--checkpoint"
    blobs = repo / "blobs"
    _checkpoint(blobs, model_type=arch)
    snapshot = repo / "snapshots" / "1234567890"
    snapshot.mkdir(parents=True)
    for file in blobs.iterdir():
        (snapshot / file.name).symlink_to(file)
    models, _ = discover((tmp_path,), False)
    model = models["checkpoint-12345678"]
    assert model["path"] == str(snapshot)
    if arch == QWEN:
        assert not model["available"] and "symlink" in model["error"]
        # The Qwen4 restriction only applies to the weights.
        weights = snapshot / "model.safetensors"
        weights.unlink()
        weights.write_bytes((blobs / weights.name).read_bytes())
        assert discover((tmp_path,), False)[0][model["id"]]["available"]
    else:
        assert model["available"]


def test_draft_shape_and_loader_requirements(tmp_path: Path) -> None:
    _checkpoint(tmp_path / "Qwen4", model_type=QWEN)
    _checkpoint(tmp_path / "Muse", model_type=MUSE)
    for name, width, vocab in (
        ("unsupported", 4096, 65000),
        ("renamed", 2048, 248320),
        ("linked", 2048, 248320),
        ("sharded", 6656, 202048),
    ):
        path = tmp_path / name
        _checkpoint(path, architectures=["DFlash2DraftModel"], hidden_size=width, vocab_size=vocab)
        weights = path / "model.safetensors"
        weights.rename(path / "part.safetensors")
        if name == "linked":
            weights.symlink_to("part.safetensors")
        if name == "sharded":
            (path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"tensor": "part.safetensors"}})
            )
    models, drafts = discover((tmp_path,), False)
    assert set(drafts) == {"sharded"}
    for name in ("unsupported", "renamed", "linked"):
        assert not models[name]["available"]
    assert "--dflash-model" in launch_flags(models["Muse"], {"dflash_model": "sharded"}, drafts)
    for target in ("Qwen4", "Muse"):
        with pytest.raises(ProcessError, match="compatible draft"):
            launch_flags(
                models[target],
                {"dflash_model": "unknown"},
                {"unknown": {"architecture": "unknown"}},
            )


def test_drafts_and_literal_paths(tmp_path: Path) -> None:
    target = tmp_path / "path with spaces ; $HOME --extra"
    _checkpoint(target, model_type=QWEN)
    for name, width, vocab in [("assistant", 6656, 202048), ("draft", 2048, 248320)]:
        _checkpoint(
            tmp_path / name,
            architectures=["DFlash2DraftModel"],
            hidden_size=width,
            vocab_size=vocab,
        )
    models, drafts = discover((tmp_path,), False)
    (model,) = models.values()
    assert drafts["draft"]["architecture"] == QWEN
    assert drafts["assistant"]["architecture"] == MUSE
    options = {
        "dflash_model": "draft",
        "dflash_block_size": 8,
        "max_batch_size": 4,
        "kv_cache_dtype": "nvfp4",
    }
    args = launch_flags(model, options, drafts)
    assert str(target) in args and "--extra" not in args
    assert args[args.index("--dflash-model") + 1] == str(tmp_path / "draft")
    for invalid in (
        dict(options, dflash_model="../draft"),
        dict(options, dflash_model="assistant"),
        dict(options, mtp_depth=1),
    ):
        with pytest.raises(ProcessError):
            launch_flags(model, invalid, drafts)


def test_scheduler_and_http_launch_flags() -> None:
    models, drafts = discover((), True)
    model = models["dry-run-qwen4"]
    options = {
        "max_prefill_chunk": 4096,
        "decode_recent_grace_steps": 2,
        "max_prefill_chunk_with_decode": 1024,
        "decode_steps_per_prefill_chunk": 2,
        "short_prefill_fast_tokens": 512,
        "prefix_coalesce_min_tokens": 4096,
        "kv_admission_watermark": 0.90,
        "max_connections": 128,
        "log_format": "json",
    }
    args = launch_flags(model, options, drafts)
    assert args == launch_flags(model, {}, drafts) + [
        "--max-prefill-chunk",
        "4096",
        "--decode-grace-steps",
        "2",
        "--max-prefill-chunk-with-decode",
        "1024",
        "--decode-steps-per-prefill",
        "2",
        "--short-prefill-fast-tokens",
        "512",
        "--prefix-coalesce-min-tokens",
        "4096",
        "--kv-admission-watermark",
        "0.9",
        "--max-connections",
        "128",
        "--log-format",
        "json",
    ]


@pytest.mark.parametrize(
    "key,low,high",
    [
        ("max_prefill_chunk", 1, 8192),
        ("decode_recent_grace_steps", 0, 1024),
        ("max_prefill_chunk_with_decode", 0, 8192),
        ("decode_steps_per_prefill_chunk", 0, 1024),
        ("short_prefill_fast_tokens", 0, 8192),
        ("prefix_coalesce_min_tokens", 0, 1048576),
        ("max_connections", 1, 2**53 - 1),
    ],
)
def test_launch_integer_bounds(key: str, low: int, high: int) -> None:
    models, drafts = discover((), True)
    for model in models.values():
        if key == "prefix_coalesce_min_tokens" and model["architecture"] != QWEN:
            with pytest.raises(ProcessError):
                launch_flags(model, {key: 4096}, drafts)
            continue
        for value in (low, high):
            assert launch_flags(model, {key: value}, drafts)[-1] == str(value)
        for invalid in (low - 1, high + 1, True, 1.0, "1", None):
            with pytest.raises(ProcessError, match=key):
                launch_flags(model, {key: invalid}, drafts)


def test_watermark_and_log_format() -> None:
    models, drafts = discover((), True)
    for model in models.values():
        for value in (0, 0.0, 0.125, 1):
            options = {"kv_admission_watermark": value, "log_format": "text"}
            assert launch_flags(model, options, drafts)[-4:] == [
                "--kv-admission-watermark",
                str(value),
                "--log-format",
                "text",
            ]
    for invalid in (-0.1, 1.1, 1e-320, float("nan"), float("inf"), True, "0.9", None):
        with pytest.raises(ProcessError, match="kv_admission_watermark"):
            launch_flags(models["dry-run-qwen4"], {"kv_admission_watermark": invalid}, drafts)
    for invalid_format in ("JSON", "json --host", "csv", False, ["json"], None):
        with pytest.raises(ProcessError, match="log_format"):
            launch_flags(models["dry-run-qwen4"], {"log_format": invalid_format}, drafts)


@pytest.mark.parametrize(
    "model,options",
    [
        ("dry-run-qwen4", {"dflash_model": "/private"}),
        ("dry-run-qwen4", {"dflash_block_size": 16}),
        ("dry-run-qwen4", {"kv_cache_dtype": "bf16"}),
        ("dry-run-qwen4", {"max_resident_states": 8, "max_batch_size": 9}),
        ("dry-run-qwen4", {"max_batch_size": True}),
        ("dry-run-qwen4", {"enable_mixed_batch": 1}),
        ("dry-run-qwen4", {"max_batch_size": "20 --host 0.0.0.0"}),
        ("dry-run-qwen4", {"decode_grace_steps": 2}),
        ("dry-run-qwen4", {"decode_steps_per_prefill": 2}),
        ("dry-run-qwen4", {"max_kv_pages": 16, "gpu_memory_utilization": 0.8}),
        ("dry-run-muse", {"mtp_depth": 3}),
        ("dry-run-muse", {"gpu_memory_utilization": float("nan")}),
        ("dry-run-hy41", {"max_batch_size": 33}),
        ("dry-run-hy41", {"kv_cache_dtype": "nvfp4"}),
        ("dry-run-hy41", {"max_kv_pages": []}),
        ("dry-run-hy41", {"host": "0.0.0.0"}),
        ("dry-run-hy41", {"--help": "yes"}),
        ("dry-run-hy41", {"model": "/etc"}),
        ("dry-run-hy41", {"admin_key": "unexpected"}),
    ],
)
def test_option_whitelist(model: str, options: dict[str, Any]) -> None:
    models, drafts = discover((), True)
    with pytest.raises(ProcessError):
        launch_flags(models[model], options, drafts)


def test_no_writes_under_models(tmp_path: Path) -> None:
    directory = tmp_path / "models"
    directory.mkdir()
    with pytest.raises(ProcessError, match="outside"):
        ProcessManager(
            data_dir=directory / "config",
            model_roots=(directory,),
            binary=Path("/not-used"),
            engine_url="http://127.0.0.1:31004",
        )
    assert not list(directory.iterdir())


def test_untrusted_endpoint(tmp_path: Path) -> None:
    for url in ("http://user@localhost:1", "http://127.0.0.1:2/path", "http://0.0.0.0:3"):
        with pytest.raises(ProcessError, match="loopback"):
            ProcessManager(data_dir=tmp_path, engine_url=url, binary=Path("/not-used"))


def test_gpu_lock_inherited_by_child(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "gpu.lock"
    monkeypatch.setattr(linux, "_GPU_LOCK", path)
    monkeypatch.setattr(linux, "_gpu_idle", lambda idle_context: True)
    with linux.gpu_lease(False) as fds:
        child = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
            pass_fds=fds,
            stdin=subprocess.PIPE,
        )
    try:
        with pytest.raises(BlockingIOError), linux.exclusive_lock(path):
            pytest.fail("An inherited GPU lease was released too early")
    finally:
        child.communicate(timeout=5)
    with linux.exclusive_lock(path):
        pass


def test_busy_gpu_releases_lock_before_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "gpu.lock"
    monkeypatch.setattr(linux, "_GPU_LOCK", path)
    attempts = []

    def busy(idle_context: str | None) -> bool:
        assert idle_context is None
        with pytest.raises(BlockingIOError), linux.exclusive_lock(path):
            pytest.fail("GPU queried outside the lock")
        attempts.append(1)
        return False

    def wait(delay: float) -> None:
        with linux.exclusive_lock(path):
            assert delay > 0

    monkeypatch.setattr(linux, "_gpu_idle", busy)
    monkeypatch.setattr(linux.time, "sleep", wait)
    with pytest.raises(ProcessError, match="busy"), linux.gpu_lease(False):
        pytest.fail("Busy GPU incorrectly acquired")
    assert len(attempts) > 1


def test_busy_lock_does_not_query_gpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "gpu.lock"
    monkeypatch.setattr(linux, "_GPU_LOCK", path)
    monkeypatch.setattr(linux, "_gpu_idle", lambda ctx: pytest.fail("GPU probed without a lock"))
    monkeypatch.setattr(linux.time, "sleep", lambda _: None)
    with linux.exclusive_lock(path):
        with pytest.raises(ProcessError, match="busy"), linux.gpu_lease(False):
            pytest.fail("Acquired a lock held by another launcher")


def test_reject_linked_lock_file(tmp_path: Path) -> None:
    target = tmp_path / "other"
    target.write_text("unchanged")
    path = tmp_path / "gpu.lock"
    path.hardlink_to(target)
    with pytest.raises(ProcessError, match="lock file"), linux.exclusive_lock(path):
        pytest.fail("A lock must have its own inode")
    assert target.read_text() == "unchanged"


def test_missing_gpu_query_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError

    monkeypatch.setattr(linux.subprocess, "run", unavailable)
    with pytest.raises(ProcessError, match="Cannot confirm"):
        linux._gpu_idle()


def test_pidfd_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(linux.ctypes.CDLL(None), "pidfd_open"):
        pytest.skip("Host libc has no process file descriptor support")
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    monkeypatch.delattr(linux.signal, "pidfd_send_signal", raising=False)
    linux.check_pidfds()
