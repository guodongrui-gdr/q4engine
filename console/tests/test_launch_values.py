"""Compare launch previews with CPU simulation and exercise saved settings validation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from test_app import LIVE_GPTOSS
from test_process import _admin
from test_process import manager as manager
from test_process import settings as settings

from q4engine_console.launch_values import LAUNCH_ONLY, launch_values, override_keys
from q4engine_console.process import ProcessManager
from q4engine_console.process_models import HY, MUSE, QWEN, Model, ProcessError, discover


def _model(model_id: str = "dry-run-qwen4", **options: object) -> Model:
    catalog, _ = discover((), True)
    return dict(catalog[model_id], options=options)


def _save(path: Path, model: Model, settings: Model) -> None:
    payload = {"model_id": model["id"], "architecture": model["architecture"], "settings": settings}
    path.write_text(json.dumps(payload))
    path.chmod(0o600)


@pytest.mark.parametrize(
    "model_id",
    [
        "dry-run-qwen4",
        "dry-run-muse",
        "dry-run-hy41",
        pytest.param("dry-run-gptoss", marks=LIVE_GPTOSS),
    ],
)
def test_preview_matches_engine(
    manager: ProcessManager, settings: dict[str, Any], model_id: str
) -> None:
    model, _, runtime = manager._prepare(model_id, False)
    values, keys, automatic = launch_values(model, runtime, "")
    assert not keys and not automatic
    manager.action("start", model_id)
    assert {k: v for k, v in values.items() if k not in LAUNCH_ONLY} == _admin(settings)["settings"]
    patch = {"temperature": 0.37, "top_k": 10, "enable_mixed_batch": False}
    _admin(settings, "/admin/config/reload", patch)
    values, keys, automatic = launch_values(model, runtime, "")
    assert keys == sorted(patch) and not automatic
    assert {k: v for k, v in values.items() if k not in LAUNCH_ONLY} == _admin(settings)["settings"]


def test_cli_and_runtime_precedence(tmp_path: Path) -> None:
    runtime = tmp_path / "settings.json"
    model = _model(
        max_batch_size=64, gpu_memory_utilization=0.94, mtp_depth=2, prewarm_graphs=False
    )
    preview, keys, automatic = launch_values(model, runtime, "*")
    assert keys == []
    assert preview["max_resident_states"] == 66
    assert preview["speculation_enabled"]
    assert not preview["prewarm_small_graphs"] and "prewarm_graphs" not in preview
    assert preview["gpu_memory_utilization"] == 0.94
    assert automatic == ["max_kv_pages"] and "max_kv_pages" not in preview
    assert not runtime.exists()
    patch = {
        "temperature": 0.8,
        "max_kv_pages": 128,
        "speculation_enabled": False,
        "max_batch_size": 16,
        "prewarm_small_graphs": True,
    }
    _save(runtime, model, patch)
    next_values, keys, automatic = launch_values(model, runtime, "*")
    assert keys == override_keys(runtime, model) == sorted(patch)
    assert not automatic and "gpu_memory_utilization" not in next_values
    assert next_values["cors_origin"] == "*"
    assert patch.items() <= next_values.items()
    assert model["options"]["max_batch_size"] == 64


def test_checkpoint_sampling_and_hy_capacity(tmp_path: Path) -> None:
    root = tmp_path / "checkpoint"
    root.mkdir()
    config = root / "generation_config.json"
    config.write_text('{"do_sample":false,"temperature":0.3,"top_p":0.72,"top_k":10.0}')
    runtime = tmp_path / "settings.json"
    model = dict(_model("dry-run-hy41"), path=str(root), dry_run=False)
    result, _, automatic = launch_values(model, runtime, "")
    assert result["temperature"] == 0 and result["top_p"] == 0.72 and result["top_k"] == 10
    assert "max_batch_size" not in result and "max_batch_size" in automatic
    _save(runtime, model, {"max_kv_pages": 10, "temperature": 0.1})
    result, _, automatic = launch_values(model, runtime, "")
    assert not automatic and result["max_batch_size"] == 10
    assert result["temperature"] == 0.1
    config.unlink()
    other = tmp_path / "outside"
    other.write_text('{"top_k":123}')
    config.symlink_to(other)
    result, _, _ = launch_values(model, runtime, "")
    assert "top_k" not in result


@pytest.mark.parametrize(
    "patch",
    [
        {"api_key": "private"},
        {"max_connections": 128},
        {"temperature": float("nan")},
        {"top_p": 0},
        {"top_k": True},
        {"max_batch_size": -1},
        {"enable_tree_mtp": 1},
        {"kv_cache_dtype": "bf16"},
        {"log_format": {"private": True}},
        {"cors_origin": "\r\nprivate"},
        {"speculation_enabled": True},
        {"max_resident_states": 2},
        {"dflash_block_size": 4},
    ],
)
def test_reject_unsupported_overrides(tmp_path: Path, patch: Model) -> None:
    model = _model()
    runtime = tmp_path / "settings.json"
    _save(runtime, model, patch)
    with pytest.raises(ProcessError, match="^Invalid saved runtime configuration for this model$"):
        launch_values(model, runtime, "")


def test_runtime_document_validation(tmp_path: Path) -> None:
    model = _model()
    runtime = tmp_path / "settings.json"
    for arch in (MUSE, HY):
        _save(runtime, dict(model, architecture=arch), {})
        with pytest.raises(ProcessError):
            override_keys(runtime, model)
    _save(runtime, dict(model, id="unrelated", architecture=QWEN), {})
    with pytest.raises(ProcessError):
        override_keys(runtime, model)
    _save(runtime, model, {})
    data = runtime.read_text()
    for doc in (
        data + " " * 16384,
        data.replace("{}", '{"top_k":1,"top_k":2}'),
        data.replace("{}", "[]"),
        "not JSON",
    ):
        runtime.write_text(doc)
        with pytest.raises(ProcessError):
            override_keys(runtime, model)


def test_runtime_private_regular_file(tmp_path: Path) -> None:
    model = _model()
    runtime = tmp_path / "settings.json"
    _save(runtime, model, {"top_k": 3})
    runtime.chmod(0o644)
    with pytest.raises(ProcessError):
        override_keys(runtime, model)
    runtime.chmod(0o600)
    alias = tmp_path / "alias"
    alias.symlink_to(runtime)
    with pytest.raises(ProcessError):
        override_keys(alias, model)
    alias.unlink()
    alias.hardlink_to(runtime)
    with pytest.raises(ProcessError):
        override_keys(runtime, model)
    alias.unlink()
    os.mkfifo(alias, mode=0o600)
    with pytest.raises(ProcessError):
        override_keys(alias, model)
