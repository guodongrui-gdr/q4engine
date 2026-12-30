"""Preview managed q4_serve settings without launching an engine or reserving VRAM."""

from __future__ import annotations

import json
import math
import os
import stat
from pathlib import Path
from typing import Any

from .process_models import HY, MUSE, QWEN, Model, ProcessError, _document, capabilities

LAUNCH_ONLY = ("max_connections", "mtp_depth", "gpu_memory_utilization", "dflash_model")
_MAX_FILE_BYTES = 16_384
_INVALID = "Invalid saved runtime configuration for this model"


def _unique(pairs: list[tuple[str, Any]]) -> Model:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _read_saved(runtime: Path, model: Model) -> Model:
    """Read only the same private, model-specific document that RuntimeFile saves."""
    try:
        parent = os.open(runtime.parent, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                fd = os.open(
                    runtime.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
                )
            except FileNotFoundError:
                return {}
        finally:
            os.close(parent)
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_nlink != 1
                or info.st_mode & 0o077
                or info.st_size > _MAX_FILE_BYTES
            ):
                raise ValueError
            raw = os.read(fd, _MAX_FILE_BYTES + 1)
        finally:
            os.close(fd)
        if len(raw) != info.st_size:
            raise ValueError
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        if (
            not isinstance(doc, dict)
            or doc.keys() != {"architecture", "model_id", "settings"}
            or doc["model_id"] != model["id"]
            or doc["architecture"] != model["architecture"]
            or not isinstance(doc["settings"], dict)
        ):
            raise ValueError
        return dict(doc["settings"])
    except (ValueError, OSError, RecursionError):
        raise ProcessError(_INVALID) from None


def _sampling(model: Model) -> Model:
    values: Model = {"temperature": 0.0, "top_p": 1.0, "top_k": -1}
    if model["dry_run"]:
        return values
    root = Path(model["path"])
    path = root / "generation_config.json"
    try:
        if not path.exists():
            return values
        config = _document(path, root, 1 << 20)
        for key in values:
            value = config.get(key)
            if value is None or type(value) not in (int, float) or not math.isfinite(value):
                continue
            if key == "top_k":
                if -(2**63) <= value < 2**63 and value == int(value):
                    values[key] = int(value)
            else:
                values[key] = float(value)
        if config.get("do_sample") is False:
            values["temperature"] = 0.0
    except (OSError, OverflowError, ValueError, RuntimeError):
        # Do not claim sampling defaults if the generation file cannot be inspected safely.
        return {}
    return values


def _overrides(runtime: Path, model: Model) -> Model:
    saved = _read_saved(runtime, model)
    if not saved:
        return {}
    arch = model["architecture"]
    cap = capabilities(arch)
    flags = {
        "enable_mixed_batch",
        "prewarm_small_graphs",
        "short_prefill_first",
        "enable_cuda_graphs",
        "speculation_enabled",
    }
    integers = {
        "top_k": (-1, 1_000_000),
        "max_body_bytes": (16_384, 1 << 30),
        "read_timeout_ms": (0, 3_600_000),
        "write_timeout_ms": (0, 3_600_000),
        "shutdown_timeout_ms": (0, 600_000),
        "max_prefill_chunk": (1, 8192),
        "max_prefill_chunk_with_decode": (0, 8192),
        "decode_steps_per_prefill_chunk": (0, 1024),
        "decode_recent_grace_steps": (0, 1024),
        "short_prefill_fast_tokens": (0, 8192),
        "max_batch_size": (1, cap["max_batch_size"]),
        "max_kv_pages": (2, 65536),
        "scratch_bytes": (0, 32 << 30),
        "dflash_block_size": (2, 16 if arch == MUSE else 8),
    }
    if arch == QWEN:
        flags.update(
            ("enable_lpm_admission", "enable_tree_mtp", "enable_mixed_mtp", "enable_tool_spec")
        )
        integers.update(prefix_coalesce_min_tokens=(0, 1_048_576), max_resident_states=(2, 1024))
    # Only expose the scalar fields accepted by RuntimeConfig::patch, never arbitrary file data.
    for key, value in saved.items():
        if key in flags:
            valid = type(value) is bool
        elif key in integers:
            low, high = integers[key]
            valid = type(value) is int and low <= value <= high
        elif key in ("temperature", "top_p", "kv_admission_watermark"):
            valid = (
                type(value) in (float, int)
                and 0 <= value <= (100 if key == "temperature" else 1)
                and (key != "top_p" or value > 0)
            )
        elif key == "log_format":
            valid = value in ("json", "text")
        elif key == "kv_cache_dtype":
            valid = value in cap["kv_cache_dtypes"]
        elif key == "cors_origin":
            valid = isinstance(value, str) and "\r" not in value and "\n" not in value
            if valid:
                try:
                    value.encode("utf-8")
                except UnicodeError:
                    valid = False
        else:
            valid = False
        if not valid:
            raise ProcessError(_INVALID)
    return saved


def override_keys(runtime: Path, model: Model) -> list[str]:
    return sorted(_overrides(runtime, model))


def launch_values(
    model: Model, runtime: Path, cors_origin: str
) -> tuple[Model, list[str], list[str]]:
    """Apply ServeOptions defaults, validated CLI options, then persisted overrides."""
    arch, options = model["architecture"], model["options"]
    dflash = arch == HY or bool(options.get("dflash_model"))
    draft = dflash or bool(options.get("mtp_depth"))
    values: Model = {
        **_sampling(model),
        "log_format": "text",
        "kv_admission_watermark": 0.0 if arch == MUSE else 0.9,
        "cors_origin": cors_origin,
        "max_connections": 128,
        "max_body_bytes": 16 << 20,
        "read_timeout_ms": 30_000,
        "write_timeout_ms": 30_000,
        "shutdown_timeout_ms": 5000,
        "max_prefill_chunk": 4096,
        "max_prefill_chunk_with_decode": 512 if arch == HY else 1024,
        "decode_steps_per_prefill_chunk": 3 if arch == HY else 2,
        "decode_recent_grace_steps": 2,
        "short_prefill_fast_tokens": 512,
        "short_prefill_first": True,
        "enable_mixed_batch": True,
        "prewarm_small_graphs": options.get("prewarm_graphs", True),
        "max_batch_size": 32,
        "max_kv_pages": 512,
        "kv_cache_dtype": capabilities(arch)["default_kv_cache_dtype"],
        "scratch_bytes": 256 << 20,
        "dflash_block_size": 8,
        "enable_cuda_graphs": True,
        "speculation_enabled": draft,
    }
    if arch == QWEN:
        values.update(
            mtp_depth=0,
            enable_lpm_admission=True,
            prefix_coalesce_min_tokens=4096,
            enable_tree_mtp=True,
            enable_mixed_mtp=True,
            enable_tool_spec=True,
            max_resident_states=66 if options.get("max_batch_size") == 64 else 64,
        )
    values.update({k: v for k, v in options.items() if k in values or k in LAUNCH_ONLY})
    saved = _overrides(runtime, model)
    if (
        not dflash
        and saved.get("dflash_block_size", values["dflash_block_size"])
        != values["dflash_block_size"]
    ):
        raise ProcessError(_INVALID)
    values.update(saved)
    if (values["speculation_enabled"] and not draft) or (
        arch == QWEN and values["max_batch_size"] > values["max_resident_states"]
    ):
        raise ProcessError(_INVALID)

    automatic = []
    if "max_kv_pages" in saved:
        values.pop("gpu_memory_utilization", None)
    elif values.get("gpu_memory_utilization"):
        del values["max_kv_pages"]
        automatic.append("max_kv_pages")
    if arch == HY and not model["dry_run"] and values["max_batch_size"] > 16:
        # The Hy4.1 backend can lower concurrency to fit available KV pages and VRAM.
        if "max_kv_pages" in values and values["max_kv_pages"] <= 16:
            values["max_batch_size"] = values["max_kv_pages"]
        else:
            del values["max_batch_size"]
            automatic.append("max_batch_size")
    return values, sorted(saved), automatic
