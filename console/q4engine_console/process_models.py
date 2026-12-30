"""Read-only discovery and typed launch settings for the Q4Engine backends."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

QWEN = "qwen4_moe"
MUSE = "muse_glimmer"
HY = "hy_v4_flash"
GPTOSS = "gpt_oss"
_DRY_RUN = {
    "dry-run-qwen4": QWEN,
    "dry-run-muse": MUSE,
    "dry-run-hy41": HY,
    "dry-run-gptoss": GPTOSS,
}
_ARCHITECTURES = {
    QWEN: {
        QWEN,
        "qwen4",
        "qwen4_moe_text",
        "qwen4moeforconditionalgeneration",
        "qwen4moeforcausallm",
    },
    MUSE: {
        MUSE,
        "museglimmer",
        "muse_glimmer_text",
        "museglimmerforconditionalgeneration",
        "museglimmerforcausallm",
    },
    HY: {HY, "hy41", "hy41_flash", "hyv4flashforconditionalgeneration", "hyv4flashforcausallm"},
    GPTOSS: {
        GPTOSS,
        "gpt-oss",
        "gptoss",
        "gptossforcausallm",
    },
}
_CAPABILITIES: dict[str, dict[str, Any]] = {
    QWEN: {
        "kv_cache_dtypes": ("nvfp4",),
        "default_kv_cache_dtype": "nvfp4",
        "max_batch_size": 64,
        "uses_resident_states": True,
        "supports_mtp": True,
        "supports_external_draft": True,
        "supports_dflash_block_size": True,
        "max_dflash_block_size": 8,
        "supports_ple_on_cpu": False,
        "reasoning_efforts": ("off", "low", "high", "xhigh"),
    },
    MUSE: {
        "kv_cache_dtypes": ("bf16", "nvfp4"),
        "default_kv_cache_dtype": "bf16",
        "max_batch_size": 64,
        "uses_resident_states": False,
        "supports_mtp": False,
        "supports_external_draft": True,
        "supports_dflash_block_size": True,
        "max_dflash_block_size": 16,
        "supports_ple_on_cpu": False,
        "reasoning_efforts": ("low", "medium", "high", "xhigh"),
    },
    HY: {
        "kv_cache_dtypes": ("bf16", "fp8"),
        "default_kv_cache_dtype": "bf16",
        "max_batch_size": 32,
        "uses_resident_states": False,
        "supports_mtp": False,
        "supports_external_draft": False,
        "supports_dflash_block_size": True,
        "max_dflash_block_size": 8,
        "supports_ple_on_cpu": False,
        "reasoning_efforts": ("high", "no_think"),
    },
    GPTOSS: {
        "kv_cache_dtypes": ("bf16",),
        "default_kv_cache_dtype": "bf16",
        "max_batch_size": 64,
        "uses_resident_states": False,
        "supports_mtp": False,
        "supports_external_draft": False,
        "supports_dflash_block_size": False,
        "max_dflash_block_size": 0,
        "supports_ple_on_cpu": False,
        "reasoning_efforts": ("low", "medium", "high"),
    },
}
_DTYPES = {arch: cap["kv_cache_dtypes"] for arch, cap in _CAPABILITIES.items()}
# q4_serve uses BackendConfig::max_batched_tokens for the runtime limits.
_MAX_BATCHED_TOKENS = 8192
_CLI_FLAGS = {
    "decode_recent_grace_steps": "--decode-grace-steps",
    "decode_steps_per_prefill_chunk": "--decode-steps-per-prefill",
}
Model = dict[str, Any]


class ProcessError(RuntimeError):
    """A message suitable for the administrator. Never include the engine environment."""

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def _has_checkpoint_files(path: Path) -> bool:
    return (path / "config.json").exists() or any(path.glob("*.safetensors"))


def _hub_snapshots(path: Path) -> Iterator[Path]:
    snapshots = path / "snapshots"
    if snapshots.is_symlink() or not snapshots.is_dir():
        return
    for revision in sorted(snapshots.iterdir()):
        if (
            not revision.is_symlink()
            and revision.is_dir()
            and not revision.name.startswith(".")
            and (revision / "config.json").exists()
        ):
            yield revision


def _directories(root: Path) -> Iterator[Path]:
    """Search explicit checkpoints, one or two nested levels under a root, and Hub snapshots."""
    if not root.is_dir() or root.is_symlink() or root.name.startswith("."):
        return
    seen: set[Path] = set()

    def emit(candidate: Path) -> Iterator[Path]:
        if candidate not in seen:
            seen.add(candidate)
            yield candidate

    if _has_checkpoint_files(root):
        yield from emit(root)
    root_snapshots = root / "snapshots"
    if not root_snapshots.is_symlink() and root_snapshots.is_dir():
        for revision in _hub_snapshots(root):
            yield from emit(revision)
        return
    for path in sorted(root.iterdir()):
        if path.is_symlink() or not path.is_dir() or path.name.startswith("."):
            continue
        if _has_checkpoint_files(path):
            yield from emit(path)
            continue
        snapshots = path / "snapshots"
        if not snapshots.is_symlink() and snapshots.is_dir():
            for revision in _hub_snapshots(path):
                yield from emit(revision)
            continue
        # Allow a second level for grouped layouts such as /var/models/org/model.
        for child in sorted(path.iterdir()):
            if child.is_symlink() or not child.is_dir() or child.name.startswith("."):
                continue
            if _has_checkpoint_files(child):
                yield from emit(child)
                continue
            for revision in _hub_snapshots(child):
                yield from emit(revision)


def _regular(path: Path, root: Path) -> bool:
    """Hub cache revisions may link to a blob in the same repository."""
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        blobs = root.parent.parent / "blobs"
        if (
            root.parent.name != "snapshots"
            or blobs.is_symlink()
            or not resolved.is_relative_to(blobs)
        ):
            return False
    return resolved.is_file() and resolved.stat().st_size > 0


def _document(path: Path, root: Path, limit: int) -> Model:
    if not _regular(path, root) or path.stat().st_size > limit:
        raise ValueError
    with path.open("rb") as stream:
        data = json.loads(stream.read(limit + 1))
    if not isinstance(data, dict):
        raise ValueError
    return data


def _checkpoint(path: Path) -> tuple[str, bool, str | None]:
    try:
        config = _document(path / "config.json", path, 2**20)
    except (OSError, ValueError, RuntimeError):
        return "unknown", False, "Missing or invalid config.json"
    archs = config.get("architectures")
    text = config.get("text_config")
    names = (
        config.get("model_type"),
        archs[0] if isinstance(archs, list) and archs else None,
        text.get("model_type") if isinstance(text, dict) else None,
    )
    tags = [name.lower() for name in names if isinstance(name, str)]
    draft = "dflash2draftmodel" in tags or "dflash_config" in config
    arch = next(
        (a for name in tags for a, aliases in _ARCHITECTURES.items() if name in aliases), "unknown"
    )
    if draft:
        # Both supported assistants report model_type=qwen3. Match their target dimensions.
        shape = (config.get("hidden_size"), config.get("vocab_size"))
        if shape == (2048, 248320):
            arch = QWEN
        elif shape == (6656, 202048):
            arch = MUSE
        else:
            return "unknown", True, "Unsupported DFlash2 target dimensions"
    elif arch == "unknown":
        return arch, False, "Unsupported architecture"
    try:
        shards = {file.name for file in path.glob("*.safetensors")}
        if not shards or not all(_regular(path / name, path) for name in shards):
            return arch, draft, "Missing or invalid safetensors weights"
        if arch == QWEN:
            # Qwen4 opens weight files without following symlinks. Its draft
            # loader also expects a specific filename when given a directory.
            if draft:
                if "model.safetensors" not in shards or (path / "model.safetensors").is_symlink():
                    return arch, True, "Qwen4 DFlash2 requires a regular model.safetensors file"
            elif any((path / name).is_symlink() for name in shards):
                return arch, False, "Qwen4 requires regular weight files without symlinks"
        index = path / "model.safetensors.index.json"
        if index.exists():
            weights = _document(index, path, 64 * 2**20).get("weight_map")
            if (
                not isinstance(weights, dict)
                or not weights
                or any(not isinstance(item, str) or item not in shards for item in weights.values())
            ):
                return arch, draft, "Missing indexed weight shards"
        if not draft:
            tokenizer = path / "tokenizer.json"
            if not tokenizer.exists():
                tokenizer = path / "tokenizer-compat" / "tokenizer.json"
            if not _regular(tokenizer, path):
                return arch, draft, "Missing tokenizer.json"
    except (OSError, ValueError, RuntimeError):
        return arch, draft, "Cannot read model files"
    return arch, draft, None


def _identifier(path: Path, seen: set[str]) -> str:
    title = path.name
    if path.parent.name == "snapshots":
        title = path.parent.parent.name.split("--")[-1] + "-" + path.name[:8]
    name = re.sub("[^A-Za-z0-9_.-]", "-", title).strip(".-")[:100] or "model"
    if name != title or name in seen:
        name += "-" + hashlib.sha256(bytes(path)).hexdigest()[:12]
    return name


def discover(
    roots: Iterable[Path], allow_dry_run: bool
) -> tuple[dict[str, Model], dict[str, Model]]:
    models: dict[str, Model] = {}
    drafts: dict[str, Model] = {}
    seen = set(_DRY_RUN)
    for path in sorted({path for root in roots for path in _directories(root)}):
        arch, draft, error = _checkpoint(path)
        if arch == "unknown" and not draft and path not in roots:
            continue
        model_id = _identifier(path, seen)
        if model_id in seen:
            raise ProcessError("Duplicate checkpoint ID. Use distinct directory names.")
        seen.add(model_id)
        item = {"id": model_id, "path": str(path), "architecture": arch}
        if draft and not error:
            drafts[model_id] = item
        else:
            models[model_id] = dict(item, dry_run=False, error=error, available=not error)
    if allow_dry_run:
        for model_id, arch in _DRY_RUN.items():
            models[model_id] = dict(
                id=model_id, path="", architecture=arch, dry_run=True, available=True, error=None
            )
    return models, drafts


def capabilities(arch: str) -> dict[str, Any]:
    """Return a copy of the static launch and feature capabilities for an architecture."""
    if arch not in _CAPABILITIES:
        raise ProcessError(f"Unsupported architecture: {arch}")
    return dict(_CAPABILITIES[arch])


def launch_flags(model: Model, options: Model, drafts: dict[str, Model]) -> list[str]:
    """Only emit known flags. Paths can come exclusively from the operator's model roots."""
    arch = model["architecture"]
    if not model["available"]:
        raise ProcessError("Model is unavailable. Check the checkpoint files.")
    if not isinstance(options, dict):
        raise ProcessError("Expected a JSON object for launch options")
    cap = capabilities(arch)
    integers = {
        "max_batch_size": (1, cap["max_batch_size"]),
        "max_kv_pages": (2, 65536),
        "max_prefill_chunk": (1, _MAX_BATCHED_TOKENS),
        "decode_recent_grace_steps": (0, 1024),
        "max_prefill_chunk_with_decode": (0, _MAX_BATCHED_TOKENS),
        "decode_steps_per_prefill_chunk": (0, 1024),
        "short_prefill_fast_tokens": (0, _MAX_BATCHED_TOKENS),
        # The CLI accepts size_t. Keep the value exact in browser JSON as well.
        "max_connections": (1, 2**53 - 1),
        "shutdown_timeout_ms": (0, 600000),
    }
    if cap["supports_dflash_block_size"]:
        integers["dflash_block_size"] = (2, cap["max_dflash_block_size"])
    if arch == QWEN:
        integers.update(
            mtp_depth=(0, 5),
            max_resident_states=(2, 1024),
            prefix_coalesce_min_tokens=(0, 1048576),
        )
    toggles = {
        "prewarm_graphs": ("--no-prewarm-graphs", "--prewarm-graphs"),
        "enable_mixed_batch": ("--disable-mixed-batch", "--enable-mixed-batch"),
    }
    flags = ["--model-id", model["id"]]
    if model["dry_run"]:
        flags += ["--dry-run", "--arch", arch]
    else:
        flags += ["--model", model["path"]]
    for key, value in options.items():
        if key in integers:
            minimum, maximum = integers[key]
            if type(value) is not int or not minimum <= value <= maximum:
                raise ProcessError(f"{key} must be an integer in [{minimum}, {maximum}]")
        elif key == "gpu_memory_utilization":
            if type(value) not in (float, int) or not 0.10 <= value <= 0.98:
                raise ProcessError("gpu_memory_utilization must be in [0.10, 0.98]")
            if "max_kv_pages" in options:
                raise ProcessError("Choose a GPU memory fraction or a fixed KV page count")
        elif key == "kv_admission_watermark":
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise ProcessError("kv_admission_watermark must be in [0, 1]")
            # The CLI rejects underflow reported by strtod.
            if 0 < value < sys.float_info.min:
                raise ProcessError("kv_admission_watermark is too small. Use 0 to disable it.")
        elif key == "log_format":
            if value not in ("text", "json"):
                raise ProcessError("log_format must be text or json")
        elif key == "kv_cache_dtype":
            if value not in _DTYPES[arch]:
                raise ProcessError("Unsupported KV cache dtype for this model")
        elif key in toggles:
            if type(value) is not bool:
                raise ProcessError(f"{key} must be a boolean")
            flags.append(toggles[key][value])
            continue
        elif key == "dflash_model":
            draft = drafts.get(value) if isinstance(value, str) else None
            if (
                not draft
                or model["dry_run"]
                or not cap["supports_external_draft"]
                or draft.get("architecture") != arch
            ):
                raise ProcessError("Choose a compatible draft model in the configured roots")
            if options.get("mtp_depth"):
                raise ProcessError("MTP and DFlash2 cannot be enabled together")
            value = draft["path"]
        else:
            raise ProcessError("Unknown or unsupported launch option")
        flags += [_CLI_FLAGS.get(key, "--" + key.replace("_", "-")), str(value)]
    if arch == QWEN and options.get("max_batch_size", 32) > options.get(
        "max_resident_states", 1024
    ):
        raise ProcessError("max_batch_size cannot exceed max_resident_states")
    return flags
