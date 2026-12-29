"""Run the CPU-only weight reader against synthetic, sparse safetensors."""

from __future__ import annotations

import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

MIB = 1 << 20


@pytest.fixture
def reader() -> Path:
    binary = Path(__file__).resolve().parents[1] / os.environ.get("Q4_BUILD_DIR", "build") / "q4_weight_io"
    if not binary.is_file():
        pytest.skip("Build q4_weight_io to exercise the native reader")
    return binary


def write_shard(path: Path, tensors: dict[str, int]) -> None:
    header = {}
    offset = 0
    for name, size in tensors.items():
        header[name] = {"dtype": "U8", "shape": [size], "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as output:
        output.write(struct.pack("<Q", len(encoded)))
        output.write(encoded)
        output.truncate(output.tell() + offset)


def run(reader: Path, path: Path, *args: str, expected: int = 0) -> dict[str, int]:
    result = subprocess.run(
        [str(reader), "--model", str(path), *args],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True, text=True, check=False, timeout=15,
    )
    assert result.returncode == expected, result.stderr
    return json.loads(result.stdout) if not expected else {}


def test_full_weight_io(reader: Path, tmp_path: Path) -> None:
    for i in range(4):
        write_shard(tmp_path / f"host{i}.safetensors", {
            f"model.layers.{i}.engram_layer.multi_head_embedding.embedding.weight": 4096,
        })
    write_shard(tmp_path / "device.safetensors", {
        "model.layers.1.engram_layer.lookup_table": 64,
        "model.layers.2.mlp.experts.gate_up_proj_packed": 2 * MIB + 8,
        "model.layers.3.self_attn.o_proj.weight": 40,
        "model.dfly_layers.logit_correction.down_proj.weight_shape": 16,
    })
    for flags in [(), ("--direct",)]:
        stats = run(reader, tmp_path, "--full-hy41", "--chunk-mib", "1", *flags)
        assert stats["shards"] == 1 and stats["tensors"] == 2
        assert stats["bytes"] == stats["direct_bytes"] + stats["buffered_bytes"] == 2 * MIB + 48
        assert stats["direct_reads"] + stats["buffered_reads"] == 4
        assert stats["buffered_bytes"] >= 48
        if not flags:
            assert stats["direct_reads"] == 0
    run(reader, tmp_path, "--full-hy41", "--sample-mib", "1", expected=1)


def test_bounded_weight_io(reader: Path, tmp_path: Path) -> None:
    for i in range(2):
        write_shard(tmp_path / f"part{i}.safetensors", {
            f"model.layers.{i}.mlp.experts.gate_up_proj_packed": 512 * MIB,
        })
    args = ("--shards", "2", "--sample-mib", "4")
    stats = run(reader, tmp_path, *args, "--start-mib", "510")
    assert stats["bytes"] == 4 * MIB and stats["threads"] == 2
    run(reader, tmp_path, *args, "--start-mib", "511", expected=1)
    run(reader, tmp_path, "--full-hy41", expected=1)
    run(reader, tmp_path, "--threads", "0", expected=1)
