"""Verify the engine's VRAM breakdown before and after a configuration change."""

from pathlib import Path

from tests.test_runtime_config import CONFIG, dry_server, request


def test_admin_budget_preview_and_reload(tmp_path: Path) -> None:
    components = (
        "total_vram_weights_bytes",
        "ple_staging_device_bytes",
        "scratch_arena_bytes",
        "kv_cache_bytes",
        "resident_state_bytes",
        "cuda_graph_overhead_bytes",
    )
    with dry_server(tmp_path, "qwen4_moe") as port:
        current = request(port)
        patch = {"max_kv_pages": current["settings"]["max_kv_pages"] * 2}
        preview = request(port, CONFIG + "/validate", patch)
        for config in (current, preview):
            budget = config["budget"]
            assert budget["max_kv_pages"] == config["settings"]["max_kv_pages"]
            assert budget["total_vram_bytes"] == config["estimated_vram_bytes"]
            assert sum(budget[key] for key in components) == budget["total_vram_bytes"]

        assert preview["budget"]["kv_cache_bytes"] > current["budget"]["kv_cache_bytes"]
        assert request(port)["budget"] == current["budget"]
        applied = request(port, CONFIG + "/reload", patch)
        assert applied["budget"] == preview["budget"] == request(port)["budget"]
