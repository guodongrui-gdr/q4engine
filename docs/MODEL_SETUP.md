# Model setup for Q4Engine 0.2.0

Start with Qwen4 in text mode. It can generate tokens without a separate draft model. The [build instructions](../README.md) cover Linux and CUDA setup. The reference GPU is the RTX PRO 6000 Blackwell 96 GiB (SM120). Download sizes below describe disk usage only.

## Choose a checkpoint

Q4Engine distributes engine code. Obtain weights, tokenizers and configuration files from their publishers and review the terms for each repository. Each link pins a Hugging Face revision for reproducible downloads. GPU validation of these specific downloads is pending.

| Role | Repository and pinned revision | Publisher terms |
|---|---|---|
| Qwen4 target, about 60.2 GB | [Qwen/Qwen4-35B-A3B-FP8 · 96ea0a8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e) | Apache 2.0 |
| Optional Qwen4 DFlash2 | [RadixArk/Qwen4-35B-A3B-Dflash2 · 162f0a5](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) | Apache 2.0 |
| Muse target, about 17.4 GB total files (15.67 GB text weights; +1.87 GB with DFlash2-16 assistant) | [meta-models/Muse-Glimmer-1.5-30B-NVFP4 · 10be8b0](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/tree/10be8b0abc62ea899ac715f7d9ad29517b203604) | Apache 2.0 and publisher usage policy |
| Optional Muse DFlash2, about 1.87 GB | [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant · 29586ef](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43) | Apache 2.0 and publisher usage policy |
| Hy4.1 target, about 215 GB | [tencent/Hy4.1-flash-INT4 · 511b370](https://huggingface.co/tencent/Hy4.1-flash-INT4/tree/511b3709fccd1889fbc2f5abb8b957fbdbaf1872) | Tencent Hy License 1.0 |
| gpt-oss-120b target, about 61 GB | [openai/gpt-oss-120b · b5c939d](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a) | Apache 2.0 and publisher usage policy |

For a different model, use its repository ID and the full revision from its link in the download command below. Keep each snapshot in its own directory. Pass a target directory to `--model` and a matching optional draft directory to `--dflash-model`. Use `--dflash-block-size 8` for Qwen4 or `16` for Muse. Qwen4 MTP uses the target checkpoint alone.

## Download Qwen4

Run from the repository root in Bash. The optional [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) uses the Hugging Face cache outside the project by default. If you already have the checkpoint, skip the download and set `Q4_MODEL_DIR` to its root. Keep the completed model directory read-only.

```bash
python3 -m venv .local/model-download
.local/model-download/bin/python -m pip install huggingface_hub
repo=Qwen/Qwen4-35B-A3B-FP8
revision=96ea0a8503cae69ab63ba4710bce595e50d2998e
model_dir=$(.local/model-download/bin/hf download "$repo" --revision "$revision" --quiet) &&
  export Q4_MODEL_DIR="$model_dir"
```

## Check the files without a GPU

The following read-only check verifies basic dimensions, the compatibility tokenizer and the presence of all 33 indexed shards. It catches missing files and small Git LFS pointers. It cannot establish tensor accuracy or detect every damaged file.

```bash
python3 - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["Q4_MODEL_DIR"])
config = json.loads((root / "config.json").read_text())
text = config["text_config"]
if config["model_type"] != "qwen4_moe" or (
    text["num_hidden_layers"], text["hidden_size"], text["num_experts"], text["vocab_size"]
) != (40, 2048, 256, 248320):
    raise SystemExit("Unexpected Qwen4 configuration")
for name in ("generation_config.json", "tokenizer-compat/tokenizer.json"):
    json.loads((root / name).read_text())
index = json.loads((root / "model.safetensors.index.json").read_text())
shards = set(index["weight_map"].values())
expected = {f"model-{i:05d}-of-00033.safetensors" for i in range(1, 34)}
if shards != expected:
    raise SystemExit("Unexpected shard list")
for name in sorted(shards):
    if (root / name).stat().st_size < 1_000_000:
        raise SystemExit(f"Check download of {name}")
print("Found Qwen4 configuration, tokenizer and 33 shards")
PY
```

With the CPU-only build, check prompt encoding and the memory estimate. This simulates generation. Only a live run checks the CUDA backend and loads the weights for inference.

```bash
unset Q4_DFLASH_MODEL_DIR Q4_WEIGHTS_INDEX
CUDA_VISIBLE_DEVICES='' ./build-cpu/q4_cli --model "${Q4_MODEL_DIR:?}" \
  --dry-run --print-budget --prompt "1+2=" --max-tokens 8 --greedy --json
```

Expect JSON with `mode` set to `dry-run`, nonempty `prompt_ids` and a `budget` object. If the tokenizer cannot load, check that the model root contains the original `tokenizer-compat/` directory.

## Generate text on an idle GPU

Use the CUDA build during an authorized exclusive GPU window. Run the baseline first.

```bash
flock /tmp/q4_gpu.lock ./build/q4_cli --model "${Q4_MODEL_DIR:?}" \
  --prompt "1+2=" --max-tokens 64 --greedy --json
```

Check for `mode` set to `cuda`, `architecture` set to `qwen4_moe` and nonempty `output_ids`. Repeat with `--mtp-depth 3` and compare `output_ids` token by token for the same prompt. Record the engine commit, checkpoint revision and command when reporting results.

## Compare model configurations

Run `sha256sum "$Q4_MODEL_DIR/config.json"` and compare the result with the reference configurations below. A matching configuration alone cannot identify a weight revision.

| Checkpoint | SHA-256 of config.json |
|---|---|
| Qwen4 | `fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f` |
| Qwen4 DFlash2 | `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` |
| Muse | `9d3946613433099a0ef754071e75d04ffec69cc844d839bd2c91602bc9fa869e` |
| Muse DFlash2 | `f9fc7c8777e92da5c9802b34b0940f57500080cb78f413ac59a867b2c6e45b53` |
| Hy4.1 | `2b8f40a51f6e9aae56e5671d1d53a2728609e44a147ab1ed74e885b19b8af001` |
| gpt-oss-120b | `933aeb666a3fd851133ddd7686414f369bc564c4185fb5704416550879f10566` |
