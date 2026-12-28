# Muse-Glimmer-1.5-30B-NVFP4 on SM120

The Muse plugin runs text inference on a single Blackwell GPU. It uses local and global attention with a paged KV cache. The optional DFlash2-16 assistant proposes a block of tokens for the target model to verify.

## Architecture

| Component | Specification |
|---|---|
| Backbone | 52 layers, hidden width 6,656, MLP width 19,968, vocabulary size 202,048 and context length 1,048,576. Muse uses no recurrent states. |
| Grouped-query attention | 32 query heads share two KV heads. Each head has 128 dimensions. The 13 layers with zero-based index `i % 4 == 3` use global attention without positional encoding. The other 39 layers attend to the last 2,048 tokens. |
| NVFP4 weights | The low nibble encodes the even element and the high nibble encodes the odd element. Multiply each E2M1 value by its group's FP8 E4M3FN `weight_scale` and the FP32 `weight_scale_2`. Each group contains 16 elements. |
| Normalization | After lookup, `embed_norm` uses FP32 with `eps = 1e-5` and no learned weights or `sqrt(H)` scaling. Within each layer, RMSNorm uses `1 + w` with `eps = 1e-5` before a block and `1e-8` after it. The final norm uses `w` and `eps = 1e-5`. |
| Attention and gating | Apply FP32 QK RMSNorm with `eps = 1e-5` before rotary encoding. Local layers use half-split rotary encoding with `theta = 500000`. Attention uses `3.87 / sqrt(128)` as its scale. Multiply by `sigmoid(gate_proj(x1))` before `o_proj`. |
| Target `lm_head` | `20.0 * tanh((raw_logit * 0.19611613513818404) / 20.0)` |
| Global KV cache | Each page holds 256 tokens. BF16 pages occupy 3,407,872 bytes. NVFP4 pages occupy 958,464 bytes. |
| DFlash2-16 | Five layers with 32 query heads, eight KV heads, head width 128 and mask token ID 201818. The assistant uses the raw target embedding and output head, plus the hidden states after target layers 1, 13, 25, 37 and 49 (zero-based). |
| Draft attention and selection | A 16-token block uses bidirectional attention within the block and a causal prefix window with `window_left = 2047`. A grouped causal convolution uses kernel size 2 and 16 groups. The rank-256 candidate selector returns 16 candidates. The target head performs final block verification. |

## Implementation

- [Weight loading](../native/engine/models/muse/weights.cu) reads text tensors into pinned host memory and rearranges scales on the GPU into the hardware's `128 × 4` layout. The text loader skips vision tensors.
- [NVFP4 matrix multiplication](../native/engine/ops/nvfp4_gemm.hpp) supports 16-bit and 4-bit activations. The output projection can select the greedy token or top-K candidates without writing a full vocabulary vector to global memory.
- [Paged attention](../native/engine/ops/paged_gqa_attn.hpp) supports BF16 and NVFP4 global KV pages. Prefill sizes the attention grid to the longest sequence append in the batch.
- [DFlash2](../native/engine/models/muse/dflash2.cu) prepares target features asynchronously and captures draft computation in a CUDA Graph. The [engine](../native/engine/models/muse/engine.cu) can discard an unaccepted draft suffix by adjusting the sequence length.
- The [chat adapter](../native/engine/tokenizer/chat_adapter.cpp) handles O200k tokenization, reasoning effort and tool definitions. It separates `to=self` reasoning, `to=commentary` and `to=user` content, and `<atem:function_calls>` tool calls. Tokens `200001` and `200008` stop generation. Token `200007` marks the end of a message.

## Running Muse

Follow the [model setup guide](MODEL_SETUP.md) to obtain the target and assistant. Set these paths in Bash and keep both directories read-only. Run the memory estimate with the [CPU build](../README.md).

```bash
export Q4_MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4
export Q4_DFLASH_MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant
./build-cpu/q4_cli --model "$Q4_MODEL_DIR" --dry-run --print-budget --json
```

The following examples require the CUDA build and exclusive access to an idle GPU. Run one command at a time. Stop the server before running the benchmark.

```bash
muse=(--model "$Q4_MODEL_DIR" --dflash-model "$Q4_DFLASH_MODEL_DIR" --dflash-block-size 16)

flock /tmp/q4_gpu.lock ./build/q4_cli "${muse[@]}" \
  --prompt $'def fibonacci(n):\n' --max-tokens 128 --greedy

flock /tmp/q4_gpu.lock ./build/q4_serve "${muse[@]}" \
  --host 127.0.0.1 --port 31004 --model-id Muse-Glimmer-1.5-30B-NVFP4 \
  --max-batch-size 32 --max-kv-pages 540

flock /tmp/q4_gpu.lock ./build/q4_bench "${muse[@]}" --mode muse \
  --prompt-preset real --decode-steps 64 --kv-cache-dtype bf16 --max-kv-pages 540 --json
```

To generate text without a draft model, unset `Q4_DFLASH_MODEL_DIR` and pass only `--model "$Q4_MODEL_DIR"` in place of the `muse` array. Use `--kv-cache-dtype nvfp4` to store the global KV cache in NVFP4. See the [inference guide](INFERENCE_OPTIMIZATION.md) for metric definitions.
