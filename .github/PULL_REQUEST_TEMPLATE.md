## Summary

<!-- Describe what this PR changes and why. -->

## Type of Change

- [ ] Bug fix
- [ ] Performance optimization (include before/after measurements below)
- [ ] New feature / model support
- [ ] Refactoring / cleanup
- [ ] Documentation / ops / CI

## Verification Checklist

- [ ] Built cleanly with `-j4` (no new warnings; `nvcc` capped to 2 concurrent jobs).
- [ ] `./scripts/verify.sh` passed (or CPU-only build + `ctest -L cpu --no-tests=error --output-on-failure` if no CUDA toolchain is available).
- [ ] **If CUDA kernels (`.cu`/`.cuh`) were modified:** `./scripts/run_gpu_sanitizers.sh --sass-only --build-dir build` passed with `STACK:0`, `LOCAL:0`, `LDL/STL:0`, `STG.E.EF:0`, `TF32:0`.
- [ ] **If concurrency, memory, HTTP/SSE, or Python SDK code was modified:** relevant ASan/TSan (`./scripts/run_ci_sanitizers.sh`) and `python3 -m pytest -q` checks passed.
- [ ] Precision baselines preserved (FP8 E4M3 + FP32 `128x128` scales for MoE, BF16 + FP32 accumulation for dense/`lm_head`, FP32 GDN state, lossless speculative verification).
- [ ] No secrets, personal paths, or temporary artifacts (`.local/`) included.

## Benchmarks / Test Evidence

<!-- For performance or GPU changes, paste hardware, exact command, and before/after numbers. -->
