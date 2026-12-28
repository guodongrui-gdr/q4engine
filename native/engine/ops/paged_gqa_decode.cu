// Q4Engine SM120 Paged GQA Decode / Speculative Verify & DFlash2 Attention Operations
// Target hardware: NVIDIA RTX PRO 6000 Blackwell (SM120, 120a-real with 120-real fallback, CUDA 13.0)
// SASS Red Lines: STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.

#include "engine/ops/paged_gqa_attn.hpp"

#if Q4_GQA_HAS_CUDA
#include "engine/ops/paged_gqa_attn_common.cuh"
#include "engine/ops/paged_gqa_decode.cuh"
#endif
