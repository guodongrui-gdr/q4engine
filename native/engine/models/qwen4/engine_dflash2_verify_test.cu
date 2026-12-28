#include "engine/models/qwen4/dflash2_selector_kernel.cuh"
#include "engine/ops/sm120_primitives.cuh"
#include "engine/models/qwen4/dflash2_verify_topk_kernel.cuh"

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

namespace q4::engine {

void launch_dflash2_selector_test(
    const DFlash2DraftParams& p, const q4::BF16* hp, const float* scores,
    const q4::BF16* pred, const q4::BF16* succ, cudaStream_t stream) {
    launch_pdl_kernel_ex(p.greedy ? dflash2_candidate_selector_kernel<true>
                                  : dflash2_candidate_selector_kernel<false>,
                         dim3(p.batch_size), dim3(256), stream,
                         hp, p.out_cand_ids, scores, pred, succ, p.anchor_token_ids,
                         p.temperatures, p.top_ps, p.selector_uniforms, p.out_draft_tokens,
                         p.out_draft_probs, p.out_expected_accept, p.batch_size, p.block_size - 1);
}

void launch_dflash_verify_topk_test(
    const float* vals, const int32_t* ids, const int32_t* drafts,
    const int32_t* candidates, const float* probs, const float* temps,
    const int32_t* ks, const float* ps, const double* accept, const double* sample,
    int batch, int len, int width, const int32_t* starts, DFlash2VerifyDeviceOutput* results,
    int32_t* counts, int32_t* accepted, int32_t* anchors, int32_t* prefixes, cudaStream_t stream,
    const int32_t* slots, int max_slots) {
    if (slots) {
        dflash_verify_stochastic_from_topk_kernel<true><<<batch, (len + 1) * 32, 0, stream>>>(
            vals, ids, drafts, candidates, probs, slots, max_slots, temps, ks, ps, accept, sample,
            batch, len, width, batch, starts, results, counts, accepted, anchors, prefixes);
    } else {
        dflash_verify_stochastic_from_topk_kernel<false><<<batch, (len + 1) * 32, 0, stream>>>(
            vals, ids, drafts, candidates, probs, nullptr, 0, temps, ks, ps, accept, sample,
            batch, len, width, batch, starts, results, counts, accepted, anchors, prefixes);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

} // namespace q4::engine

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
