// include/basalt/models/qwen4exp/kernels/router_top10.hpp - the MoE router, host-callable.
//
// logits (n_tokens, n_expert) -> the top-k experts per token with renormalised weights.  Semantics are
// the reference router's: softmax over ALL experts, stable descending argsort (ties break by index), gather,
// then renormalise with ggml's 2**-14 lower clamp.
//
// The BF16 GEMV that PRODUCES the logits is a separate kernel and is not here; this handles the routing only,
// which is why `logits` is taken as an f32 buffer the caller has already filled.
#pragma once

#include <cstdint>

namespace basalt::kernels {

// `stream` may be null, in which case the call synchronises before returning.  `ids` is (n_tokens, k) int32 and
// `weights` is (n_tokens, k) f32, both device pointers.  k must be <= 64.
/// `renorm` false leaves the ten weights as the softmax's probabilities (a router whose config does not renormalise).
void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                  void* stream, bool renorm = true);

// ---- A test build's experiment: route more experts per token than the model was trained with (BASALT_MOE_TOPK) and,
// with BASALT_MOE_LAMBDA, keep the model's own picks as they are and add the extra ones at a small weight.
//
// The router hands back the picks best first with the weights renormalised over all k of them.  With a lambda the
// first `base` picks get their own renormalisation back (what the model computes with its own top-`base`), and the
// remaining picks are renormalised among themselves and scaled by lambda, so lambda 0 is the unmodified model and
// lambda 1 gives the extras as much weight in total as the model's own picks.  No lambda (negative): the plain top-k
// with the weights renormalised over k, which the router already did.
#if defined(__CUDACC__)
#define BASALT_MOE_EXTRA_HD __host__ __device__
#else
#define BASALT_MOE_EXTRA_HD
#endif
/// One token's k weights, best first.  `lambda` < 0 or k <= base leaves them as they are.
BASALT_MOE_EXTRA_HD inline void moe_extra_weights(float* w, int k, int base, float lambda) {
    if (lambda < 0.0f || k <= base || base < 1) return;
    float head = 0.0f, tail = 0.0f;
    for (int i = 0; i < base; ++i) head += w[i];
    for (int i = base; i < k; ++i) tail += w[i];
    const float head_scale = head > 0.0f ? 1.0f / head : 0.0f;
    const float tail_scale = tail > 0.0f ? lambda / tail : 0.0f;
    for (int i = 0; i < base; ++i) w[i] *= head_scale;
    for (int i = base; i < k; ++i) w[i] *= tail_scale;
}
/// The switches: `k` picks a token (0: the model's own), the model's own count `base`, `lambda` (< 0: none).
void moe_extra_set(int k, int base, float lambda);
int moe_extra_k();
int moe_extra_base();
float moe_extra_lambda();
/// Applies moe_extra_weights to `n_tokens` rows of k weights (device); a no-op when the experiment is off, or has no
/// lambda.  Call it right after the router, before anything reads the weights.
void moe_extra_reweight(float* weights, int n_tokens, int k, void* stream);


}  // namespace basalt::kernels
