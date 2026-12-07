// include/basalt/models/qwen4exp/kernels/kv_seal_read.cuh - the attention kernels' reads of a compressed KV
// (--kv c2b|c3b|c4b, QsaAttnPools::seal_bits). Device inlines only.
//
// A cell is either DENSE (rotated FP16 in `k_pool`/`v_pool`: the first sink pages and a ring of the recent ones) or
// SEALED (trellis codes of the rotated vectors in `seal_store`, seal_codec.hpp). A kernel keeps one "row" per cell:
// the dense pool row, or kSealedRow | (cell * kv_heads + kv_head).
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/seal_codec.hpp"

#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::kernels {

inline constexpr long long kSealedRow = 1ll << 62;

__device__ __forceinline__ long long seal_row(const QsaAttnPools& p, int cell, int kvh, int kv_heads, int page_size) {
    const int page = cell / page_size;
    if (page >= p.seal_sink_pages && cell < __ldg(p.seal_sealed)) return kSealedRow | (long long) (cell * kv_heads + kvh);
    const long long dense = page < p.seal_sink_pages ? page
                                                      : p.seal_sink_pages + (page - p.seal_sink_pages) % p.seal_ring_pages;
    return (dense * kv_heads + kvh) * page_size + cell % page_size;
}

// Values [d0, d0 + N) of a sealed row's key (value = false) or value, in the rotated domain.
template <int N>
__device__ __forceinline__ void seal_load(const QsaAttnPools& p, bool value, long long row, int kv_heads, int page_size,
                                          int d0, float* out) {
    const long long id = row & ~kSealedRow;
    const int cell = (int) (id / kv_heads), kvh = (int) (id % kv_heads);
    const int b = p.seal_bits;
    const int rel = cell - p.seal_sink_pages * page_size;
    const int t = rel % seal::BLOCK;
    const uint8_t* blk = p.seal_store + (size_t) (rel / seal::BLOCK) * (size_t) p.seal_stride +
                         (size_t) (kvh * 2 + (value ? 1 : 0)) * (size_t) seal::block_bytes(b);
    const int cbn = seal::code_bytes(b), words = cbn / 4;
    const uint32_t* code = reinterpret_cast<const uint32_t*>(blk + (size_t) t * cbn);
    const uint8_t* scales = blk + (size_t) seal::BLOCK * cbn;
    const uint8_t* mean = scales + seal::BLOCK * 2;
    const float a = seal::from_bf16(__ldg(reinterpret_cast<const uint16_t*>(scales) + t));
    const float m = seal::from_bf16(__ldg(reinterpret_cast<const uint16_t*>(mean + seal::D / 2)));
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const int d = d0 + k, bit = b * d, i = bit >> 5;
        const uint32_t w = __funnelshift_r(__ldg(code + i), __ldg(code + (i + 1 == words ? 0 : i + 1)), bit & 31) &
                           (uint32_t) (seal::CODEBOOK - 1);
        const int u = (__ldg(mean + (d >> 1)) >> ((d & 1) * 4)) & 15;
        out[k] = a * __ldg(p.seal_codebook + w) + m * (float) (u - 8);
    }
}

}  // namespace basalt::kernels
