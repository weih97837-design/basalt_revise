// include/basalt/models/qwen4exp/kernels/kv_seal_read.cuh - the attention kernels' reads of a compressed KV
// (--kv quark, QsaAttnPools::quark). Device inlines only.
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

// Values [d0, d0 + N) of a sealed row's key (value = false) or value, in the rotated domain. N = 8: d0 is a multiple of 8.
template <int N>
__device__ __forceinline__ void seal_load(const QsaAttnPools& p, bool value, long long row, int kv_heads, int page_size,
                                          int d0, float* out) {
    const long long id = row & ~kSealedRow;
    const int cell = (int) (id / kv_heads), kvh = (int) (id % kv_heads);
    const int b = value ? seal::value_bits(p.quark) : seal::key_bits(p.quark);
    const int rel = cell - p.seal_sink_pages * page_size;
    const int t = rel % seal::BLOCK;
    const int sb = rel / seal::BLOCK;
    const uint8_t* base = p.seal_store + (size_t) sb * (size_t) p.seal_stride;
    if (p.seal_map != nullptr) {
        const int slot_at = __ldg(p.seal_map + sb);
        if (slot_at >= 0)
            base = p.seal_cache_ext != nullptr && slot_at >= p.seal_cache_floor
                       ? p.seal_cache_ext + (size_t) (slot_at - p.seal_cache_floor) * (size_t) p.seal_stride
                       : p.seal_cache + (size_t) slot_at * (size_t) p.seal_stride;
    }
    const uint8_t* blk = base +
                         (value ? (size_t) kv_heads * seal::key_bytes(p.quark) + (size_t) kvh * seal::value_bytes(p.quark)
                                : (size_t) kvh * seal::key_bytes(p.quark));
    const int cbn = seal::code_bytes(b), words = cbn / 4;
    const uint32_t* code = reinterpret_cast<const uint32_t*>(blk + (size_t) t * cbn);
    const uint8_t* scales = blk + (size_t) seal::BLOCK * cbn;
    const uint8_t* mean = scales + seal::BLOCK * 2;
    const float a = seal::from_bf16(__ldg(reinterpret_cast<const uint16_t*>(scales) + t));
    // one 16-byte load: the means' scale, then the block's seal::PATCHES patches (a record is 16-byte aligned)
    const uint4 tail = __ldg(reinterpret_cast<const uint4*>(mean + seal::D / 2));
    [[maybe_unused]] const uint32_t tw[4] = {tail.x, tail.y, tail.z, tail.w};
    const float m = seal::from_bf16(static_cast<uint16_t>(tail.x & 0xFFFFu));
    if constexpr (N == 8) {
        // The eight windows span at most 7 * 4 + 10 = 38 bits from an offset of at most 24: two code words, read once.
        // The eight means are one word. (The windows past the row's end wrap to its first word.)
        const int bit = b * d0, i = bit >> 5;
        const unsigned long long two =
            (unsigned long long) __ldg(code + i) | ((unsigned long long) __ldg(code + (i + 1 == words ? 0 : i + 1)) << 32);
        const unsigned long long bits = two >> (bit & 31);
        const uint32_t means = __ldg(reinterpret_cast<const uint32_t*>(mean) + (d0 >> 3));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t w = (uint32_t) (bits >> (b * k)) & (uint32_t) (seal::CODEBOOK - 1);
            const int u = (means >> (4 * k)) & 15;
            out[k] = a * __ldg(p.seal_codebook + w) + m * (float) (u - 8);
        }
        const int group = (t * seal::D + d0) >> 3;
        if constexpr (seal::PATCHING) {
#pragma unroll
            for (int j = 1; j <= seal::PATCHES; ++j) {
                const uint32_t h = (tw[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu;
                if ((seal::patch_index(h) >> 3) == group) out[h & 7u] += seal::patch_value(h, a);
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const int d = d0 + k, bit = b * d, i = bit >> 5;
            const uint32_t w = __funnelshift_r(__ldg(code + i), __ldg(code + (i + 1 == words ? 0 : i + 1)), bit & 31) &
                               (uint32_t) (seal::CODEBOOK - 1);
            const int u = (__ldg(mean + (d >> 1)) >> ((d & 1) * 4)) & 15;
            out[k] = a * __ldg(p.seal_codebook + w) + m * (float) (u - 8);
        }
        const int first = t * seal::D + d0;
        if constexpr (seal::PATCHING) {
#pragma unroll
            for (int j = 1; j <= seal::PATCHES; ++j) {
                const uint32_t h = (tw[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu;
                const int k = seal::patch_index(h) - first;
                if (k >= 0 && k < N) out[k] += seal::patch_value(h, a);
            }
        }
    }
}

}  // namespace basalt::kernels
