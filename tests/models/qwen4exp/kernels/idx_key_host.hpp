// Host-side conversion for the indexer's keys (idx_key.hpp: FP16, or FP8 with BASALT_IDX_FP8), shared by the GPU parity tests.
#pragma once

#include "basalt/models/qwen4exp/kernels/idx_key.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace idx_key_test {

#if defined(BASALT_IDX_FP8)
inline basalt::kernels::IdxKey key_of(float v) {
    basalt::kernels::IdxKey k;
    k.bits = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return k;
}

inline float key_value(basalt::kernels::IdxKey k) {
    const __half_raw r = __nv_cvt_fp8_to_halfraw(k.bits, __NV_E4M3);
    __half h;
    std::memcpy(static_cast<void*>(&h), &r.x, 2);
    return __half2float(h);
}
#else
inline basalt::kernels::IdxKey key_of(float v) {
    const __half h = __float2half_rn(v);
    basalt::kernels::IdxKey k;
    std::memcpy(&k.bits, &h, 2);
    return k;
}

inline float key_value(basalt::kernels::IdxKey k) {
    __half h;
    std::memcpy(static_cast<void*>(&h), &k.bits, 2);  // GCC: __half has a protected member
    return __half2float(h);
}
#endif

/// The value a key holds after being stored.
inline float key_round(float v) { return key_value(key_of(v)); }

inline std::vector<basalt::kernels::IdxKey> to_keys(const std::vector<float>& v) {
    std::vector<basalt::kernels::IdxKey> k(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) k[i] = key_of(v[i]);
    return k;
}

inline std::vector<float> from_keys(const std::vector<basalt::kernels::IdxKey>& k) {
    std::vector<float> v(k.size());
    for (std::size_t i = 0; i < k.size(); ++i) v[i] = key_value(k[i]);
    return v;
}

}  // namespace idx_key_test
