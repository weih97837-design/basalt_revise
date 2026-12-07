// Host-side conversion for the indexer's FP16 keys (idx_key.hpp), shared by the GPU parity tests.
#pragma once

#include "basalt/models/qwen4exp/kernels/idx_key.hpp"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace idx_key_test {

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
