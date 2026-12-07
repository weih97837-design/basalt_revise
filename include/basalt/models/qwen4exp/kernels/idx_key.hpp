// include/basalt/models/qwen4exp/kernels/idx_key.hpp - how a pooled indexer key is stored.
//
// The pooled keys (one row of idx_dim values for every idx_block cells of every QSA layer) and the spare row that is
// copied among them are IEEE binary16, half the size of the FP32 they are computed in. A struct, so that a kernel
// cannot read or write one as a float by accident.
#pragma once

#include <cstdint>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

namespace basalt::kernels {

struct IdxKey {
    uint16_t bits;
};

#ifdef __CUDACC__
__device__ __forceinline__ float key_load(const IdxKey* p) { return __half2float(__ushort_as_half(p->bits)); }

__device__ __forceinline__ float4 key_unpack4(uint2 v) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

/// Four values from `p`, which is 8-byte aligned.
__device__ __forceinline__ float4 key_load4(const IdxKey* p) { return key_unpack4(*reinterpret_cast<const uint2*>(p)); }
__device__ __forceinline__ float4 key_ldg4(const IdxKey* p) {
    return key_unpack4(__ldg(reinterpret_cast<const uint2*>(p)));
}

__device__ __forceinline__ void key_store(IdxKey* p, float v) { p->bits = __half_as_ushort(__float2half_rn(v)); }
#endif

}  // namespace basalt::kernels
