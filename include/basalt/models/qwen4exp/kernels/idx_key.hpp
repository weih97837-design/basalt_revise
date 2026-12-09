// include/basalt/models/qwen4exp/kernels/idx_key.hpp - how a pooled indexer key is stored.
//
// The pooled keys (one row of idx_dim values for every idx_block cells of every QSA layer) and the spare row that is
// copied among them are IEEE binary16, half the size of the FP32 they are computed in. A struct, so that a kernel
// cannot read or write one as a float by accident.
#pragma once

#include <cstdint>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#endif

namespace basalt::kernels {

struct IdxKey {
    uint16_t bits;
};

#ifdef __CUDACC__
// A test build's BASALT_QUARK_IDX (idx_quant.hpp): every pooled key is rounded through FP8 (E4M3, mode 1) or INT8 with an
// FP16 scale a 32 values (mode 2) as it is stored, and kept as FP16, to measure what the cheaper formats would cost.
// One copy a translation unit; each sets its own through idx_quant_set_* before any kernel runs.
static __constant__ int c_idx_quant;
static inline void idx_quant_push(int mode) { cudaMemcpyToSymbol(c_idx_quant, &mode, sizeof mode); }

// The mode is the same for the whole block; mode 2 reads the other lanes of the warp (32 consecutive dimensions).
__device__ __forceinline__ float idx_quant_round(float v) {
    const int mode = c_idx_quant;
    if (mode == 1) {
        const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
        return __half2float(__half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3)));
    }
    float a = fabsf(v);
    const unsigned active = __activemask();
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(active, a, o));
    const float s = __half2float(__float2half_rn(a / 127.0f));
    return s > 0.0f ? fminf(fmaxf(rintf(v / s), -127.0f), 127.0f) * s : 0.0f;
}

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

__device__ __forceinline__ void key_store(IdxKey* p, float v) {
    if (c_idx_quant != 0) v = idx_quant_round(v);
    p->bits = __half_as_ushort(__float2half_rn(v));
}
#endif

}  // namespace basalt::kernels
