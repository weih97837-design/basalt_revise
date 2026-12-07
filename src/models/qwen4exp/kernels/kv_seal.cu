// src/models/qwen4exp/kernels/kv_seal.cu - see include/basalt/models/qwen4exp/kernels/kv_seal.hpp.
#include "basalt/models/qwen4exp/kernels/kv_seal.hpp"
#include "basalt/models/qwen4exp/kernels/kv_seal_read.cuh"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/seal.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kv_seal: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t align16(uint64_t n) { return (n + 15) & ~15ull; }

// The scratch of `n` sequences: float rows [n][G][16][256], codes [n][G][block_bytes], a gate each; G = heads x (K, V).
struct Scratch {
    float* x;
    uint8_t* out;
    int32_t* gate;
};
Scratch scratch_of(void* base, int g, int bits, int n) {
    const uint64_t xb = align16((uint64_t) n * g * seal::BLOCK * seal::D * sizeof(float));
    const uint64_t ob = align16((uint64_t) n * g * seal::block_bytes(bits));
    uint8_t* p = (uint8_t*) base;
    return {(float*) p, p + xb, (int32_t*) (p + xb + ob)};
}

// Thread tid's share of cells [first, first + 16) of one sequence into its rows x[g = head * 2 + role][cell][d].
// `ring`: the pools are the dense ring (its page mapping), else a stage of identity layout.
__device__ void gather_block(const KvHostPools& src, bool ring, int first, int heads, int page_size, float* x, int tid,
                             int threads) {
    for (int i = tid; i < heads * seal::BLOCK * seal::D; i += threads) {
        const int h = i / (seal::BLOCK * seal::D), c = (i / seal::D) % seal::BLOCK, d = i % seal::D;
        const int cell = first + c;
        const long long page = ring ? src.dense_block(cell / page_size) : cell / page_size;
        const size_t at = (size_t) ((page * heads + h) * page_size + cell % page_size) * seal::D + d;
        x[(size_t) ((h * 2) * seal::BLOCK + c) * seal::D + d] = __half2float(__ushort_as_half(src.k_pool[at]));
        x[(size_t) ((h * 2 + 1) * seal::BLOCK + c) * seal::D + d] = __half2float(__ushort_as_half(src.v_pool[at]));
    }
}

// the segment's pools and last row, or false
__device__ bool seg_job(const QsaSegTable& t, int j, KvHostPools& host, int& row) {
    const QsaSeg sg = t.segs[j];
    if (sg.slot < 0 || sg.len <= 0) return false;
    host = t.slots[sg.slot].host;
    row = sg.first + sg.len - 1;
    return host.seal_bits != 0;
}

template <bool SEG>
__global__ void step_gather_kernel(QsaSegTable t, KvHostPools host, const int32_t* steps, int heads, int page_size,
                                   float* x, int32_t* gate) {
    const int j = blockIdx.x;
    int row = 0;
    bool go = true;
    if constexpr (SEG) go = seg_job(t, j, host, row);
    int first = 0;
    if (go) {
        first = *host.sealed;
        go = first + seal::BLOCK <= steps[row * kStepCount + kStepPos] + 1 - kKvSealLag;
    }
    if (threadIdx.x == 0) gate[j] = go ? 1 : 0;
    if (go)
        gather_block(host, true, first, heads, page_size, x + (size_t) j * heads * 2 * seal::BLOCK * seal::D,
                     threadIdx.x, blockDim.x);
}

template <bool SEG>
__global__ void step_finish_kernel(QsaSegTable t, KvHostPools host, int heads, const uint8_t* out,
                                   const int32_t* gate) {
    const int j = blockIdx.x;
    if (gate[j] == 0) return;
    int row = 0;
    if constexpr (SEG) {
        if (!seg_job(t, j, host, row)) return;
    }
    const int first = *host.sealed;
    const int bytes = heads * 2 * seal::block_bytes(host.seal_bits);
    const uint8_t* src = out + (size_t) j * bytes;
    uint8_t* dst = host.store + (size_t) ((first - kKvSealSink) / seal::BLOCK) * (size_t) host.store_stride;
    for (int i = threadIdx.x; i < bytes; i += blockDim.x) dst[i] = src[i];
    __syncthreads();
    if (threadIdx.x == 0) *host.sealed = first + seal::BLOCK;   // after the codes: a reader takes them from here on
}

// the stage: block (logical page) blockIdx.x, its K and V rows, 32 pieces of 8 values each
__global__ void stage_kernel(KvHostPools dst, KvHostPools host, QsaAttnPools p, int n_cells, int heads, int page_size) {
    const int page = blockIdx.x;
    for (int i = threadIdx.x; i < page_size * heads * (seal::D / 8); i += blockDim.x) {
        const int piece = i % (seal::D / 8), h = (i / (seal::D / 8)) % heads, c = i / (seal::D / 8) / heads;
        const int cell = page * page_size + c, d0 = piece * 8;
        if (cell >= n_cells) continue;
        const size_t to = (size_t) ((page * heads + h) * page_size + c) * seal::D + d0;
        const long long r = seal_row(p, cell, h, heads, page_size);
        if (r & kSealedRow) {
            float v[8];
            seal_load<8>(p, false, r, heads, page_size, d0, v);
            for (int e = 0; e < 8; ++e) dst.k_pool[to + e] = __half_as_ushort(__float2half_rn(v[e]));
            seal_load<8>(p, true, r, heads, page_size, d0, v);
            for (int e = 0; e < 8; ++e) dst.v_pool[to + e] = __half_as_ushort(__float2half_rn(v[e]));
        } else {
            const size_t from = (size_t) r * seal::D + d0;
            *reinterpret_cast<uint4*>(dst.k_pool + to) = *reinterpret_cast<const uint4*>(host.k_pool + from);
            *reinterpret_cast<uint4*>(dst.v_pool + to) = *reinterpret_cast<const uint4*>(host.v_pool + from);
        }
    }
}

__global__ void prefill_gather_kernel(KvHostPools stage, int first, int heads, int page_size, float* x) {
    gather_block(stage, false, first + blockIdx.x * seal::BLOCK, heads, page_size,
                 x + (size_t) blockIdx.x * heads * 2 * seal::BLOCK * seal::D, threadIdx.x, blockDim.x);
}

__global__ void set_sealed_kernel(int32_t* sealed, int value) { *sealed = value; }

QsaAttnPools read_pools(const KvHostPools& host) {
    QsaAttnPools p;
    p.k_pool = host.k_pool;
    p.v_pool = host.v_pool;
    p.seal_bits = host.seal_bits;
    p.seal_sink_pages = host.sink_blocks;
    p.seal_ring_pages = host.ring_blocks;
    p.seal_store = host.store;
    p.seal_stride = host.store_stride;
    p.seal_sealed = host.sealed;
    p.seal_codebook = host.codebook;
    return p;
}

template <bool SEG>
void step_launch(const QsaSegTable& t, const KvHostPools& host, int n_seg, const int32_t* steps, const QsaShapes& s,
                 void* scratch, void* stream) {
    const int heads = (int) s.n_head_kv, g = heads * 2;
    const Scratch sc = scratch_of(scratch, g, host.seal_bits, n_seg);
    cudaStream_t st = (cudaStream_t) stream;
    step_gather_kernel<SEG><<<n_seg, 256, 0, st>>>(t, host, steps, heads, (int) s.page_size, sc.x, sc.gate);
    check("step gather");
    // the rows in the ring are rotated already (no signs); a sequence with nothing to seal costs two empty launches
    seal_encode_blocks(sc.x, n_seg * g, host.seal_bits, host.codebook, nullptr, sc.out, stream, sc.gate, g);
    step_finish_kernel<SEG><<<n_seg, 256, 0, st>>>(t, host, heads, sc.out, sc.gate);
    check("step finish");
}

}  // namespace

uint64_t kv_seal_store_bytes(const QsaShapes& s, int bits, int64_t max_cells) {
    const int64_t blocks = std::max<int64_t>(1, (std::max<int64_t>(0, max_cells - kKvSealSink) + seal::BLOCK - 1) / seal::BLOCK);
    return (uint64_t) blocks * (uint64_t) s.n_head_kv * 2 * (uint64_t) seal::block_bytes(bits);
}

uint64_t kv_seal_scratch_bytes(const QsaShapes& s, int bits, int n_seg) {
    const int g = (int) s.n_head_kv * 2;
    return align16((uint64_t) n_seg * g * seal::BLOCK * seal::D * sizeof(float)) +
           align16((uint64_t) n_seg * g * seal::block_bytes(bits)) + align16((uint64_t) n_seg * sizeof(int32_t));
}

void kv_seal_step(const KvHostPools& host, const int32_t* step, const QsaShapes& s, void* scratch, void* stream) {
    step_launch<false>(QsaSegTable{}, host, 1, step, s, scratch, stream);
}

void kv_seal_step_seg(const QsaSegTable& t, const KvHostPools& any, const int32_t* steps, const QsaShapes& s,
                      void* scratch, void* stream) {
    if (t.n_seg <= 0) return;
    step_launch<true>(t, any, t.n_seg, steps, s, scratch, stream);
}

void kv_seal_stage(const KvHostPools& stage, const KvHostPools& host, int64_t n_cells, const QsaShapes& s, void* stream) {
    if (n_cells <= 0) return;
    const int64_t pages = (n_cells + s.page_size - 1) / s.page_size;
    stage_kernel<<<(unsigned) pages, 128, 0, (cudaStream_t) stream>>>(stage, host, read_pools(host), (int) n_cells,
                                                                      (int) s.n_head_kv, (int) s.page_size);
    check("stage");
}

void kv_seal_prefill(const KvHostPools& host, const KvHostPools& stage, int64_t n_cells, const QsaShapes& s,
                     void* scratch, uint64_t scratch_bytes, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    int32_t first = 0;
    if (cudaMemcpyAsync(&first, host.sealed, sizeof(first), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        check("read the sealed count");
    int64_t count = (n_cells - kKvSealLag - first) / seal::BLOCK;
    if (count <= 0) return;
    const int heads = (int) s.n_head_kv, g = heads * 2, bits = host.seal_bits;
    const int64_t bytes = (int64_t) g * seal::block_bytes(bits);
    const int64_t batch = (int64_t) (scratch_bytes / kv_seal_scratch_bytes(s, bits, 1));
    if (batch < 1) {
        basalt::log::error("basalt", "kv_seal: the prompt path's scratch holds no seal block");
        std::exit(1);
    }
    for (; count > 0;) {
        const int n = (int) std::min<int64_t>(count, batch);
        const Scratch sc = scratch_of(scratch, g, bits, n);
        prefill_gather_kernel<<<n, 256, 0, st>>>(stage, first, heads, (int) s.page_size, sc.x);
        check("prefill gather");
        seal_encode_blocks(sc.x, n * g, bits, host.codebook, nullptr, sc.out, stream);
        // one row per block: in a shared range the next block is store_stride on, not right behind
        if (cudaMemcpy2DAsync(host.store + (size_t) ((first - kKvSealSink) / seal::BLOCK) * (size_t) host.store_stride,
                              (size_t) host.store_stride, sc.out, (size_t) bytes, (size_t) bytes, (size_t) n,
                              cudaMemcpyDeviceToDevice, st) != cudaSuccess)
            check("store");
        first += n * seal::BLOCK;
        count -= n;
    }
    set_sealed_kernel<<<1, 1, 0, st>>>(host.sealed, first);
    check("sealed");
}

void kv_seal_reset(const KvHostPools& host, void* stream) {
    set_sealed_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(host.sealed, kKvSealSink);
    check("reset");
}

}  // namespace basalt::kernels
