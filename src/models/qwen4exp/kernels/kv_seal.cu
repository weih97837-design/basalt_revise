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

// The scratch of `n` sequences: float rows [K, V][n][heads][16][256], codes [n][heads][key_bytes] and then
// [n][heads][value_bytes] (the two widths are two runs of the encoder), a gate each.
struct Scratch {
    float* x_k;
    float* x_v;
    uint8_t* out_k;
    uint8_t* out_v;
    int32_t* gate;
};
Scratch scratch_of(void* base, int format, int heads, int n) {
    const uint64_t half = (uint64_t) n * heads * seal::BLOCK * seal::D;
    const uint64_t xb = align16(2 * half * sizeof(float));
    const uint64_t ob = align16((uint64_t) n * heads * seal::head_bytes(format));
    uint8_t* p = (uint8_t*) base;
    return {(float*) p, (float*) p + half, p + xb, p + xb + (uint64_t) n * heads * seal::key_bytes(format),
            (int32_t*) (p + xb + ob)};
}

bool g_unbiased_k = true, g_unbiased_v = true;   // kv_seal_set_unbiased (v0.8.4: on)

void encode(const Scratch& sc, int format, int n_blocks, const float* cb, void* stream, const int32_t* gate = nullptr,
            int per_gate = 1) {
    // the rows in the ring are rotated already (no signs here)
    seal_encode_blocks(sc.x_k, n_blocks, seal::key_bits(format), cb, nullptr, sc.out_k, stream, gate, per_gate,
                       g_unbiased_k);
    seal_encode_blocks(sc.x_v, n_blocks, seal::value_bits(format), cb, nullptr, sc.out_v, stream, gate, per_gate,
                       g_unbiased_v);
}

// Thread tid's share of cells [first, first + 16) of one sequence into its key and value rows x[head][cell][d].
// `ring`: the pools are the dense ring (its page mapping), else a stage of identity layout.
__device__ void gather_block(const KvHostPools& src, bool ring, int first, int heads, int page_size, float* x_k,
                             float* x_v, int tid, int threads) {
    for (int i = tid; i < heads * seal::BLOCK * seal::D; i += threads) {
        const int h = i / (seal::BLOCK * seal::D), c = (i / seal::D) % seal::BLOCK, d = i % seal::D;
        const int cell = first + c;
        const long long page = ring ? src.dense_block(cell / page_size) : cell / page_size;
        const size_t at = (size_t) ((page * heads + h) * page_size + cell % page_size) * seal::D + d;
        const size_t to = (size_t) (h * seal::BLOCK + c) * seal::D + d;
        x_k[to] = __half2float(__ushort_as_half(src.k_pool[at]));
        x_v[to] = __half2float(__ushort_as_half(src.v_pool[at]));
    }
}

// the segment's pools and last row, or false
__device__ bool seg_job(const QsaSegTable& t, int j, KvHostPools& host, int& row) {
    const QsaSeg sg = t.segs[j];
    if (sg.slot < 0 || sg.len <= 0) return false;
    host = t.slots[sg.slot].host;
    row = sg.first + sg.len - 1;
    return host.quark != 0;
}

template <bool SEG>
__global__ void step_gather_kernel(QsaSegTable t, KvHostPools host, const int32_t* steps, int heads, int page_size,
                                   Scratch sc, int lag) {
    const int j = blockIdx.x;
    int row = 0;
    bool go = true;
    if constexpr (SEG) go = seg_job(t, j, host, row);
    int first = 0;
    if (go) {
        first = *host.sealed;
        go = first + seal::BLOCK <= steps[row * kStepCount + kStepPos] + 1 - lag;
    }
    if (threadIdx.x == 0) sc.gate[j] = go ? 1 : 0;
    if (go) {
        const size_t rows = (size_t) j * heads * seal::BLOCK * seal::D;
        gather_block(host, true, first, heads, page_size, sc.x_k + rows, sc.x_v + rows, threadIdx.x, blockDim.x);
    }
}

template <bool SEG>
__global__ void step_finish_kernel(QsaSegTable t, KvHostPools host, int heads, Scratch sc) {
    const int j = blockIdx.x;
    if (sc.gate[j] == 0) return;
    int row = 0;
    if constexpr (SEG) {
        if (!seg_job(t, j, host, row)) return;
    }
    const int first = *host.sealed;
    const int kb = heads * seal::key_bytes(host.quark), vb = heads * seal::value_bytes(host.quark);
    const uint8_t* keys = sc.out_k + (size_t) j * kb;
    const uint8_t* values = sc.out_v + (size_t) j * vb;
    uint8_t* dst = host.store + (size_t) ((first - kKvSealSink) / seal::BLOCK) * (size_t) host.store_stride;
    for (int i = threadIdx.x; i < kb + vb; i += blockDim.x) dst[i] = i < kb ? keys[i] : values[i - kb];
    __syncthreads();
    if (threadIdx.x == 0) {
        // a cached copy of this block (a rewound sequence seals it anew) is stale
        if (host.cache.page_table != nullptr) host.cache.page_table[(first - kKvSealSink) / seal::BLOCK] = -1;
        *host.sealed = first + seal::BLOCK;   // after the codes: a reader takes them from here on
    }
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

__global__ void prefill_gather_kernel(KvHostPools stage, int first, int heads, int page_size, Scratch sc) {
    const size_t rows = (size_t) blockIdx.x * heads * seal::BLOCK * seal::D;
    gather_block(stage, false, first + blockIdx.x * seal::BLOCK, heads, page_size, sc.x_k + rows, sc.x_v + rows,
                 threadIdx.x, blockDim.x);
}

__global__ void set_sealed_kernel(int32_t* sealed, int value) { *sealed = value; }

QsaAttnPools read_pools(const KvHostPools& host) {
    QsaAttnPools p;
    p.k_pool = host.k_pool;
    p.v_pool = host.v_pool;
    p.quark = host.quark;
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
    const int heads = (int) s.n_head_kv;
    const Scratch sc = scratch_of(scratch, host.quark, heads, n_seg);
    cudaStream_t st = (cudaStream_t) stream;
    step_gather_kernel<SEG><<<n_seg, 256, 0, st>>>(t, host, steps, heads, (int) s.page_size, sc, kv_seal_lag());
    check("step gather");
    encode(sc, host.quark, n_seg * heads, host.codebook, stream, sc.gate, heads);   // nothing to seal: four empty launches
    step_finish_kernel<SEG><<<n_seg, 256, 0, st>>>(t, host, heads, sc);
    check("step finish");
}

bool g_unsealed = false;   // kv_seal_set_unsealed
int g_lag = 0;             // kv_seal_set_lag (0: kKvSealLag)
bool g_host_store = false; // kv_seal_set_host_store
int g_cache_blocks = 0;
int g_cache_shift = -1;    // kv_seal_set_cache_shift: off (a test build's BASALT_QUARK_CACHE_GROW=2 adds a quarter)
std::string g_layers, g_capture;

}  // namespace

void kv_seal_set_unsealed(bool unsealed) { g_unsealed = unsealed; }
void kv_seal_set_lag(int lag) { g_lag = lag; }
void kv_seal_set_host_store(int cache_blocks) {
    g_host_store = true;
    g_cache_blocks = cache_blocks;
}
void kv_seal_clear_host_store() { g_host_store = false; }
bool kv_seal_host_store() { return g_host_store; }
void kv_seal_set_cache_shift(int shift) { g_cache_shift = shift; }
int kv_seal_cache_shift() { return g_cache_shift; }
int kv_seal_cache_blocks() { return g_cache_blocks; }
int kv_seal_lag() { return g_lag > 0 ? g_lag : kKvSealLag; }
int kv_seal_ring() {   // the lag and the defaults' headroom, whole multiples of 128 cells (512 for the defaults)
    const int cells = kv_seal_lag() + (kKvSealRing - kKvSealLag);
    return (cells + 127) / 128 * 128;
}
void kv_seal_set_unbiased(bool keys, bool values) {
    g_unbiased_k = keys;
    g_unbiased_v = values;
}
bool kv_seal_unbiased_keys() { return g_unbiased_k; }
bool kv_seal_unbiased_values() { return g_unbiased_v; }
void kv_seal_set_layers(const std::string& layers) { g_layers = layers; }
const std::string& kv_seal_layers() { return g_layers; }
void kv_seal_set_capture(const std::string& path) { g_capture = path; }
const std::string& kv_seal_capture() { return g_capture; }
bool kv_seal_full_ring() { return g_unsealed || !g_layers.empty(); }

bool kv_seal_parse_layers(const std::string& spec, std::vector<int>& out) {
    out.clear();
    const auto width = [](char c) { return c >= '2' && c <= '4' ? c - '0' : 0; };
    if (spec.find_first_of(",Kk") == std::string::npos) {   // a character a layer
        for (const char c : spec) {
            if (c == '-') out.push_back(-1);
            else if (width(c) != 0) out.push_back(width(c) << 4);
            else return false;
        }
        return !out.empty();
    }
    size_t at = 0;
    while (at <= spec.size()) {
        size_t end = spec.find(',', at);
        if (end == std::string::npos) end = spec.size();
        const std::string e = spec.substr(at, end - at);
        if (e == "-") out.push_back(-1);
        else if (e.size() == 4 && (e[0] == 'K' || e[0] == 'k') && (e[2] == 'V' || e[2] == 'v') && width(e[1]) != 0 &&
                 width(e[3]) != 0)
            out.push_back(width(e[1]) << 4 | width(e[3]));
        else return false;
        at = end + 1;
    }
    return !out.empty();
}

uint64_t kv_seal_store_bytes(const QsaShapes& s, int format, int64_t max_cells) {
    const int64_t blocks = std::max<int64_t>(1, (std::max<int64_t>(0, max_cells - kKvSealSink) + seal::BLOCK - 1) / seal::BLOCK);
    return (uint64_t) blocks * (uint64_t) s.n_head_kv * (uint64_t) seal::head_bytes(format);
}

uint64_t kv_seal_scratch_bytes(const QsaShapes& s, int format, int n_seg) {
    const int heads = (int) s.n_head_kv;
    return align16((uint64_t) n_seg * heads * 2 * seal::BLOCK * seal::D * sizeof(float)) +
           align16((uint64_t) n_seg * heads * seal::head_bytes(format)) + align16((uint64_t) n_seg * sizeof(int32_t));
}

void kv_seal_step(const KvHostPools& host, const int32_t* step, const QsaShapes& s, void* scratch, void* stream) {
    if (g_unsealed || host.hold) return;
    step_launch<false>(QsaSegTable{}, host, 1, step, s, scratch, stream);
}

void kv_seal_step_seg(const QsaSegTable& t, const KvHostPools& any, const int32_t* steps, const QsaShapes& s,
                      void* scratch, void* stream) {
    if (g_unsealed || any.hold || t.n_seg <= 0) return;
    step_launch<true>(t, any, t.n_seg, steps, s, scratch, stream);
}

void kv_seal_stage(const KvHostPools& stage, const KvHostPools& host, int64_t n_cells, const QsaShapes& s, void* stream) {
    if (n_cells <= 0) return;
    const int64_t pages = (n_cells + s.page_size - 1) / s.page_size;
    QsaAttnPools p = read_pools(host);
    if (stage.cache_pool != nullptr && host.store != nullptr && g_host_store) {
        // every block that may be sealed by now (the count is on the device: the blocks past it are copied and not read)
        const int64_t blocks = (n_cells - kKvSealSink + seal::BLOCK - 1) / seal::BLOCK;
        if (blocks > 0 &&
            cudaMemcpyAsync(stage.cache_pool, host.store, (size_t) blocks * (size_t) host.store_stride,
                            cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
            check("stage the store");
        p.seal_store = stage.cache_pool;
        p.seal_map = nullptr;   // the whole range is in the copy
        p.seal_cache = nullptr;
    }
    stage_kernel<<<(unsigned) pages, 128, 0, (cudaStream_t) stream>>>(stage, host, p, (int) n_cells,
                                                                      (int) s.n_head_kv, (int) s.page_size);
    check("stage");
}

void kv_seal_prefill(const KvHostPools& host, const KvHostPools& stage, int64_t n_cells, const QsaShapes& s,
                     void* scratch, uint64_t scratch_bytes, void* stream) {
    if (g_unsealed || host.hold) return;
    cudaStream_t st = (cudaStream_t) stream;
    int32_t first = 0;
    if (cudaMemcpyAsync(&first, host.sealed, sizeof(first), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        check("read the sealed count");
    int64_t count = (n_cells - kv_seal_lag() - first) / seal::BLOCK;
    if (count <= 0) return;
    const int heads = (int) s.n_head_kv;
    const size_t kb = (size_t) heads * seal::key_bytes(host.quark), vb = (size_t) heads * seal::value_bytes(host.quark);
    const int64_t batch = (int64_t) (scratch_bytes / kv_seal_scratch_bytes(s, host.quark, 1));
    if (batch < 1) {
        basalt::log::error("basalt", "kv_seal: the prompt path's scratch holds no seal block");
        std::exit(1);
    }
    if (host.cache.page_table != nullptr &&   // cached copies of the blocks sealed here are stale
        cudaMemsetAsync(host.cache.page_table + (first - kKvSealSink) / seal::BLOCK, 0xFF, (size_t) count * 4, st) !=
            cudaSuccess)
        check("drop cached blocks");
    for (; count > 0;) {
        const int n = (int) std::min<int64_t>(count, batch);
        const Scratch sc = scratch_of(scratch, host.quark, heads, n);
        prefill_gather_kernel<<<n, 256, 0, st>>>(stage, first, heads, (int) s.page_size, sc);
        check("prefill gather");
        encode(sc, host.quark, n * heads, host.codebook, stream);
        // one row per block: in a shared range the next block is store_stride on, not right behind
        uint8_t* at = host.store + (size_t) ((first - kKvSealSink) / seal::BLOCK) * (size_t) host.store_stride;
        if (cudaMemcpy2DAsync(at, (size_t) host.store_stride, sc.out_k, kb, kb, (size_t) n, cudaMemcpyDefault,
                              st) != cudaSuccess ||
            cudaMemcpy2DAsync(at + kb, (size_t) host.store_stride, sc.out_v, vb, vb, (size_t) n,
                              cudaMemcpyDefault, st) != cudaSuccess)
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
