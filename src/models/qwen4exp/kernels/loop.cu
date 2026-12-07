// src/models/qwen4exp/kernels/loop.cu - see include/basalt/models/qwen4exp/kernels/loop.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // a stream of up to 4096 values in registers

LoopPlan g_plan;

struct PassGates {
    float *gs = nullptr, *gm = nullptr;   ///< the entry's state and mix gates [D]
    std::vector<float*> g, dk;            ///< per mixer: gamma and delta-kappa [D]
};
struct DevLoop {
    float *norm_s = nullptr, *norm_a = nullptr;   ///< [D]
    float *entry_a = nullptr, *entry_b = nullptr; ///< [rank][2D], [D][rank]
    std::vector<float*> mix_norm, mix_a, mix_b;   ///< per mixer: [D], [rank][D], [D][rank]
    std::vector<PassGates> pass;                  ///< passes 1..P-1 at [p - 1]
};
DevLoop g_dev;

__device__ __forceinline__ float block_sum(float v, float* part) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
        if (threadIdx.x == 0) part[0] = p;
    }
    __syncthreads();
    return part[0];
}

// one block per (stream c, token t): the entry's first half.  cat = [gnorm(prev) | gnorm(anchor)], R = anchor +
// gs (gnorm(prev) * rms(anchor) - anchor)
__global__ void entry_prep(const float* __restrict__ anchor, const float* __restrict__ prev, const float* __restrict__ ws,
                           const float* __restrict__ wa, const float* __restrict__ gs, float eps, int n, int D,
                           float* __restrict__ cat, float* __restrict__ R, int64_t r_ld) {
    __shared__ float part[THREADS / 32];
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    const float* a = anchor + t * D + (int64_t) c * n;
    const float* s = prev + t * D + (int64_t) c * n;
    float av[MAXK], sv[MAXK], qa = 0.0f, qs = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        av[k] = d < n ? a[d] : 0.0f;
        sv[k] = d < n ? s[d] : 0.0f;
        qa = fmaf(av[k], av[k], qa);
        qs = fmaf(sv[k], sv[k], qs);
    }
    qa = block_sum(qa, part);
    qs = block_sum(qs, part);
    const float ia = rsqrtf(qa / (float) n + eps), is = rsqrtf(qs / (float) n + eps);
    const float ra = sqrtf(qa / (float) n + 1e-6f);   // rms_per_stream(anchor)
    float* cs = cat + t * (2 * (int64_t) D) + (int64_t) c * n;
    float* r = R + t * r_ld + (int64_t) c * n;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d >= n) continue;
        const int j = c * n + d;
        const float ns = sv[k] * is * ws[j], na = av[k] * ia * wa[j];
        cs[d] = ns;
        cs[D + d] = na;
        r[d] = fmaf(gs[j], ns * ra - av[k], av[k]);
    }
}

// one block per (stream c, token t): the entry's second half.  R += gm * d, d rms-matched to the anchor when `match`
__global__ void entry_finish(const float* __restrict__ anchor, const float* __restrict__ delta, const float* __restrict__ gm,
                             int match, int n, int D, float* __restrict__ R, int64_t r_ld) {
    __shared__ float part[THREADS / 32];
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    const float* a = anchor + t * D + (int64_t) c * n;
    const float* dl = delta + t * D + (int64_t) c * n;
    float dv[MAXK], qa = 0.0f, qd = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        const float av = d < n ? a[d] : 0.0f;
        dv[k] = d < n ? dl[d] : 0.0f;
        qa = fmaf(av, av, qa);
        qd = fmaf(dv[k], dv[k], qd);
    }
    float scale = 1.0f;
    if (match) {
        qa = block_sum(qa, part);
        qd = block_sum(qd, part);
        scale = sqrtf(qa / (float) n + 1e-6f) / sqrtf(qd / (float) n + 1e-6f);
    }
    float* r = R + t * r_ld + (int64_t) c * n;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) r[d] = fmaf(gm[c * n + d], dv[k] * scale, r[d]);
    }
}

// one block per (stream c, token t): u = gnorm(prev, w)
__global__ void group_norm(const float* __restrict__ x, const float* __restrict__ w, float eps, int n, int D,
                           float* __restrict__ out) {
    __shared__ float part[THREADS / 32];
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    const float* xs = x + t * D + (int64_t) c * n;
    float xv[MAXK], q = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        xv[k] = d < n ? xs[d] : 0.0f;
        q = fmaf(xv[k], xv[k], q);
    }
    q = block_sum(q, part);
    const float inv = rsqrtf(q / (float) n + eps);
    float* o = out + t * D + (int64_t) c * n;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) o[d] = xv[k] * inv * w[c * n + d];
    }
}

// one block per (stream c, token t): R = R + dk R + g d, d rms-matched to R when `match`
__global__ void mixer_finish(const float* __restrict__ delta, const float* __restrict__ g, const float* __restrict__ dk,
                             int match, int n, int D, float* __restrict__ R, int64_t r_ld) {
    __shared__ float part[THREADS / 32];
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float* dl = delta + t * D + (int64_t) c * n;
    float xv[MAXK], dv[MAXK], qx = 0.0f, qd = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        xv[k] = d < n ? r[d] : 0.0f;
        dv[k] = d < n ? dl[d] : 0.0f;
        qx = fmaf(xv[k], xv[k], qx);
        qd = fmaf(dv[k], dv[k], qd);
    }
    float scale = 1.0f;
    if (match) {
        qx = block_sum(qx, part);
        qd = block_sum(qd, part);
        scale = sqrtf(qx / (float) n + 1e-6f) / sqrtf(qd / (float) n + 1e-6f);
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            const int j = c * n + d;
            r[d] = xv[k] + dk[j] * xv[k] + g[j] * (dv[k] * scale);
        }
    }
}

// Y[T][N] = X[T][K] W[N][K]^T, FP32, for the decode windows' few rows, where the tiled kernel below has only N / TN
// blocks (two, for a rank of 128) to walk the whole K.  Each output value is one dot product: a block of its own when
// K is long (the down projections), a warp when it is short (the up projections).  Fixed summation order.
__global__ void dot_long(const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ Y, int N, int K) {
    __shared__ float part[THREADS / 32];
    const int nn = blockIdx.x;
    const int64_t t = blockIdx.y;
    const float* x = X + t * K;
    const float* w = W + (int64_t) nn * K;
    float acc = 0.0f;
    for (int k = threadIdx.x; k < K; k += THREADS) acc = fmaf(x[k], w[k], acc);
    acc = block_sum(acc, part);
    if (threadIdx.x == 0) Y[t * N + nn] = acc;
}
__global__ void dot_short(const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ Y, int N, int K) {
    const int nn = blockIdx.x * (THREADS / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (nn >= N) return;
    const int64_t t = blockIdx.y;
    const float* x = X + t * K;
    const float* w = W + (int64_t) nn * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) acc = fmaf(x[k], w[k], acc);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) Y[t * N + nn] = acc;
}

// the same product for a prompt chunk's many rows: 64 x 64 tiles over K in steps of 16
constexpr int TM = 64, TN = 64, TK = 16;
constexpr int64_t kTiledRows = 256;   // from this many rows on
constexpr int kLongK = 1024;          // from this K on, a block per output value
__global__ void __launch_bounds__(256) gemm_nt(const float* __restrict__ X, const float* __restrict__ W,
                                               float* __restrict__ Y, int64_t T, int N, int K) {
    __shared__ float xs[TK][TM + 1];
    __shared__ float wsh[TK][TN + 1];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;   // each thread a 4 x 4 block of the tile
    const int64_t m0 = (int64_t) blockIdx.y * TM;
    const int n0 = blockIdx.x * TN;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += TK) {
        for (int e = threadIdx.x; e < TM * TK; e += 256) {
            const int r = e / TK, k = e % TK;
            const int64_t m = m0 + r;
            xs[k][r] = (m < T && k0 + k < K) ? X[m * K + k0 + k] : 0.0f;
            const int nn = n0 + r;
            wsh[k][r] = (nn < N && k0 + k < K) ? W[(int64_t) nn * K + k0 + k] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < TK; ++k) {
            float xr[4], wr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { xr[i] = xs[k][ty * 4 + i]; wr[i] = wsh[k][tx * 4 + i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(xr[i], wr[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = m0 + ty * 4 + i;
        if (m >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int nn = n0 + tx * 4 + j;
            if (nn < N) Y[m * N + nn] = acc[i][j];
        }
    }
}

void gemm(const float* X, const float* W, float* Y, int64_t T, int N, int K, cudaStream_t s) {
    if (T >= kTiledRows) {
        const dim3 grid((unsigned) ((N + TN - 1) / TN), (unsigned) ((T + TM - 1) / TM));
        gemm_nt<<<grid, 256, 0, s>>>(X, W, Y, T, N, K);
    } else if (K >= kLongK) {
        dot_long<<<dim3((unsigned) N, (unsigned) T), THREADS, 0, s>>>(X, W, Y, N, K);
    } else {
        const dim3 grid((unsigned) ((N + THREADS / 32 - 1) / (THREADS / 32)), (unsigned) T);
        dot_short<<<grid, THREADS, 0, s>>>(X, W, Y, N, K);
    }
}

void check(const char* what) {
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error(std::string("loop: ") + what + " launch failed");
}

bool is_band(const LoopPlan& p, int l) { return l >= p.core_start && l < p.core_end; }
int mixer_index(const LoopPlan& p, int l) {
    for (size_t i = 0; i < p.mixer_layers.size(); ++i)
        if (p.mixer_layers[i] == l) return (int) i;
    return -1;
}

// ---- the sidecar file
struct StTensor { std::vector<int64_t> shape; uint64_t begin = 0, end = 0; };
struct StFile {
    basalt::core::FileRange range;
    uint64_t data_at = 0;
    std::map<std::string, StTensor> t;
};
bool st_open(const std::string& path, StFile& f, std::string& err) {
    f.range = basalt::core::FileRange(path);
    uint64_t n = 0;
    if (!basalt::core::read_range_at(f.range, 0, &n, 8, err)) return false;
    if (n == 0 || n > (64u << 20)) { err = "loop: " + path + " is not a safetensors file"; return false; }
    std::string text(n, '\0');
    if (!basalt::core::read_range_at(f.range, 8, text.data(), n, err)) return false;
    basalt::core::Json j;
    if (!basalt::core::parse_json(text.data(), text.size(), j, err)) return false;
    f.data_at = 8 + n;
    for (const auto& [name, v] : j.members) {
        if (name == "__metadata__") continue;
        const auto* dt = v.get("dtype");
        const auto* sh = v.get("shape");
        const auto* off = v.get("data_offsets");
        if (!dt || !sh || !off || !off->is_array() || off->items.size() != 2) { err = "loop: tensor " + name + " has no layout"; return false; }
        if (dt->s != "F32") { err = "loop: tensor " + name + " is " + dt->s + ", not F32"; return false; }
        StTensor st;
        for (const auto& d : sh->items) st.shape.push_back(d.i64());
        st.begin = off->items[0].u64();
        st.end = off->items[1].u64();
        f.t[name] = st;
    }
    return true;
}
bool st_read(const StFile& f, const std::string& name, std::vector<float>& out, int64_t want, std::string& err) {
    const auto it = f.t.find(name);
    if (it == f.t.end()) { err = "loop: the sidecar has no " + name; return false; }
    const uint64_t bytes = it->second.end - it->second.begin;
    if (want >= 0 && bytes != (uint64_t) want * 4) {
        err = "loop: " + name + " holds " + std::to_string(bytes / 4) + " values, not " + std::to_string(want);
        return false;
    }
    out.resize(bytes / 4);
    return basalt::core::read_range_at(f.range, f.data_at + it->second.begin, out.data(), bytes, err);
}
float* upload(const std::vector<float>& v, std::string& err) {
    float* d = nullptr;
    if (cudaMalloc(&d, v.size() * 4) != cudaSuccess ||
        basalt::core::device_copy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        err = "loop: device allocation failed";
        return nullptr;
    }
    return d;
}

}  // namespace

const LoopPlan& loop_plan() { return g_plan; }

int LoopPlan::step_layer(int64_t i) const {
    if (!on() || i < core_end) return (int) i;
    const int64_t band = core_end - core_start, extra = (int64_t) (passes - 1) * band;
    if (i < core_end + extra) return core_start + (int) ((i - core_end) % band);
    return (int) (i - extra);
}
int LoopPlan::step_pass(int64_t i) const {
    if (!on() || i < core_start) return 0;
    const int64_t band = core_end - core_start;
    if (i < core_end) return 0;
    const int64_t extra = (int64_t) (passes - 1) * band;
    if (i < core_end + extra) return 1 + (int) ((i - core_end) / band);
    return 0;
}
bool LoopPlan::step_last(int64_t i) const {
    return !on() || !is_band(*this, step_layer(i)) || step_pass(i) == passes - 1;
}
bool LoopPlan::hook_after(int64_t i) const {
    if (!on() || i + 1 >= steps()) return false;
    const int l = step_layer(i), p = step_pass(i);
    if (l == core_start - 1) return true;                       // anchor
    if (l == core_end - 1 && p < passes - 1) return true;       // prev, then the next pass's entry
    const int ln = step_layer(i + 1), pn = step_pass(i + 1);
    return pn > 0 && mixer_index(*this, ln) >= 0;               // a mixer before the next step
}
int64_t LoopPlan::qsa_before(int64_t i, int64_t qsa_interval) const {
    int64_t n = 0;
    for (int64_t s = 0; s < i; ++s) n += step_layer(s) % qsa_interval == qsa_interval - 1 ? 1 : 0;
    return n;
}

namespace {
constexpr int64_t kSlice = 2048;   // the concatenation, middle and delta hold this many rows; the operators run in slices
uint64_t al256(uint64_t b) { return (b + 255) & ~(uint64_t) 255; }
}  // namespace

uint64_t loop_scratch_bytes(int64_t rows) {
    const LoopPlan& p = g_plan;
    const int64_t D = (int64_t) p.hc * p.n_embd, w = std::min(rows, kSlice);
    return 2 * al256((uint64_t) rows * D * 4) + al256((uint64_t) w * D * 4) + al256((uint64_t) w * 2 * D * 4) +
           al256((uint64_t) w * std::max(p.rank, 1) * 4);
}
void LoopScratch::carve(void* base, int64_t r) {
    const LoopPlan& p = g_plan;
    const int64_t D = (int64_t) p.hc * p.n_embd, w = std::min(r, kSlice);
    uint8_t* at = (uint8_t*) base;
    anchor = (float*) at; at += al256((uint64_t) r * D * 4);
    prev = (float*) at; at += al256((uint64_t) r * D * 4);
    delta = (float*) at; at += al256((uint64_t) w * D * 4);
    cat = (float*) at; at += al256((uint64_t) w * 2 * D * 4);
    mid = (float*) at;
    rows = r;
    slice = w;
}

bool loop_load(const std::string& path, int passes, int n_layers, int hc, int n_embd, float eps, std::string& err) {
    if (n_embd < 1 || n_embd > THREADS * MAXK) { err = "loop: unsupported n_embd"; return false; }
    // the config beside the tensors
    std::string jp = path;
    if (jp.size() > 12 && jp.compare(jp.size() - 12, 12, ".safetensors") == 0) jp.resize(jp.size() - 12);
    jp += ".json";
    std::vector<uint8_t> jb;
    basalt::core::Json j;
    if (!basalt::core::read_range(basalt::core::FileRange(jp), jb, err) ||
        !basalt::core::parse_json((const char*) jb.data(), jb.size(), j, err)) {
        err = "loop: " + jp + ": " + err;
        return false;
    }
    const basalt::core::Json* lc = j.get("loop_config");
    if (lc == nullptr || !lc->is_object()) { err = "loop: " + jp + " has no loop_config"; return false; }
    auto num = [&](const char* k, double d) { const auto* v = lc->get(k); return v && v->is_number() ? v->num() : d; };
    auto flag = [&](const char* k) { const auto* v = lc->get(k); return v && v->type == basalt::core::Json::Type::Bool && v->b; };
    auto str = [&](const char* k) { const auto* v = lc->get(k); return v && v->is_string() ? v->s : std::string(); };
    if (str("mode") != "gated_workspace") { err = "loop: only the gated_workspace mode is supported (" + str("mode") + ")"; return false; }
    if (str("mixer_source") != "" && str("mixer_source") != "core_exit") { err = "loop: mixer_source " + str("mixer_source") + " is not supported"; return false; }
    if (str("s_hat_mode") != "" && str("s_hat_mode") != "rms_match") { err = "loop: s_hat_mode " + str("s_hat_mode") + " is not supported"; return false; }
    if (num("loop_cd_omega", 0.0) != 0.0) { err = "loop: LoopCD (loop_cd_omega != 0) is not supported"; return false; }
    if ((int) num("hc_count", hc) != hc || (int) num("hidden_size", n_embd) != n_embd) { err = "loop: the sidecar's hc shape is not this model's"; return false; }
    LoopPlan p;
    p.core_start = (int) num("core_start", 0);
    p.core_end = (int) num("core_end", 0);
    p.passes = passes > 0 ? passes : (int) num("num_passes", 1);
    p.n_layers = n_layers;
    p.hc = hc;
    p.n_embd = n_embd;
    p.rank = (int) num("entry_rank", 0);
    p.delta_rms_match = flag("delta_rms_match");
    p.eps = eps;
    const int trained = (int) num("max_trained_passes", num("num_passes", 1));
    if (p.core_start < 1 || p.core_end <= p.core_start || p.core_end >= n_layers) { err = "loop: the band is outside the model"; return false; }
    if (p.passes < 2 || p.passes > 8) { err = "loop: passes must be 2 to 8"; return false; }
    if (p.passes > trained) { err = "loop: the sidecar is trained for " + std::to_string(trained) + " passes at most"; return false; }
    if (p.rank < 1 || (int) num("mixer_rank", p.rank) != p.rank) { err = "loop: the entry and mixer ranks differ"; return false; }
    if (const auto* ml = lc->get("mixer_layers"); ml && ml->is_array())
        for (const auto& v : ml->items) p.mixer_layers.push_back((int) v.i64());
    for (int l : p.mixer_layers)
        if (!is_band(p, l)) { err = "loop: a mixer layer is outside the band"; return false; }

    StFile f;
    if (!st_open(path, f, err)) return false;
    // the LoRA adapters are not run: refuse a sidecar whose adapters would change the layers
    for (const auto& [name, t] : f.t) {
        const bool lora_b = name.size() > 7 && (name.compare(name.size() - 7, 7, ".lora_b") == 0);
        const bool pdelta = name.find("_delta") != std::string::npos && name.find(".layer.") != std::string::npos;
        if (!lora_b && !pdelta) continue;
        std::vector<float> v;
        if (!st_read(f, name, v, -1, err)) return false;
        for (float x : v)
            if (x != 0.0f) { err = "loop: " + name + " is not zero (LoRA adapters are not supported)"; return false; }
    }
    const int64_t D = (int64_t) hc * n_embd, R = p.rank;
    std::vector<float> ns, na, ea, eb;
    if (!st_read(f, "workspace_entry.norm_s.weight", ns, D, err) || !st_read(f, "workspace_entry.norm_a.weight", na, D, err) ||
        !st_read(f, "workspace_entry.entry_a", ea, R * 2 * D, err) || !st_read(f, "workspace_entry.entry_b", eb, D * R, err))
        return false;
    // a gate of pass p: base + pass[p - 1] + rem[P - 1 - p] (slots clamped to the file's), tanh when trained so
    auto gate = [&](const std::string& base, const std::string& ps, const std::string& rs, int pass, bool tanh_it,
                    std::vector<float>& out) {
        if (!st_read(f, base, out, D, err)) return false;
        std::vector<float> a, b;
        if (f.t.count(ps) && f.t.count(rs)) {
            if (!st_read(f, ps, a, -1, err) || !st_read(f, rs, b, -1, err)) return false;
            const int64_t na_ = (int64_t) a.size() / D, nb = (int64_t) b.size() / D;
            const int64_t pi = std::min<int64_t>(pass - 1, na_ - 1), ri = std::min<int64_t>(p.passes - 1 - pass, nb - 1);
            for (int64_t k = 0; k < D; ++k) out[k] += a[pi * D + k] + b[ri * D + k];
        }
        if (tanh_it)
            for (float& x : out) x = std::tanh(x);
        return true;
    };
    DevLoop d;
    bool ok = (d.norm_s = upload(ns, err)) && (d.norm_a = upload(na, err)) && (d.entry_a = upload(ea, err)) &&
              (d.entry_b = upload(eb, err));
    const int cs = p.core_start;
    for (size_t m = 0; ok && m < p.mixer_layers.size(); ++m) {
        const std::string pf = "core_steps." + std::to_string(p.mixer_layers[m] - cs) + ".mixer.";
        std::vector<float> w, a, b;
        ok = st_read(f, pf + "norm.weight", w, D, err) && st_read(f, pf + "mix_a", a, R * D, err) &&
             st_read(f, pf + "mix_b", b, D * R, err);
        float *dw = nullptr, *da = nullptr, *db = nullptr;
        ok = ok && (dw = upload(w, err)) && (da = upload(a, err)) && (db = upload(b, err));
        d.mix_norm.push_back(dw);
        d.mix_a.push_back(da);
        d.mix_b.push_back(db);
    }
    for (int pass = 1; ok && pass < p.passes; ++pass) {
        PassGates pg;
        std::vector<float> gs, gm;
        ok = gate("workspace_entry.g_state_base", "workspace_entry.g_state_pass", "workspace_entry.g_state_rem", pass, true, gs) &&
             gate("workspace_entry.g_mix_base", "workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem", pass,
                  p.delta_rms_match, gm) &&
             (pg.gs = upload(gs, err)) && (pg.gm = upload(gm, err));
        for (size_t m = 0; ok && m < p.mixer_layers.size(); ++m) {
            const std::string pf = "core_steps." + std::to_string(p.mixer_layers[m] - cs) + ".mixer.";
            std::vector<float> g, dk;
            float *dg = nullptr, *ddk = nullptr;
            ok = gate(pf + "gamma", pf + "gamma_pass", pf + "gamma_rem", pass, p.delta_rms_match, g) &&
                 gate(pf + "delta_kappa", pf + "dkappa_pass", pf + "dkappa_rem", pass, p.delta_rms_match, dk) &&
                 (dg = upload(g, err)) && (ddk = upload(dk, err));
            pg.g.push_back(dg);
            pg.dk.push_back(ddk);
        }
        d.pass.push_back(pg);
    }
    if (!ok) return false;   // (the partial uploads are left: the load fails)
    g_dev = std::move(d);
    g_plan = p;
    return true;
}

void loop_after_step(int64_t i, float* R, int64_t T, int64_t r_ld, const LoopScratch& s, void* stream) {
    const LoopPlan& p = g_plan;
    if (!p.hook_after(i) || T < 1) return;
    if (T > s.rows || s.slice < 1) throw std::runtime_error("loop: more rows than the scratch holds");
    cudaStream_t cs = (cudaStream_t) stream;
    const int n = p.n_embd;
    const int64_t D = (int64_t) p.hc * n;
    const int l = p.step_layer(i), pass = p.step_pass(i);
    auto save = [&](float* dst, const char* what) {
        if (cudaMemcpy2DAsync(dst, (size_t) D * 4, R, (size_t) r_ld * 4, (size_t) D * 4, (size_t) T,
                              cudaMemcpyDeviceToDevice, cs) != cudaSuccess)
            throw std::runtime_error(std::string("loop: ") + what + " copy failed");
    };
    if (l == p.core_start - 1) save(s.anchor, "anchor");
    const bool entry = l == p.core_end - 1 && pass < p.passes - 1;
    if (entry) save(s.prev, "prev");
    const int pn = p.step_pass(i + 1);
    const int m = pn > 0 ? mixer_index(p, p.step_layer(i + 1)) : -1;
    if (!entry && m < 0) return;
    for (int64_t r0 = 0; r0 < T; r0 += s.slice) {   // the rows in slices of the scratch
        const int64_t w = std::min(s.slice, T - r0);
        const float* an = s.anchor + r0 * D;
        const float* pv = s.prev + r0 * D;
        float* Rr = R + r0 * r_ld;
        const dim3 grid((unsigned) p.hc, (unsigned) w);
        if (entry) {
            const PassGates& pg = g_dev.pass[(size_t) pass];   // the entry of pass + 1
            entry_prep<<<grid, THREADS, 0, cs>>>(an, pv, g_dev.norm_s, g_dev.norm_a, pg.gs, p.eps, n, (int) D, s.cat, Rr, r_ld);
            check("entry_prep");
            gemm(s.cat, g_dev.entry_a, s.mid, w, p.rank, (int) (2 * D), cs);
            gemm(s.mid, g_dev.entry_b, s.delta, w, (int) D, p.rank, cs);
            check("entry gemm");
            entry_finish<<<grid, THREADS, 0, cs>>>(an, s.delta, pg.gm, p.delta_rms_match ? 1 : 0, n, (int) D, Rr, r_ld);
            check("entry_finish");
        }
        if (m >= 0) {
            const PassGates& pg = g_dev.pass[(size_t) (pn - 1)];
            group_norm<<<grid, THREADS, 0, cs>>>(pv, g_dev.mix_norm[(size_t) m], p.eps, n, (int) D, s.delta);
            check("mixer norm");
            gemm(s.delta, g_dev.mix_a[(size_t) m], s.mid, w, p.rank, (int) D, cs);
            gemm(s.mid, g_dev.mix_b[(size_t) m], s.delta, w, (int) D, p.rank, cs);
            check("mixer gemm");
            mixer_finish<<<grid, THREADS, 0, cs>>>(s.delta, pg.g[(size_t) m], pg.dk[(size_t) m], p.delta_rms_match ? 1 : 0,
                                                    n, (int) D, Rr, r_ld);
            check("mixer_finish");
        }
    }
}

}  // namespace basalt::kernels
