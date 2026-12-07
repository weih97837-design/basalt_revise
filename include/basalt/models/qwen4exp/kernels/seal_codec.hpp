#pragma once

#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#define SEAL_HD __host__ __device__ inline
#else
#define SEAL_HD inline
#endif

namespace basalt::kernels::seal {

constexpr int D = 256;
constexpr int BLOCK = 16;
constexpr int L = 10;
constexpr int CODEBOOK = 1024;
constexpr int RECORD_BYTES = 144;

SEAL_HD constexpr int code_bytes(int b) { return D * b / 8; }

SEAL_HD constexpr int block_bytes(int b) {
    return BLOCK * code_bytes(b) + BLOCK * 2 + RECORD_BYTES;
}

// ---------------------------------------------------------------------------
// bfloat16 helpers
// ---------------------------------------------------------------------------

SEAL_HD uint16_t to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

SEAL_HD float from_bf16(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// Codebook
// ---------------------------------------------------------------------------

inline int seal_hash(int w) {
    uint32_t u = static_cast<uint32_t>(w);
    uint32_t hi = ((0x39C0u * u) & 0xFFFFu) >> 10;
    uint32_t lo = ((0x4E00u * u) & 0xFFFFu) >> 10;
    return static_cast<int>(hi + lo);
}

// Acklam rational approximation + one Halley refinement step (std::erfc).
inline double seal_invcdf(double p) {
    static const double a[6] = {
        -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00};
    static const double b[5] = {
        -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00};
    static const double d[4] = {
         7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00};
    const double plo = 0.02425;
    const double phi = 1.0 - 0.02425;

    double x;
    if (p < plo) {
        double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p <= phi) {
        double q = p - 0.5;
        double r = q * q;
        x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    } else {
        double q = std::sqrt(-2.0 * std::log(1.0 - p));
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
             ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }

    double e = 0.5 * std::erfc(-x * 0.70710678118654752440) - p;
    double u = e * 2.50662827463100024161 * std::exp(0.5 * x * x);
    x = x - u / (1.0 + 0.5 * x * u);
    return x;
}

// pdf(invcdf(p)); 0 for p <= 0 or p >= 1
inline double seal_pdfq(double p) {
    if (!(p > 0.0) || !(p < 1.0)) return 0.0;
    double x = seal_invcdf(p);
    return 0.398942280401432677935274465474919 * std::exp(-0.5 * x * x);
}

inline void build_codebook(float out[CODEBOOK]) {
    int cnt[127];
    for (int i = 0; i < 127; ++i) cnt[i] = 0;
    for (int w = 0; w < CODEBOOK; ++w) ++cnt[seal_hash(w)];

    double cum[128];
    cum[0] = 0.0;
    for (int i = 0; i < 127; ++i) cum[i + 1] = cum[i] + static_cast<double>(cnt[i]);

    double bnd[128];
    for (int i = 0; i < 128; ++i)
        bnd[i] = (cum[i] + 1024.0 - cum[127 - i]) / 2048.0;

    double tab[64];
    for (int i = 0; i < 64; ++i) tab[i] = 0.0;
    for (int i = 0; i < 64; ++i) {
        double lo = bnd[i];
        double hi = bnd[i + 1];
        if (hi <= lo) { tab[i] = 0.0; continue; }
        double t = (seal_pdfq(lo) - seal_pdfq(hi)) / (hi - lo);
        double v = 2.0 * t;
        double av = std::fabs(v);
        double q = (av < 2.0) ? (1.0 / 32.0) : ((av < 4.0) ? (1.0 / 16.0) : (1.0 / 8.0));
        v = std::round(v / q) * q;
        tab[i] = v;
    }

    for (int w = 0; w < CODEBOOK; ++w) {
        int hv = seal_hash(w);
        out[w] = (hv < 64) ? static_cast<float>(tab[hv])
                           : static_cast<float>(-tab[126 - hv]);
    }
}

// ---------------------------------------------------------------------------
// Rotation  R = H diag(s)
// ---------------------------------------------------------------------------

inline void make_signs(int8_t s[D]) {
    for (int i = 0; i < D / 2; ++i) s[i] = 1;
    for (int i = D / 2; i < D; ++i) s[i] = -1;

    uint64_t st = 0;
    auto next = [&st]() -> uint64_t {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };

    for (int i = D - 1; i >= 1; --i) {
        int j = static_cast<int>(next() % static_cast<uint64_t>(i + 1));
        int8_t tmp = s[i];
        s[i] = s[j];
        s[j] = tmp;
    }
}

SEAL_HD void fwht(float x[D]) {
    for (int len = 1; len < D; len <<= 1) {
        for (int i = 0; i < D; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv = 1.0f / 16.0f;
    for (int i = 0; i < D; ++i) x[i] *= inv;
}

SEAL_HD void rotate(float x[D], const int8_t* s) {
    for (int d = 0; d < D; ++d) x[d] *= static_cast<float>(s[d]);
    fwht(x);
}

SEAL_HD void unrotate(float x[D], const int8_t* s) {
    fwht(x);
    for (int d = 0; d < D; ++d) x[d] *= static_cast<float>(s[d]);
}

// ---------------------------------------------------------------------------
// Trellis
// ---------------------------------------------------------------------------

SEAL_HD uint32_t window(const uint8_t* code, int d, int b) {
    const int nbits = D * b;
    const int start = b * d;
    uint32_t w = 0;
    for (int k = 0; k < L; ++k) {
        int p = (start + k) % nbits;
        uint32_t bit = (static_cast<uint32_t>(code[p >> 3]) >> (p & 7)) & 1u;
        w |= (bit << k);
    }
    return w;
}

// ---------------------------------------------------------------------------
// Encoder (host only)
// ---------------------------------------------------------------------------

inline void encode_row(const float z[D], int b, const float cb[CODEBOOK], uint8_t* code) {
    const int PAD = 32;
    const int SH = L - b;
    const int S = 1 << SH;
    const int NA = 1 << b;
    const int T = D + 2 * PAD;
    const int nbits = D * b;
    const int cbn = code_bytes(b);

    std::memset(code, 0, static_cast<size_t>(cbn));

    std::vector<float> cost(static_cast<size_t>(T) * static_cast<size_t>(S), 0.0f);
    std::vector<int32_t> bp(static_cast<size_t>(T) * static_cast<size_t>(S), -1);

    for (int s = 1; s < T; ++s) {
        const float* cur = cost.data() + static_cast<size_t>(s - 1) * static_cast<size_t>(S);
        float* nxt = cost.data() + static_cast<size_t>(s) * static_cast<size_t>(S);
        int32_t* nbp = bp.data() + static_cast<size_t>(s) * static_cast<size_t>(S);

        int t = s - PAD;
        int d = t % D;
        if (d < 0) d += D;
        const float zd = z[d];

        for (int ns = 0; ns < S; ++ns) { nxt[ns] = 1e30f; nbp[ns] = -1; }

        for (int ps = 0; ps < S; ++ps) {
            const float c0 = cur[ps];
            for (int a = 0; a < NA; ++a) {
                const int w = ps | (a << SH);
                const float diff = zd - cb[w];
                const float nc = c0 + diff * diff;
                const int ns = w >> b;
                if (nc < nxt[ns]) { nxt[ns] = nc; nbp[ns] = w; }
            }
        }
    }

    const float* last = cost.data() + static_cast<size_t>(T - 1) * static_cast<size_t>(S);
    int st = 0;
    float bc = last[0];
    for (int s = 1; s < S; ++s) {
        if (last[s] < bc) { bc = last[s]; st = s; }
    }

    for (int s = T - 1; s >= 1; --s) {
        const int w = bp[static_cast<size_t>(s) * static_cast<size_t>(S) + st];
        const int a = w >> SH;
        const int ps = w & (S - 1);
        const int t = s - PAD;
        if (t >= 0 && t < D) {
            const int base = b * t + SH;
            for (int j = 0; j < b; ++j) {
                if ((a >> j) & 1) {
                    int p = (base + j) % nbits;
                    code[p >> 3] = static_cast<uint8_t>(
                        code[p >> 3] | static_cast<uint8_t>(1u << (p & 7)));
                }
            }
        }
        st = ps;
    }
}

// ---------------------------------------------------------------------------
// Block codec (host only)
// ---------------------------------------------------------------------------

inline void encode_block(const float* x, int b, const float cb[CODEBOOK], uint8_t* out) {
    const int cbn = code_bytes(b);

    float mu[D];
    for (int d = 0; d < D; ++d) {
        float p[8];
        for (int k = 0; k < 8; ++k)
            p[k] = x[static_cast<size_t>(2 * k) * D + d] + x[static_cast<size_t>(2 * k + 1) * D + d];
        float q[4];
        for (int k = 0; k < 4; ++k) q[k] = p[2 * k] + p[2 * k + 1];
        float r[2];
        for (int k = 0; k < 2; ++k) r[k] = q[2 * k] + q[2 * k + 1];
        mu[d] = (r[0] + r[1]) * (1.0f / 16.0f);
    }

    float maxabs = 0.0f;
    for (int d = 0; d < D; ++d) {
        float v = std::fabs(mu[d]);
        if (v > maxabs) maxabs = v;
    }

    const uint16_t msc = to_bf16(maxabs / 7.0f);
    const float m = from_bf16(msc);

    int u[D];
    float muhat[D];
    if (m == 0.0f) {
        for (int d = 0; d < D; ++d) { u[d] = 8; muhat[d] = 0.0f; }
    } else {
        for (int d = 0; d < D; ++d) {
            long v = std::lrintf(mu[d] / m) + 8;
            if (v < 0) v = 0;
            if (v > 15) v = 15;
            u[d] = static_cast<int>(v);
            muhat[d] = m * static_cast<float>(u[d] - 8);
        }
    }

    uint8_t* codes = out;
    uint8_t* scales = out + static_cast<size_t>(BLOCK) * static_cast<size_t>(cbn);
    uint8_t* rec = scales + static_cast<size_t>(BLOCK) * 2u;

    for (int t = 0; t < BLOCK; ++t) {
        const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(D);
        float e[D];
        for (int d = 0; d < D; ++d) e[d] = xr[d] - muhat[d];

        float mean_e = 0.0f;
        for (int d = 0; d < D; ++d) mean_e += e[d];
        mean_e *= (1.0f / static_cast<float>(D));

        float var = 0.0f;
        for (int d = 0; d < D; ++d) {
            float dd = e[d] - mean_e;
            var += dd * dd;
        }
        var *= (1.0f / static_cast<float>(D));

        float rho = std::sqrt(var);
        if (!(rho > 1e-12f)) rho = 1e-12f;

        const uint16_t sc = to_bf16(rho / 2.0f);
        const float a = from_bf16(sc);
        std::memcpy(scales + static_cast<size_t>(t) * 2u, &sc, 2);

        uint8_t* code = codes + static_cast<size_t>(t) * static_cast<size_t>(cbn);
        if (a == 0.0f) {
            std::memset(code, 0, static_cast<size_t>(cbn));
        } else {
            float z[D];
            for (int d = 0; d < D; ++d) z[d] = e[d] / a;
            encode_row(z, b, cb, code);
        }
    }

    std::memset(rec, 0, RECORD_BYTES);
    for (int d = 0; d < D; d += 2)
        rec[d >> 1] = static_cast<uint8_t>((static_cast<uint8_t>(u[d]) & 0xFu) |
                                           ((static_cast<uint8_t>(u[d + 1]) & 0xFu) << 4));
    std::memcpy(rec + (D / 2), &msc, 2);
}

inline void decode_block(const uint8_t* in, int b, const float cb[CODEBOOK], float* out) {
    const int cbn = code_bytes(b);
    const uint8_t* rec = in + static_cast<size_t>(BLOCK) * static_cast<size_t>(cbn) +
                             static_cast<size_t>(BLOCK) * 2u;

    uint16_t msc;
    std::memcpy(&msc, rec + (D / 2), 2);
    const float m = from_bf16(msc);

    float muhat[D];
    for (int d = 0; d < D; ++d) {
        const uint8_t by = rec[d >> 1];
        const int u = (d & 1) ? (by >> 4) : (by & 0xF);
        muhat[d] = m * static_cast<float>(u - 8);
    }

    for (int t = 0; t < BLOCK; ++t) {
        const uint8_t* code = in + static_cast<size_t>(t) * static_cast<size_t>(cbn);
        uint16_t sc;
        std::memcpy(&sc, in + static_cast<size_t>(BLOCK) * static_cast<size_t>(cbn) +
                                  static_cast<size_t>(t) * 2u, 2);
        const float a = from_bf16(sc);
        float* orow = out + static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int d = 0; d < D; ++d)
            orow[d] = a * cb[window(code, d, b)] + muhat[d];
    }
}

SEAL_HD float decode_value(const uint8_t* block, int b, const float* cb, int row, int d) {
    const int cbn = code_bytes(b);
    const uint8_t* code = block + static_cast<size_t>(row) * static_cast<size_t>(cbn);
    const uint8_t* rec = block + static_cast<size_t>(BLOCK) * static_cast<size_t>(cbn) +
                             static_cast<size_t>(BLOCK) * 2u;

    uint16_t msc;
    memcpy(&msc, rec + (D / 2), 2);
    const float m = from_bf16(msc);

    const uint8_t by = rec[d >> 1];
    const int u = (d & 1) ? (by >> 4) : (by & 0xF);
    const float muhat = m * static_cast<float>(u - 8);

    uint16_t sc;
    memcpy(&sc, block + static_cast<size_t>(BLOCK) * static_cast<size_t>(cbn) +
                                 static_cast<size_t>(row) * 2u, 2);
    const float a = from_bf16(sc);

    return a * cb[window(code, d, b)] + muhat;
}

}  // namespace basalt::kernels::seal
