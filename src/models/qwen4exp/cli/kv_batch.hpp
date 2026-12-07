#pragma once

#include <string>

namespace basalt::models::qwen4exp::cli {

// --kv c2b|c3b|c4b: the trellis-coded K/V's bits a value (kv_seal.hpp), 0 for the other formats.
inline int kv_seal_bits(const std::string& kv) { return kv == "c2b" ? 2 : kv == "c3b" ? 3 : kv == "c4b" ? 4 : 0; }

// Batch windows (several slots' rows in one window) run on INT8 or K8V5 K/V (resident or streamed), or on resident FP16
// with the FP16 segment K/V append, or on resident NVFP4 (the fused rotated 4-bit append and the mode-6 chunks over the
// segments), or on C2B/C3B/C4B (the fused FP16 append, rotated, and the mode-7 chunks). The other formats (rotated Q4_0, K8V4) have no segment attention kernels: their slots take turns on the
// verifier's solo windows.
inline bool kv_has_batch_kernels(const std::string& kv, int kv_resident) {
    return kv == "int8" || kv == "k8v5" || kv_seal_bits(kv) != 0 || ((kv == "fp16" || kv == "nvfp4") && kv_resident == 0);
}

}  // namespace basalt::models::qwen4exp::cli
