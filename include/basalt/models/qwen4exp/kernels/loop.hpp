// include/basalt/models/qwen4exp/kernels/loop.hpp - recurrent depth (--loop): a band of layers [core_start, core_end)
// run more than once per token, each extra pass with its own KV cache and GatedDeltaNet state and the band's own
// weights, joined by small hyper-connection operators trained for it (the "looped" sidecars, e.g. the gated workspace
// adapters of the looped Qwen4-35B-A3B work).
//
// The schedule of one forward, over the hc residual R ([T][hc][n_embd], FP32):
//
//   layers [0, cs)                          pass 0          after the last: anchor <- R
//   layers [cs, ce)                         pass 0          after the last: prev <- R
//   for p = 1 .. P-1:
//     R <- entry_p(anchor, prev)                            the gated workspace entry
//     layers [cs, ce)                       pass p          before a mixer layer l: R <- mixer_{p,l}(R, prev)
//                                                           after the last (p < P-1): prev <- R
//   layers [ce, n)                          pass 0
//
//   entry:  ns = gnorm(prev, w_s), na = gnorm(anchor, w_a)           gnorm: RMS norm over each stream of n_embd
//           s_hat = ns * rms(anchor)                                  per (token, stream)
//           d = B (A [ns | na]),   d <- d * rms(anchor) / rms(d) when delta_rms_match
//           R = anchor + gs_p * (s_hat - anchor) + gm_p * d
//   mixer:  u = gnorm(prev, w_m),  d = B (A u),  d <- d * rms(R) / rms(d) when delta_rms_match
//           R = R + dk_{p,l} * R + g_{p,l} * d
//
// A step is one layer run of the schedule; the steps' layers index the weights (the physical layer), their order
// indexes the per-pass state (the GDN rows and QSA states are counted in step order).  Off (an identity schedule of
// n_layers steps) unless a sidecar is loaded.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

struct LoopPlan {
    int core_start = 0, core_end = 0;   ///< the looped band [cs, ce)
    int passes = 1;                     ///< P: the band runs P times
    int n_layers = 0;                   ///< the model's layer count
    int hc = 0, n_embd = 0, rank = 0;
    bool delta_rms_match = false;
    float eps = 1e-6f;
    std::vector<int> mixer_layers;      ///< the band's layers preceded by a mixer in passes 1..P-1
    bool on() const { return passes > 1; }
    /// The steps of one forward: n_layers + (P - 1) * (ce - cs).
    int64_t steps() const { return n_layers + (int64_t) (passes - 1) * (core_end - core_start); }
    /// Step i's layer (the weights it reads).
    int step_layer(int64_t i) const;
    /// Step i's pass (0 outside the band).
    int step_pass(int64_t i) const;
    /// Whether step i is its layer's last run of the forward (the block drafter's taps read those).
    bool step_last(int64_t i) const;
    /// Whether a loop operator follows step i, so R must hold step i's output before step i + 1 reads it.
    bool hook_after(int64_t i) const;
    /// How many of steps [0, i) are of a QSA layer, given the model's `qsa_interval` (the state ordinals).
    int64_t qsa_before(int64_t i, int64_t qsa_interval) const;
    int64_t gdn_before(int64_t i, int64_t qsa_interval) const { return i - qsa_before(i, qsa_interval); }
    /// The per-pass state the schedule holds: QSA states and GDN rows over all steps.
    int64_t qsa_states(int64_t qsa_interval) const { return qsa_before(steps(), qsa_interval); }
    int64_t gdn_states(int64_t qsa_interval) const { return steps() - qsa_states(qsa_interval); }
};

/// The loaded sidecar's plan (an identity plan with passes 1 until `loop_load`).
const LoopPlan& loop_plan();

/// Loads a looped sidecar: `path` is its safetensors (F32 tensors in the looped work's naming: workspace_entry.*,
/// core_steps.<i>.mixer.*), with `<path minus .safetensors>.json` beside it for `loop_config`.  `passes` overrides the
/// file's num_passes when > 0.  Folds the per-pass gates (base + pass + remaining-pass slots, tanh where the file
/// trains them so) and uploads everything to the current device.  The LoRA tensors must all be zero (they are not run).
bool loop_load(const std::string& path, int passes, int n_layers, int hc, int n_embd, float eps, std::string& err);

/// Device scratch for T rows, FP32: the anchor and prev [T][hc*n_embd] (kept between the steps of a forward), and
/// for a slice of up to 2048 rows the concatenation [2*hc*n_embd], the low-rank middle [rank] and the delta
/// [hc*n_embd] (the operators run slice by slice).  Bytes for `rows` rows.
uint64_t loop_scratch_bytes(int64_t rows);
struct LoopScratch {
    float *anchor = nullptr, *prev = nullptr, *cat = nullptr, *mid = nullptr, *delta = nullptr;
    int64_t rows = 0, slice = 0;
    /// Carves the five buffers from `base` (loop_scratch_bytes(rows) bytes, 256-byte aligned).
    void carve(void* base, int64_t rows);
};

/// The operators after step i on T rows of R (row stride r_ld floats); nothing when !hook_after(i).  R must already
/// hold step i's output (no pending hc write).
void loop_after_step(int64_t i, float* R, int64_t T, int64_t r_ld, const LoopScratch& s, void* stream);

}  // namespace basalt::kernels
