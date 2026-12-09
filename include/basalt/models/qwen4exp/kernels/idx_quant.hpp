// include/basalt/models/qwen4exp/kernels/idx_quant.hpp - a test build's measurement of cheaper pooled indexer keys.
//
// BASALT_QUARK_IDX=fp8|int8 makes every pooled key pass through that format as it is written (idx_key.hpp) and stay FP16
// in memory: the cost to the output is measured, no memory is saved. 0: off.
#pragma once

namespace basalt::kernels {

/// 0 off, 1 FP8 (E4M3), 2 INT8 with an FP16 scale a 32 values. Before any state is built.
void idx_quant_set(int mode);
int idx_quant_mode();

// each kernel file's own copy of the mode
void idx_quant_set_native(int mode);
void idx_quant_set_fused(int mode);

}  // namespace basalt::kernels
