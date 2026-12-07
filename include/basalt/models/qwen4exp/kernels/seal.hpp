#pragma once
// C2B/C3B/C4B block codec on the device (seal_codec.hpp is the format and the host reference).
#include <cstdint>

namespace basalt::kernels {

// x: n_blocks * 16 rows of 256 floats, not rotated. out: n_blocks * seal::block_bytes(b).
void seal_encode_blocks(const float* x, int n_blocks, int b, const float* cb, const int8_t* signs, uint8_t* out,
                        void* stream);
// out: n_blocks * 16 rows of 256 floats, rotated back.
void seal_decode_blocks(const uint8_t* in, int n_blocks, int b, const float* cb, const int8_t* signs, float* out,
                        void* stream);

}  // namespace basalt::kernels
