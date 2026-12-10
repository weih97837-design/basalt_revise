// include/basalt/models/qwen4exp/kernels/kv_seal.hpp - the writes of a compressed KV (--kv quark).
//
// A sealed layer (KvHostPools::quark != 0) keeps the first kKvSealSink cells and a ring of the last
// kKvSealRing in rotated FP16 (`k_pool`/`v_pool`, written by the FP16 appends through dense_block()), and every
// older cell trellis-coded in `store` (seal_codec.hpp), 16 cells to a seal block. The attention kernels read both
// (kv_seal_read.cuh). Here: the steps that move cells from the ring to the store.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

struct QsaSegTable;

inline constexpr int kKvSealSink = 128;   ///< cells never sealed: the first ones
inline constexpr int kKvSealRing = 512;   ///< cells of the dense ring
inline constexpr int kKvSealLag = 208;    ///< a block is sealed once it ends this far behind the head (draft rollback)

/// Keep the coded store in pinned host memory, with `cache_blocks` seal blocks a layer cached in VRAM (0: none, every
/// read goes over PCIe). Set before any state is created.
void kv_seal_set_host_store(int cache_blocks);
void kv_seal_clear_host_store();
bool kv_seal_host_store();
int kv_seal_cache_blocks();
/// The cache's growth past its floor: one block for every 2^shift blocks the sequence has sealed; -1: it does not grow.
void kv_seal_set_cache_shift(int shift);
int kv_seal_cache_shift();
/// A test build's measurement (BASALT_QUARK_RECENT), set before the states are built: the newest `lag` cells stay in FP16
/// before a block is sealed (kKvSealLag when never set), and the dense ring holds the lag plus the headroom of the
/// defaults (kKvSealRing - kKvSealLag), rounded up to a multiple of 128 cells.  A larger lag costs the ring's FP16 cells
/// (2 KB a cell over the 10 QSA layers' two heads: 1,024 cells of lag is about 18 MB more a sequence) and the attention
/// reads them as FP16 instead of sealed.
void kv_seal_set_lag(int lag);
int kv_seal_lag();
int kv_seal_ring();

/// Measurements only (a test build), all set before the states are built:
/// unsealed - nothing is sealed, so a run takes QuarkKV's path with nothing lost;
void kv_seal_set_unsealed(bool unsealed);
/// layers - one character a QSA layer, its key bits '2' to '4' or '-' for a layer that is never sealed; or an entry a
/// layer, comma-separated, "K3V2" (both widths) or "-" ("K2V3,K2V3,K3V2,..."). The states are sized for the widest.
void kv_seal_set_layers(const std::string& layers);
const std::string& kv_seal_layers();
/// A layers spec as one entry a layer: -1 for a layer never sealed, else key bits << 4 | value bits (value bits 0 when
/// the spec leaves them to the run's own). False for a spec that is neither form.
bool kv_seal_parse_layers(const std::string& spec, std::vector<int>& out);
/// unbiased - the keys' or values' token scales are stored as seal::unbiased_scale (the same format and decoder);
void kv_seal_set_unbiased(bool keys, bool values);
bool kv_seal_unbiased_keys();
bool kv_seal_unbiased_values();
/// capture - the prompt path appends its K, V and a sample of its queries to this file (prefill/qsa.cpp).
void kv_seal_set_capture(const std::string& path);
const std::string& kv_seal_capture();
/// Under unsealed or layers the dense ring holds the whole context.
bool kv_seal_full_ring();

/// Bytes of the store for `max_cells` cells of one layer.
uint64_t kv_seal_store_bytes(const QsaShapes& s, int format, int64_t max_cells);
/// Device scratch of a seal step over `n_seg` sequences (also the unit of the prompt path's batches).
uint64_t kv_seal_scratch_bytes(const QsaShapes& s, int format, int n_seg);

/// After a window's appends: seal at most one block of a sequence that has fallen kKvSealLag behind. `step` is the
/// window's last row. Capturable.
void kv_seal_step(const KvHostPools& host, const int32_t* step, const QsaShapes& s, void* scratch, void* stream);
/// The same for every segment of a batch window; `any` is one slot's pools (every slot has the same codebook).
void kv_seal_step_seg(const QsaSegTable& t, const KvHostPools& any, const int32_t* steps, const QsaShapes& s,
                      void* scratch, void* stream);

/// The prompt path: cells [0, n_cells) into the identity-layout FP16 `stage` (rotated, like the cache).  With the store
/// in host memory, `stage.cache_pool` is a VRAM copy of a whole store: the coded blocks are first copied there in one
/// transfer, and decoded from it (the decode's small reads would otherwise each cross PCIe).
void kv_seal_stage(const KvHostPools& stage, const KvHostPools& host, int64_t n_cells, const QsaShapes& s, void* stream);
/// The prompt path, after a chunk: seal every block that ends kKvSealLag behind `n_cells`, reading `stage`.
/// Not capturable (reads the counter back).
void kv_seal_prefill(const KvHostPools& host, const KvHostPools& stage, int64_t n_cells, const QsaShapes& s,
                     void* scratch, uint64_t scratch_bytes, void* stream);
/// A new sequence: nothing sealed.
void kv_seal_reset(const KvHostPools& host, void* stream);

}  // namespace basalt::kernels
