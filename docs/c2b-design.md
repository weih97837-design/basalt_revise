# C2B / C3B / C4B: trellis-coded KV (branch `seal-kv`, work in progress)

`--kv c2b|c3b|c4b`: 2, 3 or 4 bits a value, after SealKV (arXiv 2612.02036, CC BY 4.0). Written from the paper.

## Codec (`kernels/seal_codec.hpp`)
Per KV head (256 values), K and V each:
- rotate: x' = H x / 16 (the codec can apply a sign vector s first, as the paper does; the engine does not: it
  uses the same rotation as NVFP4 and Q4_0, so one query rotation serves them all);
- blocks of 16 tokens share a mean, stored as 4-bit offset-binary codes and one BF16 scale;
- each token stores one BF16 scale (population std of the residual / 2) and a tail-biting trellis code
  (L = 10, CPTC codebook, a0 = 0x39C0, a1 = 0x4E00) of the normalised residual, b bits a value.
The search is tail-biting in two passes (the state at the seam first, then a closed search from and to it). A single
wrap-around pass left the path open on up to 4 rows in 10 and doubled the 4-bit error on a Gaussian source; closed,
4-bit reaches the paper's 3.79 effective bits.
A block of one head and role: 16 codes, 16 scales, a 144-byte mean record (1200 B at b = 2).

## Placement: decoded inside the attention
Per QSA layer and sequence:
- the first 128 cells and a ring of the last 512 cells in rotated FP16, written by the FP16 appends
  (`KvHostPools::dense_block` gives the ring's addressing; the page table is all -1);
- every cell at least 208 behind the head trellis-coded in VRAM (the lag keeps a rejected draft off sealed blocks).
The attention kernels read either one (`kernels/kv_seal_read.cuh`), solo and batch; a sealed cell is decoded to FP16
on the fly. Queries are rotated and the output rotated back, as with NVFP4. Nothing is INT8 and there is no slot pool.

## Memory (10 QSA layers, per sequence)
| | dense sink + ring | per 1 K cells | 4 K cells | 32 K | 64 K |
|---|---|---|---|---|---|
| NVFP4 | none | 5.6 MiB | 23 MiB | 180 MiB | 360 MiB |
| C2B | 12.5 MiB, fixed | 2.9 MiB | 24 MiB | 106 MiB | 200 MiB |

Computed from the layouts (without the pooled index keys and rope tables, which both formats have); not measured.
The pooled index keys are stored in FP16 for every K/V format (`kernels/idx_key.hpp`): 64 B a cell and QSA layer, half
of the FP32 they are computed in.
C2B takes less than NVFP4 past about 5 K cells. A slot with no conversation still holds the dense 12.5 MiB.

On a server on one card the store is elastic, like the other formats' pools (`decode/kv_arena.hpp`): only the cells a
conversation has reached are backed, and the rest of the VRAM is the expert cache's. The layers' stores share one range,
a whole seal block of each layer in turn (`KvHostPools::store_stride`), so a short conversation does not cost an
allocation granule for every layer. Without an elastic KV (not serving, or a context under the elastic base) the store
is allocated for the whole context.

The prompt path decodes a layer into an FP16 staging pool (the whole context: 2 KiB a cell), runs the FP16 prompt
attention on it, and seals the chunk's blocks from it. The pool is part of the prompt path's buffers, which a server
borrows from the expert cache while it reads a prompt.

## Caches
A conversation image holds a sealed layer's cells in three parts: the dense sink and ring (whole), the sealed blocks of the
cells before its end, and the sealed count. A later save keeps the blocks it holds sealed already, of cells that did not
change. A prompt checkpoint (the running state) adds each sealed layer's ring and sealed count: the sink and the sealed
blocks before the checkpoint do not change later (the sink is written once, sealing only moves forward), so a rewind to a
checkpoint is exact. The RAM and disk tiers store the image as bytes, as for any format.

## Not yet
KV streaming and a layer split are refused with c2b|c3b|c4b.
The MTP drafter keeps INT8.
