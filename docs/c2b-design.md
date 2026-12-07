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
The fixed cost is about 13 MiB a sequence (10 QSA layers), so C2B takes less memory than NVFP4 past about 5 K tokens.

The prompt path decodes a layer into an FP16 staging pool (the whole context: 2 KiB a cell), runs the FP16 prompt
attention on it, and seals the chunk's blocks from it.

## Not yet
Prompt cache, conversation cache, KV streaming, elastic KV and a layer split are off or refused with c2b|c3b|c4b.
The MTP drafter keeps INT8.
