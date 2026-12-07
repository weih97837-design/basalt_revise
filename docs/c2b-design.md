# C2B / C3B / C4B: trellis-coded KV (branch `seal-kv`, work in progress)

`--kv c2b|c3b|c4b`: 2, 3 or 4 bits a value, after SealKV (arXiv 2612.02036, CC BY 4.0). Written from the paper.

## Codec (`kernels/seal_codec.hpp`)
Per KV head (256 values), K and V each:
- rotate: x' = H (s * x) / 16, a fixed balanced sign vector s;
- blocks of 16 tokens share a mean, stored as 4-bit offset-binary codes and one BF16 scale;
- each token stores one BF16 scale (population std of the residual / 2) and a tail-biting trellis code
  (L = 10, CPTC codebook, a0 = 0x39C0, a1 = 0x4E00) of the normalised residual, b bits a value.
A block of one head and role: 16 codes, 16 scales, a 144-byte mean record (1200 B at b = 2).

## Placement: the KV streaming path, with a compressed store in place of host memory
- Store: compressed blocks in VRAM for positions behind the recent window.
- Dense: INT8 for the first 128 positions and a ring of the recent ones (the seal point trails the head by at least
  208 positions, so a rejected draft never touches a sealed block).
- Attention reads the INT8 slot pool as with `--kv int8`: after the selection, a resolve fills missing blocks from the
  ring, or decodes them (inverse rotation, INT8) from the store. The attention kernels do not change, solo or batch.
- The prompt path decodes a layer into its staging pool and encodes the chunk's blocks behind the window.

## Steps
1. Codec and CPU tests (CI).                       <- this step
2. CUDA encode and decode kernels, GPU parity test against 1.
3. State, sizing, flags; prompt path.
4. Decode windows, solo and batch; seal step; commit.
5. Conversation cache, elastic KV (until then: off with c2b).
