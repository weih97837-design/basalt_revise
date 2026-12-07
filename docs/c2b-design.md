# C2B / C3B / C4B: trellis-coded KV (branch `seal-kv`, work in progress)

`--kv c2b|c3b|c4b`: 2, 3 or 4 bits a value, after SealKV (arXiv 2612.02036, CC BY 4.0). Written from the paper.

## Codec (`kernels/seal_codec.hpp`)
Per KV head (256 values), K and V each:
- rotate: x' = H (s * x) / 16, a fixed balanced sign vector s;
- blocks of 16 tokens share a mean, stored as 4-bit offset-binary codes and one BF16 scale;
- each token stores one BF16 scale (population std of the residual / 2) and a tail-biting trellis code
  (L = 10, CPTC codebook, a0 = 0x39C0, a1 = 0x4E00) of the normalised residual, b bits a value.
The search is tail-biting in two passes (the state at the seam first, then a closed search from and to it). A single
wrap-around pass left the path open on up to 4 rows in 10 and doubled the 4-bit error on a Gaussian source; closed,
4-bit reaches the paper's 3.79 effective bits.
A block of one head and role: 16 codes, 16 scales, a 144-byte mean record (1200 B at b = 2).

## Placement: the KV streaming path, with a compressed store in place of host memory
- Store: compressed blocks in VRAM for positions behind the recent window.
- Dense: INT8 for the first 128 positions and a ring of the recent ones (the seal point trails the head by at least
  208 positions, so a rejected draft never touches a sealed block).
- Attention reads the INT8 slot pool as with `--kv int8`: after the selection, a resolve fills missing blocks from the
  ring, or decodes them (inverse rotation, INT8) from the store. The attention kernels do not change, solo or batch.
- The prompt path decodes a layer into its staging pool and encodes the chunk's blocks behind the window.

## Open: the slot pool's fixed cost (10 QSA layers, FP16 slots, per sequence)
A slot page is 8,192 B (4 cells, 2 heads, K and V). Per sequence: about 80 MiB with one-query windows (the 1,024-page
floor), about 240 MiB with six-query windows (spec 5), plus 13 MiB of dense ring and sink. C2B saves 2,760 B a token
over NVFP4, so it only comes out ahead past about 35 K and 96 K tokens a sequence.
The alternative: decode the trellis codes inside the attention kernels, as the NVFP4 read does (rotate the query with
the same signs and H, rotate the output back). No slots and no residency map: ahead past about 5 K tokens.
Integration waits for this choice. The codec, the dense ring addressing and the gated encoder serve both.

## Steps
1. Codec and CPU tests (CI).                       <- this step
2. CUDA encode and decode kernels, GPU parity test against 1.
3. State, sizing, flags; prompt path.
4. Decode windows, solo and batch; seal step; commit.
5. Conversation cache, elastic KV (until then: off with c2b).
