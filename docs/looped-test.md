# Looped prototype: test checklist (branch `loop/shared-kv`)

Sidecar: `sliderforthewin/Looped-Qwen4-35B-A3B`, `ckpt_best_alesha_v3.safetensors`.
Put its `.json` next to the `.safetensors`. The base model pack does not change, and the sidecar is used as it is.

New in this branch: `--loop-kv shared|pass`.
- `shared` (default): passes 2 and 3 read the K/V that pass 1 wrote. KV memory is that of a run without a loop.
- `pass`: every pass keeps its own K/V (how the sidecar was trained; about 1.8x the KV memory at 3 passes).

Report every step: the command, the result, and the log lines that start with `loop` or have a warning or an error.

## 0. Common arguments
`--kv nvfp4 --max-running 8 --max-context 262144 --vram-reserve-mib 256 --ple-io ram --drafter dflash2`
The four setups below: **N** no `--loop`; **S3** `--loop F` (shared, 3 passes); **S2** `--loop F --loop-passes 2`;
**P3** `--loop F --loop-kv pass`.

## 1. Start
- Each of S3, S2, P3 prints one `loop:` line that names the K/V mode, and a warning that conversation caches are off.
- Report VRAM after load and the KV / context capacity the log prints for N, S3, S2, P3.

## 2. Correctness (temperature 0). Do this before quality and speed
- Zero-gate check (`--loop-passes` takes 2 to 8, so there is no 1-pass run). Make a copy of the sidecar with its
  `.json`, and in the copy set to zero every tensor whose name contains `g_state_`, `g_mix_`, `.mixer.gamma` or
  `.mixer.delta_kappa` or `.mixer.dkappa`. Every later pass then repeats the first, so with that copy S3 and P3 must
  match N token for token (3 prompts: code, math, Chinese). Report the first token that differs.
- S3 and P3: output is fluent. Garbage, repeats or NaN is a bug.
- S3: the same output with `--spec 0` and with the drafter default. Report acceptance.
- S3: 4 and 8 concurrent requests; each stream equals its solo S3 run.
- S3: one prompt of 32k tokens or more, with `--prefill 1024` and with the default chunk: same output.
- S3: 8 concurrent with the 32k prompt among short ones (the prompt is read between decode windows).

## 3. Quality
- 20 or more fixed prompts with checkable answers (math, code that is run against tests, Chinese reasoning),
  temperature 0, the same prompts for N, S3, S2, P3. Report correct / total per setup and attach the outputs.

## 4. Speed
- N, S3, S2, P3: decode tok/s per stream and in total at 1 and 8 streams, and prefill tok/s.

## 5. Limits
- Image input is not supported with `--loop` (the in-engine encoder needs a borrowed region). An image request must
  fail with a clear error, not crash; the server must keep serving text after it.
- With `--loop`, the log must not show experts evicted or moved to RAM.
- Fill KV with more long requests than fit: the extra ones wait and then run; none fails or crashes.
