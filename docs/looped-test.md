# Looped prototype: test checklist (branch `looped/proto`)

Sidecar: `sliderforthewin/Looped-Qwen4-35B-A3B`, `ckpt_best_alesha_v3.safetensors`.
Put its `.json` next to the `.safetensors`. Base model: the usual Qwen4-35B-A3B; it does not change.

Report every step: the command, the result, and the log lines that start with `loop` or have a warning or an error.

## 0. Build
- Build `looped/proto` the usual way. Look for any warning in `loop.cu`.

## 1. Start
- `basalt serve <usual args> --loop <path>.safetensors`
- Expected: one info line about the loop (band 12..27, 3 passes) and a warning that the conversation caches are off.
- Each of these must refuse with a clear error, not crash:
  - `--loop` with two GPUs.
  - `--loop` with a cvec.
  - A sidecar that has a non-zero LoRA. You can skip this one.

## 2. Correctness, one stream (greedy, temperature 0)
- `--loop-passes 1` should match a run without `--loop`, token for token, on 3 prompts (code, math, Chinese). If it differs, report the first token where it does.
- `--loop-passes 3` (the default) should give fluent output that differs a little from passes 1. Garbage, repeats or NaN is a bug.
- With `--loop-passes 3`, compare DFlash/MTP on and off. The output must be the same. Report the acceptance rate for both.

## 3. Correctness, batch
- 4 and then 8 concurrent requests, greedy, each with a different prompt.
- Each stream must equal its solo run from step 2 (passes 3).
- Mix in 1 long prompt (32k or more) with short ones.

## 4. Speed and VRAM
For each of these, report decode tok/s per stream, total tok/s, and prefill tok/s:
- No loop: 1, 4 and 8 streams.
- `--loop-passes 3`: 1, 4 and 8 streams.
- `--loop-passes 2`: 1 and 8 streams.

Also report VRAM after load, and the KV/context capacity the log prints, with and without the loop.

## 5. Expert pinning and queueing
- With `--loop`, the log must not show experts being evicted or moved to RAM.
- Fill KV with many long requests, more than fit. The extra requests must wait and then run. None may fail or crash.
- A single request that is larger than all of KV must be refused with an error.

## 6. PDL capture diagnostic
- This applies with and without the loop. If the warning "capture was invalidated in <step> of layer N" appears, copy the whole line.
- Also say whether pre1 showed the old PDL 1-token window warning.

## 7. Quality (optional)
- Run a few hard reasoning or coding prompts, comparing passes 3 with no loop. Note which side is better.
