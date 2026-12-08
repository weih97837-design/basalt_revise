<h1 align="center"><img src="assets/densillion-logo.png" alt="Densillion" width="520"></h1>

<p align="center">A local inference server for <b>Qwen4-35B-A3B</b> on Windows, built around a small, tightly packed KV cache.</p>

> [!IMPORTANT]
> **Densillion is for Windows with Qwen4 only.** It supports Windows x64, the Qwen4-35B-A3B model and an NVIDIA Blackwell
> GPU. It runs no other model, and there is no Linux or macOS version. The source tree still holds code, and `docs/` still
> holds pages, for other models and platforms from the project it was forked from: none of that is in the releases,
> tested or supported here. Use the [manual](manual/running.md) instead.

Densillion runs Qwen4-35B-A3B on one NVIDIA Blackwell GPU (compute capability 12.0, such as the RTX 5090) under Windows x64.
The experts that do not fit in VRAM stay in system RAM. The server speaks the OpenAI and Anthropic APIs and has a web
page that shows requests, slots, hardware and logs.

## What it does

- **C2B compressed KV cache.** Keys and values are stored at about 3.6 KB a token, against 6.4 KB for NVFP4: 43% less
  VRAM for the same context. Eight slots of 256K tokens need about 9 GiB instead of 14 GiB. In our tests the answers
  match the uncompressed cache, including finding eight passwords hidden across a 256K context filled to 99%.
- **Batch decode on a compressed KV.** Up to eight requests decode together in shared batch windows, with the KV in
  `c2b` or `nvfp4`. Each request gets the same tokens it would get alone.
- **Prompt reads that leave decoding running.** A new long prompt is read in chunks (2,048 tokens by default), and
  the requests already decoding run between the chunks, so they pause for one chunk at most instead of the whole
  prompt.
- **A conversation cache on three tiers.** A conversation stays in VRAM while it runs, moves to RAM when the GPU needs
  room, and goes to the SSD when the server stops. After a restart, the next turn of a 30K-token conversation is read
  back from the SSD in well under 100 ms instead of being read again.
- **Coming back to a conversation.** Switching back to an earlier conversation reuses its cache, even after other
  conversations ran in between.

## Speed

Measured on an RTX 5090 with the C2B cache:

| | |
|---|---:|
| Prompt reading, 40K tokens | about 22,500 tokens/s |
| Decode, one request | about 425 tokens/s |
| Decode, eight requests at once | about 1,300 tokens/s in all |

## Requirements

- Windows 10 1903 or later, x64.
- An NVIDIA Blackwell GPU (compute capability 12.0) and a driver for CUDA 13.
- Python 3.12 or later.
- Enough system RAM for the experts that do not fit in VRAM.

## Quick start

1. Download `densillion-<version>-windows-x64.zip` from the [releases](https://github.com/weih97837-design/densillion/releases)
   and unpack it.
2. Install the server's Python packages:

   ```powershell
   pip install -r requirements.txt
   ```

3. Download the [Qwen4-35B-A3B model pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) into a `models` folder.
4. Write `densillion_config.json`, with `model` set to the pack file you downloaded:

   ```json
   {
     "version": 2,
     "models": [{
       "alias": "qwen4-35b-a3b",
       "model": "models/<the model pack file>",
       "gpu": "0",
       "kv": "c2b",
       "max-context": 262144,
       "max-running": 8
     }],
     "engine": {
       "conversation-cache-mib": 2048,
       "conversation-cache-disk-mib": 20000,
       "conversation-cache-dir": "cache"
     },
     "server": { "port": 8080 }
   }
   ```

5. Start the server:

   ```powershell
   bin\densillion.exe serve --config densillion_config.json
   ```

The server listens on 127.0.0.1. Open `http://127.0.0.1:8080` for the web page (monitoring and a simple chat), or
point any OpenAI- or Anthropic-compatible client at it.

### How much context fits on an RTX 5090 (32 GB)

The total context, over all slots, is what uses VRAM. With the NVFP4-weight model pack (the routed experts in NVFP4) and `kv` set to `c2b`, about 2M tokens in total fit after the model
is loaded (about 9 GiB of KV), so any of these works:

| `max-running` | `max-context` | KV in VRAM |
|---|---|---|
| 8 | 262,144 (256K) | about 9 GiB |
| 4 | 524,288 (512K) | about 9 GiB |
| 2 | 1,048,576 (1M) | about 9 GiB |

The 8 × 256K setup is the one we tested. 1M is the model's native context and the most `max-context` takes.

### Settings worth knowing

| Setting | What it does |
|---|---|
| `kv` | The KV cache format: `c2b` (compressed, the smallest) or `nvfp4`. |
| `max-context` | The longest conversation a slot holds, in tokens. |
| `max-running` | How many requests decode at once (the slots). |
| `prefill-between` | The chunk size, in tokens, of a prompt read while other requests decode. `0` reads the whole prompt at once. |
| `conversation-cache-mib` | RAM for conversations that left the GPU. |
| `conversation-cache-disk-mib`, `conversation-cache-dir` | SSD space and folder for conversations kept across restarts. `0` turns the SSD tier off. |

## Manual

- [Running the server](manual/running.md)
- [Configuration](manual/configuration.md)
- [Qwen4-35B-A3B](manual/qwen4.md)
- [The KV cache and the conversation cache](manual/cache.md)
- [Building from source](manual/building.md)

## Building from source

See [building](manual/building.md). Release builds include only the Qwen4 engine for Windows x64.

## Credits

Densillion is a fork of an MIT-licensed project; the original copyright notice is kept in [LICENSE](LICENSE). It also
adapts code from [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix)
(Apache-2.0), [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and
[NInfer](https://github.com/Neroued/ninfer) (Apache-2.0); their licences are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
The model is [Qwen](https://huggingface.co/Qwen)'s Qwen4-35B-A3B, under the licence on its card.

## License

MIT, see [LICENSE](LICENSE).
