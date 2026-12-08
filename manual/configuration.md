# Configuration file

Densillion reads one JSON file. Start the server with:

```powershell
bin\densillion.exe serve --config densillion_config.json
```

The server listens on `127.0.0.1`. The web page is at `http://127.0.0.1:<port>/`.

## Layout

The file is one JSON object with three parts:

- `version`: set it to `2`.
- `models`: a list of model entries. Each entry has a `model` path and optional settings.
- `engine`: settings that apply to every model that takes them.
- `server`: settings shared by the whole server.

Model paths are relative to the file. Keys are flag names without dashes. Switches are `true`. A repeatable option takes a list.

Precedence: command line, then config file, then defaults. A wrong block or an unknown name stops the start.

## Server settings

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `host` | address | `127.0.0.1` | Listen address. `0.0.0.0` serves the network; never without `api-key`. |
| `port` | integer | `8080` | TCP port. |
| `open` | switch | off | Open the web page when ready. |
| `debug` | switch | off | One log line per request, and the raw model text. |
| `request-lines` | switch | off | Echo the per-request summary on stdout. |
| `max-payload-mib` | MiB | `256` | Largest request body the server reads; a bigger one gets a 413. |
| `session-headers` | comma-separated header names | none | HTTP headers read first for a request's session id. |

## Model entry settings

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `model` | path | required | The `.basalt` file: weights, tokenizer, chat template, drafter, vision projector and default sampling. |
| `alias` | string | name in the file | The model name the API reports. |
| `gpu` | `"0"` | GPU 0 alone | The card, numbered as `nvidia-smi`. |
| `max-running` | 1..64 | 1 | The most requests that run at once. More slots reserve more memory. |
| `vision` | `off`, `dynamic`, `cpu`, GPU number | `off` | Image input. Needs a model with a vision projector. |
| `idle-unload` | seconds | off | Unload after this long idle. Frees VRAM for other programs. |
| `min-free-vram-mib` | integer | off | Load an unloaded model only when this much VRAM is free; else 503. |
| `fit-max-tokens` | switch | off | Clamp `max_tokens` to the remaining context instead of a 400. |
| `grammar` | switch (`--no-grammar`) | on | Hold tool calls and JSON formats to their schema inside the engine. |

## Engine context and KV

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `max-context` | tokens | 8192 | Longest context. Every slot reaches it. The KV cache grows with it. |
| `kv` | `fp16`, `int8`, `nvfp4`, `q4_0`, `k8v4`, `k8v5`, `c2b`, `c3b`, `c4b` | `fp16` | KV storage. Densillion recommends `c2b`. |

KV formats for Qwen4-35B-A3B:

- `fp16`: the default.
- `int8`: half of `fp16`'s VRAM.
- `nvfp4`: about 6.4 KB per token.
- `c2b`: trellis-coded, about 3.6 KB per token. Densillion recommends this.
- `c3b`, `c4b`: trellis-coded at 3 or 4 bits a value.
- `q4_0`: 4-bit after rotation.
- `k8v4`, `k8v5`: experimental.

Eight slots of 262144 tokens need about 9 GiB with `c2b` and 14 GiB with `nvfp4`, when every slot is full. KV is backed on demand as conversations grow.

The trellis formats do not work with the prompt cache (`prompt-cache`), with `kv-resident` (KV streaming) or with a layer split.

## Several requests at once

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `prefill-between` | tokens, a multiple of 256 | 2048 (`0` = off) | While other slots decode, a new prompt is read in chunks of N tokens with their decode windows between, so no decoder waits longer than one chunk. |
| `prefill-between-share` | 0.05 to 4 | 0.5 | How long the decode windows between two chunks run, as a share of a chunk's time. |

Slots whose KV is compressed (`c2b`, `nvfp4`) decode together in shared batch windows; each row gives the same tokens it would alone.

## Memory and experts

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `vram-reserve-mib` | MiB, at least 256 | 700 | VRAM kept free on the main card for graphs, scratch and the head. |
| `expert-cache` | `auto` or a count | `auto` | Expert blobs kept in VRAM. `auto` takes what fits after weights, session and reserve. |
| `ram-reserve-mib` | MiB | 2048 | RAM left free for the rest of the system. |
| `ple-io` | `direct`, `ram` | `direct` | `direct`: rows are read from the SSD in 4 KiB reads. `ram`: the whole table is locked in RAM at start. |
| `ple-row-cache` | rows | 1048576 (`0` = off) | Bounded cache of fetched n-gram rows, 90 bytes each. |
| `ple-inflight` | integer, at least 1 | 256 | Outstanding SSD reads of the n-gram table with `ple-io direct`. |

## Conversation cache

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `conversation-cache-mib` | MiB | 0 (off) | RAM budget for parked conversations. |
| `conversation-cache-slots` | integer | 4 | Most parked conversations. |
| `conversation-cache-min-free-mib` | MiB | 2560 | Physical RAM kept free when parking. |
| `conversation-cache-min-tokens` | tokens | 0 | Park only conversations of at least this many tokens. |
| `conversation-cache-eviction` | `lru` or `value` | `lru` | Which parked conversation leaves the RAM cache first under pressure. |
| `conversation-cache-disk-mib` | MiB | 0 (off) | Disk budget for parked conversations. |
| `conversation-cache-dir` | directory | model cache folder | Another folder for the disk tier. |

## Drafting

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `drafter` | `dflash2`, `mtp` | `dflash2` on one card | Which drafter drafts. `dflash2` does not run with a layer split. |
| `spec` | integer | 8 | Verify windows of at most N tokens. `0` or `1` turns it off. |

## A tested configuration

This configuration was tested on an RTX 5090:

```json
{
  "version": 2,
  "models": [
    {
      "alias": "qwen4-35b-a3b",
      "model": "models/<pack file>.basalt",
      "gpu": "0",
      "kv": "c2b",
      "max-context": 262144,
      "max-running": 8,
      "vision": "off",
      "drafter": "dflash2"
    }
  ],
  "engine": {
    "conversation-cache-mib": 2048,
    "conversation-cache-slots": 16,
    "conversation-cache-min-free-mib": 12288,
    "conversation-cache-min-tokens": 1024,
    "conversation-cache-disk-mib": 20000,
    "conversation-cache-dir": "cache",
    "ple-io": "ram"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}
```

With this configuration on an RTX 5090 and `c2b`: a 40K-token prompt reads at about 22,500 tok/s, single decode runs at about 425 tok/s, and eight requests at once run at about 1,300 tok/s in all.