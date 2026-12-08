# Running the server

## Install

**Densillion is for Windows with Qwen4 only:** it runs on Windows x64 only, with one NVIDIA Blackwell GPU, and serves Qwen4-35B-A3B only. There is no Linux or macOS version. You need Windows 10 1903 or newer, a GPU of compute capability 12.0 such as an RTX 5090, a CUDA 13 driver, and Python 3.12 or newer. Leave enough RAM free for the experts that do not fit in VRAM.

Download `densillion-<version>-windows-x64.zip` from https://github.com/weih97837-design/densillion/releases and unpack it. The archive holds no CUDA libraries and no Python environment.

Then create a virtual environment and install the requirements:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

The server uses that `.venv` when it is at the top of the unpacked folder.

Get the weights from the [Qwen4-35B-A3B model pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) and put the `.basalt` file where your config can name it. Paths in the config are relative to the config file.

## Start

Write `densillion_config.json`, then run:

```powershell
bin\densillion.exe serve --config densillion_config.json
```

The server listens on 127.0.0.1. The port is `server.port`, 8080 by default.

A tested config:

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

See [configuration](configuration.md) for every setting.

## KV cache

`"kv"` picks the format. `"c2b"` is compressed and uses about 3.6 KB per token. `"nvfp4"` uses about 6.4 KB per token. Eight slots of 262144 tokens need about 9 GiB with `c2b` and about 14 GiB with `nvfp4`, when every slot is full. KV is backed on demand as conversations grow, so you do not pay all of it at once.

## Start-up

The page is up at once and the model loads behind it. The header reads `Loading` with the percent over a progress bar while the weights load. `/health` and `/metrics` show the load: `load.percent` and `load.gib`, the GiB placed so far over every byte the model loads. A failed start-up load ends the server. Requests wait during a load and get a 503 if it fails.

Batched serving loads every CUDA kernel at start. This costs about 300 MiB of VRAM. The CUDA log then lists many `cannot be found in library` lines for cuBLAS kernels that have no sm_120 build. They are harmless.

## Concurrent requests

`"max-running"` sets how many requests run at once. The tested config uses 8. Every slot can reach the whole `max-context`. A request longer than that is refused with a 400 that names the length.

Measured on an RTX 5090 with `c2b`:

- A 40K-token prompt read at about 22,500 tok/s.
- Single decode at about 425 tok/s.
- Eight requests at once at about 1,300 tok/s in all.

## The console log

Every line starts with `[server]`. Values are `key=value`. Start-up prints a legend, a line per model, `ready`, `loaded`, `kv`, `slots`. While a prompt is read, a slot prints `pp=<read>/<total>` with the rate. While requests generate, a `live` line appears every 2 s. Each request ends with one `done` line:

```
[server] s1 done  pp=96/89c 0.1s  tg=1720 119.6t/s acc=65% dl=2.9  ttft=0.1s  end=stop  hit=89.7%  pcie=39.3%
```

- `pp=<prompt tokens>/<cached>c`: the rate counts newly read tokens only.
- `acc`: drafts accepted over drafts offered. `dl`: tokens per window. Both are absent when the request did not draft.
- `end`: `stop`, `length`, `cancelled`, `disconnect` or `error`.
- `hit`: expert cache hit rate. `pcie`: share of routed experts read over PCIe.

## The web page

The server's address serves a page. At `http://127.0.0.1:<port>/` the sidebar has six sections:

- Overview: decode and prefill rates, each slot's context fill, VRAM, the conversation cache, recent requests, and the totals.
- Slots: a row per slot with its current request, or its last one when idle.
- Hardware: GPU, CPU, RAM, disk reads, and the SSD conversation cache, with bytes used against the disk budget, the file count, and the free room on the volume.
- Requests: every recent request with its prompt, thinking and answer. `j` and `k` step through the list.
- Logs: the console lines, all or warnings only.
- Chat: a simple chat with the loaded model, with a system prompt and a reasoning level. The conversation stays in the browser tab.

`/api-monitor` opens the page at Requests. `/metrics`, `/slots` and `/api/logs` are JSON endpoints for external clients.

## Video

Qwen4-35B-A3B reads video when image input is on. A user message names a video the way it names an image. An image may not sit in a system prompt.

Frames are sampled as the model's own processor samples them: 2 a second, 4 to 768, evenly spaced. A part may set `fps` (up to 60) and `max_frames` (4 to 768). All frames are scaled to one size so the whole video fits `video-max-tokens`, which for this model is 12,288 image tokens. Audio and rotation metadata are not read, so a phone's portrait clip arrives sideways.

Decoding uses FFmpeg 6, 7, 8 or 9 from the machine. On Windows, put the shared FFmpeg build beside `densillion.exe` or in a `PATH` directory. The current directory is never searched. Without it, video is off, and the server says why at start. A video may be 1 GiB.

## Conversations across restarts

Conversations of at least 8,192 tokens are written to the conversation cache folder when they leave RAM, when a session ends, or at exit. Only the system prompt's and the last three turns' states are stored. After a restart, a prompt that starts with a stored conversation reads it back.