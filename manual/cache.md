# The KV cache and the conversation cache

<img src="../assets/quarkkv-icon.png" alt="QuarkKV" width="88" align="right">

Densillion keeps two kinds of state for a conversation: the **KV cache**, which holds the keys and values of every token
the model has read, and the **conversation cache**, which keeps whole conversations after their request ends so the
next turn does not read them again.

## KV formats

The K/V cache is **QuarkKV**, about 4.5 KB a token. It is the only format of a release: set `"kv": "quark"` in the
model's entry of the configuration file, or leave `kv` out.

QuarkKV is compressed: each block of 16 tokens is rotated, shifted by its mean and coded with a trellis codebook, with
one small scale per token. Keys take 3 bits a value and values 2, because attention suffers more from a coarse key. It
needs about 30% less VRAM than an NVFP4 cache (6.4 KB a token). The first 128 tokens of a conversation and the most
recent ones stay in FP16.

The KV cache is backed as a conversation grows: eight slots that hold short conversations take little VRAM.

## When VRAM runs short

When the slots need more KV than the GPU has free, Densillion first moves idle conversations out of VRAM (they stay in
the conversation cache and come back when their next turn arrives). Only then does it take room from the GPU's expert
cache; experts that leave it are read from RAM, which slows decoding.

## The conversation cache

A conversation moves through three tiers:

1. **VRAM**, while it runs and while its slot is idle.
2. **RAM**, when the GPU needs its room. `conversation-cache-mib` sets how much RAM the tier may use.
3. **SSD**, when the server stops. `conversation-cache-disk-mib` sets the space and
   `conversation-cache-dir` the folder. `0` turns the SSD tier off.

After a restart, the next turn of a conversation is read back from the SSD: a 30K-token conversation comes back in
well under 100 ms instead of being read again.

```json
"engine": {
  "conversation-cache-mib": 2048,
  "conversation-cache-disk-mib": 20000,
  "conversation-cache-dir": "cache"
}
```

The web page's **Hardware** section shows the SSD tier: the bytes of its files against the budget, how many files there
are, and how much room is left on the volume.

## Getting the most reuse

A turn reuses the cache only when the client sends the conversation back as it was. With a reasoning model, send the
earlier turns' `reasoning_content` back with their `content`: without it, the history no longer matches what the
cache holds, and the turn is read again from the start.
