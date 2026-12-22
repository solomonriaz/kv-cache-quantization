# kv-cache-quantization

[![tests](https://github.com/solomonriaz/kv-cache-quantization/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/kv-cache-quantization/actions/workflows/tests.yml)

How far can a transformer's KV cache be compressed before the model gets
worse? GPT-2 and GPT-2 Medium on WikiText-2, with keys and values
quantized to 8, 4 and 2 bits, comparing the naive per-token scheme with
per-channel keys (the idea behind KIVI, Liu et al., 2024).

During generation the KV cache grows with every token and often uses
more memory than the weights, so shrinking it means longer contexts or
more users per GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="At 2 bits, only per-channel keys keep the model working. full precision 18.5; 4 bits, per token 18.9; 4 bits, per channel 18.5; 2 bits, per token 165.6; 2 bits, per channel 19.7">
</picture>

## Method

- `src/quant.py`: asymmetric round-to-nearest quantization with a scale
  and zero point per group, quantized and immediately dequantized
  ("fake quant"). Attention therefore sees exactly the values a
  low-precision cache would return, without needing custom kernels.
  - **Per-token:** one scale per token per head, across its 64 channels.
  - **Per-channel:** one scale per channel per head, across a group of
    32 tokens. Keys have a few channels with very large values; per-token
    scales stretch to fit those outliers and crush every other channel.
- `src/attention.py`: replaces GPT-2's attention so it reads the
  quantized cache. As in a real cache, a per-channel group is quantized
  only once it is full, so a query never depends on later tokens. A test
  checks this, and another checks the unquantized path matches stock
  GPT-2 exactly.
- **Evaluation:** perplexity on the WikiText-2 test set (287,644 tokens),
  sliding window of 1,024 with stride 512.
- **Memory:** cache bytes per token, counting scales and zero points
  stored in float16, relative to a float16 cache.

## Results

From `metrics.json`, written by `python evaluate.py`.

**GPT-2 (124M)**, full-precision perplexity 25.17:

| Cache | Memory vs fp16 | Perplexity | Change |
|---|---:|---:|---:|
| int8 K+V, per-token | 0.53× | 25.17 | +0.02% |
| int4 K+V, per-token | 0.28× | 26.38 | +4.8% |
| **int4 K per-channel, V per-token** | 0.30× | **25.26** | **+0.35%** |
| int2 K+V, per-token | 0.16× | 298.3 | +1085% (broken) |
| **int2 K per-channel, V per-token** | 0.17× | **30.28** | **+20%** |

**GPT-2 Medium (355M)**, full-precision perplexity 18.46:

| Cache | Memory vs fp16 | Perplexity | Change |
|---|---:|---:|---:|
| int8 K+V, per-token | 0.53× | 18.46 | +0.01% |
| int4 K+V, per-token | 0.28× | 18.91 | +2.4% |
| **int4 K per-channel, V per-token** | 0.30× | **18.51** | **+0.27%** |
| int2 K+V, per-token | 0.16× | 165.6 | +797% (broken) |
| **int2 K per-channel, V per-token** | 0.17× | **19.72** | **+6.8%** |

**Keys are the hard part.** At 4 bits per-token, quantizing only the
keys costs GPT-2 +4.4%; quantizing only the values costs +0.24%. Per-token
2-bit caches break completely, while grouping keys by channel keeps
2-bit usable, at about a sixth of the fp16 memory. The larger model
loses less at every setting.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download.py   # WikiText-2 test split into data/
pytest -q                    # quantizer and attention tests
python evaluate.py           # ~1.5 h on an M4 for both models
```

## Limitations

- **Simulated, not stored.** Values are quantized and dequantized in
  float32, so this measures accuracy, not speed. Real savings need
  kernels that read packed 2- and 4-bit data.
- **The full-precision window is not counted.** Per-channel schemes keep
  up to 31 recent tokens unquantized until their group fills. That is
  small next to long contexts but excluded from the memory column.
- **Perplexity only.** Long-context retrieval and generation quality can
  degrade differently.
- **Small, older models.** GPT-2 has no grouped-query attention. Modern
  models with fewer KV heads have different outlier patterns.

## Data

WikiText-2 (Merity et al., 2016), CC BY-SA 3.0, downloaded from the
Hugging Face Hub by the script and not included here.

## License

MIT, for the code in this repository.
