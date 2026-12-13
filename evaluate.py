"""WikiText-2 perplexity of GPT-2 with its KV cache at lower precision.

    python scripts/download.py && python evaluate.py

Writes metrics.json; every number in the README comes from it.
"""

import json
import pathlib
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gpt2 import modeling_gpt2

from src import attention
from src.quant import Scheme, bytes_per_token

ROOT = pathlib.Path(__file__).resolve().parent
MAX_LEN, STRIDE = 1024, 512

SETTINGS = {
    "fp32 (reference)": (Scheme(None), Scheme(None)),
    "int8 K+V per-token": (Scheme(8, "token"), Scheme(8, "token")),
    "int4 K+V per-token": (Scheme(4, "token"), Scheme(4, "token")),
    "int4 K per-channel, V per-token (KIVI)": (Scheme(4, "channel"), Scheme(4, "token")),
    "int4 K only, per-token": (Scheme(4, "token"), Scheme(None)),
    "int4 V only, per-token": (Scheme(None), Scheme(4, "token")),
    "int2 K+V per-token": (Scheme(2, "token"), Scheme(2, "token")),
    "int2 K per-channel, V per-token (KIVI)": (Scheme(2, "channel"), Scheme(2, "token")),
}


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def perplexity(model, ids: torch.Tensor) -> float:
    """Sliding-window perplexity (window 1024, stride 512); each token is
    scored once, with at least 512 tokens of context after the first."""
    nll, counted, prev_end = 0.0, 0, 0
    for begin in range(0, ids.size(1), STRIDE):
        end = min(begin + MAX_LEN, ids.size(1))
        target_len = end - prev_end
        window = ids[:, begin:end]
        labels = window.clone()
        labels[:, :-target_len] = -100
        loss = model(window, labels=labels).loss
        n = (labels[:, 1:] != -100).sum().item()
        nll += loss.item() * n
        counted += n
        prev_end = end
        if end == ids.size(1):
            break
    return float(torch.exp(torch.tensor(nll / counted)))


def main() -> None:
    dev = device()
    text = "\n\n".join(pd.read_parquet(ROOT / "data" / "wikitext2-test.parquet")["text"])
    tok = AutoTokenizer.from_pretrained("gpt2")
    ids = tok(text, return_tensors="pt").input_ids.to(dev)
    modeling_gpt2.eager_attention_forward = attention.quantized_attention

    results = {"setup": {"device": dev, "tokens": int(ids.size(1)), "window": MAX_LEN,
                         "stride": STRIDE, "group": 32}, "models": {}}
    for name in ["gpt2", "gpt2-medium"]:
        model = AutoModelForCausalLM.from_pretrained(name, attn_implementation="eager").to(dev).eval()
        cfg = model.config
        head_dim = cfg.n_embd // cfg.n_head
        rows = {}
        for label, (k, v) in SETTINGS.items():
            attention.CONFIG["k"], attention.CONFIG["v"] = k, v
            start = time.perf_counter()
            ppl = perplexity(model, ids)
            bits = k.bits if k.bits == v.bits else None
            size = bytes_per_token(bits, cfg.n_layer, cfg.n_head, head_dim, k.axis, v.axis) \
                if (k.bits == v.bits) else None
            rows[label] = {
                "perplexity": round(ppl, 3),
                "kv_bytes_per_token": round(size) if size else None,
                "seconds": round(time.perf_counter() - start, 1),
            }
            print(name, label, rows[label], flush=True)
        ref = rows["fp32 (reference)"]["perplexity"]
        fp16 = rows["fp32 (reference)"]["kv_bytes_per_token"]
        for r in rows.values():
            r["perplexity_increase_pct"] = round(100 * (r["perplexity"] / ref - 1), 2)
            if r["kv_bytes_per_token"]:
                r["memory_vs_fp16"] = round(r["kv_bytes_per_token"] / fp16, 3)
        results["models"][name] = rows
        del model
    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
