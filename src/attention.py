"""GPT-2 attention that reads a quantized KV cache.

Registered in place of the model's eager attention. For per-token schemes
every key and value is quantized on its own. For per-channel schemes a
group is quantized only once it is complete, as in a real cache: a query
sees full-precision keys and values for the tokens in its own, still
filling, group of `group` tokens (KIVI's "residual"). No quantization
scale ever depends on a token later than the query, so nothing leaks
from the future.
"""

import torch

from src.quant import Scheme, fake_quant

CONFIG = {"k": Scheme(None), "v": Scheme(None)}


def _own_group(t: int, group: int, device) -> torch.Tensor:
    pos = torch.arange(t, device=device)
    return (pos[:, None] // group) == (pos[None, :] // group)  # (query, key)


def quantized_attention(module, query, key, value, attention_mask, scaling=None,
                        dropout=0.0, **kwargs):
    ks, vs = CONFIG["k"], CONFIG["v"]
    scaling = scaling or query.size(-1) ** -0.5
    t = query.size(-2)
    causal = torch.ones(t, key.size(-2), dtype=torch.bool, device=query.device).tril(key.size(-2) - t)

    kq = fake_quant(key, ks)
    scores = query @ kq.transpose(-1, -2) * scaling
    if ks.bits is not None and ks.axis == "channel":
        exact = query @ key.transpose(-1, -2) * scaling
        scores = torch.where(_own_group(t, ks.group, query.device), exact, scores)
    scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = torch.softmax(scores, dim=-1).to(value.dtype)

    vq = fake_quant(value, vs)
    if vs.bits is not None and vs.axis == "channel":
        own = _own_group(t, vs.group, query.device)
        out = (weights * own) @ value + (weights * ~own) @ vq
    else:
        out = weights @ vq
    return out.transpose(1, 2), weights
