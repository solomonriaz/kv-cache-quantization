"""Asymmetric round-to-nearest quantization of the KV cache, simulated.

Keys and values are quantized, then immediately dequantized, before
attention reads them. That gives exactly the numbers a model would see
if its cache were stored at that precision, without writing kernels.

Two groupings, following KIVI (Liu et al., 2024):
- per-token: one scale and zero point per token, per head, over its
  head_dim channels.
- per-channel: one scale and zero point per channel, per head, over a
  group of `group` consecutive tokens. Keys have a few channels with very
  large values (outliers); grouping by channel keeps those from
  stretching everyone else's scale.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Scheme:
    bits: int | None  # None = full precision
    axis: str = "token"  # "token" or "channel"
    group: int = 32  # tokens per group for per-channel


def fake_quant(x: torch.Tensor, scheme: Scheme) -> torch.Tensor:
    """x: (batch, heads, tokens, head_dim)."""
    if scheme.bits is None:
        return x
    levels = 2**scheme.bits - 1
    if scheme.axis == "token":
        lo = x.amin(-1, keepdim=True)
        hi = x.amax(-1, keepdim=True)
        scale = (hi - lo).clamp_min(1e-8) / levels
        return ((x - lo) / scale).round().clamp(0, levels) * scale + lo
    # Per-channel over groups of tokens; pad the tail group.
    b, h, t, d = x.shape
    g = scheme.group
    pad = (-t) % g
    xp = torch.nn.functional.pad(x, (0, 0, 0, pad), value=0.0) if pad else x
    xg = xp.view(b, h, -1, g, d)
    if pad:
        # Ignore padding when finding the range of the last group.
        mask = torch.zeros(xp.shape[2], dtype=torch.bool, device=x.device)
        mask[t:] = True
        mask = mask.view(-1, g)[None, None, :, :, None]
        lo = xg.masked_fill(mask, float("inf")).amin(3, keepdim=True)
        hi = xg.masked_fill(mask, float("-inf")).amax(3, keepdim=True)
    else:
        lo = xg.amin(3, keepdim=True)
        hi = xg.amax(3, keepdim=True)
    scale = (hi - lo).clamp_min(1e-8) / levels
    q = ((xg - lo) / scale).round().clamp(0, levels) * scale + lo
    return q.view(b, h, -1, d)[:, :, :t]


def bytes_per_token(bits: int | None, layers: int, heads: int, head_dim: int,
                    axis_k: str, axis_v: str, group: int = 32) -> float:
    """Cache bytes per token for K and V, including scales and zero points
    stored in float16."""
    def one(axis: str) -> float:
        if bits is None:
            return heads * head_dim * 2  # float16 storage
        payload = heads * head_dim * bits / 8
        meta = heads * 2 * 2 if axis == "token" else heads * head_dim * 2 * 2 / group
        return payload + meta
    return layers * (one(axis_k) + one(axis_v))
