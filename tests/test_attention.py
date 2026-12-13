"""With no quantization, the patched attention must match GPT-2 exactly."""

import torch
from transformers import GPT2Config, GPT2LMHeadModel
from transformers.models.gpt2 import modeling_gpt2

from src import attention
from src.quant import Scheme


def test_full_precision_matches_stock_attention():
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=50,
                                       attn_implementation="eager")).eval()
    ids = torch.randint(0, 50, (1, 40))
    with torch.no_grad():
        stock = model(ids).logits
        original = modeling_gpt2.eager_attention_forward
        modeling_gpt2.eager_attention_forward = attention.quantized_attention
        attention.CONFIG["k"] = attention.CONFIG["v"] = Scheme(None)
        try:
            patched = model(ids).logits
        finally:
            modeling_gpt2.eager_attention_forward = original
    assert torch.allclose(stock, patched, atol=1e-5)


def test_no_future_leak_in_per_channel_keys():
    """Changing a later token must not change an earlier token's output."""
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=50,
                                       attn_implementation="eager")).eval()
    original = modeling_gpt2.eager_attention_forward
    modeling_gpt2.eager_attention_forward = attention.quantized_attention
    attention.CONFIG["k"] = Scheme(2, "channel", group=8)
    attention.CONFIG["v"] = Scheme(2, "channel", group=8)
    try:
        a = torch.randint(0, 50, (1, 40))
        b = a.clone()
        b[0, 30:] = (b[0, 30:] + 7) % 50
        with torch.no_grad():
            la, lb = model(a).logits, model(b).logits
    finally:
        modeling_gpt2.eager_attention_forward = original
        attention.CONFIG["k"] = attention.CONFIG["v"] = Scheme(None)
    assert torch.allclose(la[0, :30], lb[0, :30], atol=1e-5)
