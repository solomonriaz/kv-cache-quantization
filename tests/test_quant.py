import torch

from src.quant import Scheme, fake_quant


def test_full_precision_is_identity():
    x = torch.randn(1, 2, 10, 8)
    assert torch.equal(fake_quant(x, Scheme(None)), x)


def test_error_shrinks_with_more_bits():
    torch.manual_seed(0)
    x = torch.randn(1, 4, 100, 64)
    errs = [(fake_quant(x, Scheme(b, axis)) - x).abs().mean().item()
            for axis in ("token", "channel") for b in (2, 4, 8)]
    assert errs[0] > errs[1] > errs[2] and errs[3] > errs[4] > errs[5]


def test_per_channel_handles_outlier_channels_better():
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 64)
    x[..., 3] *= 50  # one outlier channel, as real keys have
    tok = (fake_quant(x, Scheme(4, "token")) - x)[..., [c for c in range(64) if c != 3]]
    ch = (fake_quant(x, Scheme(4, "channel")) - x)[..., [c for c in range(64) if c != 3]]
    assert ch.abs().mean() < tok.abs().mean() / 5


def test_ragged_last_group_keeps_shape_and_values_in_range():
    x = torch.randn(2, 3, 45, 16)
    y = fake_quant(x, Scheme(4, "channel", group=32))
    assert y.shape == x.shape
    assert (y - x).abs().max() < (x.amax() - x.amin()) / 15 + 1e-5
