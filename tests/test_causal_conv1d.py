import pytest
import torch

from mamba_cpu import causal_conv1d_fn, causal_conv1d_ref, causal_conv1d_update


@pytest.mark.parametrize("width", [2, 4])
@pytest.mark.parametrize("activation", [None, "silu"])
@pytest.mark.parametrize("has_bias", [False, True])
def test_matches_reference(width, activation, has_bias):
    torch.manual_seed(0)
    x = torch.randn(2, 8, 37)
    w = torch.randn(8, width)
    b = torch.randn(8) if has_bias else None
    out = causal_conv1d_fn(x, w, b, activation=activation)
    torch.testing.assert_close(out, causal_conv1d_ref(x, w, b, activation), rtol=1e-5, atol=1e-5)


def test_initial_and_final_states_chain():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 40)
    w = torch.randn(8, 4)
    full = causal_conv1d_fn(x, w, activation="silu")
    a, state = causal_conv1d_fn(x[..., :25], w, activation="silu", return_final_states=True)
    b = causal_conv1d_fn(x[..., 25:], w, initial_states=state, activation="silu")
    torch.testing.assert_close(torch.cat([a, b], -1), full)


def test_update_matches_full_conv():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 12)
    w = torch.randn(8, 4)
    bias = torch.randn(8)
    full = causal_conv1d_fn(x, w, bias, activation="silu")
    state = torch.zeros(2, 8, 4)
    steps = [causal_conv1d_update(x[..., t], state, w, bias, "silu") for t in range(12)]
    torch.testing.assert_close(torch.stack(steps, -1), full, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("state_len", [3, 4, 6])
@pytest.mark.parametrize("seqlen", [1, 5])
def test_update_multi_token_matches_full_conv(state_len, seqlen):
    torch.manual_seed(0)
    x = torch.randn(2, 8, 12 + seqlen)
    w = torch.randn(8, 4)
    full = causal_conv1d_fn(x, w, activation="silu")
    state = torch.zeros(2, 8, state_len)
    causal_conv1d_update(x[..., :12], state, w)
    out = causal_conv1d_update(x[..., 12:], state, w, activation="silu")
    assert out.shape == (2, 8, seqlen)
    torch.testing.assert_close(out, full[..., 12:], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(state, x[..., -state_len:])


def test_final_states_out_buffer():
    x = torch.randn(2, 8, 10)
    w = torch.randn(8, 4)
    buf = torch.empty(2, 8, 3)
    _, final = causal_conv1d_fn(x, w, return_final_states=True, final_states_out=buf)
    assert final is buf
    torch.testing.assert_close(buf, x[..., -3:])


def test_mixed_dtypes_return_input_dtype():
    x = torch.randn(2, 8, 10).bfloat16()
    w = torch.randn(8, 4)
    out = causal_conv1d_fn(x, w, torch.randn(8), activation="silu")
    assert out.dtype == torch.bfloat16
    state = torch.zeros(2, 8, 4, dtype=torch.bfloat16)
    assert causal_conv1d_update(x[..., 0], state, w).dtype == torch.bfloat16


# ---- native update kernel vs the PyTorch implementation -----------------------

import importlib  # noqa: E402

conv_module = importlib.import_module("mamba_cpu.ops.causal_conv1d")


def no_torch_path(*args, **kwargs):
    raise AssertionError("expected the native kernel, got the PyTorch fallback")


def check_native_update(x, conv_state, weight, bias, activation):
    want_state = conv_state.clone()
    x_seq = x.unsqueeze(-1) if x.dim() == 2 else x
    want = conv_module._conv_update_torch(x_seq, want_state, weight, bias, activation)
    if x.dim() == 2:
        want = want.squeeze(-1)
    with torch.no_grad(), pytest.MonkeyPatch.context() as mp:
        mp.setattr(conv_module, "_conv_update_torch", no_torch_path)
        got = causal_conv1d_update(x, conv_state, weight, bias, activation)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(conv_state, want_state, rtol=0, atol=0)


@pytest.mark.usefixtures("cpu_isa")
@pytest.mark.parametrize("width", [2, 3, 4, 5])  # 5 takes the generic path
@pytest.mark.parametrize("extra_state", [0, 1, 3])  # state_len = width - 1 + extra_state
@pytest.mark.parametrize("seqlen", [None, 1, 3])  # None: 2D x
@pytest.mark.parametrize("activation,has_bias", [(None, False), ("silu", True), ("swish", False)])
def test_native_update(width, extra_state, seqlen, activation, has_bias):
    g = torch.Generator().manual_seed(0)
    batch, dim = 3, 40
    x_shape = (batch, dim) if seqlen is None else (batch, dim, seqlen)
    check_native_update(
        torch.randn(*x_shape, generator=g),
        torch.randn(batch, dim, width - 1 + extra_state, generator=g),
        torch.randn(dim, width, generator=g),
        torch.randn(dim, generator=g) if has_bias else None,
        activation,
    )


@pytest.mark.usefixtures("cpu_isa")
def test_native_update_strided_and_threaded():
    # x as transformers passes it: a channel slice of a transposed projection.
    g = torch.Generator().manual_seed(0)
    batch, dim, width = 64, 512, 4
    proj = torch.randn(batch, 1, 2 * dim, generator=g).transpose(1, 2)
    x = proj[:, :dim]
    weight = torch.randn(width, dim, generator=g).t()
    bias = torch.randn(2 * dim, generator=g)[::2]
    assert not x.is_contiguous() and not weight.is_contiguous() and not bias.is_contiguous()
    check_native_update(x, torch.randn(batch, dim, width, generator=g), weight, bias, "silu")


def test_native_update_silu_extremes_and_nan():
    weight = torch.zeros(4, 2)
    weight[:, 1] = 1.0  # out = x
    x = torch.tensor([[-200.0, -30.0, 30.0, float("nan")]])
    out = causal_conv1d_update(x, torch.zeros(1, 4, 1), weight, activation="silu")
    torch.testing.assert_close(out[0, :3], torch.nn.functional.silu(x[0, :3]))
    assert out[0, 3].isnan()


def test_native_update_bf16_input():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 8, generator=g).bfloat16()
    state = torch.randn(2, 8, 3, generator=g)
    weight = torch.randn(8, 4, generator=g)
    want_state = state.clone()
    want = conv_module._conv_update_torch(x.unsqueeze(-1), want_state, weight, None, "silu").squeeze(-1)
    with torch.no_grad():
        got = causal_conv1d_update(x, state, weight, activation="silu")
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)
    # The native path keeps the fp32 state exact instead of rounding it through bf16.
    torch.testing.assert_close(state[..., -1], x.float())


def test_update_with_grad_uses_torch_path():
    g = torch.Generator().manual_seed(0)
    weight = torch.randn(8, 4, generator=g, requires_grad=True)
    out = causal_conv1d_update(torch.randn(2, 8, generator=g), torch.randn(2, 8, 3, generator=g), weight)
    out.sum().backward()
    assert weight.grad is not None


def test_update_rejects_bad_activation():
    with pytest.raises(ValueError):
        causal_conv1d_update(torch.randn(2, 8), torch.randn(2, 8, 3), torch.randn(8, 4), activation="relu")
