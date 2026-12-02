import torch

from mamba_cpu import selective_scan_ref, selective_state_update


def test_steps_match_full_scan():
    torch.manual_seed(0)
    batch, dim, seqlen, dstate = 2, 16, 10, 8
    u = torch.randn(batch, dim, seqlen)
    delta = torch.rand(batch, dim, seqlen) * 0.5
    A = -torch.rand(dim, dstate) - 0.5
    B = torch.randn(batch, dstate, seqlen)
    C = torch.randn(batch, dstate, seqlen)
    D = torch.randn(dim)
    z = torch.randn(batch, dim, seqlen)
    dt_bias = torch.rand(dim) * 0.1

    full, last = selective_scan_ref(u, delta, A, B, C, D, z, dt_bias, True, return_last_state=True)

    state = torch.zeros(batch, dim, dstate)
    steps = [
        selective_state_update(
            state, u[..., t], delta[..., t], A, B[..., t], C[..., t], D, z[..., t], dt_bias, True
        )
        for t in range(seqlen)
    ]
    torch.testing.assert_close(torch.stack(steps, -1), full, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(state, last, rtol=1e-5, atol=1e-5)


def test_multihead_matches_flattened():
    # Mamba-2 layout with ngroups=1 is Mamba-1 with dim = nheads * headdim.
    torch.manual_seed(0)
    batch, nheads, headdim, dstate = 2, 4, 3, 8
    state = torch.randn(batch, nheads, headdim, dstate)
    x = torch.randn(batch, nheads, headdim)
    dt = torch.rand(batch, nheads, headdim)
    A = -torch.rand(nheads, headdim, dstate)
    B = torch.randn(batch, 1, dstate)
    C = torch.randn(batch, 1, dstate)
    D = torch.randn(nheads, headdim)

    flat_state = state.reshape(batch, -1, dstate).clone()
    out = selective_state_update(state, x, dt, A, B, C, D)
    flat_out = selective_state_update(
        flat_state, x.reshape(batch, -1), dt.reshape(batch, -1), A.reshape(-1, dstate),
        B[:, 0], C[:, 0], D.reshape(-1),
    )
    torch.testing.assert_close(out.reshape(batch, -1), flat_out)
    torch.testing.assert_close(state.reshape(batch, -1, dstate), flat_state)


# ---- native kernel vs the PyTorch implementation ------------------------------

import pytest  # noqa: E402

import importlib  # noqa: E402

ssu_module = importlib.import_module("mamba_cpu.ops.selective_state_update")


def torch_update(state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False):
    """The pure-PyTorch path, run on a copy of state."""
    state = state.clone()
    has_heads = state.dim() > 3
    if not has_heads:
        state, x, dt, A, B, C = (
            state.unsqueeze(1), x.unsqueeze(1), dt.unsqueeze(1), A.unsqueeze(0), B.unsqueeze(1), C.unsqueeze(1)
        )
        D = None if D is None else D.unsqueeze(0)
        z = None if z is None else z.unsqueeze(1)
        dt_bias = None if dt_bias is None else dt_bias.unsqueeze(0)
    out = ssu_module._torch(state, x, dt, A, B, C, D, z, dt_bias, dt_softplus)
    return (out, state) if has_heads else (out.squeeze(1), state.squeeze(1))


def no_torch_path(*args, **kwargs):
    raise AssertionError("expected the native kernel, got the PyTorch fallback")


def check_native(state, *args, **kwargs):
    want_out, want_state = torch_update(state, *args, **kwargs)
    with torch.no_grad(), pytest.MonkeyPatch.context() as mp:
        mp.setattr(ssu_module, "_torch", no_torch_path)
        out = selective_state_update(state, *args, **kwargs)
    torch.testing.assert_close(out, want_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(state, want_state, rtol=1e-5, atol=1e-5)


@pytest.mark.usefixtures("cpu_isa")
@pytest.mark.parametrize("batch", [1, 3, 64])  # 64 is enough work to use several threads
@pytest.mark.parametrize("has_D,has_z,has_bias,softplus", [
    (False, False, False, False), (True, True, True, True), (True, False, True, False),
])
@pytest.mark.parametrize("dstate", [1, 16, 19])
def test_native_mamba1(batch, has_D, has_z, has_bias, softplus, dstate):
    g = torch.Generator().manual_seed(0)
    dim = 48
    check_native(
        torch.randn(batch, dim, dstate, generator=g),
        torch.randn(batch, dim, generator=g),
        torch.randn(batch, dim, generator=g),
        -torch.rand(dim, dstate, generator=g),
        torch.randn(batch, dstate, generator=g),
        torch.randn(batch, dstate, generator=g),
        D=torch.randn(dim, generator=g) if has_D else None,
        z=torch.randn(batch, dim, generator=g) if has_z else None,
        dt_bias=torch.randn(dim, generator=g) if has_bias else None,
        dt_softplus=softplus,
    )


@pytest.mark.usefixtures("cpu_isa")
def test_native_strided_views_like_transformers():
    # transformers passes slices of transposed projections, not contiguous tensors.
    g = torch.Generator().manual_seed(0)
    batch, dim, dstate = 2, 32, 16
    xz = torch.randn(batch, 1, 2 * dim, generator=g).transpose(1, 2)  # (b, 2d, 1), as in_proj(...).transpose
    x, z = xz[:, :dim, 0], xz[:, dim:, 0]
    dt = torch.randn(batch, 3 * dim, generator=g)[:, ::3]
    BC = torch.randn(batch, 1, 2 * dstate + 5, generator=g)
    B, C = BC[:, 0, 5 : 5 + dstate], BC[:, 0, 5 + dstate :]
    A = -torch.rand(dstate, dim, generator=g).t()  # column-major A
    assert not x.is_contiguous() and not dt.is_contiguous() and not A.is_contiguous()
    check_native(
        torch.randn(batch, dim, dstate, generator=g), x, dt, A, B, C,
        D=torch.randn(dim, generator=g), z=z, dt_bias=torch.randn(dim, generator=g), dt_softplus=True,
    )


@pytest.mark.usefixtures("cpu_isa")
@pytest.mark.parametrize("ngroups", [1, 2, 4])
def test_native_multihead_broadcast_inputs(ngroups):
    # Mamba-2 passes A, D and dt_bias broadcast over headdim / dstate with stride 0.
    g = torch.Generator().manual_seed(0)
    batch, nheads, headdim, dstate = 3, 8, 5, 16
    A = (-torch.rand(nheads, generator=g))[:, None, None].expand(nheads, headdim, dstate)
    D = torch.randn(nheads, generator=g)[:, None].expand(nheads, headdim)
    dt_bias = torch.randn(nheads, generator=g)[:, None].expand(nheads, headdim)
    dt = torch.randn(batch, nheads, generator=g)[:, :, None].expand(batch, nheads, headdim)
    check_native(
        torch.randn(batch, nheads, headdim, dstate, generator=g),
        torch.randn(batch, nheads, headdim, generator=g), dt, A,
        torch.randn(batch, ngroups, dstate, generator=g),
        torch.randn(batch, ngroups, dstate, generator=g),
        D=D, z=torch.randn(batch, nheads, headdim, generator=g), dt_bias=dt_bias, dt_softplus=True,
    )


def test_native_size_one_broadcast_and_low_precision():
    g = torch.Generator().manual_seed(0)
    batch, nheads, headdim, dstate = 2, 4, 3, 8
    D = torch.randn(nheads, 1, generator=g)  # broadcasts over headdim
    x = torch.randn(batch, nheads, headdim, generator=g).bfloat16()
    args = (
        x, torch.randn(batch, nheads, headdim, generator=g), -torch.rand(nheads, headdim, dstate, generator=g),
        torch.randn(batch, 1, dstate, generator=g), torch.randn(batch, 1, dstate, generator=g),
    )
    state = torch.randn(batch, nheads, headdim, dstate, generator=g)
    want_out, want_state = torch_update(state, *args, D=D)
    with torch.no_grad():
        out = selective_state_update(state, *args, D=D)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, want_out, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(state, want_state, rtol=1e-5, atol=1e-5)


def test_native_rejects_bad_shapes():
    state = torch.zeros(2, 4, 3, 8)
    x = torch.zeros(2, 4, 3)
    with pytest.raises(ValueError):  # D does not broadcast to (nheads, headdim)
        selective_state_update(state, x, x, torch.zeros(4, 3, 8), torch.zeros(2, 1, 8), torch.zeros(2, 1, 8),
                               D=torch.zeros(4, 2))
    with pytest.raises(ValueError):  # nheads not divisible by ngroups
        selective_state_update(state, x, x, torch.zeros(4, 3, 8), torch.zeros(2, 3, 8), torch.zeros(2, 3, 8))


def test_grad_and_non_fp32_state_use_torch_path():
    g = torch.Generator().manual_seed(0)
    batch, dim, dstate = 2, 8, 4
    D = torch.randn(dim, generator=g, requires_grad=True)
    args = [torch.randn(batch, dim, generator=g), torch.rand(batch, dim, generator=g),
            -torch.rand(dim, dstate, generator=g), torch.randn(batch, dstate, generator=g),
            torch.randn(batch, dstate, generator=g)]
    out = selective_state_update(torch.zeros(batch, dim, dstate), *args, D=D)
    out.sum().backward()  # only possible on the autograd-visible PyTorch path
    torch.testing.assert_close(D.grad, args[0].sum(0))

    state64 = torch.randn(batch, dim, dstate, dtype=torch.float64)
    want_out, want_state = torch_update(state64, *args)
    out = selective_state_update(state64, *args)
    assert state64.dtype == torch.float64
    torch.testing.assert_close(state64, want_state)
