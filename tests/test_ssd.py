import pytest
import torch
import torch.nn.functional as F

from mamba_cpu import (
    causal_conv1d_fn,
    causal_conv1d_ref,
    mamba_chunk_scan_combined,
    mamba_split_conv1d_scan_combined,
    rmsnorm_fn,
    ssd_scan_ref,
)

pytestmark = pytest.mark.usefixtures("cpu_isa")


def make_inputs(batch, seqlen, nheads, headdim, dstate, ngroups, *, D_shape="h", has_z=True,
                has_bias=True, has_init=False, packed=False, dtype=torch.float32, requires_grad=False):
    g = torch.Generator().manual_seed(0)

    def rand(*shape, scale=1.0, dt=dtype):
        return (torch.randn(*shape, generator=g) * scale).to(dt).requires_grad_(requires_grad)

    seq_idx = None
    if packed:
        # Batch rows split into 1, 2 and 3 packed sequences.
        cuts = [sorted(torch.randperm(seqlen - 1, generator=g)[: i % 3].add(1).tolist()) for i in range(batch)]
        seq_idx = torch.stack([
            torch.bucketize(torch.arange(seqlen), torch.tensor(c, dtype=torch.long), right=True)
            for c in cuts
        ]).int()
    return dict(
        x=rand(batch, seqlen, nheads, headdim),
        dt=rand(batch, seqlen, nheads, scale=0.5),
        A=(-torch.rand(nheads, generator=g) - 0.5).requires_grad_(requires_grad),
        B=rand(batch, seqlen, ngroups, dstate),
        C=rand(batch, seqlen, ngroups, dstate),
        D=None if D_shape is None else rand(*((nheads,) if D_shape == "h" else (nheads, headdim)), dt=torch.float32),
        z=rand(batch, seqlen, nheads, headdim) if has_z else None,
        dt_bias=(torch.rand(nheads, generator=g) * 0.1).requires_grad_(requires_grad) if has_bias else None,
        initial_states=rand(batch, nheads, headdim, dstate, dt=torch.float32) if has_init else None,
        seq_idx=seq_idx,
    )


SHAPES = [
    # batch, seqlen, nheads, headdim, dstate, ngroups
    (1, 1, 1, 1, 1, 1),
    (2, 37, 4, 8, 16, 2),
    (1, 300, 6, 16, 32, 3),  # several backward checkpoint chunks
    (3, 64, 8, 4, 8, 1),
]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("opts", [
    dict(D_shape=None, has_z=False, has_bias=False),
    dict(D_shape="h", has_z=True, has_bias=True, has_init=True),
    dict(D_shape="hp", has_z=False, has_bias=True, packed=True),
    dict(D_shape="h", has_z=True, has_bias=True, has_init=True, packed=True),
])
@pytest.mark.parametrize("softplus", [False, True])
def test_forward_matches_reference(shape, opts, softplus):
    inp = make_inputs(*shape, **opts)
    out, final = mamba_chunk_scan_combined(
        **inp, chunk_size=16, dt_softplus=softplus, return_final_states=True
    )
    out_ref, final_ref = ssd_scan_ref(**inp, dt_softplus=softplus, return_final_states=True)
    torch.testing.assert_close(out, out_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(final, final_ref, rtol=1e-4, atol=1e-4)


def test_return_types_and_chunk_size():
    inp = make_inputs(2, 50, 4, 8, 16, 2)
    out = mamba_chunk_scan_combined(**inp, chunk_size=8)
    assert isinstance(out, torch.Tensor) and out.shape == inp["x"].shape
    # The CPU scan is chunk-free, so chunk_size cannot change the result.
    torch.testing.assert_close(out, mamba_chunk_scan_combined(**inp, chunk_size=256), rtol=0, atol=0)


def test_dt_limit():
    inp = make_inputs(2, 40, 4, 8, 16, 2)
    kw = dict(dt_softplus=True, dt_limit=(0.3, 0.6))
    torch.testing.assert_close(
        mamba_chunk_scan_combined(**inp, chunk_size=16, **kw), ssd_scan_ref(**inp, **kw),
        rtol=1e-4, atol=1e-4,
    )


def test_initial_states_continue_a_sequence():
    inp = make_inputs(2, 60, 4, 8, 16, 2, has_z=False)
    full, final = mamba_chunk_scan_combined(**inp, chunk_size=16, return_final_states=True)

    def part(sl):
        return {k: v[:, sl] if k in ("x", "dt", "B", "C") else v for k, v in inp.items()}

    first, mid = mamba_chunk_scan_combined(**part(slice(0, 25)), chunk_size=16, return_final_states=True)
    second, last = mamba_chunk_scan_combined(
        **{**part(slice(25, None)), "initial_states": mid}, chunk_size=16, return_final_states=True
    )
    torch.testing.assert_close(torch.cat([first, second], 1), full, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(last, final, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_inputs(dtype):
    inp = make_inputs(2, 48, 4, 8, 16, 2, dtype=dtype)
    out = mamba_chunk_scan_combined(**inp, chunk_size=16, dt_softplus=True)
    assert out.dtype == dtype
    torch.testing.assert_close(out, ssd_scan_ref(**inp, dt_softplus=True), rtol=2e-2, atol=2e-2)


def _grads(fn, inp, softplus, loss_on, **kw):
    leaves = {k: v for k, v in inp.items() if v is not None and v.requires_grad}
    for v in leaves.values():
        v.grad = None
    out, final = fn(**inp, dt_softplus=softplus, return_final_states=True, **kw)
    loss = 0
    if "out" in loss_on:
        loss = loss + (out * torch.linspace(-1, 1, out.shape[1]).view(1, -1, 1, 1)).square().sum()
    if "final" in loss_on:
        loss = loss + (final * final.detach().sign()).sum()
    loss.backward()
    # Inputs the loss doesn't depend on (D, z when only final is used) get no grad.
    return {k: v.grad.clone() for k, v in leaves.items() if v.grad is not None}


@pytest.mark.parametrize("shape", SHAPES[1:])
@pytest.mark.parametrize("opts", [
    dict(D_shape="h", has_z=True, has_bias=True),
    dict(D_shape="hp", has_z=False, has_bias=True, has_init=True, packed=True),
])
@pytest.mark.parametrize("loss_on", [("out",), ("final",), ("out", "final")])
def test_backward_matches_reference(shape, opts, loss_on):
    inp = make_inputs(*shape, **opts, requires_grad=True)
    if inp["initial_states"] is not None:
        inp["initial_states"].requires_grad_()
    ours = _grads(mamba_chunk_scan_combined, inp, True, loss_on, chunk_size=16)
    ref = _grads(ssd_scan_ref, inp, True, loss_on)
    # A custom op returns zeros where autograd returns no grad at all (dC for a final-only loss).
    for k in ours.keys() | ref.keys():
        a = ours.get(k, torch.zeros_like(inp[k]))
        b = ref.get(k, torch.zeros_like(inp[k]))
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-3, msg=lambda m, k=k: f"{k}: {m}")


def test_gradcheck_double_checked_by_finite_differences():
    # The reference's autograd is the oracle above; check the oracle itself too.
    inp = make_inputs(1, 6, 2, 2, 3, 1, has_init=True)
    args = {k: v.double().requires_grad_() if v is not None and v.is_floating_point() else v for k, v in inp.items()}

    def f(x, dt, A, B, C, init):
        return ssd_scan_ref(x, dt, A, B, C, initial_states=init, dt_softplus=True, return_final_states=True)

    assert torch.autograd.gradcheck(
        f, (args["x"], args["dt"], args["A"], args["B"], args["C"], args["initial_states"])
    )


def test_matches_transformers_chunked_torch_path():
    # An independent oracle: transformers' chunked (SSD matmul) PyTorch implementation.
    modeling = pytest.importorskip("transformers.models.mamba2.modeling_mamba2")
    chunk_scan = getattr(modeling, "mamba2_chunk_scan", None)
    if chunk_scan is None:
        pytest.skip("this transformers has no mamba2_chunk_scan")
    chunk_scan = getattr(chunk_scan, "__wrapped__", chunk_scan)
    inp = make_inputs(2, 70, 4, 8, 16, 2, has_z=False, has_init=True)
    del inp["z"], inp["seq_idx"]
    kw = dict(dt_softplus=True, return_final_states=True, chunk_size=16)
    out, final = mamba_chunk_scan_combined(**inp, **kw)
    out_hf, final_hf = chunk_scan(inp["x"], inp["dt"], inp["A"], inp["B"], inp["C"], D=inp["D"],
                                  dt_bias=inp["dt_bias"], initial_states=inp["initial_states"], **kw)
    torch.testing.assert_close(out, out_hf, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(final, final_hf, rtol=1e-4, atol=1e-4)


def test_varlen_states_not_supported():
    inp = make_inputs(1, 8, 2, 2, 4, 1)
    with pytest.raises(NotImplementedError):
        mamba_chunk_scan_combined(**inp, chunk_size=4, return_varlen_states=True)


# ---- causal_conv1d with packed sequences ---------------------------------------


@pytest.mark.parametrize("activation", [None, "silu"])
@pytest.mark.parametrize("width", [2, 4])
def test_conv_seq_idx_matches_separate_sequences(activation, width):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 6, 30, generator=g)
    weight = torch.randn(6, width, generator=g)
    bias = torch.randn(6, generator=g)
    cuts = [(0, 30), (0, 11, 30)]
    seq_idx = torch.zeros(2, 30, dtype=torch.int32)
    seq_idx[1, 11:] = 1
    out = causal_conv1d_fn(x, weight, bias, seq_idx=seq_idx, activation=activation)
    for b, c in enumerate(cuts):
        for lo, hi in zip(c, c[1:]):
            ref = causal_conv1d_ref(x[b : b + 1, :, lo:hi], weight, bias, activation=activation)
            torch.testing.assert_close(out[b : b + 1, :, lo:hi], ref, rtol=1e-5, atol=1e-5)


# ---- gated RMSNorm and the fused mixer --------------------------------------


@pytest.mark.parametrize("group_size", [None, 4])
@pytest.mark.parametrize("norm_before_gate", [True, False])
def test_rmsnorm_fn(group_size, norm_before_gate):
    g = torch.Generator().manual_seed(0)
    x, z = torch.randn(3, 5, 8, generator=g), torch.randn(3, 5, 8, generator=g)
    w, b = torch.randn(8, generator=g), torch.randn(8, generator=g)
    out = rmsnorm_fn(x, w, b, z=z, eps=1e-5, group_size=group_size, norm_before_gate=norm_before_gate)
    xr = x if norm_before_gate else x * F.silu(z)
    gs = group_size or 8
    xg = xr.view(3, 5, 8 // gs, gs)
    ref = (xg / xg.square().mean(-1, keepdim=True).add(1e-5).sqrt()).view(3, 5, 8) * w + b
    if norm_before_gate:
        ref = ref * F.silu(z)
    torch.testing.assert_close(out, ref)


def _split_ref(zxbcdt, conv_w, conv_b, dt_bias, A, D, nheads, headdim, ngroups, dstate, norm_w, out_w):
    dim = nheads * headdim
    batch, seqlen, _ = zxbcdt.shape
    z, xBC, dt = torch.split(zxbcdt, [dim, dim + 2 * ngroups * dstate, nheads], dim=-1)
    xBC = causal_conv1d_ref(xBC.transpose(1, 2), conv_w, conv_b, activation="silu").transpose(1, 2)
    x, B, C = torch.split(xBC, [dim, ngroups * dstate, ngroups * dstate], dim=-1)
    y = ssd_scan_ref(
        x.reshape(batch, seqlen, nheads, headdim), dt, A,
        B.reshape(batch, seqlen, ngroups, dstate), C.reshape(batch, seqlen, ngroups, dstate),
        D=D, dt_bias=dt_bias, dt_softplus=True,
    ).reshape(batch, seqlen, dim)
    y = y * F.silu(z)  # norm_before_gate=False
    yg = y.view(batch, seqlen, ngroups, dim // ngroups)
    y = (yg / yg.square().mean(-1, keepdim=True).add(1e-6).sqrt()).view(batch, seqlen, dim) * norm_w
    return y @ out_w.T


def test_split_conv1d_scan_combined():
    g = torch.Generator().manual_seed(0)
    batch, seqlen, nheads, headdim, ngroups, dstate, width = 2, 33, 4, 8, 2, 16, 4
    dim = nheads * headdim
    conv_dim = dim + 2 * ngroups * dstate
    args = dict(
        zxbcdt=torch.randn(batch, seqlen, dim + conv_dim + nheads, generator=g),
        conv_w=torch.randn(conv_dim, width, generator=g) * 0.5,
        conv_b=torch.randn(conv_dim, generator=g) * 0.1,
        dt_bias=torch.rand(nheads, generator=g) * 0.1,
        A=-torch.rand(nheads, generator=g) - 0.5,
        D=torch.randn(nheads, generator=g),
        norm_w=torch.randn(dim, generator=g),
        out_w=torch.randn(24, dim, generator=g) * 0.1,
    )
    leaves = {k: v.requires_grad_() for k, v in args.items()}
    out = mamba_split_conv1d_scan_combined(
        args["zxbcdt"], args["conv_w"], args["conv_b"], args["dt_bias"], args["A"], args["D"], 16,
        rmsnorm_weight=args["norm_w"], outproj_weight=args["out_w"], headdim=headdim,
        ngroups=ngroups, norm_before_gate=False,
    )
    ref = _split_ref(args["zxbcdt"], args["conv_w"], args["conv_b"], args["dt_bias"], args["A"], args["D"],
                     nheads, headdim, ngroups, dstate, args["norm_w"], args["out_w"])
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

    grads = torch.autograd.grad(out.square().sum(), list(leaves.values()))
    grads_ref = torch.autograd.grad(ref.square().sum(), list(leaves.values()))
    for k, a, b in zip(leaves, grads, grads_ref):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-3, msg=lambda m, k=k: f"{k}: {m}")
