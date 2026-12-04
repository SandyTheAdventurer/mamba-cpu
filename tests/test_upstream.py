"""Parity with the real mamba_ssm / causal_conv1d CUDA kernels.

Skipped unless those packages and a GPU are available, so this doesn't run in CI.
"""

import inspect

import pytest
import torch

mamba_ssm_ops = pytest.importorskip("mamba_ssm.ops.selective_scan_interface")
upstream_conv = pytest.importorskip("causal_conv1d")
upstream_update = pytest.importorskip("mamba_ssm.ops.triton.selective_state_update")
upstream_ssd = pytest.importorskip("mamba_ssm.ops.triton.ssd_combined")
upstream_norm = pytest.importorskip("mamba_ssm.ops.triton.layernorm_gated")

import mamba_cpu

pytestmark = pytest.mark.usefixtures("cpu_isa")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("ours,theirs", [
    (mamba_cpu.selective_scan_fn, mamba_ssm_ops.selective_scan_fn),
    (mamba_cpu.selective_state_update, upstream_update.selective_state_update),
    (mamba_cpu.causal_conv1d_fn, upstream_conv.causal_conv1d_fn),
    (mamba_cpu.causal_conv1d_update, upstream_conv.causal_conv1d_update),
    (mamba_cpu.mamba_chunk_scan_combined, upstream_ssd.mamba_chunk_scan_combined),
    (mamba_cpu.mamba_split_conv1d_scan_combined, upstream_ssd.mamba_split_conv1d_scan_combined),
    (mamba_cpu.rmsnorm_fn, upstream_norm.rmsnorm_fn),
])
def test_signatures_match(ours, theirs):
    assert inspect.signature(ours) == inspect.signature(theirs)


def to_cuda(inp):
    return {
        k: None if v is None else v.detach().cuda().requires_grad_(v.requires_grad)
        for k, v in inp.items()
    }


def scan_inputs(batch, dim, seqlen, dstate, ngroups, dtype, full=True):
    g = torch.Generator().manual_seed(0)

    def rand(*shape, dt=dtype):
        return torch.randn(*shape, generator=g).to(dt).requires_grad_()

    bc = (batch, dstate, seqlen) if ngroups is None else (batch, ngroups, dstate, seqlen)
    return dict(
        u=rand(batch, dim, seqlen),
        delta=(torch.rand(batch, dim, seqlen, generator=g) * 0.5).to(dtype).requires_grad_(),
        A=(-torch.rand(dim, dstate, generator=g) * 16 - 0.5).requires_grad_(),
        B=rand(*bc),
        C=rand(*bc),
        D=rand(dim, dt=torch.float32) if full else None,
        z=rand(batch, dim, seqlen) if full else None,
        delta_bias=(torch.rand(dim, generator=g) * 0.1).requires_grad_() if full else None,
    )


@cuda
@pytest.mark.parametrize("batch,dim,seqlen,dstate", [(1, 16, 1, 4), (2, 64, 257, 16), (1, 32, 2100, 16)])
@pytest.mark.parametrize("ngroups", [None, 1, 2])
@pytest.mark.parametrize("full,softplus", [(True, True), (False, False)])
def test_selective_scan_fwd_bwd(batch, dim, seqlen, dstate, ngroups, full, softplus):
    inp = scan_inputs(batch, dim, seqlen, dstate, ngroups, torch.float32, full)
    gpu = to_cuda(inp)
    out, last = mamba_cpu.selective_scan_fn(**inp, delta_softplus=softplus, return_last_state=True)
    out_c, last_c = mamba_ssm_ops.selective_scan_fn(**gpu, delta_softplus=softplus, return_last_state=True)
    torch.testing.assert_close(out, out_c.cpu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(last, last_c.cpu(), rtol=1e-3, atol=1e-3)

    w = torch.randn_like(out)
    (out * w).sum().backward()
    (out_c * w.cuda()).sum().backward()
    for k, v in inp.items():
        if v is not None:
            scale = max(gpu[k].grad.abs().max().item(), 1.0)
            torch.testing.assert_close(v.grad / scale, gpu[k].grad.cpu() / scale, rtol=1e-3, atol=1e-3, msg=lambda m: f"{k}: {m}")


@cuda
def test_selective_scan_bf16():
    inp = scan_inputs(2, 64, 128, 16, None, torch.bfloat16)
    out = mamba_cpu.selective_scan_fn(**inp, delta_softplus=True)
    out_c = mamba_ssm_ops.selective_scan_fn(**to_cuda(inp), delta_softplus=True)
    assert out.dtype == out_c.dtype
    torch.testing.assert_close(out, out_c.cpu(), rtol=3e-2, atol=3e-2)


@cuda
@pytest.mark.parametrize("multihead", [False, True])
def test_selective_state_update(multihead):
    torch.manual_seed(0)
    b, n = 2, 16
    lead = (4, 8) if multihead else (32,)
    state = torch.randn(b, *lead, n)
    x, dt, z = torch.randn(b, *lead), torch.rand(b, *lead), torch.randn(b, *lead)
    A = -torch.rand(*lead, n) - 0.5
    B = torch.randn(b, 2, n) if multihead else torch.randn(b, n)
    C = torch.randn_like(B)
    D, dt_bias = torch.randn(*lead), torch.rand(*lead)
    args = (x, dt, A, B, C, D, z, dt_bias, True)
    state_c = state.cuda()
    out_c = upstream_update.selective_state_update(state_c, *[t.cuda() if torch.is_tensor(t) else t for t in args])
    out = mamba_cpu.selective_state_update(state, *args)
    torch.testing.assert_close(out, out_c.cpu(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(state, state_c.cpu(), rtol=1e-4, atol=1e-4)


@cuda
@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("activation", [None, "silu"])
def test_causal_conv1d(width, activation):
    torch.manual_seed(0)
    x, w, bias = torch.randn(2, 64, 100), torch.randn(64, width), torch.randn(64)
    out = mamba_cpu.causal_conv1d_fn(x, w, bias, activation=activation)
    out_c = upstream_conv.causal_conv1d_fn(x.cuda(), w.cuda(), bias.cuda(), activation=activation)
    torch.testing.assert_close(out, out_c.cpu(), rtol=1e-4, atol=1e-4)


@cuda
@pytest.mark.parametrize("state_len", [3, 4, 7])
@pytest.mark.parametrize("seqlen", [None, 1, 3])
def test_causal_conv1d_update(state_len, seqlen):
    torch.manual_seed(0)
    x = torch.randn(2, 64) if seqlen is None else torch.randn(2, 64, seqlen)
    w, bias = torch.randn(64, 4), torch.randn(64)
    state = torch.randn(2, 64, state_len)
    state_c = state.cuda()
    out_c = upstream_conv.causal_conv1d_update(x.cuda(), state_c, w.cuda(), bias.cuda(), "silu")
    out = mamba_cpu.causal_conv1d_update(x, state, w, bias, "silu")
    torch.testing.assert_close(out, out_c.cpu(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(state, state_c.cpu())


def ssd_inputs(batch, seqlen, nheads, headdim, dstate, ngroups, *, D_2d=False, packed=False, init=False):
    g = torch.Generator().manual_seed(0)

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).requires_grad_()

    seq_idx = None
    if packed:
        seq_idx = torch.zeros(batch, seqlen, dtype=torch.int32)
        seq_idx[:, seqlen // 3 :] = 1
        seq_idx[-1, 2 * seqlen // 3 :] = 2
    return dict(
        x=rand(batch, seqlen, nheads, headdim),
        dt=rand(batch, seqlen, nheads, scale=0.5),
        A=(-torch.rand(nheads, generator=g) * 4 - 0.5).requires_grad_(),
        B=rand(batch, seqlen, ngroups, dstate),
        C=rand(batch, seqlen, ngroups, dstate),
        D=rand(nheads, headdim) if D_2d else rand(nheads),
        z=rand(batch, seqlen, nheads, headdim),
        dt_bias=(torch.rand(nheads, generator=g) * 0.1).requires_grad_(),
        initial_states=rand(batch, nheads, headdim, dstate) if init else None,
        seq_idx=seq_idx,
    )


def assert_scaled_close(cpu, gpu, tol):
    scale = max(gpu.abs().max().item(), 1.0)
    torch.testing.assert_close(cpu / scale, gpu.cpu() / scale, rtol=tol, atol=tol)


def assert_grads_close(cpu, gpu, tol):
    for k, v in cpu.items():
        if torch.is_tensor(v) and v.requires_grad:
            scale = max(gpu[k].grad.abs().max().item(), 1.0)
            torch.testing.assert_close(v.grad / scale, gpu[k].grad.cpu() / scale, rtol=tol, atol=tol,
                                       msg=lambda m, k=k: f"{k}: {m}")


@cuda
@pytest.mark.parametrize("shape", [(1, 1, 2, 4, 8, 1), (2, 300, 8, 32, 64, 2), (1, 1100, 4, 64, 128, 1)])
@pytest.mark.parametrize("opts", [
    dict(),
    dict(D_2d=True, init=True),
    dict(packed=True),
])
def test_mamba_chunk_scan_combined_fwd_bwd(shape, opts):
    inp = ssd_inputs(*shape, **opts)
    gpu = to_cuda(inp)
    kw = dict(chunk_size=64, dt_softplus=True, dt_limit=(0.0, 2.0), return_final_states=True)
    out, final = mamba_cpu.mamba_chunk_scan_combined(**inp, **kw)
    out_c, final_c = upstream_ssd.mamba_chunk_scan_combined(**gpu, **kw)
    # mamba_ssm's Triton kernels use TF32 matmuls (~1e-3 relative error against a
    # float64 reference; this CPU scan is ~1e-5), so compare relative to the scale.
    assert_scaled_close(out, out_c, 1e-2)
    assert_scaled_close(final, final_c, 1e-2)

    w, wf = torch.randn_like(out), torch.randn_like(final)
    ((out * w).sum() + (final * wf).sum()).backward()
    ((out_c * w.cuda()).sum() + (final_c * wf.cuda()).sum()).backward()
    assert_grads_close(inp, gpu, 1e-2)


@cuda
@pytest.mark.parametrize("packed", [False, True])
def test_mamba_split_conv1d_scan_combined(packed):
    g = torch.Generator().manual_seed(0)
    batch, seqlen, nheads, headdim, ngroups, dstate, width = 2, 200, 8, 16, 2, 32, 4
    dim = nheads * headdim
    conv_dim = dim + 2 * ngroups * dstate
    seq_idx = None
    if packed:
        seq_idx = torch.zeros(batch, seqlen, dtype=torch.int32)
        seq_idx[:, 77:] = 1
    args = dict(
        zxbcdt=torch.randn(batch, seqlen, dim + conv_dim + nheads, generator=g),
        conv1d_weight=torch.randn(conv_dim, width, generator=g) * 0.5,
        conv1d_bias=torch.randn(conv_dim, generator=g) * 0.1,
        dt_bias=torch.rand(nheads, generator=g) * 0.1,
        A=-torch.rand(nheads, generator=g) - 0.5,
        D=torch.randn(nheads, generator=g),
        rmsnorm_weight=torch.randn(dim, generator=g),
        outproj_weight=torch.randn(48, dim, generator=g) * 0.1,
    )
    args = {k: v.requires_grad_() for k, v in args.items()}
    gpu = to_cuda(args)
    kw = dict(chunk_size=64, seq_idx=seq_idx, headdim=headdim, ngroups=ngroups, norm_before_gate=False)
    out = mamba_cpu.mamba_split_conv1d_scan_combined(**args, **kw)
    out_c = upstream_ssd.mamba_split_conv1d_scan_combined(
        **gpu, **{**kw, "seq_idx": None if seq_idx is None else seq_idx.cuda()}
    )
    assert_scaled_close(out, out_c, 1e-2)
    w = torch.randn_like(out)
    (out * w).sum().backward()
    (out_c * w.cuda()).sum().backward()
    assert_grads_close(args, gpu, 1e-2)


@cuda
@pytest.mark.parametrize("group_size", [None, 16])
@pytest.mark.parametrize("norm_before_gate", [True, False])
def test_rmsnorm_fn(group_size, norm_before_gate):
    torch.manual_seed(0)
    x, z, w = torch.randn(4, 50, 64), torch.randn(4, 50, 64), torch.randn(64)
    kw = dict(eps=1e-6, group_size=group_size, norm_before_gate=norm_before_gate)
    out = mamba_cpu.rmsnorm_fn(x, w, None, z=z, **kw)
    out_c = upstream_norm.rmsnorm_fn(x.cuda(), w.cuda(), None, z=z.cuda(), **kw)
    torch.testing.assert_close(out, out_c.cpu(), rtol=1e-4, atol=1e-4)


@cuda
def test_causal_conv1d_seq_idx():
    torch.manual_seed(0)
    # Upstream takes seq_idx only for channel-last x.
    x = torch.randn(2, 100, 64).transpose(1, 2)
    w, bias = torch.randn(64, 4), torch.randn(64)
    seq_idx = torch.zeros(2, 100, dtype=torch.int32)
    seq_idx[0, 30:] = 1
    seq_idx[1, 60:] = 1
    out = mamba_cpu.causal_conv1d_fn(x, w, bias, seq_idx=seq_idx, activation="silu")
    out_c = upstream_conv.causal_conv1d_fn(x.cuda(), w.cuda(), bias.cuda(), seq_idx=seq_idx.cuda(), activation="silu")
    torch.testing.assert_close(out, out_c.cpu(), rtol=1e-4, atol=1e-4)
