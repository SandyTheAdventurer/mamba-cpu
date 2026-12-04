"""Mamba-2 (SSD) scan, matching mamba_ssm.ops.triton.ssd_combined.

On GPU, mamba_ssm splits the sequence into chunks and turns the scan into
matmuls. On CPU, a plain recurrence is the cheapest form: it does the least
work, its (headdim, dstate) state stays in cache, and every headdim row runs in
parallel. chunk_size is accepted for compatibility but does not change the result.

The native op runs only the recurrence. dt's bias/softplus/clamp, the D skip and
the z gate are elementwise on tensors dstate times smaller than the scan's work,
so they stay in PyTorch, which also gives them autograd for free.
"""

from typing import Optional

import torch
import torch.nn.functional as F

from mamba_cpu import _C
from mamba_cpu.ops._native import ptr
from mamba_cpu.ops.causal_conv1d import causal_conv1d_fn
from mamba_cpu.ops.layernorm_gated import rmsnorm_fn


def _check(*tensors, name):
    for t in tensors:
        if t is not None and not t.is_contiguous():
            raise ValueError(f"mamba_cpu::{name} expects contiguous tensors")


def _dims(x, B):
    batch, seqlen, nheads, headdim = x.shape
    return [batch, seqlen, nheads, headdim, B.shape[-1], B.shape[2]]


@torch.library.custom_op("mamba_cpu::chunk_scan_fwd", mutates_args=(), device_types="cpu")
def _chunk_scan_fwd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    initial_states: Optional[torch.Tensor],
    seq_idx: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    _check(x, dt, A, B, C, initial_states, seq_idx, name="chunk_scan_fwd")
    dims = _dims(x, B)
    out = torch.empty_like(x)
    final_states = x.new_empty(dims[0], dims[2], dims[3], dims[4])
    _C.chunk_scan_fwd_f32(
        [ptr(x), ptr(dt), ptr(A), ptr(B), ptr(C), ptr(initial_states), ptr(seq_idx),
         ptr(out), ptr(final_states)],
        dims,
        torch.get_num_threads(),
    )
    return out, final_states


@_chunk_scan_fwd.register_fake
def _(x, dt, A, B, C, initial_states, seq_idx):
    batch, _, nheads, headdim = x.shape
    return torch.empty_like(x), x.new_empty(batch, nheads, headdim, B.shape[-1])


@torch.library.custom_op("mamba_cpu::chunk_scan_bwd", mutates_args=(), device_types="cpu")
def _chunk_scan_bwd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    initial_states: Optional[torch.Tensor],
    seq_idx: Optional[torch.Tensor],
    dout: torch.Tensor,
    dfinal_states: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (dx, ddt, dA, dB, dC, dinitial_states); dinitial_states is empty
    when initial_states is None."""
    _check(x, dt, A, B, C, initial_states, seq_idx, dout, dfinal_states, name="chunk_scan_bwd")
    dims = _dims(x, B)
    dx = torch.empty_like(x)
    ddt = torch.empty_like(dt)
    dA_part = x.new_empty(dims[0], dims[2])
    dB = torch.zeros_like(B)
    dC = torch.zeros_like(C)
    dinit = torch.empty_like(initial_states) if initial_states is not None else x.new_empty(0)
    _C.chunk_scan_bwd_f32(
        [ptr(x), ptr(dt), ptr(A), ptr(B), ptr(C), ptr(initial_states), ptr(seq_idx),
         ptr(dout), ptr(dfinal_states),
         ptr(dx), ptr(ddt), ptr(dA_part), ptr(dB), ptr(dC),
         ptr(dinit) if initial_states is not None else 0],
        dims,
        torch.get_num_threads(),
    )
    return dx, ddt, dA_part.sum(0), dB, dC, dinit


@_chunk_scan_bwd.register_fake
def _(x, dt, A, B, C, initial_states, seq_idx, dout, dfinal_states):
    return (
        torch.empty_like(x), torch.empty_like(dt), torch.empty_like(A),
        torch.empty_like(B), torch.empty_like(C),
        torch.empty_like(initial_states) if initial_states is not None else x.new_empty(0),
    )


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, grad_out, grad_final):
    x, dt, A, B, C, initial_states, seq_idx = ctx.saved_tensors
    dout = torch.zeros_like(x) if grad_out is None else grad_out.float().contiguous()
    dfinal = None if grad_final is None else grad_final.float().contiguous()
    dx, ddt, dA, dB, dC, dinit = torch.ops.mamba_cpu.chunk_scan_bwd(
        x, dt, A, B, C, initial_states, seq_idx, dout, dfinal
    )
    return dx, ddt, dA, dB, dC, dinit if initial_states is not None else None, None


torch.library.register_autograd("mamba_cpu::chunk_scan_fwd", _backward, setup_context=_setup_context)


def _f32(t):
    return None if t is None else t.float().contiguous()


def mamba_chunk_scan_combined(
    x,
    dt,
    A,
    B,
    C,
    chunk_size,
    D=None,
    z=None,
    dt_bias=None,
    initial_states=None,
    seq_idx=None,
    cu_seqlens=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
    return_final_states=False,
    return_varlen_states=False,
):
    """Drop-in for mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined on CPU.

    x, z: (batch, seqlen, nheads, headdim)
    dt: (batch, seqlen, nheads)
    A: (nheads,)
    B, C: (batch, seqlen, ngroups, dstate)
    D: (nheads, headdim) or (nheads,)
    dt_bias: (nheads,)
    initial_states: (batch, nheads, headdim, dstate)
    seq_idx: (batch, seqlen) ids of packed sequences; the state resets where it changes
    Returns out: (batch, seqlen, nheads, headdim) in x's dtype
        [, final_states: (batch, nheads, headdim, dstate) float32]
    """
    if x.device.type != "cpu":
        raise ValueError(f"mamba_cpu runs on CPU tensors, got device {x.device}")
    if return_varlen_states:
        raise NotImplementedError("return_varlen_states is not supported yet")
    nheads, ngroups = x.shape[2], B.shape[2]
    if nheads % ngroups != 0:
        raise ValueError(f"nheads ({nheads}) must be divisible by ngroups ({ngroups})")
    if B.shape != C.shape:
        raise ValueError(f"B and C must have the same shape, got {tuple(B.shape)} and {tuple(C.shape)}")

    # Same dt pipeline as mamba_ssm's _chunk_cumsum_fwd, which always clamps.
    dt = dt.float()
    if dt_bias is not None:
        dt = dt + dt_bias.float()
    if dt_softplus:
        dt = F.softplus(dt)
    dt = dt.clamp(min=dt_limit[0], max=dt_limit[1])

    xf = x.float()
    out, final_states = torch.ops.mamba_cpu.chunk_scan_fwd(
        xf.contiguous(), dt.contiguous(), _f32(A), _f32(B), _f32(C), _f32(initial_states),
        None if seq_idx is None else seq_idx.long().contiguous(),
    )
    if D is not None:
        D = D.float()
        out = out + xf * (D.unsqueeze(-1) if D.dim() == 1 else D)
    if z is not None:
        out = out * F.silu(z.float())
    out = out.to(x.dtype)
    return (out, final_states) if return_final_states else out


def mamba_split_conv1d_scan_combined(
    zxbcdt,
    conv1d_weight,
    conv1d_bias,
    dt_bias,
    A,
    D,
    chunk_size,
    initial_states=None,
    seq_idx=None,
    dt_limit=(0.0, float("inf")),
    return_final_states=False,
    activation="silu",
    rmsnorm_weight=None,
    rmsnorm_eps=1e-6,
    outproj_weight=None,
    outproj_bias=None,
    headdim=None,
    ngroups=1,
    norm_before_gate=True,
):
    """Drop-in for mamba_ssm.ops.triton.ssd_combined.mamba_split_conv1d_scan_combined on CPU.

    The whole Mamba-2 mixer after in_proj: split, causal conv, SSD scan, gated
    RMSNorm and out_proj.

    zxbcdt: (batch, seqlen, 2 * dim + 2 * ngroups * dstate + nheads), dim = nheads * headdim
    conv1d_weight: (dim + 2 * ngroups * dstate, width)
    conv1d_bias: (dim + 2 * ngroups * dstate,)
    dt_bias, A: (nheads,)
    D: (nheads, headdim) or (nheads,); headdim must be given if D is 1D
    rmsnorm_weight: (dim,)
    outproj_weight: (out_dim, dim), outproj_bias: (out_dim,)
    Returns out: (batch, seqlen, out_dim or dim) [, final_states]
    """
    if D.dim() == 1:
        if headdim is None:
            raise ValueError("headdim must be given when D is 1D")
        (nheads,) = D.shape
    else:
        nheads, headdim = D.shape
    if nheads % ngroups != 0:
        raise ValueError(f"nheads ({nheads}) must be divisible by ngroups ({ngroups})")
    batch, seqlen, width = zxbcdt.shape
    dim = nheads * headdim
    dstate = (width - 2 * dim - nheads) // ngroups // 2
    if width != 2 * dim + 2 * ngroups * dstate + nheads:
        raise ValueError(f"zxbcdt's last dim ({width}) does not match nheads, headdim and ngroups")

    z, xBC, dt = torch.split(zxbcdt, [dim, dim + 2 * ngroups * dstate, nheads], dim=-1)
    xBC = causal_conv1d_fn(
        xBC.transpose(1, 2), conv1d_weight, conv1d_bias, seq_idx=seq_idx, activation=activation
    ).transpose(1, 2)
    x, B, C = torch.split(xBC, [dim, ngroups * dstate, ngroups * dstate], dim=-1)
    result = mamba_chunk_scan_combined(
        x.reshape(batch, seqlen, nheads, headdim),
        dt,
        A,
        B.reshape(batch, seqlen, ngroups, dstate),
        C.reshape(batch, seqlen, ngroups, dstate),
        chunk_size,
        D=D,
        z=None if rmsnorm_weight is not None else z.reshape(batch, seqlen, nheads, headdim),
        dt_bias=dt_bias,
        initial_states=initial_states,
        seq_idx=seq_idx,
        dt_softplus=True,
        dt_limit=dt_limit,
        return_final_states=return_final_states,
    )
    out, final_states = result if return_final_states else (result, None)
    out = out.reshape(batch, seqlen, dim)
    if rmsnorm_weight is not None:
        out = rmsnorm_fn(
            out, rmsnorm_weight, None, z=z, eps=rmsnorm_eps,
            group_size=dim // ngroups, norm_before_gate=norm_before_gate,
        )
    if outproj_weight is not None:
        out = F.linear(out, outproj_weight, outproj_bias)
    return (out, final_states) if return_final_states else out
