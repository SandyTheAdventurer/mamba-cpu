"""Slow, readable pure-PyTorch implementations used as the correctness oracle.

These follow mamba_ssm's reference semantics (real-valued A only).
"""

import torch
import torch.nn.functional as F


def selective_scan_ref(
    u,
    delta,
    A,
    B,
    C,
    D=None,
    z=None,
    delta_bias=None,
    delta_softplus=False,
    return_last_state=False,
):
    """
    u, delta, z: (batch, dim, seqlen)
    A: (dim, dstate)
    B, C: (batch, dstate, seqlen) or (batch, ngroups, dstate, seqlen)
    D, delta_bias: (dim,)
    Returns out: (batch, dim, seqlen) [, last_state: (batch, dim, dstate)]
    """
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, seqlen = u.shape
    A = A.float()
    B = B.float()
    C = C.float()
    if B.dim() == 3:
        B = B.unsqueeze(1)
    if C.dim() == 3:
        C = C.unsqueeze(1)
    # Channels are split into contiguous groups sharing the same B/C.
    B = B.repeat_interleave(dim // B.shape[1], dim=1)  # (b, d, n, l)
    C = C.repeat_interleave(dim // C.shape[1], dim=1)

    delta_A = torch.exp(delta.unsqueeze(-1) * A[:, None, :])  # (b, d, l, n)
    delta_B_u = (delta * u).unsqueeze(-1) * B.transpose(-1, -2)  # (b, d, l, n)

    x = u.new_zeros(batch, dim, A.shape[1])
    ys = []
    for i in range(seqlen):
        x = delta_A[:, :, i] * x + delta_B_u[:, :, i]
        ys.append((x * C[:, :, :, i]).sum(-1))
    y = torch.stack(ys, dim=2) if ys else u.new_zeros(batch, dim, 0)

    out = y if D is None else y + u * D.float()[:, None]
    if z is not None:
        out = out * F.silu(z.float())
    out = out.to(dtype_in)
    return (out, x) if return_last_state else out


def causal_conv1d_ref(x, weight, bias=None, activation=None):
    """x: (batch, dim, seqlen), weight: (dim, width). Explicit loop over taps."""
    width = weight.shape[1]
    seqlen = x.shape[-1]
    xp = F.pad(x, (width - 1, 0))
    out = sum(xp[..., k : k + seqlen] * weight[:, k, None] for k in range(width))
    if bias is not None:
        out = out + bias[:, None]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    return out


def ssd_scan_ref(
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    initial_states=None,
    seq_idx=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
    return_final_states=False,
):
    """Mamba-2 (SSD) scan as a plain recurrence over time.

    x, z: (batch, seqlen, nheads, headdim)
    dt: (batch, seqlen, nheads)
    A: (nheads,)
    B, C: (batch, seqlen, ngroups, dstate)
    D: (nheads, headdim) or (nheads,)
    dt_bias: (nheads,)
    initial_states: (batch, nheads, headdim, dstate)
    seq_idx: (batch, seqlen); the state resets to zero where it changes
    Returns out: (batch, seqlen, nheads, headdim) [, final_states: (batch, nheads, headdim, dstate)]
    """
    dtype_in = x.dtype
    batch, seqlen, nheads, headdim = x.shape
    ft = torch.float64 if dtype_in == torch.float64 else torch.float32  # float64 for gradcheck
    x = x.to(ft)
    dt = dt.to(ft)
    if dt_bias is not None:
        dt = dt + dt_bias.to(ft)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = dt.clamp(min=dt_limit[0], max=dt_limit[1])
    rep = nheads // B.shape[2]
    B = B.to(ft).repeat_interleave(rep, dim=2)  # (b, l, h, n)
    C = C.to(ft).repeat_interleave(rep, dim=2)
    dA = torch.exp(dt * A.to(ft))  # (b, l, h)

    if initial_states is None:
        h = x.new_zeros(batch, nheads, headdim, B.shape[-1])
    else:
        h = initial_states.to(ft)
    ys = []
    for t in range(seqlen):
        a = dA[:, t]
        if seq_idx is not None and t > 0:
            a = a * (seq_idx[:, t] == seq_idx[:, t - 1]).unsqueeze(-1).to(ft)
        h = a[..., None, None] * h + (dt[:, t, :, None] * x[:, t]).unsqueeze(-1) * B[:, t].unsqueeze(2)
        ys.append(torch.einsum("bhpn,bhn->bhp", h, C[:, t]))
    out = torch.stack(ys, dim=1) if ys else x.new_zeros(x.shape)
    if D is not None:
        D = D.to(ft)
        out = out + x * (D.unsqueeze(-1) if D.dim() == 1 else D)
    if z is not None:
        out = out * F.silu(z.to(ft))
    out = out.to(dtype_in)
    return (out, h) if return_final_states else out
