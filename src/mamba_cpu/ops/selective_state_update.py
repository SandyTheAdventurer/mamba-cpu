import torch
import torch.nn.functional as F

from mamba_cpu import _C
from mamba_cpu.ops._native import native_ok, ptr, strides


def selective_state_update(
    state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False, state_batch_indices=None
):
    """Single decode step of the selective scan. Updates state in place.

    Mamba-1 shapes:
        state: (batch, dim, dstate)
        x, dt, z: (batch, dim)
        A: (dim, dstate)
        B, C: (batch, dstate)
        D, dt_bias: (dim,)
    Mamba-2 (multi-head) shapes:
        state: (batch, nheads, headdim, dstate)
        x, dt, z: (batch, nheads, headdim)
        A: (nheads, headdim, dstate)
        B, C: (batch, ngroups, dstate)
        D, dt_bias: (nheads, headdim)
    Returns out shaped like x.
    """
    if state_batch_indices is not None:
        raise NotImplementedError("state_batch_indices is not supported yet")
    has_heads = state.dim() > 3
    if (
        native_ok(state, x, dt, A, B, C, D, z, dt_bias)
        and state.dtype == torch.float32
        and state.is_contiguous()
    ):
        return _native(state, x, dt, A, B, C, D, z, dt_bias, dt_softplus, has_heads)
    if not has_heads:
        state = state.unsqueeze(1)
        x = x.unsqueeze(1)
        dt = dt.unsqueeze(1)
        A = A.unsqueeze(0)
        B = B.unsqueeze(1)
        C = C.unsqueeze(1)
        D = None if D is None else D.unsqueeze(0)
        z = None if z is None else z.unsqueeze(1)
        dt_bias = None if dt_bias is None else dt_bias.unsqueeze(0)
    out = _torch(state, x, dt, A, B, C, D, z, dt_bias, dt_softplus)
    return out if has_heads else out.squeeze(1)


def _f32(t):
    return None if t is None else t.float()


def _unit_last(t):
    # The kernel reads B and C rows directly, so dstate must be the unit stride.
    return t if t.shape[-1] == 1 or t.stride(-1) == 1 else t.contiguous()


def _native(state, x, dt, A, B, C, D, z, dt_bias, dt_softplus, has_heads):
    # Strides are computed from shapes rather than with unsqueeze/expand: at one
    # token per call, those tensor ops cost more than the kernel.
    out_dtype = x.dtype
    x, dt, A, D, z, dt_bias = map(_f32, (x, dt, A, D, z, dt_bias))
    B, C = _unit_last(B.float()), _unit_last(C.float())
    if has_heads:
        batch, nheads, headdim, dstate = state.shape
        ngroups = B.shape[1]
        if nheads % ngroups:
            raise ValueError(f"nheads ({nheads}) must be divisible by ngroups ({ngroups})")
        row, head = (batch, nheads, headdim), (nheads, headdim)
        x_s, dt_s, z_s = strides(x, row), strides(dt, row), strides(z, row)
        A_s = strides(A, (nheads, headdim, dstate))
        B_s = strides(B, (batch, ngroups, dstate))[:2]
        C_s = strides(C, (batch, ngroups, dstate))[:2]
        D_s, dt_bias_s = strides(D, head), strides(dt_bias, head)
    else:  # Mamba-1: one head spanning all channels
        batch, headdim, dstate = state.shape
        nheads = ngroups = 1

        def with_head(s):  # (batch, dim) strides -> (batch, 1, dim)
            return [s[0], 0, s[1]]

        row = (batch, headdim)
        x_s, dt_s, z_s = (with_head(strides(t, row)) for t in (x, dt, z))
        A_s = [0, *strides(A, (headdim, dstate))]
        B_s = [strides(B, (batch, dstate))[0], 0]
        C_s = [strides(C, (batch, dstate))[0], 0]
        D_s, dt_bias_s = [0, *strides(D, (headdim,))], [0, *strides(dt_bias, (headdim,))]
    out = torch.empty(state.shape[:-1], dtype=torch.float32)
    _C.selective_state_update_f32(
        [ptr(state), ptr(x), ptr(dt), ptr(A), ptr(B), ptr(C), ptr(D), ptr(z), ptr(dt_bias), ptr(out)],
        [batch, nheads, headdim, dstate, ngroups,
         *x_s, *dt_s, *z_s, *A_s, *B_s, *C_s, *D_s, *dt_bias_s],
        bool(dt_softplus),
        torch.get_num_threads(),
    )
    return out if out_dtype == torch.float32 else out.to(out_dtype)


def _torch(state, x, dt, A, B, C, D, z, dt_bias, dt_softplus):
    nheads = state.shape[1]

    dt = dt.float()
    if dt_bias is not None:
        dt = dt + dt_bias.float()
    if dt_softplus:
        dt = F.softplus(dt)
    dA = torch.exp(dt.unsqueeze(-1) * A.float())  # (b, h, p, n)
    B = B.float().repeat_interleave(nheads // B.shape[1], dim=1)  # (b, h, n)
    C = C.float().repeat_interleave(nheads // C.shape[1], dim=1)
    dBx = (dt * x.float()).unsqueeze(-1) * B.unsqueeze(2)  # (b, h, p, n)

    new_state = state.float() * dA + dBx
    state.copy_(new_state)
    out = (new_state * C.unsqueeze(2)).sum(-1)
    if D is not None:
        out = out + x.float() * D.float()
    if z is not None:
        out = out * F.silu(z.float())
    return out.to(x.dtype)
