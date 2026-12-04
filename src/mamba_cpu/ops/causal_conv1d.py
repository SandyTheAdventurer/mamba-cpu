import torch
import torch.nn.functional as F

from mamba_cpu import _C
from mamba_cpu.ops._native import native_ok, ptr

# A full-sequence depthwise causal conv is already well optimized by torch's CPU
# conv1d, so causal_conv1d_fn wraps it. The decode update is a handful of
# multiply-adds per channel, where F.conv1d's overhead dominates, so it is native.


def _activate(x, activation):
    if activation is None:
        return x
    if activation in ("silu", "swish"):
        return F.silu(x)
    raise ValueError(f"activation must be None, 'silu' or 'swish', got {activation!r}")


def causal_conv1d_fn(
    x,
    weight,
    bias=None,
    seq_idx=None,
    initial_states=None,
    return_final_states=False,
    final_states_out=None,
    activation=None,
):
    """
    x: (batch, dim, seqlen)
    weight: (dim, width)
    bias: (dim,)
    seq_idx: optional (batch, seqlen) ids of packed sequences; taps never cross
        from one sequence into the next
    initial_states: (batch, dim, width - 1)
    final_states_out: optional (batch, dim, width - 1) buffer for the final states
    Returns out: (batch, dim, seqlen) in x's dtype [, final_states: (batch, dim, width - 1)]
    """
    if seq_idx is not None and initial_states is not None:
        raise NotImplementedError("initial_states is not supported together with seq_idx")
    width = weight.shape[1]
    if initial_states is None:
        x_full = F.pad(x, (width - 1, 0))
    else:
        x_full = torch.cat([initial_states.to(x.dtype), x], dim=-1)
    if seq_idx is None:
        out = F.conv1d(
            x_full.to(weight.dtype),
            weight.unsqueeze(1),
            None if bias is None else bias.to(weight.dtype),
            groups=x.shape[1],
        )
    else:
        out = _packed_conv(x_full.to(weight.dtype), weight, bias, seq_idx)
    out = _activate(out, activation).to(x.dtype)
    if not return_final_states:
        return out
    final_states = x_full[..., x_full.shape[-1] - (width - 1) :]
    if final_states_out is not None:
        final_states = final_states_out.copy_(final_states)
    return out, final_states


def _packed_conv(x_full, weight, bias, seq_idx):
    # Depthwise conv over sliding windows, dropping taps from an earlier sequence.
    width = weight.shape[1]
    windows = x_full.unfold(-1, width, 1)  # (batch, dim, seqlen, width): x[t - width + 1 + k]
    seq = F.pad(seq_idx, (width - 1, 0), value=-1).unfold(-1, width, 1)  # (batch, seqlen, width)
    same = (seq == seq_idx.unsqueeze(-1)).to(x_full.dtype)
    out = torch.einsum("bdlk,blk,dk->bdl", windows, same, weight)
    return out if bias is None else out + bias.to(out.dtype).unsqueeze(-1)


def causal_conv1d_update(
    x, conv_state, weight, bias=None, activation=None, cache_seqlens=None, conv_state_indices=None
):
    """Decode step(s). Updates conv_state in place.

    x: (batch, dim) or (batch, dim, seqlen)
    conv_state: (batch, dim, state_len), state_len >= width - 1
    weight: (dim, width)
    Returns out shaped like x.
    """
    if cache_seqlens is not None or conv_state_indices is not None:
        raise NotImplementedError("cache_seqlens and conv_state_indices are not supported yet")
    single_step = x.dim() == 2
    x_seq = x.unsqueeze(-1) if single_step else x
    width = weight.shape[1]
    state_len = conv_state.shape[-1]
    if state_len < width - 1:
        raise ValueError(f"conv_state length ({state_len}) must be at least width - 1 ({width - 1})")
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"activation must be None, 'silu' or 'swish', got {activation!r}")
    if (
        native_ok(x_seq, conv_state, weight, bias)
        and conv_state.dtype == weight.dtype == torch.float32
        and (bias is None or bias.dtype == torch.float32)
        and conv_state.is_contiguous()
        and x_seq.is_floating_point()
    ):
        out = _conv_update_native(x_seq.float(), conv_state, weight, bias, activation).to(x.dtype)
    else:
        out = _conv_update_torch(x_seq, conv_state, weight, bias, activation)
    return out.squeeze(-1) if single_step else out


def _conv_update_native(x, conv_state, weight, bias, activation):
    batch, dim, seqlen = x.shape
    out = torch.empty(batch, dim, seqlen, dtype=torch.float32)
    _C.causal_conv1d_update_f32(
        [ptr(x), ptr(conv_state), ptr(weight), ptr(bias), ptr(out)],
        [batch, dim, seqlen, conv_state.shape[-1], weight.shape[1],
         *x.stride(), *weight.stride(), 0 if bias is None else bias.stride(0)],
        activation is not None,
        torch.get_num_threads(),
    )
    return out


def _conv_update_torch(x, conv_state, weight, bias, activation):
    seqlen = x.shape[-1]
    width = weight.shape[1]
    state_len = conv_state.shape[-1]
    x_full = torch.cat([conv_state.to(x.dtype), x], dim=-1)
    conv_state.copy_(x_full[..., -state_len:])
    out = F.conv1d(
        x_full[..., -(seqlen + width - 1) :].to(weight.dtype),
        weight.unsqueeze(1),
        None if bias is None else bias.to(weight.dtype),
        groups=x.shape[1],
    )
    return _activate(out, activation).to(x.dtype)
