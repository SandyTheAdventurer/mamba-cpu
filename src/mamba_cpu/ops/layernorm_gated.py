"""Gated RMSNorm, matching mamba_ssm.ops.triton.layernorm_gated.

A few elementwise ops per channel, so plain PyTorch is already memory-bound and
there is nothing for a native kernel to win.
"""

import torch
import torch.nn.functional as F
from torch import nn


def rmsnorm_fn(x, weight, bias, z=None, eps=1e-6, group_size=None, norm_before_gate=True):
    """RMSNorm over the last dim (or over groups of group_size channels), gated by silu(z).

    norm_before_gate=True:  rmsnorm(x) * silu(z)
    norm_before_gate=False: rmsnorm(x * silu(z))
    Returns a tensor in x's dtype.
    """
    dtype = x.dtype
    x = x.float()
    z = None if z is None else z.float()
    if z is not None and not norm_before_gate:
        x = x * F.silu(z)
    shape = x.shape
    if group_size is not None:
        x = x.reshape(*shape[:-1], shape[-1] // group_size, group_size)
    out = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).reshape(shape)
    out = out * weight.float()
    if bias is not None:
        out = out + bias.float()
    if z is not None and norm_before_gate:
        out = out * F.silu(z)
    return out.to(dtype)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5, group_size=None, norm_before_gate=True, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.register_parameter("bias", None)
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate

    def forward(self, x, z=None):
        return rmsnorm_fn(
            x, self.weight, self.bias, z=z, eps=self.eps,
            group_size=self.group_size, norm_before_gate=self.norm_before_gate,
        )
