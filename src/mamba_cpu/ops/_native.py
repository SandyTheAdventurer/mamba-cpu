"""When to take the native decode kernels instead of the PyTorch implementation."""

import torch


def native_ok(*tensors):
    """True if these tensors can go straight to the native kernels.

    The kernels take raw pointers, so they are skipped under torch.compile and
    whenever autograd would need to see the computation. None entries are ignored.
    """
    if torch.compiler.is_compiling():
        return False
    grad = torch.is_grad_enabled()
    for t in tensors:
        if t is None:
            continue
        if t.device.type != "cpu" or (grad and t.requires_grad):
            return False
    return True


def ptr(t):
    return 0 if t is None else t.data_ptr()


def strides(t, shape):
    """Element strides for reading t as `shape`, broadcasting like expand().

    Broadcast and size-1 dims get stride 0; None gives all zeros. Raises on a
    shape mismatch, so the kernels never index out of bounds.
    """
    if t is None:
        return [0] * len(shape)
    pad = len(shape) - t.dim()
    if pad < 0:
        raise ValueError(f"cannot broadcast shape {tuple(t.shape)} to {tuple(shape)}")
    out = [0] * pad
    for size, src_size, st in zip(shape[pad:], t.shape, t.stride()):
        if src_size == size and size != 1:
            out.append(st)
        elif src_size == 1:
            out.append(0)
        else:
            raise ValueError(f"cannot broadcast shape {tuple(t.shape)} to {tuple(shape)}")
    return out
