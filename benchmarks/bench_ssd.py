"""Compare the native Mamba-2 (SSD) scan against transformers' chunked PyTorch path.

Defaults are one layer of mamba2-130m (24 heads x 64 headdim, dstate 128, 1 group).

    python benchmarks/bench_ssd.py --seqlen 2048
    python benchmarks/bench_ssd.py --backward
"""

import argparse
import time

import torch

from mamba_cpu import _C, mamba_chunk_scan_combined


def bench(fn, warmup=1, iters=5):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters


def hf_chunk_scan():
    try:
        from transformers.models.mamba2 import modeling_mamba2
    except ImportError:
        return None
    fn = getattr(modeling_mamba2, "mamba2_chunk_scan", None)
    return getattr(fn, "__wrapped__", fn)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seqlen", type=int, default=1024)
    p.add_argument("--nheads", type=int, default=24)
    p.add_argument("--headdim", type=int, default=64)
    p.add_argument("--dstate", type=int, default=128)
    p.add_argument("--ngroups", type=int, default=1)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--backward", action="store_true", help="time forward + backward")
    p.add_argument("--isa", default="auto", help="kernel ISA: auto, default or avx2")
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if not _C.set_cpu_isa(args.isa):
        p.error(f"ISA {args.isa!r} is not available on this CPU")

    b, l, h, d, n, g = args.batch, args.seqlen, args.nheads, args.headdim, args.dstate, args.ngroups
    x = torch.randn(b, l, h, d)
    dt = torch.randn(b, l, h) * 0.5
    A = -torch.rand(h) - 0.5
    B = torch.randn(b, l, g, n)
    C = torch.randn(b, l, g, n)
    D = torch.randn(h)
    bias = torch.rand(h) * 0.1
    tensors = [x, dt, A, B, C]
    kw = dict(chunk_size=args.chunk_size, D=D, dt_bias=bias, dt_softplus=True, return_final_states=True)

    def run(fn):
        if not args.backward:
            return torch.no_grad()(lambda: fn(*tensors, **kw))
        leaves = [t.clone().requires_grad_() for t in tensors]

        def step():
            out, final = fn(*leaves, **kw)
            (out.sum() + final.sum()).backward()

        return step

    mode = "fwd+bwd" if args.backward else "fwd"
    print(f"{mode}, b={b} l={l} h={h} p={d} n={n} g={g}, threads={torch.get_num_threads()}, isa={_C.cpu_isa()}")
    t_native = bench(run(mamba_chunk_scan_combined))
    print(f"mamba_cpu    : {t_native * 1e3:9.2f} ms")
    hf = hf_chunk_scan()
    if hf is not None:
        t_hf = bench(run(hf))
        print(f"transformers : {t_hf * 1e3:9.2f} ms  ({t_hf / t_native:.1f}x slower)")


if __name__ == "__main__":
    main()
