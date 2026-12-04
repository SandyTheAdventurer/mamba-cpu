# mamba-cpu

Multithreaded CPU kernels for [Mamba](https://arxiv.org/abs/2312.00752) and [Mamba-2](https://arxiv.org/abs/2405.21060) state space models, with the same function signatures as [`mamba_ssm`](https://github.com/state-spaces/mamba) and [`causal_conv1d`](https://github.com/Dao-AILab/causal-conv1d).

`mamba_ssm` ships fused CUDA/Triton kernels and needs a GPU. `mamba-cpu` provides the same ops on CPU, including the backward pass, so you can run, fine-tune and test Mamba models, and the hybrids built on Mamba-2 layers, on machines without CUDA.

```bash
pip install mamba-cpu
```

Prebuilt wheels: Linux (x86_64, aarch64), macOS (arm64), Windows (x86_64), Python 3.10+. The native extension doesn't link against libtorch, so one wheel works across PyTorch versions (≥ 2.4).

## Hugging Face transformers

One call routes these model families through the kernels on CPU (transformers ≥ 5):

- Mamba-1: `Mamba`, `FalconMamba`, `Jamba`
- Mamba-2 and hybrids: `Mamba2`, `Bamba`, `FalconH1`, `GraniteMoeHybrid` (Granite 4), `NemotronH`, `Zamba2`

```python
import mamba_cpu.hf
from transformers import AutoModelForCausalLM, AutoTokenizer

mamba_cpu.hf.patch_transformers()

tok = AutoTokenizer.from_pretrained("state-spaces/mamba-130m-hf")
model = AutoModelForCausalLM.from_pretrained("state-spaces/mamba-130m-hf")
ids = tok("Mamba is", return_tensors="pt").input_ids
print(tok.decode(model.generate(ids, max_new_tokens=32)[0]))
```

`patch_transformers("mamba2")` patches one family; with no argument it patches all of them. Tensors on other devices keep using transformers' own path. This also fixes the crash on CPU tensors that happens when `mamba_ssm` or `causal_conv1d` are installed, because transformers uses them whenever they import.

`state-spaces/mamba-130m-hf` on an 8-thread laptop CPU, float32:

| | prefill, 1024 tokens | training step, 256 tokens | decode |
|---|---|---|---|
| transformers CPU fallback | 6.7 s | 60.6 s | 18 tokens/s |
| `mambapy` parallel scan | 5.8 s | | |
| **mamba-cpu** | **1.4 s** | **1.2 s** | **22 tokens/s** |

At batch 1, decode is mostly the model's weight matmuls, so there's less to gain. The gap grows with batch size: batched decode at batch 32 goes from 125 to 181 tokens/s.

`AntonV/mamba2-130m-hf` (Mamba-2), same machine:

| | prefill, 1024 tokens | training step, 256 tokens | decode |
|---|---|---|---|
| transformers CPU fallback | 58.9 s | 34.5 s | 2.9 tokens/s |
| **mamba-cpu** | **1.9 s** | **1.6 s** | **18 tokens/s** |

## Direct use

```python
import torch
from mamba_cpu import selective_scan_fn

batch, dim, seqlen, dstate = 1, 1536, 2048, 16
u = torch.randn(batch, dim, seqlen)
delta = torch.randn(batch, dim, seqlen)
A = -torch.rand(dim, dstate)
B = torch.randn(batch, dstate, seqlen)
C = torch.randn(batch, dstate, seqlen)
D = torch.randn(dim)

y = selective_scan_fn(u, delta, A, B, C, D, delta_softplus=True)
```

Mamba-2:

```python
from mamba_cpu import mamba_chunk_scan_combined

batch, seqlen, nheads, headdim, ngroups, dstate = 1, 2048, 24, 64, 1, 128
x = torch.randn(batch, seqlen, nheads, headdim)
dt = torch.randn(batch, seqlen, nheads)
A = -torch.rand(nheads)
B = torch.randn(batch, seqlen, ngroups, dstate)
C = torch.randn(batch, seqlen, ngroups, dstate)

y, final_state = mamba_chunk_scan_combined(
    x, dt, A, B, C, chunk_size=256, D=torch.randn(nheads), dt_softplus=True, return_final_states=True
)
```

Signatures are identical to upstream, so porting code means changing the import:

| mamba-cpu | upstream |
|---|---|
| `mamba_cpu.selective_scan_fn` | `mamba_ssm.ops.selective_scan_interface.selective_scan_fn` |
| `mamba_cpu.selective_state_update` | `mamba_ssm.ops.triton.selective_state_update.selective_state_update` |
| `mamba_cpu.causal_conv1d_fn` | `causal_conv1d.causal_conv1d_fn` |
| `mamba_cpu.causal_conv1d_update` | `causal_conv1d.causal_conv1d_update` |
| `mamba_cpu.mamba_chunk_scan_combined` | `mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined` |
| `mamba_cpu.mamba_split_conv1d_scan_combined` | `mamba_ssm.ops.triton.ssd_combined.mamba_split_conv1d_scan_combined` |
| `mamba_cpu.rmsnorm_fn` | `mamba_ssm.ops.triton.layernorm_gated.rmsnorm_fn` |

Kernels use `torch.get_num_threads()` threads, so `torch.set_num_threads(n)` controls them as well. On x86 they use AVX2+FMA when the CPU supports it, chosen at runtime.

## Status

| Op | Forward | Backward |
|---|---|---|
| `selective_scan_fn` | native C++, multithreaded, SIMD | native C++, multithreaded, SIMD |
| `mamba_chunk_scan_combined` | native C++, multithreaded, SIMD | native C++, multithreaded, SIMD |
| `mamba_split_conv1d_scan_combined` | composed from the ops here | autograd |
| `selective_state_update` | native C++, multithreaded, SIMD | n/a (inference) |
| `causal_conv1d_fn` | PyTorch (`F.conv1d`) | autograd |
| `causal_conv1d_update` | native C++, multithreaded | n/a (inference) |
| `rmsnorm_fn` | PyTorch | autograd |

On GPU, `mamba_chunk_scan_combined` splits the sequence into chunks so the scan becomes matmuls. On CPU, the plain recurrence is cheaper: it does the least work, each head's `headdim × dstate` state stays in cache, and every `headdim` row runs in parallel. `chunk_size` is accepted for compatibility and doesn't change the result. `seq_idx` (packed sequences) and `initial_states` are supported.

These arguments have the upstream names but raise `NotImplementedError`:

- `selective_scan_fn`: complex `A`, input-independent (2D) `B`/`C`, different group counts for `B` and `C`
- `mamba_chunk_scan_combined`: `return_varlen_states`
- `causal_conv1d_fn`: `initial_states` together with `seq_idx`
- `causal_conv1d_update`: `cache_seqlens`, `conv_state_indices`
- `selective_state_update`: `state_batch_indices`

The decode kernels (`selective_state_update`, `causal_conv1d_update`) read strided and broadcast inputs in place, without copies. They fall back to PyTorch when an input needs grad, under `torch.compile`, or when the state isn't contiguous float32.

`selective_scan_fn` backward memory is `seqlen × dstate × 12` bytes per thread, about 200 KB per thread at 1024 × 16. `mamba_chunk_scan_combined` backward reruns the forward from checkpoints instead of storing every state, so it uses about `seqlen × dstate × 8` bytes plus up to 32 MB per thread for checkpoints.

### Verification

`tests/test_upstream.py` compares every op and its gradients with the real `mamba_ssm` and `causal_conv1d` CUDA/Triton kernels. It needs a GPU, so it doesn't run in CI. `benchmarks/check_hf_model.py` does the same for a pretrained model:

- `mamba-130m-hf`: greedy output is identical to the CUDA kernels and top-1 predictions agree on all 1024 positions.
- `mamba2-130m-hf`: greedy output is identical to the CUDA kernels and top-1 predictions agree on 99.9% of 1024 positions. Against transformers' float32 CPU path, top-1 predictions agree on all of them, which points to the reduced-precision matmuls in the Triton kernels as the source of the difference.

### Roadmap

- [x] Mamba-2 SSD (`mamba_chunk_scan_combined`), including backward
- [ ] `return_varlen_states` for `mamba_chunk_scan_combined`
- [ ] Split heads across threads in the Mamba-2 backward for batch 1 with many threads
- [ ] Vectorize across channels instead of `dstate` (better for small `dstate` like 16)
- [ ] Chunked parallel scan along time for small batch × long sequence
- [ ] Chunked recompute in backward to bound memory for very long sequences
- [x] Native `selective_state_update` and `causal_conv1d_update` for decode

## Development

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[test]"
pytest
python benchmarks/bench_selective_scan.py
python benchmarks/bench_ssd.py
python benchmarks/check_hf_model.py --model AntonV/mamba2-130m-hf
```

Layout:

- `csrc/` — torch-free C++ kernels and nanobind bindings
- `src/mamba_cpu/ops/` — `torch.library` custom ops, autograd and public API
- `src/mamba_cpu/hf.py` — Hugging Face transformers integration
- `src/mamba_cpu/reference.py` — slow pure-PyTorch reference used as the test oracle

### Releasing

Wheels are built by `.github/workflows/wheels.yml` (cibuildwheel) and published to PyPI on a `v*` tag via [trusted publishing](https://docs.pypi.org/trusted-publishers/). One-time setup: add a pending publisher on PyPI for this repo with workflow `wheels.yml` and environment `pypi`, and create a `pypi` environment in the GitHub repo settings.

To release: set `version` in `pyproject.toml` (e.g. `0.3.0`), commit, then

```bash
git tag v0.3.0
git push origin main v0.3.0
```

The workflow refuses to publish if the tag and `pyproject.toml` version differ.

## License

Apache-2.0
