"""Run Hugging Face transformers Mamba / Mamba-2 models on mamba_cpu's ops.

    import mamba_cpu.hf
    mamba_cpu.hf.patch_transformers()
    model = AutoModelForCausalLM.from_pretrained("state-spaces/mamba-130m-hf")

Without this, transformers scans over time in a Python loop on CPU, or crashes
on CPU tensors if the CUDA packages mamba_ssm / causal_conv1d are installed,
because it uses them whenever they import. Tensors on other devices keep
transformers' own path.

Requires transformers >= 5, which resolves these ops from module globals at
call time.
"""

import functools
import importlib

from mamba_cpu.ops import (
    causal_conv1d_fn,
    causal_conv1d_update,
    mamba_chunk_scan_combined,
    selective_scan_fn,
    selective_state_update,
)

MAMBA1_MODELS = ("mamba", "falcon_mamba", "jamba")
# Mamba-2 and the hybrids built from its mixer.
MAMBA2_MODELS = ("mamba2", "bamba", "falcon_h1", "granitemoehybrid", "nemotron_h", "zamba2")
SUPPORTED_MODELS = MAMBA1_MODELS + MAMBA2_MODELS


def _scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    delta_bias=None,
    delta_softplus=False,
    return_last_state=False,
    **kwargs,  # use_mambapy, use_associative_scan select other fallbacks
):
    return selective_scan_fn(
        hidden_states, dt, A, B, C, D, z, delta_bias, delta_softplus, return_last_state
    )


def _state_update(state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False, **kwargs):
    return selective_state_update(state, x, dt, A, B, C, D, z, dt_bias, dt_softplus)


def _conv(x, weight, bias=None, activation=None, **kwargs):
    return causal_conv1d_fn(x, weight, bias, activation=activation)


def _conv_update(x, conv_state, weight, bias=None, activation=None, **kwargs):
    return causal_conv1d_update(x, conv_state, weight, bias, activation)


def _ssd_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D=None,
    dt_bias=None,
    initial_states=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
    return_final_states=False,
    z=None,
    seq_idx=None,
    **kwargs,  # model-level kwargs transformers forwards to every op
):
    return mamba_chunk_scan_combined(
        hidden_states, dt, A, B, C, chunk_size, D=D, z=z, dt_bias=dt_bias,
        initial_states=initial_states, seq_idx=seq_idx, dt_softplus=dt_softplus,
        dt_limit=dt_limit, return_final_states=return_final_states,
    )


def _no_fused_path(*args, **kwargs):
    # The mixer takes its unfused path, made of the ops above, when the fused op returns None.
    return None


_MAMBA1_OPS = {
    "mamba_selective_scan": _scan,
    "mamba_selective_state_update": _state_update,
    "causal_conv1d_fn": _conv,
    "causal_conv1d_update": _conv_update,
    "mamba_inner_fn": _no_fused_path,
}

_MAMBA2_OPS = {
    "mamba2_chunk_scan": _ssd_scan,
    "mamba2_selective_state_update": _state_update,
    "causal_conv1d_fn": _conv,
    "causal_conv1d_update": _conv_update,
    "mamba2_split_conv1d_scan_combined": _no_fused_path,
}

# Patched only where the module defines it (falcon_mamba dropped it in transformers 5.25).
_OPTIONAL_OPS = {"mamba_inner_fn"}


def _ops_for(name):
    return _MAMBA2_OPS if name in MAMBA2_MODELS else _MAMBA1_OPS


def _dispatch(original, native):
    @functools.wraps(original)
    def wrapper(first, *args, **kwargs):
        fn = native if first.device.type == "cpu" else original
        return fn(first, *args, **kwargs)

    wrapper._mamba_cpu_original = original
    return wrapper


def _modeling_module(name):
    return importlib.import_module(f"transformers.models.{name}.modeling_{name}")


def patch_transformers(models=SUPPORTED_MODELS):
    """Route CPU execution of the given transformers model families through mamba_cpu.

    Safe to call repeatedly.
    """
    if isinstance(models, str):
        models = (models,)
    unknown = [name for name in models if name not in SUPPORTED_MODELS]
    if unknown:
        raise ValueError(f"unsupported model families {unknown}; supported: {SUPPORTED_MODELS}")
    modules = [(_modeling_module(name), _ops_for(name)) for name in models]
    for module, ops in modules:
        missing = [op for op in ops if op not in _OPTIONAL_OPS and not hasattr(module, op)]
        if missing:
            raise RuntimeError(
                f"{module.__name__} has no {', '.join(missing)}; mamba_cpu.hf needs transformers >= 5"
            )
    for module, ops in modules:
        for op, native in ops.items():
            original = getattr(module, op, None)
            if original is not None and not hasattr(original, "_mamba_cpu_original"):
                setattr(module, op, _dispatch(original, native))


def unpatch_transformers(models=SUPPORTED_MODELS):
    """Undo patch_transformers."""
    if isinstance(models, str):
        models = (models,)
    for name in models:
        module = _modeling_module(name)
        for op in _ops_for(name):
            original = getattr(getattr(module, op, None), "_mamba_cpu_original", None)
            if original is not None:
                setattr(module, op, original)
