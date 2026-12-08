"""Event-stream encoder: the CLMBR Mamba over event tokens.

    mamba       encoder that returns the event representation e(t) of a token window
    recurrent   one-token recurrent step, used to encode a whole stay in a single causal pass
"""
from .mamba import EventStreamEncoder, load_weight_file, missing_fast_path_symbols, use_local_mamba_kernels
from .recurrent import RecurrentStepper

__all__ = [
    "EventStreamEncoder",
    "RecurrentStepper",
    "load_weight_file",
    "missing_fast_path_symbols",
    "use_local_mamba_kernels",
]
