"""A-side operands (peel, alpha) for an unmined forward through ``mixed_gemm``."""

from ._host import (
    ActivationPeelConfig,
    activation_peel,
    activation_peel_config_is_legal,
    activation_peel_counters_shape,
    get_activation_peel_config,
)

__all__ = [
    "ActivationPeelConfig",
    "activation_peel",
    "activation_peel_config_is_legal",
    "activation_peel_counters_shape",
    "get_activation_peel_config",
]
