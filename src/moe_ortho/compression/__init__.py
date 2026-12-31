"""Compression methods for the experts of Granite-1B (Tables 3 and 4)."""

from moe_ortho.compression import (  # noqa: F401  (imports register the methods)
    alignment,
    banded,
    clustered,
    distillation,
    gptq,
    interpolative,
    lowrank_plus_sparse,
    mobe,
    quantized_lowrank,
    shared_input_basis,
    svd,
    three_bit,
    whitened,
)
from moe_ortho.compression.registry import METHODS

__all__ = ["METHODS"]
