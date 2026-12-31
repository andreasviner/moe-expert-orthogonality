"""Lookup table from method name to compression function."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

CompressFn = Callable[..., dict[str, Any]]
METHODS: dict[str, CompressFn] = {}


def register_method(name: str) -> Callable[[CompressFn], CompressFn]:
    """Register a function `f(model, calibration, target_keep_ratio, device, **options) -> info`.

    The function replaces the experts of `model` in place and returns a dictionary describing the
    result (ranks, bit widths, gains).
    """

    def decorator(fn: CompressFn) -> CompressFn:
        METHODS[name] = fn
        return fn

    return decorator
