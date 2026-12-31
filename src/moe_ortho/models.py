"""The evaluated checkpoints and the settings that differ between them (Tables 1 and B.1)."""

from __future__ import annotations

from dataclasses import dataclass

from moe_ortho.common import (
    GRANITE_ID,
    OLMOE_ID,
    PHI_TINY_MOE_ID,
    QWEN15_MOE_ID,
    SMOLLM2_8X135M_ID,
    SMOLLM2_MOE_ID,
)


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    num_moe_layers: int
    from_disk: bool = False  # stream layers from the checkpoint instead of loading it into memory
    geometry_chunks: int = 16  # WikiText-2 training chunks used to profile expert similarity
    eval_chunks: int = 16  # WikiText-2 test chunks used in the active-expert experiment
    rho_chunks: int = 8  # WikiText-2 training chunks used to estimate rho
    k_targets: tuple[int, ...] = ()  # active experts per token after pruning


MODELS = {
    "granite-1b": ModelSpec(GRANITE_ID, 24, eval_chunks=48, k_targets=(7, 6, 5, 4, 3, 2)),
    "smollm2-360m-moe": ModelSpec(
        SMOLLM2_MOE_ID, 30, eval_chunks=48, rho_chunks=16, k_targets=(6, 4, 2)
    ),
    # The untrained upcycled clone: eight copies of the dense SmolLM2-135M FFN (dense control).
    "smollm2-8x135m": ModelSpec(SMOLLM2_8X135M_ID, 30),
    "phi-tiny-moe": ModelSpec(PHI_TINY_MOE_ID, 32, from_disk=True, k_targets=(1,)),
    "olmoe": ModelSpec(OLMOE_ID, 16, from_disk=True, k_targets=(6, 4, 2)),
    "qwen1.5-moe": ModelSpec(QWEN15_MOE_ID, 24, from_disk=True, k_targets=(3, 2, 1)),
    "deepseek-v2-lite": ModelSpec("deepseek-ai/DeepSeek-V2-Lite", 26, from_disk=True),
    "qwen3-30b": ModelSpec("Qwen/Qwen3-30B-A3B", 48, from_disk=True, geometry_chunks=32),
}
