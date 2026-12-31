"""Paths, model loading, exact memory accounting, and SwiGLU weight helpers."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
# Calibration activations, teacher log-probabilities, checkpoints, and new result files go here.
CACHE_DIR = Path(os.environ.get("MOE_ORTHO_CACHE", REPO_ROOT / "cache"))

GRANITE_ID = "ibm-granite/granite-3.1-1b-a400m-base"
SMOLLM2_MOE_ID = "bayliner1980/SmolLM2-360M-MoE-A0.2B"
PHI_TINY_MOE_ID = "microsoft/Phi-tiny-MoE-instruct"
OLMOE_ID = "allenai/OLMoE-1B-7B-0924"
QWEN15_MOE_ID = "Qwen/Qwen1.5-MoE-A2.7B"
SMOLLM2_8X135M_ID = "legionlm/SmolLM2-moe-8x135M-Instruct"


def cleanup_gpu() -> None:
    """Run the garbage collector and release cached CUDA memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def save_json(path: Path | str, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_tokenizer(model_id: str = GRANITE_ID):
    tok = AutoTokenizer.from_pretrained(model_id, clean_up_tokenization_spaces=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


def load_model(
    model_id: str = GRANITE_ID,
    device: str | None = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Load a causal language model in evaluation mode. `device=None` keeps it on the CPU."""
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, low_cpu_mem_usage=True, use_kernels=False
    )
    model.eval()
    if device:
        model.to(device)
    return model


def module_storage_stats(module: nn.Module) -> tuple[int, int]:
    """Count unique tensors (parameters and buffers) in a module: (elements, bytes)."""
    seen = set()
    total_numel = 0
    total_bytes = 0
    for t in list(module.parameters()) + list(module.buffers()):
        key = (t.data_ptr(), t.numel(), t.element_size(), tuple(t.shape))
        if key in seen:
            continue
        seen.add(key)
        total_numel += t.numel()
        total_bytes += t.numel() * t.element_size()
    return total_numel, total_bytes


def extract_expert_weights(
    experts_module: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (W_gate, W_up, W_down) of an experts module with fused gate/up storage.

    Shapes: W_gate and W_up are [E, d_ff, d_model]; W_down is [E, d_model, d_ff].
    """
    gate_up = experts_module.gate_up_proj.detach()
    d_ff = gate_up.shape[1] // 2
    w_gate = gate_up[:, :d_ff, :].contiguous()
    w_up = gate_up[:, d_ff:, :].contiguous()
    w_down = experts_module.down_proj.detach().contiguous()
    return w_gate, w_up, w_down


def apply_expert_permutation(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    perm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Permute the hidden units of one SwiGLU expert. The function is unchanged."""
    return w_gate[perm], w_up[perm], w_down[:, perm]


def apply_swiglu_scaling(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rescale the linear branch of one SwiGLU expert. The function is unchanged.

    Since y = W_down (SiLU(W_gate x) * (W_up x)), replacing W_up with diag(s) W_up and W_down with
    W_down diag(1/s) gives the same output for any nonzero s.
    """
    s = scale.to(dtype=w_up.dtype, device=w_up.device)
    inv_s = 1.0 / s
    return w_gate, w_up * s[:, None], w_down * inv_s[None, :]
