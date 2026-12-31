"""One-pass calibration statistics for Granite-1B.

For each layer the calibration run stores routing counts and weights, the uncentered input
covariance of the MoE block, and a strided sample of routed token activations. The compression
methods read only these statistics; no evaluation text is used.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from moe_ortho.common import CACHE_DIR
from moe_ortho.data import calibration_chunks

CALIBRATION_PATH = CACHE_DIR / "granite_calibration.pt"


@torch.no_grad()
def collect_calibration(
    model: nn.Module,
    cal_input_ids: torch.Tensor,
    sample_tokens_per_layer: int = 512,
    batch_size: int = 4,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run the calibration tokens through the model and collect per-layer statistics."""
    num_chunks, seq_len = cal_input_ids.shape
    num_layers = len(model.model.layers)
    num_experts = model.config.num_local_experts
    hidden_size = model.config.hidden_size

    router_counts = [torch.zeros(num_experts, dtype=torch.float64) for _ in range(num_layers)]
    router_weight_sum = [torch.zeros(num_experts, dtype=torch.float64) for _ in range(num_layers)]
    input_cov = [
        torch.zeros(hidden_size, hidden_size, dtype=torch.float64) for _ in range(num_layers)
    ]
    tokens_seen = [0] * num_layers
    sample_step = max(1, (num_chunks * seq_len) // sample_tokens_per_layer)
    samples: list[dict[str, list[torch.Tensor]]] = [
        {"inputs": [], "index": [], "weights": []} for _ in range(num_layers)
    ]

    def make_hook(layer_idx: int):
        def pre_hook(module, args):
            x = args[0].reshape(-1, hidden_size)
            n_tok = x.shape[0]
            xf = x.float()
            input_cov[layer_idx] += (xf.T @ xf).cpu().double()

            _, top_k_weights, top_k_index = module.router(x)
            flat_idx = top_k_index.reshape(-1).cpu()
            flat_w = top_k_weights.float().reshape(-1).cpu().double()
            router_counts[layer_idx].index_add_(0, flat_idx, torch.ones_like(flat_w))
            router_weight_sum[layer_idx].index_add_(0, flat_idx, flat_w)

            offset = tokens_seen[layer_idx]
            first = (-offset) % sample_step
            pos = torch.arange(first, n_tok, sample_step, device=x.device)
            samples[layer_idx]["inputs"].append(x[pos].to(torch.bfloat16).cpu())
            samples[layer_idx]["index"].append(top_k_index[pos].to(torch.int16).cpu())
            samples[layer_idx]["weights"].append(top_k_weights[pos].to(torch.bfloat16).cpu())
            tokens_seen[layer_idx] += n_tok

        return pre_hook

    hooks = [
        layer.block_sparse_moe.register_forward_pre_hook(make_hook(i))
        for i, layer in enumerate(model.model.layers)
    ]
    try:
        for start in range(0, num_chunks, batch_size):
            batch = cal_input_ids[start : start + batch_size].to(device)
            model(input_ids=batch, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    layers = []
    for i in range(num_layers):
        s = {k: torch.cat(v, dim=0)[:sample_tokens_per_layer] for k, v in samples[i].items()}
        layers.append(
            {
                "router_counts": router_counts[i].float(),
                "router_weight_sum": router_weight_sum[i].float(),
                "input_cov": (input_cov[i] / max(tokens_seen[i], 1)).float(),
                "sample_inputs": s["inputs"].contiguous(),
                "sample_topk_index": s["index"].contiguous(),
                "sample_topk_weights": s["weights"].contiguous(),
            }
        )
    return {"cal_input_ids": cal_input_ids.cpu(), "layers": layers}


def load_or_build_calibration(
    model: nn.Module, tokenizer, num_chunks: int = 64, seq_len: int = 256, device: str = "cuda"
) -> dict[str, Any]:
    """Return the cached calibration statistics, computing them on first use."""
    if CALIBRATION_PATH.exists():
        return torch.load(CALIBRATION_PATH, map_location="cpu", weights_only=False)
    ids = calibration_chunks(tokenizer, num_chunks=num_chunks, seq_len=seq_len)
    calibration = collect_calibration(model, ids, device=device)
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(calibration, CALIBRATION_PATH)
    return calibration
