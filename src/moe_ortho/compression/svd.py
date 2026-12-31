"""Direct and shared-base SVD of Granite-1B experts (Table 3)."""

from __future__ import annotations

from typing import Any

import torch

from moe_ortho.common import extract_expert_weights
from moe_ortho.compression.registry import register_method
from moe_ortho.layers import LowRankExperts
from moe_ortho.linalg import batched_svd_low_rank, compute_rank_for_keep_ratio


@register_method("direct_svd")
def compress_direct_svd(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    **kwargs,
) -> dict[str, Any]:
    num_experts = model.config.num_local_experts
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    dtype = next(model.parameters()).dtype
    svd_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    rank = int(
        kwargs.get(
            "rank",
            compute_rank_for_keep_ratio(
                target_keep_ratio,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                use_base=False,
            ),
        )
    )

    for layer in model.model.layers:
        w_gate, w_up, w_down = extract_expert_weights(layer.block_sparse_moe.experts)
        gA, gB = batched_svd_low_rank(w_gate, rank, svd_device)
        uA, uB = batched_svd_low_rank(w_up, rank, svd_device)
        dA, dB = batched_svd_low_rank(w_down, rank, svd_device)

        layer.block_sparse_moe.experts = LowRankExperts(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            base_gate_up=None,
            base_down=None,
            cluster_ids=None,
            gate_A=gA,
            gate_B=gB,
            up_A=uA,
            up_B=uB,
            down_A=dA,
            down_B=dB,
            dtype=dtype,
        )

    return {"rank": rank, "use_base": False, "notes": f"Direct SVD (no base), r={rank}"}


@register_method("shared_svd")
def compress_shared_svd(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    **kwargs,
) -> dict[str, Any]:
    num_experts = model.config.num_local_experts
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    dtype = next(model.parameters()).dtype
    svd_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    rank = int(
        kwargs.get(
            "rank",
            compute_rank_for_keep_ratio(
                target_keep_ratio,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_clusters=1,
                use_base=True,
                fused_gate_up=False,
            ),
        )
    )

    for layer in model.model.layers:
        w_gate, w_up, w_down = extract_expert_weights(layer.block_sparse_moe.experts)
        base_g = w_gate.float().mean(dim=0)
        base_u = w_up.float().mean(dim=0)
        base_d = w_down.float().mean(dim=0)
        base_gu = torch.cat([base_g, base_u], dim=0).unsqueeze(0)
        base_down_t = base_d.unsqueeze(0)
        gA, gB = batched_svd_low_rank(w_gate.float() - base_g.unsqueeze(0), rank, svd_device)
        uA, uB = batched_svd_low_rank(w_up.float() - base_u.unsqueeze(0), rank, svd_device)
        dA, dB = batched_svd_low_rank(w_down.float() - base_d.unsqueeze(0), rank, svd_device)

        layer.block_sparse_moe.experts = LowRankExperts(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            base_gate_up=base_gu,
            base_down=base_down_t,
            cluster_ids=None,
            gate_A=gA,
            gate_B=gB,
            up_A=uA,
            up_B=uB,
            down_A=dA,
            down_B=dB,
            dtype=dtype,
        )
    return {
        "rank": rank,
        "fused": False,
        "notes": f"Naive mean base + SVD (separate), r={rank}",
    }
