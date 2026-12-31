"""Whitened shared-base low-rank factors stored in int8/int4 (Table 4)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from moe_ortho.common import extract_expert_weights
from moe_ortho.compression.registry import register_method
from moe_ortho.layers import QuantizedLowRankExperts
from moe_ortho.linalg import (
    batched_svd_low_rank,
    batched_whitened_svd_low_rank,
    compute_cholesky_whitener,
    compute_routing_weights_and_importance,
)


def exact_layer_bytes(
    rank: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    bits: int,
    use_base: bool = True,
    num_clusters: int = 1,
    base_elem_bytes: int = 2,
) -> int:
    """Exact tensor byte count of QuantizedLowRankExperts matching module_storage_stats."""
    base_bytes = (
        (num_clusters * 3 * hidden_size * intermediate_size * base_elem_bytes) if use_base else 0
    )
    meta_bytes = num_experts * 8  # cluster_ids int64 buffer
    if bits == 8:
        q_bytes = num_experts * 3 * (hidden_size + intermediate_size) * rank
    elif bits == 4:
        c_d = (hidden_size + 1) // 2
        c_ff = (intermediate_size + 1) // 2
        c_r = (rank + 1) // 2
        # gA: [E, r, c_d], gB: [E, ff, c_r], uA: [E, r, c_d], uB: [E, ff, c_r], dA: [E, r, c_ff], dB: [E, d, c_r]
        q_bytes = num_experts * (
            rank * (2 * c_d + c_ff) + (2 * intermediate_size + hidden_size) * c_r
        )
    else:
        raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")

    # Per-row fp16 scales: gA_s[E,r], gB_s[E,ff], uA_s[E,r], uB_s[E,ff], dA_s[E,r], dB_s[E,d]
    scale_bytes = num_experts * (3 * rank + 2 * intermediate_size + hidden_size) * 2
    return base_bytes + meta_bytes + q_bytes + scale_bytes


def solve_rank(
    target_keep_ratio: float,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    bits: int,
    use_base: bool = True,
    num_clusters: int = 1,
) -> int:
    """Find integer rank minimizing |actual_bytes - target_bytes| for QuantizedLowRankExperts."""
    orig_bytes = num_experts * 3 * hidden_size * intermediate_size * 2
    target_bytes = orig_bytes * target_keep_ratio
    max_rank = min(hidden_size, intermediate_size)
    step = 2 if bits == 4 else 1

    best_r = 0
    best_diff = float("inf")
    for r in range(0, max_rank + 1, step):
        b = exact_layer_bytes(
            r,
            num_experts,
            hidden_size,
            intermediate_size,
            bits,
            use_base=use_base,
            num_clusters=num_clusters,
        )
        diff = abs(b - target_bytes)
        if diff < best_diff:
            best_diff = diff
            best_r = r
    return best_r


def balance_factors_for_quant(
    a_list: Sequence[torch.Tensor],
    b_list: Sequence[torch.Tensor],
    power: float = 0.25,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Exact gauge transform (B', A') = (B D^{-1}, D A) targeting B' column norm s_k^power.

    batched_svd_low_rank produces B = U diag(s^{0.5}), so ||B[:, k]||_2 = s_k^{0.5}.
    Scaling by d_k = ||B[:, k]||_2^{1 - 2*power} shifts singular value mass to
    B' = U diag(s^power) and A' = diag(s^{1 - power}) V^T L^{-1}.
    Since A is quantized per-row, shifting mass onto A is absorbed exactly into A's
    fp16 per-row scales, while power=0.25 balances top-vs-tail dynamic range in B's
    per-row quantization buckets (beating both p=0.50 and p=0.00/p=1.00).
    """
    exp = 1.0 - 2.0 * float(power)
    a_out: list[torch.Tensor] = []
    b_out: list[torch.Tensor] = []
    for a, b in zip(a_list, b_list):
        if a.shape[0] == 0 or abs(exp) < 1e-8:
            a_out.append(a)
            b_out.append(b)
            continue
        af = a.float()
        bf = b.float()
        col_norm = bf.norm(dim=0).clamp(min=1e-8)  # [r] == sqrt(s_k)
        scale = col_norm.pow(exp)
        b_bal = (bf / scale.unsqueeze(0)).contiguous()
        a_bal = (af * scale.unsqueeze(1)).contiguous()
        a_out.append(a_bal)
        b_out.append(b_bal)
    return a_out, b_out


def batched_per_expert_whitened_svd(
    mats: torch.Tensor,
    L_batch: torch.Tensor,
    L_inv_batch: torch.Tensor,
    ranks: int | Sequence[int],
    svd_device: str = "cuda",
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Batched whitened SVD where each expert e has its own whitener L_batch[e].

    Args:
      mats: [E, out_dim, in_dim]
      L_batch: [E, in_dim, in_dim]
      L_inv_batch: [E, in_dim, in_dim]
    """
    dev = svd_device if (svd_device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    m_dev = mats.to(device=dev, dtype=torch.float32)
    l_dev = L_batch.to(device=dev, dtype=torch.float32)
    linv_dev = L_inv_batch.to(device=dev, dtype=torch.float32)

    whitened = torch.bmm(m_dev, l_dev)
    a_w_list, b_list = batched_svd_low_rank(whitened, ranks=ranks, svd_device=dev)
    a_list: list[torch.Tensor] = []
    for e, a_w in enumerate(a_w_list):
        if a_w.shape[0] > 0:
            a_list.append((a_w.to(dev) @ linv_dev[e]).cpu().contiguous())
        else:
            a_list.append(a_w)
    return a_list, b_list


@torch.no_grad()
def compute_layer_whiteners_and_stats(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    layer_cal: dict[str, Any],
    device: str = "cuda",
    damping_ratio: float = 1e-2,
) -> dict[str, Any]:
    """Compute input whitener, per-expert post-SwiGLU hidden whiteners, Jacobians, and output energy.

    Handles both full Granite calibration caches and minimal synthetic calibration dicts.
    """
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    num_experts, d_ff, d_model = w_gate.shape

    cov_in = layer_cal.get("input_cov")
    if cov_in is None:
        cov_in = torch.eye(d_model, dtype=torch.float32)
    L_in, L_in_inv = compute_cholesky_whitener(cov_in.to(dev), damping_ratio=damping_ratio)
    in_rms = cov_in.float().diagonal().clamp(min=1e-8).sqrt().cpu()

    sample_inputs = layer_cal.get("sample_inputs")
    sample_topk_index = layer_cal.get("sample_topk_index")
    sample_topk_weights = layer_cal.get("sample_topk_weights")

    if sample_inputs is None or sample_inputs.numel() == 0:
        # Synthetic fallback: isotropic hidden covariance and unit Jacobian multipliers
        eye_ff = (
            torch.eye(d_ff, dtype=torch.float32).unsqueeze(0).expand(num_experts, -1, -1).clone()
        )
        return {
            "L_in": L_in.cpu(),
            "L_in_inv": L_in_inv.cpu(),
            "L_down": eye_ff,
            "L_down_inv": eye_ff.clone(),
            "in_rms": in_rms,
            "hidden_rms": torch.ones(num_experts, d_ff, dtype=torch.float32),
            "J_gate": torch.ones(num_experts, dtype=torch.float32),
            "J_up": torch.ones(num_experts, dtype=torch.float32),
            "J_down": torch.ones(num_experts, dtype=torch.float32),
            "layer_out_energy": float(cov_in.float().trace().clamp(min=1.0).item()),
        }

    x = sample_inputs.to(device=dev, dtype=torch.float32)  # [N, d_model]
    n_tok = x.shape[0]
    wg = w_gate.to(device=dev, dtype=torch.float32)
    wu = w_up.to(device=dev, dtype=torch.float32)
    wd = w_down.to(device=dev, dtype=torch.float32)

    # Precompute per-expert token routing weights on the sample batch
    tok_weights = torch.zeros((num_experts, n_tok), device=dev, dtype=torch.float32)
    if sample_topk_index is not None and sample_topk_weights is not None:
        idx = sample_topk_index.to(device=dev, dtype=torch.long)
        wts = sample_topk_weights.to(device=dev, dtype=torch.float32)
        for e in range(num_experts):
            mask = idx == e
            if mask.any():
                tok_weights[e] = (wts * mask.float()).sum(dim=-1)

    L_down_list = []
    L_down_inv_list = []
    hidden_rms_list = []
    J_gate = torch.ones(num_experts, dtype=torch.float32)
    J_up = torch.ones(num_experts, dtype=torch.float32)
    J_down = torch.ones(num_experts, dtype=torch.float32)
    y_total = torch.zeros_like(x)

    for e in range(num_experts):
        gate = F.linear(x, wg[e])  # [N, d_ff]
        up = F.linear(x, wu[e])  # [N, d_ff]
        sig = torch.sigmoid(gate)
        silu_g = gate * sig
        silu_prime_g = sig * (1.0 + gate * (1.0 - sig))
        h = silu_g * up  # [N, d_ff]

        # Robust Winsorized token scaling (cap token norms at 5x median) so rare
        # massive-activation / BOS outlier tokens (e.g. Granite L05/L23 10^6 spikes)
        # remain emphasized (~25x squared weight) without hijacking 99.9999% of C_down.
        h_norms = h.norm(dim=-1)
        h_med = h_norms.median().clamp(min=1e-6)
        tok_cap = (5.0 * h_med / h_norms.clamp(min=1e-6)).clamp(max=1.0).unsqueeze(-1)
        h_rob = h * tok_cap
        # Also cap per-token Jacobian inputs gently (sqrt of quadratic SwiGLU spike)
        j_cap = tok_cap.sqrt()
        silu_g_rob = silu_g * j_cap
        gate_jac_rob = (silu_prime_g * up) * j_cap

        tw = tok_weights[e]
        tw_sum = float(tw.sum().item())
        if tw_sum > 1e-6:
            # Blend 80% routed tokens + 20% full-batch shrinkage so 512x512 covariance is full-rank
            w_norm = 0.8 * (tw / tw_sum) + 0.2 * (1.0 / n_tok)
            y_e = F.linear(h_rob, wd[e])
            y_total += y_e * tw.unsqueeze(-1)
        else:
            w_norm = torch.full((n_tok,), 1.0 / n_tok, device=dev, dtype=torch.float32)

        # Weighted robust hidden covariance C_down[e] = sum_t w_norm[t] h_rob_t h_rob_t^T
        hw = h_rob * w_norm.unsqueeze(-1)
        c_down = hw.T @ h_rob
        L_d, L_d_inv = compute_cholesky_whitener(c_down, damping_ratio=damping_ratio)
        L_down_list.append(L_d.cpu())
        L_down_inv_list.append(L_d_inv.cpu())
        hidden_rms_list.append(c_down.diagonal().clamp(min=1e-8).sqrt().cpu())

        # Local Jacobian gain mapping projection whitened MSE -> expert output MSE
        wd_col_sq = wd[e].pow(2).sum(dim=0)  # [d_ff]
        e_silu_sq = (silu_g_rob.pow(2) * w_norm.unsqueeze(-1)).sum(dim=0)  # [d_ff]
        e_gate_jac_sq = (gate_jac_rob.pow(2) * w_norm.unsqueeze(-1)).sum(dim=0)  # [d_ff]
        J_up[e] = float((wd_col_sq * e_silu_sq).mean().clamp(min=1e-8).item())
        J_gate[e] = float((wd_col_sq * e_gate_jac_sq).mean().clamp(min=1e-8).item())

    layer_out_energy = float(y_total.pow(2).sum(dim=-1).mean().item())
    if layer_out_energy < 1e-6:
        layer_out_energy = float(cov_in.float().trace().clamp(min=1.0).item())

    return {
        "L_in": L_in.cpu(),
        "L_in_inv": L_in_inv.cpu(),
        "L_down": torch.stack(L_down_list, dim=0),
        "L_down_inv": torch.stack(L_down_inv_list, dim=0),
        "in_rms": in_rms,
        "hidden_rms": torch.stack(hidden_rms_list, dim=0),
        "J_gate": J_gate,
        "J_up": J_up,
        "J_down": J_down,
        "layer_out_energy": layer_out_energy,
    }


@register_method("quantized_shared_svd")
def compress_quantized_lowrank(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    bits: int = 8,
    damping_ratio: float = 1e-2,
    **kwargs,
) -> dict[str, Any]:
    num_experts = model.config.num_local_experts
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    dtype = next(model.parameters()).dtype
    svd_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    bits = int(bits)

    rank = int(
        kwargs.get(
            "rank",
            solve_rank(
                target_keep_ratio,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                bits=bits,
                use_base=True,
            ),
        )
    )

    layers_cal = calibration.get("layers", [{} for _ in range(len(model.model.layers))])

    for i, layer in enumerate(model.model.layers):
        w_gate, w_up, w_down = extract_expert_weights(layer.block_sparse_moe.experts)
        layer_cal = layers_cal[i] if i < len(layers_cal) else {}
        alpha, _ = compute_routing_weights_and_importance(layer_cal, num_experts)
        w_a = alpha.view(-1, 1, 1)
        base_g = (w_gate.float() * w_a).sum(dim=0)
        base_u = (w_up.float() * w_a).sum(dim=0)
        base_d = (w_down.float() * w_a).sum(dim=0)
        base_gu = torch.cat([base_g, base_u], dim=0).unsqueeze(0)
        base_down_t = base_d.unsqueeze(0)
        dg = w_gate.float() - base_g.unsqueeze(0)
        du = w_up.float() - base_u.unsqueeze(0)
        dd = w_down.float() - base_d.unsqueeze(0)
        stats = compute_layer_whiteners_and_stats(
            w_gate, w_up, w_down, layer_cal, device=svd_device, damping_ratio=damping_ratio
        )
        gA, gB = batched_whitened_svd_low_rank(
            dg, stats["L_in"], stats["L_in_inv"], rank, svd_device
        )
        uA, uB = batched_whitened_svd_low_rank(
            du, stats["L_in"], stats["L_in_inv"], rank, svd_device
        )
        dA, dB = batched_per_expert_whitened_svd(
            dd, stats["L_down"], stats["L_down_inv"], rank, svd_device
        )
        gA, gB = balance_factors_for_quant(gA, gB)
        uA, uB = balance_factors_for_quant(uA, uB)
        dA, dB = balance_factors_for_quant(dA, dB)

        layer.block_sparse_moe.experts = QuantizedLowRankExperts(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            bits=bits,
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
        "bits": bits,
        "rank": rank,
        "whitened": True,
        "balance_factors": True,
        "use_base": True,
        "notes": f"Quantized low-rank (bf16base+int{bits} whitened+bal), r={rank}",
    }
