"""Whitened shared-base and whitened direct SVD of Granite-1B experts (Table 3)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from moe_ortho.common import extract_expert_weights
from moe_ortho.compression.registry import register_method
from moe_ortho.layers import FusedLowRankExperts, LowRankExperts
from moe_ortho.linalg import (
    batched_whitened_svd_per_expert,
    compute_batched_cholesky_whitener,
    compute_cholesky_whitener,
    compute_rank_for_keep_ratio,
)


def solve_optimal_shared_base(
    targets: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Solve for the shared base minimizing sum_e alpha_e ||(T_e - B) L_e||_F^2.

    - When base_mode == "weighted" or all experts share the same covariance (covs_reg is None
      or 2D), the exact minimizer is the routing-weighted mean sum_e alpha_e T_e.
    - When base_mode == "cov_weighted" and covs_reg has shape [E, D, D], the exact minimizer is
      (sum_e alpha_e T_e C_e) (sum_e alpha_e C_e)^{-1}.
    """
    w_alpha = alpha.to(device=targets.device, dtype=torch.float32)
    w_alpha = w_alpha / w_alpha.sum().clamp(min=1e-12)
    return (targets.float() * w_alpha[:, None, None]).sum(dim=0)


def fit_base_and_whitened_deltas(
    weights: torch.Tensor,
    alpha: torch.Tensor,
    L: torch.Tensor,
    L_inv: torch.Tensor,
    rank: int,
    use_base: bool = True,
    svd_device: str = "cuda",
) -> tuple[torch.Tensor | None, list[torch.Tensor], list[torch.Tensor], dict[str, float]]:
    """Fit optional shared base + whitened low-rank deltas with optional alternating refinement."""
    dev = svd_device if (svd_device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    w_dev = weights.to(device=dev, dtype=torch.float32)
    alpha_dev = alpha.to(device=dev, dtype=torch.float32)
    alpha_dev = alpha_dev / alpha_dev.sum().clamp(min=1e-12)
    l_dev = L.to(device=dev, dtype=torch.float32)
    linv_dev = L_inv.to(device=dev, dtype=torch.float32)

    def _weighted_whitened_mse(
        base_t: torch.Tensor | None, a_list: list[torch.Tensor], b_list: list[torch.Tensor]
    ) -> float:
        recon = torch.stack([(b.to(dev) @ a.to(dev)) for a, b in zip(a_list, b_list)], dim=0)
        if base_t is not None:
            recon = recon + base_t.unsqueeze(0)
        diff = torch.matmul(w_dev - recon, l_dev)
        per_e = diff.pow(2).sum(dim=(1, 2))
        return float((per_e * alpha_dev).sum().item())

    if not use_base:
        a_list, b_list = batched_whitened_svd_per_expert(
            w_dev, l_dev, linv_dev, ranks=rank, svd_device=dev, balance_factors=True
        )
        err = _weighted_whitened_mse(None, a_list, b_list)
        return None, a_list, b_list, {"init_whitened_mse": err, "final_whitened_mse": err}

    base = solve_optimal_shared_base(w_dev, alpha_dev)
    a_list, b_list = batched_whitened_svd_per_expert(
        w_dev - base.unsqueeze(0), l_dev, linv_dev, ranks=rank, svd_device=dev, balance_factors=True
    )
    init_err = _weighted_whitened_mse(base, a_list, b_list)
    final_err = init_err

    for _ in range(max(0, 0)):
        deltas_hat = torch.stack([(b.to(dev) @ a.to(dev)) for a, b in zip(a_list, b_list)], dim=0)
        base_new = solve_optimal_shared_base(w_dev - deltas_hat, alpha_dev)
        a_new, b_new = batched_whitened_svd_per_expert(
            w_dev - base_new.unsqueeze(0),
            l_dev,
            linv_dev,
            ranks=rank,
            svd_device=dev,
            balance_factors=True,
        )
        new_err = _weighted_whitened_mse(base_new, a_new, b_new)
        if new_err <= final_err + 1e-12:
            base, a_list, b_list, final_err = base_new, a_new, b_new, new_err
        else:
            break

    return (
        base.cpu().contiguous(),
        a_list,
        b_list,
        {"init_whitened_mse": init_err, "final_whitened_mse": final_err},
    )


@torch.no_grad()
def compute_per_expert_hidden_stats(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    layer_cal: dict[str, Any],
    shrink_n: float = 64.0,
    w_gate_hat: torch.Tensor | None = None,
    w_up_hat: torch.Tensor | None = None,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute per-expert post-SwiGLU hidden covariances H_e^T H_e [E, d_ff, d_ff].

    If w_gate_hat and w_up_hat are supplied, computes:
      - covs_hat[e] = H_hat_e^T H_hat_e (covariance of the compressed SwiGLU activations)
      - cross_orig_hat[e] = H_orig_e^T H_hat_e (cross-covariance for closed-form W_down compensation)
    Otherwise computes covs[e] = H_orig_e^T H_orig_e and returns cross=None.
    """
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    e_count, d_ff, _ = w_gate.shape

    x_all = layer_cal["sample_inputs"].to(device=dev, dtype=torch.float32)  # [N, d_model]
    n_all = max(int(x_all.shape[0]), 1)
    idx = layer_cal["sample_topk_index"].to(device=dev, dtype=torch.long)  # [N, top_k]
    tw = layer_cal["sample_topk_weights"].to(device=dev, dtype=torch.float32)  # [N, top_k]

    wg_dev = w_gate.to(device=dev, dtype=torch.float32)
    wu_dev = w_up.to(device=dev, dtype=torch.float32)
    has_hat = w_gate_hat is not None and w_up_hat is not None
    wgh_dev = w_gate_hat.to(device=dev, dtype=torch.float32) if has_hat else None
    wuh_dev = w_up_hat.to(device=dev, dtype=torch.float32) if has_hat else None

    covs: list[torch.Tensor] = []
    crosses: list[torch.Tensor] = []

    for e in range(e_count):
        h_orig_all = F.silu(x_all @ wg_dev[e].T) * (x_all @ wu_dev[e].T)  # [N, d_ff]
        if has_hat:
            h_hat_all = F.silu(x_all @ wgh_dev[e].T) * (x_all @ wuh_dev[e].T)
        else:
            h_hat_all = h_orig_all

        hit_tok, hit_k = torch.where(idx == e)
        n_e = int(hit_tok.numel())

        cov_all = (h_hat_all.T @ h_hat_all) / float(n_all)
        cross_all = (h_orig_all.T @ h_hat_all) / float(n_all) if has_hat else None

        if n_e == 0:
            cov_e = cov_all
            cross_e = cross_all
        else:
            h_hat_r = h_hat_all[hit_tok]
            h_orig_r = h_orig_all[hit_tok] if has_hat else h_hat_r
            w_e = tw[hit_tok, hit_k]
            denom = w_e.pow(2).sum().clamp(min=1e-12)
            hhw = h_hat_r * w_e.unsqueeze(-1)
            cov_r = (hhw.T @ hhw) / denom
            if has_hat:
                how = h_orig_r * w_e.unsqueeze(-1)
                cross_r = (how.T @ hhw) / denom
            else:
                cross_r = None
            gamma = float(shrink_n) / (float(n_e) + float(shrink_n))
            cov_e = (1.0 - gamma) * cov_r + gamma * cov_all
            cross_e = ((1.0 - gamma) * cross_r + gamma * cross_all) if has_hat else None

        covs.append(0.5 * (cov_e + cov_e.T))
        if has_hat and cross_e is not None:
            crosses.append(cross_e)

    cov_stack = torch.stack(covs, dim=0)
    cross_stack = torch.stack(crosses, dim=0) if has_hat else None
    return cov_stack, cross_stack


def get_expert_importance(layer_cal: dict[str, Any], num_experts: int) -> torch.Tensor:
    if "router_weight_sum" in layer_cal:
        w = layer_cal["router_weight_sum"].float()
    elif "router_counts" in layer_cal:
        w = layer_cal["router_counts"].float()
    else:
        w = torch.ones(num_experts, dtype=torch.float32)
    if float(w.sum().item()) <= 1e-12:
        w = torch.ones(num_experts, dtype=torch.float32)
    return (w / w.sum()).contiguous()


def _reconstruct_full_weights(
    base: torch.Tensor | None,
    a_list: list[torch.Tensor],
    b_list: list[torch.Tensor],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Reconstruct effective bf16-quantized weights [E, out, in] for accurate H_hat computation."""
    mats = []
    base_q = base.to(dtype=dtype).float() if base is not None else None
    for a_e, b_e in zip(a_list, b_list):
        delta = b_e.to(dtype=dtype).float() @ a_e.to(dtype=dtype).float()
        mats.append(base_q + delta if base_q is not None else delta)
    return torch.stack(mats, dim=0)


def _compress_whitened(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    use_base: bool = True,
    damping: float = 1e-2,
    fused: bool = False,
    shrink_n: float = 64.0,
) -> dict[str, Any]:
    num_experts = model.config.num_local_experts
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    dtype = next(model.parameters()).dtype
    svd_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    d_damp = float(damping)

    resolved_rank = int(
        compute_rank_for_keep_ratio(
            target_keep_ratio,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_clusters=1,
            use_base=use_base,
            fused_gate_up=fused,
        )
    )

    gate_init_mse = 0.0
    gate_final_mse = 0.0
    down_init_mse = 0.0
    down_final_mse = 0.0

    for layer_idx, layer in enumerate(model.model.layers):
        layer_cal = calibration["layers"][layer_idx]
        alpha = get_expert_importance(layer_cal, num_experts)
        w_gate, w_up, w_down = extract_expert_weights(layer.block_sparse_moe.experts)
        w_gate_f = w_gate.float()
        w_up_f = w_up.float()
        w_down_f = w_down.float()
        cov_in = layer_cal["input_cov"].to(device=svd_device, dtype=torch.float32)
        L_in, L_in_inv = compute_cholesky_whitener(cov_in, damping_ratio=float(damping))
        L_in @ L_in.T

        # 2. Compress gate and up (fused or separate)
        if fused:
            w_gu_f = torch.cat([w_gate_f, w_up_f], dim=1)  # [E, 2*d_ff, d_model]
            base_gu_1, guA, guB, gu_stats = fit_base_and_whitened_deltas(
                w_gu_f,
                alpha=alpha,
                L=L_in,
                L_inv=L_in_inv,
                rank=resolved_rank,
                use_base=use_base,
                svd_device=svd_device,
            )
            gate_init_mse += gu_stats["init_whitened_mse"]
            gate_final_mse += gu_stats["final_whitened_mse"]
            base_gu = base_gu_1.unsqueeze(0) if base_gu_1 is not None else None
            w_gu_hat = _reconstruct_full_weights(base_gu_1, guA, guB, dtype=dtype)
            w_gate_hat = w_gu_hat[:, :intermediate_size, :]
            w_up_hat = w_gu_hat[:, intermediate_size:, :]
        else:
            base_g, gA, gB, g_stats = fit_base_and_whitened_deltas(
                w_gate_f,
                alpha=alpha,
                L=L_in,
                L_inv=L_in_inv,
                rank=resolved_rank,
                use_base=use_base,
                svd_device=svd_device,
            )
            base_u, uA, uB, u_stats = fit_base_and_whitened_deltas(
                w_up_f,
                alpha=alpha,
                L=L_in,
                L_inv=L_in_inv,
                rank=resolved_rank,
                use_base=use_base,
                svd_device=svd_device,
            )
            gate_init_mse += g_stats["init_whitened_mse"] + u_stats["init_whitened_mse"]
            gate_final_mse += g_stats["final_whitened_mse"] + u_stats["final_whitened_mse"]
            base_gu = (
                torch.cat([base_g, base_u], dim=0).unsqueeze(0)
                if (base_g is not None and base_u is not None)
                else None
            )
            w_gate_hat = _reconstruct_full_weights(base_g, gA, gB, dtype=dtype)
            w_up_hat = _reconstruct_full_weights(base_u, uA, uB, dtype=dtype)

        # 3. Per-expert post-SwiGLU hidden covariance whitening for W_down
        cov_h, cross_h = compute_per_expert_hidden_stats(
            w_gate_f,
            w_up_f,
            layer_cal=layer_cal,
            shrink_n=float(shrink_n),
            w_gate_hat=w_gate_hat,
            w_up_hat=w_up_hat,
            device=svd_device,
        )
        L_h, L_h_inv, cov_h_reg = compute_batched_cholesky_whitener(cov_h, damping_ratio=d_damp)
        w_down_target = w_down_f

        base_d, dA, dB, d_stats = fit_base_and_whitened_deltas(
            w_down_target,
            alpha=alpha,
            L=L_h,
            L_inv=L_h_inv,
            rank=resolved_rank,
            use_base=use_base,
            svd_device=svd_device,
        )
        down_init_mse += d_stats["init_whitened_mse"]
        down_final_mse += d_stats["final_whitened_mse"]
        base_down_t = base_d.unsqueeze(0) if base_d is not None else None

        # 4. Replace module in-place (frees original expert tensors)
        if fused:
            layer.block_sparse_moe.experts = FusedLowRankExperts(
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                base_gate_up=base_gu,
                base_down=base_down_t,
                cluster_ids=None,
                gu_A=guA,
                gu_B=guB,
                down_A=dA,
                down_B=dB,
                dtype=dtype,
            )
        else:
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

    n_layers = max(len(model.model.layers), 1)
    mode_tag = "fused" if fused else "sep"
    base_tag = "weighted_base" if use_base else "no_base"
    extra_tags = []
    extra_str = ("," + ",".join(extra_tags)) if extra_tags else ""

    return {
        "rank": resolved_rank,
        "use_base": use_base,
        "base_mode": "weighted" if use_base else "none",
        "fused": fused,
        "damping": float(damping),
        "down_damping": d_damp,
        "input_cov_mode": "layer",
        "down_cov_mode": "blend",
        "iter_base": 0,
        "use_compressed_h": True,
        "compensate_down": False,
        "shrink_n": float(shrink_n),
        "balance_factors": True,
        "mean_gate_up_init_whitened_mse": round(gate_init_mse / n_layers, 4),
        "mean_gate_up_final_whitened_mse": round(gate_final_mse / n_layers, 4),
        "mean_down_init_whitened_mse": round(down_init_mse / n_layers, 4),
        "mean_down_final_whitened_mse": round(down_final_mse / n_layers, 4),
        "notes": f"Whitened ({base_tag},{mode_tag},damp={damping:g},H=blend{extra_str}), r={resolved_rank}",
    }


@register_method("whitened_shared_svd")
def compress_whitened_shared(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    **kwargs,
) -> dict[str, Any]:
    return _compress_whitened(
        model,
        calibration,
        target_keep_ratio=target_keep_ratio,
        device=device,
        use_base=bool(kwargs.pop("use_base", True)),
        **kwargs,
    )


@register_method("whitened_direct_svd")
def compress_whitened_direct(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    **kwargs,
) -> dict[str, Any]:
    kwargs.pop("use_base", None)
    return _compress_whitened(
        model,
        calibration,
        target_keep_ratio=target_keep_ratio,
        device=device,
        use_base=False,
        **kwargs,
    )
