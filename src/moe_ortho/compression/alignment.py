"""Monomial (permutation plus diagonal scaling) and Procrustes alignment of experts before
shared-base SVD (Section 4, Table 3)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from moe_ortho.common import apply_expert_permutation, apply_swiglu_scaling, extract_expert_weights
from moe_ortho.compression.registry import register_method
from moe_ortho.layers import LowRankExperts
from moe_ortho.linalg import (
    batched_svd_low_rank,
    batched_whitened_svd_low_rank,
    compute_cholesky_whitener,
    compute_rank_for_keep_ratio,
)


def _solve_lsa_batch(score_matrices: np.ndarray, max_workers: int = 4) -> np.ndarray:
    """Solve E independent linear sum assignment problems maximizing score.

    Args:
      score_matrices: float32/float64 array of shape [E, d_ff, d_ff].
    Returns:
      perms: int64 array of shape [E, d_ff], where perms[e, j] = k means
             aligned neuron j receives original neuron k.
    """
    e_count, d_ff, _ = score_matrices.shape

    def _solve_one(idx: int) -> np.ndarray:
        _, col_ind = linear_sum_assignment(-score_matrices[idx])
        return col_ind.astype(np.int64)

    if max_workers <= 1 or e_count <= 2 or d_ff <= 32:
        return np.stack([_solve_one(i) for i in range(e_count)], axis=0)

    with ThreadPoolExecutor(max_workers=min(max_workers, e_count)) as pool:
        results = list(pool.map(_solve_one, range(e_count)))
    return np.stack(results, axis=0)


def equalize_swiglu_norms(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    min_scale: float = 0.1,
    max_scale: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply exact zero-loss SwiGLU norm equalization across all experts.

    For each expert e and hidden neuron j, rescales:
      w_up[e, j, :] <- s * w_up[e, j, :]
      w_down[e, :, j] <- (1 / s) * w_down[e, :, j]
    with s = sqrt(||w_down[e, :, j]||_2 / ||w_up[e, j, :]||_2), clamped to
    [min_scale, max_scale]. This maps any prior positive SwiGLU scaling gauge
    into a canonical balanced gauge while preserving exact forward output.
    """
    wg = w_gate.float().clone()
    wu = w_up.float().clone()
    wd = w_down.float().clone()
    e_count = wg.shape[0]

    for e in range(e_count):
        u_norm = wu[e].norm(dim=1)  # [d_ff]
        d_norm = wd[e].norm(dim=0)  # [d_ff]
        valid = (u_norm > 1e-8) & (d_norm > 1e-8)
        ratio = torch.where(valid, d_norm / u_norm.clamp(min=1e-8), torch.ones_like(u_norm))
        scale = torch.sqrt(ratio).clamp(min=min_scale, max=max_scale)
        wg[e], wu[e], wd[e] = apply_swiglu_scaling(wg[e], wu[e], wd[e], scale)

    return wg, wu, wd


def solve_optimal_swiglu_scale(
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    base_up: torch.Tensor,
    base_down: torch.Tensor,
    L_in: torch.Tensor | None = None,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    allow_sign_flip: bool = True,
) -> torch.Tensor:
    """Solve for per-neuron exact SwiGLU diagonal scales minimizing delta norm to base.

    Minimizes for each expert e and neuron j:
      alpha_u * ||s * u_eff[e,j] - b_u_eff[j]||^2 + alpha_d * ||(1/s) * v[e,j] - b_d[j]||^2
    over |s| in [min_scale, max_scale] (and sign in {+1, -1} if allow_sign_flip).

    Returns:
      scales: float32 tensor of shape [E, d_ff], guaranteed non-zero and finite.
    """
    dev = w_up.device
    if L_in is not None:
        l_dev = L_in.to(device=dev, dtype=torch.float32)
        u_eff = torch.matmul(w_up, l_dev)  # [E, d_ff, d_model]
        bu_eff = torch.matmul(base_up, l_dev)  # [d_ff, d_model]
    else:
        u_eff = w_up
        bu_eff = base_up

    # Normalize relative weighting between up and down terms when L_in changes scale
    if L_in is not None:
        alpha_u = 1.0 / (u_eff.pow(2).sum(dim=-1).mean().clamp(min=1e-8))
        alpha_d = 1.0 / (w_down.pow(2).sum(dim=1).mean().clamp(min=1e-8))
    else:
        alpha_u = 1.0
        alpha_d = 1.0

    # Coefficients for f(s) = a * s^2 - 2*p * s + c * s^{-2} - 2*q * s^{-1}
    a = alpha_u * u_eff.pow(2).sum(dim=-1)  # [E, d_ff]
    p = alpha_u * (u_eff * bu_eff.unsqueeze(0)).sum(dim=-1)  # [E, d_ff]
    c = alpha_d * w_down.pow(2).sum(dim=1)  # [E, d_ff]
    q = alpha_d * (w_down * base_down.unsqueeze(0)).sum(dim=1)  # [E, d_ff]

    # Dense log-spaced positive grid + explicit inclusion of 1.0 for guaranteed monotonicity
    log_grid = torch.linspace(
        float(np.log(min_scale)), float(np.log(max_scale)), 41, device=dev, dtype=torch.float32
    )
    pos_grid = torch.unique(
        torch.cat([torch.exp(log_grid), torch.ones(1, device=dev, dtype=torch.float32)])
    )
    if allow_sign_flip:
        grid = torch.cat([pos_grid, -pos_grid], dim=0)  # [G]
    else:
        grid = pos_grid

    s = grid.view(1, 1, -1)  # [1, 1, G]
    inv_s = 1.0 / s
    # Objective values [E, d_ff, G]
    obj = (
        a.unsqueeze(-1) * (s * s)
        - 2.0 * p.unsqueeze(-1) * s
        + c.unsqueeze(-1) * (inv_s * inv_s)
        - 2.0 * q.unsqueeze(-1) * inv_s
    )
    best_idx = obj.argmin(dim=-1)  # [E, d_ff]
    best_s = grid[best_idx]  # [E, d_ff]

    # Local Newton refinement around best_s on its sign branch, safeguarded by objective check
    sign_branch = torch.sign(best_s)
    r = best_s.abs().clone()
    p_eff = p * sign_branch
    q_eff = q * sign_branch
    best_obj = a * r * r - 2.0 * p_eff * r + c / (r * r) - 2.0 * q_eff / r

    for _ in range(4):
        inv_r = 1.0 / r
        inv_r2 = inv_r * inv_r
        inv_r3 = inv_r2 * inv_r
        inv_r4 = inv_r2 * inv_r2
        grad = 2.0 * a * r - 2.0 * p_eff - 2.0 * c * inv_r3 + 2.0 * q_eff * inv_r2
        hess = 2.0 * a + 6.0 * c * inv_r4 - 4.0 * q_eff * inv_r3
        step = torch.where(hess > 1e-8, grad / hess.clamp(min=1e-8), torch.zeros_like(grad))
        r_new = (r - step.clamp(-0.5 * r, 0.5 * r)).clamp(min=min_scale, max=max_scale)
        obj_new = (
            a * r_new * r_new - 2.0 * p_eff * r_new + c / (r_new * r_new) - 2.0 * q_eff / r_new
        )
        improve = obj_new < best_obj
        r = torch.where(improve, r_new, r)
        best_obj = torch.where(improve, obj_new, best_obj)

    final_s = sign_branch * r
    # Guard against dead neurons
    dead = (a < 1e-10) | (c < 1e-10)
    final_s = torch.where(dead, torch.ones_like(final_s), final_s)
    return final_s


def _compute_base(
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    expert_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if expert_weights is None:
        return wg.mean(dim=0), wu.mean(dim=0), wd.mean(dim=0)
    w = expert_weights.to(device=wg.device, dtype=torch.float32)
    w = w / w.sum().clamp(min=1e-8)
    bg = (wg * w[:, None, None]).sum(dim=0)
    bu = (wu * w[:, None, None]).sum(dim=0)
    bd = (wd * w[:, None, None]).sum(dim=0)
    return bg, bu, bd


def align_experts_permutation(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    match_mode: str = "weight",
    scale_mode: str = "proto_optimal",
    sample_inputs: torch.Tensor | None = None,
    L_in: torch.Tensor | None = None,
    router_counts: torch.Tensor | None = None,
    base_weighting: str = "uniform",
    num_iters: int = 3,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    compute_device: str = "cpu",
    lsa_workers: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Align E SwiGLU experts using exact neuron permutations and SwiGLU diagonal scaling.

    Args:
      w_gate: [E, d_ff, d_model]
      w_up:   [E, d_ff, d_model]
      w_down: [E, d_model, d_ff]
      match_mode:
        - "none": no neuron permutation
        - "weight": match stacked [W_gate, W_up, W_down^T] rows via Hungarian assignment
        - "activation": match post-SwiGLU hidden activations on sample_inputs
        - "whitened": match input-whitened [W_gate @ L, W_up @ L] + scaled W_down^T
      scale_mode:
        - "none": no SwiGLU diagonal scaling or sign flips
        - "equalize": positive norm equalization only (no sign flip)
        - "equalize_sign": norm equalization + joint optimal linear-branch sign flip
        - "proto_optimal": equalize_sign + prototype-optimal continuous diagonal scaling
      sample_inputs: [N, d_model] calibration inputs (required for match_mode="activation")
      L_in: [d_model, d_model] Cholesky whitener (required for match_mode="whitened")
      router_counts: [E] counts/weights for anchor selection (and base_weighting="router")
      base_weighting: "uniform" or "router"
      num_iters: number of iterative prototype alignment passes

    Returns:
      (wg_aligned, wu_aligned, wd_aligned, info_dict) on CPU float32.
    """
    if match_mode not in ("none", "weight", "activation", "whitened"):
        raise ValueError(f"Unknown match_mode: {match_mode}")
    if scale_mode not in ("none", "equalize", "equalize_sign", "proto_optimal"):
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    dev = (
        compute_device
        if (compute_device.startswith("cuda") and torch.cuda.is_available())
        else "cpu"
    )
    wg0 = w_gate.float().clone()
    wu0 = w_up.float().clone()
    wd0 = w_down.float().clone()
    e_count, d_ff, _ = wg0.shape

    use_equalize = scale_mode in ("equalize", "equalize_sign", "proto_optimal")
    allow_sign_flip = scale_mode in ("equalize_sign", "proto_optimal")

    # Step 1: Canonical SwiGLU norm equalization (exact zero-loss)
    if use_equalize:
        wg_work, wu_work, wd_work = equalize_swiglu_norms(
            wg0, wu0, wd0, min_scale=min(0.1, min_scale), max_scale=max(10.0, max_scale)
        )
    else:
        wg_work, wu_work, wd_work = wg0.clone(), wu0.clone(), wd0.clone()

    wg_dev = wg_work.to(dev)
    wu_dev = wu_work.to(dev)
    wd_dev = wd_work.to(dev)

    anchor = int(router_counts.argmax().item()) if router_counts is not None else 0
    exp_weights = (
        router_counts.float().to(dev)
        if (base_weighting == "router" and router_counts is not None)
        else None
    )

    wg_al = wg_dev.clone()
    wu_al = wu_dev.clone()
    wd_al = wd_dev.clone()

    perms_final = torch.arange(d_ff, dtype=torch.long).unsqueeze(0).repeat(e_count, 1)
    signs_final = torch.ones((e_count, d_ff), dtype=torch.float32)

    # Step 2: Iterative Hungarian permutation (+ optional SwiGLU sign) matching
    if match_mode == "weight":
        bg, bu, bd = wg_dev[anchor].clone(), wu_dev[anchor].clone(), wd_dev[anchor].clone()
        for _ in range(max(1, num_iters)):
            # Batched score matrices: [E, d_ff, d_ff]
            cross_g = torch.einsum("fd,ekd->efk", bg, wg_dev)
            cross_lin = torch.einsum("fd,ekd->efk", bu, wu_dev) + torch.einsum(
                "df,edk->efk", bd, wd_dev
            )
            score = cross_g + (cross_lin.abs() if allow_sign_flip else cross_lin)
            perms_np = _solve_lsa_batch(score.detach().cpu().numpy(), max_workers=lsa_workers)
            perms_t = torch.from_numpy(perms_np).to(dev)

            row_idx = torch.arange(d_ff, device=dev)
            for e in range(e_count):
                p = perms_t[e]
                wg_e, wu_e, wd_e = apply_expert_permutation(wg_dev[e], wu_dev[e], wd_dev[e], p)
                if allow_sign_flip:
                    s = torch.where(cross_lin[e, row_idx, p] >= 0.0, 1.0, -1.0)
                    wg_e, wu_e, wd_e = apply_swiglu_scaling(wg_e, wu_e, wd_e, s)
                    signs_final[e] = s.cpu()
                wg_al[e], wu_al[e], wd_al[e] = wg_e, wu_e, wd_e
            perms_final = perms_t.cpu()
            bg, bu, bd = _compute_base(wg_al, wu_al, wd_al, exp_weights)

    elif match_mode == "whitened":
        if L_in is None:
            raise ValueError("L_in is required for match_mode='whitened'")
        l_dev = L_in.to(device=dev, dtype=torch.float32)
        wgL = torch.matmul(wg_dev, l_dev)
        wuL = torch.matmul(wu_dev, l_dev)
        # Balance W_down energy to match whitened gate/up energy
        w_scale_sq = (
            (wgL.pow(2).sum() + wuL.pow(2).sum()) / (2.0 * wd_dev.pow(2).sum().clamp(min=1e-8))
        ).item()

        bgL, buL, bd = wgL[anchor].clone(), wuL[anchor].clone(), wd_dev[anchor].clone()
        for _ in range(max(1, num_iters)):
            cross_g = torch.einsum("fd,ekd->efk", bgL, wgL)
            cross_lin = torch.einsum("fd,ekd->efk", buL, wuL) + w_scale_sq * torch.einsum(
                "df,edk->efk", bd, wd_dev
            )
            score = cross_g + (cross_lin.abs() if allow_sign_flip else cross_lin)
            perms_np = _solve_lsa_batch(score.detach().cpu().numpy(), max_workers=lsa_workers)
            perms_t = torch.from_numpy(perms_np).to(dev)

            row_idx = torch.arange(d_ff, device=dev)
            for e in range(e_count):
                p = perms_t[e]
                wg_e, wu_e, wd_e = apply_expert_permutation(wg_dev[e], wu_dev[e], wd_dev[e], p)
                if allow_sign_flip:
                    s = torch.where(cross_lin[e, row_idx, p] >= 0.0, 1.0, -1.0)
                    wg_e, wu_e, wd_e = apply_swiglu_scaling(wg_e, wu_e, wd_e, s)
                    signs_final[e] = s.cpu()
                wg_al[e], wu_al[e], wd_al[e] = wg_e, wu_e, wd_e
            perms_final = perms_t.cpu()
            bg, bu, bd = _compute_base(wg_al, wu_al, wd_al, exp_weights)
            bgL = torch.matmul(bg, l_dev)
            buL = torch.matmul(bu, l_dev)

    elif match_mode == "activation":
        if sample_inputs is None:
            raise ValueError("sample_inputs is required for match_mode='activation'")
        x = sample_inputs.to(device=dev, dtype=torch.float32)  # [N, d_model]
        # Compute post-SwiGLU hidden activations H_e = SiLU(X W_g^T) * (X W_u^T): [E, N, d_ff]
        gate_act = F.silu(torch.matmul(x.unsqueeze(0), wg_dev.transpose(1, 2)))
        up_act = torch.matmul(x.unsqueeze(0), wu_dev.transpose(1, 2))
        h_all = gate_act * up_act  # [E, N, d_ff]

        # Center and normalize per neuron across N tokens (Pearson correlation features)
        h_c = h_all - h_all.mean(dim=1, keepdim=True)
        h_n = h_c / h_c.norm(dim=1, keepdim=True).clamp(min=1e-8)

        # Also normalize gate activations (not sign-flippable) as a tie-breaker / disambiguator
        g_c = gate_act - gate_act.mean(dim=1, keepdim=True)
        g_n = g_c / g_c.norm(dim=1, keepdim=True).clamp(min=1e-8)

        h_ref = h_n[anchor].clone()  # [N, d_ff]
        g_ref = g_n[anchor].clone()  # [N, d_ff]
        h_al = h_n.clone()
        g_al = g_n.clone()

        for _ in range(max(1, num_iters)):
            # Correlation matrices [E, d_ff, d_ff]: entry (e, j, k) = corr(ref[:, j], exp_e[:, k])
            corr_h = torch.einsum("nf,enk->efk", h_ref, h_n)
            corr_g = torch.einsum("nf,enk->efk", g_ref, g_n)
            score = (corr_h.abs() if allow_sign_flip else corr_h) + 0.25 * corr_g
            perms_np = _solve_lsa_batch(score.detach().cpu().numpy(), max_workers=lsa_workers)
            perms_t = torch.from_numpy(perms_np).to(dev)

            row_idx = torch.arange(d_ff, device=dev)
            for e in range(e_count):
                p = perms_t[e]
                wg_e, wu_e, wd_e = apply_expert_permutation(wg_dev[e], wu_dev[e], wd_dev[e], p)
                if allow_sign_flip:
                    s = torch.where(corr_h[e, row_idx, p] >= 0.0, 1.0, -1.0)
                    wg_e, wu_e, wd_e = apply_swiglu_scaling(wg_e, wu_e, wd_e, s)
                    h_al[e] = h_n[e][:, p] * s.unsqueeze(0)
                    signs_final[e] = s.cpu()
                else:
                    h_al[e] = h_n[e][:, p]
                g_al[e] = g_n[e][:, p]
                wg_al[e], wu_al[e], wd_al[e] = wg_e, wu_e, wd_e
            perms_final = perms_t.cpu()

            if exp_weights is not None:
                w = exp_weights / exp_weights.sum().clamp(min=1e-8)
                h_ref = (h_al * w[:, None, None]).sum(dim=0)
                g_ref = (g_al * w[:, None, None]).sum(dim=0)
            else:
                h_ref = h_al.mean(dim=0)
                g_ref = g_al.mean(dim=0)
            h_ref = h_ref / h_ref.norm(dim=0, keepdim=True).clamp(min=1e-8)
            g_ref = g_ref / g_ref.norm(dim=0, keepdim=True).clamp(min=1e-8)

    # Step 3: Prototype-optimal continuous SwiGLU diagonal scaling (exact zero-loss)
    scale_stats = {"min": 1.0, "max": 1.0, "sign_flips": 0}
    if scale_mode == "proto_optimal":
        l_for_scale = L_in if (match_mode == "whitened" and L_in is not None) else None
        for _ in range(2):
            _, bu, bd = _compute_base(wg_al, wu_al, wd_al, exp_weights)
            scales = solve_optimal_swiglu_scale(
                wu_al,
                wd_al,
                bu,
                bd,
                L_in=l_for_scale,
                min_scale=min_scale,
                max_scale=max_scale,
                allow_sign_flip=True,
            )
            for e in range(e_count):
                wg_al[e], wu_al[e], wd_al[e] = apply_swiglu_scaling(
                    wg_al[e], wu_al[e], wd_al[e], scales[e]
                )
            scale_stats = {
                "min": round(float(scales.abs().min().item()), 4),
                "max": round(float(scales.abs().max().item()), 4),
                "sign_flips": int((scales < 0).sum().item()),
            }

    info = {
        "anchor": anchor,
        "perms": perms_final,
        "signs": signs_final,
        "scale_stats": scale_stats,
    }
    return wg_al.cpu(), wu_al.cpu(), wd_al.cpu(), info


def align_experts_procrustes(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    router_counts: torch.Tensor | None = None,
    num_iters: int = 3,
    compute_device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Align expert hidden spaces via unconstrained orthogonal Procrustes rotations Q_e in O(d_ff).

    For each expert e, finds Q_e = argmin_{Q^T Q = I} ||Q Z_e - Z_ref||_F^2 where
    Z_e = [W_gate, W_up, W_down^T] (or [W_up, W_down^T] if rotate_linear_only=True).
    Applies:
      W_gate' = Q_e W_gate  (unless rotate_linear_only=True)
      W_up'   = Q_e W_up
      W_down' = W_down Q_e^T
    Note: Because SiLU and elementwise multiplication do NOT commute with dense
    orthogonal matrices Q_e, this dramatically shrinks weight deltas while
    introducing severe pre-SVD nonlinearity error.
    """
    dev = (
        compute_device
        if (compute_device.startswith("cuda") and torch.cuda.is_available())
        else "cpu"
    )
    wg = w_gate.to(device=dev, dtype=torch.float32).clone()
    wu = w_up.to(device=dev, dtype=torch.float32).clone()
    wd = w_down.to(device=dev, dtype=torch.float32).clone()
    wg.shape[0]
    anchor = int(router_counts.argmax().item()) if router_counts is not None else 0
    z_orig = torch.cat([wg, wu, wd.transpose(1, 2)], dim=2)  # [E, d_ff, 3*d_model]

    z_ref = z_orig[anchor].clone()
    wg_al, wu_al, wd_al = wg.clone(), wu.clone(), wd.clone()
    q_orth_err = 0.0

    for _ in range(max(1, num_iters)):
        # C_e = Z_ref @ Z_e^T: [E, d_ff, d_ff]
        c_batch = torch.matmul(z_ref.unsqueeze(0), z_orig.transpose(1, 2))
        u, _, vh = torch.linalg.svd(c_batch, full_matrices=False)
        q_batch = torch.bmm(u, vh)  # [E, d_ff, d_ff] orthogonal
        wg_al = torch.bmm(q_batch, wg)
        wu_al = torch.bmm(q_batch, wu)
        wd_al = torch.bmm(wd, q_batch.transpose(1, 2))
        z_al = torch.cat([wg_al, wu_al, wd_al.transpose(1, 2)], dim=2)
        z_ref = z_al.mean(dim=0)

        eye = torch.eye(q_batch.shape[1], device=dev, dtype=torch.float32).unsqueeze(0)
        q_orth_err = float((torch.bmm(q_batch, q_batch.transpose(1, 2)) - eye).abs().max().item())

    return (
        wg_al.cpu(),
        wu_al.cpu(),
        wd_al.cpu(),
        {
            "anchor": anchor,
            "rotate_linear_only": False,
            "max_orthogonality_err": q_orth_err,
        },
    )


def eval_experts_on_samples(
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Compute all E experts' outputs on x [N, d_model] -> [E, N, d_model]."""
    gate = F.silu(torch.matmul(x.unsqueeze(0), wg.transpose(1, 2)))
    up = torch.matmul(x.unsqueeze(0), wu.transpose(1, 2))
    h = gate * up  # [E, N, d_ff]
    return torch.matmul(h, wd.transpose(1, 2))  # [E, N, d_model]


def batched_down_whitened_svd(
    delta_down: torch.Tensor,
    wg_aligned: torch.Tensor,
    wu_aligned: torch.Tensor,
    sample_inputs: torch.Tensor,
    sample_topk_index: torch.Tensor | None,
    rank: int,
    svd_device: str,
    damping_ratio: float = 0.05,
    shrinkage: float = 0.20,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Per-expert hidden-activation-whitened SVD for W_down deltas.

    Uses post-SwiGLU hidden activations H_e = SiLU(X W_g^T) * (X W_u^T) on
    sample_inputs, upweighting tokens actually routed to expert e and shrinking
    lightly toward the layer-mean aligned hidden covariance for rock-solid
    conditioning.
    """
    dev = svd_device if (svd_device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    e_count, d_model, d_ff = delta_down.shape
    x = sample_inputs.to(device=dev, dtype=torch.float32)  # [N, d_model]
    wg = wg_aligned.to(device=dev, dtype=torch.float32)
    wu = wu_aligned.to(device=dev, dtype=torch.float32)

    h_all = F.silu(torch.matmul(x.unsqueeze(0), wg.transpose(1, 2))) * torch.matmul(
        x.unsqueeze(0), wu.transpose(1, 2)
    )  # [E, N, d_ff]

    n_tok = x.shape[0]
    if sample_topk_index is not None:
        topk = sample_topk_index.to(device=dev, dtype=torch.long)  # [N, k]
        # Token weight = 1.0 for all tokens + 3.0 bonus when actually routed to expert e
        routed = torch.zeros((e_count, n_tok), device=dev, dtype=torch.float32)
        for k_pos in range(topk.shape[1]):
            routed.scatter_add_(0, topk[:, k_pos].unsqueeze(0), torch.ones((1, n_tok), device=dev))
        tok_w = 1.0 + 3.0 * (routed > 0).float()  # [E, N]
        tok_w = tok_w / tok_w.sum(dim=1, keepdim=True).clamp(min=1e-8)
    else:
        tok_w = torch.full((e_count, n_tok), 1.0 / max(n_tok, 1), device=dev, dtype=torch.float32)

    # C_e = H_e^T diag(w_e) H_e: [E, d_ff, d_ff]
    h_weighted = h_all * tok_w.unsqueeze(-1)
    c_per_exp = torch.bmm(h_weighted.transpose(1, 2), h_all)
    c_per_exp = 0.5 * (c_per_exp + c_per_exp.transpose(1, 2))
    c_mean = c_per_exp.mean(dim=0, keepdim=True)
    c_shrunk = (1.0 - shrinkage) * c_per_exp + shrinkage * c_mean

    diag_mean = c_shrunk.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-6)  # [E]
    eye = torch.eye(d_ff, device=dev, dtype=torch.float32).unsqueeze(0)

    damp = damping_ratio * diag_mean
    l_batch = None
    for _ in range(6):
        try:
            l_batch = torch.linalg.cholesky(c_shrunk + damp[:, None, None] * eye)
            break
        except RuntimeError:
            damp = damp * 10.0

    if l_batch is None:
        # Fallback to shared mean whitener
        l_single, l_inv_single = compute_cholesky_whitener(c_mean[0], damping_ratio=damping_ratio)
        return batched_whitened_svd_low_rank(
            delta_down, l_single, l_inv_single, rank, svd_device=dev
        )

    eye_batch = eye.expand(e_count, -1, -1)
    l_inv_batch = torch.linalg.solve_triangular(l_batch, eye_batch, upper=False)

    dd_dev = delta_down.to(device=dev, dtype=torch.float32)
    dd_white = torch.bmm(dd_dev, l_batch)
    a_w_list, b_list = batched_svd_low_rank(dd_white, ranks=rank, svd_device=dev)
    a_list = [
        (a_w.to(dev) @ l_inv_batch[e]).cpu().contiguous() if a_w.shape[0] > 0 else a_w
        for e, a_w in enumerate(a_w_list)
    ]
    return a_list, b_list


def _compute_svd_tail_energy_ratio(
    mats: torch.Tensor,
    rank: int,
    denom_sq: float,
    svd_device: str,
) -> float:
    """Compute ||M - M_r||_F^2 / denom_sq for a stack of matrices [E, out, in]."""
    dev = svd_device if (svd_device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    m = mats.to(device=dev, dtype=torch.float32)
    e_count, out_dim, in_dim = m.shape
    max_r = min(rank, min(out_dim, in_dim))
    if out_dim <= in_dim:
        gram = torch.bmm(m, m.transpose(1, 2))
    else:
        gram = torch.bmm(m.transpose(1, 2), m)
    evals = torch.linalg.eigvalsh(gram).clamp(min=0.0)  # ascending [E, min_dim]
    if max_r >= evals.shape[1]:
        tail_sq = 0.0
    else:
        tail_sq = float(evals[:, : evals.shape[1] - max_r].sum().item())
    return tail_sq / max(denom_sq, 1e-12)


def _compress_aligned_experts(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float,
    device: str,
    align_kind: str,
    match_mode: str = "weight",
    scale_mode: str = "proto_optimal",
    whitened: bool = False,
    base_weighting: str = "uniform",
    num_iters: int = 3,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    damping_ratio: float = 1e-2,
) -> dict[str, Any]:
    num_experts = model.config.num_local_experts
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    dtype = next(model.parameters()).dtype
    svd_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    rank = compute_rank_for_keep_ratio(
        target_keep_ratio,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_clusters=1,
        use_base=True,
        fused_gate_up=False,
    )

    # Diagnostic accumulators across all layers
    iso_before_list: list[float] = []
    iso_after_list: list[float] = []
    white_before_list: list[float] = []
    white_after_list: list[float] = []
    iso_tail_before_list: list[float] = []
    iso_tail_after_list: list[float] = []
    white_tail_before_list: list[float] = []
    white_tail_after_list: list[float] = []
    pre_svd_out_err_list: list[float] = []
    post_svd_out_err_list: list[float] = []

    layers_cal = calibration.get("layers", []) if calibration else []

    for layer_idx, layer in enumerate(model.model.layers):
        wg_raw, wu_raw, wd_raw = extract_expert_weights(layer.block_sparse_moe.experts)
        wg0, wu0, wd0 = wg_raw.float(), wu_raw.float(), wd_raw.float()

        cal_l = layers_cal[layer_idx] if layer_idx < len(layers_cal) else {}
        router_counts = cal_l.get("router_weight_sum", cal_l.get("router_counts", None))
        sample_inputs = cal_l.get("sample_inputs", None)
        sample_topk_index = cal_l.get("sample_topk_index", None)
        input_cov = cal_l.get("input_cov", None)

        L_in, L_in_inv = (None, None)
        if input_cov is not None:
            L_in, L_in_inv = compute_cholesky_whitener(input_cov, damping_ratio=damping_ratio)

        # Measure pre-alignment ("before") diagnostics on GPU/CPU
        orig_iso_sq = float((wg0.pow(2).sum() + wu0.pow(2).sum() + wd0.pow(2).sum()).item())
        exp_w_cpu = (
            router_counts.float()
            if (base_weighting == "router" and router_counts is not None)
            else None
        )
        bg0, bu0, bd0 = _compute_base(wg0, wu0, wd0, exp_w_cpu)
        dg0, du0, dd0 = wg0 - bg0.unsqueeze(0), wu0 - bu0.unsqueeze(0), wd0 - bd0.unsqueeze(0)
        unaligned_iso_sq = float((dg0.pow(2).sum() + du0.pow(2).sum() + dd0.pow(2).sum()).item())
        iso_before_list.append(float(np.sqrt(unaligned_iso_sq / max(orig_iso_sq, 1e-12))))

        # Run alignment
        if align_kind == "perm":
            wg_al, wu_al, wd_al, _ = align_experts_permutation(
                wg0,
                wu0,
                wd0,
                match_mode=match_mode,
                scale_mode=scale_mode,
                sample_inputs=sample_inputs,
                L_in=L_in,
                router_counts=router_counts,
                base_weighting=base_weighting,
                num_iters=num_iters,
                min_scale=min_scale,
                max_scale=max_scale,
                compute_device=svd_device,
            )
        elif align_kind == "procrustes":
            wg_al, wu_al, wd_al, _ = align_experts_procrustes(
                wg0,
                wu0,
                wd0,
                router_counts=router_counts,
                num_iters=num_iters,
                compute_device=svd_device,
            )
        else:
            raise ValueError(f"Unknown align_kind: {align_kind}")

        # Compute aligned base & deltas
        bg, bu, bd = _compute_base(wg_al, wu_al, wd_al, exp_w_cpu)
        dg = wg_al - bg.unsqueeze(0)
        du = wu_al - bu.unsqueeze(0)
        dd = wd_al - bd.unsqueeze(0)

        aligned_iso_sq = float((dg.pow(2).sum() + du.pow(2).sum() + dd.pow(2).sum()).item())
        iso_after_list.append(float(np.sqrt(aligned_iso_sq / max(orig_iso_sq, 1e-12))))

        # Isotropic SVD tail lost (relative to orig_iso_sq) on gate+up+down
        t_iso_before = (
            _compute_svd_tail_energy_ratio(dg0, rank, orig_iso_sq, svd_device)
            + _compute_svd_tail_energy_ratio(du0, rank, orig_iso_sq, svd_device)
            + _compute_svd_tail_energy_ratio(dd0, rank, orig_iso_sq, svd_device)
        )
        t_iso_after = (
            _compute_svd_tail_energy_ratio(dg, rank, orig_iso_sq, svd_device)
            + _compute_svd_tail_energy_ratio(du, rank, orig_iso_sq, svd_device)
            + _compute_svd_tail_energy_ratio(dd, rank, orig_iso_sq, svd_device)
        )
        iso_tail_before_list.append(t_iso_before)
        iso_tail_after_list.append(t_iso_after)

        # Whitened gate+up diagnostics when input_cov is available
        if L_in is not None:
            l_dev = L_in.to(device=svd_device, dtype=torch.float32)
            wg0_L = torch.matmul(wg0.to(svd_device), l_dev)
            wu0_L = torch.matmul(wu0.to(svd_device), l_dev)
            orig_w_sq = float((wg0_L.pow(2).sum() + wu0_L.pow(2).sum()).item())

            dg0_L = torch.matmul(dg0.to(svd_device), l_dev)
            du0_L = torch.matmul(du0.to(svd_device), l_dev)
            w_before_sq = float((dg0_L.pow(2).sum() + du0_L.pow(2).sum()).item())
            white_before_list.append(float(np.sqrt(w_before_sq / max(orig_w_sq, 1e-12))))

            dg_L = torch.matmul(dg.to(svd_device), l_dev)
            du_L = torch.matmul(du.to(svd_device), l_dev)
            w_after_sq = float((dg_L.pow(2).sum() + du_L.pow(2).sum()).item())
            white_after_list.append(float(np.sqrt(w_after_sq / max(orig_w_sq, 1e-12))))

            wt_before = _compute_svd_tail_energy_ratio(
                dg0_L, rank, orig_w_sq, svd_device
            ) + _compute_svd_tail_energy_ratio(du0_L, rank, orig_w_sq, svd_device)
            wt_after = _compute_svd_tail_energy_ratio(
                dg_L, rank, orig_w_sq, svd_device
            ) + _compute_svd_tail_energy_ratio(du_L, rank, orig_w_sq, svd_device)
            white_tail_before_list.append(wt_before)
            white_tail_after_list.append(wt_after)

        # Low-rank SVD of deltas
        if whitened and L_in is not None and L_in_inv is not None:
            gA, gB = batched_whitened_svd_low_rank(dg, L_in, L_in_inv, rank, svd_device)
            uA, uB = batched_whitened_svd_low_rank(du, L_in, L_in_inv, rank, svd_device)
            if sample_inputs is not None:
                dA, dB = batched_down_whitened_svd(
                    dd,
                    wg_al,
                    wu_al,
                    sample_inputs=sample_inputs,
                    sample_topk_index=sample_topk_index,
                    rank=rank,
                    svd_device=svd_device,
                )
            else:
                dA, dB = batched_svd_low_rank(dd, rank, svd_device)
        else:
            gA, gB = batched_svd_low_rank(dg, rank, svd_device)
            uA, uB = batched_svd_low_rank(du, rank, svd_device)
            dA, dB = batched_svd_low_rank(dd, rank, svd_device)

        # Pre-SVD and post-SVD functional output error on sample_inputs (subset of 128 tokens for speed)
        if sample_inputs is not None:
            x_probe = sample_inputs[:128].to(device=svd_device, dtype=torch.float32)
            y_orig = eval_experts_on_samples(
                wg0.to(svd_device), wu0.to(svd_device), wd0.to(svd_device), x_probe
            )
            y_norm = float(y_orig.norm().item())
            y_al = eval_experts_on_samples(
                wg_al.to(svd_device), wu_al.to(svd_device), wd_al.to(svd_device), x_probe
            )
            pre_svd_out_err_list.append(float((y_al - y_orig).norm().item()) / max(y_norm, 1e-12))

            wg_hat = bg.to(svd_device).unsqueeze(0) + torch.bmm(
                torch.stack(gB, dim=0).to(svd_device), torch.stack(gA, dim=0).to(svd_device)
            )
            wu_hat = bu.to(svd_device).unsqueeze(0) + torch.bmm(
                torch.stack(uB, dim=0).to(svd_device), torch.stack(uA, dim=0).to(svd_device)
            )
            wd_hat = bd.to(svd_device).unsqueeze(0) + torch.bmm(
                torch.stack(dB, dim=0).to(svd_device), torch.stack(dA, dim=0).to(svd_device)
            )
            y_hat = eval_experts_on_samples(wg_hat, wu_hat, wd_hat, x_probe)
            post_svd_out_err_list.append(float((y_hat - y_orig).norm().item()) / max(y_norm, 1e-12))

        base_gu = torch.cat([bg, bu], dim=0).unsqueeze(0)
        base_down_t = bd.unsqueeze(0)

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

    def _mean(xs: list[float]) -> float | None:
        return round(float(np.mean(xs)), 6) if xs else None

    diag = {
        "iso_delta_ratio_before": _mean(iso_before_list),
        "iso_delta_ratio_after": _mean(iso_after_list),
        "whitened_delta_ratio_before": _mean(white_before_list),
        "whitened_delta_ratio_after": _mean(white_after_list),
        "iso_tail_energy_before": _mean(iso_tail_before_list),
        "iso_tail_energy_after": _mean(iso_tail_after_list),
        "whitened_tail_energy_before": _mean(white_tail_before_list),
        "whitened_tail_energy_after": _mean(white_tail_after_list),
        "pre_svd_rel_output_error": _mean(pre_svd_out_err_list),
        "post_svd_rel_output_error": _mean(post_svd_out_err_list),
    }

    if align_kind == "perm":
        svd_str = "whitenedSVD" if whitened else "SVD"
        notes = (
            f"PermAlign({match_mode}, {scale_mode}) + {svd_str}, r={rank}, "
            f"wDelta {diag['whitened_delta_ratio_before']:.3f}->{diag['whitened_delta_ratio_after']:.3f}"
            if diag["whitened_delta_ratio_before"] is not None
            else f"PermAlign({match_mode}, {scale_mode}) + {svd_str}, r={rank}"
        )
    else:
        notes = (
            f"Procrustes(full_hidden) + SVD, r={rank}, "
            f"isoDelta {diag['iso_delta_ratio_before']:.3f}->{diag['iso_delta_ratio_after']:.3f}, "
            f"preSVD_outErr={diag['pre_svd_rel_output_error']:.3f}"
            if diag["pre_svd_rel_output_error"] is not None
            else f"Procrustes(full_hidden) + SVD, r={rank}"
        )

    return {
        "align_kind": align_kind,
        "match_mode": match_mode if align_kind == "perm" else "procrustes",
        "scale_mode": scale_mode if align_kind == "perm" else "none",
        "whitened": whitened,
        "whiten_down": True if whitened else False,
        "base_weighting": base_weighting,
        "num_iters": num_iters,
        "rank": rank,
        "diagnostics": diag,
        "notes": notes,
    }


@register_method("monomial_aligned_shared_svd")
def compress_monomial_aligned(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    match_mode: str = "weight",
    scale_mode: str = "proto_optimal",
    whitened: bool = False,
    base_weighting: str = "uniform",
    num_iters: int = 3,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    damping_ratio: float = 1e-2,
) -> dict[str, Any]:
    return _compress_aligned_experts(
        model=model,
        calibration=calibration,
        target_keep_ratio=target_keep_ratio,
        device=device,
        align_kind="perm",
        match_mode=match_mode,
        scale_mode=scale_mode,
        whitened=bool(whitened),
        base_weighting=base_weighting,
        num_iters=int(num_iters),
        min_scale=float(min_scale),
        max_scale=float(max_scale),
        damping_ratio=float(damping_ratio),
    )


@register_method("procrustes_aligned_shared_svd")
def compress_procrustes_aligned(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    num_iters: int = 3,
    damping_ratio: float = 1e-2,
) -> dict[str, Any]:
    return _compress_aligned_experts(
        model=model,
        calibration=calibration,
        target_keep_ratio=target_keep_ratio,
        device=device,
        align_kind="procrustes",
        whitened=False,
        num_iters=int(num_iters),
        damping_ratio=float(damping_ratio),
    )
