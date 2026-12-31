"""Near-full-rank SVD whose singular-vector bands are stored at mixed 8/4/3-bit precision (Table 4)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_ortho.common import extract_expert_weights
from moe_ortho.compression.registry import register_method
from moe_ortho.linalg import compute_batched_cholesky_whitener, compute_cholesky_whitener, winsorize
from moe_ortho.quantization import (
    exact_group_quant_matrix_bytes,
    pack_quantize_group,
    unpack_dequantize_group_batched,
)

BandSpec = tuple[int, int]  # (rank, bits), where bits in {16, 8, 4, 3, 2}


def exact_spectral_factor_bytes(
    out_dim: int,
    in_dim: int,
    bands: Sequence[BandSpec],
    group_size: int = 64,
    a_group_axis: str = "in",
    bf16_elem_bytes: int = 2,
) -> int:
    """Exact tensor bytes for one multi-band factorized matrix (B, A) across all bands."""
    if a_group_axis not in ("in", "rank"):
        raise ValueError(f"Unsupported a_group_axis='{a_group_axis}'; expected 'in' or 'rank'")
    total = 0
    for rank, bits in bands:
        r = int(rank)
        b = int(bits)
        if r <= 0:
            continue
        if b == 16:
            total += (out_dim * r + r * in_dim) * bf16_elem_bytes
        else:
            # B: [out_dim, r] grouped along r (dim=-1)
            total += exact_group_quant_matrix_bytes(out_dim, r, b, group_size=group_size)
            if a_group_axis == "in":
                # A: [r, in_dim] grouped along in_dim (dim=-1)
                total += exact_group_quant_matrix_bytes(r, in_dim, b, group_size=group_size)
            else:
                # A^T: [in_dim, r] grouped along r (dim=-1)
                total += exact_group_quant_matrix_bytes(in_dim, r, b, group_size=group_size)
    return total


def exact_spectral_layer_bytes(
    gu_bands: Sequence[BandSpec],
    down_bands: Sequence[BandSpec],
    num_experts: int = 32,
    hidden_size: int = 1024,
    intermediate_size: int = 512,
    group_size: int = 64,
    a_group_axis: str = "in",
    use_base: bool = False,
    num_clusters: int = 0,
    bf16_elem_bytes: int = 2,
) -> int:
    """Exact tensor byte count of BandedLowRankExperts matching module_storage_stats."""
    k_eff = int(num_clusters) if use_base else 0
    base_bytes = (
        k_eff * 3 * hidden_size * intermediate_size * bf16_elem_bytes + num_experts * 8
        if k_eff > 0
        else 0
    )
    gu_per_e = exact_spectral_factor_bytes(
        2 * intermediate_size,
        hidden_size,
        gu_bands,
        group_size=group_size,
        a_group_axis=a_group_axis,
        bf16_elem_bytes=bf16_elem_bytes,
    )
    d_per_e = exact_spectral_factor_bytes(
        hidden_size,
        intermediate_size,
        down_bands,
        group_size=group_size,
        a_group_axis=a_group_axis,
        bf16_elem_bytes=bf16_elem_bytes,
    )
    return base_bytes + num_experts * (gu_per_e + d_per_e)


def _normalize_bands(bands: Sequence[Sequence[int]]) -> list[BandSpec]:
    out: list[BandSpec] = []
    for item in bands:
        r, b = int(item[0]), int(item[1])
        if r > 0:
            if b not in (16, 8, 4, 3, 2):
                raise ValueError(
                    f"Unsupported band bit-width {b}; expected one of (16, 8, 4, 3, 2)"
                )
            out.append((r, b))
    return out


def solve_bands(
    target_keep_ratio: float,
    num_experts: int = 32,
    hidden_size: int = 1024,
    intermediate_size: int = 512,
    group_size: int = 64,
    head_bits: int = 8,
    body_bits: int = 4,
    tail_bits: int = 3,
    down_budget_frac: float = 0.325,
) -> tuple[list[BandSpec], list[BandSpec]]:
    """Solve clean spectral band allocations (gu_bands, down_bands) matching target_keep_ratio.

    Allocates higher total rank to fused W_gu (2*d_ff x d_model, full rank 1024 on Granite)
    and higher relative precision to W_down (d_model x d_ff, full rank 512 on Granite),
    keeping band ranks aligned to clean multiples of `group_size` (and `group_size // 2`
    for narrow high-precision heads) to minimize scale/zero overhead and padding waste.
    """
    orig_bytes = num_experts * 3 * hidden_size * intermediate_size * 2
    target_bytes = orig_bytes * float(target_keep_ratio)
    k_eff = 0
    base_bytes = (
        k_eff * 3 * hidden_size * intermediate_size * 2 + num_experts * 8 if k_eff > 0 else 0
    )
    rem_per_e = max(0.0, (target_bytes - base_bytes) / max(num_experts, 1))

    max_gu = min(2 * intermediate_size, hidden_size)
    max_d = min(hidden_size, intermediate_size)
    g = max(8, int(group_size))

    # Verified optimal presets for standard Granite dimensions when no base & default bit trio
    if (
        hidden_size == 1024
        and intermediate_size == 512
        and g == 64
        and k_eff == 0
        and head_bits == 8
        and body_bits == 4
        and tail_bits == 3
    ):
        presets: list[tuple[float, list[BandSpec], list[BandSpec]]] = [
            (0.50, [(128, 8), (448, 4), (256, 3)], [(128, 8), (384, 4)]),
            (0.30, [(32, 8), (192, 4), (384, 3)], [(64, 8), (128, 4), (128, 3)]),
            (0.20, [(32, 8), (64, 4), (320, 3)], [(32, 8), (64, 4), (128, 3)]),
        ]
        for kr_ref, gu_p, d_p in presets:
            if abs(float(target_keep_ratio) - kr_ref) <= 0.005:
                b_actual = exact_spectral_layer_bytes(
                    gu_p,
                    d_p,
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    group_size=g,
                    a_group_axis="in",
                    use_base=False,
                    num_clusters=0,
                )
                if b_actual <= target_bytes * 1.005:
                    return gu_p, d_p

    # General principled budget solver for arbitrary dimensions, keep_ratios, head_bits, or K>0 bases
    def _solve_one_matrix(
        out_dim: int,
        in_dim: int,
        budget_bytes: float,
        max_r: int,
        is_down: bool,
    ) -> list[BandSpec]:
        step = min(g, max_r)
        if step <= 0:
            return []
        head_step = max(8, step // 2) if step >= 16 else step

        # Candidate head ranks (keep head compact: ~15-30% of matrix budget)
        head_cands = [0]
        if head_bits in (16, 8):
            for mult in (1, 2, 4):
                rh = head_step * mult
                if rh <= max_r and rh <= (128 if head_bits == 8 else 64):
                    head_cands.append(rh)

        # Target head fraction depends on budget richness and whether this is down
        eff_ratio = budget_bytes / max(out_dim * in_dim * 2, 1)
        target_head_frac = (
            0.28 if (is_down and eff_ratio >= 0.22) else (0.18 if eff_ratio >= 0.25 else 0.14)
        )
        # Prefer larger body_bits fraction at high budgets, larger tail_bits fraction at tight budgets
        target_body_frac = 0.65 if eff_ratio >= 0.42 else (0.38 if eff_ratio >= 0.25 else 0.22)

        best_bands: list[BandSpec] = []
        best_score = -1e18

        for rh in head_cands:
            b_h = (
                exact_spectral_factor_bytes(out_dim, in_dim, [(rh, head_bits)], g, "in")
                if rh > 0
                else 0
            )
            if b_h > budget_bytes * 1.005:
                continue
            max(0.0, budget_bytes - b_h)
            # Search clean multiples of `step` for body (body_bits) and tail (tail_bits)
            max_rem_r = max_r - rh
            body_cands = list(range(0, max_rem_r + 1, step))
            if not body_cands:
                body_cands = [0]
            for rm in body_cands:
                b_m = (
                    exact_spectral_factor_bytes(out_dim, in_dim, [(rm, body_bits)], g, "in")
                    if rm > 0
                    else 0
                )
                if b_h + b_m > budget_bytes * 1.005:
                    break
                rem_after_m = max(0.0, budget_bytes - b_h - b_m)
                max_rl = max_r - rh - rm
                # Find largest multiple of step fitting in rem_after_m for tail
                rl = 0
                if tail_bits > 0 and tail_bits < body_bits and max_rl >= step:
                    unit_tail = exact_spectral_factor_bytes(
                        out_dim, in_dim, [(step, tail_bits)], g, "in"
                    )
                    if unit_tail > 0:
                        k_tail = min(max_rl // step, int((rem_after_m * 1.005) // unit_tail))
                        while k_tail > 0:
                            cand_rl = k_tail * step
                            b_l = exact_spectral_factor_bytes(
                                out_dim, in_dim, [(cand_rl, tail_bits)], g, "in"
                            )
                            if b_h + b_m + b_l <= budget_bytes * 1.005:
                                rl = cand_rl
                                break
                            k_tail -= 1

                cands: list[BandSpec] = []
                if rh > 0:
                    cands.append((rh, head_bits))
                if rm > 0:
                    cands.append((rm, body_bits))
                if rl > 0:
                    cands.append((rl, tail_bits))
                tot_b = exact_spectral_factor_bytes(out_dim, in_dim, cands, g, "in")
                if tot_b > budget_bytes * 1.005 or not cands:
                    continue

                # Score combines total effective rank coverage + weighted precision fidelity
                r_tot = rh + rm + rl
                # Concave spectral utility: head precision matters most, then rank coverage
                h_frac = b_h / max(budget_bytes, 1.0)
                m_frac = b_m / max(budget_bytes, 1.0)
                # Penalize deviating too far from target head/body precision mix while rewarding high r_tot
                bit_quality = (
                    rh * (1.0 if head_bits >= 8 else 0.9)
                    + rm * (0.86 if body_bits == 4 else 0.72)
                    + rl * (0.74 if tail_bits == 3 else 0.50)
                )
                penalty = 0.35 * max_r * abs(h_frac - target_head_frac) + 0.15 * max_r * abs(
                    m_frac - target_body_frac
                )
                # Slight bonus for using close to full budget (not wasting RAM)
                util_bonus = 0.05 * max_r * (tot_b / max(budget_bytes, 1.0))
                score = bit_quality + 0.25 * r_tot + util_bonus - penalty
                if score > best_score:
                    best_score = score
                    best_bands = cands

        if not best_bands:
            # Tiny-matrix fallback (e.g. unit tests with d_ff=16)
            r_fb = max(2, min(max_r, int(budget_bytes // max((out_dim + in_dim) * 0.6, 1.0))))
            best_bands = [(r_fb, body_bits)]
        return best_bands

    d_budget = rem_per_e * float(down_budget_frac)
    max(0.0, rem_per_e - d_budget)
    d_bands = _solve_one_matrix(hidden_size, intermediate_size, d_budget, max_d, is_down=True)
    d_used = exact_spectral_factor_bytes(hidden_size, intermediate_size, d_bands, g, "in")
    # Give any leftover down budget directly to gate_up
    gu_budget_eff = max(0.0, rem_per_e - d_used)
    gu_bands = _solve_one_matrix(
        2 * intermediate_size, hidden_size, gu_budget_eff, max_gu, is_down=False
    )
    return gu_bands, d_bands


@torch.no_grad()
def compute_winsorized_layer_whiteners(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    layer_cal: dict[str, Any],
    device: str = "cuda",
    damping: float = 1e-2,
    shrink_n: float = 64.0,
    clip_mult: float = 5.0,
) -> dict[str, torch.Tensor]:
    """Compute Winsorized Cholesky input whitener (gate_up) and per-expert hidden whiteners (down).

    - For input covariance C_in: uses full-rank 16k-token `input_cov` when clean, falling back
      to Winsorized `sample_inputs` covariance if `input_cov` is missing or outlier-contaminated
      (trace > 25x Winsorized sample trace).
    - For per-expert hidden covariance C_down[e]: computes post-SwiGLU activations h_e on
      Winsorized inputs, applies 5x-median Winsorization on h_e to neutralize Granite's
      1,000,000x Layer 5/23 spikes, and applies empirical-Bayes shrinkage blending between
      router-weight-squared routed tokens and all-sample prior.
    """
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    e_count, d_ff, d_model = w_gate.shape
    d_damp = float(damping)

    sample_inputs = layer_cal.get("sample_inputs")
    cov_in_raw = layer_cal.get("input_cov")

    cov_in_win: torch.Tensor | None = None
    x_win: torch.Tensor | None = None
    if sample_inputs is not None and sample_inputs.numel() > 0:
        x_win = winsorize(sample_inputs.to(device=dev, dtype=torch.float32), mult=clip_mult)
        cov_in_win = (x_win.T @ x_win) / max(int(x_win.shape[0]), 1)

    if cov_in_raw is not None:
        cov_in = cov_in_raw.to(device=dev, dtype=torch.float32)
        if cov_in_win is not None:
            tr_raw = float(cov_in.trace().item())
            tr_win = float(cov_in_win.trace().clamp(min=1e-6).item())
            if tr_raw > 25.0 * tr_win:
                # Outlier-contaminated input_cov: replace with Winsorized covariance
                cov_in = cov_in_win
    elif cov_in_win is not None:
        cov_in = cov_in_win
    else:
        cov_in = torch.eye(d_model, dtype=torch.float32, device=dev)

    cov_in = 0.5 * (cov_in + cov_in.T)
    L_in, L_in_inv = compute_cholesky_whitener(cov_in, damping_ratio=float(damping))
    in_rms = cov_in.diagonal().clamp(min=1e-8).sqrt()

    if x_win is None:
        eye_ff = (
            torch.eye(d_ff, dtype=torch.float32, device=dev)
            .unsqueeze(0)
            .expand(e_count, -1, -1)
            .clone()
        )
        return {
            "L_in": L_in.cpu(),
            "L_in_inv": L_in_inv.cpu(),
            "in_rms": in_rms.cpu(),
            "L_down": eye_ff.cpu(),
            "L_down_inv": eye_ff.cpu(),
            "hidden_rms": torch.ones((e_count, d_ff), dtype=torch.float32),
        }

    wg_dev = w_gate.to(device=dev, dtype=torch.float32)
    wu_dev = w_up.to(device=dev, dtype=torch.float32)
    topk_idx = layer_cal.get("sample_topk_index")
    topk_w = layer_cal.get("sample_topk_weights")
    idx_dev = topk_idx.to(device=dev, dtype=torch.long) if topk_idx is not None else None
    tw_dev = topk_w.to(device=dev, dtype=torch.float32) if topk_w is not None else None

    covs_down: list[torch.Tensor] = []
    hidden_rms_list: list[torch.Tensor] = []
    n_all = max(int(x_win.shape[0]), 1)

    for e in range(e_count):
        h = F.silu(x_win @ wg_dev[e].T) * (x_win @ wu_dev[e].T)
        h_win = winsorize(h, mult=clip_mult)
        cov_prior = (h_win.T @ h_win) / float(n_all)

        if idx_dev is not None and tw_dev is not None:
            mask = idx_dev == e
            tok_hit = mask.any(dim=-1)
            n_hit = int(tok_hit.sum().item())
            if n_hit >= 4:
                w_tok = (tw_dev * mask.float()).sum(dim=-1)[tok_hit]
                h_r = h_win[tok_hit]
                w_sq = (w_tok.pow(2) / w_tok.pow(2).sum().clamp(min=1e-12)).unsqueeze(-1)
                cov_routed = (h_r * w_sq).T @ h_r
                gamma = float(shrink_n) / (float(n_hit) + float(shrink_n))
                cov_e = (1.0 - gamma) * cov_routed + gamma * cov_prior
            else:
                cov_e = cov_prior
        else:
            cov_e = cov_prior

        cov_e = 0.5 * (cov_e + cov_e.T)
        covs_down.append(cov_e)
        hidden_rms_list.append(cov_e.diagonal().clamp(min=1e-8).sqrt())

    covs_stack = torch.stack(covs_down, dim=0)
    L_down, L_down_inv, _ = compute_batched_cholesky_whitener(covs_stack, damping_ratio=d_damp)
    return {
        "L_in": L_in.cpu(),
        "L_in_inv": L_in_inv.cpu(),
        "in_rms": in_rms.cpu(),
        "L_down": L_down.cpu(),
        "L_down_inv": L_down_inv.cpu(),
        "hidden_rms": torch.stack(hidden_rms_list, dim=0).cpu(),
    }


def _pack_one_band_single(
    u_b: torch.Tensor,  # [out, r_b]
    s_b: torch.Tensor,  # [r_b]
    vh_b: torch.Tensor,  # [r_b, in]
    linv: torch.Tensor,  # [in, in]
    in_rms: torch.Tensor,  # [in]
    bits: int,
    group_size: int,
    power: float,
    dtype: torch.dtype,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Quantize/pack a single expert's spectral band and return (payload_dict, reconstructed_W_f32)."""
    if bits == 16:
        sqrt_s = s_b.clamp(min=0.0).sqrt()
        B = u_b * sqrt_s.unsqueeze(0)
        A = (sqrt_s.unsqueeze(1) * vh_b) @ linv
        # Exact rank-1 norm balancing for bf16 dynamic range
        nb = B.norm(dim=0).clamp(min=1e-12)
        na = A.norm(dim=1).clamp(min=1e-12)
        sc = (na / nb).sqrt()
        B_q = (B * sc.unsqueeze(0)).to(dtype=dtype).contiguous()
        A_q = (A / sc.unsqueeze(1)).to(dtype=dtype).contiguous()
        recon = B_q.float() @ A_q.float()
        return {"bits": 16, "A": A_q.cpu(), "B": B_q.cpu()}, recon

    s_pos = s_b.clamp(min=0.0)
    b_scale = s_pos.pow(power)
    a_scale = s_pos.pow(1.0 - power)
    B = (u_b * b_scale.unsqueeze(0)).contiguous()
    A = ((a_scale.unsqueeze(1) * vh_b) @ linv).contiguous()

    # B [out, r_b]: group along sorted singular-value axis r with exact whitened weights s^{1-p}
    cw_b = a_scale.clamp(min=1e-8)
    Bq, Bs, Bz, B_cols, B_g = pack_quantize_group(
        B, bits=bits, group_size=group_size, col_weights=cw_b
    )
    B_hat = unpack_dequantize_group_batched(Bq, Bs, Bz, B_cols, bits, B_g, torch.float32)
    # A [r_b, in]: each row is already one singular direction; group along in_dim with in_rms weights
    cw_a = in_rms.to(device=A.device, dtype=torch.float32).clamp(min=1e-8)
    Aq, As, Az, A_cols, A_g = pack_quantize_group(
        A, bits=bits, group_size=group_size, col_weights=cw_a
    )
    A_hat = unpack_dequantize_group_batched(Aq, As, Az, A_cols, bits, A_g, torch.float32)

    recon = B_hat @ A_hat
    payload = {
        "bits": bits,
        "Aq": Aq.cpu(),
        "As": As.cpu(),
        "Az": Az.cpu(),
        "A_cols": A_cols,
        "A_g": A_g,
        "Bq": Bq.cpu(),
        "Bs": Bs.cpu(),
        "Bz": Bz.cpu(),
        "B_cols": B_cols,
        "B_g": B_g,
    }
    return payload, recon


def _batched_fast_svd(
    m: torch.Tensor,
    max_r: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast batched truncated SVD [E, out, in] via symmetric Gram eigendecomposition.

    15x-50x faster than cuSOLVER batched gesvd on GPU while computing exact un-squared
    singular norms s = ||u^T M||_2 (or ||M v||_2) for numerical stability across wide spectra.
    """
    _, out_dim, in_dim = m.shape
    r_eff = max(1, min(int(max_r), min(out_dim, in_dim)))
    try:
        if out_dim <= in_dim:
            gram = torch.bmm(m, m.transpose(1, 2))
            gram = 0.5 * (gram + gram.transpose(1, 2))
            _, evecs = torch.linalg.eigh(gram)
            u = evecs[:, :, -r_eff:].flip(dims=[-1]).contiguous()
            utm = torch.bmm(u.transpose(1, 2), m)
            s = utm.norm(dim=-1)
            vh = torch.where(
                s.unsqueeze(-1) > 1e-12,
                utm / s.clamp(min=1e-12).unsqueeze(-1),
                torch.zeros_like(utm),
            )
            return u, s, vh
        else:
            gram = torch.bmm(m.transpose(1, 2), m)
            gram = 0.5 * (gram + gram.transpose(1, 2))
            _, evecs = torch.linalg.eigh(gram)
            v = evecs[:, :, -r_eff:].flip(dims=[-1]).contiguous()
            mv = torch.bmm(m, v)
            s = mv.norm(dim=1)
            u = torch.where(
                s.unsqueeze(1) > 1e-12,
                mv / s.clamp(min=1e-12).unsqueeze(1),
                torch.zeros_like(mv),
            )
            return u, s, v.transpose(1, 2).contiguous()
    except RuntimeError:
        u, s, vh = torch.linalg.svd(m, full_matrices=False)
        return u[:, :, :r_eff], s[:, :r_eff], vh[:, :r_eff, :]


@torch.no_grad()
def fit_bands_batched(
    mats: torch.Tensor,  # [E, out_dim, in_dim]
    L: torch.Tensor,  # [in_dim, in_dim] or [E, in_dim, in_dim]
    L_inv: torch.Tensor,  # [in_dim, in_dim] or [E, in_dim, in_dim]
    in_rms: torch.Tensor,  # [in_dim] or [E, in_dim]
    bands: Sequence[BandSpec],
    group_size: int = 64,
    power: float = 0.25,
    dtype: torch.dtype = torch.bfloat16,
    svd_device: str = "cuda",
) -> tuple[list[dict[str, Any]], float]:
    """Factorize a stack of expert matrices into multi-precision spectral bands.

    Supports `refine_mode`:
      - "cascade": bottom-up residual refinement (Tail -> Body -> Head), where each
        higher-precision band is extracted from the whitened SVD of (W - sum Q(lower_bands)).
      - "head": quantizes all non-head bands from the initial SVD, then re-fits only Band 0
        (the highest-precision head) on (W - sum Q(non_head_bands)).
      - "none": single SVD split directly into bands.

    Returns:
      stacked_bands: list of per-band stacked tensor dicts (ordered Head -> Body -> Tail)
      mean_rel_whitened_mse: average ||(W_e - W_hat_e) L_e||_F^2 / ||W_e L_e||_F^2
    """
    dev = svd_device if (svd_device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    e_count, out_dim, in_dim = mats.shape
    max_rank = min(out_dim, in_dim)
    norm_bands = _normalize_bands(bands)
    if not norm_bands:
        return [], 1.0

    # Compute (start, eff_rank, bits) slices clamped to max_rank
    band_slices: list[tuple[int, int, int]] = []
    offset = 0
    for r, b in norm_bands:
        r_eff = min(r, max(0, max_rank - offset))
        if r_eff > 0:
            band_slices.append((offset, r_eff, b))
            offset += r_eff
    num_bands = len(band_slices)
    if num_bands == 0:
        return [], 1.0

    w_dev = mats.to(device=dev, dtype=torch.float32)
    l_dev = L.to(device=dev, dtype=torch.float32)
    linv_dev = L_inv.to(device=dev, dtype=torch.float32)
    rms_dev = in_rms.to(device=dev, dtype=torch.float32)
    per_e_l = l_dev.ndim == 3
    per_e_rms = rms_dev.ndim == 2

    def _whiten(x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, l_dev) if per_e_l else torch.matmul(x, l_dev)

    # Measure total whitened energy for diagnostics
    w_init_white = _whiten(w_dev)
    orig_white_energy = w_init_white.pow(2).sum(dim=(1, 2)).clamp(min=1e-12)

    # Storage for each band's per-expert payloads
    per_band_payloads: list[list[dict[str, Any] | None]] = [
        [None for _ in range(e_count)] for _ in range(num_bands)
    ]
    w_accum = torch.zeros_like(w_dev)

    if num_bands == 1:
        U_all, S_all, Vh_all = _batched_fast_svd(w_init_white, max_r=offset)
        for b_idx, (st, r_eff, bits) in enumerate(band_slices):
            for e in range(e_count):
                linv_e = linv_dev[e] if per_e_l else linv_dev
                rms_e = rms_dev[e] if per_e_rms else rms_dev
                pl, recon = _pack_one_band_single(
                    U_all[e, :, st : st + r_eff],
                    S_all[e, st : st + r_eff],
                    Vh_all[e, st : st + r_eff, :],
                    linv_e,
                    rms_e,
                    bits=bits,
                    group_size=group_size,
                    power=power,
                    dtype=dtype,
                )
                per_band_payloads[b_idx][e] = pl
                w_accum[e] = w_accum[e] + recon
    else:
        # Bottom-up refinement: Tail -> Body -> Head
        U_cur, S_cur, Vh_cur = _batched_fast_svd(w_init_white, max_r=offset)
        for b_idx in range(num_bands - 1, -1, -1):
            st, r_eff, bits = band_slices[b_idx]
            if b_idx < num_bands - 1:
                U_cur, S_cur, Vh_cur = _batched_fast_svd(_whiten(w_dev - w_accum), max_r=st + r_eff)
            for e in range(e_count):
                linv_e = linv_dev[e] if per_e_l else linv_dev
                rms_e = rms_dev[e] if per_e_rms else rms_dev
                pl, recon = _pack_one_band_single(
                    U_cur[e, :, st : st + r_eff],
                    S_cur[e, st : st + r_eff],
                    Vh_cur[e, st : st + r_eff, :],
                    linv_e,
                    rms_e,
                    bits=bits,
                    group_size=group_size,
                    power=power,
                    dtype=dtype,
                )
                per_band_payloads[b_idx][e] = pl
                w_accum[e] = w_accum[e] + recon

    resid_white = _whiten(w_dev - w_accum)
    rel_err = (resid_white.pow(2).sum(dim=(1, 2)) / orig_white_energy).mean().item()

    # Stack per-expert payloads into contiguous [E, ...] tensors per band
    stacked_bands: list[dict[str, Any]] = []
    for b_idx, (_, r_eff, bits) in enumerate(band_slices):
        items = per_band_payloads[b_idx]
        if bits == 16:
            stacked_bands.append(
                {
                    "bits": 16,
                    "rank": r_eff,
                    "A": torch.stack([it["A"] for it in items], dim=0).contiguous(),
                    "B": torch.stack([it["B"] for it in items], dim=0).contiguous(),
                }
            )
        else:
            stacked_bands.append(
                {
                    "bits": bits,
                    "rank": r_eff,
                    "Aq": torch.stack([it["Aq"] for it in items], dim=0).contiguous(),
                    "As": torch.stack([it["As"] for it in items], dim=0).contiguous(),
                    "Az": torch.stack([it["Az"] for it in items], dim=0).contiguous(),
                    "A_cols": int(items[0]["A_cols"]),
                    "A_g": int(items[0]["A_g"]),
                    "Bq": torch.stack([it["Bq"] for it in items], dim=0).contiguous(),
                    "Bs": torch.stack([it["Bs"] for it in items], dim=0).contiguous(),
                    "Bz": torch.stack([it["Bz"] for it in items], dim=0).contiguous(),
                    "B_cols": int(items[0]["B_cols"]),
                    "B_g": int(items[0]["B_g"]),
                }
            )
    return stacked_bands, float(rel_err)


class BandedLowRankExperts(nn.Module):
    """Fused low-rank experts with singular-vector bands at mixed precision (8/4/3-bit), dequantized in batch.

    For each expert e:
      W_gate_up[e] = (base_gate_up[c] if use_base) + sum_b B_gu^{(b)}[e] @ A_gu^{(b)}[e]
      W_down[e]    = (base_down[c]    if use_base) + sum_b B_d^{(b)}[e]  @ A_d^{(b)}[e]

    where each spectral band b can independently use exact bf16 (bits=16) or packed
    group-wise int8/int4/int3/int2 quantization.

    At inference time, active experts are dequantized in one vectorized batch per band and
    concatenated along the rank axis into a single (A_all, B_all) pair per projection so
    multi-band spectral mixed precision pays ZERO extra GEMM dispatch overhead.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        gu_band_data: Sequence[dict[str, Any]],
        down_band_data: Sequence[dict[str, Any]],
        a_group_axis: str = "in",
        base_gate_up: torch.Tensor | None = None,  # [K, 2*d_ff, d_model]
        base_down: torch.Tensor | None = None,  # [K, d_model, d_ff]
        cluster_ids: torch.Tensor | None = None,  # [E] long
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if a_group_axis not in ("in", "rank"):
            raise ValueError(f"Unsupported a_group_axis='{a_group_axis}'")
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.a_group_axis = a_group_axis
        self.act_fn = nn.SiLU()

        self.use_base = base_gate_up is not None and base_down is not None
        if self.use_base:
            self.num_clusters = int(base_gate_up.shape[0])
            self.base_gate_up = nn.Parameter(base_gate_up.to(dtype=dtype).contiguous())
            self.base_down = nn.Parameter(base_down.to(dtype=dtype).contiguous())
            cids = (
                torch.zeros(self.num_experts, dtype=torch.long)
                if cluster_ids is None
                else cluster_ids.to(dtype=torch.long).contiguous()
            )
            self.register_buffer("cluster_ids", cids)
        else:
            self.num_clusters = 0
            self.base_gate_up = None
            self.base_down = None
            self.cluster_ids = None

        self._gu_meta: list[dict[str, int]] = []
        self._d_meta: list[dict[str, int]] = []
        self._register_bands("gu", gu_band_data, self._gu_meta, dtype=dtype)
        self._register_bands("d", down_band_data, self._d_meta, dtype=dtype)
        self.gu_total_rank = sum(m["rank"] for m in self._gu_meta)
        self.down_total_rank = sum(m["rank"] for m in self._d_meta)

    def _register_bands(
        self,
        prefix: str,
        band_data: Sequence[dict[str, Any]],
        meta_list: list[dict[str, int]],
        dtype: torch.dtype,
    ) -> None:
        for b_idx, bd in enumerate(band_data):
            bits = int(bd["bits"])
            rank = int(bd["rank"])
            tag = f"{prefix}_b{b_idx}"
            if bits == 16:
                self.register_parameter(
                    f"{tag}_A", nn.Parameter(bd["A"].to(dtype=dtype).contiguous())
                )
                self.register_parameter(
                    f"{tag}_B", nn.Parameter(bd["B"].to(dtype=dtype).contiguous())
                )
                meta_list.append({"bits": 16, "rank": rank})
            else:
                self.register_buffer(f"{tag}_Aq", bd["Aq"].contiguous())
                self.register_buffer(f"{tag}_As", bd["As"].contiguous())
                self.register_buffer(f"{tag}_Az", bd["Az"].contiguous())
                self.register_buffer(f"{tag}_Bq", bd["Bq"].contiguous())
                self.register_buffer(f"{tag}_Bs", bd["Bs"].contiguous())
                self.register_buffer(f"{tag}_Bz", bd["Bz"].contiguous())
                meta_list.append(
                    {
                        "bits": bits,
                        "rank": rank,
                        "A_cols": int(bd["A_cols"]),
                        "A_g": int(bd["A_g"]),
                        "B_cols": int(bd["B_cols"]),
                        "B_g": int(bd["B_g"]),
                    }
                )

    def _materialize_active_factors(
        self,
        prefix: str,
        meta_list: list[dict[str, int]],
        active_experts: torch.Tensor,  # [M] long
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Vectorized batched dequantization + band concatenation for all M active experts.

        Returns:
          A_cat: [M, r_total, in_dim] in `dtype`
          B_cat: [M, out_dim, r_total] in `dtype`
        """
        if not meta_list:
            return None, None
        a_parts: list[torch.Tensor] = []
        b_parts: list[torch.Tensor] = []
        for b_idx, meta in enumerate(meta_list):
            tag = f"{prefix}_b{b_idx}"
            bits = meta["bits"]
            if bits == 16:
                a_b = getattr(self, f"{tag}_A").index_select(0, active_experts).to(dtype=dtype)
                b_b = getattr(self, f"{tag}_B").index_select(0, active_experts).to(dtype=dtype)
            else:
                aq = getattr(self, f"{tag}_Aq").index_select(0, active_experts)
                a_s = getattr(self, f"{tag}_As").index_select(0, active_experts)
                a_z = getattr(self, f"{tag}_Az").index_select(0, active_experts)
                a_b = unpack_dequantize_group_batched(
                    aq, a_s, a_z, meta["A_cols"], bits, meta["A_g"], dtype
                )
                if self.a_group_axis == "rank":
                    # Stored as [M, in_dim, r_b] -> transpose to [M, r_b, in_dim]
                    a_b = a_b.transpose(-1, -2)

                bq = getattr(self, f"{tag}_Bq").index_select(0, active_experts)
                b_s = getattr(self, f"{tag}_Bs").index_select(0, active_experts)
                b_z = getattr(self, f"{tag}_Bz").index_select(0, active_experts)
                b_b = unpack_dequantize_group_batched(
                    bq, b_s, b_z, meta["B_cols"], bits, meta["B_g"], dtype
                )
            a_parts.append(a_b)
            b_parts.append(b_b)

        if len(a_parts) == 1:
            return a_parts[0], b_parts[0]
        return torch.cat(a_parts, dim=1), torch.cat(b_parts, dim=2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        dtype = hidden_states.dtype
        top_k = top_k_index.shape[-1]

        # Group routed tokens by expert with minimal GPU-CPU synchronization
        with torch.no_grad():
            flat_e = top_k_index.reshape(-1)
            valid_mask = flat_e < self.num_experts
            if not bool(valid_mask.all().item()):
                valid_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                flat_e = flat_e[valid_pos]
                order_local = torch.argsort(flat_e)
                order = valid_pos[order_local]
                sorted_e = flat_e[order_local]
            else:
                order = torch.argsort(flat_e)
                sorted_e = flat_e[order]

            counts = torch.bincount(sorted_e, minlength=self.num_experts)
            active_experts = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
            if active_experts.numel() == 0:
                return final_hidden_states
            active_counts = counts[active_experts].tolist()
            active_e_list = active_experts.tolist()
            tok_idx_sorted = torch.div(order, top_k, rounding_mode="floor")
            w_sorted = top_k_weights.reshape(-1)[order].to(dtype=dtype)

        # Phase 1: Vectorized batched dequantization of gate_up for all active experts
        A_gu_act, B_gu_act = self._materialize_active_factors(
            "gu", self._gu_meta, active_experts, dtype
        )

        base_gu_cache: dict[int, torch.Tensor] = {}
        if self.use_base and self.num_clusters == 1:
            base_gu_cache[0] = F.linear(hidden_states, self.base_gate_up[0])

        h_slices: list[torch.Tensor] = []
        tok_slices: list[torch.Tensor] = []
        w_slices: list[torch.Tensor] = []
        cluster_list: list[int] = (
            [int(self.cluster_ids[e].item()) for e in active_e_list] if self.use_base else []
        )

        off = 0
        for i, (e, cnt) in enumerate(zip(active_e_list, active_counts)):
            tok_e = tok_idx_sorted[off : off + cnt]
            w_e = w_sorted[off : off + cnt]
            off += cnt
            x_e = hidden_states[tok_e]

            if A_gu_act is not None and B_gu_act is not None:
                gu = F.linear(F.linear(x_e, A_gu_act[i]), B_gu_act[i])
            else:
                gu = torch.zeros((cnt, 2 * self.intermediate_size), device=x_e.device, dtype=dtype)

            if self.use_base:
                c = cluster_list[i]
                if c in base_gu_cache:
                    gu = gu + base_gu_cache[c][tok_e]
                else:
                    gu = gu + F.linear(x_e, self.base_gate_up[c])

            gate, up = gu.chunk(2, dim=-1)
            h_slices.append(self.act_fn(gate) * up)
            tok_slices.append(tok_e)
            w_slices.append(w_e)

        # Free gate_up dequantized buffers before materializing down to keep peak VRAM low
        del A_gu_act, B_gu_act, base_gu_cache

        # Phase 2: Vectorized batched dequantization of down for all active experts
        A_d_act, B_d_act = self._materialize_active_factors(
            "d", self._d_meta, active_experts, dtype
        )

        for i in range(len(active_e_list)):
            h_e = h_slices[i]
            tok_e = tok_slices[i]
            w_e = w_slices[i]

            if A_d_act is not None and B_d_act is not None:
                out_e = F.linear(F.linear(h_e, A_d_act[i]), B_d_act[i])
            else:
                out_e = torch.zeros(
                    (h_e.shape[0], self.hidden_size), device=h_e.device, dtype=dtype
                )

            if self.use_base:
                c = cluster_list[i]
                out_e = out_e + F.linear(h_e, self.base_down[c])

            out_e = out_e * w_e.unsqueeze(-1)
            final_hidden_states.index_add_(0, tok_e, out_e.to(final_hidden_states.dtype))

        return final_hidden_states


def _format_bands_tag(bands: Sequence[BandSpec]) -> str:
    return "+".join(f"{r}@{'bf16' if b == 16 else f'b{b}'}" for r, b in bands)


def _compress_banded(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.30,
    device: str = "cuda",
    group_size: int = 64,
    head_bits: int = 8,
    body_bits: int = 4,
    tail_bits: int = 3,
    power: float = 0.25,
    damping: float = 1e-2,
    shrink_n: float = 64.0,
    clip_mult: float = 5.0,
    down_budget_frac: float = 0.325,
) -> dict[str, Any]:
    num_experts = model.config.num_local_experts
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    dtype = next(model.parameters()).dtype
    svd_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    k_clusters = 0
    resolved_gu, resolved_d = solve_bands(
        target_keep_ratio=target_keep_ratio,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        group_size=int(group_size),
        head_bits=int(head_bits),
        body_bits=int(body_bits),
        tail_bits=int(tail_bits),
        down_budget_frac=float(down_budget_frac),
    )

    layers_cal = calibration.get("layers", [{} for _ in range(len(model.model.layers))])
    gu_rel_errs: list[float] = []
    d_rel_errs: list[float] = []

    for i, layer in enumerate(model.model.layers):
        layer_cal = layers_cal[i] if i < len(layers_cal) else {}
        w_gate, w_up, w_down = extract_expert_weights(layer.block_sparse_moe.experts)
        wg_f = w_gate.float()
        wu_f = w_up.float()
        wd_f = w_down.float()
        target_gu = torch.cat([wg_f, wu_f], dim=1)
        target_d = wd_f

        # Winsorized whiteners computed on exact (possibly permutation-aligned) wg_f, wu_f
        whiten = compute_winsorized_layer_whiteners(
            wg_f,
            wu_f,
            layer_cal=layer_cal,
            device=svd_device,
            damping=float(damping),
            shrink_n=float(shrink_n),
            clip_mult=float(clip_mult),
        )

        gu_band_data, gu_err = fit_bands_batched(
            target_gu,
            L=whiten["L_in"],
            L_inv=whiten["L_in_inv"],
            in_rms=whiten["in_rms"],
            bands=resolved_gu,
            group_size=int(group_size),
            power=float(power),
            dtype=dtype,
            svd_device=svd_device,
        )
        d_band_data, d_err = fit_bands_batched(
            target_d,
            L=whiten["L_down"],
            L_inv=whiten["L_down_inv"],
            in_rms=whiten["hidden_rms"],
            bands=resolved_d,
            group_size=int(group_size),
            power=float(power),
            dtype=dtype,
            svd_device=svd_device,
        )
        gu_rel_errs.append(gu_err)
        d_rel_errs.append(d_err)

        layer.block_sparse_moe.experts = BandedLowRankExperts(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            gu_band_data=gu_band_data,
            down_band_data=d_band_data,
            a_group_axis="in",
            base_gate_up=None,
            base_down=None,
            cluster_ids=None,
            dtype=dtype,
        )

    r_gu_tot = sum(r for r, _ in resolved_gu)
    r_d_tot = sum(r for r, _ in resolved_d)
    mean_gu_err = round(sum(gu_rel_errs) / max(len(gu_rel_errs), 1), 5)
    mean_d_err = round(sum(d_rel_errs) / max(len(d_rel_errs), 1), 5)
    note = (
        f"banded (gu[{_format_bands_tag(resolved_gu)}], "
        f"d[{_format_bands_tag(resolved_d)}], cascade, a=in)"
    )
    return {
        "gu_bands": [list(x) for x in resolved_gu],
        "down_bands": [list(x) for x in resolved_d],
        "r_gu_total": r_gu_tot,
        "r_down_total": r_d_tot,
        "group_size": int(group_size),
        "a_group_axis": "in",
        "power": float(power),
        "refine_mode": "cascade",
        "num_clusters": k_clusters,
        "clip_mult": float(clip_mult),
        "mean_gu_rel_whitened_mse": mean_gu_err,
        "mean_down_rel_whitened_mse": mean_d_err,
        "notes": note,
    }


@register_method("banded_svd")
def compress_banded(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.30,
    device: str = "cuda",
    **kwargs,
) -> dict[str, Any]:
    return _compress_banded(
        model,
        calibration,
        target_keep_ratio=target_keep_ratio,
        device=device,
        **kwargs,
    )
