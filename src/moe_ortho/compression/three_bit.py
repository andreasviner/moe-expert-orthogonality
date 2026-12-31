"""3-bit per-expert interpolative SVD at 20% expert memory: Hadamard rotations, GPTQ-quantized
factors, per-layer output gains and affine corrections on the boundary layers (Table 4)."""

from __future__ import annotations

import gc
import time
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_ortho.common import cleanup_gpu, extract_expert_weights
from moe_ortho.compression.interpolative import invert_permutation
from moe_ortho.compression.registry import register_method
from moe_ortho.linalg import fwht_last, make_hadamard_signs, winsorize


def winsorize_pair(
    x: torch.Tensor, y: torch.Tensor, clip_mult: float = 5.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    yn = y.norm(dim=-1).clamp(min=1e-8)
    med = yn.median().clamp(min=1e-6)
    sc = torch.clamp((clip_mult * med) / yn, max=1.0)
    return x * sc.unsqueeze(-1), y * sc.unsqueeze(-1), sc


def safe_cholesky_psd(cov: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    c = 0.5 * (cov + cov.transpose(-1, -2))
    diag_mean = c.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp(min=1e-6)
    eye = torch.eye(c.shape[-1], device=c.device, dtype=c.dtype)
    for mult in (1.0, 4.0, 16.0, 64.0):
        try:
            eps = (damp * mult) * diag_mean.unsqueeze(-1)
            return torch.linalg.cholesky(c + eps * eye)
        except RuntimeError:
            continue
    evals, evecs = torch.linalg.eigh(c)
    eps = (damp * 64.0) * diag_mean
    evals = torch.maximum(evals, eps)
    return evecs * evals.sqrt().unsqueeze(-2)


def fwht_block_last(x: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    orig_shape = x.shape
    d = orig_shape[-1]
    if d % block_size != 0:
        raise ValueError(f"Last dim {d} must be divisible by block_size {block_size}")
    return fwht_last(x.reshape(*orig_shape[:-1], d // block_size, block_size)).reshape(orig_shape)


def fwht_block_rows(x: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    return fwht_block_last(x.transpose(-1, -2), block_size).transpose(-1, -2)


def pack_uint_tight(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Tight zero-waste packing along last dim into uint8.

    Supports bits in {2, 3, 4}:
      - bits=4: last dim % 2 == 0 -> packed last dim = d // 2
      - bits=2: last dim % 4 == 0 -> packed last dim = d // 4
      - bits=3: last dim % 8 == 0 -> packed last dim = (d * 3) // 8 (exact 24 bits per 8 vals)
    """
    orig_prefix = q.shape[:-1]
    d = q.shape[-1]
    if bits == 4:
        assert d % 2 == 0
        qu = q.to(torch.uint8).reshape(*orig_prefix, d // 2, 2)
        return (qu[..., 0] | (qu[..., 1] << 4)).contiguous()
    if bits == 2:
        assert d % 4 == 0
        qu = q.to(torch.uint8).reshape(*orig_prefix, d // 4, 4)
        return (qu[..., 0] | (qu[..., 1] << 2) | (qu[..., 2] << 4) | (qu[..., 3] << 6)).contiguous()
    if bits == 3:
        assert d % 8 == 0
        qi = q.to(torch.int32).reshape(*orig_prefix, d // 8, 8)
        v = (
            qi[..., 0]
            | (qi[..., 1] << 3)
            | (qi[..., 2] << 6)
            | (qi[..., 3] << 9)
            | (qi[..., 4] << 12)
            | (qi[..., 5] << 15)
            | (qi[..., 6] << 18)
            | (qi[..., 7] << 21)
        )
        b0 = (v & 0xFF).to(torch.uint8)
        b1 = ((v >> 8) & 0xFF).to(torch.uint8)
        b2 = ((v >> 16) & 0xFF).to(torch.uint8)
        return torch.stack([b0, b1, b2], dim=-1).reshape(*orig_prefix, (d // 8) * 3).contiguous()
    raise ValueError(f"Unsupported bits={bits}; expected 2, 3, or 4")


def unpack_uint_tight(packed: torch.Tensor, bits: int, orig_last_dim: int) -> torch.Tensor:
    """Exact inverse of pack_uint_tight, returning uint8 tensor of shape [..., orig_last_dim]."""
    orig_prefix = packed.shape[:-1]
    if bits == 4:
        lo = packed & 0x0F
        hi = (packed >> 4) & 0x0F
        return torch.stack([lo, hi], dim=-1).reshape(*orig_prefix, orig_last_dim)
    if bits == 2:
        q0 = packed & 0x03
        q1 = (packed >> 2) & 0x03
        q2 = (packed >> 4) & 0x03
        q3 = (packed >> 6) & 0x03
        return torch.stack([q0, q1, q2, q3], dim=-1).reshape(*orig_prefix, orig_last_dim)
    if bits == 3:
        b = packed.reshape(*orig_prefix, orig_last_dim // 8, 3).to(torch.int32)
        v = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
        qs = [((v >> (3 * k)) & 0x07).to(torch.uint8) for k in range(8)]
        return torch.stack(qs, dim=-1).reshape(*orig_prefix, orig_last_dim)
    raise ValueError(f"Unsupported bits={bits}")


@torch.no_grad()
def gptq_quantize_per_expert(
    W_in: torch.Tensor,  # [E, out_dim, in_dim]
    H_in: torch.Tensor,  # [E, in_dim, in_dim]
    bits: int,
    group_size: int = 64,
    damp: float = 0.05,
    block_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched Cholesky-GPTQ across all E experts simultaneously.

    Returns:
      q_int:  uint8  [E, out_dim, in_dim]
      scales: fp16   [E, out_dim, in_dim // group_size]
      zeros:  fp16   [E, out_dim, in_dim // group_size]
      W_dq:   fp32   [E, out_dim, in_dim] (exact dequantized using fp16 scales/zeros)
    """
    E, out_dim, in_dim = W_in.shape
    assert in_dim % group_size == 0 and block_size % group_size == 0
    device = W_in.device
    W = W_in.clone().float()
    H = 0.5 * (H_in.float() + H_in.float().transpose(-1, -2))
    diag_mean = H.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-6)
    eye = torch.eye(in_dim, device=device, dtype=torch.float32).unsqueeze(0)

    L = None
    for mult in (1.0, 4.0, 16.0, 64.0):
        try:
            L = torch.linalg.cholesky(H + (damp * mult) * diag_mean.view(E, 1, 1) * eye)
            break
        except RuntimeError:
            continue
    if L is None:
        # Per-expert fallback
        L = torch.stack([safe_cholesky_psd(H[e], damp=damp * 4.0) for e in range(E)], dim=0)

    H_inv = torch.cholesky_inverse(L)
    H_inv = 0.5 * (H_inv + H_inv.transpose(-1, -2))
    H_inv_chol = None
    for mult in (0.0, 1e-5, 1e-4, 1e-3, 1e-2):
        try:
            add = (
                mult
                * H_inv.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-6).view(E, 1, 1)
                * eye
            )
            H_inv_chol = torch.linalg.cholesky(H_inv + add, upper=True)
            break
        except RuntimeError:
            continue
    if H_inv_chol is None:
        H_inv_chol = torch.stack(
            [
                torch.linalg.cholesky(
                    H_inv[e] + 1e-2 * H_inv[e].diagonal().mean().clamp(min=1e-6) * eye[0],
                    upper=True,
                )
                for e in range(E)
            ],
            dim=0,
        )

    qmax = (1 << bits) - 1
    n_groups = in_dim // group_size
    q_int = torch.empty((E, out_dim, in_dim), device=device, dtype=torch.uint8)
    scales_out = torch.empty((E, out_dim, n_groups), device=device, dtype=torch.float16)
    zeros_out = torch.empty((E, out_dim, n_groups), device=device, dtype=torch.float16)
    W_dq = torch.empty_like(W)

    for i1 in range(0, in_dim, block_size):
        i2 = min(i1 + block_size, in_dim)
        b_len = i2 - i1
        W1 = W[:, :, i1:i2].clone()
        Q1 = torch.empty_like(W1)
        Err1 = torch.empty_like(W1)
        Hinv1 = H_inv_chol[:, i1:i2, i1:i2]  # [E, b_len, b_len]

        # Fit MSE-clipped fp16 scales & zeros for each group inside this block
        g_sc_list = []
        g_zr_list = []
        for g_off in range(0, b_len, group_size):
            g_idx_global = (i1 + g_off) // group_size
            blk = W1[:, :, g_off : g_off + group_size]
            bmin = blk.amin(dim=-1, keepdim=True)
            bmax = blk.amax(dim=-1, keepdim=True)
            if bits <= 3:
                best_err = torch.full((E, out_dim, 1), float("inf"), device=device)
                best_sc = ((bmax - bmin) / qmax).clamp(min=1e-7)
                best_zr = bmin.clone()
                mid = 0.5 * (bmax + bmin)
                half = 0.5 * (bmax - bmin)
                for shrink in (1.0, 0.92, 0.84, 0.76):
                    lo = (mid - shrink * half).to(torch.float16).float()
                    hi = mid + shrink * half
                    sc = ((hi - lo) / qmax).clamp(min=1e-7).to(torch.float16).float()
                    qq = torch.round((blk - lo) / sc).clamp(0, qmax) * sc + lo
                    err = (blk - qq).pow(2).sum(dim=-1, keepdim=True)
                    better = err < best_err
                    best_err = torch.where(better, err, best_err)
                    best_sc = torch.where(better, sc, best_sc)
                    best_zr = torch.where(better, lo, best_zr)
                sc_fp16 = best_sc.squeeze(-1).to(torch.float16)
                zr_fp16 = best_zr.squeeze(-1).to(torch.float16)
            else:
                sc_fp16 = ((bmax - bmin) / qmax).clamp(min=1e-7).squeeze(-1).to(torch.float16)
                zr_fp16 = bmin.squeeze(-1).to(torch.float16)
            scales_out[:, :, g_idx_global] = sc_fp16
            zeros_out[:, :, g_idx_global] = zr_fp16
            g_sc_list.append(sc_fp16.float().clamp(min=1e-7))
            g_zr_list.append(zr_fp16.float())

        for j in range(b_len):
            g_loc = j // group_size
            sc = g_sc_list[g_loc]  # [E, out_dim]
            zr = g_zr_list[g_loc]
            col = W1[:, :, j]
            qi = torch.round((col - zr) / sc).clamp(0, qmax)
            q_int[:, :, i1 + j] = qi.to(torch.uint8)
            q_val = qi * sc + zr
            Q1[:, :, j] = q_val
            d = Hinv1[:, j, j].clamp(min=1e-8).unsqueeze(1)  # [E, 1]
            err = (col - q_val) / d  # [E, out_dim]
            Err1[:, :, j] = err
            if j + 1 < b_len:
                W1[:, :, j + 1 :] -= err.unsqueeze(2) * Hinv1[:, j, j + 1 :].unsqueeze(1)

        W_dq[:, :, i1:i2] = Q1
        if i2 < in_dim:
            W[:, :, i2:] -= torch.bmm(Err1, H_inv_chol[:, i1:i2, i2:])

    return q_int, scales_out, zeros_out, W_dq


@torch.no_grad()
def fit_affine_correction(
    x_tr: torch.Tensor,  # [N_tr, D]
    r_tr: torch.Tensor,  # [N_tr, D]
    idx_tr: torch.Tensor,  # [N_tr, K]
    w_tr: torch.Tensor,  # [N_tr, K]
    x_val: torch.Tensor,  # [N_val, D]
    r_val: torch.Tensor,  # [N_val, D]
    idx_val: torch.Tensor,  # [N_val, K]
    w_val: torch.Tensor,  # [N_val, K]
    num_experts: int,
    candidate_ranks: Sequence[int] = (0, 32, 64, 128, 1024),
    ridge_rel: float = 2e-2,
) -> dict[str, Any]:
    """Fit per-expert bias b_e and input-whitened affine maps for all candidate ranks.

    Returns exact val MSE for every candidate rank (so caller can pick optimal or knapsack
    strictly on held-out val_cal with zero overfitting).
    """
    device = x_tr.device
    D = x_tr.shape[-1]
    N_tr = max(x_tr.shape[0], 1)
    W_r = torch.zeros((N_tr, num_experts), device=device, dtype=torch.float32)
    W_r.scatter_add_(1, idx_tr, w_tr)
    G = (W_r.T @ W_r) / N_tr
    lam_b = ridge_rel * G.diagonal().mean().clamp(min=1e-6)
    b_e = torch.linalg.solve(
        G + lam_b * torch.eye(num_experts, device=device), (W_r.T @ r_tr) / N_tr
    )
    pred_be_tr = torch.einsum("nk,nkd->nd", w_tr, b_e[idx_tr])
    pred_be_val = torch.einsum("nk,nkd->nd", w_val, b_e[idx_val])
    # Only keep b_e if it strictly improves val_cal MSE
    if (r_val - pred_be_val).pow(2).sum() >= r_val.pow(2).sum():
        b_e = None
        res_tr, res_val = r_tr, r_val
    else:
        res_tr = r_tr - pred_be_tr
        res_val = r_val - pred_be_val

    mu_x = x_tr.mean(dim=0)
    mu_y = res_tr.mean(dim=0)
    xc_tr = x_tr - mu_x
    yc_tr = res_tr - mu_y
    Cxx = (xc_tr.T @ xc_tr) / N_tr
    Cxy = (xc_tr.T @ yc_tr) / N_tr
    lam = ridge_rel * Cxx.diagonal().mean().clamp(min=1e-6)
    M = torch.linalg.solve(Cxx + lam * torch.eye(D, device=device), Cxy).T.contiguous()  # [D, D]
    L_x = safe_cholesky_psd(Cxx, damp=ridge_rel)
    U, S, Vh = torch.linalg.svd(M @ L_x, full_matrices=False)
    Vh_invL = torch.linalg.solve_triangular(L_x.T, Vh.T, upper=True).T

    # Fold constant term `mu_y - M_r @ mu_x` into a single bias vector `b_const` (or into b_e)
    xc_val = x_val - mu_x
    candidates: dict[int, dict[str, Any]] = {}
    base_val_err = float(res_val.pow(2).sum().item())

    for rk in candidate_ranks:
        if rk == 0:
            candidates[0] = {
                "val_err": base_val_err,
                "U": None,
                "V": None,
                "M_full": None,
                "b_const": None,
            }
        elif rk >= D:
            pred = mu_y + xc_val @ M.T
            val_err = float((res_val - pred).pow(2).sum().item())
            b_const = mu_y - M @ mu_x
            candidates[D] = {
                "val_err": val_err,
                "U": None,
                "V": None,
                "M_full": M.to(torch.float16).cpu(),
                "b_const": b_const.to(torch.float16).cpu(),
            }
        else:
            rr = min(rk, S.shape[0])
            s_half = S[:rr].sqrt()
            Ur = U[:, :rr] * s_half.unsqueeze(0)  # [D, rr]
            Vr = s_half.unsqueeze(1) * Vh_invL[:rr]  # [rr, D]
            pred = mu_y + (xc_val @ Vr.T) @ Ur.T
            val_err = float((res_val - pred).pow(2).sum().item())
            b_const = mu_y - Ur @ (Vr @ mu_x)
            candidates[rk] = {
                "val_err": val_err,
                "U": Ur.to(torch.float16).cpu(),
                "V": Vr.to(torch.float16).cpu(),
                "M_full": None,
                "b_const": b_const.to(torch.float16).cpu(),
            }

    return {
        "b_e": None if b_e is None else b_e.to(torch.float16).cpu(),
        "candidates": candidates,
    }


def _eval_moe_routed_fp32(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    N, D = x.shape
    E = w_gate.shape[0]
    y = torch.zeros((N, D), device=x.device, dtype=torch.float32)
    for e in range(E):
        mask = topk_idx == e
        if not mask.any():
            continue
        tok_idx, k_pos = torch.where(mask)
        xe = x[tok_idx]
        h = F.silu(F.linear(xe, w_gate[e])) * F.linear(xe, w_up[e])
        ye = F.linear(h, w_down[e]) * topk_w[tok_idx, k_pos].unsqueeze(-1)
        y.index_add_(0, tok_idx, ye)
    return y


@torch.no_grad()
def fast_interpolative_form(
    U: torch.Tensor,
    V: torch.Tensor,
    maxvol_tol: float = 1.02,
    maxvol_iters: int = 100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """50x-faster GPU-native LU-seeded Goreinov-Tyrtyshnikov Maxvol left gauge fixing.

    Given U [m, r], V [r, n] (m >= r), finds perm = [piv; rest], inv_perm such that:
      (U @ V)[i, :] == ([V_tilde; C_rem @ V_tilde])[inv_perm[i], :]
    with |C_rem[i, j]| <= maxvol_tol (1.02), zero per-rank QRCP Python loops.
    """
    m, r = U.shape
    if r == 0 or m == r:
        perm = torch.arange(m, dtype=torch.long, device=U.device)
        if r == 0:
            return (
                torch.zeros((m, 0), dtype=torch.float32, device=U.device),
                torch.zeros((0, V.shape[1]), dtype=torch.float32, device=U.device),
                perm,
                perm.clone(),
                {"max_abs_C": 0.0, "maxvol_swaps": 0.0},
            )
        return (
            torch.zeros((0, r), dtype=torch.float32, device=U.device),
            (U.float() @ V.float()).contiguous(),
            perm,
            perm.clone(),
            {"max_abs_C": 0.0, "maxvol_swaps": 0.0},
        )

    Uf = U.float()
    Vf = V.float()
    Q_u, _ = torch.linalg.qr(Uf, mode="reduced")  # [m, r]
    P_mat, _, _ = torch.linalg.lu(Q_u)
    piv = torch.argmax(P_mat, dim=0)[:r].clone()
    Qa = Q_u[piv]
    try:
        C = torch.linalg.solve(Qa.T, Q_u.T).T
    except RuntimeError:
        C = Q_u @ torch.linalg.pinv(Qa)

    swaps = 0
    for _ in range(maxvol_iters):
        abs_c = C.abs()
        flat_idx = int(torch.argmax(abs_c).item())
        i_max = flat_idx // r
        j_max = flat_idx % r
        val = float(C[i_max, j_max].item())
        if abs(val) <= maxvol_tol:
            break
        piv[j_max] = i_max
        col = C[:, j_max].clone()
        row = C[i_max, :].clone()
        row[j_max] -= 1.0
        C = C - (col / val).unsqueeze(1) * row.unsqueeze(0)
        swaps += 1

    mask = torch.ones(m, dtype=torch.bool, device=U.device)
    mask[piv] = False
    rest = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    perm = torch.cat([piv, rest], dim=0)
    inv_perm = invert_permutation(perm)

    Ua = Uf[piv]
    Ub = Uf[rest]
    try:
        C_rem = torch.linalg.solve(Ua.T, Ub.T).T
    except RuntimeError:
        C_rem = Ub @ torch.linalg.pinv(Ua)
    V_tilde = Ua @ Vf
    max_c = float(C_rem.abs().max().item()) if C_rem.numel() > 0 else 0.0
    return (
        C_rem.contiguous(),
        V_tilde.contiguous(),
        perm.contiguous(),
        inv_perm.contiguous(),
        {
            "max_abs_C": max_c,
            "maxvol_swaps": float(swaps),
        },
    )


def pack_uint_tight_any(q: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 8:
        return q.to(torch.uint8).contiguous()
    return pack_uint_tight(q, bits)


def unpack_uint_tight_any(packed: torch.Tensor, bits: int, orig_last_dim: int) -> torch.Tensor:
    if bits == 8:
        return packed
    return unpack_uint_tight(packed, bits, orig_last_dim)


def dequant_group_tight_diff(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bits: int,
    orig_last_dim: int,
    group_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fast vectorized unpack (no_grad) + differentiable affine dequant (exact grad to scales/zeros)."""
    with torch.no_grad():
        q = unpack_uint_tight_any(packed, bits=bits, orig_last_dim=orig_last_dim)
        n_groups = orig_last_dim // group_size
        qg = q.reshape(*packed.shape[:-1], n_groups, group_size).to(dtype=out_dtype)
    sc = scales.to(dtype=out_dtype).unsqueeze(-1)
    zr = zeros.to(dtype=out_dtype).unsqueeze(-1)
    return (qg * sc + zr).reshape(*packed.shape[:-1], orig_last_dim)


class _AffineCorrectionMixin(nn.Module):
    def _init_affine_buffers(
        self,
        affine_b_e: torch.Tensor | None = None,
        affine_U: torch.Tensor | None = None,
        affine_V: torch.Tensor | None = None,
        affine_b_const: torch.Tensor | None = None,
    ) -> None:
        if affine_b_e is not None:
            self.register_buffer("affine_b_e", affine_b_e.to(torch.float16).contiguous())
        else:
            self.affine_b_e = None

        if affine_U is not None and affine_V is not None:
            self.register_buffer("affine_U", affine_U.to(torch.float16).contiguous())
            self.register_buffer("affine_V", affine_V.to(torch.float16).contiguous())
        else:
            self.affine_U = None
            self.affine_V = None

        if affine_b_const is not None and affine_b_e is None:
            self.register_buffer("affine_b_const", affine_b_const.to(torch.float16).contiguous())
        else:
            self.affine_b_const = None

    def _apply_affine(
        self,
        final_out: torch.Tensor,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        out_dtype = hidden_states.dtype
        if self.affine_b_e is not None:
            be = self.affine_b_e.to(dtype=out_dtype)
            final_out = final_out + torch.einsum(
                "nk,nkd->nd", top_k_weights.to(dtype=out_dtype), be[top_k_index]
            )
        if self.affine_U is not None and self.affine_V is not None:
            final_out = final_out + F.linear(
                F.linear(hidden_states, self.affine_V.to(dtype=out_dtype)),
                self.affine_U.to(dtype=out_dtype),
            )
        if self.affine_b_const is not None:
            final_out = final_out + self.affine_b_const.to(dtype=out_dtype)
        return final_out


class ThreeBitInterpolativeExperts(_AffineCorrectionMixin):
    """3-bit per-expert interpolative SVD with Hadamard rotations and GPTQ-refit factors.

    For each expert:
      gu:   z_gu = A_gu @ x_rot  [r_gu direct single-quantized rows]
            gu   = cat([z_gu, C_gu @ (H_blk? z_gu)])[gu_inv_perm]
      down: z_d  = A_d  @ h_rot  [r_d direct single-quantized rows]
            y_r  = cat([z_d, C_d @ (H_blk? z_d)])[down_inv_perm]
      out = fwht_last(sum_e w_e y_r) * s_out_scaled + A(x)

    Zero-byte exact gain folding:
      Scaling A_gu's scales/zeros by gamma_gu[e] scales BOTH z_gu and C_gu @ z_gu identically.
      Scaling A_d's  scales/zeros by gamma_out[e] scales BOTH z_d and C_d @ z_d identically.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        r_gu: int,
        r_down: int,
        bits_gu_A: int,
        bits_gu_C: int,
        bits_d_A: int,
        bits_d_C: int,
        group_size: int,
        gu_A_q: torch.Tensor,
        gu_A_s: torch.Tensor,
        gu_A_z: torch.Tensor,
        gu_C_q: torch.Tensor | None,
        gu_C_s: torch.Tensor | None,
        gu_C_z: torch.Tensor | None,
        gu_inv_perm: torch.Tensor,
        down_A_q: torch.Tensor,
        down_A_s: torch.Tensor,
        down_A_z: torch.Tensor,
        down_C_q: torch.Tensor | None,
        down_C_s: torch.Tensor | None,
        down_C_z: torch.Tensor | None,
        down_inv_perm: torch.Tensor,
        s_in: torch.Tensor,
        s_h: torch.Tensor,
        s_out_scaled: torch.Tensor,
        had_block: int = 64,
        affine_b_e: torch.Tensor | None = None,
        affine_U: torch.Tensor | None = None,
        affine_V: torch.Tensor | None = None,
        affine_b_const: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.r_gu = int(r_gu)
        self.r_down = int(r_down)
        self.bits_gu_A = int(bits_gu_A)
        self.bits_gu_C = int(bits_gu_C)
        self.bits_d_A = int(bits_d_A)
        self.bits_d_C = int(bits_d_C)
        self.group_size = int(group_size)
        self.had_block = int(had_block)
        self.act_fn = nn.SiLU()

        self.register_buffer("gu_A_q", gu_A_q.contiguous())
        self.register_buffer("gu_A_s", gu_A_s.to(torch.float16).contiguous())
        self.register_buffer("gu_A_z", gu_A_z.to(torch.float16).contiguous())
        self.has_gu_C = gu_C_q is not None and gu_C_q.numel() > 0
        if self.has_gu_C:
            self.register_buffer("gu_C_q", gu_C_q.contiguous())
            self.register_buffer("gu_C_s", gu_C_s.to(torch.float16).contiguous())
            self.register_buffer("gu_C_z", gu_C_z.to(torch.float16).contiguous())
        else:
            self.gu_C_q = self.gu_C_s = self.gu_C_z = None
        self.register_buffer("gu_inv_perm", gu_inv_perm.to(torch.int16).contiguous())

        self.register_buffer("down_A_q", down_A_q.contiguous())
        self.register_buffer("down_A_s", down_A_s.to(torch.float16).contiguous())
        self.register_buffer("down_A_z", down_A_z.to(torch.float16).contiguous())
        self.has_down_C = down_C_q is not None and down_C_q.numel() > 0
        if self.has_down_C:
            self.register_buffer("down_C_q", down_C_q.contiguous())
            self.register_buffer("down_C_s", down_C_s.to(torch.float16).contiguous())
            self.register_buffer("down_C_z", down_C_z.to(torch.float16).contiguous())
        else:
            self.down_C_q = self.down_C_s = self.down_C_z = None
        self.register_buffer("down_inv_perm", down_inv_perm.to(torch.int16).contiguous())

        self.register_buffer("s_in", s_in.to(torch.int8).contiguous())
        self.register_buffer("s_h", s_h.to(torch.int8).contiguous())
        self.register_buffer("s_out_scaled", s_out_scaled.to(torch.float16).contiguous())
        self._init_affine_buffers(affine_b_e, affine_U, affine_V, affine_b_const)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        expert_gains: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        out_dtype = hidden_states.dtype
        x_rot = fwht_last(hidden_states * self.s_in.to(dtype=out_dtype))

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            active_e = (
                torch.greater(expert_mask[: self.num_experts].sum(dim=(-1, -2)), 0)
                .nonzero()
                .squeeze(-1)
            )

        if active_e.numel() == 0:
            return torch.zeros_like(hidden_states)

        gu_A_act = dequant_group_tight_diff(
            self.gu_A_q[active_e],
            self.gu_A_s[active_e],
            self.gu_A_z[active_e],
            self.bits_gu_A,
            self.hidden_size,
            self.group_size,
            out_dtype,
        )
        gu_C_act = (
            dequant_group_tight_diff(
                self.gu_C_q[active_e],
                self.gu_C_s[active_e],
                self.gu_C_z[active_e],
                self.bits_gu_C,
                self.r_gu,
                self.group_size,
                out_dtype,
            )
            if self.has_gu_C
            else None
        )
        down_A_act = dequant_group_tight_diff(
            self.down_A_q[active_e],
            self.down_A_s[active_e],
            self.down_A_z[active_e],
            self.bits_d_A,
            self.intermediate_size,
            self.group_size,
            out_dtype,
        )
        down_C_act = (
            dequant_group_tight_diff(
                self.down_C_q[active_e],
                self.down_C_s[active_e],
                self.down_C_z[active_e],
                self.bits_d_C,
                self.r_down,
                self.group_size,
                out_dtype,
            )
            if self.has_down_C
            else None
        )

        g_gu_vec = g_out_vec = None
        if expert_gains is not None:
            g_gu_vec = expert_gains[0].to(dtype=out_dtype)
            g_out_vec = expert_gains[1].to(dtype=out_dtype)

        s_h_d = self.s_h.to(dtype=out_dtype)
        d_ff = self.intermediate_size
        y_rot_accum = torch.zeros_like(hidden_states)

        for local_i, e in enumerate(active_e.tolist()):
            top_k_pos, token_idx = torch.where(expert_mask[e])
            xe = x_rot[token_idx]

            z_gu = F.linear(xe, gu_A_act[local_i])
            if g_gu_vec is not None:
                z_gu = z_gu * g_gu_vec[e]
            if gu_C_act is not None:
                z_c = fwht_block_last(z_gu, self.had_block)
                gu = torch.cat([z_gu, F.linear(z_c, gu_C_act[local_i])], dim=-1)
            else:
                gu = z_gu
            gu = gu.index_select(-1, self.gu_inv_perm[e].long())
            h = self.act_fn(gu[:, :d_ff]) * gu[:, d_ff:]

            h_rot = fwht_last(h * s_h_d)
            z_d = F.linear(h_rot, down_A_act[local_i])
            if g_out_vec is not None:
                z_d = z_d * g_out_vec[e]
            if down_C_act is not None:
                z_dc = fwht_block_last(z_d, self.had_block)
                ye_rot = torch.cat([z_d, F.linear(z_dc, down_C_act[local_i])], dim=-1)
            else:
                ye_rot = z_d
            ye_rot = ye_rot.index_select(-1, self.down_inv_perm[e].long())
            ye_rot = ye_rot * top_k_weights[token_idx, top_k_pos, None].to(dtype=out_dtype)
            y_rot_accum.index_add_(0, token_idx, ye_rot)

        final_out = fwht_last(y_rot_accum) * self.s_out_scaled.to(dtype=out_dtype)
        return self._apply_affine(final_out, hidden_states, top_k_index, top_k_weights)


@torch.no_grad()
def gptq_quantize_chunked_pack(
    W_in: torch.Tensor,
    H_in: torch.Tensor,
    bits: int,
    group_size: int = 64,
    damp: float = 0.05,
    chunk_experts: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """VRAM-safe chunked Cholesky-GPTQ returning (packed_u8, scales_fp16, zeros_fp16, W_dq_fp32)."""
    E, out_dim, in_dim = W_in.shape
    dev = W_in.device
    bsize = max(64, group_size) if (bits != 8 and in_dim >= 64 and in_dim % 64 == 0) else group_size
    n_groups = in_dim // group_size
    q_list = []
    sc_out = torch.empty((E, out_dim, n_groups), device="cpu", dtype=torch.float16)
    zr_out = torch.empty((E, out_dim, n_groups), device="cpu", dtype=torch.float16)
    W_dq = torch.empty((E, out_dim, in_dim), device=dev, dtype=torch.float32)

    for st in range(0, E, chunk_experts):
        en = min(st + chunk_experts, E)
        qi, sc, zr, dq = gptq_quantize_per_expert(
            W_in[st:en], H_in[st:en], bits=bits, group_size=group_size, damp=damp, block_size=bsize
        )
        q_list.append(pack_uint_tight_any(qi, bits).cpu())
        sc_out[st:en] = sc.cpu()
        zr_out[st:en] = zr.cpu()
        W_dq[st:en] = dq

    return torch.cat(q_list, dim=0).contiguous(), sc_out.contiguous(), zr_out.contiguous(), W_dq


@torch.no_grad()
def build_routed_hessians(
    x_tr: torch.Tensor,
    idx_tr: torch.Tensor,
    w_tr: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    eb_tau: float = 64.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-expert Winsorized Empirical-Bayes p^2 routed input & SwiGLU hidden Hessians."""
    E, d_ff, D = wg.shape
    dev = x_tr.device
    xw = winsorize(x_tr, 5.0)
    H_glob = (xw.T @ xw) / max(xw.shape[0], 1)

    H_in_all = torch.empty((E, D, D), device=dev, dtype=torch.float32)
    H_h_all = torch.empty((E, d_ff, d_ff), device=dev, dtype=torch.float32)

    for e in range(E):
        ti, kp = torch.where(idx_tr == e)
        n_hit = int(ti.numel())
        h_all = winsorize(F.silu(F.linear(xw, wg[e])) * F.linear(xw, wu[e]), 5.0)
        H_h_g = (h_all.T @ h_all) / max(h_all.shape[0], 1)

        if n_hit >= 8:
            we = w_tr[ti, kp].pow(2)
            w_sum = float(we.sum().item())
            w2_sum = float(we.pow(2).sum().clamp(min=1e-12).item())
            n_eff = (w_sum * w_sum) / w2_sum
            gamma = eb_tau / (n_eff + eb_tau)
            sw = we.sqrt().unsqueeze(-1)
            xew = xw[ti] * sw
            hrw = h_all[ti] * sw
            H_in_all[e] = (1.0 - gamma) * ((xew.T @ xew) / max(w_sum, 1e-12)) + gamma * H_glob
            H_h_all[e] = (1.0 - gamma) * ((hrw.T @ hrw) / max(w_sum, 1e-12)) + gamma * H_h_g
        else:
            H_in_all[e] = H_glob
            H_h_all[e] = H_h_g

    return H_in_all, H_h_all


@torch.no_grad()
def compress_matrix(
    W_all: torch.Tensor,
    H_all: torch.Tensor,
    r: int,
    bits_A: int,
    bits_C: int,
    sign_in: torch.Tensor,
    sign_out: torch.Tensor | None,
    group_size: int = 64,
    had_block: int = 64,
    chunk_experts: int = 8,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
]:
    E_c, out_dim, in_dim = W_all.shape
    dev = W_all.device
    rem = out_dim - r
    assert rem >= 0

    if sign_out is not None:
        W_out_all = (
            fwht_last(W_all.transpose(-1, -2) * sign_out.view(1, 1, -1))
            .transpose(-1, -2)
            .contiguous()
        )
    else:
        W_out_all = W_all

    A_rot_all = torch.empty((E_c, r, in_dim), device=dev, dtype=torch.float32)
    H_rot_all = torch.empty((E_c, in_dim, in_dim), device=dev, dtype=torch.float32)
    W_rest_all = torch.empty((E_c, rem, in_dim), device=dev, dtype=torch.float32)
    inv_perms = torch.empty((E_c, out_dim), device=dev, dtype=torch.long)

    for e in range(E_c):
        L_e = safe_cholesky_psd(H_all[e], damp=0.01)
        U, S, Vh = torch.linalg.svd(W_out_all[e] @ L_e, full_matrices=False)
        s_half = S[:r].sqrt()
        B0 = U[:, :r] * s_half.unsqueeze(0)
        A0 = s_half.unsqueeze(1) * torch.linalg.solve_triangular(L_e.T, Vh[:r].T, upper=True).T
        _, A_tilde, perm, inv_perm, _ = fast_interpolative_form(
            B0, A0, maxvol_tol=1.02, maxvol_iters=100
        )
        A_rot_all[e] = fwht_last(A_tilde * sign_in)
        W_rest_all[e] = W_out_all[e][perm[r:]]
        inv_perms[e] = inv_perm
        H_s = H_all[e] * sign_in.unsqueeze(0) * sign_in.unsqueeze(1)
        H_rot_all[e] = fwht_last(fwht_last(H_s).T).T

    A_q, A_s, A_z, A_dq_rot = gptq_quantize_chunked_pack(
        A_rot_all,
        H_rot_all,
        bits=bits_A,
        group_size=group_size,
        damp=0.05,
        chunk_experts=chunk_experts,
    )
    del A_rot_all, H_rot_all
    A_dq_lat = fwht_last(A_dq_rot) * sign_in.view(1, 1, -1)
    del A_dq_rot

    A_for_C = fwht_block_rows(A_dq_lat, had_block)
    AH = torch.bmm(A_for_C, H_all)
    H_z = torch.bmm(AH, A_for_C.transpose(-1, -2))
    H_z = 0.5 * (H_z + H_z.transpose(-1, -2))
    eye_r = torch.eye(r, device=dev, dtype=torch.float32).unsqueeze(0)
    lam_z = 1e-3 * H_z.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-6).view(E_c, 1, 1)

    if rem > 0:
        rhs = torch.bmm(W_rest_all, AH.transpose(-1, -2))
        C_refit = (
            torch.linalg.solve(H_z + lam_z * eye_r, rhs.transpose(-1, -2))
            .transpose(-1, -2)
            .contiguous()
        )
        del rhs, AH, W_rest_all
        C_q, C_s, C_z, C_dq = gptq_quantize_chunked_pack(
            C_refit, H_z, bits=bits_C, group_size=group_size, damp=0.05, chunk_experts=chunk_experts
        )
        del C_refit, H_z
        W_cat = torch.cat([A_dq_lat, torch.bmm(C_dq, A_for_C)], dim=1)
        del C_dq
    else:
        C_q = C_s = C_z = None
        W_cat = A_dq_lat
        del AH, H_z, W_rest_all

    W_out_hat = torch.empty_like(W_cat)
    for e in range(E_c):
        W_out_hat[e] = W_cat[e].index_select(0, inv_perms[e])
    del W_cat

    if sign_out is not None:
        W_hat = fwht_last(W_out_hat.transpose(-1, -2)).transpose(-1, -2) * sign_out.view(1, -1, 1)
    else:
        W_hat = W_out_hat

    return A_q, A_s, A_z, C_q, C_s, C_z, inv_perms.to(torch.int16).cpu(), W_hat


@torch.no_grad()
def _capture_moe_inputs(
    model: nn.Module,
    calibration: dict[str, Any],
    num_chunks: int = 32,
    device: str = "cuda",
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], torch.Tensor | None]:
    """Capture clean non-pos0 streaming calibration inputs & optional teacher router logits in one GPU visit."""
    cal_ids = calibration["cal_input_ids"][:num_chunks]
    num_layers = len(model.model.layers)
    hidden_size = int(model.config.hidden_size)

    cap_x: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    cap_idx: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    cap_w: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]

    model.to(device)
    model.eval()
    hooks = []

    def make_hook(li: int):
        def pre_hook(mod, args):
            x_seq = args[0][:, 1:, :].reshape(-1, hidden_size)
            _, tw, ti = mod.router(x_seq)
            cap_x[li].append(x_seq.to(torch.bfloat16).cpu())
            cap_idx[li].append(ti.to(torch.int16).cpu())
            cap_w[li].append(tw.to(torch.bfloat16).cpu())

        return pre_hook

    for li, layer in enumerate(model.model.layers):
        hooks.append(layer.block_sparse_moe.register_forward_pre_hook(make_hook(li)))

    try:
        for s in range(0, cal_ids.shape[0], 2):
            model(input_ids=cal_ids[s : s + 2].to(device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    model.to("cpu")

    if device.startswith("cuda") and torch.cuda.is_available():
        cleanup_gpu()

    xs = [torch.cat(cap_x[li], dim=0).contiguous() for li in range(num_layers)]
    idxs = [torch.cat(cap_idx[li], dim=0).contiguous() for li in range(num_layers)]
    ws = [torch.cat(cap_w[li], dim=0).contiguous() for li in range(num_layers)]
    return xs, idxs, ws, None


def _rank_plan(
    num_layers: int,
) -> tuple[list[int], list[int]]:
    r_gu = [
        704 if l in (0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 22) else (576 if l == 23 else 640)
        for l in range(num_layers)
    ]
    r_d = [384 if l == 23 else 448 for l in range(num_layers)]
    return r_gu, r_d


@register_method("interpolative_svd_3bit")
def compress_three_bit(
    model: nn.Module,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.20,
    device: str = "cuda",
    bits_gu_A: int | None = None,
    bits_gu_C: int | None = None,
    bits_d_A: int | None = None,
    bits_d_C: int | None = None,
    group_size: int = 64,
    had_block: int = 64,
    eb_tau: float = 64.0,
    num_chunks: int = 32,
    affine_boundary_rank: int = 64,
    chunk_experts: int = 8,
    # Healing kwargs
) -> dict[str, Any]:
    t0 = time.perf_counter()
    work_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    num_layers = len(model.model.layers)
    num_experts = int(model.config.num_local_experts)
    hidden_size = int(model.config.hidden_size)
    d_ff = int(model.config.intermediate_size)

    default_bits = 4 if target_keep_ratio >= 0.28 else 3
    b_gu_A = int(bits_gu_A) if bits_gu_A is not None else default_bits
    b_gu_C = int(bits_gu_C) if bits_gu_C is not None else default_bits
    b_d_A = int(bits_d_A) if bits_d_A is not None else default_bits
    b_d_C = int(bits_d_C) if bits_d_C is not None else default_bits
    gsize = int(group_size)
    hblk = int(had_block)

    r_gu_plan, r_d_plan = _rank_plan(num_layers=num_layers)

    print(
        f"[three_bit] Capturing {num_chunks} calibration chunks "
        f"(bits={b_gu_A}/{b_gu_C}/{b_d_A}/{b_d_C}, g={gsize}, "
        f"avg r={sum(r_gu_plan) / num_layers:.0f}/{sum(r_d_plan) / num_layers:.0f})",
        flush=True,
    )
    cap_x, cap_idx, cap_w, teacher_router_logits = _capture_moe_inputs(
        model, calibration, num_chunks=int(num_chunks), device=work_dev
    )
    n_cal_chunks = min(int(num_chunks), int(calibration["cal_input_ids"].shape[0]))
    train_chunks = max(1, (n_cal_chunks * 3) // 4)
    seq_m1 = int(calibration["cal_input_ids"].shape[1]) - 1
    n_tr = train_chunks * seq_m1

    layer_stats: list[dict[str, Any]] = []
    with torch.no_grad():
        for li in range(num_layers):
            t_l = time.perf_counter()
            x_all = cap_x[li].to(device=work_dev, dtype=torch.float32)
            idx_all = cap_idx[li].to(device=work_dev, dtype=torch.long)
            w_all = cap_w[li].to(device=work_dev, dtype=torch.float32)
            x_tr, x_val = x_all[:n_tr], x_all[n_tr:]
            idx_tr, idx_val = idx_all[:n_tr], idx_all[n_tr:]
            w_tr, w_val = w_all[:n_tr], w_all[n_tr:]
            if x_val.shape[0] == 0:
                x_val, idx_val, w_val = x_tr, idx_tr, w_tr

            wg, wu, wd = extract_expert_weights(model.model.layers[li].block_sparse_moe.experts)
            wg, wu, wd = (
                wg.to(work_dev, torch.float32),
                wu.to(work_dev, torch.float32),
                wd.to(work_dev, torch.float32),
            )
            w_gu = torch.cat([wg, wu], dim=1)

            H_in_all, H_h_all = build_routed_hessians(
                x_tr, idx_tr, w_tr, wg, wu, eb_tau=float(eb_tau)
            )

            s_in = make_hadamard_signs(hidden_size, seed=1000 + li, device=work_dev).float()
            s_h = make_hadamard_signs(d_ff, seed=2000 + li, device=work_dev).float()
            s_out = make_hadamard_signs(hidden_size, seed=3000 + li, device=work_dev).float()

            r_gu = r_gu_plan[li]
            r_d = r_d_plan[li]
            gu_Aq, gu_As, gu_Az, gu_Cq, gu_Cs, gu_Cz, gu_ip, w_gu_hat = compress_matrix(
                w_gu,
                H_in_all,
                r_gu,
                b_gu_A,
                b_gu_C,
                s_in,
                None,
                group_size=gsize,
                had_block=hblk,
                chunk_experts=int(chunk_experts),
            )
            d_Aq, d_As, d_Az, d_Cq, d_Cs, d_Cz, d_ip, w_d_hat = compress_matrix(
                wd,
                H_h_all,
                r_d,
                b_d_A,
                b_d_C,
                s_h,
                s_out,
                group_size=gsize,
                had_block=hblk,
                chunk_experts=int(chunk_experts),
            )

            # Fit the least-squares output gain and the validated affine correction
            y_tr = _eval_moe_routed_fp32(x_tr, idx_tr, w_tr, wg, wu, wd)
            y_val = _eval_moe_routed_fp32(x_val, idx_val, w_val, wg, wu, wd)
            x_tr_w, y_tr_w, sc_tr = winsorize_pair(x_tr, y_tr, 5.0)
            x_val_w, y_val_w, sc_val = winsorize_pair(x_val, y_val, 5.0)

            yh_tr = _eval_moe_routed_fp32(
                x_tr, idx_tr, w_tr, w_gu_hat[:, :d_ff], w_gu_hat[:, d_ff:], w_d_hat
            ) * sc_tr.unsqueeze(-1)
            yh_val = _eval_moe_routed_fp32(
                x_val, idx_val, w_val, w_gu_hat[:, :d_ff], w_gu_hat[:, d_ff:], w_d_hat
            ) * sc_val.unsqueeze(-1)

            y_val_e = y_val_w.pow(2).sum().clamp(min=1e-12)
            raw_mse = float((y_val_w - yh_val).pow(2).sum().item() / y_val_e.item())
            g_ols = float(((yh_tr * y_tr_w).sum() / yh_tr.pow(2).sum().clamp(min=1e-12)).item())
            g_ols = max(0.85, min(1.35, g_ols))
            mse_g = float((y_val_w - g_ols * yh_val).pow(2).sum().item() / y_val_e.item())
            if mse_g > raw_mse:
                g_ols = 1.0
                mse_g = raw_mse

            affine_b_e = affine_U = affine_V = affine_b_const = None
            final_mse = mse_g
            r_g_used = 0
            r_tr = y_tr_w - g_ols * yh_tr
            r_val = y_val_w - g_ols * yh_val
            r_g_cand = int(affine_boundary_rank) if li in (0, 1, num_layers - 1) else 0
            cands = (0, r_g_cand) if r_g_cand > 0 else (0,)
            gf = fit_affine_correction(
                x_tr_w,
                r_tr,
                idx_tr,
                w_tr,
                x_val_w,
                r_val,
                idx_val,
                w_val,
                num_experts=num_experts,
                candidate_ranks=cands,
                ridge_rel=2e-2,
            )
            affine_b_e = gf["b_e"]
            best_rk = min(gf["candidates"].keys(), key=lambda k: gf["candidates"][k]["val_err"])
            r_g_used = best_rk
            cand = gf["candidates"][best_rk]
            final_mse = float(cand["val_err"] / y_val_e.item())
            if best_rk > 0:
                affine_U = cand["U"]
                affine_V = cand["V"]
                if affine_b_e is not None:
                    affine_b_e = (affine_b_e.float() + cand["b_const"].float().unsqueeze(0)).to(
                        torch.float16
                    )
                else:
                    affine_b_const = cand["b_const"]

            s_out_scaled = (s_out * g_ols).to(torch.float16).cpu()
            new_mod = ThreeBitInterpolativeExperts(
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=d_ff,
                r_gu=r_gu,
                r_down=r_d,
                bits_gu_A=b_gu_A,
                bits_gu_C=b_gu_C,
                bits_d_A=b_d_A,
                bits_d_C=b_d_C,
                group_size=gsize,
                gu_A_q=gu_Aq,
                gu_A_s=gu_As,
                gu_A_z=gu_Az,
                gu_C_q=gu_Cq,
                gu_C_s=gu_Cs,
                gu_C_z=gu_Cz,
                gu_inv_perm=gu_ip,
                down_A_q=d_Aq,
                down_A_s=d_As,
                down_A_z=d_Az,
                down_C_q=d_Cq,
                down_C_s=d_Cs,
                down_C_z=d_Cz,
                down_inv_perm=d_ip,
                s_in=s_in.to(torch.int8).cpu(),
                s_h=s_h.to(torch.int8).cpu(),
                s_out_scaled=s_out_scaled,
                had_block=hblk,
                affine_b_e=affine_b_e,
                affine_U=affine_U,
                affine_V=affine_V,
                affine_b_const=affine_b_const,
            )

            model.model.layers[li].block_sparse_moe.experts = new_mod
            layer_stats.append(
                {
                    "layer": li,
                    "r_gu": r_gu,
                    "r_down": r_d,
                    "r_affine": r_g_used,
                    "has_be": affine_b_e is not None,
                    "g_ols": round(g_ols, 4),
                    "raw_mse": round(raw_mse, 5),
                    "final_mse": round(final_mse, 5),
                }
            )
            print(
                f"  [three_bit] L{li:02d} ({time.perf_counter() - t_l:.1f}s) r=({r_gu},{r_d}) "
                f"gain={g_ols:.3f} affine rank={r_g_used} mse={raw_mse:.4f}->{final_mse:.4f}",
                flush=True,
            )
            del x_all, idx_all, w_all, wg, wu, wd, w_gu, H_in_all, H_h_all, w_gu_hat, w_d_hat
            if work_dev.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    del cap_x, cap_idx, cap_w
    gc.collect()
    if work_dev.startswith("cuda") and torch.cuda.is_available():
        cleanup_gpu()

    init_sec = round(time.perf_counter() - t0, 2)
    heal_meta: dict[str, Any] = {}
    del teacher_router_logits

    ood_eval = {}

    mean_raw = sum(s["raw_mse"] for s in layer_stats) / max(num_layers, 1)
    mean_fin = sum(s["final_mse"] for s in layer_stats) / max(num_layers, 1)
    avg_rgu = sum(r_gu_plan) / max(num_layers, 1)
    avg_rd = sum(r_d_plan) / max(num_layers, 1)
    return {
        "method": "three_bit_interpolative",
        "factor_mode": "left_interpolative",
        "bits": [b_gu_A, b_gu_C, b_d_A, b_d_C],
        "group_size": gsize,
        "had_C": True,
        "had_latent_B": True,
        "routed_mode": "eb_p2",
        "avg_r_gu": round(avg_rgu, 1),
        "avg_r_down": round(avg_rd, 1),
        "mean_val_mse_raw": round(mean_raw, 5),
        "mean_val_mse_final": round(mean_fin, 5),
        "init_sec": init_sec,
        "total_sec": round(time.perf_counter() - t0, 2),
        "heal": heal_meta,
        "ood_eval": ood_eval,
        "layers": layer_stats,
        "notes": (
            f"3-bit interpolative SVD ({b_gu_A}/{b_gu_C}/{b_d_A}/{b_d_C}b g{gsize}, "
            f"r={avg_rgu:.0f}/{avg_rd:.0f}, mse={mean_raw:.4f}->{mean_fin:.4f})"
        ),
    }
