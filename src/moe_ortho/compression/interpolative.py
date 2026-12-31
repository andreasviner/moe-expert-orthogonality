"""Per-expert interpolative SVD with maxvol (QR with column pivoting) row selection, in bfloat16
and group-quantized form (Table 4)."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_ortho.common import cleanup_gpu, extract_expert_weights
from moe_ortho.compression.distillation import (
    compute_winsorized_hidden_covs,
    load_distill_cache,
    run_distill_kl_loop,
)
from moe_ortho.compression.registry import register_method
from moe_ortho.linalg import (
    batched_whitened_svd_per_expert,
    compute_batched_cholesky_whitener,
    compute_cholesky_whitener,
    winsorize,
)
from moe_ortho.quantization import (
    exact_group_quant_matrix_bytes,
    pack_quantize_group,
    unpack_dequantize_group_batched,
)


@torch.no_grad()
def select_pivots_qrcp(U: torch.Tensor) -> torch.Tensor:
    """Fast vectorized pivoted Gram-Schmidt on rows of U [m, r] -> r well-conditioned row indices."""
    m, r = U.shape
    work = U.float().clone()
    row_norms_sq = (work * work).sum(dim=1)
    pivots = torch.empty(r, dtype=torch.long, device=U.device)
    used = torch.zeros(m, dtype=torch.bool, device=U.device)

    for k in range(r):
        scores = row_norms_sq.masked_fill(used, -1.0)
        idx = int(torch.argmax(scores).item())
        pivots[k] = idx
        used[idx] = True
        v = work[idx]
        vn = v.norm().clamp(min=1e-12)
        q = v / vn
        proj = work @ q
        work = work - proj.unsqueeze(1) * q.unsqueeze(0)
        row_norms_sq = (row_norms_sq - proj * proj).clamp(min=0.0)
    return pivots


def invert_permutation(perm: torch.Tensor) -> torch.Tensor:
    """Return inv_perm such that x[perm][inv_perm] == x (and out[i] = cat[inv_perm[i]])."""
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.shape[0], dtype=perm.dtype, device=perm.device)
    return inv


@torch.no_grad()
def interpolative_form(
    U: torch.Tensor,
    V: torch.Tensor,
    maxvol_tol: float = 1.02,
    maxvol_iters: int = 80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Zero-cost left bilinear gauge fixing on U [m, r], V [r, n] (m >= r):

    Finds permutation perm = [piv; rest] and inv_perm so that:
      (U @ V)[i, :] == ([V_tilde; C_rem @ V_tilde])[inv_perm[i], :]
    where:
      C_rem   = U[rest] @ U[piv]^{-1}  of shape [m - r, r]
      V_tilde = U[piv] @ V             of shape [r, n]

    With mode="maxvol", every entry satisfies |C_rem[i, j]| <= maxvol_tol (default 1.02).
    """
    m, r = U.shape
    if r == 0:
        perm = torch.arange(m, dtype=torch.long, device=U.device)
        return (
            torch.zeros((m, 0), dtype=torch.float32, device=U.device),
            torch.zeros((0, V.shape[1]), dtype=torch.float32, device=U.device),
            perm,
            perm.clone(),
            {"cond_Ua": 1.0, "max_abs_C": 0.0, "maxvol_swaps": 0.0},
        )
    if m < r:
        raise ValueError(f"gauge_fix_left requires m >= r, got m={m}, r={r}")

    Uf = U.float()
    Vf = V.float()

    if m == r:
        perm = torch.arange(m, dtype=torch.long, device=U.device)
        C_rem = torch.zeros((0, r), dtype=torch.float32, device=U.device)
        V_tilde = Uf @ Vf
        return (
            C_rem,
            V_tilde,
            perm,
            perm.clone(),
            {"cond_Ua": 1.0, "max_abs_C": 0.0, "maxvol_swaps": 0.0},
        )

    swaps = 0
    Q_u, _ = torch.linalg.qr(Uf, mode="reduced")
    piv = select_pivots_qrcp(Q_u)
    Qa = Q_u[piv]
    try:
        C = torch.linalg.solve(Qa.T, Q_u.T).T
    except RuntimeError:
        C = Q_u @ torch.linalg.pinv(Qa)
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

    Ua = Uf[piv]
    Ub = Uf[rest]
    try:
        C_rem = torch.linalg.solve(Ua.T, Ub.T).T
    except RuntimeError:
        C_rem = Ub @ torch.linalg.pinv(Ua)
    V_tilde = Ua @ Vf

    inv_perm = invert_permutation(perm)
    svals = torch.linalg.svdvals(Ua)
    cond = float((svals[0] / svals[-1].clamp(min=1e-12)).item())
    max_c = float(C_rem.abs().max().item()) if C_rem.numel() > 0 else 0.0
    stats = {"cond_Ua": cond, "max_abs_C": max_c, "maxvol_swaps": float(swaps)}
    return C_rem.contiguous(), V_tilde.contiguous(), perm.contiguous(), inv_perm.contiguous(), stats


@torch.no_grad()
def interpolative_form_right(
    U: torch.Tensor,
    V: torch.Tensor,
    maxvol_tol: float = 1.02,
    maxvol_iters: int = 80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Zero-cost right bilinear gauge fixing on U [m, r], V [r, n] (n >= r):

    Applies left gauge fixing to (V^T, U^T), producing:
      U_tilde: [m, r]
      C_rem:   [r, n - r]
      perm, inv_perm: [n]
    such that (U @ V)[:, j] == ([U_tilde, U_tilde @ C_rem])[:, inv_perm[j]].
    """
    C_t, U_t, perm, inv_perm, stats = interpolative_form(
        V.T, U.T, maxvol_tol=maxvol_tol, maxvol_iters=maxvol_iters
    )
    return U_t.T.contiguous(), C_t.T.contiguous(), perm, inv_perm, stats


def exact_layer_bytes(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    r_gu: int,
    r_d: int,
    num_super: int = 0,
    elem_bytes: int = 2,
) -> int:
    """Exact tensor bytes matching `module_storage_stats(InterpolativeExperts)`."""
    e_c = num_experts - num_super
    d_gu = 2 * intermediate_size
    # Compressed experts: gu_V_tilde [e_c, r_gu, hidden], gu_C_rem [e_c, d_gu - r_gu, r_gu]
    # down_V_tilde [e_c, r_d, d_ff], down_C_rem [e_c, hidden - r_d, r_d]
    gu_elems = e_c * (r_gu * hidden_size + (d_gu - r_gu) * r_gu)
    d_elems = e_c * (r_d * intermediate_size + (hidden_size - r_d) * r_d)
    total = (gu_elems + d_elems) * elem_bytes
    if e_c > 0:
        # int16 inv_perm buffers: gu [e_c, d_gu], down [e_c, hidden]
        total += e_c * (d_gu + hidden_size) * 2
    if num_super > 0:
        # Exact bf16 super experts + int16 expert_slot [num_experts]
        total += num_super * 3 * hidden_size * intermediate_size * elem_bytes
        total += num_experts * 2
    return int(total)


def solve_ranks(
    target_keep_ratio: float,
    num_experts: int = 32,
    hidden_size: int = 1024,
    intermediate_size: int = 512,
    num_super: int = 0,
    down_ratio_bias: float = 1.0,
) -> tuple[int, int]:
    """Solve (r_gu, r_d) for InterpolativeExperts fitting strictly within target_keep_ratio."""
    orig_bytes = num_experts * 3 * hidden_size * intermediate_size * 2
    target_bytes = int(orig_bytes * float(target_keep_ratio))
    e_c = num_experts - num_super
    if e_c <= 0:
        return 0, 0

    max_gu = min(2 * intermediate_size, hidden_size)
    max_d = min(hidden_size, intermediate_size)

    best_pair = (1, 1)
    best_used = -1
    # Search clean integer r_d and corresponding maximal r_gu
    for r_d in range(1, max_d + 1):
        # Target r_gu proportional to r_d / down_ratio_bias
        r_gu_est = int(round(r_d / max(down_ratio_bias, 0.25)))
        for delta in (0, -1, 1, -2, 2):
            r_gu = max(1, min(max_gu, r_gu_est + delta))
            b = exact_layer_bytes(
                num_experts, hidden_size, intermediate_size, r_gu, r_d, num_super=num_super
            )
            if b <= target_bytes and b > best_used:
                best_used = b
                best_pair = (r_gu, r_d)
    # Fine-tune r_gu upward while staying <= target_bytes
    r_gu, r_d = best_pair
    while r_gu < max_gu:
        b_next = exact_layer_bytes(
            num_experts, hidden_size, intermediate_size, r_gu + 1, r_d, num_super=num_super
        )
        if b_next <= target_bytes:
            r_gu += 1
        else:
            break
    return r_gu, r_d


class InterpolativeExperts(nn.Module):
    """bfloat16 per-expert interpolative SVD (maxvol), with optional uncompressed super experts."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        gu_V_tilde: torch.Tensor,  # [E_c, r_gu, d_model]
        gu_C_rem: torch.Tensor,  # [E_c, 2*d_ff - r_gu, r_gu]
        down_V_tilde: torch.Tensor,  # [E_c, r_d, d_ff]
        down_C_rem: torch.Tensor,  # [E_c, d_model - r_d, r_d]
        gu_inv_perm: torch.Tensor | None = None,  # [E_c, 2*d_ff] int16 or None
        down_inv_perm: torch.Tensor | None = None,  # [E_c, d_model] int16 or None
        super_gate_up: torch.Tensor | None = None,  # [S, 2*d_ff, d_model] or None
        super_down: torch.Tensor | None = None,  # [S, d_model, d_ff] or None
        expert_slot: torch.Tensor | None = None,  # [E] int16 (>=0 comp, <0 super) or None
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.act_fn = nn.SiLU()
        self.r_gu = int(gu_V_tilde.shape[1])
        self.r_d = int(down_V_tilde.shape[1])

        self.gu_V_tilde = nn.Parameter(gu_V_tilde.to(dtype=dtype).contiguous())
        self.gu_C_rem = nn.Parameter(gu_C_rem.to(dtype=dtype).contiguous())
        self.down_V_tilde = nn.Parameter(down_V_tilde.to(dtype=dtype).contiguous())
        self.down_C_rem = nn.Parameter(down_C_rem.to(dtype=dtype).contiguous())

        if gu_inv_perm is not None:
            self.register_buffer("gu_inv_perm", gu_inv_perm.to(torch.int16).contiguous())
        else:
            self.gu_inv_perm = None
        if down_inv_perm is not None:
            self.register_buffer("down_inv_perm", down_inv_perm.to(torch.int16).contiguous())
        else:
            self.down_inv_perm = None

        self.has_super = (
            super_gate_up is not None and super_down is not None and super_gate_up.shape[0] > 0
        )
        if self.has_super:
            assert expert_slot is not None
            self.super_gate_up = nn.Parameter(super_gate_up.to(dtype=dtype).contiguous())
            self.super_down = nn.Parameter(super_down.to(dtype=dtype).contiguous())
            self.register_buffer("expert_slot", expert_slot.to(torch.int16).contiguous())
        else:
            self.super_gate_up = None
            self.super_down = None
            self.expert_slot = None

    def _forward_interpolative_linear(
        self,
        x: torch.Tensor,
        V_tilde: torch.Tensor,
        C_rem: torch.Tensor,
        inv_perm: torch.Tensor | None,
    ) -> torch.Tensor:
        z = F.linear(x, V_tilde)  # [n, r]
        if C_rem.shape[0] > 0:
            y_rest = F.linear(z, C_rem)  # [n, d_out - r]
            y = torch.cat([z, y_rest], dim=-1)
        else:
            y = z
        if inv_perm is not None:
            y = y.index_select(-1, inv_perm.long())
        return y

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            x = hidden_states[token_idx]

            if self.has_super:
                slot = int(self.expert_slot[e].item())
            else:
                slot = e

            if slot < 0:
                s_idx = -slot - 1
                gu = F.linear(x, self.super_gate_up[s_idx])
                gate, up = gu.chunk(2, dim=-1)
                h = self.act_fn(gate) * up
                out = F.linear(h, self.super_down[s_idx])
            else:
                gu_ip = self.gu_inv_perm[slot] if self.gu_inv_perm is not None else None
                dn_ip = self.down_inv_perm[slot] if self.down_inv_perm is not None else None
                gu = self._forward_interpolative_linear(
                    x, self.gu_V_tilde[slot], self.gu_C_rem[slot], gu_ip
                )
                gate, up = gu.chunk(2, dim=-1)
                h = self.act_fn(gate) * up
                out = self._forward_interpolative_linear(
                    h, self.down_V_tilde[slot], self.down_C_rem[slot], dn_ip
                )

            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


def exact_quantized_layer_bytes(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    r_gu: int,
    r_d: int,
    bits_gu: int = 4,
    bits_d: int = 4,
    group_size: int = 64,
    num_super: int = 0,
) -> int:
    """Exact byte count matching `module_storage_stats(QuantizedInterpolativeExperts)`."""
    e_c = num_experts - num_super
    d_gu = 2 * intermediate_size
    total = 0
    if e_c > 0:
        b_gu_v = exact_group_quant_matrix_bytes(r_gu, hidden_size, bits_gu, group_size)
        b_gu_c = (
            exact_group_quant_matrix_bytes(d_gu - r_gu, r_gu, bits_gu, group_size)
            if d_gu > r_gu
            else 0
        )
        b_d_v = exact_group_quant_matrix_bytes(r_d, intermediate_size, bits_d, group_size)
        b_d_c = (
            exact_group_quant_matrix_bytes(hidden_size - r_d, r_d, bits_d, group_size)
            if hidden_size > r_d
            else 0
        )
        total += e_c * (b_gu_v + b_gu_c + b_d_v + b_d_c)
        total += e_c * (d_gu + hidden_size) * 2
    if num_super > 0:
        total += num_super * 3 * hidden_size * intermediate_size * 2
        total += num_experts * 2
    return int(total)


def solve_quantized_ranks(
    target_keep_ratio: float,
    bits_gu: int = 4,
    bits_d: int = 4,
    group_size: int = 64,
    num_experts: int = 32,
    hidden_size: int = 1024,
    intermediate_size: int = 512,
    num_super: int = 0,
    down_frac_target: float = 0.85,
) -> tuple[int, int]:
    """Solve clean multiple-of-16/32 ranks (r_gu, r_d) for quantized interpolative SVD fitting target_keep_ratio."""
    orig_bytes = num_experts * 3 * hidden_size * intermediate_size * 2
    target_bytes = int(orig_bytes * float(target_keep_ratio))
    max_gu = min(2 * intermediate_size, hidden_size)
    max_d = min(hidden_size, intermediate_size)
    step = 16 if max_d >= 64 else 2

    best_pair = (step, step)
    best_score = -1e18
    for r_d in range(step, max_d + 1, step):
        # Quick check if even minimal r_gu fits
        b_min = exact_quantized_layer_bytes(
            num_experts,
            hidden_size,
            intermediate_size,
            step,
            r_d,
            bits_gu,
            bits_d,
            group_size,
            num_super=num_super,
        )
        if b_min > target_bytes:
            break
        # Find maximal r_gu for this r_d
        r_gu_best = step
        for r_gu in range(step, max_gu + 1, step):
            b = exact_quantized_layer_bytes(
                num_experts,
                hidden_size,
                intermediate_size,
                r_gu,
                r_d,
                bits_gu,
                bits_d,
                group_size,
                num_super=num_super,
            )
            if b <= target_bytes:
                r_gu_best = r_gu
            else:
                break
        # Score balanced fractional rank coverage (prioritizing down_proj rank retention)
        frac_d = r_d / float(max_d)
        frac_gu = r_gu_best / float(max_gu)
        # Concave utility rewarding both high down coverage and high gu coverage
        score = (
            1.25 * math.log(frac_d + 0.05)
            + 1.0 * math.log(frac_gu + 0.05)
            - 0.15 * abs(frac_d - min(1.0, down_frac_target))
        )
        if score > best_score:
            best_score = score
            best_pair = (r_gu_best, r_d)
    return best_pair


class QuantizedInterpolativeExperts(nn.Module):
    """Group-quantized (int8/int4/int3) per-expert interpolative SVD, with optional uncompressed super experts."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        r_gu: int,
        r_d: int,
        bits_gu: int,
        bits_d: int,
        gu_v_packed: torch.Tensor,
        gu_v_scale: torch.Tensor,
        gu_v_zero: torch.Tensor,
        gu_v_eff_g: int,
        gu_c_packed: torch.Tensor | None,
        gu_c_scale: torch.Tensor | None,
        gu_c_zero: torch.Tensor | None,
        gu_c_eff_g: int,
        d_v_packed: torch.Tensor,
        d_v_scale: torch.Tensor,
        d_v_zero: torch.Tensor,
        d_v_eff_g: int,
        d_c_packed: torch.Tensor | None,
        d_c_scale: torch.Tensor | None,
        d_c_zero: torch.Tensor | None,
        d_c_eff_g: int,
        gu_inv_perm: torch.Tensor | None = None,
        down_inv_perm: torch.Tensor | None = None,
        super_gate_up: torch.Tensor | None = None,
        super_down: torch.Tensor | None = None,
        expert_slot: torch.Tensor | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.r_gu = int(r_gu)
        self.r_d = int(r_d)
        self.bits_gu = int(bits_gu)
        self.bits_d = int(bits_d)
        self.gu_v_eff_g = int(gu_v_eff_g)
        self.gu_c_eff_g = int(gu_c_eff_g)
        self.d_v_eff_g = int(d_v_eff_g)
        self.d_c_eff_g = int(d_c_eff_g)
        self.act_fn = nn.SiLU()

        self.register_buffer("gu_v_packed", gu_v_packed.contiguous())
        self.register_buffer("gu_v_scale", gu_v_scale.to(torch.float16).contiguous())
        self.register_buffer("gu_v_zero", gu_v_zero.to(torch.float16).contiguous())

        self.has_gu_c = gu_c_packed is not None and gu_c_packed.numel() > 0
        if self.has_gu_c:
            self.register_buffer("gu_c_packed", gu_c_packed.contiguous())
            self.register_buffer("gu_c_scale", gu_c_scale.to(torch.float16).contiguous())
            self.register_buffer("gu_c_zero", gu_c_zero.to(torch.float16).contiguous())
        else:
            self.gu_c_packed = None
            self.gu_c_scale = None
            self.gu_c_zero = None

        self.register_buffer("d_v_packed", d_v_packed.contiguous())
        self.register_buffer("d_v_scale", d_v_scale.to(torch.float16).contiguous())
        self.register_buffer("d_v_zero", d_v_zero.to(torch.float16).contiguous())

        self.has_d_c = d_c_packed is not None and d_c_packed.numel() > 0
        if self.has_d_c:
            self.register_buffer("d_c_packed", d_c_packed.contiguous())
            self.register_buffer("d_c_scale", d_c_scale.to(torch.float16).contiguous())
            self.register_buffer("d_c_zero", d_c_zero.to(torch.float16).contiguous())
        else:
            self.d_c_packed = None
            self.d_c_scale = None
            self.d_c_zero = None

        if gu_inv_perm is not None:
            self.register_buffer("gu_inv_perm", gu_inv_perm.to(torch.int16).contiguous())
        else:
            self.gu_inv_perm = None
        if down_inv_perm is not None:
            self.register_buffer("down_inv_perm", down_inv_perm.to(torch.int16).contiguous())
        else:
            self.down_inv_perm = None

        self.has_super = (
            super_gate_up is not None and super_down is not None and super_gate_up.shape[0] > 0
        )
        if self.has_super:
            assert expert_slot is not None
            self.super_gate_up = nn.Parameter(super_gate_up.to(dtype=dtype).contiguous())
            self.super_down = nn.Parameter(super_down.to(dtype=dtype).contiguous())
            self.register_buffer("expert_slot", expert_slot.to(torch.int16).contiguous())
        else:
            self.super_gate_up = None
            self.super_down = None
            self.expert_slot = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        out_dtype = hidden_states.dtype
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        active_es = [
            int(idx[0].item()) for idx in expert_hit if int(idx[0].item()) < self.num_experts
        ]
        if not active_es:
            return final_hidden_states

        comp_es: list[int] = []
        comp_slots: list[int] = []
        super_es: list[tuple[int, int]] = []
        for e in active_es:
            slot = int(self.expert_slot[e].item()) if self.has_super else e
            if slot < 0:
                super_es.append((e, -slot - 1))
            else:
                comp_es.append(e)
                comp_slots.append(slot)

        # Vectorized batched dequantization for all active compressed experts in 1 GPU pass
        if comp_slots:
            s_idx_t = torch.tensor(comp_slots, dtype=torch.long, device=hidden_states.device)
            gu_v_all = unpack_dequantize_group_batched(
                self.gu_v_packed[s_idx_t],
                self.gu_v_scale[s_idx_t],
                self.gu_v_zero[s_idx_t],
                self.hidden_size,
                self.bits_gu,
                self.gu_v_eff_g,
                out_dtype,
            )
            gu_c_all = (
                unpack_dequantize_group_batched(
                    self.gu_c_packed[s_idx_t],
                    self.gu_c_scale[s_idx_t],
                    self.gu_c_zero[s_idx_t],
                    self.r_gu,
                    self.bits_gu,
                    self.gu_c_eff_g,
                    out_dtype,
                )
                if self.has_gu_c
                else None
            )
            d_v_all = unpack_dequantize_group_batched(
                self.d_v_packed[s_idx_t],
                self.d_v_scale[s_idx_t],
                self.d_v_zero[s_idx_t],
                self.intermediate_size,
                self.bits_d,
                self.d_v_eff_g,
                out_dtype,
            )
            d_c_all = (
                unpack_dequantize_group_batched(
                    self.d_c_packed[s_idx_t],
                    self.d_c_scale[s_idx_t],
                    self.d_c_zero[s_idx_t],
                    self.r_d,
                    self.bits_d,
                    self.d_c_eff_g,
                    out_dtype,
                )
                if self.has_d_c
                else None
            )

            for pos_i, (e, slot) in enumerate(zip(comp_es, comp_slots)):
                top_k_pos, token_idx = torch.where(expert_mask[e])
                x = hidden_states[token_idx]
                z_gu = F.linear(x, gu_v_all[pos_i])
                if gu_c_all is not None:
                    gu = torch.cat([z_gu, F.linear(z_gu, gu_c_all[pos_i])], dim=-1)
                else:
                    gu = z_gu
                if self.gu_inv_perm is not None:
                    gu = gu.index_select(-1, self.gu_inv_perm[slot].long())
                gate, up = gu.chunk(2, dim=-1)
                h = self.act_fn(gate) * up

                z_d = F.linear(h, d_v_all[pos_i])
                if d_c_all is not None:
                    out = torch.cat([z_d, F.linear(z_d, d_c_all[pos_i])], dim=-1)
                else:
                    out = z_d
                if self.down_inv_perm is not None:
                    out = out.index_select(-1, self.down_inv_perm[slot].long())

                out = out * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        for e, s_slot in super_es:
            top_k_pos, token_idx = torch.where(expert_mask[e])
            x = hidden_states[token_idx]
            gu = F.linear(x, self.super_gate_up[s_slot])
            gate, up = gu.chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            out = F.linear(h, self.super_down[s_slot])
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


@torch.no_grad()
def collect_input_covs_and_super_experts(
    model: nn.Module,
    calibration: dict[str, Any],
    num_chunks: int = 32,
    num_super_experts: int = 0,
    device: str = "cuda",
) -> tuple[list[torch.Tensor], dict[int, list[int]], list[dict[str, Any]]]:
    """Stream cal_input_ids through Granite on GPU to get:
    1. Clean seq32 Winsorized (5x median) input covariances [D, D] per layer (no pos=0 oversampling).
    2. Super-expert map {layer_idx: [expert_ids]} ranked by `super_metric`.
    """
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    num_layers = len(model.model.layers)
    E = model.config.num_local_experts
    D = model.config.hidden_size
    cal_ids = calibration["cal_input_ids"][:num_chunks]

    cov_in = [torch.zeros((D, D), dtype=torch.float64) for _ in range(num_layers)]
    n_tok_l = [0 for _ in range(num_layers)]
    max_y = torch.zeros((num_layers, E), dtype=torch.float32)
    max_h = torch.zeros((num_layers, E), dtype=torch.float32)

    model.to(dev)
    model.eval()

    def make_hook(l_idx: int):
        def pre_hook(module, args):
            x = args[0].reshape(-1, D)
            xw = winsorize(x, mult=5.0)
            cov_in[l_idx] += (xw.T @ xw).cpu().double()
            n_tok_l[l_idx] += int(x.shape[0])

            if num_super_experts > 0:
                _, _, top_k_idx = module.router(x)
                gu_w = module.experts.gate_up_proj
                dn_w = module.experts.down_proj
                for e in range(E):
                    ti, _ = torch.where(top_k_idx == e)
                    if ti.numel() == 0:
                        continue
                    gu = F.linear(x[ti], gu_w[e])
                    g, u = gu.chunk(2, dim=-1)
                    h = (F.silu(g) * u).float()
                    mh = float(h.abs().max().item())
                    if mh > max_h[l_idx, e]:
                        max_h[l_idx, e] = mh
                    y = F.linear(h.to(dn_w.dtype), dn_w[e]).float()
                    my = float(y.abs().max().item())
                    if my > max_y[l_idx, e]:
                        max_y[l_idx, e] = my

        return pre_hook

    hooks = [
        layer.block_sparse_moe.register_forward_pre_hook(make_hook(i))
        for i, layer in enumerate(model.model.layers)
    ]
    try:
        bs = 4
        for st in range(0, cal_ids.shape[0], bs):
            model(input_ids=cal_ids[st : st + bs].to(dev), use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    model.to("cpu")
    cleanup_gpu()

    cov_list = [(cov_in[l] / max(n_tok_l[l], 1)).float() for l in range(num_layers)]
    super_map: dict[int, list[int]] = {l: [] for l in range(num_layers)}
    top_super_meta: list[dict[str, Any]] = []

    if num_super_experts > 0:
        score_mat = max_y
        flat_vals, flat_idx = torch.topk(
            score_mat.flatten(), k=min(int(num_super_experts), num_layers * E)
        )
        for val, idx in zip(flat_vals.tolist(), flat_idx.tolist()):
            l_i = int(idx) // E
            e_i = int(idx) % E
            super_map[l_i].append(e_i)
            top_super_meta.append({"layer": l_i, "expert": e_i, "score": round(float(val), 3)})
        for l_i in super_map:
            super_map[l_i].sort()

    return cov_list, super_map, top_super_meta


def build_expert_slot_map(
    num_experts: int, super_ids: Sequence[int]
) -> tuple[list[int], list[int], torch.Tensor | None]:
    """Split experts into (comp_ids, super_ids) and optional int16 slot map (>=0 comp, <0 super)."""
    super_set = set(int(e) for e in super_ids)
    super_list = sorted(super_set)
    comp_list = [e for e in range(num_experts) if e not in super_set]
    if not super_list:
        return comp_list, [], None
    slot = torch.empty(num_experts, dtype=torch.int16)
    for c_i, e in enumerate(comp_list):
        slot[e] = c_i
    for s_i, e in enumerate(super_list):
        slot[e] = -(s_i + 1)
    return comp_list, super_list, slot


@torch.no_grad()
def compute_variance_match_gain(
    orig_experts: nn.Module,
    comp_experts: nn.Module,
    layer_cal: dict[str, Any],
    device: str = "cuda",
    clip_range: tuple[float, float] = (0.90, 1.35),
) -> float:
    """Compute Winsorized closed-form variance-matching gain gamma = ||y_ref|| / ||y_comp||."""
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    x = layer_cal["sample_inputs"].to(device=dev, dtype=torch.bfloat16)
    idx = layer_cal["sample_topk_index"].to(device=dev, dtype=torch.long)
    tw = layer_cal["sample_topk_weights"].to(device=dev, dtype=torch.bfloat16)

    # Winsorize outlier tokens so L5/L23 spikes don't distort gain
    norms = x.float().norm(dim=-1)
    keep = norms <= 5.0 * norms.median().clamp(min=1e-6)
    if int(keep.sum().item()) >= 16:
        x = x[keep]
        idx = idx[keep]
        tw = tw[keep]

    orig_experts.to(dev)
    comp_experts.to(dev)
    y_ref = orig_experts(x, idx, tw).float()
    y_comp = comp_experts(x, idx, tw).float()
    orig_experts.to("cpu")
    comp_experts.to("cpu")

    n_ref = float(y_ref.norm().item())
    n_comp = float(y_comp.norm().item())
    if n_comp < 1e-8 or n_ref < 1e-8:
        return 1.0
    gamma = n_ref / n_comp
    return float(max(clip_range[0], min(clip_range[1], gamma)))


def _distill_experts(
    model: nn.Module,
    distill_cache: dict[str, Any],
    steps: int = 160,
    lr: float = 1e-3,
    device: str = "cuda",
    label: str = "kd",
) -> dict[str, Any]:
    """Zero-dropout Teacher-KL healing for pure-bf16 expert modules + routers via SafeFactoredAdafactor.

    Strictly freezes protected Super Experts (`super_gate_up`, `super_down`) so L05.E04 / L23.E21
    attention sinks are never destabilized, and applies `lr_mult=0.5` to the interpolative `C_rem` factors to
    account for their `cond(U_a)` Jacobian amplification.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    main_params: list[nn.Parameter] = []
    crem_params: list[nn.Parameter] = []
    router_params: list[nn.Parameter] = []
    for layer in model.model.layers:
        for name, p in layer.block_sparse_moe.experts.named_parameters():
            if "super_" in name:
                p.requires_grad_(False)
                continue
            p.requires_grad_(True)
            if "C_rem" in name:
                crem_params.append(p)
            else:
                main_params.append(p)
        for p in layer.block_sparse_moe.router.parameters():
            p.requires_grad_(True)
            router_params.append(p)

    param_groups = [{"params": main_params, "lr_mult": 1.0, "eps2_floor": 1e-3}]
    if crem_params:
        param_groups.append({"params": crem_params, "lr_mult": 0.5, "eps2_floor": 1e-3})
    if router_params:
        param_groups.append({"params": router_params, "lr_mult": 0.25, "eps2_floor": 1e-3})

    res = run_distill_kl_loop(
        model=model,
        param_groups=param_groups,
        distill_cache=distill_cache,
        device=device,
        steps=steps,
        lr=lr,
        micro_batch=2,
        grad_accum=1,
        eval_every=max(16, steps // 5),
        log_prefix=label,
    )
    for p in model.parameters():
        p.requires_grad_(False)
    return res


@register_method("interpolative_svd")
def compress_interpolative(
    model: nn.Module,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    num_super_experts: int = 0,
    down_ratio_bias: float = 1.0,
    damping_ratio: float = 1e-2,
    variance_match: bool = True,
    kd_steps: int = 0,
    kd_lr: float = 2e-3,
) -> dict[str, Any]:
    """Compress Granite-1B experts with bfloat16 per-expert interpolative SVD."""
    t0 = time.perf_counter()
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    len(model.model.layers)
    E = model.config.num_local_experts
    D = model.config.hidden_size
    d_ff = model.config.intermediate_size
    cov_in_list, super_map, super_meta = collect_input_covs_and_super_experts(
        model,
        calibration,
        num_chunks=32,
        num_super_experts=int(num_super_experts),
        device=dev,
    )

    layer_ranks: list[tuple[int, int]] = []
    gains: list[float] = []
    max_abs_c_global = 0.0

    for l_idx, layer in enumerate(model.model.layers):
        orig_exp = layer.block_sparse_moe.experts
        w_gate, w_up, w_down = extract_expert_weights(orig_exp)
        w_gu = torch.cat([w_gate, w_up], dim=1)  # [E, 2*d_ff, D]
        layer_cal = calibration["layers"][l_idx]

        s_ids = super_map[l_idx]
        comp_ids, super_ids, slot_map = build_expert_slot_map(E, s_ids)
        r_gu, r_d = solve_ranks(
            target_keep_ratio=target_keep_ratio,
            num_experts=E,
            hidden_size=D,
            intermediate_size=d_ff,
            num_super=len(super_ids),
            down_ratio_bias=down_ratio_bias,
        )
        layer_ranks.append((r_gu, r_d))

        L_in, Linv_in = compute_cholesky_whitener(cov_in_list[l_idx], damping_ratio=damping_ratio)
        cov_h = compute_winsorized_hidden_covs(w_gate, w_up, layer_cal, device=dev)
        L_h, Linv_h, _ = compute_batched_cholesky_whitener(cov_h, damping_ratio=damping_ratio)

        # Compress only `comp_ids`
        c_idx_t = torch.tensor(comp_ids, dtype=torch.long)
        a_gu, b_gu = batched_whitened_svd_per_expert(
            w_gu[c_idx_t], L_in, Linv_in, ranks=r_gu, svd_device=dev, balance_factors=True
        )
        a_d, b_d = batched_whitened_svd_per_expert(
            w_down[c_idx_t],
            L_h[c_idx_t],
            Linv_h[c_idx_t],
            ranks=r_d,
            svd_device=dev,
            balance_factors=True,
        )

        gu_c_list, gu_v_list, gu_ip_list = [], [], []
        d_c_list, d_v_list, d_ip_list = [], [], []
        for i in range(len(comp_ids)):
            cr, vt, _, ip, st = interpolative_form(b_gu[i].to(dev), a_gu[i].to(dev))
            max_abs_c_global = max(max_abs_c_global, st["max_abs_C"])
            gu_c_list.append(cr.cpu())
            gu_v_list.append(vt.cpu())
            gu_ip_list.append(ip.to(torch.int16).cpu())

            cr_d, vt_d, _, ip_d, st_d = interpolative_form(b_d[i].to(dev), a_d[i].to(dev))
            max_abs_c_global = max(max_abs_c_global, st_d["max_abs_C"])
            d_c_list.append(cr_d.cpu())
            d_v_list.append(vt_d.cpu())
            d_ip_list.append(ip_d.to(torch.int16).cpu())

        s_gu = w_gu[super_ids].clone() if super_ids else None
        s_dn = w_down[super_ids].clone() if super_ids else None

        new_exp = InterpolativeExperts(
            num_experts=E,
            hidden_size=D,
            intermediate_size=d_ff,
            gu_V_tilde=torch.stack(gu_v_list, dim=0),
            gu_C_rem=torch.stack(gu_c_list, dim=0),
            down_V_tilde=torch.stack(d_v_list, dim=0),
            down_C_rem=torch.stack(d_c_list, dim=0),
            gu_inv_perm=torch.stack(gu_ip_list, dim=0),
            down_inv_perm=torch.stack(d_ip_list, dim=0),
            super_gate_up=s_gu,
            super_down=s_dn,
            expert_slot=slot_map,
            dtype=torch.bfloat16,
        )

        if variance_match:
            gamma = compute_variance_match_gain(orig_exp, new_exp, layer_cal, device=dev)
            with torch.no_grad():
                new_exp.down_V_tilde.mul_(gamma)
                if new_exp.has_super and new_exp.super_down is not None:
                    # Keep protected Super Experts exact; only compressed down_V_tilde is scaled
                    pass
            gains.append(round(gamma, 4))

        layer.block_sparse_moe.experts = new_exp
        del orig_exp

    cleanup_gpu()

    kd_meta: dict[str, Any] = {}
    if int(kd_steps) > 0:
        d_cache = load_distill_cache("wt2")
        kd_meta = _distill_experts(
            model,
            d_cache,
            steps=int(kd_steps),
            lr=float(kd_lr),
            device=dev,
            label="interpolative_kd",
        )

    avg_rgu = sum(x[0] for x in layer_ranks) / max(len(layer_ranks), 1)
    avg_rd = sum(x[1] for x in layer_ranks) / max(len(layer_ranks), 1)
    avg_gain = sum(gains) / max(len(gains), 1) if gains else 1.0
    note = (
        f"Interpolative SVD bf16 (maxvol, rgu={avg_rgu:.0f}, rd={avg_rd:.0f}, "
        f"sup={int(num_super_experts)}, vm={avg_gain:.3f}, kd={int(kd_steps)})"
    )
    return {
        "selection": "maxvol",
        "avg_r_gu": round(avg_rgu, 2),
        "avg_r_d": round(avg_rd, 2),
        "num_super_experts": int(num_super_experts),
        "super_experts": super_meta,
        "max_abs_C_global": round(max_abs_c_global, 4),
        "avg_var_match_gain": round(avg_gain, 4),
        "kd": kd_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "notes": note,
    }


@register_method("interpolative_svd_int8")
def compress_interpolative_quantized(
    model: nn.Module,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.30,
    device: str = "cuda",
    bits_gu: int = 4,
    bits_d: int = 4,
    group_size: int = 64,
    down_frac_target: float = 0.85,
    num_super_experts: int = 0,
    damping_ratio: float = 1e-2,
    variance_match: bool = True,
) -> dict[str, Any]:
    """Compress Granite-1B experts with group-quantized per-expert interpolative SVD."""
    t0 = time.perf_counter()
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    len(model.model.layers)
    E = model.config.num_local_experts
    D = model.config.hidden_size
    d_ff = model.config.intermediate_size
    cov_in_list, super_map, super_meta = collect_input_covs_and_super_experts(
        model,
        calibration,
        num_chunks=32,
        num_super_experts=int(num_super_experts),
        device=dev,
    )

    layer_ranks: list[tuple[int, int]] = []
    gains: list[float] = []

    for l_idx, layer in enumerate(model.model.layers):
        orig_exp = layer.block_sparse_moe.experts
        w_gate, w_up, w_down = extract_expert_weights(orig_exp)
        w_gu = torch.cat([w_gate, w_up], dim=1)
        layer_cal = calibration["layers"][l_idx]

        s_ids = super_map[l_idx]
        comp_ids, super_ids, slot_map = build_expert_slot_map(E, s_ids)
        r_gu, r_d = solve_quantized_ranks(
            target_keep_ratio=target_keep_ratio,
            bits_gu=int(bits_gu),
            bits_d=int(bits_d),
            group_size=int(group_size),
            num_experts=E,
            hidden_size=D,
            intermediate_size=d_ff,
            num_super=len(super_ids),
            down_frac_target=float(down_frac_target),
        )
        layer_ranks.append((r_gu, r_d))
        c_idx_t = torch.tensor(comp_ids, dtype=torch.long)

        L_in, Linv_in = compute_cholesky_whitener(cov_in_list[l_idx], damping_ratio=damping_ratio)
        cov_h = compute_winsorized_hidden_covs(w_gate, w_up, layer_cal, device=dev)
        L_h, Linv_h, _ = compute_batched_cholesky_whitener(cov_h, damping_ratio=damping_ratio)
        in_rms = cov_in_list[l_idx].diagonal().clamp(min=1e-8).sqrt().to(dev)

        a_gu, b_gu = batched_whitened_svd_per_expert(
            w_gu[c_idx_t], L_in, Linv_in, ranks=r_gu, svd_device=dev, balance_factors=True
        )
        a_d, b_d = batched_whitened_svd_per_expert(
            w_down[c_idx_t],
            L_h[c_idx_t],
            Linv_h[c_idx_t],
            ranks=r_d,
            svd_device=dev,
            balance_factors=True,
        )

        gu_vp, gu_vs, gu_vz = [], [], []
        gu_cp, gu_cs, gu_cz = [], [], []
        d_vp, d_vs, d_vz = [], [], []
        d_cp, d_cs, d_cz = [], [], []
        gu_ip_l, d_ip_l = [], []
        gu_v_eg, gu_c_eg, d_v_eg, d_c_eg = 1, 1, 1, 1

        for i in range(len(comp_ids)):
            cr, vt, _, ip, _ = interpolative_form(b_gu[i].to(dev), a_gu[i].to(dev))
            pv, sv, zv, _, gu_v_eg = pack_quantize_group(
                vt, bits=int(bits_gu), group_size=int(group_size), col_weights=in_rms
            )
            gu_vp.append(pv.cpu())
            gu_vs.append(sv.cpu())
            gu_vz.append(zv.cpu())
            if cr.shape[0] > 0:
                pc, sc, zc, _, gu_c_eg = pack_quantize_group(
                    cr, bits=int(bits_gu), group_size=int(group_size)
                )
                gu_cp.append(pc.cpu())
                gu_cs.append(sc.cpu())
                gu_cz.append(zc.cpu())
            gu_ip_l.append(ip.to(torch.int16).cpu())

            h_rms = cov_h[comp_ids[i]].diagonal().clamp(min=1e-8).sqrt().to(dev)
            cr_d, vt_d, _, ip_d, _ = interpolative_form(b_d[i].to(dev), a_d[i].to(dev))
            pv_d, sv_d, zv_d, _, d_v_eg = pack_quantize_group(
                vt_d, bits=int(bits_d), group_size=int(group_size), col_weights=h_rms
            )
            d_vp.append(pv_d.cpu())
            d_vs.append(sv_d.cpu())
            d_vz.append(zv_d.cpu())
            if cr_d.shape[0] > 0:
                pc_d, sc_d, zc_d, _, d_c_eg = pack_quantize_group(
                    cr_d, bits=int(bits_d), group_size=int(group_size)
                )
                d_cp.append(pc_d.cpu())
                d_cs.append(sc_d.cpu())
                d_cz.append(zc_d.cpu())
            d_ip_l.append(ip_d.to(torch.int16).cpu())

        s_gu = w_gu[super_ids].clone() if super_ids else None
        s_dn = w_down[super_ids].clone() if super_ids else None

        new_exp = QuantizedInterpolativeExperts(
            num_experts=E,
            hidden_size=D,
            intermediate_size=d_ff,
            r_gu=r_gu,
            r_d=r_d,
            bits_gu=int(bits_gu),
            bits_d=int(bits_d),
            gu_v_packed=torch.stack(gu_vp, dim=0),
            gu_v_scale=torch.stack(gu_vs, dim=0),
            gu_v_zero=torch.stack(gu_vz, dim=0),
            gu_v_eff_g=gu_v_eg,
            gu_c_packed=torch.stack(gu_cp, dim=0) if gu_cp else None,
            gu_c_scale=torch.stack(gu_cs, dim=0) if gu_cs else None,
            gu_c_zero=torch.stack(gu_cz, dim=0) if gu_cz else None,
            gu_c_eff_g=gu_c_eg,
            d_v_packed=torch.stack(d_vp, dim=0),
            d_v_scale=torch.stack(d_vs, dim=0),
            d_v_zero=torch.stack(d_vz, dim=0),
            d_v_eff_g=d_v_eg,
            d_c_packed=torch.stack(d_cp, dim=0) if d_cp else None,
            d_c_scale=torch.stack(d_cs, dim=0) if d_cs else None,
            d_c_zero=torch.stack(d_cz, dim=0) if d_cz else None,
            d_c_eff_g=d_c_eg,
            gu_inv_perm=torch.stack(gu_ip_l, dim=0),
            down_inv_perm=torch.stack(d_ip_l, dim=0),
            super_gate_up=s_gu,
            super_down=s_dn,
            expert_slot=slot_map,
            dtype=torch.bfloat16,
        )

        if variance_match:
            gamma = compute_variance_match_gain(orig_exp, new_exp, layer_cal, device=dev)
            with torch.no_grad():
                # Fold gain into down_V_tilde scale & zero at 0 extra bytes
                new_exp.d_v_scale.mul_(gamma)
                new_exp.d_v_zero.mul_(gamma)
            gains.append(round(gamma, 4))

        layer.block_sparse_moe.experts = new_exp
        del orig_exp

    cleanup_gpu()

    heal_meta: dict[str, Any] = {}

    avg_rgu = sum(x[0] for x in layer_ranks) / max(len(layer_ranks), 1)
    avg_rd = sum(x[1] for x in layer_ranks) / max(len(layer_ranks), 1)
    avg_g = sum(gains) / max(len(gains), 1) if gains else 1.0
    note = (
        f"Quantized interpolative SVD ({bits_gu}b/{bits_d}b, maxvol, rgu={avg_rgu:.0f}, rd={avg_rd:.0f}, "
        f"sup={int(num_super_experts)}, vm={avg_g:.3f}, heal=0st)"
    )
    return {
        "bits_gu": int(bits_gu),
        "bits_d": int(bits_d),
        "group_size": int(group_size),
        "selection": "maxvol",
        "avg_r_gu": round(avg_rgu, 2),
        "avg_r_d": round(avg_rd, 2),
        "num_super_experts": int(num_super_experts),
        "super_experts": super_meta,
        "avg_var_match_gain": round(avg_g, 4),
        "heal": heal_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "notes": note,
    }
