"""Shared orthonormal input basis for gate/up with per-expert interpolative down projections (Table 4)."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_ortho.common import cleanup_gpu, extract_expert_weights
from moe_ortho.compression.distillation import compute_winsorized_hidden_covs
from moe_ortho.compression.interpolative import (
    build_expert_slot_map,
    collect_input_covs_and_super_experts,
    compute_variance_match_gain,
    interpolative_form,
)
from moe_ortho.compression.registry import register_method
from moe_ortho.linalg import (
    batched_whitened_svd_per_expert,
    compute_batched_cholesky_whitener,
    compute_cholesky_whitener,
)


@torch.no_grad()
def solve_exact_shared_input_basis(
    w_gu: torch.Tensor,  # [E_c, 2*d_ff, D]
    cov_in: torch.Tensor,  # [D, D] Winsorized input covariance
    r_in: int,
    expert_weights: torch.Tensor | None = None,  # [E_c] routing importance
    damping_ratio: float = 1e-2,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form globally optimal orthonormal shared input basis V_in [r_in, D] and A_gu [E_c, 2*d_ff, r_in].

    Solves min_{V, A_e} sum_e alpha_e ||(W_gu[e] - A_e V) L_in||_F^2 exactly in 1 eigh,
    then re-orthonormalizes V_in and aligns its rows with the principal axes of V_in C_in V_in^T
    (descending activation energy) so V_in @ V_in^T == I_{r_in} (cond = 1.0).

    Returns:
      V_pca:    [r_in, D] float32 (exact orthonormal rows)
      A_pca:    [E_c, 2*d_ff, r_in] float32
      proj_rms: [r_in] float32 (exact activation RMS of each projected input channel)
    """
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    E_c, _, D = w_gu.shape
    r = max(1, min(int(r_in), D))

    C = cov_in.to(device=dev, dtype=torch.float32)
    C = 0.5 * (C + C.T)
    L_in, Linv_in = compute_cholesky_whitener(C, damping_ratio=damping_ratio)
    L_in = L_in.to(dev)
    Linv_in = Linv_in.to(dev)

    if expert_weights is None:
        alpha = torch.full((E_c,), 1.0 / max(E_c, 1), device=dev, dtype=torch.float32)
    else:
        alpha = expert_weights.to(device=dev, dtype=torch.float32).clamp(min=1e-6)
        alpha = alpha / alpha.sum().clamp(min=1e-12)

    # Accumulate G = sum_e alpha_e (L_in^T W_e^T W_e L_in) in chunks to stay tiny in VRAM
    G = torch.zeros((D, D), device=dev, dtype=torch.float32)
    for e in range(E_c):
        we_l = w_gu[e].to(device=dev, dtype=torch.float32) @ L_in  # [2*d_ff, D]
        G.add_(we_l.T @ we_l, alpha=float(alpha[e].item()))
    G = 0.5 * (G + G.T)
    _, evecs = torch.linalg.eigh(G)
    Ur = evecs[:, -r:].flip(dims=[-1])  # [D, r]

    # Exact unwhitened basis V_raw = Ur^T @ L_in^{-1}, then exact QR orthonormalization
    V_raw = Ur.T @ Linv_in  # [r, D]
    Q_v, R_v = torch.linalg.qr(V_raw.T, mode="reduced")  # Q_v: [D, r], R_v: [r, r]
    V_orth = Q_v.T  # [r, D]

    # Sort along principal axes of projected covariance C_p = V_orth C V_orth^T (descending energy)
    C_p = V_orth @ C @ V_orth.T
    C_p = 0.5 * (C_p + C_p.T)
    ep, Up = torch.linalg.eigh(C_p)
    ep = ep.flip(dims=[-1]).clamp(min=1e-8)
    Up = Up.flip(dims=[-1])  # [r, r] orthonormal

    V_pca = (Up.T @ V_orth).contiguous()  # [r, D]
    # A_e = (W_e L_in Ur) R_v^T Up
    M_proj = L_in @ (Ur @ (R_v.T @ Up))  # [D, r]
    A_list = []
    for e in range(E_c):
        A_list.append((w_gu[e].to(device=dev, dtype=torch.float32) @ M_proj).cpu())
    A_pca = torch.stack(A_list, dim=0).contiguous()  # [E_c, 2*d_ff, r]
    proj_rms = ep.sqrt().cpu().contiguous()
    return V_pca.cpu(), A_pca, proj_rms


def exact_layer_bytes(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    r_in: int,
    r_d: int,
    num_super: int = 0,
    elem_bytes: int = 2,
) -> int:
    """Exact byte count matching `module_storage_stats(SharedInputBasisExperts)`."""
    e_c = num_experts - num_super
    total = 0
    if e_c > 0:
        # Shared V_in [r_in, D] + private A_gu [E_c, 2*d_ff, r_in]
        gu_elems = r_in * hidden_size + e_c * (2 * intermediate_size) * r_in
        # Private interpolative W_down: V_tilde [E_c, r_d, d_ff] + C_rem [E_c, D - r_d, r_d]
        d_elems = e_c * (r_d * intermediate_size + (hidden_size - r_d) * r_d)
        total += (gu_elems + d_elems) * elem_bytes
        total += e_c * hidden_size * 2  # int16 down_inv_perm
    if num_super > 0:
        total += num_super * 3 * hidden_size * intermediate_size * elem_bytes
        total += num_experts * 2
    return int(total)


def solve_ranks(
    target_keep_ratio: float,
    num_experts: int = 32,
    hidden_size: int = 1024,
    intermediate_size: int = 512,
    num_super: int = 0,
    gu_budget_frac: float = 0.58,
) -> tuple[int, int]:
    """Solve maximal (r_in, r_d) for SharedInputBasisExperts strictly <= target_keep_ratio."""
    orig_bytes = num_experts * 3 * hidden_size * intermediate_size * 2
    target_bytes = int(orig_bytes * float(target_keep_ratio))
    e_c = num_experts - num_super
    if e_c <= 0:
        return 0, 0
    super_b = (
        (num_super * 3 * hidden_size * intermediate_size * 2 + num_experts * 2)
        if num_super > 0
        else 0
    )
    rem_b = max(0, target_bytes - super_b)

    # First pick r_in matching gu_budget_frac of remaining budget
    gu_target = rem_b * float(gu_budget_frac)
    bytes_per_rin = (hidden_size + e_c * 2 * intermediate_size) * 2
    r_in = max(1, min(hidden_size, int(gu_target // max(bytes_per_rin, 1))))

    # Solve maximal r_d fitting leftover bytes
    max_d = min(hidden_size, intermediate_size)
    r_d = 1
    for cand in range(1, max_d + 1):
        if (
            exact_layer_bytes(
                num_experts, hidden_size, intermediate_size, r_in, cand, num_super=num_super
            )
            <= target_bytes
        ):
            r_d = cand
        else:
            break
    # Spend any tiny remaining bytes on r_in
    while r_in < hidden_size:
        if (
            exact_layer_bytes(
                num_experts, hidden_size, intermediate_size, r_in + 1, r_d, num_super=num_super
            )
            <= target_bytes
        ):
            r_in += 1
        else:
            break
    return r_in, r_d


class SharedInputBasisExperts(nn.Module):
    """bfloat16 shared orthonormal input basis for gate/up, private interpolative SVD for down, optional uncompressed super experts."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        V_in: torch.Tensor,  # [r_in, D]
        A_gu: torch.Tensor,  # [E_c, 2*d_ff, r_in]
        down_V_tilde: torch.Tensor,  # [E_c, r_d, d_ff]
        down_C_rem: torch.Tensor,  # [E_c, D - r_d, r_d]
        down_inv_perm: torch.Tensor | None = None,  # [E_c, D] int16
        super_gate_up: torch.Tensor | None = None,
        super_down: torch.Tensor | None = None,
        expert_slot: torch.Tensor | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.r_in = int(V_in.shape[0])
        self.r_d = int(down_V_tilde.shape[1])
        self.act_fn = nn.SiLU()

        self.V_in = nn.Parameter(V_in.to(dtype=dtype).contiguous())
        self.A_gu = nn.Parameter(A_gu.to(dtype=dtype).contiguous())
        self.down_V_tilde = nn.Parameter(down_V_tilde.to(dtype=dtype).contiguous())
        self.down_C_rem = nn.Parameter(down_C_rem.to(dtype=dtype).contiguous())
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
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        # Shared input projection computed ONCE per token for all 32 experts
        x_proj = F.linear(hidden_states, self.V_in)  # [N_tok, r_in]

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            slot = int(self.expert_slot[e].item()) if self.has_super else e
            if slot < 0:
                s_i = -slot - 1
                x = hidden_states[token_idx]
                gu = F.linear(x, self.super_gate_up[s_i])
                gate, up = gu.chunk(2, dim=-1)
                h = self.act_fn(gate) * up
                out = F.linear(h, self.super_down[s_i])
            else:
                gu = F.linear(x_proj[token_idx], self.A_gu[slot])
                gate, up = gu.chunk(2, dim=-1)
                h = self.act_fn(gate) * up
                z = F.linear(h, self.down_V_tilde[slot])
                if self.down_C_rem.shape[1] > 0:
                    out = torch.cat([z, F.linear(z, self.down_C_rem[slot])], dim=-1)
                else:
                    out = z
                if self.down_inv_perm is not None:
                    out = out.index_select(-1, self.down_inv_perm[slot].long())

            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


@register_method("shared_input_basis")
def compress_shared_input_basis(
    model: nn.Module,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    gu_budget_frac: float = 0.58,
    num_super_experts: int = 2,
    damping_ratio: float = 1e-2,
    variance_match: bool = True,
) -> dict[str, Any]:
    """Compress Granite-1B experts with a shared input basis and interpolative down projections."""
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
        rw = layer_cal.get("router_weight_sum", None)

        s_ids = super_map[l_idx]
        comp_ids, super_ids, slot_map = build_expert_slot_map(E, s_ids)
        r_in, r_d = solve_ranks(
            target_keep_ratio=target_keep_ratio,
            num_experts=E,
            hidden_size=D,
            intermediate_size=d_ff,
            num_super=len(super_ids),
            gu_budget_frac=gu_budget_frac,
        )
        layer_ranks.append((r_in, r_d))
        c_idx_t = torch.tensor(comp_ids, dtype=torch.long)

        ew = rw[c_idx_t] if rw is not None else None
        V_in, A_gu, _ = solve_exact_shared_input_basis(
            w_gu[c_idx_t],
            cov_in_list[l_idx],
            r_in=r_in,
            expert_weights=ew,
            damping_ratio=damping_ratio,
            device=dev,
        )
        cov_h = compute_winsorized_hidden_covs(w_gate, w_up, layer_cal, device=dev)[c_idx_t]
        wd_target = w_down[c_idx_t]

        L_h, Linv_h, _ = compute_batched_cholesky_whitener(cov_h, damping_ratio=damping_ratio)
        a_d, b_d = batched_whitened_svd_per_expert(
            wd_target, L_h, Linv_h, ranks=r_d, svd_device=dev, balance_factors=True
        )
        d_c_l, d_v_l, d_ip_l = [], [], []
        for i in range(len(comp_ids)):
            cr, vt, _, ip, _ = interpolative_form(b_d[i].to(dev), a_d[i].to(dev))
            d_c_l.append(cr.cpu())
            d_v_l.append(vt.cpu())
            d_ip_l.append(ip.to(torch.int16).cpu())

        s_gu = w_gu[super_ids].clone() if super_ids else None
        s_dn = w_down[super_ids].clone() if super_ids else None

        new_exp = SharedInputBasisExperts(
            num_experts=E,
            hidden_size=D,
            intermediate_size=d_ff,
            V_in=V_in,
            A_gu=A_gu,
            down_V_tilde=torch.stack(d_v_l, dim=0),
            down_C_rem=torch.stack(d_c_l, dim=0),
            down_inv_perm=torch.stack(d_ip_l, dim=0),
            super_gate_up=s_gu,
            super_down=s_dn,
            expert_slot=slot_map,
            dtype=torch.bfloat16,
        )

        if variance_match:
            gamma = compute_variance_match_gain(orig_exp, new_exp, layer_cal, device=dev)
            with torch.no_grad():
                new_exp.down_V_tilde.mul_(gamma)
            gains.append(round(gamma, 4))

        layer.block_sparse_moe.experts = new_exp
        del orig_exp

    cleanup_gpu()

    kd_meta: dict[str, Any] = {}

    avg_rin = sum(x[0] for x in layer_ranks) / max(len(layer_ranks), 1)
    avg_rd = sum(x[1] for x in layer_ranks) / max(len(layer_ranks), 1)
    avg_g = sum(gains) / max(len(gains), 1) if gains else 1.0
    note = (
        f"Shared input basis bf16 (rin={avg_rin:.0f}, rd={avg_rd:.0f}, compD=0, "
        f"sup={int(num_super_experts)}, vm={avg_g:.3f}, kd=0)"
    )
    return {
        "avg_r_in": round(avg_rin, 2),
        "avg_r_d": round(avg_rd, 2),
        "comp_down": False,
        "num_super_experts": int(num_super_experts),
        "super_experts": super_meta,
        "avg_var_match_gain": round(avg_g, 4),
        "kd": kd_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "notes": note,
    }
