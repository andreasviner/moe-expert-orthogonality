"""MoBE-style shared nonlinear basis banks for Granite-1B experts (Table 4)."""

from __future__ import annotations

import math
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
)
from moe_ortho.compression.registry import register_method
from moe_ortho.linalg import compute_batched_cholesky_whitener, compute_cholesky_whitener


def apply_bipolar_act(x: torch.Tensor, act: str) -> torch.Tensor:
    if act == "tanh":
        return torch.tanh(x)
    if act == "silu":
        return F.silu(x)
    if act == "gelu":
        return F.gelu(x)
    if act == "linear":
        return x
    raise ValueError(f"Unsupported MoBE activation '{act}'")


def exact_mobe_bank_bytes(
    e_count: int,
    d_small: int,
    d_large: int,
    m: int,
    r: int,
    elem_bytes: int = 2,
) -> int:
    """Exact byte count for one MoBE matrix bank (e.g. gate, up, shared gate+up, or down)."""
    if e_count <= 0:
        return 0
    # Expert-private A: [e_count, d_small, r]
    a_bytes = e_count * d_small * r * elem_bytes
    # Mixing alpha: [e_count, m, r] if per_row else [e_count, m]
    alpha_bytes = e_count * m * elem_bytes
    # Z-score mu, sigma: 2 * [e_count]
    zscore_bytes = 2 * e_count * elem_bytes
    b_bytes = m * r * d_large * elem_bytes
    return int(a_bytes + alpha_bytes + zscore_bytes + b_bytes)


def exact_mobe_layer_bytes(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    m_gu: int,
    r_gu: int,
    m_d: int,
    r_d: int,
    num_super: int = 0,
    elem_bytes: int = 2,
) -> int:
    """Exact tensor bytes matching `module_storage_stats(MoBEExperts)`."""
    e_c = num_experts - num_super
    total = 0
    if e_c > 0:
        total += exact_mobe_bank_bytes(
            2 * e_c,
            intermediate_size,
            hidden_size,
            m_gu,
            r_gu,
            elem_bytes=elem_bytes,
        )
        total += exact_mobe_bank_bytes(
            e_c,
            intermediate_size,
            hidden_size,
            m_d,
            r_d,
            elem_bytes=elem_bytes,
        )
    if num_super > 0:
        total += num_super * 3 * hidden_size * intermediate_size * elem_bytes
        total += num_experts * 2
    return int(total)


def solve_mobe_rank(
    target_keep_ratio: float,
    m_gu: int = 8,
    m_d: int = 8,
    num_experts: int = 32,
    hidden_size: int = 1024,
    intermediate_size: int = 512,
    num_super: int = 0,
) -> tuple[int, int]:
    """Solve maximal uniform (r_gu, r_d) fitting strictly within target_keep_ratio."""
    orig_bytes = num_experts * 3 * hidden_size * intermediate_size * 2
    target_bytes = int(orig_bytes * float(target_keep_ratio))
    e_c = num_experts - num_super
    if e_c <= 0:
        return 0, 0

    max_r = min(hidden_size, intermediate_size)
    best_r = 1
    for r in range(1, max_r + 1):
        b = exact_mobe_layer_bytes(
            num_experts,
            hidden_size,
            intermediate_size,
            m_gu=m_gu,
            r_gu=r,
            m_d=m_d,
            r_d=r,
            num_super=num_super,
        )
        if b <= target_bytes:
            best_r = r
        else:
            break
    return best_r, best_r


class MoBEBank(nn.Module):
    """Single MoBE nonlinear basis matrix bank representing [E_c, d_small, d_large] matrices:

    W_hat[e] = sigma[e] * (A[e] @ f(sum_j alpha[e,j] B[j])) + mu[e]
    where B[j] is either full [r, d_large] or interpolative (right-gauge-fixed) low-rank (U_tilde, C_rem, inv_perm).
    """

    def __init__(
        self,
        A: torch.Tensor,  # [E_c, d_small, r]
        alpha: torch.Tensor,  # [E_c, m] or [E_c, m, r]
        mu: torch.Tensor,  # [E_c]
        sigma: torch.Tensor,  # [E_c]
        act: str = "tanh",
        B: torch.Tensor | None = None,  # [m, r, d_large]
        B_U_tilde: torch.Tensor | None = None,  # [m, r, k]
        B_C_rem: torch.Tensor | None = None,  # [m, k, d_large - k]
        B_inv_perm: torch.Tensor | None = None,  # [m, d_large] int16
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.act = act
        self.per_row_alpha = alpha.ndim == 3
        self.A = nn.Parameter(A.to(dtype=dtype).contiguous())
        self.alpha = nn.Parameter(alpha.to(dtype=dtype).contiguous())
        self.mu = nn.Parameter(mu.to(dtype=dtype).contiguous())
        self.sigma = nn.Parameter(sigma.to(dtype=dtype).contiguous())

        self.low_rank_basis = B is None
        if not self.low_rank_basis:
            assert B is not None
            self.B = nn.Parameter(B.to(dtype=dtype).contiguous())
            self.B_U_tilde = None
            self.B_C_rem = None
            self.B_inv_perm = None
        else:
            assert B_U_tilde is not None and B_C_rem is not None
            self.B = None
            self.B_U_tilde = nn.Parameter(B_U_tilde.to(dtype=dtype).contiguous())
            self.B_C_rem = nn.Parameter(B_C_rem.to(dtype=dtype).contiguous())
            if B_inv_perm is not None:
                self.register_buffer("B_inv_perm", B_inv_perm.to(torch.int16).contiguous())
            else:
                self.B_inv_perm = None

    def get_bases(self) -> torch.Tensor:
        """Return effective basis stack B_eff of shape [m, r, d_large]."""
        if not self.low_rank_basis:
            return self.B
        if self.B_C_rem.shape[-1] == 0:
            B_cat = self.B_U_tilde
        else:
            B_cat = torch.cat([self.B_U_tilde, torch.bmm(self.B_U_tilde, self.B_C_rem)], dim=-1)
        if self.B_inv_perm is None:
            return B_cat
        idx = self.B_inv_perm.long().unsqueeze(1).expand(-1, B_cat.shape[1], -1)
        return torch.gather(B_cat, dim=-1, index=idx)

    def reconstruct_Z(self, slots: torch.Tensor) -> torch.Tensor:
        """Return Z[slots] = f(sum_j alpha[slots, j] B[j]) of shape [len(slots), r, d_large]."""
        B_eff = self.get_bases()  # [m, r, d_large]
        a_sel = self.alpha[slots]
        if self.per_row_alpha:
            pre = torch.einsum("emr,mrd->erd", a_sel, B_eff)
        else:
            pre = torch.einsum("em,mrd->erd", a_sel, B_eff)
        return apply_bipolar_act(pre, self.act)

    def reconstruct_weights(self, slots: torch.Tensor | None = None) -> torch.Tensor:
        """Materialize exact W_hat [len(slots), d_small, d_large] (mainly for tests/diagnostics)."""
        if slots is None:
            slots = torch.arange(self.A.shape[0], device=self.A.device, dtype=torch.long)
        Z = self.reconstruct_Z(slots)
        sig = self.sigma[slots][:, None, None]
        mu = self.mu[slots][:, None, None]
        return sig * torch.bmm(self.A[slots], Z) + mu

    def forward_project_from_large(
        self, x: torch.Tensor, slot: int, Z_e: torch.Tensor
    ) -> torch.Tensor:
        """Compute x @ W_hat[slot]^T where W_hat[slot] = sigma A Z + mu (shape [d_small, d_large])."""
        # (x @ Z^T) @ A^T * sigma + mu * sum(x)
        h = F.linear(x, Z_e)  # [n, r]
        out = F.linear(h, self.A[slot]) * self.sigma[slot]
        out = out + self.mu[slot] * x.sum(dim=-1, keepdim=True)
        return out

    def forward_project_from_small(
        self, h: torch.Tensor, slot: int, Z_e: torch.Tensor
    ) -> torch.Tensor:
        """Compute h @ (W_hat[slot]^T)^T = h @ W_hat[slot] where W_down[slot] = W_hat[slot]^T [d_large, d_small]."""
        # W_down = sigma * Z^T @ A^T + mu * 1 1^T => h @ W_down^T = sigma * (h @ A) @ Z + mu * sum(h)
        t = torch.matmul(h, self.A[slot])  # [n, r]
        out = torch.matmul(t, Z_e) * self.sigma[slot]
        out = out + self.mu[slot] * h.sum(dim=-1, keepdim=True)
        return out


class MoBEExperts(nn.Module):
    """Granite-1B experts as MoBE nonlinear basis compositions, with optional uncompressed super experts."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        down_bank: MoBEBank,
        gate_bank: MoBEBank | None = None,
        up_bank: MoBEBank | None = None,
        shared_gu_bank: MoBEBank | None = None,
        super_gate_up: torch.Tensor | None = None,
        super_down: torch.Tensor | None = None,
        expert_slot: torch.Tensor | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.act_fn = nn.SiLU()

        self.share_gate_up_basis = shared_gu_bank is not None
        if self.share_gate_up_basis:
            self.shared_gu_bank = shared_gu_bank
            self.gate_bank = None
            self.up_bank = None
            self.e_comp = shared_gu_bank.A.shape[0] // 2
        else:
            assert gate_bank is not None and up_bank is not None
            self.shared_gu_bank = None
            self.gate_bank = gate_bank
            self.up_bank = up_bank
            self.e_comp = gate_bank.A.shape[0]
        self.down_bank = down_bank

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

        if comp_slots:
            dev = hidden_states.device
            s_t = torch.tensor(comp_slots, dtype=torch.long, device=dev)
            if self.share_gate_up_basis:
                Z_g = self.shared_gu_bank.reconstruct_Z(s_t)
                Z_u = self.shared_gu_bank.reconstruct_Z(s_t + self.e_comp)
            else:
                Z_g = self.gate_bank.reconstruct_Z(s_t)
                Z_u = self.up_bank.reconstruct_Z(s_t)
            Z_d = self.down_bank.reconstruct_Z(s_t)

            for pos_i, (e, slot) in enumerate(zip(comp_es, comp_slots)):
                top_k_pos, token_idx = torch.where(expert_mask[e])
                x = hidden_states[token_idx]
                if self.share_gate_up_basis:
                    gate = self.shared_gu_bank.forward_project_from_large(x, slot, Z_g[pos_i])
                    up = self.shared_gu_bank.forward_project_from_large(
                        x, slot + self.e_comp, Z_u[pos_i]
                    )
                else:
                    gate = self.gate_bank.forward_project_from_large(x, slot, Z_g[pos_i])
                    up = self.up_bank.forward_project_from_large(x, slot, Z_u[pos_i])
                h = self.act_fn(gate) * up
                out = self.down_bank.forward_project_from_small(h, slot, Z_d[pos_i])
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


def fit_mobe_bank(
    W: torch.Tensor,  # [E_c, d_small, d_large]
    L: torch.Tensor | None,  # [d_large, d_large] or [E_c, d_large, d_large] or None
    m: int,
    r: int,
    steps: int = 220,
    lr: float = 3e-2,
    varpro_every: int = 50,
    fix_zero_mu: bool = False,
    device: str = "cuda",
) -> tuple[MoBEBank, dict[str, float]]:
    """Fit a MoBEBank via Z-score normalization + Variable Projection (exact ridge A* + Adam on B, alpha)."""
    E_c, d_s, d_l = W.shape
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    Wf = W.to(device=dev, dtype=torch.float32)

    if fix_zero_mu:
        mu = torch.zeros((E_c, 1, 1), device=dev, dtype=torch.float32)
        sigma = Wf.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-6)
    else:
        mu = Wf.mean(dim=(1, 2), keepdim=True)  # [E_c, 1, 1]
        sigma = Wf.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)  # [E_c, 1, 1]
    W_norm = (Wf - mu) / sigma

    use_white = L is not None
    if use_white:
        Ld = L.to(device=dev, dtype=torch.float32)
        if Ld.ndim == 2:
            C_shared = Ld @ Ld.T
            C_per_e = None
            denom = torch.matmul(W_norm, Ld).pow(2).sum().clamp(min=1e-12)
        else:
            C_shared = None
            C_per_e = torch.bmm(Ld, Ld.transpose(1, 2))
            denom = torch.bmm(W_norm, Ld).pow(2).sum().clamp(min=1e-12)
    else:
        Ld = None
        C_shared = None
        C_per_e = None
        denom = W_norm.pow(2).sum().clamp(min=1e-12)

    g = torch.Generator(device=dev).manual_seed(17)
    B_init = torch.empty((m, r, d_l), device=dev, dtype=torch.float32)
    for j in range(m):
        sub = W_norm[j::m]
        flat = sub.reshape(-1, d_l)
        if use_white and Ld is not None and Ld.ndim == 2:
            flat_w = flat @ Ld
            _, evecs = torch.linalg.eigh(flat_w.T @ flat_w)
        else:
            _, evecs = torch.linalg.eigh(flat.T @ flat)
        vr = evecs[:, -r:].flip(dims=[-1]).T
        B_init[j] = vr * math.sqrt(float(d_l) / float(max(r, 1))) * 0.5
    B_param = nn.Parameter(B_init)
    alpha_init = torch.randn((E_c, m), device=dev, generator=g) * 0.15
    for e in range(E_c):
        alpha_init[e, e % m] += 1.0
    alpha_param = nn.Parameter(alpha_init)

    def _build_Z() -> torch.Tensor:
        B_eff = B_param if B_param is not None else torch.bmm(None, None)
        pre = torch.einsum("em,mrd->erd", alpha_param, B_eff)
        return apply_bipolar_act(pre, "tanh")

    @torch.no_grad()
    def _solve_A_exact(Z: torch.Tensor, ridge: float = 1e-4) -> torch.Tensor:
        if not use_white:
            rhs = torch.bmm(W_norm, Z.transpose(1, 2))
            gram = torch.bmm(Z, Z.transpose(1, 2))
        elif C_shared is not None:
            ZC = torch.matmul(Z, C_shared)
            rhs = torch.bmm(W_norm, ZC.transpose(1, 2))
            gram = torch.bmm(ZC, Z.transpose(1, 2))
        else:
            ZC = torch.bmm(Z, C_per_e)
            rhs = torch.bmm(W_norm, ZC.transpose(1, 2))
            gram = torch.bmm(ZC, Z.transpose(1, 2))

        eye = torch.eye(r, device=dev, dtype=torch.float32).unsqueeze(0)
        diag_scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-6)[:, None, None]
        gram_reg = 0.5 * (gram + gram.transpose(1, 2)) + (ridge * diag_scale) * eye
        try:
            A_T = torch.linalg.solve(gram_reg, rhs.transpose(1, 2))
        except RuntimeError:
            gram_reg = gram_reg + (1e-2 * diag_scale) * eye
            A_T = torch.linalg.solve(gram_reg, rhs.transpose(1, 2))
        return A_T.transpose(1, 2).contiguous()

    with torch.no_grad():
        A_param = nn.Parameter(_solve_A_exact(_build_Z()))

    params: list[nn.Parameter] = [A_param, alpha_param]
    if B_param is not None:
        params.append(B_param)
    else:
        assert False
        params.extend([None, None])

    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        Z = _build_Z()
        W_hat_norm = torch.bmm(A_param, Z)
        if not use_white:
            loss = (W_hat_norm - W_norm).pow(2).sum() / denom
        elif Ld is not None and Ld.ndim == 2:
            loss = torch.matmul(W_hat_norm - W_norm, Ld).pow(2).sum() / denom
        else:
            loss = torch.bmm(W_hat_norm - W_norm, Ld).pow(2).sum() / denom
        loss.backward()
        opt.step()
        sched.step()
        if varpro_every > 0 and ((step + 1) % varpro_every == 0 or step == steps - 1):
            with torch.no_grad():
                A_param.data.copy_(_solve_A_exact(_build_Z()))

    with torch.no_grad():
        bank = MoBEBank(
            A=A_param.detach().cpu(),
            alpha=alpha_param.detach().cpu(),
            mu=mu.reshape(E_c).cpu(),
            sigma=sigma.reshape(E_c).cpu(),
            act="tanh",
            B=B_param.detach().cpu(),
            dtype=torch.bfloat16,
        )

        # Compute final bf16 reconstruction MSE
        W_hat_f = bank.to(dev).reconstruct_weights().float()
        frob_rel = float(((W_hat_f - Wf).pow(2).sum() / Wf.pow(2).sum().clamp(min=1e-12)).item())
        if use_white and Ld is not None:
            if Ld.ndim == 2:
                w_rel = float(
                    (
                        torch.matmul(W_hat_f - Wf, Ld).pow(2).sum()
                        / torch.matmul(Wf, Ld).pow(2).sum().clamp(min=1e-12)
                    ).item()
                )
            else:
                w_rel = float(
                    (
                        torch.bmm(W_hat_f - Wf, Ld).pow(2).sum()
                        / torch.bmm(Wf, Ld).pow(2).sum().clamp(min=1e-12)
                    ).item()
                )
        else:
            w_rel = frob_rel
        bank = bank.cpu()

    return bank, {"frob_rel_mse": round(frob_rel, 5), "white_rel_mse": round(w_rel, 5)}


@register_method("mobe")
def compress_mobe(
    model: nn.Module,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    m_gu: int = 8,
    m_d: int = 8,
    fit_steps: int = 180,
    fit_lr: float = 3e-2,
    num_super_experts: int = 0,
    damping_ratio: float = 1e-2,
    variance_match: bool = True,
) -> dict[str, Any]:
    """Compress Granite MoE experts via activation-whitened MoBE (optionally with interpolative bases)."""
    t0 = time.perf_counter()
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    num_layers = len(model.model.layers)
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

    wmse_g_list, wmse_d_list, gains = [], [], []
    layer_rs: list[tuple[int, int]] = []

    for l_idx, layer in enumerate(model.model.layers):
        orig_exp = layer.block_sparse_moe.experts
        w_gate, w_up, w_down = extract_expert_weights(orig_exp)
        w_gu = torch.cat([w_gate, w_up], dim=1)
        layer_cal = calibration["layers"][l_idx]

        s_ids = super_map[l_idx]
        comp_ids, super_ids, slot_map = build_expert_slot_map(E, s_ids)
        r_gu, r_d = solve_mobe_rank(
            target_keep_ratio=target_keep_ratio,
            m_gu=int(m_gu),
            m_d=int(m_d),
            num_experts=E,
            hidden_size=D,
            intermediate_size=d_ff,
            num_super=len(super_ids),
        )
        layer_rs.append((r_gu, r_d))
        c_idx_t = torch.tensor(comp_ids, dtype=torch.long)

        L_in = None
        L_in, _ = compute_cholesky_whitener(cov_in_list[l_idx], damping_ratio=damping_ratio)
        w_gu_stack = torch.cat([w_gate[c_idx_t], w_up[c_idx_t]], dim=0)
        shared_gu_bank, st_gu = fit_mobe_bank(
            w_gu_stack,
            L_in,
            m=int(m_gu),
            r=r_gu,
            steps=int(fit_steps),
            lr=float(fit_lr),
            fix_zero_mu=False,
            device=dev,
        )
        wmse_g_list.append(st_gu["white_rel_mse"])

        # For W_down [E_c, D, d_ff], transpose to W_down^T [E_c, d_ff, D] so d_large = D is shared
        # Wait: activation weighting for W_down acts on the d_ff (input) dimension
        # Let's check: ||(W_down_hat - W_down) L_h||_F^2 == ||L_h^T (W_down_hat^T - W_down^T)||_F^2.
        # Notice left-weighting by L_h^T means we can transform W_down^T -> L_h^T W_down^T, fit Frobenius MoBE
        # on (A'_e Z_e), and left-unwhiten A_e = L_h^{-T} A'_e EXACTLY because L_h^T is on the A_e side OUTSIDE f(.)
        w_dn_t = w_down[c_idx_t].transpose(1, 2).contiguous()  # [E_c, d_ff, D]
        cov_h = compute_winsorized_hidden_covs(w_gate, w_up, layer_cal, device=dev)
        L_h, Linv_h, _ = compute_batched_cholesky_whitener(
            cov_h[c_idx_t], damping_ratio=damping_ratio
        )
        # Left-whiten: W_dn_t_w = L_h^T @ W_down^T  (shape [E_c, d_ff, D])
        w_dn_t_w = torch.bmm(L_h.transpose(1, 2).to(dev), w_dn_t.to(dev).float())
        down_bank, st_d = fit_mobe_bank(
            w_dn_t_w,
            None,  # Already exactly left-whitened
            m=int(m_d),
            r=r_d,
            steps=int(fit_steps),
            lr=float(fit_lr),
            fix_zero_mu=True,
            device=dev,
        )
        # Unwhiten A_e <- L_h^{-T} @ A_e (exact because L_h^T multiplies from the left)
        # Note: also unwhiten mu term? Set mu=0 for left-whitened down_bank by absorbing into A or zeroing mu:
        # Since W_dn_t_w has mean ~0 (and L_h^{-T} mu*1 is rank-1), check:
        # W_hat_w = sigma A Z + mu 1 1^T => L_h^{-T} W_hat_w = sigma (L_h^{-T} A) Z + mu (L_h^{-T} 1) 1^T.
        # So to keep exact unwhitening, we fold mu=0 on W_dn_t_w (W_down mean is ~1e-5 anyway).
        with torch.no_grad():
            linv_t = Linv_h.transpose(1, 2).to(dev)
            A_unw = torch.bmm(linv_t, down_bank.A.data.to(dev).float())
            down_bank.A.data.copy_(A_unw.to(torch.bfloat16).cpu())
            down_bank.mu.data.zero_()
        wmse_d_list.append(st_d["white_rel_mse"])

        s_gu = w_gu[super_ids].clone() if super_ids else None
        s_dn = w_down[super_ids].clone() if super_ids else None

        new_exp = MoBEExperts(
            num_experts=E,
            hidden_size=D,
            intermediate_size=d_ff,
            down_bank=down_bank,
            gate_bank=None,
            up_bank=None,
            shared_gu_bank=shared_gu_bank,
            super_gate_up=s_gu,
            super_down=s_dn,
            expert_slot=slot_map,
            dtype=torch.bfloat16,
        )

        if variance_match:
            gamma = compute_variance_match_gain(orig_exp, new_exp, layer_cal, device=dev)
            with torch.no_grad():
                new_exp.down_bank.sigma.mul_(gamma)
                new_exp.down_bank.mu.mul_(gamma)
            gains.append(round(gamma, 4))

        layer.block_sparse_moe.experts = new_exp
        del orig_exp
        if (l_idx + 1) % 6 == 0 or l_idx == num_layers - 1:
            print(
                f"[mobe] Layer {l_idx + 1:2d}/{num_layers}: r={r_gu}/{r_d}, "
                f"g_wMSE={wmse_g_list[-1]:.4f}, d_wMSE={wmse_d_list[-1]:.4f}, "
                f"vm={gains[-1] if gains else 1.0:.3f}",
                flush=True,
            )

    cleanup_gpu()

    kd_meta: dict[str, Any] = {}

    avg_r = sum(x[0] for x in layer_rs) / max(len(layer_rs), 1)
    avg_gw = sum(wmse_g_list) / max(len(wmse_g_list), 1)
    avg_dw = sum(wmse_d_list) / max(len(wmse_d_list), 1)
    avg_g = sum(gains) / max(len(gains), 1) if gains else 1.0
    note = (
        f"MoBE (tanh, w, m={m_gu}/{m_d}, r={avg_r:.0f}, "
        f"sup={int(num_super_experts)}, gMSE={avg_gw:.3f}, dMSE={avg_dw:.3f}, kd=0)"
    )
    return {
        "act": "tanh",
        "whitened": True,
        "m_gu": int(m_gu),
        "m_d": int(m_d),
        "avg_r": round(avg_r, 2),
        "share_gate_up_basis": True,
        "per_row_alpha": False,
        "low_rank_k_gu": 0,
        "low_rank_k_d": 0,
        "avg_gate_white_mse": round(avg_gw, 5),
        "avg_down_white_mse": round(avg_dw, 5),
        "avg_var_match_gain": round(avg_g, 4),
        "num_super_experts": int(num_super_experts),
        "super_experts": super_meta,
        "kd": kd_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "notes": note,
    }
