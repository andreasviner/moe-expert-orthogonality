"""Low-rank experts with a sparse residual of the largest-magnitude entries (Table 4)."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_ortho.compression.registry import register_method
from moe_ortho.linalg import batched_whitened_svd_low_rank, compute_cholesky_whitener, winsorize


def extract_top_sparse_csr(
    W: torch.Tensor,
    h_diag: torch.Tensor,
    sparse_frac: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract top `sparse_frac` Hessian-salient entries from W [out, in] into compact CSR.

    Score_{i,j} = |W_{i,j}| * sqrt(h_diag_j).
    Returns (row_ptr [out+1] int32, col_idx [nnz] uint16, values [nnz] fp16, W_residual [out, in] fp32).
    """
    out_dim, in_dim = W.shape
    Wf = W.float()
    nnz_target = int(round(out_dim * in_dim * float(sparse_frac)))
    if nnz_target <= 0:
        return (
            torch.zeros(out_dim + 1, dtype=torch.int32),
            torch.empty(0, dtype=torch.uint16),
            torch.empty(0, dtype=torch.float16),
            Wf.clone(),
        )

    score = Wf.abs() * h_diag.float().clamp(min=1e-8).sqrt().view(1, -1)
    flat_scores = score.reshape(-1)
    k = min(nnz_target, flat_scores.numel())
    # Exact top-k threshold
    _, top_flat = torch.topk(flat_scores, k=k, largest=True, sorted=False)
    mask = torch.zeros_like(flat_scores, dtype=torch.bool)
    mask[top_flat] = True
    mask2d = mask.view(out_dim, in_dim)

    rows, cols = torch.nonzero(mask2d, as_tuple=True)
    vals = Wf[rows, cols].to(torch.float16)

    # Build exact CSR row_ptr
    counts = torch.bincount(rows, minlength=out_dim)
    row_ptr = torch.zeros(out_dim + 1, dtype=torch.int32, device=W.device)
    row_ptr[1:] = torch.cumsum(counts, dim=0).to(torch.int32)

    W_res = Wf.clone()
    W_res[rows, cols] -= vals.float()
    return row_ptr.cpu(), cols.to(torch.uint16).cpu(), vals.cpu(), W_res


def reconstruct_sparse_dense(
    row_ptr: torch.Tensor,
    col_idx: torch.Tensor,
    values: torch.Tensor,
    out_dim: int,
    in_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Reconstruct dense sparse outlier tensor [out_dim, in_dim] from compact CSR buffers."""
    S = torch.zeros((out_dim, in_dim), device=device, dtype=dtype)
    if values.numel() == 0:
        return S
    rp = row_ptr.to(device=device, dtype=torch.long)
    counts = rp[1:] - rp[:-1]
    rows = torch.repeat_interleave(torch.arange(out_dim, device=device, dtype=torch.long), counts)
    cols = col_idx.to(device=device, dtype=torch.long)
    S[rows, cols] = values.to(device=device, dtype=dtype)
    return S


class LowRankPlusSparseExperts(nn.Module):
    """Low-rank plus sparse experts: W_e = B_e @ A_e (bf16) + S_e (compact CSR outliers)."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        gu_B: torch.Tensor,
        gu_A: torch.Tensor,
        d_B: torch.Tensor,
        d_A: torch.Tensor,
        gu_sp: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        d_sp: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        act_fn: nn.Module,
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.act_fn = act_fn

        self.register_buffer("gu_B", gu_B.to(torch.bfloat16).contiguous())  # [E, 2*d_ff, r_gu]
        self.register_buffer("gu_A", gu_A.to(torch.bfloat16).contiguous())  # [E, r_gu, d_model]
        self.register_buffer("d_B", d_B.to(torch.bfloat16).contiguous())  # [E, d_model, r_d]
        self.register_buffer("d_A", d_A.to(torch.bfloat16).contiguous())  # [E, r_d, d_ff]

        for e in range(self.num_experts):
            rp, ci, va = gu_sp[e]
            self.register_buffer(f"gu_rp_{e}", rp.contiguous())
            self.register_buffer(f"gu_ci_{e}", ci.contiguous())
            self.register_buffer(f"gu_va_{e}", va.contiguous())
            drp, dci, dva = d_sp[e]
            self.register_buffer(f"d_rp_{e}", drp.contiguous())
            self.register_buffer(f"d_ci_{e}", dci.contiguous())
            self.register_buffer(f"d_va_{e}", dva.contiguous())

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return torch.zeros_like(hidden_states)
        dtype = hidden_states.dtype
        dev = hidden_states.device
        top_k = top_k_index.shape[-1]

        expert_ids = top_k_index.reshape(-1)
        expert_ids_g, perm = torch.sort(expert_ids)
        token_ids_g = perm // top_k
        counts = torch.bincount(expert_ids_g, minlength=self.num_experts).tolist()
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.numel(), device=dev, dtype=perm.dtype)

        x_g = hidden_states.index_select(0, token_ids_g)
        chunks: list[torch.Tensor] = []
        start = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            xe = x_g[start : start + c]
            start += c

            # Low-rank gate_up + sparse outlier residual
            gu_lr = F.linear(F.linear(xe, self.gu_A[e].to(dtype)), self.gu_B[e].to(dtype))
            s_gu = reconstruct_sparse_dense(
                getattr(self, f"gu_rp_{e}"),
                getattr(self, f"gu_ci_{e}"),
                getattr(self, f"gu_va_{e}"),
                2 * self.intermediate_size,
                self.hidden_size,
                dev,
                dtype,
            )
            gu = gu_lr + F.linear(xe, s_gu)
            g, u = gu.chunk(2, dim=-1)
            h = self.act_fn(g) * u

            y_lr = F.linear(F.linear(h, self.d_A[e].to(dtype)), self.d_B[e].to(dtype))
            s_d = reconstruct_sparse_dense(
                getattr(self, f"d_rp_{e}"),
                getattr(self, f"d_ci_{e}"),
                getattr(self, f"d_va_{e}"),
                self.hidden_size,
                self.intermediate_size,
                dev,
                dtype,
            )
            chunks.append(y_lr + F.linear(h, s_d))

        y_g = torch.cat(chunks, dim=0)
        y_flat = y_g.index_select(0, inv_perm).view(num_tokens, top_k, -1)
        return (y_flat * top_k_weights.to(dtype).unsqueeze(-1)).sum(dim=1)


@register_method("lowrank_plus_sparse")
def compress_lowrank_plus_sparse(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    sparse_frac: float = 0.03,
    damping: float = 0.01,
    winsor_mult: float = 5.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    num_layers = len(model.model.layers)
    num_experts = model.config.num_local_experts
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    q_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    sp_frac = float(sparse_frac)

    orig_exp_bytes = 3 * hidden_size * intermediate_size * 2
    target_exp_bytes = int(orig_exp_bytes * float(target_keep_ratio))
    # Solve matched rank_gu = rank_d = r under exact byte budget after CSR sparse overhead
    nnz_tot = int(round(3 * hidden_size * intermediate_size * sp_frac))
    sp_bytes = 4 * nnz_tot + 4 * (2 * intermediate_size + hidden_size + 2)
    rem_bytes = max(0, target_exp_bytes - sp_bytes)
    denom = 2 * ((2 * intermediate_size + hidden_size) + (hidden_size + intermediate_size))
    rank = max(8, min(intermediate_size, rem_bytes // denom))

    # Optional closed-form variance stats
    total_sp_energy_frac = 0.0
    total_lr_rel_err = 0.0

    for l_idx, layer in enumerate(model.model.layers):
        lcal = calibration["layers"][l_idx]
        x_s = lcal.get("sample_inputs")
        if x_s is not None and x_s.numel() > 0:
            x_w = winsorize(x_s.to(device=q_device, dtype=torch.float32), mult=float(winsor_mult))
            H_in = (x_w.T @ x_w) / max(1, x_w.shape[0])
        else:
            H_in = torch.eye(hidden_size, device=q_device, dtype=torch.float32)

        w_gu = layer.block_sparse_moe.experts.gate_up_proj.detach().to(
            device=q_device, dtype=torch.float32
        )
        w_d = layer.block_sparse_moe.experts.down_proj.detach().to(
            device=q_device, dtype=torch.float32
        )

        # Estimate down_proj input covariance H_down[e] from sample activations
        if x_s is not None and x_s.numel() > 0:
            with torch.no_grad():
                act_fn = layer.block_sparse_moe.experts.act_fn
                h_d_list = []
                for e in range(num_experts):
                    gu = F.linear(x_w, w_gu[e])
                    g, u = gu.chunk(2, dim=-1)
                    h = winsorize(act_fn(g) * u, mult=float(winsor_mult))
                    h_d_list.append((h.T @ h) / max(1, h.shape[0]))
                H_down = torch.stack(h_d_list, dim=0)
        else:
            H_down = (
                torch.eye(intermediate_size, device=q_device, dtype=torch.float32)
                .unsqueeze(0)
                .expand(num_experts, -1, -1)
                .clone()
            )

        gu_B_list, gu_A_list, d_B_list, d_A_list = [], [], [], []
        gu_sp_list, d_sp_list = [], []
        h_in_d = H_in.diag()
        L_in, Linv_in = compute_cholesky_whitener(H_in, damping_ratio=float(damping))

        gu_res_list = []
        for e in range(num_experts):
            rp_g, ci_g, va_g, w_gu_res = extract_top_sparse_csr(w_gu[e], h_in_d, sp_frac)
            rp_d, ci_d, va_d, w_d_res = extract_top_sparse_csr(w_d[e], H_down[e].diag(), sp_frac)
            gu_sp_list.append((rp_g, ci_g, va_g))
            d_sp_list.append((rp_d, ci_d, va_d))
            gu_res_list.append(w_gu_res)

            if va_g.numel() > 0:
                total_sp_energy_frac += float(
                    va_g.float().pow(2).sum().item() / w_gu[e].pow(2).sum().clamp(min=1e-8).item()
                )

            L_d, Linv_d = compute_cholesky_whitener(H_down[e], damping_ratio=float(damping))
            a_d_l, b_d_l = batched_whitened_svd_low_rank(
                w_d_res.unsqueeze(0), L_d, Linv_d, ranks=rank, svd_device=q_device
            )
            d_B_list.append(b_d_l[0].cpu())
            d_A_list.append(a_d_l[0].cpu())

        a_gu_all, b_gu_all = batched_whitened_svd_low_rank(
            torch.stack(gu_res_list, dim=0), L_in, Linv_in, ranks=rank, svd_device=q_device
        )
        for e in range(num_experts):
            gu_B_list.append(b_gu_all[e].cpu())
            gu_A_list.append(a_gu_all[e].cpu())
            err_g = (
                gu_res_list[e].cpu() - b_gu_all[e].cpu().float() @ a_gu_all[e].cpu().float()
            ).pow(2).sum() / w_gu[e].cpu().pow(2).sum().clamp(min=1e-8)
            total_lr_rel_err += float(err_g.item())

        layer.block_sparse_moe.experts = LowRankPlusSparseExperts(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            gu_B=torch.stack(gu_B_list, dim=0),
            gu_A=torch.stack(gu_A_list, dim=0),
            d_B=torch.stack(d_B_list, dim=0),
            d_A=torch.stack(d_A_list, dim=0),
            gu_sp=gu_sp_list,
            d_sp=d_sp_list,
            act_fn=layer.block_sparse_moe.experts.act_fn,
        )

    n_exp_tot = num_layers * num_experts
    return {
        "rank": rank,
        "sparse_frac": sp_frac,
        "mean_sparse_energy_frac": round(total_sp_energy_frac / max(1, n_exp_tot), 4),
        "mean_residual_rel_mse": round(total_lr_rel_err / max(1, n_exp_tot), 4),
        "init_sec": round(time.perf_counter() - t0, 2),
        "notes": f"Low-rank + sparse (r={rank}, sp={sp_frac * 100:.1f}%, spE={total_sp_energy_frac / max(1, n_exp_tot) * 100:.1f}%)",
    }
