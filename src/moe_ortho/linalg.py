"""Linear-algebra helpers: Winsorization, batched (whitened) truncated SVD, Cholesky whiteners,
rank budgets and fast Walsh-Hadamard transforms."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch


def winsorize(x: torch.Tensor, mult: float = 5.0) -> torch.Tensor:
    """Cap per-token L2 norms at `mult * median_norm` to neutralize massive-activation spikes."""
    xf = x.float()
    if xf.shape[0] == 0:
        return xf
    norms = xf.norm(dim=-1)
    med = norms.median().clamp(min=1e-6)
    cap = (float(mult) * med / norms.clamp(min=1e-6)).clamp(max=1.0).unsqueeze(-1)
    return xf * cap


def batched_svd_low_rank(
    mats: torch.Tensor,
    ranks: int | Sequence[int],
    svd_device: str = "cuda",
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Fast batched truncated SVD for a stack of matrices [E, out_dim, in_dim].

    Uses batched symmetric eigendecomposition on the smaller Gram matrix (M M^T or M^T M),
    which is 15x-30x faster than looping cuSOLVER svd 2,304 times while producing the exact
    same rank-r reconstruction B @ A ≈ M (up to sign and float32 precision).

    Returns:
      A_list: list of E tensors of shape [r_e, in_dim] on CPU (float32)
      B_list: list of E tensors of shape [out_dim, r_e] on CPU (float32)
    """
    e_count, out_dim, in_dim = mats.shape
    if isinstance(ranks, int):
        rank_list = [ranks] * e_count
    else:
        rank_list = [int(r) for r in ranks]

    max_possible = min(out_dim, in_dim)
    max_r = max((min(r, max_possible) for r in rank_list), default=0)
    if max_r <= 0:
        a_list = [torch.zeros((0, in_dim), dtype=torch.float32) for _ in range(e_count)]
        b_list = [torch.zeros((out_dim, 0), dtype=torch.float32) for _ in range(e_count)]
        return a_list, b_list

    dev = svd_device if (svd_device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    m = mats.to(device=dev, dtype=torch.float32)

    if out_dim <= in_dim:
        # Gram matrix G = M M^T has shape [E, out_dim, out_dim]
        gram = torch.bmm(m, m.transpose(1, 2))
        evals, evecs = torch.linalg.eigh(gram)
        # Ascending -> reverse top max_r
        s_sq = evals[:, -max_r:].flip(dims=[-1]).clamp(min=0.0)
        u = evecs[:, :, -max_r:].flip(dims=[-1])  # [E, out_dim, max_r]
        s = torch.sqrt(s_sq)
        sqrt_s = torch.sqrt(s)
        # A = diag(1/sqrt_s) U^T M = diag(sqrt_s) V^T, B = U diag(sqrt_s)
        utm = torch.bmm(u.transpose(1, 2), m)  # [E, max_r, in_dim]
        inv_sqrt_s = torch.where(s > 1e-12, 1.0 / sqrt_s.clamp(min=1e-12), torch.zeros_like(sqrt_s))
        a_all = (utm * inv_sqrt_s.unsqueeze(-1)).cpu()
        b_all = (u * sqrt_s.unsqueeze(1)).cpu()
    else:
        # Gram matrix G = M^T M has shape [E, in_dim, in_dim]
        gram = torch.bmm(m.transpose(1, 2), m)
        evals, evecs = torch.linalg.eigh(gram)
        s_sq = evals[:, -max_r:].flip(dims=[-1]).clamp(min=0.0)
        v = evecs[:, :, -max_r:].flip(dims=[-1])  # [E, in_dim, max_r]
        s = torch.sqrt(s_sq)
        sqrt_s = torch.sqrt(s)
        # B = M V diag(1/sqrt_s) = U diag(sqrt_s), A = diag(sqrt_s) V^T
        mv = torch.bmm(m, v)  # [E, out_dim, max_r]
        inv_sqrt_s = torch.where(s > 1e-12, 1.0 / sqrt_s.clamp(min=1e-12), torch.zeros_like(sqrt_s))
        b_all = (mv * inv_sqrt_s.unsqueeze(1)).cpu()
        a_all = (v.transpose(1, 2) * sqrt_s.unsqueeze(-1)).cpu()

    a_list: list[torch.Tensor] = []
    b_list: list[torch.Tensor] = []
    for e, r in enumerate(rank_list):
        rr = max(0, min(r, max_possible))
        a_list.append(a_all[e, :rr, :].contiguous())
        b_list.append(b_all[e, :, :rr].contiguous())
    return a_list, b_list


def compute_cholesky_whitener(
    cov: torch.Tensor,
    damping_ratio: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute stable Cholesky factor L and its inverse L^{-1} for covariance C = L L^T."""
    c = cov.float().clone()
    c = 0.5 * (c + c.T)
    diag_mean = c.diagonal().mean().clamp(min=1e-6)
    eye = torch.eye(c.shape[0], dtype=torch.float32, device=c.device)

    damp = damping_ratio * diag_mean
    for _ in range(8):
        try:
            L = torch.linalg.cholesky(c + damp * eye)
            L_inv = torch.linalg.solve_triangular(L, eye, upper=False)
            return L, L_inv
        except RuntimeError:
            damp = damp * 10.0
    # Fallback via eigendecomposition
    evals, evecs = torch.linalg.eigh(c)
    evals = evals.clamp(min=float(diag_mean * damping_ratio))
    L = evecs * torch.sqrt(evals).unsqueeze(0)
    L_inv = (1.0 / torch.sqrt(evals)).unsqueeze(1) * evecs.T
    return L, L_inv


def batched_whitened_svd_low_rank(
    mats: torch.Tensor,
    L: torch.Tensor,
    L_inv: torch.Tensor,
    ranks: int | Sequence[int],
    svd_device: str = "cuda",
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Activation-aware SVD: factorize M @ L = B @ A_w, then unwhiten A = A_w @ L^{-1}.

    Directly minimizes ||(M - B A) X||_F^2 where C = X^T X / N = L L^T.
    """
    dev = svd_device if (svd_device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    m_dev = mats.to(device=dev, dtype=torch.float32)
    l_dev = L.to(device=dev, dtype=torch.float32)
    linv_dev = L_inv.to(device=dev, dtype=torch.float32)

    whitened = torch.matmul(m_dev, l_dev)
    a_w_list, b_list = batched_svd_low_rank(whitened, ranks=ranks, svd_device=dev)
    a_list = [
        (a_w.to(dev) @ linv_dev).cpu().contiguous() if a_w.shape[0] > 0 else a_w for a_w in a_w_list
    ]
    return a_list, b_list


def compute_batched_cholesky_whitener(
    covs: torch.Tensor,
    damping_ratio: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute batched Cholesky factors L and L^{-1} for [E, D, D] covariances.

    Returns:
      L: [E, D, D] lower-triangular factors
      L_inv: [E, D, D] inverse lower-triangular factors
      covs_reg: [E, D, D] regularized SPD covariances L @ L^T
    """
    c = covs.float()
    c = 0.5 * (c + c.transpose(-1, -2))
    e_count, dim, _ = c.shape
    dev = c.device

    diag_mean = c.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-6)  # [E]
    eye = torch.eye(dim, dtype=torch.float32, device=dev).unsqueeze(0)

    damp = (damping_ratio * diag_mean)[:, None, None]
    for _ in range(8):
        c_reg = c + damp * eye
        L, info = torch.linalg.cholesky_ex(c_reg)
        if int((info != 0).sum().item()) == 0:
            L_inv = torch.linalg.solve_triangular(L, eye.expand(e_count, -1, -1), upper=False)
            return L, L_inv, c_reg
        bad = (info != 0)[:, None, None]
        damp = torch.where(bad, damp * 10.0, damp)

    # Per-expert safe fallback via compute_cholesky_whitener
    l_list, linv_list, creg_list = [], [], []
    for e in range(e_count):
        le, linve = compute_cholesky_whitener(c[e], damping_ratio=damping_ratio)
        l_list.append(le)
        linv_list.append(linve)
        creg_list.append(le @ le.T)
    return torch.stack(l_list, dim=0), torch.stack(linv_list, dim=0), torch.stack(creg_list, dim=0)


def balance_ab_factors(
    a_mat: torch.Tensor,
    b_mat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact rank-1 norm balancing so ||B[:, k]||_2 == ||A[k, :]||_2.

    Preserves B @ A identically while preventing extreme scale mismatch between
    B and unwhitened A = A_w @ L^{-1} before bf16 storage.
    """
    if a_mat.shape[0] == 0:
        return a_mat, b_mat
    norm_a = a_mat.float().norm(dim=1)  # [r]
    norm_b = b_mat.float().norm(dim=0)  # [r]
    valid = (norm_a > 1e-12) & (norm_b > 1e-12)
    scale = torch.where(
        valid,
        torch.sqrt(norm_a / norm_b.clamp(min=1e-12)),
        torch.ones_like(norm_b),
    )
    b_bal = (b_mat.float() * scale.unsqueeze(0)).contiguous()
    a_bal = (a_mat.float() / scale.unsqueeze(1)).contiguous()
    return a_bal, b_bal


def batched_whitened_svd_per_expert(
    mats: torch.Tensor,
    L: torch.Tensor,
    L_inv: torch.Tensor,
    ranks: int | Sequence[int],
    svd_device: str = "cuda",
    balance_factors: bool = True,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Activation-aware SVD supporting either shared [D, D] or per-expert [E, D, D] L.

    Factorizes M_e @ L_e = B_e @ A_{w,e}, then unwhitens A_e = A_{w,e} @ L_e^{-1}.
    Directly minimizes ||(M_e - B_e A_e) L_e||_F^2 for each expert e.
    """
    dev = svd_device if (svd_device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    m_dev = mats.to(device=dev, dtype=torch.float32)
    l_dev = L.to(device=dev, dtype=torch.float32)
    linv_dev = L_inv.to(device=dev, dtype=torch.float32)

    whitened = torch.matmul(m_dev, l_dev)
    a_w_list, b_list = batched_svd_low_rank(whitened, ranks=ranks, svd_device=dev)

    per_expert_l = linv_dev.ndim == 3
    a_out: list[torch.Tensor] = []
    b_out: list[torch.Tensor] = []
    for e, (a_w, b_e) in enumerate(zip(a_w_list, b_list)):
        if a_w.shape[0] == 0:
            a_out.append(a_w)
            b_out.append(b_e)
            continue
        linv_e = linv_dev[e] if per_expert_l else linv_dev
        a_e = (a_w.to(dev) @ linv_e).cpu().contiguous()
        if balance_factors:
            a_e, b_e = balance_ab_factors(a_e, b_e)
        a_out.append(a_e)
        b_out.append(b_e)
    return a_out, b_out


def compute_rank_for_keep_ratio(
    target_keep_ratio: float,
    num_experts: int = 32,
    hidden_size: int = 1024,
    intermediate_size: int = 512,
    num_clusters: int = 1,
    use_base: bool = True,
    fused_gate_up: bool = False,
    delta_bytes_per_param: float = 2.0,
    base_bytes_per_param: float = 2.0,
) -> int:
    """Solve for the integer LoRA rank r matching target_keep_ratio of original bf16 expert bytes."""
    orig_expert_params = num_experts * 3 * hidden_size * intermediate_size
    orig_bytes = orig_expert_params * 2.0  # original model is bf16
    target_bytes = orig_bytes * target_keep_ratio

    base_bytes = (
        (num_clusters * 3 * hidden_size * intermediate_size * base_bytes_per_param)
        if use_base
        else 0.0
    )
    rem_bytes = max(0.0, target_bytes - base_bytes)

    if fused_gate_up:
        # gu: (2*d_ff + d_model)*r, down: (d_model + d_ff)*r
        params_per_rank_per_expert = (2 * intermediate_size + hidden_size) + (
            hidden_size + intermediate_size
        )
    else:
        # 3 projections, each (d_model + d_ff)*r
        params_per_rank_per_expert = 3 * (hidden_size + intermediate_size)

    bytes_per_rank = num_experts * params_per_rank_per_expert * delta_bytes_per_param
    max_rank = min(hidden_size, intermediate_size)
    rank = int(round(rem_bytes / max(bytes_per_rank, 1.0)))
    return max(0, min(max_rank, rank))


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


_HADAMARD_MAT_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _get_hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached orthonormal Sylvester Walsh-Hadamard matrix H_n (fixed math constant)."""
    key = (n, str(device), dtype)
    mat = _HADAMARD_MAT_CACHE.get(key)
    if mat is not None:
        return mat
    h = torch.tensor([[1.0]], dtype=torch.float32)
    cur = 1
    while cur < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        cur *= 2
    h = (h * (1.0 / math.sqrt(float(n)))).to(device=device, dtype=dtype).contiguous()
    _HADAMARD_MAT_CACHE[key] = h
    return h


def fwht_last(x: torch.Tensor) -> torch.Tensor:
    """Normalized orthonormal Walsh-Hadamard transform along the last dimension.

    For power-of-two n, satisfies fwht_last(fwht_last(x)) == x (symmetric orthogonal).
    Uses a cached orthonormal Sylvester matrix GEMM for n <= 2048 (10x-20x faster in
    eager PyTorch than butterfly kernel loops) and falls back to butterfly for larger n.
    """
    n = x.shape[-1]
    if n <= 1:
        return x.clone()
    if not is_power_of_two(n):
        blk = 1
        while (n % (blk * 2)) == 0:
            blk *= 2
        if blk == 1:
            return x.clone()
        orig_shape = x.shape
        y = fwht_last(x.reshape(*orig_shape[:-1], n // blk, blk))
        return y.reshape(*orig_shape)

    if n <= 2048:
        h_mat = _get_hadamard_matrix(n, x.device, x.dtype)
        return torch.matmul(x, h_mat)

    orig_dtype = x.dtype
    h = x.float().contiguous()
    step = 1
    while step < n:
        h = h.view(*h.shape[:-1], n // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack([a + b, a - b], dim=-2).reshape(*x.shape)
        step *= 2
    h = h * (1.0 / math.sqrt(float(n)))
    return h.to(dtype=orig_dtype)


def make_hadamard_signs(
    dim: int, seed: int = 13, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Deterministic +-1 int8 sign vector for randomized Walsh-Hadamard transform."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    signs = (torch.randint(0, 2, (dim,), generator=g, dtype=torch.int8) * 2 - 1).contiguous()
    return signs.to(device=device)


def apply_hadamard_to_matrix_and_hessian(
    W: torch.Tensor,
    H: torch.Tensor,
    signs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate W [..., out, in] and H [..., in, in] by R = diag(signs) @ H_fwht."""
    s = signs.to(device=W.device, dtype=torch.float32)
    W_rot = fwht_last(W.float() * s.view(*([1] * (W.ndim - 1)), -1))
    if H.ndim == 2:
        H_s = H.float() * (s.unsqueeze(1) * s.unsqueeze(0))
        H_rot = fwht_last(fwht_last(H_s).T).T
    else:
        H_s = H.float() * (s.view(1, -1, 1) * s.view(1, 1, -1))
        H_rot = fwht_last(fwht_last(H_s).transpose(-1, -2)).transpose(-1, -2)
    return W_rot, H_rot


def compute_routing_weights_and_importance(
    layer_cal: dict[str, Any],
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized linear routing weights alpha [E] and squared-weight importance rw2 [E]."""
    rw_sum = layer_cal.get("router_weight_sum")
    rc = layer_cal.get("router_counts")
    if rw_sum is None:
        alpha = torch.full((num_experts,), 1.0 / num_experts, dtype=torch.float32)
        return alpha, alpha.clone()
    rw = rw_sum.float().clamp(min=1e-6)
    alpha = rw / rw.sum()
    if rc is not None:
        counts = rc.float().clamp(min=1.0)
        # E[w^2] * count approx rw_sum^2 / count (exact under uniform per-expert active weight)
        rw2 = (rw * rw) / counts
    else:
        rw2 = rw
    rw2 = rw2 / rw2.sum().clamp(min=1e-12)
    return alpha, rw2
