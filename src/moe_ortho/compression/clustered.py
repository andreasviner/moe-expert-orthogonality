"""Clustered shared bases: experts grouped by their output embeddings, one base per cluster (Table 4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform

from moe_ortho.common import apply_expert_permutation, extract_expert_weights
from moe_ortho.compression.registry import register_method
from moe_ortho.layers import LowRankExperts
from moe_ortho.linalg import (
    batched_whitened_svd_low_rank,
    compute_cholesky_whitener,
    compute_rank_for_keep_ratio,
)


def _canonicalize_cluster_ids(labels: np.ndarray, num_clusters: int) -> torch.Tensor:
    """Relabel cluster IDs deterministically in order of first appearance (0..K_eff-1)."""
    mapping: dict[int, int] = {}
    out = np.zeros_like(labels, dtype=np.int64)
    for i, lab in enumerate(labels.tolist()):
        if lab not in mapping:
            mapping[lab] = len(mapping)
        out[i] = mapping[lab]
    return torch.from_numpy(out)


@torch.no_grad()
def compute_expert_embeddings(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    sample_inputs: torch.Tensor,
    sample_topk_index: torch.Tensor,
    sample_topk_weights: torch.Tensor,
    max_output_tokens: int = 128,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-expert normalized functional embeddings and similarity matrix [E, E].

    Args:
      similarity:
        - "output": cosine similarity of expert outputs on shared calibration inputs
        - "cooccurrence": routing co-occurrence profile similarity across calibration tokens
        - "hybrid": equal-weight concatenation of normalized output and co-occurrence profiles
        - "weight": cosine similarity of stacked raw weights (diagnostic baseline)
    Returns:
      embeddings: [E, M] L2-normalized float32 embeddings on CPU
      sim_matrix: [E, E] cosine similarity matrix on CPU
    """
    num_experts = w_gate.shape[0]
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    def _output_emb() -> torch.Tensor:
        x_sub = sample_inputs[:max_output_tokens].to(device=dev, dtype=torch.float32)
        wg = w_gate.to(device=dev, dtype=torch.float32)
        wu = w_up.to(device=dev, dtype=torch.float32)
        wd = w_down.to(device=dev, dtype=torch.float32)
        # [E, T, d_ff]
        gate = torch.einsum("td,efd->etf", x_sub, wg)
        up = torch.einsum("td,efd->etf", x_sub, wu)
        h = F.silu(gate) * up
        y = torch.einsum("etf,edf->etd", h, wd)  # [E, T, d_model]
        flat = y.reshape(num_experts, -1)
        return F.normalize(flat, dim=-1, eps=1e-8).cpu()

    def _cooc_emb() -> torch.Tensor:
        t_count = sample_topk_index.shape[0]
        idx = sample_topk_index.long()
        w = sample_topk_weights.float()
        prof = torch.zeros((num_experts, t_count), dtype=torch.float32)
        # Accumulate routing weight for every (expert, token) pair
        tok_ids = torch.arange(t_count, dtype=torch.long).unsqueeze(1).expand_as(idx)
        prof.index_put_((idx.reshape(-1), tok_ids.reshape(-1)), w.reshape(-1), accumulate=True)
        return F.normalize(prof, dim=-1, eps=1e-8)

    emb = _output_emb()

    sim = (emb @ emb.T).clamp(-1.0, 1.0)
    return emb, sim


def cluster_experts_from_embeddings(
    embeddings: torch.Tensor,
    num_clusters: int,
    linkage_method: str = "ward",
) -> torch.Tensor:
    """Deterministically cluster E experts into K clusters from normalized embeddings.

    Uses Ward hierarchical clustering on unit-sphere embeddings by default (which
    minimizes intra-cluster chordal / cosine distance and naturally avoids degenerate
    singleton clusters), or average linkage on cosine distance when specified.
    """
    num_experts = embeddings.shape[0]
    if num_clusters <= 1:
        return torch.zeros(num_experts, dtype=torch.long)
    if num_clusters >= num_experts:
        return torch.arange(num_experts, dtype=torch.long)

    emb_np = embeddings.detach().cpu().float().numpy()
    if linkage_method == "ward":
        Z = linkage(emb_np, method="ward", metric="euclidean")
    else:
        sim = np.clip(emb_np @ emb_np.T, -1.0, 1.0)
        dist = np.clip(1.0 - sim, 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        Z = linkage(squareform(dist, checks=False), method=linkage_method)

    raw_labels = fcluster(Z, t=num_clusters, criterion="maxclust")
    return _canonicalize_cluster_ids(raw_labels, num_clusters)


def align_cluster_neurons(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    cluster_ids: torch.Tensor,
    expert_weights: torch.Tensor,
    num_clusters: int,
    num_iters: int = 2,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply exact zero-loss intra-cluster neuron permutation alignment.

    Within each cluster c, aligns every expert's 512 hidden channels to the cluster's
    highest-frequency anchor (iter 1) and then to the updated routing-weighted cluster
    prototype (iter 2+) via exact linear sum assignment (Hungarian algorithm).

    Returns:
      (w_gate_al, w_up_al, w_down_al, mean_match_cosine)
    """
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    wg = w_gate.float().clone()
    wu = w_up.float().clone()
    wd = w_down.float().clone()
    alpha = expert_weights.float().cpu()

    match_cosines: list[float] = []

    def _neuron_feats(g: torch.Tensor, u: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        # [d_ff, 3*d_model] normalized row descriptors per hidden neuron
        f = torch.cat([g, u, d.T], dim=-1).to(dev)
        return F.normalize(f, dim=-1, eps=1e-8)

    for c in range(num_clusters):
        idx = torch.where(cluster_ids == c)[0]
        if idx.numel() <= 1:
            continue
        wc = alpha[idx]
        wc = wc / wc.sum().clamp(min=1e-8)
        anchor = int(idx[wc.argmax()].item())

        for it in range(max(1, num_iters)):
            if it == 0:
                proto_feat = _neuron_feats(wg[anchor], wu[anchor], wd[anchor])
            else:
                pg = (wg[idx] * wc[:, None, None]).sum(dim=0)
                pu = (wu[idx] * wc[:, None, None]).sum(dim=0)
                pd = (wd[idx] * wc[:, None, None]).sum(dim=0)
                proto_feat = _neuron_feats(pg, pu, pd)

            for e in idx.tolist():
                if it == 0 and e == anchor:
                    continue
                ef = _neuron_feats(wg[e], wu[e], wd[e])
                sim = (proto_feat @ ef.T).cpu().numpy()
                row_ind, col_ind = linear_sum_assignment(-sim)
                perm = torch.tensor(col_ind, dtype=torch.long)
                wg[e], wu[e], wd[e] = apply_expert_permutation(wg[e], wu[e], wd[e], perm)
                if it == max(1, num_iters) - 1:
                    match_cosines.append(float(sim[row_ind, col_ind].mean()))

    mean_cos = float(np.mean(match_cosines)) if match_cosines else 1.0
    return wg, wu, wd, mean_cos


@torch.no_grad()
def _compute_per_expert_hidden_covs(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    sample_inputs: torch.Tensor,
    sample_topk_index: torch.Tensor,
    sample_topk_weights: torch.Tensor,
    routed_blend: float = 0.5,
    damping_ratio: float = 0.05,
    device: str = "cpu",
) -> torch.Tensor:
    """Compute regularized post-SwiGLU hidden activation covariance [E, d_ff, d_ff]."""
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    num_experts, d_ff, _ = w_gate.shape
    x = sample_inputs.to(device=dev, dtype=torch.float32)
    wg = w_gate.to(device=dev, dtype=torch.float32)
    wu = w_up.to(device=dev, dtype=torch.float32)
    idx_tok = sample_topk_index.to(device=dev, dtype=torch.long)
    w_tok = sample_topk_weights.to(device=dev, dtype=torch.float32)

    eye = torch.eye(d_ff, device=dev, dtype=torch.float32)
    covs = torch.empty((num_experts, d_ff, d_ff), device=dev, dtype=torch.float32)

    for e in range(num_experts):
        h = F.silu(F.linear(x, wg[e])) * F.linear(x, wu[e])  # [T, d_ff]
        c_all = (h.T @ h) / max(x.shape[0], 1)
        tr_all = c_all.trace().clamp(min=1e-6)
        tok, pos = torch.where(idx_tok == e)
        if routed_blend > 0.0 and tok.numel() >= 8:
            hr = h[tok]
            wr = w_tok[tok, pos]
            c_r = ((hr * wr.unsqueeze(-1)).T @ hr) / wr.sum().clamp(min=1e-6)
            tr_r = c_r.trace().clamp(min=1e-6)
            c_e = (1.0 - routed_blend) * c_all + routed_blend * (c_r * (tr_all / tr_r))
        else:
            c_e = c_all
        diag_mean = c_e.diagonal().mean().clamp(min=1e-6)
        covs[e] = 0.5 * (c_e + c_e.T) + (damping_ratio * diag_mean) * eye

    return covs.cpu()


def _compute_cluster_bases(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    cluster_ids: torch.Tensor,
    expert_weights: torch.Tensor,
    num_clusters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute routing-weighted mean base per cluster: (base_g, base_u, base_d)."""
    _, d_ff, d_model = w_gate.shape
    bg = torch.zeros((num_clusters, d_ff, d_model), dtype=torch.float32)
    bu = torch.zeros((num_clusters, d_ff, d_model), dtype=torch.float32)
    bd = torch.zeros((num_clusters, d_model, d_ff), dtype=torch.float32)
    alpha = expert_weights.float().cpu()

    for c in range(num_clusters):
        idx = torch.where(cluster_ids == c)[0]
        if idx.numel() == 0:
            continue
        wc = alpha[idx]
        wc = wc / wc.sum().clamp(min=1e-12)
        bg[c] = (w_gate[idx].float() * wc[:, None, None]).sum(dim=0)
        bu[c] = (w_up[idx].float() * wc[:, None, None]).sum(dim=0)
        bd[c] = (w_down[idx].float() * wc[:, None, None]).sum(dim=0)
    return bg, bu, bd


@register_method("clustered_shared_svd")
def compress_clustered(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    num_clusters: int = 4,
    align_iters: int = 2,
    damping_ratio: float = 1e-2,
    down_damping_ratio: float = 0.05,
    **kwargs,
) -> dict[str, Any]:
    num_experts = model.config.num_local_experts
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    dtype = next(model.parameters()).dtype
    svd_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    rank = int(
        kwargs.get(
            "rank",
            compute_rank_for_keep_ratio(
                target_keep_ratio,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_clusters=num_clusters,
                use_base=True,
                fused_gate_up=False,
            ),
        )
    )

    align_cosines: list[float] = []
    cluster_sizes_summary: list[list[int]] = []

    for layer_idx, layer in enumerate(model.model.layers):
        c_l = calibration["layers"][layer_idx]
        w_gate, w_up, w_down = extract_expert_weights(layer.block_sparse_moe.experts)
        wg, wu, wd = w_gate.float(), w_up.float(), w_down.float()

        alpha = c_l["router_weight_sum"].float()
        alpha = alpha / alpha.sum().clamp(min=1e-12)

        emb, _ = compute_expert_embeddings(
            wg,
            wu,
            wd,
            c_l["sample_inputs"],
            c_l["sample_topk_index"],
            c_l["sample_topk_weights"],
            device=svd_device,
        )
        cids = cluster_experts_from_embeddings(
            emb, num_clusters=num_clusters, linkage_method="ward"
        )
        k_eff = int(cids.max().item()) + 1
        sizes = [int((cids == c).sum().item()) for c in range(k_eff)]
        cluster_sizes_summary.append(sizes)

        if k_eff < num_experts:
            wg, wu, wd, mean_cos = align_cluster_neurons(
                wg,
                wu,
                wd,
                cids,
                alpha,
                num_clusters=k_eff,
                num_iters=align_iters,
                device=svd_device,
            )
            align_cosines.append(mean_cos)

        base_g, base_u, base_d = _compute_cluster_bases(wg, wu, wd, cids, alpha, num_clusters=k_eff)
        # Pad base tensors to num_clusters if fewer unique clusters emerged (rare)
        if k_eff < num_clusters:
            pad_k = num_clusters - k_eff
            base_g = torch.cat(
                [base_g, torch.zeros((pad_k, intermediate_size, hidden_size))], dim=0
            )
            base_u = torch.cat(
                [base_u, torch.zeros((pad_k, intermediate_size, hidden_size))], dim=0
            )
            base_d = torch.cat(
                [base_d, torch.zeros((pad_k, hidden_size, intermediate_size))], dim=0
            )

        dg = wg - base_g[cids]
        du = wu - base_u[cids]
        dd = wd - base_d[cids]
        L_in, Linv_in = compute_cholesky_whitener(c_l["input_cov"], damping_ratio=damping_ratio)
        gA, gB = batched_whitened_svd_low_rank(dg, L_in, Linv_in, rank, svd_device=svd_device)
        uA, uB = batched_whitened_svd_low_rank(du, L_in, Linv_in, rank, svd_device=svd_device)

        # Use compressed gate/up hidden activations to whiten down_proj residuals
        wg_hat = base_g[cids] + torch.stack([b @ a for a, b in zip(gA, gB)], dim=0)
        wu_hat = base_u[cids] + torch.stack([b @ a for a, b in zip(uA, uB)], dim=0)
        h_covs = _compute_per_expert_hidden_covs(
            wg_hat,
            wu_hat,
            c_l["sample_inputs"],
            c_l["sample_topk_index"],
            c_l["sample_topk_weights"],
            routed_blend=0.5,
            damping_ratio=down_damping_ratio,
            device=svd_device,
        )
        dA: list[torch.Tensor] = []
        dB: list[torch.Tensor] = []
        for e in range(num_experts):
            Lh, Lh_inv = compute_cholesky_whitener(h_covs[e], damping_ratio=down_damping_ratio)
            a_e, b_e = batched_whitened_svd_low_rank(
                dd[e : e + 1], Lh, Lh_inv, rank, svd_device=svd_device
            )
            dA.append(a_e[0])
            dB.append(b_e[0])

        base_gu = torch.cat([base_g, base_u], dim=1)
        layer.block_sparse_moe.experts = LowRankExperts(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            base_gate_up=base_gu,
            base_down=base_d,
            cluster_ids=cids,
            gate_A=gA,
            gate_B=gB,
            up_A=uA,
            up_B=uB,
            down_A=dA,
            down_B=dB,
            dtype=dtype,
        )
    mean_al = round(float(np.mean(align_cosines)), 4) if align_cosines else None
    return {
        "num_clusters": num_clusters,
        "rank": rank,
        "similarity": "output",
        "align_neurons": True,
        "mean_align_cosine": mean_al,
        "whiten": True,
        "layer0_cluster_sizes": cluster_sizes_summary[0] if cluster_sizes_summary else [],
        "notes": f"Clustered shared bases K={num_clusters} (output+align+wSVD), r={rank}",
    }
