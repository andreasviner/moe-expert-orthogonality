"""Matched-memory SVD probes on OLMoE pretraining checkpoints, Layers 0 and 15 (Table B.2).

    python scripts/probe_olmoe_checkpoints.py
    python scripts/probe_olmoe_checkpoints.py --revisions step5000-tokens20B main

For each checkpoint, captures the inputs and routing of Layers 0 and 15 on 16 WikiText-2 test
chunks (12 for fitting, 4 held out), then compares at 30% expert memory:
direct SVD (rank 204) against monomial-aligned shared-base SVD (rank 194 plus the base), both
without and with input whitening. Reports relative layer-output MSE on the held-out tokens, the
weight residual before and after alignment, and c_fn. The model is loaded whole onto one GPU
(about 14 GB in bfloat16).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from moe_ortho.common import CACHE_DIR, cleanup_gpu, default_device, load_tokenizer, save_json
from moe_ortho.compression.alignment import align_experts_permutation
from moe_ortho.data import wikitext_test_chunks
from moe_ortho.linalg import (
    batched_svd_low_rank,
    batched_whitened_svd_low_rank,
    compute_cholesky_whitener,
)

OLMOE_ID = "allenai/OLMoE-1B-7B-0924"

# (revision, training step, training tokens in billions)
CHECKPOINTS: list[tuple[str, int, int]] = [
    ("step5000-tokens20B", 5_000, 20),
    ("step25000-tokens104B", 25_000, 104),
    ("step100000-tokens419B", 100_000, 419),
    ("step400000-tokens1677B", 400_000, 1677),
    ("main", 1_220_000, 5117),
]
PROBE_LAYERS = (0, 15)


# ---------------------------------------------------------------------------
# Activation capture
# ---------------------------------------------------------------------------


def winsorize_tokens(x: torch.Tensor, mult: float = 5.0) -> torch.Tensor:
    """Scale down tokens whose L2 norm exceeds `mult` times the median norm."""
    xf = x.float()
    norms = xf.norm(dim=-1)
    cap = float(mult) * norms.median().clamp(min=1e-6)
    scale = torch.clamp(cap / norms.clamp(min=1e-6), max=1.0)
    return xf * scale.unsqueeze(-1)


@torch.no_grad()
def capture_layer_inputs_and_routes(
    model: nn.Module,
    chunks: torch.Tensor,
    layer_indices: tuple[int, ...] = PROBE_LAYERS,
    device: str = "cuda",
    batch_size: int = 4,
) -> dict[int, dict[str, torch.Tensor]]:
    """Record the MoE input X and the router's (index, weight) for the given layers."""
    model.eval()
    n_chunks, seq_len = int(chunks.shape[0]), int(chunks.shape[1])
    d_model = int(model.config.hidden_size)
    top_k = int(model.config.num_experts_per_tok)

    bufs = {
        li: {
            "X": torch.empty((n_chunks, seq_len, d_model), dtype=torch.bfloat16),
            "idx": torch.empty((n_chunks, seq_len, top_k), dtype=torch.int16),
            "w": torch.empty((n_chunks, seq_len, top_k), dtype=torch.float16),
        }
        for li in layer_indices
    }
    cur = [0, 0]

    def make_hook(li: int):
        def hook(_mod, inp, out):
            _, scores, indices = out
            bsz = cur[1] - cur[0]
            buf = bufs[li]
            buf["X"][cur[0] : cur[1]].copy_(
                inp[0].view(bsz, seq_len, d_model).to(torch.bfloat16).cpu()
            )
            buf["idx"][cur[0] : cur[1]].copy_(
                indices.view(bsz, seq_len, top_k).to(torch.int16).cpu()
            )
            buf["w"][cur[0] : cur[1]].copy_(
                scores.view(bsz, seq_len, top_k).to(torch.float16).cpu()
            )

        return hook

    hooks = [
        model.model.layers[li].mlp.gate.register_forward_hook(make_hook(li)) for li in layer_indices
    ]
    try:
        for start in range(0, n_chunks, batch_size):
            end = min(start + batch_size, n_chunks)
            cur[0], cur[1] = start, end
            model.model(input_ids=chunks[start:end].to(device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return bufs


def split_fit_val_tokens(
    layer_buf: dict[str, torch.Tensor],
    num_experts: int,
    n_fit_chunks: int = 12,
    max_fit_tokens: int = 1024,
    max_val_tokens: int = 512,
) -> dict[str, torch.Tensor]:
    """Disjoint fit/validation token sets: position 0 dropped, strided, Winsorized at 5x median."""
    xc, ic, wc = layer_buf["X"], layer_buf["idx"].long(), layer_buf["w"].float()
    d_model, top_k = int(xc.shape[-1]), int(ic.shape[-1])

    fit_x = xc[:n_fit_chunks, 1:].reshape(-1, d_model)
    fit_i = ic[:n_fit_chunks, 1:].reshape(-1, top_k)
    fit_w = wc[:n_fit_chunks, 1:].reshape(-1, top_k)
    sf = max(1, fit_x.shape[0] // max_fit_tokens)

    val_x = xc[n_fit_chunks:, 1:].reshape(-1, d_model)
    val_i = ic[n_fit_chunks:, 1:].reshape(-1, top_k)
    val_w = wc[n_fit_chunks:, 1:].reshape(-1, top_k)
    sv = max(1, val_x.shape[0] // max_val_tokens)

    # Mean routing weight per expert over all fit tokens.
    pi_expected = torch.zeros(num_experts, dtype=torch.float32)
    pi_expected.scatter_add_(0, fit_i.reshape(-1), fit_w.reshape(-1))
    pi_expected /= float(max(1, fit_i.shape[0]))

    return {
        "X_fit": winsorize_tokens(fit_x[::sf][:max_fit_tokens]),
        "X_val": winsorize_tokens(val_x[::sv][:max_val_tokens]),
        "idx_val": val_i[::sv][:max_val_tokens],
        "w_val": val_w[::sv][:max_val_tokens],
        "pi_expected": pi_expected,
    }


# ---------------------------------------------------------------------------
# Similarity and matched-memory probe
# ---------------------------------------------------------------------------


def effective_rank_from_svals(s: torch.Tensor) -> float:
    """Shannon effective rank exp(H(p)) with p_i = s_i^2 / sum_j s_j^2."""
    p = s.float().pow(2).clamp(min=0.0)
    tot = p.sum()
    if tot <= 0:
        return 0.0
    p = (p / tot).clamp(min=1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


@torch.no_grad()
def functional_similarity(
    W_g: torch.Tensor,
    W_u: torch.Tensor,
    W_d: torch.Tensor,
    X_val: torch.Tensor,
    n_func: int = 128,
    device: str = "cpu",
) -> dict[str, float]:
    """c_fn (median nearest-neighbour output cosine), mean pair cosine and effective rank."""
    E, _, d_model = W_g.shape
    n = min(int(n_func), int(X_val.shape[0]))
    xv = X_val[:n].to(device=device, dtype=torch.float32)
    Y = torch.empty((E, n, d_model), dtype=torch.float32)
    for e in range(E):
        wg = W_g[e].to(device=device, dtype=torch.float32)
        wu = W_u[e].to(device=device, dtype=torch.float32)
        wd = W_d[e].to(device=device, dtype=torch.float32)
        Y[e] = ((F.silu(xv @ wg.T) * (xv @ wu.T)) @ wd.T).cpu()

    off = ~torch.eye(E, dtype=torch.bool)
    Y_flat = Y.reshape(E, -1)
    cos = F.normalize(Y_flat, dim=-1) @ F.normalize(Y_flat, dim=-1).T
    c_fn = float(cos.masked_fill(~off, -2.0).max(dim=-1).values.median().item())
    G = Y_flat @ Y_flat.T
    eigs = torch.linalg.eigvalsh(0.5 * (G + G.T)).clamp(min=0.0)
    erank = effective_rank_from_svals(eigs.sqrt())
    return {
        "func_nn": round(c_fn, 5),
        "func_pair_cos": round(float(cos[off].mean().item()), 5),
        "func_eff_rank": round(erank, 2),
        "func_eff_rank_ratio": round(erank / max(float(E), 1.0), 4),
    }


def mean_weight_cosine(W_g: torch.Tensor, W_u: torch.Tensor, W_d: torch.Tensor) -> float:
    E = W_g.shape[0]
    flat = torch.stack(
        [
            F.normalize(
                torch.cat(
                    [
                        W_g[e].float().reshape(-1),
                        W_u[e].float().reshape(-1),
                        W_d[e].float().reshape(-1),
                    ]
                ),
                dim=0,
            ).cpu()
            for e in range(E)
        ]
    )
    cos = flat @ flat.T
    return round(float(cos[~torch.eye(E, dtype=torch.bool)].mean().item()), 6)


def matched_memory_ranks(
    num_experts: int, d_model: int, d_ff: int, target_keep: float = 0.30
) -> dict[str, float]:
    """Ranks giving `target_keep` of expert memory for direct SVD and for shared base + deltas."""
    unit = float(d_model + d_ff) / float(d_model * d_ff)
    r_direct = max(1, int(math.floor(target_keep / unit)))
    r_base = max(1, int(math.floor((target_keep - 1.0 / num_experts) / unit)))
    return {
        "r_direct": r_direct,
        "r_base": r_base,
        "keep_direct": round(r_direct * unit, 6),
        "keep_base": round(1.0 / num_experts + r_base * unit, 6),
    }


@torch.no_grad()
def matched_memory_probe(
    W_g: torch.Tensor,  # [E, d_ff, d_model]
    W_u: torch.Tensor,  # [E, d_ff, d_model]
    W_d: torch.Tensor,  # [E, d_model, d_ff]
    X_fit: torch.Tensor,
    X_val: torch.Tensor,
    idx_val: torch.Tensor,
    w_val: torch.Tensor,
    pi_expected: torch.Tensor,
    target_keep: float = 0.30,
    device: str = "cuda",
) -> dict[str, float]:
    """Held-out relative output MSE of six compressions of one MoE layer at matched memory.

    1. direct SVD                      4. whitened direct SVD
    2. shared base + SVD deltas        5. whitened shared base + SVD deltas
    3. aligned shared base + deltas    6. whitened aligned shared base + deltas

    The shared base is the routing-weighted mean expert. Alignment is the monomial alignment of
    Section 4 (whitened matching, prototype-optimal scaling, two iterations). Whitening uses the
    input covariance of X_fit for gate/up and the per-expert hidden covariance for down.
    """
    E, d_ff, d_model = int(W_g.shape[0]), int(W_g.shape[1]), int(W_g.shape[2])
    ranks = matched_memory_ranks(E, d_model, d_ff, target_keep)
    r_dir, r_base = ranks["r_direct"], ranks["r_base"]

    xf = X_fit.float()
    xv = X_val.to(device=device, dtype=torch.float32)
    iv = idx_val.to(device=device, dtype=torch.long)
    wv = w_val.to(device=device, dtype=torch.float32)

    cov_in = (xf.T @ xf) / float(max(xf.shape[0], 1))
    L_in, L_in_inv = compute_cholesky_whitener(cov_in.cpu(), damping_ratio=0.01)

    p_w = pi_expected.float().cpu()
    p_w = p_w / p_w.sum().clamp(min=1e-8)

    def routed_output(wg_t, wu_t, wd_t) -> torch.Tensor:
        y = torch.zeros((xv.shape[0], d_model), device=device, dtype=torch.float32)
        for e in range(E):
            mask = iv == e
            if not mask.any():
                continue
            tok, slot = mask.nonzero(as_tuple=True)
            xe = xv[tok]
            wg_e = wg_t[e].to(device=device, dtype=torch.float32)
            wu_e = wu_t[e].to(device=device, dtype=torch.float32)
            wd_e = wd_t[e].to(device=device, dtype=torch.float32)
            ye = (F.silu(xe @ wg_e.T) * (xe @ wu_e.T)) @ wd_e.T
            y.index_add_(0, tok, ye * wv[tok, slot].unsqueeze(-1))
        return y

    def reconstruct(a_list, b_list) -> torch.Tensor:
        return torch.stack([b @ a for a, b in zip(a_list, b_list)], dim=0)

    def down_whitened_svd(wd_target, wg_ref, wu_ref, rank: int) -> torch.Tensor:
        """Per-expert SVD of W_d whitened by the hidden covariance on the first 512 fit tokens."""
        x_sub = xf[: min(512, xf.shape[0])].to(device=device, dtype=torch.float32)
        eye = torch.eye(d_ff, device=device, dtype=torch.float32)
        out = []
        for e in range(E):
            wg_e = wg_ref[e].to(device=device, dtype=torch.float32)
            wu_e = wu_ref[e].to(device=device, dtype=torch.float32)
            wd_e = wd_target[e].to(device=device, dtype=torch.float32)
            h = F.silu(x_sub @ wg_e.T) * (x_sub @ wu_e.T)
            cov_h = (h.T @ h) / float(max(h.shape[0], 1))
            damp = max(0.01 * float(torch.trace(cov_h).item()) / d_ff, 1e-6)
            cov_h = cov_h + damp * eye
            try:
                Lh = torch.linalg.cholesky(cov_h)
                Lh_inv = torch.linalg.solve_triangular(Lh, eye, upper=False)
                # W_d Lh = U S V^T  =>  W_d ~ (U_r S_r)(V_r^T Lh^{-1})
                U, S, Vh = torch.linalg.svd(wd_e @ Lh, full_matrices=False)
                r = min(rank, S.shape[0])
                wd_hat = (U[:, :r] * S[:r].unsqueeze(0)) @ (Vh[:r] @ Lh_inv)
            except Exception:  # Cholesky failed: fall back to the unwhitened SVD
                U, S, Vh = torch.linalg.svd(wd_e, full_matrices=False)
                r = min(rank, S.shape[0])
                wd_hat = (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r]
            out.append(wd_hat.cpu())
        return torch.stack(out, dim=0)

    def weighted_mean(w: torch.Tensor) -> torch.Tensor:
        return (w * p_w[:, None, None]).sum(dim=0)

    def relative_residual(wg, wu, wd, bg, bu, bd) -> float:
        total = float((wg.pow(2).sum() + wu.pow(2).sum() + wd.pow(2).sum()).item())
        resid = float(
            ((wg - bg).pow(2).sum() + (wu - bu).pow(2).sum() + (wd - bd).pow(2).sum()).item()
        )
        return math.sqrt(resid / max(total, 1e-12))

    wg = W_g.detach().float().cpu()
    wu = W_u.detach().float().cpu()
    wd = W_d.detach().float().cpu()

    y_ref = routed_output(wg, wu, wd)
    ref_energy = max(float(y_ref.pow(2).sum().item()), 1e-12)

    def rel_mse(wg_h, wu_h, wd_h) -> float:
        return round(
            float((routed_output(wg_h, wu_h, wd_h) - y_ref).pow(2).sum().item() / ref_energy), 6
        )

    def svd(w, rank):
        return reconstruct(*batched_svd_low_rank(w, rank, svd_device=device))

    def wsvd(w, rank):
        return reconstruct(
            *batched_whitened_svd_low_rank(w, L_in, L_in_inv, rank, svd_device=device)
        )

    # 1. Direct SVD
    mse_direct = rel_mse(svd(wg, r_dir), svd(wu, r_dir), svd(wd, r_dir))

    # 2. Shared base + SVD deltas
    bg, bu, bd = weighted_mean(wg), weighted_mean(wu), weighted_mean(wd)
    resid_before = relative_residual(wg, wu, wd, bg, bu, bd)
    mse_shared = rel_mse(
        bg + svd(wg - bg, r_base), bu + svd(wu - bu, r_base), bd + svd(wd - bd, r_base)
    )

    # 3. Monomial alignment, then shared base + SVD deltas
    wg_al, wu_al, wd_al, _ = align_experts_permutation(
        wg,
        wu,
        wd,
        router_counts=p_w,
        base_weighting="router",
        match_mode="whitened",
        scale_mode="proto_optimal",
        L_in=L_in,
        num_iters=2,
        compute_device=device,
    )
    y_al = routed_output(wg_al, wu_al, wd_al)  # alignment alone must not change the output
    pre_svd_rel_err = float((y_al - y_ref).norm().item() / max(float(y_ref.norm().item()), 1e-12))
    bg_al, bu_al, bd_al = weighted_mean(wg_al), weighted_mean(wu_al), weighted_mean(wd_al)
    resid_after = relative_residual(wg_al, wu_al, wd_al, bg_al, bu_al, bd_al)
    mse_aligned = rel_mse(
        bg_al + svd(wg_al - bg_al, r_base),
        bu_al + svd(wu_al - bu_al, r_base),
        bd_al + svd(wd_al - bd_al, r_base),
    )

    # 4. Whitened direct SVD
    mse_w_direct = rel_mse(wsvd(wg, r_dir), wsvd(wu, r_dir), down_whitened_svd(wd, wg, wu, r_dir))

    # 5. Whitened shared base + SVD deltas
    mse_w_shared = rel_mse(
        bg + wsvd(wg - bg, r_base),
        bu + wsvd(wu - bu, r_base),
        bd + down_whitened_svd(wd - bd, wg, wu, r_base),
    )

    # 6. Whitened aligned shared base + SVD deltas
    mse_w_aligned = rel_mse(
        bg_al + wsvd(wg_al - bg_al, r_base),
        bu_al + wsvd(wu_al - bu_al, r_base),
        bd_al + down_whitened_svd(wd_al - bd_al, wg_al, wu_al, r_base),
    )

    return {
        **ranks,
        "weight_residual_before_alignment": round(resid_before, 5),
        "weight_residual_after_alignment": round(resid_after, 5),
        "alignment_pre_svd_rel_err": round(pre_svd_rel_err, 7),
        "mse_direct_svd": mse_direct,
        "mse_shared_svd": mse_shared,
        "mse_aligned_shared_svd": mse_aligned,
        "mse_whitened_direct_svd": mse_w_direct,
        "mse_whitened_shared_svd": mse_w_shared,
        "mse_whitened_aligned_shared_svd": mse_w_aligned,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def probe_checkpoint(revision: str, chunks: torch.Tensor, device: str) -> dict:
    model = AutoModelForCausalLM.from_pretrained(
        OLMOE_ID,
        revision=revision,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map={"": device} if device.startswith("cuda") else None,
        use_kernels=False,
    )
    model.eval()
    num_experts = int(model.config.num_experts)
    d_ff = int(model.config.intermediate_size)

    bufs = capture_layer_inputs_and_routes(model, chunks, PROBE_LAYERS, device=device)
    out = {}
    for li in PROBE_LAYERS:
        toks = split_fit_val_tokens(bufs[li], num_experts)
        experts = model.model.layers[li].mlp.experts
        wg = experts.gate_up_proj.detach()[:, :d_ff, :]
        wu = experts.gate_up_proj.detach()[:, d_ff:, :]
        wd = experts.down_proj.detach()
        sim = functional_similarity(wg, wu, wd, toks["X_val"], n_func=128, device=device)
        probe = matched_memory_probe(
            wg,
            wu,
            wd,
            toks["X_fit"],
            toks["X_val"],
            toks["idx_val"],
            toks["w_val"],
            toks["pi_expected"],
            target_keep=0.30,
            device=device,
        )
        out[f"L{li}"] = {"weight_cos": mean_weight_cosine(wg, wu, wd), **sim, "probe_30pct": probe}
        print(
            f"  L{li:02d}: c_fn={sim['func_nn']:.3f} | direct {probe['mse_direct_svd']:.4f} vs "
            f"aligned {probe['mse_aligned_shared_svd']:.4f} | whitened direct "
            f"{probe['mse_whitened_direct_svd']:.4f} vs aligned {probe['mse_whitened_aligned_shared_svd']:.4f}",
            flush=True,
        )
    del model, bufs
    cleanup_gpu()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--revisions", nargs="*", help="subset of checkpoint revisions (default: all five)"
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=CACHE_DIR / "olmoe_checkpoint_probe.json")
    args = parser.parse_args()
    device = args.device or default_device()

    tokenizer = load_tokenizer(OLMOE_ID)
    chunks = wikitext_test_chunks(tokenizer, 16)

    selected = [c for c in CHECKPOINTS if not args.revisions or c[0] in args.revisions]
    results = {"model_id": OLMOE_ID, "checkpoints": {}}
    for revision, step, tokens_b in selected:
        print(f"{revision} (step {step:,}, {tokens_b:,}B tokens)", flush=True)
        results["checkpoints"][revision] = {
            "step": step,
            "tokens_b": tokens_b,
            **probe_checkpoint(revision, chunks, device),
        }
        save_json(args.out, results)


if __name__ == "__main__":
    main()
