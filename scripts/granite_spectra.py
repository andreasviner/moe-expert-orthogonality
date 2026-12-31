"""Effective rank of Granite-1B gate/up weights, plain and input-whitened (Table B.3, Granite rows).

    python scripts/granite_spectra.py

For Layers 0, 5, 11, 17 and 23, stacks each expert's gate and up projections into one
1024 x 1024 matrix and reports, averaged over the 32 experts: the Shannon effective rank of its
singular values (the table divides it by 1024), the same after whitening with the layer's input
covariance, and the rank holding 95% of the whitened energy. Inputs come from the first 18
calibration chunks (position 0 dropped, Winsorized at 5x the median norm). Also reports the
normalized effective rank of a same-shape Gaussian matrix.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from moe_ortho.common import (
    CACHE_DIR,
    GRANITE_ID,
    cleanup_gpu,
    default_device,
    extract_expert_weights,
    load_model,
    load_tokenizer,
    save_json,
)
from moe_ortho.data import calibration_chunks

LAYERS = (0, 5, 11, 17, 23)
FIT_CHUNKS = 18


def winsorize_rows(x: torch.Tensor, clip_mult: float = 5.0) -> torch.Tensor:
    norms = x.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    cap = clip_mult * norms.median().clamp(min=1e-6)
    return x * torch.clamp(cap / norms, max=1.0)


def safe_cholesky_psd(cov: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    """Cholesky factor of cov + eps*I, raising eps until it succeeds (eigen fallback)."""
    c = 0.5 * (cov + cov.T)
    eps = damp * c.diagonal().mean().clamp(min=1e-6)
    eye = torch.eye(c.shape[0], device=c.device, dtype=c.dtype)
    for mult in (1.0, 4.0, 16.0, 64.0):
        try:
            return torch.linalg.cholesky(c + (eps * mult) * eye)
        except RuntimeError:
            continue
    evals, evecs = torch.linalg.eigh(c)
    return evecs * evals.clamp(min=float(eps)).sqrt().unsqueeze(0)


def effective_rank_from_sv(s: torch.Tensor) -> tuple[float, int]:
    """Shannon effective rank exp(H(p)), p_i = s_i^2 / sum_j s_j^2, and the 95%-energy rank."""
    p = s.float().pow(2)
    probs = (p / p.sum().clamp(min=1e-12)).clamp(min=1e-15)
    eff = float(torch.exp(-(probs * probs.log()).sum()).item())
    r95 = int((torch.cumsum(probs, dim=0) < 0.95).sum().item()) + 1
    return eff, min(r95, len(s))


@torch.no_grad()
def layer_spectra(
    x_fit: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor
) -> dict[str, float]:
    gate_up = torch.cat([w_gate, w_up], dim=1)  # [E, 2 d_ff, d_model]
    xw = winsorize_rows(x_fit, 5.0)
    L = safe_cholesky_psd((xw.T @ xw) / max(xw.shape[0], 1), damp=0.01)
    plain, whitened, r95 = [], [], []
    for e in range(gate_up.shape[0]):
        plain.append(effective_rank_from_sv(torch.linalg.svdvals(gate_up[e]))[0])
        eff, r = effective_rank_from_sv(torch.linalg.svdvals(gate_up[e] @ L))
        whitened.append(eff)
        r95.append(r)
    n = len(plain)
    return {
        "eff_rank": round(sum(plain) / n, 1),
        "eff_rank_normalized": round(sum(plain) / n / min(gate_up.shape[1:]), 3),
        "whitened_eff_rank": round(sum(whitened) / n, 1),
        "whitened_rank_95": round(sum(r95) / n, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=CACHE_DIR / "granite_spectra.json")
    args = parser.parse_args()
    device = args.device or default_device()

    tokenizer = load_tokenizer(GRANITE_ID)
    chunks = calibration_chunks(tokenizer, FIT_CHUNKS)
    model = load_model(GRANITE_ID, device=device)
    d_model = model.config.hidden_size

    captured: dict[int, list[torch.Tensor]] = {li: [] for li in LAYERS}

    def make_hook(li: int):
        def pre_hook(_mod, inputs):
            captured[li].append(inputs[0][:, 1:, :].reshape(-1, d_model).to(torch.bfloat16).cpu())

        return pre_hook

    hooks = [
        model.model.layers[li].block_sparse_moe.register_forward_pre_hook(make_hook(li))
        for li in LAYERS
    ]
    with torch.no_grad():
        for start in range(0, FIT_CHUNKS, 2):
            model(input_ids=chunks[start : start + 2].to(device), use_cache=False)
    for h in hooks:
        h.remove()

    results: dict[str, dict] = {}
    for li in LAYERS:
        w_gate, w_up, _ = extract_expert_weights(model.model.layers[li].block_sparse_moe.experts)
        x_fit = torch.cat(captured[li]).to(device=device, dtype=torch.float32)
        results[f"L{li}"] = layer_spectra(
            x_fit, w_gate.to(device, torch.float32), w_up.to(device, torch.float32)
        )
        print(f"L{li:02d}: {results[f'L{li}']}", flush=True)

    g = torch.randn(1024, 1024, generator=torch.Generator().manual_seed(0))
    results["gaussian_eff_rank_normalized"] = round(
        effective_rank_from_sv(torch.linalg.svdvals(g))[0] / 1024, 3
    )
    del model
    cleanup_gpu()
    save_json(args.out, results)


if __name__ == "__main__":
    main()
