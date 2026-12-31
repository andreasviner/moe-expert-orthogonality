"""Expert geometry: weight cosine, functional nearest-neighbor cosine, and affine predictability.

All functions take one MoE layer as three weight tensors (W_gate and W_up of shape [E, d_ff, d],
W_down of shape [E, d, d_ff]) plus activations recorded at the input of the MoE block.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from moe_ortho.linalg import winsorize

Weights = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass
class LayerActivations:
    """Inputs and routing decisions of one MoE block on N chunks of S tokens."""

    x: torch.Tensor  # [N, S, d]
    index: torch.Tensor  # [N, S, k]
    weight: torch.Tensor  # [N, S, k]
    num_experts: int

    def flatten(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """All tokens in order: inputs [T, d], expert indices [T, k], and router weights [T, k]."""
        return self.x.flatten(0, 1), self.index.flatten(0, 1), self.weight.flatten(0, 1)

    def sample(
        self, max_tokens: int, chunks: slice = slice(None)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evenly spaced tokens from `chunks`, without position 0, as float32 inputs and routing."""
        x, index, weight = (t[chunks, 1:].flatten(0, 1) for t in (self.x, self.index, self.weight))
        stride = max(1, x.shape[0] // max_tokens)
        x, index, weight = (t[::stride][:max_tokens] for t in (x, index, weight))
        return x.float(), index.long(), weight.float()


def representative_layers(num_layers: int, extra: tuple[int, ...] = ()) -> list[int]:
    """Positions 0, 1, L/4, L/2, 3L/4, L-2, and L-1, plus any extra layers."""
    n = num_layers
    base = {0, 1, n // 4, n // 2, (3 * n) // 4, max(0, n - 2), max(0, n - 1), *extra}
    return sorted(i for i in base if i < n)


def swiglu(
    x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
) -> torch.Tensor:
    """Output of one bias-free SwiGLU block for inputs of shape [T, d]."""
    return (F.silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T


def _off_diagonal(n: int) -> torch.Tensor:
    return ~torch.eye(n, dtype=torch.bool)


def mean_weight_cosine(weights: Weights) -> float:
    """Mean pairwise cosine between experts, each flattened to one vector over all three matrices."""
    e = weights[0].shape[0]
    flat = torch.cat([w.float().reshape(e, -1) for w in weights], dim=1)
    flat = F.normalize(flat, dim=1)
    return float((flat @ flat.T)[_off_diagonal(e)].mean())


def random_weight_cosine_sd(d: int, d_ff: int) -> float:
    """Standard deviation of the cosine between two random expert weight vectors."""
    return (3 * d * d_ff) ** -0.5


def functional_cosines(outputs: torch.Tensor) -> dict[str, float]:
    """Cosines between experts evaluated on the same tokens.

    `outputs` has shape [E, T, d]. `c_fn` is the median over experts of the cosine to the nearest
    other expert, and `pair_cos` is the mean over all pairs.
    """
    e = outputs.shape[0]
    flat = F.normalize(outputs.reshape(e, -1), dim=-1)
    cos = flat @ flat.T
    off = _off_diagonal(e)
    return {
        "c_fn": float(cos.masked_fill(~off, -2.0).max(dim=-1).values.median()),
        "pair_cos": float(cos[off].mean()),
    }


def coactive_correlation(outputs: torch.Tensor) -> float:
    """Output correlation rho between the experts that are active on the same token.

    `outputs` has shape [T, k, d]: the unweighted output of each selected expert. For every token
    the mean inner product over pairs is divided by the mean squared norm; the ratios are then
    averaged over tokens.
    """
    k = outputs.shape[1]
    if k < 2:
        return 0.0
    mean_sq = outputs.pow(2).sum(dim=-1).mean(dim=-1).clamp(min=1e-12)
    sum_sq = outputs.sum(dim=1).pow(2).sum(dim=-1)
    cross = (sum_sq - outputs.pow(2).sum(dim=(1, 2))) / float(k * (k - 1))
    return float((cross / mean_sq).clamp(-0.95, 1.0).mean())


def _solve_ridge(x: torch.Tensor, y: torch.Tensor, lam_fraction: float) -> torch.Tensor:
    """Ridge regression without intercept, solved in the smaller of the two dimensions."""
    n, d = x.shape
    lam = max(lam_fraction * float(x.pow(2).sum()) / (n * d), 1e-6)
    if d <= n:
        gram = (x.T @ x) / n + lam * torch.eye(d, device=x.device)
        return torch.linalg.solve(gram, (x.T @ y) / n)
    kernel = (x @ x.T) / n + lam * torch.eye(n, device=x.device)
    return (x.T @ torch.linalg.solve(kernel, y)) / n


def affine_r2(
    x_fit: torch.Tensor,
    y_fit: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    lam_grid: tuple[float, ...] = (0.01, 0.05, 0.25, 1.0),
) -> float:
    """Held-out R^2, relative to the fit mean, of an affine map fitted by ridge regression.

    The penalty is chosen on the last quarter of the fit tokens.
    """
    x_mean, y_mean = x_fit.mean(dim=0, keepdim=True), y_fit.mean(dim=0, keepdim=True)
    xc, yc = x_fit - x_mean, y_fit - y_mean
    n_train = max(16, int(0.75 * xc.shape[0]))
    errors = []
    for lam in lam_grid:
        w = _solve_ridge(xc[:n_train], yc[:n_train], lam)
        errors.append(float((yc[n_train:] - xc[n_train:] @ w).pow(2).sum()))
    best = lam_grid[errors.index(min(errors))]

    w = _solve_ridge(xc, yc, best)
    residual = float((y_val - ((x_val - x_mean) @ w + y_mean)).pow(2).sum())
    return 1.0 - residual / (float((y_val - y_mean).pow(2).sum()) + 1e-12)


def _winsorize_pair(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale both members of each (x, y) pair so that |y| is at most 5 times its median."""
    norms = y.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (5.0 * norms.median().clamp(min=1e-6) / norms).clamp(max=1.0)
    return x * scale, y * scale


@torch.no_grad()
def layer_geometry(
    weights: Weights,
    act: LayerActivations,
    shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    fit_chunks: int = 12,
    val_chunks: int = 4,
    max_fit_tokens: int = 1024,
    max_val_tokens: int = 512,
    function_tokens: int = 128,
    device: str = "cuda",
) -> dict[str, Any]:
    """Weight cosine, c_fn, and affine predictability of one MoE layer (Tables 2 and 6).

    The first `fit_chunks` chunks are used to fit the affine maps and the next `val_chunks` chunks
    to evaluate them; c_fn uses the first `function_tokens` evaluation tokens. `shared` holds the
    weights of an always-active shared expert and, if present, its sigmoid gate.
    """
    fit = act.sample(max_fit_tokens, slice(None, fit_chunks))
    val = act.sample(max_val_tokens, slice(fit_chunks, fit_chunks + val_chunks))
    x_fit, idx_fit, w_fit = (t.to(device) for t in fit)
    x_val, idx_val, w_val = (t.to(device) for t in val)
    x_fit, x_val = winsorize(x_fit), winsorize(x_val)
    x_fn = x_val[:function_tokens]

    num_experts, d = weights[0].shape[0], x_fit.shape[1]
    y_fit = torch.zeros((x_fit.shape[0], d), device=device)
    y_val = torch.zeros((x_val.shape[0], d), device=device)
    all_outputs = torch.empty((num_experts, x_fn.shape[0], d))

    for e in range(num_experts):
        wg, wu, wd = (w[e].to(device=device, dtype=torch.float32) for w in weights)
        for x, idx, w, y in ((x_fit, idx_fit, w_fit, y_fit), (x_val, idx_val, w_val, y_val)):
            tok, slot = (idx == e).nonzero(as_tuple=True)
            if tok.numel():
                y.index_add_(0, tok, swiglu(x[tok], wg, wu, wd) * w[tok, slot].unsqueeze(-1))
        all_outputs[e] = swiglu(x_fn, wg, wu, wd).cpu()

    fn = functional_cosines(all_outputs)
    routed = affine_r2(*_winsorize_pair(x_fit, y_fit), *_winsorize_pair(x_val, y_val))
    row = {
        "weight_cos": round(mean_weight_cosine(weights), 6),
        "c_fn": round(fn["c_fn"], 5),
        "pair_cos": round(fn["pair_cos"], 5),
        "routed_affine_r2": round(routed, 5),
    }

    if shared is not None:
        wg, wu, wd = (w.to(device=device, dtype=torch.float32) for w in shared[:3])
        ys_fit, ys_val = swiglu(x_fit, wg, wu, wd), swiglu(x_val, wg, wu, wd)
        if shared[3] is not None:
            gate = shared[3].to(device=device, dtype=torch.float32)
            ys_fit = torch.sigmoid(x_fit @ gate.T) * ys_fit
            ys_val = torch.sigmoid(x_val @ gate.T) * ys_val
        total = float((y_val + ys_val).pow(2).sum()) + 1e-12
        row["shared_energy_fraction"] = round(float(ys_val.pow(2).sum()) / total, 4)
        row["shared_affine_r2"] = round(affine_r2(x_fit, ys_fit, x_val, ys_val), 5)
    return row


def summarize_geometry(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Model-level values: mean weight cosine, middle-layer medians, and the last profiled layer.

    The middle layers are all profiled layers except the first two and the last two.
    """
    rows = sorted(rows, key=lambda r: r["layer"])
    mid = rows[2:-2]
    return {
        "weight_cos": round(float(np.mean([r["weight_cos"] for r in rows])), 6),
        "mid_c_fn": round(float(np.median([r["c_fn"] for r in mid])), 4),
        "mid_pair_cos": round(float(np.median([r["pair_cos"] for r in mid])), 4),
        "last_layer": rows[-1],
    }
