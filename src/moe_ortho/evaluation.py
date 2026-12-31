"""Perplexity on fixed-length token chunks, with paired bootstrap confidence intervals."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def chunk_nll(
    model: nn.Module, chunks: torch.Tensor, device: str = "cuda", batch_size: int = 4
) -> tuple[torch.Tensor, int]:
    """Summed next-token NLL of every chunk, and the number of target tokens per chunk."""
    model.eval()
    out = []
    for start in range(0, chunks.shape[0], batch_size):
        batch = chunks[start : start + batch_size].to(device)
        logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
        targets = batch[:, 1:]
        loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        out.append(loss.double().sum(dim=1).cpu())
    return torch.cat(out), chunks.shape[1] - 1


def perplexity(
    model: nn.Module, chunks: torch.Tensor, device: str = "cuda", batch_size: int = 4
) -> float:
    nll, n_tok = chunk_nll(model, chunks, device=device, batch_size=batch_size)
    return math.exp(float(nll.sum()) / (n_tok * chunks.shape[0]))


def bootstrap_ppl_ci(
    nll: torch.Tensor, tokens_per_chunk: int, n_boot: int = 2000, seed: int = 42
) -> dict[str, float]:
    """Perplexity with a 95% percentile interval from resampling whole chunks."""
    means = nll.numpy() / tokens_per_chunk
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, means.size, size=(n_boot, means.size))
    boot = np.exp(means[idx].mean(axis=1))
    low, high = np.percentile(boot, [2.5, 97.5])
    return {
        "ppl": round(float(np.exp(means.mean())), 4),
        "ci95_low": round(float(low), 4),
        "ci95_high": round(float(high), 4),
    }
