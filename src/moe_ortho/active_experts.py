"""Active-expert pruning: output rescaling rules for running k' < k experts per token (Section 5)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Short names used in scripts and result files, in the column order of Table B.6.
RULES = ("renorm", "l1", "l2", "var", "mmse")


def prune_routing(
    weights: torch.Tensor, index: torch.Tensor, k_keep: int, rule: str, rho: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the `k_keep` largest router weights of every token and rescale them.

    `weights` and `index` have shape [T, k]. The weights must be positive but need not sum to 1:
    their sum S_k is preserved, and the kept weights become S_k * gamma * w_tilde, where w_tilde is
    renormalized to sum to 1. With f the kept fraction of the L1 norm, the rules are

      renorm  gamma = 1
      l1      gamma = f                (gamma_MMSE at rho = 0; keeps the original weights)
      l2      gamma = f / sqrt(q)      (gamma_var at rho = 0)
      var     gamma_var(rho)           (matches the output second moment)
      mmse    gamma_MMSE(rho)          (minimizes the single-layer squared error)

    Returns the kept indices and weights, both of shape [T, k_keep].
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")
    p, order = torch.sort(weights.float(), dim=-1, descending=True)
    kept_index = torch.gather(index, -1, order)[:, :k_keep]
    if k_keep >= p.shape[-1]:
        return kept_index, p.to(weights.dtype)

    total = p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    w = p / total
    f = w[:, :k_keep].sum(dim=-1, keepdim=True).clamp(min=1e-8)
    w_tilde = w[:, :k_keep] / f
    full_sq = w.pow(2).sum(dim=-1, keepdim=True)
    kept_sq = w_tilde.pow(2).sum(dim=-1, keepdim=True)

    if rule == "renorm":
        gamma = torch.ones_like(f)
    elif rule == "l1":
        gamma = f
    elif rule in ("l2", "var"):
        r = rho if rule == "var" else 0.0
        numerator = ((1.0 - r) * full_sq + r).clamp(min=1e-8)
        gamma = torch.sqrt(numerator / ((1.0 - r) * kept_sq + r).clamp(min=1e-8))
    else:
        numerator = ((1.0 - rho) * f * kept_sq + rho).clamp(min=1e-8)
        gamma = numerator / ((1.0 - rho) * kept_sq + rho).clamp(min=1e-8)
    return kept_index, (total * gamma * w_tilde).to(weights.dtype)


def selected_expert_outputs(experts, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Unweighted output of every selected expert: [T, k, d] for inputs [T, d], indices [T, k]."""
    num_tokens, k = index.shape
    gate_up, down = experts.gate_up_proj, experts.down_proj
    sorted_experts, order = torch.sort(index.reshape(-1).long())
    grouped_inputs = x[order // k]
    counts = torch.bincount(sorted_experts, minlength=gate_up.shape[0]).tolist()

    outputs = torch.empty_like(grouped_inputs)
    start = 0
    for e, count in enumerate(counts):
        if count == 0:
            continue
        stop = start + count
        gate, up = F.linear(grouped_inputs[start:stop], gate_up[e]).chunk(2, dim=-1)
        outputs[order[start:stop]] = F.linear(F.silu(gate) * up, down[e])
        start = stop
    return outputs.view(num_tokens, k, -1)


def mixture_output(
    experts, x: torch.Tensor, index: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Routed MoE output: the weighted sum of the selected experts for each token."""
    y = selected_expert_outputs(experts, x, index)
    return (y * weights.to(y.dtype).unsqueeze(-1)).sum(dim=1)
