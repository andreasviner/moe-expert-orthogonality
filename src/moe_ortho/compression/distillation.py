"""Layer-wise KL distillation of fused whitened direct SVD experts (Table 4)."""

from __future__ import annotations

import gc
import math
import time
import types
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_ortho.common import (
    CACHE_DIR,
    GRANITE_ID,
    cleanup_gpu,
    extract_expert_weights,
    load_model,
    load_tokenizer,
)
from moe_ortho.compression.registry import register_method
from moe_ortho.data import calibration_chunks, load_wikitext_split, pack_token_chunks
from moe_ortho.layers import FusedLowRankExperts
from moe_ortho.linalg import (
    batched_whitened_svd_per_expert,
    compute_batched_cholesky_whitener,
    compute_cholesky_whitener,
    compute_rank_for_keep_ratio,
    winsorize,
)

DISTILL_CACHE_PATH = CACHE_DIR / "granite_distillation.pt"


@torch.no_grad()
def _collect_topk_logprobs(
    model,
    input_ids: torch.Tensor,
    top_k: int = 64,
    batch_size: int = 4,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    idx_list: list[torch.Tensor] = []
    lp_list: list[torch.Tensor] = []
    for start in range(0, input_ids.shape[0], batch_size):
        batch = input_ids[start : start + batch_size].to(device)
        logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        vals, idx = torch.topk(log_probs, k=top_k, dim=-1)
        idx_list.append(idx.to(torch.int32).cpu())
        lp_list.append(vals.to(torch.float16).cpu())
    return torch.cat(idx_list, dim=0).contiguous(), torch.cat(lp_list, dim=0).contiguous()


def load_distill_cache(
    num_train_chunks: int = 256,
    num_val_chunks: int = 16,
    seq_len: int = 256,
    top_k: int = 64,
    device: str = "cuda",
) -> dict[str, Any]:
    """Return the cached teacher log-probabilities, computing them on first use.

    Training text is the WikiText-2 training split and monitoring text is the validation split.
    The test split is never used here.
    """
    if DISTILL_CACHE_PATH.exists():
        return torch.load(DISTILL_CACHE_PATH, map_location="cpu", weights_only=False)

    tok = load_tokenizer(GRANITE_ID)
    teacher = load_model(GRANITE_ID, device=device)
    train_ids = calibration_chunks(tok, num_chunks=num_train_chunks, seq_len=seq_len)
    val_ids = pack_token_chunks(tok, load_wikitext_split("validation"), num_val_chunks, seq_len)
    train_idx, train_lp = _collect_topk_logprobs(teacher, train_ids, top_k=top_k, device=device)
    val_idx, val_lp = _collect_topk_logprobs(teacher, val_ids, top_k=top_k, device=device)
    del teacher
    cleanup_gpu()

    cache = {
        "top_k": top_k,
        "train_input_ids": train_ids,
        "train_topk_indices": train_idx,
        "train_topk_logprobs": train_lp,
        "val_input_ids": val_ids,
        "val_topk_indices": val_idx,
        "val_topk_logprobs": val_lp,
    }
    DISTILL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, DISTILL_CACHE_PATH)
    return cache


@dataclass
class PackedRouting:
    """Compact padded [E, M_max] routing tables for vectorized batched expert execution."""

    tok_idx: torch.Tensor  # [E, M_max] long, padded with dummy row N
    weights: torch.Tensor  # [E, M_max] float/bf16, padded with 0.0
    num_tokens: int
    num_experts: int
    max_m: int


@torch.no_grad()
def build_packed_routing(
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    num_experts: int,
) -> PackedRouting:
    """Pack sparse [N, K] routing assignments into dense [E, M_max] tables with one GPU sync."""
    n_tok, top_k = top_k_index.shape
    device = top_k_index.device
    if n_tok == 0:
        return PackedRouting(
            tok_idx=torch.empty((num_experts, 0), dtype=torch.long, device=device),
            weights=torch.empty((num_experts, 0), dtype=top_k_weights.dtype, device=device),
            num_tokens=0,
            num_experts=num_experts,
            max_m=0,
        )

    flat_e = top_k_index.reshape(-1).long()
    flat_t = (
        torch.arange(n_tok, device=device, dtype=torch.long)
        .unsqueeze(1)
        .expand(n_tok, top_k)
        .reshape(-1)
    )
    flat_w = top_k_weights.reshape(-1)

    valid = (flat_e >= 0) & (flat_e < num_experts)
    if not bool(valid.all()):
        flat_e = flat_e[valid]
        flat_t = flat_t[valid]
        flat_w = flat_w[valid]

    if flat_e.numel() == 0:
        return PackedRouting(
            tok_idx=torch.empty((num_experts, 0), dtype=torch.long, device=device),
            weights=torch.empty((num_experts, 0), dtype=top_k_weights.dtype, device=device),
            num_tokens=n_tok,
            num_experts=num_experts,
            max_m=0,
        )

    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_t = flat_t[order]
    sorted_w = flat_w[order]

    counts = torch.bincount(sorted_e, minlength=num_experts)
    max_m = int(counts.max().item())
    offsets = torch.cumsum(counts, dim=0) - counts
    pos = torch.arange(sorted_e.numel(), device=device, dtype=torch.long)
    slot = pos - offsets[sorted_e]

    tok_idx = torch.full((num_experts, max_m), n_tok, dtype=torch.long, device=device)
    weights = torch.zeros((num_experts, max_m), dtype=flat_w.dtype, device=device)
    tok_idx[sorted_e, slot] = sorted_t
    weights[sorted_e, slot] = sorted_w

    return PackedRouting(
        tok_idx=tok_idx,
        weights=weights,
        num_tokens=n_tok,
        num_experts=num_experts,
        max_m=max_m,
    )


@torch.no_grad()
def stochastic_round_bf16(x: torch.Tensor) -> torch.Tensor:
    """Exact unbiased IEEE-754 stochastic rounding from float32 to bfloat16."""
    x_f32 = x.float().contiguous()
    bits = x_f32.view(torch.int32)
    rand_u16 = torch.randint(0, 1 << 16, size=bits.shape, device=bits.device, dtype=torch.int32)
    rounded_bits = (bits + rand_u16) & (-65536)
    out = rounded_bits.view(torch.float32).to(torch.bfloat16)
    safe_mask = torch.isfinite(x_f32) & (x_f32.abs() < 1e30)
    if not bool(safe_mask.all()):
        out = torch.where(safe_mask, out, x_f32.to(torch.bfloat16))
    return out


def _cosine_lr(
    step: int, total_steps: int, base_lr: float, warmup_steps: int = 10, min_ratio: float = 0.05
) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _topk_kl_from_logits(
    logits_f32: torch.Tensor,  # [M, V]
    t_idx: torch.Tensor,  # [M, K] long
    t_lp: torch.Tensor,  # [M, K] float32
    t_tail: torch.Tensor,  # [M] float32
    targets: torch.Tensor | None = None,  # [M] long
    ce_weight: float = 0.0,
) -> torch.Tensor:
    """Compute exact per-token top-K + tail KL(P_teacher || P_student) (+ optional CE)."""
    s_lp = F.log_softmax(logits_f32, dim=-1)
    s_lp_topk = torch.gather(s_lp, dim=-1, index=t_idx)
    t_p = torch.exp(t_lp)
    # Renormalize tail slightly so sum(t_p) + t_tail == 1 cleanly
    t_tail_eff = (1.0 - t_p.sum(dim=-1)).clamp(min=1e-6)

    s_p_topk_sum = torch.exp(s_lp_topk).sum(dim=-1).clamp(max=1.0 - 1e-5)
    s_tail_lp = torch.log((1.0 - s_p_topk_sum).clamp(min=1e-6))

    kl_topk = (t_p * (t_lp - s_lp_topk)).sum(dim=-1)
    kl_tail = t_tail_eff * (torch.log(t_tail_eff) - s_tail_lp)
    loss = kl_topk + kl_tail

    if ce_weight > 0.0 and targets is not None:
        ce = F.nll_loss(s_lp, targets, reduction="none")
        loss = (1.0 - ce_weight) * loss + ce_weight * ce
    return loss


def _forward_and_backward_chunked_kl(
    model: nn.Module,
    batch_ids: torch.Tensor,
    t_idx_batch: torch.Tensor,
    t_lp_batch: torch.Tensor,
    t_tail_batch: torch.Tensor,
    scale_factor: float = 1.0,
    ce_weight: float = 0.0,
    logit_chunk_tokens: int = 128,
) -> float:
    """Run forward + exact chunked-logit KL backward so large vocab logits never bloat VRAM."""
    outputs = model.model(input_ids=batch_ids, use_cache=False)
    h = outputs.last_hidden_state[:, :-1, :]  # [B, S-1, D]
    bsz, seq_m1, d_model = h.shape
    total_tok = bsz * seq_m1
    logits_scaling = float(getattr(model.config, "logits_scaling", 1.0))

    h_flat = h.detach().reshape(total_tok, d_model)
    grad_h_flat = torch.zeros_like(h_flat)

    t_idx_flat = t_idx_batch.reshape(total_tok, -1).to(device=h.device, dtype=torch.long)
    t_lp_flat = t_lp_batch.reshape(total_tok, -1).to(device=h.device, dtype=torch.float32)
    t_tail_flat = t_tail_batch.reshape(total_tok).to(device=h.device, dtype=torch.float32)
    targets_flat = batch_ids[:, 1:].reshape(total_tok) if ce_weight > 0.0 else None

    loss_sum = 0.0
    for start in range(0, total_tok, logit_chunk_tokens):
        end = min(start + logit_chunk_tokens, total_tok)
        h_c = h_flat[start:end].detach().requires_grad_(True)
        logits_c = (model.lm_head(h_c) / logits_scaling).float()
        tgt_c = targets_flat[start:end] if targets_flat is not None else None
        per_tok = _topk_kl_from_logits(
            logits_c,
            t_idx_flat[start:end],
            t_lp_flat[start:end],
            t_tail_flat[start:end],
            targets=tgt_c,
            ce_weight=ce_weight,
        )
        loss_sum += float(per_tok.detach().sum().item())
        chunk_loss = per_tok.sum() * (scale_factor / max(total_tok, 1))
        chunk_loss.backward()
        grad_h_flat[start:end] = h_c.grad

    h.backward(grad_h_flat.view_as(h))
    return loss_sum / max(total_tok, 1)


@torch.no_grad()
def compute_winsorized_hidden_covs(
    w_gate: torch.Tensor,  # [E, d_ff, d_model]
    w_up: torch.Tensor,  # [E, d_ff, d_model]
    layer_cal: dict[str, Any],
    shrink_n: float = 64.0,
    clip_mult: float = 5.0,
    device: str = "cuda",
) -> torch.Tensor:
    """Compute Winsorized shrinkage-blended per-expert hidden covariances [E, d_ff, d_ff].

    Applies 5x median token-norm Winsorization to both calibration inputs and
    post-SwiGLU hidden states H_e = SiLU(X W_g^T) * (X W_u^T) so Layers 5 & 23
    massive-activation spikes cannot hijack the W_down Cholesky whitener.
    """
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    e_count, d_ff, _ = w_gate.shape

    x_raw = layer_cal["sample_inputs"].to(device=dev, dtype=torch.float32)
    x_all = winsorize(x_raw, mult=clip_mult)
    n_all = max(int(x_all.shape[0]), 1)
    idx = layer_cal["sample_topk_index"].to(device=dev, dtype=torch.long)
    tw = layer_cal["sample_topk_weights"].to(device=dev, dtype=torch.float32)

    wg_dev = w_gate.to(device=dev, dtype=torch.float32)
    wu_dev = w_up.to(device=dev, dtype=torch.float32)

    covs: list[torch.Tensor] = []
    for e in range(e_count):
        h_all = F.silu(x_all @ wg_dev[e].T) * (x_all @ wu_dev[e].T)
        h_all = winsorize(h_all, mult=clip_mult)
        cov_all = (h_all.T @ h_all) / float(n_all)

        hit_tok, hit_k = torch.where(idx == e)
        n_e = int(hit_tok.numel())
        if n_e >= 4:
            h_r = h_all[hit_tok]
            w_e = tw[hit_tok, hit_k]
            denom = w_e.pow(2).sum().clamp(min=1e-12)
            hw = h_r * w_e.unsqueeze(-1)
            cov_r = (hw.T @ hw) / denom
            gamma = float(shrink_n) / (float(n_e) + float(shrink_n))
            cov_e = (1.0 - gamma) * cov_r + gamma * cov_all
        else:
            cov_e = cov_all
        covs.append(0.5 * (cov_e + cov_e.T))

    return torch.stack(covs, dim=0)


def batched_fused_forward(
    lowrank: FusedLowRankExperts,
    x: torch.Tensor,
    routing: PackedRouting,
) -> torch.Tensor:
    """Batched (bmm) forward of a FusedLowRankExperts module with uniform ranks."""
    n_tok, d_model = x.shape
    if n_tok == 0 or routing.max_m == 0:
        return torch.zeros_like(x)
    if not lowrank.uniform_ranks:
        raise ValueError("batched_fused_forward requires uniform_ranks=True")

    param_dtype = lowrank.gu_A.dtype
    x_in = x.to(param_dtype)
    zero_x = torch.zeros((1, d_model), device=x.device, dtype=param_dtype)
    x_pad = torch.cat([x_in, zero_x], dim=0)
    x_packed = x_pad[routing.tok_idx]  # [E, M_max, d_model]

    has_gu = lowrank.gu_A.shape[1] > 0
    has_d = lowrank.down_A.shape[1] > 0

    if lowrank.use_base:
        if lowrank.num_clusters == 1:
            base_gu_all = F.linear(x_in, lowrank.base_gate_up[0])
            zero_gu = torch.zeros(
                (1, 2 * lowrank.intermediate_size), device=x.device, dtype=param_dtype
            )
            gu = torch.cat([base_gu_all, zero_gu], dim=0)[routing.tok_idx]
        else:
            cids = lowrank.cluster_ids
            gu = torch.bmm(x_packed, lowrank.base_gate_up[cids].transpose(1, 2))
        if has_gu:
            gu = gu + torch.bmm(
                torch.bmm(x_packed, lowrank.gu_A.transpose(1, 2)), lowrank.gu_B.transpose(1, 2)
            )
    else:
        if has_gu:
            gu = torch.bmm(
                torch.bmm(x_packed, lowrank.gu_A.transpose(1, 2)), lowrank.gu_B.transpose(1, 2)
            )
        else:
            gu = torch.zeros(
                (routing.num_experts, routing.max_m, 2 * lowrank.intermediate_size),
                device=x.device,
                dtype=param_dtype,
            )

    gate, up = gu.chunk(2, dim=-1)
    h = lowrank.act_fn(gate) * up

    if lowrank.use_base:
        if lowrank.num_clusters == 1:
            out_e = F.linear(h, lowrank.base_down[0])
        else:
            cids = lowrank.cluster_ids
            out_e = torch.bmm(h, lowrank.base_down[cids].transpose(1, 2))
        if has_d:
            out_e = out_e + torch.bmm(
                torch.bmm(h, lowrank.down_A.transpose(1, 2)), lowrank.down_B.transpose(1, 2)
            )
    else:
        if has_d:
            out_e = torch.bmm(
                torch.bmm(h, lowrank.down_A.transpose(1, 2)), lowrank.down_B.transpose(1, 2)
            )
        else:
            out_e = torch.zeros(
                (routing.num_experts, routing.max_m, d_model), device=x.device, dtype=param_dtype
            )

    out_weighted = out_e * routing.weights.to(param_dtype).unsqueeze(-1)
    y_full = torch.zeros((n_tok + 1, d_model), device=x.device, dtype=x.dtype)
    y_full.index_add_(0, routing.tok_idx.reshape(-1), out_weighted.reshape(-1, d_model).to(x.dtype))
    return y_full[:n_tok]


class _BatchedFusedForward:
    """Temporarily replace the forward of uniform-rank FusedLowRankExperts with the batched forward."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._patched: list[FusedLowRankExperts] = []

    def __enter__(self) -> _BatchedFusedForward:
        for layer in self.model.model.layers:
            exp = layer.block_sparse_moe.experts
            if isinstance(exp, FusedLowRankExperts) and exp.uniform_ranks:

                def _fast_fwd(
                    self_m: FusedLowRankExperts, hidden_states, top_k_index, top_k_weights
                ):
                    routing = build_packed_routing(top_k_index, top_k_weights, self_m.num_experts)
                    return batched_fused_forward(self_m, hidden_states, routing)

                exp.forward = types.MethodType(_fast_fwd, exp)  # type: ignore[method-assign]
                self._patched.append(exp)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for exp in self._patched:
            if "forward" in exp.__dict__:
                del exp.__dict__["forward"]
        self._patched.clear()


class SafeFactoredAdafactor:
    """Factored Adafactor with per-group lr_mult & eps2_floor + IEEE-754 stochastic bf16 rounding.

    Fixes two subtle zero-init LoRA failure modes when optimizing bf16 adapters:
      1. Zero-initialized B/D matrices have rms(p) == 0 at step 0; a per-group
         `eps2_floor` (e.g. 0.025) prevents 100+ steps of tiny 1e-3 floor updates.
      2. When a partner matrix (A/C) has identically zero gradient on step 0 because
         B/D == 0, we skip updating its second-moment buffer so v_r/v_c are not
         polluted with eps1 before step 1's first real gradient arrives.
    """

    def __init__(
        self,
        param_groups: Sequence[dict[str, Any]],
        lr: float = 5e-3,
        weight_decay: float = 0.0,
        eps1: float = 1e-30,
        clip_threshold: float = 1.0,
        decay_rate: float = -0.8,
        relative_step_scale: bool = True,
        use_stochastic_rounding: bool = True,
    ) -> None:
        self.param_groups: list[dict[str, Any]] = []
        self.params: list[nn.Parameter] = []
        for g in param_groups:
            ps = [p for p in g["params"] if p.requires_grad]
            if not ps:
                continue
            self.param_groups.append(
                {
                    "params": ps,
                    "lr_mult": float(g.get("lr_mult", 1.0)),
                    "eps2_floor": float(g.get("eps2_floor", 1e-3)),
                }
            )
            self.params.extend(ps)

        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.eps1 = float(eps1)
        self.clip_threshold = float(clip_threshold)
        self.decay_rate = float(decay_rate)
        self.relative_step_scale = bool(relative_step_scale)
        self.use_stochastic_rounding = bool(use_stochastic_rounding)
        self.state: dict[int, dict[str, Any]] = {}

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, lr: float | None = None) -> float:
        base_lr = self.lr if lr is None else float(lr)
        rms_acc = 0.0
        n_updated = 0
        p_idx = 0

        for group in self.param_groups:
            g_lr = base_lr * group["lr_mult"]
            eps2 = group["eps2_floor"]
            for p in group["params"]:
                idx = p_idx
                p_idx += 1
                if p.grad is None:
                    continue
                g = p.grad.float()
                if not bool(torch.isfinite(g).all()):
                    continue
                # Skip exact-zero gradients (e.g. step 0 on A/C when B/D == 0)
                if float(g.abs().max().item()) == 0.0:
                    continue

                st = self.state.get(idx)
                step_p = 1 if st is None else int(st["step"]) + 1
                beta2 = min(0.99, max(0.5, 1.0 - float(step_p) ** self.decay_rate))
                one_minus_b2 = 1.0 - beta2

                if p.ndim >= 2:
                    g_sq = g.pow(2).add_(self.eps1)
                    row_mean = g_sq.mean(dim=-1)
                    col_mean = g_sq.mean(dim=-2)
                    if st is None:
                        st = {"step": step_p, "v_r": row_mean.clone(), "v_c": col_mean.clone()}
                        self.state[idx] = st
                    else:
                        st["step"] = step_p
                        st["v_r"].mul_(beta2).add_(row_mean, alpha=one_minus_b2)
                        st["v_c"].mul_(beta2).add_(col_mean, alpha=one_minus_b2)

                    r_factor = st["v_r"] / st["v_r"].mean(dim=-1, keepdim=True).clamp(min=self.eps1)
                    r_factor = r_factor.clamp(min=self.eps1).rsqrt_()
                    c_factor = st["v_c"].clamp(min=self.eps1).rsqrt()
                    u = g * r_factor.unsqueeze(-1) * c_factor.unsqueeze(-2)
                else:
                    g_sq = g.pow(2).add_(self.eps1)
                    if st is None:
                        st = {"step": step_p, "v": g_sq.clone()}
                        self.state[idx] = st
                    else:
                        st["step"] = step_p
                        st["v"].mul_(beta2).add_(g_sq, alpha=one_minus_b2)
                    u = g * st["v"].clamp(min=self.eps1).rsqrt()

                rms_u = float(u.pow(2).mean().sqrt().item())
                denom = max(1.0, rms_u / self.clip_threshold)
                if denom > 1.0:
                    u.div_(denom)
                rms_acc += min(rms_u, self.clip_threshold)
                n_updated += 1

                if p.dtype == torch.bfloat16:
                    p_f32 = p.float()
                    p_rms = float(p_f32.pow(2).mean().sqrt().item())
                    step_lr = g_lr * max(eps2, p_rms) if self.relative_step_scale else g_lr
                    if self.weight_decay > 0.0:
                        p_f32.mul_(1.0 - step_lr * self.weight_decay)
                    p_f32.add_(u, alpha=-step_lr)
                    if self.use_stochastic_rounding:
                        p.copy_(stochastic_round_bf16(p_f32))
                    else:
                        p.copy_(p_f32.to(torch.bfloat16))
                else:
                    p_rms = float(p.float().pow(2).mean().sqrt().item())
                    step_lr = g_lr * max(eps2, p_rms) if self.relative_step_scale else g_lr
                    if self.weight_decay > 0.0:
                        p.mul_(1.0 - step_lr * self.weight_decay)
                    p.add_(u.to(p.dtype), alpha=-step_lr)

        return rms_acc / max(n_updated, 1)

    def state_bytes(self) -> int:
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
        return total


@torch.no_grad()
def _compute_tail_from_topk_logprobs(topk_lp: torch.Tensor) -> torch.Tensor:
    probs_sum = torch.exp(topk_lp.float()).sum(dim=-1).clamp(max=1.0 - 1e-5)
    return (1.0 - probs_sum).clamp(min=1e-6)


@torch.no_grad()
def _eval_distill_val_kl(
    model: nn.Module,
    val_ids: torch.Tensor,
    val_topk_idx: torch.Tensor,
    val_topk_lp: torch.Tensor,
    batch_size: int = 2,
    device: str = "cuda",
) -> float:
    """Evaluate exact top-K + tail KL on the strictly-disjoint WikiText-2 validation cache."""
    was_training = model.training
    model.eval()
    logits_scaling = float(getattr(model.config, "logits_scaling", 1.0))

    kl_sum = 0.0
    total_tok = 0
    for start in range(0, val_ids.shape[0], batch_size):
        end = min(start + batch_size, val_ids.shape[0])
        b_ids = val_ids[start:end].to(device)
        h = model.model(input_ids=b_ids, use_cache=False).last_hidden_state[:, :-1, :]
        h_flat = h.reshape(-1, h.shape[-1])
        t_idx = (
            val_topk_idx[start:end]
            .reshape(-1, val_topk_idx.shape[-1])
            .to(device=device, dtype=torch.long)
        )
        t_lp = (
            val_topk_lp[start:end]
            .reshape(-1, val_topk_lp.shape[-1])
            .to(device=device, dtype=torch.float32)
        )
        t_tail = _compute_tail_from_topk_logprobs(t_lp)

        for c_start in range(0, h_flat.shape[0], 128):
            c_end = min(c_start + 128, h_flat.shape[0])
            logits_c = (model.lm_head(h_flat[c_start:c_end]) / logits_scaling).float()
            kl_c = _topk_kl_from_logits(
                logits_c, t_idx[c_start:c_end], t_lp[c_start:c_end], t_tail[c_start:c_end]
            ).clamp(min=0.0)
            kl_sum += float(kl_c.sum().item())
            total_tok += int(kl_c.numel())

    if was_training:
        model.train()
    return kl_sum / max(total_tok, 1)


@torch.no_grad()
def _snapshot_expert_params_cpu(model: nn.Module) -> list[dict[str, torch.Tensor]]:
    """Save a lightweight CPU copy of trainable expert tensors (0 MB GPU VRAM)."""
    snaps: list[dict[str, torch.Tensor]] = []
    for layer in model.model.layers:
        exp = layer.block_sparse_moe.experts
        snaps.append(
            {n: p.detach().cpu().clone() for n, p in exp.named_parameters() if p.requires_grad}
        )
    return snaps


@torch.no_grad()
def _restore_expert_params_cpu(model: nn.Module, snaps: list[dict[str, torch.Tensor]]) -> None:
    for layer, snap in zip(model.model.layers, snaps):
        exp = layer.block_sparse_moe.experts
        for n, p in exp.named_parameters():
            if n in snap:
                p.copy_(snap[n].to(device=p.device, dtype=p.dtype))


@torch.no_grad()
def _collect_param_rms_summary(model: nn.Module) -> dict[str, float]:
    """Compute average RMS per named expert parameter across layers for diagnostics."""
    acc: dict[str, list[float]] = {}
    for layer in model.model.layers:
        exp = layer.block_sparse_moe.experts
        for n, p in exp.named_parameters():
            rms = float(p.detach().float().pow(2).mean().sqrt().item())
            acc.setdefault(n, []).append(rms)
    return {k: round(sum(v) / max(len(v), 1), 5) for k, v in sorted(acc.items())}


def run_distill_kl_loop(
    model: nn.Module,
    param_groups: list[dict[str, Any]],
    distill_cache: dict[str, Any],
    device: str = "cuda",
    steps: int = 256,
    lr: float = 5e-3,
    micro_batch: int = 2,
    grad_accum: int = 1,
    eval_every: int = 32,
    seed: int = 42,
    log_prefix: str = "distill_kd",
) -> dict[str, Any]:
    """Run VRAM-safe end-to-end Teacher-KL distillation strictly on distill_train_cache."""
    work_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    train_ids = distill_cache["train_input_ids"]
    train_idx = distill_cache["train_topk_indices"]
    train_lp = distill_cache["train_topk_logprobs"]
    val_ids = distill_cache["val_input_ids"]
    val_idx = distill_cache["val_topk_indices"]
    val_lp = distill_cache["val_topk_logprobs"]

    n_train_chunks = int(train_ids.shape[0])
    n_val_chunks = int(val_ids.shape[0])

    cleanup_gpu()
    if work_device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    t_e2e = time.perf_counter()
    model.to(work_device)

    trainable_params: list[nn.Parameter] = []
    for g in param_groups:
        for p in g["params"]:
            if p.requires_grad:
                trainable_params.append(p)
    trainable_count = sum(p.numel() for p in trainable_params)

    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    prev_cfg_attn_drop = getattr(model.config, "attention_dropout", None)
    if prev_cfg_attn_drop is not None:
        model.config.attention_dropout = 0.0

    # Disable all dropout (including Granite's 0.1 attention_dropout) while keeping
    # model.train() active so non-reentrant gradient checkpointing stays enabled.
    saved_attn_dropouts: list[tuple[nn.Module, float]] = []
    saved_nn_dropouts: list[tuple[nn.Dropout, float]] = []
    for mod in model.modules():
        if hasattr(mod, "attention_dropout") and isinstance(mod.attention_dropout, (int, float)):
            saved_attn_dropouts.append((mod, float(mod.attention_dropout)))
            mod.attention_dropout = 0.0
        if isinstance(mod, nn.Dropout):
            saved_nn_dropouts.append((mod, float(mod.p)))
            mod.p = 0.0

    used_gc = False
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            used_gc = True
        except TypeError:
            model.gradient_checkpointing_enable()
            used_gc = True

    opt = SafeFactoredAdafactor(
        param_groups,
        lr=lr,
        weight_decay=0.0,
        relative_step_scale=True,
        use_stochastic_rounding=True,
    )

    train_kl_curve: list[tuple[int, float]] = []
    val_kl_curve: list[tuple[int, float]] = []
    init_val_kl = 0.0
    final_val_kl = 0.0
    best_val_kl = float("inf")
    best_step = 0
    best_snap: list[dict[str, torch.Tensor]] | None = None
    peak_vram_mb = 0.0
    opt_state_mb = 0.0
    param_rms_init: dict[str, float] = {}
    param_rms_final: dict[str, float] = {}

    try:
        with _BatchedFusedForward(model):
            param_rms_init = _collect_param_rms_summary(model)
            val_bs = max(1, min(2, n_val_chunks))
            init_val_kl = _eval_distill_val_kl(
                model, val_ids, val_idx, val_lp, batch_size=val_bs, device=work_device
            )
            best_val_kl = init_val_kl
            best_step = 0
            val_kl_curve.append((0, round(init_val_kl, 5)))
            best_snap = _snapshot_expert_params_cpu(model)

            print(
                f"[{log_prefix}] Start 65K-tok KD ({trainable_count / 1e6:.1f}M params, "
                f"{n_train_chunks} train / {n_val_chunks} val chunks, {steps} steps, lr={lr}): "
                f"init val_kl={init_val_kl:.4f}",
                flush=True,
            )

            model.train()
            warmup_steps = min(12, max(1, steps // 10))
            mb = max(1, min(int(micro_batch), n_train_chunks))
            ga = max(1, int(grad_accum))
            eval_interval = max(1, int(eval_every))

            g_cpu = torch.Generator(device="cpu").manual_seed(int(seed))
            chunk_cursor = 0
            perm = torch.randperm(n_train_chunks, generator=g_cpu)
            recent_train_losses: list[float] = []

            for step in range(steps):
                cur_lr = _cosine_lr(step, steps, lr, warmup_steps=warmup_steps, min_ratio=0.05)
                opt.zero_grad()
                step_loss = 0.0

                for _ in range(ga):
                    if chunk_cursor + mb > n_train_chunks:
                        perm = torch.randperm(n_train_chunks, generator=g_cpu)
                        chunk_cursor = 0
                    idx_sel = perm[chunk_cursor : chunk_cursor + mb]
                    chunk_cursor += mb

                    b_ids = train_ids[idx_sel].to(work_device)
                    t_idx_b = train_idx[idx_sel]
                    t_lp_b = train_lp[idx_sel]
                    t_tail_b = _compute_tail_from_topk_logprobs(t_lp_b)

                    kl_val = _forward_and_backward_chunked_kl(
                        model=model,
                        batch_ids=b_ids,
                        t_idx_batch=t_idx_b,
                        t_lp_batch=t_lp_b,
                        t_tail_batch=t_tail_b,
                        scale_factor=1.0 / ga,
                        ce_weight=0.0,
                        logit_chunk_tokens=128,
                    )
                    step_loss += kl_val / ga

                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                opt.step(lr=cur_lr)
                recent_train_losses.append(step_loss)

                if ((step + 1) % eval_interval == 0) or (step + 1 == steps):
                    avg_tr = sum(recent_train_losses) / max(len(recent_train_losses), 1)
                    recent_train_losses.clear()
                    train_kl_curve.append((step + 1, round(avg_tr, 5)))

                    vkl = _eval_distill_val_kl(
                        model, val_ids, val_idx, val_lp, batch_size=val_bs, device=work_device
                    )
                    val_kl_curve.append((step + 1, round(vkl, 5)))
                    if math.isfinite(vkl) and vkl < best_val_kl:
                        best_val_kl = vkl
                        best_step = step + 1
                        best_snap = _snapshot_expert_params_cpu(model)

                    cur_peak = (
                        round(torch.cuda.max_memory_allocated() / 1e6, 1)
                        if work_device.startswith("cuda")
                        else 0.0
                    )
                    print(
                        f"[{log_prefix}] Step {step + 1:3d}/{steps}: "
                        f"train_kl={avg_tr:.4f}, val_kl={vkl:.4f} (best={best_val_kl:.4f}@{best_step}), "
                        f"lr={cur_lr:.2e}, peak_vram={cur_peak:.0f}MB, t={time.perf_counter() - t_e2e:.1f}s",
                        flush=True,
                    )
                    model.train()

            if best_snap is not None and best_step != steps:
                _restore_expert_params_cpu(model, best_snap)
                final_val_kl = best_val_kl
                print(
                    f"[{log_prefix}] Restored best-val snapshot from step {best_step} (val_kl={best_val_kl:.4f}).",
                    flush=True,
                )
            else:
                final_val_kl = val_kl_curve[-1][1]
            param_rms_final = _collect_param_rms_summary(model)
    finally:
        if used_gc and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = prev_use_cache
        if prev_cfg_attn_drop is not None:
            model.config.attention_dropout = prev_cfg_attn_drop
        for mod, orig_d in saved_attn_dropouts:
            mod.attention_dropout = orig_d
        for mod, orig_p in saved_nn_dropouts:
            mod.p = orig_p
        opt.zero_grad()
        opt_state_mb = round(opt.state_bytes() / 1e6, 2)
        del opt
        if best_snap is not None:
            del best_snap
        for p in model.parameters():
            p.grad = None
            p.requires_grad_(False)
        model.eval()
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / 1e6, 2)
            if work_device.startswith("cuda")
            else 0.0
        )
        model.to("cpu")
        gc.collect()
        cleanup_gpu()

    e2e_sec = round(time.perf_counter() - t_e2e, 2)
    return {
        "trainable_params": trainable_count,
        "steps": steps,
        "lr": lr,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "ce_weight": 0.0,
        "opt_state_mb": opt_state_mb,
        "init_val_kl": round(init_val_kl, 5),
        "final_val_kl": round(final_val_kl, 5),
        "best_val_kl": round(best_val_kl, 5),
        "best_step": best_step,
        "train_kl_curve": train_kl_curve,
        "val_kl_curve": val_kl_curve,
        "param_rms_init": param_rms_init,
        "param_rms_final": param_rms_final,
        "e2e_sec": e2e_sec,
        "peak_e2e_vram_mb": peak_vram_mb,
    }


@register_method("distilled_direct_svd")
def compress_distilled(
    model: nn.Module,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    device: str = "cuda",
    damping: float = 1e-2,
    shrink_n: float = 64.0,
    clip_mult: float = 5.0,
    steps: int = 256,
    lr: float = 5e-3,
    micro_batch: int = 2,
    grad_accum: int = 1,
    eval_every: int = 32,
    **kwargs,
) -> dict[str, Any]:
    """Initialize Winsorized fused whitened direct SVD and distill on 65K-token train cache."""
    t0 = time.perf_counter()
    work_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    num_experts = model.config.num_local_experts
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    dtype = next(model.parameters()).dtype
    d_damp = float(damping)

    rank = int(
        kwargs.get(
            "rank",
            compute_rank_for_keep_ratio(
                target_keep_ratio,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_clusters=0,
                use_base=False,
                fused_gate_up=True,
            ),
        )
    )

    t_init = time.perf_counter()
    for i, layer in enumerate(model.model.layers):
        layer_cal = calibration["layers"][i]
        w_gate, w_up, w_down = extract_expert_weights(layer.block_sparse_moe.experts)
        w_gu_f = torch.cat([w_gate.float(), w_up.float()], dim=1)  # [E, 2*d_ff, d_model]
        w_down_f = w_down.float()

        # 1. Input covariance whitener for fused gate_up
        cov_in = layer_cal["input_cov"].to(device=work_device, dtype=torch.float32)
        L_in, L_in_inv = compute_cholesky_whitener(cov_in, damping_ratio=float(damping))
        guA, guB = batched_whitened_svd_per_expert(
            w_gu_f,
            L=L_in,
            L_inv=L_in_inv,
            ranks=rank,
            svd_device=work_device,
            balance_factors=True,
        )
        w_gu_hat = torch.stack(
            [b.to(dtype=dtype).float() @ a.to(dtype=dtype).float() for a, b in zip(guA, guB)],
            dim=0,
        )
        wg_for_h = w_gu_hat[:, :intermediate_size, :]
        wu_for_h = w_gu_hat[:, intermediate_size:, :]

        cov_h = compute_winsorized_hidden_covs(
            wg_for_h,
            wu_for_h,
            layer_cal=layer_cal,
            shrink_n=shrink_n,
            clip_mult=clip_mult,
            device=work_device,
        )
        L_h, L_h_inv, _ = compute_batched_cholesky_whitener(cov_h, damping_ratio=d_damp)
        dA, dB = batched_whitened_svd_per_expert(
            w_down_f,
            L=L_h,
            L_inv=L_h_inv,
            ranks=rank,
            svd_device=work_device,
            balance_factors=True,
        )

        layer.block_sparse_moe.experts = FusedLowRankExperts(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            base_gate_up=None,
            base_down=None,
            cluster_ids=None,
            gu_A=guA,
            gu_B=guB,
            down_A=dA,
            down_B=dB,
            dtype=dtype,
        )

    cleanup_gpu()
    init_sec = round(time.perf_counter() - t_init, 2)

    # Freeze all non-expert weights strictly
    for p in model.parameters():
        p.requires_grad_(False)

    expert_params: list[nn.Parameter] = []
    for layer in model.model.layers:
        exp = layer.block_sparse_moe.experts
        for p in exp.parameters():
            p.requires_grad_(True)
            expert_params.append(p)

    param_groups = [{"params": expert_params, "lr_mult": 1.0, "eps2_floor": 1e-3}]

    cache = load_distill_cache()
    kd_meta = run_distill_kl_loop(
        model=model,
        param_groups=param_groups,
        distill_cache=cache,
        device=work_device,
        steps=steps,
        lr=lr,
        micro_batch=micro_batch,
        grad_accum=grad_accum,
        eval_every=eval_every,
        log_prefix=f"deep_kd_fused_r{rank}",
    )

    total_sec = round(time.perf_counter() - t0, 2)
    return {
        "rank": rank,
        "init_arch": "whitened_direct_fused_winsor",
        "damping": float(damping),
        "down_damping": d_damp,
        "clip_mult": float(clip_mult),
        "use_compressed_h": True,
        "init_sec": init_sec,
        "total_comp_sec": total_sec,
        **kd_meta,
        "notes": (
            f"DeepKD bf16 fused r={rank} ({steps}st, 65K tok): "
            f"valKL {kd_meta['init_val_kl']:.3f}->{kd_meta['final_val_kl']:.3f}, "
            f"peak {kd_meta['peak_e2e_vram_mb']:.0f}MB"
        ),
    }
