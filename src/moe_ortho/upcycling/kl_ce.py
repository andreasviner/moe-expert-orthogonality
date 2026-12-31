"""Short KL+CE upcycling runs that push the experts of SmolLM2-8x135M apart, and the evaluation of
each checkpoint (Table 5, Figure 3)."""

from __future__ import annotations

import gc
import json
import math
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.mixtral.modeling_mixtral import create_causal_mask

from moe_ortho.common import CACHE_DIR, SMOLLM2_8X135M_ID, cleanup_gpu
from moe_ortho.compression.distillation import stochastic_round_bf16
from moe_ortho.compression.generic import compress_generic_gptq, compress_generic_svd
from moe_ortho.generic import (
    collect_generic_calibration,
    evaluate_perplexity_generic,
    extract_generic_expert_weights,
    get_moe_layers,
    measure_generic_model_memory,
)
from moe_ortho.linalg import winsorize
from moe_ortho.upcycling.common import (
    UPCYCLING_CACHE,
    RouterJoinedExperts,
    SpectralCoreAnchor,
    apply_random_swiglu_symmetry,
    checkpoint_geometry,
    load_upcycling_datasets,
)


class LayerwiseAdafactor:
    """Factored Adafactor with per-parameter `step_param` and immediate `grad=None` release.

    Mathematically identical to `SafeFactoredAdafactor`, while enabling fused in-backward
    layerwise stepping so at most 1-2 layers of expert gradients (~85 MB) reside in VRAM
    instead of all 30 layers (~1.27 GB), cutting training peak VRAM from ~3.3 GB to ~2.0 GB.
    """

    def __init__(
        self,
        param_groups: Sequence[dict[str, Any]],
        lr: float = 4.0e-4,
        weight_decay: float = 0.0,
        eps1: float = 1e-30,
        clip_threshold: float = 1.0,
        decay_rate: float = -0.8,
        relative_step_scale: bool = False,
        use_stochastic_rounding: bool = True,
    ) -> None:
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.eps1 = float(eps1)
        self.clip_threshold = float(clip_threshold)
        self.decay_rate = float(decay_rate)
        self.relative_step_scale = bool(relative_step_scale)
        self.use_stochastic_rounding = bool(use_stochastic_rounding)

        self.params: list[nn.Parameter] = []
        self._meta: dict[int, dict[str, Any]] = {}
        self.state: dict[int, dict[str, Any]] = {}

        for g in param_groups:
            lr_mult = float(g.get("lr_mult", 1.0))
            eps2 = float(g.get("eps2_floor", 1e-3))
            for p in g["params"]:
                if not p.requires_grad:
                    continue
                pid = id(p)
                self.params.append(p)
                self._meta[pid] = {"lr_mult": lr_mult, "eps2_floor": eps2}

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step_param(
        self, p: nn.Parameter, lr: float | None = None, clear_grad: bool = False
    ) -> float:
        pid = id(p)
        meta = self._meta.get(pid)
        if meta is None or p.grad is None:
            if clear_grad:
                p.grad = None
            return 0.0

        base_lr = self.lr if lr is None else float(lr)
        g_lr = base_lr * meta["lr_mult"]
        eps2 = meta["eps2_floor"]

        g = p.grad.float()
        if clear_grad:
            p.grad = None
        if not bool(torch.isfinite(g).all()) or float(g.abs().max().item()) == 0.0:
            return 0.0

        st = self.state.get(pid)
        step_p = 1 if st is None else int(st["step"]) + 1
        beta2 = min(0.99, max(0.5, 1.0 - float(step_p) ** self.decay_rate))
        one_minus_b2 = 1.0 - beta2

        if p.ndim >= 2:
            g_sq = g.pow(2).add_(self.eps1)
            row_mean = g_sq.mean(dim=-1)
            col_mean = g_sq.mean(dim=-2)
            if st is None:
                st = {"step": step_p, "v_r": row_mean.clone(), "v_c": col_mean.clone()}
                self.state[pid] = st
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
                self.state[pid] = st
            else:
                st["step"] = step_p
                st["v"].mul_(beta2).add_(g_sq, alpha=one_minus_b2)
            u = g * st["v"].clamp(min=self.eps1).rsqrt()

        rms_u = float(u.pow(2).mean().sqrt().item())
        denom = max(1.0, rms_u / self.clip_threshold)
        if denom > 1.0:
            u.div_(denom)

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

        return min(rms_u, self.clip_threshold)

    @torch.no_grad()
    def step_params(
        self, params: Sequence[nn.Parameter], lr: float | None = None, clear_grad: bool = False
    ) -> float:
        acc = 0.0
        n = 0
        for p in params:
            val = self.step_param(p, lr=lr, clear_grad=clear_grad)
            if val > 0.0:
                acc += val
                n += 1
        return acc / max(n, 1)

    @torch.no_grad()
    def step(self, lr: float | None = None, clear_grad: bool = False) -> float:
        return self.step_params(self.params, lr=lr, clear_grad=clear_grad)


def topk_teacher_kl_loss(
    student_logits: torch.Tensor,
    teacher_top_idx: torch.Tensor,
    teacher_top_probs: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute exact top-K Teacher-KL divergence `KL(p_T_topK || p_S)` (>= 0, exact 0 at match)."""
    log_p_s = F.log_softmax(student_logits.float(), dim=-1)
    s_top_lp = log_p_s.gather(dim=-1, index=teacher_top_idx.long())
    tp = teacher_top_probs.float().clamp(min=1e-12)
    kl_per_tok = (tp * (torch.log(tp) - s_top_lp)).sum(dim=-1)
    if reduction == "sum":
        return kl_per_tok.sum()
    return kl_per_tok.mean()


@torch.no_grad()
def teacher_topk_cache(
    base_state_dict_cpu: dict[str, torch.Tensor],
    domain_chunks: dict[str, torch.Tensor],
    topk: int = 64,
    batch_size: int = 8,
    device: str = "cuda",
    cache_path: Path | None = None,
) -> dict[str, dict[str, torch.Tensor]]:
    """Precompute dense-parent top-K next-token probability cache on strictly disjoint `train_domains`.

    Uses ONLY the training domain chunks (`wikitext_train`, `c4_web skip=600`, `mbpp_train`, `arc_train`)
    and NEVER touches `wt2_test`, `c4_ood`, `code_ood`, or `cal_ids`. Total CPU RAM footprint is ~31 MB
    (`320 x 255 x 64`), requiring ZERO teacher GPU VRAM during student training.
    """

    if cache_path is None:
        UPCYCLING_CACHE.mkdir(parents=True, exist_ok=True)
        cache_path = UPCYCLING_CACHE / f"dense_parent_top{topk}_kl.pt"

    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    print(
        f"Precomputing dense-parent top-{topk} KL cache on train_domains -> {cache_path}",
        flush=True,
    )
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        SMOLLM2_8X135M_ID, dtype=torch.bfloat16, use_kernels=False
    )
    model.load_state_dict(base_state_dict_cpu, strict=True)
    model.eval().to(device)

    out: dict[str, dict[str, torch.Tensor]] = {}
    for k, chunks in domain_chunks.items():
        n_ch, seq_len = chunks.shape
        idx_buf = torch.empty((n_ch, seq_len - 1, topk), dtype=torch.int32)
        prob_buf = torch.empty((n_ch, seq_len - 1, topk), dtype=torch.float16)
        for s in range(0, n_ch, batch_size):
            e = min(s + batch_size, n_ch)
            inp = chunks[s:e].to(device)
            h = model.model(input_ids=inp, use_cache=False).last_hidden_state[:, :-1, :]
            logits = model.lm_head(h).float()
            top_v, top_i = torch.topk(logits, k=topk, dim=-1)
            top_p = F.softmax(top_v, dim=-1)
            idx_buf[s:e] = top_i.to(torch.int32).cpu()
            prob_buf[s:e] = top_p.to(torch.float16).cpu()
        out[k] = {"top_idx": idx_buf, "top_probs": prob_buf}

    del model
    cleanup_gpu()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache_path)
    print(
        f"Saved top-{topk} dense-parent KL cache in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out


@torch.no_grad()
def apply_lm_orthogonal_diversity_grad_layer_(
    blk: nn.Module,
    target_cos_floor: float,
    grad_ratio: float,
) -> bool:
    """Add pairwise expert cosine repulsion strictly orthogonal to `p.grad` on a single MoE block.

    Because `<g_div_perp, g_lm> == 0` exact to float32 precision, first-order LM+KL loss change
    is strictly zero while experts explore distinct functional basins along the flat manifold.
    """
    if float(grad_ratio) <= 0.0:
        return False
    applied = False
    for p in (blk.experts.gate_up_proj, blk.experts.down_proj):
        if p.grad is None:
            continue
        wf = p.detach().float()
        e_cnt = wf.shape[0]
        flat = wf.reshape(e_cnt, -1)
        norms = flat.norm(dim=1, keepdim=True).clamp(min=1e-6)
        u = flat / norms
        sim = u @ u.T
        off_eye = ~torch.eye(e_cnt, device=wf.device, dtype=torch.bool)
        if float(sim[off_eye].mean().item()) <= float(target_cos_floor):
            continue
        excess = (sim - float(target_cos_floor)).clamp(min=0.0) * off_eye.float()
        rep = (excess @ u) - (excess * sim).sum(dim=1, keepdim=True) * u
        g_div = (rep / norms).reshape_as(wf)
        g_lm = p.grad.float()
        g_lm_sq = float(g_lm.pow(2).sum().item())
        if g_lm_sq <= 1e-12:
            continue
        dot = float((g_div * g_lm).sum().item())
        g_div = g_div - (dot / g_lm_sq) * g_lm
        g_div_norm = float(g_div.norm().item())
        if g_div_norm > 1e-10:
            scale = (float(grad_ratio) * math.sqrt(g_lm_sq)) / g_div_norm
            p.grad.add_((g_div * scale).to(p.grad.dtype))
            applied = True
    return applied


@torch.no_grad()
def compute_lm_orthogonal_diversity_dir_layer_(
    blk: nn.Module,
    target_cos_floor: float,
    inv_cov_filter: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute per-matrix unit-RMS pairwise cosine repulsion strictly orthogonal to `p.grad`.

    Must be called BEFORE `optimizer.step_params` clears `p.grad`. If `inv_cov_filter`
    (`[E, d_model, d_model]` SPD natural-gradient inverse input covariance `(I + gamma C_e)^{-1}`)
    is provided, right-multiplies `gate_up_proj`'s repulsion by `F_e` so experts preserve their
    routed cluster's SwiGLU features while diverging freely along unrouted input directions.
    """
    dirs: dict[str, torch.Tensor] = {}
    for pname in ("gate_up_proj", "down_proj"):
        p = getattr(blk.experts, pname)
        if p.grad is None:
            continue
        wf = p.detach().float()
        e_cnt = wf.shape[0]
        flat = wf.reshape(e_cnt, -1)
        norms = flat.norm(dim=1, keepdim=True).clamp(min=1e-6)
        u = flat / norms
        sim = u @ u.T
        off_eye = ~torch.eye(e_cnt, device=wf.device, dtype=torch.bool)
        if float(sim[off_eye].mean().item()) <= float(target_cos_floor):
            continue
        excess = (sim - float(target_cos_floor)).clamp(min=0.0) * off_eye.float()
        rep = (excess @ u) - (excess * sim).sum(dim=1, keepdim=True) * u
        g_div = (rep / norms).reshape_as(wf)
        if inv_cov_filter is not None and pname == "gate_up_proj":
            f_mat = inv_cov_filter.to(device=wf.device, dtype=torch.float32)  # [E, D, D]
            g_div = torch.bmm(g_div, f_mat)
        g_lm = p.grad.float()
        g_lm_sq = float(g_lm.pow(2).sum().item())
        if g_lm_sq > 1e-12:
            dot = float((g_div * g_lm).sum().item())
            g_div = g_div - (dot / g_lm_sq) * g_lm
        g_rms = float(g_div.pow(2).mean().sqrt().item())
        if g_rms > 1e-10:
            dirs[pname] = g_div / g_rms
    return dirs


@torch.no_grad()
def apply_decoupled_ortho_div_step_layer_(
    blk: nn.Module,
    dirs: dict[str, torch.Tensor],
    eta_div: float,
    preserve_expert_norms: bool = True,
    use_stochastic_rounding: bool = True,
) -> None:
    """Apply a decoupled norm-preserving Riemannian step along LM-orthogonal diversity dirs.

    Does NOT pollute Adafactor's gradient buffers (`v_r, v_c`) and retracts each expert back
    to its pre-step Frobenius norm so SwiGLU's cubic norm scaling never explodes across layers.
    """
    if float(eta_div) <= 0.0 or not dirs:
        return
    for pname, d_unit in dirs.items():
        p = getattr(blk.experts, pname)
        wf = p.detach().float()
        e_cnt = wf.shape[0]
        w_rms = float(wf.pow(2).mean().sqrt().item())
        if w_rms <= 1e-10:
            continue
        pre_norms = wf.reshape(e_cnt, -1).norm(dim=1, keepdim=True).clamp(min=1e-8)
        w_new = wf - (float(eta_div) * w_rms) * d_unit
        if preserve_expert_norms:
            post_norms = w_new.reshape(e_cnt, -1).norm(dim=1, keepdim=True).clamp(min=1e-8)
            scale = (pre_norms / post_norms).reshape((e_cnt,) + (1,) * (wf.ndim - 1))
            w_new = w_new * scale
        if p.dtype == torch.bfloat16 and use_stochastic_rounding:
            p.copy_(stochastic_round_bf16(w_new))
        else:
            p.copy_(w_new.to(dtype=p.dtype))


def train_kl_ce(
    model: nn.Module,
    domain_chunks: dict[str, torch.Tensor],
    steps: int = 160,
    lr_experts: float = 4.0e-4,
    lr_router: float = 2.0e-3,
    warmup_steps: int = 16,
    min_lr_ratio: float = 0.10,
    switch_aux_coef: float = 0.02,
    domain_guide_coef: float = 0.0,
    domain_guide_steps: int = 0,
    anchor: SpectralCoreAnchor | None = None,
    anchor_shrink_alpha: float = 0.0,
    teacher_top64: dict[str, dict[str, torch.Tensor]] | None = None,
    kl_weight: float = 0.0,
    ortho_div_ratio: float = 0.0,
    decoupled_div_eta: float = 0.0,
    inv_cov_filters: dict[int, torch.Tensor] | None = None,
    ortho_div_cos_floor: float = 0.05,
    ortho_div_steps: int | None = None,
    relative_step_scale: bool = False,
    fused_layerwise_step: bool = True,
    eval_ppl_chunks: torch.Tensor | None = None,
    log_every: int = 40,
    seed: int = 17,
    device: str = "cuda",
) -> dict[str, Any]:
    """Train a Mixtral MoE cleanly with low-LR warmup+cosine schedule and `< 2.3 GB` peak VRAM.

    Trains ONLY MoE experts (`gate_up_proj`, `down_proj`) and routers (`gate.weight`), keeping
    embeddings, attention, and norms frozen. Uses `LayerwiseAdafactor` with exact
    synchronized in-backward layerwise stepping (`fused_layerwise_step=True`), optional
    zero-VRAM top-64 dense-parent Teacher-KL distillation (`kl_weight > 0` strictly on
    `train_domains`), non-reentrant gradient checkpointing, `attention_dropout=0.0`, and
    optional exact decoupled proximal `SpectralCoreAnchor`.
    """
    torch.manual_seed(int(seed))
    model.to(device)

    for p in model.parameters():
        p.requires_grad_(False)

    expert_params: list[nn.Parameter] = []
    router_params: list[nn.Parameter] = []
    moe_layers = get_moe_layers(model)
    num_experts = int(model.config.num_local_experts)
    top_k = int(model.config.num_experts_per_tok)

    layer_param_groups: list[list[nn.Parameter]] = []
    for _, _, blk, router_mod in moe_layers:
        router_mod.weight.requires_grad_(True)
        router_params.append(router_mod.weight)
        l_ps: list[nn.Parameter] = [router_mod.weight]
        for p in blk.experts.parameters():
            p.requires_grad_(True)
            expert_params.append(p)
            l_ps.append(p)
        layer_param_groups.append(l_ps)

    # Save & zero all dropouts (prevents model.train() dropout noise)
    saved_dropouts: list[tuple[Any, str, float]] = []
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            saved_dropouts.append((mod, "p", float(mod.p)))
            mod.p = 0.0
        if hasattr(mod, "attention_dropout"):
            saved_dropouts.append((mod, "attention_dropout", float(mod.attention_dropout)))
            mod.attention_dropout = 0.0

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if anchor is not None:
        anchor.to(device)

    n_moe = len(moe_layers)
    hook_state: dict[str, Any] = {
        "aux_losses": [],
        "dom_losses": [],
        "sub_ids": None,
        "use_dom_guide": False,
        "in_backward": False,
        "step_counts": torch.zeros(num_experts, dtype=torch.float64),
        # Synchronized layerwise backward stepping state
        "cur_lr": 0.0,
        "cur_alpha": 0.0,
        "cur_div_ratio": 0.0,
        "cur_div_eta": 0.0,
        "stepped": [False] * n_moe,
        "in_grad_done": [False] * n_moe,
        "param_grad_done": [set() for _ in range(n_moe)],
        "pen_sq": 0.0,
        "tot_sq": 0.0,
    }
    hooks = []

    def _make_router_hook():
        def _fwd_hook(module, inp, out):
            router_logits = out[0] if isinstance(out, tuple) else out
            probs = F.softmax(router_logits.float(), dim=-1)
            _, router_indices = torch.topk(probs, k=top_k, dim=-1)
            p_mean = probs.mean(dim=0)
            f_hard = F.one_hot(router_indices.long(), num_classes=num_experts).float().sum(
                dim=1
            ).mean(dim=0) / float(top_k)
            aux_val = float(num_experts) * (f_hard.detach() * p_mean).sum()
            if not hook_state["in_backward"]:
                hook_state["aux_losses"].append(aux_val)
                with torch.no_grad():
                    flat_idx = router_indices.reshape(-1).cpu().long()
                    hook_state["step_counts"].index_add_(
                        0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float64)
                    )

            if hook_state["use_dom_guide"] and hook_state["sub_ids"] is not None:
                sub_ids = hook_state["sub_ids"]
                bsz_h = sub_ids.shape[0]
                seq_h = router_logits.shape[0] // bsz_h
                probs_3d = probs.view(bsz_h, seq_h, num_experts)
                dom_ids = sub_ids // 2
                b_ar = torch.arange(bsz_h, device=probs.device)
                pair_p = probs_3d[b_ar, :, 2 * dom_ids] + probs_3d[b_ar, :, 2 * dom_ids + 1]
                sub_p = probs_3d[b_ar, :, sub_ids]
                dom_loss = (
                    -0.65 * torch.log(pair_p.clamp(min=1e-5)).mean()
                    - 0.35 * torch.log(sub_p.clamp(min=1e-5)).mean()
                )
                if not hook_state["in_backward"]:
                    hook_state["dom_losses"].append(dom_loss)

        return _fwd_hook

    for _, _, _, router_mod in moe_layers:
        hooks.append(router_mod.register_forward_hook(_make_router_hook()))

    optimizer = LayerwiseAdafactor(
        [
            {
                "params": expert_params,
                "lr_mult": 1.0,
                "eps2_floor": 1e-2 if relative_step_scale else 1e-3,
            },
            {
                "params": router_params,
                "lr_mult": float(lr_router) / max(float(lr_experts), 1e-8),
                "eps2_floor": 2e-2 if relative_step_scale else 1e-3,
            },
        ],
        lr=float(lr_experts),
        weight_decay=0.0,
        relative_step_scale=bool(relative_step_scale),
        use_stochastic_rounding=True,
    )

    def _step_single_layer(l_pos: int) -> None:
        if hook_state["stepped"][l_pos]:
            return
        hook_state["stepped"][l_pos] = True
        layer_idx, _, blk, _ = moe_layers[l_pos]
        dec_dirs: dict[str, torch.Tensor] = {}
        if hook_state["cur_div_eta"] > 0.0:
            f_layer = inv_cov_filters.get(layer_idx) if inv_cov_filters is not None else None
            dec_dirs = compute_lm_orthogonal_diversity_dir_layer_(
                blk, target_cos_floor=ortho_div_cos_floor, inv_cov_filter=f_layer
            )
        elif hook_state["cur_div_ratio"] > 0.0:
            apply_lm_orthogonal_diversity_grad_layer_(
                blk, target_cos_floor=ortho_div_cos_floor, grad_ratio=hook_state["cur_div_ratio"]
            )
        optimizer.step_params(layer_param_groups[l_pos], lr=hook_state["cur_lr"], clear_grad=True)
        if dec_dirs:
            apply_decoupled_ortho_div_step_layer_(
                blk,
                dec_dirs,
                eta_div=hook_state["cur_div_eta"],
                preserve_expert_norms=True,
                use_stochastic_rounding=True,
            )
        if anchor is not None and hook_state["cur_alpha"] > 0.0:
            p_sq, t_sq = anchor.apply_proximal_anchor_layer_(
                layer_idx, blk, shrink_alpha=hook_state["cur_alpha"], use_stochastic_rounding=True
            )
            hook_state["pen_sq"] += p_sq
            hook_state["tot_sq"] += t_sq

    def _maybe_step_layer(l_pos: int) -> None:
        if (
            not hook_state["stepped"][l_pos]
            and hook_state["in_grad_done"][l_pos]
            and len(hook_state["param_grad_done"][l_pos]) == len(layer_param_groups[l_pos])
        ):
            _step_single_layer(l_pos)

    if fused_layerwise_step:
        for l_pos, (_, layer_mod, _, _) in enumerate(moe_layers):

            def _make_pre_hook(lp: int):
                def _pre_hook(mod, args, kwargs):
                    if hook_state["in_backward"]:
                        return
                    x_in = (
                        args[0]
                        if (args and isinstance(args[0], torch.Tensor))
                        else kwargs.get("hidden_states")
                    )
                    if isinstance(x_in, torch.Tensor) and x_in.requires_grad:

                        def _on_in_grad(grad):
                            hook_state["in_grad_done"][lp] = True
                            _maybe_step_layer(lp)
                            return grad

                        x_in.register_hook(_on_in_grad)

                return _pre_hook

            hooks.append(
                layer_mod.register_forward_pre_hook(_make_pre_hook(l_pos), with_kwargs=True)
            )

            for p in layer_param_groups[l_pos]:

                def _make_p_hook(lp: int, pid_val: int):
                    def _on_p_grad(param):
                        hook_state["param_grad_done"][lp].add(pid_val)
                        _maybe_step_layer(lp)

                    return _on_p_grad

                hooks.append(p.register_post_accumulate_grad_hook(_make_p_hook(l_pos, id(p))))

    domain_keys = ["wikitext_train", "c4_web", "mbpp_code", "arc_science"]
    domain_tensors = [domain_chunks[k] for k in domain_keys]
    n_per_dom = min(int(t.shape[0]) for t in domain_tensors)
    use_kl = teacher_top64 is not None and float(kl_weight) > 0.0
    kl_w = float(kl_weight) if use_kl else 0.0

    rng = np.random.default_rng(int(seed) + 777)
    dom_orders = [rng.permutation(n_per_dom) for _ in range(4)]

    @torch.no_grad()
    def _quick_cos() -> float:
        cos_v = []
        for _, _, blk, _ in moe_layers[:: max(1, n_moe // 6)]:
            wg, wu, wd = extract_generic_expert_weights(blk.experts)
            e_cnt = wg.shape[0]
            flat = torch.cat(
                [
                    wg.float().reshape(e_cnt, -1),
                    wu.float().reshape(e_cnt, -1),
                    wd.float().reshape(e_cnt, -1),
                ],
                dim=1,
            )
            fn = F.normalize(flat, dim=1)
            sim = fn @ fn.T
            off = ~torch.eye(e_cnt, device=sim.device, dtype=torch.bool)
            cos_v.append(float(sim[off].mean().item()))
        return float(np.mean(cos_v))

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    try:
        model.train()
        for step in range(1, int(steps) + 1):
            if step <= warmup_steps:
                lr_scale = float(step) / float(max(warmup_steps, 1))
            else:
                prog = float(step - warmup_steps) / float(max(steps - warmup_steps, 1))
                lr_scale = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
                    1.0 + math.cos(math.pi * prog)
                )
            lr_cur = float(lr_experts) * lr_scale
            alpha_cur = (
                float(anchor_shrink_alpha) * lr_scale
                if (anchor is not None and anchor_shrink_alpha > 0.0)
                else 0.0
            )

            guide_w = (
                float(domain_guide_coef)
                * max(0.0, 1.0 - float(step - 1) / float(max(domain_guide_steps, 1)))
                if (domain_guide_coef > 0.0 and step <= domain_guide_steps)
                else 0.0
            )
            hook_state["use_dom_guide"] = guide_w > 0.0
            hook_state["step_counts"].zero_()
            hook_state["cur_lr"] = lr_cur
            hook_state["cur_alpha"] = alpha_cur
            div_cutoff = int(steps) if ortho_div_steps is None else int(ortho_div_steps)
            hook_state["cur_div_ratio"] = (
                float(ortho_div_ratio) if (ortho_div_ratio > 0.0 and step <= div_cutoff) else 0.0
            )
            hook_state["cur_div_eta"] = (
                float(decoupled_div_eta)
                if (decoupled_div_eta > 0.0 and step <= div_cutoff)
                else 0.0
            )
            hook_state["pen_sq"] = 0.0
            hook_state["tot_sq"] = 0.0
            optimizer.zero_grad()

            # Build all 4 domain chunks for this step (exact same order in fused & microbatch modes)
            all_inp = []
            all_sub = []
            all_tidx = []
            all_tprob = []
            pos = (step - 1) % n_per_dom
            epoch_idx = (step - 1) // n_per_dom
            for d_id in range(4):
                c_idx = int(dom_orders[d_id][(pos + epoch_idx * 13) % n_per_dom])
                all_inp.append(domain_tensors[d_id][c_idx])
                all_sub.append(2 * d_id + (c_idx % 2))
                if use_kl:
                    dk = domain_keys[d_id]
                    all_tidx.append(teacher_top64[dk]["top_idx"][c_idx])
                    all_tprob.append(teacher_top64[dk]["top_probs"][c_idx])

            ce_accum = 0.0
            kl_accum = 0.0
            aux_accum = 0.0

            if fused_layerwise_step:
                for lp in range(n_moe):
                    hook_state["stepped"][lp] = False
                    hook_state["in_grad_done"][lp] = False
                    hook_state["param_grad_done"][lp].clear()
                hook_state["in_backward"] = False
                hook_state["aux_losses"].clear()
                hook_state["dom_losses"].clear()

                inp_b = torch.stack(all_inp, dim=0).to(device)
                hook_state["sub_ids"] = torch.tensor(all_sub, device=device, dtype=torch.long)

                out = model.model(input_ids=inp_b, use_cache=False)
                h = out.last_hidden_state
                h_shift = h[:, :-1, :].contiguous()
                targets = inp_b[:, 1:].contiguous()
                bsz_m, seq_m1, d_mod = h_shift.shape
                tot_t = bsz_m * seq_m1
                h_flat = h_shift.reshape(tot_t, d_mod)
                t_flat = targets.reshape(tot_t)
                ti_flat = (
                    torch.stack(all_tidx, dim=0).reshape(tot_t, -1).to(device) if use_kl else None
                )
                tp_flat = (
                    torch.stack(all_tprob, dim=0).reshape(tot_t, -1).to(device) if use_kl else None
                )

                h_det = h_flat.detach().requires_grad_(True)
                for s_c in range(0, tot_t, 128):
                    e_c = min(s_c + 128, tot_t)
                    logits_c = model.lm_head(h_det[s_c:e_c]).float()
                    loss_ce_c = F.cross_entropy(logits_c, t_flat[s_c:e_c], reduction="sum") / float(
                        tot_t
                    )
                    ce_accum += float(loss_ce_c.item())
                    if use_kl:
                        assert ti_flat is not None and tp_flat is not None
                        loss_kl_c = topk_teacher_kl_loss(
                            logits_c, ti_flat[s_c:e_c], tp_flat[s_c:e_c], reduction="sum"
                        ) / float(tot_t)
                        kl_accum += float(loss_kl_c.item())
                        loss_c = (1.0 - kl_w) * loss_ce_c + kl_w * loss_kl_c
                    else:
                        loss_c = loss_ce_c
                    loss_c.backward()

                aux_mean = torch.stack(hook_state["aux_losses"]).mean()
                aux_accum = float(aux_mean.item())
                aux_term = float(switch_aux_coef) * aux_mean
                if hook_state["dom_losses"]:
                    aux_term = aux_term + guide_w * torch.stack(hook_state["dom_losses"]).mean()

                grad_h = h_det.grad
                assert grad_h is not None
                hook_state["in_backward"] = True
                ((h_flat * grad_h).sum() + aux_term).backward()
                hook_state["in_backward"] = False

                # Flush any remaining unstepped layer (e.g. Layer 0 whose input has requires_grad=False)
                for lp in range(n_moe):
                    if not hook_state["stepped"][lp]:
                        _step_single_layer(lp)

                anchor_pen = (
                    math.sqrt(hook_state["pen_sq"] / max(hook_state["tot_sq"], 1e-12))
                    if hook_state["tot_sq"] > 0.0
                    else 0.0
                )
            else:
                # Microbatch fallback (4 x 1 sequences = 1,024 tokens/step)
                for mb in range(4):
                    inp_mb = all_inp[mb].unsqueeze(0).to(device)
                    hook_state["sub_ids"] = torch.tensor(
                        [all_sub[mb]], device=device, dtype=torch.long
                    )
                    hook_state["in_backward"] = False
                    hook_state["aux_losses"].clear()
                    hook_state["dom_losses"].clear()

                    out = model.model(input_ids=inp_mb, use_cache=False)
                    h = out.last_hidden_state
                    h_shift = h[:, :-1, :].contiguous()
                    targets = inp_mb[:, 1:].contiguous()
                    bsz_m, seq_m1, d_mod = h_shift.shape
                    tot_t = bsz_m * seq_m1
                    h_flat = h_shift.reshape(tot_t, d_mod)
                    t_flat = targets.reshape(tot_t)
                    ti_flat = all_tidx[mb].reshape(tot_t, -1).to(device) if use_kl else None
                    tp_flat = all_tprob[mb].reshape(tot_t, -1).to(device) if use_kl else None

                    h_det = h_flat.detach().requires_grad_(True)
                    ce_mb = 0.0
                    kl_mb = 0.0
                    for s_c in range(0, tot_t, 128):
                        e_c = min(s_c + 128, tot_t)
                        logits_c = model.lm_head(h_det[s_c:e_c]).float()
                        loss_ce_c = F.cross_entropy(
                            logits_c, t_flat[s_c:e_c], reduction="sum"
                        ) / float(tot_t)
                        ce_mb += float(loss_ce_c.item())
                        if use_kl:
                            assert ti_flat is not None and tp_flat is not None
                            loss_kl_c = topk_teacher_kl_loss(
                                logits_c, ti_flat[s_c:e_c], tp_flat[s_c:e_c], reduction="sum"
                            ) / float(tot_t)
                            kl_mb += float(loss_kl_c.item())
                            loss_c = (1.0 - kl_w) * loss_ce_c + kl_w * loss_kl_c
                        else:
                            loss_c = loss_ce_c
                        (loss_c * 0.25).backward()

                    aux_mean = torch.stack(hook_state["aux_losses"]).mean()
                    aux_term = float(switch_aux_coef) * aux_mean
                    if hook_state["dom_losses"]:
                        aux_term = aux_term + guide_w * torch.stack(hook_state["dom_losses"]).mean()

                    grad_h = h_det.grad
                    assert grad_h is not None
                    hook_state["in_backward"] = True
                    ((h_flat * grad_h).sum() + aux_term * 0.25).backward()
                    hook_state["in_backward"] = False
                    ce_accum += 0.25 * ce_mb
                    kl_accum += 0.25 * kl_mb
                    aux_accum += 0.25 * float(aux_mean.item())

                dec_dirs_all: list[tuple[nn.Module, dict[str, torch.Tensor]]] = []
                if hook_state["cur_div_eta"] > 0.0:
                    for l_idx_m, _, blk, _ in moe_layers:
                        f_layer = (
                            inv_cov_filters.get(l_idx_m) if inv_cov_filters is not None else None
                        )
                        d_b = compute_lm_orthogonal_diversity_dir_layer_(
                            blk, target_cos_floor=ortho_div_cos_floor, inv_cov_filter=f_layer
                        )
                        if d_b:
                            dec_dirs_all.append((blk, d_b))
                elif hook_state["cur_div_ratio"] > 0.0:
                    for _, _, blk, _ in moe_layers:
                        apply_lm_orthogonal_diversity_grad_layer_(
                            blk,
                            target_cos_floor=ortho_div_cos_floor,
                            grad_ratio=hook_state["cur_div_ratio"],
                        )
                optimizer.step(lr=lr_cur, clear_grad=True)
                for blk, d_b in dec_dirs_all:
                    apply_decoupled_ortho_div_step_layer_(
                        blk,
                        d_b,
                        eta_div=hook_state["cur_div_eta"],
                        preserve_expert_norms=True,
                        use_stochastic_rounding=True,
                    )
                anchor_pen = 0.0
                if anchor is not None and alpha_cur > 0.0:
                    anchor_pen = anchor.apply_proximal_anchor_(
                        model, shrink_alpha=alpha_cur, use_stochastic_rounding=True
                    )

            if log_every > 0 and (step % log_every == 0 or step == steps):
                model.eval()
                cos_now = _quick_cos()
                ppl_now = (
                    evaluate_perplexity_generic(model, eval_ppl_chunks, device=device, batch_size=4)
                    if eval_ppl_chunks is not None
                    else float("nan")
                )
                sc = hook_state["step_counts"]
                shares = (sc / sc.sum().clamp(min=1.0)).tolist()
                vram_mb = (
                    round(torch.cuda.max_memory_allocated() / 1e6, 1)
                    if torch.cuda.is_available()
                    else 0.0
                )
                rec = {
                    "step": step,
                    "elapsed_s": round(time.perf_counter() - t_start, 1),
                    "lr": round(lr_cur, 6),
                    "ce_loss": round(ce_accum, 4),
                    "kl_loss": round(kl_accum, 4),
                    "switch_aux": round(aux_accum, 4),
                    "anchor_pen_rel": round(anchor_pen, 5),
                    "heldout_wt2_ppl": round(ppl_now, 3) if not math.isnan(ppl_now) else None,
                    "pair_cos_quick": round(cos_now, 4),
                    "min_share": round(min(shares), 4),
                    "max_share": round(max(shares), 4),
                    "peak_vram_mb": vram_mb,
                }
                history.append(rec)
                print(
                    f"  [train step {step:3d}/{steps}] ce={ce_accum:.3f} kl={kl_accum:.3f} wt2_ppl={ppl_now:.2f} "
                    f"cos={cos_now:.4f} aux={aux_accum:.3f} sh=[{min(shares):.3f},{max(shares):.3f}] "
                    f"vram={vram_mb:.0f}MB ({rec['elapsed_s']:.1f}s)",
                    flush=True,
                )
                model.train()
    finally:
        for h in hooks:
            h.remove()
        hooks.clear()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        for mod, attr, val in saved_dropouts:
            setattr(mod, attr, val)
        model.eval()
        model.zero_grad(set_to_none=True)
        for p in model.parameters():
            p.requires_grad_(False)
        if anchor is not None:
            anchor.to("cpu")
        hook_state.clear()
        optimizer.state.clear()
        optimizer.params.clear()
        optimizer._meta.clear()
        layer_param_groups.clear()
        expert_params.clear()
        router_params.clear()
        moe_layers.clear()
        if device.startswith("cuda") and torch.cuda.is_available():
            model.to("cpu")
            gc.collect()
            cleanup_gpu()

    return {
        "steps": int(steps),
        "tokens_trained": int(steps) * 4 * 256,
        "lr_experts": float(lr_experts),
        "lr_router": float(lr_router),
        "kl_weight": float(kl_w),
        "relative_step_scale": bool(relative_step_scale),
        "fused_layerwise_step": bool(fused_layerwise_step),
        "switch_aux_coef": float(switch_aux_coef),
        "domain_guide_coef": float(domain_guide_coef),
        "anchor_shrink_alpha": float(anchor_shrink_alpha),
        "anchor": anchor.summary() if anchor is not None else {"anchor_mode": "none"},
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1)
        if torch.cuda.is_available()
        else 0.0,
        "history": history,
    }


@torch.no_grad()
def fit_balanced_spherical_kmeans(
    x: torch.Tensor,
    num_clusters: int,
    iters: int = 15,
    seed: int = 42,
) -> torch.Tensor:
    """Fit balanced unit-norm spherical k-means router weights `[K, D]` on `[N, D]` inputs.

    Centers `x` by subtracting its mean direction `mu_x` before clustering AND projects every
    centroid orthogonal to `mu_x` (`w_k^T mu_x == 0`), so bias-free linear routers (`w_k^T x =
    w_k^T (x - mu_x)`) yield balanced cluster routing with zero dead experts.
    """
    xf = winsorize(x.float(), mult=5.0)
    mu_x = xf.mean(dim=0, keepdim=True)
    mu_norm_sq = float(mu_x.pow(2).sum().item())
    xc = xf - mu_x
    xn = F.normalize(xc, dim=-1)
    n_tok, d_mod = xn.shape
    k = int(num_clusters)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Deterministic farthest-point seeding on centered unit vectors
    perm0 = torch.randperm(n_tok, generator=gen)[: min(n_tok, 2048)].to(xn.device)
    sub = xn[perm0]
    first_idx = int(torch.randint(0, sub.shape[0], (1,), generator=gen).item())
    cent_list = [sub[first_idx]]
    for _ in range(1, k):
        c_stack = torch.stack(cent_list, dim=0)  # [c, D]
        max_sim = (sub @ c_stack.T).max(dim=1).values
        next_idx = int(torch.argmin(max_sim).item())
        cent_list.append(sub[next_idx])
    centroids = F.normalize(torch.stack(cent_list, dim=0), dim=-1)  # [K, D]

    # Iterative refinement with soft balance bias, then project orthogonal to mu_x
    bias = torch.zeros(k, device=xn.device, dtype=torch.float32)
    target_share = 1.0 / float(k)
    for _ in range(int(iters)):
        scores = (xn @ centroids.T) + bias.unsqueeze(0)
        assign = torch.argmax(scores, dim=-1)
        counts = torch.bincount(assign, minlength=k).float()
        shares = counts / float(max(n_tok, 1))
        bias = bias + 0.25 * (target_share - shares)
        new_c = torch.zeros_like(centroids)
        for ci in range(k):
            mask = assign == ci
            if mask.any():
                new_c[ci] = xn[mask].mean(dim=0)
            else:
                min_i = int(torch.argmin((xn @ centroids.T).max(dim=1).values).item())
                new_c[ci] = xn[min_i]
        centroids = F.normalize(new_c, dim=-1)

    # Project every centroid orthogonal to mu_x so bias-free router logits have zero mean shift
    if mu_norm_sq > 1e-10:
        proj = ((centroids @ mu_x.T) / mu_norm_sq) * mu_x  # [K, D]
        centroids_orth = centroids - proj
        valid = centroids_orth.norm(dim=-1, keepdim=True) > 1e-6
        centroids = torch.where(valid, F.normalize(centroids_orth, dim=-1), centroids)

    # Bias-free multiplicative row-norm balancing directly on raw Winsorized `xf @ W^T`
    # so top-2 routing never starves any expert (fixes min_share=0.0 on anisotropic layers)
    sub_raw = xf[perm0]
    row_scales = torch.ones(k, device=xf.device, dtype=torch.float32)
    tk = min(2, k)
    for _ in range(25):
        logits = sub_raw @ (centroids * row_scales.unsqueeze(-1)).T
        _, ti = torch.topk(logits, k=tk, dim=-1)
        counts = torch.bincount(ti.reshape(-1), minlength=k).float()
        shares = counts / counts.sum().clamp(min=1.0)
        if (
            float(shares.min().item()) >= 0.65 * target_share
            and float(shares.max().item()) <= 1.45 * target_share
        ):
            break
        factor = torch.exp(1.25 * (target_share - shares)).clamp(0.75, 1.35)
        row_scales = (row_scales * factor).clamp(0.25, 4.0)
        row_scales = row_scales / row_scales.mean().clamp(min=1e-6)
    return centroids * row_scales.unsqueeze(-1)


def _extract_parent_layer_weights_from_sd(
    parent_sd_cpu: dict[str, torch.Tensor],
    layer_idx: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract dense parent `(W_gate, W_up, W_down)` for `layer_idx` directly from CPU `state_dict`."""
    for blk_name in ("mlp", "block_sparse_moe"):
        gu_k = f"model.layers.{layer_idx}.{blk_name}.experts.gate_up_proj"
        dn_k = f"model.layers.{layer_idx}.{blk_name}.experts.down_proj"
        if gu_k in parent_sd_cpu and dn_k in parent_sd_cpu:
            gu = parent_sd_cpu[gu_k].float().mean(dim=0)  # [2*d_ff, d_model]
            dn = parent_sd_cpu[dn_k].float().mean(dim=0)  # [d_model, d_ff]
            wg, wu = gu.chunk(2, dim=0)
            return wg, wu, dn
    raise KeyError(f"Could not locate parent expert weights for layer {layer_idx} in state_dict")


@torch.no_grad()
def routed_ridge_refit_(
    model: nn.Module,
    parent_sd_cpu: dict[str, torch.Tensor],
    train_ids: torch.Tensor,
    fit_routers: bool = False,
    router_temp: float = 3.5,
    ridge_damp: float = 0.04,
    batch_size: int = 8,
    anchor: SpectralCoreAnchor | None = None,
    anchor_post_alpha: float = 0.0,
    return_inv_cov_filters: bool = False,
    inv_cov_gamma: float = 12.0,
    seed: int = 42,
    device: str = "cuda",
) -> dict[str, Any]:
    """Sequential layer-by-layer routed ridge healing (`L = 0 -> N-1`) strictly on `train_ids`.

    For each layer `L` sequentially (propagating the ACTUAL healed MoE hidden states so zero
    error compounds across layers):
      1. Captures layer MLP inputs `X_L` on `train_ids` (strictly disjoint from eval).
      2. Computes exact dense-parent target FFN outputs `Y_parent(X_L)`.
      3. Optionally fits balanced spherical k-means centroids for `router.weight` (`fit_routers=True`).
      4. Routes `X_L` through `router` -> `(top_k_weights, top_k_indices)`.
      5. For each expert `e`, solves the exact Cholesky-regularized weighted ridge problem on ONLY
         the tokens `X_e` routed to expert `e`:
             `min_{W_d[e]} (1/N_e) || sqrt(w_e) (H_e W_d[e]^T - Y_e) ||_F^2 + lam || W_d[e] - W_{d,cur}[e] ||_F^2`
         which restores healthy routed accuracy (`WT2 ~ 34-48`) while preserving unrouted
         expert specialization in the nullspace of `C_e`.
    """
    t0 = time.perf_counter()
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    model.eval().to(dev)

    moe_layers = get_moe_layers(model)
    num_experts = int(model.config.num_local_experts)
    top_k = int(model.config.num_experts_per_tok)
    n_ch, seq_len = train_ids.shape
    has_rotary = hasattr(model.model, "rotary_emb")

    # Compute initial embeddings & reusable rotary/mask metadata
    h_chunks_cpu: list[torch.Tensor] = []
    for s in range(0, n_ch, batch_size):
        e = min(s + batch_size, n_ch)
        inp = train_ids[s:e].to(dev)
        h_chunks_cpu.append(model.model.embed_tokens(inp).cpu())

    causal_mask_cache: dict[int, Any] = {}
    pos_emb_cache: dict[int, Any] = {}
    pos_ids_1 = torch.arange(seq_len, device=dev).unsqueeze(0)

    if has_rotary:
        for s in range(0, n_ch, batch_size):
            bsz = min(batch_size, n_ch - s)
            if bsz not in causal_mask_cache:
                dummy = h_chunks_cpu[s // batch_size].to(dev)
                causal_mask_cache[bsz] = create_causal_mask(
                    config=model.config,
                    inputs_embeds=dummy,
                    attention_mask=None,
                    cache=None,
                    position_ids=pos_ids_1,
                )
                pos_emb_cache[bsz] = model.model.rotary_emb(dummy, position_ids=pos_ids_1)

    rel_err_before_list: list[float] = []
    rel_err_after_list: list[float] = []
    min_share_list: list[float] = []
    inv_cov_filters: dict[int, torch.Tensor] = {}

    for layer_idx, layer_mod, blk, router_mod in moe_layers:
        # 1) Pass all mini-batches through frozen attention + post_attention_layernorm
        h_mid_chunks_cpu: list[torch.Tensor] = []
        x_mlp_chunks_cpu: list[torch.Tensor] = []
        for mb_i, h_cpu in enumerate(h_chunks_cpu):
            h = h_cpu.to(dev)
            if has_rotary:
                bsz = h.shape[0]
                res = h
                h_n = layer_mod.input_layernorm(h)
                h_att, _ = layer_mod.self_attn(
                    hidden_states=h_n,
                    position_embeddings=pos_emb_cache[bsz],
                    attention_mask=causal_mask_cache[bsz],
                    position_ids=pos_ids_1,
                )
                h_mid = res + h_att
                x_mlp = layer_mod.post_attention_layernorm(h_mid)
            else:
                h_mid = h
                x_mlp = h
            h_mid_chunks_cpu.append(h_mid.cpu())
            x_mlp_chunks_cpu.append(x_mlp.reshape(-1, x_mlp.shape[-1]).cpu())

        x_all_cpu = torch.cat(x_mlp_chunks_cpu, dim=0)  # [N_tok, D]
        n_tok, d_mod = x_all_cpu.shape

        # 2) Compute exact dense-parent target FFN output Y_parent(X_L)
        wg0, wu0, wd0 = _extract_parent_layer_weights_from_sd(parent_sd_cpu, layer_idx)
        wg0_d, wu0_d, wd0_d = wg0.to(dev), wu0.to(dev), wd0.to(dev)
        y_parent_chunks: list[torch.Tensor] = []
        for st in range(0, n_tok, 2048):
            en = min(st + 2048, n_tok)
            xb = x_all_cpu[st:en].to(dev, dtype=torch.float32)
            hb = F.silu(F.linear(xb, wg0_d)) * F.linear(xb, wu0_d)
            y_parent_chunks.append(F.linear(hb, wd0_d).cpu())
        y_parent_cpu = torch.cat(y_parent_chunks, dim=0)  # [N_tok, D] fp32
        del wg0_d, wu0_d, wd0_d

        # 3) Optionally fit balanced spherical k-means clustered router weights
        if fit_routers and hasattr(router_mod, "weight"):
            cents = fit_balanced_spherical_kmeans(
                x_all_cpu.to(dev), num_clusters=num_experts, iters=15, seed=seed + 17 * layer_idx
            )
            router_mod.weight.copy_(
                (cents * float(router_temp)).to(device=dev, dtype=router_mod.weight.dtype)
            )

        # 4) Route all tokens through router
        tw_list: list[torch.Tensor] = []
        ti_list: list[torch.Tensor] = []
        r_dtype = router_mod.weight.dtype
        for st in range(0, n_tok, 2048):
            en = min(st + 2048, n_tok)
            xb = x_all_cpu[st:en].to(dev, dtype=r_dtype)
            rout = router_mod(xb)
            r_logits = rout[0] if isinstance(rout, tuple) else rout
            probs = F.softmax(r_logits.float(), dim=-1)
            tw, ti = torch.topk(probs, k=top_k, dim=-1)
            tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            tw_list.append(tw.cpu())
            ti_list.append(ti.cpu())
        tw_all = torch.cat(tw_list, dim=0)  # [N_tok, top_k]
        ti_all = torch.cat(ti_list, dim=0)  # [N_tok, top_k]

        counts = torch.bincount(ti_all.reshape(-1), minlength=num_experts).float()
        min_share_list.append(float((counts / counts.sum().clamp(min=1.0)).min().item()))

        # 5) Solve per-expert weighted Cholesky ridge regression for W_down[e] on routed tokens
        wg, wu, wd = extract_generic_expert_weights(blk.experts)
        orig_dtype = wd.dtype
        d_ff = wg.shape[1]
        wd_new = wd.detach().float().clone()

        err_before_sq = 0.0
        err_after_sq = 0.0
        tgt_sq = 0.0
        eye_d = (
            torch.eye(d_mod, device=dev, dtype=torch.float32) if return_inv_cov_filters else None
        )
        layer_filters: list[torch.Tensor] = []

        for e in range(num_experts):
            # Gather all token positions routed to expert e (across all top-k slots)
            mask_k = ti_all == e  # [N_tok, top_k]
            tok_idx, slot_idx = torch.where(mask_k)
            if tok_idx.numel() < 16:
                if return_inv_cov_filters:
                    assert eye_d is not None
                    layer_filters.append(eye_d.to(torch.float16).cpu())
                continue
            xe = x_all_cpu[tok_idx].to(dev, dtype=torch.float32)
            ye = y_parent_cpu[tok_idx].to(dev, dtype=torch.float32)
            we = tw_all[tok_idx, slot_idx].to(dev, dtype=torch.float32).unsqueeze(-1)  # [N_e, 1]
            sw = we.sqrt()
            w_sum = float(we.sum().clamp(min=1e-6).item())

            if return_inv_cov_filters:
                assert eye_d is not None
                xe_win = winsorize(xe, mult=5.0) * sw
                cov_e = (xe_win.T @ xe_win) / w_sum  # [D, D]
                m_diag_x = float(torch.diagonal(cov_e).mean().clamp(min=1e-6).item())
                f_e = torch.linalg.inv(eye_d + (float(inv_cov_gamma) / m_diag_x) * cov_e)
                layer_filters.append(f_e.to(torch.float16).cpu())

            wg_e = wg[e].float()
            wu_e = wu[e].float()
            wd_cur_e = wd_new[e]  # [D, d_ff]

            # Accumulate Gram matrix G = (1/W) H^T W H and RHS B = (1/W) H^T W Y in chunks
            G = torch.zeros((d_ff, d_ff), device=dev, dtype=torch.float32)
            B = torch.zeros((d_ff, d_mod), device=dev, dtype=torch.float32)
            for st in range(0, xe.shape[0], 2048):
                en = min(st + 2048, xe.shape[0])
                xb = xe[st:en]
                yb = ye[st:en]
                swb = sw[st:en]
                hb = F.silu(F.linear(xb, wg_e)) * F.linear(xb, wu_e)
                pred_before = F.linear(hb, wd_cur_e)
                err_before_sq += float(((pred_before - yb) * swb).pow(2).sum().item())
                tgt_sq += float((yb * swb).pow(2).sum().item())
                hw = hb * swb
                yw = yb * swb
                G.addmm_(hw.T, hw)
                B.addmm_(hw.T, yw)

            G.div_(w_sum)
            B.div_(w_sum)
            mean_diag = float(torch.diagonal(G).mean().clamp(min=1e-6).item())
            lam = float(ridge_damp) * mean_diag
            G.diagonal().add_(lam)
            rhs = B + lam * wd_cur_e.T  # [d_ff, D]
            try:
                L_chol = torch.linalg.cholesky(G)
                wd_sol_T = torch.cholesky_solve(rhs, L_chol)
            except RuntimeError:
                G.diagonal().add_(lam * 10.0)
                wd_sol_T = torch.linalg.solve(G, rhs)
            wd_sol = wd_sol_T.T.contiguous()
            wd_new[e] = wd_sol

            # Measure post-solve routed residual error
            for st in range(0, xe.shape[0], 2048):
                en = min(st + 2048, xe.shape[0])
                xb = xe[st:en]
                yb = ye[st:en]
                swb = sw[st:en]
                hb = F.silu(F.linear(xb, wg_e)) * F.linear(xb, wu_e)
                pred_after = F.linear(hb, wd_sol)
                err_after_sq += float(((pred_after - yb) * swb).pow(2).sum().item())

        blk.experts.down_proj.copy_(wd_new.to(device=dev, dtype=orig_dtype))
        if return_inv_cov_filters:
            inv_cov_filters[layer_idx] = torch.stack(layer_filters, dim=0)  # [E, D, D] fp16 CPU
        if anchor is not None and float(anchor_post_alpha) > 0.0:
            anchor.to(dev)
            anchor.apply_proximal_anchor_layer_(
                layer_idx, blk, shrink_alpha=float(anchor_post_alpha), use_stochastic_rounding=False
            )

        rel_err_before_list.append(math.sqrt(err_before_sq / max(tgt_sq, 1e-12)))
        rel_err_after_list.append(math.sqrt(err_after_sq / max(tgt_sq, 1e-12)))

        # 6) Advance hidden_states through the ALREADY-HEALED MoE block to Layer L + 1
        new_h_chunks: list[torch.Tensor] = []
        for h_mid_cpu, x_mlp_cpu in zip(h_mid_chunks_cpu, x_mlp_chunks_cpu):
            h_mid = h_mid_cpu.to(dev)
            bsz, slen, d_h = h_mid.shape
            x_in = x_mlp_cpu.to(dev, dtype=h_mid.dtype)
            if has_rotary:
                y_out = blk(x_in.reshape(bsz, slen, d_h))
                if isinstance(y_out, tuple):
                    y_out = y_out[0]
            else:
                y_out = blk(x_in).reshape(bsz, slen, d_h)
            new_h_chunks.append((h_mid + y_out).cpu())
        h_chunks_cpu = new_h_chunks

    if anchor is not None:
        anchor.to("cpu")
    model.to("cpu")
    gc.collect()
    cleanup_gpu()

    info = {
        "layers_healed": len(moe_layers),
        "tokens_used": int(n_ch * seq_len),
        "fit_routers": bool(fit_routers),
        "ridge_damp": float(ridge_damp),
        "mean_routed_rel_err_before": round(float(np.mean(rel_err_before_list)), 4),
        "mean_routed_rel_err_after": round(float(np.mean(rel_err_after_list)), 4),
        "min_expert_share": round(float(min(min_share_list)), 4) if min_share_list else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if return_inv_cov_filters:
        info["inv_cov_filters"] = inv_cov_filters
    print(
        f"  [routed_ridge_heal] routed_rel_err: {info['mean_routed_rel_err_before']:.4f} -> "
        f"{info['mean_routed_rel_err_after']:.4f} | min_share={info['min_expert_share']:.4f} ({info['elapsed_s']:.1f}s)",
        flush=True,
    )
    return info


@torch.no_grad()
def evaluate_checkpoint(
    label: str,
    state_dict_cpu: dict[str, torch.Tensor],
    datasets: dict[str, Any],
    include_direct_svd: bool = True,
    include_gptq: bool = True,
    include_perm_test: bool = False,
    eval_ood_on_compressed: bool = True,
    device: str = "cuda",
) -> dict[str, Any]:
    """Evaluate a Mixtral checkpoint on geometry, baseline + OOD PPL, Router-Join 1-FFN,
    shared-base SVD (30% RAM), Direct SVD (30%), optional monomial alignment on hidden-permuted
    copy, and Hadamard GPTQ (20% RAM).
    """

    cal_ids = datasets["cal_ids"]
    wt2_test = datasets["wt2_test"]
    c4_ood = datasets["c4_ood"]
    code_ood = datasets["code_ood"]

    def _load_fresh(sd: dict[str, torch.Tensor]) -> nn.Module:
        m = AutoModelForCausalLM.from_pretrained(
            SMOLLM2_8X135M_ID, dtype=torch.bfloat16, use_kernels=False
        )
        m.load_state_dict(sd, strict=True)
        m.eval()
        return m.to(device)

    def _eval_domains(m: nn.Module, do_ood: bool) -> dict[str, float]:
        out: dict[str, float] = {
            "wt2_ppl": round(
                float(evaluate_perplexity_generic(m, wt2_test, device=device, batch_size=4)), 4
            )
        }
        if do_ood:
            out["c4_ppl"] = round(
                float(evaluate_perplexity_generic(m, c4_ood, device=device, batch_size=4)), 4
            )
            out["code_ppl"] = round(
                float(evaluate_perplexity_generic(m, code_ood, device=device, batch_size=4)), 4
            )
        return out

    print(f"\n--- Evaluating Checkpoint: {label} ---", flush=True)
    model = _load_fresh(state_dict_cpu)
    base_mem = measure_generic_model_memory(model)
    orig_expert_bytes = int(base_mem["expert_bytes"])

    calibration = collect_generic_calibration(
        model,
        cal_ids,
        device=device,
        sample_tokens_per_layer=256,
        micro_batch=4,
        layer_streamed=False,
    )
    geom = checkpoint_geometry(model, calibration=calibration, device=device, max_func_samples=128)
    base_ppls = _eval_domains(model, do_ood=True)

    runs: dict[str, Any] = {
        "baseline": {
            "expert_keep_pct": 100.0,
            "expert_mb": base_mem["expert_mb"],
            "total_mb": base_mem["total_mb"],
            **base_ppls,
        }
    }

    def _drop_model(m: nn.Module) -> None:
        m.to("cpu")
        del m
        gc.collect()
        cleanup_gpu()

    # Zero-shot unit-sum convex 1-FFN Router-Join Model Soup (in-place on baseline model)
    for _, _, blk, _ in get_moe_layers(model):
        wg, wu, wd = extract_generic_expert_weights(blk.experts)
        blk.experts = RouterJoinedExperts(
            num_experts=wg.shape[0],
            hidden_size=wg.shape[2],
            intermediate_size=wg.shape[1],
            gate_up_proj=torch.cat([wg, wu], dim=1),
            down_proj=wd,
            join_mode="full_pre_silu_1ffn",
            beta_gu=0.0,
            beta_down=0.0,
            dtype=torch.bfloat16,
            trainable_join_scalars=False,
        ).to(device)
    join_mem = measure_generic_model_memory(model)
    join_ppls = _eval_domains(model, do_ood=eval_ood_on_compressed)
    runs["joined_ffn"] = {
        "expert_keep_pct": round(100.0 * join_mem["expert_bytes"] / max(orig_expert_bytes, 1), 2),
        "expert_mb": join_mem["expert_mb"],
        "total_mb": join_mem["total_mb"],
        "delta_wt2_pct": round(
            100.0 * (join_ppls["wt2_ppl"] - base_ppls["wt2_ppl"]) / max(base_ppls["wt2_ppl"], 1e-8),
            2,
        ),
        **join_ppls,
    }
    _drop_model(model)
    del model

    # shared-base SVD (K=1, 30% expert RAM)
    model = _load_fresh(state_dict_cpu)
    meta_naive = compress_generic_svd(
        model,
        calibration,
        target_keep_ratio=0.30,
        use_base=True,
        whitened=False,
        align_kind="none",
        device=device,
    )
    mem_naive = measure_generic_model_memory(model)
    ppls_naive = _eval_domains(model, do_ood=eval_ood_on_compressed)
    runs["shared_svd_k30"] = {
        "expert_keep_pct": round(100.0 * mem_naive["expert_bytes"] / max(orig_expert_bytes, 1), 2),
        "expert_mb": mem_naive["expert_mb"],
        "total_mb": mem_naive["total_mb"],
        "delta_wt2_pct": round(
            100.0
            * (ppls_naive["wt2_ppl"] - base_ppls["wt2_ppl"])
            / max(base_ppls["wt2_ppl"], 1e-8),
            2,
        ),
        "meta": meta_naive,
        **ppls_naive,
    }
    _drop_model(model)
    del model

    # Direct SVD (no-base, 30% expert RAM)
    if include_direct_svd:
        model = _load_fresh(state_dict_cpu)
        meta_dir = compress_generic_svd(
            model,
            calibration,
            target_keep_ratio=0.30,
            use_base=False,
            whitened=False,
            align_kind="none",
            device=device,
        )
        mem_dir = measure_generic_model_memory(model)
        ppls_dir = _eval_domains(model, do_ood=False)
        runs["direct_svd_k30"] = {
            "expert_keep_pct": round(
                100.0 * mem_dir["expert_bytes"] / max(orig_expert_bytes, 1), 2
            ),
            "expert_mb": mem_dir["expert_mb"],
            "total_mb": mem_dir["total_mb"],
            "meta": meta_dir,
            **ppls_dir,
        }
        _drop_model(model)
        del model

    # Hadamard Cholesky-GPTQ (20% expert RAM)
    if include_gptq:
        model = _load_fresh(state_dict_cpu)
        meta_g = compress_generic_gptq(
            model,
            calibration,
            target_keep_ratio=0.20,
            group_size=64,
            damp_ratio=0.05,
            hadamard_in=True,
            hadamard_down=True,
            num_cal_chunks=min(20, int(cal_ids.shape[0])),
            device=device,
            keep_on_cpu=False,
        )
        mem_g = measure_generic_model_memory(model)
        ppls_g = _eval_domains(model, do_ood=eval_ood_on_compressed)
        runs["gptq_k20"] = {
            "expert_keep_pct": round(100.0 * mem_g["expert_bytes"] / max(orig_expert_bytes, 1), 2),
            "expert_mb": mem_g["expert_mb"],
            "total_mb": mem_g["total_mb"],
            "delta_wt2_pct": round(
                100.0
                * (ppls_g["wt2_ppl"] - base_ppls["wt2_ppl"])
                / max(base_ppls["wt2_ppl"], 1e-8),
                2,
            ),
            "meta": meta_g,
            **ppls_g,
        }
        _drop_model(model)
        del model

    # Optional monomial alignment causal test on a hidden-permuted + signed-scaled copy
    if include_perm_test:
        m_p = AutoModelForCausalLM.from_pretrained(
            SMOLLM2_8X135M_ID, dtype=torch.bfloat16, use_kernels=False
        )
        m_p.load_state_dict(state_dict_cpu, strict=True)
        m_p.eval()
        # apply_random_swiglu_symmetry uses a CPU torch.Generator, so apply on CPU before moving to GPU
        perm_meta = apply_random_swiglu_symmetry(
            m_p,
            seed=2026,
            min_scale=0.5,
            max_scale=2.0,
            include_sign_flips=True,
            keep_anchor_unpermuted=True,
        )
        sd_perm = {k: v.detach().cpu().clone() for k, v in m_p.state_dict().items()}
        m_p.to(device)
        # Verify exact zero-loss invariance & scrambled weight_cos
        perm_base_wt2 = float(
            evaluate_perplexity_generic(m_p, wt2_test, device=device, batch_size=4)
        )
        perm_geom = checkpoint_geometry(
            m_p, calibration=calibration, device=device, max_func_samples=128
        )
        # 1) Naive SVD on hidden-permuted copy (should collapse)
        meta_pn = compress_generic_svd(
            m_p,
            calibration,
            target_keep_ratio=0.30,
            use_base=True,
            whitened=False,
            align_kind="none",
            device=device,
        )
        ppl_pn = float(evaluate_perplexity_generic(m_p, wt2_test, device=device, batch_size=4))
        _drop_model(m_p)
        del m_p

        # 2) Monomial alignment (`permuted_aligned_shared_svd_k30`) on hidden-permuted copy (should recover)
        m_p = _load_fresh(sd_perm)
        meta_pa = compress_generic_svd(
            m_p,
            calibration,
            target_keep_ratio=0.30,
            use_base=True,
            whitened=False,
            align_kind="perm",
            match_mode="weight",
            scale_mode="proto_optimal",
            num_iters=2,
            device=device,
        )
        mem_pa = measure_generic_model_memory(m_p)
        ppl_pa = float(evaluate_perplexity_generic(m_p, wt2_test, device=device, batch_size=4))
        _drop_model(m_p)
        del m_p, sd_perm

        runs["permuted_alignment_check"] = {
            "symmetry_transform": perm_meta,
            "permuted_weight_cos": perm_geom["weight_cos"],
            "permuted_func_nn": perm_geom["func_nn"],
            "permuted_baseline_wt2_ppl": round(perm_base_wt2, 4),
            "permuted_shared_svd_k30_wt2_ppl": round(ppl_pn, 4),
            "permuted_permuted_aligned_shared_svd_k30_wt2_ppl": round(ppl_pa, 4),
            "recovery_factor": round(ppl_pn / max(ppl_pa, 1e-8), 2),
            "expert_keep_pct": round(100.0 * mem_pa["expert_bytes"] / max(orig_expert_bytes, 1), 2),
            "total_mb": mem_pa["total_mb"],
            "meta_naive": meta_pn,
            "meta_perm_align": meta_pa,
        }

    print(
        f"  [{label}] wCos={geom['weight_cos']:.4f} fNN={geom['func_nn']:.4f} "
        f"top10_drift={geom['top10_Wdown_rel_drift']:.4f} | "
        f"base={base_ppls['wt2_ppl']:.2f} (C4={base_ppls['c4_ppl']:.2f}, Code={base_ppls['code_ppl']:.2f}) | "
        f"1FFN={runs['joined_ffn']['wt2_ppl']:.2f} ({runs['joined_ffn']['delta_wt2_pct']:+.1f}%) | "
        f"Shared30={runs['shared_svd_k30']['wt2_ppl']:.2f} ({runs['shared_svd_k30']['delta_wt2_pct']:+.1f}%)"
        + (f" | Direct30={runs['direct_svd_k30']['wt2_ppl']:.1f}" if include_direct_svd else "")
        + (f" | GPTQ20={runs['gptq_k20']['wt2_ppl']:.2f}" if include_gptq else ""),
        flush=True,
    )
    if include_perm_test:
        pc = runs["permuted_alignment_check"]
        print(
            f"    [Alignment check @ {label}] perm_wCos={pc['permuted_weight_cos']:.5f} "
            f"fNN={pc['permuted_func_nn']:.4f} | perm_base={pc['permuted_baseline_wt2_ppl']:.2f} | "
            f"perm_naive30={pc['permuted_shared_svd_k30_wt2_ppl']:.1f} -> "
            f"perm_align30={pc['permuted_permuted_aligned_shared_svd_k30_wt2_ppl']:.2f} ({pc['recovery_factor']:.1f}x recovery)",
            flush=True,
        )

    return {
        "label": label,
        "geometry": geom,
        "runs": runs,
    }


@torch.no_grad()
def break_symmetry_(model: nn.Module, noise_std_frac: float = 0.03, seed: int = 42) -> None:
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    for _, _, blk, _ in get_moe_layers(model):
        for p in (blk.experts.gate_up_proj, blk.experts.down_proj):
            sd_p = float(p.float().std().item())
            p.add_(
                (
                    torch.randn(p.shape, generator=g, dtype=torch.float32)
                    * (float(noise_std_frac) * sd_p)
                ).to(p.dtype)
            )


@torch.no_grad()
def mean_weight_cosine(state_dict_cpu: dict[str, torch.Tensor]) -> float:
    cos_v: list[float] = []
    layer_ids = sorted(
        int(k.split(".")[2])
        for k in state_dict_cpu.keys()
        if k.startswith("model.layers.") and k.endswith(".block_sparse_moe.experts.down_proj")
    )
    if not layer_ids:
        layer_ids = sorted(
            int(k.split(".")[2])
            for k in state_dict_cpu.keys()
            if k.startswith("model.layers.") and k.endswith(".mlp.experts.down_proj")
        )
    prefix_key = (
        "block_sparse_moe"
        if f"model.layers.{layer_ids[0]}.block_sparse_moe.experts.down_proj" in state_dict_cpu
        else "mlp"
    )
    for l_idx in layer_ids[::5]:
        gu = state_dict_cpu[f"model.layers.{l_idx}.{prefix_key}.experts.gate_up_proj"].float()
        dn = state_dict_cpu[f"model.layers.{l_idx}.{prefix_key}.experts.down_proj"].float()
        e_cnt = dn.shape[0]
        flat = torch.cat([gu.reshape(e_cnt, -1), dn.reshape(e_cnt, -1)], dim=1)
        fn = F.normalize(flat, dim=1)
        sim = fn @ fn.T
        off = ~torch.eye(e_cnt, dtype=torch.bool)
        cos_v.append(float(sim[off].mean().item()))
    return float(np.mean(cos_v))


def _build_balanced_train_ids(
    domain_chunks: dict[str, torch.Tensor], per_domain: int = 16
) -> torch.Tensor:
    keys = ["wikitext_train", "c4_web", "mbpp_code", "arc_science"]
    return torch.cat([domain_chunks[k][:per_domain] for k in keys], dim=0).contiguous()


MILESTONES: list[tuple[str, float, float, int, bool]] = [
    ("ck1_cos75", 0.75, 0.03, 30, False),
    ("ck2_cos50", 0.50, 0.03, 35, True),
    ("ck3_cos30", 0.30, 0.03, 35, True),
    ("ck4_cos16", 0.16, 0.04, 40, True),
    ("ck5_cos08", 0.08, 0.04, 40, False),
]


def run_kl_ce_sweep(
    milestones: list[tuple[str, float, float, int, bool]] = MILESTONES,
    include_dense_r0: bool = True,
    explore_lr: float = 5.5e-3,
    explore_div_eta: float = 0.020,
    polish_lr: float = 3.5e-3,
    kl_weight: float = 0.65,
    inv_cov_gamma: float = 12.0,
    router_temp: float = 4.0,
    switch_aux_coef: float = 0.02,
    seed: int = 17,
    device: str = "cuda",
    out_path=None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_path = (
        Path(out_path) if out_path is not None else CACHE_DIR / "upcycling" / "kl_ce_curve.json"
    )

    print("\n" + "=" * 92, flush=True)
    print(
        "KL+CE upcycling sweep",
        flush=True,
    )
    print("=" * 92, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(SMOLLM2_8X135M_ID, clean_up_tokenization_spaces=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    datasets = load_upcycling_datasets(
        tokenizer, wt2_eval_chunks=48, ood_eval_chunks=24, cal_chunks=24
    )
    ridge_train_ids = _build_balanced_train_ids(
        datasets["train_domains"], per_domain=16
    )  # 64 chunks = 16,384 train tokens

    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": SMOLLM2_8X135M_ID,
        "protocol": {
            "method": "clustered_wsd_routed_ridge_kl_ce",
            "wt2_test_chunks": int(datasets["wt2_test"].shape[0]),
            "c4_ood_chunks": int(datasets["c4_ood"].shape[0]),
            "code_ood_chunks": int(datasets["code_ood"].shape[0]),
            "cal_chunks": int(datasets["cal_ids"].shape[0]),
            "ridge_train_chunks": int(ridge_train_ids.shape[0]),
            "explore_lr": float(explore_lr),
            "explore_div_eta": float(explore_div_eta),
            "polish_lr": float(polish_lr),
            "kl_weight": float(kl_weight),
            "router_temp": float(router_temp),
            "switch_aux_coef": float(switch_aux_coef),
            "seed": int(seed),
        },
        "checkpoints": [],
    }

    def _save() -> None:
        payload["elapsed_total_s"] = round(time.perf_counter() - t0, 1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    base_m = AutoModelForCausalLM.from_pretrained(
        SMOLLM2_8X135M_ID, dtype=torch.bfloat16, use_kernels=False
    )
    base_sd = {k: v.detach().cpu().clone() for k, v in base_m.state_dict().items()}
    del base_m
    cleanup_gpu()

    teacher_top64 = teacher_topk_cache(
        base_sd, datasets["train_domains"], topk=64, batch_size=8, device=device
    )

    # Checkpoint 0: Exact Dense Parent Reference
    if include_dense_r0:
        ev0 = evaluate_checkpoint(
            label="ck0_dense_clone",
            state_dict_cpu=base_sd,
            datasets=datasets,
            include_direct_svd=True,
            include_gptq=True,
            include_perm_test=False,
            eval_ood_on_compressed=True,
            device=device,
        )
        payload["checkpoints"].append(
            {
                "target_wcos": 1.0,
                "explore_steps_cum": 0,
                "polish_steps": 0,
                "ridge_info": None,
                "train_log": {"steps": 0, "tokens_trained": 0},
                **ev0,
            }
        )
        _save()

    # Initialize trunk with mild 3% symmetry break + balanced spherical k-means clustered routers on train_domains
    print(
        "\n>>> Initializing Clustered Routers on train_domains (spherical k-means, 16,384 tokens) <<<",
        flush=True,
    )
    trunk_m = AutoModelForCausalLM.from_pretrained(
        SMOLLM2_8X135M_ID, dtype=torch.bfloat16, use_kernels=False
    )
    trunk_m.load_state_dict(base_sd, strict=True)
    break_symmetry_(trunk_m, noise_std_frac=0.03, seed=seed + 101)
    init_ridge = routed_ridge_refit_(
        trunk_m,
        parent_sd_cpu=base_sd,
        train_ids=ridge_train_ids,
        fit_routers=True,
        router_temp=router_temp,
        ridge_damp=0.10,
        batch_size=8,
        return_inv_cov_filters=True,
        inv_cov_gamma=inv_cov_gamma,
        seed=seed,
        device=device,
    )
    inv_cov_filters = init_ridge.pop("inv_cov_filters")
    payload["protocol"]["inv_cov_gamma"] = float(inv_cov_gamma)
    payload["protocol"]["init_ridge"] = init_ridge
    trunk_sd = {k: v.detach().cpu().clone() for k, v in trunk_m.state_dict().items()}
    del trunk_m
    gc.collect()
    cleanup_gpu()

    explore_steps_cum = 0
    chunk_idx = 0

    for m_idx, (label, target_cos, rdamp, p_steps, do_perm) in enumerate(milestones):
        cur_cos = mean_weight_cosine(trunk_sd)
        print(
            f"\n>>> [{m_idx + 1}/{len(milestones)}] Advancing Trunk to {label} "
            f"(cur_cos={cur_cos:.4f} -> target<={target_cos:.2f}) <<<",
            flush=True,
        )

        explore_logs: list[dict[str, Any]] = []
        max_explore_this_stage = 80
        steps_this_stage = 0
        while cur_cos > target_cos + 0.015 and steps_this_stage < max_explore_this_stage:
            step_burst = 10
            m_tr = AutoModelForCausalLM.from_pretrained(
                SMOLLM2_8X135M_ID, dtype=torch.bfloat16, use_kernels=False
            )
            m_tr.load_state_dict(trunk_sd, strict=True)
            tlog = train_kl_ce(
                m_tr,
                domain_chunks=datasets["train_domains"],
                steps=step_burst,
                lr_experts=explore_lr,
                lr_router=explore_lr * 1.5,
                warmup_steps=1,
                min_lr_ratio=0.85,
                switch_aux_coef=switch_aux_coef,
                domain_guide_coef=0.0,
                teacher_top64=teacher_top64,
                kl_weight=kl_weight,
                decoupled_div_eta=explore_div_eta,
                inv_cov_filters=inv_cov_filters,
                ortho_div_cos_floor=max(0.03, target_cos - 0.02),
                relative_step_scale=True,
                fused_layerwise_step=True,
                eval_ppl_chunks=datasets["wt2_test"][:24],
                log_every=step_burst,
                seed=seed + 31 * chunk_idx,
                device=device,
            )
            trunk_sd = {k: v.detach().cpu().clone() for k, v in m_tr.state_dict().items()}
            del m_tr
            gc.collect()
            cleanup_gpu()

            explore_steps_cum += step_burst
            steps_this_stage += step_burst
            chunk_idx += 1
            cur_cos = mean_weight_cosine(trunk_sd)
            explore_logs.append(tlog["history"][-1] if tlog["history"] else {})
            print(
                f"    [trunk {label}] cum_explore={explore_steps_cum} cos={cur_cos:.4f} (target<={target_cos:.2f})",
                flush=True,
            )

        # Fork snapshot -> Sequential Routed Layerwise Ridge Heal (strictly on train_domains)
        print(f"\n>>> Routed Layerwise Ridge Heal + End-to-End Polish for {label} <<<", flush=True)
        m_heal = AutoModelForCausalLM.from_pretrained(
            SMOLLM2_8X135M_ID, dtype=torch.bfloat16, use_kernels=False
        )
        m_heal.load_state_dict(trunk_sd, strict=True)
        ridge_info = routed_ridge_refit_(
            m_heal,
            parent_sd_cpu=base_sd,
            train_ids=ridge_train_ids,
            fit_routers=False,  # preserve the trunk's learned clustered routers
            router_temp=router_temp,
            ridge_damp=rdamp,
            batch_size=8,
            seed=seed + m_idx,
            device=device,
        )

        # Quick diagnostic PPL right after sequential ridge heal (before end-to-end polish)
        m_heal.eval().to(device)
        ppl_post_ridge = float(
            evaluate_perplexity_generic(
                m_heal, datasets["wt2_test"][:24], device=device, batch_size=4
            )
        )
        m_heal.to("cpu")
        cleanup_gpu()
        ridge_info["post_ridge_wt2_24ch_ppl"] = round(ppl_post_ridge, 3)
        print(f"    [{label}] Post-Ridge WT2_24ch PPL = {ppl_post_ridge:.2f}", flush=True)

        # End-to-end multi-domain fine-tuning polish (all experts + routers, pure 0.35 CE + 0.65 KL)
        polish_log = train_kl_ce(
            m_heal,
            domain_chunks=datasets["train_domains"],
            steps=p_steps,
            lr_experts=polish_lr,
            lr_router=polish_lr * 1.5,
            warmup_steps=max(3, p_steps // 10),
            min_lr_ratio=0.10,
            switch_aux_coef=switch_aux_coef,
            domain_guide_coef=0.0,
            teacher_top64=teacher_top64,
            kl_weight=kl_weight,
            decoupled_div_eta=0.0,
            relative_step_scale=True,
            fused_layerwise_step=True,
            eval_ppl_chunks=datasets["wt2_test"][:24],
            log_every=max(15, p_steps // 2),
            seed=seed + 500 + m_idx,
            device=device,
        )

        sd_fin = {k: v.detach().cpu().clone() for k, v in m_heal.state_dict().items()}
        del m_heal
        gc.collect()
        cleanup_gpu()

        ev = evaluate_checkpoint(
            label=label,
            state_dict_cpu=sd_fin,
            datasets=datasets,
            include_direct_svd=True,
            include_gptq=True,
            include_perm_test=do_perm,
            eval_ood_on_compressed=True,
            device=device,
        )
        del sd_fin
        gc.collect()

        payload["checkpoints"].append(
            {
                "target_wcos": float(target_cos),
                "explore_steps_cum": int(explore_steps_cum),
                "polish_steps": int(p_steps),
                "ridge_info": ridge_info,
                "explore_tail_log": explore_logs[-1] if explore_logs else {},
                "polish_log": polish_log,
                **ev,
            }
        )
        _save()

    # Print crisp phase-transition summary table
    print("\n" + "=" * 126, flush=True)
    print(
        "KL+CE upcycling sweep: summary",
        flush=True,
    )
    print("=" * 126, flush=True)
    print(
        f"{'Label':16s} | {'wCos':6s} | {'relD':5s} | {'fNN':6s} | {'top10D':6s} | "
        f"{'Base':6s} (C4/Code)    | {'1FFN':7s} ({'d%':6s}) | {'Shared30':8s} ({'d%':7s}) | {'Dir30':8s} | {'GPTQ20':6s}",
        flush=True,
    )
    print("-" * 126, flush=True)
    for ck in payload["checkpoints"]:
        g = ck["geometry"]
        rn = ck["runs"]
        b = rn["baseline"]
        j = rn["joined_ffn"]
        m30 = rn["shared_svd_k30"]
        print(
            f"{ck['label']:16s} | {g['weight_cos']:6.4f} | {g['rel_delta']:5.3f} | "
            f"{g['func_nn']:6.4f} | {g['top10_Wdown_rel_drift']:6.3f} | "
            f"{b['wt2_ppl']:6.2f} ({b['c4_ppl']:5.1f}/{b['code_ppl']:4.2f}) | "
            f"{j['wt2_ppl']:7.2f} ({j['delta_wt2_pct']:+5.1f}%) | "
            f"{m30['wt2_ppl']:8.2f} ({m30['delta_wt2_pct']:+6.1f}%) | "
            f"{rn['direct_svd_k30']['wt2_ppl']:8.1f} | {rn['gptq_k20']['wt2_ppl']:6.2f}",
            flush=True,
        )
    print(f"\nSaved -> {out_path} ({payload['elapsed_total_s']}s)", flush=True)
    return payload
