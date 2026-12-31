"""Model-agnostic MoE utilities for SmolLM2-360M-MoE, Phi-tiny-MoE and SmolLM2-8x135M: locating
MoE blocks, extracting expert weights, layer-streamed evaluation, calibration statistics and
weight-spectrum profiles (Tables 3 and B.3)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from moe_ortho.common import module_storage_stats
from moe_ortho.linalg import winsorize


def get_moe_layers(model: nn.Module) -> list[tuple[int, nn.Module, nn.Module, nn.Module]]:
    """Return list of (layer_idx, decoder_layer, moe_block, router_module) for all MoE layers.

    Supports GraniteMoe (`block_sparse_moe` + `router`), Qwen2Moe (`mlp` + `gate`, skipping
    dense `mlp_only_layers`), Mixtral (`mlp` + `gate`), and Phimoe (`mlp` + `router`).
    """
    moe_layers: list[tuple[int, nn.Module, nn.Module, nn.Module]] = []
    layers = model.model.layers
    for idx, layer in enumerate(layers):
        blk = getattr(layer, "block_sparse_moe", None)
        if blk is None or not hasattr(blk, "experts"):
            blk = getattr(layer, "mlp", None)
        if blk is None or not hasattr(blk, "experts"):
            continue
        router = getattr(blk, "router", None)
        if router is None:
            router = getattr(blk, "gate", None)
        if router is None:
            raise AttributeError(f"MoE block at layer {idx} has neither `.router` nor `.gate`")
        moe_layers.append((idx, layer, blk, router))
    return moe_layers


def extract_generic_expert_weights(
    experts_module: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract (W_gate, W_up, W_down) from any supported SwiGLU MoE experts module.

    Supports:
      1. Transformers v5 3D fused `gate_up_proj` [E, 2*d_ff, d_model] + `down_proj` [E, d_model, d_ff]
         (GraniteMoeExperts, Qwen2MoeExperts, MixtralExperts, PhimoeExperts).
      2. Legacy `nn.ModuleList` of SwiGLU experts with (`gate_proj`/`up_proj`/`down_proj`)
         or (`w1`/`w3`/`w2`).

    Returns:
      w_gate: [E, d_ff, d_model]
      w_up:   [E, d_ff, d_model]
      w_down: [E, d_model, d_ff]
    """
    if hasattr(experts_module, "gate_up_proj") and hasattr(experts_module, "down_proj"):
        gate_up = experts_module.gate_up_proj.detach()
        d_ff = gate_up.shape[1] // 2
        w_gate = gate_up[:, :d_ff, :].contiguous()
        w_up = gate_up[:, d_ff:, :].contiguous()
        w_down = experts_module.down_proj.detach().contiguous()
        return w_gate, w_up, w_down

    if isinstance(experts_module, (nn.ModuleList, list, tuple)):
        gates, ups, downs = [], [], []
        for exp in experts_module:
            if hasattr(exp, "gate_proj") and hasattr(exp, "up_proj") and hasattr(exp, "down_proj"):
                gates.append(exp.gate_proj.weight.detach())
                ups.append(exp.up_proj.weight.detach())
                downs.append(exp.down_proj.weight.detach())
            elif hasattr(exp, "w1") and hasattr(exp, "w3") and hasattr(exp, "w2"):
                gates.append(exp.w1.weight.detach())
                ups.append(exp.w3.weight.detach())
                downs.append(exp.w2.weight.detach())
            else:
                raise AttributeError(f"Unsupported expert submodule type: {type(exp)}")
        return (
            torch.stack(gates, dim=0).contiguous(),
            torch.stack(ups, dim=0).contiguous(),
            torch.stack(downs, dim=0).contiguous(),
        )

    raise AttributeError(f"Unsupported experts_module type: {type(experts_module)}")


def get_moe_dims(model: nn.Module) -> tuple[int, int, int, int]:
    """Return (num_moe_layers, num_experts, hidden_size, moe_intermediate_size)."""
    moe_layers = get_moe_layers(model)
    if not moe_layers:
        raise ValueError("Model contains no MoE layers with `.experts`")
    _, _, blk, _ = moe_layers[0]
    exp = blk.experts
    if hasattr(exp, "gate_up_proj"):
        e_cnt, two_dff, d_model = exp.gate_up_proj.shape
        return len(moe_layers), int(e_cnt), int(d_model), int(two_dff // 2)
    if (
        hasattr(exp, "num_experts")
        and hasattr(exp, "hidden_size")
        and hasattr(exp, "intermediate_size")
    ):
        return (
            len(moe_layers),
            int(exp.num_experts),
            int(exp.hidden_size),
            int(exp.intermediate_size),
        )
    wg, _, _ = extract_generic_expert_weights(exp)
    return len(moe_layers), int(wg.shape[0]), int(wg.shape[2]), int(wg.shape[1])


def measure_generic_model_memory(model: nn.Module) -> dict[str, Any]:
    """Exact tensor byte accounting across total model vs routed MoE `.experts` submodules."""
    total_params, total_bytes = module_storage_stats(model)
    expert_params = 0
    expert_bytes = 0
    for _, _, blk, _ in get_moe_layers(model):
        ep, eb = module_storage_stats(blk.experts)
        expert_params += ep
        expert_bytes += eb
    non_expert_bytes = total_bytes - expert_bytes
    return {
        "total_params": int(total_params),
        "total_bytes": int(total_bytes),
        "total_mb": round(total_bytes / 1e6, 3),
        "expert_params": int(expert_params),
        "expert_bytes": int(expert_bytes),
        "expert_mb": round(expert_bytes / 1e6, 3),
        "non_expert_bytes": int(non_expert_bytes),
        "non_expert_mb": round(non_expert_bytes / 1e6, 3),
    }


def _build_model_causal_masks(
    model: nn.Module,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
) -> Any:
    """Build exact attention mask(s) matching Qwen2Moe, Mixtral, Phimoe, and GraniteMoe."""
    cfg = model.config
    mask_kwargs = {
        "config": cfg,
        "inputs_embeds": inputs_embeds,
        "attention_mask": None,
        "cache": None,
        "position_ids": position_ids,
    }
    if hasattr(cfg, "layer_types") and cfg.layer_types is not None:
        masks: dict[str, Any] = {"full_attention": create_causal_mask(**mask_kwargs)}
        if "sliding_attention" in cfg.layer_types:
            masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        return masks
    sw = getattr(cfg, "sliding_window", None)
    if sw is not None and int(sw) > 0:
        return create_sliding_window_causal_mask(**mask_kwargs)
    return create_causal_mask(**mask_kwargs)


def _select_layer_mask(model: nn.Module, mask_obj: Any, layer_idx: int) -> Any:
    if isinstance(mask_obj, dict):
        lt = model.config.layer_types[layer_idx]
        return mask_obj[lt]
    return mask_obj


@torch.no_grad()
def layer_streamed_hidden_states(
    model: nn.Module,
    input_ids: torch.Tensor,
    device: str = "cuda",
    micro_batch: int = 4,
) -> torch.Tensor:
    """Exact layer-streamed transformer forward returning final normalized hidden states on CPU.

    Streams one decoder layer onto `device` at a time across all chunks in `input_ids`,
    keeping peak VRAM below ~1.2 GB even for 3.8B (7.5 GB bf16) models.
    """
    model.eval()
    m = model.model
    n_seq, seq_len = input_ids.shape
    emb_mult = float(getattr(model.config, "embedding_multiplier", 1.0) or 1.0)

    # Embed all chunks once (tiny: e.g. 16 x 256 x 4096 bf16 = 33.5 MB)
    m.embed_tokens.to(device)
    hidden_parts = []
    for s in range(0, n_seq, micro_batch):
        e = min(s + micro_batch, n_seq)
        h = m.embed_tokens(input_ids[s:e].to(device))
        if emb_mult != 1.0:
            h = h * emb_mult
        hidden_parts.append(h.cpu())
    m.embed_tokens.to("cpu")
    hidden_cpu = torch.cat(hidden_parts, dim=0)

    pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    m.rotary_emb.to(device)
    sample_h = hidden_cpu[: min(micro_batch, n_seq)].to(device)
    cos_1, sin_1 = m.rotary_emb(sample_h[:1], position_ids=pos_ids)
    m.rotary_emb.to("cpu")

    # Stream each layer once across all chunks
    for layer_idx, layer in enumerate(m.layers):
        layer.to(device)
        next_parts = []
        for s in range(0, n_seq, micro_batch):
            e = min(s + micro_batch, n_seq)
            h_b = hidden_cpu[s:e].to(device)
            bsz = h_b.shape[0]
            mask_obj = _build_model_causal_masks(model, h_b, pos_ids)
            layer_mask = _select_layer_mask(model, mask_obj, layer_idx)
            pos_emb = (cos_1.expand(bsz, -1, -1), sin_1.expand(bsz, -1, -1))
            out = layer(
                h_b,
                attention_mask=layer_mask,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
                use_cache=False,
            )
            if isinstance(out, tuple):
                out = out[0]
            next_parts.append(out.cpu())
        layer.to("cpu")
        hidden_cpu = torch.cat(next_parts, dim=0)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Final norm
    m.norm.to(device)
    normed_parts = []
    for s in range(0, n_seq, micro_batch):
        e = min(s + micro_batch, n_seq)
        normed_parts.append(m.norm(hidden_cpu[s:e].to(device)).cpu())
    m.norm.to("cpu")
    return torch.cat(normed_parts, dim=0)


@torch.no_grad()
def evaluate_perplexity_generic(
    model: nn.Module,
    ppl_chunks: torch.Tensor,
    device: str = "cuda",
    batch_size: int = 4,
    layer_streamed: bool = False,
) -> float:
    """Compute held-out perplexity, either GPU-resident or memory-safe layer-streamed."""
    model.eval()
    if not layer_streamed:
        total_nll = 0.0
        total_tokens = 0
        for s in range(0, ppl_chunks.shape[0], batch_size):
            batch = ppl_chunks[s : s + batch_size].to(device)
            logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            targets = batch[:, 1:]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum"
            )
            total_nll += float(loss.item())
            total_tokens += int(targets.numel())
        return math.exp(total_nll / max(total_tokens, 1))

    normed_cpu = layer_streamed_hidden_states(
        model, ppl_chunks, device=device, micro_batch=batch_size
    )
    logits_scaling = float(getattr(model.config, "logits_scaling", 1.0) or 1.0)
    model.lm_head.to(device)
    total_nll = 0.0
    total_tokens = 0
    for s in range(0, ppl_chunks.shape[0], batch_size):
        e = min(s + batch_size, ppl_chunks.shape[0])
        h_slice = normed_cpu[s:e, :-1, :].to(device)
        logits = model.lm_head(h_slice).float()
        if logits_scaling != 1.0:
            logits = logits / logits_scaling
        targets = ppl_chunks[s:e, 1:].to(device)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum"
        )
        total_nll += float(loss.item())
        total_tokens += int(targets.numel())
    model.lm_head.to("cpu")
    return math.exp(total_nll / max(total_tokens, 1))


def _coprime_sample_stride(total_tokens: int, desired_samples: int, seq_len: int) -> int:
    """Pick a stride near total_tokens // desired_samples that does not divide seq_len
    (preventing position-0 BOS sink oversampling).
    """
    step = max(1, total_tokens // max(desired_samples, 1))
    if seq_len > 1 and math.gcd(step, seq_len) > 1:
        for delta in (1, -1, 3, -3, 5, -5):
            cand = step + delta
            if cand >= 1 and math.gcd(cand, seq_len) == 1:
                return cand
    return step


@torch.no_grad()
def collect_generic_calibration(
    model: nn.Module,
    cal_input_ids: torch.Tensor,
    device: str = "cuda",
    sample_tokens_per_layer: int = 512,
    micro_batch: int = 4,
    layer_streamed: bool = False,
    winsor_mult: float = 5.0,
) -> dict[str, Any]:
    """Collect per-layer MoE calibration statistics cleanly for any supported MoE architecture."""
    model.eval()
    moe_layers = get_moe_layers(model)
    num_moe_layers, num_experts, hidden_size, moe_d_ff = get_moe_dims(model)
    n_chunks, seq_len = cal_input_ids.shape
    total_cal_tokens = n_chunks * seq_len
    sample_step = _coprime_sample_stride(total_cal_tokens, sample_tokens_per_layer, seq_len)

    if not layer_streamed:
        router_counts = {
            idx: torch.zeros(num_experts, dtype=torch.float64) for idx, _, _, _ in moe_layers
        }
        router_w_sum = {
            idx: torch.zeros(num_experts, dtype=torch.float64) for idx, _, _, _ in moe_layers
        }
        input_cov = {
            idx: torch.zeros(hidden_size, hidden_size, dtype=torch.float64)
            for idx, _, _, _ in moe_layers
        }
        input_cov_win = {
            idx: torch.zeros(hidden_size, hidden_size, dtype=torch.float64)
            for idx, _, _, _ in moe_layers
        }
        tok_norms_all: dict[int, list[torch.Tensor]] = {idx: [] for idx, _, _, _ in moe_layers}
        tot_tok = {idx: 0 for idx, _, _, _ in moe_layers}
        s_in: dict[int, list[torch.Tensor]] = {idx: [] for idx, _, _, _ in moe_layers}
        s_idx: dict[int, list[torch.Tensor]] = {idx: [] for idx, _, _, _ in moe_layers}
        s_w: dict[int, list[torch.Tensor]] = {idx: [] for idx, _, _, _ in moe_layers}

        hooks = []

        def make_hook(l_idx: int, router_mod: nn.Module):
            def pre_hook(module, args):
                x = args[0].reshape(-1, hidden_size)
                n_tok = x.shape[0]
                xf = x.float()
                norms = xf.norm(dim=-1)
                tok_norms_all[l_idx].append(norms.cpu())
                input_cov[l_idx] += (xf.T @ xf).cpu().double()
                xw = winsorize(xf, mult=winsor_mult)
                input_cov_win[l_idx] += (xw.T @ xw).cpu().double()

                _, top_k_w, top_k_idx = router_mod(x)
                flat_idx = top_k_idx.reshape(-1).cpu().long()
                flat_w = top_k_w.float().reshape(-1).cpu().double()
                router_counts[l_idx].index_add_(0, flat_idx, torch.ones_like(flat_w))
                router_w_sum[l_idx].index_add_(0, flat_idx, flat_w)

                offset = tot_tok[l_idx]
                positions = [
                    p - offset for p in range(offset, offset + n_tok) if p % sample_step == 0
                ]
                if positions:
                    pos_t = torch.tensor(positions, device=x.device, dtype=torch.long)
                    s_in[l_idx].append(x[pos_t].to(torch.bfloat16).cpu())
                    s_idx[l_idx].append(top_k_idx[pos_t].to(torch.int16).cpu())
                    s_w[l_idx].append(top_k_w[pos_t].to(torch.bfloat16).cpu())
                tot_tok[l_idx] += n_tok

            return pre_hook

        for l_idx, _, blk, router_mod in moe_layers:
            hooks.append(blk.register_forward_pre_hook(make_hook(l_idx, router_mod)))

        try:
            for s in range(0, n_chunks, micro_batch):
                batch = cal_input_ids[s : s + micro_batch].to(device)
                model(input_ids=batch, use_cache=False)
        finally:
            for h in hooks:
                h.remove()

        layers_by_idx: dict[int, dict[str, Any]] = {}
        for l_idx, _, _, _ in moe_layers:
            n = max(tot_tok[l_idx], 1)
            norms_cat = torch.cat(tok_norms_all[l_idx], dim=0)
            layers_by_idx[l_idx] = {
                "router_counts": router_counts[l_idx].float(),
                "router_weight_sum": router_w_sum[l_idx].float(),
                "input_cov": (input_cov_win[l_idx] / n).float(),
                "input_cov_raw": (input_cov[l_idx] / n).float(),
                "sample_inputs": torch.cat(s_in[l_idx], dim=0)[
                    :sample_tokens_per_layer
                ].contiguous(),
                "sample_topk_index": torch.cat(s_idx[l_idx], dim=0)[
                    :sample_tokens_per_layer
                ].contiguous(),
                "sample_topk_weights": torch.cat(s_w[l_idx], dim=0)[
                    :sample_tokens_per_layer
                ].contiguous(),
                "act_norm_sq": float(norms_cat.pow(2).mean().item()),
                "act_max_over_med": float(
                    (norms_cat.max() / norms_cat.median().clamp(min=1e-6)).item()
                ),
            }
        return {
            "num_moe_layers": num_moe_layers,
            "num_experts": num_experts,
            "hidden_size": hidden_size,
            "intermediate_size": moe_d_ff,
            "cal_input_ids": cal_input_ids.cpu(),
            "layers_by_idx": layers_by_idx,
        }

    # Layer-streamed calibration for huge models (Phi-tiny-MoE 3.8B)
    m = model.model
    emb_mult = float(getattr(model.config, "embedding_multiplier", 1.0) or 1.0)
    m.embed_tokens.to(device)
    hidden_parts = []
    for s in range(0, n_chunks, micro_batch):
        e = min(s + micro_batch, n_chunks)
        h = m.embed_tokens(cal_input_ids[s:e].to(device))
        if emb_mult != 1.0:
            h = h * emb_mult
        hidden_parts.append(h.cpu())
    m.embed_tokens.to("cpu")
    hidden_cpu = torch.cat(hidden_parts, dim=0)

    pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    m.rotary_emb.to(device)
    cos_1, sin_1 = m.rotary_emb(hidden_cpu[:1].to(device), position_ids=pos_ids)
    m.rotary_emb.to("cpu")

    moe_map = {idx: (blk, router) for idx, _, blk, router in moe_layers}
    layers_by_idx = {}

    for layer_idx, layer in enumerate(m.layers):
        layer.to(device)
        if layer_idx not in moe_map:
            next_parts = []
            for s in range(0, n_chunks, micro_batch):
                e = min(s + micro_batch, n_chunks)
                h_b = hidden_cpu[s:e].to(device)
                bsz = h_b.shape[0]
                mask_obj = _build_model_causal_masks(model, h_b, pos_ids)
                layer_mask = _select_layer_mask(model, mask_obj, layer_idx)
                pos_emb = (cos_1.expand(bsz, -1, -1), sin_1.expand(bsz, -1, -1))
                out = layer(
                    h_b,
                    attention_mask=layer_mask,
                    position_ids=pos_ids,
                    position_embeddings=pos_emb,
                    use_cache=False,
                )
                if isinstance(out, tuple):
                    out = out[0]
                next_parts.append(out.cpu())
            layer.to("cpu")
            hidden_cpu = torch.cat(next_parts, dim=0)
            continue

        blk, router_mod = moe_map[layer_idx]
        res_mult = float(getattr(layer, "residual_multiplier", 1.0) or 1.0)
        rc = torch.zeros(num_experts, dtype=torch.float64)
        rw = torch.zeros(num_experts, dtype=torch.float64)
        cov_raw = torch.zeros(hidden_size, hidden_size, dtype=torch.float64)
        cov_win = torch.zeros(hidden_size, hidden_size, dtype=torch.float64)
        norms_parts = []
        s_in_l, s_idx_l, s_w_l = [], [], []
        tot_t = 0
        next_parts = []

        for s in range(0, n_chunks, micro_batch):
            e = min(s + micro_batch, n_chunks)
            h_b = hidden_cpu[s:e].to(device)
            bsz = h_b.shape[0]
            mask_obj = _build_model_causal_masks(model, h_b, pos_ids)
            layer_mask = _select_layer_mask(model, mask_obj, layer_idx)
            pos_emb = (cos_1.expand(bsz, -1, -1), sin_1.expand(bsz, -1, -1))

            residual = h_b
            normed = layer.input_layernorm(h_b)
            attn_out, _ = layer.self_attn(
                hidden_states=normed,
                attention_mask=layer_mask,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
                use_cache=False,
            )
            h_post = residual + attn_out * res_mult
            x_moe = layer.post_attention_layernorm(h_post)
            x_flat = x_moe.reshape(-1, hidden_size)
            n_tok = x_flat.shape[0]
            xf = x_flat.float()
            norms_parts.append(xf.norm(dim=-1).cpu())
            cov_raw += (xf.T @ xf).cpu().double()
            xw = winsorize(xf, mult=winsor_mult)
            cov_win += (xw.T @ xw).cpu().double()

            _, top_k_w, top_k_idx = router_mod(x_flat)
            flat_idx = top_k_idx.reshape(-1).cpu().long()
            flat_w = top_k_w.float().reshape(-1).cpu().double()
            rc.index_add_(0, flat_idx, torch.ones_like(flat_w))
            rw.index_add_(0, flat_idx, flat_w)

            positions = [p - tot_t for p in range(tot_t, tot_t + n_tok) if p % sample_step == 0]
            if positions:
                pos_t = torch.tensor(positions, device=device, dtype=torch.long)
                s_in_l.append(x_flat[pos_t].to(torch.bfloat16).cpu())
                s_idx_l.append(top_k_idx[pos_t].to(torch.int16).cpu())
                s_w_l.append(top_k_w[pos_t].to(torch.bfloat16).cpu())
            tot_t += n_tok

            moe_out = blk(x_moe)
            next_parts.append((h_post + moe_out * res_mult).cpu())

        layer.to("cpu")
        hidden_cpu = torch.cat(next_parts, dim=0)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        norms_cat = torch.cat(norms_parts, dim=0)
        layers_by_idx[layer_idx] = {
            "router_counts": rc.float(),
            "router_weight_sum": rw.float(),
            "input_cov": (cov_win / max(tot_t, 1)).float(),
            "input_cov_raw": (cov_raw / max(tot_t, 1)).float(),
            "sample_inputs": torch.cat(s_in_l, dim=0)[:sample_tokens_per_layer].contiguous(),
            "sample_topk_index": torch.cat(s_idx_l, dim=0)[:sample_tokens_per_layer].contiguous(),
            "sample_topk_weights": torch.cat(s_w_l, dim=0)[:sample_tokens_per_layer].contiguous(),
            "act_norm_sq": float(norms_cat.pow(2).mean().item()),
            "act_max_over_med": float(
                (norms_cat.max() / norms_cat.median().clamp(min=1e-6)).item()
            ),
        }

    return {
        "num_moe_layers": num_moe_layers,
        "num_experts": num_experts,
        "hidden_size": hidden_size,
        "intermediate_size": moe_d_ff,
        "cal_input_ids": cal_input_ids.cpu(),
        "layers_by_idx": layers_by_idx,
    }


@torch.no_grad()
def profile_model_geometry(
    model: nn.Module,
    calibration: dict[str, Any] | None = None,
    compute_device: str = "cpu",
    max_func_samples: int = 128,
) -> dict[str, Any]:
    """Profile expert weight cosine, base delta, singular spectra, functional cosine,
    and massive activation ratios across all MoE layers.
    """
    dev = (
        compute_device
        if (compute_device.startswith("cuda") and torch.cuda.is_available())
        else "cpu"
    )
    moe_layers = get_moe_layers(model)
    cal_by_layer = calibration.get("layers_by_idx", {}) if calibration else {}

    per_layer: list[dict[str, Any]] = []
    pair_cos_list: list[float] = []
    rel_delta_list: list[float] = []
    sv_top10_list: list[float] = []
    sv_top25_list: list[float] = []
    sv_top50_list: list[float] = []
    eff_rank_list: list[float] = []
    delta_sv_top25_list: list[float] = []
    func_cos_mean_list: list[float] = []
    func_nn_cos_list: list[float] = []
    act_norm_sq_list: list[float] = []
    act_spike_ratio_list: list[float] = []
    hidden_norm_sq_list: list[float] = []
    hidden_spike_ratio_list: list[float] = []
    router_entropy_list: list[float] = []
    min_expert_share_list: list[float] = []

    for layer_idx, _, blk, _ in moe_layers:
        wg, wu, wd = extract_generic_expert_weights(blk.experts)
        wg_f = wg.float()
        wu_f = wu.float()
        wd_f = wd.float()
        e_cnt, d_ff, d_model = wg_f.shape

        # Pairwise weight cosine across flattened [W_gate, W_up, W_down^T]
        flat = torch.cat(
            [wg_f.reshape(e_cnt, -1), wu_f.reshape(e_cnt, -1), wd_f.reshape(e_cnt, -1)], dim=1
        )
        fn = F.normalize(flat, dim=1)
        sim = fn @ fn.T
        off_mask = ~torch.eye(e_cnt, dtype=torch.bool)
        p_cos = float(sim[off_mask].mean().item())
        pair_cos_list.append(p_cos)

        base_flat = flat.mean(dim=0, keepdim=True)
        rel_d = float(((flat - base_flat).norm() / flat.norm().clamp(min=1e-8)).item())
        rel_delta_list.append(rel_d)

        # Singular value spectrum on W_gate (and delta W_gate - mean)
        wg_dev = wg_f.to(dev)
        if d_ff <= d_model:
            gram = torch.bmm(wg_dev, wg_dev.transpose(1, 2))
            dg = wg_dev - wg_dev.mean(dim=0, keepdim=True)
            dgram = torch.bmm(dg, dg.transpose(1, 2))
        else:
            gram = torch.bmm(wg_dev.transpose(1, 2), wg_dev)
            dg = wg_dev - wg_dev.mean(dim=0, keepdim=True)
            dgram = torch.bmm(dg.transpose(1, 2), dg)

        evals = (
            torch.linalg.eigvalsh(gram).clamp(min=0.0).flip(dims=[-1])
        )  # descending [E, min_dim]
        min_dim = evals.shape[1]
        tot_e = evals.sum(dim=-1).clamp(min=1e-12)
        k10 = max(1, int(round(0.10 * min_dim)))
        k25 = max(1, int(round(0.25 * min_dim)))
        k50 = max(1, int(round(0.50 * min_dim)))
        sv10 = float((evals[:, :k10].sum(dim=-1) / tot_e).mean().item())
        sv25 = float((evals[:, :k25].sum(dim=-1) / tot_e).mean().item())
        sv50 = float((evals[:, :k50].sum(dim=-1) / tot_e).mean().item())
        p_sv = (evals / tot_e.unsqueeze(-1)).clamp(min=1e-12)
        eff_r = float((torch.exp(-(p_sv * p_sv.log()).sum(dim=-1)) / float(min_dim)).mean().item())

        devals = torch.linalg.eigvalsh(dgram).clamp(min=0.0).flip(dims=[-1])
        dtot = devals.sum(dim=-1).clamp(min=1e-12)
        dsv25 = float((devals[:, :k25].sum(dim=-1) / dtot).mean().item())

        sv_top10_list.append(sv10)
        sv_top25_list.append(sv25)
        sv_top50_list.append(sv50)
        eff_rank_list.append(eff_r)
        delta_sv_top25_list.append(dsv25)

        rec: dict[str, Any] = {
            "layer_idx": int(layer_idx),
            "pairwise_weight_cos": round(p_cos, 5),
            "rel_base_delta": round(rel_d, 5),
            "sv_top10": round(sv10, 4),
            "sv_top25": round(sv25, 4),
            "sv_top50": round(sv50, 4),
            "delta_sv_top25": round(dsv25, 4),
            "eff_rank_ratio": round(eff_r, 4),
        }

        cal_l = cal_by_layer.get(layer_idx)
        if cal_l is not None:
            rc = cal_l.get("router_counts")
            if rc is not None and float(rc.sum().item()) > 0:
                shares = rc.float() / rc.float().sum().clamp(min=1e-8)
                ent = float(
                    -(shares * shares.clamp(min=1e-12).log()).sum().item() / math.log(max(e_cnt, 2))
                )
                min_sh = float(shares.min().item())
                active_e = int((rc > 0).sum().item())
                router_entropy_list.append(ent)
                min_expert_share_list.append(min_sh)
                rec["router_entropy_norm"] = round(ent, 4)
                rec["min_expert_share"] = round(min_sh, 5)
                rec["active_experts"] = active_e

            if "act_norm_sq" in cal_l:
                act_norm_sq_list.append(float(cal_l["act_norm_sq"]))
                act_spike_ratio_list.append(float(cal_l["act_max_over_med"]))
                rec["act_norm_sq"] = round(float(cal_l["act_norm_sq"]), 3)
                rec["act_max_over_med"] = round(float(cal_l["act_max_over_med"]), 2)

            s_in = cal_l.get("sample_inputs")
            if s_in is not None and s_in.numel() > 0:
                x_p = s_in[:max_func_samples].to(device=dev, dtype=torch.float32)
                wg_d = wg_f.to(dev)
                wu_d = wu_f.to(dev)
                wd_d = wd_f.to(dev)
                gate_a = F.silu(torch.matmul(x_p.unsqueeze(0), wg_d.transpose(1, 2)))
                up_a = torch.matmul(x_p.unsqueeze(0), wu_d.transpose(1, 2))
                h_all = gate_a * up_a  # [E, N, d_ff]
                h_norms = h_all.norm(dim=-1)  # [E, N]
                h_sq_mean = float(h_norms.pow(2).mean().item())
                h_spike = float((h_norms.max() / h_norms.median().clamp(min=1e-6)).item())
                hidden_norm_sq_list.append(h_sq_mean)
                hidden_spike_ratio_list.append(h_spike)
                rec["hidden_norm_sq"] = round(h_sq_mean, 3)
                rec["hidden_max_over_med"] = round(h_spike, 2)

                y_all = torch.matmul(h_all, wd_d.transpose(1, 2))  # [E, N, d_model]
                y_flat = y_all.reshape(e_cnt, -1)
                y_n = F.normalize(y_flat, dim=1)
                f_sim = (y_n @ y_n.T).cpu()
                f_mean = float(f_sim[off_mask].mean().item())
                f_sim_no_diag = f_sim.masked_fill(torch.eye(e_cnt, dtype=torch.bool), -2.0)
                f_nn_med = float(f_sim_no_diag.max(dim=1).values.median().item())
                func_cos_mean_list.append(f_mean)
                func_nn_cos_list.append(f_nn_med)
                rec["func_out_cos_mean"] = round(f_mean, 4)
                rec["func_out_nn_cos_med"] = round(f_nn_med, 4)

        per_layer.append(rec)

    summary: dict[str, Any] = {
        "num_moe_layers": len(moe_layers),
        "pairwise_weight_cos_mean": round(float(np.mean(pair_cos_list)), 5),
        "pairwise_weight_cos_min": round(float(np.min(pair_cos_list)), 5),
        "pairwise_weight_cos_max": round(float(np.max(pair_cos_list)), 5),
        "rel_base_delta_mean": round(float(np.mean(rel_delta_list)), 5),
        "sv_top10_mean": round(float(np.mean(sv_top10_list)), 4),
        "sv_top25_mean": round(float(np.mean(sv_top25_list)), 4),
        "sv_top50_mean": round(float(np.mean(sv_top50_list)), 4),
        "delta_sv_top25_mean": round(float(np.mean(delta_sv_top25_list)), 4),
        "eff_rank_ratio_mean": round(float(np.mean(eff_rank_list)), 4),
    }
    if func_cos_mean_list:
        summary["func_out_cos_mean"] = round(float(np.mean(func_cos_mean_list)), 4)
        summary["func_out_nn_cos_med"] = round(float(np.median(func_nn_cos_list)), 4)
    if act_norm_sq_list:
        summary["act_norm_sq_max"] = round(float(np.max(act_norm_sq_list)), 3)
        summary["act_norm_sq_median"] = round(float(np.median(act_norm_sq_list)), 3)
        summary["act_max_over_med_peak"] = round(float(np.max(act_spike_ratio_list)), 2)
    if hidden_norm_sq_list:
        summary["hidden_norm_sq_max"] = round(float(np.max(hidden_norm_sq_list)), 3)
        summary["hidden_norm_sq_median"] = round(float(np.median(hidden_norm_sq_list)), 3)
        summary["hidden_max_over_med_peak"] = round(float(np.max(hidden_spike_ratio_list)), 2)
    if router_entropy_list:
        summary["router_entropy_norm_mean"] = round(float(np.mean(router_entropy_list)), 4)
        summary["min_expert_share_min"] = round(float(np.min(min_expert_share_list)), 5)
    summary["per_layer"] = per_layer
    return summary
