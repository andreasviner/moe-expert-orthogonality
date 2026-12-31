"""SVD variants and GPTQ for the models other than Granite-1B, in memory or one decoder layer at a
time (Tables 3 and 5)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_ortho.compression.alignment import (
    align_experts_permutation,
    align_experts_procrustes,
    batched_down_whitened_svd,
    eval_experts_on_samples,
)
from moe_ortho.compression.gptq import (
    GPTQExperts,
    allocate_mixed_precision_bits,
    compute_hessians_from_activations,
)
from moe_ortho.generic import (
    _build_model_causal_masks,
    _select_layer_mask,
    extract_generic_expert_weights,
    get_moe_dims,
    get_moe_layers,
)
from moe_ortho.layers import LowRankExperts
from moe_ortho.linalg import (
    apply_hadamard_to_matrix_and_hessian,
    batched_svd_low_rank,
    batched_whitened_svd_low_rank,
    compute_cholesky_whitener,
    compute_rank_for_keep_ratio,
    compute_routing_weights_and_importance,
    fwht_last,
    make_hadamard_signs,
    winsorize,
)
from moe_ortho.quantization import (
    _fit_group_asymmetric_params,
    effective_group_size,
    exact_gptq_expert_bytes,
    fit_group_ternary_scale,
    gptq_quantize_batched,
    is_ternary_bits,
    pack_gptq_single_matrix,
)


@torch.no_grad()
def compress_generic_svd(
    model: nn.Module,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.50,
    use_base: bool = True,
    whitened: bool = False,
    align_kind: str = "none",  # "none", "perm", "procrustes"
    match_mode: str = "weight",
    scale_mode: str = "proto_optimal",
    num_iters: int = 2,
    damping_ratio: float = 1e-2,
    device: str = "cuda",
) -> dict[str, Any]:
    """Generic SVD / Permutation Alignment / Procrustes / Whitened SVD compressor."""
    _, num_experts, hidden_size, intermediate_size = get_moe_dims(model)
    dtype = next(model.parameters()).dtype
    svd_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    rank = compute_rank_for_keep_ratio(
        target_keep_ratio,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_clusters=1 if use_base else 0,
        use_base=use_base,
        fused_gate_up=False,
    )

    layers_cal = calibration.get("layers_by_idx", {}) if calibration else {}
    iso_before_list: list[float] = []
    iso_after_list: list[float] = []
    pre_svd_out_err_list: list[float] = []
    post_svd_out_err_list: list[float] = []

    for layer_idx, _, blk, _ in get_moe_layers(model):
        target_dev = next(blk.experts.parameters()).device
        wg_raw, wu_raw, wd_raw = extract_generic_expert_weights(blk.experts)
        wg0, wu0, wd0 = wg_raw.float().cpu(), wu_raw.float().cpu(), wd_raw.float().cpu()
        cal_l = layers_cal.get(layer_idx, {})
        router_counts = cal_l.get("router_weight_sum", cal_l.get("router_counts"))
        sample_inputs = cal_l.get("sample_inputs")
        sample_topk_index = cal_l.get("sample_topk_index")
        input_cov = cal_l.get("input_cov")

        L_in, L_in_inv = (None, None)
        if input_cov is not None and (whitened or match_mode == "whitened"):
            L_in, L_in_inv = compute_cholesky_whitener(input_cov, damping_ratio=damping_ratio)

        orig_sq = float((wg0.pow(2).sum() + wu0.pow(2).sum() + wd0.pow(2).sum()).item())
        bg0, bu0, bd0 = wg0.mean(dim=0), wu0.mean(dim=0), wd0.mean(dim=0)
        d0_sq = float(
            ((wg0 - bg0).pow(2).sum() + (wu0 - bu0).pow(2).sum() + (wd0 - bd0).pow(2).sum()).item()
        )
        iso_before_list.append(math.sqrt(d0_sq / max(orig_sq, 1e-12)))

        if align_kind == "perm":
            wg_al, wu_al, wd_al, _ = align_experts_permutation(
                wg0,
                wu0,
                wd0,
                match_mode=match_mode,
                scale_mode=scale_mode,
                sample_inputs=sample_inputs,
                L_in=L_in,
                router_counts=router_counts,
                base_weighting="uniform",
                num_iters=num_iters,
                compute_device=svd_device,
            )
        elif align_kind == "procrustes":
            wg_al, wu_al, wd_al, _ = align_experts_procrustes(
                wg0,
                wu0,
                wd0,
                router_counts=router_counts,
                num_iters=num_iters,
                rotate_linear_only=False,
                compute_device=svd_device,
            )
        else:
            wg_al, wu_al, wd_al = wg0, wu0, wd0

        if use_base:
            bg, bu, bd = wg_al.mean(dim=0), wu_al.mean(dim=0), wd_al.mean(dim=0)
            dg = wg_al - bg.unsqueeze(0)
            du = wu_al - bu.unsqueeze(0)
            dd = wd_al - bd.unsqueeze(0)
            base_gu = torch.cat([bg, bu], dim=0).unsqueeze(0)
            base_d = bd.unsqueeze(0)
        else:
            bg = bu = bd = None
            dg, du, dd = wg_al, wu_al, wd_al
            base_gu = None
            base_d = None

        da_sq = float((dg.pow(2).sum() + du.pow(2).sum() + dd.pow(2).sum()).item())
        iso_after_list.append(math.sqrt(da_sq / max(orig_sq, 1e-12)))

        if whitened and L_in is not None and L_in_inv is not None:
            gA, gB = batched_whitened_svd_low_rank(dg, L_in, L_in_inv, rank, svd_device)
            uA, uB = batched_whitened_svd_low_rank(du, L_in, L_in_inv, rank, svd_device)
            if sample_inputs is not None and sample_inputs.numel() > 0:
                x_win = winsorize(sample_inputs.float(), mult=5.0)
                dA, dB = batched_down_whitened_svd(
                    dd,
                    wg_al,
                    wu_al,
                    sample_inputs=x_win,
                    sample_topk_index=sample_topk_index,
                    rank=rank,
                    svd_device=svd_device,
                )
            else:
                dA, dB = batched_svd_low_rank(dd, rank, svd_device)
        else:
            gA, gB = batched_svd_low_rank(dg, rank, svd_device)
            uA, uB = batched_svd_low_rank(du, rank, svd_device)
            dA, dB = batched_svd_low_rank(dd, rank, svd_device)

        if sample_inputs is not None and sample_inputs.numel() > 0 and align_kind != "none":
            x_probe = sample_inputs[:64].to(device=svd_device, dtype=torch.float32)
            y_orig = eval_experts_on_samples(
                wg0.to(svd_device), wu0.to(svd_device), wd0.to(svd_device), x_probe
            )
            y_norm = float(y_orig.norm().item())
            y_al = eval_experts_on_samples(
                wg_al.to(svd_device), wu_al.to(svd_device), wd_al.to(svd_device), x_probe
            )
            pre_svd_out_err_list.append(float((y_al - y_orig).norm().item()) / max(y_norm, 1e-12))

            wg_hat = torch.bmm(
                torch.stack(gB, dim=0).to(svd_device), torch.stack(gA, dim=0).to(svd_device)
            )
            wu_hat = torch.bmm(
                torch.stack(uB, dim=0).to(svd_device), torch.stack(uA, dim=0).to(svd_device)
            )
            wd_hat = torch.bmm(
                torch.stack(dB, dim=0).to(svd_device), torch.stack(dA, dim=0).to(svd_device)
            )
            if use_base and bg is not None and bu is not None and bd is not None:
                wg_hat = wg_hat + bg.to(svd_device).unsqueeze(0)
                wu_hat = wu_hat + bu.to(svd_device).unsqueeze(0)
                wd_hat = wd_hat + bd.to(svd_device).unsqueeze(0)
            y_hat = eval_experts_on_samples(wg_hat, wu_hat, wd_hat, x_probe)
            post_svd_out_err_list.append(float((y_hat - y_orig).norm().item()) / max(y_norm, 1e-12))

        lowrank = LowRankExperts(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            base_gate_up=base_gu,
            base_down=base_d,
            cluster_ids=None,
            gate_A=gA,
            gate_B=gB,
            up_A=uA,
            up_B=uB,
            down_A=dA,
            down_B=dB,
            dtype=dtype,
        ).to(target_dev)
        blk.experts = lowrank
        if svd_device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    info: dict[str, Any] = {
        "rank": int(rank),
        "use_base": bool(use_base),
        "whitened": bool(whitened),
        "align_kind": align_kind,
        "w_delta_before": round(float(np.mean(iso_before_list)), 5),
        "w_delta_after": round(float(np.mean(iso_after_list)), 5),
    }
    if pre_svd_out_err_list:
        info["pre_svd_out_err"] = round(float(np.mean(pre_svd_out_err_list)), 6)
        info["post_svd_out_err"] = round(float(np.mean(post_svd_out_err_list)), 5)
    return info


@torch.no_grad()
def _allocate_generic_gptq_bits(
    model: nn.Module,
    calibration: dict[str, Any],
    candidate_bits: Sequence[float],
    target_keep_ratio: float,
    group_size: int = 64,
    hadamard_in: bool = True,
    hadamard_down: bool = True,
    device: str = "cuda",
) -> list[float]:
    """Global Winsorized sensitivity bit allocation across all (MoE layer, expert) blocks."""
    moe_layers = get_moe_layers(model)
    num_moe_layers, num_experts, hidden_size, intermediate_size = get_moe_dims(model)
    bits_list = sorted(float(b) for b in candidate_bits)
    if len(bits_list) == 1:
        return [bits_list[0]] * (num_moe_layers * num_experts)

    orig_total_bytes = num_moe_layers * num_experts * 3 * hidden_size * intermediate_size * 2
    per_layer_overhead = (hidden_size if hadamard_in else 0) + (
        intermediate_size if hadamard_down else 0
    )
    target_delta_bytes = max(
        0.0, orig_total_bytes * target_keep_ratio - num_moe_layers * per_layer_overhead
    )
    cost_by_tier = [
        exact_gptq_expert_bytes(hidden_size, intermediate_size, b, group_size=group_size)
        for b in bits_list
    ]

    layers_cal = calibration.get("layers_by_idx", {}) if calibration else {}
    q_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    all_errors: list[list[float]] = []
    all_costs: list[list[int]] = []

    for l_idx, _, blk, _ in moe_layers:
        w_gate, w_up, w_down = extract_generic_expert_weights(blk.experts)
        layer_cal = layers_cal.get(l_idx, {})
        _, rw2 = compute_routing_weights_and_importance(layer_cal, num_experts)

        cov_in = layer_cal.get("input_cov")
        if cov_in is None:
            in_rms = torch.ones(hidden_size, device=q_dev, dtype=torch.float32)
        else:
            in_rms = cov_in.float().diagonal().clamp(min=1e-8).sqrt().to(q_dev)

        sample_in = layer_cal.get("sample_inputs")
        if sample_in is not None and sample_in.numel() > 0:
            x_rob = winsorize(sample_in[:256].to(device=q_dev, dtype=torch.float32), mult=5.0)
        else:
            x_rob = None

        w_gu = torch.cat([w_gate.float(), w_up.float()], dim=1)
        w_d = w_down.float()

        for e in range(num_experts):
            gu_e = w_gu[e].to(q_dev)
            d_e = w_d[e].to(q_dev)

            if x_rob is not None:
                gu_act = F.linear(x_rob, gu_e)
                g_act, u_act = gu_act.chunk(2, dim=-1)
                sig = torch.sigmoid(g_act)
                silu_g = g_act * sig
                silu_p = sig * (1.0 + g_act * (1.0 - sig))
                h_rob = winsorize(silu_g * u_act, mult=5.0)
                h_rms = h_rob.pow(2).mean(dim=0).clamp(min=1e-8).sqrt()
                wd_col_sq = d_e.pow(2).sum(dim=0)
                j_u = float((wd_col_sq * silu_g.pow(2).mean(dim=0)).mean().clamp(min=1e-8).item())
                j_g = float(
                    (wd_col_sq * (silu_p * u_act).pow(2).mean(dim=0)).mean().clamp(min=1e-8).item()
                )
            else:
                h_rms = torch.ones(intermediate_size, device=q_dev, dtype=torch.float32)
                j_g = j_u = 1.0

            ref_gu_sq = (gu_e * in_rms.unsqueeze(0)).pow(2)
            ref_g = float(ref_gu_sq[:intermediate_size].sum().item())
            ref_u = float(ref_gu_sq[intermediate_size:].sum().item())
            ref_d = float((d_e * h_rms.unsqueeze(0)).pow(2).sum().item())
            e_ref = max(j_g * ref_g + j_u * ref_u + ref_d, 1e-8)

            errs: list[float] = []
            for b in bits_list:
                if is_ternary_bits(b):
                    eff_g_gu = effective_group_size(hidden_size, group_size)
                    pad_gu = (eff_g_gu - (hidden_size % eff_g_gu)) % eff_g_gu
                    gu_p = F.pad(gu_e, (0, pad_gu)) if pad_gu else gu_e
                    in_w = F.pad(in_rms.pow(2), (0, pad_gu)) if pad_gu else in_rms.pow(2)
                    gu_g = gu_p.view(2 * intermediate_size, -1, eff_g_gu)
                    sc = (
                        fit_group_ternary_scale(gu_g, in_w.view(-1, eff_g_gu))
                        .float()
                        .clamp(min=1e-7)
                    )
                    deq_gu = (torch.clamp(torch.round(gu_g / sc), -1.0, 1.0) * sc).reshape(
                        2 * intermediate_size, -1
                    )[:, :hidden_size]

                    eff_g_d = effective_group_size(intermediate_size, group_size)
                    pad_d = (eff_g_d - (intermediate_size % eff_g_d)) % eff_g_d
                    d_p = F.pad(d_e, (0, pad_d)) if pad_d else d_e
                    h_w = F.pad(h_rms.pow(2), (0, pad_d)) if pad_d else h_rms.pow(2)
                    d_g = d_p.view(hidden_size, -1, eff_g_d)
                    sc_d = (
                        fit_group_ternary_scale(d_g, h_w.view(-1, eff_g_d)).float().clamp(min=1e-7)
                    )
                    deq_d = (torch.clamp(torch.round(d_g / sc_d), -1.0, 1.0) * sc_d).reshape(
                        hidden_size, -1
                    )[:, :intermediate_size]
                else:
                    bits_i = int(round(b))
                    qmax = float((1 << bits_i) - 1)
                    eff_g_gu = effective_group_size(hidden_size, group_size)
                    pad_gu = (eff_g_gu - (hidden_size % eff_g_gu)) % eff_g_gu
                    gu_p = F.pad(gu_e, (0, pad_gu)) if pad_gu else gu_e
                    in_w = F.pad(in_rms.pow(2), (0, pad_gu)) if pad_gu else in_rms.pow(2)
                    gu_g = gu_p.view(2 * intermediate_size, -1, eff_g_gu)
                    sc, zr = _fit_group_asymmetric_params(
                        gu_g, bits_i, in_w.view(-1, eff_g_gu), mse_clip=True
                    )
                    sf, zf = sc.float().clamp(min=1e-7), zr.float()
                    deq_gu = (
                        torch.clamp(torch.round((gu_g - zf) / sf), 0.0, qmax) * sf + zf
                    ).reshape(2 * intermediate_size, -1)[:, :hidden_size]

                    eff_g_d = effective_group_size(intermediate_size, group_size)
                    pad_d = (eff_g_d - (intermediate_size % eff_g_d)) % eff_g_d
                    d_p = F.pad(d_e, (0, pad_d)) if pad_d else d_e
                    h_w = F.pad(h_rms.pow(2), (0, pad_d)) if pad_d else h_rms.pow(2)
                    d_g = d_p.view(hidden_size, -1, eff_g_d)
                    sc_d, zr_d = _fit_group_asymmetric_params(
                        d_g, bits_i, h_w.view(-1, eff_g_d), mse_clip=True
                    )
                    sfd, zfd = sc_d.float().clamp(min=1e-7), zr_d.float()
                    deq_d = (
                        torch.clamp(torch.round((d_g - zfd) / sfd), 0.0, qmax) * sfd + zfd
                    ).reshape(hidden_size, -1)[:, :intermediate_size]

                diff_gu = ((gu_e - deq_gu) * in_rms.unsqueeze(0)).pow(2)
                err_g = float(diff_gu[:intermediate_size].sum().item())
                err_u = float(diff_gu[intermediate_size:].sum().item())
                err_d = float(((d_e - deq_d) * h_rms.unsqueeze(0)).pow(2).sum().item())
                raw = j_g * err_g + j_u * err_u + err_d
                errs.append(float(rw2[e].item()) * (raw / e_ref))

            all_errors.append(errs)
            all_costs.append(list(cost_by_tier))

    tier_indices = list(range(len(bits_list)))
    chosen = allocate_mixed_precision_bits(all_errors, all_costs, tier_indices, target_delta_bytes)
    return [bits_list[t] for t in chosen]


@torch.no_grad()
def _run_sequential_layer_compressor(
    model: nn.Module,
    cal_input_ids: torch.Tensor,
    compress_layer_fn,
    num_cal_chunks: int = 24,
    micro_batch: int = 4,
    device: str = "cuda",
    keep_on_cpu: bool = False,
) -> None:
    """Memory-safe sequential error-propagating layer compressor across ALL architectures.

    Streams one decoder layer onto `device`, runs pre-MoE attention + router to get exact
    error-propagated activations `x_moe`, invokes `compress_layer_fn(layer_idx, blk, x_flat,
    topk_idx, topk_w)` to replace `blk.experts`, propagates through the newly compressed
    `blk(x_moe)` (preserving Qwen2Moe shared_expert), and optionally returns the layer to CPU.
    """
    model.eval()
    m = model.model
    moe_map = {idx: (blk, router) for idx, _, blk, router in get_moe_layers(model)}
    ids = cal_input_ids[: int(num_cal_chunks)]
    n_chunks, seq_len = ids.shape
    emb_mult = float(getattr(model.config, "embedding_multiplier", 1.0) or 1.0)

    emb_prev_dev = next(m.embed_tokens.parameters()).device
    m.embed_tokens.to(device)
    h_parts = []
    for s in range(0, n_chunks, micro_batch):
        e = min(s + micro_batch, n_chunks)
        h = m.embed_tokens(ids[s:e].to(device))
        if emb_mult != 1.0:
            h = h * emb_mult
        h_parts.append(h.cpu())
    if keep_on_cpu or emb_prev_dev.type == "cpu":
        m.embed_tokens.to("cpu")
    hidden_cpu = torch.cat(h_parts, dim=0)

    pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    rot_prev_dev = (
        next(m.rotary_emb.buffers()).device
        if any(True for _ in m.rotary_emb.buffers())
        else torch.device("cpu")
    )
    m.rotary_emb.to(device)
    cos_1, sin_1 = m.rotary_emb(hidden_cpu[:1].to(device), position_ids=pos_ids)
    if keep_on_cpu or rot_prev_dev.type == "cpu":
        m.rotary_emb.to("cpu")

    for layer_idx, layer in enumerate(m.layers):
        prev_dev = next(layer.parameters()).device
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
            if keep_on_cpu or prev_dev.type == "cpu":
                layer.to("cpu")
            hidden_cpu = torch.cat(next_parts, dim=0)
            continue

        blk, router_mod = moe_map[layer_idx]
        res_mult = float(getattr(layer, "residual_multiplier", 1.0) or 1.0)
        post_attn_parts = []
        x_flat_parts = []
        idx_parts = []
        w_parts = []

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
            post_attn_parts.append(h_post.cpu())

            x_moe = layer.post_attention_layernorm(h_post)
            x_flat = x_moe.reshape(-1, x_moe.shape[-1])
            _, top_k_w, top_k_idx = router_mod(x_flat)
            x_flat_parts.append(x_flat.cpu())
            idx_parts.append(top_k_idx.cpu())
            w_parts.append(top_k_w.cpu())

        post_attn_cpu = torch.cat(post_attn_parts, dim=0)
        x_flat_all = torch.cat(x_flat_parts, dim=0)
        topk_idx_all = torch.cat(idx_parts, dim=0)
        topk_w_all = torch.cat(w_parts, dim=0)

        # Compress blk.experts in-place on `device`
        compress_layer_fn(layer_idx, blk, x_flat_all, topk_idx_all, topk_w_all)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Propagate error-feedback activations through newly compressed MoE block
        next_parts = []
        for s in range(0, n_chunks, micro_batch):
            e = min(s + micro_batch, n_chunks)
            h_post = post_attn_cpu[s:e].to(device)
            x_moe = layer.post_attention_layernorm(h_post)
            moe_out = blk(x_moe)
            next_parts.append((h_post + moe_out * res_mult).cpu())

        if keep_on_cpu or prev_dev.type == "cpu":
            layer.to("cpu")
        hidden_cpu = torch.cat(next_parts, dim=0)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


@torch.no_grad()
def compress_generic_gptq(
    model: nn.Module,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.20,
    group_size: int = 64,
    damp_ratio: float = 0.05,
    hadamard_in: bool = True,
    hadamard_down: bool = True,
    num_cal_chunks: int = 24,
    candidate_bits: Sequence[float] = (2.0, 3.0, 4.0, 8.0),
    winsor_mult: float = 5.0,
    hadamard_seed: int = 13,
    device: str = "cuda",
    keep_on_cpu: bool = False,
) -> dict[str, Any]:
    """Generic Winsorized Hadamard Cholesky-Hessian mixed-bit GPTQ compressor."""
    moe_layers = get_moe_layers(model)
    num_moe_layers, num_experts, hidden_size, intermediate_size = get_moe_dims(model)
    q_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    moe_pos_by_idx = {idx: pos for pos, (idx, _, _, _) in enumerate(moe_layers)}

    assigned_bits = _allocate_generic_gptq_bits(
        model,
        calibration,
        candidate_bits=candidate_bits,
        target_keep_ratio=target_keep_ratio,
        group_size=group_size,
        hadamard_in=hadamard_in,
        hadamard_down=hadamard_down,
        device=q_dev,
    )

    bit_counts: dict[str, int] = {}
    for b in assigned_bits:
        k = f"{b:g}b"
        bit_counts[k] = bit_counts.get(k, 0) + 1

    layers_cal = calibration.get("layers_by_idx", {})
    # Chunk experts to keep VRAM < 1.2 GB even when d_model=4096 (Phi-tiny-MoE)
    expert_batch_cap = 4 if hidden_size >= 2048 else num_experts

    def _compress_one_layer(
        layer_idx: int,
        blk: nn.Module,
        x_flat_cpu: torch.Tensor,
        topk_idx_cpu: torch.Tensor,
        topk_w_cpu: torch.Tensor,
    ) -> None:
        moe_pos = moe_pos_by_idx[layer_idx]
        layer_bits = assigned_bits[moe_pos * num_experts : (moe_pos + 1) * num_experts]
        w_gate, w_up, w_down = extract_generic_expert_weights(blk.experts)
        w_gate_cpu = w_gate.float().cpu()
        w_up_cpu = w_up.float().cpu()
        w_down_cpu = w_down.float().cpu()
        # Free original bf16 weights before heavy GPU scratch
        blk.experts = nn.Identity()
        if q_dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        cov_fallback = layers_cal.get(layer_idx, {}).get("input_cov")
        H_in, H_down = compute_hessians_from_activations(
            x_flat_cpu.to(q_dev),
            topk_idx_cpu.to(q_dev),
            topk_w_cpu.to(q_dev),
            w_gate_cpu,
            w_up_cpu,
            input_cov_fallback=cov_fallback,
            winsor_mult=winsor_mult,
        )

        had_signs_in = (
            make_hadamard_signs(hidden_size, seed=hadamard_seed + layer_idx * 7, device=q_dev)
            if hadamard_in
            else None
        )
        had_signs_down = (
            make_hadamard_signs(
                intermediate_size, seed=hadamard_seed + layer_idx * 13 + 3, device=q_dev
            )
            if hadamard_down
            else None
        )

        if had_signs_in is not None:
            # Rotate H_in once
            _, H_in_rot = apply_hadamard_to_matrix_and_hessian(
                torch.zeros((1, 1, hidden_size), device=q_dev), H_in, had_signs_in
            )
        else:
            H_in_rot = H_in

        gu_packed: list[Any] = [None] * num_experts
        d_packed: list[Any] = [None] * num_experts

        # Group experts by bit width and process in VRAM-safe chunks
        unique_bits = sorted(set(layer_bits))
        for b_val in unique_bits:
            e_indices = [e for e, bb in enumerate(layer_bits) if bb == b_val]
            for s in range(0, len(e_indices), expert_batch_cap):
                sub = e_indices[s : s + expert_batch_cap]
                w_gu_sub = torch.cat([w_gate_cpu[sub], w_up_cpu[sub]], dim=1).to(q_dev)
                if had_signs_in is not None:
                    w_gu_rot = fwht_last(w_gu_sub.float() * had_signs_in.float().view(1, 1, -1))
                else:
                    w_gu_rot = w_gu_sub

                _, gu_codes, gu_sc, gu_zr, gu_g = gptq_quantize_batched(
                    w_gu_rot,
                    H_in_rot,
                    bits=b_val,
                    group_size=group_size,
                    damp_ratio=damp_ratio,
                    mse_clip=True,
                )
                for loc_i, e in enumerate(sub):
                    gu_packed[e] = pack_gptq_single_matrix(
                        gu_codes[loc_i],
                        gu_sc[loc_i],
                        None if gu_zr is None else gu_zr[loc_i],
                        b_val,
                        gu_g,
                    )
                del w_gu_sub, w_gu_rot, gu_codes, gu_sc, gu_zr

                w_d_sub = w_down_cpu[sub].to(q_dev)
                H_d_sub = H_down[sub]
                if had_signs_down is not None:
                    w_d_rot, H_d_rot = apply_hadamard_to_matrix_and_hessian(
                        w_d_sub, H_d_sub, had_signs_down
                    )
                else:
                    w_d_rot, H_d_rot = w_d_sub, H_d_sub

                _, d_codes, d_sc, d_zr, d_g = gptq_quantize_batched(
                    w_d_rot,
                    H_d_rot,
                    bits=b_val,
                    group_size=group_size,
                    damp_ratio=damp_ratio,
                    mse_clip=True,
                )
                for loc_i, e in enumerate(sub):
                    d_packed[e] = pack_gptq_single_matrix(
                        d_codes[loc_i],
                        d_sc[loc_i],
                        None if d_zr is None else d_zr[loc_i],
                        b_val,
                        d_g,
                    )
                del w_d_sub, w_d_rot, H_d_sub, H_d_rot, d_codes, d_sc, d_zr

        mod = GPTQExperts(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            expert_bits=layer_bits,
            gate_up_packed=gu_packed,
            down_packed=d_packed,
            had_signs_in=had_signs_in.cpu() if had_signs_in is not None else None,
            had_signs_down=had_signs_down.cpu() if had_signs_down is not None else None,
            perm_in=None,
        ).to(q_dev)
        blk.experts = mod

    cal_ids = calibration["cal_input_ids"]
    _run_sequential_layer_compressor(
        model,
        cal_ids,
        compress_layer_fn=_compress_one_layer,
        num_cal_chunks=min(num_cal_chunks, int(cal_ids.shape[0])),
        micro_batch=2 if hidden_size >= 2048 else 4,
        device=q_dev,
        keep_on_cpu=keep_on_cpu,
    )
    return {
        "group_size": int(group_size),
        "damp_ratio": float(damp_ratio),
        "hadamard_in": bool(hadamard_in),
        "hadamard_down": bool(hadamard_down),
        "bit_counts": bit_counts,
        "avg_bits": round(float(np.mean(assigned_bits)), 3),
    }
