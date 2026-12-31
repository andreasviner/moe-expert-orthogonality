"""GPTQ with Hadamard rotations and per-expert mixed 2/3/4-bit allocation at 20% expert memory
(Granite-1B, Table 3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_ortho.common import extract_expert_weights
from moe_ortho.compression.registry import register_method
from moe_ortho.linalg import (
    apply_hadamard_to_matrix_and_hessian,
    compute_routing_weights_and_importance,
    fwht_last,
    make_hadamard_signs,
    winsorize,
)
from moe_ortho.quantization import (
    TERNARY_BITS,
    effective_group_size,
    exact_gptq_expert_bytes,
    fit_group_ternary_scale,
    gptq_quantize_batched,
    is_ternary_bits,
    pack_gptq_single_matrix,
    pack_quantize_group,
    unpack_dequantize_gptq_matrix,
    unpack_dequantize_group,
)


def allocate_mixed_precision_bits(
    errors: list[list[float]],
    costs: list[list[int]],
    candidate_bits: Sequence[int],
    target_delta_bytes: float,
) -> list[int]:
    """Convex-hull greedy marginal-error-reduction-per-byte allocator over N experts.

    Args:
      errors: list of N lists, errors[i][t] = weighted squared error of expert i at tier t
      costs:  list of N lists, costs[i][t] = exact bytes of expert i at tier t (increasing in t)
      candidate_bits: sorted list of M candidate bit-widths
      target_delta_bytes: total byte budget for all N experts' quantized deltas

    Returns:
      chosen_bits: list of N chosen bit-widths from candidate_bits.
    """
    n = len(errors)
    m = len(candidate_bits)
    tier = [0] * n
    cur_bytes = sum(costs[i][0] for i in range(n))

    while True:
        best_slope = -1.0
        best_i = -1
        best_j = -1
        rem = target_delta_bytes - cur_bytes
        if rem <= 0:
            break

        for i in range(n):
            t_cur = tier[i]
            if t_cur >= m - 1:
                continue
            e_cur = errors[i][t_cur]
            c_cur = costs[i][t_cur]
            for j in range(t_cur + 1, m):
                dc = costs[i][j] - c_cur
                if dc <= 0 or dc > rem:
                    continue
                de = max(0.0, e_cur - errors[i][j])
                slope = de / float(dc)
                if slope > best_slope:
                    best_slope = slope
                    best_i = i
                    best_j = j

        if best_i < 0:
            break
        cur_bytes += costs[best_i][best_j] - costs[best_i][tier[best_i]]
        tier[best_i] = best_j

    return [int(candidate_bits[t]) for t in tier]


class GPTQExperts(nn.Module):
    """Full-rank GPTQ-compressed MoE experts supporting {1.58, 2, 3, 4, 8}-bit packing.

    Features:
      - Exact 5-trits-per-byte base-3 packing for 1.58-bit symmetric ternary experts
      - Exact bit-packed 2/3/4/8-bit asymmetric storage for higher-bit experts
      - Optional input Walsh-Hadamard transform (had_signs_in: int8[d_model]) OR
        input actorder permutation (perm_in: int16[d_model]) applied once per layer
      - Zero-byte SwiGLU hidden neuron actorder permutation already baked into weights
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        expert_bits: Sequence[float],
        gate_up_packed: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]],
        down_packed: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]],
        had_signs_in: torch.Tensor | None = None,
        had_signs_down: torch.Tensor | None = None,
        perm_in: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.expert_bits = [float(b) for b in expert_bits]
        self.act_fn = nn.SiLU()

        if had_signs_in is not None:
            self.register_buffer("had_signs_in", had_signs_in.to(torch.int8).contiguous())
        else:
            self.had_signs_in = None

        if had_signs_down is not None:
            self.register_buffer("had_signs_down", had_signs_down.to(torch.int8).contiguous())
        else:
            self.had_signs_down = None

        if perm_in is not None:
            self.register_buffer("perm_in", perm_in.to(torch.int16).contiguous())
        else:
            self.perm_in = None

        self._gu_meta: dict[int, tuple[int, int]] = {}
        self._d_meta: dict[int, tuple[int, int]] = {}

        for e in range(num_experts):
            gu_q, gu_s, gu_z, gu_cols, gu_g = gate_up_packed[e]
            d_q, d_s, d_z, d_cols, d_g = down_packed[e]
            self.register_buffer(f"gu_q_{e}", gu_q.contiguous())
            self.register_buffer(f"gu_s_{e}", gu_s.contiguous())
            if gu_z is not None:
                self.register_buffer(f"gu_z_{e}", gu_z.contiguous())
            self.register_buffer(f"d_q_{e}", d_q.contiguous())
            self.register_buffer(f"d_s_{e}", d_s.contiguous())
            if d_z is not None:
                self.register_buffer(f"d_z_{e}", d_z.contiguous())
            self._gu_meta[e] = (gu_cols, gu_g)
            self._d_meta[e] = (d_cols, d_g)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        dtype = hidden_states.dtype
        x_in = hidden_states
        if self.had_signs_in is not None:
            x_in = fwht_last(x_in * self.had_signs_in.to(dtype=dtype))
        if self.perm_in is not None:
            x_in = x_in[:, self.perm_in.long()]

        had_d = self.had_signs_down.to(dtype=dtype) if self.had_signs_down is not None else None

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            b = self.expert_bits[e]

            gu_cols, gu_g = self._gu_meta[e]
            gu_z = getattr(self, f"gu_z_{e}", None)
            w_gu = unpack_dequantize_gptq_matrix(
                getattr(self, f"gu_q_{e}"),
                getattr(self, f"gu_s_{e}"),
                gu_z,
                gu_cols,
                b,
                gu_g,
                dtype,
            )
            gu = F.linear(x_in[token_idx], w_gu)
            gate, up = gu.chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            if had_d is not None:
                h = fwht_last(h * had_d)

            d_cols, d_g = self._d_meta[e]
            d_z = getattr(self, f"d_z_{e}", None)
            w_d = unpack_dequantize_gptq_matrix(
                getattr(self, f"d_q_{e}"),
                getattr(self, f"d_s_{e}"),
                d_z,
                d_cols,
                b,
                d_g,
                dtype,
            )
            out = F.linear(h, w_d) * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


@torch.no_grad()
def compute_hessians_from_activations(
    x_all: torch.Tensor,
    top_k_index: torch.Tensor | None,
    top_k_weights: torch.Tensor | None,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    input_cov_fallback: torch.Tensor | None = None,
    winsor_mult: float = 5.0,
    routed_blend: float = 0.80,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Winsorized layer input Hessian H_in [d_model, d_model] and
    Winsorized per-expert post-SwiGLU hidden Hessians H_down [E, d_ff, d_ff].
    """
    dev = x_all.device
    num_experts, d_ff, d_model = w_gate.shape
    n_tok = x_all.shape[0]

    x_rob = winsorize(x_all, mult=winsor_mult)
    H_in_sample = (x_rob.T @ x_rob) / max(n_tok, 1)
    if input_cov_fallback is not None and n_tok < 2 * d_model:
        # When sample count < 2*d_model (e.g. cache-only fallback with 512 samples),
        # blend full-rank 16K-token input_cov so H_in is well-conditioned.
        H_cov = input_cov_fallback.to(device=dev, dtype=torch.float32)
        scale_match = H_in_sample.trace().clamp(min=1e-6) / H_cov.trace().clamp(min=1e-6)
        H_in = 0.5 * H_in_sample + 0.5 * (H_cov * scale_match)
    else:
        H_in = H_in_sample

    tok_weights = torch.zeros((num_experts, n_tok), device=dev, dtype=torch.float32)
    if top_k_index is not None and top_k_weights is not None:
        idx = top_k_index.to(device=dev, dtype=torch.long)
        wts = top_k_weights.to(device=dev, dtype=torch.float32)
        for e in range(num_experts):
            mask = idx == e
            if mask.any():
                tok_weights[e] = (wts * mask.float()).sum(dim=-1)

    H_down = torch.empty((num_experts, d_ff, d_ff), device=dev, dtype=torch.float32)
    for e in range(num_experts):
        wg_e = w_gate[e].to(device=dev, dtype=torch.float32)
        wu_e = w_up[e].to(device=dev, dtype=torch.float32)
        # Chunk matmul if n_tok is large to keep VRAM minimal
        if n_tok > 2048:
            h_parts = []
            for s in range(0, n_tok, 1024):
                xs = x_all[s : s + 1024].float()
                h_parts.append(F.silu(F.linear(xs, wg_e)) * F.linear(xs, wu_e))
            h = torch.cat(h_parts, dim=0)
        else:
            xf = x_all.float()
            h = F.silu(F.linear(xf, wg_e)) * F.linear(xf, wu_e)

        # CRITICAL Granite fix: Winsorize hidden token norms at 5x median
        # to eliminate 10^6 massive-activation spikes in Layers 5 and 23.
        h_rob = winsorize(h, mult=winsor_mult)
        tw = tok_weights[e]
        tw_sum = float(tw.sum().item())
        if tw_sum > 1e-6:
            # Empirical-Bayes adaptive shrinkage: hot experts (~2000+ routed tokens)
            # use ~80% routed tokens; rare experts shrink smoothly toward full-batch H
            # so 512x512 H_down never becomes rank-deficient or overfits.
            tw_sq_sum = float(tw.pow(2).sum().item())
            n_eff = (tw_sum * tw_sum) / max(tw_sq_sum, 1e-8)
            alpha_r = min(float(routed_blend), n_eff / (n_eff + float(d_ff)))
            w_norm = alpha_r * (tw / tw_sum) + (1.0 - alpha_r) * (1.0 / max(n_tok, 1))
        else:
            w_norm = torch.full((n_tok,), 1.0 / max(n_tok, 1), device=dev, dtype=torch.float32)
        H_down[e] = (h_rob * w_norm.unsqueeze(-1)).T @ h_rob

    return H_in, H_down


def _can_run_sequential_calibration(model, calibration: dict[str, Any], sequential: bool) -> bool:
    if not sequential:
        return False
    cal_ids = calibration.get("cal_input_ids")
    if cal_ids is None or not isinstance(cal_ids, torch.Tensor) or cal_ids.numel() == 0:
        return False
    m = getattr(model, "model", None)
    if m is None:
        return False
    return (
        hasattr(m, "embed_tokens")
        and hasattr(m, "rotary_emb")
        and hasattr(m.layers[0], "self_attn")
    )


@torch.no_grad()
def _init_sequential_states(
    model,
    cal_input_ids: torch.Tensor,
    num_cal_chunks: int,
    device: str,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Compute initial [N_chunks, S, D] embeddings, RoPE cos/sin, and causal mask on device."""
    ids = cal_input_ids[: int(num_cal_chunks)].to(device=device, dtype=torch.long)
    bsz, seq_len = ids.shape
    embed = model.model.embed_tokens.to(device)
    hidden = embed(ids)
    emb_mult = getattr(model.config, "embedding_multiplier", 1.0)
    if emb_mult is not None and float(emb_mult) != 1.0:
        hidden = hidden * float(emb_mult)
    embed.to("cpu")

    pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    rotary = model.model.rotary_emb.to(device)
    cos, sin = rotary(hidden, pos_ids)
    rotary.to("cpu")

    # Additive causal mask [1, 1, S, S] compatible with GraniteMoeAttention
    dtype = hidden.dtype
    min_val = torch.finfo(dtype).min
    causal = torch.triu(
        torch.full((seq_len, seq_len), min_val, device=device, dtype=dtype), diagonal=1
    )
    causal_mask = causal.view(1, 1, seq_len, seq_len)
    return hidden.cpu(), (cos.cpu(), sin.cpu()), causal_mask.cpu()


@torch.no_grad()
def _run_layer_pre_moe(
    layer,
    hidden_cpu: torch.Tensor,
    pos_emb_cpu: tuple[torch.Tensor, torch.Tensor],
    causal_mask_cpu: torch.Tensor,
    device: str,
    micro_batch: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run input_layernorm -> self_attn -> residual -> post_attention_layernorm -> router on GPU.

    Returns (post_attn_residual_cpu, x_moe_flat_dev, topk_idx_dev, topk_w_dev, router_out_dummy).
    """
    n_chunks = hidden_cpu.shape[0]
    cos_all, sin_all = pos_emb_cpu
    mask_dev = causal_mask_cpu.to(device)
    res_mult = float(getattr(layer, "residual_multiplier", 1.0))

    post_attn_list = []
    x_moe_list = []
    idx_list = []
    w_list = []

    for s in range(0, n_chunks, micro_batch):
        e = min(s + micro_batch, n_chunks)
        h = hidden_cpu[s:e].to(device)
        pos_emb = (cos_all[s:e].to(device), sin_all[s:e].to(device))

        residual = h
        normed = layer.input_layernorm(h)
        attn_out, _ = layer.self_attn(
            hidden_states=normed,
            attention_mask=mask_dev,
            position_embeddings=pos_emb,
        )
        h = residual + attn_out * res_mult
        post_attn_list.append(h.cpu())

        x_moe = layer.post_attention_layernorm(h)
        x_flat = x_moe.reshape(-1, x_moe.shape[-1])
        _, top_k_w, top_k_idx = layer.block_sparse_moe.router(x_flat)

        x_moe_list.append(x_flat)
        idx_list.append(top_k_idx)
        w_list.append(top_k_w)

    return (
        torch.cat(post_attn_list, dim=0),
        torch.cat(x_moe_list, dim=0),
        torch.cat(idx_list, dim=0),
        torch.cat(w_list, dim=0),
        mask_dev,
    )


@torch.no_grad()
def _run_layer_post_moe(
    layer,
    post_attn_cpu: torch.Tensor,
    device: str,
    micro_batch: int = 4,
) -> torch.Tensor:
    """Propagate through the newly compressed block_sparse_moe + residual to feed layer i+1."""
    n_chunks = post_attn_cpu.shape[0]
    res_mult = float(getattr(layer, "residual_multiplier", 1.0))
    out_list = []
    for s in range(0, n_chunks, micro_batch):
        e = min(s + micro_batch, n_chunks)
        h = post_attn_cpu[s:e].to(device)
        x_moe = layer.post_attention_layernorm(h)
        moe_out = layer.block_sparse_moe(x_moe)
        out_list.append((h + moe_out * res_mult).cpu())
    return torch.cat(out_list, dim=0)


@torch.no_grad()
def _allocate_global_expert_tiers(
    model,
    calibration: dict[str, Any],
    candidate_tiers: Sequence[Any],
    tier_costs: Sequence[int],
    target_delta_bytes: float,
    eval_tier_fn,
    device: str,
    layer_norm_alpha: float = 1.0,
) -> list[int]:
    """Pass 1: allocate global per-expert tier index across all (layer, expert) blocks.

    Uses outlier-immune Winsorized relative error normalized per expert (so Layers 5 & 23
    10^6 massive activations never starve any layer) weighted by routing importance rw2.
    """
    num_layers = len(model.model.layers)
    num_experts = model.config.num_local_experts
    if len(candidate_tiers) == 1:
        return [0] * (num_layers * num_experts)

    layers_cal = calibration.get("layers", [{} for _ in range(num_layers)])
    all_errors: list[list[float]] = []
    all_costs: list[list[int]] = []

    for i, layer in enumerate(model.model.layers):
        w_gate, w_up, w_down = extract_expert_weights(layer.block_sparse_moe.experts)
        layer_cal = layers_cal[i] if i < len(layers_cal) else {}
        _, rw2 = compute_routing_weights_and_importance(layer_cal, num_experts)

        cov_in = layer_cal.get("input_cov")
        if cov_in is None:
            in_rms = torch.ones(w_gate.shape[-1], device=device, dtype=torch.float32)
        else:
            in_rms = cov_in.float().diagonal().clamp(min=1e-8).sqrt().to(device)

        sample_in = layer_cal.get("sample_inputs")
        if sample_in is not None and sample_in.numel() > 0:
            x_s = sample_in.to(device=device, dtype=torch.float32)
            # Remove stride-32 pos-0 oversampling if 512 samples (every 8th row is pos 0)
            if x_s.shape[0] == 512:
                x_s = x_s[(torch.arange(512, device=device) % 8) != 0]
            x_rob = winsorize(x_s, mult=5.0)
        else:
            x_rob = None

        w_gu = torch.cat([w_gate.float(), w_up.float()], dim=1)
        w_d = w_down.float()

        for e in range(num_experts):
            gu_e = w_gu[e].to(device)
            d_e = w_d[e].to(device)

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
                h_rms = torch.ones(w_gate.shape[1], device=device, dtype=torch.float32)
                j_g = j_u = 1.0

            ref_gu_sq = (gu_e * in_rms.unsqueeze(0)).pow(2)
            ref_g = float(ref_gu_sq[: w_gate.shape[1]].sum().item())
            ref_u = float(ref_gu_sq[w_gate.shape[1] :].sum().item())
            ref_d = float((d_e * h_rms.unsqueeze(0)).pow(2).sum().item())
            e_ref = max(j_g * ref_g + j_u * ref_u + ref_d, 1e-8)
            norm_div = (e_ref**layer_norm_alpha) if layer_norm_alpha > 0.0 else 1.0

            errs: list[float] = []
            for tier in candidate_tiers:
                err_g, err_u, err_d = eval_tier_fn(gu_e, d_e, in_rms, h_rms, tier)
                raw = j_g * err_g + j_u * err_u + err_d
                errs.append(float(rw2[e].item()) * (raw / norm_div))
            all_errors.append(errs)
            all_costs.append(list(tier_costs))

    tier_indices = list(range(len(candidate_tiers)))
    return allocate_mixed_precision_bits(all_errors, all_costs, tier_indices, target_delta_bytes)


@register_method("gptq")
def compress_gptq(
    model,
    calibration: dict[str, Any],
    target_keep_ratio: float = 0.15,
    device: str = "cuda",
    group_size: int = 64,
    damp_ratio: float = 0.05,
    sequential: bool = True,
    num_cal_chunks: int = 32,
    winsor_mult: float = 5.0,
    hadamard_seed: int = 13,
) -> dict[str, Any]:
    num_layers = len(model.model.layers)
    num_experts = model.config.num_local_experts
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    q_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    group_size = int(group_size)
    damp_ratio = float(damp_ratio)
    if target_keep_ratio <= 0.135:
        # Sub-2-bit ternary regime (~11.6% pure ternary to 12.0% ternary+2bit)
        bits_list: list[float] = [TERNARY_BITS, 2.0]
    elif target_keep_ratio <= 0.165:
        # Pure 2-bit GPTQ regime (~15.6% RAM, direct comparison vs 2-bit RTN)
        bits_list = [2.0]
    else:
        bits_list = [2.0, 3.0, 4.0, 8.0]

    # Compute exact byte budget
    orig_total_bytes = num_layers * num_experts * 3 * hidden_size * intermediate_size * 2
    target_total_bytes = orig_total_bytes * target_keep_ratio
    per_layer_overhead = hidden_size + intermediate_size + 0
    target_delta_bytes = max(0.0, target_total_bytes - num_layers * per_layer_overhead)

    cost_by_tier = [
        exact_gptq_expert_bytes(hidden_size, intermediate_size, b, group_size=group_size)
        for b in bits_list
    ]

    # Fast proxy evaluator for Pass 1 global mixed-precision bit allocation
    def _eval_gptq_tier(gu_e, d_e, in_rms, h_rms, b: float):
        if is_ternary_bits(b):
            eff_g_gu = effective_group_size(hidden_size, group_size)
            pad_gu = (eff_g_gu - (hidden_size % eff_g_gu)) % eff_g_gu
            gu_p = F.pad(gu_e, (0, pad_gu)) if pad_gu else gu_e
            in_w = F.pad(in_rms.pow(2), (0, pad_gu)) if pad_gu else in_rms.pow(2)
            gu_g = gu_p.view(2 * intermediate_size, -1, eff_g_gu)
            sc = fit_group_ternary_scale(gu_g, in_w.view(-1, eff_g_gu)).float().clamp(min=1e-7)
            deq_gu = (torch.clamp(torch.round(gu_g / sc), -1.0, 1.0) * sc).reshape(
                2 * intermediate_size, -1
            )[:, :hidden_size]

            eff_g_d = effective_group_size(intermediate_size, group_size)
            pad_d = (eff_g_d - (intermediate_size % eff_g_d)) % eff_g_d
            d_p = F.pad(d_e, (0, pad_d)) if pad_d else d_e
            h_w = F.pad(h_rms.pow(2), (0, pad_d)) if pad_d else h_rms.pow(2)
            d_g = d_p.view(hidden_size, -1, eff_g_d)
            sc_d = fit_group_ternary_scale(d_g, h_w.view(-1, eff_g_d)).float().clamp(min=1e-7)
            deq_d = (torch.clamp(torch.round(d_g / sc_d), -1.0, 1.0) * sc_d).reshape(
                hidden_size, -1
            )[:, :intermediate_size]
        else:
            bi = int(round(b))
            q, s, z, c, gg = pack_quantize_group(
                gu_e, bi, group_size=group_size, col_weights=in_rms
            )
            deq_gu = unpack_dequantize_group(q, s, z, c, bi, gg, torch.float32)
            q, s, z, c, gg = pack_quantize_group(d_e, bi, group_size=group_size, col_weights=h_rms)
            deq_d = unpack_dequantize_group(q, s, z, c, bi, gg, torch.float32)

        diff_gu = ((gu_e - deq_gu) * in_rms.unsqueeze(0)).pow(2)
        err_g = float(diff_gu[:intermediate_size].sum().item())
        err_u = float(diff_gu[intermediate_size:].sum().item())
        err_d = float(((d_e - deq_d) * h_rms.unsqueeze(0)).pow(2).sum().item())
        return err_g, err_u, err_d

    chosen_tier_flat = _allocate_global_expert_tiers(
        model=model,
        calibration=calibration,
        candidate_tiers=bits_list,
        tier_costs=cost_by_tier,
        target_delta_bytes=target_delta_bytes,
        eval_tier_fn=_eval_gptq_tier,
        device=q_device,
        layer_norm_alpha=1.0,
    )
    chosen_bits_flat = [bits_list[t] for t in chosen_tier_flat]

    use_seq = _can_run_sequential_calibration(model, calibration, sequential=bool(sequential))
    if use_seq:
        hidden_cpu, pos_emb_cpu, causal_mask_cpu = _init_sequential_states(
            model, calibration["cal_input_ids"], num_cal_chunks=int(num_cal_chunks), device=q_device
        )
    else:
        hidden_cpu = pos_emb_cpu = causal_mask_cpu = None

    layers_cal = calibration.get("layers", [{} for _ in range(num_layers)])
    bit_hist: dict[str, int] = {}
    per_layer_avg_bits: list[float] = []

    for i, layer in enumerate(model.model.layers):
        layer_bits = chosen_bits_flat[i * num_experts : (i + 1) * num_experts]
        per_layer_avg_bits.append(round(sum(layer_bits) / max(len(layer_bits), 1), 2))
        for b in layer_bits:
            k = f"{b:g}b"
            bit_hist[k] = bit_hist.get(k, 0) + 1

        if use_seq:
            layer.to(q_device)
            assert (
                hidden_cpu is not None and pos_emb_cpu is not None and causal_mask_cpu is not None
            )
            post_attn_cpu, x_moe_dev, topk_idx_dev, topk_w_dev, _ = _run_layer_pre_moe(
                layer, hidden_cpu, pos_emb_cpu, causal_mask_cpu, device=q_device
            )
            w_gate, w_up, w_down = extract_expert_weights(layer.block_sparse_moe.experts)
            H_in, H_down = compute_hessians_from_activations(
                x_moe_dev,
                topk_idx_dev,
                topk_w_dev,
                w_gate,
                w_up,
                input_cov_fallback=None,
                winsor_mult=winsor_mult,
            )
            del x_moe_dev, topk_idx_dev, topk_w_dev
        else:
            w_gate, w_up, w_down = extract_expert_weights(layer.block_sparse_moe.experts)
            layer_cal = layers_cal[i] if i < len(layers_cal) else {}
            sample_in = layer_cal.get("sample_inputs")
            cov_in = layer_cal.get("input_cov")
            if sample_in is not None and sample_in.numel() > 0:
                x_dev = sample_in.to(device=q_device, dtype=torch.float32)
                idx_dev = layer_cal.get("sample_topk_index")
                w_dev = layer_cal.get("sample_topk_weights")
                if x_dev.shape[0] == 512:
                    keep = (torch.arange(512, device=q_device) % 8) != 0
                    x_dev = x_dev[keep]
                    if idx_dev is not None:
                        idx_dev = idx_dev.to(q_device)[keep]
                    if w_dev is not None:
                        w_dev = w_dev.to(q_device)[keep]
                H_in, H_down = compute_hessians_from_activations(
                    x_dev,
                    idx_dev,
                    w_dev,
                    w_gate.to(q_device),
                    w_up.to(q_device),
                    input_cov_fallback=cov_in,
                    winsor_mult=winsor_mult,
                )
            else:
                H_in = (
                    cov_in.to(device=q_device, dtype=torch.float32)
                    if cov_in is not None
                    else torch.eye(hidden_size, device=q_device, dtype=torch.float32)
                )
                H_down = (
                    torch.eye(intermediate_size, device=q_device, dtype=torch.float32)
                    .unsqueeze(0)
                    .expand(num_experts, -1, -1)
                    .clone()
                )

        wg_f = w_gate.to(device=q_device, dtype=torch.float32)
        wu_f = w_up.to(device=q_device, dtype=torch.float32)
        wd_f = w_down.to(device=q_device, dtype=torch.float32)

        W_gu = torch.cat([wg_f, wu_f], dim=1)  # [E, 2*d_ff, d_model]
        del wg_f, wu_f

        # Input transformation for gate_up: Hadamard OR actorder permutation
        had_signs_in = None
        had_signs_in = make_hadamard_signs(hidden_size, seed=hadamard_seed + i, device=q_device)
        W_gu, H_in = apply_hadamard_to_matrix_and_hessian(W_gu, H_in, had_signs_in)

        had_signs_down = None
        had_signs_down = make_hadamard_signs(
            intermediate_size, seed=hadamard_seed + 100 + i, device=q_device
        )
        wd_f, H_down = apply_hadamard_to_matrix_and_hessian(wd_f, H_down, had_signs_down)

        # Group experts by bit-width so batched GPU GPTQ saturates BLAS cleanly
        gu_packed: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int] | None] = [
            None
        ] * num_experts
        d_packed: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int] | None] = [
            None
        ] * num_experts

        unique_bits = sorted(set(layer_bits))
        for b_val in unique_bits:
            e_indices = [e for e, eb in enumerate(layer_bits) if eb == b_val]
            # Process gate_up in chunks of 8 experts to keep peak VRAM low (<300 MB)
            for s in range(0, len(e_indices), 8):
                chunk_e = e_indices[s : s + 8]
                idx_t = torch.tensor(chunk_e, device=q_device, dtype=torch.long)
                _, q_c, sc_f16, zr_f16, eff_g_gu = gptq_quantize_batched(
                    W_gu[idx_t],
                    H_in,
                    bits=b_val,
                    group_size=group_size,
                    damp_ratio=damp_ratio,
                    mse_clip=True,
                )
                for local_k, e in enumerate(chunk_e):
                    gu_packed[e] = pack_gptq_single_matrix(
                        q_c[local_k],
                        sc_f16[local_k],
                        None if zr_f16 is None else zr_f16[local_k],
                        b_val,
                        eff_g_gu,
                    )

            # Process down_proj in chunks of 16 experts (each 1024x512)
            for s in range(0, len(e_indices), 16):
                chunk_e = e_indices[s : s + 16]
                idx_t = torch.tensor(chunk_e, device=q_device, dtype=torch.long)
                _, q_c, sc_f16, zr_f16, eff_g_d = gptq_quantize_batched(
                    wd_f[idx_t],
                    H_down[idx_t],
                    bits=b_val,
                    group_size=group_size,
                    damp_ratio=damp_ratio,
                    mse_clip=True,
                )
                for local_k, e in enumerate(chunk_e):
                    d_packed[e] = pack_gptq_single_matrix(
                        q_c[local_k],
                        sc_f16[local_k],
                        None if zr_f16 is None else zr_f16[local_k],
                        b_val,
                        eff_g_d,
                    )

        del W_gu, wd_f, H_in, H_down
        new_experts = GPTQExperts(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            expert_bits=layer_bits,
            gate_up_packed=gu_packed,  # type: ignore[arg-type]
            down_packed=d_packed,  # type: ignore[arg-type]
            had_signs_in=had_signs_in.cpu() if had_signs_in is not None else None,
            had_signs_down=had_signs_down.cpu() if had_signs_down is not None else None,
            perm_in=None,
        )
        layer.block_sparse_moe.experts = new_experts

        if use_seq:
            layer.block_sparse_moe.experts.to(q_device)
            hidden_cpu = _run_layer_post_moe(layer, post_attn_cpu, device=q_device)
            layer.to("cpu")
            del post_attn_cpu
            if q_device.startswith("cuda"):
                torch.cuda.empty_cache()

    hist_str = "/".join(f"{k}:{v}" for k, v in sorted(bit_hist.items()))
    seq_tag = f"seq{num_cal_chunks}" if use_seq else "cache"
    return {
        "group_size": group_size,
        "damp_ratio": damp_ratio,
        "hadamard_in": True,
        "hadamard_down": True,
        "actorder_in": False,
        "actorder_down": False,
        "sequential": use_seq,
        "bit_histogram": bit_hist,
        "per_layer_avg_bits": per_layer_avg_bits,
        "notes": f"GPTQ (HadIn+HadDn g{group_size} {seq_tag} d={damp_ratio} {hist_str})",
    }
