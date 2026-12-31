"""Low-rank replacements for a SwiGLU expert block: an optional shared base plus per-expert
low-rank deltas, a variant with a fused gate/up delta, and int8/int4 factor storage."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRankExperts(nn.Module):
    """Low-rank SwiGLU MoE experts: optional shared base plus per-expert low-rank deltas.

    Supports:
      - 1 shared base (K=1), multi-base clusters (K > 1), or direct low-rank with no base (use_base=False).
      - Uniform rank across all experts (fast stacked 3D tensors) OR variable per-expert ranks
        (including rank 0 = pure shared/cluster base).
      - Separate (gate, up, down) LoRA deltas so each projection can use its own rank/scaling.

    Weight approximation for expert e in cluster c = cluster_ids[e]:
      W_gate[e] ≈ base_gate[c] + gate_B[e] @ gate_A[e]
      W_up[e]   ≈ base_up[c]   + up_B[e]   @ up_A[e]
      W_down[e] ≈ base_down[c] + down_B[e] @ down_A[e]
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        base_gate_up: torch.Tensor | None,  # [K, 2*d_ff, d_model] or None
        base_down: torch.Tensor | None,  # [K, d_model, d_ff] or None
        cluster_ids: torch.Tensor | None,  # [E] long or None (zeros)
        gate_A: Sequence[torch.Tensor],  # list of E tensors [r_g_e, d_model]
        gate_B: Sequence[torch.Tensor],  # list of E tensors [d_ff, r_g_e]
        up_A: Sequence[torch.Tensor],  # list of E tensors [r_u_e, d_model]
        up_B: Sequence[torch.Tensor],  # list of E tensors [d_ff, r_u_e]
        down_A: Sequence[torch.Tensor],  # list of E tensors [r_d_e, d_ff]
        down_B: Sequence[torch.Tensor],  # list of E tensors [d_model, r_d_e]
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.act_fn = nn.SiLU()

        self.use_base = base_gate_up is not None and base_down is not None
        if self.use_base:
            self.num_clusters = base_gate_up.shape[0]
            self.base_gate_up = nn.Parameter(base_gate_up.to(dtype=dtype).contiguous())
            self.base_down = nn.Parameter(base_down.to(dtype=dtype).contiguous())
            if cluster_ids is None:
                cids = torch.zeros(num_experts, dtype=torch.long)
            else:
                cids = cluster_ids.to(dtype=torch.long).contiguous()
            self.register_buffer("cluster_ids", cids)
        else:
            self.num_clusters = 0
            self.base_gate_up = None
            self.base_down = None
            self.register_buffer("cluster_ids", torch.zeros(num_experts, dtype=torch.long))

        # Check if ranks are uniform across experts for compact stacked storage
        g_ranks = [t.shape[0] for t in gate_A]
        u_ranks = [t.shape[0] for t in up_A]
        d_ranks = [t.shape[0] for t in down_A]
        self.uniform_ranks = (
            len(set(g_ranks)) == 1 and len(set(u_ranks)) == 1 and len(set(d_ranks)) == 1
        )
        self.gate_ranks = g_ranks
        self.up_ranks = u_ranks
        self.down_ranks = d_ranks

        if self.uniform_ranks:
            self.gate_A = nn.Parameter(
                torch.stack([t.to(dtype=dtype) for t in gate_A], dim=0).contiguous()
            )
            self.gate_B = nn.Parameter(
                torch.stack([t.to(dtype=dtype) for t in gate_B], dim=0).contiguous()
            )
            self.up_A = nn.Parameter(
                torch.stack([t.to(dtype=dtype) for t in up_A], dim=0).contiguous()
            )
            self.up_B = nn.Parameter(
                torch.stack([t.to(dtype=dtype) for t in up_B], dim=0).contiguous()
            )
            self.down_A = nn.Parameter(
                torch.stack([t.to(dtype=dtype) for t in down_A], dim=0).contiguous()
            )
            self.down_B = nn.Parameter(
                torch.stack([t.to(dtype=dtype) for t in down_B], dim=0).contiguous()
            )
        else:
            self.gate_A = nn.ParameterList(
                [nn.Parameter(t.to(dtype=dtype).contiguous()) for t in gate_A]
            )
            self.gate_B = nn.ParameterList(
                [nn.Parameter(t.to(dtype=dtype).contiguous()) for t in gate_B]
            )
            self.up_A = nn.ParameterList(
                [nn.Parameter(t.to(dtype=dtype).contiguous()) for t in up_A]
            )
            self.up_B = nn.ParameterList(
                [nn.Parameter(t.to(dtype=dtype).contiguous()) for t in up_B]
            )
            self.down_A = nn.ParameterList(
                [nn.Parameter(t.to(dtype=dtype).contiguous()) for t in down_A]
            )
            self.down_B = nn.ParameterList(
                [nn.Parameter(t.to(dtype=dtype).contiguous()) for t in down_B]
            )

    def _get_factors(self, e: int):
        return (
            self.gate_A[e],
            self.gate_B[e],
            self.up_A[e],
            self.up_B[e],
            self.down_A[e],
            self.down_B[e],
        )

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

        # Precompute base gate+up projection once when K=1 (big speedup)
        shared_gu_all = None
        if self.use_base and self.num_clusters == 1:
            shared_gu_all = F.linear(hidden_states, self.base_gate_up[0])

        d_ff = self.intermediate_size
        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            x = hidden_states[token_idx]
            gA, gB, uA, uB, dA, dB = self._get_factors(e)

            if self.use_base:
                c = int(self.cluster_ids[e].item())
                if shared_gu_all is not None:
                    base_gu = shared_gu_all[token_idx]
                else:
                    base_gu = F.linear(x, self.base_gate_up[c])
                gate = base_gu[:, :d_ff]
                up = base_gu[:, d_ff:]
                if gA.shape[0] > 0:
                    gate = gate + F.linear(F.linear(x, gA), gB)
                if uA.shape[0] > 0:
                    up = up + F.linear(F.linear(x, uA), uB)
                h = self.act_fn(gate) * up
                out = F.linear(h, self.base_down[c])
                if dA.shape[0] > 0:
                    out = out + F.linear(F.linear(h, dA), dB)
            else:
                gate = (
                    F.linear(F.linear(x, gA), gB)
                    if gA.shape[0] > 0
                    else torch.zeros((x.shape[0], d_ff), device=x.device, dtype=x.dtype)
                )
                up = (
                    F.linear(F.linear(x, uA), uB)
                    if uA.shape[0] > 0
                    else torch.zeros((x.shape[0], d_ff), device=x.device, dtype=x.dtype)
                )
                h = self.act_fn(gate) * up
                out = F.linear(F.linear(h, dA), dB) if dA.shape[0] > 0 else torch.zeros_like(x)

            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


class FusedLowRankExperts(nn.Module):
    """Low-rank experts where gate and up share a single fused LoRA delta per expert.

    Weight approximation:
      W_gate_up[e] ≈ base_gate_up[c] + gu_B[e] @ gu_A[e]   (2*d_ff x d_model)
      W_down[e]    ≈ base_down[c]    + down_B[e] @ down_A[e] (d_model x d_ff)
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        base_gate_up: torch.Tensor | None,
        base_down: torch.Tensor | None,
        cluster_ids: torch.Tensor | None,
        gu_A: Sequence[torch.Tensor],  # [r_gu_e, d_model]
        gu_B: Sequence[torch.Tensor],  # [2*d_ff, r_gu_e]
        down_A: Sequence[torch.Tensor],  # [r_d_e, d_ff]
        down_B: Sequence[torch.Tensor],  # [d_model, r_d_e]
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.act_fn = nn.SiLU()
        self.use_base = base_gate_up is not None and base_down is not None

        if self.use_base:
            self.num_clusters = base_gate_up.shape[0]
            self.base_gate_up = nn.Parameter(base_gate_up.to(dtype=dtype).contiguous())
            self.base_down = nn.Parameter(base_down.to(dtype=dtype).contiguous())
            cids = (
                torch.zeros(num_experts, dtype=torch.long)
                if cluster_ids is None
                else cluster_ids.to(dtype=torch.long).contiguous()
            )
            self.register_buffer("cluster_ids", cids)
        else:
            self.num_clusters = 0
            self.base_gate_up = None
            self.base_down = None
            self.register_buffer("cluster_ids", torch.zeros(num_experts, dtype=torch.long))

        gu_ranks = [t.shape[0] for t in gu_A]
        d_ranks = [t.shape[0] for t in down_A]
        self.uniform_ranks = len(set(gu_ranks)) == 1 and len(set(d_ranks)) == 1
        if self.uniform_ranks:
            self.gu_A = nn.Parameter(
                torch.stack([t.to(dtype=dtype) for t in gu_A], dim=0).contiguous()
            )
            self.gu_B = nn.Parameter(
                torch.stack([t.to(dtype=dtype) for t in gu_B], dim=0).contiguous()
            )
            self.down_A = nn.Parameter(
                torch.stack([t.to(dtype=dtype) for t in down_A], dim=0).contiguous()
            )
            self.down_B = nn.Parameter(
                torch.stack([t.to(dtype=dtype) for t in down_B], dim=0).contiguous()
            )
        else:
            self.gu_A = nn.ParameterList(
                [nn.Parameter(t.to(dtype=dtype).contiguous()) for t in gu_A]
            )
            self.gu_B = nn.ParameterList(
                [nn.Parameter(t.to(dtype=dtype).contiguous()) for t in gu_B]
            )
            self.down_A = nn.ParameterList(
                [nn.Parameter(t.to(dtype=dtype).contiguous()) for t in down_A]
            )
            self.down_B = nn.ParameterList(
                [nn.Parameter(t.to(dtype=dtype).contiguous()) for t in down_B]
            )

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

        shared_gu_all = None
        if self.use_base and self.num_clusters == 1:
            shared_gu_all = F.linear(hidden_states, self.base_gate_up[0])

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            x = hidden_states[token_idx]
            guA, guB, dA, dB = self.gu_A[e], self.gu_B[e], self.down_A[e], self.down_B[e]

            if self.use_base:
                c = int(self.cluster_ids[e].item())
                gu = (
                    shared_gu_all[token_idx]
                    if shared_gu_all is not None
                    else F.linear(x, self.base_gate_up[c])
                )
                if guA.shape[0] > 0:
                    gu = gu + F.linear(F.linear(x, guA), guB)
                gate, up = gu.chunk(2, dim=-1)
                h = self.act_fn(gate) * up
                out = F.linear(h, self.base_down[c])
                if dA.shape[0] > 0:
                    out = out + F.linear(F.linear(h, dA), dB)
            else:
                gu = F.linear(F.linear(x, guA), guB)
                gate, up = gu.chunk(2, dim=-1)
                h = self.act_fn(gate) * up
                out = F.linear(F.linear(h, dA), dB)

            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


def quantize_per_row_int8(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row int8 quantization ([-127, 127]) with float16 scale."""
    t = tensor.float()
    max_abs = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(t / scale), -127, 127).to(torch.int8)
    return q.contiguous(), scale.squeeze(-1).to(torch.float16).contiguous()


def dequantize_per_row_int8(
    q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    return (q.to(dtype=torch.float32) * scale.to(dtype=torch.float32).unsqueeze(-1)).to(dtype=dtype)


def quantize_per_row_int4_packed(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Symmetric per-row signed 4-bit quantization ([-7, 7]) packed 2 values per uint8 byte."""
    t = tensor.float()
    orig_cols = t.shape[-1]
    if orig_cols % 2 == 1:
        t = F.pad(t, (0, 1))
    max_abs = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 7.0
    q = (
        torch.clamp(torch.round(t / scale), -7, 7).to(torch.int16) + 8
    )  # map [-7,7] -> [1,15] in uint4
    q_u8 = q.to(torch.uint8)
    low = q_u8[..., 0::2]
    high = q_u8[..., 1::2]
    packed = (low | (high << 4)).contiguous()
    return packed, scale.squeeze(-1).to(torch.float16).contiguous(), orig_cols


def dequantize_per_row_int4_packed(
    packed: torch.Tensor, scale: torch.Tensor, orig_cols: int, dtype: torch.dtype
) -> torch.Tensor:
    low = (packed & 0x0F).to(torch.int16) - 8
    high = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    unpacked = torch.stack([low, high], dim=-1).flatten(-2)[..., :orig_cols]
    return (unpacked.to(torch.float32) * scale.to(torch.float32).unsqueeze(-1)).to(dtype=dtype)


class QuantizedLowRankExperts(nn.Module):
    """High-precision bf16 shared base(s) + genuine int8 or packed int4 LoRA deltas."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        bits: int,
        base_gate_up: torch.Tensor | None,
        base_down: torch.Tensor | None,
        cluster_ids: torch.Tensor | None,
        gate_A: Sequence[torch.Tensor],
        gate_B: Sequence[torch.Tensor],
        up_A: Sequence[torch.Tensor],
        up_B: Sequence[torch.Tensor],
        down_A: Sequence[torch.Tensor],
        down_B: Sequence[torch.Tensor],
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.bits = bits
        self.act_fn = nn.SiLU()
        self.use_base = base_gate_up is not None and base_down is not None
        if self.use_base:
            self.num_clusters = base_gate_up.shape[0]
            self.base_gate_up = nn.Parameter(base_gate_up.to(dtype=dtype).contiguous())
            self.base_down = nn.Parameter(base_down.to(dtype=dtype).contiguous())
            cids = (
                torch.zeros(num_experts, dtype=torch.long)
                if cluster_ids is None
                else cluster_ids.to(dtype=torch.long).contiguous()
            )
            self.register_buffer("cluster_ids", cids)
        else:
            self.num_clusters = 0
            self.base_gate_up = None
            self.base_down = None
            self.register_buffer("cluster_ids", torch.zeros(num_experts, dtype=torch.long))

        self._orig_cols = {}
        for prefix, mats in [
            ("gA", gate_A),
            ("gB", gate_B),
            ("uA", up_A),
            ("uB", up_B),
            ("dA", down_A),
            ("dB", down_B),
        ]:
            stacked = torch.stack([m.detach() for m in mats], dim=0)
            if bits == 8:
                q, s = quantize_per_row_int8(stacked)
                self._orig_cols[prefix] = stacked.shape[-1]
            else:
                q, s, orig_c = quantize_per_row_int4_packed(stacked)
                self._orig_cols[prefix] = orig_c
            self.register_buffer(f"{prefix}_q", q)
            self.register_buffer(f"{prefix}_s", s)

    def _dequant(self, prefix: str, e: int, dtype: torch.dtype) -> torch.Tensor:
        q = getattr(self, f"{prefix}_q")[e]
        s = getattr(self, f"{prefix}_s")[e]
        if self.bits == 8:
            return dequantize_per_row_int8(q, s, dtype)
        return dequantize_per_row_int4_packed(q, s, self._orig_cols[prefix], dtype)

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

        d_ff = self.intermediate_size
        dtype = hidden_states.dtype
        shared_gu_all = None
        if self.use_base and self.num_clusters == 1:
            shared_gu_all = F.linear(hidden_states, self.base_gate_up[0])

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            x = hidden_states[token_idx]

            gA = self._dequant("gA", e, dtype)
            gB = self._dequant("gB", e, dtype)
            uA = self._dequant("uA", e, dtype)
            uB = self._dequant("uB", e, dtype)
            dA = self._dequant("dA", e, dtype)
            dB = self._dequant("dB", e, dtype)

            if self.use_base:
                c = int(self.cluster_ids[e].item())
                base_gu = (
                    shared_gu_all[token_idx]
                    if shared_gu_all is not None
                    else F.linear(x, self.base_gate_up[c])
                )
                gate = base_gu[:, :d_ff] + F.linear(F.linear(x, gA), gB)
                up = base_gu[:, d_ff:] + F.linear(F.linear(x, uA), uB)
                h = self.act_fn(gate) * up
                out = F.linear(h, self.base_down[c]) + F.linear(F.linear(h, dA), dB)
            else:
                gate = F.linear(F.linear(x, gA), gB)
                up = F.linear(F.linear(x, uA), uB)
                h = self.act_fn(gate) * up
                out = F.linear(F.linear(h, dA), dB)

            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states
