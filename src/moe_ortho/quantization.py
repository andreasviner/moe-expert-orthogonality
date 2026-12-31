"""Packing and dequantization of group-quantized, ternary and GPTQ weight codes, with exact byte counts."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def effective_group_size(in_dim: int, group_size: int) -> int:
    """Choose a clean group size <= in_dim divisible by 8 when possible."""
    g = min(int(group_size), int(in_dim))
    if g <= 0:
        return int(in_dim)
    if in_dim % g == 0 and (g % 8 == 0 or in_dim < 8):
        return g
    for cand in (128, 64, 32, 16, 8, 4, 2, 1):
        if cand <= g and in_dim % cand == 0:
            return cand
    return int(in_dim)


def _pack_factor_for_bits(bits: int) -> int:
    if bits == 8:
        return 1
    if bits == 4:
        return 2
    if bits == 3:
        return 8
    if bits == 2:
        return 4
    raise ValueError(f"Unsupported bits={bits}; expected one of (2, 3, 4, 8)")


def pack_quantize_group(
    tensor: torch.Tensor,
    bits: int,
    group_size: int = 64,
    col_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Asymmetric group-wise quantization along dim=-1 with exact bit packing for 2/3/4/8 bits.

    Args:
      tensor: 2D tensor [out_dim, in_dim]
      bits: 2, 3, 4, or 8
      group_size: number of input features per quantization group
      mse_clip: grid-search clipping factor per group to minimize (weighted) MSE
      col_weights: optional [in_dim] importance weights for activation-weighted clipping MSE

    Returns:
      packed (uint8), scale (float16), zero (float16), orig_cols, eff_group_size
    """
    t = tensor.float()
    out_dim, orig_cols = t.shape
    eff_g = effective_group_size(orig_cols, group_size)
    pack_fac = _pack_factor_for_bits(bits)
    # Pad columns to multiple of lcm(eff_g, pack_fac)
    align = math.lcm(eff_g, pack_fac)
    pad_cols = (align - (orig_cols % align)) % align
    if pad_cols > 0:
        t = F.pad(t, (0, pad_cols))
    padded_cols = t.shape[1]
    num_groups = padded_cols // eff_g

    tg = t.view(out_dim, num_groups, eff_g)
    qmax = float((1 << bits) - 1)

    vmin = tg.amin(dim=-1, keepdim=True)
    vmax = tg.amax(dim=-1, keepdim=True)
    mid = 0.5 * (vmin + vmax)
    half = 0.5 * (vmax - vmin)

    if bits <= 4:
        if bits == 2:
            alphas = (1.0, 0.92, 0.85, 0.78, 0.72, 0.65)
        elif bits == 3:
            alphas = (1.0, 0.94, 0.88, 0.82, 0.76)
        else:
            alphas = (1.0, 0.96, 0.92, 0.88, 0.84)

        if col_weights is not None:
            cw = col_weights.to(device=t.device, dtype=torch.float32)
            if pad_cols > 0:
                cw = F.pad(cw, (0, pad_cols))
            cw_sq = cw.pow(2).view(1, num_groups, eff_g)
        else:
            cw_sq = None

        best_err = torch.full(
            (out_dim, num_groups), float("inf"), device=t.device, dtype=torch.float32
        )
        best_lo = vmin.clone()
        best_hi = vmax.clone()
        for alpha in alphas:
            lo = mid - alpha * half
            hi = mid + alpha * half
            sc = ((hi - lo) / qmax).clamp(min=1e-7)
            q_try = torch.clamp(torch.round((tg - lo) / sc), 0.0, qmax)
            diff_sq = (tg - (q_try * sc + lo)).pow(2)
            if cw_sq is not None:
                diff_sq = diff_sq * cw_sq
            err = diff_sq.sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            better_3 = better.unsqueeze(-1)
            best_lo = torch.where(better_3, lo, best_lo)
            best_hi = torch.where(better_3, hi, best_hi)
        lo, hi = best_lo, best_hi
    else:
        lo, hi = vmin, vmax

    scale = ((hi - lo) / qmax).clamp(min=1e-7)
    # Use fp16-rounded scale and zero during quantization so rounding accounts for fp16 metadata
    scale_fp16 = scale.to(torch.float16)
    zero_fp16 = lo.to(torch.float16)
    scale_eff = scale_fp16.float().clamp(min=1e-7)
    zero_eff = zero_fp16.float()

    q = torch.clamp(torch.round((tg - zero_eff) / scale_eff), 0.0, qmax).to(torch.int32)
    q_flat = q.reshape(out_dim, padded_cols)

    if bits == 8:
        packed = q_flat.to(torch.uint8).contiguous()
    elif bits == 4:
        q_u8 = q_flat.to(torch.uint8).view(out_dim, padded_cols // 2, 2)
        packed = (q_u8[..., 0] | (q_u8[..., 1] << 4)).contiguous()
    elif bits == 2:
        q_u8 = q_flat.to(torch.uint8).view(out_dim, padded_cols // 4, 4)
        packed = (
            q_u8[..., 0] | (q_u8[..., 1] << 2) | (q_u8[..., 2] << 4) | (q_u8[..., 3] << 6)
        ).contiguous()
    elif bits == 3:
        q_blk = q_flat.view(out_dim, padded_cols // 8, 8)
        w24 = (
            q_blk[..., 0]
            | (q_blk[..., 1] << 3)
            | (q_blk[..., 2] << 6)
            | (q_blk[..., 3] << 9)
            | (q_blk[..., 4] << 12)
            | (q_blk[..., 5] << 15)
            | (q_blk[..., 6] << 18)
            | (q_blk[..., 7] << 21)
        )
        b0 = (w24 & 0xFF).to(torch.uint8)
        b1 = ((w24 >> 8) & 0xFF).to(torch.uint8)
        b2 = ((w24 >> 16) & 0xFF).to(torch.uint8)
        packed = torch.stack([b0, b1, b2], dim=-1).contiguous()
    else:
        raise ValueError(f"Unsupported bits={bits}")

    return (
        packed,
        scale_fp16.squeeze(-1).contiguous(),
        zero_fp16.squeeze(-1).contiguous(),
        orig_cols,
        eff_g,
    )


def unpack_dequantize_group(
    packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    orig_cols: int,
    bits: int,
    eff_group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Inverse of pack_quantize_group, returning [out_dim, orig_cols] in target dtype."""
    out_dim = packed.shape[0]
    if bits == 8:
        unpacked = packed.to(torch.float32)
    elif bits == 4:
        low = packed & 0x0F
        high = (packed >> 4) & 0x0F
        unpacked = torch.stack([low, high], dim=-1).flatten(-2).to(torch.float32)
    elif bits == 2:
        p0 = packed & 0x03
        p1 = (packed >> 2) & 0x03
        p2 = (packed >> 4) & 0x03
        p3 = (packed >> 6) & 0x03
        unpacked = torch.stack([p0, p1, p2, p3], dim=-1).flatten(-2).to(torch.float32)
    elif bits == 3:
        p = packed.to(torch.int32)
        w24 = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
        unpacked = (
            torch.stack([(w24 >> (3 * k)) & 0x07 for k in range(8)], dim=-1)
            .flatten(-2)
            .to(torch.float32)
        )
    else:
        raise ValueError(f"Unsupported bits={bits}")

    num_groups = scale.shape[1]
    ug = unpacked.view(out_dim, num_groups, eff_group_size)
    deq = ug * scale.float().unsqueeze(-1) + zero.float().unsqueeze(-1)
    return deq.reshape(out_dim, -1)[:, :orig_cols].to(dtype=dtype)


def exact_group_quant_matrix_bytes(
    out_dim: int,
    in_dim: int,
    bits: int,
    group_size: int = 64,
) -> int:
    """Exact byte count of one matrix stored with pack_quantize_group (0 bytes if bits == 0)."""
    if bits == 0:
        return 0
    eff_g = effective_group_size(in_dim, group_size)
    pack_fac = _pack_factor_for_bits(bits)
    align = math.lcm(eff_g, pack_fac)
    padded_cols = ((in_dim + align - 1) // align) * align
    num_groups = padded_cols // eff_g

    if bits == 8:
        q_bytes = out_dim * padded_cols
    elif bits == 4:
        q_bytes = out_dim * (padded_cols // 2)
    elif bits == 2:
        q_bytes = out_dim * (padded_cols // 4)
    elif bits == 3:
        q_bytes = out_dim * (padded_cols // 8) * 3
    else:
        raise ValueError(f"Unsupported bits={bits}")

    # scale [out_dim, num_groups] fp16 + zero [out_dim, num_groups] fp16
    meta_bytes = out_dim * num_groups * 4
    return q_bytes + meta_bytes


_SHIFT_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _get_unpack_shifts(bits: int, device: torch.device) -> torch.Tensor:
    key = (bits, device)
    cached = _SHIFT_CACHE.get(key)
    if cached is not None:
        return cached
    if bits == 4:
        t = torch.tensor([0, 4], dtype=torch.uint8, device=device)
    elif bits == 2:
        t = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=device)
    elif bits == 3:
        t = torch.tensor([0, 3, 6, 9, 12, 15, 18, 21], dtype=torch.int32, device=device)
    else:
        raise ValueError(f"No shift vector for bits={bits}")
    _SHIFT_CACHE[key] = t
    return t


def unpack_dequantize_group_batched(
    packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    orig_cols: int,
    bits: int,
    eff_group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Vectorized batched inverse of pack_quantize_group.

    Accepts arbitrary leading batch dimensions:
      - bits in {2, 4, 8}: packed has shape [*batch, out_dim, packed_cols]
      - bits == 3:         packed has shape [*batch, out_dim, num_blocks_8, 3]
      - scale, zero:       shape [*batch, out_dim, num_groups] (float16)

    Returns tensor of shape [*batch, out_dim, orig_cols] in target `dtype`.
    """
    dev = packed.device
    compute_dtype = torch.float32 if dtype == torch.float32 else torch.float16

    if bits == 8:
        batch_out = packed.shape[:-1]
        unpacked = packed.to(compute_dtype)
    elif bits == 4:
        batch_out = packed.shape[:-1]
        shifts = _get_unpack_shifts(4, dev)
        unpacked = ((packed.unsqueeze(-1) >> shifts) & 0x0F).flatten(-2).to(compute_dtype)
    elif bits == 2:
        batch_out = packed.shape[:-1]
        shifts = _get_unpack_shifts(2, dev)
        unpacked = ((packed.unsqueeze(-1) >> shifts) & 0x03).flatten(-2).to(compute_dtype)
    elif bits == 3:
        batch_out = packed.shape[:-2]
        shifts = _get_unpack_shifts(3, dev)
        p = packed.to(torch.int32)
        w24 = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
        unpacked = ((w24.unsqueeze(-1) >> shifts) & 0x07).flatten(-2).to(compute_dtype)
    else:
        raise ValueError(f"Unsupported bits={bits}; expected one of (2, 3, 4, 8)")

    num_groups = scale.shape[-1]
    ug = unpacked.reshape(*batch_out, num_groups, eff_group_size)
    sc = scale.to(compute_dtype).unsqueeze(-1)
    zr = zero.to(compute_dtype).unsqueeze(-1)
    deq = ug * sc + zr
    return deq.reshape(*batch_out, -1)[..., :orig_cols].to(dtype=dtype)


TERNARY_BITS = 1.58


def is_ternary_bits(bits: float) -> bool:
    return abs(float(bits) - TERNARY_BITS) < 0.1 or float(bits) < 1.9


def pack_trits_base3(trits: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Losslessly pack ternary tensor {-1, 0, +1} of shape [..., orig_cols] at 5 trits/uint8 byte.

    Mapping: trit t in {-1, 0, +1} -> u = t + 1 in {0, 1, 2}.
    5 trits encode to u0 + 3*u1 + 9*u2 + 27*u3 + 81*u4 in [0, 242] <= 255.
    """
    orig_cols = int(trits.shape[-1])
    u = torch.clamp(trits.to(torch.int16) + 1, 0, 2)
    pad = (5 - (orig_cols % 5)) % 5
    if pad > 0:
        # Pad with trit 0 -> u = 1
        u = F.pad(u, (0, pad), value=1)
    u5 = u.reshape(*u.shape[:-1], u.shape[-1] // 5, 5)
    packed = (u5[..., 0] + u5[..., 1] * 3 + u5[..., 2] * 9 + u5[..., 3] * 27 + u5[..., 4] * 81).to(
        torch.uint8
    )
    return packed.contiguous(), orig_cols


def unpack_trits_base3(
    packed: torch.Tensor, orig_cols: int, dtype: torch.dtype = torch.int8
) -> torch.Tensor:
    """Exact inverse of pack_trits_base3, returning {-1, 0, +1} tensor [..., orig_cols]."""
    b = packed.to(torch.int16)
    u0 = b % 3
    b = b // 3
    u1 = b % 3
    b = b // 3
    u2 = b % 3
    b = b // 3
    u3 = b % 3
    u4 = b // 3
    trits = torch.stack([u0, u1, u2, u3, u4], dim=-1).flatten(-2) - 1
    return trits[..., :orig_cols].to(dtype=dtype)


def exact_ternary_matrix_bytes(out_dim: int, in_dim: int, group_size: int = 64) -> int:
    """Exact tensor byte count for 5-trits-per-byte symmetric ternary + fp16 group scales."""
    eff_g = effective_group_size(in_dim, group_size)
    packed_cols = (in_dim + 4) // 5
    num_groups = (in_dim + eff_g - 1) // eff_g
    q_bytes = out_dim * packed_cols
    scale_bytes = out_dim * num_groups * 2  # fp16 per-group scale only (no zero point)
    return q_bytes + scale_bytes


def unpack_dequantize_ternary(
    packed: torch.Tensor,
    scale: torch.Tensor,
    orig_cols: int,
    eff_group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Unpack 5-trits-per-byte ternary codes and multiply by fp16 per-group scales."""
    out_dim = packed.shape[0]
    trits = unpack_trits_base3(packed, orig_cols, dtype=torch.float32)  # [out_dim, orig_cols]
    num_groups = scale.shape[1]
    padded_cols = num_groups * eff_group_size
    if padded_cols > orig_cols:
        trits = F.pad(trits, (0, padded_cols - orig_cols))
    deq = trits.view(out_dim, num_groups, eff_group_size) * scale.float().unsqueeze(-1)
    return deq.reshape(out_dim, padded_cols)[:, :orig_cols].to(dtype=dtype)


def pack_uint_codes(q_codes: torch.Tensor, bits: int) -> tuple[torch.Tensor, int]:
    """Pack integer codes [out_dim, orig_cols] in [0, 2^bits - 1] into exact uint8 storage."""
    out_dim, orig_cols = q_codes.shape
    pack_fac = _pack_factor_for_bits(bits)
    pad = (pack_fac - (orig_cols % pack_fac)) % pack_fac
    q = q_codes.to(torch.int32)
    if pad > 0:
        q = F.pad(q, (0, pad))
    padded_cols = q.shape[1]

    if bits == 8:
        packed = q.to(torch.uint8).contiguous()
    elif bits == 4:
        qu = q.to(torch.uint8).view(out_dim, padded_cols // 2, 2)
        packed = (qu[..., 0] | (qu[..., 1] << 4)).contiguous()
    elif bits == 2:
        qu = q.to(torch.uint8).view(out_dim, padded_cols // 4, 4)
        packed = (
            qu[..., 0] | (qu[..., 1] << 2) | (qu[..., 2] << 4) | (qu[..., 3] << 6)
        ).contiguous()
    elif bits == 3:
        qb = q.view(out_dim, padded_cols // 8, 8)
        w24 = (
            qb[..., 0]
            | (qb[..., 1] << 3)
            | (qb[..., 2] << 6)
            | (qb[..., 3] << 9)
            | (qb[..., 4] << 12)
            | (qb[..., 5] << 15)
            | (qb[..., 6] << 18)
            | (qb[..., 7] << 21)
        )
        b0 = (w24 & 0xFF).to(torch.uint8)
        b1 = ((w24 >> 8) & 0xFF).to(torch.uint8)
        b2 = ((w24 >> 16) & 0xFF).to(torch.uint8)
        packed = torch.stack([b0, b1, b2], dim=-1).contiguous()
    else:
        raise ValueError(f"Unsupported integer bits={bits}")
    return packed, orig_cols


def unpack_uint_codes(packed: torch.Tensor, bits: int, orig_cols: int) -> torch.Tensor:
    """Inverse of pack_uint_codes returning float32 integer values [out_dim, orig_cols]."""
    if bits == 8:
        unpacked = packed.to(torch.float32)
    elif bits == 4:
        low = packed & 0x0F
        high = (packed >> 4) & 0x0F
        unpacked = torch.stack([low, high], dim=-1).flatten(-2).to(torch.float32)
    elif bits == 2:
        p0 = packed & 0x03
        p1 = (packed >> 2) & 0x03
        p2 = (packed >> 4) & 0x03
        p3 = (packed >> 6) & 0x03
        unpacked = torch.stack([p0, p1, p2, p3], dim=-1).flatten(-2).to(torch.float32)
    elif bits == 3:
        p = packed.to(torch.int32)
        w24 = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
        unpacked = (
            torch.stack([(w24 >> (3 * k)) & 0x07 for k in range(8)], dim=-1)
            .flatten(-2)
            .to(torch.float32)
        )
    else:
        raise ValueError(f"Unsupported integer bits={bits}")
    return unpacked[:, :orig_cols]


def unpack_dequantize_gptq_matrix(
    packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor | None,
    orig_cols: int,
    bits: float,
    eff_group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Unified dequantizer for both 1.58-bit ternary and 2/3/4/8-bit asymmetric GPTQ matrices."""
    if is_ternary_bits(bits):
        return unpack_dequantize_ternary(packed, scale, orig_cols, eff_group_size, dtype)

    bits_i = int(round(bits))
    out_dim = packed.shape[0]
    unpacked = unpack_uint_codes(packed, bits_i, orig_cols)
    num_groups = scale.shape[1]
    padded_cols = num_groups * eff_group_size
    if padded_cols > orig_cols:
        unpacked = F.pad(unpacked, (0, padded_cols - orig_cols))
    ug = unpacked.view(out_dim, num_groups, eff_group_size)
    assert zero is not None
    deq = ug * scale.float().unsqueeze(-1) + zero.float().unsqueeze(-1)
    return deq.reshape(out_dim, padded_cols)[:, :orig_cols].to(dtype=dtype)


def exact_gptq_matrix_bytes(out_dim: int, in_dim: int, bits: float, group_size: int = 64) -> int:
    """Exact byte count of one GPTQ matrix (ternary 1.58-bit or 2/3/4/8-bit asymmetric)."""
    if is_ternary_bits(bits):
        return exact_ternary_matrix_bytes(out_dim, in_dim, group_size)
    bits_i = int(round(bits))
    eff_g = effective_group_size(in_dim, group_size)
    pack_fac = _pack_factor_for_bits(bits_i)
    padded_pack = ((in_dim + pack_fac - 1) // pack_fac) * pack_fac
    num_groups = (in_dim + eff_g - 1) // eff_g
    if bits_i == 8:
        q_bytes = out_dim * padded_pack
    elif bits_i == 4:
        q_bytes = out_dim * (padded_pack // 2)
    elif bits_i == 2:
        q_bytes = out_dim * (padded_pack // 4)
    elif bits_i == 3:
        q_bytes = out_dim * (padded_pack // 8) * 3
    else:
        raise ValueError(f"Unsupported bits={bits}")
    meta_bytes = out_dim * num_groups * 4  # fp16 scale + fp16 zero
    return q_bytes + meta_bytes


def exact_gptq_expert_bytes(
    hidden_size: int,
    intermediate_size: int,
    bits: float,
    group_size: int = 64,
) -> int:
    """Exact byte count of one GPTQ expert (gate_up + down)."""
    return exact_gptq_matrix_bytes(
        2 * intermediate_size, hidden_size, bits, group_size
    ) + exact_gptq_matrix_bytes(hidden_size, intermediate_size, bits, group_size)


def _fit_group_asymmetric_params(
    W_blk: torch.Tensor,
    bits: int,
    col_weights: torch.Tensor | None = None,
    mse_clip: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit fp16 (scale, zero) for a block W_blk [..., g] minimizing weighted MSE."""
    qmax = float((1 << bits) - 1)
    vmin = W_blk.amin(dim=-1, keepdim=True)
    vmax = W_blk.amax(dim=-1, keepdim=True)

    if not mse_clip or bits >= 8:
        lo_fp16 = vmin.to(torch.float16)
        sc_fp16 = ((vmax - lo_fp16.float()) / qmax).clamp(min=1e-7).to(torch.float16)
        return sc_fp16, lo_fp16

    mid = 0.5 * (vmin + vmax)
    half = 0.5 * (vmax - vmin)
    if bits == 2:
        alphas = (1.0, 0.92, 0.85, 0.78, 0.72, 0.65)
    elif bits == 3:
        alphas = (1.0, 0.94, 0.88, 0.82, 0.76)
    else:
        alphas = (1.0, 0.96, 0.92, 0.88, 0.84)

    cw = None
    if col_weights is not None:
        cw = col_weights.to(device=W_blk.device, dtype=torch.float32)
        if cw.ndim < W_blk.ndim:
            cw = cw.reshape(*([1] * (W_blk.ndim - cw.ndim)), *cw.shape)

    best_err = torch.full(W_blk.shape[:-1], float("inf"), device=W_blk.device, dtype=torch.float32)
    best_sc = None
    best_lo = None

    for alpha in alphas:
        lo_fp16 = (mid - alpha * half).to(torch.float16)
        hi = mid + alpha * half
        sc_fp16 = ((hi - lo_fp16.float()) / qmax).clamp(min=1e-7).to(torch.float16)
        sc_f = sc_fp16.float().clamp(min=1e-7)
        lo_f = lo_fp16.float()
        q = torch.clamp(torch.round((W_blk - lo_f) / sc_f), 0.0, qmax)
        d2 = (W_blk - (q * sc_f + lo_f)).pow(2)
        if cw is not None:
            d2 = d2 * cw
        err = d2.sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        b_exp = better.unsqueeze(-1)
        best_sc = sc_fp16 if best_sc is None else torch.where(b_exp, sc_fp16, best_sc)
        best_lo = lo_fp16 if best_lo is None else torch.where(b_exp, lo_fp16, best_lo)

    assert best_sc is not None and best_lo is not None
    return best_sc, best_lo


def fit_group_ternary_scale(
    W_blk: torch.Tensor,
    col_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fit fp16 symmetric ternary scale s for W_blk [..., g] via grid + Lloyd-Max polish.

    For each candidate threshold, refines s via the exact closed-form weighted AbsMean
    over non-zero trits: s* = sum(c_j |w_j| 1[t_j != 0]) / sum(c_j 1[t_j != 0]).
    """
    if col_weights is not None:
        cw = col_weights.to(device=W_blk.device, dtype=torch.float32)
        if cw.ndim < W_blk.ndim:
            cw = cw.reshape(*([1] * (W_blk.ndim - cw.ndim)), *cw.shape)
    else:
        cw = torch.ones_like(W_blk)

    abs_w = W_blk.abs()
    mean_abs = abs_w.mean(dim=-1, keepdim=True).clamp(min=1e-7)
    max_abs = abs_w.amax(dim=-1, keepdim=True).clamp(min=1e-7)

    cands = [mean_abs * m for m in (1.0, 1.25, 1.45, 1.65, 1.90, 2.20)] + [
        max_abs * m for m in (0.55, 0.70, 0.85)
    ]

    best_err = torch.full(W_blk.shape[:-1], float("inf"), device=W_blk.device, dtype=torch.float32)
    best_sc = None
    for s0 in cands:
        t = torch.clamp(torch.round(W_blk / s0.clamp(min=1e-7)), -1.0, 1.0)
        nz = (t != 0).float() * cw
        s1 = (abs_w * nz).sum(dim=-1, keepdim=True) / nz.sum(dim=-1, keepdim=True).clamp(min=1e-7)
        s_fp16 = s1.clamp(min=1e-7).to(torch.float16)
        sf = s_fp16.float().clamp(min=1e-7)
        q = torch.clamp(torch.round(W_blk / sf), -1.0, 1.0)
        err = ((W_blk - q * sf).pow(2) * cw).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sc = s_fp16 if best_sc is None else torch.where(better.unsqueeze(-1), s_fp16, best_sc)

    assert best_sc is not None
    return best_sc


def cholesky_hessian_inverse_upper(
    H: torch.Tensor,
    damp_ratio: float = 0.03,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute upper-triangular Cholesky factor Hinv_chol of H^{-1} (Hinv_chol^T Hinv_chol = H^{-1}).

    Supports both 2D [in_dim, in_dim] and batched 3D [B, in_dim, in_dim] Hessians.
    Automatically escalates damping if a near-singular matrix fails Cholesky.
    Returns (Hinv_chol, h_diag, dead_mask).
    """
    Hm = 0.5 * (H.float() + H.float().transpose(-1, -2))
    in_dim = Hm.shape[-1]
    diag = torch.diagonal(Hm, dim1=-2, dim2=-1)
    dead = diag <= 1e-12
    if dead.any():
        Hm = Hm.clone()
        Hm.diagonal(dim1=-2, dim2=-1)[dead] = 1.0

    diag_mean = torch.diagonal(Hm, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp(min=1e-6)
    eye = torch.eye(in_dim, device=Hm.device, dtype=torch.float32)
    if Hm.ndim == 3:
        eye = eye.unsqueeze(0)

    # Escalate damping cleanly if Cholesky ever hits numerical non-PD
    d = float(damp_ratio)
    for _ in range(6):
        H_damped = Hm + eye * (d * diag_mean).unsqueeze(-1)
        try:
            L = torch.linalg.cholesky(H_damped)
            H_inv = torch.cholesky_inverse(L)
            H_inv = 0.5 * (H_inv + H_inv.transpose(-1, -2))
            Hinv_chol = torch.linalg.cholesky(H_inv, upper=True)
            h_diag = torch.diagonal(H_damped, dim1=-2, dim2=-1).clamp(min=1e-8)
            return Hinv_chol, h_diag, dead
        except RuntimeError:
            d = max(d * 3.0, 0.05)

    # Ultimate safe fallback: diagonal Hessian
    h_diag = torch.diagonal(Hm, dim1=-2, dim2=-1).clamp(min=1e-6) + d * diag_mean
    Hinv_chol = torch.diag_embed(1.0 / torch.sqrt(h_diag))
    return Hinv_chol, h_diag, dead


def gptq_quantize_batched(
    W_in: torch.Tensor,
    H_in: torch.Tensor,
    bits: float,
    group_size: int = 64,
    damp_ratio: float = 0.03,
    mse_clip: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    """Batched Cholesky-Hessian GPTQ quantization (Frantar et al. 2023) for 1.58/2/3/4/8 bits.

    Args:
      W_in: [B, out_dim, in_dim] weights (already rotated/permuted if desired)
      H_in: [in_dim, in_dim] shared Hessian OR [B, in_dim, in_dim] per-expert Hessian
      bits: 1.58 (symmetric ternary) or 2, 3, 4, 8 (asymmetric)
      group_size: quantization group size along in_dim (also the GPTQ lazy-update block size)
      damp_ratio: relative diagonal damping ratio added to H
      mse_clip: optimize clipping per group minimizing Hessian-diagonal-weighted MSE

    Returns:
      Q_deq: [B, out_dim, in_dim] float32 quantized weights
      q_codes: [B, out_dim, in_dim] int8/int16 exact integer codes ({-1,0,1} or [0, 2^b-1])
      scales_fp16: [B, out_dim, num_groups] float16
      zeros_fp16: [B, out_dim, num_groups] float16 (or None for 1.58-bit ternary)
      eff_g: effective group size used
    """
    W = W_in.float().clone()
    B, out_dim, in_dim = W.shape
    H_shared = H_in.ndim == 2
    eff_g = effective_group_size(in_dim, group_size)
    num_groups = (in_dim + eff_g - 1) // eff_g
    ternary = is_ternary_bits(bits)
    bits_i = 0 if ternary else int(round(bits))
    qmax = 0.0 if ternary else float((1 << bits_i) - 1)

    Hinv_chol, h_diag, dead = cholesky_hessian_inverse_upper(H_in, damp_ratio=damp_ratio)
    if dead.any():
        if H_shared:
            W[:, :, dead] = 0.0
        else:
            W = torch.where(dead.unsqueeze(1), torch.zeros_like(W), W)

    Q_deq = torch.zeros_like(W)
    q_codes = torch.zeros((B, out_dim, in_dim), device=W.device, dtype=torch.int16)
    scales_fp16 = torch.zeros((B, out_dim, num_groups), device=W.device, dtype=torch.float16)
    zeros_fp16 = (
        None
        if ternary
        else torch.zeros((B, out_dim, num_groups), device=W.device, dtype=torch.float16)
    )

    for g_idx, i1 in enumerate(range(0, in_dim, eff_g)):
        i2 = min(i1 + eff_g, in_dim)
        cnt = i2 - i1
        W1 = W[:, :, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)

        if H_shared:
            Hinv1 = Hinv_chol[i1:i2, i1:i2]
            cw = h_diag[i1:i2]
        else:
            Hinv1 = Hinv_chol[:, i1:i2, i1:i2]
            cw = h_diag[:, i1:i2].unsqueeze(1)

        if ternary:
            sc_fp16 = fit_group_ternary_scale(W1, col_weights=cw)  # [B, out, 1]
            scales_fp16[:, :, g_idx] = sc_fp16.squeeze(-1)
            sc_f = sc_fp16.float().clamp(min=1e-7).squeeze(-1)  # [B, out]
        else:
            sc_fp16, zr_fp16 = _fit_group_asymmetric_params(
                W1, bits=bits_i, col_weights=cw, mse_clip=mse_clip
            )
            scales_fp16[:, :, g_idx] = sc_fp16.squeeze(-1)
            assert zeros_fp16 is not None
            zeros_fp16[:, :, g_idx] = zr_fp16.squeeze(-1)
            sc_f = sc_fp16.float().clamp(min=1e-7).squeeze(-1)
            zr_f = zr_fp16.float().squeeze(-1)

        for j in range(cnt):
            w = W1[:, :, j]
            if ternary:
                c = torch.clamp(torch.round(w / sc_f), -1.0, 1.0)
                q = c * sc_f
            else:
                c = torch.clamp(torch.round((w - zr_f) / sc_f), 0.0, qmax)
                q = c * sc_f + zr_f

            q_codes[:, :, i1 + j] = c.to(torch.int16)
            Q1[:, :, j] = q

            if H_shared:
                d_val = Hinv1[j, j].clamp(min=1e-8)
                err = (w - q) / d_val
                if j + 1 < cnt:
                    W1[:, :, j + 1 :] -= err.unsqueeze(-1) * Hinv1[j, j + 1 :].view(1, 1, -1)
            else:
                d_val = Hinv1[:, j, j].clamp(min=1e-8).unsqueeze(-1)
                err = (w - q) / d_val
                if j + 1 < cnt:
                    W1[:, :, j + 1 :] -= err.unsqueeze(-1) * Hinv1[:, j, j + 1 :].unsqueeze(1)
            Err1[:, :, j] = err

        Q_deq[:, :, i1:i2] = Q1
        if i2 < in_dim:
            if H_shared:
                W[:, :, i2:] -= torch.matmul(Err1, Hinv_chol[i1:i2, i2:])
            else:
                W[:, :, i2:] -= torch.bmm(Err1, Hinv_chol[:, i1:i2, i2:])

    return Q_deq, q_codes, scales_fp16, zeros_fp16, eff_g


def pack_gptq_single_matrix(
    q_codes: torch.Tensor,
    scale_fp16: torch.Tensor,
    zero_fp16: torch.Tensor | None,
    bits: float,
    eff_g: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]:
    """Pack single [out_dim, in_dim] GPTQ codes cleanly into exact packed uint8 buffers."""
    if is_ternary_bits(bits):
        packed, orig_cols = pack_trits_base3(q_codes)
        return packed.cpu(), scale_fp16.cpu().contiguous(), None, orig_cols, eff_g
    bits_i = int(round(bits))
    packed, orig_cols = pack_uint_codes(q_codes, bits_i)
    assert zero_fp16 is not None
    return (
        packed.cpu(),
        scale_fp16.cpu().contiguous(),
        zero_fp16.cpu().contiguous(),
        orig_cols,
        eff_g,
    )
