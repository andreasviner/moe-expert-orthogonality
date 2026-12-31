"""CPU unit tests for the building blocks behind the paper's results. Run with `pytest`."""

import math

import pytest
import torch
import torch.nn.functional as F

from moe_ortho.active_experts import RULES, prune_routing
from moe_ortho.common import apply_expert_permutation, apply_swiglu_scaling
from moe_ortho.compression.alignment import align_experts_permutation
from moe_ortho.compression.gptq import allocate_mixed_precision_bits
from moe_ortho.compression.interpolative import interpolative_form
from moe_ortho.linalg import batched_svd_low_rank, compute_cholesky_whitener
from moe_ortho.quantization import pack_uint_codes, unpack_uint_codes


def swiglu(x, w_gate, w_up, w_down):
    return F.linear(F.silu(F.linear(x, w_gate)) * F.linear(x, w_up), w_down)


@pytest.fixture
def routing():
    torch.manual_seed(0)
    weights = torch.softmax(torch.randn(64, 8), dim=-1)
    index = torch.stack([torch.randperm(32)[:8] for _ in range(64)])
    return weights, index


# --- Active-expert rules (Section 5) -----------------------------------------------------------


def test_l1_rule_keeps_original_weights(routing):
    weights, index = routing
    idx, w = prune_routing(weights, index, 4, "l1")
    top, order = torch.sort(weights, dim=-1, descending=True)
    assert torch.equal(idx, torch.gather(index, -1, order)[:, :4])
    torch.testing.assert_close(w, top[:, :4])


def test_renorm_preserves_weight_sum(routing):
    weights, index = routing
    _, w = prune_routing(weights, index, 3, "renorm")
    torch.testing.assert_close(w.sum(-1), weights.sum(-1))


@pytest.mark.parametrize("k_keep", [1, 2, 4, 6])
def test_rules_reduce_to_closed_forms_at_rho_zero(routing, k_keep):
    weights, index = routing
    p = torch.sort(weights, dim=-1, descending=True).values
    f = p[:, :k_keep].sum(-1, keepdim=True)
    q = p[:, :k_keep].pow(2).sum(-1, keepdim=True) / p.pow(2).sum(-1, keepdim=True)  # kept L2 share
    renorm = prune_routing(weights, index, k_keep, "renorm")[1]
    # gamma_MMSE(0) = gamma_L1 = f and gamma_var(0) = gamma_L2 = f / sqrt(q)
    torch.testing.assert_close(prune_routing(weights, index, k_keep, "mmse", 0.0)[1], renorm * f)
    torch.testing.assert_close(
        prune_routing(weights, index, k_keep, "l2")[1], renorm * f / q.sqrt()
    )
    torch.testing.assert_close(
        prune_routing(weights, index, k_keep, "var", 0.0)[1],
        prune_routing(weights, index, k_keep, "l2")[1],
    )


def test_fully_correlated_experts_need_no_rescaling(routing):
    weights, index = routing
    renorm = prune_routing(weights, index, 2, "renorm")[1]
    for rule in ("var", "mmse"):
        torch.testing.assert_close(prune_routing(weights, index, 2, rule, 1.0)[1], renorm)


def test_keeping_all_experts_is_a_no_op(routing):
    weights, index = routing
    for rule in RULES:
        _, w = prune_routing(weights, index, 8, rule, 0.3)
        torch.testing.assert_close(w, torch.sort(weights, dim=-1, descending=True).values)


# --- SwiGLU symmetries and alignment (Section 4) -----------------------------------------------


def random_expert(d_model=16, d_ff=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(d_ff, d_model, generator=g, dtype=torch.float64),
        torch.randn(d_ff, d_model, generator=g, dtype=torch.float64),
        torch.randn(d_model, d_ff, generator=g, dtype=torch.float64),
    )


def test_permutation_and_scaling_preserve_the_expert_function():
    w_gate, w_up, w_down = random_expert()
    x = torch.randn(32, 16, dtype=torch.float64)
    ref = swiglu(x, w_gate, w_up, w_down)
    perm = torch.randperm(24)
    scale = torch.empty(24, dtype=torch.float64).uniform_(0.5, 2.0) * torch.sign(torch.randn(24))
    out = swiglu(
        x, *apply_swiglu_scaling(*apply_expert_permutation(w_gate, w_up, w_down, perm), scale)
    )
    torch.testing.assert_close(out, ref)


def test_monomial_alignment_preserves_every_expert_function():
    torch.manual_seed(0)
    E, d_model, d_ff = 4, 16, 24
    experts = [random_expert(d_model, d_ff, seed=e) for e in range(E)]
    w_gate, w_up, w_down = (torch.stack([ex[i] for ex in experts]).float() for i in range(3))
    x = torch.randn(256, d_model)
    L_in, _ = compute_cholesky_whitener((x.T @ x) / x.shape[0])
    aligned = align_experts_permutation(
        w_gate,
        w_up,
        w_down,
        match_mode="whitened",
        scale_mode="proto_optimal",
        L_in=L_in,
        num_iters=2,
    )
    for e in range(E):
        ref = swiglu(x, w_gate[e], w_up[e], w_down[e])
        out = swiglu(x, aligned[0][e], aligned[1][e], aligned[2][e])
        assert (out - ref).norm() / ref.norm() < 1e-4


def test_alignment_recovers_a_hidden_permutation_of_one_expert():
    torch.manual_seed(0)
    w_gate, w_up, w_down = (w.float() for w in random_expert())
    perm = torch.randperm(24)
    pg, pu, pd = apply_expert_permutation(w_gate, w_up, w_down, perm)
    aligned = align_experts_permutation(
        torch.stack([w_gate, pg]), torch.stack([w_up, pu]), torch.stack([w_down, pd]), num_iters=2
    )
    resid = (aligned[0][0] - aligned[0][1]).norm() / aligned[0][0].norm()
    assert resid < 1e-5


# --- Low-rank factorizations ---------------------------------------------------------------------


def test_batched_svd_matches_truncated_svd():
    torch.manual_seed(0)
    mats = torch.randn(3, 40, 30)
    A, B = batched_svd_low_rank(mats, 7, svd_device="cpu")
    for e in range(3):
        U, S, Vh = torch.linalg.svd(mats[e], full_matrices=False)
        best = (U[:, :7] * S[:7]) @ Vh[:7]
        assert A[e].shape == (7, 30) and B[e].shape == (40, 7)
        torch.testing.assert_close(B[e] @ A[e], best, atol=1e-4, rtol=1e-4)


def test_interpolative_form_is_exact_and_bounded():
    torch.manual_seed(0)
    U, V = torch.randn(50, 8), torch.randn(8, 30)
    C_rem, V_tilde, perm, inv_perm, info = interpolative_form(U, V)
    rebuilt = torch.cat([V_tilde, C_rem @ V_tilde])[inv_perm]
    torch.testing.assert_close(rebuilt, U @ V, atol=1e-4, rtol=1e-4)
    assert C_rem.abs().max() <= 1.02 + 1e-6
    assert torch.equal(perm[inv_perm], torch.arange(50))


# --- Quantization ------------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_pack_unpack_roundtrip(bits):
    codes = torch.randint(0, 2**bits, (5, 37))
    packed, orig_cols = pack_uint_codes(codes, bits)
    assert packed.dtype == torch.uint8
    assert packed.numel() <= math.ceil(5 * 37 * bits / 8) + 5 * 8
    torch.testing.assert_close(unpack_uint_codes(packed, bits, orig_cols), codes.float())


def test_bit_allocator_respects_budget_and_prefers_sensitive_experts():
    bits = [2, 3, 4]
    costs = [[20, 30, 40]] * 4
    errors = [[8.0, 4.0, 2.0], [1.0, 0.5, 0.25], [1.0, 0.5, 0.25], [1.0, 0.5, 0.25]]
    chosen = allocate_mixed_precision_bits(errors, costs, bits, target_delta_bytes=110)
    spent = sum(c[bits.index(b)] for c, b in zip(costs, chosen))
    assert spent <= 110
    assert chosen[0] == max(chosen)
