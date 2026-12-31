"""Print the paper's empirical tables from the files in results/.

    python scripts/make_tables.py            # all tables below
    python scripts/make_tables.py 2 3 B.6    # selected tables

Covers Tables 2, 3, 4, 5, and 6, and Appendix Tables B.2, B.3, B.6, and B.7.
"""

from __future__ import annotations

import argparse
import json
import statistics
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(rel: str) -> dict:
    return json.loads((RESULTS / rel).read_text())


def granite(config: str) -> float:
    return load(f"compression/granite-1b/{config}.json")["metrics"]["heldout_ppl"]


def half_up(x: float, digits: int) -> str:
    """Round half up from the stored decimal value, as in the paper (85.395 -> 85.40)."""
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def fmt(x: float) -> str:
    if x >= 1e5:
        return f"{x:.1e}"
    if x >= 1000:
        return f"{int(half_up(x, 0)):,}"
    if x >= 100:
        return half_up(x, 1)
    return half_up(x, 2)


def print_table(title: str, header: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    print(f"\n{title}")
    print(
        "  ".join(
            h.ljust(w) if i == 0 else h.rjust(w) for i, (h, w) in enumerate(zip(header, widths))
        )
    )
    for r in rows:
        print(
            "  ".join(
                str(c).ljust(w) if i == 0 else str(c).rjust(w)
                for i, (c, w) in enumerate(zip(r, widths))
            )
        )


def _geom_layers(d: dict) -> list[dict]:
    if "layers" in d:
        return [L for L in d["layers"] if "boundary_affine" in L and "func_nn" in L["boundary_affine"]]
    for key in ("rep_layer_audits", "rep_moe_audits"):
        if key in d:
            return d[key]
    raise KeyError("No layer audit list found")


def _weight_cos_mean(d: dict) -> float:
    if "layers" in d:
        vals = [L["damping"]["weight_cos"] for L in d["layers"] if "damping" in L and "weight_cos" in L["damping"]]
    elif "rep_layer_audits" in d:
        vals = [L["damping"]["weight_cos"] for L in d["rep_layer_audits"]]
    else:
        vals = [L["routed_damping"]["weight_cos"] for L in d["rep_moe_audits"]]
    return statistics.fmean(vals)


def table2() -> None:
    rand_ref = load("supplementary_checks_1.json")["part4_k4_and_random_cos_ref"][
        "random_matrix_cosine_refs"
    ]
    specs = [
        ("Granite-1B", "No", "geometry/granite-1b.json", "granite_1b"),
        ("Phi-tiny-MoE", "No", "geometry/phi-tiny-moe.json", "phi_tiny"),
        ("OLMoE", "No", "geometry/olmoe.json", "olmoe_7b"),
        ("Qwen3-30B", "No", "geometry/qwen3-30b.json", "qwen3_30b"),
        ("SmolLM2-360M-MoE", "Yes", "geometry/smollm2-360m-moe.json", "smollm2_360m"),
        ("Qwen1.5-MoE", "Yes", "geometry/qwen1.5-moe.json", "qwen15_14b"),
        ("DeepSeek-V2-Lite", "Yes", "geometry/deepseek-v2-lite.json", "deepseek_v2_lite"),
    ]
    rows = []
    for label, shared, path, ref_key in specs:
        d = load(path)
        layers = _geom_layers(d)
        mid = layers[2:-2]
        mid_cfn = statistics.median([L["boundary_affine"]["func_nn"] for L in mid])
        mid_pair = statistics.median([L["boundary_affine"]["func_pair_cos"] for L in mid])
        rows.append(
            [
                label,
                shared,
                half_up(_weight_cos_mean(d), 5),
                half_up(rand_ref[ref_key]["random_cos_sd"], 5),
                half_up(mid_cfn, 3),
                half_up(mid_pair, 3),
            ]
        )
    print_table(
        "Table 2: Expert similarity in seven pretrained MoEs",
        ["Model", "Shared?", "Weight cos", "Random SD", "Mid c_fn", "Mid pair cos"],
        rows,
    )


def table3() -> None:
    cross = load("compression/smollm2-360m-moe_and_phi-tiny-moe.json")["regimes"]
    phi_ws = load("supplementary_checks_1.json")["part2_phi_whitened_shared_svd"]

    def run(regime: str, method: str) -> float | None:
        for r in cross[regime]["runs"]:
            if r["method"] == method:
                return r["heldout_ppl"]
        return None

    # Method names in the cross-model file: naive_svd = shared-base SVD, perm_align = monomial
    # alignment, whitened_svd = whitened shared-base SVD, gptq_20pct = GPTQ at 20% memory.
    methods = [
        "baseline",
        "direct_svd_k50",
        "naive_svd_k50",
        "perm_align_k50",
        "whitened_direct_k50",
        "whitened_svd_k50",
        "gptq_20pct",
    ]
    smol = [run("regime1_smollm2_360m_qwen2moe", m) for m in methods]
    phi = [run("regime3_phi_tiny_moe_3_8b", m) for m in methods]
    phi[5] = phi_ws["whitened_shared_k50"]["wt2_16ch"]  # separate batch-size-2 run
    gran = [
        granite(c)
        for c in [
            "baseline",
            "direct_svd_k50",
            "shared_svd_k50",
            "aligned_weight_k50",
            "whitened_direct_svd_k50",
            "whitened_shared_svd_k50",
            "gptq_k20",
        ]
    ]
    print_table(
        "Table 3: WT2 PPL, SVD variants at 50% memory and GPTQ at 20%",
        ["Model", "Base", "Direct", "Shared", "Aligned", "W. direct", "W. shared", "GPTQ"],
        [
            [name, *map(fmt, vals)]
            for name, vals in [
                ("SmolLM2-360M-MoE", smol),
                ("Phi-tiny-MoE", phi),
                ("Granite-1B", gran),
            ]
        ],
    )


def table4() -> None:
    rows = [
        ("Whitened shared-base SVD", "whitened_shared_svd_k50"),
        ("Whitened direct SVD", "whitened_direct_svd_k50"),
        ("Low-rank + 3% sparse", "lowrank_plus_sparse_k50"),
        ("K = 4 clustered shared-base SVD", "clustered_shared_svd_k50"),
        ("Fused whitened direct SVD", "fused_whitened_direct_svd_k50"),
        ("  + 200-step distillation", "distilled_direct_svd_k50"),
        ("MoBE-style shared basis", "mobe_k50"),
        ("Shared gate/up input basis", "shared_input_basis_k50"),
        ("Per-expert interpolative SVD (bare)", "interpolative_svd_k50"),
        ("Per-expert interpolative SVD + gain", "interpolative_svd_gain_k50"),
        ("  + 2 super experts (zero-shot)", "interpolative_svd_super_k50"),
        ("  + 2 super experts & 160-step KD", "interpolative_svd_super_distilled_k50"),
        ("bf16 shared base + int8 factors", "quantized_shared_svd_int8_k50"),
        ("Per-expert int8 interpolative SVD", "interpolative_svd_int8_k50"),
        ("Near-full-rank mixed 8/4/3-bit SVD", "banded_svd_k50"),
        ("bf16 shared base + int4 factors", "quantized_shared_svd_int4_k30"),
        ("bf16 shared base + int4 factors", "quantized_shared_svd_int4_k20"),
        ("Per-expert 3-bit interpolative SVD", "interpolative_svd_3bit_k20"),
        ("Hadamard GPTQ (full-rank)", "gptq_k20"),
    ]
    out = []
    for name, config in rows:
        m = load(f"compression/granite-1b/{config}.json")["metrics"]
        out.append([name, f"{100 * m['expert_keep_ratio']:.1f}", fmt(m["heldout_ppl"])])
    print_table(
        "Table 4: Granite-1B, expert memory (%) and WT2 PPL", ["Method", "Memory", "PPL"], out
    )


def table5() -> None:
    kl_ce = load("upcycling/kl_ce_curve.json")["checkpoints"]
    pre = load("upcycling/pretraining_summary.json")["checkpoints"]
    header = [
        "Checkpoint",
        "wcos",
        "mid c_fn",
        "Base",
        "Shared",
        "Direct",
        "GPTQ",
        "C4 base",
        "C4 shared",
        "C4 GPTQ",
    ]

    def row(label: str, ck: dict) -> list[str]:
        g, r = ck["geometry"], ck["runs"]
        return [
            label,
            f"{g['weight_cos']:.4f}",
            f"{g['func_nn_mid_med']:.4f}",
            fmt(r["baseline"]["wt2_ppl"]),
            fmt(r["shared_svd_k30"]["wt2_ppl"]),
            fmt(r["direct_svd_k30"]["wt2_ppl"]),
            fmt(r["gptq_k20"]["wt2_ppl"]),
            fmt(r["baseline"]["c4_ppl"]),
            fmt(r["shared_svd_k30"]["c4_ppl"]),
            fmt(r["gptq_k20"]["c4_ppl"]),
        ]

    rows = [row("Dense parent (pretraining harness)", pre["dense_parent_r0"])]
    rows += [row(f"KL+CE {ck['label']}", ck) for ck in kl_ce]
    for label, key in [
        ("r = 0 (10.5M)", "std_upcycle_r00_10M"),
        ("r = 0.05, low LR", "std_upcycle_lr15e5_18M"),
        ("r = 0.05, high LR", "std_upcycle_r05_18M"),
        ("r = 0.50 (Drop-Upcycling)", "drop_upcycle_r50_18M"),
        ("r = 0.50, top-10% anchored", "spectral_core_anchor_18M"),
    ]:
        rows.append(row(label, pre[key]))
    print_table("Table 5: upcycled SmolLM2-8x135M, 30% memory SVD and 20% GPTQ", header, rows)


def table6() -> None:
    specs = [
        ("SmolLM2-135M (dense)", "No", "geometry/smollm2-8x135m.json", True),
        ("Granite-1B", "No", "geometry/granite-1b.json", False),
        ("Phi-tiny-MoE", "No", "geometry/phi-tiny-moe.json", False),
        ("OLMoE", "No", "geometry/olmoe.json", False),
        ("Qwen3-30B", "No", "geometry/qwen3-30b.json", False),
        ("SmolLM2-360M-MoE (L30)", "Yes", "geometry/smollm2-360m-moe.json", False),
        ("Qwen1.5-MoE", "Yes", "geometry/qwen1.5-moe.json", False),
        ("DeepSeek-V2-Lite", "Yes", "geometry/deepseek-v2-lite.json", False),
    ]
    rows = []
    for label, shared, path, is_dense in specs:
        last = _geom_layers(load(path))[-1]
        ba = last["boundary_affine"]
        sa = last.get("shared_affine")
        cfn_s = "--" if is_dense else half_up(ba["func_nn"], 2)
        routed_r2 = half_up(ba["Centered_Full_R2"], 2)
        if sa:
            sh_en = half_up(sa["shared_energy_over_total"], 2)
            if "Centered_Full_R2" in sa:
                sh_r2_val = sa["Centered_Full_R2"]
            else:
                sh_r2_val = 1.0 - (1.0 - sa["shared_Full_Affine_R2"]) / (1.0 - sa["shared_Bias_R2"])
            sh_r2 = half_up(sh_r2_val, 2)
        else:
            sh_en = "--"
            sh_r2 = "--"
        rows.append([label, shared, cfn_s, routed_r2, sh_en, sh_r2])
    print_table(
        "Table 6: Last-MoE-layer geometry",
        ["Model", "Shared?", "Last c_fn", "Routed R^2", "Shared energy", "Shared R^2"],
        rows,
    )


def table_b2() -> None:
    probe = load("olmoe_checkpoint_probe.json")["checkpoints"]
    rows = []
    for layer in ("L0", "L15"):
        for _, ck in probe.items():
            p = ck[layer]["probe_30pct"]
            reduction = (
                1 - p["weight_residual_after_alignment"] / p["weight_residual_before_alignment"]
            )
            rows.append(
                [
                    f"{layer} {ck['tokens_b']}B",
                    f"{ck[layer]['func_nn']:.3f}",
                    f"{p['mse_direct_svd']:.4f}",
                    f"{p['mse_aligned_shared_svd']:.4f}",
                    f"{p['mse_whitened_direct_svd']:.4f}",
                    f"{p['mse_whitened_aligned_shared_svd']:.4f}",
                    f"{100 * reduction:.1f}%",
                ]
            )
    print_table(
        "Table B.2: OLMoE checkpoints, relative layer-output MSE at 30% memory",
        ["Layer/tokens", "c_fn", "Direct", "Aligned", "W. direct", "W. aligned", "Resid. cut"],
        rows,
    )


def table_b3() -> None:
    cross = load("compression/smollm2-360m-moe_and_phi-tiny-moe.json")["regimes"]
    spectra = load("granite_spectra.json")
    rows = []
    for label, key in [
        ("SmolLM2-360M-MoE W_g", "regime1_smollm2_360m_qwen2moe"),
        ("Phi-tiny-MoE W_g", "regime3_phi_tiny_moe_3_8b"),
    ]:
        g = cross[key]["geometry"]
        rows.append(
            [
                label,
                half_up(g["eff_rank_ratio_mean"], 3),
                f"{100 * g['sv_top25_mean']:.1f}% / {100 * g['delta_sv_top25_mean']:.1f}%",
                "--",
                "--",
            ]
        )
    for layer, v in spectra.items():
        rows.append(
            [
                f"Granite-1B {layer}",
                f"{v['eff_rank_normalized']:.2f}",
                "--",
                f"{v['whitened_eff_rank']:.1f}",
                half_up(v["whitened_rank_95"], 0),
            ]
        )
    print_table(
        "Table B.3: Expert weight spectra",
        ["Model / Layer", "Norm. eff. rank", "Top-25% Exp/Res", "Whitened eff. rank", "Rank 95%"],
        rows,
    )


def table_b6() -> None:
    modes = ["renorm_raw", "ebing_l1_token", "ours_l2_token", "ours_l2_corr_token", "mmse_corr_token"]
    rows = []

    g = load("active_experts/granite-1b.json")["granite"]
    g_rho = half_up(g["calibration"]["rho_dot_mean"], 3)
    g_base = fmt(g["baseline_k8"]["wt2_ppl"])
    for kp in (7, 6, 5, 4, 3, 2):
        r = g["runs"][f"k{kp}"]
        rows.append(["Granite-1B (No)", f"8->{kp}", g_rho, g_base, *[fmt(r[m]["wt2_ppl"]) for m in modes]])

    for label, path, k_orig, kps in [
        ("OLMoE (No)", "active_experts/olmoe.json", 8, (6, 4, 2)),
        ("Phi-tiny-MoE (No)", "active_experts/phi-tiny-moe.json", 2, (1,)),
        ("SmolLM2-360M-MoE (Yes)", "active_experts/smollm2-360m-moe.json", 8, (6, 4, 2)),
        ("Qwen1.5-MoE (Yes)", "active_experts/qwen1.5-moe.json", 4, (3, 2, 1)),
    ]:
        d = load(path)
        rho = half_up(d["rho_dot_mean"], 3)
        base = fmt(d["baseline_ppl"])
        for kp in kps:
            r = d["results_by_k"][str(kp)]
            rows.append([label, f"{k_orig}->{kp}", rho, base, *[fmt(r[m]["wt2_ppl"]) for m in modes]])

    print_table(
        "Table B.6: WT2 PPL for all 16 active-expert pruning settings",
        ["Model (Shared?)", "k->k'", "rho_bar", "Base", "Renorm", "L1", "L2", "var(rho)", "MMSE(rho)"],
        rows,
    )


def table_b7() -> None:
    modes = ["renorm_raw", "ebing_l1_token", "ours_l2_token", "ours_l2_corr_token", "mmse_corr_token"]
    p3 = load("supplementary_checks_1.json")["part3_residual_norms_c4_activek"]
    rows = []
    for label, key, kps in [
        ("Granite-1B", "granite_1b", (7, 6, 4, 2)),
        ("SmolLM2-360M-MoE", "smollm2_360m", (6, 4, 2)),
    ]:
        by_k = p3[key]["by_k"]
        for kp in kps:
            r = by_k[str(kp)]
            rows.append([label, f"8->{kp}", *[fmt(r[m]["c4"]["ppl"]) for m in modes]])
    print_table(
        "Table B.7: Active-expert pruning on held-out C4 validation text",
        ["Model", "k->k'", "Renorm", "L1", "L2", "var(rho)", "MMSE(rho)"],
        rows,
    )


TABLES = {
    "2": table2,
    "3": table3,
    "4": table4,
    "5": table5,
    "6": table6,
    "B.2": table_b2,
    "B.3": table_b3,
    "B.6": table_b6,
    "B.7": table_b7,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tables", nargs="*", help=f"any of {', '.join(TABLES)} (default: all)")
    selected = parser.parse_args().tables or list(TABLES)
    unknown = [t for t in selected if t not in TABLES]
    if unknown:
        parser.error(f"unknown table(s) {unknown}; choose from {list(TABLES)}")
    for key in selected:
        TABLES[key]()
