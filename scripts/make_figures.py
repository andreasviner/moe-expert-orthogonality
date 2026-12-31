#!/usr/bin/env python3
"""Figures 1 and 2 of the paper, built from the files in results/.

    python scripts/make_figures.py

Writes figures/fig1_upcycling_svd.{pdf,png} and figures/fig2_activek_pruning.{pdf,png}.

  1. (a) Shared-base SVD and GPTQ perplexity, relative to the uncompressed model, against expert
         similarity c_fn for the upcycled SmolLM2-8x135M checkpoints, with the pretrained MoEs'
         middle-layer c_fn marked. (b) Whitened bfloat16 SVD at 50% memory vs. GPTQ at 20%.
  2. (a) Rescaling factors for uniform router weights (k = 8). (b) Perplexity change of each
         active-expert rule relative to gamma_L1 on five pretrained MoEs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "results"
OUT_DIR = REPO / "figures"

ACTIVE_EXPERT_FILES = {
    "smollm2_360m": "active_experts/smollm2-360m-moe.json",
    "phi_3_8b": "active_experts/phi-tiny-moe.json",
    "olmoe_7b": "active_experts/olmoe.json",
    "qwen15_14b": "active_experts/qwen1.5-moe.json",
}

BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
TEAL = "#66C2A5"
AMBER = "#E69F00"
SKY = "#56B4E9"
CHARCOAL = "#2B2B2B"
SLATE = "#636C76"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "font.size": 10.6,
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.4,
            "axes.edgecolor": CHARCOAL,
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.6,
            "ytick.labelsize": 9.6,
            "xtick.color": CHARCOAL,
            "ytick.color": CHARCOAL,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.framealpha": 0.96,
            "legend.edgecolor": "#D0D7DE",
            "grid.color": "#888888",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def load_json(name: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / name).read_text())


def style_axes(ax: plt.Axes, grid_axis: str = "y", hide_right: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    if hide_right:
        ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.6, alpha=0.25, zorder=0)


def panel_tag(ax: plt.Axes, tag: str, title: str, pad: float = 9.0) -> None:
    ax.set_title(
        f"{tag}  {title}", loc="left", pad=pad, fontsize=11.4, fontweight="bold", color="#1A1A1A"
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


def build_fig1() -> None:
    cm = load_json("compression/smollm2-360m-moe_and_phi-tiny-moe.json")["regimes"]
    cg = load_json("supplementary_checks_1.json")
    hc = load_json("upcycling/kl_ce_curve.json")["checkpoints"]
    u20 = load_json("upcycling/pretraining_summary.json")["checkpoints"]

    gran_base = load_json("compression/granite-1b/baseline.json")["metrics"]["heldout_ppl"]
    gran_gptq = load_json("compression/granite-1b/gptq_k20.json")["metrics"]["heldout_ppl"]
    gran_wdir = load_json("compression/granite-1b/whitened_direct_svd_k50.json")["metrics"][
        "heldout_ppl"
    ]
    gran_wsh = load_json("compression/granite-1b/whitened_shared_svd_k50.json")["metrics"][
        "heldout_ppl"
    ]
    gran_k4 = cg["part4_k4_and_random_cos_ref"]["granite_k4_clustered_mora_k50"]["ppl"]
    gran_wfused = load_json("compression/granite-1b/fused_whitened_direct_svd_k50.json")["metrics"][
        "heldout_ppl"
    ]

    def get_run(runs: list[dict[str, Any]], method: str) -> float:
        for r in runs:
            if r["method"] == method:
                return float(r["heldout_ppl"])
        raise KeyError(method)

    # Panel A: KL+CE checkpoints (0..5), using middle-layer median c_fn for x-axis parity
    # with the seven pretrained MoEs' middle-layer c_fn band.
    hc_cfn = np.array([float(c["geometry"]["func_nn_mid_med"]) for c in hc])
    hc_base = np.array([float(c["runs"]["baseline"]["wt2_ppl"]) for c in hc])
    hc_svd = np.array([float(c["runs"]["shared_svd_k30"]["wt2_ppl"]) for c in hc]) / hc_base
    hc_gptq = np.array([float(c["runs"]["gptq_k20"]["wt2_ppl"]) for c in hc]) / hc_base

    # Continual pretraining endpoints
    cp_keys = [
        ("std_upcycle_r00_10M", "$r=0$"),
        ("std_upcycle_lr15e5_18M", "$r=0.05$\n(low LR)"),
        ("std_upcycle_r05_18M", "$r=0.05$\n(high LR)"),
        ("drop_upcycle_r50_18M", "$r=0.50$"),
    ]
    cp_cfn = np.array([float(u20[k]["geometry"]["func_nn_mid_med"]) for k, _ in cp_keys])
    cp_base = np.array([float(u20[k]["runs"]["baseline"]["wt2_ppl"]) for k, _ in cp_keys])
    cp_svd = (
        np.array([float(u20[k]["runs"]["shared_svd_k30"]["wt2_ppl"]) for k, _ in cp_keys]) / cp_base
    )
    cp_gptq = np.array([float(u20[k]["runs"]["gptq_k20"]["wt2_ppl"]) for k, _ in cp_keys]) / cp_base

    an_ck = u20["spectral_core_anchor_18M"]
    an_cfn = float(an_ck["geometry"]["func_nn_mid_med"])
    an_base = float(an_ck["runs"]["baseline"]["wt2_ppl"])
    an_svd = float(an_ck["runs"]["shared_svd_k30"]["wt2_ppl"]) / an_base
    an_gptq = float(an_ck["runs"]["gptq_k20"]["wt2_ppl"]) / an_base

    def _mid_cfn(path: str, key: str = "layers") -> float:
        d = load_json(path)
        if (
            "summary" in d
            and "boundary_summary" in d["summary"]
            and "L_mid_median" in d["summary"]["boundary_summary"]
        ):
            return float(d["summary"]["boundary_summary"]["L_mid_median"]["func_nn"])
        ls = [L for L in d[key] if "boundary_affine" in L and "func_nn" in L["boundary_affine"]]
        return float(np.median([L["boundary_affine"]["func_nn"] for L in ls[2:-2]]))

    rug_vals = [
        _mid_cfn("geometry/olmoe.json"),
        _mid_cfn("geometry/phi-tiny-moe.json"),
        _mid_cfn("geometry/granite-1b.json"),
        _mid_cfn("geometry/smollm2-360m-moe.json"),
        _mid_cfn("geometry/deepseek-v2-lite.json", "rep_moe_audits"),
        _mid_cfn("geometry/qwen3-30b.json", "rep_layer_audits"),
        _mid_cfn("geometry/qwen1.5-moe.json"),
    ]
    lo_band, hi_band = min(rug_vals), max(rug_vals)

    fig = plt.figure(figsize=(10.6, 5.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.22)

    # ---- Panel A ----
    ax = fig.add_subplot(gs[0, 0])
    style_axes(ax, grid_axis="both")

    ax.axvspan(hi_band, lo_band, color=SKY, alpha=0.32, zorder=0)
    ax.axvline(lo_band, color="#005282", ls=":", lw=1.0, alpha=0.75, zorder=1)
    ax.axvline(hi_band, color="#005282", ls=":", lw=1.0, alpha=0.75, zorder=1)
    ax.text(
        0.240,
        10.5,
        "Pretrained MoEs\n(7 models:\n0.020\u20130.045)",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#004C78",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.30", fc="#EEF6FC", ec="#8EC5E8", lw=0.8),
        zorder=8,
    )
    ax.annotate(
        "",
        xy=(hi_band + 0.008, 10.5),
        xytext=(0.118, 10.5),
        arrowprops=dict(arrowstyle="->", color="#005282", lw=1.1),
        zorder=8,
    )

    ax.axhline(1.0, color=SLATE, ls="--", lw=1.0, alpha=0.75, zorder=2)

    # KL+CE curves
    ax.plot(
        hc_cfn,
        hc_svd,
        color=BLUE,
        marker="o",
        ms=6.2,
        mfc="white",
        mew=1.8,
        lw=2.0,
        ls="--",
        label="Shared SVD 30% (KL+CE)",
        zorder=6,
    )
    ax.plot(
        hc_cfn,
        hc_gptq,
        color=GREEN,
        marker="D",
        ms=5.5,
        mfc="white",
        mew=1.7,
        lw=1.8,
        ls="--",
        label="GPTQ 20% (KL+CE)",
        zorder=5,
    )

    # Continual pretraining markers
    ax.scatter(
        cp_cfn,
        cp_svd,
        color=VERMILION,
        marker="X",
        s=82,
        ec="#4A1A00",
        lw=0.8,
        label="Shared SVD 30% (cont., $r=0, 0.05, 0.5$)",
        zorder=8,
    )
    ax.scatter(
        [an_cfn],
        [an_svd],
        color=AMBER,
        marker="P",
        s=92,
        ec="#4A2A00",
        lw=0.8,
        label="Shared SVD 30% ($r=0.5$, anchored)",
        zorder=8,
    )
    ax.scatter(
        np.append(cp_cfn, an_cfn),
        np.append(cp_gptq, an_gptq),
        color=TEAL,
        marker="s",
        s=46,
        ec="#005A40",
        lw=0.9,
        label="GPTQ 20% (cont. pretrain)",
        zorder=7,
    )

    # Callout for Drop-Upcycling r=0.50 -> anchored
    ax.annotate(
        f"$r=0.50$: {cp_svd[3]:.0f}$\\times$",
        xy=(cp_cfn[3], cp_svd[3]),
        xytext=(0.33, 1180),
        ha="left",
        va="center",
        fontsize=8.0,
        color="#8A2B00",
        fontweight="bold",
        zorder=9,
    )
    ax.annotate(
        f"Anchored: {an_svd:.0f}$\\times$",
        xy=(an_cfn, an_svd),
        xytext=(0.30, 58),
        ha="left",
        va="center",
        fontsize=8.0,
        color="#8A5200",
        fontweight="bold",
        zorder=9,
    )

    ax.set_yscale("log")
    ax.set_xlim(1.04, -0.02)
    ax.set_ylim(0.55, 2500)
    ax.set_xlabel("Middle-Layer Output Cosine $c_{\\mathrm{fn}}$ (reversed)")
    ax.set_ylabel("Relative WT2 PPL (PPL / Base)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}$\\times$"))
    panel_tag(ax, "(a)", "Upcycling (Unwhitened, Unaligned 30% SVD)")

    # Inset for near-copy region [1.015, 0.82]
    axins = inset_axes(
        ax,
        width="43%",
        height="37%",
        loc="upper left",
        bbox_to_anchor=(0.08, 0.01, 0.90, 0.97),
        bbox_transform=ax.transAxes,
    )
    axins.set_facecolor("#FAFBFD")
    axins.grid(True, linestyle="--", linewidth=0.5, alpha=0.35, zorder=0)
    axins.axhline(1.0, color=SLATE, ls="--", lw=0.9, alpha=0.7, zorder=1)
    axins.plot(
        hc_cfn[:2],
        hc_svd[:2],
        color=BLUE,
        marker="o",
        ms=5.0,
        mfc="white",
        mew=1.5,
        lw=1.6,
        ls="--",
        zorder=4,
    )
    axins.plot(
        hc_cfn[:2],
        hc_gptq[:2],
        color=GREEN,
        marker="D",
        ms=4.8,
        mfc="white",
        mew=1.5,
        lw=1.6,
        ls="--",
        zorder=4,
    )
    axins.scatter(
        cp_cfn[:3], cp_svd[:3], color=VERMILION, marker="X", s=62, ec="#4A1A00", lw=0.7, zorder=6
    )
    axins.scatter(
        cp_cfn[:3], cp_gptq[:3], color=TEAL, marker="s", s=36, ec="#005A40", lw=0.8, zorder=5
    )

    axins.annotate(
        "$r=0$",
        xy=(cp_cfn[0], cp_svd[0]),
        xytext=(0.990, 0.945),
        ha="center",
        va="top",
        fontsize=7.4,
        color="#8A2B00",
        fontweight="bold",
    )
    axins.annotate(
        "$r=0.05$\n(low LR)",
        xy=(cp_cfn[1], cp_svd[1]),
        xytext=(0.970, 1.355),
        ha="center",
        va="bottom",
        fontsize=6.9,
        color="#8A2B00",
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#8A2B00", lw=0.7, shrinkA=1, shrinkB=4),
    )
    axins.annotate(
        "$r=0.05$\n(high LR)",
        xy=(cp_cfn[2], cp_svd[2]),
        xytext=(0.858, 0.972),
        ha="center",
        va="top",
        fontsize=6.9,
        color="#8A2B00",
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#8A2B00", lw=0.7, shrinkA=1, shrinkB=4),
    )

    axins.set_xlim(1.015, 0.818)
    axins.set_ylim(0.83, 1.54)
    axins.set_xticks([1.00, 0.95, 0.90, 0.85])
    axins.set_yticks([1.0, 1.2, 1.4])
    axins.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}$\\times$"))
    axins.tick_params(labelsize=7.6)
    for sp in axins.spines.values():
        sp.set_edgecolor("#8C98A8")
        sp.set_linewidth(0.8)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, -0.17),
        ncol=2,
        fontsize=7.6,
        columnspacing=0.75,
        handlelength=1.6,
        borderpad=0.38,
    )

    # ---- Panel B: Clean dot-marker comparison ----
    ax2 = fig.add_subplot(gs[0, 1])
    style_axes(ax2, grid_axis="y")
    r1 = cm["regime1_smollm2_360m_qwen2moe"]["runs"]
    r3 = cm["regime3_phi_tiny_moe_3_8b"]["runs"]
    phi_p2 = cg["part2_phi_whitened_shared_svd"]

    models_b = [
        (
            "SmolLM2\n360M-MoE",
            get_run(r1, "baseline"),
            get_run(r1, "gptq_20pct"),
            get_run(r1, "whitened_direct_k50"),
            get_run(r1, "whitened_svd_k50"),
        ),
        (
            "Phi-tiny\nMoE",
            get_run(r3, "baseline"),
            get_run(r3, "gptq_20pct"),
            phi_p2["whitened_direct_k50_prior"]["wt2_16ch"],
            phi_p2["whitened_shared_k50"]["wt2_16ch"],
        ),
        ("Granite\n1B", gran_base, gran_gptq, gran_wdir, gran_wsh),
    ]
    x = np.arange(len(models_b))
    offs = [-0.26, -0.09, 0.09, 0.26]

    ax2.scatter(
        x + offs[0],
        [m[1] for m in models_b],
        color=CHARCOAL,
        marker="o",
        s=54,
        label="Uncompressed (bf16)",
        zorder=5,
    )
    ax2.scatter(
        x + offs[1],
        [m[2] for m in models_b],
        color=GREEN,
        marker="D",
        s=54,
        label="GPTQ (20% mem., ~3.2 bpw)",
        zorder=5,
    )
    ax2.scatter(
        x + offs[2],
        [m[3] for m in models_b],
        color=BLUE,
        marker="s",
        s=56,
        label="Whitened Direct SVD (50%)",
        zorder=5,
    )
    ax2.scatter(
        x + offs[3],
        [m[4] for m in models_b],
        color=VERMILION,
        marker="^",
        s=64,
        label="Whitened Shared SVD (50%)",
        zorder=5,
    )

    # Extra Granite-1B variants
    ax2.scatter(
        [x[2] + offs[3]],
        [gran_k4],
        color=AMBER,
        marker="P",
        s=74,
        ec="#5C3600",
        lw=0.7,
        label="Granite $K=4$ Shared SVD (50%)",
        zorder=6,
    )
    ax2.scatter(
        [x[2] + offs[2]],
        [gran_wfused],
        color=SKY,
        marker="X",
        s=74,
        ec="#004C78",
        lw=0.7,
        label="Granite Fused Direct SVD (50%)",
        zorder=6,
    )

    # Value labels placed cleanly without collisions
    label_pos = [
        # (model_idx, offset_idx, val, dx, mult, va, color)
        (0, 0, models_b[0][1], 0.0, 0.80, "top", CHARCOAL),
        (0, 1, models_b[0][2], 0.0, 1.16, "bottom", "#00664B"),
        (0, 2, models_b[0][3], -0.02, 0.80, "top", "#004C78"),
        (0, 3, models_b[0][4], 0.02, 1.16, "bottom", "#9A3E00"),
        (1, 0, models_b[1][1], 0.0, 0.80, "top", CHARCOAL),
        (1, 1, models_b[1][2], 0.0, 1.16, "bottom", "#00664B"),
        (1, 2, models_b[1][3], -0.02, 0.80, "top", "#004C78"),
        (1, 3, models_b[1][4], 0.02, 1.16, "bottom", "#9A3E00"),
        (2, 0, models_b[2][1], 0.0, 0.80, "top", CHARCOAL),
        (2, 1, models_b[2][2], 0.0, 1.16, "bottom", "#00664B"),
        (2, 2, models_b[2][3], -0.02, 0.80, "top", "#004C78"),
        (2, 3, models_b[2][4], 0.02, 1.16, "bottom", "#9A3E00"),
    ]
    for mi, oi, val, dx, mult, va, col in label_pos:
        lbl = f"{val:.0f}" if val >= 100 else f"{val:.1f}"
        ax2.text(
            x[mi] + offs[oi] + dx,
            val * mult,
            lbl,
            ha="center",
            va=va,
            fontsize=8.2,
            fontweight="bold",
            color=col,
        )

    ax2.text(
        x[2] + offs[2] + 0.08,
        gran_wfused,
        f"{gran_wfused:.0f}",
        ha="left",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#004C78",
    )
    ax2.text(
        x[2] + offs[3] + 0.08,
        gran_k4,
        f"{gran_k4:.0f}",
        ha="left",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#7A4500",
    )

    ax2.set_yscale("log")
    ax2.set_ylim(8, 1750)
    ax2.set_xlim(-0.55, 2.68)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in models_b], fontsize=9.5)
    ax2.set_ylabel("WT2 Perplexity (log scale)")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.54, -0.17),
        ncol=2,
        fontsize=7.6,
        columnspacing=0.75,
        handlelength=1.4,
        borderpad=0.38,
    )
    panel_tag(ax2, "(b)", "50% Whitened bf16 SVD vs. 20% GPTQ")

    save_fig(fig, "fig1_upcycling_svd")


def build_fig2() -> None:
    ak11 = load_json("active_experts/granite-1b.json")
    ak12 = {key: load_json(path) for key, path in ACTIVE_EXPERT_FILES.items()}

    fig = plt.figure(figsize=(10.6, 6.0))
    outer = gridspec.GridSpec(1, 2, width_ratios=[0.95, 1.85], wspace=0.25, top=0.81)

    # ---- Panel A: Rescaling curves ----
    ax_th = fig.add_subplot(outer[0, 0])
    style_axes(ax_th, grid_axis="both")
    k_ref = 8.0
    f = np.linspace(0.125, 1.0, 240)
    g_mmse = lambda frac, rho: (
        (frac * ((1.0 - rho) + k_ref * rho)) / ((1.0 - rho) + frac * k_ref * rho)
    )
    g_var = lambda frac, rho: np.sqrt(g_mmse(frac, rho))

    ax_th.fill_between(f, f, g_var(f, 0.0), color=SKY, alpha=0.20, zorder=1)
    ax_th.plot(f, f, color=CHARCOAL, ls="--", lw=2.0, label="$\\gamma_{\\mathrm{L1}} = f$")
    ax_th.plot(
        f, g_var(f, 0.0), color=BLUE, lw=2.3, label="$\\gamma_{\\mathrm{L2}} = \\sqrt{f}$ (unif.)"
    )
    for rho, col in [(0.10, GREEN), (0.50, VERMILION)]:
        ax_th.plot(
            f,
            g_var(f, rho),
            color=col,
            lw=2.0,
            label=f"$\\gamma_{{\\mathrm{{var}}}}(\\rho={rho:.2f})$",
        )
        ax_th.plot(
            f,
            g_mmse(f, rho),
            color=col,
            ls="--",
            lw=1.7,
            alpha=0.90,
            label=f"$\\gamma_{{\\mathrm{{MMSE}}}}(\\rho={rho:.2f})$",
        )
    ax_th.axhline(1.0, color=SLATE, ls=":", lw=1.3)
    ax_th.set_xlim(0.10, 1.02)
    ax_th.set_ylim(0.10, 1.07)
    ax_th.set_xlabel("Retained Fraction $f = k'/k$ (uniform $k=8$)")
    ax_th.set_ylabel("Rescaling Factor $\\gamma$")
    ax_th.legend(loc="lower right", fontsize=8.3, borderpad=0.35)
    ax_th.set_title("(a)  Rescaling Curves", loc="left", pad=12, fontsize=11.4, fontweight="bold")

    # ---- Panel B: 5 pretrained MoEs (top: 3 routed-only; bottom: 2 shared-expert centered) ----
    inner_rows = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], hspace=0.70)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=inner_rows[0], wspace=0.40)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=inner_rows[1], wspace=0.34)

    def deco(ax: plt.Axes, title: str, has_shared: bool, loc: str = "left") -> None:
        style_axes(ax, grid_axis="y")
        ax.axhline(0.0, color=AMBER, ls="--", lw=1.5, zorder=2)
        col = GREEN if has_shared else BLUE
        badge = "Shared Exp." if has_shared else "Routed-Only"
        ax.set_title(title, fontsize=9.3, fontweight="bold", pad=24, color="#1A1A1A")
        x_b, ha_b = (0.04, "left") if loc == "left" else (0.96, "right")
        ax.text(
            x_b,
            0.05,
            badge,
            transform=ax.transAxes,
            ha=ha_b,
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color=col,
            bbox=dict(
                boxstyle="round,pad=0.14", fc="#EFFAF5" if has_shared else "#F0F7FC", ec=col, lw=0.6
            ),
        )

    def rel_pct(vals: list[float], l1_vals: list[float]) -> np.ndarray:
        return 100.0 * (np.array(vals) - np.array(l1_vals)) / np.array(l1_vals)

    def plot_rel_series(
        ax: plt.Axes,
        xs: list[int],
        raw_v: list[float],
        l1_v: list[float],
        l2_v: list[float],
        mmse_v: list[float],
        ylim: tuple[float, float],
        offscale_align: dict[int, str] | None = None,
    ) -> None:
        r_raw = rel_pct(raw_v, l1_v)
        r_l2 = rel_pct(l2_v, l1_v)
        r_mm = rel_pct(mmse_v, l1_v)
        y_lo, y_hi = ylim
        span = y_hi - y_lo

        # Plot in-range renormalized points on the continuous dotted curve;
        # for off-scale points (> y_hi), put an upward triangle directly at x = xv on the top edge
        # and anchor the percent label directly above its exact k' marker (zero sideways drift).
        in_x, in_y = [], []
        last_in = None
        for xv, rv in zip(xs, r_raw):
            if rv <= y_hi:
                in_x.append(xv)
                in_y.append(rv)
                last_in = (xv, rv)
            else:
                if last_in is not None:
                    ax.plot(
                        [last_in[0], xv],
                        [last_in[1], y_hi],
                        color=SLATE,
                        ls=":",
                        lw=1.3,
                        alpha=0.65,
                        zorder=2,
                    )
                    last_in = None
                ax.scatter(
                    [xv],
                    [y_hi],
                    color=SLATE,
                    marker="^",
                    s=38,
                    ec=CHARCOAL,
                    lw=0.6,
                    clip_on=False,
                    zorder=7,
                )
                ha_val = (offscale_align or {}).get(xv, "center")
                ax.text(
                    xv,
                    y_hi + 0.045 * span,
                    f"+{rv:.0f}%",
                    ha=ha_val,
                    va="bottom",
                    fontsize=6.7,
                    color=CHARCOAL,
                    fontweight="bold",
                    clip_on=False,
                    zorder=8,
                )
        if in_x:
            ax.plot(in_x, in_y, color=SLATE, ls=":", marker="o", ms=4.0, lw=1.5, zorder=3)

        ax.plot(xs, r_l2, color=BLUE, ls="-", marker="^", ms=5.0, lw=2.0, zorder=5)
        ax.plot(xs, r_mm, color=VERMILION, ls="-", marker="D", ms=4.4, lw=1.8, zorder=6)
        ax.set_ylim(y_lo, y_hi)

    # 1. Granite-1B (7, 6, 5, 4, 3, 2)
    ax1 = fig.add_subplot(top_gs[0, 0])
    ks_g = [7, 6, 5, 4, 3, 2]
    g_runs = ak11["granite"]["runs"]
    plot_rel_series(
        ax1,
        ks_g,
        [g_runs[f"k{k}"]["renorm_raw"]["wt2_ppl"] for k in ks_g],
        [g_runs[f"k{k}"]["ebing_l1_token"]["wt2_ppl"] for k in ks_g],
        [g_runs[f"k{k}"]["ours_l2_token"]["wt2_ppl"] for k in ks_g],
        [g_runs[f"k{k}"]["mmse_corr_token"]["wt2_ppl"] for k in ks_g],
        ylim=(-80, 22),
        offscale_align={3: "right", 2: "left"},
    )
    ax1.invert_xaxis()
    ax1.set_xticks(ks_g)
    ax1.set_xlim(7.45, 1.15)
    ax1.set_xlabel("Active $k'$ ($k=8$)", fontsize=8.8)
    ax1.set_ylabel("$\\Delta$ WT2 PPL vs. $\\gamma_{\\mathrm{L1}}$ (%)", fontsize=9.0)
    deco(ax1, "Granite-1B (base 13.3)", False)

    # 2. OLMoE (6, 4, 2) - matched y-scale (-10, 16) with SmolLM2 & Qwen1.5
    ax2 = fig.add_subplot(top_gs[0, 1])
    om = ak12["olmoe_7b"]
    ks_o = [6, 4, 2]
    plot_rel_series(
        ax2,
        ks_o,
        [om["results_by_k"][str(k)]["renorm_raw"]["wt2_ppl"] for k in ks_o],
        [om["results_by_k"][str(k)]["ebing_l1_token"]["wt2_ppl"] for k in ks_o],
        [om["results_by_k"][str(k)]["ours_l2_token"]["wt2_ppl"] for k in ks_o],
        [om["results_by_k"][str(k)]["mmse_corr_token"]["wt2_ppl"] for k in ks_o],
        ylim=(-10.0, 16.0),
    )
    ax2.invert_xaxis()
    ax2.set_xticks(ks_o)
    ax2.set_xlim(6.55, 1.35)
    ax2.set_xlabel("Active $k'$ ($k=8$)", fontsize=8.8)
    deco(ax2, "OLMoE (base 17.5)", False)

    # 3. Phi-tiny-MoE (2 -> 1)
    ax3 = fig.add_subplot(top_gs[0, 2])
    ph_k1 = ak12["phi_3_8b"]["results_by_k"]["1"]
    l1_ph = ph_k1["ebing_l1_token"]["wt2_ppl"]
    bv = [
        100.0 * (ph_k1[k]["wt2_ppl"] - l1_ph) / l1_ph
        for k in ("renorm_raw", "ours_l2_token", "mmse_corr_token")
    ]
    bx = np.arange(3)
    bars = ax3.bar(bx, bv, width=0.56, color=[SLATE, BLUE, VERMILION], zorder=3)
    for r, v in zip(bars, bv):
        ax3.text(
            r.get_x() + r.get_width() / 2,
            v - 1.5,
            f"{v:.1f}%",
            ha="center",
            va="top",
            fontsize=7.1,
            fontweight="bold",
            color=CHARCOAL,
        )
    ax3.set_xticks(bx)
    ax3.set_xticklabels(["Renorm", "L2", "MMSE"], fontsize=8.2)
    ax3.set_xlim(-0.62, 2.58)
    ax3.set_ylim(-54, 8)
    ax3.set_xlabel("$k=2\\to 1$", fontsize=8.8)
    deco(ax3, "Phi-tiny-MoE (base 18.0)", False, loc="right")

    # 4. SmolLM2-360M-MoE (6, 4, 2) - matched y-scale (-10, 16)
    ax4 = fig.add_subplot(bot_gs[0, 0])
    sm3 = ak12["smollm2_360m"]
    ks_s = [6, 4, 2]
    plot_rel_series(
        ax4,
        ks_s,
        [sm3["results_by_k"][str(k)]["renorm_raw"]["wt2_ppl"] for k in ks_s],
        [sm3["results_by_k"][str(k)]["ebing_l1_token"]["wt2_ppl"] for k in ks_s],
        [sm3["results_by_k"][str(k)]["ours_l2_token"]["wt2_ppl"] for k in ks_s],
        [sm3["results_by_k"][str(k)]["mmse_corr_token"]["wt2_ppl"] for k in ks_s],
        ylim=(-10.0, 16.0),
    )
    ax4.invert_xaxis()
    ax4.set_xticks(ks_s)
    ax4.set_xlim(6.55, 1.45)
    ax4.set_xlabel("Active $k'$ ($k=8$)", fontsize=8.8)
    ax4.set_ylabel("$\\Delta$ WT2 PPL vs. $\\gamma_{\\mathrm{L1}}$ (%)", fontsize=9.0)
    deco(ax4, "SmolLM2-360M-MoE (base 29.3)", True)

    # 5. Qwen1.5-MoE (3, 2, 1) - matched y-scale (-10, 16)
    ax5 = fig.add_subplot(bot_gs[0, 1])
    q15 = ak12["qwen15_14b"]
    ks_q = [3, 2, 1]
    plot_rel_series(
        ax5,
        ks_q,
        [q15["results_by_k"][str(k)]["renorm_raw"]["wt2_ppl"] for k in ks_q],
        [q15["results_by_k"][str(k)]["ebing_l1_token"]["wt2_ppl"] for k in ks_q],
        [q15["results_by_k"][str(k)]["ours_l2_token"]["wt2_ppl"] for k in ks_q],
        [q15["results_by_k"][str(k)]["mmse_corr_token"]["wt2_ppl"] for k in ks_q],
        ylim=(-10.0, 16.0),
    )
    ax5.invert_xaxis()
    ax5.set_xticks(ks_q)
    ax5.set_xlim(3.28, 0.72)
    ax5.set_xlabel("Active $k'$ ($k=4$)", fontsize=8.8)
    deco(ax5, "Qwen1.5-MoE (base 12.0)", True)

    handles = [
        mlines.Line2D(
            [], [], color=AMBER, ls="--", lw=1.7, label="$\\gamma_{\\mathrm{L1}} = f$ (0% ref.)"
        ),
        mlines.Line2D(
            [],
            [],
            color=BLUE,
            ls="-",
            marker="^",
            ms=5.2,
            lw=2.0,
            label="$\\gamma_{\\mathrm{L2}} = f/\\sqrt{q}$",
        ),
        mlines.Line2D(
            [],
            [],
            color=VERMILION,
            ls="-",
            marker="D",
            ms=4.8,
            lw=1.8,
            label="Cal. MMSE ($\\rho_\\ell$)",
        ),
        mlines.Line2D(
            [],
            [],
            color=SLATE,
            ls=":",
            marker="o",
            ms=4.4,
            lw=1.5,
            label="Renormalized ($\\blacktriangle$ = off-scale)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.66, 0.94),
        ncol=4,
        fontsize=8.3,
        columnspacing=0.85,
        handlelength=1.6,
    )
    fig.text(
        0.375,
        0.972,
        "(b)  WT2 PPL Change vs. $\\gamma_{\\mathrm{L1}}$ Across Five Pretrained MoEs (Lower = Better)",
        fontsize=10.2,
        fontweight="bold",
    )

    save_fig(fig, "fig2_activek_pruning")


if __name__ == "__main__":
    configure_style()
    build_fig1()
    build_fig2()
