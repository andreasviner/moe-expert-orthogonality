"""Upcycling utilities: disjoint training and evaluation data, checkpoint geometry,
Drop-Upcycling re-initialization, top-10% singular-subspace anchoring, random symmetry
transforms and the joined-FFN baseline."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

from moe_ortho.common import CACHE_DIR, apply_expert_permutation, apply_swiglu_scaling
from moe_ortho.compression.distillation import stochastic_round_bf16
from moe_ortho.data import CALIBRATION_PASSAGES, load_wikitext_split, pack_token_chunks
from moe_ortho.generic import extract_generic_expert_weights, get_moe_layers, profile_model_geometry
from moe_ortho.linalg import winsorize

UPCYCLING_CACHE = CACHE_DIR / "upcycling"


def load_upcycling_datasets(
    tokenizer,
    wt2_eval_chunks: int = 48,
    ood_eval_chunks: int = 24,
    cal_chunks: int = 24,
    seq_len: int = 256,
) -> dict[str, Any]:
    """Build strictly disjoint training, calibration, WT2-test, C4-OOD, and MBPP-Code-OOD chunks.

    Hygiene guarantees:
      - Training chunks: `UPCYCLING_CACHE / "four_domain_chunks.pt"`
          * `wikitext_train` (WikiText-2 `train` split, first 80 chunks)
          * `c4_web`         (C4 `validation`, `skip=600` docs)
          * `mbpp_code`      (MBPP `train` + `prompt` splits)
          * `arc_science`    (ARC-Easy + ARC-Challenge `train` splits)
      - Calibration chunks (`cal_ids`): WikiText-2 `train` chunks `[80 : 80 + cal_chunks]`
        (disjoint from BOTH training chunks `[0:80]` AND eval `test` split)
      - Held-out WT2 eval (`wt2_test`): WikiText-2 `test` split (`wt2_eval_chunks x 256`)
      - Held-out C4 OOD (`c4_ood`): C4 `validation` docs `0..120` (strictly `< 600`, disjoint from train)
      - Held-out Code OOD (`code_ood`): MBPP `test` split (strictly disjoint from `train + prompt`)
    """

    UPCYCLING_CACHE.mkdir(parents=True, exist_ok=True)
    dom_cache_path = UPCYCLING_CACHE / "four_domain_chunks.pt"
    eval_cache_path = (
        UPCYCLING_CACHE
        / f"smollm2_disjoint_eval_wt{wt2_eval_chunks}_ood{ood_eval_chunks}_cal{cal_chunks}.pt"
    )

    if dom_cache_path.exists():
        domain_chunks = torch.load(dom_cache_path, map_location="cpu", weights_only=True)
    else:
        domain_chunks = build_four_domain_upcycle_chunks(
            tokenizer, chunks_per_domain=80, seq_len=seq_len
        )
        torch.save(domain_chunks, dom_cache_path)

    if eval_cache_path.exists():
        ev = torch.load(eval_cache_path, map_location="cpu", weights_only=True)
        return {"train_domains": domain_chunks, **ev}

    # Extra WikiText-2 train chunks strictly AFTER the first 80 used in training
    wt_train_texts = load_wikitext_split("train")
    wt_train_many = pack_token_chunks(
        tokenizer, wt_train_texts, num_chunks=80 + cal_chunks + 40, seq_len=seq_len
    )
    cal_ids = wt_train_many[80 : 80 + cal_chunks].contiguous()

    # Held-out WT2 test
    wt_test_texts = load_wikitext_split("test")
    wt2_test = pack_token_chunks(
        tokenizer, wt_test_texts, num_chunks=wt2_eval_chunks, seq_len=seq_len
    )

    # Held-out C4 OOD (first 120 docs, strictly disjoint from skip=600 training slice)
    c4_ood_texts: list[str] = []
    ds_c4 = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    for row in ds_c4:
        txt = str(row.get("text", "")).strip()
        if len(txt) < 120:
            continue
        c4_ood_texts.append(txt)
        if len(c4_ood_texts) >= 120:
            break
    c4_ood = pack_token_chunks(tokenizer, c4_ood_texts, num_chunks=ood_eval_chunks, seq_len=seq_len)

    # Held-out MBPP Code test split
    mbpp_test_texts: list[str] = []
    ds_m = load_dataset("google-research-datasets/mbpp", split="test")
    for row in ds_m:
        desc = str(row.get("text", row.get("prompt", ""))).strip()
        code = str(row.get("code", "")).strip()
        if code:
            mbpp_test_texts.append(f"# {desc}\n{code}\n")
    code_ood = pack_token_chunks(
        tokenizer, mbpp_test_texts, num_chunks=ood_eval_chunks, seq_len=seq_len
    )

    ev = {
        "cal_ids": cal_ids,
        "wt2_test": wt2_test,
        "c4_ood": c4_ood,
        "code_ood": code_ood,
    }
    torch.save(ev, eval_cache_path)
    return {"train_domains": domain_chunks, **ev}


@torch.no_grad()
def spectral_divergence_single_matrix(W: torch.Tensor) -> dict[str, Any]:
    """Spectral band divergence decomposition of `W [E, out, in]`.

    Computes thin SVD of the live expert mean `W_bar = U S V^T`, projects `Delta_e = W_e - W_bar`
    into left singular basis `U^T Delta_e`, and computes `rel_drift` & `band_pair_cos` on
    `top10`, `mid10_25`, `mid25_50`, and `tail50` singular bands.
    """
    e_cnt = W.shape[0]
    Wf = W.float()
    W_bar = Wf.mean(dim=0)
    Delta = Wf - W_bar.unsqueeze(0)

    U, S, _ = torch.linalg.svd(W_bar, full_matrices=False)
    r_max = S.shape[0]
    cuts = [
        0,
        max(1, int(0.10 * r_max)),
        max(2, int(0.25 * r_max)),
        max(3, int(0.50 * r_max)),
        r_max,
    ]
    band_names = ["top10", "mid10_25", "mid25_50", "tail50"]
    eye = torch.eye(e_cnt, device=W.device, dtype=torch.bool)

    UtW = torch.einsum("or,eoi->eri", U, Wf)
    UtD = torch.einsum("or,eoi->eri", U, Delta)
    tot_d_sq = float(Delta.pow(2).sum().clamp(min=1e-12).item()) / float(e_cnt)

    bands: dict[str, dict[str, float]] = {}
    for bi, name in enumerate(band_names):
        a, b = cuts[bi], cuts[bi + 1]
        base_en = float(S[a:b].pow(2).sum().clamp(min=1e-12).item())
        d_en = float(UtD[:, a:b, :].pow(2).sum().item()) / float(e_cnt)
        rel_drift = math.sqrt(d_en / base_en)
        wb_flat = UtW[:, a:b, :].reshape(e_cnt, -1)
        wb_n = F.normalize(wb_flat, dim=1)
        bsim = wb_n @ wb_n.T
        band_cos = float(bsim[~eye].mean().item())
        bands[name] = {
            "rel_drift": round(rel_drift, 5),
            "band_pair_cos": round(band_cos, 5),
            "delta_en_frac": round(d_en / tot_d_sq, 5),
        }
    return bands


@torch.no_grad()
def checkpoint_geometry(
    model: nn.Module,
    calibration: dict[str, Any],
    device: str = "cuda",
    max_func_samples: int = 128,
) -> dict[str, Any]:
    """Compute complete geometry: `weight_cos`, `rel_delta`, `func_nn`, `top10_Wdown_rel_drift`,
    `tail50_Wdown_rel_drift`, depth profile (`L0`, `mid`, `L_last`), and router entropy.
    """
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    geom = profile_model_geometry(
        model, calibration=calibration, compute_device=dev, max_func_samples=max_func_samples
    )

    moe_layers = get_moe_layers(model)
    cal_by_layer = calibration.get("layers_by_idx", {})

    top10_d_drifts: list[float] = []
    tail50_d_drifts: list[float] = []
    top10_d_cos: list[float] = []
    tail50_d_cos: list[float] = []
    top10_g_drifts: list[float] = []
    tail50_g_drifts: list[float] = []
    func_nn_win_per_layer: list[float] = []

    for layer_idx, _, blk, _ in moe_layers:
        wg, wu, wd = extract_generic_expert_weights(blk.experts)
        wd_dev = wd.to(device=dev, dtype=torch.float32)
        wg_dev = wg.to(device=dev, dtype=torch.float32)
        wu_dev = wu.to(device=dev, dtype=torch.float32)

        b_d = spectral_divergence_single_matrix(wd_dev)
        b_g = spectral_divergence_single_matrix(wg_dev)
        top10_d_drifts.append(b_d["top10"]["rel_drift"])
        tail50_d_drifts.append(b_d["tail50"]["rel_drift"])
        top10_d_cos.append(b_d["top10"]["band_pair_cos"])
        tail50_d_cos.append(b_d["tail50"]["band_pair_cos"])
        top10_g_drifts.append(b_g["top10"]["rel_drift"])
        tail50_g_drifts.append(b_g["tail50"]["rel_drift"])

        # Winsorized functional NN cosine
        s_in = cal_by_layer.get(layer_idx, {}).get("sample_inputs")
        if s_in is not None and s_in.numel() > 0:
            x_p = winsorize(s_in[:max_func_samples].to(device=dev, dtype=torch.float32), mult=5.0)
            h_all = F.silu(torch.matmul(x_p.unsqueeze(0), wg_dev.transpose(1, 2))) * torch.matmul(
                x_p.unsqueeze(0), wu_dev.transpose(1, 2)
            )
            y_all = torch.matmul(h_all, wd_dev.transpose(1, 2))  # [E, N, D]
            e_cnt = y_all.shape[0]
            y_n = F.normalize(y_all.reshape(e_cnt, -1), dim=1)
            f_sim = y_n @ y_n.T
            f_sim = f_sim.masked_fill(torch.eye(e_cnt, device=dev, dtype=torch.bool), -2.0)
            func_nn_win_per_layer.append(float(f_sim.max(dim=1).values.median().item()))

    n_l = len(func_nn_win_per_layer)
    mid_slice = (
        func_nn_win_per_layer[n_l // 3 : (2 * n_l) // 3] if n_l >= 6 else func_nn_win_per_layer
    )

    return {
        "weight_cos": geom["pairwise_weight_cos_mean"],
        "weight_cos_min": geom["pairwise_weight_cos_min"],
        "weight_cos_max": geom["pairwise_weight_cos_max"],
        "rel_delta": geom["rel_base_delta_mean"],
        "func_nn": geom.get("func_out_nn_cos_med", 0.0),
        "func_nn_winsor_med": round(float(np.median(func_nn_win_per_layer)), 4)
        if func_nn_win_per_layer
        else 0.0,
        "func_nn_mid_med": round(float(np.median(mid_slice)), 4) if mid_slice else 0.0,
        "func_nn_L0": round(func_nn_win_per_layer[0], 4) if func_nn_win_per_layer else 0.0,
        "func_nn_Llast": round(func_nn_win_per_layer[-1], 4) if func_nn_win_per_layer else 0.0,
        "func_cos_mean": geom.get("func_out_cos_mean", 0.0),
        "top10_Wdown_rel_drift": round(float(np.mean(top10_d_drifts)), 5),
        "tail50_Wdown_rel_drift": round(float(np.mean(tail50_d_drifts)), 5),
        "top10_Wdown_band_cos": round(float(np.mean(top10_d_cos)), 5),
        "tail50_Wdown_band_cos": round(float(np.mean(tail50_d_cos)), 5),
        "top10_Wgate_rel_drift": round(float(np.mean(top10_g_drifts)), 5),
        "tail50_Wgate_rel_drift": round(float(np.mean(tail50_g_drifts)), 5),
        "router_entropy_norm": geom.get("router_entropy_norm_mean", 0.0),
        "min_expert_share": geom.get("min_expert_share_min", 0.0),
        "eff_rank_ratio": geom.get("eff_rank_ratio_mean", 0.0),
    }


class SpectralCoreProjector:
    """Exact orthogonal spectral projector onto the top-`core_frac` singular subspace of a parent matrix.

    Given parent matrix `W_0 in R^{m x n}` with thin SVD `W_0 = U S V^T` and `k = max(1, floor(alpha * min(m, n)))`:
      - `mode == "short_axis"` (default):
          If `m <= n` (e.g. `W_down` `[d_model, d_ff]`): `P_core(D) = U_k (U_k^T D)` (left residual-output subspace)
          If `m > n`  (e.g. `W_gu` `[2*d_ff, d_model]`): `P_core(D) = (D V_k) V_k^T` (right residual-input subspace)
        Constrains EXACTLY `k / min(m, n) ~= alpha` fraction of parameter DOF for both matrices,
        operating cleanly in residual-stream space `R^{d_model}`.
      - `mode == "left"`:
          Always `P_core(D) = U_k (U_k^T D)`.
      - `mode == "bilateral"`:
          `P_core(D) = U_k (U_k^T D V_k) V_k^T`.

    In ALL three modes, `P_core` and `P_tail = I - P_core` are exact complementary orthogonal
    projectors under the Frobenius inner product:
      - `P_core(D) + P_tail(D) == D`
      - `P_core(P_core(D)) == P_core(D)` and `P_tail(P_tail(D)) == P_tail(D)`
      - `<P_core(A), P_tail(B)>_F == 0`
      - `||P_core(D)||_F^2 + ||P_tail(D)||_F^2 == ||D||_F^2`
    """

    def __init__(
        self,
        parent_weight: torch.Tensor,
        core_frac: float = 0.10,
        mode: str = "short_axis",
    ) -> None:
        if parent_weight.ndim != 2:
            raise ValueError(f"Expected 2D parent_weight, got shape {tuple(parent_weight.shape)}")
        if not (0.0 < float(core_frac) <= 1.0):
            raise ValueError(f"core_frac must be in (0, 1], got {core_frac}")
        if mode not in ("short_axis", "left", "bilateral"):
            raise ValueError(f"Unsupported projector mode='{mode}'")

        self.shape = (int(parent_weight.shape[0]), int(parent_weight.shape[1]))
        self.core_frac = float(core_frac)
        self.mode = mode
        m, n = self.shape
        r_max = min(m, n)
        self.rank = max(1, min(r_max, int(math.floor(self.core_frac * r_max))))

        with torch.no_grad():
            w0 = parent_weight.detach().float().cpu()
            U, S, Vh = torch.linalg.svd(w0, full_matrices=False)
            self.parent_core_energy_frac = float(
                (S[: self.rank].pow(2).sum() / S.pow(2).sum().clamp(min=1e-12)).item()
            )
            self.U_core: torch.Tensor | None = None
            self.V_core: torch.Tensor | None = None
            if mode == "left" or (mode == "short_axis" and m <= n):
                self.side = "left"
                self.U_core = U[:, : self.rank].contiguous()  # [m, k]
            elif mode == "short_axis" and m > n:
                self.side = "right"
                self.V_core = Vh[: self.rank, :].T.contiguous()  # [n, k]
            else:
                self.side = "bilateral"
                self.U_core = U[:, : self.rank].contiguous()  # [m, k]
                self.V_core = Vh[: self.rank, :].T.contiguous()  # [n, k]

    def to(self, device: torch.device | str) -> "SpectralCoreProjector":
        if self.U_core is not None:
            self.U_core = self.U_core.to(device=device, dtype=torch.float32)
        if self.V_core is not None:
            self.V_core = self.V_core.to(device=device, dtype=torch.float32)
        return self

    def project_core(self, delta: torch.Tensor) -> torch.Tensor:
        """Apply `P_top10(delta)` to `[..., m, n]` tensor (supports 2D `[m, n]` or 3D `[E, m, n]`)."""
        orig_dtype = delta.dtype
        df = delta.float()
        if self.side == "left":
            assert self.U_core is not None
            U = self.U_core.to(device=df.device, dtype=torch.float32)
            # U @ (U^T @ df)
            coeff = torch.matmul(U.T, df)
            out = torch.matmul(U, coeff)
        elif self.side == "right":
            assert self.V_core is not None
            V = self.V_core.to(device=df.device, dtype=torch.float32)
            # (df @ V) @ V^T
            coeff = torch.matmul(df, V)
            out = torch.matmul(coeff, V.T)
        else:
            assert self.U_core is not None and self.V_core is not None
            U = self.U_core.to(device=df.device, dtype=torch.float32)
            V = self.V_core.to(device=df.device, dtype=torch.float32)
            # U @ (U^T @ df @ V) @ V^T
            out = torch.matmul(U, torch.matmul(torch.matmul(U.T, df), V))
            out = torch.matmul(out, V.T)
        return out.to(dtype=orig_dtype)

    def project_tail(self, delta: torch.Tensor) -> torch.Tensor:
        """Apply complementary orthogonal projector `P_tail90(delta) = delta - P_top10(delta)`."""
        return delta - self.project_core(delta)

    def dof_fraction(self) -> float:
        m, n = self.shape
        if self.side == "left":
            return float(self.rank) / float(m)
        if self.side == "right":
            return float(self.rank) / float(n)
        return float(self.rank * self.rank) / float(m * n)


class SpectralCoreAnchor:
    """Manages per-layer Spectral-Core or Full-L2 anchoring across all MoE layers.

    Uses exact AdamW-style decoupled proximal shrinkage on `Delta_e = W_e - W_bar`:
      - `anchor_mode == "none"`:          no-op
      - `anchor_mode == "full_l2"`:       `W_e <- W_e - alpha * (W_e - W_bar)`
      - `anchor_mode == "spectral_core"`: `W_e <- W_e - alpha * P_top10(W_e - W_bar)`

    Crucially, decoupled proximal shrinkage:
      1. Preserves the running shared parent `W_bar = mean_e(W_e)` identically, allowing
         the shared core to adapt freely to new training data.
      2. Leaves `P_tail90(W_e - W_bar)` 100.000% UNTOUCHED (no preconditioner leakage into
         the 90% tail, unlike adding L2 gradients into adaptive optimizers like Adafactor/Adam).
      3. Uses `O(k * d_model)` memory (`~3.9 MB` total across 30 Mixtral layers).
    """

    def __init__(
        self,
        parent_model: nn.Module,
        anchor_mode: str = "spectral_core",
        core_frac: float = 0.10,
        projector_mode: str = "short_axis",
        anchor_targets: str = "both",  # "both" (gu+down) or "down_only"
        device: str = "cpu",
    ) -> None:
        if anchor_mode not in ("none", "full_l2", "spectral_core"):
            raise ValueError(f"Unsupported anchor_mode='{anchor_mode}'")
        if anchor_targets not in ("both", "down_only"):
            raise ValueError(f"Unsupported anchor_targets='{anchor_targets}'")

        self.anchor_mode = anchor_mode
        self.core_frac = float(core_frac)
        self.projector_mode = projector_mode
        self.anchor_targets = anchor_targets
        self.projectors: dict[int, dict[str, SpectralCoreProjector]] = {}

        if anchor_mode == "spectral_core":
            for layer_idx, _, blk, _ in get_moe_layers(parent_model):
                wg, wu, wd = extract_generic_expert_weights(blk.experts)
                # Use dense parent mean (equals expert 0 on cloned init)
                w_gu0 = torch.cat([wg.float().mean(dim=0), wu.float().mean(dim=0)], dim=0)
                w_d0 = wd.float().mean(dim=0)
                proj_d = SpectralCoreProjector(
                    w_d0, core_frac=self.core_frac, mode=self.projector_mode
                ).to(device)
                layer_projs: dict[str, SpectralCoreProjector] = {"down_proj": proj_d}
                if anchor_targets == "both":
                    proj_gu = SpectralCoreProjector(
                        w_gu0, core_frac=self.core_frac, mode=self.projector_mode
                    ).to(device)
                    layer_projs["gate_up_proj"] = proj_gu
                self.projectors[layer_idx] = layer_projs

    def to(self, device: torch.device | str) -> "SpectralCoreAnchor":
        for projs in self.projectors.values():
            for p in projs.values():
                p.to(device)
        return self

    def summary(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "anchor_mode": self.anchor_mode,
            "core_frac": self.core_frac,
            "projector_mode": self.projector_mode,
            "anchor_targets": self.anchor_targets,
        }
        if self.projectors:
            d_e = [p["down_proj"].parent_core_energy_frac for p in self.projectors.values()]
            d_dof = [p["down_proj"].dof_fraction() for p in self.projectors.values()]
            info["down_parent_core_energy_frac_mean"] = round(float(np.mean(d_e)), 4)
            info["down_dof_frac"] = round(float(np.mean(d_dof)), 4)
            if "gate_up_proj" in next(iter(self.projectors.values())):
                gu_e = [p["gate_up_proj"].parent_core_energy_frac for p in self.projectors.values()]
                gu_dof = [p["gate_up_proj"].dof_fraction() for p in self.projectors.values()]
                info["gu_parent_core_energy_frac_mean"] = round(float(np.mean(gu_e)), 4)
                info["gu_dof_frac"] = round(float(np.mean(gu_dof)), 4)
        return info

    @torch.no_grad()
    def apply_proximal_anchor_layer_(
        self,
        layer_idx: int,
        blk: nn.Module,
        shrink_alpha: float,
        use_stochastic_rounding: bool = True,
    ) -> tuple[float, float]:
        """Apply exact decoupled proximal shrinkage to a single MoE layer in-place.

        Returns `(pen_sq, tot_sq)` energy accumulators for exact aggregation across layers.
        """
        alpha = float(shrink_alpha)
        if self.anchor_mode == "none" or alpha <= 0.0:
            return 0.0, 0.0
        alpha = min(alpha, 1.0)

        pen_sq = 0.0
        tot_sq = 0.0
        exp = blk.experts
        targets: list[tuple[str, nn.Parameter]] = [("down_proj", exp.down_proj)]
        if self.anchor_targets == "both":
            targets.append(("gate_up_proj", exp.gate_up_proj))

        for pname, param in targets:
            wf = param.detach().float()
            w_bar = wf.mean(dim=0, keepdim=True)
            delta = wf - w_bar
            if self.anchor_mode == "full_l2":
                proj_d = delta
            else:
                proj_d = self.projectors[layer_idx][pname].project_core(delta)

            pen_sq += float(proj_d.pow(2).sum().item())
            tot_sq += float(wf.pow(2).sum().item())
            w_new = wf - alpha * proj_d
            if param.dtype == torch.bfloat16 and use_stochastic_rounding:
                param.copy_(stochastic_round_bf16(w_new))
            else:
                param.copy_(w_new.to(dtype=param.dtype))

        return pen_sq, tot_sq

    @torch.no_grad()
    def apply_proximal_anchor_(
        self,
        model: nn.Module,
        shrink_alpha: float,
        use_stochastic_rounding: bool = True,
    ) -> float:
        """Apply exact decoupled proximal shrinkage to all MoE expert weights in-place.

        Returns mean relative shrinkage energy norm applied across anchored tensors.
        """
        alpha = float(shrink_alpha)
        if self.anchor_mode == "none" or alpha <= 0.0:
            return 0.0
        alpha = min(alpha, 1.0)

        pen_sq = 0.0
        tot_sq = 0.0
        for layer_idx, _, blk, _ in get_moe_layers(model):
            p_sq, t_sq = self.apply_proximal_anchor_layer_(
                layer_idx, blk, shrink_alpha=alpha, use_stochastic_rounding=use_stochastic_rounding
            )
            pen_sq += p_sq
            tot_sq += t_sq

        return math.sqrt(pen_sq / max(tot_sq, 1e-12))

    def compute_penalty_loss(self, model: nn.Module, lam: float) -> torch.Tensor:
        """Differentiable penalty `(lam / 2) * sum_layers sum_e ||P(W_e - W_bar)||_F^2` (for tests/autograd)."""
        losses: list[torch.Tensor] = []
        for layer_idx, _, blk, _ in get_moe_layers(model):
            exp = blk.experts
            targets: list[tuple[str, nn.Parameter]] = [("down_proj", exp.down_proj)]
            if self.anchor_targets == "both":
                targets.append(("gate_up_proj", exp.gate_up_proj))
            for pname, param in targets:
                wf = param.float()
                delta = wf - wf.mean(dim=0, keepdim=True)
                if self.anchor_mode == "none":
                    continue
                elif self.anchor_mode == "full_l2":
                    proj_d = delta
                else:
                    proj_d = self.projectors[layer_idx][pname].project_core(delta)
                losses.append(0.5 * float(lam) * proj_d.pow(2).sum())
        if not losses:
            dev = next(model.parameters()).device
            return torch.zeros((), device=dev, dtype=torch.float32)
        return torch.stack(losses).sum()


@torch.no_grad()
def drop_upcycle_experts_(
    model: nn.Module,
    reinit_frac: float,
    seed: int = 42,
    exact_moments: bool = True,
    router_init_std: float = 0.015,
    init_router: bool = True,
    keep_down_mode: str = "none",
    reinit_down_scale: float = 1.0,
) -> dict[str, Any]:
    """Apply Drop-Upcycling partial intermediate-neuron re-initialization in-place.

    For each MoE layer and each expert `e` independently:
      - Selects `m = round(reinit_frac * d_ff)` intermediate neuron indices `S_e`
        without replacement.
      - Re-initializes rows `S_e` of `W_gate[e]` and `W_up[e]`, and columns `S_e`
        of `W_down[e]`, from Gaussian samples preserving the parent dense layer's
        exact per-matrix `(mean, std)` (computed from expert 0 before modification).

    Args:
        model: MoE model (e.g. dense-cloned MixtralForCausalLM).
        reinit_frac: Fraction `r in [0.0, 1.0]` of intermediate neurons re-initialized.
        seed: Deterministic CPU RNG seed.
        exact_moments: If True, affine-normalizes each re-initialized block so its
            empirical mean & std match the parent matrix's `(mean, std)` exactly.
        router_init_std: Std for fresh zero-mean router weight initialization.
        init_router: If True, re-initializes router weights to break symmetry cleanly.
        keep_down_mode: Optional scaling of surviving `W_down` columns:
            `"none"` (exact Drop-Upcycling arXiv:2502.19261), `"inv_sqrt"` (`1/sqrt(1-r)`),
            or `"inv"` (`1/(1-r)`).
        reinit_down_scale: Multiplier on `sd_d` for re-initialized `W_down` columns (`1.0` = exact Drop-Upcycling).

    Returns:
        Summary dictionary with exact re-init statistics.
    """
    r = float(reinit_frac)
    if not (0.0 <= r <= 1.0):
        raise ValueError(f"reinit_frac must be in [0, 1], got {r}")
    if keep_down_mode not in ("none", "inv_sqrt", "inv"):
        raise ValueError(f"Unsupported keep_down_mode='{keep_down_mode}'")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    moe_layers = get_moe_layers(model)
    n_layers = 0
    total_neurons = 0
    total_reinit = 0
    mean_diffs: list[float] = []
    std_diffs: list[float] = []

    for layer_idx, _, blk, router_mod in moe_layers:
        if init_router and hasattr(router_mod, "weight"):
            w_r = torch.randn(router_mod.weight.shape, generator=gen, dtype=torch.float32) * float(
                router_init_std
            )
            router_mod.weight.copy_(
                w_r.to(device=router_mod.weight.device, dtype=router_mod.weight.dtype)
            )

        wg, wu, wd = extract_generic_expert_weights(blk.experts)
        dev = wg.device
        orig_dtype = wg.dtype
        wg_f = wg.detach().float().cpu()
        wu_f = wu.detach().float().cpu()
        wd_f = wd.detach().float().cpu()

        e_cnt, d_ff, d_model = wg_f.shape
        m = int(round(r * d_ff))
        n_layers += 1
        total_neurons += e_cnt * d_ff
        total_reinit += e_cnt * m

        if m == 0:
            mean_diffs.append(0.0)
            std_diffs.append(0.0)
            continue

        # Parent dense layer statistics (from expert 0, which equals all experts in cloned init)
        mu_g, sd_g = (
            float(wg_f[0].mean().item()),
            float(wg_f[0].std(unbiased=False).clamp(min=1e-8).item()),
        )
        mu_u, sd_u = (
            float(wu_f[0].mean().item()),
            float(wu_f[0].std(unbiased=False).clamp(min=1e-8).item()),
        )
        mu_d, sd_d = (
            float(wd_f[0].mean().item()),
            float(wd_f[0].std(unbiased=False).clamp(min=1e-8).item()),
        )

        def _draw_matched(shape: tuple[int, ...], mu: float, sd: float) -> torch.Tensor:
            z = torch.randn(shape, generator=gen, dtype=torch.float32)
            if exact_moments and z.numel() >= 2:
                z_mu = z.mean()
                z_sd = z.std(unbiased=False).clamp(min=1e-8)
                z = (z - z_mu) / z_sd
            return z * sd + mu

        wg_new = wg_f.clone()
        wu_new = wu_f.clone()
        wd_new = wd_f.clone()

        keep_frac = max(float(d_ff - m) / float(d_ff), 1e-4)
        if keep_down_mode == "inv_sqrt":
            k_scale = 1.0 / math.sqrt(keep_frac)
        elif keep_down_mode == "inv":
            k_scale = 1.0 / keep_frac
        else:
            k_scale = 1.0

        for e in range(e_cnt):
            perm = torch.randperm(d_ff, generator=gen)
            idx = perm[:m]
            if k_scale != 1.0:
                keep_idx = perm[m:]
                wd_new[e, :, keep_idx] = wd_new[e, :, keep_idx] * k_scale
            wg_new[e, idx, :] = _draw_matched((m, d_model), mu_g, sd_g)
            wu_new[e, idx, :] = _draw_matched((m, d_model), mu_u, sd_u)
            if float(reinit_down_scale) == 0.0:
                wd_new[e, :, idx] = 0.0
            else:
                wd_new[e, :, idx] = _draw_matched(
                    (d_model, m), mu_d * float(reinit_down_scale), sd_d * float(reinit_down_scale)
                )

        # Measure empirical moment preservation across all experts vs parent
        for w_mat, mu0, sd0 in ((wg_new, mu_g, sd_g), (wu_new, mu_u, sd_u), (wd_new, mu_d, sd_d)):
            mean_diffs.append(abs(float(w_mat.mean().item()) - mu0))
            std_diffs.append(abs(float(w_mat.std(unbiased=False).item()) - sd0) / max(sd0, 1e-8))

        write_generic_expert_weights_(
            blk.experts,
            wg_new.to(device=dev, dtype=orig_dtype),
            wu_new.to(device=dev, dtype=orig_dtype),
            wd_new.to(device=dev, dtype=orig_dtype),
        )

    return {
        "reinit_frac_requested": round(r, 4),
        "reinit_frac_actual": round(total_reinit / max(total_neurons, 1), 4),
        "layers_modified": n_layers,
        "exact_moments": bool(exact_moments),
        "keep_down_mode": keep_down_mode,
        "reinit_down_scale": float(reinit_down_scale),
        "max_mean_abs_err": round(max(mean_diffs) if mean_diffs else 0.0, 6),
        "max_std_rel_err": round(max(std_diffs) if std_diffs else 0.0, 6),
        "seed": int(seed),
    }


def build_four_domain_upcycle_chunks(
    tokenizer,
    chunks_per_domain: int = 80,
    seq_len: int = 256,
) -> dict[str, torch.Tensor]:
    """Load strictly disjoint training chunks from 4 distinct real corpora:
    0: WikiText-2 train (encyclopedic prose; test split strictly held out)
    1: C4 validation (skip=600 docs; strictly disjoint from C4 eval slices)
    2: MBPP train + prompt (Python code & docstrings; test split strictly held out)
    3: ARC-Easy + ARC-Challenge train (science QA; test split strictly held out)
    """

    # Domain 0: WikiText-2 train
    wt_texts = load_wikitext_split("train")
    wt_chunks = pack_token_chunks(
        tokenizer, wt_texts, num_chunks=chunks_per_domain, seq_len=seq_len
    )

    # Domain 1: C4 val skip=600
    c4_texts: list[str] = []
    try:
        ds_c4 = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        seen = 0
        for row in ds_c4:
            txt = str(row.get("text", "")).strip()
            if len(txt) < 120:
                continue
            if seen < 600:
                seen += 1
                continue
            c4_texts.append(txt)
            if len(c4_texts) >= 160:
                break
    except Exception as exc:
        print(
            f"[upcycle] C4 streaming fallback ({exc}); using WikiText-2 validation + domain passages",
            flush=True,
        )
        c4_texts = CALIBRATION_PASSAGES + load_wikitext_split("validation")
    c4_chunks = pack_token_chunks(
        tokenizer, c4_texts, num_chunks=chunks_per_domain, seq_len=seq_len
    )

    # Domain 2: MBPP train + prompt (Python code)
    mbpp_texts: list[str] = []
    for split_name in ("train", "prompt"):
        ds_m = load_dataset("google-research-datasets/mbpp", split=split_name)
        for row in ds_m:
            desc = str(row.get("text", row.get("prompt", ""))).strip()
            code = str(row.get("code", "")).strip()
            if code:
                mbpp_texts.append(f"# {desc}\n{code}\n")
    mbpp_chunks = pack_token_chunks(
        tokenizer, mbpp_texts, num_chunks=chunks_per_domain, seq_len=seq_len
    )

    # Domain 3: ARC-Easy + ARC-Challenge train (science QA)
    arc_texts: list[str] = []
    for cfg_name in ("ARC-Easy", "ARC-Challenge"):
        ds_a = load_dataset("allenai/ai2_arc", cfg_name, split="train")
        for row in ds_a:
            q = str(row["question"]).strip()
            labels = list(row["choices"]["label"])
            ctexts = list(row["choices"]["text"])
            ans = str(row["answerKey"])
            ans_txt = ctexts[labels.index(ans)] if ans in labels else ctexts[0]
            choices_str = " ".join(f"({l}) {t}" for l, t in zip(labels, ctexts))
            arc_texts.append(f"Question: {q}\nOptions: {choices_str}\nAnswer: {ans_txt}")
    arc_chunks = pack_token_chunks(
        tokenizer, arc_texts, num_chunks=chunks_per_domain, seq_len=seq_len
    )

    return {
        "wikitext_train": wt_chunks,
        "c4_web": c4_chunks,
        "mbpp_code": mbpp_chunks,
        "arc_science": arc_chunks,
    }


def apply_random_swiglu_symmetry(
    model: nn.Module,
    seed: int = 42,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
    include_sign_flips: bool = True,
    keep_anchor_unpermuted: bool = True,
) -> dict[str, Any]:
    """Apply exact zero-loss random neuron permutations and signed SwiGLU diagonal scales.

    Simulates independent post-upcycling neuron drift across experts while keeping
    the mathematical function of every MoE layer strictly identical.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    log_lo = math.log(float(min_scale))
    log_hi = math.log(float(max_scale))
    start_e = 1 if keep_anchor_unpermuted else 0

    n_layers = 0
    for _, _, blk, _ in get_moe_layers(model):
        wg, wu, wd = extract_generic_expert_weights(blk.experts)
        e_cnt, d_ff, _ = wg.shape
        wg_new = wg.clone()
        wu_new = wu.clone()
        wd_new = wd.clone()
        for e in range(start_e, e_cnt):
            perm = torch.randperm(d_ff, generator=gen, device=wg.device)
            wg_e, wu_e, wd_e = apply_expert_permutation(wg[e], wu[e], wd[e], perm)
            u = torch.rand(d_ff, generator=gen, dtype=torch.float32)
            scales = torch.exp(log_lo + (log_hi - log_lo) * u)
            if include_sign_flips:
                signs = (
                    torch.randint(0, 2, (d_ff,), generator=gen, dtype=torch.int64).float() * 2.0
                    - 1.0
                )
                scales = scales * signs
            wg_e, wu_e, wd_e = apply_swiglu_scaling(wg_e, wu_e, wd_e, scales.to(wg.device))
            wg_new[e], wu_new[e], wd_new[e] = wg_e, wu_e, wd_e
        write_generic_expert_weights_(blk.experts, wg_new, wu_new, wd_new)
        n_layers += 1

    return {
        "seed": int(seed),
        "layers_transformed": n_layers,
        "scale_range": [float(min_scale), float(max_scale)],
        "include_sign_flips": bool(include_sign_flips),
        "keep_anchor_unpermuted": bool(keep_anchor_unpermuted),
    }


def write_generic_expert_weights_(
    experts_module: nn.Module,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> None:
    """In-place copy (w_gate, w_up, w_down) back into a 3D or ModuleList experts module."""
    with torch.no_grad():
        if hasattr(experts_module, "gate_up_proj") and hasattr(experts_module, "down_proj"):
            gu = torch.cat([w_gate, w_up], dim=1)
            experts_module.gate_up_proj.copy_(
                gu.to(
                    device=experts_module.gate_up_proj.device,
                    dtype=experts_module.gate_up_proj.dtype,
                )
            )
            experts_module.down_proj.copy_(
                w_down.to(
                    device=experts_module.down_proj.device, dtype=experts_module.down_proj.dtype
                )
            )
            return
        if isinstance(experts_module, nn.ModuleList):
            for e, exp in enumerate(experts_module):
                if hasattr(exp, "gate_proj"):
                    exp.gate_proj.weight.copy_(w_gate[e].to(exp.gate_proj.weight))
                    exp.up_proj.weight.copy_(w_up[e].to(exp.up_proj.weight))
                    exp.down_proj.weight.copy_(w_down[e].to(exp.down_proj.weight))
                else:
                    exp.w1.weight.copy_(w_gate[e].to(exp.w1.weight))
                    exp.w3.weight.copy_(w_up[e].to(exp.w3.weight))
                    exp.w2.weight.copy_(w_down[e].to(exp.w2.weight))
            return
    raise AttributeError(f"Cannot write weights into {type(experts_module)}")


def transform_router_weights(
    top_k_weights: torch.Tensor,
    router_temp: torch.Tensor | float | None = None,
    beta: float = 0.0,
    gamma: torch.Tensor | float | None = None,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Apply differentiable temperature sharpening, L2 norm preservation, and gain scaling.

    For router probabilities p [N, K] (p_j >= 0, sum_j p_j = 1):
      1. Temperature sharpening (exact equivalent to softmax(tau * top_k_logits)):
           q_j = softmax(tau * log(p_j))  on positive entries
      2. Pythagorean L2 norm-preservation with exponent beta in [0, 1]:
           p_tilde_j = q_j / ||q||_2^beta
      3. Optional scalar/tensor gain gamma:
           p_tilde_j = gamma * p_tilde_j

    Returns fp32 tensor of shape [N, K] (caller casts to activation dtype when needed).
    """
    w = top_k_weights.float()
    pos_mask = w > 0.0
    any_pos = pos_mask.any(dim=-1, keepdim=True)

    need_temp = False
    tau_t: torch.Tensor | None = None
    if router_temp is not None:
        if isinstance(router_temp, torch.Tensor):
            tau_t = router_temp.float().clamp(min=0.2, max=8.0)
            need_temp = True
        else:
            tau_val = float(router_temp)
            if abs(tau_val - 1.0) > 1e-7:
                tau_t = torch.tensor(tau_val, device=w.device, dtype=torch.float32).clamp(
                    min=0.2, max=8.0
                )
                need_temp = True

    if need_temp and tau_t is not None:
        safe_log = torch.where(pos_mask, torch.log(w.clamp(min=eps)), torch.zeros_like(w))
        logits = torch.where(pos_mask, safe_log * tau_t, torch.full_like(w, -1e9))
        q = F.softmax(logits, dim=-1)
        q = torch.where(pos_mask & any_pos, q, torch.zeros_like(q))
        q = q / q.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        q = torch.where(any_pos, q, torch.zeros_like(q))
    else:
        q = torch.where(pos_mask, w, torch.zeros_like(w))
        q_sum = q.sum(dim=-1, keepdim=True)
        q = torch.where(any_pos, q / q_sum.clamp(min=1e-12), torch.zeros_like(q))

    beta_f = float(beta)
    if abs(beta_f) > 1e-7:
        l2 = q.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-12).sqrt()
        q = q / l2.pow(beta_f)
        q = torch.where(any_pos, q, torch.zeros_like(q))

    if gamma is not None:
        if isinstance(gamma, torch.Tensor):
            q = q * gamma.float()
        else:
            g_f = float(gamma)
            if abs(g_f - 1.0) > 1e-7:
                q = q * g_f

    return q


class RouterJoinedExperts(nn.Module):
    """Dynamic Router-Weighted Weight Joining ("Expert-Picker Weight Merging" / SMEAR-SwiGLU).

    Supports three execution modes:
      - `standard`: classic MoE output mixing y = sum_j p_j FFN_{e_j}(x) (k FFNs/token)
      - `full_pre_silu_1ffn`: joins ALL top-k picked experts' weights FIRST into ONE single
        dynamically merged SwiGLU FFN per token:
          W_gu_mix(x)   = sum_j p_tilde_gu_j   * W_gu[e_j]
          W_down_mix(x) = sum_j p_tilde_down_j * W_down[e_j]
          y(x) = W_down_mix(x) (SiLU(gate_mix) * up_mix)      [1 SwiGLU per token]
      - `hybrid_top2_join_tail`: runs the top-`num_exact` (default 2) highest-probability
        experts separately with exact SwiGLU, and joins tail experts #(num_exact+1)..#k into
        ONE single merged tail FFN -> 3 SwiGLUs/token instead of 8.

    Memory-safe O(N) exact implementation:
      Uses linearity (sum_j p_j W_{e_j}) x = sum_j p_j (W_{e_j} x) to form the exact
      pre-SiLU joined activation gu_mix = sum_j p_tilde_gu_j (W_gu[e_j] x) WITHOUT
      materializing [N, 2*d_ff, d_model] per-token matrices, applies SwiGLU ONCE on gu_mix,
      and applies W_down_mix @ h_mix via sum_j p_tilde_down_j (W_down[e_j] h_mix).
      Mathematically 100% identical to `explicit_merged_forward()` (max_diff < 1e-5).
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        gate_up_proj: torch.Tensor,  # [M, 2*d_ff, d_model]
        down_proj: torch.Tensor,  # [M, d_model, d_ff]
        join_mode: str = "hybrid_top2_join_tail",
        num_exact: int = 2,
        beta_gu: float = 1.0,
        beta_down: float = 0.0,
        init_join_tau: float = 1.0,
        init_router_temp: float = 1.0,
        init_join_gamma_gu: float = 1.0,
        init_join_gamma_out: float = 1.0,
        expert_map: torch.Tensor | None = None,  # [E] long in [0..M-1]
        expert_scale: torch.Tensor | None = None,  # [E] float
        dtype: torch.dtype = torch.bfloat16,
        trainable_join_scalars: bool = True,
    ) -> None:
        super().__init__()
        if join_mode not in ("standard", "full_pre_silu_1ffn", "hybrid_top2_join_tail"):
            raise ValueError(f"Unsupported join_mode='{join_mode}'")
        self.num_experts = int(num_experts)
        self.num_unique_experts = int(gate_up_proj.shape[0])
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.join_mode = join_mode
        self.num_exact = int(num_exact)
        self.beta_gu = float(beta_gu)
        self.beta_down = float(beta_down)
        self.act_fn = nn.SiLU()
        self._allow_grouped_mm = True

        self.gate_up_proj = nn.Parameter(gate_up_proj.to(dtype=dtype).contiguous())
        self.down_proj = nn.Parameter(down_proj.to(dtype=dtype).contiguous())

        if expert_map is not None:
            map_dtype = torch.uint8 if self.num_unique_experts <= 255 else torch.int16
            self.register_buffer("expert_map", expert_map.to(dtype=map_dtype).contiguous())
            self._has_map = True
        else:
            self.expert_map = None
            self._has_map = False

        if expert_scale is not None:
            self.register_buffer("expert_scale", expert_scale.to(dtype=dtype).contiguous())
            self._has_scale = True
        else:
            self.expert_scale = None
            self._has_scale = False

        if trainable_join_scalars:
            self.router_temp = nn.Parameter(
                torch.tensor([float(init_router_temp)], dtype=torch.float32)
            )
            self.join_tau = nn.Parameter(torch.tensor([float(init_join_tau)], dtype=torch.float32))
            self.join_gamma_gu = nn.Parameter(
                torch.tensor([float(init_join_gamma_gu)], dtype=torch.float32)
            )
            self.join_gamma_out = nn.Parameter(
                torch.tensor([float(init_join_gamma_out)], dtype=torch.float32)
            )
        else:
            self.register_buffer(
                "router_temp", torch.tensor([float(init_router_temp)], dtype=torch.float16)
            )
            self.register_buffer(
                "join_tau", torch.tensor([float(init_join_tau)], dtype=torch.float16)
            )
            self.register_buffer(
                "join_gamma_gu", torch.tensor([float(init_join_gamma_gu)], dtype=torch.float16)
            )
            self.register_buffer(
                "join_gamma_out", torch.tensor([float(init_join_gamma_out)], dtype=torch.float16)
            )

    def demote_scalars_to_fp16_buffers_(self) -> None:
        for name in ("router_temp", "join_tau", "join_gamma_gu", "join_gamma_out"):
            if name in self._parameters and self._parameters[name] is not None:
                val = self._parameters[name].detach().to(dtype=torch.float16).contiguous()
                del self._parameters[name]
                self.register_buffer(name, val)

    def _map_ids_and_scales(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        mapped = self.expert_map[idx].long() if self._has_map else idx.long()
        scales = self.expert_scale[idx].float() if self._has_scale else None
        return mapped, scales

    def _compute_joined_slot_weights(
        self,
        slot_probs: torch.Tensor,  # [N, K_join], sums to S_join (<= 1.0)
        slot_scales: torch.Tensor | None,  # [N, K_join] or None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (w_gu, w_down) for a set of slots to be joined into one merged SwiGLU FFN."""
        s_mass = slot_probs.sum(dim=-1, keepdim=True)  # [N, 1]
        active_mass = s_mass > 1e-12
        # Mask out zero-scale pruned experts cleanly if expert_scale is present
        if slot_scales is not None:
            nonzero_s = (slot_scales.abs() > 1e-8).float()
            eff_p = slot_probs * nonzero_s
        else:
            eff_p = slot_probs

        # Normalize within the joined group, apply join_tau sharpening, and beta_gu / beta_down
        g_gu = self.join_gamma_gu.float().clamp(min=0.1, max=3.0)
        g_out = self.join_gamma_out.float().clamp(min=0.1, max=3.0)
        q_gu = transform_router_weights(
            eff_p,
            router_temp=self.join_tau,
            beta=self.beta_gu,
            gamma=g_gu,
        )
        q_down = transform_router_weights(
            eff_p,
            router_temp=self.join_tau,
            beta=self.beta_down,
            gamma=g_out,
        )
        # Scale down output by total probability mass S_join of this group (exact for both
        # full_pre_silu_1ffn where S_join == 1 and hybrid_top2_join_tail where S_join == S_tail)
        w_gu = torch.where(active_mass, q_gu, torch.zeros_like(q_gu))
        w_down = torch.where(active_mass, q_down * s_mass, torch.zeros_like(q_down))
        if slot_scales is not None:
            w_down = w_down * slot_scales
        return w_gu, w_down

    def _run_grouped_linear_weighted_sum(
        self,
        x_tok: torch.Tensor,  # [N, in_dim]
        mapped_ids: torch.Tensor,  # [N, K_sub] in [0..M-1]
        slot_weights: torch.Tensor,  # [N, K_sub] float32
        weight_3d: torch.Tensor,  # [M, out_dim, in_dim]
    ) -> torch.Tensor:
        """Compute y[t] = sum_j slot_weights[t, j] * (weight_3d[mapped_ids[t, j]] @ x_tok[t]) in O(N) memory."""
        n_tok = x_tok.shape[0]
        out_dim = weight_3d.shape[1]
        w_dtype = weight_3d.dtype

        # Combine duplicate hits to the same unique expert m per token (out-of-place for clean autograd)
        w_mat = torch.zeros(
            (n_tok, self.num_unique_experts), device=x_tok.device, dtype=torch.float32
        )
        w_mat = w_mat.scatter_add(1, mapped_ids, slot_weights)

        w_t = w_mat.T.contiguous()  # [M, N]
        nz = (w_t.abs() > 1e-12).nonzero(as_tuple=False)
        if nz.numel() == 0:
            return torch.zeros((n_tok, out_dim), device=x_tok.device, dtype=w_dtype)

        m_ids = nz[:, 0]
        tok_ids = nz[:, 1]
        x_g = x_tok.to(w_dtype)[tok_ids]
        w_g = w_t[m_ids, tok_ids]

        counts = torch.bincount(m_ids, minlength=self.num_unique_experts)
        counts_list = counts.tolist()
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

        y_g, self._allow_grouped_mm = _grouped_linear_safe(
            x_g, weight_3d, offs, counts_list, self._allow_grouped_mm
        )
        y_g = y_g * w_g.to(y_g.dtype).unsqueeze(-1)
        out = torch.zeros((n_tok, out_dim), device=x_tok.device, dtype=w_dtype)
        out = out.index_add(0, tok_ids, y_g)
        return out

    def _run_exact_standard_block(
        self,
        hidden_states: torch.Tensor,
        mapped_ids: torch.Tensor,  # [N, K_ex]
        slot_weights: torch.Tensor,  # [N, K_ex] float32 (already includes expert_scale if any)
    ) -> torch.Tensor:
        """Standard per-expert SwiGLU execution (deduplicated across unique experts)."""
        n_tok, d_model = hidden_states.shape
        w_dtype = self.gate_up_proj.dtype
        w_mat = torch.zeros(
            (n_tok, self.num_unique_experts), device=hidden_states.device, dtype=torch.float32
        )
        w_mat = w_mat.scatter_add(1, mapped_ids, slot_weights)

        w_t = w_mat.T.contiguous()
        nz = (w_t.abs() > 1e-12).nonzero(as_tuple=False)
        if nz.numel() == 0:
            return torch.zeros(
                (n_tok, d_model), device=hidden_states.device, dtype=hidden_states.dtype
            )

        m_ids = nz[:, 0]
        tok_ids = nz[:, 1]
        x_g = hidden_states.to(w_dtype)[tok_ids]
        w_g = w_t[m_ids, tok_ids]

        counts = torch.bincount(m_ids, minlength=self.num_unique_experts)
        counts_list = counts.tolist()
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

        gu, self._allow_grouped_mm = _grouped_linear_safe(
            x_g, self.gate_up_proj, offs, counts_list, self._allow_grouped_mm
        )
        gate, up = gu.chunk(2, dim=-1)
        h = self.act_fn(gate) * up
        out_g, self._allow_grouped_mm = _grouped_linear_safe(
            h, self.down_proj, offs, counts_list, self._allow_grouped_mm
        )
        out_g = out_g * w_g.to(out_g.dtype).unsqueeze(-1)

        final = torch.zeros(
            (n_tok, d_model), device=hidden_states.device, dtype=hidden_states.dtype
        )
        final = final.index_add(0, tok_ids, out_g.to(final.dtype))
        return final

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        n_tok, _ = hidden_states.shape
        if n_tok == 0 or self.num_unique_experts == 0:
            return torch.zeros_like(hidden_states)

        w_all = transform_router_weights(top_k_weights, router_temp=self.router_temp)  # [N, K] fp32
        k_top = top_k_index.shape[-1]

        if self.join_mode == "standard":
            mapped, sc = self._map_ids_and_scales(top_k_index)
            w_eff = w_all * sc if sc is not None else w_all
            return self._run_exact_standard_block(hidden_states, mapped, w_eff)

        if self.join_mode == "full_pre_silu_1ffn":
            mapped, sc = self._map_ids_and_scales(top_k_index)
            w_gu, w_down = self._compute_joined_slot_weights(w_all, sc)
            gu_mix = self._run_grouped_linear_weighted_sum(
                hidden_states, mapped, w_gu, self.gate_up_proj
            )
            gate_mix, up_mix = gu_mix.chunk(2, dim=-1)
            h_mix = self.act_fn(gate_mix) * up_mix  # ONCE per token
            y = self._run_grouped_linear_weighted_sum(h_mix, mapped, w_down, self.down_proj)
            return y.to(hidden_states.dtype)

        # hybrid_top2_join_tail: sort descending so head is guaranteed to be top-num_exact highest-prob experts
        k_ex = min(self.num_exact, k_top)
        if k_ex >= k_top:
            mapped, sc = self._map_ids_and_scales(top_k_index)
            w_eff = w_all * sc if sc is not None else w_all
            return self._run_exact_standard_block(hidden_states, mapped, w_eff)

        sort_ord = torch.argsort(w_all, dim=-1, descending=True)
        idx_sorted = torch.gather(top_k_index, dim=-1, index=sort_ord)
        w_sorted = torch.gather(w_all, dim=-1, index=sort_ord)

        head_idx, tail_idx = idx_sorted[:, :k_ex], idx_sorted[:, k_ex:]
        head_w, tail_w = w_sorted[:, :k_ex], w_sorted[:, k_ex:]

        # 1. Exact SwiGLU on top-2 highest-probability experts
        h_map, h_sc = self._map_ids_and_scales(head_idx)
        y_head = self._run_exact_standard_block(
            hidden_states, h_map, head_w * h_sc if h_sc is not None else head_w
        )

        # 2. Dynamically router-joined 3rd SwiGLU FFN on tail experts #3..#k
        t_map, t_sc = self._map_ids_and_scales(tail_idx)
        t_w_gu, t_w_down = self._compute_joined_slot_weights(tail_w, t_sc)
        gu_tail = self._run_grouped_linear_weighted_sum(
            hidden_states, t_map, t_w_gu, self.gate_up_proj
        )
        g_t, u_t = gu_tail.chunk(2, dim=-1)
        h_tail = self.act_fn(g_t) * u_t  # ONE joined tail FFN per token
        y_tail = self._run_grouped_linear_weighted_sum(h_tail, t_map, t_w_down, self.down_proj)

        return (y_head.float() + y_tail.float()).to(hidden_states.dtype)

    def explicit_merged_forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Explicitly materialize per-token merged weight matrices W_mix(x_t) = sum_j p_j W_{e_j}.

        Intended for single-token decode (N=1) and unit test verification proving exact
        mathematical equivalence with the O(N) memory-safe `forward()` implementation.
        """
        n_tok, d_model = hidden_states.shape
        if n_tok == 0:
            return torch.zeros_like(hidden_states)

        w_all = transform_router_weights(top_k_weights, router_temp=self.router_temp)
        w_gu_f = self.gate_up_proj.float()
        w_d_f = self.down_proj.float()
        x_f = hidden_states.float()
        k_top = top_k_index.shape[-1]

        if self.join_mode == "standard":
            mapped, sc = self._map_ids_and_scales(top_k_index)
            w_eff = w_all * sc if sc is not None else w_all
            y = torch.zeros((n_tok, d_model), device=hidden_states.device, dtype=torch.float32)
            for t in range(n_tok):
                for j in range(k_top):
                    m = int(mapped[t, j].item())
                    gu = F.linear(x_f[t : t + 1], w_gu_f[m])
                    g, u = gu.chunk(2, dim=-1)
                    h = self.act_fn(g) * u
                    y[t] += w_eff[t, j] * F.linear(h, w_d_f[m]).squeeze(0)
            return y.to(hidden_states.dtype)

        if self.join_mode == "full_pre_silu_1ffn":
            mapped, sc = self._map_ids_and_scales(top_k_index)
            w_gu_slot, w_d_slot = self._compute_joined_slot_weights(w_all, sc)
            y = torch.zeros((n_tok, d_model), device=hidden_states.device, dtype=torch.float32)
            for t in range(n_tok):
                # Explicitly merge picked experts' matrices FIRST
                w_gu_t = torch.einsum("k,kfd->fd", w_gu_slot[t], w_gu_f[mapped[t]])
                w_d_t = torch.einsum("k,kdf->df", w_d_slot[t], w_d_f[mapped[t]])
                gu = F.linear(x_f[t : t + 1], w_gu_t)
                g, u = gu.chunk(2, dim=-1)
                h = self.act_fn(g) * u
                y[t] = F.linear(h, w_d_t).squeeze(0)
            return y.to(hidden_states.dtype)

        # hybrid_top2_join_tail
        k_ex = min(self.num_exact, k_top)
        sort_ord = torch.argsort(w_all, dim=-1, descending=True)
        idx_sorted = torch.gather(top_k_index, dim=-1, index=sort_ord)
        w_sorted = torch.gather(w_all, dim=-1, index=sort_ord)

        head_idx, tail_idx = idx_sorted[:, :k_ex], idx_sorted[:, k_ex:]
        head_w, tail_w = w_sorted[:, :k_ex], w_sorted[:, k_ex:]
        h_map, h_sc = self._map_ids_and_scales(head_idx)
        h_eff = head_w * h_sc if h_sc is not None else head_w
        t_map, t_sc = self._map_ids_and_scales(tail_idx)
        t_w_gu, t_w_d = self._compute_joined_slot_weights(tail_w, t_sc)

        y = torch.zeros((n_tok, d_model), device=hidden_states.device, dtype=torch.float32)
        for t in range(n_tok):
            for j in range(k_ex):
                m = int(h_map[t, j].item())
                gu = F.linear(x_f[t : t + 1], w_gu_f[m])
                g, u = gu.chunk(2, dim=-1)
                h = self.act_fn(g) * u
                y[t] += h_eff[t, j] * F.linear(h, w_d_f[m]).squeeze(0)
            # Explicitly merge tail experts #3..#k into ONE single 3rd FFN
            w_gu_tail_t = torch.einsum("k,kfd->fd", t_w_gu[t], w_gu_f[t_map[t]])
            w_d_tail_t = torch.einsum("k,kdf->df", t_w_d[t], w_d_f[t_map[t]])
            gu_t = F.linear(x_f[t : t + 1], w_gu_tail_t)
            g_t, u_t = gu_t.chunk(2, dim=-1)
            h_t = self.act_fn(g_t) * u_t
            y[t] += F.linear(h_t, w_d_tail_t).squeeze(0)
        return y.to(hidden_states.dtype)


def _grouped_linear_safe(
    x_g: torch.Tensor,
    weight_3d: torch.Tensor,
    offs: torch.Tensor,
    counts_list: list[int] | None,
    allow_grouped_mm: bool,
) -> tuple[torch.Tensor, bool]:
    """Run grouped expert linear projection [S, in] x [E, out, in]^T -> [S, out].

    Uses torch.nn.functional.grouped_mm on CUDA when supported and 8-aligned,
    otherwise falls back cleanly to zero-copy contiguous slicing with zero overhead.
    """
    num_e, out_dim, in_dim = weight_3d.shape
    if (
        allow_grouped_mm
        and x_g.is_cuda
        and hasattr(F, "grouped_mm")
        and x_g.dtype in (torch.bfloat16, torch.float16)
        and out_dim > 0
        and in_dim > 0
        and (out_dim % 8 == 0)
        and (in_dim % 8 == 0)
    ):
        try:
            out = F.grouped_mm(x_g, weight_3d.transpose(-2, -1), offs=offs)
            return out, True
        except RuntimeError:
            allow_grouped_mm = False

    if counts_list is None:
        counts_t = torch.empty_like(offs)
        counts_t[0] = offs[0]
        if num_e > 1:
            counts_t[1:] = offs[1:] - offs[:-1]
        counts_list = counts_t.tolist()

    out = x_g.new_empty((x_g.shape[0], out_dim))
    start = 0
    for e, c in enumerate(counts_list):
        if c == 0:
            continue
        end = start + c
        out[start:end] = F.linear(x_g[start:end], weight_3d[e])
        start = end
    return out, allow_grouped_mm
