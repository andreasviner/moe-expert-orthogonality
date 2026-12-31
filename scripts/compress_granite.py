"""Compress Granite-1B with one of the paper's methods and measure perplexity (Tables 3 and 4).

python scripts/compress_granite.py --list
python scripts/compress_granite.py whitened_direct_svd_k50
python scripts/compress_granite.py --all
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch

from moe_ortho.calibration import load_or_build_calibration
from moe_ortho.common import (
    CACHE_DIR,
    cleanup_gpu,
    default_device,
    load_model,
    load_tokenizer,
    module_storage_stats,
    save_json,
)
from moe_ortho.compression import METHODS
from moe_ortho.data import wikitext_test_chunks
from moe_ortho.evaluation import perplexity

SUPER = {"num_super_experts": 2}

# name -> (method, fraction of expert bytes kept, options)
CONFIGS: dict[str, tuple[str, float, dict[str, Any]]] = {
    # Table 3, Granite-1B row
    "direct_svd_k50": ("direct_svd", 0.50, {}),
    "shared_svd_k50": ("shared_svd", 0.50, {}),
    "aligned_weight_k50": (
        "monomial_aligned_shared_svd",
        0.50,
        {"match_mode": "weight", "scale_mode": "proto_optimal", "num_iters": 3},
    ),
    "aligned_activation_k50": (
        "monomial_aligned_shared_svd",
        0.50,
        {"match_mode": "activation", "scale_mode": "equalize_sign", "num_iters": 2},
    ),
    "aligned_whitened_k50": (
        "monomial_aligned_shared_svd",
        0.50,
        {
            "match_mode": "whitened",
            "scale_mode": "proto_optimal",
            "whitened": True,
            "base_weighting": "router",
            "num_iters": 2,
        },
    ),
    "procrustes_k50": ("procrustes_aligned_shared_svd", 0.50, {"num_iters": 2}),
    "whitened_direct_svd_k50": ("whitened_direct_svd", 0.50, {}),
    "whitened_shared_svd_k50": ("whitened_shared_svd", 0.50, {}),
    "gptq_k20": ("gptq", 0.20, {}),
    # Table 4
    "lowrank_plus_sparse_k50": ("lowrank_plus_sparse", 0.50, {"sparse_frac": 0.03}),
    "clustered_shared_svd_k50": ("clustered_shared_svd", 0.50, {"num_clusters": 4}),
    "fused_whitened_direct_svd_k50": ("whitened_direct_svd", 0.50, {"fused": True}),
    "distilled_direct_svd_k50": (
        "distilled_direct_svd",
        0.50,
        {"steps": 200, "lr": 5e-3, "eval_every": 40},
    ),
    "mobe_k50": ("mobe", 0.50, {"m_gu": 8, "m_d": 4, "fit_steps": 120, **SUPER}),
    "shared_input_basis_k50": ("shared_input_basis", 0.50, {"gu_budget_frac": 0.58, **SUPER}),
    "interpolative_svd_k50": (
        "interpolative_svd",
        0.50,
        {"down_ratio_bias": 0.8, "variance_match": False},
    ),
    "interpolative_svd_gain_k50": ("interpolative_svd", 0.50, {"down_ratio_bias": 0.8}),
    "interpolative_svd_super_k50": (
        "interpolative_svd",
        0.50,
        {"down_ratio_bias": 0.8, **SUPER},
    ),
    "interpolative_svd_super_distilled_k50": (
        "interpolative_svd",
        0.50,
        {"down_ratio_bias": 0.8, "kd_steps": 160, "kd_lr": 1e-3, **SUPER},
    ),
    "quantized_shared_svd_int8_k50": ("quantized_shared_svd", 0.50, {"bits": 8}),
    "interpolative_svd_int8_k50": (
        "interpolative_svd_int8",
        0.50,
        {"bits_gu": 8, "bits_d": 8, **SUPER},
    ),
    "banded_svd_k50": ("banded_svd", 0.50, {}),
    "quantized_shared_svd_int4_k30": ("quantized_shared_svd", 0.30, {"bits": 4}),
    "quantized_shared_svd_int4_k20": ("quantized_shared_svd", 0.20, {"bits": 4}),
    "interpolative_svd_3bit_k20": ("interpolative_svd_3bit", 0.20, {}),
    # Whitened reconstruction error at 30% memory (Section 3)
    "whitened_direct_svd_k30": ("whitened_direct_svd", 0.30, {}),
    "whitened_shared_svd_k30": ("whitened_shared_svd", 0.30, {}),
}


def expert_bytes(model) -> int:
    return sum(
        module_storage_stats(layer.block_sparse_moe.experts)[1] for layer in model.model.layers
    )


def run(name: str, device: str, out_dir: Path) -> dict[str, Any]:
    tokenizer = load_tokenizer()
    model = load_model(device=device)
    original_bytes = expert_bytes(model)
    record: dict[str, Any] = {"name": name}

    if name != "baseline":
        method, keep_ratio, options = CONFIGS[name]
        calibration = load_or_build_calibration(model, tokenizer, device=device)
        model.to("cpu")
        cleanup_gpu()
        start = time.perf_counter()
        info = METHODS[method](
            model, calibration, target_keep_ratio=keep_ratio, device=device, **options
        )
        record.update(
            method=method,
            target_keep_ratio=keep_ratio,
            options=options,
            info=info,
            compression_sec=round(time.perf_counter() - start, 1),
        )
        cleanup_gpu()
        model.to(device)

    record["expert_keep_ratio"] = round(expert_bytes(model) / original_bytes, 4)
    chunks = wikitext_test_chunks(tokenizer, num_chunks=48)
    record["wt2_ppl"] = round(perplexity(model, chunks, device=device), 4)
    save_json(out_dir / f"{name}.json", record)
    print(
        f"{name:40s} memory {100 * record['expert_keep_ratio']:.1f}%  "
        f"WikiText-2 PPL {record['wt2_ppl']:.2f}",
        flush=True,
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="configuration names (see --list), or 'baseline'")
    parser.add_argument("--all", action="store_true", help="run every configuration")
    parser.add_argument("--list", action="store_true", help="print the configurations and exit")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--out-dir", type=Path, default=CACHE_DIR / "granite_compression")
    args = parser.parse_args()

    if args.list:
        for name, (method, keep, options) in CONFIGS.items():
            print(f"{name:40s} {method:32s} keep={keep:.2f} {options}")
        return
    names = ["baseline", *CONFIGS] if args.all else args.names
    unknown = [n for n in names if n != "baseline" and n not in CONFIGS]
    if unknown or not names:
        parser.error(f"unknown or missing configuration names: {unknown}")
    torch.manual_seed(42)
    for name in names:
        run(name, args.device, args.out_dir)
        cleanup_gpu()


if __name__ == "__main__":
    main()
