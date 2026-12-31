"""Shared-base and direct SVD at 30% expert memory on the dense-cloned SmolLM2-8x135M (Table 5, row 0).

    python scripts/upcycle_dense_parent_svd.py

All eight experts of the dense clone are identical, so the shared base absorbs them and the
shared-base SVD loses nothing, while direct SVD at the same memory collapses. Uses the same
evaluation and calibration chunks as the upcycling runs.
"""

from __future__ import annotations

import argparse
import gc

import torch
from transformers import AutoModelForCausalLM

from moe_ortho.common import (
    CACHE_DIR,
    SMOLLM2_8X135M_ID,
    cleanup_gpu,
    default_device,
    load_tokenizer,
    save_json,
)
from moe_ortho.compression.generic import compress_generic_svd
from moe_ortho.generic import collect_generic_calibration, evaluate_perplexity_generic
from moe_ortho.upcycling.common import load_upcycling_datasets

VARIANTS = [
    # name, use shared base, whitened
    ("shared_svd_k30", True, False),
    ("direct_svd_k30", False, False),
    ("whitened_shared_svd_k30", True, True),
    ("whitened_direct_svd_k30", False, True),
]


def load_from_state_dict(state_dict: dict[str, torch.Tensor], device: str) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        SMOLLM2_8X135M_ID, dtype=torch.bfloat16, use_kernels=False
    )
    model.load_state_dict(state_dict, strict=True)
    return model.eval().to(device)


def drop(model: torch.nn.Module) -> None:
    model.to("cpu")
    del model
    gc.collect()
    cleanup_gpu()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=str(CACHE_DIR / "upcycling" / "dense_parent_svd.json"))
    args = parser.parse_args()
    device = args.device or default_device()

    tokenizer = load_tokenizer(SMOLLM2_8X135M_ID)
    data = load_upcycling_datasets(tokenizer, wt2_eval_chunks=48, ood_eval_chunks=24, cal_chunks=24)
    wt2_test, cal_ids = data["wt2_test"], data["cal_ids"]

    parent = AutoModelForCausalLM.from_pretrained(
        SMOLLM2_8X135M_ID, dtype=torch.bfloat16, use_kernels=False
    )
    state_dict = {k: v.detach().cpu().clone() for k, v in parent.state_dict().items()}
    del parent

    model = load_from_state_dict(state_dict, device)
    calibration = collect_generic_calibration(
        model, cal_ids, device=device, sample_tokens_per_layer=256, micro_batch=4
    )
    result = {
        "label": "dense_clone",
        "baseline_wt2_ppl": round(
            float(evaluate_perplexity_generic(model, wt2_test, device=device, batch_size=4)), 4
        ),
    }
    drop(model)

    for name, use_base, whitened in VARIANTS:
        model = load_from_state_dict(state_dict, device)
        compress_generic_svd(
            model,
            calibration,
            target_keep_ratio=0.30,
            use_base=use_base,
            whitened=whitened,
            align_kind="none",
            device=device,
        )
        ppl = float(evaluate_perplexity_generic(model, wt2_test, device=device, batch_size=4))
        result[name] = round(ppl, 4)
        print(f"{name}: {ppl:.4f}", flush=True)
        drop(model)

    save_json(args.out, result)


if __name__ == "__main__":
    main()
