"""SVD variants at 50% memory and GPTQ at 20% memory on SmolLM2-360M-MoE and Phi-tiny-MoE (Table 3).

    python scripts/compress_models.py --model smollm2-360m-moe
    python scripts/compress_models.py --model phi-tiny-moe
    python scripts/compress_models.py --model phi-tiny-moe --methods whitened_shared_svd --batch-size 2 --c4

Granite-1B has its own script, compress_granite.py. Each method starts from a fresh copy of the
model. Phi-tiny-MoE (7.5 GB in bfloat16) stays in CPU memory and runs one decoder layer at a time on
the GPU. The whitened shared-base row for Phi-tiny-MoE in Table 3 comes from the last command above
(batch size 2, baseline 17.98 instead of 18.20).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from moe_ortho.common import (
    CACHE_DIR,
    PHI_TINY_MOE_ID,
    SMOLLM2_MOE_ID,
    cleanup_gpu,
    default_device,
    load_model,
    load_tokenizer,
    save_json,
)
from moe_ortho.compression.generic import compress_generic_gptq, compress_generic_svd
from moe_ortho.data import (
    calibration_chunks,
    load_c4_validation_docs,
    pack_token_chunks,
    wikitext_test_chunks,
)
from moe_ortho.generic import (
    collect_generic_calibration,
    evaluate_perplexity_generic,
    measure_generic_model_memory,
    profile_model_geometry,
)


def methods(align_iters: int) -> dict[str, tuple[float, str, dict]]:
    """Method name -> (memory budget, kind, keyword arguments)."""
    return {
        "shared_svd": (0.50, "svd", dict(use_base=True, whitened=False, align_kind="none")),
        "direct_svd": (0.50, "svd", dict(use_base=False, whitened=False, align_kind="none")),
        "aligned_shared_svd": (
            0.50,
            "svd",
            dict(
                use_base=True,
                whitened=False,
                align_kind="perm",
                match_mode="weight",
                scale_mode="proto_optimal",
                num_iters=align_iters,
            ),
        ),
        "procrustes_shared_svd": (
            0.50,
            "svd",
            dict(use_base=True, whitened=False, align_kind="procrustes", num_iters=align_iters),
        ),
        "whitened_shared_svd": (0.50, "svd", dict(use_base=True, whitened=True, align_kind="none")),
        "whitened_direct_svd": (
            0.50,
            "svd",
            dict(use_base=False, whitened=True, align_kind="none"),
        ),
        "gptq": (
            0.20,
            "gptq",
            dict(group_size=64, damp_ratio=0.05, hadamard_in=True, hadamard_down=True),
        ),
    }


SETTINGS = {
    "smollm2-360m-moe": dict(
        model_id=SMOLLM2_MOE_ID,
        cal_chunks=32,
        samples_per_layer=512,
        eval_chunks=48,
        align_iters=3,
        gptq_cal_chunks=24,
        layer_streamed=False,
        default=["shared_svd", "direct_svd", "aligned_shared_svd", "procrustes_shared_svd",
                 "whitened_shared_svd", "whitened_direct_svd", "gptq"],
    ),
    "phi-tiny-moe": dict(
        model_id=PHI_TINY_MOE_ID,
        cal_chunks=16,
        samples_per_layer=256,
        eval_chunks=16,
        align_iters=2,
        gptq_cal_chunks=16,
        layer_streamed=True,
        default=["gptq", "shared_svd", "direct_svd", "aligned_shared_svd",
                 "procrustes_shared_svd", "whitened_direct_svd"],
    ),
}  # fmt: skip


def evaluate(model, chunks: dict[str, torch.Tensor], setting: dict, device: str, batch_size: int):
    return {
        f"{text}_ppl": round(
            evaluate_perplexity_generic(
                model, ids, device=device, batch_size=batch_size,
                layer_streamed=setting["layer_streamed"],
            ),
            4,
        )
        for text, ids in chunks.items()
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=sorted(SETTINGS), required=True)
    parser.add_argument("--methods", nargs="+", choices=list(methods(1)))
    parser.add_argument("--c4", action="store_true", help="also evaluate on C4 validation text")
    parser.add_argument("--batch-size", type=int, default=4, help="evaluation batch size")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--out", type=Path, help="default: cache/compress_models/<model>.json")
    args = parser.parse_args()

    setting = SETTINGS[args.model]
    device, batch = args.device, args.batch_size
    run_names = args.methods or setting["default"]
    specs = methods(setting["align_iters"])

    tokenizer = load_tokenizer(setting["model_id"])
    cal_ids = calibration_chunks(tokenizer, setting["cal_chunks"])
    chunks = {"wt2": wikitext_test_chunks(tokenizer, setting["eval_chunks"])}
    if args.c4:
        c4_docs = load_c4_validation_docs()[:200]
        chunks["c4"] = pack_token_chunks(tokenizer, c4_docs, setting["eval_chunks"], 256)

    def fresh_model():
        model_device = None if setting["layer_streamed"] else device
        return load_model(setting["model_id"], device=model_device)

    model = fresh_model()
    base_memory = measure_generic_model_memory(model)
    calibration = collect_generic_calibration(
        model,
        cal_ids,
        device=device,
        sample_tokens_per_layer=setting["samples_per_layer"],
        micro_batch=4,
        layer_streamed=setting["layer_streamed"],
    )
    geometry = profile_model_geometry(
        model,
        calibration=calibration,
        compute_device="cpu" if setting["layer_streamed"] else device,
        max_func_samples=64 if setting["layer_streamed"] else 128,
    )
    for layer_cal in calibration["layers_by_idx"].values():
        layer_cal.pop("input_cov_raw", None)  # not used below; frees memory on Phi-tiny-MoE
    result = {
        "model": args.model,
        "batch_size": batch,
        "baseline_memory": base_memory,
        "geometry": geometry,
        "runs": {"baseline": evaluate(model, chunks, setting, device, batch)},
    }
    print("baseline", result["runs"]["baseline"], flush=True)
    del model
    cleanup_gpu()

    for name in run_names:
        keep, kind, kwargs = specs[name]
        model = fresh_model()
        if kind == "svd":
            info = compress_generic_svd(
                model, calibration, target_keep_ratio=keep, device=device, **kwargs
            )
        else:
            info = compress_generic_gptq(
                model,
                calibration,
                target_keep_ratio=keep,
                num_cal_chunks=setting["gptq_cal_chunks"],
                device=device,
                keep_on_cpu=setting["layer_streamed"],
                **kwargs,
            )
        memory = measure_generic_model_memory(model)
        result["runs"][name] = {
            "expert_keep_ratio": round(memory["expert_bytes"] / base_memory["expert_bytes"], 4),
            **evaluate(model, chunks, setting, device, batch),
            "info": info,
        }
        print(name, result["runs"][name], flush=True)
        del model
        cleanup_gpu()

    save_json(args.out or CACHE_DIR / "compress_models" / f"{args.model}.json", result)


if __name__ == "__main__":
    main()
