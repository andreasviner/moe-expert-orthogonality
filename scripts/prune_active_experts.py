"""Active-expert pruning with five output rescaling rules (Figure 2, Tables B.6 and B.7).

    python scripts/prune_active_experts.py --model smollm2-360m-moe
    python scripts/prune_active_experts.py --model granite-1b --text c4 --k 7 6 4 2

All (k', rule) settings advance through the model together, so the checkpoint is read once.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from moe_ortho.active_experts import RULES, mixture_output, prune_routing, selected_expert_outputs
from moe_ortho.calibration import load_or_build_calibration
from moe_ortho.common import CACHE_DIR, default_device, load_tokenizer, save_json
from moe_ortho.data import (
    load_c4_validation_docs,
    load_wikitext_split,
    pack_token_chunks,
    wikitext_test_chunks,
)
from moe_ortho.geometry import coactive_correlation
from moe_ortho.layerwise import DecoderLayer, LayerwiseModel, shared_expert_output
from moe_ortho.linalg import winsorize
from moe_ortho.models import MODELS


def pruned_forward(layer: DecoderLayer, k_keep: int, rule: str, rho: float):
    """Forward function of a MoE block that keeps `k_keep` experts per token."""

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.flatten(0, -2)
        _, weights, index = layer.router(x)
        index, weights = prune_routing(weights, index, k_keep, rule, rho)
        y = mixture_output(layer.block.experts, x, index, weights)
        always_on = shared_expert_output(layer.block, x)
        return (y if always_on is None else y + always_on).view_as(hidden_states)

    return forward


@torch.no_grad()
def estimate_rho(layer: DecoderLayer, x: torch.Tensor, device: str) -> float:
    """Correlation between co-active experts for a sample of MoE inputs of shape [T, d]."""
    x = x.to(device=device, dtype=layer.block.experts.gate_up_proj.dtype)
    _, _, index = layer.router(x)
    return coactive_correlation(selected_expert_outputs(layer.block.experts, x, index).float())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    models = [name for name, spec in MODELS.items() if spec.k_targets]
    parser.add_argument("--model", choices=models, required=True)
    parser.add_argument("--k", type=int, nargs="+", help="override the pruning targets")
    parser.add_argument("--text", choices=("wikitext", "c4"), default="wikitext")
    parser.add_argument("--batch-size", type=int, default=4, help="chunks per forward pass")
    parser.add_argument("--device", default=default_device())
    parser.add_argument(
        "--out", type=Path, help="default: cache/active_experts/<model>_<text>.json"
    )
    args = parser.parse_args()

    spec = MODELS[args.model]
    tokenizer = load_tokenizer(spec.model_id)
    if args.text == "wikitext":
        eval_chunks = wikitext_test_chunks(tokenizer, spec.eval_chunks)
    else:  # Table B.7: the first 300 C4 validation documents
        eval_chunks = pack_token_chunks(tokenizer, load_c4_validation_docs(), spec.eval_chunks, 256)

    # Granite uses its stored calibration activations; the other models sample WikiText-2 here.
    calibration = load_or_build_calibration() if args.model == "granite-1b" else None
    rho_chunks = pack_token_chunks(tokenizer, load_wikitext_split("train"), spec.rho_chunks, 256)

    model = LayerwiseModel(spec.model_id, device=args.device, from_disk=spec.from_disk)
    hidden_cal = model.embed(rho_chunks)
    hidden_base = model.embed(eval_chunks)
    settings = [(k, rule) for k in args.k or spec.k_targets for rule in RULES]
    hidden = {setting: hidden_base.clone() for setting in settings}

    rho: dict[int, float] = {}
    for layer in model.layers():
        if not layer.is_moe:
            hidden_cal = model.advance(layer, hidden_cal, args.batch_size)
            hidden_base = model.advance(layer, hidden_base, args.batch_size)
            hidden = {s: model.advance(layer, h, args.batch_size) for s, h in hidden.items()}
            continue
        if calibration is not None:
            x = calibration["layers"][layer.index]["sample_inputs"].float()
            norms = x.norm(dim=-1)
            x = x[norms <= 5.0 * norms.median()]
        else:
            hidden_cal, act = model.advance_and_record(layer, hidden_cal, args.batch_size)
            x = winsorize(act.sample(max_tokens=512)[0])
        rho[layer.index] = round(estimate_rho(layer, x, args.device), 5)
        hidden_base = model.advance(layer, hidden_base, args.batch_size)
        for (k, rule), h in hidden.items():
            forward = pruned_forward(layer, k, rule, rho[layer.index])
            hidden[k, rule] = model.advance(layer, h, args.batch_size, block_forward=forward)
        print(f"layer {layer.index}: rho = {rho[layer.index]:.4f}", flush=True)

    scores = model.compare(
        hidden_base, {f"{k}/{rule}": h for (k, rule), h in hidden.items()}, eval_chunks
    )
    result = {
        "model": args.model,
        "text": args.text,
        "eval_chunks": spec.eval_chunks,
        "baseline_ppl": scores.pop("baseline")["ppl"],
        "mean_rho": round(sum(rho.values()) / len(rho), 5),
        "rho": rho,
        "pruned": {},
    }
    print(f"baseline PPL {result['baseline_ppl']}, mean rho {result['mean_rho']}")
    for name, score in scores.items():
        k, rule = name.split("/")
        result["pruned"].setdefault(k, {})[rule] = score
        print(f"k' = {k}  {rule:6s}  PPL {score['ppl']:.2f}  KL {score['kl']:.4f}")
    save_json(args.out or CACHE_DIR / "active_experts" / f"{args.model}_{args.text}.json", result)


if __name__ == "__main__":
    main()
