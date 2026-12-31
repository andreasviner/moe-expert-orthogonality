"""Expert similarity and last-layer structure (Tables 2 and 6).

    python scripts/profile_geometry.py --model olmoe

Checkpoints larger than memory are read from disk one layer at a time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from moe_ortho.common import (
    CACHE_DIR,
    default_device,
    extract_expert_weights,
    load_tokenizer,
    save_json,
)
from moe_ortho.data import calibration_chunks, load_wikitext_split, pack_token_chunks
from moe_ortho.geometry import layer_geometry, representative_layers, summarize_geometry
from moe_ortho.layerwise import LayerwiseModel, shared_expert
from moe_ortho.models import MODELS


def shared_weights(block):
    """Gate, up, and down weights of the always-active expert and its sigmoid gate, if any."""
    module = shared_expert(block)
    if module is None:
        return None
    gate = getattr(block, "shared_expert_gate", None)
    projections = (module.gate_proj, module.up_proj, module.down_proj)
    return (
        *(p.weight.detach() for p in projections),
        None if gate is None else gate.weight.detach(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--device", default=default_device())
    parser.add_argument(
        "--out", type=Path, help="output file (default: cache/geometry/<model>.json)"
    )
    args = parser.parse_args()

    spec = MODELS[args.model]
    tokenizer = load_tokenizer(spec.model_id)
    if args.model == "granite-1b":  # the first 16 chunks of Granite's calibration text
        chunks = calibration_chunks(tokenizer, num_chunks=16)
    else:
        chunks = pack_token_chunks(
            tokenizer, load_wikitext_split("train"), spec.geometry_chunks, 256
        )

    model = LayerwiseModel(spec.model_id, device=args.device, from_disk=spec.from_disk)
    # Granite's Layer 5 is added because it carries massive activations.
    positions = representative_layers(
        spec.num_moe_layers, extra=(5,) if args.model == "granite-1b" else ()
    )

    hidden = model.embed(chunks)
    rows, position = [], 0
    for layer in model.layers():
        if not layer.is_moe:
            hidden = model.advance(layer, hidden)
            continue
        hidden, act = model.advance_and_record(layer, hidden)
        if position in positions:
            row = layer_geometry(
                extract_expert_weights(layer.block.experts),
                act,
                shared=shared_weights(layer.block),
                device=args.device,
            )
            rows.append({"layer": layer.index, "position": position, **row})
            print(rows[-1], flush=True)
        position += 1

    result = {
        "model": args.model,
        "summary": summarize_geometry(rows),
        "layers": rows,
    }
    print(result["summary"])
    save_json(
        CACHE_DIR / "geometry" / f"{args.model}.json" if args.out is None else args.out, result
    )


if __name__ == "__main__":
    main()
