# Expert Orthogonality in Pretrained Mixture-of-Experts Models

Code and results for *Expert Orthogonality in Pretrained Mixture-of-Experts Models: Implications
for Shared-Base Compression and Active-Expert Pruning* (Andreas Lindeman, 2026;
DOI: [10.5281/zenodo.25839594](https://doi.org/10.5281/zenodo.25839594)).

The repository contains:

- the implementation (`src/moe_ortho/`),
- one script per experiment (`scripts/`),
- the result files behind every table and figure (`results/`, described in `results/README.md`),
- scripts that rebuild the figures and tables from those files,
- CPU unit tests (`tests/`).

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,figures]"
pytest                                  # CPU unit tests, a few seconds
python scripts/make_figures.py          # Figures 1 and 2 from results/
python scripts/make_tables.py           # Tables 2 to 6 and B.2, B.3, B.6, B.7 from results/
```

The experiments were run with Python 3.14, PyTorch 2.16, and Transformers 5.27.1. Models and
datasets are downloaded from the Hugging Face Hub on first use. Intermediate files (calibration
statistics, distillation caches, training corpora, checkpoints) and the output of every script go
to `cache/`, or to the folder named by the `MOE_ORTHO_CACHE` environment variable.

## Experiments

| Paper | Command | Result file |
| --- | --- | --- |
| Table 2, Table 6 | `python scripts/profile_geometry.py --model <model>` | `results/geometry/<model>.json` |
| Table 3 (Granite-1B), Table 4 | `python scripts/compress_granite.py --all`, or `compress_granite.py <config> ...` (`--list` shows them) | `results/compression/granite-1b/<config>.json` |
| Table 3 (SmolLM2, Phi) | `python scripts/compress_models.py --model smollm2-360m-moe` and `--model phi-tiny-moe` | `results/compression/smollm2-360m-moe_and_phi-tiny-moe.json` |
| Table 3, Phi whitened shared SVD | `python scripts/compress_models.py --model phi-tiny-moe --methods whitened_shared_svd --batch-size 2 --c4` | `results/supplementary_checks_1.json` |
| Table 5, Figure 1a (KL+CE) | `python scripts/upcycle_kl_ce.py` | `results/upcycling/kl_ce_curve.json` |
| Table 5 (continual pretraining) | `scripts/upcycle_pretrain.py` (commands for the five arms in its docstring), then `scripts/upcycle_evaluate.py` | `results/upcycling/pretraining_summary.json` |
| Table 5, dense parent whitened SVD | `python scripts/upcycle_dense_parent_svd.py` | `results/supplementary_checks_2.json` |
| Table B.2 | `python scripts/probe_olmoe_checkpoints.py` | `results/olmoe_checkpoint_probe.json` |
| Table B.3 (Granite-1B) | `python scripts/granite_spectra.py` | `results/granite_spectra.json` |
| Table B.3 (SmolLM2, Phi) | written by `scripts/compress_models.py` (`geometry`) | `results/compression/smollm2-360m-moe_and_phi-tiny-moe.json` |
| Figure 2, Table B.6 | `python scripts/prune_active_experts.py --model <model>` | `results/active_experts/<model>.json` |
| Table B.7 | `python scripts/prune_active_experts.py --model <model> --text c4` | `results/supplementary_checks_1.json` |
| Figures 1 and 2 | `python scripts/make_figures.py` | `figures/` |

Model names: `granite-1b`, `phi-tiny-moe`, `olmoe`, `qwen3-30b`, `smollm2-360m-moe`,
`qwen1.5-moe`, `deepseek-v2-lite`, and `smollm2-8x135m` for the dense-cloned control.

## Hardware

- Granite-1B, SmolLM2-360M-MoE, and the KL+CE upcycling runs fit on a 4 GB GPU.
- Phi-tiny-MoE, OLMoE, Qwen1.5-MoE, Qwen3-30B, and DeepSeek-V2-Lite are read from disk one decoder
  layer at a time (`src/moe_ortho/layerwise.py`), so GPU memory only has to hold one layer plus the
  activations.
- `probe_olmoe_checkpoints.py` loads OLMoE whole onto one GPU (about 14 GB in bfloat16).
- The continual-pretraining arms ran on two 24 GB GPUs, about 20 minutes per arm.

## Reproducibility notes

- Perplexities can differ slightly across library versions and GPUs. For example, direct SVD on
  Granite-1B at 50% memory gives 2,396 in our current environment, against the 2,415 reported.
  All conclusions are unaffected.
- `profile_geometry.py` supports Qwen3-30B and DeepSeek-V2-Lite, but the results for these two
  models were produced with an earlier version of the streaming code and were not re-run with
  this version.

## Layout

```
src/moe_ortho/
  common.py, data.py, evaluation.py, calibration.py   loading, data, perplexity, Granite calibration
  layerwise.py                                        layer-by-layer execution, streamed from disk
  geometry.py                                         expert similarity and affine structure
  active_experts.py                                   rescaling rules for active-expert pruning
  generic.py                                          model-agnostic MoE utilities
  layers.py, linalg.py, quantization.py               low-rank modules, SVD/whitening, packing
  compression/                                        one module per compression method
  upcycling/                                          KL+CE upcycling and continual pretraining
scripts/                                              one script per experiment (see above)
results/                                              result files (see results/README.md)
figures/                                              built paper figures
tests/                                                CPU unit tests
```

## Licence

MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`), a source-available licence (not
OSI Open Source). Models and datasets are downloaded from the Hugging Face Hub and keep their own
licences. See [LICENSE](LICENSE).
