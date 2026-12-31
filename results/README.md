# Result files

The files behind the paper's tables and figures, as produced by the experiments. Perplexities are
on WikiText-2 (WT2) test chunks of 256 tokens unless a key says otherwise. New runs of the scripts
write to `cache/` and leave this folder unchanged.

| File | Contents | Paper |
| --- | --- | --- |
| `geometry/<model>.json` | Per-layer expert similarity: weight cosine, nearest-neighbour output cosine `func_nn` (c_fn), pair cosine, affine R² of the routed output, shared-expert energy share and R² | Tables 2 and 6, Figure 1a (band) |
| `compression/granite-1b/<config>.json` | One file per configuration of `scripts/compress_granite.py`; `metrics.heldout_ppl` is WT2 PPL, `metrics.expert_keep_ratio` the expert memory fraction | Tables 3 and 4, Figure 1b |
| `compression/smollm2-360m-moe_and_phi-tiny-moe.json` | Runs of `scripts/compress_models.py`, plus the weight spectra of both models (`geometry`) | Tables 3 and B.3, Figure 1b |
| `upcycling/kl_ce_curve.json` | Dense clone and five KL+CE checkpoints: geometry and compression results | Tables 5 and B.5, Figure 1a |
| `upcycling/pretraining_summary.json` | Continual-pretraining arms and their checkpoints, the dense parent under the same evaluation, corpus statistics | Tables 5, B.4 and B.5, Figure 1a |
| `upcycling/pretraining_dense_parent.json` | Dense parent under the continual-pretraining evaluation | Table 5 |
| `active_experts/<model>.json` | Active-expert pruning: PPL for each k' and rule, per-layer ρ | Figure 2, Table B.6 |
| `olmoe_checkpoint_probe.json` | Matched-memory SVD probe on OLMoE checkpoints, Layers 0 and 15 | Table B.2 |
| `granite_spectra.json` | Effective rank of Granite-1B gate/up weights, plain and whitened | Table B.3 |
| `supplementary_checks_1.json` | Phi-tiny-MoE whitened shared-base SVD (batch size 2), random-pair cosine SD, K = 4 clustered bases, residual norms, C4 active-expert runs | Tables 2, 3 and B.7 |
| `supplementary_checks_2.json` | Whitened SVD on the dense parent, permuted-checkpoint alignment checks, active-expert rows for all models | Tables 5, B.5 and B.6 |

## Names used inside the files

Some files keep the method names of the original experiment code:

| Name in file | Meaning in the paper |
| --- | --- |
| `naive_svd`, `shared_svd` | shared-base SVD |
| `perm_align` | monomial alignment followed by shared-base SVD |
| `procrustes_align` | Procrustes alignment followed by shared-base SVD |
| `whitened_svd` | whitened shared-base SVD |
| `whitened_direct` | whitened direct SVD |
| `gptq_20pct`, `gptq_k20` | Hadamard GPTQ at 20% expert memory |
| `func_nn` | c_fn, the median nearest-neighbour output cosine |
| `renorm_raw` | renormalization (γ = 1) |
| `ebing_l1_token` | γ_L1 |
| `ours_l2_token` | γ_L2 |
| `ours_l2_corr_token` | γ_var(ρ) |
| `mmse_corr_token` | γ_MMSE(ρ) |
| `k30`, `k50`, ... | 30%, 50%, ... of expert memory |
| `regime1_smollm2_360m_qwen2moe`, `regime3_phi_tiny_moe_3_8b` | SmolLM2-360M-MoE, Phi-tiny-MoE |
