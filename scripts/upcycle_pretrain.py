"""Continual pretraining of upcycled SmolLM2-8x135M on up to 18.4M tokens (Table 5, Appendix B.5).

Run on two GPUs with torchrun, one command per arm. The five arms in the paper:

    # r = 0 (10.5M tokens)
    torchrun --nproc_per_node 2 scripts/upcycle_pretrain.py --arm-name std_upcycle_r00 \
        --reinit-frac 0.0 --total-tokens 10485760 \
        --lr-experts 1e-4 --lr-router 3e-4 --lr-backbone 5e-5
    # r = 0.05, low learning rate (the defaults)
    torchrun --nproc_per_node 2 scripts/upcycle_pretrain.py --arm-name std_upcycle
    # r = 0.05, high learning rate
    torchrun --nproc_per_node 2 scripts/upcycle_pretrain.py --arm-name std_upcycle_r05 \
        --reinit-frac 0.05 --lr-experts 9e-4 --lr-router 1.8e-3 --lr-backbone 2e-4
    # r = 0.50 (Drop-Upcycling)
    torchrun --nproc_per_node 2 scripts/upcycle_pretrain.py --arm-name drop_upcycle_r50 \
        --reinit-frac 0.5 --lr-experts 9e-4 --lr-router 1.8e-3 --lr-backbone 2e-4
    # r = 0.50 with the parent's top-10% singular subspace anchored
    torchrun --nproc_per_node 2 scripts/upcycle_pretrain.py --arm-name spectral_core_anchor \
        --reinit-frac 0.5 --lr-experts 9e-4 --lr-router 1.8e-3 --lr-backbone 2e-4 \
        --anchor-mode spectral_core --anchor-shrink-alpha 0.008 --tail-only-reinit

The first run builds and caches the decontaminated training corpus (FineWeb-Edu, C4 train, Python
code), checked for 16-gram overlap against every evaluation set. Checkpoints are written to
the cache folder; evaluate them with upcycle_evaluate.py. Each arm took about 20 minutes on two
RTX 3090 Ti.
"""

from moe_ortho.upcycling.pretraining import train_main

if __name__ == "__main__":
    train_main()
