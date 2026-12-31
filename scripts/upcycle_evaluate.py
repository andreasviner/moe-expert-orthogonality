"""Evaluate continual-pretraining checkpoints: perplexity, geometry and compression (Table 5).

    python scripts/upcycle_evaluate.py --ckpt-specs r00_18m=<path> r05_18m=<path> r50_18m=<path>

Each spec is label=path to a checkpoint written by upcycle_pretrain.py. Runs on one GPU.
"""

from moe_ortho.upcycling.pretraining import eval_main

if __name__ == "__main__":
    eval_main()
