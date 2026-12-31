"""Short KL+CE upcycling runs on SmolLM2-8x135M and their compression results (Table 5, Figure 3).

    python scripts/upcycle_kl_ce.py

Starts from the dense-cloned SmolLM2-8x135M, pushes the experts apart in stages and saves five
checkpoints at mean weight cosine 0.75, 0.50, 0.30, 0.16 and 0.08. Each checkpoint is evaluated
uncompressed, joined into one FFN, with shared-base and direct SVD at 30% expert memory, and with
GPTQ at 20%. Fits on a 4 GB GPU; the full run took about 25 minutes on an RTX 3050 Ti.
The defaults below are the settings used in the paper.
"""

from __future__ import annotations

import argparse

from moe_ortho.common import CACHE_DIR, default_device
from moe_ortho.upcycling.kl_ce import run_kl_ce_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-r0", action="store_true", help="skip the dense-clone checkpoint")
    parser.add_argument("--explore-lr", type=float, default=5.5e-3)
    parser.add_argument("--explore-div-eta", type=float, default=0.018)
    parser.add_argument("--polish-lr", type=float, default=3.5e-3)
    parser.add_argument("--kl-weight", type=float, default=0.65)
    parser.add_argument("--router-temp", type=float, default=4.5)
    parser.add_argument("--switch-aux-coef", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=str(CACHE_DIR / "upcycling" / "kl_ce_curve.json"))
    args = parser.parse_args()

    run_kl_ce_sweep(
        include_dense_r0=not args.skip_r0,
        explore_lr=args.explore_lr,
        explore_div_eta=args.explore_div_eta,
        polish_lr=args.polish_lr,
        kl_weight=args.kl_weight,
        router_temp=args.router_temp,
        switch_aux_coef=args.switch_aux_coef,
        seed=args.seed,
        device=args.device or default_device(),
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
