"""Per-pair logistic regression, LightGBM and MLP baselines (Table III rows)."""
from __future__ import annotations

from _common import base_parser, load_for, model_suffix
from specamr import config, data
from specamr.baselines import run_pair_baseline
from specamr.io import pred_path, save_preds
from specamr.splits import check_disjoint, make_split
from specamr.train import input_scale


def main():
    p = base_parser(__doc__)
    p.add_argument("--split", choices=["S1", "S2", "S3"], required=True)
    p.add_argument("--models", nargs="+", default=["lr", "lgbm", "mlp"], choices=["lr", "lgbm", "mlp"])
    p.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    p.add_argument("--pairs", choices=["primary", "all"], default="primary")
    p.add_argument("--skip-existing", action="store_true", help="skip seeds that already have saved predictions")
    args = p.parse_args()

    ds = load_for(args.split, args)
    split = make_split(ds, args.split, config.SPLIT_SEED)
    check_disjoint(ds, split)
    pairs = data.select_pairs(ds, split.train)
    if args.pairs == "primary":
        prim = set(data.primary_pairs(ds))
        pairs = pairs[[(s, d) in prim for s, d in zip(pairs.species, pairs.drug)]].reset_index(drop=True)
    x_scale = input_scale(ds, split.train)
    for name in args.models:
        seeds = args.seeds[:1] if name == "lr" else args.seeds   # logistic regression is deterministic
        for seed in seeds:
            if args.skip_existing and pred_path(args.split, f"baseline_{name}{model_suffix(args)}", seed).exists():
                print(f"[{args.split}] baseline {name}, seed {seed}: already done, skipping")
                continue
            print(f"[{args.split}] baseline {name}, seed {seed}", flush=True)
            preds, notes = run_pair_baseline(name, ds, split, pairs, seed, x_scale)
            path = save_preds(preds, args.split, f"baseline_{name}{model_suffix(args)}", seed,
                              {"pairs": args.pairs, "notes": notes, "x_scale": x_scale, "verified": ds.verified,
                               "split_notes": split.notes, "merge_intermediate": ds.info["merge_intermediate"]})
            print(f"  saved {path}")


if __name__ == "__main__":
    main()
