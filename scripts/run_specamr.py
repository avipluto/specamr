"""Train SpecAMR, its ablations and the per-pair CNN; save predictions for every evaluation part.

Variants (Section V-C):
  full          FiLM species conditioning, shared multi-label heads, augmentation  (SpecAMR)
  nospecies     ablation (i): no species input
  onehot        ablation (ii): one-hot species vector concatenated to the pooled features
  perspecies    ablation (iii): a separate network per species
  pairheads     ablation (iv): one head per (species, antibiotic) instead of shared heads
  noaug         ablation (v): no augmentation
  perpair_cnn   baseline: the same CNN trained separately for each pair, no species input
  finetune      S3 only: start from the saved S3 'full' model and fine-tune FiLM layers + heads on DRIAMS-B
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from _common import base_parser, load_for, model_suffix
from specamr import config, data
from specamr.io import pred_path, save_preds
from specamr.model import SpecAMRNet, SpeciesVocab
from specamr.splits import check_disjoint, grouped_assign, make_split
from specamr.train import TrainConfig, fit, input_scale, long_predictions, pick_device, predict

VARIANTS = {
    "full": dict(conditioning="film", head_mode="drug", augment=True, scope="all"),
    "nospecies": dict(conditioning="none", head_mode="drug", augment=True, scope="all"),
    "onehot": dict(conditioning="onehot", head_mode="drug", augment=True, scope="all"),
    "pairheads": dict(conditioning="film", head_mode="pair", augment=True, scope="all"),
    "noaug": dict(conditioning="film", head_mode="drug", augment=False, scope="all"),
    "perspecies": dict(conditioning="none", head_mode="drug", augment=True, scope="species"),
    "perpair_cnn": dict(conditioning="none", head_mode="drug", augment=True, scope="pair"),
}


def model_name(variant: str) -> str:
    return {"perpair_cnn": "cnn_perpair", "finetune": "specamr_full_ft"}.get(variant, f"specamr_{variant}")


def checkpoint_path(split: str, variant: str, seed: int):
    return config.RESULTS_DIR / "models" / split / variant / f"seed{seed}.pt"


def restrict(ds, rows, species=None):
    rows = np.asarray(rows)
    if species is None:
        return rows
    return rows[np.isin(ds.meta["species"].to_numpy()[rows], list(species))]


def train_units(ds, split, pairs, variant, vocab, species_of_row, x_scale, cfg, args):
    v = VARIANTS[variant]
    if v["scope"] == "all":
        units = [(None, pairs)]
    elif v["scope"] == "species":
        units = [((sp,), g) for sp, g in pairs.groupby("species")]
    else:
        units = [((r.species,), pairs.iloc[[i]]) for i, r in enumerate(pairs.itertuples())]
    frames, infos, last_model, last_cols = [], [], None, None
    for unit_species, unit_pairs in units:
        out_cols = sorted({ds.drug_index(d) for d in unit_pairs["drug"]})
        tr, va = restrict(ds, split.train, unit_species), restrict(ds, split.val, unit_species)
        if args.max_train and len(tr) > args.max_train:          # smoke tests only
            tr = np.sort(np.random.default_rng(0).choice(tr, args.max_train, replace=False))
        label = "all pairs" if unit_species is None else ", ".join(f"{s}-{d}" for s, d in
                                                                    unit_pairs[["species", "drug"]].values)
        print(f"  unit: {label} ({len(out_cols)} outputs, {len(tr):,} training spectra)", flush=True)
        net = SpecAMRNet(len(out_cols), len(vocab), conditioning=v["conditioning"], head_mode=v["head_mode"])
        eval_pairs = list(unit_pairs[["species", "drug"]].itertuples(index=False, name=None))
        net, info = fit(net, ds, tr, va, species_of_row, out_cols, eval_pairs, cfg, x_scale)
        infos.append({"unit": label, **{k: info[k] for k in ("best_epoch", "best_val", "n_train")},
                      "epochs_run": len(info["history"])})
        for part, rows in split.parts().items():
            if part == "train":
                continue
            r = restrict(ds, rows, unit_species)
            logits = predict(net, ds, r, species_of_row[r], x_scale)
            frames.append(long_predictions(ds, r, logits, out_cols, unit_pairs, part))
        last_model, last_cols = net, out_cols
    return pd.concat(frames, ignore_index=True), infos, last_model, last_cols


def finetune(ds, split, seed, cfg, args):
    ckpt = torch.load(checkpoint_path("S3", "full", seed), map_location="cpu", weights_only=False)
    vocab = SpeciesVocab.from_dict(ckpt["vocab"])
    species_of_row = vocab.encode(ds.meta["species"].to_numpy())
    out_cols = [ds.drug_index(d) for d in ckpt["out_drugs"]]
    pairs = pd.DataFrame(ckpt["pairs"], columns=["species", "drug"])
    net = SpecAMRNet(len(out_cols), len(vocab), conditioning="film", head_mode="drug")
    net.load_state_dict(ckpt["state_dict"])
    ft = split.extra["finetune"]
    q = grouped_assign(ds.meta["case_id"].to_numpy()[ft], (0.8, 0.2), seed)
    ft_cfg = TrainConfig(**{**cfg.to_dict(), "lr": args.finetune_lr, "epochs": args.finetune_epochs,
                            "patience": 5, "freeze_batchnorm": True})
    net, info = fit(net, ds, ft[q == 0], ft[q == 1], species_of_row, out_cols,
                    list(pairs.itertuples(index=False, name=None)), ft_cfg, ckpt["x_scale"],
                    params=net.finetune_parameters())
    frames = []
    for part in ("test", "local_cal"):
        r = split.parts()[part]
        frames.append(long_predictions(ds, r, predict(net, ds, r, species_of_row[r], ckpt["x_scale"]),
                                       out_cols, pairs, part))
    # the A-side validation predictions are needed to fit the Platt map, as for the base model
    r = split.val
    frames.append(long_predictions(ds, r, predict(net, ds, r, species_of_row[r], ckpt["x_scale"]),
                                   out_cols, pairs, "val"))
    infos = [{"unit": "finetune on DRIAMS-B", "best_epoch": info["best_epoch"], "n_train": info["n_train"],
              "epochs_run": len(info["history"])}]
    return pd.concat(frames, ignore_index=True), infos, ckpt["x_scale"]


def main():
    p = base_parser(__doc__)
    p.add_argument("--split", choices=["S1", "S2", "S3"], required=True)
    p.add_argument("--variant", choices=list(VARIANTS) + ["finetune"], default="full")
    p.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    p.add_argument("--pairs", choices=["primary", "all"], default=None,
                   help="pairs for perspecies/perpair_cnn (default primary); multi-label variants use all pairs")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--device", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--finetune-lr", type=float, default=1e-4)
    p.add_argument("--finetune-epochs", type=int, default=50)
    p.add_argument("--max-train", type=int, default=None, help="subsample training spectra (smoke tests only)")
    p.add_argument("--skip-existing", action="store_true", help="skip seeds that already have saved predictions")
    args = p.parse_args()
    if args.variant == "finetune" and args.split != "S3":
        p.error("--variant finetune needs --split S3")

    ds = load_for(args.split, args)
    split = make_split(ds, args.split, config.SPLIT_SEED)
    check_disjoint(ds, split)
    pairs = data.select_pairs(ds, split.train)
    scope = VARIANTS.get(args.variant, {}).get("scope")
    if scope in ("species", "pair") and (args.pairs or "primary") == "primary":
        prim = set(data.primary_pairs(ds))
        pairs = pairs[[(s, d) in prim for s, d in zip(pairs.species, pairs.drug)]].reset_index(drop=True)
    print(f"[{args.split}] {args.variant}: {len(pairs)} pairs, device {pick_device(args.device)}", flush=True)

    if args.variant != "finetune":
        out_cols_all = sorted({ds.drug_index(d) for d in pairs["drug"]})
        labelled = split.train[~np.isnan(ds.Y[np.ix_(split.train, out_cols_all)]).all(axis=1)]
        vocab = SpeciesVocab.build(ds.meta["species"].to_numpy()[labelled], config.MIN_SPECIES_COUNT)
        species_of_row = vocab.encode(ds.meta["species"].to_numpy())
        x_scale = input_scale(ds, split.train)

    for seed in args.seeds:
        if args.skip_existing and pred_path(args.split, model_name(args.variant) + model_suffix(args), seed).exists():
            print(f"[{args.split}] {args.variant} seed {seed}: already done, skipping")
            continue
        cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, patience=args.patience, seed=seed,
                          device=args.device, amp=not args.no_amp,
                          augment=VARIANTS.get(args.variant, {}).get("augment", True))
        print(f"[{args.split}] {args.variant} seed {seed}", flush=True)
        if args.variant == "finetune":
            preds, infos, xs = finetune(ds, split, seed, cfg, args)
            extra = {"x_scale": xs}
        else:
            preds, infos, net, out_cols = train_units(ds, split, pairs, args.variant, vocab, species_of_row,
                                                      x_scale, cfg, args)
            extra = {"x_scale": x_scale, "n_species_rows": len(vocab), "n_outputs": len(out_cols_all)}
            if VARIANTS[args.variant]["scope"] == "all":
                path = checkpoint_path(args.split, args.variant, seed)
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": net.state_dict(), "vocab": vocab.to_dict(), "x_scale": x_scale,
                            "out_drugs": [ds.drugs[j] for j in out_cols], "variant": args.variant,
                            "pairs": pairs[["species", "drug"]].values.tolist(), "config": cfg.to_dict()}, path)
        path = save_preds(preds, args.split, model_name(args.variant) + model_suffix(args), seed,
                          {"variant": args.variant, "config": cfg.to_dict(), "units": infos,
                           "verified": ds.verified, "split_notes": split.notes,
                           "max_train": args.max_train, "merge_intermediate": ds.info["merge_intermediate"],
                           **extra})
        print(f"  saved {path}")


if __name__ == "__main__":
    main()
