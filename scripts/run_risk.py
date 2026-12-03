"""Calibration and risk-controlled operating points (Table IV and Section VI-C).

Per seed: per-drug Platt scaling fitted on the validation part. Ensemble score: mean calibrated probability
over seeds. Per pair: thresholds chosen on the calibration part (first isolate per case only) at OP-S and OP-F,
then evaluated on the test part. For S3 the thresholds come from DRIAMS-A (transferred) and, separately, from
the DRIAMS-B site-local calibration part (recalibrated).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _common import base_parser, load_for
from specamr import config
from specamr.calibration import calibrate, ece
from specamr.io import available_seeds, load_preds
from specamr.risk import evaluate, fda_acceptable, select_thresholds
from specamr.splits import first_per_case

KEYS = ["part", "row", "case_id", "species", "drug", "y"]


def ensemble(preds: pd.DataFrame) -> pd.DataFrame:
    calibrated = []
    for seed, g in preds.groupby("seed"):
        c, _ = calibrate(g, fit_part="val")
        calibrated.append(c)
    allp = pd.concat(calibrated, ignore_index=True)
    return allp.groupby(KEYS, as_index=False).agg(p=("p", "mean"), n_seeds=("seed", "nunique"))


def main():
    p = base_parser(__doc__)
    p.add_argument("--split", choices=["S1", "S2", "S3"], required=True)
    p.add_argument("--model", default="specamr_full")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="default: every seed found")
    args = p.parse_args()
    args.mmap = True                       # only metadata is needed here
    ds = load_for(args.split, args)
    seeds = args.seeds or available_seeds(args.split, args.model)
    ens = ensemble(load_preds(args.split, args.model, seeds))

    calib_sources = [("transferred" if args.split == "S3" else "internal", "cal")]
    if args.split == "S3":
        calib_sources.append(("site_recalibrated", "local_cal"))

    records = []
    for (species, drug), g in ens.groupby(["species", "drug"]):
        test = g[g.part == "test"]
        if test.empty:
            continue
        test_y, test_p = test["y"].to_numpy(), test["p"].to_numpy()
        base = {"species": species, "drug": drug, "n_seeds": int(g["n_seeds"].max()),
                "ece_test": ece(test_p, test_y), "prevalence_test": float(test_y.mean())}
        for source, part in calib_sources:
            cal = g[g.part == part]
            keep = set(first_per_case(ds, cal["row"].to_numpy()))
            cal = cal[cal["row"].isin(keep)]
            for op, prm in config.OPERATING_POINTS.items():
                th = select_thresholds(cal["p"].to_numpy(), cal["y"].to_numpy(), **prm)
                ev = evaluate(test_p, test_y, th["t_S"], th["t_R"])
                records.append({**base, "calibration": source, "op": op, **prm, **th, **ev,
                                "vme_target_met": bool(ev["VME"] <= prm["alpha"]),
                                "fda_acceptable": fda_acceptable(ev["VME_lo"], ev["VME_hi"], ev["ME"])})

    out = pd.DataFrame(records)
    if out.empty:
        raise SystemExit(f"No test predictions for any pair in {args.split}/{args.model}: nothing to evaluate. "
                         "Check the split sizes printed by scripts/check_data.py.")
    out_dir = config.RESULTS_DIR / "risk"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.split}_{args.model}.csv"
    out.to_csv(path, index=False)
    (out_dir / f"{args.split}_{args.model}.json").write_text(json.dumps(
        {"split": args.split, "model": args.model, "seeds": seeds, "verified": ds.verified}, indent=2))
    show = ["species", "drug", "calibration", "op", "n_R_cal", "t_S", "t_R", "VME", "VME_lo", "VME_hi", "ME",
            "coverage", "NPV", "PPV", "reportable_S"]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(out[show].round(4).to_string(index=False))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
