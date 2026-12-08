"""Bundle a demo pack for demo/app.py: the trained SpecAMR seeds of one split, their per-drug Platt maps, the
risk-controlled thresholds from run_risk.py, and a random sample of held-out test isolates.

Run after run_specamr.py (variant full) and run_risk.py for the same split:
    python scripts/export_demo.py --split S1
It writes <results>/demo/ (about 20 MB); zip that folder and run the demo on any computer:
    python demo/app.py --pack demo
Nothing here is a new result: the pack only re-packages saved files. The test isolates are drawn at random
(fixed seed), never picked by hand, so the demo shows the model's mistakes as often as they occur.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _common import base_parser, load_for
from run_risk import ensemble
from run_specamr import checkpoint_path
from specamr import config
from specamr.calibration import calibrate
from specamr.io import available_seeds, load_preds, load_sidecars

MODEL = "specamr_full"
RISK_COLUMNS = ["species", "drug", "op", "alpha", "delta_vme", "beta", "delta_me", "t_S", "t_R", "n_R_cal",
                "n_S_cal", "reportable_S", "reportable_R", "n_R", "n_S", "VME", "VME_lo", "VME_hi", "ME",
                "ME_lo", "ME_hi", "coverage", "NPV", "PPV"]


def _clean(v):
    """JSON-safe scalar: numpy types to Python, NaN to None."""
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    return v


def pick_examples(test: pd.DataFrame, primary, per_class: int, per_other_species: int, seed: int):
    """Rows of the test part, drawn at random: per primary pair `per_class` resistant and `per_class`
    susceptible isolates, then `per_other_species` isolates of every other modelled species."""
    rng = np.random.default_rng(seed)
    picked: dict[int, str] = {}
    for species, drug in primary:
        g = test[(test.species == species) & (test.drug == drug)]
        for y, word in ((1, "resistant"), (0, "susceptible")):
            rows = np.unique(g.loc[g.y == y, "row"].to_numpy())
            rows = [r for r in rows if r not in picked]
            for r in rng.choice(rows, size=min(per_class, len(rows)), replace=False) if rows else []:
                picked[int(r)] = f"random {word} {species} isolate ({drug})"
    primary_species = {s for s, _ in primary}
    for species in sorted(set(test.species) - primary_species):
        rows = [r for r in np.unique(test.loc[test.species == species, "row"].to_numpy()) if r not in picked]
        for r in rng.choice(rows, size=min(per_other_species, len(rows)), replace=False) if rows else []:
            picked[int(r)] = f"random {species} isolate"
    return picked


def main():
    p = base_parser(__doc__)
    p.add_argument("--split", choices=["S1", "S2", "S3"], default="S1")
    p.add_argument("--per-class", type=int, default=4, help="resistant and susceptible isolates per primary pair")
    p.add_argument("--per-other-species", type=int, default=1)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--out", default=None, help="default: <results>/demo")
    args = p.parse_args()
    args.mmap = True                                   # only a few spectra are read
    ds = load_for(args.split, args)
    out = config.RESULTS_DIR / "demo" if args.out is None else Path(args.out)

    seeds = [s for s in available_seeds(args.split, MODEL) if checkpoint_path(args.split, "full", s).exists()]
    if not seeds:
        raise SystemExit(f"No saved {args.split} SpecAMR models: run scripts/run_specamr.py --split {args.split} first.")
    risk_csv = config.RESULTS_DIR / "risk" / f"{args.split}_{MODEL}.csv"
    risk_json = risk_csv.with_suffix(".json")
    if not risk_csv.exists():
        raise SystemExit(f"{risk_csv} is missing: run scripts/run_risk.py --split {args.split} first.")
    risk_seeds = json.loads(risk_json.read_text())["seeds"]
    if sorted(risk_seeds) != seeds:
        raise SystemExit(f"Thresholds were chosen with seeds {risk_seeds} but models exist for {seeds}: "
                         f"re-run scripts/run_risk.py --split {args.split}.")

    if out.exists():
        shutil.rmtree(out)
    (out / "models").mkdir(parents=True)

    # models and their Platt maps (fitted on the validation part, exactly as run_risk.py does)
    first, calib = None, {}
    for s in seeds:
        ck = torch.load(checkpoint_path(args.split, "full", s), map_location="cpu", weights_only=False)
        if first is None:
            first = ck
        elif (ck["out_drugs"], ck["pairs"], ck["vocab"], ck["x_scale"]) != \
                (first["out_drugs"], first["pairs"], first["vocab"], first["x_scale"]):
            raise SystemExit(f"seed {s} was trained on different drugs, pairs or species than seed {seeds[0]}")
        torch.save({k: ck[k] for k in ("state_dict", "vocab", "x_scale", "out_drugs", "pairs", "variant")},
                   out / "models" / f"seed{s}.pt")
        _, maps = calibrate(load_preds(args.split, MODEL, [s]), fit_part="val")
        calib[str(s)] = {d: [float(a), float(c)] for d, (a, c) in maps.items()}

    # thresholds and the test performance of every pair at both operating points
    source = "transferred" if args.split == "S3" else "internal"
    risk = pd.read_csv(risk_csv)
    risk = risk[risk.calibration == source]
    thresholds = [{k: _clean(v) for k, v in r.items()} for r in risk[RISK_COLUMNS].to_dict("records")]

    # random held-out test isolates, with the pipeline's own ensemble probability for each labelled drug
    ens = ensemble(load_preds(args.split, MODEL, seeds))
    test = ens[ens.part == "test"]
    pairs = {(s, d) for s, d in first["pairs"]}
    primary = [pp for pp in config.PRIMARY_PAIRS if pp in pairs]
    picked = pick_examples(test, primary, args.per_class, args.per_other_species, args.sample_seed)
    rows = np.array(sorted(picked), dtype=np.int64)
    spectra = ds.take(rows).astype(np.float16) if rows.size else np.zeros((0, config.N_BINS), np.float16)
    meta = ds.meta
    examples = []
    for i, r in enumerate(rows):
        species = str(meta["species"].iat[r])
        labels = {}
        for d in first["out_drugs"]:
            if (species, d) in pairs:
                y = ds.Y[r, ds.drug_index(d)]
                if not np.isnan(y):
                    labels[d] = "R" if y == 1 else "S"
        mine = test[test.row == r]
        examples.append({
            "id": i, "code": str(meta["code"].iat[r]) if "code" in meta else f"row {r}",
            "species": species, "year": str(meta["year"].iat[r]) if "year" in meta else "",
            "site": str(meta["site"].iat[r]) if "site" in meta else "",
            "sampled_for": picked[int(r)], "labels": labels,
            "pipeline_p": {d: float(v) for d, v in zip(mine.drug, mine.p)},
        })
    np.savez_compressed(out / "examples.npz", spectra=spectra)

    sidecars = load_sidecars(args.split, MODEL)
    smoke = any(sc.get("max_train") for sc in sidecars if sc.get("seed") in seeds)
    gpu = sorted({str(g) for sc in sidecars if sc.get("seed") in seeds
                  for g in [(sc.get("environment") or {}).get("gpu")] if g})
    manifest = {
        "split": args.split, "model": MODEL, "seeds": seeds, "calibration": source,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "smoke_test": bool(smoke), "verified": ds.verified, "trained_on_gpu": gpu,
        "n_bins": config.N_BINS, "mz_start": 2000, "bin_da": 3, "data_scale": ds.scale,
        "x_scale": first["x_scale"], "vocab": first["vocab"], "out_drugs": first["out_drugs"],
        "pairs": first["pairs"], "primary_pairs": [list(pp) for pp in primary],
        "operating_points": config.OPERATING_POINTS, "sample_seed": args.sample_seed,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "calibration.json").write_text(json.dumps(calib, indent=2))
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    (out / "examples.json").write_text(json.dumps(examples, indent=2))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"demo pack: {out} ({size:.1f} MB): {len(seeds)} seeds, {len(thresholds)} threshold rows, "
          f"{len(examples)} test isolates" + ("   [SMOKE TEST: not results]" if smoke else ""))


if __name__ == "__main__":
    main()
