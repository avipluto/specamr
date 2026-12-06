"""Step 1 after the download: what is really in the data, before any model is trained.

Prints and saves: whether the download is verified, spectra per site and year, the detected antibiotic
columns, whether case or patient numbers exist (they decide the split groups), split sizes, and the
species-drug pairs that pass the >=100 R / >=100 S rule. These replace the paper's "38 pairs, 19 species,
24 antibiotics".
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _common import apply_dirs, base_parser
from specamr import config, data
from specamr.splits import check_disjoint, make_split


def main():
    p = base_parser(__doc__)
    p.add_argument("--sites", nargs="+", default=["A", "B"])
    args = p.parse_args()
    apply_dirs(args)
    ds = data.load(sites=tuple(args.sites), data_dir=config.DATA_DIR,
                   merge_intermediate=not args.no_merge_intermediate, in_memory=False)
    m = ds.meta
    out = {"verified": ds.verified, "info": ds.info, "drugs_detected": ds.drugs,
           "spectra_by_site_year": {f"{s}-{y}": int(n) for (s, y), n in m.groupby(["site", "year"]).size().items()},
           "n_species": int(m["species"].nunique()), "splits": {}}

    print(f"Download verified against Dryad: {ds.verified}")
    print(f"Spectra kept: {len(m):,}  (dropped: bad spectrum {ds.info['dropped_bad_spectrum']:,}, "
          f"excluded species {ds.info['dropped_species']:,}, no label {ds.info['dropped_no_label']:,})")
    print("Spectra by site and year:")
    print(m.groupby(["site", "year"]).size().to_string())
    print(f"\n{len(ds.drugs)} antibiotic columns detected (check this list by eye):\n  " + ", ".join(ds.drugs))
    by_site = ds.info.get("drugs_by_site", {})
    if len(by_site) > 1:
        for site, ds_drugs in by_site.items():
            others = set().union(*(set(v) for s, v in by_site.items() if s != site))
            only = sorted(set(ds_drugs) - others)
            print(f"  only in DRIAMS-{site} ({len(only)}): " + (", ".join(only) or "none"))
    if ds.info.get("drug_renames"):
        print("  renamed to match DRIAMS-A spelling:", ds.info["drug_renames"])
    print(f"\nSplit groups (group_by = {ds.info['group_by']}):")
    for site, si in ds.info["sites"].items():
        if si["group_column"]:
            via = si["rows_via"]
            print(f"  DRIAMS-{site}: grouped by {si['group_kind']} number (column {si['group_column']})"
                  + (f", rows without one fall back to {', '.join(si['fallback_columns'])}" if si["fallback_columns"]
                     else "") + ":")
            print(f"    all {si['rows']:,} rows: " + ", ".join(f"{n:,} placed by {k}" for k, n in via.items())
                  + f"; {si['n_groups']:,} groups, largest {si['largest_group']:,} spectra, "
                  f"{si['groups_in_several_years']:,} groups appear in more than one year")
            if si["fallback_columns"]:
                print(f"    {si['fallback_joined_first']:,} rows without a {si['group_kind']} number joined their "
                      f"{si['group_kind']} through the fallback number; {si['fallback_ambiguous']:,} rows had a "
                      f"fallback number shared by several {si['group_kind']}s (kept as their own group)")
            kept = m.loc[m["site"] == site, "group_via"].value_counts()
            print(f"    kept {int(kept.sum()):,} spectra: " + ", ".join(f"{int(n):,} placed by {k}" for k, n in kept.items()))
        else:
            print(f"  DRIAMS-{site}: no case or patient numbers, every spectrum is its own group")
        print(f"  DRIAMS-{site}: date column = {si['date_column']}")
    print("\nMost common species:")
    print(m["species"].value_counts().head(15).to_string())

    prim = data.primary_pairs(ds)
    pair_dir = config.RESULTS_DIR / "pairs"
    pair_dir.mkdir(parents=True, exist_ok=True)
    for name in ["S1", "S2", "S3"]:
        if name == "S3" and "B" not in args.sites:
            continue
        sp = make_split(ds, name, config.SPLIT_SEED)
        check_disjoint(ds, sp)
        pairs = data.select_pairs(ds, sp.train)
        pairs.to_csv(pair_dir / f"{name}.csv", index=False)
        sizes = {k: int(len(v)) for k, v in sp.parts().items()}
        prim_counts = {}
        for s, d in prim:
            j = ds.drug_index(d)
            prim_counts[f"{s} - {d}"] = {part: {"R": int(np.nansum(ds.Y[rows, j] == 1)),
                                                "S": int(np.nansum(ds.Y[rows, j] == 0))}
                                         for part, rows in ((k, data.pair_rows(ds, v, s, d))
                                                            for k, v in sp.parts().items())}
        out["splits"][name] = {"sizes": sizes, "n_pairs": int(len(pairs)),
                               "n_species": int(pairs["species"].nunique()),
                               "n_drugs": int(pairs["drug"].nunique()), "primary": prim_counts, "notes": sp.notes}
        print(f"\n{name}: parts {sizes}")
        for note in sp.notes:
            print("  note:", note)
        print(f"  pairs with >= {config.MIN_RESISTANT} R and >= {config.MIN_SUSCEPTIBLE} S in train: "
              f"{len(pairs)} pairs, {pairs['species'].nunique()} species, {pairs['drug'].nunique()} antibiotics")
        for k, v in prim_counts.items():
            print(f"  {k}: " + "; ".join(f"{part} R={c['R']} S={c['S']}" for part, c in v.items()))

    path = config.RESULTS_DIR / "data_summary.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nSaved {path} and {pair_dir}/S*.csv")


if __name__ == "__main__":
    main()
