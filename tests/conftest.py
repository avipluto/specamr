"""Toy DRIAMS-shaped data for testing the CODE ONLY.

These spectra are random numbers with planted peaks. Nothing computed from them is a result and nothing
here is ever written to the project's data/ or results/ folders.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from specamr.data import KNOWN_SHA256  # noqa: E402

SPECIES = ["Staphylococcus aureus", "Escherichia coli", "Klebsiella pneumoniae", "Klebsiella oxytoca"]
DRUGS = ["Oxacillin", "Ceftriaxone", "Ciprofloxacin"]


def _site(rng, site, n, years, with_case):
    rows = []
    X = np.abs(rng.normal(0, 1, size=(n, 6000))).astype(np.float32) * 0.2
    for i in range(n):
        sp = SPECIES[(i // 4) % 4] if rng.random() > 0.02 else "MIX!Escherichia coli"
        year = years[i % len(years)]
        X[i, 100 + 50 * SPECIES.index(sp.replace("MIX!", ""))] += 3.0           # species marker peak
        labels = {}
        for k, d in enumerate(DRUGS):
            if d == "Oxacillin" and "aureus" not in sp:
                labels[d] = np.nan
                continue
            if d == "Ceftriaxone" and "aureus" in sp:
                labels[d] = np.nan
                continue
            r = rng.random() < 0.3
            if r:
                X[i, 2000 + 300 * k] += rng.normal(1.5, 0.5)                    # resistance marker peak
            labels[d] = ("I" if rng.random() < 0.05 else "R") if r else ("S" if rng.random() > 0.02 else "-")
        rows.append({"code": f"{site}{i:06d}", "species": sp, "laboratory_species": sp,
                     # rows i and i+16 share a case (same year and species), like repeat isolates of one stay
                     "case_no": (f"C{i % 4}_{(i // 4) % 4}_{i // 32}" if with_case else np.nan),
                     "acquisition_date": f"{year}-03-01",
                     "workstation": "MS1", "year": str(year), **labels})
    return X * 1e-3, pd.DataFrame(rows)


@pytest.fixture(scope="session")
def toy_data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("toy_driams")
    rng = np.random.default_rng(0)
    manifest = {"scale": 1000.0, "sites": {}}
    for site, n, years, with_case in (("A", 3200, [2015, 2016, 2017, 2018], True), ("B", 900, [2018], False)):
        X, meta = _site(rng, site, n, years, with_case)
        meta.insert(0, "row", np.arange(n))
        meta.insert(1, "site", site)
        meta["source_csv"] = f"DRIAMS-{site}/id/x_clean.csv"
        meta["binned_path"] = "x"
        meta["spectrum_ok"] = True
        meta.loc[5, "spectrum_ok"] = False
        np.save(d / f"driams_{site}_spectra.npy", (X * 1000).astype(np.float16))
        meta.to_csv(d / f"driams_{site}_meta.csv.gz", index=False, compression="gzip")
        manifest["sites"][site] = {"sha256": KNOWN_SHA256[site], "sha256_verified": True}
    (d / "manifest.json").write_text(json.dumps(manifest))
    return d
