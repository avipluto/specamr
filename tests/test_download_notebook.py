"""Checks the parsing half of notebooks/01_download_driams_colab.ipynb on a fake extracted folder.

The download itself (Dryad -> tar) only runs on Colab; this tests everything after it.
"""
import json
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from specamr import data

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "01_download_driams_colab.ipynb"


class _ThreadPool(ThreadPoolExecutor):
    def __init__(self, mp_context=None, **kw):
        super().__init__(**kw)


def _notebook_namespace(tmp_path):
    pytest.importorskip("requests")
    cells = [c for c in json.loads(NB.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    ns = {}
    exec("".join(cells[0]["source"]), ns)          # settings
    exec("".join(cells[2]["source"]), ns)          # helper functions
    ns["WORK"], ns["DRIVE_OUT"] = tmp_path / "work", tmp_path / "drive"
    ns["WORK"].mkdir(); ns["DRIVE_OUT"].mkdir()
    ns["ProcessPoolExecutor"] = _ThreadPool        # no fork on Windows; same code path otherwise
    ns["multiprocessing"] = types.SimpleNamespace(get_context=lambda method: None)
    return ns


def test_build_site_on_fake_extract(tmp_path):
    ns = _notebook_namespace(tmp_path)
    raw = tmp_path / "raw_B"
    bdir, idir = raw / "DRIAMS-B" / "binned_6000" / "2018", raw / "DRIAMS-B" / "id" / "2018"
    bdir.mkdir(parents=True); idir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    codes = [f"code{i:03d}" for i in range(12)]
    truth = {}
    for i, c in enumerate(codes[:-1]):                       # last code has no spectrum file
        v = rng.uniform(0, 2e-3, 6000)
        truth[c] = v
        n = 5999 if i == 3 else 6000                          # one broken file
        lines = ["bin_index binned_intensity"] + [f"{k} {v[k]:.8e}" for k in range(n)]
        (bdir / f"{c}.txt").write_text("\n".join(lines) + "\n")
    pd.DataFrame({"code": codes, "species": ["Escherichia coli"] * 12,
                  "Ceftriaxone": ["R", "S"] * 6, "Ciprofloxacin": ["S"] * 12}).to_csv(idir / "2018_clean.csv",
                                                                                       index=False)
    (raw / "DRIAMS-B" / "id" / "2018" / "notes.csv").write_text("a,b\n1,2\n")   # ignored: not *_clean.csv

    summary = ns["build_site"]("B", raw, check_fp16=True)
    assert summary["rows_kept"] == 11 and summary["spectra_ok"] == 10 and summary["rows_without_spectrum"] == 1

    drive = ns["DRIVE_OUT"]
    X = np.load(drive / "driams_B_spectra.npy")
    meta = pd.read_csv(drive / "driams_B_meta.csv.gz")
    assert X.shape == (11, 6000) and X.dtype == np.float16
    r = int(meta.index[meta.code == "code000"][0])
    assert np.allclose(X[r].astype(np.float32) / 1000.0, truth["code000"], rtol=2e-3, atol=1e-7)

    # the project loader reads the notebook's output
    (drive / "manifest.json").write_text(json.dumps({"scale": 1000.0, "sites": {"B": {
        "sha256": data.KNOWN_SHA256["B"], "sha256_verified": True}}}))
    ds = data.load(("B",), drive)
    assert len(ds.meta) == 10 and ds.drugs == ["Ceftriaxone", "Ciprofloxacin"]
    assert ds.info["sites"]["B"]["case_column"] is None
