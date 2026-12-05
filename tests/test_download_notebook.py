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


def _cell(cells, first_line_start):
    for c in cells:
        src = "".join(c["source"])
        if src.startswith(first_line_start):
            return src
    raise KeyError(first_line_start)


def _notebook_namespace(tmp_path):
    pytest.importorskip("requests")
    cells = [c for c in json.loads(NB.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    ns = {}
    exec(_cell(cells, "# Step 0"), ns)
    exec(_cell(cells, "# Step 2"), ns)
    ns["WORK"], ns["DRIVE_OUT"] = tmp_path / "work", tmp_path / "drive"
    ns["WORK"].mkdir(); ns["DRIVE_OUT"].mkdir()
    ns["ProcessPoolExecutor"] = _ThreadPool        # no fork on Windows; same code path otherwise
    ns["multiprocessing"] = types.SimpleNamespace(get_context=lambda method: None)
    ns["manifest_cell"] = _cell(cells, "# Step 5")
    return ns


def _write_spectrum(path, values, n=6000):
    lines = ["bin_index binned_intensity"] + [f"{k} {values[k]:.8e}" for k in range(n)]
    path.write_text("\n".join(lines) + "\n")


def test_build_site_on_fake_extract(tmp_path):
    ns = _notebook_namespace(tmp_path)
    raw = tmp_path / "raw_B"
    bdir, idir = raw / "DRIAMS-B" / "binned_6000" / "2018", raw / "DRIAMS-B" / "id" / "2018"
    bdir.mkdir(parents=True); idir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    codes = [f"code{i:03d}" for i in range(14)]
    combined = [f"{c}_MALDI1" for c in codes]
    truth = {}
    for i, c in enumerate(codes[:-1]):                       # last row has no spectrum file at all
        v = rng.uniform(0, 2e-3, 6000)
        truth[c] = v
        name = combined[i] if i >= 10 else c                  # rows 10-12: file named by combined_code
        _write_spectrum(bdir / f"{name}.txt", v, n=5999 if i == 3 else 6000)   # one broken file
    _write_spectrum(bdir / "orphan.txt", rng.uniform(0, 1e-3, 6000))           # file with no label row
    pd.DataFrame({"code": codes, "combined_code": combined, "species": ["Escherichia coli"] * 14,
                  "Ceftriaxone": ["R", "S"] * 7, "Cotrimoxazol": ["S"] * 14}).to_csv(idir / "2018_clean.csv",
                                                                                  index=False)
    (idir / "2018_strat.csv").write_text("code,case_no\ncode000,77\n")          # not a label table

    summary = ns["build_site"]("B", raw, check_fp16=True)
    assert summary["rows_kept"] == 13 and summary["spectra_ok"] == 12 and summary["rows_without_spectrum"] == 1
    assert summary["matched_by"] == {"code": 10, "combined_code": 3}
    assert summary["files_without_label_row"] == 1 and summary["binned_files"] == 14
    assert summary["case_like_columns"] == ["case_no"]

    drive = ns["DRIVE_OUT"]
    X = np.load(drive / "driams_B_spectra.npy")
    meta = pd.read_csv(drive / "driams_B_meta.csv.gz")
    assert X.shape == (13, 6000) and X.dtype == np.float16
    for c in ("code000", "code011"):
        r = int(meta.index[meta.code == c][0])
        assert np.allclose(X[r].astype(np.float32) / 1000.0, truth[c], rtol=2e-3, atol=1e-7)

    # Step 5 keeps a site that was not re-run in this session (DRIAMS-A) and replaces the one that was
    (drive / "manifest.json").write_text(json.dumps({"sites": {
        "A": {"sha256": data.KNOWN_SHA256["A"], "sha256_verified": True, "rows_kept": 111257},
        "B": {"sha256": "old", "sha256_verified": False}}}))
    ns["SUMMARY"]["B"] = summary | {"sha256": data.KNOWN_SHA256["B"], "dryad_file_id": 4244501}
    exec(ns["manifest_cell"], ns)
    man = json.loads((drive / "manifest.json").read_text())
    assert man["sites"]["A"]["rows_kept"] == 111257 and man["sites"]["A"]["sha256_verified"]
    assert man["sites"]["B"]["sha256_verified"] and man["sites"]["B"]["rows_kept"] == 13

    # the project loader reads the notebook's output
    ds = data.load(("B",), drive)
    assert len(ds.meta) == 12 and ds.drugs == ["Ceftriaxone", "Cotrimoxazol"]
    assert ds.info["sites"]["B"]["case_column"] is None
