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
    # case/patient numbers live in a separate file, written as "<number>_<year>_<species>" like DRIAMS-A's
    (idir / "2018_strat.csv").write_text("code,case_no,patient_no\n"
                                         "code000,77_2018_Escherichia coli,5_2018_Escherichia coli\n"
                                         "code001,78_2018_Escherichia coli,5_2018_Escherichia coli\n")

    summary = ns["build_site"]("B", raw, check_fp16=True)
    assert summary["rows_kept"] == 13 and summary["spectra_ok"] == 12 and summary["rows_without_spectrum"] == 1
    assert summary["matched_by"] == {"code": 10, "combined_code": 3}
    assert summary["files_without_label_row"] == 1 and summary["binned_files"] == 14
    assert summary["case_like_columns"] == ["case_no", "patient_no"]
    assert summary["id_columns"]["columns"] == ["case_no", "patient_no"]
    assert summary["id_columns"]["rows_matched"] == 2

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
    si = ds.info["sites"]["B"]
    assert si["group_column"] == "patient_no" and si["rows_with_group"] == 2 and si["n_groups"] == 1
    cid = dict(zip(ds.meta["code"], ds.meta["case_id"]))
    assert cid["code000"] == cid["code001"] == "B:patient:5" and cid["code002"] == "B:spec:code002"


class _CountingFile:
    def __init__(self, path):
        self.fh, self.bytes_read = open(path, "rb"), 0

    def read(self, n=-1):
        b = self.fh.read(n)
        self.bytes_read += len(b)
        return b


class _FakeResponse:
    def __init__(self, path):
        self.raw = _CountingFile(path)

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.raw.fh.close()


def _fake_archive(tmp_path):
    """DRIAMS-A-shaped tar.gz: binned_6000, then id/, then a large raw/ folder that should never be read."""
    import io
    import tarfile
    clean = "code,species,Ceftriaxone\nc1,Escherichia coli,R\nc2,Escherichia coli,S\nc3,Escherichia coli,S\n"
    strat = ("code,species,case_no,patient_no\n"
             "c1,Escherichia coli,11_2015_Escherichia coli,9_2015_Escherichia coli\n"
             "c2,Escherichia coli,12_2015_Escherichia coli,9_2015_Escherichia coli\n"
             "c3,Escherichia coli,13_2015_Escherichia coli,8_2015_Escherichia coli\n"
             "c3,Escherichia coli,14_2015_Escherichia coli,8_2015_Escherichia coli\n")    # conflicting case_no
    path = tmp_path / "DRIAMS_A.tar.gz"
    rng = np.random.default_rng(1)
    with tarfile.open(path, "w:gz") as tf:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        add("DRIAMS-A/binned_6000/2015/c1.txt", b"0 1.0\n")
        add("DRIAMS-A/id/2015/2015_clean.csv", clean.encode())
        add("DRIAMS-A/id/2015/2015_strat.csv", strat.encode())
        for k in range(4):
            add(f"DRIAMS-A/raw/2015/r{k}.txt", rng.bytes(2_000_000))
    return path


def test_step6_adds_case_numbers_from_strat_files(tmp_path):
    ns = _notebook_namespace(tmp_path)
    cells = [c for c in json.loads(NB.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    archive = _fake_archive(tmp_path)
    responses = []

    def fake_get(url, **kw):
        responses.append(_FakeResponse(archive))
        return responses[-1]

    ns["requests"] = types.SimpleNamespace(get=fake_get)
    ns["get_token"] = lambda: "token"
    ns["precheck"] = lambda site, token: None
    drive = ns["DRIVE_OUT"]
    meta = pd.DataFrame({"row": ["0", "1", "2"], "site": "A", "code": ["c3", "c1", "c2"],
                         "species": "Escherichia coli", "Ceftriaxone": ["S", "R", "S"], "year": "2015"})
    meta.to_csv(drive / "driams_A_meta.csv.gz", index=False, compression="gzip")
    (drive / "manifest.json").write_text(json.dumps({"sites": {
        "A": {"rows_kept": 3, "label_tables": ["DRIAMS-A/id/2015/2015_clean.csv"]},
        # DRIAMS-B was processed by a version that already listed every CSV: no download needed
        "B": {"rows_kept": 2, "csv_headers": {"DRIAMS-B/id/2018/2018_clean.csv": ["species", "code"]},
              "case_like_columns": []}}}))

    exec(_cell(cells, "# Step 6"), ns)
    assert len(responses) == 1                                             # B skipped, A downloaded
    assert responses[0].raw.bytes_read < archive.stat().st_size / 2        # stopped once past id/
    out = pd.read_csv(drive / "driams_A_meta.csv.gz", dtype=str)
    assert list(out["code"]) == ["c3", "c1", "c2"] and list(out["Ceftriaxone"]) == ["S", "R", "S"]
    assert out["case_no"].tolist()[1:] == ["11_2015_Escherichia coli", "12_2015_Escherichia coli"]
    assert pd.isna(out.loc[0, "case_no"]) and out.loc[0, "patient_no"] == "8_2015_Escherichia coli"
    entry = json.loads((drive / "manifest.json").read_text())["sites"]["A"]
    assert entry["id_columns"]["columns"] == ["case_no", "patient_no"]
    assert entry["id_columns"]["ambiguous_codes"] == 1 and entry["id_columns"]["rows_matched"] == 3

    exec(_cell(cells, "# Step 6"), ns)                                     # second run: skipped
    assert len(responses) == 1
