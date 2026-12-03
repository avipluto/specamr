"""Runs every script end to end on toy data (tiny epochs) to check the code paths fit together."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args, data_dir, results_dir):
    cmd = [sys.executable, str(ROOT / "scripts" / script), "--data-dir", str(data_dir),
           "--results-dir", str(results_dir), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, f"{script} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}"
    return res.stdout


def test_full_pipeline(toy_data_dir, tmp_path):
    kw = dict(data_dir=toy_data_dir, results_dir=tmp_path)
    out = run("check_data.py", **kw)
    assert "Download verified against Dryad" in out

    models = ["lr", "mlp"] + (["lgbm"] if importlib.util.find_spec("lightgbm") else [])
    for split in ("S1", "S2", "S3"):
        run("run_baselines.py", "--split", split, "--models", *models, "--seeds", "0", **kw)
        run("run_specamr.py", "--split", split, "--variant", "full", "--seeds", "0", "1", "--epochs", "1",
            "--max-train", "400", **kw)
    run("run_specamr.py", "--split", "S1", "--variant", "perpair_cnn", "--seeds", "0", "--epochs", "1",
        "--max-train", "200", **kw)
    run("run_specamr.py", "--split", "S1", "--variant", "nospecies", "--seeds", "0", "--epochs", "1",
        "--max-train", "200", **kw)
    run("run_specamr.py", "--split", "S3", "--variant", "finetune", "--seeds", "0", "--finetune-epochs", "1", **kw)

    for split in ("S1", "S2", "S3"):
        run("run_risk.py", "--split", split, **kw)
    r = pd.read_csv(tmp_path / "risk" / "S3_specamr_full.csv")
    assert set(r.calibration) == {"transferred", "site_recalibrated"}
    assert (r.t_S <= r.t_R).all()

    out = run("make_tables.py", **kw)
    t3 = (tmp_path / "tables" / "table3.tex").read_text()
    assert "SpecAMR" in t3 and "verified against Dryad SHA-256: yes" in t3
    summary = (tmp_path / "tables" / "summary.md").read_text()
    assert "smoke test" in summary                      # --max-train runs are flagged, never silently used
    preds = pd.read_csv(tmp_path / "preds" / "S1" / "specamr_full" / "seed0.csv.gz")
    assert {"val", "cal", "test"} <= set(preds.part)
