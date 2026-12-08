"""Checks notebooks/02_run_experiments_kaggle.ipynb without Kaggle: the commands it would run, and its scheduler."""
import json
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "02_run_experiments_kaggle.ipynb"


def _code_cells():
    return ["".join(c["source"]) for c in json.loads(NB.read_text(encoding="utf-8"))["cells"]
            if c["cell_type"] == "code"]


def _helpers(tmp_path, monkeypatch, sleep=None):
    """Run the setup-free helper cell with a fake two-GPU torch."""
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 2, get_device_name=lambda i: f"fake T4 #{i}"))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    fake_time = types.SimpleNamespace(time=time.time, sleep=sleep or (lambda s: time.sleep(0.05)))
    ns = {"os": os, "json": json, "subprocess": subprocess, "Path": Path, "time": fake_time,
          "RESULTS": tmp_path / "results", "T_START": time.time(), "PY": "python", "SEEDS": [0, 1, 2, 3, 4],
          "BUDGET_HOURS": 11.0}
    ns["RESULTS"].mkdir()
    helper = next(c for c in _code_cells() if c.startswith("# Helpers"))
    exec(helper, ns)
    return ns


def test_commands_use_real_flags_and_run_lr_once(tmp_path, monkeypatch):
    ns = _helpers(tmp_path, monkeypatch)
    batches, shell = [], []
    ns["run_jobs"] = lambda jobs: batches.append(list(jobs))
    ns["sh"] = lambda cmd, must_pass=False: shell.append(cmd) or 0
    steps = [c for c in _code_cells() if c.startswith(("sh(f\"{PY} scripts/check_data", "run_jobs("))]
    assert len(steps) == 5
    for cell in steps:
        exec(cell, ns)

    jobs = [cmd for b in batches for _, cmd in b]
    sources = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "scripts").glob("*.py")}
    for cmd in jobs + shell:
        script = re.search(r"scripts/(\w+\.py)", cmd)
        if not script:
            continue
        for flag in re.findall(r"(--[a-z][a-z-]*)", cmd):
            assert f'"{flag}"' in sources[script.group(1)] + sources["_common.py"], (flag, cmd)

    base = [c for c in jobs if "run_baselines.py" in c and "--no-merge" not in c]
    assert len(base) == 15                                            # S1, S2, S3 x 5 seeds
    assert all(("--models" in c) == ("--seeds 0 " not in c) for c in base)   # LR (default models) only seed 0
    finetune = [i for i, b in enumerate(batches) if any("finetune" in c for _, c in b)]
    s3_full = [i for i, b in enumerate(batches) if any("--split S3 --variant full" in c for _, c in b)]
    assert len(finetune) == 1 and len(batches[finetune[0]]) == 5
    assert finetune[0] > max(s3_full)                                 # fine-tuning needs the S3 models first
    # (perpair_cnn + full) x 3 splits, finetune, 5 ablations x 2 splits, noI: 5 seeds each
    assert sum("--variant" in c for c in jobs) == 5 * (2 * 3 + 1 + 5 * 2 + 1)
    assert any("make_tables.py" in c for c in shell)


def test_minimal_plan(tmp_path, monkeypatch):
    """tools/kaggle_minimal.py: 3 seeds, ablations on S1 only, real flags, fine-tuning after the S3 models."""
    ns = _helpers(tmp_path, monkeypatch)
    batches, shell = [], []
    ns["run_jobs"] = lambda jobs: batches.append(list(jobs))
    ns["sh"] = lambda cmd, must_pass=False: shell.append(cmd) or 0
    exec((ROOT / "tools" / "kaggle_minimal.py").read_text(encoding="utf-8"), ns)

    jobs = [cmd for b in batches for _, cmd in b]
    sources = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "scripts").glob("*.py")}
    for cmd in jobs + shell:
        script = re.search(r"scripts/(\w+\.py)", cmd)
        for flag in re.findall(r"(--[a-z][a-z-]*)", cmd) if script else []:
            assert f'"{flag}"' in sources[script.group(1)] + sources["_common.py"], (flag, cmd)
    assert ns["SEEDS"] == [0, 1, 2] and not any(f"--seeds {s}" in c for c in jobs for s in (3, 4))
    base = [c for c in jobs if "run_baselines.py" in c and "--no-merge" not in c]
    assert len(base) == 9 and all(("--models" in c) == ("--seeds 0 " not in c) for c in base)
    assert not any("--split S3 --variant" in c and v in c for c in jobs
                   for v in ("nospecies", "onehot", "perspecies", "pairheads", "noaug"))
    # (perpair_cnn + full) x 3 splits, finetune, 5 ablations on S1, noI: 3 seeds each
    assert sum("--variant" in c for c in jobs) == 3 * (2 * 3 + 1 + 5 + 1)
    finetune = next(i for i, b in enumerate(batches) if any("finetune" in c for _, c in b))
    assert finetune > max(i for i, b in enumerate(batches) if any("--split S3 --variant full" in c for _, c in b))
    assert sum("make_tables.py" in c for c in shell) == 3


def test_scheduler_uses_both_gpus_and_respects_budget(tmp_path, monkeypatch):
    ns = _helpers(tmp_path, monkeypatch)
    show_gpu = f'"{sys.executable}" -c "import os; print(\'gpu\', os.environ[\'CUDA_VISIBLE_DEVICES\'])"'
    fail = f'"{sys.executable}" -c "import sys; sys.exit(3)"'
    ns["run_jobs"]([("quick", show_gpu), ("quick", show_gpu), ("bad", fail)])
    logs = sorted((ns["RESULTS"] / "logs").glob("quick_*.log"))
    assert {p.read_text().strip() for p in logs} == {"gpu 0", "gpu 1"}
    assert ns["FAILED"] == [fail]
    assert "quick" in ns["TIMES"] and json.loads((ns["RESULTS"] / "kaggle_job_times.json").read_text())

    ns["TIMES"]["slow"] = 12 * 3600.0                                 # would end after the 11 h budget
    ns["run_jobs"]([("slow", show_gpu)])
    assert ns["NOT_STARTED"] == [show_gpu]
    assert ns["estimate"]("never seen") == 12 * 3600.0                # unknown kinds: longest seen so far
