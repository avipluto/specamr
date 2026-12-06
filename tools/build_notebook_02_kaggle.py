"""Builds notebooks/02_run_experiments_kaggle.ipynb: the same experiments as notebook 02, run on Kaggle.

Kaggle runs a saved version in the background for up to 12 hours and gives two T4 GPUs, so this notebook runs
two training jobs at a time (one per GPU) and stops starting new ones before the time limit.
"""
import sys
import nbformat as nbf

out_path = sys.argv[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r'''
# 02 · Run the SpecAMR experiments on Kaggle (2 × T4 GPU)

The same experiments as `02_run_experiments_colab.ipynb`. Kaggle runs a saved version **in the background for
up to 12 hours** (you can close the browser) and gives about 30 free GPU hours a week. This notebook uses
**both T4 GPUs at once** (two training runs side by side) and stops starting new runs after `BUDGET_HOURS`, so
every run ends in time and its results are saved.

## One-time setup

1. **Phone-verified Kaggle account** (kaggle.com → Settings → Phone verification). Kaggle needs it for GPUs and
   for internet access, and this notebook needs both.
2. **The data as a private Kaggle dataset** called `specamr-data`: run **step 7 of notebook 01** on Colab (it
   copies the files straight from Google Drive), or upload the files in `MyDrive/specamr_data/` yourself at
   kaggle.com/datasets → New Dataset.
3. In this notebook's right-hand panel:
   * **Add Input** → Your Datasets → `specamr-data`
   * **Session options → Accelerator → GPU T4 x2** (not P100: recent PyTorch builds no longer run on it)
   * **Session options → Internet → On** (to fetch the code from GitHub)

## Running

* **Save Version → Save & Run All (Commit) → Save.** Follow it under *View Active Events* or the version's log.
* **To continue after a run ends:** open the notebook, **Add Input → Your Work → this notebook's output**, then
  Save & Run All again. The first cell copies the earlier results, and runs that are already done are skipped.
  Repeat until the last cell prints `nothing left to run`.
* **Results:** the version's **Output** tab → `specamr_results/tables/summary.md` (and the `.tex` tables).
''')

code(r'''
# Setup: find the data and any earlier results, fetch the code
import os, sys, glob, json, time, shutil, subprocess
from pathlib import Path

BUDGET_HOURS = 11.0          # no new run starts if it would end after this (Kaggle stops a version at 12 h)
REPO_URL = "https://github.com/avipluto/specamr.git"
CODE = Path("/tmp/specamr")                        # outside /kaggle/working, so it is not saved as output
RESULTS = Path("/kaggle/working/specamr_results")  # saved as the version's output
T_START = time.time()
PY = sys.executable

data_dirs = [Path(m).parent for m in sorted(glob.glob("/kaggle/input/**/manifest.json", recursive=True))
             if (Path(m).parent / "driams_A_spectra.npy").exists()]
if not data_dirs:
    raise RuntimeError("DRIAMS files not found. Right-hand panel: Add Input -> Your Datasets -> specamr-data.")
DATA = data_dirs[0]
print("data:", DATA, sorted(os.listdir(DATA)))

RESULTS.mkdir(parents=True, exist_ok=True)
for prev in sorted({Path(p).parent for p in glob.glob("/kaggle/input/**/data_summary.json", recursive=True)}):
    shutil.copytree(prev, RESULTS, dirs_exist_ok=True)
    print("continuing from earlier results in", prev)

os.chdir("/kaggle/working")                        # step out of the old copy before replacing it (re-runs)
if CODE.exists():
    shutil.rmtree(CODE)
r = subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(CODE)], capture_output=True, text=True)
if r.returncode:
    offline = any(s in r.stderr for s in ("resolve host", "unable to access", "Could not connect"))
    raise RuntimeError("git clone failed. " + ("Right-hand panel: Session options -> Internet -> On "
                       "(needs a phone-verified account).\n" if offline else "") + r.stderr[-500:])
print("code:", subprocess.run(["git", "-C", str(CODE), "log", "-1", "--oneline"],
                              capture_output=True, text=True).stdout.strip())
os.environ["SPECAMR_DATA"], os.environ["SPECAMR_RESULTS"] = str(DATA), str(RESULTS)
os.chdir(CODE)
sys.path.insert(0, str(CODE))
from specamr import config
SEEDS = list(config.SEEDS)
''')

code(r'''
# Helpers: run commands, and run training jobs two at a time (one per GPU) within the time budget
import torch
if not torch.cuda.is_available():
    raise RuntimeError("No GPU. Right-hand panel: Session options -> Accelerator -> GPU T4 x2.")
N_GPUS = torch.cuda.device_count()
TIMES_FILE = RESULTS / "kaggle_job_times.json"     # longest time seen per kind of job, kept across runs
TIMES = json.loads(TIMES_FILE.read_text()) if TIMES_FILE.exists() else {}
FAILED, NOT_STARTED = [], []
LOGS = RESULTS / "logs"
LOGS.mkdir(exist_ok=True)


def hours_used():
    return (time.time() - T_START) / 3600


def sh(cmd, must_pass=False):
    """Run one command in the foreground and show its output."""
    print(f"\n$ {cmd}   [{hours_used():.2f} h used]", flush=True)
    p = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout[-20000:], flush=True)
    if p.returncode and must_pass:
        raise RuntimeError(f"Stopped: this must work before anything else runs (exit {p.returncode}).")
    return p.returncode


def estimate(kind):
    """Seconds a job of this kind may take: the longest seen so far, else the longest job of any kind
    (at least an hour)."""
    return TIMES.get(kind) or max(list(TIMES.values()) + [3600.0])


def run_jobs(jobs):
    """jobs: list of (kind, command). Up to N_GPUS run at once, each on its own GPU; output goes to a log file.
    A job is started only if it should finish within BUDGET_HOURS. Returns when all started jobs are done."""
    queue, running, free = list(jobs), {}, list(range(N_GPUS))
    while queue or running:
        while queue and free:
            kind, cmd = queue.pop(0)
            if hours_used() + estimate(kind) / 3600 > BUDGET_HOURS:
                NOT_STARTED.append(cmd)
                print(f"-- not started, would pass the {BUDGET_HOURS} h budget: {cmd}", flush=True)
                continue
            gpu = free.pop(0)
            log = LOGS / (kind.replace(" ", "_") + f"_{len(list(LOGS.iterdir()))}.log")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            fh = open(log, "w")
            proc = subprocess.Popen(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT, env=env)
            running[proc] = (kind, cmd, gpu, time.time(), log, fh)
            print(f"[{hours_used():5.2f} h] GPU {gpu} start: {cmd}", flush=True)
        time.sleep(10)
        for proc in [p for p in running if p.poll() is not None]:
            kind, cmd, gpu, t0, log, fh = running.pop(proc)
            fh.close()
            free.append(gpu)
            dt = time.time() - t0
            tail = log.read_text(errors="replace").splitlines()
            if proc.returncode:
                FAILED.append(cmd)
                print(f"[{hours_used():5.2f} h] GPU {gpu} FAILED after {dt / 60:.0f} min: {cmd}\n  "
                      + "\n  ".join(tail[-25:]), flush=True)
            else:
                print(f"[{hours_used():5.2f} h] GPU {gpu} done in {dt / 60:.0f} min: {cmd}\n  "
                      + "\n  ".join(tail[-3:]), flush=True)
                if dt > TIMES.get(kind, 0):
                    TIMES[kind] = dt
                    TIMES_FILE.write_text(json.dumps(TIMES, indent=1))


def baselines(split, extra=""):
    """Logistic regression is deterministic: it runs once (seed 0); LightGBM and the MLP run for every seed."""
    return [(f"baselines {split}", f"{PY} scripts/run_baselines.py --split {split} --seeds {s} "
             + ("" if s == SEEDS[0] else "--models lgbm mlp ") + f"--skip-existing {extra}".rstrip())
            for s in SEEDS]


def specamr(split, variant, extra=""):
    return [(f"{variant} {split}", f"{PY} scripts/run_specamr.py --split {split} --variant {variant} --seeds {s} "
             f"--skip-existing {extra}".rstrip()) for s in SEEDS]


print(f"{N_GPUS} GPU(s):", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print("job times from earlier runs (min):", {k: round(v / 60) for k, v in TIMES.items()})
''')

code(r'''
# Check the code on this machine (fast tests; the slow end-to-end test is skipped)
sh(f"{PY} -m pip -q install lightgbm")
sh(f"{PY} -m pytest tests -q -p no:cacheprovider --deselect tests/test_pipeline.py::test_full_pipeline",
   must_pass=True)
''')

md(r'''
## Step 1 · Look at the real data first

Read this output before trusting anything else. It replaces the paper's "38 pairs, 19 species, 24
antibiotics", says which column groups the splits (patient or case number; if it says none for DRIAMS-A, run
step 6 of notebook 01 first), and shows the R/S counts of the three primary pairs in each split.
''')

code(r'''
sh(f"{PY} scripts/check_data.py", must_pass=True)
''')

md(r'''
## Step 2 · S1 (internal split): baselines, SpecAMR, operating points

The sanity check: LightGBM should land near Weis et al.'s published 0.80 / 0.74 / 0.74. If it is far off,
something in the data handling is wrong. Fix that before trusting anything else.
''')

code(r'''
run_jobs(baselines("S1") + specamr("S1", "perpair_cnn") + specamr("S1", "full"))
sh(f"{PY} scripts/run_risk.py --split S1")
sh(f"{PY} scripts/make_tables.py")
''')

md(r'''
## Step 3 · Shift: S2 (temporal) and S3 (external site DRIAMS-B)

Fine-tuning on DRIAMS-B starts from the saved S3 models, so it runs after them.
''')

code(r'''
run_jobs(baselines("S2") + specamr("S2", "perpair_cnn") + specamr("S2", "full")
         + baselines("S3") + specamr("S3", "perpair_cnn") + specamr("S3", "full"))
run_jobs(specamr("S3", "finetune"))
for split in ["S2", "S3"]:
    sh(f"{PY} scripts/run_risk.py --split {split}")
sh(f"{PY} scripts/make_tables.py")
''')

md(r'''
## Step 4 · Ablations (i)-(v), on S1 and S3

The most expensive step. If GPU time runs short, set `SEEDS = [0, 1, 2]` at the top of this cell and say so
in the paper.
''')

code(r'''
run_jobs([job for split in ["S1", "S3"]
          for variant in ["nospecies", "onehot", "perspecies", "pairheads", "noaug"]
          for job in specamr(split, variant)])
sh(f"{PY} scripts/make_tables.py")
''')

md(r'''
## Step 5 · Sensitivity analysis: drop "I" labels instead of merging them with "R"

Section V-A promises this. Results are saved under separate names ending in `_noI`.
''')

code(r'''
run_jobs([("lgbm S1 noI", f"{PY} scripts/run_baselines.py --split S1 --models lgbm --seeds {s} "
                          "--no-merge-intermediate --skip-existing") for s in SEEDS]
         + specamr("S1", "full", "--no-merge-intermediate"))
sh(f"{PY} scripts/make_tables.py")
''')

md(r'''
## Where things stand
''')

code(r'''
print(f"used {hours_used():.1f} h of the {BUDGET_HOURS} h budget")
if FAILED:
    print("FAILED (logs in specamr_results/logs):", *FAILED, sep="\n  ")
if NOT_STARTED:
    print(f"{len(NOT_STARTED)} runs not started (time budget). Continue: Add Input -> Your Work -> this "
          "notebook's output, then Save & Run All again.")
elif not FAILED:
    print("nothing left to run")
summary = RESULTS / "tables" / "summary.md"
if summary.exists():
    print("\n" + summary.read_text()[:6000])
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"},
                  "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
nbf.write(nb, out_path)
print("wrote", out_path)
