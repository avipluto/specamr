"""Builds notebooks/02_run_experiments_colab.ipynb."""
import sys
import nbformat as nbf

out_path = sys.argv[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r'''
# 02 · Run the SpecAMR experiments on Colab (GPU)

Runs the real experiments on the DRIAMS files made by notebook 01 and writes every result to
**Google Drive → `specamr_results/`**, so nothing is lost when Colab disconnects.

## Before you run

1. Notebook 01 has finished: `MyDrive/specamr_data/` holds `driams_A_*`, `driams_B_*` and `manifest.json`.
2. Nothing to do for the code: the next cell clones the public repo
   [github.com/avipluto/specamr](https://github.com/avipluto/specamr). If GitHub can't be reached, it copies
   `MyDrive/specamr` from Google Drive instead.
3. **Runtime → Change runtime type → T4 GPU.**

Every training command takes `--skip-existing`, so after a disconnect just run the same cell again and it
continues with the seeds that are not done yet. Each step prints how long an epoch takes: use that to plan
your free GPU hours.
''')

code(r'''
import os, shutil, subprocess
from google.colab import drive
drive.mount("/content/drive")

REPO_URL = "https://github.com/avipluto/specamr.git"
CODE_ON_DRIVE = "/content/drive/MyDrive/specamr"   # fallback only
DATA_ON_DRIVE = "/content/drive/MyDrive/specamr_data"
RESULTS_ON_DRIVE = "/content/drive/MyDrive/specamr_results"

os.chdir("/content")                               # step out of the old copy before replacing it (re-runs)
if os.path.exists("/content/specamr"):
    shutil.rmtree("/content/specamr")
res = subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "/content/specamr"], capture_output=True, text=True)
if res.returncode == 0:
    print("Code cloned from GitHub:", subprocess.run(["git", "-C", "/content/specamr", "log", "-1", "--oneline"],
                                                     capture_output=True, text=True).stdout.strip())
else:
    print("git clone failed, copying the code from Google Drive instead:\n", res.stderr[-500:])
    shutil.copytree(CODE_ON_DRIVE, "/content/specamr", ignore=shutil.ignore_patterns("data", "results", "__pycache__"))

# Local copy of the data: reading from the Drive mount during training is slow.
os.makedirs("/content/data", exist_ok=True)
for f in os.listdir(DATA_ON_DRIVE):
    shutil.copy2(os.path.join(DATA_ON_DRIVE, f), "/content/data/")
os.makedirs(RESULTS_ON_DRIVE, exist_ok=True)
os.environ["SPECAMR_DATA"] = "/content/data"
os.environ["SPECAMR_RESULTS"] = RESULTS_ON_DRIVE
os.chdir("/content/specamr")
print(sorted(os.listdir("/content/data")))
''')

code(r'''
!pip -q install lightgbm
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python -m pytest tests -q -p no:cacheprovider --deselect tests/test_pipeline.py::test_full_pipeline
''')

md(r'''
## Step 1 · Look at the real data first

Read this output before training anything. It replaces the paper's "38 pairs, 19 species, 24 antibiotics",
says which column groups the splits (patient or case number; if it says none for DRIAMS-A, run step 6 of
notebook 01 first), and shows the R/S counts of the three primary pairs in each split.
''')

code(r'''
!python scripts/check_data.py
''')

md(r'''
## Step 2 · S1 (internal split): baselines, SpecAMR, operating points

The sanity check: LightGBM should land near Weis et al.'s published 0.80 / 0.74 / 0.74. If it is far off,
something in the data handling is wrong. Fix that before trusting anything else.
''')

code(r'''
!python scripts/run_baselines.py --split S1 --skip-existing
!python scripts/run_specamr.py --split S1 --variant perpair_cnn --skip-existing
!python scripts/run_specamr.py --split S1 --variant full --skip-existing
!python scripts/run_risk.py --split S1
!python scripts/make_tables.py
''')

md(r'''
## Step 3 · Shift: S2 (temporal) and S3 (external site DRIAMS-B)
''')

code(r'''
for split in ["S2", "S3"]:
    !python scripts/run_baselines.py --split {split} --skip-existing
    !python scripts/run_specamr.py --split {split} --variant perpair_cnn --skip-existing
    !python scripts/run_specamr.py --split {split} --variant full --skip-existing
!python scripts/run_specamr.py --split S3 --variant finetune --skip-existing
!python scripts/run_risk.py --split S2
!python scripts/run_risk.py --split S3
!python scripts/make_tables.py
''')

md(r'''
## Step 4 · Ablations (i)-(v), on S1 and S3

The most expensive step. If GPU time runs short, use fewer seeds (e.g. `--seeds 0 1 2`) and say so in the paper.
''')

code(r'''
for split in ["S1", "S3"]:
    for variant in ["nospecies", "onehot", "perspecies", "pairheads", "noaug"]:
        !python scripts/run_specamr.py --split {split} --variant {variant} --skip-existing
!python scripts/make_tables.py
''')

md(r'''
## Step 5 · Sensitivity analysis: drop "I" labels instead of merging them with "R"

Section V-A promises this. Results are saved under separate names ending in `_noI`.
''')

code(r'''
!python scripts/run_baselines.py --split S1 --models lgbm --no-merge-intermediate --skip-existing
!python scripts/run_specamr.py --split S1 --variant full --no-merge-intermediate --skip-existing
''')

md(r'''
## Where the numbers are

`MyDrive/specamr_results/tables/`: `table3.tex`, `table4.tex`, `table_ablation.tex` and **`summary.md`**,
which lists every number for the paper's text and everything that has not been run yet.
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, out_path)
print("wrote", out_path)
