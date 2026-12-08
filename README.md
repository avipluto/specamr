# SpecAMR: code for the paper's real results

Code for *SpecAMR: Species-Conditioned Deep Learning with Risk-Controlled Abstention for Antimicrobial
Resistance Prediction from MALDI-TOF Mass Spectra*, run on the public DRIAMS dataset.

**Status: the experiments are running on Kaggle** (three seeds; ablations on S1 only, through
`tools/kaggle_minimal.py`). Every number in the paper must come from `results/tables/summary.md` and the `.tex`
tables that `scripts/make_tables.py` writes.

## Live demo

`demo/app.py` runs the trained SpecAMR ensemble on a laptop CPU and opens a page in the browser. You pick a
held-out test isolate, or upload a DRIAMS `binned_6000` spectrum and name its species. The page shows:

* the spectrum, and where the attention pooling looked;
* the calibrated probability of resistance for every antibiotic modelled for that species;
* the call at each operating point: report S, report R, or wait for AST. Pairs whose calibration split is too
  small for a susceptible call are marked as not certifiable;
* the lab result, so mistakes show as often as they occur. The isolates are drawn at random, never picked by hand.

1. After training, run this on Kaggle: `python scripts/export_demo.py --split S1`. It writes
   `specamr_results/demo/` (about 20 MB: the 3 seed models, Platt maps, thresholds and about 40 test isolates).
2. Download that folder, then run:

```
pip install -r requirements.txt
python demo/app.py --pack path/to/demo
```

It needs no GPU and no extra packages. `tests/test_demo.py` checks on toy data that the demo reproduces the
pipeline's saved probabilities and applies the saved thresholds. A pack built from a smoke-test run is flagged
on the page.

## How to get the results

| step | where | what |
|---|---|---|
| 1 | datadryad.org | Log in with ORCID. On **My account**, create an API account and copy the client ID and secret. |
| 2 | Colab (CPU) | Open `notebooks/01_download_driams_colab.ipynb`, add the keys under Secrets (key icon) as `DRYAD_CLIENT_ID` and `DRYAD_CLIENT_SECRET`, and run it. It streams DRIAMS-B (3.7 GB) and DRIAMS-A (86 GB) from Dryad and keeps only the binned spectra and label tables: about 2 GB in `MyDrive/specamr_data/`. If you processed the data before step 6 existed, run steps 0, 1, 2 and 6 to add the case and patient numbers. |
| 3 | GitHub | Nothing to do: notebook 02 clones this public repo, [avipluto/specamr](https://github.com/avipluto/specamr). |
| 4 | Kaggle (2 × T4) or Colab (T4) | **Kaggle (recommended):** see [Training on Kaggle](#training-on-kaggle). **Colab:** run `notebooks/02_run_experiments_colab.ipynb`; results go to `MyDrive/specamr_results/`. |
| 5 | paper | Copy numbers only from `specamr_results/tables/summary.md` and the `.tex` tables. |

Run `scripts/check_data.py` (step 1 of notebook 02) before any training. It shows what is really in the data.

## Training on Kaggle

Kaggle runs a saved notebook version in the background for up to 12 hours, with two T4 GPUs and about 30 free
GPU hours a week. `notebooks/02_run_experiments_kaggle.ipynb` runs two training jobs at once (one per GPU) and
stops starting new ones after 11 hours, so each run ends in time and its results are saved.

1. **Phone-verify your Kaggle account** (Settings → Phone verification). GPUs and internet need it.
2. **Copy the data to Kaggle:** on Colab, run step 0 and then step 7 of notebook 01. It uploads
   `MyDrive/specamr_data/` to a private Kaggle dataset `specamr-data`, using `KAGGLE_USERNAME` and `KAGGLE_KEY`
   from `kaggle.json` (Kaggle → Settings → API → Create New Token) as Colab Secrets. Or upload the files by hand
   at kaggle.com/datasets → New Dataset.
3. **Open the notebook on Kaggle:**
   [kaggle.com/kernels/welcome?src=…02_run_experiments_kaggle.ipynb](https://www.kaggle.com/kernels/welcome?src=https://github.com/avipluto/specamr/blob/main/notebooks/02_run_experiments_kaggle.ipynb)
   (or download the `.ipynb` from GitHub and use File → Import Notebook on Kaggle).
4. **Right-hand panel:** Add Input → Your Datasets → `specamr-data`; Accelerator → GPU T4 x2; Internet → On.
5. **Save Version → Save & Run All (Commit).** When it ends, check the last cell. If runs were left for lack of
   time, Add Input → Your Work → this notebook's output, and Save & Run All again: finished runs are skipped.
6. **Results:** the version's Output tab → `specamr_results/tables/summary.md`.

## What the code does

* `specamr/data.py`: loads the downloaded files, checks the Dryad SHA-256, detects antibiotic columns, encodes
  labels (I merged with R by default), drops mixed cultures (`MIX!`) and unlabelled spectra.
* `specamr/splits.py`: the S1, S2 and S3 splits with a leakage check. Spectra are grouped by patient number
  when the data has one, else by case number, else each spectrum is its own group (`SPECAMR_GROUP_BY` =
  `patient`, `case` or `spectrum`).
* `specamr/model.py`: the residual 1D CNN with FiLM, attention pooling and multi-label heads, plus the ablation
  variants.
* `specamr/train.py`: masked, class-weighted loss, augmentation, AdamW with cosine decay, early stopping on
  validation AUPRC.
* `specamr/baselines.py`: per-pair logistic regression, LightGBM and MLP.
* `specamr/calibration.py`, `specamr/risk.py`: Platt scaling, ECE, Learn-then-Test thresholds, VME/ME/coverage
  with Clopper–Pearson intervals.
* `specamr/metrics.py`: AUROC and AUPRC with bootstrap intervals that resample the same groups, and a paired
  bootstrap test.
* `scripts/`: `check_data` → `run_baselines` / `run_specamr` → `run_risk` → `make_tables`.

## The paper text must change to match this code

These are decisions the draft does not state, or states differently:

1. **External sites.** Only DRIAMS-B is used (C and D were skipped to save 55 GB). S3 tests one external site,
   so "4 of 9 site–pair combinations" becomes a count over 3 combinations.
   **Dataset size:** the download kept 111,257 labelled DRIAMS-A spectra (the draft says 145,341) and 2,386
   DRIAMS-B spectra. DRIAMS-B's label table has 5,897 rows, but the archive holds only 2,386 spectrum files and
   all of them were matched; the other 3,511 rows have no spectrum. Use the counts `check_data.py` prints
   after its filters (mixed cultures, unlabelled spectra), not these raw counts.
2. **Dual-branch baseline [5] is not implemented.** Either add it using the authors' code (`maldi-nn`) under
   the same splits, or remove it from Table III and the text. Do not copy numbers from their paper into Table III.
3. **Split fractions not given in the draft:** S2 uses 70/10/20 % (train/val/cal) of 2015–2017. DRIAMS-B is
   split 10 % fine-tune / 30 % site-local calibration / 60 % test.
4. **Input scaling:** every spectrum is divided by one number, the standard deviation of the training spectra.
5. **Baseline settings:**
   * Logistic regression: C chosen from {0.001, 0.01, 0.1, 1} on validation AUPRC, balanced class weights.
   * LightGBM: learning rate 0.03, 31 leaves, early stopping on validation.
   * MLP: 512-128 hidden units with early stopping.
   * Logistic regression is deterministic, so it runs once and has no SD.
6. **Fine-tuning (S3):** only the FiLM layers, the species embedding and the heads are updated, with learning
   rate 1e-4, up to 50 epochs and BatchNorm statistics frozen.
7. **Intervals:** bootstrap intervals and the paired test use the mean of the seeds' uncalibrated probabilities.
   The operating points use the mean of the Platt-calibrated probabilities.
8. **Hardware and time:** report the GPU you actually used (a T4 on Kaggle or Colab; every result file records it) and the epoch times printed in the logs,
   not an A100.
9. **Grouped splits:** `check_data.py` prints which column groups DRIAMS-A. With `patient_no` (from the
   DRIAMS `id/{year}_strat.csv` files, added by step 6 of notebook 01) the splits are patient-grouped, which is
   stricter than the draft's "case-grouped"; say so in Section V-B. With only `case_no`, write case-grouped.
   With neither, remove the claim. The DRIAMS authors write these numbers as `<number>_<year>_<species>`;
   the code keeps only the number, so one patient stays in one group across years and species. About a quarter
   of DRIAMS-A rows have no patient number. Such a row joins its patient through its case number when that case
   belongs to exactly one patient; otherwise it is grouped by its case number, and with neither number it is its
   own group. Report the "kept … spectra: placed by patient / case / spectrum" line from `check_data.py`.
10. **Acknowledgment:** "the authors verified all content" must be true before submission.

## Running locally (optional)

Training on a CPU is far too slow. For your RTX 2050, install a CUDA build of PyTorch from pytorch.org, then:

```
pip install -r requirements.txt
python -m pytest tests -q
```

The tests use small **fake** data generated in `tests/conftest.py`. They check that the code runs and that the
maths is right (for example, the minimum calibration sizes 199/48/99 from Table II, and that the Learn-then-Test
bound holds in simulation). Nothing they compute is a result.
