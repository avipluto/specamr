# Minimal run for the paper: 3 seeds instead of 5, ablations on S1 only (S3's DRIAMS-B test set is too small
# to tell ablation variants apart). Same scripts and flags as notebooks/02_run_experiments_kaggle.ipynb.
#
# Run it inside that notebook after its setup and helper cells, in one new cell:
#   subprocess.run(["git", "-C", str(CODE), "pull", "-q"]); exec(open(CODE / "tools" / "kaggle_minimal.py").read())
# Finished jobs are skipped (--skip-existing), so it can be started again after an interruption.
# The paper must then say: 3 seeds, ablations on S1 only.

SEEDS = [0, 1, 2]
print(f"minimal plan: seeds {SEEDS}, ablations on S1 only   [{hours_used():.2f} h used]", flush=True)

# main results: S1, then S2 (temporal) and S3 (DRIAMS-B), fine-tuning after the S3 models exist
run_jobs(baselines("S1") + specamr("S1", "perpair_cnn") + specamr("S1", "full"))
sh(f"{PY} scripts/run_risk.py --split S1")
sh(f"{PY} scripts/make_tables.py")
run_jobs(baselines("S2") + specamr("S2", "perpair_cnn") + specamr("S2", "full")
         + baselines("S3") + specamr("S3", "perpair_cnn") + specamr("S3", "full"))
run_jobs(specamr("S3", "finetune"))
for split in ["S2", "S3"]:
    sh(f"{PY} scripts/run_risk.py --split {split}")
sh(f"{PY} scripts/make_tables.py")

# ablations (i)-(v) on S1, then the "drop I labels" sensitivity check
run_jobs([job for variant in ["nospecies", "onehot", "perspecies", "pairheads", "noaug"]
          for job in specamr("S1", variant)])
run_jobs([("lgbm S1 noI", f"{PY} scripts/run_baselines.py --split S1 --models lgbm --seeds {s} "
                          "--no-merge-intermediate --skip-existing") for s in SEEDS]
         + specamr("S1", "full", "--no-merge-intermediate"))
sh(f"{PY} scripts/make_tables.py")

print(f"\nused {hours_used():.1f} h of the {BUDGET_HOURS} h budget")
if FAILED:
    print("FAILED (logs in specamr_results/logs):", *FAILED, sep="\n  ")
if NOT_STARTED:
    print(f"{len(NOT_STARTED)} runs not started (time budget):", *NOT_STARTED, sep="\n  ")
elif not FAILED:
    print("minimal plan finished: nothing left to run")
_summary = RESULTS / "tables" / "summary.md"
if _summary.exists():
    print("\n" + _summary.read_text()[:6000])
