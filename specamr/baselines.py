"""Per-pair classical baselines on the same 6,000 bins (Section V-C): logistic regression, LightGBM, MLP.

Hyperparameters are chosen on the validation part only. Every choice here must be stated in the paper.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import DriamsData, pair_rows
from .metrics import auprc
from .splits import Split

LR_C_GRID = (0.001, 0.01, 0.1, 1.0)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def _fit_lr(Xtr, ytr, Xva, yva, seed):
    best, best_model = -np.inf, None
    for C in LR_C_GRID:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
        m.fit(Xtr, ytr)
        score = auprc(yva, m.predict_proba(Xva)[:, 1])
        if score > best:
            best, best_model = score, m
    return best_model, {"C": best_model[-1].C}


def _fit_lgbm(Xtr, ytr, Xva, yva, seed):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight="balanced",
                           random_state=seed, n_jobs=-1, verbose=-1)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m, {"best_iteration": int(m.best_iteration_ or m.n_estimators)}


def _fit_mlp(Xtr, ytr, Xva, yva, seed):
    m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(512, 128), alpha=1e-3, batch_size=256,
                                                      learning_rate_init=1e-3, max_iter=200, early_stopping=True,
                                                      validation_fraction=0.1, n_iter_no_change=10,
                                                      random_state=seed))
    m.fit(Xtr, ytr)
    return m, {"n_iter": int(m[-1].n_iter_)}


FITTERS = {"lr": _fit_lr, "lgbm": _fit_lgbm, "mlp": _fit_mlp}


def run_pair_baseline(name: str, ds: DriamsData, split: Split, pairs: pd.DataFrame, seed: int, x_scale: float,
                      verbose: bool = True) -> tuple[pd.DataFrame, list[dict]]:
    """Train one model per pair on the training part; predict every part. Returns long-format predictions."""
    fitter = FITTERS[name]
    parts = split.parts()
    frames, notes = [], []
    for species, drug in pairs[["species", "drug"]].itertuples(index=False):
        j = ds.drug_index(drug)
        tr, va = pair_rows(ds, split.train, species, drug), pair_rows(ds, split.val, species, drug)
        ytr, yva = ds.Y[tr, j].astype(int), ds.Y[va, j].astype(int)
        if len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2:
            notes.append({"species": species, "drug": drug, "skipped": "one class only in train or val"})
            continue
        model, info = fitter(ds.take(tr) / x_scale, ytr, ds.take(va) / x_scale, yva, seed)
        notes.append({"species": species, "drug": drug, "n_train": int(len(tr)), **info})
        if verbose:
            print(f"    {name}: {species} - {drug}: n_train={len(tr)} {info}", flush=True)
        for part, rows in parts.items():
            if part == "train":
                continue
            r = pair_rows(ds, rows, species, drug)
            if r.size == 0:
                continue
            prob = model.predict_proba(ds.take(r) / x_scale)[:, 1]
            frames.append(pd.DataFrame({"part": part, "row": r, "case_id": ds.meta["case_id"].to_numpy()[r],
                                        "species": species, "drug": drug, "y": ds.Y[r, j].astype(int),
                                        "logit": _logit(prob)}))
    preds = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["part", "row", "case_id", "species", "drug", "y", "logit"])
    return preds, notes
