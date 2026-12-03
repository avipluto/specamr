"""Build the paper's tables and a numbers sheet from saved results only.

Writes results/tables/table3.tex, table4.tex, table_ablation.tex and summary.md. Anything that has not been
run shows as a dash and is listed under "Missing" in summary.md. Nothing is estimated or filled in.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from _common import apply_dirs, base_parser
from specamr import config
from specamr.calibration import sigmoid
from specamr.io import available_seeds, load_preds, load_sidecars
from specamr.metrics import auprc, auroc, bootstrap_ci, paired_bootstrap_test

TABLE3_MODELS = [("baseline_lr", "Logistic regression"), ("baseline_lgbm", "LightGBM"), ("baseline_mlp", "MLP"),
                 ("cnn_perpair", "Per-pair CNN"), ("specamr_full", "SpecAMR")]
ABLATIONS = [("specamr_full", "Full model"), ("specamr_nospecies", "(i) no species input"),
             ("specamr_onehot", "(ii) one-hot species vector"), ("specamr_perspecies", "(iii) per-species networks"),
             ("specamr_pairheads", "(iv) per-pair heads"), ("specamr_noaug", "(v) no augmentation")]
DASH = "--"


class Book:
    def __init__(self):
        self.missing, self.lines = [], []

    def need(self, what):
        self.missing.append(what)


def match_primary(preds: pd.DataFrame) -> list[tuple[str, str]]:
    present = {(s.lower(), d.lower()): (s, d) for s, d in preds[["species", "drug"]].drop_duplicates().values}
    return [present[(s.lower(), d.lower())] for s, d in config.PRIMARY_PAIRS if (s.lower(), d.lower()) in present]


def test_preds(split, model, book):
    try:
        df = load_preds(split, model)
    except FileNotFoundError:
        book.need(f"{split}: {model}")
        return None
    return df[df.part == "test"]


def seed_auroc(df: pd.DataFrame) -> pd.DataFrame:
    """AUROC per seed (rows) and primary pair (columns)."""
    pairs = match_primary(df)
    out = {}
    for seed, g in df.groupby("seed"):
        out[seed] = {f"{s}|{d}": auroc(h["y"], h["logit"]) for (s, d), h in g.groupby(["species", "drug"])
                     if (s, d) in pairs}
    return pd.DataFrame(out).T


def fmt(values) -> str:
    v = np.asarray([x for x in np.atleast_1d(values) if not np.isnan(x)], dtype=float)
    if v.size == 0:
        return DASH
    return f"{v.mean():.2f} ({v.std(ddof=1):.3f})" if v.size > 1 else f"{v.mean():.2f} (--)"


def ensemble_prob(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(prob=sigmoid(df["logit"]))
    return d.groupby(["row", "case_id", "species", "drug", "y"], as_index=False)["prob"].mean()


def table3(book: Book, summary: dict) -> str:
    cols = [s for s, _ in config.PRIMARY_PAIRS]
    rows, seed_counts, s1_mean = [], {}, {}
    for model, label in TABLE3_MODELS:
        cells = []
        s1 = test_preds("S1", model, book)
        if s1 is not None:
            a = seed_auroc(s1)
            seed_counts[model] = len(a)
            s1_mean[model] = float(a.mean(axis=1).mean())
            for sp in cols:
                c = [k for k in a.columns if k.split("|")[0].lower() == sp.lower()]
                cells.append(fmt(a[c[0]].to_numpy()) if c else DASH)
        else:
            cells += [DASH] * 3
        for split in ("S2", "S3"):
            d = test_preds(split, model, book)
            cells.append(fmt(seed_auroc(d).mean(axis=1).to_numpy()) if d is not None else DASH)
        bold = model == "specamr_full"
        rows.append(("\\textbf{" + label + "}" if bold else label) + " & " + " & ".join(cells) + " \\\\")
    summary["table3_seeds_per_model"] = seed_counts
    summary["s1_mean_auroc_primary"] = s1_mean

    # SpecAMR on S1: bootstrap CIs, AUPRC, prevalence, paired test against the strongest baseline
    s1 = test_preds("S1", "specamr_full", book)
    if s1 is not None:
        ens = ensemble_prob(s1)
        base = {m: v for m, v in s1_mean.items() if m != "specamr_full"}
        strongest = max(base, key=base.get) if base else None
        strong = ensemble_prob(test_preds("S1", strongest, book)) if strongest else None
        details = {}
        for s, d in match_primary(s1):
            g = ens[(ens.species == s) & (ens.drug == d)]
            item = {"auroc_ensemble": auroc(g.y, g.prob),
                    "auroc_ci95": bootstrap_ci(g.y, g.prob, g.case_id, "auroc"),
                    "auprc_ensemble": auprc(g.y, g.prob), "auprc_ci95": bootstrap_ci(g.y, g.prob, g.case_id, "auprc"),
                    "prevalence": float(g.y.mean()), "n_test": int(len(g))}
            if strong is not None:
                m = g.merge(strong[(strong.species == s) & (strong.drug == d)][["row", "prob"]], on="row",
                            suffixes=("", "_base"))
                diff, pval = paired_bootstrap_test(m.y, m.prob, m.prob_base, m.case_id, "auroc")
                item["vs_strongest_baseline"] = {"baseline": strongest, "auroc_diff": diff, "p_value": pval,
                                                 "n_paired": int(len(m))}
            details[f"{s} - {d}"] = item
        summary["s1_specamr_details"] = details

    ft = test_preds("S3", "specamr_full_ft", book)
    if ft is not None:
        summary["s3_finetuned_mean_auroc"] = fmt(seed_auroc(ft).mean(axis=1).to_numpy())

    head = ("\\begin{tabular}{lccccc}\n\\toprule\n & \\multicolumn{3}{c}{S1 internal} & S2 & S3 \\\\\n"
            "Model & SA & EC & KP & temporal & external \\\\\n\\midrule\n")
    return head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"


def pct(x, digits=1):
    return DASH if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{digits}f}"


def table4(book: Book, summary: dict) -> str:
    path = config.RESULTS_DIR / "risk" / "S1_specamr_full.csv"
    if not path.exists():
        book.need("risk: S1 specamr_full (run_risk.py --split S1)")
        return "% run scripts/run_risk.py --split S1 first\n"
    r = pd.read_csv(path)
    r = r[r.calibration == "internal"]
    lines = []
    for s, d in config.PRIMARY_PAIRS:
        g = r[(r.species.str.lower() == s.lower()) & (r.drug.str.lower() == d.lower())]
        if g.empty:
            book.need(f"risk row for {s} - {d}")
            continue
        o_s, o_f = g[g.op == "OP-S"].iloc[0], g[g.op == "OP-F"].iloc[0]

        def vme(o):
            if not o.reportable_S:
                return "n.r."
            return f"{pct(o.VME)} [{pct(o.VME_lo)}, {pct(o.VME_hi)}]"

        cov_s = "n.r." if not o_s.reportable_S else f"{100 * o_s.coverage:.0f}\\%"
        lines.append(f"{config.PRIMARY_SHORT[s]} & {int(o_s.n_R_cal)} & {vme(o_s)} & {vme(o_f)} & {pct(o_f.ME)} & "
                     f"{cov_s} & {100 * o_f.coverage:.0f}\\% \\\\")
    summary["table4_rows"] = r.to_dict(orient="records")
    head = ("\\begin{tabular}{lrcccrr}\n\\toprule\n & & \\multicolumn{2}{c}{VME [95\\% CI]} & & "
            "\\multicolumn{2}{c}{Cov} \\\\\nPair & $n_R$ & OP-S & OP-F & ME & OP-S & OP-F \\\\\n\\midrule\n")
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def shift_summary(book: Book, summary: dict) -> None:
    out = {}
    for split in ("S2", "S3"):
        path = config.RESULTS_DIR / "risk" / f"{split}_specamr_full.csv"
        if not path.exists():
            book.need(f"risk: {split} specamr_full")
            continue
        r = pd.read_csv(path)
        r = r[r.op == "OP-F"]
        prim = {(s.lower(), d.lower()) for s, d in config.PRIMARY_PAIRS}
        r = r[[(s.lower(), d.lower()) in prim for s, d in zip(r.species, r.drug)]]
        for source, g in r.groupby("calibration"):
            reportable = g[g.reportable_S]
            out[f"{split} {source}"] = {"combinations": int(len(g)), "reportable": int(len(reportable)),
                                        "vme_above_target": int((~reportable.vme_target_met).sum()),
                                        "pairs_above_target": reportable.loc[~reportable.vme_target_met,
                                                                             ["species", "drug"]].values.tolist()}
    summary["shift"] = out


def ablation_table(book: Book, summary: dict) -> str:
    lines, vals = [], {}
    for model, label in ABLATIONS:
        cells = []
        for split in ("S1", "S3"):
            d = test_preds(split, model, book)
            m = seed_auroc(d).mean(axis=1) if d is not None else None
            vals[(model, split)] = float(m.mean()) if m is not None else np.nan
            cells.append(fmt(m.to_numpy()) if m is not None else DASH)
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    summary["ablation_mean_auroc"] = {f"{m} {s}": v for (m, s), v in vals.items()}
    head = "\\begin{tabular}{lcc}\n\\toprule\nVariant & S1 & S3 \\\\\n\\midrule\n"
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def main():
    p = base_parser(__doc__)
    args = p.parse_args()
    apply_dirs(args)
    book, summary = Book(), {}
    out_dir = config.RESULTS_DIR / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    verified = set()
    for split in ("S1", "S2", "S3"):
        for model, _ in TABLE3_MODELS:
            for sc in load_sidecars(split, model):
                verified |= {f"{k}={v}" for k, v in (sc.get("verified") or {}).items()}
                if sc.get("max_train"):
                    book.need(f"{split}/{model} seed {sc['seed']} was a smoke test (--max-train); rerun in full")
    all_verified = bool(verified) and all(v.endswith("True") for v in verified)
    stamp = (f"% Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by scripts/make_tables.py. "
             f"Data verified against Dryad SHA-256: {'yes' if all_verified else 'NO'}.\n")

    (out_dir / "table3.tex").write_text(stamp + table3(book, summary))
    (out_dir / "table4.tex").write_text(stamp + table4(book, summary))
    (out_dir / "table_ablation.tex").write_text(stamp + ablation_table(book, summary))
    shift_summary(book, summary)

    seeds = {f"{s}/{m}": available_seeds(s, m) for s in ("S1", "S2", "S3") for m, _ in TABLE3_MODELS + ABLATIONS}
    md = ["# SpecAMR results summary", "", stamp.lstrip("% ").strip(), "",
          "Every number below was computed by scripts/make_tables.py from files in results/. "
          "Copy numbers into the paper only from here.", "",
          "## Seeds found per split/model", "```", json.dumps(seeds, indent=1), "```", "",
          "## Numbers", "```", json.dumps(summary, indent=1, default=str), "```", "",
          "## Missing (not run yet - leave these out of the paper or run them)"]
    md += [f"- {m}" for m in dict.fromkeys(book.missing)] or ["- nothing"]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nWrote tables to {out_dir}")


if __name__ == "__main__":
    main()
