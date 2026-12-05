"""Evaluation splits S1 (internal), S2 (temporal) and S3 (external site), Fig. 3 of the paper.

All spectra of one group stay on the same side of every split. The group is the patient number when the data
has one, else the case number, else the single spectrum (`ds.meta["case_id"]`, built in data.load).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import DriamsData

# Fractions used below. S1 and S3 follow the paper; S2 and the DRIAMS-B parts are not given in the paper,
# so whatever is used here must be written into Section V-B.
S1_FRACTIONS = (0.60, 0.10, 0.15, 0.15)       # train / val / cal / test
S2_FRACTIONS = (0.70, 0.10, 0.20)             # train / val / cal within 2015-2017
S3_FRACTIONS = (0.70, 0.10, 0.20)             # train / val / cal over all of DRIAMS-A
S3_SITE_FRACTIONS = (0.10, 0.30, 0.60)        # DRIAMS-B: fine-tune / site-local calibration / test


@dataclass
class Split:
    name: str
    train: np.ndarray
    val: np.ndarray
    cal: np.ndarray
    test: np.ndarray
    extra: dict = field(default_factory=dict)  # S3: "finetune", "local_cal" (rows of DRIAMS-B)
    notes: list = field(default_factory=list)

    def parts(self) -> dict:
        d = {"train": self.train, "val": self.val, "cal": self.cal, "test": self.test}
        d.update(self.extra)
        return d


def grouped_assign(groups, fractions, seed: int) -> np.ndarray:
    """Assign every row to a part so that rows sharing a group share a part; parts sized ~ fractions."""
    groups = np.asarray(groups)
    uniq, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    sizes = counts[order].astype(float)
    cum_after = np.cumsum(sizes) / sizes.sum()
    mid = cum_after - sizes / sizes.sum() / 2
    bounds = np.cumsum(fractions) / np.sum(fractions)
    part_sorted = np.minimum(np.searchsorted(bounds, mid, side="right"), len(fractions) - 1)
    part_of_group = np.empty(len(uniq), dtype=np.int64)
    part_of_group[order] = part_sorted
    return part_of_group[inverse]


def make_split(ds: DriamsData, name: str, seed: int = 0) -> Split:
    m = ds.meta
    site = m["site"].to_numpy()
    year = m["year"].to_numpy(dtype=float, na_value=np.nan)
    case = m["case_id"].to_numpy()
    A = np.where(site == "A")[0]
    notes = []
    if not m.loc[A, "has_group"].any():
        notes.append("DRIAMS-A has no case or patient numbers here: groups are single spectra.")

    if name == "S1":
        p = grouped_assign(case[A], S1_FRACTIONS, seed)
        return Split("S1", *(A[p == i] for i in range(4)), notes=notes)

    if name == "S2":
        pre, post = A[year[A] <= 2017], A[year[A] == 2018]
        p = grouped_assign(case[pre], S2_FRACTIONS, seed)
        train, val, cal = (pre[p == i] for i in range(3))
        overlap = np.isin(case[post], case[pre])
        if overlap.any():
            notes.append(f"S2: dropped {int(overlap.sum())} test spectra whose patient/case group also appears "
                         "before 2018.")
        return Split("S2", train, val, cal, post[~overlap], notes=notes)

    if name == "S3":
        p = grouped_assign(case[A], S3_FRACTIONS, seed)
        train, val, cal = (A[p == i] for i in range(3))
        B = np.where(site == "B")[0]
        if len(B) == 0:
            raise ValueError("S3 needs DRIAMS-B; load with sites=('A', 'B').")
        q = grouped_assign(case[B], S3_SITE_FRACTIONS, seed)
        finetune, local_cal, test = (B[q == i] for i in range(3))
        return Split("S3", train, val, cal, test, extra={"finetune": finetune, "local_cal": local_cal}, notes=notes)

    raise ValueError(f"unknown split {name!r}")


def check_disjoint(ds: DriamsData, split: Split) -> None:
    """Raise if a row or a case appears in two parts."""
    case = ds.meta["case_id"].to_numpy()
    parts = split.parts()
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if np.intersect1d(parts[a], parts[b]).size:
                raise AssertionError(f"{split.name}: rows shared by {a} and {b}")
            if np.intersect1d(case[parts[a]], case[parts[b]]).size:
                raise AssertionError(f"{split.name}: cases shared by {a} and {b}")


def first_per_case(ds: DriamsData, rows: np.ndarray) -> np.ndarray:
    """Keep the first isolate of each case (by acquisition date if known, else file order).

    Used on the calibration rows of one species-drug pair (Section IV-F), so the binomial bound sees
    independent isolates.
    """
    rows = np.asarray(rows)
    if rows.size == 0:
        return rows
    sub = ds.meta.iloc[rows][["case_id", "date"]].copy()
    sub["row"] = rows
    sub = sub.sort_values(["date", "row"], na_position="last", kind="stable")
    return np.sort(sub.drop_duplicates("case_id", keep="first")["row"].to_numpy())
