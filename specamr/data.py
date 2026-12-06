"""Load the compact DRIAMS files written by notebooks/01_download_driams_colab.ipynb.

Every number in the paper must come from data loaded here. `DriamsData.verified` records whether each site's
download matched the SHA-256 that Dryad publishes; result tables print it.
"""
from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

KNOWN_SHA256 = {
    "A": "95fccc5e7a067264f263dc289dca34e06267b2c430c5ec5bb2007165d6a88d3f",
    "B": "d1b71d4c8762c5c74f745a723c6a304dafbc2a25bc26c2f836c302c9936559ad",
}

CASE_COLUMNS = ("case_no", "case_number", "caseno", "case_id", "case", "fallnummer")
PATIENT_COLUMNS = ("patient_no", "patient_number", "patient_id", "patientennummer")
OTHER_ID_COLUMNS = ("order_no", "auftragsnummer", "workstation")
DATE_COLUMNS = ("acquisition_date", "acquisition_time", "date")
# Which columns group spectra for the splits and the bootstrap, in order of preference (config.GROUP_BY).
GROUP_CHOICES = {"patient": (("patient", PATIENT_COLUMNS), ("case", CASE_COLUMNS)),
                 "case": (("case", CASE_COLUMNS),),
                 "spectrum": ()}
# Columns added by the download notebook or known DRIAMS metadata; never treated as antibiotics.
RESERVED_COLUMNS = {"row", "site", "year", "source_csv", "binned_path", "spectrum_ok", "code", "combined_code",
                    "species", "laboratory_species", "genus"} | set(CASE_COLUMNS) | set(PATIENT_COLUMNS) | \
                   set(OTHER_ID_COLUMNS) | set(DATE_COLUMNS)
# DRIAMS-A's id/{year}_strat.csv files write case_no and patient_no as "<number>_<year>_<species>"
# (BorgwardtLab/maldi_amr, id_file_with_strat.py). The number alone links a patient across years and species.
_STRAT_SUFFIX = re.compile(r"^(.+?)_(?:19|20)\d\d_.+$")


def group_key(value) -> str | None:
    """'12345_2016_Escherichia coli' -> '12345'; other values unchanged; missing -> None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    m = _STRAT_SUFFIX.match(s)
    if m:
        s = m.group(1)
    return None if s.lower() in ("", "nan", "none") else s


def _fallback_groups(key_columns: list[list], kinds: list[str]) -> tuple[list, list, int]:
    """Group rows by the first column that has a key; later columns only fill in rows without one.

    key_columns[j][i] is row i's key in column j (None if missing), kinds[j] names column j (e.g. patient, case).
    A row without a patient number but with a case number joins the patient that this case number belongs to in
    other rows, if that patient is unique; otherwise it is grouped by the case number. Patient groups are never
    merged with each other, so a reused case number cannot chain patients into one huge group.
    Returns per-row labels "<kind>:<key>" (None if the row has no key at all), the kind of key that placed each
    row ("spectrum" if none) and how many rows had a case number shared by several patients.
    """
    n = len(key_columns[0])
    labels: list = [None] * n
    via = ["spectrum"] * n
    ambiguous = 0
    for keys, kind in zip(key_columns, kinds):
        owner: dict = {}
        for i, k in enumerate(keys):
            if k is not None and labels[i] is not None:
                owner.setdefault(k, set()).add(labels[i])
        for i, k in enumerate(keys):
            if k is None or labels[i] is not None:
                continue
            found = owner.get(k, ())
            if len(found) == 1:
                labels[i] = next(iter(found))
            else:
                labels[i] = f"{kind}:{k}"
                ambiguous += len(found) > 1
            via[i] = kind
    return labels, via, ambiguous


# Species strings dropped before modelling (mixed cultures).
EXCLUDE_SPECIES_PATTERNS = ("MIX!",)
# Same antibiotic, different spelling between sites (keys are lowercase letters only).
DRUG_ALIASES = {"cotrimoxazol": "cotrimoxazole"}


def drug_key(name: str) -> str:
    k = re.sub(r"[^a-z]", "", str(name).lower())
    return DRUG_ALIASES.get(k, k)

_NON_LETTERS = re.compile(r"[^A-Z]")


def _norm_label(value) -> str:
    return _NON_LETTERS.sub("", str(value).upper())


def encode_label(value, merge_intermediate: bool = True) -> float:
    """'S' -> 0, 'R' -> 1, 'I' -> 1 (or NaN if not merged), anything else -> NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = _norm_label(value)
    if s == "S":
        return 0.0
    if s == "R":
        return 1.0
    if s == "I":
        return 1.0 if merge_intermediate else np.nan
    return np.nan


def detect_drug_columns(meta: pd.DataFrame, purity: float = 0.9) -> list[str]:
    """Columns whose non-empty values are (almost) all R/S/I calls."""
    cols = []
    for c in meta.columns:
        if c.lower() in RESERVED_COLUMNS:
            continue
        vc = meta[c].dropna().astype(str).value_counts()
        if vc.empty:
            continue
        norm = pd.Index([_norm_label(v) for v in vc.index])
        keep = np.asarray(norm != "")
        total = vc.values[keep].sum()
        if total == 0:
            continue
        good = vc.values[keep & np.asarray(norm.isin(["R", "S", "I"]))].sum()
        if good / total >= purity:
            cols.append(c)
    return cols


def _encode_column(series: pd.Series, merge_intermediate: bool) -> np.ndarray:
    uniq = series.dropna().unique()
    mapping = {u: encode_label(u, merge_intermediate) for u in uniq}
    return series.map(mapping).astype(float).to_numpy(dtype=np.float32)


def _find_column(columns, candidates) -> str | None:
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def resolve_name(name: str, options) -> str | None:
    """Case-insensitive lookup of a species or drug name."""
    lower = {o.lower(): o for o in options}
    return lower.get(name.lower())


class StackedRows:
    """Row access across one memory-mapped spectrum matrix per site, without loading them all into RAM."""

    def __init__(self, arrays: list[np.ndarray]):
        self.arrays = arrays
        self.offsets = np.cumsum([0] + [len(a) for a in arrays])
        self.n_bins = arrays[0].shape[1]

    def __len__(self) -> int:
        return int(self.offsets[-1])

    @property
    def shape(self):
        return (len(self), self.n_bins)

    def take(self, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        out = np.empty((len(idx), self.n_bins), dtype=np.float32)
        for k, arr in enumerate(self.arrays):
            sel = np.where((idx >= self.offsets[k]) & (idx < self.offsets[k + 1]))[0]
            if sel.size == 0:
                continue
            local = idx[sel] - self.offsets[k]
            order = np.argsort(local, kind="stable")
            out[sel[order]] = arr[local[order]]
        return out


@dataclass
class DriamsData:
    X: StackedRows                 # spectra, value = intensity * scale
    meta: pd.DataFrame             # one row per spectrum (index = global row id)
    Y: np.ndarray                  # [N, K] float32: 1 = R (incl. I when merged), 0 = S, NaN = not tested
    drugs: list[str]
    scale: float
    verified: dict[str, bool]
    info: dict = field(default_factory=dict)

    def take(self, idx) -> np.ndarray:
        return self.X.take(idx)

    def drug_index(self, name: str) -> int:
        resolved = resolve_name(name, self.drugs)
        if resolved is None:
            raise KeyError(f"antibiotic {name!r} not in data")
        return self.drugs.index(resolved)

    @property
    def all_verified(self) -> bool:
        return bool(self.verified) and all(self.verified.values())


def find_meta_file(data_dir: Path, site: str) -> Path | None:
    """driams_{site}_meta.csv.gz as notebook 01 writes it, or what Kaggle makes of it on upload: an unpacked
    driams_{site}_meta.csv, or a folder of that name holding the table."""
    for p in (data_dir / f"driams_{site}_meta.csv.gz", data_dir / f"driams_{site}_meta.csv"):
        if p.is_file():
            return p
        if p.is_dir():
            inner = sorted(q for q in p.rglob("*") if q.is_file() and not q.name.startswith("."))
            csv_like = [q for q in inner if ".csv" in q.name] or inner
            if len(csv_like) == 1:
                return csv_like[0]
            raise FileNotFoundError(f"{p} is a folder with {len(inner)} files; expected one table: "
                                    + ", ".join(q.name for q in inner[:5]))
    return None


def load_manifest(data_dir: Path) -> dict:
    path = Path(data_dir) / "manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def load(sites=("A", "B"), data_dir: Path | None = None, merge_intermediate: bool = True,
         require_verified: bool = False, in_memory: bool = False, group_by: str | None = None) -> DriamsData:
    """in_memory=True reads the spectra into RAM (about 1.8 GB for A+B): much faster training,
    and needed when the files sit on a slow mounted drive. group_by: "patient" (default, config.GROUP_BY),
    "case" or "spectrum"; it decides which spectra must stay on the same side of every split."""
    data_dir = Path(data_dir or config.DATA_DIR)
    manifest = load_manifest(data_dir)
    scale = float(manifest.get("scale", 1000.0))
    arrays, metas, verified, info = [], [], {}, {"sites": {}}

    for site in sites:
        spec_path = data_dir / f"driams_{site}_spectra.npy"
        meta_path = find_meta_file(data_dir, site)
        if not spec_path.is_file() or meta_path is None:
            raise FileNotFoundError(f"Missing driams_{site}_spectra.npy or driams_{site}_meta.csv.gz in {data_dir}. "
                                    "Run notebooks/01_download_driams_colab.ipynb first.")
        site_m = manifest.get("sites", {}).get(site, {})
        verified[site] = bool(site_m.get("sha256_verified")) and site_m.get("sha256") == KNOWN_SHA256.get(site)
        if not verified[site]:
            msg = f"DRIAMS-{site}: download not verified against Dryad's SHA-256 (manifest.json missing or mismatched)."
            if require_verified:
                raise RuntimeError(msg)
            warnings.warn(msg)
        X = np.load(spec_path, mmap_mode=None if in_memory else "r")
        with open(meta_path, "rb") as fh:
            gzipped = fh.read(2) == b"\x1f\x8b"
        meta = pd.read_csv(meta_path, dtype=str, low_memory=False, compression="gzip" if gzipped else None)
        info.setdefault("meta_files", {})[site] = str(meta_path.relative_to(data_dir))
        if len(meta) != len(X):
            raise ValueError(f"DRIAMS-{site}: {len(meta)} metadata rows but {len(X)} spectra")
        meta["site"] = site
        meta["local_row"] = np.arange(len(meta))
        arrays.append(X)
        metas.append(meta)

    # antibiotic columns: union over sites, in first-seen order; spellings that differ only in case,
    # punctuation or a known alias are renamed to the first site's spelling
    drugs: list[str] = []
    key_to_name: dict[str, str] = {}
    info["drugs_by_site"], info["drug_renames"] = {}, {}
    for site, m in zip(sites, metas):
        found = detect_drug_columns(m)
        renames = {}
        for c in found:
            k = drug_key(c)
            if k not in key_to_name:
                key_to_name[k] = c
                drugs.append(c)
            elif key_to_name[k] != c and key_to_name[k] not in m.columns:
                renames[c] = key_to_name[k]
        if renames:
            m.rename(columns=renames, inplace=True)
            info["drug_renames"][site] = renames
        info["drugs_by_site"][site] = [renames.get(c, c) for c in found]

    meta = pd.concat(metas, ignore_index=True, sort=False)
    offsets = np.cumsum([0] + [len(a) for a in arrays])
    site_pos = {s: i for i, s in enumerate(sites)}
    meta["global_row"] = [offsets[site_pos[s]] + r for s, r in zip(meta["site"], meta["local_row"])]
    Y = np.full((len(meta), len(drugs)), np.nan, dtype=np.float32)
    for j, d in enumerate(drugs):
        if d in meta.columns:
            Y[:, j] = _encode_column(meta[d], merge_intermediate)

    # tidy metadata
    out = pd.DataFrame({"global_row": meta["global_row"].to_numpy(), "site": meta["site"].to_numpy()})
    out["year"] = pd.to_numeric(meta["year"], errors="coerce").astype("Int64") if "year" in meta.columns else pd.NA
    code_col = _find_column(meta.columns, ("code",))
    out["code"] = meta[code_col].astype(str).str.strip() if code_col else meta["local_row"].astype(str)
    out["species"] = meta["species"].str.strip() if "species" in meta.columns else np.nan
    date_col = _find_column(meta.columns, DATE_COLUMNS)
    out["date"] = pd.to_datetime(meta[date_col], errors="coerce") if date_col else pd.NaT
    ok = meta["spectrum_ok"].astype(str).str.lower().isin(["true", "1"]) if "spectrum_ok" in meta.columns \
        else pd.Series(True, index=meta.index)

    # groups for splits and the bootstrap (column name kept as case_id), per site: the first column of
    # GROUP_CHOICES[group_by] that has values, with the later ones filling in rows that lack it (a row without a
    # patient number joins its patient through its case number, see _fallback_groups). Rows with none of the
    # numbers become their own group.
    group_by = group_by or config.GROUP_BY
    if group_by not in GROUP_CHOICES:
        raise ValueError(f"group_by must be one of {list(GROUP_CHOICES)}, not {group_by!r}")
    info["group_by"] = group_by
    group = pd.Series([None] * len(meta), index=meta.index, dtype=object)
    group_via = pd.Series("spectrum", index=meta.index, dtype=object)
    year_col = meta["year"] if "year" in meta.columns else pd.Series("", index=meta.index)
    for site in sites:
        in_site = meta["site"] == site
        used = []                                   # (kind, column) in order of preference
        for k, cands in GROUP_CHOICES[group_by]:
            c = _find_column(meta.columns, cands)
            if c and meta.loc[in_site, c].notna().any():
                used.append((k, c))
        site_info = {"rows": int(in_site.sum()), "group_column": used[0][1] if used else None,
                     "group_kind": used[0][0] if used else None,
                     "fallback_columns": [c for _, c in used[1:]], "date_column": date_col}
        if used:
            idx = meta.index[in_site]
            keys = [meta.loc[idx, c].map(group_key) for _, c in used]
            labels, via, ambiguous = _fallback_groups([k.tolist() for k in keys], [k for k, _ in used])
            labels = pd.Series(labels, index=idx, dtype=object)
            has = labels.notna()
            group[idx[has.to_numpy()]] = site + ":" + labels[has]
            group_via[idx] = via
            per_group = year_col[idx][has].groupby(labels[has]).nunique()
            sizes = labels[has].value_counts()
            site_info.update(rows_with_group=int(has.sum()), n_groups=int(len(per_group)),
                             groups_in_several_years=int((per_group > 1).sum()),
                             largest_group=int(sizes.max()) if len(sizes) else 0,
                             rows_via={k: int((np.asarray(via) == k).sum()) for k in [k for k, _ in used] + ["spectrum"]},
                             fallback_ambiguous=int(ambiguous),
                             fallback_joined_first=int(sum(v not in (used[0][0], "spectrum") and lab is not None
                                                           and lab.startswith(used[0][0] + ":")
                                                           for v, lab in zip(via, labels))))
        info["sites"][site] = site_info
        if site == "A" and not used and group_by != "spectrum":
            warnings.warn("DRIAMS-A has no case or patient numbers: splits fall back to one group per spectrum, "
                          "so the paper must not claim case- or patient-grouped splits.")
    out["has_group"] = group.notna().to_numpy()
    out["case_id"] = np.where(out["has_group"], group.to_numpy(),
                              (meta["site"] + ":spec:" + out["code"]).to_numpy())
    out["group_via"] = group_via.to_numpy()     # the best number this row has itself: patient, case or spectrum

    # filters (counted so they can be reported)
    keep = ok.to_numpy().copy()
    info["dropped_bad_spectrum"] = int((~keep).sum())
    sp = out["species"]
    bad_species = sp.isna() | sp.isin(["", "nan"])
    for pat in EXCLUDE_SPECIES_PATTERNS:
        bad_species |= sp.astype(str).str.contains(pat, regex=False)
    info["dropped_species"] = int((keep & bad_species.to_numpy()).sum())
    keep &= ~bad_species.to_numpy()
    no_label = np.isnan(Y).all(axis=1)
    info["dropped_no_label"] = int((keep & no_label).sum())
    keep &= ~no_label

    out = out[keep].reset_index(drop=True)
    Y = Y[keep]
    out["genus"] = out["species"].str.split().str[0]
    info["n_spectra"] = int(len(out))
    info["merge_intermediate"] = merge_intermediate
    info["manifest_created_utc"] = manifest.get("created_utc")

    # Re-index the spectrum store so ds.take(i) refers to row i of `out`.
    store = _SubsetRows(StackedRows(arrays), out["global_row"].to_numpy())
    return DriamsData(X=store, meta=out, Y=Y, drugs=drugs, scale=scale, verified=verified, info=info)


class _SubsetRows:
    """Rows of a StackedRows store selected by `rows` (so dataset row i -> store row rows[i])."""

    def __init__(self, base: StackedRows, rows: np.ndarray):
        self.base, self.rows = base, np.asarray(rows, dtype=np.int64)
        self.n_bins = base.n_bins

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def shape(self):
        return (len(self.rows), self.n_bins)

    def take(self, idx) -> np.ndarray:
        return self.base.take(self.rows[np.asarray(idx, dtype=np.int64)])


def pair_counts(ds: DriamsData, idx) -> pd.DataFrame:
    """Number of resistant and susceptible isolates per (species, drug) among rows `idx`."""
    idx = np.asarray(idx)
    Y = ds.Y[idx]
    sp = ds.meta["species"].to_numpy()[idx]
    R = pd.DataFrame((Y == 1).astype(np.int64), columns=ds.drugs)
    S = pd.DataFrame((Y == 0).astype(np.int64), columns=ds.drugs)
    R["species"], S["species"] = sp, sp
    r = R.groupby("species").sum().stack().rename("n_R")
    s = S.groupby("species").sum().stack().rename("n_S")
    df = pd.concat([r, s], axis=1).reset_index()
    df.columns = ["species", "drug", "n_R", "n_S"]
    return df[(df.n_R + df.n_S) > 0].reset_index(drop=True)


def select_pairs(ds: DriamsData, train_idx, min_r: int = config.MIN_RESISTANT,
                 min_s: int = config.MIN_SUSCEPTIBLE) -> pd.DataFrame:
    df = pair_counts(ds, train_idx)
    sel = df[(df.n_R >= min_r) & (df.n_S >= min_s)]
    return sel.sort_values(["species", "drug"]).reset_index(drop=True)


def primary_pairs(ds: DriamsData) -> list[tuple[str, str]]:
    """The paper's three primary pairs, with names spelled as in the data (missing ones are skipped)."""
    species = ds.meta["species"].unique()
    out = []
    for sp, drug in config.PRIMARY_PAIRS:
        s, d = resolve_name(sp, species), resolve_name(drug, ds.drugs)
        if s and d:
            out.append((s, d))
        else:
            warnings.warn(f"primary pair {sp} - {drug} not found in the data")
    return out


def pair_rows(ds: DriamsData, idx, species: str, drug: str) -> np.ndarray:
    """Rows among `idx` of this species that have a label for this drug."""
    idx = np.asarray(idx)
    j = ds.drug_index(drug)
    m = (ds.meta["species"].to_numpy()[idx] == species) & ~np.isnan(ds.Y[idx, j])
    return idx[m]
