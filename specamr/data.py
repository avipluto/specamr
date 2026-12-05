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
DATE_COLUMNS = ("acquisition_date", "acquisition_time", "date")
# Columns added by the download notebook or known DRIAMS metadata; never treated as antibiotics.
RESERVED_COLUMNS = {"row", "site", "year", "source_csv", "binned_path", "spectrum_ok", "code", "species",
                    "laboratory_species", "genus"} | set(CASE_COLUMNS) | set(DATE_COLUMNS)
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


def load_manifest(data_dir: Path) -> dict:
    path = Path(data_dir) / "manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def load(sites=("A", "B"), data_dir: Path | None = None, merge_intermediate: bool = True,
         require_verified: bool = False, in_memory: bool = False) -> DriamsData:
    """in_memory=True reads the spectra into RAM (about 1.8 GB for A+B): much faster training,
    and needed when the files sit on a slow mounted drive."""
    data_dir = Path(data_dir or config.DATA_DIR)
    manifest = load_manifest(data_dir)
    scale = float(manifest.get("scale", 1000.0))
    arrays, metas, verified, info = [], [], {}, {"sites": {}}

    for site in sites:
        spec_path = data_dir / f"driams_{site}_spectra.npy"
        meta_path = data_dir / f"driams_{site}_meta.csv.gz"
        if not spec_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"Missing {spec_path.name} or {meta_path.name} in {data_dir}. "
                                    "Run notebooks/01_download_driams_colab.ipynb first.")
        site_m = manifest.get("sites", {}).get(site, {})
        verified[site] = bool(site_m.get("sha256_verified")) and site_m.get("sha256") == KNOWN_SHA256.get(site)
        if not verified[site]:
            msg = f"DRIAMS-{site}: download not verified against Dryad's SHA-256 (manifest.json missing or mismatched)."
            if require_verified:
                raise RuntimeError(msg)
            warnings.warn(msg)
        X = np.load(spec_path, mmap_mode=None if in_memory else "r")
        meta = pd.read_csv(meta_path, dtype=str, low_memory=False)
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
    case_col = _find_column(meta.columns, CASE_COLUMNS)
    date_col = _find_column(meta.columns, DATE_COLUMNS)
    out["date"] = pd.to_datetime(meta[date_col], errors="coerce") if date_col else pd.NaT
    ok = meta["spectrum_ok"].astype(str).str.lower().isin(["true", "1"]) if "spectrum_ok" in meta.columns \
        else pd.Series(True, index=meta.index)

    for site in sites:
        in_site = (meta["site"] == site).to_numpy()
        has_case = bool(case_col) and meta.loc[in_site, case_col].notna().any()
        info["sites"][site] = {"rows": int(in_site.sum()), "case_column": case_col if has_case else None,
                               "date_column": date_col}
        if site == "A" and not has_case:
            warnings.warn("DRIAMS-A has no case-number column: splits fall back to one group per spectrum, "
                          "so the paper must not claim case-grouped splits.")
    if case_col:
        raw_case = meta[case_col]
        out["case_id"] = np.where(raw_case.notna(), meta["site"] + ":case:" + raw_case.astype(str),
                                  meta["site"] + ":spec:" + out["code"])
    else:
        out["case_id"] = meta["site"] + ":spec:" + out["code"]
    out["has_case"] = raw_case.notna().to_numpy() if case_col else False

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
