"""Builds notebooks/01_download_driams_colab.ipynb for the SpecAMR project."""
import sys
import nbformat as nbf

out_path = sys.argv[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r'''
# 01 · Download DRIAMS on Colab (keep only what SpecAMR needs)

This notebook downloads **DRIAMS-B (3.7 GB)** and then **DRIAMS-A (86.2 GB)** from Dryad
([doi:10.5061/dryad.bzkh1899q](https://doi.org/10.5061/dryad.bzkh1899q), CC0 licence).
The archives are **streamed straight into `tar`** and only two things are kept:

* the preprocessed spectra in `binned_6000/` (6,000 bins of 3 Da, preprocessing of Weis et al. 2022), and
* the label tables (`*.csv`, the `id/` folder).

Raw spectra are thrown away as they stream past, so neither the full archive nor your laptop is involved.
The result goes to **Google Drive → `specamr_data/`** (about 2 GB):

| file | what |
|---|---|
| `driams_A_spectra.npy`, `driams_B_spectra.npy` | float16 matrix, one row per spectrum, value = intensity × 1000 |
| `driams_A_meta.csv.gz`, `driams_B_meta.csv.gz` | the DRIAMS label-table row for each spectrum + `site`, `year`, `row`, `spectrum_ok` |
| `manifest.json` | SHA-256 of each download (checked against Dryad), counts, settings |

## Before you run

1. **Dryad account.** Log in at [datadryad.org](https://datadryad.org) with ORCID. Dryad no longer lets anonymous users download files through its API.
2. **API keys.** On your Dryad **My account** page, create an API account and copy the **client ID** and **secret**
   (or copy a ready-made **token**, which is valid for 10 hours).
3. **Colab Secrets.** Click the key icon in the left bar and add `DRYAD_CLIENT_ID` and `DRYAD_CLIENT_SECRET`
   (or `DRYAD_TOKEN`). Switch on *Notebook access* for each.
4. Runtime type: **CPU is fine** (no GPU needed here).

## Run order

Run the cells top to bottom. **Step 3 (DRIAMS-B) is the test run.** Read its printout before starting step 4:
it shows the folder layout, the label columns, how many spectra were matched, and a check that float16 storage is safe.
DRIAMS-A takes roughly 1–2 hours depending on Dryad's speed.

**Re-doing only DRIAMS-B?** Run steps 0, 1, 1b, 2, 3 and 5, and skip step 4. Step 5 keeps the DRIAMS-A entry
that is already in `manifest.json`.

**Already processed DRIAMS-A with an older version of this notebook?** Run steps 0, 1, 2 and then **step 6**.
It adds the case and patient numbers (from `id/{year}_strat.csv`) to the metadata that is already on Drive,
without downloading the spectra again.
''')

code(r'''
# Step 0 - settings
import os, re, sys, json, time, shutil, subprocess, multiprocessing, tarfile
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, requests

DRYAD_HOST = "https://datadryad.org"
# File ids and SHA-256 digests from the Dryad API listing of dataset version 383184.
FILES = {
    "B": {"id": 4244501, "name": "DRIAMS_B.tar.gz", "gb": 3.69,
          "sha256": "d1b71d4c8762c5c74f745a723c6a304dafbc2a25bc26c2f836c302c9936559ad"},
    "A": {"id": 4244502, "name": "DRIAMS_A.tar.gz", "gb": 86.16,
          "sha256": "95fccc5e7a067264f263dc289dca34e06267b2c430c5ec5bb2007165d6a88d3f"},
}
N_BINS = 6000
SCALE = 1000.0          # stored value = intensity * SCALE, saved as float16 (checked in step 3)
FP16_MIN_NORMAL = 6.1e-5
WORK = Path("/content/driams_work"); WORK.mkdir(parents=True, exist_ok=True)
DRIVE_OUT = Path("/content/drive/MyDrive/specamr_data")
''')

code(r'''
# Step 1 - mount Google Drive and get a Dryad token
from google.colab import drive, userdata
drive.mount("/content/drive")
DRIVE_OUT.mkdir(parents=True, exist_ok=True)

def _secret(name):
    try:
        return userdata.get(name)
    except Exception:
        return None

def get_token():
    tok = _secret("DRYAD_TOKEN")
    if tok:
        return tok
    cid, csec = _secret("DRYAD_CLIENT_ID"), _secret("DRYAD_CLIENT_SECRET")
    if not (cid and csec):
        raise RuntimeError("Add DRYAD_CLIENT_ID and DRYAD_CLIENT_SECRET (or DRYAD_TOKEN) in Colab Secrets first.")
    r = requests.post(f"{DRYAD_HOST}/oauth/token",
                      data={"client_id": cid, "client_secret": csec, "grant_type": "client_credentials"},
                      headers={"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"}, timeout=60)
    r.raise_for_status()
    return r.json()["access_token"]

TOKEN = get_token()
t = requests.get(f"{DRYAD_HOST}/api/v2/test",
                 headers={"Authorization": f"Bearer {TOKEN}", "Accept": "application/json"}, timeout=60)
print("Dryad token test:", t.status_code, t.text[:200])
if t.status_code != 200:
    raise RuntimeError("The token was not accepted. Check the secrets, or create a new token on your Dryad account page.")
free_gb = shutil.disk_usage("/content").free / 1e9
print(f"Free disk on this Colab machine: {free_gb:.0f} GB")
''')

code(r'''
# Step 1b - DRIAMS's own README (a few KB): folder layout and what each label column means.
# Saved next to the data as DRIAMS_README.md.
r = requests.get(f"{DRYAD_HOST}/api/v2/files/4244513/download",
                 headers={"Authorization": f"Bearer {TOKEN}"}, timeout=60)
r.raise_for_status()
(DRIVE_OUT / "DRIAMS_README.md").write_text(r.text)
print(r.text[:20000])
''')

code(r'''
# Step 2 - helper functions (nothing runs yet)

def precheck(site, token):
    """Ask Dryad for the file and look only at the response headers."""
    url = f"{DRYAD_HOST}/api/v2/files/{FILES[site]['id']}/download"
    with requests.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True,
                      allow_redirects=True, timeout=60) as r:
        ctype = r.headers.get("Content-Type", "")
        clen = r.headers.get("Content-Length")
        size = f"{int(clen) / 1e9:.2f} GB" if clen else "unknown size"
        print(f"{site}: HTTP {r.status_code}, served from {requests.utils.urlparse(r.url).netloc}, {ctype or 'no type'}, {size}")
        if r.status_code != 200 or "json" in ctype or "html" in ctype:
            raise RuntimeError(f"Dryad did not return the archive for DRIAMS-{site} (HTTP {r.status_code}).")


def stream_extract(site, token):
    """curl | tee(sha256) | tar, keeping only binned_6000 spectra and CSV label tables."""
    f = FILES[site]
    raw = WORK / f"raw_{site}"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    sha_path, err_path = WORK / f"sha256_{site}.txt", WORK / f"stderr_{site}.txt"
    cmd = ('set -o pipefail; '
           'curl -sS -L --fail -H "Authorization: Bearer $DRYAD_TOKEN" "$URL" '
           '| tee >(sha256sum > "$SHA") '
           "| tar -xzf - -C \"$RAW\" --warning=no-unknown-keyword --wildcards '*binned_6000/*' '*.csv'")
    env = dict(os.environ, DRYAD_TOKEN=token, SHA=str(sha_path), RAW=str(raw),
               URL=f"{DRYAD_HOST}/api/v2/files/{f['id']}/download")
    t0, last = time.time(), 0.0
    with open(err_path, "w") as err:
        proc = subprocess.Popen(["bash", "-c", cmd], env=env, stderr=err)
        while proc.poll() is None:
            time.sleep(30)
            if time.time() - last > 300:
                last = time.time()
                n = sum(len(fs) for _, _, fs in os.walk(raw))
                print(f"  DRIAMS-{site}: {(time.time() - t0) / 60:5.1f} min, {n:,} files kept so far", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Download/extract failed (exit {proc.returncode}):\n" + err_path.read_text()[-2000:])
    for _ in range(30):                      # sha256sum finishes just after tar
        if sha_path.exists() and sha_path.read_text().strip():
            break
        time.sleep(2)
    got = sha_path.read_text().split()[0]
    print(f"  finished in {(time.time() - t0) / 60:.1f} min; SHA-256 matches Dryad: {got == f['sha256']}")
    if got != f["sha256"]:
        raise RuntimeError("Checksum mismatch: the download was incomplete or the file changed. Run this step again.")
    return raw, got


def read_binned(path):
    """One binned_6000 text file -> 6000 floats (last column of every numeric line)."""
    vals = []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            parts = line.replace(",", " ").split()
            if not parts:
                continue
            try:
                vals.append(float(parts[-1]))
            except ValueError:
                continue                     # header line
    return np.asarray(vals, dtype=np.float32) if len(vals) == N_BINS else None


def show_tree(root, depth=3, max_items=8):
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        if len(rel.parts) >= depth:
            dirnames[:] = []
            continue
        print("   " + "  " * len(rel.parts) + (str(rel.name) or "."), f"({len(filenames)} files)")
        dirnames.sort()
        del dirnames[max_items:]


ID_COLUMN = re.compile(r"case|patient|order|fall|auftrag", re.I)


def merge_id_columns(meta, raw, label_tables):
    """Add case/patient numbers from id/*.csv files that are not label tables (DRIAMS-A: {year}_strat.csv),
    matched on (code, year). A column is left blank for a code that has two different values in one year."""
    label_tables = {Path(p) for p in label_tables}
    frames, used = [], []
    for p in sorted(Path(raw).rglob("*.csv")):
        if p in label_tables or "id" not in p.parts:
            continue
        try:
            cols = [str(c) for c in pd.read_csv(p, nrows=0).columns]
        except Exception:
            continue
        extra = [c for c in cols if ID_COLUMN.search(c) and c not in meta.columns]
        if "code" not in cols or not extra:
            continue
        df = pd.read_csv(p, dtype=str, usecols=["code"] + extra, low_memory=False)
        m = re.search(r"(20\d\d)", p.name) or re.search(r"(20\d\d)", str(p.parent))
        df["year"] = m.group(1) if m else ""
        frames.append(df)
        used.append(str(p.relative_to(raw)))
    report = {"files": used, "columns": [], "rows": int(len(meta)), "rows_matched": 0, "ambiguous_codes": 0}
    if not frames or "code" not in meta.columns:
        print("case/patient numbers: no new columns found in the id folder")
        return meta, report
    key = ["code", "year"]
    ids = pd.concat(frames, ignore_index=True)
    ids["code"] = ids["code"].astype(str).str.strip()
    cols = [c for c in ids.columns if c not in key]
    conflict = ids.groupby(key)[cols].nunique() > 1          # per code-year and column
    ids = ids.groupby(key)[cols].first().mask(conflict).reset_index()
    out = meta.assign(_code=meta["code"].astype(str).str.strip(), _year=meta["year"].astype(str))
    out = out.merge(ids.rename(columns={"code": "_code", "year": "_year"}), on=["_code", "_year"],
                    how="left", validate="many_to_one").drop(columns=["_code", "_year"])
    if len(out) != len(meta):
        raise RuntimeError("merging case numbers changed the number of rows")
    matched = int(out[cols].notna().any(axis=1).sum())
    report.update(columns=cols, rows_matched=matched, ambiguous_codes=int(conflict.any(axis=1).sum()))
    print(f"case/patient numbers from {len(used)} file(s) {used[:4]}: columns {cols}; "
          f"label rows matched {matched:,}/{len(out):,}; codes with conflicting numbers (left blank): "
          f"{report['ambiguous_codes']:,}")
    return out, report


def fetch_id_folder(site, token):
    """Stream the archive but keep only id/*.csv, and stop as soon as tar has moved past the id/ folder
    (tar stores a folder's files together). If id/ comes last, this reads the whole archive."""
    raw = WORK / f"ids_{site}"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    url = f"{DRYAD_HOST}/api/v2/files/{FILES[site]['id']}/download"
    safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    t0, last, n_seen, kept, stopped_early = time.time(), time.time(), 0, 0, False
    with requests.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=120) as r:
        r.raise_for_status()
        with tarfile.open(fileobj=r.raw, mode="r|gz") as tf:
            for m in tf:
                n_seen += 1
                if "id" in Path(m.name).parts:
                    if m.isfile() and m.name.endswith(".csv"):
                        tf.extract(m, raw, **safe)
                        kept += 1
                elif kept:
                    stopped_early = True
                    break
                if time.time() - last > 300:
                    last = time.time()
                    print(f"  DRIAMS-{site}: {(last - t0) / 60:5.1f} min, {n_seen:,} archive entries read, "
                          f"still looking for id/", flush=True)
    print(f"  kept {kept} CSV files from id/ after {n_seen:,} archive entries and {(time.time() - t0) / 60:.1f} min"
          f" (stopped early: {stopped_early})")
    if not kept:
        raise RuntimeError(f"No id/*.csv files found in DRIAMS-{site}.")
    return raw


def build_site(site, raw, check_fp16=False):
    out = WORK / "out"; out.mkdir(exist_ok=True)
    print(f"DRIAMS-{site} folder layout (kept files only):"); show_tree(raw)

    # 1. label tables
    csvs = sorted(raw.rglob("*.csv"))
    id_csvs = [p for p in csvs if "id" in p.parts] or csvs
    tables = [p for p in id_csvs if p.name.endswith("_clean.csv")] or id_csvs
    csv_headers = {}
    for p in csvs:
        try:
            csv_headers[str(p.relative_to(raw))] = [str(c) for c in pd.read_csv(p, nrows=0).columns]
        except Exception as e:
            csv_headers[str(p.relative_to(raw))] = [f"<unreadable: {e}>"]
    print(f"{len(csvs)} CSV files found (* = used as a label table):")
    for name, cols in csv_headers.items():
        print(f"  {'*' if raw / name in tables else ' '} {name}: {len(cols)} columns, first: {cols[:6]}")
    case_like = sorted({c for cols in csv_headers.values() for c in cols
                        if re.search(r"case|fall|patient|stay|episode", c, re.I)})
    print("columns that look like case or patient ids:", case_like or "none")
    if not tables:
        raise RuntimeError("No label tables found. Stop here and check the folder layout above.")
    frames = []
    for p in tables:
        df = pd.read_csv(p, dtype=str, low_memory=False)
        m = re.search(r"(20\d\d)", p.name) or re.search(r"(20\d\d)", str(p.parent))
        df["year"] = m.group(1) if m else ""
        df["source_csv"] = str(p.relative_to(raw))
        frames.append(df)
    meta = pd.concat(frames, ignore_index=True)
    meta, id_report = merge_id_columns(meta, raw, tables)
    print(f"label rows: {len(meta):,}; columns: {len(meta.columns)}")
    print("first 15 columns:", list(meta.columns[:15]))
    code_cols = [c for c in ("code", "combined_code") if c in meta.columns] or \
                [next(c for c in meta.columns if "code" in c.lower())]

    # 2. match each row to its binned_6000 file: by `code`, then by `combined_code` if the table has one,
    #    using the year folder when a code repeats
    by_code = {}
    for p in raw.rglob("*"):
        if p.is_file() and "binned_6000" in p.parts:
            by_code.setdefault(p.stem, []).append(p)
    n_files = sum(map(len, by_code.values()))
    print(f"binned_6000 files: {n_files:,}")
    if not by_code:
        raise RuntimeError("No binned_6000 files found. Stop here and check the folder layout above.")

    def pick(code, year):
        cands = by_code.get(str(code).strip(), [])
        if len(cands) == 1:
            return cands[0]
        same = [p for p in cands if p.parent.name == year]
        return same[0] if len(same) == 1 else None

    matched_by, found = {c: 0 for c in code_cols}, []
    for codes, year in zip(meta[code_cols].itertuples(index=False, name=None), meta["year"]):
        hit = None
        for col, code in zip(code_cols, codes):
            hit = pick(code, year)
            if hit is not None:
                matched_by[col] += 1
                break
        found.append(hit)
    meta["binned_path"] = found
    used = {p for p in found if p is not None}
    orphans = [p for ps in by_code.values() for p in ps if p not in used]
    print(f"label rows matched to a file, by column: {matched_by}; files with no label row: {len(orphans):,}")
    if meta["binned_path"].isna().any():
        print("  e.g. label rows without a file:", meta.loc[meta["binned_path"].isna(), code_cols].head(3).values.tolist())
    if orphans:
        print("  e.g. files without a label row:", [p.name for p in orphans[:3]])
    n_missing = int(meta["binned_path"].isna().sum())
    meta = meta[meta["binned_path"].notna()]
    n_dup = int(meta.duplicated(subset=["binned_path"]).sum())
    meta = meta.drop_duplicates(subset=["binned_path"]).reset_index(drop=True)
    print(f"rows without a spectrum file: {n_missing:,}; duplicate rows dropped: {n_dup:,}; kept: {len(meta):,}")

    # 3. parse spectra into one float16 matrix
    spec_path = out / f"driams_{site}_spectra.npy"
    arr = np.lib.format.open_memmap(spec_path, mode="w+", dtype=np.float16, shape=(len(meta), N_BINS))
    ok = np.zeros(len(meta), dtype=bool)
    vmax, n_tiny, n_nonzero, n_neg = 0.0, 0, 0, 0
    paths = [str(p) for p in meta["binned_path"]]
    t0 = time.time()
    with ProcessPoolExecutor(mp_context=multiprocessing.get_context("fork")) as ex:
        for i, v in enumerate(ex.map(read_binned, paths, chunksize=256)):
            if v is not None:
                ok[i] = True
                s = v * SCALE
                a = np.abs(s[s != 0])
                vmax = max(vmax, float(a.max()) if a.size else 0.0)
                n_tiny += int((a < FP16_MIN_NORMAL).sum()); n_nonzero += int(a.size); n_neg += int((v < 0).sum())
                arr[i] = s.astype(np.float16)
            if i and i % 20000 == 0:
                print(f"  parsed {i:,}/{len(paths):,} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    arr.flush(); del arr
    tiny_frac = n_tiny / max(n_nonzero, 1)
    print(f"spectra parsed OK: {ok.sum():,}/{len(ok):,}; max stored value {vmax:.1f}; "
          f"values too small for float16: {100 * tiny_frac:.3f}%; negative values: {n_neg:,}")
    if check_fp16 and (vmax > 60000 or tiny_frac > 0.01):
        raise RuntimeError("float16 storage would lose information with SCALE=1000. Change SCALE in step 0 and re-run.")

    # 4. save metadata
    meta["binned_path"] = [str(Path(p).relative_to(raw)) for p in meta["binned_path"]]
    meta.insert(0, "row", np.arange(len(meta)))
    meta.insert(1, "site", site)
    meta["spectrum_ok"] = ok
    meta.to_csv(out / f"driams_{site}_meta.csv.gz", index=False, compression="gzip")
    if "species" in meta.columns:
        print("most common species:"); print(meta["species"].value_counts().head(10).to_string())
    for name in (spec_path.name, f"driams_{site}_meta.csv.gz"):
        shutil.copy2(out / name, DRIVE_OUT / name)
    print(f"saved to {DRIVE_OUT}")
    return {"rows_kept": int(len(meta)), "spectra_ok": int(ok.sum()), "rows_without_spectrum": n_missing,
            "duplicate_rows_dropped": n_dup, "label_tables": [str(p.relative_to(raw)) for p in tables],
            "columns": list(meta.columns), "max_stored_value": vmax, "fp16_tiny_fraction": tiny_frac,
            "negative_values": n_neg, "binned_files": n_files, "files_without_label_row": len(orphans),
            "matched_by": matched_by, "csv_headers": csv_headers, "case_like_columns": case_like,
            "id_columns": id_report, "processed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

SUMMARY = {}
''')

md(r'''
## Step 3 · DRIAMS-B (3.7 GB): the test run

Check the printout: a `binned_6000` folder and an `id` folder with `*_clean.csv` tables, most label rows matched to
a spectrum file (and few files left without a label row), `spectra parsed OK` equal to the number kept, and a short
species list. If anything looks wrong, stop and fix it before step 4.
''')

code(r'''
precheck("B", TOKEN)
raw_B, sha_B = stream_extract("B", TOKEN)
SUMMARY["B"] = build_site("B", raw_B, check_fp16=True) | {"sha256": sha_B, "dryad_file_id": FILES["B"]["id"]}
shutil.rmtree(raw_B)
''')

md(r'''
## Step 4 · DRIAMS-A (86.2 GB): the training data

Gets a fresh token first (tokens last 10 hours). Leave the tab open; Colab may disconnect an idle free session.
If it stops part-way, just run this cell again: it starts over cleanly.
''')

code(r'''
TOKEN = get_token()
precheck("A", TOKEN)
raw_A, sha_A = stream_extract("A", TOKEN)
SUMMARY["A"] = build_site("A", raw_A) | {"sha256": sha_A, "dryad_file_id": FILES["A"]["id"]}
shutil.rmtree(raw_A)
''')

code(r'''
# Step 5 - manifest (the SpecAMR code checks these SHA-256 values before it reports any result).
# Sites processed in this session replace their old entry; sites not re-run here (e.g. DRIAMS-A) are kept.
mpath = DRIVE_OUT / "manifest.json"
sites = json.loads(mpath.read_text()).get("sites", {}) if mpath.exists() else {}
for s in SUMMARY:
    sites[s] = SUMMARY[s] | {"sha256_expected": FILES[s]["sha256"],
                             "sha256_verified": SUMMARY[s]["sha256"] == FILES[s]["sha256"]}
manifest = {
    "source": "DRIAMS, Dryad doi:10.5061/dryad.bzkh1899q (version 383184)",
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "n_bins": N_BINS, "scale": SCALE, "dtype": "float16", "sites": sites,
}
mpath.write_text(json.dumps(manifest, indent=2))
print("sites in manifest:", {s: v["sha256_verified"] for s, v in sites.items()})
for p in sorted(DRIVE_OUT.iterdir()):
    print(f"{p.name:28s} {p.stat().st_size / 1e9:6.2f} GB")
''')

md(r'''
## Step 6 · Case and patient numbers for data processed by an older version of this notebook

Older versions read only the `*_clean.csv` label tables. The DRIAMS authors keep case and patient numbers in
separate `id/{year}_strat.csv` files. This step streams the archive again but keeps only the `id/` folder and
stops as soon as tar has passed it, then adds those columns to the metadata already on Drive (spectra are not
touched). It skips a site whose manifest entry already has `id_columns`, or whose CSV files were all listed
when it was processed and had no case or patient columns (DRIAMS-B after the 2026-12-05 re-run).

For DRIAMS-A the time depends on where `id/` sits in the 86 GB archive: anything from a few minutes to the
full 1–2 hours.
''')

code(r'''
# Step 6 - add case/patient numbers to sites processed before this step existed
FORCE = False                     # True = redo even if the manifest says it was done
mpath = DRIVE_OUT / "manifest.json"
man = json.loads(mpath.read_text())
for SITE in ("B", "A"):
    entry = man["sites"].get(SITE)
    if entry is None:
        print(f"DRIAMS-{SITE}: not in manifest.json, skipped"); continue
    if "id_columns" in entry and not FORCE:
        print(f"DRIAMS-{SITE}: already done: {entry['id_columns']}"); continue
    if entry.get("csv_headers") is not None and not entry.get("case_like_columns") and not FORCE:
        print(f"DRIAMS-{SITE}: skipped, all {len(entry['csv_headers'])} CSV file(s) in its archive were checked "
              "when it was processed and none has case or patient columns"); continue
    TOKEN = get_token()
    precheck(SITE, TOKEN)
    raw_ids = fetch_id_folder(SITE, TOKEN)
    print("id/ folder:"); show_tree(raw_ids, depth=4)
    meta_name = f"driams_{SITE}_meta.csv.gz"
    meta = pd.read_csv(DRIVE_OUT / meta_name, dtype=str, low_memory=False)
    if FORCE:
        meta = meta.drop(columns=entry.get("id_columns", {}).get("columns", []), errors="ignore")
    tables = [raw_ids / t for t in entry.get("label_tables", [])] or list(raw_ids.rglob("*_clean.csv"))
    meta2, rep = merge_id_columns(meta, raw_ids, tables)
    if len(meta2) != len(meta) or not (meta2["row"].to_numpy() == meta["row"].to_numpy()).all():
        raise RuntimeError("Row order changed while merging; nothing was saved.")
    if rep["columns"]:
        meta2.to_csv(WORK / meta_name, index=False, compression="gzip")
        shutil.copy2(WORK / meta_name, DRIVE_OUT / meta_name)
        print(f"DRIAMS-{SITE}: saved {meta_name} with {rep['columns']}")
    else:
        print(f"DRIAMS-{SITE}: no case or patient numbers in the id folder; metadata unchanged")
    entry["id_columns"] = rep | {"processed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    mpath.write_text(json.dumps(man, indent=2))
    shutil.rmtree(raw_ids)
''')

md(r'''
## Step 7 · Optional: copy the data to Kaggle (to train there instead of Colab)

Copies `MyDrive/specamr_data/` straight from Google Drive into a **private** Kaggle dataset called
`specamr-data`, for `notebooks/02_run_experiments_kaggle.ipynb`. Nothing goes through your laptop. Running it
again uploads a new version of the same dataset (do that after step 6 changes the metadata).

This step needs neither the Dryad token nor steps 1–6; run step 0 first. Before running it:

1. kaggle.com → your profile picture → **Settings → API → Create New Token**. This downloads `kaggle.json`,
   which holds your `username` and `key`.
2. Colab Secrets (key icon): add `KAGGLE_USERNAME` and `KAGGLE_KEY` with those two values and switch on
   *Notebook access*. If Kaggle gave you a single API token instead, add it as `KAGGLE_API_TOKEN` (plus
   `KAGGLE_USERNAME`).
''')

code(r'''
# Step 7 - copy specamr_data from Google Drive to a private Kaggle dataset
from google.colab import drive, userdata
drive.mount("/content/drive")
KAGGLE_SLUG = "specamr-data"

def _secret(name):
    try:
        return userdata.get(name)
    except Exception:
        return None

for name in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
    if _secret(name):
        os.environ[name] = _secret(name)
user = os.environ.get("KAGGLE_USERNAME")
if not user or not (os.environ.get("KAGGLE_KEY") or os.environ.get("KAGGLE_API_TOKEN")):
    raise RuntimeError("Add KAGGLE_USERNAME and KAGGLE_KEY (from kaggle.json) in Colab Secrets and switch on "
                       "Notebook access for both.")
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "-U", "kaggle"], check=True)

stage = Path("/content/kaggle_upload")
shutil.rmtree(stage, ignore_errors=True)
stage.mkdir()
for f in ("driams_A_spectra.npy", "driams_A_meta.csv.gz", "driams_B_spectra.npy", "driams_B_meta.csv.gz",
          "manifest.json", "DRIAMS_README.md"):
    if (DRIVE_OUT / f).exists():
        shutil.copy2(DRIVE_OUT / f, stage / f)
print("uploading:", sorted(p.name for p in stage.iterdir()))
(stage / "dataset-metadata.json").write_text(json.dumps({
    "title": "SpecAMR data (DRIAMS A+B, binned_6000)", "id": f"{user}/{KAGGLE_SLUG}",
    "licenses": [{"name": "CC0-1.0"}]}))

def kaggle(*args):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    print((r.stdout + r.stderr)[-3000:])
    return r

r = kaggle("datasets", "create", "-p", str(stage))             # private unless --public is given
if r.returncode or "already" in (r.stdout + r.stderr).lower():
    r = kaggle("datasets", "version", "-p", str(stage), "-m", "update from Colab")
if r.returncode:
    raise RuntimeError("Kaggle upload failed (see the message above).")
print(f"Private dataset: https://www.kaggle.com/datasets/{user}/{KAGGLE_SLUG} "
      "(Kaggle takes a few minutes to process it before notebooks can use it)")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"colab": {"provenance": []},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, out_path)
print("wrote", out_path)
