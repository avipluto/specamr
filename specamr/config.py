"""Paths and fixed settings shared by every script."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Folder with driams_{A,B}_spectra.npy, driams_{A,B}_meta.csv.gz (or .csv) and manifest.json
# (made by notebooks/01_download_driams_colab.ipynb). On Colab, point this at the Drive folder:
#   os.environ["SPECAMR_DATA"] = "/content/drive/MyDrive/specamr_data"
DATA_DIR = Path(os.environ.get("SPECAMR_DATA", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("SPECAMR_RESULTS", ROOT / "results"))

N_BINS = 6000

# Primary endpoints of the paper (species, antibiotic).
PRIMARY_PAIRS = [
    ("Staphylococcus aureus", "Oxacillin"),
    ("Escherichia coli", "Ceftriaxone"),
    ("Klebsiella pneumoniae", "Ceftriaxone"),
]
PRIMARY_SHORT = {"Staphylococcus aureus": "SA", "Escherichia coli": "EC", "Klebsiella pneumoniae": "KP"}

# Pair selection (Section V-A): at least this many R and S isolates in the training part of the split.
MIN_RESISTANT = 100
MIN_SUSCEPTIBLE = 100

# Species with fewer training spectra than this share their genus embedding (eq. 7).
MIN_SPECIES_COUNT = 50

# Operating points (Table II).
OPERATING_POINTS = {
    "OP-S": {"alpha": 0.015, "delta_vme": 0.05, "beta": 0.03, "delta_me": 0.05},
    "OP-F": {"alpha": 0.075, "delta_vme": 0.025, "beta": 0.03, "delta_me": 0.05},
}

# Spectra that share a group never sit on both sides of a split, and the bootstrap resamples groups.
# "patient" uses the patient number when the data has it (falls back to the case number), "case" uses the
# case number, "spectrum" makes every spectrum its own group.
GROUP_BY = os.environ.get("SPECAMR_GROUP_BY", "patient")

SEEDS = [0, 1, 2, 3, 4]
SPLIT_SEED = 0  # the data split is fixed; model seeds vary
