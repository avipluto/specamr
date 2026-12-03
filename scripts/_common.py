"""Shared helpers for the command-line scripts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from specamr import config, data  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-dir", type=Path, default=None, help="folder with driams_*_spectra.npy (default: data/)")
    p.add_argument("--results-dir", type=Path, default=None, help="where results go (default: results/)")
    p.add_argument("--no-merge-intermediate", action="store_true",
                   help="drop I labels instead of merging them with R (the paper's sensitivity analysis)")
    p.add_argument("--mmap", action="store_true", help="keep spectra on disk instead of loading them into RAM")
    return p


def apply_dirs(args) -> None:
    if args.data_dir:
        config.DATA_DIR = Path(args.data_dir)
    if args.results_dir:
        config.RESULTS_DIR = Path(args.results_dir)


def sites_for(split: str) -> tuple[str, ...]:
    return ("A", "B") if split == "S3" else ("A",)


def load_for(split: str, args):
    apply_dirs(args)
    return data.load(sites=sites_for(split), data_dir=config.DATA_DIR,
                     merge_intermediate=not args.no_merge_intermediate, in_memory=not args.mmap)


def model_suffix(args) -> str:
    return "_noI" if getattr(args, "no_merge_intermediate", False) else ""
