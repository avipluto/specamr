"""Where results are written and how they are read back. Every table is built only from these files."""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config


def pred_path(split: str, model: str, seed: int, results_dir: Path | None = None) -> Path:
    return Path(results_dir or config.RESULTS_DIR) / "preds" / split / model / f"seed{seed}.csv.gz"


def environment() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.node()}
    try:
        import torch
        env["torch"] = torch.__version__
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return env


def save_preds(df: pd.DataFrame, split: str, model: str, seed: int, meta: dict, results_dir: Path | None = None) -> Path:
    path = pred_path(split, model, seed, results_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip")
    sidecar = {"split": split, "model": model, "seed": seed, "n_rows": int(len(df)),
               "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "environment": environment(), **meta}
    path.with_name(f"seed{seed}.json").write_text(json.dumps(sidecar, indent=2, default=str))
    return path


def available_seeds(split: str, model: str, results_dir: Path | None = None) -> list[int]:
    d = Path(results_dir or config.RESULTS_DIR) / "preds" / split / model
    if not d.exists():
        return []
    return sorted(int(p.name[4:-7]) for p in d.glob("seed*.csv.gz"))


def load_preds(split: str, model: str, seeds=None, results_dir: Path | None = None) -> pd.DataFrame:
    seeds = available_seeds(split, model, results_dir) if seeds is None else list(seeds)
    frames = []
    for s in seeds:
        p = pred_path(split, model, s, results_dir)
        if p.exists():
            df = pd.read_csv(p)
            df["seed"] = s
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no predictions for {split}/{model} (seeds {seeds})")
    return pd.concat(frames, ignore_index=True)


def load_sidecars(split: str, model: str, results_dir: Path | None = None) -> list[dict]:
    d = Path(results_dir or config.RESULTS_DIR) / "preds" / split / model
    return [json.loads(p.read_text()) for p in sorted(d.glob("seed*.json"))] if d.exists() else []
