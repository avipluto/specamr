"""Training, prediction and fine-tuning for SpecAMR-style networks (Section IV-A/D, V-D)."""
from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import DriamsData, pair_rows
from .metrics import auprc


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-2
    patience: int = 10
    augment: bool = True
    amp: bool = True
    seed: int = 0
    device: str | None = None
    max_shift: int = 1           # bins
    scale_low: float = 0.9
    scale_high: float = 1.1
    noise_frac: float = 0.01     # noise SD as a fraction of each spectrum's SD
    freeze_batchnorm: bool = False
    verbose: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def pick_device(pref: str | None = None) -> torch.device:
    if pref:
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def input_scale(ds: DriamsData, rows, n: int = 4000, seed: int = 0) -> float:
    """One scalar (SD of training spectra) that every spectrum is divided by; keeps the spectrum's shape."""
    rows = np.asarray(rows)
    rng = np.random.default_rng(seed)
    sample = rng.choice(rows, size=min(n, len(rows)), replace=False)
    sd = float(ds.take(np.sort(sample)).std())
    return sd if sd > 0 else 1.0


def augment(x: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    """Random shift by up to +-max_shift bins (zero fill), intensity scaling, Gaussian noise (Section IV-A)."""
    B = x.shape[0]
    out = x.clone()
    if cfg.max_shift > 0:
        shifts = torch.randint(-cfg.max_shift, cfg.max_shift + 1, (B,), device=x.device)
        for s in range(-cfg.max_shift, cfg.max_shift + 1):
            sel = shifts == s
            if s == 0 or not bool(sel.any()):
                continue
            xs = x[sel]
            out[sel] = F.pad(xs[:, :-s], (s, 0)) if s > 0 else F.pad(xs[:, -s:], (0, -s))
    scale = torch.empty(B, 1, device=x.device).uniform_(cfg.scale_low, cfg.scale_high)
    out = out * scale
    if cfg.noise_frac > 0:
        out = out + torch.randn_like(out) * (cfg.noise_frac * out.std(dim=1, keepdim=True))
    return out


def _batches(n: int, batch_size: int, shuffle: bool, rng: np.random.Generator, drop_tiny: bool):
    order = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        chunk = order[start:start + batch_size]
        if drop_tiny and len(chunk) < 2:      # BatchNorm cannot train on one sample
            continue
        yield chunk


@torch.no_grad()
def predict(model, ds: DriamsData, rows, species_ids, x_scale: float, device=None, batch_size: int = 512) -> np.ndarray:
    """Logits [len(rows), n_outputs]. species_ids: embedding row of each of `rows`."""
    device = device or next(model.parameters()).device
    model.eval()
    rows, species_ids = np.asarray(rows), np.asarray(species_ids)
    out = []
    for start in range(0, len(rows), batch_size):
        r = rows[start:start + batch_size]
        x = torch.from_numpy(ds.take(r) / x_scale).to(device)
        s = torch.from_numpy(species_ids[start:start + batch_size]).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(model(x, s).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.n_outputs), dtype=np.float32)


def _val_score(logits, ds, val_rows, out_cols, eval_pairs) -> float:
    """Mean validation AUPRC over the modelled pairs that have both classes in validation."""
    pos = pd.Index(val_rows)
    scores = []
    for species, drug in eval_pairs:
        j = ds.drug_index(drug)
        if j not in out_cols:
            continue
        rows = pair_rows(ds, val_rows, species, drug)
        if rows.size == 0:
            continue
        y = ds.Y[rows, j]
        if y.min() == y.max():
            continue
        scores.append(auprc(y, logits[pos.get_indexer(rows), out_cols.index(j)]))
    return float(np.mean(scores)) if scores else float("nan")


def fit(model, ds: DriamsData, train_rows, val_rows, species_of_row: np.ndarray, out_cols: list[int],
        eval_pairs: list[tuple[str, str]], cfg: TrainConfig, x_scale: float, params=None):
    """Masked, class-weighted BCE (eq. 9) with AdamW, cosine decay and early stopping on validation AUPRC.

    species_of_row: embedding row for every dataset row (len = number of spectra).
    out_cols: columns of ds.Y that the model's outputs correspond to, in order.
    """
    device = pick_device(cfg.device)
    set_seed(cfg.seed)
    model.to(device)
    train_rows = np.asarray(train_rows)
    Ytr = ds.Y[np.ix_(train_rows, out_cols)]
    has_label = ~np.isnan(Ytr).all(axis=1)
    train_rows, Ytr = train_rows[has_label], Ytr[has_label]
    n_r = np.nansum(Ytr == 1, axis=0)
    n_s = np.nansum(Ytr == 0, axis=0)
    pos_weight = torch.tensor(np.where(n_r > 0, n_s / np.maximum(n_r, 1), 1.0), dtype=torch.float32, device=device)

    params = list(params) if params is not None else list(model.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(cfg.seed)
    val_rows = np.asarray(val_rows)
    val_species = species_of_row[val_rows]

    best, best_state, best_epoch, bad, history = -math.inf, None, -1, 0, []
    for epoch in range(cfg.epochs):
        model.train()
        if cfg.freeze_batchnorm:
            for m in model.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.eval()
        t0, total, count = time.time(), 0.0, 0
        for chunk in _batches(len(train_rows), cfg.batch_size, True, rng, drop_tiny=True):
            r = train_rows[chunk]
            order = np.argsort(r, kind="stable")           # sorted reads are faster on memory-mapped files
            r, y_np = r[order], Ytr[chunk][order]
            x = torch.from_numpy(ds.take(r) / x_scale).to(device, non_blocking=True)
            if cfg.augment:
                x = augment(x, cfg)
            s = torch.from_numpy(species_of_row[r]).to(device)
            y = torch.from_numpy(np.nan_to_num(y_np, nan=0.0)).to(device)
            mask = torch.from_numpy(~np.isnan(y_np)).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x, s)
            loss_all = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pos_weight, reduction="none")
            loss = (loss_all * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss) * len(r)
            count += len(r)
        sched.step()

        val_logits = predict(model, ds, val_rows, val_species, x_scale, device)
        score = _val_score(val_logits, ds, val_rows, out_cols, eval_pairs)
        history.append({"epoch": epoch, "train_loss": total / max(count, 1), "val_auprc": score,
                        "seconds": time.time() - t0})
        if cfg.verbose:
            print(f"    epoch {epoch:3d}  loss {total / max(count, 1):.4f}  val AUPRC {score:.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
        if np.isnan(score):
            score = -total / max(count, 1)                  # no usable validation pair: fall back to loss
        if score > best:
            best, best_epoch, bad = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"history": history, "best_epoch": best_epoch, "best_val": best,
                   "n_train": int(len(train_rows)), "pos_weight": pos_weight.cpu().tolist()}


def long_predictions(ds: DriamsData, rows, logits: np.ndarray, out_cols: list[int], pairs: pd.DataFrame,
                     part: str) -> pd.DataFrame:
    """One line per (spectrum, modelled pair) among `rows` that has a label: the format every result uses."""
    rows = np.asarray(rows)
    pos = pd.Index(rows)
    frames = []
    for species, drug in pairs[["species", "drug"]].itertuples(index=False):
        j = ds.drug_index(drug)
        if j not in out_cols:
            continue
        r = pair_rows(ds, rows, species, drug)
        if r.size == 0:
            continue
        frames.append(pd.DataFrame({
            "part": part, "row": r, "case_id": ds.meta["case_id"].to_numpy()[r], "species": species,
            "drug": drug, "y": ds.Y[r, j].astype(int), "logit": logits[pos.get_indexer(r), out_cols.index(j)],
        }))
    cols = ["part", "row", "case_id", "species", "drug", "y", "logit"]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
