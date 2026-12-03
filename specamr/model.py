"""SpecAMR network (Section IV-B/C) and the variants used as baselines and ablations.

conditioning:
    "film"   - species embedding modulates every stage through FiLM (the full model)
    "none"   - no species input (ablation i; also the per-pair CNN and per-species networks)
    "onehot" - one-hot species vector concatenated to the pooled features (ablation ii)
head_mode:
    "drug"   - one shared head per antibiotic (the full model)
    "pair"   - one head per (species embedding entry, antibiotic) (ablation iv)
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpeciesVocab:
    """Maps species names to embedding rows; rare species fall back to their genus (eq. 7)."""

    UNKNOWN = "<unknown>"

    def __init__(self, species_rows: list[str], genus_rows: list[str], min_count: int):
        self.species_rows = species_rows
        self.genus_rows = genus_rows
        self.min_count = min_count
        self.index = {s: i for i, s in enumerate(species_rows)}
        off = len(species_rows)
        self.genus_index = {g: off + i for i, g in enumerate(genus_rows)}
        self.unknown = off + len(genus_rows)

    @classmethod
    def build(cls, train_species, min_count: int) -> "SpeciesVocab":
        counts = Counter(train_species)
        frequent = sorted(s for s, n in counts.items() if n >= min_count)
        genera = sorted({s.split()[0] for s in counts})
        return cls(frequent, genera, min_count)

    def __len__(self) -> int:
        return self.unknown + 1

    def encode(self, species) -> np.ndarray:
        out = np.empty(len(species), dtype=np.int64)
        for i, s in enumerate(species):
            if s in self.index:
                out[i] = self.index[s]
            else:
                out[i] = self.genus_index.get(str(s).split()[0], self.unknown)
        return out

    def to_dict(self) -> dict:
        return {"species_rows": self.species_rows, "genus_rows": self.genus_rows, "min_count": self.min_count}

    @classmethod
    def from_dict(cls, d: dict) -> "SpeciesVocab":
        return cls(d["species_rows"], d["genus_rows"], d["min_count"])


class FiLM(nn.Module):
    """h <- (1 + dgamma(e)) * h + beta(e); the linear map starts at zero (eq. 6)."""

    def __init__(self, emb_dim: int, channels: int):
        super().__init__()
        self.proj = nn.Linear(emb_dim, 2 * channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        dgamma, beta = self.proj(e).chunk(2, dim=-1)
        return (1 + dgamma.unsqueeze(-1)) * h + beta.unsqueeze(-1)


class ResBlock1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int, kernel: int = 5):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.skip = None
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.skip is None else self.skip(x)))


class AttentionPool(nn.Module):
    """a_j = softmax(w^T tanh(V h_j)), z = sum_j a_j h_j (eq. 8)."""

    def __init__(self, channels: int, hidden: int = 128):
        super().__init__()
        self.V = nn.Linear(channels, hidden)
        self.w = nn.Linear(hidden, 1, bias=False)

    def forward(self, h: torch.Tensor):
        hj = h.transpose(1, 2)                       # [B, L, C]
        a = torch.softmax(self.w(torch.tanh(self.V(hj))).squeeze(-1), dim=1)
        return torch.bmm(a.unsqueeze(1), hj).squeeze(1), a


class SpecAMRNet(nn.Module):
    def __init__(self, n_outputs: int, n_species: int = 1, conditioning: str = "film", head_mode: str = "drug",
                 channels=(32, 64, 128, 256), emb_dim: int = 32, blocks_per_stage: int = 2):
        super().__init__()
        if conditioning not in ("film", "none", "onehot"):
            raise ValueError(conditioning)
        if head_mode not in ("drug", "pair"):
            raise ValueError(head_mode)
        self.conditioning, self.head_mode = conditioning, head_mode
        self.n_outputs, self.n_species = n_outputs, n_species

        self.stem = nn.Sequential(nn.Conv1d(1, channels[0], 7, stride=2, padding=3, bias=False),
                                  nn.BatchNorm1d(channels[0]), nn.ReLU())
        stages, films, c_prev = [], [], channels[0]
        for c in channels:
            blocks = [ResBlock1d(c_prev, c, stride=2)] + [ResBlock1d(c, c, 1) for _ in range(blocks_per_stage - 1)]
            stages.append(nn.Sequential(*blocks))
            films.append(FiLM(emb_dim, c))
            c_prev = c
        self.stages = nn.ModuleList(stages)
        self.films = nn.ModuleList(films) if conditioning == "film" else None
        self.embedding = nn.Embedding(n_species, emb_dim) if conditioning == "film" else None
        self.pool = AttentionPool(c_prev)
        z_dim = c_prev + (n_species if conditioning == "onehot" else 0)
        n_heads = n_outputs * (n_species if head_mode == "pair" else 1)
        self.heads = nn.Linear(z_dim, n_heads)

    def forward(self, x: torch.Tensor, species: torch.Tensor | None = None, return_attention: bool = False):
        """x: [B, D] spectra; species: [B] embedding rows. Returns logits [B, n_outputs]."""
        h = self.stem(x.unsqueeze(1))
        e = self.embedding(species) if self.embedding is not None else None
        for l, stage in enumerate(self.stages):
            h = stage(h)
            if self.films is not None:
                h = self.films[l](h, e)
        z, a = self.pool(h)
        if self.conditioning == "onehot":
            z = torch.cat([z, F.one_hot(species, self.n_species).to(z.dtype)], dim=1)
        out = self.heads(z)
        if self.head_mode == "pair":
            out = out.view(-1, self.n_species, self.n_outputs)
            out = out[torch.arange(out.shape[0], device=out.device), species]
        return (out, a) if return_attention else out

    def finetune_parameters(self):
        """FiLM layers and heads: the only parameters updated when adapting to a new site (Section V-B)."""
        params = list(self.heads.parameters())
        if self.films is not None:
            params += list(self.films.parameters()) + list(self.embedding.parameters())
        return params
