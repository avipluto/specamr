"""SpecAMR live demo. Runs the trained ensemble on this computer's CPU and serves a page in the browser.

    python demo/app.py --pack path/to/demo      # the folder written by scripts/export_demo.py

Pick a held-out test isolate (or upload a DRIAMS binned_6000 .txt spectrum and name its species). The page
shows the spectrum, where the network's attention went, the calibrated probability of resistance for every
antibiotic modelled for that species, and the call at each operating point: S, R, or wait for standard AST.
Needs only the packages in requirements.txt. Not for clinical use.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from specamr.model import SpecAMRNet, SpeciesVocab  # noqa: E402

PAGE = Path(__file__).with_name("index.html")
MAX_UPLOAD = 2_000_000


def parse_binned(text: str, n_bins: int) -> np.ndarray:
    """A DRIAMS binned_6000 text file: the last number of every numeric line is one bin's intensity."""
    vals = []
    for line in text.splitlines():
        parts = line.replace(",", " ").split()
        if not parts:
            continue
        try:
            vals.append(float(parts[-1]))
        except ValueError:
            continue                                   # header line
    if len(vals) != n_bins:
        raise ValueError(f"expected {n_bins} bins (a DRIAMS binned_6000 file), found {len(vals)} numeric lines")
    x = np.asarray(vals, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("the spectrum contains values that are not finite numbers")
    return x


def decide(p: float, t_s: float, t_r: float) -> str:
    return "S" if p < t_s else ("R" if p > t_r else "wait")


class Demo:
    def __init__(self, pack: Path):
        pack = Path(pack)
        self.manifest = json.loads((pack / "manifest.json").read_text())
        m = self.manifest
        calib = json.loads((pack / "calibration.json").read_text())
        self.examples = json.loads((pack / "examples.json").read_text())
        self.spectra = np.load(pack / "examples.npz")["spectra"]
        self.vocab = SpeciesVocab.from_dict(m["vocab"])
        self.out_drugs = m["out_drugs"]
        self.models = []
        for seed in m["seeds"]:
            ck = torch.load(pack / "models" / f"seed{seed}.pt", map_location="cpu", weights_only=False)
            net = SpecAMRNet(len(ck["out_drugs"]), len(self.vocab), conditioning="film", head_mode="drug")
            net.load_state_dict(ck["state_dict"])
            net.eval()
            maps = calib[str(seed)]
            a = np.array([maps.get(d, [1.0, 0.0])[0] for d in ck["out_drugs"]])
            c = np.array([maps.get(d, [1.0, 0.0])[1] for d in ck["out_drugs"]])
            self.models.append((net, a, c))
        self.thresholds = {(t["species"], t["drug"], t["op"]): t
                           for t in json.loads((pack / "thresholds.json").read_text())}
        primary = {tuple(pp) for pp in m["primary_pairs"]}
        self.drugs_of: dict[str, list[str]] = {}
        for species, drug in m["pairs"]:
            self.drugs_of.setdefault(species, []).append(drug)
        for species, drugs in self.drugs_of.items():
            drugs.sort(key=lambda d: ((species, d) not in primary, d))
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ inference
    def species_encoding(self, species: str) -> str:
        if species in self.vocab.index:
            return "own embedding"
        if species.split()[0] in self.vocab.genus_index:
            return f"genus fallback ({species.split()[0]})"
        return "unknown species: no embedding"

    def predict(self, stored: np.ndarray, species: str) -> dict:
        """stored: one spectrum in the pack's storage units (intensity x data_scale), as in the training data."""
        m = self.manifest
        x = torch.from_numpy((np.asarray(stored, dtype=np.float64) / m["x_scale"]).astype(np.float32))[None]
        s = torch.from_numpy(self.vocab.encode([species]))
        probs, atts = [], []
        with self.lock, torch.no_grad():
            t0 = time.perf_counter()
            for net, a, c in self.models:
                logits, att = net(x, s, return_attention=True)
                probs.append(1.0 / (1.0 + np.exp(-(a * logits[0].double().numpy() + c))))
                atts.append(att[0].double().numpy())
            ms = (time.perf_counter() - t0) * 1000
        p_all, att = np.mean(probs, axis=0), np.mean(atts, axis=0)
        rows = []
        for drug in self.drugs_of.get(species, []):
            j = self.out_drugs.index(drug)
            calls = {}
            for op in m["operating_points"]:
                th = self.thresholds.get((species, drug, op))
                if th is None:
                    continue
                calls[op] = {**{k: th[k] for k in ("t_S", "t_R", "n_R_cal", "n_S_cal", "reportable_S",
                                                   "reportable_R", "n_R", "n_S", "VME", "VME_lo", "VME_hi",
                                                   "ME", "coverage", "NPV", "PPV")},
                             "call": decide(float(p_all[j]), th["t_S"], th["t_R"])}
            rows.append({"drug": drug, "primary": [species, drug] in m["primary_pairs"],
                         "p": float(p_all[j]), "p_seeds": [float(pr[j]) for pr in probs], "calls": calls})
        n_bins = m["n_bins"]
        L = len(att)
        centers = m["mz_start"] + m["bin_da"] * (np.arange(L) + 0.5) * n_bins / L
        return {"species": species, "encoding": self.species_encoding(species), "ms": ms,
                "n_seeds": len(self.models), "predictions": rows,
                "attention": {"mz": centers.round(1).tolist(), "weight": att.round(6).tolist()}}

    # ------------------------------------------------------------------ API payloads
    def info(self) -> dict:
        m = self.manifest
        return {k: m[k] for k in ("split", "model", "seeds", "smoke_test", "verified", "trained_on_gpu",
                                  "operating_points", "primary_pairs", "created_utc", "calibration")} | {
            "species": sorted(self.drugs_of), "torch": torch.__version__,
            "examples": [{k: e[k] for k in ("id", "code", "species", "year", "sampled_for", "labels")}
                         for e in self.examples]}

    def spectrum_payload(self, stored: np.ndarray) -> dict:
        m = self.manifest
        return {"mz_start": m["mz_start"], "bin_da": m["bin_da"],
                "intensity": [float(f"{v:.5g}") for v in np.asarray(stored, dtype=np.float64) / m["data_scale"]]}

    def example(self, i: int) -> dict:
        e = self.examples[i]
        stored = self.spectra[i].astype(np.float64)
        out = self.predict(stored, e["species"])
        out.update({"example": e, "spectrum": self.spectrum_payload(stored)})
        return out

    def upload(self, text: str, species: str) -> dict:
        m = self.manifest
        if species not in self.drugs_of:
            raise ValueError(f"no antibiotic is modelled for {species!r} in split {m['split']}")
        stored = parse_binned(text, m["n_bins"]) * m["data_scale"]
        out = self.predict(stored, species)
        out.update({"example": None, "spectrum": self.spectrum_payload(stored)})
        return out


def make_handler(demo: Demo):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path in ("/", "/index.html"):
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/info":
                    self._json(demo.info())
                elif url.path == "/api/example":
                    i = int(parse_qs(url.query).get("id", ["0"])[0])
                    if not 0 <= i < len(demo.examples):
                        raise ValueError("no such example")
                    self._json(demo.example(i))
                else:
                    self._json({"error": "not found"}, 404)
            except ValueError as err:
                self._json({"error": str(err)}, 400)

        def do_POST(self):
            url = urlparse(self.path)
            if url.path != "/api/predict":
                return self._json({"error": "not found"}, 404)
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_UPLOAD:
                return self._json({"error": "file too large for a binned_6000 spectrum"}, 413)
            species = parse_qs(url.query).get("species", [""])[0]
            try:
                self._json(demo.upload(self.rfile.read(n).decode("utf-8", errors="replace"), species))
            except ValueError as err:
                self._json({"error": str(err)}, 400)

        def log_message(self, *args):
            pass

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack", required=True, help="folder written by scripts/export_demo.py")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    demo = Demo(Path(args.pack))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(demo))
    url = f"http://127.0.0.1:{args.port}/"
    m = demo.manifest
    print(f"SpecAMR demo: split {m['split']}, seeds {m['seeds']}, {len(demo.examples)} test isolates"
          + ("   [SMOKE TEST PACK: toy model, not results]" if m["smoke_test"] else ""))
    print(f"open {url}   (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
