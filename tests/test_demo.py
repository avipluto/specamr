"""scripts/export_demo.py and demo/app.py on toy data: the live demo must reproduce the pipeline's own
ensemble probabilities and apply the saved thresholds. Nothing computed here is a result."""
import json
import subprocess
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))


def _run(script, *args, data_dir, results_dir):
    cmd = [sys.executable, str(ROOT / "scripts" / script), "--data-dir", str(data_dir),
           "--results-dir", str(results_dir), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, f"{script} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}"
    return res.stdout


@pytest.fixture(scope="module")
def pack(toy_data_dir, tmp_path_factory):
    results = tmp_path_factory.mktemp("demo_results")
    kw = dict(data_dir=toy_data_dir, results_dir=results)
    _run("run_specamr.py", "--split", "S1", "--variant", "full", "--seeds", "0", "1", "--epochs", "1",
         "--max-train", "400", "--no-amp", **kw)
    _run("run_risk.py", "--split", "S1", **kw)
    out = _run("export_demo.py", "--split", "S1", **kw)
    assert "SMOKE TEST" in out                          # toy packs are flagged, in the pack and on the page
    return results / "demo"


def test_pack_contents(pack):
    m = json.loads((pack / "manifest.json").read_text())
    assert m["seeds"] == [0, 1] and m["smoke_test"] is True
    assert sorted(p.name for p in (pack / "models").iterdir()) == ["seed0.pt", "seed1.pt"]
    ex = json.loads((pack / "examples.json").read_text())
    spectra = np.load(pack / "examples.npz")["spectra"]
    assert len(ex) == len(spectra) > 0 and spectra.shape[1] == 6000
    # random R and S isolates of each primary pair, each with its lab result
    for species, drug in m["primary_pairs"]:
        labs = [e["labels"].get(drug) for e in ex if e["species"] == species and "random" in e["sampled_for"]]
        assert "R" in labs and "S" in labs, (species, drug, labs)


def test_live_prediction_matches_pipeline(pack):
    from app import Demo
    demo = Demo(pack)
    th = {(t["species"], t["drug"], t["op"]): t for t in json.loads((pack / "thresholds.json").read_text())}
    checked = 0
    for e in demo.examples:
        res = demo.example(e["id"])
        assert len(res["attention"]["weight"]) == len(res["attention"]["mz"]) and \
            abs(sum(res["attention"]["weight"]) - 1) < 1e-4
        for row in res["predictions"]:
            if row["drug"] in e["pipeline_p"]:
                assert row["p"] == pytest.approx(e["pipeline_p"][row["drug"]], abs=1e-4), (e["code"], row["drug"])
                checked += 1
            for op, c in row["calls"].items():
                t = th[(e["species"], row["drug"], op)]
                want = "S" if row["p"] < t["t_S"] else "R" if row["p"] > t["t_R"] else "wait"
                assert c["call"] == want
    assert checked >= 10


def test_http_api_and_upload(pack):
    from app import Demo, make_handler
    demo = Demo(pack)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(demo))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"SpecAMR" in urllib.request.urlopen(base + "/").read()
        info = json.loads(urllib.request.urlopen(base + "/api/info").read())
        assert info["smoke_test"] and info["examples"]
        one = json.loads(urllib.request.urlopen(base + "/api/example?id=0").read())
        assert len(one["spectrum"]["intensity"]) == 6000

        # an uploaded DRIAMS binned_6000 file gives the same probabilities as the stored spectrum
        e = demo.examples[0]
        raw = demo.spectra[0].astype(np.float64) / demo.manifest["data_scale"]
        text = '"bin_index" "binned_intensity"\n' + "\n".join(f"{i} {v:.9g}" for i, v in enumerate(raw))
        req = urllib.request.Request(base + "/api/predict?species=" + urllib.request.quote(e["species"]),
                                     data=text.encode(), method="POST")
        up = json.loads(urllib.request.urlopen(req).read())
        assert [r["p"] for r in up["predictions"]] == pytest.approx([r["p"] for r in one["predictions"]], abs=1e-6)

        bad = urllib.request.Request(base + "/api/predict?species=Escherichia%20coli", data=b"1 2\n3 4\n",
                                     method="POST")
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(bad)
        assert err.value.code == 400
    finally:
        server.shutdown()
