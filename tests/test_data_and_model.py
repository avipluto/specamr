import numpy as np
import torch

from specamr import data
from specamr.data import encode_label
from specamr.model import SpecAMRNet, SpeciesVocab
from specamr.splits import check_disjoint, first_per_case, make_split


def test_encode_label():
    assert encode_label("S") == 0 and encode_label("R") == 1 and encode_label("I") == 1
    assert np.isnan(encode_label("I", merge_intermediate=False))
    assert encode_label(" r ") == 1 and encode_label("R(1)") == 1
    assert np.isnan(encode_label("-")) and np.isnan(encode_label(np.nan)) and np.isnan(encode_label("pos"))


def test_load_detects_drugs_and_filters(toy_data_dir):
    ds = data.load(("A", "B"), toy_data_dir)
    assert ds.drugs == ["Oxacillin", "Ceftriaxone", "Ciprofloxacin"]
    assert ds.all_verified
    assert not ds.meta["species"].str.contains("MIX!").any()
    assert ds.info["dropped_bad_spectrum"] == 2
    assert ds.info["sites"]["A"]["group_column"] == "case_no"
    assert ds.info["sites"]["B"]["group_column"] is None
    x = ds.take([0, len(ds.meta) - 1])
    assert x.shape == (2, 6000) and x.dtype == np.float32


def test_unzipped_metadata_is_read(toy_data_dir, tmp_path):
    """Kaggle unzips driams_*_meta.csv.gz to driams_*_meta.csv on upload."""
    import gzip
    import shutil
    for f in toy_data_dir.iterdir():
        if f.name.endswith(".csv.gz"):
            with gzip.open(f, "rb") as src, open(tmp_path / f.name[:-3], "wb") as dst:
                shutil.copyfileobj(src, dst)
        else:
            shutil.copy2(f, tmp_path / f.name)
    a, b = data.load(("A", "B"), toy_data_dir), data.load(("A", "B"), tmp_path)
    assert len(a.meta) == len(b.meta) and a.drugs == b.drugs and np.array_equal(a.Y, b.Y, equal_nan=True)

    # what Kaggle actually did: a folder named driams_A_meta.csv holding the table (unpacked or still gzipped)
    for inner_name, packed in (("driams_A_meta.csv", False), ("data", True)):
        d = tmp_path / f"kaggle_{inner_name}"
        d.mkdir()
        for f in toy_data_dir.iterdir():
            if f.name.endswith(".csv.gz"):
                (d / f.name[:-3]).mkdir()
                if packed:
                    shutil.copy2(f, d / f.name[:-3] / inner_name)
                else:
                    with gzip.open(f, "rb") as src, open(d / f.name[:-3] / inner_name, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            else:
                shutil.copy2(f, d / f.name)
        c = data.load(("A", "B"), d)
        assert np.array_equal(a.Y, c.Y, equal_nan=True) and list(a.meta["case_id"]) == list(c.meta["case_id"])
        assert c.info["meta_files"]["A"].replace("\\", "/") == f"driams_A_meta.csv/{inner_name}"


def test_drug_spellings_are_merged_across_sites(toy_data_dir, tmp_path):
    import shutil
    import pandas as pd
    for f in toy_data_dir.iterdir():
        shutil.copy2(f, tmp_path / f.name)
    b = pd.read_csv(tmp_path / "driams_B_meta.csv.gz", dtype=str)
    b = b.rename(columns={"Ciprofloxacin": "ciprofloxacin", "Ceftriaxone": "Ceftriaxone "})
    b["Cotrimoxazol"] = "S"
    b.to_csv(tmp_path / "driams_B_meta.csv.gz", index=False, compression="gzip")
    a = pd.read_csv(tmp_path / "driams_A_meta.csv.gz", dtype=str)
    a["Cotrimoxazole"] = "R"
    a.to_csv(tmp_path / "driams_A_meta.csv.gz", index=False, compression="gzip")
    ds = data.load(("A", "B"), tmp_path)
    assert ds.drugs == ["Oxacillin", "Ceftriaxone", "Ciprofloxacin", "Cotrimoxazole"]
    assert ds.info["drug_renames"]["B"] == {"Ceftriaxone ": "Ceftriaxone", "ciprofloxacin": "Ciprofloxacin",
                                            "Cotrimoxazol": "Cotrimoxazole"}
    j = ds.drug_index("Cotrimoxazole")
    site = ds.meta["site"].to_numpy()
    assert (ds.Y[site == "B", j] == 0).all() and (ds.Y[site == "A", j] == 1).all()


def test_group_key():
    assert data.group_key("12345_2016_Escherichia coli") == "12345"
    assert data.group_key("C1_2_0") == "C1_2_0" and data.group_key(" 77 ") == "77"
    assert data.group_key("nan_2016_Escherichia coli") is None
    assert data.group_key(np.nan) is None and data.group_key("") is None


def test_fallback_groups():
    p = ["1", "1", None, None, None, "2", None]
    c = ["a", "b", "a", "z", None, "y", "y"]
    labels, via, amb = data._fallback_groups([p, c], ["patient", "case"])
    assert labels == ["patient:1", "patient:1", "patient:1", "case:z", None, "patient:2", "patient:2"]
    assert via == ["patient", "patient", "case", "case", "spectrum", "patient", "case"] and amb == 0
    # a case number shared by two patients neither merges them nor picks one of them
    labels, via, amb = data._fallback_groups([["1", "2", None], ["a", "a", "a"]], ["patient", "case"])
    assert labels == ["patient:1", "patient:2", "case:a"] and amb == 1


def test_patient_numbers_group_across_years(toy_data_dir, tmp_path):
    import shutil
    import pandas as pd
    for f in toy_data_dir.iterdir():
        shutil.copy2(f, tmp_path / f.name)
    a = pd.read_csv(tmp_path / "driams_A_meta.csv.gz", dtype=str)
    i = np.arange(len(a))
    owner = np.where(i % 8 == 3, i - 3, i)          # rows 8k (2015) and 8k+3 (2018) are one patient
    a["patient_no"] = [f"{o}_{y}_{s}" for o, y, s in zip(owner, a["year"], a["species"])]
    a.loc[i % 50 == 7, "patient_no"] = np.nan        # some rows without a number
    a.to_csv(tmp_path / "driams_A_meta.csv.gz", index=False, compression="gzip")

    ds = data.load(("A", "B"), tmp_path)
    si = ds.info["sites"]["A"]
    assert ds.info["group_by"] == "patient" and si["group_column"] == "patient_no"
    assert si["groups_in_several_years"] > 0 and si["fallback_columns"] == ["case_no"]
    # rows without a patient number join the patient of the other row with the same case number
    n_missing = int((i % 50 == 7).sum())
    assert si["rows_via"]["case"] == si["fallback_joined_first"] == n_missing and si["fallback_ambiguous"] == 0
    assert si["rows_with_group"] == si["rows"]
    assert not ds.meta["case_id"].str.startswith("A:case:").any()
    s2 = make_split(ds, "S2")
    assert any("dropped" in n for n in s2.notes)
    pre = np.concatenate([s2.train, s2.val, s2.cal])
    assert not np.isin(ds.meta["case_id"].to_numpy()[s2.test], ds.meta["case_id"].to_numpy()[pre]).any()
    for name in ("S1", "S2", "S3"):
        check_disjoint(ds, make_split(ds, name))

    assert data.load(("A",), tmp_path, group_by="case").info["sites"]["A"]["group_column"] == "case_no"
    by_spec = data.load(("A",), tmp_path, group_by="spectrum")
    assert by_spec.meta["case_id"].str.startswith("A:spec:").all()


def test_splits_are_disjoint_by_case(toy_data_dir):
    ds = data.load(("A", "B"), toy_data_dir)
    for name in ("S1", "S2", "S3"):
        sp = make_split(ds, name)
        check_disjoint(ds, sp)
    s2 = make_split(ds, "S2")
    assert (ds.meta["year"].to_numpy()[s2.test] == 2018).all()
    assert (ds.meta["year"].to_numpy()[s2.train] <= 2017).all()
    s3 = make_split(ds, "S3")
    assert (ds.meta["site"].to_numpy()[s3.test] == "B").all()
    s1 = make_split(ds, "S1")
    n = len(s1.train) + len(s1.val) + len(s1.cal) + len(s1.test)
    assert abs(len(s1.train) / n - 0.60) < 0.03


def test_first_per_case(toy_data_dir):
    ds = data.load(("A",), toy_data_dir)
    rows = np.arange(80)
    kept = first_per_case(ds, rows)
    assert len(set(ds.meta["case_id"].to_numpy()[kept])) == len(kept)
    assert len(kept) < len(rows)


def test_pair_selection(toy_data_dir):
    ds = data.load(("A",), toy_data_dir)
    pairs = data.select_pairs(ds, make_split(ds, "S1").train)
    got = set(zip(pairs.species, pairs.drug))
    assert ("Staphylococcus aureus", "Oxacillin") in got
    assert ("Escherichia coli", "Ceftriaxone") in got
    assert data.primary_pairs(ds) == [("Staphylococcus aureus", "Oxacillin"),
                                      ("Escherichia coli", "Ceftriaxone"),
                                      ("Klebsiella pneumoniae", "Ceftriaxone")]


def test_vocab_genus_fallback():
    v = SpeciesVocab.build(["Escherichia coli"] * 60 + ["Escherichia albertii"] * 3, min_count=50)
    a, b, c = v.encode(["Escherichia coli", "Escherichia albertii", "Unknownus rarus"])
    assert a == v.index["Escherichia coli"] and b == v.genus_index["Escherichia"] and c == v.unknown


def test_model_variants_forward():
    x = torch.randn(4, 6000)
    s = torch.tensor([0, 1, 2, 1])
    for cond in ("film", "none", "onehot"):
        for head in ("drug", "pair"):
            net = SpecAMRNet(5, n_species=3, conditioning=cond, head_mode=head)
            out, att = net(x, s, return_attention=True)
            assert out.shape == (4, 5) and att.shape[0] == 4
            assert torch.allclose(att.sum(1), torch.ones(4))


def test_film_starts_as_identity():
    torch.manual_seed(0)
    film = SpecAMRNet(2, 3, "film")
    plain = SpecAMRNet(2, 3, "none")
    plain.load_state_dict({k: v for k, v in film.state_dict().items() if k in plain.state_dict()})
    film.eval(); plain.eval()
    x = torch.randn(2, 6000)
    assert torch.allclose(film(x, torch.tensor([0, 2])), plain(x, torch.tensor([0, 2])), atol=1e-6)
