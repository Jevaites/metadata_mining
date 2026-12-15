import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
import term_keywords as tk  # noqa: E402


def _sample(i):
    return {"keywords": [f"k{i}{j}" for j in range(5)], "sub-biome": f"origin {i}"}


def test_parse_v5_keeps_samples_of_unsampleable_targets():
    content = json.dumps({
        "A@@feature": {"sampleable": False, "reason": "microscopic", "samples": [_sample(i) for i in range(3)]},
        "B@@biome": {"sampleable": True, "reason": "broad but used", "samples": [_sample(i) for i in range(3)]},
        "C@@material": {"sampleable": False, "reason": "v4 style", "samples": []},
        "D@@material": {"sampleable": False, "reason": "too few", "samples": [_sample(0)]},
    })
    by_id, meta = tk.parse_output(content, ["A@@feature", "B@@biome", "C@@material", "D@@material"], 3)
    assert len(by_id["A@@feature"]) == 3 and meta["A@@feature"]["sampleable"] is False
    assert meta["B@@biome"]["sampleable"] is True
    assert by_id["C@@material"] == [] and meta["C@@material"]["sampleable"] is False
    assert "D@@material" not in by_id  # wrong count: retried


def test_gold_targets_unions_metalog_labels_and_jsonl_golds(tmp_path, monkeypatch):
    import pandas as pd
    import common
    S = pd.DataFrame({"biome": ["B1", ""], "feature": ["F1", "F2"], "material": ["M1", "M1"]})
    monkeypatch.setattr(common, "read_tsv", lambda p: S)
    p = tmp_path / "unseen.jsonl"
    p.write_text(json.dumps({"slot": "material", "gold": "M9"}) + "\n" + json.dumps({"slot": "x", "gold": "Z"}) + "\n")
    got = tk.gold_targets(SimpleNamespace(samples="ignored", gold_targets=[str(p)]))
    assert got == {("B1", "biome"), ("F1", "feature"), ("F2", "feature"), ("M1", "material"), ("M9", "material")}


def test_semantic_validation_rejects_shifted_labels_and_duplicate_sets():
    samples_a = [("contaminated water, river", "polluted river water") for _ in range(5)]
    samples_b = [("mesotrophic water, lake", "mesotrophic lake water") for _ in range(5)]
    parsed = {"SALIVA@@material": samples_a, "CONTAM@@material": samples_b, "MESO@@material": list(samples_b)}
    meta = {
        "SALIVA@@material": {"sampleable": True, "reason": "contaminated water: wrong target"},
        "CONTAM@@material": {"sampleable": True, "reason": "mesotrophic water: shifted target"},
        "MESO@@material": {"sampleable": True, "reason": "mesotrophic water: correct target"},
    }
    names = {"SALIVA": ["saliva material"], "CONTAM": ["contaminated water", "polluted water"],
             "MESO": ["mesotrophic water"]}
    errors = tk.remove_semantic_errors(parsed, meta, list(parsed), names)
    assert set(errors) == {"SALIVA@@material", "CONTAM@@material", "MESO@@material"}
    assert parsed == {} and meta == {}


def test_semantic_validation_accepts_exact_label_prefix():
    parsed = {"KNEE@@feature": [("knee joint, synovial fluid", "knee joint") for _ in range(5)]}
    meta = {"KNEE@@feature": {"sampleable": True,
                               "reason": "KNEE@@feature: material from knee joints is valid"}}
    assert tk.remove_semantic_errors(parsed, meta, list(parsed), {"KNEE": ["knee joint"]}) == {}


def test_semantic_validation_uses_distinctive_words_but_accepts_generic_labels():
    parsed = {
        "T1@@material": [("polluted river water", "river water") for _ in range(5)],
        "T2@@material": [("forest earth", "forest earth") for _ in range(5)],
    }
    meta = {
        "T1@@material": {"sampleable": True, "reason": "T1@@material: contaminated water is sampled"},
        "T2@@material": {"sampleable": True, "reason": "T2@@material: soils are routinely collected"},
    }
    errors = tk.semantic_errors(parsed, meta, list(parsed),
                                {"T1": ["saliva material"], "T2": ["soil", "regolith"]})
    assert set(errors) == {"T1@@material"}


def test_failed_targets_are_retried_one_per_request():
    targets = [("A", "feature"), ("B", "material"), ("C", "biome"), ("D", "feature")]
    chunks = tk.request_chunks(targets, {"B@@material", "D@@feature"}, 10)
    assert chunks == [[("B", "material")], [("D", "feature")], [("A", "feature"), ("C", "biome")]]
