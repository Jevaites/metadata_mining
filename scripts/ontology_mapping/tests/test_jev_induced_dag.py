import os
import sys
import json

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import jev_induced_dag as ID  # noqa: E402
import jev_pilot as jp  # noqa: E402


class FakeForest:
    def __init__(self):
        self.real = {"A": ["X"], "B": ["X"], "U": ["Y"], "X": [], "Y": []}

    def children(self, node, tr):
        if node == jp.ROOT:
            return list(tr["top"])
        if node in tr["virtual"]:
            return list(tr["virtual"][node])
        return [x for x in self.real.get(node, []) if x in tr["nodes"]]


def tree():
    return {"name": "semantic", "nodes": {"A", "B", "U", "X", "Y"}, "top": ["G"],
            "answers": {"A", "X", "Y"}, "virtual": {"G": ["C"], "C": ["A", "B", "U"]},
            "vbelow": {"G": {"A", "B", "U", "X", "Y"}, "C": {"A", "B", "U", "X", "Y"}}}


def test_induced_dag_preserves_all_parents_and_prunes_unrelated_branch():
    F, tr = FakeForest(), tree()
    got, d = ID.induce(F, tr, ["BAD", "X", "Y"], 2, "retrieved")
    assert got["nodes"] == {"A", "B", "X"}
    assert got["virtual"] == {"G": ["C"], "C": ["A", "B"]}
    assert got["answers"] == {"X"}
    assert F.children("A", got) == ["X"] and F.children("B", got) == ["X"]
    assert d["retrieved_answers"] == 1 and d["edges"] == 6


def test_k_counts_raw_retrieval_before_slot_filtering():
    F, tr = FakeForest(), tree()
    empty, _ = ID.induce(F, tr, ["BAD", "X"], 1, "retrieved")
    kept, _ = ID.induce(F, tr, ["BAD", "X"], 2, "retrieved")
    assert not empty["answers"]
    assert kept["answers"] == {"X"}


def test_closure_mode_makes_valid_ancestors_answers():
    got, d = ID.induce(FakeForest(), tree(), ["X"], 1, "closure")
    assert got["answers"] == {"A", "X"}
    assert d["answers"] == 2


def test_parse_k_supports_global_and_slot_values():
    assert ID.parse_k(["250"]) == {"biome": 250, "feature": 250, "material": 250}
    assert ID.parse_k(["biome=50", "feature=1000"]) == {"biome": 50, "feature": 1000}


def test_parse_k_rejects_typos_and_nonpositive_values():
    with pytest.raises(ValueError, match="unknown slot"):
        ID.parse_k(["featre=1000"])
    with pytest.raises(ValueError, match="positive"):
        ID.parse_k(["material=0"])


def test_score_outputs_uses_label_project_group_pairs(tmp_path):
    def jsonl(name, rows):
        p = tmp_path / name
        p.write_text("".join(json.dumps(x) + "\n" for x in rows))
        return str(p)

    pilot = jsonl("pilot.jsonl", [
        {"slot": "feature", "sample_id": "s1", "study": "st1", "gold": "A"},
        {"slot": "feature", "sample_id": "s2", "study": "st1", "gold": "A"},
        {"slot": "feature", "sample_id": "s3", "study": "st2", "gold": "B"},
    ])
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({"semantic_graph": {"answers": {"biome": [], "feature": ["A", "B", "X"],
                                                                    "material": []}}}))
    groups = tmp_path / "groups.tsv"
    groups.write_text("study_code\tproject_group\nst1\tg1\nst2\tg2\n")

    def rec(sid, correct, gold):
        cands = [gold, "X"]
        probs = [0.9, 0.1] if correct else [0.1, 0.9]
        return {"slot": "feature", "sample_id": sid, "gold_in_tree": True, "gold_scored": True,
                "cands": cands, "walk_pick": cands[probs.index(max(probs))],
                "final_plain": {"probs": probs}, "questions": 2, "usage": {"in": 100}}

    baseline = jsonl("base.jsonl", [rec("s1", True, "A"), rec("s2", False, "A"), rec("s3", False, "B")])
    induced = jsonl("induced.jsonl", [rec("s1", True, "A"), rec("s2", True, "A"), rec("s3", True, "B")])
    result = ID.score_outputs(pilot, str(inputs), baseline, {"induced": induced}, ["feature"], str(groups), reps=20)
    row = result["slots"]["feature"]
    assert row["n_pairs"] == 2
    assert row["runs"]["baseline"]["hit@1"] == 0.25  # mean(0.5 for pair A, 0 for pair B)
    assert row["runs"]["induced"]["hit@1"] == 1.0


def test_score_outputs_refuses_incomplete_runs(tmp_path):
    pilot = tmp_path / "pilot.jsonl"
    pilot.write_text(json.dumps({"slot": "feature", "sample_id": "s1", "study": "st1", "gold": "A"}) + "\n")
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({"semantic_graph": {"answers": {"biome": [], "feature": ["A"], "material": []}}}))
    groups = tmp_path / "groups.tsv"
    groups.write_text("study_code\tproject_group\nst1\tg1\n")
    baseline = tmp_path / "base.jsonl"
    baseline.write_text(json.dumps({"slot": "feature", "sample_id": "s1"}) + "\n")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError, match="missing induced=1"):
        ID.score_outputs(str(pilot), str(inputs), str(baseline), {"induced": str(empty)}, ["feature"], str(groups))


def test_score_outputs_limit_accepts_matching_partial_run(tmp_path):
    pilot = tmp_path / "pilot.jsonl"
    pilot.write_text("".join(json.dumps({"slot": "feature", "sample_id": f"s{i}", "study": f"st{i}",
                                         "gold": "A"}) + "\n" for i in (1, 2)))
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({"semantic_graph": {"answers": {"biome": [], "feature": ["A"], "material": []}}}))
    groups = tmp_path / "groups.tsv"
    groups.write_text("study_code\tproject_group\nst1\tg1\nst2\tg2\n")
    record = {"slot": "feature", "sample_id": "s1", "gold_in_tree": True, "gold_scored": True,
              "cands": ["A"], "walk_pick": "A", "final_plain": {"probs": [1.0]}, "questions": 1}
    baseline = tmp_path / "base.jsonl"
    baseline.write_text(json.dumps(record) + "\n")
    induced = tmp_path / "induced.jsonl"
    induced.write_text(json.dumps(record) + "\n")
    result = ID.score_outputs(str(pilot), str(inputs), str(baseline), {"induced": str(induced)}, ["feature"],
                              str(groups), reps=5, limit=1)
    assert result["slots"]["feature"]["n_samples"] == 1

