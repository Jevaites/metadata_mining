"""
Tests for experiments/jev_final_choice.py (a final Choice over a stored walk's candidates). No network: a scripted
client. Toy ontology of test_jev_open_topdown.py: environmental material -> water -> sea water, lake water;
-> soil -> garden soil. The material slot uses water, sea water and soil in other studies; lake water is unseen.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
import jev_final_choice as C  # noqa: E402
import jev_open_topdown as T  # noqa: E402
import jev_pilot as jp  # noqa: E402
from test_jev_open_topdown import EM, GS, LW, SO, SW, WA, args, forest, inputs, record  # noqa: E402
from test_jev_pilot import Scripted, run, write_jsonl  # noqa: E402


def walked():
    """A walk that ends at lake water, with sea water as the runner-up."""
    F = forest()
    client = Scripted(weights={"environmental material": 5, "water": 5, "lake water": 5, "sea water": 2})
    return F, run(T.ask(client, record(), F, args()))


def final_args(**kw):
    d = dict(state="plain", arms=list(C.ARMS), min_score=0.0, max_cands=20, seed=0, model="jev-test")
    d.update(kw)
    return SimpleNamespace(**d)


def test_lineage_is_one_is_a_chain_most_general_first():
    ctx = forest().ctx
    assert C.lineage(SW, ctx) == ["environmental material", "water"]
    assert C.lineage(EM, ctx) == []


def test_walk_candidates_hold_finished_terms_and_the_nodes_passed_through():
    F, rec = walked()
    ids, scores, unmatched = C.walk_candidates(rec, record(), F, 0.0, 20)
    s = dict(zip(ids, scores))
    assert unmatched == 0
    assert {LW, SW, WA} <= set(ids) and EM not in ids  # a root is never an answer
    assert s[WA] >= s[LW] >= s[SW] and scores == sorted(scores, reverse=True)
    assert abs(s[LW] - rec["terminals"][LW]) < 1e-3  # a finished term keeps its walk probability
    ids1, _, _ = C.walk_candidates(rec, record(), F, 0.0, 1)
    assert set(rec["terminals"]) <= set(ids1)  # the cap never drops a finished term
    ids2, _, _ = C.walk_candidates(rec, record(), F, 0.999, 20)
    assert set(ids2) == set(rec["terminals"]) and SO not in ids2  # min_score drops what did not finish


def test_one_request_four_arms():
    F, rec = walked()
    o = dict(record(), open5=[GS, LW])
    client = Scripted(weights={"garden soil": 50, "lake water": 5})
    out = run(C.ask(client, o, rec, F, final_args()))
    assert out["requests"] == 1 and out["questions"] == 4 and len(client.requests) == 1
    state, qs = client.requests[0]
    assert set(qs) == set(C.ARMS) and set(state) == {"sample_metadata"}
    assert "garden soil" not in qs["walk"]["criteria"] and "garden soil" in qs["union"]["criteria"]
    path_key = "broader terms in the ontology, most general first"
    assert qs["walk_path"]["criteria"]["sea water"][path_key] == "environmental material > water"
    assert path_key not in qs["walk"]["criteria"]["sea water"]
    picks = {a: C.pick_of(r) for a, r in out["arms"].items()}
    assert picks == {"walk": LW, "walk_path": LW, "union": GS, "union_path": GS}
    assert out["walk_pick"] == LW and out["rtc_pick"] == GS
    assert out["arms"]["union"]["walk_score"][-1] is None  # an added retrieve-then-choose term has no walk score


def test_similar_state_and_single_candidate():
    F, rec = walked()
    o = dict(record(), similar=[{"text": "title: lake", "term": "lake water"}])
    client = Scripted()
    run(C.ask(client, o, rec, F, final_args(state="similar", arms=["walk"])))
    assert "similar_samples_labelled_by_curators" in client.requests[0][0]
    one = dict(rec, trace=[], terminals={LW: 1.0})
    out = run(C.ask(Scripted(), record(), one, F, final_args(arms=["walk"])))
    assert out["questions"] == 0 and C.pick_of(out["arms"]["walk"]) == LW


def test_run_and_score(tmp_path):
    inp = tmp_path / "inputs.json"
    inp.write_text(json.dumps(dict(inputs(), open_roots=[T.UBERON_ROOT, EM, "ENVO_01000254"])))
    pilot = tmp_path / "pilot.jsonl"
    write_jsonl(pilot, [record(), dict(record(gold=SW), sample_id="S2", open5=[SW])])
    walk = tmp_path / "td.jsonl"
    T.main(["run", "--pilot", str(pilot), "--inputs", str(inp), "--fake", "--slots", "material", "--output", str(walk),
            "--cache", str(tmp_path / "c1.jsonl")])
    out = tmp_path / "final.jsonl"
    C.main(["run", "--pilot", str(pilot), "--inputs", str(inp), "--walk", f"material={walk}", "--slots", "material",
            "--fake", "--output", str(out), "--cache", str(tmp_path / "c2.jsonl")])
    recs = jp.read_jsonl(out)
    assert len(recs) == 2 and all(set(r["arms"]) == set(C.ARMS) for r in recs)
    acc = tmp_path / "acc"
    acc.mkdir()
    (acc / "synonym_candidates.tsv").write_text("term_a\tterm_b\n")
    (acc / "label_pairs.tsv").write_text("slot\tterm_a\tterm_b\tstudy_pairs\n")
    obo = tmp_path / "envo.obo"
    obo.write_text("[Term]\nid: ENVO:00000003\n")
    rep = tmp_path / "score.json"
    C.main(["score", "--pilot", str(pilot), "--inputs", str(inp), "--responses", str(out), "--acceptable_dir", str(acc),
            "--envo_obo", str(obo), "--output", str(rep)])
    res = json.loads(rep.read_text())["material"]
    assert res["all"]["n"] == 2 and res["unseen labels"]["n"] == 1  # lake water: no other study uses it
    assert res["all"]["prototype"]["wrong"] == 0.5 and res["all"]["prototype"]["exact"] == 0.5  # sea water
    assert res["all"]["retrieve-then-choose + similar"]["exact"] == 0.5  # S1: water is broader than lake water
    assert res["all"]["retrieve-then-choose + similar"]["broader"] == 0.5
    assert "gold among candidates" in res["all"]["plain:union"]
