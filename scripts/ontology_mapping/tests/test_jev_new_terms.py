"""
Tests for experiments/jev_new_terms.py (Choices restricted to labels no other study used). No network.
Toy ontology of test_jev_open_topdown.py: environmental material -> water -> sea water, lake water; -> soil ->
garden soil. The material slot uses water, sea water and soil in other studies, so lake water and garden soil are new.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
import jev_final_choice as C  # noqa: E402
import jev_new_terms as N  # noqa: E402
import jev_open_topdown as T  # noqa: E402
import jev_pilot as jp  # noqa: E402
from test_jev_open_topdown import EM, GS, LW, SO, SW, WA, forest, inputs, record  # noqa: E402
from test_jev_pilot import Scripted, run, write_jsonl  # noqa: E402


def test_lexical_keeps_the_longest_match():
    terms = {"A": {"label": "sea water", "synonyms": []}, "B": {"label": "coastal sea water", "synonyms": ["inshore water"]},
             "C": {"label": "sea", "synonyms": []}, "D": {"label": "pond soil", "synonyms": []}, "E": {"label": "ox", "synonyms": []}}
    idx = N.phrase_index(terms, set(terms))
    assert "ox" not in idx  # phrases under 3 characters are left out
    assert N.lexical("Coastal sea-water from a pond; sea water too", idx) == ["B", "A"]
    assert N.lexical("Salt POND SOIL microbial communities", idx) == ["D"]
    assert N.lexical("inshore water", idx) == ["B"] and N.lexical("", idx) == []


def test_new_candidates_drop_seen_terms_and_keep_sources():
    ids, src = N.new_candidates([("walk", [SW, LW]), ("rtc", [LW, GS, None]), ("lexical", [GS, WA])], {SW, WA}, 10)
    assert ids == [LW, GS] and src == {LW: ["walk", "rtc"], GS: ["rtc", "lexical"]}
    assert N.new_candidates([("walk", [LW, GS])], set(), 1)[0] == [LW]


def row(final=SW):
    return dict(record(), new=[LW, GS], sources={LW: ["walk"], GS: ["lexical"]}, lexical=[LW], final_pick=final,
                seen_final=[final] if final in (SW, WA, SO) else [], walk_pick=LW, rtc_pick=WA)


def test_new_and_mix_questions():
    ctx = forest().ctx
    client = Scripted(weights={"sea water": 50, "lake water": 5})
    out = run(N.ask(client, row(), ctx, SimpleNamespace(state="plain", seed=0, model="jev-test")))
    state, qs = client.requests[0]
    assert len(client.requests) == 1 and set(qs) == {"new", "mix"} and set(state) == {"sample_metadata"}
    assert set(qs["new"]["criteria"]) == {"lake water", "garden soil"}
    assert set(qs["mix"]["criteria"]) == {"lake water", "garden soil", "sea water"}  # + the final Choice's seen pick
    assert "broader terms in the ontology, most general first" in qs["new"]["criteria"]["lake water"]
    assert N.pick(out["questions"]["new"]) == LW and N.pick(out["questions"]["mix"]) == SW
    out2 = run(N.ask(Scripted(), row(final=GS), ctx, SimpleNamespace(state="plain", seed=0, model="jev-test")))
    assert out2["questions"]["mix"]["cands"] == [LW, GS] and not out2["final_is_seen"]  # a new final pick adds nothing


def test_build_run_and_score(tmp_path):
    fu = tmp_path / "followups"
    res = fu / "results"
    res.mkdir(parents=True)
    inp = dict(inputs(), open_roots=[T.UBERON_ROOT, EM, "ENVO_01000254"])
    (fu / "inputs_gated_topdown_open.json").write_text(json.dumps(inp))
    (fu / "inputs_gated_open_similar.json").write_text(json.dumps(inp))
    o1 = dict(record(), text="water from a freshwater lake: lake water")
    o2 = dict(record(gold=SW), sample_id="S2", text="sea water")
    write_jsonl(fu / "gated_topdown_open.jsonl", [o1, o2])
    sim = [{"text": "title: lake", "term": "water"}]
    write_jsonl(fu / "gated_open_similar.jsonl", [dict(o, candidates=[{"term_id": t} for t in (WA, LW, GS)], similar=sim)
                                                   for o in (o1, o2)])
    write_jsonl(res / "gated_open_similar.jsonl", [{"slot": "material", "sample_id": s, "rerank": [0.6, 0.3, 0.1]}
                                                    for s in ("S1", "S2")])
    T.main(["run", "--pilot", str(fu / "gated_topdown_open.jsonl"), "--inputs", str(fu / "inputs_gated_topdown_open.json"),
            "--tree", "auto", "--slots", "material", "--fake", "--output", str(res / "gated_td_curated_root.jsonl"),
            "--cache", str(tmp_path / "c1.jsonl")])
    C.main(["run", "--pilot", str(fu / "gated_topdown_open.jsonl"), "--inputs", str(fu / "inputs_gated_topdown_open.json"),
            "--walk", f"material={res / 'gated_td_curated_root.jsonl'}", "--slots", "material", "--state", "similar",
            "--similar_pilot", str(fu / "gated_open_similar.jsonl"), "--fake", "--output", str(res / "gated_final_similar.jsonl"),
            "--cache", str(tmp_path / "c2.jsonl")])
    args = SimpleNamespace(set="gated", followups=str(fu), final_state="similar", curated=None, rtc=20, min_score=0.0,
                           walk_cands=20, max_cands=30, slots=["material"])
    rows, _ = N.build(args)
    r1 = [o for o in rows if o["sample_id"] == "S1"][0]
    assert r1["lexical"] == [WA, LW] and LW in r1["new"] and not {WA, SW, SO} & set(r1["new"])  # seen terms never
    out = tmp_path / "new.jsonl"
    N.main(["run", "--set", "gated", "--followups", str(fu), "--slots", "material", "--fake", "--output", str(out),
            "--cache", str(tmp_path / "c3.jsonl")])
    rep = tmp_path / "score.json"
    N.main(["score", "--set", "gated", "--followups", str(fu), "--responses", str(out), "--output", str(rep)])
    r = json.loads(rep.read_text())["material"]
    assert r["unseen labels"]["n"] == 1 and r["seen labels"]["n"] == 1
    assert r["unseen labels"]["plain: new only"]["picks a new term"] == 1.0
    assert r["seen labels"]["plain: new only"]["exact"] == 0.0  # sea water is seen: never among the new options
