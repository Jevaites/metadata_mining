"""
Tests for experiments/jev_walk_v2.py (the walk with eleven switchable changes). No network: a scripted client.

Toy ontology of test_jev_open_topdown.py, plus 'mud' (ENVO_00000009) under both water and soil (a DAG term):
  environmental material (root) -> water -> sea water, lake water, mud -> river mud
                                -> soil  -> garden soil, mud
                                         -> lake sediment (also part_of lake water)
The material slot uses water, sea water and soil in other studies; lake water, garden soil and mud are unseen.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
import jev_open_topdown as T  # noqa: E402
import jev_pilot as jp  # noqa: E402
import jev_walk_v2 as V  # noqa: E402
from test_jev_open_topdown import EM, GS, LW, SO, SW, WA, inputs, record  # noqa: E402
from test_jev_pilot import Scripted, run  # noqa: E402

MUD, RM, LS = "ENVO_00000009", "ENVO_00000010", "ENVO_00000011"


def toy(dag=True):
    inp = inputs()
    if dag:
        inp["terms"][MUD] = {"label": "mud", "synonyms": ["muck"], "definition": "wet soil", "parents": [WA, SO]}
        inp["terms"][RM] = {"label": "river mud", "synonyms": [], "definition": "mud of a river", "parents": [MUD]}
        inp["terms"][LS] = {"label": "lake sediment", "synonyms": [], "definition": "sediment of a lake",
                            "parents": [SO], "part_of": [LW]}
    return inp


def forest(dag=True, links="isa"):
    inp = toy(dag)
    return T.Forest(jp.Ctx(inp, SimpleNamespace(min_studies=1)), T.open_roots(inp["terms"]), links=links)


def rec(**kw):
    o = dict(record(), text_full="water from a freshwater lake; depth: 2 m; season: summer",
             similar=[{"text": "title: lake", "term": "lake water"}], retrieved=[LW, MUD, SW, WA, GS, SO], paper=None)
    o.update(kw)
    return o


def wargs(arm="base", **kw):
    d = dict(arm=arm, alpha=0.5, expand=3, calib=3, shortcuts=3, beam=3, finalists=3, max_cands=20, final=False,
             final_plain=False,
             model="jev-test", seed=0, budget=dict(V.BUDGET), budget_mult=1, checkpoints=[1], tree="auto",
             start="root", wide="split")
    d.update(kw)
    return SimpleNamespace(**d)


def walk(arm, weights, F=None, o=None, **kw):
    F = F or forest()
    client = Scripted(weights=weights)
    a = wargs(arm, **kw)
    r = run(V.ask(client, o or rec(), F, a, V.arm_config(arm)))
    return r, client


@pytest.fixture(autouse=True)
def auto_tree(monkeypatch):
    monkeypatch.setitem(V.TREES, "material", "auto")  # the toy has no curated layer


# ----------------------------------------------------------------------------- arms
def test_arm_configs():
    assert not any(V.arm_config("base").values()) and all(V.arm_config("full").values())
    assert [k for k, v in V.arm_config("+merge").items() if v] == ["merge"]
    assert [k for k, v in V.arm_config("-merge").items() if not v] == ["merge"]
    assert len(V.all_arms()) == 2 + 2 * len(V.COMPONENTS)
    with pytest.raises(SystemExit):
        V.arm_config("+nothing")


# ----------------------------------------------------------------------------- base == the stored walk
@pytest.mark.parametrize("dag", [False, True])
def test_base_reproduces_jev_open_topdown_exactly(dag):
    F = forest(dag)
    w = {"environmental material": 5, "water": 4, "soil": 3, "lake water": 5, "mud": 4, "sea water": 2}
    old_client = Scripted(weights=w)
    old = run(T.ask(old_client, record(), F, wargs()))
    new, new_client = walk("base", w, F=forest(dag), o=record())
    assert new_client.requests == old_client.requests  # identical payloads: the cache replays the stored walks
    assert {t: round(p, 6) for t, p in new["terminals"].items()} == old["terminals"]
    assert new["questions"] == old["questions"] and new["trace"] == old["trace"]
    assert new["walk_pick"] == max(old["terminals"], key=old["terminals"].get)


def test_base_reproduces_a_split_wide_node(monkeypatch):
    inp = inputs()
    for t, label in {"ENVO_00000007": "river water", "ENVO_00000008": "ground water"}.items():
        inp["terms"][t] = {"label": label, "synonyms": [], "definition": "", "parents": [WA]}
    F = T.Forest(jp.Ctx(inp, SimpleNamespace(min_studies=1)), T.open_roots(inp["terms"]))
    monkeypatch.setattr(jp, "MAX_OPTIONS", 3)
    w = {"environmental material": 5, "water": 5, "lake water": 5, "river water": 2}
    a, b = Scripted(weights=w), Scripted(weights=w)
    old = run(T.ask(a, record(), F, wargs(finalists=1)))
    new = run(V.ask(b, record(), F, wargs(finalists=1), V.arm_config("base")))
    assert a.requests == b.requests and {t: round(p, 6) for t, p in new["terminals"].items()} == old["terminals"]


# ----------------------------------------------------------------------------- sample side
def test_full_text_and_paper_go_in_the_state():
    o = rec(paper="Samples: lake water at 2 m.")
    _, c = walk("+full_text", {}, o=o)
    assert c.requests[0][0]["sample_metadata"]["depth"] == "2 m"
    assert "summary_of_the_study_publication" not in c.requests[0][0]
    _, c = walk("+paper", {}, o=o)
    assert c.requests[0][0]["summary_of_the_study_publication"] == "Samples: lake water at 2 m."
    assert "depth" not in c.requests[0][0]["sample_metadata"]
    _, c = walk("+paper", {}, o=rec(paper=None))  # a study without a paper: no field
    assert "summary_of_the_study_publication" not in c.requests[0][0]


# ----------------------------------------------------------------------------- ontology side
def test_parents_show_the_chain_and_the_other_direct_parents():
    F = forest()
    tr = F.tree("auto", "material", "own")
    opts = {x[1]: x[2] for x in V.node_options(F, WA, tr, rec(), V.arm_config("+parents"))}
    assert opts[SW]["broader terms in the ontology, most general first"] == "environmental material > water"
    mud = opts[MUD]
    assert "also a narrower term of" in mud and mud["also a narrower term of"] in ("soil", "water")
    base = {x[1]: x[2] for x in V.node_options(F, WA, tr, rec(), V.arm_config("base"))}
    assert "broader terms in the ontology, most general first" not in base[SW]


def test_lookahead_lists_the_narrower_terms_closest_to_the_sample():
    F = forest()
    tr = F.tree("auto", "material", "own")
    opts = {x[1]: x[2] for x in V.node_options(F, EM, tr, rec(), V.arm_config("+lookahead"))}
    assert opts[WA]["narrower terms closest to this sample"] == "lake water; mud; sea water"  # retrieved order
    assert opts[SO]["narrower terms closest to this sample"] == "mud; garden soil"
    assert "narrower terms closest to this sample" not in (opts[LW] if LW in opts else {})


# ----------------------------------------------------------------------------- scores
def test_average_uses_relative_steps_and_a_running_average():
    S = V.Search(V.arm_config("+average"), 0.5)
    root = S.entry((jp.ROOT,), False)
    a = S.add(root, (jp.ROOT, EM), False, 1.0)
    b = S.add(a, (jp.ROOT, EM, WA), False, 0.5)
    assert S.rel(a) == pytest.approx(1.0) and S.rel(b) == pytest.approx(0.75)
    c = S.add(b, (jp.ROOT, EM, WA, SW), True, 1.0, passed=())
    assert S.rel(c) == pytest.approx(0.875)  # depth does not decay a confident path
    p = V.step_scores([0.2, 0.1, 0.1], True)
    assert p[0] == 1.0 and p[1] == 0.5  # the best option of a wide, flat question still scores 1


def test_merge_asks_a_dag_term_once():
    w = {"environmental material": 50, "water": 4, "soil": 4, "mud": 5, "river mud": 1}
    under_mud = lambda c: sum("under 'mud'" in q["instructions"] for _, qs in c.requests for q in qs.values())
    _, c_off = walk("+bestfirst", w, expand=1, budget={"material": 12})
    cfg = dict(V.arm_config("+bestfirst"), merge=True)
    c_on = Scripted(weights=w)
    run(V.ask(c_on, rec(), forest(), wargs("x", expand=1, budget={"material": 12}), cfg))
    assert under_mud(c_off) == 2 and under_mud(c_on) == 1  # one path entry per parent vs one term entry
    S = V.Search(dict(V.arm_config("base"), merge=True), 0.5)
    root = S.entry((jp.ROOT,), False)
    wa, so = S.add(root, (jp.ROOT, EM, WA), False, 0.6), S.add(root, (jp.ROOT, EM, SO), False, 0.4)
    m1 = S.add(wa, (jp.ROOT, EM, WA, MUD), False, 0.5)
    m2 = S.add(so, (jp.ROOT, EM, SO, MUD), False, 0.5)
    assert m1 is m2 and S.rel(m1) == pytest.approx(0.6 * 0.5 + 0.4 * 0.5)  # product: the paths add up


def test_bestfirst_backtracks_to_a_branch_the_beam_would_drop():
    # one entry per round: root -> material -> water (0.6); water's children split its mass (~0.3 each), so soil
    # (0.4) is expanded next
    w = {"environmental material": 1000, "water": 6, "soil": 4, "sea water": 5, "lake water": 5}
    r, c = walk("+bestfirst", w, expand=1, budget={"material": 4})
    asked = [q["instructions"] for _, qs in c.requests for q in qs.values()]
    assert len(asked) == 4 and "under 'water'" in asked[2] and "under 'soil'" in asked[3]


def test_bestfirst_stops_once_the_budget_is_spent():
    # rounds are never cut to the remaining budget (smaller budgets stay prefixes): at most expand - 1 over
    r, c = walk("+bestfirst", {"environmental material": 50, "water": 5, "soil": 5}, budget={"material": 2})
    assert 2 <= r["questions"] <= 2 + 3 - 1


def test_checkpoints_are_prefixes_of_one_longer_run():
    w = {"environmental material": 50, "water": 6, "soil": 4, "sea water": 5, "lake water": 5, "mud": 3}
    long, _ = walk("+bestfirst", w, expand=1, budget={"material": 2}, budget_mult=3, checkpoints=[1, 2, 3])
    assert list(long["checkpoints"]) == ["1x", "2x", "3x"]
    for mult in (1, 2):
        short, _ = walk("+bestfirst", w, expand=1, budget={"material": 2}, budget_mult=mult, checkpoints=[1])
        cp = long["checkpoints"][f"{mult}x"]
        assert cp["terminals"] == short["terminals"] and cp["cands"] == short["cands"]
        assert cp["questions"] == short["questions"] == 2 * mult
    assert long["questions"] == long["checkpoints"]["3x"]["questions"] == 6
    beam, _ = walk("base", w, budget_mult=3, checkpoints=[1, 2, 3])
    assert "checkpoints" not in beam  # a beam has no budget


def test_calibration_offers_terms_from_elsewhere_and_lets_them_back_in():
    # beam 1: material, then water (0.55) over soil (0.45); under water, Jev prefers soil, offered from elsewhere
    w = {"environmental material": 50, "water": 55, "soil": 45, "sea water": 1, "lake water": 1, "mud": 1}
    cfg = dict(V.arm_config("+calibration"), average=True)
    client = Scripted(weights=w)
    r = run(V.ask(client, rec(), forest(), wargs("x", beam=1), cfg))
    qs = [q for _, rq in client.requests for q in rq.values()]
    under_water = next(q for q in qs if "'water'" in q["instructions"])
    assert "elsewhere" in under_water["instructions"] and "soil" in under_water["criteria"]
    assert under_water["criteria"]["soil"]["position"].startswith("elsewhere in the ontology")
    later = qs[qs.index(under_water) + 1:]
    assert later and "'soil'" in later[0]["instructions"]  # soil came back into the beam
    assert r["calib_shown"] >= 1
    plain = Scripted(weights=w)
    run(V.ask(plain, rec(), forest(), wargs("x", beam=1), dict(cfg, calibration=False)))
    assert not any("elsewhere" in q["instructions"] for _, rq in plain.requests for q in rq.values())


def test_calibration_never_offers_the_node_its_ancestors_or_its_subtree():
    F = forest()
    tr = F.tree("auto", "material", "own")
    S = V.Search(V.arm_config("+calibration"), 0.5)
    root = S.entry((jp.ROOT,), False)
    em = S.add(root, (jp.ROOT, EM), False, 1.0)
    for t in (WA, SO):
        S.add(em, (jp.ROOT, EM, t), False, 0.5)
    S.add(S.entries[((jp.ROOT, EM, WA), False)], (jp.ROOT, EM, WA, SW), True, 0.9)
    assert S.best_others(WA, F, tr, 3, set()) == [SO]  # not water, not sea water (below), not the root material


# ----------------------------------------------------------------------------- picking
def test_final_choice_uses_similar_samples_and_the_arms_option_style():
    w = {"environmental material": 5, "water": 5, "lake water": 5, "sea water": 3, "garden soil": 9}
    r, c = walk("+parents", w, final=True)
    state, qs = c.requests[-1]
    assert list(qs) == ["final"] and "similar_samples_labelled_by_curators" in state
    q = qs["final"]
    assert "Which term would" in q["instructions"]
    assert all("broader terms in the ontology, most general first" in (d or {}) for d in q["criteria"].values())
    assert len(r["final"]["probs"]) == len(r["cands"]) and set(r["terminals"]) <= set(r["cands"])


def test_backoff_climbs_until_the_mass_is_enough():
    ctx = forest().ctx
    answers = {WA, SW, LW, SO, GS, MUD}
    cands, probs = [SW, LW, SO], [0.4, 0.35, 0.25]
    assert V.backoff(cands, probs, 0, ctx.anc, answers) == SW
    assert V.backoff(cands, probs, 0.5, ctx.anc, answers) == WA  # sea + lake water = 0.75 under water
    assert V.backoff(cands, probs, 0.8, ctx.anc, answers) is None  # the root material is not an answer


# ----------------------------------------------------------------------------- score (end to end on the toy)
def test_score_reports_add_one_and_leave_one_out_effects(tmp_path, capsys):
    inp = inputs()
    inp["terms"][MUD] = {"label": "mud", "synonyms": [], "definition": "", "parents": [WA, SO]}
    (tmp_path / "inputs.json").write_text(json.dumps(inp))
    pilot = [dict(rec(), sample_id=f"S{i}", study=f"st{i % 3}", gold=[LW, SW][i % 2]) for i in range(6)]
    (tmp_path / "pilot.jsonl").write_text("\n".join(json.dumps(o) for o in pilot))

    def view(o, i, right, q):
        pick = o["gold"] if i < right else SO
        return {"walk_pick": pick, "cands": [pick, WA], "final": {"probs": [0.7, 0.3], "usage_in": 100},
                "gold_scored": True, "questions": q, "walk_tokens": 900}

    def out(arm, right, at_1x=None):
        lines = []
        for i, o in enumerate(pilot):
            r = dict(view(o, i, right, 15 if at_1x else 5), slot="material", sample_id=o["sample_id"], arm=arm,
                     usage={"in": 1000}, has_paper=i < 3)
            if at_1x is not None:
                r["checkpoints"] = {"1x": view(o, i, at_1x, 5), "3x": view(o, i, right, 15)}
            lines.append(json.dumps(r))
        (tmp_path / f"gated_v2_{arm}.jsonl").write_text("\n".join(lines))
        (tmp_path / f"random_v2_{arm}.jsonl").write_text("\n".join(lines[:2]))  # the sets overlap
    for arm, right, at_1x in (("base", 2, None), ("full", 5, 3), ("+merge", 3, None), ("-merge", 4, None)):
        out(arm, right, at_1x)
    (tmp_path / "random_pilot.jsonl").write_text("\n".join(json.dumps(o) for o in pilot[:2]))
    a = SimpleNamespace(pilots=[f"gated={tmp_path / 'pilot.jsonl'}", f"random={tmp_path / 'random_pilot.jsonl'}"],
                        inputs=str(tmp_path / "inputs.json"),
                        responses=[str(tmp_path / f"{st}_v2_{x}.jsonl") for x in ("base", "full", "+merge", "-merge")
                                   for st in ("gated", "random")],
                        curated=str(Path(V.HERE) / "curated_top_layer.tsv"), taus=[0.0, 0.5],
                        effect_metrics=["final exact tau=0", "walk exact"], print_subsets=["all"], reps=50,
                        acceptable_dir=None, envo_obo=None, output=str(tmp_path / "score.json"), holdout=None, unit=None,
                        lockbox="", project_groups=None, primary_arm="full")
    V.score(a)
    rep = json.loads((tmp_path / "score.json").read_text())
    row = rep["material"]["pooled"]["all"]
    assert rep["material"]["random"]["all"]["n"] == 2
    assert row["n"] == 6 and row["base"]["walk exact"] == pytest.approx(2 / 6, abs=1e-3)
    eff = row["effects"]["merge"]
    assert eff["add-one (+X - base)"]["walk exact"][0] == pytest.approx(1 / 6, abs=1e-3)
    assert eff["leave-one-out at 3x (full@3x - -X)"]["walk exact"][0] == pytest.approx(1 / 6, abs=1e-3)
    together = row["effects"]["all together"]
    assert together["full@3x - base"]["final exact tau=0"][0] == pytest.approx(0.5, abs=1e-3)
    assert together["full@1x - base"]["walk exact"][0] == pytest.approx(1 / 6, abs=1e-3)
    assert together["full@3x - full@1x (more budget)"]["walk exact"][0] == pytest.approx(2 / 6, abs=1e-3)
    assert row["full@1x"]["questions"] == 5 and row["full"]["questions"] == 15
    assert "with a paper" in rep["material"]["pooled"] and "gold 4+ questions deep" not in rep["material"]["pooled"]
    assert row["full"]["final exact, macro by label"] == pytest.approx((3 / 3 + 2 / 3) / 2, abs=1e-3)  # LW 3/3, SW 2/3
    out = capsys.readouterr().out
    assert "merge" in out and "primary comparisons" in out
    assert rep["primary"][0]["comparison"] == "full@3x - base"


# ----------------------------------------------------------------------------- the three added components
def test_shortcuts_let_jev_jump_to_a_deeper_term():
    r, c = walk("+shortcuts", {"environmental material": 5, "lake water": 50}, beam=1)
    q = list(c.requests[0][1].values())[0]  # the root question already offers the deep terms closest to the sample
    assert "lake water" in q["criteria"] and "mud" in q["criteria"] and "sea water" in q["criteria"]
    assert q["criteria"]["lake water"]["position"] == "a narrower term of 'environmental material', deeper than the other options"
    assert r["walk_pick"] == LW and r["questions"] == 1  # picked at the root: no walk through water
    base, _ = walk("base", {"environmental material": 5, "lake water": 50}, beam=1)
    assert base["questions"] > 1


def test_part_of_links_open_a_second_kind_of_dag_edge():
    F = forest(links="both")
    tr = F.tree("auto", "material", "own")
    cfg = V.arm_config("+part_of")
    opts = {x[1]: x[2] for x in V.node_options(F, LW, tr, rec(), cfg)}
    assert LS in opts and opts[LS]["part of"] == "lake water"  # lake sediment is part of lake water
    tr_isa = forest().tree("auto", "material", "own")
    assert not forest().children(LW, tr_isa)  # with is_a only, lake water is a leaf
    with pytest.raises(SystemExit):
        V.forests(inputs(), SimpleNamespace(curated=str(Path(V.HERE) / "curated_top_layer.tsv"), inputs="toy"), cfg)
    Fs = V.forests(toy(), SimpleNamespace(curated=str(Path(V.HERE) / "curated_top_layer.tsv"), inputs="toy"), cfg)
    assert Fs["material"].links == "both" and Fs["biome"].links == "isa"


def test_full_terms_replace_the_cut_text():
    F = forest()
    n = V.use_full_terms(F.ctx, {SW: (["seawater", "brine", "ocean water", "marine water"], "x" * 400)})
    assert n == 1
    tr = F.tree("auto", "material", "own")
    opts = {x[1]: x[2] for x in V.node_options(F, WA, tr, rec(), V.arm_config("base"))}
    assert opts[SW]["synonyms"] == "seawater; brine; ocean water; marine water" and len(opts[SW]["definition"]) == 400


def test_effect_pairs_compare_equal_budgets():
    met = {a: None for a in ("base", "full", "full@1x", "full@2x", "full@3x", "-merge", "-merge@1x", "-merge@2x",
                             "+bestfirst", "+bestfirst@1x", "+bestfirst@3x", "-bestfirst", "+merge")}
    kinds = {k: (x, y) for k, x, y in V.effect_pairs("merge", met)}
    assert kinds["leave-one-out at 2x (full@2x - -X@2x)"] == ("full@2x", "-merge@2x")
    assert not any("3x" in k for k in kinds)  # -merge was run up to 2x only
    kinds = {k: (x, y) for k, x, y in V.effect_pairs("bestfirst", met)}
    assert kinds["add-one at 1x (+X@1x - base)"] == ("+bestfirst@1x", "base")
    assert kinds["leave-one-out at 3x (full@3x - -X)"] == ("full@3x", "-bestfirst")  # the beam vs each budget


# ----------------------------------------------------------------------------- after the review (2026-12-01)
@pytest.mark.parametrize("average", [False, True])
def test_a_late_second_parent_reaches_what_was_already_expanded(average):
    cfg = dict(V.arm_config("+bestfirst"), merge=True, average=average)
    S = V.Search(cfg, 0.5)
    root = S.entry((jp.ROOT,), False)
    wa = S.add(root, (jp.ROOT, EM, WA), False, 0.6 if not average else 1.0)
    so = S.add(root, (jp.ROOT, EM, SO), False, 0.4 if not average else 0.2)
    mud = S.add(wa, (jp.ROOT, EM, WA, MUD), False, 0.5)
    mud.expanded = True
    river = S.add(mud, (jp.ROOT, EM, WA, MUD, RM), True, 1.0)
    before = S.rel(river)
    so_strong = S.add(root, (jp.ROOT, EM, SO), False, 0.4 if not average else 0.2)
    assert so_strong is so
    S.add(so, (jp.ROOT, EM, SO, MUD), False, 1.0 if average else 0.5)  # mud's second parent, after its expansion
    assert S.rel(river) > before  # the new evidence reached river mud
    if not average:
        assert S.rel(river) == pytest.approx((0.6 * 0.5 + 0.4 * 0.5) * 1.0)


def test_a_calibration_observation_reaches_the_children_of_an_expanded_entry():
    S = V.Search(dict(V.arm_config("+calibration"), average=True), 0.5)
    root = S.entry((jp.ROOT,), False)
    wa = S.add(root, (jp.ROOT, EM, WA), False, 0.2)
    wa.expanded = True
    sw = S.add(wa, (jp.ROOT, EM, WA, SW), True, 1.0)
    before = S.rel(sw)
    S.observe(WA, 1.0)  # Jev later prefers water when offered from elsewhere
    assert S.rel(sw) > before


def test_nodes_passed_without_a_question_do_not_change_the_score():
    S = V.Search(V.arm_config("+average"), 0.5)
    root = S.entry((jp.ROOT,), False)
    a = S.add(root, (jp.ROOT, EM), False, 0.5)
    b = S.add(root, (jp.ROOT, EM, WA, SW), True, 0.5, passed=(WA, SW))
    assert S.rel(a) == pytest.approx(S.rel(b))
    assert S.seen()[WA] == pytest.approx(S.rel(b))  # a passed node shares its entry's score


def test_two_final_choices_with_and_without_similar_samples():
    w = {"environmental material": 5, "water": 5, "lake water": 5, "sea water": 3}
    r, c = walk("base", w, final=True, final_plain=True)
    finals = [(st, q) for st, q in c.requests if "final" in q]
    assert len(finals) == 2
    assert "similar_samples_labelled_by_curators" in finals[0][0]
    assert "similar_samples_labelled_by_curators" not in finals[1][0]
    assert len(r["final"]["probs"]) == len(r["final_plain"]["probs"]) == len(r["cands"])
    r1, c1 = walk("base", w, final=True, final_plain=False)
    assert "final_plain" not in r1 and sum("final" in q for _, q in c1.requests) == 1


def test_ic_credit_and_holm():
    ctx = forest().ctx
    ic = V.ic_function(ctx, "material")
    assert V.ic_credit(SW, SW, ctx.anc, ic) == 1.0
    assert 0 < V.ic_credit(WA, SW, ctx.anc, ic) < 1  # broader: partial credit
    assert V.ic_credit(SO, SW, ctx.anc, ic) == 0 and V.ic_credit(None, SW, ctx.anc, ic) == 0
    assert list(V.holm(np.array([0.01, 0.04, 0.03]))) == pytest.approx([0.03, 0.06, 0.06])


def test_lockbox_keeps_only_untouched_project_groups(tmp_path):
    import gzip
    (tmp_path / "groups.tsv").write_text("sample_id\tstudy_code\tproject_group\n"
                                         "x\tA_2019\tA_2019\nx\tA_2020\tA_2019\nx\tB_2018\tB_2018\nx\tC_2021\tC_2021\n")
    with gzip.open(tmp_path / "train.tsv.gz", "wt") as h:
        h.write("sample_id\tstudy_code\tbiome\tfeature\tmaterial\n"
                "s1\tA_2019\tENVO_1\t\t\ns2\tA_2020\tENVO_1\tENVO_2\t\ns3\tB_2018\t\tENVO_2\tENVO_3\n"
                "s4\tC_2021\tENVO_1\t\tENVO_3\n")
    (tmp_path / "pilot.jsonl").write_text(json.dumps({"study": "A_2019", "slot": "biome", "sample_id": "s1"}) + "\n")
    out = tmp_path / "lockbox.tsv"
    V.lockbox(SimpleNamespace(pilots=[str(tmp_path / "pilot.jsonl")], samples=str(tmp_path / "train.tsv.gz"),
                              project_groups=str(tmp_path / "groups.tsv"), output=str(out)))
    lines = out.read_text().splitlines()
    assert [l.split("\t")[0] for l in lines[1:]] == ["B_2018", "C_2021"]  # A_2020 is a sister project of A_2019


# ----------------------------------------------------------------------------- the unseen-label set
def test_held_out_labels_leave_the_vocabulary_but_stay_ontology_terms():
    inp = toy()
    held = {"max_studies": 1, "labels": {"material": [SW]}}
    F = T.Forest(jp.Ctx(V.apply_holdout(inp, held), SimpleNamespace(min_studies=1)), T.open_roots(inp["terms"]))
    tr = F.tree("auto", "material", "own")
    assert SW not in F.ctx.vocab("material", "own")[0] and WA in F.ctx.vocab("material", "own")[0]
    assert SW in tr["answers"]  # still reachable
    opts = {x[1]: x[2] for x in V.node_options(F, EM, tr, rec(), V.arm_config("+lookahead"))}
    assert "sea water" in opts[WA]["narrower terms closest to this sample"]  # look-ahead still sees it
    assert inp["slots"]["material"][SW]  # the original inputs are untouched


def test_a_complete_output_is_not_rerun(tmp_path, monkeypatch):
    pilot = [rec(sample_id="S1"), rec(sample_id="S2")]
    (tmp_path / "pilot.jsonl").write_text("\n".join(json.dumps(o) for o in pilot))
    out = tmp_path / "gated_v2_base.jsonl"
    a = SimpleNamespace(arm="base", force=False, dry_run=False, output=str(out), budget_mult=3, checkpoints=[1, 2, 3],
                        budget_override=None, expand=3, alpha=0.5, calib=3, shortcuts=3, beam=3, finalists=3,
                        max_cands=30, final=True, final_plain=True, model="m", seed=0, holdout=None, papers=None)
    cfg = V.arm_config("base")
    assert not V.already_done(a, cfg, pilot)
    recs = [{"slot": "material", "sample_id": o["sample_id"], "arm": "base", "config": cfg, "settings": V.settings(a)}
            for o in pilot]
    out.write_text("\n".join(json.dumps(r) for r in recs))
    assert V.already_done(a, cfg, pilot)
    assert not V.already_done(SimpleNamespace(**{**vars(a), "max_cands": 20}), cfg, pilot)  # other settings: rerun
    assert not V.already_done(SimpleNamespace(**{**vars(a), "force": True}), cfg, pilot)
    out.write_text(json.dumps(recs[0]))
    assert not V.already_done(a, cfg, pilot)  # a sample is missing


def test_score_on_the_unseen_set_counts_label_study_pairs(tmp_path):
    inp = inputs()
    (tmp_path / "inputs.json").write_text(json.dumps(inp))
    (tmp_path / "held.json").write_text(json.dumps({"max_studies": 4, "labels": {"material": [WA, SW, SO]}}))
    # 5 samples: 3 of one (lake water? no: water) pair in study st0, 1 water in st1, 1 sea water in st2
    golds = [(WA, "st0"), (WA, "st0"), (WA, "st0"), (WA, "st1"), (SW, "st2")]
    pilot = [dict(rec(), sample_id=f"S{i}", study=st, gold=g) for i, (g, st) in enumerate(golds)]
    (tmp_path / "pilot.jsonl").write_text("\n".join(json.dumps(o) for o in pilot))
    for arm, right in (("base", {0, 1, 2}), ("full", {3, 4})):
        lines = [json.dumps({"slot": "material", "sample_id": o["sample_id"], "arm": arm,
                             "walk_pick": o["gold"] if i in right else LW, "cands": [o["gold"]],
                             "final": {"probs": [1.0]}, "final_plain": {"probs": [1.0]} if i in right else None,
                             "gold_scored": True, "questions": 5, "usage": {"in": 10}})
                 for i, o in enumerate(pilot)]
        (tmp_path / f"unseen_v2_{arm}.jsonl").write_text("\n".join(lines))
    a = SimpleNamespace(pilots=[f"unseen={tmp_path / 'pilot.jsonl'}"], inputs=str(tmp_path / "inputs.json"),
                        responses=[str(tmp_path / f"unseen_v2_{x}.jsonl") for x in ("base", "full")],
                        curated=str(Path(V.HERE) / "curated_top_layer.tsv"), taus=[0.0], print_subsets=["all"],
                        effect_metrics=["walk exact"], reps=50, acceptable_dir=None, envo_obo=None,
                        output=str(tmp_path / "s.json"), holdout=str(tmp_path / "held.json"), unit=None,
                        lockbox="", project_groups=None, primary_arm="full")
    V.score(a)
    row = json.loads((tmp_path / "s.json").read_text())["material"]["unseen"]["all"]
    assert row["unit"] == "pair" and row["n"] == 3 and row["studies"] == 3
    assert row["base"]["walk exact"] == pytest.approx(1 / 3, abs=1e-3)  # by samples it would be 3 / 5
    assert row["full"]["walk exact"] == pytest.approx(2 / 3, abs=1e-3)
    rep = json.loads((tmp_path / "s.json").read_text())
    # plain finals missing for some: no plain metric; material counts the other ontology's twin as right
    assert [p["metric"] for p in rep["primary"]] == ["final exact or twin"]
    assert rep["primary"][0]["unit"] == "label" and rep["primary"][0]["n"] == 2  # macro by label: water, sea water


def test_build_unseen_holds_labels_out_of_the_examples(tmp_path, monkeypatch):
    import pandas as pd
    import jev_baselines as jb
    inp = toy()
    # material usage: water used by 5 studies (seen), sea water by 2 (held out with max_studies 4), lake water by 1
    inp["slots"]["material"] = {WA: {f"w{i}": 1 for i in range(5)}, SW: {"sA": 3, "sB": 1}, LW: {"sC": 1}}
    (tmp_path / "inputs.json").write_text(json.dumps(inp))
    rows = ([("a1", "sA", SW), ("a2", "sA", SW), ("a3", "sA", SW), ("a4", "sA", SW), ("b1", "sB", SW), ("c1", "sC", LW),
             ("l1", "LOCK", SW)] + [(f"w{i}x", f"w{i}", WA) for i in range(5)])
    S = pd.DataFrame({"sample_id": [r[0] for r in rows], "study_code": [r[1] for r in rows], "biome": "", "feature": "",
                      "material": [r[2] for r in rows], "text": [f"text of {r[0]}" for r in rows]})
    rng = np.random.default_rng(0)
    X = rng.normal(size=(len(rows), 4))
    X[[r[2] == SW for r in rows]] += 5  # sea water samples look alike: their nearest neighbours are each other
    terms = pd.DataFrame({"term_id": list(inp["terms"])})
    Tr = SimpleNamespace(S=S, X=X, studies=S["study_code"].to_numpy(), vec=lambda ids: X[[list(S["sample_id"]).index(i) for i in ids]],
                         terms=terms, trow={t: i for i, t in enumerate(terms["term_id"])}, TM=rng.normal(size=(len(terms), 4)))
    monkeypatch.setattr(jb, "load_training", lambda args: Tr)
    (tmp_path / "terms.tsv").write_text("term_id\tlabel\n" + "".join(f"{t}\t{v['label']}\n" for t, v in inp["terms"].items()))
    (tmp_path / "info.txt").write_text(">a1\nsample_title=uncut a1 text\n")
    (tmp_path / "lock.tsv").write_text("study_code\tproject_group\tsamples\nLOCK\tLOCK\t1\n")
    a = SimpleNamespace(inputs=str(tmp_path / "inputs.json"), max_studies=4, per_pair=3, lockbox=str(tmp_path / "lock.tsv"),
                        project_groups=None,
                        ontology_terms=str(tmp_path / "terms.tsv"), sample_info=str(tmp_path / "info.txt"), retrieve=5,
                        seed=0, output=str(tmp_path / "unseen.jsonl"), heldout_out=str(tmp_path / "held.json"))
    V.build_unseen(a)
    out = jp.read_jsonl(tmp_path / "unseen.jsonl")
    held = json.loads((tmp_path / "held.json").read_text())
    assert set(held["labels"]["material"]) == {SW, LW}  # water (5 studies) stays seen
    per_study = {st: sum(o["study"] == st for o in out) for st in ("sA", "sB", "sC", "LOCK")}
    assert per_study == {"sA": 3, "sB": 1, "sC": 1, "LOCK": 0}  # <= 3 per pair, never a lockbox study
    for o in out:
        assert o["similar"] and all(x["term"] == "water" for x in o["similar"])  # never a held-out label as example
        assert o["retrieved"] and o["text_full"]
    a1 = [o for o in out if o["sample_id"] == "a1"]
    assert not a1 or a1[0]["text_full"] == "title: uncut a1 text"  # the uncut record when there is one


# ----------------------------------------------------------------------------- the development view (2nd review)
def test_dev_view_drops_the_lockbox_and_leaves_sister_studies_out():
    inp = {"terms": {}, "slots": {"material": {SW: {"A_2019": 2, "A_2020": 1, "LOCK": 5}, WA: {"LOCK": 3}}}}
    dev = V.dev_inputs(inp, {"LOCK"}, {"A_2019": "A", "A_2020": "A"})
    assert dev["slots"]["material"] == {SW: {"A": 3}}  # the lockbox's labels and counts are gone
    ctx = jp.Ctx(dev, SimpleNamespace(min_studies=1))
    assert SW not in ctx.vocab("material", "A")[0]  # a sample of A_2020 does not see A_2019's label (sister study)
    assert inp["slots"]["material"][WA] == {"LOCK": 3}  # the original is untouched


def test_examples_never_come_from_the_lockbox_the_own_group_or_a_held_out_label():
    import pandas as pd
    rows = [("t", "A_2019", SW), ("s1", "A_2020", WA), ("s2", "LOCK", WA), ("s3", "B", SW), ("s4", "C", WA), ("s5", "D", LW)]
    S = pd.DataFrame({"sample_id": [r[0] for r in rows], "study_code": [r[1] for r in rows], "biome": "", "feature": "",
                      "material": [r[2] for r in rows], "text": [f"text {r[0]}" for r in rows]})
    X = np.ones((len(rows), 3)) + np.arange(len(rows))[:, None] * 0.01
    Tr = SimpleNamespace(S=S, X=X, vec=lambda ids: X[[list(S["sample_id"]).index(i) for i in ids]])
    info = {t: {"label": v["label"]} for t, v in toy()["terms"].items()}
    ex = V.Examples(Tr, info, {"LOCK"}, {"A_2019": "A", "A_2020": "A"}, {"material": [SW]})
    got = ex("material", "t", ex.groups[0])
    assert {x["text"] for x in got} == {"text s4", "text s5"}  # not s1 (sister study), s2 (lockbox), s3 (held out)


def test_build_lockbox_uses_the_development_pool_and_the_same_held_out_labels(tmp_path, monkeypatch):
    import pandas as pd
    import jev_baselines as jb
    inp = toy()
    inp["slots"]["material"] = {WA: {f"w{i}": 1 for i in range(5)}, SW: {"sA": 1}}
    (tmp_path / "inputs.json").write_text(json.dumps(inp))
    rows = [("k1", "LOCK", SW), ("k2", "LOCK", WA), ("a1", "sA", SW)] + [(f"w{i}x", f"w{i}", WA) for i in range(5)]
    S = pd.DataFrame({"sample_id": [r[0] for r in rows], "study_code": [r[1] for r in rows], "biome": "", "feature": "",
                      "material": [r[2] for r in rows], "text": [f"text of {r[0]}" for r in rows]})
    rng = np.random.default_rng(1)
    X = rng.normal(size=(len(rows), 4))
    terms = pd.DataFrame({"term_id": list(inp["terms"])})
    Tr = SimpleNamespace(S=S, X=X, studies=S["study_code"].to_numpy(), terms=terms,
                         vec=lambda ids: X[[list(S["sample_id"]).index(i) for i in ids]],
                         trow={t: i for i, t in enumerate(terms["term_id"])}, TM=rng.normal(size=(len(terms), 4)))
    monkeypatch.setattr(jb, "load_training", lambda args: Tr)
    (tmp_path / "terms.tsv").write_text("term_id\tlabel\n" + "".join(f"{t}\t{v['label']}\n" for t, v in inp["terms"].items()))
    (tmp_path / "info.txt").write_text("")
    (tmp_path / "lock.tsv").write_text("study_code\tproject_group\tsamples\nLOCK\tLOCK\t2\n")
    (tmp_path / "held.json").write_text(json.dumps({"max_studies": 4, "labels": {"material": [SW]}}))
    V.build_lockbox(SimpleNamespace(inputs=str(tmp_path / "inputs.json"), holdout=str(tmp_path / "held.json"),
                                    lockbox=str(tmp_path / "lock.tsv"), project_groups=None, per_pair=3,
                                    ontology_terms=str(tmp_path / "terms.tsv"), sample_info=str(tmp_path / "info.txt"),
                                    retrieve=5, seed=0, output=str(tmp_path / "lockbox.jsonl")))
    out = jp.read_jsonl(tmp_path / "lockbox.jsonl")
    assert sorted(o["sample_id"] for o in out) == ["k1", "k2"]  # only lockbox samples
    for o in out:  # examples from development studies only, never the held-out sea water
        assert o["similar"] and all(x["text"].startswith("text of w") for x in o["similar"])


def test_a_changed_input_file_reruns_an_arm(tmp_path):
    pilot_file = tmp_path / "p.jsonl"
    pilot_file.write_text(json.dumps(rec(sample_id="S1")))
    out = tmp_path / "o.jsonl"
    a = SimpleNamespace(arm="base", force=False, dry_run=False, output=str(out), pilot=str(pilot_file),
                        inputs=None, holdout=None, papers=None, curated=None, ontology_terms=None, lockbox=None,
                        project_groups=None, budget_mult=3, checkpoints=[1], budget_override=None, expand=3, alpha=0.5,
                        calib=3, shortcuts=3, beam=3, finalists=3, max_cands=30, final=True, final_plain=True,
                        model="m", seed=0)
    cfg = V.arm_config("base")
    out.write_text(json.dumps({"slot": "material", "sample_id": "S1", "arm": "base", "config": cfg,
                               "settings": V.settings(a)}))
    assert V.already_done(a, cfg, [rec(sample_id="S1")])
    pilot_file.write_text(json.dumps(rec(sample_id="S1", text="changed in place")))
    V._MD5.clear()
    assert not V.already_done(a, cfg, [rec(sample_id="S1")])  # same name, new content: rerun
    assert set(V.settings(a)["md5"]["code"]) == set(V.CODE)


def _unseen_fixture(tmp_path):
    inp = inputs()
    (tmp_path / "inputs.json").write_text(json.dumps(inp))
    (tmp_path / "held.json").write_text(json.dumps({"max_studies": 4, "labels": {"material": [WA, SW, SO]}}))
    golds = [(WA, "st0"), (WA, "st0"), (WA, "st0"), (WA, "st1"), (SW, "st2")]
    pilot = [dict(rec(), sample_id=f"S{i}", study=st, gold=g) for i, (g, st) in enumerate(golds)]
    (tmp_path / "pilot.jsonl").write_text("\n".join(json.dumps(o) for o in pilot))
    for arm, right in (("base", {0, 1, 2}), ("full", {3, 4})):
        lines = [json.dumps({"slot": "material", "sample_id": o["sample_id"], "arm": arm,
                             "walk_pick": o["gold"] if i in right else LW, "cands": [o["gold"] if i in right else LW],
                             "final": {"probs": [1.0]}, "final_plain": {"probs": [1.0]},
                             "gold_scored": True, "questions": 5, "usage": {"in": 10}})
                 for i, o in enumerate(pilot)]
        (tmp_path / f"unseen_v2_{arm}.jsonl").write_text("\n".join(lines))
    # the slot graph: water is a valid material answer, sea water is not (a gold in the wrong slot)
    (tmp_path / "graph.json").write_text(json.dumps({"semantic_graph": {"answers": {"material": [WA, LW]}}}))
    return pilot


def test_score_with_a_slot_graph_scores_the_primary_family_on_valid_golds(tmp_path):
    _unseen_fixture(tmp_path)
    a = SimpleNamespace(pilots=[f"unseen={tmp_path / 'pilot.jsonl'}"], inputs=str(tmp_path / "inputs.json"),
                        responses=[str(tmp_path / f"unseen_v2_{x}.jsonl") for x in ("base", "full")],
                        curated=str(Path(V.HERE) / "curated_top_layer.tsv"), taus=[0.0], print_subsets=["all"],
                        effect_metrics=["walk exact"], reps=50, acceptable_dir=None, envo_obo=None,
                        output=str(tmp_path / "s.json"), holdout=str(tmp_path / "held.json"), unit=None,
                        lockbox="", project_groups=None, primary_arm="full", slot_graph=str(tmp_path / "graph.json"))
    V.score(a)
    rep = json.loads((tmp_path / "s.json").read_text())
    res = rep["material"]["unseen"]
    assert res["valid for the slot"]["n"] == 2 and res["not valid for the slot"]["n"] == 1  # pairs
    assert {p["subset"] for p in rep["primary"]} == {"valid for the slot"}
    assert all(p["n"] == 1 for p in rep["primary"])  # one valid label (water)


def test_compare_layers_pairs_the_same_samples(tmp_path, capsys):
    _unseen_fixture(tmp_path)
    inp = str(tmp_path / "inputs.json")
    a = SimpleNamespace(pilot=str(tmp_path / "pilot.jsonl"), arm="base", holdout=str(tmp_path / "held.json"),
                        lockbox="", project_groups=None, slot_graph=str(tmp_path / "graph.json"),
                        curated=str(Path(V.HERE) / "curated_top_layer.tsv"), slots=["material"], reps=50,
                        layer=[f"old={inp},{tmp_path / 'unseen_v2_base.jsonl'}"],
                        output=str(tmp_path / "c.json"))
    # the same arm name in both files: write the 'full' responses as a second base run
    second = tmp_path / "unseensem_v2_base.jsonl"
    second.write_text((tmp_path / "unseen_v2_full.jsonl").read_text().replace('"arm": "full"', '"arm": "base"'))
    a.layer.append(f"new={inp},{second}")
    empty = tmp_path / "other_v2_base.jsonl"  # a layer run on other slots only (e.g. slot guidance on material only)
    empty.write_text("")
    a.layer.append(f"elsewhere={inp},{empty}")
    V.compare_layers(a)
    rep = json.loads((tmp_path / "c.json").read_text())["material"]
    valid = rep["valid for the slot"]
    assert valid["n_pairs"] == 2 and valid["n_labels"] == 1 and rep["not valid for the slot"]["n_pairs"] == 1
    assert valid["old"]["final exact"] == pytest.approx(0.5) and valid["new"]["final exact"] == pytest.approx(0.5)
    assert valid["old"]["gold among candidates"] == pytest.approx(0.5)
    assert valid["differences"]["new - old"]["final exact, macro by label"][0] == pytest.approx(0.0)
    assert "elsewhere" not in valid  # not run on this slot: left out, the other layers still compared
    assert "valid for the slot" in capsys.readouterr().out


def test_twins_are_the_same_substance_in_two_ontologies():
    terms = {"ENVO_02000020": {"label": "blood material", "synonyms": []},
             "UBERON_0000178": {"label": "blood", "synonyms": []},
             "PO_0009007": {"label": "portion of plant tissue", "synonyms": []},
             "ENVO_X": {"label": "plant tissue material", "synonyms": []},
             "ENVO_00000040": {"label": "mouth", "synonyms": ["river mouth"]},
             "UBERON_0000165": {"label": "mouth", "synonyms": []},
             "ENVO_00002003": {"label": "fecal material", "synonyms": []}}
    assert V.is_twin("UBERON_0000178", "ENVO_02000020", terms) and V.is_twin("ENVO_02000020", "UBERON_0000178", terms)
    assert V.is_twin("PO_0009007", "ENVO_X", terms)
    assert not V.is_twin("UBERON_0000165", "ENVO_00000040", terms)  # neither is a '... material' term
    assert not V.is_twin("ENVO_02000020", "ENVO_02000020", terms)   # exact is not a twin
    assert not V.is_twin("UBERON_0000178", "ENVO_00002003", terms)


def test_slot_guidance_is_stated_and_referred_to_for_material_only():
    import jev_questions as W
    s = W.state("title: lake water", slot="material", guidance=True)
    assert W.GUIDANCE_FIELD in s and "ENVO" in s[W.GUIDANCE_FIELD]
    assert W.GUIDANCE_FIELD not in W.state("title: lake", slot="feature", guidance=True)
    assert W.GUIDANCE_FIELD not in W.state("title: lake water", slot="material")
    assert f"`{W.GUIDANCE_FIELD}`" in W.which_branch("material", "water", guided=True)
    assert f"`{W.GUIDANCE_FIELD}`" in W.which_term("material", guided=True)
    assert "`" not in W.which_branch("feature", "lake", guided=True) and "`" not in W.which_term("material")
    o = dict(rec(), slot="material", slot_guidance=True)
    assert W.GUIDANCE_FIELD in V.walk_state(o, V.arm_config("base"))


def test_a_run_with_failed_samples_exits_non_zero(monkeypatch):
    monkeypatch.setattr(V, "run", lambda args: ([{"sample_id": "S1"}], ["S2: TimeoutError"]))
    with pytest.raises(SystemExit):
        V.run_cli(SimpleNamespace(arm="full"))
    monkeypatch.setattr(V, "run", lambda args: ([{"sample_id": "S1"}], []))
    V.run_cli(SimpleNamespace(arm="full"))  # no failure: returns normally


class _TooLongForJev(Scripted):
    """Refuses a request as Jev does when it is longer than its context: here any request with more than `max_q`
    questions, or (always_long) any request at all."""

    def __init__(self, max_q=1, always_long=False, **kw):
        super().__init__(**kw)
        self.max_q, self.always_long, self.refused = max_q, always_long, 0

    async def system_one(self, state, questions, **kw):
        if self.always_long or len(questions) > self.max_q:
            self.refused += 1
            raise RuntimeError('400 {"detail":{"error_type":"max_tokens_exceeded"}}')
        return await super().system_one(state, questions, **kw)


def test_a_request_jev_finds_too_long_is_split_and_gives_the_same_walk():
    w = {"water": 0.6, "lake water": 0.9}
    ref, _ = walk("+bestfirst", w)  # the toy's best-first walk sends one request with two questions
    client = _TooLongForJev(max_q=1, weights=w)
    r = run(V.ask(client, rec(), forest(), wargs("+bestfirst"), V.arm_config("+bestfirst")))
    assert client.refused > 0 and all(len(q) == 1 for _, q in client.requests)
    assert r["walk_pick"] == ref["walk_pick"] and r["terminals"] == ref["terminals"]


def test_a_question_that_never_fits_fails_the_sample():
    with pytest.raises(V.TooLong):
        run(V.ask(_TooLongForJev(always_long=True), rec(), forest(), wargs("base"), V.arm_config("base")))


def test_a_question_jev_finds_too_long_is_split_into_chunks(monkeypatch):
    """Jev refuses every Choice with more than 2 options: the node's question is re-planned with a smaller budget
    (chunks), the finalists' question (3 options) is refused too, and the node keeps its chunks' answers."""
    from rerank_prompt import count_tokens

    class Narrow(_TooLongForJev):
        async def system_one(self, state, questions, **kw):
            if any(q["type"] == "choice" and len(q["criteria"]) > 2 for q in questions.values()):
                self.refused += 1
                raise RuntimeError("max_tokens_exceeded")
            return await Scripted.system_one(self, state, questions, **kw)
    w = {"water": 0.6, "soil": 0.5, "lake water": 0.9}
    ref, _ = walk("base", w)
    F, o = forest(), rec()
    tr = F.tree("auto", "material", o["study"])
    st = count_tokens(json.dumps(V.walk_state(o, V.arm_config("base"))))
    _, ch = V.plan_node(F, jp.ROOT, tr, o, V.arm_config("base"), st, (0, "x"))
    monkeypatch.setattr(T, "Q_BUDGET", int((st + count_tokens(json.dumps(ch[0][0]))) * 1.2))  # one shrink: chunks
    client = Narrow(weights=w)
    r = run(V.ask(client, o, F, wargs("base"), V.arm_config("base")))
    assert client.refused > 0
    assert all(len(q["criteria"]) <= 2 for _, qq in client.requests for q in qq.values())
    assert r["walk_pick"] == ref["walk_pick"]


def test_the_paper_subset_comes_from_the_arms_that_used_papers(tmp_path):
    """base never carries papers: a sample is "with a paper" when any arm (here full) had one for it."""
    _unseen_fixture(tmp_path)
    full = (tmp_path / "unseen_v2_full.jsonl").read_text().splitlines()
    full = [json.dumps(dict(json.loads(l), has_paper=(i < 2))) for i, l in enumerate(full)]
    (tmp_path / "unseen_v2_full.jsonl").write_text("\n".join(full))
    a = SimpleNamespace(pilots=[f"unseen={tmp_path / 'pilot.jsonl'}"], inputs=str(tmp_path / "inputs.json"),
                        responses=[str(tmp_path / f"unseen_v2_{x}.jsonl") for x in ("base", "full")],
                        curated=str(Path(V.HERE) / "curated_top_layer.tsv"), taus=[0.0], print_subsets=["all"],
                        effect_metrics=["walk exact"], reps=20, acceptable_dir=None, envo_obo=None,
                        output=str(tmp_path / "s.json"), holdout=str(tmp_path / "held.json"), unit="sample",
                        lockbox="", project_groups=None, primary_arm="full")
    V.score(a)
    res = json.loads((tmp_path / "s.json").read_text())["material"]["unseen"]
    assert res["with a paper"]["n"] == 2 and res["without a paper"]["n"] == 3


def test_rrf_and_final_lists():
    assert V.rrf(["a", "b", "c"], ["c", "d"]) == ["c", "a", "b", "d"]  # c: 1/13 + 1/11 beats a: 1/11
    rec = {"cands": ["a", "b", "c"]}
    o = {"retrieved": ["x", "c", "d", "notanswer"]}
    out = V.final_lists(rec, o, {"a", "b", "c", "d", "x"}, ["w2", "w30", "rrf3"])
    assert out["w2"] == ["a", "b"] and out["w30"] == ["a", "b", "c"]
    assert out["rrf3"] == ["c", "a", "x"]  # c in both lists first; then a and x (rank 1 in one list), first seen first
    with pytest.raises(SystemExit):
        V.final_lists(rec, o, set(), ["top10"])
