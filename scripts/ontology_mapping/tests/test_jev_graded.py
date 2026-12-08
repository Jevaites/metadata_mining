import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import jev_graded as G  # noqa: E402


def test_pool_order_sources_and_caps():
    rec = {"cands": ["a", "b", "c"], "final_plain": {"probs": [0.2, 0.7, 0.1]}}
    o = {"retrieved": ["x", "a", "notvalid", "y"]}
    mates = [{"cands": ["m1", "b"], "final_plain": {"probs": [0.9, 0.1]}},
             {"cands": ["m1", "m2"], "final_plain": {"probs": [0.6, 0.4]}}]
    proto = {"label_llm_kw_parents": ["p1", "x"]}
    answers = {"a", "b", "c", "x", "y", "m1", "m2", "p1", "B_up", "A_up"}
    anc = {"b": {"B_up", "root"}, "a": {"A_up"}}
    pool, src = G.build_pool(rec, o, mates, proto, answers, anc)
    assert pool[:3] == ["a", "b", "c"]                       # walk first
    assert pool[3:5] == ["x", "y"]                           # retrieved (valid, new)
    assert "p1" in pool and src["x"] == ["retrieved", "prototype"]
    assert pool.index("m1") < pool.index("m2")              # mates by frequency
    assert src["B_up"] == ["broader"] and "root" not in pool  # ancestors: slot-valid only
    pool2, _ = G.build_pool(rec, o, mates, proto, answers, anc, max_pool=4)
    assert pool2 == ["a", "b", "c", "x"]


def test_questions_shape():
    q = G.relation_question("feature", "soil", {"definition": "d"}, {"broader_term": "x"})
    assert q["type"] == "choice" and list(q["criteria"]) == G.RELS
    assert q["instructions"]["term"] == "soil" and "nearby_terms_in_the_ontology" in q["instructions"]
    n = G.any_fits_question("material", ["a", "b"])
    assert n["type"] == "noul" and n["instructions"]["candidate_terms"] == "a; b"


def test_neighbours_prefer_pool_terms():
    ctx = SimpleNamespace(terms={"t": {"parents": ["p"]}, "p": {"parents": []}, "s1": {}, "s2": {}, "k": {}},
                          anc={"t": {"p"}, "p": set()}, label=lambda x: {"s1": "aa", "s2": "zz"}.get(x, x))
    kids = {"p": {"t", "s1", "s2"}, "t": {"k"}}
    nb = G.neighbours("t", ctx, {"t", "s1", "s2", "k"}, kids, pool=["s2"], n_sib=1)
    assert nb == {"broader_term": "p", "narrower_terms": "k", "sibling_terms": "zz"}


def test_credit_and_platt():
    P = SimpleNamespace(correct=lambda t, g: t == g, anc={"g": {"up"}})
    ic = lambda t: {"g": 4.0, "up": 2.0}.get(t, 1.0)  # noqa: E731
    assert G._credit(["g"], "g", P, ic) == (1.0, True, True)
    c, cov, ex = G._credit(["up", "z"], "g", P, ic)
    assert abs(c - 0.5 * 0.7) < 1e-9 and cov and not ex
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(2 * x - 1)))).astype(float)
    a, b = G._platt_fit(x, y)
    assert abs(a - 2) < 0.2 and abs(b + 1) < 0.2
