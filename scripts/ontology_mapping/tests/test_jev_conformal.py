import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import jev_conformal as C  # noqa: E402


def row(probs, ok, nodes, anc):
    """nodes: [(depth, term, below mask)]; anc: {term: ancestors}."""
    ids = [t for _, t, _ in nodes]
    return {"p_sim": np.array(probs, float), "ok": np.array(ok, bool), "nodes": nodes,
            "below_mat": np.array([[a != b and a in anc.get(b, ()) for b in ids] for a in ids], bool)}


def test_qhat_finite_sample_level():
    s = np.arange(1, 11) / 10  # 10 scores
    assert C.qhat(s, 0.2) == 0.9  # ceil(11 * 0.8) / 10 = 0.9 -> 9th value
    assert C.qhat(s, 0.05) == np.inf  # level > 1: unreachable


def test_lac_set_keeps_top_when_empty():
    r = row([0.6, 0.3, 0.1], [False, True, False], [], {})
    assert C.lac_score(r, "p_sim") == 0.7
    assert C.lac_set(r, "p_sim", 0.75).tolist() == [True, True, False]
    assert C.lac_set(r, "p_sim", 0.1).tolist() == [True, False, False]


def test_node_pick_most_specific_with_mass():
    # candidates a, b (both under P), c (under Q); P, Q answer terms; a is the top candidate
    anc = {"a": {"P"}, "b": {"P"}, "c": {"Q"}}
    nodes = [(1, "a", np.array([True, False, False])), (1, "b", np.array([False, True, False])),
             (1, "c", np.array([False, False, True])), (0, "P", np.array([True, True, False])),
             (0, "Q", np.array([False, False, True]))]
    r = row([0.5, 0.3, 0.2], [True, False, False], nodes, anc)
    assert C.node_pick(r, "p_sim", 0.4) == "a"
    assert C.node_pick(r, "p_sim", 0.6) == "P"   # a alone is 0.5 < 0.6; P = a + b = 0.8
    assert C.node_pick(r, "p_sim", 0.9) is None  # no single term holds 0.9 -> abstain


def test_reviewer_rule_answers_a_set_across_branches():
    """Two unrelated candidates (0.8 / 0.2): lam 0 answers the top term, lam 2 the 2-term set {a, b}."""
    from types import SimpleNamespace
    anc = {"a": {"P"}, "b": {"Q"}}
    P = SimpleNamespace(anc=anc, ic={"biome": lambda t: {"a": 4.0, "b": 4.0, "P": 1.0, "Q": 1.0}[t]},
                        correct=lambda t, g: t == g, covers=lambda t, g: t == g or t in anc.get(g, ()))
    nodes = [(1, "a", np.array([True, False])), (1, "b", np.array([False, True])),
             (0, "P", np.array([True, False])), (0, "Q", np.array([False, True]))]
    r = row([0.8, 0.2], [False, True], nodes, anc)
    r.update(slot="biome", gold="b", cands=["a", "b"])
    curve = C.set_curve(r, "p_sim", 1.0, P, max_terms=3, discount=0.7)
    hi = list(C.LAMS).index(2.0)
    assert curve[0][3] == 1 and curve[hi][3] == 2       # lam 0: one term; lam 2: {a, b}
    assert curve[hi][1] == 1 and curve[hi][4] == 1       # the set covers and contains the gold
    assert abs(curve[hi][5] - 0.7) < 1e-9                # reviewer credit: d ** (2 - 1)
