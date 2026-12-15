import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import review_misses as RM  # noqa: E402


def test_pick_misses_caps_slots_and_project_groups():
    rows = [{"slot": "feature", "group": f"g{i % 3}"} for i in range(20)] + [{"slot": "biome", "group": "g0"}] * 5
    got = RM.pick_misses(rows, per_slot=4, per_group=2, seed=0)
    feat = [r for r in got if r["slot"] == "feature"]
    assert len(feat) == 4 and max(sum(r["group"] == g for r in feat) for g in ("g0", "g1", "g2")) <= 2
    assert sum(r["slot"] == "biome" for r in got) == 2   # one project group, at most 2 of it


def test_shown_terms_mixes_model_top_k_and_gold_without_duplicates():
    r = {"cands": ["A", "B", "C", "D"], "p_plain": np.array([0.1, 0.5, 0.3, 0.1]), "gold": "C"}
    shown = dict(RM.shown_terms(r, 3, np.random.default_rng(0)))
    assert set(shown) == {"A", "B", "C"}
    assert shown["B"] == ["model_1"] and shown["C"] == ["gold", "model_2"] and shown["A"] == ["model_3"]
    r["gold"] = "Z"
    assert set(dict(RM.shown_terms(r, 2, np.random.default_rng(0)))) == {"B", "C", "Z"}
