import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import imagined_v5_tests as IT  # noqa: E402
import prototype_recall as PR  # noqa: E402


def test_gold_ranks_best_correct_term_and_absent_gold():
    S = np.array([[0.9, 0.5, 0.7, 0.1], [0.2, 0.3, 0.4, 0.5]])
    C = np.array([[False, True, True, False], [False, False, False, False]])
    assert IT.gold_ranks(S, C).tolist() == [1, 4]   # best correct (0.7) has one term above; no correct: len(answers)


def test_bootstrap_of_constant_and_zero_differences():
    units = np.array(["a", "a", "b", "c", "c", "d"])
    inv, W = IT.group_weights(units, 200)
    m, lo, hi = IT.boot_mean(np.full(6, 0.25), inv, W)
    assert np.isclose(m, 0.25) and np.isclose(lo, 0.25) and np.isclose(hi, 0.25)
    a = np.array([0, 3, 9, 30, 2, 60])
    assert IT.boot_diff(a, a, inv, W, 10) == (0.0, 0.0, 0.0)
    m, lo, hi = IT.boot_diff(np.zeros(6), np.full(6, 99), inv, W, 10)
    assert (m, lo, hi) == (1.0, 1.0, 1.0)


def test_pick_delta_uses_pilots_only():
    rec = lambda x: {f"r@{k}": x for k in IT.KS}  # noqa: E731
    res = {"gated|feature": {"recall": {"B|pen 0": rec(0.5), "B|pen 0.02": rec(0.6), "B|pen 0.05": rec(0.6)}},
           "random|feature": {"recall": {"B|pen 0": rec(0.5), "B|pen 0.02": rec(0.55), "B|pen 0.05": rec(0.55)}},
           "unseen|feature": {"recall": {"B|pen 0": rec(0.9), "B|pen 0.02": rec(0.1), "B|pen 0.05": rec(0.1)}}}
    assert IT.pick_delta(res, "B", [0, 0.02, 0.05], "feature") == 0.02   # tie with 0.05: the smaller delta


class Fake(dict):
    dim = 2

    def __contains__(self, t):
        return True

    def vec(self, t):
        return np.array([1.0, 0.0]) if "soil" in t else np.array([0.0, 1.0])


def test_n_part_mixes_and_default_mixes_are_built():
    variants = pd.DataFrame({"term_id": ["T1", "T1", "T2", "T2"], "variant": ["label", "label_syn"] * 2,
                             "text": ["soil", "soil", "water", "water"]})
    rows = []
    for sfx in ("", "_v5_feature", "_v5g_feature"):
        for t, k in (("T1", "water a"), ("T2", "soil b")):
            rows += [(t, f"llm_kw{sfx}", k, "both"), (t, f"llm_kw_sb{sfx}", k, "kw"), (t, f"llm_kw_sb{sfx}", k, "sb"),
                     (t, f"label_llm_kw_parents{sfx}", k, "both")]
    llm = pd.DataFrame(rows, columns=["term_id", "variant", "text", "block"])
    llms = [(llm[~llm.variant.str.contains("_v5")], ""), (llm[llm.variant.str.contains("_v5_")], "_v5_feature"),
            (llm[llm.variant.str.contains("_v5g_")], "_v5g_feature")]
    mixes = IT.default_mixes("feature")
    T = PR.term_side(variants, llms, Fake(), ["T1", "T2"], mixes=mixes)
    assert all(m in T for m in mixes)
    half = T["mix:label+label+llm_kw_sb_mean+llm_kw_sb_v5_feature_mean"][0][0, 0]   # T1: label soil, samples water
    assert np.allclose(half, [0.5, 0.5, 0.5, 0.5])   # 2 x soil label + 2 x water samples, normalised
    third = T["mix:label+llm_kw_sb_mean+llm_kw_sb_v5_feature_mean"][0][0, 0]
    assert np.allclose(third, np.array([1, 2, 1, 2]) / np.sqrt(10))
    assert all(PR.variant_applies_to_slot(m, "feature") for m in mixes[1:]) and PR.variant_applies_to_slot(mixes[0], "biome")


def test_not_sampleable_reads_the_slot_flag(tmp_path):
    p = tmp_path / "v.tsv"
    pd.DataFrame({"term_id": ["A", "A", "B", "C"], "variant": ["x"] * 4, "text": ["t"] * 4, "block": ["kw"] * 4,
                  "slot": ["feature", "material", "feature", "feature"],
                  "sampleable": ["False", "True", "True", ""], "reason": [""] * 4}).to_csv(p, sep="\t", index=False)
    assert IT.not_sampleable(p, "feature") == {"A"} and IT.not_sampleable(p, "material") == set()
