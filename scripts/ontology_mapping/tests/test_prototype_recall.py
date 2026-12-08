import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import prototype_recall as PR  # noqa: E402


def test_ranks_and_rrf():
    S = {"a": np.array([[3.0, 2.0, 1.0]]), "b": np.array([[1.0, 2.0, 3.0]])}
    assert PR.ranks(S["a"]).tolist() == [[0, 1, 2]]
    S = PR.merged_scores(S, ["rrf:a+b", "z:a+b"])
    r = S["rrf:a+b"][0]
    assert np.isclose(r[1], 2 / 11) and np.isclose(r[0], 1 / 10 + 1 / 12) and r[0] == r[2]
    assert np.allclose(S["z:a+b"], 0)


class Fake(dict):
    dim = 2

    def __contains__(self, t):
        return True

    def vec(self, t):
        return np.array([1.0, 0.0]) if "soil" in t else np.array([0.0, 1.0])


def test_term_side_means_and_mix():
    variants = pd.DataFrame({"term_id": ["T1", "T1", "T2", "T2"], "variant": ["label", "label_syn"] * 2,
                             "text": ["soil", "soil; earth", "water", "water"]})
    rows = []
    for t, kws in (("T1", ["soil a", "soil b"]), ("T2", ["water a", "soil c"])):
        for k in kws:
            rows += [(t, "llm_kw", k, "both"), (t, "llm_kw_sb", k, "kw"), (t, "llm_kw_sb", k, "sb"),
                     (t, "label_llm_kw_parents", k, "both")]
    llm = pd.DataFrame(rows, columns=["term_id", "variant", "text", "block"])
    T = PR.term_side(variants, [(llm, "")], Fake(), ["T1", "T2"])
    m = T["llm_kw_sb_mean"][0][:, 0, :]
    assert np.allclose(m[0], [1, 0, 1, 0] / np.sqrt(2))               # both examples 'soil'
    assert np.allclose(m[1], np.array([1, 1, 1, 1]) / 2)              # one soil, one water: their mean
    A, ok = T["llm_kw_max"]
    assert A.shape == (2, 2, 4) and ok.all()
    mix = T["mix:label+llm_kw_sb_mean"][0][:, 0, :]
    assert np.allclose(np.linalg.norm(mix, axis=1), 1)
