import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import jev_fusion as FU  # noqa: E402


def _rows(n=500, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        k = 5
        right = rng.integers(k)
        X = rng.normal(size=(k, 3))
        X[right, 0] += 2.0            # feature 0 points to the right candidate; 1 and 2 are noise
        ok = np.zeros(k, bool); ok[right] = True
        rows.append({"X": X, "ok": ok, "cands": list(range(k)), "group": f"g{i % 10}"})
    return rows


def test_conditional_logit_learns_the_signal_and_respects_keep():
    rows = _rows()
    w, mu, sd = FU.fit(rows, l2=1e-3)
    assert w[0] > 1.5 and abs(w[1]) < 0.5 and abs(w[2]) < 0.5
    top = np.mean([r["ok"][int(np.argmax(FU.predict((w, mu, sd), r)))] for r in _rows(seed=1)])
    assert top > 0.7                  # vs 0.2 by chance
    w2, _, _ = FU.fit(rows, l2=1e-3, keep=np.array([False, True, True]))
    assert w2[0] == 0.0               # a feature left out keeps weight 0


def test_cv_gives_one_distribution_per_row():
    rows = _rows(60)
    probs = FU.cv(rows, 1e-2, seeds=1)
    assert len(probs) == 60 and all(abs(p.sum() - 1) < 1e-6 and len(p) == 5 for p in probs)
