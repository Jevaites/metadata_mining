import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import jev_agentic as A  # noqa: E402


class Ctx:
    @staticmethod
    def label(t):
        return {"A": "aquatic", "B": "marine", "C": "soil"}.get(t, t)


class Forest:
    ctx = Ctx()


class Search:
    def __init__(self):
        self.entries = {}

    @staticmethod
    def rel(e):
        return e.score

    @staticmethod
    def seen():
        return {"B": 0.8, "C": 0.2}


def entry(route, score):
    return SimpleNamespace(node=route[-1], route=tuple(route), score=score)


def test_probability_bands_and_verify_truth_table():
    assert [A.band(x) for x in (0.7, 0.5, 0.29)] == ["strongly supported", "unsettled", "weakly supported"]
    assert A.active_nodes(["A", "B"], {"A": 0.2, "B": 0.4}) == {"B"}
    assert A.active_nodes(["A", "B"], {"A": 0.2, "B": 0.1}) == {"A"}  # best fallback
    assert A.Memory("verify").hard_verify
    assert A.Memory("path_verify").asks_fit and not A.Memory("path_verify").hard_verify


def test_memory_carries_live_paths_and_bounded_prior_judgments():
    F, S = Forest(), Search()
    entries = [entry((A.ROOT, "A"), 0.8), entry((A.ROOT, "C"), 0.2)]
    m = A.Memory("history", max_observations=2)
    opts = [("marine", "B", None), ("soil", "C", None)]
    for _ in range(3):
        m.record("A", entries, F, opts, [0.8, 0.2])
    state = m.state(entries, S, F)
    assert state["current_hypotheses"][0]["ontology_path"] == ["aquatic"]
    assert len(state["prior_branch_judgments"]) == 2
    assert state["prior_branch_judgments"][0]["favored_option"] == "marine"


def test_verify_memory_records_rejection_and_final_candidates():
    F, S = Forest(), Search()
    entries = [entry((A.ROOT, "A"), 0.8)]
    m = A.Memory("verify")
    m.record("A", entries, F, [("marine", "B", None), ("soil", "C", None)], [0.6, 0.4],
             fit=0.2, rejected=True)
    assert m.diagnostics()["rejected"] == 1
    assert m.state(entries, S, F)["rejected_hypotheses"]
    assert m.final_state(["C", "B"], S, F)["leading_candidates_from_traversal"] == ["marine", "soil"]


def test_structured_instructions_make_memory_fallible_and_path_specific():
    got = A.instructions("Which branch?", {"paths": [["aquatic", "marine"]]})
    assert got["question"] == "Which branch?"
    assert got["ontology_paths_being_refined"] == [["aquatic", "marine"]]
    assert "fallible" in got["how_to_use_prior_judgments"]
    assert "revise" in A.final_instructions("Which term?")["how_to_use_navigation_memory"]
    q = A.fit_question("environmental feature", "marine", [["aquatic", "marine"]])
    assert q["type"] == "noul" and q["criteria"]["true"] != q["criteria"]["false"]


def test_redesign_keeps_only_ancestor_judgments_and_drops_choice_strength():
    F = Forest()
    m = A.Memory("path")
    assert m.context("A", [entry((A.ROOT, "A"), 0.8)], F) is None
    aquatic = [entry((A.ROOT, "A"), 0.8)]
    soil = [entry((A.ROOT, "C"), 0.6)]
    opts = [("marine", "B", None), ("soil", "C", None)]
    m.record("A", aquatic, F, opts, [0.8, 0.2])
    m.record("C", soil, F, opts, [0.1, 0.9])
    context = m.context("B", [entry((A.ROOT, "A", "B"), 0.7)], F)
    prior = context["path_contexts"][0]["prior_local_judgments"]
    assert prior == [{"locally_favored_option": "marine", "other_locally_plausible_options": ["soil"]}]
    assert "support" not in prior[0]
    got = A.instructions("Which branch?", context)
    assert "navigation_memory" not in str(got) and "path_local_context" in got


def test_candidate_specific_final_evidence_is_symmetric_and_structural():
    F, S = Forest(), Search()
    b = entry((A.ROOT, "A", "B"), 0.8); b.done = True
    c = entry((A.ROOT, "C"), 0.2); c.done = False
    S.entries = {"b": b, "c": c}
    m = A.Memory("path_final")
    for term in ("B", "C"):
        d = m.describe_candidate(None, term, S, F)
        assert set(d) == {"navigation evidence (fallible)"}
        assert d["navigation evidence (fallible)"]["ontology_paths"]
    assert m.candidate_evidence("B", S, F)["status"] == "completed candidate"
    assert m.candidate_evidence("C", S, F)["status"] == "visited during traversal"
    assert "navigation_memory" not in str(A.final_instructions("Which term?", candidate_specific=True))
