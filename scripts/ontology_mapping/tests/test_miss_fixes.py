import asyncio
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import miss_fixes as M  # noqa: E402
import jev_questions as W  # noqa: E402


def test_norm_and_stated_terms():
    assert M.norm("Marine_biome (ENVO:00000447)") == "marine biome"
    table = {"ENVO_1": ("mangrove island", [], ""), "ENVO_2": ("bulk soil", ["soil, bulk"], ""),
             "ENVO_3": ("strait", [], ""), "UBERON_9": ("nasopharynx", [], "")}
    idx = M.name_index(table)
    allowed = {"ENVO_1", "ENVO_2", "ENVO_3"}
    f = {"isolation_source": "Bulk soil", "environment (feature)": "mangrove island", "title": "strait"}
    # the slot's annotation first, then isolation_source; other fields never; only allowed terms
    assert M.stated_terms(f, "feature", idx, allowed) == [("ENVO_1", "environment (feature)"),
                                                          ("ENVO_2", "isolation_source")]
    assert M.stated_terms({"env_local_scale": "ENVO:0000003 | x"}, "feature", idx, {"ENVO_0000003"}) == \
        [("ENVO_0000003", "env_local_scale")]
    assert M.stated_terms({"env_material": "nasopharynx"}, "material", idx, allowed) == []  # not allowed
    assert M.stated_terms({"env_biome": "mangrove island"}, "feature", idx, allowed) == []  # other slot's key


def test_states():
    s0 = W.state("title: x; study_title: Hospital study; environment (feature): hospital", slot="feature")
    s1 = M.annotated_state(s0, M.annotation(s0["sample_metadata"], "feature"), "feature")
    assert s1["env_local_scale_given_by_the_submitter"] == "hospital" and s1["sample_metadata"] == s0["sample_metadata"]
    assert M.annotated_state(s0, {}, "feature") is s0
    s2 = M.split_state(s0)
    assert s2["sample_metadata"] == {"title": "x", "environment (feature)": "hospital"}
    assert s2[M.STUDY_FIELD] == {"study_title": "Hospital study"}
    s3 = W.state("title: x", slot="feature")
    assert M.split_state(s3) is s3


def test_order_and_taxon():
    base = [2, 0, 1]
    o = M.ext_order(base, 3, 2, (0, "feature", "S1", "v2final"))
    assert sorted(o) == [0, 1, 2, 3, 4] and [i for i in o if i < 3] == base
    assert M.ext_order(base, 3, 0, (0,)) == base
    has = {"UBERON_1": 0.1, "UBERON_2": 0.5, "UBERON_3": None}
    assert M.taxon_drop(["UBERON_1", "UBERON_2", "UBERON_3"], 0.9, has) == {"UBERON_1"}
    assert M.taxon_drop(["UBERON_1"], 0.5, has) == set()  # unsettled host: keep
    assert M.taxon_drop(["UBERON_1"], None, has) == set()
    p = M.filtered([0.6, 0.4], ["UBERON_1", "ENVO_1"], {"UBERON_1"})
    assert np.allclose(p, [0, 1])
    assert np.allclose(M.filtered([0.6, 0.4], ["a", "b"], {"a", "b"}), [0.6, 0.4])
    lists = {"w30": ["UBERON_1", "ENVO_1"], "ext": ["UBERON_1", "ENVO_1", "ENVO_2"]}
    probs = {"base": [0.6, 0.4], "all": [0.5, 0.2, 0.3]}
    assert np.allclose(M.arm_probs(probs, "taxon", {"UBERON_1"}, lists), [0, 1])
    assert np.allclose(M.arm_probs(probs, "all", {"UBERON_1"}, lists), [0, 0.4, 0.6])
    assert np.allclose(M.arm_probs(probs, "base", {"UBERON_1"}, lists), [0.6, 0.4])


def test_ask_sample_with_fake_jev():
    """One sample-slot end to end with the keyword stand-in: every arm present, arms not asked equal base."""
    import jev_pilot as jp
    terms = {t: {"label": l, "synonyms": [], "definition": "", "parents": []} for t, l in
             [("ENVO_1", "beach"), ("ENVO_2", "sound"), ("ENVO_3", "mangrove island"), ("UBERON_1", "fin")]}
    ctx = SimpleNamespace(terms=terms, label=lambda t: terms[t]["label"])
    tr = {"answers": set(terms)}
    F = SimpleNamespace(ctx=ctx, semantic=True, tree=lambda *a: tr)
    R = SimpleNamespace(table={t: (v["label"], [], "a long definition " * 20) for t, v in terms.items()})
    R.index = M.name_index(R.table)
    o = {"slot": "feature", "sample_id": "S1", "study": "G", "study_code": "St", "gold": "ENVO_3",
         "text": "title: crab; environment (feature): mangrove island; study_title: Belize symbionts"}
    rec = {"arm": "base", "cands": ["ENVO_1", "ENVO_2", "UBERON_1"]}
    client = jp.FakeJev()
    out = asyncio.run(M.ask_sample(client, o, rec, F, R, {"feature": set(terms)}, SimpleNamespace(seed=0)))
    assert out["added"] == ["ENVO_3"] and out["lists"]["ext"][-1] == "ENVO_3"
    assert set(out["probs"]) >= {"base", "stated_state", "stated_cands", "stated", "defs", "split", "all"}
    assert len(out["probs"]["stated"]) == 4 and len(out["probs"]["base"]) == 3
    assert out["study_fields"] and out["cut_terms"] == 3 and out["nouls"]["host"] is not None
    assert set(out["nouls"]["has"]) == {"UBERON_1"}
    assert out["requests"] == 4  # base state, + annotation, split, split + annotation
