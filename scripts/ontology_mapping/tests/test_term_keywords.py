import json
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(os.path.dirname(HERE), "experiments")
sys.path.insert(0, EXP)
import term_keywords as K  # noqa: E402


def test_slot_qualified_variant_routing():
    import prototype_recall as P
    assert P.variant_applies_to_slot("llm_kw_sb_v4_feature_mean", "feature")
    assert not P.variant_applies_to_slot("llm_kw_sb_v4_feature_mean", "biome")
    assert P.variant_applies_to_slot("llm_kw_sb_v3_mean", "biome")


def test_v4_schema_enforces_keyword_count_and_bounded_sample_count():
    s = K.schema(["T@@feature"], n_examples=5, slot_specific=True)
    target = s["json_schema"]["schema"]["properties"]["T@@feature"]
    samples = target["properties"]["samples"]
    keywords = samples["items"]["properties"]["keywords"]
    assert samples["maxItems"] == 5
    assert keywords["minItems"] == 5 and keywords["maxItems"] == 8


def test_parse_v4_accepts_exact_samples_and_clean_abstention():
    good = {"sampleable": True, "reason": "collectable tissue", "samples": [
        {"keywords": ["host", "organ", "tissue", "biopsy", f"site {i}"], "sub-biome": "host organ"}
        for i in range(2)]}
    no = {"sampleable": False, "reason": "not a collectable material", "samples": []}
    parsed, meta = K.parse_output(json.dumps({"A@@feature": good, "B@@material": no}),
                                  ["A@@feature", "B@@material"], 2)
    assert parsed["A@@feature"][0][0] == "host, organ, tissue, biopsy, site 0"
    assert parsed["B@@material"] == []
    assert meta["A@@feature"]["sampleable"] is True
    assert meta["B@@material"] == {"sampleable": False, "reason": "not a collectable material"}


def test_parse_retries_malformed_positive_keeps_v5_abstention_with_samples():
    short = {"sampleable": True, "reason": "", "samples": [
        {"keywords": ["only", "four", "keyword", "phrases"], "sub-biome": "site"}]}
    fake_no = {"sampleable": False, "reason": "", "samples": [
        {"keywords": ["a", "b", "c", "d", "e"], "sub-biome": "site"}]}
    parsed, meta = K.parse_output(json.dumps({"A@@feature": short, "B@@material": fake_no}),
                                  ["A@@feature", "B@@material"], 1)
    # v5: an abstention that carries exactly n valid samples is kept, with its sampleable=false flag
    assert parsed == {"B@@material": [("a, b, c, d, e", "site")]}
    assert meta == {"B@@material": {"sampleable": False, "reason": ""}}


def test_stratified_targets_balances_slots_branches_and_sources():
    terms = {
        "ENVO_A": {"label": "a", "parents": []},
        "ENVO_B": {"label": "b", "parents": ["ENVO_A"]},
        "UBERON_A": {"label": "ua", "parents": []},
        "UBERON_B": {"label": "ub", "parents": ["UBERON_A"]},
        "PO_A": {"label": "pa", "parents": []},
        "PO_B": {"label": "pb", "parents": ["PO_A"]},
    }
    inputs = {"terms": terms, "semantic_graph": {"answers": {
        "biome": ["ENVO_A", "ENVO_B"],
        "feature": ["ENVO_A", "ENVO_B", "UBERON_A", "UBERON_B", "PO_A", "PO_B"],
        "material": ["ENVO_A", "ENVO_B", "UBERON_A", "UBERON_B"],
    }}}
    h = K.hierarchy_context(inputs)
    targets = [(t, s) for s, ts in h[-1].items() for t in ts]
    got = K.stratified_targets(targets, 4, h, seed=0)
    assert {s: sum(x[1] == s for x in got) for s in K.SLOT_DESCRIPTION} == {
        "biome": 2, "feature": 4, "material": 4}
    feature = [t for t, s in got if s == "feature"]
    assert len({t.split("_", 1)[0] for t in feature}) >= 2
    assert any(h[3].get(t) for t in feature) and any(not h[3].get(t) for t in feature)


def test_term_block_names_slot_lineage_children_and_notes():
    terms = {"R": {"label": "root", "parents": []}, "T": {"label": "target", "parents": ["R"]},
             "C": {"label": "child", "parents": ["T"]}}
    inputs = {"terms": terms, "semantic_graph": {"answers": {
        "biome": [], "feature": ["T", "C"], "material": []}}}
    row = SimpleNamespace(term_id="T", label="target", synonyms="", definition="definition", parents="R")
    block = K.term_block(row, {t: v["label"] for t, v in terms.items()}, "feature",
                         K.hierarchy_context(inputs), {"T": ["taxon-specific note"]})
    assert "target-key: T@@feature" in block
    assert "target slot: feature" in block
    assert "broader lineage: root" in block
    assert "more specific valid terms" in block and "child" in block
    assert "taxon-specific note" in block
