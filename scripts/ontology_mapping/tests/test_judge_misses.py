import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import judge_misses as JM  # noqa: E402


def test_classify():
    assert JM.classify("exact", "wrong") == "acceptable"
    assert JM.classify("equivalent", "exact") == "acceptable"
    assert JM.classify("broader", "exact") == "acceptable (broader)"
    assert JM.classify("wrong", "exact") == "error"
    assert JM.classify("other facet", "exact") == "debatable"
    assert JM.classify("wrong", "wrong") == "debatable"
    assert JM.classify("can't tell", "exact") == "debatable"


def test_stated_field_and_cut():
    head = "scientific_name: soil metagenome; " + "x" * 1300
    assert JM.stated_field("env_feature: lake; " + head, "feature") == (True, False)
    assert JM.stated_field(head + "; environment (feature): mangrove island", "feature") == (True, True)
    assert JM.stated_field(head + "; env_biome: marine", "feature") == (False, False)
    assert JM.stated_field("env_local_scale: gut", "feature")[0] and JM.stated_field("env_medium: water", "material")[0]


def test_status_and_request_schema():
    held = {"feature": ["A"]}
    assert JM.status_of("unseen", "feature", "Z", held) == "unseen"
    assert JM.status_of("gated", "feature", "A", held) == "pilot-rare"
    assert JM.status_of("random", "feature", "B", held) == "pilot-common"
    x = {"slot": "feature", "text": "t", "terms": [{"term_id": t, "label": t, "ontology": "ENVO", "synonyms": "",
                                                  "definition": "", "parents": ""} for t in ("A", "B")]}
    r = JM.request(x, "gpt-5.1")
    sch = r["response_format"]["json_schema"]["schema"]
    assert sch["required"] == ["A", "B"] and "exact" in sch["properties"]["A"]["properties"]["grade"]["enum"]
