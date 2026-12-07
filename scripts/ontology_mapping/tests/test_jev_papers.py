"""
Tests for experiments/jev_papers.py (per-study paper summaries). No network: NCBI and OpenAI calls are replaced.
"""
import gzip
import json

import pytest
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
import jev_papers as P  # noqa: E402


def metalog(tmp_path):
    rows = ["sample_alias\tmetadata_item\tcuration_tier\tvalue",
            "A.s1\tstudy_code\tcore\tA_2019_soil", "A.s1\tpmid\tcore\t111, 222", "A.s1\tdoi\tcore\t10.1/x",
            "A.s2\tstudy_code\tcore\tA_2019_soil", "A.s2\tpmid\tcore\t111",
            "B.s1\tstudy_code\tcore\tB_2020_gut", "B.s1\tdoi\tcore\t10.2/y",
            "C.s1\tstudy_code\tcore\tC_2021_none", "C.s1\tpmid\tcore\tNA"]
    for date in ("2026-01-01", "2026-09-20"):  # only the latest snapshot is read
        with gzip.open(tmp_path / f"human_all_long_{date}.tsv.gz", "wt") as h:
            h.write("\n".join(rows if date == "2026-09-20" else rows[:1] + ["Z.s\tstudy_code\tcore\tZ_old"]) + "\n")
    return tmp_path


def test_study_papers_reads_the_latest_snapshot(tmp_path):
    out = P.study_papers(metalog(tmp_path))
    assert out["A_2019_soil"] == {"pmid": ["111", "222"], "doi": ["10.1/x"]}
    assert out["B_2020_gut"] == {"pmid": [], "doi": ["10.2/y"]}
    assert out["C_2021_none"] == {"pmid": [], "doi": []} and "Z_old" not in out


def test_bioc_text_keeps_title_abstract_methods_and_captions(monkeypatch):
    doc = [{"documents": [{"passages": [
        {"infons": {"section_type": "TITLE"}, "text": "Soil study"},
        {"infons": {"section_type": "ABSTRACT"}, "text": "We sampled soil."},
        {"infons": {"section_type": "INTRO"}, "text": "Soil is important."},
        {"infons": {"section_type": "METHODS"}, "text": "Cores E1S were taken at 5 cm."},
        {"infons": {"section_type": "TABLE"}, "text": "Table 1: sites"},
        {"infons": {"section_type": "REF"}, "text": "Ref 1"}]}]}]
    monkeypatch.setattr(P, "get", lambda url, tries=4: json.dumps(doc))
    t = P.bioc_text("PMC1")
    assert "We sampled soil." in t and "Cores E1S" in t and "Table 1" in t
    assert "Soil is important." not in t and "Ref 1" not in t
    monkeypatch.setattr(P, "get", lambda url, tries=4: "[Error] : No result can be found.")
    assert P.bioc_text("PMC2") is None


def test_fetch_study_prefers_full_text_and_falls_back_to_the_abstract(monkeypatch):
    monkeypatch.setattr(P, "idconv", lambda ids: [{"pmid": "111", "pmcid": "PMC9", "doi": "10.1/x"}, {"pmid": "222"}]
                        if len(ids) > 1 else [{"pmid": "111", "pmcid": "PMC9", "doi": ids[0]}])
    monkeypatch.setattr(P, "bioc_text", lambda i: "FULL" if i == "PMC9" else None)
    monkeypatch.setattr(P, "pubmed_abstract", lambda p: f"ABSTRACT {p}")
    r = P.fetch_study("A", {"pmid": ["111", "222"], "doi": ["10.1/x"]})
    assert [(p["pmid"], p["source"], p["text"]) for p in r["papers"]] == [("111", "fulltext", "FULL"),
                                                                        ("222", "abstract", "ABSTRACT 222")]


def test_study_input_shares_the_budget_between_papers():
    r = {"papers": [{"text": "a" * 50000}, {"text": "b" * 50000}, {"text": ""}]}
    t = P.study_input(r)
    assert t.count("a") == P.MAX_CHARS // 2 and t.count("b") == P.MAX_CHARS // 2
    assert P.study_input({"papers": [{"text": ""}]}) == ""


def test_summarize_dry_run_sends_nothing(tmp_path, capsys):
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({"study": "A", "papers": [{"pmid": "1", "source": "abstract", "text": "x" * 400}]}) + "\n"
                   + json.dumps({"study": "B", "papers": [{"pmid": "2", "source": "none", "text": ""}]}) + "\n")
    P.summarize(SimpleNamespace(raw=str(raw), output=str(tmp_path / "s.jsonl"), limit=0, model="gpt-5.1",
                                dry_run=True, api_key_path="-", workers=1, reasoning_effort="low"))
    assert "1 to send" in capsys.readouterr().out and not (tmp_path / "s.jsonl").exists()


def test_idconv_keeps_ids_as_strings(monkeypatch):
    # the newer PMC endpoint returns PMIDs as numbers; joined into the next query and compared with Metalog's PMIDs
    monkeypatch.setattr(P, "get", lambda url, tries=4: json.dumps({"records": [{"pmid": 31000001, "pmcid": "PMC1",
                                                                                "doi": "10.1/x"}]}))
    assert P.idconv(["10.1/x"]) == [{"pmid": "31000001", "pmcid": "PMC1", "doi": "10.1/x"}]
    calls = []
    monkeypatch.setattr(P, "bioc_text", lambda pid: calls.append(pid) or "TITLE\n\nABSTRACT\nx\n\nMETHODS\ny")
    r = P.fetch_study("S", {"pmid": [], "doi": ["10.1/x"]})
    assert r["papers"][0]["pmid"] == "31000001" and r["papers"][0]["source"] == "fulltext" and calls == ["PMC1"]


def test_fetch_fails_loudly_when_studies_fail(tmp_path, monkeypatch):
    pilot = tmp_path / "p.jsonl"
    pilot.write_text("\n".join(json.dumps({"study": s}) for s in ("A", "B")))
    monkeypatch.setattr(P, "study_papers", lambda d: {"A": {"pmid": ["1"], "doi": []}, "B": {"pmid": ["2"], "doi": []}})
    monkeypatch.setattr(P, "get", lambda url, tries=4: "{}")  # NCBI reachable

    def boom(study, refs):
        if study == "B":
            raise TypeError("sequence item 1: expected str instance, int found")
        return {"study": study, "refs": refs, "papers": [{"pmid": "1", "pmcid": "PMC1", "doi": None,
                                                          "source": "fulltext", "text": "x"}]}
    monkeypatch.setattr(P, "fetch_study", boom)
    a = SimpleNamespace(pilots=[str(pilot)], metalog_dir="x", workers=1, limit=0, output=str(tmp_path / "raw.jsonl"))
    with pytest.raises(SystemExit):
        P.fetch(a)
    assert [json.loads(l)["study"] for l in open(tmp_path / "raw.jsonl")] == ["A"]  # the good study is kept
