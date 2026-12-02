import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
import jev_open_topdown as T  # noqa: E402
import jev_pilot as jp  # noqa: E402
import semantic_slot_graph as SG  # noqa: E402


BI, MB = "ENVO_00000428", "ENVO_00000006"
ES, LA = "ENVO_01000254", "ENVO_00000010"
EM, WA, SW, SO = "ENVO_00010483", "ENVO_00000001", "ENVO_00000002", "ENVO_00000004"
AE, GUT, VIL = "UBERON_0001062", "UBERON_0000160", "UBERON_0001213"
FOOD, YOG = "FOODON_00002403", "FOODON_00001053"
OUT = "ENVO_99999999"


def terms():
    labels = {BI: "biome", MB: "marine biome", ES: "environmental system", LA: "lake", EM: "environmental material",
              WA: "water", SW: "sea water", SO: "soil", AE: "anatomical entity", GUT: "gut", FOOD: "food material",
              YOG: "fermented dairy food product", OUT: "sampling process", VIL: "intestinal villus"}
    parents = {BI: [], MB: [BI], ES: [], LA: [ES], EM: [], WA: [EM], SW: [WA], SO: [EM], AE: [], GUT: [AE],
               FOOD: [], YOG: [FOOD], OUT: [], VIL: [AE]}
    return {t: {"label": labels[t], "synonyms": [], "definition": "", "parents": parents[t],
                "part_of": {OUT: [WA], VIL: [GUT]}.get(t, [])} for t in labels}


def files(tmp_path, decision="", root_answer=""):
    slices = tmp_path / "slices.tsv"
    slices.write_text(
        "slot\tprofile\taction\troot_id\troot_label\tmembership_edges\ttraversal_edges\trationale\troot_is_answer\n"
        f"biome\tcore\tinclude\t{BI}\tbiome\tis_a\tis_a\tx\t\n"
        f"feature\tcore\tinclude\t{ES}\tenvironmental system\tis_a\tis_a\tx\t\n"
        f"feature\tcore\tinclude\t{AE}\tanatomical entity\tis_a\tis_a|part_of\tx\t{root_answer}\n"
        f"feature\tcore\texclude\t{BI}\tbiome\tis_a\t\tx\t\n"
        f"material\tcore\tinclude\t{EM}\tenvironmental material\tis_a\tis_a\tx\t\n"
        f"material\tmass_noun_review\tinclude\t{FOOD}\tfood material\tis_a\tis_a\tx\t\n")
    top = tmp_path / "top.tsv"
    head = "slot\tgroup\tgroup_description\tcategory\tcategory_description\tanchor_id\tanchor_label\tmode\n"
    top.write_text(head
        + f"biome\tBiome\tx\tMarine\tx\t{MB}\tmarine biome\tinclude\n"
        + f"feature\tFeature\tx\tEnvironment\tx\t{ES}\tenvironmental system\tfallback\n"
        + f"feature\tFeature\tx\tAnatomy\tx\t{AE}\tanatomical entity\tfallback\n"
        + f"material\tMaterial\tx\tWater\tx\t{WA}\twater\tinclude\n"
        + f"material\tMaterial\tx\tOther\tx\t{EM}\tenvironmental material\tfallback\n"
        + f"material\tFood\tx\tFood\tx\t{FOOD}\tfood material\tmass_noun_review\n")
    allow = tmp_path / "allow.tsv"
    allow.write_text("term_id\tlabel\tdecision\tnotes\n"
                     f"{YOG}\tfermented dairy food product\t{decision}\tx\n")
    return slices, top, allow


def compile_(tmp_path, decision="", root_answer=""):
    slices, top, allow = files(tmp_path, decision, root_answer)
    return SG.compile_graph(terms(), slices, top, allow)


def forest(graph, links="isa"):
    inp = {"terms": terms(), "slots": {s: {} for s in SG.SLOTS}}
    return T.Forest(jp.Ctx(inp, SimpleNamespace(min_studies=1)), [AE, EM, ES], links=links, semantic=graph)


def test_review_terms_are_not_answers_until_allowlisted(tmp_path):
    pending = compile_(tmp_path)
    assert YOG not in pending["nodes"]["material"] and YOG not in pending["answers"]["material"]
    assert all(r["mode"] != "mass_noun_review" for r in pending["navigation"]["material"])
    assert pending["review"]["material"]["mass_noun_review"]["pending_decisions"] == [YOG]

    accepted = compile_(tmp_path, "include")
    assert {FOOD, YOG} <= set(accepted["nodes"]["material"])
    assert YOG in accepted["answers"]["material"] and FOOD not in accepted["answers"]["material"]
    assert any(r["mode"] == "mass_noun_review" for r in accepted["navigation"]["material"])


def test_semantic_tree_enforces_membership_and_fallback_scope(tmp_path):
    F = forest(compile_(tmp_path), links="both")
    tr = F.tree("semantic", "material", "-")
    assert tr["answers"] == {WA, SW, SO}
    assert OUT not in tr["nodes"]  # part_of water cannot grant answer membership
    other = next(v for v in tr["virtual"] if v.endswith(":C:Other"))
    water = next(v for v in tr["virtual"] if v.endswith(":C:Water"))
    assert F.below(water, tr) == {WA, SW}
    assert F.below(other, tr) == {EM, SO}  # fallback is the environmental-material remainder (root is navigation only)


def test_all_slots_have_a_semantic_tree(tmp_path):
    F = forest(compile_(tmp_path))
    assert F.tree("semantic", "biome", "-")["answers"] == {MB}
    assert F.tree("semantic", "feature", "-")["answers"] == {LA, GUT, VIL}  # slice roots are navigation only


def test_root_is_answer_flag(tmp_path):
    g = compile_(tmp_path)
    assert EM not in g["answers"]["material"] and EM in g["nodes"]["material"]
    assert ES not in g["answers"]["feature"] and AE not in g["answers"]["feature"]
    g = compile_(tmp_path, root_answer="yes")
    assert AE in g["answers"]["feature"]
    assert EM not in g["answers"]["material"]  # the three ENVO tops are never answers, whatever the flag


def test_part_of_traversal_only_below_part_of_roots(tmp_path):
    g = compile_(tmp_path)
    assert g["traversal"]["feature"]["part_of_roots"] == [AE]
    assert g["traversal"]["material"]["part_of_roots"] == []
    F = forest(g)  # links=isa: the semantic graph still follows part_of below anatomy roots
    tr = F.tree("semantic", "feature", "-")
    assert VIL in F.children(GUT, tr)  # villus is part_of gut
    assert VIL in F.below(GUT, tr)
    assert tr["name"] == "semantic"
    tr_m = F.tree("semantic", "material", "-")
    assert F.below(WA, tr_m) == {WA, SW}  # no part_of below non-anatomy roots (OUT is part_of water, not a node)


def test_fallback_offers_the_unclaimed_remainder_first(tmp_path):
    LIQ = "ENVO_01000815"
    t = terms()
    t[LIQ] = {"label": "liquid environmental material", "synonyms": [], "definition": "", "parents": [EM], "part_of": []}
    t[WA] = dict(t[WA], parents=[LIQ])
    slices, top, allow = files(tmp_path)
    g = SG.compile_graph(t, slices, top, allow)
    inp = {"terms": t, "slots": {s: {} for s in SG.SLOTS}}
    F = T.Forest(jp.Ctx(inp, SimpleNamespace(min_studies=1)), [AE, EM, ES], semantic=g)
    tr = F.tree("semantic", "material", "-")
    other = next(v for v in tr["virtual"] if v.endswith(":C:Other"))
    # soil has nothing claimed below it (the real remainder); 'liquid' is only an ancestor of claimed water
    assert F.children(other, tr) == [SO, LIQ]
