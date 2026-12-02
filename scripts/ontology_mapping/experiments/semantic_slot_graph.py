#!/usr/bin/env python3
"""Compile the semantic biome / feature / material graph used by the Jev walkers.

The slice TSV controls answer eligibility.  The top-layer TSV controls navigation only.  ``is_a``
establishes membership; ``part_of`` never does. A slice row whose ``traversal_edges`` lists ``part_of``
lets the walker follow part_of links downward from the eligible nodes below that root (compiled as
``traversal[slot]["part_of_roots"]``; the edges themselves come from the OBO files, jev_open_topdown.py
add_links). The include roots of a slot are navigation nodes, not answers (as the old trees' roots),
unless their row sets ``root_is_answer`` to ``yes``.

FOODON's broad ``food material`` branch is a review pool, not an answer closure.  A term in a
``*_review`` profile becomes eligible only when its allow-list decision is ``include``.  This also
overrides accidental cross-ontology paths which place a FOODON term below a core root.
"""
import argparse
import csv
import gzip
import json
import os
from collections import defaultdict


SLOTS = ("biome", "feature", "material")
SUPPORTED_PREFIXES = ("ENVO_", "UBERON_", "PO_", "FOODON_")
SLOT_PREFIXES = {"biome": ("ENVO_",),
                 "feature": ("ENVO_", "UBERON_", "PO_"),
                 "material": ("ENVO_", "UBERON_", "PO_")}
NEVER_ANSWERS = {"ENVO_00000428", "ENVO_00010483", "ENVO_01000254"}


def _open(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def read_tsv(path):
    with _open(os.path.expanduser(str(path))) as handle:
        return [r for r in csv.DictReader(handle, delimiter="\t") if r and next(iter(r.values()), "")]


def load_term_table(path):
    """Ontology term TSV -> the compact term dictionary used by compile_graph and the walker."""
    out = {}
    for r in read_tsv(path):
        if r["term_id"].startswith(SUPPORTED_PREFIXES) and r.get("obsolete", "False").lower() != "true":
            out[r["term_id"]] = {"label": r["label"],
                                  "synonyms": [x for x in r.get("synonyms", "").split("||") if x],
                                  "definition": r.get("definition", ""),
                                  "parents": [x for x in r.get("parents", "").split("||") if x]}
    return out


def ancestor_sets(terms):
    """Transitive is_a ancestors, tolerating parents outside the supplied term dictionary."""
    direct = {t: {p for p in v.get("parents", []) if p in terms} for t, v in terms.items()}
    memo = {}

    def visit(t, active):
        if t in memo:
            return memo[t]
        if t in active:  # an ontology should be acyclic, but do not recurse forever on a bad release
            return set()
        out = set(direct[t])
        for p in direct[t]:
            out |= visit(p, active | {t})
        memo[t] = out
        return out

    return {t: visit(t, set()) for t in terms}


def descendants(root, terms, anc):
    return {t for t in terms if t == root or root in anc[t]}


def load_allowlist(path, terms):
    """Return included review terms and all explicit decisions; blank decisions remain human review."""
    if not path or not os.path.exists(os.path.expanduser(str(path))):
        return set(), {}
    decisions = {}
    for i, r in enumerate(read_tsv(path), 2):
        t, decision = r.get("term_id", ""), r.get("decision", "").strip().lower()
        if not t:
            continue
        if t not in terms:
            raise ValueError(f"{path}:{i}: unknown term {t}")
        if r.get("label") and r["label"] != terms[t]["label"]:
            raise ValueError(f"{path}:{i}: {t} label is {terms[t]['label']!r}, not {r['label']!r}")
        if decision not in ("", "include", "exclude"):
            raise ValueError(f"{path}:{i}: decision must be blank, include or exclude")
        decisions[t] = decision
    return {t for t, d in decisions.items() if d == "include"}, decisions


def compile_graph(terms, slices_path, top_path, allowlist_path=None):
    """Compile declarative files into a JSON-serialisable graph embedded in a walk inputs file."""
    anc = ancestor_sets(terms)
    slices = read_tsv(slices_path)
    top = read_tsv(top_path)
    allowed, decisions = load_allowlist(allowlist_path, terms)

    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    root_not_answer, part_of_roots = defaultdict(set), defaultdict(list)
    for i, r in enumerate(slices, 2):
        t = r["root_id"]
        if t not in terms:
            raise ValueError(f"{slices_path}:{i}: unknown root {t}")
        if terms[t]["label"] != r["root_label"]:
            raise ValueError(f"{slices_path}:{i}: {t} label is {terms[t]['label']!r}, not {r['root_label']!r}")
        if r["slot"] not in SLOTS or r["action"] not in ("include", "exclude"):
            raise ValueError(f"{slices_path}:{i}: invalid slot/action")
        by[r["slot"]][r["profile"]][r["action"]].append(t)
        if r["action"] == "include":
            if (r.get("root_is_answer") or "").strip().lower() != "yes":
                root_not_answer[r["slot"]].add(t)
            if "part_of" in (r.get("traversal_edges") or "").split("|") and r["profile"] == "core":
                part_of_roots[r["slot"]].append(t)

    compiled = {"version": 2, "nodes": {}, "answers": {}, "navigation": {}, "review": {},
                "traversal": {slot: {"part_of_roots": part_of_roots[slot]} for slot in SLOTS}}
    for slot in SLOTS:
        core = by[slot].get("core", {})
        include = set().union(*(descendants(t, terms, anc) for t in core.get("include", []))) \
            if core.get("include") else set()
        exclude = set().union(*(descendants(t, terms, anc) for t in core.get("exclude", []))) \
            if core.get("exclude") else set()
        nodes = {t for t in include - exclude if t.startswith(SLOT_PREFIXES[slot])}
        answers = nodes - NEVER_ANSWERS - root_not_answer[slot]

        slot_review = {}
        for profile, actions in by[slot].items():
            if not profile.endswith("review"):
                continue
            roots = actions.get("include", [])
            candidates = set().union(*(descendants(t, terms, anc) for t in roots)) if roots else set()
            # Review profiles take precedence over cross-ontology core ancestry.
            nodes -= candidates
            answers -= candidates
            accepted = (candidates & allowed) - root_not_answer[slot]
            review_nodes = set(accepted)
            for t in accepted:
                review_nodes |= anc[t] & candidates
            nodes |= review_nodes
            answers |= accepted
            slot_review[profile] = {"roots": roots, "candidate_count": len(candidates),
                                    "included": sorted(accepted),
                                    "decided_exclude_count": sum(decisions.get(t) == "exclude" for t in candidates),
                                    "pending_decisions": sorted(t for t in candidates if t in decisions and not decisions[t])}

        compiled["nodes"][slot] = sorted(nodes)
        compiled["answers"][slot] = sorted(answers)
        compiled["review"][slot] = slot_review

    nav = defaultdict(list)
    for i, r in enumerate(top, 2):
        t, slot, mode = r["anchor_id"], r["slot"], r.get("mode", "include") or "include"
        if t not in terms:
            raise ValueError(f"{top_path}:{i}: unknown anchor {t}")
        if terms[t]["label"] != r["anchor_label"]:
            raise ValueError(f"{top_path}:{i}: {t} label is {terms[t]['label']!r}, not {r['anchor_label']!r}")
        if slot not in SLOTS or mode not in ("include", "fallback", "mass_noun_review", "extension"):
            raise ValueError(f"{top_path}:{i}: invalid slot/mode")
        nodes, answers = set(compiled["nodes"][slot]), set(compiled["answers"][slot])
        scope = descendants(t, terms, anc) & nodes
        if mode == "extension" or not scope:
            continue
        if mode == "mass_noun_review" and not (scope & answers):
            continue
        nav[slot].append(dict(r))
    compiled["navigation"] = {slot: nav[slot] for slot in SLOTS}

    # Every answer must have at least one is_a navigation route. Fallback rows count here; their set difference is
    # applied at runtime because it depends on which traversal links the walker uses.
    for slot in SLOTS:
        covered = set()
        for r in nav[slot]:
            covered |= descendants(r["anchor_id"], terms, anc)
        missing = set(compiled["answers"][slot]) - covered
        if missing:
            raise ValueError(f"{slot}: {len(missing)} eligible answers have no navigation anchor, e.g. {sorted(missing)[:5]}")
    return compiled


def audit(graph):
    lines = []
    for slot in SLOTS:
        review = graph["review"].get(slot, {})
        extra = "; ".join(f"{p}: {v['candidate_count']:,} candidates, {len(v['included']):,} included, "
                          f"{len(v['pending_decisions']):,} listed for review" for p, v in review.items())
        lines.append(f"{slot}: {len(graph['nodes'][slot]):,} nodes, {len(graph['answers'][slot]):,} answers, "
                     f"{len(graph['navigation'][slot]):,} navigation anchors" + (f"; {extra}" if extra else ""))
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    p.add_argument("--ontology_terms", required=True)
    p.add_argument("--slices", default=os.path.join(here, "semantic_slot_slices.tsv"))
    p.add_argument("--top", default=os.path.join(here, "semantic_top_layer.tsv"))
    p.add_argument("--allowlist", default=os.path.join(here, "semantic_material_mass_nouns.review.tsv"))
    p.add_argument("--output", default=None)
    args = p.parse_args(argv)
    graph = compile_graph(load_term_table(args.ontology_terms), args.slices, args.top, args.allowlist)
    for line in audit(graph):
        print(line)
    if args.output:
        with open(os.path.expanduser(args.output), "w") as handle:
            json.dump(graph, handle, indent=1)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
