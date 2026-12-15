"""(no API) A blinded review sheet of the Jev walk's misses on the unseen-label set, to measure how many "errors" are
acceptable answers (label-equivalence-and-acceptable-answers.md classes) and how often the Metalog gold itself is
debatable.

Rows: the unseen-label set, base walk (semantic layer), golds valid for the slot. A miss = the final Choice without
similar samples (final plain, the unseen-label pick) is neither the gold nor its twin. Per slot, up to --per_slot misses
drawn with a fixed seed, at most --per_group per project group (studies of one project are near-copies).

For each miss the reviewer sees the sample's metadata and, in random order and unlabelled, the model's top 3 (by
final-plain probability) and the Metalog gold, each with its label, ontology, synonyms, definition and parents. The
reviewer grades every term against the metadata only. Which term is the gold or the model's pick is in a separate key
file, so the sheet stays blind:
  <output>.xlsx       the sheet to fill in (instructions on the first tab, a drop-down per grade cell)
  <output>_key.tsv    item, term -> role (gold, model_1..3), final-plain probability, hierarchy relation to the gold

python3 experiments/review_misses.py --output ~/MicrobeAtlasProject/ontology_mapping/experiments/jev/followups/review/unseen_misses
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import load_terms, path  # noqa: E402
from _setup import DEFAULTS  # noqa: E402
import jev_conformal as C  # noqa: E402
import jev_pilot as jp  # noqa: E402

GRADES = [
    ("exact", "The right term for this slot, given the metadata."),
    ("equivalent", "Means the same as the right term (a synonym, or the same thing in another ontology)."),
    ("broader", "True of the sample, but less specific than the metadata supports."),
    ("narrower", "More specific than the metadata supports: it may be true, but the text does not say so."),
    ("other facet", "True of the sample, but it describes another aspect (e.g. the substance when the slot asks for "
                    "the place, or the place when it asks for the ecosystem)."),
    ("wrong", "Not true of this sample, or the wrong kind of thing for the slot."),
    ("can't tell", "The metadata does not allow a judgement."),
]
SLOT_QUESTION = {
    "biome": "the broad ecosystem (biome) the sample comes from",
    "feature": "the local environmental feature, anatomical site or structure the sample was taken from",
    "material": "the material that was collected (what went into the sample tube)",
}


def relation(t, g, anc, P):
    """How a shown term relates to the gold in the ontology (key file only)."""
    if t == g:
        return "gold"
    if P.correct(t, g):
        return "twin"
    if t in anc.get(g, ()):
        return "broader"
    if g in anc.get(t, ()):
        return "narrower"
    return "related" if set(anc.get(t, ())) & set(anc.get(g, ())) - {""} else "unrelated"


def pick_misses(rows, per_slot, per_group, seed):
    """Up to per_slot misses per slot, at most per_group per project group, in a seeded random order."""
    rng = np.random.default_rng(seed)
    out = []
    for slot in ("biome", "feature", "material"):
        rs = [r for r in rows if r["slot"] == slot]
        order = rng.permutation(len(rs))
        taken, per = [], {}
        for i in order:
            r = rs[i]
            if per.get(r["group"], 0) >= per_group:
                continue
            per[r["group"]] = per.get(r["group"], 0) + 1
            taken.append(r)
            if len(taken) == per_slot:
                break
        out += taken
    return out


def shown_terms(r, k, rng):
    """[(term, roles)] for one miss: the model's top k by final-plain probability and the gold, shuffled."""
    top = [r["cands"][j] for j in np.argsort(-r["p_plain"], kind="stable")[:k]]
    roles = {}
    for i, t in enumerate(top):
        roles.setdefault(t, []).append(f"model_{i + 1}")
    roles.setdefault(r["gold"], []).insert(0, "gold")
    terms = list(roles)
    rng.shuffle(terms)
    return [(t, roles[t]) for t in terms]


def write_xlsx(items, out):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "How to review"
    lines = [
        ("Review of mapping errors on unseen labels", True),
        ("", False),
        ("Each item is one sample and one slot (biome, feature or material). Read the sample's metadata, then grade "
         "every term listed under it, on its own, against the metadata only.", False),
        ("The terms are shown in random order. Some are what the model proposed, one is the label the Metalog curators "
         "gave. Which is which is deliberately hidden: please grade each term on its merits.", False),
        ("Several terms of one item can get the same grade (for example two acceptable terms). Use the notes column "
         "for anything worth saying, e.g. a better term that is not listed.", False),
        ("", False),
        ("What each slot asks for:", True),
        *[(f"  {s}: {q}", False) for s, q in SLOT_QUESTION.items()],
        ("", False),
        ("Grades (drop-down in the Grade column):", True),
        *[(f"  {g}: {d}", False) for g, d in GRADES],
    ]
    for i, (text, bold) in enumerate(lines, 1):
        c = ws.cell(row=i, column=1, value=text)
        c.font = Font(bold=bold, size=13 if i == 1 else 11)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 120

    rv = wb.create_sheet("Review")
    head = ["Item", "Slot", "Sample", "Metadata", "Term", "Term ID", "Ontology", "Synonyms", "Definition",
            "Parents", "Grade", "Notes"]
    rv.append(head)
    for c in rv[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="44546A")
        c.alignment = Alignment(wrap_text=True, vertical="center")
    shades = [PatternFill("solid", fgColor="F2F2F2"), PatternFill("solid", fgColor="FFFFFF")]
    grade_cells = []
    for it in items:
        first = rv.max_row + 1
        for j, t in enumerate(it["terms"]):
            rv.append([it["item"], it["slot"], it["sample_id"], it["text"] if j == 0 else "", t["label"], t["term_id"],
                       t["ontology"], t["synonyms"], t["definition"], t["parents"], None, None])
            grade_cells.append(f"K{rv.max_row}")
        for row in rv.iter_rows(min_row=first, max_row=rv.max_row):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
                c.fill = shades[it["item"] % 2]
        # explicit heights (Excel does not size rows written by openpyxl): wrapped lines x 15 pt, Excel's cap 409 pt
        for j, t in enumerate(it["terms"]):
            lines = max(-(-len(t["definition"]) // 55), -(-len(t["synonyms"] + t["parents"]) // 32), 1)
            if j == 0:
                lines = max(lines, -(-len(it["text"]) // 95))
            rv.row_dimensions[first + j].height = min(409, 15 * lines + 4)
    dv = DataValidation(type="list", formula1='"' + ",".join(g for g, _ in GRADES) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Grade", error="Pick a grade from the list.")
    rv.add_data_validation(dv)
    for ref in grade_cells:
        dv.add(ref)
        rv[ref].fill = PatternFill("solid", fgColor="FFF2CC")
    for col, w in zip("ABCDEFGHIJKL", [6, 9, 13, 100, 30, 16, 9, 30, 55, 30, 14, 30]):
        rv.column_dimensions[col].width = w
    rv.freeze_panes = "E2"
    rv.auto_filter.ref = f"A1:L{rv.max_row}"
    wb.active = 1
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    wb.save(out)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--set", default="unseen")
    a.add_argument("--per_slot", type=int, default=100)
    a.add_argument("--per_group", type=int, default=2)
    a.add_argument("--top_k", type=int, default=3, help="model terms shown per miss (plus the gold)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--max_text", type=int, default=2500, help="metadata characters shown (Excel rows stop at 409 pt)")
    a.add_argument("--output", required=True, help="path without extension")
    args = a.parse_args(argv)

    ctx, F, group, valid, rctx = C.load_ctx()
    P = C.Prep(ctx, F, rctx)
    rows = C.rows(args.set, ctx, group, valid)
    for r in rows:
        r["miss"] = not P.correct(r["cands"][int(np.argmax(r["p_plain"]))], r["gold"])
    misses = [r for r in rows if r["miss"]]
    texts = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(C.SETS[args.set][0])}
    terms = load_terms(DEFAULTS["ontology_terms"]).set_index("term_id")
    label = terms["label"].to_dict()

    def info(t):
        x = terms.loc[t] if t in terms.index else None
        if x is None:
            return {"term_id": t, "label": t, "ontology": t.split("_")[0], "synonyms": "", "definition": "",
                    "parents": ""}
        return {"term_id": t, "label": x["label"], "ontology": t.split("_")[0],
                "synonyms": "; ".join(s for s in str(x["synonyms"]).split("||") if s),
                "definition": str(x["definition"]),
                "parents": "; ".join(label.get(p, p) for p in str(x["parents"]).split("||") if p)}

    rng = np.random.default_rng(args.seed + 1)
    items, key = [], []
    for n, r in enumerate(pick_misses(misses, args.per_slot, args.per_group, args.seed), 1):
        o = texts[(r["slot"], r["sid"])]
        text = str(o.get("text", ""))
        if len(text) > args.max_text:
            text = text[:args.max_text] + " […]"
        shown = shown_terms(r, args.top_k, rng)
        items.append({"item": n, "slot": r["slot"], "sample_id": r["sid"], "text": text,
                      "terms": [info(t) for t, _ in shown]})
        p = dict(zip(r["cands"], r["p_plain"]))
        for t, roles in shown:
            key.append({"item": n, "slot": r["slot"], "sample_id": r["sid"], "study": o.get("study", ""),
                        "project_group": r["group"], "term_id": t, "label": label.get(t, t), "roles": ";".join(roles),
                        "p_final_plain": round(float(p.get(t, 0.0)), 4),
                        "relation_to_gold": relation(t, r["gold"], ctx.anc, P),
                        "gold_in_candidates": any(P.correct(c, r["gold"]) for c in r["cands"])})
    write_xlsx(items, path(args.output) + ".xlsx")
    pd.DataFrame(key).to_csv(path(args.output) + "_key.tsv", sep="\t", index=False)
    by = pd.Series([it["slot"] for it in items]).value_counts()
    print(f"{len(misses)} misses among {len(rows)} rows of {args.set}; sheet: {len(items)} items "
          f"({', '.join(f'{s} {by.get(s, 0)}' for s in ('biome', 'feature', 'material'))}), {len(key)} terms to grade")
    print("wrote", path(args.output) + ".xlsx", "and", path(args.output) + "_key.tsv")


if __name__ == "__main__":
    main()
