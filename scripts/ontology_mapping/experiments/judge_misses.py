"""Blind LLM judge of the Jev walk's misses, to find enough real errors to study their patterns, kept apart by label
status so that what we find can be shown to hold for UNSEEN labels specifically.

Rows: the unseen-label set and the gated / random pilots (base walk, semantic layer, golds valid for the slot). The pick
is the final Choice WITHOUT similar samples (final plain), the unseen-label pick, on every set. A miss = the pick is
neither the gold nor its twin. Label status of a miss:
  unseen        the unseen-label set: the gold is a held-out label (used by <= 4 project groups; Jev's examples and
                vocabulary lists never favour it). The primary group.
  pilot-rare    a pilot sample whose gold is one of those held-out labels (rare, but the pilots' examples may show it)
  pilot-common  any other pilot sample (Metalog's usual labels)

build   (no API) items JSONL: metadata (whole record, cut at --max_text), the model's top --top_k and the gold, shuffled
        and unlabelled, with label, ontology, synonyms, definition, parents; plus a free check of the 1,200-character cut:
        does the record state a term for the slot (env_* / environment (...) fields), and did that field fall after the
        cut the walk applies (so Jev never saw it)?
judge   (API, resumable) a different model from Jev grades every shown term against the metadata only, with the review
        sheet's grades (review_misses.py GRADES). Blind: it is never told which term is the gold or the pick.
score   (no API) per miss: real error = pick graded wrong (or other facet / narrower with the gold exact or equivalent)
        while the gold is graded exact or equivalent; acceptable = pick exact / equivalent / broader; gold questionable =
        gold graded wrong or can't tell. Counts by status x slot, the truncation table, and the real errors written out
        for reading (--errors TSV).

python3 experiments/judge_misses.py build --output $R/judge_items.jsonl
python3 experiments/judge_misses.py judge --items $R/judge_items.jsonl --output $R/judge_raw.jsonl --dry_run
python3 experiments/judge_misses.py judge --items $R/judge_items.jsonl --output $R/judge_raw.jsonl
python3 experiments/judge_misses.py score --items $R/judge_items.jsonl --raw $R/judge_raw.jsonl --errors $R/judge_errors.tsv
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import load_terms, path  # noqa: E402
from _setup import DEFAULTS  # noqa: E402
import jev_conformal as C  # noqa: E402
import jev_pilot as jp  # noqa: E402
from review_misses import GRADES, SLOT_QUESTION  # noqa: E402

CUT = 1200  # the walk's metadata cut (jev_walk_v2.py: text = the record cut at 1,200 characters)
FIELD = {
    "biome": r"(?<![A-Za-z_])(?:env_biome|env_broad_scale|environment \(biome\)|biome)\s*:",
    "feature": r"(?<![A-Za-z_])(?:env_feature|env_local_scale|environment \(feature\)|feature)\s*:",
    "material": r"(?<![A-Za-z_])(?:env_material|env_medium|environment \(material\)|material)\s*:",
}
PRICES = {"gpt-5.1": (1.25, 10.0), "gpt-5-mini": (0.25, 2.0)}


def stated_field(text_full, slot):
    """(the record states a term for the slot, that statement lies after the walk's 1,200-character cut)."""
    m = re.search(FIELD[slot], text_full or "")
    return (m is not None, m is not None and m.start() >= CUT)


def status_of(set_name, slot, gold, heldout):
    if set_name == "unseen":
        return "unseen"
    return "pilot-rare" if gold in heldout.get(slot, ()) else "pilot-common"


def classify(pick_grade, gold_grade):
    """One miss from the judge's grades of the pick and of the gold."""
    good = {"exact", "equivalent"}
    if pick_grade in good:
        return "acceptable"
    if pick_grade == "broader":
        return "acceptable (broader)"
    if gold_grade in good and pick_grade in {"wrong", "other facet", "narrower"}:
        return "error" if pick_grade == "wrong" else "debatable"
    return "debatable"


# ----------------------------------------------------------------------------- build
def build(args):
    ctx, F, group, valid, rctx = C.load_ctx()
    P = C.Prep(ctx, F, rctx)
    heldout = json.load(open(path(args.heldout)))["labels"]
    terms = load_terms(DEFAULTS["ontology_terms"]).set_index("term_id")
    label = terms["label"].to_dict()

    def info(t):
        if t not in terms.index:
            return {"term_id": t, "label": t, "ontology": t.split("_")[0], "synonyms": "", "definition": "", "parents": ""}
        x = terms.loc[t]
        return {"term_id": t, "label": x["label"], "ontology": t.split("_")[0],
                "synonyms": "; ".join(s for s in str(x["synonyms"]).split("||") if s)[:300],
                "definition": str(x["definition"])[:500],
                "parents": "; ".join(label.get(p, p) for p in str(x["parents"]).split("||") if p)}

    rng = np.random.default_rng(args.seed)
    out, n_rows = [], {}
    for name in args.sets:
        pilot = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(C.SETS[name][0])}
        for r in C.rows(name, ctx, group, valid):
            n_rows[name] = n_rows.get(name, 0) + 1
            order = np.argsort(-r["p_plain"], kind="stable")
            pick = r["cands"][order[0]]
            if P.correct(pick, r["gold"]):
                continue
            o = pilot[(r["slot"], r["sid"])]
            full = o.get("text_full") or o["text"]
            stated, cut = stated_field(full, r["slot"])
            top = [r["cands"][j] for j in order[:args.top_k]]
            roles = {}
            for i, t in enumerate(top):
                roles.setdefault(t, []).append(f"model_{i + 1}")
            roles.setdefault(r["gold"], []).insert(0, "gold")
            shown = list(roles)
            rng.shuffle(shown)
            out.append({"set": name, "slot": r["slot"], "sample_id": r["sid"], "study": o.get("study", ""),
                        "group": r["group"], "status": status_of(name, r["slot"], r["gold"], heldout),
                        "gold": r["gold"], "pick": pick, "roles": {t: roles[t] for t in shown},
                        "p_pick": round(float(r["p_plain"][order[0]]), 4),
                        "gold_in_candidates": any(P.correct(c, r["gold"]) for c in r["cands"]),
                        "stated_field": stated, "stated_after_cut": cut, "text_chars": len(full),
                        "text": full[:args.max_text], "terms": [info(t) for t in shown]})
    with open(path(args.output), "w") as h:
        for x in out:
            h.write(json.dumps(x) + "\n")
    print("rows:", n_rows, "| misses:", len(out))
    by = {}
    for x in out:
        by.setdefault((x["status"], x["slot"]), []).append(x)
    print(f"{'status':13s} {'slot':9s} {'misses':>6s}  stated field  stated after the 1,200-char cut")
    for k in sorted(by):
        xs = by[k]
        print(f"{k[0]:13s} {k[1]:9s} {len(xs):6d}  {np.mean([x['stated_field'] for x in xs]):11.0%}  "
              f"{np.mean([x['stated_after_cut'] for x in xs]):10.0%}")
    print("wrote", args.output)


# ----------------------------------------------------------------------------- judge
SYSTEM = """You review how microbial samples were annotated with ontology terms. You are given one sample's metadata
record, the slot being annotated, and several candidate terms in random order. Grade EVERY candidate on its own,
against the metadata only (not against the other candidates), with one of these grades:
""" + "\n".join(f"- {g}: {d}" for g, d in GRADES) + """

Several candidates may get the same grade. Judge what the record supports: do not reward detail the record does not
give, and do not penalise a term for being general when the record says nothing more specific. Give a one-sentence
reason per candidate."""


def request(x, model):
    user = {"slot": x["slot"], "the slot asks for": SLOT_QUESTION[x["slot"]], "metadata": x["text"],
            "candidates": {t["term_id"]: {k: t[k] for k in ("label", "ontology", "synonyms", "definition", "parents")}
                           for t in x["terms"]}}
    ids = [t["term_id"] for t in x["terms"]]
    grade = {"type": "object", "additionalProperties": False, "required": ["grade", "reason"],
             "properties": {"grade": {"type": "string", "enum": [g for g, _ in GRADES]}, "reason": {"type": "string"}}}
    schema = {"type": "object", "additionalProperties": False, "required": ids, "properties": {i: grade for i in ids}}
    return {"model": model, "messages": [{"role": "system", "content": SYSTEM},
                                         {"role": "user", "content": json.dumps(user, ensure_ascii=False)}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "grades", "strict": True, "schema": schema}},
            "max_completion_tokens": 1500}


def key(x):
    return f"{x['set']}|{x['slot']}|{x['sample_id']}"


def judge(args):
    items = [json.loads(line) for line in open(path(args.items))]
    if args.status:
        items = [x for x in items if x["status"] in args.status]
    done = set()
    if os.path.exists(path(args.output)):
        done = {json.loads(line)["key"] for line in open(path(args.output)) if json.loads(line).get("grades")}
    todo = [x for x in items if key(x) not in done]
    chars = sum(len(json.dumps(request(x, args.model)["messages"])) for x in todo)
    pin, pout = PRICES.get(args.model, PRICES["gpt-5.1"])
    est = chars / 4 / 1e6 * pin + len(todo) * 250 / 1e6 * pout
    print(f"{len(items)} items, {len(done)} already judged, {len(todo)} to judge: ~{chars / 4 / 1e6:.2f}M input tokens, "
          f"~${est:.2f} with {args.model}")
    if args.dry_run or not todo:
        return
    from openai import OpenAI
    client = OpenAI(api_key=open(path(args.api_key_path)).read().strip(), max_retries=6)
    lock = threading.Lock()
    usage = {"in": 0, "out": 0}

    def one(x):
        r = client.chat.completions.create(**request(x, args.model))
        try:
            grades = json.loads(r.choices[0].message.content)
        except (json.JSONDecodeError, TypeError):
            grades = None
        rec = {"key": key(x), "model": r.model, "grades": grades,
               "usage": {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}}
        with lock, open(path(args.output), "a") as h:
            h.write(json.dumps(rec) + "\n")
            usage["in"] += r.usage.prompt_tokens
            usage["out"] += r.usage.completion_tokens

    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, f in enumerate(cf.as_completed([ex.submit(one, x) for x in todo]), 1):
            f.result()
            if i % 100 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} judged, ${usage['in'] / 1e6 * pin + usage['out'] / 1e6 * pout:.2f} so far",
                      flush=True)


# ----------------------------------------------------------------------------- score
def score(args):
    items = {key(x): x for x in map(json.loads, open(path(args.items)))}
    graded = {}
    for line in open(path(args.raw)):
        r = json.loads(line)
        if r.get("grades"):
            graded[r["key"]] = r["grades"]
    rows = []
    for k, g in graded.items():
        x = items.get(k)
        if x is None:
            continue
        pg, gg = g.get(x["pick"], {}).get("grade"), g.get(x["gold"], {}).get("grade")
        rows.append((x, pg, gg, classify(pg, gg)))
    classes = ["acceptable", "acceptable (broader)", "debatable", "error"]
    print(f"{len(rows)} judged misses\n")
    print(f"{'status':13s} {'slot':9s} {'n':>5s} " + " ".join(f"{c:>21s}" for c in classes) + "   gold questionable")
    for st in ("unseen", "pilot-rare", "pilot-common"):
        for slot in ("biome", "feature", "material", "all"):
            sel = [r for r in rows if r[0]["status"] == st and (slot == "all" or r[0]["slot"] == slot)]
            if not sel:
                continue
            n = len(sel)
            gq = np.mean([r[2] in {"wrong", "can't tell"} for r in sel])
            print(f"{st:13s} {slot:9s} {n:5d} " + " ".join(f"{sum(r[3] == c for r in sel):9d} ({sum(r[3] == c for r in sel) / n:5.0%})    "
                                                           for c in classes) + f"   {gq:5.0%}")
    print("\nReal errors vs the 1,200-character cut (share of misses whose record states a term for the slot only after "
          "the cut):")
    for st in ("unseen", "pilot-rare", "pilot-common"):
        sel = [r for r in rows if r[0]["status"] == st]
        if not sel:
            continue
        err = [r for r in sel if r[3] == "error"]
        oth = [r for r in sel if r[3] != "error"]
        f = lambda rs: np.mean([r[0]["stated_after_cut"] for r in rs]) if rs else float("nan")  # noqa: E731
        print(f"  {st:13s} errors {f(err):5.0%} (n {len(err)}) | other misses {f(oth):5.0%} (n {len(oth)})")
    if args.errors:
        import csv
        with open(path(args.errors), "w", newline="") as h:
            w = csv.writer(h, delimiter="\t")
            w.writerow(["status", "set", "slot", "sample_id", "study", "gold", "gold_label", "gold_grade", "pick",
                        "pick_label", "pick_grade", "pick_reason", "p_pick", "stated_field", "stated_after_cut", "text"])
            lab = {t["term_id"]: t["label"] for x, *_ in rows for t in x["terms"]}
            for x, pg, gg, c in rows:
                if c != "error":
                    continue
                g = graded[key(x)]
                w.writerow([x["status"], x["set"], x["slot"], x["sample_id"], x["study"], x["gold"], lab[x["gold"]], gg,
                            x["pick"], lab[x["pick"]], pg, g[x["pick"]]["reason"], x["p_pick"], x["stated_field"],
                            x["stated_after_cut"], x["text"][:1500]])
        print("wrote", args.errors)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="step", required=True)
    b = sub.add_parser("build")
    b.add_argument("--sets", nargs="+", default=["unseen", "gated", "random"])
    b.add_argument("--heldout", default=C.F_DIR + "/heldout_labels.json")
    b.add_argument("--top_k", type=int, default=3)
    b.add_argument("--max_text", type=int, default=4000)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--output", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--items", required=True)
    j.add_argument("--output", required=True)
    j.add_argument("--status", nargs="*", default=None, help="only these label statuses (default: all)")
    j.add_argument("--model", default="gpt-5.1")
    j.add_argument("--api_key_path", default="~/MicrobeAtlasProject/my_api_key")
    j.add_argument("--workers", type=int, default=8)
    j.add_argument("--dry_run", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--items", required=True)
    s.add_argument("--raw", required=True)
    s.add_argument("--errors", default=None)
    args = a.parse_args(argv)
    {"build": build, "judge": judge, "score": score}[args.step](args)


if __name__ == "__main__":
    main()
