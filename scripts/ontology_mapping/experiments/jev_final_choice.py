#!/usr/bin/env python3
"""
A final verification Choice over the candidates of a stored top-down walk (claude/llm-hierarchy-search-literature.md,
idea 1: ToT-ICD's validation step, LORex's verify step). The walk's own pick is the most probable finished path, a
product of edge probabilities, so a right label that ends a path, or a broader term the walk passed through, loses to
a deeper path in 11-22 % of samples (claude/jev-unseen-related-answers-and-survival.md). Here Jev sees every
candidate side by side in one Choice, "Which term would expert curators assign ...?" (jev_questions.which_term), with
no walk score shown.

Candidates (no API, from the walk record; nothing is re-asked):
  every term the walk offered and its trace kept (top 5 options per asked node), with a walk score = the probability
  of the path to it (product of edge probabilities, as in the walk; 'X itself' gives X its node's path probability
  times P(itself)); the nodes passed through without a question get the score of the edge that led there. Only tree
  answers count (no roots, no curated group / category). Kept: the walk's finished terms (always), then the others
  by walk score down to --min_score, at most --max_cands in all.
Arms, one question each in ONE request per sample (same state, so the arms are paired and the state is paid once):
  walk         the walk's candidates; options carry synonyms + definition (as in the walk);
  walk_path    the same + each option's broader terms in the ontology, most general first (one is_a chain, at each
               step the parent with the most ancestors);
  union        walk candidates + retrieve-then-choose with similar samples' top 5 (open5 in the pilot);
  union_path   the same + broader terms.
--state plain: the sample's metadata only (as in the walk); --state similar: + the 5 similar labelled samples of
other studies that retrieve-then-choose saw (from --similar_pilot), a separate run.
Option order: seeded random per sample and arm. An arm with one candidate is not asked (that candidate is its pick).

Steps:
  run    (API; on your Mac; --fake --dry_run: tokens, cost, candidate counts, gold among candidates, no calls)
  score  (no API) each arm vs the walk's pick, retrieve-then-choose (+ similar) and the prototype, on all and on
         unseen-label samples (gold used by no other study): exact, the relation classes of jev_analyses.py
         acceptable (exact / broader / narrower / equivalent / facet / none / wrong), gold among the candidates,
         picks fixed / broken vs the walk, exact differences with 95 % study-bootstrap intervals.

cd scripts/ontology_mapping; X=~/MicrobeAtlasProject/ontology_mapping/experiments; J=$X/jev; F=$J/followups; O=$F/results
python3 experiments/jev_final_choice.py run --pilot $F/gated_topdown_open.jsonl \
    --inputs $F/inputs_gated_topdown_open.json $F/inputs_gated_open_similar.json \
    --walk biome=$O/gated_td_auto_root.jsonl feature=$O/gated_td_curated_root.jsonl material=$O/gated_td_curated_root.jsonl \
    --state plain --cache $J/jev_cache.jsonl --output $O/gated_final_plain.jsonl
(all commands: experiments/run_jev_followups.sh final_choice)
"""
import argparse
import asyncio
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import SLOTS, path  # noqa: E402
import jev_open_topdown as T  # noqa: E402
import jev_pilot as jp  # noqa: E402
import jev_questions as W  # noqa: E402
from rerank_prompt import count_tokens  # noqa: E402

ARMS = ("walk", "walk_path", "union", "union_path")
LAB_KEY = "~/MicrobeAtlasProject/jev_api_key_lab"


# ----------------------------------------------------------------------------- loading
def load_ctx(inputs_files):
    """One term table from several inputs files (the first wins on a shared term, so the walk's inputs go first);
    slot use from the first."""
    first = json.load(open(path(inputs_files[0])))
    terms = {}
    for f in reversed(inputs_files[1:]):
        terms.update(json.load(open(path(f)))["terms"])
    terms.update(first["terms"])
    inputs = dict(first, terms=terms)
    return inputs, jp.Ctx(inputs, SimpleNamespace(min_studies=1))


def make_forest(inputs, ctx, curated_file):
    return T.Forest(ctx, inputs.get("open_roots") or T.open_roots(inputs["terms"]), links="isa",
                    curated=T.load_curated(curated_file) if curated_file else None)


def tree_of(rec):
    """The --tree a walk record was run with."""
    name = rec["tree"]
    if name.endswith("_both"):
        raise SystemExit(f"walk {rec['arm']}: is_a + part_of walks are not supported here (run with --links isa)")
    return "auto" if name in ("branch", "open") else name


# ----------------------------------------------------------------------------- candidates (pure)
def walk_candidates(rec, o, F, min_score=0.001, max_cands=20):
    """-> ([term ids], [walk scores], number of trace options whose name no longer matches an option) from one walk
    record; see the module docstring."""
    tr = F.tree(tree_of(rec), o["slot"], o["study"])
    score = {}

    def add(t, s):
        if t in tr["answers"] and s > score.get(t, -1.0):
            score[t] = s
    trace = rec.get("trace") or []
    P = {n: 1.0 for n in (trace[0] if trace else {})}
    unmatched = 0
    for level in trace:
        for n, top in level.items():
            if n not in P:
                unmatched += len(top)
                continue
            names = {x[0]: x[1] for x in T.child_options(F, n, tr, o)}
            for name, p in top.items():
                if name not in names:
                    unmatched += 1
                    continue
                c, s = names[name], P[n] * float(p)
                if c is None:
                    add(n, s)
                    continue
                route, _ = T.advance(F, (c,), tr)
                for t in route:
                    add(t, s)
                P[route[-1]] = max(P.get(route[-1], 0.0), s)
    for t, p in rec.get("terminals", {}).items():
        add(t, float(p))
    must = sorted((t for t in rec.get("terminals", {}) if t in score), key=lambda t: (-score[t], t))
    rest = sorted((t for t in score if t not in must and score[t] >= min_score), key=lambda t: (-score[t], t))
    keep = must + rest[:max(0, max_cands - len(must))]
    keep = sorted(keep, key=lambda t: (-score[t], t))
    return keep, [round(score[t], 6) for t in keep], unmatched


def walk_pick(rec):
    t = rec.get("terminals") or {}
    return max(t, key=t.get) if t else None


def lineage(t, ctx, max_len=10):
    """Labels of one is_a chain above t, most general first: at each step the parent with the most ancestors (the
    most specific one), ties by id."""
    chain, cur, seen = [], t, {t}
    while len(chain) < max_len:
        ps = [p for p in ctx.terms.get(cur, {}).get("parents", []) if p in ctx.terms and p not in seen]
        if not ps:
            break
        cur = max(ps, key=lambda p: (len(ctx.anc.get(p, ())), p))
        seen.add(cur)
        chain.append(ctx.label(cur))
    return chain[::-1]


def arm_candidates(walk_ids, open5, arm):
    if arm.startswith("union"):
        return list(walk_ids) + [t for t in (open5 or [])[:5] if t not in walk_ids]
    return list(walk_ids)


def arm_question(o, ids, arm, ctx, seed):
    names = jp.option_names(ids, ctx)
    descs = [W.describe(ctx.terms.get(t, {}), lineage=lineage(t, ctx) if arm.endswith("_path") else None) for t in ids]
    order = jp.orders(len(ids), 1, (seed, o["slot"], o["sample_id"], "final", arm))[0]
    return names, jp.choice_question(W.which_term(o["slot"]), names, descs, order)


# ----------------------------------------------------------------------------- the request
async def ask(client, o, walk, F, args):
    ctx = F.ctx
    ids, scores, unmatched = walk_candidates(walk, o, F, args.min_score, args.max_cands)
    state = W.state(o["text"], o.get("similar") if args.state == "similar" else None, o["slot"])
    st_tok = count_tokens(json.dumps(state))
    arms, qs = {}, {}
    for arm in args.arms:
        c = arm_candidates(ids, o.get("open5"), arm)
        arms[arm] = {"cands": c, "walk_score": [scores[ids.index(t)] if t in ids else None for t in c]}
        if len(c) > 1:
            names, q = arm_question(o, c, arm, ctx, args.seed)
            arms[arm]["names"] = names
            qs[arm] = (q, count_tokens(json.dumps(q)))
        else:
            arms[arm]["probs"] = [1.0] * len(c)
    tokens, model, n_req = 0, args.model, 0
    if qs:
        if any(st_tok + n > T.Q_BUDGET for _, n in qs.values()):
            raise ValueError(f"a question is over {T.Q_BUDGET} tokens with the state")
        groups = T.split_requests(qs, st_tok)
        rs = await asyncio.gather(*(client.system_one(state, g) for g in groups))
        answers = {}
        for r in rs:
            answers.update(r.answers)
            tokens += jp.usage_in(r)
            model = r.model
        n_req = len(groups)
        for arm in qs:
            arms[arm]["probs"] = [round(float(p), 4) for p in jp.mean_probs(answers, [arm], arms[arm].pop("names"))]
    return {"slot": o["slot"], "sample_id": o["sample_id"], "state": args.state, "model": model,
            "walk_arm": walk["arm"], "walk_pick": walk_pick(walk), "rtc_pick": (o.get("open5") or [None])[0],
            "trace_unmatched": unmatched, "arms": arms, "questions": len(qs), "requests": n_req,
            "usage": {"in": tokens, "out": 0}}


def pick_of(arm_rec):
    c, p = arm_rec["cands"], arm_rec.get("probs") or []
    return c[int(np.argmax(p))] if c and p else None


# ----------------------------------------------------------------------------- run
def parse_walks(specs):
    out = {}
    for s in specs:
        slot, f = s.split("=", 1)
        out.setdefault(f, []).append(slot)
    walks = {}
    for f, slots in out.items():
        for r in jp.read_jsonl(f):
            if r["slot"] in slots:
                walks[(r["slot"], r["sample_id"])] = r
    return walks


def run(args):
    inputs, ctx = load_ctx(args.inputs)
    F = make_forest(inputs, ctx, args.curated)
    walks = parse_walks(args.walk)
    pilot = [o for o in jp.read_jsonl(args.pilot) if o["slot"] in args.slots and (o["slot"], o["sample_id"]) in walks]
    if args.state == "similar":
        if not args.similar_pilot:
            raise SystemExit("--state similar needs --similar_pilot (the open_similar pilot)")
        sim = {(o["slot"], o["sample_id"]): o.get("similar") for o in jp.read_jsonl(args.similar_pilot)}
        missing = [o["sample_id"] for o in pilot if not sim.get((o["slot"], o["sample_id"]))]
        if missing:
            raise SystemExit(f"{len(missing)} samples have no similar samples in {args.similar_pilot}, e.g. {missing[0]}")
        pilot = [dict(o, similar=sim[(o["slot"], o["sample_id"])]) for o in pilot]
    if args.limit:
        pilot = [o for s in args.slots for o in [x for x in pilot if x["slot"] == s][:args.limit]]
    client, opener, cache = jp.make_client(args)
    t0 = time.time()
    results, errors = jp.gather(pilot, lambda o: ask(client, o, walks[(o["slot"], o["sample_id"])], F, args), opener,
                                args.workers)
    records = [r for r in results if r]
    n_in = sum(r["usage"]["in"] for r in records)
    print(f"final Choice ({args.state} state, arms {', '.join(args.arms)}): {len(records)} / {len(pilot)} samples in "
          f"{time.time() - t0:.0f}s, {sum(r['questions'] for r in records):,} questions, "
          f"{sum(r['requests'] for r in records):,} requests, {n_in:,} input tokens = ${n_in / 1e6 * jp.PRICE_IN:.2f}")
    gold = {(o["slot"], o["sample_id"]): o["gold"] for o in pilot}
    for slot in args.slots:
        rs = [r for r in records if r["slot"] == slot]
        if not rs:
            continue
        line = []
        for arm in args.arms:
            n = [len(r["arms"][arm]["cands"]) for r in rs]
            g = np.mean([gold[(slot, r["sample_id"])] in r["arms"][arm]["cands"] for r in rs])
            line.append(f"{arm} {np.mean(n):.1f} cands (max {max(n)}), gold among them {g:.2f}")
        print(f"  {slot:8} " + "; ".join(line))
        un = sum(r["trace_unmatched"] for r in rs)
        if un:
            print(f"    WARNING: {un} trace options did not match an option rebuilt from the tree (inputs or "
                  f"curated layer changed since the walk?)")
    if args.fake and args.dry_run:
        print("  o200k estimate with fake answers")
    if cache:
        print(f"  cache {cache.path}: {cache.hits} replayed, {cache.misses} new requests "
              f"({cache.new_tokens:,} tokens = ${cache.new_tokens / 1e6 * jp.PRICE_IN:.2f} spent now)")
    if not args.dry_run:
        os.makedirs(os.path.dirname(path(args.output)) or ".", exist_ok=True)
        with open(path(args.output), "w") as handle:
            for r in records:
                handle.write(json.dumps(r) + "\n")
        print(f"  wrote {args.output}")
    if errors:
        print(f"{len(errors)} samples failed (rerun the same command: answered requests come from the cache), e.g. {errors[0]}")


# ----------------------------------------------------------------------------- score
def score(args):
    from jev_analyses import CLASSES, make_classifier
    classify = make_classifier(args.acceptable_dir, args.envo_obo)
    _, ctx = load_ctx(args.inputs)
    pilot = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(args.pilot)}
    finals = {}
    for f in args.responses:
        for r in jp.read_jsonl(f):
            for arm, a in r["arms"].items():
                finals.setdefault(f"{r['state']}:{arm}", {})[(r["slot"], r["sample_id"])] = (r, a)
    report = {}
    for slot in SLOTS:
        arms = sorted(a for a, v in finals.items() if any(k[0] == slot for k in v))
        if not arms:
            continue
        keys = sorted(k for k in pilot if k[0] == slot and all(k in finals[a] for a in arms))
        if not keys:
            continue
        ref = finals[arms[0]]
        picks = {"prototype": [pilot[k]["candidates"][0]["term_id"] for k in keys],
                 "walk": [ref[k][0]["walk_pick"] for k in keys],
                 "retrieve-then-choose + similar": [ref[k][0]["rtc_pick"] for k in keys]}
        picks.update({a: [pick_of(finals[a][k][1]) for k in keys] for a in arms})
        gold = [pilot[k]["gold"] for k in keys]
        studies = np.array([pilot[k]["study"] for k in keys])
        unseen = np.array([pilot[k]["gold"] not in ctx.vocab(slot, pilot[k]["study"])[0] for k in keys])
        cls = {n: np.array([classify(ctx, slot, g, p) for g, p in zip(gold, pk)]) for n, pk in picks.items()}
        ex = {n: c == "exact" for n, c in cls.items()}
        res = {"walk": ref[keys[0]][0]["walk_arm"]}
        print(f"\n== {slot}: final Choice over the walk's candidates ({len(keys)} samples; walk {res['walk']})")
        for subset, m in (("all", np.ones(len(keys), bool)), ("unseen labels", unseen)):
            if not m.any():
                continue
            row = {"n": int(m.sum()), "studies": int(len(set(studies[m])))}
            print(f"  [{subset}] n {row['n']} from {row['studies']} studies")
            print(f"    {'':32} " + " ".join(f"{c:>9}" for c in CLASSES) + f" {'accept.':>8} {'gold in':>8}"
                  f" {'fixed':>6} {'broken':>6}  exact vs walk (95% CI)     vs RtC+similar")
            for n in picks:
                c = cls[n][m]
                r = {x: round(float((c == x).mean()), 3) for x in CLASSES}
                r["acceptable"] = round(1 - r["wrong"] - r["none"], 3)
                extra = ""
                if n in finals:
                    cand = np.array([g in finals[n][k][1]["cands"] for k, g in zip(keys, gold)])[m]
                    r["gold among candidates"] = round(float(cand.mean()), 3)
                    r["fixed vs walk"] = int((ex[n][m] & ~ex["walk"][m]).sum())
                    r["broken vs walk"] = int((~ex[n][m] & ex["walk"][m]).sum())
                    r["vs walk"] = jp.boot_diff(ex[n][m], ex["walk"][m], studies[m])
                    r["vs retrieve-then-choose + similar"] = jp.boot_diff(ex[n][m], ex["retrieve-then-choose + similar"][m], studies[m])
                    extra = (f" {r['gold among candidates']:8.3f} {r['fixed vs walk']:6d} {r['broken vs walk']:6d}  "
                             f"{r['vs walk'][0]:+.3f} [{r['vs walk'][1]:+.3f}, {r['vs walk'][2]:+.3f}]  "
                             f"{r['vs retrieve-then-choose + similar'][0]:+.3f} [{r['vs retrieve-then-choose + similar'][1]:+.3f}, "
                             f"{r['vs retrieve-then-choose + similar'][2]:+.3f}]")
                row[n] = r
                print(f"    {n:32} " + " ".join(f"{r[x]:9.3f}" for x in CLASSES) + f" {r['acceptable']:8.3f}" + extra)
            res[subset] = row
        first = {}
        for a in arms:  # one arm per state: its records carry the usage of the request all arms shared
            first.setdefault(a.split(":")[0], a)
        res["cost ($ per state, all arms)"] = {st: round(sum(finals[a][k][0]["usage"]["in"] for k in keys) / 1e6 * jp.PRICE_IN, 2)
                                               for st, a in first.items()}
        report[slot] = res
    if args.output:
        os.makedirs(os.path.dirname(path(args.output)) or ".", exist_ok=True)
        json.dump(report, open(path(args.output), "w"), indent=1)
        print(f"\nwrote {args.output}")


# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    r = sub.add_parser("run")
    r.add_argument("--pilot", required=True, help="jev_open_topdown.py build output (text, gold, study, open5)")
    r.add_argument("--inputs", nargs="+", required=True, help="the walk's inputs file first, then others for more terms")
    r.add_argument("--walk", nargs="+", required=True, help="slot=walk run output, e.g. biome=$O/gated_td_auto_root.jsonl")
    r.add_argument("--curated", default=os.path.join(HERE, "curated_top_layer.tsv"))
    r.add_argument("--state", choices=["plain", "similar"], default="plain")
    r.add_argument("--similar_pilot", default=None, help="--state similar: the open_similar pilot (its similar samples)")
    r.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    r.add_argument("--min_score", type=float, default=0.001, help="lowest walk score of a candidate (finished terms stay)")
    r.add_argument("--max_cands", type=int, default=20)
    r.add_argument("--slots", nargs="+", default=SLOTS)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--model", default="jev-1.14.0")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--api_key_path", default=LAB_KEY)
    r.add_argument("--fake", action="store_true")
    r.add_argument("--dry_run", action="store_true")
    r.add_argument("--output", required=True)
    r.add_argument("--cache", default=None, help="default: jev_cache.jsonl next to --output")
    s = sub.add_parser("score")
    s.add_argument("--pilot", required=True)
    s.add_argument("--inputs", nargs="+", required=True)
    s.add_argument("--responses", nargs="+", required=True, help="run outputs (one per state)")
    s.add_argument("--acceptable_dir", default="~/MicrobeAtlasProject/ontology_mapping/experiments/acceptable_answers")
    s.add_argument("--envo_obo", default="~/MicrobeAtlasProject/ontologies/envo.obo")
    s.add_argument("--output", default=None)
    args = p.parse_args(argv)
    {"run": run, "score": score}[args.step](args)


if __name__ == "__main__":
    main()
