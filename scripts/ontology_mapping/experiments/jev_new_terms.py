#!/usr/bin/env python3
"""
Labels no other study used (unseen labels): can Jev pick them when the options hold only such terms, and can it tell
when a sample needs one? (claude/jev-new-terms.md, after claude/jev-final-choice.md: the final Choice with similar
samples helps seen labels but moves unseen samples to labels other studies used.)

A term is "new" for a sample when no other Metalog study uses it in the slot (leave-one-study-out, as in scoring).
New candidates (no API), each with its sources:
  walk     the stored walk's candidates (jev_final_choice.walk_candidates: biome branch / curated top layer);
  rtc      the top --rtc (20) of retrieve-then-choose with similar samples (its 255 retrieved terms by Jev's
           probability; followups/{set}_open_similar.jsonl + results/);
  lexical  ENVO / UBERON terms whose label or a synonym is written in the metadata (whole words, case-insensitive,
           longest match; feature / material only: biome labels are almost never written out). Curators often reuse
           the submitter's words for labels no other study used ("sea grass bed", "pond soil", "wood").
  Ordered walk (by walk score), then rtc (by rank), then lexical; at most --max_cands (30).
Two questions in one request per sample, "Which term would expert curators assign ...?", options with synonyms,
definition and broader terms (jev_final_choice.lineage):
  new   the new candidates only: how well Jev picks an unseen label when it knows the answer is one (an upper bound
        for a perfect seen / new detector);
  mix   the same + the final Choice's pick (--final, its --final_arm per slot) when that pick is a seen term: one
        Choice that decides seen vs new and which new term.
--state plain (metadata only) or similar (+ the 5 similar labelled samples of retrieve-then-choose), separate runs.

Steps:
  run    (API; on your Mac; --fake --dry_run: tokens, cost, coverage; no calls)
  score  (no API) on unseen / seen / all samples: exact of new, mix, the final Choice, the walk, retrieve-then-choose,
         and code rules over them (new pick when it is written in the metadata, ...), with study-bootstrap intervals.

cd scripts/ontology_mapping; X=~/MicrobeAtlasProject/ontology_mapping/experiments; F=$X/jev/followups; O=$F/results
python3 experiments/jev_new_terms.py run --set gated --state plain --cache $X/jev/jev_cache.jsonl --output $O/gated_new_plain.jsonl
(all commands: experiments/run_jev_followups.sh new_terms)
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import SLOTS, path  # noqa: E402
from hierarchy import NO_ANSWER  # noqa: E402
import jev_final_choice as C  # noqa: E402
import jev_open_topdown as T  # noqa: E402
import jev_pilot as jp  # noqa: E402
import jev_questions as W  # noqa: E402
from rerank_prompt import count_tokens  # noqa: E402

E = "~/MicrobeAtlasProject/ontology_mapping/experiments/jev/followups"
WALKS = {"biome": "td_auto_root", "feature": "td_curated_root", "material": "td_curated_root"}
FINAL_ARM = {"biome": "union_path", "feature": "walk_path", "material": "walk_path"}
QUESTIONS = ("new", "mix")
TOK = re.compile(r"[a-z0-9]+")


# ----------------------------------------------------------------------------- lexical matches (pure)
def norm(s):
    return " ".join(TOK.findall(s.lower()))


def phrase_index(terms, keep):
    """{normalised label or synonym: {term ids}} over the terms in `keep` (phrases of 3+ characters)."""
    idx = defaultdict(set)
    for t, v in terms.items():
        if t in keep:
            for s in [v.get("label", "")] + list(v.get("synonyms", [])):
                n = norm(s)
                if len(n) > 2:
                    idx[n].add(t)
    return idx


def lexical(text, idx, max_words=8):
    """Terms whose phrase is written in the text, longest match: a phrase inside a longer matched phrase is dropped
    ('sea water' inside 'coastal sea water'). -> [term ids] in text order."""
    toks = TOK.findall((text or "").lower())
    spans = []
    for i in range(len(toks)):
        for n in range(min(max_words, len(toks) - i), 0, -1):
            p = " ".join(toks[i:i + n])
            if p in idx:
                spans.append((i, i + n, p))
    keep = [s for s in spans if not any(o[0] <= s[0] and s[1] <= o[1] and o[1] - o[0] > s[1] - s[0] for o in spans)]
    out = []
    for _, _, p in keep:
        for t in sorted(idx[p]):
            if t not in out:
                out.append(t)
    return out


def new_candidates(sources, seen, max_cands=30):
    """sources: [(name, [term ids in order])]. -> ([new term ids], {term: [source names]}), first come first kept."""
    ids, src = [], {}
    for name, ts in sources:
        for t in ts:
            if t is None or t in seen:
                continue
            src.setdefault(t, [])
            if name not in src[t]:
                src[t].append(name)
            if t not in ids:
                ids.append(t)
    ids = ids[:max_cands]
    return ids, {t: src[t] for t in ids}


# ----------------------------------------------------------------------------- the request
def question(o, ids, name, ctx, seed):
    names = jp.option_names(ids, ctx)
    descs = [W.describe(ctx.terms.get(t, {}), lineage=C.lineage(t, ctx)) for t in ids]
    order = jp.orders(len(ids), 1, (seed, o["slot"], o["sample_id"], "new_terms", name))[0]
    return names, jp.choice_question(W.which_term(o["slot"]), names, descs, order)


async def ask(client, o, ctx, args):
    state = W.state(o["text"], o.get("similar") if args.state == "similar" else None, o["slot"])
    st_tok = count_tokens(json.dumps(state))
    final = o["final_pick"]
    sets = {"new": list(o["new"])}
    sets["mix"] = sets["new"] + ([final] if final and final in o["seen_final"] and final not in sets["new"] else [])
    out, qs, names = {}, {}, {}
    for q in QUESTIONS:
        ids = sets[q]
        out[q] = {"cands": ids}
        if len(ids) > 1:
            names[q], qq = question(o, ids, q, ctx, args.seed)
            qs[q] = (qq, count_tokens(json.dumps(qq)))
        else:
            out[q]["probs"] = [1.0] * len(ids)
    tokens, model, n_req = 0, args.model, 0
    if qs:
        groups = T.split_requests(qs, st_tok)
        rs = await asyncio.gather(*(client.system_one(state, g) for g in groups))
        answers = {}
        for r in rs:
            answers.update(r.answers)
            tokens += jp.usage_in(r)
            model = r.model
        n_req = len(groups)
        for q in qs:
            out[q]["probs"] = [round(float(p), 4) for p in jp.mean_probs(answers, [q], names[q])]
    return {"slot": o["slot"], "sample_id": o["sample_id"], "state": args.state, "model": model,
            "sources": o["sources"], "final_pick": final, "final_is_seen": final in o["seen_final"],
            "walk_pick": o["walk_pick"], "rtc_pick": o["rtc_pick"], "lexical": o["lexical"], "questions": out,
            "requests": n_req, "usage": {"in": tokens, "out": 0}}


# ----------------------------------------------------------------------------- build (no API)
def build(args):
    """-> (pilot rows with their new candidates and picks, ctx)."""
    S, Fd = args.set, path(args.followups)
    Od = os.path.join(Fd, "results")
    inputs, ctx = C.load_ctx([f"{Fd}/inputs_{S}_topdown_open.json", f"{Fd}/inputs_{S}_open_similar.json"])
    F = C.make_forest(inputs, ctx, args.curated)
    pilot = [o for o in jp.read_jsonl(f"{Fd}/{S}_topdown_open.jsonl") if o["slot"] in args.slots]
    walks = {}
    for slot in args.slots:
        for r in jp.read_jsonl(f"{Od}/{S}_{WALKS[slot]}.jsonl"):
            if r["slot"] == slot:
                walks[(slot, r["sample_id"])] = r
    final = {(r["slot"], r["sample_id"]): r for r in jp.read_jsonl(f"{Od}/{S}_final_{args.final_state}.jsonl")}
    opened = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(f"{Fd}/{S}_open_similar.jsonl")}
    rer = {(r["slot"], r["sample_id"]): r["rerank"] for r in jp.read_jsonl(f"{Od}/{S}_open_similar.jsonl")}
    open_ans = F.tree("auto", "feature", "")["answers"]
    idx = phrase_index(ctx.terms, open_ans - NO_ANSWER)
    rows = []
    for o in pilot:
        k = (o["slot"], o["sample_id"])
        if k not in walks or k not in final or k not in opened or k not in rer:
            continue
        seen = set(ctx.vocab(o["slot"], o["study"])[0])
        walk_ids = C.walk_candidates(walks[k], o, F, args.min_score, args.walk_cands)[0]
        cands = [c["term_id"] for c in opened[k]["candidates"]]
        rtc = [cands[i] for i in np.argsort(-np.array(rer[k]), kind="stable")[:args.rtc]]
        lex = lexical(o["text"], idx) if o["slot"] != "biome" else []
        ids, src = new_candidates([("walk", walk_ids), ("rtc", rtc), ("lexical", lex)], seen, args.max_cands)
        fa = final[k]["arms"][FINAL_ARM[o["slot"]]]
        rows.append(dict(o, new=ids, sources=src, lexical=lex, seen_final=sorted({C.pick_of(fa)} & seen),
                         final_pick=C.pick_of(fa), walk_pick=C.walk_pick(walks[k]), rtc_pick=rtc[0] if rtc else None,
                         similar=opened[k].get("similar")))
    return rows, ctx


def run(args):
    rows, ctx = build(args)
    if args.limit:
        rows = [o for s in args.slots for o in [x for x in rows if x["slot"] == s][:args.limit]]
    client, opener, cache = jp.make_client(args)
    t0 = time.time()
    results, errors = jp.gather(rows, lambda o: ask(client, o, ctx, args), opener, args.workers)
    records = [r for r in results if r]
    n_in = sum(r["usage"]["in"] for r in records)
    print(f"new terms ({args.set}, {args.state} state): {len(records)} / {len(rows)} samples in {time.time() - t0:.0f}s, "
          f"{sum(r['requests'] for r in records):,} requests, {n_in:,} input tokens = ${n_in / 1e6 * jp.PRICE_IN:.2f}")
    by = {(o["slot"], o["sample_id"]): o for o in rows}
    for slot in args.slots:
        rs = [r for r in records if r["slot"] == slot]
        if not rs:
            continue
        o_ = [by[(slot, r["sample_id"])] for r in rs]
        un = np.array([o["gold"] not in ctx.vocab(slot, o["study"])[0] for o in o_])
        gin = np.array([o["gold"] in r["questions"]["new"]["cands"] for o, r in zip(o_, rs)])
        n = [len(r["questions"]["new"]["cands"]) for r in rs]
        print(f"  {slot:8} new candidates {np.mean(n):.1f} (max {max(n)}); gold among them on unseen-label samples "
              f"{gin[un].mean() if un.any() else float('nan'):.2f} (n {un.sum()}); final pick seen {np.mean([r['final_is_seen'] for r in rs]):.2f}")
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
def pick(q):
    c, p = q["cands"], q.get("probs") or []
    return c[int(np.argmax(p))] if c and p else None


def score(args):
    Fd = path(args.followups)
    _, ctx = C.load_ctx([f"{Fd}/inputs_{args.set}_topdown_open.json", f"{Fd}/inputs_{args.set}_open_similar.json"])
    pilot = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(f"{Fd}/{args.set}_topdown_open.jsonl")}
    runs = {}
    for f in args.responses:
        for r in jp.read_jsonl(f):
            runs.setdefault(r["state"], {})[(r["slot"], r["sample_id"])] = r
    report = {}
    for slot in SLOTS:
        keys = sorted(k for k in pilot if k[0] == slot and all(k in v for v in runs.values()))
        if not keys or not runs:
            continue
        ref = next(iter(runs.values()))
        gold = np.array([pilot[k]["gold"] for k in keys], object)
        studies = np.array([pilot[k]["study"] for k in keys])
        seen = [set(ctx.vocab(slot, pilot[k]["study"])[0]) for k in keys]
        unseen = np.array([g not in s for g, s in zip(gold, seen)])
        final = np.array([ref[k]["final_pick"] for k in keys], object)
        picks = {"final Choice (+ similar)": final,
                 "walk": np.array([ref[k]["walk_pick"] for k in keys], object),
                 "retrieve-then-choose + similar": np.array([ref[k]["rtc_pick"] for k in keys], object)}
        for st, v in runs.items():
            new = np.array([pick(v[k]["questions"]["new"]) for k in keys], object)
            mix = np.array([pick(v[k]["questions"]["mix"]) for k in keys], object)
            lex = [set(v[k]["lexical"]) for k in keys]
            picks[f"{st}: new only"] = new
            picks[f"{st}: mix"] = mix
            picks[f"{st}: new if written in the metadata, else final"] = np.array(
                [n if n in L else f for n, f, L in zip(new, final, lex)], object)
            picks[f"{st}: mix if new and written, else final"] = np.array(
                [m if (m not in s and m in L) else f for m, f, s, L in zip(mix, final, seen, lex)], object)
        gin = np.array([g in ref[k]["questions"]["new"]["cands"] for k, g in zip(keys, gold)])
        res = {}
        print(f"\n== {slot} ({args.set}; {len(keys)} samples, {unseen.sum()} with unseen labels; gold among the new "
              f"candidates on those {gin[unseen].mean() if unseen.any() else float('nan'):.2f}); exact, diff vs the final Choice (95% CI)")
        for subset, m in (("unseen labels", unseen), ("seen labels", ~unseen), ("all", np.ones(len(keys), bool))):
            if not m.any():
                continue
            row = {"n": int(m.sum()), "studies": int(len(set(studies[m])))}
            print(f"  [{subset}] n {row['n']} from {row['studies']} studies")
            for n, p in picks.items():
                e = p[m] == gold[m]
                d = jp.boot_diff(e, (final == gold)[m], studies[m])
                row[n] = {"exact": round(float(e.mean()), 3), "vs final": d,
                          "picks a new term": round(float(np.mean([x is not None and x not in s for x, s in zip(p[m], np.array(seen, object)[m])])), 3)}
                print(f"    {n:52} {e.mean():.3f}  {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]  new-term picks {row[n]['picks a new term']:.2f}")
            res[subset] = row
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
    s = sub.add_parser("score")
    for x in (r, s):
        x.add_argument("--set", choices=["gated", "random"], required=True)
        x.add_argument("--followups", default=E, help="folder with the pilots, inputs and results/")
    r.add_argument("--state", choices=["plain", "similar"], default="plain")
    r.add_argument("--final_state", default="similar", help="which final Choice run gives the final pick")
    r.add_argument("--curated", default=os.path.join(HERE, "curated_top_layer.tsv"))
    r.add_argument("--rtc", type=int, default=20, help="top retrieve-then-choose terms taken (then kept if new)")
    r.add_argument("--min_score", type=float, default=0.001)
    r.add_argument("--walk_cands", type=int, default=20)
    r.add_argument("--max_cands", type=int, default=30)
    r.add_argument("--slots", nargs="+", default=SLOTS)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--model", default="jev-1.14.0")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--api_key_path", default=C.LAB_KEY)
    r.add_argument("--fake", action="store_true")
    r.add_argument("--dry_run", action="store_true")
    r.add_argument("--output", required=True)
    r.add_argument("--cache", default=None, help="default: jev_cache.jsonl next to --output")
    s.add_argument("--responses", nargs="+", required=True, help="run outputs (one per state)")
    s.add_argument("--output", default=None)
    args = p.parse_args(argv)
    {"run": run, "score": score}[args.step](args)


if __name__ == "__main__":
    main()
