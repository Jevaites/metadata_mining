"""(API) Graded per-candidate judgments for set-valued output on unseen labels
(set-valued-design-graded-acceptability.md, free-tests-pooling-and-prototypes.md).

A Choice over candidates spreads one unit of probability over them: acceptable terms share it and "nothing fits" is
not expressible. Here each candidate gets its OWN question, "how does `term` relate to this sample's <slot>?", with
five mutually exclusive relations (exact / broader / too specific / related but not the slot / unrelated), so that
P(exact) and P(broader) are per-term judgments, plus one companion Noul "does any candidate name it?".

Candidate pool per sample-slot (order kept, <= --max_pool):
  walk        the stored base walk's final candidates (<= 30)
  retrieved   the sample's retrieval ranking, slot-valid answers, top 20
  prototype   top 20 by label + imagined keywords + parents (prototype_recall.py --export; slot-valid answers)
  mates       the top 5 (final without similar samples) of each other sample of the same study, most frequent first,
              <= 20
  broader     for the 5 most probable walk candidates (final without similar samples): their 3 nearest slot-valid
              is_a ancestors
Wordings (two questions per term, same request): a = the term with its synonyms / definition; b = + its broader term,
up to 5 narrower slot terms and up to 4 sibling terms (an exact-vs-broader judgment needs to know what is below).
State: the sample's metadata only (no similar samples: they pull unseen-label samples to familiar labels).

Steps:
  run    (API; Mac) one JSONL line per sample-slot whose gold is valid for the slot; --fake --dry_run for tokens and
         cost. Resumable through the request cache.
  score  (no API) pool recall; top-1 / hit@3 by P(exact) (wording a, b, mean) against the stored final Choice
         (without similar samples) on the same rows; AUROC of the top P(exact); label-held-out Platt calibration of
         P(exact); decoders: fixed top-3, adaptive 1-3 (P(at least one right) >= tau), one term by
         P(exact) + kappa P(broader); reviewer credit (IC, d 0.7 per extra term) and right-or-broader.

cd scripts/ontology_mapping; F=~/MicrobeAtlasProject/ontology_mapping/experiments/jev/followups; O=$F/results
python3 experiments/prototype_recall.py --sets unseen --export $F/prototype_ranks_unseen.json
python3 experiments/jev_graded.py run --pilot $F/unseen_walk_v2.jsonl --holdout $F/heldout_labels.json \
    --responses $O/unseensem_v2_base.jsonl --inputs $F/inputs_semantic.json --proto_ranks $F/prototype_ranks_unseen.json \
    --set unseen --fake --dry_run --output $O/unseen_graded.jsonl
(experiments/run_jev_followups.sh graded)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import jev_open_topdown as T  # noqa: E402
import jev_pilot as jp  # noqa: E402
import jev_questions as W  # noqa: E402
import jev_walk_v2 as V  # noqa: E402
from common import path  # noqa: E402
from rerank_prompt import count_tokens  # noqa: E402

RELS = ["exact", "broader", "too_specific", "related_not_slot", "unrelated"]
SHORT = {"biome": "biome (broad-scale environment)",
         "feature": "local environment (the environmental feature or host body part it was taken from)",
         "material": "environmental material (the material that was sampled)"}
CRITERIA = {
    "exact": "The term names the sample's {s} at the level of detail the metadata supports.",
    "broader": "The term is correct for the sample's {s} but more general than what the metadata states.",
    "too_specific": "The term is a narrower kind of the sample's {s} than the metadata supports: it adds detail the "
                    "metadata does not state.",
    "related_not_slot": "The term names something connected to the sample that is not its {s}: a neighbouring "
                        "environment, another part of the same host, or the sample's site instead of its material "
                        "(or the reverse).",
    "unrelated": "The term names an environment, body site or material the sample does not come from.",
}
SOURCES = ("walk", "retrieved", "prototype", "mates", "broader")


# ----------------------------------------------------------------------------- the questions (all wording here)
def relation_question(slot, label, about=None, nearby=None):
    instr = {"question": f"How does `term` relate to this sample's {SHORT[slot]}?", "term": label}
    if about:
        instr["about_the_term"] = about
    if nearby:
        instr["nearby_terms_in_the_ontology"] = nearby
    return {"type": "choice", "instructions": instr,
            "criteria": {r: CRITERIA[r].format(s=SHORT[slot]) for r in RELS}}


def any_fits_question(slot, labels):
    return {"type": "noul",
            "instructions": {"question": f"Does any term in `candidate_terms` name this sample's {SHORT[slot]} at the "
                                         f"level of detail the metadata supports?",
                             "candidate_terms": "; ".join(labels)},
            "criteria": {"true": "One of the candidate terms names the sample's environment, body site or material "
                                 "as specifically as the metadata allows.",
                         "false": "Every candidate term names something else, or is only more general or more "
                                  "specific than what the metadata states."}}


# ----------------------------------------------------------------------------- the pool
def nearest_parent(t, ctx):
    ps = [p for p in ctx.terms.get(t, {}).get("parents", []) if p in ctx.terms]
    return max(ps, key=lambda p: (len(ctx.anc.get(p, ())), p)) if ps else None


def neighbours(t, ctx, answers, children_of, pool=(), n_narrow=5, n_sib=4):
    """{broader term, narrower terms, sibling terms} labels (slot-valid answers only for narrower / siblings; terms
    also in the candidate pool first, then alphabetical)."""
    out = {}
    inpool = set(pool)
    key = lambda c: (c not in inpool, ctx.label(c))  # noqa: E731
    p = nearest_parent(t, ctx)
    if p:
        out["broader_term"] = ctx.label(p)
    kids = sorted((c for c in children_of.get(t, ()) if c in answers), key=key)[:n_narrow]
    if kids:
        out["narrower_terms"] = "; ".join(ctx.label(c) for c in kids)
    if p:
        sib = sorted((c for c in children_of.get(p, ()) if c in answers and c != t), key=key)[:n_sib]
        if sib:
            out["sibling_terms"] = "; ".join(ctx.label(c) for c in sib)
    return out or None


def build_pool(rec, o, mates, proto, answers, anc, max_pool=80, proto_variant="label_llm_kw_parents"):
    """-> (pool ids, {id: [sources]})."""
    walk = list(rec["cands"])
    plain = np.asarray((rec.get("final_plain") or rec.get("final") or {}).get("probs") or [], float)
    ret = [t for t in (o.get("retrieved") or []) if t in answers][:20]
    pro = [t for t in (proto or {}).get(proto_variant, []) if t in answers][:20]
    freq = {}
    for m in mates:
        mp = np.asarray((m.get("final_plain") or m.get("final") or {}).get("probs") or [], float)
        for i in np.argsort(-mp, kind="stable")[:5]:
            t = m["cands"][i]
            freq[t] = freq.get(t, 0) + 1
    mt = [t for t in sorted(freq, key=lambda t: -freq[t]) if t in answers][:20]
    top = [walk[i] for i in np.argsort(-plain, kind="stable")[:5]] if len(plain) == len(walk) else walk[:5]
    br = []
    for c in top:
        up = sorted((a for a in anc.get(c, ()) if a in answers), key=lambda a: (-len(anc.get(a, ())), a))[:3]
        br += up
    src = {}
    for name, lst in zip(SOURCES, (walk, ret, pro, mt, br)):
        for t in lst:
            src.setdefault(t, []).append(name)
    pool = list(src)[:max_pool]
    return pool, {t: src[t] for t in pool}


_CHILDREN = {}


def _children(ctx):
    if id(ctx) not in _CHILDREN:
        kids = {}
        for t, v in ctx.terms.items():
            for p in v.get("parents", []):
                kids.setdefault(p, set()).add(t)
        _CHILDREN[id(ctx)] = kids
    return _CHILDREN[id(ctx)]


# ----------------------------------------------------------------------------- one sample
async def ask(client, o, rec, mates, proto, F, args):
    slot, ctx = o["slot"], F.ctx
    tr = F.tree(V.tree_name(F, slot), slot, o["study"])
    answers = tr["answers"]
    children_of = _children(ctx)
    pool, src = build_pool(rec, o, mates, proto, answers, ctx.anc, args.max_pool)
    state = W.state(o["text"])
    st_tok = count_tokens(json.dumps(state))
    qs = {}
    for i, t in enumerate(pool):
        about = W.describe(ctx.terms.get(t, {}))
        if "a" in args.wordings:
            q = relation_question(slot, ctx.label(t), about)
            qs[f"t{i}_a"] = (q, count_tokens(json.dumps(q)))
        if "b" in args.wordings:
            q = relation_question(slot, ctx.label(t), about, neighbours(t, ctx, answers, children_of, pool))
            qs[f"t{i}_b"] = (q, count_tokens(json.dumps(q)))
    q = any_fits_question(slot, [ctx.label(t) for t in pool])
    qs["any"] = (q, count_tokens(json.dumps(q)))
    out = {"slot": slot, "sample_id": o["sample_id"], "study": o["study_code"], "pool": pool, "sources": src,
           "rel": {w: [None] * len(pool) for w in args.wordings}, "any_fits": None, "usage": {"in": 0},
           "requests": 0, "too_long": []}
    answers_ = {}
    while qs:
        try:
            for g in T.split_requests(qs, st_tok):
                for r in await V.send_group_to(client, state, g):
                    answers_.update(r.answers)
                    out["usage"]["in"] += jp.usage_in(r)
                    out["requests"] += 1
            break
        except V.TooLong as e:
            out["too_long"].append(e.key)
            qs = {k: v for k, v in qs.items() if k != e.key}
    for k, a in answers_.items():
        if k == "any":
            out["any_fits"] = round(float(a.noul), 4)
            continue
        i, w = k[1:].split("_")
        out["rel"][w][int(i)] = [round(float(a.probabilities.get(r, 0.0)), 4) for r in RELS]
    return out


def run(args):
    want = {"wordings": list(args.wordings), "max_pool": args.max_pool, "model": args.model,
            "source": V.md5_of(args.responses), "pilot": V.md5_of(args.pilot), "proto": V.md5_of(args.proto_ranks),
            "code": V.md5_of(os.path.join(HERE, "jev_graded.py"))}
    lock, group = V.load_lockbox(args.lockbox), V.load_groups(args.project_groups)
    inputs = V.apply_holdout(json.load(open(path(args.inputs))), V.load_holdout(args.holdout))
    dev = V.dev_inputs(inputs, lock, group)
    valid = V.load_slot_graph(args.inputs)
    recs = {(r["slot"], r["sample_id"]): r for r in jp.read_jsonl(args.responses) if r.get("final")}
    proto = json.load(open(path(args.proto_ranks))) if args.proto_ranks else {}
    pilot = [o for o in jp.read_jsonl(args.pilot) if o["slot"] in args.slots and (o["slot"], o["sample_id"]) in recs
             and o["gold"] in valid[o["slot"]]]
    if args.limit:
        pilot = [o for s in args.slots for o in [x for x in pilot if x["slot"] == s][:args.limit]]
    if any(o["study"] in lock for o in pilot):
        raise SystemExit("this set holds lockbox samples: jev_graded is a development step")
    if args.proto_ranks:
        miss = [o for o in pilot if f"{args.set}|{o['slot']}|{o['sample_id']}" not in proto]
        if miss:
            raise SystemExit(f"{len(miss)} samples have no prototype ranks in {args.proto_ranks} (e.g. "
                             f"{miss[0]['sample_id']}): rerun prototype_recall.py --sets {args.set} --export ...")
    if not (args.force or args.dry_run) and os.path.exists(path(args.output)):
        have = {(r["slot"], r["sample_id"]) for r in jp.read_jsonl(args.output) if r.get("settings") == want}
        if all((o["slot"], o["sample_id"]) in have for o in pilot):
            print(f"graded: {args.output} is complete with the same settings: not rerun (--force to rerun)")
            return
    by_study = {}
    for o in jp.read_jsonl(args.pilot):
        k = (o["slot"], o["sample_id"])
        if k in recs:
            by_study.setdefault((o["slot"], o["study"]), []).append(recs[k])
    mates = {(o["slot"], o["sample_id"]): [m for m in by_study.get((o["slot"], o["study"]), [])
                                           if m["sample_id"] != o["sample_id"]] for o in pilot}
    pilot = [dict(o, study=group.get(o["study"], o["study"]), study_code=o["study"]) for o in pilot]
    Fs = V.forests(dev, args, {"part_of": False})
    client, opener, cache = jp.make_client(args)
    t0 = time.time()
    results, errors = jp.gather(pilot, lambda o: ask(client, o, recs[(o["slot"], o["sample_id"])],
                                                     mates[(o["slot"], o["sample_id"])],
                                                     proto.get(f"{args.set}|{o['slot']}|{o['sample_id']}"),
                                                     Fs[o["slot"]], args), opener, args.workers)
    out = [r for r in results if r]
    for r in out:
        r["settings"] = want
    n_in = sum(r["usage"]["in"] for r in out)
    n_q = sum(len(r["pool"]) * len(args.wordings) + 1 for r in out)
    print(f"graded ({', '.join(args.wordings)}): {len(out)} / {len(pilot)} sample-slots in {time.time() - t0:.0f}s, "
          f"{n_q:,} questions, {sum(r['requests'] for r in out):,} requests, mean pool "
          f"{np.mean([len(r['pool']) for r in out]):.1f}, {n_in:,} input tokens = ${n_in / 1e6 * jp.PRICE_IN:.2f}")
    if args.fake and args.dry_run:
        print("  o200k estimate with fake answers (state counted once per request; if Jev bills it per question: "
              f"{getattr(client, 'tokens_per_question', 0):,} tokens = "
              f"${getattr(client, 'tokens_per_question', 0) / 1e6 * jp.PRICE_IN:.2f})")
    if any(r["too_long"] for r in out):
        print(f"  {sum(len(r['too_long']) for r in out)} questions too long for Jev (left out)")
    if cache:
        print(f"  cache {cache.path}: {cache.hits} replayed, {cache.misses} new requests "
              f"({cache.new_tokens:,} tokens = ${cache.new_tokens / 1e6 * jp.PRICE_IN:.2f} spent now)")
    if not args.dry_run:
        with open(path(args.output), "w") as handle:
            for r in out:
                handle.write(json.dumps(r) + "\n")
        print(f"  wrote {args.output}")
    if errors:
        raise SystemExit(f"graded: {len(errors)} samples failed, e.g. {errors[0]}; rerun the same command (answered "
                         f"requests come from the cache)")


# ----------------------------------------------------------------------------- score (no API)
def _credit(S, g, P, ic, d=0.7):
    """(reviewer credit of set S for gold g, right-or-broader, gold exactly in S)."""
    best, cov, ex = 0.0, False, False
    for t in S:
        if P.correct(t, g):
            c, cov, ex = 1.0, True, True
        elif t in P.anc.get(g, ()):
            c, cov = (min(1.0, ic(t) / ic(g)) if ic(g) > 0 else 0.0), True
        else:
            c = 0.0
        best = max(best, c)
    return (best * d ** (len(S) - 1) if S else 0.0), cov, ex


def _platt_fit(x, y, iters=300, lr=0.1):
    """Logistic regression on one feature (logit of P(exact)) by Newton steps -> (a, b)."""
    a, b = 1.0, 0.0
    for _ in range(50):
        z = a * x + b
        p = 1 / (1 + np.exp(-z))
        g = np.array([((p - y) * x).sum(), (p - y).sum()])
        w = p * (1 - p)
        H = np.array([[(w * x * x).sum(), (w * x).sum()], [(w * x).sum(), w.sum()]]) + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-8:
            break
    return a, b


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def score(args):
    import jev_conformal as C
    ctx, F, group, valid, rctx = C.load_ctx()
    P = C.Prep(ctx, F, rctx)
    ics = {s: V.ic_function(rctx, s) for s in ("biome", "feature", "material")}
    pilot = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(args.pilot)}
    base = {(r["slot"], r["sample_id"]): r for r in jp.read_jsonl(args.responses)}
    G = [r for r in jp.read_jsonl(args.graded) if (r["slot"], r["sample_id"]) in pilot]
    res = {}
    for slot in args.slots:
        rows = []
        for r in G:
            if r["slot"] != slot:
                continue
            o, b = pilot[(slot, r["sample_id"])], base[(slot, r["sample_id"])]
            if o["gold"] not in valid[slot]:
                continue
            g = o["gold"]
            pool = r["pool"]
            rel = {}
            for w, M in r["rel"].items():
                rel[w] = np.array([m if m is not None else [0, 0, 0, 0, 1] for m in M], float)
            if len(rel) > 1:
                rel["mean"] = np.mean([rel[w] for w in list(r["rel"])], axis=0)
            ok = np.array([P.correct(t, g) for t in pool])
            walk = list(b["cands"])
            pp = np.asarray((b.get("final_plain") or b["final"])["probs"], float)
            ps = np.asarray(b["final"]["probs"], float)
            rows.append(dict(r=r, o=o, g=g, pool=pool, rel=rel, ok=ok, walk=walk, pp=pp, ps=ps,
                             group=group.get(o["study"], o["study"]), in_walk=np.array([t in set(walk) for t in pool])))
        if not rows:
            continue
        ic = ics[slot]
        out = {"n": len(rows), "labels": len({x["g"] for x in rows}),
               "pool size": float(np.mean([len(x["pool"]) for x in rows])),
               "gold in pool": float(np.mean([x["ok"].any() for x in rows])),
               "gold in walk candidates": float(np.mean([any(P.correct(t, x["g"]) for t in x["walk"]) for x in rows]))}
        for src in SOURCES:
            out[f"gold found by {src}"] = float(np.mean([any(P.correct(t, x["g"]) and src in x["r"]["sources"][t]
                                                             for t in x["pool"]) for x in rows]))
        groups = [x["group"] for x in rows]
        labs = np.array([x["g"] for x in rows])

        def macro(v):
            v = np.asarray(v, float)
            return float(np.mean([v[labs == l].mean() for l in set(labs)]))
        # baselines: the stored final Choice over the walk candidates
        base_top = {}
        for name, key in (("final plain", "pp"), ("final with similar", "ps")):
            order = [np.argsort(-x[key], kind="stable") for x in rows]
            t1 = [any(P.correct(t, x["g"]) for t in [x["walk"][o_[0]]]) for x, o_ in zip(rows, order)]
            h3 = [any(P.correct(x["walk"][i], x["g"]) for i in o_[:3]) for x, o_ in zip(rows, order)]
            c3 = [_credit([x["walk"][i] for i in o_[:3]], x["g"], P, ic) for x, o_ in zip(rows, order)]
            base_top[name] = np.array(t1)
            out[f"{name}: top1"], out[f"{name}: top1 macro"], out[f"{name}: hit@3"] = np.mean(t1), macro(t1), np.mean(h3)
            out[f"{name}: top3 credit"] = float(np.mean([c[0] for c in c3]))
            out[f"{name}: top1 credit"] = float(np.mean([_credit([x["walk"][o_[0]]], x["g"], P, ic)[0]
                                                         for x, o_ in zip(rows, order)]))
            out[f"{name}: AUROC top prob"] = C.auroc(t1, [x[key].max() for x in rows])
        for w in rows[0]["rel"]:
            pe = [x["rel"][w][:, 0] for x in rows]
            pb = [x["rel"][w][:, 1] for x in rows]
            order = [np.argsort(-p, kind="stable") for p in pe]
            t1 = np.array([bool(x["ok"][o_[0]]) for x, o_ in zip(rows, order)])
            h3 = [bool(x["ok"][o_[:3]].any()) for x, o_ in zip(rows, order)]
            pre = f"P(exact) {w}"
            out[f"{pre}: top1"], out[f"{pre}: top1 macro"], out[f"{pre}: hit@3"] = float(t1.mean()), macro(t1), float(np.mean(h3))
            out[f"{pre}: top1 - final plain"] = C.boot_diff(t1, base_top["final plain"], groups)
            out[f"{pre}: hit@3 - final plain hit@3"] = C.boot_diff(
                h3, [any(P.correct(x["walk"][i], x["g"]) for i in np.argsort(-x["pp"], kind="stable")[:3]) for x in rows], groups)
            # the same question, restricted to the walk's candidates (pool effect vs question effect)
            tw = [bool(x["ok"][np.where(x["in_walk"], p, -1).argmax()]) for x, p in zip(rows, pe)]
            out[f"{pre}: top1 over walk candidates only"] = float(np.mean(tw))
            out[f"{pre}: AUROC top P(exact)"] = C.auroc(t1, [p.max() for p in pe])
            out[f"{pre}: AUROC any_fits"] = C.auroc(t1, [x["r"]["any_fits"] or 0 for x in rows])
            # Platt calibration of candidate P(exact), cross-fitted with whole gold labels held out
            ul = sorted(set(labs))
            rng = np.random.default_rng(0)
            fold = {l: i % 5 for i, l in enumerate(rng.permutation(ul))}
            cal = [None] * len(rows)
            for f in range(5):
                tr = [i for i, x in enumerate(rows) if fold[x["g"]] != f]
                xs = np.concatenate([_logit(pe[i]) for i in tr])
                ys = np.concatenate([rows[i]["ok"].astype(float) for i in tr])
                a, b0 = _platt_fit(xs, ys)
                for i, x in enumerate(rows):
                    if fold[x["g"]] == f:
                        cal[i] = 1 / (1 + np.exp(-(a * _logit(pe[i]) + b0)))
            tops = np.array([c.max() for c in cal])
            for lo, hi in ((0, .3), (.3, .6), (.6, 1.01)):
                m = (tops >= lo) & (tops < hi)
                out[f"{pre}: calibrated top in [{lo},{hi}): share / right"] = [float(m.mean()),
                                                                              float(t1[m].mean()) if m.any() else None]
            # decoders
            for name, sets in (
                    ("top-3", [[x["pool"][i] for i in o_[:3]] for x, o_ in zip(rows, order)]),
                    ("top-1", [[x["pool"][o_[0]]] for x, o_ in zip(rows, order)]),
                    ("one term by P(exact) + 0.5 P(broader)",
                     [[x["pool"][int(np.argmax(e + 0.5 * bb))]] for x, e, bb in zip(rows, pe, pb)])):
                c = [_credit(S, x["g"], P, ic) for S, x in zip(sets, rows)]
                out[f"{pre}: {name}: credit / right-or-broader / exact in set"] = [
                    float(np.mean([v[0] for v in c])), float(np.mean([v[1] for v in c])), float(np.mean([v[2] for v in c]))]
            for tau in (0.5, 0.7, 0.8):
                sets = []
                for x, o_, cl in zip(rows, order, cal):
                    S, miss = [], 1.0
                    for i in o_[:3]:
                        S.append(x["pool"][i])
                        miss *= 1 - cl[i]
                        if 1 - miss >= tau:
                            break
                    sets.append(S)
                c = [_credit(S, x["g"], P, ic) for S, x in zip(sets, rows)]
                out[f"{pre}: adaptive 1-3 tau {tau}: credit / right-or-broader / exact in set / terms"] = [
                    float(np.mean([v[0] for v in c])), float(np.mean([v[1] for v in c])),
                    float(np.mean([v[2] for v in c])), float(np.mean([len(S) for S in sets]))]
        res[slot] = out
        print(f"\n== {slot}: n {out['n']} ({out['labels']} labels), pool {out['pool size']:.0f} terms, gold in pool "
              f"{out['gold in pool']:.2f} (walk {out['gold in walk candidates']:.2f})")
        for k, v in out.items():
            if k not in ("n", "labels", "pool size", "gold in pool", "gold in walk candidates"):
                print(f"  {k}: {v if not isinstance(v, float) else round(v, 3)}")
    with open(path(args.output), "w") as handle:
        json.dump(res, handle, indent=1, default=float)
    print("wrote", args.output)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", required=True, help="set name in --proto_ranks keys (unseen, gated, random)")
    r.add_argument("--pilot", required=True)
    r.add_argument("--responses", required=True, help="the stored base walk run of the semantic layer")
    r.add_argument("--inputs", required=True)
    r.add_argument("--holdout", default=None)
    r.add_argument("--proto_ranks", default=None, help="prototype_recall.py --export output")
    r.add_argument("--wordings", nargs="+", default=["a", "b"])
    r.add_argument("--max_pool", type=int, default=80)
    r.add_argument("--slots", nargs="+", default=["biome", "feature", "material"])
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--curated", default=os.path.join(HERE, "curated_top_layer.tsv"))
    r.add_argument("--model", default="jev-1.14.0")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--api_key_path", default="~/MicrobeAtlasProject/jev_api_key_lab")
    r.add_argument("--fake", action="store_true")
    r.add_argument("--dry_run", action="store_true")
    r.add_argument("--force", action="store_true")
    r.add_argument("--lockbox", default=V.LOCKBOX)
    r.add_argument("--project_groups", default=V.GROUPS)
    r.add_argument("--output", required=True)
    r.add_argument("--cache", default=None)
    sc = sub.add_parser("score")
    sc.add_argument("--pilot", required=True)
    sc.add_argument("--responses", required=True, help="the stored base walk run (baseline final Choices)")
    sc.add_argument("--graded", required=True)
    sc.add_argument("--slots", nargs="+", default=["biome", "feature", "material"])
    sc.add_argument("--output", required=True)
    args = p.parse_args(argv)
    {"run": run, "score": score}[args.step](args)


if __name__ == "__main__":
    main()
