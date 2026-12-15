#!/usr/bin/env python3
"""
Four fixes for the clear errors the blind judge found on unseen labels (claude/misses-judge-analysis.md), each tested
alone and all together. They are tested on the final Choice WITHOUT similar samples (final plain: the unseen-label
pick), over the candidates of the stored base walks (semantic layer; the w30 list of `jev_walk_v2.py finals`). No
walk question is asked again.

Arms (each compared with `base`, re-asked in the same request as the fixes so they share any packaging noise; the
stored final Choice gives the noise floor):
  base          the walk's final Choice: state = the sample's metadata; options = the walk's <= 30 candidates with
                synonyms and the definition cut at 220 characters
  stated_state  fix 1a: + a state field holding the submitter's own annotation of the slot (env_local_scale,
                environment (feature) ...: MIxS or GOLD keys), as given. It stays in the metadata too.
  stated_cands  fix 1b: + the slot-valid ontology terms that this annotation or isolation_source names exactly (label,
                synonym or ontology id; <= 3), as extra candidates at seeded positions. The original options keep
                their order.
  stated        fix 1: both
  defs          fix 2: options with the whole definition and every synonym (the full term table)
  taxon         fix 3: code drops a UBERON / PO candidate when Jev says the sample was taken from an organism (Noul
                >= 0.7) and that kind of organism lacks the structure (Noul < 0.3); base's probabilities, renormalised
  split         fix 4: the state splits the record into the sample's own fields and the study's fields (title,
                abstract, project ...), so study-level text is not read as a description of the sample
  all           1 + 2 + 4 in one question, then the taxon filter
Requests per sample-slot (questions that share a state go together): base state [base, stated_cands, defs, Nouls];
+ annotation [stated_state, stated]; split [split]; split + annotation [all]. A state equal to base's (no annotation,
no study field) is not asked again: that arm takes base's (or stated_cands') answer.

Steps:
  check  (no API) how often each fix applies (annotation present; terms matched and their source; matched = gold;
         gold in the list before / after; candidates whose text is cut; UBERON / PO candidates; study fields), per
         set and slot, and for each of the judge's errors.
  run    (API, on your Mac) one set -> one JSONL line per sample-slot. --fake --dry_run: tokens and cost.
  score  (no API) per arm, set and slot: top-1 (gold or twin) and right-or-broader, difference vs base with a 95 %
         project-group bootstrap, flips gained / lost; the same on the subset each fix targets; the judge's errors
         fixed. Exploratory: no multiple-testing correction.

cd scripts/ontology_mapping; X=~/MicrobeAtlasProject/ontology_mapping/experiments; R=$X/jev/followups/review
python3 experiments/miss_fixes.py check --judge_items $R/judge_items.jsonl --judge_raw $R/judge_raw.jsonl
python3 experiments/miss_fixes.py run --set unseen --fake --dry_run
python3 experiments/miss_fixes.py run --set unseen        (then gated, random)
python3 experiments/miss_fixes.py score --judge_items $R/judge_items.jsonl --judge_raw $R/judge_raw.jsonl
"""
import argparse
import json
import os
import re
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import SLOTS, path, read_tsv  # noqa: E402
from _setup import DEFAULTS  # noqa: E402
import jev_walk_v2 as V  # noqa: E402
import jev_pilot as jp  # noqa: E402
import jev_open_topdown as T  # noqa: E402
import jev_questions as W  # noqa: E402
from rerank_prompt import count_tokens  # noqa: E402

F_DIR = "~/MicrobeAtlasProject/ontology_mapping/experiments/jev/followups"
O = F_DIR + "/results"
SEM = F_DIR + "/inputs_semantic.json"
SETS = {"unseen": (F_DIR + "/unseen_walk_v2.jsonl", O + "/unseensem_v2_base.jsonl", F_DIR + "/heldout_labels.json"),
        "gated": (F_DIR + "/gated_walk_v2.jsonl", O + "/gatedsem_v2_base.jsonl", None),
        "random": (F_DIR + "/random_walk_v2.jsonl", O + "/randomsem_v2_base.jsonl", None)}
ARMS = ("base", "stated_state", "stated_cands", "stated", "defs", "taxon", "split", "all")
EXT_ARMS = {"stated_cands", "stated", "all"}  # arms over the extended list (w30 + stated terms)
FIX_OF = {"stated_state": "1a", "stated_cands": "1b", "stated": "1", "defs": "2", "taxon": "3", "split": "4",
          "all": "1+2+3+4"}

# the submitter's own annotation of each slot (MIxS 4-6 and older, GOLD / ENA labels), lower case
SLOT_KEYS = {
    "biome": {"env_biome", "env_broad_scale", "environment (biome)", "biome", "broad-scale environmental context"},
    "feature": {"env_feature", "env_local_scale", "environment (feature)", "feature", "local environmental context"},
    "material": {"env_material", "env_medium", "environment (material)", "material", "environmental medium"},
}
SOURCE_KEYS = {"isolation_source", "isolation source"}  # names a place or material; used for candidates only
STUDY_KEYS = {"study_title", "study_abstract", "study_description", "study name", "study_name", "project name",
              "project_name", "project_description", "parent_bioproject", "bioproject", "investigation type",
              "investigation_type", "citation"}
MAX_ADD = 3
CUT_DEF, CUT_SYN = 220, 3  # the inputs' term text (jev_walk_v2.py full_terms)
ID_RE = re.compile(r"\b(ENVO|UBERON|PO|FOODON)[:_ ](\d{5,8})\b", re.I)
ANN_FIELD = "{}_given_by_the_submitter"
STUDY_FIELD = "study_metadata_shared_by_all_its_samples"
HOST_Q = {"type": "noul",
          "instructions": "Was this sample taken from an organism: its body, a body part, a body fluid or a body product?",
          "criteria": {"true": "The sample was taken from an animal, a plant or another organism, for example gut "
                               "contents, skin, blood, feces, a leaf or a fish's muscle.",
                       "false": "The sample was taken from the environment, such as water, soil, sediment, air or a "
                                "built surface."}}


# ----------------------------------------------------------------------------- pure helpers
def norm(s):
    """Lower case, ontology ids and punctuation removed, '_' as a space: 'Marine_biome (ENVO:00000447)' -> 'marine
    biome'."""
    s = ID_RE.sub(" ", s or "").replace("_", " ").lower()
    s = re.sub(r"[^a-z0-9/\- ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def annotation(fields, slot):
    """The submitter's own annotation of the slot: {key: value} for the slot's MIxS / GOLD keys in the record."""
    return {k: v for k, v in fields.items() if k.strip().lower() in SLOT_KEYS[slot] and str(v).strip()}


def name_index(table):
    """{normalised label or synonym: [term ids]} over the term table {id: (label, synonyms, definition)}."""
    idx = {}
    for t, (lab, syns, _) in table.items():
        for n in [lab] + list(syns):
            k = norm(n)
            if k and t not in idx.setdefault(k, []):
                idx[k].append(t)
    return idx


def stated_terms(fields, slot, index, allowed):
    """Allowed terms the record names exactly for the slot: ontology ids, then exact label / synonym matches of the
    whole value or of its parts (split at '|' and ','). The slot's own annotation first, then isolation_source.
    -> [(term, record key)] without repeats."""
    out, seen = [], set()
    for keys in (SLOT_KEYS[slot], SOURCE_KEYS):
        for k, v in fields.items():
            if k.strip().lower() not in keys:
                continue
            v = str(v)
            found = [f"{m[1].upper()}_{m[2]}" for m in ID_RE.finditer(v)]
            for p in [v] + re.split(r"\s*[|,]\s*", v):
                found += index.get(norm(p), [])
            for t in found:
                if t in allowed and t not in seen:
                    seen.add(t)
                    out.append((t, k))
    return out


def annotated_state(state, ann, slot):
    """state + one field with the slot's annotation (distinct values joined by ' | '); unchanged without one."""
    if not ann:
        return state
    vals = list(dict.fromkeys(str(v).strip() for v in ann.values()))
    return dict(state, **{ANN_FIELD.format(W.MIXS[slot]): " | ".join(vals)})


def split_state(state):
    """The base state with the study-level fields moved from sample_metadata to their own field."""
    meta = state["sample_metadata"]
    study = {k: v for k, v in meta.items() if k.strip().lower() in STUDY_KEYS}
    if not study:
        return state
    out = {"sample_metadata": {k: v for k, v in meta.items() if k.strip().lower() not in STUDY_KEYS},
           STUDY_FIELD: study}
    out.update({k: v for k, v in state.items() if k != "sample_metadata"})
    return out


def ext_order(base_order, n_base, n_new, seed):
    """The base option order with the n_new extra options (indices n_base..) inserted at seeded positions."""
    rng = np.random.default_rng(jp.stable_seed(*seed, "ext"))
    order = list(base_order)
    for j in range(n_new):
        order.insert(int(rng.integers(0, len(order) + 1)), n_base + j)
    return order


def structure_q(label, definition):
    s = {"label": label}
    if definition:
        s["definition"] = definition
    return {"type": "noul",
            "instructions": {"question": "Does the kind of organism this sample was taken from have `structure`?",
                             "structure": s},
            "criteria": {"true": "Organisms of that kind have this structure, for example a fish has fins and a cow "
                                 "has a rumen.",
                         "false": "Organisms of that kind do not have this structure, for example a bird has no teeth "
                                  "and a plant has no stomach."}}


def is_anatomy(t):
    return t.startswith(("UBERON_", "PO_"))


def taxon_drop(cands, host, has, yes=W.NOUL_YES, no=W.NOUL_NO):
    """Truth table of fix 3: drop a candidate only when the sample is from an organism (host >= yes) and that kind of
    organism lacks the structure (has < no). Unsettled answers keep it."""
    if host is None or host < yes:
        return set()
    return {t for t in cands if has.get(t) is not None and has[t] < no}


def filtered(p, cands, drop):
    """Probabilities with the dropped candidates removed and the rest renormalised (unchanged if all would go)."""
    p = np.asarray(p, float)
    keep = np.array([c not in drop for c in cands])
    if not keep.any() or p[keep].sum() <= 0:
        return p
    q = np.where(keep, p, 0.0)
    return q / q.sum()


def arm_probs(probs, arm, nouls_drop, lists):
    """Probabilities of an arm, with the equivalences of arms not asked (a state equal to base's) and the taxon filter
    applied (taxon = filtered base; all = filtered all)."""
    if arm == "taxon":
        return filtered(probs["base"], lists["w30"], nouls_drop)
    p = probs[arm]
    if arm == "all":
        p = filtered(p, lists["ext"], nouls_drop)
    return np.asarray(p, float)


# ----------------------------------------------------------------------------- shared setup
def load_table(p):
    df = read_tsv(p)
    df = df[df["obsolete"] != "True"]
    return {t: (str(lab), [s for s in str(syn).split("||") if s and s != "nan"], "" if str(d) == "nan" else str(d))
            for t, lab, syn, d in zip(df["term_id"], df["label"], df["synonyms"], df["definition"])}


def setup(name, args):
    """The set's sample-slots that score (gold valid for the slot, a stored walk with candidates), as `finals` sees
    them (study -> project group, held-out labels removed on the unseen set), and the forests."""
    pilot_p, resp_p, hold_p = SETS[name]
    recs = {(r["slot"], r["sample_id"]): r for r in jp.read_jsonl(resp_p) if r["slot"] in args.slots}
    valid = V.load_slot_graph(SEM)
    lock, group = V.load_lockbox(V.LOCKBOX), V.load_groups(V.GROUPS)
    pilot = []
    for o in jp.read_jsonl(pilot_p):
        r = recs.get((o["slot"], o["sample_id"]))
        if r is None or not r.get("cands") or not r.get("final") or o["gold"] not in valid[o["slot"]]:
            continue
        if o["study"] in lock:
            raise SystemExit("this set holds lockbox samples: miss_fixes is a development step")
        pilot.append(dict(o, study=group.get(o["study"], o["study"]), study_code=o["study"]))
    if args.limit:
        pilot = [o for s in args.slots for o in [x for x in pilot if x["slot"] == s][:args.limit]]
    inputs = V.apply_holdout(json.load(open(path(SEM))), V.load_holdout(hold_p))
    Fs = V.forests(V.dev_inputs(inputs, lock, group), SimpleNamespace(curated=os.path.join(HERE, "curated_top_layer.tsv")),
                   {"part_of": False})
    return pilot, recs, Fs, valid


def lists_of(o, rec, F, R, valid):
    """-> (w30, ext, stated [(term, key)], added, annotation, the base arm's config)."""
    cfg = V.arm_config(rec["arm"])
    tr = F.tree(V.tree_name(F, o["slot"]), o["slot"], o["study"])
    w30 = V.final_lists(rec, o, tr["answers"], ["w30"])["w30"]
    fields = W.metadata_fields(o["text"])
    allowed = valid[o["slot"]] | set(tr["answers"])
    st = stated_terms(fields, o["slot"], R.index, allowed)
    added = [t for t, _ in st if t not in w30][:MAX_ADD]
    return w30, w30 + added, st, added, annotation(fields, o["slot"]), cfg


def full_desc(t, ctx, table):
    x = dict(ctx.terms.get(t, {}))
    if t in table:
        x["synonyms"], x["definition"] = table[t][1], table[t][2]
    return W.describe(x)


def is_cut(t, ctx, table):
    if t not in table:
        return False
    syn, d = table[t][1], table[t][2]
    return len(d) > CUT_DEF or len(syn) > CUT_SYN


# ----------------------------------------------------------------------------- run
async def ask_sample(client, o, rec, F, R, valid, args):
    ctx, slot = F.ctx, o["slot"]
    w30, ext, st, added, ann, cfg = lists_of(o, rec, F, R, valid)
    seed = (args.seed, slot, o["sample_id"], "v2final")  # as jev_walk_v2.py finals: order 0 is its o0
    order0 = jp.orders(len(w30), 3, seed)[0]
    orde = ext_order(order0, len(w30), len(added), seed)
    instr = W.which_term(slot, False)
    nw, ne = jp.option_names(w30, ctx), jp.option_names(ext, ctx)
    base_d = [V.describe_term(t, ctx, cfg) for t in w30]
    ext_d = [V.describe_term(t, ctx, cfg) for t in ext]
    full_e = [full_desc(t, ctx, R.table) for t in ext]
    q = {"base": jp.choice_question(instr, nw, base_d, order0),
         "ext": jp.choice_question(instr, ne, ext_d, orde),
         "defs": jp.choice_question(instr, nw, full_e[:len(w30)], order0),
         "all": jp.choice_question(instr, ne, full_e, orde)}
    S0 = V.walk_state(o, cfg, similar=False)
    S1 = annotated_state(S0, ann, slot)
    S2 = split_state(S0)
    S3 = annotated_state(S2, ann, slot)
    plan = [(S0, {"base": q["base"], "defs": q["defs"]})]  # (state, {arm: question}), merged when states are equal
    if added:
        plan[0][1]["stated_cands"] = q["ext"]
    anat = [t for t in ext if is_anatomy(t)]
    nouls = {}
    if anat:
        nouls = {"host": HOST_Q}
        for i, t in enumerate(anat):
            lab, _, d = R.table.get(t, (ctx.label(t), [], ""))
            nouls[f"has_{i}"] = structure_q(lab, d)
    if ann:
        plan.append((S1, {"stated_state": q["base"], **({"stated": q["ext"]} if added else {})}))
    if S2 is not S0:
        plan.append((S2, {"split": q["base"]}))
    plan.append((S3, {"all": q["all"]}))
    out = {"slot": slot, "sample_id": o["sample_id"], "study": o["study_code"], "group": o["study"], "gold": o["gold"],
           "lists": {"w30": w30, "ext": ext}, "stated": st, "added": added, "annotation": ann,
           "study_fields": S2 is not S0, "cut_terms": sum(is_cut(t, ctx, R.table) for t in w30),
           "probs": {}, "nouls": {}, "drop": [], "usage": {"in": 0}, "requests": 0, "too_long": []}
    merged = {}
    for st_, qs in plan:
        k = json.dumps(st_, sort_keys=True)
        merged.setdefault(k, (st_, {}))[1].update(qs)
    k0 = json.dumps(S0, sort_keys=True)
    merged[k0][1].update(nouls)
    for state, qs in merged.values():
        st_tok = count_tokens(json.dumps(state))
        todo = {a: (x, count_tokens(json.dumps(x))) for a, x in qs.items()}
        answers = {}
        while todo:
            try:
                for g in T.split_requests(todo, st_tok):
                    for r in await V.send_group_to(client, state, g):
                        answers.update(r.answers)
                        out["usage"]["in"] += jp.usage_in(r)
                        out["requests"] += 1
                break
            except V.TooLong as e:
                out["too_long"].append(e.key)
                todo = {a: v for a, v in todo.items() if a != e.key}
        for a in qs:
            if a not in answers:
                continue
            if a == "host" or a.startswith("has_"):
                out["nouls"][a] = round(float(answers[a].noul), 4)
            else:
                names = ne if a in EXT_ARMS else nw
                out["probs"][a] = [round(float(x), 4) for x in jp.mean_probs(answers, [a], names)]
    P = out["probs"]
    if "base" not in P:
        raise RuntimeError("base question refused as too long")
    P.setdefault("stated_cands", (P["base"] + [0.0] * len(added)) if not added else None)
    P.setdefault("stated_state", P["base"])
    P.setdefault("stated", P.get("stated_cands") if not ann else P.get("stated_state"))
    P.setdefault("split", P["base"])
    for a in list(P):
        if P[a] is None:
            del P[a]
    has = {t: out["nouls"].get(f"has_{i}") for i, t in enumerate(anat)}
    out["nouls"] = {"host": out["nouls"].get("host"), "has": has}
    out["drop"] = sorted(taxon_drop(ext, out["nouls"]["host"], has))
    return out


def run(args):
    pilot, recs, Fs, valid = setup(args.set, args)
    R = SimpleNamespace(table=load_table(args.ontology_terms))
    R.index = name_index(R.table)
    client, opener, cache = jp.make_client(args)
    t0 = time.time()
    results, errors = jp.gather(pilot, lambda o: ask_sample(client, o, recs[(o["slot"], o["sample_id"])],
                                                            Fs[o["slot"]], R, valid, args), opener, args.workers)
    out = [r for r in results if r]
    for r in out:
        r["set"] = args.set
    n_in = sum(r["usage"]["in"] for r in out)
    print(f"miss_fixes {args.set}: {len(out)} / {len(pilot)} sample-slots in {time.time() - t0:.0f}s, "
          f"{sum(r['requests'] for r in out):,} requests, {n_in:,} input tokens = ${n_in / 1e6 * jp.PRICE_IN:.2f}")
    if any(r["too_long"] for r in out):
        print(f"  {sum(bool(r['too_long']) for r in out)} sample-slots with a question too long for Jev (left out)")
    if args.fake and args.dry_run:
        print("  o200k estimate with fake answers")
    if cache:
        print(f"  cache {cache.path}: {cache.hits} replayed, {cache.misses} new requests "
              f"({cache.new_tokens:,} tokens = ${cache.new_tokens / 1e6 * jp.PRICE_IN:.2f} spent now)")
    if not args.dry_run:
        with open(path(args.output or f"{O}/miss_fixes_{args.set}.jsonl"), "w") as h:
            for r in out:
                h.write(json.dumps(r) + "\n")
        print(f"  wrote {args.output or f'{O}/miss_fixes_{args.set}.jsonl'}")
    if errors:
        raise SystemExit(f"miss_fixes: {len(errors)} sample-slots failed, e.g. {errors[0]}; rerun the same command "
                         f"(answered requests come from the cache)")


# ----------------------------------------------------------------------------- judge errors
def judge_errors(items_p, raw_p):
    """{(set, slot, sample_id): status} of the judge's clear errors: pick graded wrong, gold graded exact,
    equivalent, broader, narrower or other facet (claude/misses-judge-analysis.md, wider definition)."""
    if not (items_p and raw_p and os.path.exists(path(items_p)) and os.path.exists(path(raw_p))):
        return {}
    items = {f"{x['set']}|{x['slot']}|{x['sample_id']}": x for x in jp.read_jsonl(items_p)}
    out = {}
    for r in jp.read_jsonl(raw_p):
        x, g = items.get(r.get("key")), r.get("grades")
        if not x or not g:
            continue
        pg, gg = g.get(x["pick"], {}).get("grade"), g.get(x["gold"], {}).get("grade")
        if pg == "wrong" and gg in {"exact", "equivalent", "broader", "narrower", "other facet"}:
            out[(x["set"], x["slot"], x["sample_id"])] = x["status"]
    return out


# ----------------------------------------------------------------------------- check
def check(args):
    import jev_conformal as C
    ctx0, F0, group, valid0, rctx = C.load_ctx()
    P = C.Prep(ctx0, F0, rctx)
    R = SimpleNamespace(table=load_table(args.ontology_terms))
    R.index = name_index(R.table)
    errs = judge_errors(args.judge_items, args.judge_raw)
    lab = lambda t: R.table.get(t, (t,))[0]  # noqa: E731
    print(f"{'set':7s} {'slot':9s} {'n':>5s} {'annot':>6s} {'stated':>7s} {'from annot':>10s} {'=gold':>6s} "
          f"{'gold w30':>8s} {'gold ext':>8s} {'+terms':>6s} {'anat':>5s} {'study f':>7s} {'cut/30':>6s}")
    for name in args.sets:
        pilot, recs, Fs, valid = setup(name, args)
        for slot in args.slots + ["all"]:
            rows = []
            for o in pilot:
                if slot != "all" and o["slot"] != slot:
                    continue
                F = Fs[o["slot"]]
                w30, ext, st, added, ann, cfg = lists_of(o, recs[(o["slot"], o["sample_id"])], F, R, valid)
                S0 = V.walk_state(o, cfg, similar=False)
                rows.append(dict(o=o, ann=bool(ann), st=bool(st), st_ann=any(k.strip().lower() in SLOT_KEYS[o["slot"]]
                                                                         for _, k in st),
                                 eq=any(P.correct(t, o["gold"]) for t, _ in st),
                                 g30=any(P.correct(t, o["gold"]) for t in w30),
                                 gext=any(P.correct(t, o["gold"]) for t in ext), add=len(added),
                                 anat=any(is_anatomy(t) for t in ext), study=split_state(S0) is not S0,
                                 cut=sum(is_cut(t, F.ctx, R.table) for t in w30) / max(len(w30), 1),
                                 w30=w30, stl=st, annd=ann))
                if slot != "all" and (name, o["slot"], o["sample_id"]) in errs:
                    rows[-1]["err"] = errs[(name, o["slot"], o["sample_id"])]
            if not rows:
                continue
            m = lambda k: np.mean([r[k] for r in rows])  # noqa: E731
            print(f"{name:7s} {slot:9s} {len(rows):5d} {m('ann'):6.0%} {m('st'):7.0%} {m('st_ann'):10.0%} "
                  f"{m('eq'):6.0%} {m('g30'):8.0%} {m('gext'):8.0%} {m('add'):6.2f} {m('anat'):5.0%} {m('study'):7.0%} "
                  f"{m('cut'):6.0%}")
            for r in rows:
                if r.get("err") and name == "unseen":
                    o = r["o"]
                    print(f"    error {o['study_code'][:28]:28s} gold {lab(o['gold'])[:28]:28s} annot "
                          f"{'; '.join(map(str, r['annd'].values()))[:30]:30s} stated "
                          f"{', '.join(lab(t) for t, _ in r['stl'])[:40]:40s} gold w30/ext {r['g30']:d}/{r['gext']:d} "
                          f"study {r['study']:d} anat {r['anat']:d}")


# ----------------------------------------------------------------------------- score
def score(args):
    import jev_conformal as C
    ctx, F, group, valid, rctx = C.load_ctx()
    P = C.Prep(ctx, F, rctx)
    errs = judge_errors(args.judge_items, args.judge_raw)
    subset = {"stated_state": lambda r: bool(r["annotation"]), "stated_cands": lambda r: bool(r["added"]),
              "stated": lambda r: bool(r["annotation"] or r["added"]), "defs": lambda r: r["cut_terms"] > 0,
              "taxon": lambda r: bool(r["drop"]), "split": lambda r: r["study_fields"], "all": lambda r: True}
    res = {}
    for name in args.sets:
        p = path(args.inputs.get(name) if getattr(args, "inputs", None) else f"{O}/miss_fixes_{name}.jsonl")
        if not os.path.exists(p):
            print(f"{name}: no {p} (run it first)")
            continue
        stored = {}
        fp = path(f"{O}/{name}_finals.jsonl")
        if os.path.exists(fp):
            for r in jp.read_jsonl(fp):
                pl = ((r.get("finals") or {}).get("w30") or {}).get("plain")
                if pl:
                    stored[(r["slot"], r["sample_id"])] = pl[0]
        rows = []
        for r in jp.read_jsonl(p):
            drop = set(r["drop"])
            ok, cov = {}, {}
            for a in ARMS:
                cands = r["lists"]["ext" if a in EXT_ARMS else "w30"]
                if a not in r["probs"] and a != "taxon":
                    continue
                pr = arm_probs(r["probs"], a, drop, r["lists"])
                pick = cands[int(np.argmax(pr))]
                ok[a], cov[a] = P.correct(pick, r["gold"]), P.covers(pick, r["gold"])
            sp = stored.get((r["slot"], r["sample_id"]))
            if sp is not None and len(sp) == len(r["lists"]["w30"]):
                ok["stored"] = P.correct(r["lists"]["w30"][int(np.argmax(sp))], r["gold"])
            rows.append(dict(r, ok=ok, cov=cov, err=errs.get((name, r["slot"], r["sample_id"]))))
        res[name] = {}
        print(f"\n== {name}: top-1 (gold or twin); arm - base in points [95 % project-group bootstrap], gained / lost;"
              f" right-or-broader in ( )")
        for slot in args.slots + ["all"]:
            sel = [x for x in rows if slot == "all" or x["slot"] == slot]
            if not sel:
                continue
            b = [x["ok"]["base"] for x in sel]
            line = {"n": len(sel), "base": float(np.mean(b)), "base_cov": float(np.mean([x["cov"]["base"] for x in sel]))}
            st = [x for x in sel if "stored" in x["ok"]]
            if st:
                line["noise_flips"] = float(np.mean([x["ok"]["stored"] != x["ok"]["base"] for x in st]))
            print(f"  {slot:9s} n {len(sel):5d}  base {line['base']:.3f} ({line['base_cov']:.3f})"
                  + (f"  re-asked vs stored: {line['noise_flips']:.1%} of samples change right / wrong" if st else ""))
            for a in ARMS[1:]:
                have = [x for x in sel if a in x["ok"]]  # a question Jev refused as too long leaves its sample out
                if not have:
                    continue
                d = jp.boot_diff([x["ok"][a] for x in have], [x["ok"]["base"] for x in have], [x["group"] for x in have],
                                 reps=args.reps)
                gain = sum(x["ok"][a] and not x["ok"]["base"] for x in have)
                lost = sum(x["ok"]["base"] and not x["ok"][a] for x in have)
                cov = float(np.mean([x["cov"][a] - x["cov"]["base"] for x in have]))
                sub = [x for x in have if subset[a](x)]
                ds = jp.boot_diff([x["ok"][a] for x in sub], [x["ok"]["base"] for x in sub], [x["group"] for x in sub],
                                  reps=args.reps) if len(sub) >= 5 else None
                line[a] = {"diff": d, "gained": gain, "lost": lost, "cov_diff": cov, "subset_n": len(sub),
                           "subset_diff": ds}
                print(f"    {a:13s} fix {FIX_OF[a]:8s} {100 * d[0]:+5.1f} [{100 * d[1]:+5.1f}, {100 * d[2]:+5.1f}] "
                      f"+{gain:<3d} -{lost:<3d} ({100 * cov:+5.1f})   targeted {len(sub):4d}"
                      + (f": {100 * ds[0]:+5.1f} [{100 * ds[1]:+5.1f}, {100 * ds[2]:+5.1f}]" if ds else ""))
            res[name][slot] = line
        er = [x for x in rows if x["err"]]
        if er:
            print(f"  judge's clear errors in this set: {len(er)} (by status: "
                  f"{dict((s, sum(x['err'] == s for x in er)) for s in sorted({x['err'] for x in er}))})")
            for a in ARMS[1:]:
                if all(a in x["ok"] for x in er):
                    fixed = [x for x in er if x["ok"][a]]
                    print(f"    {a:13s} fixed {len(fixed):3d} / {len(er)}" + (
                        "  (" + ", ".join(f"{x['study'][:18]}:{x['slot'][:4]}" for x in fixed[:8]) + ")" if fixed else ""))
            res[name]["judge_errors"] = {a: sum(x["ok"].get(a, False) for x in er) for a in ARMS[1:]}
            res[name]["judge_errors"]["n"] = len(er)
    out = path(args.output or f"{O}/miss_fixes_score.json")
    json.dump(res, open(out, "w"), indent=1)
    print("\nwrote", out)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="step", required=True)
    c = sub.add_parser("check")
    c.add_argument("--sets", nargs="+", default=list(SETS))
    r = sub.add_parser("run")
    r.add_argument("--set", required=True, choices=list(SETS))
    r.add_argument("--model", default="jev-1.14.0")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--api_key_path", default="~/MicrobeAtlasProject/jev_api_key_lab")
    r.add_argument("--cache", default="~/MicrobeAtlasProject/ontology_mapping/experiments/jev/jev_cache_miss_fixes.jsonl")
    r.add_argument("--output", default=None)
    r.add_argument("--fake", action="store_true")
    r.add_argument("--dry_run", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--sets", nargs="+", default=list(SETS))
    s.add_argument("--reps", type=int, default=2000)
    s.add_argument("--output", default=None)
    for p in (c, r, s):
        p.add_argument("--slots", nargs="+", default=SLOTS)
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--ontology_terms", default=DEFAULTS["ontology_terms"])
    for p in (c, s):
        p.add_argument("--judge_items", default=F_DIR + "/review/judge_items.jsonl")
        p.add_argument("--judge_raw", default=F_DIR + "/review/judge_raw.jsonl")
    args = a.parse_args(argv)
    {"check": check, "run": run, "score": score}[args.step](args)


if __name__ == "__main__":
    main()
