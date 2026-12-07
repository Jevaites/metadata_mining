#!/usr/bin/env python3
"""Per-sample ontology DAGs induced by embedding retrieval.

The full semantic slot graph remains the source of truth.  For one sample, the
top K embedding results that are valid answers for its slot are the seeds.  We
keep every traversal node on every path from the semantic root to a seed.  This
preserves multiple parents and part_of traversal edges while removing branches
that cannot reach a retrieved candidate.

Two answer policies are useful experiments:

``retrieved``
    Only retrieved seeds are answers.  Their ancestors are navigation-only,
    which prevents an abstract ancestor introduced merely to connect the graph
    from becoming a stopping point.

``closure``
    Every valid slot answer in the retained ancestor closure is an answer.  It
    can recover a gold term that is broader than a retrieved seed, at the cost
    of offering more abstract stopping points.

The returned object has the same shape as ``jev_open_topdown.Forest.tree`` and
can therefore be traversed by the existing walk without special question
wording or model logic.
"""
from collections import defaultdict, deque
import json
import os
from types import SimpleNamespace

import jev_pilot as jp
import numpy as np


ANSWER_MODES = ("retrieved", "closure")


def _index(F, tr):
    """Cache the reachable traversal DAG and its reverse edges on a full tree."""
    cached = tr.get("_induced_index")
    if cached is not None:
        return cached

    children = {jp.ROOT: list(tr["top"])}
    for v in tr["virtual"]:
        children[v] = list(tr["virtual"][v])
    for t in tr["nodes"]:
        children[t] = F.children(t, tr)

    reachable, todo = {jp.ROOT}, [jp.ROOT]
    while todo:
        u = todo.pop()
        for v in children.get(u, ()):
            if v not in reachable:
                reachable.add(v)
                todo.append(v)

    parents = defaultdict(list)
    edges = 0
    for u in reachable:
        for v in children.get(u, ()):
            if v in reachable:
                parents[v].append(u)
                edges += 1
    cached = {"reachable": reachable, "parents": parents, "children": children, "edges": edges}
    tr["_induced_index"] = cached
    return cached


def parse_k(specs, defaults=None):
    """Parse ``slot=K`` CLI values.  A single integer applies to every slot."""
    slots = ("biome", "feature", "material")
    out = dict(defaults or {})
    for value in specs or []:
        if "=" in str(value):
            slot, raw = str(value).split("=", 1)
            if slot not in slots:
                raise ValueError(f"unknown slot in induced K: {slot!r}")
            n = int(raw)
            if n <= 0:
                raise ValueError("induced K must be positive")
            out[slot] = n
        else:
            n = int(value)
            if n <= 0:
                raise ValueError("induced K must be positive")
            out.update({slot: n for slot in slots})
    return out


def induce(F, tr, retrieved, k, answer_mode="retrieved"):
    """Return ``(induced_tree, diagnostics)`` for the first K retrieval results.

    K counts the raw embedding ranking before slot filtering.  Duplicate term
    ids are removed without changing their first-seen order.
    """
    if answer_mode not in ANSWER_MODES:
        raise ValueError(f"answer_mode must be one of {ANSWER_MODES}, got {answer_mode!r}")
    if k <= 0:
        raise ValueError("k must be positive")

    index = _index(F, tr)
    seen = set()
    seeds = []
    for t in list(retrieved or [])[:k]:
        if t in tr["answers"] and t in index["reachable"] and t not in seen:
            seeds.append(t)
            seen.add(t)

    keep = {jp.ROOT}
    todo = deque(seeds)
    keep.update(seeds)
    while todo:
        t = todo.popleft()
        for p in index["parents"].get(t, ()):
            if p not in keep:
                keep.add(p)
                todo.append(p)

    nodes = set(tr["nodes"]) & keep
    virtual_ids = set(tr["virtual"]) & keep
    virtual = {v: [c for c in tr["virtual"][v] if c in keep] for v in virtual_ids}
    top = [v for v in tr["top"] if v in keep]
    vbelow = {v: set(tr["vbelow"].get(v, ())) & nodes for v in virtual_ids}
    answers = set(seeds) if answer_mode == "retrieved" else set(tr["answers"]) & nodes

    induced = {"name": f"{tr['name']}_induced{k}_{answer_mode}", "nodes": nodes, "top": top,
               "answers": answers, "virtual": virtual, "vbelow": vbelow}

    kept_edges = 0
    max_children = 0
    decisions = 0
    for u in [jp.ROOT, *sorted(virtual_ids), *sorted(nodes)]:
        n = len(F.children(u, induced))
        kept_edges += n
        max_children = max(max_children, n)
        choices = n + (1 if u != jp.ROOT and u in answers and n else 0)
        decisions += choices > 1
    diag = {"k": int(k), "answer_mode": answer_mode, "retrieved_answers": len(seeds),
            "nodes": len(nodes), "virtual_nodes": len(virtual_ids), "answers": len(answers),
            "edges": kept_edges, "max_children": max_children, "decision_nodes": decisions,
            "full_nodes": len(tr["nodes"]), "full_answers": len(tr["answers"]),
            "full_edges": index["edges"], "seeds": seeds}
    return induced, diag


def _pair_macro(rows, field):
    pairs = defaultdict(list)
    for r in rows:
        pairs[(r["gold"], r["group"])].append(float(r[field]))
    return float(np.mean([np.mean(v) for v in pairs.values()])) if pairs else float("nan")


def _dist(values):
    values = np.asarray(values, float)
    if not len(values):
        return {"median": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)),
            "max": float(values.max())}


def audit(pilot_path, inputs_path, ks, slots, holdout=None, lockbox=None, project_groups=None):
    """Offline oracle/size audit.  No gold value is used to construct an induced graph."""
    # Imported lazily so the pure graph functions above remain usable by jev_walk_v2 without a circular import.
    import jev_open_topdown as T
    import jev_walk_v2 as V

    lock = V.load_lockbox(lockbox or V.LOCKBOX)
    group = V.load_groups(project_groups or V.GROUPS)
    raw = json.load(open(os.path.expanduser(inputs_path)))
    inputs = V.apply_holdout(V.dev_inputs(raw, lock, group), V.load_holdout(holdout))
    ctx = jp.Ctx(inputs, SimpleNamespace(min_studies=1))
    F = T.Forest(ctx, inputs.get("open_roots") or T.open_roots(inputs["terms"]), links="isa",
                 curated=T.load_curated(os.path.join(os.path.dirname(__file__), "curated_top_layer.tsv")),
                 semantic=inputs.get("semantic_graph"))
    valid = V.load_slot_graph(inputs_path)
    pilot = [o for o in jp.read_jsonl(os.path.expanduser(pilot_path)) if o["slot"] in slots]
    out = {"pilot": pilot_path, "inputs": inputs_path, "k": list(ks), "slots": list(slots), "results": {}}

    for slot in slots:
        tr = F.tree(V.tree_name(F, slot), slot, "-")
        source = [o for o in pilot if o["slot"] == slot and (valid is None or o["gold"] in valid[slot])]
        for k in ks:
            rows = []
            for o in source:
                induced, d = induce(F, tr, o.get("retrieved"), k, "closure")
                seeds = set(d.pop("seeds"))
                rows.append({**d, "gold": o["gold"], "group": group.get(o["study"], o["study"]),
                             "gold_retrieved": o["gold"] in seeds,
                             "gold_closure": o["gold"] in induced["answers"]})
            key = f"{slot}|{k}"
            out["results"][key] = {
                "n_samples": len(rows),
                "n_pairs": len({(r["gold"], r["group"]) for r in rows}),
                "n_groups": len({r["group"] for r in rows}),
                "retrieved_recall_sample": float(np.mean([r["gold_retrieved"] for r in rows])) if rows else float("nan"),
                "retrieved_recall_pair": _pair_macro(rows, "gold_retrieved"),
                "closure_recall_sample": float(np.mean([r["gold_closure"] for r in rows])) if rows else float("nan"),
                "closure_recall_pair": _pair_macro(rows, "gold_closure"),
                "retrieved_answers": _dist([r["retrieved_answers"] for r in rows]),
                "nodes": _dist([r["nodes"] for r in rows]),
                "closure_answers": _dist([r["answers"] for r in rows]),
                "decision_nodes": _dist([r["decision_nodes"] for r in rows]),
                "max_children": _dist([r["max_children"] for r in rows]),
                "full_nodes": len(tr["nodes"]), "full_answers": len(tr["answers"]),
            }
    return out


def _record_metrics(r, gold):
    out = {"gold_in_tree": float(r.get("gold_in_tree", False)),
           "gold_scored": float(r.get("gold_scored", False)),
           "gold_among_candidates": float(gold in (r.get("cands") or [])),
           "walk_exact": float(r.get("walk_pick") == gold),
           "questions": float(r.get("questions", 0)),
           "cost": float((r.get("usage") or {}).get("in", 0)) / 1e6 * jp.PRICE_IN}
    cands = list(r.get("cands") or [])
    final = r.get("final_plain") or r.get("final")
    p = np.asarray((final or {}).get("probs") or [], float)
    for k in (1, 2, 3):
        out[f"hit@{k}"] = float(bool(len(p)) and gold in [cands[i] for i in np.argsort(-p, kind="stable")[:k]])
    return out


def _pair_values(pilot, records, group, valid, slot):
    pairs = defaultdict(list)
    for key, o in pilot.items():
        if key[0] != slot or o["gold"] not in valid[slot] or key not in records:
            continue
        g = group.get(o["study"], o["study"])
        pairs[(o["gold"], g)].append(_record_metrics(records[key], o["gold"]))
    out = {}
    for key, values in pairs.items():
        out[key] = {m: float(np.sum([v[m] for v in values]) if m == "cost" else np.mean([v[m] for v in values]))
                    for m in values[0]}
    return out


def _boot_pair_diff(a, b, metric, reps=2000, seed=0):
    keys = sorted(set(a) & set(b))
    groups = sorted({k[1] for k in keys})
    by = {g: [k for k in keys if k[1] == g] for g in groups}
    d = {k: a[k][metric] - b[k][metric] for k in keys}
    if not keys:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    boot = [np.mean([d[k] for g in rng.choice(groups, len(groups)) for k in by[g]]) for _ in range(reps)]
    return [float(np.mean(list(d.values()))), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def score_outputs(pilot_path, inputs_path, baseline_path, variants, slots, project_groups=None, reps=2000, limit=None):
    """Pair-macro evaluation of induced runs against a stored full-graph baseline."""
    import jev_walk_v2 as V

    group = V.load_groups(project_groups or V.GROUPS)
    valid = V.load_slot_graph(inputs_path)
    pilot_rows = jp.read_jsonl(os.path.expanduser(pilot_path))
    if limit:
        pilot_rows = [o for slot in slots for o in [x for x in pilot_rows if x["slot"] == slot][:limit]]
    pilot = {(o["slot"], o["sample_id"]): o for o in pilot_rows}

    def load(p):
        return {(r["slot"], r["sample_id"]): r for r in jp.read_jsonl(os.path.expanduser(p))}

    runs = {"baseline": load(baseline_path), **{name: load(path) for name, path in variants.items()}}
    report = {"pilot": pilot_path, "inputs": inputs_path, "baseline": baseline_path,
              "variants": variants, "unit": "(gold label, project group)", "slots": {}}
    metrics = ("gold_in_tree", "gold_scored", "gold_among_candidates", "walk_exact", "hit@1", "hit@2", "hit@3",
               "questions", "cost")
    for slot in slots:
        expected = {key for key, o in pilot.items() if key[0] == slot and o["gold"] in valid[slot]}
        missing = {name: sorted(expected - set(records)) for name, records in runs.items() if expected - set(records)}
        if missing:
            summary = ", ".join(f"{name}={len(keys)}" for name, keys in missing.items())
            raise ValueError(f"incomplete stored responses for {slot}: missing {summary} eligible samples")
        P = {name: _pair_values(pilot, recs, group, valid, slot) for name, recs in runs.items()}
        common = set.intersection(*(set(v) for v in P.values())) if P else set()
        row = {"n_samples": len(expected), "n_pairs": len(common), "n_groups": len({k[1] for k in common}),
               "runs": {}, "differences": {}}
        for name, values in P.items():
            row["runs"][name] = {m: float(np.sum([values[k][m] for k in common]) if m == "cost" else
                                                np.mean([values[k][m] for k in common])) for m in metrics}
        for name in variants:
            row["differences"][f"{name} - baseline"] = {
                m: _boot_pair_diff(P[name], P["baseline"], m, reps=reps) for m in
                ("gold_scored", "gold_among_candidates", "walk_exact", "hit@1", "hit@2", "hit@3")}
        report["slots"][slot] = row
    return report


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Audit embedding-induced ontology DAGs without calling Jev")
    p.add_argument("--pilot", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--holdout")
    p.add_argument("--k", nargs="+", type=int, default=[50, 250, 500, 1000, 2000])
    p.add_argument("--slots", nargs="+", default=["biome", "feature", "material"])
    p.add_argument("--lockbox")
    p.add_argument("--project_groups")
    p.add_argument("--score", action="store_true", help="score stored induced runs instead of auditing graph structure")
    p.add_argument("--baseline", help="--score: stored full-graph response JSONL")
    p.add_argument("--responses", nargs="*", default=[], help="--score: name=response.jsonl")
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--limit", type=int, help="--score: use the first N pilot samples per slot, matching walk_v2 run")
    p.add_argument("--output")
    args = p.parse_args(argv)
    if args.score:
        if not args.baseline or not args.responses:
            p.error("--score needs --baseline and --responses name=path")
        variants = dict(x.split("=", 1) for x in args.responses)
        result = score_outputs(args.pilot, args.inputs, args.baseline, variants, args.slots,
                               args.project_groups, args.reps, args.limit)
        for slot, row in result["slots"].items():
            print(f"{slot}: {row['n_pairs']} pairs")
            for name, m in row["runs"].items():
                print(f"  {name:16} candidates {m['gold_among_candidates']:.3f}, "
                      f"hit@1/2/3 {m['hit@1']:.3f}/{m['hit@2']:.3f}/{m['hit@3']:.3f}, "
                      f"questions {m['questions']:.1f}, cost ${m['cost']:.2f}")
    else:
        result = audit(args.pilot, args.inputs, args.k, args.slots, args.holdout, args.lockbox, args.project_groups)
        for key, r in result["results"].items():
            print(f"{key:16} retrieval {r['retrieved_recall_pair']:.3f}, closure {r['closure_recall_pair']:.3f}; "
                  f"nodes {r['nodes']['median']:.0f} median / {r['nodes']['p95']:.0f} p95, "
                  f"answers {r['retrieved_answers']['median']:.0f} retrieved / {r['closure_answers']['median']:.0f} closure")
    if args.output:
        os.makedirs(os.path.dirname(os.path.expanduser(args.output)) or ".", exist_ok=True)
        json.dump(result, open(os.path.expanduser(args.output), "w"), indent=1)
        print("wrote", args.output)


if __name__ == "__main__":
    main()

