"""(no API) Free follow-ups of the v5 imagined samples (v5-imagined-samples-evaluation.md), one slot per run.

Ranking over the slot's valid terms, on the unseen-label set and the two walk pilots (the rows of prototype_recall.py),
for:
  1. pooled samples: September's 3 + v5's 5 per term, as `mix:` vectors (prototype_recall.term_side, any number of
     parts; a repeated part weighs more, e.g. mix:label+label+A+B = label half, each sample mean a quarter);
  2. a soft sampleability prior: score - delta * [the term was judged not sampleable for this slot] (v5's flag), on
     --bases, delta in --penalties. delta is chosen on the two pilots (best mean recall@10/20/50) and then reported on
     the unseen set, which played no part in choosing it;
  3. per-sample ranks of the gold (or its twin), so every difference against --reference gets a 95 % interval from a
     bootstrap over project groups (studies of one project resampled together).

python3 experiments/imagined_v5_tests.py --slot feature --output $O/imagined_v5_tests_feature.json \
  --vectors $X/term_variants.h5 $X/term_variants_v5.h5 \
  --llm_extra _v5_feature=$X/llm_variants_v5.tsv.gz _v5g_feature=$X/llm_variants_v5.tsv.gz \
  --sampleability $X/llm_variants_v5.tsv.gz          (on the Mac: h5py; one slot per run keeps memory low)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import load_npz, path, read_tsv  # noqa: E402
import jev_conformal as C  # noqa: E402
import jev_pilot as jp  # noqa: E402
import jev_walk_v2 as V  # noqa: E402
import prototype_recall as PR  # noqa: E402

KS = (1, 5, 10, 20, 50)
PILOTS = ("gated", "random")


def default_mixes(slot):
    s, v5, v5g = "llm_kw_sb_mean", f"llm_kw_sb_v5_{slot}_mean", f"llm_kw_sb_v5g_{slot}_mean"
    lkp = f"label_llm_kw_parents_v5_{slot}"
    return [f"mix:label+{s}", f"mix:label+{v5}", f"mix:label+{v5g}",
            f"mix:{s}+{v5}",                       # pooled samples alone (each generation weighs half)
            f"mix:label+{s}+{v5}",                 # label a third
            f"mix:label+label+{s}+{v5}",           # label half, as the September mix
            f"mix:label+label+{s}+{v5g}",
            f"mix:label+{lkp}",                    # v5's label + keywords + parents, which improved alone
            f"mix:label+{s}+{lkp}"]


def not_sampleable(tsv, slot):
    d = read_tsv(tsv)
    d = d[(d["slot"] == slot) & (d["sampleable"] == "False")]
    return set(d["term_id"])


def gold_ranks(S, correct):
    """rank (0 = first) of the best-scored correct term per row; len(answers) when no correct term is an answer."""
    best = np.where(correct, S, -np.inf).max(1)
    r = (S > best[:, None]).sum(1)
    return np.where(np.isfinite(best), r, S.shape[1])


def recall(r):
    return {f"r@{k}": float((r < k).mean()) for k in KS}


def group_weights(units, n=2000, seed=0):
    """(group index per row, n x groups bootstrap counts): project groups resampled with replacement."""
    g, inv = np.unique(units, return_inverse=True)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g)) for _ in range(n)])
    return inv, W


def boot_mean(d, inv, W):
    """mean of d and a 95 % interval over the group bootstrap (inv, W from group_weights)."""
    s, c = np.bincount(inv, d, W.shape[1]), np.bincount(inv, None, W.shape[1])
    m = (W @ s) / np.maximum(W @ c, 1e-12)
    return float(d.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def boot_diff(a, b, inv, W, k):
    """hit@k of ranks a minus hit@k of ranks b: mean and 95 % interval."""
    return boot_mean((a < k).astype(float) - (b < k).astype(float), inv, W)


def pick_delta(res, base, penalties, slot):
    """delta with the best mean recall@10/20/50 over the pilots (ties: the smaller delta)."""
    def score(dl):
        v = f"{base}|pen {dl:g}"
        return np.mean([np.mean([res[f"{p}|{slot}"]["recall"][v][f"r@{k}"] for k in (10, 20, 50)])
                        for p in PILOTS if f"{p}|{slot}" in res])
    return max(sorted(penalties), key=lambda dl: (round(score(dl), 6), -dl))


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--slot", required=True, choices=["biome", "feature", "material"])
    a.add_argument("--vectors", nargs="+", default=[f"{PR.TT}/term_variants.h5"])
    a.add_argument("--variants", default=f"{PR.TT}/variants.tsv.gz")
    a.add_argument("--llm_variants", default=f"{PR.TT}/llm_variants.tsv.gz")
    a.add_argument("--llm_extra", nargs="*", default=[], help="SUFFIX=PATH as prototype_recall.py")
    a.add_argument("--sampleability", required=True, help="the v5 variants TSV (columns slot, sampleable)")
    a.add_argument("--keywords", default="~/MicrobeAtlasProject/metalog/keywords__large1024.npz")
    a.add_argument("--sub_biomes", default="~/MicrobeAtlasProject/metalog/sub_biomes__large1024.npz")
    a.add_argument("--sets", nargs="+", default=["unseen", "gated", "random"])
    a.add_argument("--mixes", nargs="*", default=None, help="default: default_mixes(slot)")
    a.add_argument("--plain", nargs="*", default=None, help="more variants scored as they are (default: label, "
                   "label_syn, the sample means and label_llm_kw_parents of each generation)")
    a.add_argument("--bases", nargs="*", default=None, help="variants given the sampleability prior (default: the "
                   "September, v5 and pooled-label-half mixes)")
    a.add_argument("--penalties", nargs="+", type=float, default=[0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12])
    a.add_argument("--reference", default="mix:label+llm_kw_sb_mean")
    a.add_argument("--boot", type=int, default=2000)
    a.add_argument("--output", required=True)
    args = a.parse_args(argv)
    slot = args.slot
    mixes = args.mixes if args.mixes is not None else default_mixes(slot)
    plain = args.plain if args.plain is not None else [
        "label", "label_syn", "llm_kw_sb_mean", "label_llm_kw_parents", f"llm_kw_sb_v5_{slot}_mean",
        f"llm_kw_sb_v5g_{slot}_mean", f"label_llm_kw_parents_v5_{slot}"]
    bases = args.bases if args.bases is not None else [
        mixes[0], mixes[1], f"mix:label+label+llm_kw_sb_mean+llm_kw_sb_v5_{slot}_mean"]

    ctx, F, group, valid, rctx = C.load_ctx()
    P = C.Prep(ctx, F, rctx)
    variants = read_tsv(args.variants)
    llms = []
    for s, p in [("", args.llm_variants)] + [tuple(x.split("=", 1)) for x in args.llm_extra]:
        d = read_tsv(p)
        d["block"] = d["block"].replace("", "both")
        llms.append((d, s))
    terms = sorted(set().union(*valid.values()) & set(variants.term_id))
    tix = {t: i for i, t in enumerate(terms)}
    T = PR.term_side(variants, llms, PR.load_h5(args.vectors), terms, mixes=mixes)
    want = list(dict.fromkeys(plain + mixes))
    missing = [v for v in want if v not in T]
    if missing:
        raise SystemExit(f"variants not built (check --llm_extra suffixes): {missing}")
    T = {v: T[v] for v in want}
    ans = np.array([tix[t] for t in sorted(valid[slot]) if t in tix])
    ans_ids = [terms[i] for i in ans]
    bad = not_sampleable(args.sampleability, slot)
    ns = np.array([t in bad for t in ans_ids], float)
    print(f"{slot}: {len(ans_ids)} valid terms, {int(ns.sum())} judged not sampleable", flush=True)
    (kr, K), (sr, B) = load_npz(args.keywords), load_npz(args.sub_biomes)

    res, per = {}, {}
    for name in args.sets:
        pilot = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(C.SETS[name][0])}
        runs = {(r["slot"], r["sample_id"]) for r in jp.read_jsonl(PR.BASE[name])}
        rows = [o for k, o in pilot.items() if k[0] == slot and k in runs and o["gold"] in valid[slot]
                and o["sample_id"] in kr and o["sample_id"] in sr]
        if not rows:
            continue
        X = np.stack([np.hstack([K[kr[o["sample_id"]]], B[sr[o["sample_id"]]]]) / np.sqrt(2) for o in rows])
        golds = sorted({o["gold"] for o in rows})
        ok = {g: np.array([P.correct(t, g) for t in ans_ids]) for g in golds}
        Cm = np.stack([ok[o["gold"]] for o in rows])
        S = PR.score_matrix(T, ans, X)
        for b in bases:
            for dl in args.penalties:
                S[f"{b}|pen {dl:g}"] = S[b] - dl * ns[None, :]
        R = {v: gold_ranks(sv, Cm) for v, sv in S.items()}
        units = np.array([group.get(o.get("study", ""), o.get("study", "")) for o in rows])
        key = f"{name}|{slot}"
        res[key] = {"n": len(rows), "gold not sampleable": float(np.mean([o["gold"] in bad for o in rows])),
                    "recall": {v: recall(r) for v, r in R.items()}}
        per[key] = (R, units)
        print(f"  {key}: n={len(rows)}", flush=True)

    chosen = {b: pick_delta(res, b, args.penalties, slot) for b in bases}
    for key, (R, units) in per.items():
        ref = R[args.reference]
        inv, W = group_weights(units, args.boot)
        res[key]["vs reference"] = {
            v: {f"r@{k}": boot_diff(r, ref, inv, W, k) for k in (10, 20, 50)}
            for v, r in R.items() if v != args.reference and ("|pen" not in v or v.endswith(f"pen {chosen[v.split('|pen')[0]]:g}"))}
    out = {"slot": slot, "reference": args.reference, "chosen delta (on the pilots)": chosen, "results": res,
           "ranks": {k: {v: r.tolist() for v, r in R.items()} for k, (R, _) in per.items()}}
    with open(path(args.output), "w") as handle:
        json.dump(out, handle)

    print(f"\nchosen delta per base (best mean recall@10/20/50 on {' + '.join(PILOTS)}): {chosen}")
    show = want + [f"{b}|pen {chosen[b]:g}" for b in bases]
    for key in res:
        m = res[key]
        print(f"\n{key} n={m['n']} (gold judged not sampleable: {m['gold not sampleable']:.1%})")
        print(f"  {'variant':58s} r@1   r@5   r@10  r@20  r@50 | vs {args.reference}: d r@10 [95% CI] / d r@20")
        for v in show:
            rr = m["recall"][v]
            line = f"  {v:58s} " + " ".join(f"{rr[f'r@{k}']:.3f}" for k in KS)
            if v in m["vs reference"]:
                d10, d20 = m["vs reference"][v]["r@10"], m["vs reference"][v]["r@20"]
                line += f" | {d10[0]:+.3f} [{d10[1]:+.3f},{d10[2]:+.3f}] / {d20[0]:+.3f} [{d20[1]:+.3f},{d20[2]:+.3f}]"
            print(line)
        print("  delta sweep (r@10 / r@20 / r@50):")
        for b in bases:
            print("   ", b, " | ".join(f"{dl:g}: " + "/".join(f"{m['recall'][f'{b}|pen {dl:g}'][f'r@{k}']:.2f}"
                                                         for k in (10, 20, 50)) for dl in args.penalties))
    print("wrote", args.output)


if __name__ == "__main__":
    main()
