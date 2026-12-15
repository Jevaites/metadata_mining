"""(no API) Candidate recall of term texts written like samples (LLM-imagined samples, term-text-variants.md idea B)
once retrieval is limited to the terms that are valid answers for the slot (semantic slot graph), alone, merged with
the label ranking, and in union with the walk's candidates (free-tests-pooling-and-prototypes.md).

Sample side: [keywords, sub-biome] / sqrt(2), as 5_evaluate.py. Term side (two blocks, as term_text_variants.py):
  label, label_syn                      the plain label and label + synonyms (the walk's `retrieved`)
  llm_kw{s}_mean / _max                 imagined keyword lists (both blocks), mean of / max over the imagined samples
  llm_kw_sb{s}_mean / _max              keyword + sub-biome blocks, like the samples
  label_llm_kw_parents{s}               label + imagined keywords + parent labels (mean)
  ({s} = '' for the September generation, or the suffix of an --llm_extra generation, e.g. _v3)
Merges (item 2 of the imagined-sample follow-ups):
  rrf:A+B        reciprocal-rank fusion of two rankings, 1 / (10 + rank)
  z:A+B          z(score A) + z(score B) per sample over the slot's answers
  mix:A+B        one term vector: unit(A + B) (two-block vectors)
Rows: unseen-label set and pilots (semantic base runs), golds valid for the slot; right = gold or its twin.
Metrics: recall@10 / 20 / 50; candidate-pool recall of walk | walk + retrieved 20 | walk + variant 20 |
walk + retrieved 20 + variant 20, and pool sizes.
--export: each sample's top --export_k per --export_variants (jev_graded.py build).
--export_pilot SET=VARIANT=PATH: a copy of SET's walk pilot whose `retrieved` (the look-ahead / shortcut ranking) is
VARIANT's ranking over the slot's answers (top 2000; the whole biome branch for biome); rows whose sample has no
vectors keep their ranking. For jev_walk_v2.py run --arm +lookahead (run_jev_followups.sh lookahead_proto).

python3 experiments/prototype_recall.py   (on the Mac: needs h5py)
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import load_npz, path, read_tsv  # noqa: E402
import jev_conformal as C  # noqa: E402
import jev_pilot as jp  # noqa: E402

TT = "~/MicrobeAtlasProject/ontology_mapping/experiments/term_text"
BASE = {"unseen": C.O + "/unseensem_v2_base.jsonl", "gated": C.O + "/gatedsem_v2_base.jsonl",
        "random": C.O + "/randomsem_v2_base.jsonl"}
MERGES = ["rrf:label_syn+label_llm_kw_parents", "rrf:label+label_llm_kw_parents", "rrf:label+llm_kw_sb_mean",
          "rrf:label_syn+llm_kw_sb_mean", "z:label+llm_kw_sb_mean", "z:label+label_llm_kw_parents",
          "mix:label+llm_kw_sb_mean", "mix:label_syn+label_llm_kw_parents"]


def variant_applies_to_slot(variant, slot):
    """Slot-qualified v4 variants are only meaningful in the slot used to generate them."""
    named = set(re.findall(r"(?:^|_)(biome|feature|material)(?=_|$)", variant))
    return not named or named == {slot}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def load_h5(paths):
    """-> (lookup text -> vector) over one or more .h5 files (texts, embeddings), the first file winning."""
    import h5py
    tables = []
    for p in paths:
        with h5py.File(path(p), "r") as handle:
            row_of = {t.decode() if isinstance(t, bytes) else t: i for i, t in enumerate(handle["texts"][:])}
            tables.append((row_of, handle["embeddings"][:]))

    class Lookup(dict):
        dim = tables[0][1].shape[1]

        def __contains__(self, text):
            return any(text in r for r, _ in tables)

        def vec(self, text):
            for r, E in tables:
                if text in r:
                    return E[r[text]].astype(np.float32)
            raise KeyError(text)
    return Lookup()


def term_side(variants, llms, V, terms, n=None, mixes=()):
    """{variant: (n_terms x n_proto x 2048 two-block term vectors, mask of present prototypes or None)}.
    llms: [(llm variants frame, suffix)]. mixes: more `mix:A+B+...` variants, unit(sum of the parts), of mean
    (one-prototype) variants; a part may repeat to weigh it (mix:label+label+A+B = label half, A and B a quarter)."""
    idx = {t: i for i, t in enumerate(terms)}
    dim = V.dim
    out = {}

    def vec(text):
        return unit(V.vec(text))

    for name in ("label", "label_syn"):
        v = variants[variants.variant == name].set_index("term_id")["text"]
        M = np.stack([vec(v[t]) for t in terms])
        out[name] = ((np.hstack([M, M]) / np.sqrt(2))[:, None, :], None)
    for llm, s in llms:
        kw = llm[llm.variant == f"llm_kw{s}"].groupby("term_id")["text"].apply(list)
        kws = llm[(llm.variant == f"llm_kw_sb{s}") & (llm.block == "kw")].groupby("term_id")["text"].apply(list)
        sbs = llm[(llm.variant == f"llm_kw_sb{s}") & (llm.block == "sb")].groupby("term_id")["text"].apply(list)
        lkp = llm[llm.variant == f"label_llm_kw_parents{s}"].groupby("term_id")["text"].apply(list)
        k = n or max(len(x) for x in kw)

        def stack(series, f):
            A = np.zeros((len(terms), k, 2 * dim), np.float32)
            ok = np.zeros((len(terms), k), bool)
            for t, texts in series.items():
                if t not in idx:
                    continue
                for j, x in enumerate(texts[:k]):
                    if (x in V) if isinstance(x, str) else all(y in V for y in x):
                        A[idx[t], j] = f(x)
                        ok[idx[t], j] = True
            return A, ok
        both = lambda x: np.hstack([vec(x), vec(x)]) / np.sqrt(2)  # noqa: E731

        def mean_both(A, ok):
            return (np.hstack([unit((A[:, :, :dim] * ok[..., None]).sum(1))] * 2) / np.sqrt(2))[:, None, :]
        A, ok = stack(kw, both)
        out[f"llm_kw{s}_max"] = (A, ok)
        out[f"llm_kw{s}_mean"] = (mean_both(A, ok), None)
        pairs = pd.Series({t: list(zip(kws[t], sbs[t])) for t in kws.index if t in sbs.index})
        A2, ok2 = stack(pairs, lambda x: np.hstack([vec(x[0]), vec(x[1])]) / np.sqrt(2))
        out[f"llm_kw_sb{s}_max"] = (A2, ok2)
        mk, ms = unit((A2[:, :, :dim] * ok2[..., None]).sum(1)), unit((A2[:, :, dim:] * ok2[..., None]).sum(1))
        out[f"llm_kw_sb{s}_mean"] = ((np.hstack([mk, ms]) / np.sqrt(2))[:, None, :], None)
        A3, ok3 = stack(lkp, both)
        out[f"label_llm_kw_parents{s}"] = (mean_both(A3, ok3), None)
        del A3
    # the mixes of MERGES, plus label + imagined samples for every --llm_extra generation (e.g. a slot-specific
    # mix:label+llm_kw_sb_v5_feature_mean), which MERGES cannot name in advance
    for m in dict.fromkeys(MERGES + [f"mix:label+llm_kw_sb{s}_mean" for _, s in llms] + list(mixes)):
        kind, ab = m.split(":", 1)
        parts = ab.split("+")
        if kind == "mix" and all(p in out for p in parts):
            out[m] = (unit(sum(out[p][0][:, 0, :] for p in parts))[:, None, :], None)
    return out


def zscore(s):
    f = np.isfinite(s)
    m, sd = s[f].mean(), s[f].std() + 1e-9
    return np.where(f, (s - m) / sd, -np.inf)


def ranks(S):
    """samples x terms score matrix -> rank (0 = best) of each term per sample."""
    order = np.argsort(-S, axis=1, kind="stable")
    R = np.empty_like(order)
    np.put_along_axis(R, order, np.arange(S.shape[1])[None, :].repeat(S.shape[0], 0), axis=1)
    return R


def merged_scores(S, merges):
    for m in merges:
        kind, ab = m.split(":")
        a, b = ab.split("+")
        if a not in S or b not in S or kind == "mix":
            continue
        if kind == "rrf":
            S[m] = 1.0 / (10 + ranks(S[a])) + 1.0 / (10 + ranks(S[b]))
        elif kind == "z":
            S[m] = np.stack([zscore(x) + zscore(y) for x, y in zip(S[a], S[b])])
    return S


def score_matrix(T, ans, X):
    S = {}
    for v, (TM, ok) in T.items():
        Tm = TM[ans]
        sc = np.einsum("tpd,nd->ntp", Tm, X.astype(Tm.dtype), optimize=True)
        if ok is not None:
            sc = np.where(ok[ans][None], sc, -np.inf)
        S[v] = sc.max(2)
    return S


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--vectors", nargs="+", default=[f"{TT}/term_variants.h5"])
    a.add_argument("--variants", default=f"{TT}/variants.tsv.gz")
    a.add_argument("--llm_variants", default=f"{TT}/llm_variants.tsv.gz")
    a.add_argument("--llm_extra", nargs="*", default=[], help="SUFFIX=PATH: another generation's variants TSV "
                   "(term_keywords.py build --suffix SUFFIX), e.g. _v3=$X/llm_variants_v3.tsv.gz; add its .h5 to --vectors")
    a.add_argument("--keywords", default="~/MicrobeAtlasProject/metalog/keywords__large1024.npz")
    a.add_argument("--sub_biomes", default="~/MicrobeAtlasProject/metalog/sub_biomes__large1024.npz")
    a.add_argument("--sets", nargs="+", default=["unseen", "gated", "random"])
    a.add_argument("--merges", nargs="*", default=MERGES)
    a.add_argument("--output", default=C.O + "/prototype_recall.json")
    a.add_argument("--export", default=None, help="also write each sample's top --export_k terms per --export_variants "
                   "(JSON {set|slot|sample_id: {variant: [term ids]}}), e.g. for jev_graded.py build")
    a.add_argument("--export_variants", nargs="+", default=["label_llm_kw_parents", "label"])
    a.add_argument("--export_k", type=int, default=20)
    a.add_argument("--export_pilot", nargs="*", default=[], help="SET=VARIANT=PATH (see the docstring)")
    args = a.parse_args(argv)
    ctx, F, group, valid, rctx = C.load_ctx()
    P = C.Prep(ctx, F, rctx)
    variants = read_tsv(args.variants)
    llms = []
    for s, p in [("", args.llm_variants)] + [tuple(x.split("=", 1)) for x in args.llm_extra]:
        d = read_tsv(p)
        d["block"] = d["block"].fillna("both")
        llms.append((d, s))
    terms = sorted(set().union(*valid.values()) & set(variants.term_id))
    tix = {t: i for i, t in enumerate(terms)}
    V = load_h5(args.vectors)
    T = term_side(variants, llms, V, terms)
    (kr, K), (sr, B) = load_npz(args.keywords), load_npz(args.sub_biomes)
    pilots_out = {}
    for spec in args.export_pilot:
        st, var, p = spec.split("=", 2)
        pilots_out[st] = (var, p, {})
    res, export = {}, {}
    for name in args.sets:
        pilot_rows = list(jp.read_jsonl(C.SETS[name][0]))
        pilot = {(o["slot"], o["sample_id"]): o for o in pilot_rows}
        runs = {(r["slot"], r["sample_id"]): r for r in jp.read_jsonl(BASE[name])}
        for slot in ("biome", "feature", "material"):
            Tslot = {v: x for v, x in T.items() if variant_applies_to_slot(v, slot)}
            ans = np.array([tix[t] for t in sorted(valid[slot]) if t in tix])
            ans_ids = [terms[i] for i in ans]
            if name in pilots_out:  # every pilot row of the slot with vectors, whatever its gold
                var, _, newrank = pilots_out[name]
                allrows = [o for o in pilot_rows if o["slot"] == slot and o["sample_id"] in kr and o["sample_id"] in sr]
                for i0 in range(0, len(allrows), 500):
                    part = allrows[i0:i0 + 500]
                    Xp = np.stack([np.hstack([K[kr[o["sample_id"]]], B[sr[o["sample_id"]]]]) / np.sqrt(2) for o in part])
                    Sp = merged_scores(score_matrix(Tslot, ans, Xp), [var] if ":" in var else [])
                    if var not in Sp:
                        raise ValueError(f"variant {var!r} does not apply to slot {slot!r}")
                    for o, sv in zip(part, Sp[var]):
                        k = len(ans_ids) if slot == "biome" else 2000
                        newrank[(slot, o["sample_id"])] = [ans_ids[j] for j in np.argsort(-sv, kind="stable")[:k]]
            rows = [(o, runs[k]) for k, o in pilot.items() if k[0] == slot and k in runs and o["gold"] in valid[slot]
                    and o["sample_id"] in kr and o["sample_id"] in sr]
            hit, sizes = {}, {}
            if not rows:
                continue
            X = np.stack([np.hstack([K[kr[o["sample_id"]]], B[sr[o["sample_id"]]]]) / np.sqrt(2) for o, _ in rows])
            S = merged_scores(score_matrix(Tslot, ans, X), args.merges)
            for i, (o, r) in enumerate(rows):
                g = o["gold"]
                right = lambda L: any(P.correct(t, g) for t in L)  # noqa: E731
                walk = list(r["cands"])
                ret20 = [t for t in (o.get("retrieved") or []) if t in valid[slot]][:20]
                pools = {"walk": walk, "walk+retrieved20": list(dict.fromkeys(walk + ret20))}
                for v, sv in S.items():
                    order = [ans_ids[j] for j in np.argsort(-sv[i], kind="stable")[:50]]
                    if args.export and v in args.export_variants:
                        export.setdefault(f"{name}|{slot}|{o['sample_id']}", {})[v] = order[:args.export_k]
                    for k in (10, 20, 50):
                        hit.setdefault(f"{v} recall@{k}", []).append(right(order[:k]))
                    pools[f"walk+{v}20"] = list(dict.fromkeys(walk + order[:20]))
                    pools[f"walk+retrieved20+{v}20"] = list(dict.fromkeys(walk + ret20 + order[:20]))
                for p_, L in pools.items():
                    hit.setdefault(f"pool {p_}", []).append(right(L))
                    sizes.setdefault(f"pool {p_}", []).append(len(L))
            res[f"{name}|{slot}"] = {"n": len(rows), **{k: float(np.mean(v)) for k, v in hit.items()},
                                     **{f"{k} size": float(np.mean(v)) for k, v in sizes.items()}}
            m = res[f"{name}|{slot}"]
            print(f"\n{name} {slot} n={m['n']}")
            for v in S:
                print(f"  {v:38s} recall@10/20/50 {m[f'{v} recall@10']:.2f} {m[f'{v} recall@20']:.2f} {m[f'{v} recall@50']:.2f}"
                      f" | walk+v20 {m[f'pool walk+{v}20']:.2f} ({m[f'pool walk+{v}20 size']:.0f})"
                      f" | walk+ret20+v20 {m[f'pool walk+retrieved20+{v}20']:.2f} ({m[f'pool walk+retrieved20+{v}20 size']:.0f})")
            print(f"  pools: walk {m['pool walk']:.2f} ({m['pool walk size']:.0f}), walk+retrieved20 "
                  f"{m['pool walk+retrieved20']:.2f} ({m['pool walk+retrieved20 size']:.0f})")
    with open(path(args.output), "w") as handle:
        json.dump(res, handle, indent=1)
    print("wrote", args.output)
    if args.export:
        with open(path(args.export), "w") as handle:
            json.dump(export, handle)
        print("wrote", args.export, f"({len(export)} sample-slots)")
    for st, (var, p, newrank) in pilots_out.items():
        n = 0
        with open(path(p), "w") as handle:
            for o in jp.read_jsonl(C.SETS[st][0]):
                k = (o["slot"], o["sample_id"])
                if k in newrank:
                    o = dict(o, retrieved=newrank[k])
                    n += 1
                handle.write(json.dumps(o) + "\n")
        print("wrote", p, f"({n} rows re-ranked by {var})")


if __name__ == "__main__":
    main()
