"""(no API) Free test 2 of set-valued-design-graded-acceptability.md: do the LLM-imagined sample prototypes of
term-text-variants.md (idea B: 3 imagined samples per term, gpt-5.1) help candidate RECALL once retrieval is limited
to the terms that are valid answers for the slot (semantic slot graph), alone or in union with the walk's candidates?

Idea B was tested over all 18,849 terms, where imagined samples of thousands of anatomy terms crowded out the right
ones (term-text-variants.md: unseen-label retrieval worse with every LLM variant). Here every variant ranks only the
slot's valid answers.

Sample side: [keywords, sub-biome] / sqrt(2), as 5_evaluate.py. Term side (two blocks, as term_text_variants.py):
  label, label_syn                 the plain label (zero-shot best) and label + synonyms (the walk's `retrieved`)
  llm_kw_mean, llm_kw_sb_mean      imagined keyword lists (both blocks) / keyword + sub-biome blocks, mean of the 3
  llm_kw_max, llm_kw_sb_max        the same, max similarity over the 3 imagined samples (prototype-style)
  label_llm_kw_parents             label + imagined keywords + parent labels (mean)
  fused_label+kw_sb_max            z(label) + z(llm_kw_sb_max) per sample over the slot's answers (HierPrompt-style
                                   combination of a label prototype and example prototypes)
Rows: unseen-label set and pilots (semantic base runs), golds valid for the slot; right = gold or its twin.
Metrics: recall@10 / 20 / 50 alone; candidate-pool recall of
  walk (the walk's <= 30 candidates)  |  walk + retrieved top 20 (the current union)  |  walk + variant top 20  |
  walk + retrieved top 20 + variant top 20
and the pool sizes.

python3 experiments/prototype_recall.py   (on the Mac: needs h5py; ~1-2 min)
"""
import argparse
import json
import os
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


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def load_h5(p):
    import h5py
    with h5py.File(path(p), "r") as handle:
        row_of = {t.decode() if isinstance(t, bytes) else t: i for i, t in enumerate(handle["texts"][:])}
        return row_of, handle["embeddings"][:]


def term_side(variants, llm, row_of, E, terms):
    """{variant: (n_terms x n_proto x 2048) two-block term vectors} (n_proto = 1 for mean / plain variants)."""
    idx = {t: i for i, t in enumerate(terms)}
    out = {}

    def vec(text):
        return unit(E[row_of[text]].astype(np.float32))

    for name in ("label", "label_syn"):
        v = variants[variants.variant == name].set_index("term_id")["text"]
        M = np.stack([vec(v[t]) for t in terms])
        out[name] = (np.hstack([M, M]) / np.sqrt(2))[:, None, :]
    # imagined examples: per term, its 3 examples in order
    kw = llm[llm.variant == "llm_kw"].groupby("term_id")["text"].apply(list)
    kws = llm[(llm.variant == "llm_kw_sb") & (llm.block == "kw")].groupby("term_id")["text"].apply(list)
    sbs = llm[(llm.variant == "llm_kw_sb") & (llm.block == "sb")].groupby("term_id")["text"].apply(list)
    lkp = llm[llm.variant == "label_llm_kw_parents"].groupby("term_id")["text"].apply(list)
    n = 3
    dim = E.shape[1]

    def stack(series, f):
        A = np.zeros((len(terms), n, 2 * dim), np.float32)
        ok = np.zeros((len(terms), n), bool)
        for t, texts in series.items():
            if t not in idx:
                continue
            for j, x in enumerate(texts[:n]):
                if x in row_of if isinstance(x, str) else all(y in row_of for y in x):
                    A[idx[t], j] = f(x)
                    ok[idx[t], j] = True
        return A, ok
    both = lambda x: np.hstack([vec(x), vec(x)]) / np.sqrt(2)  # noqa: E731
    A, ok = stack(kw, both)
    out["llm_kw_max"] = (A, ok)
    out["llm_kw_mean"] = (np.hstack([unit((A[:, :, :dim] * ok[..., None]).sum(1))] * 2)[:, None, :] / np.sqrt(2), None)
    pairs = pd.Series({t: list(zip(kws[t], sbs[t])) for t in kws.index if t in sbs.index})
    A2, ok2 = stack(pairs, lambda x: np.hstack([vec(x[0]), vec(x[1])]) / np.sqrt(2))
    out["llm_kw_sb_max"] = (A2, ok2)
    mk = unit((A2[:, :, :dim] * ok2[..., None]).sum(1))
    ms = unit((A2[:, :, dim:] * ok2[..., None]).sum(1))
    out["llm_kw_sb_mean"] = (np.hstack([mk, ms])[:, None, :] / np.sqrt(2), None)
    A3, ok3 = stack(lkp, both)
    out["label_llm_kw_parents"] = (np.hstack([unit((A3[:, :, :dim] * ok3[..., None]).sum(1))] * 2)[:, None, :] / np.sqrt(2), None)
    return {k: (v if isinstance(v, tuple) else (v, None)) for k, v in out.items()}


def zscore(s):
    f = np.isfinite(s)
    m, sd = s[f].mean(), s[f].std() + 1e-9
    return np.where(f, (s - m) / sd, -np.inf)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--vectors", default=f"{TT}/term_variants.h5")
    a.add_argument("--variants", default=f"{TT}/variants.tsv.gz")
    a.add_argument("--llm_variants", default=f"{TT}/llm_variants.tsv.gz")
    a.add_argument("--keywords", default="~/MicrobeAtlasProject/metalog/keywords__large1024.npz")
    a.add_argument("--sub_biomes", default="~/MicrobeAtlasProject/metalog/sub_biomes__large1024.npz")
    a.add_argument("--sets", nargs="+", default=["unseen", "gated", "random"])
    a.add_argument("--output", default=C.O + "/prototype_recall.json")
    a.add_argument("--export", default=None, help="also write each sample's top --export_k terms per --export_variants "
                   "(JSON {set|slot|sample_id: {variant: [term ids]}}), e.g. for jev_graded.py build")
    a.add_argument("--export_variants", nargs="+", default=["label_llm_kw_parents", "label"])
    a.add_argument("--export_k", type=int, default=20)
    args = a.parse_args(argv)
    ctx, F, group, valid, rctx = C.load_ctx()
    P = C.Prep(ctx, F, rctx)
    variants, llm = read_tsv(args.variants), read_tsv(args.llm_variants)
    llm["block"] = llm["block"].fillna("both")
    terms = sorted(set().union(*valid.values()) & set(variants.term_id))
    tix = {t: i for i, t in enumerate(terms)}
    row_of, E = load_h5(args.vectors)
    T = term_side(variants, llm, row_of, E, terms)
    (kr, K), (sr, B) = load_npz(args.keywords), load_npz(args.sub_biomes)
    res, export = {}, {}
    for name in args.sets:
        pilot = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(C.SETS[name][0])}
        runs = {(r["slot"], r["sample_id"]): r for r in jp.read_jsonl(BASE[name])}
        for slot in ("biome", "feature", "material"):
            ans = np.array([tix[t] for t in sorted(valid[slot]) if t in tix])
            ans_ids = [terms[i] for i in ans]
            rows = [(o, runs[k]) for k, o in pilot.items() if k[0] == slot and k in runs and o["gold"] in valid[slot]
                    and o["sample_id"] in kr and o["sample_id"] in sr]
            hit = {}
            sizes = {}
            if not rows:
                continue
            X = np.stack([np.hstack([K[kr[o["sample_id"]]], B[sr[o["sample_id"]]]]) / np.sqrt(2) for o, _ in rows])
            S = {}
            for v, (TM, ok) in T.items():  # samples x answers, max over the term's prototypes
                Tm = TM[ans]
                sc = np.einsum("tpd,nd->ntp", Tm, X.astype(Tm.dtype), optimize=True)
                if ok is not None:
                    sc = np.where(ok[ans][None], sc, -np.inf)
                S[v] = sc.max(2)
            S["fused_label+kw_sb_max"] = np.stack([zscore(a) + zscore(b) for a, b in zip(S["label"], S["llm_kw_sb_max"])])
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
            for v in list(T) + ["fused_label+kw_sb_max"]:
                print(f"  {v:24s} recall@10/20/50 {m[f'{v} recall@10']:.2f} {m[f'{v} recall@20']:.2f} {m[f'{v} recall@50']:.2f}"
                      f" | pool walk+{v}20 {m[f'pool walk+{v}20']:.2f} ({m[f'pool walk+{v}20 size']:.0f})"
                      f" | walk+ret20+{v}20 {m[f'pool walk+retrieved20+{v}20']:.2f} ({m[f'pool walk+retrieved20+{v}20 size']:.0f})")
            print(f"  pools: walk {m['pool walk']:.2f} ({m['pool walk size']:.0f}), walk+retrieved20 "
                  f"{m['pool walk+retrieved20']:.2f} ({m['pool walk+retrieved20 size']:.0f})")
    with open(path(args.output), "w") as handle:
        json.dump(res, handle, indent=1)
    print("wrote", args.output)
    if args.export:
        with open(path(args.export), "w") as handle:
            json.dump(export, handle)
        print("wrote", args.export, f"({len(export)} sample-slots)")


if __name__ == "__main__":
    main()
