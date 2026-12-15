"""(no API) Item 1 of the imagined-sample follow-ups (free-tests-pooling-and-prototypes.md): give terms WITHOUT
training samples a prototype in the supervised prototype model, built from their LLM-imagined samples and limited to
the terms that are valid answers for the slot (semantic slot graph), so that it can answer unseen labels.

methods.prototype_model: prototype(term) = unit(0.5 * centroid of its training samples + 0.5 * centred term vector)
for a training label, the centred term vector alone for any other term; bias = 0.1 * log label share + --bonus for
terms without training samples. Vocabularies compared (term vectors of the training labels: label_syn, as now):
  closed                     training labels only (production `prototype`)
  open_all:label_syn         + every ontology term, label_syn vectors (September's prototype_open)
  open_valid:<X>             + the slot's valid terms, unseen ones described by X:
                             label_syn | label | llm_kw_sb_mean | label_llm_kw_parents | mix (unit(label + llm_kw_sb_mean))
Study-grouped CV (project groups, 5 folds, --fold_seeds seeds), cleaned training set. Per slot and bonus:
top-1 on all samples / samples whose gold IS a training label (seen) / samples whose gold is not (unseen);
unseen top-5 and top-20 (as a candidate generator); macro over labels; and the share of seen-label samples whose
top-1 became an unseen term (the cost). Unseen top-1 counts the gold's twin as right.

python3 experiments/open_prototypes.py --output $X/open_prototypes.json   (on the Mac: h5py; ~10 min)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import SLOTS, load_npz, path, read_tsv, select_samples, study_folds  # noqa: E402
from methods import prototype_model, prototype_scores  # noqa: E402
import jev_conformal as C  # noqa: E402
import jev_walk_v2 as V  # noqa: E402
import prototype_recall as PR  # noqa: E402

TT = PR.TT
VARIANTS = ["label_syn", "label", "llm_kw_sb_mean", "label_llm_kw_parents", "mix:label+llm_kw_sb_mean"]


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--samples", default="~/MicrobeAtlasProject/metalog/clean/training_set.clean.tsv.gz")
    a.add_argument("--keywords", default="~/MicrobeAtlasProject/metalog/keywords__large1024.npz")
    a.add_argument("--sub_biomes", default="~/MicrobeAtlasProject/metalog/sub_biomes__large1024.npz")
    a.add_argument("--vectors", nargs="+", default=[f"{TT}/term_variants.h5"])
    a.add_argument("--variants", default=f"{TT}/variants.tsv.gz")
    a.add_argument("--llm_variants", default=f"{TT}/llm_variants.tsv.gz")
    a.add_argument("--llm_extra", nargs="*", default=[], help="SUFFIX=PATH as prototype_recall.py")
    a.add_argument("--extra_variants", nargs="*", default=[], help="more unseen-term variants, e.g. llm_kw_sb_v3_mean")
    a.add_argument("--bonus", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3, 0.5])
    a.add_argument("--fold_seeds", type=int, default=1)
    a.add_argument("--project_groups", default=V.GROUPS)
    a.add_argument("--mixes", nargs="*", default=[], help="more mix:A+B+... term vectors (prototype_recall.term_side), "
                   "usable in --extra_variants, e.g. pooled September + v5 samples")
    a.add_argument("--sampleability", default=None, help="the v5 variants TSV: adds open_valid_s:<X> arms, where only "
                   "unseen terms judged sampleable for the slot get the bonus")
    a.add_argument("--reference", default="open_valid:mix:label+llm_kw_sb_mean",
                   help="arm every other arm is compared with, at the same bonus (project-group bootstrap)")
    a.add_argument("--boot", type=int, default=2000)
    a.add_argument("--output", required=True)
    args = a.parse_args(argv)
    ctx, F, _, valid, rctx = C.load_ctx()
    P = C.Prep(ctx, F, rctx)
    variants = read_tsv(args.variants)
    llms = []
    for s, p in [("", args.llm_variants)] + [tuple(x.split("=", 1)) for x in args.llm_extra]:
        d = read_tsv(p)
        d["block"] = d["block"].fillna("both")
        llms.append((d, s))
    terms = sorted(set(variants.term_id))
    tix = {t: i for i, t in enumerate(terms)}
    T = PR.term_side(variants, llms, PR.load_h5(args.vectors), terms, mixes=args.mixes)
    TM = {v: T[v][0][:, 0, :] for v in VARIANTS + args.extra_variants}  # one prototype per term (means only)
    (kr, K), (sr, B) = load_npz(args.keywords), load_npz(args.sub_biomes)
    samples = select_samples(args.samples, [set(kr), set(sr)])
    X = np.hstack([K[[kr[s] for s in samples["sample_id"]]], B[[sr[s] for s in samples["sample_id"]]]]) / np.sqrt(2)
    groups = V.load_groups(args.project_groups)
    units = samples["study_code"].map(lambda s: groups.get(s, s)).to_numpy()
    print(f"{len(samples)} samples, {len(set(units))} project groups", flush=True)
    arms = ["closed", "open_all:label_syn"] + [f"open_valid:{v}" for v in VARIANTS + args.extra_variants]
    bad = {}
    if args.sampleability:
        sa = read_tsv(args.sampleability)
        sa = sa[sa["sampleable"] == "False"]
        bad = {slot: set(sa.loc[sa["slot"] == slot, "term_id"]) for slot in SLOTS}
        arms += [f"open_valid_s:{v}" for v in VARIANTS + args.extra_variants]
    acc = {}  # (slot, arm, bonus) -> lists
    for seed in range(args.fold_seeds):
        for tr, te in study_folds(units, 5, seed):
            for slot in SLOTS:
                y = samples[slot].to_numpy()
                a_, b_ = tr[y[tr] != ""], te[y[te] != ""]
                a_ = a_[np.isin(y[a_], terms)]
                b_ = b_[np.isin(y[b_], terms)]
                closed = sorted(set(y[a_]))
                seen = np.isin(y[b_], closed)
                for arm in arms:
                    if arm == "closed":
                        vocab, var = closed, "label_syn"
                    elif arm == "open_all:label_syn":
                        vocab, var = terms, "label_syn"
                    else:
                        var = arm.split(":", 1)[1]
                        if not PR.variant_applies_to_slot(var, slot):
                            continue
                        vocab = sorted(set(closed) | (valid[slot] & set(terms)))
                    rows = np.array([tix[t] for t in vocab])
                    vec = TM["label_syn"][rows].copy()
                    unseen_rows = ~np.isin(np.array(vocab), closed)
                    vec[unseen_rows] = TM[var][rows][unseen_rows]
                    vocab = np.array(vocab)
                    for bonus in (args.bonus if arm != "closed" else [0.0]):
                        model = prototype_model(X[a_], y[a_], vec, vocab, 0.5, 0.1, bonus)
                        if arm.startswith("open_valid_s:"):  # no bonus for unseen terms judged not sampleable
                            no = unseen_rows & np.isin(vocab, list(bad.get(slot, ())))
                            model = (model[0], model[1], model[2] - bonus * no)
                        Sc = prototype_scores(X[b_], model)
                        part = np.argpartition(-Sc, 19, axis=1)[:, :20] if Sc.shape[1] > 20 else np.argsort(-Sc, axis=1)
                        top = np.take_along_axis(part, np.argsort(-np.take_along_axis(Sc, part, 1), axis=1), 1)
                        pred = vocab[top[:, 0]]
                        gold = y[b_]
                        right1 = np.array([P.correct(p, g) for p, g in zip(pred, gold)])
                        r5 = np.array([any(P.correct(vocab[j], g) for j in row[:5]) for row, g in zip(top, gold)])
                        r20 = np.array([any(P.correct(vocab[j], g) for j in row[:20]) for row, g in zip(top, gold)])
                        took_unseen = ~np.isin(pred, closed)
                        d = acc.setdefault((slot, arm, bonus), {"r1": [], "r5": [], "r20": [], "seen": [], "gold": [],
                                                                "took_unseen": [], "unit": []})
                        d["r1"].append(right1); d["r5"].append(r5); d["r20"].append(r20)
                        d["seen"].append(seen); d["gold"].append(gold); d["took_unseen"].append(took_unseen)
                        d["unit"].append(units[b_])
            print(f"seed {seed} fold done", flush=True)
    res = {}
    for (slot, arm, bonus), d in acc.items():
        r1, r5, r20 = (np.concatenate(d[k]) for k in ("r1", "r5", "r20"))
        seen, gold, tu = np.concatenate(d["seen"]), np.concatenate(d["gold"]), np.concatenate(d["took_unseen"])
        labs = sorted(set(gold))
        res[f"{slot}|{arm}|bonus {bonus:g}"] = {
            "top1": float(r1.mean()), "top1 seen-label samples": float(r1[seen].mean()),
            "top1 unseen-label samples": float(r1[~seen].mean()) if (~seen).any() else None,
            "unseen top5": float(r5[~seen].mean()) if (~seen).any() else None,
            "unseen top20": float(r20[~seen].mean()) if (~seen).any() else None,
            "macro top1": float(np.mean([r1[gold == l].mean() for l in labs])),
            "seen-label samples answered with an unseen term": float(tu[seen].mean()),
            "unseen share": float((~seen).mean())}
    # differences with --reference at the same bonus (same folds, same samples), 95 % project-group bootstrap
    import imagined_v5_tests as IT
    for (slot, arm, bonus), d in acc.items():
        ref = acc.get((slot, args.reference, bonus))
        if ref is None or arm == args.reference:
            continue
        a1, b1 = np.concatenate(d["r1"]).astype(float), np.concatenate(ref["r1"]).astype(float)
        seen, units_ = np.concatenate(d["seen"]), np.concatenate(d["unit"])
        inv, W = IT.group_weights(units_, args.boot)
        m = res[f"{slot}|{arm}|bonus {bonus:g}"]
        m["d top1 vs reference"] = IT.boot_mean(a1 - b1, inv, W)
        if (~seen).any():
            inv_u, W_u = IT.group_weights(units_[~seen], args.boot)
            m["d unseen top1 vs reference"] = IT.boot_mean((a1 - b1)[~seen], inv_u, W_u)
    with open(path(args.output), "w") as handle:
        json.dump(res, handle, indent=1)
    for slot in SLOTS:
        print(f"\n== {slot} (unseen-label samples: {res[f'{slot}|closed|bonus 0']['unseen share']:.1%})")
        print("  arm | bonus: top1 all / seen / unseen | unseen top5 / top20 | macro | seen answered unseen")
        for k, m in res.items():
            if k.startswith(slot + "|"):
                print(f"  {k[len(slot) + 1:]:48s} {m['top1']:.3f} / {m['top1 seen-label samples']:.3f} / "
                      f"{(m['top1 unseen-label samples'] or 0):.3f} | {(m['unseen top5'] or 0):.3f} / "
                      f"{(m['unseen top20'] or 0):.3f} | {m['macro top1']:.3f} | "
                      f"{m['seen-label samples answered with an unseen term']:.3f}" +
                      "".join(f" | {lab} {m[k][0]:+.3f} [{m[k][1]:+.3f},{m[k][2]:+.3f}]"
                              for lab, k in (("d all", "d top1 vs reference"), ("d unseen", "d unseen top1 vs reference"))
                              if k in m))
    print("wrote", args.output)


if __name__ == "__main__":
    main()
