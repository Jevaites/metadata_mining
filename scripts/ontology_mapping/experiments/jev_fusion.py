"""(no API) Learned fusion of the signals the walk already produces, per final candidate (step 3 after
jev-finals-step2-results.md).

Per sample-slot, over the walk's final candidates (base walk, semantic layer, <= 30): a conditional logit (softmax
over the sample's candidates, L2, per slot) on
  log p_sim, log p_plain      the final Choice with / without the similar samples (stored run, one order)
  top_sim, top_plain          the candidate is that Choice's pick
  finished, log walk score    the walk ended there; its score (terminals, else scored_top)
  log walk rank               position in the walk's candidate list
  log retrieval rank          rank in the sample's embedding retrieval over the slot's answers (128 if absent)
  similar votes               how many of the 5 similar labelled samples carry that term
  used, log label count       Metalog uses the label outside the sample's project group (held-out labels count as
                              unused on the unseen set), and how often
  used x log p_sim, used x log p_plain   lets the model trust the similar samples for labels curators use
  ontology                    UBERON / PO / FOODON indicators (ENVO = 0)
Right = the gold or its twin; the loss is -log of the probability of the right candidates (samples with none are
left out of training, kept in the test).
Protocols: P = pilots (gated + random, a sample in both once), 5-fold CV over project groups x 3 seeds;
T = trained on all pilots, tested on the unseen-label set; U = unseen set, CV within it; M = pilots + unseen pooled,
CV over project groups, reported per set (one model for both regimes).
Caution: on the unseen set the gold is never a label Metalog uses (held out by construction), so 'used', the label
count and the similar samples' votes (held-out labels never appear there) tell the model the answer: U and M with
those features are optimistic; the 'no curator signals' variant drops them.
Baselines: final with similar samples (sim), without (plain), and the hand rule 'sim if its pick is a label Metalog
uses, else plain'.
Usage: python3 experiments/jev_fusion.py [--slots ...] [--output results/fusion.json]
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jev_conformal as C  # noqa: E402
import jev_pilot as jp  # noqa: E402
import jev_walk_v2 as V  # noqa: E402

FEATURES = ["log p_sim", "log p_plain", "top_sim", "top_plain", "finished", "log walk score", "log walk rank",
            "log retrieval rank", "similar votes", "used", "log label count", "used x log p_sim",
            "used x log p_plain", "UBERON", "PO", "FOODON"]
VARIANTS = {  # feature sets
    "all": FEATURES,
    "no label prior": [x for x in FEATURES if x not in ("used", "log label count", "used x log p_sim",
                                                       "used x log p_plain")],
    "no curator signals": [x for x in FEATURES if x not in ("used", "log label count", "used x log p_sim",
                                                           "used x log p_plain", "similar votes")],
    "jev only": ["log p_sim", "log p_plain", "top_sim", "top_plain"],
}
BASE = {"gated": C.O + "/gatedsem_v2_base.jsonl", "random": C.O + "/randomsem_v2_base.jsonl",
        "unseen": C.O + "/unseensem_v2_base.jsonl"}


def contexts():
    raw = json.load(open(C.SEM))
    lock, group = V.load_lockbox(V.LOCKBOX), V.load_groups(V.GROUPS)
    dev = V.dev_inputs(raw, lock, group)
    hold = V.load_holdout(os.path.join(os.path.dirname(C.SEM), "heldout_labels.json"))
    return (jp.Ctx(dev, SimpleNamespace(min_studies=1)),
            jp.Ctx(V.apply_holdout(dev, hold), SimpleNamespace(min_studies=1)), group)


def samples(name, ctx_use, group, P, valid):
    """-> rows: {slot, sid, group, gold, cands, X (cands x features), ok, p_sim, p_plain}."""
    pilot = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(C.SETS[name][0])}
    out = []
    for r in jp.read_jsonl(BASE[name]):
        o = pilot.get((r["slot"], r["sample_id"]))
        if o is None or o["gold"] not in valid[r["slot"]] or not r.get("final") or len(r["cands"]) < 1:
            continue
        slot, cands, g = r["slot"], list(r["cands"]), group.get(o["study"], o["study"])
        ps = np.asarray(r["final"]["probs"], float)
        pp = np.asarray((r.get("final_plain") or r["final"])["probs"], float)
        answers = P.answers[slot]
        ret = [t for t in o.get("retrieved") or [] if t in answers]
        rrank = {t: i for i, t in reversed(list(enumerate(ret)))}
        votes = {}
        for s in o.get("similar") or []:
            votes[s.get("term")] = votes.get(s.get("term"), 0) + 1
        _, freq = ctx_use.vocab(slot, g)
        term_score = dict(r.get("scored_top") or {})
        term_score.update(r.get("terminals") or {})
        X = []
        for i, t in enumerate(cands):
            used = float(freq.get(t, 0) > 0)
            ls, lp = np.log(max(ps[i], 1e-4)), np.log(max(pp[i], 1e-4))
            pre = t.split("_")[0]
            X.append([ls, lp, float(i == int(np.argmax(ps))), float(i == int(np.argmax(pp))),
                      float(t in (r.get("terminals") or {})), np.log(max(term_score.get(t, 0.0), 1e-4)),
                      np.log1p(i), np.log1p(rrank.get(t, 128)), float(votes.get(ctx_use.label(t), 0)),
                      used, np.log1p(freq.get(t, 0)), used * ls, used * lp,
                      float(pre == "UBERON"), float(pre == "PO"), float(pre == "FOODON")])
        ok = np.array([P.correct(t, o["gold"]) for t in cands])
        out.append(dict(set=name, slot=slot, sid=r["sample_id"], group=g, gold=o["gold"], cands=cands,
                        X=np.array(X), ok=ok, p_sim=ps, p_plain=pp, used_top_sim=X[int(np.argmax(ps))][9]))
    return out


# ----------------------------------------------------------------------------- the model
def fit(rows, l2=1e-2, iters=600, lr=0.05, keep=None):
    """Conditional logit by Adam on mean(-log P(right)) + l2/2 |w|^2 over standardised features (padded tensors).
    keep: boolean mask of the features used (the others get weight 0). -> (w, mu, sd)."""
    rows = [r for r in rows if r["ok"].any()]
    Xall = np.vstack([r["X"] for r in rows])
    mu, sd = Xall.mean(0), Xall.std(0) + 1e-6
    if keep is not None:
        sd = np.where(keep, sd, np.inf)
    n, k, f = len(rows), max(len(r["cands"]) for r in rows), Xall.shape[1]
    X = np.zeros((n, k, f)); mask = np.zeros((n, k), bool); ok = np.zeros((n, k))
    for a, r in enumerate(rows):
        m = len(r["cands"])
        X[a, :m] = (r["X"] - mu) / sd
        mask[a, :m] = True
        ok[a, :m] = r["ok"]
    w = np.zeros(f)
    m1, v1 = np.zeros(f), np.zeros(f)
    for it in range(1, iters + 1):
        s_ = np.where(mask, X @ w, -np.inf)
        p = np.exp(s_ - s_.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        q = p * ok; q /= q.sum(1, keepdims=True)
        grad = l2 * w + np.einsum("nk,nkf->f", p - q, X) / n
        m1 = 0.9 * m1 + 0.1 * grad
        v1 = 0.999 * v1 + 0.001 * grad ** 2
        w -= lr * (m1 / (1 - 0.9 ** it)) / (np.sqrt(v1 / (1 - 0.999 ** it)) + 1e-8)
    return w, mu, sd


def predict(model, r):
    w, mu, sd = model
    s = ((r["X"] - mu) / sd) @ w
    p = np.exp(s - s.max())
    return p / p.sum()


def metrics(rows, probs):
    top = np.array([bool(r["ok"][int(np.argmax(p))]) for r, p in zip(rows, probs)])
    return dict(n=len(rows), top1=float(top.mean()), auroc=C.auroc(top, [p.max() for p in probs]))


def baselines(rows):
    out = {}
    for name, f in (("sim", lambda r: r["p_sim"]), ("plain", lambda r: r["p_plain"]),
                    ("rule: sim if its pick is a used label, else plain",
                     lambda r: r["p_sim"] if r["used_top_sim"] else r["p_plain"])):
        out[name] = metrics(rows, [f(r) for r in rows])
    return out


def loss(model, rows):
    return float(-np.mean([np.log(max((predict(model, r) * r["ok"]).sum(), 1e-12)) for r in rows if r["ok"].any()]))


def cv(rows, l2, seeds=3, keep=None):  # noqa: E302
    """Out-of-fold fused probabilities (mean over seeds of each row's held-out prediction)."""
    groups = sorted({r["group"] for r in rows})
    acc = [np.zeros(len(r["cands"])) for r in rows]
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        fold = {g: i % 5 for i, g in enumerate(rng.permutation(groups))}
        for f in range(5):
            tr = [r for r in rows if fold[r["group"]] != f]
            model = fit(tr, l2, keep=keep)
            for i, r in enumerate(rows):
                if fold[r["group"]] == f:
                    acc[i] += predict(model, r) / seeds
    return acc


def main(argv=None):
    import argparse
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--slots", nargs="+", default=["biome", "feature", "material"])
    a.add_argument("--l2", type=float, default=1e-3, help="L2 on the standardised weights (the loss is a mean)")
    a.add_argument("--protocols", nargs="+", default=["P", "T", "U", "M"])
    a.add_argument("--variants", nargs="+", default=list(VARIANTS))
    a.add_argument("--output", default=None)
    args = a.parse_args(argv)
    ctx, F, group, valid, rctx = C.load_ctx()
    P = C.Prep(ctx, F, rctx)
    ctx_dev, ctx_hold, group = contexts()
    D = {s: samples(s, ctx_hold if s == "unseen" else ctx_dev, group, P, valid) for s in BASE}
    pil = {}
    for s in ("gated", "random"):
        for r in D[s]:
            pil.setdefault((r["slot"], r["sid"]), r)
    pil = list(pil.values())
    res = {}
    for slot in args.slots:
        Pr = [r for r in pil if r["slot"] == slot]
        Ur = [r for r in D["unseen"] if r["slot"] == slot]
        for s in ("gated", "random"):
            res[f"P|{slot}|{s}"] = baselines([r for r in Pr if r["set"] == s])
        res[f"T|{slot}|unseen"] = baselines(Ur)
        res[f"U|{slot}|unseen"] = baselines(Ur)
        for var in args.variants:
            keep = np.array([x in VARIANTS[var] for x in FEATURES])
            if "P" in args.protocols:
                probs = cv(Pr, args.l2, keep=keep)
                for s in ("gated", "random"):
                    idx = [i for i, r in enumerate(Pr) if r["set"] == s]
                    res[f"P|{slot}|{s}"][f"fused: {var}"] = metrics([Pr[i] for i in idx], [probs[i] for i in idx])
            if "T" in args.protocols:
                model = fit(Pr, args.l2, keep=keep)
                res[f"T|{slot}|unseen"][f"fused: {var}"] = dict(metrics(Ur, [predict(model, r) for r in Ur]),
                                                              weights=dict(zip(FEATURES, np.round(model[0], 3).tolist())))
            if "U" in args.protocols:
                res[f"U|{slot}|unseen"][f"fused: {var}"] = metrics(Ur, cv(Ur, args.l2, keep=keep))
            if "M" in args.protocols:  # one model for both regimes: pilots + unseen pooled, CV over project groups
                Mr = Pr + [r for r in Ur if (r["slot"], r["sid"]) not in {(x["slot"], x["sid"]) for x in Pr}]
                probs = cv(Mr, args.l2, keep=keep)
                for s in ("gated", "random", "unseen"):
                    idx = [i for i, r in enumerate(Mr) if r["set"] == s]
                    key = f"M|{slot}|{s}"
                    res.setdefault(key, baselines([Mr[i] for i in idx]))[f"fused: {var}"] = \
                        metrics([Mr[i] for i in idx], [probs[i] for i in idx])
        print(slot, "done", flush=True)
    out = args.output or C.O + "/fusion_%s.json" % "_".join(args.slots)
    json.dump(res, open(out, "w"), indent=1, default=float)
    print("wrote", out)


if __name__ == "__main__":
    main()
