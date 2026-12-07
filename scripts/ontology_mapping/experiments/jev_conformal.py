"""(no API) Prediction sets on the final Choice of jev_walk_v2 runs (step 1 after codex-cited-papers-review.md).

Per slot, on samples whose gold is valid for the slot (semantic slot graph), with the final Choice probabilities
(p_sim: with similar samples, p_plain: without, p_avg: their mean); a candidate is right when it is the gold or its
twin in the other ontology (blood material / blood):
  flat sets      split conformal, LAC score 1 - p(right candidate) (inf when no candidate is right); the set keeps the
                 candidates with 1 - p <= q-hat, at least the top one
  1-node sets    Zhang, Li & Bastani (ICLR 2025) with one node: among answer terms whose mass (candidates at or below)
                 >= tau, the most specific (no qualifying term below) with the highest mass; none -> abstain (root);
                 covered = the gold or a broader term; tau = the smallest grid value reaching the target on calibration
Protocols: A = calibrate on the gated + random pilots (base arm, semantic layer), test on the unseen-label set (base
and full); B = within each set, 5-fold cross-validation over project groups, 3 seeds.
The reviewer-score rule of the supervised pipeline (<= 3 terms, d 0.7, lam cross-fitted to an accuracy target) is
compared with the 1-term rule and the top candidate by --rules (bottom of the file).
Usage: python3 experiments/jev_conformal.py [--slots biome feature material] [--output results/conformal_sets.json]
       python3 experiments/jev_conformal.py --rules --slots feature   (one slot per call keeps each under ~90 s)
"""
import json, os, sys, math
from types import SimpleNamespace
import numpy as np
EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP); sys.path.insert(0, os.path.dirname(EXP))
import jev_walk_v2 as V
import jev_pilot as jp
import jev_open_topdown as T
F_DIR = os.path.expanduser("~/MicrobeAtlasProject/ontology_mapping/experiments/jev/followups")
O = F_DIR + "/results"
SEM = F_DIR + "/inputs_semantic.json"

def load_ctx():
    raw = json.load(open(SEM))
    lock, group = V.load_lockbox(V.LOCKBOX), V.load_groups(V.GROUPS)
    inputs = V.dev_inputs(raw, lock, group)
    ctx = jp.Ctx(inputs, SimpleNamespace(min_studies=1))
    F = T.Forest(ctx, inputs.get("open_roots") or T.open_roots(inputs["terms"]), links="isa",
                 curated=T.load_curated(os.path.join(EXP, "curated_top_layer.tsv")), semantic=inputs.get("semantic_graph"))
    rctx = jp.Ctx(raw, SimpleNamespace(min_studies=1))
    return ctx, F, group, V.load_slot_graph(SEM), rctx

SETS = {"gated": (F_DIR + "/gated_walk_v2.jsonl", O + "/gatedsem_v2_base.jsonl"),
        "random": (F_DIR + "/random_walk_v2.jsonl", O + "/randomsem_v2_base.jsonl"),
        "unseen": (F_DIR + "/unseen_walk_v2.jsonl", O + "/unseensem_v2_base.jsonl"),
        "unseen_full": (F_DIR + "/unseen_walk_v2.jsonl", O + "/unseen_v2_full.jsonl")}

def rows(name, ctx, group, valid):
    pilot, resp = SETS[name]
    P = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(pilot)}
    out = []
    for r in jp.read_jsonl(resp):
        if name == "unseen_full" and r.get("arm") != "full":
            continue
        o = P.get((r["slot"], r["sample_id"]))
        if o is None or o["gold"] not in valid[r["slot"]] or not r.get("final") or not r["cands"]:
            continue
        v = V.views(r)[""]
        out.append(dict(set=name, slot=r["slot"], sid=r["sample_id"], gold=o["gold"],
                        group=group.get(o["study"], o["study"]), cands=list(v["cands"]),
                        p_sim=np.asarray(v["final"]["probs"], float),
                        p_plain=np.asarray((v.get("final_plain") or v["final"])["probs"], float)))
    return out

class Prep:
    """Per row: correctness of each candidate, LAC scores per prob variant, 1-node structured option table."""
    def __init__(self, ctx, F, rctx):
        self.ctx, self.anc, self.terms = ctx, ctx.anc, ctx.terms
        self.answers = {s: F.tree(V.tree_name(F, s), s, "-")["answers"] for s in ("biome", "feature", "material")}
        self.ic = {s: V.ic_function(rctx, s) for s in self.answers}

    def correct(self, t, g):
        return t == g or V.is_twin(t, g, self.terms)

    def covers(self, t, g):
        return self.correct(t, g) or t in self.anc.get(g, ())

    def prep(self, r):
        g, cands = r["gold"], r["cands"]
        r["ok"] = np.array([self.correct(c, g) for c in cands])
        r["p_avg"] = (r["p_sim"] + r["p_plain"]) / 2
        nodes = set()
        for c in cands:
            nodes |= ({c} | set(self.anc.get(c, ()))) & self.answers[r["slot"]] | {c}
        tab = []
        for t in nodes:
            below = np.array([c == t or t in self.anc.get(c, ()) for c in cands])
            tab.append((len(self.anc.get(t, ())), t, below))
        tab.sort(key=lambda x: (-x[0], x[1]))  # deterministic ties (set order varies with PYTHONHASHSEED)
        r["nodes"] = tab
        ids = [t for _, t, _ in tab]
        r["below_mat"] = np.array([[a != b and a in self.anc.get(b, ()) for b in ids] for a in ids], bool)
        return r

def qhat(scores, alpha):
    """Split-conformal threshold: the ceil((n + 1)(1 - alpha))-th smallest score (inf when that exceeds n)."""
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return np.inf
    return float(np.sort(scores)[k - 1])

def lac_score(r, var):
    p = r[var]
    return 1 - p[r["ok"]].max() if r["ok"].any() else np.inf

def lac_set(r, var, q):
    p = r[var]
    keep = (1 - p) <= q
    if not keep.any():
        keep[np.argmax(p)] = True
    return keep

def node_pick(r, var, tau):
    """Zhang et al. style 1-node set: among answer nodes whose mass (candidates at or below) >= tau, the minimal ones
    (no qualifying node below them); the one with the highest mass. None -> root (everything)."""
    key = "_m_" + var
    if key not in r:
        p = r[var]
        r[key] = np.array([p[b].sum() for _, _, b in r["nodes"]])
    m = r[key]
    q = np.where(m >= tau - 1e-12)[0]
    if not len(q):
        return None
    A = r["below_mat"]  # A[i, j]: node j strictly below node i
    minimal = [i for i in q if not A[i, q].any()]
    i = max(minimal, key=lambda i: m[i])
    return r["nodes"][i][1]

TAUS = np.round(np.arange(0.01, 1.0001, 0.01), 2)

def node_cover_curve(R, var, P):
    """coverage per tau on rows R (root = covered)."""
    cov = np.zeros(len(TAUS))
    for r in R:
        for i, tau in enumerate(TAUS):
            t = node_pick(r, var, tau)
            cov[i] += 1 if t is None else P.covers(t, r["gold"])
    return cov / max(1, len(R))

def calib_tau(R, var, P, alpha):
    n = len(R)
    target = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    cov = node_cover_curve(R, var, P)
    ok = np.where(cov >= target - 1e-12)[0]
    return TAUS[ok[0]] if len(ok) else None  # None: always root

def evaluate(R, var, P, q=None, tau="skip"):
    out = {}
    gold = [r["gold"] for r in R]
    labels = np.array(gold)
    if q is not None:
        sets = [lac_set(r, var, q) for r in R]
        cov = np.array([bool((s & r["ok"]).any()) for s, r in zip(sets, R)])
        size = np.array([s.sum() for s in sets])
        out.update(cov=cov.mean(), cov_macro=np.mean([cov[labels == l].mean() for l in set(gold)]),
                   size=size.mean(), median=float(np.median(size)), single=(size == 1).mean(),
                   single_right=(cov & (size == 1)).mean())
    if tau != "skip":
        picks = [None if tau is None else node_pick(r, var, tau) for r in R]
        cov = np.array([True if t is None else P.covers(t, r["gold"]) for t, r in zip(picks, R)])
        exact = np.array([t is not None and P.correct(t, r["gold"]) for t, r in zip(picks, R)])
        ic = np.array([0.0 if t is None else (1.0 if P.correct(t, r["gold"]) else
                       V.ic_credit(t, r["gold"], P.anc, P.ic[r["slot"]])) for t, r in zip(picks, R)])
        out.update(n_cov=cov.mean(), n_exact=exact.mean(), n_coarser=(cov & ~exact).mean() - np.mean([t is None for t in picks]),
                   n_root=np.mean([t is None for t in picks]), n_ic=ic.mean())
    return out

def topk(R, var, k):
    cov = []
    for r in R:
        o = np.argsort(-r[var])[:k]
        cov.append(bool(r["ok"][o].any()))
    return np.mean(cov)

def cap(R):
    return np.mean([r["ok"].any() for r in R])

def node_table(r, var, P):
    """Per tau in TAUS: covered, exact, root, IC credit (cached)."""
    key = "_nt_" + var
    if key not in r:
        cov, ex, root, ic = [], [], [], []
        for tau in TAUS:
            t = node_pick(r, var, tau)
            root.append(t is None)
            cov.append(True if t is None else P.covers(t, r["gold"]))
            e = t is not None and P.correct(t, r["gold"]); ex.append(e)
            ic.append(0.0 if t is None else (1.0 if e else V.ic_credit(t, r["gold"], P.anc, P.ic[r["slot"]])))
        r[key] = (np.array(cov), np.array(ex), np.array(root), np.array(ic))
    return r[key]

def calib_tau_i(R, var, P, alpha):
    n = len(R)
    target = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    cov = np.mean([node_table(r, var, P)[0] for r in R], axis=0)
    ok = np.where(cov >= target - 1e-12)[0]
    return ok[0] if len(ok) else None

def eval_nodes(R, var, P, i):
    if i is None:
        return dict(n_cov=1.0, n_exact=0.0, n_coarser=0.0, n_root=1.0, n_ic=0.0)
    M = [node_table(r, var, P) for r in R]
    cov = np.array([m[0][i] for m in M]); ex = np.array([m[1][i] for m in M]); root = np.array([m[2][i] for m in M])
    return dict(n_cov=cov.mean(), n_exact=ex.mean(), n_coarser=(cov & ~ex & ~root).mean(), n_root=root.mean(),
                n_ic=np.mean([m[3][i] for m in M]), tau=float(TAUS[i]))


def analyse(slots):
    ctx, F, group, valid, rctx = load_ctx(); P = Prep(ctx, F, rctx)
    D = {s: [P.prep(r) for r in rows(s, ctx, group, valid)] for s in SETS}
    TARGETS = [0.5, 0.6, 0.7, 0.8, 0.9]
    VARS = ["p_sim", "p_plain", "p_avg"]
    res = {"A": {}, "B": {}, "base": {}}
    pil = {}
    for s in ("gated", "random"):
        for r in D[s]:
            pil.setdefault((r["slot"], r["sid"]), r)
    pil = list(pil.values())
    for slot in slots:
        cal = [r for r in pil if r["slot"] == slot]
        for test in ("unseen", "unseen_full"):
            T = [r for r in D[test] if r["slot"] == slot]
            key = f"{slot}|{test}"
            res["base"][key] = {"n": len(T), "cap": cap(T), **{f"top{k}_{v}": topk(T, v, k) for v in VARS for k in (1, 2, 3, 5)}}
            for v in VARS:
                for tg in TARGETS:
                    a = 1 - tg
                    q = qhat(np.array([lac_score(r, v) for r in cal]), a)
                    i = calib_tau_i(cal, v, P, a)
                    res["A"][f"{key}|{v}|{tg}"] = dict(q=q, **evaluate(T, v, P, q=q), **eval_nodes(T, v, P, i))
        # B: within-set grouped CV
        for s in ("gated", "random", "unseen", "unseen_full"):
            R = [r for r in D[s] if r["slot"] == slot]
            groups = sorted({r["group"] for r in R})
            res["base"][f"{slot}|{s}"] = {"n": len(R), "cap": cap(R), **{f"top{k}_{v}": topk(R, v, k) for v in VARS for k in (1, 2, 3, 5)}}
            for v in ("p_sim", "p_plain"):
                for tg in TARGETS:
                    acc = []
                    for seed in range(3):
                        rng = np.random.default_rng(seed); fold = {g: i % 5 for i, g in enumerate(rng.permutation(groups))}
                        for f in range(5):
                            cal = [r for r in R if fold[r["group"]] != f]; T = [r for r in R if fold[r["group"]] == f]
                            if not T: continue
                            q = qhat(np.array([lac_score(r, v) for r in cal]), 1 - tg)
                            i = calib_tau_i(cal, v, P, 1 - tg)
                            e = dict(evaluate(T, v, P, q=q), **eval_nodes(T, v, P, i)); e.pop("tau", None); e["w"] = len(T); acc.append(e)
                    W = np.array([e["w"] for e in acc])
                    res["B"][f"{slot}|{s}|{v}|{tg}"] = {k: float(np.average([e[k] for e in acc], weights=W)) for k in acc[0] if k != "w"}
        print(slot, "done", flush=True)
    return res



# ----------------------------------------------------------------------------- the reviewer-score set rule
# The supervised pipeline's 1-3 term rule (hierarchy.SetDecoder, set-valued-answers.md) applied to the final Choice:
# the candidates are the "labels" y with probability p_y (temperature-scaled), the answer terms are the candidates and
# their broader answer terms; a set S of <= 3 incomparable terms has
#   mass(S)  = sum of p_y over candidates at or below a term of S
#   worth(S) = d^(|S|-1) * sum_y p_y max_{t in S} c_t(y),  c_t(y) = 1 at y (or its twin), IC(t)/IC(y) above y
#   value(S) = worth(S) - lam * (1 - mass(S)); answer = the best set, none when its value <= 0.
# lam is cross-fitted over project-group folds: the lam answering most samples with accuracy (gold or a broader term
# in the set) >= target on the other folds.
import itertools  # noqa: E402

LAMS = np.round(np.arange(0.0, 5.0001, 0.05), 2)
TEMPS = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def scaled(p, temp):
    z = np.log(np.maximum(p, 1e-6)) / temp
    z = np.exp(z - z.max())
    return z / z.sum()


def fit_temp(R, var):
    """Temperature minimising the NLL of the (best) right candidate, over rows with a right candidate."""
    rows = [r for r in R if r["ok"].any()]
    if not rows:
        return 1.0
    nll = [-np.mean([np.log(max(scaled(r[var], T)[r["ok"]].sum(), 1e-9)) for r in rows]) for T in TEMPS]
    return float(TEMPS[int(np.argmin(nll))])


def set_prep(r, P):
    """Credit and cover matrices (answer terms x candidates), gold cover per term, term comparability."""
    if "_terms" in r:
        return
    g, cands, anc = r["gold"], r["cands"], P.anc
    ic = P.ic[r["slot"]]
    terms = [t for _, t, _ in r["nodes"]]
    cover = np.array([b for _, _, b in r["nodes"]], bool)  # term t at or above candidate y
    credit = np.zeros(cover.shape)
    for i, t in enumerate(terms):
        for j, y in enumerate(cands):
            if t == y or P.correct(t, y):
                credit[i, j] = 1.0
            elif cover[i, j]:
                credit[i, j] = min(1.0, ic(t) / ic(y)) if ic(y) > 0 else 0.0
    r["_terms"], r["_cover"], r["_credit"] = terms, cover, credit
    r["_gold_cov"] = np.array([P.covers(t, g) for t in terms])
    r["_gold_exact"] = np.array([P.correct(t, g) for t in terms])
    icg = ic(g)
    r["_gold_credit"] = np.array([1.0 if P.correct(t, g) else (min(1.0, ic(t) / icg) if t in anc.get(g, ()) and icg > 0
                                                               else 0.0) for t in terms])
    r["_cmp"] = r["below_mat"] | r["below_mat"].T


def set_table(r, var, temp, P, max_terms=3, discount=0.7, n_cand=10, min_mass=0.02):
    """-> per template: mass, worth, covered (gold or broader in S), exact single, size."""
    key = ("_st", var, temp, max_terms, discount)
    if key in r:
        return r[key]
    set_prep(r, P)
    p = scaled(r[var], temp)
    q = r["_cover"].astype(float) @ p
    idx = [i for i in np.argsort(-q, kind="stable")[:n_cand] if q[i] >= min_mass]
    M, W, cov, ex, size, exin, cred = [], [], [], [], [], [], []
    for m in range(1, max_terms + 1):
        for S in itertools.combinations(idx, m):
            if any(r["_cmp"][a, b] for a, b in itertools.combinations(S, 2)):
                continue
            S = list(S)
            M.append(float(p @ r["_cover"][S].any(0)))
            W.append(discount ** (m - 1) * float(p @ r["_credit"][S].max(0)))
            cov.append(bool(r["_gold_cov"][S].any()))
            ex.append(m == 1 and bool(r["_gold_exact"][S[0]]))
            size.append(m)
            exin.append(bool(r["_gold_exact"][S].any()))
            cred.append(discount ** (m - 1) * float(r["_gold_credit"][S].max()))
    r[key] = tuple(np.array(x) for x in (M, W, cov, ex, size, exin, cred))
    return r[key]


def set_curve(r, var, temp, P, **kw):
    """Per lam in LAMS: answered, covered, exact single, size, gold exactly in the set, reviewer credit."""
    M, W, cov, ex, size, exin, cred = set_table(r, var, temp, P, **kw)
    out = np.zeros((len(LAMS), 6))
    if not len(M):
        return out
    for i, lam in enumerate(LAMS):
        v = W - lam * (1 - M)
        k = int(np.argmax(v))
        if v[k] > 0:
            out[i] = (1, cov[k], ex[k], size[k], exin[k], cred[k])
    return out


def reviewer_sets(R, var, P, target, max_terms=3, discount=0.7, seeds=3, temp=None):
    """Cross-fitted over project-group folds: temperature and lam fitted on the other folds. -> metrics."""
    groups = sorted({r["group"] for r in R})
    acc = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        fold = {g: i % 5 for i, g in enumerate(rng.permutation(groups))}
        for f in range(5):
            cal = [r for r in R if fold[r["group"]] != f]
            test = [r for r in R if fold[r["group"]] == f]
            if not test:
                continue
            T = temp if temp is not None else fit_temp(cal, var)
            C = np.array([set_curve(r, var, T, P, max_terms=max_terms, discount=discount) for r in cal])
            n_ans, n_cov = C[:, :, 0].sum(0), C[:, :, 1].sum(0)
            ok = np.where((n_cov / np.maximum(n_ans, 1) >= target) & (n_ans > 0))[0]
            i = int(ok[n_ans[ok].argmax()]) if len(ok) else len(LAMS) - 1
            X = np.array([set_curve(r, var, T, P, max_terms=max_terms, discount=discount)[i] for r in test])
            acc.append((len(test), X))
    X = np.vstack([x for _, x in acc])
    ans = X[:, 0] > 0
    return dict(answered=ans.mean(), covered=X[:, 1].mean(), acc=X[ans, 1].mean() if ans.any() else float("nan"),
                exact_single=X[:, 2].mean(), sets=(X[:, 3] > 1).mean(), size=X[ans, 3].mean() if ans.any() else 0.0,
                exact_in=X[:, 4].mean(), credit=X[:, 5].mean())


def top1_metrics(R, var, P):
    """Always the top candidate: covered = right, credit = exact 1 / IC share for a broader pick."""
    ex, cred = [], []
    for r in R:
        set_prep(r, P)
        t = r["cands"][int(np.argmax(r[var]))]
        i = r["_terms"].index(t)
        ex.append(bool(r["_gold_exact"][i])); cred.append(float(r["_gold_credit"][i]))
    return dict(answered=1.0, covered=float(np.mean([r["_gold_cov"][r["_terms"].index(r["cands"][int(np.argmax(r[var]))])]
                                                   for r in R])), exact_single=float(np.mean(ex)), exact_in=float(np.mean(ex)),
                credit=float(np.mean(cred)), sets=0.0, size=1.0)


def compare_rules(slots, sets=("gated", "random", "unseen", "unseen_full"), targets=(0.7, 0.8, 0.9)):
    ctx, F, group, valid, rctx = load_ctx()
    P = Prep(ctx, F, rctx)
    out = {}
    for s in sets:
        D = [P.prep(r) for r in rows(s, ctx, group, valid)]
        for slot in slots:
            R = [r for r in D if r["slot"] == slot]
            for var in ("p_sim", "p_plain"):
                out[f"{slot}|{s}|{var}|top1"] = top1_metrics(R, var, P)
                for tg in targets:
                    out[f"{slot}|{s}|{var}|1term|{tg}"] = reviewer_sets(R, var, P, tg, max_terms=1)
                    out[f"{slot}|{s}|{var}|3terms|{tg}"] = reviewer_sets(R, var, P, tg, max_terms=3)
    return out



# ----------------------------------------------------------------------------- step 2: score the finals runs
FINALS = {"gated": O + "/gated_finals.jsonl", "random": O + "/random_finals.jsonl", "unseen": O + "/unseen_finals.jsonl"}
TARGET = {"biome": 0.8, "feature": 0.5, "material": 0.7}  # flat-set coverage targets below each slot's ceiling


def finals_rows(name, ctx, group, valid, lst, agg):
    """Rows as rows() for one candidate list of a finals run: agg 'o0' = the first option order, 'mean3' = the mean
    over the orders (renormalised)."""
    pilot = SETS[name][0]
    P_ = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(pilot)}
    out = []
    for r in jp.read_jsonl(FINALS[name]):
        o = P_.get((r["slot"], r["sample_id"]))
        f = (r.get("finals") or {}).get(lst) or {}
        if o is None or o["gold"] not in valid[r["slot"]] or not f.get("sim") or not f.get("plain"):
            continue
        def agg_p(ps):
            a = np.asarray(ps[:1] if agg == "o0" else ps, float).mean(0)
            return a / max(a.sum(), 1e-9)
        out.append(dict(set=name, slot=r["slot"], sid=r["sample_id"], gold=o["gold"],
                        group=group.get(o["study"], o["study"]), cands=list(r["lists"][lst]),
                        p_sim=agg_p(f["sim"]), p_plain=agg_p(f["plain"])))
    return out


def auroc(y, z):
    y, z = np.asarray(y, bool), np.asarray(z, float)
    if y.all() or not y.any():
        return float("nan")
    pos, neg = z[y], z[~y]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def boot_diff(a, b, groups, reps=2000, seed=0):
    """Mean of a - b (paired rows) with a 95 % project-group bootstrap interval."""
    a, b, groups = np.asarray(a, float), np.asarray(b, float), np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    d = a - b
    bs = [d[np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])].mean() for _ in range(reps)]
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def score_finals(sets, slots, lists=("w30", "w10", "rrf10", "rrf20"), rules=True):
    ctx, F, group, valid, rctx = load_ctx()
    P = Prep(ctx, F, rctx)
    out = {}
    for name in sets:
        R = {(lst, agg): [P.prep(r) for r in finals_rows(name, ctx, group, valid, lst, agg)]
             for lst in lists for agg in ("o0", "mean3")}
        for slot in slots:
            S = {k: {(r["slot"], r["sid"]): r for r in v if r["slot"] == slot} for k, v in R.items()}
            keys = sorted(set.intersection(*[set(v) for v in S.values()]))
            if not keys:
                continue
            groups = [S[(lists[0], "o0")][k]["group"] for k in keys]
            top1 = {}
            for (lst, agg), rows_ in S.items():
                X = [rows_[k] for k in keys]
                for var in ("p_sim", "p_plain", "blend"):
                    if var == "blend":  # the plain / similar mean
                        for r in X:
                            r["blend"] = r["p_avg"]
                    ok = np.array([bool(r["ok"][int(np.argmax(r[var]))]) for r in X])
                    top1[(lst, agg, var)] = ok
                    inl = np.array([r["ok"].any() for r in X])
                    m = {"n": len(X), "gold among candidates": float(inl.mean()), "top1": float(ok.mean()),
                         "top1 when gold among candidates": float(ok[inl].mean()) if inl.any() else float("nan"),
                         "AUROC top prob": auroc(ok, [r[var].max() for r in X])}
                    if var != "blend":
                        tg = TARGET[slot]
                        accs = []
                        for seed in range(3):
                            rng = np.random.default_rng(seed)
                            ug = sorted(set(groups))
                            fold = {g: i % 5 for i, g in enumerate(rng.permutation(ug))}
                            for f in range(5):
                                cal = [r for r in X if fold[r["group"]] != f]
                                te = [r for r in X if fold[r["group"]] == f]
                                if te:
                                    q = qhat(np.array([lac_score(r, var) for r in cal]), 1 - tg)
                                    e = evaluate(te, var, P, q=q)
                                    accs.append((len(te), e["cov"], e["size"]))
                        W_ = np.array([a[0] for a in accs])
                        m[f"conformal cov@{tg}"] = float(np.average([a[1] for a in accs], weights=W_))
                        m[f"conformal size@{tg}"] = float(np.average([a[2] for a in accs], weights=W_))
                        if rules and agg == "mean3":
                            rr = reviewer_sets(X, var, P, 0.8)
                            m.update({f"rule@0.8 {k}": v for k, v in rr.items()})
                    out[f"{name}|{slot}|{lst}|{agg}|{var}"] = m
            # paired differences of top-1 (group bootstrap)
            for var in ("p_sim", "p_plain", "blend"):
                ref = top1[("w30", "o0", var)]
                out[f"{name}|{slot}|diff|{var}|w30 mean3 - w30 o0"] = boot_diff(top1[("w30", "mean3", var)], ref, groups)
                for lst in lists[1:]:
                    out[f"{name}|{slot}|diff|{var}|{lst} mean3 - w30 mean3"] = boot_diff(
                        top1[(lst, "mean3", var)], top1[("w30", "mean3", var)], groups)
            print(name, slot, "done", flush=True)
    return out


def main(argv=None):
    import argparse
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--slots", nargs="+", default=["biome", "feature", "material"])
    a.add_argument("--rules", action="store_true", help="the reviewer-score 1-3 term rule vs 1 term vs top-1 instead "
                   "(default output results/conformal_rules_<slots>.json)")
    a.add_argument("--finals", action="store_true", help="score the step-2 finals runs (results/<set>_finals.jsonl; "
                   "default output results/finals_score_<sets>_<slots>.json)")
    a.add_argument("--sets", nargs="+", default=["gated", "random", "unseen"], help="--finals: the sets")
    a.add_argument("--no_rules", action="store_true", help="--finals: skip the (slow) reviewer-rule columns")
    a.add_argument("--output")
    args = a.parse_args(argv)
    if args.finals:
        args.output = args.output or O + "/finals_score_%s_%s.json" % ("_".join(args.sets), "_".join(args.slots))
        res = score_finals(args.sets, args.slots, rules=not args.no_rules)
    else:
        if args.output is None:
            args.output = O + ("/conformal_rules_%s.json" % "_".join(args.slots) if args.rules else "/conformal_sets.json")
        res = compare_rules(args.slots) if args.rules else analyse(args.slots)
    json.dump(res, open(args.output, "w"), default=float, indent=0)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
