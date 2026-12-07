#!/usr/bin/env python3
"""
Jev walk v2 (claude/jev-walk-v2-design.md): the top-down walk of jev_open_topdown.py with eleven switchable changes,
so that each one's effect can be measured alone (added to today's walk) and in context (removed from the full walk).

Trees as in the stored walks: biome = the ENVO biome branch (td_auto_root); feature / material = the curated top layer
with is_a links (td_curated_root; + part_of with `part_of`). Start at the root. The final Choice ("pick") is scored on
every arm.

Components (base value -> new value):
  Sample side
    full_text    the metadata cut at 1,200 characters -> the whole cleaned record (pilot field text_full)
    paper        none -> a summary of the study's paper in the state (jev_papers.py; studies without a paper: none)
  Ontology side
    full_terms   definitions cut at 220 characters, <= 3 synonyms -> whole definitions and every synonym
                 (--ontology_terms)
    parents      option = synonyms + definition + narrower terms -> + its broader terms in the ontology, most general
                 first (one is_a chain) and its other direct parents (DAG)
  Structure and traversal
    part_of      feature / material walk is_a links -> is_a + part_of links (the second kind of DAG edge; options also
                 say what a term is part of). Biome always walks is_a.
    average      path score = product of Choice probabilities -> running average of relative step scores:
                 rel(child) = a * rel(parent) + (1 - a) * mean of its step scores, step = p / max p of the question
                 (a = --alpha, 0.5): a wide question or a long chain of abstract classes no longer drags a path down
    merge        one entry per path (a term reached through two parents competes with itself) -> one entry per term:
                 asked once, path parts combined (product: sum over parents; average: best parent, pooled steps)
    bestfirst    level-by-level beam of 3, a pruned path never comes back -> one shared frontier over all levels:
                 each round expands the --expand (3) best unexpanded entries wherever they are, until --budget_mult
                 (3) x the slot's base budget (biome 6, feature / material 10 questions: today's mean) is spent;
                 backtracking is implicit. Rounds never depend on the budget, so the state after 1x / 2x of the budget
                 is a prefix of the 3x run: each --checkpoints budget is scored from the same run (record field
                 `checkpoints`, each with its own final Choice).
    calibration  options = the node's children (+ 'X itself') -> + the --calib (3) best-scored terms of earlier
                 questions that are not under or above the node (other branches, other levels; LATTICE's calibration
                 nodes). Jev's probability for them updates their score (average) and lets them re-enter the beam /
                 frontier; their mass penalises the node's children.
    lookahead    'narrower terms include' (labels other studies use, then children) -> + the 3 narrower terms closest
                 to the sample by embedding retrieval (ToT-ICD's look-ahead; pilot field `retrieved`)
    shortcuts    only the node's children can be chosen -> + the --shortcuts (3) terms deeper under the node (not its
                 children) closest to the sample by retrieval, as options Jev can pick directly: the walk jumps past
                 the abstract levels between (level skipping)
  Picking (every arm, no extra walk): the walk's own pick (best finished entry) and two final Choices over the walk's
  candidates (<= --max_cands, finished first, then by score), options described as in the walk's arm (parents, full
  terms, part_of or not): `final` with the 5 similar labelled samples in the state (Metalog's conventions, labels other
  studies use) and `final_plain` without them (discovery: similar samples pull unseen-label samples to familiar
  labels). `score` adds a back-off on the final Choice's distribution, read as an accuracy-coverage curve: the walk's
  average score is a search heuristic and the final Choice's probabilities depend on the candidates offered, so
  neither is a calibrated posterior.
  part_of edges stay typed: options say "part of", and broader-term credit and back-off use is_a ancestors only.

Arms (--arm): base (all off; replays the stored walks from the cache), full (all on), +X (base with X on), -X (full
with X off), for X in COMPONENTS.

Steps:
  build  (no API) the stored walk pilot (jev_open_topdown.py build) + text_full (from --sample_info, uncut) + the
         biome samples' retrieval ranking over the biome branch + the similar samples of retrieve-then-choose.
  run    (API; on your Mac) one arm -> one JSONL line per sample. --fake --dry_run: tokens and cost; --replay_only:
         fail instead of calling Jev on a cache miss (checks that `base` reproduces the stored walk).
  score  (no API) every arm (bestfirst arms also at each checkpoint budget, e.g. full@1x): walk pick, final pick
         with and without similar samples, IC credit, macro by label, selection accuracy when gold is among the
         candidates, accuracy-coverage curve of the back-off, gold among candidates / scored; add-one effects vs base
         and leave-one-out effects vs full at equal budgets, paired study-bootstrap intervals, per set and pooled (a
         sample in both sets counted once); subsets: unseen / seen labels (per label for unseen), samples with a
         paper, gold at or under a term with several parents (DAG), gold 4+ questions deep. Only the PRIMARY
         comparisons (full at its largest budget - base: final exact on all samples, final plain exact on unseen
         labels; per slot) are Holm-adjusted: everything else is exploratory, to be confirmed on the lockbox.
  lockbox (no API) freeze the confirmation set: Metalog studies whose project group has no study in any pilot.
  build_unseen, build_lockbox (no API; embeddings) the unseen-label set and the confirmation set.

Development view (every development run, build and score): the lockbox studies are out of everything sample-derived
(similar-sample pools, Metalog's label usage behind Jev's vocabulary lists and the held-out rule), and a sample's whole
project group (sister studies sharing a BioProject) is left out, not only its study. Only `run --confirm` touches the
lockbox set (base and the frozen configuration). Every output records the content hashes of its inputs and of the code
that writes the questions; `run` skips an arm only when all of them match.

cd scripts/ontology_mapping; X=~/MicrobeAtlasProject/ontology_mapping/experiments; F=$X/jev/followups; O=$F/results
python3 experiments/jev_walk_v2.py build --pilot $F/gated_topdown_open.jsonl --similar_pilot $F/gated_open_similar.jsonl \
    --inputs $F/inputs_gated_topdown_open.json --biome_rank $F/gated_biome_rank.json --output $F/gated_walk_v2.jsonl
python3 experiments/jev_walk_v2.py run --arm full --pilot $F/gated_walk_v2.jsonl --inputs $F/inputs_gated_topdown_open.json \
    --papers $F/paper_summaries.jsonl --cache $X/jev/jev_cache.jsonl --output $O/gated_v2_full.jsonl
(all commands: experiments/run_jev_followups.sh walk_v2)
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import deque
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import SLOTS, path  # noqa: E402
import jev_final_choice as C  # noqa: E402
import jev_open_topdown as T  # noqa: E402
import jev_pilot as jp  # noqa: E402
import jev_questions as W  # noqa: E402
import jev_induced_dag as ID  # noqa: E402
import jev_agentic as A  # noqa: E402
from rerank_prompt import count_tokens  # noqa: E402

TREES = {"biome": "auto", "feature": "curated", "material": "curated"}
BUDGET = {"biome": 6, "feature": 10, "material": 10}  # today's mean questions per sample (x --budget_mult)
BASE = dict(full_text=False, paper=False, full_terms=False, parents=False, part_of=False, average=False, merge=False,
            bestfirst=False, calibration=False, lookahead=False, shortcuts=False)
COMPONENTS = tuple(BASE)
N_CLOSEST = 3
DESCRIBED = ("parents", "lookahead", "part_of")  # components that change how an option is described


def tree_name(F, slot):
    return "semantic" if F.semantic else TREES[slot]


def arm_config(name):
    """'base', 'full', '+X' or '-X' -> {component: on}."""
    if name == "base":
        return dict(BASE)
    if name == "full":
        return {k: True for k in BASE}
    if name[:1] in "+-" and name[1:] in BASE:
        cfg = {k: name[0] == "-" for k in BASE}
        cfg[name[1:]] = name[0] == "+"
        return cfg
    raise SystemExit(f"unknown arm {name!r}: base, full, +X or -X with X in {', '.join(COMPONENTS)}")


def all_arms():
    return ["base", "full"] + [f"+{c}" for c in COMPONENTS] + [f"-{c}" for c in COMPONENTS]


# ----------------------------------------------------------------------------- what Jev sees
def walk_state(o, cfg, similar=False):
    text = o.get("text_full") if cfg["full_text"] and o.get("text_full") else o["text"]
    return W.state(text, o.get("similar") if similar else None, o["slot"],
                   paper=o.get("paper") if cfg["paper"] else None, guidance=bool(o.get("slot_guidance")))


def parents_of(t, ctx):
    """-> (one is_a chain above t, most general first; the other direct parents' labels)."""
    if t not in ctx.terms or T.is_virtual(t):
        return None, None
    chain = C.lineage(t, ctx)
    direct = [p for p in ctx.terms[t].get("parents", []) if p in ctx.terms]
    on_chain = set(chain)
    others = sorted({ctx.label(p) for p in direct if ctx.label(p) not in on_chain})
    return chain or None, others or None


def part_of_of(t, ctx):
    return sorted({ctx.label(p) for p in ctx.terms.get(t, {}).get("part_of", []) if p in ctx.terms}) or None


def describe_term(t, ctx, cfg, **kw):
    """W.describe of term t with the arm's extra fields (parents; part_of)."""
    lin, other = parents_of(t, ctx) if cfg["parents"] else (None, None)
    return W.describe(ctx.terms.get(t, {}), lineage=lin, other_parents=other,
                      part_of=part_of_of(t, ctx) if cfg["part_of"] else None, **kw)


def retrieval_rank(o):
    rank = o.get("_rank")
    if rank is None:
        rank = o["_rank"] = {t: r for r, t in reversed(list(enumerate(o.get("retrieved") or [])))}
    return rank


def closest_below(F, c, tr, o, n=N_CLOSEST):
    """The n terms below c (not c) best ranked for the sample by retrieval (pilot field `retrieved`), best first."""
    rank = retrieval_rank(o)
    if not rank:
        return []
    below = [t for t in F.below(c, tr) if t != c and t in rank and t in tr["answers"]]
    return [F.ctx.label(t) for t in sorted(below, key=lambda t: rank[t])[:n]]


def node_options(F, node, tr, o, cfg):
    """jev_open_topdown.child_options (identical when parents, lookahead and part_of are off) + the arm's extra
    fields. -> [(name, child or None for 'node itself', description)]."""
    if not any(cfg[k] for k in DESCRIBED):
        return T.child_options(F, node, tr, o)
    ctx, slot = F.ctx, o["slot"]
    labels, freq = ctx.vocab(slot, o["study"])
    kids = F.children(node, tr)
    below = {c: F.below(c, tr) for c in kids}
    used = {c: sum(freq[v] for v in labels if v in below[c]) for c in kids}
    kids = sorted(kids, key=lambda c: (-used[c], ctx.label(c), c))
    out = []
    for c, name in zip(kids, jp.option_names(kids, ctx)):
        if c in tr["virtual"]:
            nar = list(tr["virtual"][c])[:2 * T.N_NARROWER]
        else:
            nar = [v for v in labels if v in below[c] and v != c][:T.N_NARROWER]
            nar += [k for k in sorted(F.children(c, tr), key=ctx.label) if k not in nar][:T.N_NARROWER - len(nar)]
        close = closest_below(F, c, tr, o) if cfg["lookahead"] else None
        out.append((name, c, describe_term(c, ctx, cfg, narrower=[ctx.label(v) for v in nar], closest=close or None)))
    if node != jp.ROOT and node in tr["answers"] and kids:
        name, desc = W.itself_option(ctx.label(node))
        out.append((name, None, desc))
    return out


def unique_name(name, t, taken):
    if name in taken:
        name = f"{name} ({t})"
    taken.add(name)
    return name


def calib_options(F, ids, node, tr, o, cfg, taken):
    """Options for terms from elsewhere (calibration): (name, ('calib', term), description)."""
    ctx = F.ctx
    where = f"elsewhere in the ontology, not under '{ctx.label(node)}'" if node != jp.ROOT else None
    return [(unique_name(ctx.label(t), t, taken), ("calib", t), describe_term(t, ctx, cfg, where=where)) for t in ids]


def shortcut_ids(F, node, tr, o, n):
    """The n answer terms below node, not node and not its children, best ranked for the sample by retrieval."""
    rank = retrieval_rank(o)
    if not rank or n <= 0:
        return []
    kids = set(F.children(node, tr))
    below = F.below(node, tr)
    cand = [t for t in below if t in rank and t != node and t not in kids and t in tr["answers"]]
    return sorted(cand, key=lambda t: rank[t])[:n]


def shortcut_options(F, ids, node, tr, o, cfg, taken):
    """Options for deeper terms (shortcuts): (name, ('short', term), description); each says which option it is under."""
    ctx = F.ctx
    kids = F.children(node, tr)
    out = []
    for t in ids:
        via = next((c for c in kids if t in F.below(c, tr)), None)
        where = f"a narrower term of '{ctx.label(via)}', deeper than the other options" if via else None
        out.append((unique_name(ctx.label(t), t, taken), ("short", t), describe_term(t, ctx, cfg, where=where)))
    return out


def question(o, node, F, opts, order, mixed):
    label = None if node == jp.ROOT else F.ctx.label(node)
    g = bool(o.get("slot_guidance"))
    instr = W.which_branch_mixed(o["slot"], label, g) if mixed else W.which_branch(o["slot"], label, g)
    instr = A.instructions(instr, (o.get("_agent_context") or {}).get(node))
    return jp.choice_question(instr, [x[0] for x in opts], [x[2] for x in opts], order)


def plan_node(F, node, tr, o, cfg, st_tok, seed, calib_ids=(), short_ids=(), budget=None):
    """The node's question(s): jev_open_topdown.chunk_questions with the arm's options; calibration and shortcut
    options are added to every chunk. budget: tokens per question (default T.Q_BUDGET; smaller after Jev refused a
    question as too long). -> (options, [(question, indices of its options)])."""
    budget = budget or T.Q_BUDGET
    if not o.get("_agent_context") and not calib_ids and not short_ids and not any(cfg[k] for k in DESCRIBED):
        return T.chunk_questions(F, node, tr, o, st_tok, seed, budget)
    opts = node_options(F, node, tr, o, cfg)
    taken = {x[0] for x in opts}
    extra = shortcut_options(F, short_ids, node, tr, o, cfg, taken) + calib_options(F, calib_ids, node, tr, o, cfg, taken)
    allo = opts + extra
    mixed = bool(calib_ids)
    q = question(o, node, F, allo, jp.orders(len(allo), 1, seed)[0], mixed)
    if len(allo) <= jp.MAX_OPTIONS and st_tok + count_tokens(json.dumps(q)) <= budget:
        return allo, [(q, list(range(len(allo))))]
    kids = [i for i, x in enumerate(opts) if x[1] is not None]
    extra_idx = list(range(len(opts), len(allo)))
    rng = np.random.default_rng(jp.stable_seed(*seed, "chunks"))
    kids = [kids[i] for i in rng.permutation(len(kids))]
    n = 2
    while True:
        parts = [sorted(kids[j::n]) + extra_idx for j in range(n)]
        qs = [question(o, node, F, [allo[i] for i in part], jp.orders(len(part), 1, seed + (f"chunk{j}",))[0], mixed)
              for j, part in enumerate(parts)]
        if all(len(part) <= jp.MAX_OPTIONS and st_tok + count_tokens(json.dumps(q)) <= budget
               for part, q in zip(parts, qs)) or n >= len(kids) // 2:
            return allo, list(zip(qs, parts))
        n += 1


class TooLong(Exception):
    """Jev refused one question as longer than its context (max_tokens_exceeded): our o200k count is an estimate."""

    def __init__(self, key):
        super().__init__(key)
        self.key = key


def too_long(e):
    return "max_tokens_exceeded" in str(e)


# ----------------------------------------------------------------------------- the search state
class Entry:
    """One search entry: a path (merge off) or a term (merge on); done = the walk ends there ('X itself' or a leaf).
    parts: {parent entry key: product contribution, or parent rel for average}; steps: step scores (average);
    passed: nodes passed without a question after the asked step (they carry no evidence: the score is unchanged)."""
    __slots__ = ("key", "node", "route", "done", "parts", "steps", "passed", "expanded", "order")

    def __init__(self, key, node, route, done, order, passed=0):
        self.key, self.node, self.route, self.done, self.order, self.passed = key, node, route, done, order, passed
        self.parts, self.steps, self.expanded = {}, [], False


class Search:
    """Entries and their scores.
    product: rel = sum over parents of rel(parent) * p (a single parent unless merge; == jev_open_topdown.ask);
    average: rel = a * max rel(parent) + (1 - a) * mean(step scores); a search heuristic, not a probability.
    When an expanded entry's score changes later (merge: a second parent; calibration: a new observation), the change
    is pushed down to everything already expanded below it (refresh)."""

    def __init__(self, cfg, alpha):
        self.cfg, self.alpha = cfg, alpha
        self.entries = {}
        self.kids = {}      # entry key -> {child entry key: (child entry, step)}
        self.answers = {}   # merge: node -> (options, probabilities), asked once
        self.n = 0

    def rel(self, e):
        if not e.parts:
            return 1.0
        if not self.cfg["average"]:
            return float(sum(e.parts.values()))
        return self.alpha * max(e.parts.values()) + (1 - self.alpha) * float(np.mean(e.steps or [1.0]))

    def key(self, route, done):
        return (route[-1], done) if self.cfg["merge"] else (route, done)

    def entry(self, route, done, passed=0):
        k = self.key(route, done)
        e = self.entries.get(k)
        if e is None:
            e = self.entries[k] = Entry(k, route[-1], route, done, self.n, passed)
            self.n += 1
        return e

    def add(self, parent, route, done, step, passed=()):
        """The child of entry `parent` along `route` (step = raw p for product, p / max p for average)."""
        e = self.entry(route, done, len(passed))
        before = self.rel(e) if e.parts else None
        if self.cfg["average"] and parent.key not in e.parts:  # a re-expanded parent does not repeat its observation
            e.steps.append(step)
        self.kids.setdefault(parent.key, {})[e.key] = (e, step)
        self._set_part(e, parent)
        if e.expanded and self.rel(e) != before:
            self.refresh(e)
        return e

    def _set_part(self, e, parent):
        e.parts[parent.key] = self.rel(parent) if self.cfg["average"] else self.rel(parent) * e_step(self, parent, e)

    def refresh(self, e, seen=None):
        """Push e's current score down to the entries already expanded below it."""
        seen = seen if seen is not None else set()
        if e.key in seen:
            return
        seen.add(e.key)
        for c, _ in self.kids.get(e.key, {}).values():
            before = self.rel(c)
            self._set_part(c, e)
            if self.rel(c) != before:
                self.refresh(c, seen)

    def seen(self):
        """{node: best score} over every entry; nodes passed without a question share their entry's score."""
        out = {}
        for e in self.entries.values():
            r = self.rel(e)
            for t in e.route[len(e.route) - 1 - e.passed:]:
                out[t] = max(out.get(t, -1.0), r)
        return out

    def observe(self, node, step):
        """A calibration observation of `node`: every entry of it (average: one more step score; product: no change).
        -> the entries (they may re-enter the beam)."""
        hit = [e for e in self.entries.values() if e.node == node]
        if self.cfg["average"]:
            for e in hit:
                e.steps.append(step)
                if e.expanded:
                    self.refresh(e)
        return hit

    def best_others(self, node, F, tr, k, exclude):
        """The k best entries' terms (unexpanded or finished) not at / under / above `node`: calibration options."""
        if k <= 0 or node == jp.ROOT:
            return []
        under = F.below(node, tr)
        best = {}
        for e in self.entries.values():
            t = e.node
            if (e.expanded and not e.done) or t in exclude or t in under or t == jp.ROOT or T.is_virtual(t) \
                    or t not in tr["nodes"] or node in F.below(t, tr):
                continue
            best[t] = max(best.get(t, -1.0), self.rel(e))
        return [t for t, _ in sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def e_step(S, parent, e):
    """The step score recorded for the edge parent -> e (product mode)."""
    return S.kids[parent.key][e.key][1]


def step_scores(probs, average):
    probs = np.asarray(probs, float)
    if not average:
        return probs
    m = probs.max() if len(probs) else 1.0
    return probs / m if m > 0 else probs


def checkpoints(args, slot, cfg):
    """[(name, question budget)] of a bestfirst arm (e.g. [('1x', 10), ('2x', 20), ('3x', 30)]); [] for a beam."""
    if not cfg["bestfirst"]:
        return []
    b = args.budget.get(slot, 10)
    ks = sorted({k for k in args.checkpoints if k <= args.budget_mult} | {args.budget_mult})
    return [(f"{k:g}x", b * k) for k in ks]


# ----------------------------------------------------------------------------- one sample
async def ask(client, o, F, args, cfg):
    tr = F.tree(tree_name(F, o["slot"]), o["slot"], o["study"])
    gold, ctx = o["gold"], F.ctx
    full_answers = tr["answers"]
    induced = None
    if getattr(args, "induced", None) and o["slot"] in args.induced:
        tr, induced = ID.induce(F, tr, o.get("retrieved"), args.induced[o["slot"]], args.induced_answers)
        induced["gold_retrieved"] = gold in induced.pop("seeds")
        induced["gold_in_closure"] = gold in tr["nodes"] and gold in full_answers
    state = walk_state(o, cfg)
    agent = A.Memory(args.agentic_state) if getattr(args, "agentic_state", None) else None
    st_tok = count_tokens(json.dumps(state))
    S = Search(cfg, args.alpha)
    start_route, start_done = T.advance(F, (jp.ROOT,), tr)
    beam = [S.entry(start_route, start_done)]
    trace, n_q, n_req, tokens, model = [], 0, 0, 0, args.model
    cps = checkpoints(args, o["slot"], cfg)
    max_budget = cps[-1][1] if cps else None
    K = args.calib if cfg["calibration"] else 0
    NS = args.shortcuts if cfg["shortcuts"] else 0
    n_cal = n_short = 0
    snaps = {}

    async def send_group(g):
        """One request; when Jev finds it too long (its token count runs above our o200k estimate), the questions are
        split into two requests, down to one question per request (TooLong: the question itself must shrink). Requests
        that fit are unchanged, so every earlier answer still replays from the cache."""
        try:
            return [await client.system_one(state, g)]
        except Exception as e:
            if not too_long(e):
                raise
            keys = list(g)
            if len(keys) == 1:
                raise TooLong(keys[0]) from e
            h = len(keys) // 2
            return (await send_group({k: g[k] for k in keys[:h]})) + (await send_group({k: g[k] for k in keys[h:]}))

    async def send(questions):
        nonlocal tokens, model, n_q, n_req
        groups = T.split_requests(questions, st_tok)
        rs = [r for part in await asyncio.gather(*(send_group(g) for g in groups)) for r in part]
        out = {}
        for r in rs:
            out.update(r.answers)
            tokens += jp.usage_in(r)
            model = r.model
        n_q, n_req = n_q + len(questions), n_req + len(rs)
        return out

    def snapshot():
        finished = [e for e in (S.entries.values() if cfg["bestfirst"] else beam) if e.done and e.node in tr["answers"]]
        terminals = {}
        for e in finished:
            r = S.rel(e)
            terminals[e.node] = (terminals.get(e.node, 0.0) + r) if not cfg["average"] else max(terminals.get(e.node, 0.0), r)
        scored = {t: s for t, s in S.seen().items() if t in tr["answers"]}
        pick = max(terminals, key=terminals.get) if terminals else (max(scored, key=scored.get) if scored else None)
        must = sorted(terminals, key=lambda t: (-terminals[t], t))
        rest = sorted((t for t in scored if t not in terminals), key=lambda t: (-scored[t], t))
        return {"terminals": {t: round(v, 6) for t, v in terminals.items()},
                "scored_top": dict(sorted(((t, round(v, 6)) for t, v in scored.items()), key=lambda kv: -kv[1])[:50]),
                "gold_scored": gold in scored, "gold_finished": gold in terminals, "walk_pick": pick,
                "cands": (must + rest)[:args.max_cands], "questions": n_q, "rounds": len(trace), "walk_tokens": tokens}

    for level in range(jp.MAX_LEVELS):
        if cfg["bestfirst"]:
            if n_q >= max_budget:
                break
            front = sorted((e for e in S.entries.values() if not e.done and not e.expanded),
                           key=lambda e: (-S.rel(e), e.order))
            todo = front[:args.expand]  # never cut to the remaining budget: smaller budgets stay prefixes
        else:
            todo = [e for e in beam if not e.done]
        nodes = sorted({e.node for e in todo})
        if not nodes:
            break
        if agent is not None:
            if agent.global_state:
                state["navigation_memory"] = agent.state(todo, S, F)
            contexts = {n: agent.context(n, todo, F) for n in nodes}
            o["_agent_context"] = {n: context for n, context in contexts.items() if context}
            st_tok = count_tokens(json.dumps(state))
        finals, probs = {}, {}
        ask_nodes = [n for n in nodes if not (cfg["merge"] and n in S.answers)]
        excl = {e.node for e in todo}
        cal_short = {}
        for n in ask_nodes:
            cal_short[n] = (S.best_others(n, F, tr, K, excl), shortcut_ids(F, n, tr, o, NS))
            n_cal, n_short = n_cal + len(cal_short[n][0]), n_short + len(cal_short[n][1])
        shrink = {}  # node -> factor on the question budget, after Jev refused one of its questions as too long
        while True:
            plans, qs = {}, {}
            for i, n in enumerate(nodes):
                if n not in ask_nodes:
                    continue
                seed = (args.seed, o["slot"], o["sample_id"], n)
                cal, short = cal_short[n]
                plans[n] = plan_node(F, n, tr, o, cfg, st_tok, seed, cal, short,
                                     budget=int(T.Q_BUDGET * shrink[n]) if n in shrink else None)
                chunks = plans[n][1]
                if len(chunks) == 1:
                    qs[f"n{i}"] = (chunks[0][0], count_tokens(json.dumps(chunks[0][0])))
                else:
                    for j, (q, _) in enumerate(chunks):
                        qs[f"n{i}c{j}"] = (q, count_tokens(json.dumps(q)))
            if agent is not None and agent.asks_fit:
                for i, n in enumerate(nodes):
                    if n == jp.ROOT or n not in ask_nodes:
                        continue
                    q = A.fit_question(W.SLOT[o["slot"]], F.ctx.label(n), agent.routes(n, todo, F))
                    qs[f"v{i}"] = (q, count_tokens(json.dumps(q)))
            try:
                answers = await send(qs) if qs else {}
                break
            except TooLong as e:
                if e.key.startswith("v"):
                    raise
                n = nodes[int(re.match(r"n(\d+)", e.key)[1])]
                shrink[n] = shrink.get(n, 1.0) * 0.75
                if shrink[n] < 0.2:
                    raise
        final_qs = {}
        for i, n in enumerate(nodes):
            if n not in plans:
                continue
            o_n, chunks = plans[n]
            if len(chunks) > 1:
                names = [x[0] for x in o_n]
                keepset = [k for k, x in enumerate(o_n) if x[1] is None or isinstance(x[1], tuple)]
                fin = list(keepset)
                for j, (_, idx) in enumerate(chunks):
                    kid_idx = [k for k in idx if k not in keepset]
                    p = jp.mean_probs(answers, [f"n{i}c{j}"], [names[k] for k in kid_idx])
                    fin += [kid_idx[k] for k in np.argsort(-p, kind="stable")[:args.finalists]]
                fin = sorted(set(fin))
                finals[n] = fin
                mixed = any(isinstance(o_n[k][1], tuple) and o_n[k][1][0] == "calib" for k in fin)
                q = question(o, n, F, [o_n[k] for k in fin],
                             jp.orders(len(fin), 1, (args.seed, o["slot"], o["sample_id"], n, "final"))[0], mixed)
                final_qs[f"n{i}f"] = (q, count_tokens(json.dumps(q)))
        while final_qs:
            try:
                answers.update(await send(final_qs))
                break
            except TooLong as e:  # the finalists' question does not fit: that node keeps its chunks' answers
                final_qs.pop(e.key)
                del finals[nodes[int(re.match(r"n(\d+)", e.key)[1])]]
        for i, n in enumerate(nodes):
            if n not in plans:
                plans[n], probs[n] = S.answers[n]
                continue
            names = [x[0] for x in plans[n][0]]
            if n not in finals and len(plans[n][1]) > 1:  # chunked, without a finalists' answer: chunk answers
                full = np.zeros(len(names))
                for j, (_, idx) in enumerate(plans[n][1]):
                    full[idx] += jp.mean_probs(answers, [f"n{i}c{j}"], [names[k] for k in idx])
                probs[n] = full / max(full.sum(), 1e-9)
            elif n in finals:
                full = np.zeros(len(names))
                full[finals[n]] = jp.mean_probs(answers, [f"n{i}f"], [names[k] for k in finals[n]])
                probs[n] = full
            else:
                probs[n] = jp.mean_probs(answers, [f"n{i}"], names)
            if cfg["merge"]:
                S.answers[n] = (plans[n], probs[n])
        fits = {n: (float(answers[f"v{i}"].noul) if f"v{i}" in answers else 1.0) for i, n in enumerate(nodes)}
        active = A.active_nodes(nodes, fits) if agent is not None and agent.hard_verify else set(nodes)
        if agent is not None:
            for n in ask_nodes:
                agent.record(n, todo, F, plans[n][0], probs[n],
                             fit=fits[n] if agent.asks_fit and n != jp.ROOT else None,
                             rejected=n not in active)
        trace.append({n: dict(sorted(((x[0], round(float(p), 4)) for x, p in zip(plans[n][0], probs[n])),
                                     key=lambda kv: -kv[1])[:5]) for n in nodes if n in ask_nodes})
        # expand every asked entry (in entry order, as jev_open_topdown.ask)
        new = [e for e in beam if e.done] if not cfg["bestfirst"] else []
        reentry = []
        for e in todo:
            e.expanded = True
            if e.node not in active:
                continue
            opts = plans[e.node][0]
            st = step_scores(probs[e.node], cfg["average"])
            for (name, child, _), pc, sc in zip(opts, probs[e.node], st):
                if isinstance(child, tuple) and child[0] == "calib":  # a term from elsewhere: an observation of it
                    reentry += [h for h in S.observe(child[1], float(sc)) if h.done or not h.expanded]
                    continue
                step = float(sc) if cfg["average"] else float(pc)
                if child is None:
                    c = S.add(e, e.route, True, step)
                else:
                    t = child[1] if isinstance(child, tuple) else child  # a shortcut jumps to a deeper term
                    route, done = T.advance(F, e.route + (t,), tr)
                    c = S.add(e, route, done, step, passed=route[len(e.route) + 1:])
                if c not in new:
                    new.append(c)
        if not cfg["bestfirst"]:
            for h in reentry:
                if h not in new:
                    new.append(h)
            beam = sorted(new, key=lambda b: -S.rel(b))[:args.beam]
        for name, b in cps:
            if name not in snaps and n_q >= b:
                snaps[name] = snapshot()
    for name, _ in cps:
        if name not in snaps:  # the frontier ran out first
            snaps[name] = snapshot()
    top = snaps[cps[-1][0]] if cps else snapshot()
    rec = {"slot": o["slot"], "sample_id": o["sample_id"], "study": o["study"], "arm": args.arm, "config": cfg,
           "model": model, "tree": tr["name"], "gold_in_tree": gold in tr["answers"], **top, "trace": trace,
           "calib_shown": n_cal, "shortcuts_shown": n_short, "requests": n_req, "usage": {"in": tokens, "out": 0},
           "has_paper": bool(o.get("paper")), "text_chars": [len(o["text"]), len(o.get("text_full") or o["text"])]}
    if induced is not None:
        rec["induced"] = induced
    if agent is not None:
        rec["agentic"] = agent.diagnostics()
    if len(cps) > 1:
        rec["checkpoints"] = {name: snaps[name] for name, _ in cps}
    # ------------------------------------------------------------------ the final Choice (picking)
    done = {}

    async def final_choice(cands, similar):
        if not args.final or not cands:
            return None
        if len(cands) == 1:
            return {"probs": [1.0], "usage_in": 0}
        if (tuple(cands), similar) in done:
            return dict(done[(tuple(cands), similar)], usage_in=0)
        fstate = walk_state(o, cfg, similar=similar)
        if agent is not None and agent.final_global:
            fstate["navigation_memory"] = agent.final_state(cands, S, F)
        names = jp.option_names(cands, ctx)
        descs = [describe_term(t, ctx, cfg) for t in cands]
        if agent is not None and agent.final_evidence:
            descs = [agent.describe_candidate(d, t, S, F) for d, t in zip(descs, cands)]
        order = jp.orders(len(cands), 1, (args.seed, o["slot"], o["sample_id"], "v2final"))[0]
        instr = W.which_term(o["slot"], bool(o.get("slot_guidance")))
        if agent is not None and (agent.final_global or agent.final_evidence):
            instr = A.final_instructions(instr, candidate_specific=agent.final_evidence)
        q = jp.choice_question(instr, names, descs, order)
        r = await client.system_one(fstate, {"final": q})
        p = jp.mean_probs(r.answers, ["final"], names)
        out = done[(tuple(cands), similar)] = {"probs": [round(float(x), 4) for x in p], "usage_in": jp.usage_in(r)}
        rec["usage"]["in"] += out["usage_in"]
        rec["requests"] += 1
        return out
    # two picking modes: "final" with the similar labelled samples (Metalog's conventions; helps labels other studies
    # use) and "final_plain" without them (discovery; the similar samples pull unseen-label samples to familiar labels)
    for key, similar in (("final", True), ("final_plain", False)):
        if key == "final_plain" and not args.final_plain:
            continue
        rec[key] = await final_choice(rec["cands"], similar)
        for name, snap in (rec.get("checkpoints") or {}).items():
            snap[key] = await final_choice(snap["cands"], similar)
    return rec


# ----------------------------------------------------------------------------- run
def load_papers(p):
    out = {}
    if p and os.path.exists(path(p)):
        for r in jp.read_jsonl(p):
            if r.get("summary"):
                out[r["study"]] = r["summary"]
    return out


def use_full_terms(ctx, table):
    """Replace the inputs' cut term text (definition <= 220 characters, <= 3 synonyms) by the whole term table's.
    table: {term id: (synonyms, definition)}. -> number of terms changed."""
    n = 0
    for t, v in ctx.terms.items():
        if t in table:
            syn, d = table[t]
            if syn != v.get("synonyms") or d != v.get("definition"):
                n += 1
            v["synonyms"], v["definition"] = syn, d
    return n


def load_full_terms(p):
    from common import read_tsv
    df = read_tsv(p)
    return {t: ([s for s in syn.split("||") if s], d) for t, syn, d in zip(df["term_id"], df["synonyms"], df["definition"])}


def forests(inputs, args, cfg):
    """-> {slot: Forest}: biome walks is_a; feature / material is_a + part_of when the arm has part_of."""
    ctx = jp.Ctx(inputs, SimpleNamespace(min_studies=1))
    roots = inputs.get("open_roots") or T.open_roots(inputs["terms"])
    curated = T.load_curated(args.curated)
    isa = T.Forest(ctx, roots, links="isa", curated=curated, semantic=inputs.get("semantic_graph"))
    if not cfg["part_of"]:
        return {s: isa for s in SLOTS}
    if not any(v.get("part_of") for v in inputs["terms"].values()):
        raise SystemExit(f"part_of needs part_of links in {args.inputs}: run `jev_open_topdown.py add_links` first")
    both = T.Forest(ctx, roots, links="both", curated=curated, semantic=inputs.get("semantic_graph"))
    return {s: (isa if s == "biome" else both) for s in SLOTS}


def load_holdout(p):
    """The held-out labels file of build_unseen: {"max_studies": N, "labels": {slot: [term, ...]}}."""
    return json.load(open(path(p))) if p else None


def apply_holdout(inputs, holdout):
    """Remove the held-out labels from the slots' Metalog usage: Jev's vocabulary lists ('narrower terms include')
    then treat them like any term no study used. They stay ontology terms: in the trees, as options, in look-ahead
    and shortcuts (retrieval over every term) and as final candidates. -> a copy of inputs."""
    if not holdout:
        return inputs
    slots = {slot: {t: v for t, v in use.items() if t not in set(holdout["labels"].get(slot, []))}
             for slot, use in inputs["slots"].items()}
    return dict(inputs, slots=slots)


CODE = ("jev_walk_v2.py", "jev_induced_dag.py", "jev_agentic.py", "jev_questions.py", "jev_open_topdown.py",
        "jev_pilot.py", "jev_final_choice.py")
_MD5 = {}


def md5_of(p):
    from common import file_md5
    if not p or not os.path.exists(path(p)):
        return None
    if p not in _MD5:
        _MD5[p] = file_md5(p)
    return _MD5[p]


def settings(args):
    """Everything besides the arm that changes what a run asks, with the content hashes of every input file and of the
    code that writes the questions (a complete output with the same settings is not rerun; any change reruns it, and
    the request cache replays whatever did not change)."""
    out = {k: getattr(args, k, None) for k in ("budget_mult", "checkpoints", "budget_override", "expand", "alpha",
                                               "calib", "shortcuts", "beam", "finalists", "max_cands", "final",
                                               "final_plain", "model", "seed", "induced_k", "induced_answers",
                                               "agentic_state")}
    if getattr(args, "slot_guidance", False):  # only when on: earlier outputs keep their fingerprints
        out["slot_guidance"] = True
    out["md5"] = {k: md5_of(getattr(args, k, None)) for k in ("pilot", "inputs", "holdout", "papers", "curated",
                                                              "ontology_terms", "lockbox", "project_groups")}
    out["md5"]["code"] = {f: md5_of(os.path.join(HERE, f)) for f in CODE}
    return out


def already_done(args, cfg, pilot):
    """True when --output already holds this arm, with the same settings, for every sample of the pilot."""
    if args.force or args.dry_run or not os.path.exists(path(args.output)):
        return False
    try:
        recs = jp.read_jsonl(args.output)
    except ValueError:
        return False
    want = settings(args)
    have = {(r["slot"], r["sample_id"]) for r in recs if r.get("arm") == args.arm and r.get("config") == cfg
            and r.get("settings") == want}
    return all((o["slot"], o["sample_id"]) in have for o in pilot)


def run(args):
    cfg = arm_config(args.arm)
    args.budget = {**BUDGET, **{k: int(v) for k, v in (x.split("=") for x in (args.budget_override or []))}}
    args.induced = ID.parse_k(args.induced_k)
    pilot = [o for o in jp.read_jsonl(args.pilot) if o["slot"] in args.slots]
    if getattr(args, "slot_guidance", False):  # the slot's labelling convention in every question (jev_questions)
        pilot = [dict(o, slot_guidance=True) for o in pilot]
    papers = load_papers(args.papers)
    if cfg["paper"]:
        if not papers:
            raise SystemExit(f"arm {args.arm} needs paper summaries: --papers ({args.papers}) is missing or empty")
        pilot = [dict(o, paper=papers.get(o["study"])) for o in pilot]
    if cfg["full_text"] and not all(o.get("text_full") for o in pilot):
        raise SystemExit("arm needs text_full in the pilot: run `build` first")
    if args.final and not all(o.get("similar") for o in pilot):
        raise SystemExit("the final Choice needs the similar samples in the pilot: run `build` with --similar_pilot")
    if args.limit:
        pilot = [o for s in args.slots for o in [x for x in pilot if x["slot"] == s][:args.limit]]
    if already_done(args, cfg, pilot):
        print(f"walk v2 {args.arm}: {args.output} is complete with the same settings: not rerun (--force to rerun; "
              f"a rerun replays from the cache anyway)")
        return jp.read_jsonl(args.output), []
    lock, group = load_lockbox(args.lockbox), load_groups(args.project_groups)
    in_lock = [o["study"] in lock for o in pilot]
    if any(in_lock) and not args.confirm:
        raise SystemExit("this set holds lockbox samples: only confirmation runs (--confirm) may use them")
    if args.confirm and not all(in_lock):
        raise SystemExit("--confirm runs only on the lockbox set (jev_walk_v2.py build_lockbox)")
    # Jev's vocabulary lists come from the development view (no lockbox study; own project group left out)
    pilot = [dict(o, study=group.get(o["study"], o["study"]), study_code=o["study"]) for o in pilot]
    inputs = apply_holdout(json.load(open(path(args.inputs))), load_holdout(args.holdout))
    Fs = forests(dev_inputs(inputs, lock, group), args, cfg)
    if cfg["full_terms"]:
        print(f"full term text for {use_full_terms(Fs['biome'].ctx, load_full_terms(args.ontology_terms)):,} terms")
    if args.replay_only:  # no Jev client at all: every answer must come from the cache
        cache = jp.CachedClient(_NoCalls(), path(args.cache or os.path.join(os.path.dirname(args.output), "jev_cache.jsonl")),
                                args.model)
        client, opener = cache, None
    else:
        client, opener, cache = jp.make_client(args)
    t0 = time.time()
    results, errors = jp.gather(pilot, lambda o: ask(client, o, Fs[o["slot"]], args, cfg), opener, args.workers)
    records = [r for r in results if r]
    for r in records:
        r["settings"] = settings(args)
    n_in = sum(r["usage"]["in"] for r in records)
    print(f"walk v2 {args.arm} ({', '.join(k for k, v in cfg.items() if v) or 'all off'}): {len(records)} / "
          f"{len(pilot)} samples in {time.time() - t0:.0f}s, {sum(r['questions'] for r in records):,} walk questions, "
          f"{sum(r['requests'] for r in records):,} requests, {n_in:,} input tokens = ${n_in / 1e6 * jp.PRICE_IN:.2f}")
    if args.induced:
        print("  induced DAG: " + ", ".join(f"{s} K={k}" for s, k in args.induced.items())
              + f", answers={args.induced_answers}")
    if args.agentic_state:
        print(f"  agentic state: {args.agentic_state}")
    gold = {(o["slot"], o["sample_id"]): o["gold"] for o in pilot}
    for slot in args.slots:
        rs = [r for r in records if r["slot"] == slot]
        if rs:
            g = [gold[(slot, r["sample_id"])] for r in rs]
            print(f"  {slot:8} questions {np.mean([r['questions'] for r in rs]):.1f}, rounds "
                  f"{np.mean([r['rounds'] for r in rs]):.1f}, gold scored {np.mean([r['gold_scored'] for r in rs]):.2f}, "
                  f"among candidates {np.mean([x in r['cands'] for r, x in zip(rs, g)]):.2f}, walk exact "
                  f"{np.mean([r['walk_pick'] == x for r, x in zip(rs, g)]):.3f}")
    if args.fake and args.dry_run:
        print("  o200k estimate with fake answers: the real paths (and cost) will differ")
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
    return records, errors


def run_cli(args):
    """`run` from the command line: a non-zero exit when any sample failed (the output keeps the finished samples and
    a rerun asks only the failed ones), so run_jev_followups.sh stops instead of going on to the next arm."""
    records, errors = run(args)
    if errors:
        raise SystemExit(f"walk v2 {args.arm}: {len(errors)} samples failed; rerun the same command (answered "
                         f"requests come from the cache)")


class _NoCalls:
    """--replay_only: a cache miss is an error, never a call."""
    model = "none"

    async def system_one(self, state, questions, **kw):
        raise LookupError(f"cache miss ({', '.join(questions)})")


# ----------------------------------------------------------------------------- finals (step 2: the final pick alone)
FINAL_LISTS = ("w30", "w10", "rrf10", "rrf20")


def rrf(*lists, k0=10):
    """Reciprocal-rank fusion: score(t) = sum over lists of 1 / (k0 + rank), ties in first-seen order."""
    s = {}
    for lst in lists:
        for i, t in enumerate(lst):
            s[t] = s.get(t, 0.0) + 1.0 / (k0 + i + 1)
    return sorted(s, key=lambda t: -s[t])


def final_lists(rec, o, answers, names=FINAL_LISTS):
    """{name: candidate ids}: wK = the walk's first K candidates (finished first, then by score); rrfK = the first K of
    the walk's candidates fused with the sample's retrieval ranking (pilot field `retrieved`, slot answers only)."""
    walk = list(rec["cands"])
    ret = [t for t in (o.get("retrieved") or []) if t in answers]
    out = {}
    for n in names:
        m = re.fullmatch(r"(w|rrf)(\d+)", n)
        if not m:
            raise SystemExit(f"unknown candidate list {n!r}: wK or rrfK")
        out[n] = walk[:int(m[2])] if m[1] == "w" else rrf(walk, ret)[:int(m[2])]
    return out


async def send_group_to(client, state, g):
    """One request; split in two when Jev finds it too long, down to one question (TooLong)."""
    try:
        return [await client.system_one(state, g)]
    except Exception as e:
        if not too_long(e):
            raise
        keys = list(g)
        if len(keys) == 1:
            raise TooLong(keys[0]) from e
        h = len(keys) // 2
        return (await send_group_to(client, state, {k: g[k] for k in keys[:h]})) + \
            (await send_group_to(client, state, {k: g[k] for k in keys[h:]}))


async def ask_finals(client, o, rec, F, args):
    """The final Choice over each candidate list, with and without the similar samples, in --orders option orders
    (order 0 = the walk's own final order). -> {finals: {list: {sim | plain: [probs per order]}}} (None for a list
    whose question Jev refuses as too long)."""
    cfg = arm_config(rec["arm"])
    tr = F.tree(tree_name(F, o["slot"]), o["slot"], o["study"])
    lists = final_lists(rec, o, tr["answers"], args.lists)
    out = {"slot": o["slot"], "sample_id": o["sample_id"], "study": o["study_code"], "arm": "finals",
           "source_arm": rec["arm"], "lists": lists, "finals": {}, "usage": {"in": 0}, "requests": 0, "too_long": []}
    seed = (args.seed, o["slot"], o["sample_id"], "v2final")
    for mode, similar in (("sim", True), ("plain", False)):
        state = walk_state(o, cfg, similar=similar)
        st_tok = count_tokens(json.dumps(state))
        qs, names = {}, {}
        for name, cands in lists.items():
            if len(cands) < 2:
                continue
            names[name] = jp.option_names(cands, F.ctx)
            descs = [describe_term(t, F.ctx, cfg) for t in cands]
            for j, order in enumerate(jp.orders(len(cands), args.orders, seed)):
                q = jp.choice_question(W.which_term(o["slot"], False), names[name], descs, order)
                qs[f"{name}_o{j}"] = (q, count_tokens(json.dumps(q)))
        answers = {}
        while qs:
            try:
                for g in T.split_requests(qs, st_tok):
                    for r in await send_group_to(client, state, g):
                        answers.update(r.answers)
                        out["usage"]["in"] += jp.usage_in(r)
                        out["requests"] += 1
                break
            except TooLong as e:  # that list's questions are dropped; the others are asked again (cache)
                bad = e.key.rsplit("_o", 1)[0]
                out["too_long"].append(f"{mode}:{bad}")
                qs = {k: v for k, v in qs.items() if not k.startswith(bad + "_o")}
                names.pop(bad, None)
        for name, cands in lists.items():
            if not cands:
                p = None
            elif len(cands) == 1:
                p = [[1.0]] * args.orders
            elif name not in names:
                p = None
            else:
                p = [[round(float(x), 4) for x in jp.mean_probs(answers, [f"{name}_o{j}"], names[name])]
                     for j in range(args.orders)]
            out["finals"].setdefault(name, {})[mode] = p
    return out


def finals(args):
    """(API) step 2: new final Choices over the candidates of a stored walk run (--responses; no walk question is
    asked again). Candidate lists --lists (w30 = the walk's own), --orders option orders each, with and without the
    similar samples; one JSONL line per sample. Scored by jev_conformal.py --finals."""
    want = {"lists": list(args.lists), "orders": args.orders, "model": args.model, "seed": args.seed,
            "source": md5_of(args.responses), "pilot": md5_of(args.pilot), "inputs": md5_of(args.inputs),
            "code": {f: md5_of(os.path.join(HERE, f)) for f in CODE}}
    recs = {(r["slot"], r["sample_id"]): r for r in jp.read_jsonl(args.responses) if r["slot"] in args.slots}
    pilot = [o for o in jp.read_jsonl(args.pilot) if (o["slot"], o["sample_id"]) in recs]
    if args.limit:
        pilot = [o for s in args.slots for o in [x for x in pilot if x["slot"] == s][:args.limit]]
    if not pilot:
        raise SystemExit(f"no sample of {args.pilot} in {args.responses}")
    if not all(o.get("similar") for o in pilot):
        raise SystemExit("the final Choice needs the similar samples in the pilot: run `build` with --similar_pilot")
    lock, group = load_lockbox(args.lockbox), load_groups(args.project_groups)
    if any(o["study"] in lock for o in pilot):
        raise SystemExit("this set holds lockbox samples: finals is a development step")
    if not (args.force or args.dry_run) and os.path.exists(path(args.output)):
        have = {(r["slot"], r["sample_id"]) for r in jp.read_jsonl(args.output) if r.get("settings") == want}
        if all((o["slot"], o["sample_id"]) in have for o in pilot):
            print(f"finals: {args.output} is complete with the same settings: not rerun (--force to rerun)")
            return
    pilot = [dict(o, study=group.get(o["study"], o["study"]), study_code=o["study"]) for o in pilot]
    inputs = apply_holdout(json.load(open(path(args.inputs))), load_holdout(args.holdout))
    cfgs = {arm_config(r["arm"])["part_of"] for r in recs.values()}
    Fs = forests(dev_inputs(inputs, lock, group), args, {"part_of": any(cfgs)})
    if args.replay_only:
        cache = jp.CachedClient(_NoCalls(), path(args.cache or os.path.join(os.path.dirname(args.output),
                                                                              "jev_cache.jsonl")), args.model)
        client, opener = cache, None
    else:
        client, opener, cache = jp.make_client(args)
    t0 = time.time()
    results, errors = jp.gather(pilot, lambda o: ask_finals(client, o, recs[(o["slot"], o["sample_id"])],
                                                            Fs[o["slot"]], args), opener, args.workers)
    out = [r for r in results if r]
    for r in out:
        r["settings"] = want
    n_in = sum(r["usage"]["in"] for r in out)
    print(f"finals ({', '.join(args.lists)} x {args.orders} orders x sim / plain) over {args.responses}: {len(out)} / "
          f"{len(pilot)} samples in {time.time() - t0:.0f}s, {sum(r['requests'] for r in out):,} requests, "
          f"{n_in:,} input tokens = ${n_in / 1e6 * jp.PRICE_IN:.2f}")
    if any(r["too_long"] for r in out):
        print(f"  {sum(bool(r['too_long']) for r in out)} samples with a list too long for Jev (left out of that list)")
    if args.fake and args.dry_run:
        print("  o200k estimate with fake answers")
    if cache:
        print(f"  cache {cache.path}: {cache.hits} replayed, {cache.misses} new requests "
              f"({cache.new_tokens:,} tokens = ${cache.new_tokens / 1e6 * jp.PRICE_IN:.2f} spent now)")
    if not args.dry_run:
        with open(path(args.output), "w") as handle:
            for r in out:
                handle.write(json.dumps(r) + "\n")
        print(f"  wrote {args.output}")
    if errors:
        raise SystemExit(f"finals: {len(errors)} samples failed, e.g. {errors[0]}; rerun the same command (answered "
                         f"requests come from the cache)")


# ----------------------------------------------------------------------------- build
def biome_ranking(args, pilot, branch, Tr=None):
    """{sample_id: the biome branch's answers, best first} for the pilot's biome samples: the retrieval score of
    jev_open_topdown.py build (sample vector [keywords, sub-biomes] / sqrt 2 . term vector, label + synonyms), over
    the branch only (open retrieval rarely ranks abstract biome terms high). Loaded from --biome_rank when that
    file exists, else computed (needs the embeddings) and saved there."""
    if args.biome_rank and os.path.exists(path(args.biome_rank)):
        return json.load(open(path(args.biome_rank)))
    import jev_baselines as jb
    bio = [o for o in pilot if o["slot"] == "biome"]
    rank, ids = {}, []
    if bio:
        Tr = Tr or jb.load_training(args)
        ids = [t for t in branch if t in Tr.trow]
        sc = Tr.vec([o["sample_id"] for o in bio]) @ Tr.TM[[Tr.trow[t] for t in ids]].T
        for o, row in zip(bio, sc):
            rank[o["sample_id"]] = [ids[i] for i in np.argsort(-row, kind="stable")]
    if args.biome_rank:
        os.makedirs(os.path.dirname(path(args.biome_rank)) or ".", exist_ok=True)
        json.dump(rank, open(path(args.biome_rank), "w"))
        print(f"biome retrieval ranking of {len(rank)} samples over {len(ids)} branch terms -> {args.biome_rank}")
    return rank


def build(args):
    """A pilot (jev_open_topdown.py build output) as walk records: + text_full, the biome samples' retrieval ranking
    over the biome branch, and similar samples recomputed from the development pool (no lockbox study, not the sample's
    project group; all labels: the pilots test Metalog's conventions). Needs the embeddings (run on the Mac)."""
    import jev_baselines as jb
    from common import iter_sample_info, read_tsv, record_to_text
    pilot = jp.read_jsonl(args.pilot)
    inputs = json.load(open(path(args.inputs)))
    F = T.Forest(jp.Ctx(inputs, SimpleNamespace(min_studies=1)), inputs.get("open_roots") or T.open_roots(inputs["terms"]),
                 semantic=inputs.get("semantic_graph"))
    branch = sorted(F.tree(tree_name(F, "biome"), "biome", "-")["answers"])
    if args.rank_only:
        biome_ranking(args, pilot, branch)
        return
    if not args.output:
        raise SystemExit("build needs --output (only --rank_only goes without)")
    lock, group = load_lockbox(args.lockbox), load_groups(args.project_groups)
    if any(o["study"] in lock for o in pilot):
        raise SystemExit("a pilot sample belongs to a lockbox study")
    Tr = jb.load_training(args)
    rank = biome_ranking(args, pilot, branch, Tr)
    ctx = jp.Ctx(dev_inputs(inputs, lock, group), SimpleNamespace(min_studies=1))
    examples = Examples(Tr, {t: {"label": ctx.label(t)} for t in ctx.terms}, lock, group)
    code_to_label = dict(zip(*[read_tsv(args.ontology_terms)[c] for c in ("term_id", "label")]))  # obsolete included
    want = {o["sample_id"] for o in pilot}
    full = {}
    for sid, lines in iter_sample_info(path(args.sample_info)):
        if sid in want:
            full[sid] = record_to_text(lines, code_to_label, None)
    out, missing = [], 0
    for o in pilot:
        r = dict(o)
        r["text_full"] = full.get(o["sample_id"])
        if r["text_full"] is None:
            missing += 1
            r["text_full"] = o["text"]
        # the sample's own project group, from its study: a pilot sample need not be among the training rows (the
        # training set keeps <= 50 samples per study), only to have its embeddings (Tr.vec)
        r["similar"] = examples(o["slot"], o["sample_id"], group.get(o["study"], o["study"]))
        if o["slot"] == "biome":
            r["retrieved"] = rank.get(o["sample_id"], [])
        out.append(r)
    write_records(out, args.output)
    L = np.array([len(r["text_full"]) for r in out])
    print(f"wrote {len(out)} samples to {args.output}: full text for {len(out) - missing} (median {np.median(L):.0f}, "
          f"max {L.max()} characters; {np.mean(L > 1200):.0%} were cut at 1,200), similar samples for "
          f"{sum(bool(r['similar']) for r in out)}, biome retrieval over {len(branch)} branch terms for {len(rank)}")


# ----------------------------------------------------------------------------- the development view
LOCKBOX = "~/MicrobeAtlasProject/ontology_mapping/experiments/jev/followups/lockbox_studies.tsv"
GROUPS = "~/MicrobeAtlasProject/metalog/clean/project_groups.tsv"


def load_lockbox(p):
    """The frozen lockbox study codes (jev_walk_v2.py lockbox); an empty set for p None."""
    import csv
    if not p:
        return set()
    if not os.path.exists(path(p)):
        raise SystemExit(f"{p} is missing: freeze the lockbox first (jev_walk_v2.py lockbox), or pass --lockbox ''")
    with open(path(p)) as handle:
        return {r["study_code"] for r in csv.DictReader(handle, delimiter="\t")}


def load_groups(p):
    """{study_code: project group} (experiments/project_groups.py); a study missing from the file is its own group."""
    import csv
    if not p or not os.path.exists(path(p)):
        return {}
    with open(path(p)) as handle:
        return {r["study_code"]: r["project_group"] for r in csv.DictReader(handle, delimiter="\t")}


def dev_inputs(inputs, lock, group):
    """The development view of Metalog's slot usage (Jev's vocabulary lists, the held-out rule): lockbox studies
    removed, usage counted per project group, so that leaving a sample's own group out also leaves its sister studies
    out. -> a copy of inputs."""
    slots = {}
    for slot, use in inputs["slots"].items():
        new = {}
        for t, per in use.items():
            d = {}
            for st, n in per.items():
                if st in lock:
                    continue
                g = group.get(st, st)
                d[g] = d.get(g, 0) + n
            if d:
                new[t] = d
        slots[slot] = new
    return dict(inputs, slots=slots)


class Examples:
    """Similar labelled samples from the development pool: never a lockbox study, never the target's project group,
    never a held-out label of the slot; cosine in the prototype's feature space; <= 2 per project group."""

    def __init__(self, Tr, info, lock, group, held=None, n=5, per_group=2, chars=300):
        from sklearn.preprocessing import normalize
        self.Tr, self.info, self.n, self.per_group, self.chars = Tr, info, n, per_group, chars
        self.Xn = normalize(Tr.X)
        st = Tr.S["study_code"].to_numpy()
        self.groups = np.array([group.get(x, x) for x in st])
        self.ok = {}
        for slot in SLOTS:
            y = Tr.S[slot].to_numpy()
            bad = np.isin(y, list((held or {}).get(slot, []))) | np.isin(st, list(lock)) | (y == "")
            self.ok[slot] = np.where(~bad)[0]

    def __call__(self, slot, sid, own_group):
        idx = self.ok[slot][self.groups[self.ok[slot]] != own_group]
        x = self.Tr.vec([sid])[0]
        order = idx[np.argsort(-(self.Xn[idx] @ (x / np.linalg.norm(x))))]
        y = self.Tr.S[slot].to_numpy()
        out, per = [], {}
        for i in order:
            g, t = self.groups[i], y[i]
            if per.get(g, 0) >= self.per_group or t not in self.info:
                continue
            per[g] = per.get(g, 0) + 1
            out.append({"text": self.Tr.S["text"].iloc[int(i)][:self.chars], "term": self.info[t]["label"]})
            if len(out) == self.n:
                break
        return out


def make_records(args, Tr, ctx, sel, examples, inputs):
    """Walk records for the training rows `sel` [(slot, row)]: text (cut at 1,200 characters, as the pilots), text_full
    (uncut), retrieved (open retrieval for feature / material, the biome branch for biome) and similar samples."""
    from common import iter_sample_info, read_tsv, record_to_text
    S = Tr.S
    allowed = (set().union(*(set(v) for v in inputs["semantic_graph"]["answers"].values()))
               if inputs.get("semantic_graph") else None)
    keep = np.array([t in allowed if allowed is not None else T.is_open_term(t) for t in Tr.terms["term_id"]])
    open_ids, TMo = Tr.terms["term_id"].to_numpy()[keep], Tr.TM[keep]
    F = T.Forest(ctx, inputs.get("open_roots") or T.open_roots(inputs["terms"]), semantic=inputs.get("semantic_graph"))
    branch = [t for t in sorted(F.tree(tree_name(F, "biome"), "biome", "-")["answers"]) if t in Tr.trow]
    TMb = Tr.TM[[Tr.trow[t] for t in branch]]
    code_to_label = dict(zip(*[read_tsv(args.ontology_terms)[c] for c in ("term_id", "label")]))
    want = {S["sample_id"].iloc[i] for _, i in sel}
    full = {sid: record_to_text(lines, code_to_label, None)
            for sid, lines in iter_sample_info(path(args.sample_info)) if sid in want}
    out = []
    for slot, i in sel:
        sid, study, gold = S["sample_id"].iloc[i], S["study_code"].iloc[i], S[slot].iloc[i]
        x = Tr.vec([sid])[0]
        if slot == "biome":
            retrieved = [branch[j] for j in np.argsort(-(TMb @ x), kind="stable")]
        else:
            retrieved = [str(t) for t in open_ids[np.argsort(-(TMo @ x))[:args.retrieve]]]
        text = S["text"].iloc[i][:1200]
        out.append({"slot": slot, "sample_id": sid, "study": study, "gold": gold, "text": text,
                    "text_full": full.get(sid) or text, "retrieved": retrieved,
                    "similar": examples(slot, sid, examples.groups[i]),
                    "label_groups": len(inputs["slots"][slot].get(gold, {}))})
    return out


def pick_pairs(Tr, slot, rows, per_pair, seed):
    """<= per_pair rows per (label, study) pair, stable random choice. -> [(slot, row)]."""
    S = Tr.S
    y, st, ids = S[slot].to_numpy(), S["study_code"].to_numpy(), S["sample_id"].to_numpy()
    pairs = {}
    for i in rows:
        pairs.setdefault((y[i], st[i]), []).append(i)
    return [(slot, i) for _, rs in sorted(pairs.items())
            for i in sorted(rs, key=lambda i: jp.stable_seed(seed, ids[i]))[:per_pair]]


def write_records(out, p):
    os.makedirs(os.path.dirname(path(p)) or ".", exist_ok=True)
    with open(path(p), "w") as handle:
        for r in out:
            handle.write(json.dumps(r) + "\n")


def report_set(name, out):
    for slot in SLOTS:
        rs = [r for r in out if r["slot"] == slot]
        pairs = {(r["gold"], r["study"]) for r in rs}
        print(f"  {slot:8} {len(rs)} samples, {len(pairs)} label-study pairs, {len({r['study'] for r in rs})} studies, "
              f"{len({r['gold'] for r in rs})} labels; labels used by one project group: "
              f"{sum(r['label_groups'] <= 1 for r in rs)} samples")


def build_unseen(args):
    """The unseen-label set (development data). Held-out labels: every slot label used by <= --max_studies project
    groups in the development view (lockbox studies out); this includes every label of one study only. Samples: every
    Metalog sample with a held-out label outside the lockbox, <= --per_pair per (label, study) pair. Similar samples
    come from the development pool (no lockbox study, not the sample's project group) and never carry a held-out label
    of the slot: the label must not be shown as an example; it stays an ontology term. Also writes --heldout_out.
    Needs the embeddings (run on the Mac); no API."""
    import jev_baselines as jb
    lock, group = load_lockbox(args.lockbox), load_groups(args.project_groups)
    raw = json.load(open(path(args.inputs)))
    inputs = dev_inputs(raw, lock, group)
    ctx = jp.Ctx(inputs, SimpleNamespace(min_studies=1))
    held = {slot: sorted(t for t, use in inputs["slots"][slot].items() if len(use) <= args.max_studies) for slot in SLOTS}
    Tr = jb.load_training(args)
    st = Tr.S["study_code"].to_numpy()
    sel = []
    for slot in SLOTS:
        rows = np.where(np.isin(Tr.S[slot].to_numpy(), held[slot]) & ~np.isin(st, list(lock)))[0]
        sel += pick_pairs(Tr, slot, rows, args.per_pair, args.seed)
    examples = Examples(Tr, {t: {"label": ctx.label(t)} for t in ctx.terms}, lock, group, held)
    out = make_records(args, Tr, ctx, sel, examples, inputs)
    write_records(out, args.output)
    json.dump({"max_studies": args.max_studies, "per_pair": args.per_pair, "counted_by": "project group",
               "lockbox": args.lockbox, "labels": held}, open(path(args.heldout_out), "w"), indent=1)
    print(f"unseen-label set: labels used by <= {args.max_studies} project groups held out (lockbox out: {len(lock)} "
          f"studies) -> {args.output}, {args.heldout_out}")
    print("  held-out labels: " + ", ".join(f"{slot} {len(held[slot])}" for slot in SLOTS))
    report_set("unseen", out)


def build_lockbox(args):
    """The confirmation set: every labelled sample of the lockbox studies, <= --per_pair per (label, study) pair,
    built like the unseen-label set with the SAME held-out labels (--holdout): similar samples from the development
    pool only, never a held-out label. A lockbox sample whose label is held out (or unused in the development view)
    is an unseen-label case; the others test Metalog's conventions. Run only base and the frozen configuration."""
    import jev_baselines as jb
    lock, group = load_lockbox(args.lockbox), load_groups(args.project_groups)
    if not lock:
        raise SystemExit("build_lockbox needs --lockbox")
    held = load_holdout(args.holdout)["labels"]
    inputs = dev_inputs(json.load(open(path(args.inputs))), lock, group)
    ctx = jp.Ctx(inputs, SimpleNamespace(min_studies=1))
    Tr = jb.load_training(args)
    st = Tr.S["study_code"].to_numpy()
    sel = []
    for slot in SLOTS:
        rows = np.where((Tr.S[slot].to_numpy() != "") & np.isin(st, list(lock)))[0]
        sel += pick_pairs(Tr, slot, rows, args.per_pair, args.seed)
    examples = Examples(Tr, {t: {"label": ctx.label(t)} for t in ctx.terms}, lock, group, held)
    out = make_records(args, Tr, ctx, sel, examples, inputs)
    write_records(out, args.output)
    unseen = [r for r in out if r["gold"] in set(held.get(r["slot"], [])) or r["label_groups"] == 0]
    print(f"lockbox set -> {args.output}; unseen-label cases: {len(unseen)} samples, "
          f"{len({(r['slot'], r['gold'], r['study']) for r in unseen})} label-study pairs")
    report_set("lockbox", out)


# ----------------------------------------------------------------------------- score
def backoff(cands, probs, tau, anc, answers):
    """The most specific term at or above the final Choice's top candidate whose mass (its own probability + its
    candidates below it) is >= tau; None when even the broadest is below. tau 0: the top candidate."""
    if not cands:
        return None
    probs = np.asarray(probs, float)
    top = cands[int(np.argmax(probs))]
    if tau <= 0:
        return top
    chain = sorted(({top} | set(anc.get(top, ()))) & set(answers) | {top}, key=lambda t: -len(anc.get(t, ())))
    for t in chain:
        mass = sum(p for c, p in zip(cands, probs) if c == t or t in anc.get(c, ()))
        if mass >= tau:
            return t
    return None


def final_pick(r, tau, anc, answers, key="final"):
    f = r.get(key)
    if not f or not r["cands"]:
        return r.get("walk_pick")
    return backoff(r["cands"], f["probs"], tau, anc, answers)


def _names(t, terms):
    v = terms.get(t) or {}
    out = set()
    for x in [v.get("label", "")] + list(v.get("synonyms") or []):
        x = x.lower().strip()
        x = x[len("portion of "):] if x.startswith("portion of ") else x
        x = x[:-len(" material")] if x.endswith(" material") else x
        if x:
            out.add(x)
    return out


def is_twin(pick, gold, terms):
    """True when pick and gold name the same substance in two ontologies: ENVO's 'X material' and UBERON's / PO's
    'X' or 'portion of X' (blood material / blood, sebum material / sebum). One side must be a '... material' or
    'portion of ...' term, so that e.g. ENVO's mouth (of a river) never matches UBERON's mouth."""
    if not pick or not gold or pick == gold or pick.split("_")[0] == gold.split("_")[0]:
        return False
    def massy(t):
        lab = ((terms.get(t) or {}).get("label") or "").lower()
        return lab.endswith(" material") or lab.startswith("portion of ")
    return (massy(pick) or massy(gold)) and bool(_names(pick, terms) & _names(gold, terms))


def ic_function(ctx, slot):
    """IC(t) = -log((samples labelled at or below t + 1) / (all labelled samples + 1)) over the slot's Metalog labels
    (jev_analyses.py acceptable uses the same share)."""
    count = {t: sum(st.values()) for t, st in ctx.slots[slot].items()}
    total = sum(count.values())
    cache = {}

    def ic(t):
        if t not in cache:
            below = sum(n for v, n in count.items() if v == t or t in ctx.anc.get(v, ()))
            cache[t] = -np.log((below + 1) / (total + 1))
        return cache[t]
    return ic


def ic_credit(pick, gold, anc, ic):
    """1 for exact, IC(pick) / IC(gold) for a broader (is_a ancestor) pick, else 0."""
    if pick == gold:
        return 1.0
    if pick is not None and pick in anc.get(gold, ()):
        return float(min(1.0, ic(pick) / ic(gold))) if ic(gold) > 0 else 0.0
    return 0.0


def holm(pvals):
    """Holm-adjusted p-values (same order)."""
    order = np.argsort(pvals)
    adj, run = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = run
    return adj


def boot_p(a, b, studies, reps=2000, seed=0):
    """Two-sided study-bootstrap p-value of mean(a - b) != 0 (share of resampled means on the other side of 0)."""
    a, b, st = np.asarray(a, float), np.asarray(b, float), np.asarray(studies)
    u = np.unique(st)
    idx = {x: np.where(st == x)[0] for x in u}
    rng = np.random.default_rng(seed)
    d = np.array([(a[p] - b[p]).mean() for p in (np.concatenate([idx[x] for x in rng.choice(u, len(u))]) for _ in range(reps))])
    m = (a - b).mean()
    if m == 0:
        return 1.0
    return float(min(1.0, 2 * np.mean(d <= 0 if m > 0 else d >= 0)))


def tree_facts(F, tr):
    """-> (terms with several parents in the tree, {term: questions on its shortest route from the root})."""
    par, dist, q = {}, {jp.ROOT: 0}, deque([jp.ROOT])
    while q:
        u = q.popleft()
        kids = F.children(u, tr)
        cost = 1 if len(kids) + (1 if u != jp.ROOT and u in tr["answers"] and kids else 0) > 1 else 0
        for c in kids:
            par.setdefault(c, set()).add(u)
            if c not in dist or dist[u] + cost < dist[c]:
                dist[c] = dist[u] + cost
                q.append(c)
    return {c for c, p in par.items() if len(p) > 1}, dist


def views(r):
    """{arm suffix: record view}: '' = the record (its largest budget), '@1x', '@2x', '@3x' = each checkpoint (the
    largest one equals '')."""
    def cost(v):
        return v["walk_tokens"] + sum((v.get(k) or {}).get("usage_in") or 0 for k in ("final", "final_plain"))
    out = {"": dict(r, usage={"in": cost(r) if "walk_tokens" in r else r["usage"]["in"]})}
    for name, cp in (r.get("checkpoints") or {}).items():
        out[f"@{name}"] = dict(cp, usage={"in": cost(cp)})
    return out


def budgets_of(arm, met):
    """The checkpoint names an arm was scored at, smallest first ([] for a beam arm)."""
    return sorted((a.split("@")[1] for a in met if a.startswith(arm + "@")), key=lambda k: float(k[:-1]))


def effect_pairs(c, met):
    """[(kind, x, y)] of the effects of component c: add-one vs base, leave-one-out vs full, each at every budget both
    sides were run at (a beam arm has one result, compared with every budget of the other side)."""
    out = [("add-one (+X - base)", f"+{c}", "base")]
    for k in budgets_of(f"+{c}", met)[:-1]:
        out.append((f"add-one at {k} (+X@{k} - base)", f"+{c}@{k}", "base"))
    fb, xb = budgets_of("full", met), budgets_of(f"-{c}", met)
    if xb:  # both bestfirst: compare at the budgets both were run at
        out += [(f"leave-one-out at {k} (full@{k} - -X@{k})", f"full@{k}", f"-{c}@{k}") for k in fb if k in xb]
    elif fb:  # -bestfirst: the beam against every budget of the full walk
        out += [(f"leave-one-out at {k} (full@{k} - -X)", f"full@{k}", f"-{c}") for k in fb]
    else:
        out.append(("leave-one-out (full - -X)", "full", f"-{c}"))
    return out


def score(args):
    raw_inputs = json.load(open(path(args.inputs)))
    holdout = load_holdout(args.holdout)
    lock, group = load_lockbox(args.lockbox), load_groups(args.project_groups)
    dev_raw = dev_inputs(raw_inputs, lock, group)  # the view the runs used: unseen = unused there
    inputs = apply_holdout(dev_raw, holdout)
    ctx = jp.Ctx(inputs, SimpleNamespace(min_studies=1))
    unit = args.unit or ("pair" if holdout else "sample")
    valid_for = load_slot_graph(getattr(args, "slot_graph", None))
    anchors = {}
    if inputs.get("semantic_graph"):
        for slot, rows in inputs["semantic_graph"]["navigation"].items():
            anchors[slot] = {r["anchor_id"] for r in rows}
    else:
        with open(path(args.curated)) as handle:
            import csv
            for r in csv.DictReader(handle, delimiter="\t"):
                if r.get("slot") and r.get("anchor_id"):
                    anchors.setdefault(r["slot"], set()).add(r["anchor_id"])
    F = T.Forest(ctx, inputs.get("open_roots") or T.open_roots(inputs["terms"]), links="isa",
                 curated=T.load_curated(args.curated), semantic=inputs.get("semantic_graph"))
    classify = None
    if args.acceptable_dir and os.path.isdir(path(args.acceptable_dir)):
        from jev_analyses import make_classifier
        classify = make_classifier(args.acceptable_dir, args.envo_obo)
    pilots = {}
    for spec in args.pilots:
        name, p = spec.split("=", 1)
        pilots[name] = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(p)}
    runs = {}  # arm (and arm@checkpoint) -> {(set, slot, sample_id): record view}
    for f in args.responses:
        st = os.path.basename(f).split("_v2_")[0]
        if st not in pilots:
            raise SystemExit(f"{f}: name must start with a --pilots set name + '_v2_' ({', '.join(pilots)})")
        for r in jp.read_jsonl(f):
            for suffix, v in views(r).items():
                runs.setdefault(r["arm"] + suffix, {})[(st, r["slot"], r["sample_id"])] = v
    main_arms = [a for a in all_arms() if a in runs]
    arms = main_arms + sorted(a for a in runs if "@" in a)
    report = {"arms": arms, "taus": args.taus, "primary": [], "unit": unit,
              "holdout": {"file": args.holdout, "max_studies": holdout["max_studies"]} if holdout else None}
    primary = []  # (slot, comparison, metric, subset, x, y, a, b, studies) for the Holm-adjusted family
    for slot in SLOTS:
        keys = sorted(k for k in set().union(*[set(v) for v in runs.values()]) if k[1] == slot
                      and all(k in runs[a] for a in main_arms))
        if not keys:
            continue
        tr = F.tree(tree_name(F, slot), slot, "-")
        answers = tr["answers"]
        multi, depth = tree_facts(F, tr)
        ic = ic_function(jp.Ctx(raw_inputs, SimpleNamespace(min_studies=1)), slot)  # IC from the real label counts
        for scope in (["pooled"] if len(pilots) > 1 else []) + sorted(pilots):
            ks = [k for k in keys if scope == "pooled" or k[0] == scope]
            if scope == "pooled":  # a sample in both sets counts once (the sets overlap: 46 sample-slot rows)
                first = {}
                for k in ks:
                    first.setdefault(k[1:], k)
                ks = sorted(first.values())
            if not ks:
                continue
            P = [pilots[k[0]][(k[1], k[2])] for k in ks]
            gold = [o["gold"] for o in P]
            studies = np.array([group.get(o["study"], o["study"]) for o in P])  # clusters: project groups
            unseen = np.array([o["gold"] not in ctx.vocab(slot, g)[0] for o, g in zip(P, studies)])
            # a sample "has a paper" when its study has a summary: read from any arm that used papers (base never
            # does, so its records always say False)
            paper = np.array([any(runs[a][k].get("has_paper") for a in main_arms if k in runs[a]) for k in ks])
            dag = np.array([g in multi or bool(set(ctx.anc.get(g, ())) & multi) for g in gold])
            deep = np.array([depth.get(g, -1) >= 4 for g in gold])
            n_st = np.array([len(dev_raw["slots"][slot].get(g, {})) for g in gold])
            anchor = np.array([g in anchors.get(slot, set()) for g in gold])
            subsets = [("all", np.ones(len(ks), bool)), ("unseen labels", unseen), ("seen labels", ~unseen),
                       ("with a paper", paper), ("without a paper", ~paper), ("gold under a multi-parent term", dag),
                       ("gold 4+ questions deep", deep)]
            if valid_for is not None:  # the gold is a valid answer for the slot (semantic slot graph)
                ok = np.array([g in valid_for[slot] for g in gold])
                subsets += [("valid for the slot", ok), ("not valid for the slot", ~ok),
                            ("unseen labels, valid for the slot", unseen & ok)]
            if holdout:
                subsets += [("label used by one project group only", unseen & (n_st <= 1)),
                            (f"label used by 2-{holdout['max_studies']} project groups", unseen & (n_st > 1)),
                            ("gold is a curated anchor", unseen & anchor), ("gold is not a curated anchor", unseen & ~anchor)]
            met = {}
            for a in arms:
                if not all(k in runs[a] for k in ks):
                    continue
                rs = [runs[a][k] for k in ks]
                m = {"walk exact": np.array([r["walk_pick"] == g for r, g in zip(rs, gold)]),
                     "gold among candidates": np.array([g in r["cands"] for r, g in zip(rs, gold)]),
                     "gold scored": np.array([bool(r["gold_scored"]) for r in rs])}
                for tau in args.taus:
                    picks = [final_pick(r, tau, ctx.anc, answers) for r in rs]
                    rel = np.array([jp.relation(p, g, ctx.anc) for p, g in zip(picks, gold)])
                    m[f"final exact tau={tau:g}"] = rel == "exact"
                    if tau > 0:
                        m[f"final coarser tau={tau:g}"] = rel == "coarser"
                        m[f"final answered tau={tau:g}"] = rel != "none"
                m["final IC credit"] = np.array([ic_credit(final_pick(r, 0, ctx.anc, answers), g, ctx.anc, ic)
                                                 for r, g in zip(rs, gold)])
                # the same substance named by the other ontology (blood / blood material) counted as right
                m["final exact or twin"] = np.array([(p == g) or is_twin(p, g, ctx.terms) for p, g in
                                                     zip((final_pick(r, 0, ctx.anc, answers) for r in rs), gold)])
                if all(r.get("final_plain") is not None or not r.get("final") for r in rs) and any(r.get("final_plain") for r in rs):
                    pp = [final_pick(r, 0, ctx.anc, answers, "final_plain") for r in rs]
                    m["final plain exact tau=0"] = np.array([p == g for p, g in zip(pp, gold)])
                    m["final plain exact or twin"] = np.array([p == g or is_twin(p, g, ctx.terms) for p, g in zip(pp, gold)])
                    m["final plain IC credit"] = np.array([ic_credit(p, g, ctx.anc, ic) for p, g in zip(pp, gold)])
                # accuracy-coverage: the back-off threshold swept (not a calibrated posterior: read as a curve)
                curve = []
                for tau in np.round(np.arange(0, 1.0, 0.1), 1):
                    picks = [final_pick(r, tau, ctx.anc, answers) for r in rs]
                    curve.append((float(tau), [p is not None for p in picks],
                                  [ic_credit(p, g, ctx.anc, ic) for p, g in zip(picks, gold)]))
                m["_curve"] = curve
                m["_final_picks"] = [final_pick(r, 0, ctx.anc, answers) for r in rs]
                if classify:
                    picks = [final_pick(r, 0, ctx.anc, answers) for r in rs]
                    cls = np.array([classify(ctx, slot, g, p) for g, p in zip(gold, picks)])
                    m["final acceptable"] = ~np.isin(cls, ["wrong", "none"])
                m["questions"] = np.array([r["questions"] for r in rs], float)
                m["cost"] = np.array([r["usage"]["in"] for r in rs], float) / 1e6 * jp.PRICE_IN
                met[a] = m
            if unit == "pair":  # one unit per (label, study): samples of a pair are near copies
                groups = {}
                for i, (g, st) in enumerate(zip(gold, studies)):
                    groups.setdefault((g, st), []).append(i)
                idx = list(groups.values())
                first = [ix[0] for ix in idx]
                for a, m in met.items():
                    for k, v in list(m.items()):
                        if k == "_curve":
                            m[k] = [(tau, [float(np.mean(np.array(ans, float)[ix])) for ix in idx],
                                     [float(np.mean(np.array(cr, float)[ix])) for ix in idx]) for tau, ans, cr in v]
                        elif k == "cost":
                            m[k] = np.array([v[ix].sum() for ix in idx])
                        elif not k.startswith("_"):
                            m[k] = np.array([np.asarray(v, float)[ix].mean() for ix in idx])
                gold = [gold[i] for i in first]
                studies = studies[first]
                subsets = [(name, mask[first]) for name, mask in subsets]
            res = {}
            for sub, mask in subsets:
                if not mask.any():
                    continue
                row = {"n": int(mask.sum()), "unit": unit, "studies": int(len(set(studies[mask]))),
                       "labels": int(len({g for g, x in zip(gold, mask) if x}))}
                g_arr = np.array(gold, object)
                for a in met:
                    row[a] = {k: round(float(v[mask].mean()), 3) for k, v in met[a].items()
                              if k != "cost" and not k.startswith("_")}
                    row[a]["cost $"] = round(float(met[a]["cost"][mask].sum()), 3)
                    inc = (np.asarray(met[a]["gold among candidates"], float) > 0) & mask
                    row[a]["final exact | gold among candidates"] = (round(float(met[a]["final exact tau=0"][inc].mean()), 3)
                                                                    if inc.any() else None)
                    per = {}
                    for g, x in zip(g_arr[mask], met[a]["final exact tau=0"][mask]):
                        per.setdefault(g, []).append(x)
                    row[a]["final exact, macro by label"] = round(float(np.mean([np.mean(v) for v in per.values()])), 3)
                    row[a]["accuracy-coverage (tau, answered, IC credit)"] = [
                        (tau, round(float(np.mean(np.array(ans, float)[mask])), 3), round(float(np.mean(np.array(cr, float)[mask])), 3))
                        for tau, ans, cr in met[a]["_curve"]]
                if sub == "unseen labels" and not holdout or sub == "gold is not a curated anchor":  # label by label
                    show = [a for a in ("base", "full") if a in met] + [a for a in met if a.startswith("full@")]
                    row["per label (final exact; n)"] = {
                        ctx.label(g): {"n": int(((g_arr == g) & mask).sum()),
                                       **{a: round(float(met[a]["final exact tau=0"][(g_arr == g) & mask].mean()), 2) for a in show},
                                       **({f"{a} plain": round(float(met[a]["final plain exact tau=0"][(g_arr == g) & mask].mean()), 2)
                                           for a in show if "final plain exact tau=0" in met[a]})}
                        for g in sorted({g for g, x in zip(gold, mask) if x}, key=lambda g: -((g_arr == g) & mask).sum())}

                def diff(x, y):
                    return {k: jp.boot_diff(met[x][k][mask], met[y][k][mask], studies[mask], reps=args.reps)
                            for k in args.effect_metrics if k in met[x] and k in met[y]}
                eff = {}
                for c in COMPONENTS:
                    e = {kind: diff(x, y) for kind, x, y in effect_pairs(c, met) if x in met and y in met}
                    if e:
                        eff[c] = e
                if "full" in met and "base" in met:
                    fb = budgets_of("full", met)
                    eff["all together"] = {f"full@{k} - base": diff(f"full@{k}", "base") for k in fb} or \
                        {"full - base": diff("full", "base")}
                    if len(fb) > 1:
                        eff["all together"][f"full@{fb[-1]} - full@{fb[0]} (more budget)"] = diff(f"full@{fb[-1]}", f"full@{fb[0]}")
                row["effects"] = eff
                res[sub] = row
                if (scope == "pooled" or len(pilots) == 1) and "base" in met:  # the pre-registered primary comparisons
                    pa = args.primary_arm
                    fb = budgets_of(pa, met)
                    top = f"{pa}@{fb[-1]}" if fb else pa
                    # with --slot_graph the family is scored on the samples whose gold is valid for the slot (a
                    # gold in the wrong slot, e.g. a material as feature, has no right answer in the slot's tree)
                    every = "valid for the slot" if valid_for is not None else "all"
                    novel = "unseen labels, valid for the slot" if valid_for is not None else "unseen labels"
                    # material: the same substance named by ENVO or UBERON / PO counts as right (Metalog itself uses
                    # both conventions: fecal material, saliva material ... but urine, mucus)
                    ex, pl = (("final exact or twin", "final plain exact or twin") if slot == "material" else
                              ("final exact tau=0", "final plain exact tau=0"))
                    family = (((every, pl), (every, ex)) if holdout else ((every, ex), (novel, pl)))
                    for sub_p, metric in family:
                        if sub == sub_p and top in met and metric in met[top] and metric in met["base"]:
                            one = f"{pa}@{fb[0]}" if fb and fb[0] != fb[-1] else None
                            primary.append((slot, f"{top} - base", metric, sub, met[top][metric][mask],
                                            met["base"][metric][mask], studies[mask],
                                            [g for g, x in zip(gold, mask) if x],
                                            (one, met[one][metric][mask]) if one and metric in met[one] else None))
            report.setdefault(slot, {})[scope] = res
            print_scope(slot, scope, res, [a for a in arms if a in met], args)
    if primary:
        # unseen-label set: the estimand is macro by label (every held-out label counts once; a label used by 4
        # groups would otherwise weigh 4 times a one-study label), clusters = labels; pilots: as scored
        rows = []
        for slot, comp, metric, sub, a, b, st, golds, one in primary:
            if holdout:
                labels = sorted(set(golds))
                by = [np.array([g == lb for g in golds]) for lb in labels]
                a, b = np.array([a[m].mean() for m in by]), np.array([b[m].mean() for m in by])
                one = (one[0], np.array([one[1][m].mean() for m in by])) if one else None
                st, unit_p = np.array(labels), "label"
            else:
                unit_p = unit
            rows.append((slot, comp, metric, sub, a, b, st, one, unit_p))
        ps = [boot_p(a, b, st, reps=args.reps) for _, _, _, _, a, b, st, _, _ in rows]
        adj = holm(ps)
        print("\n== primary comparisons (pre-registered; Holm-adjusted over these only; everything else is exploratory)")
        for (slot, comp, metric, sub, a, b, st, one, unit_p), p_, q_ in zip(rows, ps, adj):
            d = jp.boot_diff(a, b, st, reps=args.reps)
            rec = {"slot": slot, "comparison": comp, "metric": metric, "subset": sub, "unit": unit_p, "n": int(len(a)),
                   "diff": d, "p": round(p_, 4), "p_holm": round(float(q_), 4)}
            line = (f"  {slot:8} {comp:15} {metric:24} [{sub}, {len(a)} {unit_p}s] {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
                    f"  p {p_:.3f}, Holm {q_:.3f}")
            if one:  # always shown beside it: the same system at today's budget (not in the Holm family)
                d1 = jp.boot_diff(one[1], b, st, reps=args.reps)
                rec[f"{one[0]} - base"] = d1
                line += f"  | {one[0]} - base {d1[0]:+.3f} [{d1[1]:+.3f}, {d1[2]:+.3f}]"
            report["primary"].append(rec)
            print(line)
    if args.output:
        os.makedirs(os.path.dirname(path(args.output)) or ".", exist_ok=True)
        json.dump(report, open(path(args.output), "w"), indent=1)
        print(f"\nwrote {args.output}")


def print_scope(slot, scope, res, arms, args):
    cols = ["walk exact", "final exact tau=0", "final plain exact tau=0", "final exact, macro by label",
            "gold among candidates", "questions"]
    for sub, row in res.items():
        if sub not in args.print_subsets:
            continue
        print(f"\n== {slot} [{scope}, {sub}] n {row['n']} ({row['unit']}s) from {row['studies']} studies, {row['labels']} labels")
        print(f"    {'arm':20}" + "".join(f"{c[:22]:>24}" for c in cols) + f"{'cost $':>9}")
        for a in arms:
            print(f"    {a:20}" + "".join(f"{row[a].get(c, float('nan')):24.3f}" for c in cols) + f"{row[a]['cost $']:9.2f}")
        print("    effects (95 % study-bootstrap intervals):")
        for c, e in row["effects"].items():
            for kind, d in e.items():
                txt = " | ".join(f"{k.split(' tau')[0]} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in d.items())
                print(f"      {c:12} {kind:50} {txt}")
        for label, d in (row.get("per label (final exact; n)") or {}).items():
            print(f"      {label[:40]:40} " + ", ".join(f"{k} {v}" for k, v in d.items()))


# ----------------------------------------------------------------------------- the semantic slot graph
def read_part_of(obo_files):
    """{term: part_of parents} from OBO files (jev_open_topdown.py add_links reads them the same way)."""
    part = {}
    for f in obo_files:
        cur = None
        for line in open(path(f)):
            line = line.rstrip("\n")
            if line in ("[Term]", "[Typedef]"):
                cur = None
            elif line.startswith("id: "):
                cur = line[4:].strip().replace(":", "_")
            elif cur and line.startswith("relationship: "):
                f_ = line.split()
                if len(f_) > 2 and f_[1] in ("part_of", "BFO:0000050"):
                    part.setdefault(cur, set()).add(f_[2].replace(":", "_"))
    return part


def semantic_inputs(args):
    """(no API, no embeddings) The walk's inputs file with the semantic slot graph instead of the old trees: the
    compiled graph (semantic_slot_graph.py) as `semantic_graph`, the term text of every graph node and of its is_a
    ancestors (cut as in the stored inputs: definition <= 220 characters, <= 3 synonyms; terms already in the inputs
    keep their text, so both layers describe a shared term the same way) and the part_of links of the graph nodes
    (the semantic tree follows them below the anatomy roots). Metalog's slot usage is unchanged."""
    import semantic_slot_graph as SG
    inputs = json.load(open(path(args.inputs)))
    table = SG.load_term_table(path(args.ontology_terms))
    graph = SG.compile_graph(table, path(args.slices), path(args.top), path(args.allowlist) if args.allowlist else None)
    anc = SG.ancestor_sets(table)
    nodes = set().union(*(set(v) for v in graph["nodes"].values()))
    need = nodes | {a for t in nodes for a in anc.get(t, ())}
    terms = {t: dict(v) for t, v in inputs["terms"].items()}
    added = 0
    for t in sorted(need):
        if t in table and t not in terms:
            v = table[t]
            terms[t] = {"label": v["label"], "synonyms": v["synonyms"][:3], "definition": v["definition"][:220],
                        "parents": sorted(set(v["parents"]))}
            added += 1
    part = read_part_of(args.obo)
    n_part = 0
    for t in nodes:
        links = sorted((set(terms[t].get("part_of") or []) | part.get(t, set())) & set(terms))
        terms[t]["part_of"] = links
        n_part += len(links)
    out = dict(inputs, terms=terms, semantic_graph=graph)
    os.makedirs(os.path.dirname(path(args.output)) or ".", exist_ok=True)
    json.dump(out, open(path(args.output), "w"))
    print(f"semantic inputs: {len(nodes):,} graph nodes, {added:,} terms added to the {len(inputs['terms']):,} of "
          f"{args.inputs}, {n_part:,} part_of links on graph nodes -> {args.output}")
    for line in SG.audit(graph):
        print("  " + line)
    # per category: what the walker will see at the second level, and Metalog's usage below each category
    ctx = jp.Ctx(out, SimpleNamespace(min_studies=1))
    F = T.Forest(ctx, [], links="isa", semantic=graph)
    for slot in SLOTS:
        tr = F.tree("semantic", slot, "-")
        use = {t: sum(v.values()) for t, v in out["slots"][slot].items()}
        tot = sum(use.values()) or 1
        print(f"  {slot}: {len(tr['answers']):,} answers; Metalog samples whose label is valid for the slot "
              f"{sum(n for t, n in use.items() if t in tr['answers']) / tot:.1%}")
        for g in tr["top"]:
            for c in F.children(g, tr):
                a = tr["vbelow"][c] & tr["answers"]
                print(f"    {ctx.label(g)[:30]:30} | {ctx.label(c)[:44]:44} {len(F.children(c, tr)):4d} options "
                      f"{len(a):6,} answers {sum(use.get(t, 0) for t in a):7,} Metalog samples")


def load_slot_graph(p):
    """A compiled semantic graph, or an inputs file holding one -> {slot: set of valid answers}."""
    if not p:
        return None
    g = json.load(open(path(p)))
    g = g.get("semantic_graph", g)
    return {slot: set(v) for slot, v in g["answers"].items()}


def compare_layers(args):
    """(no API) The same arm walked over two top layers (old curated trees vs the semantic slot graph) on the same
    samples: per slot, on the samples whose gold is valid for the slot (--slot_graph), gold in the tree, gold scored by
    the walk, gold among the final candidates, walk / final / final plain exact, IC credit, questions and cost; unit
    (label, project group) pair; the difference of each layer with the first, macro by label with a label bootstrap
    (the unseen-label estimand) and by pair with a project-group bootstrap."""
    holdout = load_holdout(args.holdout)
    lock, group = load_lockbox(args.lockbox), load_groups(args.project_groups)
    valid = load_slot_graph(args.slot_graph)
    pilot = {(o["slot"], o["sample_id"]): o for o in jp.read_jsonl(args.pilot)}
    layers = []
    for spec in args.layer:
        name, rest = spec.split("=", 1)
        inp, resp = rest.split(",")
        inputs = apply_holdout(dev_inputs(json.load(open(path(inp))), lock, group), holdout)
        ctx = jp.Ctx(inputs, SimpleNamespace(min_studies=1))
        F = T.Forest(ctx, inputs.get("open_roots") or T.open_roots(inputs["terms"]), links="isa",
                     curated=T.load_curated(args.curated), semantic=inputs.get("semantic_graph"))
        recs = {(r["slot"], r["sample_id"]): views(r)[""] for r in jp.read_jsonl(resp) if r.get("arm") == args.arm}
        layers.append((name, F, recs))
    # one is_a closure for every layer's picks: the union of the layers' terms
    terms = {}
    for _, F, _ in layers:
        terms.update(F.ctx.terms)
    anc = jp.Ctx({"terms": terms, "slots": layers[0][1].ctx.slots}, SimpleNamespace(min_studies=1)).anc
    report = {"arm": args.arm, "layers": [n for n, _, _ in layers], "slot_graph": args.slot_graph}
    metrics = ["gold in tree", "gold scored", "gold among candidates", "walk exact", "final exact", "final exact or twin",
               "final plain exact", "final IC credit", "questions", "cost $"]
    all_layers = layers
    for slot in args.slots:
        # the layers run on this slot (e.g. slot guidance is only run on material)
        layers = [x for x in all_layers if any(k[0] == slot for k in x[2])]
        keys = sorted(k for k in pilot if k[0] == slot and all(k in recs for _, _, recs in layers))
        if not keys:
            continue
        ic = ic_function(layers[0][1].ctx, slot)
        for subset in ("valid for the slot", "not valid for the slot"):
            ks = [k for k in keys if valid is None or ((pilot[k]["gold"] in valid[slot]) == (subset == "valid for the slot"))]
            if not ks or (valid is None and subset != "valid for the slot"):
                continue
            gold = [pilot[k]["gold"] for k in ks]
            grp = [group.get(pilot[k]["study"], pilot[k]["study"]) for k in ks]
            pairs = {}
            for i, (g, st) in enumerate(zip(gold, grp)):
                pairs.setdefault((g, st), []).append(i)
            idx = list(pairs.values())
            p_gold = [gold[ix[0]] for ix in idx]
            p_grp = np.array([grp[ix[0]] for ix in idx])
            met = {}
            for name, F, recs in layers:
                tr = F.tree(tree_name(F, slot), slot, "-")
                rs = [recs[k] for k in ks]
                fp = [final_pick(r, 0, anc, tr["answers"]) for r in rs]
                pp = [final_pick(r, 0, anc, tr["answers"], "final_plain") if r.get("final_plain") else None for r in rs]
                m = {"gold in tree": [g in tr["answers"] for g in gold],
                     "gold scored": [bool(r["gold_scored"]) for r in rs],
                     "gold among candidates": [g in r["cands"] for r, g in zip(rs, gold)],
                     "walk exact": [r["walk_pick"] == g for r, g in zip(rs, gold)],
                     "final exact": [p == g for p, g in zip(fp, gold)],
                     "final exact or twin": [p == g or is_twin(p, g, terms) for p, g in zip(fp, gold)],
                     "final plain exact": [p == g for p, g in zip(pp, gold)],
                     "final IC credit": [ic_credit(p, g, anc, ic) for p, g in zip(fp, gold)],
                     "questions": [r["questions"] for r in rs],
                     "cost $": [r["usage"]["in"] / 1e6 * jp.PRICE_IN for r in rs]}
                met[name] = {k: np.array([np.mean(np.asarray(v, float)[ix]) if k != "cost $" else
                                          np.sum(np.asarray(v, float)[ix]) for ix in idx]) for k, v in m.items()}
            labels = sorted(set(p_gold))
            by = [np.array([g == lb for g in p_gold]) for lb in labels]
            macro = {n: {k: np.array([v[b].mean() for b in by]) for k, v in m.items()} for n, m in met.items()}
            row = {"n_samples": len(ks), "n_pairs": len(idx), "n_labels": len(labels), "n_groups": int(len(set(p_grp)))}
            for n in met:
                row[n] = {k: round(float(v.sum() if k == "cost $" else v.mean()), 3) for k, v in met[n].items()}
                row[n]["final exact, macro by label"] = round(float(macro[n]["final exact"].mean()), 3)
                row[n]["final plain exact, macro by label"] = round(float(macro[n]["final plain exact"].mean()), 3)
                row[n]["final exact or twin, macro by label"] = round(float(macro[n]["final exact or twin"].mean()), 3)
            base_name = layers[0][0]
            row["differences"] = {}
            comps = [(n, base_name) for n in list(met)[1:]] + [(b, a) for a, b in zip(list(met)[1:], list(met)[2:])]
            for n, ref in comps:
                d = {}
                for k in ("final exact", "final exact or twin", "final plain exact", "final IC credit", "gold among candidates",
                          "walk exact"):
                    d[f"{k}, macro by label"] = jp.boot_diff(macro[n][k], macro[ref][k], np.array(labels), reps=args.reps)
                    d[f"{k}, by pair"] = jp.boot_diff(met[n][k], met[ref][k], p_grp, reps=args.reps)
                row["differences"][f"{n} - {ref}"] = d
            report.setdefault(slot, {})[subset] = row
            print(f"\n== {slot} [{subset}] {len(ks)} samples = {len(idx)} (label, project group) pairs, {len(labels)} labels, "
                  f"{len(set(p_grp))} groups (arm {args.arm})")
            show = metrics + ["final exact, macro by label", "final exact or twin, macro by label"]
            print(f"    {'layer':16}" + "".join(f"{m_.replace(', macro by label', ' (macro)')[:21]:>23}" for m_ in show))
            for n in met:
                print(f"    {n:16}" + "".join(f"{row[n][m_]:23.3f}" for m_ in show))
            for comp, d in row["differences"].items():
                for k, v in d.items():
                    print(f"    {comp:28} {k:40} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    if args.output:
        os.makedirs(os.path.dirname(path(args.output)) or ".", exist_ok=True)
        json.dump(report, open(path(args.output), "w"), indent=1)
        print(f"\nwrote {args.output}")


# ----------------------------------------------------------------------------- lockbox
def lockbox(args):
    """Freeze the confirmation set before any v2 result is seen: the Metalog studies whose whole project group
    (experiments/project_groups.py: studies sharing a BioProject / SRA study) has no study in any pilot. Only the
    pre-registered configuration and base are ever run on it."""
    import csv
    import gzip
    group = {}
    with open(path(args.project_groups)) as handle:
        for r in csv.DictReader(handle, delimiter="\t"):
            group[r["study_code"]] = r["project_group"]
    used = {group.get(o["study"], o["study"]) for f in args.pilots for o in jp.read_jsonl(f)}
    with gzip.open(path(args.samples), "rt") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    keep = {}
    for r in rows:
        g = group.get(r["study_code"], r["study_code"])
        if g in used:
            continue
        k = keep.setdefault(r["study_code"], {"project_group": g, "samples": 0, **{s: 0 for s in SLOTS}})
        k["samples"] += 1
        for s in SLOTS:
            k[s] += bool(r[s])
    os.makedirs(os.path.dirname(path(args.output)) or ".", exist_ok=True)
    with open(path(args.output), "w") as handle:
        handle.write("study_code\tproject_group\tsamples\t" + "\t".join(f"{s}_labelled" for s in SLOTS) + "\n")
        for st in sorted(keep):
            k = keep[st]
            handle.write(f"{st}\t{k['project_group']}\t{k['samples']}\t" + "\t".join(str(k[s]) for s in SLOTS) + "\n")
    print(f"lockbox: {len(keep)} studies in {len({k['project_group'] for k in keep.values()})} project groups untouched by "
          f"the pilots ({len(used)} groups used), {sum(k['samples'] for k in keep.values()):,} samples; labelled "
          + ", ".join(f"{s} {sum(k[s] for k in keep.values()):,}" for s in SLOTS) + f" -> {args.output}")


# ----------------------------------------------------------------------------- main
def main(argv=None):
    from _setup import DEFAULTS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    b = sub.add_parser("build")
    for name in ["ontology_terms", "samples", "keywords", "sub_biomes", "term_vectors"]:
        b.add_argument(f"--{name}", default=DEFAULTS[name])
    b.add_argument("--label_map", default="~/MicrobeAtlasProject/metalog/clean/previous_2026-10-01/biome_label_map.tsv",
                   help="the label map the pilots' inputs were built with")
    b.add_argument("--pilot", required=True, help="jev_open_topdown.py build output")
    b.add_argument("--inputs", required=True, help="the walk's inputs file (inputs_<set>_topdown_open.json)")
    b.add_argument("--sample_info", default="~/MicrobeAtlasProject/metalog/linked_sample_info.txt.gz")
    b.add_argument("--biome_rank", default=None, help="JSON cache of the biome retrieval ranking (made if missing)")
    b.add_argument("--lockbox", default=LOCKBOX, help="lockbox studies: never similar samples")
    b.add_argument("--project_groups", default=GROUPS)
    b.add_argument("--rank_only", action="store_true", help="only make --biome_rank (needs the embeddings)")
    b.add_argument("--output", default=None)
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True, help="base, full, +X or -X, X in: " + ", ".join(COMPONENTS))
    r.add_argument("--pilot", required=True)
    r.add_argument("--inputs", required=True, help="with part_of links for the part_of arms (jev_open_topdown add_links)")
    r.add_argument("--papers", default=None, help="jev_papers.py summarize output (arms with paper)")
    r.add_argument("--ontology_terms", default=DEFAULTS["ontology_terms"], help="the whole term text (full_terms)")
    r.add_argument("--curated", default=os.path.join(HERE, "curated_top_layer.tsv"))
    r.add_argument("--slots", nargs="+", default=SLOTS)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--beam", type=int, default=3)
    r.add_argument("--expand", type=int, default=3, help="bestfirst: entries expanded per round")
    r.add_argument("--budget_override", nargs="*", default=None, help=f"base question budget per slot, e.g. "
                   f"feature=12 (default {BUDGET})")
    r.add_argument("--budget_mult", type=float, default=3, help="bestfirst runs to this multiple of the base budget")
    r.add_argument("--checkpoints", nargs="+", type=float, default=[1, 2, 3],
                   help="multiples of the base budget scored from the same bestfirst run")
    r.add_argument("--alpha", type=float, default=0.5, help="average: weight of the parent's score")
    r.add_argument("--calib", type=int, default=3, help="calibration: options from elsewhere per question")
    r.add_argument("--shortcuts", type=int, default=3, help="shortcuts: deeper options per question")
    r.add_argument("--finalists", type=int, default=3)
    r.add_argument("--max_cands", type=int, default=30)
    r.add_argument("--induced_k", nargs="*", default=None,
                   help="restrict each sample to the DAG induced by its first K raw retrieval results; use one K for "
                        "all slots or slot=K values, e.g. biome=50 feature=1000 material=1000")
    r.add_argument("--induced_answers", choices=ID.ANSWER_MODES, default="retrieved",
                   help="induced DAG stopping points: retrieved seeds only, or every valid answer in their ancestor closure")
    r.add_argument("--agentic_state", choices=A.MODES,
                   help="carry code-managed navigation memory through the walk; verify also gates branches with a Noul")
    r.add_argument("--no_final", dest="final", action="store_false", help="skip the final Choices")
    r.add_argument("--no_final_plain", dest="final_plain", action="store_false",
                   help="skip the second final Choice (without the similar samples)")
    r.add_argument("--model", default="jev-1.14.0")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--api_key_path", default="~/MicrobeAtlasProject/jev_api_key_lab")
    r.add_argument("--fake", action="store_true")
    r.add_argument("--dry_run", action="store_true")
    r.add_argument("--replay_only", action="store_true", help="a cache miss fails instead of calling Jev")
    r.add_argument("--holdout", default=None, help="build_unseen's held-out labels: removed from Jev's vocabulary lists")
    r.add_argument("--force", action="store_true", help="rerun even when --output is complete with the same settings")
    r.add_argument("--lockbox", default=LOCKBOX, help="lockbox studies: out of Jev's vocabulary lists; '' for none (e.g. "
                   "to replay the stored walks)")
    r.add_argument("--project_groups", default=GROUPS, help="a sample's own project group is left out of the lists")
    r.add_argument("--confirm", action="store_true", help="a confirmation run on the lockbox set (build_lockbox)")
    r.add_argument("--slot_guidance", action="store_true",
                   help="state the slot's labelling convention (jev_questions.GUIDANCE: material = ENVO '... material' "
                        "terms first) and refer every walk and final question to it")
    r.add_argument("--output", required=True)
    r.add_argument("--cache", default=None, help="default: jev_cache.jsonl next to --output")
    fi = sub.add_parser("finals", help="(API) step 2: new final Choices over a stored walk run's candidates")
    fi.add_argument("--pilot", required=True)
    fi.add_argument("--responses", required=True, help="the stored walk run (e.g. $O/unseensem_v2_base.jsonl)")
    fi.add_argument("--inputs", required=True, help="the inputs that run used ($F/inputs_semantic.json)")
    fi.add_argument("--holdout", default=None)
    fi.add_argument("--lists", nargs="+", default=list(FINAL_LISTS), help="wK (the walk's first K) or rrfK (fused "
                    "with retrieval)")
    fi.add_argument("--orders", type=int, default=3)
    fi.add_argument("--slots", nargs="+", default=SLOTS)
    fi.add_argument("--limit", type=int, default=0)
    fi.add_argument("--curated", default=os.path.join(HERE, "curated_top_layer.tsv"))
    fi.add_argument("--model", default="jev-1.14.0")
    fi.add_argument("--seed", type=int, default=0)
    fi.add_argument("--workers", type=int, default=8)
    fi.add_argument("--api_key_path", default="~/MicrobeAtlasProject/jev_api_key_lab")
    fi.add_argument("--fake", action="store_true")
    fi.add_argument("--dry_run", action="store_true")
    fi.add_argument("--replay_only", action="store_true")
    fi.add_argument("--force", action="store_true")
    fi.add_argument("--lockbox", default=LOCKBOX)
    fi.add_argument("--project_groups", default=GROUPS)
    fi.add_argument("--output", required=True)
    fi.add_argument("--cache", default=None)
    s = sub.add_parser("score")
    s.add_argument("--pilots", nargs="+", required=True, help="set=pilot, e.g. gated=$F/gated_walk_v2.jsonl")
    s.add_argument("--inputs", required=True)
    s.add_argument("--responses", nargs="+", required=True, help="<set>_v2_<arm>.jsonl run outputs")
    s.add_argument("--curated", default=os.path.join(HERE, "curated_top_layer.tsv"))
    s.add_argument("--taus", nargs="+", type=float, default=[0.0, 0.5, 0.7])
    s.add_argument("--effect_metrics", nargs="+", default=["final exact tau=0", "final plain exact tau=0",
                                                          "final IC credit", "walk exact", "gold among candidates",
                                                          "gold scored"])
    s.add_argument("--print_subsets", nargs="+", default=["all", "unseen labels"])
    s.add_argument("--reps", type=int, default=1000)
    s.add_argument("--holdout", default=None, help="the held-out labels the runs used (unseen-label set)")
    s.add_argument("--lockbox", default=LOCKBOX, help="the lockbox the runs used (their development view); '' for none")
    s.add_argument("--primary_arm", default="full", help="the arm compared with base in the primary family")
    s.add_argument("--project_groups", default=GROUPS)
    s.add_argument("--unit", choices=["sample", "pair"], default=None,
                   help="unit of every metric and interval: sample, or (label, study) pair (default with --holdout)")
    s.add_argument("--acceptable_dir", default="~/MicrobeAtlasProject/ontology_mapping/experiments/acceptable_answers")
    s.add_argument("--envo_obo", default="~/MicrobeAtlasProject/ontologies/envo.obo")
    s.add_argument("--slot_graph", default=None,
                   help="a compiled semantic graph (or inputs file holding one): adds the 'valid for the slot' subsets "
                        "and scores the primary family on them")
    s.add_argument("--output", default=None)
    si = sub.add_parser("semantic_inputs", help="(no API) the inputs file with the semantic slot graph")
    si.add_argument("--inputs", required=True, help="the stored walk inputs (its terms and slot usage are kept)")
    si.add_argument("--ontology_terms", default=DEFAULTS["ontology_terms"])
    si.add_argument("--slices", default=os.path.join(HERE, "semantic_slot_slices.tsv"))
    si.add_argument("--top", default=os.path.join(HERE, "semantic_top_layer.tsv"))
    si.add_argument("--allowlist", default=os.path.join(HERE, "semantic_material_mass_nouns.review.tsv"))
    si.add_argument("--obo", nargs="+", default=["~/MicrobeAtlasProject/ontologies/envo.obo",
                                                 "~/MicrobeAtlasProject/ontologies/uberon-basic.obo",
                                                 "~/MicrobeAtlasProject/ontologies/po.obo"])
    si.add_argument("--output", required=True)
    cl = sub.add_parser("compare_layers", help="(no API) one arm walked over two top layers, on the same samples")
    cl.add_argument("--pilot", required=True)
    cl.add_argument("--layer", nargs="+", required=True, help="name=inputs.json,responses.jsonl (the first is the reference)")
    cl.add_argument("--arm", default="base")
    cl.add_argument("--slot_graph", default=None, help="compiled semantic graph (or inputs holding one): valid golds")
    cl.add_argument("--holdout", default=None)
    cl.add_argument("--lockbox", default=LOCKBOX)
    cl.add_argument("--project_groups", default=GROUPS)
    cl.add_argument("--curated", default=os.path.join(HERE, "curated_top_layer.tsv"))
    cl.add_argument("--slots", nargs="+", default=list(SLOTS))
    cl.add_argument("--reps", type=int, default=1000)
    cl.add_argument("--output", default=None)
    u = sub.add_parser("build_unseen")
    for name in ["ontology_terms", "samples", "keywords", "sub_biomes", "term_vectors"]:
        u.add_argument(f"--{name}", default=DEFAULTS[name])
    u.add_argument("--label_map", default="~/MicrobeAtlasProject/metalog/clean/previous_2026-10-01/biome_label_map.tsv",
                   help="the label map the pilots' inputs were built with")
    u.add_argument("--inputs", required=True, help="the walk's inputs file (its slot usage defines the held-out labels)")
    u.add_argument("--max_studies", type=int, default=4,
                   help="hold out the labels used by at most this many project groups (development view)")
    u.add_argument("--per_pair", type=int, default=3, help="samples per (label, study) pair")
    u.add_argument("--lockbox", default=LOCKBOX, help="lockbox_studies.tsv: these studies are never used")
    u.add_argument("--project_groups", default=GROUPS)
    u.add_argument("--sample_info", default="~/MicrobeAtlasProject/metalog/linked_sample_info.txt.gz")
    u.add_argument("--retrieve", type=int, default=2000)
    u.add_argument("--seed", type=int, default=0)
    u.add_argument("--output", required=True)
    u.add_argument("--heldout_out", required=True)
    c = sub.add_parser("build_lockbox")
    for name in ["ontology_terms", "samples", "keywords", "sub_biomes", "term_vectors"]:
        c.add_argument(f"--{name}", default=DEFAULTS[name])
    c.add_argument("--label_map", default="~/MicrobeAtlasProject/metalog/clean/previous_2026-10-01/biome_label_map.tsv")
    c.add_argument("--inputs", required=True)
    c.add_argument("--holdout", required=True, help="build_unseen's held-out labels (the same rule as development)")
    c.add_argument("--lockbox", default=LOCKBOX)
    c.add_argument("--project_groups", default=GROUPS)
    c.add_argument("--per_pair", type=int, default=3)
    c.add_argument("--sample_info", default="~/MicrobeAtlasProject/metalog/linked_sample_info.txt.gz")
    c.add_argument("--retrieve", type=int, default=2000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--output", required=True)
    k = sub.add_parser("lockbox")
    k.add_argument("--pilots", nargs="+", required=True, help="every pilot whose studies were looked at")
    k.add_argument("--samples", default=DEFAULTS["samples"])
    k.add_argument("--project_groups", default="~/MicrobeAtlasProject/metalog/clean/project_groups.tsv")
    k.add_argument("--output", required=True)
    args = p.parse_args(argv)
    {"build": build, "build_unseen": build_unseen, "build_lockbox": build_lockbox, "run": run_cli, "score": score,
     "lockbox": lockbox, "semantic_inputs": semantic_inputs, "compare_layers": compare_layers, "finals": finals}[args.step](args)


if __name__ == "__main__":
    main()
