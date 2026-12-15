#!/usr/bin/env python3
"""
Idea B: describe every ontology term the way the samples are described. An LLM imagines a few
microbial samples that would be annotated with the term and writes, for each, the *same fields the
production prompt extracts from sample metadata* (5-8 keywords in curly brackets + a sub-biome).
Embedding those gives term vectors in the "genre" of the sample keyword embeddings, instead of a
bare term name. For terms with Metalog training samples we already have the real thing (their
centroid, used by `prototype`), so this matters for zero-shot mapping and for unseen terms.

Steps (run the API steps on your Mac; nothing here is sent anywhere by the other steps):
  generate  --dry_run    token and cost estimate, no API call
  generate  --max_terms 50   pilot: real calls for 50 terms, prints the measured cost per term
  generate               all terms, synchronous, resumable (raw responses in --raw)
  batch_submit [--dry_run]   the same through the Batch API (50 % cheaper, results within 24 h)
  batch_collect              check the batches, collect the finished ones (rerun until all collected)
  build                  raw responses -> variants TSV for term_text_variants.py:
                           llm_kw                 the imagined keyword lists (average of the examples)
                           llm_kw_sb              keyword block + sub-biome block, like the samples
                           label_llm_kw_parents   label + imagined keywords + parent labels
Then embed and evaluate with term_text_variants.py (see experiments/README.md).

Model = the production sample keywords: gpt-5.1, chat completions, no reasoning effort set (gpt-5.1's
default is none), temperature 1.0, top_p 0.75. Two deliberate differences from production:
  * no frequency / presence penalties by default (--sampling production restores 0.25 / 1.5). With
    several terms per request the JSON repeats the same keys dozens of times; the penalties then push
    the model to mangle keys ("--biome", invented "__comment__" keys), drop terms, or run away into
    whitespace until max_completion_tokens (seen in the first pilot: 0/10 terms, 6,000 tokens).
  * Structured Outputs (a strict JSON schema whose required keys are exactly the request's term ids),
    so every response has one entry per term with exactly the two fields.
Prompt: experiments/term_keywords_prompt.txt (the production field definitions, rephrased for a term).

cd scripts/ontology_mapping; X=~/MicrobeAtlasProject/ontology_mapping/experiments/term_text
python3 experiments/term_keywords.py generate --raw $X/term_keywords_raw.jsonl --dry_run
python3 experiments/term_keywords.py generate --raw $X/term_keywords_raw.jsonl --max_terms 50
python3 experiments/term_keywords.py generate --raw $X/term_keywords_raw.jsonl
python3 experiments/term_keywords.py build --raw $X/term_keywords_raw.jsonl --output $X/llm_variants.tsv.gz

v3 (2026-12-08, free-tests-pooling-and-prototypes.md): 5 imagined samples per term, only the terms valid for a slot
(semantic slot graph), 12 real extracted records shown as style (term_keywords_prompt_v3.txt; no lockbox study):
G="--raw $X/term_keywords_raw_v3.jsonl --n_examples 5 --term_set valid --prompt experiments/term_keywords_prompt_v3.txt --style_examples 12"
python3 experiments/term_keywords.py generate $G --max_terms 30          # pilot, ~$0.2: read the examples
python3 experiments/term_keywords.py batch_submit $G --dry_run           # ~$38 with the Batch API
python3 experiments/term_keywords.py batch_submit $G
python3 experiments/term_keywords.py batch_collect --raw $X/term_keywords_raw_v3.jsonl --n_examples 5   # rerun until all collected (<= 24 h)
python3 experiments/term_keywords.py build --raw $X/term_keywords_raw_v3.jsonl --n_examples 5 --suffix _v3 --output $X/llm_variants_v3.tsv.gz
python3 experiments/term_text_variants.py embed --variants $X/llm_variants_v3.tsv.gz --output $X/term_variants_v3.h5

v4: one target per valid (term, slot), ontology context and narrower-term contrasts, structured keyword phrases,
and a safe `sampleable=false` fallback instead of forced fictional samples. A balanced pilot samples every slot,
ontology source, leaves/branches and single/multi-slot terms:
G4="--raw $X/term_keywords_raw_v4.jsonl --n_examples 5 --term_set valid --slot_specific \
 --prompt experiments/term_keywords_prompt_v4.txt --style_examples 12"
python3 experiments/term_keywords.py generate $G4 --pilot_per_slot 20       # 60-target quality pilot
python3 experiments/term_keywords.py batch_submit $G4 --dry_run            # full run estimate
python3 experiments/term_keywords.py batch_submit $G4
python3 experiments/term_keywords.py batch_collect --raw $X/term_keywords_raw_v4.jsonl --n_examples 5 \
  --term_set valid --slot_specific
python3 experiments/term_keywords.py build --raw $X/term_keywords_raw_v4.jsonl --n_examples 5 \
  --term_set valid --slot_specific --suffix _v4 --output $X/llm_variants_v4.tsv.gz

v5 (2026-12-09, v4-imagined-samples-review.md): v4 plus broad terms are sampleable (records whose metadata supports only
the broad level), samples are always written and `sampleable` is kept as a flag; build then writes the plain variants
(_v5) and the gated ones (_v5g: the label for sampleable=false). Real-label pilot first (--gold_targets: Metalog labels
+ unseen golds, ~400 targets, ~$1 synchronous): nearly none should come back sampleable=false.
  python3 experiments/term_keywords.py generate --raw $X/term_keywords_raw_v5_gold.jsonl --n_examples 5 \
    --term_set valid --slot_specific --always_generate --prompt experiments/term_keywords_prompt_v5.txt --style_examples 12 \
    --gold_targets ~/MicrobeAtlasProject/ontology_mapping/experiments/jev/followups/unseen_walk_v2.jsonl

Batch API instead of the synchronous `generate` (terms already in --raw are skipped):
python3 experiments/term_keywords.py batch_submit --raw $X/term_keywords_raw_v2.jsonl --dry_run
python3 experiments/term_keywords.py batch_submit --raw $X/term_keywords_raw_v2.jsonl
python3 experiments/term_keywords.py batch_collect --raw $X/term_keywords_raw_v2.jsonl   # rerun until all collected
  State in <raw>.batch.json (batch ids, which terms each request holds, collected or not). A second
  batch_submit (or generate) refuses to run while a batch is uncollected, so nothing is paid twice.
  Failed requests, unparsable responses and batches that fail / expire / are cancelled simply leave
  their terms missing: another batch_submit (or generate) retries only those.
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                      # scripts/ontology_mapping
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))     # scripts/
from common import load_terms, path  # noqa: E402
from _setup import DEFAULTS  # noqa: E402

SAMPLINGS = {"quality": {"temperature": 0.3},
             "no_penalties": {"temperature": 1.0, "top_p": 0.75},
             "production": {"temperature": 1.0, "top_p": 0.75, "frequency_penalty": 0.25, "presence_penalty": 1.5},
             "none": {}}
SAMPLING_KEYS = ["temperature", "top_p", "frequency_penalty", "presence_penalty"]
PROMPT = os.path.join(HERE, "term_keywords_prompt.txt")
SHOWCASE = ["ENVO_00002003", "ENVO_2100002", "UBERON_0001988", "ENVO_01001002", "ENVO_00002261"]  # printed by build
TARGET_SEP = "@@"
SLOT_DESCRIPTION = {
    "biome": "the broad-scale environmental system or biome containing the sample",
    "feature": "the local environmental feature, anatomical site or structure from which the sample was taken",
    "material": "the physical environmental or biological material that was collected",
}
DEFAULT_CONTEXT_OBO = ["~/MicrobeAtlasProject/ontologies/envo.obo",
                       "~/MicrobeAtlasProject/ontologies/uberon-basic.obo",
                       "~/MicrobeAtlasProject/ontologies/po.obo"]


def target_key(term_id, slot=None):
    return f"{term_id}{TARGET_SEP}{slot}" if slot else term_id


def split_target(key):
    if TARGET_SEP not in key:
        return key, None
    return tuple(key.rsplit(TARGET_SEP, 1))


def obo_context(paths):
    """Small pieces of ontology prose omitted from ontology_terms.tsv but useful for safe generation.

    In particular, PO comments often name the organisms/structures for which a term is used, and Uberon
    provenance notes say when a class came from fish or amphibian anatomy. Missing files and FoodOn's OWL are
    harmless: the ordinary label, definition and hierarchy remain available.
    """
    out = defaultdict(list)
    for p in paths or []:
        p = path(p)
        if not os.path.exists(p):
            continue
        term = None
        for raw in open(p, errors="replace"):
            line = raw.rstrip("\n")
            if line == "[Term]":
                term = None
            elif line.startswith("["):
                term = None
            elif line.startswith("id: "):
                term = line[4:].split()[0].replace(":", "_")
            elif term and line.startswith("comment: "):
                out[term].append(line[9:].strip())
            elif term and line.startswith('property_value: provenance_notes "'):
                m = re.match(r'property_value: provenance_notes "(.*?)"(?:\s|$)', line)
                if m:
                    out[term].append(m.group(1).replace('\\"', '"'))
    return {t: xs for t, xs in out.items()}


# ----------------------------------------------------------------------------- requests
def hierarchy_context(inputs):
    """Hierarchy helpers for slot-specific generation."""
    terms = inputs["terms"]
    parents = {t: [p for p in v.get("parents", []) if p in terms] for t, v in terms.items()}
    anc = {}

    def ancestors(t):
        if t not in anc:
            anc[t] = set()
            anc[t] = set().union(*({p} | ancestors(p) for p in parents.get(t, ()))) if parents.get(t) else set()
        return anc[t]

    for t in terms:
        ancestors(t)
    children = defaultdict(list)
    for t, ps in parents.items():
        for p in ps:
            children[p].append(t)
    valid = {s: set(v) for s, v in inputs["semantic_graph"]["answers"].items()}
    return terms, parents, anc, children, valid


def one_lineage(term_id, terms, parents, anc, n=6):
    """One informative is-a lineage, general to specific, ending just above term_id."""
    chain, cur, seen = [], term_id, {term_id}
    while len(chain) < n:
        ps = [p for p in parents.get(cur, ()) if p not in seen]
        if not ps:
            break
        cur = max(ps, key=lambda p: (len(anc.get(p, ())), p))
        seen.add(cur)
        chain.append(terms[cur]["label"])
    return chain[::-1]


def narrower_examples(term_id, slot, terms, children, valid, n=12):
    """A breadth-first sample of valid descendants, so broad terms are not represented by hidden child terms."""
    out, seen = [], {term_id}
    frontier = sorted(children.get(term_id, ()), key=lambda t: (terms[t]["label"].lower(), t))
    while frontier and len(out) < n:
        nxt = []
        for t in frontier:
            if t in seen:
                continue
            seen.add(t)
            if t in valid[slot]:
                out.append(t)
                if len(out) == n:
                    break
            nxt.extend(children.get(t, ()))
        frontier = sorted(set(nxt) - seen, key=lambda t: (terms[t]["label"].lower(), t))
    return out


def term_block(t, label_of, slot=None, hierarchy=None, notes=None):
    """The user-message text for one term or term-slot target."""
    parents = [label_of[p] for p in t.parents.split("||") if p in label_of]
    key = target_key(t.term_id, slot)
    lines = [f"target-key: {key}", f"term-id: {t.term_id}"]
    if slot:
        lines += [f"target slot: {slot}", f"slot meaning: {SLOT_DESCRIPTION[slot]}"]
    lines.append(f"label: {t.label}")
    if t.synonyms:
        lines.append("synonyms: " + "; ".join(s for s in t.synonyms.split("||") if s))
    if t.definition:
        lines.append(f"definition: {t.definition}")
    if parents:
        lines.append("parent terms: " + "; ".join(parents))
    if slot and hierarchy:
        terms, ps, anc, children, valid = hierarchy
        lineage = one_lineage(t.term_id, terms, ps, anc)
        if lineage:
            lines.append("broader lineage: " + " > ".join(lineage))
        narrower = narrower_examples(t.term_id, slot, terms, children, valid)
        if narrower:
            lines.append("representative more specific valid terms (do not describe these instead): " +
                         "; ".join(terms[c]["label"] for c in narrower))
    if notes and notes.get(t.term_id):
        lines.append("ontology notes: " + " ".join(notes[t.term_id])[:1200])
    return "\n".join(lines)


def stratified_targets(targets, n_per_slot, hierarchy, seed=0):
    """Deterministic pilot balanced by slot, ontology, leaf/branch and single/dual-slot membership."""
    if not n_per_slot:
        return targets
    terms, _, _, children, valid = hierarchy
    rng = np.random.default_rng(seed)
    chosen = []
    for slot in SLOT_DESCRIPTION:
        rows = [x for x in targets if x[1] == slot]
        bins = defaultdict(list)
        for t, s in rows:
            ontology = t.split("_", 1)[0]
            branch = "branch" if any(c in valid[s] for c in children.get(t, ())) else "leaf"
            multi = "multi" if sum(t in v for v in valid.values()) > 1 else "single"
            bins[(ontology, branch, multi)].append((t, s))
        for b in bins.values():
            rng.shuffle(b)
        keys = sorted(bins)
        while len([x for x in chosen if x[1] == slot]) < min(n_per_slot, len(rows)):
            progressed = False
            for k in keys:
                if bins[k] and len([x for x in chosen if x[1] == slot]) < n_per_slot:
                    chosen.append(bins[k].pop())
                    progressed = True
            if not progressed:
                break
    return chosen


def style_examples(args):
    """--style_examples real extracted records (keywords | sub-biome) for the prompt, one per study, drawn with a fixed
    seed from the training set's samples (only samples that have extracted keywords), never from the lockbox studies
    (nor from --exclude_pilots' studies), spread over the domains. Shown as style only: no label, no term."""
    if not args.style_examples:
        return ""
    from common import read_tsv
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "embeddings"))
    from embed_subbiomes_keywords import iter_samples
    S = read_tsv(args.samples)
    drop = set()
    if args.lockbox and os.path.exists(path(args.lockbox)):
        drop |= set(read_tsv(args.lockbox)["study_code"])
    for p_ in args.exclude_pilots:
        if os.path.exists(path(p_)):
            drop |= {json.loads(line)["study"] for line in open(path(p_))}
    S = S[~S["study_code"].isin(drop)]
    have = dict(iter_samples(path(args.style_keywords), set(S["sample_id"]), True))
    S = S[S["sample_id"].isin(have)]
    if S.empty:
        raise SystemExit("no sample left for style examples (all studies excluded, or no extracted keywords)")
    rng = np.random.default_rng(args.style_seed)
    picks = []
    for dom, g in S.groupby("domain"):
        studies = g.drop_duplicates("study_code")
        picks += list(studies.iloc[rng.permutation(len(studies))[:max(1, args.style_examples // S["domain"].nunique())]]["sample_id"])
    picks = picks[:args.style_examples]
    sb = dict(iter_samples(path(args.style_sub_biomes), set(picks), False))
    return "\n".join(f"    {{{have[s]}}} | sub-biome: {sb.get(s, '')}" for s in picks)


def gold_targets(args):
    """{(term, slot)} that curators use: the --samples labels (Metalog training set) plus the golds of the
    --gold_targets JSONL files (rows with "slot" and "gold", e.g. the unseen-label set). For the real-label pilot."""
    from common import SLOTS, read_tsv
    S = read_tsv(args.samples)
    out = {(t, s) for s in SLOTS for t in set(S[s]) if t}
    for p_ in args.gold_targets:
        for line in open(path(p_)):
            o = json.loads(line)
            if o.get("gold") and o.get("slot") in SLOT_DESCRIPTION:
                out.add((o["gold"], o["slot"]))
    return out


def attempted_terms(raw):
    """Targets already sent at least once, including malformed/semantically rejected responses."""
    attempted = set()
    if raw and os.path.exists(path(raw)):
        for line in open(path(raw)):
            attempted.update(json.loads(line).get("term_ids", ()))
    return attempted


def request_chunks(targets, attempted, n):
    """Retry failed targets alone; group targets which have never been attempted normally."""
    retries = [[x] for x in targets if target_key(*x) in attempted]
    fresh = [x for x in targets if target_key(*x) not in attempted]
    return retries + [fresh[i:i + n] for i in range(0, len(fresh), n)]


def requests_for(terms, args):
    """-> list of (request_id, [target keys], chat-completions body) for targets not done yet."""
    system = open(path(args.prompt)).read().replace("{n_examples}", str(args.n_examples))
    if "{style_examples}" in system:
        style = style_examples(args)
        if not style:
            raise SystemExit(f"{args.prompt} wants style examples: pass --style_examples N")
        system = system.replace("{style_examples}", style)
    label_of = dict(zip(terms["term_id"], terms["label"]))
    done = done_terms(args.raw)
    attempted = attempted_terms(args.raw)
    hierarchy = None
    notes = {}
    targets = [(t, None) for t in terms["term_id"]]
    if args.term_set == "valid":  # only the terms that are valid answers for some slot (semantic slot graph)
        inputs = json.load(open(path(args.inputs)))
        hierarchy = hierarchy_context(inputs)
        valid = hierarchy[-1]
        if args.slot_specific:
            targets = [(t, s) for s in SLOT_DESCRIPTION for t in sorted(valid[s]) if t in label_of]
            if getattr(args, "gold_targets", None) is not None:
                gold = gold_targets(args)
                targets = [x for x in targets if x in gold]
            targets = stratified_targets(targets, args.pilot_per_slot, hierarchy, args.style_seed)
            notes = obo_context(args.context_obo)
        else:
            allowed = set().union(*valid.values()) | set(SHOWCASE)
            targets = [(t, None) for t in terms[terms["term_id"].isin(allowed)]["term_id"]]
    if args.term_set == "metalog":  # only the terms Metalog uses as labels (cheap; see the caveat in --help)
        from common import SLOTS, read_tsv
        labels = set(read_tsv(args.samples)[SLOTS].to_numpy().ravel()) - {""}
        targets = [(t, None) for t in terms[terms["term_id"].isin(labels | set(SHOWCASE))]["term_id"]]
    targets = [(t, s) for t, s in targets if target_key(t, s) not in done]
    # Old mode: showcase terms first, then a fixed random order. Slot-specific pilots use the stratifier above;
    # full slot-specific generation is shuffled deterministically so neighbouring ontology ids do not share requests.
    if not args.slot_specific:
        rank = {t: i for i, t in enumerate(SHOWCASE)}
        random_rank = np.random.default_rng(0).permutation(len(targets)) if targets else []
        order = sorted(range(len(targets)), key=lambda i: rank.get(targets[i][0], len(rank) + int(random_rank[i])))
        targets = [targets[i] for i in order]
    elif not args.pilot_per_slot and targets:
        order = np.random.default_rng(0).permutation(len(targets))
        targets = [targets[i] for i in order]
    if args.max_terms:
        targets = targets[:max(0, args.max_terms - len(done))]
    by_id = terms.set_index("term_id", drop=False)
    out = []
    for chunk in request_chunks(targets, attempted, args.terms_per_request):
        ids = [target_key(t, s) for t, s in chunk]
        user = "\n\n".join(term_block(by_id.loc[t], label_of, s, hierarchy, notes) for t, s in chunk)
        min_samples = args.n_examples if args.always_generate else 0
        body = {"model": args.model, "response_format": schema(ids, args.n_examples, args.slot_specific, min_samples),
                "max_completion_tokens": args.max_completion_tokens or max(400, 110 * args.n_examples) * len(chunk),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        body.update(SAMPLINGS[sampling_for(args)])
        if args.reasoning_effort:
            body["reasoning_effort"] = args.reasoning_effort
        first = ids[0].replace(TARGET_SEP, "-")
        out.append((f"terms-{first}-{len(chunk)}", ids, body))
    return out, len(done)


PRICES = {"gpt-5.1": (1.25, 10.0), "gpt-5-mini": (0.25, 2.0), "gpt-5-nano": (0.05, 0.4)}  # $ / 1M in, out
REJECTS_SAMPLING = ("gpt-5-mini", "gpt-5-nano")  # they reject top_p / penalties (include-list-and-model-choice.md)


def sampling_for(args):
    if args.sampling == "auto":
        return "none" if args.model.startswith(REJECTS_SAMPLING) else "no_penalties"
    return args.sampling


def prices(args):
    base = PRICES.get(args.model, PRICES["gpt-5.1"])
    return args.price_in if args.price_in is not None else base[0], args.price_out if args.price_out is not None else base[1]


def schema(term_ids, n_examples=3, slot_specific=False, min_samples=0):
    """Strict Structured Outputs schema for legacy terms or v4 term-slot targets."""
    if slot_specific:
        sample = {"type": "object", "additionalProperties": False, "required": ["keywords", "sub-biome"],
                  "properties": {
                      "keywords": {"type": "array", "items": {"type": "string"},
                                   "minItems": 5, "maxItems": 8},
                      "sub-biome": {"type": "string"}}}
        target = {"type": "object", "additionalProperties": False,
                  "required": ["sampleable", "reason", "samples"],
                  "properties": {"sampleable": {"type": "boolean"}, "reason": {"type": "string"},
                                 "samples": {"type": "array", "items": sample,
                                             "minItems": min_samples, "maxItems": n_examples}}}
        properties = {t: target for t in term_ids}
    else:
        sample = {"type": "object", "additionalProperties": False, "required": ["keywords", "sub-biome"],
                  "properties": {"keywords": {"type": "string"}, "sub-biome": {"type": "string"}}}
        properties = {t: {"type": "array", "items": sample} for t in term_ids}
    return {"type": "json_schema", "json_schema": {"name": "term_samples", "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": term_ids, "properties": properties}}}


def done_terms(raw):
    done = set()
    if raw and os.path.exists(path(raw)):
        for line in open(path(raw)):
            record = json.loads(line)
            done.update(t for t, s in record["parsed"].items() if s)
            done.update(t for t, m in record.get("sampleability", {}).items() if m.get("sampleable") is False)
    return done


def parse_output(content, term_ids, n_examples):
    """{term_id: [(keywords, sub_biome), ...]} from one response (missing/garbled terms are left out,
    so a rerun retries them)."""
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return {}, {}
    if not isinstance(data, dict):
        return {}, {}
    if any(isinstance(data.get(t), dict) and "sampleable" in data.get(t, {}) for t in term_ids):
        by_id, meta = {}, {}
        for tid in term_ids:
            e = data.get(tid)
            if not isinstance(e, dict) or not isinstance(e.get("sampleable"), bool):
                continue
            sampleable = e["sampleable"]
            reason = str(e.get("reason", "")).strip()
            raw_samples = e.get("samples")
            if not isinstance(raw_samples, list):
                continue
            if not sampleable and not raw_samples:  # v4: a clean abstention, no samples
                by_id[tid] = []
                meta[tid] = {"sampleable": False, "reason": reason}
                continue
            samples = []
            for s in raw_samples:
                if not isinstance(s, dict) or not isinstance(s.get("keywords"), list):
                    continue
                kws = [str(x).strip() for x in s["keywords"] if str(x).strip()]
                sb = str(s.get("sub-biome", "")).strip()
                if 5 <= len(kws) <= 8 and sb:
                    samples.append((", ".join(kws), sb))
            if len(samples) == n_examples:  # v5: also when sampleable is false (the flag is kept, not a drop)
                by_id[tid] = samples
                meta[tid] = {"sampleable": sampleable, "reason": reason}
        return by_id, meta
    if "terms" not in data:  # structured-output format: {term_id: [samples]}
        data = {"terms": [{"term-id": k, "samples": v} for k, v in data.items() if isinstance(v, list)]}
    entries = data.get("terms", [])
    by_id = {}
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            continue
        tid = str(e.get("term-id", "")).strip().replace(":", "_")
        if tid not in term_ids and i < len(term_ids):
            tid = term_ids[i]  # fall back to the input order
        samples = [(str(s.get("keywords", "")).strip(), str(s.get("sub-biome", "")).strip())
                   for s in e.get("samples", []) if isinstance(s, dict) and s.get("keywords")]
        if tid in term_ids and samples:
            by_id[tid] = samples[:n_examples]
    return by_id, {}


ALIGNMENT_STRUCTURAL = {"material", "biome", "environment", "feature", "system", "area", "region", "associated",
                        "body", "part", "sample", "of", "the", "and", "or"}
ALIGNMENT_COMMON = ALIGNMENT_STRUCTURAL | {"water", "soil", "tissue", "fluid"}


def word_roots(text):
    """Simple case/plural normalization; enough for labels such as harbour/harbours and body/bodies."""
    out = set()
    for word in re.findall(r"[a-z0-9]+", str(text).casefold()):
        out.add(word)
        if len(word) > 4 and word.endswith("ies"):
            out.add(word[:-3] + "y")
        elif len(word) > 3 and word.endswith("s"):
            out.add(word[:-1])
    return out


def alignment_words(name):
    words = word_roots(name)
    return words - ALIGNMENT_COMMON or words - ALIGNMENT_STRUCTURAL


def term_names(terms):
    """{term id: [preferred label, synonyms...]}."""
    return {t.term_id: [str(t.label)] + [s for s in str(t.synonyms).split("||") if s]
            for t in terms.itertuples()}


def semantic_errors(parsed, meta, term_ids, names_of):
    """Detect content placed under the wrong structured-output key.

    V5 asks the reason to name the label or a synonym. This field is not embedded, so this adds no retrieval leakage
    but makes key/content shifts observable. We prefer distinctive words ("saliva", "contaminated") and fall back to
    generic label words only for labels such as "soil" and "tissue". Identical complete record sets under different
    targets are also rejected: that is how one pilot's contaminated-water -> mesotrophic-water shift appeared.
    """
    errors = {}
    for key in term_ids:
        if key not in parsed or key not in meta:
            continue
        tid, _ = split_target(key)
        reason = str(meta[key].get("reason", "")).strip()
        alternatives = [alignment_words(name) for name in names_of.get(tid, ())]
        alternatives = [words for words in alternatives if words]
        if alternatives and not any(words & word_roots(reason) for words in alternatives):
            errors[key] = "reason does not mention a distinctive word from label/synonyms: " + \
                "; ".join(names_of[tid])

    signatures = defaultdict(list)
    for key, samples in parsed.items():
        if samples:
            signature = tuple((re.sub(r"\s+", " ", kw.casefold()).strip(),
                               re.sub(r"\s+", " ", sb.casefold()).strip()) for kw, sb in samples)
            signatures[signature].append(key)
    for keys in signatures.values():
        if len(keys) > 1:
            message = "identical complete sample set also assigned to " + ", ".join(keys)
            for key in keys:
                errors[key] = message
    return errors


def remove_semantic_errors(parsed, meta, term_ids, names_of):
    errors = semantic_errors(parsed, meta, term_ids, names_of)
    for key in errors:
        parsed.pop(key, None)
        meta.pop(key, None)
    return errors


def parse(content, term_ids, n_examples):
    """Backward-compatible parsed sample dictionary."""
    return parse_output(content, term_ids, n_examples)[0]


# ----------------------------------------------------------------------------- cost
def count_tokens(text):
    try:
        import tiktoken
        return len(tiktoken.get_encoding("o200k_base").encode(text))
    except Exception:
        return len(text) // 4


def estimate(reqs, args):
    n_in = sum(count_tokens(m["content"]) for _, _, b in reqs for m in b["messages"])
    n_terms = sum(len(ids) for _, ids, _ in reqs)
    n_out = n_terms * (args.n_examples * args.out_tokens_per_example + 20) + len(reqs) * 10
    price_in, price_out = prices(args)
    cost = n_in / 1e6 * price_in + n_out / 1e6 * price_out
    print(f"{len(reqs)} requests for {n_terms} targets: ~{n_in:,} input tokens, ~{n_out:,} output tokens "
          f"(estimated at {args.out_tokens_per_example} per imagined sample; the pilot measures it)")
    if args.reasoning_effort:
        print(f"  NOT included: reasoning tokens (reasoning_effort={args.reasoning_effort}); run a pilot to measure them")
    print(f"estimated cost ${cost:.2f} at ${price_in}/${price_out} per 1M in/out "
          f"(Batch API about half: ${cost / 2:.2f})")


def measured(raw, args):
    rows = [json.loads(line) for line in open(path(raw))] if os.path.exists(path(raw)) else []
    rows = [r for r in rows if r.get("usage")]
    if not rows:
        return
    price_in, price_out = prices(args)
    n_terms = sum(sum(1 for t, s in r["parsed"].items()
                      if s or r.get("sampleability", {}).get(t, {}).get("sampleable") is False) for r in rows)
    n_in = sum(r["usage"]["prompt_tokens"] for r in rows)
    n_out = sum(r["usage"]["completion_tokens"] for r in rows)
    cost = sum((r["usage"]["prompt_tokens"] / 1e6 * price_in + r["usage"]["completion_tokens"] / 1e6 * price_out)
               * (0.5 if r.get("api") == "batch" else 1.0) for r in rows)
    total = total_target_count(args)
    extrapolated = f" -> about ${cost / n_terms * total:.2f} for all {total} targets at this mix" if n_terms else ""
    print(f"measured so far: {n_terms} targets parsed, {n_in:,} in / {n_out:,} out tokens = ${cost:.2f} "
          f"(Batch API requests counted at half price){extrapolated}")


def total_target_count(args):
    if args.term_set == "valid":
        answers = json.load(open(path(args.inputs)))["semantic_graph"]["answers"]
        return sum(len(set(v)) for v in answers.values()) if args.slot_specific else len(set().union(*map(set, answers.values())))
    if args.term_set == "metalog":
        from common import SLOTS, read_tsv
        return len(set(read_tsv(args.samples)[SLOTS].to_numpy().ravel()) - {""})
    return len(load_terms(args.ontology_terms))


# ----------------------------------------------------------------------------- steps
def client_for(args):
    from openai import OpenAI
    return OpenAI(api_key=open(path(args.api_key_path)).read().strip(), base_url=args.base_url, max_retries=8)


def generate(args):
    terms = load_terms(args.ontology_terms)
    names_of = term_names(terms)
    if pending_batches(args) and not args.dry_run:
        sys.exit("batch(es) still pending for this --raw: run batch_collect first, or their terms are paid twice")
    reqs, n_done = requests_for(terms, args)
    print(f"{len(terms)} terms, {n_done} already done")
    if args.dry_run:
        estimate(reqs, args)
        return
    if not reqs:
        measured(args.raw, args)
        return
    client, lock = client_for(args), threading.Lock()
    os.makedirs(os.path.dirname(path(args.raw)) or ".", exist_ok=True)
    drop = set()  # sampling parameters the model rejects (dropped once for all requests)

    def call(req):
        rid, ids, body = req
        for _ in range(3):
            try:
                r = client.chat.completions.create(**{k: v for k, v in body.items() if k not in drop})
                break
            except Exception as e:  # e.g. "Unsupported parameter: 'top_p'"
                bad = [k for k in SAMPLING_KEYS if k in str(e) and k not in drop]
                if not bad:
                    raise
                with lock:
                    drop.update(bad)
                print(f"  model rejected {bad}: retrying without (recorded in the raw file)", flush=True)
        parsed, meta = parse_output(r.choices[0].message.content, ids, args.n_examples)
        errors = remove_semantic_errors(parsed, meta, ids, names_of) if args.always_generate else {}
        record = {"request": rid, "term_ids": ids, "model": r.model, "api": "sync", "sampling": sampling_for(args),
                  "reasoning_effort": args.reasoning_effort,
                  "dropped_params": sorted(drop),
                  "usage": {"prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens},
                  "parsed": {t: parsed.get(t, []) for t in ids},
                  "sampleability": {t: meta[t] for t in ids if t in meta},
                  "semantic_errors": errors,
                  "content": r.choices[0].message.content}
        with lock, open(path(args.raw), "a") as handle:
            handle.write(json.dumps(record) + "\n")
        return len(parsed), len(ids)

    t0, ok, n = time.time(), 0, 0
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for i, (good, total) in enumerate(pool.map(call, reqs), 1):
            ok, n = ok + good, n + total
            if i % 20 == 0 or i == len(reqs):
                print(f"  {i}/{len(reqs)} requests, {ok}/{n} terms parsed ({time.time() - t0:.0f}s)", flush=True)
    measured(args.raw, args)
    if ok < n:
        print(f"{n - ok} terms could not be parsed; rerun the same command to retry them")


def batch_state(args):
    """<raw>.batch.json: {"batches": [{"batch_id", "requests": {custom_id: [term_ids]}, "collected"}]}"""
    f = path(args.raw) + ".batch.json"
    if not os.path.exists(f):
        return f, {"batches": []}
    state = json.load(open(f))
    if "batch_id" in state:  # single-batch format
        state = {"batches": [{"batch_id": state["batch_id"], "requests": state["requests"], "collected": False}]}
    return f, state


def pending_batches(args):
    return [b for b in batch_state(args)[1]["batches"] if not b["collected"]]


def batch_submit(args):
    terms = load_terms(args.ontology_terms)
    pending = pending_batches(args)
    if pending:
        sys.exit(f"{len(pending)} batch(es) not collected yet ({', '.join(b['batch_id'] for b in pending)}): run "
                 f"batch_collect first (a failed / expired / cancelled batch counts as collected once seen)")
    reqs, n_done = requests_for(terms, args)
    print(f"{len(terms)} terms, {n_done} already done")
    if not reqs:
        return
    estimate(reqs, args)
    parts = [reqs[i:i + args.batch_requests] for i in range(0, len(reqs), args.batch_requests)]
    print(f"-> {len(parts)} batch(es) of up to {args.batch_requests} requests")
    if args.dry_run:
        return
    client, (state_file, state) = client_for(args), batch_state(args)
    os.makedirs(os.path.dirname(path(args.raw)) or ".", exist_ok=True)
    for k, part in enumerate(parts):
        batch_input = f"{path(args.raw)}.batch_input_{len(state['batches'])}.jsonl"
        with open(batch_input, "w") as handle:
            for rid, _, body in part:
                handle.write(json.dumps({"custom_id": rid, "method": "POST", "url": "/v1/chat/completions",
                                         "body": body}) + "\n")
        upload = client.files.create(file=open(batch_input, "rb"), purpose="batch")
        batch = client.batches.create(input_file_id=upload.id, endpoint="/v1/chat/completions",
                                      completion_window="24h", metadata={"job": "term_keywords"})
        state["batches"].append({"batch_id": batch.id, "requests": {rid: ids for rid, ids, _ in part},
                                 "sampling": sampling_for(args), "reasoning_effort": args.reasoning_effort,
                                 "semantic_validation": args.always_generate,
                                 "collected": False})
        json.dump(state, open(state_file, "w"))  # saved after every batch, so an interrupted submit is not lost
        print(f"submitted batch {batch.id} ({len(part)} requests, {os.path.getsize(batch_input) / 1e6:.1f} MB)")
    print("run batch_collect with the same --raw to check on them and collect the results")


def batch_records(client, file_id, b, args, names_of):
    """Raw-file records from a batch output (or error) file; failed requests get empty `parsed`."""
    if not file_id:
        return []
    records = []
    for line in client.files.content(file_id).text.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ids = b["requests"].get(r.get("custom_id"))
        if ids is None:
            continue
        response = r.get("response") or {}
        body = response.get("body") or {} if response.get("status_code") == 200 else {}
        choice = (body.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        parsed, meta = parse_output(content, ids, args.n_examples)
        errors = remove_semantic_errors(parsed, meta, ids, names_of) if b.get("semantic_validation") else {}
        u = body.get("usage") or {}
        records.append({"request": r["custom_id"], "term_ids": ids, "model": body.get("model"), "api": "batch",
                        "batch_id": b["batch_id"], "sampling": b.get("sampling"),
                        "reasoning_effort": b.get("reasoning_effort"), "finish_reason": choice.get("finish_reason"),
                        "error": r.get("error") or (None if body else response.get("body")),
                        "usage": {"prompt_tokens": u.get("prompt_tokens", 0),
                                  "completion_tokens": u.get("completion_tokens", 0)},
                        "parsed": {t: parsed.get(t, []) for t in ids},
                        "sampleability": {t: meta[t] for t in ids if t in meta},
                        "semantic_errors": errors, "content": content})
    return records


def batch_collect(args):
    terms = load_terms(args.ontology_terms)
    names_of = term_names(terms)
    state_file, state = batch_state(args)
    if not state["batches"]:
        sys.exit(f"no batch recorded for {args.raw}: run batch_submit first")
    client, waiting = client_for(args), 0
    for b in state["batches"]:
        if b["collected"]:
            continue
        batch = client.batches.retrieve(b["batch_id"])
        c = batch.request_counts
        counts = f"{c.completed} done, {c.failed} failed of {c.total}" if c else ""
        print(f"batch {batch.id}: {batch.status} {counts}")
        if batch.status in ("validating", "in_progress", "finalizing", "cancelling"):
            waiting += 1
            continue
        if batch.status == "failed":  # rejected as a whole (e.g. enqueued-token limit): nothing was run
            for e in (batch.errors.data if batch.errors and batch.errors.data else []):
                print(f"   error: {e.code}: {e.message}")
        records = batch_records(client, batch.output_file_id, b, args, names_of) + \
            batch_records(client, batch.error_file_id, b, args, names_of)
        with open(path(args.raw), "a") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        ok = sum(1 for r in records for t, s in r["parsed"].items()
                 if s or r.get("sampleability", {}).get(t, {}).get("sampleable") is False)
        n = sum(len(ids) for ids in b["requests"].values())
        print(f"   collected {len(records)} responses: {ok}/{n} terms parsed")
        semantic_bad = sum(len(r.get("semantic_errors", {})) for r in records)
        if semantic_bad:
            print(f"   {semantic_bad} semantically misaligned targets rejected; the next submit retries them singly")
        b["collected"] = True
        json.dump(state, open(state_file, "w"))
    measured(args.raw, args)
    if waiting:
        print(f"{waiting} batch(es) still running: rerun batch_collect later")
    else:
        missing = total_target_count(args) - len(done_terms(args.raw))
        print(f"all batches collected; {missing} targets still missing. Retry them with batch_submit (another "
              f"batch) or generate (synchronous), same --raw")


def build(args):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "embeddings"))
    from embed_subbiomes_keywords import clean_text  # the cleaning applied to the sample texts
    terms = load_terms(args.ontology_terms)
    label_of = dict(zip(terms["term_id"], terms["label"]))
    examples, sampleability = {}, {}
    for line in open(path(args.raw)):
        record = json.loads(line)
        for t, samples in record["parsed"].items():
            if samples:
                examples[t] = samples  # the latest successful response wins
        sampleability.update(record.get("sampleability", {}))
    rows, missing = [], 0
    if args.slot_specific or any(TARGET_SEP in t for t in set(examples) | set(sampleability)):
        answers = json.load(open(path(args.inputs)))["semantic_graph"]["answers"]
        by_id = terms.set_index("term_id", drop=False)
        targets = [(t, slot) for slot in SLOT_DESCRIPTION for t in sorted(set(answers[slot])) if t in by_id.index]
    else:
        targets = [(t.term_id, None) for t in terms.itertuples()]
        by_id = terms.set_index("term_id", drop=False)
    # v5: targets judged sampleable=false still have samples. They are written twice: in the plain variants (their
    # samples) and in the gated variants (suffix + "g": their plain label instead), so the evaluation can tell whether
    # demoting them helps. Missing targets and v4 abstentions (no samples) fall back to the label in both.
    gated = any(m.get("sampleable") is False and examples.get(k) for k, m in sampleability.items())
    n_gated = 0
    for tid, slot in targets:
        t = by_id.loc[tid]
        parents = [label_of[p] for p in t.parents.split("||") if p in label_of]
        key = target_key(tid, slot)
        samples = examples.get(key)
        if not samples:  # missing target or v4 abstention: the plain label is the safe fallback
            missing += 1
            samples = [(t.label, t.label)]
        status = (sampleability.get(key) or {}).get("sampleable")
        reason = (sampleability.get(key) or {}).get("reason", "")
        versions = [(args.suffix, samples)]
        if gated:
            demote = status is False and key in examples
            n_gated += demote
            versions.append((args.suffix + "g", [(t.label, t.label)] if demote else samples))
        for suffix, ss in versions:
            x = suffix + (f"_{slot}" if slot else "")
            for kw, sb in ss:
                kw_text = clean_text(kw, True)
                sb_text = clean_text(sb, False) or kw_text
                rows += [(tid, f"llm_kw{x}", kw_text, "both", slot or "", status, reason),
                         (tid, f"llm_kw_sb{x}", kw_text, "kw", slot or "", status, reason),
                         (tid, f"llm_kw_sb{x}", sb_text, "sb", slot or "", status, reason),
                         (tid, f"label_llm_kw_parents{x}", " ".join([t.label, kw_text] + parents), "both",
                          slot or "", status, reason)]
    out = pd.DataFrame(rows, columns=["term_id", "variant", "text", "block", "slot", "sampleable", "reason"])
    os.makedirs(os.path.dirname(path(args.output)) or ".", exist_ok=True)
    out.to_csv(path(args.output), sep="\t", index=False)
    print(f"{len(targets) - missing} targets with LLM examples, {missing} fall back to their label")
    if gated:
        print(f"gated variants ({args.suffix}g): {n_gated} targets judged sampleable=false use their label instead")
    print(out.groupby(["variant", "block"])["text"].agg(rows="size", distinct="nunique",
                                                        median_chars=lambda s: int(s.str.len().median())))
    for tid in SHOWCASE:
        keys = [k for k in examples if split_target(k)[0] == tid]
        for key in keys:
            print(f"\n{tid} {label_of[tid]}:")
            for kw, sb in examples[key]:
                print(f"   {kw}   | sub-biome: {sb}")
    print(f"wrote {args.output}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    for name in ["generate", "batch_submit", "batch_collect", "build"]:
        s = sub.add_parser(name)
        s.add_argument("--ontology_terms", default=DEFAULTS["ontology_terms"])
        s.add_argument("--raw", required=True, help="JSONL of raw responses (resumable)")
        s.add_argument("--n_examples", type=int, default=3, help="Imagined samples per term")
        s.add_argument("--api_key_path", default="~/MicrobeAtlasProject/my_api_key")
        s.add_argument("--base_url", default=None)
        s.add_argument("--model", default="gpt-5.1", help="e.g. gpt-5.1 (production sample keywords) or gpt-5-mini")
        s.add_argument("--price_in", type=float, default=None, help="$ per 1M input tokens (default: by --model)")
        s.add_argument("--price_out", type=float, default=None, help="$ per 1M output tokens (default: by --model)")
        s.add_argument("--inputs", default="~/MicrobeAtlasProject/ontology_mapping/experiments/jev/followups/inputs_semantic.json",
                       help="the semantic slot graph (for --term_set valid and slot-specific build)")
        s.add_argument("--term_set", choices=["all", "metalog", "valid"], default="all")
        s.add_argument("--slot_specific", action="store_true",
                       help="generate one target per valid (term, slot), with abstention and structured keywords")
        s.add_argument("--always_generate", action="store_true",
                       help="v5: require examples even when sampleable=false and validate label/content alignment")
        s.add_argument("--samples", default=DEFAULTS["samples"], help="training set (for --term_set metalog)")
        if name in ("generate", "batch_submit"):
            s.add_argument("--terms_per_request", type=int, default=10)
            s.add_argument("--max_terms", type=int, default=None, help="Stop after this many terms (pilot)")
            s.add_argument("--max_completion_tokens", type=int, default=None, help="Default: 400 per term in the request")
            s.add_argument("--sampling", choices=["auto"] + list(SAMPLINGS), default="auto",
                           help="auto: no_penalties for gpt-5.1, none for gpt-5-mini/nano (they reject them); "
                                "quality: temperature 0.3 (optional v4 ablation; not the recommended default); "
                                "no_penalties: temperature 1.0, top_p 0.75; production: + frequency 0.25, presence 1.5 "
                                "(breaks multi-term JSON, see above); none: send nothing")
            s.add_argument("--reasoning_effort", default=None, choices=["none", "minimal", "low", "medium", "high"],
                           help="not sent by default (gpt-5.1: none; gpt-5-mini: medium). The other chat used low for mini")
            s.add_argument("--out_tokens_per_example", type=int, default=75, help="For the dry-run estimate only")
            s.add_argument("--prompt", default=PROMPT, help="system prompt (term_keywords_prompt_v3.txt: + real style "
                           "examples, --style_examples)")
            s.add_argument("--style_examples", type=int, default=0, help="real extracted records shown as style (v3: 12)")
            s.add_argument("--style_seed", type=int, default=0)
            s.add_argument("--style_keywords", default="~/MicrobeAtlasProject/sidequest/latest/GPT_keywords.txt")
            s.add_argument("--style_sub_biomes", default="~/MicrobeAtlasProject/sidequest/latest/GPT_sub_biomes.txt")
            s.add_argument("--lockbox", default="~/MicrobeAtlasProject/ontology_mapping/experiments/jev/followups/lockbox_studies.tsv")
            s.add_argument("--exclude_pilots", nargs="*", default=[],
                           help="no style example from these walk pilots' studies (the three evaluation sets together "
                                "cover almost every Metalog study, so the default excludes only the lockbox: the 12 "
                                "records are style, shown without label, for every term alike)")
            s.add_argument("--gold_targets", nargs="*", default=None, metavar="JSONL",
                           help="with --slot_specific: only the (term, slot) targets curators use, i.e. the --samples "
                                "labels plus the golds of these JSONL files (the flag alone: Metalog labels only)")
            s.add_argument("--pilot_per_slot", type=int, default=0,
                           help="slot-specific only: deterministic stratified pilot targets per slot")
            s.add_argument("--context_obo", nargs="*", default=DEFAULT_CONTEXT_OBO,
                           help="OBO files supplying comments/provenance notes (v4 quality context)")
        else:
            s.set_defaults(pilot_per_slot=0, context_obo=DEFAULT_CONTEXT_OBO)
        if name == "generate":
            s.add_argument("--workers", type=int, default=8)
        if name in ("generate", "batch_submit"):
            s.add_argument("--dry_run", action="store_true", help="token and cost estimate only, nothing is sent")
        if name == "batch_submit":
            s.add_argument("--batch_requests", type=int, default=2000,
                           help="requests per batch (default: everything in one). If a batch fails with an "
                                "enqueued-token limit, collect it and resubmit with e.g. 300")
        if name == "build":
            s.add_argument("--output", required=True)
            s.add_argument("--suffix", default="", help="appended to the variant names, e.g. _mini, to compare models")
    args = p.parse_args()
    {"generate": generate, "batch_submit": batch_submit, "batch_collect": batch_collect, "build": build}[args.step](args)


if __name__ == "__main__":
    main()
