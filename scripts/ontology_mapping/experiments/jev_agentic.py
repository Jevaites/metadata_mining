#!/usr/bin/env python3
"""Code-managed reasoning state for the Jev ontology walk.

Jev remains responsible only for narrow semantic judgments.  This module turns
its earlier judgments into a compact, explicit navigation memory that later
questions and the final Choice can see.  The memory contains probability bands,
not arithmetic: probability aggregation and the verify-mode truth table stay in
code.

Modes
-----
``history``
    Carry the live hypotheses and prior branch judgments through the walk and
    into the final Choice.

``verify``
    Do the same, and ask one companion Noul for every non-root hypothesis.  A
    hypothesis below 0.3 is rejected; 0.3--0.7 is unsettled; at least 0.7 is
    supported.  If every live hypothesis is rejected, code retains the one with
    the highest fit probability so the search cannot disappear.

The redesigned modes avoid mixing competing paths:

``path``
    Put only judgments from the current path in each branch question.  The
    final Choice is stateless.

``path_final``
    As ``path``, plus symmetric candidate-specific traversal evidence in every
    final option.  It never exposes a global list of favored candidates.

``path_verify``
    As ``path_final``, plus branch-fit Nouls recorded as diagnostic evidence.
    They never prune or alter the search score.
"""
import numpy as np


LEGACY_MODES = ("history", "verify")
PATH_MODES = ("path", "path_final", "path_verify")
MODES = LEGACY_MODES + PATH_MODES
ROOT = "ROOT"


def band(p):
    """Human-readable probability band; thresholds follow TypeSafe's Noul guidance."""
    p = float(p)
    if p >= 0.7:
        return "strongly supported"
    if p < 0.3:
        return "weakly supported"
    return "unsettled"


def _labels(F, route):
    return [F.ctx.label(t) for t in route if t != ROOT]


def active_nodes(nodes, fits):
    """Verify truth table: reject p<.3, but retain the best node if that rejects all."""
    nodes = list(nodes)
    keep = {n for n in nodes if float(fits.get(n, 1.0)) >= 0.3}
    if not keep and nodes:
        keep = {max(nodes, key=lambda n: (float(fits.get(n, 1.0)), str(n)))}
    return keep


def instructions(question, context):
    """Structured Choice instructions that point directly to this path's memory."""
    if not context:
        return question
    if "path_contexts" in context:
        return {
            "question": question,
            "path_local_context": context["path_contexts"],
            "how_to_use_prior_judgments": (
                "The local judgments are fallible results from ancestors of these paths. Choose the current option "
                "that best matches `sample_metadata`, even when that revises a local judgment."
            ),
        }
    return {
        "question": question,
        "ontology_paths_being_refined": context["paths"],
        "how_to_use_prior_judgments": (
            "Use `navigation_memory` as fallible evidence from earlier branch judgments. "
            "Choose the current option that best matches `sample_metadata`, even when that revises an earlier judgment."
        ),
    }


def final_instructions(question, candidate_specific=False):
    """Make the final decision use, but not blindly repeat, the traversal memory."""
    if candidate_specific:
        return {
            "question": question,
            "how_to_use_navigation_evidence": (
                "Each option has a `navigation evidence (fallible)` field constructed in the same way. Treat it as "
                "context, and choose the term that best matches `sample_metadata`."
            ),
        }
    return {
        "question": question,
        "how_to_use_navigation_memory": (
            "Use `navigation_memory` as fallible evidence from the traversal. Make the final choice that best matches "
            "`sample_metadata`; revise the traversal when its earlier judgments conflict with the metadata."
        ),
    }


def fit_question(slot_description, parent_label, paths):
    """Companion Noul for whether a live branch remains compatible with the sample."""
    return {
        "type": "noul",
        "instructions": {
            "question": f"Does the ontology branch ending at '{parent_label}' cover the sample's {slot_description}?",
            "ontology_paths_being_checked": paths,
        },
        "criteria": {
            "true": "The branch is a correct general description of the sample, even if a narrower term is needed.",
            "false": "The branch describes a different environment, body site, or material from this sample.",
        },
    }


class Memory:
    """Compact, deterministic memory assembled from earlier typed answers."""

    def __init__(self, mode, max_observations=8, max_hypotheses=4):
        if mode not in MODES:
            raise ValueError(f"agentic mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.max_observations = max_observations
        self.max_hypotheses = max_hypotheses
        self.observations = []
        self.rejected = []

    @property
    def path_local(self):
        return self.mode in PATH_MODES

    @property
    def asks_fit(self):
        return self.mode in ("verify", "path_verify")

    @property
    def hard_verify(self):
        return self.mode == "verify"

    @property
    def global_state(self):
        return self.mode in LEGACY_MODES

    @property
    def final_global(self):
        return self.mode in LEGACY_MODES

    @property
    def final_evidence(self):
        return self.mode in ("path_final", "path_verify")

    def routes(self, node, entries, F):
        routes = []
        for e in entries:
            if e.node == node:
                labels = _labels(F, e.route)
                if labels not in routes:
                    routes.append(labels)
        return routes or [[F.ctx.label(node)]]

    def context(self, node, entries, F):
        routes = self.routes(node, entries, F)
        if not self.path_local:
            return {"paths": routes}
        contexts = []
        for route in routes:
            prior = []
            for obs in self.observations:
                if any(len(p) < len(route) and route[:len(p)] == p for p in obs["at_ontology_paths"]):
                    prior.append({k: v for k, v in obs.items() if k != "at_ontology_paths"})
            contexts.append({"ontology_path": route, "prior_local_judgments": prior[-self.max_observations:]})
        return {"path_contexts": contexts} if any(x["prior_local_judgments"] for x in contexts) else None

    def _frontier(self, entries, search, F):
        best = {}
        for e in entries:
            labels = _labels(F, e.route)
            key = tuple(labels)
            best[key] = max(best.get(key, -1.0), search.rel(e))
        return [
            {"ontology_path": list(route), "status": "live hypothesis"}
            for route, _ in sorted(best.items(), key=lambda x: (-x[1], x[0]))[:self.max_hypotheses]
        ]

    def state(self, entries, search, F):
        out = {
            "purpose": "Fallible working memory from earlier ontology-navigation judgments.",
            "current_hypotheses": self._frontier(entries, search, F),
            "prior_branch_judgments": self.observations[-self.max_observations:],
        }
        if self.rejected:
            out["rejected_hypotheses"] = self.rejected[-self.max_hypotheses:]
        return out

    def record(self, node, entries, F, options, probabilities, fit=None, rejected=False):
        p = np.asarray(probabilities, float)
        order = np.argsort(-p, kind="stable")
        top = int(order[0])
        obs = {"at_ontology_paths": self.routes(node, entries, F)}
        if self.path_local:
            obs["locally_favored_option"] = options[top][0]
        else:
            obs.update({"favored_option": options[top][0], "support": band(p[top])})
        plausible = [options[int(i)][0] for i in order[1:] if p[int(i)] >= 0.2][:2]
        if plausible:
            obs["other_locally_plausible_options" if self.path_local else "other_plausible_options"] = plausible
        if fit is not None:
            obs["branch_fit"] = band(fit)
        self.observations.append(obs)
        if rejected:
            self.rejected.append({"ontology_paths": obs["at_ontology_paths"],
                                  "reason": "branch-fit judgment was weakly supported"})

    def final_state(self, candidates, search, F):
        seen = search.seen()
        leading = sorted(candidates, key=lambda t: (-seen.get(t, -1.0), F.ctx.label(t), t))[:self.max_hypotheses]
        out = {
            "purpose": "Fallible working memory from the completed ontology traversal.",
            "leading_candidates_from_traversal": [F.ctx.label(t) for t in leading],
            "prior_branch_judgments": self.observations[-self.max_observations:],
        }
        if self.rejected:
            out["rejected_hypotheses"] = self.rejected[-self.max_hypotheses:]
        return out

    def candidate_evidence(self, candidate, search, F):
        """Symmetric structural / Noul evidence for one final option; no Choice support labels."""
        routes = []
        statuses = []
        for e in search.entries.values():
            if candidate not in e.route:
                continue
            i = e.route.index(candidate)
            route = _labels(F, e.route[:i + 1])
            if route not in routes:
                routes.append(route)
            statuses.append("completed candidate" if e.node == candidate and e.done else "visited during traversal")
        evidence = {"ontology_paths": routes or [[F.ctx.label(candidate)]],
                    "status": "completed candidate" if "completed candidate" in statuses else "visited during traversal"}
        fit = []
        for obs in self.observations:
            if "branch_fit" not in obs:
                continue
            if any(any(len(p) <= len(route) and route[:len(p)] == p for route in evidence["ontology_paths"])
                   for p in obs["at_ontology_paths"]):
                fit.append({"at": obs["at_ontology_paths"], "judgment": obs["branch_fit"]})
        if fit:
            evidence["branch_fit_judgments"] = fit[-self.max_observations:]
        return evidence

    def describe_candidate(self, description, candidate, search, F):
        out = dict(description or {})
        out["navigation evidence (fallible)"] = self.candidate_evidence(candidate, search, F)
        return out

    def diagnostics(self):
        return {"mode": self.mode, "observations": len(self.observations),
                "rejected": len(self.rejected),
                "weak_branch_fits": sum(o.get("branch_fit") == "weakly supported" for o in self.observations),
                "memory": self.observations}
