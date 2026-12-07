# Experiments behind the ontology-mapping pipeline

Every design choice of the pipeline was tested by a script in this folder. They use the pipeline's own
sample selection and folds (`common.select_samples`, `common.study_folds`), so their numbers are comparable
with `5_evaluate.py`. Run them from `scripts/ontology_mapping` (e.g. `python experiments/trivial_knn.py ...`);
default paths are those of `~/MicrobeAtlasProject` (`_setup.DEFAULTS`). Outputs go to
`~/MicrobeAtlasProject/ontology_mapping/experiments/` unless stated.

Unless stated: top-1 accuracy, biome / feature / material, keyword + sub-biome embeddings, 5 study-grouped
folds, ≤ 50 samples per study (17.7k samples, 539 studies). Biome excludes human samples (no usable label).

## Index

| § | question | script | answer |
|---|---|---|---|
| 1 | How do all methods compare, robustly? | `5_evaluate.py --fold_seed 0..4`, `summarise_runs.py` (`run_all.sh`) | Trained methods tie within ~1.5 points; zero-shot is far behind |
| 2 | Do hierarchy-aware metrics or coarser labels change the ranking? | `coarsen_labels.py`, `analyses.py` | They lift every method alike; ranking unchanged |
| 3 | Can cheap upgrades make k-NN competitive? | `trivial_knn.py` | Yes: both GPT fields + one vote per study (→ `knn_study`) |
| 4 | Can cheap upgrades make nearest-term retrieval competitive? | `trivial_nearest_term.py` | Only with labels: log label prior + training centroids (→ `prototype`) |
| 5 | What text should represent a term? | `term_text_variants.py`, `term_keywords.py` | Trained methods don't care; plain label is best zero-shot; LLM-imagined samples fail |
| 6 | Does cleaning Metalog help? | `cleaning_effect.py`, `selective_prediction.py` | Not the model; it changes the measurement. Confidence triage works |
| 7 | Does hierarchical back-off (+ reranking) help? | `hierarchical_backoff.py`, `draft_biome_label_map.py` | Back-off: +20–30 % coverage at equal accuracy on biome; the biome label map is the larger gain |
| 7c | Does a real LLM reranker help? | `rerank_pilot.py` | Biome and feature, a little (+2 points overall top-1); material no |
| 7d | Can Jev (TypeSafe) rerank, choose from the whole slot vocabulary, or walk the ontology top-down? | `jev_pilot.py`, `jev_questions.py`, `jev_baselines.py`, `jev_analyses.py`, `jev_followups.py`, `jev_open_topdown.py`, `jev_final_choice.py`, `jev_new_terms.py`, `jev_walk_v2.py`, `jev_papers.py` (+ `curated_top_layer.tsv`, `run_jev_followups.sh`) | Rerank: as good as gpt-4.1-mini, cheaper and faster; gated (30 %) +3 / +2 / +1 points overall on random samples, ungated it hurts feature. Whole vocabulary: far below the prototype; vs our best zero-shot retrieval better on biome / material, worse on feature; as extra candidates only +0–2.4 points over the prototype's next 3. Top-down: worst over the slot trees and the whole open ontology; with a curated top layer on par with open + similar samples for feature, a little under for material, and best so far on gated unseen material (CIs include 0) |
| 8 | Does the atlas back-off hold outside Metalog? | `gold_check_extract.sh`, `gold_check.py`, `gold_check_sets.py` | At the coarse level, yes for animal / soil / water; abstains more out of domain. Set answers: biome 100 % answered (back-off 58 %), a right term in 98 % of the sets but sets are realm choices |
| 9 | Do sister studies leak across folds? | `project_groups.py`, `5_evaluate.py --fold_groups` | A little: ~1.3 biome points |
| 10 | Can we flag samples Metalog does not cover? | `6b_coverage.py`, `coverage_check.py` | Yes (8.5 % of the atlas); within Metalog the probability already holds this signal |
| 11–13 | How are plant / food samples labelled; does keeping PO / FOODON help? | `5_evaluate.py` on old vs new labels | Plant feature +10 points, plant material back-off answers 23 → 49 % |
| 12 | Can we flag blanks and mock communities? | `6c_flag_controls.py` | 13,204 atlas samples; 37 / 40 checked hits are real |
| 14 | Is the sample selection stable? | `common.select_samples` / `study_folds` | Now yes; fold choice still moves biome back-off coverage by ±3 points |
| 15 | How many top-1 “errors” are defensible alternative terms, and how should they be scored? | `acceptable_answers.py` (+ `label_pair_kinds_draft.tsv`) | Many: all rules together +23 / +8 / +6 points micro, +40 / +18 / +16 macro on learnable labels; broader answers need partial credit |
| 16 | Why is macro low, and does class balancing help? | `macro_and_balance.py` | 65 % of feature / material labels come from one study (unlearnable under study folds). Balanced weights: biome +10 macro on learnable labels at no accuracy cost; feature 1/√n weights +6, accuracy unchanged; material: a trade |
| 17 | Is one probability threshold enough? Can zero-shot take over when the model abstains? | `confidence_checks.py` | Yes: margin, runner-up, entropy add ≤ 0.004 AUC. Abstention catches 67–86 % of unseen-label feature / material samples; zero-shot alone gets 11–25 % of them (plain label), so it needs a reranker |
| 18 | Should human samples get a biome label (the obsolete human biome mapped to animal-associated environment)? | `human_biome.py` | No: they are all right (+14 points micro, nothing learned), the prototype loses 9 points on animal samples, and the 90 % back-off threshold gives 82 % on non-human samples. Keep blank, report separately |
| 19 | Questions from the deck review (Oct 2026): label ceiling on near-duplicates, retrieval ablation and slot subsets, feature / material maps, back-off vs answering everything, cap, balancing, encoders, clusters, atlas checks | `deck_review/` (see `deck_review/README.md`) | 61 / 81 / 96 % of errors on near-duplicates are curator disagreements; restricting biome to ENVO biomes makes zero-shot 13× better; a reviewed feature map would add ~3 points; back-off trades exact answers for 3–6× fewer errors |
| 20 | Does the LLM-checked biome label map improve the model? | `draft_biome_label_map.py --llm`, `biome_map_compare.py` | Taken as is, no (−2 points top-1 for linear / knn_study on samples it does not relabel). A reviewed mix (11 LLM choices, 4 own, rest as now) gives +1.3 points for the production prototype and ±0 for the others; to be confirmed by a researcher |
| 21 | When the probability is split between branches, should we answer with several terms? Do better decision rules (conformal sets, expected value) help? | `set_valued.py` | Biome yes: back-off + a 2-term set where it abstains answers 94.5 % instead of 75.7 % at 90 % accuracy, exact unchanged; expected-value single-term decoding +5.6 exact. Feature / material: ≤ 2 points unless a reviewer resolves the set. Reviewer score with d 0.7 keeps more exact single answers than the credit score on every slot; unused ontology terms add ~3 points answered to back-off + set (biome, feature) but not to the reviewer score (feature exact 49 → 6 %). The reviewer score d 0.7 is now the pipeline's set answer (steps 5–6); restricting broad terms gives no more useful answers (§21, 11-12) |
| – | Is step 6 the model of step 5? | `verify_atlas_methods.py` | Identical top-1 for every method and slot |

`run_all.sh` reproduces §1–4 (≈ 1.5–3 h). `_setup.py` holds the shared loading code.

## 1. All methods over 5 fold assignments (raw labels; `summary.txt`)

Mean ± sd over `--fold_seed 0..4`; the difference to `linear` is paired (same test rows), in points.

| method | biome | feature | material | vs linear: mean [min, max] |
|---|---|---|---|---|
| majority | 0.274 ± 0.000 | 0.477 ± 0.000 | 0.448 ± 0.000 | −24.2 / −16.0 / −26.4 |
| retrieval (slot vocabulary) | 0.181 ± 0.011 | 0.393 ± 0.007 | 0.251 ± 0.002 | −33.6 / −24.4 / −46.0 |
| retrieval_open (all terms) | 0.050 ± 0.000 | 0.141 ± 0.000 | 0.095 ± 0.000 | −46.6 / −49.7 / −61.7 |
| retrieval_prior | 0.475 ± 0.006 | 0.596 ± 0.003 | 0.677 ± 0.004 | −4.1 / −4.2 / −3.5 |
| knn | 0.492 ± 0.009 | 0.616 ± 0.005 | 0.682 ± 0.007 | −2.4 / −2.2 / −2.9 |
| **knn_study** | 0.524 ± 0.008 | 0.639 ± 0.004 | 0.696 ± 0.003 | +0.8 [−0.3, +1.9] / +0.2 / −1.6 |
| linear | 0.516 ± 0.003 | 0.637 ± 0.003 | 0.711 ± 0.006 | — |
| hybrid | 0.514 ± 0.006 | 0.646 ± 0.003 | 0.714 ± 0.005 | −0.3 / +0.8 [+0.2, +1.3] / +0.3 |
| hybrid_open | 0.510 ± 0.005 | 0.646 ± 0.003 | 0.718 ± 0.006 | −0.7 / +0.9 / +0.7 |
| **prototype** | 0.507 ± 0.004 | 0.636 ± 0.003 | 0.723 ± 0.003 | −1.0 / −0.1 / +1.1 [+0.6, +1.5] |
| prototype_open | 0.505 ± 0.002 | 0.634 ± 0.004 | 0.724 ± 0.003 | −1.2 / −0.3 / +1.2 |
| label_reg | 0.530 ± 0.006 | 0.637 ± 0.003 | 0.726 ± 0.006 | +1.4 [+0.6, +2.7] / −0.1 / +1.5 |

With the cleaned labels and the biome label map (fold seed 0, `cv_backoff`): knn_study 0.682 / 0.630 /
0.706, linear 0.671 / 0.624 / 0.713, prototype 0.653 / 0.627 / 0.726, label_reg 0.670 / 0.623 / 0.730.
The `hybrid` weight and the `prototype_open` bonus were tuned on this same CV (slightly optimistic).

## 2. Label processing (fold seed 0, raw labels)

| method | exact | near-synonym (cos ≥ 0.8) | gold or ancestor | coarser labels (≥ 100 samples, retrained) |
|---|---|---|---|---|
| retrieval | 0.183 / 0.389 / 0.251 | 0.223 / 0.413 / 0.266 | 0.195 / 0.396 / 0.266 | 0.366 / 0.571 / 0.404 |
| knn_study | 0.511 / 0.634 / 0.693 | 0.535 / 0.652 / 0.704 | 0.614 / 0.656 / 0.727 | 0.558 / 0.666 / 0.736 |
| linear | 0.514 / 0.634 / 0.708 | 0.532 / 0.646 / 0.730 | 0.622 / 0.652 / 0.748 | 0.564 / 0.653 / 0.742 |
| prototype | 0.509 / 0.639 / 0.723 | 0.525 / 0.657 / 0.734 | 0.609 / 0.650 / 0.752 | 0.560 / 0.661 / 0.747 |
| label_reg | 0.525 / 0.636 / 0.727 | 0.555 / 0.653 / 0.741 | 0.629 / 0.647 / 0.762 | 0.569 / 0.663 / 0.751 |

Coarser labels: biome 95 → 43, feature 202 → 85, material 179 → 50 labels. Every trained method gains
similarly, so the ranking does not change. `analyses.py` also measures the **label ceiling**: for samples
whose nearest neighbour *from another study* is a near-duplicate (cosine ≥ 0.9), the two share the label
55 / 81 / 89 % of the time (raw labels), and the model is right about as often on them.

## 3. k-NN ladder (`trivial_knn.py`, fold seed 0, nested CV)

Each row adds one idea; hyper-parameters are tuned by 3 inner study-grouped folds.

| row | biome | feature | material |
|---|---|---|---|
| A kNN-25 majority, keywords only | 0.462 | 0.590 | 0.648 |
| B + keywords & sub-biome | 0.477 | 0.609 | 0.672 |
| C + tuned k and similarity weights | 0.485 | 0.614 | 0.676 |
| D + one vote per study | 0.481 | 0.640 | 0.701 |
| E + class-prior correction | 0.481 | 0.638 | 0.701 |
| F/G/H/I centring / whitening / hubness (CSLS) / Wilson editing | 0.466–0.501 | 0.614–0.634 | 0.665–0.709 |
| J kNN-50, one vote per study, in an LDA space | 0.520 | 0.639 | 0.692 |
| ridge (reference) | 0.514 | 0.634 | 0.708 |

B (use both GPT fields) and D (one vote per study) matter; the standard retrieval tricks move ±1–2 points
without a direction. Nested tuning is noisy on biome (it picks k from 5 to 100), so `knn_study` uses fixed
k = 50, unweighted votes (0.511 / 0.634 / 0.693 on the same folds).

## 4. Nearest-term ladder (`trivial_nearest_term.py`, fold seed 0, nested CV)

| row | uses labels? | biome | feature | material |
|---|---|---|---|---|
| N-A keywords → nearest slot term | no | 0.259 | 0.453 | 0.106 |
| N-B sub-biome as the query | no | 0.101 | 0.151 | **0.317** |
| N-C keywords + sub-biome | no | 0.183 | 0.389 | 0.251 |
| N-D + centring ("modality gap") | no | 0.152 | 0.193 | 0.296 |
| N-F + log label frequency (→ `retrieval_prior`) | counts | 0.484 | 0.610 | 0.682 |
| N-G + blend with training centroids (→ `prototype`) | yes | 0.509 | 0.640 | 0.718 |
| N-P nearest centroid only | yes | 0.435 | 0.584 | 0.634 |
| N-H `label_reg` | yes | 0.525 | 0.636 | 0.727 |
| N-O1 open vocabulary (all terms), keywords | no | 0.049 | 0.161 | 0.063 |

Without labels nothing helps except a short query for material. The label counts are the big step
(+23 / +16 / +58 points). **Unseen-term bonus** for `prototype_open` (overall / unseen-label top-1): 0 →
0.506 / 0.000, 0.638 / 0.000, 0.723 / 0.000; 0.5 → 0.462 / 0.057, 0.628 / 0.055, **0.733 / 0.114**. Only
material gains; tuned on the same CV.

## 5. Term text (`term_text_variants.py`, `term_keywords.py`; fold seeds 0–4)

| method | `label` | `label_syn` (current) | `label_syn_def` | `label_syn_parents` | LLM-imagined samples (`llm_kw_sb`) |
|---|---|---|---|---|---|
| retrieval, slot vocabulary | 0.204 / 0.419 / 0.442 | 0.181 / 0.393 / 0.251 | 0.176 / 0.264 / 0.189 | 0.138 / 0.493 / 0.172 | 0.318 / 0.246 / 0.455 |
| retrieval_open, unseen labels | **0.143 / 0.122 / 0.213** | 0.134 / 0.101 / 0.186 | – | – | 0.017 / 0.106 / 0.127 |
| prototype | 0.503 / 0.640 / 0.720 | 0.507 / 0.636 / 0.723 | 0.504 / 0.638 / 0.724 | 0.502 / 0.637 / 0.720 | 0.502 / 0.631 / 0.723 |
| label_reg | 0.531 / 0.636 / 0.723 | 0.530 / 0.637 / 0.726 | 0.538 / 0.638 / 0.719 | 0.541 / 0.638 / 0.718 | 0.519 / 0.634 / 0.725 |

Trained methods move ±1 point. Zero-shot swings mostly on one decision (*fecal material* vs *intestine
environment*, 45–48 % of feature / material labels): the synonyms of *fecal material* ("droppings; frass;
pellet") pull it away from human-gut keywords. The plain label is the best zero-shot text; LLM-written sample
descriptions of every term ($17.50) make thousands of rare terms compete with real samples and fail.

## 6. Cleaning Metalog (`cleaning_effect.py`, `selective_prediction.py`; linear, fold seeds 0–2)

- **Training on cleaner data changes nothing** (all arms within ±1 point, CIs include 0); perturbed samples
  carry rare real labels and stay.
- **Evaluation does change**: by group of test sample, gold 0.521 / 0.642 / 0.734, perturbed + degraded
  0.361 / 0.312 / 0.430, unreviewed audit hits 0.254 / 0.190 / 0.395. Report gold-set numbers.
- **A detector** (logistic regression on the vectors) separates artificial samples with AUC 0.82; it scores
  the never-seen audit hits like Metalog-flagged samples (0.42 vs 0.38, gold 0.08).
- **Confidence triage**: keeping the 50 % most confident predictions gives 0.75 / 0.94 / 0.97 accuracy.

## 7. Hierarchical back-off and simulated reranking (`hierarchical_backoff.py`; prototype, 3 fold seeds)

| slot | top-1 | 80 % target: back-off / flat coverage | 90 %: back-off / flat | 95 %: back-off / flat |
|---|---|---|---|---|
| biome (raw labels) | 0.508 | **0.72** / 0.52 | 0.45 / 0.34 | not reached / 0.27 |
| biome (label map) | 0.650 | – | **0.76** / 0.46 | **0.66** / – |
| feature | 0.635 | 0.78 / 0.77 | 0.60 / 0.59 | 0.49 / 0.50 |
| material | 0.722 | 0.94 / 0.93 | **0.79** / 0.72 | **0.68** / 0.56 |

"Flat" = answer the top-1 or abstain. Back-off pays where labels nest (biome, material). A simulated
reranker (accuracy 0.85 inside the top-5, AUROC 0.85, on the 30 % least confident) adds +9 / +4 / +2
top-1 points; reranking everything *lowers* feature and material. The **biome label map**
(`draft_biome_label_map.py`: 54 non-biome terms used as biomes → an ENVO biome by cross-study kNN votes, a
biome-only prototype and label similarity) lifts top-1 on samples it did *not* relabel by +4.9 points (all 3
seeds +4.5 to +5.2): part of the overall gain is by construction, this part is not.

Checking the map (2026-10-27). `draft_biome_label_map.py` now also writes `flags` per term: *disagree*
(kNN and model top choices differ, 25 of 54 terms), *knn_close* / *model_close* (top-2 within 15 points,
20 / 18), *weak* (the proposal's branch gets < 50 % in both, 4) and *study_split* (4): for a term used by
several studies (10 terms), the same rules are run on each study's samples (`per_study` column) and the flag
is set when a study with ≥ 3 samples lands outside the term-level proposal's branch, e.g. *wastewater
treatment plant* → anthropogenic terrestrial biome for three sludge studies but *freshwater river biome* for
Lekunberri_2018 (river water up- and downstream of a plant). 32 terms carry at least one flag. The flags
miss semantic oddities (troposphere → urban biome with kNN 100 %, model 94 %), so `--llm` asks an LLM to
choose among the candidates (kNN top 2, model top 2, 3 closest biome names, one broader option and, for a
multi-study term, each study's own statistical choice, with ENVO definitions; one prompt per term; evidence = study codes, Metalog feature / material labels and sample texts, *without* the
statistics, so agreement is an independent check) and, for multi-study terms, whether one biome fits every
study (per study it may also answer "none fits" and name another biome). Agreement → `confirmed`; anything
else → `review`; per-study answers become rows with a
`study_code`, which `2b_clean_metalog.py --label_map` applies to that study only. `--llm dry_run` writes
the prompts without an API call; `--llm run` caches answers (`<output>.llm.jsonl`, resumable). Without
`--llm` the script gives the same to_id, status and evidence as `clean/biome_label_map.tsv`.

## 7c. LLM reranker pilot (`rerank_pilot.py`; 500 gated samples per slot)

| slot | gold in candidates | base right when gold offered | gpt-4.1-mini v2 | gpt-5.1 v2 |
|---|---|---|---|---|
| biome | 81 % | 0.41 | 0.44 | 0.44 |
| feature | 48 % | 0.46 | 0.60 | 0.62 |
| material | 51 % | **0.69** | 0.52 | 0.46 |

LLM confidence is badly over-confident (AUROC 0.55–0.61); fusing it requires recalibration (T2 = 1.7–15).
With recalibrated fusion and back-off, at ~80 % answered: biome strict accuracy 0.743 → 0.789, feature
0.281 → 0.390, material no gain. A manual review of 47 "more specific than Metalog" answers found 68 % stated
in the metadata and 6 % wrong, so the strict metric understates the LLM. Top-5 + broader terms is the
candidate set used by step 7.

## 7d. Jev pilot (`jev_pilot.py`, `jev_questions.py`; the same 1,500 gated samples as 7c, top-5 + ancestors)

Results (jev-1.14.0, 2026-10-29, $1.4 in all; project doc `claude/jev-pilot-results.md`), exact top-1 on the gated
samples, biome / feature / material:

| decision | exact | Δ vs base (95 % CI) | confidence AUROC |
|---|---|---|---|
| base (prototype) | 0.334 / 0.218 / 0.356 | – | 0.49 / 0.73 / 0.68 |
| gpt-4.1-mini (same candidates) | 0.390 / 0.296 / 0.274 | +0.06 / **+0.08** / **−0.08** | 0.57 / 0.57 / 0.65 |
| `jev_rerank` | **0.404 / 0.300 / 0.304** | +0.07 / **+0.08** / −0.05 | 0.57 / 0.63 / 0.67 |
| `jev_fits` | 0.268 / 0.244 / 0.256 | −0.07 / +0.03 / **−0.10** | 0.59 / 0.44 / 0.47 |
| `jev_vocab` (zero-shot, ~40–200 terms) | 0.272 / 0.252 / 0.294 | −0.06 / +0.03 / −0.06 | 0.55 / 0.63 / 0.60 |
| `topdown_lca` / `topdown_root` | 0.22 / 0.17 / 0.21 and 0.23 / 0.15 / 0.19 | all ≤ 0 | 0.53–0.70 |

Jev − gpt-4.1-mini (paired): +0.01 / +0.00 / +0.03, all within noise; fused with the base (`rerank_pilot.py vote`)
0.412 / 0.292 / 0.368, and adding GPT brings nothing. Jev's probabilities are as over-confident as GPT's (top
probability 0.98 → 36–48 % right): recalibrate before fusion. The whole-vocabulary Choice holds gold in its top 3 for
40 / 15 / 11 % of the samples whose gold the prototype did not offer (candidate recall +6 / +7 / +5 points). Top-down
leaves gold's branch in 42–76 % of reachable samples, mostly at the first decision. `check_order`: no first-option
bias, but 10–33 % of picks change when the option order is reversed.

**Fair baselines for the whole-vocabulary Choice** (`jev_baselines.py`, no API): our own models scored over exactly
Jev's vocabulary, trained on every other study (leave-one-study-out), same samples. Biome / feature / material:

| source | exact | recall@3 | candidates (0.848 / 0.504 / 0.540) + its 3 best new terms |
|---|---|---|---|
| prototype | **0.336** / 0.218 / **0.350** | **0.718** / 0.402 / 0.484 | 0.894 / 0.544 / 0.564 |
| retrieval_prior | 0.234 / 0.158 / 0.248 | 0.620 / 0.372 / 0.432 | 0.878 / 0.530 / 0.552 |
| retrieval (zero-shot) | 0.174 / 0.190 / 0.168 | 0.362 / 0.314 / 0.364 | 0.890 / 0.570 / 0.574 |
| Jev vocabulary Choice (zero-shot) | 0.272 / **0.252** / 0.294 | 0.664 / **0.436** / **0.500** | **0.916 / 0.590 / 0.596** |

Jev's 3 new terms raise candidate recall more than any other source's: vs the prototype's next 3 +2.2 (−0.2…+5.7) /
+4.6 (+0.4…+8.7) / +3.2 (+0.6…+6.1) points; vs zero-shot retrieval +2.6 / +2.0 / +2.2. The samples were gated on
the prototype's own low confidence, which biases these numbers against prototype-like models.

**All-samples pilot** (`jev/pilot_all_k5anc.jsonl`: 500 random out-of-fold samples per slot, not gated, built with
`rerank_pilot.py build --gate 1.0 --add_ancestors`; outputs in `jev/all/`; $1.2). Exact top-1, biome / feature /
material:

| decision | exact | Δ vs base (95 % CI) | confidence AUROC |
|---|---|---|---|
| base (prototype) | **0.644 / 0.634 / 0.700** | – | **0.80 / 0.92 / 0.87** |
| `jev_rerank`, every sample | 0.630 / 0.514 / 0.696 | −0.01 / **−0.12** / −0.00 | 0.66 / 0.68 / 0.86 |
| `jev_rerank` on the 30 % least confident only | 0.676 / 0.658 / 0.710 | +0.03 (−0.01…+0.07) / **+0.02 (+0.01…+0.04)** / +0.01 | – |
| `jev_vocab` (zero-shot) | 0.516 / 0.316 / 0.666 | **−0.13 / −0.32** / −0.03 | 0.64 / 0.57 / 0.87 |
| `jev_fits` | 0.440 / 0.538 / 0.622 | all < 0 | 0.69 / 0.63 / 0.60 |
| `topdown_lca` / `topdown_root` | 0.434 / 0.286 / 0.630 and 0.406 / 0.230 / 0.612 | all < 0 | 0.46–0.85 |
| retrieval (zero-shot, ours, centred; `jev_baselines.py`) | 0.342 / 0.156 / 0.292 | – | – |
| retrieval (zero-shot, uncentred plain label: our best) | 0.398 / 0.398 / 0.436 | – | – |

- Reranking pays only where the prototype is unsure (lowest 30 %: base 0.33 / 0.16 / 0.35 → Jev 0.44 / 0.24 / 0.38);
  reranking everything hurts feature. Gate on the prototype's confidence: it ranks errors far better than Jev's.
- Top-down is not only a hard-sample failure: on random samples it still trails the whole-vocabulary Choice on every
  slot. Feature walks leave gold's branch at the first decision in 90–92 % of their wrong-branch cases (abstract
  ENVO / UBERON top level: environmental system vs anatomical entity both hold host terms).
- Candidates (0.932 / 0.762 / 0.818) + 3 new terms: prototype's next 3 0.968 / 0.798 / 0.836, zero-shot retrieval
  0.960 / 0.802 / 0.844, Jev 0.970 / 0.818 / 0.860. Jev's extra over the prototype +0.2 / +2.0 / +2.4 points, over
  retrieval +1.0 / +1.6 / +1.6: small on random samples, for a question that is half the request's tokens.


Jev (TypeSafe's "System One" model) answers typed questions: a Choice returns a probability per option (≤ 255
options), a Noul the probability that a statement is true; $0.042 per 1M input tokens, output free. The design follows
TypeSafe's cookbooks (project doc `claude/jev-cookbook-refactor.md`) and its integration skill (`typesafe-ai`).

**Requests.** `flat`: one request per sample (parallel questions over the same state, answered in isolation):
a Choice over the whole slot vocabulary (every term used in the slot by another study: 37–42 biome, ~200 feature,
~180 material; the form of "the whole ontology in the input" that fits: ENVO + UBERON exceed 64k tokens and 255
options), a Choice over the prototype's candidates (exactly those GPT saw, in GPT's order), and one Noul per
candidate ("does this term describe the sample?"). `topdown`: beam 3 down the slot's part of the ontology, one
request per level, one Choice per open node ("Which of these terms covers …?" over its children + "X itself"),
from the common ancestor of the base top-3 (`--start lca`) or from the top (`--start root`).

**Decisions in code** (recomputed by `score` from the stored answers, so thresholds change without new calls):

| decision | rule |
|---|---|
| `jev_vocab` | top term of the vocabulary Choice; also "rescue": gold in Jev's top 3 when the prototype did not offer it |
| `jev_rerank` | top candidate of the rerank Choice; none when no candidate's Noul reaches 0.3 (Choice says which, Nouls say whether: skill-suggestion cookbook) |
| `jev_fits` | Nouls alone: the most specific candidate ≥ 0.7, else the highest if > 0.3, else none |
| `topdown_lca` / `topdown_root` | best finished path; back-off on the distribution over finished paths |

**Wording** is all in `jev_questions.py`: state = the sample's metadata as named fields; plain questions anchored to
the curators' choice, with no "prefer the general term" rule (how specific the answer is, is the back-off's job).
**Cache**: every request goes through a request-keyed cache (`jev_cache.jsonl` next to the output: key, exact
payload, answers), so reruns replay, crashed runs resume for free and lca / root share node calls.
**Option order**: one order per question (the rerank in GPT's order); `check_order` measures the first-option bias
(documented for jev-1.13; we use 1.14) on a few samples, and `--orders 2` averages two orders if it is real.

Vocabulary (`prepare`): labels of the training set (with the 2026-10-01 biome map, as the pilot) used by at least
one *other* study. Gold is in it for 92 / 66 / 66 % of the pilot samples (the rest are labels only their own study
uses: unseen labels, which only a coarser answer can get right). Slot trees: biome 94 nodes (depth 8), feature 412
(depth 11), material 355 (depth 12).

Dry run (`--fake`, o200k token estimate) for the 1,500 samples: flat $0.56, topdown lca $0.16, topdown root $0.24
(top-down paths will differ with the real model). Needs `pip install typesafe-sdk==0.7.5` (Python ≥ 3.10; it
upgrades pydantic to ≥ 2.12, which openai 1.93 accepts) and the API key in `~/MicrobeAtlasProject/jev_api_key_lab`
(the lab-funded key, default from 2026-12; `jev_api_key` before), or `$TYPESAFE_API_KEY` if that file is missing.

```bash
cd scripts/ontology_mapping
X=~/MicrobeAtlasProject/ontology_mapping/experiments/rerank; J=~/MicrobeAtlasProject/ontology_mapping/experiments/jev
python3 experiments/jev_pilot.py prepare --pilot $X/pilot_k5anc.jsonl \
    --label_map ~/MicrobeAtlasProject/metalog/clean/previous_2026-10-01/biome_label_map.tsv --output $J/inputs.json
python3 experiments/jev_pilot.py check_order --pilot $X/pilot_k5anc.jsonl --inputs $J/inputs.json --cache $J/jev_cache.jsonl --limit 30
python3 experiments/jev_pilot.py run --arm flat --pilot $X/pilot_k5anc.jsonl --inputs $J/inputs.json --output $J/flat.jsonl --limit 10   # smoke test
python3 experiments/jev_pilot.py run --arm flat --pilot $X/pilot_k5anc.jsonl --inputs $J/inputs.json --output $J/flat.jsonl
python3 experiments/jev_pilot.py run --arm topdown --start lca --pilot $X/pilot_k5anc.jsonl --inputs $J/inputs.json --output $J/topdown_lca.jsonl
python3 experiments/jev_pilot.py run --arm topdown --start root --pilot $X/pilot_k5anc.jsonl --inputs $J/inputs.json --output $J/topdown_root.jsonl
python3 experiments/jev_pilot.py score --pilot $X/pilot_k5anc.jsonl --inputs $J/inputs.json --responses $J/flat.jsonl $J/topdown_*.jsonl \
    --reference gpt-4.1-mini=$X/resp_k5anc_gpt-4.1-mini.jsonl --output $J/score.json
python3 experiments/rerank_pilot.py vote --pilot $X/pilot_k5anc.jsonl --responses $J/flat.jsonl $X/resp_k5anc_gpt-4.1-mini.jsonl
```

`score` reports per decision, paired on the samples every arm answered: top-1 exact / coarser / too specific /
other / none, r (exact when gold is offered), confidence AUROC, back-off at ~80 % / ~60 % answered
(`hierarchy.Closure`), Δ exact vs base with a study-bootstrap 95 % interval, recall and rescue (vocab), gold
reachability and questions per sample (top-down), cost. `rerank_pilot.py vote` now pads candidate sets of different
sizes (top-5 + ancestors), which it could not combine before. Tests: `tests/test_jev_pilot.py` (17, incl. the request
shape through the real `typesafe-sdk` client on a mock transport).

**Follow-up analyses** (`jev_analyses.py <block>`, no API; every other number in `claude/jev-pilot-results.md` and the
write-up "Jev for ontology mapping"): `confidence` (AUROC of Jev's signals, calibration), `tokens` (token share per
question kind), `vs_gpt` (paired Jev − gpt-4.1-mini), `gate` (gain by gate size, accuracy by confidence band, selection
effect), `zero_shot` (embedding retrieval vs Jev over the same vocabulary), `topdown` (where walks leave gold's branch,
gold among the beam's paths), `ontology_size` (terms and tokens of one question per term set), `open_retrieval` (gold in
the top k of retrieval over all of ENVO + UBERON). `all` runs every block on both sample sets.

**Follow-up experiments** (`jev_followups.py`; inputs built in `jev/followups/`; run and scored by `bash experiments/run_jev_followups.sh`, results in `jev/followups/results/`; run 2026-11-03, Jev $3.85 for 13 runs of 1,500 slot-samples, gpt-4.1-mini $2.53 for 3):

| question | inputs | run (Jev) | score |
|---|---|---|---|
| Jev vs gpt-5.1 on exactly the same top-5 candidates | `rerank/pilot.jsonl` | `--questions rerank fits` | `compare` with the round-2 GPT files |
| Does reranking turn the extra candidates into right answers? | `{gated,random}_plus_{jev_vocab,prototype,retrieval}3.jsonl` (prototype candidates + 3 new terms per source) | `--questions rerank fits`; gpt-4.1-mini on the gated files | `compare`, also gated at 30 % |
| A second pass over Jev's own top 3 / 5 with the reranker's descriptions | `{gated,random}_jevtop{3,5}.jsonl` | `--questions rerank fits` | `compare` against Jev's whole-vocabulary top 1 |
| Retrieve, then choose over the whole ontology (biome: ENVO biome branch + Metalog conventions; feature / material: retrieval top 255 of ENVO + UBERON) | `{gated,random}_open.jsonl` + `inputs_{gated,random}_open.json` | `--questions rerank` | `score_open` (all / unseen / seen labels); `jev_analyses.py open_hybrid` |

Results (exact top-1, biome / feature / material, 500 samples per slot; 95 % CIs from the study bootstrap):

| same top-5 candidates, gated samples | biome | feature | material |
|---|---|---|---|
| prototype | 0.334 | 0.218 | 0.356 |
| Jev rerank | 0.398 | 0.286 | 0.284 |
| gpt-5.1 (round 2) | 0.358 | 0.294 | 0.234 |
| gpt-4.1-mini (round 2) | 0.356 | 0.288 | 0.268 |
| Jev − gpt-5.1 | +0.040 (−0.031, 0.109) | −0.008 (−0.040, 0.021) | **+0.050 (0.013, 0.087)** |

| augmented candidates, gated samples | gold offered | Jev | gpt-4.1-mini |
|---|---|---|---|
| top 5 + ancestors | 0.848 / 0.504 / 0.540 | 0.404 / 0.300 / 0.304 | 0.390 / 0.296 / 0.274 |
| + 3 from Jev's vocabulary Choice | 0.916 / 0.590 / 0.596 | 0.378 / 0.302 / 0.326 | 0.354 / 0.270 / 0.246 |
| + 3 more prototype candidates | 0.894 / 0.544 / 0.564 | 0.388 / 0.288 / 0.302 | 0.414 / 0.298 / 0.274 |
| + 3 from retrieval | 0.890 / 0.570 / 0.574 | 0.380 / 0.304 / 0.310 | 0.378 / 0.284 / 0.280 |

Random samples, Jev on the prototype's 30 % least-confident: 0.676 / 0.658 / 0.710 with the plain candidates,
0.646–0.660 / 0.660–0.666 / 0.710–0.724 with the augmented ones (prototype 0.644 / 0.634 / 0.700); on all samples
the augmented candidates lower Jev further (feature 0.514 → 0.428–0.478). The extra terms raise recall by 2–9
points but the rerankers pick the new wrong terms about as often as the new right ones: no source helps.

| second pass over Jev's own candidates | gated | random |
|---|---|---|
| Jev whole-vocabulary Choice, top 1 | 0.272 / 0.252 / 0.294 | 0.516 / 0.316 / 0.666 |
| rerank of its top 3 | 0.348 / 0.276 / 0.316 | 0.568 / 0.346 / 0.688 |
| rerank of its top 5 | 0.358 / 0.282 / 0.318 | 0.564 / 0.380 / 0.690 |
| Nouls only (most specific "fits"), top 5 | 0.240 / 0.226 / 0.262 | 0.420 / 0.274 / 0.612 |
| prototype | 0.334 / 0.218 / 0.356 | 0.644 / 0.634 / 0.700 |

The second pass gains +5 to +9 / +2 to +6 / +2 points over the vocabulary Choice (significant for biome and random
feature) for about $0.1 per 1,500 slot-samples; its descriptions carry example samples from other studies, so it is
not zero-shot. It stays well below the prototype on random samples and below Jev reranking the prototype's
candidates on gated ones.

The same second pass by GPT (`run_jev_followups.sh gpt_pass2`, $4.3; exact, GPT − Jev paired):

| | gated | random |
|---|---|---|
| Jev | 0.358 / 0.282 / 0.318 | 0.564 / 0.380 / 0.690 |
| gpt-4.1-mini | 0.348 / 0.240 / 0.252 (−1.0 / **−4.2** / **−6.6**) | 0.628 / 0.420 / 0.640 (**+6.4** / +4.0 / **−5.0**) |
| gpt-5.1 | 0.300 / 0.244 / 0.224 (−5.8 / −3.8 / **−9.4**) | 0.590 / 0.400 / 0.654 (+2.6 / +2.0 / −3.6) |

No consistent winner: Jev is better on the hard samples and on material (GPT picks a too-specific material 8–13 % of
the time vs Jev's 5–7 %), gpt-4.1-mini on random biome and feature; gpt-5.1 is never better than gpt-4.1-mini. All
stay below the prototype on random samples.

| retrieve, then choose | gated, all | gated, unseen labels | random, all | random, unseen labels |
|---|---|---|---|---|
| n (biome / feature / material) | 500 each | 38 / 168 / 170 | 500 each | 12 / 79 / 53 |
| prototype | 0.334 / 0.218 / 0.356 | 0 / 0 / 0 | 0.644 / 0.634 / 0.700 | 0 / 0 / 0 |
| Jev, Metalog vocabulary | 0.272 / 0.252 / 0.294 | 0 / 0 / 0 | 0.516 / 0.316 / 0.666 | 0 / 0 / 0 |
| open Choice | 0.232 / 0.222 / 0.292 | 0.184 / 0.202 / 0.241 | 0.466 / 0.140 / 0.554 | 0.333 / 0.165 / 0.358 |

The open Choice is the only method that ever gets an unseen label right, but on seen labels it loses Metalog's
conventions (random feature: 218 of 430 errors are gut samples whose *intestine environment* becomes *fecal
material*, *feces* or *fecal environment*). Used only where it picks a term outside the training vocabulary with
probability ≥ 0.9, it changes the prototype by +0.6 / −2.2 / +1.8 points (gated) and +0.4 / −2.2 / −0.4 (random);
a perfect unseen-label detector would give +1.4 / +6.8 / +8.2 and +0.8 / +2.6 / +3.8.

Which samples should get the open pick, by signals outside the open Choice (`jev_analyses.py open_detector`;
coverage = held-out similarity from `6b_coverage.py`, known for 403 / 403 / 394 of the gated samples): the
prototype's low confidence works for feature and material, the coverage flag only for material, nothing for biome.

| rule (gated set; random set) | feature | material | biome |
|---|---|---|---|
| prototype confidence in its lowest 20 % | +2.5 (0.0…+5.4); +1.0 (−1.0…+3.1) | **+4.6 (+1.1…+8.5)**; +2.2 (−1.6…+5.6) | −5.0; −2.6 |
| prototype confidence in its lowest 30 % | **+3.2 (+0.5…+6.5)**; +1.8 (−1.6…+5.0) | +3.6 (−1.3…+8.5); +1.6 (−3.1…+5.8) | −8.7; −3.2 |
| coverage < 0.611 (the flag) | −0.2; −0.6 | +2.0 (−1.0…+5.2); **+1.8 (+0.2…+3.8)** | +0.5; −1.2 |

Where the confidence rule fires on feature / material, 59–78 % (gated) and 23–70 % (random) of the labels are unseen; the
open pick is right 10–40 % of the time there, the prototype 2–35 %.

Retrieve-then-choose with similar samples (`run_jev_followups.sh open_similar`, $1.42): the 5 most similar labelled
samples of other studies (≤ 2 per study, 300 characters each) and the term the curators assigned them in the state,
their terms added to the options (`jev_followups.py open --similar 5`); analysis `jev_analyses.py open_examples`.

| exact top-1 | gated, all | gated, unseen | random, all | random, unseen |
|---|---|---|---|---|
| prototype | 0.334 / 0.218 / 0.356 | 0 / 0 / 0 | 0.644 / 0.634 / 0.700 | 0 / 0 / 0 |
| Jev rerank of the prototype's candidates | 0.404 / 0.300 / 0.304 | 0 / 0 / 0 | 0.630 / 0.514 / 0.696 | 0 / 0 / 0 |
| open Choice | 0.232 / 0.222 / 0.292 | 0.184 / 0.202 / 0.241 | 0.466 / 0.140 / 0.554 | 0.333 / 0.165 / 0.358 |
| open Choice + similar samples | 0.406 / 0.248 / 0.332 | 0.184 / 0.179 / 0.282 | 0.676 / 0.570 / 0.706 | 0.333 / 0.177 / 0.283 |
| vote of the same 5 samples (no Jev) | 0.432 / 0.250 / 0.262 | 0 / 0 / 0 | 0.652 / 0.636 / 0.668 | 0 / 0 / 0 |

- The examples fix the conventions: +17 / +3 / +4 points (gated), +21 / +43 / +15 (random) over the plain open
  Choice; *intestine environment → fecal material* errors drop from 114 to 13. Overall it now matches the prototype
  (random: +3.2 / −6.4 / +0.6).
- The gain is the neighbours' labels: Jev picks one of the examples' terms 43–89 % of the time, is right 46–87 % of
  the time when gold is among them and 12–25 % when not; a plain majority vote of the same 5 samples does as well
  (with examples − vote: −2.6 / −0.2 / +7.0 gated, +2.4 / **−6.6** / +3.8 random). Random material: 11 % of samples
  get gold among the options only through the examples.
- Labels no other study used: unchanged (examples cannot carry them): −2.4 / +4.1 (feature / material, gated),
  +1.3 / −7.5 (random, n 79 / 53).
- Triggered on the prototype's least-confident samples it is as good as Jev reranking the prototype's candidates
  (random, lowest 30 %: 0.678 / 0.646 / 0.724 vs 0.676 / 0.658 / 0.710), and it can return a new label. Gain over the
  prototype (gated): feature lowest 30 % **+4.7 (+0.7…+9.5)**, material lowest 20 % **+4.8 (+1.2…+9.0)**; biome
  no longer loses (−1.5 to +0.2). When it and the reranker agree, the pick is right 42–84 % of the time, against
  15–43 % when they differ.

Top-down width and how wrong the answers are (`jev_analyses.py topdown_width`, `acceptable`; no API calls). The lca
start is the common ancestor of the prototype's top 3 candidate terms. Gold reachable from it: gated 0.84 / 0.63 /
0.63, random 0.94 / 0.83 / 0.89; from the root 0.92 / 0.66 / 0.66 and 0.98 / 0.84 / 0.89 (feature / material are
capped by labels no other study used), so a wider start only helps biome. Where gold is lost (random, lca; replayed
from the stored answers): not reachable 6 / 17 / 11 %, pruned from the beam 21 / 28 / 13 % (69–87 % of those at
rank 4–5, so a beam of 5 would have kept them at that step), finished but not ranked first 30 / 26 / 13 %, exact
43 / 29 / 63 %. Wrong answers sorted with acceptable_answers.py's rules (random; exact / broader / narrower /
equivalent / facet / wrong):

| | biome | feature | material |
|---|---|---|---|
| prototype | 0.64 / 0.11 / 0.12 / 0.01 / 0 / **0.11** | 0.63 / 0.01 / 0.01 / 0.05 / 0.03 / **0.27** | 0.70 / 0.04 / 0.03 / 0.02 / 0.01 / **0.20** |
| top-down lca | 0.43 / 0.02 / 0.24 / 0 / 0 / **0.31** | 0.29 / 0.00 / 0.02 / 0.03 / 0.01 / **0.65** | 0.63 / 0.01 / 0.11 / 0.03 / 0.01 / **0.21** |
| open + similar samples | 0.68 / 0.06 / 0.12 / 0.01 / 0 / **0.13** | 0.57 / 0.00 / 0.02 / 0.02 / 0.04 / **0.35** | 0.71 / 0.02 / 0.05 / 0.03 / 0.02 / **0.17** |

Top-down's errors lean to "narrower" (it walks to a leaf: biome 24 %, material 11 %, rarely broader), so its
acceptable share is 0.69 / 0.35 / 0.79 vs the prototype's 0.89 / 0.73 / 0.80; feature errors stay mostly plain wrong.
"Narrower" assumes the extra detail is right; the co-labels are not fold-restricted (a ceiling).

Second pass over the top 5 of retrieve-then-choose with similar samples (`run_jev_followups.sh pass2_open`, $0.66;
`jev_followups.py pass2`; analysis `jev_analyses.py open_pass2`). The similar samples stay in the state; each option
with its definition and, for "examples", the most similar labelled sample of another study carrying it (none for a
term no study used), or none at all. Exact top-1, first pick → second pass with / without examples:

| | gated, all | gated, unseen labels | random, all | random, unseen labels |
|---|---|---|---|---|
| biome | 0.406 → 0.438 / 0.438 | 0.184 → 0.158 / 0.158 | 0.676 → 0.658 / 0.662 | 0.333 → 0.167 / 0.167 |
| feature | 0.248 → 0.262 / 0.236 | 0.179 → 0.131 / 0.113 | 0.570 → **0.632** / 0.596 | 0.177 → **0.101** / **0.101** |
| material | 0.332 → 0.312 / 0.318 | 0.282 → **0.188** / **0.194** | 0.706 → 0.698 / 0.716 | 0.283 → **0.189** / 0.226 |

The second pass trades labels no study used for seen ones: −5 to −9 points on unseen labels (significant for gated
material and random feature / material), −1 to +9 on seen labels (random feature with examples +8.8, significant).
Net: gated biome +3.2 (0.438, the best gated biome so far; +10.4 over the prototype), random feature +6.2 (= the
prototype's 0.634), the rest ±2. Without examples the loss on unseen labels is the same, so it is not the missing
examples; with fewer options Jev follows the similar samples' terms more. Keeping the first pick whenever it is a term
no study used and the second pass otherwise loses the gains too (−1.6 to +2.0): the gains are exactly the samples
whose first pick was a new term. On the prototype's 30 % least-confident random samples: ±1.4. The Nouls alone (fits)
are worse everywhere. Not worth adding for unseen labels.

Top-down over open vocabularies (`jev_open_topdown.py`, `run_jev_followups.sh topdown_open`, $6.7 for both sets;
results below). The slot trees above only hold labels other studies used, so they never reach an
unseen label. Trees: biome = the ENVO biome branch only (128 terms; holds gold for 0.92 gated / 0.72 random, all
unseen gold); feature / material = the whole open ontology (every ENVO + UBERON term under the 11 meaningful roots,
17,870 terms), or a restricted but open "climb-M" vocabulary (from each label the slot uses in other studies, climb
to the broadest ancestors with <= M terms below them; the walk starts with a Choice among those nodes). Starts: root,
the common ancestor of the prototype's top 3, or of retrieve-then-choose-with-similar-samples' top 5. Nodes with more
than 255 children (organ part 347, regional part of brain 305; organ part holds the gold of ~5 % of gated feature /
material samples) are split: two Choices of ~174 children each in the level's request, then a final Choice among each
half's top 3 and "X itself" (one more request; `--wide trim` keeps the 255 children closest to the sample by
retrieval instead). A level's questions are split into requests of <= 60k tokens.
Heuristics checked first (gold inside the vocabulary, LOSO; gated / random, unseen labels):

| vocabulary | feature: start nodes, terms, unseen gold inside | material: start nodes, terms, unseen gold inside |
|---|---|---|
| whole open ontology | 11, 17.9k, 0.93 / 0.96 | 11, 17.9k, 0.99 / 1.00 |
| depth-2 cover of the slot labels | 87, 16.4k, 0.75 | 64, —, 0.91 |
| climb-300 | 56, 6.1k, 0.84 / 0.82 | 58, 6.1k, 0.72 / 0.64 |
| climb-1000 | 28, 9.3k, 0.89 / 0.91 | 34, 11.8k, 0.86 / 0.74 |
| climb from the sample's top 5 (+ prototype's top 5), M = 1000 | 4, 1.8k, 0.76 / 0.80 | 3–4, 1.5–2.1k, 0.85 / 0.79 |

A fixed depth restricts little (ENVO is flat and multi-parent: 282 terms sit directly under a root). In the open
ontology the common ancestor of 3–5 candidates is usually the root for feature (they span several roots), so the lca
starts mostly equal the root start; for biome (branch) it restricts to ~55 terms and keeps unseen gold 0.87 (prototype
top 3) / 1.00 (open top 5). Tests: `tests/test_jev_open_topdown.py` (10).

Results (exact top-1; `results/score_topdown_open_{gated,random}.json`). Unseen labels (gated n 38 / 168 / 170,
random 12 / 79 / 53):

| | gated biome / feature / material | random biome / feature / material |
|---|---|---|
| open Choice (retrieve-then-choose) | 0.18 / **0.20** / 0.24 | 0.33 / 0.17 / **0.36** |
| open + similar samples | 0.18 / 0.18 / **0.28** | 0.33 / **0.18** / 0.28 |
| top-down, root | 0.26 / 0.04 / 0.17 | **0.50** / 0.04 / 0.21 |
| top-down, lca of open+similar top 5 | **0.29** / 0.04 / 0.18 | **0.50** / 0.04 / 0.21 |
| top-down, lca of prototype top 3 | 0.16 / 0.06 / 0.20 | 0.25 / 0.06 / 0.21 |
| top-down, climb-1000 | — / 0.07 / 0.14 | — / 0.10 / 0.25 |
| top-down, climb-300 | — / 0.04 / 0.19 | — / 0.01 / 0.23 |

All samples: biome 0.23–0.26 (gated and random) vs open + similar 0.41 / 0.68; feature 0.12–0.22 / 0.19–0.42 vs
0.25 / 0.57; material 0.20–0.23 / 0.57–0.59 vs 0.33 / 0.71. Top-down over open vocabularies is only the best method
for unseen biome labels (+8 to +17 points over the open Choices, CIs include 0 at these n; +26 to +50 over the
prototype, significant). For feature it is 6–17 points under the open Choices on unseen labels (significant for the
whole ontology), for material 4–15 under. Why:
- the biome branch misses gold for 8 % (gated) / 28 % (random) of samples (Metalog biome labels outside it), and the
  walk ends too specific (narrower than gold 29–32 % of biome samples, 13–19 % of material);
- the abstract upper levels: gold of unseen feature labels is under a node asked at level 2 / 3 / 4 for 70 / 41 /
  18–21 % of samples (seen material 98 / 86 / 70 %); e.g. lakes, bays and rivers sit under "astronomical body part",
  where Jev rarely goes;
- gold finished on the beam but not picked: 3–29 %.
The lca starts change little for feature / material (the root for 77–88 % of samples with the open top 5); the
prototype's top 3 lowers reach. Climb-M vocabularies help seen labels (random feature climb-300 0.50 vs 0.21 for the
whole ontology) and cost unseen ones. Using top-down's pick only when it is a label no other study used, else open +
similar, loses on all samples (biome gated 0.34 vs 0.41). Split nodes (organ part) were reached by 1–2 % of samples.

Curated top layer (`run_jev_followups.sh topdown_curated`, $1.9 for both sets; results after the table below). A best-effort prototype
for experts to correct: `experiments/curated_top_layer.tsv` (one row per anchor term: slot, group, category, their
descriptions, anchor id and label). Feature: 7 groups / 31 categories (host body site, plant-associated, aquatic,
terrestrial, built and engineered, atmosphere, "material named as the local environment"); material: 6 groups /
21 categories (host-derived, soil / sediment / rock, water and liquids, biological and organic, air and human-made,
"habitat used as the material"). The walk: groups → categories (virtual nodes, described by their description and
their children) → anchor terms → the ontology below them. `--links isa` follows is_a only; `--links both` also
part_of (ENVO BFO:0000050, UBERON part_of from uberon-basic.obo; `jev_open_topdown.py add_links` writes them into the
inputs file): UBERON's body-site paths (digestive system > colon > colonic mucosa) exist only through part_of. Also
run: the whole ontology with `--links both`. Built with all Metalog labels in view, so the coverage below is optimistic
for unseen labels (unseen pilot golds inside the tree, gated / random):

| tree | feature: terms, unseen golds inside | material: terms, unseen golds inside | options on the way to unseen gold (median) |
|---|---|---|---|
| whole open ontology (is_a) | 17.9k, 0.93 / 0.96 | 17.9k, 0.99 / 1.00 | 90 / 95 |
| curated, is_a | 4.1k, 0.87 / 0.85 | 4.5k, 0.71 / 0.66 | 23 / 22 |
| curated, is_a + part_of | 15.3k, 0.96 / 0.97 | 15.0k, 1.00 / 1.00 | 26 / 37 |

Results (exact top-1, root start; `results/score_topdown_open_{gated,random}.json`):

| | gated feature / material, unseen | random feature / material, unseen | gated feature / material, all | random feature / material, all |
|---|---|---|---|---|
| prototype | 0 / 0 | 0 / 0 | 0.22 / **0.36** | **0.63** / 0.70 |
| open Choice | **0.20** / 0.24 | 0.17 / **0.36** | 0.22 / 0.29 | 0.14 / 0.55 |
| open + similar samples | 0.18 / 0.28 | **0.18** / 0.28 | **0.25** / 0.33 | 0.57 / **0.71** |
| top-down, whole ontology, is_a | 0.04 / 0.17 | 0.04 / 0.21 | 0.13 / 0.20 | 0.19 / 0.57 |
| top-down, whole ontology, is_a + part_of | 0.02 / 0.16 | 0.00 / 0.19 | 0.11 / 0.18 | 0.12 / 0.58 |
| top-down, curated, is_a | 0.10 / 0.31 | 0.10 / 0.26 | **0.25** / 0.31 | 0.62 / 0.62 |
| top-down, curated, is_a + part_of | 0.09 / **0.32** | 0.09 / 0.28 | 0.21 / 0.31 | 0.61 / 0.62 |

- The curated top layer fixes the first steps: gold stays under the chosen group for 95–99 % of samples (whole
  ontology: 70 % at level 2 for unseen feature labels). Top-down goes from far behind to on par with retrieve-then-
  choose + similar samples on all samples for feature (random 0.62 vs 0.57, seen labels 0.72 vs 0.64, +7.4
  significant; gated 0.25 vs 0.25), a little under for material (0.31 vs 0.33, 0.62 vs 0.71).
- Unseen labels: material is the best so far on gated (0.31–0.32 vs 0.28 / 0.24; CIs include 0) and between the two
  open Choices on random (0.26–0.28 vs 0.28 / 0.36); feature doubles (0.04 → 0.09–0.10) but stays under the open
  Choices (0.17–0.20).
- part_of: more gold inside the tree (unseen material 0.66–0.71 → 1.00) but no more exact answers, and slightly worse
  on the whole ontology and on gated feature: more paths are more competing options.
- Where it now loses: at the category and below (gold still under an asked node at levels 3 / 4: unseen 0.71–0.91 /
  0.52–0.77); errors are often near misses (building → room, oropharynx → respiratory tract, brackish water
  environment → coast) or the "material named as the local environment" group pulling places towards materials
  (marsh → shallow marine sediment). Too specific: material 13–20 %.

Final Choice over the walk's candidates (`jev_final_choice.py`, `run_jev_followups.sh final_choice`, ~$0.8 for both
sets and both states, $0.97 spent; results below). The walk's pick is the most probable finished path (a product of edge
probabilities), and the right label often ends a path but loses (gold finished on a path: gated 0.44 / 0.46 / 0.53 vs
exact 0.23 / 0.25 / 0.31). One more Choice, "which term would curators assign", over every term the walk offered and
kept in its trace (finished terms, the nodes it passed through, the runners-up at each asked node; walk score = path
probability, kept down to 0.001, at most 20), with no walk score shown. Four arms as four questions in one request per
sample (paired, the state paid once): the walk's candidates; + each option's broader terms in the ontology (one is_a
chain, most general first; LORex: paths matter most); + retrieve-then-choose with similar samples' top 5; both.
States: the metadata only (as in the walk), and + the 5 similar labelled samples. Biome walks the biome branch,
feature / material the curated top layer (is_a). Gold among the candidates (walk / + retrieve-then-choose top 5):
gated 0.78 / 0.92, 0.62 / 0.76, 0.66 / 0.77; random 0.67 / 0.97, 0.81 / 0.89, 0.86 / 0.91 (walk exact: gated 0.23 /
0.25 / 0.31, random 0.23 / 0.62 / 0.62). Scored against the walk, retrieve-then-choose + similar and the prototype
with the relation classes of `jev_analyses.py acceptable` (now `make_classifier`), on all and unseen-label samples.
Tests: `tests/test_jev_final_choice.py` (5).

Results (exact top-1; `results/score_final_{gated,random}.json`; gated biome / feature / material | random):

| | all samples | unseen labels |
|---|---|---|
| walk (biome branch; curated) | 0.23 / 0.25 / 0.31 \| 0.23 / 0.62 / 0.62 | 0.26 / 0.10 / 0.31 \| 0.50 / 0.10 / 0.26 |
| final, + similar samples, walk + broader terms | 0.38 / **0.30** / 0.35 \| 0.42 / **0.66** / 0.71 | 0.16 / 0.10 / 0.26 \| 0.33 / 0.04 / 0.19 |
| final, + similar samples, + RtC top 5 + broader terms | 0.42 / 0.27 / 0.35 \| 0.66 / 0.62 / **0.73** | 0.18 / 0.13 / 0.25 \| 0.25 / 0.09 / 0.19 |
| final, + similar samples, + RtC top 5 (no broader terms) | **0.44** / 0.26 / 0.33 \| 0.66 / 0.60 / 0.71 | 0.16 / 0.14 / 0.23 \| 0.25 / 0.09 / 0.23 |
| retrieve-then-choose + similar samples | 0.41 / 0.25 / 0.33 \| **0.68** / 0.57 / 0.71 | 0.18 / 0.18 / 0.28 \| 0.33 / 0.18 / 0.28 |
| prototype | 0.33 / 0.22 / **0.36** \| 0.64 / 0.63 / 0.70 | 0 / 0 / 0 \| 0 / 0 / 0 |

- Similar samples in the state are required: without them the final Choice loses to the walk on random feature /
  material (feature + RtC top 5: 0.12; 270 picks broken), picking natural terms over Metalog's conventions (gut
  samples: feces, lower digestive tract, digestive system instead of intestine environment; feces for fecal material).
- With them it beats the walk on all samples (+15 to +43 biome, +4 to +5 feature, +3 to +11 material; significant
  except gated feature / material) and gives the best numbers so far for gated biome (+RtC top 5: 0.436 vs 0.406,
  +3.0 [+0.4, +5.5]), random feature (0.656; vs RtC + similar +8.6 [+3.9, +13.2], vs prototype +2.2) and random
  material (0.726, n.s. vs 0.706 / 0.700); gated feature ties Jev rerank (0.298 vs 0.300).
- Unseen labels: no gain, mostly losses (gated material 0.31 → 0.25–0.26): with curator examples in view Jev moves
  to labels other studies used. Keeping the walk's pick when it is a term no other study used restores unseen
  accuracy but gives back part (biome, material) or all (feature) of the overall gain.
- Broader terms help without similar samples (random material +6, gated unseen material +7) and are about neutral
  with them. The RtC top 5 is needed for biome (gold among candidates 0.67–0.78 → 0.92–0.97), neutral or slightly
  negative for feature, a small plus for material.

Labels no other study used (`jev_new_terms.py`, `run_jev_followups.sh new_terms`, ~$0.9; results pending). On
unseen-label samples the gold is often written in the metadata (feature 37–39 %, material 26–36 %; "sea grass bed",
"pond soil", "wood", but also field names and places: "tissue", "inlet"), and nearly all of the walk's unseen feature
hits come from those samples (0.23 vs 0.01). New candidates = walk candidates + retrieve-then-choose top 20 + terms
written in the metadata (longest match of a label or synonym), minus every term another study uses: ~22 per sample,
gold among them on unseen samples 0.72–0.80 (feature / material) and 0.83–1.00 (biome). Two Choices per request:
`new` (new terms only: accuracy if a detector were perfect) and `mix` (+ the final Choice's pick when it is a seen term:
seen vs new decided by Jev); states plain / + similar samples. Without API (existing runs): "the walk's or RtC's pick
if it is a new term written in the metadata, else the final Choice" lifts unseen feature / material by +5 to +10
points (gated 0.10 → 0.18, 0.26 → 0.31; random 0.04 → 0.14, 0.19 → 0.26) at 0 to −5 points overall.
Tests: `tests/test_jev_new_terms.py` (4).

Walk v2: which change to the walk helps (`jev_walk_v2.py`, `jev_papers.py`, `run_jev_followups.sh walk_v2` then
`walk_v2_loo`, claude/jev-walk-v2-design.md; results pending). Eleven switchable changes on the stored walks (biome
branch; curated top layer; root start): sample side `full_text` (the uncut cleaned record: 20 / 33 % of gated / random
samples were cut at 1,200 characters; max ~6k) and `paper` (one gpt-5.1 summary per study of its PMC full text, else
PubMed abstract, from Metalog's pmid / doi: 368 of 483 pilot studies, 73 % of samples); ontology side `full_terms`
(whole definitions, 15 % of ENVO / UBERON terms were cut at 220 characters, and every synonym, 21 % had more than 3)
and `parents` (each option's is_a chain and other direct parents); structure and traversal `part_of` (is_a + part_of
links for feature / material), `average` (running average of relative step scores instead of a product), `merge` (one
entry per term in the DAG: 19-20 % of curated feature / material nodes have several parents in the tree, and 43-73 %
of golds sit at or under one; biome branch 1-3 %), `bestfirst` (one shared frontier over all levels, 3 expansions
per round, run to 3x today's mean questions, 6 / 10 / 10, and scored at 1x / 2x / 3x from the same run: rounds never
depend on the budget), `calibration` (3 best-scored terms from other branches / levels in every question; their
probability updates their score and lets them back in), `lookahead` (the 3 narrower terms closest to the sample by
retrieval, shown) and `shortcuts` (the 3 deeper terms closest to the sample, selectable: level skipping). The right
term needs 4+ questions from the root for 55 / 71 % of feature and 36 / 22 % of material samples (gated / random; up
to 8), which is why today's budget could hold the best-first walk back. Every arm also asks a final Choice over its candidates (<= 30,
finished first) twice: with the 5 similar samples in the state (Metalog's conventions) and without (discovery: similar
samples pull unseen-label samples to familiar labels). `score` reports exact (both modes), IC credit, macro by label,
selection accuracy when gold is among the candidates, accuracy-coverage curves of the back-off (neither the walk's
average score nor the final Choice's probabilities are calibrated), and the subsets unseen / seen labels (per label
for unseen), with a paper, gold under a multi-parent term, gold 4+ questions deep; a sample in both sets counts once
when pooled (46 rows overlap). Primary comparisons, fixed before the run and Holm-adjusted (6): per slot, full at 3x
- base on final exact (all samples) and on final exact without similar samples (unseen labels); the rest is
exploratory. Arms: base, full, +X (add-one), -X (leave-one-out). `base` replays the stored walks from the cache
(checked: all 13,089 walk requests replay and give the stored traces and terminals, both sets). Stage 1 (base, full,
add-ones; ~$23 of Jev from fake dry runs + ~$10-15 of gpt-5.1) shows full@1x / 2x / 3x; stage 2 runs the leave-one-out
arms at the budget where full stops improving (LOO_MULT: ~$28 at 1x, ~$48 at 2x, ~$70 at 3x for both sets).
Lockbox (`jev_walk_v2.py lockbox`, frozen 2026-12-01 before any v2 result: `followups/lockbox_studies.tsv`): the 69
Metalog studies whose project group no Jev / rerank pilot touched (478 of 547 groups are used), 2,806 samples (736
biome, 2,718 feature / material labelled), mostly human gut cohorts (Poyet_2019_BIOML 563); only base and the
pre-registered configuration run there, capped per study as in training. Caveat: these studies were in the training
set of the prototype's CV and in view when the curated top layer was built. After a Codex review: late evidence for a
DAG term (second parent, calibration observation) is now pushed down to what was already expanded below it, and
nodes passed without a question no longer raise the average score.
Unseen-label set, the default of `run_jev_followups.sh walk_v2` (the pilots' unseen labels are too few: 10 / 70 / 70
studies, intervals of 7-9 points): `jev_walk_v2.py build_unseen` holds out every label used by <= 4 project groups in
the development view (26 biome, 173 feature, 156 material labels; a rule fixed before any result) and takes every
Metalog sample with such a label outside the lockbox, <= 3 per label-study pair: 101 / 700 / 582 samples, 38 / 249 /
211 label-study pairs from 32 / 194 / 138 studies (about half are labels of one project group). A held-out label stays
an ontology term (tree, options, look-ahead, shortcuts, final candidates); only Metalog's use of it is removed: no
similar sample carries it and Jev's "narrower terms include" lists no longer favour it (`run --holdout`).
Development view (every build, run and score): the lockbox studies are out of everything sample-derived (similar-sample
pools, the label usage behind Jev's vocabulary lists and the held-out rule), and a sample's whole project group, not
only its study, is left out of its examples and lists (checked on the VM build: 0 lockbox samples, 0 held-out labels
among 6,915 examples). With it, the pilots' base walk no longer replays entirely from the stored walks (their
vocabulary lists change); `run --lockbox '' --project_groups ''` still replays them exactly (engine check).
Score: unit = label-study pair, clusters = project groups; subsets: labels of one project group vs 2-4, gold a curated
anchor or not (the curated layer was built with every label in view: the non-anchor part is the clean measurement).
Primary family (Holm, 6): per slot, full@3x - base on final exact without and with similar samples, macro by label
(each held-out label counts once, clusters = labels), always printed beside full@1x - base (the same system at today's
budget). Costs (fake dry runs): stage 1 ~$11 of Jev + ~$5-8 of gpt-5.1, stage 2 ~$14 / $28 / $41 at 1x / 2x / 3x.
`WALK_SETS="gated random"` runs the pilots (all labels; similar samples recomputed in the development view).
Confirmation, once, at the end (`LOCKBOX_ARM=<frozen arm> walk_v2_lockbox`): `build_lockbox` (430 lockbox samples, <= 3
per pair, the same held-out labels; 34 unseen-label pairs, so it confirms overall and convention effects, hardly
unseen-label ones), base and the frozen arm only (`run --confirm`; any other run refuses lockbox samples), ~$2.
Nothing is paid twice: every output records the content hashes of its inputs and of the code that writes the
questions, `run` skips an arm only when they all match, Jev answers are cached per request, papers per study, and the
build steps are skipped when their files exist.
Semantic slot graph as the top layer (2026-12-01; `semantic_slot_graph.py`, `semantic_slot_graph.md`): the old trees
(biome branch; curated feature / material layer) can be replaced by the compiled slot graph: answer eligibility from
`semantic_slot_slices.tsv` (is_a only; slice roots are navigation nodes, not answers), navigation from
`semantic_top_layer.tsv` (virtual groups and categories, rewritten for a top-down walk: names and descriptions true of
everything below the anchors, no nested anchors, grab-bag anchors split; every Metalog feature / biome label under a
named category; fallbacks enter at the unclaimed remainder first), part_of
followed below the UBERON / PO anatomy roots whatever `--links` says. `jev_walk_v2.py semantic_inputs` writes
`inputs_semantic.json` (no embeddings: the stored inputs + graph + term text + part_of; prints the audit); the walk
selects the semantic tree for every slot when the inputs hold a graph (the `part_of` arm then only changes option text).
FOODON: four fermented-food terms are provisionally allowed in material and **need human review** (see the .md).
Scoring on golds valid for the slot: `score --slot_graph inputs_semantic.json` adds the subsets "valid for the slot",
"not valid for the slot" and "unseen labels, valid for the slot", and scores the primary family on the valid golds
(a gold in the wrong slot, e.g. a material used as a feature, has no right answer in the slot's tree; it is a
cleaning question). On the unseen-label set: biome 95 / 101, feature 516 / 700, material 297 / 582 samples are valid.
The old curated feature tree held 82 % of the valid feature golds (semantic 100 %) and 91 % of the invalid ones
(material 99 % / 37 %). Before stage 1:
`run_jev_followups.sh walk_v2_layers` runs base over both layers on the unseen-label set (~$0.45 + ~$0.60 of Jev, fake
dry runs) and `compare_layers` reports, on the same samples and per validity subset, gold in tree / scored / among
candidates, walk / final / final plain exact, IC credit, questions and cost, with differences macro by label (label
bootstrap) and by pair (project-group bootstrap). The unseen set's `retrieved` lists cover ENVO / UBERON only (no PO /
FOODON): look-ahead and shortcuts on the semantic layer cannot point at those until `build_unseen` retrieves over the
graph's answers (base uses neither).
First comparison (base, unseen-label set, first semantic version; `claude/semantic-layer-comparison-results.md`):
feature +0.069 (coverage only), material −0.101, biome 0; most material losses are the layer pulling the walk to
UBERON / PO while Metalog labels ENVO "... material" terms. Hence `run --slot_guidance` (a run option, not an arm; in
the run fingerprint only when on): the state gets `labelling_convention` (material: use ENVO's "... material" terms
for host and plant substances, UBERON / PO only when ENVO has none; `jev_questions.GUIDANCE`) and every walk and final
question ends "Follow `labelling_convention`". Material is scored with `final exact or twin` (the same substance named
by the other ontology counts: Metalog uses urine and mucus from UBERON, fecal / saliva / CSF material from ENVO), also
in the primary family. `walk_v2_layers` now runs old, semantic and semantic + guidance and compares the three.
Layer comparison on all three sets (`claude/semantic-layer-comparison-results.md`): feature +0.095 / +0.069 / +0.113
(unseen / gated / random, all significant), material +0.03 / +0.02 / +0.04, biome +0.01 / +0.06 / +0.02; slot
guidance 0 / −0.02 / −0.06. Decision (2026-12-02): every walk v2 stage (walk_v2, walk_v2_loo, walk_v2_lockbox and
their scores) uses the semantic layer (`$SEM` = `followups/inputs_semantic.json`, made by `semantic_inputs` when
missing) and scores with `--slot_graph`; no slot guidance. The layer comparison keeps the old layer's base runs as
`<set>old_v2_base.jsonl`, so `<set>_v2_base.jsonl` is stage 1's (semantic) base. With the semantic inputs, the score's
"curated anchor" subsets refer to the semantic layer's anchors.

Embedding-induced DAG traversal (`jev_induced_dag.py`, 2026-12-07): for each sample and slot, take the first raw
embedding-retrieval K results, discard terms that are not valid answers for the slot, and retain every semantic-root
to-candidate path. This is a DAG restriction, not a tree reconstruction: every `is_a` / traversal `part_of` parent
and virtual navigation path is preserved. The graph is constructed without the gold. In the default `retrieved`
policy only retrieved terms can be final answers and their ancestors are navigation-only; the `closure` ablation
also makes valid ancestors answerable. `jev_walk_v2.py run --induced_k biome=50 feature=1000 material=1000
--induced_answers retrieved` uses it, records graph diagnostics per sample, and otherwise runs the unchanged base
search and final Choices. `run_jev_followups.sh walk_v2_induced` compares retrieved K=1000, retrieved K=2000 and
closure K=1000 with the stored full-graph semantic base, then `jev_induced_dag.py --score` reports label-project-pair
macro hit@1/2/3, candidate coverage, walk exact, questions, cost, and project-group bootstrap intervals.

Offline audit on the valid-slot unseen-label samples (unit = label-project pair; output
`followups/results/induced_dag_audit_unseen.json`): biome K=50 has 1.000 retrieval recall. Feature retrieval / ancestor
closure recall is .902 / .943 at K=1000 and .947 / .975 at K=2000; material is .929 / .978 and .956 / .981.
At K=1000, the median retained graph is 842 nodes for feature (full 17,177) and 355 for material (full 3,060).
K=2000 raises the offline ceiling by 4.5 feature points and 2.7 material points for about 9% more dry-run input
tokens than K=1000. Closure's higher oracle is not automatically preferable: almost every retained valid ancestor
becomes a possible stop, including abstract terms. The three live development variants are therefore needed to
measure whether reduced branching and the answer policy improve final top-1 / top-3, not just gold coverage.

Live runs (2026-12-07; pair macro, project-group bootstrap): retrieved K=1000 / K=2000 feature exact hit@1 is .334 /
.346 versus .331 on the full graph, with K=2000 difference +.015 (95% bootstrap interval −.011, +.040); material is
.473 / .461 versus .467, while hit@3 is .667 / .698 versus .679 (K=2000 difference +.019, interval −.014, +.055).
Biome is unchanged within noise. K=2000 restores candidate coverage to within .006 of the full graph for feature and
exactly matches it for material, using 0.4 / 0.5 fewer walk questions respectively. Closure K=1000 increases candidate
coverage relative to retrieved K=1000 (.587 vs .570 feature; .849 vs .805 material), but hit@1 is .329 / .464 and
hit@3 .453 / .682: effectively the full graph's .331 / .467 and .453 / .679, not an improvement. Among valid-slot
samples, closure's top-1 is a non-retrieved ancestor in 40/516 feature and 12/297 material cases; only 9/91 and 9/33
changed predictions are broader than the retrieved-only prediction, so abstract stopping is present but is not the
main source of changes. No final accuracy difference is statistically resolved. All three runs used $1.69 of unique
Jev requests; the dry-run estimate was low because real probabilities kept more frontier branches active.

Stateful agentic traversal (`jev_agentic.py`, 2026-12-07): an alternative on the full semantic DAG, motivated by
TypeSafe's hierarchical-classification and simple-memory cookbooks but designed around Jev's weakness with generation
and multi-hop indirection. Jev does not write a chain of thought; code maintains explicit, logged traversal state.
The first implementation's `history` mode exposed the last judgments from every competing beam path globally and to
the final Choice; `verify` also hard-pruned a branch when a companion Noul was below .3. In a first-50-per-slot live
pilot (20 / 17 / 11 valid label-project pairs), history changed biome / feature / material hit@1 by +.033 / −.078 /
−.030 and verify by +.017 / −.098 / 0. Feature walk exact was unchanged by history while final exact fell .078: the
global memory, not coverage, damaged final selection. It could simultaneously call estuary and sea-grass bed
"strongly supported" because local conditional Choice probabilities were misrepresented as global evidence. Hard
verification rejected at least one branch for 100% / 66% / 84% of biome / feature / material samples and did not
help. The legacy modes remain reproducible but are not runner defaults.

Redesign: `path` puts only ancestor judgments from the particular ontology path inside its branch question, calls the
Choice result merely "locally favored" (no probability band), and keeps the final Choice stateless. `path_final` adds
the same candidate-specific structural evidence field to every final option, never a global favored-candidate list.
`path_verify` additionally records companion-Noul bands as candidate-specific evidence, but never prunes or changes a
search score. `run_jev_followups.sh walk_v2_agentic` now runs these three modes and scores them against the stateless
semantic base. Fake 50-per-slot dry runs are 1.47M / 1.83M / 2.53M tokens ($.06 / $.08 / $.11); run a live pilot
before the full 1,383-sample unseen set.
Tests: `tests/test_jev_walk_v2.py`, `tests/test_jev_induced_dag.py` (7), `tests/test_jev_papers.py`, and
`tests/test_semantic_slot_graph.py`; the agentic memory / verification truth table is in `tests/test_jev_agentic.py`.

MIxS / ENVO guidance used for the slots: env_local_scale = ENVO terms of smaller grain than the biome, or for host
samples anatomical terms (UBERON, PO); env_medium = ENVO environmental material, or for host samples anatomical terms
naming a substance (MIxS host_body_site ↔ feature, host_body_product ↔ material: e.g. colon / feces).

`jev_pilot.py run --questions` asks only some of the flat request's questions (e.g. rerank and fits, without the
whole-vocabulary Choice). Tests: `tests/test_jev_followups.py` (9).

## 8. Gold-set check (`gold_check.py`; 1,021 hand-labelled samples outside Metalog, coarse labels)

| back-off answers | biome | feature | material |
|---|---|---|---|
| answered, Metalog CV (2026-10-01) | 0.79 | 0.61 | 0.78 |
| answered, gold samples (2026-10-01 atlas) | 0.64 | 0.18 | 0.43 |
| coarse-consistent among answered (2026-10-01) | 0.925 | 0.875 | 0.82 |
| … after a rule review of the 151 inconsistent answers (arguable = ½) | 0.97 | 0.95 | 0.92 |
| answered / coarse-consistent, current atlas (2026-10-05) | 0.58 / 0.93 | 0.16 / 0.89 | 0.50 / 0.74 |

Each predicted term is mapped to compatible coarse biomes (animal / plant / soil / water / other) from the GPT
biomes of the Metalog samples carrying it. The metric is noisy (Metalog's own labels are only 50–83 %
consistent on the 24 linked gold samples). The 2026-10-05 material drop is rhizosphere → *soil* (Metalog's
convention, counted as "not plant"). Out of domain the model abstains more rather than erring more; weak spots:
plant anatomy, food, laboratory, air.

**Set answers on the gold samples** (`gold_check_sets.py`, atlas_sets_g, 2026-11-12; 1,021 samples; lenient = a term
compatible with the gold coarse biome; 'any' = one of the set's terms, 'split' = mean over its terms):

| | biome | feature | material |
|---|---|---|---|
| answered: set rule / back-off | 1.00 / 0.58 | 0.28 / 0.16 | 0.66 / 0.50 |
| lenient among answered: set rule any ; split / back-off | 0.95 ; 0.74 / 0.93 | 0.89 ; 0.87 / 0.89 | 0.73 ; 0.66 / 0.74 |
| sets (share of samples) / sets with a compatible term / decisive (all terms one coarse biome) | 0.42 / 0.99 / 0.03 | 0.15 / 0.86 / 0.91 | 0.24 / 0.63 / 0.31 |
| on the back-off's abstentions: answered / lenient any ; split | 1.00 / 0.98 ; 0.51 | 0.15 / 0.88 ; 0.85 | 0.33 / 0.65 ; 0.43 |
| re-weighted to the atlas mix: answered / lenient any (back-off) | 1.00 / 0.98 (0.72 / 0.96) | 0.41 / 0.90 (0.31 / 0.87) | 0.57 / 0.86 (0.43 / 0.83) |
| flagged: n / top-1 compatible / runner-up / either | 98 / 0.40 / 0.70 / 0.98 | 75 / 0.83 / 0.85 / 0.87 | 125 / 0.58 / 0.62 / 0.83 |

- Biome sets are realm choices (terrestrial | animal-associated for 101 of the 210 plant samples): almost always one
  term is right, but the set does not pin the coarse biome (decisive 3 %), so it is a 2-option review, not a label.
- Flagged biome samples: the runner-up is right more often than the top-1 (70 vs 40 %): mostly plant samples whose
  top-1 is animal-associated with cropland as runner-up (26 of 98), the plant weakness of §8.
- Material sets fail on plant and "other" samples (soil | organic material for rhizosphere / leaf samples: Metalog's
  convention, counted as not plant, as above).

## 9. Project-level folds (`project_groups.py`)

Study codes sharing an SRA study / BioProject accession are merged (Stewart 2018/2019, Alneberg 2018/2020), plus
all four TARA codes (same stations): 552 → 547 groups, 378 evaluated samples affected. Their biome accuracy falls
from 0.99 to 0.64 once the sister study cannot be in training: about −1.3 points of overall biome top-1 for the
supervised methods; `prototype` is barely affected.

## 10. Coverage flag (`6b_coverage.py`, `coverage_check.py`)

| slot | flagged (Metalog OOF) | top-1 unflagged / flagged | back-off answers unflagged / flagged |
|---|---|---|---|
| biome | 6.9 % | 0.66 / 0.51 | 81 % / 43 % |
| feature | 5.0 % | 0.67 / 0.09 | 64 % / 5 % |
| material | 4.7 % | 0.75 / 0.15 | 82 % / 12 % |

Adding coverage to the calibrated probability does not raise the AUC for top-1 correctness (0.83 / 0.92 / 0.88).
Atlas: 8.5 % flagged (plant 25 %, other 29 %, soil / water 3 %); flagged samples are ≈ 5 / 0.5 / 1.4 % of the
atlas's back-off answers. Gold samples: 19 % flagged.

## 11–13. Plant and food labels (PO / FOODON kept, rhizosphere / rhizoplane material → soil)

Same 17,640 samples and folds, old → new labels: feature on GPT-plant samples prototype 0.19 → 0.29, linear
0.11 → 0.22; material on GPT-plant samples 0.54 → 0.64 (prototype); plant material back-off answers 23 → 49 %
with strict accuracy 0.64 → 0.93. Biome unchanged; food samples barely move (FOODON labels from 5 small studies).

## 12. Controls (`6c_flag_controls.py`)

13,204 atlas samples (0.4 %): 7,458 by sub-biome, 4,129 by a strong keyword, 1,617 by a weak keyword in a lab
context. On the linked samples it finds 29 of Metalog's 58 controls; its 27 other hits are defensible (audit hits,
probiotic positive controls). 37 of 40 random atlas hits are clear controls or mocks.

## 14. Stable selection and folds

Since 2026-10-05 a sample's selection and a study's fold depend only on their own id, so adding labels keeps
every previously selected sample (all 17,640 kept, +80) and every study's fold. Before, a seeded shuffle
redrew 22 % of the samples and moved biome back-off coverage by 6 points with no label change. The fold split
itself still moves biome coverage at 90 % between 0.73 and 0.79 (fold seeds 1 / 0 / 2), so the atlas pools the
calibration of seeds 0–2 (τ = 0.825, coverage 0.76).

## 15. Acceptable answers: synonyms, hierarchy, facets, curator co-labels (`acceptable_answers.py`)

Prototype top-1 of the production CV run (cleaned labels + biome map, fold seed 0). Inputs beyond the pipeline's:
ENVO's OBO file (for the non-is_a relations; release 2026-06-26, the one the term table was built from) and
`label_pair_kinds_draft.tsv`, a one-pass classification of the 122 disagreeing label pairs (Claude, **not reviewed**).

```bash
# once: ENVO OBO of the term table's release (the GitHub copy is the same file, data-version releases/2026-06-26)
curl -L -o ~/MicrobeAtlasProject/ontologies/envo.obo http://purl.obolibrary.org/obo/envo/releases/2026-06-26/envo.obo
#   (or https://raw.githubusercontent.com/EnvironmentOntology/envo/master/envo.obo while its header says data-version: releases/2026-06-26;
#    the file used here has md5 b568c065f8bb96af5075ed57cf981875)
python experiments/acceptable_answers.py \
  --samples ~/MicrobeAtlasProject/metalog/clean/training_set.clean.tsv.gz \
  --predictions ~/MicrobeAtlasProject/ontology_mapping/cv_backoff/predictions.tsv.gz \
  --envo_obo ~/MicrobeAtlasProject/ontologies/envo.obo \
  --pair_kinds experiments/label_pair_kinds_draft.tsv \
  --output_dir ~/MicrobeAtlasProject/ontology_mapping/experiments/acceptable_answers   # ~1-2 min
```

**Curator disagreement.** 39,975 pairs of samples from different studies have near-identical vectors (cosine ≥ 0.9);
they share the label 76 / 85 / 94 % of the time. Disagreeing label pairs 23 / 70 / 29, by kind (share of the
disagreeing sample pairs; `composition.tsv`):

| slot | equivalent | broader / narrower | two facets | different facts |
|---|---|---|---|---|
| biome | 0 % | 93 % | 0.1 % | 7 % |
| feature | 8 % | 9 % | 61 % | 22 % |
| material | 18 % | 36 % | 44 % | 2 % |

**Acceptance rules** (`rule_scores.tsv`), each alone vs exact, in points: micro / macro / macro over learnable labels
(used by ≥ 2 studies). Combined rows are per-sample ORs.

| rule | biome | feature | material |
|---|---|---|---|
| exact (level) | 0.653 / 0.262 / 0.439 | 0.627 / 0.079 / 0.228 | 0.726 / 0.074 / 0.214 |
| broader (any depth) | +10.4 / +45.5 / +32.4 | +1.3 / +3.7 / +2.3 | +3.2 / +6.6 / +11.5 |
| narrower (any depth) | +11.4 / +4.3 / +7.2 | +1.5 / +2.5 / +3.1 | +1.8 / +2.8 / +3.6 |
| automatic synonyms | +0.6 / +4.8 / +8.0 | +0.7 / +1.2 / +2.2 | +0.4 / +1.1 / +0.2 |
| curator co-labels (out of fold, ≥ 2 study pairs) | +7.4 / +5.2 / +8.8 | +2.1 / +1.4 / +4.0 | +1.9 / +1.5 / +4.3 |
| synonyms + co-labels | +8.0 / +10.0 / +16.8 | +2.7 / +2.6 / +6.1 | +2.3 / +2.6 / +4.4 |
| facets (direct ENVO relation) | 0 / 0 / 0 | +3.7 / +4.6 / +9.3 | +0.6 / +2.2 / +0.2 |
| all | +22.9 / +50.3 / +40.4 | +8.0 / +12.0 / +18.1 | +5.7 / +11.8 / +15.5 |

Synonyms and co-labels rescue disjoint samples (0 / 0 / 3 shared), so they add up; the sum of all single rules
overstates "all" (micro +29.8 / +9.2 / +8.0 vs +22.9 / +8.0 / +5.7; `overlap.tsv`).

**Graded credit for broader answers** (`graded_credit.tsv`), micro / macro:

| scheme | biome | feature | material |
|---|---|---|---|
| exact | 0.653 / 0.262 | 0.627 / 0.079 | 0.726 / 0.074 |
| depth (0.5 per step) | 0.696 / 0.423 | 0.633 / 0.096 | 0.741 / 0.105 |
| IC(answer) / IC(gold) | 0.704 / 0.445 | 0.637 / 0.104 | 0.743 / 0.105 |
| full credit | 0.756 / 0.717 | 0.639 / 0.116 | 0.758 / 0.140 |
| hierarchical F (ancestor sets) | 0.910 / 0.842 | 0.734 / 0.321 | 0.842 / 0.387 |

Recommended: report exact Metalog, the IC-weighted acceptable score, and the share of broader answers, always naming
the rules. Hierarchical F is too generous (generic upper classes are shared by every pair).

Limits: automatic synonyms are candidates (siblings and narrower terms pass the filter); facets use every ENVO relation
type in both directions, direct links only, and no Uberon / PO relations; co-labels mean "the text cannot tell them
apart", not "equivalent"; one fold seed.

## 16. Macro by label support and class balancing (`macro_and_balance.py`)

```bash
python experiments/macro_and_balance.py \
  --samples ~/MicrobeAtlasProject/metalog/clean/training_set.clean.tsv.gz \
  --predictions ~/MicrobeAtlasProject/ontology_mapping/cv_backoff/predictions.tsv.gz \
  --fold_seeds 0 1 2 \
  --output_dir ~/MicrobeAtlasProject/ontology_mapping/experiments/macro_and_balance   # ~4 min on the Mac; resumable
```

**Why macro is low** (`support_summary.tsv`, `support_buckets.tsv`; prototype, fold seed 0). A label used by one study
is never in training when that study is tested, so it scores 0 by construction:

| slot | labels | from 1 study | their samples | macro all | macro ≥ 2 / ≥ 5 / ≥ 10 studies | drop 10 % rarest |
|---|---|---|---|---|---|---|
| biome | 42 | 40 % | 3 % | 0.262 | 0.439 / 0.583 / 0.616 | 0.297 |
| feature | 208 | 65 % | 16 % | 0.079 | 0.228 / 0.547 / 0.731 | 0.088 |
| material | 185 | 65 % | 12 % | 0.074 | 0.214 / 0.549 / 0.852 | 0.083 |

Feature accuracy per label by number of studies: 1: 0.00 (136 labels), 2: 0.07, 3–4: 0.11, 5–9: 0.46, 10–19: 0.69,
20+: 0.99. Report macro over learnable labels (≥ 2 studies) next to the share of samples they cover.

**Class balancing** (`balance_summary.tsv`; linear unless stated, mean over fold seeds 0–2, micro / macro over learnable
labels):

| variant | biome | feature | material |
|---|---|---|---|
| plain (pipeline `linear`) | 0.663 / 0.424 | 0.630 / 0.264 | 0.715 / 0.210 |
| balanced (n / K n_c) | 0.666 / **0.523** | 0.591 / 0.348 | 0.639 / 0.253 |
| tempered, weights ∝ n_c^-0.5 | 0.664 / 0.472 | **0.631 / 0.320** | 0.693 / 0.227 |
| tempered, n_c^-0.25 | 0.662 / 0.437 | 0.632 / 0.293 | 0.705 / 0.221 |
| balanced, dominant class weight 1 | 0.664 / 0.525 | 0.618 / 0.341 | 0.644 / 0.253 |
| plain answer when it is the dominant class | 0.667 / 0.523 | 0.621 / 0.340 | 0.650 / 0.243 |
| logit adjustment 0.05 | 0.663 / 0.434 | 0.632 / 0.286 | 0.711 / 0.225 |
| prototype β 0.1 (production) | 0.647 / 0.428 | 0.633 / 0.243 | 0.725 / 0.204 |
| prototype β 0.05 | 0.643 / 0.460 | 0.622 / 0.303 | 0.681 / 0.266 |
| prototype β 0 (no prior) | 0.603 / 0.585 | 0.486 / 0.367 | 0.485 / 0.343 |

- Biome: balancing is free on all three seeds (macro on learnable labels +10 points, worst seed 0.494 vs best plain 0.435).
- Feature: 1/√n weights keep accuracy and add +6 points of macro on learnable labels. Full balancing loses 1,163
  answers vs 458 gained (fold seed 0), 60 % of the losses on *intestine environment*; a dominant-class rule recovers
  only part of it (`balance_lost_gained.tsv`).
- Material: every variant trades accuracy for macro; losses spread over *soil*, *fecal material*, *fresh water* ….
- Not yet tested: the effect on calibration and back-off coverage, and a balanced variant of the prototype itself.

## 17. Confidence checks: one threshold, zero-shot fallback (`confidence_checks.py`)

```bash
python experiments/confidence_checks.py \
  --samples ~/MicrobeAtlasProject/metalog/clean/training_set.clean.tsv.gz \
  --predictions ~/MicrobeAtlasProject/ontology_mapping/cv_backoff/predictions.tsv.gz \
  --calibration ~/MicrobeAtlasProject/ontology_mapping/cv_backoff/calibration.json \
  --plain_label_vectors ~/MicrobeAtlasProject/ontology_mapping/experiments/term_text/term_variants.h5 \
  --output_dir ~/MicrobeAtlasProject/ontology_mapping/experiments/confidence_checks   # ~1 min
```

**One probability threshold is enough** (`reliability.tsv`, `shape_auc.tsv`, `shape_band.tsv`; prototype, fold seed 0).
Probabilities are roughly calibrated, a little overconfident mid-range (feature top-1 with p in (0.3, 0.4]: 20 %
right). Study-grouped CV AUC for "the top-1 is right":

| features | biome | feature | material |
|---|---|---|---|
| p1 | 0.808 | 0.920 | 0.884 |
| p1 + runner-up p2 | 0.807 | 0.919 | 0.885 |
| p1 + entropy | 0.805 | 0.920 | 0.888 |
| p1 + mass outside the top 5 | 0.806 | 0.920 | 0.885 |

(the score margin added to the CV probability: −0.001 / −0.001 / 0.000). At p1 ≈ 0.30, material top-1s are right 35 %
of the time when the alternatives sit in the top 5 and 7 % when they are spread out; biome and feature show no pattern.
The shape matters for what to answer instead (back-off, a candidate list), not for trusting the top-1.

**Zero-shot fallback** (`zero_shot_fallback.tsv`): abstention as a detector of labels never seen in training, and
zero-shot retrieval on those samples.

| | biome | feature | material |
|---|---|---|---|
| samples whose gold is unseen in training | 3.3 % | 16.8 % | 13.6 % |
| of those, abstained on | 11 % | 86 % | 67 % |
| of the abstained, gold unseen | 2 % | 36 % | 47 % |
| zero-shot on unseen gold, label; synonyms, all 49k terms: exact / in top 5 | 0.02 / 0.19 | 0.09 / 0.27 | 0.18 / 0.32 |
| zero-shot on unseen gold, plain label, 18.9k ENVO / Uberon terms: exact / in top 5 | 0.02 / 0.06 | 0.11 / 0.31 | 0.25 / 0.39 |

Abstention detects the impossible cases for feature and material; zero-shot alone is too weak to answer them, but its
top 5 (plain label) holds the curator's term for a third of them: a candidate list for a reranker.

Reproducibility note: the AUC cross-validation uses `common.study_folds`, not sklearn's `GroupKFold`, whose
tie-breaking between equal-size studies gave different folds (and AUCs differing in the 3rd decimal) on the Mac and in
the cloud.

## 18. Human biome labels: map the obsolete term or leave it blank? (`human_biome.py`)

Every human sample in Metalog has the biome `obsolete human-associated habitat [ENVO:00009003]`; ENVO has no
replacement, so step 2 / 2b blank it and the human domain (32,449 of 58,077 clean samples, 188 studies) has no biome
label. The variant maps it to `animal-associated environment [ENVO:01001002]` (one label-map row; the animal domain
already uses this term) and re-runs step 5 unchanged. Only biome labels change: the clean training set differs in
the 32,449 human biome cells, and feature / material predictions are identical (`check.tsv`).

```bash
P=~/MicrobeAtlasProject; O=$P/ontology_mapping; X=$O/experiments/human_biome; TERMS=$P/ontology_terms.tsv.gz
KW=$P/metalog/keywords__large1024.npz; SB=$P/metalog/sub_biomes__large1024.npz
TV=$O/ontology_terms_unique_embeddings__text-embedding-3-large__dim1024.h5
python experiments/human_biome.py prepare --label_map $P/metalog/clean/biome_label_map.tsv --output $X/biome_label_map.human.tsv
python 2b_clean_metalog.py --metalog_dir $P/metalog --ontology_terms $TERMS --training_set $P/metalog/metalog_training_set.tsv.gz \
  --label_map $X/biome_label_map.human.tsv --output_dir $X/clean                                          # < 1 min
python 5_evaluate.py --ontology_terms $TERMS --samples $X/clean/training_set.clean.tsv.gz --features $KW $SB \
  --term_vectors $TV --output_dir $X/cv_backoff                                                           # ~20 min, needs > 4 GB RAM
for s in 1 2; do
  python 5_evaluate.py --ontology_terms $TERMS --samples $X/clean/training_set.clean.tsv.gz --features $KW $SB \
    --term_vectors $TV --fold_seed $s --closed_only --output_dir $X/cv_backoff_s$s                        # ~5 min each
done
python experiments/human_biome.py compare --before $O/cv_backoff --after $X/cv_backoff \
  --before_seeds $O/cv_backoff_s1 $O/cv_backoff_s2 --after_seeds $X/cv_backoff_s1 $X/cv_backoff_s2 --output_dir $X
```

Results (fold seed 0; the 9,946 non-human biome rows are the same samples in both runs; `biome_scores.tsv`):

| biome top-1 / macro | current (non-human) | variant, non-human | variant, human | variant, all |
|---|---|---|---|---|
| prototype (production) | 0.653 / 0.262 | 0.649 / 0.256 | 1.000 / 1.000 | 0.800 / 0.258 |
| linear | 0.671 / 0.259 | 0.669 / 0.257 | 1.000 / 1.000 | 0.812 / 0.257 |
| knn_study | 0.682 / 0.267 | 0.685 / 0.268 | 1.000 / 1.000 | 0.821 / 0.268 |
| majority | 0.285 / 0.024 | 0.285 / 0.024 | 1.000 / 1.000 | 0.593 / 0.024 |

- **The human samples are trivial.** 7,541 of 7,541 are right, for every method including majority. Mixed into the
  score they lift micro top-1 by ~14 points for the trained methods and 31 for majority (0.29 → 0.59) without any
  better biome mapping; macro moves by < 0.01 (one more label). The current model already gives these samples this term: 29,298 of the 29,300 Metalog human
  samples in the atlas run get `animal-associated environment`.
- **Training on them moves the prototype.** The class centroid of `animal-associated environment` becomes ~73 %
  human (7,541 human vs 2,786 animal training samples after the 50-per-study cap). Animal samples lose 9 points
  (0.949 → 0.860; 191 of the 247 lost go to marine biome: oysters, shrimp, sponges, crabs, mussels; farm animals
  go to cropland), environmental (+3.0) and
  ocean (+2.6) gain, because the old animal centroid also caught soil and water samples (566 non-human top-1s leave
  `animal-associated environment`, 3 join it; `changed.tsv`). Net −0.4 points. linear / knn_study: within ±0.4.
- **The back-off threshold no longer means 90 % for non-human samples.** tau is chosen on the other folds, where the
  easy human samples now make up ~43 % of the biome rows (`backoff.tsv`, prototype, target 0.9 strict):

| | tau per fold | coverage | strict accuracy |
|---|---|---|---|
| current, non-human | 0.725–0.825 | 0.79 | **0.897** |
| variant, all | 0.45–0.65 | 0.96 | 0.899 |
| variant, non-human | 0.45–0.65 | 0.93 | **0.816** |

  The production tau (pooled over fold seeds 0–2, `tau_pooled.tsv`) drops from 0.825 to 0.575 for prototype and
  from 0.775 to 0.45 for linear.

**Decision: keep the human biome blank for training and calibration.** Mapping it gains nothing the model does not
already do and silently loosens the biome threshold for everyone else. Report it separately: biome scores exclude
human samples (as now); human samples get `animal-associated environment`, from the model or by a domain rule, and
that is 100 % against the mapped label. If the label is wanted in training later: choose tau on non-human samples
only, and give the class one prototype per domain (or a study-balanced centroid) so human-gut text does not
redefine "animal".

## 20. The LLM-checked biome label map (`biome_map_compare.py`; 2026-10-27)

`draft_biome_label_map.py --llm run` (§7) gave 20 terms where the statistics and the LLM agree and 34 to review. The
question: are the LLM's choices better labels? Five maps were compared, each through 2b and step 5
(`--closed_only`, fold seeds 0–2, all else equal):

| arm | map | biome rows that differ from `current` |
|---|---|---|
| current | `clean/biome_label_map.tsv` (production, 2026-10-05; = the draft's `stat_to_id`) | – |
| llm | the draft as written (LLM choice wherever it named a candidate, plus the per-study row) | 30 |
| reviewed | Claude's first review: LLM where its choice is better supported by the sample texts, statistics otherwise | 20 |
| reviewed_v2 | + 7 rows set back for consistency with other studies of the same site / sample type (below) | 14 |
| reviewed_v3 | + transportation → urban biome | 15 |

The fair score is on **unchanged samples**: biome-labelled samples whose raw Metalog term is a real biome (no map
touches them; 8,238 per seed). Their labels are identical in every arm, so a change there comes only from how the
relabelled training samples teach the model. Paired differences vs `current` (mean over seeds [min, max], points):

| arm | prototype (production) top-1 | linear top-1 | knn_study top-1 | prototype macro | prototype back-off @90 %: coverage / accuracy |
|---|---|---|---|---|---|
| current (absolute) | 0.645 | 0.662 | 0.676 | 0.259 | 0.813 / 0.895 |
| llm | +0.3 [−0.3, +1.1] | −2.0 [−3.1, −0.1] | −2.1 [−2.5, −1.7] | −0.6 | −1.3 / +1.0 |
| reviewed | +0.6 [0.0, +1.0] | −0.6 [−1.6, +0.3] | −2.4 [−3.2, −1.2] | −0.2 | +0.3 / −0.1 |
| reviewed_v2 | +1.0 [+1.0, +1.2] | +0.3 [−0.1, +0.6] | 0.0 [−0.4, +0.5] | +0.2 | +0.3 / +0.2 |
| reviewed_v3 | **+1.3 [+1.1, +1.4]** | +0.3 [0.0, +0.5] | 0.0 [−0.4, +0.5] | +0.5 | +0.2 / +0.1 |

Linear's back-off coverage at 90 % rises by 7 points in v3 (accuracy −0.4); top-5 falls by ~0.4 points in every
reviewed arm. On the relabelled samples themselves (own labels, prototype top-1) every new map scores lower than
`current` (llm −21, v3 −6 points): expected, because the current to_ids were *chosen* by agreement with the
neighbours' labels, so this number cannot rank the maps.

What `flips.tsv` shows (unchanged samples whose correctness changed):
- Metalog's own curators disagree on plant / rhizosphere studies: cropland biome (JGI_rhizosphere_Kellogg,
  Dai_2019) vs terrestrial biome (Zhang_2019_rhizosphere, JGI_leaf_various). vegetated area → terrestrial (LLM) wins
  +378 / loses −122 for the prototype. Same for wastewater: Ye_2019_sludge is anthropogenic terrestrial,
  Wang_2018_wastewater aquatic; the LLM's aquatic for the 4 wastewater terms loses more than it gains (−225 / +181).
- A specific term chosen for one study pulls the samples of another study of the same site that its curators
  labelled more broadly: tropical soil (Luquillo) → tropical moist broadleaf forest pulled JGI_soil_forest_Luquillo
  (forest biome); microbial mat (Yellowstone) → freshwater pulled the other Yellowstone mats (aquatic biome);
  brackish water (Baltic) → marine pulled Alneberg_2020 (aquatic). v2 sets these back, plus canyon / pond →
  freshwater biome and the Lekunberri river rows → freshwater biome.
- Air: Metalog labels air samples urban biome (Gusareva_2019_air); troposphere → no biome left no air sample in
  urban, so they were predicted freshwater. v2 keeps troposphere → urban biome (semantically wrong for the upper
  troposphere: a researcher's call).
- transportation (subway skin swabs) → animal-associated environment, the *current* map's choice, pulls urban
  built-environment samples (Fahimipour_2018_surfaces, Gusareva_2019_air) to animal-associated; urban (LLM) wins +99.

Caveat: the v2 / v3 changes were chosen after looking at flips on the same samples, so their gain is optimistic.
Each one follows one rule (use the term the other studies of the same site or sample type use), not a search over
options. The proposal to review is `clean/biome_label_map_draft.reviewed.tsv` (= v3): `review_decision`
(keep / stats / LLM / other) and `review_notes` per row. Kept for the record: `clean/biome_label_map.tsv` (still
what 2b applies) and its copy `biome_label_map.2026-10-05.tsv`; the LLM draft `biome_label_map_draft.tsv` and its copy
`biome_label_map_draft.2026-10-27_before_review.tsv`. Every map, clean set, run log, metrics and calibration is in
`ontology_mapping/experiments/biome_map_review/` (step-5 predictions were not kept: rerun to get them).

```bash
P=~/MicrobeAtlasProject; X=$P/ontology_mapping/experiments/biome_map_review
for a in current llm reviewed reviewed_v2 reviewed_v3; do
  python 2b_clean_metalog.py --metalog_dir $P/metalog --ontology_terms $P/ontology_terms.tsv.gz \
    --training_set $P/metalog/metalog_training_set.tsv.gz --label_map $X/maps/$a.tsv --output_dir $X/$a/clean   # ~20 s
  for s in 0 1 2; do
    python 5_evaluate.py --ontology_terms $P/ontology_terms.tsv.gz --samples $X/$a/clean/training_set.clean.tsv.gz \
      --features $P/metalog/keywords__large1024.npz $P/metalog/sub_biomes__large1024.npz \
      --term_vectors $P/ontology_mapping/ontology_terms_unique_embeddings__text-embedding-3-large__dim1024.h5 \
      --fold_seed $s --closed_only --output_dir $X/runs/$a/cv_s$s                                              # ~4 min, 3 GB
  done
done
python experiments/biome_map_compare.py --runs $X/runs --arms current llm reviewed reviewed_v2 reviewed_v3 --seeds 0 1 2 \
  --training_set $X/current/clean/training_set.clean.tsv.gz --maps $X/maps --ontology_terms $P/ontology_terms.tsv.gz \
  --output $X/results
```

## 21. More than one answer: set-valued decoding over the DAG (`set_valued.py`; 2026-11-09)

When the probability is split between unrelated branches (host-associated or terrestrial? waste water or the
treatment plant?), the back-off can only abstain. Tested: answering with a small set of terms, and better
single-term decoding, on the production prototype's out-of-fold probabilities (project-grouped folds, seeds 0–2).

```bash
for s in 0 1 2; do
python experiments/set_valued.py \
  --samples ~/MicrobeAtlasProject/metalog/clean/training_set.clean.tsv.gz \
  --fold_groups ~/MicrobeAtlasProject/metalog/clean/project_groups.tsv \
  --envo_obo ~/MicrobeAtlasProject/ontologies/envo.obo --answers ontology --fold_seed $s \
  --output_dir ~/MicrobeAtlasProject/ontology_mapping/experiments/set_valued/seed$s   # ~15 min each
done
# study pooling (seed 0): add --study_pool 0.3 (or 0.6) --no_rules and another --output_dir
```

**Methods** (all thresholds chosen on the other folds: most answers at ≥ 90 % accuracy among answered, where a set is
right if one of its terms is the gold label or an ancestor of it):

| method | rule |
|---|---|
| back-off | production: most specific allowed node on the top-1 path with summed probability ≥ τ |
| conformal, ≤ k terms | smallest set (fewest labels below) of ≤ k unrelated nodes whose summed probability ≥ τ (Zhang, Li & Bastani, *Conformal Structured Prediction*, ICLR 2025; τ cross-fitted, not split-conformal) |
| expected value, ≤ k terms | set maximising E[credit] − λ·P(wrong), credit = min(1, IC(set) / IC(gold)); abstain if ≤ 0 (Bayes-optimal set-valued prediction: Mortier et al., DAMI 2021; Mortier, Hüllermeier, Dembczyński & Waegeman 2022) |
| back-off + set | back-off; where it abstains, a conformal ≤ 2-term set with its own τ (tuned on the other folds' abstentions) |
| expected value 1 + set | expected value, 1 term; where it abstains, an expected-value ≤ 2-term set |
| reviewer score, d (`evr_d<d>`, 2026-11-11) | expected value of a different score: a set is worth the credit of its best term covering gold, times d for each term beyond the first (`--discounts`, default 0.7 0.8 0.9 1); d = 1 does not penalise sets, d → 0 is the 1-term rule |
| `backoff@onto`, `backoff+set@onto` (2026-11-11) | with `--answers ontology`: back-off and back-off + set where ENVO / UBERON terms no curator used can be answers too (`Closure(answers="ontology")`); kept to back-off-based rules, because expected value with them picks broad terms (feature exact 50 → 5 %, seed 0) |

**Scores** are over every labelled sample (abstain = 0). *Exact* = a single term equal to gold. *Set credit* =
min(1, IC(set) / IC(gold)) if the set covers gold, IC(set) = −log of the training share of the labels it covers (a
2-term set gets less than either term). Rule scores use §15's rules with two set conventions: **any** (a set scores if
one term does: a reviewer picks the right one) and **split** (mean over its terms: a random pick).

**Summary, mean of fold seeds 0–2** (`summary.tsv`; %, credit as a fraction):

| method | biome: answered / accuracy / exact / sets / set credit | feature | material |
|---|---|---|---|
| top-1 (answers all) | 100.0 / 74.9 / 64.7 / 0.0 / – | 100.0 / 64.6 / 63.2 / 0.0 / – | 100.0 / 75.6 / 72.5 / 0.0 / – |
| back-off (production) | 75.7 / 90.3 / 44.9 / 0.0 / 0.472 | 59.1 / 90.1 / 50.3 / 0.0 / 0.521 | 80.8 / 90.2 / 66.9 / 0.0 / 0.686 |
| conformal, 1 term | 75.7 / 90.3 / 44.9 / 0.0 / 0.472 | 59.1 / 90.1 / 50.3 / 0.0 / 0.521 | 80.8 / 90.2 / 66.9 / 0.0 / 0.686 |
| expected value, 1 term | 81.4 / 89.9 / 50.5 / 0.0 / 0.514 | 60.5 / 90.1 / 50.9 / 0.0 / 0.532 | 82.9 / 90.1 / 65.9 / 0.0 / 0.692 |
| conformal, ≤ 2 terms | 94.1 / 90.1 / 40.7 / 26.7 / 0.521 | 64.9 / 90.3 / 46.9 / 13.6 / 0.543 | 85.3 / 90.5 / 62.2 / 13.8 / 0.700 |
| expected value, ≤ 2 terms | 94.7 / 89.9 / 44.4 / 26.1 / 0.558 | 69.1 / 90.9 / 45.2 / 21.2 / 0.579 | 87.3 / 89.9 / 52.1 / 28.9 / 0.705 |
| conformal, ≤ 3 terms | 99.9 / 90.3 / 40.6 / 33.9 / 0.530 | 68.2 / 90.4 / 46.1 / 18.2 / 0.559 | 86.8 / 90.4 / 59.4 / 19.9 / 0.696 |
| expected value, ≤ 3 terms | 96.9 / 90.0 / 45.2 / 27.7 / 0.565 | 73.8 / 90.2 / 45.2 / 25.9 / 0.598 | 88.7 / 90.0 / 51.7 / 30.7 / 0.701 |
| back-off + 2-term set on abstentions | 94.5 / 90.3 / 45.3 / 17.9 / 0.529 | 60.8 / 89.7 / 50.3 / 1.7 / 0.529 | 82.7 / 90.0 / 66.9 / 1.8 / 0.694 |
| same, sets at an 80 % target | 99.4 / 88.1 / 49.3 / 14.9 / 0.565 | 65.4 / 88.7 / 50.3 / 6.3 / 0.552 | 84.3 / 89.8 / 66.9 / 3.5 / 0.700 |
| expected value 1 term + 2-term set on abstentions | 91.0 / 89.5 / 50.5 / 9.3 / 0.549 | 62.7 / 89.7 / 50.9 / 2.2 / 0.544 | 84.2 / 90.0 / 65.9 / 1.4 / 0.699 |

Conformal, 1 term gives exactly the back-off's answers on every seed (a check of both implementations).

**Set credit minus back-off, in points, seeds 0 / 1 / 2 [95 % study bootstrap, seed 0]:**

| method | biome | feature | material |
|---|---|---|---|
| conformal, 1 term | +0.0 / +0.0 / +0.0 [+0.0, +0.0] | +0.0 / +0.0 / +0.0 [-0.0, +0.0] | +0.0 / +0.0 / +0.0 [-0.0, -0.0] |
| expected value, 1 term | +3.3 / +4.1 / +5.3 [+1.9, +4.8] | +0.6 / +1.0 / +1.6 [-0.2, +1.5] | +0.3 / +0.5 / +0.9 [-0.6, +1.2] |
| conformal, ≤ 2 terms | +2.9 / +6.7 / +5.3 [+1.2, +4.5] | +1.8 / +3.5 / +1.5 [+0.4, +3.3] | +1.3 / +1.3 / +1.6 [+0.4, +2.6] |
| expected value, ≤ 2 terms | +7.3 / +9.4 / +9.1 [+5.3, +9.7] | +5.2 / +6.8 / +5.4 [+3.7, +6.9] | +1.5 / +1.9 / +2.0 [+0.3, +2.8] |
| conformal, ≤ 3 terms | +3.8 / +7.7 / +6.0 [+2.0, +5.6] | +3.0 / +5.5 / +3.0 [+1.3, +5.0] | +1.0 / +0.6 / +1.3 [-0.0, +2.3] |
| expected value, ≤ 3 terms | +8.3 / +10.6 / +9.1 [+5.9, +10.6] | +7.4 / +8.6 / +7.1 [+5.7, +9.3] | +1.1 / +1.6 / +1.7 [-0.2, +2.5] |
| back-off + 2-term set on abstentions | +5.1 / +6.6 / +5.5 [+3.8, +6.5] | +1.0 / +0.6 / +1.0 [+0.3, +1.9] | +1.2 / +0.5 / +0.5 [+0.6, +2.1] |
| same, sets at an 80 % target | +8.6 / +10.6 / +9.0 [+6.4, +10.8] | +2.6 / +4.5 / +2.2 [+1.6, +3.9] | +1.5 / +1.5 / +1.2 [+0.8, +2.3] |
| expected value 1 term + 2-term set on abstentions | +5.5 / +8.8 / +8.8 [+3.8, +7.4] | +1.9 / +2.7 / +2.3 [+0.8, +3.2] | +1.0 / +1.5 / +1.3 [-0.0, +2.2] |

**Sets added where the back-off abstains** (`decisions.tsv.gz`): share of all samples, and share of them right (held
out), seeds 0 / 1 / 2:

| | biome | feature | material |
|---|---|---|---|
| back-off + set | 17.4 / 20.7 / 18.1 %, right 89 / 90 / 91 % | 2.4 / 1.3 / 1.5 %, right 63 / 77 / 95 % | 2.2 / 1.4 / 1.8 %, right 91 / 82 / 67 % |
| same, sets at 80 % | 21.8 / 26.3 / 22.9 %, right 81 / 81 / 81 % | 5.4 / 8.8 / 4.8 %, right 75 / 80 / 68 % | 3.5 / 3.3 / 3.7 %, right 78 / 80 / 78 % |
| expected value 1 + set | 6.6 / 12.4 / 9.8 %, right 81 / 88 / 88 % | 2.3 / 3.2 / 1.2 %, right 79 / 80 / 81 % | 1.4 / 2.1 / 0.7 %, right 90 / 89 / 86 % |

Commonest sets (back-off + set, seed 0, share right): biome (1,668 samples) animal-associated environment + terrestrial
biome 328 (86 %), anthropogenic terrestrial + urban biome 268 (64 %), animal-associated environment + aquatic biome
258 (97 %), aquatic + terrestrial biome 221 (100 %), animal-associated environment + anthropogenic terrestrial biome
153 (86 %); feature (419) waste water + wastewater treatment plant 212 (69 %), agricultural field + soil 61 (41 %),
marine photic zone + water body 48 (100 %), peatland + soil 30 (100 %), brackish water + water body 28 (0 %);
material (395) activated sludge + waste water 141 (87 %), rumen + ruminal fluid 58 (95 %), organic material + soil 55
(100 %), liquid water + sediment 53 (94 %).

**§15's rules, mean of seeds 0–2** (`rule_scores.tsv`): micro / macro / macro over learnable labels, %. Single-answer
methods score the same under both conventions.

Biome, any:

| measure | top-1 (answers all) | back-off (production) | expected value, 1 term | conformal, ≤ 2 terms | expected value, ≤ 2 terms | back-off + set | EV 1 + set |
|---|---|---|---|---|---|---|---|
| exact | 64.7 / 25.5 / 42.8 | 44.9 / 12.8 / 21.5 | 50.5 / 16.1 / 27.0 | 55.3 / 16.9 / 28.3 | 59.7 / 20.2 / 33.9 | 55.1 / 16.1 / 27.0 | 56.0 / 18.5 / 31.0 |
| broader | 74.9 / 71.1 / 75.9 | 68.4 / 67.0 / 71.9 | 73.2 / 70.2 / 75.4 | 84.8 / 82.0 / 84.8 | 85.1 / 82.0 / 85.7 | 85.3 / 82.0 / 85.2 | 81.5 / 78.2 / 82.6 |
| narrower | 76.1 / 29.8 / 50.1 | 48.7 / 14.2 / 23.9 | 53.9 / 17.4 / 29.3 | 60.4 / 18.9 / 31.7 | 64.3 / 22.0 / 36.9 | 59.3 / 17.7 / 29.8 | 59.9 / 20.0 / 33.6 |
| synonyms | 65.3 / 30.2 / 50.8 | 45.0 / 13.9 / 23.3 | 50.7 / 17.7 / 29.7 | 55.4 / 17.3 / 29.1 | 60.1 / 23.0 / 38.2 | 55.2 / 17.2 / 28.9 | 56.3 / 20.2 / 33.7 |
| co-labels | 73.5 / 30.5 / 51.3 | 57.5 / 19.7 / 33.0 | 62.8 / 22.9 / 38.4 | 70.9 / 25.0 / 42.1 | 73.1 / 27.7 / 46.5 | 69.6 / 23.8 / 40.0 | 69.4 / 25.8 / 43.4 |
| facets | 64.7 / 25.5 / 42.8 | 44.9 / 12.8 / 21.5 | 50.5 / 16.1 / 27.0 | 55.3 / 16.9 / 28.3 | 59.7 / 20.2 / 33.9 | 55.1 / 16.1 / 27.0 | 56.0 / 18.5 / 31.0 |
| synonyms + co-labels | 74.1 / 35.3 / 59.3 | 57.7 / 20.8 / 34.9 | 63.0 / 24.5 / 41.1 | 71.0 / 25.5 / 42.8 | 73.5 / 30.5 / 50.8 | 69.8 / 24.9 / 41.9 | 69.6 / 27.5 / 46.0 |
| all | 87.0 / 75.7 / 83.6 | 72.2 / 68.5 / 74.4 | 76.7 / 71.5 / 77.7 | 90.2 / 84.1 / 88.4 | 90.1 / 84.0 / 89.0 | 89.9 / 83.8 / 88.2 | 85.7 / 79.9 / 85.3 |
| credit depth 0.5^k | 68.9 / 41.7 / 56.9 | 54.7 / 29.7 / 41.0 | 59.7 / 32.6 / 45.4 | 67.2 / 36.7 / 49.8 | 69.8 / 39.3 / 53.9 | 67.2 / 36.3 / 49.1 | 66.3 / 36.3 / 50.5 |
| credit IC ratio | 69.8 / 44.0 / 57.1 | 56.3 / 30.9 / 41.1 | 61.5 / 34.1 / 45.8 | 69.6 / 38.1 / 50.6 | 71.9 / 41.1 / 54.5 | 69.5 / 38.0 / 49.6 | 68.3 / 38.0 / 51.1 |
| credit full credit | 74.9 / 71.1 / 75.9 | 68.4 / 67.0 / 71.9 | 73.2 / 70.2 / 75.4 | 84.8 / 82.0 / 84.8 | 85.1 / 82.0 / 85.7 | 85.3 / 82.0 / 85.2 | 81.5 / 78.2 / 82.6 |
| credit hierarchical F | 90.6 / 83.8 / 89.4 | 71.1 / 64.9 / 69.4 | 76.0 / 68.2 / 73.5 | 88.0 / 78.9 / 83.9 | 88.7 / 79.6 / 85.5 | 87.8 / 78.8 / 83.8 | 84.8 / 76.3 / 82.7 |

Biome, split:

| measure | top-1 (answers all) | back-off (production) | expected value, 1 term | conformal, ≤ 2 terms | expected value, ≤ 2 terms | back-off + set | EV 1 + set |
|---|---|---|---|---|---|---|---|
| exact | 64.7 / 25.5 / 42.8 | 44.9 / 12.8 / 21.5 | 50.5 / 16.1 / 27.0 | 48.0 / 13.5 / 22.6 | 52.0 / 16.7 / 28.0 | 50.2 / 14.5 / 24.4 | 53.3 / 17.3 / 29.1 |
| broader | 74.9 / 71.1 / 75.9 | 68.4 / 67.0 / 71.9 | 73.2 / 70.2 / 75.4 | 73.2 / 70.0 / 72.9 | 73.6 / 68.4 / 75.2 | 77.2 / 75.8 / 78.8 | 77.5 / 74.3 / 79.1 |
| narrower | 76.1 / 29.8 / 50.1 | 48.7 / 14.2 / 23.9 | 53.9 / 17.4 / 29.3 | 52.7 / 15.3 / 25.7 | 56.3 / 18.3 / 30.8 | 54.2 / 16.1 / 27.0 | 57.0 / 18.7 / 31.4 |
| synonyms | 65.3 / 30.2 / 50.8 | 45.0 / 13.9 / 23.3 | 50.7 / 17.7 / 29.7 | 48.1 / 13.9 / 23.3 | 52.4 / 19.4 / 32.3 | 50.4 / 15.6 / 26.3 | 53.5 / 19.0 / 31.7 |
| co-labels | 73.5 / 30.5 / 51.3 | 57.5 / 19.7 / 33.0 | 62.8 / 22.9 / 38.4 | 62.1 / 21.0 / 35.2 | 64.1 / 23.5 / 39.4 | 63.9 / 21.9 / 36.7 | 66.2 / 24.4 / 40.9 |
| facets | 64.7 / 25.5 / 42.8 | 44.9 / 12.8 / 21.5 | 50.5 / 16.1 / 27.0 | 48.0 / 13.5 / 22.6 | 52.0 / 16.7 / 28.0 | 50.2 / 14.5 / 24.4 | 53.3 / 17.3 / 29.1 |
| synonyms + co-labels | 74.1 / 35.3 / 59.3 | 57.7 / 20.8 / 34.9 | 63.0 / 24.5 / 41.1 | 62.1 / 21.4 / 36.0 | 64.5 / 26.2 / 43.7 | 64.1 / 23.0 / 38.6 | 66.4 / 26.0 / 43.6 |
| all | 87.0 / 75.7 / 83.6 | 72.2 / 68.5 / 74.4 | 76.7 / 71.5 / 77.7 | 78.3 / 72.0 / 76.3 | 78.2 / 70.2 / 78.1 | 81.6 / 77.6 / 81.7 | 81.4 / 75.9 / 81.7 |
| credit depth 0.5^k | 68.9 / 41.7 / 56.9 | 54.7 / 29.7 / 41.0 | 59.7 / 32.6 / 45.4 | 58.4 / 30.8 / 41.9 | 60.9 / 33.2 / 46.3 | 61.2 / 33.2 / 45.2 | 63.0 / 34.5 / 48.0 |
| credit IC ratio | 69.8 / 44.0 / 57.1 | 56.3 / 30.9 / 41.1 | 61.5 / 34.1 / 45.8 | 60.4 / 32.2 / 42.5 | 62.6 / 34.9 / 46.7 | 63.2 / 34.7 / 45.5 | 65.0 / 36.1 / 48.5 |
| credit full credit | 74.9 / 71.1 / 75.9 | 68.4 / 67.0 / 71.9 | 73.2 / 70.2 / 75.4 | 73.2 / 70.0 / 72.9 | 73.6 / 68.4 / 75.2 | 77.2 / 75.8 / 78.8 | 77.5 / 74.3 / 79.1 |
| credit hierarchical F | 90.6 / 83.8 / 89.4 | 71.1 / 64.9 / 69.4 | 76.0 / 68.2 / 73.5 | 82.6 / 74.7 / 78.9 | 83.6 / 75.1 / 80.8 | 83.7 / 76.0 / 80.4 | 82.7 / 74.5 / 80.4 |

Feature, any:

| measure | top-1 (answers all) | back-off (production) | expected value, 1 term | conformal, ≤ 2 terms | expected value, ≤ 2 terms | back-off + set | EV 1 + set |
|---|---|---|---|---|---|---|---|
| exact | 63.2 / 8.4 / 24.2 | 50.3 / 3.1 / 9.0 | 50.9 / 3.3 / 9.6 | 54.0 / 4.8 / 14.0 | 54.1 / 5.1 / 14.6 | 50.9 / 3.3 / 9.6 | 51.5 / 3.6 / 10.3 |
| broader | 64.6 / 12.1 / 26.5 | 53.3 / 5.7 / 13.1 | 54.4 / 5.6 / 12.9 | 58.6 / 9.2 / 21.0 | 62.8 / 11.9 / 27.0 | 54.6 / 6.5 / 14.5 | 56.2 / 6.6 / 15.1 |
| narrower | 64.9 / 10.7 / 28.0 | 50.8 / 3.4 / 9.9 | 51.0 / 3.4 / 9.9 | 54.3 / 5.0 / 14.5 | 54.2 / 5.2 / 14.9 | 51.4 / 3.6 / 10.5 | 51.6 / 3.7 / 10.6 |
| synonyms | 63.9 / 9.6 / 26.3 | 50.3 / 3.2 / 9.0 | 51.0 / 3.8 / 9.9 | 54.2 / 5.2 / 14.3 | 54.3 / 5.7 / 14.9 | 50.9 / 3.5 / 9.6 | 51.6 / 4.1 / 10.5 |
| co-labels | 64.7 / 9.0 / 26.0 | 51.1 / 3.3 / 9.6 | 51.8 / 3.5 / 10.2 | 55.2 / 5.2 / 14.9 | 55.5 / 5.4 / 15.7 | 51.7 / 3.5 / 10.2 | 52.3 / 3.8 / 10.9 |
| facets | 67.1 / 13.3 / 34.3 | 50.6 / 3.7 / 9.1 | 51.5 / 4.6 / 10.6 | 55.2 / 6.8 / 17.2 | 55.9 / 7.5 / 18.3 | 51.3 / 4.0 / 9.9 | 52.2 / 4.9 / 11.5 |
| synonyms + co-labels | 65.4 / 10.2 / 28.2 | 51.1 / 3.4 / 9.6 | 51.9 / 4.0 / 10.5 | 55.4 / 5.6 / 15.2 | 55.7 / 6.1 / 16.0 | 51.8 / 3.7 / 10.2 | 52.5 / 4.3 / 11.1 |
| all | 71.2 / 19.8 / 41.7 | 54.5 / 6.7 / 14.2 | 55.5 / 6.9 / 14.2 | 59.7 / 10.8 / 23.2 | 63.9 / 13.8 / 29.2 | 55.8 / 7.5 / 15.7 | 57.3 / 8.0 / 16.4 |
| credit depth 0.5^k | 63.9 / 10.0 / 25.3 | 51.5 / 3.9 / 10.3 | 52.4 / 4.2 / 11.0 | 55.9 / 6.6 / 16.5 | 57.4 / 7.7 / 19.1 | 52.2 / 4.3 / 11.1 | 53.2 / 4.7 / 12.0 |
| credit IC ratio | 64.3 / 10.8 / 26.0 | 52.5 / 4.6 / 11.6 | 53.7 / 4.9 / 12.1 | 57.3 / 7.5 / 18.3 | 60.8 / 9.5 / 23.1 | 53.6 / 5.1 / 12.8 | 55.2 / 5.7 / 13.8 |
| credit full credit | 64.6 / 12.1 / 26.5 | 53.3 / 5.7 / 13.1 | 54.4 / 5.6 / 12.9 | 58.6 / 9.2 / 21.0 | 62.8 / 11.9 / 27.0 | 54.6 / 6.5 / 14.5 | 56.2 / 6.6 / 15.1 |
| credit hierarchical F | 73.8 / 32.1 / 48.4 | 54.3 / 7.5 / 15.5 | 55.1 / 7.5 / 15.2 | 60.1 / 12.7 / 25.2 | 63.5 / 15.5 / 29.9 | 55.6 / 8.4 / 17.2 | 56.8 / 8.7 / 17.6 |

Feature, split:

| measure | top-1 (answers all) | back-off (production) | expected value, 1 term | conformal, ≤ 2 terms | expected value, ≤ 2 terms | back-off + set | EV 1 + set |
|---|---|---|---|---|---|---|---|
| exact | 63.2 / 8.4 / 24.2 | 50.3 / 3.1 / 9.0 | 50.9 / 3.3 / 9.6 | 50.5 / 3.6 / 10.4 | 49.7 / 3.7 / 10.7 | 50.6 / 3.2 / 9.3 | 51.2 / 3.4 / 9.9 |
| broader | 64.6 / 12.1 / 26.5 | 53.3 / 5.7 / 13.1 | 54.4 / 5.6 / 12.9 | 53.5 / 6.1 / 14.7 | 54.3 / 7.4 / 17.0 | 53.9 / 6.1 / 13.8 | 55.3 / 6.1 / 14.0 |
| narrower | 64.9 / 10.7 / 28.0 | 50.8 / 3.4 / 9.9 | 51.0 / 3.4 / 9.9 | 50.8 / 3.8 / 10.9 | 49.8 / 3.8 / 10.9 | 51.1 / 3.5 / 10.2 | 51.3 / 3.5 / 10.2 |
| synonyms | 63.9 / 9.6 / 26.3 | 50.3 / 3.2 / 9.0 | 51.0 / 3.8 / 9.9 | 50.6 / 3.9 / 10.6 | 49.8 / 4.1 / 10.9 | 50.6 / 3.3 / 9.3 | 51.3 / 3.9 / 10.2 |
| co-labels | 64.7 / 9.0 / 26.0 | 51.1 / 3.3 / 9.6 | 51.8 / 3.5 / 10.2 | 52.2 / 4.0 / 11.7 | 51.7 / 4.0 / 11.6 | 51.4 / 3.4 / 9.9 | 52.1 / 3.7 / 10.6 |
| facets | 67.1 / 13.3 / 34.3 | 50.6 / 3.7 / 9.1 | 51.5 / 4.6 / 10.6 | 51.3 / 4.9 / 12.1 | 50.9 / 5.3 / 12.8 | 50.9 / 3.9 / 9.5 | 51.9 / 4.7 / 11.0 |
| synonyms + co-labels | 65.4 / 10.2 / 28.2 | 51.1 / 3.4 / 9.6 | 51.9 / 4.0 / 10.5 | 52.3 / 4.3 / 11.8 | 51.8 / 4.4 / 11.9 | 51.5 / 3.5 / 9.9 | 52.2 / 4.2 / 10.8 |
| all | 71.2 / 19.8 / 41.7 | 54.5 / 6.7 / 14.2 | 55.5 / 6.9 / 14.2 | 55.7 / 7.8 / 17.5 | 57.2 / 9.3 / 20.0 | 55.2 / 7.1 / 15.0 | 56.5 / 7.5 / 15.4 |
| credit depth 0.5^k | 63.9 / 10.0 / 25.3 | 51.5 / 3.9 / 10.3 | 52.4 / 4.2 / 11.0 | 51.8 / 4.6 / 12.1 | 51.4 / 5.1 / 13.0 | 51.8 / 4.1 / 10.7 | 52.8 / 4.5 / 11.5 |
| credit IC ratio | 64.3 / 10.8 / 26.0 | 52.5 / 4.6 / 11.6 | 53.7 / 4.9 / 12.1 | 52.6 / 5.1 / 13.1 | 53.2 / 6.1 / 15.0 | 53.0 / 4.8 / 12.2 | 54.5 / 5.3 / 12.9 |
| credit full credit | 64.6 / 12.1 / 26.5 | 53.3 / 5.7 / 13.1 | 54.4 / 5.6 / 12.9 | 53.5 / 6.1 / 14.7 | 54.3 / 7.4 / 17.0 | 53.9 / 6.1 / 13.8 | 55.3 / 6.1 / 14.0 |
| credit hierarchical F | 73.8 / 32.1 / 48.4 | 54.3 / 7.5 / 15.5 | 55.1 / 7.5 / 15.2 | 55.8 / 9.6 / 19.6 | 56.6 / 11.4 / 21.9 | 55.1 / 8.1 / 16.6 | 56.1 / 8.3 / 16.7 |

Material, any:

| measure | top-1 (answers all) | back-off (production) | expected value, 1 term | conformal, ≤ 2 terms | expected value, ≤ 2 terms | back-off + set | EV 1 + set |
|---|---|---|---|---|---|---|---|
| exact | 72.5 / 7.1 / 20.4 | 66.9 / 4.4 / 12.8 | 65.9 / 4.6 / 13.2 | 70.8 / 6.1 / 17.7 | 69.5 / 6.5 / 18.9 | 67.9 / 4.8 / 13.9 | 66.7 / 5.0 / 14.4 |
| broader | 75.6 / 13.8 / 31.7 | 72.9 / 13.3 / 27.5 | 74.6 / 14.8 / 30.3 | 77.2 / 16.2 / 33.6 | 78.5 / 19.5 / 36.4 | 74.4 / 14.5 / 30.3 | 75.9 / 16.5 / 32.0 |
| narrower | 74.1 / 9.6 / 24.0 | 67.5 / 5.9 / 13.9 | 66.4 / 5.9 / 13.7 | 71.5 / 7.7 / 19.2 | 70.1 / 8.2 / 19.8 | 68.6 / 6.3 / 15.3 | 67.1 / 6.3 / 14.9 |
| synonyms | 72.8 / 7.9 / 20.7 | 66.9 / 4.7 / 12.9 | 66.0 / 5.0 / 13.4 | 70.9 / 6.5 / 17.9 | 69.6 / 6.9 / 19.1 | 67.9 / 5.1 / 14.0 | 66.8 / 5.4 / 14.5 |
| co-labels | 74.1 / 8.4 / 24.3 | 69.0 / 5.9 / 17.0 | 68.7 / 6.1 / 17.7 | 73.0 / 7.7 / 22.2 | 71.7 / 8.0 / 23.0 | 70.1 / 6.3 / 18.2 | 69.6 / 6.5 / 18.9 |
| facets | 73.1 / 9.0 / 20.7 | 67.3 / 6.0 / 12.9 | 66.3 / 6.0 / 13.4 | 71.2 / 7.6 / 17.9 | 70.0 / 8.0 / 19.2 | 68.3 / 6.3 / 14.0 | 67.1 / 6.4 / 14.5 |
| synonyms + co-labels | 74.4 / 9.2 / 24.4 | 69.1 / 6.2 / 17.1 | 68.8 / 6.5 / 17.8 | 73.0 / 8.0 / 22.4 | 71.7 / 8.3 / 23.2 | 70.1 / 6.6 / 18.3 | 69.6 / 7.0 / 19.1 |
| all | 77.8 / 18.4 / 35.8 | 74.1 / 16.4 / 29.1 | 75.5 / 17.6 / 31.3 | 78.4 / 19.3 / 35.8 | 79.5 / 22.2 / 37.6 | 75.6 / 17.7 / 32.1 | 76.7 / 19.3 / 32.9 |
| credit depth 0.5^k | 74.0 / 10.2 / 25.7 | 69.5 / 8.1 / 18.5 | 69.6 / 8.7 / 19.8 | 73.6 / 10.3 / 24.1 | 73.2 / 11.7 / 25.6 | 70.7 / 8.8 / 20.4 | 70.6 / 9.6 / 21.2 |
| credit IC ratio | 74.2 / 10.2 / 25.7 | 70.1 / 7.9 / 19.1 | 70.9 / 8.8 / 20.9 | 74.1 / 10.4 / 24.4 | 74.9 / 12.2 / 27.0 | 71.4 / 8.6 / 20.8 | 72.0 / 9.8 / 22.4 |
| credit full credit | 75.6 / 13.8 / 31.7 | 72.9 / 13.3 / 27.5 | 74.6 / 14.8 / 30.3 | 77.2 / 16.2 / 33.6 | 78.5 / 19.5 / 36.4 | 74.4 / 14.5 / 30.3 | 75.9 / 16.5 / 32.0 |
| credit hierarchical F | 84.1 / 38.8 / 47.1 | 75.5 / 20.1 / 31.5 | 76.3 / 21.1 / 33.4 | 80.2 / 27.4 / 41.2 | 80.9 / 33.0 / 46.8 | 77.1 / 22.3 / 34.5 | 77.5 / 23.1 / 35.2 |

Material, split:

| measure | top-1 (answers all) | back-off (production) | expected value, 1 term | conformal, ≤ 2 terms | expected value, ≤ 2 terms | back-off + set | EV 1 + set |
|---|---|---|---|---|---|---|---|
| exact | 72.5 / 7.1 / 20.4 | 66.9 / 4.4 / 12.8 | 65.9 / 4.6 / 13.2 | 66.5 / 4.7 / 13.5 | 60.8 / 4.6 / 13.4 | 67.4 / 4.6 / 13.3 | 66.3 / 4.8 / 13.8 |
| broader | 75.6 / 13.8 / 31.7 | 72.9 / 13.3 / 27.5 | 74.6 / 14.8 / 30.3 | 72.2 / 13.3 / 28.0 | 67.0 / 13.7 / 27.1 | 73.7 / 13.9 / 28.9 | 75.2 / 15.7 / 31.1 |
| narrower | 74.1 / 9.6 / 24.0 | 67.5 / 5.9 / 13.9 | 66.4 / 5.9 / 13.7 | 67.1 / 5.8 / 14.7 | 61.3 / 6.0 / 14.1 | 68.1 / 6.1 / 14.6 | 66.8 / 6.1 / 14.3 |
| synonyms | 72.8 / 7.9 / 20.7 | 66.9 / 4.7 / 12.9 | 66.0 / 5.0 / 13.4 | 66.6 / 5.0 / 13.6 | 60.9 / 5.0 / 13.6 | 67.4 / 4.9 / 13.5 | 66.4 / 5.2 / 13.9 |
| co-labels | 74.1 / 8.4 / 24.3 | 69.0 / 5.9 / 17.0 | 68.7 / 6.1 / 17.7 | 69.3 / 6.3 / 18.4 | 63.4 / 6.1 / 17.8 | 69.7 / 6.1 / 17.7 | 69.2 / 6.3 / 18.4 |
| facets | 73.1 / 9.0 / 20.7 | 67.3 / 6.0 / 12.9 | 66.3 / 6.0 / 13.4 | 66.9 / 5.7 / 13.6 | 61.1 / 5.8 / 13.6 | 67.8 / 6.2 / 13.5 | 66.7 / 6.2 / 13.9 |
| synonyms + co-labels | 74.4 / 9.2 / 24.4 | 69.1 / 6.2 / 17.1 | 68.8 / 6.5 / 17.8 | 69.3 / 6.6 / 18.4 | 63.4 / 6.5 / 17.9 | 69.7 / 6.4 / 17.9 | 69.3 / 6.8 / 18.5 |
| all | 77.8 / 18.4 / 35.8 | 74.1 / 16.4 / 29.1 | 75.5 / 17.6 / 31.3 | 73.9 / 15.8 / 30.3 | 68.8 / 16.6 / 28.9 | 75.0 / 17.1 / 30.7 | 76.2 / 18.5 / 32.1 |
| credit depth 0.5^k | 74.0 / 10.2 / 25.7 | 69.5 / 8.1 / 18.5 | 69.6 / 8.7 / 19.8 | 69.0 / 8.3 / 19.3 | 63.4 / 8.4 / 18.8 | 70.1 / 8.4 / 19.4 | 70.1 / 9.1 / 20.5 |
| credit IC ratio | 74.2 / 10.2 / 25.7 | 70.1 / 7.9 / 19.1 | 70.9 / 8.8 / 20.9 | 69.5 / 8.3 / 19.6 | 64.3 / 8.5 / 19.5 | 70.8 / 8.2 / 19.9 | 71.4 / 9.3 / 21.6 |
| credit full credit | 75.6 / 13.8 / 31.7 | 72.9 / 13.3 / 27.5 | 74.6 / 14.8 / 30.3 | 72.2 / 13.3 / 28.0 | 67.0 / 13.7 / 27.1 | 73.7 / 13.9 / 28.9 | 75.2 / 15.7 / 31.1 |
| credit hierarchical F | 84.1 / 38.8 / 47.1 | 75.5 / 20.1 / 31.5 | 76.3 / 21.1 / 33.4 | 77.1 / 24.1 / 36.4 | 73.1 / 26.3 / 37.6 | 76.6 / 21.7 / 33.7 | 77.1 / 22.6 / 34.6 |

**Study pooling** (seed 0, `--study_pool`; set credit back-off / expected value 1 term / back-off + set / expected
value ≤ 2 terms, and top-1 exact):

| pooling | biome | feature | material |
|---|---|---|---|
| none | .483 / .516 / .534 / .556; top-1 .655 | .520 / .526 / .529 / .571; .626 | .691 / .694 / .703 / .706; .726 |
| 0.3 | .475 / .533 / .529 / .561; .656 | .528 / .530 / .535 / .575; .628 | .688 / .692 / .700 / .702; .729 |
| 0.6 | .478 / .534 / .536 / .554; .661 | .513 / .526 / .523 / .570; .625 | .685 / .690 / .695 / .696; .727 |

**Findings.**
- Biome: sets help under every rule, average and convention, on all 3 seeds. Back-off + set answers 94.5 % instead of
  75.7 % at the same 90 % accuracy, its added sets are right 89–91 % of the time held out, exact matches are kept,
  and credit gains +5 to +7 points (CI excludes 0). The sets are mostly "host-associated or free-living?".
- Expected value, 1 term (no sets) is a free gain on biome: +5.7 answered, +5.6 exact, +3 to +5 credit; neutral on
  feature, −1 exact on material.
- Feature and material: gains mostly come from the lenient 'any' convention (a reviewer resolves the set). Under
  'split' they are ≤ 3 points, and expected value ≤ 2 terms costs material 6 exact points (it turns single answers
  into sets). Set thresholds for feature do not transfer between projects (63–95 % right at a 90 % target).
- Sets replacing single answers (conformal / expected value ≤ k without fallback) lower exact matches; adding sets only
  where the back-off abstains does not.
- Study pooling: no gain (≤ 1 point either way).

Limits: thresholds are cross-fitted, not split-conformal (no finite-sample guarantee, and samples within a project are
not exchangeable); the atlas is shifted (amplicon, non-Metalog habitats), so the 90 % holds on Metalog-like samples
only; set accuracy is one-of-the-terms; rule scores inherit §15's limits (unreviewed pair kinds, direct ENVO relations).

### Reviewer score, unused ontology terms, masses and flags (2026-11-11)

New outputs: `decisions.tsv.gz` gives each term's summed probability (`masses`, terms ordered by it: the first is the
primary answer, the rest the alternatives) and the set's (`set_mass`); `flags.tsv.gz` gives per sample and slot the
top-1, the unrelated runner-up (the most probable of the next 5 labels that is neither an ancestor nor a descendant of
the top-1 and shares no allowed ancestor with it), `ambiguous_branches` (runner-up probability ≥ `--flag_mass`, 0.2)
and whether gold was a training label; `flags_summary.tsv` summarises them. All earlier methods give the same answers
as before on all 3 seeds (0 of 498,861 decisions differ per seed); the `evr_d<d>` rows match the scratch test of
2026-11-10 within rounding.

**Mean of fold seeds 0–2** (answered / accuracy / exact single term / sets, %; set credit):

| method | biome | feature | material |
|---|---|---|---|
| back-off | 75.7 / 90.3 / 44.9 / 0 ; .472 | 59.1 / 90.1 / 50.3 / 0 ; .521 | 80.8 / 90.2 / 66.9 / 0 ; .686 |
| back-off@onto | 77.3 / 90.5 / 42.5 / 0 ; .473 | 60.0 / 90.4 / 49.7 / 0 ; .523 | 81.0 / 90.1 / 66.6 / 0 ; .686 |
| back-off + set | 94.5 / 90.3 / 45.3 / 17.9 ; .529 | 60.8 / 89.7 / 50.3 / 1.7 ; .529 | 82.7 / 90.0 / 66.9 / 1.8 ; .694 |
| back-off + set@onto | **97.6** / 90.5 / 44.1 / 16.0 ; .543 | **64.1** / 89.9 / 49.7 / 4.1 ; .544 | 82.7 / 89.9 / 66.6 / 1.7 ; .692 |
| expected value ≤ 3 (credit score) | 96.9 / 90.1 / 45.2 / 27.7 ; .565 | 73.8 / 90.2 / 45.2 / 25.9 ; .598 | 88.7 / 90.0 / 51.7 / 30.7 ; .701 |
| reviewer score, d 0.7 | 100 / 89.6 / **48.5** / 26.8 ; .553 | 70.8 / 89.8 / **49.5** / 14.3 ; .579 | 88.3 / 90.0 / **61.9** / 15.3 ; .696 |
| reviewer score, d 0.8 | 100 / 89.6 / 46.2 / 32.6 ; .545 | 72.2 / 90.3 / 47.9 / 20.3 ; .580 | 89.2 / 90.0 / 58.5 / 22.9 ; .683 |
| reviewer score, d 0.9 | 100 / 89.7 / 41.0 / 44.3 ; .515 | 74.3 / 90.5 / 43.6 / 29.0 ; .575 | 90.3 / 90.1 / 52.4 / 33.8 ; .664 |
| reviewer score, d 1 | 100 / 89.7 / 28.2 / 61.5 ; .435 | 74.8 / 90.4 / 41.7 / 31.6 ; .573 | 90.4 / 90.2 / 46.0 / 41.5 ; .651 |

**§15's information credit, mean of seeds 0–2** (micro / macro over learnable labels, %; reviewer picks = 'any',
random pick = 'split'):

| method | biome: reviewer picks ; random pick | feature | material |
|---|---|---|---|
| back-off | 56.3 / 41.1 ; 56.3 / 41.1 | 52.5 / 11.6 ; 52.5 / 11.6 | 70.1 / 19.1 ; 70.1 / 19.1 |
| back-off + set | 69.5 / 49.6 ; 63.2 / 45.5 | 53.6 / 12.8 ; 53.0 / 12.2 | 71.4 / 20.8 ; 70.8 / 19.9 |
| back-off + set@onto | 70.8 / 50.2 ; 65.2 / 46.4 | 55.5 / 15.2 ; 54.1 / 13.6 | 71.2 / 20.9 ; 70.6 / 20.0 |
| expected value ≤ 3 | 74.3 / 57.6 ; 63.1 / 47.6 | 64.2 / 29.2 ; 52.8 / 15.2 | 75.8 / 31.5 ; 63.4 / 19.8 |
| reviewer score, d 0.7 | 75.9 / 58.6 ; **65.3 / 49.8** | 61.5 / 23.3 ; **56.1 / 16.3** | 74.8 / 26.4 ; **69.6 / 20.2** |
| reviewer score, d 0.8 | 76.8 / 59.8 ; 63.7 / 48.2 | 62.8 / 25.9 ; 55.0 / 15.4 | 75.5 / 28.2 ; 67.3 / 18.5 |
| reviewer score, d 0.9 | 78.0 / 61.5 ; 59.5 / 43.9 | 64.7 / 29.7 ; 52.3 / 13.7 | 76.9 / 31.7 ; 63.2 / 17.1 |
| reviewer score, d 1 | **78.7 / 63.4** ; 50.2 / 36.3 | **65.3 / 30.4** ; 51.0 / 13.1 | **77.3 / 32.1** ; 59.3 / 16.4 |

**Ambiguous-branches flag** (`flags_summary.tsv`, mean of seeds; runner-up ≥ 0.2): flagged 6.8 / 7.5 / 5.1 % of
samples (biome / feature / material; range over seeds ≤ 1.6 points), 28.0 / 18.2 / 23.0 % of the back-off abstentions;
when flagged, the top-1 covers gold 47 / 45 / 29 %, the runner-up 23 / 15 / 26 %, one of the two 69 / 60 / 55 %.

- **The reviewer score's d is a dial between single answers and sets.** d 1 maximises the reviewer-picks scores but
  turns most answers into sets (biome exact single 28 %); d 0.7 keeps exact single answers above back-off on biome
  (feature −0.8, material −5 points), beats the credit score (expected value ≤ 3) on exact singles and on random-pick credit for all
  slots, and gives up 1–3 points of reviewer-picks credit on feature / material (biome gains). All at 89.6–90.5 %.
- **Unused ontology terms help back-off + set** on biome (+3.1 answered, +1.4 credit) and feature (+3.3, +1.5);
  material is unchanged. Alone (`backoff@onto`) they add 0.2–1.6 points answered and cost up to 2.4 exact (a climb
  stops at an unused term instead of a label).
- **The flag marks genuine two-branch cases**: for flagged samples the top-1 or the runner-up covers gold 55–69 % of
  the time, against 29–47 % for the top-1 alone, so a 2-option review is worth showing there.

### Reviewer score with unused ontology terms; the rule moves into the pipeline (2026-11-11)

**Unused ENVO / Uberon terms with the reviewer score** (d 0.7 / 0.8, `hierarchy.Closure(answers="ontology")`, fold
seeds 0–1, scratch test `evr_onto.py`; answered / exact / sets / answers using an unused term, %; reviewer-picks ;
random-pick information credit, micro):

| slot | labels only, d 0.7 | unused terms too, d 0.7 | labels only, d 0.8 | unused terms too, d 0.8 |
|---|---|---|---|---|
| biome | 100 / 48.2 / 26.7 / 0 ; 75.7 ; 65.2 | 100 / 47.2 / 22.1 / 19.6 ; 74.9 ; 66.7 | 100 / 46.3 / 32.3 / 0 | 100 / 46.7 / 31.2 / 20.0 |
| feature | 70.8 / 49.3 / 14.3 / 0 ; 61.5 ; 56.0 | 74.5 / **6.0** / 17.4 / **79.1** ; 63.2 ; 57.3 | 72.1 / 47.9 / 20.0 / 0 | 76.5 / 5.4 / 23.7 / 82.3 |
| material | 88.3 / 61.7 / 15.6 / 0 ; 74.9 ; 69.6 | 91.1 / 60.8 / 18.1 / 13.1 ; 76.4 ; 70.4 | 89.7 / 58.7 / 23.5 / 0 | 93.1 / 58.1 / 26.6 / 16.8 |

Not adopted: on feature the rule swaps 79 % of its answers for unused terms that cover the same labels (same mass,
same information content: a tie the candidate order breaks by id), so exact single answers fall from 49 % to 6 %
while the credit hardly moves. Material gains 2.8 points answered for 0.9 exact; worth revisiting with a tie-break
that prefers a label over an unused term covering the same labels.

**In the pipeline** (decisions of 2026-11-11: up to 3 terms, reviewer score d 0.7 for every slot, labels only, sets
and flags in the atlas output, no review queue yet): candidate_sets, set_table, reviewer_value_pick,
unrelated_runner_up and cross_fit moved to `hierarchy.py` (this script imports them); `hierarchy.SetDecoder` is their
vectorised equivalent (inclusion-exclusion over the candidates' pairwise overlaps, exact triples where all three pairs
overlap). `5_evaluate.py` (`--set_max_terms 3 --set_discount 0.7`, the defaults) cross-fits lambda, writes the set
columns of `predictions.tsv.gz`, metrics.json `sets` and calibration.json `sets` (curve per lambda, label counts);
`6_predict_atlas.py` adds `<slot>_answer`, `_answer_p`, `_alternatives`, `_answer_set_p`, `_answer_kind`,
`_runner_up(_p)` and `_ambiguous_branches`. Check on real data: `hierarchy.oof_sets` on this script's out-of-fold
probabilities (seed 0) gives the same answers, masses and lambda per fold as `evr_d0.7` for all 45,351 sample-slots;
decoding costs ~1.5 s per 20,000 samples and slot (~11 min for the 3.44M atlas samples).

### Finer lambda grid; how broad is too broad? (2026-11-12)

**Lambda grid.** `hierarchy.LAMBDAS` now steps by 0.05 up to 5 (before: 0.5 from 2 on). On the first atlas run the
pooled feature curve reached 89.98 % at lambda 2.0, so 2.5 was used: 67.5 % answered out of fold instead of 70.9 %
(now lambda 2.05). Biome (0.95) and material (1.6) do not change; on single seeds the feature lambdas above 2 move to
2.15–2.75. The §21 tables above used the old grid (`ev_m*`, `evr_*` rows where lambda ≥ 2: mostly feature).

**Breadth restrictions on the reviewer score** (scratch `broad_test.py`, d 0.7, lambda cross-fitted for 90 %, mean of
fold seeds 0–2; % of all samples; useful = answered and gold covered by a term carrying ≥ half of gold's information,
min(1, IC(term) / IC(gold)) ≥ 0.5; vague set = a set with a term covering ≥ 20 % of the training samples):

| variant | biome: answered / useful / exact / sets (3 terms) / vague / IC split | feature | material |
|---|---|---|---|
| as now | 100 / 63.9 / 48.5 / 26.8 (9.1) / 21.2 / 55.2 | 71.5 / 62.4 / 49.6 / 14.8 (2.9) / 3.0 / 55.7 | 88.3 / 73.4 / 61.9 / 15.3 (5.2) / 3.7 / 68.0 |
| ≤ 2 terms | 98.4 / 63.2 / 47.5 / 26.3 / 19.6 / 54.9 | 69.4 / 61.1 / 49.5 / 13.1 / 2.6 / 55.2 | 87.6 / 73.2 / 62.2 / 14.2 / 3.1 / 68.4 |
| coverage counts only if useful (credit ≥ 0.3) | 97.1 / 64.6 / 45.5 / 28.0 / 21.4 / 53.4 | 71.3 / 62.3 / 49.6 / 14.6 / 3.0 / 55.6 | 87.2 / 73.5 / 62.1 / 14.5 / 2.3 / 68.0 |
| coverage counts only if useful (credit ≥ 0.5) | 72.6 / 61.8 / 43.1 / 13.4 / 4.3 / 47.5 | 69.7 / 61.6 / 49.7 / 13.1 / 2.9 / 55.3 | 83.6 / 72.7 / 62.5 / 13.4 / 1.7 / 67.1 |
| no term ≥ 20 % of samples in a set | 84.3 / 57.7 / 47.1 / 7.8 / 0 / 51.1 | 69.9 / 61.0 / 50.6 / 11.7 / 0 / 55.6 | 87.8 / 73.5 / 63.0 / 12.6 / 0 / 68.6 |
| a set covers ≤ 50 % of samples | 94.1 / 63.8 / 47.4 / 20.3 / 14.1 / 53.9 | 71.5 / 62.3 / 49.7 / 14.7 / 2.9 / 55.7 | 88.0 / 73.4 / 62.1 / 14.3 / 2.2 / 68.1 |

No restriction gives clearly more useful answers (best: κ 0.3 on biome, +0.7, but −3.0 exact and −1.8 IC split);
the others turn answers into abstentions at the same 90 % accuracy. The
reviewer score already prices breadth on the worth side (a broad term earns little credit); a broad term enters a set
only when the probability it adds is worth more than the 30 % discount, i.e. the model does not know the finer answer.
The one principled change, counting coverage only where the answer is informative (credit ≥ κ), changes little at
κ 0.3 and costs biome 27 points answered at κ 0.5. Kept as is; broad sets are better handled in the display (masses,
the flag, 3-term biome sets shown as "realm unknown").


## Verification (2026-10-05 review)

Every pipeline step was re-run with the reviewed code and compared with the production outputs:

| check | result |
|---|---|
| step 1 term table, step 2b flags / clean / gold sets / review / summary, step 3 `.npz`, step 6c controls | byte-identical |
| step 2 training set (58,365 rows) | byte-identical |
| step 5, fold seed 0, all methods: reviewed vs original code (same machine) | metrics and predictions byte-identical |
| step 5, original code: this machine vs the production run | top-1 identical; 3 tie-dependent knn_study metrics differ in the 4th decimal; confidences within 2e-15 |
| step 6 atlas (prototype + back-off, 3.44M samples) | byte-identical content |
| step 6b on 50,000 random atlas samples + the held-out calibration | identical |
| step 7 `fit`; `rerank_pilot.py score` / `vote` | identical to the stored `rerank_params.json` / original code |
| `verify_atlas_methods.py` (step 6 streaming == step 5 functions, 50,100-sample mini atlas) | OK for linear / prototype / knn_study on all slots: identical top-1 and back-off, differences ≤ 1e-4 (4-decimal rounding of the outputs) |
| step 2b `audit_review.tsv` (2026-10-12) | same rows; tied rows came out in another order in a run on the Mac (the sort was not stable across pandas versions); now sorted by n_hit, id, category |
| step 1 `parse_owl` keeps regional `en-*` synonyms (2026-10-12) | +32 synonyms on 23 FOODON terms (e.g. `yoghurt`, `cornflour`, `courgette flower`, `pak choi`); no Metalog label is among them. Steps 2 / 2b with the new table: byte-identical (training set, clean and gold sets, flags). After embedding the 23 new texts (`4_embed_terms.py`, appended to the term-vector file; cosine old vs new text 0.71 for cracker to 0.99 for yogurt) and re-running step 5 (seed 0, all methods): `metrics.json` and `calibration.json` byte-identical; every closed-vocabulary method (production `prototype`, `linear`, knn, back-off) identical row by row; open-vocabulary methods: 21 of 544,212 rows reorder near-tied candidates (2 top-1s swap between the ENVO and Uberon terms both named `trophosome`), prototype_open confidences move by ≤ 7e-6 (the all-term mean shifts); none of the 23 terms enters any top 5. `confidence_checks.py` zero-shot over all terms: identical. Outputs: `experiments/en_synonyms/` |
| §18 `human_biome.py compare`, run twice | byte-identical outputs; variant step 5 vs the current one on the same machine: feature / material predictions identical |
| experiments, reviewed vs original code: `gold_check`, `coverage_check`, `coarsen_labels`, `project_groups`, `hierarchical_backoff` | identical (`term_to_coarse_biome.tsv`: same rows, tie order differed; the sort is now deterministic) |
| `analyses.py` | identical except `granularity` for feature / material at min_support 300 (and material at 100): the bug fix keeps coarsening inside ENVO / Uberon, e.g. material @300: 42 labels, top-1 0.779 (was 31 labels, 0.782) |
| `draft_biome_label_map.py` (2026-10-27, on the Mac) | identical to the previous version of the script on all 55 biome rows; vs the stored `clean/biome_label_map.tsv`: same to_id, status and evidence, only the example sample text differs (an earlier sample order); rows tied on n_samples are now ordered by id. The flags / per-study / LLM columns are additions |
| `set_valued.py` (2026-11-09) | reproduces the session analysis behind §21 (claude/set-valued-answers.md): summary identical, rule scores within 5e-5 (4-decimal rounding); conformal, 1 term == back-off on every seed; 63 tests (unit, integration, 19 mutations) |
| `set_valued.py` reviewer score, `--answers ontology`, masses and flags (2026-11-11) | earlier methods unchanged on seeds 0–2 (0 of 498,861 decisions differ per seed; summary and rule scores identical); `evr_d<d>` matches the scratch test (`ev_reviewer.py`) within 4-decimal rounding; 86 tests (47 unit, 12 integration, 26 + 1 mutations) |
| set answers in steps 5–6 (`hierarchy.SetDecoder`, 2026-11-11) | `hierarchy.oof_sets` on `set_valued.py`'s seed-0 probabilities = `evr_d0.7`: identical answers, masses and lambda per fold for all 45,351 sample-slots; `SetDecoder` = the per-sample reference on a random two-parent DAG (4 settings x 4 lambdas); set_valued tests unchanged after the move (59 + 28 with the moved mutations); new: 32 hierarchy unit tests and 12 mutations, step 5 +5 tests and 3 mutations, step 6 +8 tests and 4 mutations |
