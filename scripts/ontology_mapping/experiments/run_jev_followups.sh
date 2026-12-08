#!/usr/bin/env bash
# Jev follow-up experiments (README 7d, experiments/jev_followups.py). Run from scripts/ontology_mapping:
#   bash experiments/run_jev_followups.sh            # everything: API runs (Jev + gpt-4.1-mini), then the scores
#   bash experiments/run_jev_followups.sh score      # the scores only (no API calls)
#   bash experiments/run_jev_followups.sh gpt_pass2  # GPT second pass over Jev's top 5 (both sets, gpt-4.1-mini and
#                                                    # gpt-5.1, ~$4.5), then the scores
#   bash experiments/run_jev_followups.sh open_similar  # retrieve-then-choose with 5 similar labelled samples of
#                                                    # other studies in the request (both sets, Jev, ~$1.4), then the scores
#   bash experiments/run_jev_followups.sh pass2_open # a second pass over the top 5 of retrieve-then-choose with
#                                                    # similar samples, with / without an example per option (~$0.55)
#   bash experiments/run_jev_followups.sh topdown_open  # top-down over open vocabularies (jev_open_topdown.py): biome
#                                                    # branch / whole ENVO+UBERON / climb-M covers, 3 starts (~$4)
#   bash experiments/run_jev_followups.sh topdown_curated  # top-down from a curated top layer
#                                                    # (experiments/curated_top_layer.tsv), is_a vs is_a + part_of links,
#                                                    # and the whole ontology with is_a + part_of (feature, material; ~$2)
#   bash experiments/run_jev_followups.sh final_choice  # a final Choice over the stored walks' candidates
#                                                    # (jev_final_choice.py): 4 arms in one request, plain state and
#                                                    # + similar samples, both sets (~$0.8), then its score
#   bash experiments/run_jev_followups.sh new_terms  # labels no other study used (jev_new_terms.py): a Choice over
#                                                    # new terms only, and new terms + the final Choice's seen pick
#                                                    # (needs final_choice first; both sets, 2 states, ~$0.9)
#   bash experiments/run_jev_followups.sh walk_v2    # the walk with eleven switchable changes (jev_walk_v2.py,
#                                                    # claude/jev-walk-v2-design.md), stage 1, on the unseen-label set
#                                                    # by default: freeze the lockbox, build the set (labels used by <= 4
#                                                    # studies held out; ~1,350 samples, 488 label-study pairs), paper
#                                                    # summaries of its studies (gpt-5.1, ~$5-8), base, full and the 11
#                                                    # add-one arms (~$11 of Jev), then the score
#   LOO_MULT=2 bash experiments/run_jev_followups.sh walk_v2_loo  # stage 2: the 11 leave-one-out arms at LOO_MULT x
#                                                    # the budget (where full@kx stops improving in the stage 1 score):
#                                                    # ~$14 (1x), ~$28 (2x), ~$41 (3x) on the unseen-label set
#   [LAYER_SETS="gated random"] bash experiments/run_jev_followups.sh walk_v2_layers  # before stage 1: base walk, old layer
#                                                    # (curated trees), semantic slot graph, semantic + slot guidance
#                                                    # (material only), compared on golds valid for their slot; per
#                                                    # set ~$0.7 + ~$0.85 + ~$0.3 of Jev; pilots built first if missing
#   [FINAL_SETS="unseen"] bash experiments/run_jev_followups.sh walk_v2_finals  # step 2: final Choices only over the
#                                                    # stored base walks: w30 / w10 / rrf10 / rrf20 x 3 orders (~$4)
#   [GRADED_SETS="unseen"] bash experiments/run_jev_followups.sh graded  # one relation question per candidate over a
#                                                    # wider pool (set-valued design; ~$1.5-2.5 per set)
#   bash experiments/run_jev_followups.sh imagined_free    # (no API) merged label + imagined rankings; imagined
#                                                    # prototypes for unseen terms in the supervised model
#   LOOKAHEAD_RANKING=<ranking> bash experiments/run_jev_followups.sh lookahead_proto  # look-ahead ranked by imagined
#                                                    # samples (unseen set, ~$1)
#   bash experiments/run_jev_followups.sh walk_v2_induced  # embedding-induced DAG traversal on unseen labels:
#                                                    # K=1000 / 2000 retrieved-only and K=1000 closure-answer graphs,
#                                                    # then pair-macro scoring against the full semantic graph (~$2.0)
#   bash experiments/run_jev_followups.sh walk_v2_agentic  # redesigned code-managed navigation memory on the full
#                                                    # semantic graph: path-local; + symmetric final evidence; + soft
#                                                    # verification, then pair-macro scoring against the stateless base
#   LOCKBOX_ARM=full LOCKBOX_MULT=3 bash experiments/run_jev_followups.sh walk_v2_lockbox  # confirmation, once, at
#                                                    # the end: base and the frozen configuration on the lockbox set
#                                                    # (430 samples, 34 unseen-label pairs; ~$2), then its score
#   WALK_SETS="gated random" bash experiments/run_jev_followups.sh walk_v2  # the same on the two pilots (all labels:
#                                                    # Metalog's conventions; ~$25 stage 1, ~$28-70 stage 2). Every
#                                                    # run skips arms whose output is complete with the same settings,
#                                                    # and Jev answers come from the cache: nothing is paid twice.
# The inputs in $J/followups/ were built with `jev_followups.py candidates / open` (commands in README 7d).
# Resumable: Jev answers are cached in $J/jev_cache.jsonl and rerank_pilot.py run skips answered samples, so a rerun
# after an interruption only sends what is missing. Jev key: ~/MicrobeAtlasProject/jev_api_key_lab (the lab-funded
# key, from 2026-12; ~/MicrobeAtlasProject/jev_api_key before); OpenAI key:
# ~/MicrobeAtlasProject/my_api_key. Estimated cost: Jev ~$3, gpt-4.1-mini ~$2.8.
set -euo pipefail
X=~/MicrobeAtlasProject/ontology_mapping/experiments; R=$X/rerank; J=$X/jev; F=$J/followups; O=$F/results
SEM=$F/inputs_semantic.json  # walk v2 inputs: the semantic slot graph (semantic_slot_graph.md; chosen 2026-12-02)
sem_inputs() {  # (no API, no embeddings) made when missing; walk_v2_layers always rebuilds it (same TSVs: same file)
  [ -f $SEM ] || python3 experiments/jev_walk_v2.py semantic_inputs --inputs $F/inputs_gated_topdown_open.json --output $SEM
}
mkdir -p $O
LM=~/MicrobeAtlasProject/metalog/clean/previous_2026-10-01/biome_label_map.tsv
jev() { python3 experiments/jev_pilot.py run --arm flat --cache $J/jev_cache.jsonl "$@"; }

if [ "${1:-all}" = "gpt_pass2" ]; then
  # 3b. the second pass over Jev's whole-vocabulary top 5 by GPT instead of Jev (same candidate files)
  for SET in gated random; do for M in gpt-4.1-mini gpt-5.1; do
    python3 experiments/rerank_pilot.py run --pilot $F/${SET}_jevtop5.jsonl --model $M --output $O/${M}_${SET}_jevtop5.jsonl
  done; done
fi

if [ "${1:-all}" = "open_similar" ]; then
  # 4c. the open Choice with similar labelled samples (inputs: jev_followups.py open --similar 5, README 7d)
  for SET in gated random; do
    jev --pilot $F/${SET}_open_similar.jsonl --inputs $F/inputs_${SET}_open_similar.json --questions rerank \
      --output $O/${SET}_open_similar.jsonl
  done
fi

if [ "${1:-all}" = "pass2_open" ]; then
  # 4f. second pass over the open Choice's top 5 (inputs: jev_followups.py pass2, README 7d); the similar samples stay in
  # the state; ex = each option with an example sample of another study (none for a term no study used), noex = none
  for SET in gated random; do for V in ex noex; do
    jev --pilot $F/${SET}_open_similar_pass2_$V.jsonl --inputs $F/inputs_${SET}_open_similar.json --questions rerank fits \
      --output $O/${SET}_open_similar_pass2_$V.jsonl
  done; done
fi

if [ "${1:-all}" = "topdown_open" ]; then
  # 5. top-down over open vocabularies (README 7d): build (no API; the training set and term vectors), then the walks
  for SET in gated random; do
    P=$R/pilot_k5anc.jsonl; [ $SET = random ] && P=$J/pilot_all_k5anc.jsonl
    [ -f $F/${SET}_topdown_open.jsonl ] || python3 experiments/jev_open_topdown.py build --pilot $P \
      --inputs $F/inputs_${SET}_open_similar.json --open_pilot $F/${SET}_open_similar.jsonl \
      --open_responses $O/${SET}_open_similar.jsonl --label_map $LM \
      --output $F/${SET}_topdown_open.jsonl --inputs_out $F/inputs_${SET}_topdown_open.json
    for A in "auto root" "auto lca_proto3" "auto lca_open5" "climb300 root" "climb1000 root"; do
      set -- $A
      python3 experiments/jev_open_topdown.py run --pilot $F/${SET}_topdown_open.jsonl \
        --inputs $F/inputs_${SET}_topdown_open.json --tree $1 --start $2 --cache $J/jev_cache.jsonl \
        --output $O/${SET}_td_$1_$2.jsonl
    done
  done
  set -- topdown_open
fi

if [ "${1:-all}" = "topdown_curated" ]; then
  # 5b. curated top layer + ontology trees below its anchors; part_of links from ENVO and UBERON (uberon-basic.obo)
  for SET in gated random; do
    python3 experiments/jev_open_topdown.py add_links --inputs $F/inputs_${SET}_topdown_open.json
    for A in "curated isa" "curated both" "auto both"; do
      set -- $A
      N=$1; [ $2 = both ] && N=${1}_both
      python3 experiments/jev_open_topdown.py run --pilot $F/${SET}_topdown_open.jsonl \
        --inputs $F/inputs_${SET}_topdown_open.json --tree $1 --links $2 --start root --slots feature material \
        --cache $J/jev_cache.jsonl --output $O/${SET}_td_${N}_root.jsonl
    done
  done
  set -- topdown_curated
fi

if [ "${1:-all}" = "final_choice" ]; then
  # 5c. a final Choice over the candidates of the stored walks (biome: biome branch; feature / material: curated, is_a):
  # walk / walk + broader terms / walk + retrieve-then-choose top 5 / both, one request per sample; plain state, then
  # + the 5 similar samples retrieve-then-choose saw
  for SET in gated random; do
    for ST in plain similar; do
      python3 experiments/jev_final_choice.py run --pilot $F/${SET}_topdown_open.jsonl \
        --inputs $F/inputs_${SET}_topdown_open.json $F/inputs_${SET}_open_similar.json \
        --walk biome=$O/${SET}_td_auto_root.jsonl feature=$O/${SET}_td_curated_root.jsonl material=$O/${SET}_td_curated_root.jsonl \
        --state $ST --similar_pilot $F/${SET}_open_similar.jsonl --api_key_path ~/MicrobeAtlasProject/jev_api_key_lab \
        --cache $J/jev_cache.jsonl --output $O/${SET}_final_$ST.jsonl
    done
  done
  set -- final_choice
fi

if [ "${1:-all}" = "new_terms" ]; then
  # 5d. new-term candidates (walk + retrieve-then-choose top 20 + terms written in the metadata, minus every term other
  # studies use): a Choice over them only, and one with the final Choice's seen pick added
  for SET in gated random; do
    for ST in plain similar; do
      python3 experiments/jev_new_terms.py run --set $SET --state $ST --api_key_path ~/MicrobeAtlasProject/jev_api_key_lab \
        --cache $J/jev_cache.jsonl --output $O/${SET}_new_$ST.jsonl
    done
  done
  set -- new_terms
fi

# 5e. walk v2 (jev_walk_v2.py): WALK_SETS = unseen (default: the unseen-label set), and / or gated random (the pilots)
v2_files() {  # SET -> P (its pilot) and HOLD (the held-out labels option, unseen set only)
  if [ "$1" = unseen ]; then P=$F/unseen_walk_v2.jsonl; HOLD="--holdout $F/heldout_labels.json"
  else P=$F/${1}_walk_v2.jsonl; HOLD=""; fi
}
if [ "${1:-all}" = "walk_v2" ] || [ "${1:-all}" = "walk_v2_loo" ]; then
  SETS=${WALK_SETS:-unseen}
  # the confirmation set, frozen before any v2 result: studies whose project group no pilot touched (kept if present)
  [ -f $F/lockbox_studies.tsv ] || python3 experiments/jev_walk_v2.py lockbox --pilots $R/pilot.jsonl $R/pilot_k10.jsonl \
    $R/pilot_k5anc.jsonl $J/pilot_all_k5anc.jsonl $F/gated_topdown_open.jsonl $F/random_topdown_open.jsonl \
    --output $F/lockbox_studies.tsv
  for SET in $SETS; do  # the inputs (no API; skipped when present)
    if [ $SET = unseen ]; then
      [ -f $F/unseen_walk_v2.jsonl ] || python3 experiments/jev_walk_v2.py build_unseen \
        --inputs $F/inputs_gated_topdown_open.json --lockbox $F/lockbox_studies.tsv \
        --output $F/unseen_walk_v2.jsonl --heldout_out $F/heldout_labels.json
    else
      [ -f $F/${SET}_walk_v2.jsonl ] || python3 experiments/jev_walk_v2.py build --pilot $F/${SET}_topdown_open.jsonl \
        --inputs $F/inputs_${SET}_topdown_open.json --biome_rank $F/${SET}_biome_rank.json --output $F/${SET}_walk_v2.jsonl
    fi
  done
  # sample side: one paper summary per study of the chosen sets (NCBI + OpenAI; studies already done are skipped)
  python3 experiments/jev_papers.py fetch --pilots $(for SET in $SETS; do v2_files $SET; echo $P; done) \
    --output $F/papers_raw.jsonl
  python3 experiments/jev_papers.py summarize --raw $F/papers_raw.jsonl --output $F/paper_summaries.jsonl --dry_run
  python3 experiments/jev_papers.py summarize --raw $F/papers_raw.jsonl --output $F/paper_summaries.jsonl
  sem_inputs
  if [ "$1" = walk_v2 ]; then  # stage 1: base, full, add-one (base first)
    ARMS="base full +full_text +paper +full_terms +parents +part_of +average +merge +bestfirst +calibration +lookahead +shortcuts"
    EXTRA=""
  else  # stage 2: leave-one-out at LOO_MULT x the budget (scored at 1x .. LOO_MULT x against full at the same budgets)
    M=${LOO_MULT:?set LOO_MULT=1, 2 or 3: the budget where full@kx stops improving in the walk_v2 score}
    ARMS="-full_text -paper -full_terms -parents -part_of -average -merge -bestfirst -calibration -lookahead -shortcuts"
    EXTRA="--budget_mult $M --checkpoints $(seq 1 $M)"
  fi
  for SET in $SETS; do
    v2_files $SET
    for A in $ARMS; do
      python3 experiments/jev_walk_v2.py run --arm=$A --pilot $P $HOLD --inputs $SEM \
        --papers $F/paper_summaries.jsonl $EXTRA --cache $J/jev_cache.jsonl --output $O/${SET}_v2_${A}.jsonl
    done
  done
  set -- walk_v2
fi

if [ "${1:-all}" = "walk_v2_layers" ]; then
  # 5e, before the expensive arms: the base walk over the old top layer (curated trees) vs the semantic slot graph
  # (semantic_slot_graph.py), + the semantic layer with slot guidance (material only), scored on the golds valid for
  # their slot. LAYER_SETS = unseen (default) and / or gated random (the pilots: all labels, Metalog's conventions).
  [ -f $F/lockbox_studies.tsv ] || python3 experiments/jev_walk_v2.py lockbox --pilots $R/pilot.jsonl $R/pilot_k10.jsonl \
    $R/pilot_k5anc.jsonl $J/pilot_all_k5anc.jsonl $F/gated_topdown_open.jsonl $F/random_topdown_open.jsonl \
    --output $F/lockbox_studies.tsv
  python3 experiments/jev_walk_v2.py semantic_inputs --inputs $F/inputs_gated_topdown_open.json --output $SEM
  for SET in ${LAYER_SETS:-unseen}; do
    if [ $SET = unseen ]; then
      [ -f $F/unseen_walk_v2.jsonl ] || python3 experiments/jev_walk_v2.py build_unseen \
        --inputs $F/inputs_gated_topdown_open.json --lockbox $F/lockbox_studies.tsv \
        --output $F/unseen_walk_v2.jsonl --heldout_out $F/heldout_labels.json
    else
      [ -f $F/${SET}_walk_v2.jsonl ] || python3 experiments/jev_walk_v2.py build --pilot $F/${SET}_topdown_open.jsonl \
        --inputs $F/inputs_${SET}_topdown_open.json --biome_rank $F/${SET}_biome_rank.json --output $F/${SET}_walk_v2.jsonl
    fi
    v2_files $SET
    python3 experiments/jev_walk_v2.py run --arm=base --pilot $P $HOLD --inputs $F/inputs_gated_topdown_open.json \
      --papers $F/paper_summaries.jsonl --cache $J/jev_cache.jsonl --output $O/${SET}old_v2_base.jsonl
    python3 experiments/jev_walk_v2.py run --arm=base --pilot $P $HOLD --inputs $F/inputs_semantic.json \
      --papers $F/paper_summaries.jsonl --cache $J/jev_cache.jsonl --output $O/${SET}sem_v2_base.jsonl
    python3 experiments/jev_walk_v2.py run --arm=base --pilot $P $HOLD --inputs $F/inputs_semantic.json --slot_guidance \
      --slots material --papers $F/paper_summaries.jsonl --cache $J/jev_cache.jsonl --output $O/${SET}semg_v2_base.jsonl
    python3 experiments/jev_walk_v2.py compare_layers --pilot $P $HOLD --slot_graph $F/inputs_semantic.json \
      --layer old=$F/inputs_gated_topdown_open.json,$O/${SET}old_v2_base.jsonl \
              semantic=$F/inputs_semantic.json,$O/${SET}sem_v2_base.jsonl \
              semantic_guided=$F/inputs_semantic.json,$O/${SET}semg_v2_base.jsonl --output $O/compare_layers_${SET}.json
  done
  exit 0
fi

if [ "${1:-all}" = "walk_v2_finals" ]; then
  # 5e step 2 (codex-cited-papers-review.md, jev-conformal-sets-results.md): new final Choices over the stored base
  # walks of the semantic layer (no walk question again): candidate lists w30 (the walk's own), w10, rrf10, rrf20
  # (walk fused with retrieval), 3 option orders each, with and without the similar samples. ~$4 of Jev for the three
  # sets. FINAL_SETS = unseen gated random (default). Then the score (no API): jev_conformal.py --finals.
  sem_inputs
  for SET in ${FINAL_SETS:-unseen gated random}; do
    v2_files $SET
    [ -f $O/${SET}sem_v2_base.jsonl ] || { echo "missing $O/${SET}sem_v2_base.jsonl: run walk_v2_layers first"; exit 1; }
    python3 experiments/jev_walk_v2.py finals --pilot $P $HOLD --responses $O/${SET}sem_v2_base.jsonl --inputs $SEM \
      --cache $J/jev_cache.jsonl --output $O/${SET}_finals.jsonl
  done
  python3 experiments/jev_conformal.py --finals --sets ${FINAL_SETS:-unseen gated random}
  exit 0
fi

if [ "${1:-all}" = "walk_v2_induced" ]; then
  # The raw retrieval K is applied before slot filtering. Biome has only 127 valid answers, so K=50 is sufficient.
  # These are development runs, never the frozen lockbox. Override with INDUCED_VARIANTS if only one is wanted.
  # Keep this experiment's cache separate: the historical shared cache is several GB and slow to load.
  ICACHE=${INDUCED_CACHE:-$J/jev_cache_induced_dag.jsonl}
  sem_inputs
  for SET in ${INDUCED_SETS:-unseen}; do
    v2_files $SET
    [ -f $O/${SET}sem_v2_base.jsonl ] || { echo "missing $O/${SET}sem_v2_base.jsonl: run walk_v2_layers first"; exit 1; }
    RESP=""
    for SPEC in ${INDUCED_VARIANTS:-retrieved1000 retrieved2000 closure1000}; do
      case $SPEC in
        retrieved1000) MODE=retrieved; K="biome=50 feature=1000 material=1000" ;;
        retrieved2000) MODE=retrieved; K="biome=50 feature=2000 material=2000" ;;
        closure1000)   MODE=closure;   K="biome=50 feature=1000 material=1000" ;;
        *) echo "unknown induced variant $SPEC"; exit 1 ;;
      esac
      OUT=$O/${SET}_v2_induced_${SPEC}.jsonl
      python3 experiments/jev_walk_v2.py run --arm=base --pilot $P $HOLD --inputs $SEM \
        --induced_k $K --induced_answers $MODE --cache $ICACHE --output $OUT
      RESP="$RESP $SPEC=$OUT"
    done
    python3 experiments/jev_induced_dag.py --score --pilot $P --inputs $SEM \
      --baseline $O/${SET}sem_v2_base.jsonl --responses $RESP \
      --output $O/induced_dag_score_${SET}.json
  done
  exit 0
fi

if [ "${1:-all}" = "walk_v2_agentic" ]; then
  # Jev makes only typed branch / fit judgments; code owns the persistent memory and verify truth table.
  ACACHE=${AGENTIC_CACHE:-$J/jev_cache_agentic.jsonl}
  sem_inputs
  for SET in ${AGENTIC_SETS:-unseen}; do
    v2_files $SET
    [ -f $O/${SET}sem_v2_base.jsonl ] || { echo "missing $O/${SET}sem_v2_base.jsonl: run walk_v2_layers first"; exit 1; }
    RESP=""
    for MODE in ${AGENTIC_VARIANTS:-path path_final path_verify}; do
      OUT=$O/${SET}_v2_agentic_${MODE}.jsonl
      python3 experiments/jev_walk_v2.py run --arm=base --pilot $P $HOLD --inputs $SEM \
        --agentic_state $MODE --cache $ACACHE --output $OUT
      RESP="$RESP $MODE=$OUT"
    done
    python3 experiments/jev_induced_dag.py --score --pilot $P --inputs $SEM \
      --baseline $O/${SET}sem_v2_base.jsonl --responses $RESP \
      --output $O/agentic_score_${SET}.json
  done
  exit 0
fi

if [ "${1:-all}" = "graded" ]; then
  # set-valued design (set-valued-design-graded-acceptability.md): one relation question per candidate (exact /
  # broader / too specific / related / unrelated, two wordings) over walk + retrieval + imagined-sample prototypes +
  # study-mates + broader terms, + one "does any fit?" Noul; GRADED_SETS = unseen (default). ~$1.5-2.5 per set.
  sem_inputs
  for SET in ${GRADED_SETS:-unseen}; do
    v2_files $SET
    [ -f $O/${SET}sem_v2_base.jsonl ] || { echo "missing $O/${SET}sem_v2_base.jsonl: run walk_v2_layers first"; exit 1; }
    [ -f $F/prototype_ranks_${SET}.json ] || python3 experiments/prototype_recall.py --sets $SET \
      --output $O/prototype_recall_${SET}.json --export $F/prototype_ranks_${SET}.json
    G="--set $SET --pilot $P $HOLD --responses $O/${SET}sem_v2_base.jsonl --inputs $SEM --proto_ranks $F/prototype_ranks_${SET}.json"
    python3 experiments/jev_graded.py run $G --fake --dry_run --output $O/${SET}_graded.jsonl
    python3 experiments/jev_graded.py run $G --cache $J/jev_cache.jsonl --output $O/${SET}_graded.jsonl
    python3 experiments/jev_graded.py score --pilot $P --responses $O/${SET}sem_v2_base.jsonl \
      --graded $O/${SET}_graded.jsonl --output $O/graded_score_${SET}.json
  done
  exit 0
fi

if [ "${1:-all}" = "imagined_free" ]; then
  # imagined-sample follow-ups 1-2 (no API; free-tests-pooling-and-prototypes.md): merged rankings (label + imagined)
  # on unseen + pilots; imagined-sample prototypes for terms without training samples in the supervised model
  python3 experiments/prototype_recall.py --output $O/prototype_recall_merges.json
  python3 experiments/open_prototypes.py --output $O/open_prototypes.json
  exit 0
fi

if [ "${1:-all}" = "lookahead_proto" ]; then
  # imagined-sample follow-up 3: the walk's look-ahead ("narrower terms closest to the sample") ranked by
  # LOOKAHEAD_RANKING instead of label_syn retrieval; unseen set; base replays from the cache (it never reads the
  # ranking), +lookahead is new (~$1). Compare with unseen_v2_+lookahead.jsonl (label_syn ranking, stage 1).
  R=${LOOKAHEAD_RANKING:?set LOOKAHEAD_RANKING, e.g. rrf:label_syn+label_llm_kw_parents (from imagined_free)}
  sem_inputs
  python3 experiments/prototype_recall.py --sets unseen --output $O/prototype_recall_lookahead.json \
    --export_pilot "unseen=$R=$F/unseenproto_walk_v2.jsonl"
  for A in base +lookahead; do
    python3 experiments/jev_walk_v2.py run --arm=$A --pilot $F/unseenproto_walk_v2.jsonl --holdout $F/heldout_labels.json \
      --inputs $SEM --papers $F/paper_summaries.jsonl --cache $J/jev_cache.jsonl --output $O/unseenproto_v2_$A.jsonl
  done
  python3 experiments/jev_walk_v2.py score --pilots unseenproto=$F/unseenproto_walk_v2.jsonl --holdout $F/heldout_labels.json \
    --inputs $SEM --slot_graph $SEM --responses $O/unseenproto_v2_base.jsonl $O/unseenproto_v2_+lookahead.jsonl \
    --primary_arm +lookahead --output $O/score_walk_v2_unseenproto.json
  exit 0
fi

if [ "${1:-all}" = "walk_v2_lockbox" ]; then
  # 5e, confirmation: base and the configuration frozen from the development results, once, on the lockbox studies
  A=${LOCKBOX_ARM:?set LOCKBOX_ARM to the frozen configuration (e.g. full or -calibration)}; M=${LOCKBOX_MULT:-3}
  [ -f $F/lockbox_walk_v2.jsonl ] || python3 experiments/jev_walk_v2.py build_lockbox \
    --inputs $F/inputs_gated_topdown_open.json --holdout $F/heldout_labels.json --output $F/lockbox_walk_v2.jsonl
  sem_inputs
  python3 experiments/jev_papers.py fetch --pilots $F/lockbox_walk_v2.jsonl --output $F/papers_raw.jsonl
  python3 experiments/jev_papers.py summarize --raw $F/papers_raw.jsonl --output $F/paper_summaries.jsonl
  for X in base $A; do
    python3 experiments/jev_walk_v2.py run --confirm --arm=$X --pilot $F/lockbox_walk_v2.jsonl \
      --holdout $F/heldout_labels.json --inputs $SEM --papers $F/paper_summaries.jsonl \
      --budget_mult $M --checkpoints $(seq 1 $M) --cache $J/jev_cache.jsonl --output $O/lockbox_v2_${X}.jsonl
  done
  python3 experiments/jev_walk_v2.py score --pilots lockbox=$F/lockbox_walk_v2.jsonl --holdout $F/heldout_labels.json \
    --inputs $SEM --slot_graph $SEM --responses $O/lockbox_v2_base.jsonl $O/lockbox_v2_$A.jsonl \
    --primary_arm $A --print_subsets all "unseen labels" "seen labels" --output $O/score_walk_v2_lockbox.json
  exit 0
fi

if [ "${1:-all}" = "all" ]; then
  # 1. Jev on exactly the top-5 candidates GPT-5.1 saw (round 2)
  jev --pilot $R/pilot.jsonl --inputs $J/inputs.json --questions rerank fits --output $O/gated_top5.jsonl
  for SET in gated random; do
    I=$J/inputs.json; [ $SET = random ] && I=$J/inputs_all.json
    # 2. reranking the prototype's candidates + 3 new terms from each source
    for S in jev_vocab prototype retrieval; do
      jev --pilot $F/${SET}_plus_${S}3.jsonl --inputs $I --questions rerank fits --output $O/${SET}_plus_${S}3.jsonl
    done
    # 3. a second pass over Jev's own whole-vocabulary top 3 / 5
    for K in 3 5; do
      jev --pilot $F/${SET}_jevtop${K}.jsonl --inputs $I --questions rerank fits --output $O/${SET}_jevtop${K}.jsonl
    done
    # 4. retrieve, then choose, over the whole ontology
    jev --pilot $F/${SET}_open.jsonl --inputs $F/inputs_${SET}_open.json --questions rerank --output $O/${SET}_open.jsonl
  done
  # 2b. gpt-4.1-mini on the same augmented candidates (gated samples, as in round 3)
  for S in jev_vocab prototype retrieval; do
    python3 experiments/rerank_pilot.py run --pilot $F/gated_plus_${S}3.jsonl --model gpt-4.1-mini --output $O/gpt-4.1-mini_gated_plus_${S}3.jsonl
  done
fi

cmp() { python3 experiments/jev_followups.py compare "$@"; }
echo; echo "######## 1. Jev vs GPT on the same candidates (gated samples)"
cmp --output $O/compare_vs_gpt.json --runs \
  prototype=$R/pilot.jsonl,-,prototype \
  jev_top5=$R/pilot.jsonl,$O/gated_top5.jsonl,rerank \
  gpt-5.1_top5=$R/pilot.jsonl,$R/resp_v2_gpt-5.1.jsonl,gpt \
  gpt-4.1-mini_top5=$R/pilot.jsonl,$R/resp_v2_gpt-4.1-mini.jsonl,gpt \
  jev_top5+anc=$R/pilot_k5anc.jsonl,$J/flat.jsonl,rerank \
  gpt-4.1-mini_top5+anc=$R/pilot_k5anc.jsonl,$R/resp_k5anc_gpt-4.1-mini.jsonl,gpt
echo; echo "######## 1b. The same, with Jev as the reference (paired Jev - GPT differences)"
cmp --output $O/compare_jev_vs_gpt.json --runs \
  jev_top5=$R/pilot.jsonl,$O/gated_top5.jsonl,rerank \
  gpt-5.1_top5=$R/pilot.jsonl,$R/resp_v2_gpt-5.1.jsonl,gpt \
  gpt-4.1-mini_top5=$R/pilot.jsonl,$R/resp_v2_gpt-4.1-mini.jsonl,gpt

echo; echo "######## 2. Reranking the augmented candidates, gated samples (Jev and gpt-4.1-mini)"
cmp --inputs $J/inputs.json --output $O/compare_augmented_gated.json --runs \
  prototype=$R/pilot_k5anc.jsonl,-,prototype \
  jev=$R/pilot_k5anc.jsonl,$J/flat.jsonl,rerank \
  jev+jev3=$F/gated_plus_jev_vocab3.jsonl,$O/gated_plus_jev_vocab3.jsonl,rerank \
  jev+prototype3=$F/gated_plus_prototype3.jsonl,$O/gated_plus_prototype3.jsonl,rerank \
  jev+retrieval3=$F/gated_plus_retrieval3.jsonl,$O/gated_plus_retrieval3.jsonl,rerank \
  gpt=$R/pilot_k5anc.jsonl,$R/resp_k5anc_gpt-4.1-mini.jsonl,gpt \
  gpt+jev3=$F/gated_plus_jev_vocab3.jsonl,$O/gpt-4.1-mini_gated_plus_jev_vocab3.jsonl,gpt \
  gpt+prototype3=$F/gated_plus_prototype3.jsonl,$O/gpt-4.1-mini_gated_plus_prototype3.jsonl,gpt \
  gpt+retrieval3=$F/gated_plus_retrieval3.jsonl,$O/gpt-4.1-mini_gated_plus_retrieval3.jsonl,gpt

echo; echo "######## 2. Reranking the augmented candidates, random samples (overall, and gated at 30 %)"
cmp --inputs $J/inputs_all.json --gate 0.3 --output $O/compare_augmented_random.json --runs \
  prototype=$J/pilot_all_k5anc.jsonl,-,prototype \
  jev=$J/pilot_all_k5anc.jsonl,$J/all/flat.jsonl,rerank \
  jev+jev3=$F/random_plus_jev_vocab3.jsonl,$O/random_plus_jev_vocab3.jsonl,rerank \
  jev+prototype3=$F/random_plus_prototype3.jsonl,$O/random_plus_prototype3.jsonl,rerank \
  jev+retrieval3=$F/random_plus_retrieval3.jsonl,$O/random_plus_retrieval3.jsonl,rerank

for SET in gated random; do
  P=$R/pilot_k5anc.jsonl; FL=$J/flat.jsonl; I=$J/inputs.json
  [ $SET = random ] && { P=$J/pilot_all_k5anc.jsonl; FL=$J/all/flat.jsonl; I=$J/inputs_all.json; }
  echo; echo "######## 3. A second pass over Jev's own top 3 / 5 ($SET samples)"
  cmp --inputs $I --output $O/compare_jevtop_$SET.json --runs \
    jev_vocab_top1=$P,$FL,vocab \
    prototype=$P,-,prototype \
    jevtop3_rerank=$F/${SET}_jevtop3.jsonl,$O/${SET}_jevtop3.jsonl,rerank \
    jevtop5_rerank=$F/${SET}_jevtop5.jsonl,$O/${SET}_jevtop5.jsonl,rerank \
    jevtop5_fits=$F/${SET}_jevtop5.jsonl,$O/${SET}_jevtop5.jsonl,fits \
    $(for M in gpt-4.1-mini gpt-5.1; do [ -f $O/${M}_${SET}_jevtop5.jsonl ] && echo "jevtop5_$M=$F/${SET}_jevtop5.jsonl,$O/${M}_${SET}_jevtop5.jsonl,gpt"; done)
  if [ -f $O/gpt-5.1_${SET}_jevtop5.jsonl ]; then
    echo; echo "######## 3b. The second pass: GPT - Jev, paired ($SET samples)"
    cmp --inputs $I --output $O/compare_jevtop5_jev_vs_gpt_$SET.json --runs \
      jevtop5_jev=$F/${SET}_jevtop5.jsonl,$O/${SET}_jevtop5.jsonl,rerank \
      jevtop5_gpt-4.1-mini=$F/${SET}_jevtop5.jsonl,$O/gpt-4.1-mini_${SET}_jevtop5.jsonl,gpt \
      jevtop5_gpt-5.1=$F/${SET}_jevtop5.jsonl,$O/gpt-5.1_${SET}_jevtop5.jsonl,gpt
  fi
  echo; echo "######## 4. Retrieve, then choose, over the whole ontology ($SET samples)"
  python3 experiments/jev_followups.py score_open --pilot $P --open_pilot $F/${SET}_open.jsonl \
    --inputs_open $F/inputs_${SET}_open.json --responses $O/${SET}_open.jsonl --flat $FL --output $O/score_open_$SET.json \
    $([ -f $O/${SET}_open_similar.jsonl ] && echo "--also with_similar_samples=$F/${SET}_open_similar.jsonl,$O/${SET}_open_similar.jsonl")
done
echo; echo "######## 4b. The open Choice as a fallback for unseen labels, and its most frequent errors"
python3 experiments/jev_analyses.py open_hybrid
echo; echo "######## 4d. Which samples should get the open Choice's pick: coverage flag or the prototype's low confidence"
python3 experiments/jev_analyses.py open_detector
if [ -f $O/gated_open_similar.jsonl ]; then
  echo; echo "######## 4e. The same two analyses for the open Choice with similar samples"
  python3 experiments/jev_analyses.py open_hybrid --open_variant open_similar
  python3 experiments/jev_analyses.py open_detector --open_variant open_similar
  python3 experiments/jev_analyses.py open_examples
fi
if [ -f $O/gated_open_similar_pass2_ex.jsonl ]; then
  for SET in gated random; do
    P=$R/pilot_k5anc.jsonl; FL=$J/flat.jsonl; G=""
    [ $SET = random ] && { P=$J/pilot_all_k5anc.jsonl; FL=$J/all/flat.jsonl; G="--gate 0.3"; }
    echo; echo "######## 4f. Second pass over the top 5 of retrieve-then-choose with similar samples ($SET samples)"
    cmp --inputs $F/inputs_${SET}_open_similar.json $G --output $O/compare_open_pass2_$SET.json --runs \
      open_similar=$F/${SET}_open_similar.jsonl,$O/${SET}_open_similar.jsonl,rerank \
      pass2_examples=$F/${SET}_open_similar_pass2_ex.jsonl,$O/${SET}_open_similar_pass2_ex.jsonl,rerank \
      pass2_examples_fits=$F/${SET}_open_similar_pass2_ex.jsonl,$O/${SET}_open_similar_pass2_ex.jsonl,fits \
      pass2_no_examples=$F/${SET}_open_similar_pass2_noex.jsonl,$O/${SET}_open_similar_pass2_noex.jsonl,rerank \
      prototype=$P,-,prototype \
      jev_rerank=$P,$FL,rerank
    echo; echo "######## 4g. The same, split by labels seen / unseen in other studies ($SET samples)"
    python3 experiments/jev_followups.py score_open --pilot $P --open_pilot $F/${SET}_open_similar.jsonl \
      --inputs_open $F/inputs_${SET}_open_similar.json --responses $O/${SET}_open_similar.jsonl --open_name open_similar \
      --output $O/score_open_pass2_$SET.json --also \
      pass2_examples=$F/${SET}_open_similar_pass2_ex.jsonl,$O/${SET}_open_similar_pass2_ex.jsonl \
      pass2_no_examples=$F/${SET}_open_similar_pass2_noex.jsonl,$O/${SET}_open_similar_pass2_noex.jsonl
  done
  echo; echo "######## 4h. Does the second pass trade new labels for seen ones?"
  python3 experiments/jev_analyses.py open_pass2
fi
if [ -f $O/gated_td_auto_root.jsonl ]; then
  for SET in gated random; do
    P=$R/pilot_k5anc.jsonl; [ $SET = random ] && P=$J/pilot_all_k5anc.jsonl
    echo; echo "######## 5. Top-down over open vocabularies vs retrieve-then-choose ($SET samples; unseen = gold no other study uses)"
    python3 experiments/jev_open_topdown.py score --pilot $P --inputs $F/inputs_${SET}_topdown_open.json \
      --responses $O/${SET}_td_*.jsonl --output $O/score_topdown_open_$SET.json --open \
      open=$F/${SET}_open.jsonl,$O/${SET}_open.jsonl open_similar=$F/${SET}_open_similar.jsonl,$O/${SET}_open_similar.jsonl
  done
fi
if [ -f $O/gated_final_plain.jsonl ]; then
  for SET in gated random; do
    echo; echo "######## 5c. Final Choice over the walk's candidates vs the walk and retrieve-then-choose ($SET samples)"
    python3 experiments/jev_final_choice.py score --pilot $F/${SET}_topdown_open.jsonl \
      --inputs $F/inputs_${SET}_topdown_open.json $F/inputs_${SET}_open_similar.json \
      --responses $(ls $O/${SET}_final_*.jsonl) --output $O/score_final_$SET.json
  done
fi
if [ -f $O/gated_new_plain.jsonl ]; then
  for SET in gated random; do
    echo; echo "######## 5d. Labels no other study used: new-term Choices vs the final Choice ($SET samples)"
    python3 experiments/jev_new_terms.py score --set $SET --responses $(ls $O/${SET}_new_*.jsonl) --output $O/score_new_$SET.json
  done
fi
if [ -f $O/unseen_v2_base.jsonl ]; then
  echo; echo "######## 5e. Walk v2 on the unseen-label set (labels used by <= 4 studies held out; unit: label-study pair)"
  python3 experiments/jev_walk_v2.py score --pilots unseen=$F/unseen_walk_v2.jsonl --holdout $F/heldout_labels.json \
    --inputs $SEM --slot_graph $SEM --responses $O/unseen_v2_*.jsonl --output $O/score_walk_v2_unseen.json \
    --print_subsets all "valid for the slot" "gold is not a curated anchor" "label used by one project group only"
fi
if [ -f $O/gated_v2_base.jsonl ]; then
  echo; echo "######## 5e. Walk v2 on the pilots (all labels; both sets pooled and per set)"
  python3 experiments/jev_walk_v2.py score --pilots gated=$F/gated_walk_v2.jsonl random=$F/random_walk_v2.jsonl \
    --inputs $SEM --slot_graph $SEM --responses $O/gated_v2_*.jsonl $O/random_v2_*.jsonl \
    --output $O/score_walk_v2.json
fi
