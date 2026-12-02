# Semantic slot graph for biome, feature and material

This is a proposed ontology view for mapping new samples. It deliberately does **not** reproduce Metalog's historical
wrong-slot conventions. The cleaning layer should repair or drop those labels before they are used for training or
evaluation.

It follows the current MIxS meanings: `env_broad_scale` is a coarse environmental context, `env_local_scale` is a
smaller-grain entity in the sample's vicinity with a causal influence, and `env_medium` is the environmental material
immediately surrounding the sample or specimen. MIxS permits non-ENVO terms in `env_medium` only when they denote a
mass or volume, not a discrete countable object. See the
[MIxS 6.2 slot definitions](https://genomicsstandardsconsortium.github.io/mixs-6-2-for-merge/MigsVi/).

The graph has two independent layers:

1. `semantic_slot_slices.tsv` defines answer eligibility. Membership is the union of the `include` descendant closures
   minus the union of the `exclude` descendant closures. Only `is_a` establishes membership.
2. `semantic_top_layer.tsv` defines virtual navigation nodes. They help a model enter a useful part of the graph but do
   not decide whether a term is a valid answer. A term may occur below several navigation categories because the source
   ontologies are DAGs.

Profiles other than `core` are not silently unioned into the answer set. `mass_noun_review` supplies navigation
candidates that require a term-level mass/countability decision. `specimen_extension` is an explicitly non-core mode
for datasets which intentionally use a discrete sampled object in `env_medium`.

Cross-ontology `is_a` axioms do not override slot namespaces: biome answers are ENVO; feature answers may be ENVO,
UBERON or PO; material core answers may be ENVO, UBERON or PO. FOODON enters material only through the reviewed gate.

`part_of` is permitted only where listed as a traversal edge. It must not be interpreted as `is_a`, used to grant slot
membership, or used for hierarchical back-off credit.

## Biome

```text
ENVO biome
├── aquatic realm
├── terrestrial realm
├── settlement biomes
└── climate/elevation facets
```

The eligible set is `ENVO:00000428 biome`'s `is_a` descendants. The root is a navigation node and never an answer
(see "Slice roots are not answers" below). Climate/elevation and aquatic/terrestrial are overlapping facets in ENVO, so
the router may keep more than one branch alive.

## Feature

```text
feature
├── animal anatomical site       (UBERON; is_a membership, part_of navigation; 11 categories by organ system / region)
├── host-associated environment  (ENVO body-site and organism-associated environments)
├── plant anatomical/associated  (PO + ENVO)
├── aquatic and hydrographic
├── cryosphere
├── terrestrial and geological
├── built and engineered
├── atmosphere
└── other valid feature           (set-difference fallbacks)
```

A feature is a local environment, geographic feature, environmental system or zone, construction/layer, anatomical
sampling site, a large compounded mass (glacier, ice sheet, microbial mat) or a manufactured object that is the
sample's surroundings (bioreactor, mesocosm, ballast tank). Biomes, environmental materials, organism substances,
foods, life-cycle stages and developing / embryonic anatomy are explicitly excluded. Broad fallback anchors are evaluated after the named categories and contain only the remainder of their
semantic slice; this prevents `anatomical entity` or `astronomical body part` from swallowing the graph.

## Changes of 2026-12-01 (review of the first version)

- **Slice roots are not answers.** An `include` root is a navigation node unless its row sets `root_is_answer` to
  `yes` (today only material `tissue`, a label Metalog uses as such). `biome`, `environmental
  system`, `anatomical entity`, `astronomical body part`, `layer`, `construction` ... are never returned, as in the old
  trees, whose roots were never answers either.
- **`part_of` traversal is compiled** (`traversal[slot].part_of_roots`): a core row whose `traversal_edges` lists
  `part_of` (UBERON `anatomical entity`, PO `plant anatomical entity`, UBERON `tissue`) makes the semantic tree follow
  part_of links downward from every node below that root, whatever `--links` says (intestine is reached under
  `digestive system`). Membership and back-off stay is_a only. The walk v2 `part_of` arm therefore no longer changes
  the semantic tree's structure; it still adds "part of" to option descriptions.
- **Feature slice:** the wholesale exclusion of `mass of environmental material` removed glaciers, ice sheets, sea ice
  and microbial mats (Metalog feature labels: ice sheet 34, microbial mat 25 samples). Replaced by includes of
  `mass of compounded environmental materials`, `ice mass` and `manufactured product` (bioreactor 100, mesocosm 40,
  ballast tank 28 samples) and excludes of the material-like parts (`chemical product`, `dye`, `mass of fluid`,
  `particle`, `piece of rock`, `piece of plastic`, `meteorite`). `developing anatomical structure` and `embryonic
  tissue` are excluded from feature and material (no Metalog use; thousands of terms).
- **Navigation layer rewritten for a top-down walk** (`semantic_top_layer.tsv`, written by `semantic_top_layer_build.py`:
  edit the script and rerun it, `python3 experiments/semantic_top_layer_build.py experiments/semantic_top_layer.tsv`;
  every anchor and description checked against what it actually pulls in, part_of included). Rules:
  1. Anchors are navigation, not ontology claims, but a category's **name and description must be true of everything
     below its anchors**, because Jev reads them. E.g. *Lake, river and other inland water* (not "Freshwater body":
     ENVO's `lake` holds saline and hypersaline lakes); land springs are anchored as hot / mineral / freshwater spring,
     not `spring`, whose is_a children include marine hydrothermal vents and seeps.
  2. No anchor nested under another anchor of the same category (Jev would see the same branch twice); the narrower
     terms appear one step down anyway.
  3. Abstract or grab-bag anchors are replaced by the specific entries a sample would name: `manufactured product` (85
     children, from cars to varnish) is split into *Bioreactor, culture vessel or tank*, *Vehicle, plumbing or filter*
     and a fallback; `Other organ system` is split into nervous / sense, heart / blood / immune, bone / muscle, glands,
     body regions and limbs, tissue; material *Building material, plastic, metal or paint*, *Agricultural material*,
     *Air and gas*, *Ice, snow and frozen ground*, *Sand, dust and other particles* (no longer overlapping sediment).
  4. Every term with Metalog use sits under a named category: no valid Metalog feature or biome label is reachable only
     through a fallback any more (was ~12,500 feature samples in the first version, mostly `intestine environment`),
     material 56 samples (oil, fracking liquid: the *Other liquid* fallback).
  5. Fallbacks enter at the tops of the **unclaimed remainder** (terms with nothing claimed below them) and only then at
     the abstract ancestors of claimed terms (`jev_open_topdown.py semantic_top`; before, they entered at e.g.
     `material anatomical entity`, i.e. at the top of UBERON again). Every answer stays reachable (checked: 0
     unreachable). Fallbacks are wide (anatomy 450 options, 7 Metalog samples; geographic feature 98); the walker splits
     wide nodes.
  Checked on the unseen-label set (valid golds): every biome and feature gold and 97.6 % of material golds sit under a
  named category; questions from the root to the gold: biome median 3 (max 5), feature 4 (p90 6, max 7), material 4
  (p90 5, max 6). Caveat: these checks used Metalog's labels, including the unseen-label set's, so the layer comparison
  on that set is not blind to the layer; the old curated layer was built with every label in view too, and the lockbox
  is the clean check.
- **Feature slice, manufactured materials:** 16 manufactured products that are materials (steel, varnish, motor oil,
  inks, turpentine, cosmetic product ...) are excluded from feature: they are not a place or object sampled.
- **FOODON (PROVISIONAL, needs human review):** four fermented-food terms are set to `include` in
  `semantic_material_mass_nouns.review.tsv` (fermented dairy food product, fermented soybean food product, fermented
  beverage, fermented vegetable food product) so that the food branch is not empty. They were chosen from the
  unseen-label and Metalog usage, not from a systematic mass-noun review: a curator must confirm them and review the
  other candidates before any result that depends on FOODON is reported.

## Evaluation: golds valid for the slot

Metalog's labels are not always valid for their slot under this view (a material used as a feature, an organ used as a
material, a biome used as a feature). On the unseen-label set, the golds valid for their slot are biome 95 / 101
samples, feature 516 / 700, material 297 / 582. A gold that is not valid has no right answer in the slot's tree, so
the walk is scored on the golds **valid for the slot** (`jev_walk_v2.py score --slot_graph`, primary family;
`compare_layers` reports both subsets). The same rule is applied to the old-layer runs, so both layers are compared on
the same samples. Invalid golds are reported separately: they are a cleaning question (deterministic / contextual /
invalid_for_slot, below), not a walk failure.

Audit of the second level (`jev_walk_v2.py semantic_inputs` prints it; Metalog samples per category, part_of included):
feature 85.7 % of Metalog's feature samples carry a label valid for the slot, material 89.4 %, biome 70.9 %.

## Material

```text
material
├── environmental material
│   ├── water
│   ├── soil
│   ├── sediment and mud
│   ├── sand, dust and other particles
│   ├── rock, mineral and salt
│   ├── air and gas
│   ├── ice, snow and frozen ground
│   ├── organic and biogenic
│   ├── waste, sludge and manure
│   ├── agricultural material
│   ├── building material, plastic, metal or paint
│   └── other liquid                     (set-difference fallback)
├── host-derived: body fluid / secretion, feces and excreta, tissue
├── plant-derived substance or tissue
├── food material candidates           (mass-noun filter)
└── other environmental material (set-difference fallbacks)
```

The core material view includes environmental material and masses of it, organism substances, animal tissue, portions
of plant substance, and portions of plant tissue. It explicitly removes a few multiple-inheritance anomalies below
`mass of environmental material` (stars, gas planets, outer space, and discrete organic objects). It does not include
habitats or anatomical sites merely because those terms have historically appeared in `env_medium`.

FOODON's `food material` closure mixes mass nouns (for example, sauce) with countable products (for example, an apple),
so it is a candidate navigation branch rather than an unconditional answer closure. Its terminal terms need a one-time
mass-noun review. Likewise, `specimen_extension` admits material anatomical entities and plant structures only for a
deliberately permissive, separately reported experiment; those discrete specimens are not part of the MIxS core.

## Traversal rules

- Router categories are non-exclusive. Keep the best few categories or ask independent relevance questions rather
  than forcing one mutually exclusive Choice.
- Merge a term reached by several paths before expanding it.
- Collapse single-child abstract chains for presentation, while retaining the original paths for provenance.
- Retrieval may seed deeper nodes, but every returned term must pass the slot-membership predicate.
- Hierarchical back-off and information credit use `is_a` only.
- Report coverage separately for the core, mass-noun-reviewed terms and any permissive specimen extension.

## Cleaning-map implication

A wrong-slot source label is not always enough to infer the missing correct label. For example, `surface water` does
not entail `ocean`, `coral reef` does not entail `sea water`, and a skin or respiratory site does not entail fecal
material. Cleaning rules should therefore distinguish:

- `deterministic`: the source term semantically entails one replacement;
- `contextual`: infer from the other slots and sample metadata;
- `invalid_for_slot`: blank the label when the evidence is insufficient.

Only deterministic rules should be represented as unconditional `from_id -> to_id` mappings.

## Implementation status

`semantic_slot_graph.py` compiles the slice predicates and navigation layer against the full term index. The compiled
graph is embedded in the walk's inputs JSON, so runs are reproducible and do not depend on ambient ontology files.
Both walkers recognise `tree=semantic`; `jev_walk_v2.py` selects it automatically when the inputs contain a compiled
graph. Answer eligibility remains fixed when `part_of` traversal is enabled.

From `scripts/ontology_mapping`:

```bash
# Standalone validation (no API call)
python3 experiments/semantic_slot_graph.py --ontology_terms ~/MicrobeAtlasProject/ontology_terms.tsv.gz

# Build a pilot and self-contained inputs file as usual, adding:
python3 experiments/jev_open_topdown.py build ... \
  --semantic_slices experiments/semantic_slot_slices.tsv \
  --output /path/to/semantic_pilot.jsonl --inputs_out /path/to/semantic_inputs.json

# Add navigation-only part_of edges, then run the semantic tree (part_of is followed below the anatomy roots
# whatever --links says).
python3 experiments/jev_open_topdown.py add_links --inputs /path/to/semantic_inputs.json
python3 experiments/jev_open_topdown.py run --tree semantic \
  --pilot /path/to/semantic_pilot.jsonl --inputs /path/to/semantic_inputs.json --output /path/to/results.jsonl
```

The compiler excludes all review-profile terms by default. To enable a FOODON terminal, set its `decision` to
`include` in `semantic_material_mass_nouns.review.tsv` and rebuild the inputs. Blank and `exclude` decisions remain
ineligible. The optional `specimen_extension` is intentionally not enabled by the compiler.

For walk v2 (no embeddings needed): `jev_walk_v2.py semantic_inputs --inputs $F/inputs_gated_topdown_open.json --output
$F/inputs_semantic.json` adds the compiled graph, the term text of its nodes and their part_of links to the stored
inputs, and prints the audit; `bash experiments/run_jev_followups.sh walk_v2_layers` runs the base walk over both layers
on the unseen-label set and compares them (`compare_layers`).
