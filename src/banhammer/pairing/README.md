# pairing

`pairing` is the S3 step of the project. It pairs each ruleset of S1 with messages of the S2 pool
and splits the result by ruleset cross-validation (D42): every ruleset is held out in exactly one
of 5 outer folds, and the channels of the pool are dealt into the same folds. It also holds the
split invariant suite that stops the pipeline when a message, a duplicate group, a channel or a
held-out ruleset leaks between the test and the training set of a fold (D28). It labels nothing:
the pairs are the input of S4.

The package sits in the pipeline layer. It imports `core`, `rules` and `messages` through their
public exports, which the import-linter contract in `pyproject.toml` allows. It does not import
`labeling`: the entry points of [stages](../stages/README.md) (`pairs_build` and
`split_invariants`) read the command flags of `labeling` and hand pairing a `MessageExclusions`,
two sets of message ids.

## Contents

- [Data flow](#data-flow)
- [How pairs and folds are built](#how-pairs-and-folds-are-built)
- [Modules](#modules)
- [Artifacts](#artifacts)
- [Split invariants](#split-invariants)
- [Configuration](#configuration)
- [Choices the decisions leave open](#choices-the-decisions-leave-open)
- [For S4](#for-s4)
- [Running the tests](#running-the-tests)
- [See also](#see-also)

## Data flow

```mermaid
flowchart TD
    rulesets["rulesets.parquet (S1)"] --> rp["RulesetFoldAssigner<br/>every ruleset held out in one fold"]
    messages["messages.parquet (S2)"] --> mp["ChannelFoldAssigner<br/>channels dealt to folds, duplicate groups cut back"]
    flags["command_flags.parquet (S4, through MessageExclusions)"] --> mp
    rp --> ps["PairSampler<br/>messages of the ruleset's language, per fold"]
    mp --> ps
    ps --> er["expand_roles<br/>one test row and the training rows of each pair"]
    rp --> er
    er --> pc["resolve_parents<br/>parent in the pool, else in the raw messages"]
    raw["raw_messages.parquet (S2)"] --> pc
    pc --> out["pairs.parquet<br/>ruleset_partitions.parquet<br/>message_partitions.parquet<br/>pairs_manifest.json"]
    out --> inv["split_invariants<br/>pytest suite on the real artifacts"]
    inv --> report["split_invariants_report.json"]
```

## How pairs and folds are built

The build follows D42, which replaces the hold-out of D38 and the test partition of D11.

1. **Ruleset folds.** The rulesets are dealt into `pairing.outer_folds` folds, each held out in
   exactly one. They are dealt by (language, platform) stratum, largest stratum first, in a seeded
   order within the stratum (stream `pairing.folds` of `core.seed`). A ruleset goes to the fold
   that holds the fewest rulesets of its stratum, then the fewest of its language, then the fewest
   in all, then the one of lowest seeded rank. So a stratum differs by at most one ruleset between
   folds, every fold has both languages, and a stratum of a single ruleset lands where its
   language and the fold sizes need it. A language with fewer rulesets than folds raises
   `PartitionError`.
2. **Messages to folds.** First the messages the command filter classed `command_only` (D39) are
   set aside: they are in no fold and `left_out_reason` is `command_only`. The flags must name
   every message of the pool and nothing else, or `PairBuilder` raises `ExclusionCoverageError`.
   Then channels are dealt, largest first, so the parent of a reply is in the fold of the reply.
   The target of a language in a fold is that language's messages divided by the number of folds.
   A channel goes to the fold that already holds most of its duplicate groups, as long as every
   language of the channel stays within `pairing.placement_tolerance` of that target; otherwise
   to the fold that can still take most of its messages, then the one with most room. A fold with
   no message of a language of the rulesets raises `PartitionError`. A duplicate group that still
   has members in two folds keeps only the part in the fold with most members; the rest are left
   out (`group_cut`). The manifest counts both reasons per language.
3. **Pairs.** Each ruleset draws `pairing.heldout_messages_per_ruleset` (180) messages of its own
   language from the channels of the fold that holds it out, and the rest of
   `pairing.messages_per_ruleset` (120) divided evenly over the other folds (30 each), one per
   duplicate group, from a random stream of its own, so adding a ruleset leaves the draws of the
   others unchanged. A fold whose channels hold fewer duplicate groups of the language than the
   quota stops the build with `QuotaError`.
4. **Roles.** A pair is a `test` row in the fold of the message's channel and a `train` row in
   every fold that is neither that one nor the fold that holds its ruleset out. `ruleset_heldout`
   is true on the test row of the fold that holds the ruleset out. So the test set of fold k is
   every ruleset on the fold-k channels, and its training set is the rulesets not held out in k on
   the other channels: no test message and no held-out ruleset is in the training set of its fold.
5. **Context (D16).** The pair carries the text of the parent of the message, from the pool or
   else from `raw_messages.parquet`, only when it has text and is in the channel of the reply (so
   in the same fold). A `command_only` parent is kept as context; a parent from another channel,
   missing, blank, cut out of its duplicate group, or found only in the raw messages with the text of a pool message of another fold (`twin_in_other_fold`) gives no context. The manifest counts each case.

Every pair is a cross-pair: the Discord pool has no native ruleset in the rulesets of S1, so there
is no native pairing and no native label (proposal 4.5).

## Modules

| Module | Public names | Purpose |
|---|---|---|
| `ruleset_fold_assigner.py` | `RulesetFoldAssigner`, `RulesetInfo` | Deals every ruleset into the fold that holds it out. |
| `channel_fold_assigner.py` | `ChannelFoldAssigner` | Deals channels to folds and cuts duplicate groups back. |
| `exclusions.py` | `MessageExclusions` | The ids the command flags name and those to leave out. |
| `pair_sampler.py` | `PairSampler` | Draws the messages of each ruleset in each fold. |
| `fold_roles.py` | `expand_roles` | Gives each pair its test row and its training rows. |
| `parent_context.py` | `resolve_parents`, `ParentContext`, `ParentCounts` | Finds the parent text of each paired message. |
| `pair_builder.py` | `PairBuilder`, `PairingInputs`, `PairBuild` | Runs the steps above and the counts of the manifest. |
| `manifest.py` | `PairsManifest`, `PairingCounts` | Seed, parameters and counts, as JSON. |
| `schemas.py` | `PairsSchema`, `RulesetPartitionsSchema`, `MessagePartitionsSchema` | Pandera schemas of the artifacts. |
| `store.py` | `PairingStore` | Writes and reads the artifacts. |
| `sources.py` | `PairingSources` | Reads and validates the S1 and S2 artifacts. |
| `invariants.py` | `SplitInvariantChecker` | The split invariants, as checks on frames. |
| `role_checks.py` | `RoleChecks` | The invariants on the roles and folds of the pair rows. |
| `fold_shape.py` | `FoldShape` | The invariants on fold count, languages, balance, language share and the quota. |
| `invariant_artifacts.py` | `PairingArtifacts` | The pairing artifacts and the sources the invariants read. |
| `violation_lines.py` | `describe`, `describe_by_fold`, `found`, `in_several_folds` | Violation lines: counts and a few ids, never text. |
| `invariant_stage.py` | `InvariantStage`, `InvariantReport` | Runs the pytest suite and writes the report. |
| `build_stage.py` | `PairBuildStage` | The `pairs_build` stage. |

## Artifacts

All are in `pairing.output_dir`.

| File | Content |
|---|---|
| `pairs.parquet` | One row per (pair, fold): `pair_id`, `ruleset_id`, `message_id`, `language`, `fold`, `role` (`train` or `test`), `ruleset_heldout`, `parent_message_id`, `parent_channel_id`, `parent_text`, `context_source`. |
| `ruleset_partitions.parquet` | One row per ruleset: language, platform, rule count and the `fold` that holds it out. |
| `message_partitions.parquet` | One row per message of the pool: channel, language, duplicate group, `fold` and `left_out_reason` (`group_cut` or `command_only`; the fold is null for a message left out). |
| `pairs_manifest.json` | Seed, the `pairing` parameters and the counts of the build: rulesets and held-out ids per fold, messages per fold, test and training rows per fold, rows left out per language. |
| `split_invariants_report.json` | The tests of the suite that passed; written only when all passed. |

In the long format `pair_id` is not a key: a pair has a row in several folds. The key is (`fold`, `ruleset_id`, `message_id`), and the parent text repeats in each fold's row of the pair (inside the private, DVC-tracked file).

`pairs.parquet` holds the text of parent messages. Like `messages.parquet` it is research-only data,
is never redistributed, and no error or log quotes it (AGENTS.md H12, H14).

## Split invariants

`tests/stages/test_split_invariants.py` runs each invariant of `Invariant` on the real artifacts.
`InvariantStage` runs that file with pytest inside the `split_invariants` DVC stage and fails the
stage when a test fails or is skipped, so the stages that depend on its report never run. A
violation line of a per-fold invariant names the fold.

| Invariant | Fails when |
|---|---|
| `pairs_reference_existing_messages_and_rulesets` | A pair names a message or ruleset that the S1, S2 or pairing tables do not hold. |
| `message_partitions_match_the_messages` | `message_partitions.parquet` does not list the messages of `messages.parquet` row for row, or its channel, duplicate group or language differs. |
| `ruleset_partitions_match_the_rulesets` | `ruleset_partitions.parquet` does not list the rulesets of `rulesets.parquet` row for row, or its language, platform or rule count differs. |
| `pairs_follow_the_language_of_message_and_ruleset` | A pair's language differs from that of its ruleset or source message. |
| `pair_roles_follow_the_folds_of_message_and_ruleset` | A test row is outside the fold of its message, `ruleset_heldout` differs from the fold of its ruleset, or a pair lacks a row of a fold it belongs to or has one it does not. |
| `no_test_message_in_the_train_of_its_fold` | A message of a fold's test set is in that fold's training set. |
| `no_held_out_ruleset_in_the_train_of_its_fold` | A ruleset held out in a fold is in that fold's training set. |
| `no_message_tested_in_two_folds` | A message is in the test set of more than one fold. |
| `no_duplicate_group_straddles_folds` | A duplicate group of the source messages has members in two folds (D13). |
| `no_channel_straddles_folds` | A channel of the source messages has messages in two folds. |
| `no_duplicate_group_twice_in_a_ruleset` | A ruleset has two test pairs from one duplicate group. |
| `folds_are_the_configured_number_and_none_is_empty` | The rulesets are not held out in the folds 1 to `outer_folds`. |
| `every_fold_holds_both_languages` | A fold holds out no ruleset of a language, or has no test pair of it. |
| `every_ruleset_has_test_pairs_in_every_fold` | A ruleset has no test pair in a fold. |
| `every_ruleset_has_its_quota_of_test_pairs_in_every_fold` | A ruleset has not exactly `heldout_messages_per_ruleset` test pairs in the fold that holds it out and `messages_per_other_fold` in each other fold. |
| `folds_are_balanced` | A stratum differs by more than one ruleset between folds, or a fold's test-pair count, or its message count in a language, is further from the mean than `fold_size_tolerance`. |
| `fold_language_share_matches_the_corpus` | The Spanish share of the rulesets held out in a fold differs from the share of all rulesets by more than `fold_language_share_tolerance`. |
| `parent_context_stays_in_the_fold` | The parent of a pair is in another channel than the message, in a channel or pool message of another fold, or a pool message cut out of its duplicate group. |
| `no_pair_is_a_command_only_message` | A pair's message is `command_only` in the command flags; or the flags miss a message of `messages.parquet` or name one it does not hold; or the message partitions and the flags disagree on the `command_only` messages. |

The D38 invariant that each held-out ruleset has a canonical cluster absent from training is not
here any more: with every ruleset held out once, it is the evaluation slice `cluster_novelty` per
fold (D42, [evaluation](../evaluation/README.md)).

The checks on duplicate groups and channels read them from `messages.parquet`, never from the
copies in the pairing tables, and one invariant compares the copies with the source. The plan
(`outer_folds`, `messages_per_ruleset`) comes from `params.yaml`, not from the manifest. The stage
reports a failing invariant; it does not loosen a tolerance.

## Configuration

The `pairing` section of `params.yaml`, read through two views (`PairingBuildSettings`,
`InvariantSettings`), so `dvc.yaml` reruns each stage only for the keys it reads. The seed is
`core.seed`.

| Key | Meaning |
|---|---|
| `output_dir` | Where the artifacts are written. |
| `outer_folds` | Outer folds of the ruleset cross-validation (D42: 5). |
| `messages_per_ruleset` | Pairs per ruleset over all folds (proposal 4.6: 200 to 500). |
| `heldout_messages_per_ruleset` | Of them, the pairs from the channels of the fold that holds the ruleset out (180); at least the even share (`messages_per_ruleset / outer_folds`), and the rest divides evenly over the other folds. Owner decision 2026-12-03, to power the held-out claims. |
| `placement_tolerance` | Fraction (0 to 1) of its target that a fold may exceed to take a channel whose duplicate groups it holds. |
| `fold_size_tolerance` | Largest relative distance of a fold's test-pair count from the mean fold (0.25). |
| `fold_language_share_tolerance` | Largest distance, in a fold, between the Spanish share of its held-out rulesets and that of all rulesets (0.15). The best 28 rulesets (11 Spanish) allow over 5 folds is 0.107, so the 0.1 of the D38 hold-out is infeasible. |

## Choices the decisions leave open

- **Single-ruleset strata.** A (language, platform) stratum with fewer rulesets than folds is dealt
  to the fold with the fewest rulesets of the stratum, then of the language, then in all, then the
  lowest seeded rank. D42 asks for balance by stratum and does not say how to place a stratum of one.
- **Skewed quota.** The held-out claims rest on the fold that holds a ruleset out, so 180 of a ruleset's 300 pairs lie there and 30 in each other fold. The pooled test set then weighs the held-out pairs 180 against 30, which the `split` slice separates.
- **Contrast pairs of a fold.** A contrast pair is evaluated in the fold whose test channels hold
  its message. It counts as held-out contrast only when both rulesets are held out in that fold;
  otherwise it is reported apart. Contrast pairs are selected after labeling, so the report of the
  apart ones is not built yet.
- **Same-language pairing only** and **uniform sampling**, one message per duplicate group per
  ruleset: the stratified draw by source labels and keyword hits waits for labels (proposal 4.5).
- **Left-out messages.** A message is left out when it is `command_only` or when its duplicate
  group was cut back. A message in the duplicate group of a `command_only` one stays pairable.
- **Exclusion before the channels are dealt**, so excluded messages take no share of a fold's
  target and no part in the choice of the part of a duplicate group that stays.
- **Orphaned parents** are looked up in the raw messages (D16 is silent).
- **Inner tuning and training on all folds** are not built here: they belong to the models (S5),
  which train each fold on its `train` rows with a grouped cross-validation inside it, and the
  final models on all 5 folds (D42).
- **Departures from D11.** The unit is the channel with duplicate groups cut back (D38); there is
  no new-cluster repair; the fold stratum is language and platform, not platform, language and
  message count; there is no native pairing.

## For S4

`split_invariants_report.json` is the signal that the split is sound. The S4 labeling stage must
list it in its `deps` in `dvc.yaml` next to `pairs.parquet`, so DVC runs S4 only after the suite
passed and reruns it when the report changes. A stage that reads `pairs.parquet` without the
report is not blocked by a leak.

## Enrichment (D44)

`EnrichmentBuildStage` reads the frozen artifacts as they are and writes an enriched directory in
which the frozen rows come first and unchanged. `EnrichmentFoldAssigner` deals the new messages:
a message of a channel the frozen dealing placed goes to that fold, a new channel (a mined channel
or an external set or thread) goes into the room the frozen folds leave, and a training-only
message (an AI-generated CLANDESTINO row) is in no fold with the reason `training_only`.
`NewPairDrawer` pairs them from streams of their own with the rulesets of their language, so no
frozen draw moves; `expand_training_only_roles` gives training-only pairs training rows only.
`PairInclusion` writes `pair_sampling.parquet` (`PairSamplingSchema`: `pair_id`, `source`,
`inclusion_probability`); the formula is in [docs/enrichment.md](../../../docs/enrichment.md).
`enrichment_invariants` runs `SplitInvariantChecker` on the enriched pool with the frozen and the
enriched quotas added, and checks that the frozen rows are still the start of each enriched table
(`FrozenPrefix`, the hashes in the manifest). `PairInclusion` raises `InclusionProbabilityError`
when a probability is above 1, and the manifest says the weights are approximate. A parent that
the minors guard flags drops the context of a pair, not the pair (`ParentCounts.minor_parent`).

## Running the tests

```
uv run pytest tests/pairing tests/stages/test_pairing_entry_points.py
```

`tests/stages/test_split_invariants.py` skips when `pairing.output_dir` holds no artifacts; the
stage treats a skip as a failure.

## See also

- [rules](../rules/README.md) and [messages](../messages/README.md): the inputs.
- [stages](../stages/README.md): the `pairs_build` and `split_invariants` entry points.
- [docs/reviews/architecture/doc.md](../../../docs/reviews/architecture/doc.md): D11, D13, D16, D28, D42.
