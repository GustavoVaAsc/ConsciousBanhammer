# pairing

`pairing` is the S3 step of the project. It pairs each ruleset of S1 with messages of the S2 pool
and splits the result for evaluation: a fixed `test` partition of held-out rulesets and the
folds of grouped cross-validation inside training (D11). It also holds the split invariant
suite that stops the pipeline when a message, a duplicate group, a channel or a held-out ruleset
leaks across partitions (D28). It labels nothing: the pairs are the input of S4.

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
- [Running the tests](#running-the-tests)
- [See also](#see-also)

## Data flow

```mermaid
flowchart TD
    rulesets["rulesets.parquet<br/>canonical_clusters.parquet (S1)"] --> rp["RulesetPartitioner<br/>held-out draw, new-cluster repair, fold dealing"]
    messages["messages.parquet (S2)"] --> mp["MessagePartitioner<br/>channels dealt to partitions, duplicate groups cut back"]
    flags["command_flags.parquet (S4, through MessageExclusions)"] --> mp
    rp --> mp
    rp --> ps["PairSampler<br/>messages of the ruleset's language and partition"]
    mp --> ps
    ps --> pc["resolve_parents<br/>parent in the pool, else in the raw messages"]
    raw["raw_messages.parquet (S2)"] --> pc
    pc --> out["pairs.parquet<br/>ruleset_partitions.parquet<br/>message_partitions.parquet<br/>pairs_manifest.json"]
    out --> inv["split_invariants<br/>pytest suite on the real artifacts"]
    inv --> report["split_invariants_report.json"]
```

## How pairs and folds are built

The build follows D11, section 4.1, step by step.

1. **Held-out rulesets (step 2).** `pairing.holdout` gives the number of held-out rulesets per
   language. Within a language, rulesets are drawn round-robin over the platforms, so the held-out
   set covers the platforms before it repeats one. The draw uses the `pairing.holdout` stream of
   `core.seed`. When `pairing.holdout_pinned` lists ruleset ids, they are the held-out rulesets and
   nothing is drawn: an id that is not in the corpus, or a count per language that differs from
   `pairing.holdout`, raises `PartitionError`. Pinned rulesets are never swapped by step 3; one
   without a new cluster is listed in the manifest and fails the invariant suite.
2. **New-cluster repair (step 3).** A held-out ruleset needs at least one canonical cluster that
   no training ruleset has (proposal 4.2). If it has none, it is swapped for a training ruleset of
   the same language and every held-out ruleset is checked again, up to `pairing.repair_max_tries`
   swaps. Among the candidates the swap that leaves the fewest held-out rulesets without a new
   cluster wins, then one of the same platform, then the one with most clusters that no training
   ruleset has, then the ruleset id. A ruleset that cannot be repaired is reported in the manifest
   and the invariant suite then fails.
3. **Folds (step 2).** The training rulesets are dealt into `pairing.n_folds` folds, largest first,
   each to the fold that holds the fewest rulesets of its language and platform stratum, then the
   fewest rules. No random numbers are drawn.
4. **Messages to partitions (steps 1 and 4).** First the messages the command filter classed
   `command_only` (D39) are set aside: they are bot invocations whose arguments are not user
   speech, so they are in no partition and `left_out_reason` is `command_only`. A message whose
   class is `command_with_content`, `not_command` or null (unknown) stays. The flags must name
   every message of the pool and nothing else, or `PairBuilder` raises `ExclusionCoverageError`
   before building. Then a channel is the unit that moves, so the parent of a
   reply is in the same partition as the reply. Channels are dealt, largest first. The target of a
   language in a partition is that language's messages times the share of its rulesets that sit in
   the partition. A channel goes to the partition that already holds most of its duplicate groups,
   as long as every language of the channel stays within `pairing.placement_tolerance` of that
   target; otherwise it goes to the partition that can still take most of its messages, then the
   one with most room. When a partition holding rulesets of a language gets no message of that language, `MessagePartitioner` raises `PartitionError`. A message whose partition holds no ruleset of its language is left out
   (`no_ruleset`). A duplicate group that still has members in two partitions keeps only the part
   in the partition with most members; the rest are left out (`group_cut`). A channel that bridges
   duplicate groups cannot be merged into one unit, because the groups chain 36 000 of the 50 000
   messages of the first pool into one component. The manifest counts the three reasons per
   language (`left_out_no_ruleset`, `left_out_group_cut`, `left_out_command_only`). The excluded
   messages are left out before the channels are dealt, so they take no share of a partition's
   target and no part in the choice of the part of a duplicate group that stays.
5. **Pairs (step 5).** Each ruleset draws up to `pairing.messages_per_ruleset` messages of its
   own language from its own partition, one per duplicate group, from a random stream of its own,
   so adding a ruleset leaves the draws of the others unchanged. A pool smaller than the quota
   gives every message and the manifest records the shortfall.
6. **Context (D16).** The pair carries the text of the parent of the message. When the parent is in
   the pool, its text comes from there. The messages boundary gives a reply whose parent was not
   sampled `context_source` none, but the raw messages hold the parent, so pairing looks it up in
   `raw_messages.parquet`. A parent gives context only if it has text and is in the channel of the
   reply, so it is in the same partition. Parents are context only, so a `command_only` parent is
   kept as context; a parent from another channel, a parent found in
   neither table, a parent with blank text and a pool parent cut out of its duplicate group give
   no context. `pairs.parquet` carries `parent_channel_id`. The manifest counts the parents found
   in the pool, found only in the raw messages, missing, blank, in another channel and cut, and
   the used parents that sit in no partition because no ruleset of their language is in it
   (`unassigned`).

Every pair is a cross-pair: the Discord pool has no native ruleset in the rulesets of S1, so there
is no native pairing and no native label (proposal 4.5).

## Modules

| Module | Public names | Purpose |
|---|---|---|
| `ruleset_partitioner.py` | `RulesetPartitioner`, `RulesetInfo`, `RulesetAssignment`, `partition_names` | Held-out draw, new-cluster repair and fold dealing. |
| `message_partitioner.py` | `MessagePartitioner` | Deals channels to partitions, drops what no ruleset can use, cuts duplicate groups back. |
| `exclusions.py` | `MessageExclusions` | The ids the command flags name and those to leave out; checks that the flags cover the pool exactly. |
| `pair_sampler.py` | `PairSampler` | Draws the messages of each ruleset. |
| `parent_context.py` | `resolve_parents`, `ParentContext`, `ParentCounts` | Finds the parent text of each paired message and counts how. |
| `pair_builder.py` | `PairBuilder`, `PairingInputs`, `PairBuild` | Runs the steps above and the counts of the manifest. |
| `manifest.py` | `PairsManifest`, `PairingCounts` | Seed, parameters and counts, as JSON. |
| `schemas.py` | `PairsSchema`, `RulesetPartitionsSchema`, `MessagePartitionsSchema` | Pandera schemas of the artifacts. |
| `store.py` | `PairingStore` | Writes and reads the artifacts, validated through `messages.validate_frame`. |
| `sources.py` | `PairingSources` | Reads and validates the S1 and S2 artifacts. |
| `invariants.py` | `SplitInvariantChecker` | The split invariants, as checks on frames. |
| `invariant_artifacts.py` | `PairingArtifacts` | The pairing artifacts and the S1 and S2 sources the invariants read. |
| `fold_shape.py` | `FoldShape` | The invariants on held-out counts, folds, balance, language share and the quota. |
| `violation_lines.py` | `describe`, `found`, `in_several_partitions` | Violation lines: counts and a few ids, never text. |
| `invariant_stage.py` | `InvariantStage`, `InvariantReport` | Runs the pytest suite and writes the report. |
| `build_stage.py` | `PairBuildStage` | The `pairs_build` stage. |

## Artifacts

All are in `pairing.output_dir`.

| File | Content |
|---|---|
| `pairs.parquet` | The pairs-with-folds boundary of D28: `pair_id`, `ruleset_id`, `message_id`, `language`, `partition`, `parent_message_id`, `parent_channel_id`, `parent_text`, `context_source`. |
| `ruleset_partitions.parquet` | One row per ruleset: language, platform, rule count and partition (`test` or `fold_<k>`). |
| `message_partitions.parquet` | One row per message of the pool: channel, language, duplicate group, partition and `left_out_reason`; the partition is null for a message left out, and the reason is `no_ruleset`, `group_cut` or `command_only`. |
| `pairs_manifest.json` | Seed, the `pairing` parameters and the counts of the build, among them `left_out_command_only` per language. |
| `split_invariants_report.json` | The tests of the suite that passed; written only when all passed. |

`pairs.parquet` holds the text of parent messages. Like `messages.parquet` it is research-only data,
is never redistributed, and no error or log quotes it (AGENTS.md H12, H14).

## Split invariants

`tests/stages/test_split_invariants.py` runs each invariant of `Invariant` on the real artifacts.
`InvariantStage` runs that file with pytest inside the `split_invariants` DVC stage and fails the
stage when a test fails or is skipped, so the stages that depend on its report never run.

| Invariant | Fails when |
|---|---|
| `pairs_reference_existing_messages_and_rulesets` | A pair names a message or ruleset that the S1, S2 or pairing tables do not hold. |
| `message_partitions_match_the_messages` | `message_partitions.parquet` does not list the messages of `messages.parquet` row for row, or its channel, duplicate group or language differs from the source. |
| `ruleset_partitions_match_the_rulesets` | `ruleset_partitions.parquet` does not list the rulesets of `rulesets.parquet` row for row, or its language, platform or rule count differs. |
| `pairs_follow_the_language_of_message_and_ruleset` | A pair's language differs from that of its ruleset or source message. |
| `pair_partition_is_the_partition_of_message_and_ruleset` | A pair is outside the partition of its ruleset or its message (D11 step 5). |
| `no_message_in_two_partitions` | A message is in pairs of two partitions, so no test message is in a training pair. |
| `no_duplicate_group_straddles_partitions` | A duplicate group of the source messages has members in two partitions (D13). |
| `no_channel_straddles_partitions` | A channel of the source messages has messages in two partitions. |
| `no_duplicate_group_twice_in_a_ruleset` | A ruleset has two pairs from one duplicate group. |
| `test_partition_holds_exactly_the_held_out_rulesets` | A held-out ruleset has a pair outside `test`, or a training ruleset has one inside it. |
| `held_out_counts_match_the_settings` | The held-out rulesets per language differ from `pairing.holdout`. |
| `every_held_out_ruleset_has_a_cluster_absent_from_training` | A held-out ruleset has no canonical cluster that no training ruleset has (proposal 4.2). |
| `folds_are_the_configured_number_and_none_is_empty` | The folds are not `fold_1` to `fold_<n_folds>`, or one holds no ruleset. |
| `every_ruleset_has_pairs` | A ruleset has no pair. |
| `folds_are_balanced` | A language and platform stratum differs by more than one ruleset between folds, or a fold's pair count (an empty fold counts as zero) is further from the mean than `fold_size_tolerance`. |
| `held_out_language_share_matches_training` | The Spanish share of the held-out rulesets differs from the training share by more than `holdout_share_tolerance`. |
| `a_ruleset_below_quota_is_reported_in_the_manifest` | A ruleset has fewer pairs than `messages_per_ruleset` and the manifest's `pair_shortfall` does not say so, has fewer than the distinct duplicate groups of its partition and language allow, or has more than the quota. |
| `parent_context_stays_in_the_partition` | The parent of a pair is in another channel than the message, in a channel or pool message of another partition, or a pool message cut out of its duplicate group. |
| `no_pair_is_a_command_only_message` | A pair's message is `command_only` in the command flags; or the flags miss a message of `messages.parquet` or name one it does not hold; or `message_partitions.parquet` and the flags disagree on which messages are left out as `command_only`. |

The checks on duplicate groups and channels read them from `messages.parquet`, never from the
copies in the pairing tables, and the second invariant compares the copies with the source. The
command check reads `command_flags.parquet` through `PairingArtifacts.load`, which takes the
`MessageExclusions`; the `split_invariants` stage declares the file in `deps`.
The plan (`n_folds`, `holdout`, `messages_per_ruleset`) comes from `params.yaml`, not from the
manifest. The stage reports a failing invariant; it does not loosen a tolerance. `holdout_share_tolerance`
is 0.1 for the 28-ruleset corpus (D38, amended 2026-12-02). It was 0.2 for the first five rulesets
(two English, three Spanish) with one held out per language: the held-out Spanish share (0.5)
could not get closer than 0.167 to the training share (0.667), so 0.1 would have blocked the
pipeline for a reason no fold dealing can fix.

The held-out check is independent of the partitioner's own repair on purpose: it recomputes the
clusters from the written tables.

## Configuration

The `pairing` section of `params.yaml`, read through two views (`PairingBuildSettings`,
`InvariantSettings`; the second reads `n_folds`, `holdout` and `messages_per_ruleset` too), so `dvc.yaml` reruns each stage only for the keys it reads. The seed is
`core.seed`.

| Key | Meaning |
|---|---|
| `output_dir` | Where the artifacts are written. |
| `n_folds` | Folds of grouped cross-validation (D11: 5). 3 until the corpus holds five training rulesets. |
| `holdout.en`, `holdout.es` | Held-out rulesets per language. |
| `holdout_pinned` | Ids of the rulesets to hold out, exactly `holdout` of each language; empty draws them at random, spread over the platforms. |
| `messages_per_ruleset` | Pairs per ruleset (proposal 4.6: 200 to 500). |
| `repair_max_tries` | Swaps tried to give every held-out ruleset a new cluster. |
| `placement_tolerance` | Fraction (0 to 1) of its target that a partition may exceed to take a channel whose duplicate groups it holds. |
| `fold_size_tolerance` | Largest relative distance of a fold's pair count from the mean fold (0.25). |
| `holdout_share_tolerance` | Largest distance between the Spanish shares of held-out and training rulesets (0.1 by D38, amended 2026-12-02; it was 0.2 for the first five rulesets). |

## Departures from D11

- **The unit is the channel, with duplicate groups cut back.** D11 step 1 moves duplicate groups
  whole. The groups chain 36 150 of the 50 077 messages of the first pool into one block, so
  channels move whole and a group that still straddles partitions keeps its largest part. The
  messages cut out are `group_cut` in the manifest.
- **`n_folds` is 3.** D11 says 5 grouped folds. The corpus has three training rulesets, so five
  folds would be empty; the value returns to 5 with the corpus.
- **The swap partner of the repair** (step 3) is a training ruleset of the same language,
  preferring the same platform. D11 says a ruleset of the same stratum (platform, language, size).
- **The stratum of the fold dealing** (step 2) is language and platform, then the fewest rules as a
  tie-break. D11 stratifies by platform, language and message count.
- **No native pairing** (step 4). No Discord server of the pool maps to a ruleset of S1, so every
  pair is a cross-pair and no message follows a native ruleset.
- **Two held-out rulesets** (one per language) instead of about 12, because the corpus has five.

## Choices the decisions leave open

- **Same-language pairing only.** Every message is paired only with rulesets of its own language.
  Proposal 4.5 says ruleset-less communities receive "messages sampled from the pool in the same
  language".
- **Uniform sampling.** The proposal wants the sample stratified by source labels and keyword hits,
  with the share fixed in the pilot. Neither exists yet, so the draw is uniform, one message per
  duplicate group.
- **Left-out messages.** A message is left out when it is `command_only`, when its partition has
  no ruleset of its language, or when its duplicate group was cut back. The manifest counts each
  per language.
- **Siblings of a `command_only` message.** A message in the same duplicate group as a
  `command_only` message stays pairable. Flags are per message, and when the judge disagrees on
  near-identical text, keeping is the safe direction: the filter only drops what it is sure about.
- **Command flags and the pairs schema.** `pairs.parquet` has no command column. A later stage
  that needs the `command_with_content` slice joins `command_flags.parquet` on `message_id`.
- **Exclusion before the channels are dealt.** The alternative, filtering only when each ruleset
  draws its messages, would leave the partitions as they were but count the excluded messages in
  the targets, and a duplicate group could keep a part made only of excluded messages. It would
  also make the quota invariant count duplicate groups that no ruleset can draw.
- **Orphaned parents.** D16 does not say what to do when the parent was not sampled. The raw
  messages hold it, so it is looked up there.
- **Equivalent rules.** A held-out ruleset mostly recombines clusters that training has seen
  (proposal 4.2), so equivalent rules do appear on both sides; what the invariant requires is a
  cluster that appears only in the held-out ruleset.
- **Contrast pairs** need gold verdicts, so they are selected after labeling.

## For S4

`split_invariants_report.json` is the signal that the split is sound. The S4 labeling stage must
list it in its `deps` in `dvc.yaml` next to `pairs.parquet`, so DVC runs S4 only after the suite
passed and reruns it when the report changes. A stage that reads `pairs.parquet` without the
report is not blocked by a leak.

## Running the tests

```
uv run pytest tests/pairing tests/stages/test_pairing_entry_points.py
```

`tests/stages/test_split_invariants.py` skips when `pairing.output_dir` holds no artifacts; the
stage treats a skip as a failure.

## See also

- [rules](../rules/README.md) and [messages](../messages/README.md): the inputs.
- [stages](../stages/README.md): the `pairs_build` and `split_invariants` entry points.
- [docs/reviews/architecture/doc.md](../../../docs/reviews/architecture/doc.md): D11, D13, D16, D28.
