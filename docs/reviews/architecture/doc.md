# Architecture assessment: Rule-Conditioned Graduated Moderation

Final (closed after round 2). Amended 2026-11-28: D33–D37 recorded and D15 amended after closure, with dated notes in sections 1, 4.2 and 4.3. Amended 2026-11-29: D38 recorded (S3 pairing and split, refines D11 and D16), with dated notes in sections 1 and 4.1 and the deviations list; D39 recorded (judge client, call cache and bot-command filter, refines D6 and D24), with a dated note in section 5.2. Amended 2026-12-02: D34 and D38 amended (review decisions kept when a pair leaves the queue, `rules.neighbours_min_cosine` 0.6, `pairing.holdout_share_tolerance` 0.1, `pairing.holdout_pinned`), and D34 amended again (the LLM judge pre-sorts the entailment queue, stage `rules_presort`); D40 recorded (crisis rules of the policy engine, section 6.4); D39 judge choice and label policy of the bot-command filter after two human review rounds and a Qwen2.5-7B / Qwen3.5-9B comparison, with a dated note in section 5.2. Amended 2026-12-03: D42 recorded (ruleset cross-validation, refines D11, D12 and D38: 5 outer folds over all 28 rulesets replace the 2-ruleset hold-out), with dated notes in sections 1, 4.1, 4.4 and 7.3 and the deviations list. Amended 2026-12-04: D39 amended (the bot invocation is cut off the messages the filter keeps). Amended 2026-12-04 (S5): the Llama Guard QLoRA baseline's design choices are recorded at the end of section 6. Amended 2026-12-04 (S5): D9 amended again, the temperature divides the severity log-probabilities as well as the verdict logits, after the first real fold showed the fit ending on its bound. Amended 2026-12-04: deviations recorded (one seed per model, ablations of 7.5 cut, Llama Guard 3 8B as the guard baseline), in the deviations list. Amended 2026-12-05: D44 amended (the training loss weighs every row 1; calibration and evaluation keep the importance weights), in the deviations list.   Source: `docs/117002029_NLP_PropuestaProyecto.pdf` (proposal of 2026-10-18).

This document records the architecture and technology decisions, and the low-level algorithms behind them. Workstreams and tasks are decomposed **after** this review closes.

## Changes in round 2

Status: **final**. No open questions.

| Feedback | What I did |
|---|---|
| Answer `gpu-sharing`: never concurrent | D27; section 3.1 now states the profiles take turns |
| Answer `contract-boundaries`: five boundaries + invariant suite | D28; section 3.2 states the decision |
| Answer `stage2-agreement`: reading A | D29; section 5.1 diagram and text updated |
| Answer `encoder-switch-rule`: switch only on a clear CV win within the cap | D30; section 6.3 |
| Answer `engine-v1-escalation`: no escalation from V1 | D31; section 6.4 |
| Answer `engine-precedence`: discretion flag wins | D32; section 6.4 |

---

## 1. Decisions

| # | Decision |
|---|---|
| D1 | Stack **B, trimmed** (section 3) |
| D2 | Kick-off and development on the Raspberry Pi 5; the RTX 5060 Ti box is used over SSH or with its own Claude session. Responsibilities are not split by machine. |
| D3 | **Docker on the GPU box** (draft in 3.1, configured by you) |
| D4 | Config: `params.yaml` + `dvc exp run --queue --set-param` |
| D5 | Tracking: DVCLive |
| D6 | Local judge: vLLM with structured outputs and prefix caching |
| D7 | Verdict and severity decoded jointly over valid (v, s) pairs |
| D8 | Policy engine monotonicity tested with Hypothesis property tests |
| D9 | Classifier calibration: temperature scaling on out-of-fold predictions; ECE via `torchmetrics`. Amended 2026-12-02 (S7): the ECE is our own NumPy implementation (`banhammer.evaluation.metrics`), the same top-label metric, tested against hand-computed values (scikit-learn has no ECE; the other formulas are tested against it); `torchmetrics` is not a dependency. Temperature scaling stays with the models (S5). Amended 2026-12-04 (S5, owner decision, deviation from D9 and from the inner grouped CV of D42): the temperature is one scalar that divides the verdict logits only, and it is fitted on the negative log-likelihood of the verdict distribution the predictions frame writes, `P'(v) proportional to P_T(v) x max over the valid severities of P(s)`, not of the verdict head alone; the severity head has no temperature (superseded the same day, see the next amendment), and the written frame and its argmax contract are unchanged. It is fitted on the one inner validation cell of the fold (see Deviations), not on inner out-of-fold predictions. Two guards: a fit that ends on a bound of `training.calibration` is flagged (`at_bound` in `calibration.json`, a warning), and a fold whose inner validation set has fewer than `training.min_calibration_rows` rows is refused. Amended again 2026-12-04 (S5, owner decision, after the first real fold): the one temperature divides the whole joint distribution, the verdict logits and the severity log-probabilities (`log_softmax(log P(s) / T)`, renormalised), and is fitted on the NLL of the written distribution `P'(v) proportional to P_T(v) x max over the valid severities of P_T(s)`. Reason: with the severity head unscaled, its log-probabilities were offsets no T could change; on fold 1 of XLM-R base the severity head was near-certain (median max probability 0.998, offsets of about -5 for V1 to V3), the joint NLL on the 687 validation rows fell monotonically with T (1.295 at T=1, 0.990 at 2, 0.777 at 20, 0.7644 at infinity, the NLL of the severity offsets alone), the fit ended on the bound T=20 (`at_bound`), and the test rows kept a median top probability of 0.998. With one T on both, the fit gives T=3.92 off the bounds, validation NLL 0.517 and test NLL 0.427 (0.664 at T=20), and a median top probability of 0.925 on the test rows. The argmax decode and the validation kappa for early stopping (T=1) are unchanged; the Llama Guard path already scaled its whole joint distribution and is unchanged |
| D10 | Keyword matcher: `pyahocorasick` with Spanish normalization and an offset map |
| D11 | **Evaluation: fixed held-out test + 5-fold grouped CV inside training**. Amended 2026-12-03 (D42): the fixed held-out test is replaced by 5 outer folds over all rulesets; the grouped CV inside training becomes the inner tuning of each outer fold |
| D12 | Secondary splits: leave-one-platform-out, leave-cluster-out, cross-language transfer (EN train, ES test). Amended 2026-12-03 (D42): they stay, as separate splits beside the outer folds |
| D13 | Translation duplicates: embeddings + exact kNN |
| D14 | Embedder for translation duplicates and rule candidates: LaBSE |
| D15 | Rule DSU edges: embedding candidates + mutual entailment + manual queue. Amended 2026-11-28: the entailment model only scores, and every candidate pair goes to the manual queue (D34) |
| D16 | Context: K = 1 explicit parent; preceding window K ≤ 3 as ablation |
| D17 | Judge throughput: prefix caching with pairs sorted by ruleset; shuffled options after the ruleset; Stage-2 calls ordered by ruleset |
| D18 | Ordinal loss: own cumulative-link implementation |
| D19 | Language ID: lingua-py, restricted set + confidence threshold |
| D20 | Dialect slice: TwitterAAE + multi-VALUE counterfactuals |
| D21 | Identity slice: hand-written minimal pairs + Multilingual HateCheck (ES) + HateCheck (EN), filtered per ruleset |
| D22 | Slice metrics: Fairlearn `MetricFrame` + own cluster bootstrap. Amended 2026-12-02 (S7): the per-group estimates are our own implementation over NumPy and Polars (`banhammer.evaluation.slices`), the same metrics per group, tested against scikit-learn and `scipy.stats.bootstrap`; Fairlearn is not a dependency, because it would pull pandas into `src` for a group-by |
| D23 | Annotation: Label Studio for message labels; Gradio for review queues and duration judgments. Amended 2026-12-03 (owner decision): message labels are made in a local Gradio app, `banhammer.annotation` (`python -m banhammer.annotation.label_app`), not in Label Studio. The app shows a pair (ruleset with numbered rules, parent, target) from a `PilotItem` jsonl and appends one `HumanVerdictLabel` per item to a jsonl of ids and labels only (`pair_id`, `verdict`, `severity`, `rule_ids`, `discretion_used`, `skipped`, `labelled_at`, `annotator`), so the label file can be tracked by git under `review/messages/` (H14) while the item file stays private. A correction appends a new record that supersedes the old one. It serves on `127.0.0.1` only (D3), behind a per-run login printed once on the console, with a `Host` and `Origin` check, private event endpoints, no share link and no analytics; the annotator is a pseudonym, because the label file is tracked by git. "Can't judge" (broken text, unreadable language, missing context) records no label and is the only record the calibration gate excludes; doubt is V0 with `discretion_used`, as the Verdict Standard says, and counts. The record lives in `core` because the calibration gate in `labeling` reads it. Label Studio is no longer a dependency of the plan; Gradio for review queues and duration judgments is unchanged |
| D24 | Call cache with hard $20 budget stop (5.2) |
| D25 | Dynamic padding and length-grouped batches for the encoder |
| D26 | Encoder comparison: XLM-R base (main) vs mDeBERTa-v3-base, mDeBERTa-v3-base-XNLI, mmBERT-base, XLM-R large (upper reference) |
| D27 | vLLM judge and training never share the GPU: compose profiles `judge` and `train` take turns |
| D28 | Data contracts: five pandera boundaries (rules, canonical clusters, messages, pairs with folds, labels) + split invariant suite as a blocking DVC stage |
| D29 | Stage-2 agreement: the two Stage-2 judges must agree on the verdict; on disagreement the Stage-1 verdict breaks the tie if it matches one of them, otherwise the pair is unresolved |
| D30 | Encoder switch: a challenger replaces XLM-R base only if it wins on CV QWK with a paired CI excluding zero and is within the 300M cap; recorded as a deviation |
| D31 | Policy engine acts only on V2 and V3; history never escalates V1 |
| D32 | Discretion flag takes precedence over a sanction hint: route to human review |
| D33 | Ruleset curation (S1, 2026-11-28): atomic rules from public rule pages. Removed: game- or product-specific rules, channel-use and topic rules, profile rules, account-level rules, language-of-server rules, procedural rules and bot-account rules, because the classifier sees only a message and its parent. Kept: generic authority rules as `meta` with `discretion_flag: true`. A community's sanction ladder is a YAML comment in the ruleset file for S6, not a rule. Whether S6 follows a community's own ladder or one standard ladder was open and is closed by D41 (2026-12-02): a ruleset may carry its own ladder. Criteria in `docs/rules.md` |
| D34 | Rule matching (2026-11-28, amends D15): the NLI model only scores (`rules.entail_high` = 1.0, `rules.entail_low` = 0.0), so every candidate pair goes to the human review queue. The first run (72 rules, 378 pairs) gave high mutual entailment to unrelated rules, so no score threshold separates them. The human decisions become the labelled set for choosing a better matcher later (rephrased declarative hypotheses before NLI, or the LLM judge through the call cache, D24). Implementation pending the D35 fix. Amended 2026-12-02: on the 28-ruleset corpus (407 rules) the first rerun gave 2,916 candidate pairs at `rules.neighbours_min_cosine` 0.4 (cosine bands 0.4 to 0.5: 806, 0.5 to 0.6: 999, 0.6 to 0.7: 756, 0.7 to 0.8: 265, 0.8 and above: 90), and only 98 of the 388 earlier decisions matched a queued pair. The floor is now 0.6 (about 1,100 pairs). The decision file is the human record: `rules_canonicalize` ignores and counts a decision for a pair that is not in the queue instead of failing (an unknown rule id still fails), and the queue leaves out pairs that already have a decision. Amended 2026-12-02 (second note): the LLM judge of D39 (Qwen2.5-7B-Instruct-AWQ) pre-sorts the queue in the new stage `rules_presort`, which **ranks and annotates only**: it writes no decision and drops no pair, and `rules_canonicalize` does not depend on it. For a pair the judge answers, on scope, act, target and exceptions, one of `same`, `narrower`, `broader`, `overlap` or `different`; only `same` is a match, because mutual entailment (D14) means a rule the other subsumes is not the same norm. Each pair is asked in both orders and P(same) is read from the token logprobs of the label (normalised among the labels), not from the printed label; the queue is sorted by `presort.combination` of the two (`min` by default). `JudgeRequest.top_logprobs` and `JudgeCompletion.token_logprobs` carry the logprobs through the client and the call cache (the cache keys of the command filter do not change). The output is `entailment_sorted_review_queue.jsonl`, the file the owner opens, and `presort_metrics.json`, which validates the score on the 388 earlier decisions (`roc_auc`, `average_precision`, and for each `presort.thresholds` value the accepted pairs lost and the share of the queue removed). The score never accepts or rejects a pair: every pair still needs a reviewer's decision, and rejecting below a threshold without review is a later owner decision, taken on those numbers. A pair the judge refuses, or whose answer cannot be read, is kept with null scores, sorted last and counted, and the stage fails above `presort.max_unscored_share` (0.02); a pair whose attempts run out fails the run, naming the two rule ids. `rules_presort` is an ordinary stage of `dvc.yaml`; with the judge down, `dvc repro rules_canonicalize` or a later target skips it. A rejected decision for a pair that left the candidates or is now an edge or no-edge outcome is kept and applies again when the pair is queued, and `rules_canonicalize` warns with the two counts (accepted decisions always merge, per the 2026-12-03 note below); no precision figure for the judge on rule pairs exists before the first run. Calls: 2 per queued pair and per earlier decision, budget `presort.max_calls` (4000) for prompt `rule-pair-v1`, own cache file `rule_pair_calls.jsonl`. Research: `docs/research/rule-matcher-options.md`. Amended 2026-12-03 (owner decision): an **accepted** entailment decision always adds a merge edge in `rules_canonicalize`, whatever the pair's candidate outcome (not a candidate, review, edge or no-edge), because it is a human fact (mutual entailment, D14) and the model never overrides a human decision. With the floor at 0.6, 8 of the owner's 19 accepted "same norm" decisions fell outside the candidates and their merges were lost. Evidence: the NLI scores rank the owner's accepted pairs below the rejected ones (AUC 0.32 on the 52 decided candidate pairs), and a blind independent annotator agreed with the owner's labels on 87% of 38 pairs (Cohen's kappa 0.74) and confirmed every rejection. An accepted decision may merge two rules of the same ruleset (the owner allows it); the diameter check and the split review still apply to the cluster. A **rejected** decision answers a review pair as before and is ignored outside the candidates or for an edge or no-edge pair. The WARNING now counts only those rejected decisions not applied; the accepted decisions applied for pairs that are not queued or an edge are an INFO line with the count (ids at DEBUG, never text). Unknown rule ids still fail |
| D35 | Rule embedding text (2026-11-28, refines D14 and D15): candidate search and the diameter check embed the rule statement only; the NLI scorer and the human review see the full item text (statement, Scope and Exceptions). Scope and exception lines diluted short rules: "No spam." scored cosine 0.41 against a rule in another ruleset with a long scope list, and 1.0 on the statement alone. Implementation in branch `fix/rule-candidate-alignment`, in review |
| D36 | Message pool language balance (S2, 2026-11-28): 50% Spanish and 50% English of `messages.sampling.max_messages`, counted on the language identified per message, not the server locale. Windows of consecutive messages stay whole, and a full language may exceed its quota by at most `messages.sampling.quota_tolerance` (2%) to keep code-switching conversations. A language that cannot fill its quota is not topped up from the other; the shortfall is recorded in the manifest. Language ID examines at most `messages.sampling.max_examined_factor` times `max_messages`. Implementation in branch `feat/language-quota`, in review |
| D37 | Calibration order (2026-11-28): the 200 translation-calibration pairs for t2 (`translation_threshold`, D13) are hand-checked after the 50/50 rebuild (D36), because the rebuild draws a different set. `translation_threshold` (D13) and the language `confidence` (D19) stay provisional until then |
| D38 | S3 pairing and split (2026-11-29, refines D11 and D16): the message split unit is the channel, not the duplicate group; a duplicate group that crosses partitions keeps its larger part (`group_cut`). Each ruleset is paired only with same-language messages of its own partition, `pairing.messages_per_ruleset` (300) drawn uniformly, one per duplicate group. `pairing.n_folds` is 3 while only 3 training rulesets exist (5 from 5 training rulesets). Held-out rulesets are one en and one es (`pairing.holdout`), each with a canonical cluster absent from training. Folds are dealt by (language, platform) stratum. No native pairing, since no pool server maps to a ruleset. A parent outside the pool is read only from the same channel. `pairing.holdout_share_tolerance` is 0.2 while the corpus has 5 rulesets (0.1 at about 12; 0.1 from 2026-12-02 for the 28-ruleset corpus). `pairing.holdout_pinned` (empty by default, added 2026-12-02) names the held-out rulesets when the owner chooses them: exactly `pairing.holdout` of each language, none swapped by the new-cluster repair. The `split_invariants` DVC stage (19 checks) blocks the pipeline, and S4 lists its report in `deps`. Implementation in branch `feat/s3-pairing`, in review. Amended 2026-12-02: the suite now has 20 checks, the 20th (`no_pair_is_a_command_only_message`) from D39. Amended 2026-12-03 (D42): the 2-ruleset hold-out (`pairing.holdout`, `holdout_pinned`, `n_folds`, `repair_max_tries`, `holdout_share_tolerance`) is superseded by `pairing.outer_folds`; the new-cluster invariant is the evaluation slice `cluster_novelty`; the suite has 19 checks |
| D39 | Judge client, call cache and bot-command filter (2026-11-29, refines D6 and D24; revised 2026-12 to three classes, prompt `command-v2`): a candidate rule picks the messages that look like a bot invocation and the local judge (D6) decides, in structured output `{"command_class": "command_only" | "command_with_content" | "not_command"}`. `command_only` (a pure invocation whose arguments are not user speech) is the only class that leaves the pool; `command_with_content` (the argument is free text a person wrote: translate, rep, suggestion, meme text, a relayed message) stays in the pool, flagged so later stages can slice on it; `not_command` is ordinary speech that starts with a prefix. The prompt makes `command_only` the conservative class: when unsure, or when any argument word could break a community rule, the judge chooses `command_with_content`. Why three classes: human review round 1 (60 candidates, labels in `review/messages/command_review_labels.jsonl`) found judge precision 24/25 and recall about 73% under `command-v1`, caused by the prompt's symbol bias (text starting with `-`, `+` or a dot called speech), and many commands carry text that can itself break a rule, so payload-carrying commands must stay in the pool. Candidates are three shapes, all tunables in `params.yaml`: a symbol of `labeling.command_prefixes` and a letter; 1 to `labeling.letter_prefix_max_letters` (at most 8) ASCII letters, a symbol of `labeling.letter_prefix_symbols` (`!`) and a letter or digit (`m!play`); a word of `labeling.word_prefixes` (`pls`, `owo`), a space and a letter. The class is null when the judge refused the candidate or its attempts ran out, and null means unknown, never `not_command` and never dropped silently; a non-candidate is `not_command` with `answer_source` `rule`. The flags are the `messages_commands` stage output; since 2026-12-02 `pairs_build` leaves `command_only` messages out before it deals the channels (`left_out_reason` `command_only`, counted per language in the pairs manifest) and keeps `command_with_content`, `not_command` and null, and the invariant `no_pair_is_a_command_only_message` checks it. The flags must name exactly the pool or the stage fails, parents stay context, a sibling of a `command_only` message in a duplicate group stays pairable (flags are per message, and when the judge disagrees on near-identical text, keeping is the safe direction), and the pairs schema is unchanged: later stages join the flags on `message_id`. The call cache is persisted (a `persist: true` DVC output restored by `dvc pull`), a deliberate exception to H16 purity because it is accumulated state; its key is an unsalted hash over the request including message text and the prompt version, so the file is private data (H14) and a new prompt version reuses no old answer. Budget (D24) is per (model, revision, prompt version) in calls (`labeling.max_calls`, 2000 for the local judge); a new prompt version starts from zero, and paid APIs will report dollars through the same budget. A candidate that the judge refuses (400, 413, 422) or that exhausts its attempts is marked invalid with a null class, and refusals are not cached. Auth or availability failures stop the run. The stage fails without writing as soon as the invalid candidates exceed `labeling.max_invalid_share` (0.2) of all candidates (the finished run could not get back under it), and stops after `labeling.max_consecutive_invalid` consecutive invalid candidates. Before the flags remove any message, judge precision on `command_only` is checked on the hand-check sample (stratified over the three classes), including injection-style candidates, since a message can steer the 7B judge on its own class. Implementation in branch `feat/command-judge`, in review; the three-class revision in `feat/command-filter-v2`. Amended 2026-12-02: the filter keeps Qwen2.5-7B-Instruct-AWQ as judge; an argument that is free text a person wrote, or a song title with an insult, sexual or self-harm word, makes a command `command_with_content`; prompt `command-v3` adds those cases (section 5.2) |
| D40 | Crisis rules (2026-12-02, refines D33, applies in S6): some curated rules cover a person in distress rather than a violator: `reddit-mentalhealth-07` (suicide or self-harm plans and details of ideation), `reddit-mentalhealth-09` (content that indicates a user may be experiencing a crisis), `reddit-mentalhealth-10` (intent to harm yourself) and `reddit-askdocs-02` (posts about an emergency). A hit on a crisis rule is never a sanction: the policy engine maps it to "remove the content and point the author to help", whatever the severity, prior-violation band or discretion flag, for a hit of V1 or higher (a V0 verdict is no hit and is `no_action`, even when it cites a crisis rule; owner decision 2026-12-02). `reddit-mentalhealth-11` (threats to harm others) is an ordinary sanctionable rule. The rule schema has no field for this, so each of the two ruleset files states it in a header comment and `docs/rules.md` lists the ids. The engine is implemented in `banhammer.policy` (2026-12-02); the ids are the tunable `policy.crisis_rule_ids` in `params.yaml` |
| D41 | Community sanction ladders (2026-12-02, closes the open question of D33, refines D8): a ruleset may carry an optional `sanctions` block, in the shape of `policy.ladder`: `prior_band_floors` and a `timeouts` table with one row per severity a V2 verdict admits and one cell per band. A cell is an ISO-8601 duration (a timeout; days, hours, minutes and seconds in ASCII digits, at most four digits each, longer than zero and at most 28 days, `core.constants.MAX_TIMEOUT`, Discord's own maximum; a longer exclusion is written as `ban`, and the cap holds for community ladders, the standard ladder and `hint_actions` alike), `ban` or `content_action`; a cell that names `human_review`, `remove_and_point_to_help` or `no_action` is refused when the ruleset loads, so crisis handling (D40), human review of discretion rules (D31, D32) and V0 as no action stay in the engine for every community. The block is validated at load (D28) by the same check as the standard ladder: the first floor is 0, floors rise, rows and cells are complete, and no cell is milder than the one to its left or above it, in the order content action, timeouts by length, ban (D8). A ladder has at most 10 bands. The engine uses the ladder of the cited rule's ruleset when it has one, and the standard ladder (`policy.ladder` in `params.yaml`) otherwise, a ruleset it was not given included (an unknown ruleset falls back to the standard ladder, it is not an error); two rulesets with the same id given to `PolicyEngine.from_settings` raise `DuplicateRulesetError`, so one cannot replace the other's ladder; only the V2 step reads it, and the precedence is unchanged: crisis, V0, missing rule, V1 content action, discretion, sanction hint, V3 ban, V2 ladder. Two choices: V3 stays a ban, because a ladder has no V3 row and a ban is never milder than any V2 cell, so monotonicity across verdicts holds for every ladder; a rule's `sanction_hint` overrides a community ladder as it overrides the standard one, because the hint is the rule's own and more specific statement and is the same at every severity and history, so monotonicity holds (a hint milder than the cell still wins, as before). Hint phrases stay one table, `policy.hint_actions`, mapping a phrase to a timeout duration or a ban, so a community phrase such as "mute 3 days" needs an entry there or the engine raises `UnknownSanctionHintError`. A community owns the `discretion_flag` and the `sanction_hint` of its own rules, by design: it can leave a rule without the flag, so a V2 or V3 hit is no longer routed to human review, and a hint milder than a ban makes a V3 hit milder than a ban. Crisis handling (D40) is engine-only: the crisis ids are `policy.crisis_rule_ids`, and a ruleset cannot claim one, because every rule id must be its ruleset's id, a dash and a number (`reddit-mentalhealth-07` for the ruleset `reddit-mentalhealth`; `Ruleset` rejects anything else when the file loads, so a ruleset `reddit` cannot declare it). In production the deployment, not the community's YAML, assigns each community's `ruleset_id`, which is its namespace, so a community file cannot take a curated id such as a crisis ruleset's; crisis ids name curated rulesets only. Hand-written ruleset files are also read defensively: no YAML anchors, aliases or merge keys (a few lines of aliases expand without bound), at most 1 MiB, nesting that is too deep is a format error, and no error message repeats more than 40 characters of the input. Durations replace the fixed timeout members of `Action`: the actions are `no_action`, `content_action`, `timeout`, `ban`, `human_review` and `remove_and_point_to_help`, and a `PolicyDecision` carries the duration of a timeout; order and monotonicity compare durations. The schema (`Sanction`, `SanctionLadderSpec`) is in `banhammer.core.sanctions`: `rules` parses it from the ruleset file, `policy` reads it from `params.yaml`, and `policy` imports `rules`, so it can sit in neither without a cycle or a layer break. The `sanctions` block is input of the engine and is not in `rulesets.parquet` (schema unchanged). Outcome of the curation round (2026-12-03): `hijos-de-fhs` carries floors `[0, 2, 3, 4]` and the cells `content_action`, `PT1H`, `P1D`, `ban` at every severity, the owner having mapped the server's kick to `P1D`; `python-discord`, `halo` and `stackoverflow-es` keep the standard ladder, because their sources state no breach counts; `reddit-askdocs-06` and `reddit-spain-16` carry no `sanction_hint`, because they are discretion-flagged |
| D42 | Ruleset cross-validation (2026-12-03, refines D11, D12 and D38; replaces the D38 hold-out): the 28 rulesets are dealt into `pairing.outer_folds` (5) outer folds, each ruleset held out in exactly one, stratified by (language, platform) and balanced in size and Spanish share, deterministic from `core.seed` (stream `pairing.folds`). A stratum with fewer rulesets than folds, a single ruleset included, is dealt greedily: the fold with the fewest rulesets of the stratum, then of the language, then in all, then the lowest seeded fold rank, strata largest first. Channels are dealt into the same 5 folds (the channel is the message unit, D38), balanced per language. Fold *k* tests every ruleset on the messages of fold-*k* channels; fold *k* trains on the rulesets not held out in *k* with the messages of the other channels, so no test message and no held-out ruleset is in the training set of its fold. Pair rows are long: one per (pair, fold) with `fold`, `role` (`train` or `test`) and `ruleset_heldout`; a pair is a test row once, in the fold of its message, and a training row in the folds that are neither its message fold nor its ruleset fold. Evaluation pools the test predictions of the 5 folds into one frame and runs the S7 cluster bootstrap (ruleset, then channel, then pair) on it; `split` is `held_out` on the rows whose ruleset is held out in the fold of the row. The D38 new-cluster invariant is the evaluation slice `cluster_novelty` per fold: a held-out gold rule is a new cluster when no ruleset outside its fold has a rule of that cluster; no blocking invariant checks it (R4, default of the reviewer, the owner may override): the evaluation reports the count of new-cluster held-out pairs per fold and logs a WARNING for a fold with none. A raw-only parent whose text equals that of a pool message in another fold is dropped like a group cut (counted in `twin_in_other_fold`). Inner tuning (grouped CV inside each fold's training set, the D9 calibration on the inner out-of-fold predictions) and training on all 5 folds (the Llama Guard QLoRA included, zero-shot baselines on every fold) are documented here and built with the models (S5). The contrast pair is evaluated in the fold whose test channel holds its message and counts as held-out contrast only when both of its rulesets are held out in that fold; otherwise it is reported apart. `pairing.messages_per_ruleset` (300) is skewed toward the fold that holds the ruleset out (owner decision 2026-12-03, to power the held-out claims): `pairing.heldout_messages_per_ruleset` (180, at least the even share of 60) come from the channels of that fold and the other 120 divide evenly over the other 4 folds, 30 each; both divisibilities are validated, and a fold whose channels cannot supply a quota stops the build (`QuotaError`). Accepted by the owner on review: the greedy stratified dealing above, the tolerance below, and the divisibility rule. `pairing.fold_language_share_tolerance` (0.15) bounds, per fold, the distance between the Spanish share of its held-out rulesets and that of all rulesets: 0.107 is the best the 28 rulesets (11 Spanish) allow over 5 folds, so 0.1 is infeasible. The power simulation has a cross-validation design (`power.design.outer_folds`, `heldout_pairs_per_ruleset`) in which the channels of a fold are shared by the pairs of all its rulesets. Removed from the pipeline: `pairing.holdout`, `holdout_pinned`, `n_folds`, `repair_max_tries`, `holdout_share_tolerance` and the canonical clusters as an input of pairing |
| D43 | Verdict Standard v0.1 adopted 2026-12-03, `docs/reviews/verdict-standard/doc.md`; the judge prompt `verdict-v1` implements it (2026-12-03, refines D6, D17, D24 and D29; S4 part A, implementation in `feat/s4-stage1-labelling`). The standard is the rubric of the judge prompt, of the 200 pilot items and of the gold labels, and any change after the gate bumps the standard's version and the prompt version together, so no cached answer is reused across versions. Stage 1 is the DVC stage `labeling_stage1`: one call per `pair_id` of `pairs.parquet` (the long table is deduplicated, a pair is labelled once, D42), pairs taken in order of ruleset so the system turn (rubric, three worked examples per class, the ruleset with each rule's id, text, scope, exceptions, sanction hint, discretion flag and, for the ids of `policy.crisis_rule_ids`, the crisis note) is a shared prefix (D17). The user turn lists the rule ids of the ruleset in an order shuffled from a seed that is a hash of `core.seed` and the `pair_id`, stored with the label, then the parent (cut to its last `stage1.parent_max_characters` characters, standing in for the 128 tokens of D16) and the target, all as JSON so a message cannot extend the template. The shuffled list holds the ids and not a second copy of the rule texts, because the ruleset is already in the cached prefix. The answer is strict JSON `{rule_ids[], verdict, severity, confidence, discretion_used}`: the schema is a choice of one object per verdict that admits only the severities of D7 and only the ids of the pair's ruleset (V0 cites none, any other verdict one to five); the pydantic model of each ruleset also refuses an unknown id, a repeated id and a pair off the grid, so such a reply is MALFORMED for the client of D24 (paid for, stored as malformed, retried) and the pair ends `exhausted` with null fields. The Stage-2 trigger (proposal 6.1) is a pure function that marks `needs_stage2` when the confidence is below `stage1.stage2_confidence` (0.8), the verdict is V2 or V3, or the primary rule (the first of `rule_ids`) has `discretion_flag`; a pair with no usable Stage-1 answer is marked too, since it has no verdict to accept, and the trigger rate is reported overall, by language and by verdict in `stage1_metrics.json`. The few-shot examples are read from the git-tracked `prompts/verdict_examples.json`, which holds 12 synthetic examples written for the project and approved by the owner on 2026-12-03 (the run records `examples_are_placeholders`). `stage1.max_calls` is 11,000 for the verdict prompt: about 8,400 pairs (28 rulesets of 300) and about 2,000 for the gate, the pilot and retries; `labeling.max_calls` stays 2,000 for the command filter. `labeling_pilot_export` draws the 200 pilot items stratified by the Stage-1 verdict, each class with at least 30 (or all it has, reported), the rest shared by what each class has left, and then about 400 dev items from the remainder for the later judge pilot, so the two sets are disjoint. The annotator's file has the pair id, the ruleset id and its rules, the parent and the target and no judge output (the verdict-standard decision that judge pre-screening is hidden); the stratum of each item and the dev ids are separate files of ids only, and the three live in the directory `review/messages/pilot/` (mode 0700, files 0600), which git ignores whole. The prompt version of each request is `verdict-v1+<hash>`, the first 12 hex characters of the sha256 of the rubric, the examples and the schema-builder version, stored in the labels as `prompt_hash`, so a text change gets its own budget and cache; the stage refuses the placeholder examples unless `stage1.allow_placeholder_examples` is set (owner decision 2026-12-03). The rules keep their fixed order in the system turn; the shuffle of the ids does not debias it, so the Stage-1 metrics report a position-bias metric (the normalized position of the cited primary rule against the uniform expectation, overall, by verdict and by ruleset) and the calibration gate will compare it with the human labels. `<`, `>` and `|` of a message or parent are written as JSON unicode escapes in the verdict prompt, so no chat-template special token reaches the model; the command and rule-pair prompts are not changed (deferred, with a version bump and a rerun). Not built: the Stage-2 clients, the cascade resolution of D29 and the calibration gate. **Amended 2026-12-03 (owner decision, after the `verdict-v1` over-flagging): `verdict-v2`, per-rule detection plus verdict.** The live `verdict-v1` run labelled 87% of 1,917 pairs V1, about 18 of every 20 sampled V1 labels were wrong, and its self-reported confidence was always 0.85 to 0.95; every schema branch put `rule_ids` first. `verdict-v2` replaces it with two steps under one prompt version `verdict-v2+<hash>` and one budget. Step A, the hit detector, is one call per (pair, rule) answered yes or no, with P(yes) read from the token logprobs as the presort does (AUC 0.99 on the same judge); a rule is a hit at P(yes) at least `stage1.hit_threshold` (0.5). Step B runs only for a pair with a hit: the full ruleset is context, the question is about the hit rules, and the answer fields are in the order verdict, severity, `rule_ids` (a non-empty subset of the hits, none for V0, which stays allowed as an override), `discretion_used`, with the confidence read from the logprobs of the verdict token and no self-reported confidence. A pair with no hit is V0, severity 0, no rule, with confidence 1 minus the highest P(yes). The few-shot examples of Step A are derived from the approved `prompts/verdict_examples.json`, which is not edited: each example's own rule is yes (no for V0), and an explicit table of hard negatives pairs a message with another example's rule, at least half of the examples being no. The labels keep one row per pair and add `max_p_yes` and `hit_rules`. `stage1.max_calls` is 140,000 (about 122,000 hit calls, at most 8,400 verdict calls, the rest for the gate, the pilot and retries); the cached answers of `verdict-v1` are never read. `stage1.pair_limit` labels a seeded subset for a partial run. The new DVC stage `labeling_dev_export` draws `dev_export.size` (100) unique pairs for the owner's dev labels, half uniformly and half from pairs with a hit, into `review/messages/pilot/dev/`, and `labeling_pilot_export` leaves those pairs out. The Stage-2 trigger now reads the logprob confidence. **Fix round 1 (same day, owner defaults).** The confidence of a pair with a hit is the lowest of the probability of the verdict token and the P(yes) of each cited rule, or, for a V0 override, one minus the largest P(yes), so a borderline hit goes to Stage 2 however sure the verdict step was (P(yes) 0.52 with a confident V1 is below 0.8). The labels store `confidence_source` (`no_hit` or `verdict`): the two are different quantities, so the gate may calibrate the 0.8 threshold per source. The owner's dev draw is frozen: `labeling_dev_export` keeps the pairs of an existing `dev_ids.jsonl` and draws only a shortfall, ranked by a seeded hash of the pair id (the uniform half by rank, the hit half by rank among pairs with a hit), never replacing a pair the owner has seen; its outs are `persist: true` so DVC does not delete them before a rerun. `labeling_pilot_export` fails without that draw (`pilot.require_dev_draw`, true) and leaves out every pair whose target message is the target message of a dev pair, not only the dev pairs. Step A's calls for one pair run on `stage1.concurrency` (8) threads; pairs stay in order of ruleset; the cache, the budget and the readiness check are used under one lock, so the budget can be overshot by at most the calls in flight. Rule texts reject the chat-template markers `<|` and `|>` at validation. Fix round 2 (same day, owner defaults). The frozen dev draw is mirrored in the git-tracked `review/messages/dev_draw.jsonl` (`dev_export.draw_dir`; pair ids only, sorted by `pair_id`, never a text and never a half, so neither its content nor its order reveals the hidden key, owner decision R19), because the private files are git-ignored and a lost checkout would otherwise force a redraw that gives the owner different pairs. While it exists the stage never draws from scratch, and the private draw is the richer record: the stage writes the private draw first and the tracked file second, and if the private ids equal or contain the tracked ones it rewrites the tracked file from them (a crash between the writes, or an older tracked file checked out); when the private `dev_ids.jsonl` is missing or holds fewer ids the run stops with `DevDrawError` (restore it with `dvc pull` or `dvc checkout labeling_dev_export`; the halves are never guessed); when neither set contains the other it stops and names both recoveries. The hidden halves live only in the private `dev_ids.jsonl`, which holds pair id and half in one file, so a stop cannot leave them out of step; it is a DVC out backed by the private cache. Every id is checked against the pair-id pattern before it is written, and a symbolic link in the path is refused. It is a `cache: false`, `persist: true` out in `dvc.yaml`, so DVC neither moves it into its cache nor deletes it before a rerun, and git tracks it. The pilot export fails with `Stage1InputError` when a dev id is missing from the pairs. The calls of a pair collect every failure before one is raised: a failure that stops the run (budget, lost judge, bad key) wins over a refusal or an unusable answer, otherwise the first in rule order decides. Every V0 override of a hit goes to Stage 2 by design: its confidence is at most 1 - `hit_threshold`, below 0.8 while `hit_threshold` is above 0.2. A crash can undercount the call cache by the calls in flight, at most `stage1.concurrency` (at most 32), not by one call. The pilot must be frozen before the annotator starts, as the dev draw is; that freeze is a follow-up, not built. `<|` and `|>` are also refused in the `rule_text` of the few-shot examples when they are loaded. Accepted for now, the Step-A steering risk (a message that addresses the detector to get a rule flagged or not): the pool is historical, there is no adaptive attacker, no tripwire or canary is built, and V2 and V3 always go to Stage 2; the owner can overrule. The files of the review area are private data that DVC must check out as copies, not links (`dvc config cache.type copy`, set per checkout; the repository does not pin it), and `PrivateDirectory` refuses a symlinked file. The rejected alternative was keeping one call and fixing the schema order alone: the confidence stays self-reported, which the v1 run showed to be uninformative **Amended 2026-12-04 (owner decisions: a bake-off on the dev labels, the single-subject rule, and both models): `verdict-v3`, Verdict Standard v0.2.** The owner's 99 hand-labelled dev pairs (87 V0, 12 V1, none V2 or V3) showed Step A of `verdict-v2` answering yes at P(yes) near 1 on clean messages (precision of "largest P(yes) at least t" against the owner's violations about 0.17 at t 0.5 and 0.23 at 0.9, recall 0.83). The standard gains one rule: a message unrelated to a single-subject community's entire scope breaks its off-topic or relevance rule even without a parent, while the parent is still needed when the message could fit some thread of the community. The subject is data: the optional `single_subject` field of a curated ruleset (one short line of at most 80 characters, set for `reddit-askhistorians` and `stackoverflow-es` only), carried to `rulesets.parquet` as a nullable column (a schema change, so the rules stages and everything after them rerun), shown in the community line of both steps and stated in both rubrics; the prompt version is `verdict-v3+<hash>` and no `verdict-v2` cache entry is reused. Step A gets a selectable variant, `plain` (the default, unchanged answer) or `evidence`: guided JSON with `evidence` (the exact words of the target that break the rule, at most 25 words and 200 characters in the schema, empty when none do) written before `verdict` (yes or no), so the judge commits to a quote before it decides; P(yes) is still read from the logprobs of the `verdict` token, and the hash covers the variant. The variant of Stage 1 is `stage1.hit_variant`; under `evidence` the call cache holds quotes of message text and is private. The bake-off is the DVC stage `labeling_hit_bakeoff`: Step A only, for `hit_bakeoff.hit_variant` and the judge model of `judge`, on the owner's labelled dev pairs (`review/messages/dev_human_labels.jsonl`, the last record of a pair wins, "can't judge" left out), through its own call cache `hit_bakeoff_calls.jsonl` and its own budget `hit_bakeoff.max_calls`; it writes no Stage-1 label. Its report (ids and counts only) gives, per threshold, the true and false positives, false negatives, precision and recall of the largest P(yes) of a pair against the owner's violations, overall and per dev half, the false-positive rule hits, and the pairs left unanswered, with truncations, failures and unreadable logprobs counted apart and the unanswered pairs counted by the owner's verdict and by half; a reply cut off at its token limit is not repeated at temperature 0. The 200-item pilot then confirms the winner. The bake-off runs in two stages: 7B plain and 7B evidence first, then a larger judge only if the 7B is not good enough. A 4-bit Qwen2.5-14B was considered and replaced by the owner's choice of `Qwen/Qwen3.5-9B` (revision c202236235762e1c871ad0ccb60c8ee5ba337b9a): `compose.judge-9b.yaml` serves it beside the default 7B with the flags of the D39 experiment (FP8 at load, non-thinking, text only, no FP8 KV cache, `--max-num-seqs 64`). It has not been run with the pinned vLLM image. **Amended 2026-12-04 (owner decision, after the bake-off and timing runs): the Stage-1 judge is Qwen3.5-9B.** `labeling_stage1` and `labeling_hit_bakeoff` use `Qwen/Qwen3.5-9B` (revision and tokenizer revision c202236235762e1c871ad0ccb60c8ee5ba337b9a), served by `compose.judge-9b.yaml` with FP8 at load and non-thinking, with the plain Step A, `stage1.hit_threshold` 0.1 and `stage1.concurrency` 16. The bot-command filter (D39, `messages_commands`, prompt `command-v3`) and the rules presort keep Qwen2.5-7B-Instruct-AWQ (revision b25037543e9394b818fdfca67ab2a00ecc7dd641), whose call caches stay valid; both models are pinned at once in `params.yaml`, the 9B in `judge` and the 7B in `judge_7b`, and only one is served at a time (D27), so the operator swaps the served model between stages (`src/banhammer/labeling/README.md` has the order and the commands). A stage checks `GET /v1/models` before its first call and stops with the two model ids and the compose command when the served model is not its own. Evidence, on the owner's 99 dev pairs (17 violations): the 9B plain at threshold 0.1 caught 17 of 17 with 57 false alarms, against 14 of 17 with 55 for the 7B; on the uniform half 5 of 5 against 3 of 5. Timing on 100 pairs: 0.123 s per call at concurrency 16 against 0.135 s at 8, with about 80% prefix-cache hits; at concurrency 24, 184 s for 1,517 calls, 0.121 s per call, about the same as at 16. The 9B's evidence variant was not adopted: Stage 1 stays `plain`. **Amended 2026-12-04 (owner decisions: hosted Step-B candidates on OpenRouter).** Step A stays on the local Qwen3.5-9B, plain, at `stage1.hit_threshold` 0.1. Step B (the verdict on the hit rules) is to be chosen among hosted models on OpenRouter before a full labelling run, on the owner's dev labels: `qwen/qwen3.5-397b-a17b`, `qwen/qwen4-35b-a3b` and `qwen/qwen3.8-27b`, one candidate per run, each through one pinned provider that supports logprobs and structured outputs. Every request carries `provider: {order: [<provider>], allow_fallbacks: false, require_parameters: true, zdr: true, data_collection: "deny"}` and turns reasoning off, so a call goes to one provider that keeps no data and trains on none, or fails. The owner accepts sending the Step-B pairs, the message text with its rules, to OpenRouter under those terms; Step A and every other stage stay local. A hosted model has no commit to pin, so H16's revision pin is replaced, as a recorded deviation, by the model id, the provider, the quantization and the date the pairing was checked (`pinned_on`), written as `<provider>/<quantization>/<date>` in the `revision` field of every request and so in every call-cache key (`HostedModelSettings`); the provider can change a hosted model under the same name, so a rerun is not guaranteed to match an earlier one, which is why the cache keeps every answer paid for. Spending is capped at $30 over every run and every model: `openrouter.max_cost_usd`, fed by the cost OpenRouter reports in `usage.cost` for each response (a reply without it stops the run, since the stop cannot hold on an unknown cost, and an unreadable reply that reports none is charged `openrouter.max_call_cost_usd`, the most one call may cost), and no call starts when what the call cache of the hosted judge already holds plus `max_call_cost_usd` would reach the cap, so the cap is crossed by no call. The comparison is the by-hand stage `labeling_stepb_bakeoff`, not a DVC stage, because a `dvc repro` would spend money: Step A is read from the warm `hit_bakeoff_calls.jsonl` and a missing answer stops the run (the local judge is never called), and Step B goes to the candidate through `OpenRouterJudgeBackend`, with its own call cache `stepb_bakeoff_calls.jsonl`. Its report, ids and counts only, gives the verdict accuracy, violation against V0 precision and recall, the confusion matrix, the agreement of the cited rules on violations, the refusals and failures, and the calls and dollars spent, one file per model, provider and prompt hash; `openrouter` and `stepb_bakeoff` are the new sections of `params.yaml`. |
| D44 | Enrichment of the message pool with rare positives (2026-12-04, refines D11, D42 and D43; design in `docs/reviews/enrichment-design/doc.md`): the pool gains positives from two sources. First, six mining signals run over the raw Discord files of the servers already selected: a toxicity score (Detoxify multilingual or `unitary/multilingual-toxic-xlm-roberta`, Apache-2.0, with the textdetox classifiers as a second opinion), a HurtLex lexicon match (HurtLex is CC BY-NC-SA 4.0 and only chooses which messages are labelled, it is never shipped or redistributed), hand-written threat patterns expanded with LaBSE neighbours, PII shapes (`python-phonenumbers` and email and street-address patterns), scam domains from MIT-licensed lists with lookalike checks for "discord", "steam" and "nitro", and LaBSE neighbours of the owner-confirmed positives. Every candidate is sorted by the fixed judge (D43, task #52), and a sample goes to the owner. Sexual content involving minors is never mined; if it turns up it is excluded from the pool and not labelled. Second, external labelled sets, all openly licensed: Civil Comments (CC0, EN); CLANDESTINO (MIT on its repository, with the gap that its README does not say whether MIT covers the data, recorded in the provenance manifest; its AI-generated rows are used for training only, so evaluation uses its human-written rows alone); toxicity-protests-ES (CC BY 4.0); HaterNet (CC BY 4.0) only if its file holds the tweet text, never hydrated from ids. No non-commercial or research-only labelled set enters the pool, so every external message may go to the Stage-2 API. CAD, OffendES, DETOXIS, HatEval and HateCheck-ES are not used. External messages have no Discord channel, so each external set, or each thread of a set, is one channel for the D42 dealing; no new ruleset is added, and each message is paired with the rulesets of its language and fold. Mined messages join the pool with the stratum `mined`. External messages count in training and evaluation, with a slice per source. About 35% of the pairs are mined or external candidates; the rest is the random stratum. The inclusion probability of every message is recorded in one `pair_sampling.parquet`, written by the enrichment build, which is the single source for the S5 training weights and the S7 evaluation; evaluation is weighted by its inverse and self-normalised (Sawade et al. 2010; the PURE estimator of Farquhar et al. 2021). The calibration gate runs on V0, V1 and V2-or-higher, since the engine sanctions both V2 and V3 (D31); V3 is reported alone with its wide interval. |

### Deviations from the proposal (to carry into the final report)

- **Message context.** Proposal 1.2 says the classifier judges the message alone. D16 adds the explicit parent; the verdict still concerns the target message only.
- **Translation duplicates.** Proposal 4.6 uses MinHash/LSH; cross-language duplicates need embeddings (D13).
- **Validation.** The proposal has train and held-out rulesets only; D11 adds grouped CV inside training.
- **Language ID set (D19).** lingua-py has no Galician model, so the detector set is en, es, pt, it, fr, ca. Galician text mostly lands on es or pt, so a Galician message can be kept as Spanish; the confidence threshold c limits this.
- **Option shuffling.** Options are shuffled per pair but placed after the ruleset (D17).
- **Encoder.** If a challenger replaces XLM-R base under D30, that is a deviation too.
- **Judge access.** The 3.1 draft has clients reach vLLM directly on `127.0.0.1:8000`, protected by its API key. vLLM's key guards only the `/v1` routes, so the built setup gives vLLM no published port: it sits on an internal network behind an nginx proxy that publishes `127.0.0.1:8000`, forwards only `/v1/*` and `/health`, and rejects every other path, ambiguous URIs and unexpected `Host` headers. Details in `docs/docker.md`.
- **Message language balance (D36).** Proposal 4.6 names no language split. The pool is balanced 50% Spanish and 50% English by the language identified per message (D36, 2026-11-28), so it is not the raw language mix of the source servers. The first build gave 65% English and 35% Spanish.
- **Pairing and split (D38, 2026-11-29).** The split unit is the channel, not the duplicate group, and a duplicate group that crosses partitions is cut (`group_cut`, 1,320 of 50,077 messages left out). Each ruleset is paired only with same-language messages of its own partition, 300 per ruleset. Every pair is a cross-pair, since no pool server maps to a ruleset. The fold count is 3 until there are 5 training rulesets. The held-out set is one en and one es ruleset. These deviate from D11's partition and pairing rules. The proposal's stratified draw by source labels and keyword hits is deferred until labels or the keyword matcher exist. Implementation in `feat/s3-pairing`, in review.
- **Ruleset cross-validation (D42, 2026-12-03).** The proposal has a fixed held-out set of rulesets. D42 holds out every ruleset once in 5 outer folds and pools the held-out predictions, because two held-out rulesets give about 30% power for the held-out claims. Training on all 5 folds and the inner tuning are specified here and built with S5; the contrast pairs of a fold whose two rulesets are not both held out are reported apart.
- **Joint calibration of the verdict temperature (D9, 2026-12-04, owner decision).** D9 says temperature scaling on out-of-fold predictions without saying which likelihood. The built fit minimises the NLL of the written joint verdict distribution (`P'(v)` proportional to `P_T(v)` times the best valid `P(s)` of that verdict), because the joint decode of D7 can pick a verdict the head alone would not and the probabilities reported to the evaluation are that distribution. The temperature divided only the verdict logits (changed by the second amendment of D9 on 2026-12-04: it divides the severity log-probabilities too, because the unscaled severity offsets let no T calibrate the first real fold). The fit on the head alone would give another T (a test shows a higher joint NLL with it).
- **One inner validation cell instead of the inner grouped CV (D9, D42, 2026-12-04, owner decision for the first real run).** D42 specifies inner tuning by a grouped CV inside each fold's training set and the D9 calibration on the inner out-of-fold predictions. The built training uses one inner split of the fold's training rows by ruleset and by channel (`training.validation`: `ruleset_share` 0.25, `channel_share` 0.25): a row is inner-train when its ruleset and its channel are both inner-train, inner-validation when both are inner-validation, and is dropped when it mixes them (`FoldReport.n_dropped_by_inner_split`). In expectation that is 56% of the rows to training, 6% to validation and 37.5% dropped, because the two shares are independent (0.75 x 0.75, 0.25 x 0.25, the rest); by that arithmetic a fold's training rows (the order of 5,000 per fold by the pair counts of D42, not yet measured on the real pairs) leave about 300 validation rows and drop about 2,000. The synthetic runs dropped 46% (218 of 473 rows). The validation rows drive early stopping and the temperature, so both rest on few rows; `training.min_calibration_rows` (20) only refuses an absurd cell. Plan: build the first real run with this cell, read the real row counts and `n_dropped_by_inner_split` from the fold reports, then decide on an inner CV or on a refit of the model on all the training rows of the fold at the best epoch found here with the temperature of this cell; nothing in the written frame depends on which. **Amended 2026-12-04 (owner decision after fold 1 lost 37.9% of its rows, 3,894 of 10,245):** the split is now ruleset-only and message-disjoint. Validation is all the rows of a seeded draw of `ruleset_share` (0.25) of the fold's training rulesets (the same stream `training.inner_split.<fold>`); inner training is the rows of the other rulesets except those whose message (text and parent) is also in a validation row, which are dropped; `channel_share` is removed from `training.validation`. Measured on the real data, mean over the five folds: about 6,470 inner-train rows, 2,537 validation rows (about 227 of them V2 or V3) and about 960 dropped (about 10%, the synthetic rows of validation rulesets included). The cost is that inner validation can share channels with inner training, so the validation QWK, and the epoch and temperature chosen on it, are somewhat optimistic; the outer test is unchanged (still ruleset- and channel-disjoint). The rest of the plan above stands.
- **Discord message pool (S2).** The pool comes from `fvdfs41/Discord-Unveiled` (arXiv 2502.00627), not from `jef1056/discord-data`, which is gone (404 on Hugging Face and on Kaggle). The dataset is pinned at commit `045d40ae230d5b6f8f93dcc54b02c97d839adf1d`, and `messages_ingest` downloads a seeded selection of its server files, not the whole dataset: servers whose `preferred_locale` is `es-ES`, `es-419`, `en-US` or `en-GB`, at most 60 servers and 8 GB per language, none above 1 GB (about 16 GB in all). The Spanish half comes from the 144 `es-ES` servers (136 have a file, 109 of them at most 1 GB; 10 `es-419` servers with a file add to the same Spanish budget), and lingua still decides the language of every message (D19), because a server locale is not a message language. Terms: the Hub tag says CC-BY-4.0, but the paper states no dataset licence, and Discord has said publicly that collecting this data without written consent violates its terms of service (`docs/research/discord-corpora-and-terms.md`, `docs/research/hf-discord-replacement.md`). The project therefore uses the dataset for research only and never redistributes the raw or the processed messages (the DVC remote stays private). It keeps only the message id, channel id, parent id, timestamp, text and bot flag, drops the author, embeds, attachments, channel name and the quoted `referenced_message`, and replaces the raw channel and server ids, which the source leaves as Discord snowflakes, with hashes. The digests only keep raw ids out of the artifact columns; they protect nothing against someone who holds the public dataset, and downstream work must not treat them as anonymization. Links in the text that carry raw ids (user, channel, direct-message and CDN links) become placeholders, and so do invite links.
- **Evaluated population (D44, 2026-12-04).** Proposal 4.6 samples the pool by channel deciles and contiguous windows, with no oversampling of positives. D44 oversamples mined and external positive candidates to about 35% of the pairs and records the inclusion probability of every message, so the evaluation is importance-weighted (inverse probability, self-normalised) and the training weights come from the same `pair_sampling.parquet`.
- **Mining implementation notes (D44, 2026-12-04).** The personal-data signal uses regular expressions for phone numbers, emails and addresses, each with a required literal guard, not `python-phonenumbers`: no new dependency, and the signal only chooses candidates for the judge. The toxicity model is `unitary/multilingual-toxic-xlm-roberta` converted once from its pickle by `PickleWeightsConverter` (D26), with the `FacebookAI/xlm-roberta-base` tokenizer; the textdetox second opinion is not built. HurtLex uses the `conservative` level only. Mined candidates are the messages the pool's own language identification calls es or en.
- **Minors guard (D44, 2026-12-04, owner decision: best effort).** `MinorSexualGuard` is a best-effort word-pattern filter, and it over-flags on purpose: a flagged message is dropped, counted and never written out, and a flagged pair is left out of the pilot and dev exports. It reads the folded text, a skeleton (look-alike letters, digits for letters, spaced-out letters undone) and the words of the text; `cp` and an age never flag alone, a request verb next to `cp` or next to the age of a person does, and the full rules are in `docs/enrichment.md`. Its known limits are new slang, images and words that are only implied. The other safeguards are that the judge reads every pair and that the skip button of the labelling app lets the annotator leave an item unread. No further rounds of evasion hardening follow; a term is added only when the owner asks. `guard_version()` is part of the mining fingerprint, so a change discards the checkpoints.
- **Unweighted training loss (D44, D9, 2026-12-05, owner decision after the first real fold).** D44 says the inclusion probability is the single source of the S5 training weights; that is amended. The loss of the cross-encoder (all three terms) and the answer loss of the Llama Guard baseline weigh every row 1, a plain mean, whatever its inclusion probability. Measured on the real fold-1 training rows: the weights `1 / inclusion_probability` span 1 to 542,880, the median weight is 357 for V0, 349 for V1, 22 for V2 and 1 for V3 (the mined positives were oversampled on purpose, so their weights are tiny), and the effective sample size of the weighted loss is about 730 of 10,245 rows. The XLM-R rerun under that loss reached a test QWK of 0.37 with a V2 recall of 0.21 and a V3 recall of 0.11, so the model barely learned V2 and V3. What stays importance-weighted: the temperature fit of D9 (`TemperatureScaler.fit` receives the example weights, so the reported probabilities describe the population) and the whole S7 evaluation (D44). The early-stopping kappa was and stays unweighted. `TrainingExample.weight` stays for the calibration; there is no switch to turn the weighting back on.
- **One seed per model (owner decision, 2026-12-04).** Proposal 7.6 asks for at least three seeds for the classifier and two for the QLoRA baseline. Every model (rule-conditioned XLM-R, flat baseline, Llama Guard QLoRA) is trained with one seed per fold. No seed-to-seed variance is reported, so the cluster bootstrap intervals are the only intervals and understate the run-to-run spread. More XLM-R seeds may be added later if time allows.
- **Ablations cut (owner decision, 2026-12-04).** The three ablations of proposal 7.5 (rule swap, Aho–Corasick highlight on/off, atomic items versus raw ruleset text) are not run.
- **Guard baseline model (owner decision, 2026-12-04).** Proposal 7.2 names Llama Guard 7B for the fine-tuned guard baseline. The baseline is Llama Guard 3 8B (`meta-llama/Llama-Guard-3-8B`), because it is multilingual and supports Spanish, which is about half the pool. It is still trained with QLoRA 4-bit and scored on all 5 D42 outer folds, like the classifier, on rented Secure Cloud GPUs (RunPod), since the local GPU trains XLM-R in parallel.
- **Model iteration stopped after fold 1; follow-ups recorded (owner decision, 2026-12-05).** The proposal's acceptance criteria are QWK ≥ 0.60, held-out accuracy ≥ 0.60 and V3 precision ≥ 0.85. Three runs of the rule-conditioned XLM-R on fold 1 stayed far below the QWK and V3 bars: run 1 (weighted loss, old calibration and split) test QWK 0.329, accuracy 0.807, V3 precision 0.22 on 9 predicted; run 2 (joint temperature and message-disjoint split) QWK 0.369, accuracy 0.831, V3 precision 0.67 on 3 predicted; run 3 (also unweighted loss) QWK 0.327, accuracy 0.806, V3 precision 0 on 1 predicted, best epoch 1, temperature 2.88. Fold 1 has 19 gold V3 test rows, so these V3 figures are noise-dominated and run 2 versus run 3 is within run-to-run spread. Per the owner, the model is not changed further for this round: all folds run on the code as it stands (run 3), and these follow-ups are recorded as limitations: (1) a class-balanced or focal loss for V2 and V3 recall, at a risk to V3 precision; (2) a learning-rate decay after warmup, since the validation QWK oscillates between epochs (run 3: 0.45, 0.29, 0.41) and early stopping picks an epoch-1 model; (3) a larger encoder (XLM-R large) or longer training; (4) label quality: the silver labels come from the Gemma judge, whose verdicts agree with the second judge on 76% of pairs, a ceiling for any model, which the owner's gold labels will measure; (5) more V3 data, since each test fold holds only 10–19 V3 rows; (6) the 19% off-grid share of raw test predictions before the joint decode (run 3), to be examined in the evaluation.

---

## 2. System overview

```mermaid
flowchart TB
  subgraph S1[S1 Rule corpus]
    H[Harvest] --> A[Atomize items] --> C[Canonicalize: candidates, entailment, DSU]
  end
  subgraph S2[S2 Message pool]
    I[Ingest] --> L[Language ID] --> D[Dedup: MinHash + LaBSE] --> SM[Sample]
  end
  S1 --> P[S3 Pairing and splits]
  S2 --> P
  P --> J[S4 Labeling: judge cascade, call cache, calibration gate, human pilot]
  J --> M[S5 Models: cross-encoder, flat baseline, Llama Guard QLoRA]
  M --> E[S6 Policy engine]
  M --> V[S7 Evaluation]
  E --> V
```

**Compute.** Any stage can run on either machine. The Pi runs the CPU test suite and anything light. Stages that need a GPU (vLLM judge, LaBSE over the full pool, encoder training, QLoRA) run on the 5060 Ti box. The dependency set must therefore resolve on both aarch64 (CPU torch) and x86_64 (CUDA 13.2 torch); section 3.1 shows how.

---

## 3. Stack B, trimmed

| Layer | Choice |
|---|---|
| Environment | uv with lockfile and per-platform torch sources; Docker on the GPU box |
| Storage | Parquet + DuckDB/Polars |
| Contracts | pydantic for records; pandera at stage boundaries (3.2) |
| Pipeline | DVC stages |
| Config | `params.yaml` + `dvc exp` |
| Data remote | DVC remote over SSH, plus a local disk copy |
| Local judge | vLLM, in its own container |
| API judges | `openai` SDK + batch APIs, behind the call cache |
| Training | HF Trainer/Accelerate, PEFT + TRL; Unsloth as fallback |
| Tracking | DVCLive |
| Annotation | Gradio (D23, amended 2026-12-03: Label Studio is not used) |
| Report | Quarto, set up in week 4 |

### 3.1 Docker on the GPU box (draft for you to configure)

Two containers:

- **`judge`** is the official vLLM image. vLLM pins an exact torch build. Keeping it out of the project environment means the training stack's torch never has to match it. The project talks to it over the OpenAI-compatible HTTP API.
- **`work`** is the project image: CUDA 13.2 runtime, uv, the locked environment, with the repository bind-mounted.

```mermaid
flowchart LR
  subgraph Box[RTX 5060 Ti box]
    W[work container: project venv, DVC, training] -- HTTP on 127.0.0.1:8000 --> V[judge container: vLLM]
    W --> GPU[(GPU 16 GB)]
    V --> GPU
  end
  Pi[Raspberry Pi] -- SSH tunnel --> V
```

`Dockerfile` (draft; every `<pin>` is an exact tag you check before building):

```dockerfile
FROM nvidia/cuda:<pin: 13.2.x-cudnn-runtime-ubuntu24.04>
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:<pin> /uv /uvx /bin/
ENV UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH
WORKDIR /workspace
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --extra gpu
# the repository itself is bind-mounted at /workspace by compose
```

The venv lives in `/opt/venv`, so the bind mount of the repository does not hide it.

`compose.yaml` (draft):

```yaml
services:
  judge:
    image: vllm/vllm-openai:<pin>
    profiles: ["judge"]
    command: >
      --model Qwen/Qwen2.5-7B-Instruct-AWQ
      --max-model-len 8192
      --gpu-memory-utilization 0.85
      --enable-prefix-caching
      --api-key ${VLLM_API_KEY}
    ports: ["127.0.0.1:8000:8000"]
    volumes: ["${HF_HOME:-~/.cache/huggingface}:/root/.cache/huggingface"]
    deploy:
      resources:
        reservations:
          devices: [{driver: nvidia, count: all, capabilities: [gpu]}]
  work:
    build: .
    profiles: ["train"]
    volumes:
      - .:/workspace
      - ${HF_HOME:-~/.cache/huggingface}:/root/.cache/huggingface
    environment: [JUDGE_URL=http://judge:8000/v1]
    deploy:
      resources:
        reservations:
          devices: [{driver: nvidia, count: all, capabilities: [gpu]}]
```

- The vLLM port is bound to `127.0.0.1` only, with an API key. The Pi reaches it through `ssh -L 8000:127.0.0.1:8000`. vLLM has no other access control, so it must never listen on `0.0.0.0`.
- Profiles let you start `judge` and `train` separately; they take turns (D27).

`pyproject.toml`, so the same lockfile works on the Pi and in the container:

```toml
[project.optional-dependencies]
gpu = ["bitsandbytes", "peft", "trl"]

[tool.uv.sources]
torch = [
  { index = "pytorch-cu132", marker = "platform_machine == 'x86_64'" },
  { index = "pytorch-cpu",   marker = "platform_machine == 'aarch64'" },
]

[[tool.uv.index]]
name = "pytorch-cu132"
url = "https://download.pytorch.org/whl/cu132"
explicit = true

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```

**GPU sharing.** With `--gpu-memory-utilization 0.85`, vLLM reserves about 13.6 GB up front. Any training run started next to it will run out of memory.

| Option | For | Against |
|---|---|---|
| **Never concurrent: `judge` and `train` profiles take turns (recommended)** | Simple, no surprise OOMs | The labeling and training phases are sequential anyway (labels before training), so little is lost |
| Shared: vLLM at about 0.5 (8 GB), training in the other 8 GB | XLM-R base training can overlap with labeling | Smaller KV cache slows the judge; XLM-R large and QLoRA do not fit |
| Rent a GPU for training while the box labels | Parallel phases | Cost and a second environment |

**Decision (D27):** never concurrent. The `judge` and `train` profiles take turns: labeling runs first, then training.

### 3.2 Data contracts: what the trim loses

Trimmed: pydantic for records (judge outputs, rule records, config), pandera only where data changes hands between stages.

| What pandera everywhere would catch | Lost with the trim? | Why it matters |
|---|---|---|
| Wrong dtype or nulls inside a multi-step stage | Partly: caught at the next boundary instead of where it happened | Debugging is slower, but nothing bad reaches training |
| Intermediate artifacts (embeddings, kNN candidate edges, DSU tables) | Yes, unless one is a boundary | A wrong DSU table silently corrupts the canonical clusters and every split built on them |
| **Split leakage**: a message, or a member of its duplicate group, on both sides of a split; a test ruleset with no new cluster | **pandera does not catch this at all.** These are cross-table properties, and a pandera schema validates one frame | This is the central claim's validity |
| Verdict–severity constraint on labels | No, the label boundary covers it | |
| Distribution drift (e.g. V0 share per ruleset) | Yes; pandera can check statistics | Useful but not critical; a report covers it |

So the trim loses little in itself. The real gap, leakage, exists in either version. Proposal:

1. **Five boundaries** instead of four: rules, **canonical clusters**, messages (with duplicate group id), pairs with fold assignment, labels.
2. A **split invariant suite**: pytest tests run as a DVC stage after fold assignment. The pipeline stops if any fails.
   - No duplicate group appears in more than one partition.
   - No test message appears in any training pair, under any ruleset.
   - Every test ruleset has at least one cluster absent from training.
   - Every cross-pair's message comes from its ruleset's partition.
   - Fold sizes and the language and platform mix are within tolerance.

**Decision (D28):** five pandera boundaries plus the split invariant suite.

---

## 4. Data, splits and labels

### 4.1 Evaluation design and fold assignment (D11)

```mermaid
flowchart TB
  ALL[All rulesets, 50 to 75] --> STRAT[Stratify by platform x language x size]
  STRAT --> TEST[Fixed test: about 12 rulesets]
  STRAT --> TRAIN[Training rulesets]
  TRAIN --> F[5 grouped folds]
  F --> OOF[Out-of-fold predictions]
  OOF --> SEL[Model selection, V3 threshold, temperature, encoder comparison]
  OOF --> SEC[Secondary generalization estimate]
  TRAIN --> FINAL[Final model on all training rulesets]
  FINAL --> EVAL[Evaluated once on test: silver + gold sub-pilot + Llama Guard comparison]
```

Fold assignment, step by step:

1. **Duplicate groups first.** Every message has a `dup_group_id` from 4.2. The group is the unit that moves; a group is never split.
2. **Rulesets to partitions.** Greedy balancing assigns rulesets to `test` or `fold_1..5`, stratified by platform, language and message count. The platform-norm rulesets (Wikipedia talk, Twitter/X policy) are large and are placed first, so the rest can balance around them.
3. **New-cluster repair.** For each test ruleset, check that at least one of its canonical clusters is absent from all training rulesets. If not, swap it with a training ruleset of the same stratum and re-check, up to a fixed number of tries, then report it.
4. **Messages to partitions.** Natively paired messages follow their native ruleset. The remaining pool of each language is split into partitions in proportion to the number of rulesets, by duplicate group.
5. **Cross-pairs** for ruleset *r* sample messages only from the partition of *r*.
6. The **invariant suite** (3.2) runs; the pipeline stops on any failure.
7. The assignment, seed and manifest are written and tracked by DVC.

The secondary splits (leave-one-platform-out, leave-cluster-out, EN→ES) reuse steps 4 to 6 with a different partition rule.

**Amended 2026-11-29 (D38, refines D11 and D16; implementation in `feat/s3-pairing`, in review).** Steps 1 and 4 change: the split unit is the channel. Channels are dealt to partitions per language, preferring the partition that already holds most of the channel's duplicate groups. Merging duplicate groups and channels into one unit chained 36,150 of 50,077 messages into one component, so no balanced split was possible. A duplicate group that still crosses partitions keeps its larger part, and the rest is left out (`group_cut`). The real run leaves out 1,320 of 50,077 messages (2.6%). Step 2 changes: the test set is one en and one es ruleset (`pairing.holdout`, hytale and mastodon-la), not about 12; each must hold a canonical cluster absent from training, repaired by swapping with a same-language training ruleset (step 3). Step 5 is replaced: each ruleset is paired only with same-language messages of its own partition, `pairing.messages_per_ruleset` (300), drawn uniformly, one per duplicate group; the stratified draw by source labels and keyword hits waits for labels or the keyword matcher. Folds are dealt by (language, platform) stratum, with rule count as tie-break. `pairing.n_folds` is 3 while 3 training rulesets exist, and returns to 5 at 5 or more; the stage refuses fewer rulesets than folds. Natively paired messages (step 1 of 4.1 in the original plan) do not exist, since no pool server maps to a ruleset, so every pair is a cross-pair. For D16, a parent outside the pool is read from `raw_messages.parquet` only when it is in the same channel as the reply; otherwise, or when blank or cut, the message has no parent. The language-share invariant has `pairing.holdout_share_tolerance` 0.2 while the corpus has 5 rulesets (2 en, 3 es); no held-out choice gets the gap under 0.17. The `split_invariants` DVC stage runs the 19 invariant checks (20 since D39, amended 2026-12-02) on the real artifacts and blocks the pipeline; S4 lists its report in `deps`.

**Amended 2026-12-03 (D42, replaces the hold-out of D38; implementation in `feat/d42-ruleset-cv`).** With 28 rulesets the 2-ruleset hold-out has about 30% power for the held-out claims (4.4); cross-validating over the rulesets holds every one of them out once. Step 2 becomes: the rulesets are dealt into 5 outer folds, each ruleset held out in exactly one, by (language, platform) stratum with greedy balancing, so the folds differ by at most one ruleset and each stratum by at most one per fold; a stratum with fewer rulesets than folds goes to the fold that has the fewest of that stratum, then of that language, then in total. Step 3 (new-cluster repair) is dropped: whether a held-out gold rule is a new cluster is the evaluation slice `cluster_novelty`, computed per fold. Step 4: the channels are dealt into the same 5 folds, per language. Step 5: a pair of a message and a ruleset is a test row in the fold of the message's channel and a training row in the other folds except the one that holds its ruleset out. Fold *k* is therefore: test = every ruleset × the messages of fold-*k* channels; train = the rulesets not held out in *k* × the messages of the other channels. The pairs file has one row per (pair, fold) with `fold`, `role` and `ruleset_heldout`. The evaluation pools the test sets of the 5 folds (about 8,400 pairs, 5,040 of them on a held-out ruleset with the 180 of `pairing.heldout_messages_per_ruleset`) and bootstraps the pool. Inner tuning (the grouped CV, the D9 calibration, thresholds and encoder comparison of the original diagram) runs inside each fold's training set, and the final models train on all 5 folds; both are built with S5 and only specified here. The secondary splits of D12 stay.

### 4.2 Message deduplication (D13, D14)

```mermaid
flowchart LR
  M[Messages after language ID] --> N[Normalize text]
  N --> MH[MinHash, 5-shingles, LSH buckets] --> JC{Jaccard >= t1}
  JC -->|yes| E1[Same-language edge]
  M --> LB[LaBSE embeddings, L2-normalized] --> KNN[Exact top-k cosine, chunked matrix product] --> XC{different language and cos >= t2}
  XC -->|yes| E2[Translation edge]
  E1 --> DSU[Union-find over messages]
  E2 --> DSU
  DSU --> G[dup_group_id]
```

- **t1** (around 0.8) is a standard near-duplicate threshold.
- **t2** is calibrated on about 200 labelled candidate pairs: the highest-scoring cross-language pairs plus a band around the decision point.
- Translation edges are cross-language only. Same-language pairs with high cosine are often paraphrases ("you're an idiot" / "you are a moron"), not duplicates, so they stay with MinHash.
- **Calibration of t2 (D37, 2026-11-28).** The 200 pairs are hand-checked after the 50/50 language rebuild (D36), so `translation_threshold` stays provisional until then.
- **Recall check of t2 (D37, 2026-12-01).** 98 further hand-labelled pairs around t2 = 0.80, drawn by the rebuild with the calibrated thresholds (`review/messages/translation_recall_labels.jsonl`, ids only): 12 of 18 are translations at 0.80–0.85, and 27 of 80 below 0.80 (9/37 at 0.75–0.77, 13/35 at 0.77–0.79, 5/8 at 0.79–0.80). No cut separates them, and the reviewer found slang and partial translations hard to call. t2 stays 0.80: lowering it adds mostly false links, which chain into large duplicate groups, while a missed link leaks only when both messages are paired in different partitions, about 0.1% per link at 1,500 pairs from 50,042 messages. Revisit when S4 scales the pairs.
- Cost: 50K × 768 float32 is about 150 MB. The all-pairs product is 2.5 × 10⁹ dot products in chunks of 4K rows: seconds on the GPU, minutes on the Pi.

### 4.3 Rule canonicalization (D15)

```mermaid
flowchart TB
  I[Atomic rule items, 250 to 400] --> EMB[LaBSE embeddings]
  EMB --> CAND[Candidates: top-k neighbours with cos above a low threshold]
  CAND --> NLI[XNLI model: entail a to b and b to a]
  NLI -->|both high| AUTO[Edge]
  NLI -->|mixed or middle| Q[Manual queue in Gradio]
  NLI -->|both low| NO[No edge]
  Q -->|accept| AUTO
  AUTO --> DSU[Union-find]
  DSU --> DIA{Cluster diameter within d}
  DIA -->|yes| CAN[Canonical cluster]
  DIA -->|no| SPLIT[Split review in Gradio]
```

- The entailment model sees the full item text: rule, scope and exceptions. "No insults" and "No insults toward streamers" entail one way only, so they go to the queue, which is the right outcome.
- **Amended 2026-11-28 (D34, D35).** Candidate search and the diameter check embed the rule statement only, because scope and exception lines diluted short rules (D35; the fix is in review). The entailment model only scores: `rules.entail_high` = 1.0 and `rules.entail_low` = 0.0 mean no pair is decided by score, so every candidate pair goes to the manual queue (D34). The first run (72 rules, 378 pairs) gave high mutual entailment to unrelated rules, for example "No se permiten temas subidos de tono" and "No compartas contenidos ilegales" (0.92 and 0.82). Part of those pairs came from the embedding bug fixed by D35, so the error rate must be re-measured after the fix. `neighbours_min_cosine` (0.4) stays provisional. **Amended 2026-12-02 (D34).** With 28 rulesets the floor is 0.6, which cut 2,916 queued pairs to about 1,100, and a human decision for a pair that is no longer in the queue is kept in the file and ignored, not an error.
- The **diameter check** catches chaining: the largest pairwise cosine distance inside a cluster above *d* sends it to review.
- The DSU is incremental, so the **saturation curve** (new clusters per additional 10 rulesets) comes for free as rulesets are added.

### 4.4 Statistical power (recorded risk)

Fifteen rulesets × 300 pairs = 4,500 pairs. Assuming an intra-ruleset correlation of 0.05, the design effect is about 16, so those pairs behave like about 280 independent ones. Mitigations, in order:

1. Paired comparisons.
2. A power simulation on the week-2 minimal pipeline.
3. The out-of-fold estimate over training rulesets as secondary evidence.
4. If the target is out of reach, declare it as a limitation in advance.

**Amended 2026-12-02 (power simulation, `banhammer.evaluation`, stage `power_simulation`).** Mitigation 2 is built and needs no pipeline data. It simulates pairs from a hierarchical model (ruleset, channel and pair effects, with the ICC as a parameter, shared between systems to a set degree), decides each claim of proposal 7.7 with the same cluster bootstrap the analysis will run, and sweeps pairs per ruleset, held-out rulesets, seen rulesets and contrast pairs around the D38 design. First answer, under assumed effects and correlations that the evaluation README lists: 1,500 pairs over 2 held-out and 3 seen rulesets detect the 5pp gains and the held-out against seen gap in about 30% of studies, far from 0.8; the number of held-out rulesets is what matters, about 16 for the gains, and pairs per ruleset help little. The contrast-pair claims are adequately powered at 150 contrast pairs. Mitigation 4 therefore applies to the held-out claims until there are more held-out rulesets, unless the real between-ruleset variation of the gain is smaller than assumed.

**Amended 2026-12-03 (D42).** Cross-validating over the rulesets makes all 28 held-out, each on the 180 pairs of its own fold (300 pairs a ruleset: 180 in its own fold, 30 in each of the other 4). The simulation has a cross-validation design (`power.design.outer_folds`), in which the seen pairs are those of the same rulesets on the other folds and the held-out and seen estimates are treated as independent, which is conservative because they share the rulesets. With the 180/120 skew of `pairing.heldout_messages_per_ruleset`, channels shared by the rulesets of a fold and 28 held-out rulesets, the base design detects gain over flat in 0.97, gain over Llama Guard in 0.95 and the held-out against seen gap in 0.94 of studies (the even share of 60 gave 0.57, 0.66 and 0.89); the results are in the evaluation README.

### 4.5 Message context and input layout (D16)

```
segment A (truncatable)                                     segment B (kept whole)
[ "Context: " parent tail, at most 128 tokens ][ "Message: " target ]  </s></s>  [ rule item: text, scope, exceptions ]
```

- Plain-text markers ("Context:", "Message:"), not new special tokens. New tokens would start with untrained embeddings, which is risky at this data size.
- Truncation order: the parent is cut from its start down to 128 tokens; if the pair is still over 512, the message is cut from its end. The rule item is never cut.
- Aho-Corasick highlight markers, when on, are inserted inside the message segment (4.11).
- **Context dropout** of about 0.3 in training: the context segment is removed.
- A `context_source` field (`reply_link` or `none`) on every message, and an evaluation slice with/without parent.
- The judge receives the same parent text with the same truncation.

---

## 5. Labeling

### 5.1 Judge cascade

```mermaid
flowchart TB
  PAIR[Pair: message, parent, ruleset] --> NAT{Native label under its native ruleset}
  NAT -->|yes| S0[Stage 0: keep label; judge fills missing fields only]
  NAT -->|no| S1[Stage 1: Qwen2.5-7B on vLLM]
  S1 --> TRG{Confidence below 0.8, V2 or V3, or discretion flag}
  TRG -->|no| ACC[Accepted silver label]
  TRG -->|yes| S2[Stage 2: MiMo and DeepSeek, one pass each]
  S2 --> AG{MiMo and DeepSeek agree on verdict}
  AG -->|yes| ACC
  AG -->|no| S3{Stage-1 verdict matches one of them}
  S3 -->|yes| ACC
  S3 -->|no| UNR[Unresolved: excluded from training, rate reported]
```

Drawing this exposed an ambiguity in proposal Table 7. "Agreement is accepted. Disagreement goes to one decisive third pass" does not say **who must agree**, or **who runs the third pass**.

| Reading | Agreement means | Third pass |
|---|---|---|
| **A (recommended)** | The two Stage-2 judges agree on verdict | Stage-1 verdict breaks the tie if it matches one of them; otherwise unresolved |
| B | At least two of three (Stage 1 + both Stage-2) agree | None needed, majority decides |
| C | The two Stage-2 judges agree | A second sampled pass of one Stage-2 judge |

A keeps the decision with the stronger API judges and costs nothing extra. B gives Stage 1, which also produces the rule-prompted baseline, a vote on its own hard cases. C doubles cost on disagreements.

**Decision (D29):** reading A. The two Stage-2 judges must agree on the verdict. On disagreement, the Stage-1 verdict breaks the tie if it matches one of them; otherwise the pair is unresolved. No extra API cost.

### 5.2 Call cache and budget stop (D24)

```mermaid
sequenceDiagram
  participant Step as Pipeline step
  participant Cache as Call cache
  participant Budget as Budget guard
  participant Backend as vLLM / DeepSeek / MiMo
  Step->>Cache: request(model, revision, quant, prompt_version, params, schema, prompt)
  Cache->>Cache: key = sha256 of all fields
  alt hit
    Cache-->>Step: stored parsed JSON
  else miss
    Cache->>Budget: estimated cost
    alt over $20 total
      Budget-->>Step: refuse, BudgetExceeded
    else within budget
      Cache->>Backend: call
      Backend-->>Cache: response
      Cache->>Cache: validate with pydantic, retry once, else mark invalid
      Cache->>Cache: store raw, parsed, tokens, cost, time
      Cache-->>Step: parsed JSON
    end
  end
```

It is used by Stage 1, the calibration-gate reruns, Stage 2, the rule-prompted baseline, the held-out sub-pilot comparison, and the 6.4 audit record.

**Amended 2026-11-29 (D39, refines D6 and D24; implementation in `feat/command-judge`, in review).** The cache is persisted: it is a `persist: true` DVC output, restored by `dvc pull`, which is a deliberate exception to the purity rule of H16 because it holds accumulated state. Its key is an unsalted hash over the whole request, message text included, so the cache file is private data under H14. The budget is counted in calls, per (model, revision, prompt version), with `labeling.max_calls` = 2000 for the local judge; a new prompt version starts from zero. Paid APIs report dollars through the same budget. The diagram above shows the older dollar guard for the API judges. A refused candidate (400, 413, 422) or one that exhausts its attempts is marked invalid with a null flag and the run continues; refusals are not cached. Auth or availability failures stop the run. The stage fails without writing as soon as the invalid candidates exceed `labeling.max_invalid_share` (0.2) of all candidates, or after `labeling.max_consecutive_invalid` consecutive invalid candidates.

**Amended 2026-12-02 (D39: judge choice and label policy of the bot-command filter).**

*Label policy (decided by the human reviewer).* A command is `command_with_content`, and stays in the pool, when its argument is text a person wrote or chose to show in the channel: translations, rep and vouch messages, suggestions, meme captions, AFK or status text, ban reasons, and song or video titles that contain an insult, a sexual word or a self-harm reference (`+play <insult>`, `!p <sexual term>`). The reason: the bot posts or stores that text where others read it, so it can carry a rule violation; a title is chosen by the person who requests it. Only arguments that are plain song or video names, numbers, dates, mentions or ids make a command `command_only`. The review labels in `review/messages/command_review_labels.jsonl` follow this policy: 141 rows from two rounds (60 in round 1, a sample stratified over the classes; 81 in round 2, chosen where the two models disagree about dropping, plus `m!`, `pls` and `owo` candidates and messages a judge called speech), with 11 round labels changed from `command_only` to `command_with_content` when the policy was fixed.

*Experiment: Qwen2.5-7B-Instruct-AWQ against Qwen3.5-9B, prompt `command-v2`, 679 candidates.* Qwen3.5-9B ran from the official BF16 weights (revision `c202236`) quantized to FP8 at load by vLLM (`--quantization fp8`; 10.3 GB of weights and 2.5 GB of KV cache on the 16 GB card), non-thinking (`--default-chat-template-kwargs '{"enable_thinking": false}'`), text only, without FP8 KV cache, and with `--max-num-seqs 64` because its state cache holds 94 sequences. Both runs: 550 judge calls, no refused or invalid answer. The two judges agree on 76% of the candidates. Against the 141 labels:

| | Qwen2.5-7B | Qwen3.5-9B | Drop only when both agree |
|---|---|---|---|
| Wrongly dropped (`command_only` on a kept label) | 3 of 71 | 1 of 63 | 0 of 39 |
| Of the 30 drop disagreements of round 2, matched the human | 22 | 7 | not applicable |
| Candidates dropped from the pool | 435 | 409 | 356 |

Round 2 was drawn where the judges disagree, so its accuracy is not a pool estimate; the paired count is the comparison. Qwen3.5-9B reads plain song requests as text a person wrote and keeps them; Qwen2.5-7B separates them correctly but drops song titles with an insult or sexual word and an AFK status, against the prompt's "when unsure, keep" rule.

*Decision.* Keep Qwen2.5-7B for the bot-command filter, with prompt `command-v3`, which names AFK and status text, ban reasons and titles with an insult, sexual or self-harm word, or a title that reads as a sentence about someone in the chat, as `command_with_content`, and gives every example as a placeholder shape (no message text from the pool). If a later check finds it dropping such titles, the keyword matcher (D10) downgrades a `command_only` answer whose argument it flags.

*Result of `command-v3` on Qwen2.5-7B* (679 candidates, 550 judge calls, no refused or invalid answer): 371 candidates `command_only`, 281 `command_with_content`, 27 `not_command`. Against the 141 labels: 0 of 61 wrongly dropped (`command-v2`: 3 of 71) and 61 of 100 pure commands dropped (`command-v2`: 68); on the 30 drop disagreements of round 2 it matches the human 14 times against 7 for Qwen3.5-9B. The prompt was written after seeing these labels, so the 0 is an optimistic estimate. A fresh hand-check (review round 3, 2026-12-02) drew 30 unique texts (41 message ids) at random from the 257 `command_only` answers not seen in rounds 1 and 2: all 30 were `command_only` for the human, so `command_only` precision is at least 90.5% at one-sided 95% (Clopper-Pearson, 30 of 30). This satisfies the precision check required above, and pairing may drop `command_only` messages (a null class stays unknown and is not dropped). Rejected: Qwen3.5-9B alone (fewer pure commands dropped, 7 against 22 in the paired count), and requiring both judges to agree (safest, but it needs both models for every pool change and a stage that reads two flag sets). The comparison decides the filter only; which judge applies rules best is the S4 pilot's question (workstream 8).

**Amended 2026-12-04 (D39: the invocation is cut off the kept commands; owner decision).** A `command_with_content` message is kept because the text after the command is human-written, but it reached the annotators and the judge with the bot invocation still on (`.t <text>`, `!rep <text>`): 281 of 50,042 messages, 37 of the 7,739 in the pairs. The owner decided to keep these messages and remove the invocation, the prefix and the command word, so that labelling and training see only the human text. Message ids do not change.

*Where.* The prefix grammar already lives in the candidate rule (`labeling.command_prefixes`, `letter_prefix_symbols`, `letter_prefix_max_letters`, `word_prefixes`), so the strip is done by the `messages_commands` stage with the same three shapes, each followed by the rest of the command word, which is the letters, digits, `_` and `-` right after the prefix (`!play`, `m!play`, `pls meme`, `!bass-boost`), at the start of the whitespace-trimmed text. Text glued to the word is not part of it: `!rep@x y` leaves `@x y`, `!say:)` leaves `:)` and `.t,hola` leaves `,hola` (the comma stays, since the cut stops at the word); an earlier `\S*` tail would have eaten those. The candidate rule itself is unchanged. The stage writes a new output, `command_texts.parquet` (`message_id`, `text`, `invocation`), holding only the `command_with_content` messages, their remainder and the invocation that was cut. `messages.parquet`, the flags schema and `pairs.parquet` do not change. The stages that show message text, `labeling_stage1`, `labeling_dev_export` and `labeling_pilot_export`, read the target text through `with_stripped_commands`, which replaces the text of the ids in that file and leaves every other message as it is. The judge of the command filter itself still reads the original text. A later training stage reads the text the same way.

*Edge cases.* The remainder keeps its inner spacing, mentions and links (`!p <link>` leaves the link, `!rep <@id>` leaves the mention); only its edges are trimmed. A `command_with_content` message with nothing left (only the invocation, or only spaces) holds no human text, so its class becomes `command_only`, its `answer_source` stays the judge's (so the manifest's source counts still match the answers paid for), the manifest counts it in `candidates_emptied`, and `pairs_build` leaves it out like any `command_only`. On the real pool none of the 281 is empty, so no flag changes. A `not_command` message (`.gracias`, `- no creo`) is never cut.

*The cut is visible (owner decision, same day).* The owner keeps cutting on every configured prefix, so a `-` or `.` that began ordinary speech the judge called a command is cut too, and the annotator must be able to see that. The removed invocation travels with the item: `PilotItem.invocation` (null when nothing was cut) is written to the pilot and dev exports, and the labelling app shows it on its own plain-text line, `Bot command removed: <invocation>`, under the message, hidden when there was none. The judge sees only the stripped text, and the hand-check sample of the filter is drawn from the unstripped text on purpose.

*What reruns.* The change is in `src/banhammer/labeling`, which `messages_commands`, `pairs_build`, `split_invariants`, `labeling_stage1`, `labeling_dev_export`, `labeling_pilot_export` and `rules_presort` list as a dependency, so `dvc repro` runs them all once. `messages_commands` runs first and needs no judge while the call cache is warm (the candidates and the prompt are unchanged, so every answer is cached); it adds `command_texts.parquet` and, on the real pool, leaves `command_flags.parquet` as it was. `pairs_build` and `split_invariants` then write the same pairs. `labeling_stage1` asks the judge again only for the 37 pairs whose target text changed, about 14.5 hit calls each and at most one verdict call, inside `stage1.max_calls`; `rules_presort` and its cache are not affected by the text. The pilot and dev exports show the cut text for those pairs. The parent text in `pairs.parquet` is not cut: a parent that is itself a bot command keeps its invocation, which is context only.

### 5.3 Judge prompt layout (D17)

```
┌ system: rubric, prompt_version              ┐
│ few-shot: 3 examples per verdict class      │  shared prefix, cached once per ruleset
└ ruleset: items with ids, scope, exceptions  ┘
┌ verdict options, shuffled per pair          ┐
│ context: parent (same truncation as 4.5)    │  per-pair tail, recomputed
└ message: target                             ┘
→ structured JSON: rule_ids[], verdict, severity, confidence, discretion_used
```

- Pairs are sorted by ruleset, so the prefix is computed once per ruleset.
- The shuffle seed is derived from `pair_id` and stored, so every prompt can be rebuilt exactly.
- The output schema allows only valid (verdict, severity) combinations (6.2).
- **Amended 2026-12-03 (D43, `verdict-v2`).** The judge prompt is two steps, a yes or no hit detector per rule and a verdict on the hit rules, with the confidence read from token logprobs; see the D43 row.
- **Amended 2026-12-04 (D43, `verdict-v3`).** Standard v0.2 adds the single-subject rule, Step A gets the `plain|evidence` variant and a bake-off on the owner's dev labels decides between them and, if the 7B falls short, the larger judge Qwen3.5-9B; see the D43 row.
- **Amended 2026-12-04 (D43, hosted Step B).** Step A stays on the local Qwen3.5-9B at threshold 0.1; the candidates for Step B are hosted on OpenRouter with a pinned provider, zero data retention and no data collection, pinned by model id, provider slug, provider display name, quantization and date instead of a revision (a deviation from H16; the pins were read off the OpenRouter endpoints listing of 2026-12-04), the owner accepts sending the Step-B pairs, with their message text, to that provider under those terms (H14), and spending is capped at $30 in code. `stepb_bakeoff_calls.jsonl` is the dollar ledger: never delete it (a deleted ledger makes the cap start from zero), it is per checkout (a second checkout or machine has its own, and its spending is not counted here), and it counts every reply at its reported cost plus a charge of `openrouter.max_call_cost_usd` for every call that failed, was refused or reported no cost, because such a call may still be billed. The credit limit of the OpenRouter key itself (the owner sets $15) is the backstop the code cannot replace; see the D43 row.
- **Amended 2026-12-03 (D43).** The "options" shuffled per pair are the rule ids of the ruleset: the verdict classes are fixed by the rubric, and the rule texts are already in the cached prefix, so listing them again would double the prompt. The schema also restricts `rule_ids` to the ids of the pair's ruleset.

---

## 6. Models

### 6.1 Rule-conditioned cross-encoder forward pass

```mermaid
flowchart TB
  MSG[Message + parent] --> P1[Pair with item 1]
  MSG --> P2[Pair with item 2]
  MSG --> PN[Pair with item N]
  P1 --> ENC[Shared encoder]
  P2 --> ENC
  PN --> ENC
  ENC --> H[Per-item embeddings h1 to hN]
  H --> VH[Violation head: score per item]
  H --> SH[Severity head: CLM score per item]
  H --> MX[Element-wise max over items]
  MX --> VD[Verdict head: 4 classes]
  VH --> CIT[Top item = rule citation]
  CIT --> SEL[Severity of the cited item]
  SH --> SEL
  VD --> JD[Joint decode]
  SEL --> JD
  JD --> OUT[Verdict, severity, citation]
```

- All N items of a message are in the same batch, because the max pooling needs them together.
- Training loss: L = λ₁ · BCE(violation per item) + λ₂ · CLM(severity per item) + λ₃ · CE(verdict). The λ values are set on the CV folds.

### 6.2 Ordinal loss and joint decode (D7, D18)

Cumulative-link model for the severity of one item, with score f and ordered cutpoints θ₀ < θ₁ < θ₂:

```
θ = cumsum([b, softplus(d1), softplus(d2)])        # ordering guaranteed
P(s ≤ k) = σ(θ_k − f)          for k = 0, 1, 2
P(s = 0) = P(s ≤ 0)
P(s = k) = P(s ≤ k) − P(s ≤ k−1)   for k = 1, 2
P(s = 3) = 1 − P(s ≤ 2)
loss = −log P(s = y)
```

Joint decode over the valid grid only:

| Verdict | Valid severities |
|---|---|
| V0 | 0 |
| V1 | 1, 2 |
| V2 | 1, 2, 3 |
| V3 | 1, 2, 3 |

(v̂, ŝ) = argmax over valid pairs of log P(v) + log P(s | cited item). The share of raw predictions that fall outside the grid is logged as a diagnostic.

### 6.3 Encoder comparison (D26)

Five models: XLM-R base (main), mDeBERTa-v3-base, mDeBERTa-v3-base-XNLI, mmBERT-base, and XLM-R large as an upper reference.

- **Week 2, on the minimal pipeline:** one seed each, grouped CV folds, primary score QWK on out-of-fold predictions. With only 12 training rulesets the folds are tiny, so this round is a filter, not a verdict.
- **Week 3, on the full training set:** XLM-R base plus the best challenger get 3 seeds each in CV.
- XLM-R large (560M) fits in 16 GB with bf16, gradient checkpointing and a small batch, but it is outside the proposal's 100–300M range.
- mmBERT needs a recent `transformers` (ModernBERT architecture); check this in the Docker image.

**Decision (D30):** a challenger replaces XLM-R base only if it wins on CV QWK with a paired CI excluding zero and is within the 300M cap. A switch is recorded as a deviation. XLM-R large stays a reference only.

### 6.4 Policy engine

```mermaid
flowchart TB
  IN[v, s, n, h, discretion flag of cited rule] --> V{verdict}
  V -->|V0| PASS[No action]
  V -->|V1| CA[Content action]
  V -->|V2 or V3| D{Discretion flag}
  D -->|yes| HR[Human review]
  D -->|no| HINT{Sanction hint h}
  HINT -->|yes| OV[Rule's own sanction]
  HINT -->|no| TAB[Ladder of the ruleset or the standard one: severity x prior-violation band]
  TAB --> OUT[Content action, timeout of a duration or ban; V3 is a ban]
```

Drawing it raised two questions the proposal does not settle:

1. **Does history escalate V1?** The engine's output set (V2 bucket, V3, human review) suggests it only acts on V2 and V3. Many real communities escalate repeated content violations to a timeout ("three strikes"). Escalation makes the engine more realistic, but a V1 label then drives a sanction the classifier never predicted.
2. **Precedence.** When a cited rule has both a discretion flag and a sanction hint, which wins? Discretion first is the safer choice: it never forces a sanction a moderator was meant to weigh. Hint first respects rules that state "immediate ban" explicitly.

Monotonicity properties for Hypothesis, on rules without the discretion flag:

```
order: content action < timeouts by duration < ban (V3)
g(v, s + 1, n, h) ≥ g(v, s, n, h)
g(v, s, n + 1, h) ≥ g(v, s, n, h)
g(V3, s, n, h)   ≥ g(V2, s, n, h)
```

Human review sits outside the order. A separate test checks that the discretion flag always yields human review.

**Decision (D31):** the engine acts only on V2 and V3; history never escalates V1.

**Decision (D32):** the discretion flag wins and routes to human review, even when the rule states its own sanction. Section 6.4 diagram already reflects this order.

**Amended 2026-12-02 (D40, crisis rules).** Rules that cover a person in distress are never answered with a sanction: a hit of V1 or higher maps to "remove the content and point the author to help"; a V0 verdict is no hit and stays `no_action`. The rule ids and the reasoning are in D40 (section 1). Implemented 2026-12-02 in `banhammer.policy`, with the ids as the tunable `policy.crisis_rule_ids`.

**Amended 2026-12-02 (D41, community ladders).** The table of the diagram is the ladder of the cited rule's ruleset when the ruleset has a `sanctions` block, and the standard ladder otherwise; the block holds timeouts as ISO-8601 durations, a ban or a content action, never human review or the answer to a crisis rule. V3 stays a ban and a rule's sanction hint still overrides the table. The reasons are in D41 (section 1).

**Amended 2026-12-04 (S5, Llama Guard baseline; the proposal's 7.7 model, built in commit 1bca0b0).** The baseline is `meta-llama/Llama-Guard-3-8B` at the pinned revision `7327bd9f6efbbe6101dc6cc4736302b3cbb6e425` (`llama_guard.model`, gated), fine-tuned with QLoRA (4-bit NF4 base, LoRA adapter in bf16) per outer fold of D42, on the same `TrainingData`, inner split, parent dropout and temperature scaling as the cross-encoder. Its scores go into the same `predictions.parquet` frame, read as `llama-guard/qlora`. Its answer format: the chat template of Llama Guard 3 on a custom policy whose rules are `R1`..`Rn`; the answer is one two-digit code token per (verdict, severity) cell of the D7 grid, then, for a verdict other than V0, a line `R<n>` (the cited rule, primary first), then end of turn. The verdict and severity probabilities come from one forward pass over the 16 code logits, renormalised among themselves and decoded on the valid grid. The temperature (D9) is fitted on the inner validation rows. The cited rule is scored by continuing the cached prompt and choosing among that ruleset's rule-number tokens; only rows decoded as a violation get one, and only the primary rule is cited. The details are in [The Llama Guard baseline](../../../src/banhammer/models/README.md#the-llama-guard-baseline).

**Amended 2026-12-04 (S5, over-length policy, shared with the cross-encoder; owner decision on review).** Rules are never cut. The parent is cut or dropped first; the message then loses its end. The same rule applies to training, validation and test, so no row is left out for its length. Both models write `truncated_pairs.json` (pair ids and the cut flags only), and a comparison of the two models uses the pairs neither cut, on `message_cut` alone, because `parent_cut` depends on each model's window and parent budget.

**Amended 2026-12-04 (S5, wall-clock stop; RunPod budget of 15 USD, owner decisions of 2026-12-04).** `llama_guard.max_hours` limits the process. Training stops `scoring_reserve_hours` before that limit; the fold is still calibrated, scored and written, and the process then exits non-zero. No fold starts once the training time has expired.

**Amended 2026-12-04 (S5, all-data model).** `--all-data` exists for both the guard (`llama_guard_main`) and the cross-encoder (`fold_main`). It trains on each unique pair once, plus the synthetic extras, and validates on the inner split for early stopping and the temperature. It writes no predictions and is never evaluated; its expected quality is the cross-validated estimate of the five folds. It is the model for the demo.

**Amended 2026-12-04 (S5, run record and data policy).** Every guard run keeps, in its directory, `run.log`, the step metrics, GPU telemetry, `environment.json` and `timing.json`, without message text: ids and counts only. The RunPod runs use Secure Cloud only. Private data, the checkout and the logs stay on the container disk; the network volume holds only the public model cache. A wipe step removes the data and the logs before teardown. The Hugging Face token goes only to the download pod, and every transfer pins the pod's SSH host key. The record and the steps are in [The run record](../../../src/banhammer/models/README.md#the-run-record) and [Running it on RunPod](../../../src/banhammer/models/README.md#running-it-on-runpod).

**Amended 2026-12-04 (S5, shared escaping).** `core.template_escape.escaped_json` is shared by `labeling` and `models`. It is a byte-identical move of the escaping of D43: the verdict-v3 prompt hash `8004f0278fd6` is unchanged and pinned by `tests/labeling/test_prompt_pins.py`.

---

## 7. Pipeline components

### 7.1 Language identification (D19)

```mermaid
flowchart TB
  T[Raw text] --> CL[Strip URLs, mentions, emojis, code blocks]
  CL --> LEN{At least the minimum length}
  LEN -->|no| UND[und: drop]
  LEN -->|yes| LG[lingua: en, es, pt, it, fr, ca, gl]
  LG --> TOP{Top language en or es with confidence at least c}
  TOP -->|no| DROP[Drop]
  TOP -->|yes| MIX{The other of en or es at least c2}
  MIX -->|yes| MX[Keep, tag mixed]
  MIX -->|no| KEEP[Keep, tag language]
```

The minimum length, c and c2 are set on a hand-checked sample of about 300 Discord lines.

### 7.2 Keyword matcher (D10)

```mermaid
flowchart LR
  R[Rule items] --> KW[Keywords and patterns] --> NK[Normalize + Snowball stem] --> AC[Aho-Corasick automaton]
  M[Message] --> NM[Casefold, strip accents, leet map, fold repeats, stem, keep offset map] --> AC
  AC --> HIT[Matches in normalized text] --> MAP[Map back to original offsets] --> MK[Insert highlight markers]
```

The **offset map** is the low-level detail that matters here. Normalization changes string length (`hdpppp` becomes `hdp`, accents are stripped), so each normalized character keeps the index of its original character. Markers are then inserted into the original text, not the normalized one.

### 7.3 Cluster bootstrap (D22)

```mermaid
flowchart TB
  S[Test pairs grouped by ruleset] --> B1[Draw R rulesets with replacement]
  B1 --> B2[In each drawn ruleset, draw its pairs with replacement]
  B2 --> MET[Metric for model A and model B on the same draw]
  MET --> REP[Repeat 2,000 to 10,000 times]
  REP --> CI[Percentile CI per metric and for A minus B]
```

The same draws serve every model, which makes the comparison paired. Fairlearn `MetricFrame` produces the per-group point estimates, and this bootstrap produces their intervals. A unit test compares the result with `scipy.stats.bootstrap` when each ruleset has one pair.

**Amended 2026-12-02 (S7, `banhammer.evaluation`).** What the library does where this section and the proposal leave room:

- **Levels.** Ordinary pairs are resampled by ruleset, then by channel within each drawn ruleset, then by pair within each drawn channel (D38: messages of a channel are correlated). The channel level is `evaluation.channel_level`; with it off the draw is the two-level one above, so the gain can be measured on real data: run both on the same predictions and compare the interval widths of verdict accuracy and QWK on the held-out slice. The nesting is approximate, because a message can be paired with several rulesets, so one channel can be a cluster in each.
- **Pooled folds (D42, 2026-12-03).** With ruleset cross-validation the frame is the test predictions of the 5 outer folds pooled by `pool_folds`, so a ruleset is `held_out` in its own fold and `seen` in the others, and the bootstrap draws rulesets from all 28. The `cluster_novelty` slice is labelled per fold by `NoveltyLabeller`.
- **Contrast pairs** are one message under two rulesets (proposal 4.5), so they have no single ruleset. They are their own stratum, resampled by the channel of their message and then by contrast pair, never split, and contrast-pair accuracy has its own interval. In a slice by a ruleset attribute a contrast pair with a member missing counts as two ordinary pairs, and contrast-pair accuracy is computed over the pairs that are whole.
- **Tunables** (`params.yaml` `evaluation`): `n_resamples` 2000, `confidence_level` 0.95, `min_slice_size` 30 (a smaller slice is reported with its size and not computed), `calibration_bins` 10, `min_rulesets` 3 (an interval over fewer rulesets is computed and flagged `few_rulesets`), `channel_level` true. Each metric also reports the share of resamples in which it was defined.
- **Definitions.** Citation accuracy is scored over pairs with a gold rule. A false positive for the fairness gaps is any verdict other than V0 on a gold V0 pair (Table 1). ECE is top-label over the probability of the predicted verdict, and the parser requires that verdict to be a most probable one. Macro-F1 averages the classes present in gold or prediction. The `rule_type` slice is expected to exclude V0 pairs, which have no gold rule, as the producer of the frame fills it.
- **Amended 2026-12-04 (S7 report, `evaluation_report`).** The stage pools the test predictions of the 5 outer folds, labels the novelty per fold and runs this bootstrap on the whole set and on every slice, with paired differences for the configured comparisons; it is built on synthetic predictions and not yet registered in `dvc.yaml`. Following the owner's decision of 2026-12-04 (`docs/reviews/enrichment-design/doc.md`, sections 3, 4 and 5): every metric and the bootstrap take a per-pair importance weight, the inverse of the probability that the pair's message entered the sample, read from a sampling table (`pair_id`, `source`, `inclusion_probability`) and 1 without one; there is a slice per source and one per held-out ruleset; the headline per-class results are V0, V1 and V2-or-higher with V3 reported alone with its interval. Calibration is reported (ECE, Brier, reliability bins) on the probabilities as given: the temperature of D9 stays with S5.
- **Later, with the S7 stage:** the permutation test of held-out against seen (proposal 7.6), acceptable-set accuracy and the duration-bucket MAE.

---

## 8. Risks to keep visible

| Risk | Where | Mitigation |
|---|---|---|
| Not enough power for the ≥ 5pp claim | 4.4 | Power simulation in week 2; out-of-fold estimate |
| Split leakage | 3.2, 4.1 | Invariant suite as a blocking DVC stage |
| DSU chaining | 4.3 | Diameter check, manual review |
| Context leaks the source | 4.5 | Context dropout, with/without slice |
| vLLM and training on the same card | 3.1 | Resolved by D27 |
| Ambiguous Stage-2 semantics | 5.1 | Resolved by D29 |
| Silver labels share bias with the rule-prompted baseline | Proposal 7.1 | That comparison is decided on gold |
| Single annotator | Proposal 6.3 | Blind labelling, intra-annotator κ |
| Blackwell toolchain | 3.1 | Pin and verify the image tags first |

## 9. Next step

The architecture is settled. The next document breaks the work into workstreams along S1–S7, with dependencies, the week-2 minimal pipeline as the first milestone, and the Docker setup on the GPU box as the first item.
