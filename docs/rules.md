# Rule corpus (S1)

How the rule corpus is written, validated and canonicalized. The decisions behind it are D14 and D15 in `docs/reviews/architecture/doc.md` (4.3) and D28; the code is `src/banhammer/rules/`.

## Ruleset files

A curator writes one YAML file per ruleset, `<ruleset_id>.yaml`, in `rules.rulesets_dir` (`params.yaml`, the git-tracked `rulesets/` directory at the repository root). The file holds the provenance of the harvest and one record per **atomic** rule item: a sentence with several prohibitions is written as several records. No model splits rules.

```yaml
ruleset_id: askspain
platform: reddit
language: es
source_url: https://www.reddit.com/r/askspain/about/rules
harvest_date: 2026-11-02
terms_note: Public rule page; rule text quoted for research, no user data.
rules:
  - rule_id: askspain-01
    ruleset_id: askspain
    text: No se permiten insultos ni descalificaciones personales.
    scope: Comentarios y publicaciones
    exceptions: Citar un insulto para denunciarlo
    sanction_hint: null
    rule_type: conduct
    discretion_flag: false
```

| Field | Meaning |
|---|---|
| `ruleset_id` (file) | Lowercase slug (`a-z`, `0-9`, `_`, `-`); equals the file name without `.yaml`. |
| `platform` | Lowercase slug (`a-z`, `0-9`, `_`; the first character is a letter or a digit), such as `reddit`, `discord` or `4chan`. Stratifies the held-out split (D11). |
| `language` | `en` or `es`; one language per ruleset. Stratifies the split and picks the labels of the embedded text. |
| `source_url`, `harvest_date`, `terms_note` | Provenance and terms (H14, proposal 4.6). `harvest_date` also fixes the order of the saturation curve. |
| `single_subject` | Optional: what a community whose whole scope is one subject is about, a short noun phrase such as `history questions and answers` (Verdict Standard v0.2). A message unrelated to it breaks the off-topic or relevance rule even without a parent. Leave it out for a community with several threads (news, politics, general discussion), where the parent decides. Set so far for `reddit-askhistorians` and `stackoverflow-es` only. The judge prompts render it in the community line (`verdict-v3`). Not blank; a chat-template marker fails the load like the rule texts. Unlike `sanctions` it is written to `rulesets.parquet` (nullable column `single_subject`). |
| `sanctions` | Optional: the community's own sanction ladder (D41), see [Sanction ladder](#sanction-ladder-sanctions-d41). Leave it out when the community states none; the policy engine then uses the standard ladder. |
| `rule_id` | Unique across the whole corpus; lowercase slug that may contain `.`. Must be the file's `ruleset_id`, a dash and a number (`askspain-01`), so a ruleset cannot claim the id of a rule of another one, such as a crisis rule (D40): a ruleset `reddit` cannot declare `reddit-mentalhealth-07`. In production the deployment assigns each community's `ruleset_id` (its namespace), not the community's own YAML, so a community file cannot take a curated id; crisis ids name curated rulesets only. |
| `ruleset_id` (rule) | Must equal the file's `ruleset_id`; it catches a record copied from another file. |
| `text` | What the rule says; not blank. |
| `scope`, `exceptions` | Where the rule applies and when it does not; leave out or `null` when the rule states none, never blank. |

The four texts of a rule (`text`, `scope`, `exceptions`, `sanction_hint`) reach the judge as they are written (D43), so none may hold a chat-template marker, `<|` or `|>`: the load fails with the file name. A single `<`, `>` or `|` is fine. The few-shot examples of the judge prompt (`prompts/verdict_examples.json`) get the same check on their `rule_text` when they are read.

| `sanction_hint` | A sanction the rule states itself (for example "ban"), free text; the policy engine (S6) reads it through the phrases of `policy.hint_actions`. |
| `rule_type` | `harm`, `conduct`, `integrity` or `meta`. |
| `discretion_flag` | `true` when the rule leaves room for moderator discretion; required, so it is never forgotten. |

The loader (`RuleCorpusLoader`) reports every problem with the file name: unknown or missing keys, an unknown `rule_type`, empty text, a rule naming another ruleset, a rule id used twice (inside a file or across files), a ruleset id used twice, a file name that differs from its `ruleset_id`, a YAML key written twice, and malformed YAML. YAML is loaded with a safe loader.

YAML anchors, aliases and merge keys (`&base`, `*base`, `<<: *base`) are not accepted and fail the load with the file name: a few lines of aliases expand into a structure of exponential size, and a reviewer reading the file does not see the merged value. A file larger than 1 MiB (`MAX_RULESET_FILE_BYTES`) is refused before it is parsed, and a document nested too deeply is a format error. Error messages never repeat more than 40 characters of the input.

The text that is entailed for an item is its full text: the rule, then a `Scope:` line and an `Exceptions:` line when present (`Ámbito:` and `Excepciones:` in a Spanish ruleset). The text that is embedded, for the neighbour search and the cluster diameter, is the rule statement alone: a long scope or exceptions line would pull the embedding of a short rule away from the same statement in another ruleset. Rules with the same statement but different scope or exceptions therefore embed identically, so the diameter check cannot see scope differences; the NLI model and the human review judge those. With the current params (`entail_high` 1.0, `entail_low` 0.0) the candidate pairs go to human review; the one exception is a pair whose float32 entailment probability rounds to exactly 1.0 both ways, which still becomes an edge (none did on the first run: 378 of 378 pairs were queued).

### Curation criteria

A curator keeps a rule only when the classifier can enforce it from the message and its parent alone (D33, 2026-11-28). The classifier never sees the channel, the profile or the account, so a rule that depends on them cannot be decided from text.

| Decision | Kind of rule | Example |
|---|---|---|
| Keep | Conduct and harm rules that judge the message content | "No se permiten insultos ni descalificaciones personales." |
| Keep as `meta`, `discretion_flag: true` | Generic moderator authority | "Staff have the final say." |
| Remove | Game or product specifics: exploits, cheats, leaks and datamining, username sales | |
| Remove | Channel use and the topic of the channel | |
| Remove | Profile, username and avatar | |
| Remove | Account level: alts, ban evasion, account responsibility, age requirements | |
| Remove | Language of the server | "English only" |
| Remove | Procedure: how to report, how to contact staff, moderator actions by DM | |
| Remove | Bot accounts | |

A community's sanction ladder is not a rule. A ladder the curator has not yet turned into a `sanctions` block stays as a YAML comment at the top of the ruleset file, for the policy engine (S6, see section 6.4 of `docs/reviews/architecture/doc.md`), and the engine does not read it:

```yaml
# Sanction ladder (not a rule, for S6): 5 chances: timeout, temporary kick, permanent ban
ruleset_id: askspain
```

D41 closes the question of one standard ladder or one per community: a ruleset may carry a `sanctions` block, and the engine uses it for that community's rules; a ruleset without one gets the standard ladder (`policy.ladder` in `params.yaml`). Only `hijos-de-fhs` carries a `sanctions` block so far (the owner's decision of 2026-12-03: a content action below two prior violations, then a one-hour timeout, a one-day timeout for the "kick", and a ban from four, the same at every severity); every other curated ruleset keeps the standard ladder, and filling more is a curation round of its own.

### Sanction ladder (`sanctions`, D41)

The optional `sanctions` block has the shape of the standard ladder in `params.yaml`:

```yaml
sanctions:
  prior_band_floors: [0, 2]
  timeouts:
    1: [content_action, PT30M]
    2: [PT30M, P3D]
    3: [P3D, ban]
```

- `prior_band_floors` are the lowest prior-violation counts of the bands: the first is 0, they rise strictly, and there are at most 10. Here the bands are "fewer than two prior violations" and "two or more".
- `timeouts` has one row for each severity a V2 verdict admits (1, 2 and 3), and each row has one cell for each band. A cell is one of: an ISO-8601 duration, which is a timeout of that length; `ban`; or `content_action`. Durations use days, hours, minutes and seconds, in ASCII digits with at most four digits each (`PT10M`, `PT1H`, `P3D`, `P1DT12H`), and are longer than zero and at most 28 days (`P28D`, Discord's own maximum); a longer exclusion is `ban`. Weeks, months and years are not accepted, because they are not fixed lengths; write `P7D` for a week. A `T` needs at least one component after it (`P1DT` is refused).
- The order is a content action, then timeouts by length (so `PT24H` and `P1D` are equal), then a ban. A cell is never milder than the one to its left (more prior violations) or above it (a lower severity). A table that breaks this is refused when the file loads (D8).
- A cell cannot name anything else. `human_review`, `remove_and_point_to_help` and `no_action` are not accepted, and the load fails with the file name. Human review of discretion rules (D31, D32), the answer to a crisis rule (D40) and V0 as no action stay in the engine for every community.
- The ladder is read for V2 verdicts only. A V1 verdict is a content action, a V3 verdict is a ban, and a rule's own `sanction_hint` overrides the ladder, as it overrides the standard one (D41).
- The community owns the `discretion_flag` and `sanction_hint` of its own rules, by design: leaving the flag off keeps a rule out of human review, and a hint milder than a ban softens a V3 hit. Crisis handling is not the community's: the crisis ids are `policy.crisis_rule_ids`.
- A ruleset the engine was not given falls back to the standard ladder; two rulesets with the same id raise `DuplicateRulesetError`.

The `sanctions` block is input of the policy engine and is not written to `rulesets.parquet`, whose schema is unchanged.

The corpus spans strictness on purpose. `mastodon-la` (Spanish, 6 rules) is the lenient end and `stackoverflow-es` (Spanish, 19 rules) is the strict end, chosen from `docs/research/lenient-ruleset-candidates.md` and `docs/research/strict-academic-ruleset-candidates.md`. The quoted text of the `mastodon-la` and Stack Exchange pages is unverified; each file's `terms_note` says so.

### Crisis rules (D40, 2026-12-02)

A rule that covers a person in distress and not a violator is never answered with a sanction. The S6 policy engine maps a hit on it (a verdict of V1 or higher) to "remove the content and point the author to help", whatever the severity or discretion flag; a V0 verdict is no hit and stays `no_action` (D40 in `docs/reviews/architecture/doc.md`, section 6.4). The crisis rules are:

- `reddit-mentalhealth-07`: suicide or self-harm plans, and details of suicide or self-harm ideation;
- `reddit-mentalhealth-09`: content that indicates a user may be experiencing a crisis;
- `reddit-mentalhealth-10`: intent to harm yourself;
- `reddit-askdocs-02`: posts about an emergency.

`reddit-mentalhealth-11` (threats to harm others) is an ordinary rule. The ruleset schema has no field for this, so each of the two files states it in a header comment, and this list must match them. The engine reads the list as `policy.crisis_rule_ids` in `params.yaml`; a new crisis rule is added there as well.

## Stages

All paths and thresholds are in the `rules:` section of `params.yaml`. The four stages are wired in `dvc.yaml` as `rules_atomize`, `rules_candidates`, `rules_presort` (optional for the canonical path: nothing downstream reads it) and `rules_canonicalize`; their entry points are in `src/banhammer/stages/`, and `uv run dvc repro` runs them in this order (a stage can also be run by hand from the repository root, for example `uv run python -m banhammer.stages.rules_atomize`):

1. `rules_atomize`: validates the files and writes `rules.parquet` (the rules boundary: the eight fields) and `rulesets.parquet` (platform, language, provenance, rule count). Nothing is written if any file is invalid.
2. `rules_candidates`: embeds the rule statements with LaBSE, takes, for each ruleset, the `neighbours_k` nearest items among the rules of all other rulesets with cosine at least `neighbours_min_cosine` (so same-ruleset items never use up the `k` places), scores entailment in both directions with the NLI model, and writes `candidate_pairs.parquet` (each pair once, `rule_a < rule_b`, with both probabilities and the outcome) and `entailment_review_queue.jsonl`, which holds the review pairs that have no decision in `entailment_decisions.jsonl` yet (the file is read, never changed, and is a `deps` of the stage). Both entailment probabilities at least `entail_high`: edge. Both at most `entail_low`: no edge. Anything else: review. Pairs inside one ruleset are not candidates. The outcome is decided on the float32 probabilities; the stored scores are rounded to 6 decimals, so a stored 0.8 can belong to a review pair that was just below the threshold.
3. `rules_presort` (optional, needs the local judge; D34, 2026-12-02): sorts the entailment review queue by the LLM judge's P(same) and writes `entailment_sorted_review_queue.jsonl`, the file to open for review, and `presort_metrics.json`. See [Pre-sorting the queue](#pre-sorting-the-queue). `rules_canonicalize` does not read it.
4. `rules_canonicalize`: reads the candidate pairs and the decisions, merges edges with a union-find, checks each cluster's diameter, and writes `canonical_clusters.parquet` (one row per rule: `cluster_id`, `rule_id`, `ruleset_id`, `cluster_size`, `diameter`, `resolution`), `saturation_curve.parquet` and `split_review_queue.jsonl`. It removes the clusters and curve of an earlier run first, so they exist only after a run that succeeded, and it fails with `ReviewPendingError` while any review pair or flagged cluster has no decision. Review pairs come first: while one lacks a decision the split queue is left as it was (it cannot be computed yet); once every review pair is answered, the split queue is rewritten, empty when no cluster is flagged. DVC deletes a stage's outputs before it runs it, so under `dvc repro` an unfinished review leaves no split queue instead of an old one.

### Pre-sorting the queue

The NLI model gives high mutual entailment to unrelated rules, so the queue has no score order worth reading (D34). `rules_presort` asks the local judge (Qwen2.5-7B-Instruct-AWQ, the model of the command filter) whether the two rules state the same norm, comparing their scope, act, target and exceptions. A rule that is narrower than the other is **not** the same norm (D14): `No <act> toward <group>` against `No <act> toward anyone` is `narrower`, not `same`. The pair is asked in both orders, and each answer's P(same) is read from the token log-probabilities, so it is a score between 0 and 1 and not a yes or no. The queue is sorted by the lower of the two (`presort.combination`), best first.

It ranks and annotates only. It writes no decision and drops no pair: the sorted queue holds exactly the pairs of `entailment_review_queue.jsonl`, and the decision file is not touched. **The score never accepts or rejects a pair**: every pair, whatever its score, still needs a reviewer's line in `entailment_decisions.jsonl`, and a pair the judge refused, or whose answer cannot be read (null scores), is sorted last and reviewed like any other. The stage fails when more than `presort.max_unscored_share` of the pairs are left unscored, and also when a pair's attempts run out (a flapping judge), naming the two rule ids, so a true match never sits silently at the bottom; the call cache makes the rerun cheap. Read from the top; a pair far down with `verdict_ab` and `verdict_ba` both `different` is almost certainly not a match, and a pair whose two orders disagree is worth a look wherever it sits. Whether to reject below a score without reading is a later decision, made on `presort_metrics.json`: the stage asks the judge about the pairs already in `entailment_decisions.jsonl` and reports, for each `presort.thresholds` value, how many accepted pairs would have been lost (`recall_of_accepted`) and what share of the queue would have been removed (`queue_removed_share`), plus `roc_auc` and `average_precision` of the ranking, for `all_decided` and for `in_candidates` (the decisions whose pair is still a candidate, with the cosine and NLI scores ranked beside the judge's). Rule ids and labels are all that leave the decision file; the texts are the public rule texts.

```
uv run --env-file .env dvc repro --single-item rules_presort
```

`rules_presort` is a normal stage of `dvc.yaml`, so a plain `uv run dvc repro` runs it and needs the judge. When the judge is down, run `uv run dvc repro rules_canonicalize`, or a later target such as `split_invariants`: none depends on the presort, so DVC does not run it.

The judge must be up (`docker compose --profile judge up -d --wait --wait-timeout 1500`) and `VLLM_API_KEY` set, unless the call cache already holds every answer. The call count is 2 per queued pair plus 2 per earlier decision, less what the cache holds; the budget is `presort.max_calls`. Details are in the [labeling README](../src/banhammer/labeling/README.md#the-entailment-presort).

Every Parquet and JSONL file is written to a temporary file in its directory and moved into place, so an interrupted run never leaves a half-written artifact. The curve is written before the clusters boundary, and the rulesets manifest before the rules.

In `dvc.yaml`, `rules_canonicalize` declares `entailment_decisions.jsonl` and `split_decisions.jsonl` as `deps`, so DVC reruns it when a reviewer answers a queue; the stages declare the queues as `outs` file by file, never the directory, so DVC never deletes a decision file. The decisions are human work, so `rules.review_dir` is the git-tracked `review/rules/` directory (the queues in it are ignored by git and tracked by DVC), and the two decision files are committed empty: DVC needs a dependency to exist, and an empty file means no decisions yet. `dvc repro` stops with an error at `rules_canonicalize` while a review is pending (`ReviewPendingError`); that is the normal state until every queued pair and flagged cluster has a decision, not a failure to fix. Each stage depends only on the `params.yaml` keys it reads, so a change of `diameter_max` reruns `rules_canonicalize` and not the NLI scoring of `rules_candidates`.

A cluster id is `c-` plus the smallest `rule_id` of the cluster. `resolution` is `auto` (diameter within `diameter_max`), `kept` (over the limit, a human kept it whole) or `split` (a human split it).

## Review files

JSON Lines, UTF-8, in `rules.review_dir`. The queues are written by the stages (they are DVC outputs); the decisions are written by the reviewer (or later by the Gradio app of `annotation/`, D23). A missing decisions file means no decisions yet. The decision files are the human record and are never trimmed. An **accepted** entailment decision always adds a merge edge, whatever the pair's candidate outcome (not a candidate, review, edge or no-edge): it is a human fact (mutual entailment, D14, confirmed by the owner, 2026-12-03) and the model never overrides it. It may merge two rules of the same ruleset; the diameter check and the split review still apply to the cluster it forms. `rules_canonicalize` logs at INFO how many accepted decisions it applied for pairs that are not queued or an edge. A **rejected** decision answers a review pair; for a pair outside the candidates, or one that is now an edge or no-edge outcome, it is ignored and one WARNING counts the two groups (the pair ids at DEBUG, never text). Those decisions stay in the file and apply again if the pair is queued. A pair that already has a decision is left out of the queue, so a pair is never reviewed twice. These still fail: a malformed line, two decisions for one pair or cluster, an entailment decision naming a rule id that is not in the corpus, and a split decision for a cluster that was not flagged.

`entailment_review_queue.jsonl`, one line per unsettled pair that has no decision yet:

```json
{"rule_a":"askspain-01","rule_b":"mexico-03","text_a":"...","text_b":"...","cosine":0.81,"p_entail_ab":0.69,"p_entail_ba":0.99}
```

`entailment_decisions.jsonl`, `rule_a` before `rule_b` as in the queue; `accept: true` makes the pair an edge:

```json
{"rule_a":"askspain-01","rule_b":"mexico-03","accept":true}
```

`split_review_queue.jsonl`, one line per cluster over the diameter limit:

```json
{"cluster_id":"c-askspain-01","diameter":0.74,"members":[{"rule_id":"askspain-01","text":"..."},{"rule_id":"mexico-03","text":"..."}]}
```

`split_decisions.jsonl`: a partition of the members into groups. One group keeps the cluster whole; several groups split it into one cluster each. Every member appears in exactly one group.

```json
{"cluster_id":"c-askspain-01","groups":[["askspain-01","mexico-03"],["reddit-07"]]}
```

`entailment_sorted_review_queue.jsonl` (written by `rules_presort`, not read by any stage): the lines of the queue, best first, each with the judge's answers:

```json
{"rule_a":"askspain-01","rule_b":"mexico-03","text_a":"...","text_b":"...","cosine":0.81,"p_entail_ab":0.69,"p_entail_ba":0.99,"p_same":0.93,"p_same_ab":0.97,"p_same_ba":0.93,"verdict_ab":"same","verdict_ba":"same"}
```

`p_same` is the score the file is sorted by (the lower of the two orders by default). `p_same_ab` and `verdict_ab` are the judge's answer with `rule_a` shown first, `p_same_ba` and `verdict_ba` with `rule_b` first; a verdict is how the second rule shown stands to the first (`same`, `narrower`, `broader`, `overlap`, `different`). Decisions are still written to `entailment_decisions.jsonl` as above.

Review the entailment queue first; a change of entailment decisions changes the clusters, so split decisions made earlier may no longer match and are rejected.

## Saturation curve

`saturation_curve.parquet` has one row per `saturation_step` rulesets (and one for the last), adding rulesets in harvest order (`harvest_date`, then `ruleset_id`): `rulesets_added`, `rule_count`, `cluster_count` (canonical clusters reached so far) and `new_clusters` (growth since the previous row). Harvesting stops when the new clusters per additional 10 rulesets fall below 5% of the clusters so far (proposal 4.2). The curve uses the final clusters, so split decisions are reflected.

## The NLI model

`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, pinned to a commit in `params.yaml`: MIT licence, 278M parameters, one `model.safetensors` of 548 MB, and a `tokenizer.json`, so the sentencepiece file (`spm.model`) is not needed and the download allow-list (safetensors, JSON, text) is unchanged. It is loaded only through `download_snapshot` and offline, without remote code.

Measured on the pinned model with LaBSE (see the integration tests): translated rule pairs score 0.98 to 0.99 both ways; unrelated rules score below 0.03; but the model is unreliable on imperative rule text. "Spam is forbidden." against "No insultes a otros miembros." scored 0.65 and 0.88, and the general ban "No insults." did not entail "No insults toward streamers." (0.002) while the reverse scored 0.98. The mutual test and the review queue exist for this. LaBSE is a bitext model: translations score 0.92 to 0.95, but same-language paraphrases ("Spam is forbidden." against "No spam or self-promotion.") score 0.44 to 0.50, so a floor of 0.5 would drop them. `neighbours_min_cosine`, `entail_high`, `entail_low` and `diameter_max` are **provisional**: they must be calibrated on a labelled sample of candidate pairs, the way D13 calibrates `t2`, before the first full run.

Note (2026-11-28): on the first real run (72 rules, 378 candidate pairs) the model gave high mutual entailment to unrelated rule pairs: "No se permiten temas subidos de tono" and "No compartas contenidos ilegales" (0.92 and 0.82), "No se permite el gore explícito" and "No hate speech" (0.86 and 0.96), "No inappropriate language" and "No se permite contenido NSFW" (0.98 and 0.96). The measurements above are kept as they were taken. Because wrong pairs reach 0.98, no threshold separates them, so every candidate pair goes to human review (D34 in `docs/reviews/architecture/doc.md`), and the NLI scores only.
