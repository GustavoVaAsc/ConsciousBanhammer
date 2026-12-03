# Workstreams

The work after the architecture review (`docs/reviews/architecture/doc.md`, section 9), split along S1–S7. The first milestone is the week-2 minimal pipeline (proposal 8.2): 15 English rulesets, 12 for training and 3 held out.

## Steps

| # | Step | Depends on | Parallel | Owner | Status |
|---|---|---|---|---|---|
| 0 | **Bootstrap:** `pyproject.toml` (uv, per-platform torch sources, ruff and mypy configuration, `gpu` extra), `uv.lock`, pre-commit, `tests/test_hygiene.py`, root `conftest.py`, import-linter, `core/` (constants, errors, settings, seeding), `params.yaml`, `dvc.yaml`, DVC init | — | Blocks all code | code | Done (PR #2) |
| 1 | **Docker on the GPU box (D3, D27):** pinned CUDA 12.8 and vLLM image tags with Blackwell (sm_120) support, `Dockerfile`, `compose.yaml`, smoke test of the `judge` and `work` profiles | `work` image: `uv.lock` from #0. `judge`: nothing | `judge` alongside #0 | code | Done (PR #3; torch moved to 2.15 on CUDA 13.2 in PR #6) |
| 2 | Ethics and terms check for every external corpus (proposal 4.6) | — | Any time | human | Partial. Discord Unveiled cleared (research use only, H14). Open: quoting terms for mastodon.la and the Stack Exchange policy pages; Hytale and Halo invite links unverified |
| 3 | Harvest the first 15 English rulesets, 3 held out; keep harvesting toward the full target | — | Any time | human | Partial. 28 rulesets (17 English, 11 Spanish), 407 rules: 72 in the first 5 (PR #13), 67 in the 5 Mastodon rulesets (D33) and 268 in 18 rulesets of the second harvest (12 Reddit, 4chan /b/, two Discord servers, a Fediverse instance and two newspaper comment sections), curated (review round 1 settled). The English milestone of 15 is reached. Open: choose the 3 held out; criteria in `docs/rules.md` (D33) |
| 4 | **S1 rules:** atomize, LaBSE, XNLI entailment, DSU, Gradio queue (D14, D15) | #0 | With 5, 8–11 | code | Code and first run done (PRs #8, #10, #13, #17, #19; rerun with the calibrated pool in #24). 388 pairs reviewed by hand (D34), 19 accepted, 58 canonical clusters. Rerun on the 28-ruleset corpus (407 rules) gave 2,916 candidate pairs at floor 0.4; the floor is now 0.6 (about 1,100 pairs) and the decision files are kept as the human record: a decision for a pair that left the queue is ignored and counted, a decided pair is left out of the queue (2026-12-02). Stage `rules_presort` (judge P(same) in both orders, sorted queue and validation on the 388 decisions; ranks only) is written, not yet run on real data (2026-12-02). Open: review the new queue, a better matcher than the NLI model (D34), statement-only NLI text, Gradio review app (D23; JSONL review for now) |
| 5 | **S2 messages:** ingest, language ID, MinHash + LaBSE dedup, sampling (D13, D19) | #0 | With 4, 8–11 | code | Code and run done (PRs #9, #11, #12, #18, #22, #24). Pool 50,042 messages, 50/50 en/es (D36). Calibrated: `translation_threshold` 0.80 on 200 pairs plus a 98-pair recall check (D13, D37), language ID 18 candidate languages at confidence 0.25 on 200 messages (D19). Open: 189-message duplicate group to inspect; ingest follow-ups; optional margin scoring (below) |
| 6 | Verdict Standard v0.1 and the 200 gate pilot items in Label Studio (D23) | Data from #4, #5; #3 | Writing the standard can start now | human | Not started |
| 7 | **S3 pairing:** pairs, grouped folds, split invariant suite as a blocking stage (D11, D28) | Schemas of #4, #5 | After 4 and 5 | code | Code and run done (PR #21; run in #24). 1,500 pairs over 5 rulesets, hytale and mastodon-la held out, 3 folds; 19/19 split invariants pass; `holdout_share_tolerance` 0.1 for the 28-ruleset corpus (D38, was 0.2 for 5), and `pairing.holdout_pinned` (empty for now) lets the owner choose the held-out rulesets instead of the random draw. `pairs_build` now leaves out the `command_only` messages of the flags of #8 (null means unknown and stays; D39, 2026-12-02); open: rerun `pairs_build` and `split_invariants` on the current flags (20 tests in the suite) |
| 8 | **S4 labeling:** call cache and $20 budget stop, vLLM client, prompt builder, Stage-2 clients, calibration gate (D6, D17, D24, D29) | Code: #0. Run: #1, #6, #7 | Code yes; run later | code | In progress. Judge client, call cache, budget stop and the `messages_commands` bot-command filter merged (PRs #23, #25, D39); first GPU run of the filter and its review sheet next. Open: prompt builder, Stage-2 clients, calibration gate; S4 stages depend on `split_invariants_report.json`; Stage-1 judge pilot before the verdict run: Qwen2.5-7B-AWQ (proposal Table 7, control) against Qwen3.5-9B non-thinking, Gemma 4 12B-it and Qwen3-14B-AWQ on a separate dev set of about 400 labelled items, disjoint from the 800 gate items; switch only on a kappa gain of at least 0.05 with a 95% paired-bootstrap CI excluding 0, under 1% refusals or invalid outputs and no per-language regression above 0.05 (`docs/research/judge-candidates-local-16gb.md`, `docs/research/judge-selection-evidence.md`); the bot-command filter is also rerun on Qwen3.5-9B to compare |
| 9 | **S5 models:** cross-encoder, cumulative-link loss, joint decode, flat baseline, keyword matcher (D7, D10, D18, D25) | Code: #0. Training: labels from #12 | Code yes; training later | code | Not started. Code can start |
| 10 | **S6 policy engine** with Hypothesis property tests (D8, D31, D32) | #0 | Fully independent | code | Code done as a library (`banhammer.policy`, crisis rules of D40, a community's own ladder from its ruleset or the standard one, D41, Hypothesis tests); no DVC stage until S5 outputs exist. Open: filling `sanctions` blocks in the curated rulesets (a curation round); standard ladder values are provisional, to be tuned when S7 results exist |
| 11 | **S7 evaluation:** metrics, cluster bootstrap, slices (D9, D22) | #0 | Yes | code | Not started |
| 12 | Judge run over the minimal-pipeline pairs | #1, #6, #7, #8 | No: GPU holds the judge alone (D27) | GPU box | Blocked on #6, #8 |
| 13 | Train and evaluate the baselines and the classifier; power simulation (4.4) | #9, #11, #12 | No: after labeling (D27) | GPU box | Blocked on #9, #11, #12 |

The milestone (proposal 8.2) asks for 15 English rulesets. The corpus added Spanish rulesets and a 50/50 language balance for the message pool early (D33, D36); the English target of 15 is reached with the second harvest, and what remains open in #3 is the choice of the held-out rulesets.

## Parallelism

- **Now (#0, #1, #4, #5 and #7 done; #8 in progress):** #8, #9, #10 and #11 can go on as code now as independent subpackages; each tests against doubles of the backends. #7 is in progress. The human tracks #2, #3 and the standard in #6 run alongside; writing the standard can start now.
- **GPU:** labeling (#12) and training (#13) take turns (D27). Code is parallel; GPU runs are serial.
- **Merge hotspots:** `params.yaml`, `dvc.yaml`, `CHANGELOG.md`, `docs/dependencies.md`, `pyproject.toml` and `uv.lock` are shared by every branch. Add dependencies one branch at a time, and rebase before merging.

## Optional follow-ups

Worth doing if time allows; nothing depends on them.

- **Translation duplicates: better score, not a better threshold (D13, D37).** Raw LaBSE cosine has no clean cut around t2 = 0.80 (recall check, `doc.md` 4.2). Score the 298 hand-labelled pairs already in `review/messages/` (ids only, embeddings recomputed) with:
  - raw cosine;
  - the margin criterion of arXiv:1811.01136 (cosine against the mean of each side's nearest neighbours), which demotes generic short messages;
  - margin plus mutual nearest neighbours.

  Compare how well each separates the labels. Add a minimum length or length-ratio filter for two-word messages. Count the candidate pairs per cosine band over the whole pool, to turn the per-band rates into numbers of missed links. If margin clearly wins, it gets its own threshold, a decision record and a rebuild. Best done before S4 scales up the pairs, when a missed link starts to leak more often. No GPU and no new labelling.

## After the milestone

Week 3 scales to the full corpus: Spanish pool and rulesets, the human pilot with the 300-message held-out sub-pilot, retraining, and the Llama Guard QLoRA. Week 4 runs the headline metrics, ablations, fairness slices and error analysis. The descope ladder is in proposal 8.3.
