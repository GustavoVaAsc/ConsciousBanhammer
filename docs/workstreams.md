# Workstreams

The work after the architecture review (`docs/reviews/architecture/doc.md`, section 9), split along S1–S7. The first milestone is the week-2 minimal pipeline (proposal 8.2): 15 English rulesets, 12 for training and 3 held out.

## Steps

| # | Step | Depends on | Parallel | Owner | Status |
|---|---|---|---|---|---|
| 0 | **Bootstrap:** `pyproject.toml` (uv, per-platform torch sources, ruff and mypy configuration, `gpu` extra), `uv.lock`, pre-commit, `tests/test_hygiene.py`, root `conftest.py`, import-linter, `core/` (constants, errors, settings, seeding), `params.yaml`, `dvc.yaml`, DVC init | — | Blocks all code | code | Done (PR #2) |
| 1 | **Docker on the GPU box (D3, D27):** pinned CUDA 12.8 and vLLM image tags with Blackwell (sm_120) support, `Dockerfile`, `compose.yaml`, smoke test of the `judge` and `work` profiles | `work` image: `uv.lock` from #0. `judge`: nothing | `judge` alongside #0 | code | Done (PR #3; torch moved to 2.15 on CUDA 13.2 in PR #6) |
| 2 | Ethics and terms check for every external corpus (proposal 4.6) | — | Any time | human | Partial. Discord Unveiled cleared (research use only, H14). Open: quoting terms for mastodon.la and the Stack Exchange policy pages; Hytale and Halo invite links unverified |
| 3 | Harvest the first 15 English rulesets, 3 held out; keep harvesting toward the full target | — | Any time | human | Partial. 5 rulesets (2 English, 3 Spanish), 72 rules (PR #13). Open: 13 more English rulesets; choose the 3 held out; criteria in `docs/rules.md` (D33) |
| 4 | **S1 rules:** atomize, LaBSE, XNLI entailment, DSU, Gradio queue (D14, D15) | #0 | With 5, 8–11 | code | Code and first run done (PRs #8, #10, #13, #17; review decisions on `chore/rules-review-and-build`). 388 pairs reviewed by hand (D34), 19 accepted, 58 canonical clusters. Open: a better matcher than the NLI model (D34), `neighbours_min_cosine` floor, statement-only NLI text, Gradio review app (D23; JSONL review for now) |
| 5 | **S2 messages:** ingest, language ID, MinHash + LaBSE dedup, sampling (D13, D19) | #0 | With 4, 8–11 | code | Code and run done (PRs #9, #11, #12, #18). Pool 50,077 messages: 25,076 en, 25,001 es (D36). Open: hand-check of the 200 translation calibration pairs for `translation_threshold` (D13, D37, in progress); no check sample yet for language `confidence` (D19); 149-message duplicate group to inspect; ingest follow-ups |
| 6 | Verdict Standard v0.1 and the 200 gate pilot items in Label Studio (D23) | Data from #4, #5; #3 | Writing the standard can start now | human | Not started |
| 7 | **S3 pairing:** pairs, grouped folds, split invariant suite as a blocking stage (D11, D28) | Schemas of #4, #5 | After 4 and 5 | code | In progress (branch `feat/s3-pairing`) |
| 8 | **S4 labeling:** call cache and $20 budget stop, vLLM client, prompt builder, Stage-2 clients, calibration gate (D6, D17, D24, D29) | Code: #0. Run: #1, #6, #7 | Code yes; run later | code | Not started. Code can start |
| 9 | **S5 models:** cross-encoder, cumulative-link loss, joint decode, flat baseline, keyword matcher (D7, D10, D18, D25) | Code: #0. Training: labels from #12 | Code yes; training later | code | Not started. Code can start |
| 10 | **S6 policy engine** with Hypothesis property tests (D8, D31, D32) | #0 | Fully independent | code | Not started. Open: community sanction ladders vs one standard ladder (D33) |
| 11 | **S7 evaluation:** metrics, cluster bootstrap, slices (D9, D22) | #0 | Yes | code | Not started |
| 12 | Judge run over the minimal-pipeline pairs | #1, #6, #7, #8 | No: GPU holds the judge alone (D27) | GPU box | Blocked on #6, #7, #8 |
| 13 | Train and evaluate the baselines and the classifier; power simulation (4.4) | #9, #11, #12 | No: after labeling (D27) | GPU box | Blocked on #9, #11, #12 |

The milestone (proposal 8.2) asks for 15 English rulesets. The corpus added Spanish rulesets and a 50/50 language balance for the message pool early (D33, D36); the English target is unchanged and is what remains open in #3.

## Parallelism

- **Now (#0 and #1 done; #4 and #5 code-complete with open items):** #8, #9, #10 and #11 can start code now as independent subpackages; each tests against doubles of the backends. #7 is in progress. The human tracks #2, #3 and the standard in #6 run alongside; writing the standard can start now.
- **GPU:** labeling (#12) and training (#13) take turns (D27). Code is parallel; GPU runs are serial.
- **Merge hotspots:** `params.yaml`, `dvc.yaml`, `CHANGELOG.md`, `docs/dependencies.md`, `pyproject.toml` and `uv.lock` are shared by every branch. Add dependencies one branch at a time, and rebase before merging.

## After the milestone

Week 3 scales to the full corpus: Spanish pool and rulesets, the human pilot with the 300-message held-out sub-pilot, retraining, and the Llama Guard QLoRA. Week 4 runs the headline metrics, ablations, fairness slices and error analysis. The descope ladder is in proposal 8.3.
