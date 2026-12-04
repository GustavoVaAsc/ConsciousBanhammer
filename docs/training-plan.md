# Training plan: speed without losing quality

Recorded 2026-12-03 from the planning discussion with the owner. It covers the S5 training phase (workstream 13): the encoder comparison (D26), tuning, the final classifier, the flat baseline and the Llama Guard QLoRA, all under the 5-fold ruleset cross-validation of D42.

Status of each item: **adopted** (decided, apply it), **proposed** (needs an owner decision, usually a D-amendment), or **rule** (an ordering constraint that keeps retraining unlikely).

## 1. Speed-ups that change no result (adopted)

| Item | Expected gain | Why it is safe | State |
|---|---|---|---|
| fp32 master weights with bf16 autocast | about 1.5-2x on encoder steps | Same model and data; only the arithmetic precision of the forward pass changes | Decided 2026-12-03, `benchmark.dtype` and `benchmark.autocast_dtype` |
| SDPA attention (`eager` for the two mDeBERTa models, which reject SDPA) | part of the above | Same attention, faster kernels | Per encoder in `benchmark.encoders[].attention` |
| Dynamic padding and length-grouped batches with chunked shuffling (D25) | large: most inputs are short | Padding never reaches the loss; chunked shuffling keeps batch composition varied across epochs | Built (`models.batching`) |
| Tokenize once, cache for every run | minutes per run, over about 100 runs | All folds reuse the same pairs; only the train/test roles differ (D42 long format) | To build with the training loop |
| Maximum sequence length from measured lengths | up to 2x where padding to 512 would happen | Nothing is cut if the cap covers about 99.5% of inputs; D16 truncation order is unchanged | Lengths measured (below); choose the cap with the training loop |
| Early stopping on the inner validation fold instead of a fixed epoch count | about 20-40% | Stops when the validation score stops improving; never worse in expectation | To build with the training loop |
| QLoRA: sequence packing, larger batches, no gradient checkpointing where memory allows (32 GB on a 5090) | about 1.3-1.5x | Same training signal | To build with the QLoRA run |
| Torch `compile` | about 1.1-1.3x | Same graph | Optional; try on the pilot fold, drop it if it breaks |

**Measured token lengths** (XLM-R tokenizer, the 8,400 D42 pairs and 407 rules, 2026-12-03, in `benchmark.lengths`): message median 12 tokens (90th percentile 48, 99th 324); rule item median 15 (90th 40, 99th 68); 82% of pairs have no parent. A typical input is about 30-40 tokens, far below the 250 assumed in the first time estimates, The throughput benchmark below replaces the estimates with measurements; padding to the long tail keeps the gain smaller than the median lengths suggest.

**Measured throughput on the RTX 5060 Ti (16 GB)**, 2026-12-03: `throughput_main`, synthetic inputs with the measured lengths, fp32 weights with bf16 autocast, AdamW, 30 timed steps. The configured batch (`benchmark.messages_per_step: 4`, 56 sequences) ran out of memory on every encoder, so each was measured at the largest batch that fit:

| Encoder | Batch (sequences) | Sequences/s | Peak memory | One epoch of a fold (about 90k sequences) |
|---|---|---|---|---|
| XLM-R base | 28 | 177 | 8.4 GB | about 8-9 min |
| mmBERT base | 28 | 122 | 10.4 GB | about 12 min |
| mDeBERTa-v3 base (both, eager attention) | 14 | 97-99 | 9.8 GB | about 15 min |
| XLM-R large | 14 | 56 | 13.4 GB | about 27 min |

Findings:

- On the 5060 Ti the effective batch of 56 sequences needs gradient accumulation (2 steps for XLM-R base and mmBERT, 4 for the others). It does not change the result, only adds a little time.
- Peak memory is driven by the long tail of messages (99th percentile 324 tokens, a few cut at 512), because a batch pads to its longest input. Length-grouped batches (D25) keep long messages together, so real training should peak lower than the benchmark. If memory is still short, the next steps are gradient checkpointing (about 25% slower, no quality cost) or a lower length cap covering about 99% of inputs.
- XLM-R large fits only at 14 sequences on 16 GB: train it on the 5090 (32 GB).
- The benchmark on a RunPod 5090 still has to be run, at the full 56-sequence batch, to replace the 3.5-4x estimate below.

## 2. Cuts that change a design decision (proposed)

Each keeps the study's conclusions sound; each needs the owner's choice before training starts.

| Item | Saves | Quality cost | Decision it touches |
|---|---|---|---|
| **Successive halving for the encoder filter:** all five encoders on 2 folds for 1 epoch, drop the bottom 2-3, finish the rest | about half of the filter | Small: D26 already calls the week-2 round a filter, not a verdict | D26 |
| **Tune on one outer fold** (its inner folds), reuse the settings on all five | about 80% of tuning | Small: the settings may suit that fold slightly better; held-out estimates stay honest, because tuning never sees test data | D42 item 5 |
| **Learned loss weights** (uncertainty weighting, Kendall, Gal and Cipolla 2018, arXiv:1705.07115) instead of a grid over the three λ | the λ part of the grid (6 configurations become 2) | Small to none; it is our own code with its own tests | Doc 6.1 ("λ set on the CV folds") |
| **Bayesian search** (Optuna) instead of a grid | about half of tuning | None, but a new dependency (H5 check) | None |

With the adopted speed-ups plus the first two cuts, the earlier estimate of 14-16 GPU hours on an RTX 5090 fell to about 6-8 hours (about 2 nights instead of 4 on the RTX 5060 Ti). The measured lengths should lower both further.

## 3. Where each job runs

**Decided 2026-12-03 (option A):** one rented RTX 5090 runs the encoder phases 1-4 (filter rounds, tuning, final classifier) in order; the local 5060 Ti runs the pilot fold, the flat baseline and the Llama Guard QLoRA at the same time. Estimated 5-6 hours and about $8 on the 5090 with the cuts of section 2; the owner adds credit if a retrain needs it. A single rented host keeps the private data on one machine. Alternatives weighed: the 5060 Ti also taking encoder runs (about $1 less, mixed batch setups), a farm of 3-4 RTX 4090s (about 3 hours faster, data on 3-4 hosts), one RTX 3090 (same cost, about 16 hours), all local (free, about 3 nights for the encoders). Cost per unit of work is about the same on every sensible card ($0.38-0.50 per 5060 Ti-hour of work); the L4, the A100 and the MIG slices are poor value for these small encoders.

- **Encoder work** (filter, tuning, final classifier): a rented RunPod Secure Cloud RTX 5090 is about 3.5-4x the 5060 Ti (to be confirmed by the benchmark), at $1.39 per hour, billed per second. Destroy the pod after each session; delete the network volume at the end.
- **Llama Guard QLoRA:** the local 5060 Ti, at the same time, because it gains least from the 5090.
- **Owner decision 2026-12-03:** the Discord pool may be processed on the rented Secure Cloud GPU and sent to the Stage-2 API without waiting for written permission from the dataset authors; the owner accepts the risk and will revisit it with `docs/research/discord-unveiled-precedents.md`. H14 is unchanged: message text never enters git, the DVC remote stays private, and pods are destroyed after each session. The Stage-2 API is used only under terms that exclude training on the data. DETOXIS (private-use licence) still never leaves the GPU box.
- **Rule:** the judge and training never share the GPU (D27).

## 4. Freeze order: avoid retraining (rule)

A late change upstream of training forces a relabel and a full retrain; a change downstream costs minutes. Freeze in this order before any long run:

1. **Corpus and pool.** Finish the ruleset harvest for this study, resolve the open duplicate group, run `pairs_build`, commit `dvc.lock`.
2. **Power design.** Settle `pairing.heldout_messages_per_ruleset` and `messages_per_ruleset` with the power simulation before labelling (180 of 300 since D42).
3. **Labels.** Pass the calibration gate (proposal 6.2) and freeze the labels in DVC before training.
4. **Pilot fold first.** Train XLM-R base on one fold (minutes on the 5090) to check lengths, learning curves and the real effect sizes; feed the effect sizes back into the power simulation before the full budget is spent.

| Change after training starts | Likelihood if the order is kept | What is redone |
|---|---|---|
| Labels (judge switch, failed gate, standard revision) | Low | Relabel and retrain everything |
| Corpus or pool (new ruleset, dedup change) | Low | Re-split, relabel, retrain everything |
| Power design (real effects smaller than assumed) | Medium: the assumptions are provisional | More labels, retrain everything |
| Hyperparameters or encoder choice (D30) | Low to medium | Final classifier only, about 3 hours on a 5090 |
| Canonical clusters, temperature scaling, sanction ladders | Any | No retrain: evaluation or policy only |

The realistic worst case is one full relabel plus one retrain, about $45-70 of rented GPU or 8-12 nights locally; the judge run and the human gate items cost more calendar time than the GPU does.
