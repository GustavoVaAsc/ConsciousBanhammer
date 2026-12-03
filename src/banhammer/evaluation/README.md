# evaluation

`evaluation` is the S7 step: the metrics of the proposal, the cluster bootstrap that puts
intervals on them, and the slices they are reported over. It is a library of pure code over NumPy
arrays. The metrics, the bootstrap and the slices read no file and write none, and there is no
stage that evaluates predictions yet, because there are none to evaluate; that stage, which loads
the predictions and the pairs and writes a report, comes with the classifier (S5) and the labels
(S4). The one stage the package has is `power_simulation`, which reads no data: it asks whether
the planned study size can detect the effects the proposal plans to claim, on synthetic pairs
decided by the same bootstrap (see [the power simulation](#the-power-simulation)).

The package sits in the pipeline layer and imports only `core`, which the import-linter contract
in `pyproject.toml` enforces. The pairs of S3 carry the ruleset, language and partition; the
platform of a ruleset, the rule type and the labels come from S1 and S4, and the channel from
the message tables of S2 and S3. The caller joins them into the frame below, so `evaluation`
does not import those packages.

## Contents

- [Data flow](#data-flow)
- [The input frame](#the-input-frame)
- [Metrics](#metrics)
- [The cluster bootstrap](#the-cluster-bootstrap)
- [Slices](#slices)
- [The power simulation](#the-power-simulation)
- [Modules](#modules)
- [Configuration](#configuration)
- [Choices recorded](#choices-recorded)
- [Planned and not built](#planned-and-not-built)
- [Running the tests](#running-the-tests)
- [See also](#see-also)

## Data flow

```mermaid
flowchart TD
    frame["one polars frame per model<br/>(gold, predictions, slice columns)"] --> parser["parse_frame<br/>validates, returns EvaluationData"]
    parser --> data["EvaluationData<br/>(MetricInputs + cluster codes)"]
    data --> suite["MetricSuite<br/>every Metric on a set of pairs"]
    data --> draw["StratifiedDraw<br/>ordinary pairs and contrast pairs, each with a ClusterLayout"]
    draw --> boot["ClusterBootstrap<br/>same draws for every model"]
    suite --> boot
    boot --> result["BootstrapResult<br/>estimate, interval, paired differences"]
    data --> slices["SliceEvaluator<br/>all pairs, then each slice value"]
    boot --> slices
    slices --> report["SliceReport"]
```

## The input frame

One `polars.DataFrame` per model, with one row per evaluation pair and the columns of
`Column`. Extra columns are ignored. A model that does not produce a quantity leaves it null.

| Column | Meaning | Null allowed |
|---|---|---|
| `pair_id` | Unique id of the pair | no |
| `ruleset_id` | The first bootstrap cluster | no |
| `channel_id` | The hashed channel of the message (H14), the second cluster. `pairs.parquet` has no channel: join `channel_id` from `message_partitions.parquet` on `message_id` | no |
| `gold_verdict`, `pred_verdict` | `V0` to `V3` | no |
| `gold_severity`, `pred_severity` | 0 to 3 | yes; severity is scored where both are set |
| `gold_rule`, `pred_rule` | The cited rule item; on held-out rulesets its position in the ruleset (proposal 7.3) | yes; citation is scored where the gold rule is set |
| `probability_v0` to `probability_v3` | Verdict probabilities, finite, summing to 1, with `pred_verdict` a most probable verdict | yes, all four together |
| `contrast_pair_id` | Id shared by exactly the two pairs of one message under two rulesets (proposal 4.5) | yes |
| `language`, `platform`, `split` | `split` is `held_out` or `seen` | no |
| `rule_type` | Type of the gold rule | yes |
| `cluster_novelty` | `new_cluster` or `seen_cluster` for the gold rule of a held-out pair (proposal 4.2) | yes |
| `context_source` | `reply_link` or `none` (D16) | yes |
| `identity_group` | `identity_mention` or `neutral` (D21) | yes |
| `dialect` | `aae` or `sae` (D20) | yes |

`parse_frame` rejects a missing column, a null in a required column, a value outside a closed
set, a repeated pair id, NaN or a non-distribution in the probabilities, a predicted verdict that
is not a most probable one, and a contrast pair that is not two pairs. Errors name columns and
counts, never values (H12). `parse_frame` is a plain function in a functional module: it keeps
no state and has no collaborator, so a class would only hold one method.

Models are compared on the same pairs in the same order, against the same gold. The bootstrap
rejects models that differ in pair ids, clusters, units, gold verdict, severity or rule, groups
or slice values; only the predictions may differ.

## Metrics

`MetricSuite.compute` returns every `Metric` for a set of pairs; an undefined metric is `nan`
(and `None` in the records). The formulas are in `metrics.py`, a functional module.

| Metric | Source | Definition |
|---|---|---|
| `accuracy` | Proposal 7.3, primary | Exact match of the verdict |
| `verdict_qwk` | Proposal 7.3 equation 1, primary | Quadratic weighted kappa over V0 to V3 |
| `macro_f1` | Proposal 7.3, secondary | Mean F1 over the classes that occur in the gold or the prediction |
| `precision_v0..v3`, `recall_v0..v3` | Proposal 7.3; V3 precision is an acceptance criterion in 7.7 | Per class; `nan` for a class never predicted (precision) or never true (recall) |
| `v0_prevalence` | Proposal 7.3; also the always-V0 accuracy of 7.7 | Share of gold V0 |
| `severity_qwk` | Proposal 7.3, secondary | Quadratic weighted kappa over severities 0 to 3 |
| `citation_accuracy` | Proposal 7.3 | Top-1 rule equals the gold rule, over pairs with a gold rule |
| `contrast_pair_accuracy` | Proposal 7.3 and 7.4 | Share of contrast pairs with both verdicts right, over the contrast pairs that are whole |
| `fpr_gap_identity`, `fpr_gap_dialect` | Proposal 7.3 equation 2, 7.4; D20, D21 | FPR of the mention (or AAE) group minus FPR of the neutral (or SAE) group, where FPR is the share of gold V0 pairs with a predicted verdict other than V0 |
| `ece` | D9; proposal 6.2 | Top-label expected calibration error over `calibration_bins` equal-width bins. The confidence of a pair is the probability of its predicted verdict, which `parse_frame` checks is a most probable verdict, so it is the top-label confidence |
| `brier` | Proposal 6.2 | Mean squared distance between the four probabilities and the one-hot gold verdict |

`weighted_kappa` with `Weighting.NONE` is Cohen's kappa, which the calibration gate of S4
(proposal 6.2) uses; it is exported for that step.

## The cluster bootstrap

`ClusterBootstrap` resamples in two independent strata, built by `StratifiedDraw` from
`ClusterLayout`:

- **Ordinary pairs:** as many rulesets as there are, with replacement, then within each drawn
  ruleset as many channels as it holds, then within each drawn channel as many pairs as it holds
  (doc 7.3, proposal 7.6, and the channel for D38). With `channel_level` off the middle level is
  skipped and the draw is the two-level bootstrap of proposal 7.6.
- **Contrast pairs:** one message under two rulesets (proposal 4.5), so a contrast pair has no
  single ruleset. The contrast pairs are their own stratum, resampled by the channel of their
  message and then by contrast pair, and a draw never splits one. `ClusterLayout` refuses a unit
  whose pairs lie in two clusters of a level (`AmbiguousUnitError`), so a contrast pair whose
  members have different channels is an error, not a silent choice. Contrast-pair accuracy gets
  its own interval from this stratum.

The nesting of channels in rulesets is approximate. A message can be paired with several
rulesets (D38 only keeps one message per duplicate group within a ruleset), so one channel can
have pairs under several rulesets. Each (ruleset, channel) is a cluster of its own, so a draw
does not tie the copies of a channel together across rulesets.

- The generator is passed in (`numpy.random.Generator`, from `core.Seeder.numpy_generator`); the
  same generator state, settings and data give the same result.
- Every model is scored on the same draws, so `ModelPair(first, second)` gives the paired
  difference `first - second` with its own percentile interval.
- The estimate is the metric on the pairs as they are, not the mean of the resamples. The interval
  is the percentile interval at `confidence_level`. A metric undefined in some resamples (V3
  precision when a draw holds no V3 prediction) is summarised over the others; `n_defined` and
  `defined_share` (`n_defined / n_resamples`) say how many.
- `n_rulesets` and `few_rulesets` count the rulesets of the ordinary stratum only: contrast pairs are
  clustered by channel, so a set whose ordinary pairs lie in one ruleset is flagged however many
  contrast pairs it holds. `n_contrast_channels` reports the channels of the contrast stratum
  apart (0 without contrast pairs). A lone contrast member counts as an ordinary pair.
- A result over fewer rulesets than `min_rulesets` is computed and carries `few_rulesets=True`:
  the interval rests on too few clusters. With the held-out set of two rulesets (D38) the
  held-out slices are flagged until the corpus grows.
- Speed: a resample copies only the arrays the metrics read (`MetricInputs`). 2,000 resamples of
  4,500 pairs in 15 rulesets, three models and the whole metric set take about 4 s on one core
  (9.6 s before that change); every slice repeats that on its own pairs.

D22 asks for a unit test against `scipy.stats.bootstrap` when each ruleset has one pair; it is in
`tests/evaluation/test_bootstrap.py`.

## Slices

`SliceEvaluator.evaluate` runs the bootstrap on all pairs and then on each value of each slice
column. The size of every slice is in its record, and a slice with fewer than `min_slice_size`
pairs is `too_small` and has no result. A pair with a null in a column is in no slice of it.

| Slice column | Source |
|---|---|
| `language` | Proposal 7.4: English against Spanish |
| `platform` | Platform of the ruleset (D11 stratum) |
| `rule_type` | Proposal 7.4: rule type |
| `split` | Proposal 7.4: held-out against seen rulesets |
| `cluster_novelty` | Proposal 4.2 and 7.4: the two generalization slices |
| `context_source` | Doc 4.5: with and without the parent |
| `identity_group` | D21: identity mention against neutral minimal pairs |
| `dialect` | D20: AAE against SAE |

The gap metrics are computed on the whole set (they need both groups of a fairness slice); the
per-group slices give the other metrics for each group on its own.

**Contrast pairs in a slice.** A slice by a ruleset attribute (`split`, `platform`, `rule_type`,
`cluster_novelty`) can keep one member of a contrast pair and drop the other, because the two
members lie under different rulesets. Contrast-pair accuracy is then computed only over the
contrast pairs that are whole in the slice; a remaining lone member counts as an ordinary pair
and takes no part in it. A slice with no whole contrast pair reports the metric as undefined.

## The power simulation

Doc 4.4 records the risk that fifteen rulesets of 300 pairs behave like about 280 independent
pairs, and asks for a power simulation as mitigation 2. `power_simulation` is that simulation,
for the design D38 plans today: 1,500 pairs over 5 rulesets, 2 of them held out. It says how many
held-out rulesets, seen rulesets, pairs per ruleset and contrast pairs the study needs to detect
the effects of proposal 7.7 at `power.alpha` and `power.target_power`.

```mermaid
flowchart LR
    design["StudyDesign + EffectSizes<br/>+ ClusterCorrelation"] --> study["SyntheticStudy<br/>held-out, seen, contrast pairs"]
    outcomes["ClusteredOutcomes<br/>latent hierarchical model"] --> study
    study --> data["EvaluationData per system<br/>(same pairs, same clusters)"]
    data --> boot["ClusterBootstrap<br/>(the analysis that will run)"]
    suite["DecisionMetricSuite<br/>accuracy, contrast accuracy"] --> boot
    boot --> decide["detected_claims<br/>CI lower end above 0"]
    decide --> sim["DesignSimulator<br/>share of studies that detect"]
    sim --> analysis["PowerAnalysis<br/>base design + one sweep per factor"]
    analysis --> stage["PowerStage<br/>power_report.json, metrics.json (DVCLive)"]
```

**The model.** Each pair has a latent score per system; a system is right on the pair when the
score is above 0. The score is `probit(accuracy of the system)` plus independent normal effects of
the pair's ruleset (variance `icc_ruleset`), of its channel inside the ruleset (`icc_channel`) and
of the pair itself (the rest of 1). The effect of one ruleset or channel on two systems has
correlation `cluster_agreement`, and that of one pair `pair_agreement`: systems find the same
rulesets and the same messages hard, to that degree. So the marginal accuracy of each system is
exactly the one set in `power.effects`, outcomes cluster by ruleset and channel, and paired
comparisons are more powerful than unpaired ones because of the shared effects. Contrast pairs
have no ruleset (proposal 4.5): a contrast pair is one message under two rulesets, drawn as one
unit whose "solved" outcome is clustered by its channel only, and the flat baseline solves none
(proposal 7.3).

**The ICC is on the latent scale.** A binary outcome is correlated less than its latent score: at
an accuracy near 0.65 the observed ICC is about 0.6 times the latent one (checked by simulation).
Doc 4.4 assumes 0.05 on the observed scale, so the default `icc_ruleset` is 0.08, which gives
about 0.047.

**The claims** (each is "detected" when the lower end of the percentile interval of the claimed
difference is above 0, the "CI excludes 0" of proposal 7.7 in the claimed direction):

| Claim | Difference | Interval |
|---|---|---|
| `gain_over_flat` | Held-out accuracy of the model minus the flat baseline (7.7: at least 5pp) | Paired `ClusterBootstrap` difference |
| `gain_over_llama_guard` | Held-out accuracy of the model minus Llama Guard (7.7: CI excludes 0) | Paired `ClusterBootstrap` difference |
| `generalization_gap` | Model accuracy on seen minus on held-out rulesets (7.7: 0.70 against 0.60; 7.6 compares them) | The two slices lie in different rulesets, so their bootstrap intervals are combined as independent estimates (MOVER, Zou and Donner 2008), not drawn jointly |
| `contrast_over_flat` | Contrast-pair accuracy of the model minus the flat baseline, which scores 0 by construction (7.3) | Paired `ClusterBootstrap` difference of the contrast stratum |
| `contrast_over_llama_guard` | The same against Llama Guard | Paired `ClusterBootstrap` difference of the contrast stratum |

The interval is the one the analysis will run, with `evaluation.channel_level` and
`confidence_level = 1 - power.alpha`, but with `power.n_bootstrap` draws instead of 2,000 because
it is repeated for every simulated study. `DecisionMetricSuite` computes only the two metrics the
claims read, with the same formulas as `MetricSuite`; a test checks that the intervals are
identical, and it makes a bootstrap about 2.7 times faster (0.09 s against 0.23 s for 400 draws of 600 pairs and three systems).

**The sweeps.** `power.design` is the base design (5 rulesets of 300 pairs, 2 held out, 150
contrast pairs). Each list of `power.grid` sweeps one factor with the others at the base, and
the base value is a point of every sweep. `RequiredSize` is the smallest swept value at which a
claim reaches `power.target_power`, or `None` when none does, read only for the factors the claim
depends on. A design has its own random stream (`power.seed` and the design's values), so its
power does not depend on what else is in the grid.

**Reading the numbers.** The power is a share of `n_simulations` studies, so it has a Monte Carlo
error of up to `0.5 / sqrt(n_simulations)` (0.05 at 100). Under no effect a claim is detected
about `alpha / 2` of the time, since only the claimed direction counts. With very few clusters the
percentile bootstrap is too narrow: at 2 held-out and 3 seen rulesets the gap claim is detected
about 8% of the time with no gap, and a power estimate at that design is inflated by that much.

### Defaults not given by the proposal

The proposal and doc 4.4 give the planned effects only as the targets of 7.7 and the ICC of
0.05. Everything else below is an assumption, marked in `params.yaml`, and the result depends on
it. All of these values are provisional, to be recalibrated from the S4 pilot predictions. The most influential are `cluster_agreement` (how much the gain of the model over a baseline
varies from ruleset to ruleset) and `pairs_per_channel`.

| Parameter | Default | Where it comes from |
|---|---|---|
| `design.*` | 2 held out, 3 seen, 300 pairs per ruleset | D38 |
| `design.contrast_pairs` | 150 | Assumption: 10% of the pairs; no document gives a count |
| `design.pairs_per_channel` | 15 | Assumption; the channel count of the real pairs is not known |
| `effects.heldout_accuracy` | 0.65 | Above the 0.60 target of 7.7 |
| `effects.gain_over_flat` | 0.05 | 7.7: gain of at least 5pp |
| `effects.gain_over_llama_guard` | 0.05 | Assumption: 7.7 gives no size, only "CI excludes 0" |
| `effects.seen_accuracy` | 0.75 | Above the 0.70 target of 7.7 |
| `effects.contrast_accuracy`, `llama_guard_contrast_accuracy` | 0.40, 0.20 | Assumption; 7.3 only says a flat classifier scores 0 |
| `correlation.icc_ruleset` | 0.08 | Doc 4.4: 0.05 observed, converted to the latent scale |
| `correlation.icc_channel` | 0.05 | Assumption |
| `correlation.cluster_agreement`, `pair_agreement` | 0.9, 0.5 | Assumption |
| `alpha`, `target_power` | 0.05, 0.8 | 7.6: 95% intervals; 0.8 is conventional |

Because the answer depends on these, the effect of changing one is a `params.yaml` edit and a
rerun.

### Result of the default run

The 2-held-out design of D38 is being replaced by ruleset-level cross-validation for the held-out
claims (decision pending in D11 and D12), so these numbers describe the design as it stands, and
the simulation will be rerun for the new one.

Base design (1,500 pairs: 5 rulesets of 300, 2 held out; 150 contrast pairs), 100 simulated
studies, 200 bootstrap draws, seed 13. Each cell is the power of the claim; the Monte Carlo error
is up to 0.05, and the target is 0.8.

| Sweep | Value | Ordinary pairs | gain over flat | gain over Llama Guard | held-out vs seen | contrast vs flat | contrast vs Llama Guard |
|---|---|---|---|---|---|---|---|
| base | | 1,500 | 0.29 | 0.32 | 0.34 | 1.00 | 1.00 |
| pairs per ruleset | 100 | 500 | 0.16 | 0.12 | 0.29 | 1.00 | 0.97 |
| pairs per ruleset | 600 | 3,000 | 0.43 | 0.38 | 0.33 | 1.00 | 0.97 |
| held-out rulesets | 6 | 2,700 | 0.41 | 0.47 | 0.44 | 1.00 | 0.94 |
| held-out rulesets | 12 | 4,500 | 0.70 | 0.71 | 0.45 | 1.00 | 0.95 |
| seen rulesets | 8 | 3,000 | 0.29 | 0.29 | 0.51 | 1.00 | 0.94 |
| contrast pairs | 50 | 1,500 | 0.32 | 0.27 | 0.38 | 1.00 | 0.62 |
| contrast pairs | 300 | 1,500 | 0.34 | 0.27 | 0.37 | 1.00 | 1.00 |

The columns a sweep does not change vary only by the Monte Carlo error. What it says:

- **1,500 pairs are not enough for the held-out claims.** The 5pp gain over the flat baseline or
  over Llama Guard is detected in about 30% of studies, and the held-out against seen gap of
  10pp in about 35%. A 500-study run of the base design gives 0.29, 0.27 and 0.35.
- **Pairs per ruleset barely help; rulesets do.** Doubling the pairs of each ruleset to 600 moves
  the gain from 0.29 to 0.43, because the claim concerns new rulesets and the uncertainty is
  between rulesets (doc 4.4). At 300 pairs per ruleset a larger run outside the default grid
  (100 studies, 3 seen rulesets) gave 0.81 and 0.87 for the two gains at 16 held-out rulesets and
  0.95 and 0.96 at 24. The gap needs seen rulesets too: 24 held-out and 12 seen gave 0.80.
- **Contrast pairs are enough.** At 150 contrast pairs both contrast claims are detected in
  nearly every study (0.97 against Llama Guard in a 500-study run); 50 pairs are enough against
  the flat baseline and not against Llama Guard (0.62). These effects (40% solved against 20%)
  are assumptions.
- **The answer hinges on `cluster_agreement`.** It sets how much the gain varies from ruleset to
  ruleset. At 12 held-out rulesets the power of the gain over the flat baseline is 0.26, 0.50,
  0.79 and 0.94 for `cluster_agreement` 0.5, 0.8, 0.9 and 0.97; at 2 held-out rulesets it is
  about 0.3 for every value. With the two held-out rulesets of D38 the claim is out of reach
  whatever the agreement.
- **A power at 2 held-out and 3 seen rulesets is optimistic as well as low.** With no gain the
  gain claims are detected in 3 to 5% of studies (0.025 expected) and the gap in 8% (400 studies).


### Running a larger grid

The default run is small: 100 studies of 200 bootstrap draws, 8 designs, about 90 seconds on a
desktop core. For a final answer raise `power.n_simulations` and `power.n_bootstrap` (1,000 and
500 give a Monte Carlo error of at most 0.016 and a smoother percentile), and widen the
`power.grid` lists, for example `heldout_rulesets: [2, 4, 8, 12, 16, 24, 32]` and
`seen_rulesets: [3, 6, 12]`. The time grows with `n_simulations` x `n_bootstrap` x the pairs of
each design: the 32-ruleset design alone takes about 30 s at 100 studies.

## Modules

| Module | Role |
|---|---|
| `constants.py` | `Column`, `Metric`, the closed value sets and the codes |
| `settings.py` | `EvaluationSettings`, the `evaluation` section of `params.yaml` |
| `metrics.py` | Functional module: confusion matrix, precision, recall, F1, kappa, ECE, Brier |
| `evaluation_data.py` | `MetricInputs` (what a resample copies) and `EvaluationData` |
| `frame_parser.py` | Functional module: `parse_frame`, validation of a frame into `EvaluationData` |
| `metric_suite.py` | `MetricSuite`: every metric of a set of pairs |
| `cluster_layout.py` | `ClusterLayout`: the nested draw over any number of cluster levels |
| `stratified_draw.py` | `StratifiedDraw`: the ordinary and the contrast stratum |
| `bootstrap.py` | `ClusterBootstrap`: intervals and paired differences |
| `slices.py` | `SliceEvaluator`: the bootstrap per slice |
| `records.py` | Frozen pydantic records the bootstrap and slices return |
| `errors.py` | `EvaluationError` and its subclasses |
| `power_settings.py` | `PowerSettings`, the `power` section: design, effects, correlation, grid, and `BootstrapShape`, the view of `evaluation.channel_level` |
| `power_outcomes.py` | `ClusteredOutcomes`: the latent hierarchical model of who is right on which pair |
| `power_study.py` | `SyntheticStudy`: the held-out, seen and contrast `EvaluationData` of a design |
| `power_suite.py` | `DecisionMetricSuite`: accuracy and contrast-pair accuracy only |
| `power_decisions.py` | Functional module: when a claim counts as detected |
| `power_simulator.py` | `DesignSimulator`: the power of every claim at one design |
| `power_analysis.py` | `PowerAnalysis`: the base design and one sweep per factor |
| `power_records.py` | Records of the report: `PowerReport`, `SweepResult`, `ClaimPower` |
| `power_stage.py` | `PowerStage`: runs the analysis and writes the report and the metrics file |

## Configuration

The `evaluation` section of `params.yaml`; no defaults. Only `channel_level` is read by a stage
(`power_simulation`, through the view `BootstrapShape`), so `dvc.yaml` lists that key alone.

| Key | Meaning | Value |
|---|---|---|
| `n_resamples` | Bootstrap draws (doc 7.3: 2,000 to 10,000) | 2000 |
| `confidence_level` | Coverage of the percentile intervals (proposal 7.6) | 0.95 |
| `min_slice_size` | Smallest slice that is computed | 30 |
| `calibration_bins` | Equal-width bins of the ECE | 10 |
| `min_rulesets` | Fewest rulesets an interval should rest on; below it the result is flagged `few_rulesets` | 3 |
| `channel_level` | Whether channels are a level of the draw | true |

The `power` section is described in [the power simulation](#the-power-simulation); every key is
read by the `power_simulation` stage and listed under its `params:` in `dvc.yaml`.

## Choices recorded

These are also recorded under section 7.3 of the architecture document.

- **No Fairlearn, no torchmetrics.** D9 names `torchmetrics` for the ECE and D22 names Fairlearn
  `MetricFrame` for the per-group estimates. Neither is a dependency: the metrics are the same
  and the implementation is ours, in NumPy and Polars, tested against hand-computed values and
  scikit-learn (a dev dependency). Fairlearn would pull pandas into `src` for a group-by. D9 and
  D22 carry a dated note.
- **Calibration without temperature scaling.** D9's temperature scaling fits a parameter on
  out-of-fold predictions; it belongs with the models (S5). Here are only the ECE and Brier score
  it is judged by.
- **FPR counts any non-V0 verdict as an action** (proposal Table 1: V0 is no action), not only V2
  and V3.
- **Citation accuracy** is scored over pairs with a gold rule; the `rule_type` slice excludes V0
  pairs for the same reason.
- **Macro-F1** averages the classes that occur in the gold or the prediction, so a slice without
  V3 is not penalised for it.
- **Tunables** `min_slice_size` 30, `calibration_bins` 10, `min_rulesets` 3 and `n_resamples`
  2000 are the owner's choices where the documents name no value.
- **Joint decode and the probabilities.** D7 decodes the verdict jointly with the severity over
  the valid grid, so the decoded verdict can differ from the most probable verdict of the
  verdict head. `parse_frame` fails on such a row when it carries probabilities, so the caller
  gives them null for it (ECE and Brier then skip the row) or passes the probabilities of the
  joint distribution. This is the one place where the owner's rule that the prediction is the
  top label meets D7.

- **Power simulation: MOVER for the gap, not a permutation test.** Proposal 7.6 compares held-out
  and seen rulesets with a permutation test, but its unit and statistic are undefined and with a
  handful of rulesets it cannot reach a small p-value. The gap claim is decided from the two
  bootstrap intervals instead, which are the intervals the analysis reports.
- **Power simulation: the latent model, not a beta-binomial.** A beta-binomial has an exact
  observed-scale ICC but cannot couple several systems on the same pair. The probit model can,
  at the price of an ICC on the latent scale (see above).
- **Power simulation: metrics through DVCLive.** `PowerStage` logs the base power per claim with
  `dvclive.live.Live` (D5, H16), configured with `power.output_dir` as its directory,
  `save_dvc_exp=False`, `dvcyaml=False` and `plot=False`, so it writes only `metrics.json` (the name
  DVCLive fixes) beside `power_report.json`. `dvc.yaml` declares that file under `metrics:`, and
  `dvc exp run` saves the experiment. The dependency and its cost (it requires `dvc` at runtime)
  are in `docs/dependencies.md`.

## Planned and not built

- **Measure the channel level.** Run the bootstrap with `channel_level` on and off on the same
  real predictions and compare the interval widths of verdict accuracy and QWK on the held-out
  slice. The channel level should widen them where messages of a channel are correlated; if it
  does not on real data, the flag can go off. This is the planned check for the S7 stage.
- **Permutation test** of held-out against seen rulesets (proposal 7.6): its unit and statistic
  are undefined, and with a handful of rulesets it cannot reach a small p-value. With the S7
  stage.
- **Acceptable-set accuracy** (proposal 7.3): needs the acceptable sets of the gold labels from
  S4. With the S7 stage.
- **Duration-bucket MAE** (proposal 7.7): exploratory, not an acceptance criterion. With the S7
  stage.

## Running the tests

```
uv run pytest tests/evaluation
```

The tests build frames in memory (`tests/evaluation_frames.py`) and need no data and no GPU.

## See also

- [Architecture decisions](../../../docs/reviews/architecture/doc.md): D9, D22, 4.4, 7.3
- [core](../core/README.md): `Seeder`, `SettingsModel`
- [pairing](../pairing/README.md): the pairs and partitions the frame is built from
