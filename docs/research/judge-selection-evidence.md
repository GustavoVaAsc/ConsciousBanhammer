# Research: How should a small project pick its local LLM judge for moderation labeling empirically, and what published evidence compares small open models (<= ~20B, quantized) on toxicity, hate speech and rule violation in Spanish and English?
Answer: Published evidence does not identify a best small judge for Spanish/English moderation. Head-to-head work is sparse, mostly pre-Qwen3, and shows zero-shot small models as unstable and prompt-sensitive. Pick the judge with a small, local, paired pilot (4-5 candidates, ~400 dev items disjoint from the calibration gate) and switch from Qwen2.5-7B only if a challenger beats it by a pre-set margin with a bootstrap CI.

## Findings
- **F1 [medium] No independent head-to-head of Qwen3, Gemma 3, gpt-oss(-safeguard), Mistral Small/Nemo, Llama 3.x/4 or Granite as zero-shot moderation judges in Spanish was found.** The nearest items are below. The model set that matters here is therefore a local-pilot question, not a literature lookup.
  Sources: [Ghorbanpour et al. arXiv 2505.06149](https://arxiv.org/abs/2505.06149v3), [SLATE 2026 Portuguese](https://drops.dagstuhl.de/entities/document/10.4230/OASIcs.SLATE.2026.9), [arXiv 2510.11167](https://arxiv.org/abs/2510.11167)
  Support: interpretation (absence in about 6 searches and fetches; not proof of absence)
- **F2 [medium] Multilingual prompting results: zero/few-shot LLMs generally trail fine-tuned encoders on real-world sets, and prompt design matters a lot, often per language.** It covers eight non-English languages with LLaMA, Aya, Qwen and BloomZ. Search snippets say Spanish and Llama-3.1-8B / Qwen2.5-7B are included, but the abstract did not name the languages.
  Sources: [arXiv 2505.06149v3](https://arxiv.org/abs/2505.06149v3), [PDF](https://arxiv.org/pdf/2505.06149v3)
  Support: direct (abstract); Spanish inclusion from snippet, medium
- **F3 [medium] Small zero-shot models reach only moderate human agreement.** In the 2026 SLATE Portuguese study (7 models, 3B-27B, zero-shot structured instructions, kNOwHATE expert labels), Mistral Small 3.2 24B, Gemma 3 27B and Phi-4 were competitive and "balanced precision and recall". Agreement with humans was moderate (Cohen's kappa, F1), with subtle rhetoric and emotion hard. Models above 20B do not fit 16 GB comfortably, and the language is Portuguese. I did not see the full model list or per-model numbers.
  Sources: [SLATE 2026.9](https://drops.dagstuhl.de/entities/document/10.4230/OASIcs.SLATE.2026.9)
  Support: direct (abstract extract)
- **F4 [low] Qwen3-8B zero-shot on Spanish hate speech is reported as unstable (F1 about 0-39%), few-shot about 20-51%.** This comes from a snippet of a TechScience/CMC paper that I did not open. A separate EACL 2026 Findings Spanish toxicity paper (SocialTox) reports a fine-tuned RoBERTa-bne about equal to Llama-3.1-8B, also from a snippet.
  Sources: [TechScience CMC v87n1](https://www.techscience.com/cmc/v87n1/66072/html), [EACL 2026 Findings 100](https://preview.aclanthology.org/ingest-eacl/2026.findings-eacl.100.pdf)
  Support: snippet only
- **F5 [medium] gpt-oss-safeguard-20b has some independent evidence now, and it is conservative.** An April 2026 benchmark of 14 open guard models (79,331 samples, 8 NIST categories, mostly English harm datasets) found Qwen Guard 4B with the highest recall (83.97%). Llama Guard 12B and gpt-oss-safeguard 20B missed up to 75% of unsafe content, and size did not predict performance. This measures harmful-prompt detection, not rule-based comment moderation, and the paper's language scope is not stated in the extract. It supports not assuming safeguard models are better than a general instruct model.
  Sources: [arXiv 2605.28830](https://arxiv.org/abs/2605.28830)
  Support: direct (abstract extract); applicability is inference
- **F6 [medium] Quantization: FP8 is the most dependable, AWQ generally beats GPTQ, and 4-bit hurts small models more.** In the MT-Bench judging experiment, 7B models sometimes scored higher after quantization while 13B/70B dropped. This is general quality, not moderation-label agreement. I found no study reporting kappa against humans for a quantized judge versus its full-precision version.
  Sources: [Quantized instruction-tuned LLMs, arXiv 2409.11055](https://arxiv.org/abs/2409.11055v3)
  Support: direct (via search summary, paper not opened), medium-low
- **F7 [medium] Structured output removes parse failures but not errors.** Schema-constrained decoding eliminated nearly all verdict parse failures in one judge study. Another benchmark found all models above 84% JSON validity yet none above 80.4% value accuracy. A RANLP 2025 paper argues constraints push models toward lower-confidence answers. Effects vary by model and task. None of these tested toxic content. I read these from search summaries, not the full papers.
  Sources: [arXiv 2609.33044](https://arxiv.org/pdf/2609.33044), [arXiv 2604.25359](https://arxiv.org/pdf/2604.25359), [RANLP 2025.124](https://aclanthology.org/anthology-files/pdf/ranlp/2025.ranlp-1.124.pdf), [arXiv 2603.03305](https://arxiv.org/pdf/2603.03305)
  Support: interpretation
- **F8 [low] Refusals and definition sensitivity on toxic inputs are documented anecdotally, with no open-model refusal-rate benchmark found.** A detoxification dataset paper cites false refusals on toxic text and re-annotated refused items with a more detailed prompt. A Caltech study found narrower toxicity definitions produce fewer toxic labels and broader ones more. A 2026 paper reports LLM labelers over-flag second-person address.
  Sources: [ParaDeHate arXiv 2506.01484](https://arxiv.org/pdf/2506.01484), [Caltech LCSSP blog](https://lcssp.caltech.edu/more/lcssp-blog/the-hidden-assumptions-behind-ai-labels), [arXiv 2610.23446](https://arxiv.org/pdf/2610.23446)
  Support: snippet only
- **F9 [medium, inference] Sample-size arithmetic for the pilot.** Using the standard approximation SE(kappa) ~ sqrt(po(1-po)) / ((1-pe) sqrt(n)): at n=800, po=0.8, pe=0.5 the SE is about 0.028 (95% CI about +/-0.055). At n=400 it is about +/-0.08. A paired difference between two judges has a smaller SE because their errors correlate, but a gap under about 0.05 kappa is not resolvable at 800 items. For accuracy via McNemar, n ~ 7.84 * (discordant rate) / (delta^2): a 5-point difference with 20% discordant pairs needs about 630 items. Blog rules of thumb (about 200 pairs for a +/-0.10 kappa CI at kappa 0.6) agree in order of magnitude. Rare classes are the binding constraint: count items per class, not total.
  Sources: [DEV: LLM-as-judge eval set size](https://dev.to/maya_andersson_dev/your-llm-as-judge-eval-set-is-too-small-here-is-the-math-2iac) (blog, corroboration only)
  Support: inference (my calculation)

## Recommendation
- **Do not keep Qwen2.5-7B-AWQ by default, and do not switch by reputation.** It is one generation old, was never evaluated, and the literature gives no evidence ranking the alternatives. Run the pilot. Prior project evidence (Piot: Mistral-Nemo best among 4-bit 8-12B) already justifies including Mistral-Nemo.
- **Candidates (inference on VRAM fit, check the weights):** Qwen2.5-7B-AWQ (baseline), Qwen3-8B in non-thinking mode (FP8 or AWQ), Gemma 3 12B (QAT or 4-bit), Mistral-Nemo-12B (4-bit), and optionally gpt-oss-20b (MXFP4, about 13 GB) or Granite. Skip safeguard-style models unless the project's rules are given as policy text, because F5 shows conservative recall. Skip 24B+ models, which are tight or too large for 16 GB.
- **Pilot design:**
  1. Data: a dev set of about 400 human/native-labelled items, disjoint from the 800-item gate. Stratify by language (ES/EN) and label, with at least 60-100 items in each rare class and each language. If labels are scarce, use the gate items for the pilot, but then treat the gate as spent for the selected judge. Report it as optimistic and fresh-label a held-out 150-200 for the final gate. Using the gate for selection biases the gate.
  2. Control prompt-model interaction: fix one neutral prompt with identical rules text, temperature 0, identical JSON schema (reasoning field optional, same for all), and the same few-shot examples. Then add a second prompt variant (a paraphrase, with label order and wording permuted) and run every model on both. Report the per-model mean and the prompt spread. A model that wins only under one prompt is not a robust win. Do not tune the prompt per model on the dev set, or tune each model equally with a fixed budget (for example 3 variants).
  3. Per run record: refusal or empty/invalid rate (should be near 0 and is a hard rule), the label distribution against human prevalence (to detect over- and under-flagging), and a position-bias check (swap option order on a 100-item subsample).
  4. Metrics: macro-F1 and Cohen's kappa against humans, overall and per language, plus per-class recall for the violating class. Use paired bootstrap over items (2,000 resamples) for the CI of each difference against the baseline.
  5. Decision rule (set before running): switch only if the challenger's paired-bootstrap 95% CI for the kappa (or macro-F1) difference excludes 0 and the point gain is at least 0.05, and it shows no worse refusal/invalid rate (<1%), no per-language regression larger than 0.05, and recall on the violating class not lower. If no candidate clears it, keep Qwen2.5-7B (no cost to switching is justified by an unresolved difference). If two challengers tie, take the one with the lowest invalid rate and fastest vLLM throughput. Check the quantization with one FP8 or bf16 run of the winner on a 100-item subsample, only if AWQ drops are suspected. The size of that effect is unmeasured in the literature (F6).
  6. Also decide the cascade bar: the local judge is Stage 1, so the escalation margin matters more than the local-judge's raw kappa. Measure how well its confidence or agreement flags the items that API judges later flip, using a small API spend within the $20 budget.
- Confidence in this recommendation: medium. The protocol is sound methodology. The evidence for any particular model is thin.

## Contradictions
- Prompting-vs-fine-tuned papers (F2, F4) say zero-shot is weak, while SLATE (F3) reports moderate agreement and competitive small models. They differ in language, dataset, prompt form (structured instructions vs. plain), and model generation, so they are not directly comparable.
- Blog sample-size rules (50 items enough for balanced binary) conflict with the calculation in F9. For rare classes, F9 is the safer rule.

## Missing evidence
- Per-model results of the SLATE paper and the 2510.11167 paper (only abstracts read).
- Whether the TechScience Qwen3-8B Spanish figures are a fair zero-shot comparison (snippet only, paper not opened).
- Any study of quantized judges' agreement with humans for moderation, refusal rates by open model on toxic text, and moderation-specific position/label bias for small models.
- Independent evaluation of Gemma 4, Qwen3-2507 or later, Llama 4 and Granite as moderation classifiers. None surfaced.
- Searches were not exhaustive. The shared search cap and the standard tier limited this.

## Sources
- Kept: Ghorbanpour et al. (https://arxiv.org/abs/2505.06149v3): multilingual prompting vs encoders, abstract only.
- Kept: SLATE 2026.9 (https://drops.dagstuhl.de/entities/document/10.4230/OASIcs.SLATE.2026.9): small-model zero-shot Portuguese hate speech, abstract only.
- Kept: Benchmarking Open-Source Safety Guard Models (https://arxiv.org/abs/2605.28830): independent guard evidence, abstract only.
- Kept: Quantized instruction-tuned LLMs (https://arxiv.org/abs/2409.11055v3): quantization, via search summary.
- Kept (snippet only, low): TechScience CMC v87n1, EACL 2026 Findings 100, ParaDeHate, Caltech blog, arXiv 2610.23446, 2609.33044, 2604.25359, RANLP 2025.124, 2603.03305.
- Kept (corroboration only): DEV Community sample-size post.
- Rejected: arXiv 2510.11167 abstract page: no model names or numbers in the extract.
- Rejected: OpenAI gpt-oss-safeguard technical report: vendor-only, already covered by prior research.

## Not covered
- Check against the code: that AWQ weights for each candidate exist and fit vLLM on the RTX 5060 Ti (Blackwell, kernel support), the real class counts in the 800-item gate, whether a dev set disjoint from the gate exists, and whether the JSON schema includes a free-text reasoning field.
- Rule-violation (PluRule-style) judging beyond what the prior research covers.

## Open questions
- [decision] Use the 800 gate items for selection (cheaper, biases the gate) or label a separate ~400 dev set (cleaner, costs labelling effort)?
- [unverified] Spanish figures for Qwen3-8B (TechScience) and the SLATE per-model ranking were not read at the source.
- [unverified] Effect of AWQ vs FP8 on moderation-label agreement: no direct evidence found.
