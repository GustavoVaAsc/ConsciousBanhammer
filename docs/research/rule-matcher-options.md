# Research: best practical method to pre-sort en/es moderation-rule pairs for "same norm?" review
Answer: Use the local Qwen2.5-7B-Instruct-AWQ as a rubric-driven judge, run on both directions of each pair, and rank pairs by a continuous score. Take that score from the token log-probability of the verdict, not from free-form JSON. Set the auto-reject threshold on the 388 hand-labelled pairs at a fixed recall target. Keep the existing NLI score and a BGE reranker score as cheap extra features, and only fine-tune a cross-encoder if the judge falls short. The precision figures below are inferences, not measurements. No source benchmarks any of these options on moderation rules.

## Findings
- **F1 [medium] The failure you observed is expected from generic NLI models.** The mDeBERTa XNLI/MNLI family is trained on premise-hypothesis pairs, where "entail" means the hypothesis is true if the premise is true. The model card (MoritzLaurer mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) lists these sources: MultiNLI, Fever-NLI, ANLI, LingNLI and WANLI. Non-English pairs are machine-translated, and the card says this "reduces the quality of the data for a complex task like NLI". Two short rules on one topic often get a high entail score, because "no content meant to provoke" and "no illegal content" are both prohibitions on content. NLI has no notion of scope or act.
  Sources: [mDeBERTa-v3 xnli card](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7)
  Support: direct for the card facts; inference for the link to your failure.
- **F2 [high] Option 1, stronger multilingual NLI cross-encoders.**
  - Licence: MIT.
  - Size: 0.3B parameters. It needs about 1-2 GB of VRAM. The card says it does not support FP16, so use FP32 or BF16.
  - Spanish: yes. XNLI Spanish accuracy is 83.2%.
  - Quality evidence: this is XNLI accuracy, which does not transfer to norm equivalence. Every model in this family has the same weakness.
  - Expected precision at the top: low to medium (inference). A bigger NLI model will probably not fix topical-neighbour errors. Fine-tuning on your labels is what would help.
  Sources: [mDeBERTa-v3 xnli card](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7)
  Support: direct for licence, size and accuracy; inference for the rest.
- **F3 [medium] Option 2, BGE reranker v2-m3 and paraphrase or STS cross-encoders.**
  - Licence: Apache-2.0.
  - Size: 0.6B parameters, built on bge-m3 (XLM-R large class). About 2-3 GB of VRAM in FP16 (inference).
  - Spanish: tagged multilingual and recommended for multilingual use. The card shows only chart images for BEIR, CMTEB and MIRACL, with no numbers in the extract.
  - Quality evidence: it was trained to score query-passage relevance, not equivalence. Relevance is graded on topic, so it behaves like LaBSE with a better head and will rank topical neighbours high too. Paraphrase detection with multilingual encoders is well established on PAWS-X (mBERT 83.1 to 90.8 accuracy on non-English languages in the original paper). PAWS-X pairs are adversarial for word overlap, which is the closest benchmark to your case. It is Wikipedia text, not rules.
  - Expected precision at the top: medium as a ranker, poor at separating "same norm" from "same topic" (inference). Use it as a zero-shot feature or as a fine-tuning base.
  Sources: [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3), [PAWS-X](https://arxiv.org/abs/1908.11828v1)
  Support: direct for licence, size and the PAWS-X numbers; inference for the rest.
- **F4 [medium] Option 3, LLM judge with a rubric (the recommended base).**
  - Licence: Apache-2.0 (Qwen2.5-7B-Instruct-AWQ).
  - Size: 7.6B parameters, 4-bit AWQ. It is already served locally. About 5-6 GB of weights plus KV cache, so it fits in 16 GB.
  - Spanish: Spanish is named explicitly among 29+ supported languages. The model card claims improved JSON output.
  - Quality evidence: no benchmark for rule equivalence was found. A rubric forces the model to compare the act, the target, the scope and the exceptions, which NLI does not do. This addresses your failure case directly (inference). A 7B AWQ model is noisy on borderline pairs, and its stated confidence is badly calibrated.
  - Expected precision at the top: highest of the zero-shot options (inference). I would guess 0.6-0.8 precision among pairs it marks "same" and a high rejection rate for topical neighbours, but this is a guess to be measured on your 388 pairs.
  Sources: [Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ)
  Support: direct for licence, size and language list; inference for the quality claims.
- **F5 [medium] Prior work gives taxonomies, not matchers.** The related work is Reddit rule taxonomies and embedding clustering of rules. Fiesler et al. (cited in "Shaping Online Dialogue") and Leibmann et al. ("Reddit Rules and Rulers": 67,545 rules from 5,225 communities, 17 attributes) are examples. They label rules by category, which is coarser than "same norm". I found no published rule-pair equivalence matcher and no cross-platform rule alignment study. Legal clause equivalence was not searched. Their attribute set (act, target, rationale and similar) can seed your rubric.
  Sources: [Reddit Rules and Rulers](https://arxiv.org/pdf/2501.14163), [Shaping Online Dialogue](https://ar5iv.labs.arxiv.org/html/2308.01257)
  Support: direct from search extracts; the absence of a matcher is low confidence (inference).
- **F6 [low] Recommended pipeline.**
  1. Judge prompt: give the two rules (no language hint needed) and ask for fields scope, act, target and exceptions for each, then a verdict in {same, a_subsumes_b, b_subsumes_a, overlap, different}. Make the verdict the first token of the final answer, or use vLLM guided JSON with the verdict field before any free text.
  2. Score: take P(same) from the verdict token log-probs (vLLM `logprobs`), run both orderings (A,B and B,A), and use the min or the mean.
  3. Rank by that score. Add the reranker score and the NLI p_entail as tie-breakers, via a logistic regression fitted with cross-validation on the 388 labels.
  4. Auto-reject: choose the threshold at which recall of true matches on held-out folds is at least 95-98%. Reject everything below it.
  Support: inference. Confidence is low until you have measured it.
- **F7 [low] Fine-tuning fallback.** If the judge is not good enough, fine-tune bge-reranker-v2-m3 or mDeBERTa as a binary classifier on the 388 pairs plus swapped and translated copies. 388 pairs is small, so use 5-fold cross-validation and treat results as noisy. — inference

## Validation on the 388 labelled pairs
- Define the target. "Same norm" is a positive. Decide first whether subsumption (one rule is narrower) counts as positive. Keep the labels three-way if you have them.
- Report precision@k and PR-AUC for every scorer, including the current NLI, on identical pairs. Add bootstrap 95% confidence intervals. With 388 pairs and few positives, the intervals will be wide.
- Pick the auto-reject threshold on cross-validation folds, not on the full set. Report recall of positives at that threshold and the fraction of the queue rejected. The recall target is the safety constraint and the rejection rate is the saving.
- Slice results by language pair (en-en, es-es, en-es) and by whether the pair is a topical-neighbour false positive. Check that the known bad pair ("no illegal content" vs "no content meant to provoke") is rejected.
- Check judge stability: run both orderings, temperature 0, and measure the disagreement rate. Pairs where the two orderings disagree go to human review, not auto-reject.
- Do not tune the rubric prompt on the same pairs you report on. Split off a prompt-tuning subset (say 100) from the evaluation subset (say 288).

## Contradictions
- The PAWS-X paper extract says six languages; a 2024 paper's extract says seven. This does not affect the recommendation.
- The Qwen model card extract mentions "72B" in one spot against 7.6B parameters elsewhere. This looks like a page artefact. The licence and size I used come from the parameter count.

## Missing evidence
- No published precision figures for any option on rule or policy-text equivalence. All precision-at-top figures above are my estimates.
- No numeric reranker scores for bge-reranker-v2-m3 (the card shows images only), and no Spanish PAWS-X number I could verify for XLM-R.
- Legal clause equivalence and content-policy alignment work was not searched (depth limit).
- Other candidate judges (Qwen3, Gemma, Llama, newer rerankers) were not evaluated. Their licences differ and need checking.

## Sources
- Kept: [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3): licence, size, intended use.
- Kept: [mDeBERTa-v3 xnli card](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7): licence, size, Spanish XNLI accuracy, training data limits.
- Kept: [Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ): licence, size, languages.
- Kept: [PAWS-X](https://arxiv.org/abs/1908.11828v1): paraphrase benchmark numbers (from a search extract, not fetched in full).
- Kept: [Reddit Rules and Rulers](https://arxiv.org/pdf/2501.14163) and [Shaping Online Dialogue](https://ar5iv.labs.arxiv.org/html/2308.01257): prior work on rule taxonomies (search extracts only).
- Rejected: a community PAWS-X Spanish XLM-R checkpoint on Hugging Face (semindan): blank model card, so unverified.
- Rejected: arXiv 2609.38433 ("Bureaucratization of the Internet"): the ID looks unusual and I did not verify it.

## Not covered
- Check against the code: how `p_entail` is combined across directions, the language mix of the 388 pairs, and the class balance (the positive count decides how reliable any threshold is).
- vLLM details: whether guided decoding and `logprobs` are enabled on your server version.
- Throughput: about 1,100 pairs x 2 orderings is small for a 7B model, so cost is not a concern.

## Open questions
- [decision] Does "same norm" include subsumption (one rule narrower than the other)? The labels and the rubric verdict set depend on it.
- [unverified] Precision-at-top for each option on your data. It needs the 388-pair evaluation described above.
