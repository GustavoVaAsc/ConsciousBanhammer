# Research: best local Stage-1 judge on one 16 GB GPU (Spanish+English moderation labeling) vs Qwen2.5-7B-Instruct-AWQ
Answer: Qwen2.5-7B is outdated, but no newer model is a clearly better pick on evidence. Pilot Qwen3.5-9B (NVFP4 or FP8, non-thinking) first and Gemma 4 12B-it (W4A16/AWQ, different family) second, with Qwen3-14B-AWQ as the safe, well-supported fallback. Nobody published a Spanish moderation or rule-violation comparison, so a 100-200 item gold-set pilot has to decide.

## Findings
- **F1 [medium] Qwen3.5 small dense models (0.8B/2B/4B/9B, Apache 2.0, March 2026) are the direct Qwen2.5-7B successors.** Qwen/Qwen3.5-9B supports 201 languages, runs thinking by default, and disables it per request with `chat_template_kwargs: {"enable_thinking": false}` or server-wide with `--default-chat-template-kwargs '{"enable_thinking": false}'`. It does not support the `/think` and `/nothink` soft switches. The model is a hybrid Gated-DeltaNet/attention architecture with a vision encoder. The vLLM recipe requires vLLM >= 0.17.0 (v0.34 qualifies), and a single-GPU example is given only for 24 GB.
  Sources: [Qwen3.5-9B card](https://huggingface.co/Qwen/Qwen3.5-9B), [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-9B.md), [NYU RITS summary (secondary, release date)](https://rits.shanghai.nyu.edu/ai/qwen-3-5-small-models-9b-parameters-that-beat-120b/)
  Support: direct (card, recipe); the March 2026 date is from a secondary source.
- **F2 [medium] Qwen3.5-9B quantized checkpoints exist for Blackwell, but all are community builds.** I found no official AWQ or NVFP4, and the recipe lists an `fp8` variant without giving its repo id. Community NVFP4 builds include ig1/Qwen3.5-9B-NVFP4 (tested on vllm/vllm-openai:v0.18.0-cu130, RTX 5090 profile), which reports about 11.7 GB (one NVFP4 card, from the search snippet). FP8 KV cache produced gibberish with this hybrid-attention model, so do not use `--kv-cache-dtype fp8`. A community NVFP4 build corrupted weights with static FP8 scales. Also set `--max-cudagraph-capture-size` low if you hit the `num_cache_lines >= batch` assertion. ig1's card gives no quality comparison against BF16.
  Sources: [ig1/Qwen3.5-9B-NVFP4](https://huggingface.co/ig1/Qwen3.5-9B-NVFP4), [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-9B.md), [search listing of NVFP4 variants](https://huggingface.co/RishabhSinha/Qwen3.5-9B-NVFP4)
  Support: direct for the card statements; interpretation that it fits 13.9 GB with 8k context (weights ~11.7 GB plus the cudagraph and KV share is tight but plausible; unverified on a 5060 Ti).
- **F3 [medium] Gemma 4 (April 2026; 12B Unified added June 2026) is the best different-family candidate.** Google's launch blog says it is released under Apache 2.0. The context windows are 128K (E2B/E4B) and 256K (12B, 26B-A4B, 31B). The 26B-A4B at Q4 is about 16 GB and too tight; the 31B does not fit. Gemma 4 12B-it checkpoints:
  - RedHatAI/gemma-4-12B-it-NVFP4 (NVFP4-GPTQ; GSM8K Platinum recovery ~99%, "preliminary", tested against vLLM nightly).
  - RedHatAI/gemma-4-12B-it-FP8-Dynamic (about 13 GB of weights, too big for a 13.9 GB budget with KV; this size is inferred from the parameter count).
  - mattbucci/gemma-4-12B-AWQ (AWQ-Marlin 4-bit, built from Google's QAT checkpoint).
  - coolthor/gemma-4-12B-it-NVFP4A16 (needs vLLM >= ~0.22 and the TRITON_ATTN backend).
  All are community or vendor quantizations; Google published none that I found.
  Sources: [Gemma 4 launch blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/?hl=th), [Gemma 4 model card search hit](https://ai.google.dev/gemma/docs/core/model_card_4), [RedHatAI NVFP4](https://huggingface.co/RedHatAI/gemma-4-12B-it-NVFP4), [mattbucci AWQ](https://huggingface.co/mattbucci/gemma-4-12B-AWQ), [coolthor NVFP4A16](https://huggingface.co/coolthor/gemma-4-12B-it-NVFP4A16)
  Support: direct (cards), interpretation (fit).
- **F4 [medium] Qwen3-14B-AWQ is the most conservative, best-supported option.** It is an official Qwen AWQ int4 (Apache 2.0, 14.8B params, 32k native context). Its card shows small bf16-to-AWQ drops (GPQA thinking 64.0 vs 62.1). `enable_thinking=False` turns thinking off and `/no_think` works per turn. The quantized weights should be about 9-10 GB (inference from parameter count; the card gives no GB figure), leaving room for 8k context at 13.9 GB. AWQ goes through the Marlin kernels, which have run on Ampere and later, so sm_120 support is likely but I did not verify it on a 5060 Ti. It is one generation older than Qwen3.5 and is the same family as the current Qwen2.5 plan.
  Sources: [Qwen/Qwen3-14B-AWQ](https://huggingface.co/Qwen/Qwen3-14B-AWQ)
  Support: direct (card), inference (VRAM, sm_120).
- **F5 [medium] Qwen2.5-7B is outdated by about 1.5 generations (Qwen3 in April 2025, Qwen3-2507 in mid-2025, Qwen3.5 in March 2026, Qwen3.6 in April 2026), but no source quantifies the gain on moderation.** Qwen3.6 so far is only 27B dense (about 16.8 GB at Q4_K_M, does not fit) and 35B-A3B (about 17 GB at Q4, does not fit with usable context). I found no small Qwen3.6. Qwen3-4B-Instruct-2507 is non-thinking only, Apache 2.0, 262k context; it is a lighter fallback, but at 4B it is probably weaker than Qwen2.5-7B on subtle rule application (inference, low).
  Sources: [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), [dev.to shootout (secondary)](https://dev.to/jovan_chan_9500711396d4e6/open-source-llm-shootout-2026-qwen36-vs-gemma-4-vs-llama-4-vs-glm-51-vs-deepseek-v4-which-fits-56nn), [Qwen3.6-27B coverage (secondary)](https://rits.shanghai.nyu.edu/ai/qwen3-6-27b-a-dense-27b-model-that-beats-a-397b-moe-on-coding)
  Support: direct for Qwen3-4B-2507; the rest rests on secondary sources.
- **F6 [medium] gpt-oss-safeguard-20b is a poor fit for Stage 1.** It is Apache 2.0, has 21B parameters with 3.6B active, and fits 16 GB in MXFP4. It must use the harmony format "or it will not work correctly", and it is a reasoning model with low/medium/high effort. Its published moderation numbers are English (ToxicChat F1 ~79-80%), and its multilingual evidence is MMMLU, a general-capability proxy that OpenAI says does not measure policy classification. MXFP4 on sm_120 has had kernel problems (a PTXAS `cvt.e2m1x2.f32` failure was reported on an RTX PRO 6000; not confirmed on v0.34). Harmony format plus JSON-schema structured outputs is an unverified combination. The family is also OpenAI, so it is not the same as Qwen but is fine against MiMo/DeepSeek.
  Sources: [gpt-oss-safeguard-20b card](https://huggingface.co/openai/gpt-oss-safeguard-20b), [OpenAI technical report](https://openai.com/index/gpt-oss-safeguard-technical-report), [NVIDIA forum on sm_120 MXFP4](https://forums.developer.nvidia.com/t/gpt-oss-120b-mxfp4-on-rtx-pro-6000-blackwell-max-q-sm120-full-debug-path-what-was-actually-broken-and-what-finally-worked/365333)
  Support: direct for the card; the multilingual caveat is from a search snippet of the report.
- **F7 [low] Ministral 3 8B Instruct 2512 (Mistral, Apache 2.0, December 2025) is a viable third-family option.** The FP8 build fits 12 GB per its card, and the vLLM recipe needs >= 0.11.0. The 14B needs about 24 GB in FP8, so it does not fit unquantized. I did not find Spanish evidence or an sm_120 test. Mistral models are generally less refusal-prone, but that is not verified here.
  Sources: [Ministral-3-8B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512), [vLLM recipe](https://recipes.vllm.ai/mistralai/Ministral-3-14B-Instruct-2512)
  Support: direct for fit and licence, otherwise inference.
- **F8 [low] Qwen3Guard, Llama, Granite were not evaluated.** Qwen3Guard is same-family with the Qwen option and fixed-taxonomy, so it does not fit "rule-conditioned" use and is excluded. I did not check Llama or Granite for 2026 releases.
  Support: inference.

## Contradictions
- Gemma 4 licence: Google's launch blog says Apache 2.0; a dev.to shootout says custom, non-OSI terms. I trust the vendor source but the HF model page's licence field should be checked before use.
- Dev.to and similar guides rank models by general benchmarks and conflict with each other on the "16 GB pick" (gpt-oss-20b vs Qwen3 14B vs Qwen3.6); I treated them as leads only.

## Missing evidence
- Any Spanish (Spain/LatAm) toxicity or rule-violation benchmark comparing these models. PluRule's weak Qwen3-VL result suggests the base capability is limited, not that a size or generation upgrade fixes it.
- Refusal rates on toxic Spanish/English input for Qwen3.5-9B, Gemma 4 12B and Ministral 3 8B. Gemma historically refuses more; Qwen is usually lenient with classification framing. Neither claim was verified here.
- Real vLLM 0.34 / sm_120 memory use at gpu_memory_utilization 0.85 and 8k context for any candidate. Guided-decoding (xgrammar) behaviour with the hybrid Gated-DeltaNet architecture was also not checked.
- Official FP8 or AWQ repo id for Qwen3.5-9B (the recipe says an fp8 variant exists but I did not open it). Please verify before pinning.

## Sources
- Kept: Qwen3.5-9B card (huggingface.co/Qwen/Qwen3.5-9B): primary, thinking control, 201 languages.
- Kept: vLLM recipe for Qwen3.5-9B: primary, min vLLM version, flags.
- Kept: ig1/Qwen3.5-9B-NVFP4 card: community, vLLM sm_120-class use and the FP8 KV-cache warning.
- Kept: Qwen3-14B-AWQ, Qwen3-4B-Instruct-2507 cards: primary.
- Kept: Gemma 4 blog and model card, RedHatAI and mattbucci checkpoints: primary/community.
- Kept: gpt-oss-safeguard-20b card and OpenAI technical report: primary.
- Kept: Ministral 3 cards and vLLM recipe: primary.
- Rejected as decision support: dev.to, dasroot, andrew.ooo, runaihome and similar 2026 "best LLM for 16 GB" roundups (SEO, mutually inconsistent, no moderation data); used only for Qwen3.6 sizes, labelled secondary.

## Not covered
- Check against the code: that the current pipeline passes `chat_template_kwargs` for thinking control; that the JSON-schema structured output is wired through vLLM's `structured_outputs`; the docker image tag actually supports Qwen3.5 and Gemma 4 architectures.
- Stage 2 / classifier family overlap: Gemma 4 and Qwen3.5 differ from MiMo/DeepSeek and XLM-R/mDeBERTa, but Llama Guard is Llama and MiMo's lineage is not checked.
- Hands-on pilot results.

## Ranked shortlist to pilot (verify each repo id exists before download)
1. **Qwen3.5-9B, non-thinking**, NVFP4: `ig1/Qwen3.5-9B-NVFP4` (alternatives: `RishabhSinha/Qwen3.5-9B-NVFP4`, `ykarout/Qwen3.5-9B-NVFP4`; or the official FP8 variant id from the vLLM recipe). Flags: no FP8 KV cache, `--default-chat-template-kwargs '{"enable_thinking": false}'`, low `--max-cudagraph-capture-size`. Note that it shares a family with the planned Qwen2.5 and with Qwen3-VL.
2. **Gemma 4 12B-it**, `mattbucci/gemma-4-12B-AWQ` or `RedHatAI/gemma-4-12B-it-NVFP4`. Different family from Qwen (good for diversity). The main risk is refusals and vLLM support for the Unified architecture (may need a newer vLLM than the card says).
3. **Qwen3-14B-AWQ**, `Qwen/Qwen3-14B-AWQ`, with `enable_thinking=False`. Official, mature, near-certain to run; a fallback and the baseline to beat.
Keep Qwen2.5-7B-Instruct-AWQ as the control. Score all on the same 100-200 hand-labelled ES/EN items, including toxic ones, measuring refusal/invalid-JSON rate as well as F1.

## Open questions
- [unverified] Whether the Qwen3.5-9B official FP8 repo id exists and fits 13.9 GB with 8k context on sm_120 (not opened).
- [unverified] Whether the Gemma 4 12B Unified architecture runs on vLLM v0.34 sm_120 with AWQ/NVFP4 and guided JSON (cards cite ~0.22 or nightly).
- [unverified] Refusal behaviour of all candidates on Spanish toxic content.
- [decision] Accept the same-family risk (Qwen3.5 with Qwen3-VL) as the default, or require a different family (Gemma 4)?
