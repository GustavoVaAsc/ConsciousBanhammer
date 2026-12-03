# Research: Licence and access terms of CAD, Civil Comments, DETOXIS, OffendES and HatEval for a non-commercial academic project
Answer: CAD (CC BY 4.0) and Civil Comments (CC0) are open and permissive. HatEval is CC BY-NC 4.0 behind a gated request. OffendES carries two conflicting licence tags (Apache-2.0 and CC BY-NC-SA 4.0) behind a gated request. DETOXIS has no stated licence and is "research purposes only", supplied privately. None of the five sources addresses LLM APIs, weight release or Reddit/Twitter terms. Most of the compliance risk is in those gaps.

Date of research: 2026-12-02. This is not legal advice.

## Summary table

| Dataset | Licence (as stated) | Access | Redistribute data/labels | Release trained weights | Commercial use | Stated conditions | LLM API issue |
|---|---|---|---|---|---|---|---|
| CAD | CC BY 4.0 (Zenodo record). The GitHub repo states no licence. | Open download, no form (Zenodo 10.5281/zenodo.4881008) | Yes, with attribution (CC BY) | Yes. Authors themselves publish trained models on the same record. | Not excluded | Attribution only. Reddit ToS and re-identification are not addressed in the extracts. | None stated |
| Civil Comments / Jigsaw | CC0, "as is the underlying comment text" (TFDS catalog, a mirror). Kaggle page not read. | Open (Kaggle, mirrors) | Yes (CC0) | Yes | Not excluded | None stated. No user ids in the data. | None stated |
| DETOXIS (NewsCom-TOX) | None stated | Corpus page says data is "privately sent to each participant". ODESIA lists it as "Public" and links to that page. Grantor unclear. | Not stated. Assume no. | Not stated | Not stated. "Only available for research purposes" implies excluded. | Research only. Reason given: IPR of the comment sources. | Not stated. Treat as a third-party disclosure risk. |
| OffendES | Conflict: Apache-2.0 (card text) vs cc-by-nc-sa-4.0 (card metadata) | Gated on Hugging Face (SINAI/OffendES, fmplaza/offendes). GitHub repo is public with no licence. | If NC-SA: only non-commercially and share-alike. If Apache: yes. Unresolved. | Unresolved | Excluded if NC-SA, allowed if Apache | None stated. Anonymisation not mentioned. | None stated |
| HatEval (SemEval-2019 T5) | CC BY-NC 4.0 (Univ. Turin page, HF card) | Gated on HF (valeriobasile/HatEval). Page headings mention a request form with no detail. | Non-commercial with attribution. Twitter terms not addressed. | Not stated; no clause found that blocks it (inference) | Excluded | Twitter ToS and anonymisation not addressed in the extracts | None stated |

## Findings

- **F1 [high] CAD is CC BY 4.0, openly downloadable, with no request needed.**
  Sources: [Zenodo record](https://zenodo.org/records/4881008), [GitHub repo](https://github.com/dongpng/cad_naacl2021)
  Support: direct
  Zenodo lists data.zip and experiments.zip (trained models and outputs), access "Open". The GitHub page states no licence, so cite the Zenodo licence. Use `cad_v1_1` (the corrected version); errata affected 95 entries' categories. Citation: Vidgen, Nguyen, Margetts, Rossini, Tromble, "Introducing CAD: the Contextual Abuse Dataset", NAACL-HLT 2021, pp. 2289-2303 (https://www.aclweb.org/anthology/2021.naacl-main.182), plus the Zenodo DOI. The extracts show no ethics or usage statement. Reddit's terms and any contact or re-identification rule were not checked.

- **F2 [medium] Civil Comments / Jigsaw is CC0 (data and comment text), with no user ids.**
  Sources: [TFDS civil_comments catalog](https://www.tensorflow.org/datasets/catalog/civil_comments), [HF civil_comments card via search](https://huggingface.co/datasets/civil_comments/blob/main/README.md)
  Support: direct, but from mirrors
  The catalog says it is "an exact replica" of the Kaggle data and "released under CC0, as is the underlying comment text". The original figshare archive "does not include user ids". The Kaggle page itself returned only a title, so the CC0 claim is not confirmed at Kaggle. Kaggle competition rules may carry their own terms. Suggested citation: Borkan et al. 2019, "Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification", arXiv:1903.04561. CC0 does not require attribution, but the citation is the dataset's requested one (the TFDS entry).

- **F3 [medium] HatEval is CC BY-NC 4.0. Commercial use is excluded and access is gated.**
  Sources: [Univ. Turin HatEval page](https://hatespeech.di.unito.it/hateval.html), [HF valeriobasile/HatEval](https://huggingface.co/datasets/valeriobasile/HatEval), [overview paper](https://aclanthology.org/S19-2007/)
  Support: direct for the licence; the access mechanism is only partly seen
  Citation: Basile et al. 2019, SemEval-2019 Task 5, pp. 54-63, DOI 10.18653/v1/S19-2007. The Turin page has headings for request, conditions, Twitter terms and redistribution, but the extract showed no content under them. A search snippet said access is by form; this is not confirmed. HF gating asks you to share contact information. Whether a separate Twitter/X terms obligation applies is not stated in any extract.

- **F4 [medium] OffendES has an unresolved licence conflict.**
  Sources: [HF SINAI/OffendES](https://huggingface.co/datasets/SINAI/OffendES), [GitHub fmplaza/OffendES](https://github.com/fmplaza/OffendES), [HF fmplaza/offendes](https://huggingface.co/datasets/fmplaza/offendes)
  Support: direct, with a contradiction
  The card metadata says cc-by-nc-sa-4.0 and its Licensing section says Apache-2.0. Access is gated on HF (agree to share your HF information). The GitHub repo has no licence. No anonymisation statement was found. The cards give the citation as Plaza-del-Arco et al. 2021, "OffendES: A New Corpus in Spanish for Offensive Language Research". Venue is inconsistent: the HF card text says LREC, the ACL Anthology bib (2021.ranlp-1.123) says RANLP 2021. Use the Anthology. Also cite the MeOffendEs IberLEF 2021 overview (PLN vol. 67). Safe course: obey the stricter reading (NC-SA, so non-commercial, attribution and share-alike) and ask the authors (contact email on the HF card).

- **F5 [medium] DETOXIS / NewsCom-TOX has no licence. It is research-only and supplied privately.**
  Sources: [DETOXIS corpus page](https://detoxisiberlef.wixsite.com/website/corpus), [ODESIA catalogue](https://portal.odesia.uned.es/en/dataset/newscom-tox-2021), [Overview paper (Alicante repository)](https://rua.ua.es/dspace/handle/10045/117492)
  Support: direct
  The corpus page says data "will be privately sent to each participant" and is "only available for research purposes", to avoid IPR conflicts with the comment sources. ODESIA shows access "Public" but defers to that page and states no licence. Its footer reads "Copyright UNED 2026". No agreement form was described. The corpus is 4,359 comments on 21 Spanish news articles. Citation: Taulé et al., "Overview of DETOXIS at IberLEF 2021", Procesamiento del Lenguaje Natural 67, pp. 209-221. ODESIA asks that results beating its leaderboard be emailed to odesia-comunicacion@lsi.uned.es with the article DOI.

- **F6 [low] No source addresses sending text to an external or self-hosted LLM API, or releasing model weights.**
  Sources: none of the above states anything
  Support: inference
  CC0 and CC BY allow it. For the NC and research-only sets, a third-party API is arguably a disclosure or sharing, depending on the provider's retention and training terms. Self-hosted inference is lower risk because the data stays in your control. Weights trained on CC BY-NC data are likely a derivative of the data only under a broad reading, but no source decides it. Treat weight release for HatEval, OffendES and DETOXIS as a question to ask the data owners.

- **F7 [low] Reddit and Twitter/X platform terms are not covered by any dataset's stated terms in the extracts.**
  Support: inference
  The platform terms themselves were not fetched. Do not assume the dataset licence overrides them.

## Contradictions
- OffendES licence: Apache-2.0 ([HF card, licensing section](https://huggingface.co/datasets/SINAI/OffendES)) vs cc-by-nc-sa-4.0 (same card, metadata). Unresolved.
- OffendES venue: LREC (HF card BibTeX) vs RANLP 2021 (ACL Anthology bib). Anthology is the primary source.
- DETOXIS: "privately sent to each participant" (corpus page) vs "Public" (ODESIA).

## Missing evidence
- Kaggle's own data licence and competition rules (page returned only a title).
- The HatEval request form and the conditions behind the HF gate; the OffendES and HatEval HF gate conditions.
- Reddit and Twitter/X terms as applied to CAD and HatEval; any anonymisation or no-re-identification clauses (none found for any dataset).
- Who grants DETOXIS access, and whether there is a signed agreement.
- Whether the CAD paper's ethics section sets conditions (not read).

## Sources
- Kept: [Zenodo CAD](https://zenodo.org/records/4881008): primary licence.
- Kept: [CAD GitHub](https://github.com/dongpng/cad_naacl2021): citation, versions.
- Kept: [TFDS civil_comments](https://www.tensorflow.org/datasets/catalog/civil_comments): CC0 statement (mirror, not Kaggle).
- Kept: [HatEval Turin page](https://hatespeech.di.unito.it/hateval.html), [HF HatEval](https://huggingface.co/datasets/valeriobasile/HatEval).
- Kept: [OffendES HF](https://huggingface.co/datasets/SINAI/OffendES), [OffendES GitHub](https://github.com/fmplaza/OffendES).
- Kept: [DETOXIS corpus page](https://detoxisiberlef.wixsite.com/website/corpus), [ODESIA](https://portal.odesia.uned.es/en/dataset/newscom-tox-2021).
- Rejected: Kaggle data page (no content returned). Repository "all rights reserved" notices (cover the paper only).

## Not covered
- Check against the code: which CAD version and which Civil Comments config are used; whether the project plans to ship data or labels in the repo; whether any LLM relabelling sends HatEval, OffendES or DETOXIS text to a hosted API.
- Platform terms for Reddit and Twitter/X; institutional ethics review.

## What the project must do or avoid
1. Keep HatEval, OffendES and DETOXIS raw text and labels in the private remote. Never commit or publish them, including derived label files that contain text.
2. Use the data only for non-commercial research, and state that in the paper and model card.
3. Register for the gated sets (HatEval, OffendES) under your own identity, and keep a record of access dates and conditions. Email the DETOXIS organisers (via the corpus page contact) for access and a written statement on weights, LLM use and derived labels.
4. Resolve the OffendES licence with the authors. Until then, treat it as CC BY-NC-SA 4.0: non-commercial, with attribution and share-alike for adaptations.
5. Do not send NC or research-only text (HatEval, OffendES, DETOXIS) to a third-party LLM API unless the provider's terms are checked or the data owners agree. Prefer a self-hosted model for relabelling those sets. CAD and Civil Comments are low risk for hosted APIs on licence grounds, though provider retention terms still apply.
6. Do not re-identify or contact authors of any comment. This is a conservative project rule, not a stated dataset term.
7. Cite: Vidgen et al. 2021 and the Zenodo DOI; Borkan et al. 2019; Taulé et al. 2021; Plaza-del-Arco et al. 2021 (RANLP) and the MeOffendEs overview; Basile et al. 2019.
8. Before releasing weights, release only for the CC BY and CC0 sets without further check. For the others, get written confirmation, or release only the adapter trained on the open sets. Do not bundle training examples or text in the model card.
9. Release code and your own annotations only as IDs and labels, with scripts to rebuild from the original source. Check that IDs for CC BY-NC and research-only sets are acceptable to the owners.
10. Check Reddit and Twitter/X terms yourself before any redistribution of text.

## Open questions
- [unverified] Kaggle's own licence for the Jigsaw data (CC0 only confirmed via mirrors).
- [unverified] Whether trained weights on NC or research-only data may be released; no source addresses it.
- [unverified] Whether the HatEval request form imposes extra conditions (Twitter terms, no redistribution).
- [decision] OffendES: treat as NC-SA 4.0 (conservative) or contact the authors for Apache-2.0 confirmation.
- [decision] DETOXIS: seek written permission, or drop it from any released artefact.

## Owner decisions (2026-12-02)

To be recorded as an architecture decision when S4 starts (next free D-id after D41).

1. **OffendES:** treated as CC BY-NC-SA 4.0 (the stricter of its two tags) and cited. For this school project the authors are not contacted; that happens only if the project is ever released as open source.
2. **DETOXIS:** used for private training and evaluation only. Its data, derived labels and any weights trained on it are never released unless the organisers grant written permission.
3. **Model weights:** a released checkpoint is trained only on open data (CAD, Civil Comments) and the project's own data. HatEval, OffendES and DETOXIS are used for evaluation and for private models.
4. **LLM use:** text from HatEval, OffendES and DETOXIS goes only to the self-hosted judge. CAD and Civil Comments text may also go to an external API.
