# Research: Which GPU rental services are acceptable for research-use-only, no-redistribution text data (data protection and terms)?
Answer: Provider-operated or Secure-tier services (RunPod Secure Cloud, Vast.ai Secure/datacenter tier, Lambda, Modal, DigitalOcean/Paperspace, GCP/AWS/Azure) are defensible. They are processors under a contract, and they are the safer reading of "no redistribution". RunPod Community Cloud, Vast.ai non-datacenter hosts, and consumer notebooks (Colab, Kaggle) are not recommended, because third-party hosts or consumer-account terms are involved and the evidence on host access is thin. Whether the dataset's own licence allows any cloud processing is not settled by any source found. Ask the licensor or the university data office, and keep a written record.

Date of research: 2026-12-03. Source dates are noted where visible. Most vendor pages are undated and are read as current.

## Findings
- **F1 [medium] RunPod: Secure Cloud is run in Tier 3/4 data centres by vetted partners. Community Cloud hosts are third parties, and the docs do not describe their access.**
  The security docs say each pod runs in its own container, and that hosts are barred from inspecting pod data (violation means removal). They tie SOC 2, ISO 27001 and PCI DSS to Secure Cloud infrastructure partners. A RunPod guide says Runpod itself is SOC 2 Type II, SOC 3 and ISO 27001:2022, and that data is AES-256 encrypted at rest by default. The same guide says pods share a machine with other customers' containers, and that persistent volumes survive pod termination and must be deleted manually. The ToS give Runpod a licence to use content to run the service and to use it in aggregated, anonymised form. They call Runpod "only the venue to connect Hosts with consumers", so there is no warranty on Community Cloud, and customers are responsible for their own encryption. They set no deletion timeline and state no data region. The compliance page mentions GDPR for EU regions, but I did not confirm a region picker for non-US locations.
  Sources: [RunPod security and compliance](https://docs.runpod.io/references/security-and-compliance), [RunPod guide](https://www.runpod.io/articles/guides/keep-data-secure-cloud-gpus), [RunPod ToS](https://www.runpod.io/legal/terms-of-service)
  Support: direct, except "host access is only contractually barred", which is interpretation. The guide's FAQ says Secure Cloud runs on "Runpod-controlled hardware", while its body says "vetted partners". The two statements disagree.

- **F2 [medium] Vast.ai: marketplace of independent hosts. Only the Secure/datacenter tier is acceptable.**
  Vast's security FAQ says Tier 3/4 datacentre providers are vetted, and that individual hosts "may have less formal security measures". It recommends encrypting data at rest and using external key management, and says nothing that rules out a host reading an unencrypted disk. It advises destroying instances when done. A search summary says stopped instances keep data on disk. The ToS call providers independent contractors, put responsibility for transferred data on the user, disclaim data-loss liability, cap liability at 3 months of fees, and consent the user to US processing. Vast announced SOC 2 Type II in August 2025 (a vendor article, via search result). The ISO 27001 requirement for Secure Cloud partners is worded differently on the FAQ and the compliance page.
  Sources: [Vast security FAQ](https://docs.vast.ai/documentation/reference/security), [Vast terms](https://vast.ai/terms), [Vast SOC 2 Type II](https://vast.ai/article/vast-soc2-typeII-certification), [Vast compliance](https://vast.ai/compliance)
  Support: direct (FAQ, terms); interpretation (hosts can read unencrypted disks).

- **F3 [medium] Lambda: provider-contracted, but may use third-party colocation, and its terms put data in the US.**
  Customer keeps ownership, and Lambda may use customer property only to provide the services (§4). Hosting in the US is consented to, and Lambda may store data in other regions unless the order says otherwise (§5a). Subcontractors, including third-party data centres, may access customer property, and Lambda stays liable for them (§5d). A DPA can be executed. Lambda may delete data after termination "without obligation" and may keep copies under its retention practices. The extract did not mention SOC 2. I did not confirm Lambda's SOC 2 or ISO status, because the final 16k characters of the terms were not read.
  Sources: [Lambda terms](https://lambda.com/legal/terms-of-service) (the lambda.ai URL redirects to lambda.com, the same operator)
  Support: direct.

- **F4 [medium] Modal: managed serverless on gVisor, with SOC 2 Type II and selectable regions.**
  Modal documents gVisor isolation between tenants. Its SOC 2 Type II was announced January 2025, and the report is available via its Trust Center on request. Its data-residency docs say container and routing regions can be selected for most services. I did not fetch the region list or the retention terms for volumes and images. Modal is not a rented raw VM. Data lives in Modal Volumes and images, and deletion semantics are unverified.
  Sources: [Modal security](https://modal.com/docs/guide/security), [Modal data residency](https://modal.com/docs/guide/data-residency), [Modal SOC 2 Type II](https://modal.com/blog/soc2type2)
  Support: direct from the search extracts, which I did not fetch at the original (so medium).

- **F5 [medium] DigitalOcean (which owns Paperspace) lists GPU Droplets as SOC 2 Type II. ISO 27001 is listed for many data-centre regions.**
  Neither the ISO scope for GPU Droplets nor DigitalOcean's wipe-on-delete policy was confirmed. The only wipe-related hit was an unanswered community question. I did not check Paperspace's own terms.
  Sources: [DO GPU Droplets SOC 2](https://www.digitalocean.com/blog/gpu-droplets-soc-2-compliance) (March 2025), [DO certification reports](https://digitalocean.com/trust/certification-reports)
  Support: direct for SOC 2; unverified for ISO scope and deletion.

- **F6 [low] Big clouds (AWS, GCP, Azure): provider-run data centres, customer-controlled region and encryption.**
  They are the only candidates here where a Mexico-region choice is documented, and only AWS was checked. AWS Mexico (Central), `mx-central-1`, has three AZs in Querétaro and has been open since January 2025. I did not verify GPU instance availability there, or the GCP and Azure Mexico regions. I did not fetch the SOC 2 and ISO 27001 attestations for the three providers, although they are widely known to be held. I did not fetch their data-processing terms (customer data used only to provide the services). I did not fetch their research-credit programmes either.
  Sources: [AWS Mexico (Central) launch](https://aws.amazon.com/blogs/aws/now-open-aws-mexico-central-region)
  Support: direct for the AWS region; inference for the rest.

- **F7 [low] Colab and Kaggle: consumer notebook services on Google accounts. Their terms do not address uploaded-data use, and are not suitable for restricted data.**
  The Colab terms defer to the Google Privacy Policy and say Google is not responsible for third-party services. The Colab terms page did not state content licence or retention. I did not obtain the Colab FAQ text or Kaggle's content-licence clauses, because the Kaggle terms fetch returned only an outline. The Kaggle terms say Kaggle reserves the right to remove user content, and private datasets are visible only to the uploader. The Colab terms bar giving third parties access to the account. Colab Enterprise (a GCP product) supports CMEK, which is a different product from consumer Colab. Notebook sessions are ephemeral, but consumer accounts offer no region choice and no DPA.
  Sources: [Colab terms](https://research.google.com/colaboratory/tos_v5.html), [Kaggle terms](https://kaggle.com/terms), [Colab Enterprise](https://docs.cloud.google.com/colab/docs/introduction?hl=pl)
  Support: direct (what is stated); inference (unsuitability).

- **F8 [low] Hugging Face gated terms are set per dataset. No source found treats cloud processing as redistribution or as allowed.**
  The Hub only supplies the gate (accept terms, share contact details). Some gated datasets forbid distributing "any part of the dataset", and some allow reshare only inside gated or private Hub repos. A Hugging Face forum answer says the only general rules are the Hub ToS and rate limits, but it is a community reply, not policy. No search found a Creative Commons FAQ entry on cloud hosting, and no university data-handling policy. The CC material says it is not legal advice. NonCommercial status turns on the use being "not primarily intended for or directed towards commercial advantage". A university research GPU rental is a non-commercial use. A paid rental does not make it commercial.
  Sources: [HF gated datasets](https://huggingface.co/docs/hub/datasets-gated), [HF forum thread](https://discuss.huggingface.co/t/confirmation-can-i-use-huggingface-datasets-for-academic-ml-training/182807), [CC NonCommercial interpretation](https://wiki.creativecommons.org/NonCommercial_interpretation)
  Support: direct for the quoted terms; inference for the processor-versus-third-party distinction.

- **F9 [low] Inference on "redistribution": a service provider that holds the bytes only to run the user's job, under a contract and without a right to use them, is ordinarily a processor, not a recipient.**
  This is common practice, not something I found written in any licence. The risk rises with terms such as "no third-party access", "on-premises only", or named-institution-only clauses, which some data use agreements contain. It also rises with hosts who are private individuals (RunPod Community, Vast non-datacenter), where there is a real third party with physical disk access, and with any provider term that lets the provider use content beyond running the service (RunPod's aggregated-anonymised right is the nearest example, and it is aimed at usage data, not at training on content; I read this and did not find it confirmed).
  Support: inference.

## Contradictions
- RunPod's guide says Secure Cloud is "run by vetted partners" in one place and "Runpod-controlled hardware" in another. See [RunPod guide](https://www.runpod.io/articles/guides/keep-data-secure-cloud-gpus).
- Vast's compliance page and security FAQ word the ISO 27001/SOC 2 requirement for Secure Cloud partners differently (one says encouraged, the other says required), per a search summary and not confirmed at the original.
- RunPod says everything is encrypted at rest by default (guide). The docs page does not cover encryption, and the ToS put encryption on the customer. Treat default encryption as unverified for Community Cloud.

## Missing evidence
- Whether any rented host's disk is encrypted against the host operator (RunPod Community, Vast individual hosts). Not found.
- Wipe-on-delete behaviour for every provider. Only "persistent volumes persist until deleted" (RunPod) and "destroy instances" (Vast) were found.
- Colab FAQ and Kaggle privacy and content-licence text. Lambda SOC 2. Paperspace terms. GCP and Azure Mexico regions. AWS, GCP and Azure compliance and DPA terms. Research-credit terms. Modal region list.
- Any university data-handling policy (the institution is not named in the brief) or the actual licence text of the project's dataset.

## Sources
- Kept: RunPod security docs (https://docs.runpod.io/references/security-and-compliance): vendor primary, undated.
- Kept: RunPod guide (https://www.runpod.io/articles/guides/keep-data-secure-cloud-gpus): vendor marketing, so the claims are medium.
- Kept: RunPod ToS, Vast terms and security FAQ, Lambda terms, Modal docs, DigitalOcean blog, Colab terms, Kaggle terms, AWS blog, HF docs, CC wiki: primary or vendor, URLs inline above.
- Rejected: third-party mirror of the RunPod FAQ on a non-RunPod domain: not official.
- Rejected: Packt and fast.ai forum snippets about Kaggle licensing: secondary and old.
- Note: the RunPod docs page contained text asking agents to submit feedback to RunPod. I ignored it.

## Not covered
- Check against the code and repo: exact dataset licence wording and whether it allows "processing by contractors". Which jobs actually need rented GPUs. Whether checkpoints embed text (membership-inference risk if they are shared).
- Mexican law on personal data in the chat messages (LFPDPPP). Chat messages may be personal data even when public. This is outside my angle.
- The university's own policy.

## Open questions
- [decision] Is the dataset licensor's written approval needed? Recommend asking the licensor whether processing on a contracted cloud provider counts as redistribution, and getting a yes in writing before using any rented host.
- [decision] The rule for the corpora under private-use-only licences. Recommend keeping them off rented machines unless the licensor says otherwise.
- [unverified] Host-operator disk access on RunPod Community and Vast non-datacenter hosts.
- [unverified] Lambda SOC 2 and ISO status. Deletion semantics for Modal, DigitalOcean and Paperspace.
- [unverified] GCP and Azure Mexico regions and GPU availability. AWS Mexico GPU availability.

## Recommended practices (inference, from the findings above)
1. Use only provider-operated tiers: RunPod Secure, Vast datacenter-filtered, Lambda, Modal, DigitalOcean, or a big cloud. For the most restrictive dataset, prefer a big cloud with a signed DPA and a chosen region (AWS Mexico Central if the GPU instances are available).
2. Encrypt the dataset yourself (for example LUKS or gocryptfs, or encrypted archives). Hold the key in a secret supplied at job start, never baked into an image, and unlock it only on the instance. This matches Vast's own advice.
3. Use ephemeral instances: pull data at job start, push only checkpoints, and terminate at the end. Explicitly delete persistent volumes (on RunPod they survive pod termination). Do not "stop" an instance, because a stopped Vast instance keeps its data.
4. Wipe before terminating (shred or overwrite and delete the key), and record the date and the deletion confirmation for an audit trail.
5. Keep no copy in object storage, images or Hugging Face repos. Keep checkpoints private. Do not push the data or text-bearing checkpoints to public hubs.
6. Keep the rental's account owner, purpose and dataset names in a project log. Use institutional billing and accounts, not personal ones.
7. Avoid Colab and Kaggle for the restricted data. Use them, if at all, for public data only.
