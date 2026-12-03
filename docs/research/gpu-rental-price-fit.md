# Research: Which GPU rental services best fit a student project offloading long text-classifier training jobs (price, billing, workload fit)?
Answer: RunPod (Community Cloud RTX 4090 at $0.34/h or RTX 5090 at $0.69/h, billed per second, custom Docker image, volume storage) is the best fit. Vast.ai is the cheaper but less predictable alternative. Both give roughly $5-25 per job family, against $50-100+ on H100 or Lambda. Colab and Kaggle do not fit a custom Docker image. Academic credits (NAIRR, Google research credits) are probably not available to a Mexican non-PhD student. Modal's academic credits (up to $10k) are the one academic program worth applying to. Prices checked 2026-12-03 unless noted. Speed-ups and per-job costs are my estimates, because I found no published benchmark that includes the RTX 5060 Ti.

## Findings
- **F1 [high] RunPod prices ($/h, checked 2026-12-03): Secure / Community.** RTX 4090 $0.89 / $0.34. RTX 5090 $1.39 / $0.69. L40S $1.09 / $0.79. A100 PCIe 80GB $2.09 / $1.19. A100 SXM 80GB $2.19 / $1.39. H100 PCIe $2.89 / $1.99. H100 SXM $4.39 / $2.69. Billing is per second. No spot tier is listed. Storage: container disk $0.10/GB/mo. Volume disk $0.10/GB/mo running and $0.20 idle. Network volume $0.07/GB/mo, so 50 GB is about $3.50/mo. A100 40GB is not in the extract. The Community prices came from the page's structured data, not the visible table, so confirm them in the console.
  Sources: [RunPod pricing](https://www.runpod.io/pricing)
  Support: direct

- **F2 [high] Lambda (checked 2026-12-03, on-demand per GPU-hour).** A100 40GB $1.99. A100 80GB $3.19 (8x HGX only). H100 PCIe $3.79. H100 SXM 1x $4.89. B200 1x $7.99. A10 $1.29. No RTX 4090, 5090 or L40S. No spot tier. The page did not state billing granularity or storage price. Lambda is the poor value here.
  Sources: [Lambda pricing](https://lambda.com/pricing). The old host lambda.ai returns a 301 to lambda.com.
  Support: direct

- **F3 [medium] Vast.ai.** The marketplace has per-second billing and no minimum. Interruptible offers are described as "50%+ cheaper" than on-demand. The official page renders prices dynamically, so I could not read them. Third-party snapshots from November 2026 give an RTX 5090 floor of about $0.37/h with a median of about $0.63/h. They give an RTX 4090 floor of about $0.27/h and an H100 SXM floor of $1.73/h with a median of $1.93/h. Hosts vary in quality, bandwidth and uptime. Disk is billed while an instance exists. Interruptible instances can be preempted, so checkpoint every epoch or fold.
  Sources: [Vast.ai pricing](https://vast.ai/pricing), [markaicode Vast.ai Nov 2026](https://markaicode.com/pricing/vast-ai-pricing/)
  Support: direct (billing), interpretation (prices from a third-party snapshot, so low-medium)

- **F4 [high] Modal.** Per-second billing. L40S $0.000553/s (about $1.99/h). A100 40GB $0.000608/s (about $2.19/h). A100 80GB $0.000747/s (about $2.69/h). H100 $0.001192/s (about $4.29/h). There are no consumer RTX cards. The Starter plan includes $30/month of free credits. Modal says academics (graduate students, labs, researchers) can get up to $10k in credits. Modal is serverless and code-defined, and it can build from a custom image. That adds porting work for a Docker-based pipeline. It is a good fit for many short fold runs if the credits are granted.
  Sources: [Modal pricing](https://modal.com/pricing)
  Support: direct (the hourly figures are my arithmetic)

- **F5 [medium] Colab and Kaggle do not fit.** Colab Pro is about $9.99 for 100 compute units. One 2026 guide (checked 2026-03-10) lists an A100 40GB at about 5.4 units/h, or about $0.54/h. Sessions are notebook-based, you cannot run your own Docker image, and runtimes are limited. Kaggle: I found no source for its quota, so I am relying on general knowledge only (weekly-limited free P100/T4 notebooks, no Docker, no SSH). Neither meets the Docker, SSH or persistent-storage requirements.
  Sources: [search result for Colab pricing guide](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/) (that URL is dated 2024, so the 2026 figures are from a snippet I did not open)
  Support: interpretation, low

- **F6 [medium] Academic programs.** NAIRR Pilot is for US-based researchers and educators at US institutions, with a faculty support letter for graduate students. Non-US eligibility was not found. Google Cloud research credits cover faculty, PhD students and postdocs at accredited institutions in approved countries. PhD students get up to $1,000. Non-PhD graduate students are not eligible, and I did not capture the country list. I did not check AWS Educate, the NVIDIA Academic Grant Program or Latin American programs. Modal's academic credit program (F4) is the clearest lead. Google Cloud also has T4, L4, A100 and H100 VMs with per-second billing, but at higher list prices than RunPod or Vast.
  Sources: [NAIRR FAQ](https://nairrpilot.org/help/faq), [Google research credits eligibility](https://support.google.com/google-cloud-higher-ed/answer/10324705), [Modal pricing](https://modal.com/pricing)
  Support: direct (NAIRR and Google), interpretation (applicability to a Mexican student)

- **F7 [low] Speed-up over an RTX 5060 Ti (inference from specs and secondary benchmarks).** I found no benchmark that includes the 5060 Ti. Its memory bandwidth is 448 GB/s against 1008 GB/s on the 4090 and about 1792 GB/s on the 5090. Spec bf16 tensor throughput is about 165 TFLOPS on the 4090 and about 210 TFLOPS on the 5090. One benchmark (PyTorch 2.6 nightly, CUDA 12.8, FP16) found the 5090 about 72% faster than the 4090 on NLP tasks. A blog claims 35-45% for bf16. My working estimates:
  - 4090: about 2.5x the 5060 Ti.
  - 5090: about 3.5-4x.
  - A100 80GB: about 2.5-3x.
  - H100: about 5-6x.
  For 4-bit QLoRA on an 8B model, the gain is probably smaller than for bf16 encoders, because dequantization and memory traffic dominate. I would use 2-3x on the 4090 or 5090. Please run a 10-minute benchmark on a rented pod before committing.
  Sources: [nikolasent RTX 5090 benchmark](https://nikolasent.github.io/hardware/deeplearning/benchmark/2025/02/17/RTX5090-Benchmark.html), [Puget Systems RTX 5090 AI review](https://pugetsystems.com/labs/articles/nvidia-geforce-rtx-5090-amp-5080-ai-review), [dev.to RTX 5090 retrospective](https://dev.to/thurmon_demich/rtx-5090-for-ai-in-2026-6-month-honest-retrospective-4e0g)
  Support: inference

- **F8 [low] Cost per job (inference from F1, F7 and your hour estimates; no storage or idle overhead, add about 10-20%).**

| GPU / tier | Encoders (30-60 h local) | QLoRA (12 h local) |
|---|---|---|
| 4090 Community, $0.34/h | 12-24 h, about $4-8 | about 4-6 h, about $1.4-2 |
| 4090 Secure, $0.89/h | about $11-21 | about $4-5 |
| 5090 Community, $0.69/h | 8-17 h, about $6-12 | about 3-5 h, about $2-3.5 |
| 5090 Secure, $1.39/h | about $11-24 | about $4-7 |
| A100 80GB Community, $1.19/h | 11-24 h, about $13-28 | about 4-6 h, about $5-7 |
| H100 PCIe Secure, $2.89/h | 6-12 h, about $17-35 | about 2-3 h, about $6-9 |
| Lambda H100 PCIe, $3.79/h | about $23-46 | about $8-11 |

  The 4090 and 5090 have the lowest cost per finished job. H100s are faster but cost more per job. They are only worth it if wall-clock time matters. Running several 4090 or 5090 pods in parallel (one per fold) cuts the wall-clock time at the same total cost.
  Support: inference

- **F9 [low] Blackwell and CUDA 13 on provider images.** The stack is a premise from the brief. PyTorch has supported sm_120 since 2.7 with CUDA 12.8 wheels. A RAGFlow issue shows a +cu126 build failing on an RTX 5090 while a cu130 nightly worked. I found no official RunPod or Vast statement on CUDA 13 or sm_120 image support. Custom-image users report that a driver reporting CUDA 13.0 (580.x) works. Because you bring your own image, the host driver is what matters. On RunPod, filter pods by CUDA version (13.x) in the console. On Vast, filter by the host's driver and CUDA version. After starting, check `torch.cuda.get_arch_list()` for sm_120. L40S, A100 and H100 (sm_89, sm_80, sm_90) are covered by any recent PyTorch, so they carry less driver risk than the 5090.
  Sources: [PyTorch forum thread on sm_120](https://discuss.pytorch.org/t/is-there-a-pytorch-build-that-supports-nvidia-rtx-5090-compute-capability-12-0-sm-120/223536), [RAGFlow issue 10418](https://github.com/infiniflow/ragflow/issues/10418)
  Support: interpretation

- **F10 [medium] Recommendation.** Use RunPod Community Cloud (or Secure for reliability) with a 4090 for QLoRA. 24 GB is enough for 8B 4-bit at 1,200 tokens, but check headroom. Use a 4090 or 5090 for encoder sweeps. Keep data and checkpoints on a $0.07/GB/mo network volume, or pull from object storage into the container disk. Write checkpoints after each fold. Apply for Modal academic credits in parallel. Try Vast.ai interruptible if you want to go cheaper, accepting preemption risk.
  Support: inference

## Contradictions
- Vast.ai RTX 5090 and H100 prices differ across trackers ($0.32-0.40 floor and $1.49-2.14 for H100). They are marketplace snapshots from different dates, not a contradiction in the source.
- RunPod's visible table shows only Secure rates. The Community rates came from structured data, so verify them in the console.
- One Colab guide gives 600 units for Pro+, another says 500. I did not resolve this.

## Missing evidence
- Official Vast.ai live prices (the page is dynamic).
- Paperspace/DigitalOcean GPU prices, Kaggle quotas, and the Colab Pro official page were not fetched.
- AWS Educate or credits for research, the NVIDIA Academic Grant Program, Mexican or Latin American university programs, and the Google research credits country list.
- Any published benchmark of the RTX 5060 Ti for training. The speed-ups are estimates.
- Lambda billing granularity and storage price.
- Official CUDA 13 and sm_120 support statements from RunPod, Vast and Lambda.

## Sources
- Kept: RunPod pricing (https://www.runpod.io/pricing): primary, fetched 2026-12-03.
- Kept: Lambda pricing (https://lambda.com/pricing): primary. Redirected from lambda.ai, same vendor.
- Kept: Modal pricing (https://modal.com/pricing): primary.
- Kept: Vast.ai pricing (https://vast.ai/pricing): primary for billing terms only.
- Kept: markaicode Vast.ai pricing (https://markaicode.com/pricing/vast-ai-pricing/): third-party snapshot, from a search result only.
- Kept: nikolasent benchmark, Puget Systems, dev.to retrospective: secondary benchmarks.
- Kept: NAIRR FAQ (https://nairrpilot.org/help/faq), Google research credits eligibility (https://support.google.com/google-cloud-higher-ed/answer/10324705): from search snippets.
- Kept: PyTorch forum and RAGFlow issue: community evidence on sm_120.
- Rejected: GitHub kentstone84 and "rtx-stone" PyPI patch claims: unverified.

## Not covered
- Check against the code: peak VRAM for XLM-R large at 512 tokens, and for Llama Guard 3 8B 4-bit at 1,200 tokens, since both decide whether a 24 GB card is enough.
- Check the Dockerfile: whether the CUDA 13.2 image runs on hosts whose driver reports CUDA 12.x or 13.0 (the host driver must be at least the image's minimum).
- Check whether the data size (20-50 GB) and egress make Vast.ai's per-host bandwidth costs matter.
- The exact job list, to refine the hour estimates.

## Open questions
- [unverified] The speed-up factors over the RTX 5060 Ti are inferred from specs, not measured.
- [unverified] Whether Modal's academic credits are open to a Mexican university student.
- [unverified] CUDA 13.2 and sm_120 support on specific RunPod and Vast hosts.
- [decision] Whether to port to Modal (serverless, possibly free credits) or stay on SSH pods (RunPod or Vast). This is a trade-off between porting effort and cost.
