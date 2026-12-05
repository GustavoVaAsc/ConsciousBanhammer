# Moderation demo: quick tutorial

A ruleset and a message go in; a verdict (V0-V3), a severity, the cited rule and the sanction
come out. Two models: the rule-conditioned XLM-R (default, runs on CPU) and the fine-tuned
Llama Guard 3 8B (needs the GPU).

## 1. Setup (once)

1. Check out the `deliverable` branch. `main` has older model code and fails with these weights.

       git clone https://github.com/GustavoVaAsc/ConsciousBanhammer.git
       cd ConsciousBanhammer
       git checkout deliverable

2. Install the environment (Python 3.12, [uv](https://docs.astral.sh/uv/)). The GPU extra is only
   needed for Llama Guard.

       uv sync --locked                 # XLM-R only
       uv sync --locked --extra gpu     # also Llama Guard

3. Put the weights (shared separately) in `deliverables/weights/`:

       deliverables/weights/xlm-roberta-base/rule_conditioned/all/      checkpoint.safetensors, calibration.json
       deliverables/weights/llama-guard-3-8b-qlora/fold_2/              adapter/, calibration.json

4. Download the base models into the Hugging Face cache once (the demo then runs offline).
   Llama Guard is gated: accept its licence on the Hub and log in with `hf auth login` first.

       hf download FacebookAI/xlm-roberta-base --revision e73636d4f797dec63c3081bb6ed5c7b0bb3f2089
       hf download meta-llama/Llama-Guard-3-8B --revision 7327bd9f6efbbe6101dc6cc4736302b3cbb6e425

Always run the commands below from the repository root: the demo reads `params.yaml` there.

## 2. Classify one message

    uv run python deliverables/demo/demo.py --message "I will find you and hurt you"

Add context with `--parent "You disagreed with me yesterday"`. If the weights are somewhere else,
pass `--checkpoint-dir <path to .../rule_conditioned/all>`.

## 3. Live mode (for a presentation)

Leave out `--message`: the model loads once and you type messages one after another.

    uv run python deliverables/demo/demo.py
    [example_ruleset] mensaje> Tu código es tan malo como tú
    [example_ruleset] mensaje> :padre You disagreed with me yesterday
    [example_ruleset | padre] mensaje> I will find you and hurt you
    [example_ruleset] mensaje> :reglas rulesets/<other>.yaml
    [<other>] mensaje> :salir

| Command | What it does |
|---|---|
| `:padre <texto>` | Context message for the next message only |
| `:reglas <file>` | Switch to another ruleset YAML (resets the history) |
| `:reset` | Forget the user's previous violations |
| `:salir` or Ctrl-D | Quit |

Every non-V0 verdict counts as a prior violation of the same user, so the sanction escalates.

## 4. Llama Guard instead of XLM-R

    uv run python deliverables/demo/demo.py --model llama-guard

Same commands and output. It loads in about 40-60 s on the GPU, then takes about 1 s per message;
send one throwaway message first to warm it up. It reads the whole ruleset in one prompt, so the
per-rule block is skipped.

## 5. Your own rules

    uv run python deliverables/demo/demo.py --ruleset my_forum.yaml

Copy `example_ruleset.yaml` (3 invented rules) and edit it. The file name must equal its
`ruleset_id` (`my_forum.yaml` has `ruleset_id: my_forum`). Any file in `rulesets/` works too.

## Reading the output

- **Per rule** (XLM-R only): the message scored against each rule alone.
- **Overall**: the message scored against the whole ruleset, as the model was trained. It gives
  the verdict, severity, cited rule and the probability of each verdict.
- **Sanction**: what the deterministic policy engine does with that verdict, given the user's
  prior violations in this session.

## Troubleshooting

| Message | Fix |
|---|---|
| `no checkpoint found under ...` | Pass `--checkpoint-dir` with the weights folder |
| `AttributeError: ... apply_severity` | You are on `main`; check out `deliverable` |
| CUDA out of memory | Close other GPU programs, or run XLM-R on the CPU: prefix `CUDA_VISIBLE_DEVICES=""` |
| Hugging Face download error | Run step 1.4 once with network access |

Example messages here are invented. Results are those of the trained models, which are weak on
rulesets they have never seen; see the paper for details.
