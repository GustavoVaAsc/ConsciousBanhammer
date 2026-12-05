# Rule-conditioned moderation demo

One script: a ruleset and a message go in, a classification comes out (verdict V0-V3, severity,
cited rule, probabilities, and the sanction from the policy engine for a user with no history).
It reuses the project's own classes (input builder, rule-conditioned XLM-R model, temperature
calibration, joint decode on the valid verdict-severity grid, policy engine).

## Run

It must run from the root of a checkout of the `deliverable` branch (the model code there matches
the checkpoints; `main` has older code and fails), because it reads `params.yaml` from the working
directory. It finds the model in `data/models/training/...` or in `deliverables/weights/...`:

    cd <worktree>
    uv run python deliverables/demo/demo.py --message "Tu código es tan malo como tú"

Options: `--ruleset file.yaml` (repo ruleset format; the file name must equal its `ruleset_id`;
default: the bundled `example_ruleset.yaml`), `--parent "text"`, `--checkpoint-dir DIR`.
Default model: `data/models/training/FacebookAI--xlm-roberta-base/rule_conditioned/all/`, else
`.../fold_1/`. With the released weights, pass
`--checkpoint-dir <weights>/xlm-roberta-base/rule_conditioned/all`. Offline (`HF_HUB_OFFLINE=1` is set); to run on CPU while the GPU is busy, prefix
`CUDA_VISIBLE_DEVICES=""`.

## Live mode (for the presentation)

Leave out `--message` and the model loads once; then type messages one after another:

    uv run python deliverables/demo/demo.py
    [example_ruleset] mensaje> Tu código es tan malo como tú
    [example_ruleset] mensaje> :padre You disagreed with me yesterday
    [example_ruleset | padre] mensaje> I will find you and hurt you
    [example_ruleset] mensaje> :reglas rulesets/<other>.yaml
    [<other>] mensaje> :salir

- `:padre <texto>` sets the context message for the next message only.
- `:reglas <file>` switches ruleset and resets the history.
- Every non-V0 verdict counts as a prior violation of the same user, so the sanction escalates
  over the session; `:reset` clears it.
- `:salir` or Ctrl-D quits.

## Examples (invented messages)

    uv run python .../demo.py --message "Tu código es tan malo como tú"
    uv run python .../demo.py --message "Buy cheap watches at my shop, click here!!" 
    uv run python .../demo.py --message "I will find you and hurt you" --parent "You disagreed with me yesterday"

## Reading the output

- Per rule: the message scored against that rule alone (verdict and severity).
- Overall: the message scored against the whole ruleset, which is how the model was trained; the
  cited rule is the one with the top violation score. The two can differ on borderline messages.

## Llama Guard option

`--model llama-guard` runs the same demo with the fine-tuned Llama Guard 3 8B (QLoRA, fold 2) instead of XLM-R:

    uv run python deliverables/demo/demo.py --model llama-guard [--message "..."] [--checkpoint-dir <.../llama-guard-3-8b-qlora/fold_2>]

- Needs the GPU (`uv sync --locked --extra gpu`), the base model in the local Hugging Face cache (offline) and the adapter dir with `adapter/` and `calibration.json` (default `deliverables/weights/llama-guard-3-8b-qlora/fold_2`).
- The model loads once (about 40-60 s); each message then takes about 0.3-1.3 s.
- Same "Overall" block and live mode. Per-rule scoring is skipped for Llama Guard: it reads the whole ruleset in one prompt.
