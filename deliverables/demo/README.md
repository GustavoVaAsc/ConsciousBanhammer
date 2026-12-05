# Rule-conditioned moderation demo

One script: a ruleset and a message go in, a classification comes out (verdict V0-V3, severity,
cited rule, probabilities, and the sanction from the policy engine for a user with no history).
It reuses the project's own classes (input builder, rule-conditioned XLM-R model, temperature
calibration, joint decode on the valid verdict-severity grid, policy engine).

## Run

It must run from the project environment, from the repository (worktree) root, because it reads
`params.yaml` and `data/models/...` from the working directory:

    cd <worktree>
    uv run python deliverables/demo/demo.py --message "Tu código es tan malo como tú"

Options: `--ruleset file.yaml` (repo ruleset format; the file name must equal its `ruleset_id`;
default: the bundled `example_ruleset.yaml`), `--parent "text"`, `--checkpoint-dir DIR`.
Default model: `data/models/training/FacebookAI--xlm-roberta-base/rule_conditioned/all/`, else
`.../fold_1/`. With the released weights, pass
`--checkpoint-dir <weights>/xlm-roberta-base/rule_conditioned/all`. Offline (`HF_HUB_OFFLINE=1` is set); to run on CPU while the GPU is busy, prefix
`CUDA_VISIBLE_DEVICES=""`.

## Examples (invented messages)

    uv run python .../demo.py --message "Tu código es tan malo como tú"
    uv run python .../demo.py --message "Buy cheap watches at my shop, click here!!" 
    uv run python .../demo.py --message "I will find you and hurt you" --parent "You disagreed with me yesterday"

## Reading the output

- Per rule: the message scored against that rule alone (verdict and severity).
- Overall: the message scored against the whole ruleset, which is how the model was trained; the
  cited rule is the one with the top violation score. The two can differ on borderline messages.
