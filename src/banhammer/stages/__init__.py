"""DVC stage entry points: one module per stage of `dvc.yaml`.

Each runs as `python -m banhammer.stages.<name>`.

`stages` is the top layer: it imports the pipeline subpackages through their public exports and
wires them to `params.yaml`. Each module defines `Params`, the `params.yaml` sections the stage
reads, and `dvc.yaml` declares exactly those keys under `params:` (H7).
"""
