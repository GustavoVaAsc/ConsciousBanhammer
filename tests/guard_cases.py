import importlib.util
from pathlib import Path


def parametrized_texts(source: Path) -> list[str]:
    """Every string of a `parametrize("text", ...)` of the test module at `source`.

    The guard's evasion fixtures and must-not-flag cases are the parameters of the tests of
    `test_mining_signals.py`, so a case added there joins the comparison of the serial and the
    parallel screening without being copied.
    """
    spec = importlib.util.spec_from_file_location("guard_cases_source", source)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    texts: list[str] = []
    for value in vars(module).values():
        for mark in getattr(value, "pytestmark", ()):
            if mark.name == "parametrize" and mark.args[0] == "text":
                texts.extend(mark.args[1])
    assert texts
    assert all(isinstance(text, str) for text in texts)
    return texts
