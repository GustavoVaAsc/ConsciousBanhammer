import re

EXCLUDES_GPU = re.compile(r"(?<![\w])not\s+gpu\b")


def excludes_gpu_tests(marker_expression: str) -> bool:
    """Whether a `-m` expression leaves the `gpu` tests out and never selects them."""
    without_negations = EXCLUDES_GPU.sub("", marker_expression)
    return bool(EXCLUDES_GPU.search(marker_expression)) and not re.search(
        r"(?<![\w])gpu\b", without_negations
    )
