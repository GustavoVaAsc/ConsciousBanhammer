import pytest

from gpu_selection import excludes_gpu_tests


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("not gpu", True),
        ("not integration and not gpu", True),
        ("not  gpu", True),
        ("gpu or not gpu", False),
        ("not gpu_x", False),
        ("", False),
        ("not integration", False),
    ],
)
def test_cuda_is_hidden_only_for_an_expression_that_leaves_the_gpu_tests_out(
    expression: str, expected: bool
) -> None:
    assert excludes_gpu_tests(expression) is expected
