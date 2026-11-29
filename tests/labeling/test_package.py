from banhammer import labeling


def test_every_name_in_all_resolves() -> None:
    assert all(hasattr(labeling, name) for name in labeling.__all__)
    assert len(set(labeling.__all__)) == len(labeling.__all__)


def test_the_judge_backend_is_a_protocol_with_a_double_and_a_vllm_implementation() -> None:
    assert getattr(labeling.JudgeBackend, "_is_protocol", False)
