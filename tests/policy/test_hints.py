import pytest

from banhammer.policy import SanctionHintReader, UnknownSanctionHintError
from policy_builders import BAN, T1


def reader() -> SanctionHintReader:
    return SanctionHintReader({"ban": BAN, "immediate ban": BAN, "short mute": T1})


@pytest.mark.parametrize("text", ["ban", "Ban", "  BAN\n", "immediate ban", "Immediate\tBan"])
def test_a_hint_is_read_ignoring_case_and_spacing(text: str) -> None:
    assert reader().read(text) == BAN


def test_a_hint_that_states_a_timeout_reads_as_that_timeout() -> None:
    assert reader().read("Short  Mute") == T1


def test_a_hint_that_is_not_mapped_is_an_error_that_names_it() -> None:
    with pytest.raises(UnknownSanctionHintError, match="shadowban"):
        reader().read("shadowban")


def test_a_long_hint_is_clipped_in_the_error() -> None:
    with pytest.raises(UnknownSanctionHintError) as caught:
        reader().read("x" * 100_000)
    assert len(str(caught.value)) < 150
