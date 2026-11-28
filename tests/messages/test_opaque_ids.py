import re

from banhammer.messages.constants import IdKind
from banhammer.messages.opaque_ids import opaque_id

RAW = "849049727223070760"


def test_the_same_kind_and_value_always_give_the_same_id() -> None:
    assert opaque_id(IdKind.CHANNEL, RAW) == opaque_id(IdKind.CHANNEL, RAW)


def test_the_id_is_fixed_length_hex_and_does_not_contain_the_raw_value() -> None:
    digest = opaque_id(IdKind.CHANNEL, RAW)
    assert re.fullmatch(r"[0-9a-f]{16}", digest)
    assert RAW not in digest


def test_other_values_and_other_kinds_give_other_ids() -> None:
    assert opaque_id(IdKind.CHANNEL, RAW) != opaque_id(IdKind.CHANNEL, RAW[:-1] + "1")
    assert opaque_id(IdKind.CHANNEL, RAW) != opaque_id(IdKind.SERVER, RAW)


def test_the_digest_is_pinned_so_a_change_of_function_is_noticed() -> None:
    assert opaque_id(IdKind.SERVER, "1") == "ede99c8aea26b1db"
