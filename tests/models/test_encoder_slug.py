import pytest

from banhammer.models.encoder_slug import encoder_slug, encoder_slugs
from banhammer.models.errors import EncoderSlugCollisionError, InvalidEncoderIdError


def test_a_hub_id_becomes_one_directory_name() -> None:
    assert encoder_slug("FacebookAI/xlm-roberta-base") == "FacebookAI--xlm-roberta-base"
    assert encoder_slug("microsoft/mdeberta-v3-base") == "microsoft--mdeberta-v3-base"
    assert encoder_slug("gpt2") == "gpt2"


@pytest.mark.parametrize(
    "model_id",
    ["", "..", "../x", "a/../b", "/abs", "a/", "a//b", ".hidden/x", "a/b/c", "a b", "a\\b", "x\n"],
)
def test_an_id_that_could_leave_or_hide_in_the_output_directory_is_refused(model_id: str) -> None:
    with pytest.raises(InvalidEncoderIdError):
        encoder_slug(model_id)


def test_a_refused_id_is_clipped_in_the_message() -> None:
    huge = "../" + "x" * 5000
    with pytest.raises(InvalidEncoderIdError) as caught:
        encoder_slug(huge)
    assert len(str(caught.value)) < 300


def test_distinct_encoders_get_distinct_slugs() -> None:
    slugs = encoder_slugs(["org/a", "org/b", "other/a"])
    assert len(set(slugs.values())) == 3
    assert slugs["org/a"] == "org--a"


def test_two_ids_with_one_slug_are_refused() -> None:
    with pytest.raises(EncoderSlugCollisionError, match="share"):
        encoder_slugs(["org/a", "org--a"])


def test_one_bad_id_in_the_list_is_refused() -> None:
    with pytest.raises(InvalidEncoderIdError):
        encoder_slugs(["org/a", "../b"])
