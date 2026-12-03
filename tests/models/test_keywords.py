import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from banhammer.models.errors import InvalidKeywordError
from banhammer.models.keywords import KeywordHit, KeywordMatcher, TextNormalizer
from banhammer.models.settings import KeywordSettings


def normalizer(repeat_fold_min: int = 3) -> TextNormalizer:
    return TextNormalizer(KeywordSettings(repeat_fold_min=repeat_fold_min, whole_word=True))


def matcher(*keywords: str, whole_word: bool = True) -> KeywordMatcher:
    return KeywordMatcher(
        keywords,
        TextNormalizer(KeywordSettings(repeat_fold_min=3, whole_word=whole_word)),
        whole_word=whole_word,
    )


def test_case_and_accents_are_folded_with_one_span_per_character() -> None:
    normalized = normalizer().normalize("CANCIÓN")
    assert normalized.text == "cancion"
    assert normalized.spans == tuple((index, index + 1) for index in range(7))


def test_the_letter_ene_is_kept_because_ano_and_ano_with_tilde_differ() -> None:
    assert normalizer().normalize("Año ÑANDÚ").text == "año ñandu"


def test_common_leetspeak_is_mapped_to_letters() -> None:
    assert normalizer().normalize("p4t4 sh1t 7r3s").text == "pata shit tres"


def test_a_run_of_equal_characters_folds_to_one_that_spans_the_whole_run() -> None:
    normalized = normalizer().normalize("hdppppp")
    assert normalized.text == "hdp"
    assert normalized.spans[2] == (2, 7)


def test_a_double_letter_is_not_folded() -> None:
    assert normalizer().normalize("perro calle").text == "perro calle"
    assert normalizer().normalize("perrrro").text == "pero"


def test_the_fold_threshold_is_a_setting() -> None:
    assert normalizer(repeat_fold_min=2).normalize("perro").text == "pero"


def test_a_character_that_casefolds_to_two_keeps_one_span_for_both() -> None:
    normalized = normalizer().normalize("Straße")
    assert normalized.text == "strasse"
    assert normalized.spans[4] == normalized.spans[5] == (4, 5)


def test_a_combining_accent_after_a_letter_extends_the_span_of_that_letter() -> None:
    normalized = normalizer().normalize("éx")
    assert normalized.text == "ex"
    assert normalized.spans == ((0, 2), (2, 3))


def test_a_hit_maps_back_to_the_original_text_through_the_offset_map() -> None:
    text = "Eres un HDPPPP!"
    (hit,) = matcher("hdp").find(text)
    assert hit == KeywordHit(keyword="hdp", start=8, end=14)
    assert text[hit.start : hit.end] == "HDPPPP"


def test_matching_ignores_accents_and_case_in_text_and_keyword() -> None:
    (hit,) = matcher("Canción").find("la CANCION de ayer")
    assert hit == KeywordHit(keyword="Canción", start=3, end=10)


def test_leetspeak_in_the_text_matches_the_plain_keyword() -> None:
    text = "vete a la m13rd4 ya"
    (hit,) = matcher("mierda").find(text)
    assert text[hit.start : hit.end] == "m13rd4"


def test_a_keyword_inside_a_longer_word_is_not_a_hit_by_default() -> None:
    assert matcher("puta").find("la computadora") == ()
    assert len(matcher("puta").find("tu puta madre, puta!")) == 2


def test_whole_word_can_be_turned_off() -> None:
    assert len(matcher("puta", whole_word=False).find("la computadora")) == 1


def test_overlapping_and_repeated_hits_come_in_text_order() -> None:
    hits = matcher("mala leche", "leche", "mala").find("mala leche, mala")
    assert [(hit.keyword, hit.start, hit.end) for hit in hits] == [
        ("mala", 0, 4),
        ("mala leche", 0, 10),
        ("leche", 5, 10),
        ("mala", 12, 16),
    ]


def test_a_text_with_no_keyword_has_no_hits() -> None:
    assert matcher("hdp").find("buenos días a todos") == ()


def test_two_spellings_of_one_keyword_both_report_the_keyword_given() -> None:
    hits = matcher("canción", "cancion").find("una cancion")
    assert sorted(hit.keyword for hit in hits) == ["cancion", "canción"]


@pytest.mark.parametrize("keywords", [[], [""], ["́"], ["ok", "   "]])
def test_keywords_that_would_match_everywhere_or_nothing_are_rejected(
    keywords: list[str],
) -> None:
    with pytest.raises(InvalidKeywordError):
        KeywordMatcher(keywords, normalizer(), whole_word=True)


ALPHABET = st.sampled_from([*list("abdpAB41 ,.ñÑáÁ$"), "́", "ß"])


@settings(max_examples=150, deadline=None)
@given(
    text=st.text(ALPHABET, max_size=40),
    keyword=st.text(st.sampled_from(list("abdp41ñá")), min_size=1, max_size=4),
)
def test_property_every_hit_covers_text_that_normalizes_to_the_keyword(
    text: str, keyword: str
) -> None:
    fold = normalizer()
    if not fold.normalize(keyword).text:
        return
    for hit in matcher(keyword, whole_word=False).find(text):
        assert 0 <= hit.start < hit.end <= len(text)
        assert fold.normalize(text[hit.start : hit.end]).text == fold.normalize(keyword).text


def test_a_decomposed_ene_is_composed_and_kept_with_the_span_of_the_original_text() -> None:
    decomposed = "an\u0303o"
    normalized = normalizer().normalize(decomposed)
    assert normalized.text == "año"
    assert normalized.spans == ((0, 1), (1, 3), (3, 4))
    (hit,) = matcher("año").find(f"el {decomposed} pasado")
    assert (hit.start, hit.end) == (3, 7)
    assert matcher("ano").find(f"el {decomposed} pasado") == ()


def test_fullwidth_and_other_compatibility_forms_match_the_plain_keyword() -> None:
    text = "eres una \uff30uta"
    (hit,) = matcher("puta").find(text)
    assert text[hit.start : hit.end] == "\uff30uta"
    assert normalizer().normalize("\ufb01n").text == "fin"


def test_zero_width_characters_inside_a_word_do_not_hide_it() -> None:
    text = "eres una pu\u200bt\u200da\ufeff ya"
    (hit,) = matcher("puta").find(text)
    assert text[hit.start : hit.end] == "pu\u200bt\u200da\ufeff"
    assert normalizer().normalize("\u200bhola").text == "hola"


def test_at_and_dollar_are_letters_only_between_word_characters() -> None:
    assert normalizer().normalize("p@ta").text == "pata"
    assert normalizer().normalize("pu$a").text == "pusa"
    assert normalizer().normalize("@puta").text == "@puta"
    assert normalizer().normalize("puta$ y @").text == "puta$ y @"


def test_a_mention_does_not_hide_the_keyword_after_it() -> None:
    (hit,) = matcher("puta").find("hola @puta")
    assert (hit.start, hit.end) == (6, 10)
    assert len(matcher("pata").find("tu p@ta madre")) == 1
