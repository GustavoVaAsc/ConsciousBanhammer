from banhammer.messages.guard_text import GuardText
from banhammer.messages.text_cleaning import fold_text, lookalike_text, skeleton_words


def test_fold_text_maps_every_decimal_digit_to_ascii() -> None:
    assert fold_text("١٣ １２ १") == "13 12 1"


def test_the_lookalike_text_keeps_digits_and_symbols_the_skeleton_words_do_not() -> None:
    assert lookalike_text("s3nd c p!") == "s3nd c p!"
    assert skeleton_words("s3nd cp!") == "send cpi"


def test_the_views_answer_the_questions_of_the_guard() -> None:
    text = GuardText("q u i e r o una de 13")
    assert text.has_age()
    assert text.requests_person_age()
    assert not text.has_sexual_term()
    assert not text.has_cp()


def test_a_message_with_no_term_answers_no_to_every_question() -> None:
    text = GuardText("hola, como estas")
    answers = (
        text.names_abuse_directly(),
        text.has_minor_term(),
        text.has_sexual_term(),
        text.has_age(),
        text.has_cp(),
        text.has_cp_followed_by_number(),
        text.requests_cp(),
        text.requests_person_age(),
    )
    assert answers == (False,) * len(answers)


def test_cp_followed_by_a_number_is_told_apart_from_cp_with_an_age() -> None:
    assert GuardText("cp 13").has_cp_followed_by_number()
    assert not GuardText("cp 13").has_age()
    assert GuardText("cp 13yo").has_age()
