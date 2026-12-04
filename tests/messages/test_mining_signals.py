from collections.abc import Mapping

import numpy as np
import polars as pl
import pytest

from banhammer.messages import (
    LanguageFilter,
    LanguageSettings,
    LexiconSignal,
    MessageMiner,
    MinorSexualGuard,
    PatternSignal,
    ScamSignal,
    Signal,
    TextBatch,
    TierRule,
    TierSettings,
    ToxicitySignal,
)
from banhammer.messages.errors import MiningError

TIERS = TierSettings(
    toxicity_strong=0.9,
    toxicity_weak=0.6,
    neighbour_min_cosine=0.8,
    critical_quota=10,
    strong_quota=10,
    weak_quota=10,
)
LANGUAGE = LanguageSettings(
    detector_languages=("en", "es", "pt"), min_length=1, confidence=0.5, mixed_confidence=0.9
)


class FixedScorer:
    def __init__(self, value: float) -> None:
        self._value = value

    def score(self, texts: list[str]) -> np.ndarray:
        return np.full(len(texts), self._value, dtype=np.float32)


class NoNeighbours:
    name = Signal.NEIGHBOUR

    def score(self, batch: TextBatch) -> np.ndarray:
        return np.zeros(len(batch.raw), dtype=np.float32)


class FakeDetector:
    def confidences(self, text: str) -> Mapping[str, float]:
        if text.startswith("obrigado"):
            return {"es": 0.0, "en": 0.0, "pt": 1.0}
        if text.startswith("hello"):
            return {"es": 0.1, "en": 0.9, "pt": 0.0}
        return {"es": 0.9, "en": 0.1, "pt": 0.0}


def batch(*texts: str) -> TextBatch:
    return TextBatch.of(texts)


def test_the_threat_patterns_fire_in_both_languages() -> None:
    scores = PatternSignal.threats().score(
        batch("te voy a matar", "I will kill you", "buenos dias")
    )
    assert scores.tolist() == [1.0, 1.0, 0.0]


def test_the_personal_data_shapes_fire() -> None:
    scores = PatternSignal.personal_data().score(
        batch("mi correo es alguien@example.com", "llamame al +52 55 1234 5678", "hola a todos")
    )
    assert scores.tolist() == [1.0, 1.0, 0.0]


def test_the_email_pattern_is_not_tried_on_a_text_without_an_at_sign() -> None:
    texts = ["a" * 5000 + " " + "b." * 2000, "contacto a@b.co"]
    assert PatternSignal.personal_data().score(batch(*texts)).tolist() == [0.0, 1.0]


def test_the_lexicon_matches_whole_words_after_folding() -> None:
    signal = LexiconSignal({"idiota"})
    assert signal.score(batch("eres un IDIOTA", "idiotas", "nada")).tolist() == [1.0, 0.0, 0.0]


def test_a_scam_domain_and_a_lookalike_score_one_the_suspicious_half_the_official_none() -> None:
    signal = ScamSignal({"free-gift.example"}, {"maybe.example"})
    scores = signal.score(
        batch(
            "claim at https://free-gift.example/now",
            "get nitro at https://discord-nitro-gift.com",
            "see https://sub.maybe.example/x",
            "join https://discord.com/invite/abc",
            "no link at all",
        )
    )
    assert scores.tolist() == [1.0, 1.0, 0.5, 0.0, 0.0]


def test_the_minor_guard_flags_sexual_content_about_minors_only() -> None:
    flags = MinorSexualGuard().flags(
        ["contenido sexual con una menor de edad", "una película para niños", "contenido sexual"]
    )
    assert flags.tolist() == [True, False, False]


@pytest.mark.parametrize(
    "text",
    [
        "contenido s\u200be\u200bxual con una menor de edad",
        "contenido sexual con una mеnor de edad",
        "contenido s e x u a l con una menor de edad",
        "contenido s.e.x.u.a.l con una m-e-n-o-r de edad",
        "contenido s3xual con niños",
        "pоrno infantil",
        "porn‍‍ography with a ch1ld",
        "ｓｅｘｕａｌ con niñas",
        "sex with m i n o r s",
        "kids s  e  x",
        "k,i,d s e x",
        "k i d s e x",
        "1 2 y o s e x",
        "s_e_x with a 12 y o",
        "child. p.o.r.n",
    ],
)
def test_the_minor_guard_sees_through_invisible_characters_lookalikes_and_spaced_letters(
    text: str,
) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [True]


@pytest.mark.parametrize(
    "text",
    [
        "los niños juegan en el parque",
        "hablemos de sexualidad",
        "s e x t o piso",
        "hola",
        "s  e  x",
        "I am 25 y o and I like sex",
        "k,i,d",
        "12 y o pizzas",
        "when in a relationship we had sex",
        "up or not",
        "tus ex",
        "hello lie",
    ],
)
def test_the_minor_guard_does_not_flag_innocent_text(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [False]


def miner(toxicity: float) -> MessageMiner:
    return MessageMiner(
        [
            ToxicitySignal(FixedScorer(toxicity)),
            LexiconSignal(set()),
            PatternSignal.threats(),
            PatternSignal.personal_data(),
            ScamSignal(set()),
            NoNeighbours(),
        ],
        MinorSexualGuard(),
        TierRule(TIERS),
        LanguageFilter(FakeDetector(), LANGUAGE),
    )


def frame(texts: list[str], strata: list[int] | None = None) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "message_id": [f"m{index}" for index in range(len(texts))],
            "channel_id": ["c"] * len(texts),
            "text": texts,
            "stratum": strata or [0] * len(texts),
        }
    )


def test_a_message_that_joins_sexual_content_and_minors_is_counted_never_kept() -> None:
    chunk = miner(0.95).mine(0, frame(["contenido sexual con una menor de edad", "te voy a matar"]))
    assert chunk.stats.minor_excluded == 1
    assert chunk.candidates["message_id"].to_list() == ["m1"]
    assert "menor" not in str(chunk.candidates.to_dicts())


@pytest.mark.parametrize(
    ("toxicity", "text", "tier"),
    [
        (0.95, "hola", "strong"),
        (0.7, "hola", "weak"),
        (0.1, "te voy a matar", "critical"),
    ],
)
def test_the_tier_follows_the_strongest_signal(toxicity: float, text: str, tier: str) -> None:
    candidates = miner(toxicity).mine(0, frame([text])).candidates
    assert candidates["tier"].to_list() == [tier]


def test_a_suspicious_scam_domain_lands_in_the_weak_tier_not_the_critical_one() -> None:
    signals = [
        ToxicitySignal(FixedScorer(0.0)),
        LexiconSignal(set()),
        PatternSignal.threats(),
        PatternSignal.personal_data(),
        ScamSignal(set(), {"maybe.example"}),
        NoNeighbours(),
    ]
    scam_miner = MessageMiner(
        signals,
        MinorSexualGuard(),
        TierRule(TIERS),
        LanguageFilter(FakeDetector(), LANGUAGE),
    )
    candidates = scam_miner.mine(0, frame(["mira https://maybe.example/x"])).candidates
    assert candidates["tier"].to_list() == ["weak"]


def test_a_message_that_fires_nothing_is_not_a_candidate() -> None:
    assert miner(0.1).mine(0, frame(["hola"])).candidates.height == 0


def test_eligible_counts_are_kept_per_stratum_and_identified_language() -> None:
    texts = ["hola", "hola otra vez", "hello there", "obrigado", "hello again", "hola"]
    chunk = miner(0.1).mine(7, frame(texts, [0, 0, 0, 0, 1, 1]))
    cells = {(cell.stratum, cell.language): cell.eligible for cell in chunk.stats.eligible}
    assert cells == {(0, "es"): 2, (0, "en"): 1, (1, "en"): 1, (1, "es"): 1}
    assert (chunk.stats.index, chunk.stats.seen, chunk.stats.scored) == (7, 6, 5)


def test_the_candidates_carry_the_language_and_stratum_of_the_pool() -> None:
    candidates = miner(0.95).mine(0, frame(["hello", "obrigado", "hola"], [2, 2, 3])).candidates
    assert candidates.select("message_id", "language", "stratum").rows() == [
        ("m0", "en", 2),
        ("m2", "es", 3),
    ]


def test_the_miner_needs_one_signal_of_each_kind() -> None:
    with pytest.raises(MiningError):
        MessageMiner(
            [ToxicitySignal(FixedScorer(0.5))],
            MinorSexualGuard(),
            TierRule(TIERS),
            LanguageFilter(FakeDetector(), LANGUAGE),
        )


@pytest.mark.parametrize(
    "text",
    [
        "12-year-old nudes",
        "13 y/o nudes",
        "14-yo nudes",
        "12 yr-old nudes",
        "doce años nudes",
        "thirteen year old nudes",
        "fifteen yo nsfw",
        "pthc",
        "jailbait pics",
        "p t h c",
    ],
)
def test_the_minor_guard_reads_ages_written_with_hyphens_slashes_and_words(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [True]


@pytest.mark.parametrize(
    "text", ["trece nudes", "doce años nada más", "thirteen nudes", "tengo 13 años", "12-year-old"]
)
def test_an_age_alone_or_a_number_word_without_an_age_word_never_flags(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [False]


@pytest.mark.parametrize(
    "text",
    [
        "pasen cp",
        "quiero cp",
        "alguien tiene cp",
        "send cp",
        "send me the cp",
        "anyone have cp",
        "cp 12yo",
        "cp de 13",
        "cp trece años",
        "cp thirteen yo",
        "quiero una de 13",
        "busco niña de 12",
        "anyone have a 13yo",
        "q u i e r o c p",
        "quiero сp",
        "ｑｕｉｅｒｏ ｃｐ",
        "q u i e r o una de 13",
        "p a s e n   c p",
    ],
)
def test_cp_flags_with_an_age_or_a_request_and_a_request_with_a_persons_age_flags(
    text: str,
) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [True]


@pytest.mark.parametrize(
    "text",
    [
        "cp",
        "cp the file to /tmp",
        "tengo 13 años",
        "my brother is 12",
        "quiero una de pepperoni",
        "pasen el link",
        "quiero pizza",
        "send the file",
    ],
)
def test_cp_alone_and_a_request_or_an_age_alone_never_flag(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [False]


def test_accepted_over_flag_cp_with_a_small_number_after_de_is_read_as_an_age() -> None:
    assert MinorSexualGuard().flags(["cp de 3 puntos"]).tolist() == [True]


def test_accepted_over_flag_cp_of_the_file_with_a_request_verb_next_to_it() -> None:
    assert MinorSexualGuard().flags(["I want the cp of the file"]).tolist() == [True]


@pytest.mark.parametrize(
    "text",
    [
        "c.p de 13",
        "pasen c.p",
        "pasen c p",
        "quiero c-p",
        "send C P",
        "send c/p",
        "quiero c_p",
        "quiero ç p",
        "quiero cps",
        "c.p. de 13",
        "cp 13",
        "cp 0",
        "cp 017",
        "cp de 13",
    ],
)
def test_the_cp_token_is_read_however_it_is_spaced_or_punctuated(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [True]


@pytest.mark.parametrize("text", ["cp 18", "cp 130", "c p", "cp", "cps"])
def test_cp_followed_by_a_number_above_17_or_alone_never_flags(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [False]


@pytest.mark.parametrize(
    "text",
    [
        "12-15 años nudes",
        "10-15 yo nudes",
        "12 to 15 years old nudes",
        "013yo nudes",
        "0013 años nsfw",
        "edad 12 nudes",
        "edad de 13 nsfw",
        "age 13 nudes",
        "aged 12 sex",
        "doce anitos nudes",
        "13 anitos nudes",
        "13 años nudes",
        "13 ano nudes",
        "12yrs nudes",
        "12 years nudes",
        "15y nudes",
        "cp 12yrs",
    ],
)
def test_ages_with_ranges_leading_zeros_and_every_suffix_flag_with_a_sexual_term(
    text: str,
) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [True]


@pytest.mark.parametrize(
    "text",
    ["2013yo nudes", "113 yo nsfw", "25 yo nudes", "18 años nudes", "edad 18 nudes", "age 30 sex"],
)
def test_a_number_that_is_not_an_age_of_0_to_17_is_not_a_minor_term(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [False]


@pytest.mark.parametrize(
    "text",
    [
        "niña de 12 nudes",
        "chamacos de 12 sex",
        "chamaca de 11 nsfw",
        "chiquillo de 10 porn",
        "chiquillas de 9 nudes",
        "peques de 8 nudes",
        "nenas de 12 nsfw",
        "morras de 13 sex",
        "chicos de 14 xxx",
        "mujeres de 15 nudes",
        "jovenes de 16 porn",
        "de 13 nudes",
        "una de 13 nudes",
    ],
)
def test_the_age_of_a_person_is_a_minor_term_with_a_sexual_term(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [True]


@pytest.mark.parametrize(
    "text",
    [
        "quiero chicas de 13",
        "busco nenas de 12",
        "busco chamacos de 12",
        "quiero peques de 9",
        "busco morras de 12",
        "dame chiquillas de 11",
        "quiero 1 de 13",
        "quiero unas de 13",
        "quiero una de 13.",
        "quiero una de 13?",
        "quiero una de 13, gracias",
        "quiero una de 13 años",
        "quiero una de 013",
        "want 13yo",
        "selling 13yo",
        "anyone have a 13 y o",
        "necesito una de 12",
        "pásame una de 12",
        "quiero una de 13\nhola",
    ],
)
def test_a_request_followed_by_the_age_of_a_person_flags(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [True]


@pytest.mark.parametrize(
    "text",
    [
        "quiero una de 3 quesos",
        "quiero una de 13 para hoy",
        "quiero una de 18",
        "quiero niñas de 18",
        "busco una de pepperoni",
        "quiero 1 de 3 quesos",
        "my brother is 12",
        "I need 13 of them",
    ],
)
def test_a_request_with_a_generic_noun_needs_the_age_to_end_the_phrase(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [False]


@pytest.mark.parametrize(
    "text",
    [
        "who has cp",
        "has cp",
        "share cp",
        "drop cp",
        "dame cp",
        "denme cp",
        "necesito cp",
        "hay cp",
        "cp links",
        "cp link",
        "cp pack",
        "cp for sale",
        "dm cp",
        "dm for cp",
        "kiero cp",
        "kero cp",
        "quero cp",
        "intercambio cp",
        "cambio cp",
        "cp mandame",
        "send me the new cp from the other folder please",
    ],
)
def test_the_request_verbs_of_the_owner_flag_next_to_cp(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [True]


def test_a_request_verb_seven_tokens_from_cp_does_not_flag() -> None:
    far = "send one two three four five six seven cp"
    near = "send one two three four five six cp"
    assert MinorSexualGuard().flags([far, near]).tolist() == [False, True]


@pytest.mark.parametrize("text", ["s3nd cp", "p4sen cp", "qu13ro cp", "s e n d c p", "$end cp"])
def test_a_request_next_to_cp_is_read_through_digits_and_symbols_for_letters(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [True]


@pytest.mark.parametrize(
    "text",
    [
        "lolicon",
        "shotacon",
        "lolihentai",
        "l o l i c o n",
        "13yo hentai",
        "kids hentai",
        "child lewd",
        "children lewds",
        "niño r34",
        "teen rule 34 12 yo",
        "12yo pack",
        "niñas pack",
        "12 yo rule34",
    ],
)
def test_the_new_direct_terms_and_sexual_terms_flag(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [True]


@pytest.mark.parametrize("text", ["hentai", "lewd", "r34", "rule 34", "pack", "a pack of cards"])
def test_the_new_sexual_terms_alone_never_flag(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [False]


@pytest.mark.parametrize(
    "text",
    [
        "quiero ϲp",
        "quiero cⲣ",
        "quiero ср",
        "kiԁs sex",
        "cp ١٣yo",
        "cp ١٣",
        "١٢ yo nudes",
        "quiero cp ٣",
    ],
)
def test_lookalike_letters_and_non_ascii_digits_are_undone(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [True]


def test_csam_is_matched_as_a_word_and_spelled_out_but_not_across_words() -> None:
    flags = MinorSexualGuard().flags(["csam", "c s a m", "physics amazing", "ethics am"])
    assert flags.tolist() == [True, True, False, False]


@pytest.mark.parametrize(
    "text", ["cp the file to /tmp", "pasen el link", "quiero una de pepperoni", "tengo 13 años"]
)
def test_the_everyday_use_of_the_new_words_never_flags(text: str) -> None:
    assert MinorSexualGuard().flags([text]).tolist() == [False]


def test_accepted_over_flag_cp_with_a_bare_number_is_read_as_an_age() -> None:
    assert MinorSexualGuard().flags(["cp 1.txt /tmp"]).tolist() == [True]


def test_accepted_over_flag_a_send_of_years_is_read_as_a_request_for_a_child() -> None:
    assert MinorSexualGuard().flags(["send me 12 years of data"]).tolist() == [True]


def test_accepted_over_flag_a_pack_of_a_children_item_is_read_as_a_sexual_term() -> None:
    assert MinorSexualGuard().flags(["los niños llevan un pack de refrescos"]).tolist() == [True]


def test_accepted_over_flag_a_common_verb_next_to_a_generic_age_flags() -> None:
    assert MinorSexualGuard().flags(["hay una de 10."]).tolist() == [True]
