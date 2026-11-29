import numpy as np
import polars as pl

from banhammer.labeling import CommandSampler


def pool(yes: int, no: int, other: int = 3) -> tuple[pl.DataFrame, pl.DataFrame]:
    ids = (
        [f"y{i}" for i in range(yes)]
        + [f"n{i}" for i in range(no)]
        + [f"o{i}" for i in range(other)]
    )
    texts = [f"text of {i}" for i in ids]
    messages = pl.DataFrame({"message_id": ids, "text": texts})
    flags = pl.DataFrame(
        {
            "message_id": ids,
            "is_candidate": [not i.startswith("o") for i in ids],
            "is_bot_command": [i.startswith("y") for i in ids],
            "answer_source": ["rule" if i.startswith("o") else "judge" for i in ids],
        }
    )
    return messages, flags


def sampler(size: int, seed: int = 1) -> CommandSampler:
    return CommandSampler(size, np.random.default_rng(seed))


def test_the_sample_is_half_yes_and_half_no_among_candidates_only() -> None:
    messages, flags = pool(yes=20, no=20)
    sample = sampler(10).draw(messages, flags)
    assert sample.columns == ["message_id", "text", "is_bot_command"]
    assert sample.height == 10
    assert sample["is_bot_command"].sum() == 5
    assert not sample["message_id"].str.starts_with("o").any()
    assert sample["message_id"].is_unique().all()


def test_the_sample_carries_the_text_of_its_message() -> None:
    messages, flags = pool(yes=3, no=3)
    sample = sampler(4).draw(messages, flags)
    assert sample.height == 4
    assert all(
        row["text"] == f"text of {row['message_id']}" for row in sample.iter_rows(named=True)
    )


def test_a_class_with_too_few_candidates_is_not_topped_up_from_the_other() -> None:
    messages, flags = pool(yes=2, no=30)
    sample = sampler(10).draw(messages, flags)
    assert sample["is_bot_command"].sum() == 2
    assert sample.height == 7


def test_the_same_seed_and_pool_give_the_same_sample_in_any_row_order() -> None:
    messages, flags = pool(yes=20, no=20)
    first = sampler(10, seed=7).draw(messages, flags)
    shuffled = np.random.default_rng(0).permutation(messages.height)
    again = sampler(10, seed=7).draw(messages[shuffled], flags[shuffled])
    assert first.equals(again)
    other = sampler(10, seed=8).draw(messages, flags)
    assert not first.equals(other)


def test_the_order_does_not_group_the_answers() -> None:
    messages, flags = pool(yes=40, no=40)
    answers = sampler(40).draw(messages, flags)["is_bot_command"].to_list()
    assert answers != sorted(answers)


def test_a_zero_size_and_a_pool_without_candidates_give_an_empty_sample() -> None:
    messages, flags = pool(yes=5, no=5)
    assert sampler(0).draw(messages, flags).height == 0
    empty_messages, empty_flags = pool(yes=0, no=0)
    sample = sampler(10).draw(empty_messages, empty_flags)
    assert sample.height == 0
    assert sample.columns == ["message_id", "text", "is_bot_command"]


def test_candidates_the_judge_could_not_answer_are_never_sampled() -> None:
    messages, flags = pool(yes=10, no=10)
    unanswered = flags.with_columns(
        pl.when(pl.col("message_id").is_in(["y0", "n0"]))
        .then(None)
        .otherwise(pl.col("is_bot_command"))
        .alias("is_bot_command")
    )
    sample = sampler(40).draw(messages, unanswered)
    assert sample["is_bot_command"].null_count() == 0
    assert not {"y0", "n0"} & set(sample["message_id"])
    assert sample.height == 18
