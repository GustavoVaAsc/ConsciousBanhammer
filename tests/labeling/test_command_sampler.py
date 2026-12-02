import numpy as np
import polars as pl

from banhammer.labeling import CommandClass, CommandSampler

CLASS_OF_PREFIX = {
    "o": CommandClass.COMMAND_ONLY,
    "c": CommandClass.COMMAND_WITH_CONTENT,
    "n": CommandClass.NOT_COMMAND,
}


def pool(only: int, content: int, none: int, other: int = 3) -> tuple[pl.DataFrame, pl.DataFrame]:
    ids = (
        [f"o{i}" for i in range(only)]
        + [f"c{i}" for i in range(content)]
        + [f"n{i}" for i in range(none)]
        + [f"x{i}" for i in range(other)]
    )
    messages = pl.DataFrame({"message_id": ids, "text": [f"text of {i}" for i in ids]})
    flags = pl.DataFrame(
        {
            "message_id": ids,
            "is_candidate": [not i.startswith("x") for i in ids],
            "command_class": [
                CLASS_OF_PREFIX.get(i[0], CommandClass.NOT_COMMAND).value for i in ids
            ],
            "answer_source": ["rule" if i.startswith("x") else "judge" for i in ids],
        }
    )
    return messages, flags


def sampler(size: int, seed: int = 1) -> CommandSampler:
    return CommandSampler(size, np.random.default_rng(seed))


def counts(sample: pl.DataFrame) -> dict[str, int]:
    return {
        member.value: int((sample["command_class"] == member.value).sum())
        for member in CommandClass
    }


def test_the_sample_is_stratified_over_the_three_classes_among_candidates_only() -> None:
    messages, flags = pool(20, 20, 20)
    sample = sampler(12).draw(messages, flags)
    assert sample.columns == ["message_id", "text", "command_class"]
    assert counts(sample) == {"command_only": 4, "command_with_content": 4, "not_command": 4}
    assert not sample["message_id"].str.starts_with("x").any()
    assert sample["message_id"].is_unique().all()


def test_the_rows_left_over_by_a_size_not_a_multiple_of_three_go_to_the_first_classes() -> None:
    messages, flags = pool(20, 20, 20)
    assert counts(sampler(10).draw(messages, flags)) == {
        "command_only": 4,
        "command_with_content": 3,
        "not_command": 3,
    }
    assert counts(sampler(11).draw(messages, flags)) == {
        "command_only": 4,
        "command_with_content": 4,
        "not_command": 3,
    }


def test_the_sample_carries_the_text_of_its_message() -> None:
    messages, flags = pool(3, 3, 3)
    sample = sampler(6).draw(messages, flags)
    assert sample.height == 6
    assert all(
        row["text"] == f"text of {row['message_id']}" for row in sample.iter_rows(named=True)
    )


def test_a_class_with_too_few_candidates_is_not_topped_up_from_the_others() -> None:
    messages, flags = pool(30, 2, 30)
    sample = sampler(12).draw(messages, flags)
    assert counts(sample) == {"command_only": 4, "command_with_content": 2, "not_command": 4}


def test_the_same_seed_and_pool_give_the_same_sample_in_any_row_order() -> None:
    messages, flags = pool(20, 20, 20)
    first = sampler(12, seed=7).draw(messages, flags)
    shuffled = np.random.default_rng(0).permutation(messages.height)
    again = sampler(12, seed=7).draw(messages[shuffled], flags[shuffled])
    assert first.equals(again)
    other = sampler(12, seed=8).draw(messages, flags)
    assert not first.equals(other)


def test_the_order_does_not_group_the_classes() -> None:
    messages, flags = pool(20, 20, 20)
    classes = sampler(30).draw(messages, flags)["command_class"].to_list()
    assert classes != sorted(classes)


def test_a_zero_size_and_a_pool_without_candidates_give_an_empty_sample() -> None:
    messages, flags = pool(5, 5, 5)
    assert sampler(0).draw(messages, flags).height == 0
    empty_messages, empty_flags = pool(0, 0, 0)
    sample = sampler(10).draw(empty_messages, empty_flags)
    assert sample.height == 0
    assert sample.columns == ["message_id", "text", "command_class"]


def test_candidates_the_judge_could_not_answer_are_never_sampled() -> None:
    messages, flags = pool(10, 10, 10)
    unanswered = flags.with_columns(
        pl.when(pl.col("message_id").is_in(["o0", "c0", "n0"]))
        .then(None)
        .otherwise(pl.col("command_class"))
        .alias("command_class")
    )
    sample = sampler(60).draw(messages, unanswered)
    assert sample["command_class"].null_count() == 0
    assert not {"o0", "c0", "n0"} & set(sample["message_id"])
    assert sample.height == 27
