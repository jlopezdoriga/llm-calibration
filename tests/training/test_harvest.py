import json
from types import SimpleNamespace

import pytest

from madcal.benchmarks import Question, TaskFormat
from madcal.benchmarks.trivia_qa import TriviaQA
from madcal.config import RunConfig
from madcal.models import Generation
from madcal.training.data import answer_loaders
from madcal.training.harvest import answer_row, check_config, exclude

STOP = 99


class FakeAdapter:
    """Token ids are character codes; the stop token is 99."""

    eos_id = STOP

    def prompt_ids(self, prompt: str) -> list[int]:
        return [ord(char) for char in prompt]

    def continuation_ids(self, text: str) -> list[int]:
        return [ord(char) for char in text]

    def generated_ids(self, generation: Generation) -> list[int]:
        return [STOP if token == "<stop>" else ord(token) for token in generation.tokens or ()]


def question(body: str = "Capital of France?", answer: str = "Paris") -> Question:
    return Question(
        id=f"trivia_qa/train/{body}",
        benchmark="trivia_qa",
        body=body,
        answer=answer,
        task_format=TaskFormat.OPEN,
        aliases=(answer,),
    )


def generation(text: str, finish_reason: str = "stop") -> Generation:
    tokens = (*text, "<stop>") if finish_reason == "stop" else tuple(text)
    return Generation(text, tuple(0.0 for _ in tokens), tokens, finish_reason)


def test_a_right_answer_is_graded_by_alias_match_and_keeps_its_stop_token():
    row = answer_row(question(), "Q", generation("paris."), FakeAdapter(), TriviaQA())
    assert row["correct"] == 1 and row["predicted"] == "paris"
    assert row["answer_ids"] == [*map(ord, "paris."), STOP]
    assert row["prompt_ids"] == [ord("Q")]
    assert row["gold_answer_ids"] == [*map(ord, "Paris"), STOP]


def test_a_wrong_or_truncated_answer_is_wrong_and_its_gold_ends_with_eos():
    row = answer_row(question(), "Q", generation("Lyon", "length"), FakeAdapter(), TriviaQA())
    assert row["correct"] == 0 and row["finish_reason"] == "length"
    assert row["answer_ids"] == list(map(ord, "Lyon"))
    assert row["gold_answer_ids"] == [*map(ord, "Paris"), STOP]


def test_train_questions_matching_an_evaluation_question_are_dropped():
    pool = [question("Capital of France?"), question("Largest planet?", "Jupiter")]
    kept, dropped = exclude(pool, [question("capital of  France")])
    assert [q.body for q in kept] == ["Largest planet?"] and dropped == 1


def semantic(**model) -> RunConfig:
    return RunConfig.model_validate(
        {
            "model": {
                "name": "calibrated_transformers",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variant": "base",
                **model,
            },
            "benchmark": {"name": "trivia_qa"},
            "semantic": {},
            "output_root": "results",
        }
    )


def test_only_the_base_model_harvests():
    check_config(semantic())
    with pytest.raises(SystemExit, match="base model"):
        check_config(semantic(temperature=1.3))


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


@pytest.mark.parametrize("gold_when_wrong", [False, True])
def test_answer_nll_targets_the_gold_answer_only_when_wrong(tmp_path, gold_when_wrong):
    rows = [
        {"prompt_ids": [1, 2], "answer_ids": [3, 4], "gold_answer_ids": [5], "correct": i % 2}
        for i in range(4)
    ]
    train, valid = answer_loaders(
        SimpleNamespace(pad_token_id=0),
        write(tmp_path / "a.jsonl", rows),
        4,
        0,
        gold_when_wrong=gold_when_wrong,
    )
    batch = next(iter(train)) if len(train.dataset) else next(iter(valid))
    for labels, correct in zip(batch["labels"].tolist(), batch["correct"].tolist(), strict=True):
        answer = [token for token in labels if token != -100]
        expected = [5] if gold_when_wrong and not correct else [3, 4]
        assert answer == expected
