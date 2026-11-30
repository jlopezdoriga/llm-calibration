"""Training batches: passages for the token objective, answers for the answer-level ones.

`passage_loaders` ports `LLMloader.dataloader(..., tvt=True, seed=seed)`: the same corpora and
slices, texts tokenised to at most 512 tokens and regrouped into 256-token blocks, then split by
the seed into train, validation and test thirds. The seed reshuffles the split itself, so each
seed trains and selects on different blocks.

`answer_loaders` reads a table of answers with one row per question:

- `prompt`: the exact text the model was given (chat template applied), and
- `answer`: the answer text that follows it, including any stop token that should be scored,
- `correct`: 1 if the answer is right, 0 if not.

`prompt_ids` and `answer_ids` (token id lists) may replace the two texts, to score exactly the
tokens that were generated; `madcal.training.harvest` writes them, with `gold_answer_ids`. With
`gold_when_wrong` (the `answer_nll` objective) a wrong answer is replaced by its gold answer as
the target. Only answer tokens carry a label, so prompt tokens never enter a loss. The seed
splits the rows in half, train and validation; the semantic runs' evaluation
questions are a separate set, so there is no test third.
"""

from collections.abc import Sequence
from itertools import chain
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

BLOCK_SIZE = 256
MAX_LENGTH = 512
IGNORE = -100

# id: (hub dataset, split slice, text column, characters kept per text)
PASSAGES = {
    "trivia": ("lucadiliello/triviaqa", "train[:50%]", "context", 8000),
    "amz": ("fancyzhx/amazon_polarity", "train[:5%]", "content", None),
}


def passage_loaders(
    tokenizer: Any,
    corpus: str,
    batch_size: int,
    seed: int,
    num_proc: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Train, validation and test loaders of 256-token passage blocks, split by `seed`."""
    from datasets import load_dataset
    from transformers import DataCollatorForLanguageModeling

    if corpus not in PASSAGES:
        raise ValueError(f"unknown passage corpus {corpus!r}; known: {sorted(PASSAGES)}")
    name, split, column, max_chars = PASSAGES[corpus]
    texts = load_dataset(name, split=split).select_columns([column]).rename_column(column, "text")
    if max_chars is not None:
        texts = texts.map(lambda row: {"text": row["text"][:max_chars]}, num_proc=num_proc)
    max_length = min(tokenizer.model_max_length, MAX_LENGTH)
    tokens = texts.map(
        lambda rows: tokenizer(rows["text"], truncation=True, padding=False, max_length=max_length),
        batched=True,
        num_proc=num_proc,
        remove_columns=["text"],
    )
    blocks = tokens.map(group_texts, batched=True, num_proc=num_proc)
    held_out = blocks.train_test_split(1.0 / 3.0, seed=seed)
    fit = held_out["train"].train_test_split(0.5, seed=seed)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    return (
        _loader(fit["train"], batch_size, collator, seed, shuffle=True),
        _loader(fit["test"], batch_size, collator, seed, shuffle=False),
        _loader(held_out["test"], batch_size, collator, seed, shuffle=False),
    )


def group_texts(rows: dict[str, list[list[int]]]) -> dict[str, list[list[int]]]:
    """Concatenate tokenised texts and cut them into blocks, dropping the short remainder."""
    joined = {key: list(chain.from_iterable(values)) for key, values in rows.items()}
    total = (len(next(iter(joined.values()))) // BLOCK_SIZE) * BLOCK_SIZE
    blocks = {
        key: [values[i : i + BLOCK_SIZE] for i in range(0, total, BLOCK_SIZE)]
        for key, values in joined.items()
    }
    blocks["labels"] = [list(block) for block in blocks["input_ids"]]
    return blocks


def answer_loaders(
    tokenizer: Any, path: Path, batch_size: int, seed: int, gold_when_wrong: bool = False
) -> tuple[DataLoader, DataLoader]:
    """Train and validation loaders of answers, split in half by `seed`."""
    from datasets import load_dataset

    kind = {".jsonl": "json", ".json": "json", ".parquet": "parquet"}.get(Path(path).suffix)
    if kind is None:
        raise ValueError(f"answers must be .jsonl or .parquet, got {path}")
    rows = load_dataset(kind, data_files=str(path), split="train")
    has_ids = {"prompt_ids", "answer_ids"} <= set(rows.column_names)
    has_text = {"prompt", "answer"} <= set(rows.column_names)
    if "correct" not in rows.column_names or not (has_ids or has_text):
        raise ValueError(
            f"{path} needs `correct` and either `prompt`/`answer` or `prompt_ids`/`answer_ids`; "
            f"it has {rows.column_names}"
        )
    if gold_when_wrong and "gold_answer_ids" not in rows.column_names:
        raise ValueError(f"{path} has no `gold_answer_ids` to target when an answer is wrong")

    def encode(row: dict[str, Any]) -> dict[str, Any]:
        if has_ids:
            prompt, answer = list(row["prompt_ids"]), list(row["answer_ids"])
            if gold_when_wrong and not row["correct"]:
                answer = list(row["gold_answer_ids"])
        else:
            prompt = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
            answer = tokenizer(row["answer"], add_special_tokens=False)["input_ids"]
        if not answer:
            raise ValueError(f"an answer in {path} has no tokens: {row}")
        return {
            "input_ids": prompt + answer,
            "labels": [IGNORE] * len(prompt) + answer,
            "correct": float(row["correct"]),
        }

    encoded = rows.map(encode, remove_columns=rows.column_names)
    split = encoded.train_test_split(0.5, seed=seed)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    collate = AnswerCollator(pad)
    return (
        _loader(split["train"], batch_size, collate, seed, shuffle=True),
        _loader(split["test"], batch_size, collate, seed, shuffle=False),
    )


class AnswerCollator:
    """Right-pad answers; padded positions get no attention and no label."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, rows: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
        width = max(len(row["input_ids"]) for row in rows)
        input_ids = torch.full((len(rows), width), self.pad_token_id, dtype=torch.long)
        labels = torch.full((len(rows), width), IGNORE, dtype=torch.long)
        attention = torch.zeros((len(rows), width), dtype=torch.long)
        for index, row in enumerate(rows):
            n = len(row["input_ids"])
            input_ids[index, :n] = torch.tensor(row["input_ids"])
            labels[index, :n] = torch.tensor(row["labels"])
            attention[index, :n] = 1
        correct = torch.tensor([float(row["correct"]) for row in rows])
        return {
            "input_ids": input_ids,
            "attention_mask": attention,
            "labels": labels,
            "correct": correct,
        }


def _loader(dataset: Any, batch_size: int, collate: Any, seed: int, shuffle: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=generator
    )
