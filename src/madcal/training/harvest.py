"""The answer table for the answer-level objectives: the base model's own graded answers.

Takes a base semantic config, so the model, chat template, answer instruction and answer
length are the ones the semantic runs use, and runs it on TriviaQA *train* questions:

    python -m madcal.training.harvest configs/semantic_base_qwen7b_trivia.yaml \\
        --n-questions 20000 --out results/answers/qwen7b_trivia_train.jsonl

Per question the base model answers greedily, exactly as the semantic run's reference answer,
and the answer is extracted and graded by alias match as there. Train questions whose text
matches one of the config's evaluation questions are dropped. Each row of the output is

- `question_id`, `predicted`, `finish_reason`;
- `prompt_ids`: the prompt as the model saw it;
- `answer_ids`: the generated tokens, stop token included;
- `gold_answer_ids`: the gold answer followed by the same stop token, the `answer_nll` target
  when the model is wrong;
- `correct`: 1 if the answer is right, 0 if not (an answer that cannot be extracted is wrong).

Rows are appended a chunk at a time, and a rerun skips questions already written, so a killed
job resumes. A `.manifest.json` next to the table records the model revision, code, config and
counts.
"""

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from madcal.benchmarks import Question
from madcal.benchmarks.base import normalize_answer, sample_questions
from madcal.benchmarks.trivia_qa import TriviaQA
from madcal.config import RunConfig
from madcal.debate import Renderer, round_seed
from madcal.models import Generation
from madcal.models.transformers import TransformersAdapter
from madcal.orchestration.build import build_adapter, build_benchmark, build_renderer
from madcal.orchestration.provenance import code_sha
from madcal.orchestration.semantic import semantic_prompts


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m madcal.training.harvest")
    parser.add_argument("config", type=Path, help="a base semantic config on TriviaQA")
    parser.add_argument("--n-questions", type=int, default=20000)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from madcal.cli import CACHE, REPO_ROOT, claim_gpu

    config = RunConfig.from_yaml(args.config)
    check_config(config)
    os.chdir(REPO_ROOT)
    os.environ["HF_HOME"] = str(CACHE / "huggingface")
    print(f"gpu {claim_gpu()}", flush=True)

    adapter = build_adapter(config.model)
    if not isinstance(adapter, TransformersAdapter):
        raise SystemExit(f"harvest needs a transformers model, got {config.model.name!r}")
    render = build_renderer(config.prompt, adapter)
    evaluation = build_benchmark(config.benchmark).load(
        limit=config.benchmark.n_questions, seed=config.benchmark.sample_seed
    )
    benchmark = TriviaQA(split="train", revision=config.benchmark.revision)
    pool, overlapping = exclude(benchmark.load(), evaluation)
    questions = sample_questions(pool, args.n_questions, args.sample_seed)
    done = written_ids(args.out)
    todo = [question for question in questions if question.id not in done]
    print(
        f"{len(questions)} train questions ({overlapping} dropped as evaluation questions), "
        f"{len(done)} already written, {len(todo)} to answer",
        flush=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(todo), args.chunk_size):
        batch = todo[start : start + args.chunk_size]
        rows = harvest_chunk(batch, config, adapter, benchmark, render)
        with args.out.open("a") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        accuracy = sum(row["correct"] for row in rows) / len(rows)
        print(f"  {start + len(batch)}/{len(todo)} answered, chunk accuracy {accuracy:.3f}")

    rows = [json.loads(line) for line in args.out.read_text().splitlines() if line.strip()]
    manifest = {
        "config": str(args.config),
        "run_config": config.model_dump(mode="json"),
        "model_id": adapter.model_id,
        "revision": adapter.revision,
        "code_sha": code_sha(),
        "split": "train",
        "n_questions": args.n_questions,
        "sample_seed": args.sample_seed,
        "dropped_as_evaluation": overlapping,
        "n_rows": len(rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "truncated": sum(row["finish_reason"] == "length" for row in rows),
    }
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {args.out} ({len(rows)} rows, accuracy {manifest['accuracy']:.3f})")


def check_config(config: RunConfig) -> None:
    """Refuse a config whose answers would not be the base model's semantic-run answers."""
    if config.semantic is None or config.benchmark.name != "trivia_qa":
        raise SystemExit("harvest needs a semantic config on trivia_qa")
    model = config.model
    calibrated = model.name == "calibrated_transformers"
    if calibrated and (
        model.temperature != 1.0 or model.vae_checkpoint or model.ats_checkpoint  # type: ignore[union-attr]
    ):
        raise SystemExit("harvest answers with the base model: no temperature, VAE or ATS")


def exclude(pool: Sequence[Question], evaluation: Sequence[Question]) -> tuple[list[Question], int]:
    """Drop the questions whose text matches an evaluation question; return them and the count."""
    held_out = {normalize_answer(question.body) for question in evaluation}
    kept = [question for question in pool if normalize_answer(question.body) not in held_out]
    return kept, len(pool) - len(kept)


def written_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["question_id"] for line in path.read_text().splitlines() if line}


def harvest_chunk(
    batch: Sequence[Question],
    config: RunConfig,
    adapter: TransformersAdapter,
    benchmark: TriviaQA,
    render: Renderer,
) -> list[dict[str, Any]]:
    """Answer one chunk greedily, as the semantic run's reference answer, and grade it."""
    settings = config.semantic
    assert settings is not None
    prompts = semantic_prompts(batch, benchmark, render)
    answers = adapter.generate(
        prompts, 1, 0.0, settings.max_tokens, seed=round_seed(config.seed, 0)
    )
    if len(answers) != len(batch) or any(len(answer) != 1 for answer in answers):
        raise RuntimeError("adapter did not return one greedy answer per prompt")
    return [
        answer_row(question, prompt, answer[0], adapter, benchmark)
        for question, prompt, answer in zip(batch, prompts, answers, strict=True)
    ]


def answer_row(
    question: Question,
    prompt: str,
    answer: Generation,
    adapter: TransformersAdapter,
    benchmark: TriviaQA,
) -> dict[str, Any]:
    answer_ids = adapter.generated_ids(answer)
    if not answer_ids:
        raise RuntimeError(f"an empty answer for {question.id!r}")
    predicted = benchmark.extract_answer(answer.text, None)
    correct = predicted is not None and benchmark.grade(question, predicted)
    # The gold answer ends the way the model's did, or with EOS if the model ran out of tokens.
    stop = answer_ids[-1] if answer.finish_reason == "stop" else adapter.eos_id
    return {
        "question_id": question.id,
        "predicted": predicted,
        "finish_reason": answer.finish_reason,
        "prompt_ids": adapter.prompt_ids(prompt),
        "answer_ids": answer_ids,
        "gold_answer_ids": [*adapter.continuation_ids(str(question.answer)), stop],
        "correct": int(correct),
    }


if __name__ == "__main__":
    main()
