"""Train temperature, ATS and VIPER heads over seeds, as `train_evaluate_seeds.py` did.

For each seed: seed everything, split the training data by that seed, and train each head from
the same seed. Learning rates, VIPER's shape and beta, steps, validation spacing and checkpoint
selection follow the calibration repo (`madcal.training.hyperparams`, `madcal.training.loop`).

    python -m madcal.training.seeds --model qwen7b --objective token --corpus trivia
    python -m madcal.training.seeds --model qwen7b --objective brier --answers answers.jsonl

Each fit is written to `<out>/<model>/<objective>/<method>/seed<seed>/`:

- `checkpoint.pt` (ATS and VIPER): the head's trained parameters, loadable for generation;
- `fit.json`: settings, the best step and its validation metrics, the whole training record;
- `semantic.yaml`: a semantic run on TriviaQA with this head, generating with the same seed.

`<out>/<model>/base/seed<seed>/semantic.yaml` is the base model's run at that seed.
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import yaml

from madcal.orchestration.provenance import code_sha
from madcal.training.data import answer_loaders, passage_loaders
from madcal.training.heads import ATSHead, CalibrationHead, TemperatureHead, ViperHead
from madcal.training.hyperparams import INIT_SCALE, MODEL_IDS, POSTHOC, VIPER
from madcal.training.loop import TrainSettings, fit, set_seed
from madcal.training.objectives import OBJECTIVES, TOKEN

METHODS = ("temp", "ats", "viper")
SEEDS = (2, 75, 451, 1331, 23312)
VARIANTS = {"temp": "base", "ats": "ats", "viper": "vae"}
SEMANTIC_RUN = {
    "benchmark": {"name": "trivia_qa", "n_questions": 2000},
    "semantic": {"n_samples": 10, "max_tokens": 16},
    "chunk_size": 100,
    "output_root": "results",
}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m madcal.training.seeds")
    parser.add_argument("--model", default="qwen7b", choices=sorted(MODEL_IDS))
    parser.add_argument("--objective", required=True, choices=OBJECTIVES)
    parser.add_argument("--corpus", default="trivia", help="passages for the token objective")
    parser.add_argument("--answers", type=Path, help="answer table for answer-level objectives")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, help="default: 4 passages or 32 answers")
    parser.add_argument("--val-spacing", type=int, default=20)
    parser.add_argument("--val-batches", type=int, default=4)
    parser.add_argument("--stop-metric", default="ece")
    parser.add_argument("--implicit-t", action="store_true", help="train T jointly with VIPER")
    parser.add_argument("--mc-samples", type=int, default=5)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-proc", type=int)
    parser.add_argument("--out", type=Path, default=Path("results/fits"))
    args = parser.parse_args(argv)
    if args.objective != TOKEN and args.answers is None:
        parser.error(f"--objective {args.objective} trains on answers: pass --answers")
    batch_size = args.batch_size or (4 if args.objective == TOKEN else 32)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = MODEL_IDS[args.model]
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=getattr(torch, args.dtype), device_map=device
    )
    for param in model.parameters():
        param.requires_grad = False
    lm_head = model.get_output_embeddings()
    commit = code_sha()

    for seed in args.seeds:
        print(f"=== {args.model} {args.objective} seed {seed}", flush=True)
        set_seed(seed)
        if args.objective == TOKEN:
            train, valid, _ = passage_loaders(
                tokenizer, args.corpus, batch_size, seed, args.num_proc
            )
        else:
            train, valid = answer_loaders(
                tokenizer,
                args.answers,
                batch_size,
                seed,
                gold_when_wrong=args.objective == "answer_nll",
            )
        _write_yaml(
            args.out / args.model / "base" / f"seed{seed}" / "semantic.yaml",
            _semantic_config(model_id, "base", seed, 1.0),
        )
        for method in args.methods:
            set_seed(seed)
            head, settings = build(method, args, lm_head)
            print(f"--- {method}: {settings}", flush=True)
            result = fit(model, head, args.objective, train, valid, settings, device)
            destination = args.out / args.model / args.objective / method / f"seed{seed}"
            save(destination, head, method, seed, model_id, settings, result, vars(args), commit)
            print(f"    best step {result.best_step}: {result.best}", flush=True)


def build(
    method: str, args: Any, lm_head: torch.nn.Module
) -> tuple[CalibrationHead, TrainSettings]:
    """The head and training settings the calibration repo used for `method` on this model."""
    weight, bias = lm_head.weight, getattr(lm_head, "bias", None)
    common = {
        "steps": args.steps,
        "val_spacing": args.val_spacing,
        "val_batches": args.val_batches,
        "stop_metric": args.stop_metric,
    }
    if method == "temp":
        lr = 10.0 ** -POSTHOC[args.model]["TSC"]
        return TemperatureHead(weight, bias), TrainSettings(learning_rate=lr, **common)
    if method == "ats":
        lr = 10.0 ** -POSTHOC[args.model]["ATS"]
        return ATSHead(weight, bias), TrainSettings(learning_rate=lr, **common)
    lr_exp, beta_exp, depth = VIPER[args.model]["zt" if args.implicit_t else "z"]
    head = ViperHead(
        weight,
        bias,
        latent_dim=weight.shape[1],
        depth=depth,
        mc_samples=args.mc_samples,
        init_scale=INIT_SCALE[args.model],
    )
    settings = TrainSettings(
        learning_rate=10.0**-lr_exp,
        beta=10.0**-beta_exp,
        train_temperature=args.implicit_t,
        **common,
    )
    return head, settings


def save(
    destination: Path,
    head: CalibrationHead,
    method: str,
    seed: int,
    model_id: str,
    settings: TrainSettings,
    result: Any,
    args: dict[str, Any],
    commit: str,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    temperature = head.temperature() or 1.0
    checkpoint = sha = None
    if method != "temp":
        checkpoint = (destination / "checkpoint.pt").resolve()
        torch.save(head.state_dict(), checkpoint)
        sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    record = {
        "method": method,
        "seed": seed,
        "model_id": model_id,
        "temperature": temperature,
        "checkpoint_sha256": sha,
        "code_sha": commit,
        "settings": asdict(settings),
        "arguments": {key: str(value) for key, value in args.items()},
        "best_step": result.best_step,
        "best": result.best,
        "validation": result.validation,
        "train_loss": result.train_loss,
    }
    (destination / "fit.json").write_text(json.dumps(record, indent=1))
    config = _semantic_config(model_id, VARIANTS[method], seed, temperature)
    if method == "viper":
        config["model"].update(
            vae_checkpoint=str(checkpoint), vae_sha256=sha, mc_samples=args["mc_samples"]
        )
    elif method == "ats":
        config["model"].update(ats_checkpoint=str(checkpoint), ats_sha256=sha)
    _write_yaml(destination / "semantic.yaml", config)


def _semantic_config(model_id: str, variant: str, seed: int, temperature: float) -> dict[str, Any]:
    model: dict[str, Any] = {
        "name": "calibrated_transformers",
        "model_id": model_id,
        "variant": variant,
        "dtype": "float16",
        "batch_size": 8,
        "temperature": temperature,
        "noise_seed": seed,
    }
    return {"model": model, **SEMANTIC_RUN, "seed": seed}


def _write_yaml(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    main()
