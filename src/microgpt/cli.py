"""The ``microgpt`` command: train a model, then write text with it."""

import argparse
import math
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from microgpt.checkpoint import load_checkpoint, save_checkpoint
from microgpt.data import load_text, split_text
from microgpt.evaluate import NgramModel, choose_k, score_text
from microgpt.model import GPT, Config
from microgpt.runs import environment, new_run_dir, pick_device, write_json
from microgpt.tokenizer import BPETokenizer, CharTokenizer, Tokenizer
from microgpt.training import TrainConfig, train

DEFAULT_DATA = Path("input.txt")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="microgpt", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    t = commands.add_parser("train", help="Train on a text file and save the best checkpoint.")
    t.add_argument("--data", type=Path, default=DEFAULT_DATA, help="defaults to Tiny Shakespeare")
    t.add_argument("--val-fraction", type=float, default=0.1)
    t.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    t.add_argument("--merges", type=int, default=0, help="BPE merges; 0 = plain bytes")
    t.add_argument("--block-size", type=int, default=128)
    t.add_argument("--n-layer", type=int, default=4)
    t.add_argument("--n-head", type=int, default=4)
    t.add_argument("--n-embd", type=int, default=256)
    t.add_argument("--dropout", type=float, default=0.1)
    defaults = TrainConfig()
    t.add_argument("--steps", type=int, default=defaults.steps)
    t.add_argument("--batch-size", type=int, default=defaults.batch_size)
    t.add_argument("--lr", type=float, default=defaults.lr)
    t.add_argument("--warmup", type=int, default=defaults.warmup)
    t.add_argument("--eval-every", type=int, default=defaults.eval_every)
    t.add_argument("--eval-batches", type=int, default=defaults.eval_batches)
    t.add_argument("--seed", type=int, default=defaults.seed)
    t.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    t.add_argument("--runs-dir", type=Path, default=Path("runs"))
    t.add_argument("--name", default=None, help="run folder prefix; defaults to the data file name")

    s = commands.add_parser("sample", help="Write text with a trained checkpoint.")
    s.add_argument("--ckpt", type=Path, default=None, help="a checkpoint or a run folder")
    s.add_argument("--prompt", default="\n")
    s.add_argument("--tokens", type=int, default=500)
    s.add_argument("--temperature", type=float, default=0.8, help="0 = always the likeliest")
    s.add_argument("--top-k", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--device", default="auto")
    s.add_argument("--runs-dir", type=Path, default=Path("runs"))

    e = commands.add_parser("eval", help="Bits per byte of a checkpoint on held-out text.")
    e.add_argument("--ckpt", type=Path, default=None, help="a checkpoint or a run folder")
    e.add_argument("--data", type=Path, default=DEFAULT_DATA)
    e.add_argument("--val-fraction", type=float, default=0.1)
    e.add_argument("--stride", type=int, default=None, help="default: half the context")
    e.add_argument("--device", default="auto")
    e.add_argument("--runs-dir", type=Path, default=Path("runs"))

    b = commands.add_parser("bench-cache", help="Time generation with and without the KV cache.")
    b.add_argument("--ckpt", type=Path, default=None, help="a checkpoint or a run folder")
    b.add_argument("--tokens", type=int, nargs="+", default=[128, 512, 1024])
    b.add_argument("--repeats", type=int, default=5)
    b.add_argument("--device", default="auto")
    b.add_argument("--runs-dir", type=Path, default=Path("runs"))
    return parser


def build_tokenizer(kind: str, merges: int, full_text: str, train_text: str) -> Tokenizer:
    """BPE learns its merges from the training text only. The character tokenizer takes its
    alphabet from the whole file, as the original did; otherwise a character that occurs only
    in the held-out part could not be encoded at all."""
    if kind == "char":
        return CharTokenizer.train(full_text)
    return BPETokenizer.train(train_text, merges)


def baselines(tokenizer: Tokenizer, train_ids: list[int], val_ids: list[int]) -> dict[str, float]:
    """Bits per byte of unigram and bigram counts on the same held-out text."""
    nbytes = tokenizer.byte_length(val_ids[1:])
    k = choose_k(train_ids, tokenizer.vocab_size, [0.1, 1.0, 10.0, 100.0, 1000.0])
    result = {"bigram_k": k}
    for name, order in [("unigram", 1), ("bigram", 2)]:
        model = NgramModel(train_ids, tokenizer.vocab_size, order, k)
        result[f"{name}_bits_per_byte"] = model.nats(val_ids) / math.log(2) / nbytes
    return result


def run_train(args: argparse.Namespace) -> Path:
    text = load_text(args.data, download_shakespeare=args.data == DEFAULT_DATA)
    train_text, val_text = split_text(text, args.val_fraction)
    started = time.perf_counter()
    tokenizer = build_tokenizer(args.tokenizer, args.merges, text, train_text)
    tokenizer_seconds = time.perf_counter() - started
    train_ids, val_ids = tokenizer.encode(train_text), tokenizer.encode(val_text)
    train_data = torch.tensor(train_ids, dtype=torch.long)
    val_data = torch.tensor(val_ids, dtype=torch.long)
    cfg = Config(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    tc = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup=args.warmup,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        seed=args.seed,
    )
    device = pick_device(args.device)
    torch.manual_seed(tc.seed)
    model = GPT(cfg).to(device)
    run_dir = new_run_dir(args.runs_dir, args.name or args.data.stem)
    print(f"device: {device} | run folder: {run_dir}")
    tokens = len(train_ids) + len(val_ids)
    print(f"{len(text):,} characters, {tokens:,} tokens, vocabulary of {tokenizer.vocab_size}")
    print(f"parameters: {model.num_params():,}")
    guess = math.log(tokenizer.vocab_size)
    print(f"loss of a model that guesses uniformly: {guess:.3f}  (= ln of vocabulary size)")
    write_json(
        run_dir / "config.json",
        {
            "command": " ".join(["microgpt", *sys.argv[1:]]),
            "data": str(args.data),
            "characters": len(text),
            "bytes": len(text.encode("utf-8")),
            "val_bytes": len(val_text.encode("utf-8")),
            "tokens": tokens,
            "train_tokens": len(train_ids),
            "val_tokens": len(val_ids),
            "tokenizer": tokenizer.kind,
            "tokenizer_vocab": tokenizer.vocab_size,
            "tokenizer_seconds": tokenizer_seconds,
            "model": asdict(cfg),
            "parameters": model.num_params(),
            "training": asdict(tc),
        },
    )
    write_json(run_dir / "environment.json", environment(device))
    checkpoint = run_dir / "checkpoint.pt"

    def on_best(step: int, val_loss: float) -> None:
        save_checkpoint(checkpoint, model, tokenizer, {"step": step, "val_loss": val_loss})

    result = train(model, train_data, val_data, tc, device, on_best)
    best, _ = load_checkpoint(checkpoint, device)
    score = score_text(best, val_ids, tokenizer.byte_length(val_ids[1:]), device)
    summary = {
        "val_bits_per_byte": score.bits_per_byte,
        "val_loss_full": score.loss,
        **baselines(tokenizer, train_ids, val_ids),
        "best_val_loss": result.best_val,
        "best_step": result.best_step,
        "final_train_loss": result.history[-1]["train"],
        "final_val_loss": result.history[-1]["val"],
        "uniform_guess_loss": guess,
        "seconds": result.seconds,
        "tokens_per_second": result.tokens_per_second,
    }
    write_json(run_dir / "history.json", result.history)
    write_json(run_dir / "summary.json", summary)
    print(f"best validation loss {result.best_val:.4f} at step {result.best_step}")
    print(
        f"held-out bits per byte: model {score.bits_per_byte:.4f} | "
        f"bigram {summary['bigram_bits_per_byte']:.4f} | "
        f"unigram {summary['unigram_bits_per_byte']:.4f}"
    )
    print(f"saved to {checkpoint}")
    return run_dir


def latest_checkpoint(runs_dir: Path) -> Path:
    found = sorted(runs_dir.glob("*/checkpoint.pt"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit(f"no checkpoint in {runs_dir}; train first or pass --ckpt")
    return found[-1]


def resolve_checkpoint(path: Path | None, runs_dir: Path) -> Path:
    if path is None:
        return latest_checkpoint(runs_dir)
    return path / "checkpoint.pt" if path.is_dir() else path


def run_sample(args: argparse.Namespace) -> str:
    device = pick_device(args.device)
    model, tokenizer = load_checkpoint(resolve_checkpoint(args.ckpt, args.runs_dir), device)
    torch.manual_seed(args.seed)
    idx = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    text = tokenizer.decode(out[0].tolist())
    print(text)
    return text


def run_eval(args: argparse.Namespace) -> float:
    device = pick_device(args.device)
    model, tokenizer = load_checkpoint(resolve_checkpoint(args.ckpt, args.runs_dir), device)
    _, val_text = split_text(load_text(args.data), args.val_fraction)
    ids = tokenizer.encode(val_text)
    score = score_text(model, ids, tokenizer.byte_length(ids[1:]), device, args.stride)
    print(f"{score.tokens:,} tokens, {score.bytes:,} bytes")
    print(f"loss per token {score.loss:.4f} | bits per byte {score.bits_per_byte:.4f}")
    return score.bits_per_byte


def run_bench_cache(args: argparse.Namespace) -> list[dict[str, float]]:
    """Median seconds to generate n tokens greedily, with and without the cache."""
    device = pick_device(args.device)
    model, _ = load_checkpoint(resolve_checkpoint(args.ckpt, args.runs_dir), device)
    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    rows = []
    for n in args.tokens:
        row: dict[str, float] = {"tokens": n}
        outputs = []
        for use_cache in (False, True):
            times = []
            for _ in range(args.repeats + 1):
                began = time.perf_counter()
                out = model.generate(start, n, temperature=0.0, use_cache=use_cache)
                out.cpu()
                times.append(time.perf_counter() - began)
            outputs.append(out)
            row["cached" if use_cache else "uncached"] = statistics.median(times[1:])
        row["speedup"] = row["uncached"] / row["cached"]
        row["identical"] = float(torch.equal(outputs[0], outputs[1]))
        rows.append(row)
        print(
            f"{n:5d} tokens | uncached {row['uncached']:.3f}s | cached {row['cached']:.3f}s | "
            f"x{row['speedup']:.2f} | identical output: {bool(row['identical'])}"
        )
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        run_train(args)
    elif args.command == "sample":
        run_sample(args)
    elif args.command == "eval":
        run_eval(args)
    elif args.command == "bench-cache":
        run_bench_cache(args)
