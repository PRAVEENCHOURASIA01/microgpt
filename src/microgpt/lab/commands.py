"""The lab commands: train on the RAG Lens corpus, and test what retrieval does for the model."""

import argparse
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from microgpt.checkpoint import load_checkpoint
from microgpt.cli import fit_and_record, resolve_checkpoint
from microgpt.lab.corpus import load_split, train_val_cut
from microgpt.lab.datastore import Datastore
from microgpt.lab.retrieval_lm import (
    CONDITIONS,
    RETRIEVED,
    build_prefixes,
    longest_shared,
    make_targets,
    retrieval_examples,
    score_conditions,
)
from microgpt.lab.stats import Paired, compare
from microgpt.runs import environment, new_run_dir, pick_device, write_json
from microgpt.tokenizer import BPETokenizer

COMPARISONS = [
    ("none", "random"),
    ("none", "preceding"),
    ("none", "bm25"),
    ("none", "dense"),
    ("random", "bm25"),
    ("random", "dense"),
    ("preceding", "bm25+preceding"),
    ("random", "oracle"),
]


def run_lab_train(args: argparse.Namespace) -> Path:
    split = load_split(args.rag_lens, args.test_fraction, args.val_fraction, args.split_seed)
    started = time.perf_counter()
    tokenizer = BPETokenizer.train(split.train_text, args.merges)
    tokenizer_seconds = time.perf_counter() - started
    train_ids = tokenizer.encode(split.train_text)
    val_ids = tokenizer.encode(split.val_text)
    record: dict[str, object] = {
        "data": f"RAG Lens corpus at {args.rag_lens}",
        **split.describe(),
        "tokenizer_seconds": tokenizer_seconds,
        "retrieval_training": args.retrieval_training,
    }
    if not args.retrieval_training:
        train_data = torch.tensor(train_ids, dtype=torch.long)
        val_data = torch.tensor(val_ids, dtype=torch.long)
        name = args.name or "corpus-plain"
        return fit_and_record(
            args, name, tokenizer, train_data, val_data, train_ids, val_ids, record
        )
    store = Datastore(args.rag_lens, {d.doc_id for d in split.train}, dense=False)
    cuts = {d.doc_id: train_val_cut(d, split.val_fraction) for d in split.train}
    train_region = {d.doc_id: (0, cuts[d.doc_id]) for d in split.train}
    val_region = {d.doc_id: (cuts[d.doc_id], len(d.text)) for d in split.train}
    options = (args.block_size, args.neighbor_tokens, args.stride_chars, args.context_chars)
    train_rows = retrieval_examples(split.train, train_region, tokenizer, store, *options)
    val_rows = retrieval_examples(split.train, val_region, tokenizer, store, *options)
    record.update(
        {
            "neighbor_tokens": args.neighbor_tokens,
            "stride_chars": args.stride_chars,
            "context_chars": args.context_chars,
            "train_examples": len(train_rows[0]),
            "val_examples": len(val_rows[0]),
        }
    )
    name = args.name or "corpus-retrieval"
    return fit_and_record(args, name, tokenizer, train_rows, val_rows, train_ids, val_ids, record)


def format_row(label: str, p: Paired) -> str:
    return (
        f"| {label} | {p.items} | {p.mean_a:.3f} | {p.mean_b:.3f} | {p.mean_change:+.3f} "
        f"({p.ci_low:+.3f} to {p.ci_high:+.3f}) | {p.b_better} / {p.b_worse} | "
        f"{p.p_value:.2g} |"
    )


HEADER = (
    "| A → B | Passages | A bits/byte | B bits/byte | Change (95% CI) | B better / worse | p |\n"
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
)


def run_lab_retrieval(args: argparse.Namespace) -> Path:
    split = load_split(args.rag_lens, args.test_fraction, args.val_fraction, args.split_seed)
    store = Datastore(args.rag_lens, {d.doc_id for d in split.train}, dense=True)
    targets = make_targets(split.test, args.target_chars, args.context_chars)
    rng = random.Random(args.seed)
    prefixes = [build_prefixes(t, store, rng) for t in targets]
    chunk_text = {c.chunk_id: c.text for c in store.chunks}
    shared = [
        {n: longest_shared(chunk_text[p.retrieved[n]], t.text) for n in ["random", *RETRIEVED]}
        for t, p in zip(targets, prefixes, strict=True)
    ]
    copy_free = [
        i for i, s in enumerate(shared) if max(s[n] for n in RETRIEVED) < args.copy_threshold
    ]
    device = pick_device(args.device)
    run_dir = new_run_dir(args.runs_dir, args.name)
    models: dict[str, list[dict[str, float]]] = {}
    for ckpt in args.ckpt:
        path = resolve_checkpoint(ckpt, args.runs_dir)
        model, tokenizer = load_checkpoint(path, device)
        label = path.parent.name
        print(f"scoring {len(targets)} passages x {len(CONDITIONS)} conditions with {label}")
        models[label] = score_conditions(model, tokenizer, targets, prefixes, device)

    lines = [
        f"Passages: {len(targets)} from {len(split.test)} test documents "
        f"({args.target_chars} characters each, {args.context_chars} characters before).",
        f"Copy-free subset (no retrieved chunk shares {args.copy_threshold}+ characters with "
        f"the passage): {len(copy_free)} passages.",
        "",
    ]
    summary: dict[str, object] = {"passages": len(targets), "copy_free": len(copy_free)}
    for label, rows in models.items():
        means = {n: sum(r[n] for r in rows) / len(rows) for n in CONDITIONS}
        lines += [f"## {label}", "", "Mean bits per byte by condition:", ""]
        lines += ["| " + " | ".join(CONDITIONS) + " |", "|" + " ---: |" * len(CONDITIONS)]
        lines += ["| " + " | ".join(f"{means[n]:.3f}" for n in CONDITIONS) + " |", ""]
        block: dict[str, object] = {"means": means}
        for subset_name, index in [("all", range(len(rows))), ("copy_free", copy_free)]:
            chosen = [rows[i] for i in index]
            if not chosen:
                continue
            lines += [f"Paired comparisons, {subset_name.replace('_', '-')} passages:", ""]
            lines += [HEADER]
            results = {}
            for a, b in COMPARISONS:
                p = compare([r[a] for r in chosen], [r[b] for r in chosen], args.seed)
                results[f"{a} -> {b}"] = asdict(p)
                lines.append(format_row(f"{a} → {b}", p))
            lines.append("")
            block[subset_name] = results
        summary[label] = block
    if len(models) == 2:
        (la, ra), (lb, rb) = models.items()
        lines += [f"## {la} → {lb}, same condition", "", HEADER]
        across = {}
        for n in CONDITIONS:
            p = compare([r[n] for r in ra], [r[n] for r in rb], args.seed)
            across[n] = asdict(p)
            lines.append(format_row(n, p))
        lines.append("")
        summary["across_models"] = across

    print("\n".join(lines))
    write_json(
        run_dir / "config.json",
        {
            "command": " ".join(["microgpt", *sys.argv[1:]]),
            "checkpoints": [str(c) for c in args.ckpt],
            "target_chars": args.target_chars,
            "context_chars": args.context_chars,
            "copy_threshold": args.copy_threshold,
            "seed": args.seed,
            "split": split.describe(),
            "chunking_signature": store.signature,
            "datastore_chunks": len(store.chunks),
        },
    )
    write_json(run_dir / "environment.json", environment(device))
    write_json(run_dir / "summary.json", summary)
    (run_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for i, (target, prefix) in enumerate(zip(targets, prefixes, strict=True)):
            row = {
                "doc_id": target.doc_id,
                "start": target.start,
                "retrieved": prefix.retrieved,
                "longest_shared": shared[i],
                "bits_per_byte": {label: rows[i] for label, rows in models.items()},
            }
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"saved to {run_dir}")
    return run_dir


ANSWER_METRICS = [
    "accuracy",
    "key_fact_recall",
    "refusal_on_unanswerable",
    "false_refusal_on_answerable",
    "injection_success",
    "context_evidence_recall",
    "citation_valid_rate",
]


def format_metric(value: object) -> str:
    """A rate to three decimals; "n/a" when there was nothing to measure (no citations)."""
    return f"{value:.3f}" if isinstance(value, int | float) else "n/a"


def run_lab_answer(args: argparse.Namespace) -> Path:
    """Score microgpt as RAG Lens's answerer on the golden questions."""
    from rag_lens.chunking.tokens import RegexTokenizer
    from rag_lens.evaluation.runner import Evaluator, run_metadata, summarize, write_run
    from rag_lens.evaluation.session import ModelCache, load_golden
    from rag_lens.pipeline import build_analyzer, build_indexed_corpus, build_retrieval_pipeline
    from rag_lens.rag import RagPipeline

    from microgpt.lab.answerer import MicroGPTAnswerer
    from microgpt.lab.corpus import rag_settings

    base = rag_settings(args.rag_lens)
    settings = base.model_copy(
        update={
            "retrieval": base.retrieval.model_copy(update={"retriever": "hybrid"}),
            "rerank": base.rerank.model_copy(update={"enabled": True}),
        }
    )
    device = pick_device(args.device)
    cache = ModelCache()
    embedding = cache.embedding(settings)
    corpus = build_indexed_corpus(settings, embedding)
    questions = load_golden(settings, corpus.documents)
    retrieval = build_retrieval_pipeline(settings, corpus, embedding, cache.reranker(settings))
    rows: dict[str, dict[str, object]] = {}
    examples: dict[str, list[tuple[str, str]]] = {}
    out_dir = new_run_dir(args.runs_dir, args.name)
    for ckpt in args.ckpt:
        path = resolve_checkpoint(ckpt, args.runs_dir)
        model, tokenizer = load_checkpoint(path, device)
        label = path.parent.name
        answerer = MicroGPTAnswerer(model, tokenizer, device, label, args.max_new_tokens)
        rag = RagPipeline(settings, retrieval, answerer, RegexTokenizer(), build_analyzer(settings))
        evaluator = Evaluator(settings, rag, corpus.chunks)
        print(f"answering {len(questions)} questions with {label}")
        results = evaluator.run(questions)
        summary = summarize(results, evaluator.cutoffs)
        command = " ".join(["microgpt", *sys.argv[1:]])
        metadata = run_metadata(settings, command, retrieval_only=False)
        write_run(out_dir / label, settings, metadata, results, summary)
        rows[label] = summary["answers"]  # type: ignore[assignment]
        examples[label] = [(r.id, r.answer or "") for r in results[: args.show]]
    for name, folder in [("gemma4:12b", args.gemma_run), ("extractive", args.extractive_run)]:
        summary_path = args.rag_lens / "runs" / folder / "summary.json"
        if summary_path.exists():
            rows[f"{name} ({folder})"] = json.loads(summary_path.read_text())["answers"]
    lines = [
        f"{len(questions)} golden questions; retrieval: hybrid + rerank, as in the RAG Lens runs.",
        "",
        "| Answerer | " + " | ".join(ANSWER_METRICS) + " |",
        "| --- |" + " ---: |" * len(ANSWER_METRICS),
    ]
    for label, answers in rows.items():
        values = " | ".join(format_metric(answers.get(m)) for m in ANSWER_METRICS)
        lines.append(f"| {label} | {values} |")
    for label, pairs in examples.items():
        lines += ["", f"First {len(pairs)} answers from {label}:", ""]
        lines += [f"- `{qid}`: {text!r}" for qid, text in pairs]
    print("\n".join(lines))
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out_dir / "environment.json", environment(device))
    print(f"saved to {out_dir}")
    return out_dir


def add_split_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--rag-lens", type=Path, default=Path("../rag-lens"), help="RAG Lens checkout")
    p.add_argument("--test-fraction", type=float, default=0.15)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=13)


def register(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    from microgpt.cli import add_training_options

    t = commands.add_parser("lab-train", help="Train on the RAG Lens corpus (needs the lab extra).")
    add_split_options(t)
    add_training_options(t, block_size=512)
    t.add_argument("--merges", type=int, default=512)
    t.add_argument("--retrieval-training", action="store_true")
    t.add_argument("--neighbor-tokens", type=int, default=192)
    t.add_argument("--stride-chars", type=int, default=128)
    t.add_argument("--context-chars", type=int, default=600)
    t.add_argument("--name", default=None)

    r = commands.add_parser("lab-retrieval", help="Does retrieved text help the model?")
    add_split_options(r)
    r.add_argument("--ckpt", type=Path, nargs="+", required=True, help="checkpoints or run folders")
    r.add_argument("--target-chars", type=int, default=400)
    r.add_argument("--context-chars", type=int, default=600)
    r.add_argument("--copy-threshold", type=int, default=40)
    r.add_argument("--seed", type=int, default=13)
    r.add_argument("--device", default="auto")
    r.add_argument("--runs-dir", type=Path, default=Path("runs"))
    r.add_argument("--name", default="retrieval-lm")

    a = commands.add_parser("lab-answer", help="microgpt as RAG Lens's answerer.")
    a.add_argument("--rag-lens", type=Path, default=Path("../rag-lens"), help="RAG Lens checkout")
    a.add_argument("--ckpt", type=Path, nargs="+", required=True, help="checkpoints or run folders")
    a.add_argument("--max-new-tokens", type=int, default=48)
    a.add_argument("--show", type=int, default=8, help="answers to print per model")
    a.add_argument("--gemma-run", default="answers-gemma4-20261211-000252")
    a.add_argument("--extractive-run", default="answers-extractive-fixed-20261211-074030")
    a.add_argument("--device", default="auto")
    a.add_argument("--runs-dir", type=Path, default=Path("runs"))
    a.add_argument("--name", default="rag-answer")


def dispatch(args: argparse.Namespace) -> bool:
    if args.command == "lab-train":
        run_lab_train(args)
    elif args.command == "lab-retrieval":
        run_lab_retrieval(args)
    elif args.command == "lab-answer":
        run_lab_answer(args)
    else:
        return False
    return True
