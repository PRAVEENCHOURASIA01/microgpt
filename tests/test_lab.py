"""The lab's split, passages, scoring, training rows and statistics, without any downloads."""

import math
import random

import pytest
import torch
from rag_lens.chunking.models import Chunk
from rag_lens.ingest.models import Document, DocumentFormat

from microgpt.lab.corpus import DOC_SEPARATOR, CorpusSplit, split_documents
from microgpt.lab.retrieval_lm import (
    CONDITIONS,
    Target,
    build_prefixes,
    fit,
    longest_shared,
    make_targets,
    retrieval_examples,
    score_conditions,
    target_nats,
)
from microgpt.lab.stats import bootstrap_mean_ci, compare, sign_test
from microgpt.model import GPT, Config
from microgpt.tokenizer import BPETokenizer

CPU = torch.device("cpu")


def doc(doc_id: str, text: str) -> Document:
    return Document(
        doc_id=doc_id,
        source_path=doc_id,
        format=DocumentFormat.MARKDOWN,
        title=doc_id,
        text=text,
        content_hash="0",
        sections=(),
    )


def chunk(doc_id: str, index: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#{index}",
        doc_id=doc_id,
        strategy="test",
        index=index,
        text=text,
        start=0,
        end=len(text),
        token_count=len(text.split()),
        heading_path=(),
    )


class FakeStore:
    """BM25 stand-in: the chunk sharing the most words with the query, from an allowed document."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def bm25_top(self, query: str, exclude_doc: str | None = None) -> Chunk | None:
        words = set(query.split())
        allowed = [c for c in self.chunks if c.doc_id != exclude_doc]
        best = max(allowed, key=lambda c: len(words & set(c.text.split())))
        return best if words & set(best.text.split()) else None

    def dense_top(self, query: str, exclude_doc: str | None = None) -> Chunk:
        return self.chunks[-1]


def test_split_reaches_the_test_fraction_and_is_seeded() -> None:
    docs = [doc(f"d{i}", "x" * (10 * (i + 1))) for i in range(10)]
    train, test = split_documents(docs, 0.2, seed=13)
    assert sum(len(d.text) for d in test) >= 0.2 * 550
    assert {d.doc_id for d in train} | {d.doc_id for d in test} == {d.doc_id for d in docs}
    assert not {d.doc_id for d in train} & {d.doc_id for d in test}
    assert split_documents(docs, 0.2, seed=13) == (train, test)


def test_validation_is_the_tail_of_each_training_document() -> None:
    split = CorpusSplit([doc("a", "0123456789"), doc("b", "abcdefghij")], [], 0.2)
    assert split.train_text == "01234567" + DOC_SEPARATOR + "abcdefgh"
    assert split.val_text == "89" + DOC_SEPARATOR + "ij"


def test_targets_are_back_to_back_with_their_preceding_text() -> None:
    targets = make_targets([doc("a", "abcdefghijklmnop")], target_chars=4, context_chars=3)
    assert [(t.start, t.text, t.preceding) for t in targets] == [
        (3, "defg", "abc"),
        (7, "hijk", "efg"),
        (11, "lmno", "ijk"),
    ]


def test_retrieval_queries_never_use_the_target_except_the_oracle() -> None:
    store = FakeStore(
        [chunk("t", 0, "alpha beta"), chunk("t", 1, "gamma delta"), chunk("t", 2, "z")]
    )
    target = Target("x", 0, text="gamma delta", preceding="alpha")
    prefixes = build_prefixes(target, store, random.Random(0))  # type: ignore[arg-type]
    assert prefixes.retrieved["bm25"] == "t#0"
    assert prefixes.retrieved["oracle"] == "t#1"
    assert prefixes.texts["preceding"] == "alpha"
    assert prefixes.texts["bm25+preceding"] == "alpha beta" + DOC_SEPARATOR + "alpha"
    assert set(prefixes.texts) == set(CONDITIONS)


def test_fit_keeps_the_target_and_the_end_of_the_prefix() -> None:
    assert fit([1, 2, 3, 4], [8, 9], block=4) == [2, 3, 4, 8, 9]
    with pytest.raises(ValueError, match="does not fit"):
        fit([1], [1, 2, 3, 4, 5, 6], block=4)


def tiny(vocab: int = 300) -> GPT:
    torch.manual_seed(0)
    cfg = Config(vocab_size=vocab, block_size=16, n_layer=1, n_head=2, n_embd=16, dropout=0.0)
    return GPT(cfg).eval()


def test_target_nats_scores_only_the_target_and_ignores_padding() -> None:
    model = tiny(20)
    ids = [3, 4, 5, 6, 7, 8]
    logits, _ = model(torch.tensor([ids[:-1]]))
    logp = torch.log_softmax(logits[0], dim=-1)
    expected = -(logp[3, 7] + logp[4, 8]).item()
    got = target_nats(model, [(ids, 2), ([1, 2], 1)], CPU)
    assert got[0] == pytest.approx(expected, abs=1e-5)
    first, _ = model(torch.tensor([[1]]))
    assert got[1] == pytest.approx(-torch.log_softmax(first[0, 0], -1)[2].item(), abs=1e-5)


def test_score_conditions_gives_bits_per_byte_per_condition() -> None:
    model = tiny(256)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    tok = BPETokenizer([])
    store = FakeStore([chunk("t", 0, "a b"), chunk("t", 1, "c d")])
    target = Target("x", 0, text="b c", preceding="a")
    prefixes = [build_prefixes(target, store, random.Random(0))]  # type: ignore[arg-type]
    (row,) = score_conditions(model, tok, [target], prefixes, CPU)
    assert row == pytest.approx(dict.fromkeys(CONDITIONS, 8.0))


def test_retrieval_rows_score_only_the_document_text() -> None:
    tok = BPETokenizer([])
    store = FakeStore([chunk("other", 0, "red fox"), chunk("self", 0, "red fox jumps")])
    d = doc("self", "the red fox ran far")
    region = {"self": (8, 19)}
    x, y = retrieval_examples([d], region, tok, store, 16, 4, 100, 8, min_chars=1)  # type: ignore[arg-type]
    assert x.shape == y.shape == (1, 16)
    head = list(b"red ") + list(DOC_SEPARATOR.encode())
    assert x[0, : len(head)].tolist() == head
    scored = [int(v) for v in y[0] if v >= 0]
    assert bytes(scored) == b"fox ran far"[: len(scored)]
    assert all(int(v) == -1 for v in y[0, : len(head) - 1])


def test_longest_shared() -> None:
    assert longest_shared("the quick brown fox", "a quick brown dog") == len(" quick brown ")


def test_sign_test_by_hand() -> None:
    assert sign_test(13, 1) == pytest.approx(2 * 15 / 2**14)
    assert sign_test(4, 0) == pytest.approx(0.125)
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 5) == 1.0


def test_bootstrap_and_compare() -> None:
    lo, hi = bootstrap_mean_ci([1.0] * 20)
    assert lo == hi == 1.0
    p = compare([3.0, 3.0, 3.0, 3.0], [2.0, 2.5, 3.5, 2.0])
    assert p.mean_change == pytest.approx(-0.5)
    assert (p.b_better, p.b_worse) == (3, 1)
    assert p.ci_low <= p.mean_change <= p.ci_high
    assert math.isclose(p.p_value, sign_test(3, 1))
    with pytest.raises(ValueError, match="equally long"):
        compare([1.0], [1.0, 2.0])


def test_answerer_prompt_fits_and_ends_with_the_question() -> None:
    from rag_lens.context.builder import BuiltContext, ContextChunk

    from microgpt.lab.answerer import MicroGPTAnswerer

    torch.manual_seed(0)
    cfg = Config(vocab_size=256, block_size=64, n_layer=1, n_head=2, n_embd=16, dropout=0.0)
    model = GPT(cfg).eval()
    items = [
        ContextChunk(label=f"C{i}", chunk=chunk("d", i, text), retrieval_rank=i, tokens=3)
        for i, text in enumerate(["first chunk", "second chunk", "x" * 200], start=1)
    ]
    context = BuiltContext(chunks=items, dropped=[], token_count=9, budget=100, order="rank")
    answerer = MicroGPTAnswerer(model, BPETokenizer([]), CPU, "t", max_new_tokens=8)
    prompt = answerer.build_prompt("Why?", context)
    room = 64 - 8 - len("Question: Why?\nAnswer:")  # 34 bytes: the third chunk is too long
    assert prompt == "first chunk\n\nsecond chunk\n\nQuestion: Why?\nAnswer:"
    assert len(prompt.encode()) - len("Question: Why?\nAnswer:") <= room
    result, sent = answerer.answer("Why?", context)
    assert sent is not None
    assert sent.user == prompt
    assert result.prompt_tokens == len(prompt.encode())
    assert "\n" not in result.text
    assert result.model == "microgpt:t"
