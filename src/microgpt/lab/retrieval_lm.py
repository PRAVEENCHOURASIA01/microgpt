"""
Does retrieved text help a tiny model predict text it has never seen?

For every passage of the test documents, the model predicts the passage after different
prefixes, and we measure its surprise on the passage alone (bits per byte, lower is better):

    none              only a document separator: the passage starts cold
    random            a random chunk of the training documents
    preceding         the text that really comes before the passage in its document
    bm25, dense       the training chunk that RAG Lens's BM25 or dense search finds for the
                      preceding text (never for the passage itself)
    bm25+preceding    the BM25 chunk, then the preceding text
    oracle            the BM25 chunk found by searching with the passage itself. This leaks the
                      answer into the query, so it is an upper bound, not a method.

The passage is tokenized on its own, so exactly the same tokens are scored in every condition.
"""

import difflib
import math
import random
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from rag_lens.ingest.models import Document

from microgpt.lab.corpus import DOC_SEPARATOR
from microgpt.lab.datastore import Datastore
from microgpt.model import GPT
from microgpt.tokenizer import Tokenizer
from microgpt.training import Examples

CONDITIONS = ["none", "random", "preceding", "bm25", "dense", "bm25+preceding", "oracle"]
RETRIEVED = ["bm25", "dense", "bm25+preceding", "oracle"]


@dataclass
class Target:
    doc_id: str
    start: int
    text: str
    preceding: str


def make_targets(docs: list[Document], target_chars: int, context_chars: int) -> list[Target]:
    """Back-to-back passages of every test document, each with the text right before it."""
    targets = []
    for doc in docs:
        p = context_chars
        while p + target_chars <= len(doc.text):
            text = doc.text[p : p + target_chars]
            targets.append(Target(doc.doc_id, p, text, doc.text[p - context_chars : p]))
            p += target_chars
    return targets


@dataclass
class Prefixes:
    texts: dict[str, str]
    retrieved: dict[str, str] = field(default_factory=dict)  # condition -> chunk id


def build_prefixes(target: Target, store: Datastore, rng: random.Random) -> Prefixes:
    random_chunk = rng.choice(store.chunks)
    bm25 = store.bm25_top(target.preceding) or random_chunk
    dense = store.dense_top(target.preceding)
    oracle = store.bm25_top(target.text) or random_chunk
    texts = {
        "none": DOC_SEPARATOR,
        "random": random_chunk.text + DOC_SEPARATOR,
        "preceding": target.preceding,
        "bm25": bm25.text + DOC_SEPARATOR,
        "dense": dense.text + DOC_SEPARATOR,
        "bm25+preceding": bm25.text + DOC_SEPARATOR + target.preceding,
        "oracle": oracle.text + DOC_SEPARATOR,
    }
    retrieved = {
        "random": random_chunk.chunk_id,
        "bm25": bm25.chunk_id,
        "dense": dense.chunk_id,
        "bm25+preceding": bm25.chunk_id,
        "oracle": oracle.chunk_id,
    }
    return Prefixes(texts, retrieved)


def fit(prefix_ids: list[int], target_ids: list[int], block: int) -> list[int]:
    """Keep the whole target and as much of the end of the prefix as fits in the context."""
    room = block + 1 - len(target_ids)
    if room < 1:
        raise ValueError("the target alone does not fit in the context")
    return prefix_ids[-room:] + target_ids


@torch.no_grad()
def target_nats(
    model: GPT, sequences: list[tuple[list[int], int]], device: torch.device, batch: int = 32
) -> list[float]:
    """Total -ln p of the last ``n`` tokens of each sequence, given everything before them."""
    model.eval()
    out: list[float] = []
    for i in range(0, len(sequences), batch):
        group = sequences[i : i + batch]
        width = max(len(ids) for ids, _ in group) - 1
        x = torch.zeros((len(group), width), dtype=torch.long)
        y = torch.full((len(group), width), -1, dtype=torch.long)
        for r, (ids, n) in enumerate(group):
            x[r, : len(ids) - 1] = torch.tensor(ids[:-1])
            y[r, len(ids) - 1 - n : len(ids) - 1] = torch.tensor(ids[-n:])
        logits, _ = model(x.to(device))
        nll = F.cross_entropy(
            logits.float().transpose(1, 2), y.to(device), ignore_index=-1, reduction="none"
        )
        out.extend(nll.sum(dim=1).cpu().tolist())
    return out


def longest_shared(a: str, b: str) -> int:
    """Length of the longest stretch of characters that ``a`` and ``b`` have in common."""
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return matcher.find_longest_match(0, len(a), 0, len(b)).size


def score_conditions(
    model: GPT,
    tokenizer: Tokenizer,
    targets: list[Target],
    prefixes: list[Prefixes],
    device: torch.device,
) -> list[dict[str, float]]:
    """Bits per byte of every target under every condition."""
    block = model.cfg.block_size
    sequences: list[tuple[list[int], int]] = []
    for target, prefix in zip(targets, prefixes, strict=True):
        target_ids = tokenizer.encode(target.text)
        for name in CONDITIONS:
            ids = fit(tokenizer.encode(prefix.texts[name]), target_ids, block)
            sequences.append((ids, len(target_ids)))
    nats = target_nats(model, sequences, device)
    rows = []
    for t, target in enumerate(targets):
        nbytes = len(target.text.encode("utf-8"))
        values = nats[t * len(CONDITIONS) : (t + 1) * len(CONDITIONS)]
        rows.append({n: v / math.log(2) / nbytes for n, v in zip(CONDITIONS, values, strict=True)})
    return rows


def retrieval_examples(
    docs: list[Document],
    region: dict[str, tuple[int, int]],
    tokenizer: Tokenizer,
    store: Datastore,
    block: int,
    neighbor_tokens: int,
    stride_chars: int,
    context_chars: int,
    min_chars: int = 64,
) -> Examples:
    """Training rows for the retrieval-trained model: a retrieved chunk, a separator, then
    document text. Only the document text is scored (targets inside the chunk are -1), so the
    model is rewarded for using the chunk, never for predicting it.

    The chunk is BM25's best match for the text before the window, from another document.
    ``region`` limits each document to the part this split may train on; a window starts
    every ``stride_chars`` characters while at least ``min_chars`` of the region remain.
    """
    sep = tokenizer.encode(DOC_SEPARATOR)
    xs, ys = [], []
    for doc in docs:
        a, b = region[doc.doc_id]
        for p in range(a, max(a, b - min_chars), stride_chars):
            query = doc.text[max(0, p - context_chars) : p] or doc.title
            chunk = store.bm25_top(query, exclude_doc=doc.doc_id)
            neighbor = tokenizer.encode(chunk.text)[:neighbor_tokens] if chunk else []
            head = neighbor + sep
            body = tokenizer.encode(doc.text[p:b])[: block + 1 - len(head)]
            seq = head + body
            x = torch.zeros(block, dtype=torch.long)
            y = torch.full((block,), -1, dtype=torch.long)
            x[: len(seq) - 1] = torch.tensor(seq[:-1])
            y[len(head) - 1 : len(seq) - 1] = torch.tensor(seq[len(head) :])
            xs.append(x)
            ys.append(y)
    if not xs:
        raise ValueError("no training rows: every region is shorter than min_chars")
    return torch.stack(xs), torch.stack(ys)
