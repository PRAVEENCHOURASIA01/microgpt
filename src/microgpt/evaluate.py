"""
Scoring a language model on held-out text.

Loss per token depends on the tokenizer: a BPE token covers several bytes, so its loss is
naturally higher than a character's. Bits per byte divides the total surprise by the number
of bytes instead, so models with different tokenizers can be compared on the same text:

    bits per byte = (sum of -ln p(token) over the text) / ln(2) / (number of bytes)

A model that knew nothing would need 8 bits per byte.
"""

import itertools
import math
from collections import Counter
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from microgpt.model import GPT


@dataclass
class Score:
    nats: float  # total -ln p over every predicted token
    tokens: int  # how many tokens were predicted
    bytes: int  # how many bytes those tokens cover

    @property
    def loss(self) -> float:
        """Average loss per token, the number the training loop prints."""
        return self.nats / max(self.tokens, 1)

    @property
    def bits_per_byte(self) -> float:
        return self.nats / math.log(2) / max(self.bytes, 1)


@torch.no_grad()
def token_nats(
    model: GPT, ids: list[int], device: torch.device, stride: int | None = None, batch: int = 16
) -> list[float]:
    """-ln p of every token after the first, given up to ``block_size`` tokens before it.

    A sliding window: each window is ``block_size`` long and moves ``stride`` tokens, and only
    the tokens not already scored are counted, so every token after the first ``stride`` has at
    least ``block_size - stride`` tokens of context. Smaller strides cost more and score better.
    """
    block = model.cfg.block_size
    stride = min(stride or block // 2, block)
    was_training = model.training
    model.eval()
    windows: list[tuple[int, int]] = []  # (window start, first position to score)
    end = min(block + 1, len(ids))  # a window of block + 1 tokens gives block predictions
    windows.append((0, 1))
    while end < len(ids):
        new_end = min(end + stride, len(ids))
        windows.append((max(0, new_end - block - 1), end))
        end = new_end
    out = [0.0] * len(ids)
    for i in range(0, len(windows), batch):
        group = windows[i : i + batch]
        rows = [ids[s : min(s + block + 1, len(ids))] for s, _ in group]
        width = max(len(r) for r in rows)
        x = torch.zeros((len(rows), width - 1), dtype=torch.long)
        y = torch.full((len(rows), width - 1), -1, dtype=torch.long)
        for r, row in enumerate(rows):
            x[r, : len(row) - 1] = torch.tensor(row[:-1])
            y[r, : len(row) - 1] = torch.tensor(row[1:])
        logits, _ = model(x.to(device))
        nll = F.cross_entropy(
            logits.float().transpose(1, 2), y.to(device), ignore_index=-1, reduction="none"
        ).cpu()
        for r, (s, first) in enumerate(group):
            for pos in range(first, s + len(rows[r])):
                out[pos] = float(nll[r, pos - s - 1])
    model.train(was_training)
    return out[1:]


def score_text(
    model: GPT, ids: list[int], byte_length: int, device: torch.device, stride: int | None = None
) -> Score:
    """Score every token after the first; ``byte_length`` is the bytes of those tokens."""
    nats = token_nats(model, ids, device, stride)
    return Score(sum(nats), len(nats), byte_length)


class NgramModel:
    """Unigram or bigram counts with additive smoothing towards the unigram distribution.

    p(t | prev) = (count(prev, t) + k * p_unigram(t)) / (count(prev) + k)

    The unigram itself is add-one smoothed, so no token ever gets probability 0. ``k`` decides
    how much a bigram trusts its own counts; it is chosen on the end of the training text,
    never on the validation text.
    """

    def __init__(self, ids: list[int], vocab_size: int, order: int, k: float = 1.0) -> None:
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        self.order, self.k, self.vocab_size = order, k, vocab_size
        self.unigram = Counter(ids)
        self.total = len(ids)
        self.bigram = Counter(itertools.pairwise(ids))
        self.context = Counter(ids[:-1])

    def p_unigram(self, t: int) -> float:
        return (self.unigram[t] + 1) / (self.total + self.vocab_size)

    def prob(self, prev: int, t: int) -> float:
        if self.order == 1:
            return self.p_unigram(t)
        return (self.bigram[(prev, t)] + self.k * self.p_unigram(t)) / (self.context[prev] + self.k)

    def nats(self, ids: list[int]) -> float:
        """Total -ln p of every token after the first."""
        return -sum(math.log(self.prob(a, b)) for a, b in itertools.pairwise(ids))


def choose_k(train_ids: list[int], vocab_size: int, candidates: list[float]) -> float:
    """Pick the bigram smoothing on the last 10% of the training text, fitted on the rest."""
    n = int(0.9 * len(train_ids))
    fit, dev = train_ids[:n], train_ids[n:]
    return min(candidates, key=lambda k: NgramModel(fit, vocab_size, 2, k).nats(dev))
