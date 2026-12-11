"""
Tokenizers turn text into integer ids and back.

Every tokenizer can describe itself as a small dictionary, which is stored in the checkpoint,
so a saved model always comes with the exact tokenizer it was trained with.

Two kinds:
    char  one id per distinct character (the original microgpt tokenizer)
    bpe   byte-level Byte Pair Encoding, written out below. With 0 merges it is a plain
          byte tokenizer: 256 ids, one per byte, and no text is ever "unknown".
"""

import itertools
import re
from collections import Counter
from typing import Any, Protocol


class Tokenizer(Protocol):
    @property
    def kind(self) -> str: ...

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...

    def byte_length(self, ids: list[int]) -> int: ...

    def to_dict(self) -> dict[str, Any]: ...


class UnknownCharacterError(ValueError):
    """The text contains a character the tokenizer never saw in training."""


class CharTokenizer:
    """One id per distinct character of the training text (the original microgpt tokenizer)."""

    kind = "char"

    def __init__(self, chars: list[str]) -> None:
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}  # character -> integer id
        self.sizes = [len(c.encode("utf-8")) for c in chars]

    @classmethod
    def train(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))  # the vocabulary: every distinct character

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        unknown = sorted({c for c in text if c not in self.stoi})
        if unknown:
            raise UnknownCharacterError(f"characters not in the training text: {unknown}")
        return [self.stoi[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)

    def byte_length(self, ids: list[int]) -> int:
        return sum(self.sizes[i] for i in ids)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "chars": self.chars}


# Text is first cut into word-like pieces, and merges never cross a piece boundary, so a
# token never glues the end of one word to the start of the next. The pieces: common English
# contractions, an optional space followed by letters, digits or other symbols, then runs of
# spaces. Together they cover every character, so joining the pieces gives back the text.
PIECE = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")

Pair = tuple[int, int]


def split_pieces(text: str) -> list[str]:
    return PIECE.findall(text)


def merge_word(word: tuple[int, ...], pair: Pair, new_id: int) -> tuple[int, ...]:
    """Replace every non-overlapping occurrence of ``pair`` in ``word``, left to right."""
    out: list[int] = []
    i = 0
    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def pair_counts(word: tuple[int, ...]) -> Counter[Pair]:
    return Counter(itertools.pairwise(word))


class BPETokenizer:
    """Byte-level BPE: start from the 256 byte values, repeatedly merge the most frequent pair."""

    kind = "bpe"

    def __init__(self, merges: list[Pair]) -> None:
        self.merges = merges
        self.ranks = {pair: 256 + i for i, pair in enumerate(merges)}  # pair -> new token id
        self.pieces: list[bytes] = [bytes([b]) for b in range(256)]
        for a, b in merges:
            self.pieces.append(self.pieces[a] + self.pieces[b])
        self.cache: dict[str, list[int]] = {}

    @classmethod
    def train(cls, text: str, num_merges: int) -> "BPETokenizer":
        """Learn ``num_merges`` merges. Ties go to the smallest pair, so training is deterministic.

        Instead of rescanning the whole text after every merge, keep the count of every pair
        and the list of words that contain it, and update only the words a merge touches.
        """
        freq = Counter(split_pieces(text))
        words = [tuple(piece.encode("utf-8")) for piece in freq]
        weights = list(freq.values())
        counts: Counter[Pair] = Counter()
        where: dict[Pair, set[int]] = {}
        for w, (word, weight) in enumerate(zip(words, weights, strict=True)):
            for pair, n in pair_counts(word).items():
                counts[pair] += n * weight
                where.setdefault(pair, set()).add(w)
        merges: list[Pair] = []
        for _ in range(num_merges):
            if not counts:
                break
            best = min(counts, key=lambda p: (-counts[p], p))
            if counts[best] < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best)
            for w in where.pop(best, set()):
                old = words[w]
                new = merge_word(old, best, new_id)
                for pair, n in pair_counts(old).items():
                    counts[pair] -= n * weights[w]
                    if counts[pair] <= 0:
                        del counts[pair]
                for pair, n in pair_counts(new).items():
                    counts[pair] += n * weights[w]
                    where.setdefault(pair, set()).add(w)
                words[w] = new
        return cls(merges)

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    def encode_piece(self, piece: str) -> list[int]:
        """Apply the learned merges in the order they were learned (lowest rank first)."""
        cached = self.cache.get(piece)
        if cached is not None:
            return cached
        word = tuple(piece.encode("utf-8"))
        while len(word) > 1:
            candidates = [p for p in itertools.pairwise(word) if p in self.ranks]
            if not candidates:
                break
            pair = min(candidates, key=self.ranks.__getitem__)
            word = merge_word(word, pair, self.ranks[pair])
        ids = list(word)
        self.cache[piece] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        return [i for piece in split_pieces(text) for i in self.encode_piece(piece)]

    def decode(self, ids: list[int]) -> str:
        # a sampled sequence can stop in the middle of a multi-byte character
        return b"".join(self.pieces[i] for i in ids).decode("utf-8", errors="replace")

    def byte_length(self, ids: list[int]) -> int:
        return sum(len(self.pieces[i]) for i in ids)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "merges": [list(pair) for pair in self.merges]}


def tokenizer_from_dict(data: dict[str, Any]) -> Tokenizer:
    """Rebuild a tokenizer from what ``to_dict`` stored."""
    if data["kind"] == "char":
        return CharTokenizer(list(data["chars"]))
    if data["kind"] == "bpe":
        return BPETokenizer([(int(a), int(b)) for a, b in data["merges"]])
    raise ValueError(f"unknown tokenizer kind: {data['kind']}")
