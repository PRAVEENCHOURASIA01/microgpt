"""BPE, bits per byte, n-gram baselines and the KV cache, checked against hand-worked values."""

import math

import pytest
import torch

from microgpt.evaluate import NgramModel, choose_k, score_text, token_nats
from microgpt.model import GPT, Config, LayerCache
from microgpt.tokenizer import (
    BPETokenizer,
    CharTokenizer,
    merge_word,
    split_pieces,
    tokenizer_from_dict,
)

CPU = torch.device("cpu")
AWKWARD = "Hello,  world!\n\n  tabs\there's 42 cafés — naïve ünïcode 🙂 x\n"


def test_pieces_cover_the_text_exactly() -> None:
    assert "".join(split_pieces(AWKWARD)) == AWKWARD
    assert split_pieces("the cat's  mat") == ["the", " cat", "'s", " ", " mat"]


def test_merge_word_is_left_to_right_and_non_overlapping() -> None:
    assert merge_word((1, 1, 1), (1, 1), 9) == (9, 1)
    assert merge_word((1, 2, 3, 1, 2), (1, 2), 7) == (7, 3, 7)


def test_bpe_merges_by_hand() -> None:
    """'aaab aab' : pieces 'aaab' and ' aab'. Pair counts: (a,a)=3, (a,b)=2, ...

    Merge 1 is (a,a) -> 256. Then 'aaab' becomes [256, a, b] and ' aab' becomes [' ', 256, b];
    (256, b) occurs once, (a, b) once, (256, a) once, (' ', 256) once: a four-way tie of 1,
    and pairs seen fewer than twice are never merged, so training stops after one merge.
    """
    a, b = ord("a"), ord("b")
    tok = BPETokenizer.train("aaab aab", 10)
    assert tok.merges == [(a, a)]
    assert tok.encode("aaab") == [256, a, b]
    assert tok.vocab_size == 257


def test_bpe_round_trip_and_unseen_text() -> None:
    tok = BPETokenizer.train("the cat sat on the mat. the cat ate. " * 20, 30)
    assert len(tok.merges) < 30  # stops early: every word has become a single token
    assert all(len(tok.encode(word)) == 1 for word in ["the", " cat", " sat", " mat", "."])
    for text in [AWKWARD, "the cat", "zebra quokka"]:
        assert tok.decode(tok.encode(text)) == text
    assert len(tok.encode("the cat sat")) < len(b"the cat sat")
    again = tokenizer_from_dict(tok.to_dict())
    assert again.encode(AWKWARD) == tok.encode(AWKWARD)


def test_bpe_training_is_deterministic() -> None:
    text = "abab cdcd abcd " * 10
    assert BPETokenizer.train(text, 8).merges == BPETokenizer.train(text, 8).merges


def test_zero_merges_is_a_byte_tokenizer() -> None:
    tok = BPETokenizer([])
    assert tok.encode("é") == [0xC3, 0xA9]
    assert tok.byte_length(tok.encode(AWKWARD)) == len(AWKWARD.encode("utf-8"))


def test_byte_length_counts_utf8_bytes() -> None:
    char = CharTokenizer.train("aé")
    assert char.byte_length(char.encode("aéé")) == 5


def tiny(block: int = 8, vocab: int = 11) -> GPT:
    torch.manual_seed(0)
    cfg = Config(vocab_size=vocab, block_size=block, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    return GPT(cfg).eval()


def direct_nats(model: GPT, ids: list[int]) -> list[float]:
    """Reference: score position p from exactly the last block_size tokens before it."""
    out = []
    for p in range(1, len(ids)):
        context = ids[max(0, p - model.cfg.block_size) : p]
        logits, _ = model(torch.tensor([context]))
        out.append(-torch.log_softmax(logits[0, -1], dim=-1)[ids[p]].item())
    return out


def test_sliding_window_with_stride_one_equals_full_context() -> None:
    model = tiny()
    ids = torch.randint(0, 11, (30,), generator=torch.Generator().manual_seed(1)).tolist()
    assert token_nats(model, ids, CPU, stride=1) == pytest.approx(direct_nats(model, ids), abs=1e-4)


def test_every_token_is_scored_once_whatever_the_stride() -> None:
    model = tiny()
    ids = list(range(11)) * 3
    for stride in [1, 3, 4, 8, 50]:
        assert len(token_nats(model, ids, CPU, stride=stride)) == len(ids) - 1
    short = token_nats(model, ids[:5], CPU)
    assert short == pytest.approx(direct_nats(model, ids[:5]), abs=1e-4)


def test_bits_per_byte_of_a_uniform_model_over_bytes() -> None:
    """A model with all-zero weights is uniform over 256 ids: exactly 8 bits per byte."""
    model = tiny(vocab=256)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    ids = list(b"some bytes of text")
    score = score_text(model, ids, len(ids) - 1, CPU)
    assert score.bits_per_byte == pytest.approx(8.0, abs=1e-5)
    assert score.loss == pytest.approx(math.log(256), abs=1e-5)


def test_ngram_probabilities_by_hand() -> None:
    """ids 0 1 0 1 0 2, vocab 3: unigram counts 3, 2, 1; total 6."""
    ids = [0, 1, 0, 1, 0, 2]
    uni = NgramModel(ids, 3, 1)
    assert uni.prob(0, 0) == pytest.approx(4 / 9)
    bi = NgramModel(ids, 3, 2, k=1.0)
    assert bi.prob(0, 1) == pytest.approx((2 + 1 * 3 / 9) / (3 + 1))
    assert bi.prob(2, 0) == pytest.approx(4 / 9)
    total = sum(bi.prob(1, t) for t in range(3))
    assert total == pytest.approx(1.0)
    assert bi.nats([0, 1]) == pytest.approx(-math.log(bi.prob(0, 1)))
    with pytest.raises(ValueError, match="order"):
        NgramModel(ids, 3, 3)


def test_choose_k_uses_only_the_training_text() -> None:
    ids = [0, 1] * 50
    assert choose_k(ids, 2, [0.01, 100.0]) == 0.01


def test_cache_gives_the_same_logits_as_a_full_pass() -> None:
    model = tiny()
    ids = torch.tensor([[1, 5, 2, 7, 3, 3]])
    full, _ = model(ids)
    cache = [LayerCache() for _ in model.blocks]
    first, _ = model(ids[:, :4], cache=cache)
    rest = [model(ids[:, i : i + 1], cache=cache)[0] for i in range(4, 6)]
    stepwise = torch.cat([first, *rest], dim=1)
    assert torch.allclose(full, stepwise, atol=1e-5)
    assert cache[0].length == 6


def test_cached_generation_matches_uncached_beyond_the_context() -> None:
    model = tiny(block=8)
    start = torch.tensor([[3, 1]])
    with_cache = model.generate(start, 30, temperature=0.0, use_cache=True)
    without = model.generate(start, 30, temperature=0.0, use_cache=False)
    assert torch.equal(with_cache, without)
    torch.manual_seed(5)
    sampled = model.generate(start, 30, temperature=1.0, use_cache=True)
    torch.manual_seed(5)
    assert torch.equal(sampled, model.generate(start, 30, temperature=1.0, use_cache=False))
