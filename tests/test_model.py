"""Properties of the model that must hold whatever it was trained on."""

import math

import torch

from microgpt.model import GPT, Config, pick_next


def make_model(vocab: int = 50, block: int = 16) -> tuple[GPT, Config]:
    torch.manual_seed(0)
    cfg = Config(vocab_size=vocab, block_size=block, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    return GPT(cfg).eval(), cfg


def test_cannot_see_the_future() -> None:
    """Changing tokens at positions 8..15 must not change the predictions at positions 0..7."""
    model, cfg = make_model()
    a = torch.randint(0, cfg.vocab_size, (1, 16))
    b = a.clone()
    b[0, 8:] = (a[0, 8:] + 1) % cfg.vocab_size
    logits_a, _ = model(a)
    logits_b, _ = model(b)
    assert torch.allclose(logits_a[:, :8], logits_b[:, :8], atol=1e-5)
    assert not torch.allclose(logits_a[:, 8:], logits_b[:, 8:])


def test_starting_loss_is_about_ln_vocab_size() -> None:
    """An untrained model is close to guessing uniformly: loss is about ln(vocab_size)."""
    model, cfg = make_model()
    x = torch.randint(0, cfg.vocab_size, (8, 16))
    y = torch.randint(0, cfg.vocab_size, (8, 16))
    _, loss = model(x, y)
    assert loss is not None
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.3


def test_default_parameter_count_matches_the_readme() -> None:
    """3,208,960 parameters for the default settings and Shakespeare's 65 characters."""
    assert GPT(Config()).num_params() == 3_208_960


def test_input_and_output_share_one_table() -> None:
    model, _ = make_model()
    assert model.head.weight is model.tok_emb.weight


def test_generate_appends_the_requested_number_of_tokens() -> None:
    model, cfg = make_model()
    start = torch.zeros((2, 3), dtype=torch.long)
    out = model.generate(start, 20, temperature=1.0, top_k=5)
    assert out.shape == (2, 23)
    assert torch.equal(out[:, :3], start)
    assert int(out.max()) < cfg.vocab_size


def test_generate_runs_past_the_context_length() -> None:
    model, cfg = make_model(block=8)
    out = model.generate(torch.zeros((1, 1), dtype=torch.long), 3 * cfg.block_size, 0.0)
    assert out.shape == (1, 1 + 3 * cfg.block_size)


def test_temperature_zero_picks_the_best() -> None:
    logits = torch.tensor([[0.1, 2.0, -1.0], [3.0, 0.0, 0.0]])
    assert pick_next(logits, 0.0, None).tolist() == [[1], [0]]


def test_top_k_one_is_greedy_whatever_the_temperature() -> None:
    torch.manual_seed(0)
    logits = torch.tensor([[0.1, 2.0, 1.9]])
    picks = {int(pick_next(logits, 5.0, 1)) for _ in range(20)}
    assert picks == {1}
