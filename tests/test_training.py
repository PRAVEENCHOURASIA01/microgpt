"""Data, training loop, checkpoints and the command line, on tiny CPU models."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from microgpt.checkpoint import load_checkpoint, save_checkpoint
from microgpt.cli import main
from microgpt.data import get_batch, split_text
from microgpt.model import GPT, Config
from microgpt.tokenizer import CharTokenizer, UnknownCharacterError, tokenizer_from_dict
from microgpt.training import TrainConfig, lr_at, train

CPU = torch.device("cpu")


def tiny(vocab: int, block: int = 16) -> GPT:
    torch.manual_seed(0)
    return GPT(Config(vocab_size=vocab, block_size=block, n_layer=1, n_head=2, n_embd=32))


def test_char_tokenizer_round_trip_and_unknown_characters() -> None:
    tok = CharTokenizer.train("hello world")
    assert tok.vocab_size == 8
    assert tok.decode(tok.encode("low hello")) == "low hello"
    with pytest.raises(UnknownCharacterError):
        tok.encode("xyz")
    again = tokenizer_from_dict(tok.to_dict())
    assert again.encode("hello") == tok.encode("hello")


def test_split_holds_out_the_end() -> None:
    assert split_text("abcdefghij", 0.2) == ("abcdefgh", "ij")


def test_targets_are_inputs_shifted_by_one() -> None:
    data = torch.arange(50)
    x, y = get_batch(data, 4, 8, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert torch.equal(y, x + 1)


def test_batch_needs_enough_data() -> None:
    with pytest.raises(ValueError, match="need more than"):
        get_batch(torch.arange(9), 2, 8)


def test_learning_rate_schedule() -> None:
    tc = TrainConfig(steps=1000, lr=1.0, warmup=100, min_lr_fraction=0.1)
    assert lr_at(0, tc) == pytest.approx(0.01)
    assert lr_at(99, tc) == pytest.approx(1.0)
    assert lr_at(100, tc) == pytest.approx(1.0)
    assert lr_at(550, tc) == pytest.approx(0.55)
    assert lr_at(1000, tc) == pytest.approx(0.1)


def test_training_learns_a_repeating_pattern() -> None:
    """'abcd' repeated is fully predictable: the loss must fall far below uniform guessing."""
    tok = CharTokenizer.train("abcd")
    ids = torch.tensor(tok.encode("abcd" * 200))
    model = tiny(tok.vocab_size)
    tc = TrainConfig(steps=150, batch_size=8, lr=3e-3, warmup=10, eval_every=50, eval_batches=2)
    best: list[int] = []
    result = train(model, ids, ids, tc, CPU, lambda step, _: best.append(step), log=lambda _: None)
    assert result.history[0]["val"] > math.log(4) - 0.2
    assert result.best_val < 0.1
    assert best[-1] == result.best_step
    assert [h["step"] for h in result.history] == [0, 50, 100, 150]


def test_checkpoint_round_trip_gives_identical_predictions(tmp_path: Path) -> None:
    tok = CharTokenizer.train("abcdef")
    model = tiny(tok.vocab_size).eval()
    save_checkpoint(tmp_path / "c.pt", model, tok)
    loaded, loaded_tok = load_checkpoint(tmp_path / "c.pt")
    x = torch.tensor([tok.encode("abcfed")])
    assert torch.equal(model(x)[0], loaded(x)[0])
    assert loaded_tok.to_dict() == tok.to_dict()


def test_loads_the_original_checkpoint_format(tmp_path: Path) -> None:
    """Version 1 saved {'model', 'config', 'chars'}; those files must still load."""
    model = tiny(3)
    payload = {"model": model.state_dict(), "config": asdict(model.cfg), "chars": ["a", "b", "c"]}
    torch.save(payload, tmp_path / "old.pt")
    _, tok = load_checkpoint(tmp_path / "old.pt")
    assert tok.decode([2, 0]) == "ca"


def test_command_line_train_then_sample(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "text.txt"
    data.write_text("to be or not to be, that is the question. " * 40, encoding="utf-8")
    runs = tmp_path / "runs"
    common = ["--device", "cpu", "--runs-dir", str(runs)]
    size = ["--block-size", "16", "--n-layer", "1", "--n-head", "2", "--n-embd", "16"]
    steps = ["--steps", "20", "--batch-size", "4", "--eval-every", "10", "--eval-batches", "2"]
    main(["train", "--data", str(data), *size, *steps, "--warmup", "5", *common])
    (run_dir,) = runs.iterdir()
    for name in ["config.json", "environment.json", "history.json", "summary.json"]:
        assert (run_dir / name).exists()
    config = json.loads((run_dir / "config.json").read_text())
    assert config["tokenizer"] == "char"
    assert config["train_tokens"] + config["val_tokens"] == config["tokens"]
    summary = json.loads((run_dir / "summary.json").read_text())
    assert 0 < summary["val_bits_per_byte"] < 8
    assert summary["bigram_bits_per_byte"] < summary["unigram_bits_per_byte"]
    capsys.readouterr()
    main(["sample", "--prompt", "to be", "--tokens", "10", *common])
    assert capsys.readouterr().out.startswith("to be")
    main(["eval", "--data", str(data), *common])
    assert "bits per byte" in capsys.readouterr().out
    main(["bench-cache", "--tokens", "8", "20", "--repeats", "1", *common])
    assert "identical output: True" in capsys.readouterr().out


def test_bpe_training_run(tmp_path: Path) -> None:
    data = tmp_path / "text.txt"
    data.write_text("the cat sat on the mat and the dog sat on the log. " * 60, encoding="utf-8")
    runs = tmp_path / "runs"
    size = ["--block-size", "16", "--n-layer", "1", "--n-head", "2", "--n-embd", "16"]
    steps = ["--steps", "10", "--batch-size", "4", "--eval-every", "5", "--eval-batches", "1"]
    tokenizer = ["--tokenizer", "bpe", "--merges", "20"]
    common = ["--warmup", "2", "--device", "cpu", "--runs-dir", str(runs)]
    main(["train", "--data", str(data), *tokenizer, *size, *steps, *common])
    (run_dir,) = runs.iterdir()
    config = json.loads((run_dir / "config.json").read_text())
    assert config["tokenizer"] == "bpe"
    assert config["tokenizer_vocab"] == 276
    assert config["tokens"] < config["bytes"]
