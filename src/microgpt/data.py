"""Training text: download, split, and cut into (input, target) batches."""

import urllib.request
from pathlib import Path

import torch

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def load_text(path: Path, download_shakespeare: bool = False) -> str:
    """Read a UTF-8 text file; download Tiny Shakespeare to ``path`` first if asked and missing."""
    if not path.exists() and download_shakespeare:
        print(f"downloading Tiny Shakespeare to {path} ...")
        urllib.request.urlretrieve(SHAKESPEARE_URL, path)
    return path.read_text(encoding="utf-8")


def split_text(text: str, val_fraction: float) -> tuple[str, str]:
    """The last ``val_fraction`` of the characters is held out and never trained on.

    The text is split before tokenizing, so every tokenizer is scored on exactly the same
    held-out characters, and a BPE tokenizer never learns merges from the held-out part.
    """
    n = int((1 - val_fraction) * len(text))
    return text[:n], text[n:]


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows of tokens; y is x shifted by one, so each target is the next token."""
    if len(data) <= block_size + 1:
        raise ValueError(f"need more than {block_size + 1} tokens, got {len(data)}")
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y
