"""Save and load a model together with its configuration and tokenizer."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from microgpt.model import GPT, Config
from microgpt.tokenizer import CharTokenizer, Tokenizer, tokenizer_from_dict


def save_checkpoint(
    path: Path, model: GPT, tokenizer: Tokenizer, extra: dict[str, Any] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "model": state,
        "config": asdict(model.cfg),
        "tokenizer": tokenizer.to_dict(),
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[GPT, Tokenizer]:
    """Load a checkpoint in evaluation mode. Also reads the original format (``chars`` key)."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if "tokenizer" in payload:
        tokenizer = tokenizer_from_dict(payload["tokenizer"])
    else:
        tokenizer = CharTokenizer(list(payload["chars"]))
    model = GPT(Config(**payload["config"]))
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), tokenizer
