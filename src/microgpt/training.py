"""The training loop: predict the next token, measure the error, nudge the weights, repeat."""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from microgpt.data import get_batch
from microgpt.model import GPT

Examples = tuple[torch.Tensor, torch.Tensor]  # prepared (x, y) rows, each (N, block_size)
TrainingData = torch.Tensor | Examples  # a token stream to cut windows from, or prepared rows


def draw(
    data: TrainingData, batch_size: int, block_size: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """A random batch: windows of a token stream, or rows of prepared examples."""
    if isinstance(data, torch.Tensor):
        return get_batch(data, batch_size, block_size, generator)
    x, y = data
    rows = torch.randint(len(x), (batch_size,), generator=generator)
    return x[rows], y[rows]


@dataclass
class TrainConfig:
    steps: int = 3000  # how many weight updates
    batch_size: int = 32  # sequences per step
    lr: float = 1e-3  # peak learning rate
    warmup: int = 100  # steps of linear warm-up before the cosine decay
    min_lr_fraction: float = 0.1  # the decay ends at this fraction of the peak
    weight_decay: float = 0.01
    grad_clip: float = 1.0  # cap the size of each update
    eval_every: int = 250
    eval_batches: int = 50  # batches averaged for each loss estimate
    seed: int = 1337


@dataclass
class TrainResult:
    history: list[dict[str, float]] = field(default_factory=list)
    best_val: float = math.inf
    best_step: int = -1
    seconds: float = 0.0
    tokens_per_second: float = 0.0


def lr_at(step: int, tc: TrainConfig) -> float:
    """Warm up linearly, then decay along a cosine curve down to ``min_lr_fraction`` of the peak."""
    if step < tc.warmup:
        return tc.lr * (step + 1) / tc.warmup
    progress = min(1.0, (step - tc.warmup) / max(1, tc.steps - tc.warmup))
    floor = tc.min_lr_fraction
    return tc.lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def fixed_batches(
    data: TrainingData, count: int, batch_size: int, block_size: int, seed: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The same evaluation windows every time, so losses at different steps are comparable."""
    generator = torch.Generator().manual_seed(seed)
    return [draw(data, batch_size, block_size, generator) for _ in range(count)]


@torch.no_grad()
def mean_loss(
    model: GPT, batches: list[tuple[torch.Tensor, torch.Tensor]], device: torch.device
) -> float:
    """Average loss over fixed batches, with dropout switched off."""
    was_training = model.training
    model.eval()
    total = 0.0
    for x, y in batches:
        _, loss = model(x.to(device), y.to(device))
        assert loss is not None
        total += loss.item()
    model.train(was_training)
    return total / len(batches)


def train(
    model: GPT,
    train_data: TrainingData,
    val_data: TrainingData,
    tc: TrainConfig,
    device: torch.device,
    on_best: Callable[[int, float], None] | None = None,
    log: Callable[[str], None] = print,
) -> TrainResult:
    """Train ``model`` and call ``on_best(step, val_loss)`` whenever validation loss improves."""
    torch.manual_seed(tc.seed)
    block = model.cfg.block_size
    generator = torch.Generator().manual_seed(tc.seed)
    train_eval = fixed_batches(train_data, tc.eval_batches, tc.batch_size, block, tc.seed + 1)
    val_eval = fixed_batches(val_data, tc.eval_batches, tc.batch_size, block, tc.seed + 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    result = TrainResult()
    model.train()
    start = time.perf_counter()
    for step in range(tc.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, tc)

        if step % tc.eval_every == 0 or step == tc.steps:
            train_loss = mean_loss(model, train_eval, device)
            val_loss = mean_loss(model, val_eval, device)
            elapsed = time.perf_counter() - start
            result.history.append(
                {"step": step, "train": train_loss, "val": val_loss, "seconds": elapsed}
            )
            log(f"step {step:5d} | train {train_loss:.4f} | val {val_loss:.4f} | {elapsed:.0f}s")
            if val_loss < result.best_val:  # keep the best checkpoint
                result.best_val, result.best_step = val_loss, step
                if on_best is not None:
                    on_best(step, val_loss)
        if step == tc.steps:
            break

        x, y = draw(train_data, tc.batch_size, block, generator)
        _, loss = model(x.to(device), y.to(device))  # forward pass: predict, measure the error
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)  # forget the previous step's gradients
        loss.backward()  # backpropagation: how should each weight change?
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)  # cap huge updates
        optimizer.step()  # change the weights a little

    result.seconds = time.perf_counter() - start
    result.tokens_per_second = tc.steps * tc.batch_size * block / max(result.seconds, 1e-9)
    return result
