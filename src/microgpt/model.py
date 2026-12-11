"""
microgpt: a tiny GPT, written to be read.

Shape letters used in comments:
    B = batch size, T = sequence length (time), C = embedding size (channels),
    nh = number of heads, hs = head size (C // nh)
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    vocab_size: int = 65  # number of different tokens (set from the tokenizer)
    block_size: int = 128  # context length: how many tokens the model can look at
    n_layer: int = 4  # number of transformer blocks
    n_head: int = 4  # attention heads per block
    n_embd: int = 256  # size of each token's vector
    dropout: float = 0.1  # randomly drop activations while training (less overfitting)


class LayerCache:
    """Keys and values of the tokens already processed, so they are not computed again."""

    def __init__(self) -> None:
        self.k: torch.Tensor | None = None  # (B, nh, T_past, hs)
        self.v: torch.Tensor | None = None

    @property
    def length(self) -> int:
        return 0 if self.k is None else self.k.size(2)

    def extend(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append the new tokens' keys and values; return those of every token so far."""
        self.k = k if self.k is None else torch.cat([self.k, k], dim=2)
        self.v = v if self.v is None else torch.cat([self.v, v], dim=2)
        return self.k, self.v


class Attention(nn.Module):
    """Causal self-attention: every token gathers information from the tokens before it."""

    mask: torch.Tensor

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)  # makes query, key, value in one go
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)  # mixes the heads back together
        self.drop = nn.Dropout(cfg.dropout)
        # lower-triangular matrix of ones: row t has ones for positions 0..t (the past)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(
        self, x: torch.Tensor, cache: LayerCache | None = None
    ) -> torch.Tensor:  # x: (B, T, C), the new tokens only when a cache is used
        B, T, C = x.shape
        past = 0 if cache is None else cache.length
        q, k, v = self.qkv(x).split(C, dim=2)  # each (B, T, C)
        # cut the channels into heads: (B, T, C) -> (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if cache is not None:  # attend to the earlier tokens too: (B, nh, past + T, hs)
            k, v = cache.extend(k, v)

        # how well does each query match each key?  (B, nh, T, past + T)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
        # forbid looking at the future: set those scores to -inf so softmax gives them 0
        # (the new tokens sit at positions past .. past + T - 1)
        att = att.masked_fill(self.mask[:, :, past : past + T, : past + T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)  # each row now sums to 1
        att = self.drop(att)

        y = att @ v  # weighted average of values (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # glue the heads back: (B, T, C)
        out: torch.Tensor = self.drop(self.proj(y))
        return out


class MLP(nn.Module):
    """Feed-forward network: each token 'thinks' on its own about what attention gathered."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


class Block(nn.Module):
    """One transformer block: attention, then MLP. Each is wrapped in a residual connection."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cache: LayerCache | None = None) -> torch.Tensor:
        x = x + self.attn(
            self.ln1(x), cache
        )  # residual: add the result to the input, don't replace it
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # token id -> vector
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)  # position -> vector
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)  # vector -> score per token
        self.head.weight = self.tok_emb.weight  # weight tying: input and output share one table
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: list[LayerCache] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:  # idx: (B, T) integer token ids
        _, T = idx.shape  # (B, T)
        past = 0 if cache is None else cache[0].length
        assert past + T <= self.cfg.block_size, "sequence longer than block_size"
        pos = torch.arange(past, past + T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)  # (B, T, C): what + where
        x = self.drop(x)
        for i, block in enumerate(self.blocks):
            x = block(x, None if cache is None else cache[i])  # (B, T, C)
        x = self.ln_f(x)
        logits: torch.Tensor = self.head(x)  # (B, T, vocab_size)
        loss = None
        if targets is not None:
            # a target of -1 means "do not score this position" (used for retrieved text)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Write text: predict the next token, sample it, append it, repeat.

        With the cache, each step feeds only the newest token and reuses the keys and values
        of the earlier ones. The position table only goes up to block_size, so once the text
        is longer than that the window has to slide, every position changes, and the cache
        is rebuilt from scratch each step. The output is the same with or without the cache.
        """
        cache: list[LayerCache] | None = None
        for _ in range(max_new_tokens):
            if use_cache and cache is not None and cache[0].length < self.cfg.block_size:
                logits, _ = self(idx[:, -1:], cache=cache)  # only the newest token
            else:
                cache = [LayerCache() for _ in self.blocks] if use_cache else None
                idx_cond = idx[:, -self.cfg.block_size :]  # keep only the last block_size tokens
                logits, _ = self(idx_cond, cache=cache)
            next_id = pick_next(logits[:, -1, :], temperature, top_k)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


def pick_next(logits: torch.Tensor, temperature: float, top_k: int | None) -> torch.Tensor:
    """Choose the next token from its scores (B, vocab). Temperature 0 means always the best."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature  # below 1: sharper, above 1: flatter
    if top_k is not None:  # keep only the k best candidates
        kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)  # random pick, weighted by probability
