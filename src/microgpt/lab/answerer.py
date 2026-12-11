"""
microgpt as the answering model inside RAG Lens.

RAG Lens retrieves and builds the context exactly as it does for gemma4; only the last step
changes. microgpt cannot follow RAG Lens's instructions (it has never seen an instruction),
and RAG Lens's prompt is longer than its 512-token context, so it gets a short plain-text
prompt instead: as many context chunks as fit, best first, then the question:

    <chunk C1 text>

    <chunk C2 text>

    Question: <question>
    Answer:

It then writes greedily (temperature 0) for ``max_new_tokens`` tokens, and the answer is the
first line that is not empty. (A first version kept the first line even when it was empty;
the model usually starts with a line break after "Answer:", so 59 of 63 answers were empty.)
This is a measurement of a lower bound, not an attempt to make a small model look capable.
"""

import time

import torch
from rag_lens.context.builder import BuiltContext
from rag_lens.generation.base import GenerationResult, Prompt

from microgpt.model import GPT
from microgpt.tokenizer import Tokenizer


class MicroGPTAnswerer:
    def __init__(
        self,
        model: GPT,
        tokenizer: Tokenizer,
        device: torch.device,
        label: str,
        max_new_tokens: int = 48,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.label = label
        self.max_new_tokens = max_new_tokens

    @property
    def name(self) -> str:
        return f"microgpt:{self.label}"

    def build_prompt(self, question: str, context: BuiltContext) -> str:
        """Context chunks in context order while they fit, then the question."""
        tail = f"Question: {question}\nAnswer:"
        room = self.model.cfg.block_size - self.max_new_tokens - len(self.tokenizer.encode(tail))
        parts: list[str] = []
        used = 0
        for item in context.chunks:
            text = item.chunk.text.strip() + "\n\n"
            size = len(self.tokenizer.encode(text))
            if used + size > room:
                break
            parts.append(text)
            used += size
        if not parts and context.chunks:  # even the first chunk is too long: keep its start
            ids = self.tokenizer.encode(context.chunks[0].chunk.text.strip())[: max(room - 2, 0)]
            parts.append(self.tokenizer.decode(ids) + "\n\n")
        return "".join(parts) + tail

    def answer(
        self, question: str, context: BuiltContext
    ) -> tuple[GenerationResult, Prompt | None]:
        started = time.perf_counter()
        prompt = self.build_prompt(question, context)
        ids = self.tokenizer.encode(prompt)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.generate(x, self.max_new_tokens, temperature=0.0)
        new = out[0, len(ids) :].tolist()
        lines = [line.strip() for line in self.tokenizer.decode(new).split("\n")]
        text = next((line for line in lines if line), "")
        result = GenerationResult(
            text=text,
            model=self.name,
            prompt_tokens=len(ids),
            completion_tokens=len(new),
            milliseconds=(time.perf_counter() - started) * 1000,
        )
        return result, Prompt(system="", user=prompt)
