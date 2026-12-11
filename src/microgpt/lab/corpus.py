"""
The RAG Lens corpus as training data, split so that some documents are never seen.

Three parts:
    test documents   picked by a seeded shuffle until they hold ``test_fraction`` of the bytes;
                     never trained on and never used to pick a checkpoint. The retrieval
                     experiment predicts text from these.
    train text       every other document, minus its last ``val_fraction``.
    validation text  the last ``val_fraction`` of each training document; it picks the best
                     checkpoint, so the test documents stay untouched until the experiment.
"""

import random
from dataclasses import dataclass
from pathlib import Path

from rag_lens.config import Settings
from rag_lens.ingest.models import Document
from rag_lens.ingest.store import DocumentStore

DOC_SEPARATOR = "\n\n\n"


def rag_settings(rag_dir: Path) -> Settings:
    """RAG Lens's default settings, with every path pointing into the RAG Lens checkout."""
    rag_dir = rag_dir.resolve()
    s = Settings()
    return s.model_copy(
        update={
            "corpus": s.corpus.model_copy(update={"root": rag_dir / "corpus"}),
            "evaluation": s.evaluation.model_copy(
                update={
                    "dataset": rag_dir / s.evaluation.dataset,
                    "runs_dir": rag_dir / "runs",
                }
            ),
            "cache_dir": rag_dir / ".cache",
        }
    )


def load_documents(rag_dir: Path) -> list[Document]:
    settings = rag_settings(rag_dir)
    store = DocumentStore(settings.cache_dir)
    store.ingest(settings.corpus)
    return store.load_all()


def split_documents(
    documents: list[Document], test_fraction: float, seed: int
) -> tuple[list[Document], list[Document]]:
    """Shuffle with a fixed seed, then move documents to the test side until it is big enough."""
    order = sorted(documents, key=lambda d: d.doc_id)
    random.Random(seed).shuffle(order)
    total = sum(len(d.text.encode("utf-8")) for d in documents)
    test: list[Document] = []
    size = 0
    for doc in order:
        if size >= test_fraction * total:
            break
        test.append(doc)
        size += len(doc.text.encode("utf-8"))
    test_ids = {d.doc_id for d in test}
    train = [d for d in documents if d.doc_id not in test_ids]
    return sorted(train, key=lambda d: d.doc_id), sorted(test, key=lambda d: d.doc_id)


def train_val_cut(doc: Document, val_fraction: float) -> int:
    """Character offset where a training document's validation tail begins."""
    return int((1 - val_fraction) * len(doc.text))


@dataclass
class CorpusSplit:
    train: list[Document]
    test: list[Document]
    val_fraction: float

    @property
    def train_text(self) -> str:
        return DOC_SEPARATOR.join(d.text[: train_val_cut(d, self.val_fraction)] for d in self.train)

    @property
    def val_text(self) -> str:
        return DOC_SEPARATOR.join(d.text[train_val_cut(d, self.val_fraction) :] for d in self.train)

    def describe(self) -> dict[str, object]:
        def size(docs: list[Document]) -> int:
            return sum(len(d.text.encode("utf-8")) for d in docs)

        return {
            "train_documents": [d.doc_id for d in self.train],
            "test_documents": [d.doc_id for d in self.test],
            "train_bytes": len(self.train_text.encode("utf-8")),
            "val_bytes": len(self.val_text.encode("utf-8")),
            "test_bytes": size(self.test),
            "val_fraction": self.val_fraction,
        }


def load_split(
    rag_dir: Path, test_fraction: float = 0.15, val_fraction: float = 0.1, seed: int = 13
) -> CorpusSplit:
    train, test = split_documents(load_documents(rag_dir), test_fraction, seed)
    return CorpusSplit(train, test, val_fraction)
