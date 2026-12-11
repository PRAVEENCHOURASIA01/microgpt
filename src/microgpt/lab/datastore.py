"""
The text microgpt may retrieve: RAG Lens chunks of the training documents only.

The test documents are never in the datastore, so retrieval can only help by finding related
text elsewhere, never the passage itself. Both searches come from RAG Lens unchanged: its BM25
with its analyzer, and its cached bge-small vectors compared with a dot product.
"""

from pathlib import Path

import numpy as np
from rag_lens.chunking.models import Chunk
from rag_lens.pipeline import build_bm25, build_indexed_corpus, load_embedding_model

from microgpt.lab.corpus import rag_settings


class Datastore:
    def __init__(self, rag_dir: Path, doc_ids: set[str], dense: bool = True) -> None:
        settings = rag_settings(rag_dir)
        self.model = load_embedding_model(settings) if dense else None
        corpus = build_indexed_corpus(settings, self.model)
        keep = [i for i, c in enumerate(corpus.chunks) if c.doc_id in doc_ids]
        self.chunks: list[Chunk] = [corpus.chunks[i] for i in keep]
        self.vectors = corpus.vectors[keep] if dense else None
        self.bm25 = build_bm25(settings, self.chunks)
        self.signature = corpus.signature

    def _allowed(self, exclude_doc: str | None) -> set[int] | None:
        if exclude_doc is None:
            return None
        return {i for i, c in enumerate(self.chunks) if c.doc_id != exclude_doc}

    def bm25_top(self, query: str, exclude_doc: str | None = None) -> Chunk | None:
        """The best BM25 chunk, or None when no chunk shares a term with the query."""
        hits = self.bm25.search(query, 1, self._allowed(exclude_doc))
        return self.chunks[hits[0][0]] if hits else None

    def dense_top(self, query: str, exclude_doc: str | None = None) -> Chunk:
        """The chunk whose vector points most nearly the same way as the query's."""
        if self.model is None or self.vectors is None:
            raise ValueError("this datastore was built without the embedding model")
        q = self.model.cached.embed_queries([query])[0]
        scores = self.vectors @ q
        if exclude_doc is not None:
            for i, c in enumerate(self.chunks):
                if c.doc_id == exclude_doc:
                    scores[i] = -np.inf
        return self.chunks[int(np.argmax(scores))]
