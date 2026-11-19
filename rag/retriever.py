"""
Role-aware retrieval from the Chroma vector database.

Each agent retrieves only documents tagged for its responsibility
(metadata filter for_<role> = True), ranked by cosine similarity of the
query embedding to the chunk embeddings.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import config


class VectorStoreMissingError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _default_store():
    from langchain_chroma import Chroma

    from utils.llm import get_embeddings

    if not config.VECTOR_DB_DIR.exists():
        raise VectorStoreMissingError(
            f"Vector database not found at {config.VECTOR_DB_DIR}. Run `python -m rag.ingest` first.")
    return Chroma(collection_name=config.VECTOR_COLLECTION, embedding_function=get_embeddings(),
                  persist_directory=str(config.VECTOR_DB_DIR), collection_metadata={"hnsw:space": "cosine"})


_override_store = None


def set_store(store) -> None:
    """Inject a vector store (used by tests and by the ingestion script)."""
    global _override_store
    _override_store = store


def get_store():
    return _override_store if _override_store is not None else _default_store()


def retrieve(query: str, role: Optional[str] = None, k: int = config.RAG_TOP_K, store=None):
    """Return a list of (Document, cosine similarity) for the query, filtered by role."""
    store = store or get_store()
    flt = {f"for_{role}": True} if role else None
    # the collection uses cosine distance, so similarity = 1 - distance
    return [(doc, 1.0 - dist) for doc, dist in store.similarity_search_with_score(query, k=k, filter=flt)]


def format_results(results) -> str:
    if not results:
        return "No relevant documents found."
    out = []
    for i, (doc, score) in enumerate(results, 1):
        m = doc.metadata
        out.append(f"[{i}] {m.get('title')} (cosine similarity {score:.2f}; file {m.get('source_file')})\n"
                   f"{doc.page_content.strip()}\nSources: {m.get('sources')}")
    return "\n\n".join(out)
