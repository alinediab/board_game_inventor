"""
Build the vector database from rag/documents/*.md.

    python -m rag.ingest            # (re)build ./vector_db with the configured embedding model
    python -m rag.ingest --query "how to reduce first player advantage" --role balance

Pipeline: markdown file -> front matter (title / audience / sources) ->
RecursiveCharacterTextSplitter chunks -> embedding model -> Chroma collection
(cosine distance, persisted on disk). Each chunk keeps its title and source
attribution, plus boolean flags (for_designer, for_balance, for_fun,
for_rulebook) used by the role-specific retrievers.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

ROLES = ("designer", "balance", "fun", "rulebook")


def parse_markdown(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    meta: dict = {}
    if text.startswith("---"):
        _, header, body = text.split("---", 2)
        for line in header.strip().splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
        text = body.strip()
    return meta, text


def load_documents(docs_dir: Path = config.RAG_DOCS_DIR, chunk_size: int = 900, overlap: int = 150) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap,
                                              separators=["\n## ", "\n\n", "\n", ". ", " "])
    chunks: list[Document] = []
    for path in sorted(docs_dir.glob("*.md")):
        meta, body = parse_markdown(path)
        audience = {a.strip() for a in meta.get("audience", "").split(",") if a.strip()}
        base = {
            "source_file": path.name,
            "title": meta.get("title", path.stem),
            "sources": meta.get("sources", ""),
            "topics": meta.get("topics", ""),
            **{f"for_{r}": (r in audience) for r in ROLES},
        }
        for i, piece in enumerate(splitter.split_text(body)):
            chunks.append(Document(page_content=piece, metadata={**base, "chunk": i}))
    return chunks


def build_vector_store(embeddings=None, persist_dir: Path = config.VECTOR_DB_DIR, reset: bool = True,
                       docs_dir: Path = config.RAG_DOCS_DIR):
    from langchain_chroma import Chroma

    if embeddings is None:
        from utils.llm import get_embeddings

        embeddings = get_embeddings()
    if reset and Path(persist_dir).exists():
        shutil.rmtree(persist_dir)
    docs = load_documents(docs_dir)
    store = Chroma(collection_name=config.VECTOR_COLLECTION, embedding_function=embeddings,
                   persist_directory=str(persist_dir), collection_metadata={"hnsw:space": "cosine"})
    ids = [f"{d.metadata['source_file']}::{d.metadata['chunk']}" for d in docs]
    store.add_documents(docs, ids=ids)
    return store, docs


def main():
    ap = argparse.ArgumentParser(description="Build the game-design vector database")
    ap.add_argument("--query", help="run a test query after ingestion")
    ap.add_argument("--role", default="designer", choices=ROLES)
    args = ap.parse_args()
    store, docs = build_vector_store()
    files = sorted({d.metadata["source_file"] for d in docs})
    print(f"Ingested {len(docs)} chunks from {len(files)} documents into {config.VECTOR_DB_DIR} "
          f"(collection '{config.VECTOR_COLLECTION}', embeddings: {config.EMBEDDING_PROVIDER}/{config.EMBEDDING_MODEL})")
    if args.query:
        from rag.retriever import format_results, retrieve

        print(format_results(retrieve(args.query, role=args.role, store=store)))


if __name__ == "__main__":
    main()
