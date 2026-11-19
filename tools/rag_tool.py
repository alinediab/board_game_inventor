"""Vectorized RAG retrieval tools (one per agent role, different metadata filters)."""
from __future__ import annotations

from langchain_core.tools import StructuredTool

from rag.retriever import format_results, retrieve

ROLE_TOOLS = {
    "designer": ("search_design_knowledge",
                 "Search the game-design knowledge base (mechanics, compensation rules, elegance, interaction). "
                 "Use it before designing or revising rules."),
    "balance": ("search_balance_knowledge",
                "Search the knowledge base for game-balance principles: first-player advantage, compensation "
                "mechanisms, simulation methodology and its limits."),
    "fun": ("search_engagement_knowledge",
            "Search the knowledge base for principles of engaging gameplay: uncertainty, lead changes, comebacks, "
            "meaningful decisions, skill depth and pacing."),
    "rulebook": ("search_rulebook_guidance",
                 "Search the knowledge base for guidance on writing clear rulebooks."),
}


def make_rag_tool(role: str, k: int = 4, store=None) -> StructuredTool:
    name, description = ROLE_TOOLS[role]

    def _search(query: str) -> str:
        try:
            return format_results(retrieve(query, role=role, k=k, store=store))
        except Exception as exc:  # noqa: BLE001 - never crash the agent because of retrieval
            return f"RAG retrieval failed: {type(exc).__name__}: {exc}"

    return StructuredTool.from_function(func=_search, name=name, description=description)
