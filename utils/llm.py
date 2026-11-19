"""
Model factory. Provider selection is driven by environment variables (see
config.py / .env.example): OpenAI (course default) or Google Gemini.

Tests inject fake models through the `model` argument of the agents instead
of calling this module, so no API key is needed to run the test-suite.
"""
from __future__ import annotations

import os

import config


class MissingCredentialsError(RuntimeError):
    pass


_RATE_LIMITER = None


def shared_rate_limiter():
    """One token bucket shared by every agent, so the whole workflow respects the provider's
    requests-per-minute quota (e.g. 15/min on Gemini's free tier). None = no pacing."""
    global _RATE_LIMITER
    if config.LLM_REQUESTS_PER_MINUTE <= 0:
        return None
    if _RATE_LIMITER is None:
        from langchain_core.rate_limiters import InMemoryRateLimiter

        _RATE_LIMITER = InMemoryRateLimiter(requests_per_second=config.LLM_REQUESTS_PER_MINUTE / 60.0,
                                            check_every_n_seconds=0.2, max_bucket_size=2)
    return _RATE_LIMITER


def _require(var: str) -> str:
    val = os.getenv(var)
    if not val:
        raise MissingCredentialsError(
            f"{var} is not set. Copy .env.example to .env and add your key (never commit it).")
    return val


def get_chat_model(temperature: float | None = None, model: str | None = None):
    """Return a LangChain chat model that supports tool calling and structured output."""
    temp = config.LLM_TEMPERATURE if temperature is None else temperature
    name = model or config.LLM_MODEL
    if config.LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        kwargs = dict(model=name, api_key=_require("OPENAI_API_KEY"), timeout=config.LLM_TIMEOUT_S, max_retries=2,
                      rate_limiter=shared_rate_limiter())
        # some reasoning models only accept the default temperature
        if not name.startswith(("o1", "o3", "o4", "gpt-5")):
            kwargs["temperature"] = temp
        return ChatOpenAI(**kwargs)
    if config.LLM_PROVIDER == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        from utils import gemini_compat

        gemini_compat.apply()   # keep Gemini 3+ thought signatures across tool calls

        # REST transport is more reliable than the default gRPC on many home/university networks
        return ChatGoogleGenerativeAI(model=name, google_api_key=_require("GOOGLE_API_KEY"),
                                      temperature=temp, timeout=config.LLM_TIMEOUT_S, max_retries=2,
                                      transport=config.GOOGLE_TRANSPORT, rate_limiter=shared_rate_limiter())
    raise ValueError(f"Unsupported LLM_PROVIDER '{config.LLM_PROVIDER}' (use 'openai' or 'google')")


def get_embeddings():
    """Embedding model used to build and query the vector database."""
    if config.EMBEDDING_PROVIDER == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=config.EMBEDDING_MODEL, api_key=_require("OPENAI_API_KEY"))
    if config.EMBEDDING_PROVIDER == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL, google_api_key=_require("GOOGLE_API_KEY"),
                                            transport=config.GOOGLE_TRANSPORT)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER '{config.EMBEDDING_PROVIDER}'")
