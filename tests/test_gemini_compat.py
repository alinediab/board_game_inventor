"""Gemini thought-signature round trip through langchain-google-genai's converters (no network)."""
import pytest

pytest.importorskip("langchain_google_genai")
from google.ai.generativelanguage_v1beta.types import Candidate, Content, FunctionCall, Part  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage  # noqa: E402
from langchain_google_genai import chat_models as cm  # noqa: E402

from utils import gemini_compat  # noqa: E402


def test_signature_round_trip():
    assert gemini_compat.apply()
    cand = Candidate(content=Content(role="model", parts=[
        Part(function_call=FunctionCall(name="validate_current_ruleset", args={"smoke_test_games": 30}),
             thought_signature=b"\x01\x02signature-bytes")]))
    ai = cm._parse_response_candidate(cand)
    assert ai.tool_calls[0]["name"] == "validate_current_ruleset"
    assert ai.additional_kwargs[gemini_compat.SIG_KEY]
    history = [SystemMessage(content="role"), HumanMessage(content="task"), ai,
               ToolMessage(content="{}", tool_call_id=ai.tool_calls[0]["id"], name="validate_current_ruleset")]
    _, contents = cm._parse_chat_history(history)
    model_parts = [p for c in contents if c.role == "model" for p in c.parts if p.function_call]
    assert model_parts[0].thought_signature == b"\x01\x02signature-bytes"


def test_placeholder_when_signature_unknown():
    gemini_compat.apply()
    from langchain_core.messages import AIMessage
    ai = AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "c1"}])
    _, contents = cm._parse_chat_history([HumanMessage(content="x"), ai,
                                          ToolMessage(content="ok", tool_call_id="c1", name="t")])
    part = [p for c in contents if c.role == "model" for p in c.parts if p.function_call][0]
    assert part.thought_signature == gemini_compat.PLACEHOLDER


def test_message_with_signature_is_checkpoint_serialisable():
    gemini_compat.apply()
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    cand = Candidate(content=Content(role="model", parts=[
        Part(function_call=FunctionCall(name="t", args={}), thought_signature=b"abc")]))
    ai = cm._parse_response_candidate(cand)
    serde = JsonPlusSerializer()
    back = serde.loads_typed(serde.dumps_typed(ai))
    assert back.additional_kwargs[gemini_compat.SIG_KEY] == ai.additional_kwargs[gemini_compat.SIG_KEY]
