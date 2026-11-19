"""
Compatibility patch: Gemini 3+ "thought signatures" for langchain-google-genai 2.1.x.

Gemini 3 (and newer) models return an opaque `thought_signature` with every
function call and REQUIRE it to be sent back when the conversation history is
replayed (otherwise: "400 Function call is missing a thought_signature").
langchain-google-genai 2.1.12 - the last release compatible with the course's
LangChain 0.3 stack - drops this field. Newer releases fix it but require
LangChain 1.x.

This module patches the two conversion functions of that package:
  * response -> AIMessage: keep each function call's signature in
    AIMessage.additional_kwargs["__gemini_thought_signatures"] (base64 strings,
    so the message stays serialisable for the MemorySaver checkpointer);
  * AIMessage history -> request: put the signature back on each function-call
    Part. If none is known (e.g. a message produced by another model), Google's
    documented placeholder value is used so validation is skipped.

`apply()` is idempotent and does nothing for other providers.
"""
from __future__ import annotations

import base64

SIG_KEY = "__gemini_thought_signatures"
PLACEHOLDER = b"skip_thought_signature_validator"
_applied = False


def apply() -> bool:
    global _applied
    if _applied:
        return True
    try:
        from langchain_core.messages import AIMessage
        from langchain_google_genai import chat_models as cm
    except ImportError:
        return False

    original_parse_response = cm._parse_response_candidate
    original_parse_history = cm._parse_chat_history

    def parse_response(response_candidate, streaming: bool = False):
        msg = original_parse_response(response_candidate, streaming=streaming)
        sigs = []
        for part in response_candidate.content.parts:
            if part.function_call:
                raw = getattr(part, "thought_signature", b"") or b""
                sigs.append(base64.b64encode(raw).decode() if raw else "")
        if sigs and any(sigs):
            msg.additional_kwargs[SIG_KEY] = sigs
        return msg

    def parse_history(input_messages, *args, **kwargs):
        system_instruction, contents = original_parse_history(input_messages, *args, **kwargs)
        # signatures of every AI message that produced function calls, in order
        queue = [m.additional_kwargs.get(SIG_KEY, []) for m in input_messages
                 if isinstance(m, AIMessage) and (m.tool_calls or m.additional_kwargs.get("function_call"))]
        k = 0
        for content in contents:
            if content.role != "model":
                continue
            fc_parts = [p for p in content.parts if p.function_call]
            if not fc_parts:
                continue
            sigs = queue[k] if k < len(queue) else []
            k += 1
            for j, part in enumerate(fc_parts):
                sig = base64.b64decode(sigs[j]) if j < len(sigs) and sigs[j] else PLACEHOLDER
                part.thought_signature = sig
        return system_instruction, contents

    cm._parse_response_candidate = parse_response
    cm._parse_chat_history = parse_history
    _applied = True
    return True
