"""
Message-type and tool-call inspection (COE548 requirement E).

Every LLM agent run is inspected *during execution*. Each message is
classified as one of:

  SYSTEM               SystemMessage  - role definition / instructions
  HUMAN                HumanMessage   - task given to the agent
  AI (tool request)    AIMessage with .tool_calls - the model asks to run tools
  TOOL (result)        ToolMessage    - the output of an executed tool
  AI (response)        AIMessage without tool calls - regular model answer
  AI (structured)      AIMessage returned by Structured Output Mode
                       (its tool call carries the Pydantic schema arguments)

`inspect_messages` returns plain dicts (stored in the graph state and shown in
the Streamlit UI); `print_inspection` prints them in the terminal.
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Iterable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

COLORS = {"SYSTEM": "\033[35m", "HUMAN": "\033[34m", "AI (tool request)": "\033[33m",
          "TOOL (result)": "\033[32m", "AI (response)": "\033[36m", "AI (structured)": "\033[96m",
          "OTHER": "\033[37m"}
RESET = "\033[0m"
SECRET_FIELD = re.compile(r"(?:api[_ -]?key|access[_ -]?token|authorization|password|client[_ -]?secret)", re.I)
SECRET_TEXT = re.compile(
    rf"""(\b(?:[a-z0-9]+[_-])*{SECRET_FIELD.pattern}["']?\s*[:=]\s*)(?:"[^"\r\n]*"|'[^'\r\n]*'|(?:Bearer\s+)?[^\s"',;}}]+)""",
    re.I,
)
HIDDEN_FIELDS = {"analysis", "reasoning", "thinking", "thought", "thought_signature", "__gemini_thought_signatures",
                 "reasoning_content", "redacted_thinking", "reasoning_details", "signature"}


def classify(msg: BaseMessage, structured: bool = False) -> str:
    if isinstance(msg, SystemMessage):
        return "SYSTEM"
    if isinstance(msg, HumanMessage):
        return "HUMAN"
    if isinstance(msg, ToolMessage):
        return "TOOL (result)"
    if isinstance(msg, AIMessage):
        if structured:
            return "AI (structured)"
        return "AI (tool request)" if msg.tool_calls or msg.invalid_tool_calls else "AI (response)"
    return "OTHER"


def redact(value):
    if isinstance(value, dict):
        return {key: "[redacted]" if SECRET_FIELD.search(str(key)) else redact(item)
                for key, item in value.items() if str(key).lower() not in HIDDEN_FIELDS}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        for key in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
            secret = os.getenv(key)
            if secret and len(secret) >= 8:
                value = value.replace(secret, "[redacted]")
        value = SECRET_TEXT.sub(r'\1"[redacted]"', value)
        return re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{12,}=*", "Bearer [redacted]", value)
    return value


def _text(content) -> str:
    if isinstance(content, str):
        return redact(content)
    if isinstance(content, list):
        blocks = []
        for block in content:
            if isinstance(block, dict):
                kind = str(block.get("type", "")).lower()
                if any(tag in kind for tag in ("analysis", "reasoning", "thinking", "thought", "signature")):
                    continue
                if block.get("thought") is True:
                    continue
                block = block.get("text", block)
            value = redact(block)
            blocks.append(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str))
        return "\n".join(blocks)
    return str(redact(content))


def inspect_messages(messages: Iterable[BaseMessage], agent: str, iteration: int,
                     structured_ids: set | None = None, *, structured_outputs: dict | None = None,
                     scripted: bool = False) -> list[dict]:
    structured_ids = structured_ids or set()
    structured_outputs = structured_outputs or {}
    records = []
    pending_calls = {}
    for sequence, m in enumerate(messages, 1):
        kind = classify(m, structured=id(m) in structured_ids or getattr(m, "id", None) in structured_ids)
        rec = {
            "agent": agent, "iteration": iteration, "kind": kind, "class": type(m).__name__,
            "content": _text(m.content), "tool_calls": [], "tool_name": None, "tool_call_id": None,
            "sequence": sequence, "message_id": redact(m.id), "mode": "SCRIPTED" if scripted else "LIVE",
        }
        if isinstance(m, AIMessage):
            calls = m.tool_calls + m.invalid_tool_calls
            rec["tool_calls"] = [redact({"name": tc.get("name"), "args": tc.get("args"), "id": tc.get("id")})
                                 for tc in calls]
            if kind == "AI (tool request)":
                for raw_call, call in zip(calls, rec["tool_calls"]):
                    if raw_call.get("id"):
                        pending_calls[raw_call["id"]] = (sequence, call)
        if id(m) in structured_outputs:
            rec["structured_output"] = redact(structured_outputs[id(m)])
        if isinstance(m, ToolMessage):
            rec["tool_call_id"] = redact(m.tool_call_id)
            request = pending_calls.pop(m.tool_call_id, None)
            rec["tool_name"] = redact(m.name)
            if request:
                request_sequence, call = request
                call["result_sequence"] = sequence
                rec["request_sequence"] = request_sequence
                rec["tool_name"] = rec["tool_name"] or call["name"]
                rec["tool_arguments"] = call["args"]
        records.append(rec)
    return records


def format_record(rec: dict, max_chars: int = 600, color: bool = True) -> str:
    kind = rec["kind"]
    c, r = (COLORS.get(kind, ""), RESET) if color else ("", "")
    head = (f"{c}[{rec.get('mode', 'RUN')} | {rec['agent']} | iter {rec['iteration']} | "
            f"#{rec.get('sequence', '?')}] {kind:<18} <{rec['class']}>{r}")
    lines = [head]
    body = rec["content"].strip()
    if kind == "TOOL (result)":
        lines.append(f"    tool name   : {rec['tool_name']}   (tool_call_id={rec['tool_call_id']})")
        if "request_sequence" in rec:
            lines.append(f"    request     : #{rec['request_sequence']}")
    if rec["tool_calls"]:
        for tc in rec["tool_calls"]:
            args = json.dumps(tc["args"], ensure_ascii=False)
            if len(args) > max_chars:
                args = args[:max_chars] + f"... ({len(args)} chars)"
            label = "schema" if kind == "AI (structured)" else "tool call"
            lines.append(f"    {label:<11} : {tc['name']}  id={tc['id']}")
            if "result_sequence" in tc:
                lines.append(f"    result      : #{tc['result_sequence']}")
            lines.append(f"    arguments   : {args}")
    if body:
        if len(body) > max_chars:
            body = body[:max_chars] + f"\n    ... [{len(rec['content'])} chars total]"
        lines.append("    content     : " + body.replace("\n", "\n                  "))
    elif not rec["tool_calls"]:
        lines.append("    content     : <empty>")
    if output := rec.get("structured_output"):
        parsed = json.dumps(output["parsed"], ensure_ascii=False, default=str)
        if len(parsed) > max_chars:
            parsed = parsed[:max_chars] + f"... ({len(parsed)} chars)"
        if output["parsed"] is not None:
            lines.append(f"    parsed {output['schema']}: {parsed}")
        if output["error"]:
            lines.append(f"    validation  : {output['error'][:max_chars]}")
    return "\n".join(lines)


def print_inspection(records: list[dict], max_chars: int = 600, stream=None) -> None:
    stream = stream or sys.stdout
    color = hasattr(stream, "isatty") and stream.isatty()
    for rec in records:
        formatted = format_record(rec, max_chars=max_chars, color=color)
        encoding = getattr(stream, "encoding", None)
        if encoding:
            formatted = formatted.encode(encoding, errors="backslashreplace").decode(encoding)
        print(formatted, file=stream)
    stream.flush()
