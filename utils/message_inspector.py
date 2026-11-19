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
import sys
from typing import Iterable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

COLORS = {"SYSTEM": "\033[35m", "HUMAN": "\033[34m", "AI (tool request)": "\033[33m",
          "TOOL (result)": "\033[32m", "AI (response)": "\033[36m", "AI (structured)": "\033[96m",
          "OTHER": "\033[37m"}
RESET = "\033[0m"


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
        return "AI (tool request)" if msg.tool_calls else "AI (response)"
    return "OTHER"


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # multimodal / content blocks
        return "\n".join(c.get("text", str(c)) if isinstance(c, dict) else str(c) for c in content)
    return str(content)


def inspect_messages(messages: Iterable[BaseMessage], agent: str, iteration: int,
                     structured_ids: set | None = None) -> list[dict]:
    structured_ids = structured_ids or set()
    records = []
    for m in messages:
        kind = classify(m, structured=id(m) in structured_ids or getattr(m, "id", None) in structured_ids)
        rec = {
            "agent": agent, "iteration": iteration, "kind": kind, "class": type(m).__name__,
            "content": _text(m.content), "tool_calls": [], "tool_name": None, "tool_call_id": None,
        }
        if isinstance(m, AIMessage) and m.tool_calls:
            rec["tool_calls"] = [{"name": tc["name"], "args": tc["args"], "id": tc.get("id")} for tc in m.tool_calls]
        if isinstance(m, ToolMessage):
            rec["tool_name"] = m.name
            rec["tool_call_id"] = m.tool_call_id
        records.append(rec)
    return records


def format_record(rec: dict, max_chars: int = 600, color: bool = True) -> str:
    kind = rec["kind"]
    c, r = (COLORS.get(kind, ""), RESET) if color else ("", "")
    head = f"{c}[{rec['agent']} | iter {rec['iteration']}] {kind:<18} <{rec['class']}>{r}"
    lines = [head]
    body = rec["content"].strip()
    if kind == "TOOL (result)":
        lines.append(f"    tool name   : {rec['tool_name']}   (tool_call_id={rec['tool_call_id']})")
    if rec["tool_calls"]:
        for tc in rec["tool_calls"]:
            args = json.dumps(tc["args"], ensure_ascii=False)
            if len(args) > max_chars:
                args = args[:max_chars] + f"... ({len(args)} chars)"
            label = "schema" if kind == "AI (structured)" else "tool call"
            lines.append(f"    {label:<11} : {tc['name']}  id={tc['id']}")
            lines.append(f"    arguments   : {args}")
    if body:
        if len(body) > max_chars:
            body = body[:max_chars] + f"\n    ... [{len(rec['content'])} chars total]"
        lines.append("    content     : " + body.replace("\n", "\n                  "))
    elif not rec["tool_calls"]:
        lines.append("    content     : <empty>")
    return "\n".join(lines)


def print_inspection(records: list[dict], max_chars: int = 600, stream=None) -> None:
    stream = stream or sys.stdout
    color = hasattr(stream, "isatty") and stream.isatty()
    for rec in records:
        print(format_record(rec, max_chars=max_chars, color=color), file=stream)
    stream.flush()
